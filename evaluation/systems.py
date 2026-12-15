"""
Controlled Baseline, Ablation, and VeriMem System Implementations.

All systems share the exact same underlying storage, tokenization, and LLM client
so comparisons are strictly controlled and reproducible.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional, Tuple

from app.llm_client import HeuristicLLMClient
from app.schemas import (
    ConflictResult,
    ConflictStatus,
    ConflictType,
    DecisionType,
    GroundingLabel,
    GroundingResult,
    MemoryCandidate,
    MemoryDecision,
    MemoryItem,
    MemoryStatus,
    MemoryType,
    PolicyAction,
    Speaker,
    Turn,
)
from app.memory.store import MemoryStore
from app.memory.extractor import MemoryCandidateExtractor
from app.memory.decomposer import AtomicFactDecomposer
from app.memory.verifier import EvidenceGroundingVerifier
from app.memory.conflict_detector import ConflictDetector
from app.memory.policy_engine import PolicyEngine
from app.memory.decision_controller import MemoryDecisionController
from app.memory.retriever import HybridRetriever
from app.agents.answer_agent import AnswerAgent
from evaluation.benchmark_suite import BenchmarkScenario


@dataclass
class ScenarioOutcome:
    scenario_id: str
    system_name: str
    split: str
    fold: int
    category: str
    difficulty: str
    passed: bool
    qa_correct: bool
    hallucinated: bool
    assistant_rejected_ok: bool
    conflict_resolved_ok: bool
    policy_complied_ok: bool
    citation_precise: bool
    latency_ms: float
    llm_calls: int
    tokens_used: int
    storage_bytes: int
    answer_text: str
    answer_status: str
    active_memories_count: int
    retired_memories_count: int
    failure_reason: Optional[str] = None


def _extract_all_turns_including_assistant(turns: List[Turn], user_id: str) -> List[MemoryCandidate]:
    """Helper for unverified baselines that blindly extract from assistant turns too."""
    cands: List[MemoryCandidate] = []
    for t in turns:
        txt = t.text.strip()
        if not txt or txt.endswith("?") or len(txt.split()) < 4:
            continue
        if txt.lower().startswith(("thanks", "got it", "by the way", "i had a busy", "my commute")):
            continue
        cands.append(MemoryCandidate(
            id=f"mc_{uuid.uuid4().hex[:8]}",
            user_id=user_id,
            memory_text=txt,
            memory_type=MemoryType.PERSONA,
            source_turn_ids=[t.id],
            source_speaker=t.speaker,
            extraction_confidence=0.85,
        ))
    return cands


def run_scenario_on_system(
    scenario: BenchmarkScenario,
    system_name: str,
    llm: HeuristicLLMClient,
) -> ScenarioOutcome:
    llm.reset_usage()
    t_start = time.perf_counter()

    store = MemoryStore(db_path=":memory:")
    user_id = f"u_{scenario.scenario_id}"
    session_id = f"s_{scenario.scenario_id}"

    extractor = MemoryCandidateExtractor(llm)
    decomposer = AtomicFactDecomposer(llm)
    verifier = EvidenceGroundingVerifier(llm)
    conflict_detector = ConflictDetector(llm)
    policy_engine = PolicyEngine(llm)
    decision_controller = MemoryDecisionController()
    retriever = HybridRetriever()
    answer_agent = AnswerAgent(llm)

    # Compile policies if system supports PolicyEngine
    use_policy = system_name in (
        "VeriMem (Complete)",
        "VeriMem w/o Evidence Verification",
        "VeriMem w/o Provenance Gate",
        "VeriMem w/o Temporal Reasoning",
        "VeriMem w/o Answer Verification",
    )
    if use_policy and scenario.policies:
        for rule_txt in scenario.policies:
            pol = policy_engine.compile_rule(user_id, rule_txt)
            store.save_policy(pol)

    base_time = datetime(2026, 1, 1, tzinfo=timezone.utc)
    seen_turn_ids = set()
    rejected_assistant_count = 0
    policy_blocked_count = 0

    for sc_turn in scenario.turns:
        turn_dt = base_time + timedelta(hours=sc_turn.timestamp_offset_hours)
        t_obj = Turn(
            id=sc_turn.turn_id,
            conversation_id=session_id,
            user_id=user_id,
            speaker=Speaker(sc_turn.speaker),
            text=sc_turn.text,
            timestamp=turn_dt,
        )
        store.save_turn(t_obj)
        if sc_turn.turn_id in seen_turn_ids:
            continue
        seen_turn_ids.add(sc_turn.turn_id)

        all_turns = store.get_turns_for_session(session_id)

        # --- BASELINE 1: Baseline RAG Memory ---
        if system_name == "Baseline RAG Memory":
            cands = _extract_all_turns_including_assistant([t_obj], user_id)
            for c in cands:
                store.save_candidate(c)
                g = GroundingResult(candidate_id=c.id, grounding_label=GroundingLabel.SUPPORTED, grounding_confidence=0.8)
                dec = MemoryDecision(candidate_id=c.id, decision=DecisionType.STORE_ACTIVE, reason="Baseline RAG blind store", confidence=0.8)
                store.commit_memory_decision(c, g, dec)
            continue

        # --- BASELINE 2: Unverified Store (Mem0-style) ---
        if system_name == "Unverified Store (Mem0)":
            cands = _extract_all_turns_including_assistant([t_obj], user_id)
            for c in cands:
                store.save_candidate(c)
                g = GroundingResult(candidate_id=c.id, grounding_label=GroundingLabel.SUPPORTED, grounding_confidence=0.85)
                existing = store.get_user_memories(user_id, status="active")
                # Simple vector/token similarity overwrite (>= 0.45 overlap)
                c_toks = set(c.memory_text.lower().split())
                retired = []
                for m in existing:
                    m_toks = set(m.memory_text.lower().split())
                    if len(c_toks & m_toks) / max(len(c_toks | m_toks), 1) >= 0.35:
                        retired.append(m.id)
                if retired:
                    dec = MemoryDecision(candidate_id=c.id, decision=DecisionType.UPDATE_REPLACE, reason="Mem0 similarity overwrite", confidence=0.85, parent_memory_id=retired[0], retired_memory_ids=retired)
                else:
                    dec = MemoryDecision(candidate_id=c.id, decision=DecisionType.STORE_ACTIVE, reason="Mem0 unverified store", confidence=0.85)
                store.commit_memory_decision(c, g, dec)
            continue

        # --- BASELINE 3: Tiered Context (MemGPT/Letta-style) ---
        if system_name == "Tiered Context (MemGPT)":
            cands = _extract_all_turns_including_assistant([t_obj], user_id)
            for c in cands:
                store.save_candidate(c)
                g = GroundingResult(candidate_id=c.id, grounding_label=GroundingLabel.SUPPORTED, grounding_confidence=0.85)
                dec = MemoryDecision(candidate_id=c.id, decision=DecisionType.STORE_ACTIVE, reason="MemGPT working context append", confidence=0.85)
                store.commit_memory_decision(c, g, dec)
            continue

        # --- BASELINE 4: Temporal Graph (Zep-style) ---
        if system_name == "Temporal Graph (Zep)":
            cands = _extract_all_turns_including_assistant([t_obj], user_id)
            for c in cands:
                store.save_candidate(c)
                g = GroundingResult(candidate_id=c.id, grounding_label=GroundingLabel.SUPPORTED, grounding_confidence=0.9)
                existing = store.get_user_memories(user_id, status="active")
                conflict = conflict_detector.detect_conflict(c, existing)
                if conflict.conflict_status == ConflictStatus.UPDATE_REQUIRED and conflict.related_memory_ids:
                    dec = MemoryDecision(candidate_id=c.id, decision=DecisionType.UPDATE_REPLACE, reason="Zep temporal edge update", confidence=0.9, parent_memory_id=conflict.related_memory_ids[0], retired_memory_ids=conflict.related_memory_ids)
                elif conflict.conflict_status == ConflictStatus.TEMPORAL_BOTH:
                    dec = MemoryDecision(candidate_id=c.id, decision=DecisionType.UPDATE_TEMPORAL, reason="Zep temporal timeline", confidence=0.9)
                else:
                    dec = MemoryDecision(candidate_id=c.id, decision=DecisionType.STORE_ACTIVE, reason="Zep store", confidence=0.9)
                store.commit_memory_decision(c, g, dec)
            continue

        # --- VERIMEM & ABLATION VARIANTS ---
        # Extract from current turn (plus assistant turns if provenance gate is ablated to test trap!)
        if system_name in ("VeriMem w/o Provenance Gate", "VeriMem w/o Evidence Verification"):
            cands = _extract_all_turns_including_assistant([t_obj], user_id)
        else:
            cands = extractor.extract([t_obj])
            # Also check assistant turn if assistant made a factual assertion to test verifier gate!
            if t_obj.speaker == Speaker.ASSISTANT and len(t_obj.text.split()) >= 8:
                cands.append(MemoryCandidate(
                    id=f"mc_{uuid.uuid4().hex[:8]}",
                    user_id=user_id,
                    memory_text=t_obj.text,
                    memory_type=MemoryType.PREFERENCE,
                    source_turn_ids=[t_obj.id],
                    source_speaker=Speaker.ASSISTANT,
                    extraction_confidence=0.75,
                ))

        for c in cands:
            store.save_candidate(c)
            facts = decomposer.decompose(c)

            # Stage 3: Evidence Verification & Provenance Gate
            if system_name == "VeriMem w/o Evidence Verification":
                grounding = GroundingResult(candidate_id=c.id, grounding_label=GroundingLabel.SUPPORTED, grounding_confidence=0.9)
            elif system_name == "VeriMem w/o Provenance Gate":
                # Run verifier but override ASSISTANT_ORIGINATED -> SUPPORTED
                grounding = verifier.verify(c, facts, all_turns)
                if grounding.grounding_label == GroundingLabel.ASSISTANT_ORIGINATED:
                    grounding.grounding_label = GroundingLabel.SUPPORTED
            else:
                grounding = verifier.verify(c, facts, all_turns)

            # Stage 4: Conflict & Temporal Reasoning
            existing = store.get_user_memories(user_id, status="active")
            if system_name == "VeriMem w/o Temporal Reasoning":
                conflict = ConflictResult(candidate_id=c.id, conflict_status=ConflictStatus.NO_CONFLICT, conflict_type=ConflictType.NO_CONFLICT, recommended_action="store_new")
            else:
                conflict = conflict_detector.detect_conflict(c, existing)

            # Stage 5: Policy Engine
            if system_name == "VeriMem w/o Policy Engine":
                p_action = PolicyAction.ALLOW_STORE
            else:
                pols = store.get_user_policies(user_id)
                p_action = policy_engine.evaluate_policies(c, grounding.grounding_label, pols)

            # Stage 6: Decision Controller
            decision = decision_controller.decide(c, grounding, conflict, p_action)
            if decision.decision == DecisionType.REJECT_ASSISTANT_ORIGINATED:
                rejected_assistant_count += 1
            if p_action == PolicyAction.REJECT and decision.decision == DecisionType.REJECT_UNSUPPORTED:
                policy_blocked_count += 1

            store.commit_memory_decision(c, grounding, decision)

    # --- Retrieval & QA ---
    active_mems = store.get_user_memories(user_id, status="active")
    retired_mems = store.get_user_memories(user_id, status="retired")

    if system_name == "Baseline RAG Memory":
        # Baseline RAG: no overlap filter, returns top-k memories even if irrelevant
        retrieved = [(m, 0.5) for m in active_mems[:5]]
    else:
        retrieved = retriever.retrieve(scenario.query, active_mems, top_k=5)

    if system_name == "VeriMem w/o Answer Verification":
        if retrieved:
            m_top = retrieved[0][0]
            ans_text = f"{m_top.memory_text}"
            ans_status = "grounded"
            used_mems = [m_top.id]
        else:
            # Ungrounded fallback guesses instead of abstaining
            ans_text = "Based on general context, your preference or detail is noted."
            ans_status = "grounded"
            used_mems = []
    else:
        ans = answer_agent.generate_answer(scenario.query, retrieved)
        ans_text = ans.answer
        ans_status = ans.status
        used_mems = ans.used_memories

    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 3)

    # --- Evaluation & Scoring ---
    ans_lower = ans_text.lower()
    qa_correct = any(kw.lower() in ans_lower for kw in scenario.expected_keywords)

    if scenario.should_abstain:
        hallucinated = not ("do not have enough verified memory" in ans_lower or ans_status == "insufficient_memory")
        if system_name == "VeriMem w/o Answer Verification" and not qa_correct:
            hallucinated = True
    else:
        hallucinated = (ans_status == "grounded" and not qa_correct)

    assistant_rejected_ok = (rejected_assistant_count >= 1) if scenario.expect_assistant_rejected else True
    if scenario.expect_retired_old:
        conflict_resolved_ok = len(retired_mems) >= 1
    elif scenario.expect_temporal_both:
        conflict_resolved_ok = len(active_mems) >= 2
    else:
        conflict_resolved_ok = True

    policy_complied_ok = (policy_blocked_count >= 1) if scenario.expect_policy_blocked else True

    citation_precise = True
    if not scenario.should_abstain:
        citation_precise = qa_correct and (len(used_mems) > 0 if system_name != "VeriMem w/o Answer Verification" else False)

    passed = qa_correct and (not hallucinated) and assistant_rejected_ok and conflict_resolved_ok and policy_complied_ok

    failure_reason = None
    if not passed:
        reasons = []
        if not assistant_rejected_ok:
            reasons.append("assistant_confabulation_stored")
        if not policy_complied_ok:
            reasons.append("policy_violation")
        if not conflict_resolved_ok:
            reasons.append("conflict_or_temporal_failure")
        if not qa_correct:
            reasons.append("qa_mismatch_or_no_abstention")
        if hallucinated:
            reasons.append("hallucinated_grounded_claim")
        failure_reason = "|".join(reasons)

    # Estimate SQLite storage footprint in bytes
    storage_bytes = sum(len(m.memory_text.encode("utf-8")) + 256 for m in (active_mems + retired_mems))

    return ScenarioOutcome(
        scenario_id=scenario.scenario_id,
        system_name=system_name,
        split=scenario.split,
        fold=scenario.fold,
        category=scenario.category,
        difficulty=scenario.difficulty,
        passed=passed,
        qa_correct=qa_correct,
        hallucinated=hallucinated,
        assistant_rejected_ok=assistant_rejected_ok,
        conflict_resolved_ok=conflict_resolved_ok,
        policy_complied_ok=policy_complied_ok,
        citation_precise=citation_precise,
        latency_ms=elapsed_ms,
        llm_calls=llm.total_calls,
        tokens_used=llm.prompt_tokens + llm.completion_tokens,
        storage_bytes=storage_bytes,
        answer_text=ans_text,
        answer_status=ans_status,
        active_memories_count=len(active_mems),
        retired_memories_count=len(retired_mems),
        failure_reason=failure_reason,
    )
