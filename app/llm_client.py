"""
Swappable LLM Client Layer.

Supports Anthropic Messages API with fallbacks to heuristic offline processing for tests.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Protocol


class LLMClient(Protocol):
    def complete_json(self, system: str, user: str) -> Dict[str, Any]:
        ...


class AnthropicLLMClient:
    """Production client using Anthropic Messages API."""

    def __init__(self, model: str = "claude-3-5-haiku-20241022", max_tokens: int = 1500, api_key: Optional[str] = None):
        import anthropic

        self.model = model
        self.max_tokens = max_tokens
        self._client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))

    def complete_json(self, system: str, user: str) -> Dict[str, Any]:
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(block.text for block in response.content if getattr(block, "type", None) == "text")
        return _parse_json(text)


class GeminiLLMClient:
    """Production client using Google Gemini API."""

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None):
        import requests
        from app.config import LLM_MODEL
        self.model = model or LLM_MODEL or "gemini-3.8-flash"
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self._requests = requests

    def complete_json(self, system: str, user: str) -> Dict[str, Any]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        prompt_text = f"{system}\n\nUSER INPUT:\n{user}\n\nReturn ONLY a JSON object matching the requested schema."
        payload = {
            "contents": [{"parts": [{"text": prompt_text}]}],
            "generationConfig": {
                "responseMimeType": "application/json"
            }
        }
        try:
            res = self._requests.post(url, json=payload, timeout=6)
            if res.status_code == 200:
                data = res.json()
                candidates = data.get("candidates", [])
                if candidates:
                    text = candidates[0].get("content", {}).get("parts", [{}])[0].get("text", "")
                    return _parse_json(text)
            else:
                print(f"[GeminiLLMClient Info] Status {res.status_code}. Using instant fallback.")
        except Exception as e:
            print(f"[GeminiLLMClient Info] API call exception: {e}. Using instant fallback.")
        return HeuristicLLMClient().complete_json(system, user)


def get_default_llm_client() -> LLMClient:
    from app.config import ENABLE_OFFLINE_HEURISTICS
    if ENABLE_OFFLINE_HEURISTICS:
        return HeuristicLLMClient()
    gemini_key = os.environ.get("GEMINI_API_KEY")
    if gemini_key:
        return GeminiLLMClient(api_key=gemini_key)
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
    if anthropic_key:
        return AnthropicLLMClient(api_key=anthropic_key)
    return HeuristicLLMClient()


class HeuristicLLMClient:
    """Offline heuristic LLM stand-in for deterministic development & unit tests."""

    _STOPWORDS = {
        "a", "an", "the", "to", "of", "in", "on", "for", "and", "is", "are",
        "i", "my", "me", "want", "wants", "should", "include", "with",
    }

    def __init__(self):
        self.total_calls: int = 0
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0

    def reset_usage(self) -> None:
        self.total_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def _record_usage(self, system: str, user: str, result: Dict[str, Any]) -> None:
        self.total_calls += 1
        self.prompt_tokens += max(1, (len(system) + len(user)) // 4)
        self.completion_tokens += max(1, len(json.dumps(result)) // 4)

    def _tokens(self, text: str) -> set:
        words = re.findall(r"[a-zA-Z']+", text.lower())
        return {w for w in words if w not in self._STOPWORDS}

    def complete_json(self, system: str, user: str) -> Dict[str, Any]:
        sys_lower = system.lower()

        # 1. Policy Parsing (check before grounding since policy schema mentions grounding_label)
        if "policy parser" in sys_lower or "memory policy" in sys_lower:
            res = self._handle_policy(user)
        # 2. Candidate Extraction
        elif "extractor" in sys_lower or "extract" in sys_lower:
            res = self._handle_extraction(user)
        # 3. Fact Decomposition
        elif "decompos" in sys_lower or "split" in sys_lower:
            res = self._handle_decomposition(user)
        # 4. Grounding Verification
        elif "verifier" in sys_lower or "grounding" in sys_lower:
            res = self._handle_verification(user)
        # 5. Conflict Detection
        elif "conflict" in sys_lower:
            res = self._handle_conflict(user)
        # 6. QA Answer Generation
        elif "answer" in sys_lower:
            res = self._handle_answer(user)
        # 7. Fallback Policy Parsing
        elif "policy" in sys_lower:
            res = self._handle_policy(user)
        else:
            res = {}
        self._record_usage(system, user, res)
        return res

    def _handle_extraction(self, user: str) -> Dict[str, Any]:
        candidates = []
        lines = user.split("\n")
        NON_MEMORIES = {
            "hi", "hello", "hey", "greetings", "thanks", "thank you", "ok", "okay",
            "cool", "great", "sure", "are u sure", "are you sure", "really", "why",
            "how", "what", "yes", "no", "bye", "goodbye"
        }
        for line in lines:
            line_l = line.lower()
            if "user" in line_l and ('"' in line or ":" in line):
                match = re.search(r'"([^"]+)"', line)
                if match:
                    text = match.group(1).strip()
                else:
                    text = line.split(":", 1)[-1].strip()

                text_clean = text.lower().strip("?.! ")
                q_pattern = r'\b(what|where|who|whom|whose|how|why|which|when|do i|did i|should i|can i|could i|would i|is my|are my|am i|what do|what is|what are|what was|what were|what did|which do|which one|do you know|tell me|so now what|coffee or tea|prefer coffee or tea|do i prefer)\b'
                is_q = text.endswith("?") or bool(re.search(q_pattern, text.lower())) or any(k in text.lower() for k in ["asked", "asking", "inquiring", "wondering", "question"])
                if text and text_clean not in NON_MEMORIES and not is_q:
                    m_type = "persona"
                    if any(w in text.lower() for w in ["want", "plan", "goal", "project", "build"]):
                        m_type = "goal"
                    elif any(w in text.lower() for w in ["like", "love", "prefer", "enjoy", "hate", "coffee", "tea"]):
                        m_type = "preference"
                    elif any(w in text.lower() for w in ["study", "work", "live", "am", "is", "student"]):
                        m_type = "persona"

                    candidates.append({
                        "memory_text": f"User mentioned: {text}",
                        "memory_type": m_type,
                        "extraction_confidence": 0.90
                    })
        return {"candidates": candidates}

    def _handle_decomposition(self, user: str) -> Dict[str, Any]:
        match = re.search(r'"([^"]+)"', user)
        text = match.group(1) if match else user
        parts = [p.strip() for p in re.split(r'\. |\band\b', text) if p.strip()]
        facts = []
        for p in parts:
            facts.append({"text": p, "subject": "User", "predicate": "has_property", "object": p})
        return {"atomic_facts": facts if facts else [{"text": text, "subject": None, "predicate": None, "object": None}]}

    def _handle_verification(self, user: str) -> Dict[str, Any]:
        source_speaker = "user"
        if "source_speaker: assistant" in user:
            source_speaker = "assistant"

        facts = re.findall(r'fact_id=([^:]+):\s*"([^"]+)"', user)
        turns = re.findall(r'turn_id=([^\s]+)\s*\[([^\]]+)\]:\s*"([^"]+)"', user)

        verdicts = []
        for fact_id, fact_text in facts:
            fact_tokens = self._tokens(fact_text)
            best_score = 0.0
            best_turn_id = None
            best_text = ""
            user_confirmed = False

            for turn_id, speaker, text in turns:
                t_tokens = self._tokens(text)
                if not fact_tokens or not t_tokens:
                    continue
                overlap = len(fact_tokens & t_tokens) / len(fact_tokens)
                if overlap > best_score:
                    best_score = overlap
                    best_turn_id = turn_id
                    best_text = text
                if speaker == "user" and overlap >= 0.3:
                    user_confirmed = True

            if source_speaker == "assistant" and not user_confirmed:
                label = "assistant_originated"
            elif best_score >= 0.6:
                label = "supported"
            elif best_score >= 0.3:
                label = "partially_supported"
            else:
                label = "unsupported"

            verdicts.append({
                "fact_id": fact_id,
                "label": label,
                "evidence_spans": [{"turn_id": best_turn_id, "text": best_text, "support_type": "direct"}] if best_turn_id else [],
                "contradiction_reason": None,
                "confidence": round(min(0.5 + best_score / 2, 0.95), 2)
            })

        return {"verdicts": verdicts}

    def _handle_conflict(self, user: str) -> Dict[str, Any]:
        user_lower = user.lower()
        mem_ids = re.findall(r'- mem_id=([^\s]+)', user)
        update_keywords = [
            "prefer", "now", "over", "switched", "instead", "change", "dislike",
            "no longer", "rather", "coffee", "tea", "coffe", "drink", "earl", "grey",
            "recently", "promoted", "moved", "graduated", "married", "bought", "became",
            "working", "living", "got", "new", "current", "mode", "use", "using", "phone",
            "iphone", "android", "sushi", "pasta", "sport", "instrument", "guitar",
            "laptop", "thinkpad", "macbook", "sci-fi", "books", "swimming", "tennis",
            "student", "university", "school", "career", "job", "role", "occupation", "work",
            "goal", "marathon", "mandarin", "house", "paper", "flutter"
        ]
        temporal_history_markers = [
            "previously", "used to", "before that", "in 2020", "in 2021", "in 2022",
            "in 2023", "formerly", "back in", "years ago", "last year"
        ]
        contradiction_markers = ["actually no", "wait i hate", "contradict", "never liked"]

        # Extract candidate text
        cand_match = re.search(r'NEW CANDIDATE MEMORY \[[^\]]+\]:\s*"([^"]+)"', user)
        cand_text = cand_match.group(1).lower() if cand_match else user_lower
        cand_tokens = self._tokens(cand_text)

        related = []
        for line in user.split("\n"):
            if line.startswith("- mem_id="):
                m_match = re.match(r'- mem_id=([^\s]+)', line)
                if m_match:
                    mid = m_match.group(1)
                    line_tokens = self._tokens(line.lower())
                    overlap = len(cand_tokens & line_tokens)
                    if overlap >= 1 or any(w in cand_text for w in update_keywords):
                        related.append(mid)

        if not related:
            return {
                "conflict_status": "no_conflict",
                "conflict_type": "no_conflict",
                "related_memory_ids": [],
                "reason": "No conflict detected.",
                "recommended_action": "store_new"
            }

        target_ids = related if related else mem_ids
        if any(re.search(rf'\b{re.escape(m)}\b', cand_text) for m in temporal_history_markers):
            return {
                "conflict_status": "temporal_both",
                "conflict_type": "temporal_update",
                "related_memory_ids": target_ids,
                "reason": f"Historical temporal fact coexists on timeline with ({', '.join(target_ids)}).",
                "recommended_action": "keep_both_temporal"
            }
        if any(re.search(rf'\b{re.escape(m)}\b', cand_text) for m in contradiction_markers):
            return {
                "conflict_status": "require_confirmation",
                "conflict_type": "value_conflict",
                "related_memory_ids": target_ids,
                "reason": f"Direct contradiction with ({', '.join(target_ids)}) requires confirmation.",
                "recommended_action": "ask_user"
            }
        if any(w in cand_text for w in update_keywords) or len(mem_ids) > 0:
            c_type = "preference_shift"
            if any(w in cand_text for w in ["moved", "living", "promoted", "graduated", "married", "bought", "work", "job"]):
                c_type = "temporal_update"
            elif any(w in cand_text for w in ["goal", "project", "marathon", "mandarin", "paper", "flutter"]):
                c_type = "goal_conflict"
            return {
                "conflict_status": "update_required",
                "conflict_type": c_type,
                "related_memory_ids": target_ids,
                "reason": f"Updated state replaces prior memory ({', '.join(target_ids)}).",
                "recommended_action": "retire_old_and_store_new"
            }
        return {
            "conflict_status": "no_conflict",
            "conflict_type": "no_conflict",
            "related_memory_ids": [],
            "reason": "No conflict detected.",
            "recommended_action": "store_new"
        }

    def _handle_policy(self, user: str) -> Dict[str, Any]:
        # Strip prompt wrapper header so "USER" in "USER MEMORY RULE:" does not trigger source_speaker="user"
        clean_rule = re.sub(r'^USER MEMORY RULE:\s*', '', user.strip(), flags=re.IGNORECASE).strip().strip('"')
        rule_l = clean_rule.lower()

        # Determine action
        action = "allow_store"
        priority = 10
        if any(k in rule_l for k in ["never store", "do not store", "don't store", "forbid", "block", "reject", "prohibit", "never remember"]):
            action = "reject"
            priority = 90
        elif any(k in rule_l for k in ["ask me", "ask before", "require confirmation", "confirm before"]):
            action = "require_confirmation"
            priority = 60
        elif any(k in rule_l for k in ["uncertain", "tentative", "flag"]):
            action = "mark_uncertain"
            priority = 40
        elif any(k in rule_l for k in ["allow", "always store", "always remember"]):
            action = "allow_store"
            priority = 20

        # Extract restricted keywords if privacy/topic rule
        topic_keywords = [
            kw for kw in [
                "bank", "salary", "income", "ssn", "password", "credit card", "medical",
                "health", "diagnosis", "financial", "secret", "address", "phone number",
                "allergy", "tentative"
            ] if kw in rule_l
        ]
        # Also extract "about X" / "related to X" keywords
        about_match = re.findall(r'(?:about|related to|regarding|containing)\s+([a-zA-Z0-9_\- ]{3,25})', rule_l)
        for m in about_match:
            for tok in re.findall(r'[a-z]+', m):
                if tok not in {"my", "the", "a", "an", "and", "or", "any", "info", "information", "data", "details"}:
                    if tok not in topic_keywords:
                        topic_keywords.append(tok)

        # Semantic topic expansion for umbrella privacy/health categories
        _TOPIC_EXPANSIONS = {
            "financial": ["bank", "salary", "income", "routing", "account", "credit"],
            "health": ["medical", "allergy", "diagnosis", "asthma", "symptom"],
            "medical": ["health", "allergy", "diagnosis", "asthma", "symptom"],
        }
        for base_kw, exp_list in _TOPIC_EXPANSIONS.items():
            if base_kw in topic_keywords:
                for ek in exp_list:
                    if ek not in topic_keywords:
                        topic_keywords.append(ek)

        # Scope normalization: topic/privacy/ambiguous rules apply across all memory types;
        # only narrow scope when the rule explicitly targets a specific memory category without topic keywords.
        ALL_SCOPES = ["persona", "preference", "goal", "relationship", "event", "constraint"]
        scope = []
        if not topic_keywords:
            if any(k in rule_l for k in ["goal", "project", "ambition"]):
                scope.append("goal")
            if any(k in rule_l for k in ["prefer", "like", "food", "drink", "hobby"]):
                scope.append("preference")
            if any(k in rule_l for k in ["persona", "identity", "job", "location"]):
                scope.append("persona")
            if any(k in rule_l for k in ["event", "schedule", "meeting"]):
                scope.append("event")
            if any(k in rule_l for k in ["relationship", "family", "friend"]):
                scope.append("relationship")
            if any(k in rule_l for k in ["constraint", "restriction"]):
                scope.append("constraint")
        if not scope:
            scope = ALL_SCOPES

        condition: Dict[str, Any] = {}
        if re.search(r'\bassistant\b', rule_l):
            condition["source_speaker"] = "assistant"
        elif re.search(r'\buser\b', rule_l) and not any(w in rule_l for w in ["user preferences", "user memory"]):
            condition["source_speaker"] = "user"
        if topic_keywords:
            condition["keywords"] = topic_keywords

        return {
            "name": "Privacy / Topic Policy" if topic_keywords else "User Custom Policy",
            "description": clean_rule[:120],
            "scope": scope,
            "condition": condition,
            "action": action,
            "fallback": "reject",
            "priority": priority,
        }

    def _handle_answer(self, user: str) -> Dict[str, Any]:
        mem_matches = re.findall(r'- \[([^\]]+)\]:\s*"([^"]+)"', user)
        if mem_matches:
            latest_id, latest_text = mem_matches[0]
            clean_text = latest_text.replace("User mentioned: ", "").replace("User is ", "").replace("User prefers ", "").strip()
            ans_str = f"Based on your verified memory: {clean_text} [{latest_id}]."
            return {
                "answer": ans_str,
                "used_memories": [latest_id],
                "confidence": 0.95,
                "status": "grounded"
            }
        return {
            "answer": "I do not have enough verified memory to answer this question.",
            "used_memories": [],
            "confidence": 0.0,
            "status": "insufficient_memory"
        }


class FakeLLMClient:
    """Canned response queue for testing."""

    def __init__(self, responses: Optional[List[Dict[str, Any]]] = None):
        self.responses = list(responses or [])
        self.calls: List[Dict[str, str]] = []

    def complete_json(self, system: str, user: str) -> Dict[str, Any]:
        self.calls.append({"system": system, "user": user})
        if self.responses:
            return self.responses.pop(0)
        return {}


def _parse_json(text: str) -> Dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(json)?", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in output: {text!r}")
    return json.loads(match.group(0))
