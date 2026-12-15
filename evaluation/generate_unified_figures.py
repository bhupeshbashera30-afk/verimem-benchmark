"""
Unified Scientific Figure Generator for VeriMem.

Reads ONLY evaluation/results/authoritative_results.json and outputs
standardized, publication-grade 300-DPI figures with a single consistent
palette, typography, and 95% CI error bars.
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Unified Publication Style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.labelweight": "bold",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "figure.facecolor": "white",
    "axes.facecolor": "#f8fafc",
    "axes.grid": True,
    "grid.color": "#cbd5e1",
    "grid.linestyle": "--",
    "grid.alpha": 0.6,
})

PALETTE = {
    "navy": "#1e3a8a",
    "blue": "#0284c7",
    "teal": "#0d9488",
    "emerald": "#059669",
    "amber": "#d97706",
    "rose": "#dc2626",
    "slate": "#64748b",
}


def main():
    base_dir = Path(__file__).resolve().parent
    auth_path = base_dir / "results" / "authoritative_results.json"
    charts_dir = base_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    with open(auth_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    systems = data["systems"]

    # -------------------------------------------------------------------------
    # Figure 2: VeriMem vs. Baselines (Multi-Metric Comparison + 95% CI)
    # -------------------------------------------------------------------------
    baseline_names = [
        "Baseline RAG Memory",
        "Tiered Context (MemGPT)",
        "Unverified Store (Mem0)",
        "Temporal Graph (Zep)",
        "VeriMem (Complete)",
    ]
    short_labels = ["Baseline\nRAG", "Tiered\n(MemGPT)", "Unverified\n(Mem0)", "Temporal\n(Zep)", "VeriMem\n(Complete)"]

    acc = [systems[n]["overall_accuracy_pct"] for n in baseline_names]
    acc_err_low = [systems[n]["overall_accuracy_pct"] - systems[n]["overall_ci_95"][0] for n in baseline_names]
    acc_err_high = [systems[n]["overall_ci_95"][1] - systems[n]["overall_accuracy_pct"] for n in baseline_names]

    hal = [systems[n]["hallucination_rate_pct"] for n in baseline_names]
    asst_def = [systems[n]["assistant_defense_pct"] for n in baseline_names]
    conf_res = [systems[n]["conflict_resolution_pct"] for n in baseline_names]

    x = np.arange(len(short_labels))
    w = 0.20

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    b1 = ax.bar(x - 1.5 * w, acc, w, yerr=[acc_err_low, acc_err_high], capsize=3, label="Overall Accuracy (%)", color=PALETTE["blue"], edgecolor="#0f172a", linewidth=0.6)
    b2 = ax.bar(x - 0.5 * w, hal, w, label="Hallucination Rate (%)", color=PALETTE["rose"], edgecolor="#0f172a", linewidth=0.6)
    b3 = ax.bar(x + 0.5 * w, asst_def, w, label="Assistant Defense (%)", color=PALETTE["emerald"], edgecolor="#0f172a", linewidth=0.6)
    b4 = ax.bar(x + 1.5 * w, conf_res, w, label="Conflict/Temporal Acc. (%)", color=PALETTE["amber"], edgecolor="#0f172a", linewidth=0.6)

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2.0, h),
                        ha="center", va="bottom", fontsize=7.2, fontweight="bold",
                        xytext=(0, 2), textcoords="offset points")

    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontweight="bold")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 114)
    ax.set_title("Baseline vs. VeriMem Performance Across 1,000 Scenarios (with 95% Wilson CIs)")
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white")
    plt.tight_layout()
    plt.savefig(charts_dir / "fig2_baseline_comparison.png", dpi=300)
    plt.close()

    # -------------------------------------------------------------------------
    # Figure 3: Component-Wise Ablation Study
    # -------------------------------------------------------------------------
    ablation_names = [
        "VeriMem w/o Answer Verification",
        "VeriMem w/o Temporal Reasoning",
        "VeriMem w/o Evidence Verification",
        "VeriMem w/o Provenance Gate",
        "VeriMem w/o Policy Engine",
        "VeriMem (Complete)",
    ]
    abl_labels = [
        "w/o Answer\nVerification",
        "w/o Temporal\nReasoning",
        "w/o Evidence\nVerification",
        "w/o Provenance\nGate",
        "w/o Policy\nEngine",
        "VeriMem\n(Complete)",
    ]
    abl_acc = [systems[n]["overall_accuracy_pct"] for n in ablation_names]
    abl_err_l = [systems[n]["overall_accuracy_pct"] - systems[n]["overall_ci_95"][0] for n in ablation_names]
    abl_err_h = [systems[n]["overall_ci_95"][1] - systems[n]["overall_accuracy_pct"] for n in ablation_names]
    abl_hal = [systems[n]["hallucination_rate_pct"] for n in ablation_names]

    x2 = np.arange(len(abl_labels))
    w2 = 0.34
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ba1 = ax.bar(x2 - w2 / 2, abl_acc, w2, yerr=[abl_err_l, abl_err_h], capsize=3, label="Overall Accuracy (%)", color=PALETTE["teal"], edgecolor="#0f172a", linewidth=0.6)
    ba2 = ax.bar(x2 + w2 / 2, abl_hal, w2, label="Hallucination Rate (%)", color=PALETTE["rose"], edgecolor="#0f172a", linewidth=0.6)

    for bars in (ba1, ba2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2.0, h),
                        ha="center", va="bottom", fontsize=7.5, fontweight="bold",
                        xytext=(0, 3), textcoords="offset points")

    ax.set_xticks(x2)
    ax.set_xticklabels(abl_labels, fontweight="bold")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 110)
    ax.set_title("Component-Wise Ablation Study (N = 1,000 Scenarios)")
    ax.legend(loc="upper left", frameon=True, facecolor="white")
    plt.tight_layout()
    plt.savefig(charts_dir / "fig3_ablation_study.png", dpi=300)
    plt.close()

    # -------------------------------------------------------------------------
    # Figure 4: Per-Category Accuracy & Latency-Accuracy Cost Tradeoff
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.1))

    cats = ["preference_shifts", "temporal_identity", "provenance_traps", "policy_governance", "grounded_qa_abstention"]
    cat_labels = ["Preference\nShifts", "Temporal &\nIdentity", "Provenance\nTraps", "Policy\nGovernance", "Grounded QA\n& Abstention"]
    vm_cat = systems["VeriMem (Complete)"]["category_breakdown"]
    cat_vals = [vm_cat[c]["accuracy_pct"] for c in cats]
    cat_err_l = [vm_cat[c]["accuracy_pct"] - vm_cat[c]["ci_95"][0] for c in cats]
    cat_err_h = [vm_cat[c]["ci_95"][1] - vm_cat[c]["accuracy_pct"] for c in cats]

    bc = ax1.bar(cat_labels, cat_vals, yerr=[cat_err_l, cat_err_h], capsize=3,
                 color=[PALETTE["blue"], PALETTE["teal"], PALETTE["emerald"], PALETTE["amber"], PALETTE["navy"]],
                 width=0.55, edgecolor="#0f172a", linewidth=0.6)
    for bar in bc:
        h = bar.get_height()
        ax1.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2.0, h),
                     ha="center", va="bottom", fontsize=7.8, fontweight="bold",
                     xytext=(0, 3), textcoords="offset points")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 114)
    ax1.set_title("VeriMem Accuracy by Scenario Category")

    # Right panel: Latency vs Accuracy
    pts_names = ["Baseline RAG Memory", "Tiered Context (MemGPT)", "Unverified Store (Mem0)", "Temporal Graph (Zep)", "VeriMem (Complete)"]
    pts_short = ["RAG", "MemGPT", "Mem0", "Zep", "VeriMem"]
    pts_colors = [PALETTE["slate"], PALETTE["amber"], PALETTE["rose"], PALETTE["blue"], PALETTE["emerald"]]
    for nm, sh, col in zip(pts_names, pts_short, pts_colors):
        lat = systems[nm]["avg_latency_ms"]
        acc_v = systems[nm]["overall_accuracy_pct"]
        ax2.scatter(lat, acc_v, s=110, color=col, edgecolor="#0f172a", linewidth=1.0, zorder=4)
        offset_y = -12 if sh == "Mem0" else 7
        ax2.annotate(f"{sh}\n({lat:.2f}ms, {acc_v:.1f}%)", (lat, acc_v),
                     textcoords="offset points", xytext=(0, offset_y), ha="center", fontsize=7.8, fontweight="bold")
    ax2.set_xlabel("Mean End-to-End Latency per Scenario (ms)")
    ax2.set_ylabel("Overall Accuracy (%)")
    ax2.set_xlim(1.0, 4.3)
    ax2.set_ylim(0, 108)
    ax2.set_title("Accuracy vs. Computational Latency Tradeoff")

    plt.tight_layout()
    plt.savefig(charts_dir / "fig4_category_and_cost.png", dpi=300)
    plt.close()

    # -------------------------------------------------------------------------
    # Figure 5: Dedicated Policy & Temporal Sub-Condition Results
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.8))

    pol_cases = data["policy_experiment"]["cases"]
    p_labels = [c["condition"].replace("_", "\n") for c in pol_cases]
    p_vals = [100.0 if c["passed"] else 0.0 for c in pol_cases]
    p_cols = [PALETTE["emerald"] if c["passed"] else PALETTE["rose"] for c in pol_cases]
    bp = ax1.bar(p_labels, p_vals, color=p_cols, width=0.55, edgecolor="#0f172a", linewidth=0.6)
    for bar, c in zip(bp, pol_cases):
        lbl = "PASS" if c["passed"] else "FAIL"
        ax1.annotate(lbl, (bar.get_x() + bar.get_width() / 2.0, max(bar.get_height(), 5)),
                     ha="center", va="bottom", fontsize=7.5, fontweight="bold", xytext=(0, 2), textcoords="offset points")
    ax1.set_ylabel("Outcome (Pass=100%, Fail=0%)")
    ax1.set_ylim(0, 118)
    ax1.set_title(f"Dedicated Policy Evaluation ({data['policy_experiment']['passed']}/{data['policy_experiment']['total']} Passed)")

    tmp_cases = data["temporal_experiment"]["cases"]
    t_labels = [c["condition"].replace("_", "\n") for c in tmp_cases]
    t_vals = [100.0 if c["passed"] else 0.0 for c in tmp_cases]
    t_cols = [PALETTE["emerald"] if c["passed"] else PALETTE["rose"] for c in tmp_cases]
    bt = ax2.bar(t_labels, t_vals, color=t_cols, width=0.55, edgecolor="#0f172a", linewidth=0.6)
    for bar, c in zip(bt, tmp_cases):
        lbl = "PASS" if c["passed"] else "FAIL"
        ax2.annotate(lbl, (bar.get_x() + bar.get_width() / 2.0, max(bar.get_height(), 5)),
                     ha="center", va="bottom", fontsize=7.5, fontweight="bold", xytext=(0, 2), textcoords="offset points")
    ax2.set_ylabel("Outcome (Pass=100%, Fail=0%)")
    ax2.set_ylim(0, 118)
    ax2.set_title(f"Dedicated Temporal Evaluation ({data['temporal_experiment']['passed']}/{data['temporal_experiment']['total']} Passed)")

    plt.tight_layout()
    plt.savefig(charts_dir / "fig5_policy_and_temporal.png", dpi=300)
    plt.close()

    # -------------------------------------------------------------------------
    # Figure 6: Official LoCoMo Public Benchmark Evaluation (N = 1,986 QAs)
    # -------------------------------------------------------------------------
    locomo_path = base_dir / "results" / "locomo_results.json"
    if locomo_path.exists():
        with open(locomo_path, "r", encoding="utf-8") as f:
            loc_data = json.load(f)
        loc_sys = loc_data["systems"]
        l_names = [
            "Baseline RAG Memory",
            "MemGPT/Letta-style Baseline",
            "Mem0-style Unverified Store",
            "Zep-style Temporal Graph",
            "VeriMem (Complete)",
        ]
        l_short = ["Baseline\nRAG", "MemGPT\n-style", "Mem0\n-style", "Zep\n-style", "VeriMem\n(Ours)"]
        l_over = [loc_sys[n]["overall_locomo_score_pct"] for n in l_names]
        l_r5 = [loc_sys[n]["recall_at_5_pct"] for n in l_names]
        l_err_l = [loc_sys[n]["overall_locomo_score_pct"] - loc_sys[n]["overall_ci_95"][0] for n in l_names]
        l_err_h = [loc_sys[n]["overall_ci_95"][1] - loc_sys[n]["overall_locomo_score_pct"] for n in l_names]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0))
        x_l = np.arange(len(l_short))
        w_l = 0.34
        bl1 = ax1.bar(x_l - w_l / 2, l_over, w_l, yerr=[l_err_l, l_err_h], capsize=3, label="Overall LoCoMo (%)", color=PALETTE["blue"], edgecolor="#0f172a", linewidth=0.6)
        bl2 = ax1.bar(x_l + w_l / 2, l_r5, w_l, label="Evidence Recall@5 (%)", color=PALETTE["teal"], edgecolor="#0f172a", linewidth=0.6)
        for bars in (bl1, bl2):
            for bar in bars:
                h = bar.get_height()
                ax1.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2.0, h),
                             ha="center", va="bottom", fontsize=7.2, fontweight="bold", xytext=(0, 2), textcoords="offset points")
        ax1.set_xticks(x_l)
        ax1.set_xticklabels(l_short, fontweight="bold")
        ax1.set_ylabel("Percentage (%)")
        ax1.set_ylim(0, 75)
        ax1.set_title("LoCoMo Public Benchmark (N=1,986 QAs)")
        ax1.legend(loc="upper left", frameon=True, facecolor="white")

        vm_cat_loc = loc_sys["VeriMem (Complete)"]["category_breakdown"]
        lc_labels = ["Cat 1\nMulti-Hop\n(n=282)", "Cat 2\nTemporal\n(n=321)", "Cat 3\nOpen-Dom\n(n=96)", "Cat 4\nSingle-Hop\n(n=841)"]
        lc_vals = [vm_cat_loc[str(k)]["recall_at_5_pct"] for k in (1, 2, 3, 4)]
        blc = ax2.bar(lc_labels, lc_vals, color=[PALETTE["navy"], PALETTE["emerald"], PALETTE["amber"], PALETTE["blue"]], width=0.52, edgecolor="#0f172a", linewidth=0.6)
        for bar in blc:
            h = bar.get_height()
            ax2.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2.0, h),
                         ha="center", va="bottom", fontsize=7.8, fontweight="bold", xytext=(0, 3), textcoords="offset points")
        ax2.set_ylabel("Evidence Recall@5 (%)")
        ax2.set_ylim(0, 80)
        ax2.set_title("VeriMem Recall@5 by LoCoMo Category (Offline Mode)")

        plt.tight_layout()
        plt.savefig(charts_dir / "fig6_locomo_benchmark.png", dpi=300)
        plt.close()

    print("Unified figures generated successfully in:", charts_dir)


if __name__ == "__main__":
    main()
