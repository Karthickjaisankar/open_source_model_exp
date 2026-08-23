"""
Synthetic simulation comparing Frontier / LLM / SLM model tiers.

No real model calls are made -- this generates synthetic per-task results
that encode the qualitative pattern observed in practice:
  - accuracy degrades with task complexity, small models degrade fastest
    ("capability cliff")
  - cost and latency scale with tier size roughly independent of complexity
  - a confidence-based cascade (SLM -> LLM -> Frontier) approximates
    frontier-level accuracy at a fraction of always-frontier cost

Outputs:
  data/tasks_simulated.csv   per-task, per-tier results
  data/cascade_results.csv   per-task cascade routing trace
  data/summary.json          aggregated metrics (also embedded in dashboard.html)
  charts/*.png               four comparison charts
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
CHART_DIR = os.path.join(HERE, "charts")

N_TASKS = 600
CONFIDENCE_THRESHOLD = 0.75

# ---------------------------------------------------------------------------
# Model tier profiles
# ---------------------------------------------------------------------------
PROFILES = {
    "SLM": {
        "example": "Claude Haiku-class / Phi-3-mini / Llama-3.2-3B",
        "capability_ceiling": 0.80,
        "decay_k": 0.90,
        "decay_p": 2.2,
        "cost_per_1m_usd": 0.20,
        "base_latency_ms": 80,
        "latency_per_1k_out_ms": 15,
        "thinking_ms_per_complexity": 200,
        "context_window": 32_000,
    },
    "LLM": {
        "example": "Claude Sonnet-class / Llama-70B / GPT-4o-mini-class",
        "capability_ceiling": 0.93,
        "decay_k": 0.35,
        "decay_p": 1.8,
        "cost_per_1m_usd": 3.0,
        "base_latency_ms": 250,
        "latency_per_1k_out_ms": 40,
        "thinking_ms_per_complexity": 1500,
        "context_window": 200_000,
    },
    "Frontier": {
        "example": "Claude Opus-class / GPT-5-class / Gemini Ultra-class",
        "capability_ceiling": 0.985,
        "decay_k": 0.12,
        "decay_p": 1.6,
        "cost_per_1m_usd": 15.0,
        "base_latency_ms": 600,
        "latency_per_1k_out_ms": 90,
        "thinking_ms_per_complexity": 5000,
        "context_window": 1_000_000,
    },
}
TIERS = list(PROFILES.keys())

DOMAINS = [
    ("classification", 0.15),
    ("extraction", 0.20),
    ("summarization", 0.30),
    ("code_generation", 0.65),
    ("multi_step_reasoning", 0.85),
    ("open_ended_qa", 0.55),
]


# ---------------------------------------------------------------------------
# Task generation
# ---------------------------------------------------------------------------
def generate_tasks(n):
    domain_names = [d[0] for d in DOMAINS]
    domain_bias = np.array([d[1] for d in DOMAINS])
    domain_idx = RNG.integers(0, len(DOMAINS), size=n)
    domains = np.array(domain_names)[domain_idx]
    bias = domain_bias[domain_idx]

    # complexity clusters around each domain's typical difficulty, with spread
    complexity = np.clip(RNG.normal(bias, 0.15, size=n), 0.02, 1.0)
    input_tokens = np.round(200 + complexity * 1800 + RNG.normal(0, 150, size=n)).clip(50, None)
    output_tokens = np.round(50 + complexity * 950 + RNG.normal(0, 100, size=n)).clip(20, None)

    return pd.DataFrame({
        "task_id": np.arange(n),
        "domain": domains,
        "complexity": complexity,
        "input_tokens": input_tokens.astype(int),
        "output_tokens": output_tokens.astype(int),
    })


def simulate_tier(tasks, tier):
    p = PROFILES[tier]
    complexity = tasks["complexity"].values
    raw_acc = p["capability_ceiling"] - p["decay_k"] * complexity ** p["decay_p"]
    accuracy = np.clip(raw_acc + RNG.normal(0, 0.03, size=len(tasks)), 0, 1)
    # self-reported confidence: correlated with true accuracy but noisier
    confidence = np.clip(accuracy + RNG.normal(0, 0.06, size=len(tasks)), 0, 1)

    total_tokens = tasks["input_tokens"].values + tasks["output_tokens"].values
    cost_usd = total_tokens / 1e6 * p["cost_per_1m_usd"]
    latency_ms = (
        p["base_latency_ms"]
        + tasks["output_tokens"].values / 1000 * p["latency_per_1k_out_ms"]
        + complexity * p["thinking_ms_per_complexity"]
        + RNG.normal(0, p["base_latency_ms"] * 0.1, size=len(tasks))
    ).clip(min=10)

    return pd.DataFrame({
        "task_id": tasks["task_id"].values,
        "tier": tier,
        "accuracy": accuracy,
        "confidence": confidence,
        "cost_usd": cost_usd,
        "latency_ms": latency_ms,
    })


# ---------------------------------------------------------------------------
# Cascade routing: try SLM -> escalate to LLM -> escalate to Frontier
# ---------------------------------------------------------------------------
def simulate_cascade(tasks, per_tier):
    lookup = {t: per_tier[t].set_index("task_id") for t in TIERS}
    rows = []
    for tid in tasks["task_id"]:
        cost = 0.0
        latency = 0.0
        path = []
        final_tier, final_acc = None, None
        for tier in ["SLM", "LLM", "Frontier"]:
            row = lookup[tier].loc[tid]
            cost += row["cost_usd"]
            latency += row["latency_ms"]
            path.append(tier)
            if row["confidence"] >= CONFIDENCE_THRESHOLD or tier == "Frontier":
                final_tier, final_acc = tier, row["accuracy"]
                break
        rows.append({
            "task_id": tid,
            "resolved_at": final_tier,
            "hops": len(path),
            "final_accuracy": final_acc,
            "total_cost_usd": cost,
            "total_latency_ms": latency,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
COLORS = {"SLM": "#2563eb", "LLM": "#7c3aed", "Frontier": "#dc2626", "Cascade": "#059669"}


def chart_accuracy_vs_complexity(df):
    fig, ax = plt.subplots(figsize=(7, 5))
    bins = np.linspace(0, 1, 11)
    df = df.copy()
    df["bin"] = pd.cut(df["complexity"], bins, include_lowest=True)
    for tier in TIERS:
        sub = df[df["tier"] == tier]
        grouped = sub.groupby("bin", observed=True)["accuracy"]
        mean = grouped.mean()
        std = grouped.std()
        x = [iv.mid for iv in mean.index]
        ax.plot(x, mean.values, label=tier, color=COLORS[tier], marker="o", linewidth=2)
        ax.fill_between(x, (mean - std).clip(lower=0), (mean + std).clip(upper=1),
                         color=COLORS[tier], alpha=0.12)
    ax.set_xlabel("Task complexity")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy vs. task complexity (±1 std band)\nsmall models hit a capability cliff on hard tasks")
    ax.set_ylim(0, 1.02)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "accuracy_vs_complexity.png"), dpi=150)
    plt.close(fig)


def chart_cost_latency_pareto(df):
    fig, ax = plt.subplots(figsize=(7, 5))
    agg = df.groupby("tier").agg(cost=("cost_usd", "mean"), latency=("latency_ms", "mean"),
                                  accuracy=("accuracy", "mean")).reindex(TIERS)
    for tier, row in agg.iterrows():
        ax.scatter(row["latency"], row["cost"] * 1000, s=row["accuracy"] * 3000,
                   color=COLORS[tier], alpha=0.7, edgecolor="white", linewidth=1.5, label=tier)
        ax.annotate(f"{tier}\nacc={row['accuracy']:.2f}", (row["latency"], row["cost"] * 1000),
                    textcoords="offset points", xytext=(12, 8), fontsize=9)
    ax.set_xlabel("Mean latency (ms)")
    ax.set_ylabel("Mean cost per task ($ / 1000 tasks)")
    ax.set_title("Cost vs. latency per tier\n(bubble size = mean accuracy)")
    fig.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "cost_vs_latency_pareto.png"), dpi=150)
    plt.close(fig)


def chart_strategy_comparison(strategy_summary):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    names = strategy_summary["strategy"].tolist()
    colors = [COLORS.get(n, "#64748b") for n in names]

    axes[0].bar(names, strategy_summary["mean_accuracy"], color=colors)
    axes[0].set_title("Mean accuracy")
    axes[0].set_ylim(0, 1.05)

    axes[1].bar(names, strategy_summary["total_cost_usd"], color=colors)
    axes[1].set_title(f"Total cost, {N_TASKS} tasks ($)")

    axes[2].bar(names, strategy_summary["p95_latency_ms"], color=colors)
    axes[2].set_title("p95 latency (ms)")

    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
    fig.suptitle("Always-SLM vs. Always-LLM vs. Always-Frontier vs. Cascade routing")
    fig.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "strategy_comparison.png"), dpi=150)
    plt.close(fig)


def chart_escalation_breakdown(cascade_df):
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    counts = cascade_df["resolved_at"].value_counts().reindex(TIERS).fillna(0)
    colors = [COLORS[t] for t in counts.index]
    wedges, _, autotexts = ax.pie(counts.values, labels=counts.index, colors=colors,
                                   autopct="%1.0f%%", startangle=90,
                                   wedgeprops={"edgecolor": "white", "linewidth": 2})
    ax.set_title(f"Cascade routing: where tasks resolved\n(confidence threshold = {CONFIDENCE_THRESHOLD})")
    fig.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "escalation_breakdown.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(CHART_DIR, exist_ok=True)

    tasks = generate_tasks(N_TASKS)
    per_tier = {tier: simulate_tier(tasks, tier) for tier in TIERS}
    all_results = pd.concat(
        [tasks.merge(per_tier[t], on="task_id").assign(tier=t) for t in TIERS],
        ignore_index=True,
    )
    all_results.to_csv(os.path.join(DATA_DIR, "tasks_simulated.csv"), index=False)

    cascade_df = simulate_cascade(tasks, per_tier)
    cascade_df.to_csv(os.path.join(DATA_DIR, "cascade_results.csv"), index=False)

    # strategy comparison: always-X vs cascade
    rows = []
    for tier in TIERS:
        sub = per_tier[tier]
        rows.append({
            "strategy": tier,
            "mean_accuracy": sub["accuracy"].mean(),
            "total_cost_usd": sub["cost_usd"].sum(),
            "p95_latency_ms": np.percentile(sub["latency_ms"], 95),
        })
    rows.append({
        "strategy": "Cascade",
        "mean_accuracy": cascade_df["final_accuracy"].mean(),
        "total_cost_usd": cascade_df["total_cost_usd"].sum(),
        "p95_latency_ms": np.percentile(cascade_df["total_latency_ms"], 95),
    })
    strategy_summary = pd.DataFrame(rows)

    chart_accuracy_vs_complexity(all_results)
    chart_cost_latency_pareto(all_results)
    chart_strategy_comparison(strategy_summary)
    chart_escalation_breakdown(cascade_df)

    frontier_cost = strategy_summary.loc[strategy_summary.strategy == "Frontier", "total_cost_usd"].iloc[0]
    cascade_cost = strategy_summary.loc[strategy_summary.strategy == "Cascade", "total_cost_usd"].iloc[0]
    frontier_acc = strategy_summary.loc[strategy_summary.strategy == "Frontier", "mean_accuracy"].iloc[0]
    cascade_acc = strategy_summary.loc[strategy_summary.strategy == "Cascade", "mean_accuracy"].iloc[0]

    summary = {
        "n_tasks": N_TASKS,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "profiles": PROFILES,
        "domains": [d[0] for d in DOMAINS],
        "strategy_summary": strategy_summary.round(6).to_dict(orient="records"),
        "escalation_breakdown": cascade_df["resolved_at"].value_counts().reindex(TIERS).fillna(0).astype(int).to_dict(),
        "headline": {
            "cascade_cost_savings_pct": round((1 - cascade_cost / frontier_cost) * 100, 1),
            "cascade_accuracy_vs_frontier_pct": round(cascade_acc / frontier_acc * 100, 1),
        },
        "accuracy_vs_complexity_binned": {
            tier: [
                {"complexity_mid": float(iv.mid), "mean_accuracy": float(v)}
                for iv, v in all_results[all_results.tier == tier]
                    .assign(bin=pd.cut(all_results[all_results.tier == tier]["complexity"], np.linspace(0, 1, 11), include_lowest=True))
                    .groupby("bin", observed=True)["accuracy"].mean().items()
            ]
            for tier in TIERS
        },
    }

    # wide-format full dataset (one row per task, one block per tier) so a
    # client-side dashboard can recompute cascade routing at any threshold
    # without re-running the simulation.
    wide = tasks[["task_id", "domain", "complexity"]].copy()
    wide["complexity"] = wide["complexity"].round(4)
    full_dataset = []
    for _, row in wide.iterrows():
        tid = row["task_id"]
        rec = {"id": int(tid), "domain": row["domain"], "c": float(row["complexity"])}
        for tier in TIERS:
            trow = per_tier[tier][per_tier[tier]["task_id"] == tid].iloc[0]
            rec[tier.lower()] = {
                "acc": round(float(trow["accuracy"]), 4),
                "conf": round(float(trow["confidence"]), 4),
                "cost": round(float(trow["cost_usd"]), 6),
                "lat": round(float(trow["latency_ms"]), 2),
            }
        full_dataset.append(rec)
    summary["full_dataset"] = full_dataset
    with open(os.path.join(DATA_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Simulated {N_TASKS} tasks across {len(TIERS)} tiers.")
    print(strategy_summary.to_string(index=False))
    print(f"\nCascade routing: {summary['headline']['cascade_accuracy_vs_frontier_pct']}% of "
          f"always-Frontier accuracy at {summary['headline']['cascade_cost_savings_pct']}% lower cost.")
    print(f"Escalation breakdown: {summary['escalation_breakdown']}")
    print(f"\nWrote data/tasks_simulated.csv, data/cascade_results.csv, data/summary.json")
    print(f"Wrote charts/*.png")


if __name__ == "__main__":
    main()
