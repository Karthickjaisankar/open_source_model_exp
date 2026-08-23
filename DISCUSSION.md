# Frontier Models vs. LLMs vs. SLMs

## The three categories

**Frontier model** — the largest, most capable models a lab currently ships (Claude Opus 5, GPT-5-class, Gemini Ultra-class). Trained on massive compute budgets, strongest at open-ended reasoning, long-horizon agentic work, and novel/ambiguous tasks. Expensive per token, higher latency (especially with extended thinking), API-only — nobody runs these on a laptop.

**LLM (mid-size / "workhorse")** — capable general-purpose models below the frontier tier (Claude Sonnet-class, Llama-70B-class, GPT-4o-mini-class). Handle the large majority of everyday tasks — summarization, extraction, classification, drafting — at a fraction of frontier cost and latency. Some are open-weight and self-hostable.

**SLM (small language model)** — roughly hundreds of millions to a few billion parameters (Claude Haiku-class, Phi-3-mini, Llama-3.2-1B/3B, Gemma-2B). Narrow but fast and cheap, often runs on-device or on a single GPU/CPU. Falls off sharply on anything requiring multi-step reasoning, but excels at well-defined, repetitive tasks.

## Why the distinction matters in practice

The three tiers trade off along the same three axes: **capability ceiling, cost per token, and latency**. Nobody picks the biggest model by default in production — routing the right task to the right tier is the actual engineering problem. Two patterns show up constantly:

1. **Cost-quality tradeoff** — for a fixed accuracy bar, the cheapest tier that clears it wins. Frontier models are reserved for tasks that genuinely need them.
2. **Cascade / routing** — send every request to the cheapest tier first; escalate to the next tier only when the small model signals low confidence (or fails a validation check). This can cut blended cost by 80%+ while keeping quality close to always-frontier, because most real-world tasks are easy.

## Where this would fit in the prescale_project

That project currently does zero language-model inference — the pressure-film analysis in `analysis.py`/`clusters.py` is deterministic numpy math, and the `EMERGENT_LLM_KEY` in `storage.py` only authenticates object storage. If it grew a "narrate this inspection in plain English" feature (e.g. auto-summarizing a PDF report), the natural design would be:

- **SLM**: classify/tag a region ("high tilt", "centered", "low flatness") from the already-computed numeric fields — cheap, fast, no reasoning needed.
- **LLM**: draft the per-region paragraph summary in `pdf_report.py` from structured stats — good quality, low cost, runs at report-generation time for every job.
- **Frontier**: reserved for free-form Q&A about an inspection ("why does this look different from last month's run on the same die?") where the user asks something open-ended and the model needs to reason across multiple documents.

## What the simulation demonstrates

Real benchmark numbers for every model/task combination aren't available here, so `simulate.py` generates **synthetic data** that encodes the qualitative pattern everyone observes in practice:

- Accuracy degrades with task complexity for every tier, but small models degrade *much faster* than frontier models (a "capability cliff").
- Cost and latency scale with tier size roughly the same way at every complexity level (frontier is expensive regardless of whether the task was easy).
- A confidence-based cascade (try SLM → escalate to LLM → escalate to Frontier only on failure) approximates frontier-level accuracy at a small fraction of always-frontier cost.

See `README.md` for how to run it, and `charts/` / `dashboard.html` for the results.
