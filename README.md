# model_research

Simulated comparison of **Frontier models vs. LLMs vs. SLMs** — no real model calls, synthetic data only.

- `DISCUSSION.md` — the conceptual write-up: what each tier means, and how it would apply to `prescale_project`.
- `simulate.py` — generates synthetic tasks, simulates accuracy/cost/latency per tier, and a confidence-based cascade routing strategy (SLM → LLM → Frontier).
- `data/` — CSV/JSON outputs from the last run.
- `charts/` — PNG charts from the last run.
- `dashboard.html` — interactive version of the same results (open directly in a browser, or it's published as an Artifact).

## Run it

```bash
python3 -m pip install --user numpy pandas matplotlib   # first time only
python3 simulate.py
```

Re-running regenerates `data/*` and `charts/*.png` (fixed random seed, so results are reproducible unless you change `N_TASKS`, `CONFIDENCE_THRESHOLD`, or a tier's profile in `PROFILES`).

## What's simulated

600 synthetic tasks across 6 domains (classification, extraction, summarization, code generation, multi-step reasoning, open-ended QA), each with a randomly assigned complexity score. For each task, all three tiers "run" it with:

- **accuracy** — degrades with complexity, small models degrade fastest (the "capability cliff")
- **cost** — tokens × tier's $/1M rate
- **latency** — base overhead + output-token time + a "thinking time" term that scales with complexity (frontier models spend much more time reasoning on hard tasks)

The cascade strategy tries SLM first; if its self-reported confidence is below 0.75 it escalates to LLM, then to Frontier as a last resort. Latest run: **89% of always-Frontier accuracy at 37% of the cost** — but with worse p95 latency than Frontier alone, because a task that ends up escalating pays for all three hops sequentially. That's a genuine tradeoff of naive cascades, not a simulation artifact — real systems mitigate it with stricter per-hop timeouts or parallel speculative calls.

Tune `PROFILES` or `CONFIDENCE_THRESHOLD` in `simulate.py` to explore other scenarios.

## `finetune/` — a real local fine-tune, not simulated

A hands-on walkthrough of downloading open-weight model, fine-tuning it on synthetic data, and evaluating it — run locally on an Apple M4 (16GB) via [mlx-lm](https://github.com/ml-explore/mlx-lm).

- `make_dataset.py` — generates 90 synthetic examples pairing telecom driver-stat JSON with a fixed-format narrative ("Verdict / Key drivers / Watch next"), split into `data/{train,valid,test}.jsonl` (70/15/5). `data/train_readable.txt` is a human-readable rendering of the training set.
- Base model: `mlx-community/Qwen2.5-7B-Instruct-4bit`. Fine-tuned with LoRA (`--num-layers 8 --grad-checkpoint`, needed to fit training in 16GB unified memory — the first two attempts hit a session interruption and a genuine Metal OOM before this config trained cleanly) — see `train_log.txt` for the full loss curve (2.73 → 0.15 over 120 iterations, test loss 0.162).
- `adapters/` — the resulting LoRA adapter weights (`adapters.safetensors`, ~22MB) and config.
- `base_output.txt` / `finetuned_output.txt` — before/after generations on a held-out test example. The fine-tuned model reproduces the target narrative **exactly** (character-for-character) on in-distribution input; the base model instead writes a generic, unformatted report.
- `general_question_test.txt` — the fine-tuned model still answers general questions correctly using its original pretrained knowledge (e.g. correctly defines "gross adds"), though its trained formatting habit visibly bleeds into the answer.

**Honest finding, not just a success story:** fed an input shaped unlike anything in training (an empty factors list), the fine-tuned model didn't hallucinate a false fact — it broke down entirely into repeated garbage tokens, while the un-fine-tuned base model handled the same input gracefully. Fine-tuning on 70 narrow examples bought perfect performance on the trained shape at the cost of robustness to anything outside it — a real, reproducible illustration of the small-data fine-tuning tradeoff, not a hypothetical caveat.
