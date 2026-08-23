"""
Builds a small synthetic fine-tuning dataset: driver-stat JSON -> a fixed-format
narrative summary. This is the "Stage 2 narrator" role described in DISCUSSION.md
for the telecom gross-adds pipeline -- teaching a small local model a rigid house
style that a generic instruct model won't produce on its own, so the effect of
LoRA fine-tuning is easy to see before/after.

Not real telecom data -- randomly generated factor combinations for demo purposes.
"""
import json
import os
import random

random.seed(7)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)

REGIONS = ["Midwest", "Northeast", "Southeast", "Southwest", "Pacific", "Mountain West"]
FACTORS = [
    ("5G coverage expansion", "positive"),
    ("competitor price hike", "positive"),
    ("retail store openings", "positive"),
    ("referral bonus program", "positive"),
    ("digital-only signup flow", "positive"),
    ("handset bundling discount", "positive"),
    ("port-in incentive campaign", "positive"),
    ("retail store closures", "negative"),
    ("competitor promo pricing", "negative"),
    ("network outage incidents", "negative"),
    ("regional economic downturn", "negative"),
    ("dealer commission cut", "negative"),
    ("customer service wait times", "negative"),
    ("seasonal back-to-school lull", "negative"),
]

MONTHS = [f"2026-{m:02d}" for m in range(1, 9)]


def gen_record():
    region = random.choice(REGIONS)
    period = random.choice(MONTHS)
    base = random.randint(60_000, 180_000)
    n_factors = random.choice([2, 3, 3, 4])
    chosen = random.sample(FACTORS, n_factors)
    factors = []
    for name, direction in chosen:
        mag = round(random.uniform(0.6, 5.5), 1)
        effect = mag if direction == "positive" else -mag
        factors.append({"name": name, "effect_pct": effect, "direction": direction})
    factors.sort(key=lambda f: abs(f["effect_pct"]), reverse=True)
    yoy = round(sum(f["effect_pct"] for f in factors) + random.uniform(-1, 1), 1)

    record = {
        "period": period,
        "region": region,
        "gross_adds": base,
        "yoy_change_pct": yoy,
        "top_factors": factors,
    }
    return record


def render_narrative(record):
    direction_word = "grew" if record["yoy_change_pct"] >= 0 else "declined"
    verdict = (
        f"Gross adds in {record['region']} {direction_word} {abs(record['yoy_change_pct'])}% "
        f"year-over-year in {record['period']}, to {record['gross_adds']:,}."
    )
    lines = ["**Verdict:** " + verdict, "", "**Key drivers:**"]
    for f in record["top_factors"]:
        sign = "+" if f["effect_pct"] >= 0 else ""
        clause = "pushed adds up" if f["direction"] == "positive" else "pulled adds down"
        label = f["name"][0].upper() + f["name"][1:]
        lines.append(f"- {label}: {sign}{f['effect_pct']}pp, {clause}")
    top = record["top_factors"][0]
    watch = (
        f"if {top['name']} continues at this pace, expect the trend to persist into next period"
        if top["direction"] == "positive"
        else f"{top['name']} is the largest drag -- worth a mitigation plan before next period"
    )
    watch = watch[0].upper() + watch[1:]
    lines += ["", f"**Watch next:** {watch}."]
    return "\n".join(lines)


def to_prompt(record):
    return json.dumps(record, separators=(",", ": "))


def main():
    n_total = 90
    records = [gen_record() for _ in range(n_total)]
    examples = [
        {"prompt": to_prompt(r), "completion": render_narrative(r)}
        for r in records
    ]
    random.shuffle(examples)
    train, valid, test = examples[:70], examples[70:85], examples[85:]

    for name, split in [("train", train), ("valid", valid), ("test", test)]:
        path = os.path.join(OUT, f"{name}.jsonl")
        with open(path, "w") as f:
            for ex in split:
                f.write(json.dumps(ex) + "\n")
        print(f"wrote {len(split)} examples to {path}")


if __name__ == "__main__":
    main()
