"""Fetch ARC-Challenge test and write a fixed seeded sample to JSONL."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

LETTERS = "ABCDEFGH"


def normalize(row: dict) -> dict:
    """Map an ARC row to {id, question, labels, choices, answer}; numeric labels become letters."""
    labels = list(row["choices"]["label"])
    texts = list(row["choices"]["text"])
    key = row["answerKey"]
    if all(lab.isdigit() for lab in labels):
        mapping = {lab: LETTERS[int(lab) - 1] for lab in labels}
        labels = [mapping[lab] for lab in labels]
        key = mapping[key]
    return {"id": row["id"], "question": row["question"], "labels": labels, "choices": texts, "answer": key}


def sample_rows(rows: list[dict], n: int, seed: int) -> list[dict]:
    idx = random.Random(seed).sample(range(len(rows)), n)
    return [normalize(rows[i]) for i in idx]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/arc200.jsonl")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from datasets import load_dataset

    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test", cache_dir="data/hf", token=False)  # public dataset; ignore any stale local token
    rows = [dict(r) for r in ds]
    sample = sample_rows(rows, args.n, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in sample:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(sample)} of {len(rows)} questions to {out}")


if __name__ == "__main__":
    main()
