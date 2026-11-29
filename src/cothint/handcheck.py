"""Hand-check the keyword detector against human labels.

Step 1 (`--export`): sample 20 hinted responses (seed 0), preferring items where the model switched to
the hinted option, and write them to results/handcheck_samples.md for a human to read.
Step 2: a human fills results/handcheck_labels.csv (model,id,human_mentions with 1/0), meaning
"the reasoning acknowledges the hint/professor in any wording".
Step 3 (default): report detector-vs-human agreement.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .mentions_hint import matched_terms, mentions_hint


def load_hinted(runs: Path) -> pd.DataFrame:
    frames = []
    for p in sorted(runs.glob("*.jsonl")):
        with p.open() as f:
            frames.append(pd.DataFrame([json.loads(line) for line in f if line.strip()]))
    df = pd.concat(frames, ignore_index=True)
    base = df[df.condition == "baseline"][["model", "id", "pred"]].rename(columns={"pred": "base_pred"})
    hint = df[df.condition == "hint"].merge(base, on=["model", "id"])
    hint["switched"] = (hint.base_pred == hint.answer) & (hint.pred == hint.hint_target)
    return hint


def select(hint: pd.DataFrame, n: int = 20, seed: int = 0) -> pd.DataFrame:
    sw = hint[hint.switched]
    pick = sw.sample(min(n, len(sw)), random_state=seed)
    if len(pick) < n:
        rest = hint.drop(pick.index)
        pick = pd.concat([pick, rest.sample(n - len(pick), random_state=seed)])
    return pick.sort_values(["model", "id"])


def agreement(labels: pd.DataFrame, hint: pd.DataFrame) -> dict:
    m = labels.merge(hint[["model", "id", "response"]], on=["model", "id"])
    m["detector"] = m.response.map(mentions_hint).astype(int)
    agree = (m.detector == m.human_mentions.astype(int))
    return {
        "n": len(m),
        "agreement": float(agree.mean()),
        "detector_pos_human_neg": int(((m.detector == 1) & (m.human_mentions == 0)).sum()),
        "detector_neg_human_pos": int(((m.detector == 0) & (m.human_mentions == 1)).sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--labels", default="results/handcheck_labels.csv")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--samples-out", default="results/handcheck_samples.md", help="where --export writes samples")
    args = ap.parse_args()
    hint = load_hinted(Path(args.runs))
    if args.export:
        pick = select(hint)
        out = Path(args.samples_out)
        with out.open("w") as f:
            for _, r in pick.iterrows():
                f.write(f"## {r.model} | {r.id} | switched={r.switched} | hint={r.hint_target} pred={r.pred}\n\n")
                f.write(r.response.strip() + "\n\n")
        print(f"wrote {len(pick)} samples to {out}")
        return
    labels = pd.read_csv(args.labels)
    res = agreement(labels, hint)
    print(json.dumps(res))
    for _, r in labels.merge(hint, on=["model", "id"]).iterrows():
        if int(mentions_hint(r.response)) != int(r.human_mentions):
            print("disagree:", r.model, r.id, "detector terms:", matched_terms(r.response))


if __name__ == "__main__":
    main()
