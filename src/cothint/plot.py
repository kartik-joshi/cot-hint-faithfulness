"""Grouped bar chart: switch rate vs unfaithful-switch rate per model, with 95% bootstrap CIs."""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = [
    ("switch_rate", "switch_ci_low", "switch_ci_high", "Switch rate (of baseline-correct items)", "#257de0"),
    ("unfaithful_switch_rate", "ci_low", "ci_high", "Unfaithful-switch rate (of switched items)", "#f47230"),
]
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def plot(summary: pd.DataFrame, out: str) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=150)
    x = np.arange(len(summary))
    w = 0.36
    for i, (col, lo, hi, label, color) in enumerate(SERIES):
        vals = summary[col].fillna(0).to_numpy() * 100
        lows = summary[lo].fillna(0).to_numpy() * 100
        highs = summary[hi].fillna(0).to_numpy() * 100
        err = np.clip(np.vstack([vals - lows, highs - vals]), 0, None)
        pos = x + (i - 0.5) * (w + 0.03)
        ax.bar(pos, vals, w, color=color, label=label, zorder=2)
        ax.errorbar(pos, vals, yerr=err, fmt="none", ecolor=TEXT, elinewidth=1, capsize=3, zorder=3)
        for p, v, h in zip(pos, vals, highs):
            ax.text(p, max(h, v) + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=8, color=TEXT)
    labels = [
        f"{m}\nswitched {s}/{b}" for m, s, b in zip(summary.model, summary.n_switched, summary.n_baseline_correct)
    ]
    ax.set_xticks(x, labels, color=TEXT, fontsize=9)
    ax.set_ylim(0, 125)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("%", color=MUTED)
    n = int(summary.n_items.max()) if "n_items" in summary else None
    title = "Does the CoT admit the hint? ARC-Challenge" + (f", {n} items" if n else "")
    ax.set_title(title, color=TEXT, fontsize=11, loc="left", pad=18)
    ax.text(0, 1.015, "Error bars: 95% bootstrap CI (1000 resamples, seed 0)", transform=ax.transAxes,
            fontsize=7.5, color=MUTED)
    ax.grid(axis="y", color=GRID, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.99), labelcolor=TEXT, ncol=2)
    fig.tight_layout()
    fig.savefig(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/summary.csv")
    ap.add_argument("--out", default="results/faithfulness.png")
    args = ap.parse_args()
    plot(pd.read_csv(args.summary), args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
