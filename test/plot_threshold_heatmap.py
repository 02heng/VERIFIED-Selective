"""Plot domain x threshold F1 heatmap from threshold study grid summary."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

plt.rcParams.update({"font.size": 9, "figure.dpi": 150})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--title", type=str, default="Domain threshold F1 (%)")
    args = parser.parse_args()

    df = pd.read_csv(args.grid)
    if "mean_f1_pct" in df.columns:
        val_col = "mean_f1_pct"
    elif "F1_pct" in df.columns:
        val_col = "F1_pct"
    else:
        val_col = "f1_pct" if "f1_pct" in df.columns else df.columns[-1]

    pivot = df.pivot_table(index="domain", columns="threshold_pct", values=val_col, aggfunc="mean")
    pivot = pivot.sort_index()

    fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(pivot))))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlGnBu")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([str(int(c)) for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)
    ax.set_xlabel("Threshold (%)")
    ax.set_ylabel("Domain")
    ax.set_title(args.title)
    fig.colorbar(im, ax=ax, label="F1 (%)")
    fig.tight_layout()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
