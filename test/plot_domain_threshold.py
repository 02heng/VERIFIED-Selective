"""
Plot per-domain F1 vs confidence threshold (65–95%, step 5%).

Usage:
  python plot_domain_threshold.py
  python plot_domain_threshold.py --results test_data_csv/domain_threshold_grid_summary.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# IEEE-style defaults for paper figures
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
        "figure.dpi": 150,
    }
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot domain threshold sensitivity curves")
    parser.add_argument(
        "--results",
        type=str,
        default="test_data_csv/domain_threshold_grid_summary.csv",
    )
    parser.add_argument("--min_threshold", type=int, default=65)
    parser.add_argument("--max_threshold", type=int, default=95)
    parser.add_argument("--output_dir", type=str, default="test_data_csv/figures")
    args = parser.parse_args()

    df = pd.read_csv(args.results)
    df = df[
        (df["threshold_pct"] >= args.min_threshold) & (df["threshold_pct"] <= args.max_threshold)
    ].copy()
    df["threshold_pct"] = df["threshold_pct"].astype(int)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Line chart: one curve per domain ---
    fig, ax = plt.subplots(figsize=(8, 5))
    domains = sorted(df["domain"].unique())
    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "h"]
    colors = plt.cm.tab10.colors

    for idx, domain in enumerate(domains):
        sub = df[df["domain"] == domain].sort_values("threshold_pct")
        ax.plot(
            sub["threshold_pct"],
            sub["F1_pct"],
            marker=markers[idx % len(markers)],
            color=colors[idx % len(colors)],
            linewidth=1.8,
            markersize=6,
            label=domain,
        )

    ax.set_xlabel("Confidence threshold (%)")
    ax.set_ylabel("F1 (%)")
    ax.set_title(f"Domain-specific threshold sensitivity ({args.min_threshold}–{args.max_threshold}%)")
    ax.set_xticks(list(range(args.min_threshold, args.max_threshold + 1, 5)))
    ax.set_ylim(0, 100)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False)
    fig.tight_layout()

    line_path = out_dir / f"domain_threshold_f1_{args.min_threshold}_{args.max_threshold}.png"
    fig.savefig(line_path, bbox_inches="tight")
    fig.savefig(out_dir / f"domain_threshold_f1_{args.min_threshold}_{args.max_threshold}.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Heatmap-style table figure ---
    pivot = df.pivot(index="domain", columns="threshold_pct", values="F1_pct").sort_index()
    pivot = pivot.reindex(columns=sorted(pivot.columns))

    fig2, ax2 = plt.subplots(figsize=(7, 4.5))
    im = ax2.imshow(pivot.values, aspect="auto", cmap="YlGn", vmin=0, vmax=100)
    ax2.set_xticks(range(len(pivot.columns)))
    ax2.set_xticklabels([f"{int(c)}%" for c in pivot.columns])
    ax2.set_yticks(range(len(pivot.index)))
    ax2.set_yticklabels(pivot.index)
    ax2.set_xlabel("Confidence threshold")
    ax2.set_ylabel("Domain")
    ax2.set_title("F1 (%) by domain and threshold")

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.iloc[i, j]
            ax2.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=8, color="black")

    cbar = fig2.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("F1 (%)")
    fig2.tight_layout()

    heatmap_path = out_dir / f"domain_threshold_f1_heatmap_{args.min_threshold}_{args.max_threshold}.png"
    fig2.savefig(heatmap_path, bbox_inches="tight")
    fig2.savefig(out_dir / f"domain_threshold_f1_heatmap_{args.min_threshold}_{args.max_threshold}.pdf", bbox_inches="tight")
    plt.close(fig2)

    # CSV slice for paper table
    table_path = out_dir / f"domain_threshold_f1_table_{args.min_threshold}_{args.max_threshold}.csv"
    pivot.round(2).to_csv(table_path, encoding="utf-8-sig")

    print(f"Saved: {line_path}")
    print(f"Saved: {heatmap_path}")
    print(f"Saved: {table_path}")


if __name__ == "__main__":
    main()
