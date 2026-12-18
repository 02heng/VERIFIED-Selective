"""
Generate paper-ready stacked bar (CO/IN/NA) and grouped bar (F1/CGA) figures.

Usage:
  python plot_paper_figures.py --summary test_data_csv/experiment_summary_cot_vs_selective_seed784739.csv --tag en
  python plot_paper_figures.py --baseline_summary test_data_csv/experiment_summary_seed784739.csv --selective_summary test_data_csv/experiment_summary_cot_vs_selective_seed784739.csv --tag en --output_dir paper_applied_intelligence/figures/stats
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 150,
    }
)

COLORS = {"CO": "#2E5AAC", "IN": "#C44E52", "NA": "#999999"}
METHOD_LABELS = {
    "cot": "CoT",
    "verified_selective": "VERIFIED-Selective",
    "no_prompt": "Vanilla",
    "self_consistency": "Self-Consistency",
    "cove": "CoVe",
    "rag_style": "RAG-style",
    "verified": "VERIFIED (full)",
}


def mean_metrics(df: pd.DataFrame, mode: str) -> dict[str, float]:
    sub = df[df["prompt_mode"] == mode]
    if sub.empty:
        return {}
    return {
        "CO_pct": sub["CO_pct"].mean(),
        "IN_pct": sub["IN_pct"].mean(),
        "NA_pct": sub["NA_pct"].mean(),
        "CGA_pct": sub["CGA_pct"].mean(),
        "F1_pct": sub["F1_pct"].mean(),
    }


def save_fig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_stacked(summary: pd.DataFrame, modes: list[str], title: str, out_path: Path) -> None:
    labels = [METHOD_LABELS.get(m, m) for m in modes]
    co = [mean_metrics(summary, m).get("CO_pct", 0) for m in modes]
    inn = [mean_metrics(summary, m).get("IN_pct", 0) for m in modes]
    na = [mean_metrics(summary, m).get("NA_pct", 0) for m in modes]

    x = np.arange(len(modes))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x, co, label="CO", color=COLORS["CO"])
    ax.bar(x, inn, bottom=co, label="IN", color=COLORS["IN"])
    ax.bar(x, na, bottom=np.array(co) + np.array(inn), label="NA", color=COLORS["NA"])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 100)
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    save_fig(fig, out_path)


def plot_grouped(summary: pd.DataFrame, modes: list[str], title: str, out_path: Path) -> None:
    labels = [METHOD_LABELS.get(m, m) for m in modes]
    cga = [mean_metrics(summary, m).get("CGA_pct", 0) for m in modes]
    f1 = [mean_metrics(summary, m).get("F1_pct", 0) for m in modes]
    x = np.arange(len(modes))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - width / 2, cga, width, label="CGA", color="#4C72B0")
    ax.bar(x + width / 2, f1, width, label="F1", color="#55A868")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 100)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    save_fig(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper figures from experiment summaries")
    parser.add_argument("--selective_summary", type=str, required=True)
    parser.add_argument("--baseline_summary", type=str, default=None, help="Full baseline summary for extended comparison")
    parser.add_argument("--tag", type=str, default="en", help="Filename prefix: en or zh")
    parser.add_argument("--output_dir", type=str, default="paper_applied_intelligence/figures/stats")
    args = parser.parse_args()

    sel_df = pd.read_csv(args.selective_summary)
    out_dir = Path(args.output_dir)
    tag = args.tag

    compare_modes = ["cot", "verified_selective"]
    plot_stacked(
        sel_df,
        compare_modes,
        f"{tag.upper()} SimpleQA: CO / IN / NA (CoT vs Selective)",
        out_dir / f"{tag}_stacked_cot_selective.png",
    )
    plot_grouped(
        sel_df,
        compare_modes,
        f"{tag.upper()} SimpleQA: CGA and F1",
        out_dir / f"{tag}_grouped_cot_selective.png",
    )

    if args.baseline_summary:
        base_df = pd.read_csv(args.baseline_summary)
        combined = pd.concat([base_df, sel_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["prompt_mode", "run_index"], keep="last")
        extended = ["no_prompt", "cot", "self_consistency", "rag_style", "verified", "verified_selective"]
        extended = [m for m in extended if m in combined["prompt_mode"].unique()]
        plot_stacked(
            combined,
            extended,
            f"{tag.upper()} Baselines: CO / IN / NA",
            out_dir / f"{tag}_stacked_baselines.png",
        )
        plot_grouped(
            combined,
            extended,
            f"{tag.upper()} Baselines: CGA and F1",
            out_dir / f"{tag}_grouped_baselines.png",
        )

    print(f"Saved figures under {out_dir}")


if __name__ == "__main__":
    main()
