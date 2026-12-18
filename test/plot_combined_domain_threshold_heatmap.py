"""
EN + ZH domain x threshold F1 heatmaps for paper.

Usage (split, one full-width figure per locale):
  python plot_combined_domain_threshold_heatmap.py \\
    --en_grid test_data_csv/threshold_study_selective/en/domain_threshold_grid_summary.csv \\
    --zh_grid test_data_csv/threshold_study_selective/zh/domain_threshold_grid_summary.csv \\
    --split \\
    --output_en paper_applied_intelligence/figures/stats/en_domain_threshold_heatmap.png \\
    --output_zh paper_applied_intelligence/figures/stats/zh_domain_threshold_heatmap.png

Usage (legacy combined vertical stack):
  python plot_combined_domain_threshold_heatmap.py ... --output paper_applied_intelligence/figures/stats/domain_threshold_heatmap_combined.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from domain_utils_zh import bilingual_domain_label


def setup_cjk_font() -> str:
    candidates = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "Arial Unicode MS",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    plt.rcParams["axes.unicode_minus"] = False
    return "DejaVu Sans"


def load_pivot(grid_path: Path) -> pd.DataFrame:
    df = pd.read_csv(grid_path)
    val_col = "F1_pct" if "F1_pct" in df.columns else "f1"
    pivot = (
        df.groupby(["domain", "threshold_pct"])[val_col]
        .mean()
        .reset_index()
        .pivot(index="domain", columns="threshold_pct", values=val_col)
        .sort_index()
    )
    return pivot


def save_single_heatmap(
    pivot: pd.DataFrame,
    *,
    title: str,
    y_labels: list[str],
    output: Path,
) -> None:
    n_rows = len(pivot)
    fig_w = 9.0
    fig_h = max(4.5, n_rows * 0.55 + 2.0)
    fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h))
    im = plot_heatmap_panel(
        ax,
        pivot,
        title=title,
        y_labels=y_labels,
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("F1 (%)")
    fig.subplots_adjust(left=0.28, right=0.90, top=0.94, bottom=0.08)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}")
    print(f"Saved {output.with_suffix('.pdf')}")


def plot_heatmap_panel(
    ax: plt.Axes,
    pivot: pd.DataFrame,
    *,
    title: str,
    y_labels: list[str],
    show_values: bool = True,
) -> plt.Axes:
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlGnBu", vmin=0, vmax=100)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{int(c)}" for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(y_labels, fontsize=7.5)
    ax.set_xlabel("Threshold (%)")
    ax.set_ylabel("Domain")
    ax.set_title(title, fontsize=10)
    if show_values:
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                val = pivot.iloc[i, j]
                if pd.notna(val):
                    ax.text(
                        j,
                        i,
                        f"{val:.1f}",
                        ha="center",
                        va="center",
                        fontsize=6,
                        color="black" if val > 55 else "white",
                    )
    return im


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--en_grid", type=str, required=True)
    parser.add_argument("--zh_grid", type=str, required=True)
    parser.add_argument("--output", type=str, default=None, help="Combined vertical-stack output path")
    parser.add_argument("--output_en", type=str, default=None, help="Standalone EN heatmap path")
    parser.add_argument("--output_zh", type=str, default=None, help="Standalone ZH heatmap path")
    parser.add_argument(
        "--split",
        action="store_true",
        help="Write separate EN and ZH figures (requires --output_en and --output_zh)",
    )
    parser.add_argument("--en_title", type=str, default="EN SimpleQA (VERIFIED-Selective)")
    parser.add_argument("--zh_title", type=str, default="ZH ChineseSimpleQA (VERIFIED-Selective)")
    args = parser.parse_args()

    setup_cjk_font()

    en_pivot = load_pivot(Path(args.en_grid))
    zh_pivot = load_pivot(Path(args.zh_grid))
    zh_labels = [bilingual_domain_label(d, multiline=True) for d in zh_pivot.index]

    if args.split:
        if not args.output_en or not args.output_zh:
            parser.error("--split requires --output_en and --output_zh")
        save_single_heatmap(
            en_pivot,
            title=f"{args.en_title}: domain threshold F1 (%)",
            y_labels=list(en_pivot.index),
            output=Path(args.output_en),
        )
        save_single_heatmap(
            zh_pivot,
            title=f"{args.zh_title}: domain threshold F1 (%)",
            y_labels=zh_labels,
            output=Path(args.output_zh),
        )
        return

    if not args.output:
        parser.error("Provide --output for combined figure, or --split with --output_en/--output_zh")

    n_en = len(en_pivot)
    n_zh = len(zh_pivot)
    panel_h = 0.52
    fig_w = 9.0
    fig_h = max(8.0, (n_en + n_zh) * panel_h + 2.5)
    fig, axes = plt.subplots(2, 1, figsize=(fig_w, fig_h))

    im = plot_heatmap_panel(
        axes[0],
        en_pivot,
        title=f"{args.en_title}: domain threshold F1 (%)",
        y_labels=list(en_pivot.index),
    )
    plot_heatmap_panel(
        axes[1],
        zh_pivot,
        title=f"{args.zh_title}: domain threshold F1 (%)",
        y_labels=zh_labels,
    )

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
    cbar.set_label("F1 (%)")
    fig.subplots_adjust(left=0.22, right=0.88, top=0.96, bottom=0.06, hspace=0.45)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")
    print(f"Saved {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
