"""
Plot CoT -> VERIFIED-Selective transition matrix heatmaps from paired detailed CSVs.

Usage:
  python plot_transition_matrix.py --cot detailed_results_cot_run01_*.csv --selective detailed_results_verified_selective_run01_*.csv
  python plot_transition_matrix.py --summary test_data_csv/experiment_summary_cot_vs_selective_seed784739.csv --results_dir test_data_csv --run 1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.dpi": 150,
    }
)

STATES = ["CO", "IN", "NA"]


def label_row(row: dict) -> str:
    if row["is_correct"]:
        return "CO"
    if row["is_not_attempted"]:
        return "NA"
    return "IN"


def load_state(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.copy()
    df["state"] = df.apply(label_row, axis=1)
    return df[["problem", "state"]]


def transition_matrix(cot_path: Path, sel_path: Path) -> pd.DataFrame:
    cot = load_state(cot_path)
    sel = load_state(sel_path)
    merged = cot.merge(sel, on="problem", suffixes=("_cot", "_sel"))
    tab = pd.crosstab(merged["state_cot"], merged["state_sel"], margins=False)
    for s in STATES:
        if s not in tab.index:
            tab.loc[s] = 0
        if s not in tab.columns:
            tab[s] = 0
    return tab.loc[STATES, STATES]


def find_detailed(results_dir: Path, mode: str, run_index: int) -> Path:
    pattern = f"detailed_results_{mode}_run{run_index:02d}_*.csv"
    matches = sorted(results_dir.glob(pattern))
    if not matches:
        pattern2 = f"detailed_results_PromptMode.{mode.upper()}_run{run_index:02d}_*.csv"
        matches = sorted(results_dir.glob(pattern2))
    if not matches:
        raise FileNotFoundError(f"No detailed results for {mode} run {run_index} in {results_dir}")
    return matches[-1]


def plot_heatmap(tab: pd.DataFrame, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(tab.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(STATES)))
    ax.set_yticks(range(len(STATES)))
    ax.set_xticklabels(STATES)
    ax.set_yticklabels(STATES)
    for i in range(len(STATES)):
        for j in range(len(STATES)):
            ax.text(j, i, int(tab.values[i, j]), ha="center", va="center", color="black", fontsize=10)
    fig.colorbar(im, ax=ax, label="Count")
    ax.set_xlabel("VERIFIED-Selective")
    ax.set_ylabel("CoT")
    ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot CoT vs Selective transition matrix")
    parser.add_argument("--cot", type=str, default=None)
    parser.add_argument("--selective", type=str, default=None)
    parser.add_argument("--summary", type=str, default=None)
    parser.add_argument("--results_dir", type=str, default="test_data_csv")
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--title", type=str, default="CoT → VERIFIED-Selective")
    parser.add_argument("--output", type=str, default="test_data_csv/figures/transition_matrix.png")
    args = parser.parse_args()

    if args.cot and args.selective:
        cot_path = Path(args.cot)
        sel_path = Path(args.selective)
    else:
        results_dir = Path(args.results_dir)
        cot_path = find_detailed(results_dir, "cot", args.run)
        sel_path = find_detailed(results_dir, "verified_selective", args.run)

    tab = transition_matrix(cot_path, sel_path)
    out_path = Path(args.output)
    plot_heatmap(tab, args.title, out_path)
    csv_path = out_path.with_suffix(".csv")
    tab.to_csv(csv_path, encoding="utf-8-sig")
    print(f"Saved: {out_path}, {out_path.with_suffix('.pdf')}, {csv_path}")
    print(tab)


if __name__ == "__main__":
    main()
