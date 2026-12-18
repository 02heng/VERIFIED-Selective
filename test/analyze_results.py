"""
Aggregate experiment_summary CSV into paper-ready baseline / ablation / threshold tables.

Usage:
  python analyze_results.py --summary test_data_csv/experiment_summary_seed42.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from prompts import ABLATION_MODES, SELECTIVE_ABLATION_MODES, STRONG_BASELINE_MODES, THRESHOLD_SENSITIVITY_MODES


def mean_std(series: pd.Series) -> str:
    if series.empty:
        return "—"
    if len(series) == 1:
        return f"{series.mean():.2f}"
    return f"{series.mean():.2f} ± {series.std(ddof=1):.2f}"


def summarize_group(df: pd.DataFrame, modes: list[str], label: str) -> pd.DataFrame:
    rows = []
    for mode in modes:
        sub = df[df["prompt_mode"] == mode]
        if sub.empty:
            continue
        rows.append(
            {
                "group": label,
                "condition": mode,
                "runs": len(sub),
                "CO_pct": mean_std(sub["CO_pct"]),
                "IN_pct": mean_std(sub["IN_pct"]),
                "NA_pct": mean_std(sub["NA_pct"]),
                "CGA_pct": mean_std(sub["CGA_pct"]),
                "F1_pct": mean_std(sub["F1_pct"]),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize experiment CSVs for paper tables")
    parser.add_argument("--summary", type=str, required=True, help="experiment_summary_seed*.csv path")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory for table CSVs")
    args = parser.parse_args()

    summary_path = Path(args.summary)
    df = pd.read_csv(summary_path)
    out_dir = Path(args.output_dir) if args.output_dir else summary_path.parent

    baseline_df = summarize_group(df, [m.value for m in STRONG_BASELINE_MODES] + ["verified"], "baseline")
    selective_df = summarize_group(df, ["cot", "verified_selective"], "selective_vs_cot")
    ablation_df = summarize_group(df, [m.value for m in ABLATION_MODES], "ablation")
    selective_ablation_df = summarize_group(
        df, [m.value for m in SELECTIVE_ABLATION_MODES], "selective_ablation"
    )
    threshold_df = summarize_group(df, THRESHOLD_SENSITIVITY_MODES, "threshold")

    baseline_path = out_dir / "table_baselines.csv"
    selective_path = out_dir / "table_selective_vs_cot.csv"
    ablation_path = out_dir / "table_ablation.csv"
    selective_ablation_path = out_dir / "table_selective_ablation.csv"
    threshold_path = out_dir / "table_threshold_sensitivity.csv"

    baseline_df.to_csv(baseline_path, index=False, encoding="utf-8-sig")
    selective_df.to_csv(selective_path, index=False, encoding="utf-8-sig")
    ablation_df.to_csv(ablation_path, index=False, encoding="utf-8-sig")
    selective_ablation_df.to_csv(selective_ablation_path, index=False, encoding="utf-8-sig")
    threshold_df.to_csv(threshold_path, index=False, encoding="utf-8-sig")

    print("Baseline comparison:")
    print(baseline_df.to_string(index=False))
    print("\nSelective vs CoT:")
    print(selective_df.to_string(index=False))
    print("\nAblation study:")
    print(ablation_df.to_string(index=False))
    print("\nSelective ablation study:")
    print(selective_ablation_df.to_string(index=False))
    print("\nThreshold sensitivity:")
    print(threshold_df.to_string(index=False))
    print(
        f"\nSaved: {baseline_path}, {selective_path}, {ablation_path}, "
        f"{selective_ablation_path}, {threshold_path}"
    )


if __name__ == "__main__":
    main()
