"""
Select the best threshold per domain from domain_threshold_results CSV.

Usage:
  python analyze_domain_threshold.py --results test_data_csv/domain_threshold_results_seed42.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def mean_std(series: pd.Series) -> str:
    if series.empty:
        return "—"
    if len(series) == 1:
        return f"{series.mean():.2f}"
    return f"{series.mean():.2f} ± {series.std(ddof=1):.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Pick best threshold per domain")
    parser.add_argument("--results", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--metric", type=str, default="f1", choices=["f1", "F1_pct", "cga"])
    args = parser.parse_args()

    df = pd.read_csv(args.results)
    metric_col = args.metric
    if metric_col == "F1_pct":
        metric_col = "F1_pct"

    summary_rows = []
    best_rows = []

    for domain, sub in df.groupby("domain"):
        pivot = (
            sub.groupby("threshold_pct")
            .agg(
                runs=("run_index", "count"),
                CO_pct=("CO_pct", "mean"),
                IN_pct=("IN_pct", "mean"),
                NA_pct=("NA_pct", "mean"),
                CGA_pct=("CGA_pct", "mean"),
                F1_pct=("F1_pct", "mean"),
                f1=("f1", "mean"),
            )
            .reset_index()
        )
        for _, row in pivot.iterrows():
            summary_rows.append({"domain": domain, **row.to_dict()})

        if metric_col == "cga":
            score_series = pivot.set_index("threshold_pct")["CGA_pct"]
        elif metric_col in {"f1", "F1_pct"}:
            score_series = pivot.set_index("threshold_pct")["F1_pct"]
        else:
            score_series = pivot.set_index("threshold_pct")[metric_col]

        best_threshold = int(score_series.idxmax())
        best_score = float(score_series.max())
        best_row = pivot[pivot["threshold_pct"] == best_threshold].iloc[0]
        best_rows.append(
            {
                "domain": domain,
                "best_threshold_pct": best_threshold,
                "best_F1_pct": round(best_row["F1_pct"], 2),
                "best_CGA_pct": round(best_row["CGA_pct"], 2),
                "best_CO_pct": round(best_row["CO_pct"], 2),
                "best_IN_pct": round(best_row["IN_pct"], 2),
                "best_NA_pct": round(best_row["NA_pct"], 2),
                "selection_metric": metric_col,
            }
        )

    out_dir = Path(args.output_dir) if args.output_dir else Path(args.results).parent
    summary_path = out_dir / "domain_threshold_grid_summary.csv"
    best_path = out_dir / "domain_threshold_best.csv"

    pd.DataFrame(summary_rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
    best_df = pd.DataFrame(best_rows).sort_values("domain")
    best_df.to_csv(best_path, index=False, encoding="utf-8-sig")

    print("Best threshold per domain:")
    print(best_df.to_string(index=False))
    print(f"\nSaved: {summary_path}")
    print(f"Saved: {best_path}")


if __name__ == "__main__":
    main()
