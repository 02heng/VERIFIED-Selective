#!/usr/bin/env python3
"""Run 0-100% threshold sweep (step 5%) for EN+ZH, then plot sensitivity figures."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="0-100 threshold sweep + plot")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=1, help="Runs per (domain, threshold); use 1 for full 0-100 sweep")
    parser.add_argument("--target", type=int, default=100, help="Questions per domain")
    parser.add_argument("--thresholds", type=str, default="0-100:5")
    parser.add_argument("--model", type=str, default="deepseek-v4-flash")
    parser.add_argument("--num_threads", type=int, default=1500)
    parser.add_argument("--output_dir", type=str, default="test_data_csv/threshold_study_0_100")
    parser.add_argument("--skip_run", action="store_true", help="Only plot from existing CSVs")
    args = parser.parse_args()

    out = Path(args.output_dir)
    py = sys.executable

    if not args.skip_run:
        cmd = [
            py,
            str(ROOT / "run_domain_threshold_study.py"),
            "--locale",
            "both",
            "--seed",
            str(args.seed),
            "--runs",
            str(args.runs),
            "--target",
            str(args.target),
            "--thresholds",
            args.thresholds,
            "--prompt_mode",
            "verified_selective",
            "--output_dir",
            str(out),
            "--model",
            args.model,
            "--num_threads",
            str(args.num_threads),
        ]
        print(">>>", " ".join(cmd))
        subprocess.run(cmd, cwd=str(ROOT), check=True)

        for loc in ("en", "zh"):
            results = out / loc / f"domain_threshold_results_verified_selective_seed{args.seed}.csv"
            if not results.exists():
                continue
        subprocess.run(
            [
                py,
                str(ROOT / "generate_domain_threshold_report.py"),
                "--output_dir",
                str(out),
                "--seed",
                str(args.seed),
                "--min_threshold",
                "0",
                "--max_threshold",
                "100",
            ],
            cwd=str(ROOT),
            check=True,
        )

    fig_out = ROOT.parent / "paper_applied_intelligence/figures/stats/threshold_sensitivity_0_100"
    plot_cmd = [
        py,
        str(ROOT / "plot_threshold_sensitivity_0_100.py"),
        "--en_grid",
        str(out / "en/domain_threshold_grid_summary.csv"),
        "--zh_grid",
        str(out / "zh/domain_threshold_grid_summary.csv"),
        "--en_pilot_grid",
        str(ROOT / "test_data_csv/threshold_study_selective/en/domain_threshold_grid_summary.csv"),
        "--zh_pilot_grid",
        str(ROOT / "test_data_csv/threshold_study_selective/zh/domain_threshold_grid_summary.csv"),
        "--output_dir",
        str(fig_out),
        "--seed",
        str(args.seed),
    ]
    print(">>>", " ".join(plot_cmd))
    subprocess.run(plot_cmd, cwd=str(ROOT), check=True)


if __name__ == "__main__":
    main()
