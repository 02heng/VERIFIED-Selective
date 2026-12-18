#!/usr/bin/env python3
"""
Rerun paper experiments with current domain thresholds into an isolated staging folder.

Does NOT update paper_applied_intelligence/ or overwrite test_data_csv/*_seed784739.csv.

Usage:
  set DEEPSEEK_API_KEY=...
  python run_paper_rerun_staging.py
  python run_paper_rerun_staging.py --only cot_vs_selective
  python compare_rerun_report.py
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAMP = datetime.now().strftime("%Y%m%d")
EN_OUT = ROOT / f"test_data_csv/rerun_{STAMP}"
ZH_OUT = ROOT / f"test_data_csv/chinese/rerun_{STAMP}"
LOG = EN_OUT / f"rerun_{STAMP}.log"

SEED = 784739
NUM_EXAMPLES = 1000
NUM_THREADS = 1500
EN_DATASET = "simple_qa_test_set.csv"
ZH_DATASET = "chinese_simpleqa.csv"


def log(msg: str, fh) -> None:
    print(msg)
    fh.write(msg + "\n")
    fh.flush()


def run_step(cmd: list[str], env: dict, log_fh) -> None:
    log(f"\n>>> {' '.join(cmd)}", log_fh)
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rerun threshold-affected experiments to staging dir")
    parser.add_argument(
        "--only",
        choices=["cot_vs_selective", "selective_ablation", "all"],
        default="all",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--num_threads", type=int, default=NUM_THREADS)
    args = parser.parse_args()

    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("Error: set DEEPSEEK_API_KEY before running.")

    EN_OUT.mkdir(parents=True, exist_ok=True)
    ZH_OUT.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.setdefault("PYTHONPATH", str(Path("E:/python_packages")))
    env["DEEPSEEK_API_KEY"] = api_key

    py = sys.executable
    common = [
        "--seed",
        str(args.seed),
        "--num_examples",
        str(NUM_EXAMPLES),
        "--num_threads",
        str(args.num_threads),
    ]

    with LOG.open("w", encoding="utf-8") as log_fh:
        log(f"=== Paper rerun staging seed={args.seed} ===", log_fh)
        log(f"EN output: {EN_OUT}", log_fh)
        log(f"ZH output: {ZH_OUT}", log_fh)
        log(f"NOTE: paper_applied_intelligence/ is NOT modified.", log_fh)

        if args.only in ("cot_vs_selective", "all"):
            for label, script, dataset, out_dir in [
                ("EN cot_vs_selective", "run_test.py", EN_DATASET, EN_OUT),
                ("ZH cot_vs_selective", "run_chinese_test.py", ZH_DATASET, ZH_OUT),
            ]:
                log(f"\n--- {label} (3 runs) ---", log_fh)
                run_step(
                    [
                        py,
                        str(ROOT / script),
                        "--condition",
                        "cot_vs_selective",
                        "--dataset",
                        dataset,
                        "--output_dir",
                        str(out_dir),
                        "--runs",
                        "3",
                        *common,
                    ],
                    env,
                    log_fh,
                )
                summary = out_dir / f"experiment_summary_cot_vs_selective_seed{args.seed}.csv"
                run_step(
                    [py, str(ROOT / "analyze_results.py"), "--summary", str(summary), "--output_dir", str(out_dir)],
                    env,
                    log_fh,
                )

        if args.only in ("selective_ablation", "all"):
            for label, script, dataset, out_dir in [
                ("EN selective_ablation", "run_test.py", EN_DATASET, EN_OUT),
                ("ZH selective_ablation", "run_chinese_test.py", ZH_DATASET, ZH_OUT),
            ]:
                log(f"\n--- {label} (1 run) ---", log_fh)
                run_step(
                    [
                        py,
                        str(ROOT / script),
                        "--condition",
                        "selective_ablation",
                        "--dataset",
                        dataset,
                        "--output_dir",
                        str(out_dir),
                        "--runs",
                        "1",
                        *common,
                    ],
                    env,
                    log_fh,
                )
                summary = out_dir / f"experiment_summary_selective_ablation_seed{args.seed}.csv"
                run_step(
                    [py, str(ROOT / "analyze_results.py"), "--summary", str(summary), "--output_dir", str(out_dir)],
                    env,
                    log_fh,
                )

        log("\n=== Rerun complete ===", log_fh)
        log(f"Review: python compare_rerun_report.py --stamp {STAMP}", log_fh)


if __name__ == "__main__":
    main()
