"""
Run baseline comparison (1000 questions, 3 runs) on EN + ZH full datasets.

Usage:
  python run_baseline_1000.py
  python run_baseline_1000.py --seed 123456
"""

from __future__ import annotations

import argparse
import os
import random
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="EN/ZH baseline study with 1000 examples")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (auto-generated if omitted)")
    parser.add_argument("--num_examples", type=int, default=1000)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--num_threads", type=int, default=1500)
    parser.add_argument("--en_dataset", type=str, default="simple_qa_test_set.csv")
    parser.add_argument("--zh_dataset", type=str, default="chinese_simpleqa.csv")
    parser.add_argument("--en_output_dir", type=str, default="test_data_csv")
    parser.add_argument("--zh_output_dir", type=str, default="test_data_csv/chinese")
    args = parser.parse_args()

    seed = args.seed if args.seed is not None else random.randint(1, 999_999)
    root = Path(__file__).resolve().parent
    log_path = Path(args.en_output_dir) / f"baseline_1000_seed{seed}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        print(msg)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    log(f"=== Baseline 1000 study seed={seed} ===")
    log(f"EN dataset: {args.en_dataset}, ZH dataset: {args.zh_dataset}")
    log(f"num_examples={args.num_examples}, runs={args.runs}, num_threads={args.num_threads}")

    py = sys.executable
    common = [
        "--condition",
        "baselines",
        "--num_examples",
        str(args.num_examples),
        "--runs",
        str(args.runs),
        "--seed",
        str(seed),
        "--num_threads",
        str(args.num_threads),
    ]

    env = os.environ.copy()
    env.setdefault("PYTHONPATH", str(Path("E:/python_packages")))

    log("\n--- English baselines ---")
    subprocess.run(
        [
            py,
            str(root / "run_test.py"),
            "--dataset",
            args.en_dataset,
            "--output_dir",
            args.en_output_dir,
            *common,
        ],
        cwd=str(root),
        env=env,
        check=True,
    )

    en_summary = Path(args.en_output_dir) / f"experiment_summary_seed{seed}.csv"
    subprocess.run(
        [py, str(root / "analyze_results.py"), "--summary", str(en_summary)],
        cwd=str(root),
        env=env,
        check=True,
    )

    log("\n--- Chinese baselines ---")
    subprocess.run(
        [
            py,
            str(root / "run_chinese_test.py"),
            "--dataset",
            args.zh_dataset,
            "--output_dir",
            args.zh_output_dir,
            *common,
        ],
        cwd=str(root),
        env=env,
        check=True,
    )

    zh_summary = Path(args.zh_output_dir) / f"experiment_summary_seed{seed}.csv"
    subprocess.run(
        [
            py,
            str(root / "analyze_results.py"),
            "--summary",
            str(zh_summary),
            "--output_dir",
            args.zh_output_dir,
        ],
        cwd=str(root),
        env=env,
        check=True,
    )

    log("\n=== Done ===")
    log(f"EN summary: {en_summary}")
    log(f"EN table: {Path(args.en_output_dir) / 'table_baselines.csv'}")
    log(f"ZH summary: {zh_summary}")
    log(f"ZH table: {Path(args.zh_output_dir) / 'table_baselines.csv'}")
    log(f"Log: {log_path}")


if __name__ == "__main__":
    main()
