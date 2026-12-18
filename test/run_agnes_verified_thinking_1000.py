"""Run verified-only 1000q study with Agnes thinking mode enabled (3 runs, EN+ZH)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from agnes_sampler import AGNES_BASE_URL, AGNES_DEFAULT_MODEL, AgnesSampler
from batch_prompts import estimate_api_calls


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument("--seed", type=int, default=100287)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=5)
    parser.add_argument("--num_threads", type=int, default=40)
    parser.add_argument("--skip_en", action="store_true", help="Skip English (already complete)")
    parser.add_argument("--en_run_start", type=int, default=1, help="Re-run EN from this run index")
    args = parser.parse_args()

    api_key = args.api_key or os.getenv("AGNES_API_KEY")
    if not api_key:
        raise SystemExit("Need AGNES_API_KEY")

    ping = AgnesSampler(api_key=api_key, enable_thinking=True, max_tokens=64)(
        [{"role": "user", "content": "ping"}]
    )
    if "error" in ping.response_metadata:
        raise SystemExit(ping.response_metadata["error"])
    print(f"Thinking mode OK, sample reply: {ping.response_text[:40]!r}")

    root = Path(__file__).resolve().parent
    est = estimate_api_calls(1000, 1, batch_size=args.batch_size, languages=2, runs=args.runs)
    print(f"seed={args.seed}  runs={args.runs}  batch_size={args.batch_size}  est_calls={est}")

    py = sys.executable
    env = os.environ.copy()
    env["AGNES_API_KEY"] = api_key
    env.setdefault("PYTHONPATH", str(Path("E:/python_packages")))
    common = [
        "--api_key", api_key,
        "--condition", "verified",
        "--num_examples", "1000",
        "--runs", str(args.runs),
        "--seed", str(args.seed),
        "--batch_size", str(args.batch_size),
        "--num_threads", str(args.num_threads),
        "--enable_thinking",
    ]

    suites = []
    if not args.skip_en:
        suites.append(("run_agnes_test.py", "simple_qa_test_set.csv", "test_data_csv/agnes_1000_thinking", args.en_run_start))
    suites.append(("run_agnes_chinese_test.py", "chinese_simpleqa.csv", "test_data_csv/agnes_1000_thinking/chinese", 1))

    for script, dataset, out, run_start in suites:
        subprocess.run(
            [py, str(root / script), "--dataset", dataset, "--output_dir", out, *common,
             "--run_start", str(run_start)],
            cwd=str(root), env=env, check=True,
        )
        subprocess.run(
            [py, str(root / "analyze_results.py"),
             "--summary", str(root / out / f"experiment_summary_seed{args.seed}.csv"),
             "--output_dir", out],
            cwd=str(root), env=env, check=True,
        )


if __name__ == "__main__":
    main()
