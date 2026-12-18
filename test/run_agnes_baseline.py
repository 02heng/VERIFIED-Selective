"""
Run baseline comparison (100 questions) on EN + ZH using Agnes 2.0 Flash.

Usage:
  python run_agnes_baseline.py --api_key YOUR_AGNES_KEY
  python run_agnes_baseline.py --api_key YOUR_AGNES_KEY --seed 391827 --num_threads 10
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path

from agnes_sampler import AGNES_BASE_URL, AGNES_DEFAULT_MODEL, AGNES_MAX_CALLS_5H, AGNES_MAX_PARALLEL, AgnesSampler
from batch_prompts import DEFAULT_BATCH_SIZE, estimate_api_calls
from prompts import STRONG_BASELINE_MODES, PromptMode


def probe_parallel(api_key: str, concurrency: int) -> tuple[int, int]:
    import concurrent.futures

    sampler = AgnesSampler(api_key=api_key, max_retries=2, max_tokens=5)

    def single(_: int) -> bool:
        resp = sampler([{"role": "user", "content": "Say OK"}])
        return "error" not in resp.response_metadata

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        results = list(ex.map(single, range(concurrency)))
    ok = sum(results)
    return ok, concurrency - ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Agnes 2.0 Flash EN/ZH baseline study (100 examples)")
    parser.add_argument("--api_key", type=str, default=None, help="Agnes API key (or set AGNES_API_KEY)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (auto if omitted)")
    parser.add_argument("--num_examples", type=int, default=100)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--num_threads", type=int, default=AGNES_MAX_PARALLEL, help=f"Parallel threads (Token Plan max {AGNES_MAX_PARALLEL})")
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE, help="Questions per API call")
    parser.add_argument("--probe", action="store_true", help="Probe parallel limit then exit")
    parser.add_argument("--en_dataset", type=str, default="simple_QA.csv")
    parser.add_argument("--zh_dataset", type=str, default="chinese_simpleqa.csv")
    parser.add_argument("--en_output_dir", type=str, default="test_data_csv/agnes")
    parser.add_argument("--zh_output_dir", type=str, default="test_data_csv/agnes/chinese")
    args = parser.parse_args()

    api_key = args.api_key or os.getenv("AGNES_API_KEY")
    if not api_key:
        raise SystemExit("Error: provide --api_key or set AGNES_API_KEY.")

    if args.probe:
        print(f"Probing Agnes parallel capacity (model={AGNES_DEFAULT_MODEL})...")
        for n in [10, 20, 50, 100]:
            ok, fail = probe_parallel(api_key, n)
            print(f"  concurrency={n:2d}  ok={ok}  fail={fail}")
        return

    # connectivity check
    print(f"Checking Agnes API ({AGNES_DEFAULT_MODEL})...")
    ping = AgnesSampler(api_key=api_key, max_tokens=10)([{"role": "user", "content": "ping"}])
    if "error" in ping.response_metadata:
        raise SystemExit(f"Agnes API unavailable: {ping.response_metadata['error']}")
    print(f"Agnes OK: {ping.response_text[:40]!r}")

    seed = args.seed if args.seed is not None else random.randint(1, 999_999)
    root = Path(__file__).resolve().parent
    log_path = Path(args.en_output_dir) / f"baseline_100_seed{seed}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    modes = [m.value for m in STRONG_BASELINE_MODES] + [PromptMode.VERIFIED.value]

    def log(msg: str) -> None:
        print(msg)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    log(f"=== Agnes 2.0 Flash baseline seed={seed} ===")
    log(f"model={AGNES_DEFAULT_MODEL}  base_url={AGNES_BASE_URL}")
    log(f"conditions={modes}")
    log(f"num_examples={args.num_examples}  runs={args.runs}  num_threads={args.num_threads}  batch_size={args.batch_size}")
    total_est = estimate_api_calls(
        args.num_examples,
        len(STRONG_BASELINE_MODES) + 1,
        batch_size=max(1, args.batch_size),
        languages=2,
    )
    log(f"Estimated total API calls: {total_est}  (quota: {AGNES_MAX_CALLS_5H}/5h)")

    py = sys.executable
    common = [
        "--api_key", api_key,
        "--model", AGNES_DEFAULT_MODEL,
        "--base_url", AGNES_BASE_URL,
        "--condition", "baselines",
        "--num_examples", str(args.num_examples),
        "--runs", str(args.runs),
        "--seed", str(seed),
        "--num_threads", str(args.num_threads),
        "--batch_size", str(args.batch_size),
    ]

    env = os.environ.copy()
    env["AGNES_API_KEY"] = api_key
    env.setdefault("PYTHONPATH", str(Path("E:/python_packages")))

    log("\n--- English baselines (Agnes) ---")
    subprocess.run(
        [py, str(root / "run_agnes_test.py"), "--dataset", args.en_dataset, "--output_dir", args.en_output_dir, *common],
        cwd=str(root), env=env, check=True,
    )
    subprocess.run(
        [py, str(root / "analyze_results.py"), "--summary", str(Path(args.en_output_dir) / f"experiment_summary_seed{seed}.csv"), "--output_dir", args.en_output_dir],
        cwd=str(root), env=env, check=True,
    )

    log("\n--- Chinese baselines (Agnes) ---")
    subprocess.run(
        [py, str(root / "run_agnes_chinese_test.py"), "--dataset", args.zh_dataset, "--output_dir", args.zh_output_dir, *common],
        cwd=str(root), env=env, check=True,
    )
    subprocess.run(
        [py, str(root / "analyze_results.py"), "--summary", str(Path(args.zh_output_dir) / f"experiment_summary_seed{seed}.csv"), "--output_dir", args.zh_output_dir],
        cwd=str(root), env=env, check=True,
    )

    log("\n=== Done ===")
    log(f"EN summary: {args.en_output_dir}/experiment_summary_seed{seed}.csv")
    log(f"EN table:   {args.en_output_dir}/table_baselines.csv")
    log(f"ZH summary: {args.zh_output_dir}/experiment_summary_seed{seed}.csv")
    log(f"ZH table:   {args.zh_output_dir}/table_baselines.csv")
    log(f"Log: {log_path}")


if __name__ == "__main__":
    main()
