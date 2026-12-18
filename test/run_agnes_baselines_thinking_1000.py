"""Run STRONG baselines (excl. verified) 1000q with Agnes thinking mode (3 runs, EN+ZH)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from agnes_sampler import AgnesSampler
from batch_prompts import estimate_api_calls
from prompts import STRONG_BASELINE_MODES

BASELINE_MODES = [m.value for m in STRONG_BASELINE_MODES]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument("--seed", type=int, default=100287)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=5)
    parser.add_argument("--num_threads", type=int, default=40)
    parser.add_argument("--skip_en", action="store_true")
    parser.add_argument("--skip_zh", action="store_true")
    parser.add_argument("--modes", type=str, default=None, help="Comma-separated modes; default=all strong baselines")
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

    modes = [m.strip() for m in args.modes.split(",")] if args.modes else BASELINE_MODES
    root = Path(__file__).resolve().parent
    out_en = "test_data_csv/agnes_1000_thinking"
    out_zh = "test_data_csv/agnes_1000_thinking/chinese"
    log_path = root / out_en / f"baselines_thinking_seed{args.seed}.log"

    est = estimate_api_calls(1000, len(modes), batch_size=args.batch_size, languages=2, runs=args.runs)
    print(f"modes={modes}  seed={args.seed}  runs={args.runs}  batch_size={args.batch_size}  est_calls={est}")

    py = sys.executable
    env = os.environ.copy()
    env["AGNES_API_KEY"] = api_key
    env.setdefault("PYTHONPATH", str(Path("E:/python_packages")))

    def log(msg: str) -> None:
        print(msg)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    log(f"=== baselines+thinking seed={args.seed} modes={modes} ===")

    suites: list[tuple[str, str, str]] = []
    if not args.skip_en:
        suites.append(("run_agnes_test.py", "simple_qa_test_set.csv", out_en))
    if not args.skip_zh:
        suites.append(("run_agnes_chinese_test.py", "chinese_simpleqa.csv", out_zh))

    for mode in modes:
        log(f"\n--- condition={mode} ---")
        for script, dataset, out in suites:
            log(f"  {script}  dataset={dataset}")
            subprocess.run(
                [
                    py, str(root / script),
                    "--dataset", dataset,
                    "--output_dir", out,
                    "--api_key", api_key,
                    "--condition", mode,
                    "--num_examples", "1000",
                    "--runs", str(args.runs),
                    "--seed", str(args.seed),
                    "--batch_size", str(args.batch_size),
                    "--num_threads", str(args.num_threads),
                    "--enable_thinking",
                ],
                cwd=str(root), env=env, check=True,
            )

    for out in {out_en, out_zh}:
        if args.skip_en and out == out_en:
            continue
        if args.skip_zh and out == out_zh:
            continue
        summary = root / out / f"experiment_summary_seed{args.seed}.csv"
        if summary.exists():
            subprocess.run(
                [py, str(root / "analyze_results.py"), "--summary", str(summary), "--output_dir", out],
                cwd=str(root), env=env, check=True,
            )

    log("\n=== Done ===")


if __name__ == "__main__":
    main()
