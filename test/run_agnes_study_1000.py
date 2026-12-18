"""
Agnes 2.0 Flash: 1000-question baseline + ablation study (3 runs, EN+ZH).

Usage:
  python run_agnes_study_1000.py --api_key YOUR_KEY
"""

from __future__ import annotations

import argparse
import os
import random
import subprocess
import sys
from pathlib import Path

from agnes_sampler import AGNES_BASE_URL, AGNES_DEFAULT_MODEL, AGNES_MAX_CALLS_5H, AGNES_MAX_PARALLEL, AgnesSampler
from batch_prompts import DEFAULT_BATCH_SIZE, estimate_api_calls
from prompts import ABLATION_MODES, STRONG_BASELINE_MODES


def main() -> None:
    parser = argparse.ArgumentParser(description="Agnes 1000q baseline+ablation, 3 runs, EN+ZH")
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num_examples", type=int, default=1000)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--num_threads", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--en_dataset", type=str, default="simple_qa_test_set.csv")
    parser.add_argument("--zh_dataset", type=str, default="chinese_simpleqa.csv")
    parser.add_argument("--en_output_dir", type=str, default="test_data_csv/agnes_1000")
    parser.add_argument("--zh_output_dir", type=str, default="test_data_csv/agnes_1000/chinese")
    args = parser.parse_args()

    api_key = args.api_key or os.getenv("AGNES_API_KEY")
    if not api_key:
        raise SystemExit("Error: provide --api_key or set AGNES_API_KEY.")

    ping = AgnesSampler(api_key=api_key, max_tokens=10)([{"role": "user", "content": "ping"}])
    if "error" in ping.response_metadata:
        raise SystemExit(f"Agnes API unavailable: {ping.response_metadata['error']}")
    print(f"Agnes OK: {ping.response_text[:30]!r}")

    seed = args.seed if args.seed is not None else random.randint(1, 999_999)
    root = Path(__file__).resolve().parent
    Path(args.en_output_dir).mkdir(parents=True, exist_ok=True)
    Path(args.zh_output_dir).mkdir(parents=True, exist_ok=True)
    log_path = Path(args.en_output_dir) / f"study_1000_seed{seed}.log"

    n_baseline = len(STRONG_BASELINE_MODES) + 1
    n_ablation = len(ABLATION_MODES)
    total_conditions = n_baseline + n_ablation

    def log(msg: str) -> None:
        print(msg)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    est = estimate_api_calls(
        args.num_examples,
        total_conditions,
        batch_size=args.batch_size,
        languages=2,
        runs=args.runs,
    )
    log(f"=== Agnes 1000 study seed={seed} ===")
    log(f"num_examples={args.num_examples}  runs={args.runs}  batch_size={args.batch_size}  threads={args.num_threads}")
    log(f"baselines={n_baseline}  ablation={n_ablation}  estimated API calls={est}  (quota {AGNES_MAX_CALLS_5H}/5h)")
    if est > AGNES_MAX_CALLS_5H:
        log("WARNING: estimated calls exceed 5h quota; consider larger --batch_size")

    py = sys.executable
    env = os.environ.copy()
    env["AGNES_API_KEY"] = api_key
    env.setdefault("PYTHONPATH", str(Path("E:/python_packages")))

    def run_suite(lang: str, dataset: str, output_dir: str, condition: str) -> None:
        script = "run_agnes_test.py" if lang == "en" else "run_agnes_chinese_test.py"
        subprocess.run(
            [
                py, str(root / script),
                "--dataset", dataset,
                "--output_dir", output_dir,
                "--api_key", api_key,
                "--model", AGNES_DEFAULT_MODEL,
                "--base_url", AGNES_BASE_URL,
                "--condition", condition,
                "--num_examples", str(args.num_examples),
                "--runs", str(args.runs),
                "--seed", str(seed),
                "--num_threads", str(args.num_threads),
                "--batch_size", str(args.batch_size),
            ],
            cwd=str(root), env=env, check=True,
        )
        subprocess.run(
            [
                py, str(root / "analyze_results.py"),
                "--summary", str(Path(output_dir) / f"experiment_summary_seed{seed}.csv"),
                "--output_dir", output_dir,
            ],
            cwd=str(root), env=env, check=True,
        )

    for lang, dataset, out_dir in [
        ("en", args.en_dataset, args.en_output_dir),
        ("zh", args.zh_dataset, args.zh_output_dir),
    ]:
        log(f"\n--- {lang.upper()} baselines ---")
        run_suite(lang, dataset, out_dir, "baselines")
        log(f"\n--- {lang.upper()} ablation ---")
        run_suite(lang, dataset, out_dir, "ablation")

    log("\n=== Done ===")
    log(f"EN: {args.en_output_dir}/table_baselines.csv  {args.en_output_dir}/table_ablation.csv")
    log(f"ZH: {args.zh_output_dir}/table_baselines.csv  {args.zh_output_dir}/table_ablation.csv")
    log(f"Log: {log_path}")


if __name__ == "__main__":
    main()
