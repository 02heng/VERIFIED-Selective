"""
Per-domain threshold tuning for VERIFIED on SimpleQA.

For each dataset topic (domain), sweep thresholds 65%–95% (step 5%) and
record metrics, then select the best F1 threshold per domain.

Usage:
  python run_domain_threshold.py --num_threads 5
  python analyze_domain_threshold.py --results test_data_csv/domain_threshold_results_seed42.csv
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from deepseek_sampler import DeepSeekSampler
from domain_utils import load_examples_by_domain
from experiment_config import ExperimentConfig
from prompts import PromptMode
from test import SimpleQAEval


def parse_threshold_range(spec: str) -> list[int]:
    """Parse one or more ranges like ``65-95:5`` or ``0-60:5,100``."""
    values: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            start, rest = part.split("-", 1)
            end, step = rest.split(":")
            values.update(range(int(start), int(end) + 1, int(step)))
        elif "-" in part:
            start, end = part.split("-", 1)
            values.update(range(int(start), int(end) + 1))
        else:
            values.add(int(part))
    return sorted(values)


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-domain VERIFIED threshold sweep")
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="simple_QA.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=1, help="Repeated runs per domain/threshold")
    parser.add_argument("--min_samples", type=int, default=3, help="Skip domains with fewer questions")
    parser.add_argument("--model", type=str, default="deepseek-chat")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--grader_temperature", type=float, default=0.0)
    parser.add_argument("--num_threads", type=int, default=5)
    parser.add_argument("--output_dir", type=str, default="test_data_csv")
    parser.add_argument(
        "--thresholds",
        type=str,
        default="65-95:5",
        help="Threshold range, e.g. 65-95:5",
    )
    args = parser.parse_args()

    api_key = args.api_key or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("Error: provide --api_key or set DEEPSEEK_API_KEY.")

    thresholds = parse_threshold_range(args.thresholds)

    dataset_path = str(Path(__file__).resolve().parent / args.dataset)
    grouped = load_examples_by_domain(dataset_path, min_samples=args.min_samples)

    print(f"Domains to evaluate ({len(grouped)}):")
    for domain, examples in grouped.items():
        print(f"  - {domain}: {len(examples)} questions")

    config = ExperimentConfig(
        model=args.model,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        grader_temperature=args.grader_temperature,
        dataset=args.dataset,
        num_examples=0,
        seed=args.seed,
        runs=args.runs,
        conditions=[f"domain_threshold_{t}" for t in thresholds],
        num_threads=args.num_threads,
        api_base_url="https://api.deepseek.com/v1",
        retrieval_enabled=False,
        sampling_note=f"Per-domain threshold sweep on topics: {list(grouped.keys())}",
    )
    config.save(args.output_dir)

    sampler = DeepSeekSampler(
        api_key=api_key,
        model=args.model,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )
    grader = DeepSeekSampler(
        api_key=api_key,
        model=args.model,
        temperature=args.grader_temperature,
        top_p=1.0,
        max_tokens=512,
    )

    rows: list[dict] = []
    total_jobs = len(grouped) * len(thresholds) * args.runs
    job_idx = 0

    for domain, examples in grouped.items():
        for threshold in thresholds:
            for run_index in range(1, args.runs + 1):
                job_idx += 1
                print(
                    f"\n[{job_idx}/{total_jobs}] domain={domain} threshold={threshold}% run={run_index}"
                )
                evaluator = SimpleQAEval(
                    grader_model=grader,
                    dataset_path=dataset_path,
                    prompt_mode=PromptMode.VERIFIED,
                    output_dir=args.output_dir,
                    run_index=run_index,
                    num_threads=args.num_threads,
                    fixed_examples=examples,
                    domain_threshold=threshold,
                    forced_domain=domain,
                    experiment_meta={
                        "domain": domain,
                        "threshold_pct": threshold,
                        "model": args.model,
                        "num_examples": len(examples),
                    },
                )
                result = evaluator(sampler)
                metrics = result.metadata["paper_metrics"]
                rows.append(
                    {
                        "domain": domain,
                        "threshold_pct": threshold,
                        "run_index": run_index,
                        "num_examples": len(examples),
                        **metrics,
                    }
                )

    results_path = Path(args.output_dir) / f"domain_threshold_results_seed{args.seed}.csv"
    pd.DataFrame(rows).to_csv(results_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved: {results_path}")
    print(f"Next: python analyze_domain_threshold.py --results {results_path}")


if __name__ == "__main__":
    main()
