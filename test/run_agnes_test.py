"""Run SimpleQA experiments with Agnes 2.0 Flash API."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from agnes_sampler import AGNES_BASE_URL, AGNES_DEFAULT_MODEL, AGNES_MAX_CALLS_5H, AGNES_MAX_PARALLEL, AgnesSampler
from batch_eval import BatchSimpleQAEval
from batch_prompts import DEFAULT_BATCH_SIZE, estimate_api_calls
from experiment_config import ExperimentConfig
from prompts import STRONG_BASELINE_MODES, PromptMode
from run_test import load_fixed_examples, print_comparison_table, resolve_conditions
from test import SimpleQAEval


def run_single_condition(
    *,
    api_key: str | None,
    model: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    grader_temperature: float,
    dataset_path: str,
    prompt_mode: PromptMode | str,
    num_examples: int | None,
    seed: int,
    run_index: int,
    output_dir: str,
    num_threads: int,
    fixed_examples: list[dict] | None,
    batch_size: int = 1,
    enable_thinking: bool = False,
) -> dict:
    sampler = AgnesSampler(
        api_key=api_key,
        model=model,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        enable_thinking=enable_thinking,
    )
    grader = AgnesSampler(
        api_key=api_key,
        model=model,
        temperature=grader_temperature,
        top_p=1.0,
        max_tokens=max_tokens,
        enable_thinking=False,
    )

    meta = {
        "provider": "agnes",
        "model": model,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "grader_temperature": grader_temperature,
        "retrieval_enabled": False,
        "batch_size": batch_size,
        "enable_thinking": enable_thinking,
    }

    if batch_size > 1:
        evaluator = BatchSimpleQAEval(
            grader_model=grader,
            dataset_path=dataset_path,
            num_examples=num_examples,
            seed=seed,
            prompt_mode=prompt_mode,
            output_dir=output_dir,
            run_index=run_index,
            num_threads=num_threads,
            fixed_examples=fixed_examples,
            experiment_meta=meta,
            batch_size=batch_size,
        )
    else:
        evaluator = SimpleQAEval(
            grader_model=grader,
            dataset_path=dataset_path,
            num_examples=num_examples,
            seed=seed,
            prompt_mode=prompt_mode,
            output_dir=output_dir,
            run_index=run_index,
            num_threads=num_threads,
            fixed_examples=fixed_examples,
            experiment_meta=meta,
        )
    result = evaluator(sampler)
    return result.metadata["paper_metrics"]


def main() -> None:
    parser = argparse.ArgumentParser(description="SimpleQA experiment runner (Agnes 2.0 Flash)")
    parser.add_argument("--api_key", type=str, default=None, help="Agnes API key (or AGNES_API_KEY)")
    parser.add_argument("--condition", type=str, default="baselines")
    parser.add_argument("--dataset", type=str, default="simple_QA.csv")
    parser.add_argument("--num_examples", type=int, default=100)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--run_start", type=int, default=1, help="First run index (inclusive)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default=AGNES_DEFAULT_MODEL)
    parser.add_argument("--base_url", type=str, default=AGNES_BASE_URL)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--grader_temperature", type=float, default=0.0)
    parser.add_argument("--num_threads", type=int, default=AGNES_MAX_PARALLEL)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE, help="Questions per API call (0=single)")
    parser.add_argument("--enable_thinking", action="store_true", help="Enable Agnes thinking mode (answer model only)")
    parser.add_argument("--output_dir", type=str, default="test_data_csv/agnes")
    args, _ = parser.parse_known_args()

    batch_size = args.batch_size if args.batch_size > 0 else 1
    if args.enable_thinking and batch_size > 5:
        batch_size = 5
    max_tokens = 16384 if args.enable_thinking else (8192 if batch_size > 1 else args.max_tokens)

    api_key = args.api_key or os.getenv("AGNES_API_KEY")
    if not api_key:
        raise SystemExit("Error: provide --api_key or set AGNES_API_KEY.")

    dataset_path = str(Path(__file__).resolve().parent / args.dataset)
    if not Path(dataset_path).exists():
        raise SystemExit(f"Error: dataset not found: {dataset_path}")

    conditions = resolve_conditions(args.condition)
    fixed_examples = load_fixed_examples(dataset_path, args.num_examples, args.seed) if args.num_examples else None
    print(f"[Agnes] model={args.model}  batch_size={batch_size}  max_tokens={max_tokens}  thinking={args.enable_thinking}")
    print(f"Sampled {len(fixed_examples or [])} questions with seed={args.seed}")

    est_calls = estimate_api_calls(args.num_examples, len(conditions), batch_size=batch_size, languages=1)
    print(f"Estimated API calls (this run): {est_calls}  (quota: {AGNES_MAX_CALLS_5H}/5h)")

    config = ExperimentConfig(
        model=args.model,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=max_tokens,
        grader_temperature=args.grader_temperature,
        dataset=args.dataset,
        num_examples=args.num_examples,
        seed=args.seed,
        runs=args.runs,
        conditions=[c.value if isinstance(c, PromptMode) else c for c in conditions],
        num_threads=args.num_threads,
        api_base_url=args.base_url,
        sampling_note=f"Agnes 2.0 Flash batch_size={batch_size} thinking={args.enable_thinking}",
    )
    config_path = config.save(args.output_dir)
    print(f"Saved experiment config: {config_path}")

    all_rows: list[dict] = []
    for run_index in range(args.run_start, args.runs + 1):
        print(f"\n########## Agnes run {run_index}/{args.runs} ##########")
        for mode in conditions:
            metrics = run_single_condition(
                api_key=api_key,
                model=args.model,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=max_tokens,
                grader_temperature=args.grader_temperature,
                dataset_path=dataset_path,
                prompt_mode=mode,
                num_examples=args.num_examples,
                seed=args.seed,
                run_index=run_index,
                output_dir=args.output_dir,
                num_threads=args.num_threads,
                fixed_examples=fixed_examples,
                batch_size=batch_size,
                enable_thinking=args.enable_thinking,
            )
            metrics["prompt_mode"] = mode if isinstance(mode, str) else mode.value
            metrics["run_index"] = run_index
            all_rows.append(metrics)

    print_comparison_table(all_rows)

    summary_path = Path(args.output_dir) / f"experiment_summary_seed{args.seed}.csv"
    new_df = pd.DataFrame(all_rows)
    if summary_path.exists():
        existing_df = pd.read_csv(summary_path)
        combined = pd.concat([existing_df, new_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["prompt_mode", "run_index"], keep="last")
        combined.to_csv(summary_path, index=False, encoding="utf-8-sig")
    else:
        new_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    batch_path = Path(args.output_dir) / f"experiment_summary_{args.condition}_seed{args.seed}.csv"
    new_df.to_csv(batch_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved summary: {summary_path}")
    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()
