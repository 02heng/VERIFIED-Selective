"""
Run Chinese-SimpleQA experiments with Chinese prompts (DeepSeek API).

Examples:
  python run_chinese_test.py --condition baselines --num_examples 100 --runs 3 --seed 42
  python run_chinese_test.py --condition ablation --num_examples 100 --runs 3 --seed 42
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from chinese_eval import ChineseSimpleQAEval
from deepseek_sampler import DeepSeekSampler
from experiment_config import ExperimentConfig
from metrics_utils import paired_ttest_pvalue
from prompts import ABLATION_MODES, SELECTIVE_ABLATION_MODES, STRONG_BASELINE_MODES, PromptMode


def load_fixed_examples(dataset_path: str, num_examples: int, seed: int) -> list[dict]:
    import random

    from domain_utils_zh import normalize_chinese_row

    df = pd.read_csv(dataset_path)
    examples = [normalize_chinese_row(row.to_dict()) for _, row in df.iterrows()]
    rng = random.Random(seed)
    return rng.sample(examples, min(num_examples, len(examples)))


def run_single_condition(
    *,
    api_key: str | None,
    model: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    grader_temperature: float,
    grader_model: str | None,
    base_url: str,
    dataset_path: str,
    prompt_mode: PromptMode | str,
    num_examples: int | None,
    seed: int,
    run_index: int,
    output_dir: str,
    num_threads: int,
    fixed_examples: list[dict] | None,
) -> dict:
    sampler = DeepSeekSampler(
        api_key=api_key,
        model=model,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        base_url=base_url,
    )
    grader = DeepSeekSampler(
        api_key=api_key,
        model=grader_model or model,
        temperature=grader_temperature,
        top_p=1.0,
        max_tokens=512,
        base_url=base_url,
    )

    evaluator = ChineseSimpleQAEval(
        grader_model=grader,
        dataset_path=dataset_path,
        num_examples=num_examples,
        seed=seed,
        prompt_mode=prompt_mode,
        output_dir=output_dir,
        run_index=run_index,
        num_threads=num_threads,
        fixed_examples=fixed_examples,
        experiment_meta={
            "model": model,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "grader_temperature": grader_temperature,
            "retrieval_enabled": False,
            "locale": "zh",
        },
    )
    result = evaluator(sampler)
    return result.metadata["paper_metrics"]


def print_comparison_table(rows: list[dict]) -> None:
    headers = ["condition", "run", "CO%", "IN%", "NA%", "CGA%", "F1%"]
    print("\n" + " | ".join(headers))
    print("-" * 72)
    for row in rows:
        print(
            f"{row['prompt_mode']:<24} | {row['run_index']:>3} | "
            f"{row['CO_pct']:>6.2f} | {row['IN_pct']:>6.2f} | {row['NA_pct']:>6.2f} | "
            f"{row['CGA_pct']:>6.2f} | {row['F1_pct']:>6.2f}"
        )


def resolve_conditions(condition: str) -> list[PromptMode | str]:
    mapping = {
        "compare": [PromptMode.NO_PROMPT, PromptMode.VERIFIED],
        "cot_vs_selective": [PromptMode.COT, PromptMode.VERIFIED_SELECTIVE],
        "baselines": STRONG_BASELINE_MODES + [PromptMode.VERIFIED],
        "ablation": ABLATION_MODES,
        "selective_ablation": SELECTIVE_ABLATION_MODES,
    }
    if condition in mapping:
        return mapping[condition]
    return [PromptMode(condition)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Chinese-SimpleQA experiment runner")
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument(
        "--condition",
        type=str,
        default="baselines",
        choices=[
            "compare",
            "cot_vs_selective",
            "baselines",
            "ablation",
            "selective_ablation",
            "no_prompt",
            "verified",
            "verified_selective",
            "cot",
            "self_consistency",
            "cove",
            "rag_style",
            "verified_no_routing",
            "verified_no_rag",
            "verified_no_consistency",
            "verified_no_threshold",
            "verified_selective_no_verification",
            "verified_selective_no_domain_threshold",
            "verified_selective_no_threshold",
            "verified_selective_no_cot",
        ],
    )
    parser.add_argument("--dataset", type=str, default="chinese_simpleqa.csv")
    parser.add_argument("--num_examples", type=int, default=100)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default="deepseek-v4-flash")
    parser.add_argument("--grader_model", type=str, default=None)
    parser.add_argument("--base_url", type=str, default="https://api.deepseek.com/v1")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--grader_temperature", type=float, default=0.0)
    parser.add_argument("--num_threads", type=int, default=5)
    parser.add_argument("--output_dir", type=str, default="test_data_csv/chinese")
    args = parser.parse_args()

    api_key = args.api_key or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("Error: provide --api_key or set DEEPSEEK_API_KEY.")

    dataset_path = str(Path(__file__).resolve().parent / args.dataset)
    if not Path(dataset_path).exists():
        raise SystemExit(f"Error: dataset not found: {dataset_path}")

    conditions = resolve_conditions(args.condition)
    fixed_examples = None
    if args.num_examples:
        fixed_examples = load_fixed_examples(dataset_path, args.num_examples, args.seed)
        print(f"Sampled {len(fixed_examples)} questions with seed={args.seed}")

    config = ExperimentConfig(
        model=args.model,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        grader_temperature=args.grader_temperature,
        dataset=args.dataset,
        num_examples=args.num_examples,
        seed=args.seed,
        runs=args.runs,
        conditions=[c.value if isinstance(c, PromptMode) else c for c in conditions],
        num_threads=args.num_threads,
        api_base_url=args.base_url,
        sampling_note="Chinese-SimpleQA with Chinese prompts; fixed subset via seed.",
    )
    config_path = config.save(args.output_dir)
    print(f"Saved experiment config: {config_path}")

    all_rows: list[dict] = []
    for run_index in range(1, args.runs + 1):
        print(f"\n########## Experiment run {run_index}/{args.runs} ##########")
        for mode in conditions:
            metrics = run_single_condition(
                api_key=api_key,
                model=args.model,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                grader_temperature=args.grader_temperature,
                grader_model=args.grader_model,
                base_url=args.base_url,
                dataset_path=dataset_path,
                prompt_mode=mode,
                num_examples=args.num_examples,
                seed=args.seed,
                run_index=run_index,
                output_dir=args.output_dir,
                num_threads=args.num_threads,
                fixed_examples=fixed_examples,
            )
            metrics["prompt_mode"] = mode.value if isinstance(mode, PromptMode) else mode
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
    print(f"Saved batch summary: {batch_path}")

    if PromptMode.NO_PROMPT in conditions and PromptMode.VERIFIED in conditions and args.runs > 1:
        baseline_f1 = [r["f1"] for r in all_rows if r["prompt_mode"] == PromptMode.NO_PROMPT.value]
        treatment_f1 = [r["f1"] for r in all_rows if r["prompt_mode"] == PromptMode.VERIFIED.value]
        if baseline_f1 and treatment_f1:
            p_value = paired_ttest_pvalue(baseline_f1, treatment_f1)
            print(f"\nVERIFIED vs no_prompt paired t-test p-value: {p_value}")

    if PromptMode.COT in conditions and PromptMode.VERIFIED_SELECTIVE in conditions and args.runs > 1:
        cot_f1 = [r["f1"] for r in all_rows if r["prompt_mode"] == PromptMode.COT.value]
        selective_f1 = [r["f1"] for r in all_rows if r["prompt_mode"] == PromptMode.VERIFIED_SELECTIVE.value]
        if cot_f1 and selective_f1:
            print(f"\n=== Repeated-run summary: verified_selective vs cot ===")
            print(f"cot: F1 mean={100 * sum(cot_f1)/len(cot_f1):.2f}%")
            print(f"verified_selective: F1 mean={100 * sum(selective_f1)/len(selective_f1):.2f}%")
            p_value = paired_ttest_pvalue(cot_f1, selective_f1)
            if p_value is not None:
                print(f"Paired t-test p-value (F1): {p_value:.6f}")

    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()
