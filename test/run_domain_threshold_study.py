"""
Full domain threshold study:
- English: simple_qa_test_set.csv + English VERIFIED prompts
- Chinese: chinese_simpleqa.csv + Chinese VERIFIED prompts

Per domain: sample 100 questions (fallback 50 if pool < 100), thresholds 65–95% step 5%, 3 runs.
Default prompt: VERIFIED-Selective (use --prompt_mode verified for legacy full VERIFIED).

Usage:
  python run_domain_threshold_study.py --locale both --prompt_mode verified_selective
  python generate_domain_threshold_report.py --output_dir test_data_csv/threshold_study_selective
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import pandas as pd

from chinese_eval import ChineseSimpleQAEval
from deepseek_sampler import DeepSeekSampler
from domain_threshold_sampling import (
    load_chinese_grouped,
    load_english_grouped,
    sample_per_domain,
    save_sampling_manifest,
)
from experiment_config import ExperimentConfig
from prompts import PromptMode
from run_domain_threshold import parse_threshold_range
from test import SimpleQAEval

METRIC_COLUMNS = [
    "total",
    "CO",
    "IN",
    "NA",
    "CO_pct",
    "IN_pct",
    "NA_pct",
    "CGA_pct",
    "F1_pct",
    "is_correct",
    "is_incorrect",
    "is_not_attempted",
    "accuracy_given_attempted",
    "f1",
]


def job_key(domain: str, threshold: int, run_index: int) -> tuple[str, int, int]:
    return (domain, int(threshold), int(run_index))


def row_from_aggregate(path: Path, locale: str, prompt_mode: str) -> dict | None:
    if prompt_mode not in path.name.lower():
        return None
    df = pd.read_csv(path)
    if df.empty:
        return None
    row = df.iloc[0]
    domain = str(row.get("domain", "")).strip()
    if not domain:
        match = re.search(
            r"aggregate_metrics_t(\d+)_(.+?)_(?:PromptMode\.)?[\w_]+_run(\d+)",
            path.name,
        )
        if not match:
            return None
        threshold = int(match.group(1))
        run_index = int(match.group(3))
        domain = match.group(2).replace("_", " ")
    else:
        threshold = int(row["threshold_pct"])
        run_index = int(row["run_index"])

    metrics = {col: row[col] for col in METRIC_COLUMNS if col in row.index}
    return {
        "locale": locale,
        "domain": domain,
        "threshold_pct": threshold,
        "run_index": run_index,
        "prompt_mode": prompt_mode,
        "num_examples": int(row.get("num_examples", metrics.get("total", 0))),
        **metrics,
    }


def resolve_prompt_mode(name: str) -> PromptMode:
    key = name.strip().lower()
    if key in {"verified", "full_verified"}:
        return PromptMode.VERIFIED
    if key in {"verified_selective", "selective"}:
        return PromptMode.VERIFIED_SELECTIVE
    raise ValueError(f"Unsupported prompt_mode: {name}")


def load_existing_results(
    results_path: Path, out_dir: Path, locale: str, prompt_mode: str
) -> tuple[list[dict], set[tuple[str, int, int]]]:
    rows: list[dict] = []
    completed: set[tuple[str, int, int]] = set()

    if results_path.exists():
        df = pd.read_csv(results_path)
        rows = df.to_dict("records")
        for record in rows:
            completed.add(job_key(record["domain"], record["threshold_pct"], record["run_index"]))
        print(f"Loaded {len(rows)} completed jobs from {results_path}")
        return rows, completed

    for path in sorted(out_dir.glob("aggregate_metrics_t*.csv")):
        record = row_from_aggregate(path, locale, prompt_mode)
        if record is None:
            continue
        key = job_key(record["domain"], record["threshold_pct"], record["run_index"])
        if key in completed:
            continue
        completed.add(key)
        rows.append(record)

    if rows:
        pd.DataFrame(rows).to_csv(results_path, index=False, encoding="utf-8-sig")
        print(f"Recovered {len(rows)} completed jobs from aggregate CSVs -> {results_path}")

    return rows, completed


def save_results(results_path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(results_path, index=False, encoding="utf-8-sig")


def run_locale_study(
    *,
    locale: str,
    dataset_path: str,
    output_dir: str,
    api_key: str,
    seed: int,
    runs: int,
    thresholds: list[int],
    target: int,
    fallback: int,
    num_threads: int,
    model: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    grader_temperature: float,
    prompt_mode: PromptMode,
    resume: bool = True,
) -> Path:
    out_dir = Path(output_dir) / locale
    out_dir.mkdir(parents=True, exist_ok=True)

    if locale == "en":
        grouped = load_english_grouped(dataset_path, min_pool=fallback)
    else:
        grouped = load_chinese_grouped(dataset_path, min_pool=fallback)

    sampled = sample_per_domain(grouped, seed=seed, target=target, fallback=fallback)
    save_sampling_manifest(
        sampled,
        out_dir / f"sampling_manifest_seed{seed}.json",
        locale=locale,
        seed=seed,
        target=target,
        fallback=fallback,
    )

    print(f"\n=== {locale.upper()} domains ({len(sampled)}) ===")
    for domain, examples in sampled.items():
        print(f"  - {domain}: {len(examples)} questions (pool={len(grouped[domain])})")

    config = ExperimentConfig(
        model=model,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        grader_temperature=grader_temperature,
        dataset=Path(dataset_path).name,
        num_examples=target,
        seed=seed,
        runs=runs,
        conditions=[f"domain_threshold_{t}" for t in thresholds],
        num_threads=num_threads,
        api_base_url="https://api.deepseek.com/v1",
        retrieval_enabled=False,
        sampling_note=(
            f"Per-domain sample target={target}, fallback={fallback}; "
            f"thresholds={thresholds}; runs={runs}; prompt={prompt_mode.value}"
        ),
    )
    config.save(str(out_dir))

    mode_tag = prompt_mode.value
    results_path = out_dir / f"domain_threshold_results_{mode_tag}_seed{seed}.csv"
    rows: list[dict] = []
    completed: set[tuple[str, int, int]] = set()
    if resume:
        rows, completed = load_existing_results(results_path, out_dir, locale, mode_tag)
    else:
        if results_path.exists():
            results_path.unlink()

    sampler = DeepSeekSampler(
        api_key=api_key,
        model=model,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    grader = DeepSeekSampler(
        api_key=api_key,
        model=model,
        temperature=grader_temperature,
        top_p=1.0,
        max_tokens=512,
    )

    total_jobs = len(sampled) * len(thresholds) * runs
    job_idx = 0
    skipped = 0

    for domain, examples in sampled.items():
        for threshold in thresholds:
            for run_index in range(1, runs + 1):
                job_idx += 1
                key = job_key(domain, threshold, run_index)
                if key in completed:
                    skipped += 1
                    print(
                        f"[{locale} {job_idx}/{total_jobs}] SKIP "
                        f"domain={domain} threshold={threshold}% run={run_index}"
                    )
                    continue

                print(
                    f"\n[{locale} {job_idx}/{total_jobs}] "
                    f"domain={domain} threshold={threshold}% run={run_index}"
                )
                if locale == "en":
                    evaluator = SimpleQAEval(
                        grader_model=grader,
                        dataset_path=dataset_path,
                        prompt_mode=prompt_mode,
                        output_dir=str(out_dir),
                        run_index=run_index,
                        num_threads=num_threads,
                        fixed_examples=examples,
                        domain_threshold=threshold,
                        forced_domain=domain,
                        experiment_meta={
                            "locale": locale,
                            "domain": domain,
                            "threshold_pct": threshold,
                            "model": model,
                            "num_examples": len(examples),
                        },
                    )
                else:
                    evaluator = ChineseSimpleQAEval(
                        grader_model=grader,
                        dataset_path=dataset_path,
                        prompt_mode=prompt_mode,
                        output_dir=str(out_dir),
                        run_index=run_index,
                        num_threads=num_threads,
                        fixed_examples=examples,
                        domain_threshold=threshold,
                        forced_domain=domain,
                        experiment_meta={
                            "locale": locale,
                            "domain": domain,
                            "threshold_pct": threshold,
                            "model": model,
                            "num_examples": len(examples),
                        },
                    )
                result = evaluator(sampler)
                metrics = result.metadata["paper_metrics"]
                rows.append(
                    {
                        "locale": locale,
                        "domain": domain,
                        "threshold_pct": threshold,
                        "run_index": run_index,
                        "prompt_mode": mode_tag,
                        "num_examples": len(examples),
                        **metrics,
                    }
                )
                completed.add(key)
                save_results(results_path, rows)

    print(f"\nSaved: {results_path} (skipped {skipped}, total rows {len(rows)})")
    return results_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Full EN/ZH domain threshold study")
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument("--locale", choices=["en", "zh", "both"], default="both")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--target", type=int, default=100)
    parser.add_argument("--fallback", type=int, default=50)
    parser.add_argument("--thresholds", type=str, default="65-95:5")
    parser.add_argument("--en_dataset", type=str, default="simple_qa_test_set.csv")
    parser.add_argument("--zh_dataset", type=str, default="chinese_simpleqa.csv")
    parser.add_argument(
        "--prompt_mode",
        type=str,
        default="verified_selective",
        choices=["verified", "verified_selective"],
        help="Prompt template for threshold sweep (default: verified_selective)",
    )
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--model", type=str, default="deepseek-chat")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--grader_temperature", type=float, default=0.0)
    parser.add_argument("--num_threads", type=int, default=5)
    parser.add_argument("--resume", dest="resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    args = parser.parse_args()

    api_key = args.api_key or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("Error: provide --api_key or set DEEPSEEK_API_KEY.")

    base = Path(__file__).resolve().parent
    thresholds = parse_threshold_range(args.thresholds)
    locales = ["en", "zh"] if args.locale == "both" else [args.locale]
    prompt_mode = resolve_prompt_mode(args.prompt_mode)
    output_dir = args.output_dir or (
        "test_data_csv/threshold_study_selective"
        if prompt_mode == PromptMode.VERIFIED_SELECTIVE
        else "test_data_csv/threshold_study"
    )

    for locale in locales:
        dataset = args.en_dataset if locale == "en" else args.zh_dataset
        dataset_path = str(base / dataset)
        run_locale_study(
            locale=locale,
            dataset_path=dataset_path,
            output_dir=output_dir,
            api_key=api_key,
            seed=args.seed,
            runs=args.runs,
            thresholds=thresholds,
            target=args.target,
            fallback=args.fallback,
            num_threads=args.num_threads,
            model=args.model,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            grader_temperature=args.grader_temperature,
            prompt_mode=prompt_mode,
            resume=args.resume,
        )

    print(
        f"\nNext: python generate_domain_threshold_report.py "
        f"--output_dir {output_dir} --seed {args.seed} --prompt_mode {prompt_mode.value}"
    )


if __name__ == "__main__":
    main()
