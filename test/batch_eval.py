"""Batch SimpleQA evaluation — multiple questions per API call."""

from __future__ import annotations

import random
import time
from pathlib import Path

import pandas

import common
from batch_prompts import (
    build_batch_grader_prompt_en,
    build_batch_prompt_en,
    chunk_examples,
    parse_batch_answers,
    parse_batch_grades,
)
from custom_types import Eval, EvalResult, SamplerBase, SingleEvalResult
from domain_utils import parse_topic
from metrics_utils import PaperMetrics, compute_paper_metrics
from prompts import PromptMode
from test import CHOICE_LETTER_TO_STRING, SimpleQAEval


class BatchSimpleQAEval(Eval):
    def __init__(
        self,
        grader_model: SamplerBase,
        dataset_path: str = "simple_QA.csv",
        num_examples: int | None = None,
        seed: int = 42,
        prompt_mode: PromptMode | str = PromptMode.VERIFIED,
        output_dir: str = "test_data_csv",
        run_index: int = 1,
        num_threads: int = 5,
        fixed_examples: list[dict] | None = None,
        experiment_meta: dict | None = None,
        batch_size: int = 10,
        domain_threshold: int | None = None,
        forced_domain: str | None = None,
    ):
        self.base = SimpleQAEval(
            grader_model=grader_model,
            dataset_path=dataset_path,
            num_examples=num_examples,
            seed=seed,
            prompt_mode=prompt_mode,
            output_dir=output_dir,
            run_index=run_index,
            num_threads=num_threads,
            fixed_examples=fixed_examples,
            experiment_meta=experiment_meta,
            domain_threshold=domain_threshold,
            forced_domain=forced_domain,
        )
        self.batch_size = max(1, batch_size)
        self.examples = self.base.examples
        self.prompt_mode = self.base.prompt_mode
        self.output_dir = self.base.output_dir
        self.run_index = self.base.run_index
        self.num_threads = self.base.num_threads
        self.grader_model = self.base.grader_model
        self.experiment_meta = dict(self.base.experiment_meta)
        self.experiment_meta["batch_size"] = self.batch_size
        self.forced_domain = forced_domain
        self.domain_threshold = domain_threshold
        self.batches = chunk_examples(self.examples, self.batch_size)

    def __call__(self, sampler: SamplerBase) -> EvalResult:
        timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        prefix = f"{self.prompt_mode}_batch{self.batch_size}_run{self.run_index:02d}_{timestamp}"
        detailed_csv = self.output_dir / f"detailed_results_{prefix}.csv"
        answer_csv = self.output_dir / f"test_answer__{prefix}.csv"
        aggregate_csv = self.output_dir / f"aggregate_metrics_{prefix}.csv"

        detailed_rows: list[dict] = []
        print(
            f"[Batch EN] {len(self.examples)} questions → {len(self.batches)} batches "
            f"(size={self.batch_size}), est. {len(self.batches)*2} API calls"
        )

        def process_batch(batch: list[dict]) -> list[SingleEvalResult]:
            prompt = build_batch_prompt_en(
                batch,
                self.prompt_mode,
                forced_domain=self.forced_domain,
                domain_threshold=self.domain_threshold,
            )
            response = sampler([sampler._pack_message(content=prompt, role="user")])
            response_text = response.response_text
            answers = parse_batch_answers(response_text, len(batch))

            grade_items = [
                (row.get("problem", ""), row.get("answer", ""), answers[i])
                for i, row in enumerate(batch)
            ]
            grader_prompt = build_batch_grader_prompt_en(grade_items)
            grade_resp = self.grader_model(
                [self.grader_model._pack_message(content=grader_prompt, role="user")]
            )
            grade_letters = parse_batch_grades(grade_resp.response_text, len(batch))

            batch_results: list[SingleEvalResult] = []
            for i, row in enumerate(batch):
                grade_letter = grade_letters[i]
                is_correct = grade_letter == "A"
                is_incorrect = grade_letter == "B"
                is_not_attempted = grade_letter == "C"
                model_answer = answers[i]
                grade_str = CHOICE_LETTER_TO_STRING.get(grade_letter, "NOT_ATTEMPTED")

                detailed_rows.append(
                    {
                        "metadata": row.get("metadata", ""),
                        "problem": row.get("problem", ""),
                        "answer": row.get("answer", ""),
                        "model_answer": model_answer,
                        "grade": grade_str,
                        "prompt_mode": str(self.prompt_mode),
                        "run_index": self.run_index,
                        "batch_size": self.batch_size,
                        "is_correct": is_correct,
                        "is_incorrect": is_incorrect,
                        "is_not_attempted": is_not_attempted,
                    }
                )
                batch_results.append(
                    SingleEvalResult(
                        html="",
                        score=is_correct,
                        convo=[],
                        metrics={
                            "is_correct": float(is_correct),
                            "is_incorrect": float(is_incorrect),
                            "is_not_attempted": float(is_not_attempted),
                        },
                    )
                )
            return batch_results

        all_results: list[SingleEvalResult] = []
        batch_outputs = common.map_with_progress(process_batch, self.batches, num_threads=self.num_threads)
        for batch_result in batch_outputs:
            all_results.extend(batch_result)

        detailed_df = pandas.DataFrame(detailed_rows)
        detailed_df.to_csv(detailed_csv, index=False, encoding="utf-8-sig")
        detailed_df[["metadata", "problem", "answer", "model_answer", "grade"]].to_csv(
            answer_csv, index=False, encoding="utf-8-sig"
        )

        paper_metrics = compute_paper_metrics(detailed_rows)
        aggregate_row = {
            "prompt_mode": str(self.prompt_mode),
            "run_index": self.run_index,
            "dataset": self.base.dataset_path,
            "num_examples": len(self.examples),
            **self.experiment_meta,
            **paper_metrics.as_dict(),
        }
        pandas.DataFrame([aggregate_row]).to_csv(aggregate_csv, index=False, encoding="utf-8-sig")

        print(f"\n=== Batch run summary: {self.prompt_mode} (run {self.run_index}) ===")
        print(f"CO: {paper_metrics.co_pct:.2f}% | IN: {paper_metrics.in_pct:.2f}% | NA: {paper_metrics.na_pct:.2f}%")
        print(f"CGA: {paper_metrics.cga_pct:.2f}% | F1: {paper_metrics.f1_pct:.2f}%")
        print(f"API calls used: ~{len(self.batches) * 2} (answer+grade)")
        print(f"Detailed CSV: {detailed_csv}")

        eval_result = common.aggregate_results(all_results)
        eval_result.metadata = {
            "paper_metrics": paper_metrics.as_dict(),
            "detailed_csv": str(detailed_csv),
            "aggregate_csv": str(aggregate_csv),
            "prompt_mode": str(self.prompt_mode),
            "run_index": self.run_index,
            "batch_size": self.batch_size,
        }
        return eval_result
