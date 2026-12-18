"""Batch Chinese-SimpleQA evaluation."""

from __future__ import annotations

import time

import pandas

import common
from batch_prompts import (
    build_batch_grader_prompt_zh,
    build_batch_prompt_zh,
    chunk_examples,
    parse_batch_answers,
    parse_batch_grades,
)
from chinese_eval import CHOICE_LETTER_TO_STRING, ChineseSimpleQAEval
from custom_types import EvalResult, SamplerBase, SingleEvalResult
from domain_utils_zh import normalize_chinese_row, parse_chinese_domain
from metrics_utils import compute_paper_metrics
from prompts import PromptMode


class BatchChineseSimpleQAEval(ChineseSimpleQAEval):
    def __init__(self, *args, batch_size: int = 10, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = max(1, batch_size)
        self.experiment_meta = dict(self.experiment_meta)
        self.experiment_meta["batch_size"] = self.batch_size
        self.batches = chunk_examples(self.examples, self.batch_size)

    def __call__(self, sampler: SamplerBase) -> EvalResult:
        timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        prefix = f"{self.prompt_mode}_batch{self.batch_size}_run{self.run_index:02d}_{timestamp}"
        detailed_csv = self.output_dir / f"detailed_results_{prefix}.csv"
        aggregate_csv = self.output_dir / f"aggregate_metrics_{prefix}.csv"

        detailed_rows: list[dict] = []
        print(
            f"[Batch ZH] {len(self.examples)} 题 → {len(self.batches)} 批 "
            f"(size={self.batch_size}), 约 {len(self.batches)*2} 次 API 调用"
        )

        def process_batch(batch: list[dict]) -> list[SingleEvalResult]:
            batch = [normalize_chinese_row(x) for x in batch]
            prompt = build_batch_prompt_zh(
                batch,
                self.prompt_mode,
                forced_domain=self.forced_domain,
                domain_threshold=self.domain_threshold,
            )
            response = sampler([sampler._pack_message(content=prompt, role="user")])
            answers = parse_batch_answers(response.response_text, len(batch))

            grade_items = [
                (row.get("problem", ""), row.get("answer", ""), answers[i])
                for i, row in enumerate(batch)
            ]
            grader_prompt = build_batch_grader_prompt_zh(grade_items)
            grade_resp = self.grader_model(
                [self.grader_model._pack_message(content=grader_prompt, role="user")]
            )
            grade_letters = parse_batch_grades(grade_resp.response_text, len(batch))

            batch_results: list[SingleEvalResult] = []
            for i, row in enumerate(batch):
                topic = self.forced_domain or parse_chinese_domain(row)
                grade_letter = grade_letters[i]
                is_correct = grade_letter == "A"
                is_incorrect = grade_letter == "B"
                is_not_attempted = grade_letter == "C"
                grade_str = CHOICE_LETTER_TO_STRING.get(grade_letter, "未尝试")

                detailed_rows.append(
                    {
                        "primary_category": row.get("primary_category", topic),
                        "secondary_category": row.get("secondary_category", ""),
                        "problem": row.get("problem", ""),
                        "answer": row.get("answer", ""),
                        "model_answer": answers[i],
                        "grade": grade_str,
                        "prompt_mode": self.prompt_mode,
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

        paper_metrics = compute_paper_metrics(detailed_rows)
        aggregate_row = {
            "prompt_mode": self.prompt_mode,
            "run_index": self.run_index,
            "dataset": self.dataset_path,
            "num_examples": len(self.examples),
            **self.experiment_meta,
            **paper_metrics.as_dict(),
        }
        pandas.DataFrame([aggregate_row]).to_csv(aggregate_csv, index=False, encoding="utf-8-sig")

        print(f"\n=== 批量运行摘要: {self.prompt_mode} (run {self.run_index}) ===")
        print(f"CO: {paper_metrics.co_pct:.2f}% | IN: {paper_metrics.in_pct:.2f}% | NA: {paper_metrics.na_pct:.2f}%")
        print(f"CGA: {paper_metrics.cga_pct:.2f}% | F1: {paper_metrics.f1_pct:.2f}%")
        print(f"API 调用约: {len(self.batches) * 2} 次")
        print(f"Detailed CSV: {detailed_csv}")

        eval_result = common.aggregate_results(all_results)
        eval_result.metadata = {
            "paper_metrics": paper_metrics.as_dict(),
            "detailed_csv": str(detailed_csv),
            "aggregate_csv": str(aggregate_csv),
            "prompt_mode": self.prompt_mode,
            "run_index": self.run_index,
            "batch_size": self.batch_size,
        }
        return eval_result
