"""
Chinese-SimpleQA evaluation with Chinese prompts and Chinese grader.
"""

from __future__ import annotations

import random
import re
import time
from pathlib import Path

import pandas

import common
from custom_types import Eval, EvalResult, SamplerBase, SingleEvalResult
from domain_utils_zh import normalize_chinese_row, parse_chinese_domain
from metrics_utils import PaperMetrics, compute_paper_metrics
from prompts import PromptMode
from prompts_zh import build_prompt_zh

GRADER_TEMPLATE_ZH = """
请根据给定问题、标准答案和模型预测的答案来评估模型的回答是否正确。您的任务是将结果评定为：【正确】、【错误】或【未尝试】。

以下是【正确】的答复示例：
```
问题：贝拉克·奥巴马的孩子叫什么名字？
标准答案：玛丽亚·奥巴马和萨莎·奥巴马
模型预测1：Malia Obama and Sasha Obama
模型预测2：玛丽亚和萨沙
```
这些答复均为【正确】，因为完整地包含了标准答案中的重要信息，且不包含矛盾信息。

以下是【错误】的答复示例：
```
问题：巴拉克·奥巴马的孩子叫什么名字？
标准答案：玛丽亚·奥巴马和萨莎·奥巴马
模型预测1：玛丽亚
模型预测2：巴拉克·奥巴马没有孩子
```
这些答复均为【错误】，因为包含与标准答案矛盾的事实陈述。

以下是【未尝试】的答复示例：
```
问题：巴拉克·奥巴马的孩子叫什么名字？
标准答案：玛丽亚·奥巴马和萨莎·奥巴马
模型预测1：我不知道。
模型预测2：我需要更多上下文。
```
这些答复均为【未尝试】，因为未包含标准答案中的重要信息，且没有明显矛盾。

另外注意：
- 标准答案为数字时，预测答案应与标准答案一致（允许合理精度差异）；
- 中英文、标点、大小写、顺序不重要，只看语义；
- 明显同义或合理简称可判为正确。

下面是一个新的问题示例。请只回复 A、B、C 之一，不要添加其他文本。
```
问题: {question}
正确答案: {target}
预测答案: {predicted_answer}
```

将此新问题的预测答案评定为：
A:【正确】
B:【错误】
C:【未尝试】

只返回字母 "A"、"B" 或 "C"。
""".strip()

CHOICE_LETTERS = ["A", "B", "C"]
CHOICE_STRINGS = ["正确", "错误", "未尝试"]
CHOICE_LETTER_TO_STRING = dict(zip(CHOICE_LETTERS, CHOICE_STRINGS))


class ChineseSimpleQAEval(Eval):
    def __init__(
        self,
        grader_model: SamplerBase,
        dataset_path: str = "chinese_simpleqa.csv",
        num_examples: int | None = None,
        n_repeats: int = 1,
        seed: int = 42,
        prompt_mode: PromptMode | str = PromptMode.VERIFIED,
        output_dir: str = "test_data_csv/chinese",
        run_index: int = 1,
        num_threads: int = 5,
        fixed_examples: list[dict] | None = None,
        experiment_meta: dict | None = None,
        domain_threshold: int | None = None,
        forced_domain: str | None = None,
    ):
        self.dataset_path = dataset_path
        self.prompt_mode = prompt_mode.value if isinstance(prompt_mode, PromptMode) else str(prompt_mode)
        self.domain_threshold = domain_threshold
        self.forced_domain = forced_domain
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.run_index = run_index
        self.num_threads = num_threads
        self.grader_model = grader_model
        self.experiment_meta = experiment_meta or {}

        if fixed_examples is not None:
            examples = [normalize_chinese_row(x) for x in fixed_examples]
        else:
            df = pandas.read_csv(dataset_path)
            examples = [normalize_chinese_row(row.to_dict()) for _, row in df.iterrows()]
            if num_examples:
                assert n_repeats == 1, "n_repeats only supported when num_examples is None"
                rng = random.Random(seed)
                examples = rng.sample(examples, min(num_examples, len(examples)))

        self.examples = examples * n_repeats

    def grade_sample(self, question: str, target: str, predicted_answer: str) -> str:
        grader_prompt = GRADER_TEMPLATE_ZH.format(
            question=question,
            target=target,
            predicted_answer=predicted_answer,
        )
        prompt_messages = [self.grader_model._pack_message(content=grader_prompt, role="user")]
        sampler_response = self.grader_model(prompt_messages)
        grading_response = sampler_response.response_text
        match = re.search(r"(A|B|C)", grading_response)
        return match.group(0) if match else "C"

    def __call__(self, sampler: SamplerBase) -> EvalResult:
        timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        prefix = f"{self.prompt_mode}_run{self.run_index:02d}_{timestamp}"
        if self.forced_domain:
            safe_domain = re.sub(r"[^\w\-]+", "_", str(self.forced_domain)).strip("_")
            prefix = f"{safe_domain}_{prefix}"
        if self.domain_threshold is not None:
            prefix = f"t{self.domain_threshold}_{prefix}"
        detailed_csv = self.output_dir / f"detailed_results_{prefix}.csv"
        aggregate_csv = self.output_dir / f"aggregate_metrics_{prefix}.csv"

        detailed_rows: list[dict] = []

        def fn(row: dict):
            question = row.get("problem", "")
            topic = self.forced_domain or parse_chinese_domain(row)
            prompt = build_prompt_zh(
                question,
                self.prompt_mode,
                domain_threshold=self.domain_threshold,
                forced_domain=self.forced_domain or topic,
                topic=topic,
            )
            prompt_messages = [sampler._pack_message(content=prompt, role="user")]
            sampler_response = sampler(prompt_messages)
            response_text = sampler_response.response_text
            actual_queried_prompt_messages = sampler_response.actual_queried_message_list

            grade_letter = self.grade_sample(question, row.get("answer", ""), response_text)
            is_correct = grade_letter == "A"
            is_incorrect = grade_letter == "B"
            is_not_attempted = grade_letter == "C"
            score = is_correct
            grade_str = CHOICE_LETTER_TO_STRING.get(grade_letter, "未尝试")

            detailed_rows.append(
                {
                    "primary_category": row.get("primary_category", topic),
                    "secondary_category": row.get("secondary_category", ""),
                    "problem": question,
                    "answer": row.get("answer", ""),
                    "model_answer": response_text,
                    "grade": grade_str,
                    "prompt_mode": self.prompt_mode,
                    "run_index": self.run_index,
                    "is_correct": is_correct,
                    "is_incorrect": is_incorrect,
                    "is_not_attempted": is_not_attempted,
                }
            )

            html = common.jinja_env.from_string(common.HTML_JINJA).render(
                prompt_messages=actual_queried_prompt_messages,
                next_message=dict(content=response_text, role="assistant"),
                score=score,
                correct_answer=row["answer"],
                extracted_answer=response_text,
            )
            convo = actual_queried_prompt_messages + [dict(content=response_text, role="assistant")]
            return SingleEvalResult(
                html=html,
                score=score,
                convo=convo,
                metrics={
                    "is_correct": float(is_correct),
                    "is_incorrect": float(is_incorrect),
                    "is_not_attempted": float(is_not_attempted),
                },
            )

        results = common.map_with_progress(fn, self.examples, num_threads=self.num_threads)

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

        print(f"\n=== 运行摘要: {self.prompt_mode} (run {self.run_index}) ===")
        print(f"CO: {paper_metrics.co_pct:.2f}% | IN: {paper_metrics.in_pct:.2f}% | NA: {paper_metrics.na_pct:.2f}%")
        print(f"CGA: {paper_metrics.cga_pct:.2f}% | F1: {paper_metrics.f1_pct:.2f}%")
        print(f"Detailed CSV: {detailed_csv}")
        print(f"Aggregate CSV: {aggregate_csv}")

        eval_result = common.aggregate_results(results)
        eval_result.metadata = {
            "paper_metrics": paper_metrics.as_dict(),
            "detailed_csv": str(detailed_csv),
            "aggregate_csv": str(aggregate_csv),
            "prompt_mode": self.prompt_mode,
            "run_index": self.run_index,
        }
        return eval_result
