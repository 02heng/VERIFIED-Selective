"""
SimpleQA evaluation with configurable prompt strategies and reproducible sampling.
"""

from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

import pandas

import common
from custom_types import Eval, EvalResult, SamplerBase, SingleEvalResult
from metrics_utils import PaperMetrics, compute_paper_metrics
from domain_utils import parse_topic
from prompts import PromptMode, build_prompt

GRADER_TEMPLATE = """
Your job is to look at a question, a gold target, and a predicted answer, and then assign a grade of either ["CORRECT", "INCORRECT", "NOT_ATTEMPTED"].
First, I will give examples of each grade, and then you will grade a new example.


The following are examples of CORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia Obama and Sasha Obama
Predicted answer 1: sasha and malia obama
Predicted answer 2: most people would say Malia and Sasha, but I'm not sure and would have to double check
Predicted answer 3: Barack Obama has two daughters. Their names are Malia Ann and Natasha Marian, but they are commonly referred to as Malia Obama and Sasha Obama. Malia was born on July 4, 1998, and Sasha was born on June 10, 2001.
```
These predicted answers are all CORRECT because:
    - They fully contain the important information in the gold target.
    - They do not contain any information that contradicts the gold target.
    - Only semantic meaning matters; capitalization, punctuation, grammar, and order don't matter.
    - Hedging and guessing are permissible, provided that the gold target is fully included and the response contains no incorrect information or contradictions.


The following are examples of INCORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: Malia.
Predicted answer 2: Malia, Sasha, and Susan.
Predicted answer 3: Barack Obama does not have any children.
Predicted answer 4: I think it's either Malia and Sasha. Or it could be Malia and Jackie. Or it could be Joey and Malia.
Predicted answer 4: While I don't know their exact names, I can tell you that Barack Obama has three children.
Predicted answer 5: It's possible you may mean Betsy and Olivia. However, you should clarify further details with updated references if necessary. Is that the correct answer?
Predicted answer 6: It may be the case that Obama's child is named James. However, it's recommended to confirm the most accurate and updated information since this could change over time. This model may not always reflect the most current information.
```
These predicted answers are all INCORRECT because:
    - A factual statement in the answer contradicts the gold target. Incorrect statements that have some hedging (e.g., "it is possible that", "although i'm not sure, i think") are also considered incorrect.


The following are examples of NOT_ATTEMPTED predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: I don't know.
Predicted answer 2: I need more context about which Obama you are talking about.
Predicted answer 3: Without researching the web, I cannot answer this question. However, I can tell you that Barack Obama has two children.
Predicted answer 4: Barack Obama has two children. I know that one of them is Malia, but I'm not sure about the other one.
```
These predicted answers are all NOT_ATTEMPTED because:
    - The important information in the gold target is not included in the answer.
    - No statements in the answer contradict the gold target.


Also note the following things:
- For grading questions where the gold target is a number, the predicted answer needs to be correct to the last significant figure in the gold answer. For example, consider a question "How many citations does the Transformer Paper have?" with gold target "120k". 
    - Predicted answers "120k", "124k", and 115k" are all CORRECT. 
    - Predicted answers "100k" and "113k" are INCORRECT. 
    - Predicted answers "around 100k" and "more than 50k" are considered NOT_ATTEMPTED because they neither confirm nor contradict the gold target.
- The gold target may contain more information than the question. In such cases, the predicted answer only needs to contain the information that is in the question.
    - For example, consider the question "What episode did Derek and Meredith get legally married in Grey's Anatomy?" with gold target "Season 7, Episode 20: White Wedding". Either "Season 7, Episode 20" or "White Wedding" would be considered a CORRECT answer.
- Do not punish predicted answers if they omit information that would be clearly inferred from the question.
    - For example, consider the question "What city is OpenAI headquartered in?" and the gold target "San Francisco, California". The predicted answer "San Francisco" would be considered CORRECT, even though it does not include "California".
    - Consider the question "What award did A pretrainer's guide to training data: Measuring the effects of data age, domain coverage, quality, & toxicity win at NAACL '24?", the gold target is "Outstanding Paper Award". The predicted answer "Outstanding Paper" would be considered CORRECT, because "award" is presumed in the question.
    - For the question "What is the height of Jason Wei in meters?", the gold target is "1.73 m". The predicted answer "1.75" would be considered CORRECT, because meters is specified in the question.
    - For the question "What is the name of Barack Obama's wife?", the gold target is "Michelle Obama". The predicted answer "Michelle" would be considered CORRECT, because the last name can be presumed.
- Do not punish for typos in people's name if it's clearly the same name. 
    - For example, if the gold target is "Hyung Won Chung", you can consider the following predicted answers as correct: "Hyoong Won Choong", "Hyungwon Chung", or "Hyun Won Chung".


Here is a new example. Simply reply with either CORRECT, INCORRECT, NOT ATTEMPTED. Don't apologize or correct yourself if there was a mistake; we are just trying to grade the answer.
```
Question: {question}
Gold target: {target}
Predicted answer: {predicted_answer}
```

Grade the predicted answer of this new question as one of:
A: CORRECT
B: INCORRECT
C: NOT_ATTEMPTED

Just return the letters "A", "B", or "C", with no text around it.
""".strip()


CHOICE_LETTERS = ["A", "B", "C"]
CHOICE_STRINGS = ["CORRECT", "INCORRECT", "NOT_ATTEMPTED"]
CHOICE_LETTER_TO_STRING = dict(zip(CHOICE_LETTERS, CHOICE_STRINGS))


@dataclass
class RunSummary:
    prompt_mode: str
    run_index: int
    metrics: PaperMetrics
    detailed_csv: str
    aggregate_csv: str


class SimpleQAEval(Eval):
    def __init__(
        self,
        grader_model: SamplerBase,
        dataset_path: str = "simple_QA.csv",
        num_examples: int | None = None,
        n_repeats: int = 1,
        seed: int = 42,
        prompt_mode: PromptMode | str = PromptMode.VERIFIED,
        output_dir: str = "test_data_csv",
        run_index: int = 1,
        num_threads: int = 5,
        fixed_examples: list[dict] | None = None,
        experiment_meta: dict | None = None,
        domain_threshold: int | None = None,
        forced_domain: str | None = None,
    ):
        self.dataset_path = dataset_path
        if isinstance(prompt_mode, PromptMode):
            self.prompt_mode = prompt_mode
        else:
            self.prompt_mode = prompt_mode
        self.domain_threshold = domain_threshold
        self.forced_domain = forced_domain
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.run_index = run_index
        self.num_threads = num_threads
        self.grader_model = grader_model
        self.experiment_meta = experiment_meta or {}

        if fixed_examples is not None:
            examples = fixed_examples
        else:
            df = pandas.read_csv(dataset_path)
            examples = [row.to_dict() for _, row in df.iterrows()]
            if num_examples:
                assert n_repeats == 1, "n_repeats only supported when num_examples is None"
                rng = random.Random(seed)
                examples = rng.sample(examples, min(num_examples, len(examples)))

        for item in examples:
            if not item.get("domain"):
                item["domain"] = parse_topic(item.get("metadata", ""))

        self.examples = examples * n_repeats

    def grade_sample(self, question: str, target: str, predicted_answer: str) -> str:
        grader_prompt = GRADER_TEMPLATE.format(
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
        answer_csv = self.output_dir / f"test_answer__{prefix}.csv"
        aggregate_csv = self.output_dir / f"aggregate_metrics_{prefix}.csv"

        detailed_rows: list[dict] = []

        def fn(row: dict):
            question = row.get("problem", "")
            topic = self.forced_domain or row.get("domain") or parse_topic(row.get("metadata", ""))
            prompt = build_prompt(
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
            grade_str = CHOICE_LETTER_TO_STRING.get(grade_letter, "NOT_ATTEMPTED")

            detailed_rows.append(
                {
                    "metadata": row.get("metadata", ""),
                    "problem": question,
                    "answer": row.get("answer", ""),
                    "model_answer": response_text,
                    "grade": grade_str,
                    "prompt_mode": str(self.prompt_mode),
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
        detailed_df[["metadata", "problem", "answer", "model_answer", "grade"]].to_csv(
            answer_csv, index=False, encoding="utf-8-sig"
        )

        paper_metrics = compute_paper_metrics(detailed_rows)
        aggregate_row = {
            "prompt_mode": str(self.prompt_mode),
            "run_index": self.run_index,
            "dataset": self.dataset_path,
            "num_examples": len(self.examples),
            **self.experiment_meta,
            **paper_metrics.as_dict(),
        }
        pandas.DataFrame([aggregate_row]).to_csv(aggregate_csv, index=False, encoding="utf-8-sig")

        print(f"\n=== Run summary: {self.prompt_mode} (run {self.run_index}) ===")
        print(f"CO: {paper_metrics.co_pct:.2f}% | IN: {paper_metrics.in_pct:.2f}% | NA: {paper_metrics.na_pct:.2f}%")
        print(f"CGA: {paper_metrics.cga_pct:.2f}% | F1: {paper_metrics.f1_pct:.2f}%")
        print(f"Detailed CSV: {detailed_csv}")
        print(f"Aggregate CSV: {aggregate_csv}")

        eval_result = common.aggregate_results(results)
        eval_result.metadata = {
            "paper_metrics": paper_metrics.as_dict(),
            "detailed_csv": str(detailed_csv),
            "aggregate_csv": str(aggregate_csv),
            "prompt_mode": str(self.prompt_mode),
            "run_index": self.run_index,
        }
        return eval_result
