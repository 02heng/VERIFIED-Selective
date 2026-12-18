"""Batch prompt builders — multiple questions per API call."""

from __future__ import annotations

import re
from typing import Callable

from prompts import PromptMode, build_prompt
from prompts_zh import build_prompt_zh

DEFAULT_BATCH_SIZE = 10


def chunk_examples(examples: list[dict], batch_size: int) -> list[list[dict]]:
    if batch_size <= 1:
        return [[ex] for ex in examples]
    return [examples[i : i + batch_size] for i in range(0, len(examples), batch_size)]


def _questions_block(items: list[dict], *, q_key: str = "problem") -> str:
    return "\n".join(f"Q{i}: {row.get(q_key, '')}" for i, row in enumerate(items, 1))


def _answer_format_en(n: int) -> str:
    lines = "\n".join(f"[A{i}] <answer for Q{i}>" for i in range(1, n + 1))
    return (
        f"Answer each question independently. Use EXACTLY {n} lines in this format:\n"
        f"{lines}\n"
        "Do not merge answers. One line per question."
    )


def _answer_format_zh(n: int) -> str:
    lines = "\n".join(f"[A{i}] <第{i}题答案>" for i in range(1, n + 1))
    return (
        f"请逐题独立作答，必须严格输出 {n} 行，格式如下：\n"
        f"{lines}\n"
        "不要合并答案，每题一行。"
    )


def _mode_preamble_en(mode: PromptMode | str) -> str:
    mode_val = mode.value if isinstance(mode, PromptMode) else str(mode)
    preambles = {
        "no_prompt": "Answer each question with a short factual response. If unsure, say you do not know.",
        "cot": "For each question, reason step by step briefly, then give the final answer on the [An] line.",
        "self_consistency": (
            "For each question, use three reasoning paths mentally, pick the majority answer, "
            "then write it on the [An] line."
        ),
        "cove": (
            "For each question, verify key claims before answering. "
            "Put only the final verified answer on the [An] line."
        ),
        "rag_style": (
            "For each question, recall a supporting fact from parametric knowledge, "
            "then put the final answer on the [An] line."
        ),
        "verified": (
            "For EACH question, apply the VERIFIED framework independently "
            "(route → verify → consistency → reasoning → threshold check), "
            "then output only the concise final answer on the [An] line."
        ),
    }
    if mode_val.startswith("verified"):
        label = mode_val.replace("_", " ")
        return (
            f"For EACH question, apply the {label} prompting strategy independently "
            "(VERIFIED framework variant), then output only the concise final answer on the [An] line."
        )
    return preambles.get(mode_val, preambles["no_prompt"])


def _mode_preamble_zh(mode: PromptMode | str) -> str:
    mode_val = mode.value if isinstance(mode, PromptMode) else str(mode)
    preambles = {
        "no_prompt": "请用简短、准确的中文逐题回答。若不确定，请说明不知道。",
        "cot": "请逐题逐步推理，在 [An] 行给出最终答案。",
        "self_consistency": "请逐题用三种推理路径思考，选择多数支持的答案，写在 [An] 行。",
        "cove": "请逐题使用验证链（CoVe）核验后再作答，最终答案写在 [An] 行。",
        "rag_style": "请逐题先回忆支持事实，再将最终答案写在 [An] 行。",
        "verified": (
            "请对每一题独立使用 VERIFIED 框架（路由→验证→一致性→推理→阈值），"
            "仅在 [An] 行输出简洁最终答案。"
        ),
    }
    if mode_val.startswith("verified"):
        label = mode_val.replace("_", " ")
        return (
            f"请对每一题独立使用 {label} 提示策略（VERIFIED 变体），"
            "仅在 [An] 行输出简洁最终答案。"
        )
    return preambles.get(mode_val, preambles["no_prompt"])


def build_batch_prompt_en(
    items: list[dict],
    mode: PromptMode | str,
    *,
    forced_domain: str | None = None,
    topic: str | None = None,
    domain_threshold: int | None = None,
) -> str:
    if len(items) == 1:
        row = items[0]
        t = forced_domain or row.get("domain") or topic
        return build_prompt(
            row.get("problem", ""),
            mode,
            domain_threshold=domain_threshold,
            forced_domain=forced_domain or t,
            topic=t,
        )

    n = len(items)
    return (
        f"{_mode_preamble_en(mode)}\n\n"
        f"{_questions_block(items)}\n\n"
        f"{_answer_format_en(n)}"
    )


def build_batch_prompt_zh(
    items: list[dict],
    mode: PromptMode | str,
    *,
    forced_domain: str | None = None,
    topic: str | None = None,
    domain_threshold: int | None = None,
) -> str:
    if len(items) == 1:
        row = items[0]
        t = forced_domain or topic
        return build_prompt_zh(
            row.get("problem", ""),
            mode,
            domain_threshold=domain_threshold,
            forced_domain=forced_domain or t,
            topic=t,
        )

    n = len(items)
    return (
        f"{_mode_preamble_zh(mode)}\n\n"
        f"{_questions_block(items)}\n\n"
        f"{_answer_format_zh(n)}"
    )


def parse_batch_answers(text: str, n: int) -> list[str]:
    answers = [""] * n
    for match in re.finditer(r"\[A(\d+)\]\s*(.+?)(?=\[A\d+\]|\Z)", text, re.DOTALL | re.IGNORECASE):
        idx = int(match.group(1)) - 1
        if 0 <= idx < n:
            answers[idx] = match.group(2).strip()

    for i in range(n):
        if answers[i]:
            continue
        for pat in (
            rf"(?im)^Q{i + 1}\s*[:：].*?\n(?:Final Answer|最终答案)\s*[:：]\s*(.+?)(?=\nQ|\Z)",
            rf"(?im)^(?:Final Answer|最终答案)\s*[:：]\s*(.+?)(?=\n(?:Final Answer|最终答案|Q\d+)|\Z)",
        ):
            m = re.search(pat, text)
            if m:
                answers[i] = m.group(1).strip()
                break

    if not any(answers):
        parts = [p.strip() for p in re.split(r"\n{2,}", text.strip()) if p.strip()]
        for i, part in enumerate(parts[:n]):
            answers[i] = part

    return answers


BATCH_GRADER_TEMPLATE_EN = """
Grade each question-answer pair below as CORRECT (A), INCORRECT (B), or NOT_ATTEMPTED (C).
Use the same rules as single-item grading: semantic match, no contradiction with gold target.

{items_block}

Reply with EXACTLY {n} lines:
[G1] A
[G2] B
...
Use only A, B, or C after each [Gn] tag.
""".strip()


BATCH_GRADER_TEMPLATE_ZH = """
请对以下每道题的预测答案进行评分：A=正确，B=错误，C=未尝试。
规则与单题评分相同：语义匹配即可，不能与标准答案矛盾。

{items_block}

请严格输出 {n} 行：
[G1] A
[G2] B
...
[Gn] 后只能是 A、B 或 C。
""".strip()


def build_batch_grader_prompt_en(items: list[tuple[str, str, str]]) -> str:
    blocks = []
    for i, (question, gold, predicted) in enumerate(items, 1):
        blocks.append(
            f"[{i}]\nQuestion: {question}\nGold target: {gold}\nPredicted answer: {predicted}"
        )
    return BATCH_GRADER_TEMPLATE_EN.format(
        items_block="\n\n".join(blocks),
        n=len(items),
    )


def build_batch_grader_prompt_zh(items: list[tuple[str, str, str]]) -> str:
    blocks = []
    for i, (question, gold, predicted) in enumerate(items, 1):
        blocks.append(
            f"[{i}]\n问题: {question}\n正确答案: {gold}\n预测答案: {predicted}"
        )
    return BATCH_GRADER_TEMPLATE_ZH.format(
        items_block="\n\n".join(blocks),
        n=len(items),
    )


def parse_batch_grades(text: str, n: int) -> list[str]:
    letters = ["C"] * n
    for match in re.finditer(r"\[G(\d+)\]\s*([ABC])", text, re.IGNORECASE):
        idx = int(match.group(1)) - 1
        if 0 <= idx < n:
            letters[idx] = match.group(2).upper()

    if all(g == "C" for g in letters):
        found = re.findall(r"\b([ABC])\b", text.upper())
        for i, letter in enumerate(found[:n]):
            letters[i] = letter

    return letters


def estimate_api_calls(
    num_examples: int,
    num_conditions: int,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    languages: int = 2,
    runs: int = 1,
) -> int:
    batches_per_condition = (num_examples + batch_size - 1) // batch_size
    return languages * num_conditions * runs * batches_per_condition * 2
