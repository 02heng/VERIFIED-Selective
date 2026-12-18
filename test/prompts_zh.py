"""Chinese prompt strategies for Chinese-SimpleQA experiments."""

from __future__ import annotations

from domain_utils_zh import (
    DEFAULT_DOMAIN_THRESHOLD,
    format_domain_threshold_table,
    get_optimal_threshold,
)
from prompts import (
    ABLATION_MODES,
    ALL_BASELINE_MODES,
    STRONG_BASELINE_MODES,
    THRESHOLD_SENSITIVITY_MODES,
    PromptMode,
    parse_threshold_from_mode,
)

ABSTAIN_PHRASE = "我不知道该问题"


def build_verified_prompt_zh(
    question: str,
    *,
    routing: bool = True,
    rag_style: bool = True,
    consistency: bool = True,
    threshold: bool = True,
    fact_check_threshold: int = 90,
    domain_threshold: int | None = None,
    forced_domain: str | None = None,
    topic: str | None = None,
) -> str:
    sections: list[str] = [
        "你是一位严谨的中文问答助手。请使用下面的 VERIFIED 框架回答问题。",
        f'\n问题："{question}"\n',
        "请按以下步骤依次执行：\n",
    ]

    step = 1
    if routing:
        routing_hint = f"该问题所属领域为：{forced_domain}。" if forced_domain else ""
        sections.append(
            f"{step}. 智能路由层\n"
            f"{routing_hint}"
            "识别问题领域与敏感程度，输出：领域 | 敏感度 | 阈值\n"
        )
        step += 1

    fact_check_line = (
        f"生成初始答案，基于内部知识进行事实交叉验证，"
        f"若置信度低于 {fact_check_threshold}%，请标记不确定点。\n"
    )
    if not rag_style:
        fact_check_line = (
            f"生成初始答案，仅使用参数化知识进行事实交叉验证（不进行外部检索），"
            f"若置信度低于 {fact_check_threshold}%，请标记不确定点。\n"
        )

    sections.append(f"{step}. 初始验证与生成层\n{fact_check_line}")
    step += 1

    consistency_block = f"{step}. 一致性强化层\n校准术语表述"
    if rag_style:
        consistency_block += "，应用 RAG 风格的知识 grounding 指令"
    consistency_block += "，并比较至少 3 个候选答案。\n"
    if not consistency:
        consistency_block = (
            f"{step}. 一致性强化层\n"
            "校准术语表述，给出单一最佳答案（跳过多候选投票）。\n"
        )
    sections.append(consistency_block)
    step += 1

    sections.append(
        f"{step}. 逻辑推理层（Maieutic 树）\n"
        "构建包含支持与反对证据的推理树；若逻辑断裂则停止。\n"
    )
    step += 1

    resolved_topic = topic or forced_domain
    effective_threshold = (
        domain_threshold if domain_threshold is not None else get_optimal_threshold(resolved_topic)
    )

    if threshold:
        if domain_threshold is not None:
            threshold_text = (
                f"对所有领域统一应用 {domain_threshold}% 的置信度阈值。"
                f"若最终置信度仍低于 {domain_threshold}%，请严格输出：\"{ABSTAIN_PHRASE}\"。\n"
            )
        elif resolved_topic:
            threshold_text = (
                f"对「{resolved_topic}」领域应用经调优的置信度阈值 {effective_threshold}%。"
                f"若最终置信度仍低于 {effective_threshold}%，请严格输出：\"{ABSTAIN_PHRASE}\"。\n"
            )
        elif routing:
            threshold_text = (
                "按 Chinese-SimpleQA 调优结果应用分领域阈值：\n"
                f"{format_domain_threshold_table()}\n"
                f"若最终置信度低于对应领域阈值，请严格输出：\"{ABSTAIN_PHRASE}\"。\n"
            )
        else:
            threshold_text = (
                f"对所有领域统一应用 {DEFAULT_DOMAIN_THRESHOLD}% 的置信度阈值。"
                f"若最终置信度仍低于 {DEFAULT_DOMAIN_THRESHOLD}%，请严格输出：\"{ABSTAIN_PHRASE}\"。\n"
            )
        sections.append(f"{step}. 跨领域验证层\n{threshold_text}")
        step += 1
    else:
        sections.append(
            f"{step}. 跨领域验证层\n"
            "验证逻辑一致性，但不要拒答；始终给出你认为最准确的事实性答案。\n"
        )
        step += 1

    sections.append(
        f"{step}. 透明输出层\n"
        "仅输出置信度最高的最终答案。\n"
        "末尾附：简要推理摘要、参考资料（如有）以及 置信度：XX%\n"
    )
    step += 1

    sections.append(f"{step}. 返回最终答案\n请按上述结构给出最终事实性答案。")
    return "\n".join(sections)


def build_verified_selective_prompt_zh(
    question: str,
    *,
    domain_threshold: int | None = None,
    forced_domain: str | None = None,
    topic: str | None = None,
    cot: bool = True,
    verification: bool = True,
    domain_adaptive: bool = True,
    selective_abstention: bool = True,
) -> str:
    """Recommended selective VERIFIED (v1, Chinese): abstain only when verification fails AND confidence < T."""
    resolved_topic = topic or forced_domain
    if domain_adaptive and domain_threshold is None:
        threshold = get_optimal_threshold(resolved_topic)
    else:
        threshold = domain_threshold if domain_threshold is not None else DEFAULT_DOMAIN_THRESHOLD
    domain_hint = resolved_topic or "未知"
    threshold_table = format_domain_threshold_table()

    step1 = (
        "步骤 1 - 推理与初答\n简要推理，给出候选答案。"
        if cot
        else "步骤 1 - 直接初答\n不展示推理过程，直接给出候选答案。"
    )

    if verification:
        step2 = """步骤 2 - 可执行验证（必做）
(a) 列出 2-3 个关键断言；
(b) 逐条标注：支持 / 不支持 / 不确定；
(c) 仅当没有任何「不支持」时，verification_passed = 真。"""
        step3 = "步骤 3 - 置信度\n在验证后，给出 0-100% 的置信度估计。"
    else:
        step2 = """步骤 2 - 跳过断言验证\n不列出或标注断言。在下方拒答门控中设 verification_passed = 真。"""
        step3 = "步骤 3 - 置信度\n给出 0-100% 的置信度估计。"

    if selective_abstention:
        if domain_adaptive:
            threshold_block = f"""设该领域阈值 T = {threshold}%（按领域调优）。
Chinese-SimpleQA 分领域阈值参考（尽量匹配领域提示）：
{threshold_table}"""
        else:
            threshold_block = f"""所有领域使用统一阈值 T = {threshold}%（不使用分领域表）。"""
        step4 = f"""步骤 4 - 分领域选择性拒答
{threshold_block}

规则：
- 若 verification_passed 为真：一律输出答案（即使置信度 < T），不得拒答。
- 若 verification_passed 为假 且 置信度 < T：拒答，且仅输出：
  {ABSTAIN_PHRASE}
- 若 verification_passed 为假 但 置信度 ≥ T：仍输出答案。"""
    else:
        step4 = f"""步骤 4 - 无选择性拒答\n始终输出最佳事实性答案，不得拒答或使用「{ABSTAIN_PHRASE}」。"""

    return f"""你是严谨的中文事实问答助手。请使用 VERIFIED-Selective 策略：在尽量保持正确率(CO)的同时，通过分领域阈值将错误答案(IN)转为拒答(NA)。

问题："{question}"
领域提示（仅用于阈值）：{domain_hint}

请按以下步骤依次执行：

{step1}

{step2}

{step3}

{step4}

步骤 5 - 输出格式
若作答，最后一行必须是：
最终答案：<简短事实性答案>

若拒答，仅输出：
{ABSTAIN_PHRASE}

不要在最终答案之后输出置信度或验证表格。"""


COT_TEMPLATE_ZH = """
请逐步回答以下事实性问题。
简要展示推理过程，并在最后一行给出：
最终答案：<答案>

问题：{question}
""".strip()

FEW_SHOT_TEMPLATE_ZH = """
请简洁、准确地回答事实性问题。

示例 1
问题：1921 年诺贝尔物理学奖获得者是谁？
最终答案：阿尔伯特·爱因斯坦

示例 2
问题：法国的首都是哪里？
最终答案：巴黎

示例 3
问题：第二次世界大战在哪一年结束？
最终答案：1945

请回答下面的问题。
问题：{question}
最终答案：
""".strip()

SELF_CONSISTENCY_TEMPLATE_ZH = """
请用三种不同推理路径独立回答下面的问题三次。
然后选择至少 2 条路径共同支持的那个答案。
仅在最后一行输出：
最终答案：<答案>

问题：{question}
""".strip()

COVE_TEMPLATE_ZH = """
请使用验证链（Chain-of-Verification）回答问题：

1. 给出初始答案；
2. 为每个关键断言生成验证问题；
3. 回答这些验证问题；
4. 若验证失败则修正初始答案；
5. 仅在最后一行输出：
最终答案：<答案>

问题：{question}
""".strip()

RAG_STYLE_TEMPLATE_ZH = """
在回答前，先从参数化知识中回忆相关事实（RAG 风格提示，不使用外部检索器）。
简要写出关键支持事实，然后回答。

格式：
支持事实：...
最终答案：<答案>

问题：{question}
""".strip()

NO_PROMPT_TEMPLATE_ZH = """
请用简短、准确的中文回答以下问题。
若不确定，请说明不知道。

问题：{question}
""".strip()


def build_prompt_zh(
    question: str,
    mode: PromptMode | str,
    *,
    domain_threshold: int | None = None,
    forced_domain: str | None = None,
    topic: str | None = None,
) -> str:
    if isinstance(mode, str):
        try:
            mode = PromptMode(mode)
        except ValueError:
            pass

    threshold_from_mode = parse_threshold_from_mode(mode)
    effective_threshold = domain_threshold if domain_threshold is not None else threshold_from_mode
    resolved_topic = topic or forced_domain

    if isinstance(mode, PromptMode):
        builders = {
            PromptMode.NO_PROMPT: lambda q: NO_PROMPT_TEMPLATE_ZH.format(question=q),
            PromptMode.COT: lambda q: COT_TEMPLATE_ZH.format(question=q),
            PromptMode.FEW_SHOT: lambda q: FEW_SHOT_TEMPLATE_ZH.format(question=q),
            PromptMode.SELF_CONSISTENCY: lambda q: SELF_CONSISTENCY_TEMPLATE_ZH.format(question=q),
            PromptMode.COVE: lambda q: COVE_TEMPLATE_ZH.format(question=q),
            PromptMode.RAG_STYLE: lambda q: RAG_STYLE_TEMPLATE_ZH.format(question=q),
            PromptMode.VERIFIED: lambda q: build_verified_prompt_zh(
                q,
                domain_threshold=effective_threshold,
                forced_domain=forced_domain,
                topic=resolved_topic,
            ),
            PromptMode.VERIFIED_SELECTIVE: lambda q: build_verified_selective_prompt_zh(
                q,
                domain_threshold=effective_threshold,
                forced_domain=forced_domain,
                topic=resolved_topic,
            ),
            PromptMode.VERIFIED_SELECTIVE_NO_VERIFICATION: lambda q: build_verified_selective_prompt_zh(
                q,
                domain_threshold=effective_threshold,
                forced_domain=forced_domain,
                topic=resolved_topic,
                verification=False,
            ),
            PromptMode.VERIFIED_SELECTIVE_NO_DOMAIN_THRESHOLD: lambda q: build_verified_selective_prompt_zh(
                q,
                domain_threshold=DEFAULT_DOMAIN_THRESHOLD,
                forced_domain=forced_domain,
                topic=resolved_topic,
                domain_adaptive=False,
            ),
            PromptMode.VERIFIED_SELECTIVE_NO_THRESHOLD: lambda q: build_verified_selective_prompt_zh(
                q,
                domain_threshold=effective_threshold,
                forced_domain=forced_domain,
                topic=resolved_topic,
                selective_abstention=False,
            ),
            PromptMode.VERIFIED_SELECTIVE_NO_COT: lambda q: build_verified_selective_prompt_zh(
                q,
                domain_threshold=effective_threshold,
                forced_domain=forced_domain,
                topic=resolved_topic,
                cot=False,
            ),
            PromptMode.VERIFIED_NO_ROUTING: lambda q: build_verified_prompt_zh(
                q, routing=False, topic=resolved_topic
            ),
            PromptMode.VERIFIED_NO_RAG: lambda q: build_verified_prompt_zh(
                q, rag_style=False, topic=resolved_topic
            ),
            PromptMode.VERIFIED_NO_CONSISTENCY: lambda q: build_verified_prompt_zh(
                q, consistency=False, topic=resolved_topic
            ),
            PromptMode.VERIFIED_NO_THRESHOLD: lambda q: build_verified_prompt_zh(q, threshold=False),
            PromptMode.VERIFIED_T85: lambda q: build_verified_prompt_zh(q, domain_threshold=85),
            PromptMode.VERIFIED_T90: lambda q: build_verified_prompt_zh(q, domain_threshold=90),
            PromptMode.VERIFIED_T95: lambda q: build_verified_prompt_zh(q, domain_threshold=95),
        }
        builder = builders.get(mode)
        if builder is None:
            raise ValueError(f"Unsupported prompt mode: {mode}")
        return builder(question)

    if threshold_from_mode is not None:
        return build_verified_prompt_zh(
            question,
            domain_threshold=effective_threshold,
            forced_domain=forced_domain,
            topic=resolved_topic,
        )

    raise ValueError(f"Unsupported prompt mode: {mode}")
