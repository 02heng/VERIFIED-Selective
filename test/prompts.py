"""Prompt strategies, ablation variants, and threshold sensitivity for SimpleQA experiments."""

from __future__ import annotations

from enum import Enum

from domain_utils import (
    DEFAULT_DOMAIN_THRESHOLD,
    format_domain_threshold_table,
    get_optimal_threshold,
    get_selective_v2_threshold,
)


class PromptMode(str, Enum):
    NO_PROMPT = "no_prompt"
    VERIFIED = "verified"
    VERIFIED_SELECTIVE = "verified_selective"
    VERIFIED_SELECTIVE_V2 = "verified_selective_v2"
    VERIFIED_SELECTIVE_NO_VERIFICATION = "verified_selective_no_verification"
    VERIFIED_SELECTIVE_NO_DOMAIN_THRESHOLD = "verified_selective_no_domain_threshold"
    VERIFIED_SELECTIVE_NO_THRESHOLD = "verified_selective_no_threshold"
    VERIFIED_SELECTIVE_NO_COT = "verified_selective_no_cot"
    COT = "cot"
    FEW_SHOT = "few_shot"
    SELF_CONSISTENCY = "self_consistency"
    COVE = "cove"
    RAG_STYLE = "rag_style"
    # Ablation variants (full VERIFIED with one component removed)
    VERIFIED_NO_ROUTING = "verified_no_routing"
    VERIFIED_NO_RAG = "verified_no_rag"
    VERIFIED_NO_CONSISTENCY = "verified_no_consistency"
    VERIFIED_NO_THRESHOLD = "verified_no_threshold"
    # Threshold sensitivity (uniform domain threshold)
    VERIFIED_T85 = "verified_t85"
    VERIFIED_T90 = "verified_t90"
    VERIFIED_T95 = "verified_t95"


STRONG_BASELINE_MODES = [
    PromptMode.NO_PROMPT,
    PromptMode.COT,
    PromptMode.SELF_CONSISTENCY,
    PromptMode.COVE,
    PromptMode.RAG_STYLE,
]

ABLATION_MODES = [
    PromptMode.VERIFIED,
    PromptMode.VERIFIED_NO_ROUTING,
    PromptMode.VERIFIED_NO_RAG,
    PromptMode.VERIFIED_NO_CONSISTENCY,
    PromptMode.VERIFIED_NO_THRESHOLD,
]

SELECTIVE_ABLATION_MODES = [
    PromptMode.VERIFIED_SELECTIVE,
    PromptMode.VERIFIED_SELECTIVE_NO_VERIFICATION,
    PromptMode.VERIFIED_SELECTIVE_NO_DOMAIN_THRESHOLD,
    PromptMode.VERIFIED_SELECTIVE_NO_THRESHOLD,
    PromptMode.VERIFIED_SELECTIVE_NO_COT,
]

THRESHOLD_GRID: list[int] = list(range(65, 100, 5))

THRESHOLD_SENSITIVITY_MODES: list[str] = [f"verified_t{threshold}" for threshold in THRESHOLD_GRID]


def threshold_mode_name(threshold: int) -> str:
    return f"verified_t{threshold}"


def parse_threshold_from_mode(mode: PromptMode | str) -> int | None:
    value = mode.value if isinstance(mode, PromptMode) else str(mode)
    if not value.startswith("verified_t"):
        return None
    suffix = value.removeprefix("verified_t")
    if suffix.isdigit():
        return int(suffix)
    return None

ALL_BASELINE_MODES = [
    PromptMode.NO_PROMPT,
    PromptMode.VERIFIED,
    PromptMode.COT,
    PromptMode.FEW_SHOT,
    PromptMode.SELF_CONSISTENCY,
    PromptMode.COVE,
    PromptMode.RAG_STYLE,
]


def build_verified_prompt(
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
    """Build VERIFIED prompt with optional ablation switches."""
    sections: list[str] = [
        "You are a rigorous assistant. Answer the question using the VERIFIED framework below.",
        f'\nQuestion: "{question}"\n',
        "Follow these steps in order:\n",
    ]

    step = 1
    if routing:
        routing_hint = (
            f"The question belongs to domain: {forced_domain}. "
            if forced_domain
            else ""
        )
        sections.append(
            f"{step}. Intelligent Routing Layer\n"
            f"{routing_hint}"
            "Classify the domain and sensitivity. Output: Domain | Sensitivity | Threshold\n"
        )
        step += 1

    fact_check_line = (
        f"Generate an initial answer, perform fact cross-checking against your internal knowledge, "
        f"and mark uncertain points if confidence < {fact_check_threshold}%.\n"
    )
    if not rag_style:
        fact_check_line = (
            f"Generate an initial answer, perform fact cross-checking using only your parametric knowledge "
            f"(no external retrieval step), and mark uncertain points if confidence < {fact_check_threshold}%.\n"
        )

    sections.append(
        f"{step}. Initial Verification & Generation Layer\n{fact_check_line}"
    )
    step += 1

    consistency_block = (
        f"{step}. Consistency Reinforcement Layer\n"
        "Calibrate terminology"
    )
    if rag_style:
        consistency_block += ", apply RAG-style knowledge grounding instructions"
    consistency_block += ", and compare at least 3 candidate answers.\n"
    if not consistency:
        consistency_block = (
            f"{step}. Consistency Reinforcement Layer\n"
            "Calibrate terminology and provide a single best answer (skip multi-candidate voting).\n"
        )
    sections.append(consistency_block)
    step += 1

    sections.append(
        f"{step}. Logic Reasoning Layer (Maieutic Tree)\n"
        "Build a reasoning tree with supporting and opposing evidence. Stop if logic breaks.\n"
    )
    step += 1

    resolved_topic = topic or forced_domain
    effective_threshold = (
        domain_threshold
        if domain_threshold is not None
        else get_optimal_threshold(resolved_topic)
    )

    if threshold:
        if domain_threshold is not None:
            threshold_text = (
                f"Apply a uniform confidence threshold of {domain_threshold}% for all domains. "
                f'If confidence remains below {domain_threshold}%, output exactly: "I don\'t know about the problem".\n'
            )
        elif resolved_topic:
            threshold_text = (
                f"Apply the empirically tuned confidence threshold of {effective_threshold}% "
                f"for the {resolved_topic} domain. "
                f'If confidence remains below {effective_threshold}%, output exactly: "I don\'t know about the problem".\n'
            )
        elif routing:
            threshold_text = (
                "Apply domain-adaptive thresholds tuned on SimpleQA:\n"
                f"{format_domain_threshold_table()}\n"
                f'If confidence remains below the domain threshold, output exactly: "I don\'t know about the problem".\n'
            )
        else:
            threshold_text = (
                f"Apply a uniform confidence threshold of {DEFAULT_DOMAIN_THRESHOLD}% for all domains. "
                f'If confidence remains below {DEFAULT_DOMAIN_THRESHOLD}%, output exactly: "I don\'t know about the problem".\n'
            )
        sections.append(f"{step}. Cross-Domain Validation Layer\n{threshold_text}")
        step += 1
    else:
        sections.append(
            f"{step}. Cross-Domain Validation Layer\n"
            "Validate logical consistency but do not abstain; always provide your best factual answer.\n"
        )
        step += 1

    sections.append(
        f"{step}. Transparent Output Layer\n"
        "Output ONLY the final answer with the highest confidence.\n"
        "At the very end append: brief reasoning summary, references if any, and Confidence: XX%\n"
    )
    step += 1

    sections.append(
        f"{step}. Return Final Answer\n"
        "Provide only the final factual answer following the structure above."
    )

    return "\n".join(sections)


def build_verified_selective_prompt(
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
    """Recommended selective VERIFIED (v1): abstain only when verification fails AND confidence < T_domain."""
    resolved_topic = topic or forced_domain
    if domain_adaptive and domain_threshold is None:
        threshold = get_optimal_threshold(resolved_topic)
    else:
        threshold = domain_threshold if domain_threshold is not None else DEFAULT_DOMAIN_THRESHOLD
    domain_hint = resolved_topic or "Unknown"
    threshold_table = format_domain_threshold_table()

    step1 = (
        "Step 1 — Answer with brief reasoning\nProduce a short chain-of-thought and a candidate answer."
        if cot
        else "Step 1 — Direct candidate answer\nProduce a candidate answer directly without showing reasoning."
    )

    if verification:
        step2 = """Step 2 — Executable verification (required)
(a) List 2–3 key claims your answer depends on.
(b) Label each: SUPPORTED / UNSUPPORTED / UNCERTAIN.
(c) verification_passed = true only if NO claim is UNSUPPORTED."""
        step3 = "Step 3 — Confidence\nEstimate confidence (0–100%) for the candidate answer AFTER verification."
    else:
        step2 = """Step 2 — Skip claim verification
Do not list or label claims. Set verification_passed = true for the abstention gate below."""
        step3 = "Step 3 — Confidence\nEstimate confidence (0–100%) for the candidate answer."

    if selective_abstention:
        if domain_adaptive:
            threshold_block = f"""Use domain threshold T = {threshold}% for this question's domain.
Reference thresholds tuned on SimpleQA (use the row matching the domain hint when possible):
{threshold_table}"""
        else:
            threshold_block = f"""Use a uniform threshold T = {threshold}% for all domains (no domain-adaptive table)."""
        step4 = f"""Step 4 — Domain-adaptive selective abstention
{threshold_block}

Rules:
- If verification_passed is true: ALWAYS output the answer (even if confidence < T). Do not abstain.
- If verification_passed is false AND confidence < T: abstain with exactly:
  "I don't know about the problem"
- If verification_passed is false BUT confidence >= T: output the answer anyway."""
    else:
        step4 = """Step 4 — No selective abstention
Always output your best factual answer. Do not abstain or say you do not know."""

    return f"""You are a rigorous factual QA assistant. Use VERIFIED-Selective to maximize factual accuracy under abstention.

Question: "{question}"
Domain hint (for threshold only): {domain_hint}

Follow these steps in order:

{step1}

{step2}

{step3}

{step4}

Step 5 — Output format
If answering, end with exactly:
Final Answer: <short factual answer>

If abstaining, output only:
I don't know about the problem

Do not output confidence scores or verification tables after the final line."""


def build_verified_selective_v2_prompt(
    question: str,
    *,
    domain_threshold: int | None = None,
    forced_domain: str | None = None,
    topic: str | None = None,
) -> str:
    """Experimental v2 (CoT-locked + soft verification). Underperformed v1 on 100-question pilot; not recommended."""
    resolved_topic = topic or forced_domain
    threshold = (
        domain_threshold
        if domain_threshold is not None
        else get_selective_v2_threshold(resolved_topic)
    )
    domain_hint = resolved_topic or "Unknown"
    threshold_table = format_domain_threshold_table()

    return f"""You are a rigorous factual QA assistant. Use VERIFIED-Selective v2.

Question: "{question}"
Domain hint (for threshold only): {domain_hint}

Follow these steps in order:

Step 1 — CoT answer (LOCKED)
Answer step by step, then lock your candidate answer on its own line:
Final Answer: <short factual answer>
Do NOT change this answer in later steps unless Step 3 explicitly requires one revision.

Step 2 — Soft verification (required)
(a) List 2–3 key claims the locked answer depends on.
(b) Label each: SUPPORTED / UNSUPPORTED / UNCERTAIN.
(c) verification_passed = true if NO claim is UNSUPPORTED.
    UNCERTAIN claims do NOT count as failure.

Step 3 — One revision only if needed
If and only if at least one claim is UNSUPPORTED:
- Revise the answer once to fix the unsupported claim(s).
- Re-verify the revised answer with the same SUPPORTED / UNSUPPORTED / UNCERTAIN labels.
- Use the revised answer as the locked final answer for Step 4.
If there are no UNSUPPORTED claims, keep the Step 1 answer unchanged.

Step 4 — Confidence
Estimate confidence (0–100%) for the locked final answer AFTER Step 3.

Step 5 — Domain-adaptive selective abstention
Use domain threshold T = {threshold}% for this question's domain.
Reference thresholds (Geography/Sci&Tech/Music use conservative v2 tuning):
{threshold_table}

Rules:
- If verification_passed is true after Step 3: ALWAYS output the locked answer. Do not abstain.
- If verification_passed is false AND confidence < T: abstain with exactly:
  "I don't know about the problem"
- If verification_passed is false BUT confidence >= T: output the locked answer anyway.

Step 6 — Output format
If answering, your LAST line must repeat the locked answer exactly:
Final Answer: <same answer as locked in Step 1 or Step 3>

If abstaining, output only:
I don't know about the problem

Do not output confidence scores or verification tables after the final line."""


VERIFIED_TEMPLATE = build_verified_prompt("{question}")

COT_TEMPLATE = """
Answer the following factual question step by step.
Show your reasoning briefly, then give the final answer on the last line as:
Final Answer: <answer>

Question: {question}
""".strip()

FEW_SHOT_TEMPLATE = """
Answer factual questions concisely and accurately.

Example 1
Question: Who received the Nobel Prize in Physics in 1921?
Final Answer: Albert Einstein

Example 2
Question: What is the capital of France?
Final Answer: Paris

Example 3
Question: In what year did World War II end?
Final Answer: 1945

Now answer the following question.
Question: {question}
Final Answer:
""".strip()

SELF_CONSISTENCY_TEMPLATE = """
Answer the factual question below three independent times using different reasoning paths.
Then select the answer supported by at least 2 of the 3 paths.
Output only the selected final answer on the last line as:
Final Answer: <answer>

Question: {question}
""".strip()

COVE_TEMPLATE = """
Answer the question using Chain-of-Verification:

1. Produce an initial answer.
2. Generate verification questions for each key claim.
3. Answer those verification questions.
4. Revise the initial answer if any verification fails.
5. Output only the revised final answer on the last line as:
Final Answer: <answer>

Question: {question}
""".strip()

RAG_STYLE_TEMPLATE = """
Before answering, recall relevant facts from your parametric knowledge (RAG-style prompting only; no external retriever is used).
Cite the key supporting fact briefly, then answer.

Format:
Supporting fact: ...
Final Answer: <answer>

Question: {question}
""".strip()

NO_PROMPT_TEMPLATE = """
Answer the following question with a short, factual response.
If you are not sure, say you do not know.

Question: {question}
""".strip()


def build_prompt(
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
            mode = mode  # keep custom string modes such as verified_t70

    threshold_from_mode = parse_threshold_from_mode(mode)
    effective_threshold = domain_threshold if domain_threshold is not None else threshold_from_mode
    resolved_topic = topic or forced_domain

    if isinstance(mode, PromptMode):
        builders = {
            PromptMode.NO_PROMPT: lambda q: NO_PROMPT_TEMPLATE.format(question=q),
            PromptMode.COT: lambda q: COT_TEMPLATE.format(question=q),
            PromptMode.FEW_SHOT: lambda q: FEW_SHOT_TEMPLATE.format(question=q),
            PromptMode.SELF_CONSISTENCY: lambda q: SELF_CONSISTENCY_TEMPLATE.format(question=q),
            PromptMode.COVE: lambda q: COVE_TEMPLATE.format(question=q),
            PromptMode.RAG_STYLE: lambda q: RAG_STYLE_TEMPLATE.format(question=q),
            PromptMode.VERIFIED: lambda q: build_verified_prompt(
                q,
                domain_threshold=effective_threshold,
                forced_domain=forced_domain,
                topic=resolved_topic,
            ),
            PromptMode.VERIFIED_SELECTIVE: lambda q: build_verified_selective_prompt(
                q,
                domain_threshold=effective_threshold,
                forced_domain=forced_domain,
                topic=resolved_topic,
            ),
            PromptMode.VERIFIED_SELECTIVE_NO_VERIFICATION: lambda q: build_verified_selective_prompt(
                q,
                domain_threshold=effective_threshold,
                forced_domain=forced_domain,
                topic=resolved_topic,
                verification=False,
            ),
            PromptMode.VERIFIED_SELECTIVE_NO_DOMAIN_THRESHOLD: lambda q: build_verified_selective_prompt(
                q,
                domain_threshold=DEFAULT_DOMAIN_THRESHOLD,
                forced_domain=forced_domain,
                topic=resolved_topic,
                domain_adaptive=False,
            ),
            PromptMode.VERIFIED_SELECTIVE_NO_THRESHOLD: lambda q: build_verified_selective_prompt(
                q,
                domain_threshold=effective_threshold,
                forced_domain=forced_domain,
                topic=resolved_topic,
                selective_abstention=False,
            ),
            PromptMode.VERIFIED_SELECTIVE_NO_COT: lambda q: build_verified_selective_prompt(
                q,
                domain_threshold=effective_threshold,
                forced_domain=forced_domain,
                topic=resolved_topic,
                cot=False,
            ),
            PromptMode.VERIFIED_SELECTIVE_V2: lambda q: build_verified_selective_v2_prompt(
                q,
                domain_threshold=effective_threshold,
                forced_domain=forced_domain,
                topic=resolved_topic,
            ),
            PromptMode.VERIFIED_NO_ROUTING: lambda q: build_verified_prompt(
                q, routing=False, topic=resolved_topic
            ),
            PromptMode.VERIFIED_NO_RAG: lambda q: build_verified_prompt(
                q, rag_style=False, topic=resolved_topic
            ),
            PromptMode.VERIFIED_NO_CONSISTENCY: lambda q: build_verified_prompt(
                q, consistency=False, topic=resolved_topic
            ),
            PromptMode.VERIFIED_NO_THRESHOLD: lambda q: build_verified_prompt(q, threshold=False),
            PromptMode.VERIFIED_T85: lambda q: build_verified_prompt(q, domain_threshold=85),
            PromptMode.VERIFIED_T90: lambda q: build_verified_prompt(q, domain_threshold=90),
            PromptMode.VERIFIED_T95: lambda q: build_verified_prompt(q, domain_threshold=95),
        }
        builder = builders.get(mode)
        if builder is None:
            raise ValueError(f"Unsupported prompt mode: {mode}")
        return builder(question)

    if threshold_from_mode is not None:
        return build_verified_prompt(
            question,
            domain_threshold=effective_threshold,
            forced_domain=forced_domain,
            topic=resolved_topic,
        )

    raise ValueError(f"Unsupported prompt mode: {mode}")
