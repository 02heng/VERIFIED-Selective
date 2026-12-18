"""OpenAI-compatible sampler for Agnes AI (agnes-2.0-flash)."""

from __future__ import annotations

import os
import re
import threading
import time
from typing import Any, Dict, List

from custom_types import SamplerBase, SamplerResponse
from openai import OpenAI

AGNES_BASE_URL = "https://apihub.agnes-ai.com/v1"
AGNES_DEFAULT_MODEL = "agnes-2.0-flash"
AGNES_MAX_PARALLEL = 100
AGNES_MAX_RPM = 1000
AGNES_MAX_CALLS_5H = 7500


class _TokenBucketLimiter:
    """Token bucket: sustained RPM with controlled burst."""

    def __init__(self, rpm: int, burst: int | None = None) -> None:
        self.rate = rpm / 60.0
        self.capacity = float(burst if burst is not None else max(rpm // 20, 20))
        self.tokens = self.capacity
        self.last = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = now - self.last
                self.last = now
                self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    return
                wait = (1.0 - self.tokens) / self.rate
            time.sleep(max(wait, 0.02))


_rpm_limiter = _TokenBucketLimiter(AGNES_MAX_RPM, burst=50)


def _strip_thinking_blocks(text: str) -> str:
    cleaned = text
    for tag in ("think", "thinking", "redacted_reasoning"):
        cleaned = re.sub(rf"<{tag}>.*?</{tag}>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"【思考】.*?【/思考】", "", cleaned, flags=re.DOTALL)
    return cleaned.strip()


class AgnesSampler(SamplerBase):
    def __init__(
        self,
        api_key: str | None = None,
        model: str = AGNES_DEFAULT_MODEL,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 2048,
        max_retries: int = 8,
        retry_delay: float = 2.0,
        base_url: str = AGNES_BASE_URL,
        rpm_limit: int | None = AGNES_MAX_RPM,
        enable_thinking: bool = False,
    ):
        resolved_key = api_key or os.getenv("AGNES_API_KEY")
        if not resolved_key:
            raise ValueError("Agnes API key is required via api_key or AGNES_API_KEY.")

        self.client = OpenAI(api_key=resolved_key, base_url=base_url)
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.base_url = base_url
        self.rpm_limit = rpm_limit
        self.enable_thinking = enable_thinking

    def _pack_message(self, content: str, role: str) -> Dict[str, str]:
        return {"role": role, "content": content}

    def _throttle(self) -> None:
        if self.rpm_limit:
            _rpm_limiter.acquire()

    def _request_kwargs(self, messages: List[Dict[str, str]]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }
        if self.enable_thinking:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": True}}
        return kwargs

    def __call__(self, messages: List[Dict[str, str]]) -> SamplerResponse:
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                self._throttle()
                response = self.client.chat.completions.create(**self._request_kwargs(messages))
                choice = response.choices[0]
                usage = response.usage.model_dump() if response.usage else {}
                content = choice.message.content or ""
                if self.enable_thinking:
                    content = _strip_thinking_blocks(content)
                return SamplerResponse(
                    response_text=content,
                    actual_queried_message_list=messages,
                    response_metadata={
                        "model": self.model,
                        "usage": usage,
                        "finish_reason": choice.finish_reason,
                        "temperature": self.temperature,
                        "top_p": self.top_p,
                        "max_tokens": self.max_tokens,
                        "provider": "agnes",
                        "enable_thinking": self.enable_thinking,
                    },
                )
            except Exception as exc:
                last_error = exc
                err_text = str(exc)
                is_rate_limit = "429" in err_text or "rate limit" in err_text.lower()
                print(f"Agnes API error (attempt {attempt}/{self.max_retries}): {exc}")
                if attempt < self.max_retries:
                    delay = (20.0 * attempt) if is_rate_limit else (self.retry_delay * attempt)
                    time.sleep(delay)

        return SamplerResponse(
            response_text="I don't know.",
            actual_queried_message_list=messages,
            response_metadata={"error": str(last_error) if last_error else "unknown error", "provider": "agnes"},
        )
