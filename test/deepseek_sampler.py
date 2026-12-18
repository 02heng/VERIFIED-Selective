import os
import time
from typing import Dict, List

from custom_types import SamplerBase, SamplerResponse
from openai import OpenAI


class DeepSeekSampler(SamplerBase):
    def __init__(
        self,
        api_key: str | None = None,
        model: str = "deepseek-chat",
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 2048,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        base_url: str = "https://api.deepseek.com/v1",
    ):
        resolved_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        if not resolved_key:
            raise ValueError("DeepSeek API key is required via api_key or DEEPSEEK_API_KEY.")

        self.client = OpenAI(api_key=resolved_key, base_url=base_url)
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.base_url = base_url

    def _pack_message(self, content: str, role: str) -> Dict[str, str]:
        return {"role": role, "content": content}

    def __call__(self, messages: List[Dict[str, str]]) -> SamplerResponse:
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    max_tokens=self.max_tokens,
                )
                choice = response.choices[0]
                usage = response.usage.model_dump() if response.usage else {}
                return SamplerResponse(
                    response_text=choice.message.content or "",
                    actual_queried_message_list=messages,
                    response_metadata={
                        "model": self.model,
                        "usage": usage,
                        "finish_reason": choice.finish_reason,
                        "temperature": self.temperature,
                        "top_p": self.top_p,
                        "max_tokens": self.max_tokens,
                    },
                )
            except Exception as exc:
                last_error = exc
                print(f"DeepSeek API error (attempt {attempt}/{self.max_retries}): {exc}")
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay * attempt)

        return SamplerResponse(
            response_text="I don't know.",
            actual_queried_message_list=messages,
            response_metadata={"error": str(last_error) if last_error else "unknown error"},
        )
