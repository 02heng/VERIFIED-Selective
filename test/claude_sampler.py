from typing import List, Dict
from custom_types import SamplerBase, SamplerResponse
from openai import OpenAI

class ClaudeSampler(SamplerBase):
    def __init__(self, api_key: str):
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1"
        )
        
    def _pack_message(self, content: str, role: str) -> Dict[str, str]:
        return {"role": role, "content": content}
        
    def __call__(self, messages: List[Dict[str, str]]) -> SamplerResponse:
        try:
            # # 添加OpenRouter所需的HTTP头
            # self.client.headers.update({
            #     "HTTP-Referer": "https://your-site.com",  # 替换为您的网站
            #     "X-Title": "SimpleQA Test"  # 您的应用名称
            # })
            
            response = self.client.chat.completions.create(
                model="anthropic/claude-3.7-sonnet",
                messages=messages,
                temperature=0.7,
            )
            
            return SamplerResponse(
                response_text=response.choices[0].message.content,
                actual_queried_message_list=messages,
                response_metadata={
                    "model": "claude-3.7-sonnet",
                    "usage": response.usage.dict() if response.usage else {},
                    "finish_reason": response.choices[0].finish_reason if response.choices else None
                }
            )
        except Exception as e:
            print(f"API调用错误: {e}")
            return SamplerResponse(
                response_text="I don't know.",
                actual_queried_message_list=messages,
                response_metadata={"error": str(e)}
            )