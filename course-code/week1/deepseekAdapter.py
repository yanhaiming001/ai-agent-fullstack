# coding:utf-8
"""
@Author   : YanHaiMing
@file name: deepseekAdapter.py
@ date    : 2026-12-05  7:25
@brief    : 
"""
import json
import os
from typing import Any

from openai import OpenAI
from modelAdapter import ModelAdapter, ModelCapabilities, ModelResult, ModelRequest
from dotenv import load_dotenv

load_dotenv()


class DeepSeekChatAdapter(ModelAdapter):
    name = "deepseek-v4-flash-chat"
    capabilities = ModelCapabilities(
        chat_completions=True,
        responses=False,
        structured_output="json_mode",
        tool_calling=True,
        supports_temperature=True,  # 仅 non-thinking 生效
        supports_top_p=True,  # 仅 non-thinking 生效
    )

    def __init__(self, api_key: str) -> None:

        self.client = OpenAI(
            api_key=os.environ["DEEPSEEK_API_KEY"],
            base_url="https://ark.cn-beijing.volces.com/api/plan/v3",
            timeout=30.0,
            max_retries=0,
        )

    def generate(self, request: ModelRequest) -> ModelResult:
        """

        :param request:
        :return:
        """
        # 校验参数阶段
        system = request.system
        kwargs: dict[str, Any] = {}

        if request.output_schema:
            system += (
                    "\n必须输出 json，并符合此 JSON Schema：\n"
                    + json.dumps(request.output_schema, ensure_ascii=False)
            )
            kwargs["response_format"] = {"type": "json_object"}

        if request.temperature is not None:
            kwargs["temperature"] = request.temperature
        if request.top_p is not None:
            kwargs["top_p"] = request.top_p

        # 实际请求第三方模型
        raw = self.client.chat.completions.create(
            model="deepseek-v4-flash",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": request.user},
            ],
            max_tokens=request.max_output_tokens,
            extra_body={"thinking": {"type": "disabled"}},
            **kwargs,
        )

        # 第三方模型返回后 响应格式化
        choice = raw.choices[0]
        text = choice.message.content or ""
        usage = raw.usage

        data = json.loads(text) if request.output_schema else None

        return ModelResult(
            kind="structured" if data is not None else "text",
            text=text,
            data=data,
            finish_reason=choice.finish_reason,
            input_tokens=getattr(usage, "prompt_tokens", 0) if usage else 0,
            output_tokens=getattr(usage, "completion_tokens", 0) if usage else 0,
            request_id=raw.id,
        )
