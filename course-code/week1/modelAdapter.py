# coding:utf-8
"""
@Author   : YanHaiMing
@file name: modelAdapter.py
@ date    : 2026-12-04  22:48
@brief    :
模型适配问题，让Loop依赖的是能力，而不是依赖供应商
模型适配的抽象类
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

ResultKind = Literal["text", "structured", "tool_calls", "refusal"]

@dataclass(frozen=True)
class ModelCapabilities:
    """
    模型具备的能力
    """
    chat_completions: bool
    responses: bool
    structured_output: Literal["native_schema", "json_mode", "prompt_only"]
    tool_calling: bool
    supports_temperature: bool
    supports_top_p: bool


@dataclass(frozen=True)
class ModelRequest:
    """
    模型请求参数
    """
    system: str
    user: str
    max_output_tokens: int = 1024
    temperature: float | None = None
    top_p: float | None = None
    output_schema: dict[str, Any] | None = None


@dataclass
class ModelResult:
    kind: ResultKind
    text: str | None = None
    data: dict[str, Any] | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    request_id: str | None = None


class ModelAdapter(ABC):
    name: str
    capabilities: ModelCapabilities

    @abstractmethod
    def generate(self, request: ModelRequest) -> ModelResult:
        raise NotImplementedError
