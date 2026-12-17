from __future__ import annotations

from mastisk.config import LLMConfig
from mastisk.llm.base import LLM, LLMError, LLMResponse, ToolCall, ToolsUnsupportedError, extract_json


def make_llm(cfg: LLMConfig) -> LLM:
    if cfg.provider == "ollama":
        from mastisk.llm.ollama import OllamaClient

        return OllamaClient(cfg)
    from mastisk.llm.openai_compat import OpenAICompatClient

    return OpenAICompatClient(cfg)


__all__ = ["LLM", "LLMError", "LLMResponse", "ToolCall", "ToolsUnsupportedError", "extract_json", "make_llm"]
