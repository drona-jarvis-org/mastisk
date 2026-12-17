"""Client for any OpenAI-compatible chat server (LM Studio, llama.cpp ``llama-server``, ``mlx_lm.server``, vLLM)."""

from __future__ import annotations

import json
from typing import Any

import httpx

from mastisk.config import LLMConfig
from mastisk.llm.base import (
    LLMError,
    LLMResponse,
    ToolCall,
    ToolsUnsupportedError,
    normalize_arguments,
    strip_thinking,
)


class OpenAICompatClient:
    def __init__(self, cfg: LLMConfig, transport: httpx.BaseTransport | None = None):
        self.cfg = cfg
        self.model = cfg.model
        base = cfg.base_url.rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"
        headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}
        self._http = httpx.Client(
            base_url=base, headers=headers, timeout=httpx.Timeout(cfg.timeout_s, connect=5.0), transport=transport
        )

    @staticmethod
    def _to_wire(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            w: dict[str, Any] = {"role": m["role"], "content": m.get("content") or ""}
            if m.get("tool_calls"):
                w["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                    }
                    for tc in m["tool_calls"]
                ]
            if m["role"] == "tool":
                w["tool_call_id"] = m.get("tool_call_id", "")
            out.append(w)
        return out

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
        model: str | None = None,
        temperature: float | None = None,
        keep_alive: str | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": self._to_wire(messages),
            "temperature": self.cfg.temperature if temperature is None else temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": json_schema},
            }
        try:
            r = self._http.post("/chat/completions", json=payload)
        except httpx.ConnectError as e:
            raise LLMError(f"Cannot reach model server at {self.cfg.base_url}") from e
        except httpx.TimeoutException as e:
            raise LLMError("model server timed out") from e
        if r.status_code != 200:
            text = r.text
            if tools and ("tool" in text.lower() and ("support" in text.lower() or "unknown" in text.lower())):
                raise ToolsUnsupportedError(text)
            if json_schema is not None and "response_format" in text:
                # Older servers: retry with plain JSON mode.
                payload["response_format"] = {"type": "json_object"}
                r = self._http.post("/chat/completions", json=payload)
            if r.status_code != 200:
                raise LLMError(f"model server error {r.status_code}: {r.text[:500]}")
        data = r.json()
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        calls = [
            ToolCall(
                id=c.get("id") or ToolCall("x", {}).id,
                name=c["function"]["name"],
                arguments=normalize_arguments(c["function"].get("arguments")),
            )
            for c in (msg.get("tool_calls") or [])
            if c.get("function", {}).get("name")
        ]
        return LLMResponse(content=strip_thinking(msg.get("content") or ""), tool_calls=calls, raw=data)

    def has_model(self, name: str) -> bool:
        try:
            r = self._http.get("/models")
            r.raise_for_status()
            return name in [m.get("id") for m in r.json().get("data", [])]
        except Exception:  # noqa: BLE001
            return False

    def health(self) -> tuple[bool, str]:
        try:
            r = self._http.get("/models")
            r.raise_for_status()
            ids = [m.get("id") for m in r.json().get("data", [])]
        except Exception as e:  # noqa: BLE001
            return False, f"model server not reachable at {self.cfg.base_url} ({e.__class__.__name__})"
        if ids and self.model not in ids:
            return False, f"server is up but does not list model '{self.model}' (has: {', '.join(map(str, ids[:5]))})"
        return True, f"OpenAI-compatible server OK ({self.model})"

    def close(self) -> None:
        self._http.close()
