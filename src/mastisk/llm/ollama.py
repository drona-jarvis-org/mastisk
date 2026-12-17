"""Ollama client (``/api/chat``) with native tool calling and JSON-schema constrained output."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from typing import Any

import httpx

from mastisk.config import LLMConfig
from mastisk.llm.base import (
    LLMError,
    LLMResponse,
    ToolCall,
    ToolsUnsupportedError,
    extract_thinking,
    normalize_arguments,
    strip_thinking,
)
from mastisk.log import get_logger

log = get_logger("llm.ollama")


class OllamaClient:
    def __init__(self, cfg: LLMConfig, transport: httpx.BaseTransport | None = None):
        self.cfg = cfg
        self.model = cfg.model
        self._think_supported: bool | None = None if cfg.think is not None else False
        self._http = httpx.Client(
            base_url=cfg.base_url.rstrip("/"),
            timeout=httpx.Timeout(cfg.timeout_s, connect=5.0),
            transport=transport,
        )

    # ------------------------------------------------------------------ wire format
    @staticmethod
    def _to_wire(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            w: dict[str, Any] = {"role": m["role"], "content": m.get("content") or ""}
            if m.get("tool_calls"):
                w["tool_calls"] = [
                    {"function": {"name": tc.name, "arguments": tc.arguments}} for tc in m["tool_calls"]
                ]
            if m["role"] == "tool" and m.get("name"):
                w["tool_name"] = m["name"]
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
        options: dict[str, Any] = {
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "num_ctx": self.cfg.num_ctx,
        }
        if self.cfg.device == "cpu":
            options["num_gpu"] = 0  # keep every layer on the CPU
        if self.cfg.num_thread:
            options["num_thread"] = self.cfg.num_thread
        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": self._to_wire(messages),
            "stream": False,
            "keep_alive": keep_alive or self.cfg.keep_alive,
            "options": options,
        }
        if tools:
            payload["tools"] = tools
        if json_schema is not None:
            payload["format"] = json_schema
        if self.cfg.think is not None and self._think_supported is not False:
            payload["think"] = self.cfg.think

        data = self._post_chat(payload)
        msg = data.get("message") or {}
        calls = [
            ToolCall(name=c["function"]["name"], arguments=normalize_arguments(c["function"].get("arguments")))
            for c in (msg.get("tool_calls") or [])
            if c.get("function", {}).get("name")
        ]
        # Ollama returns reasoning in its own `thinking` field when `think` is on; older builds and
        # some models inline it in the content as <think>…</think>. Both are read.
        raw_content = msg.get("content", "")
        return LLMResponse(content=strip_thinking(raw_content), tool_calls=calls, raw=data,
                           thinking=str(msg.get("thinking") or extract_thinking(raw_content)).strip())

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        for _attempt in range(3):
            try:
                r = self._http.post("/api/chat", json=payload)
            except httpx.ConnectError as e:
                raise LLMError(
                    f"Cannot reach Ollama at {self.cfg.base_url}. Start it with `ollama serve` "
                    "or `brew services start ollama`."
                ) from e
            except httpx.TimeoutException as e:
                raise LLMError(f"Ollama timed out after {self.cfg.timeout_s}s") from e
            if r.status_code == 200:
                return r.json()
            err = _error_text(r)
            low = err.lower()
            if "does not support tools" in low:
                raise ToolsUnsupportedError(err)
            if "think" in low and "not support" in low and "think" in payload:
                log.info("model does not support the think flag; retrying without it")
                self._think_supported = False
                payload.pop("think", None)
                continue
            if r.status_code == 404 and "not found" in low:
                raise LLMError(f"Model '{payload['model']}' is not pulled. Run `ollama pull {payload['model']}`.")
            raise LLMError(f"Ollama error {r.status_code}: {err}")
        raise LLMError("Ollama request failed after retries")

    # ------------------------------------------------------------------ admin
    def list_models(self) -> list[str]:
        r = self._http.get("/api/tags")
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]

    def has_model(self, name: str) -> bool:
        try:
            models = self.list_models()
        except Exception:  # noqa: BLE001
            return False
        return name in models or (":" not in name and f"{name}:latest" in models)

    def health(self) -> tuple[bool, str]:
        try:
            self.list_models()
        except Exception as e:  # noqa: BLE001
            return False, f"Ollama not reachable at {self.cfg.base_url} ({e.__class__.__name__})"
        if not self.has_model(self.model):
            return False, f"Ollama is running but model '{self.model}' is not pulled"
        return True, f"Ollama OK, model '{self.model}' available ({self.cfg.device})"

    def pull(self, model: str | None = None, progress: Callable[[str, int, int], None] | None = None) -> None:
        name = model or self.model
        with self._http.stream("POST", "/api/pull", json={"model": name, "stream": True}, timeout=None) as r:
            if r.status_code != 200:
                raise LLMError(f"pull failed: {r.read().decode(errors='replace')}")
            for event in _iter_json_lines(r.iter_lines()):
                if "error" in event:
                    raise LLMError(event["error"])
                if progress:
                    progress(event.get("status", ""), int(event.get("completed") or 0), int(event.get("total") or 0))

    def close(self) -> None:
        self._http.close()


def _iter_json_lines(lines: Iterator[str]) -> Iterator[dict[str, Any]]:
    for line in lines:
        line = line.strip()
        if line:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _error_text(r: httpx.Response) -> str:
    try:
        return str(r.json().get("error", r.text))
    except Exception:  # noqa: BLE001
        return r.text
