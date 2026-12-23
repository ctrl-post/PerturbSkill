"""Bounded OpenAI-compatible HTTPS client with secret-free request/response tracing."""
from __future__ import annotations

import asyncio
import json
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .budget import BudgetError, SpendGuard
from .common import append_event


class APIError(RuntimeError):
    """A bounded API transport, provider, or response failure."""


@dataclass(frozen=True)
class Settings:
    """Reproducible request settings; credentials stay strictly in env vars."""

    model: str
    base_url: str = "https://open.bigmodel.cn/api/paas/v4"
    key_env: str = "ZHIPU_API_KEY"
    temperature: float = 0.0
    max_tokens: int = 4096
    reasoning_effort: str = "low"
    max_calls: int = 12
    task_timeout: float = 300.0
    request_timeout: float = 90.0
    network_retries: int = 4
    max_tool_calls: int = 16

    def public(self) -> dict[str, Any]:
        return asdict(self)


def parse_object(content: Any) -> dict[str, Any]:
    """Parse one JSON object uniformly across all variants (supports fences and surrounding prose)."""
    if not isinstance(content, str):
        raise ValueError("model content is not a string")
    text = content.strip()
    if text.startswith("```json"):
        text = text[7:].strip()
        if text.endswith("```"):
            text = text[:-3].strip()
    elif text.startswith("```"):
        text = text[3:].strip()
        if text.endswith("```"):
            text = text[:-3].strip()
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    last_obj: dict[str, Any] | None = None
    idx = 0
    while idx < len(text):
        brace = text.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, brace)
            if isinstance(obj, dict):
                last_obj = obj
            idx = end
        except json.JSONDecodeError:
            idx = brace + 1
    if last_obj is not None:
        return last_obj
    raise ValueError("model must return a valid JSON object")


class Client:
    """Count every actual HTTP attempt against the same per-task call/time budget."""

    def __init__(
        self,
        settings: Settings,
        trace: Path,
        spend_guard: SpendGuard | None = None,
    ) -> None:
        parsed = urllib.parse.urlsplit(settings.base_url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username:
            raise ValueError("API URL must be HTTPS without embedded credentials")
        if parsed.query or parsed.fragment:
            raise ValueError("API URL cannot contain a query or fragment")
        if not os.getenv(settings.key_env):
            raise ValueError(f"required environment variable absent: {settings.key_env}")
        self.settings = settings
        self.trace = trace
        self.started = time.monotonic()
        self.calls = 0
        self.usages: list[dict[str, Any] | None] = []
        self.returned_models: set[str] = set()
        self.spend_guard = spend_guard

    def remaining(self) -> float:
        return self.settings.task_timeout - (time.monotonic() - self.started)

    def redact(self, value: Any) -> Any:
        serialized = json.dumps(value, ensure_ascii=False)
        for name in (self.settings.key_env, "ZHIPU_API_KEY", "OPENAI_API_KEY"):
            key = os.getenv(name)
            if key:
                serialized = serialized.replace(key, "[REDACTED]")
        return json.loads(serialized)

    def _post(self, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        request = urllib.request.Request(
            self.settings.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {os.environ[self.settings.key_env]}",
            },
            method="POST",
        )

        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
                return None

        opener = urllib.request.build_opener(NoRedirect())
        with opener.open(request, timeout=timeout) as response:
            raw = response.read(8_000_001)
        if len(raw) > 8_000_000:
            raise APIError("provider response exceeds byte limit")
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise APIError("provider response is not an object")
        return value

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        role: str,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.settings.model,
            "messages": messages,
            "temperature": self.settings.temperature,
            "stream": False,
            "max_tokens": self.settings.max_tokens,
            "reasoning_effort": self.settings.reasoning_effort,
            "thinking": {"type": "enabled"},
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        for attempt in range(self.settings.network_retries + 1):
            if self.calls >= self.settings.max_calls or self.remaining() <= 0:
                raise BudgetError("task call/deadline budget exhausted")
            reservation = self.spend_guard.reserve(payload, self.trace) if self.spend_guard else 0.0
            started = time.monotonic()
            timeout = min(self.settings.request_timeout, max(1.0, self.remaining()))
            append_event(
                self.trace,
                {
                    "event": "llm_request",
                    "role": role,
                    "call": self.calls + 1,
                    "attempt": attempt,
                    "payload": self.redact(payload),
                },
            )
            try:
                response = await asyncio.wait_for(
                    asyncio.to_thread(self._post, payload, timeout),
                    timeout=timeout + 2.0,
                )
            except (
                urllib.error.URLError,
                TimeoutError,
                socket.timeout,
                json.JSONDecodeError,
                APIError,
            ) as exc:
                is_429 = isinstance(exc, urllib.error.HTTPError) and exc.code == 429
                retryable = not isinstance(exc, urllib.error.HTTPError) or (
                    exc.code == 429 or 500 <= exc.code <= 599
                )
                detail: dict[str, Any] = {"type": type(exc).__name__}
                if isinstance(exc, urllib.error.HTTPError):
                    detail["http_status"] = exc.code
                    detail["body"] = exc.read(4096).decode("utf-8", errors="replace")
                elif isinstance(exc, urllib.error.URLError):
                    detail["reason"] = str(exc.reason)
                else:
                    detail["message"] = str(exc)
                if self.spend_guard is not None:
                    self.spend_guard.release(reservation, self.trace, reason=detail.get("type", "error"))
                append_event(
                    self.trace,
                    {
                        "event": "llm_error",
                        "role": role,
                        "call": self.calls + 1,
                        "attempt": attempt,
                        "elapsed": time.monotonic() - started,
                        "detail": self.redact(detail),
                    },
                )
                if not retryable or attempt >= self.settings.network_retries:
                    self.calls += 1
                    self.usages.append(None)
                    raise APIError(json.dumps(self.redact(detail))) from None
                backoff = (4.0 * (2 ** attempt)) if is_429 else (2.0 * (attempt + 1))
                await asyncio.sleep(min(backoff, max(0.0, self.remaining() - 1.0)))
                continue

            self.calls += 1
            append_event(
                self.trace,
                {
                    "event": "llm_response",
                    "role": role,
                    "call": self.calls,
                    "elapsed": time.monotonic() - started,
                    "response": self.redact(response),
                },
            )
            usage = response.get("usage")
            self.usages.append(usage if isinstance(usage, dict) else None)
            if self.spend_guard is not None:
                self.spend_guard.settle(reservation, usage, self.trace)
            if isinstance(response.get("model"), str):
                self.returned_models.add(response["model"])
            choices = response.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0].get("message"), dict):
                raise APIError("provider response missing choices[0].message")
            return choices[0]["message"]
        raise APIError("unreachable retry state")

    def usage(self) -> dict[str, Any]:
        complete = all(
            isinstance(u, dict)
            and all(isinstance(u.get(k), int) for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
            for u in self.usages
        )
        return {
            "usage_complete": complete,
            "prompt_tokens": sum(u["prompt_tokens"] for u in self.usages if isinstance(u, dict) and isinstance(u.get("prompt_tokens"), int)),
            "completion_tokens": sum(u["completion_tokens"] for u in self.usages if isinstance(u, dict) and isinstance(u.get("completion_tokens"), int)),
            "total_tokens": sum(u["total_tokens"] for u in self.usages if isinstance(u, dict) and isinstance(u.get("total_tokens"), int)),
        }
