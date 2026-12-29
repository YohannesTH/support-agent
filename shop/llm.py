"""Small provider-neutral LLM interface with a Google Gemini implementation."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    # Optional provider-native message object (e.g. Gemini Content) preserved
    # across turns so features like thought signatures stay intact.
    raw: Any = None


class LLMClient(Protocol):
    """Minimal interface the agent loop depends on."""

    model_name: str

    def generate(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        ...


def load_dotenv(path: str | Path = ".env") -> None:
    """Load simple KEY=VALUE lines from .env without overriding existing env vars."""
    env_path = Path(path)
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def _to_gemini_tool_declarations(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert provider-neutral tool schemas to Gemini function declarations."""
    declarations = []
    for tool in tools:
        params = dict(tool["parameters"])
        # Gemini's Schema object does not accept JSON Schema's additionalProperties.
        params.pop("additionalProperties", None)
        declarations.append(
            {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": params,
            }
        )
    return declarations


_RETRY_DELAY_RE = re.compile(
    r"retry(?:\s+in|Delay['\"]?\s*[:=]\s*['\"]?)\s*(\d+(?:\.\d+)?)\s*s",
    re.IGNORECASE,
)


def _is_retryable_error(exc: Exception) -> bool:
    """Detect transient Gemini errors: HTTP 429 (rate limit) and 503 (overloaded)."""
    status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if status in (429, 503):
        return True
    text = str(exc)
    return (
        "429" in text
        or "RESOURCE_EXHAUSTED" in text
        or "503" in text
        or "UNAVAILABLE" in text
    )


def _retry_delay_from_error(exc: Exception) -> float | None:
    """Extract a server-suggested retry wait in seconds, if present."""
    match = _RETRY_DELAY_RE.search(str(exc))
    return float(match.group(1)) if match else None


class GeminiClient:
    """Google Gemini adapter using the official google-genai SDK."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        temperature: float = 0.0,
        min_interval_seconds: float = 0.0,
        max_retries: int = 5,
        retry_base_seconds: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        client: Any = None,
    ) -> None:
        self.model_name = model_name or os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.temperature = temperature
        self.min_interval_seconds = max(0.0, min_interval_seconds)
        self.max_retries = max(0, max_retries)
        self.retry_base_seconds = max(0.1, retry_base_seconds)
        self._sleep = sleep
        self._clock = clock
        self._last_call_ts: float | None = None

        if client is not None:
            self._client = client
            return

        resolved_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not resolved_key:
            raise ValueError(
                "Missing GEMINI_API_KEY. Copy .env.example to .env and add your Gemini API key."
            )

        from google import genai

        self._client = genai.Client(api_key=resolved_key)

    def _pace_request(self) -> None:
        if self.min_interval_seconds <= 0 or self._last_call_ts is None:
            return
        elapsed = self._clock() - self._last_call_ts
        remaining = self.min_interval_seconds - elapsed
        if remaining > 0:
            self._sleep(remaining)

    def _call_with_retry(self, contents: list[Any], config: Any) -> Any:
        for attempt in range(self.max_retries + 1):
            self._pace_request()
            self._last_call_ts = self._clock()
            try:
                return self._client.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                if not _is_retryable_error(exc) or attempt >= self.max_retries:
                    raise
                suggested = _retry_delay_from_error(exc)
                backoff = self.retry_base_seconds * (2**attempt)
                wait_seconds = max(suggested, backoff) if suggested is not None else backoff
                self._sleep(wait_seconds)
        raise RuntimeError("Unreachable retry loop exit")

    def _to_contents(self, messages: list[dict[str, Any]]) -> list[Any]:
        from google.genai import types

        contents: list[Any] = []
        i = 0
        while i < len(messages):
            msg = messages[i]
            role = msg["role"]

            if role == "user":
                contents.append(
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=msg["content"])],
                    )
                )
                i += 1
            elif role == "assistant":
                if msg.get("raw") is not None:
                    contents.append(msg["raw"])
                else:
                    parts: list[Any] = []
                    if msg.get("text"):
                        parts.append(types.Part.from_text(text=msg["text"]))
                    for tc in msg.get("tool_calls", []):
                        parts.append(
                            types.Part.from_function_call(
                                name=tc["name"],
                                args=tc["arguments"],
                            )
                        )
                    contents.append(types.Content(role="model", parts=parts))
                i += 1
            elif role == "tool":
                # Gemini expects all responses for a turn's parallel tool calls in one user Content.
                tool_parts: list[Any] = []
                while i < len(messages) and messages[i]["role"] == "tool":
                    tmsg = messages[i]
                    tool_parts.append(
                        types.Part.from_function_response(
                            name=tmsg["name"],
                            response={"result": tmsg["content"]},
                        )
                    )
                    i += 1
                contents.append(types.Content(role="user", parts=tool_parts))
            else:
                raise ValueError(f"Unsupported message role: {role!r}")

        return contents

    def generate(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        from google.genai import types

        declarations = _to_gemini_tool_declarations(tools)
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=self.temperature,
            tools=[types.Tool(function_declarations=declarations)] if declarations else None,
            # Disable SDK automatic function calling so our own Python loop enforces safety.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

        response = self._call_with_retry(self._to_contents(messages), config)

        candidates = getattr(response, "candidates", None) or []
        if not candidates or getattr(candidates[0], "content", None) is None:
            return LLMResponse(text="", tool_calls=[], raw=None)

        content = candidates[0].content
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        for idx, part in enumerate(getattr(content, "parts", None) or []):
            # Skip internal reasoning parts if present (e.g. thought=True).
            if getattr(part, "thought", False):
                continue
            fc = getattr(part, "function_call", None)
            if fc is not None:
                args = dict(fc.args) if fc.args is not None else {}
                tc_id = getattr(fc, "id", None) or f"call_{idx}_{fc.name}"
                tool_calls.append(ToolCall(id=tc_id, name=fc.name, arguments=args))
            elif getattr(part, "text", None):
                text_parts.append(part.text)

        return LLMResponse(
            text="".join(text_parts).strip(),
            tool_calls=tool_calls,
            raw=content,
        )
