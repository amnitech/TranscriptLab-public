"""Async streaming HTTP client for OpenRouter chat completions.

OpenAI-compatible SSE: yields incremental text deltas from a one-shot
completion. Symmetric to ollama_runner.py.
"""
from __future__ import annotations

import json
import os
from typing import AsyncIterator

import httpx

DEFAULT_OPENROUTER_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "anthropic/claude-sonnet-4.6"


async def stream_openrouter(
    user_prompt: str,
    system_prompt: str,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_OPENROUTER_URL,
    api_key: str | None = None,
    timeout: float = 300.0,
    max_tokens: int | None = None,
) -> AsyncIterator[str]:
    """Yield incremental text deltas from an OpenRouter chat completion.

    Raises RuntimeError on missing key, connection errors, or API errors.
    """
    key = api_key or os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError(
            "OPENROUTER_API_KEY introuvable. Définis-la dans .env ou "
            "exporte-la avant de lancer le serveur."
        )

    url = f"{base_url.rstrip('/')}/chat/completions"
    payload: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": True,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens

    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/transcriptlab",
        "X-Title": "TranscriptLab",
    }

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout)) as client:
            async with client.stream("POST", url, json=payload, headers=headers) as response:
                if response.status_code != 200:
                    body = await response.aread()
                    raise RuntimeError(
                        f"OpenRouter API error {response.status_code}: "
                        f"{body.decode('utf-8', errors='replace')[:500]}"
                    )
                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[len("data:"):].strip()
                    if data == "[DONE]":
                        break
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    chunk = delta.get("content")
                    if chunk:
                        yield chunk
    except httpx.ConnectError as exc:
        raise RuntimeError(
            f"Impossible de se connecter à OpenRouter ({base_url})."
        ) from exc
