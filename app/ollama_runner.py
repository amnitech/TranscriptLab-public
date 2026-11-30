"""Async streaming HTTP client for Ollama API.

Symmetric to openrouter_runner.py — yields incremental text chunks from a
one-shot Ollama generation via NDJSON streaming.
"""
from __future__ import annotations

import json
from typing import AsyncIterator

import httpx

DEFAULT_OLLAMA_URL = "http://localhost:11434"


async def stream_ollama(
    user_prompt: str,
    system_prompt: str,
    model: str = "magistral",
    base_url: str = DEFAULT_OLLAMA_URL,
    timeout: float = 300.0,
) -> AsyncIterator[str]:
    """Yield incremental text deltas from an Ollama /api/generate call.

    Raises RuntimeError on connection or API errors.
    """
    url = f"{base_url.rstrip('/')}/api/generate"
    payload = {
        "model": model,
        "system": system_prompt,
        "prompt": user_prompt,
        "stream": True,
    }

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout)) as client:
            async with client.stream("POST", url, json=payload) as response:
                if response.status_code != 200:
                    body = await response.aread()
                    raise RuntimeError(
                        f"Ollama API error {response.status_code}: "
                        f"{body.decode('utf-8', errors='replace')[:500]}"
                    )
                async for raw_line in response.aiter_lines():
                    if not raw_line.strip():
                        continue
                    try:
                        event = json.loads(raw_line)
                    except json.JSONDecodeError:
                        continue
                    chunk = event.get("response", "")
                    if chunk:
                        yield chunk
                    if event.get("done", False):
                        break
    except httpx.ConnectError as exc:
        raise RuntimeError(
            f"Impossible de se connecter à Ollama ({base_url}). "
            f"Vérifie que le serveur est lancé : ollama serve"
        ) from exc
