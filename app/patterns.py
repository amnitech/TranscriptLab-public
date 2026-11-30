"""Load patterns from the filesystem.

A pattern is a directory under patterns/ containing:
  - system.md       : the system prompt (required)
  - pattern.yaml    : metadata (optional; defaults applied if missing)
  - schema.md       : output format reference (optional, appended to system)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Pattern:
    name: str
    system_prompt: str
    provider: str = "claude"
    model: str = "sonnet"
    max_tokens: int = 8192
    description: str = ""
    requires_context: bool = False
    requires_profile: bool = False
    source_dir: Path | None = None

    @classmethod
    def load(cls, path: str | Path) -> "Pattern":
        path = Path(path)
        if not path.is_dir():
            raise FileNotFoundError(f"Pattern directory not found: {path}")

        system_file = path / "system.md"
        if not system_file.is_file():
            raise FileNotFoundError(f"Pattern missing system.md: {path}")

        system_prompt = system_file.read_text(encoding="utf-8").rstrip()

        schema_file = path / "schema.md"
        if schema_file.is_file():
            schema_body = schema_file.read_text(encoding="utf-8").strip()
            if schema_body:
                system_prompt += f"\n\n# OUTPUT SCHEMA (reference)\n\n{schema_body}"

        meta: dict[str, Any] = {}
        meta_file = path / "pattern.yaml"
        if meta_file.is_file():
            meta = yaml.safe_load(meta_file.read_text(encoding="utf-8")) or {}

        return cls(
            name=meta.get("name", path.name),
            system_prompt=system_prompt,
            provider=meta.get("provider", "claude"),
            model=meta.get("model", "sonnet"),
            max_tokens=int(meta.get("max_tokens", 8192)),
            description=meta.get("description", ""),
            requires_context=bool(meta.get("requires_context", False)),
            requires_profile=bool(meta.get("requires_profile", False)),
            source_dir=path,
        )
