"""Load project configuration from config.yaml with sensible defaults."""
from __future__ import annotations

import copy
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

PROJECT_DIR = Path(__file__).resolve().parent.parent

# Load .env once at import time so OPENROUTER_API_KEY, HF_TOKEN, etc. are
# available to subprocesses and runners.
load_dotenv(PROJECT_DIR / ".env")

DEFAULTS = {
    "whisper": {
        "model": "large-v3",
        "device": "cuda",
        "compute_type": "float16",
        "language": "fr",
        "beam_size": 5,
        "vad_filter": True,
        "diarization": {
            "enabled": True,
            "min_speakers": None,
            "max_speakers": None,
            "model": "pyannote/speaker-diarization-3.1",
        },
    },
    "ai": {
        "default_provider": "openrouter",
        "openrouter": {
            "base_url": "https://openrouter.ai/api/v1",
            "default_model": "anthropic/claude-sonnet-4.6",
            "max_concurrent": 1,
        },
        "ollama": {
            "url": "http://localhost:11434",
            "default_model": "magistral",
        },
    },
    "patterns": {
        "default": "summarize_meeting",
        "auto_analyze": False,
    },
    "profiles": {
        "default": "default",
    },
    "server": {
        "host": "0.0.0.0",
        "port": 8501,
    },
}


# Environment variables that override config.yaml (and DEFAULTS) when set to a
# non-empty value. Maps env var name -> path of keys in the config dict.
ENV_OVERRIDES: dict[str, tuple[str, ...]] = {
    # Lets Docker point at an Ollama on the host (host.docker.internal) or in a
    # sibling container without editing config.yaml.
    "OLLAMA_URL": ("ai", "ollama", "url"),
}


def _apply_env_overrides(data: dict) -> dict:
    """Return a copy of data with ENV_OVERRIDES applied (env wins over yaml)."""
    result = copy.deepcopy(data)
    for env_name, path in ENV_OVERRIDES.items():
        value = os.environ.get(env_name, "").strip()
        if not value:
            continue
        node = result
        for key in path[:-1]:
            if not isinstance(node.get(key), dict):
                node[key] = {}
            node = node[key]
        node[path[-1]] = value
    return result


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base, returning a new dict."""
    merged = dict(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


@dataclass
class Config:
    whisper: dict = field(default_factory=dict)
    ai: dict = field(default_factory=dict)
    patterns: dict = field(default_factory=dict)
    profiles: dict = field(default_factory=dict)
    server: dict = field(default_factory=dict)
    project_dir: Path = PROJECT_DIR

    @classmethod
    def from_dict(cls, data: dict) -> Config:
        merged = _deep_merge(DEFAULTS, data)
        return cls(
            whisper=merged["whisper"],
            ai=merged["ai"],
            patterns=merged["patterns"],
            profiles=merged["profiles"],
            server=merged["server"],
        )


_config: Config | None = None


def get_config() -> Config:
    """Return the singleton Config, loading from config.yaml on first call."""
    global _config
    if _config is not None:
        return _config

    config_path = PROJECT_DIR / "config.yaml"
    data: dict = {}
    if config_path.is_file():
        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}

    _config = Config.from_dict(_apply_env_overrides(data))

    # Warn if diarization is enabled but HF_TOKEN is missing
    diar_cfg = _config.whisper.get("diarization", {})
    if diar_cfg.get("enabled") and not os.environ.get("HF_TOKEN"):
        logger.warning(
            "Diarization enabled but HF_TOKEN not found in environment. "
            "Diarization will be skipped at runtime."
        )

    return _config
