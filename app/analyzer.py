"""Analysis orchestrator: pattern -> provider routing with fallback.

Routes analysis to OpenRouter or Ollama based on pattern.provider,
yields structured SSE-compatible events.
"""
from __future__ import annotations

from pathlib import Path
from typing import AsyncIterator

from app.config import Config
from app.ollama_runner import stream_ollama
from app.openrouter_runner import stream_openrouter
from app.patterns import Pattern
from app.profiles import Profile


def find_pattern(name: str, config: Config) -> Path:
    """Locate a pattern directory by name under patterns/."""
    patterns_dir = config.project_dir / "patterns"
    path = patterns_dir / name
    if path.is_dir() and (path / "system.md").is_file():
        return path
    raise FileNotFoundError(f"Pattern '{name}' introuvable dans {patterns_dir}")


def find_profile(name: str, config: Config) -> Path:
    """Locate a profile YAML by name under profiles/."""
    profiles_dir = config.project_dir / "profiles"
    # Try exact filename first, then with .yaml extension
    for candidate in [profiles_dir / name, profiles_dir / f"{name}.yaml"]:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Profile '{name}' introuvable dans {profiles_dir}")


def build_user_prompt(
    profile: Profile | None,
    transcript: str,
    angle_override: str | None,
    speakers: dict[str, str] | None = None,
) -> str:
    """Build the user prompt, mirroring scripts/poc_analyze.py:build_user_prompt."""
    parts: list[str] = []

    if profile is not None:
        context_block = profile.render_context_block(angle_override=angle_override)
        parts.append(context_block)
        parts.append("---\n")

    if speakers:
        lines = ["# LOCUTEURS\n"]
        for label, name in sorted(speakers.items()):
            display = name if name else label
            lines.append(f"- {label} → {display}")
        parts.append("\n".join(lines))
        parts.append("\n\n---\n")

    parts.append(f"# TRANSCRIPT À ANALYSER\n\n{transcript.strip()}\n")
    return "\n".join(parts)


async def run_analysis(
    pattern_name: str,
    profile_name: str,
    transcript: str,
    angle_override: str | None,
    config: Config,
    speakers: dict[str, str] | None = None,
) -> AsyncIterator[dict]:
    """Run analysis and yield structured events.

    Events: {"type": "chunk", "text": "..."}, {"type": "warning", "message": "..."},
            {"type": "done"}
    """
    pattern = Pattern.load(find_pattern(pattern_name, config))

    profile: Profile | None = None
    if pattern.requires_profile and profile_name:
        profile = Profile.load(find_profile(profile_name, config))

    user_prompt = build_user_prompt(profile, transcript, angle_override, speakers=speakers)
    provider = pattern.provider
    if provider == "auto":
        provider = config.ai["default_provider"]

    if provider == "openrouter":
        try:
            async for chunk in stream_openrouter(
                user_prompt=user_prompt,
                system_prompt=pattern.system_prompt,
                model=pattern.model,
                base_url=config.ai["openrouter"]["base_url"],
            ):
                yield {"type": "chunk", "text": chunk}
            yield {"type": "done"}
            return
        except RuntimeError as exc:
            yield {"type": "warning", "message": f"OpenRouter indisponible ({exc}), fallback Ollama..."}
            provider = "ollama"

    if provider == "ollama":
        async for chunk in stream_ollama(
            user_prompt=user_prompt,
            system_prompt=pattern.system_prompt,
            model=pattern.model if pattern.provider == "ollama" else config.ai["ollama"]["default_model"],
            base_url=config.ai["ollama"]["url"],
        ):
            yield {"type": "chunk", "text": chunk}
        yield {"type": "done"}
