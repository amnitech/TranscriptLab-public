#!/usr/bin/env python3
"""POC: run a strategic-reframe pattern on a transcript via OpenRouter.

Requires OPENROUTER_API_KEY in .env (loaded by app.config).

Usage:
  python scripts/poc_analyze.py \\
      --transcript fixtures/exemple-entretien-fr.txt \\
      --pattern patterns/strategic_reframe \\
      --profile profiles/exemple-fondateur.yaml \\
      --output output/analysis/exemple-reframe.md
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from app.config import get_config  # noqa: E402  (also triggers .env load)
from app.openrouter_runner import stream_openrouter  # noqa: E402
from app.patterns import Pattern  # noqa: E402
from app.profiles import Profile  # noqa: E402


def build_user_prompt(profile: Profile, transcript: str, angle_override: str | None) -> str:
    context_block = profile.render_context_block(angle_override=angle_override)
    return (
        f"{context_block}\n"
        "---\n\n"
        "# TRANSCRIPT À ANALYSER\n\n"
        f"{transcript.strip()}\n"
    )


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transcript", required=True, type=Path)
    parser.add_argument("--pattern", required=True, type=Path,
                        help="Path to pattern directory (contains system.md)")
    parser.add_argument("--profile", required=True, type=Path,
                        help="Path to profile YAML")
    parser.add_argument("--output", type=Path, default=None,
                        help="Optional output file (analysis markdown)")
    parser.add_argument("--angle-override", type=str, default=None,
                        help="Override the profile's default_angle for this run")
    parser.add_argument("--model", type=str, default=None,
                        help="Override pattern's model (e.g. anthropic/claude-sonnet-4.6)")
    parser.add_argument("--no-stream-stdout", action="store_true",
                        help="Don't print streaming chunks to stdout (still saves output)")
    args = parser.parse_args()

    config = get_config()
    transcript = args.transcript.read_text(encoding="utf-8")
    pattern = Pattern.load(args.pattern)
    profile = Profile.load(args.profile)

    user_prompt = build_user_prompt(profile, transcript, args.angle_override)

    model = args.model or pattern.model

    print(f"=== POC Analyzer ===", file=sys.stderr)
    print(f"  Transcript : {args.transcript}  ({len(transcript):,} chars)", file=sys.stderr)
    print(f"  Pattern    : {pattern.name}  (provider={pattern.provider}, model={model})", file=sys.stderr)
    print(f"  Profile    : {profile.name}", file=sys.stderr)
    print(f"  Prompt len : {len(user_prompt):,} chars", file=sys.stderr)
    print(f"  Streaming OpenRouter...", file=sys.stderr)
    print(f"{'='*60}", file=sys.stderr, flush=True)

    t0 = time.time()
    collected: list[str] = []
    first_token_at: float | None = None

    async for chunk in stream_openrouter(
        user_prompt=user_prompt,
        system_prompt=pattern.system_prompt,
        model=model,
        base_url=config.ai["openrouter"]["base_url"],
    ):
        if first_token_at is None:
            first_token_at = time.time()
            print(f"[first chunk @ {first_token_at - t0:.1f}s]", file=sys.stderr, flush=True)
        collected.append(chunk)
        if not args.no_stream_stdout:
            sys.stdout.write(chunk)
            sys.stdout.flush()

    elapsed = time.time() - t0
    output = "".join(collected)

    print(f"\n{'='*60}", file=sys.stderr)
    print(f"  Done in {elapsed:.1f}s  ({len(output):,} chars output)", file=sys.stderr)
    if first_token_at is not None:
        print(f"  TTFB: {first_token_at - t0:.1f}s", file=sys.stderr)
    print(f"{'='*60}", file=sys.stderr)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
        print(f"  Saved to: {args.output}", file=sys.stderr)

    return 0 if output.strip() else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
