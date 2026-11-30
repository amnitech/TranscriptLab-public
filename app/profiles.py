"""Load user profiles from YAML files and render them as a context block
that gets prepended to the user prompt for strategic patterns.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ReferenceDoc:
    path: str
    label: str = ""
    content: str = ""


@dataclass
class Profile:
    name: str
    description: str = ""
    identity: str = ""
    vision: str = ""
    default_angle: str = ""
    output_guidance: str = ""
    reference_docs: list[ReferenceDoc] = field(default_factory=list)
    source_path: Path | None = None

    @classmethod
    def load(cls, path: str | Path) -> "Profile":
        path = Path(path)
        data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

        refs: list[ReferenceDoc] = []
        for r in data.get("reference_docs") or []:
            ref_path_str = r.get("path") if isinstance(r, dict) else r
            if not ref_path_str:
                continue
            ref_path = Path(ref_path_str)
            if not ref_path.is_absolute():
                ref_path = (path.parent.parent / ref_path).resolve()
            content = ""
            if ref_path.is_file():
                content = ref_path.read_text(encoding="utf-8", errors="replace")
            refs.append(
                ReferenceDoc(
                    path=str(ref_path),
                    label=r.get("label", "") if isinstance(r, dict) else "",
                    content=content,
                )
            )

        return cls(
            name=data.get("name", path.stem),
            description=data.get("description", ""),
            identity=data.get("identity", ""),
            vision=data.get("vision", ""),
            default_angle=data.get("default_angle", ""),
            output_guidance=data.get("output_guidance", ""),
            reference_docs=refs,
            source_path=path,
        )

    def render_context_block(self, angle_override: str | None = None) -> str:
        """Render the profile as a structured context block for the user prompt."""
        angle = angle_override or self.default_angle

        parts: list[str] = ["# CONTEXTE UTILISATEUR", ""]

        if self.identity:
            parts += ["## Qui suis-je", "", self.identity.strip(), ""]

        if self.vision:
            parts += ["## Vision / projet", "", self.vision.strip(), ""]

        if angle:
            parts += ["## Angle d'analyse demandé", "", angle.strip(), ""]

        if self.output_guidance:
            parts += ["## Orientation de sortie", "", self.output_guidance.strip(), ""]

        if self.reference_docs:
            parts += ["## Documents de référence", ""]
            for ref in self.reference_docs:
                label = ref.label or Path(ref.path).name
                parts += [f"### {label}", "", "```", ref.content.strip() or "(document vide)", "```", ""]

        return "\n".join(parts).rstrip() + "\n"
