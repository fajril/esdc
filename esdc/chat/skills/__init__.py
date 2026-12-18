from __future__ import annotations

import re
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import yaml


@dataclass
class Skill:
    name: str
    description: str
    triggers: list[str]
    instructions: str | None = None


def _normalize_phrase(value: str) -> str:
    return " ".join(value.casefold().split())


def skill_matches_query(skill: Skill, query: str) -> bool:
    normalized_query = _normalize_phrase(query)
    if not normalized_query:
        return False
    for trigger in skill.triggers:
        normalized_trigger = _normalize_phrase(trigger)
        if not normalized_trigger:
            continue
        if re.search(
            rf"(?<!\w){re.escape(normalized_trigger)}(?!\w)",
            normalized_query,
        ):
            return True
    return False


def select_skills(query: str, skills: list[Skill]) -> list[Skill]:
    return [skill for skill in skills if skill_matches_query(skill, query)]


_SKILLS_DIR = Path(__file__).parent


def _load_skill(skill_dir: Path) -> Skill | None:
    yaml_path = skill_dir / "skill.yaml"
    if not yaml_path.exists():
        return None

    with open(yaml_path) as f:
        meta: dict = yaml.safe_load(f) or {}

    instructions: str | None = None
    instructions_rel = meta.get("instructions")
    if instructions_rel:
        instructions_path = skill_dir / instructions_rel
        if instructions_path.exists():
            instructions = instructions_path.read_text(encoding="utf-8")

    return Skill(
        name=meta.get("name", skill_dir.name),
        description=meta.get("description", ""),
        triggers=meta.get("triggers", []),
        instructions=instructions,
    )


@lru_cache(maxsize=4)
def _load_skills(directory: Path) -> tuple[Skill, ...]:
    skills: list[Skill] = []
    for entry in sorted(directory.iterdir()):
        if not entry.is_dir() or entry.name.startswith("_"):
            continue
        skill = _load_skill(entry)
        if skill is not None:
            skills.append(skill)
    return tuple(skills)


def discover_skills() -> list[Skill]:
    """Load packaged skills once per worker, isolating callers' mutable lists."""
    return [
        replace(skill, triggers=list(skill.triggers))
        for skill in _load_skills(_SKILLS_DIR)
    ]


def inject_skills_into_prompt(base_prompt: str, skills: list[Skill]) -> str:
    """Append skill instructions to the base system prompt."""
    parts = [base_prompt]
    for skill in skills:
        if skill.instructions:
            parts.append("")
            parts.append(skill.instructions)
    return "\n".join(parts)
