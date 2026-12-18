"""Declarative, route-aware procedural skills for the chat agent."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from esdc.chat.query_classifier import QueryType, RoutingDecision
from esdc.chat.token_counter import estimate_text_tokens
from esdc.chat.tool_registry import INTERNAL_TOOL_NAMES, canonical_tool_name


@dataclass(frozen=True)
class Skill:
    """A small procedural playbook loaded from a skill directory."""

    name: str
    description: str
    query_types: tuple[str, ...] = ()
    tools: tuple[str, ...] = ()
    triggers: tuple[str, ...] = ()
    instructions: str | None = None
    version: int = 1
    role: str = "primary"
    required_evidence: tuple[str, ...] = ()
    optional_tools: tuple[str, ...] = ()
    domain_dependencies: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()
    token_budget: int = 1024


def _normalize_phrase(value: str) -> str:
    return " ".join(value.casefold().split())


def skill_matches_query(skill: Skill, query: str) -> bool:
    """Match legacy literal triggers using word boundaries."""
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
    """Compatibility selector for callers that still have raw query text."""
    return [skill for skill in skills if skill_matches_query(skill, query)]


def select_skills_for_route(
    decision: RoutingDecision, skills: list[Skill]
) -> list[Skill]:
    """Select only route-named skills whose type and tool contracts match."""
    query_type = decision.classification.query_type.name
    tasks = dict(getattr(decision, "tasks", ()))
    allowed_tools = {canonical_tool_name(n) for n in decision.allowed_tools}
    by_name = {s.name: s for s in skills}
    selected: list[Skill] = []
    for name in decision.skill_names:
        if not (skill := by_name.get(name)):
            continue
        if skill.query_types and tasks.get(name, query_type) not in skill.query_types:
            continue
        if not all(canonical_tool_name(t) in allowed_tools for t in skill.tools):
            continue
        if not set(skill.depends_on).issubset(s.name for s in selected):
            continue
        selected.append(skill)
    return selected


_SKILLS_DIR = Path(__file__).parent


def _as_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(
        isinstance(i, str) and i.strip() for i in value
    ):
        raise ValueError("Expected a list of non-empty strings")
    return tuple(value)


def _load_skill(skill_dir: Path) -> Skill | None:
    yaml_path = skill_dir / "skill.yaml"
    if not yaml_path.exists():
        return None

    with yaml_path.open(encoding="utf-8") as file:
        loaded = yaml.safe_load(file) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Invalid manifest: {yaml_path}")
    meta: dict[str, Any] = loaded

    instructions: str | None = None
    instructions_rel = meta.get("instructions")
    if instructions_rel is not None:
        if (
            not isinstance(instructions_rel, str)
            or Path(instructions_rel).is_absolute()
        ):
            raise ValueError("Expected relative instructions path")
        instructions_path = (skill_dir / instructions_rel).resolve()
        if (
            not instructions_path.is_relative_to(skill_dir.resolve())
            or not instructions_path.is_file()
        ):
            raise ValueError(f"Invalid instructions path in {yaml_path}")
        instructions = instructions_path.read_text(encoding="utf-8")

    name = meta.get("name", skill_dir.name)
    description = meta.get("description", "")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Invalid skill name")
    skill = Skill(
        name=name,
        description=description if isinstance(description, str) else "",
        query_types=_as_tuple(meta.get("query_types")),
        tools=_as_tuple(meta.get("required_tools", meta.get("tools"))),
        triggers=_as_tuple(meta.get("triggers")),
        instructions=instructions,
        version=meta.get("version", 1),
        role=meta.get("role", "primary"),
        required_evidence=_as_tuple(meta.get("required_evidence")),
        optional_tools=_as_tuple(meta.get("optional_tools")),
        domain_dependencies=_as_tuple(meta.get("domain_dependencies")),
        depends_on=_as_tuple(meta.get("depends_on")),
        token_budget=meta.get("token_budget", 1024),
    )
    if type(skill.version) is not int or skill.version != 1:
        raise ValueError(f"Unsupported skill version for {name}")
    if skill.role not in ("primary", "companion"):
        raise ValueError(f"Invalid role for {name}")
    if type(skill.token_budget) is not int or skill.token_budget <= 0:
        raise ValueError(f"Invalid token budget for {name}")
    if estimate_text_tokens(instructions or "") > skill.token_budget:
        raise ValueError(f"Instructions exceed token budget for {name}")
    if not set(skill.query_types) <= QueryType.__members__.keys():
        raise ValueError(f"Unknown query type for {name}")
    if not set(skill.tools + skill.optional_tools) <= INTERNAL_TOOL_NAMES:
        raise ValueError(f"Unknown tool for {name}")
    return skill


@lru_cache(maxsize=4)
def _load_skills(directory: Path) -> tuple[Skill, ...]:
    skills: list[Skill] = []
    for entry in sorted(directory.iterdir()):
        if not entry.is_dir() or entry.name.startswith("_"):
            continue
        skill = _load_skill(entry)
        if skill is not None:
            skills.append(skill)
    pending = {s.name: set(s.depends_on) for s in skills}
    if len(pending) != len(skills):
        raise ValueError("Duplicate skill name")
    while pending:
        ready = {name for name, deps in pending.items() if not deps}
        if not ready:
            raise ValueError(f"Missing or cyclic skill dependencies: {sorted(pending)}")
        pending = {k: v - ready for k, v in pending.items() if k not in ready}
    return tuple(skills)


def discover_skills() -> list[Skill]:
    """Share frozen skills with tuple fields, returning a fresh list per caller."""
    return list(_load_skills(_SKILLS_DIR))


def skill_catalog() -> list[dict[str, Any]]:
    """JSON-compatible manifest metadata, without playbook text."""
    return [
        {k: v for k, v in asdict(s).items() if k != "instructions"}
        for s in discover_skills()
    ]


def inject_skills_into_prompt(base_prompt: str, skills: list[Skill]) -> str:
    """Append selected skill instructions to a system prompt."""
    parts = [base_prompt]
    for skill in skills:
        if skill.instructions:
            parts.extend(("", skill.instructions))
    return "\n".join(parts)
