"""Versioned KSMI matrix, direct evidence and RE5 history semantics."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from functools import lru_cache
from typing import Literal

from esdc.validate.rule_re5_helpers import ProjectLevel
from esdc.validate.rule_re5_history import RULE_VERSION, RuleDifference, differences

from .ksmi_loader import _SCHEMA_PATH, _load_schema, project_levels


@lru_cache(maxsize=1)
def rule_version() -> str:
    data = _load_schema()
    digest = hashlib.sha256(_SCHEMA_PATH.read_bytes()).hexdigest()[:12]
    return (
        f"KSMI v{data['schema_version']} {data['schema_status']} @{digest}; "
        f"RE5 @{RULE_VERSION}"
    )


class TransitionIndex:
    def __init__(self, schema: dict):
        levels = project_levels(schema)
        self.levels = {item["code"]: item for item in levels.values()}
        self.level_paths = {
            item["code"]: (
                f"ProjectLevel.{key}"
                if key in schema["ProjectLevel"]
                else f"Abandoned.sub_categories.{key}"
            )
            for key, item in levels.items()
        }
        rules = schema["LevelTransitionRules"]
        self.matrix = {
            code: tuple(entry["reachable"])
            for code, entry in rules["reachability_matrix"].items()
            if code != "description"
        }
        if (
            len(self.levels) != len(levels)
            or self.levels.keys() != self.matrix.keys()
            or self.levels.keys() != ProjectLevel.__members__.keys()
        ):
            raise ValueError("Inconsistent KSMI/RE5 project level codes")
        for code, targets in self.matrix.items():
            if len(set(targets)) != len(targets) or set(targets) - self.levels.keys():
                raise ValueError(f"Invalid KSMI targets for {code}")
            for flag in ("is_pod_approved", "is_pse_approved"):
                value = self.levels[code][flag]
                if value is not None and not isinstance(value, bool):
                    raise ValueError(f"Invalid {flag} for {code}")
        constraints = rules["wap_constraints"]["constraints"]
        self.wap = {c["from_level"]: c for c in constraints}
        if len(self.wap) != len(constraints) or self.wap.keys() != {
            code for code in self.levels if not code.startswith("A")
        }:
            raise ValueError("Inconsistent KSMI WAP coverage")
        self.documents = rules["transition_rules"]["rules"]
        for doc in self.documents:
            if set(doc["from_levels"] + doc["to_levels"]) - self.levels.keys():
                raise ValueError(f"Invalid endpoints for {doc['id']}")
        self.history = differences(
            self.matrix, self.wap, self.documents, rule_version()
        )

    def direct_rules(self, origin: str, target: str) -> list[dict]:
        # TR-03 describes a separate project. TR-04 explicitly delegates
        # reactivation destinations to the matrix, excluding continued stays.
        return [
            doc
            for doc in self.documents
            if origin in doc["from_levels"]
            and (
                target in doc["to_levels"]
                or (
                    doc["id"] == "TR-04"
                    and origin != target
                    and target in self.matrix[origin]
                )
            )
        ]


@lru_cache(maxsize=1)
def transitions() -> TransitionIndex:
    return TransitionIndex(_load_schema())


def reachable_targets(level: str) -> list[str]:
    """Explicit YAML order; no transitive closure or RE5 additions."""
    return list(transitions().matrix.get(level.strip().upper(), ()))


def check_direct_transition(
    origin: str, target: str, context: Mapping[str, object] | None = None
) -> Literal["allowed", "denied", "unknown"]:
    """TR-04 needs both is_pod_approved and is_new_license."""
    origin, target = origin.strip().upper(), target.strip().upper()
    index = transitions()
    if origin not in index.levels or target not in index.levels:
        return "unknown"
    if target not in index.matrix[origin]:
        return "denied"
    evidence = context or {}
    checks = []
    for doc in index.direct_rules(origin, target):
        checks.append(evidence.get(doc["db_column"]))
        if doc["id"] == "TR-04":
            checks.append(evidence.get("is_new_license"))
    if any(value is False for value in checks):
        return "denied"
    if checks and all(value is True for value in checks):
        return "allowed"
    return "unknown"


def re5_differences() -> tuple[RuleDifference, ...]:
    return transitions().history


def rule_context() -> str:
    """Short shared reminder for domain answers and generated summaries."""
    rules = _load_schema()["LevelTransitionRules"]
    return (
        f"{rule_version()}. Pisahkan matriks keterjangkauan, izin langsung "
        "dengan prasyarat dokumen, dan pemeriksaan histori RE5 antar-WAP. "
        "Status izin null berarti belum diketahui. "
        f"{rules['universal_rules'][0]['description']} "
        f"{rules['transition_rules']['description']}"
    )


def explain_level(code: str) -> str:
    index = transitions()
    lines = [
        f"{rule_version()} · matriks {code}: {', '.join(index.matrix[code])}. "
        "Izin langsung memerlukan aturan dan bukti prasyarat."
    ]
    if code in index.wap:
        wap = index.wap[code]
        lines.append(f"{wap['id']}: {wap['description']}")
    for doc in index.documents:
        if code in doc["from_levels"] or code in doc["to_levels"]:
            lines.append(f"{doc['id']}: {doc['description']}")
    for row in index.history:
        if row.origin == code:
            lines.append(explain_history_rule(row))
    return "\n".join(lines)


def explain_history_rule(row: RuleDifference) -> str:
    text = f"{row.rule_id} antar-WAP ({row.year_scope}): {row.reason}"
    if row.re5_only:
        text += f" Hanya RE5: {', '.join(row.re5_only)}."
    if row.matrix_only:
        text += f" Hanya matriks: {', '.join(row.matrix_only)}."
    if row.document_rules:
        text += f" Syarat terpisah: {', '.join(row.document_rules)}."
    return text + " RE5 ini tidak memeriksa izin berproduksi atau PSE."
