"""Local domain lookup. Use ``owner:term`` to constrain the namespace."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from esdc.chat.evidence import EvidenceRef, EvidenceText
from esdc.configs import Config
from esdc.pod_registry.contract import load_pod_contract
from esdc.validate.rule_re5_history import validate_history

from .ksmi_loader import (
    _format_level_detail,
    _format_reachability,
    _load_schema,
    ksmi_retrieve,
)
from .ksmi_rules import (
    check_direct_transition,
    explain_history_rule,
    explain_level,
    re5_differences,
    reachable_targets,
    rule_version,
    transitions,
)

__all__ = [
    "lookup_domain",
    "reachable_targets",
    "check_direct_transition",
    "validate_history",
    "re5_differences",
    "get_catalog",
]

_ROOT = Path(__file__).parent
_FILES = {
    "glossary": _ROOT / "glossary.yaml",
    "documents": _ROOT / "doc_schema.yaml",
    "entity": _ROOT / "entity_query_schema.yaml",
    "graph": _ROOT / "instance_graph_schema.yaml",
    "guideline": _ROOT.parents[1] / "knowledge/guideline.yaml",
}


@dataclass(frozen=True)
class Concept:
    owner: str
    id: str
    aliases: tuple[str, ...]
    version: str
    status: str
    text: str
    validation: str


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.casefold()))


class DomainCatalog:
    def __init__(self):
        self.concepts: dict[str, Concept] = {}
        self.codes: dict[str, set[str]] = defaultdict(set)
        self.aliases: dict[str, set[str]] = defaultdict(set)
        self.words: dict[str, set[str]] = defaultdict(set)
        self.outgoing: dict[str, set[str]] = defaultdict(set)
        self.incoming: dict[str, set[str]] = defaultdict(set)

    def add(self, item: Concept, *codes: str) -> None:
        key = f"{item.owner}:{item.id}".casefold()
        if not item.id.strip() or not item.version or key in self.concepts:
            raise ValueError(f"Invalid or duplicate domain ID: {key}")
        self.concepts[key] = item
        for code in (item.id, *codes):
            self.codes[code.casefold()].add(key)
        for alias in item.aliases:
            self.aliases[alias.casefold()].add(key)
        for token in _tokens(f"{item.id} {' '.join(item.aliases)} {item.text}"):
            self.words[token].add(key)

    def link(self, source: str, target: str) -> None:
        source, target = source.casefold(), target.casefold()
        if source not in self.concepts or target not in self.concepts:
            raise ValueError(f"Unresolved domain link: {source} → {target}")
        self.outgoing[source].add(target)
        self.incoming[target].add(source)

    def search(self, term: str, owner: str = "") -> list[Concept]:
        term = term.strip().casefold()
        if owner and (item := self.concepts.get(f"{owner}:{term}")):
            return [item]
        tokens = _tokens(term)
        text_hits = (
            set.intersection(*(self.words.get(t, set()) for t in tokens))
            if tokens
            else set()
        )
        for group in (self.codes.get(term, ()), self.aliases.get(term, ()), text_hits):
            hits = [
                self.concepts[k]
                for k in sorted(group)
                if self.concepts[k].owner == owner
                or (not owner and self.concepts[k].owner != "guideline")
            ]
            if hits:
                if not owner:
                    for preferred in ("ksmi", "pod"):
                        scoped = [c for c in hits if c.owner == preferred]
                        if scoped:
                            hits = scoped
                            break
                # An exact domain identifier outranks a nested field with
                # the same spelling (e.g. Project vs Kodifikasi.*.project).
                exact = [c for c in hits if c.id.casefold() == term]
                if exact:
                    return exact
                if group is text_hits:
                    # Parent JSON includes its descendant text. Keep the
                    # deepest matching article for each branch.
                    hits = [
                        c
                        for c in hits
                        if not any(
                            h.owner == c.owner and h.id.startswith(c.id + ".")
                            for h in hits
                        )
                    ]
                return hits
        return []


def _strings(values: Any) -> tuple[str, ...]:
    return tuple(v for v in values if isinstance(v, str) and v.strip())


def _index_tree(
    catalog: DomainCatalog, owner: str, data: dict, version: str, status: str
) -> None:
    def visit(path: str, value: Any, parent: str = "") -> None:
        if not isinstance(value, dict):
            value = {"description": value}
        leaf = path.rsplit(".", 1)[-1]
        codes = _strings(
            [leaf, value.get("code"), value.get("id"), value.get("definition_code")]
        )
        aliases = _strings(
            [
                value.get("name") if "from_level" not in value else None,
                value.get("title"),
                *(value.get("aliases") or []),
                *(value.get("keywords") or []),
            ]
        )
        text = json.dumps(value, ensure_ascii=False, default=str)
        catalog.add(
            Concept(
                owner,
                path,
                aliases,
                version,
                status,
                text,
                "unique ID; resolved references",
            ),
            *codes,
        )
        key = f"{owner}:{path}"
        if parent:
            catalog.link(parent, key)
        for name, child in value.items():
            if isinstance(child, dict):
                visit(f"{path}.{name}", child, key)
            elif isinstance(child, list):
                for entry in child:
                    if isinstance(entry, dict):
                        identifier = (
                            entry.get("id") or entry.get("code") or entry.get("name")
                        )
                        if identifier:
                            visit(f"{path}.{name}.{identifier}", entry, key)
            elif (owner == "guideline" or ".tree." in path) and name not in {
                "description",
                "name",
                "code",
                "percentile",
            }:
                visit(f"{path}.{name}", {"description": child}, key)

    for name, value in data.items():
        if isinstance(value, dict):
            visit(name, value)
        elif isinstance(value, list):
            visit(name, {"entries": value})
    if owner == "documents":
        visit(data["table_name"], {"description": data["description"]})


@lru_cache(maxsize=1)
def get_catalog() -> DomainCatalog:
    catalog = DomainCatalog()
    schema = _load_schema()
    version = rule_version()
    status = schema["schema_status"]
    _index_tree(
        catalog,
        "ksmi",
        {
            k: v
            for k, v in schema.items()
            if k not in {"ProjectLevel", "Abandoned", "LevelTransitionRules"}
        },
        version,
        status,
    )
    for key in ("ProjectLevel", "Abandoned"):
        _index_tree(
            catalog,
            "ksmi",
            {key: {k: v for k, v in schema[key].items() if not isinstance(v, dict)}},
            version,
            status,
        )
    index = transitions()
    classifications = {
        value["name"]: f"ksmi:ProjectClassification.{key}"
        for key, value in schema["ProjectClassification"].items()
        if isinstance(value, dict)
    }
    for classification in classifications.values():
        for volume in ("gross", "net", "sales"):
            catalog.link(
                classification, f"ksmi:VolumeReporting.volume_type_hierarchy.{volume}"
            )
    for code, level in index.levels.items():
        catalog.add(
            Concept(
                "ksmi",
                code,
                _strings([level["name"], *level.get("aliases", [])]),
                version,
                status,
                _format_level_detail(level),
                "KSMI-R01; tri-state approvals",
            ),
            level["definition_code"],
        )
        catalog.link(
            "ksmi:Abandoned" if code.startswith("A") else "ksmi:ProjectLevel",
            f"ksmi:{code}",
        )
        if not code.startswith("A"):
            catalog.link(
                f"ksmi:{code}", classifications[level["project_classification"]]
            )
    for origin, targets in index.matrix.items():
        for target in targets:
            catalog.link(f"ksmi:{origin}", f"ksmi:{target}")
    rules = schema["LevelTransitionRules"]
    _index_tree(
        catalog,
        "ksmi",
        {
            "LevelTransitionRules": {
                k: v for k, v in rules.items() if k != "reachability_matrix"
            }
        },
        version,
        status,
    )
    catalog.add(
        Concept(
            "ksmi",
            "LevelTransitionRules.reachability_matrix",
            ("reachability", "matriks transisi"),
            version,
            status,
            _format_reachability(rules["reachability_matrix"]),
            "explicit YAML membership",
        ),
        "reachability_matrix",
    )
    catalog.link(
        "ksmi:LevelTransitionRules", "ksmi:LevelTransitionRules.reachability_matrix"
    )
    for item in index.wap.values():
        catalog.link(
            f"ksmi:{item['from_level']}",
            f"ksmi:LevelTransitionRules.wap_constraints.constraints.{item['id']}",
        )
    for doc in index.documents:
        key = f"ksmi:LevelTransitionRules.transition_rules.rules.{doc['id']}"
        for code in doc["from_levels"]:
            catalog.link(f"ksmi:{code}", key)
        for code in doc["to_levels"]:
            catalog.link(key, f"ksmi:{code}")
    for rel in schema["EntityRelationships"]["relationships"]:
        catalog.link(f"ksmi:{rel['from']}", f"ksmi:{rel['to']}")
    for row in index.history:
        catalog.add(
            Concept(
                "re5",
                row.rule_id,
                (),
                version,
                "SQL",
                explain_history_rule(row),
                row.source,
            )
        )
        catalog.link(f"ksmi:{row.origin}", f"re5:{row.rule_id}")
    for owner, path in _FILES.items():
        raw = path.read_bytes()
        data = yaml.safe_load(raw)
        source_version = data.get("schema_version", data.get("version", ""))
        revision = f"{source_version}@{hashlib.sha256(raw).hexdigest()[:12]}"
        _index_tree(
            catalog,
            owner,
            data,
            revision,
            "extraction only" if owner == "guideline" else "packaged",
        )
        if owner == "graph":
            for rel in data["relationships"].values():
                catalog.link(f"graph:nodes.{rel['from']}", f"graph:nodes.{rel['to']}")
    pod = load_pod_contract()
    if pod.contract_version != 2:
        raise ValueError("Expected POD contract v2")
    for name, values in pod.reference_values.items():
        catalog.add(
            Concept(
                "pod",
                name,
                (),
                f"v2/{pod.dictionary_version}",
                "contract",
                json.dumps(values),
                "allowed reference values",
            )
        )
    for name, table in pod.tables.items():
        catalog.add(
            Concept(
                "pod",
                name,
                table.source_names,
                f"v2/{pod.dictionary_version}",
                "contract",
                f"{table.role}; columns: {', '.join(c.name for c in table.columns)}",
                f"primary key: {table.primary_key}",
            )
        )
        for column in table.columns:
            identifier = f"{name}.{column.name}"
            catalog.add(
                Concept(
                    "pod",
                    identifier,
                    (column.formal_name, *column.aliases),
                    f"v2/{pod.dictionary_version}",
                    "contract",
                    json.dumps(asdict(column), ensure_ascii=False),
                    f"{column.logical_type}; nullable={column.nullable}",
                ),
                column.name,
            )
            catalog.link(f"pod:{name}", f"pod:{identifier}")
    for name, table in pod.tables.items():
        for ref in table.references:
            catalog.link(
                f"pod:{name}.{ref.column}",
                f"pod:{ref.target_table}.{ref.target_column}",
            )
    return catalog


def _sources(item: Concept) -> list[EvidenceRef]:
    identifier = item.id
    if item.owner == "ksmi":
        resource = "ksmi_schema.yaml"
        identifier = transitions().level_paths.get(item.id, item.id)
    elif item.owner == "pod":
        resource = "schemas/pod.yaml"
        if item.id.startswith("r_"):
            identifier = f"reference_values.{item.id}"
        else:
            identifier = "tables." + item.id.replace(".", ".columns.", 1)
    elif item.owner == "re5":
        return [
            {
                "resource_type": "domain_lookup",
                "resource_id": "rule_re5.py",
                "version": item.version,
                "rule_id": item.id,
            }
        ]
    else:
        resource = _FILES[item.owner].name
        identifier = identifier.replace(".entries.", ".")
    refs: list[EvidenceRef] = [
        {
            "resource_type": "domain_lookup",
            "resource_id": resource,
            "version": item.version,
            "rule_id": item.id.rsplit(".", 1)[-1],
            "yaml_path": identifier,
        }
    ]
    if item.owner == "ksmi" and item.id in transitions().levels:
        refs.append(
            {
                "resource_type": "domain_lookup",
                "resource_id": resource,
                "version": item.version,
                "rule_id": item.id,
                "yaml_path": f"LevelTransitionRules.reachability_matrix.{item.id}",
            }
        )
        refs.extend(
            {
                "resource_type": "domain_lookup",
                "resource_id": "rule_re5.py",
                "version": item.version,
                "rule_id": row.rule_id,
            }
            for row in re5_differences()
            if row.origin == item.id
        )
    return refs


def lookup_domain(query: str) -> str:
    """Look up a code, alias, text, or owner:term; return empty text on miss."""
    owner, sep, term = query.strip().partition(":")
    owner = owner.casefold() if sep else ""
    term = term.strip() if sep else query.strip()
    if not term:
        return ""
    if owner in {"spreadsheet", "loaded"}:
        from esdc.loaders import lookup_loaded_schema

        return lookup_loaded_schema(term) or ""
    if not Config.get_iris_config()["compiled_domain"] and owner in {"", "ksmi"}:
        legacy = ksmi_retrieve("definition", term)
        return "" if legacy.startswith("Entity '") else legacy
    pair = re.fullmatch(r"([EXA]\d)\s*(?:→|->|ke|to)\s*([EXA]\d)", term, re.I)
    if pair and owner in {"", "ksmi"}:
        origin, target = (code.upper() for code in pair.groups())
        if origin in transitions().levels and target in transitions().levels:
            decision = check_direct_transition(origin, target)
            return EvidenceText(
                f"{origin} → {target}: {decision}\n{explain_level(origin)}",
                sources=_sources(get_catalog().concepts[f"ksmi:{origin.casefold()}"]),
            )
    catalog = get_catalog()
    hits = catalog.search(term, owner)
    if not hits:
        return ""
    if len(hits) > 1:
        return "Ambiguous domain: " + ", ".join(f"{c.owner}:{c.id}" for c in hits[:12])
    item = hits[0]
    key = f"{item.owner}:{item.id}".casefold()
    lines = [
        f"{item.owner}:{item.id} [{item.version}; {item.status}]",
        item.text[:3600] + ("…" if len(item.text) > 3600 else ""),
    ]
    if item.owner == "ksmi" and item.id in transitions().levels:
        lines.append(explain_level(item.id))
    else:
        for label, links in (
            ("Outgoing", catalog.outgoing),
            ("Incoming", catalog.incoming),
        ):
            if key in links:
                lines.append(f"{label}: {', '.join(sorted(links[key]))}")
    return EvidenceText("\n".join(lines), sources=_sources(item))
