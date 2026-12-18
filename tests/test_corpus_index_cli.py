"""Offline command contracts for document locations and procedure discovery."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing

import duckdb
import pytest
from typer.testing import CliRunner

from esdc.configs import Config
from esdc.corpus.chunker import chunk_markdown
from esdc.corpus.store import _SQLITE_DOC_DDL
from esdc.esdc import app
from esdc.pod_registry.store import get_sqlite_writer_connection


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("ESDC_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("ESDC_DB_DIR", str(tmp_path))
    monkeypatch.setenv("ESDC_DB_FILE", str(tmp_path / "esdc.duckdb"))
    monkeypatch.setattr(Config, "_config_cache", None)


def _index(*args):
    result = CliRunner().invoke(app, ["corpus", "index", *args])
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def test_locations_resume_and_map_existing_chunks_without_inference(tmp_path):
    source = tmp_path / "esdc.sqlite"
    target = tmp_path / "esdc.duckdb"
    chunks = []
    with closing(get_sqlite_writer_connection(source)) as conn:
        conn.execute(_SQLITE_DOC_DDL)
        for n in (1, 2):
            text = f"<!-- page 1: native -->\n# Section {n}\nAn obligation."
            sha = hashlib.sha256(text.encode()).hexdigest()
            key = sha[:16]
            conn.execute(
                "INSERT INTO documents (doc_id,file_name,file_path,file_hash,"
                "markdown,extraction_method,embedding_model,page_count) "
                "VALUES (?, 'doc.pdf','doc.pdf',?,?,'native','local',1)",
                (key, sha, text),
            )
            chunk = chunk_markdown(text, 3000, 300)[0]
            chunks.append((f"{key}:0000", key, 0, chunk.section, chunk.text))
        conn.commit()
    before = source.read_bytes()
    assert _index()["pending"] == 2
    assert source.read_bytes() == before and not target.exists()
    for _ in range(2):
        assert _index("--apply", "--limit", "1")["indexed"] == 1
    assert _index("--apply")["skipped"] == 2
    with closing(sqlite3.connect(source)) as conn:
        assert conn.execute("SELECT count(*) FROM document_pages").fetchone() == (2,)
    with duckdb.connect(str(target)) as d:
        d.execute(
            "CREATE TABLE document_chunks(chunk_id VARCHAR, doc_id VARCHAR, "
            "chunk_index INT, section VARCHAR, chunk_text VARCHAR)"
        )
        d.executemany("INSERT INTO document_chunks VALUES(?,?,?,?,?)", chunks)
    assert _index("--chunks")["mapped"] == 2
    with duckdb.connect(str(target), read_only=True) as d:
        assert d.execute("SHOW TABLES").fetchall() == [("document_chunks",)]
    assert _index("--apply", "--chunks")["mapped"] == 2
    with duckdb.connect(str(target), read_only=True) as d:
        assert d.execute(
            "SELECT DISTINCT start_page FROM document_chunk_spans"
        ).fetchall() == [(1,)]
        assert d.execute(
            "SELECT * FROM document_chunks ORDER BY 1"
        ).fetchall() == sorted(chunks)


def test_index_preview_requires_an_existing_source(tmp_path):
    result = CliRunner().invoke(app, ["corpus", "index"])
    assert result.exit_code == 1 and "No SQLite source" in result.output
    assert not (tmp_path / "esdc.sqlite").exists()


def test_skills_command_uses_packaged_manifest_metadata():
    result = CliRunner().invoke(app, ["skills"])
    assert result.exit_code == 0, result.output
    rows = json.loads(result.stdout)
    assert "entity_history" in {row["name"] for row in rows}
    assert all(row["version"] and "instructions" not in row for row in rows)


def test_options_can_be_rolled_back_independently():
    Config.init_config()
    original = Config.get_iris_config()
    assert original["graph_backend"] == "ladybug"
    Config.set_config_values(
        {"iris.graph_backend": "shadow", "iris.document_navigation": "false"}
    )
    changed = Config.get_iris_config()
    assert changed == {
        **original,
        "graph_backend": "shadow",
        "document_navigation": False,
    }
    with pytest.raises(ValueError, match="graph_backend"):
        Config.set_config_values(
            {"iris.section_learning": "false", "iris.graph_backend": "other"}
        )
    assert Config.get_iris_config() == changed
    Config.reset_config("iris.document_navigation")
    assert Config.get_iris_config() == {**original, "graph_backend": "shadow"}


def test_evaluation_keeps_partitions_separate_and_immutable(tmp_path, monkeypatch):
    path = tmp_path / "cases.jsonl"
    path.write_text(
        '{"id":"a","split":"dev","query":"a","families":["A"],"expected":["a"]}\n'
        '{"id":"b","split":"test","query":"b","families":["B"],"expected":["b","c"]}\n'
    )
    original = path.read_bytes()
    digest = hashlib.sha256(original).hexdigest()
    command = ["corpus", "eval", str(path)]
    runner = CliRunner()
    for args in ([], ["--init"], ["--refresh"], ["--locked-sha256", "wrong"]):
        result = runner.invoke(app, [*command, *args])
        assert result.exit_code != 0
        assert path.read_bytes() == original

    seen = []

    def search(self, query, **kwargs):
        seen.append(query)
        return {"status": "success", "results": [{"doc_id": "b"}]}

    monkeypatch.setattr("esdc.corpus.store.CorpusStore.search", search)
    result = runner.invoke(app, [*command, "--locked-sha256", digest])
    assert result.exit_code == 0, result.output
    assert seen == ["b"]
    assert "1/2 sources" in result.output and "Recall@5: 50.0%" in result.output
    assert "p95:" in result.output and "Complete@5: 0.0%" in result.output
    assert "positive: 1" in result.output
