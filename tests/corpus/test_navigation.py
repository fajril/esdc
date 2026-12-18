"""Synthetic Unicode sources, physical page provenance and migration boundaries."""

import json
import sqlite3
from contextlib import closing

import pytest

from esdc.configs import Config
from esdc.corpus import navigation as nav
from esdc.corpus.chunk_spans import map_chunk_spans
from esdc.corpus.chunker import chunk_markdown
from esdc.corpus.citations import cited_documents
from esdc.corpus.document_index import Document, digest
from esdc.corpus.pageindex_replay import REVISION, VERSION, pageindex_replay
from esdc.corpus.store import CorpusStore

TEXT = (
    "<!-- page 1: native -->\n# Surat\nPembuka 🌊\r\n"
    "## Pasal\n```md\n# fake\n```\n|H|\n|-|\n|10|\n"
    "<!-- page 1 image 1: llm_ocr -->\nOCR é\n"
    "<!-- page 2: llm_ocr -->\n## Pasal\nulang\nLampiran I\nulang"
)


@pytest.fixture
def conn():
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("""CREATE TABLE documents(doc_id TEXT PRIMARY KEY,file_hash TEXT,
            markdown TEXT,file_name TEXT,page_count INTEGER,extraction_method TEXT,
            doc_number TEXT,doc_date TEXT)""")
        db.execute(
            "INSERT INTO documents VALUES('a','one',?,'a.pdf',2,'mixed',NULL, NULL)",
            (TEXT,),
        )
        db.execute(
            "INSERT INTO documents VALUES('b','two',?,'b.docx',1,'native_docx',NULL,NULL)",
            ("# B\nBody",),
        )
        db.commit()
        yield db


def test_closed_page_marker_with_inline_body(conn):
    text = "<!-- page 1: native -->x\n<!-- page 2: ocr -->内容"
    conn.execute("UPDATE documents SET markdown=? WHERE doc_id='a'", (text,))
    conn.commit()
    assert nav.backfill_document_index(conn, dry_run=False)["partial"] == 0
    result = nav.read_document_pages(conn, "a", start_page=2)
    assert result["text"] == text[text.index("<!-- page 2") :]
    assert all(nav.verify_citation(conn, ref) for ref in result["sources"])


def test_apply_survives_writer_close_and_readonly_preview(conn, tmp_path):
    path = tmp_path / "locations.sqlite"
    with closing(sqlite3.connect(path)) as writer:
        conn.backup(writer)
        writer.row_factory = sqlite3.Row
        report = nav.backfill_document_index(writer, dry_run=False)
        assert json.loads(json.dumps(report))["indexed"] == 2
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as reader:
        assert nav.backfill_document_index(reader)["skipped"] == 2
        assert reader.execute("SELECT COUNT(*) FROM document_pages").fetchone() == (2,)
        assert nav.get_document_structure(reader, "a")["status"] == "success"


def test_hierarchy_and_citations(conn):
    sections = nav.parse_sections(TEXT)
    assert [s["title"] for s in sections] == ["Surat", "Pasal", "Pasal", "Lampiran I"]
    assert sections[1]["section_id"] != sections[2]["section_id"]
    assert sections[0]["end_char"] == sections[3]["start_char"]
    assert sections[1]["end_char"] == TEXT.index("<!-- page 2")
    root = nav.get_document_structure(conn, "a")
    assert len(root["sections"]) == 2
    sid = root["sections"][0]["section_id"]
    children = nav.get_document_structure(conn, "a", parent_id=sid)
    assert [s["title"] for s in children["sections"]] == ["Pasal", "Pasal"]
    assert all(nav.verify_citation(conn, r) for r in children["sources"])
    assert nav.read_document_section(conn, "b", section_id=sid)["status"] == "stale"
    out = nav.read_document_section(conn, "a", section_id=sid)
    assert out["title_path"] == ["Surat"]
    assert out["text"] == TEXT[: TEXT.index("Lampiran")]
    assert {r["start_page"] for r in out["sources"]} == {1, 2}
    assert {r["method"] for r in out["sources"]} == {"native", "llm_ocr"}
    assert nav.read_document_pages(conn, "b", start_page=1)["status"] == "not_available"
    ref = nav.search_within_document(conn, "b", query="body")["sources"][0]
    assert ref["start_page"] is None
    assert nav.verify_citation(conn, ref)
    assert not nav.verify_citation(conn, {**ref, "method": "native"})


def test_readers_keep_consistent_versions(conn, tmp_path):
    path = tmp_path / "wal.sqlite"
    with (
        closing(sqlite3.connect(path)) as writer,
        closing(sqlite3.connect(path)) as old,
        closing(sqlite3.connect(path)) as new,
    ):
        conn.backup(writer)
        writer.execute("PRAGMA journal_mode=WAL")
        nav.backfill_document_index(writer, dry_run=False)
        old.execute("BEGIN")
        before = nav.read_document_pages(old, "a", start_page=2)
        with writer:
            writer.execute(
                "UPDATE documents SET markdown=markdown||' revised' WHERE doc_id='a'"
            )
        assert nav.read_document_pages(new, "a", start_page=2)["status"] == "stale"
        nav.backfill_document_index(writer, dry_run=False)
        assert nav.read_document_pages(old, "a", start_page=2) == before
        assert nav.read_document_pages(new, "a", start_page=2)["text"].endswith(
            " revised"
        )
        old.rollback()
        assert not nav.verify_citation(old, before["sources"][0])


def test_offline_pageindex_replay(conn):
    selection = {
        "doc_id": "a",
        "version": VERSION,
        "revision": REVISION,
        "model": "fixed",
        "approved": True,
        "tokens": 123,
        "calls": 1,
        "start_page": 2,
        "end_page": 2,
        "file_hash": "one",
        "markdown_sha256": digest(TEXT),
        "query_sha256": digest("ulang"),
    }
    config = {"model": "fixed", "token_limit": 200, "call_limit": 1}
    replay = pageindex_replay(conn, [selection], **config)
    assert replay("ulang", "a")["text"] == TEXT[TEXT.index("<!-- page 2") :]
    with pytest.raises(ValueError):
        pageindex_replay(conn, [{**selection, "calls": 2}], **config)
    conn.execute("UPDATE documents SET markdown='changed'")
    with pytest.raises(ValueError):
        replay("ulang", "a")


def test_page_cursor_scoped_and_verified(conn):
    options = {"start_page": 1, "end_page": 2, "access_scope": "user"}
    first = nav.read_document_pages(conn, "a", **options, max_chars=48)
    assert first["truncated"]
    ref = first["sources"][0]
    assert nav.verify_citation(conn, ref, TEXT[: ref["end_char"]], access_scope="user")
    assert not nav.verify_citation(conn, ref, access_scope="other")
    assert not nav.verify_citation(conn, ref, "false", access_scope="user")
    for change in [{"access_scope": "other"}, {"start_page": 2}, {"doc_id": "b"}]:
        args = {"doc_id": "a", **options, **change}
        assert (
            nav.read_document_pages(conn, **args, cursor=first["cursor"])["status"]
            == "stale"
        )
    pieces = [first["text"]]
    cursor = first["cursor"]
    while cursor:
        page = nav.read_document_pages(
            conn, "a", **options, cursor=cursor, max_chars=20
        )
        assert len(page["text"]) <= 20
        assert all(
            nav.verify_citation(conn, r, access_scope="user") for r in page["sources"]
        )
        pieces.append(page["text"])
        cursor = page["cursor"]
    assert "".join(pieces) == TEXT
    conn.execute("UPDATE documents SET markdown=markdown||'!' WHERE doc_id='a'")
    assert not nav.verify_citation(conn, ref, access_scope="user")
    assert (
        nav.read_document_pages(conn, "a", **options, cursor=first["cursor"])["status"]
        == "stale"
    )


def test_backfill_resume_repair_and_rollback(conn):
    conn.execute("PRAGMA query_only=ON")
    assert nav.backfill_document_index(conn)["pending"] == 2
    assert not conn.execute("PRAGMA table_info(document_index)").fetchall()
    conn.execute("PRAGMA query_only=OFF")
    for _ in range(2):
        assert nav.backfill_document_index(conn, dry_run=False, limit=1)["indexed"] == 1
    assert not conn.in_transaction
    assert nav.backfill_document_index(conn, dry_run=False)["skipped"] == 2
    conn.execute("UPDATE document_pages SET end_char=1 WHERE page_number=2")
    assert nav.get_document_structure(conn, "a")["status"] == "stale"
    conn.execute("""CREATE TRIGGER fail BEFORE INSERT ON document_sections
        BEGIN SELECT RAISE(ABORT,'failed'); END""")
    assert nav.backfill_document_index(conn, dry_run=False)["failed"] == 1
    assert conn.execute("SELECT count(*) FROM document_sections").fetchone() == (5,)
    conn.rollback()
    assert nav.get_document_structure(conn, "a")["status"] == "success"
    conn.execute("UPDATE documents SET markdown=replace(markdown,'page 2','page 3')")
    assert nav.backfill_document_index(conn, dry_run=False)["partial"] == 1
    out = nav.read_document_pages(conn, "a", start_page=1)
    assert out["status"] == "not_available" and out["warnings"]
    conn.execute("DELETE FROM documents")
    for table in ("document_index", "document_pages", "document_sections"):
        assert not conn.execute(f"SELECT 1 FROM {table}").fetchone()


def test_long_search_scoped_and_paginated(conn, monkeypatch):
    md = "# A\nword\n" + "x" * 26900 + "\n# B\nẞ word\n" + "z" * 400 + "word"
    conn.execute("UPDATE documents SET markdown=? WHERE doc_id='b'", (md,))
    section_id = nav.parse_sections(md)[1]["section_id"]
    options = {"section_id": section_id, "query": "WORD", "limit": 1}
    out = nav.search_within_document(conn, "b", **options)
    assert out["sources"][0]["start_char"] > 24000
    assert "ẞ word" in out["text"] and out["truncated"]
    second = nav.search_within_document(conn, "b", **options, cursor=out["cursor"])
    assert second["text"].endswith("word") and not second["truncated"]
    options["query"] = "else"
    assert (
        nav.search_within_document(conn, "b", **options, cursor=out["cursor"])["status"]
        == "stale"
    )
    monkeypatch.setattr(
        Config, "get_iris_config", lambda: {"document_navigation": False}
    )
    assert nav.get_document_structure(conn, "a")["status"] == "not_available"


@pytest.mark.parametrize("size,overlap", [(3000, 300), (25, 11), (8, 0)])
def test_chunk_round_trip(size, overlap):
    md = TEXT + "\n" + ("repeat 🌏 " * 100)
    doc = Document("abc", "file", md, "a.pdf", 2, "mixed")
    chunks = chunk_markdown(md, size, overlap)
    spans = map_chunk_spans(doc, chunks)
    assert {s["start_page"] for s in spans} == {1, 2}
    assert len({s["section_id"] for s in spans}) == 4
    for c in chunks:
        parts = []
        for s in spans:
            if s["chunk_id"] != f"abc:{c.index:04d}":
                continue
            piece = md[s["start_char"] : s["end_char"]]
            assert piece == c.text[s["chunk_start"] : s["chunk_end"]]
            assert digest(piece) == s["quote_sha256"]
            parts.append(piece)
        assert "".join(parts) == c.text


def test_cited_letters(conn):
    numbers = [f"SRT-{i:04d}/AB/2025" for i in range(40)]
    conn.execute(
        "UPDATE documents SET markdown=?,doc_date='2025-01-01' WHERE doc_id='a'",
        ("\n".join(numbers),),
    )
    conn.executemany(
        "INSERT INTO documents(doc_id,doc_number,doc_date) VALUES(?,?,'2025-02-01')",
        [(str(i), n) for i, n in enumerate(numbers)],
    )
    conn.execute(
        "UPDATE documents SET doc_number='SRT- 0001 /AB/2025' WHERE doc_id='b'"
    )
    out = cited_documents(conn, "a")
    assert out["results"][0]["warnings"]
    assert out["results"][1]["status"] == "ambiguous"
    assert out["results"][1]["doc_id"] is None
    assert out["next_offset"] == 10
    assert cited_documents(conn, "a", offset=30)["results"][-1]["doc_id"] == "39"


def test_irregular_letter_query_does_not_infer_a_link(conn):
    text = "Baca /Z1122 / 2023-E3, lalu periksa lampiran."
    conn.execute("UPDATE documents SET markdown=? WHERE doc_id='b'", (text,))
    assert not cited_documents(conn, "b")["results"]
    found = nav.search_within_document(conn, "b", query="/Z1122/2023-E3")
    assert found["text"] == text
    assert nav.verify_citation(conn, found["sources"][0])


class _Embedder:
    model = "fake-embed"

    def generate_embedding(self, text):
        return [1.0, 0.0, 0.0]

    def generate_embeddings_batch(self, texts):
        return [self.generate_embedding(t) for t in texts]


def test_irregular_metadata_number_precedes_partial_in_text_match(tmp_path):
    store = CorpusStore(
        tmp_path / "db.duckdb", _Embedder(), tmp_path / "s.sqlite", read_only=False
    )
    with closing(store):
        store.ensure_tables()
        cases = [
            ("a", "/Z1122/2023-E3", "Cari /z1122/2023-E3 beserta lampiran"),
            ("b", "123-ZZZ12/2023-S1", "Cari surat no. 123-ZZZ12/2023-S1"),
            ("c", "SRT - 0123/AB/2025", "SRT - 0123/AB/2025"),
            ("d", "0123/AB/2025", "0123/AB/2025"),
            ("e", "SRT-01X3/AB/2025", "SRT-01X3/AB/2025"),
            ("f", "SRT-01X3/ABC01/2025/E3", "Surat SRT-01X3/ABC01/2025/E3?"),
            ("1", "SRT-12/3 /ABC01/2025/A1", "Cari SRT-12/3 /ABC01/2025/A1 lalu baca"),
            ("2", "0134 ABCDEF/2025/E3", "Cari 0134 ABCDEF/2025/E3 beserta lampiran"),
        ]
        dates = [("3", "12 Desember 2025", ""), ("4", "12/12/2025", "")]
        for key, number, _ in cases + dates:
            doc = {
                "doc_id": key * 16,
                "file_hash": key * 64,
                "file_name": f"{key}.pdf",
                "file_path": f"{key}.pdf",
                "markdown": TEXT,
                "page_count": 2,
                "extraction_method": "mixed",
                "doc_number": number,
            }
            store.insert_document(doc, chunk_markdown(TEXT, 3000, 300))
        store.refresh_mirror()
        for key, _, query in cases:
            result = store.search(query)
            assert result["match"] == "letter_number"
            assert [row["doc_id"] for row in result["results"]] == [key * 16]
        assert store.search_letter_number("rasio 1.500/2", 10, None) is None
        assert store.search_letter_number("per 12/12/2025", 10, None) is None
        for _, date, _ in dates:
            assert store.search_letter_number(f"Cari {date}", 10, None) is None
        missing = store.search("Cari surat No. SRT-0124/AB/2025.")
        assert missing["status"] == "no_results" and not missing["results"]


def test_projected_locations_and_exact_number(tmp_path):
    store = CorpusStore(
        tmp_path / "db.duckdb", _Embedder(), tmp_path / "s.sqlite", read_only=False
    )
    with closing(store):
        store.ensure_tables()
        doc = {
            "doc_id": "a" * 16,
            "file_hash": "a" * 64,
            "file_name": "a.pdf",
            "file_path": "a.pdf",
            "markdown": TEXT,
            "page_count": 2,
            "extraction_method": "mixed",
            "doc_number": "SRT- 0123 /AB/2025",
            "doc_date": "2025-01-01",
        }
        chunks = chunk_markdown(TEXT, 3000, 300)
        store.insert_document(doc, chunks)
        with pytest.raises(ValueError, match="collision"):
            store.insert_document({**doc, "file_hash": "a" * 16 + "b" * 48}, chunks)
        store.refresh_mirror()
        db = store._get_connection()
        db.execute("DROP TABLE document_chunk_spans")
        assert store.search("SRT-0123/AB/2025")["results"][0]["sources"]
        assert store.backfill_chunk_spans()["mapped"] == 1
        assert store.backfill_chunk_spans(dry_run=False)["spans"] >= 4
        hit = store.search("SRT-0123/AB/2025")["results"][0]
        assert all(nav.verify_citation(store._get_sqlite(), s) for s in hit["sources"])
        hybrid = store.search("Pembuka", rerank=False)
        assert hybrid["results"][0]["sources"] == hit["sources"]
        sqlite = store._get_sqlite()
        sqlite.execute("""CREATE TRIGGER refuse BEFORE INSERT ON document_sections
            BEGIN SELECT RAISE(ABORT,'refuse'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="refuse"):
            store.insert_document(
                {**doc, "markdown": "# Replacement"},
                chunk_markdown("# Replacement", 3000, 300),
                replace_existing=True,
            )
        sqlite.execute("DROP TRIGGER refuse")
        assert store.search("SRT-0123/AB/2025")["results"][0] == hit
        assert sqlite.execute("SELECT markdown FROM documents").fetchone()[0] == TEXT
        assert store.search("SRT-0124/AB/2025")["status"] == "no_results"
        with sqlite:
            sqlite.execute("UPDATE documents SET doc_number='SRT-0124/AB/2025'")
        assert store.search("SRT-0123/AB/2025")["status"] == "stale"
        with sqlite:
            sqlite.execute("UPDATE documents SET doc_number='SRT-0123/AB/2025'")
        assert (
            store.search("SRT-0123/AB/2025", filters={"year": 2024})["status"]
            == "no_results"
        )
        store.insert_document(
            {**doc, "doc_id": "b" * 16, "file_hash": "b" * 64}, chunks
        )
        store.refresh_mirror()
        assert store.search("SRT-0123/AB/2025")["status"] == "ambiguous"
        store.delete_document("b" * 16)
        store._get_sqlite().execute("UPDATE documents SET markdown='changed'")
        assert store.search("SRT-0123/AB/2025")["status"] == "stale"
