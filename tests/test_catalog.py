"""Catalogo SQLite, chiavi stabili e migrazione dalla v3.6.

Solo dati sintetici: titoli, autori e identificatori sono inventati.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
from datetime import date
from pathlib import Path

import pytest

import paperhunter.config as cfg
from paperhunter import main as cli
from paperhunter.catalog import Catalog, make_key, normalize_id
from paperhunter.catalog.migrate_v36 import migrate
from paperhunter.catalog.schema import MIGRATIONS, SCHEMA_VERSION
from paperhunter.errors import CatalogError, ConfigError
from paperhunter.models import ReasonCode, ResolutionLevel, WorkRecord

DOC_A, DOC_B, DOC_C = ("a" * 64, "b" * 64, "c" * 64)
ESATTO, CANDIDATO, NON_RISOLTO = ResolutionLevel


@pytest.fixture
def catalog(tmp_path):
    with Catalog(tmp_path / "catalog.sqlite", create=True) as cat:
        yield cat


def add(cat: Catalog, doc_id: str, *files: str, **kwargs) -> str:
    return cat.add_document(doc_id, files=files or (f"X/{doc_id[:4]}.pdf",), title="Titolo",
                            category="X", source="test", **kwargs)


def exact(work_id: str, *doc_ids: str, key: str = "Rossi_2024_Titolo_abcdef", **kwargs):
    return WorkRecord(work_id=work_id, level=ESATTO, title="Titolo vero", authors=["Ada Rossi"],
                      year=2024, bibtex_key=key, in_corpus=bool(doc_ids), doc_ids=list(doc_ids),
                      **kwargs)


def dump(path: Path) -> list[str]:
    db = sqlite3.connect(path)
    try:
        return list(db.iterdump())
    finally:
        db.close()


# ============================================================================
# Chiavi e identificatori
# ============================================================================

@pytest.mark.parametrize("author,surname", [
    ("Jörg Krauß", "Krauss"),
    ("Søren Ångström", "Angstrom"),
    ("Łukasz Świątek", "Swiatek"),
    ("Wei Li 0001", "Li"),  # omonimi di DBLP
    ("John Smith Jr.", "Smith"),
    ("McDonald, Ann", "McDonald"),
    ("Pat O'Neil", "ONeil"),
    ("李雷", "Anon"),
    ("van der Berg, Jan", "VanderBerg"),
    ("Pia sørensen", "Sorensen"),
])
def test_key_surname(author, surname):
    key = make_key("doi:10.1000/x", authors=[author, "Altri"], year=2024, title="Prova")
    assert key.split("_")[0] == surname


@pytest.mark.parametrize("title,word", [
    ("On the Large Language Models of LLM Jailbreaking", "Jailbreaking"),
    ("Towards {S}afer Agents", "Safer"),
    ("AI", "AI"),
    ("«»", "Paper"),
    ("École of Attacks", "Ecole"),
    ("An X of robust agents", "Robust"),
])
def test_key_title_word(title, word):
    key = make_key("doi:10.1000/x", authors=["Ada Rossi"], year=2024, title=title)
    assert key.split("_")[2] == word


def test_key_depends_only_on_the_work_and_has_the_digest_of_its_id():
    args = dict(authors=["Ada Rossi"], year=2024, title="Prova")
    digest = hashlib.sha256(b"arxiv:2401.00001").hexdigest()
    assert make_key("arxiv:2401.00001", **args) == f"Rossi_2024_Prova_{digest[:6]}"
    assert make_key("arxiv:2401.00002", **args) != make_key("arxiv:2401.00001", **args)


@pytest.mark.parametrize("change", [{"authors": []}, {"authors": [" "]}, {"year": None}])
def test_key_needs_author_and_year(change):
    args = {"authors": ["Ada Rossi"], "year": 2024, "title": "Prova", **change}
    with pytest.raises(CatalogError):
        make_key("arxiv:2401.00001", **args)


@pytest.mark.parametrize("raw,normal", [
    ("arXiv:2401.00001v3", "arxiv:2401.00001"),
    ("doi:https://doi.org/10.1000/ABC.1", "doi:10.1000/abc.1"),
    ("DOI:10.48550/arXiv.2401.00001", "arxiv:2401.00001"),
    ("arxiv:cs/0112017", "arxiv:cs/0112017"),
    ("arXiv:cs.CL/0112017v1", "arxiv:cs/0112017"),
    ("arXiv:cond-mat.stat-mech/0007999", "arxiv:cond-mat/0007999"),
    ("arxiv:1401.0001v2", "arxiv:1401.0001"),
    ("doi:http://dx.doi.org/10.1000/X", "doi:10.1000/x"),
    ("dblp:conf/acl/RossiB24", "dblp:conf/acl/RossiB24"),
    (" Rossi_2024_LLM ", "Rossi_2024_LLM"),
])
def test_normalize_id(raw, normal):
    assert normalize_id(raw) == normal
    assert normalize_id(normal) == normal


@pytest.mark.parametrize("raw", [
    "arxiv:abc", "doi:abc", "doi:", "arxiv:2401.00001 e altro",
    "dblp:https://dblp.org/rec/conf/x/Rossi24",
])
def test_malformed_ids_are_errors_but_unknown_when_searched(raw, catalog):
    with pytest.raises(CatalogError):
        normalize_id(raw)
    assert catalog.resolve_alias(raw) is None


def test_key_for_is_stable_and_avoids_taken_keys(catalog, monkeypatch):
    args = dict(authors=["Ada Rossi"], year=2024, title="Prova")
    key = catalog.key_for("arxiv:2401.00001", **args)
    catalog.put_work(exact("arxiv:2401.00001", key=key))
    # già emessa: resta anche se i metadati cambiano
    assert catalog.key_for("arxiv:2401.00001", authors=["Bo Neri"], year=2030, title="Z") == key

    # un altro lavoro con le stesse prime cifre: la chiave si allunga
    digest = hashlib.sha256(b"arxiv:2401.00001")
    monkeypatch.setattr("paperhunter.catalog.keys.hashlib.sha256", lambda _data: digest)
    other = catalog.key_for("arxiv:2401.00002", **args)
    assert other != key and other.startswith(key) and len(other) == len(key) + 2


# ============================================================================
# Catalogo
# ============================================================================

def test_new_document_is_provisional_and_not_citable(catalog):
    work_id = add(catalog, DOC_A, "X/uno.pdf", "Y/copia\ndi uno.pdf")
    assert work_id == f"doc:{DOC_A[:16]}"
    work = catalog.get_work(work_id)
    assert (work.level, work.citable, work.doc_ids) == (NON_RISOLTO, False, [DOC_A])
    assert catalog.work_for_doc(DOC_A) == catalog.resolve_alias(f"pdf:{DOC_A}") == work_id
    roles = catalog._query("SELECT path, role FROM document_files ORDER BY role")
    assert [tuple(r) for r in roles] == [("X/uno.pdf", "canonical"),
                                         ("Y/copia\ndi uno.pdf", "duplicate")]


def test_put_work_roundtrip_and_provisional_becomes_alias(catalog):
    provisional = add(catalog, DOC_A)
    catalog.add_alias("Rossi_2024_LLM", provisional, source="v36")
    record = exact("arxiv:2401.00001", DOC_A, venue="Sede", abstract="Testo",
                   first_public_date=date(2024, 1, 2), ruleset="r1", log_id="7",
                   bibtex_sha256="0" * 64)
    catalog.put_work(record)
    assert catalog.get_work("arxiv:2401.00001") == record
    for name in (provisional, "Rossi_2024_LLM", f"pdf:{DOC_A}", "arXiv:2401.00001v2"):
        assert catalog.resolve_alias(name) == "arxiv:2401.00001", name
    assert catalog.get_work(provisional) is None
    assert catalog.work_for_key(record.bibtex_key) == "arxiv:2401.00001"
    assert catalog.work_for_key("Rossi_2024_LLM") is None  # le vecchie chiavi sono solo alias


def test_references_follow_the_work_they_cite(catalog):
    """Chi cita un documento ancora provvisorio cita poi il lavoro che quello è diventato."""
    add(catalog, DOC_A), add(catalog, DOC_B)
    catalog._insert("refs", {"doc_id": DOC_B, "ref_id": "b0", "position": 0, "kind": "paper",
                             "authors_json": "[]", "work_id": f"doc:{DOC_A[:16]}"})
    catalog.put_work(exact("arxiv:2301.00001", DOC_A))
    assert [row["work_id"] for row in catalog._query("SELECT work_id FROM refs")] == [
        "arxiv:2301.00001"]


def test_identity_only_work_can_gain_a_document_later(catalog):
    catalog.put_work(exact("doi:10.1000/x"))
    assert catalog.get_work("doi:10.1000/x").in_corpus is False
    add(catalog, DOC_A)
    catalog.put_work(exact("doi:10.1000/x", DOC_A))
    assert catalog.get_work("doi:10.1000/x").doc_ids == [DOC_A]


def candidate(work_id: str, *doc_ids: str) -> WorkRecord:
    return WorkRecord(work_id=work_id, level=CANDIDATO, title="T", in_corpus=bool(doc_ids),
                      doc_ids=list(doc_ids))


@pytest.mark.parametrize("record", [
    exact("arxiv:2401.00001", DOC_A, key="Altra_2024_Chiave_000000"),  # chiave cambiata
    candidate("arxiv:2401.00001", DOC_A),  # declassato
    exact("arxiv:2401.00001"),  # documento dimenticato
    exact("doi:10.1000/x", DOC_A, key="K1"),  # documento di un altro lavoro
    exact("doi:10.1000/x", DOC_C, key="K1"),  # documento sconosciuto
    exact("doi:10.1000/x", DOC_B),  # chiave già presa
    exact("doi:10.1000/X", key="K1"),  # non in forma normale
    exact("isbn:123", key="K1"),  # schema non ammesso
    candidate(f"doc:{DOC_C[:16]}", DOC_B),  # provvisorio di un altro documento
    exact("arxiv:2402.00002", key="K1"),  # è un alias
    candidate("doi:10.1000/x", DOC_B),  # un candidato resta nel provvisorio
    candidate("doi:10.1000/x"),  # anche fuori dal corpus
    exact("doi:10.1000/x", key="K1").model_copy(update={"year": 2**63}),
], ids=["chiave", "declassato", "dimenticato", "altrui", "sconosciuto", "chiave-presa", "forma",
        "schema", "provvisorio", "alias", "candidato", "candidato-fuori", "anno"])
def test_rejected_write_changes_nothing(catalog, record):
    add(catalog, DOC_A)
    add(catalog, DOC_B)
    catalog.put_work(exact("arxiv:2401.00001", DOC_A))
    catalog.add_alias("arxiv:2402.00002", "arxiv:2401.00001", source="test")
    before = dump(catalog.path)
    with pytest.raises(CatalogError):
        catalog.put_work(record)
    assert dump(catalog.path) == before


INSERT = "INSERT INTO works (work_id, level, title, bibtex_key) VALUES (?, ?, 't', ?)"


@pytest.mark.parametrize("sql,params", [
    (INSERT, ("arxiv:1", "ESATTO", None)),
    (INSERT, ("doc:" + "0" * 16, "CANDIDATO", "K")),
    (INSERT, ("arxiv:1", "CANDIDATO", None)),
    (INSERT, ("doc:" + "0" * 16, "ESATTO", "K")),
    (INSERT, ("isbn:1", "ESATTO", "K")),
    (INSERT, ("doc:" + "0" * 16, "FORSE", None)),
    ("UPDATE works SET bibtex_key = 'K2' WHERE level = 'ESATTO'", ()),
    ("UPDATE works SET bibtex_key = NULL, level = 'CANDIDATO' WHERE level = 'ESATTO'", ()),
    ("DELETE FROM works WHERE level = 'ESATTO'", ()),
    ("INSERT OR REPLACE INTO works (work_id, level, title, bibtex_key) "
     "VALUES ('arxiv:2401.00001', 'ESATTO', 't', 'K2')", ()),
    ("UPDATE resolution_log SET level = 'ESATTO'", ()),
    ("DELETE FROM resolution_log", ()),
    ("UPDATE documents SET status = 'boh'", ()),
    ("INSERT INTO document_files VALUES ('altro.pdf', ?, 'canonical')", (DOC_A,)),
    ("INSERT INTO documents (doc_id, work_id) VALUES ('ABC', 'arxiv:2401.00001')", ()),
    ("INSERT INTO aliases VALUES ('x', 'arxiv:9', 'test')", ()),
    ("INSERT INTO aliases SELECT * FROM aliases", ()),
    ("UPDATE documents SET work_id = 'arxiv:9'", ()),
    ("INSERT INTO documents (doc_id, work_id) VALUES (?, 'arxiv:2401.00001')", ("a" * 63,)),
    ("INSERT INTO documents (doc_id, work_id) VALUES (?, 'arxiv:2401.00001')", ("A" * 64,)),
    ("INSERT INTO document_files VALUES ('z.pdf', ?, 'duplicate')", (DOC_C,)),
    ("UPDATE document_files SET role = 'boh'", ()),
    ("INSERT INTO resolution_log (source, level) VALUES ('test', 'FORSE')", ()),
])
def test_database_enforces_the_invariants_on_plain_sql(catalog, sql, params):
    add(catalog, DOC_A)
    catalog.put_work(exact("arxiv:2401.00001", DOC_A))
    catalog.log_resolution(source="test", level=NON_RISOLTO)
    before = dump(catalog.path)
    with pytest.raises(CatalogError), catalog.transaction():
        catalog._execute(sql, params)
    assert dump(catalog.path) == before


def test_work_with_two_documents_can_be_updated(catalog):
    old = [add(catalog, DOC_A), add(catalog, DOC_B)]
    record = exact("dblp:conf/x/RossiB24", DOC_B, DOC_A)
    catalog.put_work(record)
    catalog.put_work(record.model_copy(update={"abstract": "Testo"}))
    work = catalog.get_work(record.work_id)
    assert (work.doc_ids, work.abstract) == ([DOC_A, DOC_B], "Testo")
    assert [catalog.resolve_alias(name) for name in old] == [record.work_id] * 2


def test_writer_locks_from_the_start(catalog, monkeypatch):
    monkeypatch.setattr("paperhunter.catalog.store._BUSY_TIMEOUT_S", 0.05)
    with Catalog(catalog.path) as other, catalog.transaction():
        with pytest.raises(CatalogError, match="locked"):
            add(other, DOC_A)


def test_old_schema_is_upgraded_on_open(catalog, monkeypatch):
    add(catalog, DOC_A)
    monkeypatch.setattr("paperhunter.catalog.store.MIGRATIONS",
                        (*MIGRATIONS, ("CREATE TABLE nuova (x)",)))
    monkeypatch.setattr("paperhunter.catalog.store.SCHEMA_VERSION", SCHEMA_VERSION + 1)
    with Catalog(catalog.path) as cat:
        assert cat.schema_version == SCHEMA_VERSION + 1
        assert cat.work_for_doc(DOC_A) and cat._query("SELECT * FROM nuova") == []


def test_other_failures_are_catalog_errors(catalog, tmp_path):
    with pytest.raises(CatalogError):
        add(catalog, DOC_A, "X/\udcff.pdf")  # nome di file non UTF-8 (Linux)
    with pytest.raises(CatalogError):
        Catalog(tmp_path, create=True)  # una cartella
    work_id = add(catalog, DOC_A)
    catalog._execute("UPDATE works SET authors_json = '{'")
    with pytest.raises(CatalogError, match="non valida"):
        catalog.get_work(work_id)


def test_work_id_of_a_keyed_work_is_immutable(catalog):
    catalog.put_work(exact("arxiv:2401.00001"))
    with pytest.raises(CatalogError):
        catalog._execute("UPDATE works SET work_id = 'arxiv:2401.00002'")


def test_provisional_work_becomes_candidate_then_exact(catalog):
    work_id = add(catalog, DOC_A)
    catalog.put_work(candidate(work_id, DOC_A))
    assert catalog.get_work(work_id).level == CANDIDATO
    catalog.put_work(exact("doi:10.1000/x", DOC_A))
    assert catalog.resolve_alias(work_id) == catalog.work_for_doc(DOC_A) == "doi:10.1000/x"


def test_alias_conflicts(catalog):
    a, b = "arxiv:2401.00001", add(catalog, DOC_B)
    catalog.put_work(exact(a))
    catalog.add_alias("doi:10.1000/X", a, source="test")
    catalog.add_alias("doi:10.1000/x", a, source="test")  # uguale: nessun effetto
    for name, work in (("doi:10.1000/x", b), (b, a), ("", a), (f"pdf:{DOC_B}", b),
                       ("nuovo", "arxiv:2401.00009"),
                       ("dblp:conf/x/R24", b)):  # un provvisorio non ha identificatori
        with pytest.raises(CatalogError):
            catalog.add_alias(name, work, source="test")
    assert len(catalog._query("SELECT * FROM aliases")) == 1


def test_excluded_document_leaves_the_corpus(catalog):
    work_id = add(catalog, DOC_A)
    catalog.add_alias("Rossi_2024_LLM", work_id, source="v36")
    with catalog.transaction():
        catalog._execute("UPDATE documents SET status = 'excluded'")
    assert catalog.get_work(work_id) is None
    assert catalog.work_for_doc(DOC_A) is None
    for name in (work_id, "Rossi_2024_LLM", f"pdf:{DOC_A}"):
        assert catalog.resolve_alias(name) is None


def test_same_document_or_file_twice_is_an_error(catalog):
    add(catalog, DOC_A, "X/uno.pdf")
    for doc_id, path in ((DOC_A, "X/due.pdf"), (DOC_B, "X/uno.pdf"), ("corto", "X/tre.pdf")):
        with pytest.raises(CatalogError):
            add(catalog, doc_id, path)
    with pytest.raises(CatalogError):
        catalog.add_document(DOC_B, files=[], title="T", category="X", source="test")
    assert len(catalog._query("SELECT * FROM documents")) == 1
    assert len(catalog._query("SELECT * FROM works")) == 1


def test_category_history(catalog):
    add(catalog, DOC_A)
    catalog.add_category(DOC_A, "Y", source="user", ts="2026-12-22", reason="spostato")
    assert catalog.category_of(DOC_A) == "Y"
    assert catalog.category_of(DOC_B) is None
    assert len(catalog._query("SELECT * FROM doc_category_history")) == 2
    with pytest.raises(CatalogError):
        catalog.add_category(DOC_B, "Y", source="user")


def test_nested_transaction_that_fails_is_undone_even_if_caught(catalog):
    with catalog.transaction():
        add(catalog, DOC_A, "X/uno.pdf")
        with pytest.raises(CatalogError):
            add(catalog, DOC_B, "Y/due.pdf", "X/uno.pdf")  # il secondo file è già preso
        add(catalog, DOC_C, "X/tre.pdf")
    docs = {r["doc_id"] for r in catalog._query("SELECT doc_id FROM documents")}
    works = {r["work_id"] for r in catalog._query("SELECT work_id FROM works")}
    assert docs == {DOC_A, DOC_C}
    assert works == {f"doc:{DOC_A[:16]}", f"doc:{DOC_C[:16]}"}


def test_failed_outer_transaction_is_undone(catalog):
    with pytest.raises(RuntimeError), catalog.transaction():
        add(catalog, DOC_A)
        raise RuntimeError
    assert catalog.work_for_doc(DOC_A) is None
    add(catalog, DOC_A)  # il catalogo resta usabile


def test_transaction_cancelled_by_a_full_disk_does_not_go_on(catalog):
    """SQLite annulla da solo l'intera transazione: le scritture dopo non devono restare."""
    with pytest.raises(CatalogError, match="annullata"), catalog.transaction():
        add(catalog, DOC_A)
        catalog._execute("PRAGMA max_page_count = 1")  # vale la dimensione attuale
        with pytest.raises(CatalogError, match="full"):
            catalog.log_resolution(source="t", level=NON_RISOLTO, detail={"x": "y" * 10**6})
        add(catalog, DOC_B)
    catalog._execute("PRAGMA max_page_count = 100000")
    assert catalog._query("SELECT * FROM documents") == []
    add(catalog, DOC_A)


def test_interrupt_between_release_and_exit_undoes_everything(catalog):
    with pytest.raises(KeyboardInterrupt), catalog.transaction():
        with catalog.transaction():
            add(catalog, DOC_A)
            catalog._db.execute("RELEASE nested_1")
            raise KeyboardInterrupt
    assert catalog._query("SELECT * FROM documents") == []


def test_migration_can_rebuild_a_table_but_not_leave_orphans(catalog, monkeypatch):
    add(catalog, DOC_A)
    rebuild = ("CREATE TABLE new (doc_id TEXT PRIMARY KEY, work_id TEXT REFERENCES works(work_id))",
               "INSERT INTO new SELECT doc_id, work_id FROM documents", "DROP TABLE documents",
               "ALTER TABLE new RENAME TO documents")
    monkeypatch.setattr("paperhunter.catalog.store.SCHEMA_VERSION", SCHEMA_VERSION + 1)
    monkeypatch.setattr("paperhunter.catalog.store.MIGRATIONS",
                        (*MIGRATIONS, (*rebuild, "UPDATE documents SET work_id = 'arxiv:9'")))
    with pytest.raises(CatalogError, match="orfane"):
        Catalog(catalog.path)
    assert catalog.schema_version == SCHEMA_VERSION
    monkeypatch.setattr("paperhunter.catalog.store.MIGRATIONS", (*MIGRATIONS, rebuild))
    with Catalog(catalog.path) as cat:
        assert len(cat._query("SELECT * FROM documents")) == 1
        with pytest.raises(CatalogError):
            cat._execute("UPDATE documents SET work_id = 'arxiv:9'")


def test_reopen_and_bad_files(tmp_path):
    path = tmp_path / "sub" / "catalog.sqlite"
    with pytest.raises(CatalogError, match="corpus migrate"):
        Catalog(path)
    assert not path.parent.exists()
    with Catalog(path, create=True) as cat:
        add(cat, DOC_A)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with Catalog(path) as cat:
        assert cat.schema_version == SCHEMA_VERSION
        assert cat.work_for_doc(DOC_A)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest  # leggere non cambia il file
    assert [p.name for p in path.parent.iterdir()] == [path.name]  # niente -wal né -journal

    empty = tmp_path / "empty.sqlite"
    empty.touch()
    text = tmp_path / "text.sqlite"
    text.write_text("non e un database, ma e abbastanza lungo " * 50)
    foreign = tmp_path / "foreign.sqlite"
    newer = tmp_path / "newer.sqlite"
    for target, sql in ((foreign, "CREATE TABLE t (x)"), (newer, "PRAGMA user_version = 99")):
        db = sqlite3.connect(target)
        db.execute(sql)
        db.commit()
        db.close()
    long = tmp_path / ("x" * 300)
    for bad, create in ((empty, False), (text, True), (foreign, True), (newer, True),
                        (long, False), (long, True)):
        with pytest.raises(CatalogError):
            Catalog(bad, create=create)


# ============================================================================
# Migrazione dalla v3.6
# ============================================================================

def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture
def v36(tmp_path):
    """File della v3.6 inventati: copie identiche, chiave ambigua, orfani, categoria cambiata."""
    pdf_dir = tmp_path / "pdf"
    files = {
        "Cat1/alpha.pdf": "A", "Cat1/beta_due.pdf": "B", "Cat2/gamma.pdf": "C",
        "Cat2/con\na capo.pdf": "D", "Cat2/copia di alpha.pdf": "A", "sciolto.pdf": "E",
    }
    for name, content in files.items():
        (pdf_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (pdf_dir / name).write_text(content)
    (pdf_dir / "Cat1/note.txt").write_text("non è un PDF")

    def entry(content, key, folder, at="2026-04-20T10:00:00", **extra):
        return {"hash": sha(content), "bibtex_key": key, "category_folder": folder,
                "category": folder, "doi": None, "grobid_status": "success", "ingested_at": at,
                **extra}

    registry = {
        "Cat2/copia di alpha.pdf": entry("A", "Rossi_2024_Alpha", "Cat2", doi="10.1000/alpha"),
        "Vecchia/alpha.pdf": entry("A", None, "Vecchia", at="2026-03-01T10:00:00"),
        "Cat1/beta_due.pdf": entry("B", "Zhu_2025_LLM", "Cat1"),
        "Cat2/gamma.pdf": entry("C", "Zhu_2025_LLM", "Cat2"),
        "Cat2/sparito.pdf": entry("Z", "Nero_2023_Via", "Cat2"),
        "Cat2/rotto.pdf": {"hash": None, "bibtex_key": None},
    }
    bib = {key: f"@article{{{key},\n  title = {{T {{X}}}}\n}}"
           for key in ("Rossi_2024_Alpha", "Zhu_2025_LLM", "Solo_2022_Bib")}
    manifest = {
        key: {"dblp_key": f"conf/x/{key}", "dblp_url": f"https://dblp.org/rec/conf/x/{key}",
              "dblp_title": f"Titolo di {key}", "title_similarity": 1.0, "verified": True,
              "bibtex_sha256": sha(bib.get(key, ""))}
        for key in ("Rossi_2024_Alpha", "Zhu_2025_LLM", "Solo_2021_Manifest")
    }
    paths = {"registry_path": tmp_path / "hash_registry.json",
             "bib_path": tmp_path / "references.bib",
             "manifest_path": tmp_path / "references_dblp_manifest.json"}
    checkpoints = tmp_path / "search_checkpoints"
    checkpoints.mkdir()
    paths["registry_path"].write_text(json.dumps(registry))
    paths["bib_path"].write_text(
        "% Totale entry citable: 3\n\n" + "\n\n".join(bib.values()) + "\n")
    paths["manifest_path"].write_text(json.dumps(manifest))
    return {"pdf_dir": pdf_dir, "category_mapping": {"Cat1": "Categoria uno"},
            "checkpoint_dir": checkpoints, **paths}


def test_migration(v36, tmp_path):
    target = tmp_path / "data" / "catalog.sqlite"
    report = migrate(target, **v36)
    assert vars(report) == {
        "files": 6, "documents": 5, "duplicate_files": 1, "documents_without_entry": 2,
        "candidates": 1, "registry_entries": 6, "invalid_entries": 1, "entries_without_pdf": 1,
        "old_keys": 2, "aliases": 1, "ambiguous_keys": 1, "documents_with_ambiguous_key": 2,
        "manifest_records": 3, "bib_entries": 3, "keys_without_document": 2,
        "manifest_not_in_bib": 1, "manifest_sha_mismatch": 0,
    }
    with Catalog(target) as cat:
        # copie identiche: un documento, canonico il file che la v3.6 ha ingerito
        work = cat.get_work(cat.resolve_alias("Rossi_2024_Alpha"))
        assert work.work_id == f"doc:{sha('A')[:16]}"
        assert (work.level, work.title) == (CANDIDATO, "Titolo di Rossi_2024_Alpha")
        files = cat._query("SELECT path, role FROM document_files WHERE doc_id = ? ORDER BY role",
                           (sha("A"),))
        assert [tuple(r) for r in files] == [("Cat2/copia di alpha.pdf", "canonical"),
                                             ("Cat1/alpha.pdf", "duplicate")]
        history = cat._query("SELECT category, ts FROM doc_category_history WHERE doc_id = ? "
                             "ORDER BY seq", (sha("A"),))
        assert [tuple(r) for r in history] == [("Vecchia", "2026-03-01T10:00:00"),
                                               ("Cat2", "2026-04-20T10:00:00")]
        # chiave di due documenti: separati, nessun alias, il motivo nel registro
        assert cat.resolve_alias("Zhu_2025_LLM") is None
        for content in "BC":
            work = cat.get_work(cat.work_for_doc(sha(content)))
            assert work.level == NON_RISOLTO
            row = cat._query("SELECT * FROM resolution_log WHERE log_id = ?", (work.log_id,))[0]
            assert row["reason"] == ReasonCode.AMBIGUOUS.value
            assert json.loads(row["detail"])["registry"][0]["bibtex_key"] == "Zhu_2025_LLM"
        assert cat.get_work(cat.work_for_doc(sha("B"))).title == "beta due"
        assert cat.get_work(cat.work_for_doc(sha("D"))).title == "con a capo"
        assert cat.category_of(sha("B")) == "Categoria uno"
        assert cat.category_of(sha("E")) == "uncategorized"
        # nulla di ESATTO, nessuna chiave v4, tutto da rifare
        rows = cat._query("SELECT DISTINCT bibtex_key, level = 'ESATTO' AS e FROM works")
        assert [tuple(r) for r in rows] == [(None, 0)]
        assert [r[0] for r in cat._query("SELECT DISTINCT status FROM documents")] == ["pending"]
        # DOI e DBLP della v3.6 sono indizi, non identità
        assert cat.resolve_alias("doi:10.1000/alpha") is None
        assert cat.resolve_alias("dblp:conf/x/Rossi_2024_Alpha") is None
        details = [json.loads(r["detail"]) for r in cat._query("SELECT detail FROM resolution_log")]
        assert "10.1000/alpha" in {e["doi"] for d in details for e in d.get("registry", ())
                                   if "doi" in e}
        assert {d.get("bibtex_key") for d in details if d.get("missing") == "document"} == {
            "Solo_2022_Bib", "Solo_2021_Manifest"}
        assert {d["registry"][0]["path"] for d in details if d.get("missing") == "pdf"} == {
            "Cat2/sparito.pdf", "Cat2/rotto.pdf"}
        rows = cat._query("SELECT doc_id, ts, detail FROM resolution_log ORDER BY log_id")
        dates = {r["doc_id"]: r["ts"] for r in rows if r["doc_id"]}
        assert dates[sha("A")] == dates[sha("Z")] == "2026-04-20T10:00:00"
        alone = {d["bibtex_key"]: (d["in_bib"], list(d["dblp"])) for d in details
                 if d.get("missing") == "document"}
        assert alone == {"Solo_2022_Bib": (True, []),
                         "Solo_2021_Manifest": (False, ["Solo_2021_Manifest"])}


def test_migration_twice_gives_the_same_content(v36, tmp_path):
    first, second = tmp_path / "1.sqlite", tmp_path / "2.sqlite"
    migrate(first, **v36)
    registry = json.loads(v36["registry_path"].read_text())
    v36["registry_path"].write_text(json.dumps(dict(reversed(registry.items()))))
    migrate(second, **v36)
    assert dump(first) == dump(second)


def test_document_with_two_records_is_ambiguous_and_keeps_both_keys(v36, tmp_path):
    registry = json.loads(v36["registry_path"].read_text())
    registry["Vecchia/alpha.pdf"]["bibtex_key"] = "Solo_2021_Manifest"
    v36["registry_path"].write_text(json.dumps(registry))
    assert migrate(tmp_path / "c.sqlite", **v36).candidates == 0
    with Catalog(tmp_path / "c.sqlite") as cat:
        work = cat.get_work(cat.work_for_doc(sha("A")))
        log = cat._query("SELECT * FROM resolution_log WHERE log_id = ?", (work.log_id,))[0]
        assert log["reason"] == ReasonCode.AMBIGUOUS.value
        assert set(json.loads(log["detail"])["dblp"]) == {"Rossi_2024_Alpha", "Solo_2021_Manifest"}
        for key in ("Rossi_2024_Alpha", "Solo_2021_Manifest"):
            assert cat.resolve_alias(key) == work.work_id


def test_key_shared_with_a_document_without_pdf_is_ambiguous(v36, tmp_path):
    (v36["pdf_dir"] / "Cat2/gamma.pdf").unlink()
    report = migrate(tmp_path / "c.sqlite", **v36)
    assert (report.entries_without_pdf, report.old_keys) == (2, 2)
    assert (report.ambiguous_keys, report.documents_with_ambiguous_key) == (1, 1)
    with Catalog(tmp_path / "c.sqlite") as cat:
        assert cat.resolve_alias("Zhu_2025_LLM") is None
        work = cat.get_work(cat.work_for_doc(sha("B")))
        assert (work.level, work.title) == (NON_RISOLTO, "beta due")


def test_moved_file_has_the_category_of_its_folder_today(v36, tmp_path):
    (v36["pdf_dir"] / "Cat3").mkdir()
    (v36["pdf_dir"] / "Cat2/gamma.pdf").rename(v36["pdf_dir"] / "Cat3/gamma.pdf")
    migrate(tmp_path / "c.sqlite", **v36)
    with Catalog(tmp_path / "c.sqlite") as cat:
        assert cat.category_of(sha("C")) == "Cat3"


def test_order_of_the_log_does_not_depend_on_the_hash_seed(v36, tmp_path):
    more = "".join(f"@misc{{K{i},\n}}\n" for i in range(9))
    v36["bib_path"].write_text(v36["bib_path"].read_text().replace(": 3", ": 12") + more)
    migrate(tmp_path / "c.sqlite", **v36)
    with Catalog(tmp_path / "c.sqlite") as cat:
        details = [json.loads(r[0]) for r in cat._query(
            "SELECT detail FROM resolution_log ORDER BY log_id")]
    found = [d["bibtex_key"] for d in details if d.get("missing") == "document"]
    assert found == sorted(found) and len(found) == 11


def test_target_and_swap_are_safe(v36, tmp_path, monkeypatch):
    target = tmp_path / "data" / "catalog.sqlite"

    def full(*_args):
        raise OSError("disco pieno")

    with monkeypatch.context() as m:
        m.setattr("paperhunter.catalog.migrate_v36.os.replace", full)
        with pytest.raises(CatalogError, match="disco pieno"):
            migrate(target, **v36)
    assert list(target.parent.iterdir()) == []
    target.write_text("catalogo di prima")
    with pytest.raises(CatalogError, match="esiste già"):
        migrate(target, **v36)
    assert target.read_text() == "catalogo di prima"
    # il journal di un catalogo spostato rovinerebbe quello nuovo
    target.rename(target.with_name("catalog.sqlite-journal"))
    with pytest.raises(CatalogError, match="journal"):
        migrate(target, **v36)
    assert not target.exists()


def test_record_not_verified_or_changed_is_not_hidden(v36, tmp_path):
    manifest = json.loads(v36["manifest_path"].read_text())
    manifest["Rossi_2024_Alpha"].update(verified=False, bibtex_sha256="0" * 64)
    v36["manifest_path"].write_text(json.dumps(manifest))
    report = migrate(tmp_path / "c.sqlite", **v36)
    assert (report.candidates, report.manifest_sha_mismatch) == (0, 1)


def test_bib_that_declares_no_entries_is_valid(v36, tmp_path):
    v36["bib_path"].write_text("% Totale entry citable: 0\n\n")
    assert migrate(tmp_path / "c.sqlite", **v36).bib_entries == 0


def _break(v36, what):
    if what == "registro corrotto":
        v36["registry_path"].write_text("{")
    elif what == "registro non oggetto":
        v36["registry_path"].write_text("[]")
    elif what == "manifest":
        v36["manifest_path"].write_text('{"K": 1}')
    elif what == "nessun PDF":
        v36["pdf_dir"] = v36["pdf_dir"].parent / "vuota"
        v36["pdf_dir"].mkdir()
    elif what == "bib":
        v36["bib_path"].write_bytes(b"@article{k, title={\xff}}")
    elif what == "bib vuoto":
        v36["bib_path"].write_text("")
    elif what == "bib troncato":
        v36["bib_path"].write_text(v36["bib_path"].read_text()[:-20])
    elif what == "bib troncato tra due voci":
        text = v36["bib_path"].read_text()
        v36["bib_path"].write_text(text[:text.rindex("@")])
    elif what == "bib troncato senza intestazione":
        v36["bib_path"].write_text(v36["bib_path"].read_text().split("\n", 1)[1][:-20])


@pytest.mark.parametrize("what", [
    "registro corrotto", "registro non oggetto", "manifest", "nessun PDF", "bib", "bib vuoto",
    "bib troncato", "bib troncato tra due voci", "bib troncato senza intestazione",
])
def test_invalid_input_stops_without_leaving_files(v36, tmp_path, what):
    _break(v36, what)
    target = tmp_path / "data" / "catalog.sqlite"
    with pytest.raises(CatalogError):
        migrate(target, **v36)
    assert not target.parent.exists() or not list(target.parent.iterdir())


def test_unreadable_pdf_stops_the_migration(v36, tmp_path, monkeypatch):
    def denied(path):
        raise PermissionError(f"negato: {path}")

    monkeypatch.setattr("paperhunter.catalog.documents.doc_id_of", denied)
    with pytest.raises(CatalogError, match="negato"):
        migrate(tmp_path / "c.sqlite", **v36)


@pytest.mark.skipif(os.geteuid() == 0, reason="root legge tutto")
def test_unreadable_folder_stops_the_migration(v36, tmp_path):
    folder = v36["pdf_dir"] / "Cat2"
    folder.chmod(0)
    try:
        with pytest.raises(CatalogError, match="non leggibile"):
            migrate(tmp_path / "c.sqlite", **v36)
    finally:
        folder.chmod(0o755)


def test_failure_while_writing_leaves_nothing_and_a_leftover_is_replaced(
    v36, tmp_path, monkeypatch
):
    target = tmp_path / "data" / "catalog.sqlite"
    target.parent.mkdir()
    (target.parent / "catalog.sqlite.partial").write_text("resto di un giro interrotto")
    original = Catalog.add_alias

    def broken(self, *args, **kwargs):
        raise CatalogError("guasto")

    monkeypatch.setattr(Catalog, "add_alias", broken)
    with pytest.raises(CatalogError, match="guasto"):
        migrate(target, **v36)
    assert list(target.parent.iterdir()) == []
    (target.parent / "catalog.sqlite.partial").write_text("resto di un giro interrotto")
    monkeypatch.setattr(Catalog, "add_alias", original)
    migrate(target, **v36)
    assert [p.name for p in target.parent.iterdir()] == ["catalog.sqlite"]


def test_missing_inputs_are_named(v36, tmp_path):
    with pytest.raises(ConfigError, match="assente"):
        migrate(tmp_path / "c.sqlite", **{**v36, "pdf_dir": tmp_path / "assente"})
    with pytest.raises(ConfigError, match="altrove"):
        migrate(tmp_path / "c.sqlite", **{**v36, "checkpoint_dir": tmp_path / "altrove"})
    v36["bib_path"].unlink()
    v36["manifest_path"].unlink()
    with pytest.raises(ConfigError, match=r"references\.bib.*references_dblp_manifest\.json"):
        migrate(tmp_path / "c.sqlite", **v36)


# ============================================================================
# CLI
# ============================================================================

@pytest.fixture
def cli_v36(v36, tmp_path, monkeypatch):
    s = cfg.settings
    output = tmp_path / "output"
    output.mkdir()
    for name in ("bib_path", "manifest_path"):
        v36[name].rename(output / v36[name].name)
    monkeypatch.setattr(s.output, "base_dir", str(output))
    monkeypatch.setattr(s.ingestion, "pdf_base_dir", str(v36["pdf_dir"]))
    monkeypatch.setattr(s.ingestion, "category_mapping", v36["category_mapping"])
    monkeypatch.setattr(s.ingestion, "hash_registry_path", str(v36["registry_path"]))
    monkeypatch.setattr(s.catalog, "path", str(tmp_path / "data" / "catalog.sqlite"))
    monkeypatch.setattr(s.search, "checkpoint_dir", str(v36["checkpoint_dir"]))
    return tmp_path


def run_cli(monkeypatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["paperhunter", *argv])
    with pytest.raises(SystemExit) as exc:
        cli.run()
    return exc.value.code


def test_cli_migrate_prints_only_counts_and_records_its_inputs(cli_v36, monkeypatch, capsys):
    assert run_cli(monkeypatch, "--run-id", "m", "corpus", "migrate") == 0
    out = capsys.readouterr().out
    counts = {" ".join(line.split()[:-1]): line.split()[-1] for line in out.splitlines()}
    assert (counts["File PDF"], counts["Documenti (contenuti distinti)"],
            counts["File doppi (copie identiche)"],
            counts["Vecchie chiavi di più documenti"]) == ("6", "5", "1", "1")
    with Catalog(cli_v36 / "data" / "catalog.sqlite") as cat:
        assert cat.category_of(sha("B")) == "Categoria uno"
    for private in ("Rossi", "Zhu", "Titolo di", "alpha", "gamma"):
        assert private not in out
    manifest = json.loads((cli_v36 / "output" / "runs" / "m" / "manifest.json").read_text())
    assert set(manifest["starts"][-1]["inputs"]) == {
        "v36_registry", "v36_bib", "v36_manifest"}
    target = cli_v36 / "data" / "catalog.sqlite"
    before = target.read_bytes()
    assert run_cli(monkeypatch, "corpus", "migrate") == 1  # non sovrascrive
    assert target.read_bytes() == before


def test_cli_migrate_from_a_folder(cli_v36, monkeypatch):
    """I file di un run fatto altrove, senza toccare quelli della config."""
    folder = cli_v36 / "v36_altrove"
    folder.mkdir()
    registry = Path(cfg.settings.ingestion.hash_registry_path)
    names = ("references.bib", "references_dblp_manifest.json")
    for path in (registry, *(cli_v36 / "output" / name for name in names)):
        path.rename(folder / path.name)
    assert run_cli(monkeypatch, "corpus", "migrate") == 2
    assert run_cli(monkeypatch, "corpus", "migrate", "--from", str(folder)) == 0
    with Catalog(cfg.settings.catalog.path) as cat:
        assert cat.resolve_alias("Rossi_2024_Alpha") == f"doc:{sha('A')[:16]}"


def test_cli_exit_codes(cli_v36, monkeypatch):
    registry = Path(cfg.settings.ingestion.hash_registry_path)
    assert run_cli(monkeypatch, "corpus") == 2
    content = registry.read_text()
    registry.write_text("{")
    assert run_cli(monkeypatch, "corpus", "migrate") == 4
    registry.unlink()
    assert run_cli(monkeypatch, "corpus", "migrate") == 2
    registry.write_text(content)
    assert run_cli(monkeypatch, "corpus", "migrate") == 0
