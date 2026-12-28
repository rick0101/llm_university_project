"""Registro di acquisizione, comandi ``corpus``, release e BibTeX canonico.

Solo dati sintetici: titoli, ricerche e identificatori sono inventati.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path

import pytest

import paperhunter.config as cfg
from paperhunter.catalog import Catalog
from paperhunter.catalog import acquisition as acq
from paperhunter.catalog.bib_file import load_master_bib
from paperhunter.catalog.bibtex import canonicalize, parse_entry
from paperhunter.catalog.migrate_v36 import migrate
from paperhunter.catalog.release import release
from paperhunter.catalog.schema import MIGRATIONS
from paperhunter.errors import CatalogError, LLMUnavailable
from paperhunter.models import CorpusRelease, DownloadResult, Paper
from paperhunter.search import screening
from paperhunter.search.download import Downloader
from tests import search_fakes
from tests.test_catalog import (  # noqa: F401  (v36 e cli_v36 sono fixture)
    add,
    catalog,
    cli_v36,
    dump,
    exact,
    run_cli,
    sha,
    v36,
)

CRITERIA = "Solo attacchi.\n  Niente difese."


def paper(title: str, **kwargs) -> Paper:
    slug = hashlib.sha256(title.encode()).hexdigest()[:8]
    return Paper(title=title, url=f"https://example.org/{slug}", abstract="x", **kwargs)


def checkpoint(folder: Path, output_dir: str, results: list[tuple[Paper, str, dict]], *,
               keywords: str = "prompt injection", created: str = "2026-04-20T10:00:00.123456",
               phase: str = "complete", **params) -> dict:
    """Un checkpoint come li scriveva ``search`` prima della v4: (paper, stato, altri campi)."""
    params = {"keywords": keywords, "criteria": CRITERIA, "max_results": 20,
              "output_dir": output_dir, "date_from": None, "date_to": None, **params}
    papers = [{
        "index": n, **p.model_dump(mode="json", include={
            "title", "authors", "abstract", "url", "arxiv_id", "doi", "source", "published_date"}),
        "pdf_url": None, "github_url": None, "categories": [], "citations": None, "status": status,
        "relevance_reasoning": None, "relevance_confidence": None, "download_path": None,
        "download_error": None, **extra} for n, (p, status, extra) in enumerate(results)]
    search_id = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]
    data = {"search_id": search_id, "params": params, "created_at": created, "updated_at": created,
            "phase": phase, "papers": papers, "search_meta": {
                "total_found": len(papers) + 1, "sources_queried": ["ArXiv", "HF"],
                "errors": ["HF: giù"], "source_counts": {"arxiv": len(papers)}}}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{search_id}.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return data


def report(folder: Path, data: dict, at: str) -> Path:
    """Il report che ``search`` scriveva da quel checkpoint prima della v4, a quell'ora."""
    params, meta, rule = data["params"], data["search_meta"], "=" * 70
    kept = [(n, p) for n, p in enumerate(data["papers"], 1) if p["status"] in (
        "relevant", "downloaded", "download_failed", "dedup_skipped")]
    tried = [p for _, p in kept if p["status"] != "relevant"]
    rejected = [p for p in data["papers"] if p["status"] not in (
        "relevant", "downloaded", "download_failed", "dedup_skipped")]
    failed = sum(p["status"] == "download_failed" for p in tried)

    def section(title: str) -> list[str]:
        return ["", rule, f"  {title}", rule]

    def value(name: str, said: object) -> str:
        return f"  {name + ':':<35} {said}"

    lines = [rule, "  PAPERHUNTER — SESSION REPORT", *section("1. SESSION METADATA")[1:],
             value("Timestamp", datetime.fromisoformat(at)), value("Platform", "macOS"),
             *section("2. SEARCH PARAMETERS"), value("Keywords", params["keywords"]),
             value("Max results per source", params["max_results"]),
             value("ArXiv categories", "cs.CR"), *section("3. LLM FILTERING CONFIGURATION"),
             value("LLM provider", "openrouter"), value("LLM model", "acme/giudice"), "",
             "  Filtering criteria (prompt):", "  " + "-" * 66,
             *(f"    {line}" for line in params["criteria"].splitlines()), "  " + "-" * 66,
             *section("4. SOURCES QUERIED"), *(f"    • {name}" for name in meta["sources_queried"]),
             "", "  Errors during search:", *(f"    ⚠  {error}" for error in meta["errors"]),
             *section("5. STATISTICS"), value("Total papers found", meta["total_found"]),
             value("Papers judged relevant", len(kept)),
             value("Papers judged NOT relevant", len(rejected)),
             value("Papers downloaded OK", len(tried) - failed),
             value("Papers download FAILED", failed), "", "  Papers found per source:",
             f"    {'arxiv':<25} {len(data['papers'])}", *section("6. RELEVANT PAPERS (DETAIL)")]
    for n, p in kept:
        lines += ["", f"  [{n}] {p['title']}", f"      Source:       {p['source']}",
                  f"      URL:          {p['url']}"]
        lines += [f"      {name + ':':<13} {said}" for name, said in (
            ("Published", (p["published_date"] or "")[:10]), ("ArXiv ID", p["arxiv_id"]),
            ("DOI", p["doi"]), ("Confidence", f"{p['relevance_confidence'] or 0:.2f}"),
            ("Reasoning", p["relevance_reasoning"] or "N/A")) if said]
    lines += section("7. DOWNLOAD RESULTS") if tried else []
    for p in tried:
        bad = p["status"] == "download_failed"
        lines += ["", f"  [{'FAILED' if bad else 'OK'}] {p['title']}",
                  f"      Source:  {p['source']}", f"      URL:     {p['url']}"]
        lines += [f"      Error:   {p['download_error']}"] if bad else [
            f"      File:    {p['download_path']}",
            f"      Method:  {'direct' if p['status'] == 'downloaded' else 'dedup'}"]
    lines += section("8. NON-RELEVANT PAPERS (SUMMARY)") if rejected else []
    for n, p in enumerate(rejected, 1):
        lines += [f"  [{n}] {p['title']}", f"      Source:     {p['source']}",
                  f"      URL:        {p['url']}",
                  f"      Reasoning:  {(p['relevance_reasoning'] or 'N/A')[:200]}", ""]
    lines += ["", rule, "  END OF REPORT", rule, ""]
    path = folder / f"report_prova_{datetime.fromisoformat(at):%Y%m%d_%H%M%S}.txt"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


JUDGED = {"relevance_reasoning": "pertinente\nsu due righe", "relevance_confidence": 0.9}


def every_status(pdf_dir: Path) -> list[tuple[Paper, str, dict]]:
    """Tutti gli stati, sui file della fixture ``v36``."""
    return [
        (paper("Alpha", arxiv_id="2401.00001v2", published_date=datetime(2024, 1, 2)),
         "downloaded", {**JUDGED, "download_path": str(pdf_dir / "Cat1/alpha.pdf")}),
        # spostato dopo il download: si ritrova dal nome
        (paper("Beta: due"), "downloaded",
         {**JUDGED, "download_path": str(pdf_dir / "Vecchia" / "Beta_due.pdf")}),
        # recuperato a mano dopo il fallimento
        (paper("Gamma", doi="10.1000/gamma"), "download_failed",
         {**JUDGED, "download_error": "HTTP 403"}),
        (paper("Con\na capo"), "dedup_skipped", JUDGED),
        (paper("Mai scaricato"), "download_failed", {**JUDGED, "download_error": "timeout"}),
        (paper("Fuori tema"), "not_relevant", {**JUDGED, "relevance_confidence": 0.2}),
        (paper("Illeggibile"), "filter_error",
         {"relevance_reasoning": "Analysis failed: x", "relevance_confidence": 0.0}),
        (paper("In attesa"), "pending", {}),
        (paper("  AL-PHA "), "relevant", JUDGED),
    ]


def rows(path: Path, sql: str) -> list[tuple]:
    db = sqlite3.connect(path)
    try:
        return db.execute(sql).fetchall()
    finally:
        db.close()


# ============================================================================
# Migrazione: checkpoint e report
# ============================================================================

def test_migration_imports_sessions_records_and_marks_the_trials(v36, tmp_path):
    pdf_dir = v36["pdf_dir"]
    checkpoint(v36["checkpoint_dir"], str(pdf_dir), every_status(pdf_dir))
    checkpoint(v36["checkpoint_dir"], str(tmp_path / "prova"),
               [(paper("Alpha"), "downloaded",
                 {**JUDGED, "download_path": str(tmp_path / "prova" / "alpha.pdf")})])
    target = tmp_path / "c.sqlite"
    migrate(target, **v36)

    assert rows(target, "SELECT origin, in_corpus, started_at, phase, keywords, criteria, "
                        "max_results, total_found, sources_json, errors_json, screening_model "
                        "FROM search_sessions ORDER BY in_corpus DESC") == [
        ("checkpoint", flag, "2026-04-20T10:00:00", "complete", "prompt injection", CRITERIA, 20,
         total, '["ArXiv", "HF"]', '["HF: giù"]', None) for flag, total in ((1, 10), (0, 2))]
    got = rows(target, "SELECT title, decision, download, doc_id, error FROM search_records "
                       "JOIN search_sessions USING (session_id) WHERE in_corpus = 1 ORDER BY idx")
    assert got == [
        ("Alpha", "relevant", "downloaded", sha("A"), None),
        ("Beta: due", "relevant", "downloaded", sha("B"), None),
        ("Gamma", "relevant", "failed", sha("C"), "HTTP 403"),
        ("Con\na capo", "relevant", "duplicate", sha("D"), None),
        ("Mai scaricato", "relevant", "failed", None, "timeout"),
        ("Fuori tema", "not_relevant", None, None, None),
        ("Illeggibile", "error", None, None, None),
        ("In attesa", "pending", None, None, None),
        ("  AL-PHA ", "relevant", None, None, None),
    ]
    assert rows(target, "SELECT doc_id FROM search_records JOIN search_sessions "
                        "USING (session_id) WHERE in_corpus = 0") == [(None,)]
    with Catalog(target) as cat:
        vias = {doc: a.via for doc, a in acq.acquisitions(cat).items()}
        assert vias == {sha("A"): "search", sha("B"): "search", sha("C"): "recovered",
                        sha("D"): "unknown", sha("E"): "unknown"}
        assert vars(acq.summary(cat)) == {
            "sessions": 1, "external_sessions": 1, "records": 9, "titles": 8,
            "accepted_titles": 5, "set_aside_titles": 0, "downloaded_records": 2,
            "failed_records": 2,
            "duplicate_records": 1, "documents_from_search": 2, "documents_from_lists": 0,
            "documents_manual": 0,
            "documents_recovered": 1, "documents_untraced": 2,
        }


def _without_origin(session: acq.SearchSession) -> tuple:
    """Ciò che checkpoint e report della stessa ricerca devono dire uguale."""
    return (session.identity, session.total_found, session.sources, session.errors,
            sorted((r.title, r.decision, r.download or "", r.url, r.arxiv_id or "", r.doi or "",
                    r.published or "", r.reason, r.error or "", r.path or "")
                   for r in session.records))


def test_report_says_the_same_as_its_checkpoint(tmp_path):
    results = [r for r in every_status(tmp_path) if r[1] not in ("pending", "relevant")]
    results[0][2]["download_path"] = str(tmp_path / "Con\na capo.pdf")
    results.append((paper("[OK] Un titolo\n      che continua\n\ne riprende"), "download_failed",
                    {**JUDGED, "download_error": "Call log:\n  - navigating\n" + "=" * 70}))
    data = checkpoint(tmp_path / "ckpt", str(tmp_path), results)
    path = report(tmp_path, data, "2026-04-20T11:00:00")
    read = acq.session_from_report(path)
    assert _without_origin(read) == _without_origin(acq.session_from_checkpoint(data))
    assert (read.origin, read.started_at) == ("report", "2026-04-20T11:00:00")
    assert read.screening_model == "acme/giudice"
    text = path.read_text()
    path.write_text(text)
    assert acq.session_from_report(path).session_id == read.session_id


def test_report_without_downloads_or_rejected(tmp_path):
    data = checkpoint(tmp_path / "ckpt", str(tmp_path), [(paper("Solo"), "relevant", JUDGED)])
    read = acq.session_from_report(report(tmp_path, data, "2026-04-20T11:00:00"))
    assert [(r.title, r.decision, r.download) for r in read.records] == [("Solo", "relevant", None)]


def test_only_reports_of_searches_without_a_checkpoint_are_imported(v36, tmp_path):
    pdf_dir, ckpts = v36["pdf_dir"], v36["checkpoint_dir"]
    data = checkpoint(ckpts, str(pdf_dir), [(paper("Alpha"), "downloaded",
                      {**JUDGED, "download_path": str(pdf_dir / "Cat1/alpha.pdf")})])
    report(pdf_dir / "Cat1", data, "2026-04-20T10:30:00")
    report(pdf_dir / "Cat1", data, "2026-03-19T09:00:00")  # una prima volta
    other = checkpoint(tmp_path / "persi", str(pdf_dir), [(paper("sciolto"), "downloaded",
                       {**JUDGED, "download_path": str(pdf_dir / "Cat9" / "sciolto.pdf")})],
                       keywords="altro")
    report(pdf_dir / "Cat2", other, "2026-03-19T10:00:00")
    migrate(tmp_path / "c.sqlite", **v36)
    assert rows(tmp_path / "c.sqlite", "SELECT origin, started_at, in_corpus FROM search_sessions "
                                       "ORDER BY started_at") == [
        ("report", "2026-03-19T09:00:00", 1), ("report", "2026-03-19T10:00:00", 1),
        ("checkpoint", "2026-04-20T10:00:00", 1)]
    with Catalog(tmp_path / "c.sqlite") as cat:
        found = acq.acquisitions(cat)
        assert (found[sha("A")].ts, found[sha("E")].via) == ("2026-03-19T09:00:00", "search")
    # stessi file → stesso contenuto
    migrate(tmp_path / "d.sqlite", **v36)
    assert dump(tmp_path / "c.sqlite") == dump(tmp_path / "d.sqlite")


def sessions(v36, target: Path) -> list[tuple]:
    migrate(target, **v36)
    return rows(target, "SELECT origin, in_corpus FROM search_sessions ORDER BY started_at")


@pytest.mark.parametrize("change", [
    {"criteria": "Altri criteri."}, {"max_results": 50}, {"keywords": "altro"}])
def test_report_with_other_parameters_is_another_search(v36, tmp_path, change):
    pdf_dir, ckpts = v36["pdf_dir"], v36["checkpoint_dir"]
    results = [(paper("Alpha"), "not_relevant", JUDGED)]
    checkpoint(ckpts, str(pdf_dir), results)
    lost = checkpoint(tmp_path / "persi", str(pdf_dir), results, **change)
    report(pdf_dir / "Cat1", lost, "2026-04-21T10:00:00")
    assert sessions(v36, tmp_path / "c.sqlite") == [("checkpoint", 1), ("report", 1)]


def test_searches_that_differ_only_in_the_dates(v36, tmp_path):
    """Il report non ha le date: si riconoscono dai titoli, e da quando sono state fatte."""
    pdf_dir, ckpts = v36["pdf_dir"], v36["checkpoint_dir"]
    one, two = ([(paper(title), "not_relevant", JUDGED)] for title in ("Uno", "Due"))
    first = checkpoint(ckpts, str(pdf_dir), one, date_from="2025-01")
    lost = checkpoint(tmp_path / "persi", str(pdf_dir), two, date_from="2025-07")
    report(pdf_dir / "Cat1", first, "2026-04-20T10:30:00")
    report(pdf_dir / "Cat1", lost, "2026-04-21T10:00:00")
    assert sessions(v36, tmp_path / "c.sqlite") == [("checkpoint", 1), ("report", 1)]
    # Stessi titoli, un mese dopo: il report della prima è della prima, qualunque sia l'ordine.
    for month in ("2025-02", "2025-03", "2025-04"):
        checkpoint(ckpts, str(pdf_dir), one, date_from=month, created="2026-05-20T10:00:00")
    assert sessions(v36, tmp_path / "d.sqlite") == [
        ("checkpoint", 1), ("report", 1), *[("checkpoint", 1)] * 3]


def test_a_trial_does_not_hide_the_report_of_the_real_search(v36, tmp_path):
    pdf_dir, ckpts = v36["pdf_dir"], v36["checkpoint_dir"]
    results = [(paper("Uno"), "not_relevant", JUDGED)]
    checkpoint(ckpts, str(tmp_path / "prova"), results)
    lost = checkpoint(tmp_path / "persi", str(pdf_dir), results)
    report(pdf_dir / "Cat1", lost, "2026-04-21T10:00:00")
    assert sessions(v36, tmp_path / "c.sqlite") == [("checkpoint", 0), ("report", 1)]


def test_keywords_on_two_lines_are_one_search(v36, tmp_path):
    pdf_dir, ckpts = v36["pdf_dir"], v36["checkpoint_dir"]
    data = checkpoint(ckpts, str(pdf_dir), [(paper("Uno"), "not_relevant", JUDGED)],
                      keywords='"prompt injection" OR\n  jailbreak')
    report(pdf_dir / "Cat1", data, "2026-04-20T10:30:00")
    assert sessions(v36, tmp_path / "c.sqlite") == [("checkpoint", 1)]


def test_report_with_only_the_first_downloads(tmp_path):
    """Download interrotto e ricerca chiusa con ``--no-download``."""
    data = checkpoint(tmp_path / "ckpt", str(tmp_path), [
        (paper("Uno"), "download_failed", {**JUDGED, "download_error": "x"}),
        (paper("Due"), "relevant", JUDGED)])
    read = acq.session_from_report(report(tmp_path, data, "2026-04-20T11:00:00"))
    assert [(r.title, r.download) for r in read.records] == [("Uno", "failed"), ("Due", None)]


@pytest.mark.parametrize("old,new", [
    ("Papers judged NOT relevant:         1", "Papers judged NOT relevant:         2"),
    ("Papers downloaded OK:", "Paper scaricati:"),
    ("  [FAILED] Gamma", "  [FAILED] Gamma ray"),
    ("  7. DOWNLOAD", "  9. DOWNLOAD"),
    ("  Filtering criteria (prompt):\n  ---", "  Filtering criteria (prompt):\n  --"),
    ("Timestamp:                          2026", "Timestamp:                          x"),
])
def test_altered_report_is_an_error(tmp_path, old, new):
    results = [r for r in every_status(tmp_path) if r[1] not in ("pending", "relevant")]
    results = [r for r in results if r[1] != "filter_error"]
    data = checkpoint(tmp_path / "ckpt", str(tmp_path), results)
    path = report(tmp_path, data, "2026-04-20T11:00:00")
    text = path.read_text()
    assert text.count(old) == 1
    path.write_text(text.replace(old, new))
    with pytest.raises(CatalogError, match="report_"):
        acq.session_from_report(path)


@pytest.mark.parametrize("change", [
    lambda d: d["papers"][0].update(status="boh"),
    lambda d: d["papers"][0].pop("title"),
    lambda d: d.pop("params"),
    lambda d: d.update(created_at="ieri"),
    lambda d: d.update(papers=None),
])
def test_invalid_checkpoint_stops_the_migration(v36, tmp_path, change):
    data = checkpoint(v36["checkpoint_dir"], str(v36["pdf_dir"]), [(paper("A"), "relevant", {})])
    change(data)
    path = next(v36["checkpoint_dir"].glob("*.json"))
    path.write_text(json.dumps(data))
    with pytest.raises(CatalogError):
        migrate(tmp_path / "c.sqlite", **v36)
    path.write_text("{")
    with pytest.raises(CatalogError, match="non leggibile"):
        migrate(tmp_path / "c.sqlite", **v36)
    assert not (tmp_path / "c.sqlite").exists()


# ============================================================================
# Scrittura di una sessione
# ============================================================================

def test_recording_again_updates_and_keeps_known_documents(catalog, tmp_path):
    pdf_dir = tmp_path / "pdf"
    pdf_dir.mkdir()
    file = pdf_dir / "Nuovo.pdf"
    file.write_text("N")
    results = [(paper("Nuovo"), "downloaded", {**JUDGED, "download_path": str(file)}),
               (paper("Dopo"), "pending", {})]
    data = checkpoint(tmp_path / "ckpt", str(pdf_dir), results, phase="filtering")
    acq.record_session(catalog, acq.session_from_checkpoint(data), pdf_dir)
    file.unlink()  # l'ingest o una pulizia può averlo tolto
    data["papers"][1]["status"] = "not_relevant"
    data["phase"] = "complete"
    for _ in range(2):
        acq.record_session(catalog, acq.session_from_checkpoint(data), pdf_dir)
    assert [tuple(r) for r in catalog._query(
        "SELECT title, decision, doc_id FROM search_records ORDER BY idx")] == [
        ("Nuovo", "relevant", sha("N")), ("Dopo", "not_relevant", None)]
    assert [tuple(r) for r in catalog._query("SELECT phase FROM search_sessions")] == [
        ("complete",)]


def test_session_fields_and_a_new_run_is_another_session(catalog, tmp_path):
    for created in ("2026-04-20T10:00:00", "2026-05-20T10:00:00"):
        data = checkpoint(tmp_path / created[:10], str(tmp_path), [], created=created,
                          date_from="2025-10", date_to="2026-03")
        acq.record_session(catalog, acq.session_from_checkpoint(data), tmp_path)
    assert [tuple(r) for r in catalog._query(
        "SELECT started_at, date_from, date_to FROM search_sessions ORDER BY started_at")] == [
        ("2026-04-20T10:00:00", "2025-10", "2026-03"),
        ("2026-05-20T10:00:00", "2025-10", "2026-03")]


def test_failed_recording_keeps_the_previous_one(catalog, tmp_path):
    data = checkpoint(tmp_path / "ckpt", str(tmp_path), [(paper("Uno"), "relevant", JUDGED)])
    acq.record_session(catalog, acq.session_from_checkpoint(data), tmp_path)
    data["papers"][0]["title"] = None
    with pytest.raises(CatalogError):
        acq.record_session(catalog, acq.session_from_checkpoint(data), tmp_path)
    assert [r["title"] for r in catalog._query("SELECT title FROM search_records")] == ["Uno"]


def test_first_trace_wins_and_a_title_accepted_once_counts(catalog, tmp_path):
    add(catalog, "a" * 64, "X/Alpha.pdf")
    add(catalog, "b" * 64, "X/Beta.pdf")
    for doc_id in ("a" * 64, "b" * 64):
        acq.add_event(catalog, "manual", doc_id, reason="x", ts="2026-12-22T10:00:00+00:00")
    data = checkpoint(tmp_path / "ckpt", str(tmp_path), [
        (paper("Alpha", doi="10.1000/alpha"), "download_failed", JUDGED),
        (paper("Beta"), "downloaded", JUDGED), (paper("BETA."), "not_relevant", JUDGED)])
    acq.record_session(catalog, acq.session_from_checkpoint(data), tmp_path)
    found = acq.acquisitions(catalog)
    manual = found["a" * 64]
    assert (manual.via, manual.ts) == ("manual", "2026-12-22T10:00:00+00:00")
    assert manual.record["doi"] == "10.1000/alpha"  # la ricerca l'aveva trovato
    assert (found["b" * 64].via, found["b" * 64].ts) == ("search", "2026-04-20T10:00:00")
    counts = acq.summary(catalog)
    assert (counts.titles, counts.accepted_titles) == (2, 2)


def test_who_was_set_aside(catalog, tmp_path):
    """Chi non si è voluto si conta, se un'altra ricerca non l'ha voluto; chi è rimasto senza una
    prova in una ricerca interrotta non l'ha messo da parte nessuno."""
    for number, papers in enumerate((
            [("Alpha", "reserve"), ("Beta", "reserve"), ("Gamma", "relevant"),
             ("Delta", "downloaded")], [("ALPHA.", "download_failed"), ("Beta", "reserve")])):
        data = checkpoint(tmp_path / f"{number}", str(tmp_path), [
            (paper(title), status, JUDGED) for title, status in papers])
        acq.record_session(catalog, acq.session_from_checkpoint(
            data | {"search_id": f"s{number}"}), tmp_path)
    counts = acq.summary(catalog)
    assert (counts.accepted_titles, counts.set_aside_titles) == (4, 1)


@pytest.mark.parametrize("file,title,linked", [
    ("大语言模型安全综述.pdf", "越狱攻击研究", False),
    ("Безопасность_LLM.pdf", "Атаки на LLM", False),
    ("Атаки_на_LLM.pdf", "Атаки на: LLM?", True),
    ("E\u0301tude.pdf", "Étude", True),  # nome del file con l'accento scomposto
])
def test_names_in_any_alphabet(catalog, tmp_path, file, title, linked):
    add(catalog, "a" * 64, f"X/{file}")
    data = checkpoint(tmp_path / "ckpt", str(tmp_path), [(paper(title), "download_failed", JUDGED)])
    acq.record_session(catalog, acq.session_from_checkpoint(data), tmp_path)
    assert acq.acquisitions(catalog)["a" * 64].via == ("recovered" if linked else "unknown")


def test_same_name_for_two_documents_links_none(catalog, tmp_path):
    add(catalog, "a" * 64, "Uno/Stesso nome.pdf")
    add(catalog, "b" * 64, "Due/stesso_nome.pdf")
    data = checkpoint(tmp_path / "ckpt", str(tmp_path / "pdf"),
                      [(paper("Stesso nome"), "download_failed", JUDGED)])
    acq.record_session(catalog, acq.session_from_checkpoint(data), tmp_path / "pdf")
    assert catalog._query("SELECT doc_id FROM search_records")[0]["doc_id"] is None


def test_events_need_a_reason_and_are_append_only(catalog):
    add(catalog, "a" * 64)
    acq.add_event(catalog, "removed", "a" * 64, reason=" doppione ", ts="2026-12-22")
    assert [tuple(r)[1:] for r in catalog._query("SELECT * FROM acquisition_events")] == [
        ("2026-12-22", "removed", "a" * 64, "doppione")]
    for kind, doc_id, reason in (("removed", "a" * 64, " "), ("auto", "a" * 64, "x"),
                                 ("manual", "f" * 64, "x")):
        with pytest.raises(CatalogError):
            acq.add_event(catalog, kind, doc_id, reason=reason)
    for sql in ("UPDATE acquisition_events SET reason = 'x'", "DELETE FROM acquisition_events"):
        with pytest.raises(CatalogError, match="solo in aggiunta"):
            catalog._execute(sql)


def test_published_schema_does_not_change():
    """Un catalogo già creato non rilegge le migrazioni vecchie: si cambia solo con una nuova."""
    assert [hashlib.sha256("\n".join(m).encode()).hexdigest()[:16] for m in MIGRATIONS] == [
        "39bc499d0b6b4b2e", "c6c152d17d514a11", "fe2cf888bb8f3ff9", "9af6781dfb86e42c",
        "f1f1d8f2155e3272", "dc1289117a0d85b8", "a4062bcb00cda4ce", "2edb117b9fa686b2"]


def test_catalog_of_the_previous_schema_gains_the_tables(tmp_path, monkeypatch):
    path = tmp_path / "c.sqlite"
    with monkeypatch.context() as m:
        m.setattr("paperhunter.catalog.store.MIGRATIONS", MIGRATIONS[:1])
        m.setattr("paperhunter.catalog.store.SCHEMA_VERSION", 1)
        with Catalog(path, create=True) as cat:
            add(cat, "a" * 64)
    with Catalog(path) as cat:
        assert acq.acquisitions(cat) == {"a" * 64: acq.Acquisition(via="unknown")}


# ============================================================================
# CLI: search
# ============================================================================

@pytest.fixture
def search(cli_v36, monkeypatch, fake_llm):
    """``search`` con fonti, filtro e downloader finti; restituisce (lancia, cartella dei PDF)."""
    pdf_dir = Path(cfg.settings.ingestion.pdf_base_dir)
    monkeypatch.setattr(cfg.settings.download, "download_dir", str(pdf_dir))

    def direct(self, one):
        return self.keep(one, b"PRIMO", "arxiv") if one.arxiv_id else DownloadResult(
            success=self.has(one), skipped=self.has(one), error_message="HTTP 403")

    search_fakes.use(monkeypatch, search_fakes.Source([
        paper("Primo paper", arxiv_id="2501.00001"), paper("Secondo paper"), paper("Terzo paper"),
        paper("Alpha")]))
    fake_llm.response = lambda prompt: search_fakes.judged(prompt, Terzo="off")
    # Un paper per richiesta, una richiesta per volta: così ci si può fermare a metà.
    monkeypatch.setattr(screening, "_GROUPS", (1,))
    monkeypatch.setattr(screening, "_WORKERS", 1)
    monkeypatch.setattr(Downloader, "download_paper", direct)

    def launch(*argv: str, out: Path = pdf_dir / "Cat1") -> int:
        return run_cli(monkeypatch, "search", "-k", "prompt injection", "-y", "-o", str(out),
                       *argv)
    return launch, pdf_dir


RECORDS = "SELECT title, decision, download, doc_id FROM search_records ORDER BY idx"


def stopping(error: BaseException):
    """Il filtro giudica il primo paper, e al secondo si ferma."""
    def answer(prompt: str) -> str:
        if "Primo" not in prompt:
            raise error
        return search_fakes.judged(prompt)
    return answer


def test_cli_search_records_the_session(search, monkeypatch):
    launch, pdf_dir = search
    assert run_cli(monkeypatch, "corpus", "migrate") == 0
    assert launch() == 0
    target = Path(cfg.settings.catalog.path)
    assert rows(target, RECORDS) == [
        ("Primo paper", "relevant", "downloaded", sha("PRIMO")),
        ("Secondo paper", "relevant", "failed", None),
        ("Terzo paper", "not_relevant", None, None),
        ("Alpha", "relevant", "duplicate", sha("A")),  # c'era già: nessuno l'ha giudicato
    ]
    assert rows(target, "SELECT origin, in_corpus, phase, screening_model, keywords, criteria "
                        "FROM search_sessions") == [
        ("checkpoint", 1, "complete", "fake-llm", "prompt injection",
         f"{cfg.settings.topic} {cfg.settings.survey.scope}".strip())]
    with Catalog(target) as cat:
        assert acq.summary(cat).accepted_titles == 2
    before = dump(target)
    assert launch() == 0  # già completata: nulla cambia
    assert dump(target) == before
    # Il PDF scaricato entra nel catalogo con la migrazione successiva, già con la sua provenienza.
    target.unlink()
    assert run_cli(monkeypatch, "corpus", "migrate") == 0
    with Catalog(target) as cat:
        assert acq.acquisitions(cat)[sha("PRIMO")].via == "search"


def test_cli_search_elsewhere_is_a_trial(search, monkeypatch, tmp_path):
    launch, _ = search
    assert run_cli(monkeypatch, "corpus", "migrate") == 0
    assert launch("--no-download", out=tmp_path / "prova") == 0
    assert rows(Path(cfg.settings.catalog.path), "SELECT in_corpus FROM search_sessions") == [(0,)]


def test_cli_search_leaves_a_v36_corpus_to_its_migration(search, monkeypatch, caplog):
    launch, _ = search
    assert launch() == 0
    assert "corpus migrate" in caplog.text
    assert not Path(cfg.settings.catalog.path).exists()
    assert run_cli(monkeypatch, "corpus", "migrate") == 0  # che la importa
    with Catalog(cfg.settings.catalog.path) as cat:
        assert acq.acquisitions(cat)[sha("PRIMO")].via == "search"


def test_cli_search_may_come_first(search):
    launch, _ = search
    Path(cfg.settings.ingestion.hash_registry_path).unlink()
    assert launch() == 0
    assert ("Primo paper", "relevant", "downloaded", sha("PRIMO")) in rows(
        Path(cfg.settings.catalog.path), RECORDS)


def test_cli_interrupted_search_is_recorded_and_completed_later(search, monkeypatch, caplog,
                                                                fake_llm):
    launch, _ = search
    assert run_cli(monkeypatch, "corpus", "migrate") == 0
    target, judge = Path(cfg.settings.catalog.path), fake_llm.response
    fake_llm.response = stopping(LLMUnavailable("servizio giù"))
    assert launch() == 3
    interrupted = ["relevant", "pending", "pending", "relevant"]
    assert [r[1] for r in rows(target, RECORDS)] == interrupted
    # Se anche il registro non si scrive, resta l'errore della ricerca.
    content = target.read_bytes()

    def and_the_catalog(prompt):
        target.write_text("non è un catalogo")
        raise LLMUnavailable("servizio giù")

    fake_llm.response = and_the_catalog
    assert launch() == 3
    assert "Ricerca non registrata" in caplog.text
    target.write_bytes(content)
    fake_llm.response, asked = judge, len(fake_llm.calls)
    assert launch() == 0
    assert len(fake_llm.calls) - asked == 2  # il primo era già giudicato
    assert [r[1] for r in rows(target, RECORDS)] == [
        "relevant", "relevant", "not_relevant", "relevant"]
    assert rows(target, "SELECT count(*) FROM search_sessions") == [(1,)]


def test_cli_ctrl_c_then_another_model(search, monkeypatch, fake_llm):
    launch, _ = search
    assert run_cli(monkeypatch, "corpus", "migrate") == 0
    target, judge = Path(cfg.settings.catalog.path), fake_llm.response
    fake_llm.response = stopping(KeyboardInterrupt())
    assert launch() == 130
    assert [r[1] for r in rows(target, RECORDS)] == ["relevant", "pending", "pending", "relevant"]
    fake_llm.model, fake_llm.response = "acme/altro", judge
    assert launch() == 0
    assert rows(target, "SELECT screening_model FROM search_sessions") == [
        ("fake-llm, acme/altro",)]


def test_cli_search_that_finds_nothing_still_exits_1(search, monkeypatch, fake_llm):
    launch, _ = search
    assert run_cli(monkeypatch, "corpus", "migrate") == 0
    target = Path(cfg.settings.catalog.path)
    search_fakes.use(monkeypatch, search_fakes.Source([]))
    assert launch() == 1
    assert rows(target, "SELECT count(*) FROM search_sessions") == [(0,)]
    assert list(Path(cfg.settings.search.checkpoint_dir).iterdir()) == []  # rifatta, chiede ancora
    search_fakes.use(monkeypatch, search_fakes.Source([paper("Terzo paper"), paper("Terzo caso")]))
    assert launch() == 1
    assert {r[1] for r in rows(target, RECORDS)} == {"not_relevant"}


def test_cli_search_with_a_broken_catalog_says_so(search):
    launch, _ = search
    target = Path(cfg.settings.catalog.path)
    target.parent.mkdir()
    target.write_text("non è un catalogo")
    assert launch() == 4


# ============================================================================
# CLI: corpus add e move
# ============================================================================

@pytest.fixture
def corpus(cli_v36, monkeypatch):
    """Un catalogo migrato; restituisce (lancia ``corpus …``, cartella dei PDF)."""
    assert run_cli(monkeypatch, "corpus", "migrate") == 0
    return (lambda *argv: run_cli(monkeypatch, "corpus", *argv),
            Path(cfg.settings.ingestion.pdf_base_dir))


def events(target=None) -> list[tuple]:
    return rows(Path(cfg.settings.catalog.path),
                "SELECT kind, doc_id, reason FROM acquisition_events ORDER BY event_id")


def test_cli_add_new_document(corpus):
    launch, pdf_dir = corpus
    (pdf_dir / "Cat1" / "Nuovo_paper.pdf").write_text("N")
    assert launch("add", str(pdf_dir / "Cat1/Nuovo_paper.pdf"), "--reason", " dal relatore ") == 0
    (pdf_dir / "sciolto2.pdf").write_text("S")
    assert launch("add", str(pdf_dir / "sciolto2.pdf"), "--reason", "x") == 2  # quale categoria?
    assert launch("add", str(pdf_dir / "sciolto2.pdf"), "--category", "Cat2", "--reason", "x") == 0
    assert events() == [("manual", sha("N"), "dal relatore"), ("manual", sha("S"), "x")]
    with Catalog(cfg.settings.catalog.path) as cat:
        assert cat.category_of(sha("N")) == "Categoria uno"
        assert cat.category_of(sha("S")) == "Cat2"
        assert cat.get_work(cat.work_for_doc(sha("N"))).title == "Nuovo paper"
        assert acq.acquisitions(cat)[sha("N")].via == "manual"


def test_cli_add_gives_a_known_document_its_missing_origin_once(corpus):
    launch, pdf_dir = corpus
    file = str(pdf_dir / "Cat2/copia di alpha.pdf")
    assert launch("add", file, "--category", "Categoria uno", "--reason", "x") == 4  # è in Cat2
    assert launch("add", file, "--reason", "dal relatore") == 0
    assert launch("add", file, "--reason", "di nuovo") == 4
    assert events() == [("manual", sha("A"), "dal relatore")]


def test_cli_add_and_move_follow_the_file(corpus, tmp_path, caplog):
    """Un link vale per dove sta; un file spostato o sostituito vale per il suo contenuto."""
    launch, pdf_dir = corpus
    (tmp_path / "zotero.pdf").write_text("Z")
    (pdf_dir / "Cat1/link.pdf").symlink_to(tmp_path / "zotero.pdf")
    assert launch("add", str(pdf_dir / "Cat1/link.pdf"), "--reason", "x") == 0
    assert launch("move", str(pdf_dir / "Cat1/link.pdf"), "--category", "Cat2",
                  "--reason", "x") == 0
    moved, old = pdf_dir / "Cat2/beta_due.pdf", pdf_dir / "Cat1/beta_due.pdf"
    old.rename(moved)
    assert launch("move", str(moved), "--category", "Cat2", "--reason", "x") == 0
    assert launch("move", str(old), "--category", "Categoria uno", "--reason", "x") == 0
    old.write_text("altro contenuto")
    assert launch("move", str(old), "--category", "Cat2", "--reason", "x") == 2
    assert launch("add", str(old), "--reason", "x") == 4
    assert "altro nome" in caplog.text
    with Catalog(cfg.settings.catalog.path) as cat:
        assert (cat.category_of(sha("Z")), cat.category_of(sha("B"))) == ("Cat2", "Categoria uno")


def test_cli_add_refusals_change_nothing(corpus, tmp_path):
    launch, pdf_dir = corpus
    before = dump(Path(cfg.settings.catalog.path))
    (tmp_path / "fuori.pdf").write_text("F")
    (pdf_dir / "Ignota").mkdir()
    (pdf_dir / "Ignota/x.pdf").write_text("X")
    for file in (tmp_path / "fuori.pdf", pdf_dir / "Cat1/note.txt", pdf_dir / "Cat1/assente.pdf",
                 pdf_dir / "Cat1", pdf_dir / "Ignota/x.pdf"):
        assert launch("add", str(file), "--reason", "x") == 2
    assert launch("add", str(pdf_dir / "Cat1/alpha.pdf"), "--reason", "  ") == 2
    assert launch("add", str(pdf_dir / "Cat1/alpha.pdf")) == 2
    assert dump(Path(cfg.settings.catalog.path)) == before


def test_cli_move_changes_only_the_category(corpus):
    launch, pdf_dir = corpus
    file = pdf_dir / "Cat1/beta_due.pdf"
    assert launch("move", str(file), "--category", "Cat2", "--reason", "è di Cat2") == 0
    assert launch("move", sha("B"), "--category", "Categoria uno", "--reason", "anzi no") == 0
    assert file.is_file()
    assert rows(Path(cfg.settings.catalog.path),
                "SELECT category, source, reason FROM doc_category_history WHERE doc_id = "
                f"'{sha('B')}' ORDER BY seq") == [
        ("Categoria uno", "v36", None), ("Cat2", "corpus_move", "è di Cat2"),
        ("Categoria uno", "corpus_move", "anzi no")]
    assert launch("move", sha("B"), "--category", "Categoria uno", "--reason", "x") == 4
    assert launch("move", sha("B"), "--category", "Ctegoria", "--reason", "x") == 2
    assert launch("move", "f" * 64, "--category", "Cat2", "--reason", "x") == 2


def test_cli_new_category_comes_from_the_config(corpus, monkeypatch):
    launch, _ = corpus
    monkeypatch.setitem(cfg.settings.ingestion.category_mapping, "Nuova", "Categoria nuova")
    assert launch("move", sha("B"), "--category", "Categoria nuova", "--reason", "x") == 0


def test_cli_migrate_prints_the_register(cli_v36, monkeypatch, capsys):
    assert run_cli(monkeypatch, "corpus", "migrate") == 0
    assert re.search(r"Documenti senza traccia +5$", capsys.readouterr().out, re.MULTILINE)


# ============================================================================
# CLI: corpus release
# ============================================================================

def test_release(v36, tmp_path, catalog, caplog):
    pdf_dir = v36["pdf_dir"]
    checkpoint(v36["checkpoint_dir"], str(pdf_dir), every_status(pdf_dir))
    migrate(tmp_path / "c.sqlite", **v36)
    with Catalog(tmp_path / "c.sqlite") as cat:
        cat.put_work(exact("arxiv:2401.00009", sha("C"), first_public_date="2024-01-05"))
        cat.add_alias("doi:10.1000/vero", "arxiv:2401.00009", source="test")
        cat._execute("UPDATE documents SET status = 'excluded' WHERE doc_id = ?", (sha("E"),))
        first, second = release(cat, tmp_path / "r1"), release(cat, tmp_path / "r2")
    assert first == second
    data = (tmp_path / "r1/corpus_release.csv").read_bytes()
    assert data == (tmp_path / "r2/corpus_release.csv").read_bytes()
    assert sorted(p.name for p in (tmp_path / "r1").iterdir()) == [
        "corpus_release.csv", "corpus_release.json", "references.bib",
        "references_dblp_manifest.json"]
    document = CorpusRelease.from_json((tmp_path / "r1/corpus_release.json").read_bytes())
    assert document == first and document.csv_sha256 == hashlib.sha256(data).hexdigest()
    assert document.to_dict()["by_level"] == {"CANDIDATO": 1, "ESATTO": 1, "NON_RISOLTO": 2}
    assert document.by_acquisition == {"recovered": 1, "search": 2, "unknown": 1}

    table = {row["doc_id"]: row for row in csv.DictReader(data.decode().splitlines())}
    assert list(table) == sorted(sha(x) for x in "ABCD")
    assert list(table[sha("A")]) == document.columns
    text = data.decode()
    assert not re.search(r"(^|[,\"])(/|[A-Za-z]:\\)", text, re.MULTILINE)
    assert str(tmp_path) not in text and ".pdf" not in text
    ids = ("level", "bibtex_key", "arxiv_id", "doi", "dblp_key", "title", "published",
           "category", "acquired_via", "acquired_at", "found_in")
    assert [tuple(table[sha(x)][c] for c in ids) for x in "ABCD"] == [
        ("CANDIDATO", "", "2401.00001v2", "", "conf/x/Rossi_2024_Alpha",
         "Titolo di Rossi_2024_Alpha", "2024-01-02", "Cat2", "search", "2026-04-20", "arxiv"),
        ("NON_RISOLTO", "", "", "", "", "Beta: due", "", "Categoria uno", "search", "2026-04-20",
         "arxiv"),
        ("ESATTO", "Rossi_2024_Titolo_abcdef", "2401.00009", "10.1000/vero", "", "Titolo vero",
         "2024-01-05", "Cat2", "recovered", "2026-04-20", "arxiv"),
        ("NON_RISOLTO", "", "", "", "", "con a capo", "", "Cat2", "unknown", "", ""),
    ]
    # Un lavoro ESATTO senza il record che lo descrive non ha una voce: non la si inventa.
    assert load_master_bib(tmp_path / "r1/references.bib") == {}
    assert json.loads((tmp_path / "r1/references_dblp_manifest.json").read_text()) == {}
    assert "1 lavori ESATTI senza un record" in caplog.text and "arxiv:2401.00009" in caplog.text


def test_release_of_an_exact_work_has_only_verified_ids(catalog, tmp_path):
    add(catalog, "a" * 64, "X/Alpha.pdf")
    add(catalog, "b" * 64, "X/Beta gamma.pdf")
    catalog.put_work(exact("arxiv:2401.00009", "a" * 64, first_public_date="2024-01-05"))
    data = checkpoint(tmp_path / "ckpt", str(tmp_path), [
        (paper("Alpha", doi="10.1000/non-verificato", published_date=datetime(2020, 1, 1)),
         "downloaded", JUDGED), (paper("Beta\ngamma"), "downloaded", JUDGED)])
    acq.record_session(catalog, acq.session_from_checkpoint(data), tmp_path)
    release(catalog, tmp_path / "r")
    lines = (tmp_path / "r/corpus_release.csv").read_text().splitlines()
    first, second = csv.DictReader(lines)
    assert [first[c] for c in ("work_id", "arxiv_id", "doi", "year", "published")] == [
        "arxiv:2401.00009", "2401.00009", "", "2024", "2024-01-05"]
    assert (len(lines), second["title"]) == (3, "Beta gamma")


def test_release_keeps_the_candidate_chosen_by_the_migration(v36, tmp_path):
    """Una seconda copia dello stesso PDF aveva una chiave ambigua: il candidato resta l'altro."""
    registry = json.loads(v36["registry_path"].read_text())
    registry["Cat1/alpha.pdf"] = {**registry["Cat2/copia di alpha.pdf"],
                                  "bibtex_key": "Zhu_2025_LLM"}
    v36["registry_path"].write_text(json.dumps(registry))
    migrate(tmp_path / "c.sqlite", **v36)
    with Catalog(tmp_path / "c.sqlite") as cat:
        release(cat, tmp_path / "r")
    table = {row["doc_id"]: row for row in csv.DictReader(
        (tmp_path / "r/corpus_release.csv").read_text().splitlines())}
    assert [table[sha("A")][c] for c in ("level", "title", "dblp_key")] == [
        "CANDIDATO", "Titolo di Rossi_2024_Alpha", "conf/x/Rossi_2024_Alpha"]


def test_cli_release(corpus, tmp_path, capsys):
    launch, _ = corpus
    assert launch("release") == 0
    default = Path(cfg.settings.output.base_dir) / "corpus_release" / "corpus_release.csv"
    assert launch("release", "--out", str(tmp_path / "altrove")) == 0
    assert default.read_bytes() == (tmp_path / "altrove/corpus_release.csv").read_bytes()
    assert "5 documenti" in capsys.readouterr().out
    (tmp_path / "file").write_text("x")
    assert launch("release", "--out", str(tmp_path / "file")) == 4


def test_cli_without_a_catalog_exits_4(cli_v36, monkeypatch):
    assert run_cli(monkeypatch, "corpus", "release") == 4


def test_release_contract_counts_every_document():
    good = {"schema": "corpus_release/1", "csv_file": "a.csv", "csv_sha256": "0" * 64,
            "columns": ["doc_id"], "documents": 2, "by_level": {"ESATTO": 2},
            "by_category": {"X": 1, "Y": 1}, "by_acquisition": {"search": 2}}
    CorpusRelease.from_dict(good)
    for change in ({"documents": 3}, {"by_category": {"X": 1}}, {"by_level": {"BOH": 2}},
                   {"by_level": {"ESATTO": 1}}, {"by_acquisition": {"search": 1}},
                   {"by_acquisition": {"search": 2, "manual": 0}}, {"csv_file": "x/a.csv"},
                   {"columns": []}):
        with pytest.raises(ValueError):
            CorpusRelease.from_dict({**good, **change})


# ============================================================================
# BibTeX canonico
# ============================================================================

ENTRY = """@InProceedings{DBLP:conf/x/Rossi24,
  Title     = {{LLM}s   at {SemEval@ACL}:
               a {\\"u}ber {N{E}sted} study},
  author    = "Ada Rossi and
               Jose\u0301 {"}Pepe{"} P{\\'e}rez",
  MONTH     = "January",
  year      = 2024,
  timestamp = {Mon, 01 Jan 2024 00:00:00 +0100},
  pages     = {1--9}
}
"""
CANONICAL = """@inproceedings{DBLP:conf/x/Rossi24,
  author = {Ada Rossi and Jos\u00e9 {"}Pepe{"} P{\\'e}rez},
  title = {{LLM}s at {SemEval@ACL}: a {\\"u}ber {N{E}sted} study},
  pages = {1--9},
  year = {2024},
  month = jan,
  timestamp = {Mon, 01 Jan 2024 00:00:00 +0100},
}"""


def test_canonical_entry():
    assert canonicalize(ENTRY) == CANONICAL
    assert canonicalize(CANONICAL) == CANONICAL
    assert parse_entry(ENTRY) == parse_entry(CANONICAL)
    assert canonicalize("@misc{k, zeta = {x² ﬁn}, alfa = {2}}") == (
        "@misc{k,\n  alfa = {2},\n  zeta = {x² ﬁn},\n}")
    assert parse_entry('@misc{k, title = "a \\{ b"}')[2] == {"title": "{a \\{ b}"}


@pytest.mark.parametrize("raw,month", [
    ("jan", "jan"), ("{Sept.}", "sep"), ("12", "dec"), ('"03"', "mar"), ("{May}", "may"),
    ("{May 2024}", "{May 2024}"), ("{13}", "{13}"),
])
def test_canonical_month(raw, month):
    assert parse_entry(f"@misc{{k, month = {raw}}}")[2] == {"month": month}


@pytest.mark.parametrize("entry", [
    "@misc{k, title = {a} # {b}}", "@misc{k, title = {a}, Title = {b}}", "@misc{k, journal = jmlr}",
    "@misc{k, title = {a}", "@misc{k, title = {a}} altro", "@misc{k, title = {a} year = 2024}",
    "@misc{k, title = }", '@misc{k, title = "a } b"}', "@misc{, title = {a}}", "title = {a}",
    "@string{k, title = {a}}", '@misc{k, title = "a\\"}', "@misc{k, title = {a\\ }}", "",
    "@misc{k, title = {a}, , year = 2024}",
])
def test_entry_that_cannot_be_canonical_is_an_error(entry):
    with pytest.raises(CatalogError):
        canonicalize(entry)


def test_entry_without_fields():
    assert canonicalize("@misc{k}") == canonicalize("@Misc{ k , }") == "@misc{k,\n}"


def test_counter_labels_cover_every_field():
    assert set(acq._LABELS) == set(vars(acq.AcquisitionSummary()))
    assert max(Counter(acq._LABELS.values()).values()) == 1
