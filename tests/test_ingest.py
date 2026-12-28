"""Ingest con gli stati nel catalogo, GROBID che si guasta, copertura e verifica.

Tutto passa dalla CLI vera. GROBID è finto al livello di ``requests`` (``FakeGrobid``): il client, i
ritentativi e il parser sono quelli veri; le attese si contano invece di aspettarle e oltre un tetto
di chiamate il finto solleva, così un ciclo che non finisce fallisce subito. Nessun altro servizio:
la rete è bloccata e aprire Qdrant è un errore.
"""

from __future__ import annotations

import gzip
import hashlib
import os
import shutil
import sqlite3
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import pymupdf
import pytest
import requests

import paperhunter.config as cfg
from paperhunter import main, runs
from paperhunter.catalog import acquisition, documents, store
from paperhunter.catalog.keys import doc_id_of
from paperhunter.catalog.schema import DOCUMENT_STATUSES, MIGRATIONS
from paperhunter.catalog.store import Catalog
from paperhunter.errors import (
    CatalogError,
    ConfigError,
    InfraError,
    LLMUnavailable,
)
from paperhunter.indexing import vector_index
from paperhunter.ingestion import grobid_client, ingestion_pipeline, passages, tei_store
from paperhunter.models import Coverage, PassagePayloadV4, doc_work_id
from tests import tei_fakes

def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class TooManyCalls(BaseException):
    """Il codice chiama GROBID all'infinito."""


class Reply:
    def __init__(self, status: int, text: str = "") -> None:
        self.status_code, self.text, self.content = status, text, text.encode()


class FakeGrobid:
    """GROBID al posto di ``requests``: ``answers[contenuto del PDF]`` è la risposta, o la lista
    delle risposte una dopo l'altra (l'ultima si ripete); un'eccezione si solleva."""

    LIMIT = 200

    def __init__(self) -> None:
        self.alive = True
        self.version = "0.8.2"
        self.answers: dict[str, object] = {}
        self.posts: list[str] = []
        self.busy = self.most_busy = 0
        self.delay = 0.0
        self.lock = threading.Lock()

    def get(self, url, timeout):
        if not self.alive:
            raise requests.ConnectionError("connessione rifiutata (finto)")
        return Reply(200, self.version if url.endswith("/version") else "true")

    def post(self, url, files, data, timeout):
        assert timeout == cfg.settings.grobid.timeout  # senza, un GROBID appeso blocca tutto
        content = files["input"][1].read().decode("latin-1")
        with self.lock:
            self.posts.append(content)
            self.parameters = data
            if len(self.posts) > self.LIMIT:
                raise TooManyCalls
            answer = self.answers.get(content, self.answers.get("*"))
            if isinstance(answer, list):
                answer = answer.pop(0) if len(answer) > 1 else answer[0]
            self.busy += 1
            self.most_busy = max(self.most_busy, self.busy)
        time.sleep(self.delay)
        with self.lock:
            self.busy -= 1
        if not self.alive:
            raise requests.ConnectionError("connessione rifiutata (finto)")
        if isinstance(answer, BaseException):
            raise answer
        if callable(answer):
            answer = answer()
        return answer or Reply(200, tei(content))


def tei(name: str, **kwargs) -> str:
    text = "".join(tei_fakes.s(f"Text of {name}, sentence {i}. ") for i in range(60))
    return tei_fakes.tei(tei_fakes.div(text, head="Introduction", n="1"), title=f"Paper {name}",
                         **kwargs)


@pytest.fixture
def grobid(monkeypatch):
    fake = FakeGrobid()
    monkeypatch.setattr(grobid_client.requests, "get", fake.get)
    monkeypatch.setattr(grobid_client.requests, "post", fake.post)
    fake.waits = []
    real_init = grobid_client.GrobidClient.__init__

    def init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        real_wait = self._cancelled.wait
        self._cancelled.wait = lambda s: fake.waits.append(s) or real_wait(0)

    monkeypatch.setattr(grobid_client.GrobidClient, "__init__", init)
    return fake


@pytest.fixture(autouse=True)
def no_index(monkeypatch):
    """L'ingest non apre l'indice."""
    monkeypatch.setattr(vector_index, "opened", lambda *args: pytest.fail("indice aperto"))


@pytest.fixture
def corpus(monkeypatch, tmp_path, grobid):
    """Una cartella dei PDF con ``pdf(percorso, contenuto)`` e la CLI."""
    root = tmp_path / "pdf"
    root.mkdir()
    s = cfg.settings
    monkeypatch.setattr(s.ingestion, "pdf_base_dir", str(root))
    monkeypatch.setattr(s.ingestion, "tei_dir", str(tmp_path / "data/tei"))
    monkeypatch.setattr(s.passages, "dir", str(tmp_path / "data/passages"))
    monkeypatch.setattr(s.ingestion, "hash_registry_path", str(tmp_path / "data/registry.json"))
    monkeypatch.setattr(s.ingestion, "category_mapping", {"Cat1": "Categoria uno"})
    monkeypatch.setattr(s.ingestion, "fallback_to_pymupdf", False)
    monkeypatch.setattr(s.catalog, "path", str(tmp_path / "data/catalog.sqlite"))
    monkeypatch.setattr(s.output, "base_dir", str(tmp_path / "out"))
    reports = []
    show = ingestion_pipeline.IngestionPipeline._print_report
    monkeypatch.setattr(ingestion_pipeline.IngestionPipeline, "_print_report",
                        lambda self, report, **kw: reports.append(report) or show(
                            self, report, **kw))
    return Corpus(root, monkeypatch, reports)


class Corpus:
    def __init__(self, root: Path, monkeypatch, reports: list) -> None:
        self.root, self.monkeypatch, self.reports = root, monkeypatch, reports
        self.runs = 0

    def pdf(self, path: str, content: str | None = None) -> str:
        file = self.root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        content = Path(path).stem if content is None else content
        file.write_text(content)
        return sha(content)

    def cli(self, *args: str) -> int:
        self.monkeypatch.setattr(sys, "argv", ["paperhunter", *args])
        with pytest.raises(SystemExit) as stop:
            main.run()
        return stop.value.code or 0

    def ingest(self, *args: str) -> int:
        """``ingest``, ognuno nel suo run."""
        self.runs += 1
        return self.cli("--run-id", f"i{self.runs}", "ingest", *args)

    def forget_tei(self) -> None:
        """Il prossimo ingest chiede di nuovo tutto a GROBID."""
        shutil.rmtree(cfg.settings.ingestion.tei_dir)

    def coverage(self) -> Coverage:
        path = Path(cfg.settings.output.base_dir) / "runs" / f"i{self.runs}" / "coverage.json"
        return Coverage.from_json(path.read_bytes())

    def query(self, sql: str) -> list[tuple]:
        with Catalog(cfg.settings.catalog.path) as catalog:
            return [tuple(row) for row in catalog._query(sql)]

    def status(self) -> dict[str, str]:
        """Nome del file → stato."""
        return {Path(path).stem: status for path, status in self.query(
            "SELECT path, status FROM documents JOIN document_files USING (doc_id)")}


# ============================================================================
# Un ingest che riesce
# ============================================================================

def test_without_any_pdf_it_says_where_they_come_from(corpus, grobid, caplog, capsys):
    def says_so(what: str, *args: str) -> bool:
        caplog.clear()
        capsys.readouterr()
        code, shown = corpus.ingest(*args), capsys.readouterr().err
        return (code == 2 and what in caplog.text and "«paperhunter search»" in caplog.text
                and "Ingest completo" not in shown)

    assert says_so("nessun PDF in") and grobid.posts == []
    corpus.pdf("Cat1/a.pdf")
    assert corpus.ingest() == 0
    (corpus.root / "Vuota").mkdir()
    assert says_so("nessun PDF in", "--pdf-dir", str(corpus.root / "Vuota"))
    (corpus.root / "Cat1/a.pdf").unlink()
    assert corpus.ingest() == 1  # c'era: manca un file, non i PDF
    shutil.rmtree(corpus.root)
    assert says_so("la cartella dei PDF non c'è")


def test_ingest_brings_every_pdf_to_the_end(corpus, grobid):
    for name in "abc":
        corpus.pdf(f"Cat1/{name}.pdf")
    assert corpus.ingest() == 0
    assert corpus.status() == dict.fromkeys("abc", "done")
    assert sorted(grobid.posts) == ["a", "b", "c"]
    assert corpus.query("SELECT DISTINCT attempts, grobid_version, last_error FROM documents") == [
        (1, "0.8.2", None)]
    assert corpus.query("SELECT DISTINCT category, source FROM doc_category_history") == [
        ("Categoria uno", "ingest")]
    coverage = corpus.coverage()
    assert coverage.documents == 3 and coverage.by_status["done"] == 3 and not coverage.failures
    assert {name: stage.to_dict() for name, stage in coverage.by_stage.items()} == {
        "grobid": {"ok": 3, "partial": 0, "skipped": 0, "failed": 0},
        "passages": {"ok": 3, "partial": 0, "skipped": 0, "failed": 0},
    }
    assert corpus.cli("corpus", "verify") == 0
    # di nuovo: niente da fare, nemmeno chiedere se GROBID c'è
    grobid.alive = False
    assert corpus.ingest() == 0
    assert len(grobid.posts) == 3 and corpus.coverage().by_status["done"] == 3


def test_stage_hashes_depend_only_on_the_result(corpus):
    def hashes():
        return dict(corpus.query("SELECT stage, output_sha256 FROM doc_stages"))

    corpus.pdf("Cat1/a.pdf")
    assert corpus.ingest() == 0
    first = hashes()
    assert corpus.ingest("--force") == 0
    assert hashes() == first and first["grobid"] and first["passages"]
    corpus.pdf("Cat1/a.pdf", "altro")
    assert corpus.ingest() == 0
    assert corpus.query("SELECT count(DISTINCT output_sha256) FROM doc_stages "
                        "WHERE stage = 'passages'") == [(2,)]


def test_grobid_works_ahead_in_parallel_but_results_stay_in_order(corpus, grobid, monkeypatch):
    monkeypatch.setattr(cfg.settings.rate_limiting, "grobid_concurrent", 3)
    done = []
    real = documents.finish
    monkeypatch.setattr(documents, "finish",
                        lambda catalog, doc_id: done.append(doc_id) or real(catalog, doc_id))
    expected = [corpus.pdf(f"Cat1/{i:02}.pdf") for i in range(12)]
    grobid.delay = 0.1
    assert corpus.ingest() == 0
    assert 2 <= grobid.most_busy <= 3
    assert done == expected


# ============================================================================
# GROBID che si guasta
# ============================================================================

def test_failed_preflight_stops_before_the_first_pdf(corpus, grobid, monkeypatch, caplog):
    corpus.pdf("Cat1/a.pdf")
    grobid.alive = False
    assert corpus.cli("--run-id", "i1", "ingest") == 3
    corpus.runs = 1
    assert "GROBID non risponde su" in caplog.text and "«docker run " in caplog.text
    assert grobid.posts == [] and corpus.status() == {"a": "pending"}
    assert corpus.coverage().by_status["pending"] == 1
    grobid.alive = True
    assert corpus.ingest() == 0


@pytest.mark.parametrize("version", ["0.8.1", ""])
def test_another_grobid_version_is_refused(corpus, grobid, version):
    corpus.pdf("Cat1/a.pdf")
    grobid.version = version
    assert corpus.ingest() == 2
    assert grobid.posts == [] and corpus.status() == {"a": "pending"}


def test_any_version_is_accepted_when_the_config_names_none(corpus, grobid, monkeypatch):
    monkeypatch.setattr(cfg.settings.grobid, "expected_version", None)
    corpus.pdf("Cat1/a.pdf")
    grobid.version = ""
    assert corpus.ingest() == 0


@pytest.mark.parametrize("trouble,reason", [
    (Reply(503), "HTTP 503"),
    (Reply(500, "[TIMEOUT] PDF to XML conversion timed out"), "HTTP 500 [TIMEOUT]"),
    (Reply(500, "[GENERAL] An exception occurred"), "HTTP 500 [GENERAL]"),
    (requests.ReadTimeout("read timed out"), "nessuna risposta in 120 s"),
    (requests.ConnectionError("connessione chiusa"), "ConnectionError: connessione chiusa"),
    (requests.exceptions.ChunkedEncodingError("a metà"), "ChunkedEncodingError: a metà"),
])
def test_a_passing_trouble_is_retried_then_left_for_the_next_ingest(
        corpus, grobid, monkeypatch, trouble, reason):
    monkeypatch.setattr(cfg.settings.grobid, "timeout", 120)
    for name in "abc":
        corpus.pdf(f"Cat1/{name}.pdf")
    grobid.answers = {"b": trouble}
    assert corpus.ingest() == 1
    assert corpus.status() == {"a": "done", "b": "failed_retryable", "c": "done"}
    assert Counter(grobid.posts) == {"a": 1, "b": 3, "c": 1}
    assert grobid.waits == [5, 10]
    (failure,) = corpus.coverage().failures
    assert (failure.path, failure.stage, failure.status) == ("Cat1/b.pdf", "grobid",
                                                             "failed_retryable")
    assert failure.reason.startswith(reason)
    # il prossimo ingest rifà solo quello
    grobid.answers, grobid.posts = {}, []
    assert corpus.ingest() == 0
    assert grobid.posts == ["b"] and corpus.coverage().failures == []


# ============================================================================
# TEI salvati, bibliografia e richiami
# ============================================================================

def test_grobid_is_asked_for_what_the_parser_needs(corpus, grobid):
    corpus.pdf("Cat1/a.pdf")
    assert corpus.ingest() == 0
    assert sorted(grobid.parameters) == [
        ("consolidateCitations", "0"), ("consolidateHeader", "0"), ("includeRawCitations", "1"),
        ("segmentSentences", "1"),
        *(("teiCoordinates", tag) for tag in ("biblStruct", "figure", "head", "ref", "s"))]


def test_a_saved_tei_makes_grobid_unnecessary(corpus, grobid):
    a = corpus.pdf("Cat1/a.pdf")
    assert corpus.ingest() == 0
    tei_sha, version = corpus.query("SELECT tei_sha256, grobid_version FROM documents")[0]
    assert (tei_sha, version) == (sha(tei("a")), "0.8.2")
    assert tei_store.read(a) == tei("a").encode()
    stages = corpus.query("SELECT stage, output_sha256 FROM doc_stages ORDER BY stage")
    grobid.alive = False
    assert corpus.ingest("--force") == 0
    assert grobid.posts == ["a"]
    assert corpus.query("SELECT stage, output_sha256 FROM doc_stages ORDER BY stage") == stages
    # un documento nuovo invece ha bisogno di GROBID, e allora ci si ferma prima di cominciare
    corpus.pdf("Cat1/b.pdf")
    assert corpus.ingest("--force") == 3 and corpus.status() == {"a": "done", "b": "pending"}
    grobid.alive, grobid.version = True, "0.9.0"
    assert corpus.ingest("--force") == 2 and grobid.posts == ["a"]
    assert corpus.query("SELECT status, attempts FROM documents ORDER BY attempts") == [
        ("pending", 0), ("done", 2)]


@pytest.mark.parametrize("spoil", [
    lambda path: path.unlink(),
    lambda path: path.write_bytes(path.read_bytes()[:-20]),
    lambda path: path.write_bytes(b"non gzip"),
    lambda path: path.write_bytes(gzip.compress(tei("a", version="0.8.1").encode())),
    lambda path: path.write_bytes(gzip.compress(tei("a", parameters=tei_fakes.PARAMETERS.replace(
        "sentenceSegmentation=true", "sentenceSegmentation=false")).encode())),
    lambda path: path.write_bytes(gzip.compress(tei("a", parameters="").encode())),
    lambda path: path.write_bytes(gzip.compress(tei("b").encode())),  # di un altro documento
])
def test_a_tei_that_is_not_the_wanted_one_is_asked_again(corpus, grobid, spoil):
    a = corpus.pdf("Cat1/a.pdf")
    assert corpus.ingest() == 0 and corpus.cli("corpus", "verify") == 0
    spoil(tei_store.path_of(a))
    assert corpus.cli("corpus", "verify") == 4
    assert corpus.ingest("--force") == 0
    assert grobid.posts == ["a", "a"] and tei_store.read(a) == tei("a").encode()
    assert corpus.cli("corpus", "verify") == 0


def test_the_version_is_found_after_a_long_header():
    header = f"<note>{'autori ' * 50_000}</note>"
    assert tei_store.version_of(tei("a", header=header).encode()) == "0.8.2"


def test_done_without_a_tei_is_a_problem(corpus):
    """Un documento lavorato prima che i TEI si salvassero non ha bibliografia né richiami."""
    corpus.pdf("Cat1/a.pdf")
    assert corpus.ingest() == 0
    corpus.forget_tei()
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog._execute("UPDATE documents SET tei_sha256 = NULL")
    assert corpus.cli("corpus", "verify") == 4
    assert corpus.ingest("--force") == 0 and corpus.cli("corpus", "verify") == 0


@pytest.mark.parametrize("section,name,stages", [
    ("ingestion", "tei_dir", []), ("passages", "dir", ["grobid"])])
def test_a_file_that_cannot_be_written_is_nobodys_fault(
        corpus, monkeypatch, tmp_path, section, name, stages):
    (tmp_path / "file").write_text("")
    monkeypatch.setattr(getattr(cfg.settings, section), name, str(tmp_path / "file/dir"))
    corpus.pdf("Cat1/a.pdf")
    assert corpus.ingest() == 3 and corpus.status() == {"a": "pending"}
    assert corpus.query("SELECT stage FROM doc_stages ORDER BY stage") == [(s,) for s in stages]


def test_many_short_sections_make_a_document(corpus, grobid):
    """Conta il testo intero, non il passaggio più lungo."""
    minimum = cfg.settings.passages.min_tokens
    grobid.answers = {name: Reply(200, tei_fakes.tei("".join(
        tei_fakes.div(tei_fakes.s("x" * (4 * minimum // 3 - more)), head=head)
        for head in ("Uno", "Due", "Tre")))) for name, more in (("a", 0), ("b", 4))}
    corpus.pdf("Cat1/a.pdf")
    corpus.pdf("Cat1/b.pdf")
    assert corpus.ingest() == 1
    assert corpus.status() == {"a": "done", "b": "failed_permanent"}


def test_teis_are_written_by_the_main_thread(corpus, monkeypatch):
    """Gli altri vanno avanti anche dopo un Ctrl-C, quando può esserci già un altro ingest."""
    threads = []
    save = tei_store.save
    monkeypatch.setattr(tei_store, "save", lambda *args: threads.append(
        threading.current_thread()) or save(*args))
    corpus.pdf("Cat1/a.pdf")
    assert corpus.ingest() == 0 and threads == [threading.main_thread()]


@pytest.mark.parametrize("change", [
    lambda path: path.write_text("altro") and None, lambda path: path.unlink()])
def test_a_pdf_that_changes_during_the_ingest(corpus, grobid, monkeypatch, change):
    """Il testo di un altro file non diventa quello del documento, nemmeno se poi torna."""
    monkeypatch.setattr(cfg.settings.rate_limiting, "grobid_concurrent", 1)
    for name in "abc":
        corpus.pdf(f"Cat1/{name}.pdf")
    grobid.answers = {"b": lambda: change(corpus.root / "Cat1/b.pdf")}
    assert corpus.ingest() == 1
    assert corpus.status() == {"a": "done", "b": "failed_retryable", "c": "done"}
    assert tei_store.read(sha("b")) is None
    grobid.answers = {}
    corpus.pdf("Cat1/b.pdf")
    assert corpus.ingest() == 0
    assert grobid.posts[-1] == "b" and tei_store.read(sha("b")) == tei("b").encode()


def test_without_an_expected_version_any_saved_tei_is_good(corpus, grobid, monkeypatch):
    monkeypatch.setattr(cfg.settings.grobid, "expected_version", None)
    corpus.pdf("Cat1/a.pdf")
    grobid.answers = {"a": Reply(200, tei("a", version="0.9.0"))}
    assert corpus.ingest() == 0 and corpus.ingest("--force") == 0
    assert grobid.posts == ["a"]
    assert corpus.query("SELECT grobid_version FROM documents") == [("0.9.0",)]


def test_a_saved_tei_says_nothing_about_the_service(corpus, grobid, monkeypatch):
    """Il conto dei PDF falliti di fila non riparte per un documento che GROBID non ha visto."""
    monkeypatch.setattr(cfg.settings.grobid, "breaker_failures", 3)
    monkeypatch.setattr(cfg.settings.rate_limiting, "grobid_concurrent", 1)
    corpus.pdf("Cat1/02.pdf")
    assert corpus.ingest() == 0
    for i in (0, 1, 3, 4, 5):
        corpus.pdf(f"Cat1/{i:02}.pdf")
    grobid.answers = {"*": Reply(503)}
    assert corpus.ingest("--force") == 3
    assert corpus.status() == {"00": "failed_retryable", "01": "failed_retryable", "02": "done",
                               "03": "failed_retryable", "04": "pending", "05": "pending"}


def cited(marker: str) -> str:
    """Un documento con due voci e tre richiami, uno senza voce."""
    body = tei_fakes.div(*(tei_fakes.s(f"{text} " + "Altre parole di contorno. " * 20) for text in (
        f"Prima frase {tei_fakes.ref(marker, 'b0')}.", f"Poi {tei_fakes.ref('[2]', 'b1')}.",
        f"Infine {tei_fakes.ref('[9]')}.")), head="Introduction", n="1")
    return tei_fakes.tei(body, bibliography="".join((
        tei_fakes.entry("b0", "Rossi", "2020", inner='<idno type="DOI">10.1000/x</idno>'),
        tei_fakes.entry("b1", "Bianchi", "2021",
                        inner='<idno type="arXiv">arXiv:2101.00001</idno>'),
        '<biblStruct xml:id="b2"><monogr><title>Una pagina</title><imprint/></monogr>'
        '<ptr target="https://example.org/a"/></biblStruct>')))


def test_references_and_mentions_are_in_the_catalog(corpus, grobid):
    a, b = corpus.pdf("Cat1/a.pdf"), corpus.pdf("Cat1/b.pdf")
    grobid.answers = {"a": Reply(200, cited("[1]")), "b": Reply(200, cited("[1]"))}
    assert corpus.ingest() == 0
    refs = ("SELECT ref_id, position, kind, title, authors_json, year, venue, doi, arxiv_id, url, "
            f"raw, work_id FROM refs WHERE doc_id = '{a}' ORDER BY position")
    mentions = ("SELECT position, sid, char_start, char_end, marker, ref_id, link FROM mentions "
                f"WHERE doc_id = '{a}' ORDER BY position")
    assert corpus.query(refs) == [
        ("b0", 0, "paper", "Un lavoro di Rossi", '["Ada Rossi"]', 2020, "Una rivista", "10.1000/x",
         None, None, "Ada Rossi. Un lavoro di Rossi. 2020.", None),
        ("b1", 1, "paper", "Un lavoro di Bianchi", '["Ada Bianchi"]', 2021, "Una rivista", None,
         "2101.00001", None, "Ada Bianchi. Un lavoro di Bianchi. 2021.", None),
        ("b2", 2, "url", "Una pagina", "[]", None, None, None, None, "https://example.org/a", None,
         None)]
    assert corpus.query(mentions) == [
        (0, "s1", 12, 15, "[1]", "b0", "grobid"), (1, "s2", 4, 7, "[2]", "b1", "grobid"),
        (2, "s3", 7, 10, "[9]", None, None)]
    # rifatto da un TEI diverso: le righe di prima vanno via, quelle dell'altro documento no
    corpus.forget_tei()
    grobid.answers = {"a": Reply(200, tei("a")), "b": Reply(200, cited("[1]"))}
    assert corpus.ingest("--force") == 0
    assert corpus.query(refs) == corpus.query(mentions) == []
    assert corpus.query("SELECT doc_id, count(*) FROM mentions GROUP BY doc_id") == [(b, 3)]
    # rifatto: se il guasto può essere di GROBID la bibliografia resta, se è del PDF no
    corpus.forget_tei()
    grobid.answers = {"a": Reply(200, tei("a")), "b": Reply(500)}
    assert corpus.ingest("--force") == 1 and corpus.status()["b"] == "failed_retryable"
    assert corpus.query("SELECT count(*) FROM refs") == [(3,)]
    corpus.forget_tei()
    grobid.answers = {"a": Reply(200, tei("a")), "b": Reply(204)}
    assert corpus.ingest("--force") == 1
    assert corpus.query("SELECT count(*) FROM refs") == [(0,)]
    assert corpus.query("SELECT tei_sha256, grobid_version FROM documents WHERE doc_id = "
                        f"'{b}'") == [(None, None)]


def test_a_retry_that_works_is_a_success(corpus, grobid):
    corpus.pdf("Cat1/a.pdf")
    grobid.answers = {"a": [Reply(503), Reply(200, tei("a"))]}
    assert corpus.ingest() == 0
    assert grobid.posts == ["a", "a"] and grobid.waits == [5]


def test_attempts_are_counted_and_the_last_error_goes_away(corpus, grobid):
    corpus.pdf("Cat1/a.pdf")
    grobid.answers = {"a": Reply(503)}
    assert corpus.ingest() == 1
    grobid.answers = {}
    assert corpus.ingest() == 0
    assert corpus.query("SELECT attempts, last_error FROM documents") == [(2, None)]


@pytest.mark.parametrize("answer", [requests.ReadTimeout("appeso"), Reply(503, "false")])
def test_a_service_that_is_not_alive_stops_the_ingest(corpus, grobid, monkeypatch, answer):
    def get(url, timeout):
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(grobid_client.requests, "get", get)
    corpus.pdf("Cat1/a.pdf")
    assert corpus.ingest() == 3 and grobid.posts == []


@pytest.mark.parametrize("answer,reason", [
    (Reply(500, "[BAD_INPUT_DATA] PDF to XML conversion failed with error code: 1"),
     "[BAD_INPUT_DATA]"),
    (Reply(500, "[NO_BLOCKS] PDF parsing resulted in empty content"), "[NO_BLOCKS]"),
    (Reply(500, "[TOO_MANY_BLOCKS] x"), "[TOO_MANY_BLOCKS]"),
    (Reply(500, "[TOO_MANY_TOKENS] x"), "[TOO_MANY_TOKENS]"),
    (Reply(204), "HTTP 204"),
    (Reply(200, "<TEI>troncato"), "TEI non valido"),
    (Reply(200, tei_fakes.tei()), "il TEI non ha testo"),
    (Reply(200, tei_fakes.tei(tei_fakes.div("<s>Breve.</s>"))), "solo 2 token di testo"),
])
def test_a_bad_pdf_fails_for_good_until_forced(corpus, grobid, answer, reason):
    corpus.pdf("Cat1/a.pdf")
    corpus.pdf("Cat1/b.pdf")
    grobid.answers = {"a": answer}
    assert corpus.ingest() == 1
    assert corpus.status() == {"a": "failed_permanent", "b": "done"}
    assert grobid.posts.count("a") == 1 and grobid.waits == []
    assert reason in corpus.coverage().failures[0].reason
    assert corpus.cli("corpus", "verify") == 0  # fallito, ma coerente
    # resta fallito, e si vede: exit 1 senza nemmeno riprovare
    assert corpus.ingest() == 1
    assert grobid.posts.count("a") == 1
    grobid.answers = {}
    if reason.startswith("solo"):  # il TEI è buono: si rifà solo se si cancella
        corpus.forget_tei()
    assert corpus.ingest("--force") == 0
    assert corpus.status() == {"a": "done", "b": "done"}


def test_pymupdf_replaces_grobid_only_for_a_refused_pdf(corpus, grobid, monkeypatch):
    monkeypatch.setattr(cfg.settings.ingestion, "fallback_to_pymupdf", True)
    for name in "bc":
        corpus.pdf(f"Cat1/{name}.pdf")  # non sono PDF: nemmeno PyMuPDF li legge
    with pymupdf.open() as pdf:
        pdf.new_page().insert_textbox((50, 50, 500, 700), "Testo del paper. " * 80)
        pdf.save(corpus.root / "Cat1/a.pdf")
    grobid.answers = {"*": Reply(500, "[BAD_INPUT_DATA] x"), "c": Reply(503)}
    assert corpus.ingest() == 1
    assert corpus.status() == {"a": "done", "b": "failed_permanent", "c": "failed_retryable"}
    assert corpus.coverage().by_stage["grobid"].to_dict() == {
        "ok": 0, "partial": 1, "skipped": 0, "failed": 2}
    assert "[BAD_INPUT_DATA]" in corpus.query(
        "SELECT reason FROM doc_stages WHERE stage = 'grobid' AND outcome = 'partial'")[0][0]
    assert corpus.query("SELECT DISTINCT tei_sha256, grobid_version FROM documents") == [
        (None, None)]
    assert corpus.cli("corpus", "verify") == 0


def test_grobid_dying_midway_leaves_the_rest_to_do(corpus, grobid, monkeypatch, caplog):
    """I primi N sono fatti, gli altri tornano da fare senza colpa."""
    monkeypatch.setattr(cfg.settings.rate_limiting, "grobid_concurrent", 1)
    for i in range(20):
        corpus.pdf(f"Cat1/{i:02}.pdf")

    def die():
        grobid.alive = False
        raise requests.ConnectionError("connessione chiusa (finto)")

    grobid.answers = {"05": die}
    assert corpus.ingest() == 3
    assert "GROBID non risponde più" in caplog.text
    by_status = corpus.coverage().by_status
    assert by_status["done"] == 5 and by_status["pending"] == 15
    assert corpus.reports[-1].errors == 0
    assert corpus.cli("corpus", "verify") == 0
    done = {name for name, status in corpus.status().items() if status == "done"}
    grobid.alive, grobid.answers, grobid.posts = True, {}, []
    assert corpus.ingest() == 0
    assert done.isdisjoint(grobid.posts) and len(grobid.posts) == 15


def test_too_many_failures_in_a_row_stop_the_ingest(corpus, grobid, monkeypatch, caplog):
    monkeypatch.setattr(cfg.settings.grobid, "breaker_failures", 3)
    for i in range(20):
        corpus.pdf(f"Cat1/{i:02}.pdf")
    grobid.answers = {"*": Reply(503), "01": Reply(200, tei("01")), "04": Reply(204)}
    assert corpus.ingest() == 3
    # 00 fallisce, 01 riesce, 02 e 03 falliscono, 04 è colpa sua: il conto riparte da 05
    assert "fallito 3 PDF di fila" in caplog.text
    assert corpus.reports[-1].errors == 7  # 04 e i sei da ritentare, ognuno una volta
    status = corpus.status()
    assert {n for n, s in status.items() if s == "failed_retryable"} == {
        "00", "02", "03", "05", "06", "07"}
    assert status["01"] == "done" and status["04"] == "failed_permanent"
    assert all(status[f"{i:02}"] == "pending" for i in range(8, 20))
    # il prossimo ingest comincia da quelli mai provati, così va avanti
    grobid.answers, grobid.posts = {}, []
    monkeypatch.setattr(cfg.settings.rate_limiting, "grobid_concurrent", 1)
    assert corpus.ingest() == 1
    assert grobid.posts == [f"{i:02}" for i in range(8, 20)] + ["00", "02", "03", "05", "06", "07"]


def test_a_pdf_that_kills_grobid_does_not_hold_back_the_others(corpus, grobid):
    """GROBID riavviato ogni volta: resta fuori solo il PDF che lo abbatte."""
    for i in range(20):
        corpus.pdf(f"Cat1/{i:02}.pdf")

    def die():
        grobid.alive = False
        raise requests.ConnectionError("memoria esaurita (finto)")

    grobid.answers = {"03": die}
    for _ in range(3):
        grobid.alive = True
        assert corpus.ingest() == 3
    status = corpus.status()
    assert status.pop("03") == "pending" and set(status.values()) == {"done"}
    grobid.answers, grobid.alive = {}, True
    assert corpus.ingest() == 0


def test_documents_that_always_fail_do_not_hold_back_the_others(corpus, grobid, monkeypatch):
    """Una fermata sola (qui un processo ucciso) e tre PDF che scadono sempre, col breaker a 3."""
    monkeypatch.setattr(cfg.settings.grobid, "breaker_failures", 3)
    slow = ["l0", "l1", "l2"]
    for name in slow:
        corpus.pdf(f"Cat1/{name}.pdf")
    grobid.answers = dict.fromkeys(slow, Reply(503))
    assert corpus.ingest() == 3
    good = [f"n{i}" for i in range(6)]
    for name in good:
        corpus.pdf(f"Cat1/{name}.pdf")
    with Catalog(cfg.settings.catalog.path) as catalog:
        documents.sync(catalog, documents.scan(corpus.root), mapping={})
        for name in good:
            documents.start(catalog, sha(name))
    codes = [corpus.ingest() for _ in range(2)]
    assert 3 in codes  # il breaker scatta ancora, ma non sempre davanti agli stessi
    status = corpus.status()
    assert {status[name] for name in good} == {"done"}


def test_the_order_after_a_stop(corpus, grobid, monkeypatch):
    """Prima i PDF senza problemi, poi per tentativi; a pari tentativi i sospetti, da soli."""
    monkeypatch.setattr(cfg.settings.rate_limiting, "grobid_concurrent", 3)
    for name in "abyz":
        corpus.pdf(f"Cat1/{name}.pdf")
    grobid.answers = {"z": Reply(503), "y": Reply(503)}
    assert corpus.ingest() == 1
    grobid.answers = {"z": Reply(503)}
    monkeypatch.setattr(cfg.settings.grobid, "max_retries", 0)
    assert corpus.ingest("--force") == 1  # z: due tentativi, falliti
    corpus.forget_tei()
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog._execute("UPDATE documents SET attempts = 0")
        for name in "ab":
            documents.start(catalog, sha(name))  # un processo ucciso li lascia a metà
        catalog._execute("UPDATE documents SET attempts = 1 WHERE doc_id = ?", (sha("z"),))
    for i in range(4):
        corpus.pdf(f"Cat1/{i}.pdf")
    grobid.answers, grobid.posts, grobid.delay = {}, [], 0.02
    in_flight, started = {}, []
    start = documents.start
    monkeypatch.setattr(documents, "start", lambda catalog, doc_id: started.append(doc_id) or start(
        catalog, doc_id))
    post = grobid.post

    def spy(url, files, data, timeout):
        in_flight[Path(files["input"][0]).stem] = grobid.busy
        return post(url, files, data, timeout)

    monkeypatch.setattr(grobid_client.requests, "post", spy)
    assert corpus.ingest() == 0
    assert started == [sha(name) for name in "0123zab"]
    assert in_flight["a"] == in_flight["b"] == 0


def test_a_suspect_is_alone_also_for_those_after_it(corpus, grobid, monkeypatch):
    monkeypatch.setattr(cfg.settings.rate_limiting, "grobid_concurrent", 3)
    for name in "ab":
        corpus.pdf(f"Cat1/{name}.pdf")
    grobid.answers = {"b": Reply(503)}
    assert corpus.ingest() == 1 and corpus.ingest() == 1  # b: due tentativi
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog._execute("UPDATE documents SET status = 'pending', last_error = 'x' "
                         "WHERE doc_id = ?", (sha("a"),))
    corpus.forget_tei()
    grobid.answers, grobid.posts, grobid.delay, grobid.most_busy = {}, [], 0.05, 0
    assert corpus.ingest() == 0
    assert grobid.posts == ["a", "b"] and grobid.most_busy == 1


def test_stop_lets_go_of_grobid(corpus, grobid, monkeypatch):
    """Il comando fermato non ritenta e non manda i PDF in coda; in anticipo ce n'è il doppio dei
    worker, non tutto il corpus."""
    monkeypatch.setattr(cfg.settings.rate_limiting, "grobid_concurrent", 2)
    for i in range(8):
        corpus.pdf(f"Cat1/{i:02}.pdf")
    go, pools, pool = threading.Event(), [], ingestion_pipeline.ThreadPoolExecutor

    def late():
        go.wait(10)
        return Reply(503)

    def broken(document, doc_id, work_id):
        raise AttributeError("baco (finto)")

    grobid.answers = {"01": late, "02": late, "03": late}
    monkeypatch.setattr(passages, "build", broken)
    monkeypatch.setattr(ingestion_pipeline, "ThreadPoolExecutor",
                        lambda *a, **k: pools.append(pool(*a, **k)) or pools[-1])
    assert corpus.ingest() == 1
    go.set()
    pools[0].shutdown(wait=True)
    assert corpus.query("SELECT count(*) FROM documents WHERE attempts > 0") == [(4,)]
    assert "03" not in grobid.posts and len(grobid.posts) == len(set(grobid.posts))


def test_an_interrupted_force_goes_on_from_where_it_was(corpus, grobid, monkeypatch):
    monkeypatch.setattr(cfg.settings.rate_limiting, "grobid_concurrent", 1)
    for i in range(20):
        corpus.pdf(f"Cat1/{i:02}.pdf")
    assert corpus.ingest() == 0

    def die():
        grobid.alive = False
        raise requests.ConnectionError("x")

    grobid.answers = {"05": die}
    corpus.forget_tei()
    assert corpus.ingest("--force") == 3
    assert Counter(corpus.status().values()) == {"done": 5, "pending": 15}


@pytest.mark.parametrize("change", ["RULES", "min_tokens", "target_tokens", "max_tokens"])
def test_other_rules_redo_the_passages_from_the_saved_tei(corpus, grobid, monkeypatch, caplog,
                                                          change):
    for path in ("Cat1/a.pdf", "Cat2/b.pdf"):
        corpus.pdf(path)

    def attempts() -> list[tuple]:
        return corpus.query("SELECT attempts FROM documents JOIN document_files USING (doc_id) "
                            "ORDER BY path")

    assert corpus.ingest() == 0 and corpus.ingest() == 0
    assert attempts() == [(1,), (1,)]
    where = passages if change == "RULES" else cfg.settings.passages
    monkeypatch.setattr(where, change, getattr(where, change) + 1)
    grobid.alive = False  # non serve
    assert corpus.ingest("--pdf-dir", str(corpus.root / "Cat1")) == 0
    assert attempts() == [(2,), (1,)] and "cambiate per 1 documenti" in caplog.text
    assert corpus.ingest() == 0 and corpus.ingest() == 0
    assert attempts() == [(2,), (2,)] and set(corpus.status().values()) == {"done"}


def test_other_rules_do_not_bring_back_who_is_out(corpus, grobid, monkeypatch):
    grobid.answers = {"b": Reply(200, tei_fakes.tei(tei_fakes.div(tei_fakes.s("Corto."))))}
    out = corpus.pdf("Cat1/a.pdf")
    corpus.pdf("Cat1/b.pdf")
    assert corpus.ingest() == 1
    assert corpus.cli("corpus", "remove", out, "--reason", "x") == 0
    monkeypatch.setattr(passages, "RULES", passages.RULES + 1)
    corpus.ingest()
    assert corpus.status() == {"a": "excluded", "b": "failed_permanent"}
    assert corpus.query("SELECT attempts FROM documents") == [(1,), (1,)]


def test_other_rules_without_tei_and_without_grobid_leave_everything(corpus, grobid, monkeypatch):
    corpus.pdf("Cat1/a.pdf")
    assert corpus.ingest() == 0
    corpus.forget_tei()
    monkeypatch.setattr(passages, "RULES", passages.RULES + 1)
    grobid.alive = False
    assert corpus.ingest() == 3
    assert corpus.status() == {"a": "done"} and corpus.query("SELECT * FROM doc_stages")


def test_an_unexpected_error_stops_and_blames_the_document(corpus, grobid, monkeypatch, caplog):
    real = ingestion_pipeline.parse_tei

    def broken(tei):
        if b"Paper b" in tei:
            raise AttributeError("baco (finto)")
        return real(tei)

    monkeypatch.setattr(ingestion_pipeline, "parse_tei", broken)
    for name in "abc":
        corpus.pdf(f"Cat1/{name}.pdf")
    assert corpus.ingest() == 1
    assert corpus.status() == {"a": "done", "b": "failed_retryable", "c": "pending"}
    assert corpus.coverage().failures[0].reason == "AttributeError: baco (finto)"
    assert "in broken" in caplog.text  # il log dice dove, anche senza --verbose
    assert corpus.ingest() == 1  # c passa, b si ferma di nuovo ma per ultimo
    assert corpus.status() == {"a": "done", "b": "failed_retryable", "c": "done"}


def test_an_error_after_grobid_is_not_the_fault_of_the_pdf(corpus, monkeypatch):
    corpus.pdf("Cat1/a.pdf")

    def broken(document, doc_id, work_id):
        raise AttributeError("baco (finto)")

    monkeypatch.setattr(passages, "build", broken)
    assert corpus.ingest() == 1
    assert corpus.status() == {"a": "failed_retryable"}
    assert corpus.coverage().failures[0].stage == "passages"


def test_ctrl_c_leaves_a_catalog_that_can_restart(corpus, monkeypatch):
    real = passages.build

    def stop(document, *ids):
        if document.title == "Paper b":
            raise KeyboardInterrupt
        return real(document, *ids)

    for name in "abc":
        corpus.pdf(f"Cat1/{name}.pdf")
    monkeypatch.setattr(passages, "build", stop)
    assert corpus.ingest() == 130
    assert corpus.status() == {"a": "done", "b": "pending", "c": "pending"}
    monkeypatch.setattr(passages, "build", real)
    assert corpus.ingest() == 0


def test_a_killed_ingest_is_recovered(corpus, grobid):
    """Un processo ucciso non ripulisce: ``processing`` resta scritto."""
    corpus.pdf("Cat1/a.pdf")
    assert corpus.ingest() == 0
    with Catalog(cfg.settings.catalog.path) as catalog:
        documents.start(catalog, sha("a"))
    assert corpus.cli("corpus", "verify") == 4
    assert corpus.ingest() == 0
    assert corpus.status() == {"a": "done"} and corpus.cli("corpus", "verify") == 0


# ============================================================================
# Dopo GROBID
# ============================================================================

@pytest.mark.parametrize("error,code", [
    (LLMUnavailable("giù (finto)"), 3), (ConfigError("x"), 2), (CatalogError("x"), 4)])
def test_a_broken_service_stops_the_ingest(corpus, monkeypatch, error, code):
    corpus.pdf("Cat1/a.pdf")
    corpus.pdf("Cat1/b.pdf")

    def down(doc_id, built):
        raise error

    monkeypatch.setattr(passages, "save", down)
    assert corpus.ingest() == code
    assert corpus.status() == {"a": "pending", "b": "pending"}


def test_a_document_that_breaks_a_service_does_not_hold_back_the_others(corpus, monkeypatch):
    for i in range(12):
        corpus.pdf(f"Cat1/{i:02}.pdf")
    real = passages.save

    def save(doc_id, built):
        if doc_id == sha("03"):
            raise LLMUnavailable("risposta rifiutata (finta)")
        return real(doc_id, built)

    monkeypatch.setattr(passages, "save", save)
    assert [corpus.ingest() for _ in range(3)] == [3, 3, 3]
    status = corpus.status()
    assert status.pop("03") == "pending" and set(status.values()) == {"done"}


def test_what_the_ingest_hands_on(corpus, monkeypatch):
    """I passaggi, col lavoro provvisorio; chi sia il documento non lo scrive."""
    for name, value in (("min_tokens", 50), ("target_tokens", 100), ("max_tokens", 150)):
        monkeypatch.setattr(cfg.settings.passages, name, value)
    a = corpus.pdf("Cat1/a.pdf")
    assert corpus.ingest() == 0
    rows = passages.path_of(a).read_text().splitlines()
    built = [PassagePayloadV4.from_json(row) for row in rows]
    assert {(p.doc_id, p.work_id, *p.section_path) for p in built} == {
        (a, doc_work_id(a), "Introduction")}
    assert [sid for p in built for sid in p.sids] == [f"s{i}" for i in range(1, 61)]
    assert corpus.reports[-1].total_passages == len(built) > 1
    assert corpus.query("SELECT level, bibtex_key FROM works") == [("NON_RISOLTO", None)]
    assert not list(Path(cfg.settings.output.base_dir).rglob("*.bib"))


# ============================================================================
# Chiusura e concorrenza
# ============================================================================

@pytest.mark.parametrize("error,code", [(OSError, 1), (InfraError, 3), (CatalogError, 4)])
def test_a_failed_closing_does_not_hide_the_first_error(
        corpus, grobid, monkeypatch, caplog, error, code):
    corpus.pdf("Cat1/a.pdf")

    def full(catalog, run_id):
        raise error("disco pieno (finto)")

    monkeypatch.setattr(documents, "coverage", full)
    grobid.version = "0.0.1"  # ConfigError
    assert corpus.ingest() == 2 and "la config vuole" in caplog.text
    assert "chiusura dell'ingest non riuscita: disco pieno (finto)" in caplog.text
    grobid.version = "0.8.2"
    assert corpus.ingest() == code  # ingest riuscito: allora l'errore è questo


def test_a_state_that_cannot_be_written_does_not_hide_the_first_error(
        corpus, monkeypatch, caplog):
    corpus.pdf("Cat1/a.pdf")

    def down(doc_id, built):
        raise LLMUnavailable("servizio giù (finto)")

    real = documents.recover

    def locked(catalog, reason=None):
        if reason:
            raise CatalogError("database is locked (finto)")
        return real(catalog)

    monkeypatch.setattr(passages, "save", down)
    monkeypatch.setattr(documents, "recover", locked)
    monkeypatch.setattr(ingestion_pipeline.IngestionPipeline, "_align", lambda self, report: (
        documents.sync(self.catalog, documents.scan(self.pdf_root), mapping={}),
        documents.scan(self.pdf_root))[1])
    assert corpus.ingest() == 3
    assert "database is locked (finto)" in caplog.text


@pytest.mark.skipif(os.geteuid() == 0, reason="root scrive ovunque")
def test_a_lock_that_cannot_be_opened_is_a_catalog_error(corpus):
    corpus.pdf("Cat1/a.pdf")
    assert corpus.ingest() == 0
    Path(f"{cfg.settings.catalog.path}.lock").chmod(0o444)
    assert corpus.ingest() == 4


def test_only_a_finished_ingest_says_so(corpus, monkeypatch, capsys):
    corpus.pdf("Cat1/a.pdf")
    assert corpus.ingest() == 0
    assert "Ingest completo" in capsys.readouterr().err

    def denied(path):
        raise PermissionError("x")

    monkeypatch.setattr(documents, "doc_id_of", denied)
    assert corpus.ingest() == 4
    assert "Ingest completo" not in capsys.readouterr().err


def test_an_ingest_that_did_something_names_resolve(corpus, grobid, monkeypatch, capsys):
    def says_so() -> bool:
        return "paperhunter resolve" in capsys.readouterr().err

    grobid.answers["b"] = Reply(500)
    corpus.pdf("Cat1/a.pdf")
    corpus.pdf("Cat1/b.pdf")
    assert corpus.ingest() == 1 and says_so()  # ``a`` è arrivato in fondo
    assert corpus.ingest() == 1 and not says_so()
    corpus.pdf("Cat1/c.pdf")
    corpus.pdf("Cat1/d.pdf")
    save = passages.save
    monkeypatch.setattr(passages, "save", lambda doc_id, built: (
        1 / 0 if doc_id == sha("d") else save(doc_id, built)))
    assert corpus.ingest() == 1 and not says_so()  # si è fermato
    assert corpus.status()["c"] == "done"


def test_one_ingest_at_a_time(corpus, grobid, caplog):
    corpus.pdf("Cat1/2301.00001.pdf")
    with Catalog(cfg.settings.catalog.path, create=True) as catalog, documents.exclusive(catalog):
        assert corpus.ingest() == 1
        assert corpus.cli("cleanup", "--date-to", "2023-12", "--yes") == 1
    assert "un altro comando sta usando" in caplog.text
    assert grobid.posts == [] and corpus.status() == {} and list(corpus.root.rglob("*.pdf"))
    assert corpus.ingest() == 0


def test_a_document_removed_during_the_ingest_stays_out(corpus, grobid, monkeypatch):
    """``b`` era già da GROBID, ``f`` non ancora cominciato."""
    monkeypatch.setattr(cfg.settings.rate_limiting, "grobid_concurrent", 1)
    for name in "abcdef":
        corpus.pdf(f"Cat1/{name}.pdf")
    real = passages.build

    def build(document, *ids):
        if document.title == "Paper a":
            with Catalog(cfg.settings.catalog.path) as catalog:
                for name in "bf":
                    acquisition.remove(catalog, sha(name), reason="non pertinente")
        return real(document, *ids)

    monkeypatch.setattr(passages, "build", build)
    assert corpus.ingest() == 0
    status = corpus.status()
    assert (status.pop("b"), status.pop("f")) == ("excluded", "excluded")
    assert set(status.values()) == {"done"} and "f" not in grobid.posts


def test_a_document_removed_while_its_passages_are_written_stays_out(corpus, monkeypatch):
    corpus.pdf("Cat1/a.pdf")
    save = passages.save

    def removed(*args):
        with Catalog(cfg.settings.catalog.path) as catalog:
            acquisition.remove(catalog, sha("a"), reason="non pertinente")
        return save(*args)

    monkeypatch.setattr(passages, "save", removed)
    assert corpus.ingest() == 0 and corpus.status() == {"a": "excluded"}


def test_a_document_removed_stays_out_even_if_it_fails_or_is_forced(corpus, grobid, monkeypatch):
    corpus.pdf("Cat1/a.pdf")
    corpus.pdf("Cat1/b.pdf")
    grobid.answers = {"b": Reply(204)}
    real = passages.build

    def build(document, *ids):
        with Catalog(cfg.settings.catalog.path) as catalog:
            acquisition.remove(catalog, sha("b"), reason="x")
        return real(document, *ids)

    with monkeypatch.context() as m:
        m.setattr(passages, "build", build)
        assert corpus.ingest() == 0 and corpus.status() == {"a": "done", "b": "excluded"}

    def preflight(self):
        with Catalog(cfg.settings.catalog.path) as catalog:
            acquisition.remove(catalog, sha("a"), reason="x")
        return "0.8.2"

    monkeypatch.setattr(grobid_client.GrobidClient, "preflight", preflight)
    corpus.forget_tei()
    assert corpus.ingest("--force") == 0
    assert corpus.status() == {"a": "excluded", "b": "excluded"}


# ============================================================================
# Cartella e catalogo
# ============================================================================

def test_a_moved_or_copied_file_is_the_same_document(corpus, grobid):
    corpus.pdf("Cat1/a.pdf")
    corpus.pdf("Cat1/b.pdf")
    assert corpus.ingest() == 0
    (corpus.root / "Cat2").mkdir()
    (corpus.root / "Cat1/a.pdf").rename(corpus.root / "Cat2/a nuovo.pdf")
    corpus.pdf("Cat2/copia.pdf", "b")
    assert corpus.cli("corpus", "verify") == 4
    assert corpus.ingest() == 0
    assert len(grobid.posts) == 2
    assert corpus.query("SELECT path, role FROM document_files ORDER BY path") == [
        ("Cat1/b.pdf", "canonical"), ("Cat2/a nuovo.pdf", "canonical"),
        ("Cat2/copia.pdf", "duplicate")]
    assert corpus.query("SELECT count(*) FROM documents") == [(2,)]
    assert corpus.cli("corpus", "verify") == 0
    # se sparisce il file canonico, lo diventa la copia
    (corpus.root / "Cat1/b.pdf").unlink()
    assert corpus.ingest() == 0
    assert corpus.query("SELECT path, role FROM document_files WHERE path LIKE '%copia%'") == [
        ("Cat2/copia.pdf", "canonical")]
    assert corpus.cli("corpus", "verify") == 0


def test_a_rewritten_file_is_a_new_document_and_the_old_one_leaves(corpus, grobid):
    corpus.pdf("Cat1/a.pdf", "guasto")
    corpus.pdf("Cat1/b.pdf")
    grobid.answers = {"guasto": Reply(204)}
    assert corpus.ingest() == 1
    assert corpus.cli("corpus", "move", sha("guasto"), "--category", "Categoria uno",
                      "--reason", "x") == 4  # è già lì
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog.add_category(sha("guasto"), "Scelta a mano", source="corpus_move")
    corpus.pdf("Cat1/a.pdf", "buono")
    assert corpus.ingest() == 0
    assert dict(corpus.query("SELECT doc_id, status FROM documents")) == {
        sha("guasto"): "excluded", sha("buono"): "done", sha("b"): "done"}
    assert corpus.query("SELECT kind, doc_id, reason FROM acquisition_events") == [
        ("removed", sha("guasto"), "file sostituito: Cat1/a.pdf")]
    with Catalog(cfg.settings.catalog.path) as catalog:
        assert catalog.category_of(sha("buono")) == "Scelta a mano"
    assert corpus.cli("corpus", "verify") == 0


@pytest.mark.parametrize("bad", [Reply(204), None])
def test_a_document_comes_back_with_its_file(corpus, grobid, bad):
    """Un altro contenuto prende il posto di un PDF, poi il PDF torna: torna anche il documento."""
    corpus.pdf("Cat1/a.pdf", "uno")
    assert corpus.ingest() == 0
    corpus.pdf("Cat1/a.pdf", "due")
    grobid.answers = {"due": bad}
    assert corpus.ingest() == (1 if bad else 0)
    corpus.pdf("Cat1/a.pdf", "uno")
    assert corpus.ingest() == 0
    assert dict(corpus.query("SELECT doc_id, status FROM documents")) == {
        sha("uno"): "done", sha("due"): "excluded"}
    assert corpus.reports[-1].changes == documents.Changes(added=1, replaced=1)
    assert corpus.cli("corpus", "verify") == 0


def test_a_document_that_came_back_is_like_the_others(corpus, grobid):
    a = corpus.pdf("Cat1/a.pdf", "uno")
    grobid.answers = {"uno": Reply(204)}
    assert corpus.ingest() == 1
    corpus.pdf("Cat1/a.pdf", "due")
    assert corpus.ingest() == 0
    corpus.pdf("Cat1/a.pdf", "uno")
    grobid.alive = False
    assert corpus.ingest() == 3  # torna senza l'errore di allora
    assert corpus.query(f"SELECT status, last_error FROM documents WHERE doc_id = '{a}'") == [
        ("pending", None)]
    grobid.alive, grobid.answers = True, {}
    assert corpus.ingest() == 0
    asked = len(grobid.posts)
    (corpus.root / "Cat1/a.pdf").rename(corpus.root / "Cat1/b.pdf")
    assert corpus.ingest() == 0 and len(grobid.posts) == asked
    assert corpus.cli("corpus", "remove", a, "--reason", "fuori tema") == 0
    (corpus.root / "Cat1/b.pdf").rename(corpus.root / "Cat1/c.pdf")
    assert corpus.ingest() == 0 and corpus.status()["c"] == "excluded"


def test_a_document_that_came_back_can_move_like_the_others(corpus, grobid):
    """Si sposta e un altro prende subito il suo nome: non è di nuovo da fare."""
    for content in ("uno", "due", "uno"):
        corpus.pdf("Cat1/a.pdf", content)
        assert corpus.ingest() == 0
    asked = len(grobid.posts)
    (corpus.root / "Cat1/a.pdf").rename(corpus.root / "Cat1/b.pdf")
    corpus.pdf("Cat1/a.pdf", "tre")
    assert corpus.ingest() == 0 and corpus.status() == {"a": "done", "b": "done"}
    assert grobid.posts[asked:] == ["tre"]


@pytest.mark.parametrize("fate", ["sparisce", "riscritto", None])
def test_a_replaced_document_added_by_hand_keeps_its_new_file(corpus, fate):
    a = corpus.pdf("Cat1/a.pdf", "uno")
    assert corpus.ingest() == 0
    corpus.pdf("Cat1/a.pdf", "due")
    assert corpus.ingest() == 0
    corpus.pdf("Cat1/b.pdf", "uno")
    assert corpus.cli("corpus", "add", str(corpus.root / "Cat1/b.pdf"), "--reason", "x") == 0
    if fate == "sparisce":
        (corpus.root / "Cat1/b.pdf").unlink()
    elif fate:
        corpus.pdf("Cat1/b.pdf", "tre")
    assert corpus.ingest() == (1 if fate == "sparisce" else 0)
    assert dict(corpus.query("SELECT doc_id, status FROM documents"))[a] == {
        "sparisce": "pending", "riscritto": "excluded", None: "done"}[fate]
    assert corpus.cli("corpus", "verify") == (4 if fate == "sparisce" else 0)


def test_a_document_the_user_removed_does_not_come_back_by_itself(corpus):
    a = corpus.pdf("Cat1/a.pdf", "uno")
    assert corpus.ingest() == 0
    assert corpus.cli("corpus", "remove", a, "--reason", "file sostituito: vecchio") == 0
    (corpus.root / "Cat1/a.pdf").rename(corpus.root / "Cat1/b.pdf")
    assert corpus.ingest() == 0 and corpus.status() == {"b": "excluded"}
    (corpus.root / "Cat1/b.pdf").rename(corpus.root / "Cat1/a.pdf")
    assert corpus.ingest() == 0
    with Catalog(cfg.settings.catalog.path) as catalog:
        acquisition.add_event(catalog, "removed", a, reason="fuori tema")
    corpus.pdf("Cat1/a.pdf", "due")
    assert corpus.ingest() == 0
    corpus.pdf("Cat1/a.pdf", "uno")
    assert corpus.ingest() == 0
    assert dict(corpus.query("SELECT doc_id, status FROM documents")) == {
        a: "excluded", sha("due"): "excluded"}
    assert corpus.query("SELECT count(*) FROM acquisition_events WHERE doc_id = "
                        f"'{a}'") == [(2,)]


def test_an_ingest_of_a_subfolder_looks_at_the_whole_folder(corpus):
    """Il documento si è spostato fuori dalla sottocartella e un altro ha preso il suo nome."""
    corpus.pdf("Cat1/a.pdf")
    assert corpus.ingest() == 0
    (corpus.root / "Cat2").mkdir()
    (corpus.root / "Cat1/a.pdf").rename(corpus.root / "Cat2/a.pdf")
    corpus.pdf("Cat1/a.pdf", "nuovo")
    assert corpus.ingest("--pdf-dir", str(corpus.root / "Cat1")) == 0
    assert dict(corpus.query("SELECT doc_id, status FROM documents")) == {
        sha("a"): "done", sha("nuovo"): "done"}
    assert corpus.cli("corpus", "verify") == 0


def test_a_file_missing_elsewhere_does_not_matter_to_a_subfolder(corpus):
    corpus.pdf("Cat1/a.pdf")
    corpus.pdf("Cat2/b.pdf")
    assert corpus.ingest() == 0
    (corpus.root / "Cat2/b.pdf").unlink()
    assert corpus.ingest("--pdf-dir", str(corpus.root / "Cat1")) == 0
    assert corpus.ingest() == 1


def test_subfolder_with_copies_outside(corpus, grobid):
    corpus.pdf("Cat1/a.pdf")
    corpus.pdf("Cat2/copia.pdf", "a")
    corpus.pdf("Cat10/c.pdf")
    grobid.answers = {"c": Reply(204), "a": Reply(204)}
    assert corpus.ingest() == 1
    assert [f.path for f in corpus.coverage().failures if f.doc_id == sha("a")] == ["Cat1/a.pdf"]
    grobid.answers = {"c": Reply(204)}
    cat1 = ("--pdf-dir", str(corpus.root / "Cat1"))
    assert corpus.ingest(*cat1, "--force") == 0  # c, fallito, è in Cat10
    assert corpus.query("SELECT count(*) FROM document_files") == [(3,)]
    corpus.pdf("Cat1/a.pdf", "nuovo")
    assert corpus.ingest(*cat1) == 0
    assert corpus.query("SELECT role FROM document_files WHERE path = 'Cat2/copia.pdf'") == [
        ("canonical",)]
    assert corpus.cli("corpus", "verify") == 0


def test_a_name_that_changes_only_in_case(corpus):
    """Su macOS i due nomi indicano lo stesso file."""
    corpus.pdf("Cat1/2301.00001a.pdf")
    assert corpus.ingest() == 0
    (corpus.root / "Cat1/2301.00001a.pdf").rename(corpus.root / "Cat1/2301.00001A.pdf")
    assert corpus.ingest() == 0 and corpus.cli("corpus", "verify") == 0
    assert corpus.query("SELECT path, role FROM document_files") == [
        ("Cat1/2301.00001A.pdf", "canonical")]


def test_two_files_that_swap_names_stay_two_documents(corpus, grobid):
    corpus.pdf("Cat1/a.pdf")
    corpus.pdf("Cat1/b.pdf")
    assert corpus.ingest() == 0
    corpus.pdf("Cat1/a.pdf", "b")
    corpus.pdf("Cat1/b.pdf", "a")
    assert corpus.ingest() == 0
    assert dict(corpus.query("SELECT path, doc_id FROM document_files")) == {
        "Cat1/a.pdf": sha("b"), "Cat1/b.pdf": sha("a")}
    assert len(grobid.posts) == 2 and corpus.query("SELECT * FROM acquisition_events") == []
    assert corpus.cli("corpus", "verify") == 0


def test_a_missing_file_is_reported_never_excluded(corpus, capsys):
    corpus.pdf("Cat1/a.pdf")
    corpus.pdf("Cat1/b.pdf")
    assert corpus.ingest() == 0
    (corpus.root / "Cat1/a.pdf").unlink()
    capsys.readouterr()
    assert corpus.cli("corpus", "verify") == 4
    assert "file sparito: Cat1/a.pdf" in capsys.readouterr().out
    assert corpus.ingest() == 1  # era già fatto, ma il corpus non è più quello
    assert corpus.reports[-1].missing == ["Cat1/a.pdf"]
    assert "Ingest completo" not in capsys.readouterr().err
    assert corpus.status() == {"a": "done", "b": "done"}
    assert corpus.cli("corpus", "remove", str(corpus.root / "Cat1/a.pdf"), "--reason", "x") == 0
    assert corpus.ingest() == 0 and corpus.cli("corpus", "verify") == 0


def test_a_subfolder_limits_the_work_and_the_exit_code(corpus, grobid):
    corpus.pdf("Cat1/a.pdf")
    corpus.pdf("Cat2/b.pdf")
    corpus.pdf("Cat10/c.pdf")
    grobid.answers = {"b": Reply(204)}
    assert corpus.ingest() == 1
    assert corpus.ingest("--pdf-dir", str(corpus.root / "Cat1"), "--force") == 0
    assert corpus.ingest("--pdf-dir", str(corpus.root / "Cat2")) == 1
    assert corpus.query("SELECT path, attempts FROM documents JOIN document_files "
                        "USING (doc_id) ORDER BY path") == [
        ("Cat1/a.pdf", 2), ("Cat10/c.pdf", 1), ("Cat2/b.pdf", 1)]


def test_a_folder_outside_the_corpus_is_refused_without_creating_the_catalog(corpus, tmp_path,
                                                                            caplog):
    (tmp_path / "altrove").mkdir()
    for folder in ("altrove", "assente"):
        assert corpus.ingest("--pdf-dir", str(tmp_path / folder)) == 2
    assert not Path(cfg.settings.catalog.path).exists()
    assert f"«paperhunter corpus import --all {tmp_path / 'altrove'}»" in caplog.text


def test_ingest_wants_the_v36_registry_migrated_first(corpus):
    corpus.pdf("Cat1/a.pdf")
    registry = Path(cfg.settings.ingestion.hash_registry_path)
    registry.parent.mkdir(parents=True)
    registry.write_text("{}")
    assert corpus.ingest() == 2
    assert not Path(cfg.settings.catalog.path).exists()
    with Catalog(cfg.settings.catalog.path, create=True):
        pass
    assert corpus.ingest() == 0  # dopo la migrazione il registro resta dov'è


def test_an_unreadable_pdf_stops_the_ingest_before_any_work(corpus, grobid, monkeypatch):
    corpus.pdf("Cat1/a.pdf")

    def denied(path):
        raise PermissionError(f"negato: {path}")

    monkeypatch.setattr(documents, "doc_id_of", denied)
    assert corpus.ingest() == 4
    assert grobid.posts == []


def test_extension_in_capitals_is_a_pdf_too(corpus):
    corpus.pdf("Cat1/a.PDF")
    corpus.pdf("Cat1/note.txt")
    assert corpus.ingest() == 0
    assert corpus.status() == {"a": "done"}
    assert corpus.cli("corpus", "add", str(corpus.root / "Cat1/a.PDF"), "--reason", "x") == 0


def test_doc_id_reads_the_whole_file(tmp_path):
    data = b"x" * (1 << 20) + b"a"
    (tmp_path / "a").write_bytes(data)
    assert doc_id_of(tmp_path / "a") == hashlib.sha256(data).hexdigest()


# ============================================================================
# corpus remove, add, verify
# ============================================================================

def test_a_removed_document_is_skipped_and_can_come_back(corpus, grobid):
    corpus.pdf("Cat1/a.pdf")
    grobid.answers = {"a": Reply(204)}
    assert corpus.ingest() == 1
    file = str(corpus.root / "Cat1/a.pdf")
    assert corpus.cli("corpus", "remove", file, "--reason", "scansione illeggibile") == 0
    assert corpus.ingest() == 0 and corpus.ingest("--force") == 0
    assert corpus.status() == {"a": "excluded"} and grobid.posts == ["a"]
    assert corpus.coverage().documents == 0 and corpus.coverage().failures == []
    assert corpus.cli("corpus", "remove", file, "--reason", "x") == 2  # non è più nel corpus
    assert corpus.cli("corpus", "verify") == 0
    grobid.answers = {}
    assert corpus.cli("corpus", "add", file, "--reason", "copia buona") == 0
    assert corpus.query("SELECT status, last_error FROM documents") == [("pending", None)]
    assert corpus.ingest() == 0 and corpus.status() == {"a": "done"}
    assert corpus.query("SELECT kind, reason FROM acquisition_events ORDER BY event_id") == [
        ("removed", "scansione illeggibile"), ("manual", "copia buona")]


def test_a_removed_document_can_come_back_in_another_category(corpus):
    a = corpus.pdf("Cat1/a.pdf")
    corpus.pdf("Cat2/b.pdf")
    assert corpus.ingest() == 0
    file = str(corpus.root / "Cat1/a.pdf")
    assert corpus.cli("corpus", "remove", a, "--reason", "x") == 0
    assert corpus.cli("corpus", "add", file, "--category", "Ctegoria", "--reason", "x") == 2
    assert corpus.status()["a"] == "excluded"
    assert corpus.cli("corpus", "add", file, "--category", "Cat2", "--reason", "x") == 0
    with Catalog(cfg.settings.catalog.path) as catalog:
        assert catalog.category_of(a) == "Cat2"
    assert corpus.status()["a"] == "pending"


def test_verify_sees_orphan_rows(corpus, capsys):
    corpus.pdf("Cat1/a.pdf")
    assert corpus.ingest() == 0
    with sqlite3.connect(cfg.settings.catalog.path) as db:
        db.execute("INSERT INTO doc_stages VALUES (?, 'grobid', 'ok', NULL, NULL, 'x', NULL)",
                   ("f" * 64,))
    db.close()
    assert corpus.cli("corpus", "verify") == 4
    assert "riga orfana in doc_stages" in capsys.readouterr().out


@pytest.mark.parametrize("sql,problem", [
    ("DELETE FROM doc_stages WHERE stage = 'grobid'", "«done» senza tutti gli stadi"),
    ("UPDATE doc_stages SET outcome = 'failed', reason = 'x' WHERE stage = 'grobid'",
     "«done» senza tutti gli stadi"),
    ("UPDATE documents SET status = 'failed_retryable'", "senza uno stadio fallito"),
    ("UPDATE documents SET status = 'processing'", "lasciato a metà"),
    ("UPDATE document_files SET role = 'duplicate'", "nessun file canonico"),
    ("DELETE FROM document_files", "file non nel catalogo: Cat1/a.pdf"),
])
def test_verify_names_what_does_not_agree(corpus, capsys, sql, problem):
    corpus.pdf("Cat1/a.pdf")
    assert corpus.ingest() == 0
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog._execute(sql)
    assert corpus.cli("corpus", "verify") == 4
    assert problem in capsys.readouterr().out


@pytest.mark.parametrize("spoil,problem", [
    (Path.unlink, "passaggi mancanti o illeggibili"),
    (lambda path: path.write_text(path.read_text().replace("Text", "Test")), "passaggi cambiati"),
])
def test_verify_sees_passages_that_are_not_what_was_written(corpus, grobid, capsys, spoil, problem):
    a = corpus.pdf("Cat1/a.pdf")
    corpus.pdf("Cat1/b.pdf")
    assert corpus.ingest() == 0
    spoil(passages.path_of(a))
    assert corpus.cli("corpus", "verify") == 4
    out = capsys.readouterr().out
    assert f"documento {a[:16]}: {problem}" in out and out.count("documento") == 1
    assert corpus.ingest("--force") == 0 and corpus.cli("corpus", "verify") == 0
    assert len(grobid.posts) == 2  # coi TEI salvati


def test_verify_sees_files_added_and_rewritten(corpus, capsys):
    corpus.pdf("Cat1/a.pdf")
    corpus.pdf("Cat1/b.pdf")
    assert corpus.ingest() == 0
    corpus.pdf("Cat1/a.pdf", "altro")
    for i in range(30):
        corpus.pdf(f"Cat2/{i}.pdf")
    capsys.readouterr()
    assert corpus.cli("corpus", "verify") == 4
    out = capsys.readouterr().out
    assert out.count("file non nel catalogo") == 20 and "e altri 11" in out
    assert corpus.cli("corpus", "remove", "Cat9/x.pdf", "--reason", "x") == 2
    assert corpus.cli("corpus", "remove", "Cat1/b.pdf", "--reason", "x") == 0  # come lo si legge


def test_a_catalog_with_the_stages_of_before(corpus, grobid, monkeypatch):
    """``a`` aveva finito, ``b`` si era fermato al BibTeX, ``c`` a GROBID, ``d`` ai passaggi."""
    grobid.answers = {"c": Reply(204),
                      "d": Reply(200, tei_fakes.tei(tei_fakes.div(tei_fakes.s("Corto."))))}
    docs = {name: corpus.pdf(f"Cat1/{name}.pdf") for name in "abcd"}
    with monkeypatch.context() as old:
        old.setattr(store, "MIGRATIONS", MIGRATIONS[:5])
        old.setattr(store, "SCHEMA_VERSION", 5)
        # Le regole di uno stadio non si scrivevano ancora.
        insert = Catalog._insert
        old.setattr(Catalog, "_insert", lambda self, table, values: insert(
            self, table, {name: value for name, value in values.items() if name != "recipe"}))
        old.setattr(documents, "outdated", lambda *_: set())
        assert corpus.ingest() == 1
        with Catalog(cfg.settings.catalog.path) as catalog:
            catalog._execute("DELETE FROM doc_stages WHERE doc_id = ? AND stage = 'passages'",
                             (docs["b"],))
            before = catalog._query("SELECT * FROM doc_stages ORDER BY doc_id, stage")
            for name in "ad":
                documents.record(catalog, docs[name], "s2", "skipped", reason="--skip-s2")
                documents.record(catalog, docs[name], "bibtex")
            documents.record(catalog, docs["b"], "bibtex", "failed", reason="KeyError: x")
            catalog._execute("UPDATE documents SET status = 'failed_retryable', "
                             "last_error = 'KeyError: x' WHERE doc_id IN (?, ?)",
                             (docs["b"], docs["d"]))
    assert corpus.query("SELECT * FROM doc_stages ORDER BY doc_id, stage") == [
        (*row, None) for row in before]
    assert corpus.status() == {
        "a": "done", "b": "pending", "c": "failed_permanent", "d": "failed_retryable"}
    assert corpus.query("SELECT last_error FROM documents WHERE status = 'pending'") == [(None,)]
    assert corpus.cli("corpus", "verify") == 0
    posts = len(grobid.posts)
    assert corpus.ingest() == 1 and len(grobid.posts) == posts  # ``b`` e ``d`` dai TEI salvati
    # Anche ``a``: non si sa con quali regole fu fatto.
    assert corpus.query("SELECT attempts, recipe FROM documents JOIN doc_stages USING (doc_id) "
                        f"WHERE doc_id = '{docs['a']}' AND stage = 'passages'") == [
        (2, passages.recipe())]
    assert corpus.status() == {
        "a": "done", "b": "done", "c": "failed_permanent", "d": "failed_permanent"}
    coverage = corpus.coverage()
    assert list(coverage.by_stage) == ["grobid", "passages"]
    assert [failure.stage for failure in coverage.failures] == [
        {"c": "grobid", "d": "passages"}[name] for name in sorted("cd", key=docs.get)]
    assert corpus.cli("corpus", "verify") == 0


# ============================================================================
# cleanup, stats, contratto
# ============================================================================

def test_cleanup_takes_the_document_out_with_its_last_file(corpus, monkeypatch):
    corpus.pdf("Cat1/2301.00001.pdf", "a")
    corpus.pdf("Cat1/2301.00002.pdf", "b")
    corpus.pdf("Cat2/copia di b.pdf", "b")
    corpus.pdf("Cat1/2406.00003.pdf", "c")
    assert corpus.ingest() == 0
    corpus.pdf("Cat1/2301.00004.pdf", "mai visto")
    args = ("cleanup", "--date-from", "2023-01", "--date-to", "2023-12", "--yes")
    assert corpus.cli(*args, "--dry-run") == 0
    assert len(list(corpus.root.rglob("*.pdf"))) == 5
    assert corpus.cli(*args) == 0
    assert sorted(p.name for p in corpus.root.rglob("*.pdf")) == ["2406.00003.pdf",
                                                                  "copia di b.pdf"]
    assert dict(corpus.query("SELECT doc_id, status FROM documents")) == {
        sha("a"): "excluded", sha("b"): "done", sha("c"): "done", sha("mai visto"): "excluded"}
    assert corpus.query(
            "SELECT kind, doc_id, reason FROM acquisition_events ORDER BY event_id") == [
        ("removed", doc_id, "cleanup 2023-01 → 2023-12: 2023-01")
        for doc_id in (sha("a"), sha("mai visto"))]
    assert corpus.cli("corpus", "verify") == 0


def test_cleanup_asks_and_without_an_answer_removes_nothing(corpus, monkeypatch, capsys):
    corpus.pdf("Cat1/2301.00001.pdf")
    assert corpus.ingest() == 0
    file = corpus.root / "Cat1/2301.00001.pdf"
    monkeypatch.setattr("builtins.input", lambda question: "")
    assert corpus.cli("cleanup", "--date-to", "2023-12") == 0 and file.exists()

    def closed(question):
        raise EOFError
    monkeypatch.setattr("builtins.input", closed)  # uno script, o Ctrl-D
    assert corpus.cli("cleanup", "--date-to", "2023-12") == 130 and file.exists()
    assert "Interrotto" in capsys.readouterr().out
    monkeypatch.setattr("builtins.input", lambda question: "Sì")
    assert corpus.cli("cleanup", "--date-to", "2023-12") == 0 and not file.exists()


def test_cleanup_uses_the_dates_of_the_searches(corpus):
    a, b = corpus.pdf("Cat1/a.pdf"), corpus.pdf("Cat1/b.pdf")
    corpus.pdf("Cat1/c.pdf")
    assert corpus.ingest() == 0
    with Catalog(cfg.settings.catalog.path) as catalog:
        session = acquisition.SearchSession(
            session_id="s", origin="checkpoint", started_at="2026-03-01T00:00:00", phase="complete",
            output_dir=str(corpus.root), keywords="k", criteria="c", max_results=1, records=tuple(
                acquisition.SearchRecord(title=n, decision="relevant", download="downloaded",
                                         published=date, path=str(corpus.root / f"Cat1/{n}.pdf"))
                for n, date in (("a", "2023-04-09"), ("b", "2024-04-09"))))
        acquisition.record_session(catalog, session, corpus.root)
    assert corpus.cli("cleanup", "--date-from", "2023-01", "--date-to", "2023-12", "--yes") == 0
    assert dict(corpus.query("SELECT doc_id, status FROM documents")) == {
        a: "excluded", b: "done", sha("c"): "done"}


def test_cleanup_looks_at_the_folder_as_it_is_now(corpus):
    """Dopo l'ultimo ingest: una copia di ``a``, e ``b`` spostato."""
    corpus.pdf("Cat1/2301.00001.pdf", "a")
    corpus.pdf("Cat1/2301.00002.pdf", "b")
    assert corpus.ingest() == 0
    corpus.pdf("Cat2/altro nome.pdf", "a")
    (corpus.root / "Cat1/2301.00002.pdf").rename(corpus.root / "Cat2/2301.00002.pdf")
    assert corpus.cli("cleanup", "--date-to", "2023-12", "--yes") == 0
    assert dict(corpus.query("SELECT doc_id, status FROM documents")) == {
        sha("a"): "done", sha("b"): "excluded"}
    assert corpus.cli("corpus", "verify") == 0


def test_the_cleanup_preview_is_true_and_changes_nothing(corpus, caplog):
    """Il catalogo conosce la data, il file ha cambiato nome dopo l'ultimo ingest."""
    a = corpus.pdf("Cat1/a.pdf")
    assert corpus.ingest() == 0
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog._execute("UPDATE works SET first_public_date = '2021-03-01'")
    (corpus.root / "Cat1/a.pdf").rename(corpus.root / "Cat1/b.pdf")
    before = corpus.query("SELECT * FROM document_files")
    with caplog.at_level("INFO"):
        assert corpus.cli("cleanup", "--date-to", "2023-12", "--dry-run") == 0
    assert "[DRY RUN] 1 file" in caplog.text
    assert corpus.query("SELECT * FROM document_files") == before
    assert corpus.cli("cleanup", "--yes") == 1  # senza date non tocca nemmeno il catalogo
    assert corpus.query("SELECT * FROM document_files") == before
    assert corpus.cli("cleanup", "--date-to", "2023-12", "--yes") == 0
    assert dict(corpus.query("SELECT doc_id, status FROM documents")) == {a: "excluded"}


def test_cleanup_uses_the_date_of_the_work(corpus):
    a = corpus.pdf("Cat1/a.pdf")
    assert corpus.ingest() == 0
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog._execute("UPDATE works SET first_public_date = '2023-06-01', year = 2023")
        assert documents.publication_dates(catalog) == {"Cat1/a.pdf": "2023-06-01"}
    assert corpus.cli("cleanup", "--date-to", "2023-05", "--yes") == 0
    assert corpus.status() == {"a": "done"}
    assert corpus.cli("cleanup", "--date-to", "2023-06", "--yes") == 0
    assert dict(corpus.query("SELECT doc_id, status FROM documents")) == {a: "excluded"}


def test_cleanup_of_a_folder_outside_the_corpus(corpus, tmp_path):
    corpus.pdf("Cat1/2301.00001.pdf")
    assert corpus.ingest() == 0
    (tmp_path / "altrove").mkdir()
    (tmp_path / "altrove/2301.00001.pdf").write_text("2301.00001")
    assert corpus.cli("cleanup", "--pdf-dir", str(tmp_path / "altrove"), "--date-to", "2023-12",
                      "--yes") == 0
    assert not list((tmp_path / "altrove").iterdir())
    assert corpus.status() == {"2301.00001": "done"}
    (tmp_path / "altrove/2301.00001.pdf").write_text("x")
    corpus.monkeypatch.setattr(cfg.settings.ingestion, "pdf_base_dir", str(tmp_path / "assente"))
    assert corpus.cli("cleanup", "--pdf-dir", str(tmp_path / "altrove"), "--date-to", "2023-12",
                      "--yes") == 0


def test_a_file_that_cannot_be_deleted_stays_in_the_corpus(corpus, monkeypatch):
    corpus.pdf("Cat1/2301.00001.pdf", "a")
    assert corpus.ingest() == 0

    def denied(self, missing_ok=False):
        raise PermissionError("negato (finto)")

    monkeypatch.setattr(Path, "unlink", denied)
    assert corpus.cli("cleanup", "--date-to", "2023-12", "--yes") == 1
    assert corpus.status() == {"2301.00001": "done"}
    assert corpus.query("SELECT * FROM acquisition_events") == []


def test_cleanup_without_a_catalog_only_deletes(corpus):
    corpus.pdf("Cat1/2301.00001.pdf")
    assert corpus.cli("cleanup", "--date-to", "2023-12", "--yes") == 0
    assert list(corpus.root.rglob("*.pdf")) == []
    assert not Path(cfg.settings.catalog.path).exists()


def test_coverage_statuses_are_those_of_the_catalog():
    from typing import get_args

    from paperhunter.contracts.runs import DocumentStatus

    assert get_args(DocumentStatus) == DOCUMENT_STATUSES


def test_no_coverage_of_a_catalog_that_does_not_agree(corpus):
    corpus.pdf("Cat1/a.pdf")
    assert corpus.ingest() == 0
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog._execute("UPDATE documents SET status = 'failed_permanent'")
    assert corpus.ingest() == 4


def test_no_coverage_without_a_run(corpus, monkeypatch):
    def closed(**options):
        raise OSError("disco pieno")

    monkeypatch.setattr(runs, "start_run", closed)
    corpus.pdf("Cat1/a.pdf")
    assert corpus.cli("ingest") == 0
    assert not list(Path(cfg.settings.output.base_dir).rglob("coverage.json"))


def test_scan_does_not_skip_an_unreadable_folder(tmp_path):
    with pytest.raises(CatalogError, match="non leggibile"):
        documents.scan(tmp_path / "assente")
