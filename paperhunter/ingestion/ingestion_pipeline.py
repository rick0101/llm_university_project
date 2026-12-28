"""
Ingestion Pipeline — Orchestratore end-to-end per il processing incrementale dei PDF.

1. Allinea il catalogo alla cartella dei PDF e sceglie i documenti da fare
2. Legge il TEI di ognuno, quello salvato o quello di GROBID, che ne lavora più insieme
3. Scrive nel catalogo la bibliografia e i richiami
4. Divide il testo in passaggi, le unità dell'indice, e li salva

Da 3 in poi, e per ogni scrittura, un documento alla volta. Stato e stadi di ogni documento stanno
nel catalogo (``paperhunter.catalog.documents``): interrotto, l'ingest riprende da lì. L'unico
servizio è GROBID; quale lavoro sia ogni documento lo dice poi ``paperhunter resolve``.

Un documento che fallisce non ferma gli altri; un servizio che non risponde e un errore non previsto
fermano il comando. La volta dopo si comincia dai documenti mai provati, poi quelli con meno
tentativi; quelli che erano in lavorazione quando il comando si è fermato vanno uno alla volta.
Così, se il colpevole è uno di loro, gli altri passano.

Uso::

    from paperhunter.catalog.store import Catalog
    from paperhunter.ingestion.ingestion_pipeline import IngestionPipeline

    with Catalog("data/catalog.sqlite", create=True) as catalog:
        report = IngestionPipeline(catalog).run()
"""

from __future__ import annotations

import shlex
import time
from collections import deque
from collections.abc import Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lxml import etree

from paperhunter import corpora, runs
from paperhunter.catalog import citations, documents
from paperhunter.catalog.keys import doc_id_of
from paperhunter.catalog.store import Catalog
from paperhunter.config import settings
from paperhunter.errors import (
    CatalogError,
    ConfigError,
    GrobidUnavailable,
    InfraError,
    PaperHunterError,
)
from paperhunter.ingestion import passages, tei_store
from paperhunter.ingestion.grobid_client import GrobidClient, GrobidFailure
from paperhunter.ingestion.pdf_text import parse_pdf
from paperhunter.ingestion.tei_parser import NoText, ParsedDocument, parse_tei
from paperhunter.utils.files import write_atomic
from paperhunter.utils.logging_setup import (
    get_logger,
    print_panel,
    print_success,
    print_table,
    print_warning,
    progress_bar,
)

logger = get_logger(__name__)

# Guasti che non dipendono dal documento su cui capitano.
_NOT_THE_DOCUMENT = (InfraError, ConfigError, CatalogError)


# =============================================================================
# Ingestion Report
# =============================================================================

@dataclass
class IngestionReport:
    """Report riassuntivo di un'esecuzione della pipeline di ingestion.

    Attributes:
        processed: Documenti arrivati in fondo in questa esecuzione.
        skipped: Documenti già fatti prima.
        excluded: Documenti con un PDF nella cartella ma esclusi dal corpus.
        missing: File di documenti del corpus che nella cartella non ci sono più.
        errors: Documenti falliti in questa esecuzione.
        total_on_disk: Numero totale di PDF trovati su disco.
        changes: Cosa è cambiato nella cartella dei PDF (tutta).
        unfinished: Stato → documenti rimasti da fare o falliti, anche prima.
        total_passages: Numero totale di passaggi scritti.
        total_time_seconds: Tempo totale di esecuzione in secondi.
        error_details: Percorso del PDF → motivo, per ogni documento fallito.
        grobid_stats: Statistiche GROBID (success, fallback, failed).
    """

    processed: int = 0
    skipped: int = 0
    excluded: int = 0
    errors: int = 0
    total_on_disk: int = 0
    changes: documents.Changes = documents.Changes()
    missing: list[str] = field(default_factory=list)
    unfinished: dict[str, int] = field(default_factory=dict)
    total_passages: int = 0
    total_time_seconds: float = 0.0
    error_details: dict[str, str] = field(default_factory=dict)
    grobid_stats: dict[str, int] = field(default_factory=lambda: {
        "success": 0, "fallback": 0, "failed": 0,
    })


# =============================================================================
# Ingestion Pipeline
# =============================================================================

@dataclass(frozen=True)
class _Parsed:
    """Il testo di un documento e il TEI da cui viene; ``reason``: perché invece è di PyMuPDF."""

    document: ParsedDocument
    tei: bytes | None = None
    saved: bool = False
    reason: str | None = None


def ingest_folder(pdf_dir: str | Path | None = None) -> tuple[Path, Path]:
    """La cartella dei PDF della config e quella da lavorare: la stessa o una sua sottocartella."""
    root = Path(settings.ingestion.pdf_base_dir).resolve()
    folder = Path(pdf_dir or root).resolve()
    if not folder.is_relative_to(root):
        here = corpora.command(f"corpus import --all {shlex.quote(str(folder))}")
        other = corpora.command("corpus new NOME --topic TESTO", corpus="")
        raise ConfigError(f"{folder} non è dentro la cartella dei PDF {root}. Per aggiungere quei "
                          f"PDF a questo corpus: «{here}». Per un survey su un altro tema si fa un "
                          f"altro corpus: «{other}»")
    return root, folder


class IngestionPipeline:
    """Pipeline end-to-end per il processing incrementale dei PDF scientifici.

    Lavora i documenti del catalogo che non sono ancora ``done``: GROBID, poi i passaggi.

    Args:
        catalog: Il catalogo del corpus, aperto.
        pdf_base_dir: Cartella dei PDF della config (default) o una sua sottocartella.
        force: Se True, rifà anche i documenti già fatti o falliti per sempre.
    """

    def __init__(
        self,
        catalog: Catalog,
        pdf_base_dir: str | Path | None = None,
        force: bool = False,
    ):
        self.catalog = catalog
        self.pdf_root, self.pdf_base_dir = ingest_folder(pdf_base_dir)
        self.force = force

    # ------------------------------------------------------------------
    # Pipeline principale
    # ------------------------------------------------------------------

    def run(self) -> IngestionReport:
        """Porta in fondo ogni documento che si può fare.

        Returns:
            IngestionReport con tutte le statistiche dell'esecuzione.

        Raises:
            PaperHunterError: un servizio non risponde o un altro ingest è in corso. Come per ogni
                errore non previsto, copertura e report si chiudono lo stesso e i documenti non
                finiti tornano da fare.
        """
        started = time.time()
        print_panel("Ingestion Pipeline", f"Directory: {self.pdf_base_dir}", style="bold cyan")
        report = IngestionReport()
        with documents.exclusive(self.catalog):
            try:
                pdfs = self._todo(self._align(report), report)
                if pdfs:
                    self._ingest_all(pdfs, report)
            except BaseException:
                try:
                    self._close(report, started, stopped=True)
                except (OSError, InfraError, CatalogError) as exc:  # si mostra il primo errore
                    logger.error("chiusura dell'ingest non riuscita: %s", exc)
                raise
            self._close(report, started)
        return report

    def _align(self, report: IngestionReport) -> dict[str, str]:
        """Allinea il catalogo a tutta la cartella dei PDF e rende i file di quella da lavorare."""
        catalog, folder = self.catalog, self._folder()
        if recovered := documents.recover(catalog, "l'ingest è finito senza chiudere"):
            logger.warning("%d documenti lasciati a metà da un ingest interrotto: si rifanno",
                           recovered)
        files = documents.scan(self.pdf_root)
        report.changes = documents.sync(catalog, files, mapping=settings.ingestion.category_mapping)
        report.missing = [p for p in documents.missing(catalog, files)
                          if documents.within(p, folder)]
        files = {p: doc_id for p, doc_id in files.items() if documents.within(p, folder)}
        report.total_on_disk = len(files)
        return files

    def _folder(self) -> str:
        return self.pdf_base_dir.relative_to(self.pdf_root).as_posix()

    def _close(self, report: IngestionReport, started: float, *, stopped: bool = False) -> None:
        """Stati, report e ``coverage.json`` nella cartella del run (se c'è)."""
        documents.recover(self.catalog)
        report.unfinished = documents.unfinished(self.catalog, self._folder())
        report.total_time_seconds = time.time() - started
        self._print_report(report, stopped=stopped)
        if run := runs.current():
            coverage = documents.coverage(self.catalog, run.run_id).to_json() + "\n"
            write_atomic(run.run_dir / "coverage.json", coverage.encode())

    def _todo(self, files: Mapping[str, str], report: IngestionReport) -> list[dict[str, Any]]:
        """I PDF da lavorare, uno per documento: prima quelli senza problemi, poi gli altri, chi ha
        meno tentativi davanti (un ordine fisso lascerebbe sempre indietro gli stessi)."""
        status, tried = documents.statuses(self.catalog), documents.tried(self.catalog)
        found = documents.by_document(files)
        tei_of = documents.tei_of(self.catalog)
        redo = {"pending", "failed_retryable"}
        if self.force:
            redo |= {"done", "failed_permanent"}
        old = documents.outdated(self.catalog, "passages", passages.recipe()) & set(found)
        if old:
            logger.info("Regole dei passaggi cambiate per %d documenti: si rifanno", len(old))
        todo = {doc_id for doc_id in found if status[doc_id] in redo or doc_id in old}
        report.skipped = sum(status[d] == "done" for d in found if d not in todo)
        report.excluded = sum(status[d] == "excluded" for d in found)
        pdfs = [{
            "hash": doc_id,
            "relative_path": paths[0],
            "absolute_path": self.pdf_root / paths[0],
            "filename": Path(paths[0]).name,
            "category": self.catalog.category_of(doc_id),
            "tei_sha256": tei_of[doc_id],
            "alone": tried.get(doc_id, (0, False))[1],
        } for doc_id, paths in found.items() if doc_id in todo]
        return sorted(pdfs, key=lambda pdf: tried.get(pdf["hash"], (0, False)))

    def _ingest_all(self, pdfs: list[dict[str, Any]], report: IngestionReport) -> None:
        """Lavora i PDF uno dopo l'altro, con GROBID che va avanti su quelli dopo."""
        self._grobid = GrobidClient()
        self._failed_in_a_row = 0
        if any(self._saved_tei(pdf) is None for pdf in pdfs):  # se no GROBID non serve
            if version := self._grobid.preflight():
                runs.record_service("grobid", version)
        if self.force:
            documents.redo(self.catalog, [pdf["hash"] for pdf in pdfs])
        logger.info("PDF da processare: %d", len(pdfs))
        with closing(self._grobid_ahead(pdfs)) as results:
            for pdf_info, parsed in progress_bar(results, description="Ingest", total=len(pdfs)):
                try:
                    self._process_single_pdf(pdf_info, parsed, report)
                except Exception as exc:
                    reason = f"{type(exc).__name__}: {exc}"
                    logger.error("pipeline interrotta su '%s': %s", pdf_info["relative_path"],
                                 reason, exc_info=not isinstance(exc, PaperHunterError))
                    try:
                        if isinstance(exc, _NOT_THE_DOCUMENT):
                            documents.recover(self.catalog, reason)
                        else:
                            self._fail(pdf_info, reason, report, permanent=False)
                    except CatalogError as lost:  # l'errore da mostrare resta il primo
                        logger.error("stato di '%s' non scritto: %s", pdf_info["relative_path"],
                                     lost)
                    raise

    def _grobid_ahead(
        self, pdfs: list[dict[str, Any]]
    ) -> Iterator[tuple[dict[str, Any], Future[_Parsed]]]:
        """Ogni PDF con il suo testo, nell'ordine dato.

        Il servizio ne lavora ``rate_limiting.grobid_concurrent`` insieme; per non aspettare il più
        lento se ne prenotano il doppio. Quelli segnati ``alone`` vanno uno alla volta.
        """
        workers = settings.rate_limiting.grobid_concurrent
        pool = ThreadPoolExecutor(workers, thread_name_prefix="grobid")
        waiting: deque[tuple[dict[str, Any], Future[_Parsed]]] = deque()
        todo = deque(pdfs)

        def room() -> bool:
            if not waiting:
                return True
            alone = todo[0]["alone"] or waiting[-1][0]["alone"]
            return not alone and len(waiting) < 2 * workers

        try:
            while todo or waiting:
                while todo and room():
                    pdf_info = todo.popleft()
                    if documents.start(self.catalog, pdf_info["hash"]):
                        waiting.append((pdf_info, pool.submit(self._parse, pdf_info)))
                if waiting:
                    yield waiting.popleft()
        finally:
            self._grobid.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
            running = sum(parsed.running() for _, parsed in waiting)
            if running:
                logger.warning("%d richieste a GROBID ancora aperte: il comando esce quando "
                               "finiscono (al più %s s)", running, self._grobid.timeout)

    def _saved_tei(self, pdf_info: dict[str, Any]) -> bytes | None:
        return tei_store.usable(pdf_info["hash"], self._grobid.expected_version,
                                pdf_info["tei_sha256"])

    def _parse(self, pdf_info: dict[str, Any]) -> _Parsed:
        """Il testo di un PDF, dal TEI salvato o da GROBID (lavora fuori dal thread principale).

        Se GROBID rifiuta il PDF e ``ingestion.fallback_to_pymupdf`` è acceso, il testo viene da
        PyMuPDF.

        Raises:
            GrobidFailure: il PDF non dà un testo.
        """
        path, saved = pdf_info["absolute_path"], self._saved_tei(pdf_info)
        try:
            tei = saved or self._grobid.fetch_tei(path)
            document = parse_tei(tei)
        except GrobidFailure as exc:
            failure = exc
        except etree.XMLSyntaxError as exc:
            failure = GrobidFailure(f"TEI non valido: {exc}", permanent=True)
        except NoText as exc:
            failure = GrobidFailure(str(exc), permanent=True)
        else:
            if saved is None:
                self._check_unchanged(pdf_info)
            return _Parsed(document, tei, saved=saved is not None)
        if not (failure.permanent and settings.ingestion.fallback_to_pymupdf):
            raise failure
        logger.info("%s: %s; provo con PyMuPDF", pdf_info["filename"], failure)
        try:
            document = parse_pdf(path)
        except NoText as exc:
            raise GrobidFailure(f"{failure}; {exc}", permanent=True) from exc
        self._check_unchanged(pdf_info)
        return _Parsed(document, reason=f"testo da PyMuPDF: {failure}")

    @staticmethod
    def _check_unchanged(pdf_info: dict[str, Any]) -> None:
        """Il testo appena letto è di questo documento solo se il file è ancora quello."""
        try:
            same = doc_id_of(pdf_info["absolute_path"]) == pdf_info["hash"]
        except OSError:
            same = False
        if not same:
            raise GrobidFailure("il PDF è cambiato durante l'ingest", permanent=False)

    # ------------------------------------------------------------------
    # Processing singolo PDF
    # ------------------------------------------------------------------

    def _process_single_pdf(
        self,
        pdf_info: dict[str, Any],
        parsed: Future[_Parsed],
        report: IngestionReport,
    ) -> None:
        """Porta un PDF attraverso gli stadi e ne scrive l'esito nel catalogo.

        Args:
            pdf_info: Informazioni del PDF (da ``_todo``).
            parsed: Il suo testo, anche ancora in corso.
            report: Report di ingestion (aggiornato in-place).
        """
        catalog, doc_id = self.catalog, pdf_info["hash"]
        rel_path = pdf_info["relative_path"]
        logger.info("▶ Processing: %s [%s]", rel_path, pdf_info["category"])

        document = self._step_grobid(pdf_info, parsed, report)
        if document is None:
            return

        built = passages.build(document, doc_id)
        length = sum(passage.n_tokens or 0 for passage in built)
        if length < settings.passages.min_tokens:
            self._fail(pdf_info, f"solo {length} token di testo: non è un articolo", report,
                       permanent=True)
            return
        documents.record(catalog, doc_id, "passages", output=passages.save(doc_id, built),
                         recipe=passages.recipe())

        documents.finish(catalog, doc_id)
        report.processed += 1
        report.total_passages += len(built)
        logger.info("✓ Completato: %s → %d passaggi", rel_path, len(built))

    def _fail(self, pdf_info: dict[str, Any], reason: str, report: IngestionReport, *,
              permanent: bool) -> None:
        """Il documento si ferma qui; l'ingest continua con gli altri."""
        documents.fail(self.catalog, pdf_info["hash"], reason, permanent=permanent)
        report.errors += 1
        report.error_details[pdf_info["relative_path"]] = reason
        logger.warning("✗ %s: %s", pdf_info["relative_path"], reason)

    def _step_grobid(
        self,
        pdf_info: dict[str, Any],
        parsed: Future[_Parsed],
        report: IngestionReport,
    ) -> ParsedDocument | None:
        """Il testo del PDF e la sua bibliografia, o None se il documento è fallito.

        Raises:
            GrobidUnavailable: GROBID non risponde più, o ha fallito troppi PDF di fila.
        """
        try:
            result = parsed.result()
        except GrobidFailure as exc:
            if not exc.permanent and not self._grobid.test_connection():
                raise GrobidUnavailable(f"GROBID non risponde più ({exc})") from exc
            report.grobid_stats["failed"] += 1
            self._fail(pdf_info, str(exc), report, permanent=exc.permanent)
            self._failed_in_a_row = 0 if exc.permanent else self._failed_in_a_row + 1
            if self._failed_in_a_row >= settings.grobid.breaker_failures:
                documents.recover(self.catalog)  # quelli in lavorazione non c'entrano
                raise GrobidUnavailable(
                    f"GROBID ha fallito {self._failed_in_a_row} PDF di fila ({exc})") from exc
            return None
        if not result.saved:  # un TEI salvato non dice nulla sul servizio
            self._failed_in_a_row = 0
        report.grobid_stats["fallback" if result.reason else "success"] += 1
        catalog, doc_id, tei = self.catalog, pdf_info["hash"], result.tei
        if tei is not None and not result.saved:
            tei_store.save(doc_id, tei)  # qui e non in ``_parse``: dopo un Ctrl-C quello va avanti
        with catalog.transaction():
            documents.record(catalog, doc_id, "grobid", "partial" if result.reason else "ok",
                             reason=result.reason, output=result.document.to_json())
            if tei is not None:
                documents.set_tei(catalog, doc_id, tei_store.fingerprint(tei),
                                  tei_store.version_of(tei))
            citations.replace(catalog, doc_id, result.document)
        return result.document

    def _print_report(self, report: IngestionReport, *, stopped: bool = False) -> None:
        """Stampa il report finale con tabelle Rich.

        Args:
            report: Report di ingestion completato.
            stopped: L'ingest si è fermato per un errore, che la CLI mostra dopo.
        """
        # Tabella principale
        summary = {
            "PDF su disco": report.total_on_disk,
            "Documenti nuovi o tornati": report.changes.added,
            "Documenti con file spostati": report.changes.moved,
            "Documenti sostituiti": report.changes.replaced,
            "Documenti fatti": report.processed,
            "Documenti già fatti prima": report.skipped,
            "Documenti esclusi dal corpus": report.excluded,
            "File spariti": len(report.missing),
            "Documenti falliti": report.errors,
            "Passaggi scritti": report.total_passages,
            "Tempo totale": f"{report.total_time_seconds:.1f}s",
        }
        print_table("Riepilogo Ingestion", summary)

        # Tabella GROBID
        if any(v > 0 for v in report.grobid_stats.values()):
            print_table("GROBID Stats", report.grobid_stats)

        # Errori
        if report.error_details:
            print_warning(f"{len(report.error_details)} errori durante l'ingestion:")
            for path, error in list(report.error_details.items())[:10]:
                logger.error("  %s: %s", path, error)
            if len(report.error_details) > 10:
                logger.error(
                    "  ... e altri %d errori",
                    len(report.error_details) - 10,
                )

        if report.missing:
            print_warning(
                f"{len(report.missing)} file del corpus non ci sono più ({report.missing[0]}"
                f"{', ...' if len(report.missing) > 1 else ''}): rimettili, o togli i documenti "
                f"con «{corpora.command('corpus remove FILE --reason PERCHÉ')}». L'elenco: "
                f"«{corpora.command('corpus verify')}».")
        if report.unfinished:
            left = ", ".join(f"{status}: {n}" for status, n in report.unfinished.items())
            print_warning(
                f"Ingest incompleto, restano {sum(report.unfinished.values())} documenti "
                f"({left}). «{corpora.command('ingest')}» rifà i pending e i failed_retryable; un "
                "failed_permanent si rifà con --force o si toglie con "
                f"«{corpora.command('corpus remove FILE --reason PERCHÉ')}».")
        elif report.total_on_disk and not stopped and not report.missing:
            print_success(
                f"Ingest completo: {report.processed} documenti fatti ora, {report.skipped} già "
                f"fatti, {report.total_passages} passaggi")
        if report.processed and not stopped:
            print_success("Quale lavoro sia ogni documento lo dice ora "
                          f"«{corpora.command('resolve')}»")
