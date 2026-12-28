"""I documenti durante l'ingest: cartella dei PDF e catalogo allineati, stati, stadi, verifica.

Un documento è ``done`` solo se ogni stadio ha dato un risultato. ``pending`` e
``failed_retryable`` si rifanno al prossimo ingest, e così i ``done`` i cui passaggi sono di regole
che sono cambiate (``outdated``); ``failed_permanent`` solo se lo si chiede,
``excluded`` mai. Un ``pending`` con un ``last_error`` era in lavorazione quando un ingest si è
fermato, e la causa può essere lui. ``doc_stages`` descrive l'ultimo tentativo.

I percorsi sono relativi alla cartella dei PDF della config; un documento è il suo contenuto, quindi
un file spostato resta lo stesso documento e un file riscritto diventa un altro.
"""

from __future__ import annotations

import hashlib
import os
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from paperhunter import corpora
from paperhunter.catalog import citations
from paperhunter.catalog.acquisition import (
    acquisitions,
    category_from_path,
    is_pdf,
    now,
    remove,
    title_from_path,
)
from paperhunter.catalog.keys import doc_id_of
from paperhunter.catalog.schema import DOCUMENT_STATUSES, STAGE_OUTCOMES
from paperhunter.catalog.store import Catalog
from paperhunter.errors import CatalogError, PaperHunterError
from paperhunter.models import Coverage, DocId, DocumentFailure, StageCoverage

STAGES = ("grobid", "passages")
"""Gli stadi dell'ingest, in ordine."""

_REPLACED = "file sostituito: "


@contextmanager
def exclusive(catalog: Catalog) -> Iterator[None]:
    """Un solo ingest, resolve o cleanup alla volta su un catalogo; il secondo si rifiuta."""
    import fcntl

    path = f"{catalog.path}.lock"
    try:
        lock = open(path, "w")
    except OSError as exc:
        raise CatalogError(f"{path}: {exc}") from exc
    with lock:  # si libera anche se il processo muore
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise PaperHunterError(
                f"un altro comando sta usando il catalogo {catalog.path}") from exc
        except OSError as exc:
            raise CatalogError(f"{path}: {exc}") from exc
        yield


# ============================================================================
# Cartella dei PDF
# ============================================================================

def scan(pdf_dir: str | Path) -> dict[str, DocId]:
    """Ogni PDF di ``pdf_dir``: percorso → ``doc_id``.

    Un file o una cartella che non si legge ferma tutto: saltarlo vorrebbe dire perderlo.
    """
    def stop(exc: OSError) -> None:
        raise exc  # os.walk salta in silenzio una cartella illeggibile

    found = {}
    try:
        for folder, _, names in os.walk(pdf_dir, onerror=stop):
            for path in (Path(folder, name) for name in names if is_pdf(name)):
                if path.is_file():
                    found[path.relative_to(pdf_dir).as_posix()] = doc_id_of(path)
    except OSError as exc:
        raise CatalogError(f"{pdf_dir}: PDF non leggibile ({exc})") from exc
    return dict(sorted(found.items()))


def within(path: str, folder: str) -> bool:
    """Se un percorso relativo sta in ``folder`` (``"."``: tutta la cartella dei PDF)."""
    return folder == "." or path.startswith(f"{folder}/")


def by_document(files: Mapping[str, DocId]) -> dict[DocId, list[str]]:
    """I percorsi di ogni documento."""
    paths: dict[DocId, list[str]] = defaultdict(list)
    for path, doc_id in files.items():
        paths[doc_id].append(path)
    return dict(paths)


@dataclass(frozen=True)
class Changes:
    """Cosa è cambiato nella cartella dall'ultima volta (documenti): entrati nel corpus (nuovi o
    tornati), con file spostati, usciti perché sostituiti."""

    added: int = 0
    moved: int = 0
    replaced: int = 0


def sync(catalog: Catalog, files: Mapping[str, DocId], *, mapping: Mapping[str, str]) -> Changes:
    """Allinea il catalogo ai ``files`` di ``scan``.

    Un documento che non ha più il suo file resta nel catalogo (``missing``). Esce dal corpus solo
    se sotto lo stesso nome ora c'è un altro contenuto, che ne eredita la categoria; se il suo PDF
    torna, torna anche lui.
    """
    found, ts = by_document(files), now()
    added = moved = replaced = 0
    with catalog.transaction():
        known = {row["path"]: row["doc_id"]
                 for row in catalog._query("SELECT path, doc_id FROM document_files")}
        documents = {row[0] for row in catalog._query("SELECT doc_id FROM documents")}
        rewritten = {path: known[path] for path, doc_id in files.items()
                     if known.get(path, doc_id) != doc_id}
        _forget(catalog, rewritten)
        rows = by_document({p: d for p, d in known.items() if p not in rewritten})
        for doc_id, paths in found.items():
            if doc_id not in documents:
                before = next((rewritten[p] for p in paths if p in rewritten), None)
                category = catalog.category_of(before) if before else None
                catalog.add_document(
                    doc_id, files=paths, title=title_from_path(paths[0]), source="ingest", ts=ts,
                    category=category or category_from_path(paths[0], mapping))
                added += 1
                continue
            have = set(rows.get(doc_id, ()))
            gone = have - set(paths)
            new = [p for p in paths if p not in have]
            _forget(catalog, gone)
            for path in new:
                catalog._insert("document_files",
                                {"path": path, "doc_id": doc_id, "role": "duplicate"})
            _choose_canonical(catalog, doc_id)
            if not have and _was_replaced(catalog, doc_id):
                catalog._execute("UPDATE documents SET status = 'pending', last_error = NULL "
                                 "WHERE doc_id = ?", (doc_id,))
                added += 1
            else:
                moved += bool(gone or new)
        for path, doc_id in rewritten.items():
            if doc_id in found:
                continue
            if rows.get(doc_id):
                _choose_canonical(catalog, doc_id)
            elif catalog.work_for_doc(doc_id) is not None:
                remove(catalog, doc_id, reason=f"{_REPLACED}{path}")
                replaced += 1
    return Changes(added=added, moved=moved, replaced=replaced)


def _was_replaced(catalog: Catalog, doc_id: DocId) -> bool:
    """Se è fuori dal corpus solo perché ``sync`` aveva trovato altro al suo posto."""
    last = catalog._query(
        "SELECT reason FROM acquisition_events WHERE doc_id = ? AND kind = 'removed' "
        "ORDER BY event_id DESC LIMIT 1", (doc_id,))
    return (catalog.work_for_doc(doc_id) is None and bool(last)
            and last[0]["reason"].startswith(_REPLACED))


def missing(catalog: Catalog, files: Mapping[str, DocId]) -> list[str]:
    """I file dei documenti del corpus che non sono tra i ``files`` di ``scan``."""
    return [row["path"] for row in catalog._query(
        "SELECT path FROM document_files JOIN documents USING (doc_id) "
        "WHERE status <> 'excluded' ORDER BY path") if row["path"] not in files]


def _forget(catalog: Catalog, paths: Iterable[str]) -> None:
    for path in paths:
        catalog._execute("DELETE FROM document_files WHERE path = ?", (path,))


def _choose_canonical(catalog: Catalog, doc_id: DocId) -> None:
    """Dà un file canonico al documento che l'ha perso."""
    catalog._execute(
        "UPDATE document_files SET role = 'canonical' WHERE path = "
        "(SELECT min(path) FROM document_files WHERE doc_id = ?) AND NOT EXISTS "
        "(SELECT 1 FROM document_files WHERE doc_id = ? AND role = 'canonical')", (doc_id, doc_id))


def delete_file(catalog: Catalog, pdf_dir: str | Path, path: str, *, reason: str) -> None:
    """Cancella un PDF (percorso relativo). Se era l'ultima copia di un documento, il documento
    esce dal corpus con il motivo; un file che il catalogo non conosce si cancella e basta."""
    with catalog.transaction():
        rows = catalog._query("SELECT doc_id FROM document_files WHERE path = ?", (path,))
        if rows:
            doc_id = rows[0]["doc_id"]
            if catalog._query("SELECT 1 FROM document_files WHERE doc_id = ? AND path <> ?",
                              (doc_id, path)):
                _forget(catalog, [path])
                _choose_canonical(catalog, doc_id)
            elif catalog.work_for_doc(doc_id) is not None:
                remove(catalog, doc_id, reason=reason)
        Path(pdf_dir, path).unlink()  # per ultimo: se non si cancella, il catalogo non cambia


# ============================================================================
# Stati e stadi
# ============================================================================

def recover(catalog: Catalog, reason: Optional[str] = None) -> int:
    """Rimette da fare i documenti lasciati a metà. ``reason``: perché l'ingest si è fermato, se la
    causa potrebbe essere uno di loro."""
    return catalog._execute(
        "UPDATE documents SET status = 'pending', last_error = ? WHERE status = 'processing'",
        (None if reason is None else _one_line(reason),)).rowcount


def tried(catalog: Catalog) -> dict[DocId, tuple[int, bool]]:
    """I documenti che hanno già dato problemi: i tentativi fatti, e se è un sospetto, cioè se
    durante l'ultimo si è fermato l'ingest."""
    return {row["doc_id"]: (row["attempts"], row["status"] == "pending") for row in catalog._query(
        "SELECT doc_id, attempts, status FROM documents WHERE last_error IS NOT NULL "
        "AND status IN ('pending', 'failed_retryable', 'failed_permanent')")}


def redo(catalog: Catalog, doc_ids: Iterable[DocId]) -> None:
    """Rimette da fare anche i documenti già ``done`` o falliti per sempre."""
    with catalog.transaction():
        for doc_id in doc_ids:
            catalog._execute("UPDATE documents SET status = 'pending', last_error = NULL "
                             "WHERE doc_id = ? AND status NOT IN ('pending', 'excluded')",
                             (doc_id,))


def outdated(catalog: Catalog, stage: str, recipe: str) -> set[DocId]:
    """I documenti ``done`` in cui lo stadio è stato fatto con altre regole."""
    return {row["doc_id"] for row in catalog._query(
        "SELECT doc_id FROM documents JOIN doc_stages USING (doc_id) "
        "WHERE status = 'done' AND stage = ? AND recipe IS NOT ?", (stage, recipe))}


def statuses(catalog: Catalog) -> dict[DocId, str]:
    """Lo stato di ogni documento."""
    return dict(tuple(row) for row in catalog._query("SELECT doc_id, status FROM documents"))


# ``excluded`` non si tocca nemmeno a ingest in corso: ``corpus remove`` può arrivare quando vuole.

def start(catalog: Catalog, doc_id: DocId) -> bool:
    """Comincia un tentativo: ciò che aveva dato quello prima non vale più, tranne la bibliografia,
    che resta finché non ce n'è un'altra. ``False`` se nel frattempo il documento è uscito dal
    corpus."""
    with catalog.transaction():
        catalog._execute("DELETE FROM doc_stages WHERE doc_id = ?", (doc_id,))
        set_tei(catalog, doc_id)
        return catalog._execute(
            "UPDATE documents SET status = 'processing', attempts = attempts + 1, "
            "last_error = NULL WHERE doc_id = ? AND status <> 'excluded'", (doc_id,)).rowcount == 1


def record(catalog: Catalog, doc_id: DocId, stage: str, outcome: str = "ok", *,
           reason: Optional[str] = None, output: Optional[str] = None,
           recipe: Optional[str] = None) -> None:
    """L'esito di uno stadio, con quali regole (``recipe``); di ``output``, ciò che ha prodotto,
    resta l'impronta."""
    digest = hashlib.sha256(output.encode("utf-8", "surrogatepass")).hexdigest() if output else None
    catalog._insert("doc_stages", {
        "doc_id": doc_id, "stage": stage, "outcome": outcome,
        "reason": None if reason is None else _one_line(reason),
        "output_sha256": digest, "recipe": recipe, "ts": now()})


def _one_line(reason: str) -> str:
    return " ".join(reason.split())[:500] or "motivo ignoto"


def set_tei(catalog: Catalog, doc_id: DocId, sha256: Optional[str] = None,
            grobid_version: Optional[str] = None) -> None:
    """Il TEI da cui viene il testo del documento (nessuno: ``None``)."""
    catalog._execute("UPDATE documents SET tei_sha256 = ?, grobid_version = ? WHERE doc_id = ?",
                     (sha256, grobid_version, doc_id))


def tei_of(catalog: Catalog) -> dict[DocId, Optional[str]]:
    """L'impronta del TEI da cui viene il testo di ogni documento."""
    return dict(tuple(row) for row in catalog._query("SELECT doc_id, tei_sha256 FROM documents"))


def finish(catalog: Catalog, doc_id: DocId) -> None:
    """Il documento ha passato tutti gli stadi."""
    catalog._execute("UPDATE documents SET status = 'done' "
                     "WHERE doc_id = ? AND status <> 'excluded'", (doc_id,))


def fail(catalog: Catalog, doc_id: DocId, reason: str, *, permanent: bool) -> None:
    """Il documento si ferma al primo stadio che non ha ancora un esito. Se è per sempre non è un
    articolo, e non ha una bibliografia."""
    with catalog.transaction():
        passed = {row[0] for row in catalog._query(
            "SELECT stage FROM doc_stages WHERE doc_id = ?", (doc_id,))}
        record(catalog, doc_id, next(s for s in STAGES if s not in passed), "failed",
               reason=reason)
        if permanent:
            citations.clear(catalog, doc_id)
        catalog._execute("UPDATE documents SET status = ?, last_error = ? "
                         "WHERE doc_id = ? AND status <> 'excluded'",
                         ("failed_permanent" if permanent else "failed_retryable",
                          _one_line(reason), doc_id))


# ============================================================================
# Conteggi e verifica
# ============================================================================

def unfinished(catalog: Catalog, folder: str = ".") -> dict[str, int]:
    """Stato → quanti documenti con un file in ``folder`` non sono né ``done`` né ``excluded``."""
    left = {row["doc_id"]: row["status"] for row in catalog._query(
        "SELECT doc_id, status, path FROM documents JOIN document_files USING (doc_id) "
        "WHERE status NOT IN ('done', 'excluded')") if within(row["path"], folder)}
    return dict(sorted(Counter(left.values()).items()))


def counts(catalog: Catalog) -> dict[str, Any]:
    """Documenti del corpus: totale, per categoria e per stato."""
    corpus = {d: s for d, s in statuses(catalog).items() if s != "excluded"}
    return {
        "total": len(corpus),
        "by_category": dict(sorted(Counter(
            catalog.category_of(doc_id) or "" for doc_id in corpus).items())),
        "by_status": dict(sorted(Counter(corpus.values()).items())),
    }


def publication_dates(catalog: Catalog) -> dict[str, str]:
    """La data di pubblicazione dei file di cui si conosce: la prima uscita del lavoro, quella della
    ricerca o, se non c'è di meglio, l'anno."""
    acquired = acquisitions(catalog)
    dates = {}
    for row in catalog._query(
        "SELECT path, doc_id, first_public_date, CAST(year AS TEXT) AS year "
        "FROM document_files JOIN documents USING (doc_id) JOIN works USING (work_id)"
    ):
        found = acquired.get(row["doc_id"])
        date = (row["first_public_date"] or (found.record.get("published") if found else None)
                or row["year"])
        if date:
            dates[row["path"]] = date
    return dates


def coverage(catalog: Catalog, run_id: str) -> Coverage:
    """Fin dove è arrivato ogni documento del catalogo, e perché i falliti si sono fermati."""
    with catalog.transaction():  # una sola fotografia
        by_status = Counter(statuses(catalog).values())
        stages = catalog._query(
            "SELECT stage, outcome, count(*) AS n FROM doc_stages JOIN documents USING (doc_id) "
            "WHERE status <> 'excluded' GROUP BY stage, outcome")
        failures = catalog._query(
            "SELECT doc_id, path, status, stage, reason FROM documents "
            "JOIN doc_stages USING (doc_id) LEFT JOIN "
            "(SELECT doc_id, path FROM document_files WHERE role = 'canonical') USING (doc_id) "
            "WHERE status IN ('failed_retryable', 'failed_permanent') AND outcome = 'failed' "
            "ORDER BY doc_id")
    by_stage = {stage: dict.fromkeys(STAGE_OUTCOMES, 0)
                for stage in dict.fromkeys((*STAGES, *(row["stage"] for row in stages)))}
    for row in stages:
        by_stage[row["stage"]][row["outcome"]] = row["n"]
    try:
        return Coverage(
            run_id=run_id, created_at=now(),
            documents=by_status.total() - by_status["excluded"],
            by_status={status: by_status[status] for status in DOCUMENT_STATUSES},
            by_stage={stage: StageCoverage(**outcomes) for stage, outcomes in by_stage.items()},
            failures=[DocumentFailure(**dict(row)) for row in failures],
        )
    except ValueError as exc:
        raise CatalogError(f"{catalog.path}: stati e stadi non tornano "
                           f"(«{corpora.command('corpus verify')}»): {exc}") from exc


def verify(catalog: Catalog, pdf_dir: str | Path) -> list[str]:
    """Le differenze tra cartella dei PDF, catalogo e stadi: una riga ciascuna, vuoto se tornano."""
    files = scan(pdf_dir)
    with catalog.transaction():
        damage = [row[0] for row in catalog._query("PRAGMA integrity_check") if row[0] != "ok"]
        damage += [f"riga orfana in {row[0]}" for row in catalog._query("PRAGMA foreign_key_check")]
        known = {row["path"]: row["doc_id"]
                 for row in catalog._query("SELECT path, doc_id FROM document_files")}
        status, gone = statuses(catalog), missing(catalog, files)
        canonical = {row[0] for row in catalog._query(
            "SELECT doc_id FROM document_files WHERE role = 'canonical'")}
        stages: dict[DocId, dict[str, str]] = defaultdict(dict)
        for row in catalog._query("SELECT doc_id, stage, outcome FROM doc_stages"):
            stages[row["doc_id"]][row["stage"]] = row["outcome"]
    problems = [f"catalogo danneggiato: {text}" for text in damage]
    problems += [f"file non nel catalogo: {path}" for path in files if path not in known]
    problems += [f"contenuto cambiato: {path}" for path, doc_id in files.items()
                 if known.get(path, doc_id) != doc_id]
    problems += [f"file sparito: {path}" for path in gone]
    for doc_id, state in sorted(status.items()):
        if state == "excluded":
            continue
        name, outcomes = f"documento {doc_id[:16]}", stages[doc_id]
        if doc_id not in canonical:
            problems.append(f"{name}: nessun file canonico")
        if state == "processing":
            problems.append(f"{name}: lasciato a metà da un ingest interrotto (o in corso)")
        elif state == "done" and (set(outcomes) != set(STAGES) or "failed" in outcomes.values()):
            problems.append(f"{name}: «done» senza tutti gli stadi")
        elif state.startswith("failed") and "failed" not in outcomes.values():
            problems.append(f"{name}: «{state}» senza uno stadio fallito")
    return problems
