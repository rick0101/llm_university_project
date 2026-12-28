"""``paperhunter corpus fetch``: da arXiv i PDF delle opere approvate nelle liste (``proposals``).

Uno alla volta, coi tempi che arXiv chiede. Un PDF entra nel catalogo appena scaricato, da
ingerire; nel registro resta la lista che l'ha voluto. Un'opera che su arXiv non c'è, o non si è
potuta scaricare, vale solo per la sua identità, col motivo; al prossimo giro si riprova.

Le sezioni del survey cercano per categoria: un'opera dello snowballing prende quella che hanno più
spesso i lavori del corpus che la citano. Le survey correlate ne hanno una loro. Senza una categoria
non si scarica: il survey non la troverebbe.
"""

from __future__ import annotations

import hashlib
import sqlite3
from collections import Counter
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path
from typing import NamedTuple, Optional

from paperhunter.catalog.acquisition import (
    UNCATEGORIZED,
    VIA_UNKNOWN,
    acquisitions,
    check_category,
    decided,
    now,
)
from paperhunter.catalog.citations import cited_by
from paperhunter.catalog.store import Catalog
from paperhunter.errors import InfraError
from paperhunter.expansion.proposals import Kind
from paperhunter.models import WorkId
from paperhunter.resolve.identity import versions
from paperhunter.resolve.records import SourceError
from paperhunter.resolve.sources.arxiv import Arxiv
from paperhunter.utils.files import sanitize_filename, write_atomic
from paperhunter.utils.logging_setup import get_logger

logger = get_logger(__name__)

NO_PREPRINT = "su arXiv non c'è"
NO_PDF = "arXiv non ne ha il PDF"
NO_CATEGORY = ("senza categoria: rilancia «resolve», che collega chi la cita, o indicane una con "
               "--category")
REMOVED = "il suo PDF è stato tolto dal corpus: lo riammette «corpus add FILE --reason PERCHÉ»"
_GIVE_UP = 3  # guasti di fila prima di fermare tutto


class Wanted(NamedTuple):
    """Un'opera approvata che non ha ancora un PDF, e il record della lista che l'ha voluta."""

    record: sqlite3.Row
    arxiv_id: Optional[str]
    category: Optional[str]


def wanted(catalog: Catalog, kinds: Mapping[str, Kind]) -> list[Wanted]:
    """Le opere approvate e non ancora scaricate; in fondo quelle che non ci sono riuscite.

    Una già scaricata e poi tolta dal corpus non torna: l'ha deciso chi l'ha tolta.
    """
    found: dict[WorkId, Wanted] = {}
    cited = cited_by(catalog)
    not_a_topic = {UNCATEGORIZED} | {kind.category for kind in kinds.values()}
    for name, kind in kinds.items():
        approved = decided(catalog, name)
        for row in catalog._query(
            "SELECT r.* FROM search_records r JOIN search_sessions s USING (session_id) "
            "WHERE s.kind = ? AND r.decision = 'relevant' ORDER BY s.started_at, r.idx", (name,)
        ):
            work_id = catalog.resolve_alias(row["work_id"]) or row["work_id"]
            work = catalog.get_work(work_id)
            if approved.get(work_id) != "relevant" or work is None or work.in_corpus:
                continue
            found[work_id] = Wanted(row, row["arxiv_id"] or next(
                (record.arxiv_id for record in versions(catalog, work_id) if record.arxiv_id),
                None), kind.category or _category(
                    catalog, cited.get(work_id, ((), 0))[0], not_a_topic))
    for row in catalog._query("SELECT work_id FROM search_records WHERE work_id IS NOT NULL AND "
                              "download IN ('downloaded', 'duplicate')"):
        found.pop(catalog.resolve_alias(row["work_id"]) or row["work_id"], None)
    return sorted(found.values(), key=lambda want: want.record["download"] == "failed")


def _category(catalog: Catalog, carriers: Iterable[WorkId],
              skipped: Collection[Optional[str]]) -> Optional[str]:
    """La categoria più frequente tra i documenti di questi lavori."""
    found = Counter(catalog.category_of(doc_id) for carrier in carriers
                    for doc_id in catalog.get_work(carrier).doc_ids)
    return min(found.keys() - skipped, key=lambda name: (-found[name], name), default=None)


def fetch(catalog: Catalog, arxiv: Arxiv, wants: list[Wanted], *, pdf_dir: str | Path,
          mapping: Mapping[str, str], category: Optional[str] = None) -> Counter[str]:
    """Scarica e registra; rende quante opere per esito: ``downloaded``, ``duplicate`` (il PDF era
    già nel corpus) o il motivo per cui non si è potuto.

    ``category``: per tutte, invece della loro.

    Raises:
        InfraError: arXiv non risponde, o il file non si può scrivere.
    """
    if category is not None:
        check_category(catalog, category, mapping)
    folder_of = {name: folder for folder, name in mapping.items()}
    done: Counter[str] = Counter()
    failures = 0
    for n, want in enumerate(wants, start=1):
        name = category or want.category
        content, error = None, NO_CATEGORY if want.arxiv_id else NO_PREPRINT
        if want.arxiv_id and name:
            try:
                content, error, failures = arxiv.pdf(want.arxiv_id), NO_PDF, 0
            except SourceError as exc:
                failures, error = failures + 1, str(exc)
        if content is None:
            _outcome(catalog, want, "failed", error=error)
            done[error] += 1
        else:
            done[_register(catalog, want, content, Path(pdf_dir), folder_of.get(name, name),
                           name)] += 1
        logger.info("Opere: %d di %d", n, len(wants))
        if failures == _GIVE_UP:
            raise InfraError(f"arXiv non risponde ({error}): rilancia più tardi, chi è già stato "
                             "scaricato resta")
    return done


def _register(catalog: Catalog, want: Wanted, content: bytes, pdf_dir: Path, folder: str,
              category: str) -> str:
    """Scrive il PDF e lo mette nel catalogo; rende l'esito del record."""
    doc_id = hashlib.sha256(content).hexdigest()
    if catalog._query("SELECT 1 FROM documents WHERE doc_id = ?", (doc_id,)):
        via = acquisitions(catalog).get(doc_id)
        if via is None:
            _outcome(catalog, want, "failed", error=REMOVED)
            return REMOVED
        outcome = "downloaded" if via.via == VIA_UNKNOWN else "duplicate"
        _outcome(catalog, want, outcome, doc_id=doc_id, arxiv_id=want.arxiv_id)
        return outcome
    title = want.record["title"]
    taken = {row["path"] for row in catalog._query("SELECT path FROM document_files")}
    for name in (title, f"{want.arxiv_id} {title}", f"{doc_id[:16]} {title}"):
        path = pdf_dir / folder / f"{sanitize_filename(name)}.pdf"
        relative = path.relative_to(pdf_dir).as_posix()
        # Libero: né di un altro documento, anche se il file non c'è più, né di un altro PDF.
        if relative not in taken and (
                not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() == doc_id):
            break
    write_atomic(path, content)
    with catalog.transaction():
        catalog.add_document(doc_id, files=[relative], title=title,
                             category=category, source="corpus_fetch", ts=now())
        _outcome(catalog, want, "downloaded", doc_id=doc_id, arxiv_id=want.arxiv_id)
    return "downloaded"


def _outcome(catalog: Catalog, want: Wanted, download: str, **fields: Optional[str]) -> None:
    values = {"error": None, "download": download, **fields}
    with catalog.transaction():
        catalog._execute(
            f"UPDATE search_records SET {', '.join(f'{name} = ?' for name in values)} "
            "WHERE session_id = ? AND idx = ?",
            (*values.values(), want.record["session_id"], want.record["idx"]))
