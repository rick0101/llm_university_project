"""``paperhunter corpus release``: l'elenco del corpus, pubblicabile senza PDF, e la bibliografia.

``corpus_release.csv`` ha una riga per documento non ``excluded``, in ordine di ``doc_id``, senza
percorsi né motivi scritti a mano; ``corpus_release.json`` (``corpus_release/1``) ha il suo sha256 e
i conteggi. Stesso catalogo → stessi byte: nessuna data di oggi.

Gli identificatori di un lavoro ESATTO sono quelli verificati del catalogo. Per gli altri sono
quelli dati dalla ricerca che ha trovato il documento e, per un CANDIDATO, la chiave DBLP da
riverificare: indizi, da leggere con ``level``.

``references.bib`` ha la voce di ogni lavoro ESATTO del corpus, e di quelli che ``write`` può
nominare senza averli (``citations.named_by_many``), in ordine di chiave: è quella della versione
che si cita. ``references_dblp_manifest.json`` dice, chiave per chiave, da quale record viene e
l'impronta della voce: è ciò che l'export LaTeX confronta con le citazioni.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from paperhunter.catalog import citations
from paperhunter.catalog.acquisition import Acquisition, acquisitions
from paperhunter.catalog.bib_file import RECORD_URL, bib_text
from paperhunter.catalog.store import Catalog
from paperhunter.errors import CatalogError
from paperhunter.models import CorpusRelease, ResolutionLevel
from paperhunter.resolve.identity import bibtex, versions
from paperhunter.utils.logging_setup import get_logger

logger = get_logger(__name__)

CSV_NAME, JSON_NAME = "corpus_release.csv", "corpus_release.json"
BIB_NAME, MANIFEST_NAME = "references.bib", "references_dblp_manifest.json"
COLUMNS = (
    "doc_id", "work_id", "level", "bibtex_key", "arxiv_id", "doi", "dblp_key", "title", "year",
    "published", "category", "acquired_via", "acquired_at", "found_in",
)


def _exact_ids(catalog: Catalog, work_id: str) -> dict[str, str]:
    """Gli identificatori verificati di un lavoro ESATTO: il ``work_id`` e i suoi alias."""
    rows = catalog._query("SELECT alias FROM aliases WHERE work_id = ? ORDER BY alias", (work_id,))
    found: dict[str, str] = {}
    for name in [work_id, *(row["alias"] for row in rows)]:
        scheme, _, value = name.partition(":")
        found.setdefault(scheme, value)
    return found


def _candidate_dblp_key(catalog: Catalog, log_id: str) -> str | None:
    """La chiave DBLP di un CANDIDATO, dalla sua riga di ``resolution_log``."""
    rows = catalog._query("SELECT detail FROM resolution_log WHERE log_id = ?", (log_id,))
    return json.loads(rows[0]["detail"]).get("candidate") if rows else None


def _row(catalog: Catalog, doc_id: str, acquired: Acquisition) -> dict[str, Any]:
    work = catalog.get_work(catalog.work_for_doc(doc_id))
    record, title = acquired.record, work.title
    if work.level is ResolutionLevel.ESATTO:
        ids = _exact_ids(catalog, work.work_id)
    else:
        ids = {"arxiv": record.get("arxiv_id"), "doi": record.get("doi")}
        if work.level is ResolutionLevel.CANDIDATO:
            ids["dblp"] = _candidate_dblp_key(catalog, work.log_id)
        else:  # il titolo del catalogo è solo il nome del file
            title = record.get("title") or title
    return {
        "doc_id": doc_id, "work_id": work.work_id, "level": work.level.value,
        "bibtex_key": work.bibtex_key, "arxiv_id": ids.get("arxiv"), "doi": ids.get("doi"),
        "dblp_key": ids.get("dblp"), "title": " ".join(title.split()), "year": work.year,
        "published": work.first_public_date or record.get("published"),
        "category": catalog.category_of(doc_id), "acquired_via": acquired.via,
        "acquired_at": (acquired.ts or "")[:10], "found_in": record.get("source"),
    }


def _bibliography(catalog: Catalog, rows: list[dict[str, Any]]) -> tuple[str, str]:
    """``references.bib`` e il manifest, per i lavori ESATTI di ``rows`` e quelli da nominare."""
    entries: list[str] = []
    manifest: dict[str, dict[str, Any]] = {}
    without = []
    works = {row["work_id"] for row in rows} | citations.named_by_many(catalog)
    for key, work_id in sorted((work.bibtex_key, work.work_id) for work in map(
            catalog.get_work, works) if work.bibtex_key):
        work, found = catalog.get_work(work_id), versions(catalog, work_id)
        if not found:  # ``resolve`` ne scrive sempre una
            without.append(work_id)
            continue
        cited, entry = found[0], bibtex(found[0], key)
        dblp, url = cited.source == "dblp", RECORD_URL[cited.source] + cited.key
        entries.append(entry)
        manifest[key] = {
            "verified": True, "work_id": work_id, "source": cited.source, "url": url,
            "release": cited.release, "title": cited.title, "doi": cited.doi,
            "dblp_key": cited.key if dblp else None, "dblp_url": url if dblp else None,
            "bibtex_origin": "dblp_dump" if dblp else "composed_from_record",
            "bibtex_sha256": hashlib.sha256(entry.encode("utf-8")).hexdigest(),
            "ruleset": work.ruleset, "log_id": work.log_id,
        }
    if without:
        logger.warning("%d lavori ESATTI senza un record bibliografico, fuori da %s: %s",
                       len(without), BIB_NAME, ", ".join(without))
    return bib_text(entries), json.dumps(manifest, ensure_ascii=False, indent=2,
                                         sort_keys=True) + "\n"


def release(catalog: Catalog, out_dir: str | Path) -> CorpusRelease:
    """Scrive i quattro file in ``out_dir``, al posto di quelli di una release precedente."""
    with catalog.transaction():  # una sola fotografia del catalogo
        rows = [_row(catalog, doc_id, acquired)
                for doc_id, acquired in acquisitions(catalog).items()]
        bib, manifest = _bibliography(catalog, rows)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = buffer.getvalue().encode("utf-8")

    def count(column: str) -> dict[str, int]:
        return dict(sorted(Counter(row[column] for row in rows).items()))

    document = CorpusRelease(
        csv_file=CSV_NAME, csv_sha256=hashlib.sha256(data).hexdigest(), columns=list(COLUMNS),
        documents=len(rows), by_level=count("level"), by_category=count("category"),
        by_acquisition=count("acquired_via"),
    )
    out = Path(out_dir)
    try:
        out.mkdir(parents=True, exist_ok=True)
        for name, content in ((CSV_NAME, data), (JSON_NAME, document.to_json().encode("utf-8")),
                              (BIB_NAME, bib.encode("utf-8")),
                              (MANIFEST_NAME, manifest.encode("utf-8"))):
            partial = out / f"{name}.partial"
            partial.write_bytes(content)
            os.replace(partial, out / name)
    except OSError as exc:
        raise CatalogError(f"{out}: release non scritta ({exc})") from exc
    return document
