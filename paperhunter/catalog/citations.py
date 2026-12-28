"""La bibliografia di ogni documento e i punti del testo che la citano (tabelle ``refs`` e
``mentions``), come li dà ``ingestion.tei_parser``."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import TYPE_CHECKING

from paperhunter.attribution.aliases import Mark
from paperhunter.catalog.store import Catalog
from paperhunter.models import DocId, ResolutionLevel, Sid, WorkId

if TYPE_CHECKING:  # l'ingest importa il catalogo, non il contrario
    from paperhunter.ingestion.tei_parser import ParsedDocument


# Ciò che una voce dice dell'opera.
_CONTENT = ("kind", "title", "authors_json", "year", "venue", "doi", "arxiv_id", "url", "raw")


def replace(catalog: Catalog, doc_id: DocId, document: ParsedDocument) -> None:
    """Scrive voci e richiami di un documento al posto di quelli di prima. Una voce che dice le
    stesse cose di prima resta dell'opera che ``resolve`` le ha dato."""
    with catalog.transaction():
        resolved = {tuple(row[name] for name in _CONTENT): (row["work_id"], row["log_id"])
                    for row in catalog._query("SELECT * FROM refs WHERE doc_id = ?", (doc_id,))}
        clear(catalog, doc_id)
        for position, ref in enumerate(document.references):
            content = {"kind": ref.kind, "title": ref.title,
                       "authors_json": json.dumps(ref.authors, ensure_ascii=False),
                       "year": ref.year, "venue": ref.venue, "doi": ref.doi,
                       "arxiv_id": ref.arxiv_id, "url": ref.url, "raw": ref.raw}
            work_id, log_id = resolved.get(tuple(content[name] for name in _CONTENT), (None, None))
            catalog._insert("refs", content | {
                "doc_id": doc_id, "ref_id": ref.ref_id, "position": position,
                "work_id": work_id, "log_id": log_id})
        mentions = ((sentence, callout) for sentence in document.sentences()
                    for callout in sentence.callouts)
        for position, (sentence, callout) in enumerate(mentions):
            catalog._insert("mentions", {
                "doc_id": doc_id, "position": position, "sid": sentence.sid,
                "char_start": callout.start, "char_end": callout.end,
                "marker": sentence.text[callout.start:callout.end],
                "ref_id": callout.ref_id, "link": callout.link})


def clear(catalog: Catalog, doc_id: DocId) -> None:
    """Toglie voci e richiami di un documento."""
    with catalog.transaction():
        for table in ("mentions", "refs"):  # le menzioni rimandano alle voci
            catalog._execute(f"DELETE FROM {table} WHERE doc_id = ?", (doc_id,))


def marks(catalog: Catalog, doc_id: DocId) -> tuple[dict[Sid, list[Mark]], dict[str, WorkId]]:
    """I richiami di ogni frase, anche senza voce, e l'opera di ogni voce riconosciuta."""
    found: dict[Sid, list[Mark]] = defaultdict(list)
    for row in catalog._query("SELECT sid, char_start, char_end, ref_id FROM mentions "
                              "WHERE doc_id = ? ORDER BY position", (doc_id,)):
        found[row["sid"]].append(Mark(row["char_start"], row["char_end"], row["ref_id"]))
    return found, dict(tuple(row) for row in catalog._query(
        "SELECT ref_id, work_id FROM refs WHERE doc_id = ? AND work_id IS NOT NULL", (doc_id,)))


def only_about(catalog: Catalog, work_id: WorkId) -> list[tuple[DocId, Sid]]:
    """Le frasi del corpus che citano quest'opera e nessun'altra."""
    return [(row["doc_id"], row["sid"]) for row in catalog._query(
        "SELECT m.doc_id, m.sid FROM mentions m "
        "LEFT JOIN refs r ON r.doc_id = m.doc_id AND r.ref_id = m.ref_id "
        "WHERE m.doc_id IN (SELECT r.doc_id FROM refs r JOIN documents d USING (doc_id) "
        "WHERE r.work_id = ? AND d.status <> 'excluded') "
        "GROUP BY m.doc_id, m.sid HAVING count(*) = sum(r.work_id = ?) "
        "ORDER BY m.doc_id, min(m.position)", (work_id, work_id))]


def named_by_many(catalog: Catalog) -> set[WorkId]:
    """Le opere ESATTE citate da almeno due lavori del corpus: ``write`` può nominarle con la loro
    fonte anche se il corpus non le ha."""
    return {work_id for work_id, (carriers, _) in cited_by(catalog).items() if len(carriers) > 1}


def cited_by(catalog: Catalog) -> dict[WorkId, tuple[tuple[WorkId, ...], int]]:
    """Ogni opera ESATTA citata dal corpus: quali lavori del corpus la citano (due PDF dello stesso
    lavoro ne fanno uno, con le frasi di quello che ne ha di più) e in quante frasi."""
    carriers: dict[WorkId, set[WorkId]] = defaultdict(set)
    for row in catalog._query(
        "SELECT DISTINCT r.work_id, d.work_id AS carrier FROM refs r "
        "JOIN documents d USING (doc_id) JOIN works w ON w.work_id = r.work_id "
        "WHERE d.status <> 'excluded' AND w.level = ?", (ResolutionLevel.ESATTO.value,)
    ):
        carriers[row["work_id"]].add(row["carrier"])
    most: Counter[tuple[WorkId, WorkId]] = Counter()
    for row in catalog._query(
        "SELECT r.work_id, d.work_id AS carrier, count(DISTINCT m.sid) AS n FROM mentions m "
        "JOIN refs r ON r.doc_id = m.doc_id AND r.ref_id = m.ref_id "
        "JOIN documents d ON d.doc_id = m.doc_id "
        "WHERE d.status <> 'excluded' AND r.work_id IS NOT NULL GROUP BY r.work_id, m.doc_id"
    ):
        pair = row["work_id"], row["carrier"]
        most[pair] = max(most[pair], row["n"])
    return {work_id: (tuple(sorted(found)), sum(most[work_id, carrier] for carrier in found))
            for work_id, found in carriers.items()}
