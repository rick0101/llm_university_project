"""``paperhunter resolve``: l'identità dei documenti del corpus e delle opere che citano.

Prima i documenti, poi le voci delle bibliografie: ciò che è uguale in più voci si chiede una volta
sola, e prima chi ha un identificatore, perché chi ha solo il titolo si riconosca da lui. In rete si
cercano solo le opere che il survey può nominare: per una che il corpus non ha ci vogliono due
lavori che la citino, e in una frase che parla solo di lei. Ogni esito si scrive subito, quindi un
comando interrotto riprende da dove era.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Hashable, Iterator
from dataclasses import replace
from pathlib import Path
from sqlite3 import Row
from typing import Optional

from paperhunter.catalog.acquisition import RETRACTED, acquisitions, remove
from paperhunter.catalog.store import Catalog
from paperhunter.config import settings
from paperhunter.ingestion import passages, tei_store
from paperhunter.ingestion.tei_parser import parse_tei
from paperhunter.models import (
    REASONS_RETRY,
    DocId,
    PassagePayloadV4,
    ReasonCode,
    ResolutionLevel,
    WorkId,
)
from paperhunter.resolve import opening
from paperhunter.resolve.identity import SOURCE, versions
from paperhunter.resolve.records import identifier, title_form
from paperhunter.resolve.resolver import Resolver
from paperhunter.resolve.rules import RULESET, Query
from paperhunter.utils.logging_setup import get_logger

logger = get_logger(__name__)

_EVERY = 500  # voci tra un avviso di avanzamento e l'altro
# Citata da tanti lavori, un'opera si cerca anche se nessuna frase parla solo di lei: può essere una
# di quelle che al corpus mancano (``expansion.snowball``).
_MANY = 4
_RETRY = ", ".join(f"'{reason.value}'" for reason in sorted(REASONS_RETRY))
_EXACT = ResolutionLevel.ESATTO.value


def run(catalog: Catalog, resolver: Resolver, *, refresh: bool = False) -> list[WorkId]:
    """Risolve ciò che manca: mai provato, o fermato da un guasto di rete; e i documenti rimasti
    senza un lavoro certo con le regole di prima.

    Con ``refresh`` riprova ogni non ESATTO e aggiorna le versioni degli ESATTI; rende quelli la cui
    versione citata non c'è più in DBLP.
    """
    documents = dict(_documents(catalog, refresh))
    logger.info("Documenti da risolvere: %d", len(documents))
    # Con un guasto di arXiv, un lavoro trovato altrove resta senza la data e l'abstract.
    undated = dict(catalog._query(
        "SELECT arxiv_id, work_id FROM versions WHERE arxiv_id IS NOT NULL AND work_id NOT IN "
        "(SELECT work_id FROM versions WHERE source = 'arxiv')"))
    known = resolver.prefetch(documents.values(), undated)
    old = {undated[arxiv_id] for arxiv_id in undated.keys() & known}
    if refresh:
        old.update(row["work_id"] for row in catalog._query(
            "SELECT work_id FROM works WHERE level = ?", (_EXACT,)))
    lost = [work_id for work_id in sorted(old)
            # Un aggiornamento può averlo già unito a un altro.
            if catalog.get_work(work_id) and not resolver.refresh(work_id)]
    for doc_id, query in documents.items():
        resolver.settle(query, doc_id)
    _drop_retracted(catalog, resolver)
    references = _references(catalog, refresh)  # adesso si sa quali sono dei documenti
    logger.info("Voci da risolvere: %d diverse, di cui %d da non cercare in rete",
                len(references), sum(query.alone for query, _ in references))
    resolver.prefetch(query for query, _ in references)
    for done, (query, places) in enumerate(references, start=1):
        resolver.settle(query, refs=places)
        if done % _EVERY == 0:
            logger.info("Voci: %d di %d", done, len(references))
    return lost


def _drop_retracted(catalog: Catalog, resolver: Resolver) -> None:
    """Toglie dal corpus chi è stato ritirato: un survey non si regge su di lui. Chi ne era già
    uscito e c'è di nuovo l'ha rimesso una persona, e resta."""
    doi_of = {}
    for doc_id, work_id in catalog._query(
            "SELECT doc_id, work_id FROM documents WHERE status = 'done' AND doc_id NOT IN "
            "(SELECT doc_id FROM acquisition_events WHERE kind = 'removed')"):
        # Conta la versione che si cita: di un'altra può esserci solo una ristampa ritirata.
        if (known := versions(catalog, work_id)) and known[0].doi:
            doi_of[doc_id] = known[0].doi
    gone = resolver.retracted(sorted({*doi_of.values()}))
    for doc_id, doi in doi_of.items():
        if doi in gone:
            title = catalog.get_work(catalog.work_for_doc(doc_id)).title
            remove(catalog, doc_id, reason=RETRACTED)
            logger.warning("Tolto dal corpus, perché è stato ritirato: %s (doi:%s)", title, doi)


def counts(catalog: Catalog) -> dict[str, Counter[tuple[str, str]]]:
    """Documenti ingeriti e voci del catalogo per livello e motivo."""
    documents = catalog._query(
        "SELECT w.level, l.reason FROM documents d JOIN works w USING (work_id) "
        "LEFT JOIN resolution_log l ON l.log_id = (SELECT max(log_id) FROM resolution_log "
        "WHERE doc_id = d.doc_id AND source = ?) WHERE d.status = 'done'", (SOURCE,))
    references = catalog._query(
        "SELECT l.level, l.reason FROM refs r LEFT JOIN resolution_log l USING (log_id) "
        "JOIN documents d ON d.doc_id = r.doc_id WHERE r.kind = 'paper' "
        "AND d.status <> 'excluded'")
    return {name: Counter((row["level"] or ResolutionLevel.NON_RISOLTO.value, row["reason"] or "—")
                          for row in rows)
            for name, rows in (("documenti", documents), ("voci", references))}


def untried(catalog: Catalog) -> int:
    """Quanti documenti ingeriti ``resolve`` non ha ancora provato: loro, o una voce della loro
    bibliografia."""
    return catalog._query(
        "SELECT count(*) FROM documents d JOIN works w USING (work_id) WHERE d.status = 'done' AND "
        "(w.level <> ? AND NOT EXISTS (SELECT 1 FROM resolution_log l WHERE l.doc_id = d.doc_id "
        "AND l.source = ?) OR EXISTS (SELECT 1 FROM refs r WHERE r.doc_id = d.doc_id "
        "AND r.kind = 'paper' AND r.log_id IS NULL))", (_EXACT, SOURCE))[0][0]


# ============================================================================
# Che cosa risolvere
# ============================================================================

def _documents(catalog: Catalog, refresh: bool) -> Iterator[tuple[DocId, Query]]:
    """I documenti già ingeriti da risolvere, con ciò che il PDF dice di sé.

    Se il PDF non ha un identificatore vale quello della ricerca che l'ha trovato: il titolo che lo
    deve confermare viene comunque dal PDF.
    """
    rows = catalog._query(
        "SELECT d.doc_id FROM documents d JOIN works w USING (work_id) "
        "LEFT JOIN resolution_log l ON l.log_id = CAST(w.log_id AS INTEGER) "
        "WHERE d.status = 'done' AND w.level <> ? "
        f"AND (? OR l.source IS NOT ? OR l.ruleset <> ? OR l.reason IN ({_RETRY})) "
        "ORDER BY l.source IS ?, d.doc_id",  # prima i mai provati
        (_EXACT, refresh, SOURCE, RULESET, SOURCE))
    if not rows:
        return
    found = acquisitions(catalog)
    for (doc_id,) in rows:
        record = found[doc_id].record
        tei = tei_store.read(doc_id)
        if tei is not None:
            document = parse_tei(tei)
            query = Query(document.title, document.authors, document.year, document.doi,
                          document.arxiv_id)
        else:
            query = Query(raw=_opening(doc_id))
        printed = identifier("arxiv", query.arxiv_id)
        if printed and printed == identifier("arxiv", record.get("arxiv_id")):
            query = replace(query, fetched=True)
        if not query.doi and not query.arxiv_id:
            query = replace(query, doi=record.get("doi"), arxiv_id=record.get("arxiv_id"))
        if query.year is None and record.get("published"):
            query = replace(query, year=int(record["published"][:4]))
        yield doc_id, replace(query, opening=_first_pages(catalog, doc_id))


def _first_pages(catalog: Catalog, doc_id: DocId) -> str:
    """Il testo delle prime pagine del suo PDF; vuoto se il file non c'è più."""
    for (path,) in catalog._query("SELECT path FROM document_files WHERE doc_id = ? "
                                  "ORDER BY role <> 'canonical', path", (doc_id,)):
        try:
            return opening.first_pages(
                (Path(settings.ingestion.pdf_base_dir) / path).read_bytes()) or ""
        except OSError:
            continue
    return ""


def _opening(doc_id: DocId) -> Optional[str]:
    """L'inizio del testo di un documento che GROBID non ha saputo leggere."""
    try:
        with open(passages.path_of(doc_id), encoding="utf-8") as lines:
            return PassagePayloadV4.from_json(next(lines, "")).text
    except OSError:
        return None


def _references(catalog: Catalog, refresh: bool) -> list[tuple[Query, list[tuple[DocId, str]]]]:
    """Le voci da risolvere, ognuna coi posti in cui compare. Una che il survey non nominerebbe
    (``Query.alone``) si riguarda quando non è più vero, o se intanto si è riconosciuto un lavoro
    con quel nome. I DOI si chiedono a cento per volta, e basta che la citino in due; un titolo da
    solo, e Crossref ci mette 6 secondi."""
    rows = catalog._query(
        "SELECT r.*, d.work_id AS carrier, l.reason, "
        f"r.log_id IS NULL OR l.reason IN ({_RETRY}) OR (? AND r.work_id IS NULL) AS wanted "
        "FROM refs r JOIN documents d USING (doc_id) "
        "LEFT JOIN resolution_log l ON l.log_id = r.log_id "
        "WHERE r.kind = 'paper' AND d.status <> 'excluded' "
        "ORDER BY r.log_id IS NOT NULL, coalesce(r.doi, r.arxiv_id) IS NULL, r.doc_id, r.position",
        (refresh,))
    known = {name for version in catalog._query("SELECT title, doi, arxiv_id FROM versions")
             for name in _names(version)}
    # Le voci di cui c'è una frase che parla solo di loro.
    told = {tuple(row) for row in catalog._query(
        "SELECT doc_id, min(ref_id) FROM mentions GROUP BY doc_id, sid "
        "HAVING count(*) = count(ref_id) AND count(DISTINCT ref_id) = 1")}
    carriers: defaultdict[str, set[WorkId]] = defaultdict(set)
    tellers: defaultdict[str, set[WorkId]] = defaultdict(set)
    for row in rows:
        for name in _names(row):
            carriers[name].add(row["carrier"])
            if (row["doc_id"], row["ref_id"]) in told:
                tellers[name].add(row["carrier"])
    queries: dict[Hashable, Query] = {}
    places: defaultdict[Hashable, list[tuple[DocId, str]]] = defaultdict(list)
    for row in rows:
        names, named = _names(row), bool(row["doi"] or row["arxiv_id"])
        citing, telling = (max((len(found[name]) for name in names), default=2)
                           for found in (carriers, tellers))
        alone = citing < 2 or not named and telling < 2 and citing < _MANY
        if not (row["wanted"] or row["reason"] == ReasonCode.ALONE.value and (
                not alone or names & known)):
            continue
        query = Query(row["title"], tuple(json.loads(row["authors_json"])), row["year"], row["doi"],
                      row["arxiv_id"], row["raw"] if named else None, alone=alone)
        same = (title_form(query.title or "") or query.title, query.authors, query.year,
                query.doi, query.arxiv_id, query.raw)
        queries.setdefault(same, query)
        places[same].append((row["doc_id"], row["ref_id"]))
    return [(queries[same], places[same]) for same in queries]


def _names(row: Row) -> set[str]:
    """Come si riconosce lo stesso lavoro in due voci: il titolo e gli identificatori."""
    return set(filter(None, (title_form(row["title"] or ""), identifier("doi", row["doi"]),
                             identifier("arxiv", row["arxiv_id"]))))
