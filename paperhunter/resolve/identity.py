"""L'esito di una risoluzione nel catalogo: registro, lavoro, versioni, alias.

Il lavoro di un ESATTO prende titolo, autori, anno e BibTeX dalla sua versione preferita, mai dal
PDF. Le versioni restano tutte nella tabella ``versions``: chi ritrova un lavoro per un'altra strada
non ne perde nessuna.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from typing import Any, Optional

from paperhunter.catalog.bibtex import canonicalize
from paperhunter.catalog.store import Catalog
from paperhunter.models import (
    DocId,
    ResolutionLevel,
    ResolutionResult,
    WorkId,
    WorkRecord,
    doc_work_id,
)
from paperhunter.resolve import rules
from paperhunter.resolve.records import Record
from paperhunter.resolve.rules import Query, Verdict, Work
from paperhunter.resolve.sources.dblp_bibtex import compose
from paperhunter.resolve.versions import first_public_date, names_of, ordered

SOURCE, REFRESH = "resolve", "refresh"  # nel registro delle risoluzioni

_COLUMNS = ("source", "key", "release", "title", "authors_json", "year", "venue", "kind", "doi",
            "arxiv_id", "published", "abstract", "bibtex")


def known(catalog: Catalog, work: Work) -> list[WorkId]:
    """I lavori del catalogo che hanno uno degli identificatori di ``work``, dal più titolato: prima
    chi ha un PDF nel corpus, poi il più vecchio."""
    found = {catalog.resolve_alias(name) for name in names_of(work)} - {None}
    return sorted(found, key=lambda work_id: _seniority(catalog.get_work(work_id)))


def _seniority(work: WorkRecord) -> tuple:
    return not work.in_corpus, int(work.log_id), work.work_id


def versions(catalog: Catalog, work_id: WorkId) -> Work:
    """Le versioni con cui un lavoro è nel catalogo, dalla preferita."""
    return ordered(_stored(catalog, "WHERE work_id = ?", work_id))


def all_versions(catalog: Catalog) -> Iterator[Record]:
    """Le versioni di ogni lavoro del catalogo."""
    return _stored(catalog)


def _stored(catalog: Catalog, which: str = "", *values: str) -> Iterator[Record]:
    for row in catalog._query(f"SELECT {', '.join(_COLUMNS)} FROM versions {which}", values):
        yield Record(authors=tuple(json.loads(row["authors_json"])), **{
            name: row[name] for name in _COLUMNS if name != "authors_json"})


def write(catalog: Catalog, query: Query, verdict: Verdict, doc_id: Optional[DocId] = None,
          refs: Iterable[tuple[DocId, str]] = ()) -> ResolutionResult:
    """Scrive un esito e, se è ESATTO, il lavoro; lo assegna al documento ``doc_id`` e alle voci
    ``refs`` (documento, ``ref_id``)."""
    exact = verdict.level is ResolutionLevel.ESATTO
    with catalog.transaction():
        work_id = _single(catalog, verdict.works[0]) if exact else None
        log_id = catalog.log_resolution(
            source=SOURCE, level=verdict.level, reason=verdict.reason, rule=verdict.rule,
            ruleset=rules.RULESET, work_id=work_id, doc_id=doc_id,
            ts=_now(), detail=_detail(query, verdict))
        if exact:
            put(catalog, work_id, verdict.works[0], log_id, doc_id)
        elif doc_id is not None:
            _put_provisional(catalog, query, verdict.level, log_id, doc_id)
        for ref in refs:
            catalog._execute("UPDATE refs SET work_id = ?, log_id = ? "
                             "WHERE doc_id = ? AND ref_id = ?", (work_id, log_id, *ref))
    return ResolutionResult(
        level=verdict.level, reason=verdict.reason, work_id=work_id, rule=verdict.rule,
        ruleset=rules.RULESET, log_id=log_id,
        candidates=[] if exact else [names_of(work)[0] for work in verdict.works])


def update(catalog: Catalog, work: Work) -> None:
    """Nuove versioni di un lavoro già ESATTO."""
    with catalog.transaction():
        work_id = _single(catalog, work)
        log_id = catalog.log_resolution(
            source=REFRESH, level=ResolutionLevel.ESATTO, work_id=work_id, ruleset=rules.RULESET,
            ts=_now(), detail={"versions": _names(work)})
        put(catalog, work_id, work, log_id)


def _single(catalog: Catalog, work: Work) -> WorkId:
    """Il ``work_id`` del lavoro: quello che ha già, o il primo dei suoi identificatori. Se il
    catalogo ne ha più d'uno per lo stesso lavoro, li fonde."""
    first, *others = known(catalog, work) or [names_of(work)[0]]
    for other in others:
        catalog.merge(other, into=first)
    return first


def put(catalog: Catalog, work_id: WorkId, work: Work, log_id: str,
        doc_id: Optional[DocId] = None) -> None:
    """Scrive un lavoro ESATTO con le sue versioni. La chiave BibTeX, una volta emessa, resta."""
    current = catalog.get_work(work_id)
    best = work[0]
    key = catalog.key_for(work_id, authors=best.authors, year=best.year, title=best.title)
    record = WorkRecord(
        work_id=work_id, level=ResolutionLevel.ESATTO, title=best.title,
        authors=list(best.authors), year=best.year, venue=best.venue, bibtex_key=key,
        first_public_date=first_public_date(work),
        abstract=next((version.abstract for version in work if version.abstract), None),
        bibtex_sha256=hashlib.sha256(bibtex(best, key).encode()).hexdigest(),
        doc_ids=sorted({*(current.doc_ids if current else ()), *([doc_id] if doc_id else ())}),
        in_corpus=bool(doc_id or (current and current.in_corpus)),
        ruleset=rules.RULESET,
        log_id=current.log_id if current and current.ruleset == rules.RULESET else log_id)
    catalog.put_work(record)
    for name in names_of(work):
        if name != work_id:
            catalog.add_alias(name, work_id, source=SOURCE)
    if set(work) != set(versions(catalog, work_id)):
        catalog._execute("DELETE FROM versions WHERE work_id = ?", (work_id,))
        for version in work:
            values: dict[str, Any] = {name: getattr(version, name) for name in _COLUMNS
                                      if name != "authors_json"}
            catalog._insert("versions", values | {
                "work_id": work_id,
                "authors_json": json.dumps(version.authors, ensure_ascii=False)})


def _put_provisional(catalog: Catalog, query: Query, level: ResolutionLevel, log_id: str,
                     doc_id: DocId) -> None:
    """Un documento non riconosciuto tiene il suo lavoro provvisorio, con ciò che dice il PDF."""
    work_id = doc_work_id(doc_id)
    catalog.put_work(WorkRecord(
        work_id=work_id, level=level, title=query.title or catalog.get_work(work_id).title,
        authors=list(query.authors), year=query.year, in_corpus=True, doc_ids=[doc_id],
        ruleset=rules.RULESET, log_id=log_id))


def bibtex(record: Record, key: str) -> str:
    """La voce BibTeX di una versione, in forma canonica e con la chiave del catalogo."""
    entry = record.bibtex
    if entry is None:
        kind = {"conference": "inproceedings", "other": "misc"}.get(record.kind, "article")
        venue = f"arXiv preprint arXiv:{record.arxiv_id}" if record.source == "arxiv" else (
            record.venue or "")
        link = (f"https://doi.org/{record.doi}" if record.source == "crossref"
                else f"https://arxiv.org/abs/{record.arxiv_id}")
        entry = compose(kind, record.key, {
            "author": record.authors, "title": [record.title], "year": [str(record.year)],
            "booktitle" if kind == "inproceedings" else "journal": [venue], "ee": [link]}, {},
            doi=record.doi if record.source == "crossref" else None,
            eprint=record.arxiv_id if record.source == "arxiv" else None)
    return canonicalize(re.sub(r"\{[^,]*,", lambda _: f"{{{key},", entry, count=1))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _names(work: Work) -> list[str]:
    return [f"{record.source}:{record.key}" for record in work]


def _detail(query: Query, verdict: Verdict) -> dict[str, Any]:
    if verdict.level is ResolutionLevel.ESATTO:
        detail = {"versions": _names(verdict.works[0])}
        if verdict.rule == rules.BY_TITLE and (query.arxiv_id or query.doi):
            # L'identificatore scritto nella voce era di un altro lavoro, o di nessuno.
            detail["discarded"] = [name for name in (query.arxiv_id, query.doi) if name]
        return detail
    if not verdict.works:
        return {}
    detail = {"candidates": [names_of(work)[0] for work in verdict.works]}
    keys = [record.key for record in verdict.works[0] if record.source == "dblp"]
    return {"candidate": keys[0], **detail} if keys else detail  # lo legge ``corpus release``
