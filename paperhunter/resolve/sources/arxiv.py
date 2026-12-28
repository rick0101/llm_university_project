"""arXiv: i preprint per id e per titolo, con la data della prima versione, e i loro PDF."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Optional

from lxml import etree

from paperhunter.models import ReasonCode
from paperhunter.resolve.records import Record, SourceError, identifier
from paperhunter.resolve.sources.http import TITLE_WORDS, Answer, Http

SOURCE = "arxiv"

_API = "https://export.arxiv.org/api/query"
_PDF = "https://export.arxiv.org/pdf/"
_INTERVAL_S = 3.0  # quello chiesto dalle condizioni d'uso
BATCH = 100  # id in una richiesta
_FOUND = 10  # quanti lavori si chiedono per un titolo
_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom",
       "search": "http://a9.com/-/spec/opensearch/1.1/"}

_Entries = Optional[list[etree._Element]]


class Arxiv:
    """La fonte arXiv, sopra il trasporto comune."""

    def __init__(self, http: Http) -> None:
        self._http = http

    def by_ids(self, ids: Iterable[str]) -> dict[str, Record]:
        """I preprint con questi id, per id com'è stato chiesto; quelli che non esistono mancano."""
        names = {given: identifier("arxiv", given) for given in ids}
        asked = sorted({name[6:] for name in names.values() if name})
        found: dict[str, Record] = {}
        for start in range(0, len(asked), BATCH):
            found |= self._batch(asked[start:start + BATCH])
        return {given: found[name[6:]] for given, name in names.items()
                if name and name[6:] in found}

    def by_title(self, title: str) -> list[Record]:
        """I preprint che più somigliano a un titolo: sta a chi li chiede dire se uno è quello
        giusto."""
        words = re.findall(r"[^\W_]+", title)[:TITLE_WORDS]
        if not words:
            return []
        # Le parole e non la frase intera: basterebbe un refuso, o un trattino di fine riga, per non
        # trovarla. Col titolo giusto il lavoro è comunque tra i primi.
        answer = self._get({"search_query": " OR ".join(f"ti:{word.lower()}" for word in words),
                            "max_results": _FOUND}, answers=(200,))
        return [_record(entry, answer.day) for entry in answer.content or ()]

    def search(self, query: str, most: int, *, days: float) -> list[Record]:
        """I preprint per una domanda scritta come vuole arXiv, dal più rilevante. ``days``: quanto
        vale una risposta già avuta."""
        answer = self._get({"search_query": query, "max_results": most, "sortBy": "relevance"},
                           answers=(200,), days=days)
        return [_record(entry, answer.day) for entry in answer.content or ()]

    def pdf(self, arxiv_id: str) -> Optional[bytes]:
        """Il PDF dell'ultima versione; None se arXiv non ne ha uno (ritirato)."""
        content = self._http.download(SOURCE, _PDF + arxiv_id, interval=_INTERVAL_S)
        if content is not None and not content.startswith(b"%PDF-"):  # la pagina di un anti-bot
            raise SourceError(ReasonCode.ERROR_NET, f"{SOURCE}: la risposta non è un PDF")
        return content

    def _batch(self, ids: Sequence[str]) -> dict[str, Record]:
        """Un id impossibile (``cs/0299028``: il mese 99) fa rifiutare tutto il lotto: lo si isola
        dividendolo."""
        answer = self._get({"id_list": ",".join(ids), "max_results": len(ids)}, answers=(200, 400))
        if answer.content is None:
            half = len(ids) // 2
            return self._batch(ids[:half]) | self._batch(ids[half:]) if half else {}
        records = (_record(entry, answer.day) for entry in answer.content)
        return {record.key: record for record in records}

    def _get(self, params: Mapping[str, Any], answers: tuple[int, ...],
             days: Optional[float] = None) -> Answer[_Entries]:
        return self._http.get(SOURCE, _API, params, interval=_INTERVAL_S, answers=answers,
                              parse=_entries, days=days)


def _entries(status: int, body: bytes) -> _Entries:
    """I lavori di un feed, None se arXiv ha rifiutato un id. Un feed che ne ha meno di quanti ne
    annuncia è un guasto: chi manca non è detto che non esista."""
    try:
        feed = etree.fromstring(body, etree.XMLParser(resolve_entities=False, no_network=True))
    except etree.XMLSyntaxError as exc:
        raise ValueError(exc) from exc
    counts = [feed.findtext(f"search:{name}", "", _NS) for name in ("totalResults", "itemsPerPage")]
    entries = feed.findall("atom:entry", _NS)
    if any("/api/errors#" in entry.findtext("atom:id", "", _NS) for entry in entries):
        if status == 400 and "#incorrect_id_format" in entries[0].findtext("atom:id", "", _NS):
            return None
        raise ValueError(entries[0].findtext("atom:summary", "", _NS))
    if status != 200 or len(entries) < min(map(int, counts)):
        raise ValueError(f"{len(entries)} lavori su {counts[0]}")
    return entries


def _record(entry: etree._Element, day: str) -> Record:
    def text(path: str) -> str:
        return " ".join(entry.findtext(path, "", _NS).split())

    name = identifier("arxiv", text("atom:id").partition("/abs/")[2])
    arxiv_id = name[6:] if name else ""
    published = text("atom:published")[:10]
    doi = identifier("doi", next(iter(text("arxiv:doi").split()), None))
    return Record(
        source=SOURCE,
        release=day,
        key=arxiv_id,
        title=text("atom:title"),
        authors=tuple(" ".join(name.text.split())
                      for name in entry.iterfind("atom:author/atom:name", _NS)),
        year=int(published[:4]) if published else None,
        venue="arXiv",
        kind="preprint",
        doi=doi[4:] if doi and doi.startswith("doi:") else None,  # quello della versione uscita poi
        arxiv_id=arxiv_id,
        published=published or None,
        abstract=text("atom:summary") or None,
    )
