"""Dove si cercano i paper.

Ogni fonte ha ``NAME``, il nome da mostrare, e ``find``: i paper per una domanda, dal più
rilevante. Una che non risponde solleva ``SourceError``. Passano tutte dal trasporto delle fonti
bibliografiche, che ne rispetta i tempi e per un giorno ricorda le risposte.
"""

from __future__ import annotations

import json
import re
from calendar import monthrange
from collections.abc import Callable, Iterable
from typing import Any, Optional, Protocol

from paperhunter import config
from paperhunter.errors import ConfigError
from paperhunter.models import Paper, ReasonCode, SourceType
from paperhunter.resolve.records import Record, SourceError, identifier, plain
from paperhunter.resolve.sources import arxiv
from paperhunter.resolve.sources.http import Http
from paperhunter.utils.logging_setup import get_logger

logger = get_logger(__name__)

_DAYS = 1  # poi si chiede di nuovo: di paper ne escono ogni giorno
# Le parole che l'indice di arXiv non ha (quelle di Lucene): con una di loro non si trova niente.
_STOP = frozenset("a an and are as at be but by for if in into is it no not of on or such that the "
                  "their then there these they this to was will with".split())


class Source(Protocol):
    """``since`` e ``until`` sono giorni ISO, compresi; vuoti se non c'è un limite."""

    NAME: str

    def find(self, query: str, most: int, since: str, until: str) -> list[Paper]: ...


class Arxiv:
    NAME = "ArXiv"

    def __init__(self, http: Http) -> None:
        self._arxiv = arxiv.Arxiv(http)

    def find(self, query: str, most: int, since: str, until: str) -> list[Paper]:
        parts = [" AND ".join(f'all:"{term}"' if " " in term else f"all:{term}"
                              for term in _terms(query)),
                 " OR ".join(f"cat:{name}" for name in config.settings.search.arxiv_categories)]
        if not parts[0]:
            return []
        if since or until:
            first, last = ((day or default).replace("-", "") for day, default in (
                (since, "1991-01-01"), (until, "2999-12-31")))
            parts.append(f"submittedDate:[{first}0000 TO {last}2359]")
        # Senza parentesi il limite di date varrebbe solo per l'ultima parola.
        asked = " AND ".join(f"({part})" for part in parts if part)
        return [_preprint(record, SourceType.ARXIV)
                for record in self._arxiv.search(asked, most, days=_DAYS)]


class OpenAlex:
    """Ogni disciplina (https://help.openalex.org); qui solo i paper che hanno un PDF libero: non i
    libri, le tesi, le correzioni, i dati."""

    NAME = "OpenAlex"
    _URL = "https://api.openalex.org/works"
    _LIMITS = ("is_oa:true", "has_pdf_url:true", "is_retracted:false",
               "type:article|preprint|review|conference-paper|book-chapter|report|data-paper|"
               "software-paper")
    _FIELDS = ("id,doi,display_name,publication_date,ids,authorships,locations,"
               "abstract_inverted_index")

    def __init__(self, http: Http) -> None:
        self._http = http

    def find(self, query: str, most: int, since: str, until: str) -> list[Paper]:
        limits = [*self._LIMITS, *(f"{name}_publication_date:{day}" for name, day in (
            ("from", since), ("to", until)) if day)]
        key = config.settings.openalex_api_key
        try:
            return self._http.get(
                "openalex", self._URL, {"search": query, "filter": ",".join(limits),
                                        "per_page": most, "select": self._FIELDS},
                interval=1.0, parse=_all("results", self._paper), days=_DAYS,
                headers={"Authorization": f"Bearer {key}"} if key else None).content
        except SourceError as exc:
            if exc.reason is not ReasonCode.ERROR_RATE or key:
                raise
            raise SourceError(exc.reason, f"{exc}: finite le domande gratis di oggi? Con "
                              "OPENALEX_API_KEY nel .env sono dieci volte tante") from exc

    @staticmethod
    def _paper(work: dict[str, Any]) -> Optional[Paper]:
        free = [place for place in work["locations"] or () if place["is_oa"] and place["pdf_url"]]
        if not free or not work["display_name"]:
            return None
        # Un archivio dà il PDF a chiunque; un editore spesso solo a un browser.
        free.sort(key=lambda place: (place["source"] or {}).get("type") != "repository")
        pages = [(work["ids"] or {}).get("arxiv"), *(place["landing_page_url"] for place in free)]
        words = sorted((place, word) for word, places in (
            work["abstract_inverted_index"] or {}).items() for place in places)
        return _paper(
            SourceType.OPENALEX, work["display_name"], work["doi"] or work["id"],
            authors=[one["author"]["display_name"] for one in work["authorships"] or ()],
            abstract=" ".join(word for _, word in words), published=work["publication_date"],
            pdf_urls=filter(None, [(work["ids"] or {}).get("pmcid"),
                                   *(place["pdf_url"] for place in free)]), doi=work["doi"],
            arxiv_id=next((found[1] for page in pages if (
                found := re.search(r"arxiv\.org/abs/(\S+)", page or ""))), None))


class SemanticScholar:
    NAME = "Semantic Scholar"
    _URL = "https://api.semanticscholar.org/graph/v1/paper/search"
    _FIELDS = "title,authors,abstract,url,externalIds,publicationDate,openAccessPdf"

    def __init__(self, http: Http) -> None:
        self._http = http

    def find(self, query: str, most: int, since: str, until: str) -> list[Paper]:
        # Non ha una sintassi, e una parola col trattino non la trova.
        params: dict[str, Any] = {"query": re.sub(r'[-"\s]+', " ", query).strip(), "limit": most,
                                  "fields": self._FIELDS}
        if since or until:
            params["publicationDateOrYear"] = f"{since}:{until}"
        return self._http.get(
            "semantic scholar", self._URL, params, interval=1.0, days=_DAYS,
            slowdown=3.0,  # frena spesso, e per poco
            parse=_all("data", self._paper),
            headers={"x-api-key": config.settings.semantic_scholar_api_key}).content

    @staticmethod
    def _paper(work: dict[str, Any]) -> Optional[Paper]:
        ids, pdf = work["externalIds"] or {}, (work["openAccessPdf"] or {}).get("url")
        pmc = ids.get("PubMedCentral")
        if not work["title"] or not (pdf or pmc or "ArXiv" in ids):
            return None
        return _paper(
            SourceType.SEMANTIC_SCHOLAR, work["title"],
            f"https://doi.org/{ids['DOI']}" if ids.get("DOI") else work["url"],
            authors=[one["name"] for one in work["authors"] or ()], abstract=work["abstract"],
            published=work["publicationDate"],
            pdf_urls=filter(None, [pmc and f"https://pmc.ncbi.nlm.nih.gov/articles/PMC{pmc}", pdf]),
            doi=ids.get("DOI"), arxiv_id=ids.get("ArXiv"))


class HuggingFace:
    """La sua pagina dice quali paper; tutto il resto lo sa arXiv, dove stanno tutti."""

    NAME = "Hugging Face"
    _URL = "https://huggingface.co/papers"

    def __init__(self, http: Http) -> None:
        self._http, self._arxiv = http, arxiv.Arxiv(http)

    def find(self, query: str, most: int, since: str, until: str) -> list[Paper]:
        ids = self._http.get("hugging face", self._URL, {"q": query}, interval=1.0, days=_DAYS,
                             parse=self._ids).content
        return [_preprint(record, SourceType.HUGGINGFACE)
                for record in self._arxiv.by_ids(ids[:most]).values()
                if since <= (record.published or "") <= (until or "9")]

    @staticmethod
    def _ids(_: int, body: bytes) -> list[str]:
        page = body.decode()
        if "/papers" not in page:
            raise ValueError("non è la pagina dei paper")
        return list(dict.fromkeys(re.findall(r"/papers/(\d{4}\.\d{4,5})", page)))


SOURCES = {"arxiv": Arxiv, "openalex": OpenAlex, "semantic_scholar": SemanticScholar,
           "huggingface": HuggingFace}


def chosen(http: Http) -> list[Source]:
    """Le fonti di ``search.sources``. Semantic Scholar senza una chiave frena quasi subito, e non
    si usa.

    Raises:
        ConfigError: non ne resta nessuna.
    """
    names = list(dict.fromkeys(config.settings.search.sources))
    if "semantic_scholar" in names and not config.settings.semantic_scholar_api_key:
        names.remove("semantic_scholar")
        logger.info("Semantic Scholar non si usa: manca SEMANTIC_SCHOLAR_API_KEY nel .env")
    if not names:
        raise ConfigError("nessuna fonte da interrogare: search.sources ha solo semantic_scholar, "
                          "che vuole SEMANTIC_SCHOLAR_API_KEY nel .env")
    return [SOURCES[name](http) for name in names]


def days(first: Optional[str], last: Optional[str]) -> tuple[str, str]:
    """Il primo e l'ultimo giorno di ``--date-from`` e ``--date-to``, che possono essere un mese."""
    if first and len(first) == 7:
        first += "-01"
    if last and len(last) == 7:
        last += f"-{monthrange(int(last[:4]), int(last[5:]))[1]}"
    return first or "", last or ""


def _terms(query: str) -> list[str]:
    """Le espressioni fra virgolette e le parole di una domanda, senza segni né parole vuote."""
    terms = []
    for phrase, words in re.findall(r'"([^"]*)"|([^"]+)', query):
        # «PM2.5» e «Alzheimer's» sono una parola: a pezzi, arXiv non trova più niente.
        found = re.findall(r"[^\W_]+(?:[-.'][^\W_]+)*", (phrase or words).replace("’", "'"))
        terms += [" ".join(found)] if phrase else [
            word for word in found if word.lower() not in _STOP]
    return [term for term in terms if term]


def _all(where: str, paper: Callable[[dict[str, Any]], Optional[Paper]]
         ) -> Callable[[int, bytes], list[Paper]]:
    """Come leggere una risposta: ``paper`` di ogni voce dell'elenco che sta in ``where`` (una
    ricerca senza risultati può non averlo). Una forma inattesa è un guasto della fonte."""
    def read(_: int, body: bytes) -> list[Paper]:
        try:
            return [one for work in json.loads(body).get(where) or () if (one := paper(work))]
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"{type(exc).__name__} {exc}") from exc
    return read


def _preprint(record: Record, source: SourceType) -> Paper:
    return _paper(source, record.title, f"https://arxiv.org/abs/{record.arxiv_id}",
                  authors=record.authors, abstract=record.abstract, published=record.published,
                  pdf_urls=(), doi=record.doi, arxiv_id=record.arxiv_id)


def _paper(source: SourceType, title: str, url: str, *,
           authors: Iterable[Optional[str]], abstract: Optional[str], published: Optional[str],
           pdf_urls: Iterable[str], doi: Optional[str], arxiv_id: Optional[str]) -> Paper:
    """Un paper coi testi puliti e gli identificatori in forma normale: il DOI di un preprint è il
    suo id arXiv."""
    ids = dict(name.split(":", 1) for name in (
        identifier("doi", doi), identifier("arxiv", arxiv_id)) if name)
    return Paper(source=source, title=plain(title), url=url,
                 authors=[name for name in map(plain, authors) if name], abstract=plain(abstract),
                 pdf_urls=list(dict.fromkeys(pdf_urls)), published_date=published,
                 doi=ids.get("doi"), arxiv_id=ids.get("arxiv"))
