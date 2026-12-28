"""Una ricerca su disco: che cosa si è chiesto, che cosa si è trovato e a che punto è ogni paper.

Si salva a ogni passo: una interrotta riprende da lì, senza rifare né ripagare ciò che è fatto. La
legge anche il registro del catalogo (``acquisition.session_from_checkpoint``), con quelle scritte
prima della v4, che qui non si riprendono. Accanto c'è la stessa ricerca da leggere, in Markdown.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, PrivateAttr

from paperhunter import config, corpora
from paperhunter.catalog.keys import family
from paperhunter.models import Paper
from paperhunter.resolve.records import identifier, title_form
from paperhunter.utils.files import write_atomic

logger = logging.getLogger(__name__)

VERSION = 2  # le ricerche di prima non ce l'hanno

Status = Literal["pending", "relevant", "not_relevant", "downloaded", "download_failed",
                 "dedup_skipped", "reserve"]
_SAID = {"downloaded": "Scaricati", "download_failed": "Non scaricati",
         "relevant": "Da scaricare", "reserve": "Di riserva", "pending": "Senza un giudizio",
         "dedup_skipped": "Già nel corpus", "not_relevant": "Fuori tema"}


class Request(BaseModel):
    """Che cosa si chiede: due richieste uguali sono la stessa ricerca."""

    keywords: str = ""  # vuoto: le domande le propone un modello
    criteria: str = ""
    max_results: int  # per domanda e per fonte
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    topic: str
    scope: str

    @property
    def adds(self) -> str:
        """I criteri, come seguono tema e scope nei prompt."""
        return f"\n\nWho asked for this search adds: {self.criteria}" if self.criteria else ""


class Params(Request):
    output_dir: str


class Query(BaseModel):
    """Una domanda alle fonti."""

    text: str
    aim: str = ""  # perché, secondo chi l'ha proposta
    found: dict[str, int] = Field(default_factory=dict)  # quanti ne ha dati ogni fonte


class Found(Paper):
    """Un paper trovato, e a che punto è."""

    queries: list[int] = Field(default_factory=list)  # le domande che l'hanno trovato
    status: Status = "pending"
    relevance: Optional[Literal["core", "adjacent", "off"]] = None
    relevance_reasoning: Optional[str] = None
    download_path: Optional[str] = None
    download_from: Optional[str] = None  # da dove viene il PDF
    download_error: Optional[str] = None


class Meta(BaseModel):
    total_found: int = 0
    sources_queried: list[str] = Field(default_factory=list)  # quelle che hanno risposto
    errors: list[str] = Field(default_factory=list)
    screening_models: list[str] = Field(default_factory=list)


class Search(BaseModel):
    """Una ricerca: si cambia, e poi si salva."""

    version: Literal[2] = VERSION
    search_id: str
    params: Params
    created_at: datetime
    phase: Literal["searching", "filtering", "filter_complete", "downloading",
                   "complete"] = "searching"
    search_meta: Meta = Field(default_factory=Meta)
    queries: list[Query] = Field(default_factory=list)
    widened: bool = False  # il secondo giro di domande è deciso
    papers: list[Found] = Field(default_factory=list)

    _names: dict[str, Found] = PrivateAttr(default_factory=dict)

    def model_post_init(self, _: Any) -> None:
        for paper in self.papers:
            self._learn(paper)

    @classmethod
    def new(cls, request: Request, folder: Path) -> Search:
        return cls(search_id=corpora.slug(folder.name) or "search",
                   params=Params(**request.model_dump(), output_dir=str(folder)),
                   created_at=datetime.now().replace(microsecond=0))

    @property
    def path(self) -> Path:
        return Path(config.settings.search.checkpoint_dir) / (
            f"{self.search_id}-{self.created_at:%Y%m%dT%H%M%S}.json")

    def save(self) -> None:
        self.search_meta.total_found = len(self.papers)
        self.search_meta.sources_queried = list(dict.fromkeys(
            name for query in self.queries for name in query.found))
        write_atomic(self.path, self.model_dump_json(indent=1).encode())

    def add(self, paper: Paper, query: int) -> bool:
        """Mette nell'elenco un paper trovato da una domanda; vero se è nuovo. Uno che c'è già, con
        lo stesso id arXiv, DOI o titolo e primo autore, prende da questo ciò che gli manca."""
        same = next((self._names[name] for name in names_of(paper) if name in self._names), None)
        found = same or Found(**paper.model_dump())
        if same is None:
            self.papers.append(found)
        else:
            for field in ("abstract", "arxiv_id", "doi", "published_date"):
                if not getattr(found, field):
                    setattr(found, field, getattr(paper, field))
            found.pdf_urls = list(dict.fromkeys([*found.pdf_urls, *paper.pdf_urls]))
        if query not in found.queries:
            found.queries.append(query)
        self._learn(found)
        return same is None

    def _learn(self, paper: Found) -> None:
        for name in names_of(paper):
            self._names.setdefault(name, paper)

    def having(self, *status: Status) -> list[Found]:
        return [paper for paper in self.papers if paper.status in status]

    def show(self) -> Path:
        """La ricerca da leggere: le domande, e i paper secondo com'è andata."""
        asked = self.params
        lines = [f"# Ricerca del {self.created_at:%Y-%m-%d %H:%M}", "", f"- Tema: {asked.topic}"]
        lines += [f"- {name}: {value}" for name, value in (
            ("Criteri", asked.criteria), ("Usciti dal", asked.date_from),
            ("Usciti fino al", asked.date_to), ("PDF in", asked.output_dir),
            *(("Guasti", error) for error in self.search_meta.errors)) if value]
        lines += ["", "## Domande", ""]
        for n, query in enumerate(self.queries, 1):
            answers = ", ".join(f"{name} {many}" for name, many in query.found.items())
            lines.append(f"{n}. {query.text} ({answers or 'senza risposta'})"
                         + (f": {query.aim}" if query.aim else ""))
        for status, said in _SAID.items():
            if papers := self.having(status):
                lines += ["", f"## {said} ({len(papers)})", "", *map(_line, papers)]
        path = self.path.with_suffix(".md")
        write_atomic(path, ("\n".join(lines) + "\n").encode())
        return path


def _line(paper: Found) -> str:
    year = f"{paper.published_date.year}, " if paper.published_date else ""
    asked = f"domand{'a' if len(paper.queries) == 1 else 'e'} " + ", ".join(
        str(n + 1) for n in paper.queries)
    why = "; ".join(filter(None, (paper.relevance_reasoning, paper.download_error)))
    return f"- [{paper.title}]({paper.url}), {year}{asked}" + (f": {why}" if why else "")


def names_of(paper: Paper) -> list[str]:
    """I nomi da cui si riconosce un paper: gli identificatori, e il titolo col primo autore. Un
    titolo da solo può essere di più d'uno («Perovskite solar cells»)."""
    names = [identifier("arxiv", paper.arxiv_id), identifier("doi", paper.doi)]
    if form := title_form(paper.title):
        names.append(f"{form} {family(paper.authors[0]) if paper.authors else ''}")
    return [name for name in names if name]


def last(request: Request, folder: Optional[Path] = None, pdfs: int = 0) -> Optional[Search]:
    """L'ultima ricerca con questa richiesta (e in questa cartella, se è detta), da riprendere;
    None se non c'è. Una finita non si riprende se le domande le ha scelte il modello: a rifarla ne
    sceglie altre. Ma se si vogliono più PDF (``pdfs``) di quelli che ha portato, e ha dei paper di
    riserva, si comincia da loro."""
    same = [search for search in saved()
            if search.params.model_dump(exclude={"output_dir"}) == request.model_dump()
            and (folder is None or folder == Path(search.params.output_dir))]
    found = max(same, key=lambda search: search.created_at, default=None)
    if found and found.phase == "complete" and not request.keywords and not (
            found.having("reserve") and pdfs > len(found.having("downloaded"))):
        return None
    return found


def saved() -> Iterator[Search]:
    """Le ricerche del corpus, da quando si possono riprendere."""
    for path in Path(config.settings.search.checkpoint_dir).glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("version") == VERSION:
                yield Search.model_validate(data)
        except (OSError, ValueError, AttributeError) as exc:
            logger.warning("%s non si legge, e non si può riprendere: %s", path, exc)
