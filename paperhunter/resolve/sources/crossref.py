"""Crossref: i lavori per DOI e per titolo.

A chi dichiara un indirizzo Crossref concede più richieste: 10 al secondo per un DOI e 3 per una
ricerca, invece di 5 e 1. L'indirizzo viene dalla variabile d'ambiente ``resolve.contact_env`` e va
solo nell'intestazione ``User-Agent``.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Sequence
from datetime import date
from typing import Any, Optional
from urllib.parse import quote

from paperhunter.config import settings
from paperhunter.errors import ConfigError
from paperhunter.resolve.records import Record, identifier, plain
from paperhunter.resolve.sources.http import AGENT, TITLE_WORDS, Http

SOURCE = "crossref"

BATCH = 100  # DOI in una richiesta: l'indirizzo arriva a 4.000 caratteri

_WORKS = "https://api.crossref.org/works"
_FOUND = 10  # quanti lavori si chiedono per un titolo
_SELECT = "DOI,type,title,subtitle,author,issued,container-title,abstract"
_WITHDRAWN = {"retraction", "withdrawal", "removal"}
_KINDS = {"proceedings-article": "conference", "journal-article": "journal",
          "posted-content": "preprint"}


class Crossref:
    """La fonte Crossref, sopra il trasporto comune."""

    def __init__(self, http: Http) -> None:
        self._http = http
        contact = os.environ.get(settings.resolve.contact_env, "").strip()
        good = contact.isascii() and re.fullmatch(r"[^\s()<>@]+@[^\s()<>@]+", contact)
        if contact and not good:
            raise ConfigError(f"{settings.resolve.contact_env}: non è un indirizzo e-mail")
        self._agent = f"{AGENT} (mailto:{contact})" if contact else AGENT
        self._pause_one, self._pause_list = (0.1, 0.34) if contact else (0.2, 1.0)

    def by_doi(self, doi: str) -> Optional[Record]:
        """Il lavoro con questo DOI. None anche, senza chiedere, per ciò che non è un DOI e per
        quelli di arXiv, che non sono registrati da Crossref."""
        name = identifier("doi", doi)
        if name is None or not name.startswith("doi:"):
            return None
        answer = self._http.get(SOURCE, f"{_WORKS}/{quote(name[4:], safe='')}", {},
                                interval=self._pause_one, agent=self._agent, answers=(200, 404),
                                parse=_work)
        return _record(answer.content, answer.day) if answer.content else None

    def by_dois(self, dois: Iterable[str]) -> dict[str, Record]:
        """I lavori di al più ``BATCH`` di questi DOI, in una richiesta. Chi manca va chiesto da
        solo: può non esserci, o avere cambiato DOI."""
        return {name: _record(work, day) for name, work, day in self._many(dois, _SELECT)}

    def retracted(self, dois: Iterable[str]) -> set[str]:
        """Quali di al più ``BATCH`` DOI sono di un lavoro ritirato: lo dice chi l'ha pubblicato, o
        l'archivio di Retraction Watch."""
        return {name for name, work, _ in self._many(dois, "DOI,updated-by") if any(
            one.get("type") in _WITHDRAWN for one in work.get("updated-by") or ())}

    def _many(self, dois: Iterable[str], select: str) -> list[tuple[str, dict[str, Any], str]]:
        """DOI, lavoro e giorno della risposta, per chi c'è."""
        # Una virgola comincerebbe un altro filtro.
        names = [name[4:] for name in (identifier("doi", doi) for doi in dois)
                 if name and name.startswith("doi:") and "," not in name][:BATCH]
        if not names:
            return []
        answer = self._http.get(
            SOURCE, _WORKS, {"filter": ",".join(f"doi:{name}" for name in names),
                             "rows": len(names), "select": select},
            interval=self._pause_list, agent=self._agent, parse=_works)
        return [(work["DOI"].lower(), work, answer.day) for work in answer.content
                if (work.get("DOI") or "").lower() in names]

    def by_title(self, title: str, author: str = "") -> list[Record]:
        """I lavori che più somigliano a un titolo, e a un autore se è dato: sta a chi li chiede
        dire se uno è quello giusto."""
        words = title.split()[:TITLE_WORDS]
        if not words:
            return []
        # L'autore insieme al titolo e non in «query.author», che scarta gli altri: letto male,
        # farebbe sparire il lavoro.
        params = {"query.bibliographic": " ".join([*words, *author.split()]), "rows": _FOUND,
                  "select": _SELECT}
        answer = self._http.get(SOURCE, _WORKS, params, interval=self._pause_list,
                                agent=self._agent, parse=_works)
        return [_record(work, answer.day) for work in answer.content]


def _message(body: bytes) -> dict[str, Any]:
    data = json.loads(body)
    if not isinstance(data, dict) or not isinstance(data.get("message"), dict):
        raise ValueError("senza «message»")
    return data["message"]


def _work(status: int, body: bytes) -> Optional[dict[str, Any]]:
    """Il lavoro di una risposta, None se Crossref dice che non c'è."""
    if status == 404:
        return None
    message = _message(body)
    if not message.get("DOI"):
        raise ValueError("senza DOI")
    return message


def _works(_: int, body: bytes) -> list[dict[str, Any]]:
    items = _message(body).get("items")
    if not isinstance(items, list):
        raise ValueError("senza «items»")
    return items


def _record(work: dict[str, Any], day: str) -> Record:
    title, subtitle = (plain(_first(work.get(name))) for name in ("title", "subtitle"))
    if subtitle and subtitle.lower() not in title.lower():
        title = f"{title}: {subtitle}"
    issued = [part for part in _first((work.get("issued") or {}).get("date-parts")) or [] if part]
    doi = work["DOI"].lower()
    return Record(
        source=SOURCE,
        release=day,
        key=doi,
        title=title,
        authors=tuple(filter(None, map(_name, work.get("author") or ()))),
        year=issued[0] if issued else None,
        venue=plain(_first(work.get("container-title"))) or None,
        kind=_KINDS.get(work.get("type", ""), "other"),
        doi=doi,
        published=_day(issued),
        abstract=plain(re.sub(r"^\s*<(jats:)?title>\s*abstract\s*</(jats:)?title>", "",
                              work.get("abstract") or "", flags=re.IGNORECASE), " ") or None,
    )


def _first(values: Optional[Sequence[Any]]) -> Any:
    return values[0] if values else None


def _name(author: dict[str, Any]) -> str:
    """«Nome Cognome»; un gruppo ha solo ``name``."""
    names = [author.get("given"), author.get("family")]
    return " ".join((" ".join(filter(None, names)) or author.get("name") or "").split())


def _day(parts: Sequence[int]) -> Optional[str]:
    """La data, se è intera ed esiste."""
    try:
        return date(*parts).isoformat() if len(parts) == 3 else None
    except ValueError:
        return None
