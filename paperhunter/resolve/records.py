"""Un lavoro come lo descrive una fonte bibliografica.

Una fonte che risponde dà dei ``Record``; ``None`` o una lista vuota vuol dire «non c'è». Una fonte
che non risponde solleva ``SourceError``: preso per un «non c'è», un guasto di rete darebbe per
inesistente un lavoro che esiste.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Optional

from paperhunter.catalog.keys import normalize_id, to_ascii
from paperhunter.errors import CatalogError
from paperhunter.models import ReasonCode

_TAG = re.compile(r"""</?[a-z][\w:.-]*(?:\s+[\w:.-]+=(?:"[^"]*"|'[^']*'))*\s*/?>""", re.IGNORECASE)


@dataclass(frozen=True)
class Record:
    """Un lavoro secondo ``source``. ``release``: quale edizione della fonte (per DBLP il dump, per
    le API il giorno della risposta)."""

    source: str
    release: str
    key: str  # chiave DBLP, DOI o id arXiv
    title: str
    authors: tuple[str, ...]  # «Nome Cognome»
    year: Optional[int]
    venue: Optional[str]
    kind: str  # conference, journal, preprint, other
    doi: Optional[str] = None  # minuscolo, senza URL
    arxiv_id: Optional[str] = None  # come in ``normalize_id``, senza lo schema
    published: Optional[str] = None  # data ISO intera; per arXiv quella della v1
    abstract: Optional[str] = None
    bibtex: Optional[str] = None


class SourceError(Exception):
    """La fonte non ha risposto: ``ERROR_NET`` (rete, 5xx, risposta illeggibile) o ``ERROR_RATE``
    (troppe richieste). Si può riprovare."""

    def __init__(self, reason: ReasonCode, message: str = "") -> None:
        super().__init__(message or reason.value)
        self.reason = reason


def identifier(scheme: str, value: Optional[str]) -> Optional[str]:
    """``value`` come lo scrive ``normalize_id``, schema compreso; None se non è valido. Il DOI di
    un preprint di arXiv diventa il suo id ``arxiv:``."""
    try:
        return normalize_id(f"{scheme}:{value}") if value else None
    except CatalogError:
        return None


def plain(text: Optional[str], gap: str = "") -> str:
    """Un testo di una fonte senza marcatori (``<i>``, JATS, MathML), entità, a capo, né mezzi
    caratteri, che non si salvano. ``gap`` prende il posto di un marcatore."""
    bare = html.unescape(_TAG.sub(gap, text or ""))
    # Certe riviste li mandano scritti due volte: «&lt;p&gt;Titolo&lt;/p&gt;», «A&amp;ndash;B».
    bare = html.unescape(_TAG.sub(gap, bare) if "</" in bare else bare)
    return " ".join(bare.encode("utf-8", "ignore").decode().split())


def title_form(title: str) -> str:
    """Il titolo ridotto a lettere e cifre ASCII minuscole: accenti, punteggiatura, spazi e trattini
    di fine riga non contano.

    È vuoto se il titolo non è in lettere latine: i pochi segni ASCII che ne restano («LLM»)
    sarebbero uguali al titolo di un altro.
    """
    form = re.sub(r"[^a-z0-9]+", "", to_ascii(title).lower())
    if title.isascii() or len(form) >= 0.8 * sum(map(str.isalnum, title)):
        return form
    return ""
