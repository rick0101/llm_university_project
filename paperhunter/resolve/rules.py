"""Quando un lavoro è proprio quello che un documento, o una sua voce bibliografica, dichiara.

Solo confronti, senza rete né catalogo. ``RULESET`` cambia ogni volta che cambia un esito: il
registro delle risoluzioni dice con quali regole è stato deciso ogni lavoro.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Optional

from paperhunter.catalog.keys import bare, family
from paperhunter.models import ReasonCode, ResolutionLevel
from paperhunter.resolve import opening
from paperhunter.resolve.records import Record, title_form
from paperhunter.resolve.versions import NEAR, SAME, alike, same_names, same_person

RULESET = "v4.6"

BY_ARXIV, BY_DOI, BY_TITLE = "R-ID1", "R-ID2", "R-T"

_SHORTEST_IN_RAW = 15  # caratteri: un titolo più corto può stare per caso nel testo di una voce

Work = tuple[Record, ...]
"""Le versioni di un lavoro, dalla preferita (``versions.group``)."""


@dataclass(frozen=True)
class Query:
    """Ciò che si sa del lavoro cercato. ``raw``: il testo della voce, com'è scritto. ``fetched``:
    è un PDF, e porta stampato l'id arXiv con cui la ricerca lo ha trovato. ``alone``: è una voce
    che il survey non nominerebbe (``run._references``). A nessuno serve sapere chi è, e a Crossref
    non si chiede. ``opening``: se è un PDF, le sue prime pagine."""

    title: Optional[str] = None
    authors: tuple[str, ...] = ()
    year: Optional[int] = None
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    raw: Optional[str] = None
    fetched: bool = False
    alone: bool = False
    opening: str = ""


@dataclass(frozen=True)
class Verdict:
    """L'esito di una regola. ``works``: quello trovato se è ESATTO, se no i candidati."""

    reason: ReasonCode
    rule: Optional[str] = None
    works: tuple[Work, ...] = ()

    @property
    def level(self) -> ResolutionLevel:
        if self.reason.value.startswith("OK_"):
            return ResolutionLevel.ESATTO
        return ResolutionLevel.CANDIDATO if self.works else ResolutionLevel.NON_RISOLTO


def by_identifier(query: Query, rule: str, work: Work) -> Verdict:
    """Il lavoro che ha l'identificatore scritto: è lui se concorda anche il titolo.

    Chi cita sbaglia a volte l'identificatore, e GROBID può unire due voci. Il titolo si confronta
    con tutte le versioni, perché può cambiare tra l'una e l'altra; di un PDF ``fetched``
    bastano gli autori, perché il titolo può essere di una versione di prima.
    """
    similarity = _similarity(query, work)
    if (similarity >= SAME or _written_in(query, work) or _on_top(query, work)
            or (similarity >= NEAR and wrote(query, work))
            or (query.fetched and rule == BY_ARXIV and _signed(query, work))):
        return Verdict(ReasonCode.OK_ARXIV if rule == BY_ARXIV else ReasonCode.OK_DOI, rule,
                       (work,))
    known = title_form(query.title or "") or query.raw
    return Verdict(ReasonCode.LOW_SIM if known else ReasonCode.MISSING_FIELDS, rule, (work,))


def by_title(query: Query, works: Sequence[Work]) -> Optional[Verdict]:
    """Il solo lavoro con quel titolo, quell'autore e un anno possibile; None se nessun titolo è
    vicino."""
    found = [(_similarity(query, work), work) for work in works]
    near = [(similarity, work) for similarity, work in found if similarity >= NEAR]
    same = [(similarity, work) for similarity, work in near if similarity >= SAME]
    if not near:
        return None

    def verdict(reason: ReasonCode, among: Sequence[tuple[float, Work]]) -> Verdict:
        return Verdict(reason, BY_TITLE, tuple(work for _, work in among))

    if not same:
        return verdict(ReasonCode.LOW_SIM, near)
    if not query.authors or not query.year:
        return verdict(ReasonCode.MISSING_FIELDS, same)
    # I nomi ricomposti male contano solo se nessuno ha quelli giusti.
    written = [item for item in near if wrote(query, item[1])] or [
        item for item in near
        if any(same_names(query.authors, version.authors) for version in item[1])]
    if not any(similarity >= SAME for similarity, _ in written):
        return verdict(ReasonCode.AUTHOR_MISMATCH, same)
    dated = [item for item in written if _in_time(query.year, item[1])]
    if not any(similarity >= SAME for similarity, _ in dated):
        return verdict(ReasonCode.YEAR_MISMATCH, [item for item in written if item[0] >= SAME])
    # Un titolo uguale esclude i quasi uguali; un quasi uguale non esclude nessuno.
    equal = [item for item in dated if item[0] == 1.0]
    left = equal or dated
    return verdict(ReasonCode.OK_TITLE if len(left) == 1 else ReasonCode.AMBIGUOUS, left)


def _similarity(query: Query, work: Work) -> float:
    return max(alike(query.title or "", version.title) for version in work)


def _written_in(query: Query, work: Work) -> bool:
    """Vero se il testo della voce contiene per intero il titolo di una versione, e il titolo che ne
    ha letto GROBID, quando c'è, ne è un pezzo."""
    text, title = title_form(query.raw or ""), title_form(query.title or "")
    return any(len(form) >= _SHORTEST_IN_RAW and form in text and title in form
               for form in (title_form(version.title) for version in work))


def _on_top(query: Query, work: Work) -> bool:
    """Vero se il PDF stesso dice di essere una versione del lavoro: GROBID può averne letto male il
    titolo. Il primo DOI che stampa è il suo, e il titolo è su righe sue. Se non stampa DOI, il
    titolo dev'essere in cima, quello di GROBID un pezzo di lui, o averlo dentro, e se è corto lì
    dev'esserci anche il primo autore."""
    first = opening.from_first_doi(query.opening)
    printed = any(version.doi and opening.begins_with(first, version.doi) for version in work)
    if first and not printed:
        return False
    titles = {bare(version.title): version for version in work}
    title = next(opening.on_top(query.opening, titles, anywhere=printed), None)
    if title is None or printed:
        return title is not None
    read, there = bare(query.title or ""), bare(query.opening)
    return (read in title or title in read) and (len(title) >= opening.LONG or any(
        family(author) in there for author in titles[title].authors[:1]))


def wrote(query: Query, work: Work) -> bool:
    """Vero se tra gli autori ci sono il primo dichiarato, in qualunque posto perché l'ordine può
    cambiare tra le versioni, e almeno metà di tutti i dichiarati."""
    authors = {author for version in work for author in version.authors}
    found = [any(same_person(name, author) for author in authors) for name in query.authors]
    return bool(found) and found[0] and 2 * sum(found) >= len(found)


def _signed(query: Query, work: Work) -> bool:
    """Vero se il PDF nomina almeno metà degli autori di una versione."""
    return any(2 * sum(any(same_person(author, name) for name in query.authors)
                       for author in version.authors) >= len(version.authors) for version in work)


def _in_time(year: int, work: Work) -> bool:
    """Vero se l'anno è di una versione, con uno di scarto, o sta tra la prima e l'ultima."""
    years = [version.year for version in work if version.year]
    return bool(years) and min(years) - 1 <= year <= max(years) + 1
