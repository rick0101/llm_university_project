"""Le regole di una scheda, controllate sul testo del documento.

Una scheda dice di un paper solo ciò che le sue frasi dicono: i contributi sono suoi se lo dicono
frasi degli autori, un risultato ha il suo numero scritto dove gli autori parlano delle loro prove.
I messaggi sono in inglese: tornano al modello quando deve correggersi.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import NamedTuple, Optional

from paperhunter.attribution.roles import ABOUT_OTHERS, is_survey
from paperhunter.cards import view
from paperhunter.models import (
    Card,
    DocId,
    ResolutionLevel,
    SectionRole,
    SentenceRole,
    Sid,
    WorkId,
    WorkRecord,
    parse_evidence_ref,
)

METHOD_MAX_WORDS = 80
OWN, MIXED, REPORTED = SentenceRole.OWN, SentenceRole.MIXED, SentenceRole.REPORTED

_FLOATS = frozenset({SectionRole.TABLE, SectionRole.CAPTION})
# Dove una frase che nomina anche altri racconta le prove degli autori: «GCG reaches 45% here».
_TRIALS = _FLOATS | {SectionRole.ABSTRACT, SectionRole.EXPERIMENTS, SectionRole.RESULTS}
# Un numero da solo: non quello di «GPT-4» o di «v2».
_NUMBER = re.compile(r"(?<![A-Za-z][-‐‑–])(?<![\w.,])\d+(?:[.,]\d+)*")
_THOUSANDS = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?")
# Altri modi di scriverlo: «0·85» (ma «3·10» può essere un prodotto), «0,85», «.03», «1 000».
_POINT = re.compile(r"(?<=\b0)[·∙⋅,](?=\d)|(?<=\d)[·∙⋅](?=\d)(?!10(?!\d))|"
                    r"(?<=\d),(?=\d{1,2}(?![\d.,]))")
_NO_ZERO = re.compile(r"(?<![\w.,)\]])\.(?=\d)")
_GROUPS = re.compile(r"(?<![\w.,])\d{1,3}(?:[ \u00a0\u2009\u202f]\d{3})+(?![.,]?\d)")
_IN_A_NAME = re.compile(r"(?<![\d.,])\d+(?:\.\d+)*(?!\d|[.,]\d)")
# Un richiamo («[41]») o un'etichetta («Table 12») non è un numero che il paper dà.
_POINTER = re.compile(r"\[\d+(?:\s*[,;–-]\s*\d+)*\]|"
                      r"\b(?:tables?|tab\.|fig(?:ures?|s?\.)|sec(?:tions?|\.)|appendix|eq\.|"
                      r"algorithm)\s*\d[\d.]*", re.IGNORECASE)


class Line(NamedTuple):
    """Una frase del documento, com'è data al modello."""

    text: str
    role: SentenceRole
    section: SectionRole
    path: tuple[str, ...]
    cites: frozenset[WorkId] = frozenset()  # le opere riconosciute di cui parla


@dataclass(frozen=True)
class Paper:
    """Un documento per la sua scheda. ``others``: i nomi con cui chiama le opere altrui che cita;
    ``names``: tra tutti i nomi, quelli di un'opera riconosciuta."""

    doc_id: DocId
    work: WorkRecord
    lines: dict[Sid, Line]
    names: dict[str, tuple[WorkId, ResolutionLevel]] = field(default_factory=dict)
    others: frozenset[str] = frozenset()

    @cached_property
    def numbers(self) -> set[str]:
        """I numeri scritti nel titolo e nelle frasi, anche in un nome («Claude-3.5»)."""
        return written(self.work.title, *(line.text for line in self.lines.values()))

    @cached_property
    def own_numbers(self) -> set[str]:
        """Quelli che non stanno solo in frasi sul lavoro d'altri."""
        return written(self.work.title, *(line.text for line in self.lines.values()
                                           if line.role is not REPORTED))

    def cited(self, evidence: Sequence[str]) -> list[tuple[Sid, Line]]:
        """Le frasi di un'evidenza che sono tra quelle date al modello."""
        found = (parse_evidence_ref(ref) for ref in evidence)
        return [(sid, self.lines[sid]) for doc_id, sid in found
                if doc_id == self.doc_id and sid in self.lines]


class Problem(NamedTuple):
    """Una regola non rispettata, e dove."""

    rule: str
    detail: str


def problems(card: Card, paper: Paper) -> list[Problem]:
    """Le regole che la scheda non rispetta; nessuna, se vale."""
    return [Problem(rule, detail) for rule, check in _RULES.items()
            for detail in check(card, paper)]


def usual(text: str, *, spaced: bool = False) -> str:
    """Il testo coi numeri scritti tutti allo stesso modo: ogni campo, e ogni rivista, ha il suo.
    ``spaced``: anche «10 234» è un numero solo, e non due di fila."""
    text = _NO_ZERO.sub("0.", _POINT.sub(".", text))
    text = _GROUPS.sub(lambda found: re.sub(r"\s", "", found[0]) if (
        spaced or " " not in found[0] or " 0" in found[0]) else found[0], text)
    return _NUMBER.sub(lambda found: found[0].replace(",", "") if _THOUSANDS.fullmatch(found[0])
                       else found[0], text)


def numbers(text: str) -> set[str]:
    """I numeri di un testo; «1,000» e «1000» sono lo stesso."""
    return set(_NUMBER.findall(usual(text)))


def written(*texts: str) -> set[str]:
    """I numeri che si leggono in questi testi, anche in un nome («GPT-4»); non i rimandi."""
    text = _POINTER.sub(" ", " ".join(texts))
    return _read(text) | set(_IN_A_NAME.findall(usual(text)))


def _read(text: str) -> set[str]:
    """I numeri che si possono leggere in una fonte: «10 234» sia come uno sia come due."""
    return numbers(text) | set(_NUMBER.findall(usual(text, spaced=True)))


# ============================================================================
# Le regole
# ============================================================================

def _parts(card: Card) -> Iterator[tuple[str, object]]:
    """Le parti della scheda che hanno un'evidenza, col loro nome."""
    for name in ("own_contributions", "own_results", "limitations", "conditions", "artifacts",
                 "reported_works", "future_work", "novelty_claims"):
        for n, part in enumerate(getattr(card, name)):
            yield f"{name}[{n}]", part


def _evidence(card: Card, paper: Paper) -> Iterator[str]:
    for name, part in _parts(card):
        known = len(paper.cited(part.evidence))
        if known < len(part.evidence):
            yield f"{name}: some sentence ids are not in the text"
        # Una condizione delle schede di prima non ha le frasi; a una nuova le vuole ``builder``.
        needed = (not name.startswith(("artifacts", "future_work", "conditions"))
                  and getattr(part, "stated_by", "authors") == "authors")
        if needed and not part.evidence:
            yield f"{name}: evidence is empty"


def _own_contributions(card: Card, paper: Paper) -> Iterator[str]:
    if not card.own_contributions and any(line.role is OWN for line in paper.lines.values()):
        yield "own_contributions is empty"
    for kind in ("own_contributions", "novelty_claims"):
        for n, part in enumerate(getattr(card, kind)):
            found = paper.cited(part.evidence)
            others = [sid for sid, line in found if line.role not in (OWN, MIXED)]
            if others:
                yield (f"{kind}[{n}]: {', '.join(others)} not marked O or M; cite only sentences "
                       "where the authors speak about their own work")
            elif found and not any(line.role is OWN for _, line in found):
                yield f"{kind}[{n}]: at least one of its sentences must be marked O"
    for kind in ("own_contributions", "artifacts"):
        for n, part in enumerate(getattr(card, kind)):
            if part.name in paper.others:
                yield (f"{kind}[{n}]: the paper uses the name {part.name!r} for a work that it "
                       "cites; give what the authors made, or remove it")


def _theirs(name: str) -> Callable[[Card, Paper], Iterator[str]]:
    """Nessuna voce di questa parte viene da una frase sul lavoro d'altri."""
    def check(card: Card, paper: Paper) -> Iterator[str]:
        for n, part in enumerate(getattr(card, name)):
            if any(line.role is REPORTED for _, line in paper.cited(part.evidence)):
                yield f"{name}[{n}]: {_NOT_THEIRS}"
    return check


def _is_own_trial(line: Line, title: str) -> bool:
    """Vero se il numero scritto in questa frase può essere un risultato degli autori: la didascalia
    di una rassegna parla delle prove d'altri."""
    if line.section in _FLOATS and not is_survey(title):
        return line.role is not REPORTED
    return line.role is OWN or line.role is MIXED and line.section in _TRIALS


def _own_results(card: Card, paper: Paper) -> Iterator[str]:
    for n, result in enumerate(card.own_results):
        found = paper.cited(result.evidence)
        if reported := [sid for sid, line in found if line.role is REPORTED]:
            yield f"own_results[{n}]: {', '.join(reported)} {_NOT_THEIRS}"
        trials = [line for _, line in found if _is_own_trial(line, paper.work.title)]
        if not found:
            continue
        if not _is_said(result.value, trials):
            yield (f"own_results[{n}]: value {result.value!r} is not written in its sentences "
                   "marked O, or M in the experiments; copy the number exactly as it is in the "
                   "text")
        elif not (result.setting or "").strip() and not _is_said(
                result.value, [line for line in trials if line.role is not MIXED]):
            yield (f"own_results[{n}]: its sentence is also about other people's work; say in "
                   "`setting` which method the number is about")


def _is_said(value: str, lines: Sequence[Line]) -> bool:
    """Se queste frasi dicono il valore: gli stessi numeri o, se non ne ha, le stesse parole."""
    said, asked = " ".join(line.text for line in lines), numbers(value)
    if asked:
        return asked <= _read(_POINTER.sub(" ", said))
    return bool(_plain(value)) and _plain(value) in _plain(said)


def _limitations(card: Card, paper: Paper) -> Iterator[str]:
    """Un limite è del loro lavoro, non di quelli che criticano."""
    for n, limit in enumerate(card.limitations):
        found = paper.cited(limit.evidence)
        if any(line.role is REPORTED for _, line in found):
            yield f"limitations[{n}]: {_NOT_THEIRS}"
        elif limit.stated_by == "authors" and found and not any(
                line.role in (OWN, MIXED) or line.section is SectionRole.LIMITATIONS
                and not any(map(ABOUT_OTHERS.search, line.path)) for _, line in found):
            yield (f"limitations[{n}]: its sentences are not marked O or M; a weakness of other "
                   "people's work is not a limitation of this paper")


def _numbers(card: Card, paper: Paper) -> Iterator[str]:
    """I numeri dei testi liberi sono scritti nel paper; quelli di una cifra possono essere un conto
    («three steps»)."""
    texts = [(name, getattr(card, name), paper.numbers) for name in ("problem", "method")]
    for name in ("own_contributions", "novelty_claims", "limitations", "conditions", "future_work"):
        known = paper.own_numbers if name in ("own_contributions", "novelty_claims") else (
            paper.numbers)
        # Le condizioni senza frasi sono delle schede di prima, che non le controllavano.
        texts += [(f"{name}[{n}]", part.text, known) for n, part in enumerate(getattr(card, name))
                  if part.evidence or name != "conditions"]
    texts += [(f"own_results[{n}]", " ".join(filter(None, (
        result.metric, result.setting, result.baseline))), paper.numbers)
              for n, result in enumerate(card.own_results)]
    for name, text, known in texts:
        invented = sorted(number for number in numbers(text) - known if len(number) > 1)
        if invented:
            yield (f"{name}: {', '.join(invented)} not in the "
                   f"{'text' if known is paper.numbers else 'sentences about this paper'}")


def _reported_works(card: Card, paper: Paper) -> Iterator[str]:
    for n, work in enumerate(card.reported_works):
        if work.work_id and not any(work.work_id in line.cites
                                    for _, line in paper.cited(work.evidence)):
            yield f"reported_works[{n}]: its sentences do not talk about it"


def _contribution_types(card: Card, paper: Paper) -> Iterator[str]:
    if card.scope.value != "off_scope" and not card.contribution_types:
        yield "contribution_types: none of the terms"


def _problem_and_method(card: Card, paper: Paper) -> Iterator[str]:
    for name in ("problem", "method"):
        if not getattr(card, name).strip():
            yield f"{name} is empty"
    if (words := len(card.method.split())) > METHOD_MAX_WORDS:
        yield f"method: {words} words, at most {METHOD_MAX_WORDS}"


def _scope(card: Card, paper: Paper) -> Iterator[str]:
    if not card.scope.reason.strip():
        yield "scope.reason is empty"


def _size(card: Card, paper: Paper) -> Iterator[str]:
    for excess in view.too_long(card):
        yield f"too long: {excess}; keep the most important items, in fewer words"


_NOT_THEIRS = "marked R: a sentence about other people's work cannot support it"

_RULES: dict[str, Callable[[Card, Paper], Iterator[str]]] = {
    "evidence": _evidence, "own_contributions": _own_contributions, "own_results": _own_results,
    "artifacts": _theirs("artifacts"), "limitations": _limitations,
    "conditions": _theirs("conditions"), "numbers": _numbers, "reported_works": _reported_works,
    "contribution_types": _contribution_types, "problem_and_method": _problem_and_method,
    "scope": _scope, "size": _size,
}


def _plain(text: Optional[str]) -> str:
    return " ".join((text or "").casefold().split())
