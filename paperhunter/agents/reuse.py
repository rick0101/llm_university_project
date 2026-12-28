"""``write --reuse RUN``: di un altro ``write`` restano le sezioni che l'outline di adesso chiede
ancora uguali. Sono pagate e approvate: si riscrive solo ciò che è cambiato.

Una sezione resta se ha gli stessi paper e la stessa descrizione, e se le frasi che cita sono ancora
quelle; può aver cambiato titolo, posto e parole chieste. È già giudicata: nessuno la ritocca più.
Chi parla di tutto il survey si riscrive sempre, perché legge anche le sezioni nuove.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from typing import Any, NamedTuple

from paperhunter.agents import survey
from paperhunter.agents.assembler_agent import without_title
from paperhunter.agents.evidence import Evidence, uncovered
from paperhunter.agents.state import (
    SectionDraft,
    SectionOutline,
    SectionStatus,
    VerificationResult,
    get_outline_from_state,
    get_sections_from_state,
    get_verifications_from_state,
)
from paperhunter.structure.methodology import SURVEYS


class Kept(NamedTuple):
    """Le sezioni che restano, coi loro giudizi, per chiave. ``was``: la chiave di allora → quella
    di adesso."""

    sections: dict[str, SectionDraft]
    results: dict[str, VerificationResult]
    was: dict[str, str]


def matching(planned: Sequence[SectionOutline], state: Mapping[str, Any]) -> dict[str, str]:
    """Le sezioni che l'outline chiede ancora uguali, e che i giudici avevano approvato: la chiave
    di adesso → quella di allora."""
    sections, before = get_sections_from_state(state), get_outline_from_state(state)
    there = {_asked(unit, before): unit.key for unit in before
             if unit.papers and unit.key in sections
             and sections[unit.key].status is SectionStatus.VERIFIED}
    return {unit.key: there[asked] for unit in planned
            if unit.papers and (asked := _asked(unit, planned)) in there}


def _asked(unit: SectionOutline, outline: Sequence[SectionOutline]) -> Hashable:
    """Che cosa si chiede a una sezione. Quella sulle altre rassegne dice anche che cosa questo
    survey ha in più, e nessun giudice legge quella frase: se cambia un titolo dell'indice si
    riscrive."""
    index = {one.title for one in outline if one.papers and one is not unit}
    return ((unit.description, *unit.key_topics), frozenset(unit.papers), frozenset(unit.also),
            frozenset(index if unit.key == SURVEYS else ()))


def check(state: Mapping[str, Any]) -> None:
    """Che lo stato di un run si legga: può averlo scritto una versione di prima.

    Raises:
        ValueError, KeyError, TypeError: non si legge.
    """
    for read in (get_outline_from_state, get_sections_from_state, get_verifications_from_state):
        read(state)


def of(planned: Sequence[SectionOutline], state: Mapping[str, Any], evidence: Evidence) -> Kept:
    """Quelle di ``matching`` che si possono ancora stampare: ogni frase che citano vale ancora
    (``Evidence.holds``), e ogni opera è in bibliografia. I rimandi seguono la sezione a cui
    portavano, anche se ha cambiato titolo; se non c'è più, si tolgono."""
    drafts, results = get_sections_from_state(state), get_verifications_from_state(state)
    kept, units = Kept({}, {}, {}), {unit.key: unit for unit in planned}
    same = matching(planned, state)
    titles = {unit.key: unit.title for unit in get_outline_from_state(state)}
    now = {titles[old]: units[key].title for key, old in same.items()}
    for key, old in same.items():
        draft, result = drafts[old], results.get(old)
        if result is None or not evidence.holds(result.details) or uncovered(
                f"[{one}]" for one in draft.unique_citation_keys()):
            continue
        text = without_title(draft.marked, titles[old])  # se chi scriveva l'ha ripetuto in cima
        kept.sections[key] = draft.rewritten(survey.linked(units[key], text, planned, now),
                                             section_key=key, title=units[key].title)
        kept.results[key] = result.model_copy(update={"section_key": key})
        kept.was[old] = key
    return kept
