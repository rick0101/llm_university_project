"""Come si leggono le schede: intere o compatte, e il testo da mettere in un prompt.

Una vista non taglia mai un testo a metà: la compatta lascia fuori parti intere. Le dimensioni le
garantisce la regola ``size`` di ``validators``.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Sequence

from paperhunter.models import Card, EvidenceRef, OwnResult, Sid, parse_evidence_ref
from paperhunter.utils.token_counter import estimate_tokens

COMPACT_TOKENS = 1200
FULL_TOKENS = 3000
_RESULTS = 3  # nella compatta, se il modello non ha detto quali sono i principali


def compact(card: Card) -> Card:
    """Che cosa porta il lavoro: problema, metodo, contributi, risultati principali e i limiti che
    dicono gli autori."""
    main = [result for result in card.own_results if result.headline][:_RESULTS]
    return card.model_copy(update={
        "own_results": main or card.own_results[:_RESULTS],
        "limitations": [limit for limit in card.limitations if limit.stated_by == "authors"],
        "conditions": [], "artifacts": [], "reported_works": [], "setup": None,
        "future_work": [], "novelty_claims": []})


def text(card: Card, citable: Collection[Sid] = ()) -> str:
    """La scheda in inglese, senza l'identità: chi la usa dice di quale paper è. Ogni voce sta su
    una riga: un a capo del modello non ne crea un'altra.

    ``citable``: le frasi da scrivere accanto a contributi, risultati e limiti che sostengono, per
    chi le deve citare.
    """
    return "\n".join(" ".join(line.split()) for line in _lines(card, citable))


def too_long(card: Card) -> list[str]:
    """Le viste che superano il loro tetto, e che cosa accorciare."""
    return [f"{estimate_tokens(text(view))} tokens in {name}, at most {most}"
            for name, view, most in (
                ("problem, method, own_contributions, the headline own_results and the limitations "
                 "of the authors", compact(card), COMPACT_TOKENS),
                ("the whole card", card, FULL_TOKENS))
            if estimate_tokens(text(view)) > most]


def _lines(card: Card, citable: Collection[Sid]) -> Iterator[str]:
    def source(evidence: Sequence[EvidenceRef]) -> str:
        sids = [sid for _, sid in map(parse_evidence_ref, evidence) if sid in citable]
        return f" ({', '.join(sids)})" if sids else ""

    yield f"Problem: {card.problem}"
    yield f"Method: {card.method}"
    yield from _part("Contributions", (
        (f"{part.name}: " if part.name else "") + part.text + source(part.evidence)
        for part in card.own_contributions))
    yield from _part('Results measured by the authors ("setting" names the method measured, when '
                     "it is not theirs)",
                     (_result(part) + source(part.evidence) for part in card.own_results))
    yield from _part("Limitations", (
        part.text + (" (inferred, not stated by the authors)" if part.stated_by == "inferred"
                     else source(part.evidence)) for part in card.limitations))
    yield from _part("Conditions under which it holds, or that it needs", (
        part.text + source(part.evidence) for part in card.conditions))
    yield from _part("Artifacts", (
        f"{part.name} ({part.type}{', released' if part.released else ''})"
        for part in card.artifacts))
    yield from _part("Works of others", (
        f"{part.name} ({part.relation})" for part in card.reported_works))
    if setup := card.setup:
        for name, values in (("Studied", setup.subjects),
                             ("Tests and data", [work.name for work in setup.benchmarks_datasets]),
                             ("Metrics", setup.metrics)):
            if values:
                yield f"{name}: {', '.join(values)}"
    yield from _part("Claims of novelty of the authors",
                     (part.text for part in card.novelty_claims))
    yield from _part("Future work", (part.text for part in card.future_work))


def _part(name: str, items) -> Iterator[str]:
    found = [f"- {item}" for item in items]
    if found:
        yield f"{name}:"
        yield from found


def _result(result: OwnResult) -> str:
    where = [f"{name} {value}" for name, value in (
        ("on", result.benchmark), ("of", result.subject), ("setting", result.setting),
        ("compared with", result.baseline)) if value]
    return f"{result.metric}: {result.value}" + (f" ({'; '.join(where)})" if where else "")
