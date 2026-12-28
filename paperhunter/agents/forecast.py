"""
Quanto costerà un ``write``, detto prima di farlo.

Sono i token che ogni ruolo ha letto e scritto nelle sezioni di prova (dicembre 2026, coi modelli di
``config.yaml`` e i giudici al massimo del ragionamento), per parola chiesta e per paper, ai prezzi
di listino dei modelli che i ruoli hanno adesso. Un modello che ragiona di più o di meno ne scrive
altri: è un ordine di grandezza, per scegliere il tetto. ``usage`` dice poi quanto si è speso.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence
from typing import NamedTuple

from paperhunter.agents import points, survey
from paperhunter.agents.state import SectionOutline
from paperhunter.config import settings
from paperhunter.llm import cost_meter
from paperhunter.llm.roles import critics, model_for_role

# Il fornitore più economico non ha sempre posto: di solito si spende fra il listino e tanto.
DEARER = 1.5
_WORDS_A_CLAIM = 22  # parole chieste per ogni citazione da giudicare
_WHOLE = ("introduction", "discussion", "conclusion", "abstract")  # chi parla di tutto il survey


class Use(NamedTuple):
    """Che cosa farà un ruolo: token letti e scritti, e il costo a prezzo di listino."""

    role: str
    model: str
    read: int
    written: int
    cost: float


def words(outline: Sequence[SectionOutline]) -> tuple[int, int, int]:
    """Quante parole di prosa si chiedono, quante ne verranno, e quante di queste solo perché una
    sezione che confronta dei paper non può essere più corta (``points.SHORTEST``)."""
    written = [unit for unit in outline if unit.section_type != "part"]
    compared = [unit for unit in written if len(unit.papers) >= survey.COMPARED]
    asked = sum(unit.target_length_words for unit in written)
    return (asked, asked + sum(points.length(unit) - unit.target_length_words for unit in compared),
            sum(max(points.SHORTEST - unit.target_length_words, 0) for unit in compared))


def of(outline: Sequence[SectionOutline], whole: Sequence[SectionOutline] = ()) -> list[Use]:
    """Ruolo per ruolo, dal più caro, per scrivere queste sezioni. ``whole``: tutto l'outline, se
    ne è solo una parte: chi parla di tutto il survey legge anche il resto.

    Raises:
        ConfigError, LLMUnavailable: un modello non ha un prezzo, o il listino non arriva.
    """
    tokens: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    everyone = len({paper for unit in whole or outline for paper in unit.papers})
    for unit in outline:
        for role, read, written in _tokens(unit, everyone):
            tokens[role][0] += read
            tokens[role][1] += written
    uses = []
    for role, (read, written) in tokens.items():
        model = model_for_role(role)
        uses.append(Use(role, model, round(read), round(written),
                        cost_meter.base_price_for(model).estimate(round(read), round(written))))
    return sorted(uses, key=lambda use: -use.cost)


def _tokens(unit: SectionOutline, everyone: int) -> Iterator[tuple[str, float, float]]:
    """(ruolo, token letti, token scritti) di una sezione, ripensamenti compresi. ``everyone``:
    quanti paper ha il survey."""
    words, papers = unit.target_length_words, len(unit.papers)
    whole = unit.section_type in _WHOLE
    if unit.section_type == "part" or not (whole or papers):
        return  # solo un titolo, o frasi del codice
    rows = papers if papers >= survey.COMPARED else 0
    # Chi parla di tutto legge le schede di un centinaio di opere, se ci sono, e il resto del testo.
    material = 4_000 * papers or min(20_000 + 700 * everyone, 90_000)
    if whole and "lead_writer" in settings.openrouter.role_models:
        yield "lead_writer", material, 7_000
    elif rows or points.for_whole(unit):
        yield "planner", 1.4 * material + 6_300 * rows, 40_000 + 15_400 * rows
        yield "writer", 40 * words, 70 * words
    else:
        yield "writer", material, 15_000
    yield "reviser", 5 * material, 150_000 if rows else 75_000
    claims = words / _WORDS_A_CLAIM + rows
    yield "critic", 23 * words, 250 * words  # le riletture
    for judge in critics():  # le citazioni, e la sua parte delle letture di tutto il survey
        yield judge, 1_800 * claims + 8 * words, 7_000 * claims + 16 * words
