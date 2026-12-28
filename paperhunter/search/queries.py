"""Che cosa cercare: le domande per le fonti.

Le propone un modello, dal tema del survey, da ciò che si è già cercato e dai paper che il corpus
ha; chi cerca le vede, ne toglie e ne scrive altre. Dopo il primo giro il modello vede che cosa si è
trovato e ne aggiunge per ciò che manca, una volta sola.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence

from paperhunter.catalog.acquisition import Known
from paperhunter.errors import DataError
from paperhunter.llm.client import OpenRouterChat
from paperhunter.search import dialog
from paperhunter.search.answers import Unusable, listed
from paperhunter.search.checkpoint import Query, Search
from paperhunter.utils.logging_setup import get_logger
from paperhunter.utils.prompt_loader import get_prompt

logger = get_logger(__name__)

_FEWEST, _MANY, _MORE = 8, 12, 5  # nel primo giro, e al più nel secondo
_TRIES = 2
_SHOWN = 250  # titoli in una richiesta


def split(keywords: str) -> list[Query]:
    """Le domande di ``-k``: più d'una se le divide un ``OR``."""
    return [Query(text=part.strip()) for part in re.split(r"\s+OR\s+", keywords) if part.strip()]


def plan(search: Search, known: Known, llm: OpenRouterChat) -> list[Query]:
    """Le domande del primo giro.

    Raises:
        DataError: il modello non ne ha proposta nessuna che si possa usare.
    """
    prompt = _prompt_for(search, known)
    for _ in range(_TRIES):
        if found := _proposed(llm, prompt, _MANY, known.queries):
            return found
    raise DataError("il modello non ha proposto domande che si possano usare: rilancia, o scrivile "
                    "tu con -k (più d'una con OR)")


def more(search: Search, known: Known, llm: OpenRouterChat) -> list[Query]:
    """Le domande del secondo giro, visto che cosa ha trovato il primo; nessuna se non serve."""
    asked = "\n".join(f"- {query.text}: " + (", ".join(
        f"{name} {many}" for name, many in query.found.items()) or "no answer")
        for query in search.queries)
    prompt = _prompt_for(search, known) + "\n\n" + get_prompt("SEARCH_MORE").format(
        most=search.params.max_results, queries=asked, more=_MORE,
        found=_titles([paper.title for paper in search.papers]))
    return _proposed(llm, prompt, _MORE, [
        *known.queries, *(query.text for query in search.queries)])


def review(found: list[Query]) -> list[Query]:
    """Le domande come le vuole chi cerca."""
    while True:
        print("\nDomande per le fonti:")
        for n, query in enumerate(found, 1):
            print(f"  {n}. {query.text}" + (f"  ({query.aim})" if query.aim else ""))
        answer = dialog.ask("Invio per cercarle, i numeri di quelle da togliere, o una da "
                            "aggiungere")
        if re.fullmatch(r"[\d\s,;]+", answer):
            out = set(map(int, re.findall(r"\d+", answer)))
            found = [query for n, query in enumerate(found, 1) if n not in out]
        elif answer.lower() in {"", "ok"} | dialog.YES:
            if found:
                return found
        elif len(answer) > 2:
            found = [*found, *split(answer)]


def _prompt_for(search: Search, known: Known) -> str:
    return get_prompt("SEARCH_PLAN").format(
        fewest=_FEWEST, many=_MANY, most=search.params.max_results, criteria=search.params.adds,
        done="\n".join(f"- {query}" for query in known.queries) or "(none)",
        titles=_titles(known.titles))


def _titles(titles: Sequence[str]) -> str:
    """Un titolo per riga; se sono troppi, alcuni presi a distanza regolare."""
    shown = titles if len(titles) <= _SHOWN else [
        titles[n * len(titles) // _SHOWN] for n in range(_SHOWN)]
    left = f"\n({len(titles) - len(shown)} more are not shown)" if len(shown) < len(titles) else ""
    return ("\n".join(f"- {title}" for title in shown) or "(none)") + left


def _proposed(llm: OpenRouterChat, prompt: str, most: int, done: Collection[str]) -> list[Query]:
    """Le domande che il modello propone, senza quelle già fatte; nessuna se la risposta non si può
    usare."""
    logger.info("Un modello pensa a che cosa cercare: può volerci un minuto")
    try:
        given = listed(llm, prompt, "queries")
    except Unusable as exc:
        logger.warning("Il modello non ha proposto domande: %s", exc)
        return []
    found, seen = [], {query.casefold() for query in done}
    for one in given:
        # Gli operatori non sono gli stessi per tutte le fonti: restano le parole.
        text = re.sub(r"\b(?:AND|OR|NOT)\b|[()\s]+", " ", str(one.get("query") or ""))
        text = " ".join(text.split())
        if text and text.casefold() not in seen:
            seen.add(text.casefold())
            found.append(Query(text=text, aim=" ".join(str(one.get("aim") or "").split())))
    return found[:most]


def chat() -> OpenRouterChat:
    """Il modello del ruolo ``planner``. Chi cerca lo aspetta davanti al terminale: con il massimo
    del ragionamento ci metterebbe minuti."""
    from paperhunter.utils.llm_factory import get_llm

    return get_llm("planner", reasoning_effort="high")
