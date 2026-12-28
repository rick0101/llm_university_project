"""Che cosa c'entra un paper col survey, da titolo e abstract: lo giudica un modello, a gruppi.

Una risposta che non si può usare, o che dimentica un paper, non vuol dire che non c'entra: resta da
giudicare. Si richiede una volta, a gruppi più piccoli: un rifiuto è spesso per un paper solo.

Serve a ``search`` e a ``corpus snowball``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Event, Lock
from typing import NamedTuple, Optional

from paperhunter.llm import cost_meter
from paperhunter.llm.client import OpenRouterChat
from paperhunter.search.answers import Unusable, listed
from paperhunter.search.checkpoint import Search
from paperhunter.utils.logging_setup import get_logger, progress_bar
from paperhunter.utils.prompt_loader import get_prompt

logger = get_logger(__name__)

_GROUPS = (10, 3)  # paper per richiesta, la prima volta e la seconda
_WORKERS = 12  # richieste insieme: una dura un minuto
_ABSTRACT = 3000  # caratteri: ogni tanto una fonte dà per abstract tutto il paper
_VERDICT = re.compile(r"\s*(core|adjacent|off)(?:[\s_-]*(?:scope|topic))?\s*", re.IGNORECASE)


class Text(NamedTuple):
    """Ciò che si legge di un paper."""

    title: str
    abstract: Optional[str]


class Verdict(NamedTuple):
    relevance: str  # core, adjacent, off
    reason: str


def judge(search: Search, llm: OpenRouterChat) -> None:
    """Giudica i paper di una ricerca che aspettano, e la salva a ogni gruppo."""
    waiting, models = search.having("pending"), search.search_meta.screening_models
    if waiting and llm.model not in models:
        models.append(llm.model)

    def learn(given: dict[int, Verdict]) -> None:
        for n, verdict in given.items():
            paper = waiting[n]
            paper.relevance, paper.relevance_reasoning = verdict
            paper.status = "not_relevant" if verdict.relevance == "off" else "relevant"
        search.save()

    verdicts([Text(paper.title, paper.abstract) for paper in waiting], llm,
             adds=search.params.adds, learn=learn)


def verdicts(papers: Sequence[Text], llm: OpenRouterChat, *, adds: str = "",
             learn: Callable[[dict[int, Verdict]], None] = lambda given: None
             ) -> dict[int, Verdict]:
    """Il giudizio su ogni paper, per posto; chi non ne ha avuto uno manca. ``learn`` riceve quelli
    di un gruppo appena arrivano, anche se intanto il comando si ferma: si pagano comunque."""
    found: dict[int, Verdict] = {}
    stop, lock = Event(), Lock()

    def one(group: Sequence[int]) -> None:
        if stop.is_set():
            return
        given = {group[n]: verdict for n, verdict in _verdicts(
            [papers[place] for place in group], adds, llm).items()}
        with lock:
            found.update(given)
            learn(given)

    for size in _GROUPS:
        if not (waiting := [n for n in range(len(papers)) if n not in found]):
            break
        groups = [waiting[n:n + size] for n in range(0, len(waiting), size)]
        with ThreadPoolExecutor(_WORKERS, thread_name_prefix="screening") as pool:
            try:
                asked = [pool.submit(one, group) for group in groups]
                for done in progress_bar(as_completed(asked), "Titoli e abstract", len(groups)):
                    done.result()
            except BaseException:
                stop.set()
                cost_meter.stop()
                raise
    return found


def _verdicts(group: Sequence[Text], adds: str, llm: OpenRouterChat) -> dict[int, Verdict]:
    prompt = get_prompt("RELEVANCE").format(criteria=adds, papers="\n\n".join(
        f"[{n}] {paper.title}\n{(paper.abstract or '')[:_ABSTRACT] or '(no abstract)'}"
        for n, paper in enumerate(group, 1)))
    try:
        given = listed(llm, prompt, "papers")
    except Unusable as exc:
        logger.warning("%d paper senza un giudizio: %s", len(group), exc)
        return {}
    found = {}
    for one in given:
        number = str(one.get("paper")).strip("[] ")
        verdict = _VERDICT.fullmatch(str(one.get("relevance")))
        if verdict and number.isdecimal() and 0 < int(number) <= len(group):
            found.setdefault(int(number) - 1, Verdict(
                verdict[1].lower(), " ".join(str(one.get("reason") or "").split())))
    return found


def chat() -> OpenRouterChat:
    """Il modello del ruolo ``relevance_filter``."""
    from paperhunter.utils.llm_factory import get_llm

    return get_llm("relevance_filter")
