"""Che cosa hanno di diverso i paper che somigliano meno agli altri.

La mappa dice solo quali sono (``corpus_map.unlike``), e con un segno soltanto chi scrive non sa che
farsene. Qui un modello legge la scheda di ognuno accanto a quelle dei più vicini, e dice che cosa
porta solo lui, che cosa cambia per loro e con chi confrontarlo. Uno che, letto, fa ciò che fanno
gli altri è un paper come gli altri.

L'appunto serve all'outline, per dargli il posto dove conta, e a chi scrive. Non è una fonte: ciò
che si cita sono le frasi del paper.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Any, NamedTuple, Optional

import numpy as np

from paperhunter.cards import view
from paperhunter.cards.builder import Llm
from paperhunter.config import settings
from paperhunter.errors import LLMUnavailable
from paperhunter.llm import answers, cost_meter
from paperhunter.llm.client import about_the_request
from paperhunter.models import Card, CorpusMap, Difference, Differences, WorkId
from paperhunter.structure import corpus_map
from paperhunter.utils.files import write_atomic
from paperhunter.utils.logging_setup import get_logger, progress_bar
from paperhunter.utils.prompt_loader import get_prompt

logger = get_logger(__name__)

NAME = "differences.json"
_NEAREST = 8  # paper letti accanto a lui
_COMPARED = 3  # quelli con cui confrontarlo, al più
_ATTEMPTS = 2
_CODES = re.compile(r"\bp0*([1-9]\d?)\b", re.IGNORECASE)
# In una frase «P2» può essere un recettore: i codici sono «p2», o fra quadre.
_IN_TEXT = re.compile(r"\[[pP]0*([1-9]\d?)\]|\bp([1-9]\d?)\b")
_NOTHING = re.compile(r"(?:none|null|nothing|n/?a|-)?\.?", re.IGNORECASE)
AGAINST = "Set it against: "


class Question(NamedTuple):
    title: str
    prompt: str
    near: dict[WorkId, str]  # i titoli, nell'ordine dei codici: «p1», «p2»…

    @property
    def sha(self) -> str:
        """Di ciò da cui dipende l'appunto: anche di chi sono le schede, perché a due PDF dello
        stesso lavoro il catalogo può dare un nome solo."""
        return hashlib.sha256("\n".join([self.prompt, *self.near]).encode(
            "utf-8", "surrogatepass")).hexdigest()


def questions(found: CorpusMap, cards: Sequence[Card], vectors: np.ndarray) -> dict[
        WorkId, Question]:
    """Che cosa si chiede di ogni paper diverso dagli altri. ``cards``: di tutta la mappa;
    ``vectors``: i loro, nello stesso ordine."""
    others = corpus_map.unlike(found, cards)
    asked = {}
    for n, card in enumerate(cards):
        if (work_id := card.identity.work_id) in others:
            likeness = vectors @ vectors[n]
            likeness[n] = -np.inf
            near = [cards[k] for k in np.argsort(-likeness, kind="stable")[:_NEAREST] if k != n]
            asked[work_id] = Question(_title(card), get_prompt("PLANNER_DIFFERENCE").format(
                paper=f"{_title(card)} ({_year(card)})\n{view.text(card)}", others="\n\n".join(
                    f"[p{k}] {_title(one)} ({_year(one)})\n{view.text(view.compact(one))}"
                    for k, one in enumerate(near, start=1))),
                {one.identity.work_id: _title(one) for one in near})
    return asked


def _title(card: Card) -> str:
    return " ".join(card.identity.title.split())


def _year(card: Card) -> str:
    return str(card.identity.year or "year unknown")


def known(asked: Mapping[WorkId, Question], folder: Path) -> dict[WorkId, Difference]:
    """Gli appunti già presi che valgono ancora: la scheda del paper e i suoi vicini sono gli
    stessi."""
    return {work_id: note for work_id, note in saved(folder).items()
            if work_id in asked and note.read_sha == asked[work_id].sha}


def read(asked: Mapping[WorkId, Question], llm: Llm, folder: Path) -> dict[WorkId, Difference]:
    """Gli appunti su questi paper. Si paga solo chi non ne ha uno che valga ancora; chi resta senza
    risposta non ce l'ha. Un errore che ferma il comando lascia finire solo le richieste in
    corso."""
    notes, saving = known(asked, folder), Lock()
    if not (missing := [work_id for work_id in asked if work_id not in notes]):
        return notes

    def save() -> None:
        write_atomic(folder / NAME, (Differences(papers=dict(sorted(
            notes.items()))).to_json() + "\n").encode("utf-8"))

    def one(work_id: WorkId) -> None:
        if note := _ask(asked[work_id], llm):
            with saving:
                notes[work_id] = note
                save()

    save()  # senza quelli che non valgono più: li leggerebbe anche ``write``
    with ThreadPoolExecutor(settings.cards.workers, thread_name_prefix="differences") as pool:
        try:
            asking = [pool.submit(one, work_id) for work_id in missing]
            for done in progress_bar(as_completed(asking), "Paper diversi", total=len(asking)):
                done.result()
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            cost_meter.stop()
            raise
    return notes


def _ask(question: Question, llm: Llm) -> Optional[Difference]:
    why: Exception
    for _ in range(_ATTEMPTS):
        try:
            return _note(answers.parsed(llm.complete(question.prompt).text, r'\{\s*"brings"'),
                         question)
        except LLMUnavailable as exc:
            if not about_the_request(exc):
                raise
            why = exc
            break  # il client ha già riprovato
        except (RuntimeError, ValueError) as exc:  # un rifiuto, una risposta che non si può usare
            why = exc
    logger.warning("Resta senza un appunto «%s»: %s", question.title, why)
    return None


def _note(said: Mapping[str, Any], question: Question) -> Difference:
    """L'appunto di una risposta. I codici sono solo suoi: nelle frasi diventano i titoli."""
    near = dict(enumerate(question.near.items(), start=1))

    def text(name: str) -> str:
        if not isinstance(given := said.get(name) or "", str):
            raise ValueError(f"«{name}» non è un testo")
        given = " ".join(given.split())
        return "" if _NOTHING.fullmatch(given) else _IN_TEXT.sub(titled, given)

    def titled(code: re.Match[str]) -> str:
        n = int(code[1] or code[2])
        return f'"{near[n][1]}"' if n in near else code[0]

    if not (brings := text("brings")):
        return Difference(read_sha=question.sha, brings="", changes="", compare=[])
    codes = dict.fromkeys(map(int, _CODES.findall(str(said.get("compare")))))
    return Difference(read_sha=question.sha, brings=brings, changes=text("changes"),
                      compare=[near[n][0] for n in codes if n in near][:_COMPARED])


def saved(folder: Path) -> dict[WorkId, Difference]:
    """Gli appunti presi finora; nessuno, se il file non c'è o non si legge."""
    try:
        return Differences.from_json((folder / NAME).read_bytes()).papers
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        logger.warning("%s non si legge, e i paper diversi dagli altri restano senza un appunto: "
                       "%s", folder / NAME, exc)
        return {}


def unlike(found: CorpusMap, cards: Iterable[Card],
           notes: Mapping[WorkId, Difference]) -> dict[WorkId, Optional[Difference]]:
    """I paper diversi dagli altri, ognuno col suo appunto se c'è. Mancano quelli che, letti, non
    hanno niente di diverso."""
    return {work_id: notes.get(work_id) for work_id in sorted(corpus_map.unlike(found, cards))
            if work_id not in notes or notes[work_id].brings}


def told(note: Optional[Difference], names: Mapping[WorkId, str]) -> str:
    """Un appunto da mettere in un prompt, vuoto se non c'è. ``names``: come si chiamano lì i
    paper."""
    if note is None:
        return ""
    compare = "; ".join(names[work_id] for work_id in note.compare if work_id in names)
    return " ".join(filter(None, (note.brings, note.changes,
                                  compare and f"{AGAINST}{compare}.")))
