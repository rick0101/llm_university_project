"""``paperhunter cards``: una scheda ``card/2`` per lavoro, in ``cards.dir``, un file per documento.

Al modello va il paper intero, frase per frase, senza Related Work e Background (parlano d'altri) né
appendici (``cards.appendix``: spesso sono materiale di altri, non testo degli autori). Il modello
scrive che cosa dice il paper e in quali frasi; identità e opere citate le mette il catalogo. Una
risposta che non rispetta le regole (``validators``) torna indietro con gli errori, al più due
volte; poi la scheda si salva ``invalid``, e al prossimo giro si ritenta.

Una scheda resta buona finché non cambiano il testo del documento e il prompt, tema del survey
compreso (non il modello): rileggerla non costa, e prende dal catalogo l'identità di adesso.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from itertools import groupby
from pathlib import Path
from threading import Event
from typing import Any, NamedTuple, Optional, Protocol

from pydantic import ValidationError

from paperhunter import corpora
from paperhunter.attribution import aliases, roles
from paperhunter.cards.upgrade import upgraded
from paperhunter.cards.validators import Line, Paper, Problem, problems
from paperhunter.catalog import citations, documents
from paperhunter.catalog.store import Catalog
from paperhunter.config import settings
from paperhunter.errors import CatalogError, DataError, InfraError, LLMUnavailable
from paperhunter.ingestion import passages
from paperhunter.llm import answers, cost_meter
from paperhunter.llm.client import LLMRefusal, about_the_request
from paperhunter.models import (
    Card,
    CardIdentity,
    CardProvenance,
    ContributionType,
    DocId,
    SectionRole,
    SentenceRole,
    WorkId,
)
from paperhunter.utils.files import write_atomic
from paperhunter.utils.logging_setup import get_logger
from paperhunter.utils.prompt_loader import get_prompt

logger = get_logger(__name__)

RETRIES = 2
TYPICAL_INPUT = 12_000  # token di un paper, per stimare il costo della sua scheda
TYPICAL_OUTPUT = 2500  # e di una scheda
TYPICAL_THINKING = 25_000  # e del ragionamento per farla, al massimo
_MARKS = {SentenceRole.OWN: "O", SentenceRole.MIXED: "M", SentenceRole.REPORTED: "R",
          SentenceRole.BACKGROUND: "-"}
_ABOUT_OTHERS = frozenset({SectionRole.RELATED, SectionRole.BACKGROUND})
_OPTIONAL = frozenset({"benchmark", "subject", "setting", "baseline"})
_NOTHING = re.compile(r"(?:null|none|n/?a|-|unknown|unspecified|not (?:specified|stated|"
                      r"applicable|reported))?\.?", re.IGNORECASE)


# Altri modi di dire i tipi di contributo.
_ALIASES = {
    ContributionType.METHOD: "approach technique algorithm model material system attack defense "
                             "detection",
    ContributionType.BENCHMARK_DATASET: "benchmark dataset corpus",
    ContributionType.EVALUATION_STUDY: "evaluation study experiment trial",
    ContributionType.TOOL_FRAMEWORK: "tool framework software library",
    ContributionType.THEORY_ANALYSIS: "theory analysis",
    ContributionType.SURVEY: "survey review overview systematization sok",
    ContributionType.POSITION: "position perspective opinion",
}
_TYPE_OF = {name: kind.value for kind, others in _ALIASES.items()
            for name in (kind.value.replace("_", " "), *others.split())}


class Llm(Protocol):
    """Ciò che serve di ``llm.client.OpenRouterChat``."""

    model: str

    def complete(self, prompt: str) -> Any: ...


class Plan(NamedTuple):
    """Che cosa resta da fare: i paper senza una scheda buona, e le schede che lo sono già."""

    papers: list[Paper]
    good: list[Card]


class Cards:
    """Le schede dei documenti di un catalogo (``contracts.CardService``)."""

    def __init__(self, catalog: Catalog, llm: Optional[Llm] = None) -> None:
        self._catalog, self._llm = catalog, llm

    def build_card(self, doc_id: DocId) -> Card:
        """La scheda del documento: quella salvata se è ancora buona, se no una nuova, che si paga.

        Raises:
            CatalogError: documento che il catalogo non ha, o non ancora ingerito.
        """
        paper = read(self._catalog, doc_id)
        return kept(paper) or write(paper, self._llm or chat())

    def validate_card(self, card: Card) -> list[str]:
        """Le regole che la scheda non rispetta sul documento com'è adesso."""
        return _rules(problems(card, read(self._catalog, card.identity.doc_id)))


def plan(catalog: Catalog, sample: Optional[int] = None, *, force: bool = False) -> Plan:
    """I paper da fare: uno per lavoro, anche se ha due PDF. Vale quello che ha già una scheda
    buona; se no si prova col primo che non ne ha una ``invalid``.

    ``sample``: solo tanti documenti, gli stessi di ``index --sample``.
    """
    pdfs: dict[WorkId, list[DocId]] = defaultdict(list)
    for row in passages.ready(catalog, sample):
        pdfs[row["work_id"]].append(row["doc_id"])
    found = Plan([], [])
    for doc_ids in pdfs.values():
        papers = [read(catalog, doc_id) for doc_id in doc_ids]
        good = next(filter(current, papers), None)
        if good and not force:
            found.good.append(kept(good))
        else:
            found.papers.append(good or next(
                (paper for paper in papers if not _is_invalid(load(paper.doc_id))), papers[0]))
    return found


def _is_invalid(card: Optional[Card]) -> bool:
    return card is not None and card.provenance.validation == "invalid"


def of_works(catalog: Catalog, work_ids: Sequence[WorkId]) -> list[Card]:
    """Le schede di queste opere, nell'ordine, con l'identità di adesso. Un'opera fusa con un'altra
    si trova anche col nome di prima; un ``doc:`` si chiede al catalogo (``work_for_doc``).

    Raises:
        InfraError: a un'opera manca una scheda buona.
    """
    status = documents.statuses(catalog)
    cards = []
    for work_id in work_ids:
        work = catalog.get_work(catalog.resolve_alias(work_id) or work_id)
        ready = (read(catalog, doc_id) for doc_id in (work.doc_ids if work else ())
                 if status[doc_id] == "done" and passages.path_of(doc_id).exists())
        cards.append(next(filter(None, map(current, ready)), None))
    if missing := [work_id for work_id, card in zip(work_ids, cards) if card is None]:
        raise InfraError(f"manca una scheda valida per {len(missing)} opere su {len(cards)} "
                         f"({missing[0]}): esegui «{corpora.command('cards')}»")
    return cards


def write_all(papers: Sequence[Paper], llm: Llm) -> Iterator[Card]:
    """Le schede dei paper, man mano che sono pronte e già salvate. Un errore che ferma il comando,
    o Ctrl-C, lascia finire solo le richieste in corso."""
    trial = path_of("prova")  # se non si può scrivere, lo si scopre prima di pagare
    write_atomic(trial, b"")
    trial.unlink()
    stop = Event()
    with ThreadPoolExecutor(settings.cards.workers, thread_name_prefix="cards") as pool:
        try:
            for done in as_completed(
                    [pool.submit(write, paper, llm, stop.is_set) for paper in papers]):
                yield done.result()
        except BaseException:
            stop.set()
            cost_meter.stop()
            raise


# ============================================================================
# Il paper
# ============================================================================

def read(catalog: Catalog, doc_id: DocId) -> Paper:
    """Il documento com'è dato al modello, con l'identità e le opere citate che ha adesso."""
    work = catalog.get_work(catalog.work_for_doc(doc_id) or "")
    if work is None or not passages.path_of(doc_id).exists():
        raise CatalogError(f"nessun documento {doc_id} già ingerito nel catalogo")
    skipped = _ABOUT_OTHERS if settings.cards.appendix else _ABOUT_OTHERS | {SectionRole.APPENDIX}
    lines: dict[str, Line] = {}
    everything = []
    marks, work_of = citations.marks(catalog, doc_id)
    for passage in roles.passages_of(catalog, doc_id, work.title):
        for sid, span in zip(passage.sids, passage.sent_spans):
            text = passage.text[span.start:span.end]
            everything.append((text, marks.get(sid, ())))
            if passage.section_role not in skipped:
                lines[sid] = Line(
                    " ".join(text.split()), passage.sent_attr[sid], passage.section_role,
                    tuple(passage.section_path), frozenset(
                        callout.work_id for callout in passage.callouts
                        if callout.sid == sid and callout.work_id))
    named = aliases.find(everything, aliases.title_name(work.title), work_of)
    names = {name: (work_of[ref_id], catalog.get_work(work_of[ref_id]).level)
             for name, ref_id in named.items() if ref_id in work_of}
    return Paper(doc_id, work, lines, names, frozenset(
        name for name, ref_id in named.items() if work_of.get(ref_id) != work.work_id))


def prompt_for(paper: Paper) -> str:
    """La richiesta: ogni frase su una riga, col suo ``sid`` e di chi parla."""
    parts = []
    for (path, section), group in groupby(paper.lines.items(),
                                          key=lambda item: (item[1].path, item[1].section)):
        parts.append(f"\n[{section.value}] {' > '.join(path)}".rstrip())
        parts += [f"{sid} {_MARKS[line.role]}| {line.text}" for sid, line in group]
    return get_prompt("CARDS").format(title=paper.work.title, paper="\n".join(parts).strip())


# ============================================================================
# La scheda
# ============================================================================

def path_of(doc_id: DocId) -> Path:
    return Path(settings.cards.dir) / f"{doc_id}.json"


def load(doc_id: DocId) -> Optional[Card]:
    """La scheda salvata, anche ``invalid``; None se non c'è."""
    path = path_of(doc_id)
    try:
        return Card.from_dict(upgraded(json.loads(path.read_bytes())))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise DataError(f"{path}: scheda illeggibile ({exc}); cancellala e rilancia") from exc


def current(paper: Paper) -> Optional[Card]:
    """La scheda salvata, se è ancora buona: stesso testo, stesso prompt, regole rispettate.
    L'identità e le opere citate sono quelle che il catalogo ha adesso."""
    card = load(paper.doc_id)
    if card is None or _is_invalid(card) or card.provenance.input_sha != _input_sha(paper) or (
            card.provenance.prompt_sha not in (_prompt_sha(), *settings.cards.accepted_prompts)):
        return None
    fresh = Card.from_dict({**_attributed(card.to_dict(), paper), "identity": _identity(paper)})
    return None if problems(fresh, paper) else fresh


def kept(paper: Paper) -> Optional[Card]:
    """``current``, e il file aggiornato se nel catalogo è cambiato qualcosa."""
    card = current(paper)
    if card and card != load(paper.doc_id):
        _save(card)
    return card


def write(paper: Paper, llm: Llm, stopped: Callable[[], bool] = lambda: False) -> Card:
    """Chiede la scheda al modello e la salva, buona o ``invalid``: una ``invalid`` però non prende
    il posto di una ancora buona. ``stopped``: se vero, niente più richieste."""
    first = prompt = prompt_for(paper)
    for _ in range(1 + RETRIES):
        if stopped():
            raise CancelledError
        try:
            answer = llm.complete(prompt).text
        except (RuntimeError, LLMUnavailable) as exc:
            # Un rifiuto, una risposta troncata o una richiesta respinta: ripetere non serve.
            if isinstance(exc, LLMUnavailable) and not about_the_request(exc):
                raise
            rule = "refusal" if isinstance(exc, LLMRefusal) else "answer"
            card, wrong = None, [Problem(rule, str(exc))]
            break
        card, wrong = _parse(answer, paper, llm.model)
        if not wrong:
            break
        logger.info("%s: risposta da correggere (%s)", paper.doc_id[:16], ", ".join(_rules(wrong)))
        prompt = first + "\n\n" + get_prompt("CARDS_RETRY").format(
            answer=answer.strip(),
            problems="\n".join(f"- {problem.detail}" for problem in wrong))
    if wrong:
        errors = _rules(wrong)
        provenance = _provenance(paper, llm.model, errors)
        card = card.model_copy(update={"provenance": provenance}) if card else Card(
            identity=CardIdentity(**_identity(paper)), problem="", method="",
            contribution_types=[], scope={"value": "adjacent", "reason": "scheda non scritta"},
            own_contributions=[], own_results=[], limitations=[], provenance=provenance)
        logger.warning("%s: scheda non valida (%s)", paper.doc_id[:16], "; ".join(
            problem.detail[:200] for problem in wrong[:5]))
    if not wrong or current(paper) is None:
        _save(card)
    return card


def _parse(answer: str, paper: Paper, model: str) -> tuple[Optional[Card], list[Problem]]:
    """La scheda di una risposta, se ne ha la forma, e che cosa non va."""
    try:
        data = answers.whole(_without_nulls(json.loads(
            answer[answer.find("{"):answer.rfind("}") + 1], strict=False)))
    except (ValueError, RecursionError) as exc:
        return None, [Problem("json", f"the answer is not valid JSON: {str(exc)[:200]}")]
    wrong = []
    if not data.get("own_results") and not str(data.get("no_results_reason") or "").strip():
        wrong.append(Problem("own_results", "own_results is empty: give the results, or say why "
                                            "there are none in no_results_reason"))
    wrong += _anchor(data, paper)
    wrong += [Problem("evidence", f"conditions[{n}]: evidence is empty")
              for n, part in enumerate(_listed(data.get("conditions")))
              if isinstance(part, dict) and not part.get("evidence")]
    data["contribution_types"] = _types(data.get("contribution_types"))
    data |= {"schema": "card/2", "identity": _identity(paper),
             "provenance": _provenance(paper, model).to_dict()}
    try:
        card = _card(_attributed(data, paper))
    except ValidationError as exc:
        return None, wrong + [
            Problem("shape", f"{'.'.join(map(str, error['loc']))}: {error['msg']}")
            for error in exc.errors()]
    return card, wrong + problems(card, paper)


def _card(data: dict[str, Any]) -> Card:
    """La scheda; i campi che ``card/2`` non ha, come ``no_results_reason``, si lasciano cadere."""
    try:
        return Card.model_validate(data)
    except ValidationError as exc:
        extra = [error["loc"] for error in exc.errors() if error["type"] == "extra_forbidden"]
        if not extra:
            raise
        for *path, name in extra:
            part = data
            for step in path:
                part = part[step]
            del part[name]
        return Card.model_validate(data)


def _without_nulls(data: Any) -> Any:
    """Un campo a null è un campo che manca, anche se il null è scritto a parole."""
    if isinstance(data, dict):
        optional = _OPTIONAL | ({"name"} if "text" in data else set())  # di un contributo
        return {name: _without_nulls(value) for name, value in data.items() if value is not None
                and not (name in optional and _NOTHING.fullmatch(str(value).strip()))}
    return [_without_nulls(value) for value in data] if isinstance(data, list) else data


def _anchor(data: dict[str, Any], paper: Paper) -> list[Problem]:
    """Gli id delle frasi, comunque siano scritti («s14 O», «14»), diventano riferimenti al
    documento; quelli che non ci sono cadono."""
    wrong = []
    for name, parts in data.items():
        for n, part in enumerate(parts if isinstance(parts, list) else ()):
            if isinstance(part, dict):
                if isinstance(part.get("value"), (int, float)):
                    part["value"] = str(part["value"])
                sids = [f"s{number}" for number in re.findall(
                    r"\d+", str(part.get("evidence", "")))]
                part["evidence"] = [f"{paper.doc_id}:{sid}" for sid in dict.fromkeys(sids)
                                    if sid in paper.lines]
                if unknown := [sid for sid in sids if sid not in paper.lines]:
                    wrong.append(Problem("evidence", f"{name}[{n}]: no sentence {unknown}"))
    return wrong


def _attributed(data: dict[str, Any], paper: Paper) -> dict[str, Any]:
    """Le opere che la scheda nomina, dal catalogo: solo un nome che il documento dà a una e una
    sola, e per quelle riportate solo se le loro frasi ne parlano."""
    works = data.get("reported_works")
    for work in works if isinstance(works, list) else ():
        if isinstance(work, dict):
            work_id, level = paper.names.get(str(work.get("name")), (None, None))
            evidence = work.get("evidence")
            talked = isinstance(evidence, list) and any(
                work_id in line.cites for _, line in paper.cited(evidence))
            work |= {"work_id": work_id, "level": level} if talked else {
                "work_id": None, "level": None}
    setup = data.get("setup")
    named = setup.get("benchmarks_datasets") if isinstance(setup, dict) else None
    for work in named if isinstance(named, list) else ():
        if isinstance(work, dict):
            work["work_id"] = paper.names.get(str(work.get("name")), (None,))[0]
    return data


def _types(given: Any) -> list[str]:
    """I tipi di contributo che si riconoscono, ognuno una volta."""
    values = given if isinstance(given, list) else [given]
    return list(dict.fromkeys(filter(None, (_TYPE_OF.get(_plain(str(one))) for one in values))))


def _listed(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _plain(term: str) -> str:
    return re.sub(r"[\s_-]+", " ", term.casefold()).strip()


def _identity(paper: Paper) -> dict[str, Any]:
    work = paper.work
    return {"work_id": work.work_id, "doc_id": paper.doc_id, "title": work.title,
            "authors": list(work.authors), "year": work.year, "venue": work.venue}


def _provenance(paper: Paper, model: str, errors: Sequence[str] = ()) -> CardProvenance:
    return CardProvenance(model=model, prompt_sha=_prompt_sha(), input_sha=_input_sha(paper),
                          validation="invalid" if errors else "valid", errors=list(errors))


def of_before(cards: Iterable[Card]) -> int:
    """Quante di queste schede sono fatte con un prompt di prima che vale ancora: il tema scritto lì
    può non essere quello di adesso."""
    return sum(card.provenance.prompt_sha != _prompt_sha() for card in cards)


def _prompt_sha() -> str:
    """Non quella di ``CARDS_RETRY``: una scheda che rispetta le regole le rispetta comunque."""
    return _sha(get_prompt("CARDS"))


def _input_sha(paper: Paper) -> str:
    """Solo il testo delle frasi: i ruoli cambiano quando il catalogo riconosce un'opera, e una
    scheda già pagata si ricontrolla senza rifarla."""
    return _sha("\n".join(f"{sid} {line.text}" for sid, line in paper.lines.items()))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _rules(wrong: Sequence[Problem]) -> list[str]:
    return sorted({problem.rule for problem in wrong})


def _save(card: Card) -> None:
    write_atomic(path_of(card.identity.doc_id), (card.to_json() + "\n").encode())


def chat() -> Llm:
    """Il modello del ruolo ``cards``."""
    from paperhunter.utils.llm_factory import get_llm

    return get_llm("cards", thinking_enabled=settings.cards.thinking)
