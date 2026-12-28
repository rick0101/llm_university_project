"""Il materiale di una sezione (``context_pack/1``): i paper, e le loro frasi da citare.

Una sottosezione ha i paper che le assegna l'outline (``build_context``): di ognuno la scheda
compatta e i passaggi più utili, metà perché rispondono alla sottosezione, metà perché sostengono
ciò che dice la scheda, che è quello che il Writer finirà per citare. Le parti che parlano di tutto
il survey hanno i passaggi che si trovano cercando nell'indice (``search_context``) e, di ogni
opera, ciò che ne dice il corpo già scritto: la cerca da sola trova quello che promette l'abstract.

Le frasi mostrate parlano anche di altre opere: dopo i paper ci sono quelle, dalle più nominate,
perché chi nomina un metodo citi chi l'ha fatto (``_named``). Un'opera che il corpus non ha si
mostra solo se ne parlano almeno due paper di autori diversi, con ciò che ne dicono loro.

Il Writer vede i paper come ``P1``, ``P2``, … e ogni frase col suo numero e con di chi parla: cita
quelle (``draft``), non le chiavi.

Il budget è in token e non taglia mai un testo a metà. Un paper assegnato (``papers``) c'è sempre,
almeno con la scheda; il posto che resta va, nell'ordine, al primo passaggio di ognuno, alle schede
dei richiami (``also``), agli altri passaggi dei paper assegnati e a quelli dei richiami. Ciò che
non entra si salta, e si prova con ciò che segue.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple, Optional

from paperhunter import corpora, runs
from paperhunter.agents.draft import Said, Source, Sources, keys, sentences, strangers
from paperhunter.agents.state import SectionDraft, SectionOutline
from paperhunter.attribution import aliases
from paperhunter.attribution.roles import ABOUT_OTHERS, is_survey, pools_studies
from paperhunter.cards import view
from paperhunter.catalog import citations
from paperhunter.catalog.keys import surname, to_ascii
from paperhunter.catalog.store import Catalog
from paperhunter.errors import DataError, IndexNotReady, InfraError
from paperhunter.indexing import diagnostics, vector_index
from paperhunter.indexing.retrieval_service import Retrieval, fuse
from paperhunter.models import (
    BibKey,
    Card,
    ChunkId,
    ContextBlock,
    ContextPack,
    ContextRequest,
    ContributionType,
    DocId,
    DroppedItem,
    EvidenceUnit,
    NotShown,
    PassageHit,
    PassagePayloadV4,
    SectionRole,
    SentenceRole,
    Sid,
    WorkId,
    WorkRecord,
    parse_evidence_ref,
)
from paperhunter.utils.files import write_atomic
from paperhunter.utils.logging_setup import get_logger
from paperhunter.utils.prompt_loader import get_prompt
from paperhunter.utils.token_counter import estimate_tokens

logger = get_logger(__name__)

CONTEXT_NAME = "context.jsonl"
COVERAGE_NAME = "paper_coverage.json"
_PASSAGES = {"primary": 6, "secondary": 2}  # al più, per paper
# Le altre sezioni parlano d'altri, o sono piene di materiale che non è testo degli autori.
_SECTIONS = [role.value for role in SectionRole if role not in (
    SectionRole.RELATED, SectionRole.BACKGROUND, SectionRole.APPENDIX)]
_MARKS = {SentenceRole.OWN: "O", SentenceRole.MIXED: "M", SentenceRole.REPORTED: "R",
          SentenceRole.BACKGROUND: "-"}
# Dove, se niente dice il contrario, parlano gli autori: come per le schede (``cards.validators``).
_THEIRS = frozenset({SectionRole.TABLE, SectionRole.CAPTION, SectionRole.LIMITATIONS})
_TO_USE = frozenset({ContributionType.METHOD, ContributionType.TOOL_FRAMEWORK,
                     ContributionType.BENCHMARK_DATASET})
_LABELS = {"primary": " ASSIGNED", "secondary": " RELATED", "found": "", "named": " NAMED"}
_UNLIKE = " UNLIKE THE OTHERS"
_NAMED, _CARRIERS = 12, 3  # opere nominate, e quante frasi di altri su una che il corpus non ha
_DESCRIBE = (SectionRole.RELATED, SectionRole.BACKGROUND, SectionRole.INTRODUCTION)
_BARE = (SectionRole.TABLE, SectionRole.CAPTION, SectionRole.APPENDIX)  # non dicono che cos'è
_FOUND, _FOUND_PER_QUERY = 25, 30  # passaggi per una parte che cerca in tutto l'indice
_FORMAT = get_prompt("WRITER_CONTEXT_FORMAT")


class Paper(NamedTuple):
    """Un paper da mostrare: l'opera, il documento e, se l'ha dato l'outline, la scheda: la
    compatta, e in che condizioni gli autori hanno misurato, che serve a confrontarli."""

    work: WorkRecord
    doc_id: DocId
    card: Optional[Card] = None


# Di ogni opera, che cosa ne dice il corpo del survey e le frasi che cita (``survey.established``).
Established = Mapping[BibKey, Sequence[tuple[str, Sequence[Sid]]]]


class Context(NamedTuple):
    """Che cosa si mostra al Writer, il testo per il prompt e le frasi che può citare. ``papers``:
    del testo, la parte di ogni paper."""

    pack: ContextPack
    text: str
    sources: Sources
    papers: Mapping[int, str] = {}


def _after_a_correction() -> str:
    return (f"Se nel corpus è cambiato qualcosa, poi '{corpora.command('map')}' e "
            f"'{corpora.command('outline --keep')}'. Ci vuole un 'write' nuovo: una ripresa ha "
            "l'outline con cui è partita")


def papers_of(catalog: Catalog, service: Retrieval,
              work_ids: Sequence[WorkId]) -> dict[WorkId, Paper]:
    """I paper di un outline, sotto il nome che hanno lì.

    Raises:
        InfraError: uno non si può citare, non ha una scheda buona o non sta nell'indice.
    """
    works = {name: catalog.get_work(catalog.resolve_alias(name) or name) for name in work_ids}
    if lost := [name for name, work in works.items()
                if work is None or not work.citable or not work.in_corpus]:
        raise InfraError(
            f"{len(lost)} paper dell'outline non sono nel corpus o non si possono citare "
            f"({lost[0]}): correggili in outline.json, o toglili. {_after_a_correction()}")
    if twice := [work_id for work_id, times in Counter(
            work.work_id for work in works.values()).items() if times > 1]:
        raise InfraError(f"due paper dell'outline sono la stessa opera ({twice[0]}): lasciane uno "
                         f"in outline.json. {_after_a_correction()}")
    papers = {name: Paper(works[name], card.identity.doc_id, view.compact(card).model_copy(
                  update={"conditions": card.conditions, "setup": card.setup}))
              for name, card in zip(works, service.get_cards([
                  work.work_id for work in works.values()], mode="full"))}
    indexed = vector_index.read_manifest().points
    if absent := [name for name, paper in papers.items() if paper.doc_id not in indexed]:
        raise IndexNotReady(f"{len(absent)} paper dell'outline non sono nell'indice "
                            f"({absent[0]}): esegui «{corpora.command('index')}»")
    return papers


# ============================================================================
# Il pack
# ============================================================================

@dataclass
class _Entry:
    """Un paper chiesto e che cosa se ne mostra."""

    number: int  # quello di ``P3``: il posto tra i paper chiesti, anche se qualcuno non si mostra
    paper: Paper
    priority: str
    best: Sequence[PassagePayloadV4] = ()  # dal più utile
    # Le frasi a sostegno della scheda, o di ciò che ne dice il corpo del survey (``recalled``).
    backing: Mapping[Sid, Said] = field(default_factory=dict)
    recalled: Sequence[tuple[str, Sequence[Sid]]] = ()
    shown: Optional[list[PassagePayloadV4]] = None  # None: nemmeno la scheda
    # Frasi di altri, se il paper non c'è. Il numero viene dalla frase, non dal posto: in una
    # ripresa possono essere altre, e una citazione non deve passare a una frase diversa.
    told: Mapping[Sid, tuple[Sid, PassagePayloadV4]] = field(default_factory=dict)
    name: Optional[str] = None  # di ciò che gli autori hanno fatto, se la scheda non si mostra
    # Se è diverso dagli altri: chi scrive tende a lasciarlo da parte. Il testo dice in che cosa.
    unlike: Optional[str] = None

    @property
    def work_id(self) -> WorkId:
        return self.paper.work.work_id


def build_context(service: Retrieval, catalog: Catalog, papers: Mapping[WorkId, Paper],
                  req: ContextRequest, unlike: Mapping[WorkId, str] = {}) -> Context:
    """Il contesto di ``req``; i suoi paper stanno in ``papers`` (``papers_of``). ``unlike``: quelli
    diversi dagli altri, e in che cosa (``SectionOutline.unlike``)."""
    start = time.perf_counter()
    asked = [("primary", name) for name in req.assigned_primary]
    asked += [("secondary", name) for name in req.assigned_secondary]
    entries = [_Entry(number, papers[name], priority, unlike=unlike.get(name))
               for number, (priority, name) in enumerate(asked, start=1)]
    _choose(service, entries, req)
    return _shown(service, catalog, entries, req, start)


def search_context(service: Retrieval, catalog: Catalog, req: ContextRequest,
                   established: Established = {}, cited: Established = {},
                   chosen: Sequence[BibKey] = (), unlike: Mapping[WorkId, str] = {}) -> Context:
    """Il contesto di una parte che non ha i suoi paper: le opere del corpo da cui parte
    (``chosen``), poi i passaggi che rispondono a ``req``, da più opere possibile tra quelle che si
    possono citare; e di ognuna ciò che il corpo ne dice già. ``cited``: che cosa ne dice la bozza
    di quella parte, se c'è: ciò che cita resta citabile."""
    start = time.perf_counter()
    passage_of: dict[ChunkId, PassagePayloadV4] = {}
    rankings = []
    for query in req.queries:
        found = service.search(query, filters={"section_role": _SECTIONS},
                               k=_FOUND_PER_QUERY)
        diagnostics.record_search(req.unit_id, found)
        rankings.append([hit.passage.chunk_id for hit in found.hits])
        passage_of |= {hit.passage.chunk_id: hit.passage for hit in found.hits}
    best: dict[WorkId, list[PassagePayloadV4]] = {}
    works: dict[WorkId, WorkRecord] = {}
    for passage in (passage_of[chunk_id] for chunk_id, _ in fuse(rankings)):
        work_id = catalog.work_for_doc(passage.doc_id)
        work = catalog.get_work(work_id) if work_id else None
        if work is None or not work.citable:
            continue
        works[work_id] = work
        some = best.setdefault(work_id, [])
        # Un solo documento per opera: il numero di una frase vale lì.
        if len(some) < _PASSAGES["secondary"] and passage.doc_id in (
                {one.doc_id for one in some} or {passage.doc_id}):
            some.append(passage)
    turns = sorted((turn, place, work_id) for place, (work_id, some) in enumerate(best.items())
                   for turn in range(len(some)))[:_FOUND]
    kept = Counter(work_id for _, _, work_id in turns)
    entries = {work_id: _Entry(0, Paper(works[work_id], best[work_id][0].doc_id), "found",
                               best[work_id][:count]) for work_id, count in kept.items()}
    first = {}
    for work_id in filter(None, map(catalog.work_for_key, dict.fromkeys((*chosen, *cited)))):
        work, card = catalog.get_work(work_id), _card(service, work_id)
        there = entries.get(work_id)
        if there and (card is None or card.identity.doc_id == there.paper.doc_id):
            first[work_id] = there
        elif work and work.citable and card:  # il corpo ha citato il documento della scheda
            first[work_id] = _Entry(0, Paper(work, card.identity.doc_id), "found")
        if card and work_id in first:
            first[work_id].name = _made(card)
    both = [*first.values(), *(one for work_id, one in entries.items() if work_id not in first)]
    _recall(service, both, established, cited)
    # Senza un passaggio, si mostra solo se c'è una sua frase da citare.
    shown = [entry for entry in both if entry.best or entry.backing]
    others = {catalog.resolve_alias(name) or name: note for name, note in unlike.items()}
    for number, entry in enumerate(shown, start=1):
        entry.number, entry.unlike = number, others.get(entry.work_id)
    return _shown(service, catalog, shown, req, start)


def _recall(service: Retrieval, entries: Sequence[_Entry], established: Established,
            cited: Established) -> None:
    """Che cosa dice il corpo di ogni opera, con le frasi che ha citato: quelle degli autori, e
    quelle che le continuano. Le frasi di ``cited`` si possono citare e basta: il corpo può non
    averle più. Si cita il documento della scheda: di un altro le stesse ``s12`` sarebbero altre
    frasi."""
    mine = [(entry, established.get(key, ()), cited.get(key, ())) for entry in entries
            if (key := entry.paper.work.bibtex_key) in {**established, **cited}
            and (card := _card(service, entry.work_id))
            and card.identity.doc_id == entry.paper.doc_id]
    passage_of = {f"{hit.passage.doc_id}:{sid}": hit.passage for hit in service.fetch_passages(
        sids=[f"{entry.paper.doc_id}:{sid}" for entry, said, own in mine
              for _, sids in (*said, *own) for sid in sids]) for sid in hit.passage.sids}
    for entry, said, own in mine:
        lines = {sid: one for _, sids in (*said, *own) for sid in sids
                 if (passage := passage_of.get(f"{entry.paper.doc_id}:{sid}"))
                 and (one := said_of(passage, entry.paper.work.title)[sid]).mark != "R"}
        parts = [(text, [sid for sid in sids if sid in lines]) for text, sids in (*said, *own)]
        holds = [any(lines[sid].mark in "OM" for sid in sids) for _, sids in parts]
        entry.recalled = [part for part, ok in zip(parts[:len(said)], holds) if ok]
        entry.backing = {sid: lines[sid] for (_, sids), ok in zip(parts, holds) if ok
                         for sid in sids}


def _card(service: Retrieval, work_id: WorkId) -> Optional[Card]:
    """La scheda di un'opera del corpus, se ne ha una buona."""
    try:
        [card] = service.get_cards([work_id])
    except (InfraError, DataError):
        return None
    return card


def _shown(service: Retrieval, catalog: Catalog, entries: Sequence[_Entry], req: ContextRequest,
           start: float) -> Context:
    """Quello che sta nel budget, dal più importante; un decimo è per le opere nominate."""
    room = req.token_budget - sum(req.reserved_tokens.values())
    tokens = {"frame": estimate_tokens(_FORMAT) + 2, "cards": 0, "passages": 0, "named": 0}
    used: list[PassagePayloadV4] = []

    def put(entry: _Entry, passage: Optional[PassagePayloadV4], limit: int) -> bool:
        """Mostra una scheda (``None``) o un passaggio, se entra."""
        cost = estimate_tokens(passage_text(passage, entry.paper.work.title) if passage else
                               _head(entry) + _behind(entry))
        fits = sum(tokens.values()) + cost <= limit
        if passage is None and (fits or entry.priority == "primary"):
            entry.shown = []
            tokens["named" if entry.priority == "named" else "cards"] += cost
        elif passage and fits and entry.shown is not None:
            entry.shown.append(passage)
            used.append(passage)
            tokens["passages"] += cost
        else:
            return False
        return True

    waiting = deque(_by_importance(entries))
    while waiting and put(*waiting[0], room - room // 10):
        waiting.popleft()
    named = _named(service, catalog, entries)
    for entry in named:
        put(entry, None, room)
    dropped = [DroppedItem(component="passage", work_id=entry.work_id, reason="budget")
               for entry, passage in waiting
               if not put(entry, passage, room) and passage and entry.shown is not None]
    diagnostics.record_context(req.unit_id, req.queries, max(1, len(used) + len(dropped)), [
        PassageHit(passage=passage, rank=rank, score=1.0)
        for rank, passage in enumerate(used, start=1)], time.perf_counter() - start)

    shown = [entry for entry in (*entries, *named) if entry.shown is not None]
    for entry in shown:
        entry.shown.sort(key=lambda passage: passage.order or 0)
    names = _called(passage for entry in shown for passage in (
        *entry.shown, *(passage for _, passage in entry.told.values())))
    blocks = [_block(entry) for entry in shown]
    pack = ContextPack(
        run_id=req.run_id, unit_id=req.unit_id, blocks=blocks, dropped=dropped,
        tokens=tokens | {"total": sum(tokens.values())},
        not_shown=[NotShown(work_id=entry.work_id, reason="budget") for entry in entries
                   if entry.shown is None],
        carrier_resolved_work_ids=sorted({
            cited for block in blocks for unit in block.units
            if unit.role is SentenceRole.REPORTED for cited in unit.cites}),
        shown_chunk_ids=[passage.chunk_id for entry in shown for passage in entry.shown])
    texts = {entry.number: "".join((_head(entry), _behind(entry), *(
        passage_text(passage, entry.paper.work.title) for passage in entry.shown)))
        for entry in shown}
    return Context(pack, f"{_FORMAT}\n{''.join(texts.values())}",
                   {entry.number: _source(entry, names) for entry in shown}, texts)


def _choose(service: Retrieval, entries: Sequence[_Entry], req: ContextRequest) -> None:
    """I passaggi di ogni paper, dal più utile: a turno, uno che risponde alle domande e uno che
    sostiene la scheda. E le frasi a sostegno della scheda, anche se il passaggio non si mostra."""
    most = max(_PASSAGES.values())
    where = {"doc_id": [entry.paper.doc_id for entry in entries], "section_role": _SECTIONS}
    passage_of: dict[ChunkId, PassagePayloadV4] = {}
    answers: dict[DocId, list[list[ChunkId]]] = defaultdict(list)
    for query in req.queries:
        found = service.search(query, filters=where, k=most * len(entries), mmr=1.0,
                               max_per_paper=most)
        diagnostics.record_search(req.unit_id, found)
        ranking: dict[DocId, list[ChunkId]] = defaultdict(list)
        for hit in found.hits:
            passage_of[hit.passage.chunk_id] = hit.passage
            ranking[hit.passage.doc_id].append(hit.passage.chunk_id)
        for doc_id, chunk_ids in ranking.items():
            answers[doc_id].append(chunk_ids)

    cards = [(entry, entry.paper.card) for entry in entries]
    chunk_of = {}
    for hit in service.fetch_passages(sids=[
            ref for _, card in cards for part in (
                *card.own_contributions, *card.own_results, *card.limitations, *card.conditions)
            for ref in part.evidence]):
        passage_of[hit.passage.chunk_id] = hit.passage
        chunk_of |= {(hit.passage.doc_id, sid): hit.passage.chunk_id for sid in hit.passage.sids}
    for entry, card in cards:
        made, held = ([ref for part in parts for ref in map(parse_evidence_ref, part.evidence)
                       if ref in chunk_of]
                      for parts in ((*card.own_contributions, *card.own_results),
                                    (*card.limitations, *card.conditions)))
        entry.best = [passage_of[chunk_id] for chunk_id, _ in fuse([
            [chunk_id for chunk_id, _ in fuse(answers[entry.paper.doc_id])],
            list(dict.fromkeys(chunk_of[ref] for ref in made))])]
        entry.backing = {ref[1]: said for ref in (*made, *held)
                         if (said := said_of(
                             passage_of[chunk_of[ref]], entry.paper.work.title)[ref[1]]
                             ).mark in "OM"}


def _by_importance(entries: Sequence[_Entry]
                   ) -> Iterator[tuple[_Entry, Optional[PassagePayloadV4]]]:
    """Che cosa mostrare, dal più importante: una scheda (``None``) o un passaggio, a turno tra i
    paper perché il posto non lo prenda tutto il primo."""
    mine = [entry for entry in entries if entry.priority == "primary"]
    others = [entry for entry in entries if entry.priority != "primary"]

    def turns(some: Sequence[_Entry], first: int, last: int):
        for turn in range(first, last):
            yield from ((entry, entry.best[turn]) for entry in some if turn < len(entry.best))

    yield from ((entry, None) for entry in mine)
    yield from turns(mine, 0, 1)
    yield from ((entry, None) for entry in others)
    yield from turns(mine, 1, _PASSAGES["primary"])
    yield from turns(others, 0, _PASSAGES["secondary"])


def _named(service: Retrieval, catalog: Catalog, entries: Sequence[_Entry]) -> list[_Entry]:
    """Le opere di cui parlano le frasi mostrate e che non sono tra i paper, dalle più nominate: una
    del corpus coi suoi contributi, le altre con ciò che ne dicono altri."""
    where: dict[WorkId, set[tuple[DocId, Optional[Sid]]]] = defaultdict(set)
    for entry in entries:
        for passage in entry.shown or ():
            for callout in passage.callouts:
                if callout.work_id:
                    name = catalog.resolve_alias(callout.work_id) or callout.work_id
                    where[name].add((passage.doc_id, callout.sid))
    for entry in entries:
        where.pop(entry.work_id, None)
    ranked = sorted(where, key=lambda name: (
        -len({doc_id for doc_id, _ in where[name]}), -len(where[name]), name))
    works = [work for name in ranked if (work := catalog.get_work(name)) and work.citable]
    indexed = vector_index.read_manifest().points
    cards: dict[WorkId, Card] = {}
    refs: dict[WorkId, list[tuple[DocId, Sid]]] = {}
    for work in works[:2 * _NAMED]:
        if work.in_corpus:  # senza una scheda buona è come una che non c'è
            card = _card(service, work.work_id)
            if card and card.identity.doc_id in indexed:
                cards[work.work_id] = card
                refs[work.work_id] = [ref for part in card.own_contributions
                                      for ref in map(parse_evidence_ref, part.evidence)]
                continue
        refs[work.work_id] = sorted(
            citations.only_about(catalog, work.work_id),
            key=lambda ref: ref not in where[work.work_id])
    passage_of = {(hit.passage.doc_id, sid): hit.passage for hit in service.fetch_passages(
        sids=[f"{doc_id}:{sid}" for some in refs.values() for doc_id, sid in some])
        for sid in hit.passage.sids}
    named = []
    for work in works[:2 * _NAMED]:
        number, card = len(entries) + len(named) + 1, cards.get(work.work_id)
        if card is None:
            told = _told(catalog, work, [(sid, passage_of[doc_id, sid]) for doc_id, sid in refs[
                work.work_id] if (doc_id, sid) in passage_of])
            if told:
                named.append(_Entry(number, Paper(work, ""), "named", told=told))
            continue
        for part in card.own_contributions:
            backing = {sid: said for doc_id, sid in map(parse_evidence_ref, part.evidence)
                       if (doc_id, sid) in passage_of
                       and (said := said_of(passage_of[doc_id, sid], work.title)[sid]).mark in "OM"}
            if backing:
                short = card.model_copy(update={
                    "own_contributions": [part], "own_results": [], "limitations": []})
                named.append(_Entry(number, Paper(work, card.identity.doc_id, short), "named",
                                    backing=backing))
                break
    return named[:_NAMED]


def _told(catalog: Catalog, work: WorkRecord,
          said: Sequence[tuple[Sid, PassagePayloadV4]]
          ) -> dict[Sid, tuple[Sid, PassagePayloadV4]]:
    """Le frasi con cui altri paper dicono che cos'è quest'opera: una per paper, di autori tutti
    diversi. Nessuna, se non sono almeno due."""
    chosen: dict[Sid, tuple[Sid, PassagePayloadV4]] = {}
    met: set[tuple[str, str]] = set()
    authors = {surname(author).casefold() for author in work.authors}
    for sid, passage in sorted(said, key=lambda one: one[1].section_role not in _DESCRIBE):
        carrier = catalog.get_work(catalog.work_for_doc(passage.doc_id))
        people = set(map(_person, carrier.authors))
        # Le opere che nomina soltanto, senza citarle: «AutoDAN extends GCG [1]» parla di AutoDAN.
        about = _about(catalog, passage, sid)
        if (passage.sent_attr.get(sid) is SentenceRole.REPORTED and about == {work.work_id}
                and passage.section_role not in _BARE and people
                and not strangers(sentence_of(passage, sid), authors)
                and carrier.work_id != work.work_id and met.isdisjoint(people)):
            code = hashlib.sha256(f"{passage.doc_id}:{sid}".encode()).hexdigest()
            chosen[f"s{1000 + int(code[:8], 16) % 9000}"] = sid, passage
            met |= people
            if len(chosen) == _CARRIERS:
                break
    return chosen if len(chosen) > 1 else {}


def speaks_of(catalog: Catalog, passage: PassagePayloadV4, sid: Sid, key: BibKey) -> bool:
    """Se una frase si può ancora citare per quest'opera: nel suo paper non è su altri, in quello di
    altri parla solo di lei. Fra due comandi un PDF può cambiare lavoro, e una frase voce."""
    work_id = catalog.work_for_key(key)
    others = passage.sent_attr.get(sid) is SentenceRole.REPORTED
    if work_id == catalog.work_for_doc(passage.doc_id):
        return not others
    return others and _about(catalog, passage, sid) == {work_id}


def _about(catalog: Catalog, passage: PassagePayloadV4, sid: Sid) -> set[Optional[WorkId]]:
    """Le opere di cui parla una frase; ``None``: una che si nomina soltanto, senza citarla."""
    return {one.work_id and (catalog.resolve_alias(one.work_id) or one.work_id)
            for one in passage.callouts if one.sid == sid}


def _person(author: str) -> tuple[str, str]:
    """L'ultimo cognome e l'iniziale: «Andy Zou», «A. Zou» e «Zou, Andy» sono la stessa persona."""
    family, _, given = author.partition(",")
    if not given:
        return surname(author).casefold(), to_ascii(author).strip()[:1].casefold()
    return surname(family).casefold(), to_ascii(given).strip()[:1].casefold()


def _called(passages: Iterable[PassagePayloadV4]) -> dict[WorkId, str]:
    """Il nome con cui almeno due documenti chiamano un'opera, se è solo suo."""
    votes: dict[WorkId, dict[str, set[DocId]]] = defaultdict(lambda: defaultdict(set))
    for passage in passages:
        work_of = {one.ref_local_id: one.work_id for one in passage.callouts if one.work_id}
        for one in passage.callouts:
            name = passage.text[one.start:one.end]
            if one.work_id and aliases.is_name(name):
                votes[one.work_id][name].add(passage.doc_id)
        for name, ref_id in aliases.find([(passage.text, [
                aliases.Mark(one.start, one.end, one.ref_local_id)
                for one in passage.callouts])]).items():
            if ref_id in work_of:
                votes[work_of[ref_id]][name].add(passage.doc_id)
    shared = Counter(name for found in votes.values() for name in found)
    return {work_id: name for work_id, found in votes.items()
            for name in [max(found, key=lambda one: len(found[one]))]
            if shared[name] == 1 and len(found[name]) > 1}


def _block(entry: _Entry) -> ContextBlock:
    work = entry.paper.work
    shown = [(sid, text, passage) for passage in entry.shown or ()
             for sid, text in _sentences(passage)]
    shown += [(sid, sentence_of(passage, sid), passage) for sid, passage in entry.told.values()]
    return ContextBlock(
        work_id=work.work_id, title=work.title, key=work.bibtex_key,
        priority="primary" if entry.priority == "primary" else "secondary",
        authors=work.authors, first_public_date=work.first_public_date,
        card_view="compact" if entry.paper.card else None,
        units=[EvidenceUnit(
            doc_id=passage.doc_id, sid=sid, role=passage.sent_attr.get(
                sid, SentenceRole.BACKGROUND), text=text,
            text_sha256=hashlib.sha256(text.encode()).hexdigest(),
            work_id=None if entry.told else work.work_id,
            cites=sorted({callout.work_id for callout in passage.callouts
                          if callout.sid == sid and callout.work_id}),
            chunk_id=passage.chunk_id, section_role=passage.section_role)
            for sid, text, passage in shown])


def _sentences(passage: PassagePayloadV4) -> Iterator[tuple[Sid, str]]:
    return ((sid, passage.text[span.start:span.end])
            for sid, span in zip(passage.sids, passage.sent_spans))


def sentence_of(passage: PassagePayloadV4, sid: Sid) -> str:
    """Una frase del passaggio, come la vede chi scrive e chi giudica."""
    return " ".join(dict(_sentences(passage))[sid].split())


def said_of(passage: PassagePayloadV4, title: str) -> dict[Sid, Said]:
    """Ogni frase di un passaggio, e di chi parla; ``title`` è del paper: la tabella di una rassegna
    dice ciò che hanno fatto altri, e i limiti sono suoi solo se raccoglie gli studi con metodo."""
    theirs = passage.section_role in _THEIRS and not any(
        map(ABOUT_OTHERS.search, passage.section_path)) and (
            not is_survey(title)
            or passage.section_role is SectionRole.LIMITATIONS and pools_studies(title))
    said = {}
    for sid, text in _sentences(passage):
        mark = _MARKS[passage.sent_attr.get(sid, SentenceRole.BACKGROUND)]
        said[sid] = Said("O" if mark == "-" and theirs else mark, " ".join(text.split()))
    return said


def _source(entry: _Entry, names: Mapping[WorkId, str]) -> Source:
    """Che cosa si può citare di un paper: le frasi mostrate e quelle a sostegno della scheda o di
    ciò che ne dice il survey, o ciò che ne dicono altri. ``names``: come lo chiama chi lo cita."""
    work, card, said = entry.paper.work, entry.paper.card, dict(entry.backing)
    for passage in entry.shown or ():
        said |= said_of(passage, work.title)
    told = {}
    for tag, (sid, passage) in entry.told.items():
        said[tag] = Said("T", sentence_of(passage, sid))
        told[tag] = f"{passage.doc_id}:{sid}"
    years = {work.year, work.first_public_date.year if work.first_public_date else None}
    return Source(key=work.bibtex_key, doc_id=entry.paper.doc_id,
                  title=" ".join(work.title.split()), authors=work.authors,
                  years=years - {None}, said=said, told=told,
                  usable=card is None or not _TO_USE.isdisjoint(card.contribution_types),
                  name=aliases.title_name(work.title) or (
                      _made(card) if card else entry.name) or names.get(work.work_id))


def _made(card: Card) -> Optional[str]:
    """Come si chiama ciò che gli autori hanno fatto, se è un nome."""
    return next((part.name for part in card.own_contributions
                 if part.name and aliases.is_name(part.name)), None)


# ============================================================================
# Il testo
# ============================================================================

def _head(entry: _Entry) -> str:
    """L'intestazione e la scheda, o ciò che ne dice il survey, con le frasi da citare."""
    work, card = entry.paper.work, entry.paper.card
    authors = ", ".join(work.authors[:3]) + (" et al." if len(work.authors) > 3 else "")
    first = work.first_public_date
    when = f"{work.year or 'year unknown'}" + (
        f" (first public in {first.year})" if first and first.year != work.year else "")
    return (f"\n=== P{entry.number}{_LABELS[entry.priority]}"
            f"{_UNLIKE * (entry.unlike is not None)} ===\n"
            f"{' '.join(work.title.split())}. {authors or 'Authors unknown'}, {when}\n"
            + (f"What sets it apart: {entry.unlike}\n" if entry.unlike else "")
            + (f"Card:\n{view.text(card, entry.backing)}\n" if card else "")
            + ("What this survey already says of it:\n" if entry.recalled else "")
            + "".join(f"- {text} ({', '.join(sids)})\n" for text, sids in entry.recalled)
            + ("What other papers say of it:\n" if entry.told else "")
            + "".join(f"{tag} T: {sentence_of(passage, sid)}\n"
                      for tag, (sid, passage) in entry.told.items()))


def _behind(entry: _Entry) -> str:
    """Le frasi a cui rimanda la scheda e che nessun passaggio mostrato ha: chi le cita le deve aver
    lette, non solo il riassunto."""
    there = {sid for passage in entry.shown or () for sid in passage.sids}
    lines = [f"{sid} {said.mark}: {said.text}\n" for sid, said in sorted(
        entry.backing.items(), key=lambda one: int(one[0][1:])) if sid not in there]
    return "".join(["--- Sentences behind the card ---\n", *lines]) if (
        lines and entry.paper.card) else ""


def passage_text(passage: PassagePayloadV4, title: str) -> str:
    """Un passaggio del paper con questo titolo, una frase per riga."""
    return (f"--- {' > '.join(passage.section_path) or passage.section_role.value} ---\n"
            + "".join(f"{sid} {one.mark}: {one.text}\n" for sid, one in said_of(
                passage, title).items()))


# ============================================================================
# Il registro del run
# ============================================================================

def record(pack: ContextPack) -> None:
    """Il pack in ``context.jsonl`` del run, senza i testi: hash e id bastano a ritrovarli."""
    row = pack.to_dict()
    for block in row["blocks"]:
        for unit in block["units"]:
            unit["text"] = None
    diagnostics.append(CONTEXT_NAME, row)


def _recorded(run_dir: Path) -> Iterator[ContextPack]:
    """I pack che un run ha registrato."""
    path = run_dir / CONTEXT_NAME
    for line in path.read_bytes().split(b"\n") if path.exists() else ():
        try:
            if line:
                yield ContextPack.from_json(line)
        except ValueError:  # il processo è morto mentre la scriveva: il survey è già pagato
            logger.warning("Riga illeggibile in %s", path)


def carry(run_dir: Path, units: Mapping[str, str]) -> None:
    """Nel registro di questo run, che cosa si era letto in un altro per le sezioni che ne restano;
    ``units``: la chiave di allora → quella di adesso."""
    for pack in _recorded(run_dir):
        if pack.unit_id in units:
            record(pack.model_copy(update={"unit_id": units[pack.unit_id]}))


def coverage(catalog: Catalog, outline: Iterable[SectionOutline],
             sections: Mapping[str, SectionDraft]) -> list[dict[str, Any]]:
    """Che fine ha fatto ogni paper dell'outline: in quale sottosezione sta, se il Writer l'ha
    visto lì, in quali sezioni è citato e in quante frasi fuori dalle tabelle, perché è rimasto
    fuori; e se è fra quelli che somigliano meno agli altri. Va in ``paper_coverage.json`` del run;
    senza un run non si sa che cosa si è mostrato, e la lista è vuota."""
    run = runs.current()
    if run is None:
        return []
    # Dopo la scrittura due opere possono essersi fuse, in una ripresa.
    shown = {pack.unit_id: {catalog.resolve_alias(name) or name for name in pack.shown_work_ids()}
             for pack in _recorded(run.run_dir)}

    def work_of(key: str) -> Optional[WorkId]:
        return catalog.work_for_key(key) or catalog.resolve_alias(key)

    cited_in: dict[Optional[WorkId], list[str]] = defaultdict(list)
    said: Counter[Optional[WorkId]] = Counter()
    skipped: dict[tuple[str, Optional[WorkId]], str] = {}
    for key, draft in sections.items():
        for cited in sorted(draft.unique_citation_keys()):
            cited_in[work_of(cited)].append(key)
        said.update(work_of(cited) for one in sentences(draft.marked) if not one.header
                    for cited in keys(one.text))
        skipped |= {(key, work_of(left)): why for left, why in draft.skipped.items()
                    if left not in draft.unique_citation_keys()}
    papers = []
    for unit in outline:
        for name in unit.papers:
            work = catalog.get_work(catalog.resolve_alias(name) or name)
            work_id = work.work_id if work else name
            papers.append({
                "work_id": work_id, "key": work.bibtex_key if work else None, "unit": unit.key,
                "shown": work_id in shown.get(unit.key, ()), "cited_in": cited_in[work_id],
                "sentences": said[work_id], "unlike": name in unit.unlike,
                "skipped": skipped.get((unit.key, work_id))})
    if papers:
        try:
            write_atomic(run.run_dir / COVERAGE_NAME, (json.dumps(
                {"run_id": run.run_id, "papers": papers}, ensure_ascii=False, indent=1) + "\n"
                ).encode("utf-8"))
        except OSError as exc:  # il survey è già pagato: si esporta lo stesso
            logger.warning("%s non scritto: %s", COVERAGE_NAME, exc)
    return papers
