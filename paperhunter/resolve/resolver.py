"""``Resolver``: dato ciò che un documento o una voce bibliografica dichiara, il suo lavoro.

Prima gli identificatori, poi il titolo: in DBLP, che è locale, poi in Crossref. Ad arXiv i titoli
non si chiedono: risponde in decine di secondi, e i suoi preprint di informatica sono in DBLP (di
6.050 citati col loro id ne mancavano 15). Chi decide sono le regole (``rules``); qui si cercano i
record e si raccolgono tutte le versioni, e ``identity`` scrive l'esito nel catalogo. Nessun LLM.

Le altre versioni di un lavoro le sa DBLP. Di ciò che DBLP non ha, cioè di ogni altro campo, si
guarda l'articolo di cui arXiv dà il DOI, e chi ha lo stesso titolo fra i lavori già nel catalogo e
i preprint già letti: se è lo stesso lavoro lo decide ``versions.same_work``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from typing import Any, Optional, TypeVar

from paperhunter.catalog.store import Catalog
from paperhunter.errors import InfraError
from paperhunter.models import DocId, ReasonCode, ResolutionLevel, ResolutionResult, WorkId
from paperhunter.resolve import identity, rules
from paperhunter.resolve.records import Record, SourceError, identifier, title_form
from paperhunter.resolve.rules import Query, Verdict, Work
from paperhunter.resolve.sources import arxiv, crossref
from paperhunter.resolve.sources.arxiv import Arxiv
from paperhunter.resolve.sources.crossref import Crossref
from paperhunter.resolve.sources.dblp_dump import DblpIndex
from paperhunter.resolve.versions import group, names_of, ordered, same_work
from paperhunter.utils.logging_setup import get_logger

logger = get_logger(__name__)

T = TypeVar("T")

_GIVE_UP = 3  # guasti di fila di una fonte prima di fermare tutto
_CROWD = 50  # lavori con lo stesso titolo («Editorial», «Preface») oltre i quali non dice chi è


class Resolver:
    """Risolutore su un catalogo. Implementa ``ResolverService``."""

    def __init__(self, catalog: Catalog, dblp: DblpIndex, crossref: Crossref, arxiv: Arxiv) -> None:
        self._catalog = catalog
        self._dblp, self._crossref, self._arxiv = dblp, crossref, arxiv
        self._preprints: dict[str, Optional[Record]] = {}  # id arXiv → il suo record, None se manca
        self._articles: dict[str, Optional[Record]] = {}  # lo stesso, per DOI
        self._asked: dict[str, Record] = {}  # quelli di Crossref chiesti a lotti, per DOI
        # I record già letti: titolo → fonte e chiave → record.
        self._titles: defaultdict[str, dict[tuple[str, str], Record]] = defaultdict(dict)
        self._learn(identity.all_versions(catalog))
        self._failures: Counter[str] = Counter()  # fonte → guasti di fila
        self._down: dict[str, SourceError] = {}  # fonte a cui non si chiede più, e perché

    def resolve(
        self,
        *,
        raw: Optional[str] = None,
        title: Optional[str] = None,
        authors: Sequence[str] = (),
        year: Optional[int] = None,
        doi: Optional[str] = None,
        arxiv_id: Optional[str] = None,
    ) -> ResolutionResult:
        """Il lavoro di una voce bibliografica. Se è ESATTO entra nel catalogo."""
        return self.settle(Query(title, tuple(authors), year, doi, arxiv_id, raw))

    def settle(self, query: Query, doc_id: Optional[DocId] = None,
               refs: Iterable[tuple[DocId, str]] = ()) -> ResolutionResult:
        """Risolve e scrive l'esito. Il lavoro è quello di un documento del corpus (``doc_id``) o di
        alcune voci delle bibliografie (``refs``)."""
        # Fuori dalla transazione: può aspettare la rete.
        verdict = self.find(query)
        if verdict.level is ResolutionLevel.ESATTO:
            works = tuple(group(self._complete(verdict.works[0])))
            # Due lavori possono avere in comune un identificatore che una fonte ha sbagliato.
            verdict = replace(verdict, works=works, reason=verdict.reason if len(works) == 1
                              else ReasonCode.AMBIGUOUS)
            self._learn(record for work in works for record in work)
        with self._catalog.transaction():
            if doc_id and self._catalog.work_for_doc(doc_id) is None:
                doc_id = None  # tolto dal corpus nel frattempo
            return identity.write(self._catalog, query, verdict, doc_id, refs)

    def find(self, query: Query) -> Verdict:
        """L'esito, senza scriverlo.

        Un guasto conta solo se cambia qualcosa: chi è ESATTO per una fonte non ha bisogno delle
        altre, ma senza una risposta di tutte nessuno è «non trovato».
        """
        failure: Optional[SourceError] = None
        first: Optional[Verdict] = None
        for step in (self._by_arxiv, self._by_doi, self._by_dblp_title, self._by_known_title,
                     self._by_crossref_title):
            try:
                verdict = step(query)
            except SourceError as exc:
                failure = failure or exc
                continue
            if verdict is None:
                continue
            if verdict.level is ResolutionLevel.ESATTO:
                return self._unless_a_homonym(query, verdict)
            if verdict.reason is ReasonCode.AMBIGUOUS:
                first = verdict
                break  # una fonte che ne conosce uno solo non toglierebbe il dubbio
            first = first or verdict
        if failure is not None:
            return Verdict(failure.reason)
        if query.alone:
            return Verdict(ReasonCode.ALONE)
        return first or Verdict(ReasonCode.MISS if query.title else ReasonCode.MISSING_FIELDS)

    def refresh(self, work_id: WorkId) -> bool:
        """Aggiorna un lavoro ESATTO con ciò che DBLP dice oggi: un preprint può essere uscito in
        una conferenza. False se la versione che si cita non c'è più: resta com'era."""
        stored = identity.versions(self._catalog, work_id)
        today = [self._dblp.get(record.key) if record.source == "dblp" else record
                 for record in stored]
        work, *others = group(self._complete(ordered(
            new or old for new, old in zip(today, stored))))
        if not others and set(work) != set(stored):
            identity.update(self._catalog, work)
        return today[0] is not None

    def prefetch(self, queries: Iterable[Query], arxiv_ids: Iterable[str] = ()) -> set[str]:
        """Chiede a lotti ciò che servirà: uno alla volta un preprint di arXiv costa 3 secondi, un
        DOI di Crossref mezzo. Rende gli id arXiv di quelli che ora si conoscono. Se arXiv smette di
        rispondere, per questo avvio non gli si chiede più nulla: chi ne ha bisogno si riprova al
        prossimo."""
        wanted, dois = set(arxiv_ids), dict[str, None]()
        for query in queries:
            local = self._dblp.by_doi(query.doi or "")
            records = [*self._dblp.by_title(query.title or ""), *local]
            wanted |= {record.arxiv_id for record in records if record.arxiv_id}
            wanted |= {name[6:] for name in [identifier("arxiv", query.arxiv_id)] if name}
            name = identifier("doi", query.doi)
            if name and name.startswith("doi:") and not (local or query.alone):
                dois[name[4:]] = None
        self._ahead(list(dois))
        missing = sorted(wanted - self._preprints.keys())
        for start in range(0, len(missing), arxiv.BATCH):
            batch = missing[start:start + arxiv.BATCH]
            try:
                found = self._ask("arXiv", self._arxiv.by_ids, batch)
            except SourceError as exc:
                logger.warning("arXiv: %s. Preprint chiesti: %d di %d", exc, start, len(missing))
                self._down["arXiv"] = exc
                break
            self._preprints |= {arxiv_id: found.get(arxiv_id) for arxiv_id in batch}
            self._learn(found.values())
            logger.info("arXiv: %d preprint di %d", start + len(batch), len(missing))
        return {arxiv_id for arxiv_id in wanted if self._preprints.get(arxiv_id)}

    def retracted(self, dois: Sequence[str]) -> set[str]:
        """Quali di questi DOI sono di un lavoro ritirato. Se Crossref non risponde non si sa, e lo
        si chiede al prossimo avvio."""
        found: set[str] = set()
        for start in range(0, len(dois), crossref.BATCH):
            try:
                found |= self._ask("Crossref", self._crossref.retracted,
                                   dois[start:start + crossref.BATCH])
            except SourceError as exc:
                logger.warning("Crossref: %s. Non si sa se fra %d lavori ce ne sono di ritirati",
                               exc, len(dois) - start)
                break
        return found

    def _ahead(self, dois: Sequence[str]) -> None:
        """Chiede a Crossref questi DOI, a lotti. Un lotto senza risposta si lascia: i suoi si
        chiederanno uno per volta."""
        for start in range(0, len(dois), crossref.BATCH):
            try:
                self._asked |= self._ask("Crossref", self._crossref.by_dois,
                                         dois[start:start + crossref.BATCH])
            except SourceError as exc:
                logger.info("Crossref, %d DOI insieme: %s", len(dois[start:][:crossref.BATCH]), exc)
        if dois:
            logger.info("Crossref: %d lavori da %d DOI", len(self._asked), len(dois))

    # ------------------------------------------------------------------ #
    # Ricerca
    # ------------------------------------------------------------------ #

    def _by_arxiv(self, query: Query) -> Optional[Verdict]:
        name = identifier("arxiv", query.arxiv_id)
        return self._by_identifier(
            query, rules.BY_ARXIV, self._dblp.by_arxiv(name[6:]),
            lambda: self._preprint(name[6:])) if name else None

    def _by_doi(self, query: Query) -> Optional[Verdict]:
        name = identifier("doi", query.doi)
        if name and name.startswith("arxiv:"):
            return self._by_arxiv(replace(query, arxiv_id=name[6:]))
        return self._by_identifier(
            query, rules.BY_DOI, self._dblp.by_doi(name[4:]),
            lambda: None if query.alone else self._asked.get(name[4:]) or self._ask(
                "Crossref", self._crossref.by_doi, name[4:])) if name else None

    def _unless_a_homonym(self, query: Query, verdict: Verdict) -> Verdict:
        """Lo stesso esito; ma se chi cita ha scritto l'id di un omonimo, cioè gli autori dichiarati
        non sono i suoi e sono quelli di un altro lavoro con quel titolo, è l'altro."""
        [work] = verdict.works
        if rules.wrote(query, work):
            return verdict
        other = self._by_dblp_title(query)
        if (other is None or other.level is not ResolutionLevel.ESATTO
                or set(names_of(work)) & set(names_of(other.works[0]))):
            return verdict
        return other

    def _by_identifier(self, query: Query, rule: str, local: list[Record],
                       remote: Callable[[], Optional[Record]]) -> Optional[Verdict]:
        """Prima coi record di DBLP; la fonte in rete solo se non bastano."""
        verdict = self._judge(query, rule, local)
        if verdict is not None and verdict.level is ResolutionLevel.ESATTO:
            return verdict
        found = remote()
        return self._judge(query, rule, [*local, found]) if found else verdict

    def _judge(self, query: Query, rule: str, records: list[Record]) -> Optional[Verdict]:
        verdicts = [rules.by_identifier(query, rule, work) for work in self._works(records)]
        exact = (v for v in verdicts if v.level is ResolutionLevel.ESATTO)
        return next(exact, verdicts[0] if verdicts else None)

    def _by_dblp_title(self, query: Query) -> Optional[Verdict]:
        found = self._dblp.by_title(query.title or "")
        if len(found) > _CROWD:
            return Verdict(ReasonCode.AMBIGUOUS, rules.BY_TITLE)
        return rules.by_title(query, self._works(found))

    def _by_known_title(self, query: Query) -> Optional[Verdict]:
        """Fra i lavori già riconosciuti: di molte opere, uno di quelli che le citano ha scritto il
        DOI. Vale solo se è lui: di chi non si conosce ancora, qui non si sa niente."""
        known = self._titles.get(title_form(query.title or ""), {}).values()
        verdict = rules.by_title(query, self._works(known))
        return verdict if verdict and verdict.level is ResolutionLevel.ESATTO else None

    def _by_crossref_title(self, query: Query) -> Optional[Verdict]:
        if query.alone or not (query.title and query.authors and query.year):
            return None  # non basterebbe: chiederlo non serve
        found = self._ask("Crossref", self._crossref.by_title, query.title, query.authors[0])
        return rules.by_title(query, self._works(found))

    def _preprint(self, arxiv_id: str) -> Optional[Record]:
        if arxiv_id not in self._preprints:
            found = self._ask("arXiv", self._arxiv.by_ids, [arxiv_id])
            self._preprints[arxiv_id] = found.get(arxiv_id)
            self._learn(found.values())
        return self._preprints[arxiv_id]

    def _article(self, doi: str) -> Optional[Record]:
        """L'articolo uscito di un preprint, dal DOI che ne dà arXiv. Se Crossref non risponde il
        lavoro resta riconosciuto lo stesso, e l'articolo lo ritrova ``refresh``."""
        name = identifier("doi", doi)
        if name is None or name.startswith("arxiv:"):
            return None
        if name not in self._articles:
            try:
                self._articles[name] = self._ask("Crossref", self._crossref.by_doi, name[4:])
            except SourceError as exc:
                logger.debug("Crossref, %s: %s", name, exc)
                return None
        return self._articles[name]

    def _learn(self, records: Iterable[Record]) -> None:
        for record in records:
            if form := title_form(record.title):
                self._titles[form][record.source, record.key] = record

    def _works(self, seeds: Iterable[Record]) -> list[Work]:
        """I lavori dei record dati, ognuno con tutte le sue versioni."""
        return group(self._spread(seeds))

    def _complete(self, work: Work) -> Work:
        """Il lavoro con anche le versioni con cui è già nel catalogo, e quelle a cui portano."""
        while True:
            stored = [record for work_id in identity.known(self._catalog, work)
                      for record in identity.versions(self._catalog, work_id)]
            whole = self._spread([*stored, *work])
            if len(whole) == len(work):
                return ordered(whole)
            work = ordered(whole)

    def _spread(self, seeds: Iterable[Record]) -> list[Record]:
        """I record dati e ogni altra loro versione che si conosce (``_around``).

        Un record senza titolo, autori, anno o un identificatore valido non serve: si scarta.
        """
        def usable(found: Iterable[Record]) -> dict[tuple[str, str], Record]:
            return {(record.source, record.key): record for record in found
                    if record.title and record.authors and record.year and names_of((record,))}

        records = new = usable(seeds)
        while new:
            around = usable(other for record in new.values() for other in self._around(record)
                            if same_work(record, other))
            new = {key: record for key, record in around.items() if key not in records}
            records = records | new
        return list(records.values())

    def _around(self, record: Record) -> Iterable[Record]:
        """I record che possono essere altre versioni di questo."""
        yield from self._dblp.by_title(record.title)
        yield from self._titles.get(title_form(record.title), {}).values()
        if record.doi:
            published = self._dblp.by_doi(record.doi)
            yield from published
            if record.source == "arxiv" and not published and (
                    article := self._article(record.doi)):
                yield article
        if record.arxiv_id:
            yield from self._dblp.by_arxiv(record.arxiv_id)
            if preprint := self._preprints.get(record.arxiv_id):
                yield preprint

    def _ask(self, source: str, question: Callable[..., T], *args: Any) -> T:
        """Una domanda a una fonte in rete; se non risponde più volte di fila ``InfraError``."""
        if source in self._down:
            raise self._down[source]
        try:
            answer = question(*args)
        except SourceError as exc:
            self._failures[source] += 1
            if self._failures[source] >= _GIVE_UP:
                raise InfraError(f"{source} non risponde: {exc}. Ciò che è già risolto resta: si "
                                 "riprende rilanciando il comando") from exc
            raise
        self._failures[source] = 0
        return answer
