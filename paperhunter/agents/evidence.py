"""Da dove Writer e Critic prendono i passaggi, per tutto il comando.

L'indice è uno solo per tutto il comando: aprirlo costa secondi e gigabyte. Chiave BibTeX e
citabilità vengono dal catalogo di adesso; un documento tolto dal corpus dopo l'ultimo
``paperhunter index`` non si usa.
"""

from __future__ import annotations

import shlex
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from typing import Any, Optional

from paperhunter import corpora, runs
from paperhunter.agents import context, survey
from paperhunter.agents.state import (
    SectionDraft,
    SectionOutline,
    SurveyState,
    VerificationDetail,
    get_outline_from_state,
    get_sections_from_state,
)
from paperhunter.catalog import citations, documents
from paperhunter.catalog.release import BIB_NAME
from paperhunter.catalog.store import Catalog
from paperhunter.config import settings
from paperhunter.errors import ConfigError, IndexNotReady, InfraError
from paperhunter.indexing import retrieval_service, vector_index
from paperhunter.models import (
    BibKey,
    ContextRequest,
    EvidenceRef,
    PassagePayloadV4,
    WorkId,
)
from paperhunter.postprocessing.latex_exporter import (
    NOT_IN_DBLP,
    CitationIntegrityError,
    validate_citation_integrity,
)
from paperhunter.structure.methodology import SURVEYS
from paperhunter.utils.logging_setup import get_logger

logger = get_logger(__name__)


@contextmanager
def opened(*, resuming: bool = False) -> Iterator[Evidence]:
    """L'indice e il catalogo della config, per tutto il comando.

    Un ``write`` nuovo vuole un indice che sia quello del catalogo di adesso; una ripresa continua
    con quello con cui è partita, che i checkpoint garantiscono.

    Raises:
        IndexNotReady: l'indice non c'è, non è verificato o è vecchio, o alla bibliografia mancano
            opere che si possono citare; prima di ogni chiamata a pagamento.
    """
    sample = vector_index.read_manifest().sample
    if sample is not None:
        logger.warning(f"L'indice è un campione di {sample} documenti: il survey vedrà solo quelli")
    with Catalog(settings.catalog.path) as catalog:
        if not resuming:
            with documents.exclusive(catalog):  # un ingest a metà cambia passaggi e catalogo
                vector_index.require_current(catalog)
        _require_bibliography(catalog)
        with retrieval_service.opened() as service:
            yield Evidence(service, catalog)


def _require_bibliography(catalog: Catalog) -> None:
    """La bibliografia con cui si chiude il survey ha la voce verificata di ogni opera che si può
    citare: quelle dell'indice, e quelle che i loro passaggi nominano."""
    def keys_of(names: Iterable[WorkId]) -> set[str]:
        return {f"[{work.bibtex_key}]" for name in names
                if (work := catalog.get_work(name)) and work.citable}

    own = keys_of(filter(None, map(catalog.work_for_doc, vector_index.read_manifest().points)))
    keys = sorted(own | keys_of(citations.named_by_many(catalog)))
    if not own:
        raise IndexNotReady("nell'indice non c'è nessuna opera che si possa citare: esegui "
                            f"«{corpora.command('resolve')}» e «{corpora.command('index')}»")
    if lacks := uncovered(keys):
        if NOT_IN_DBLP in lacks:
            raise ConfigError(f"{lacks}. Con quella voce a true si comincia solo se sono in DBLP "
                              "tutte le opere che si possono citare, anche quelle che i paper "
                              "nominano: mettila a false")
        release = f"corpus release --out {shlex.quote(str(settings.output.base_dir))}"
        raise IndexNotReady(
            f"la bibliografia non copre le {len(keys)} opere che si possono citare ({lacks}): "
            f"esegui «{corpora.command(release)}»")


def uncovered(cited: Iterable[str]) -> str:
    """Che cosa manca in bibliografia a queste citazioni («[chiave]») per l'export, vuoto se
    niente."""
    try:
        validate_citation_integrity(" ".join(cited), Path(settings.output.base_dir) / BIB_NAME,
                                    require_dblp=settings.citability.require_dblp)
    except CitationIntegrityError as exc:
        return exc.report["errors"][0][:200]
    return ""


class Evidence:
    """I passaggi per scrivere una sezione e per verificarne le citazioni."""

    def __init__(self, service: retrieval_service.Retrieval, catalog: Catalog) -> None:
        self._service = service
        self._catalog = catalog
        self._papers: dict[WorkId, context.Paper] = {}
        self._contexts: dict[str, context.Context] = {}
        self._reading = Lock()

    def prepare(self, outline: Iterable[SectionOutline], cited: Iterable[BibKey] = ()) -> None:
        """I paper dell'outline, con la loro scheda. ``cited``: le chiavi delle sezioni che non si
        riscrivono più.

        Raises:
            InfraError: un paper non si può mostrare, o una chiave non è più in bibliografia; prima
                di ogni chiamata a pagamento.
        """
        if lacks := uncovered(keys) if (keys := [f"[{key}]" for key in cited]) else "":
            raise InfraError(f"una sezione già verificata cita un'opera che non è più in "
                             f"bibliografia ({lacks}): serve un 'write' nuovo")
        self._papers = context.papers_of(self._catalog, self._service, list(dict.fromkeys(
            name for unit in outline for name in (*unit.papers, *unit.also))))

    def for_unit(self, unit: SectionOutline, body: Sequence[SectionDraft] = (),
                 own: Optional[SectionDraft] = None) -> context.Context:
        """Il materiale di una sezione: i paper che l'outline le dà (prima serve ``prepare``) o, se
        non ne ha, le opere del corpo (``survey.body``) e ciò che si trova cercando, con che cosa ne
        dice il corpo.
        Sempre lo stesso, anche se il Critic la rimanda o se intanto il corpo cambia: ``body`` conta
        solo la prima volta. ``own``: la sua bozza, se c'è già. In una ripresa il corpo può non dire
        più ciò che diceva quando lei si è scritta: le frasi che cita restano citabili."""
        if unit.key not in self._contexts:
            run = runs.current()
            req = ContextRequest(
                run_id=run.run_id if run else "none", unit_id=unit.key,
                section_key=unit.parent_key or unit.key, queries=_questions(unit),
                assigned_primary=unit.papers, assigned_secondary=unit.also,
                token_budget=settings.agents.writer_context_tokens)
            made = context.build_context(
                self._service, self._catalog, self._papers, req, unit.unlike
                ) if unit.papers else context.search_context(
                self._service, self._catalog, req, survey.established(body),
                survey.established([own] if own else []), self._first(unit, body), unit.unlike)
            context.record(made.pack)
            self._contexts[unit.key] = made
        return self._contexts[unit.key]

    def _first(self, unit: SectionOutline, body: Sequence[SectionDraft]) -> list[BibKey]:
        """Le opere del corpo da cui parte chi parla di tutto il survey. Le sfide aperte guardano
        anche quelle diverse dalle altre: è lì che si vede una strada che nessuno ha provato."""
        found = survey.chosen(one for one in body if one.section_key != SURVEYS)
        if unit.section_type == "discussion":
            cited = {key for one in body for key in one.unique_citation_keys()}
            unlike = (self._catalog.get_work(self._catalog.resolve_alias(name) or name)
                      for name in unit.unlike)
            found += sorted({work.bibtex_key for work in unlike if work} & cited - set(found))
        return found

    def passages(self, refs: Sequence[EvidenceRef]) -> dict[EvidenceRef, PassagePayloadV4]:
        """Il passaggio di ogni frase; una che nell'indice non c'è manca. Lo chiedono più sezioni
        insieme: l'indice lo legge una per volta."""
        with self._reading:
            hits = self._service.fetch_passages(sids=refs)
        found = {f"{hit.passage.doc_id}:{sid}": hit.passage
                 for hit in hits for sid in hit.passage.sids}
        return {ref: found[ref] for ref in refs if ref in found}

    def holds(self, judged: Sequence[VerificationDetail]) -> bool:
        """Se questi giudizi valgono ancora: ogni frase su cui poggiano è nell'indice, parola per
        parola, e si può ancora citare per quell'opera (``context.speaks_of``); e almeno una non è
        generica, come la vede chi scrive (``context.said_of``)."""
        found = self.passages([ref for one in judged for ref in one.evidence])

        def good(one: VerificationDetail) -> bool:
            voices = set()
            for ref, quote in zip(one.evidence, one.quotes):
                passage, sid = found.get(ref), ref.rpartition(":")[2]
                if passage is None or context.sentence_of(passage, sid) != quote or (
                        not context.speaks_of(self._catalog, passage, sid, one.citation_key)):
                    return False
                work = self._catalog.get_work(self._catalog.work_for_doc(passage.doc_id) or "")
                voices.add(context.said_of(passage, work.title if work else "")[sid].mark)
            return len(one.evidence) == len(one.quotes) and bool(voices - {"-"})

        return all(map(good, judged))

    def coverage(self, state: SurveyState) -> list[dict[str, Any]]:
        """I paper dell'outline alla fine del comando: mostrati, citati (``context.coverage``)."""
        return context.coverage(self._catalog, get_outline_from_state(state),
                                get_sections_from_state(state))


def _questions(unit: SectionOutline) -> list[str]:
    """Di che cosa parla la sottosezione: lo dice l'outline, non serve chiederlo a un modello."""
    return list(dict.fromkeys(filter(None, (
        " ".join(text.split()) for text in (f"{unit.title}. {unit.description}",
                                            *unit.key_topics)))))
