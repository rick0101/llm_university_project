"""
Writer Agent — Scrive le sezioni del survey e corregge le frasi che non vanno.

Chi scrive riceve i paper della sezione (``agents.context``) e risponde in Markdown citando le loro
frasi; la chiave BibTeX la mette il codice (``agents.draft``). Una sezione che ha dei paper da
confrontare si scrive per punti (``agents.points``), o in una richiesta sola se il piano non si può
usare, e poi ha la sua tabella (``agents.table``); le altre in una richiesta sola. Chi scrive sa
anche che cosa dicono le sezioni già scritte (``agents.survey``): prima il corpo, l'introduzione per
ultima. I difetti che si vedono senza un modello, e quelli di chi la rilegge per intero
(``critic_agent.reread``), si correggono subito, in due giri; poi quelli che si vedono solo leggendo
tutto il survey (``critic_agent.between``); quelli delle citazioni quando la sezione torna qui. Una
correzione tocca solo le frasi indicate: le altre restano identiche.

Una risposta che non si può usare lascia la sezione com'era; un LLM giù dopo i tentativi
(``LLMUnavailable``) ferma il comando.

Come nodo LangGraph: ``write``, a cui ``agents.pipeline`` dà i passaggi.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, CancelledError, Future, ThreadPoolExecutor, wait
from datetime import datetime
from typing import Any, NamedTuple, Optional

from paperhunter.agents import critic_agent, draft, points, survey, table
from paperhunter.agents.context import Context
from paperhunter.agents.draft import Defect, Sources
from paperhunter.agents.evidence import Evidence
from paperhunter.agents.state import (
    PipelinePhase,
    SectionDraft,
    SectionOutline,
    SectionStatus,
    SurveyState,
    get_outline_from_state,
    get_sections_from_state,
)
from paperhunter.config import settings
from paperhunter.errors import PaperHunterError
from paperhunter.llm import cost_meter
from paperhunter.llm.roles import model_for_role
from paperhunter.runs import checkpoints as run_checkpoints
from paperhunter.utils import call_log
from paperhunter.utils.llm_factory import get_llm, llm_call_with_retry
from paperhunter.utils.logging_setup import get_logger, print_success, print_warning
from paperhunter.utils.prompt_loader import get_prompt

logger = get_logger(__name__)

_TOGETHER = 4  # prime stesure insieme, ognuna di un capitolo
_CORRECTED = 8  # sezioni insieme in correzione, tabella compresa: dura il doppio di una stesura
_ROUNDS = 2  # riletture di una prima stesura, e poi di tutto il survey, ognuna con le correzioni
_LAST = ("\n\nThis is the last correction: a sentence or a row named here by its number is "
         "thrown away if it still has its problem. If the problem is something that it says, say "
         "only what the sentences that it cites state; in a row, \"–\" takes the place of a cell "
         "that none of them fills. If it is something left out, such as what limits a result, add "
         "it in a few words, or take out that result too.")
_SECTION = re.compile(r"<section>(.*?)(?:</section>|\Z)", re.DOTALL)
_SKIPPED = re.compile(r"<skipped>(.*?)(?:</skipped>|\Z)", re.DOTALL)
_PAPERS = r"P\d+(?:(?:\s*[,;&–-]\s*|\s+)(?:and\s+)?P\d+)*"
# «P2, P3: …», anche più d'uno sulla stessa riga.
_REASON = re.compile(rf"({_PAPERS})\W+(?!P\d+\W*$)(\w.*?)(?=[;.]\s*{_PAPERS}[*_\s]*[:–—-]|$)")


# Che cosa fanno le tre parti che parlano di tutto il survey, per tipo.
_PARTS = {"introduction": "WRITER_INTRODUCTION", "discussion": "WRITER_CHALLENGES",
          "conclusion": "WRITER_CONCLUSION"}


# ============================================================================
# Una sezione
# ============================================================================

class _Begun(NamedTuple):
    """Una sezione a metà: la bozza, e ciò che serve a correggerla. ``flaws``: che cosa non va in
    una sua stesura, date le altre sezioni; None se è tornata indietro, coi suoi difetti: allora ha
    già la tabella."""

    unit: SectionOutline
    head: str
    material: Context
    draft: SectionDraft
    flaws: Optional[Callable[[SectionDraft, survey.Drafts], list[Defect]]]
    start: float


def write_section(unit: SectionOutline, material: Context,
                  before: Optional[SectionDraft] = None, *,
                  outline: Sequence[SectionOutline] = (),
                  sections: Mapping[str, SectionDraft] = {}) -> SectionDraft:
    """La sezione scritta; da ``before``, con le sole frasi dei suoi difetti corrette.
    ``outline`` e ``sections``: il survey, e le sezioni che ha già.

    Raises:
        RuntimeError: il materiale ha meno fonti di quante ne servono, o la risposta del modello
            non si può usare.
    """
    *_, written = _finished(_begun(unit, material, before, outline, sections), outline,
                            lambda: sections)
    return written


def _begun(unit: SectionOutline, material: Context, before: Optional[SectionDraft],
           outline: Sequence[SectionOutline], sections: survey.Drafts) -> _Begun:
    """La prima stesura, o quella che è tornata indietro, da correggere."""
    start = time.perf_counter()
    sources = material.sources
    citable = sum(bool(source.said) for source in sources.values())
    if citable < unit.min_sources:
        raise RuntimeError(f"{citable} opere da citare, ne servono {unit.min_sources}")
    # Uguale in ogni richiesta di questa sezione: il provider non lo fa ripagare per intero. Gli
    # argomenti di una parte che ha il suo blocco servono solo alla ricerca: sono uno per sezione.
    head = get_prompt("WRITER_PROMPT").format(
        title=unit.title, description=unit.description or unit.title,
        key_topics="; ".join(unit.key_topics * (unit.section_type not in _PARTS)) or "as above",
        material=material.text)
    if unit.section_type in _PARTS:
        head += "\n\n" + get_prompt(_PARTS[unit.section_type])
    if before is not None:
        return _Begun(unit, head, material, before, None, start)
    rest, skipped = survey.digest(unit, outline, sections, sources), {}
    at_once = f"{head}\n\n" + get_prompt("WRITER_DRAFT").format(
        survey=rest, closing=f"{get_prompt('WRITER_CLOSING')}\n\n" * _compares(unit),
        target_words=unit.target_length_words, min_sources=unit.min_sources)
    answer = unit.section_type in _PARTS and led(at_once, _SECTION, outline, sections)
    led_by = model_for_role("lead_writer") if answer else ""
    marked = "" if answer else _by_points(
        unit, material, rest, survey.endings(unit, outline, sections), unit.key in [
            one.key for one in outline if one.parent_key == unit.parent_key][-1:])
    if not marked:
        answer = answer or first_draft(at_once, _SECTION, "writer")
        found, skipped = _SECTION.search(answer), _skipped(answer, sources)
        marked = draft.untitled(draft.mark(found[1].strip(), sources)) if found else ""
        if _compares(unit):  # la tabella è una richiesta a parte, anche se l'ha scritta lo stesso
            marked = re.sub(r"(?m)^[ \t]*\|.*\n?", "", marked).strip()
    if not draft.sentences(marked):
        raise RuntimeError("la risposta non ha il testo della sezione")

    def flaws(section: SectionDraft, others: survey.Drafts) -> list[Defect]:
        text = section.marked
        return [
            *draft.defects_of(text, sources), *draft.unsourced_names(text, sources),
            *draft.unlimited(text, sources), *survey.misplaced(unit, text, outline, others),
            *survey.borrowed(text, others, material.text),
            *survey.uncovered(unit, section, sources), *survey.out_of_place(unit, section, sources),
            *survey.repeated(unit, text, sources), *survey.crowded(unit, text),
            *survey.forgotten(unit, section, outline, others, sources),
            *survey.hard_to_read(unit, text, outline, others, sources, material.text),
            *([*critic_agent.short(unit, section, sources), *critic_agent.reread(
                unit, text, survey.met(unit, text, outline, others, sources))]
              if settings.agents.critic_two_pass else ())]

    return _Begun(unit, head, material, SectionDraft(
        section_key=unit.key, title=unit.title, marked=marked, skipped=skipped, led_by=led_by),
        flaws, start)


def _finished(begun: _Begun, outline: Sequence[SectionOutline],
              others: Callable[[], survey.Drafts]) -> Iterator[SectionDraft]:
    """La sezione dopo ogni correzione: vale l'ultima. Una prima stesura si rilegge per intero e si
    corregge due volte: la prima toglie i difetti più grossi, e chi rilegge vede gli altri.
    ``others``: le sezioni che non deve ripetere, come sono adesso."""
    unit, sources, after = begun.unit, begun.material.sources, begun.draft
    if begun.flaws and _compares(unit) and (closing := table.rows(
            unit, begun.material, first_draft, after.skipped, after.marked)):
        after = after.model_copy(update={"marked": f"{after.marked}\n\n{closing}"})
    for _ in range(_ROUNDS if begun.flaws and settings.agents.critic_two_pass else 1):
        defects = begun.flaws(after, others()) if begun.flaws else after.defects
        before = after
        after = corrected(begun.head, before, defects, sources,
                          last=not begun.flaws and before.attempts_left == 1) if defects else before
        written = after.rewritten(
            survey.said_once(survey.linked(unit, after.marked, outline)),
            status=SectionStatus.DRAFTED, iteration=after.iteration + 1, defects=[],
            drafted_at=datetime.now())
        logger.info("Sezione '%s', stesura %d: %d parole, %d fonti, %.0f s", unit.key,
                    written.iteration, written.word_count, len(written.unique_citation_keys()),
                    time.perf_counter() - begun.start)
        yield written
        if after == before:
            return  # chi rilegge ritroverebbe lo stesso testo


def _by_points(unit: SectionOutline, material: Context, rest: str, endings: Sequence[str],
               last: bool) -> str:
    """La prosa scritta per punti, se la sezione ha abbastanza paper suoi da confrontare o parla di
    tutto il survey (``points.for_whole``); vuota se il piano non si può usare. ``endings``: come
    cominciano le altre chiusure; ``last``: se è l'ultima sezione del suo capitolo."""
    if not (_compares(unit) or points.for_whole(unit)):
        return ""
    try:
        return draft.mark(survey.spelled_once(
            points.prose(unit, material, rest, first_draft, endings, last)), material.sources)
    except RuntimeError as exc:
        logger.warning("Sezione '%s' non scritta per punti (%s): in una richiesta sola", unit.key,
                       exc)
        return ""


def _compares(unit: SectionOutline) -> bool:
    """Se la sezione ha abbastanza paper suoi per una tabella. Chi parla di tutto il survey non ne
    ha, e rifarebbe quelle del corpo."""
    return len(unit.papers) >= survey.COMPARED


def corrected(head: str, before: SectionDraft, defects: Sequence[Defect], sources: Sources,
              last: bool = False) -> SectionDraft:
    """La sezione con le frasi difettose rifatte dal modello, o com'era se la risposta non serve.
    ``last``: la frase che ha ancora un difetto dopo questa si toglie, e una riga di tabella con
    tutto il suo paper."""
    prompt = f"{head}\n\n" + get_prompt("WRITER_REVISION").format(
        draft=draft.unmark(draft.numbered(before.marked), sources),
        defects="\n".join(
            f"- {f'w{defect.sentence}' if defect.sentence else 'the whole section'}: "
            f"{draft.unkeyed(defect.said, sources)}"
            for defect in sorted(defects, key=lambda one: one.sentence or 0)
        ) + _LAST * (last and any(defect.sentence for defect in defects)))
    try:
        answer = llm_call_with_retry(get_llm("reviser"), prompt, base_delay=15.0)
    except RuntimeError as exc:
        logger.warning("Correzione non riuscita, il testo resta com'era: %s", exc)
        return before
    return before.model_copy(update={
        "marked": draft.corrected(before.marked, answer, sources, defects),
        "skipped": before.skipped | _skipped(answer, sources)})


def _skipped(answer: str, sources: Sources) -> dict[str, str]:
    """I paper che il Writer dice di aver lasciato fuori, e perché."""
    return {sources[number].key: draft.keyed(why.strip(), sources)
            for said in _SKIPPED.finditer(answer) for line in said[1].splitlines()
            for papers, why in _REASON.findall(line) for number in _each(papers)
            if number in sources}


def _each(papers: str) -> set[int]:
    """I numeri di «P2, P4–P6»."""
    found = {int(number) for number in re.findall(r"\d+", papers)}
    for first, last in re.findall(r"P(\d+)\s*[–-]\s*P(\d+)", papers):
        found.update(range(int(first), int(last)))
    return found


def led(prompt: str, wanted: re.Pattern[str], outline: Sequence[SectionOutline],
        sections: survey.Drafts) -> str:
    """La risposta di ``lead_writer``, il modello più capace, a cui si chiedono solo le parti che
    parlano di tutto il survey, ognuna in una volta. Vuota se la config non ne ha uno, se rifiuta o
    se risponde altro: allora le scrivono gli altri, come il resto. Dopo un rifiuto, o se una di
    quelle già scritte non è sua, non gli si chiede più niente: il materiale è lo stesso, e un
    rifiuto costa quanto una risposta."""
    if "lead_writer" not in settings.openrouter.role_models or call_log.refused(
            "lead_writer") or any(
            not sections[one.key].led_by for one in outline
            if one.section_type in _PARTS and one.key in sections):
        return ""
    try:
        answer = llm_call_with_retry(get_llm("lead_writer"), prompt, base_delay=15.0)
        if wanted.search(answer):
            return answer
        why = "risponde altro"
    except RuntimeError as exc:
        why = str(exc)
    logger.warning("%s non ha scritto una parte che parla di tutto il survey (%s): la scrivono gli "
                   "altri, e anche le prossime. Se il tema lo fa rifiutare, per il prossimo survey "
                   "togliere o cambiare openrouter.role_models.lead_writer: ogni rifiuto si paga. "
                   "Non prima che questo sia finito, o non si potrebbe riprendere",
                   model_for_role("lead_writer"), why)
    return ""


def first_draft(prompt: str, wanted: re.Pattern[str], role: str) -> str:
    """La risposta di chi scrive (``role``). Un modello moderato può non voler scrivere di attacchi:
    se rifiuta, non finisce o risponde altro che ``wanted``, scrive chi corregge, se è un altro.

    Raises:
        RuntimeError: nemmeno l'ultimo l'ha data.
    """
    writer, reviser = model_for_role(role), model_for_role("reviser")
    try:
        answer = llm_call_with_retry(get_llm(role), prompt, base_delay=15.0)
        if wanted.search(answer) or writer == reviser:
            return answer
        why = "risponde altro"
    except RuntimeError as exc:
        if writer == reviser:
            raise
        why = str(exc)
    logger.warning("%s non ha scritto la prima stesura (%s): la scrive %s", writer, why, reviser)
    return llm_call_with_retry(get_llm("reviser"), prompt, base_delay=15.0)


# ============================================================================
# Il nodo
# ============================================================================

def write(state: SurveyState, *, evidence: Evidence) -> dict[str, Any]:
    """Nodo LangGraph: scrive le sezioni che mancano e corregge quelle che il Critic ha rimandato.

    Le prime stesure di un capitolo una dopo l'altra, perché ognuna sa delle precedenti; quelle di
    capitoli diversi insieme (``_TOGETHER``), e intanto le sezioni già scritte si rileggono e si
    correggono. Chi parla di tutto il survey aspetta che il corpo sia finito, e la prima stesura di
    chi ne parla prima di lui. Una sezione si confronta con quelle la cui stesura è arrivata prima
    della sua: di due scritte insieme, una sola toglie ciò che dicono tutte e due. Una sezione
    corretta si salva subito: in ripresa vale quella, se è più avanti dello stato. Le prime stesure
    che un arresto lascia prima della correzione si riscrivono. Quando ci sono tutte, e prima di
    ogni giudizio, si legge il survey intero e si ritocca ciò che fra una sezione e l'altra non
    torna; se qualcosa cambia, un'altra volta.

    Returns:
        Dict parziale con ``sections``, ``current_phase``, ``errors``, ``metadata``.
    """
    outline = get_outline_from_state(state)
    existing = get_sections_from_state(state)
    store = run_checkpoints.active()
    saved = store.load_sections(state.get("outline")) if store and store.resuming else {}
    # Tutte prima del ciclo: chi si riscrive deve sapere anche di quelle che vengono dopo.
    sections = {
        unit.key: kept for unit in outline if unit.key in saved
        and (kept := SectionDraft.from_dict(saved[unit.key])).iteration > (
            existing[unit.key].iteration if unit.key in existing else -1)}
    errors: list[str] = []
    resumed = len(sections)
    start = time.perf_counter()
    drafting: dict[Future[_Begun], SectionOutline] = {}
    finishing: dict[Future[SectionDraft], SectionOutline] = {}
    whole: dict[str, SectionDraft] = {}  # il survey, prima di ritoccare ciò che in lui non torna

    def failed(what: str, exc: BaseException) -> None:
        """Si va avanti: le sezioni che ci sono sono già pagate."""
        err = f"{what}: {exc}"
        logger.error(err, exc_info=exc if not isinstance(exc, RuntimeError) else None)
        errors.append(err)

    def lost(unit: SectionOutline, exc: BaseException) -> None:
        """Una sezione che non si è riusciti a scrivere, o a ritoccare: allora resta com'era."""
        sections.pop(unit.key, None)
        if unit.key in whole:
            sections[unit.key] = whole[unit.key]
        failed(f"Sezione '{unit.key}' non {'ritoccata' if whole else 'scritta'}", exc)

    def begin(unit: SectionOutline, before: Optional[SectionDraft]) -> None:
        """Il materiale si legge qui, perché viene dal catalogo; il resto lo fanno altri thread."""
        logger.info("%s la sezione '%s': %s", "Corregge" if before else "Scrive", unit.key,
                    unit.title)
        there = whole or existing | sections
        try:
            material = evidence.for_unit(unit, survey.body(unit, outline, there), before)
        except (PaperHunterError, CancelledError):
            raise
        except Exception as exc:
            lost(unit, exc)
            return
        drafting[writers.submit(_begun, unit, material, before, outline, there)] = unit

    def finish(begun: _Begun, before_it: Collection[str]) -> SectionDraft:
        """Si salva da qui, dopo ogni correzione: un arresto non butta quella già corretta."""
        for written in _finished(begun, outline, lambda: {
                key: one for key, one in (existing | sections).items() if key in before_it}):
            if store is not None and store.saving:
                try:
                    store.save_section(begun.unit.key, written.to_dict(), state.get("outline"))
                except (OSError, TypeError, ValueError) as exc:  # ciò che è pagato non si butta
                    logger.warning("Sezione '%s' non salvata: %s", begun.unit.key, exc)
        return written

    def keep(done: Future) -> None:
        """Una stesura che non si aspetta più; un guasto che ferma il comando si rilancia."""
        first = done in drafting
        unit, exc = (drafting if first else finishing).pop(done), done.exception()
        if isinstance(exc, (PaperHunterError, KeyboardInterrupt)):
            raise exc
        if isinstance(exc, CancelledError):
            return  # l'ha fermata il guasto di un'altra, che arriva
        if exc:
            lost(unit, exc)
        elif first:
            finishing[pool.submit(finish, done.result(), {*existing, *sections})] = unit
            sections[unit.key] = done.result().draft  # per le prossime; finita, la sostituisce
        else:
            sections[unit.key] = written = done.result()
            print_success(f"Sezione '{unit.key}': {written.word_count} parole, "
                          f"{len(written.unique_citation_keys())} fonti")

    def go(queue: list[SectionOutline], before: Mapping[str, SectionDraft]) -> None:
        """Scrive o corregge queste sezioni, in quest'ordine, e le aspetta."""
        while queue or drafting or finishing:
            chapters = {unit.parent_key for unit in drafting.values()}
            for unit in list(queue):
                # Chi parla di tutto: prima il corpo, corretto, e poi una prima stesura per volta.
                everything = not (unit.papers or whole)
                if len(drafting) == _TOGETHER or everything and (
                        drafting or any(one.papers for one in finishing.values())
                        or unit is not queue[0]):
                    break
                if unit.parent_key in chapters:
                    continue
                queue.remove(unit)
                chapters.add(unit.parent_key)
                try:
                    begin(unit, before.get(unit.key))
                except CancelledError:
                    queue.clear()  # l'ha fermata il guasto di un'altra, che arriva
                    break
            for done in wait([*drafting, *finishing], return_when=FIRST_COMPLETED).done:
                keep(done)

    with (ThreadPoolExecutor(_TOGETHER, thread_name_prefix="draft") as writers,
          ThreadPoolExecutor(_CORRECTED, thread_name_prefix="writer") as pool):
        try:
            go([unit for unit in survey.writing_order(outline) if unit.key not in sections and (
                unit.key not in existing or existing[unit.key].attempts_left
                and existing[unit.key].status == SectionStatus.NEEDS_REVISION)], existing)
            # Quelle di un altro run sono già giudicate: non contano, e non si ritoccano.
            kept = set(state.get("metadata", {}).get("reused", ()))
            judged = bool((state.get("verification_results") or {}).keys() - kept)
            for _ in range(_ROUNDS if settings.agents.critic_two_pass and not judged else 0):
                whole = existing | sections
                # Dura un quarto d'ora: in un altro thread, perché un Ctrl-C si senta subito.
                reading = pool.submit(critic_agent.between, outline, whole, kept)
                if isinstance(exc := reading.exception(), PaperHunterError):
                    raise exc
                if exc:
                    failed("Il survey intero non è stato riletto", exc)
                    break
                found = reading.result()
                for unit in outline:
                    for one in found.pop(unit.key, []) if unit.key in kept else ():
                        logger.warning("«%s» è di un altro run e non si ritocca, ma la sua frase "
                                       "%d non torna col resto: %s", unit.title, one.sentence,
                                       one.said)
                # Non è un altro tentativo: il numero della stesura resta quello.
                go([unit for unit in outline if unit.key in found], {
                    key: whole[key].model_copy(update={
                        "defects": defects, "iteration": whole[key].iteration - 1})
                    for key, defects in found.items()})
                if all(one.marked == whole[key].marked for key, one in sections.items()):
                    break
        except (PaperHunterError, KeyboardInterrupt):
            cost_meter.stop()
            for threads in (writers, pool):
                threads.shutdown(wait=False, cancel_futures=True)
            print_warning("Il comando si ferma appena rispondono le richieste già partite.")
            raise
    if resumed:
        print_success(f"Ripristinate {resumed} sezioni da checkpoint precedente")

    logger.info("Writer: %d sezioni scritte o corrette, %d riprese, %d fallite, %.0f s",
                len(sections) - resumed, resumed, len(errors), time.perf_counter() - start)
    return {
        "sections": {unit.key: sections[unit.key].to_dict() for unit in outline
                     if unit.key in sections},
        "current_phase": PipelinePhase.WRITING.value,
        "errors": errors,
        "metadata": {**state.get("metadata", {}), "writer_model": model_for_role("writer")},
    }
