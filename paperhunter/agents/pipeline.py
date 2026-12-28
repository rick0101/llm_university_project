"""La pipeline di ``write``, un grafo LangGraph::

    write → verify ─┬─ una sezione non va e ha ancora tentativi → write
                    └─ se no → assemble

Il ciclo ha un tetto di giri (``max_round_count``): ogni verify ne conta uno, anche se fallisce. Se
i tentativi finiscono esce una bozza, e ``--resume`` ne dà altrettanti alle sezioni non verificate.

Dopo ogni nodo c'è un checkpoint (``runs.checkpoints``), e uno prima di cominciare: un run nuovo e
una ripresa fanno lo stesso grafo, da un nodo diverso. Un ``PaperHunterError`` ferma il comando, e
write e verify salvano da sé ciò che avevano già finito; un altro errore si registra, e il ciclo va
avanti.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime
from functools import partial
from itertools import chain
from typing import Any, Callable, Optional, cast

from langgraph.graph import END, START, StateGraph

from paperhunter import corpora
from paperhunter.agents.assembler_agent import assemble, unfinished
from paperhunter.agents.critic_agent import verify
from paperhunter.agents.evidence import Evidence
from paperhunter.agents.state import (
    PipelinePhase,
    SectionDraft,
    SectionOutline,
    SurveyState,
    VerificationResult,
    collect_all_citation_keys,
    create_initial_state,
    get_outline_from_state,
    get_sections_from_state,
    get_verifications_from_state,
    state_from_dict,
    updated,
)
from paperhunter.agents.writer_agent import write
from paperhunter.config import settings
from paperhunter.errors import ConfigError, PaperHunterError
from paperhunter.llm.roles import model_for_role
from paperhunter.runs import checkpoints as run_checkpoints
from paperhunter.utils.logging_setup import get_logger, print_error, print_table, print_warning

logger = get_logger(__name__)

# I nodi, e il checkpoint di prima del primo.
NODE_PLAN = "plan"
NODE_WRITE = "write"
NODE_VERIFY = "verify"
NODE_ASSEMBLE = "assemble"

_TOO_MANY = 0.05  # di citazioni sbagliate apposta accettate, o non giudicate da tutti


# ============================================================================
# Il ciclo write ↔ verify
# ============================================================================

def max_round_count() -> int:
    """Quanti giri write↔verify si fanno al più, riprese comprese.

    I tentativi di una sezione non bastano: una correzione che fallisce non ne usa, e senza il tetto
    un ciclo in cui falliscono tutte non finirebbe.
    """
    return 2 * settings.agents.max_writer_iterations + 2


def _after_verify(state: SurveyState) -> str:
    """``write`` finché una sezione non verificata ha ancora tentativi (una mai scritta li conta nei
    giri) e il tetto ai giri non è raggiunto; se no ``assemble``."""
    sections = get_sections_from_state(state)
    missing = sorted(unfinished(get_outline_from_state(state), sections))
    if not missing:
        return NODE_ASSEMBLE
    rounds, most = state["iteration_count"], settings.agents.max_writer_iterations
    left = [key for key in missing
            if (sections[key].attempts_left if key in sections else rounds < most)]
    if not left or rounds >= max_round_count():
        logger.warning(
            "%s (%d/%d), restano da finire %s: ne uscirà una bozza",
            "Tetto ai giri write↔verify raggiunto" if left else "Tentativi finiti, giri",
            rounds, max_round_count(), ", ".join(missing))
        return NODE_ASSEMBLE
    logger.info("Giro %d: %d sezioni da finire, %d con ancora tentativi", rounds + 1, len(missing),
                len(left))
    return NODE_WRITE


def _with_more_attempts(state: SurveyState) -> SurveyState:
    """Lo stato con altre ``max_writer_iterations`` stesure per ogni sezione non verificata."""
    sections = get_sections_from_state(state)
    for key in unfinished(get_outline_from_state(state), sections):
        if key in sections:
            sections[key] = sections[key].model_copy(update={"granted": sections[key].iteration})
    return cast(SurveyState, {**state, "iteration_count": 0,
                              "sections": {key: one.to_dict() for key, one in sections.items()}})


# ============================================================================
# Il grafo
# ============================================================================

def _node(name: str, work: Callable[[SurveyState], dict[str, Any]]
          ) -> Callable[[SurveyState], dict[str, Any]]:
    """Il nodo che fa ``work``, conta il giro e salva il checkpoint."""

    def step(state: SurveyState) -> dict[str, Any]:
        start = time.perf_counter()
        failed = False
        try:
            update = work(state)
        except PaperHunterError:
            raise  # si riprende da un checkpoint di prima
        except Exception as exc:
            failed, said = True, f"Errore nel nodo '{name}': {exc}"
            logger.error(said, exc_info=True)
            print_error(said)
            update = {"errors": [said]}
            if name == NODE_ASSEMBLE:
                update["current_phase"] = PipelinePhase.FAILED.value
        if name == NODE_VERIFY:
            update["iteration_count"] = state["iteration_count"] + 1
        logger.info("Nodo '%s' %s in %.1f s", name, "fallito" if failed else "completato",
                    time.perf_counter() - start)
        if not (failed and name == NODE_WRITE):  # una ripresa lo rifà
            run_checkpoints.save(name, updated(state, update))
        return update

    return step


def build_pipeline(evidence: Evidence, start: str = NODE_WRITE) -> Any:
    """Il grafo compilato, che comincia da ``start``."""
    graph = StateGraph(SurveyState)
    graph.add_node(NODE_WRITE, _node(NODE_WRITE, partial(write, evidence=evidence)))
    graph.add_node(NODE_VERIFY, _node(NODE_VERIFY, partial(verify, evidence=evidence)))
    graph.add_node(NODE_ASSEMBLE, _node(NODE_ASSEMBLE, assemble))
    graph.add_conditional_edges(START, lambda _: start, [NODE_WRITE, NODE_VERIFY, NODE_ASSEMBLE])
    graph.add_edge(NODE_WRITE, NODE_VERIFY)
    graph.add_conditional_edges(NODE_VERIFY, _after_verify, [NODE_WRITE, NODE_ASSEMBLE])
    graph.add_edge(NODE_ASSEMBLE, END)
    return graph.compile()


def _run(state: SurveyState, start: str, evidence: Evidence,
         store: Optional[run_checkpoints.CheckpointStore]) -> SurveyState:
    began = time.perf_counter()
    with run_checkpoints.activated(store):
        # LangGraph ha un limite suo ai passi, 25 in alcune versioni: qui decide il tetto.
        final = build_pipeline(evidence, start).invoke(
            state, {"recursion_limit": 2 * max_round_count() + 5})
    _report(final, time.perf_counter() - began)
    return final


# ============================================================================
# Un run nuovo, e una ripresa
# ============================================================================

def run_pipeline(outline: Sequence[SectionOutline], *, evidence: Evidence,
                 sections: Mapping[str, SectionDraft] = {},
                 results: Mapping[str, VerificationResult] = {},
                 store: Optional[run_checkpoints.CheckpointStore] = None) -> SurveyState:
    """Scrive il survey.

    Args:
        sections: Le sezioni dell'outline già fatte, che nessuno scrive.
        results: I giudizi di quelle che vengono da un altro run (``agents.reuse``).
        store: Dove salvare i checkpoint; senza, nessuno.

    Returns:
        Lo stato finale: ``final_paper``, o in ``metadata["draft"]`` una bozza.
    """
    if not outline:
        raise ConfigError("outline senza sezioni: niente da scrivere")
    state = create_initial_state(outline, sections, {
        # L'harness riconosce da qui i verdetti di uno stesso run.
        "pipeline_start": datetime.now().isoformat(),
        "max_iterations": settings.agents.max_writer_iterations,
        "reused": sorted(results)}, results)
    with run_checkpoints.activated(store):
        run_checkpoints.save(NODE_PLAN, state)
    return _run(state, NODE_WRITE, evidence, store)


def run_pipeline_from_checkpoint(store: run_checkpoints.CheckpointStore,
                                 point: Optional[run_checkpoints.ResumePoint] = None, *,
                                 evidence: Evidence) -> SurveyState:
    """Riprende il run di ``store`` da ``point`` (``run_checkpoints.prepare_resume``).

    Raises:
        ResumeRefused: non ha checkpoint che si possano usare; prima di ogni nodo.
        ConfigError: il checkpoint è senza outline.
    """
    point = point or run_checkpoints.prepare_resume(store)
    node, state = point.checkpoint.unit, state_from_dict(point.checkpoint.data)
    if not state["outline"]:
        raise ConfigError(f"checkpoint senza outline ({point.path}), non si può riprendere: serve "
                          f"un «{corpora.command('write')}» nuovo")
    if node == NODE_ASSEMBLE:
        logger.info("Il run %s era già finito", store.run_id)
        return state
    start = NODE_VERIFY if node == NODE_WRITE else NODE_WRITE
    if node == NODE_VERIFY:
        if not unfinished(get_outline_from_state(state), get_sections_from_state(state)):
            start = NODE_ASSEMBLE
        elif _after_verify(state) == NODE_ASSEMBLE:
            print_warning("I tentativi erano finiti: la ripresa ne dà altri "
                          f"{settings.agents.max_writer_iterations} alle sezioni non verificate.")
            state = _with_more_attempts(state)
    logger.info("Ripresa del run %s dal nodo '%s'", store.run_id, start)
    return _run(state, start, evidence, store)


def _report(state: SurveyState, seconds: float) -> None:
    """Com'è andata: il riassunto, le sezioni una per una, gli errori."""
    sections, checked = get_sections_from_state(state), get_verifications_from_state(state)
    counts = Counter(one.status.value for one in sections.values())
    print_table("Write", {
        "Fase": state["current_phase"],
        "Sezioni": ", ".join(f"{number} {status}" for status, number in sorted(counts.items())),
        "Opere citate": str(len(collect_all_citation_keys(state))),
        "Giri": str(state["iteration_count"]),
        "Tempo": f"{seconds / 60:.1f} min",
    })
    if checked:
        print_table("Citazioni", [{
            "Sezione": key[:30], "Sostenute": f"{one.supported}/{one.total_citations}",
            "Verificata": "sì" if one.passed else "no", "Stesure": str(one.iteration),
        } for key, one in checked.items()])
    silent = [roles for one in checked.values() for roles in one.silent_judges()]
    if len(silent) > sum(one.supported for one in checked.values()) * _TOO_MANY:
        print_warning(f"{len(silent)} citazioni sono accettate senza il giudizio di tutti (perché, "
                      "lo dice il log). Non hanno risposto: " + ", ".join(
                          f"{model_for_role(role)} su {number}"
                          for role, number in Counter(chain.from_iterable(silent)).items()))
    if decoys := sum(one.decoys for one in checked.values()):
        accepted = sum(one.decoys_accepted for one in checked.values())
        said = (f"Prova dei giudici: su {decoys} citazioni sbagliate apposta ne hanno accettate "
                f"{accepted}")
        if accepted > decoys * _TOO_MANY:
            print_warning(f"{said}. Dei loro giudizi c'è da fidarsi poco: conviene rileggere le "
                          "citazioni, o cambiare modello.")
        else:
            logger.info(said)
    for error in state["errors"]:
        logger.warning("%s", error)
