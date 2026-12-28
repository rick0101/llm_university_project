"""Il grafo di ``write``: chi gira dopo chi, che cosa si salva, da dove si riprende; e il tetto ai
giri write↔verify: un ciclo che non progredisce finisce, anche in ripresa.

Il tetto è ``2 × max_writer_iterations + 2`` giri (``pipeline.max_round_count``); un giro è un
verify, anche se fallisce con un errore non tipizzato (e si salva nel checkpoint, così conta
anche dopo un ``--resume``). Il tetto conta i giri in tutto: con riscritture che a volte
falliscono può scattare prima che ogni sezione abbia usato i suoi tentativi. Gli stub dei nodi
hanno un tetto di
chiamate che solleva una ``BaseException`` (attraversa ogni ``except Exception`` e LangGraph):
senza il tetto ai giri il test fallisce subito invece di girare a vuoto.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from paperhunter.agents import pipeline
from paperhunter.agents.state import (
    PipelinePhase,
    SectionDraft,
    SectionOutline,
    SectionStatus,
    VerificationDetail,
    VerificationResult,
    create_initial_state,
    get_sections_from_state,
)
from paperhunter.config import settings
from paperhunter.errors import ConfigError
from paperhunter.runs import checkpoints as run_checkpoints
from paperhunter.runs.checkpoints import CheckpointStore, ResumeRefused

CAP_MESSAGE = "Tetto ai giri write↔verify raggiunto"


class _Runaway(BaseException):
    """Troppe chiamate ai nodi: il ciclo write↔verify non si ferma."""


def _outline() -> list[SectionOutline]:
    return [
        SectionOutline(key="intro", title="Intro", order=0, section_type="introduction",
                       description="d", target_length_words=100),
        SectionOutline(key="body", title="Body", order=1, section_type="body",
                       description="d", target_length_words=100),
    ]


def _section(key: str, status: SectionStatus, iteration: int) -> dict:
    return SectionDraft(section_key=key, title=key, status=status, iteration=iteration).rewritten(
        "testo " * 50).to_dict()


class _Nodes:
    """Nodi finti con un tetto complessivo di chiamate (``limit``)."""

    def __init__(self, monkeypatch, *, write, verify, limit: int = 60) -> None:
        self.calls = {"write": 0, "verify": 0, "assemble": 0}
        self.order: list[str] = []
        self.limit = limit
        self._write = write
        self._verify = verify
        for name in self.calls:
            monkeypatch.setattr(pipeline, name, getattr(self, name))

    def _count(self, name: str) -> int:
        self.calls[name] += 1
        self.order.append(name)
        if sum(self.calls.values()) > self.limit:
            raise _Runaway(f"più di {self.limit} chiamate ai nodi: {self.calls}")
        return self.calls[name]

    def write(self, state, *, evidence):
        return self._write(self._count("write"), state)

    def verify(self, state, *, evidence):
        return self._verify(self._count("verify"), state)

    def assemble(self, state):
        self._count("assemble")
        return {"final_paper": "# Paper", "current_phase": PipelinePhase.COMPLETED.value}


def _write_once_then_fail(call: int, state) -> dict:
    """Prima stesura riuscita; ogni riscrittura fallisce (errore non tipizzato)."""
    if call > 1:
        raise RuntimeError("riscrittura fallita")
    return {"sections": {"intro": _section("intro", SectionStatus.DRAFTED, 1),
                         "body": _section("body", SectionStatus.DRAFTED, 1)}}


def _verify_rejects_body(call: int, state) -> dict:
    sections = get_sections_from_state(state)
    return {"sections": {
        "intro": _section("intro", SectionStatus.VERIFIED, sections["intro"].iteration),
        "body": _section("body", SectionStatus.NEEDS_REVISION, sections["body"].iteration),
    }}


def _verify_always_raises(call: int, state) -> dict:
    raise RuntimeError("critic rotto")


@pytest.fixture
def max_iterations(monkeypatch):
    value = 2
    monkeypatch.setattr(settings.agents, "max_writer_iterations", value)
    return value


@pytest.mark.parametrize("fault", [OSError, ValueError, TypeError])
def test_what_is_paid_goes_on_without_its_checkpoint(monkeypatch, caplog, fault):
    def full(node, state):
        raise fault("non si salva")

    with run_checkpoints.activated(SimpleNamespace(saving=True, save_pipeline=full)):
        run_checkpoints.save("write", {})
    assert "Checkpoint dopo 'write' non salvato: non si salva" in caplog.text


def _run_store(tmp_path, *, resuming: bool = False):
    run_dir = tmp_path / "r1"
    run_dir.mkdir(parents=True, exist_ok=True)
    return CheckpointStore(run_dir, "r1", index_sha256=None, models={"provider": "fake"},
                           resuming=resuming)


def _resumed_state(iteration_count: int):
    state = create_initial_state(outline=_outline())
    state["sections"] = {"intro": _section("intro", SectionStatus.VERIFIED, 1),
                         "body": _section("body", SectionStatus.NEEDS_REVISION, 1)}
    state["iteration_count"] = iteration_count
    return state


def _write_all(call: int, state) -> dict:
    return {"sections": {key: _section(key, SectionStatus.DRAFTED, call)
                         for key in ("intro", "body")}}


def _verify_all(call: int, state) -> dict:
    return {"sections": {key: _section(key, SectionStatus.VERIFIED, one.iteration)
                         for key, one in get_sections_from_state(state).items()}}


def _saved(store) -> list[tuple[str, str]]:
    return [(one.checkpoint.unit, one.checkpoint.phase) for one in store.entries()]


def test_every_node_leaves_the_state_as_it_is_after_it(monkeypatch, tmp_path):
    """Un nodo dà solo ciò che ha fatto; il checkpoint ha tutto, come lo stato di LangGraph."""
    def write(call, state):
        found = _write_all(call, state)["sections"]
        return {"sections": found if call == 1 else {"body": found["body"]}, "errors": ["x", "y"]}

    nodes = _Nodes(monkeypatch, write=write, verify=lambda call, state: (
        _verify_rejects_body if call == 1 else _verify_all)(call, state) | {"errors": ["x"]})
    store = _run_store(tmp_path)
    final = pipeline.run_pipeline(_outline(), evidence=None, store=store)
    assert nodes.order == ["write", "verify", "write", "verify", "assemble"]
    assert [unit for unit, _ in _saved(store)] == ["plan", *nodes.order]
    plan, *rounds, last = [one.checkpoint.data for one in store.entries()]
    assert (plan["sections"], plan["outline"]) == ({}, [one.to_dict() for one in _outline()])
    assert all(set(one["sections"]) == {"intro", "body"} for one in rounds)
    assert [one["iteration_count"] for one in rounds] == [0, 1, 1, 2]
    assert last == final and final["errors"] == ["x", "y"] and final["iteration_count"] == 2
    assert {key: one.iteration for key, one in get_sections_from_state(final).items()} == {
        "intro": 1, "body": 2}


@pytest.mark.parametrize("unit, verified, then", [
    ("plan", False, ["write", "verify", "assemble"]),
    ("write", False, ["verify", "assemble"]),
    ("verify", False, ["write", "verify", "assemble"]),
    ("verify", True, ["assemble"]),
    ("assemble", True, []),
])
def test_a_resume_starts_after_the_last_node(monkeypatch, tmp_path, unit, verified, then):
    state = _resumed_state(1) if unit != "plan" else create_initial_state(_outline())
    if verified:
        state["sections"]["body"] = _section("body", SectionStatus.VERIFIED, 1)
    _run_store(tmp_path).save_pipeline(unit, state | {"final_paper": "# Before"})
    nodes = _Nodes(monkeypatch, write=_write_all, verify=_verify_all)
    store = _run_store(tmp_path, resuming=True)
    final = pipeline.run_pipeline_from_checkpoint(store, evidence=None)
    assert nodes.order == then and [one for one, _ in _saved(store)] == [unit, *then]
    assert final["final_paper"] == ("# Paper" if then else "# Before")


@pytest.mark.parametrize("node", ["write", "assemble"])
def test_an_unexpected_error_is_said_and_can_be_resumed(monkeypatch, tmp_path, node):
    """Un write fallito non si salva; un assemble fallito sì, e la ripresa rifà solo lui."""
    def broken(*_, **__):
        raise RuntimeError("guasto finto")

    nodes = _Nodes(monkeypatch, write=_write_all, verify=_verify_all)
    store = _run_store(tmp_path)
    with monkeypatch.context() as patched:
        patched.setattr(pipeline, node, broken)
        patched.setattr(settings.agents, "max_writer_iterations", 1)
        final = pipeline.run_pipeline(_outline(), evidence=None, store=store)
    assert [error for error in final["errors"] if "guasto finto" in error] == [
        f"Errore nel nodo '{node}': guasto finto"]
    if node == "write":  # niente da verificare, giro dopo giro: finisce in una bozza
        assert [unit for unit, _ in _saved(store)] == ["plan", "verify", "assemble"]
        return
    assert final["current_phase"] == "failed" and _saved(store)[-1] == ("assemble", "failed")
    nodes.order.clear()
    store = _run_store(tmp_path, resuming=True)
    assert pipeline.run_pipeline_from_checkpoint(store, evidence=None)["final_paper"] == "# Paper"
    assert nodes.order == ["assemble"]


def test_nothing_to_start_from_is_refused(monkeypatch, tmp_path):
    nodes = _Nodes(monkeypatch, write=_write_all, verify=_verify_all)
    with pytest.raises(ConfigError, match="outline"):
        pipeline.run_pipeline([], evidence=None)
    with pytest.raises(ResumeRefused, match="non ha checkpoint"):
        pipeline.run_pipeline_from_checkpoint(_run_store(tmp_path, resuming=True), evidence=None)
    _run_store(tmp_path).save_pipeline("write", create_initial_state())
    with pytest.raises(ConfigError, match="paperhunter write"):
        pipeline.run_pipeline_from_checkpoint(_run_store(tmp_path, resuming=True), evidence=None)
    assert nodes.order == []


def test_a_checkpoint_that_cannot_be_written_does_not_stop_the_work(monkeypatch, tmp_path, caplog):
    _Nodes(monkeypatch, write=_write_all, verify=_verify_all)
    store = _run_store(tmp_path)
    store.directory.write_text("un file al posto della cartella")
    final = pipeline.run_pipeline(_outline(), evidence=None, store=store)
    assert final["final_paper"] == "# Paper" and caplog.text.count("non salvato") == 4


def test_round_cap_formula(monkeypatch):
    for most, cap in ((1, 4), (2, 6), (3, 8)):
        monkeypatch.setattr(settings.agents, "max_writer_iterations", most)
        assert pipeline.max_round_count() == cap


@pytest.mark.parametrize("most", [2, 20])  # con 20, più passi di quanti ne dà LangGraph
def test_new_write_whose_rewrites_always_fail_stops_at_the_cap(monkeypatch, caplog, most):
    monkeypatch.setattr(settings.agents, "max_writer_iterations", most)
    cap = pipeline.max_round_count()
    nodes = _Nodes(monkeypatch, write=_write_once_then_fail, verify=_verify_rejects_body,
                   limit=100)
    with caplog.at_level(logging.WARNING):
        final = pipeline.run_pipeline(_outline(), evidence=None)
    assert nodes.calls == {"write": cap, "verify": cap, "assemble": 1}
    assert final["iteration_count"] == cap
    assert f"{CAP_MESSAGE} ({cap}/{cap})" in caplog.text


def test_verify_that_always_raises_counts_its_rounds_and_stops(monkeypatch, max_iterations,
                                                               caplog):
    cap = pipeline.max_round_count()
    nodes = _Nodes(monkeypatch, write=_write_once_then_fail, verify=_verify_always_raises)
    with caplog.at_level(logging.WARNING):
        final = pipeline.run_pipeline(_outline(), evidence=None)
    assert nodes.calls == {"write": cap, "verify": cap, "assemble": 1}
    assert final["iteration_count"] == cap
    assert any("critic rotto" in error for error in final["errors"])
    assert CAP_MESSAGE in caplog.text


@pytest.mark.parametrize("verify", [_verify_rejects_body, _verify_always_raises],
                         ids=["critic-boccia", "critic-solleva"])
def test_resume_loop_uses_the_same_cap(monkeypatch, max_iterations, caplog, verify):
    cap = pipeline.max_round_count()

    def write_always_fails(call, state):
        raise RuntimeError("riscrittura fallita")

    nodes = _Nodes(monkeypatch, write=write_always_fails, verify=verify)
    with caplog.at_level(logging.WARNING):
        final = pipeline._run(_resumed_state(0), "write", None, None)
    assert nodes.calls == {"write": cap, "verify": cap, "assemble": 1}
    assert final["iteration_count"] == cap
    assert CAP_MESSAGE in caplog.text


def test_resume_keeps_counting_from_the_checkpoint(monkeypatch, max_iterations):
    """Il conteggio dei giri riparte da quello salvato: la ripresa non riapre il ciclo."""
    cap = pipeline.max_round_count()
    assert pipeline._after_verify(_resumed_state(cap - 1)) == "write"
    assert pipeline._after_verify(_resumed_state(cap)) == "assemble"

    def write_always_fails(call, state):
        raise RuntimeError("riscrittura fallita")

    nodes = _Nodes(monkeypatch, write=write_always_fails, verify=_verify_rejects_body)
    pipeline._run(_resumed_state(cap - 1), "write", None, None)
    assert nodes.calls == {"write": 1, "verify": 1, "assemble": 1}


@pytest.mark.parametrize("max_iter", [1, 2, 3, 5])
def test_a_run_whose_rewrites_all_succeed_ends_by_budget_before_the_cap(monkeypatch, caplog,
                                                                        max_iter):
    """Caso peggiore con ogni riscrittura riuscita: una sezione scritta solo al giro ``max`` e
    poi bocciata finché ha tentativi. Finisce al giro ``2 × max - 1``, prima del tetto."""
    monkeypatch.setattr(settings.agents, "max_writer_iterations", max_iter)

    def write(call, state):
        sections = get_sections_from_state(state)
        update = {}
        if call == 1:
            update["intro"] = _section("intro", SectionStatus.DRAFTED, 1)
        if call >= max_iter:  # la sezione mancante arriva all'ultimo giro ammesso
            previous = sections["body"].iteration if "body" in sections else 0
            update["body"] = _section("body", SectionStatus.DRAFTED, previous + 1)
        return {"sections": update}

    def verify(call, state):
        sections = get_sections_from_state(state)
        update = {"intro": _section("intro", SectionStatus.VERIFIED, 1)}
        if "body" in sections:
            update["body"] = _section("body", SectionStatus.NEEDS_REVISION,
                                      sections["body"].iteration)
        return {"sections": update}

    nodes = _Nodes(monkeypatch, write=write, verify=verify)
    with caplog.at_level(logging.WARNING):
        final = pipeline.run_pipeline(_outline(), evidence=None)
    rounds = 2 * max_iter - 1
    assert nodes.calls == {"write": rounds, "verify": rounds, "assemble": 1}
    assert final["iteration_count"] == rounds < pipeline.max_round_count()
    assert get_sections_from_state(final)["body"].iteration == max_iter
    assert "Tentativi finiti" in caplog.text and CAP_MESSAGE not in caplog.text


@pytest.mark.parametrize("max_iter", [3, 4])
def test_rewrites_that_mostly_fail_hit_the_cap_before_the_budget(monkeypatch, caplog, max_iter):
    """Riesce una riscrittura su quattro: ogni stesura costa quattro giri, e il tetto scatta prima
    che ``body`` abbia usato i suoi tentativi."""
    monkeypatch.setattr(settings.agents, "max_writer_iterations", max_iter)
    cap = pipeline.max_round_count()

    def write(call, state):
        if call == 1:
            return _write_once_then_fail(call, state)
        if call % 4 != 1:
            raise RuntimeError("riscrittura fallita")
        body = get_sections_from_state(state)["body"]
        return {"sections": {"body": _section("body", SectionStatus.DRAFTED, body.iteration + 1)}}

    nodes = _Nodes(monkeypatch, write=write, verify=_verify_rejects_body)
    with caplog.at_level(logging.WARNING):
        final = pipeline.run_pipeline(_outline(), evidence=None)
    assert nodes.calls == {"write": cap, "verify": cap, "assemble": 1}
    assert final["iteration_count"] == cap
    body = get_sections_from_state(final)["body"]
    assert body.iteration < max_iter  # tentativi della sezione non ancora esauriti
    assert CAP_MESSAGE in caplog.text and "Tentativi finiti" not in caplog.text


@pytest.mark.parametrize("stop_at", [2, 3, 4])
def test_failed_verify_is_saved_and_still_counts_after_resume(monkeypatch, max_iterations,
                                                              tmp_path, stop_at):
    """Il verify che fallisce si salva con il suo giro e l'errore. Se poi il comando si ferma
    (LLM giù alla stesura ``stop_at``), ``--resume`` riparte da quel giro: i verify prima e dopo
    la ripresa sono in tutto esattamente il tetto."""
    from paperhunter.errors import LLMUnavailable

    cap = pipeline.max_round_count()

    def write_then_down(call, state):
        if call == stop_at:
            raise LLMUnavailable("OpenRouter giù (finto)")
        return _write_once_then_fail(call, state)

    first = _Nodes(monkeypatch, write=write_then_down, verify=_verify_always_raises)
    with pytest.raises(LLMUnavailable):
        pipeline.run_pipeline(_outline(), evidence=None, store=_run_store(tmp_path))
    assert first.calls["verify"] == stop_at - 1
    store = _run_store(tmp_path, resuming=True)
    last = store.entries()[-1].checkpoint
    assert (last.kind, last.unit) == ("pipeline", "verify")
    assert last.data["iteration_count"] == stop_at - 1
    assert any("critic rotto" in error for error in last.data["errors"])

    def write_always_fails(call, state):
        raise RuntimeError("riscrittura fallita")

    second = _Nodes(monkeypatch, write=write_always_fails, verify=_verify_always_raises)
    final = pipeline.run_pipeline_from_checkpoint(store, evidence=None)
    assert first.calls["verify"] + second.calls["verify"] == cap
    assert final["iteration_count"] == cap and second.calls["assemble"] == 1


@pytest.mark.parametrize("accepted, warned", [(0, False), (2, False), (3, True), (40, True)])
def test_judges_that_accept_wrong_citations_are_said(monkeypatch, capsys, caplog, accepted, warned):
    """Il conto è su tutte le sezioni: oltre una su venti si avvisa, se no resta nel log."""
    caplog.set_level(logging.INFO)
    state = create_initial_state() | {"verification_results": {
        key: VerificationResult(section_key=key, decoys=20, decoys_accepted=n).to_dict()
        for key, n in (("a", min(accepted, 20)), ("b", max(accepted - 20, 0)))}}
    pipeline._report(state, 1.0)
    said = f"su 40 citazioni sbagliate apposta ne hanno accettate {accepted}"
    shown = " ".join(capsys.readouterr().err.split())
    assert (said in shown, said in caplog.text) == (warned, not warned)


MORE = {"judge": "other/model", "council": "third/model"}


@pytest.mark.parametrize("roles, silent, said", [
    (MORE, [["judge"]], None),
    (MORE, [["judge"], ["judge", "council"]],
     "2 citazioni sono accettate senza il giudizio di tutti (perché, lo dice il log). Non hanno "
     "risposto: other/model su 2, third/model su 1"),
    ({}, [["judge", "council"]] * 20, None)])
def test_a_judge_that_does_not_answer_is_said(monkeypatch, capsys, roles, silent, said):
    monkeypatch.setattr(settings.openrouter, "role_models", roles)
    details = [VerificationDetail(citation_key="K", status="SUPPORTED", judged_by=[
        role for role in ("critic", "judge", "council") if role not in some])
               for some in silent + [[]] * (20 - len(silent))]
    pipeline._report(create_initial_state() | {"verification_results": {"a": VerificationResult(
        section_key="a", supported=20, details=details).to_dict()}}, 1.0)
    shown = " ".join(capsys.readouterr().err.split())
    assert said in shown if said else "senza il giudizio" not in shown
