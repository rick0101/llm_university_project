"""``write`` dalla riga di comando: con un outline finisce, senza uno buono esce con 2 e non tocca
niente."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from paperhunter.agents.state import PipelinePhase, get_sections_from_state
from tests.writing_fakes import answers, fake_evidence, source

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "outline.json"

# Le opere di `fake_evidence`, e una risposta che va bene al Writer: le cita tutte.
SOURCE_KEYS = tuple(source(n).key for n in range(1, 7))
SECTION_TEXT = "<section>\n{}\n</section>".format(" ".join(
    f"Study {n} reports a distinct finding [P{n}.s1]." for n in range(1, 7)))
VERIFIED_KEYS: set[str] = set()


def _run_cli(monkeypatch, *argv: str) -> int:
    """Esegue `paperhunter <argv>` come da terminale e restituisce l'exit code."""
    from paperhunter import main

    monkeypatch.setattr(sys, "argv", ["paperhunter", *argv])
    with pytest.raises(SystemExit) as exc:
        main.run()
    return exc.value.code


def _approve_all(state, *, evidence=None):
    """Critic finto: ogni sezione scritta risulta verificata."""
    sections = {}
    verifications = {}
    for key, draft in get_sections_from_state(state).items():
        data = draft.to_dict()
        data["status"] = "verified"
        sections[key] = data
        VERIFIED_KEYS.add(key)
        verifications[key] = {
            "section_key": key, "total_citations": 6, "supported": 6,
            "partially_supported": 0, "not_supported": 0, "source_not_found": 0,
            "details": [], "pass_rate": 1.0, "passed": True, "iteration": 1,
            "verified_at": None,
        }
    return {
        "sections": sections,
        "verification_results": verifications,
        "current_phase": PipelinePhase.VERIFYING.value,
    }


def _green_run(monkeypatch, fake_llm, tmp_path, outline_path: Path):
    """`write --outline` con Writer e Assembler veri; LLM, retrieval e Critic finti."""
    from paperhunter.config import settings

    fake_llm.response = answers(SECTION_TEXT)
    VERIFIED_KEYS.clear()
    monkeypatch.setattr(settings.output, "base_dir", str(tmp_path / "output"))
    run = {"evidence": fake_evidence(monkeypatch)}
    with patch("paperhunter.agents.pipeline.verify", _approve_all):
        run["code"] = _run_cli(monkeypatch, "write", "--outline", str(outline_path),
                               "--no-export", "--no-checkpoint")
    surveys = list((tmp_path / "output").rglob("survey.md"))
    run["survey"] = surveys[0].read_text(encoding="utf-8") if len(surveys) == 1 else None
    return run


def test_write_with_an_outline_is_green(monkeypatch, fake_llm, tmp_path):
    run = _green_run(monkeypatch, fake_llm, tmp_path, FIXTURE)
    assert run["code"] == 0 and fake_llm.calls
    # Corpo prima, introduzione per ultima; la metodologia è del codice.
    assert run["evidence"].units == ["s1_1", "open_challenges", "conclusion", "introduction"]
    assert VERIFIED_KEYS == {*run["evidence"].units, "methodology"}
    headings = [line for line in run["survey"].splitlines() if line.startswith("#")]
    assert "### Prompt Injection" in headings and len(headings) == len(set(headings))
    assert not list((tmp_path / "output" / "runs").glob("*/checkpoints/*"))  # --no-checkpoint


def _checkpoints(tmp_path):
    """I file dei checkpoint di tutti i run sotto ``tmp_path/out`` (``output.base_dir``)."""
    return sorted(str(p.relative_to(tmp_path))
                  for p in (tmp_path / "out" / "runs").glob("*/checkpoints/*.json"))


@pytest.fixture
def out_dir(monkeypatch, tmp_path):
    """``output.base_dir`` in ``tmp_path/out``: i run di questo test e nessun altro."""
    from paperhunter.config import settings
    from paperhunter.runs import context
    from paperhunter.utils import call_log

    monkeypatch.setattr(settings.output, "base_dir", str(tmp_path / "out"))
    yield tmp_path / "out"
    call_log.deactivate()
    context._current = None


def test_write_without_an_outline_says_how_to_make_one(monkeypatch, caplog, out_dir, fake_llm):
    for argv in ((), ("--outline", str(out_dir / "missing.json"))):
        caplog.clear()
        assert _run_cli(monkeypatch, "write", *argv) == 2
        assert "outline.json: non c'è" in caplog.text or "missing.json: non c'è" in caplog.text
        assert "«paperhunter outline»" in caplog.text
    assert fake_llm.calls == []


@pytest.mark.parametrize("content", [
    "{not json", "[]", "{}", '{"sections": []}', '{"sections": {"Introduction": "Why."}}',
    '[{"key": "introduction", "title": "Introduction"}]', "\udc80",
])
def test_an_outline_that_is_not_one_leaves_the_run_as_it_was(
    monkeypatch, tmp_path, caplog, fake_llm, content, out_dir
):
    """Anche i formati di prima: un run riaperto senza --resume perde i suoi checkpoint solo quando
    si sa di poter scrivere."""
    bad = tmp_path / "outline.json"
    bad.write_bytes(content.encode("utf-8", "surrogateescape"))
    write = ("--run-id", "r", "write", "--outline", str(bad), "--no-export")
    with caplog.at_level(logging.ERROR):
        assert _run_cli(monkeypatch, *write) == 2
    assert "non si può usare" in caplog.text and "«paperhunter outline»" in caplog.text
    assert _checkpoints(tmp_path) == []
    kept = out_dir / "runs" / "r" / "checkpoints" / "000001-section.json"
    kept.parent.mkdir()
    kept.write_text("{}", encoding="utf-8")
    assert _run_cli(monkeypatch, *write) == 2
    assert kept.exists() and [p.name for p in (out_dir / "runs").iterdir()] == ["r"]
    assert fake_llm.calls == []


def test_a_checkpoint_without_outline_is_not_resumed(monkeypatch, tmp_path, caplog, fake_llm,
                                                     out_dir):
    from paperhunter.agents.state import create_initial_state
    from paperhunter.runs.checkpoints import CheckpointStore

    assert _run_cli(monkeypatch, "--run-id", "r", "checkpoint", "list") == 0  # apre il run
    CheckpointStore.for_run(out_dir / "runs" / "r", "r").save_pipeline(
        "write", create_initial_state())
    before = _checkpoints(tmp_path)
    fake_evidence(monkeypatch)
    with caplog.at_level(logging.ERROR):
        assert _run_cli(monkeypatch, "write", "--resume", "r", "--no-export") == 2
    assert "checkpoint senza outline" in caplog.text
    assert _checkpoints(tmp_path) == before and fake_llm.calls == []
