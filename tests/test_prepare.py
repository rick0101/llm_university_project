"""``prepare``: i passi dai PDF all'outline, uno dopo l'altro. I passi veri, in fila, li prova
``test_from_pdfs_to_survey``; qui sono finti."""

from __future__ import annotations

import json
import sys

import pytest

import paperhunter.config as cfg
from paperhunter import main
from paperhunter.errors import ConfigError, DataError, Incomplete, InfraError, Partial

STEPS = ["ingest", "resolve", "index", "cards", "map", "corpus", "outline"]


@pytest.fixture
def steps(monkeypatch, tmp_path):
    """Lancia ``prepare``. ``says``: che cosa rende ogni passo, una volta dopo l'altra; se no 0."""
    monkeypatch.setattr(cfg.settings.output, "base_dir", str(tmp_path / "out"))
    monkeypatch.setattr(cfg.settings.resolve, "dblp_index", "")

    def launch(*before: str, **says) -> tuple[int, list[str]]:
        done = []

        def fake(name):
            def step(args):
                done.append(name)
                assert name != "corpus" or (args.corpus_action, args.out) == (
                    "release", str(tmp_path / "out"))
                result = says[name].pop(0) if says.get(name) else 0
                if isinstance(result, BaseException):
                    raise result
                return result
            return step

        for name in STEPS:
            monkeypatch.setattr(main, f"cmd_{name}", fake(name))
        monkeypatch.setattr(sys, "argv", ["paperhunter", *before, "prepare"])
        with pytest.raises(SystemExit) as exc:
            main.run()
        return exc.value.code, done

    return launch


def test_every_step_in_its_own_run(steps, tmp_path, capsys):
    assert steps() == (0, STEPS)
    out = capsys.readouterr().out
    assert "── 6/7: corpus release ──" in out and "Pronto: rivedi l'outline" in out
    assert "Non tutti i documenti" not in out
    runs = {path.name.split("-")[0]: json.loads((path / "manifest.json").read_text())
            for path in (tmp_path / "out/runs").iterdir()}
    assert set(runs) == set(STEPS) - {"corpus"}  # da solo non ne ha uno
    assert runs["map"]["starts"][0]["command"] == ["paperhunter", "map"]


def test_the_documents_left_behind_do_not_stop_the_others(steps, capsys):
    """Il passo si rifà una volta: un guasto di rete può essere passato."""
    code, done = steps(ingest=[Partial(1), 0], resolve=[Partial(1)] * 2,
                       cards=[Incomplete("3 schede"), Incomplete("1")])
    assert code == 0
    assert done == ["ingest", "ingest", "resolve", "resolve", "index", "cards", "cards", "map",
                    "corpus", "outline"]
    assert "Non tutti i documenti sono passati da: resolve, cards." in capsys.readouterr().out


def test_without_the_index_of_dblp_nothing_starts(steps, tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(cfg.settings.resolve, "dblp_index", str(tmp_path / "assente.sqlite"))
    assert steps() == (3, [])
    assert 'resolve: {dblp_index: ""}' in caplog.text


@pytest.mark.parametrize("name, result, code", [
    ("ingest", InfraError("GROBID non risponde"), 3), ("ingest", OSError("disco"), 1),
    ("resolve", 1, 1), ("index", 1, 1), ("cards", 1, 1), ("cards", DataError("catalogo rotto"), 4),
    ("map", KeyboardInterrupt(), 130), ("outline", RuntimeError("difetto"), 1)])
def test_a_step_that_fails_stops_it(steps, capsys, name, result, code):
    """Anche con un codice uguale a quello di un passo finito, ma non per tutti."""
    assert steps(**{name: [result]}) == (code, STEPS[:STEPS.index(name) + 1])
    assert f"Fermo a «{name}» (exit {code}). Lo stesso comando riprende" in capsys.readouterr().out


def test_an_outline_of_before_is_not_done_again_by_itself(steps, capsys, monkeypatch):
    monkeypatch.setattr(cfg.settings, "_corpus", "celle")
    code, done = steps(outline=[ConfigError("l'outline è di una mappa di prima")])
    assert (code, done) == (2, STEPS)
    out = capsys.readouterr().out
    assert "«paperhunter --corpus celle outline --force»" in out and "riprende da qui" not in out


def test_the_next_command_is_for_the_same_corpus(steps, capsys, monkeypatch):
    monkeypatch.setattr(cfg.settings, "_corpus", "celle")
    assert steps()[0] == 0
    assert "poi «paperhunter --corpus celle write»" in capsys.readouterr().out


def test_a_run_of_its_own_is_refused(steps, tmp_path):
    assert steps("--run-id", "mio") == (
        "--run-id non vale per prepare: ognuno dei suoi passi ha il suo run", [])
    assert not (tmp_path / "out").exists()


def test_the_steps_get_the_options_before_the_command(steps, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(main, "_start_run_log", lambda args: seen.append(args) or None)
    path = tmp_path / "altro.yaml"
    path.write_text(f"output: {{base_dir: {tmp_path / 'out'}}}\n", encoding="utf-8")
    monkeypatch.setattr(cfg, "settings", cfg.settings)  # --config la sostituisce
    assert steps("--config", str(path), "--verbose")[0] == 0
    assert len(seen) == 1 + len(STEPS)
    assert all(args.config == str(path) and args.verbose for args in seen)
