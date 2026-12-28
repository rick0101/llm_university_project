"""Checkpoint per run (``output/runs/<run_id>/checkpoints/``) e ripresa esplicita.

Cosa prova (la CLI vera con ``main.run()``; LLM, retrieval e Critic finti; Writer e Assembler
veri; tutto sotto ``tmp_path``):
1. due ``write`` senza ``--resume``, con checkpoint esca nella vecchia cartella globale e nel run
   precedente (anche con lo stesso id): il secondo scrive tutte le sezioni con l'LLM, con le
   stesse chiamate del primo, e non legge alcun checkpoint;
2. ``write --resume R`` riprende R anche se un altro run è più recente (per mtime), dal suo
   ultimo checkpoint, e registra il checkpoint tra gli ``inputs`` del manifest; rifiuto con exit
   1, zero chiamate LLM e nessun file nuovo per: run inesistente, impronte cambiate, indice
   cambiato, modelli cambiati, piano diverso tra checkpoint della pipeline e sezioni, outline
   diverso dal piano, piano della chiave diverso da quello dello stato, ``--run-id`` diverso,
   run senza checkpoint, soli checkpoint FAILED, nessun contesto del run;
3. assemble FAILED: il run non risulta completato e ``--resume`` rifà solo assemble;
4. ``writer_sections`` e ``CheckpointManager`` non compaiono in ``paperhunter/`` (parola intera,
   ``graphify-out/`` esclusa);
più: ``--no-checkpoint`` (nessun checkpoint, né nuovo né in ripresa), ``checkpoint
list|delete|clear``, ``stats`` (run e run con checkpoint), ``reset`` (i checkpoint dei run e
delle ricerche, nient'altro); una config vecchia con ``agents.force_rewrite`` si carica e la ignora;
link: la cartella dei run si segue anche se è un link, sotto di lei nulla (un run, la sua
``checkpoints/`` o un file di checkpoint che sono link si saltano o si rifiutano, il bersaglio
resta identico); voci che non sono file (una cartella) segnalate e saltate, mai un errore;
surrogati solitari in outline e sezioni salvati come U+FFFD e ripresi.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import sys
from pathlib import Path

import pytest

import paperhunter.config as cfg
from paperhunter import main
from paperhunter.agents import pipeline
from paperhunter.indexing import vector_index
from paperhunter.models import RunCheckpoint, RunManifest
from paperhunter.runs import checkpoints, context
from paperhunter.utils import call_log
from tests.test_write_outline import (
    FIXTURE,
    SECTION_TEXT,
    SOURCE_KEYS,
    _approve_all,
    fake_evidence,
)
from tests.writing_fakes import answers

ROOT = Path(__file__).resolve().parent.parent
WRITABLE = ("introduction", "s1_1", "open_challenges", "conclusion")


# ============================================================================
# Ambiente
# ============================================================================

class Env:
    def __init__(self, tmp_path: Path, fake_llm) -> None:
        self.tmp = tmp_path
        self.out = tmp_path / "out"
        self.runs = self.out / "runs"
        self.llm = fake_llm
        self.nodes: list[str] = []
        self.sections: list[str] = []  # quelle che il Writer ha scritto
        self.last_exit = None

    def cli(self, monkeypatch, *argv: str) -> int:
        monkeypatch.setattr(sys, "argv", ["paperhunter", *argv])
        with pytest.raises(SystemExit) as exc:
            main.run()
        code = exc.value.code
        self.last_exit = code
        return 0 if code is None else code if isinstance(code, int) else 1

    def files(self) -> dict[str, bytes]:
        return {str(p.relative_to(self.out)): p.read_bytes()
                for p in self.out.rglob("*") if p.is_file() and "temp_llm" not in p.parts}

    def checkpoint_names(self, run_id: str) -> list[str]:
        return [p.name for p in checkpoints.checkpoint_files(self.runs / run_id)]

    def entries(self, run_id: str):
        return checkpoints.read_entries(self.runs / run_id / "checkpoints", run_id)

    def manifest(self, run_id: str) -> RunManifest:
        return RunManifest.from_json((self.runs / run_id / "manifest.json").read_bytes())


@pytest.fixture
def env(monkeypatch, tmp_path, fake_llm):
    """Output, indice e .bib in tmp; retrieval e Critic finti; nodi della pipeline registrati."""
    monkeypatch.setattr(cfg, "settings", cfg.settings)
    s = cfg.settings
    e = Env(tmp_path, fake_llm)
    monkeypatch.setattr(s.output, "base_dir", str(e.out))
    monkeypatch.setattr(s.index, "dir", str(tmp_path / "index"))
    e.index = vector_index.manifest_path(vector_index.collection_name())
    e.index.parent.mkdir(parents=True)
    e.index.write_bytes(b"manifest finto dell'indice, versione 1")
    e.out.mkdir()
    (e.out / "references.bib").write_text("\n\n".join(
        f"@article{{{key},\n  title = {{Paper {i}}},\n  author = {{Author{i}, A.}},\n"
        f"  year = {{202{i}}}\n}}"
        for i, key in enumerate(SOURCE_KEYS, start=1)
    ), encoding="utf-8")
    fake_llm.response = answers(SECTION_TEXT)

    e.sections = fake_evidence(monkeypatch).units

    def spy(name, fn):
        def wrapped(state, **kwargs):
            e.nodes.append(name)
            return fn(state, **kwargs)
        return wrapped

    monkeypatch.setattr(pipeline, "write", spy("write", pipeline.write))
    monkeypatch.setattr(pipeline, "verify", spy("verify", _approve_all))
    monkeypatch.setattr(pipeline, "assemble", spy("assemble", pipeline.assemble))
    yield e
    call_log.deactivate()
    context._current = None


def _rewrite(path: Path, change) -> None:
    """Riscrive la busta di un checkpoint dopo ``change(dict)`` (un checkpoint manomesso)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(RunCheckpoint.from_dict(data).to_json() + "\n", encoding="utf-8")


def _section_files(e: Env, run_id: str) -> list[Path]:
    return [p for p in checkpoints.checkpoint_files(e.runs / run_id) if "section" in p.name]


def _interrupt_at(monkeypatch, node: str) -> None:
    """Il nodo ``node`` interrompe il processo (Ctrl-C) prima di girare."""
    def stop(state, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(pipeline, node, stop)


# ============================================================================
# 1. Due run senza --resume: il secondo non legge nulla
# ============================================================================

def test_second_run_without_resume_reads_nothing(env, monkeypatch):
    assert env.cli(monkeypatch, "--run-id", "first", "write", "--outline", str(FIXTURE),
                   "--no-export") == 0
    first_calls = list(env.llm.calls)
    assert len(_section_files(env, "first")) == len(WRITABLE)
    # Esche: le sezioni del run precedente (stesse chiavi) col testo cambiato.
    for path in _section_files(env, "first"):
        _rewrite(path, lambda d: d["data"].__setitem__("text", "BAIT section text"))

    read = []
    real_from_json = RunCheckpoint.from_json.__func__
    monkeypatch.setattr(RunCheckpoint, "from_json",
                        classmethod(lambda cls, t: read.append(t) or real_from_json(cls, t)))
    env.llm.calls.clear()
    env.nodes.clear()
    assert env.cli(monkeypatch, "write", "--outline", str(FIXTURE), "--no-export") == 0

    assert read == []  # nessun checkpoint letto
    assert sorted(env.llm.calls) == sorted(first_calls)  # tutte riscritte, stesse chiamate
    assert env.nodes == ["write", "verify", "assemble"]
    (second,) = [p.name for p in env.runs.iterdir() if p.name != "first"]
    assert len(_section_files(env, second)) == len(WRITABLE)
    survey = next((env.out).rglob("survey.md")).read_text(encoding="utf-8")
    assert "BAIT" not in survey


def test_reopened_run_without_resume_clears_its_checkpoints(env, monkeypatch):
    assert env.cli(monkeypatch, "--run-id", "same", "write", "--outline", str(FIXTURE),
                   "--no-export") == 0
    first = env.checkpoint_names("same")
    first_calls = list(env.llm.calls)
    stale = env.runs / "same" / "checkpoints" / "000099-section.json"
    stale.write_bytes(_section_files(env, "same")[0].read_bytes())
    env.llm.calls.clear()

    assert env.cli(monkeypatch, "--run-id", "same", "write", "--outline", str(FIXTURE),
                   "--no-export") == 0
    assert [p.name for p in env.runs.iterdir()] == ["same"]  # stesso run, riaperto
    assert env.checkpoint_names("same") == first  # svuotato e riscritto da 1
    assert sorted(env.llm.calls) == sorted(first_calls)
    assert len(env.manifest("same").starts) == 2


# ============================================================================
# 2. --resume R: solo quel run, e rifiuti senza eseguire nulla
# ============================================================================

def _interrupted_run(env, monkeypatch, run_id: str, at: str = "verify") -> None:
    """Un run fermato da Ctrl-C all'inizio del nodo ``at`` (exit 130)."""
    with monkeypatch.context() as m:
        _interrupt_at(m, at)
        assert env.cli(m, "--run-id", run_id, "write", "--outline", str(FIXTURE),
                       "--no-export") == 130


def test_resume_takes_the_named_run_even_if_another_is_newer(env, monkeypatch):
    _interrupted_run(env, monkeypatch, "a")
    a_before = env.checkpoint_names("a")
    assert a_before[-1].endswith("-pipeline-write.json")
    assert env.cli(monkeypatch, "--run-id", "b", "write", "--outline", str(FIXTURE),
                   "--no-export") == 0
    for p in (env.runs / "b" / "checkpoints").iterdir():  # b è più recente per mtime
        os.utime(p, (4_000_000_000, 4_000_000_000))
    b_files = {p.name: p.read_bytes() for p in (env.runs / "b" / "checkpoints").iterdir()}
    env.llm.calls.clear()
    env.nodes.clear()
    env.sections.clear()

    assert env.cli(monkeypatch, "write", "--resume", "a", "--no-export") == 0

    assert env.nodes == ["verify", "assemble"]  # write non rifatto
    assert env.sections == []  # nessuna sezione riscritta
    names = env.checkpoint_names("a")
    assert names[: len(a_before)] == a_before
    assert [n.split("-", 1)[1] for n in names[len(a_before):]] == [
        "pipeline-verify.json", "pipeline-assemble.json"]
    assert {p.name: p.read_bytes() for p in (env.runs / "b" / "checkpoints").iterdir()} == b_files
    start = env.manifest("a").starts[-1]
    write_ckpt = env.runs / "a" / "checkpoints" / a_before[-1]
    assert start.inputs == {"checkpoint": hashlib.sha256(write_ckpt.read_bytes()).hexdigest()}
    assert start.exit_code == 0
    assert checkpoints.run_status(env.entries("a")) == "completato"


def test_resume_interrupted_in_write_reuses_the_sections_of_the_run(env, monkeypatch):
    """Ctrl-C dopo le sezioni ma prima del checkpoint di write: la ripresa riparte da
    write e il Writer riusa le sezioni di quel run (stessa chiave) invece di riscriverle."""
    real_write = pipeline.write

    def write_then_stop(state, **kwargs):
        real_write(state, **kwargs)
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(pipeline, "write", write_then_stop)
        assert env.cli(m, "--run-id", "w", "write", "--outline", str(FIXTURE),
                       "--no-export") == 130
    assert env.checkpoint_names("w")[0].endswith("-pipeline-plan.json")
    assert len(_section_files(env, "w")) == len(WRITABLE)
    env.llm.calls.clear()
    env.sections.clear()

    assert env.cli(monkeypatch, "write", "--resume", "w", "--no-export") == 0
    assert env.sections == []  # nessuna sezione riscritta
    assert len(_section_files(env, "w")) == len(WRITABLE)  # nessuna sezione nuova


def _refused(env, monkeypatch, *argv: str, message: str, caplog) -> None:
    before = env.files()
    env.llm.calls.clear()
    env.nodes.clear()
    caplog.clear()  # il messaggio va cercato solo nei log di questo comando
    with caplog.at_level(logging.WARNING):
        code = env.cli(monkeypatch, *argv)
    assert code == 1
    assert env.llm.calls == [] and env.nodes == []
    after = env.files()
    # nessun file nuovo o cambiato, salvo il manifest del run riaperto (avvio con exit 1)
    assert {k for k in after if not k.endswith("manifest.json")} == {
        k for k in before if not k.endswith("manifest.json")}
    assert all(after[k] == v for k, v in before.items() if not k.endswith("manifest.json"))
    assert set(after) == set(before)
    assert re.search(message, caplog.text + str(env.last_exit)), caplog.text


def test_resume_refusals_run_nothing(env, monkeypatch, caplog, capsys):
    _interrupted_run(env, monkeypatch, "a")
    sections = _section_files(env, "a")

    # run inesistente: nessuna cartella creata
    with pytest.raises(SystemExit, match="non esiste"):
        monkeypatch.setattr(sys, "argv", ["paperhunter", "write", "--resume", "nope"])
        main.run()
    assert not (env.runs / "nope").exists()
    # --run-id diverso da --resume
    with pytest.raises(SystemExit, match="run diversi"):
        monkeypatch.setattr(sys, "argv", ["paperhunter", "--run-id", "b", "write",
                                          "--resume", "a"])
        main.run()
    assert not (env.runs / "b").exists()
    assert env.cli(monkeypatch, "--run-id", "x", "write", "--resume", "nope") == 1

    # impronte cambiate (config effettiva): niente <id>.2
    with monkeypatch.context() as m:
        m.setattr(cfg.settings.agents, "max_writer_iterations", 7)
        _refused(env, m, "write", "--resume", "a",
                 message=r"impronte cambiate dal run \(settings_sha256\)", caplog=caplog)
    assert sorted(p.name for p in env.runs.iterdir()) == ["a"]

    # indice cambiato
    original = env.index.read_bytes()
    env.index.write_bytes(original + b" cambiato")
    _refused(env, monkeypatch, "write", "--resume", "a", message="indice dei passaggi manca",
             caplog=caplog)
    env.index.unlink()  # indice tolto: impronta nulla, ancora diversa
    _refused(env, monkeypatch, "write", "--resume", "a", message="indice dei passaggi manca",
             caplog=caplog)
    env.index.write_bytes(original)

    # modelli della chiave diversi da quelli attuali
    plan_ckpt = env.runs / "a" / "checkpoints" / env.checkpoint_names("a")[0]
    saved = plan_ckpt.read_bytes()
    _rewrite(plan_ckpt, lambda d: d["key"]["models"].__setitem__("writer", "altro-modello"))
    _refused(env, monkeypatch, "write", "--resume", "a", message=r"modelli cambiati \(writer\)",
             caplog=caplog)
    plan_ckpt.write_bytes(saved)

    # piano diverso tra checkpoint della pipeline e sezioni
    saved = sections[0].read_bytes()
    _rewrite(sections[0], lambda d: d["key"].__setitem__("plan_sha256", "0" * 64))
    _refused(env, monkeypatch, "write", "--resume", "a", message="piano diverso",
             caplog=caplog)
    sections[0].write_bytes(saved)

    # piano della chiave diverso da quello dello stato salvato nel punto di ripresa
    write_ckpt = env.runs / "a" / "checkpoints" / env.checkpoint_names("a")[-1]
    assert write_ckpt.name.endswith("-pipeline-write.json")
    saved = write_ckpt.read_bytes()
    _rewrite(write_ckpt, lambda d: d["key"].__setitem__("plan_sha256", "0" * 64))
    _refused(env, monkeypatch, "write", "--resume", "a",
             message="il piano della chiave non è quello del suo stato", caplog=caplog)
    write_ckpt.write_bytes(saved)

    # outline passato diverso dal piano del run
    other = env.tmp / "other.json"
    other.write_text(FIXTURE.read_text(encoding="utf-8").replace("Prompt Injection", "Other"),
                     encoding="utf-8")
    _refused(env, monkeypatch, "write", "--resume", "a", "--outline", str(other),
             message="outline passato è diverso", caplog=caplog)

    # e dopo tutti i rifiuti la ripresa va
    env.llm.calls.clear()
    assert env.cli(monkeypatch, "write", "--resume", "a", "--outline", str(FIXTURE),
                   "--no-export") == 0
    assert env.manifest("a").starts[-1].inputs["outline"] == hashlib.sha256(
        FIXTURE.read_bytes()).hexdigest()


def test_resume_without_the_context_of_its_run_runs_nothing(env, monkeypatch):
    """Dalla CLI non succede (la ripresa è stretta): il contesto è di un altro run riprendibile."""
    _interrupted_run(env, monkeypatch, "a")
    _interrupted_run(env, monkeypatch, "b")
    context.start_run(command="write", argv=["paperhunter"], requested_id="b")
    args = main.build_parser().parse_args(["write", "--resume", "a", "--no-export"])
    env.nodes.clear()
    env.llm.calls.clear()
    assert main._write_resume(args) == 1
    assert env.nodes == [] and env.llm.calls == []


def test_no_checkpoint_writes_none_in_new_and_resumed_runs(env, monkeypatch):
    assert env.cli(monkeypatch, "--run-id", "n", "write", "--outline", str(FIXTURE),
                   "--no-export", "--no-checkpoint") == 0
    assert env.checkpoint_names("n") == []
    _interrupted_run(env, monkeypatch, "a", at="write")  # la ripresa rifà anche il Writer
    before = env.checkpoint_names("a")
    env.nodes.clear()
    assert env.cli(monkeypatch, "write", "--resume", "a", "--no-export", "--no-checkpoint") == 0
    assert env.nodes == ["write", "verify", "assemble"]
    assert env.checkpoint_names("a") == before


def test_resume_refuses_runs_without_usable_checkpoints(env, monkeypatch, caplog):
    assert env.cli(monkeypatch, "--run-id", "empty", "checkpoint", "list") == 0
    _refused(env, monkeypatch, "write", "--resume", "empty",
             message="non ha checkpoint della pipeline", caplog=caplog)

    _interrupted_run(env, monkeypatch, "f", at="write")
    (plan_ckpt,) = checkpoints.checkpoint_files(env.runs / "f")
    _rewrite(plan_ckpt, lambda d: (d.__setitem__("phase", "failed"),
                                   d["data"].__setitem__("current_phase", "failed")))
    _refused(env, monkeypatch, "write", "--resume", "f", message="solo checkpoint FAILED",
             caplog=caplog)

    # un checkpoint di un altro run copiato qui non si usa (né si conta come suo)
    _interrupted_run(env, monkeypatch, "g", at="write")
    foreign = env.runs / "f" / "checkpoints" / "000002-pipeline-plan.json"
    foreign.write_bytes(checkpoints.checkpoint_files(env.runs / "g")[0].read_bytes())
    _refused(env, monkeypatch, "write", "--resume", "f", message="solo checkpoint FAILED",
             caplog=caplog)
    assert "di un altro run (g)" in caplog.text


# ============================================================================
# 3. assemble FAILED: non completato, --resume rifà assemble
# ============================================================================

def test_failed_assemble_is_not_complete_and_resume_redoes_assemble(env, monkeypatch, capsys):
    real_assemble = pipeline.assemble  # la spia dell'ambiente attorno all'Assembler vero

    def failing_assemble(state):
        env.nodes.append("assemble")
        return {"current_phase": "failed", "errors": ["assemble finto fallito"]}

    with monkeypatch.context() as m:
        m.setattr(pipeline, "assemble", failing_assemble)
        assert env.cli(m, "--run-id", "r", "write", "--outline", str(FIXTURE),
                       "--no-export") == 1
    entries = env.entries("r")
    last = entries[-1].checkpoint
    assert (last.unit, last.phase) == ("assemble", "failed")
    assert checkpoints.run_status(entries) == "fallito (assemble)"
    capsys.readouterr()
    assert env.cli(monkeypatch, "checkpoint", "list") == 0
    assert "fallito (assemble)" in capsys.readouterr().out

    env.nodes.clear()
    env.sections.clear()
    monkeypatch.setattr(pipeline, "assemble", real_assemble)  # l'Assembler vero (con spia)
    assert env.cli(monkeypatch, "write", "--resume", "r", "--no-export") == 0
    assert env.nodes == ["assemble"]  # da verify (ultimo non FAILED) si rifà solo assemble
    assert env.sections == []
    point = env.manifest("r").starts[-1].inputs["checkpoint"]
    verify_ckpt = [e.path for e in entries if e.checkpoint.unit == "verify"][-1]
    assert point == hashlib.sha256(verify_ckpt.read_bytes()).hexdigest()
    assert checkpoints.run_status(env.entries("r")) == "completato"


# ============================================================================
# 4. Nomi tolti
# ============================================================================

def test_no_writer_sections_or_checkpoint_manager_in_package():
    pattern = re.compile(r"(?<![A-Za-z0-9_])(writer_sections|CheckpointManager)(?![A-Za-z0-9_])")
    hits = []
    for path in (ROOT / "paperhunter").rglob("*"):
        rel = path.relative_to(ROOT / "paperhunter")
        if not path.is_file() or rel.parts[0] == "graphify-out" or "__pycache__" in rel.parts:
            continue
        for n, line in enumerate(path.read_bytes().decode("utf-8", "replace").splitlines(), 1):
            if pattern.search(line):
                hits.append(f"{rel}:{n}")
    assert hits == []
    assert not (ROOT / "paperhunter" / "postprocessing" / "checkpoint_manager.py").exists()


# ============================================================================
# Link: la cartella dei run si segue, sotto di lei nulla
# ============================================================================

def _tree(root: Path) -> dict:
    """Albero sotto ``root`` senza seguire link: percorso → byte, ``dir`` o bersaglio del link."""
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            path = Path(dirpath) / name
            rel = str(path.relative_to(root))
            if path.is_symlink():
                out[rel] = ("link", os.readlink(path))
            elif path.is_dir():
                out[rel] = "dir"
            else:
                out[rel] = path.read_bytes()
    return out


def _reset(env, monkeypatch, *argv: str) -> int:
    """``reset`` con la cwd in tmp."""
    monkeypatch.chdir(env.tmp)
    return env.cli(monkeypatch, "reset", *argv)


def _move_out(path: Path, target: Path) -> None:
    """Sposta ``path`` in ``target`` e lascia al suo posto un link a ``target``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    path.rename(target)
    path.symlink_to(target, target_is_directory=target.is_dir())


def test_run_folder_that_is_a_link_is_never_followed(env, monkeypatch, capsys, caplog):
    """``runs/L`` è un link a un run L valido fuori dalla cartella dei run: checkpoint,
    ripresa, riapertura e reset non lo seguono; il bersaglio resta identico byte per byte."""
    _interrupted_run(env, monkeypatch, "L")
    disk = env.tmp / "disk"
    _move_out(env.runs / "L", disk / "L")
    outside = _tree(disk)
    env.llm.calls.clear()
    env.nodes.clear()
    capsys.readouterr()

    for argv in (("clear", "L"), ("delete", "L", "s1_1"), ("list", "L")):
        assert env.cli(monkeypatch, "checkpoint", *argv) == 1
        out = capsys.readouterr().out
        assert "Run 'L' in " in out and "è un link" in out and "Nessun checkpoint toccato" in out
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert env.cli(monkeypatch, "checkpoint", "list") == 0
    assert capsys.readouterr().out.strip() == "Nessun run con checkpoint."
    assert "Run L ignorato" in caplog.text  # il link si salta, ma si dice
    monkeypatch.setattr(sys, "argv", ["paperhunter", "write", "--resume", "L", "--no-export"])
    with pytest.raises(SystemExit, match="'L' in .*: è un link"):
        main.run()
    assert env.llm.calls == [] and env.nodes == []
    assert _reset(env, monkeypatch, "--yes") == 0
    # stesso --run-id: un link non si riapre, il run diventa L.2
    assert env.cli(monkeypatch, "--run-id", "L", "write", "--outline", str(FIXTURE),
                   "--no-export") == 0
    assert (env.runs / "L.2" / "manifest.json").is_file()
    assert _tree(disk) == outside


def test_checkpoints_folder_that_is_a_link_is_never_followed(env, monkeypatch, caplog,
                                                             capsys):
    """``runs/a/checkpoints`` è un link a una cartella con i checkpoint validi del run: ripresa,
    ``checkpoint``, ``stats``, un write riaperto e ``reset`` rifiutano o saltano, e lo dicono."""
    _interrupted_run(env, monkeypatch, "a")
    disk = env.tmp / "disk"
    _move_out(env.runs / "a" / "checkpoints", disk / "ck")
    outside = _tree(disk)
    assert len(outside) > 1

    _refused(env, monkeypatch, "write", "--resume", "a", "--no-export",
             message="checkpoint non letti: .*è un link", caplog=caplog)
    capsys.readouterr()
    for argv in (("clear", "a"), ("delete", "a", "s1_1"), ("list", "a")):
        assert env.cli(monkeypatch, "checkpoint", *argv) == 1
        assert "non toccati" in capsys.readouterr().out
    assert env.cli(monkeypatch, "checkpoint", "list") == 0
    assert "checkpoint non letti" in capsys.readouterr().out

    def no_service(*a, **k):
        raise PermissionError("non in questo test")

    with monkeypatch.context() as m:
        m.setattr(vector_index, "manifest_path", no_service)
        # un componente guasto si mostra con il suo errore e il comando esce con 1
        assert env.cli(m, "stats") == 1
    out = capsys.readouterr().out
    assert "Indice: errore (PermissionError: non in questo test)" in out
    assert "Run: 1 (con checkpoint: 0)" in out

    # un write nuovo nello stesso run (riaperto) non svuota attraverso il link: non parte
    env.llm.calls.clear()
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        assert env.cli(monkeypatch, "--run-id", "a", "write", "--outline", str(FIXTURE),
                       "--no-export") == 1
    assert "comando non eseguito" in caplog.text and env.llm.calls == []
    assert sorted(p.name for p in env.runs.iterdir()) == ["a"]

    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert _reset(env, monkeypatch, "--yes") == 1  # run non pulito → 1
    assert "Run a: checkpoint non toccati" in caplog.text
    assert _tree(disk) == outside


def test_checkpoint_file_that_is_a_link_is_flagged_and_never_used(env, monkeypatch, capsys):
    """Un file di checkpoint che è un link a un checkpoint valido (ordine più alto): segnalato
    da ``checkpoint list``, mai il punto di ripresa, mai letto né toccato."""
    _interrupted_run(env, monkeypatch, "a")
    ck = env.runs / "a" / "checkpoints"
    write_ckpt = ck / env.checkpoint_names("a")[-1]
    assert write_ckpt.name.endswith("-pipeline-write.json")
    outside = env.tmp / "outside.json"
    data = json.loads(write_ckpt.read_text(encoding="utf-8"))
    data["seq"] = 50
    outside.write_text(RunCheckpoint.from_dict(data).to_json() + "\n", encoding="utf-8")
    target_bytes = outside.read_bytes()
    (ck / "000050-pipeline-write.json").symlink_to(outside)
    capsys.readouterr()

    assert env.cli(monkeypatch, "checkpoint", "list", "a") == 0
    out = capsys.readouterr().out
    assert "000050-pipeline-write.json" in out and "non è un file (è un link" in out
    assert env.cli(monkeypatch, "checkpoint", "list") == 0
    assert "(non validi: 1)" in capsys.readouterr().out

    env.nodes.clear()
    assert env.cli(monkeypatch, "write", "--resume", "a", "--no-export") == 0
    assert env.nodes == ["verify", "assemble"]
    start = env.manifest("a").starts[-1]
    assert start.inputs["checkpoint"] == hashlib.sha256(write_ckpt.read_bytes()).hexdigest()
    assert outside.read_bytes() == target_bytes
    assert (ck / "000050-pipeline-write.json").is_symlink()
    assert env.checkpoint_names("a")[-2:] == ["000051-pipeline-verify.json",
                                              "000052-pipeline-assemble.json"]


def test_linked_runs_base_is_followed(env, monkeypatch, capsys):
    """``output/runs`` è un link (i run su un altro disco): ripresa, ``checkpoint``,
    ``stats`` e ``reset`` vedono i run; sotto la base nessun link si segue e si tolgono solo file
    veri dentro cartelle di run vere."""
    disk = env.tmp / "disk" / "runs"
    disk.mkdir(parents=True)
    env.runs.symlink_to(disk, target_is_directory=True)
    _interrupted_run(env, monkeypatch, "a")
    _interrupted_run(env, monkeypatch, "b")
    assert (disk / "a" / "manifest.json").is_file() and (disk / "b" / "checkpoints").is_dir()
    # piantati sotto la base: un run che è un link, un checkpoint che è un link
    elsewhere = env.tmp / "elsewhere"
    elsewhere.mkdir()
    shutil.copytree(disk / "b", elsewhere / "L")
    (disk / "L").symlink_to(elsewhere / "L", target_is_directory=True)
    target = elsewhere / "target.json"
    target.write_bytes(checkpoints.checkpoint_files(disk / "b")[0].read_bytes())
    (disk / "b" / "checkpoints" / "000090-section.json").symlink_to(target)
    kept = _tree(elsewhere)
    capsys.readouterr()

    assert env.cli(monkeypatch, "checkpoint", "list") == 0
    out = capsys.readouterr().out
    assert "a " in out and "b " in out and "L " not in out
    assert "Totale: 2 run con checkpoint" in out
    def no_service(*a, **k):
        raise PermissionError("non in questo test")

    with monkeypatch.context() as m:
        m.setattr(vector_index, "manifest_path", no_service)
        # un componente guasto si mostra con il suo errore e il comando esce con 1
        assert env.cli(m, "stats") == 1
    out = capsys.readouterr().out
    assert "Indice: errore (PermissionError: non in questo test)" in out
    assert "Run: 2 (con checkpoint: 2)" in out

    env.nodes.clear()
    assert env.cli(monkeypatch, "write", "--resume", "a", "--no-export") == 0
    assert env.nodes == ["verify", "assemble"]
    assert env.cli(monkeypatch, "--run-id", "a", "checkpoint", "list", "a") == 0  # riaperto
    assert len(RunManifest.from_json((disk / "a" / "manifest.json").read_bytes()).starts) == 3
    assert env.cli(monkeypatch, "checkpoint", "clear", "a") == 0
    assert checkpoints.checkpoint_files(disk / "a") == []

    assert _reset(env, monkeypatch, "--yes") == 0
    assert checkpoints.checkpoint_files(disk / "b") == []
    assert not (disk / "b" / "checkpoints" / "000090-section.json").is_symlink()
    assert (disk / "L").is_symlink() and _tree(elsewhere) == kept
    assert (disk / "a" / "manifest.json").is_file() and (disk / "b" / "manifest.json").is_file()


def test_entries_that_are_not_files_never_stop_clear_write_or_reset(env, monkeypatch, caplog,
                                                                    capsys):
    """Una cartella con il nome di un checkpoint: ``list`` e ripresa la segnalano, ``clear``,
    un write riaperto e ``reset`` la saltano e vanno avanti; ``reset`` pulisce ogni run per conto
    suo (uno che non si tocca non ferma gli altri). ``clear`` e ``reset`` escono con 1 se
    qualcosa è rimasto; il write riaperto no (non legge quei checkpoint)."""
    _interrupted_run(env, monkeypatch, "a")
    bogus = env.runs / "a" / "checkpoints" / "000090-section.json"
    bogus.mkdir()
    (bogus / "dentro.json").write_text("{}", encoding="utf-8")
    capsys.readouterr()
    assert env.cli(monkeypatch, "checkpoint", "list", "a") == 0
    assert "000090-section.json" in capsys.readouterr().out
    with caplog.at_level(logging.WARNING):
        assert env.cli(monkeypatch, "write", "--resume", "a", "--no-export") == 0
    assert "000090-section.json: non è un file" in caplog.text

    assert env.cli(monkeypatch, "checkpoint", "clear", "a") == 1
    out = capsys.readouterr().out
    assert "Eliminati" in out and f"Non tolti 1 checkpoint del run 'a': {bogus.name}" in out
    assert env.checkpoint_names("a") == [bogus.name]
    # write riaperto: svuota quello che può, salta la cartella e riparte dopo di lei
    assert env.cli(monkeypatch, "--run-id", "a", "write", "--outline", str(FIXTURE),
                   "--no-export") == 0
    names = env.checkpoint_names("a")
    assert names[0] == bogus.name and names[1].startswith("000091-pipeline-plan")

    # reset: a0 (checkpoint/ è un link) viene prima e non si tocca; a e b si puliscono
    outside = env.tmp / "outside"
    outside.mkdir()
    (outside / "000001-pipeline-plan.json").write_text("{}", encoding="utf-8")
    (env.runs / "a0").mkdir()
    (env.runs / "a0" / "checkpoints").symlink_to(outside, target_is_directory=True)
    b = checkpoints.CheckpointStore(env.runs / "b", "b", index_sha256=None, models={})
    (env.runs / "b").mkdir()
    b.save_section("intro", {"text": "t"}, None)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert _reset(env, monkeypatch, "--yes") == 1
    assert "Reset incompleto: 2 voci non tolte" in caplog.text
    assert "Run a0: checkpoint non toccati" in caplog.text
    assert "Run a: rimossi" in caplog.text and "Run b: rimossi 1 checkpoint" in caplog.text
    assert env.checkpoint_names("a") == [bogus.name] and env.checkpoint_names("b") == []
    assert (bogus / "dentro.json").is_file()
    assert [p.name for p in outside.iterdir()] == ["000001-pipeline-plan.json"]


def test_lone_surrogates_in_the_sections_are_saved_and_resumed(env, monkeypatch):
    """Un surrogato solitario nel testo delle sezioni: i checkpoint si scrivono (U+FFFD), si
    rileggono e la ripresa riparte dallo stesso run. Un outline con uno non è valido."""
    path = env.tmp / "outline_surrogate.json"
    path.write_text(FIXTURE.read_text(encoding="utf-8").replace("Prompt", "\\ud83d"),
                    encoding="ascii")
    assert env.cli(monkeypatch, "write", "--outline", str(path)) == 2
    env.llm.response = answers(SECTION_TEXT + " \ud83d")

    _interrupted_run(env, monkeypatch, "s")
    entries = env.entries("s")
    assert entries and all(e.checkpoint is not None for e in entries)
    kinds = [e.checkpoint.unit for e in entries if e.checkpoint.kind == "pipeline"]
    assert kinds == ["plan", "write"]
    assert len([e for e in entries if e.checkpoint.kind == "section"]) == len(WRITABLE)

    env.nodes.clear()
    env.sections.clear()
    assert env.cli(monkeypatch, "write", "--resume", "s", "--no-export") == 0
    assert env.nodes == ["verify", "assemble"] and env.sections == []
    assert checkpoints.run_status(env.entries("s")) == "completato"


def test_checkpoint_delete_never_removes_pipeline_checkpoints(env, monkeypatch):
    """``checkpoint delete R plan`` cerca la sezione ``plan``: il checkpoint della pipeline
    ``plan`` resta."""
    _interrupted_run(env, monkeypatch, "a")
    before = env.checkpoint_names("a")
    assert before[0] == "000001-pipeline-plan.json"
    assert env.cli(monkeypatch, "checkpoint", "delete", "a", "plan") == 1
    assert env.checkpoint_names("a") == before


# ============================================================================
# CLI: checkpoint, stats, reset; config vecchia
# ============================================================================

def test_checkpoint_command_lists_deletes_and_clears_per_run(env, monkeypatch, capsys):
    _interrupted_run(env, monkeypatch, "a")
    capsys.readouterr()
    assert env.cli(monkeypatch, "checkpoint", "list") == 0
    out = capsys.readouterr().out
    assert "a " in out and "interrotto dopo write" in out and "sezioni   4" in out
    assert env.cli(monkeypatch, "checkpoint", "list", "a") == 0
    out = capsys.readouterr().out
    assert "000001-pipeline-plan.json" in out and "sezione s1_1" in out

    assert env.cli(monkeypatch, "checkpoint", "delete", "a", "s1_1") == 0
    assert len(_section_files(env, "a")) == len(WRITABLE) - 1
    assert env.cli(monkeypatch, "checkpoint", "delete", "a", "s1_1") == 1
    for bad in ("../a", "nope"):
        assert env.cli(monkeypatch, "checkpoint", "clear", bad) == 1
    # un id con "../" che porta a una cartella vera fuori dai run: rifiutato, nulla toccato
    victim = env.out / "x" / "checkpoints" / "000001-section.json"
    victim.parent.mkdir(parents=True)
    victim.write_text("{}", encoding="utf-8")
    capsys.readouterr()
    for argv in (("clear", "../x"), ("delete", "../x", "k"), ("list", "../x")):
        assert env.cli(monkeypatch, "checkpoint", *argv) == 1
        assert "id di run non valido" in capsys.readouterr().out
    assert victim.read_text(encoding="utf-8") == "{}"
    assert env.cli(monkeypatch, "checkpoint", "clear", "a") == 0
    assert env.checkpoint_names("a") == []
    assert (env.runs / "a" / "manifest.json").is_file()  # il manifest resta


def test_checkpoint_that_cannot_be_removed_is_reported_and_skipped(env, monkeypatch, caplog):
    """Un checkpoint che il disco non lascia togliere si segnala e si salta: ``checkpoint
    clear``, ``reset`` e un ``write`` riaperto vanno avanti con gli altri. ``clear`` e
    ``reset`` escono poi con 1 (qualcosa è rimasto); il write riaperto con 0."""
    _interrupted_run(env, monkeypatch, "a")
    stuck = "000001-pipeline-plan.json"
    real_unlink = Path.unlink

    def unlink(self, *args, **kwargs):
        if self.name == stuck:
            raise PermissionError(1, "Operation not permitted", str(self))
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    with caplog.at_level(logging.WARNING):
        assert env.cli(monkeypatch, "checkpoint", "clear", "a") == 1
    assert env.checkpoint_names("a") == [stuck]
    assert f"a/{stuck} non tolto" in caplog.text
    assert _reset(env, monkeypatch, "--yes") == 1
    assert env.checkpoint_names("a") == [stuck]
    assert env.cli(monkeypatch, "--run-id", "a", "write", "--outline", str(FIXTURE),
                   "--no-export") == 0


def test_section_checkpoint_that_cannot_be_removed_fails_delete(env, monkeypatch, capsys):
    """``checkpoint delete`` che trova la sezione ma non riesce a toglierla lo dice (non «nessun
    checkpoint») ed esce con 1."""
    _interrupted_run(env, monkeypatch, "a")
    real_unlink = Path.unlink

    def unlink(self, *args, **kwargs):
        if "section" in self.name:
            raise PermissionError(1, "Operation not permitted", str(self))
        return real_unlink(self, *args, **kwargs)

    before = env.checkpoint_names("a")
    monkeypatch.setattr(Path, "unlink", unlink)
    capsys.readouterr()
    assert env.cli(monkeypatch, "checkpoint", "delete", "a", "s1_1") == 1
    out = capsys.readouterr().out
    assert "Eliminati 0 checkpoint della sezione 's1_1'" in out
    assert "Non tolti 1 checkpoint del run 'a': " in out
    assert env.checkpoint_names("a") == before


def test_stats_counts_runs_and_runs_with_checkpoints(env, monkeypatch, capsys):
    def no_service(*a, **k):
        raise PermissionError("non in questo test")

    _interrupted_run(env, monkeypatch, "a")
    assert env.cli(monkeypatch, "--run-id", "b", "checkpoint", "list") == 0
    monkeypatch.setattr(vector_index, "manifest_path", no_service)
    assert env.cli(monkeypatch, "stats") == 1  # indice guasto → errore mostrato, exit 1
    out = capsys.readouterr().out
    assert "Indice: errore (PermissionError: non in questo test)" in out
    assert "Run: 2 (con checkpoint: 1)" in out


def test_reset_removes_the_checkpoints_of_runs_and_searches_only(env, monkeypatch, caplog):
    """``reset`` toglie i checkpoint dei run e quelli di ``search``; il resto dei run, gli altri
    file e i bersagli dei link restano. Con ``--dry-run`` non tocca niente."""
    searches = env.tmp / "cache" / "search_checkpoints"
    monkeypatch.setattr(cfg.settings.search, "checkpoint_dir", str(searches))
    searches.mkdir(parents=True)
    for name in ("query.json", "query.md", "appunti.txt"):
        (searches / name).write_text("{}", encoding="utf-8")
    _interrupted_run(env, monkeypatch, "a")
    outside = env.tmp / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    (env.runs / "a" / "checkpoints" / "000100-section.json").symlink_to(outside)
    n_run = len(env.checkpoint_names("a"))

    before = env.files()
    with caplog.at_level(logging.INFO):
        assert env.cli(monkeypatch, "reset", "--dry-run") == 0
    assert env.files() == before and len(list(searches.iterdir())) == 3
    assert f"[DRY RUN] run a: {n_run} checkpoint" in caplog.text
    assert "[DRY RUN] ricerche: 2 file" in caplog.text

    assert env.cli(monkeypatch, "reset", "--yes") == 0
    assert env.checkpoint_names("a") == [] and n_run > 1
    assert [p.name for p in searches.iterdir()] == ["appunti.txt"]
    assert outside.read_text(encoding="utf-8") == "{}"  # i link si tolgono, mai seguiti
    # del run resta tutto il resto (manifest compreso), identico
    kept = {k: v for k, v in before.items()
            if k.startswith("runs/a/") and "/checkpoints/" not in k}
    assert "runs/a/manifest.json" in kept
    assert {k: v for k, v in env.files().items() if k in kept} == kept


def test_reset_says_what_it_could_not_remove(env, monkeypatch, caplog):
    searches = env.tmp / "cerca"
    monkeypatch.setattr(cfg.settings.search, "checkpoint_dir", str(searches))
    searches.mkdir()
    for name in ("a.json", "b.json"):
        (searches / name).write_text("{}", encoding="utf-8")
    real = Path.unlink

    def unlink(self, *args, **options):
        if self.name == "a.json":
            raise PermissionError("non si può")
        return real(self, *args, **options)

    monkeypatch.setattr(Path, "unlink", unlink)
    assert _reset(env, monkeypatch, "--yes") == 1
    assert [path.name for path in searches.iterdir()] == ["a.json"]
    assert "a.json non tolto: non si può" in caplog.text and "incompleto: 1 voci" in caplog.text


def test_reset_asks_before_removing(env, monkeypatch):
    _interrupted_run(env, monkeypatch, "a")
    before = env.checkpoint_names("a")
    monkeypatch.setattr("builtins.input", lambda _: "n")
    assert _reset(env, monkeypatch) == 0
    assert env.checkpoint_names("a") == before

    def closed(_):
        raise EOFError
    monkeypatch.setattr("builtins.input", closed)  # uno script, o Ctrl-D
    assert _reset(env, monkeypatch) == 130
    assert env.checkpoint_names("a") == before
    monkeypatch.setattr("builtins.input", lambda _: "s\u00ec")
    assert _reset(env, monkeypatch) == 0
    assert env.checkpoint_names("a") == []


def test_old_config_with_force_rewrite_loads_and_ignores_it(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("agents:\n  force_rewrite: true\n  max_writer_iterations: 2\n",
                    encoding="utf-8")
    loaded = cfg.load_file_settings(path)
    assert loaded.agents.max_writer_iterations == 2
    assert not hasattr(loaded.agents, "force_rewrite")
    assert "force_rewrite" not in cfg.AgentsConfig.model_fields


def test_write_options_removed():
    for argv in (["write", "--force"], ["write", "--resume"],
                 ["write", "--resume", "r", "--checkpoint-file", "x.json"]):
        with pytest.raises(SystemExit) as exc:
            main.build_parser().parse_args(argv)
        assert exc.value.code == 2
    assert main.build_parser().parse_args(["write", "--resume", "r"]).resume == "r"
