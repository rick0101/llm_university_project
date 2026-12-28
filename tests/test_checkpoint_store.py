"""I checkpoint di un run (``runs.checkpoints``): ordine, chiavi, link, ripresa."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import pytest

from paperhunter.agents.state import (
    SectionDraft,
    SectionOutline,
    SectionStatus,
    create_initial_state,
)


def _store(tmpdir, *, resuming=False, run_id="r1"):
    """Checkpoint di un run finto in ``tmpdir`` (chiave fissa: nessun indice, modelli finti)."""
    from paperhunter.runs.checkpoints import CheckpointStore

    run_dir = Path(tmpdir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return CheckpointStore(run_dir, run_id, index_sha256=None, models={"provider": "fake"},
                           resuming=resuming)


def _names(store):
    return [p.name for p in sorted(store.directory.glob("*.json"))]


def _state() -> dict:
    """Uno stato con due sezioni scritte."""
    outline = [SectionOutline(key=key, title=key.title(), order=n)
               for n, key in enumerate(("intro", "body"))]
    return create_initial_state(outline, {unit.key: SectionDraft(
        section_key=unit.key, status=SectionStatus.DRAFTED, iteration=1).rewritten(
            f"What {unit.key} says [Zou_2023_GCG:s1].") for unit in outline})


def test_run_checkpoint_round_trip():
    """Salva lo stato nel run e lo rilegge identico (busta checkpoint/1, ordine, fase)."""
    from paperhunter.agents.state import state_from_dict
    from paperhunter.runs.checkpoints import plan_sha256

    state = _state()
    state["current_phase"] = "writing"

    with tempfile.TemporaryDirectory() as tmpdir:
        store = _store(tmpdir)
        filepath = store.save_pipeline("write", state)

        assert filepath.name == "000001-pipeline-write.json"
        assert filepath.parent == Path(tmpdir) / "r1" / "checkpoints"
        (entry,) = store.entries()
        cp = entry.checkpoint
        assert cp is not None and (cp.run_id, cp.seq, cp.kind, cp.unit, cp.phase) == (
            "r1", 1, "pipeline", "write", "writing")
        assert cp.key.plan_sha256 == plan_sha256(state["outline"])
        loaded_state = state_from_dict(dict(cp.data))
        assert loaded_state.get("current_phase") == state.get("current_phase")

        # Verifica che le sezioni siano preservate, nello stesso ordine
        assert list(loaded_state.get("sections", {})) == list(state.get("sections", {}))
        assert loaded_state == state

        # le sezioni del run si rileggono solo riprendendolo
        store.save_section("intro", {"text": "t"}, state["outline"])
        assert store.load_sections(state["outline"]) == {}
        assert _store(tmpdir, resuming=True).load_sections(state["outline"]) == {
            "intro": {"text": "t"}}


def test_resume_point_is_last_non_failed_by_seq():
    """La ripresa parte dall'ultimo checkpoint della pipeline non FAILED per ordine."""
    from paperhunter.runs.checkpoints import ResumeRefused, prepare_resume

    state = _state()

    with tempfile.TemporaryDirectory() as tmpdir:
        store = _store(tmpdir)
        with pytest.raises(ResumeRefused, match="non ha checkpoint"):
            prepare_resume(store)
        plan_path = store.save_pipeline("plan", state)
        write_path = store.save_pipeline("write", state)
        failed = {**state, "current_phase": "failed"}
        store.save_pipeline("verify", failed)
        # l'mtime non conta: il checkpoint di plan sembra il più recente
        os.utime(plan_path, (2_000_000_000, 2_000_000_000))
        os.utime(write_path, (1_000_000_000, 1_000_000_000))

        point = prepare_resume(store)
        assert point.path == write_path
        assert (point.checkpoint.unit, point.checkpoint.seq) == ("write", 2)

    with tempfile.TemporaryDirectory() as tmpdir:
        store = _store(tmpdir)
        store.save_pipeline("plan", {**state, "current_phase": "failed"})
        with pytest.raises(ResumeRefused, match="solo checkpoint FAILED"):
            prepare_resume(store)


def test_clear_removes_only_checkpoints_of_the_run():
    """clear toglie solo checkpoint e temporanei del run; manifest e altri file restano."""

    state = _state()

    with tempfile.TemporaryDirectory() as tmpdir:
        store = _store(tmpdir)
        for node in ("plan", "write", "verify"):
            store.save_pipeline(node, state)
        store.save_section("intro", {"text": "t"}, state.get("outline"))
        (store.run_dir / "manifest.json").write_text("{}", encoding="utf-8")
        (store.directory / ".checkpoint.dead.tmp").write_text("x", encoding="utf-8")
        (store.directory / "note.json").write_text("{}", encoding="utf-8")
        outside = Path(tmpdir) / "outside.json"
        outside.write_text("{}", encoding="utf-8")
        (store.directory / "000009-section.json").symlink_to(outside)

        assert len(_names(store)) == 6
        removed = store.clear()
        assert removed == 6  # 4 checkpoint, il temporaneo, il link (non il suo bersaglio)
        assert _names(store) == ["note.json"]
        assert outside.exists() and (store.run_dir / "manifest.json").exists()
        assert store.clear() == 0


def test_entries_in_seq_order_with_invalid_files_flagged():
    """Elenco in ordine di seq; un file non valido o di un altro run è segnalato, non usato."""

    state = _state()

    with tempfile.TemporaryDirectory() as tmpdir:
        store = _store(tmpdir)
        other = _store(tmpdir, run_id="r2")
        store.save_pipeline("plan", state)
        store.save_section("intro", {"text": "t"}, state.get("outline"))
        foreign = other.save_pipeline("write", state)
        (store.directory / "000003-pipeline-write.json").write_bytes(foreign.read_bytes())
        (store.directory / "000004-section.json").write_text("{troncato", encoding="utf-8")
        for i, path in enumerate(sorted(store.directory.iterdir())):  # mtime in ordine inverso
            os.utime(path, (2_000_000_000 - i, 2_000_000_000 - i))

        entries = store.entries()
        assert [e.seq for e in entries] == [1, 2, 3, 4]
        assert [(e.checkpoint.kind, e.checkpoint.unit) for e in entries[:2]] == [
            ("pipeline", "plan"), ("section", "intro")]
        assert entries[2].checkpoint is None and "altro run" in entries[2].problem
        assert entries[3].checkpoint is None and "non è un checkpoint" in entries[3].problem
        # il prossimo ordine supera anche i file non validi
        assert store.save_pipeline("verify", state).name.startswith("000005-")


def _snapshot(root):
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


def _plant(directory, name, envelope, **change):
    """Scrive in ``directory/name`` la busta ``envelope`` con ``change`` (valida per il
    contratto, ma magari in disaccordo con il nome)."""
    from paperhunter.models import RunCheckpoint

    path = Path(directory) / name
    path.write_text(RunCheckpoint.from_dict({**envelope, **change}).to_json() + "\n",
                    encoding="utf-8")
    return path


def test_name_and_envelope_disagreements_are_flagged_and_never_resumed():
    """Nome e busta in disaccordo (ordine, tipo, nodo) e un file che è un link: segnalati, mai
    il punto di ripresa, anche con l'ordine più alto."""
    from paperhunter.runs.checkpoints import prepare_resume

    state = _state()

    with tempfile.TemporaryDirectory() as tmpdir:
        store = _store(tmpdir)
        store.save_pipeline("plan", state)
        write_path = store.save_pipeline("write", state)
        section = store.save_section("intro", {"text": "t"}, state["outline"])
        write_env = json.loads(write_path.read_text(encoding="utf-8"))
        section_env = json.loads(section.read_text(encoding="utf-8"))
        d = store.directory
        _plant(d, "000007-pipeline-assemble.json", write_env, seq=7)  # nodo del nome diverso
        _plant(d, "000008-pipeline-write.json", write_env, seq=9)  # ordine del nome diverso
        _plant(d, "000010-section.json", write_env, seq=10)  # pipeline sotto un nome di sezione
        _plant(d, "000011-pipeline-write.json", section_env, seq=11)  # sezione sotto un nodo
        outside = _plant(tmpdir, "outside.json", write_env, seq=12)
        (d / "000012-pipeline-write.json").symlink_to(outside)

        entries = {e.path.name: e for e in store.entries()}
        problems = {name: e.problem for name, e in entries.items() if e.checkpoint is None}
        assert problems == {
            "000007-pipeline-assemble.json": "tipo o nodo del nome diversi da quelli della busta",
            "000008-pipeline-write.json": "ordine del nome diverso da quello della busta",
            "000010-section.json": "tipo o nodo del nome diversi da quelli della busta",
            "000011-pipeline-write.json": "tipo o nodo del nome diversi da quelli della busta",
            "000012-pipeline-write.json": "non è un file (è un link: non si segue)",
        }
        point = prepare_resume(store)
        assert (point.path, point.checkpoint.seq) == (write_path, 2)
        assert _store(tmpdir, resuming=True).load_sections(state["outline"]) == {
            "intro": {"text": "t"}}


def test_a_section_with_another_index_refuses_the_resume():
    """Checkpoint della pipeline coerenti, ma una sezione con un altro indice: rifiuto."""
    from paperhunter.runs.checkpoints import CheckpointStore, ResumeRefused, prepare_resume

    state = _state()

    with tempfile.TemporaryDirectory() as tmpdir:
        store = _store(tmpdir)
        store.save_pipeline("plan", state)
        store.save_section("intro", {"text": "t"}, state["outline"])
        other = CheckpointStore(store.run_dir, "r1", index_sha256="ab" * 32,
                                models=store.models)
        assert other.save_section("outro", {"text": "t"}, state["outline"]).name == (
            "000003-section.json")
        store.save_pipeline("write", state)
        with pytest.raises(ResumeRefused, match="000003-section.json: l'indice"):
            prepare_resume(_store(tmpdir, resuming=True))


def test_the_section_with_the_highest_seq_wins():
    """Due sezioni con la stessa chiave: vale quella con l'ordine più alto (mai l'mtime)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = _store(tmpdir)
        outline = [{"key": "intro", "title": "Intro"}]
        older = store.save_section("intro", {"text": "vecchio"}, outline)
        store.save_section("intro", {"text": "nuovo"}, outline)
        os.utime(older, (4_000_000_000, 4_000_000_000))
        assert _store(tmpdir, resuming=True).load_sections(outline) == {
            "intro": {"text": "nuovo"}}


def test_plan_sha256_is_canonical():
    """Hash del piano: JSON canonico (chiavi ordinate, separatori compatti, Unicode letterale)."""
    from paperhunter.runs.checkpoints import plan_sha256

    known = "1034a019e1de352ba8702f3699081bb6ee1edafd64972d6f5267acd5a47f045d"
    assert plan_sha256([{"key": "intro", "title": "Introduzione è"}]) == known
    assert plan_sha256([{"title": "Introduzione è", "key": "intro"}]) == known
    empty = "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945"  # sha256("[]")
    assert plan_sha256(None) == plan_sha256([]) == empty


def test_config_models_cover_the_embedding_and_refuse_a_changed_one():
    """Modelli dell'embedding e dei ruoli sono nella chiave: cambiarli rifiuta la ripresa."""
    from paperhunter.config import settings
    from paperhunter.runs.checkpoints import (
        CheckpointStore, ResumeRefused, config_models, prepare_resume,
    )

    s = settings.model_copy(deep=True)
    s.embedding.model = "google/gemini-embedding-2"
    s.openrouter.role_models = {}
    models = config_models(s)
    assert (models["embedding_provider"], models["embedding"]) == (
        "openrouter", "google/gemini-embedding-2")
    assert models["critic"] == s.openrouter.chat_model and "judge" not in models
    s.openrouter.role_models = more = {"judge": "altro/giudice", "council": "terzo/giudice"}
    assert config_models(s) == {**models, **more}
    s.openrouter.role_models = {}

    other_model = s.model_copy(deep=True)
    other_model.embedding.model = "altro/embedding"
    other_role = s.model_copy(deep=True)
    other_role.openrouter.role_models = {"critic": "altro/chat"}
    state = _state()

    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "r1"
        run_dir.mkdir()
        CheckpointStore(run_dir, "r1", index_sha256=None, models=models).save_pipeline(
            "plan", state)
        for changed, names in ((other_model, "embedding"), (other_role, "critic")):
            store = CheckpointStore(run_dir, "r1", index_sha256=None,
                                    models=config_models(changed), resuming=True)
            with pytest.raises(ResumeRefused, match=rf"modelli cambiati \({names}\)"):
                prepare_resume(store)
        assert prepare_resume(CheckpointStore(run_dir, "r1", index_sha256=None, models=models,
                                              resuming=True)).checkpoint.unit == "plan"


def test_next_seq_follows_the_highest_after_a_gap():
    """Dopo una cancellazione che lascia un buco l'ordine nuovo è il massimo più uno: nessuna
    collisione con un nome esistente."""

    state = _state()

    with tempfile.TemporaryDirectory() as tmpdir:
        store = _store(tmpdir)
        plan_path = store.save_pipeline("plan", state)
        store.save_section("a", {"text": "t"}, None)
        store.save_section("b", {"text": "t"}, None)
        store.save_pipeline("write", state)
        plan_path.unlink()  # un buco in testa all'ordine
        assert store.save_pipeline("write", state).name == "000005-pipeline-write.json"
        assert [e.seq for e in store.entries()] == [2, 3, 4, 5]


def test_store_never_reads_writes_or_deletes_through_links():
    """Sotto la cartella dei run nulla si segue: con ``checkpoints/`` o la cartella del run che
    sono link, lettura, scrittura e cancellazione si rifiutano e il bersaglio resta intatto."""
    from paperhunter.runs.checkpoints import (
        CheckpointDirError, CheckpointStore, ResumeRefused, prepare_resume,
    )

    state = _state()

    with tempfile.TemporaryDirectory() as tmpdir:
        # checkpoints/ è un link a una cartella con checkpoint validi del run
        source = _store(tmpdir, run_id="src")
        source.save_pipeline("plan", state)
        source.save_section("a", {"text": "t"}, state["outline"])
        outside = Path(tmpdir) / "outside"
        source.directory.rename(outside)
        for p in list(outside.iterdir()):  # stessi file, con l'id del run r1
            data = json.loads(p.read_text(encoding="utf-8"))
            _plant(outside, p.name, data, run_id="r1")
        store = _store(tmpdir, resuming=True)
        store.directory.symlink_to(outside, target_is_directory=True)

        # la cartella del run è un link a una cartella con checkpoints/ vera
        real = Path(tmpdir) / "real"
        shutil.copytree(outside, real / "checkpoints")
        (Path(tmpdir) / "r2").symlink_to(real, target_is_directory=True)
        linked_run = CheckpointStore(Path(tmpdir) / "r2", "r1", index_sha256=None,
                                     models={"provider": "fake"}, resuming=True)

        before = (_snapshot(outside), _snapshot(real))
        for s in (store, linked_run):
            for call in (lambda: s.save_pipeline("write", state),
                         lambda: s.save_section("b", {"text": "t"}, state["outline"]),
                         s.clear, s.entries, s.files, lambda: s.delete_sections("a")):
                with pytest.raises(CheckpointDirError):
                    call()
            with pytest.raises(ResumeRefused, match="checkpoint non letti"):
                prepare_resume(s)
            assert s.load_sections(state["outline"]) == {}
        assert (_snapshot(outside), _snapshot(real)) == before


def test_checkpoint_read_never_follows_a_link_swapped_in_after_the_check(monkeypatch):
    """Un link che compare tra il controllo (``lstat``) e la lettura non si segue: la lettura
    apre senza seguire link."""
    from paperhunter.runs import checkpoints

    state = _state()

    with tempfile.TemporaryDirectory() as tmpdir:
        store = _store(tmpdir)
        store.save_pipeline("plan", state)
        outside = Path(tmpdir) / "outside.json"
        outside.write_bytes((store.directory / "000001-pipeline-plan.json").read_bytes()
                            .replace(b'"seq": 1', b'"seq": 2'))
        (store.directory / "000002-pipeline-plan.json").symlink_to(outside)
        monkeypatch.setattr(checkpoints, "_file_problem", lambda path: None)  # controllo passato
        entries = store.entries()
        assert [e.checkpoint is None for e in entries] == [False, True]
        assert "non è un checkpoint/1 valido" in entries[1].problem
        assert checkpoints.prepare_resume(store).checkpoint.seq == 1


def test_entries_that_are_not_files_are_skipped_never_raise(caplog):
    """Una cartella con il nome di un checkpoint: segnalata, mai letta né tolta, senza errori;
    il prossimo ordine la supera."""
    from paperhunter.runs.checkpoints import prepare_resume

    state = _state()

    with tempfile.TemporaryDirectory() as tmpdir:
        store = _store(tmpdir)
        store.save_pipeline("plan", state)
        bogus = store.directory / "000005-pipeline-write.json"
        bogus.mkdir()
        (bogus / "dentro.json").write_text("{}", encoding="utf-8")

        entries = store.entries()
        assert [(e.path.name, e.problem) for e in entries if e.checkpoint is None] == [
            ("000005-pipeline-write.json", "non è un file")]
        assert prepare_resume(store).checkpoint.unit == "plan"
        assert store.save_pipeline("write", state).name == "000006-pipeline-write.json"
        assert store.clear() == 2  # plan e write; la cartella resta, intatta
        assert "000005-pipeline-write.json non tolto: è una cartella" in caplog.text
        assert [p.name for p in store.directory.iterdir()] == [bogus.name]
        assert (bogus / "dentro.json").read_text(encoding="utf-8") == "{}"


def test_lone_surrogates_are_written_as_replacement_characters():
    """Surrogati solitari in stato, sezione e outline (anche nelle chiavi): il salvataggio non
    fallisce, il file si rilegge, piano e ripresa coincidono."""
    from paperhunter.models import RunCheckpoint
    from paperhunter.runs.checkpoints import plain_json, plan_sha256, prepare_resume

    outline = [{"key": "intro", "title": "Intro \ud83d", "note\udc00": "x"}]
    state = {"outline": outline, "current_phase": "writing",
             "sections": {"intro": {"text": "testo \ud83d fine"}}}

    with tempfile.TemporaryDirectory() as tmpdir:
        store = _store(tmpdir)
        write_path = store.save_pipeline("write", state)
        section_path = store.save_section("intro", {"text": "x \ud83d"}, outline)
        for path in (write_path, section_path):
            RunCheckpoint.from_json(path.read_bytes())  # UTF-8 valido, contratto valido
        (entry, _) = store.entries()
        data = entry.checkpoint.data
        assert data["outline"] == [{"key": "intro", "title": "Intro \ufffd", "note\ufffd": "x"}]
        assert data["sections"]["intro"]["text"] == "testo \ufffd fine"
        assert plan_sha256(outline) == plan_sha256(data["outline"])
        resumed = _store(tmpdir, resuming=True)
        assert prepare_resume(resumed).path == write_path
        assert resumed.load_sections(outline) == {"intro": {"text": "x \ufffd"}}
        # anche la chiave della sezione (unit della busta)
        odd = store.save_section("odd\ud83d", {"text": "t"}, outline)
        assert RunCheckpoint.from_json(odd.read_bytes()).unit == "odd\ufffd"
    assert plain_json("\ud83d\ude00") == "\U0001f600"  # una coppia è il suo carattere
