"""Run della CLI e manifest ``run_manifest/1`` in ``output/runs/<run_id>/``.

Cosa prova (ogni gruppo lancia la CLI vera con ``main.run()``, salvo dove detto):
1. un LLM finto via ``llm_factory`` che dichiara un modello diverso dal chiesto → ``mismatch``
   vero nel manifest e avviso nel log; righe, spesa e modelli da tutto ``calls.jsonl``, con lo
   stadio = comando;
2. override da ambiente e da una mutazione della config durante ``write``; una chiave finta
   impostata, o una password e
   una chiave dentro un URL, non compaiono mai nel testo del manifest; la regola dei segreti
   nasconde solo le chiavi API di Settings; file da solo non valido → override null; la config
   del solo file non apre ``.env``; ``env_var_names`` esatto e unito tra gli avvii;
3. ogni manifest si rilegge con ``RunManifest.from_json`` (``run_manifest/1``); fuso del
   processo; argomenti non UTF-8 come escape; impronta dei prompt con percorsi relativi;
4. stesso id e stesse impronte → stesso run e un avvio in più; config, impostazioni o prompt
   cambiati → ``<id>.2`` con ``parent_run_id``; un manifest di un altro formato, uno
   illeggibile, la copia di un altro run o una cartella vuota non si riscrivono mai; un
   ``<id>.<n>`` derivato da un altro id non si riprende; due avvii in gara non condividono la
   cartella;
5. ``--version`` = ``starts[-1].version`` = attributo dinamico della versione in ``pyproject``;
6. git in sola lettura su una repo finta in tmp (commit, dirty, ``.git/index`` intatto); senza
   git → null; il commit è quello del progetto anche da un'altra cartella corrente;
7. run automatico solo per search, ingest, resolve, index, cards, map, outline, write, query,
   export; per gli altri nessun file nuovo senza ``--run-id``;
più: codici d'uscita invariati in ogni ramo; con ``--run-id`` un run che non si apre ferma il
comando (exit 1, cartella creata tolta), con l'id automatico è un avviso e il comando gira senza
``calls.jsonl``; scrittura del manifest (nessun link seguito, nessun temporaneo rimasto); versione
di GROBID (lettura con ``requests`` finto, registrata dall'ingest).

Ermetico: nessuna rete; ``output.base_dir`` e ogni config stanno in ``tmp_path``; con
``--config`` la cartella corrente è ``tmp_path`` (nessun ``.env``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

import paperhunter
import paperhunter.config as cfg
from paperhunter import main
from paperhunter.models import RunManifest
from paperhunter.runs import context
from paperhunter.runs import manifest as rm
from paperhunter.utils import call_log
from paperhunter.llm.client import OpenRouterChat
from tests import price_fakes
from tests.fakes import streamed
from tests.test_write_outline import fake_evidence

ROOT = Path(__file__).resolve().parent.parent
OUTLINE = Path(__file__).resolve().parent / "fixtures" / "outline.json"
RUNS_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "contracts" / "runs"
SLUG = "acme/flash-1"
FAKE_KEY = "sk-fake-FINTA-never-in-manifest"
AUTO = ("search", "ingest", "resolve", "index", "cards", "map", "outline", "write",
        "query", "export")
ARGV = {"checkpoint": ["checkpoint", "list"]}
ALL_COMMANDS = (*AUTO, "stats", "cleanup", "checkpoint", "reset")


# ============================================================================
# Aiuti
# ============================================================================

@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    """``output.base_dir`` in tmp; settings, run attivo e log delle chiamate ripristinati;
    listino dei prezzi finto per ``SLUG`` e i modelli configurati (la CLI prenota la
    spesa di ogni richiesta e risolve prima i prezzi di tutti i modelli configurati)."""
    monkeypatch.setattr(cfg, "settings", cfg.settings)  # --config lo sostituisce
    monkeypatch.setattr(cfg.settings.output, "base_dir", str(tmp_path / "out"))
    price_fakes.install(monkeypatch, *price_fakes.configured(cfg.settings, SLUG))
    yield
    call_log.deactivate()
    context._current = None


def _cli(monkeypatch, *argv: str) -> int:
    """``paperhunter <argv>`` come da terminale; il codice d'uscita del processo
    (``SystemExit``: None → 0, un intero resta, un messaggio → 1)."""
    monkeypatch.setattr(sys, "argv", ["paperhunter", *argv])
    with pytest.raises(SystemExit) as exc:
        main.run()
    code = exc.value.code
    if code is None:
        return 0
    return code if isinstance(code, int) else 1


def _runs_dir() -> Path:
    return Path(cfg.settings.output.base_dir) / "runs"


def _run_dirs(base: Path | None = None) -> list[Path]:
    base = base or _runs_dir()
    return sorted(p for p in base.iterdir()) if base.is_dir() else []


def _read(run_dir: Path) -> RunManifest:
    raw = (run_dir / "manifest.json").read_bytes()
    assert raw.endswith(b"}\n")
    manifest = RunManifest.from_json(raw)
    assert manifest.to_json() + "\n" == raw.decode("utf-8")
    assert manifest.run_id == run_dir.name
    return manifest


def _only_run() -> RunManifest:
    (run_dir,) = _run_dirs()
    return _read(run_dir)


def _handler(monkeypatch, command: str, fn=None):
    monkeypatch.setattr(main, f"cmd_{command}", fn or (lambda args: 0))


def _files(root: Path) -> set[str]:
    return {str(p.relative_to(root)) for p in root.rglob("*")} if root.exists() else set()


def _response(model: str, cost=0.001, provider="prov-a"):
    usage = {"prompt_tokens": 10, "completion_tokens": 5,
             "completion_tokens_details": {"reasoning_tokens": 0},
             "prompt_tokens_details": {"cached_tokens": 0}, "cost": cost}
    choice = SimpleNamespace(message=SimpleNamespace(content="ok"), finish_reason="stop")
    return SimpleNamespace(choices=[choice], model=model, provider=provider,
                           usage=SimpleNamespace(model_dump=lambda: dict(usage), **usage))


class _FakeChat:
    """Client OpenAI finto: restituisce le risposte date, in ordine."""

    def __init__(self, items):
        self.items = list(items)
        self.completions = self

    @property
    def chat(self):
        return self

    def create(self, **request):
        return streamed(self.items.pop(0))


def _fake_llm_calls(*responses):
    """Handler che fa una chiamata vera di ``OpenRouterChat`` per risposta (client finto)."""

    def handler(args):
        llm = OpenRouterChat(model=SLUG, api_base="https://openrouter.ai/api/v1",
                             api_key="test-key", thinking_enabled=False, role="writer")
        llm._client = _FakeChat(responses)
        for _ in responses:
            llm._call_api("prompt")
        return 0

    return handler


def _clear_settings_env(monkeypatch) -> None:
    """Toglie dall'ambiente le variabili che Settings leggerebbe (anche quelle di ``.env``)."""
    fields = {name.upper() for name in cfg.Settings.model_fields}
    for name in list(os.environ):
        if name.upper() in fields:
            monkeypatch.delenv(name, raising=False)


OTHER = '{"grobid_concurrent": 9}'  # di RATE_LIMITING, nell'ambiente: nel file è 4


def _config(tmp_path: Path, extra: str = "") -> Path:
    """Config in tmp con tutti i percorsi scrivibili in tmp e log su file spento."""
    out = tmp_path / "out"
    text = (
        "llm_provider: openrouter\n"
        "rate_limiting:\n  grobid_concurrent: 4\n"
        f"output:\n  base_dir: {out}\n"
        f"ingestion:\n  pdf_base_dir: {tmp_path / 'pdf'}\n"
        f"  hash_registry_path: {tmp_path / 'data' / 'hash_registry.json'}\n"
        f"index:\n  dir: {tmp_path / 'data' / 'index'}\n"
        f"download:\n  download_dir: {tmp_path / 'pdf'}\n"
        "logging:\n  log_file: ''\n"
        "agents:\n  force_rewrite: false\n"  # chiave tolta: si carica e si ignora
        + extra
    )
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


# ============================================================================
# 1. Modello dichiarato diverso dal chiesto
# ============================================================================

def test_fake_llm_with_different_declared_model_sets_mismatch_and_warns(monkeypatch, caplog):
    _handler(monkeypatch, "index", _fake_llm_calls(
        _response(SLUG + "-20261201", cost=0.002), _response(SLUG, cost=None)))
    with caplog.at_level(logging.WARNING):
        assert _cli(monkeypatch, "index") == 0
    manifest = _only_run()
    entries = {(m.requested, m.effective, m.mismatch, m.role) for m in manifest.models}
    assert entries == {(SLUG, SLUG + "-20261201", True, "writer"), (SLUG, SLUG, False, "writer")}
    assert manifest.calls.rows == 2 and manifest.calls.without_cost == 1
    assert manifest.cost == pytest.approx(0.002)
    assert "Modello effettivo diverso dal richiesto" in caplog.text
    assert SLUG + "-20261201" in caplog.text
    assert "limite inferiore" in caplog.text
    # le righe call/1 stanno nella cartella del run e portano il suo id e il comando come stadio
    rows = (_run_dirs()[0] / "calls.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(r)["run_id"] for r in rows] == [manifest.run_id] * 2
    assert [json.loads(r)["stage"] for r in rows] == ["index"] * 2
    assert call_log.active() is None  # il log si spegne con il run


def test_models_and_totals_span_every_start_of_the_run(monkeypatch):
    _handler(monkeypatch, "stats", _fake_llm_calls(_response(SLUG, cost=0.25)))
    assert _cli(monkeypatch, "--run-id", "tot", "stats") == 0
    _handler(monkeypatch, "stats", _fake_llm_calls(_response(SLUG + "-x", cost=0.5)))
    assert _cli(monkeypatch, "--run-id", "tot", "stats") == 0
    manifest = _only_run()
    assert len(manifest.starts) == 2 and manifest.calls.rows == 2
    assert manifest.cost == pytest.approx(0.75)
    assert [m.mismatch for m in manifest.models] == [False, True]
    rows = (_runs_dir() / "tot" / "calls.jsonl").read_text(encoding="utf-8").splitlines()
    assert [(json.loads(r)["run_id"], json.loads(r)["stage"]) for r in rows] == [
        ("tot", "stats")] * 2


# ============================================================================
# 2. Override senza segreti
# ============================================================================

def _fake_write_pipeline(monkeypatch):
    """Pipeline finta che, come farebbe un'opzione della CLI, cambia la config effettiva."""
    from paperhunter.agents import pipeline

    def run_pipeline(outline, **kwargs):
        cfg.settings.agents.max_writer_iterations = 9  # mutazione durante il comando
        return {"current_phase": "completed"}

    monkeypatch.setattr(pipeline, "run_pipeline", run_pipeline)
    fake_evidence(monkeypatch)


def test_overrides_from_env_and_cli_mutation_never_show_secrets(monkeypatch, tmp_path):
    config = _config(tmp_path)
    monkeypatch.chdir(tmp_path)  # nessun .env: la cartella è vuota
    _clear_settings_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")  # uguale al file: letta, nessun override
    monkeypatch.setenv("RATE_LIMITING", OTHER)  # diversa dal file: override
    keys = [n for n in cfg.Settings.model_fields if "api_key" in n]
    for i, name in enumerate(keys):  # tutte le chiavi della config, con valori finti
        monkeypatch.setenv(name.upper(), f"{FAKE_KEY}-{i}")
    _fake_write_pipeline(monkeypatch)
    # Il file non dice i modelli: valgono quelli del codice, e ``write`` ne vuole il prezzo.
    price_fakes.install(monkeypatch, *price_fakes.configured(
        cfg.settings, cfg.OpenRouterConfig().chat_model))
    code = _cli(monkeypatch, "--config", str(config), "write", "--outline", str(OUTLINE),
                "--no-export")
    assert code == 0
    assert len(keys) == 3 and cfg.settings.openrouter_api_key.startswith(FAKE_KEY)  # effettive
    run_dir, = _run_dirs()
    text = (run_dir / "manifest.json").read_text(encoding="utf-8")
    assert FAKE_KEY not in text
    manifest = _read(run_dir)
    start = manifest.starts[-1]
    assert start.overrides["rate_limiting.grobid_concurrent"] == 9  # dall'ambiente
    assert "llm_provider" not in start.overrides
    assert start.overrides["agents.max_writer_iterations"] == 9  # mutazione durante write
    assert not [k for k in start.overrides if "api_key" in k]
    assert {"LLM_PROVIDER", "RATE_LIMITING", "OPENROUTER_API_KEY"} <= set(
        manifest.env_var_names)
    assert start.inputs == {"outline": hashlib.sha256(OUTLINE.read_bytes()).hexdigest()}
    assert manifest.config_sha256 == hashlib.sha256(config.read_bytes()).hexdigest()
    assert run_dir.name.startswith("write-")


def test_overrides_are_empty_when_nothing_differs_from_the_file(monkeypatch, tmp_path):
    config = _config(tmp_path)
    monkeypatch.chdir(tmp_path)
    _clear_settings_env(monkeypatch)
    _handler(monkeypatch, "query")
    assert _cli(monkeypatch, "--config", str(config), "query", "domanda") == 0
    assert _only_run().starts[-1].overrides == {}


def test_secret_rule_hides_exactly_the_api_keys_of_settings():
    leaves = rm.flatten_settings(cfg.Settings.model_construct())
    hidden = sorted(k for k in leaves if rm.is_secret_key(k))
    assert hidden == ["openalex_api_key", "openrouter_api_key", "semantic_scholar_api_key"]
    for key in ("x.token", "hf_token", "gh_token_ro", "a.accesstoken", "db_password", "passwd",
                "ssh.passphrase", "client_secret", "a.apikey", "api_keys", "secret_key",
                "x.private_key", "aws_credentials", "bearer", "session_cookie", "oauth",
                "http.basic_auth", "auth", "authorization", "AUTH_HEADER", "Api_Key"):
        assert rm.is_secret_key(key), key
    for key in ("deepseek.max_output_tokens_flash", "passages.max_tokens", "tokens",
                "semantic_scholar.rate_limit_rpm_authenticated", "author", "authors_max",
                "keyword_filter", "grobid.base_url"):
        assert not rm.is_secret_key(key), key
    assert FAKE_KEY not in json.dumps(rm.compute_overrides({"openrouter_api_key": FAKE_KEY}, {}))
    # una chiave ruotata non cambia l'impronta della config (né apre un run nuovo)
    base = rm.settings_sha256(leaves)
    assert rm.settings_sha256({**leaves, "openrouter_api_key": FAKE_KEY}) == base
    assert rm.settings_sha256({**leaves, "agents.max_writer_iterations": 99}) != base


def test_overrides_strip_credentials_query_and_fragment_from_urls():
    effective = {
        "grobid.base_url": "http://userX:PASS1@localhost:8070",
        "a.url": "https://h.invalid:8443/p/a?api_key=QK1&x=1#frag1",
        "search.default_categories": ["cs.CR", "vedi https://u:PASS2@h.invalid/x?t=QT2 e basta"],
        "b.map": {"k": ["ftp://u:PASS3@h.invalid/f;type=a"], "n": 3},
        "c.broken": "http://u:PASS4@[::1/x",
        # password con "/", "?" o "#" non codificati: resta solo lo schema
        "d.slash": "http://u:PW1/SS5@h.invalid/p",
        "d.digits": "http://u:1234/PW2@h.invalid/p",
        "d.query": "http://u:PW3?SS6@h.invalid",
        "d.hash": "http://u:PW4#SS7@h.invalid/x",
        "d.at_in_path": "https://registry.invalid/@scope/pkg",  # prudente: anche questo
        "e.plain": "nessun url",
        "f.ipv6": "http://u:PASS8@[::1]:8070/api",
        # virgolette, apostrofo o spazio nella password (non validi o non codificati)
        "g.apos": "http://user:pa'SECRETAPOS@localhost:8070",
        "g.quote": 'http://u:pa"SECRETQ@h.invalid/p',
        "g.space": "prima http://u:pa SECRETSP@h.invalid dopo",
        # voci di dizionario con il nome di un segreto, a ogni profondità
        "h.map": {"api_key": "SECRETDICT", "cs.CL": "x", "inner": {"token": "SECRETNEST"}},
    }
    out = rm.compute_overrides(effective, {})
    text = json.dumps(out)
    for secret in ("PASS", "PW", "SS5", "SS6", "SS7", "1234", "QK1", "QT2", "frag1", "userX",
                   "SECRETAPOS", "SECRETQ", "SECRETSP", "SECRETDICT", "SECRETNEST"):
        assert secret not in text, secret
    assert out == {
        "a.url": "https://h.invalid:8443/p/a",
        "b.map": {"k": ["ftp://h.invalid/f;type=a"], "n": 3},
        "c.broken": "http://",
        "d.at_in_path": "https://",
        "d.digits": "http://",
        "d.hash": "http://",
        "d.query": "http://",
        "d.slash": "http://",
        "e.plain": "nessun url",
        "f.ipv6": "http://[::1]:8070/api",
        "g.apos": "http://localhost:8070",
        "g.quote": "http://h.invalid/p",
        "g.space": "prima http://",
        "grobid.base_url": "http://localhost:8070",
        "h.map": {"cs.CL": "x", "inner": {}},
        "search.default_categories": ["cs.CR", "vedi https://h.invalid/x e basta"],
    }
    # l'impronta della config usa i valori veri: un'altra password è un'altra config
    other = {**effective, "grobid.base_url": "http://userX:ALTRA@localhost:8070"}
    assert rm.settings_sha256(other) != rm.settings_sha256(effective)


def test_urls_with_credentials_from_env_never_reach_the_manifest(monkeypatch, tmp_path):
    config = _config(tmp_path)
    monkeypatch.chdir(tmp_path)
    _clear_settings_env(monkeypatch)
    monkeypatch.setenv("GROBID", '{"base_url": "http://userFINTO:PASSFINTA@localhost:8070"}')
    monkeypatch.setenv(
        "OPENROUTER",
        '{"api_base": "https://api.example.invalid/api/v1?api_key=QKEYFINTA#frFINTO"}',
    )
    _handler(monkeypatch, "query")
    assert _cli(monkeypatch, "--config", str(config), "query", "domanda") == 0
    assert "PASSFINTA" in cfg.settings.grobid.base_url  # effettivo: l'ambiente è stato letto
    assert "QKEYFINTA" in cfg.settings.openrouter.api_base
    run_dir, = _run_dirs()
    text = (run_dir / "manifest.json").read_text(encoding="utf-8")
    for secret in ("PASSFINTA", "userFINTO", "QKEYFINTA", "frFINTO"):
        assert secret not in text, secret
    overrides = _read(run_dir).starts[-1].overrides
    assert overrides["grobid.base_url"] == "http://localhost:8070"
    assert overrides["openrouter.api_base"] == "https://api.example.invalid/api/v1"


def test_overrides_are_null_when_the_file_alone_is_not_valid(monkeypatch, tmp_path, caplog):
    config = _config(tmp_path)
    config.write_text(config.read_text().replace("grobid_concurrent: 4",
                                                 "grobid_concurrent: forse"), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    _clear_settings_env(monkeypatch)
    monkeypatch.setenv("RATE_LIMITING", OTHER)  # solo l'ambiente rende valida la config
    _handler(monkeypatch, "query")
    with caplog.at_level(logging.WARNING):
        assert _cli(monkeypatch, "--config", str(config), "query", "domanda") == 0
    assert cfg.settings.rate_limiting.grobid_concurrent == 9
    assert _only_run().starts[-1].overrides is None
    assert "Override non calcolabili" in caplog.text


def test_env_var_names_are_exactly_the_names_read_and_their_union(monkeypatch, tmp_path):
    config = _config(tmp_path)
    monkeypatch.chdir(tmp_path)
    _clear_settings_env(monkeypatch)
    for name in list(os.environ):
        if name.upper() == "TZ" or name.upper().startswith("PAPERHUNTER_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")  # uguale al file: stesse impostazioni
    monkeypatch.setenv("FINTA_UNRELATED_VAR", "1")  # non letta: mai nel manifest
    _handler(monkeypatch, "stats")
    args = ("--config", str(config), "--run-id", "env", "stats")
    assert _cli(monkeypatch, *args) == 0
    assert _read(_runs_dir() / "env").env_var_names == ["LLM_PROVIDER"]
    monkeypatch.delenv("LLM_PROVIDER")
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)  # segreto: l'impronta non cambia
    monkeypatch.setenv("PAPERHUNTER_PROBE", "1")
    monkeypatch.setenv("TZ", "UTC")
    assert _cli(monkeypatch, *args) == 0
    manifest = _read(_runs_dir() / "env")
    assert len(manifest.starts) == 2 and [p.name for p in _run_dirs()] == ["env"]
    assert manifest.env_var_names == [
        "LLM_PROVIDER", "OPENROUTER_API_KEY", "PAPERHUNTER_PROBE", "TZ"]


def test_file_only_settings_never_open_dotenv(monkeypatch, tmp_path):
    from pydantic_settings.sources.providers.dotenv import DotEnvSettingsSource

    (tmp_path / ".env").write_text(f"RATE_LIMITING={OTHER}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RATE_LIMITING", OTHER)
    opened = []
    real = DotEnvSettingsSource._read_env_file
    monkeypatch.setattr(DotEnvSettingsSource, "_read_env_file",
                        lambda self, path: opened.append(path) or real(self, path))
    file_only = cfg.load_file_settings(_config(tmp_path))
    assert file_only.rate_limiting.grobid_concurrent == 4 and opened == []


# ============================================================================
# 3. Il manifest si rilegge con from_json
# ============================================================================

def test_manifest_is_a_valid_run_manifest_1(monkeypatch):
    monkeypatch.setattr(time, "tzname", ("FNTT", "FNTS"))  # il fuso è quello del processo
    _handler(monkeypatch, "cards")
    assert _cli(monkeypatch, "cards") == 0
    run_dir, = _run_dirs()
    manifest = _read(run_dir)
    assert manifest.timezone == "FNTT"
    assert json.loads((run_dir / "manifest.json").read_text())["schema"] == "run_manifest/1"
    assert manifest.parent_run_id is None and manifest.models == []
    assert manifest.calls.rows == 0 and manifest.cost == 0
    start, = manifest.starts
    assert start.command == ["paperhunter", "cards"] and start.exit_code == 0
    assert start.ended_at is not None and start.services == {} and start.inputs == {}
    assert manifest.prompts_sha256 == rm.sha256_tree(ROOT / "prompts")
    assert manifest.config_sha256 == hashlib.sha256(
        (ROOT / "config.yaml").read_bytes()).hexdigest()
    assert not (run_dir / "calls.jsonl").exists()  # nessuna chiamata, nessuna riga


def _tree(folder: Path, files: dict[str, str]) -> Path:
    for name, body in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(body, encoding="utf-8")
    return folder


def test_prompts_fingerprint_uses_relative_paths(tmp_path):
    files = {"a.md": "x", "sub/b.md": "y", "z.yaml": "k: 1\n"}
    here = _tree(tmp_path / "qui" / "prompts", files)
    there = _tree(tmp_path / "altrove" / "piu" / "profondo", files)
    expected = hashlib.sha256()
    for name in sorted(files):
        expected.update(name.encode() + b"\0" + files[name].encode() + b"\0")
    assert rm.sha256_tree(here) == rm.sha256_tree(there) == expected.hexdigest()
    (here / "sub" / "b.md").rename(here / "sub" / "c.md")  # un nome diverso: impronta diversa
    assert rm.sha256_tree(here) != rm.sha256_tree(there)
    one = _tree(tmp_path / "uno", {"a.md": "x"})  # anche un solo file: percorso e contenuto
    assert rm.sha256_tree(one) == hashlib.sha256(b"a.md\0x\0").hexdigest()


def test_non_utf8_arguments_are_recorded_as_escapes(monkeypatch):
    _handler(monkeypatch, "query")
    assert _cli(monkeypatch, "query", "caf\udce9 \u00e8") == 0  # byte 0xe9 non UTF-8, poi "è"
    assert _only_run().starts[-1].command == ["paperhunter", "query", "caf\\xe9 \u00e8"]


# ============================================================================
# 4. Stesso id: stesso run o run derivato
# ============================================================================

def test_same_config_resumes_changed_config_derives_a_new_run(monkeypatch, tmp_path, caplog):
    config = _config(tmp_path)
    monkeypatch.chdir(tmp_path)
    _clear_settings_env(monkeypatch)
    _handler(monkeypatch, "stats")
    args = ("--config", str(config), "--run-id", "r1", "stats")
    assert _cli(monkeypatch, *args) == 0
    assert _cli(monkeypatch, *args) == 0
    (r1,) = _run_dirs()
    first = _read(r1)
    assert len(first.starts) == 2 and all(s.exit_code == 0 for s in first.starts)
    before = (r1 / "manifest.json").read_bytes()

    config.write_text(config.read_text() + "# commento\n", encoding="utf-8")  # byte diversi
    with caplog.at_level(logging.WARNING):
        assert _cli(monkeypatch, *args) == 0
    assert "si usa r1.2" in caplog.text
    assert (r1 / "manifest.json").read_bytes() == before  # mai riscritto
    derived = _read(_runs_dir() / "r1.2")
    assert derived.parent_run_id == "r1" and len(derived.starts) == 1
    assert derived.config_sha256 != first.config_sha256
    assert _cli(monkeypatch, *args) == 0  # stessa config del derivato: lo riprende
    assert len(_read(_runs_dir() / "r1.2").starts) == 2

    monkeypatch.setenv("RATE_LIMITING", OTHER)  # stessa config, impostazioni diverse
    assert _cli(monkeypatch, *args) == 0
    other = _read(_runs_dir() / "r1.3")
    assert other.parent_run_id == "r1" and other.settings_sha256 != derived.settings_sha256
    assert other.starts[-1].overrides == {"rate_limiting.grobid_concurrent": 9}
    assert [p.name for p in _run_dirs()] == ["r1", "r1.2", "r1.3"]


def test_changed_prompts_derive_a_new_run(monkeypatch, tmp_path):
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "writer.md").write_text("uno\n", encoding="utf-8")
    monkeypatch.setattr(rm, "PROMPTS_DIR", prompts)
    _handler(monkeypatch, "reset")
    assert _cli(monkeypatch, "--run-id", "p", "reset") == 0
    (prompts / "writer.md").write_text("due\n", encoding="utf-8")
    assert _cli(monkeypatch, "--run-id", "p", "reset") == 0
    assert [p.name for p in _run_dirs()] == ["p", "p.2"]
    assert _read(_runs_dir() / "p.2").parent_run_id == "p"


@pytest.mark.parametrize("content", ["other_format", "garbage", "calls_only"])
def test_foreign_run_folder_is_never_rewritten(monkeypatch, content):
    folder = _runs_dir() / "b0"
    folder.mkdir(parents=True)
    if content == "other_format":
        (folder / "manifest.json").write_text('{"schema": "run_manifest/0"}', encoding="utf-8")
    elif content == "garbage":
        (folder / "manifest.json").write_text("{non json", encoding="utf-8")
    else:
        (folder / "calls.jsonl").write_text("{}\n", encoding="utf-8")
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    _handler(monkeypatch, "cleanup")
    assert _cli(monkeypatch, "--run-id", "b0", "cleanup") == 0
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before
    assert _read(_runs_dir() / "b0.2").parent_run_id == "b0"


def test_copied_folder_of_another_run_is_foreign(monkeypatch):
    _handler(monkeypatch, "stats")
    assert _cli(monkeypatch, "--run-id", "q", "stats") == 0
    shutil.copytree(_runs_dir() / "q", _runs_dir() / "r")  # stesse impronte, run_id "q"
    before = (_runs_dir() / "r" / "manifest.json").read_bytes()
    assert _cli(monkeypatch, "--run-id", "r", "stats") == 0
    assert (_runs_dir() / "r" / "manifest.json").read_bytes() == before
    assert _read(_runs_dir() / "r.2").parent_run_id == "r"


def test_derived_folder_of_another_id_is_not_resumed(monkeypatch):
    _handler(monkeypatch, "stats")
    assert _cli(monkeypatch, "--run-id", "r.2", "stats") == 0  # r.2 chiesto: nessun genitore
    (_runs_dir() / "r").mkdir()
    (_runs_dir() / "r" / "manifest.json").write_text("{non json", encoding="utf-8")
    assert _cli(monkeypatch, "--run-id", "r", "stats") == 0
    assert len(_read(_runs_dir() / "r.2").starts) == 1  # stesse impronte, ma non deriva da r
    assert _read(_runs_dir() / "r.3").parent_run_id == "r"
    assert _cli(monkeypatch, "--run-id", "r", "stats") == 0  # il derivato giusto si riprende
    assert len(_read(_runs_dir() / "r.3").starts) == 2
    assert [p.name for p in _run_dirs()] == ["r", "r.2", "r.3"]


def test_derived_folder_with_another_parent_is_not_resumed(monkeypatch):
    _handler(monkeypatch, "stats")
    assert _cli(monkeypatch, "--run-id", "d.2", "stats") == 0
    folder = _runs_dir() / "d.2"
    data = _read(folder).to_dict()
    data["parent_run_id"] = "altro"  # stesse impronte, ma deriva da un altro id
    rm.write_manifest(folder / "manifest.json", RunManifest.from_dict(data))
    before = (folder / "manifest.json").read_bytes()
    (_runs_dir() / "d").mkdir()
    assert _cli(monkeypatch, "--run-id", "d", "stats") == 0
    assert (folder / "manifest.json").read_bytes() == before
    assert _read(_runs_dir() / "d.3").parent_run_id == "d"


def test_automatic_ids_never_resume_another_command(monkeypatch):
    ids = iter(["query-20261218T100000Z-abcd", "query-20261218T100000Z-abcd",
                "query-20261218T100000Z-ef01"])
    monkeypatch.setattr(rm, "auto_run_id", lambda command, at=None: next(ids))
    _handler(monkeypatch, "query")
    assert _cli(monkeypatch, "query") == 0
    assert _cli(monkeypatch, "query") == 0  # stesso id estratto: se ne prende un altro
    dirs = _run_dirs()
    assert [p.name for p in dirs] == ["query-20261218T100000Z-abcd",
                                      "query-20261218T100000Z-ef01"]
    for folder in dirs:
        manifest = _read(folder)
        assert len(manifest.starts) == 1 and manifest.parent_run_id is None


def test_unencodable_or_non_finite_settings_still_open_the_run(monkeypatch):
    monkeypatch.setattr(cfg.settings.grobid, "base_url", "http://h\udce9.invalid:8070")
    monkeypatch.setattr(cfg.settings.download, "request_delay", float("nan"))
    _handler(monkeypatch, "stats", lambda args: 0)
    assert _cli(monkeypatch, "--run-id", "nu", "stats") == 0
    start = _read(_runs_dir() / "nu").starts[-1]
    assert start.overrides["grobid.base_url"] == "http://h\\xed\\xb3\\xa9.invalid:8070"
    assert start.overrides["download.request_delay"] == "nan"


def test_cost_overflow_in_calls_is_a_value_error(tmp_path):
    calls = tmp_path / "calls.jsonl"
    calls.write_text('{"cost": 1e308}\n{"cost": 1e308}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="non aggregabile"):
        rm.calls_totals(calls)


def test_a_model_is_named_by_its_role_or_its_tier(tmp_path):
    calls = tmp_path / "calls.jsonl"
    row = {"model_requested": SLUG, "model": SLUG, "provider": "p", "cost": 0}
    who = [{"role": "writer", "tier": "pro"}, {"role": "critic", "tier": None},
           {"role": "unscoped", "tier": "flash"}, {"role": "unscoped", "tier": None}]
    calls.write_text("".join(json.dumps(row | one) + "\n" for one in who), encoding="utf-8")
    model = {"requested": SLUG, "effective": SLUG, "provider": "p", "mismatch": False}
    assert rm.calls_totals(calls)["models"] == [
        model | {"role": "writer", "tier": "pro"}, model | {"role": "critic"},
        model | {"tier": "flash"}, model | {"role": "unscoped"}]


def test_empty_existing_folder_is_occupied(monkeypatch):
    (_runs_dir() / "e").mkdir(parents=True)
    _handler(monkeypatch, "stats")
    assert _cli(monkeypatch, "--run-id", "e", "stats") == 0
    assert list((_runs_dir() / "e").iterdir()) == []
    assert _read(_runs_dir() / "e.2").parent_run_id == "e"


def test_two_starts_racing_for_one_id_never_share_the_folder(monkeypatch):
    real = context._claim

    def racing(run_dir: Path) -> bool:
        if run_dir.name == "race":  # un altro processo prende la cartella un attimo prima
            run_dir.mkdir()
        return real(run_dir)

    monkeypatch.setattr(context, "_claim", racing)
    _handler(monkeypatch, "stats")
    assert _cli(monkeypatch, "--run-id", "race", "stats") == 0
    assert [p.name for p in _run_dirs()] == ["race", "race.2"]
    assert list((_runs_dir() / "race").iterdir()) == []  # la cartella dell'altro resta sua
    assert _read(_runs_dir() / "race.2").parent_run_id == "race"


def test_derived_id_stays_within_64_characters():
    long_id = "a" * 64
    ids = rm.candidate_run_ids(long_id)
    assert next(ids) == long_id
    derived = next(ids)
    assert derived == "a" * 62 + ".2" and rm.is_valid_run_id(derived)


# ============================================================================
# 5. Una sola versione
# ============================================================================

def test_version_is_single_and_dynamic(monkeypatch, capsys):
    tomllib = pytest.importorskip("tomllib")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "version" not in project["project"]
    assert "version" in project["project"]["dynamic"]
    attr = project["tool"]["setuptools"]["dynamic"]["version"]["attr"]
    module, _, name = attr.rpartition(".")
    version = getattr(__import__(module), name)
    assert version == paperhunter.__version__ == "4.0.0"

    assert _cli(monkeypatch, "--version") == 0
    assert capsys.readouterr().out.strip() == f"paperhunter {version}"
    _handler(monkeypatch, "export")
    assert _cli(monkeypatch, "export") == 0
    assert _only_run().starts[-1].version == version


# ============================================================================
# 6. git in sola lettura
# ============================================================================

def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid",
         "-c", "commit.gpgsign=false", *args],
        cwd=repo, capture_output=True, text=True, check=True, timeout=30,
    ).stdout


def _index_state(repo: Path) -> tuple[bytes, int]:
    index = repo / ".git" / "index"
    return index.read_bytes(), index.stat().st_mtime_ns


@pytest.mark.skipif(shutil.which("git") is None, reason="git non installato")
def test_git_info_on_a_throwaway_repo_leaves_the_index_alone(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    tracked = repo / "a.txt"
    tracked.write_text("uno\n", encoding="utf-8")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-q", "-m", "primo")
    head = _git(repo, "rev-parse", "HEAD").strip()
    assert rm.git_info(repo) == {"commit": head, "dirty": False}

    # stesso contenuto, mtime nuovo: un `git status` senza --no-optional-locks riscriverebbe
    # l'indice per aggiornarne le informazioni di stat
    later = tracked.stat().st_mtime_ns + 5_000_000_000
    os.utime(tracked, ns=(later, later))
    before = _index_state(repo)
    assert rm.git_info(repo) == {"commit": head, "dirty": False}
    assert _index_state(repo) == before

    tracked.write_text("due\n", encoding="utf-8")
    assert rm.git_info(repo) == {"commit": head, "dirty": True}
    tracked.write_text("uno\n", encoding="utf-8")
    (repo / "nuovo.txt").write_text("x", encoding="utf-8")  # anche i non tracciati
    assert rm.git_info(repo)["dirty"] is True
    assert _index_state(repo) == before


def test_git_info_is_null_without_git(monkeypatch, tmp_path):
    seen = []

    def missing(cmd, **kwargs):
        seen.append((cmd, kwargs.get("timeout")))
        raise FileNotFoundError("git")

    assert rm.git_info(tmp_path, runner=missing) == {"commit": None, "dirty": None}
    assert all(cmd[:2] == ["git", "--no-optional-locks"] and t for cmd, t in seen)
    assert len(seen) == 2

    def timeout(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    assert rm.git_info(tmp_path, runner=timeout) == {"commit": None, "dirty": None}

    def failing(cmd, **kwargs):
        return SimpleNamespace(returncode=128, stdout="")

    assert rm.git_info(tmp_path, runner=failing) == {"commit": None, "dirty": None}

    def odd(cmd, **kwargs):
        return SimpleNamespace(returncode=0, stdout="non-un-commit\n")

    assert rm.git_info(tmp_path, runner=odd) == {"commit": None, "dirty": True}

    monkeypatch.setenv("PATH", str(tmp_path / "vuota"))  # git assente davvero
    assert rm.git_info(tmp_path) == {"commit": None, "dirty": None}


def test_cli_manifest_has_null_git_when_git_is_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path / "vuota"))
    _handler(monkeypatch, "index")
    assert _cli(monkeypatch, "index") == 0
    git = _only_run().starts[-1].git
    assert git.commit is None and git.dirty is None


@pytest.mark.skipif(shutil.which("git") is None, reason="git non installato")
def test_cli_manifest_records_the_commit_of_the_project(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # non una repo: conta la radice del progetto, non la corrente
    _handler(monkeypatch, "index")
    assert _cli(monkeypatch, "index") == 0
    git = _only_run().starts[-1].git
    head = subprocess.run(["git", "--no-optional-locks", "rev-parse", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True, timeout=30)
    if head.returncode != 0:
        pytest.skip("la cartella del progetto non è una repo git")
    assert git.commit == head.stdout.strip() and isinstance(git.dirty, bool)


# ============================================================================
# 7. Run automatico solo per i 7 comandi
# ============================================================================

@pytest.mark.parametrize("command", ALL_COMMANDS)
def test_automatic_run_only_for_the_seven_commands(monkeypatch, tmp_path, command):
    out = tmp_path / "out"
    _handler(monkeypatch, command)
    before = _files(out)
    assert _cli(monkeypatch, *ARGV.get(command, [command])) == 0
    new = _files(out) - before
    if command in AUTO:
        (run_dir,) = _run_dirs()
        assert re.fullmatch(rf"{command}-\d{{8}}T\d{{6}}Z-[0-9a-f]{{4}}", run_dir.name)
        assert new == {"runs", f"runs/{run_dir.name}", f"runs/{run_dir.name}/manifest.json"}
        assert _read(run_dir).starts[-1].command == ["paperhunter", *ARGV.get(command, [command])]
    else:
        assert new == set()
        assert _cli(monkeypatch, "--run-id", f"{command}-x", *ARGV.get(command, [command])) == 0
        (run_dir,) = _run_dirs()
        assert run_dir.name == f"{command}-x" and _read(run_dir).starts[-1].exit_code == 0


def test_auto_run_commands_constant():
    assert context.AUTO_RUN_COMMANDS == frozenset(AUTO)


# ============================================================================
# Codici d'uscita, manifest esterno, GROBID
# ============================================================================

def _raise(exc):
    def handler(args):
        raise exc

    return handler


@pytest.mark.parametrize("handler,code", [
    (lambda args: 3, 3),
    (lambda args: None, 0),
    (_raise(SystemExit(4)), 4),
    (_raise(SystemExit(None)), 0),
    (_raise(SystemExit("messaggio")), 1),
    (_raise(KeyboardInterrupt()), 130),
    (_raise(RuntimeError("boom")), 1),
])
def test_exit_codes_unchanged_and_recorded(monkeypatch, handler, code):
    _handler(monkeypatch, "query", handler)
    assert _cli(monkeypatch, "query") == code
    start = _only_run().starts[-1]
    assert start.exit_code == code and start.ended_at is not None


def test_kill_stops_a_command_as_ctrl_c_does(monkeypatch):
    """Un comando lanciato con «&» ignora Ctrl-C: solo così salva ciò che ha pagato."""
    before = signal.getsignal(signal.SIGTERM)
    saved = []

    def handler(args):
        try:
            signal.raise_signal(signal.SIGTERM)
        except KeyboardInterrupt:
            saved.append("salvato")
            raise

    _handler(monkeypatch, "query", handler)
    try:
        assert _cli(monkeypatch, "query") == 130
    finally:
        signal.signal(signal.SIGTERM, before)
    assert saved and _only_run().starts[-1].exit_code == 130


def test_write_without_outline_still_exits_2(monkeypatch):
    assert _cli(monkeypatch, "write") == 2
    assert _only_run().starts[-1].exit_code == 2


def test_invalid_run_id_still_exits_before_any_file(monkeypatch, tmp_path):
    _handler(monkeypatch, "stats")
    monkeypatch.setattr(sys, "argv", ["paperhunter", "--run-id", "../x", "stats"])
    with pytest.raises(SystemExit) as exc:
        main.run()
    assert "--run-id non valido" in str(exc.value.code)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("error", [OSError("disco pieno"), ValueError("non valido"),
                                   RuntimeError("nessun id libero")])
def test_automatic_run_failure_is_only_a_warning(monkeypatch, caplog, error):
    import paperhunter.runs as runs

    def broken(*args, **kwargs):
        raise error

    _handler(monkeypatch, "index", lambda args: 5)
    monkeypatch.setattr(runs, "start_run", broken)
    with caplog.at_level(logging.WARNING):
        assert _cli(monkeypatch, "index") == 5
    assert "Run non aperto" in caplog.text and str(error) in caplog.text


def _break_runs_dir(kind: str) -> Path:
    runs_dir = _runs_dir()
    runs_dir.parent.mkdir(parents=True, exist_ok=True)
    if kind == "file":
        runs_dir.write_text("non una cartella", encoding="utf-8")
    else:
        runs_dir.mkdir()
        runs_dir.chmod(0o555)
    return runs_dir


@pytest.mark.skipif(os.geteuid() == 0, reason="root scrive anche in una cartella in sola lettura")
@pytest.mark.parametrize("kind", ["read_only", "file"])
def test_explicit_run_id_stops_the_command_when_the_run_cannot_open(monkeypatch, kind):
    called = []
    _handler(monkeypatch, "stats", lambda args: called.append(args) or 0)
    runs_dir = _break_runs_dir(kind)
    monkeypatch.setattr(sys, "argv", ["paperhunter", "--run-id", "r", "stats"])
    try:
        with pytest.raises(SystemExit) as exc:
            main.run()
    finally:
        if runs_dir.is_dir():
            runs_dir.chmod(0o755)
    message = str(exc.value.code)
    assert not isinstance(exc.value.code, int)  # un messaggio: il processo esce con 1
    assert message.startswith("--run-id r: run non aperto") and "comando non eseguito" in message
    assert called == [] and call_log.active() is None and context.current() is None
    assert not runs_dir.is_dir() or list(runs_dir.iterdir()) == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root scrive anche in una cartella in sola lettura")
@pytest.mark.parametrize("kind", ["read_only", "file"])
def test_automatic_run_that_cannot_open_lets_the_command_run_without_calls_log(
        monkeypatch, caplog, kind):
    seen = []
    _handler(monkeypatch, "index", lambda args: seen.append(call_log.active()) or 7)
    runs_dir = _break_runs_dir(kind)
    try:
        with caplog.at_level(logging.WARNING):
            assert _cli(monkeypatch, "index") == 7
    finally:
        if runs_dir.is_dir():
            runs_dir.chmod(0o755)
    assert seen == [None]  # nessun calls.jsonl: le chiamate LLM non dipendono dalla cartella
    assert "Run non aperto" in caplog.text


def _broken_write(leftover: bool):
    def broken(path, manifest):
        if leftover:  # come un temporaneo rimasto da una scrittura interrotta
            (Path(path).parent / ".manifest.json.ab12cd.tmp").write_text("{", encoding="utf-8")
        raise OSError("disco pieno")

    return broken


@pytest.mark.parametrize("pre_existing,leftover", [(False, False), (True, False), (False, True)])
def test_failed_first_manifest_removes_only_the_folder_it_created(monkeypatch, pre_existing,
                                                                   leftover):
    if pre_existing:
        (_runs_dir() / "r").mkdir(parents=True)  # vuota, non di questo avvio: resta
    called = []
    _handler(monkeypatch, "stats", lambda args: called.append(args) or 0)
    monkeypatch.setattr(rm, "write_manifest", _broken_write(leftover))
    assert _cli(monkeypatch, "--run-id", "r", "stats") == 1
    assert called == [] and call_log.active() is None and context.current() is None
    assert [p.name for p in _run_dirs()] == (["r"] if pre_existing else [])


def test_failed_first_manifest_of_an_automatic_run_leaves_no_calls_log(monkeypatch, caplog):
    seen = []
    _handler(monkeypatch, "index", lambda args: seen.append(call_log.active()) or 6)
    monkeypatch.setattr(rm, "write_manifest", _broken_write(False))
    with caplog.at_level(logging.WARNING):
        assert _cli(monkeypatch, "index") == 6
    assert seen == [None] and _run_dirs() == [] and "Run non aperto" in caplog.text


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="link simbolici non disponibili")
def test_symlinked_run_folder_is_never_resumed(monkeypatch, tmp_path):
    _handler(monkeypatch, "stats")
    assert _cli(monkeypatch, "--run-id", "l", "stats") == 0
    elsewhere = tmp_path / "altrove"
    (_runs_dir() / "l").rename(elsewhere)  # stesso run, stesse impronte, ma dietro un link
    (_runs_dir() / "l").symlink_to(elsewhere, target_is_directory=True)
    before = (elsewhere / "manifest.json").read_bytes()
    assert _cli(monkeypatch, "--run-id", "l", "stats") == 0
    assert (elsewhere / "manifest.json").read_bytes() == before
    assert _read(_runs_dir() / "l.2").parent_run_id == "l"


def _fixture_manifest() -> RunManifest:
    return RunManifest.from_json((RUNS_FIXTURES / "run_manifest-1.json").read_bytes())


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="link simbolici non disponibili")
def test_manifest_write_never_follows_a_planted_temp_name(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    victim = tmp_path / "vittima.txt"
    victim.write_text("intatto", encoding="utf-8")
    guessed = "a" * 16  # il primo nome casuale è già un link verso un altro file
    planted = [f".manifest.json.{guessed}.tmp", "manifest.json.tmp", ".manifest.json.tmp"]
    for name in planted:
        (run_dir / name).symlink_to(victim)
    names = iter([guessed, "b" * 16])
    monkeypatch.setattr(rm.secrets, "token_hex", lambda n: next(names))
    manifest = _fixture_manifest()
    old_umask = os.umask(0o027)
    try:
        rm.write_manifest(run_dir / "manifest.json", manifest)
    finally:
        os.umask(old_umask)
    assert victim.read_text(encoding="utf-8") == "intatto"
    target = run_dir / "manifest.json"
    assert not target.is_symlink() and (target.stat().st_mode & 0o777) == 0o640
    assert target.read_text(encoding="utf-8") == manifest.to_json() + "\n"
    assert sorted(p.name for p in run_dir.iterdir()) == sorted([*planted, "manifest.json"])


def test_failed_manifest_write_leaves_no_temp_file(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text("vecchio", encoding="utf-8")

    def broken(src, dst):
        raise OSError("disco pieno")

    monkeypatch.setattr(rm.os, "replace", broken)
    with pytest.raises(OSError, match="disco pieno"):
        rm.write_manifest(run_dir / "manifest.json", _fixture_manifest())
    assert [p.name for p in run_dir.iterdir()] == ["manifest.json"]
    assert (run_dir / "manifest.json").read_text(encoding="utf-8") == "vecchio"
    assert rm.is_manifest_leftover(".manifest.json.ab12_x.tmp")
    assert not rm.is_manifest_leftover("manifest.json")


@pytest.mark.parametrize("error", [OSError("disco pieno"), ValueError("non valido"),
                                   RuntimeError("guasto")])
def test_finish_failure_is_only_a_warning(monkeypatch, caplog, error):
    import paperhunter.runs as runs

    def broken(exit_code):
        raise error

    _handler(monkeypatch, "index", lambda args: 7)
    monkeypatch.setattr(runs, "finish_run", broken)
    with caplog.at_level(logging.WARNING):
        assert _cli(monkeypatch, "index") == 7
    assert "Manifest del run non chiuso" in caplog.text


def test_record_helpers_never_raise(monkeypatch, tmp_path, caplog):
    context.record_input("outline", tmp_path / "manca.json")  # senza run: nessun effetto

    def handler(args):
        context.record_input("outline", tmp_path / "manca.json")
        context.record_service("Bad Name", "0.8.2")
        context.record_service("grobid", "versione con spazi")
        return 0

    _handler(monkeypatch, "index", handler)
    with caplog.at_level(logging.WARNING):
        assert _cli(monkeypatch, "index") == 0
    start = _only_run().starts[-1]
    assert start.inputs == {} and start.services == {} and start.exit_code == 0
    assert caplog.text.count("Manifest del run non aggiornato") == 3


class _Resp:
    def __init__(self, status: int, text: str):
        self.status_code = status
        self.text = text


@pytest.mark.parametrize("reply,expected", [
    (_Resp(200, "0.8.2\n"), "0.8.2"),
    (_Resp(200, '{"version": "0.8.1", "revision": "abc"}'), "0.8.1"),
    (_Resp(503, "0.8.2"), None),
    (_Resp(200, "<html>errore interno</html>"), None),
    (_Resp(200, ""), None),
    (requests.ConnectionError("rifiutata"), None),
])
def test_grobid_version_getter(monkeypatch, reply, expected):
    from paperhunter.ingestion import grobid_client

    seen = []

    def fake_get(url, **kwargs):
        seen.append((url, kwargs.get("timeout")))
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(grobid_client.requests, "get", fake_get)
    client = grobid_client.GrobidClient(base_url="http://grobid.invalid:8070/")
    assert client.version() == expected
    assert seen == [("http://grobid.invalid:8070/api/version", 5)]


@pytest.mark.parametrize("version", ["0.8.2", None])
def test_ingest_records_the_grobid_version_when_it_answers(monkeypatch, tmp_path, version):
    from paperhunter.config import settings
    from paperhunter.ingestion import grobid_client

    pdf_dir = tmp_path / "pdf"
    pdf_dir.mkdir()
    (pdf_dir / "a.pdf").write_text("a")
    monkeypatch.setattr(settings.ingestion, "pdf_base_dir", str(pdf_dir))
    monkeypatch.setattr(settings.ingestion, "hash_registry_path", str(tmp_path / "r.json"))
    monkeypatch.setattr(settings.catalog, "path", str(tmp_path / "c.sqlite"))
    monkeypatch.setattr(settings.grobid, "expected_version", None)
    client = grobid_client.GrobidClient
    monkeypatch.setattr(client, "test_connection", lambda self: True)
    monkeypatch.setattr(client, "version", lambda self: version)

    def refuse(self, pdf_path):
        raise grobid_client.GrobidFailure("rifiutato (finto)", permanent=True)

    monkeypatch.setattr(client, "fetch_tei", refuse)
    assert _cli(monkeypatch, "ingest") == 1
    services = _only_run().starts[-1].services
    assert services == ({"grobid": version} if version else {})
