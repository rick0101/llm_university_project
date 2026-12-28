"""Il client di OpenRouter, uno per ruolo, provato dagli ingressi pubblici.

Sono ``get_llm``, ``get_embedding_model``, ``llm_call_with_retry``, la CLI (``main.run``), la
costruzione di ``Settings`` e la pipeline. Nessuna rete: l'SDK ``openai`` è sostituito da un
client finto (risposte nella forma di quelle registrate di OpenRouter, eccezioni vere dell'SDK)
con un tetto alle richieste che solleva una ``BaseException``; le attese tra i tentativi sono
registrate, non eseguite.

A. ruoli → modelli solo dalla config; ruolo sconosciuto → ConfigError / exit 2;
B. ``data_collection: deny`` in ogni richiesta; corpo uguale a quello del client di prima (corpi
   registrati qui come valori attesi);
C. usage e costo per chiamata con il ruolo giusto (anche il filtro di rilevanza in un thread);
D. mappa degli errori (transitori, non transitori, rifiuti, embedding);
E. CLI con l'LLM giù → exit 3 alla prima chiamata che fallisce (write, cards,
   search);
F. ciclo write↔verify con il tetto ai giri, per un write nuovo e per ``--resume``;
G. config: provider vecchi → exit 2, config.yaml, chiavi vecchie ignorate;
H. grep e dipendenze.
"""

from __future__ import annotations

import ast
import copy
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
import yaml
from openai.types import CreateEmbeddingResponse
from openai.types.chat import ChatCompletion

import paperhunter.config as cfg
from paperhunter import main
from paperhunter.agents import critic_agent, pipeline
from paperhunter.errors import (
    ConfigError,
    EmbeddingError,
    InfraError,
    LLMUnavailable,
    PaperHunterError,
)
from paperhunter.llm import client as llm_client
from paperhunter.llm import roles
from paperhunter.llm.client import LLMRefusal, OpenRouterChat
from paperhunter.runs import checkpoints, context
from paperhunter.utils import call_log, llm_factory
from paperhunter.utils.llm_factory import get_embedding_model, get_llm, llm_call_with_retry
from tests import index_fakes, price_fakes, search_fakes
from tests.fakes import streamed
from tests.test_run_checkpoints import env  # noqa: F401  (fixture)
from tests.test_write_outline import FIXTURE, SECTION_TEXT, _approve_all
from tests.writing_fakes import answers

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "paperhunter"
OLD_CLASS = "DeepSeek" + "LLM"  # il client chat tolto (composto: fuori dal grep dei nomi tolti)

# Modello del run (config.yaml) e default del codice.
SLUG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["openrouter"][
    "chat_model"
]  # il modello del run si cambia solo in config.yaml
DEFAULT_SLUG = "deepseek/deepseek-v4.1-flash"
EMBED_SLUG = "google/gemini-embedding-2"
TEST_KEY = "sk-or-v1-acceptance-test-key-not-real"
API = "https://openrouter.ai/api/v1"
CONTRACT_CHAT_ROLES = {"writer", "lead_writer", "reviser", "critic", "judge", "council",
                       "relevance_filter", "cards", "planner"}
FEEDBACK = "Manca il confronto tra le difese: aggiungilo con le fonti date."
REVISED = "s1_1"


# ============================================================================
# SDK finto e risposte registrate
# ============================================================================

class _Runaway(BaseException):
    """Più richieste del previsto: attraversa ogni ``except Exception`` e ferma il test."""


def chat_response(text="ok", finish="stop", *, model=SLUG, provider="DeepInfra", prompt=120,
                  completion=80, reasoning=50, cached=64, cost=0.00042, choices=True):
    """Una risposta chat nella forma di OpenRouter (usage con costo, reasoning e cache)."""
    data = {
        "id": "gen-acceptance", "object": "chat.completion", "created": 1_766_000_000,
        "model": model, "provider": provider,
        "choices": [{"index": 0, "finish_reason": finish,
                     "message": {"role": "assistant", "content": text}}] if choices else [],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                  "total_tokens": prompt + completion, "cost": cost,
                  "prompt_tokens_details": {"cached_tokens": cached},
                  "completion_tokens_details": {"reasoning_tokens": reasoning}},
    }
    return ChatCompletion.model_validate(data)


def _judged(request):
    """Una risposta buona al filtro di rilevanza."""
    return chat_response(search_fakes.judged(request["messages"][-1]["content"]))


def wired(request):
    """Una risposta buona a ogni domanda di ``write``."""
    return chat_response(answers(SECTION_TEXT)(request["messages"][-1]["content"]))


def embed_response(n: int, dim: int, *, cost=0.00001, data=True):
    """Una risposta di embedding nella forma di OpenRouter."""
    payload = {
        "object": "list", "model": EMBED_SLUG, "provider": "Google",
        "data": [{"object": "embedding", "index": i, "embedding": [0.01 * (i + 1)] * dim}
                 for i in range(n)] if data else [],
        "usage": {"prompt_tokens": 5 * n, "total_tokens": 5 * n, "cost": cost},
    }
    return CreateEmbeddingResponse.model_validate(payload)


def _request(path="/chat/completions"):
    return httpx.Request("POST", API + path)


def status_error(code: int, path="/chat/completions", metadata=None):
    """L'eccezione che l'SDK solleva per un codice HTTP (stessa classe e stesso ``body`` di
    ``_make_status_error``: l'oggetto ``error`` del corpo); ``metadata`` va nell'errore."""
    error = {"message": f"errore {code}", "code": code}
    if metadata is not None:
        error["metadata"] = metadata
    response = httpx.Response(code, request=_request(path), json={"error": error})
    cls = {400: openai.BadRequestError, 401: openai.AuthenticationError,
           403: openai.PermissionDeniedError, 404: openai.NotFoundError,
           409: openai.ConflictError, 422: openai.UnprocessableEntityError,
           429: openai.RateLimitError}.get(code)
    if cls is None:
        cls = openai.InternalServerError if code >= 500 else openai.APIStatusError
    return cls(f"Error code: {code}", response=response, body=error)


def transient(kind: str, path="/chat/completions"):
    if kind == "connection":
        # Come l'SDK: ``APIConnectionError`` sollevata dall'errore di httpx (connessione
        # rifiutata: la richiesta non è partita).
        exc = openai.APIConnectionError(request=_request(path))
        exc.__cause__ = httpx.ConnectError("connessione rifiutata")
        return exc
    if kind == "timeout":
        return openai.APITimeoutError(request=_request(path))
    return status_error(int(kind), path)


class Wire:
    """``openai.OpenAI`` finto: registra ogni richiesta e risponde con ``chat_reply(request)``
    o ``embed_reply(request)`` (una risposta o un'eccezione da sollevare)."""

    def __init__(self, limit: int = 80) -> None:
        self.limit = limit
        self.chat_requests: list[dict] = []
        self.embed_requests: list[dict] = []
        self.client_kwargs: list[dict] = []
        self.sleeps: list[float] = []
        self.dim = 8
        self.chat_reply = lambda request: chat_response("ok")
        self.embed_reply = lambda request: embed_response(len(request["input"]), self.dim)

    @property
    def total(self) -> int:
        return len(self.chat_requests) + len(self.embed_requests)

    def _check(self) -> None:
        if self.total > self.limit:
            raise _Runaway(f"più di {self.limit} richieste a OpenRouter: un ciclo non si ferma")

    def make(self, **kwargs):
        wire = self
        self.client_kwargs.append(kwargs)

        def chat_create(**request):
            wire.chat_requests.append(copy.deepcopy(request))
            wire._check()
            out = wire.chat_reply(request)
            if isinstance(out, BaseException):
                raise out
            return streamed(out)

        def embed_create(**request):
            wire.embed_requests.append(copy.deepcopy(request))
            wire._check()
            out = wire.embed_reply(request)
            if isinstance(out, BaseException):
                raise out
            return out

        return SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=chat_create)),
            embeddings=SimpleNamespace(create=embed_create))


def seq(*items):
    """Risposte in ordine; l'ultima si ripete."""
    items = list(items)

    def reply(request):
        return items.pop(0) if len(items) > 1 else items[0]

    return reply


@pytest.fixture
def wire(monkeypatch):
    """SDK finto, chiave di test (mai una chiave vera) e attese registrate; listino dei prezzi
    finto per i modelli dei test (la CLI prenota la spesa prima di ogni richiesta)."""
    w = Wire()
    monkeypatch.setattr(openai, "OpenAI", w.make)
    monkeypatch.setattr(llm_client, "_sleep", w.sleeps.append)
    monkeypatch.setattr(cfg.settings, "openrouter_api_key", TEST_KEY)
    # Qui i ruoli hanno tutti lo stesso modello, coi limiti e i tentativi del codice.
    for name, field in type(cfg.settings.openrouter).model_fields.items():
        if name not in ("api_base", "chat_model"):
            monkeypatch.setattr(cfg.settings.openrouter, name,
                                field.get_default(call_default_factory=True))
    w.prices = price_fakes.install(
        monkeypatch, {SLUG: price_fakes.CHAT_PRICE, DEFAULT_SLUG: price_fakes.CHAT_PRICE},
        {EMBED_SLUG: price_fakes.EMBED_PRICE})
    return w


@pytest.fixture
def log(tmp_path):
    path = tmp_path / "calls.jsonl"
    call_log.configure("acceptance", path, default_stage="test")
    yield path
    call_log.deactivate()


def rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _all_requests_deny(requests: list[dict]) -> None:
    assert requests, "nessuna richiesta registrata"
    for r in requests:
        assert r["extra_body"]["provider"] == {"data_collection": "deny"}, r


def _cli(monkeypatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["paperhunter", *argv])
    with pytest.raises(SystemExit) as exc:
        main.run()
    code = exc.value.code
    return 0 if code is None else code if isinstance(code, int) else 1


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    """Output in tmp, nessun run attivo prima e dopo, cartella corrente in tmp (nessun .env)."""
    monkeypatch.setattr(cfg, "settings", cfg.settings)
    monkeypatch.setattr(cfg.settings.output, "base_dir", str(tmp_path / "out"))
    monkeypatch.chdir(tmp_path)
    yield tmp_path
    call_log.deactivate()
    context._current = None


def _clear_settings_env(monkeypatch) -> None:
    fields = {name.upper() for name in cfg.Settings.model_fields}
    for name in list(os.environ):
        if name.upper() in fields:
            monkeypatch.delenv(name, raising=False)


def _config(tmp_path: Path, extra: str = "", provider_line: str = "llm_provider: openrouter\n"):
    out = tmp_path / "out"
    text = (
        provider_line
        + f"output:\n  base_dir: {out}\n"
        f"ingestion:\n  pdf_base_dir: {tmp_path / 'pdf'}\n"
        f"  hash_registry_path: {tmp_path / 'data' / 'hash_registry.json'}\n"
        f"index:\n  dir: {tmp_path / 'data' / 'index'}\n"
        f"download:\n  download_dir: {tmp_path / 'pdf'}\n"
        "logging:\n  log_file: ''\n"
        + extra
    )
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


# ============================================================================
# A. Ruoli → modelli solo dalla config
# ============================================================================

def test_known_roles_are_exactly_those_of_the_contract():
    assert set(roles.CHAT_ROLES) == CONTRACT_CHAT_ROLES
    assert roles.EMBEDDING_ROLE == "embedding"


@pytest.mark.real_factory
@pytest.mark.parametrize("role", sorted(CONTRACT_CHAT_ROLES))
def test_each_role_takes_its_model_from_the_config_only(monkeypatch, wire, role):
    or_cfg = cfg.settings.openrouter
    monkeypatch.setattr(or_cfg, "chat_model", "acme/default-chat")
    monkeypatch.setattr(or_cfg, "role_models", {role: f"acme/{role}-model"})
    for other in sorted(CONTRACT_CHAT_ROLES):
        wire.chat_requests.clear()
        llm = get_llm(other)
        assert llm_call_with_retry(llm, "prompt") == "ok"
        expected = f"acme/{role}-model" if other == role else "acme/default-chat"
        assert llm.model == expected
        assert [r["model"] for r in wire.chat_requests] == [expected]
        assert roles.model_for_role(other) == expected
    # l'embedding ha il suo modello (embedding.model), non chat_model né role_models
    monkeypatch.setattr(cfg.settings.embedding, "model", "acme/embed-x")
    monkeypatch.setattr(cfg.settings.qdrant, "embedding_dimension", wire.dim)
    emb = get_embedding_model()
    emb.get_text_embedding("testo")
    assert emb.model_name == "acme/embed-x" and wire.embed_requests[-1]["model"] == "acme/embed-x"
    assert roles.model_for_role("embedding") == "acme/embed-x"


@pytest.mark.real_factory
def test_a_role_can_reason_less_than_the_others(monkeypatch, tmp_path):
    """Il modello più caro scrive solo le prime stesure, e può ragionare di meno. I giudici no."""
    _clear_settings_env(monkeypatch)
    path = ("openrouter:\n  reasoning_effort: max\n  max_output_tokens: 9000\n"
            "  role_efforts: {%s: high}\n  role_max_output_tokens: {writer: %s}\n")
    monkeypatch.setattr(cfg.settings, "openrouter", cfg._build_settings(
        _config(tmp_path, path % ("writer", 5000))).openrouter)
    monkeypatch.setattr(cfg.settings, "openrouter_api_key", TEST_KEY)
    assert [get_llm(role).reasoning_effort for role in ("writer", "reviser")] == ["high", "max"]
    assert [get_llm(role).max_tokens for role in ("writer", "reviser")] == [5000, 9000]
    assert get_llm("writer", reasoning_effort="max").reasoning_effort == "max"
    for wrong, tokens in (("judge", 1), ("council", 1), ("nobody", 1), ("writer", 0)):
        with pytest.raises(ConfigError, match=wrong):
            cfg._build_settings(_config(tmp_path, path % (wrong, tokens)))


@pytest.mark.real_factory
def test_generation_parameters_come_from_the_openrouter_section(monkeypatch, wire):
    or_cfg = cfg.settings.openrouter
    for name, value in (("max_output_tokens", 1234), ("thinking_enabled", False),
                        ("reasoning_effort", "max"), ("timeout", 77), ("max_retries", 1),
                        ("api_base", "https://openrouter.test/api/v1")):
        monkeypatch.setattr(or_cfg, name, value)
    llm = get_llm("writer")
    assert (llm.max_tokens, llm.thinking_enabled, llm.reasoning_effort, llm.timeout,
            llm.max_retries, llm.role) == (1234, False, "max", 77, 1, "writer")
    assert wire.client_kwargs[-1]["base_url"] == "https://openrouter.test/api/v1"
    assert wire.client_kwargs[-1]["max_retries"] == 0  # nessun tentativo nascosto nell'SDK
    llm_call_with_retry(llm, "p")
    assert wire.chat_requests[-1]["max_tokens"] == 1234
    # gli override della chiamata vincono sulla config
    llm = get_llm("critic", max_tokens=99, thinking_enabled=True, reasoning_effort="high",
                  timeout_seconds=5)
    assert (llm.max_tokens, llm.thinking_enabled, llm.reasoning_effort, llm.timeout) == \
        (99, True, "high", 5)


@pytest.mark.real_factory
@pytest.mark.parametrize("role", ["flash", "pro", "judge_safety", "embedding", "", "Writer"])
def test_unknown_role_is_a_config_error(wire, role):
    with pytest.raises(ConfigError):
        get_llm(role)
    assert wire.client_kwargs == [] and wire.chat_requests == []


@pytest.mark.real_factory
def test_missing_api_key_is_a_config_error(monkeypatch, wire):
    monkeypatch.setattr(cfg.settings, "openrouter_api_key", "")
    with pytest.raises(ConfigError):
        get_llm("writer")
    with pytest.raises(ConfigError):
        get_embedding_model()
    assert wire.client_kwargs == []


@pytest.mark.parametrize("role_models", ["{flash: acme/x}", "{judge_safety: acme/x}",
                                         "{embedding: acme/x}"])
def test_unknown_role_in_role_models_exits_2(monkeypatch, isolated, capsys, role_models):
    _clear_settings_env(monkeypatch)
    called = []
    monkeypatch.setattr(main, "cmd_stats", lambda args: called.append(1) or 0)
    path = _config(isolated, f"openrouter:\n  role_models: {role_models}\n")
    assert _cli(monkeypatch, "--config", str(path), "--run-id", "r", "stats") == 2
    assert called == []
    err = capsys.readouterr().err
    assert "ConfigError" in err and role_models.strip("{}").split(":")[0] in err


def test_role_models_from_a_config_file_reach_the_roles(monkeypatch, tmp_path):
    _clear_settings_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    path = _config(tmp_path, "openrouter:\n  chat_model: acme/base\n  role_models: "
                             "{critic: acme/critic, cards: acme/cards, assembler: x}\n")
    s = cfg._build_settings(path)
    got = {role: roles.model_for_role(role, s) for role in CONTRACT_CHAT_ROLES}
    assert got == {**{r: "acme/base" for r in CONTRACT_CHAT_ROLES},
                   "critic": "acme/critic", "cards": "acme/cards"}  # tolto: si ignora
    models = checkpoints.config_models(s)  # impronta dei modelli del --resume
    assert models["critic"] == "acme/critic" and models["writer"] == "acme/base"


def _get_llm_calls() -> list[tuple[str, int, ast.Call]]:
    found = []
    for path in sorted(PKG.rglob("*.py")):
        if {"graphify-out", "__pycache__"} & set(path.parts):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
            if name == "get_llm":
                found.append((str(path.relative_to(ROOT)), node.lineno, node))
    return found


def test_every_get_llm_call_in_the_package_passes_a_known_role_literal():
    calls = _get_llm_calls()
    assert len(calls) >= 5, calls  # writer, critic, filtro, schede, outline
    bad = []
    used = set()
    for where, line, node in calls:
        arg = node.args[0] if node.args else next(
            (k.value for k in node.keywords if k.arg == "role"), None)
        if where.endswith("critic_agent.py") and ast.unparse(arg) == "role":
            used |= {"critic", "judge", "council"}  # ``roles.critics``
        elif where.endswith("writer_agent.py") and ast.unparse(arg) == "role":
            used |= {"writer", "planner"}  # ``first_draft``
        elif not (isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                and arg.value in CONTRACT_CHAT_ROLES):
            bad.append(f"{where}:{line}: {ast.unparse(node)[:80]}")
        else:
            used.add(arg.value)
    assert bad == []
    assert used == CONTRACT_CHAT_ROLES  # ogni ruolo noto ha un chiamante
    # niente tier: né le fabbriche vecchie né "flash"/"pro" come ruolo
    for name in ("get_" + "flash_llm", "get_" + "pro_llm", OLD_CLASS, "get_pro_tracker"):
        assert not hasattr(llm_factory, name), name


# ============================================================================
# B. data_collection: deny in ogni richiesta; corpo uguale a quello del client di prima
# ============================================================================

@pytest.mark.real_factory
def test_every_request_denies_data_collection(monkeypatch, wire):
    """Chat con e senza thinking, recupero, continuazione, tentativi, embedding: il 100%."""
    # chat, thinking acceso e spento, effort high e max
    for kwargs in ({}, {"thinking_enabled": False}, {"reasoning_effort": "max"}):
        llm_call_with_retry(get_llm("writer", **kwargs), "p")
    # recupero: thinking acceso, risposta vuota, poi il recupero senza thinking
    wire.chat_reply = seq(chat_response(""), chat_response("recuperato"))
    assert llm_call_with_retry(get_llm("critic"), "p") == "recuperato"
    # continuazioni
    wire.chat_reply = seq(chat_response("a", "length"), chat_response("b", "length"),
                          chat_response("c"))
    assert llm_call_with_retry(get_llm("planner"), "p") == "abc"
    # tentativi dopo un guasto transitorio
    wire.chat_reply = seq(transient("503"), transient("connection"), chat_response("ok"))
    assert llm_call_with_retry(get_llm("cards", thinking_enabled=False), "p") == "ok"
    kinds = [r["extra_body"]["reasoning"] for r in wire.chat_requests]
    assert {"enabled": False} in kinds and {"effort": "high"} in kinds
    assert {"effort": "max"} in kinds
    assert len(wire.chat_requests) == 3 + 2 + 3 + 3
    _all_requests_deny(wire.chat_requests)
    for r in wire.chat_requests:
        assert r["extra_body"]["usage"] == {"include": True}
    # embedding: singolo, lotto, tentativi
    monkeypatch.setattr(cfg.settings.qdrant, "embedding_dimension", wire.dim)
    emb = get_embedding_model(embed_batch_size=2)
    emb.get_query_embedding("q")
    emb.get_text_embedding_batch(["a", "b", "c"])
    wire.embed_reply = seq(transient("429", "/embeddings"),
                           embed_response(1, wire.dim))
    emb.get_text_embedding("x")
    assert len(wire.embed_requests) == 1 + 2 + 2
    _all_requests_deny(wire.embed_requests)


PARITY = {
    "api": API,
    "embed_model": EMBED_SLUG,
    "chat": [
        {"params": {"model": SLUG, "max_tokens": 32768, "thinking_enabled": True,
                    "reasoning_effort": "high"}, "prompt": "p1", "replies": [["ok", "stop"]]},
        {"params": {"model": SLUG, "max_tokens": 16384, "thinking_enabled": True,
                    "reasoning_effort": "max"}, "prompt": "p2", "replies": [["ok", "stop"]]},
        {"params": {"model": "acme/other", "max_tokens": 2048, "thinking_enabled": False,
                    "reasoning_effort": "high"}, "prompt": "p3", "replies": [["ok", "stop"]]},
        {"params": {"model": SLUG, "max_tokens": 4096, "thinking_enabled": True,
                    "reasoning_effort": "high"}, "prompt": "p4",
         "replies": [["", "length"], ["recuperato", "stop"]]},
        {"params": {"model": SLUG, "max_tokens": 32768, "thinking_enabled": True,
                    "reasoning_effort": "max"}, "prompt": "p5",
         "replies": [["part", "length"], [" more", "length"], [" end", "stop"]]},
        {"params": {"model": SLUG, "max_tokens": 4096, "thinking_enabled": False,
                    "reasoning_effort": "high"}, "prompt": "p6",
         "replies": [["a", "length"], ["b", "stop"]]},
        {"params": {"model": SLUG, "max_tokens": 8192, "thinking_enabled": True,
                    "reasoning_effort": "high"}, "prompt": "p7",
         "replies": [["", "length"], ["x", "length"], ["y", "stop"]]},
    ],
}


def _new_bodies() -> dict:
    out = {"chat": [], "embedding": []}
    for s in PARITY["chat"]:
        llm = OpenRouterChat(role="writer", api_base=API, api_key="test-key",
                             max_continuation_attempts=2, **s["params"])
        reqs, replies = [], [list(r) for r in s["replies"]]

        def create(_reqs=reqs, _replies=replies, **r):
            _reqs.append(r)
            text, finish = _replies.pop(0)
            msg = SimpleNamespace(content=text)
            return streamed(SimpleNamespace(
                choices=[SimpleNamespace(message=msg, finish_reason=finish)], usage=None))

        llm._client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        out["chat"].append({"requests": reqs, "text": llm.complete(s["prompt"]).text})
    emb = llm_client.OpenRouterEmbedding(model_name=EMBED_SLUG, api_base=API, api_key="test-key",
                                         dimensions=4, embed_batch_size=2)

    def ecreate(**r):
        out["embedding"].append(r)
        return SimpleNamespace(data=[SimpleNamespace(embedding=[0.5] * 4) for _ in r["input"]],
                               usage=None, model=None)

    emb._client = SimpleNamespace(embeddings=SimpleNamespace(create=ecreate))
    emb.get_text_embedding_batch(["a", "b", "c"])
    emb.get_query_embedding("q")
    return json.loads(json.dumps(out, sort_keys=True))


# Corpi delle richieste del client di prima (quello chat con ``provider="openrouter"`` e
# ``OpenRouterEmbedding``) per gli scenari di ``PARITY``, registrati una volta e scritti qui.
# Tranne ``max``, che allora partiva come ``xhigh`` (DeepSeek e Mistral non lo elencano), e
# ``stream``: allora la risposta arrivava intera.
_HIGH, _MAX, _OFF = {"effort": "high"}, {"effort": "max"}, {"enabled": False}
_TRUNCATED = ("The previous answer was truncated. Continue exactly where it stopped. "
              "Do not restart, summarize, or repeat prior text.")


def _x3(content: str, max_tokens: int, reasoning: dict, model: str = SLUG) -> dict:
    return {"extra_body": {"provider": {"data_collection": "deny"}, "reasoning": reasoning,
                           "usage": {"include": True}},
            "max_tokens": max_tokens, "messages": [{"content": content, "role": "user"}],
            "model": model, "stream": True}


def _x3_cont(prompt: str, n: int, tail: str) -> str:
    return f"{prompt}\n\n--- CONTINUATION {n} ---\n{_TRUNCATED}\n\nLAST VISIBLE TEXT:\n{tail}"


def _x3_embed(texts: list[str]) -> dict:
    return {"encoding_format": "float", "extra_body": {"provider": {"data_collection": "deny"}},
            "input": texts, "model": EMBED_SLUG}


OLD_BODIES = {
    "chat": [
        {"text": "ok", "requests": [_x3("p1", 32768, _HIGH)]},
        {"text": "ok", "requests": [_x3("p2", 16384, _MAX)]},
        {"text": "ok", "requests": [_x3("p3", 2048, _OFF, model="acme/other")]},
        {"text": "recuperato", "requests": [_x3("p4", 4096, _HIGH), _x3("p4", 4096, _OFF)]},
        {"text": "part more end", "requests": [
            _x3("p5", 32768, _MAX),
            _x3(_x3_cont("p5", 1, "part"), 32768, _OFF),
            _x3(_x3_cont("p5", 2, "part more"), 32768, _OFF)]},
        {"text": "ab", "requests": [
            _x3("p6", 4096, _OFF), _x3(_x3_cont("p6", 1, "a"), 4096, _OFF)]},
        {"text": "xy", "requests": [
            _x3("p7", 8192, _HIGH), _x3("p7", 8192, _OFF),
            _x3(_x3_cont("p7", 1, "x"), 8192, _OFF)]},
    ],
    "embedding": [_x3_embed(["a", "b"]), _x3_embed(["c"]), _x3_embed(["q"])],
}


def test_request_bodies_are_those_of_the_client_before():
    """Stessi parametri e stesse risposte dei client di prima, chat ed embedding: stesse
    richieste (``OLD_BODIES``)."""
    new = _new_bodies()
    assert len(new["chat"]) == len(PARITY["chat"]) == len(OLD_BODIES["chat"])
    for i, (old, cur) in enumerate(zip(OLD_BODIES["chat"], new["chat"])):
        assert cur == old, f"scenario {i}"
    assert new["embedding"] == OLD_BODIES["embedding"]
    _all_requests_deny([r for s in new["chat"] for r in s["requests"]] + new["embedding"])


# ============================================================================
# C. Usage e costo per chiamata, con il ruolo giusto
# ============================================================================

@pytest.mark.real_factory
@pytest.mark.parametrize("role", sorted(CONTRACT_CHAT_ROLES))
def test_each_call_has_complete_usage_and_cost_with_its_role(wire, log, role):
    assert llm_call_with_retry(get_llm(role), "p") == "ok"
    (row,) = rows(log)
    assert row["schema"] == "call/1" and row["kind"] == "chat"
    assert row["role"] == role and row["stage"] == "test"
    assert row["model_requested"] == SLUG and row["model"] == SLUG
    assert row["provider"] == "DeepInfra"
    assert row["tokens"] == {"prompt": 120, "completion": 80, "reasoning": 50, "cached": 64}
    assert row["cost"] == pytest.approx(0.00042)
    assert row["finish_reason"] == "stop" and "error" not in row


@pytest.mark.real_factory
def test_recovery_continuation_and_retries_have_one_row_each(wire, log):
    wire.chat_reply = seq(transient("502"), chat_response("", "length", cost=0.001),
                          chat_response("a", "length", cost=0.002),
                          chat_response("b", cost=0.003))
    assert llm_call_with_retry(get_llm("writer"), "p") == "ab"
    got = rows(log)
    assert len(got) == len(wire.chat_requests) == 4
    assert all(r["role"] == "writer" for r in got)
    assert got[0]["error"] == "InternalServerError" and got[0]["cost"] is None
    assert got[0]["attempts"] == 1 and got[1]["attempts"] == 2
    assert got[2].get("fallback") is True and got[3].get("continuation") is True
    assert sum(r["cost"] for r in got[1:]) == pytest.approx(0.006)
    for r in got[1:]:
        assert None not in r["tokens"].values()


@pytest.mark.real_factory
def test_embedding_rows_have_the_embedding_role(monkeypatch, wire, log):
    monkeypatch.setattr(cfg.settings.qdrant, "embedding_dimension", wire.dim)
    get_embedding_model().get_text_embedding_batch(["a", "b"])
    (row,) = rows(log)
    assert row["role"] == "embedding" and row["kind"] == "embedding"
    assert row["model_requested"] == EMBED_SLUG and row["provider"] == "Google"
    assert row["cost"] == pytest.approx(0.00001) and row["tokens"]["prompt"] == 10


@pytest.mark.real_factory
def test_relevance_filter_in_a_thread_logs_its_role(isolated, wire, log):
    """Il filtro di rilevanza chiede da più thread: la riga ha il suo ruolo."""
    from paperhunter.search import screening

    wire.chat_reply = _judged
    search = search_fakes.search(*search_fakes.papers(1))
    screening.judge(search, screening.chat())
    assert (search.papers[0].status, search.papers[0].relevance) == ("relevant", "core")
    (row,) = rows(log)
    assert row["role"] == "relevance_filter"
    assert row["model_requested"] == SLUG and row["cost"] == pytest.approx(0.00042)


@pytest.mark.real_factory
def test_write_run_logs_every_request_with_role_usage_and_deny(env, monkeypatch, wire):
    """Un ``write`` della CLI con l'SDK finto: ogni richiesta (Writer, Critic) ha
    ``deny``, una riga ``call/1`` con il suo ruolo, token e costo."""
    wire.limit = 200
    wire.chat_reply = wired
    assert env.cli(monkeypatch, "--run-id", "ok", "write", "--outline", str(FIXTURE),
                   "--no-export") == 0
    _all_requests_deny(wire.chat_requests)
    got = rows(env.runs / "ok" / "calls.jsonl")
    assert len(got) == len(wire.chat_requests) > 0
    # Il Critic: l'abstract; chi corregge: ciò che manca alla prima stesura
    assert {r["role"] for r in got} == {"planner", "writer", "reviser", "critic"}
    for r in got:
        assert r["stage"] == "write" and r["model_requested"] == SLUG
        assert None not in r["tokens"].values() and r["cost"] == pytest.approx(0.00042)
        assert "error" not in r


# ============================================================================
# D. Mappa degli errori
# ============================================================================

TRANSIENT = ["connection", "timeout", "429", "500", "502", "503", "504"]


@pytest.mark.real_factory
@pytest.mark.parametrize("kind", TRANSIENT)
def test_transient_failure_is_retried_up_to_the_cap_then_llm_unavailable(wire, log, kind):
    wire.chat_reply = lambda request: transient(kind)
    llm = get_llm("critic")
    with pytest.raises(LLMUnavailable) as exc:
        llm_call_with_retry(llm, "p", max_retries=5)  # il tetto della config (2) vince
    assert isinstance(exc.value, InfraError)
    assert len(wire.chat_requests) == cfg.settings.openrouter.max_retries + 1 == 3
    assert len(wire.sleeps) == 2
    assert isinstance(exc.value.__cause__, openai.APIError)
    assert TEST_KEY not in str(exc.value)
    got = rows(log)
    assert [r["attempts"] for r in got] == [1, 2, 3] and all("error" in r for r in got)


@pytest.mark.real_factory
@pytest.mark.parametrize("requested, expected", [(0, 1), (1, 2), (None, 3)])
def test_retry_cap_is_the_minimum_of_call_and_config(wire, requested, expected):
    wire.chat_reply = lambda request: transient("503")
    with pytest.raises(LLMUnavailable):
        llm_call_with_retry(get_llm("writer"), "p", max_retries=requested)
    assert len(wire.chat_requests) == expected


@pytest.mark.real_factory
@pytest.mark.parametrize("kind", ["connection", "429", "503"])
def test_transient_failure_then_success_returns_the_text(wire, kind):
    wire.chat_reply = seq(transient(kind), chat_response("ripreso"))
    assert llm_call_with_retry(get_llm("writer"), "p") == "ripreso"
    assert len(wire.chat_requests) == 2


@pytest.mark.real_factory
@pytest.mark.parametrize("empty", ["", "   \n", None, "no_choices"])
@pytest.mark.parametrize("thinking", [False, True])
def test_empty_response_is_retried_never_returned(wire, log, empty, thinking):
    if empty == "no_choices":
        wire.chat_reply = lambda request: chat_response("x", choices=False)
    else:
        wire.chat_reply = lambda request: chat_response(empty)
    with pytest.raises(LLMUnavailable):
        llm_call_with_retry(get_llm("writer", thinking_enabled=thinking), "p")
    n = len(wire.chat_requests)
    if empty == "no_choices" or not thinking:
        assert n == 3  # stessa richiesta, fino al tetto
    else:
        assert n == 2 + 3  # due con thinking, poi il recupero senza fino al tetto
        assert [r["extra_body"]["reasoning"] for r in wire.chat_requests] == [
            {"effort": "high"}] * 2 + [{"enabled": False}] * 3
    assert len(rows(log)) == n


@pytest.mark.real_factory
def test_empty_then_text_is_returned(wire):
    wire.chat_reply = seq(chat_response(""), chat_response("testo"))
    assert llm_call_with_retry(get_llm("writer", thinking_enabled=False), "p") == "testo"
    assert len(wire.chat_requests) == 2


@pytest.mark.real_factory
@pytest.mark.parametrize("code", [400, 401, 402, 404])
def test_non_transient_api_error_is_llm_unavailable_without_retry(wire, log, code):
    wire.chat_reply = lambda request: status_error(code)
    with pytest.raises(LLMUnavailable) as exc:
        llm_call_with_retry(get_llm("planner"), "p")
    assert len(wire.chat_requests) == 1 and wire.sleeps == []
    assert str(code) in str(exc.value)
    (row,) = rows(log)
    assert row["role"] == "planner" and row["error"]


@pytest.mark.real_factory
@pytest.mark.parametrize("how", ["moderation_403", "content_filter"])
def test_refusal_is_llm_refusal_untyped_with_its_own_row(wire, log, how):
    if how == "moderation_403":  # metadati di moderazione nel corpo dell'errore
        wire.chat_reply = lambda request: status_error(
            403, metadata={"reasons": ["violence"], "flagged_input": "..."})
    else:
        wire.chat_reply = lambda request: chat_response("parziale", "content_filter")
    with pytest.raises(LLMRefusal) as exc:
        llm_call_with_retry(get_llm("critic"), "p")
    assert not isinstance(exc.value, PaperHunterError)  # non tipizzato: non ferma il comando
    assert len(wire.chat_requests) == 1 and wire.sleeps == []
    (row,) = rows(log)
    assert row["error"] == "LLMRefusal" and row["role"] == "critic"


@pytest.mark.real_factory
@pytest.mark.parametrize("kind", ["connection", "timeout", "429", "503", "no_vectors"])
def test_embedding_outage_is_embedding_error_after_the_cap(monkeypatch, wire, log, kind):
    monkeypatch.setattr(cfg.settings.qdrant, "embedding_dimension", wire.dim)
    if kind == "no_vectors":
        wire.embed_reply = lambda request: embed_response(1, wire.dim, data=False)
    else:
        wire.embed_reply = lambda request: transient(kind, "/embeddings")
    with pytest.raises(EmbeddingError):
        get_embedding_model().get_text_embedding("x")
    assert len(wire.embed_requests) == cfg.settings.openrouter.max_retries + 1
    assert [r["role"] for r in rows(log)] == ["embedding"] * len(wire.embed_requests)


@pytest.mark.real_factory
@pytest.mark.parametrize("code", [400, 401, 402, 404])
def test_embedding_api_error_is_embedding_error_at_once(monkeypatch, wire, code):
    monkeypatch.setattr(cfg.settings.qdrant, "embedding_dimension", wire.dim)
    wire.embed_reply = lambda request: status_error(code, "/embeddings")
    with pytest.raises(EmbeddingError):
        get_embedding_model().get_text_embedding("x")
    assert len(wire.embed_requests) == 1


@pytest.mark.real_factory
@pytest.mark.parametrize("size", [1024, 3071, 3073, 0])
def test_vector_of_another_length_is_embedding_error(monkeypatch, wire, size):
    monkeypatch.setattr(cfg.settings.qdrant, "embedding_dimension", 3072)
    wire.embed_reply = lambda request: embed_response(len(request["input"]), size)
    with pytest.raises(EmbeddingError):
        get_embedding_model().get_text_embedding("x")


# ============================================================================
# E. CLI con l'LLM giù → exit 3 alla prima chiamata che fallisce
# ============================================================================

def _chat_down(wire) -> None:
    wire.chat_reply = lambda request: transient("connection")


@pytest.mark.real_factory
def test_cli_write_with_the_llm_down_exits_3_at_the_first_call_and_resumes(env, monkeypatch,
                                                                           wire):
    _chat_down(wire)
    assert env.cli(monkeypatch, "--run-id", "w", "write", "--outline", str(FIXTURE),
                   "--no-export") == 3
    assert len(wire.chat_requests) == 3  # la prima stesura, con i suoi tentativi
    assert env.nodes == ["write"]
    assert env.manifest("w").starts[-1].exit_code == 3
    got = rows(env.runs / "w" / "calls.jsonl")
    assert [r["role"] for r in got] == ["planner"] * 3 and all("error" in r for r in got)
    # OpenRouter torna: il write si riprende con --resume e finisce
    wire.limit = 300
    wire.chat_reply = wired
    env.nodes.clear()
    assert env.cli(monkeypatch, "write", "--resume", "w", "--no-export") == 0
    assert env.nodes[-1] == "assemble"


@pytest.mark.real_factory
def test_cli_cards_with_the_llm_down_exits_3(monkeypatch, isolated, wire, caplog):
    index_fakes.ingested(monkeypatch, isolated / "data", 1)
    _chat_down(wire)
    with caplog.at_level(logging.ERROR):
        assert _cli(monkeypatch, "--run-id", "s", "cards") == 3
    assert len(wire.chat_requests) == 3
    assert {r["model"] for r in wire.chat_requests} == {SLUG}
    assert "LLMUnavailable" in caplog.text
    got = rows(Path(cfg.settings.output.base_dir) / "runs" / "s" / "calls.jsonl")
    assert [r["role"] for r in got] == ["cards"] * 3


@pytest.mark.real_factory
def test_cli_search_with_the_llm_down_exits_3(monkeypatch, isolated, wire, caplog):
    search_fakes.use(monkeypatch, search_fakes.Source(search_fakes.papers(3)))
    _chat_down(wire)
    with caplog.at_level(logging.ERROR):
        assert _cli(monkeypatch, "--run-id", "x", "search", "-k", "prompt injection", "-y",
                    "--no-download", "-o", str(isolated / "pdf")) == 3
    assert len(wire.chat_requests) == 3  # il primo gruppo, poi basta
    assert "LLMUnavailable" in caplog.text
    got = rows(Path(cfg.settings.output.base_dir) / "runs" / "x" / "calls.jsonl")
    assert [r["role"] for r in got] == ["relevance_filter"] * 3


# ============================================================================
# F. Ciclo write↔verify: tetto ai giri, write nuovo e --resume
# ============================================================================

class _Counter:
    def __init__(self, limit: int = 20) -> None:
        self.calls = 0
        self.limit = limit

    def tick(self) -> int:
        self.calls += 1
        if self.calls > self.limit:
            raise _Runaway(f"più di {self.limit} verify: il ciclo non si ferma")
        return self.calls


def _cap(max_iterations: int) -> int:
    return 2 * max_iterations + 2


def _verify_rejects_revised(counter, interrupt_at=None):
    """Critic finto: tutto verificato salvo REVISED, sempre rimandata con lo stesso feedback."""
    def verify(state, *, evidence):
        n = counter.tick()
        if interrupt_at is not None and n >= interrupt_at:
            raise KeyboardInterrupt
        result = _approve_all(state)
        if REVISED in result["sections"]:
            result["sections"][REVISED].update(status="needs_revision",
                                               defects=[{"said": FEEDBACK}])
            result["verification_results"][REVISED].update(passed=False, pass_rate=5 / 6,
                                                           supported=5, not_supported=1)
        return result
    return verify


def _verify_node_raises(counter, interrupt_at=None):
    def verify(state, *, evidence):
        n = counter.tick()
        if interrupt_at is not None and n >= interrupt_at:
            raise KeyboardInterrupt
        raise RuntimeError("verify rotto (non tipizzato)")
    return verify


def _critic_raises_per_section(monkeypatch, counter, interrupt_at=None):
    """Il Critic vero; ``verify_section`` solleva un errore non tipizzato per ogni sezione."""
    def verify_section(*args, **kwargs):
        raise RuntimeError("verifica della sezione rotta (non tipizzato)")

    monkeypatch.setattr(critic_agent, "verify_section", verify_section)

    def verify(state, *, evidence):
        n = counter.tick()
        if interrupt_at is not None and n >= interrupt_at:
            raise KeyboardInterrupt
        return critic_agent.verify(state, evidence=evidence)
    return verify


def _rewrites_fail(monkeypatch, llm, limit: int = 200) -> None:
    """L'LLM finto: ogni riscrittura (il prompt porta il feedback del Critic) fallisce con un
    errore non tipizzato; tetto alle chiamate."""
    real = llm.complete

    def complete(prompt, *args, **kwargs):
        if len(llm.calls) >= limit:
            raise _Runaway("troppe chiamate LLM")
        if FEEDBACK in str(prompt):
            llm.calls.append(str(prompt))
            raise RuntimeError("riscrittura fallita (non tipizzato)")
        return real(prompt, *args, **kwargs)

    monkeypatch.setattr(llm, "complete", complete)


def _scenario(name, monkeypatch, env, counter, interrupt_at=None):
    if name == "rewrites_fail":
        _rewrites_fail(monkeypatch, env.llm)
        return _verify_rejects_revised(counter, interrupt_at)
    if name == "critic_raises_per_section":
        return _critic_raises_per_section(monkeypatch, counter, interrupt_at)
    return _verify_node_raises(counter, interrupt_at)


SCENARIOS = ["rewrites_fail", "critic_raises_per_section", "verify_node_raises"]


def _max_iterations(monkeypatch, value: int) -> None:
    monkeypatch.setattr(cfg.settings.agents, "max_writer_iterations", value)


@pytest.mark.parametrize("max_iter", [2, 3])
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_new_write_that_never_progresses_stops_within_the_round_cap(env, monkeypatch, scenario,
                                                                    max_iter):
    _max_iterations(monkeypatch, max_iter)
    counter = _Counter()
    monkeypatch.setattr(pipeline, "verify", _scenario(scenario, monkeypatch, env, counter))
    code = env.cli(monkeypatch, "--run-id", "n", "write", "--outline", str(FIXTURE),
                   "--no-export")
    assert code in (0, 1)
    assert 1 <= counter.calls <= _cap(max_iter)
    assert env.nodes[-1] == "assemble"


@pytest.mark.parametrize("max_iter", [2, 3])
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_resumed_write_that_never_progresses_stops_within_the_same_cap(env, monkeypatch,
                                                                       scenario, max_iter):
    """Run fermato con Ctrl-C al secondo verify (un giro già contato), poi ``--resume`` con lo
    stesso guasto: i giri in tutto restano entro il tetto."""
    _max_iterations(monkeypatch, max_iter)
    first = _Counter()
    with monkeypatch.context() as m:
        m.setattr(pipeline, "verify", _scenario(scenario, m, env, first, interrupt_at=2))
        assert env.cli(m, "--run-id", "r", "write", "--outline", str(FIXTURE),
                       "--no-export") == 130
    assert first.calls == 2  # un giro contato, il secondo interrotto
    counter = _Counter()
    monkeypatch.setattr(pipeline, "verify", _scenario(scenario, monkeypatch, env, counter))
    env.nodes.clear()
    code = env.cli(monkeypatch, "write", "--resume", "r", "--no-export")
    assert code in (0, 1)
    assert 1 <= counter.calls
    assert 1 + counter.calls <= _cap(max_iter)
    assert env.nodes[-1] == "assemble"


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_resume_right_after_the_first_write_stops_within_the_cap(env, monkeypatch, scenario):
    _max_iterations(monkeypatch, 2)
    with monkeypatch.context() as m:
        m.setattr(pipeline, "verify", lambda state, **_kw: (_ for _ in ()).throw(KeyboardInterrupt))
        assert env.cli(m, "--run-id", "a", "write", "--outline", str(FIXTURE),
                       "--no-export") == 130
    counter = _Counter()
    monkeypatch.setattr(pipeline, "verify", _scenario(scenario, monkeypatch, env, counter))
    code = env.cli(monkeypatch, "write", "--resume", "a", "--no-export")
    assert code in (0, 1)
    assert 1 <= counter.calls <= _cap(2)


# ============================================================================
# G. Config: provider vecchi, config.yaml, chiavi vecchie
# ============================================================================

@pytest.mark.parametrize("line", ["llm_provider: deepseek\n", "llm_provider: google\n",
                                  "llm_provider: openrouter\nembedding:\n  provider: huggingface\n",
                                  "llm_provider: openrouter\nembedding:\n  provider: google\n"])
def test_legacy_provider_in_the_file_exits_2_naming_openrouter(monkeypatch, isolated, capsys,
                                                               line):
    _clear_settings_env(monkeypatch)
    called = []
    monkeypatch.setattr(main, "cmd_stats", lambda args: called.append(1) or 0)
    path = _config(isolated, provider_line=line)
    assert _cli(monkeypatch, "--config", str(path), "--run-id", "r", "stats") == 2
    assert called == []
    err = capsys.readouterr().err
    assert "ConfigError" in err and "openrouter" in err


@pytest.mark.parametrize("var, value", [("LLM_PROVIDER", "deepseek"), ("LLM_PROVIDER", "google"),
                                        ("EMBEDDING", '{"provider": "huggingface"}')])
def test_legacy_provider_in_the_environment_exits_2_naming_openrouter(monkeypatch, isolated,
                                                                      capsys, var, value):
    _clear_settings_env(monkeypatch)
    monkeypatch.setenv(var, value)
    called = []
    monkeypatch.setattr(main, "cmd_stats", lambda args: called.append(1) or 0)
    assert _cli(monkeypatch, "--config", str(_config(isolated)), "--run-id", "r", "stats") == 2
    assert called == []
    err = capsys.readouterr().err
    assert "ConfigError" in err and "openrouter" in err


def test_legacy_provider_in_the_environment_without_config_option_exits_2(tmp_path):
    """Senza ``--config``: la config di default si costruisce all'avvio, in un processo nuovo."""
    environ = {k: v for k, v in os.environ.items()
               if k.upper() not in {n.upper() for n in cfg.Settings.model_fields}}
    environ.update(LLM_PROVIDER="deepseek", PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
    code = ("import sys; sys.argv = ['paperhunter', 'stats']; "
            "import paperhunter; assert paperhunter.__file__.startswith(%r); "
            "from paperhunter.main import run; run()" % str(ROOT))
    done = subprocess.run([sys.executable, "-B", "-c", code], cwd=tmp_path, env=environ,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 2, done.stderr[-2000:]
    assert "ConfigError" in done.stderr and "openrouter" in done.stderr


def test_shipped_config_is_the_b1_profile_with_the_run_model(monkeypatch, tmp_path):
    _clear_settings_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    s = cfg._build_settings(ROOT / "config.yaml")
    assert s.llm_provider == "openrouter" and s.embedding.provider == "openrouter"
    assert {roles.model_for_role(r, s) for r in CONTRACT_CHAT_ROLES - {
        "judge", "writer", "lead_writer"}} == {SLUG}
    assert roles.model_for_role("embedding", s) == EMBED_SLUG
    assert s.qdrant.embedding_dimension == 3072
    assert s.openrouter.api_base == API


def test_old_keys_load_and_are_ignored(monkeypatch, tmp_path):
    _clear_settings_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    old = (
        "gemini:\n  flash_model: gemini-3-flash-preview\n  retry_strategy: autonomous\n"
        "deepseek:\n  flash_model: deepseek-v4-flash\n  pro_model: deepseek-v4-pro\n"
        "  thinking_enabled: false\n  max_retries: 9\n  max_output_tokens_flash: 111\n"
        "embedding:\n  provider: openrouter\n  huggingface_model: BAAI/bge-m3\n"
        "  dimension: 1024\n"
        "openrouter:\n  enabled: true\n  flash_model: google/gemini-3-flash-preview\n"
        "  pro_model: google/gemini-3.1-pro-preview\n  embedding_model: acme/old-embed\n"
        "  embedding_dimension: 1024\n"
        "summarization:\n  use_pro_for_l1: true\n  allow_flash_fallback: true\n"
        "  pro_max_retries: 6\n"
        "agents:\n  writer_model: pro\n  critic_model: pro\n  planner_model: pro\n"
        "  assembler_model: pro\n  use_cross_encoder_reranker: true\n"
        "rate_limiting:\n  gemini_rpm: 15\n  gemini_daily_limit: 1500\n"
        "google_api_key: AIza-old\ndeepseek_api_key: sk-old\n"
    )
    s = cfg._build_settings(_config(tmp_path, old))
    default = cfg.OpenRouterConfig()
    assert s.openrouter.max_retries == default.max_retries
    assert s.openrouter.thinking_enabled is default.thinking_enabled
    assert s.openrouter.max_output_tokens == default.max_output_tokens
    assert s.embedding.model == EMBED_SLUG and s.qdrant.embedding_dimension == 3072
    assert default.chat_model == DEFAULT_SLUG
    assert {roles.model_for_role(r, s) for r in CONTRACT_CHAT_ROLES} == {DEFAULT_SLUG}


def test_search_llm_provider_option_is_gone(monkeypatch, isolated, capsys):
    assert _cli(monkeypatch, "search", "-k", "x", "--llm-provider", "deepseek") == 2
    assert "--llm-provider" in capsys.readouterr().err


def test_env_example_selects_openrouter():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    values = dict(re.findall(r"^([A-Z_]+)=(.*)$", text, re.MULTILINE))
    assert values.get("LLM_PROVIDER", "openrouter") == "openrouter"
    assert "OPENROUTER_API_KEY" in values


# ============================================================================
# H. grep e dipendenze
# ============================================================================

# Composti a pezzi: questo file non deve comparire nel grep dei nomi tolti.
REMOVED_NAMES = ("google" + ".genai", "langchain_google" + "_genai", "ApiKey" + "Manager",
                 "ProAvailability" + "Tracker", "HuggingFace" + "Embedding",
                 "Qdrant" + "Store", "L1" + "Summary", "l1_" + "summaries", "Paper" + "Chunk")
REMOVED_DEPS = ("google-genai", "llama-index-llms-google-genai",
                "llama-index-embeddings-google-genai", "langchain-google-genai",
                "llama-index-embeddings-huggingface", "sentence-transformers")


def test_grep_of_removed_names_in_the_package_is_zero():
    hits = []
    for path in sorted(PKG.rglob("*")):
        if not path.is_file() or {"graphify-out", "__pycache__"} & set(path.parts):
            continue
        if path.suffix not in (".py", ".yaml", ".yml", ".md", ".txt", ".json", ".toml"):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for name in REMOVED_NAMES:
            if name in text:
                hits.append(f"{path.relative_to(ROOT)}: {name}")
    assert hits == []


def test_google_and_huggingface_dependencies_are_gone():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8").lower()
    declared = set(re.findall(r"[\"']?([a-z0-9][a-z0-9_.-]*)\s*(?:\[[^\]]*\])?\s*[<>=~!]",
                              text))
    assert not (declared & set(REMOVED_DEPS)), declared & set(REMOVED_DEPS)
    for dep in REMOVED_DEPS:
        assert re.search(rf"(^|[\"'\s]){re.escape(dep)}\s*[<>=~!\"'\n]", text) is None, dep
