"""Tetto di spesa per run, prezzi dal listino di OpenRouter e ``usage``, dagli ingressi pubblici.

Ingressi pubblici: la CLI (``main.run``), ``get_llm`` / ``get_embedding_model`` (client
OpenRouter veri con l'SDK ``openai`` finto), l'API del misuratore (``cost_meter.configure``,
``active().reserved``), ``paperhunter usage``. Nessuna rete: l'SDK è il ``Wire`` di
``test_openrouter_acceptance`` (un tetto alle richieste che solleva una ``BaseException``); il
listino si serve con un trasporto ``httpx.MockTransport`` sotto la vera ``_http_get_json``
(anch'esso con un tetto alle letture).
Le voci del listino sono copiate dalle risposte pubbliche di OpenRouter del 2026-12-21
(``GET /models`` e ``GET /embeddings/models``: ``google/gemini-embedding-2`` sta solo nella
seconda; ``GET /models/{id}/endpoints``: i provider di ogni modello, voci pubbliche per i modelli
del run, del default del codice e dell'embedding, un endpoint ai prezzi del listino per gli altri);
``acme/flat*`` sono modelli finti con il solo prezzo per richiesta, per un'aritmetica esatta del
tetto (E = 1/16, somme esatte in binario).

A. ``BudgetExhausted`` prima della richiesta che sforerebbe, mai una richiesta oltre il tetto:
   chat principale, recupero, continuazioni, tentativi, lotti di embedding; costo restituito
   al posto della stima, stima se manca;
B. CLI: exit 5 da write, cards, search, query; tetto da ``budget.commands``,
   ``budget.default_eur`` e ``--budget-eur``; config del tetto non valida → exit 2;
C. avviso all'80% una sola volta;
D. ``write --resume`` parte dalla spesa in ``calls.jsonl``, ``--budget-eur`` lo fa riprendere,
   il tetto non entra nelle impronte;
E. stima ≥ costo vero su risposte nella forma di OpenRouter ai prezzi del listino (chat con
   ragionamento, continuazioni, recupero, embedding; modelli con ``pricing.overrides``);
F. thread concorrenti non superano il tetto;
G. listino: modello assente → exit 2, listino giù → exit 3, prima di ogni richiesta; comandi
   senza spesa non lo leggono; una lettura per processo; embedding da ``/embeddings/models``;
H. ``usage``: totali per ruolo e su più run, righe senza costo, proiezione con ``--model``,
   run sconosciuto → exit 2; riga di fine comando.
"""

from __future__ import annotations

import logging
import math
import re
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from openai.types import CreateEmbeddingResponse

import paperhunter.config as cfg
from paperhunter.errors import BudgetExhausted
from paperhunter.llm import cost_meter
from paperhunter.models import RunManifest
from paperhunter.utils import call_log
from paperhunter.utils.llm_factory import get_embedding_model, get_llm
from tests import index_fakes, search_fakes
from tests.test_run_checkpoints import env  # noqa: F401  (fixture)
from tests.test_openrouter_acceptance import (  # noqa: F401  (fixture: isolated, wire)
    EMBED_SLUG,
    SLUG,
    TEST_KEY,
    _cli,
    chat_response,
    isolated,
    rows,
    status_error,
    transient,
    wire,
)
from tests.test_write_outline import FIXTURE, SECTION_TEXT
from tests.writing_fakes import answers

API = "https://openrouter.ai/api/v1"
DEFAULT_SLUG = "deepseek/deepseek-v4.1-flash"
E = 0.0625  # prezzo per richiesta dei modelli finti (esatto in binario)
FLAT_CHAT = "acme/flat-chat"
FLAT_EMBED = "acme/flat-embed"
REASONER = "acme/reasoner"  # finto: internal_reasoning > completion
_REAL_GET = cost_meter._http_get_json  # la vera GET del listino (i fake della suite la tolgono)
_REAL_HTTPX_CLIENT = httpx.Client


# ============================================================================
# Listino di OpenRouter (voci pubbliche del 2026-12-21, campi principali)
# ============================================================================

def _entry(model_id, canonical, name, pricing, context=1048576):
    return {"id": model_id, "canonical_slug": canonical, "name": name,
            "context_length": context, "architecture": {"modality": "text->text"},
            "pricing": pricing,
            "top_provider": {"context_length": context, "max_completion_tokens": None,
                             "is_moderated": False}}


PEAK = [  # fasce orarie di deepseek/deepseek-v4-pro-0813 (prezzo doppio nei giorni feriali)
    {"utc_days": ["saturday", "sunday"], "prompt": "0.00000066", "completion": "0.00000198",
     "input_cache_read": "0.000000022"},
    {"utc_days": ["monday", "tuesday", "wednesday", "thursday", "friday"], "utc_start": 0,
     "utc_end": 100, "prompt": "0.00000066", "completion": "0.00000198",
     "input_cache_read": "0.000000022"},
    {"utc_days": ["monday", "tuesday", "wednesday", "thursday", "friday"], "utc_start": 100,
     "utc_end": 400, "prompt": "0.00000132", "completion": "0.00000396",
     "input_cache_read": "0.000000044"},
]

LISTED_MODELS = [
    _entry("deepseek/deepseek-v4.1-flash-1214", "deepseek/deepseek-v4.1-flash-20261214",
           "DeepSeek: DeepSeek V4.1 Flash 1214",
           {"prompt": "0.000000034", "completion": "0.0000006",
            "input_cache_read": "0.0000000165"}),
    _entry("deepseek/deepseek-v4.1-flash", "deepseek/deepseek-v4.1-flash-20260910",
           "DeepSeek: DeepSeek V4.1 Flash",
           {"prompt": "0.00000005", "completion": "0.00000048",
            "input_cache_read": "0.000000018"}),
    _entry("openai/gpt-5", "openai/gpt-5-2025-08-07", "OpenAI: GPT-5",
           {"prompt": "0.00000125", "completion": "0.00001", "input_cache_read": "0.000000125"},
           400000),
    _entry("anthropic/claude-sonnet-4.5", "anthropic/claude-4.5-sonnet-20250929",
           "Anthropic: Claude Sonnet 4.5",
           {"prompt": "0.000003", "completion": "0.000015", "web_search": "0.01",
            "input_cache_read": "0.0000003", "input_cache_write": "0.00000375",
            "input_cache_write_1h": "0.000006"}, 1000000),
    _entry("~google/gemini-helium-latest", "~google/gemini-helium-latest",
           "Google: Gemini Helium Latest",
           {"prompt": "0.0000015", "completion": "0.0000075", "image": "0.0000015",
            "audio": "0.0000015", "input_audio_cache": "0.000000075", "web_search": "0.014",
            "internal_reasoning": "0.0000075", "input_cache_read": "0.000000075"}),
    _entry("qwen/qwen3.7-flash", "qwen/qwen3.7-flash-20261120", "Qwen: Qwen3.7 Flash",
           {"prompt": "0.00000003", "completion": "0.00000013",
            "input_cache_read": "0.000000006", "input_cache_write": "0.000000038",
            "overrides": [
                {"min_prompt_tokens": 32000, "prompt": "0.0000001", "completion": "0.0000004",
                 "input_cache_read": "0.00000002", "input_cache_write": "0.000000125"},
                {"min_prompt_tokens": 256000, "prompt": "0.0000002",
                 "completion": "0.0000008", "input_cache_read": "0.00000004",
                 "input_cache_write": "0.00000025"}]}),
    _entry("deepseek/deepseek-v4-pro-0813", "deepseek/deepseek-v4-pro-20260813",
           "DeepSeek: DeepSeek V4 Pro 0813",
           {"prompt": "0.00000066", "completion": "0.00000198",
            "input_cache_read": "0.000000022", "overrides": PEAK}),
    _entry("openrouter/auto", "openrouter/auto", "Auto Router",
           {"prompt": "-1", "completion": "-1"}, 2000000),
    _entry(FLAT_CHAT, FLAT_CHAT, "finto: solo prezzo per richiesta",
           {"prompt": "0", "completion": "0", "request": repr(E)}),
    _entry(REASONER, REASONER, "finto: ragionamento più caro dell'uscita",
           {"prompt": "0.000001", "completion": "0.000004", "internal_reasoning": "0.00001"}),
]

LISTED_EMBEDDINGS = [
    _entry("google/gemini-embedding-2", "google/gemini-embedding-2",
           "Google: Gemini Embedding 2",
           {"prompt": "0.0000002", "completion": "0", "image": "0.00000045",
            "audio": "0.0000065"}, 8192),
    _entry("cohere/embed-english-v3.0", "cohere/embed-english-v3.0",
           "Cohere: Embed English v3.0", {"prompt": "0.0000001", "completion": "0"}, 512),
    _entry(FLAT_EMBED, FLAT_EMBED, "finto: solo prezzo per richiesta",
           {"prompt": "0", "completion": "0", "request": repr(E)}),
]


def _provider(name: str, tag: str, pricing: dict) -> dict:
    return {"provider_name": name, "tag": tag, "pricing": pricing}


# Endpoint (provider) dei modelli, ``GET /models/{id}/endpoints`` (trasporto). Per i modelli del
# run, del default e dell'embedding alcune voci pubbliche del 2026-12-21 (con le più care); per gli
# altri un endpoint ai prezzi del listino.
ENDPOINTS = {
    "deepseek/deepseek-v4.1-flash-1214": [
        _provider("Relace", "relace/prime",
                  {"prompt": "0.00000002", "completion": "0.0000001",
                   "input_cache_read": "0.000000014", "discount": 0}),
        _provider("Inferact vLLM", "inferact-vllm/openrouter",
                  {"prompt": "0.000000034", "completion": "0.0000006",
                   "input_cache_read": "0.0000000165", "discount": 0}),
        _provider("Alibaba", "alibaba",
                  {"prompt": "0.0000003", "completion": "0.0000012",
                   "input_cache_read": "0.000000006", "discount": 0, "overrides": [
                       {"utc_start": 0, "utc_end": 1400, "prompt": "0.0000003",
                        "completion": "0.0000012", "input_cache_read": "0.000000006"},
                       {"utc_start": 1400, "utc_end": 0, "prompt": "0.000000165",
                        "completion": "0.00000066", "input_cache_read": "0.0000000033"}]}),
        _provider("Inferact vLLM", "inferact-vllm/fast",
                  {"prompt": "0.0000009", "completion": "0.00000365",
                   "input_cache_read": "0.000000085", "discount": 0}),
    ],
    "deepseek/deepseek-v4.1-flash": [
        _provider("Crusoe", "crusoe/fp8/fast",
                  {"prompt": "0.00000058", "completion": "0.0000024",
                   "input_cache_read": "0.000000014", "discount": 0}),
        _provider("Parasail", "parasail/fast",
                  {"prompt": "0.00000045", "completion": "0.0000018",
                   "input_cache_read": "0.000000009", "discount": 0}),
    ],
    "google/gemini-embedding-2": [
        _provider("Google", "google-vertex/us",
                  {"prompt": "0.0000002", "completion": "0", "image": "0.00000045",
                   "audio": "0.0000065", "discount": 0}),
        _provider("Google AI Studio", "google-ai-studio",
                  {"prompt": "0.0000002", "completion": "0", "image": "0.00000045",
                   "audio": "0.0000065", "discount": 0}),
    ],
}


def _endpoints_body(entry: dict) -> dict:
    model = entry["id"]
    providers = ENDPOINTS.get(model) or [_provider("Provider", "provider",
                                                   dict(entry["pricing"]))]
    return {"data": {"id": model, "name": entry["name"], "endpoints": [
        {"name": f"{p['provider_name']} | {model}", "model_id": model, **p}
        for p in providers]}}


def _body(entries) -> dict:
    return {"data": [dict(e) for e in entries], "total_count": len(entries),
            "links": {"next": None}}


def _pricing(model: str) -> dict:
    for entry in LISTED_MODELS + LISTED_EMBEDDINGS:
        if entry["id"] == model:
            return entry["pricing"]
    raise KeyError(model)


class _ListingRunaway(BaseException):
    """Più letture del listino del previsto: attraversa ogni ``except Exception``."""


class ListingServer:
    """OpenRouter finto per ``GET /models``, ``GET /embeddings/models`` e
    ``GET /models/{id}/endpoints`` (``httpx``).

    ``routes``: percorso → corpo JSON, ``(status, corpo)``, testo non JSON (``str``) o eccezione
    di ``httpx`` da sollevare. ``paths``: le letture dei due listini; ``details``: quelle degli
    endpoint; ``headers``: di tutte. Ogni lettura oltre ``limit`` (listini ed endpoint insieme)
    è una ``BaseException``.
    """

    def __init__(self, routes: dict, limit: int = 12) -> None:
        self.routes = dict(routes)
        self.limit = limit
        self.paths: list[str] = []
        self.details: list[str] = []
        self.headers: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        (self.details if path.endswith("/endpoints") else self.paths).append(path)
        self.headers.append(dict(request.headers))
        if len(self.paths) + len(self.details) > self.limit:
            raise _ListingRunaway(f"più di {self.limit} letture del listino")
        assert request.method == "GET" and request.url.host == "openrouter.ai"
        reply = self.routes.get(request.url.path)
        if reply is None:
            return httpx.Response(404, json={"error": {"message": "Not Found", "code": 404}})
        if isinstance(reply, Exception):
            raise type(reply)(str(reply), request=request)
        if isinstance(reply, str):
            return httpx.Response(200, text=reply)
        status, body = reply if isinstance(reply, tuple) else (200, reply)
        return httpx.Response(status, json=body)


def _serve(monkeypatch, models=None, embeddings=None, limit: int = 12) -> ListingServer:
    """Il listino servito per questo test (con la vera GET del misuratore e la sua cache
    vuota): ``models`` e ``embeddings`` sostituiscono le risposte di default."""
    server = ListingServer({
        "/api/v1/models": _body(LISTED_MODELS) if models is None else models,
        "/api/v1/embeddings/models": _body(LISTED_EMBEDDINGS) if embeddings is None
        else embeddings,
        **{f"/api/v1/models/{e['id']}/endpoints": _endpoints_body(e)
           for e in LISTED_MODELS + LISTED_EMBEDDINGS},
    }, limit=limit)

    class _Client(_REAL_HTTPX_CLIENT):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(server)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(cost_meter, "_http_get_json", _REAL_GET)
    monkeypatch.setattr(cost_meter, "_listings", {})  # una lettura per processo: test isolati
    monkeypatch.setattr(httpx, "Client", _Client)
    return server


@pytest.fixture
def net(monkeypatch, wire):
    """SDK finto (``wire``) e listino pubblico finto; misuratore e log chiusi alla fine."""
    monkeypatch.setattr(cfg.settings.openrouter, "api_base", API)
    wire.limit = 60
    server = _serve(monkeypatch)
    yield SimpleNamespace(wire=wire, server=server)
    cost_meter.deactivate()
    call_log.deactivate()


@pytest.fixture
def log(tmp_path):
    path = tmp_path / "calls.jsonl"
    call_log.configure("acc-run", path, default_stage="test")
    yield path
    call_log.deactivate()


def _flat(monkeypatch) -> None:
    """Chat ed embedding sui modelli finti a prezzo per richiesta E."""
    monkeypatch.setattr(cfg.settings.openrouter, "chat_model", FLAT_CHAT)
    monkeypatch.setattr(cfg.settings.openrouter, "role_models", {})
    monkeypatch.setattr(cfg.settings.embedding, "model", FLAT_EMBED)


def embed_reply(n: int, dim: int, *, prompt: int = 5, cost=E, model=EMBED_SLUG):
    return CreateEmbeddingResponse.model_validate({
        "object": "list", "model": model, "provider": "Google",
        "data": [{"object": "embedding", "index": i, "embedding": [0.01 * (i + 1)] * dim}
                 for i in range(n)],
        "usage": {"prompt_tokens": prompt, "total_tokens": prompt, "cost": cost},
    })


def _store(monkeypatch, tmp: Path, dim: int) -> None:
    index_fakes.build(monkeypatch, tmp / "data", index_fakes.two_papers(), dimension=dim)


def _papers(monkeypatch, tmp: Path, wire, papers: int = 4) -> None:
    """``cards`` ha da fare tante schede: una richiesta a paper, sempre buona."""
    index_fakes.ingested(monkeypatch, tmp / "data", papers)
    _flat_replies(wire, index_fakes.CARD)


def _runs() -> Path:
    return Path(cfg.settings.output.base_dir) / "runs"


def _manifest(run_dir: Path) -> RunManifest:
    return RunManifest.from_json((run_dir / "manifest.json").read_bytes())


def _spent(run_dir: Path) -> float:
    return math.fsum(r["cost"] or 0.0 for r in rows(run_dir / "calls.jsonl"))


def _flat_replies(wire, chat_text="ok") -> None:
    """``chat_text``: il testo di ogni risposta, o la funzione che la dà a una domanda."""
    wire.chat_reply = lambda request: chat_response(
        chat_text(request["messages"][-1]["content"]) if callable(chat_text) else chat_text,
        model=request["model"], cost=E)
    wire.embed_reply = lambda request: embed_reply(len(request["input"]), wire.dim,
                                                   model=request["model"])


# ============================================================================
# A. BudgetExhausted prima della richiesta che sforerebbe (client vero, SDK finto)
# ============================================================================

@pytest.mark.real_factory
def test_main_chat_request_beyond_the_cap_is_never_sent(monkeypatch, net, log):
    _flat(monkeypatch)
    _flat_replies(net.wire)
    cost_meter.configure("write", 3 * E)
    llm = get_llm("writer")
    for _ in range(3):
        assert llm.complete("domanda").text == "ok"
    with pytest.raises(BudgetExhausted):
        llm.complete("domanda")
    with pytest.raises(BudgetExhausted):  # e resta fermo
        llm.complete("domanda")
    assert len(net.wire.chat_requests) == 3
    assert len(rows(log)) == 3  # nessuna riga per le richieste mai fatte
    assert cost_meter.active().spent == 3 * E


@pytest.mark.real_factory
def test_recovery_request_beyond_the_cap_is_never_sent(monkeypatch, net, log):
    """Thinking che consuma l'uscita: il recupero senza thinking è una richiesta a pagamento."""
    _flat(monkeypatch)
    monkeypatch.setattr(cfg.settings.openrouter, "thinking_enabled", True)
    net.wire.chat_reply = lambda request: chat_response(
        *(("", "length") if "effort" in request["extra_body"]["reasoning"] else ("recuperato",)),
        model=FLAT_CHAT, cost=E)
    cost_meter.configure("write", 1 * E)
    with pytest.raises(BudgetExhausted):
        get_llm("writer").complete("domanda")
    assert len(net.wire.chat_requests) == 1
    # il run ha già speso E (calls.jsonl): con il tetto a 3E il recupero parte
    cost_meter.configure("write", 3 * E)
    assert get_llm("writer").complete("domanda").text == "recuperato"
    assert len(net.wire.chat_requests) == 3
    assert net.wire.chat_requests[-1]["extra_body"]["reasoning"] == {"enabled": False}


@pytest.mark.real_factory
def test_continuation_beyond_the_cap_is_never_sent(monkeypatch, net, log):
    _flat(monkeypatch)
    monkeypatch.setattr(cfg.settings.openrouter, "max_continuation_attempts", 2)
    def reply(request):
        text = request["messages"][0]["content"]
        if "CONTINUATION 1" in text:
            return chat_response(" parte due", "length", model=FLAT_CHAT, cost=E)
        if "CONTINUATION 2" in text:
            return chat_response(" fine.", model=FLAT_CHAT, cost=E)
        return chat_response("parte uno", "length", model=FLAT_CHAT, cost=E)

    net.wire.chat_reply = reply
    cost_meter.configure("write", 2 * E)
    with pytest.raises(BudgetExhausted):
        get_llm("writer").complete("domanda")
    assert len(net.wire.chat_requests) == 2  # principale + prima continuazione
    assert "CONTINUATION 1" in net.wire.chat_requests[1]["messages"][0]["content"]
    cost_meter.configure("write", 5 * E)  # 2E già spesi nel run + 3 richieste
    assert get_llm("writer").complete("domanda").text == "parte uno parte due fine."
    assert len(net.wire.chat_requests) == 5


@pytest.mark.real_factory
def test_retry_beyond_the_cap_is_never_sent_and_is_not_retried(monkeypatch, net, log):
    """Una risposta 200 senza choices (transitoria) costa; il tentativo dopo sforerebbe: exit
    del tetto, non LLMUnavailable, e nessun altro tentativo."""
    _flat(monkeypatch)
    net.wire.chat_reply = lambda request: chat_response(model=FLAT_CHAT, cost=E, choices=False)
    cost_meter.configure("write", 1 * E)
    with pytest.raises(BudgetExhausted):
        get_llm("writer").complete("domanda")
    assert len(net.wire.chat_requests) == 1
    assert cost_meter.active().spent == E


@pytest.mark.real_factory
def test_a_failed_attempt_without_response_frees_its_reservation(monkeypatch, net, log):
    _flat(monkeypatch)
    replies = iter([transient("connection"), transient("503"),
                    chat_response("ok", model=FLAT_CHAT, cost=E)])
    net.wire.chat_reply = lambda request: next(replies)
    meter = cost_meter.configure("write", 1 * E)
    assert get_llm("writer").complete("domanda").text == "ok"
    assert len(net.wire.chat_requests) == 3 and meter.spent == E and meter.reserved == 0


@pytest.mark.real_factory
@pytest.mark.parametrize("metadata", [None, {"reasons": ["violence"], "flagged_input": "..."}])
def test_a_403_frees_its_reservation(monkeypatch, net, log, metadata):
    """403 senza risposta (limite della chiave o moderazione): la prenotazione si libera."""
    _flat(monkeypatch)
    replies = iter([status_error(403, metadata=metadata),
                    chat_response("ok", model=FLAT_CHAT, cost=E)])
    net.wire.chat_reply = lambda request: next(replies)
    meter = cost_meter.configure("write", 1 * E)
    llm = get_llm("writer")
    with pytest.raises(Exception) as exc:
        llm.complete("domanda")
    assert not isinstance(exc.value, BudgetExhausted)
    assert meter.reserved == 0 and meter.spent == 0
    assert llm.complete("domanda").text == "ok"
    assert len(net.wire.chat_requests) == 2


@pytest.mark.real_factory
def test_embedding_batch_beyond_the_cap_is_never_sent(monkeypatch, net, log):
    _flat(monkeypatch)
    _flat_replies(net.wire)
    monkeypatch.setattr(cfg.settings.qdrant, "embedding_dimension", net.wire.dim)
    cost_meter.configure("ingest", 2 * E)
    emb = get_embedding_model(embed_batch_size=2)
    with pytest.raises(BudgetExhausted):
        emb.get_text_embedding_batch([f"testo {i}" for i in range(7)])  # 4 lotti
    assert [len(r["input"]) for r in net.wire.embed_requests] == [2, 2]
    assert len(rows(log)) == 2 and cost_meter.active().spent == 2 * E


@pytest.mark.real_factory
def test_returned_cost_replaces_the_estimate_and_a_missing_cost_keeps_it(monkeypatch, net, log):
    _flat(monkeypatch)
    net.wire.chat_reply = lambda request: chat_response("ok", model=FLAT_CHAT, cost=E / 4)
    meter = cost_meter.configure("write", 2 * E)
    llm = get_llm("writer")
    done = 0
    while True:
        try:
            llm.complete("domanda")
        except BudgetExhausted:
            break
        done += 1
        assert done < 20
    # spesa vera E/4 a richiesta: si va avanti finché spesa + E ≤ 2E
    assert done == 5 and meter.spent == 5 * E / 4
    net.wire.chat_requests.clear()
    net.wire.chat_reply = lambda request: chat_response("ok", model=FLAT_CHAT, cost=None)
    meter = cost_meter.configure("write", 5 * E / 4 + 2 * E)  # 5E/4 già nel run
    assert meter.spent == 5 * E / 4
    llm.complete("domanda")
    llm.complete("domanda")
    with pytest.raises(BudgetExhausted):
        llm.complete("domanda")
    assert len(net.wire.chat_requests) == 2 and meter.spent == 5 * E / 4 + 2 * E


# ============================================================================
# B. CLI: exit 5 da write, cards, search, query; tetti dalla config e --budget-eur
# ============================================================================

def _no_request_beyond(run_dir: Path, wire, cap: float) -> None:
    got = rows(run_dir / "calls.jsonl")
    assert len(got) == wire.total  # ogni richiesta fatta ha la sua riga, nessun'altra
    assert _spent(run_dir) <= cap
    assert _manifest(run_dir).starts[-1].exit_code == 5


@pytest.mark.real_factory
def test_cli_write_exits_5(env, monkeypatch, net):
    _flat(monkeypatch)
    _flat_replies(net.wire, answers(SECTION_TEXT))
    assert env.cli(monkeypatch, "--run-id", "w", "write", "--outline", str(FIXTURE),
                   "--no-export", "--budget-eur", repr(2 * E)) == 5
    assert len(net.wire.chat_requests) == 2
    _no_request_beyond(env.runs / "w", net.wire, 2 * E)


@pytest.mark.real_factory
def test_cli_cards_exits_5(monkeypatch, isolated, net):
    _flat(monkeypatch)
    _papers(monkeypatch, isolated, net.wire)
    assert _cli(monkeypatch, "--run-id", "s", "cards", "--budget-eur", repr(E)) == 5
    assert (len(net.wire.chat_requests), len(net.wire.embed_requests)) == (1, 0)
    _no_request_beyond(_runs() / "s", net.wire, E)


@pytest.mark.real_factory
def test_cli_search_exits_5(monkeypatch, isolated, net):
    search_fakes.use(monkeypatch, search_fakes.Source(search_fakes.papers(35)))  # quattro gruppi
    _flat(monkeypatch)
    _flat_replies(net.wire, search_fakes.judged)
    assert _cli(monkeypatch, "--run-id", "x", "search", "-k", "prompt injection", "-y",
                "--no-download", "-o", str(isolated / "pdf"), "--budget-eur", repr(E)) == 5
    assert len(net.wire.chat_requests) == 1
    _no_request_beyond(_runs() / "x", net.wire, E)


@pytest.mark.real_factory
@pytest.mark.parametrize("commands,default,flag,requests,code", [
    ({"cards": 2 * E}, 3 * E, None, 2, 5),              # budget.commands.cards
    ({"write": 9 * E}, 3 * E, None, 3, 5),              # nessuna voce: budget.default_eur
    ({"cards": 2 * E}, 3 * E, 1 * E, 1, 5),             # --budget-eur vince su entrambi
    ({"cards": 2 * E}, 3 * E, 4 * E, 4, 0),             # spesa == tetto: ammessa
])
def test_cli_cap_comes_from_commands_then_default_and_budget_eur_overrides(
        monkeypatch, isolated, net, commands, default, flag, requests, code):
    _flat(monkeypatch)
    _papers(monkeypatch, isolated, net.wire)
    monkeypatch.setattr(cfg.settings.budget, "commands", commands)
    monkeypatch.setattr(cfg.settings.budget, "default_eur", default)
    argv = ["--run-id", "s", "cards"] + (["--budget-eur", repr(flag)] if flag else [])
    assert _cli(monkeypatch, *argv) == code
    assert net.wire.total == requests


def _config_file(tmp: Path, budget_yaml: str) -> Path:
    out = tmp / "out"
    text = (
        "llm_provider: openrouter\n"
        f"openrouter:\n  api_base: {API}\n  chat_model: {FLAT_CHAT}\n"
        f"embedding:\n  model: {FLAT_EMBED}\n"
        "qdrant:\n  embedding_dimension: 8\n"
        f"output:\n  base_dir: {out}\n"
        f"index:\n  dir: {tmp / 'index'}\n"
        f"catalog:\n  path: {tmp / 'data' / 'catalog.sqlite'}\n"
        f"passages:\n  dir: {tmp / 'data' / 'passages'}\n"
        f"cards:\n  dir: {tmp / 'data' / 'cards'}\n"
        f"ingestion:\n  pdf_base_dir: {tmp / 'pdf'}\n"
        f"  hash_registry_path: {tmp / 'data' / 'hash_registry.json'}\n"
        f"download:\n  download_dir: {tmp / 'pdf'}\n"
        "logging:\n  log_file: ''\n"
        "survey:\n  topic: smoke detectors\n"
        + budget_yaml
    )
    path = tmp / "budget.yaml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.real_factory
def test_cli_cap_from_a_config_file(monkeypatch, isolated, net):
    """``budget:`` letto da un file di config (--config), con la costruzione vera di Settings."""
    monkeypatch.setenv("OPENROUTER_API_KEY", TEST_KEY)
    _papers(monkeypatch, isolated, net.wire)
    path = _config_file(isolated, f"budget:\n  default_eur: {9 * E}\n  commands:\n"
                                  f"    cards: {3 * E}\n    write: 1\n")
    assert _cli(monkeypatch, "--config", str(path), "--run-id", "s", "cards") == 5
    assert net.wire.total == 3
    assert _spent(isolated / "out" / "runs" / "s") == 3 * E


@pytest.mark.parametrize("budget_yaml", [
    "budget:\n  default_eur: 0\n",
    "budget:\n  default_eur: -1\n",
    "budget:\n  default_eur: uno\n",
    "budget:\n  default_eur: .inf\n",
    "budget:\n  default_eur: .nan\n",
    "budget:\n  default_eur: true\n",
    "budget:\n  commands:\n    write: 0\n",
    "budget:\n  commands:\n    write: -3\n",
    "budget:\n  commands:\n    scrivi: 2\n",
    "budget:\n  commands: [write]\n",
    "budget:\n  massimo: 3\n",
    "budget: 5\n",
])
def test_invalid_budget_config_exits_2_before_any_run(monkeypatch, isolated, budget_yaml):
    server = _serve(monkeypatch, limit=0)
    path = _config_file(isolated, budget_yaml)
    assert _cli(monkeypatch, "--config", str(path), "--run-id", "s", "cards") == 2
    assert not (isolated / "out" / "runs").exists() and server.paths == []


@pytest.mark.parametrize("value", ["0", "-0.5", "abc", "nan", "inf", ""])
def test_invalid_budget_eur_exits_2(monkeypatch, isolated, value):
    server = _serve(monkeypatch, limit=0)
    assert _cli(monkeypatch, "--run-id", "q", "query", "x", "--budget-eur", value) == 2
    assert server.paths == []


def test_budget_eur_is_accepted_by_the_spending_commands():
    from paperhunter import main

    parser = main.build_parser()
    for argv in (["write", "--outline", "o.json"], ["cards"], ["query", "x"],
                 ["search", "-k", "x"]):
        assert parser.parse_args([*argv, "--budget-eur", "2.5"]).budget_eur == 2.5


# ============================================================================
# C. Avviso all'80%, una volta
# ============================================================================

def _warnings(caplog) -> int:
    return sum(1 for r in caplog.records if r.levelno == logging.WARNING)


@pytest.mark.real_factory
def test_warning_at_80_percent_exactly_once(monkeypatch, net, log, caplog):
    _flat(monkeypatch)
    _flat_replies(net.wire)
    cost_meter.configure("write", 16 * E)  # tetto 1 €: 80% = 12,8 richieste
    llm = get_llm("writer")
    with caplog.at_level(logging.WARNING):
        for _ in range(12):
            llm.complete("domanda")
        assert _warnings(caplog) == 0  # 75%
        llm.complete("domanda")
        assert _warnings(caplog) == 1  # 81,25%
        for _ in range(3):
            llm.complete("domanda")
        with pytest.raises(BudgetExhausted):
            llm.complete("domanda")
    assert _warnings(caplog) == 1 and len(net.wire.chat_requests) == 16


@pytest.mark.real_factory
def test_cli_warns_once_when_the_run_crosses_80_percent(monkeypatch, isolated, net, caplog):
    _flat(monkeypatch)
    counts = []
    for run_id, cap in (("lo", 8 * E), ("hi", 4 * E)):  # 50% e 100% del tetto
        _papers(monkeypatch, isolated / run_id, net.wire)
        net.wire.chat_requests.clear()
        net.wire.embed_requests.clear()
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert _cli(monkeypatch, "--run-id", run_id, "cards",
                        "--budget-eur", repr(cap)) == 0
        counts.append(_warnings(caplog))
        assert net.wire.total == 4
    assert counts[1] - counts[0] == 1


# ============================================================================
# D. --resume parte dalla spesa in calls.jsonl; --budget-eur fuori dalle impronte
# ============================================================================

@pytest.mark.real_factory
def test_resume_of_a_capped_write_starts_from_the_logged_spend(env, monkeypatch, net):
    _flat(monkeypatch)
    _flat_replies(net.wire, answers(SECTION_TEXT))
    monkeypatch.setattr(cfg.settings.budget, "commands", {"write": 2 * E})
    run = env.runs / "w"
    assert env.cli(monkeypatch, "--run-id", "w", "write", "--outline", str(FIXTURE),
                   "--no-export") == 5
    assert net.wire.total == 2 and _spent(run) == 2 * E
    # senza --budget-eur: già 2E spesi su 2E, nessuna richiesta
    assert env.cli(monkeypatch, "write", "--resume", "w", "--no-export") == 5
    assert net.wire.total == 2
    # tetto 3E: una sola richiesta (la spesa del run riparte da 2E, non da 0)
    assert env.cli(monkeypatch, "write", "--resume", "w", "--no-export",
                   "--budget-eur", repr(3 * E)) == 5
    assert net.wire.total == 3 and _spent(run) == 3 * E
    # tetto alto: il run riprende e finisce, nella stessa cartella
    env.nodes.clear()
    assert env.cli(monkeypatch, "write", "--resume", "w", "--no-export",
                   "--budget-eur", "100") == 0
    assert env.nodes[-1] == "assemble"
    assert [s.exit_code for s in _manifest(run).starts] == [5, 5, 5, 0]
    assert sorted(p.name for p in env.runs.iterdir()) == ["w"]


@pytest.mark.real_factory
def test_budget_eur_does_not_enter_the_run_fingerprints(monkeypatch, isolated, net):
    _flat(monkeypatch)
    _flat_replies(net.wire)
    _store(monkeypatch, isolated, net.wire.dim)
    assert _cli(monkeypatch, "--run-id", "r", "query", "x", "--budget-eur", "1") == 0
    first = _manifest(_runs() / "r")
    assert _cli(monkeypatch, "--run-id", "r", "query", "x", "--budget-eur", "3.5") == 0
    assert _cli(monkeypatch, "--run-id", "r", "query", "x") == 0
    again = _manifest(_runs() / "r")
    assert sorted(p.name for p in _runs().iterdir()) == ["r"]  # nessun r.2
    assert len(again.starts) == 3
    assert (again.config_sha256, again.settings_sha256, again.prompts_sha256) == (
        first.config_sha256, first.settings_sha256, first.prompts_sha256)


# ============================================================================
# E. Stima ≥ costo vero, ai prezzi del listino
# ============================================================================

PRICE_KEYS = ("prompt", "completion", "request", "input_cache_read", "input_cache_write",
              "internal_reasoning")
TEMPLATE = 32  # token di template di una richiesta chat (per eccesso)
PAPER = ("Prompt injection attacks manipulate the instructions given to a large language "
         "model; indirect injections hide them in retrieved documents. ") * 100  # ~14 KB


def _rates(pricing: dict, prompt_tokens: int) -> list[dict]:
    """Prezzi base e quelli delle ``overrides`` che si applicano (fasce: tutte possibili)."""
    base = {k: float(v) for k, v in pricing.items() if k in PRICE_KEYS}
    out = [base]
    for o in pricing.get("overrides", []):
        if o.get("min_prompt_tokens", 0) > prompt_tokens:
            continue
        out.append({**base, **{k: float(v) for k, v in o.items() if k in PRICE_KEYS}})
    return out


def billed(model: str, *, prompt: int, completion: int, reasoning: int = 0,
           cache_read: int = 0, cache_write: int = 0) -> float:
    """Il costo di OpenRouter per i token dati ai prezzi del listino (il caso peggiore tra le
    fasce che si applicano)."""

    def cost(r: dict) -> float:
        p = r["prompt"]
        return ((prompt - cache_read - cache_write) * p
                + cache_read * r.get("input_cache_read", p)
                + cache_write * r.get("input_cache_write", p)
                + (completion - reasoning) * r["completion"]
                + reasoning * r.get("internal_reasoning", r["completion"])
                + r.get("request", 0.0))

    return max(cost(r) for r in _rates(_pricing(model), prompt))


def _tokens(text: str, worst: bool) -> int:
    size = len(text.encode("utf-8"))
    return (size if worst else math.ceil(size / 4)) + TEMPLATE


class Recorded:
    """Risposte nella forma di OpenRouter: token calcolati dalla richiesta, costo ai prezzi del
    listino; per ogni richiesta la stima prenotata (``active().reserved``) e il costo vero."""

    def __init__(self, steps: list[dict]) -> None:
        self.steps = list(steps)
        self.pairs: list[tuple[float, float]] = []

    def __call__(self, request):
        step = self.steps.pop(0)
        estimate = cost_meter.active().reserved
        text = "".join(m["content"] for m in request["messages"])
        prompt = _tokens(text, step.get("worst", True))
        completion = min(step["completion"], request["max_tokens"])
        reasoning = min(step.get("reasoning", 0), completion)
        cache_read = int(prompt * step.get("read", 0.0))
        cache_write = int(prompt * step.get("write", 0.0))
        cost = billed(request["model"], prompt=prompt, completion=completion,
                      reasoning=reasoning, cache_read=cache_read, cache_write=cache_write)
        self.pairs.append((estimate, cost))
        return chat_response(step.get("text", "testo"), step.get("finish", "stop"),
                             model=request["model"], prompt=prompt, completion=completion,
                             reasoning=reasoning, cached=cache_read, cost=cost)


FULL = 32768  # openrouter.max_output_tokens, il default del codice

CHAT_CASES = {
    # modello del run: risposta tipica con ragionamento, metà ingresso dalla cache
    "run-model-typical": (SLUG, [dict(worst=False, completion=7000, reasoning=5200,
                                      read=0.5)]),
    # modello del run: un token per byte, uscita quasi piena di ragionamento
    "run-model-worst": (SLUG, [dict(completion=FULL - 1, reasoning=FULL - 200)]),
    "default-model-worst": (DEFAULT_SLUG, [dict(completion=FULL - 1, reasoning=20000)]),
    # scrittura in cache al prezzo più alto dell'ingresso
    "cache-write": ("anthropic/claude-sonnet-4.5", [dict(completion=FULL - 1, write=1.0)]),
    # ragionamento al prezzo internal_reasoning
    "internal-reasoning": ("~google/gemini-helium-latest",
                           [dict(completion=FULL - 1, reasoning=FULL - 1)]),
    # modello finto con internal_reasoning più caro di completion
    "internal-reasoning-higher": (REASONER, [dict(completion=FULL - 1, reasoning=FULL - 1)]),
    # due continuazioni piene, poi la fine
    "continuations": (SLUG, [dict(text="a", finish="length", completion=FULL, reasoning=30000),
                             dict(text="b", finish="length", completion=FULL),
                             dict(text="c", completion=2000)]),
    # il ragionamento consuma tutta l'uscita: recupero senza thinking
    "recovery": (SLUG, [dict(text="", finish="length", completion=FULL, reasoning=FULL),
                        dict(text="recuperato", completion=3000)]),
}


@pytest.mark.real_factory
@pytest.mark.parametrize("case", sorted(CHAT_CASES))
def test_estimate_is_never_below_the_billed_cost_of_a_chat_request(monkeypatch, net, log,
                                                                   case):
    model, steps = CHAT_CASES[case]
    monkeypatch.setattr(cfg.settings.openrouter, "role_models", {"writer": model})
    monkeypatch.setattr(cfg.settings.openrouter, "thinking_enabled", True)
    net.wire.chat_reply = recorded = Recorded(steps)
    meter = cost_meter.configure("write", 100.0)
    get_llm("writer").complete(PAPER)
    assert len(recorded.pairs) == len(steps) == len(net.wire.chat_requests)
    for estimate, cost in recorded.pairs:
        assert estimate >= cost, (case, estimate, cost)
    assert meter.spent == pytest.approx(math.fsum(c for _, c in recorded.pairs))


OVERRIDE_CASES = {
    # fascia oltre 32.000 token d'ingresso (un articolo intero da riassumere)
    "tiered-long-prompt": ("qwen/qwen3.7-flash", PAPER * 10, False),
    # fascia oraria dei giorni feriali a prezzo doppio
    "peak-hours": ("deepseek/deepseek-v4-pro-0813", PAPER, False),
}


@pytest.mark.real_factory
@pytest.mark.parametrize("case", sorted(OVERRIDE_CASES))
def test_estimate_covers_listed_models_with_pricing_overrides(monkeypatch, net, log, case):
    """``pricing.overrides`` del listino (87 voci su 479 il 2026-12-21): il prezzo fatturato
    nella fascia vale più di quello base."""
    model, prompt, worst = OVERRIDE_CASES[case]
    monkeypatch.setattr(cfg.settings.openrouter, "role_models", {"writer": model})
    net.wire.chat_reply = recorded = Recorded([dict(worst=worst, completion=FULL - 1,
                                                    reasoning=FULL // 2)])
    cost_meter.configure("write", 100.0)
    get_llm("writer").complete(prompt)
    ((estimate, cost),) = recorded.pairs
    assert estimate >= cost, (case, estimate, cost)


@pytest.mark.real_factory
@pytest.mark.parametrize("texts", [
    [PAPER[:6000], PAPER[:2500] + " è€ ü → β 中文", "x"],
    ["的" * 2000, "🙂" * 300],
])
def test_estimate_is_never_below_the_billed_cost_of_an_embedding_batch(monkeypatch, net, log,
                                                                       texts):
    monkeypatch.setattr(cfg.settings.qdrant, "embedding_dimension", net.wire.dim)
    pairs = []

    def reply(request):
        tokens = sum(len(t.encode("utf-8")) for t in request["input"])  # un token per byte
        cost = billed(request["model"], prompt=tokens, completion=0)
        pairs.append((cost_meter.active().reserved, cost))
        return embed_reply(len(request["input"]), net.wire.dim, prompt=tokens, cost=cost)

    net.wire.embed_reply = reply
    meter = cost_meter.configure("ingest", 100.0)
    get_embedding_model().get_text_embedding_batch(texts)
    ((estimate, cost),) = pairs
    assert estimate >= cost > 0 and meter.spent == pytest.approx(cost)
    assert net.server.paths == ["/api/v1/models", "/api/v1/embeddings/models"]


# ============================================================================
# F. Thread concorrenti
# ============================================================================

@pytest.mark.real_factory
def test_concurrent_threads_never_exceed_the_cap(monkeypatch, net, log):
    _flat(monkeypatch)

    def slow(request):
        time.sleep(0.05)  # le prenotazioni restano aperte mentre gli altri thread provano
        return chat_response("ok", model=FLAT_CHAT, cost=E)

    net.wire.chat_reply = slow
    meter = cost_meter.configure("search", 3 * E)
    llm = get_llm("relevance_filter")
    barrier = threading.Barrier(24)
    outcomes: list[str] = []
    lock = threading.Lock()

    def one():
        barrier.wait()
        try:
            llm.complete("domanda", max_retries=0)
            result = "ok"
        except BudgetExhausted:
            result = "cap"
        with lock:
            outcomes.append(result)

    threads = [threading.Thread(target=one) for _ in range(24)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert len(outcomes) == 24
    assert outcomes.count("ok") == len(net.wire.chat_requests) == 3
    assert meter.spent == 3 * E and meter.reserved == 0
    assert math.fsum(r["cost"] for r in rows(log)) <= 3 * E


def test_concurrent_holds_never_reserve_past_the_cap():
    """La prenotazione è atomica: molti thread insieme su ``CostMeter.hold`` (API pubblica)
    con cambi di thread frequenti; mai più prenotazioni di quante ne stanno nel tetto, e chi non
    trova posto lo aspetta."""
    old_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for _ in range(30):
            meter = cost_meter.CostMeter(4 * E)
            barrier = threading.Barrier(32)
            held: list = []

            def grab():
                barrier.wait()
                for _ in range(3):
                    one = meter.hold(E)
                    held.append(meter.reserved)
                    one.release()

            threads = [threading.Thread(target=grab) for _ in range(32)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(20)
            assert len(held) == 96 and max(held) <= 4 * E and meter.reserved == 0
    finally:
        sys.setswitchinterval(old_interval)


# ============================================================================
# G. Listino: modello assente, listino giù, comandi senza spesa, embedding
# ============================================================================

@pytest.mark.real_factory
@pytest.mark.parametrize("command,where", [
    ("cards", "chat"), ("cards", "role"), ("query", "embedding"),
])
def test_model_missing_from_both_listings_exits_2_before_any_request(monkeypatch, isolated,
                                                                     net, command, where):
    if where == "chat":
        monkeypatch.setattr(cfg.settings.openrouter, "chat_model", "acme/not-listed")
    elif where == "role":
        monkeypatch.setattr(cfg.settings.openrouter, "role_models",
                            {"cards": "acme/not-listed"})
    else:
        monkeypatch.setattr(cfg.settings.embedding, "model", "acme/not-listed")
    _store(monkeypatch, isolated, net.wire.dim)
    _papers(monkeypatch, isolated, net.wire)
    argv = ["cards"] if command == "cards" else ["query", "prompt injection"]
    assert _cli(monkeypatch, "--run-id", "m", *argv) == 2
    assert net.wire.total == 0
    assert set(net.server.paths) == {"/api/v1/models", "/api/v1/embeddings/models"}
    assert _manifest(_runs() / "m").starts[-1].exit_code == 2


@pytest.mark.real_factory
@pytest.mark.parametrize("failure", [
    httpx.ConnectError("giù"), httpx.ReadTimeout("lento"), (503, {"error": "down"}),
    (429, {"error": "rate"}),
])
def test_listing_unreachable_exits_3_before_any_request(monkeypatch, isolated, net, failure):
    _papers(monkeypatch, isolated, net.wire)
    server = _serve(monkeypatch, models=failure)
    assert _cli(monkeypatch, "--run-id", "d", "cards") == 3
    assert net.wire.total == 0
    assert server.paths == ["/api/v1/models"] * (cfg.settings.openrouter.max_retries + 1)
    assert _manifest(_runs() / "d").starts[-1].exit_code == 3


@pytest.mark.real_factory
def test_embeddings_listing_unreachable_exits_3_before_any_request(monkeypatch, isolated,
                                                                   net):
    _store(monkeypatch, isolated, net.wire.dim)
    _serve(monkeypatch, embeddings=httpx.ConnectError("giù"))
    assert _cli(monkeypatch, "--run-id", "d", "query", "prompt injection") == 3
    assert net.wire.total == 0


@pytest.mark.real_factory
def test_the_embedding_model_is_priced_from_the_embeddings_listing(monkeypatch, isolated,
                                                                   net):
    _store(monkeypatch, isolated, net.wire.dim)
    assert EMBED_SLUG not in {e["id"] for e in LISTED_MODELS}  # come nel listino vero
    assert _cli(monkeypatch, "--run-id", "e1", "query", "prompt injection") == 0
    assert net.server.paths == ["/api/v1/models", "/api/v1/embeddings/models"]
    assert len(net.wire.embed_requests) == 1
    # lo stesso modello a 1 $ per token in /embeddings/models: la stima supera 1 €
    pricey = [dict(e, pricing={"prompt": "1", "completion": "0"}) if e["id"] == EMBED_SLUG
              else e for e in LISTED_EMBEDDINGS]
    server = _serve(monkeypatch, embeddings=_body(pricey))
    assert _cli(monkeypatch, "--run-id", "e2", "query", "un'altra domanda",
                "--budget-eur", "1") == 5
    assert len(net.wire.embed_requests) == 1 and server.paths[-1] == "/api/v1/embeddings/models"


@pytest.mark.real_factory
def test_the_listing_is_read_once_per_process(monkeypatch, isolated, net):
    _papers(monkeypatch, isolated, net.wire)
    assert _cli(monkeypatch, "--run-id", "s", "cards") == 0
    assert net.wire.total == 4
    assert net.server.paths == ["/api/v1/models", "/api/v1/embeddings/models"]
    assert all("authorization" not in h for h in net.server.headers)  # listino pubblico


@pytest.mark.real_factory
@pytest.mark.parametrize("argv", [
    ["stats"], ["index"], ["reset", "--yes"], ["checkpoint", "list"], ["usage", "u"],
    ["cards"],  # nessun paper ingerito: nessuna richiesta a pagamento
])
def test_commands_without_paid_requests_never_read_the_listing(monkeypatch, isolated, net,
                                                               argv):
    _store(monkeypatch, isolated, net.wire.dim)
    (_runs() / "u").mkdir(parents=True)
    server = _serve(monkeypatch, limit=0)  # una lettura sarebbe una BaseException
    _cli(monkeypatch, *argv)
    assert server.paths == [] and net.wire.total == 0


# ============================================================================
# H. usage e riga di fine comando
# ============================================================================

ROW = re.compile(r"^(\S+)\s+([\d,]+)\s+([\d,]+) \(([\d,]+)\)\s+([\d,]+) \(([\d,]+)\)\s+"
                 r"([\d.]+)\s+([\d,]+)\s*$")


def _table(out: str) -> dict[str, tuple]:
    found = {}
    for line in out.splitlines():
        m = ROW.match(line)
        if m:
            name, *nums = m.groups()
            ints = [int(n.replace(",", "")) for n in nums[:5]]
            found[name] = (*ints, float(nums[5]), int(nums[6].replace(",", "")))
    return found


@pytest.fixture
def two_runs(monkeypatch, isolated, net):
    """Due run fatti dalla CLI con risposte note: ``qa`` (query) e ``sb`` (cards, con una
    risposta senza costo e un tentativo fallito)."""
    _store(monkeypatch, isolated, net.wire.dim)
    index_fakes.ingested(monkeypatch, isolated / "data", 2)
    monkeypatch.setattr(cfg.settings.cards, "workers", 1)
    w = net.wire
    w.embed_reply = lambda request: embed_reply(1, w.dim, prompt=37, cost=0.000011)
    assert _cli(monkeypatch, "--run-id", "qa", "query", "prompt injection") == 0
    chats = iter([chat_response(index_fakes.CARD, prompt=5000, cached=1000, completion=700,
                                reasoning=300, cost=None),
                  transient("connection"),
                  chat_response(index_fakes.CARD, prompt=4000, cached=0, completion=600,
                                reasoning=0, cost=0.003)])
    w.chat_reply = lambda request: next(chats)
    assert _cli(monkeypatch, "--run-id", "sb", "cards") == 0
    return net


EXPECTED = {  # richieste, ingresso, in cache, uscita, ragionamento, costo $, senza costo
    "embedding": (1, 37, 0, 0, 0, 0.000011, 0),
    "cards": (3, 9000, 1000, 1300, 300, 0.003, 2),
}


@pytest.mark.real_factory
def test_usage_totals_per_role_over_several_runs(monkeypatch, two_runs, capsys):
    capsys.readouterr()
    before = sorted(p.name for p in _runs().iterdir())
    listing_reads = len(two_runs.server.paths)
    assert _cli(monkeypatch, "usage", "qa", "sb") == 0
    table = _table(capsys.readouterr().out)
    roles = {k: v for k, v in table.items() if k in EXPECTED}
    (total_name,) = set(table) - set(EXPECTED)
    for role, expected in EXPECTED.items():
        got = roles[role]
        assert got[:5] == expected[:5] and got[6] == expected[6], role
        assert got[5] == pytest.approx(expected[5], abs=1e-6), role
    total = table[total_name]
    assert total[:5] == (4, 9037, 1000, 1300, 300) and total[6] == 2
    assert total[5] == pytest.approx(0.003011, abs=1e-6)
    assert sorted(p.name for p in _runs().iterdir()) == before  # nessun run aperto
    assert len(two_runs.server.paths) == listing_reads  # senza --model nessun listino


@pytest.mark.real_factory
def test_usage_projection_uses_the_listed_prices(monkeypatch, two_runs, capsys):
    capsys.readouterr()
    assert _cli(monkeypatch, "usage", "qa", "sb", "--model", "openai/gpt-5", DEFAULT_SLUG) == 0
    out = capsys.readouterr().out
    chat_prompt, chat_completion = 5000 + 4000, 700 + 600
    for model in ("openai/gpt-5", DEFAULT_SLUG):
        p = _pricing(model)
        expected = chat_prompt * float(p["prompt"]) + chat_completion * float(p["completion"])
        m = re.search(rf"^\s*{re.escape(model)}\s+([\d.]+)\s*\$", out, re.M)
        assert m, out
        assert float(m.group(1)) == pytest.approx(expected, abs=2e-6), model


@pytest.mark.real_factory
def test_usage_projection_on_a_model_not_listed_exits_2(monkeypatch, two_runs):
    assert _cli(monkeypatch, "usage", "qa", "--model", "acme/not-listed") == 2


@pytest.mark.parametrize("ids", [["nessuno"], ["qa", "nessuno"], ["../qa"]])
@pytest.mark.real_factory
def test_usage_of_an_unknown_run_exits_2(monkeypatch, two_runs, ids):
    assert _cli(monkeypatch, "usage", *ids) == 2


@pytest.mark.real_factory
def test_end_of_command_line_with_tokens_and_spend(monkeypatch, isolated, net, caplog):
    index_fakes.ingested(monkeypatch, isolated / "data", 2)
    net.wire.chat_reply = lambda request: chat_response(
        index_fakes.CARD, prompt=1271, cached=200, completion=321, reasoning=111, cost=0.1234)
    with caplog.at_level(logging.INFO):
        assert _cli(monkeypatch, "--run-id", "end", "cards") == 0  # due paper
    lines = [r.getMessage() for r in caplog.records
             if "end" in r.getMessage() and "2,542" in r.getMessage()]
    assert len(lines) == 1, [r.getMessage() for r in caplog.records]
    assert "642" in lines[0] and "0.2468" in lines[0]
