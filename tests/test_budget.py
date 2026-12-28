"""Tetto di spesa del comando (``paperhunter.llm.cost_meter``) e consumo di token
(``paperhunter usage``).

Nessuna rete: l'SDK ``openai`` è il client finto di ``test_openrouter_acceptance`` (``Wire``, con
un tetto alle richieste che solleva una ``BaseException``) e il listino dei prezzi è
``tests.price_fakes`` (stesso tetto; embedding solo in ``/embeddings/models``, endpoint per ogni
modello). Gruppi:

A. prezzi: listino (testo, sinonimi: l'id vince, più sinonimi al massimo; listino degli
   embedding), ``pricing.overrides``, endpoint dei provider (il più caro; 404 → ConfigError,
   altri guasti → LLMUnavailable), una lettura per processo anche con i thread, la stima copre
   il provider più caro del modello del run (voci letterali);
B. misuratore: aritmetica, avviso all'80% (esatto, una volta, alla prima prenotazione di un run
   ripreso), spesa iniziale pigra e solo dello stadio del comando, righe senza costo prezzate
   dai token, riga non valida o somma che trabocca → DataError;
C. client: ``BudgetExhausted`` prima della richiesta che sforerebbe (mai fatta, mai ritentata);
   costo della risposta o stima; senza risposta: errore HTTP e connessione mai aperta liberano,
   timeout e connessione caduta tengono la stima; stima ≥ costo vero (chat con ragionamento,
   continuazioni, embedding con un token speciale per testo);
D. CLI: exit 5 da write, cards, search, query; ``--resume`` parte dalla spesa di write;
   tutti i modelli risolti prima della prima richiesta; modello assente → 2, listino o
   ``/embeddings/models`` giù → 3; run condiviso da più comandi; riga non valida → 4; i comandi
   che non spendono non leggono né listino né ``calls.jsonl``; riga di fine comando;
E. ``usage``: totali per ruolo, ripieghi locali, proiezione ai prezzi base, run sconosciuto → 2,
   ``calls.jsonl`` link → 4;
F. config ``budget:``, ``--budget-eur`` e nomi dei comandi.
"""

from __future__ import annotations

import ast
import logging
import json
import math
import os
import re
import threading
import time
from concurrent.futures import CancelledError
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest

import paperhunter.config as cfg
from paperhunter import main
from paperhunter.commands import CLI_COMMANDS
from paperhunter.errors import BudgetExhausted, ConfigError, DataError, LLMUnavailable
from paperhunter.llm import client as llm_client
from paperhunter.llm import cost_meter
from paperhunter.llm.client import OpenRouterChat, OpenRouterEmbedding
from paperhunter.runs import usage
from paperhunter.search import screening
from paperhunter.utils import call_log
from tests import index_fakes, price_fakes, search_fakes
from tests.fakes import streamed
from tests.test_run_checkpoints import env  # noqa: F401  (fixture)
from tests.test_openrouter_acceptance import (  # noqa: F401  (wire, isolated: fixture)
    API,
    EMBED_SLUG,
    SLUG,
    TEST_KEY,
    _cli,
    _Runaway,
    chat_response,
    embed_response,
    isolated,
    rows,
    status_error,
    transient,
    wire,
    wired,
)
from tests.test_write_outline import FIXTURE, SECTION_TEXT

CAP = 0.1  # tetto dei casi della CLI: la prima risposta costa CAP, la seconda richiesta sfora
ROOT = Path(__file__).resolve().parent.parent
FLAT = "acme/flat"
FLAT_EMBED = "acme/flat-embed"


@pytest.fixture
def meter_off():
    """Nessun misuratore prima e dopo il test."""
    cost_meter.deactivate()
    yield
    cost_meter.deactivate()


@pytest.fixture
def log(tmp_path, meter_off):
    path = tmp_path / "calls.jsonl"
    call_log.configure("meter-test", path, default_stage="test")
    yield path
    call_log.deactivate()


def _install(monkeypatch, chat=None, embeddings=None, providers=None) -> price_fakes.PriceWire:
    """Listino finto con i modelli configurati (il misuratore li risolve tutti alla prima
    prenotazione) più ``chat`` ed ``embeddings``."""
    base_chat, base_embeddings = price_fakes.configured(cfg.settings)
    return price_fakes.install(monkeypatch, {**base_chat, **(chat or {})},
                               {**base_embeddings, **(embeddings or {})}, providers=providers)


def _flat(monkeypatch, estimate: float) -> price_fakes.PriceWire:
    """Listino in cui ogni richiesta di ``acme/flat`` (chat) e ``acme/flat-embed`` è stimata
    ``estimate`` esatti."""
    flat = {"prompt": "0", "completion": "0", "request": repr(estimate)}
    return _install(monkeypatch, {FLAT: flat}, {FLAT_EMBED: flat})


def _chat(model: str = SLUG, **kw) -> OpenRouterChat:
    return OpenRouterChat(model=model, api_base=API, api_key=TEST_KEY, role="writer", **kw)


def _status(code: int, path: str = "/models") -> httpx.HTTPStatusError:
    request = httpx.Request("GET", API + path)
    return httpx.HTTPStatusError(str(code), request=request,
                                 response=httpx.Response(code, request=request))


class _Sdk:
    """SDK finto per un client già costruito: risposte in ordine (l'ultima si ripete)."""

    def __init__(self, *replies, limit: int = 40, delay: float = 0.0) -> None:
        self.replies = list(replies)
        self.requests: list[dict] = []
        self.limit = limit
        self.delay = delay
        self._lock = threading.Lock()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.embeddings = SimpleNamespace(create=self._create)

    def _create(self, **request):
        with self._lock:
            self.requests.append(request)
            if len(self.requests) > self.limit:
                raise _Runaway("troppe richieste all'SDK finto")
            reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if self.delay:
            time.sleep(self.delay)
        if isinstance(reply, BaseException):
            raise reply
        return streamed(reply) if "messages" in request else reply


def _holds(monkeypatch) -> list[float]:
    """Le stime chieste a ``CostMeter.hold`` (anche quelle rifiutate), in ordine."""
    seen: list[float] = []
    real = cost_meter.CostMeter.hold

    def hold(self, estimate, **kw):
        seen.append(estimate)
        if len(seen) > 100:
            raise _Runaway("troppe prenotazioni")
        return real(self, estimate, **kw)

    monkeypatch.setattr(cost_meter.CostMeter, "hold", hold)
    return seen


def _cause(exc: BaseException, cause: BaseException) -> BaseException:
    """``exc`` sollevata da ``cause``, come fa l'SDK (``raise ... from err``)."""
    exc.__cause__ = cause
    return exc


def _sdk_request() -> httpx.Request:
    return httpx.Request("POST", API + "/chat/completions")


# ============================================================================
# A. Prezzi
# ============================================================================

def test_price_takes_the_highest_input_and_output_rates_and_the_base_keeps_the_list():
    entry = {"pricing": {"prompt": "0.000001", "completion": "0.000002", "request": "0.001",
                         "input_cache_read": "0.0000001", "input_cache_write": "0.0000015",
                         "input_cache_write_1h": "0.0000018", "internal_reasoning": "0.000003",
                         "web_search": "0.01", "image": "0.5", "discount": 0.5}}
    p = cost_meter.price_from_listing("acme/m", entry, "chat")
    assert (p.prompt, p.completion, p.request) == (1.8e-6, 3e-6, 0.001)
    assert p.estimate(1000, 100) == pytest.approx(1000 * 1.8e-6 + 100 * 3e-6 + 0.001)
    base = cost_meter.base_price_from_listing("acme/m", entry, "chat")
    assert (base.prompt, base.completion, base.request) == (1e-6, 2e-6, 0.001)
    assert base.project(1000, 100, 2) == pytest.approx(1000 * 1e-6 + 100 * 2e-6 + 2 * 0.001)


# Voce pubblica di OpenRouter (2026-12-21): fasce per lunghezza del prompt.
QWEN_FLASH = {"prompt": "0.00000003", "completion": "0.00000013",
              "input_cache_read": "0.000000006", "input_cache_write": "0.000000038",
              "overrides": [
                  {"min_prompt_tokens": 32000, "prompt": "0.0000001", "completion": "0.0000004",
                   "input_cache_read": "0.00000002", "input_cache_write": "0.000000125"},
                  {"min_prompt_tokens": 256000, "prompt": "0.0000002",
                   "completion": "0.0000008", "input_cache_read": "0.00000004",
                   "input_cache_write": "0.00000025"}]}


def test_overrides_raise_each_rate_to_the_highest_tier():
    p = cost_meter.price_from_pricing("qwen/qwen3.7-flash", QWEN_FLASH, "chat")
    assert (p.prompt, p.completion) == (2.5e-7, 8e-7)  # scrittura in cache della fascia alta
    # fascia oraria che alza solo l'uscita e la richiesta
    hours = {"prompt": "0.000001", "completion": "0.000002", "overrides": [
        {"utc_days": ["monday"], "utc_start": 100, "utc_end": 400, "completion": "0.000005",
         "request": "0.002"}]}
    p = cost_meter.price_from_pricing("acme/h", hours, "chat")
    assert (p.prompt, p.completion, p.request) == (1e-6, 5e-6, 0.002)
    base = cost_meter.base_price_from_listing("acme/h", {"pricing": hours}, "chat")
    assert (base.prompt, base.completion, base.request) == (1e-6, 2e-6, 0.0)


@pytest.mark.parametrize("name,value", [
    ("prompt", "-1"), ("prompt", "abc"), ("prompt", "nan"), ("prompt", "inf"), ("prompt", None),
    ("prompt", True), ("completion", None), ("completion", "-0.5"), ("request", "x"),
    ("internal_reasoning", "-1"), ("input_cache_write_1h", "x"),
    ("overrides", "non una lista"), ("overrides", ["non un oggetto"]),
    ("overrides", [{"min_prompt_tokens": 1000, "prompt": "-1"}]),
])
def test_an_invalid_or_missing_chat_price_is_a_config_error(name, value):
    pricing = {"prompt": "0.000001", "completion": "0.000002", "request": "0"}
    if value is None:
        pricing.pop(name)
    else:
        pricing[name] = value
    with pytest.raises(ConfigError, match="acme/m"):
        cost_meter.price_from_listing("acme/m", {"pricing": pricing}, "chat")


def test_an_embedding_model_needs_only_the_input_price():
    p = cost_meter.price_from_listing("acme/e", {"pricing": {"prompt": "0.0000002"}}, "embedding")
    assert (p.prompt, p.completion, p.request) == (2e-7, 0.0, 0.0)
    with pytest.raises(ConfigError):
        cost_meter.price_from_listing("acme/e", {"pricing": {"completion": "0"}}, "embedding")
    with pytest.raises(ConfigError):
        cost_meter.price_from_listing("acme/e", {"id": "acme/e"}, "embedding")


def test_listing_and_endpoints_are_read_once_by_id_or_canonical_slug(monkeypatch):
    wire = price_fakes.install(monkeypatch, {"acme/a": price_fakes.CHAT_PRICE})
    wire.replies["/models"] = price_fakes.listing(
        {"acme/a": price_fakes.CHAT_PRICE, "acme/b": price_fakes.CHAT_PRICE},
        canonical={"acme/b": "acme/b-20261201"})
    wire.replies[price_fakes.endpoints_path("acme/b-20261201")] = price_fakes.endpoints(
        "acme/b-20261201", price_fakes.CHAT_PRICE)
    assert cost_meter.price_for("acme/a", "chat", API).prompt == 3e-7
    assert cost_meter.price_for("acme/b-20261201", "chat", API).completion == 1.2e-6
    assert cost_meter.price_for("acme/a", "chat", API + "/").model == "acme/a"
    assert wire.urls == [API + "/models", API + "/models/acme/a/endpoints",
                         API + "/models/acme/b-20261201/endpoints"]  # una lettura per processo


def _entry(model_id: str, canonical: str, **pricing) -> dict:
    return {"id": model_id, "canonical_slug": canonical, "pricing": pricing}


def test_the_exact_id_wins_over_a_canonical_slug_listed_first(monkeypatch):
    body = {"data": [
        _entry("acme/x-tee", "acme/x", prompt="0.00001", completion="0.00002"),  # prima
        _entry("acme/x", "acme/x-20261201", prompt="0.000001", completion="0.000002"),
    ]}
    cheap = {"prompt": "0.000001", "completion": "0.000002"}
    price_fakes.install(monkeypatch, price_fakes.PriceWire({
        "/models": body, price_fakes.endpoints_path("acme/x"): price_fakes.endpoints("acme/x",
                                                                                  cheap)}))
    p = cost_meter.price_for("acme/x", "chat", API)
    assert (p.prompt, p.completion) == (1e-6, 2e-6)
    b = cost_meter.base_price_for("acme/x", "chat", API)
    assert (b.prompt, b.completion) == (1e-6, 2e-6)


def test_several_entries_for_the_same_name_take_the_highest_rate_per_field(monkeypatch):
    body = {"data": [
        _entry("acme/y-a", "acme/y", prompt="0.000004", completion="0.000001"),
        _entry("acme/y-b", "acme/y", prompt="0.000001", completion="0.000006", request="0.01"),
        _entry("acme/z", "acme/z", prompt="0.000001", completion="0.000001"),
        _entry("acme/z", "acme/z", prompt="0.000003", completion="0.000001"),  # id doppio
    ]}
    low = {"prompt": "0", "completion": "0"}
    price_fakes.install(monkeypatch, price_fakes.PriceWire({
        "/models": body,
        price_fakes.endpoints_path("acme/y"): price_fakes.endpoints("acme/y", low),
        price_fakes.endpoints_path("acme/z"): price_fakes.endpoints("acme/z", low)}))
    p = cost_meter.price_for("acme/y", "chat", API)
    assert (p.prompt, p.completion, p.request) == (4e-6, 6e-6, 0.01)
    b = cost_meter.base_price_for("acme/y", "chat", API)
    assert (b.prompt, b.completion, b.request) == (4e-6, 6e-6, 0.01)
    assert cost_meter.price_for("acme/z", "chat", API).prompt == 3e-6


def test_a_model_missing_from_the_listing_is_looked_up_once_among_embeddings(monkeypatch):
    wire = price_fakes.install(monkeypatch, {SLUG: price_fakes.CHAT_PRICE},
                               {EMBED_SLUG: price_fakes.EMBED_PRICE})
    assert cost_meter.price_for(EMBED_SLUG, "embedding", API).prompt == 1.5e-7
    with pytest.raises(ConfigError, match="acme/missing"):
        cost_meter.price_for("acme/missing", "chat", API)
    assert wire.reads("/models") == 1 and wire.reads("/embeddings/models") == 1


def test_a_404_of_the_embeddings_listing_means_model_not_listed(monkeypatch):
    wire = price_fakes.install(monkeypatch, price_fakes.PriceWire({
        "/models": price_fakes.listing({SLUG: price_fakes.CHAT_PRICE}),
        "/embeddings/models": _status(404, "/embeddings/models")}))
    with pytest.raises(ConfigError, match="non è nel listino"):
        cost_meter.price_for("acme/missing", "chat", API)
    assert wire.count == 2


@pytest.mark.parametrize("failure,reads", [
    (_status(500, "/embeddings/models"), "all"), (_status(503, "/embeddings/models"), "all"),
    (httpx.ConnectError("giù"), "all"), (ValueError("corpo non JSON"), "all"),
    ({"unexpected": True}, "all"), (_status(403, "/embeddings/models"), 1),
    (_status(401, "/embeddings/models"), 1),
])
def test_a_failing_embeddings_listing_is_llm_unavailable(monkeypatch, failure, reads):
    monkeypatch.setattr(llm_client, "_sleep", lambda s: None)
    wire = price_fakes.install(monkeypatch, price_fakes.PriceWire({
        "/models": price_fakes.listing({SLUG: price_fakes.CHAT_PRICE}),
        "/embeddings/models": failure}))
    with pytest.raises(LLMUnavailable, match="Listino"):
        cost_meter.price_for(EMBED_SLUG, "embedding", API)
    expected = cfg.settings.openrouter.max_retries + 1 if reads == "all" else reads
    assert wire.reads("/embeddings/models") == expected


@pytest.mark.parametrize("failure", [
    httpx.ConnectError("giù"), httpx.ReadTimeout("lento"), _status(500), _status(503),
    _status(429), ValueError("corpo non JSON"), {"data": "non una lista"},
])
def test_listing_down_is_llm_unavailable_after_the_client_retries(monkeypatch, failure):
    sleeps: list[float] = []
    monkeypatch.setattr(llm_client, "_sleep", sleeps.append)
    wire = price_fakes.install(monkeypatch, price_fakes.PriceWire({"/models": failure}))
    with pytest.raises(LLMUnavailable, match="Listino"):
        cost_meter.price_for(SLUG, "chat", API)
    retries = cfg.settings.openrouter.max_retries
    assert wire.count == retries + 1 and len(sleeps) == retries


def test_listing_refused_is_llm_unavailable_without_retries(monkeypatch):
    monkeypatch.setattr(llm_client, "_sleep", lambda s: None)
    wire = price_fakes.install(monkeypatch, price_fakes.PriceWire({"/models": _status(404)}))
    with pytest.raises(LLMUnavailable, match="rifiutato"):
        cost_meter.price_for(SLUG, "chat", API)
    assert wire.count == 1


def test_a_transient_listing_failure_then_success_reads_the_prices(monkeypatch):
    replies = [httpx.ConnectError("giù"), price_fakes.listing({SLUG: price_fakes.CHAT_PRICE})]
    monkeypatch.setattr(llm_client, "_sleep", lambda s: None)
    wire = price_fakes.install(monkeypatch, price_fakes.wire_for({SLUG: price_fakes.CHAT_PRICE}))
    wire.replies["/models"] = lambda url: replies.pop(0)
    assert cost_meter.price_for(SLUG, "chat", API).prompt == 3e-7
    assert wire.reads("/models") == 2


def test_a_dry_run_shows_the_cheap_and_the_dear_provider(monkeypatch):
    price_fakes.install(
        monkeypatch, {"acme/a": {"prompt": "0.000001", "completion": "0.000002"}},
        {"acme/e": {"prompt": "0.000001"}}, providers={
            "acme/a": [{"prompt": "0.000001", "completion": "0.000002"},
                       {"prompt": "0.000005", "completion": "0.000008"}],
            "acme/e": [{"prompt": "0.000003"}]})
    assert main._cost("acme/a", 1_000_000, 500_000) == "tra 2.00 e 9.00 $, secondo il fornitore"
    assert main._cost("acme/e", 1_000_000, kind="embedding") == (
        "tra 1.00 e 3.00 $, secondo il fornitore")


def test_the_most_expensive_provider_and_its_overrides_set_the_price(monkeypatch):
    providers = [
        {"prompt": "0.0000001", "completion": "0.0000004", "discount": 0},
        {"prompt": "0.0000009", "completion": "0.000001", "discount": 0.5},  # sconto ignorato
        {"prompt": "0.0000002", "completion": "0.0000008", "overrides": [
            {"utc_start": 100, "utc_end": 400, "completion": "0.000003",
             "input_cache_write_1h": "0.000002"}]},
    ]
    wire = price_fakes.install(monkeypatch, {"acme/p": {"prompt": "0.0000003",
                                                        "completion": "0.0000005"}},
                               providers={"acme/p": providers})
    p = cost_meter.price_for("acme/p", "chat", API)
    assert (p.prompt, p.completion) == (2e-6, 3e-6)
    base = cost_meter.base_price_for("acme/p", "chat", API)
    assert (base.prompt, base.completion) == (3e-7, 5e-7)  # la proiezione: solo il listino
    assert wire.reads(price_fakes.endpoints_path("acme/p")) == 1


@pytest.mark.parametrize("reply,error,reads", [
    (_status(404, "/endpoints"), ConfigError, 1),
    (_status(403, "/endpoints"), LLMUnavailable, 1),
    (_status(500, "/endpoints"), LLMUnavailable, "all"),
    (httpx.ReadTimeout("lento"), LLMUnavailable, "all"),
    ({"data": {"id": "acme/q"}}, LLMUnavailable, "all"),  # senza endpoints
    ({"data": {"endpoints": ["non un oggetto"]}}, LLMUnavailable, "all"),
    ({"data": {"endpoints": [{"provider_name": "senza prezzi"}]}}, ConfigError, 1),
    ({"data": {"endpoints": [{"pricing": {"prompt": "-1", "completion": "0"}}]}},
     ConfigError, 1),
])
def test_endpoint_failures(monkeypatch, reply, error, reads):
    monkeypatch.setattr(llm_client, "_sleep", lambda s: None)
    wire = price_fakes.install(monkeypatch, {"acme/q": price_fakes.CHAT_PRICE})
    path = price_fakes.endpoints_path("acme/q")
    wire.replies[path] = reply
    with pytest.raises(error, match="acme/q|Listino"):
        cost_meter.price_for("acme/q", "chat", API)
    expected = cfg.settings.openrouter.max_retries + 1 if reads == "all" else reads
    assert wire.reads(path) == expected


def test_the_listing_is_read_once_even_from_many_threads(monkeypatch):
    def slow(body):
        def reply(url):
            time.sleep(0.05)  # gli altri thread arrivano mentre la prima lettura è in corso
            return body
        return reply

    wire = price_fakes.install(monkeypatch, {SLUG: price_fakes.CHAT_PRICE})
    for suffix in list(wire.replies):
        wire.replies[suffix] = slow(wire.replies[suffix])
    barrier = threading.Barrier(20)
    prices: list = []

    def one():
        barrier.wait()
        prices.append(cost_meter.price_for(SLUG, "chat", API))

    threads = [threading.Thread(target=one) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert len(prices) == 20
    assert wire.reads("/models") == 1 and wire.reads(price_fakes.endpoints_path(SLUG)) == 1


def test_input_token_bound_is_utf8_bytes_plus_margins():
    texts = ["abc", "è€"]  # 3 + 5 byte
    assert cost_meter.estimate_input_tokens(texts) == (
        8 + cost_meter.MARGIN_TOKENS + 2 * cost_meter.MARGIN_TOKENS_PER_TEXT)


# Il modello del run il 2026-12-21: voce di GET /models e alcuni endpoint di
# GET /models/deepseek/deepseek-v4.1-flash-1214/endpoints (letterali, tra cui il più caro).
M1214 = "deepseek/deepseek-v4.1-flash-1214"
M1214_LISTED = {"prompt": "0.000000034", "completion": "0.0000006",
                "input_cache_read": "0.0000000165"}
M1214_PROVIDERS = [
    {"prompt": "0.00000002", "completion": "0.0000001", "input_cache_read": "0.000000014",
     "discount": 0},  # Relace, relace/prime
    {"prompt": "0.0000003", "completion": "0.0000012", "input_cache_read": "0.000000006",
     "discount": 0, "overrides": [  # DeepSeek, deepseek (fasce orarie)
         {"utc_days": ["saturday", "sunday"], "prompt": "0.00000015", "completion": "0.0000006",
          "input_cache_read": "0.000000003"},
         {"utc_start": 100, "utc_end": 400,
          "utc_days": ["monday", "tuesday", "wednesday", "thursday", "friday"],
          "prompt": "0.0000003", "completion": "0.0000012", "input_cache_read": "0.000000006"}]},
    {"prompt": "0.000000585", "completion": "0.000002365", "input_cache_read": "0.000000045",
     "discount": 0},  # Morph, morph/fast
    {"prompt": "0.0000009", "completion": "0.00000365", "input_cache_read": "0.000000085",
     "discount": 0},  # Inferact vLLM, inferact-vllm/fast
]
INFERACT_FAST = (9e-7, 3.65e-6)
# Token di template e speciali di una richiesta chat, per eccesso (indipendente dal margine del
# misuratore, che qui si mette alla prova).
TEMPLATE_TOKENS = 1000
PROMPT = ("Prompt injection attacks manipulate the instructions given to a language model. "
          * 150)  # ~12 KB di testo inglese


def test_estimate_covers_a_response_billed_by_the_most_expensive_provider_of_the_run_model(
        monkeypatch, log):
    monkeypatch.setattr(cfg.settings.openrouter, "max_price_ratio", None)  # può andare a tutti
    _install(monkeypatch, {M1214: M1214_LISTED}, providers={M1214: M1214_PROVIDERS})
    meter = cost_meter.configure("write", 100.0)
    holds = _holds(monkeypatch)
    prompt = len(PROMPT.encode("utf-8")) + TEMPLATE_TOKENS  # un token per byte
    completion = 32768
    cost = prompt * INFERACT_FAST[0] + completion * INFERACT_FAST[1]
    llm = _chat(M1214, max_tokens=completion)
    llm._client = _Sdk(chat_response("testo", model=M1214, provider="Inferact vLLM",
                                     prompt=prompt, completion=completion, reasoning=30000,
                                     cached=0, cost=cost))
    llm.complete(PROMPT)
    assert holds[0] >= cost
    # al solo prezzo del listino la stima starebbe sotto il costo vero
    listed = cost_meter.price_from_pricing(M1214, M1214_LISTED, "chat")
    assert listed.estimate(cost_meter.estimate_input_tokens([PROMPT]), completion) < cost
    assert meter.spent == pytest.approx(cost)


# ============================================================================
# B. Misuratore
# ============================================================================

def test_meter_arithmetic_reserve_settle_release():
    m = cost_meter.CostMeter(1.0)
    a = m.hold(0.4)
    b = m.hold(0.6)  # 0.4 + 0.6 = tetto: ammesso
    with pytest.raises(BudgetExhausted, match="1.00 €"):
        m.hold(0.01)
    assert m.reserved == pytest.approx(1.0) and m.spent == 0
    a.settle(0.1)  # il costo vero sostituisce la stima
    a.settle(0.3)  # una seconda chiusura non conta
    assert m.spent == pytest.approx(0.1) and m.reserved == pytest.approx(0.6)
    b.settle(None)  # costo assente: resta la stima
    assert m.spent == pytest.approx(0.7) and m.reserved == 0
    c = m.hold(0.3)
    c.release()  # richiesta che non costa: liberata
    c.release()
    assert m.spent == pytest.approx(0.7) and m.reserved == 0
    with pytest.raises(BudgetExhausted):
        m.hold(0.31)
    m.hold(0.3)
    cost_meter.NO_RESERVATION.settle(5.0)
    cost_meter.NO_RESERVATION.release()  # senza misuratore: nessun effetto


def _warnings(caplog) -> int:
    return caplog.text.count("80%")


def test_warning_at_80_percent_only_once(caplog):
    m = cost_meter.CostMeter(1.0, run_id="r")
    with caplog.at_level(logging.WARNING, logger="paperhunter.cost"):
        m.hold(0.5).settle(0.5)
        assert _warnings(caplog) == 0
        m.hold(0.35).settle(0.35)
        m.hold(0.1).settle(0.1)
        m.hold(0.01).release()
    assert _warnings(caplog) == 1


def test_warning_at_exactly_80_percent(caplog):
    with caplog.at_level(logging.WARNING, logger="paperhunter.cost"):
        cost_meter.CostMeter(1.0).hold(0.7999).settle(0.7999)
        assert _warnings(caplog) == 0
        m = cost_meter.CostMeter(1.0)
        m.hold(0.8).settle(0.8)
    assert m.spent == 0.8 == cost_meter.WARN_SHARE * m.cap and _warnings(caplog) == 1


def test_warning_comes_with_the_first_reservation_not_with_the_meter(caplog):
    with caplog.at_level(logging.WARNING, logger="paperhunter.cost"):
        m = cost_meter.CostMeter(1.0, spent=0.85)
        assert _warnings(caplog) == 0  # un comando che non spende non avvisa
        with pytest.raises(BudgetExhausted):
            m.hold(0.2)  # rifiutata: l'avviso c'è lo stesso, prima di ogni chiusura
        assert _warnings(caplog) == 1
        m.hold(0.1).settle(0.1)
    assert _warnings(caplog) == 1


def _calls(run_dir: Path, *entries, stage: str = "write", model: str = SLUG) -> Path:
    """Scrive righe ``call/1`` vere (``call_log.record_call``) nel ``calls.jsonl`` del run."""
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "calls.jsonl"
    previous = call_log.active()
    call_log.configure(run_dir.name, path, default_stage=stage)
    try:
        for kind, role, prompt, cached, completion, reasoning, cost in entries:
            usage = {"prompt_tokens": prompt, "completion_tokens": completion, "cost": cost,
                     "prompt_tokens_details": {"cached_tokens": cached},
                     "completion_tokens_details": {"reasoning_tokens": reasoning}}
            call_log.record_call(kind=kind, model_requested=model, role=role, usage=usage,
                                 started=time.monotonic())
    finally:
        call_log.deactivate()
        if previous is not None:
            call_log.configure(previous.run_id, previous.path, previous.default_stage)
    return path


def test_configure_takes_the_cap_in_order_and_reads_nothing(monkeypatch, log):
    monkeypatch.setattr(cfg.settings.budget, "commands", {"write": 2.0, "cards": 6.0})
    monkeypatch.setattr(cfg.settings.budget, "default_eur", 1.0)
    reads: list = []
    monkeypatch.setattr(cost_meter, "initial_spend", lambda *a: reads.append(a) or 0.0)
    wire = price_fakes.install(monkeypatch, price_fakes.PriceWire({}, limit=0))
    assert cost_meter.configure("write").cap == 2.0
    assert cost_meter.configure("write").source == "budget.commands.write"
    assert cost_meter.configure("query").cap == 1.0
    meter = cost_meter.configure("write", 7.5)
    assert meter.source == "--budget-eur" and meter.run_id == "meter-test"
    assert reads == [] and wire.count == 0 and not meter.loaded


def test_initial_spend_counts_only_the_rows_of_the_command(monkeypatch, tmp_path, meter_off):
    _install(monkeypatch)
    run = tmp_path / "r"
    _calls(run, ("chat", "cards", 10, 0, 5, 0, 3.0), stage="cards")
    _calls(run, ("chat", "writer", 10, 0, 5, 0, 0.25), ("chat", "critic", 10, 0, 5, 0, 0.5))
    _calls(run, ("embedding", "embedding", 10, 0, None, None, 0.125), stage="query")
    call_log.configure("r", run / "calls.jsonl", default_stage="write")
    try:
        assert cost_meter.configure("write").spent == pytest.approx(0.75)
        call_log.configure("r", run / "calls.jsonl", default_stage="query")
        assert cost_meter.configure("query").spent == pytest.approx(0.125)
        call_log.configure("r", run / "calls.jsonl", default_stage="cards")
        assert cost_meter.configure("cards").spent == pytest.approx(3.0)
        call_log.deactivate()
        assert cost_meter.configure("write").spent == 0  # senza log attivo
    finally:
        call_log.deactivate()


def test_rows_without_cost_are_priced_from_their_tokens(monkeypatch, tmp_path, meter_off):
    """Riga senza costo ma con token: i token al prezzo del misuratore (il provider più caro);
    senza costo e senza token: 0 (limite noto)."""
    _install(monkeypatch, {"acme/r": {"prompt": "0.000001", "completion": "0.000002"}},
             providers={"acme/r": [{"prompt": "0.000004", "completion": "0.000008",
                                    "request": "0.001"}]})
    run = tmp_path / "r"
    path = _calls(run, ("chat", "writer", 1000, 0, 500, 0, None),
                  ("chat", "writer", 10, 0, 5, 0, 0.5), model="acme/r")
    _calls(run, ("chat", "writer", None, None, None, None, None), model="acme/r")
    assert cost_meter.initial_spend(path, "write", API) == pytest.approx(
        0.5 + 1000 * 4e-6 + 500 * 8e-6 + 0.001)


@pytest.mark.parametrize("line,number", [
    ("riga rotta", 2),
    ('{"schema": "call/1"}', 2),
    (None, 2),  # costo di tipo sbagliato
])
def test_a_row_that_is_not_call_1_is_a_data_error_with_path_and_line(tmp_path, line, number):
    path = _calls(tmp_path / "r", ("chat", "writer", 10, 0, 5, 0, 0.25))
    text = path.read_text(encoding="utf-8")
    if line is None:
        line = text.splitlines()[0].replace('"cost": 0.25', '"cost": "0.25"')
    path.write_text(text + line + "\n", encoding="utf-8")
    with pytest.raises(DataError, match=rf"calls\.jsonl, riga {number}"):
        cost_meter.initial_spend(path, "write")


def test_a_spend_that_overflows_is_a_data_error(tmp_path):
    path = _calls(tmp_path / "r", ("chat", "writer", 10, 0, 5, 0, 1e308),
                  ("chat", "writer", 10, 0, 5, 0, 1e308))
    with pytest.raises(DataError, match="riga 2.*trabocca"):
        cost_meter.initial_spend(path, "write")


def test_threads_never_push_spend_past_the_cap(monkeypatch, log):
    """Venti thread insieme, ognuno una richiesta stimata 0,3 e costata 0,25, tetto 1: le
    prenotazioni aperte contano, quindi ne partono tre e la spesa resta ≤ 1."""
    _flat(monkeypatch, 0.3)
    meter = cost_meter.configure("search", 1.0)
    llm = _chat(FLAT, thinking_enabled=False)
    sdk = _Sdk(chat_response("ok", model=FLAT, cost=0.25), delay=0.05)
    llm._client = sdk
    barrier = threading.Barrier(20)
    outcomes: list[str] = []

    def one():
        barrier.wait()
        try:
            llm.complete("domanda", max_retries=0)
            outcomes.append("ok")
        except BudgetExhausted:
            outcomes.append("tetto")

    threads = [threading.Thread(target=one) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert len(outcomes) == 20
    done = outcomes.count("ok")
    assert done == 3 and len(sdk.requests) == done
    assert meter.spent == pytest.approx(0.25 * done) and meter.spent <= 1.0
    assert meter.reserved == 0
    assert len(rows(log)) == done  # nessuna riga per le richieste mai fatte


def test_without_a_cap_nothing_stops_the_spending_and_every_euro_is_said(monkeypatch, caplog):
    _flat(monkeypatch, 0.3)
    monkeypatch.setattr(cost_meter, "_active", None)  # alla fine torna com'era
    meter = cost_meter.configure("write", math.inf)
    llm = _chat(FLAT, thinking_enabled=False)
    llm._client = _Sdk(chat_response("ok", model=FLAT, cost=0.7), limit=10)
    with caplog.at_level(logging.WARNING):
        for _ in range(7):
            llm.complete("domanda")
    assert meter.spent == pytest.approx(4.9)
    said = [one.getMessage() for one in caplog.records if one.name == "paperhunter.cost"]
    assert [re.search(r"(\d\.\d\d) €, senza tetto", one)[1] for one in said] == [
        "1.40", "2.10", "3.50", "4.20"]


@pytest.mark.parametrize("text, cap", [
    ("commands: {write: none}", math.inf), ("commands: {write: 3}", 3.0),
    ("default_eur: none\n  commands: {}", math.inf)])
def test_no_cap_in_the_config(tmp_path, text, cap):
    (tmp_path / "c.yaml").write_text(f"budget:\n  {text}\n")
    settings = cfg._build_settings(tmp_path / "c.yaml")
    assert cost_meter.cap_for("write", settings=settings)[0] == cap
    assert cost_meter.cap_for("write", 2.0, settings)[0] == 2.0  # la riga di comando vince


@pytest.mark.parametrize("text", ["commands: {write: }", "commands: {write: null}",
                                  "default_eur:"])
def test_an_empty_field_does_not_take_the_cap_away(tmp_path, text):
    (tmp_path / "c.yaml").write_text(f"budget:\n  {text}\n")
    with pytest.raises(ConfigError, match="atteso un numero di euro, o none"):
        cfg._build_settings(tmp_path / "c.yaml")


def test_who_finds_no_room_waits_for_the_others():
    """Una prenotazione che non entra solo per quelle di altri thread aspetta che si chiudano; se
    non entrerebbe comunque, o le prenotazioni sono sue, si ferma subito."""
    m = cost_meter.CostMeter(1.0)
    mine, got = m.hold(0.9), []
    with pytest.raises(BudgetExhausted):
        m.hold(0.2)  # dello stesso thread: aspetterebbe per sempre
    waiting = [threading.Thread(target=lambda: got.append(m.hold(0.4)), daemon=True)
               for _ in range(2)]
    for one in waiting:
        one.start()
    never = threading.Thread(
        target=lambda: got.append(pytest.raises(BudgetExhausted, m.hold, 1.1)), daemon=True)
    never.start()
    never.join(10)
    assert len(got) == 1 and all(one.is_alive() for one in waiting)
    mine.settle(0.1)
    for one in waiting:
        one.join(10)
    assert len(got) == 3 and m.reserved == pytest.approx(0.8) and m.spent == pytest.approx(0.1)


def test_after_a_stop_nothing_else_is_paid():
    m = cost_meter.CostMeter(1.0)
    mine, got = m.hold(0.9), []
    waiting = threading.Thread(
        target=lambda: got.append(pytest.raises(CancelledError, m.hold, 0.4)), daemon=True)
    waiting.start()
    m.stop()
    waiting.join(10)
    assert len(got) == 1
    with pytest.raises(CancelledError):
        m.hold(0.01)
    mine.settle(0.2)  # ciò che era già partito si conta
    assert (m.spent, m.reserved) == (0.2, 0)


def test_hold_and_settle_from_many_threads_keep_the_invariant():
    m = cost_meter.CostMeter(5.0)
    errors: list[BaseException] = []

    def work(seed: int):
        for i in range(200):
            try:
                r = m.hold(0.05)
            except BudgetExhausted:
                continue
            with m._lock:
                if m._spent + math.fsum(m._open.values()) > m.cap + 1e-9:
                    errors.append(AssertionError("spesa e prenotazioni oltre il tetto"))
            r.settle(0.01 * ((seed + i) % 5))

    threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert not errors and m.spent <= 5.0 and m.reserved == 0


# ============================================================================
# C. Client
# ============================================================================

def test_budget_exhausted_comes_before_the_request_that_would_cross_the_cap(monkeypatch, log):
    """Tetto 1, stima 0,3, costo 0,3: partono tre richieste; la quarta non parte, non lascia
    righe e non si ritenta (una sola prenotazione rifiutata, con i tentativi della config)."""
    _flat(monkeypatch, 0.3)
    meter = cost_meter.configure("write", 1.0)
    holds = _holds(monkeypatch)
    llm = _chat(FLAT, thinking_enabled=False)
    llm._client = sdk = _Sdk(chat_response("ok", model=FLAT, cost=0.3))
    for _ in range(3):
        llm.complete("domanda")
    with pytest.raises(BudgetExhausted, match="supererebbe il tetto"):
        llm.complete("domanda")
    assert len(sdk.requests) == 3 and len(rows(log)) == 3
    assert holds == [0.3] * 4  # la quarta è rifiutata una volta, mai ritentata
    assert meter.spent == pytest.approx(0.9)


def test_all_configured_models_are_priced_before_the_first_reservation(monkeypatch, log):
    monkeypatch.setattr(cfg.settings.openrouter, "role_models", {"critic": "acme/critic"})
    wire = _flat(monkeypatch, 0.3)
    wire.replies["/models"] = price_fakes.listing({FLAT: {"prompt": "0", "completion": "0"},
                                                   SLUG: price_fakes.CHAT_PRICE})
    cost_meter.configure("write", 1.0)
    llm = _chat(FLAT, thinking_enabled=False)
    llm._client = sdk = _Sdk(chat_response("ok", model=FLAT, cost=0.3))
    with pytest.raises(ConfigError, match="acme/critic"):
        llm.complete("domanda")  # il writer non spende: il critic configurato manca
    assert sdk.requests == []
    assert wire.reads(price_fakes.endpoints_path(SLUG)) == 1  # chat_model risolto prima


def test_a_request_never_sent_releases_its_reservation(monkeypatch, log):
    """Connessione rifiutata (``httpx.ConnectError``): la richiesta non è partita; ogni
    tentativo prenota e libera."""
    _flat(monkeypatch, 0.3)
    monkeypatch.setattr(llm_client, "_sleep", lambda s: None)
    meter = cost_meter.configure("write", 1.0)
    holds = _holds(monkeypatch)
    llm = _chat(FLAT, thinking_enabled=False)
    llm._client = sdk = _Sdk(transient("connection"))
    with pytest.raises(LLMUnavailable):
        llm.complete("domanda")
    assert len(sdk.requests) == len(holds) == llm.max_retries + 1
    assert meter.spent == 0 and meter.reserved == 0


@pytest.mark.parametrize("error", [
    status_error(400), status_error(403), status_error(404), status_error(500),
    _cause(openai.APIConnectionError(request=_sdk_request()), httpx.ConnectTimeout("x")),
    _cause(openai.APITimeoutError(request=_sdk_request()), httpx.ConnectTimeout("x")),
    _cause(openai.APIConnectionError(request=_sdk_request()), httpx.PoolTimeout("x")),
])
def test_an_http_error_or_a_connection_never_opened_costs_nothing(monkeypatch, log, error):
    _flat(monkeypatch, 0.3)
    meter = cost_meter.configure("write", 1.0)
    llm = _chat(FLAT, thinking_enabled=False)
    llm._client = _Sdk(error)
    with pytest.raises(Exception) as exc:
        llm.complete("domanda", max_retries=0)
    assert not isinstance(exc.value, BudgetExhausted)
    assert meter.spent == 0 and meter.reserved == 0


@pytest.mark.parametrize("error", [
    _cause(openai.APITimeoutError(request=_sdk_request()), httpx.ReadTimeout("lento")),
    _cause(openai.APIConnectionError(request=_sdk_request()),
           httpx.RemoteProtocolError("connessione caduta")),
    _cause(openai.APIConnectionError(request=_sdk_request()), httpx.ReadError("reset")),
    openai.APIConnectionError(request=_sdk_request()),  # causa ignota: per eccesso
    TimeoutError("timeout"),
])
def test_a_timeout_or_a_dropped_connection_keeps_the_estimate(monkeypatch, log, error):
    """La richiesta può essere partita e fatturata: resta la stima, e conta per il tetto."""
    _flat(monkeypatch, 0.3)
    monkeypatch.setattr(llm_client, "_sleep", lambda s: None)
    meter = cost_meter.configure("write", 0.7)
    llm = _chat(FLAT, thinking_enabled=False)
    llm._client = sdk = _Sdk(error)
    with pytest.raises(BudgetExhausted):  # 0,3 + 0,3 tenuti: il terzo tentativo sfora
        llm.complete("domanda")
    assert len(sdk.requests) == 2
    assert meter.spent == pytest.approx(0.6) and meter.reserved == 0


def test_an_embedding_timeout_keeps_the_estimate(monkeypatch, log):
    _flat(monkeypatch, 0.3)
    monkeypatch.setattr(llm_client, "_sleep", lambda s: None)
    meter = cost_meter.configure("ingest", 10.0)
    emb = OpenRouterEmbedding(model_name=FLAT_EMBED, api_base=API, api_key=TEST_KEY,
                              dimensions=4)
    emb._client = sdk = _Sdk(_cause(openai.APITimeoutError(request=_sdk_request()),
                                    httpx.ReadTimeout("lento")))
    with pytest.raises(Exception):
        emb.get_text_embedding_batch(["a", "b"])
    assert meter.spent == pytest.approx(0.3 * len(sdk.requests)) and len(sdk.requests) > 1


@pytest.mark.parametrize("error", [
    status_error(400),
    _cause(openai.APIConnectionError(request=_sdk_request()), httpx.ConnectError("rifiutata")),
])
def test_an_embedding_http_error_or_refused_connection_costs_nothing(monkeypatch, log, error):
    _flat(monkeypatch, 0.3)
    monkeypatch.setattr(llm_client, "_sleep", lambda s: None)
    meter = cost_meter.configure("ingest", 10.0)
    emb = OpenRouterEmbedding(model_name=FLAT_EMBED, api_base=API, api_key=TEST_KEY,
                              dimensions=4)
    emb._client = sdk = _Sdk(error)
    with pytest.raises(Exception) as exc:
        emb.get_text_embedding_batch(["a", "b"])
    assert not isinstance(exc.value, BudgetExhausted) and sdk.requests
    assert meter.spent == 0 and meter.reserved == 0


def test_a_response_without_cost_keeps_the_estimate(monkeypatch, log):
    _flat(monkeypatch, 0.3)
    meter = cost_meter.configure("write", 1.0)
    llm = _chat(FLAT, thinking_enabled=False)
    llm._client = _Sdk(chat_response("ok", model=FLAT, cost=None))
    llm.complete("domanda")
    assert meter.spent == pytest.approx(0.3)


def test_an_unusable_200_response_counts_its_cost(monkeypatch, log):
    """Una risposta 200 scartata (finish_reason error, poi ritentata) costa lo stesso."""
    _flat(monkeypatch, 0.3)
    monkeypatch.setattr(llm_client, "_sleep", lambda s: None)
    meter = cost_meter.configure("write", 2.0)
    llm = _chat(FLAT, thinking_enabled=False)
    interrupted = SimpleNamespace(  # finish_reason "error": fuori dai tipi dell'SDK
        choices=[SimpleNamespace(message=SimpleNamespace(content=""), finish_reason="error")],
        model=FLAT, provider="DeepInfra",
        usage={"prompt_tokens": 10, "completion_tokens": 3, "cost": 0.05})
    llm._client = _Sdk(interrupted, chat_response("ok", model=FLAT, cost=0.07))
    llm.complete("domanda")
    assert meter.spent == pytest.approx(0.12) and meter.reserved == 0


# Prezzi registrati (USD per token) per le prove della stima: ingresso, uscita, cache.
P_IN, P_OUT, P_CACHE_WRITE = 3e-7, 1.2e-6, 3.75e-7


def _real_cost(prompt: int, completion: int, cached_write: int = 0) -> float:
    """Il costo che OpenRouter addebita per i token di una risposta, ai prezzi del listino."""
    return (prompt - cached_write) * P_IN + cached_write * P_CACHE_WRITE + completion * P_OUT


def _recorded_prices(monkeypatch):
    _install(monkeypatch, {SLUG: {"prompt": repr(P_IN), "completion": repr(P_OUT),
                                  "input_cache_write": repr(P_CACHE_WRITE)}},
             {EMBED_SLUG: {"prompt": repr(P_IN)}})


@pytest.mark.parametrize("prompt_tokens,completion,reasoning,written_to_cache", [
    # risposta tipica: ~4 byte per token, metà dell'ingresso scritto in cache
    (len(PROMPT) // 4, 6000, 4500, len(PROMPT) // 8),
    # caso limite: un token per byte più il template, tutto scritto in cache, uscita piena
    (len(PROMPT) + TEMPLATE_TOKENS, 32768, 32000, len(PROMPT) + TEMPLATE_TOKENS),
])
def test_estimate_covers_a_chat_response_with_reasoning(monkeypatch, log, prompt_tokens,
                                                        completion, reasoning,
                                                        written_to_cache):
    _recorded_prices(monkeypatch)
    meter = cost_meter.configure("write", 100.0)
    holds = _holds(monkeypatch)
    cost = _real_cost(prompt_tokens, completion, cached_write=written_to_cache)
    llm = _chat(max_tokens=32768)
    llm._client = _Sdk(chat_response("testo", prompt=prompt_tokens, completion=completion,
                                     reasoning=reasoning, cached=0, cost=cost))
    llm.complete(PROMPT)
    assert holds[0] >= cost
    assert meter.spent == pytest.approx(cost)


def test_estimate_covers_each_continuation(monkeypatch, log):
    _recorded_prices(monkeypatch)
    meter = cost_meter.configure("write", 100.0)
    holds = _holds(monkeypatch)
    max_tokens = 2048
    costs = [_real_cost(3200, max_tokens), _real_cost(3900, max_tokens), _real_cost(4100, 700)]
    llm = _chat(max_tokens=max_tokens, max_continuation_attempts=2)
    llm._client = sdk = _Sdk(
        chat_response("prima parte", finish="length", prompt=3200, completion=max_tokens,
                      reasoning=1500, cached=0, cost=costs[0]),
        chat_response(" seconda", finish="length", prompt=3900, completion=max_tokens,
                      reasoning=0, cached=0, cost=costs[1]),
        chat_response(" fine.", prompt=4100, completion=700, reasoning=0, cached=0,
                      cost=costs[2]))
    out = llm.complete(PROMPT)
    assert out.text == "prima parte seconda fine."
    assert len(sdk.requests) == len(holds) == 3
    assert all(h >= c for h, c in zip(holds, costs))
    assert meter.spent == pytest.approx(sum(costs))


def test_estimate_covers_an_embedding_batch(monkeypatch, log):
    _recorded_prices(monkeypatch)
    meter = cost_meter.configure("ingest", 100.0)
    holds = _holds(monkeypatch)
    texts = [PROMPT[:5000], PROMPT[:300] + "è€", "x"]
    tokens = sum(len(t.encode("utf-8")) for t in texts)  # caso limite: un token per byte
    cost = tokens * P_IN
    emb = OpenRouterEmbedding(model_name=EMBED_SLUG, api_base=API, api_key=TEST_KEY,
                              dimensions=4)
    emb._client = sdk = _Sdk(embed_response(3, 4, cost=cost))
    assert len(emb.get_text_embedding_batch(texts)) == 3
    assert len(sdk.requests) == 1 and holds[0] >= cost
    assert meter.spent == pytest.approx(cost)


def test_estimate_covers_a_batch_of_many_short_texts(monkeypatch, log):
    """Duemila testi di un byte, ognuno con un token speciale: il margine per testo li copre
    (quello per richiesta, da solo, no)."""
    _recorded_prices(monkeypatch)
    cost_meter.configure("ingest", 100.0)
    holds = _holds(monkeypatch)
    texts = ["x"] * 2000
    cost = 2 * len(texts) * P_IN
    emb = OpenRouterEmbedding(model_name=EMBED_SLUG, api_base=API, api_key=TEST_KEY,
                              dimensions=4, embed_batch_size=2000)
    emb._client = sdk = _Sdk(embed_response(2000, 4, cost=cost))
    assert len(emb.get_text_embedding_batch(texts)) == 2000
    assert len(sdk.requests) == 1 and holds[0] >= cost


def test_without_a_meter_the_client_does_not_read_the_listing(monkeypatch, meter_off):
    wire = price_fakes.install(monkeypatch, price_fakes.PriceWire({}, limit=0))
    llm = _chat(thinking_enabled=False)
    llm._client = _Sdk(chat_response("ok"))
    assert llm.complete("domanda").text == "ok"
    assert wire.count == 0


# ============================================================================
# D. CLI
# ============================================================================

def _runs() -> Path:
    return Path(cfg.settings.output.base_dir) / "runs"


def _costly(wire, text="ok"):
    """Ogni risposta chat costa quanto il tetto: la richiesta dopo la prima sfora."""
    wire.chat_reply = lambda request: chat_response(text, cost=CAP)


@pytest.fixture
def one_at_a_time(monkeypatch):
    """Una richiesta per volta: due insieme partono tutte e due, se le stime ci stanno, e qui ognuna
    costa più della sua."""
    monkeypatch.setattr(cfg.settings.cards, "workers", 1)
    monkeypatch.setattr(screening, "_WORKERS", 1)


def _no_requests_beyond_the_cap(wire, run_dir: Path) -> None:
    got = rows(run_dir / "calls.jsonl")
    assert len(got) == wire.total  # ogni richiesta fatta ha la sua riga, nessun'altra
    assert math.fsum(r["cost"] or 0 for r in got) <= CAP + 1e-12


def _store(monkeypatch, tmp: Path, dim: int) -> None:
    index_fakes.build(monkeypatch, tmp / "data", index_fakes.two_papers(), dimension=dim)
    index_fakes.ingested(monkeypatch, tmp / "data", 2)


@pytest.mark.real_factory
def test_cli_write_exits_5_then_resume_starts_from_the_spend_and_budget_eur_continues(
        env, monkeypatch, wire, caplog):
    # Tetto di write dalla config (per tutto il run: le impronte non cambiano tra gli avvii).
    monkeypatch.setattr(cfg.settings.budget, "commands", {"write": CAP})
    _costly(wire, SECTION_TEXT)
    with caplog.at_level(logging.ERROR):
        assert env.cli(monkeypatch, "--run-id", "w", "write", "--outline", str(FIXTURE),
                       "--no-export") == 5
    assert "BudgetExhausted" in caplog.text and "write --resume w" in caplog.text
    assert len(wire.chat_requests) == 1 and env.nodes == ["write"]
    _no_requests_beyond_the_cap(wire, env.runs / "w")
    # --resume senza --budget-eur: la spesa di write già in calls.jsonl conta, nessuna richiesta
    assert env.cli(monkeypatch, "write", "--resume", "w", "--no-export") == 5
    assert wire.total == 1
    # --budget-eur non entra nelle impronte: lo stesso run si riapre e finisce
    wire.limit = 300
    wire.chat_reply = wired
    env.nodes.clear()
    assert env.cli(monkeypatch, "write", "--resume", "w", "--no-export",
                   "--budget-eur", "50") == 0
    assert env.nodes[-1] == "assemble" and wire.total > 1
    assert [s.exit_code for s in env.manifest("w").starts] == [5, 5, 0]
    assert not (env.runs / "w.2").exists()
    assert env.manifest("w").starts[-1].command[-2:] == ["--budget-eur", "50"]


@pytest.mark.real_factory
def test_a_write_without_checkpoints_is_not_told_to_resume(env, monkeypatch, wire, caplog):
    monkeypatch.setattr(cfg.settings.budget, "commands", {"write": CAP})
    _costly(wire, SECTION_TEXT)
    with caplog.at_level(logging.ERROR):
        assert env.cli(monkeypatch, "--run-id", "w", "write", "--outline", str(FIXTURE),
                       "--no-export", "--no-checkpoint") == 5
    assert "rilancia con --budget-eur" in caplog.text and "--resume" not in caplog.text


@pytest.mark.real_factory
@pytest.mark.usefixtures("one_at_a_time")
def test_cli_cards_exits_5(monkeypatch, isolated, wire, caplog):
    _store(monkeypatch, isolated, wire.dim)
    _costly(wire)
    with caplog.at_level(logging.ERROR):
        assert _cli(monkeypatch, "--run-id", "s", "cards", "--budget-eur", str(CAP)) == 5
    assert "BudgetExhausted" in caplog.text
    assert len(wire.chat_requests) == 1 and wire.embed_requests == []
    _no_requests_beyond_the_cap(wire, _runs() / "s")


@pytest.mark.real_factory
def test_cli_cards_without_a_cap_goes_to_the_end(monkeypatch, isolated, wire, capsys):
    _store(monkeypatch, isolated, wire.dim)
    monkeypatch.setattr(cfg.settings.budget, "commands", {"cards": CAP})
    _costly(wire)
    assert _cli(monkeypatch, "--run-id", "s", "cards", "--budget-eur", "none") == 4  # risponde male
    assert len(wire.chat_requests) == 6  # due documenti, coi loro ritentativi
    shown = " ".join(capsys.readouterr().err.split())
    assert "senza tetto (--budget-eur)" in shown


@pytest.mark.real_factory
@pytest.mark.usefixtures("one_at_a_time")
def test_cli_cards_uses_the_configured_command_cap(monkeypatch, isolated, wire):
    _store(monkeypatch, isolated, wire.dim)
    monkeypatch.setattr(cfg.settings.budget, "commands", {"cards": CAP})
    _costly(wire)
    assert _cli(monkeypatch, "--run-id", "s", "cards") == 5
    assert len(wire.chat_requests) == 1


@pytest.mark.real_factory
@pytest.mark.usefixtures("one_at_a_time")
def test_cli_search_exits_5(monkeypatch, isolated, wire, caplog):
    search_fakes.use(monkeypatch, search_fakes.Source(search_fakes.papers(35)))  # quattro gruppi
    _costly(wire, '{"papers": []}')
    with caplog.at_level(logging.ERROR):
        assert _cli(monkeypatch, "--run-id", "x", "search", "-k", "prompt injection", "-y",
                    "--no-download", "-o", str(isolated / "pdf"),
                    "--budget-eur", str(CAP)) == 5
    assert "BudgetExhausted" in caplog.text
    assert len(wire.chat_requests) == 1
    _no_requests_beyond_the_cap(wire, _runs() / "x")


@pytest.mark.real_factory
def test_cli_query_exits_5(monkeypatch, isolated, wire, caplog):
    _store(monkeypatch, isolated, wire.dim)
    # La prima domanda costa il tetto: la seconda, nello stesso run, non parte.
    wire.embed_reply = lambda request: embed_response(len(request["input"]), wire.dim, cost=CAP)
    assert _cli(monkeypatch, "--run-id", "q", "query", "prima", "--budget-eur", str(CAP)) == 0
    with caplog.at_level(logging.ERROR):
        assert _cli(monkeypatch, "--run-id", "q", "query", "seconda",
                    "--budget-eur", str(CAP)) == 5
    assert "BudgetExhausted" in caplog.text
    assert len(wire.embed_requests) == 1 and wire.chat_requests == []
    _no_requests_beyond_the_cap(wire, _runs() / "q")


@pytest.mark.real_factory
@pytest.mark.parametrize("missing", ["chat", "embedding", "role"])
def test_cli_a_configured_model_missing_exits_2_before_any_request(monkeypatch, isolated,
                                                                  wire, caplog, missing):
    """Anche il modello che il comando userebbe dopo (l'embedding di index, il critic):
    nessuna richiesta a pagamento prima di accorgersene."""
    _store(monkeypatch, isolated, wire.dim)
    chat = {SLUG: price_fakes.CHAT_PRICE}
    embeddings = {EMBED_SLUG: price_fakes.EMBED_PRICE}
    if missing == "chat":
        chat = {"acme/other": price_fakes.CHAT_PRICE}
    elif missing == "embedding":
        embeddings = {}
    else:
        monkeypatch.setattr(cfg.settings.openrouter, "role_models", {"critic": "acme/typo"})
    price_fakes.install(monkeypatch, chat, embeddings)
    with caplog.at_level(logging.ERROR):
        assert _cli(monkeypatch, "--run-id", "s", "cards") == 2
    assert "ConfigError" in caplog.text and "non è nel listino" in caplog.text
    assert wire.total == 0


@pytest.mark.real_factory
def test_cli_endpoints_404_exits_2_before_any_request(monkeypatch, isolated, wire, caplog):
    _store(monkeypatch, isolated, wire.dim)
    wire.prices.replies[price_fakes.endpoints_path(SLUG)] = _status(404, "/endpoints")
    with caplog.at_level(logging.ERROR):
        assert _cli(monkeypatch, "--run-id", "s", "cards") == 2
    assert "non ha endpoint" in caplog.text and wire.total == 0


@pytest.mark.real_factory
def test_cli_listing_down_exits_3_before_any_request(monkeypatch, isolated, wire, caplog):
    _store(monkeypatch, isolated, wire.dim)
    prices = price_fakes.install(monkeypatch, price_fakes.PriceWire(
        {"/models": httpx.ConnectError("listino giù")}))
    with caplog.at_level(logging.ERROR):
        assert _cli(monkeypatch, "--run-id", "s", "cards") == 3
    assert "LLMUnavailable" in caplog.text and "Listino" in caplog.text
    assert wire.total == 0 and prices.count == cfg.settings.openrouter.max_retries + 1


@pytest.mark.real_factory
@pytest.mark.parametrize("failure,code", [
    (_status(500, "/embeddings/models"), 3), (_status(503, "/embeddings/models"), 3),
    (_status(403, "/embeddings/models"), 3), ("non JSON", 3),
    (_status(404, "/embeddings/models"), 2),
])
def test_cli_embeddings_listing_failures(monkeypatch, isolated, wire, failure, code):
    _store(monkeypatch, isolated, wire.dim)
    wire.prices.replies["/embeddings/models"] = (ValueError(failure) if failure == "non JSON"
                                                 else failure)
    assert _cli(monkeypatch, "--run-id", "q", "query", "prompt injection") == code
    assert wire.total == 0


@pytest.mark.real_factory
def test_cli_a_shared_run_counts_only_the_spend_of_each_command(monkeypatch, isolated, wire,
                                                               caplog):
    """Lo stesso ``--run-id`` per cards (spende 1 €, tetto 10) e query (tetto di default
    1 €): query non parte già oltre il suo tetto. La riga di fine comando dà la spesa del
    comando sul suo tetto e quella del run."""
    _store(monkeypatch, isolated, wire.dim)
    monkeypatch.setattr(cfg.settings.budget, "default_eur", 1.0)
    wire.chat_reply = lambda request: chat_response(index_fakes.CARD, cost=0.5)
    assert _cli(monkeypatch, "--run-id", "r", "cards", "--budget-eur", "10") == 0
    before = wire.total
    call_log.deactivate()
    caplog.clear()
    wire.embed_reply = lambda request: embed_response(len(request["input"]), wire.dim, cost=0.25)
    with caplog.at_level(logging.INFO):
        assert _cli(monkeypatch, "--run-id", "r", "query", "prompt injection") == 0
    assert wire.total > before and sorted(p.name for p in _runs().iterdir()) == ["r"]
    (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Run r:")]
    spent = math.fsum(r["cost"] for r in rows(_runs() / "r" / "calls.jsonl"))
    query = math.fsum(r["cost"] for r in rows(_runs() / "r" / "calls.jsonl")
                      if r["stage"] == "query")
    assert f"spesa del run {spent:.4f} $" in line and spent > 1.0
    assert f"query: {query:.4f} € su un tetto di 1.00 € (budget.default_eur)" in line


@pytest.mark.real_factory
def test_cli_a_bad_calls_row_exits_4_before_any_request(monkeypatch, isolated, wire, caplog):
    _store(monkeypatch, isolated, wire.dim)
    assert _cli(monkeypatch, "--run-id", "b", "checkpoint", "list") == 0  # il run c'è già
    path = _calls(_runs() / "b", ("chat", "writer", 1, 0, 1, 0, 0.01))
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("riga rotta\n")
    with caplog.at_level(logging.ERROR):
        assert _cli(monkeypatch, "--run-id", "b", "cards") == 4
    assert "DataError" in caplog.text and str(path) in caplog.text
    assert "riga 2" in caplog.text and wire.total == 0


@pytest.mark.parametrize("argv", [["stats"], ["checkpoint", "list"],
                                  ["usage", "u"], ["export"]])
def test_commands_without_paid_calls_never_read_the_listing_or_the_spend(
        monkeypatch, isolated, caplog, argv):
    """Anche su un run già oltre l'80% per quel comando: nessuna lettura, nessun avviso."""
    for stage in ("stats", "checkpoint", "usage", "export"):
        _calls(_runs() / "u", ("chat", "writer", 10, 0, 5, 0, 0.9), stage=stage)
    wire = price_fakes.install(monkeypatch, price_fakes.PriceWire({}, limit=0))
    reads: list = []
    monkeypatch.setattr(cost_meter, "initial_spend", lambda *a: reads.append(a) or 0.0)
    with caplog.at_level(logging.WARNING):
        _cli(monkeypatch, "--run-id", "u", *argv)  # l'esito non conta
    assert wire.count == 0 and reads == [] and "80%" not in caplog.text


def test_cli_write_with_a_fake_llm_reads_the_listing_only_for_its_forecast(env, monkeypatch):
    """I prezzi dei fornitori servono al misuratore, e qui nessuna richiesta si paga."""
    wire = price_fakes.install(monkeypatch, *price_fakes.configured(cfg.settings))
    assert env.cli(monkeypatch, "--run-id", "f", "write", "--outline", str(FIXTURE),
                   "--no-export") == 0
    assert wire.count == wire.reads("/models") == 1
    assert cost_meter.active() is None  # misuratore chiuso col comando


@pytest.mark.real_factory
def test_end_of_command_line_with_tokens_spend_and_cap(monkeypatch, isolated, wire, caplog):
    _store(monkeypatch, isolated, wire.dim)
    with caplog.at_level(logging.INFO):
        assert _cli(monkeypatch, "--run-id", "q", "query", "prompt injection",
                    "--budget-eur", "3") == 0
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Run q:")]
    assert len(lines) == 1
    got = rows(_runs() / "q" / "calls.jsonl")
    spent = math.fsum(r["cost"] for r in got)
    assert f"{wire.total} richieste" in lines[0] and len(got) == wire.total
    assert f"token d'ingresso {sum(r['tokens']['prompt'] for r in got):,}" in lines[0]
    assert f"spesa del run {spent:.4f} $" in lines[0]
    assert f"query: {spent:.4f} € su un tetto di 3.00 € (--budget-eur)" in lines[0]
    call_log.deactivate()
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert _cli(monkeypatch, "--run-id", "z", "stats") in (0, 3)
    assert not [r for r in caplog.records if r.getMessage().startswith("Run z:")]


def test_the_end_line_shows_the_spend_of_the_command_not_of_the_run(tmp_path):
    """Senza la spesa del misuratore: i costi noti delle righe dello stadio del comando."""
    path = _calls(tmp_path / "r", ("chat", "writer", 10, 0, 5, 0, 0.25), stage="cards")
    _calls(tmp_path / "r", ("chat", "writer", 10, 0, 5, 0, 0.125), stage="query")
    line = usage.summary_line("r", path, stage="query", cap=1.0, source="config")
    assert "spesa del run 0.3750 $" in line
    assert "query: 0.1250 € su un tetto di 1.00 € (config)" in line


def test_answers_with_less_reasoning_are_counted(tmp_path):
    path = _calls(tmp_path / "r", *[("chat", role, 10, 0, 5, 0, 0.25) for role in (
        "critic", "critic", "writer", "judge")])
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    lines[0]["fallback"] = lines[1]["fallback"] = lines[2]["continuation"] = True
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    assert "; con meno ragionamento: critic 2, writer 1" in usage.summary_line("r", path)
    assert ("3 richieste con meno ragionamento, perché la risposta era vuota o troncata: critic 2, "
            "writer 1.") in usage.report_lines(usage.read_calls(path))


def test_the_end_line_takes_the_spend_of_the_meter(monkeypatch, tmp_path, meter_off, caplog):
    """La spesa del comando è quella del misuratore: una riga senza costo ma con token conta
    ai prezzi del misuratore, non 0."""
    _install(monkeypatch, {"acme/r": {"prompt": "0.000001", "completion": "0.000002"}})
    path = _calls(tmp_path / "r", ("chat", "writer", 1000, 0, 500, 0, None), model="acme/r")
    call_log.configure("r", path, default_stage="write")
    try:
        meter = cost_meter.configure("write", 1.0)
        assert meter.spent == pytest.approx(1000 * 1e-6 + 500 * 2e-6)
        with caplog.at_level(logging.INFO):
            main._log_usage_line()
    finally:
        call_log.deactivate()
    (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Run r:")]
    assert "limite inferiore: 1 righe senza costo" in line
    assert f"write: {meter.spent:.4f} € su un tetto di 1.00 €" in line


# ============================================================================
# E. usage
# ============================================================================

def _usage_runs(base: Path) -> None:
    _calls(base / "A",
           ("chat", "writer", 1000, 200, 500, 300, 0.01),
           ("chat", "writer", 2000, 0, 1000, 0, None),
           ("embedding", "embedding", 50, 0, None, None, 0.0001))
    _calls(base / "B", ("chat", "critic", 4000, 1000, 200, 100, 0.02))
    with open(base / "B" / "calls.jsonl", "a", encoding="utf-8") as fh:
        fh.write("non una riga call/1\n")


def _row(out: str, name: str) -> list[str]:
    (line,) = [ln for ln in out.splitlines() if ln.startswith(name + " ")]
    return line.split()


def test_usage_totals_per_role_and_projection_at_the_base_price(monkeypatch, isolated,
                                                                capsys):
    runs = _runs()
    _usage_runs(runs)
    prices = price_fakes.install(
        monkeypatch,
        {"acme/big": {"prompt": "0.000001", "completion": "0.000004", "request": "0.001",
                      "overrides": [{"min_prompt_tokens": 1000, "prompt": "0.00001"}]},
         "acme/small": {"prompt": "0.0000001", "completion": "0.0000002"}},
        providers={"acme/big": [{"prompt": "0.001", "completion": "0.001"}]})
    before = sorted(p.name for p in runs.iterdir())
    assert _cli(monkeypatch, "usage", "A", "B", "A", "--model", "acme/big", "acme/small") == 0
    out = capsys.readouterr().out
    assert _row(out, "writer") == ["writer", "2", "3,000", "(200)", "1,500", "(300)",
                                   "0.010000", "1"]
    assert _row(out, "critic") == ["critic", "1", "4,000", "(1,000)", "200", "(100)",
                                   "0.020000", "0"]
    assert _row(out, "embedding") == ["embedding", "1", "50", "(0)", "0", "(0)", "0.000100",
                                      "0"]
    assert _row(out, "totale") == ["totale", "4", "7,050", "(1,200)", "1,700", "(400)",
                                   "0.030100", "1"]
    assert "1 righe non valide" in out and "limite inferiore" in out
    assert "Consumo di token dei run: A, B" in out
    # proiezione: solo le richieste chat, stessi token, prezzi base del listino
    assert ("Costo registrato delle stesse richieste chat: 0.030000 $ (3 richieste, 1 senza "
            "costo: il costo registrato è un limite inferiore).") in out
    assert "stima al prezzo base di listino" in out
    big = 3000e-6 + 1500 * 4e-6 + 2 * 0.001 + 4000e-6 + 200 * 4e-6 + 0.001
    small = 7000 * 1e-7 + 1700 * 2e-7
    assert re.search(rf"acme/big\s+{big:.6f} \$\s+\(critic 0\.005800, writer 0\.011000\)", out)
    assert re.search(rf"acme/small\s+{small:.6f} \$", out)
    assert prices.urls == [API + "/models"]  # né endpoint né fasce
    assert sorted(p.name for p in runs.iterdir()) == before  # nessun run aperto


def test_usage_counts_free_rows_and_skips_local_fallbacks(monkeypatch, isolated, capsys):
    path = _calls(_runs() / "F", ("chat", "writer", 100, 0, 50, 0, 0.0),
                  ("embedding", "embedding", 10, 0, None, None, 0.001))
    call_log.configure("F", path, default_stage="ingest")
    try:
        call_log.record_call(kind="embedding", role="embedding",
                             model_requested=call_log.LOCAL_FALLBACK_MODEL,
                             started=time.monotonic(), fallback=True,
                             error=RuntimeError("giù"), free_local=True)
    finally:
        call_log.deactivate()
    assert _cli(monkeypatch, "usage", "F") == 0
    out = capsys.readouterr().out
    assert _row(out, "writer")[-1] == "0"  # costo 0 (modello gratuito): non "senza costo"
    assert _row(out, "embedding")[1] == "1"  # il vettore zero non è una richiesta
    assert _row(out, "totale")[1] == "2" and _row(out, "totale")[-1] == "0"
    assert "1 ripieghi locali" in out and "zero_vector_fallback" not in out


def test_usage_never_follows_a_linked_calls_jsonl(monkeypatch, isolated, tmp_path):
    elsewhere = _calls(tmp_path / "fuori", ("chat", "writer", 10, 0, 5, 0, 0.01))
    (_runs() / "L").mkdir(parents=True)
    os.symlink(elsewhere, _runs() / "L" / "calls.jsonl")
    assert _cli(monkeypatch, "usage", "L") == 4


@pytest.mark.parametrize("run_id", ["nessuno", "../A", "A/..", "-x"])
def test_usage_of_an_unknown_run_exits_2(monkeypatch, isolated, capsys, run_id):
    _usage_runs(_runs())
    assert _cli(monkeypatch, "usage", "A", run_id) == 2


def test_usage_projection_with_a_missing_model_exits_2_and_listing_down_3(monkeypatch,
                                                                          isolated):
    _usage_runs(_runs())
    price_fakes.install(monkeypatch, {"acme/big": price_fakes.CHAT_PRICE})
    assert _cli(monkeypatch, "usage", "A", "--model", "acme/absent") == 2
    monkeypatch.setattr(llm_client, "_sleep", lambda s: None)
    price_fakes.install(monkeypatch, price_fakes.PriceWire({"/models": httpx.ConnectError("x")}))
    assert _cli(monkeypatch, "usage", "A", "--model", "acme/big") == 3


def test_usage_of_a_run_without_calls_prints_zero(monkeypatch, isolated, capsys):
    (_runs() / "vuoto").mkdir(parents=True)
    assert _cli(monkeypatch, "usage", "vuoto") == 0
    assert _row(capsys.readouterr().out, "totale")[1] == "0"


# ============================================================================
# F. Config e opzioni
# ============================================================================

def _settings_with(budget) -> cfg.Settings:
    return cfg.Settings(budget=budget)


@pytest.mark.parametrize("budget", [
    {"default_eur": 0}, {"default_eur": -1}, {"default_eur": True}, {"default_eur": "2"},
    {"default_eur": float("inf")}, {"default_eur": float("nan")},
    {"commands": {"write": 0}}, {"commands": {"write": -2}}, {"commands": {"wrte": 2}},
    {"commands": {"budget": 2}}, {"commands": {"write": False}}, {"default": 3},
])
def test_invalid_budget_config_is_rejected(budget):
    with pytest.raises(ValueError):
        _settings_with(budget)


def test_budget_config_via_file_is_a_config_error(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("llm_provider: openrouter\nbudget:\n  commands:\n    scrivi: 2\n",
                    encoding="utf-8")
    with pytest.raises(ConfigError, match="budget.commands"):
        cfg._build_settings(path)


def test_budget_defaults():
    s = cfg._build_settings(ROOT / "config.yaml")
    assert s.budget.default_eur == 3.0
    assert s.budget.commands == {"write": 20.0, "index": 2.0, "cards": 6.0}
    s = cfg.Settings()
    assert s.budget.default_eur == 1.0
    assert s.budget.commands == {"write": 2.0, "index": 2.0, "cards": 2.0}
    s = _settings_with({"commands": {"usage": 0.5, "write": 3}})
    assert s.budget.commands == {"usage": 0.5, "write": 3.0}


def test_a_config_that_still_names_what_is_gone_loads_with_a_warning(tmp_path, caplog):
    path = tmp_path / "c.yaml"
    path.write_text("llm_provider: openrouter\nbudget:\n  commands: {summarize: 6, write: 3}\n"
                    "openrouter:\n  role_models: {level1_summarizer: acme/x, critic: acme/y}\n"
                    "summarization:\n  l1_max_tokens: 2000\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        s = cfg._build_settings(path)
    assert s.budget.commands == {"write": 3.0} and s.openrouter.role_models == {"critic": "acme/y"}
    assert [r.getMessage() for r in caplog.records] == [
        "openrouter.role_models: «level1_summarizer» non c'è più, la voce è ignorata",
        "budget.commands: «summarize» non c'è più, la voce è ignorata"]


def _subcommands() -> dict:
    parser = main.build_parser()
    (action,) = [a for a in parser._actions if a.dest == "command"]
    return action.choices


def test_cli_commands_match_the_handlers_and_budget_eur_is_on_the_spending_ones():
    sub = _subcommands()
    assert set(sub) == set(CLI_COMMANDS)
    with_budget = {name for name, p in sub.items()
                   if any(a.dest == "budget_eur" for a in p._actions)}
    assert with_budget == {"write", "search", "query", "index", "cards", "map", "outline"}
    for name in sub:
        assert callable(getattr(main, f"cmd_{name}"))


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module)
    return out


def test_command_names_live_in_a_leaf_module_that_config_imports():
    pkg = ROOT / "paperhunter"
    assert not {m for m in _imports(pkg / "commands.py") if m.startswith("paperhunter")}
    config_imports = _imports(pkg / "config.py")
    assert "paperhunter.commands" in config_imports
    assert not {m for m in config_imports if m.startswith("paperhunter.runs")}


@pytest.mark.parametrize("value", ["0", "-1", "abc", "nan", "inf"])
def test_invalid_budget_eur_exits_2(monkeypatch, isolated, value):
    assert _cli(monkeypatch, "query", "x", "--budget-eur", value) == 2
