"""Client OpenRouter: richieste, tentativi, errori tipizzati, righe ``call/1``.

Nessuna rete: un client ``openai`` finto restituisce risposte registrate o solleva le eccezioni
vere dell'SDK. Le attese passano da ``paperhunter.llm.client._sleep`` (sostituita). Il client
finto ha un tetto di chiamate che solleva una ``BaseException``: un ciclo che non si ferma fa
fallire il test subito.
"""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import httpx
import openai
import pytest

from paperhunter import config as cfg
from paperhunter.errors import EmbeddingError, LLMUnavailable, PaperHunterError
from paperhunter.llm import client as client_mod
from paperhunter.llm import cost_meter
from paperhunter.llm.client import (
    BadResponse,
    LLMRefusal,
    OpenRouterChat,
    OpenRouterEmbedding,
)
from paperhunter.utils import call_log
from paperhunter.utils.llm_factory import llm_call_with_retry
from tests import price_fakes
from tests.fakes import Pieces, piece, streamed

KEY = "sk-or-v1-TESTKEY-0123456789"
SLUG = "deepseek/deepseek-v4.1-flash"
URL = "https://openrouter.test/api/v1/chat/completions"


class _TooManyCalls(BaseException):
    """Più chiamate di quelle previste: attraversa ogni ``except Exception``."""


class _FakeOpenAI:
    """Client ``openai`` finto: una voce per richiesta (risposta o eccezione)."""

    def __init__(self, items, cap: int = 20):
        self.items = list(items)
        self.requests: list[dict] = []
        self.cap = cap
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.embeddings = SimpleNamespace(create=self._create)

    def _create(self, **request):
        self.requests.append(request)
        if len(self.requests) > self.cap or not self.items:
            raise _TooManyCalls(f"richiesta {len(self.requests)} non prevista")
        item = self.items.pop(0)
        if isinstance(item, BaseException):
            raise item
        return streamed(item) if "messages" in request else item


def _completion(text, finish="stop", *, cost=0.001, choices=True):
    usage = {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30, "cost": cost}
    message = SimpleNamespace(content=text)
    items = [SimpleNamespace(message=message, finish_reason=finish)] if choices else []
    return SimpleNamespace(choices=items, model=SLUG, provider="Prov", usage=usage)


def _vectors(*sizes):
    data = [SimpleNamespace(embedding=[0.5] * size) for size in sizes]
    usage = {"prompt_tokens": 3, "total_tokens": 3, "cost": 0.0001}
    return SimpleNamespace(data=data, model="google/gemini-embedding-2", provider="Google",
                           usage=usage)


def _status(code: int, message: str = "errore", body=None):
    """L'eccezione che l'SDK solleva per il codice HTTP ``code`` (``body``: l'oggetto ``error``
    del corpo, come lo passa l'SDK)."""
    request = httpx.Request("POST", URL)
    response = httpx.Response(code, request=request)
    classes = {
        400: openai.BadRequestError, 401: openai.AuthenticationError,
        403: openai.PermissionDeniedError, 404: openai.NotFoundError,
        409: openai.ConflictError, 422: openai.UnprocessableEntityError,
        429: openai.RateLimitError,
    }
    cls = classes.get(code, openai.InternalServerError if code >= 500 else openai.APIStatusError)
    return cls(message, response=response, body=body)


# Corpo di un 403 di moderazione di OpenRouter (oggetto ``error``) e di un 403 per il limite
# della chiave.
MODERATION = {"code": 403, "message": "Input flagged",
              "metadata": {"reasons": ["violence"], "flagged_input": "...",
                           "provider_name": "Prov", "model_slug": SLUG}}
KEY_LIMIT = {"code": 403, "message": "Key limit exceeded (moderation of spending)"}


def _transient(kind: str):
    request = httpx.Request("POST", URL)
    return {
        "408": lambda: _status(408),
        "409": lambda: _status(409),
        "429": lambda: _status(429),
        "500": lambda: _status(500),
        "502": lambda: _status(502),
        "503": lambda: _status(503),
        "connection": lambda: openai.APIConnectionError(request=request),
        "sdk-timeout": lambda: openai.APITimeoutError(request=request),
        "timeout": lambda: TimeoutError("lento"),
        "socket": lambda: ConnectionError("reset"),
        "no-choices": lambda: _completion("x", choices=False),
        "finish-error": lambda: _completion("parziale", "error"),
        "finish-error-empty": lambda: _completion("", "error"),
    }[kind]()


@pytest.fixture
def sleeps(monkeypatch):
    waited: list[float] = []
    monkeypatch.setattr(client_mod, "_sleep", waited.append)
    return waited


@pytest.fixture
def log(tmp_path):
    entry = call_log.configure("run_test", tmp_path / "calls.jsonl", default_stage="write")
    yield entry
    call_log.deactivate()


def _rows(log) -> list[dict]:
    return [json.loads(line) for line in log.path.read_text().splitlines()]


def _chat(items, **fields) -> tuple[OpenRouterChat, _FakeOpenAI]:
    params = {"api_key": KEY, "role": "writer", "model": SLUG, "base_delay": 1.0,
              "max_delay": 100.0, **fields}
    llm = OpenRouterChat(**params)
    fake = _FakeOpenAI(items)
    llm._client = fake
    return llm, fake


def _embedding(items, **fields) -> tuple[OpenRouterEmbedding, _FakeOpenAI]:
    params = {"api_key": KEY, "model_name": "google/gemini-embedding-2", "dimensions": 4,
              "base_delay": 1.0, "max_delay": 100.0, **fields}
    emb = OpenRouterEmbedding(**params)
    fake = _FakeOpenAI(items)
    emb._client = fake
    return emb, fake


# ============================================================================
# Corpo delle richieste
# ============================================================================

DENY = {"provider": {"data_collection": "deny"}, "usage": {"include": True}}


def test_sdk_client_points_at_openrouter_without_sdk_retries(monkeypatch):
    built = []
    monkeypatch.setattr(openai, "OpenAI", lambda **kw: built.append(kw) or object())
    OpenRouterChat(api_key=KEY, api_base="https://or.test/v1", timeout=30)
    OpenRouterEmbedding(api_key=KEY, api_base="https://or.test/v1", timeout=40)
    assert [(b["base_url"], b["timeout"], b["max_retries"], b["api_key"]) for b in built] == [
        ("https://or.test/v1", 30, 0, KEY), ("https://or.test/v1", 40, 0, KEY)]


@pytest.mark.parametrize("effort", ["high", "max"])
def test_chat_request_with_thinking(effort):
    llm, fake = _chat([_completion("ok")], reasoning_effort=effort, max_tokens=4096)
    assert llm.complete("p").text == "ok"
    (request,) = fake.requests
    assert request == {
        "model": SLUG, "messages": [{"role": "user", "content": "p"}], "max_tokens": 4096,
        "stream": True, "extra_body": {"reasoning": {"effort": effort}, **DENY},
    }


class _Breaks(Pieces):
    """Una risposta che comincia, e poi ``error``."""

    def __init__(self, error: BaseException) -> None:
        super().__init__([piece("comincia", model=SLUG, provider="Prov")])
        self.error = error

    def __iter__(self):
        yield from super().__iter__()
        raise self.error


@pytest.mark.parametrize("error", [
    httpx.ReadTimeout("silenzio"), httpx.RemoteProtocolError("chiusa"), httpx.ReadError("caduta"),
    openai.APIError("Provider returned error", httpx.Request("POST", URL),
                    body={"code": 502, "message": "Provider returned error"}),
    json.JSONDecodeError("evento a metà", "{", 1)])
def test_an_answer_that_breaks_off_is_asked_again(error, sleeps, log):
    """Un guasto a risposta cominciata: si chiude, si registra chi rispondeva, e si riprova."""
    llm, fake = _chat([broken := _Breaks(error), _completion("intera")])
    assert llm.complete("p").text == "intera"
    assert (len(fake.requests), len(sleeps), broken.closed) == (2, 1, 1)
    first, second = _rows(log)
    assert first["error"] and first["provider"] == "Prov" and first["attempts"] == 1
    assert "error" not in second and second["cost"] == 0.001


def test_ctrl_c_in_the_middle_of_an_answer_closes_it(log):
    llm, _ = _chat([broken := _Breaks(KeyboardInterrupt())])
    with pytest.raises(KeyboardInterrupt):
        llm.complete("p")
    assert broken.closed == 1 and _rows(log)[0]["error"] == "KeyboardInterrupt"


def _served(monkeypatch, *bodies: str) -> tuple[OpenRouterChat, list[dict]]:
    """Un client con l'SDK vero, e un server finto che manda questi corpi."""
    asked, left = [], list(bodies)

    def serve(request: httpx.Request) -> httpx.Response:
        asked.append(json.loads(request.content))
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=left.pop(0).encode())

    real = openai.OpenAI
    monkeypatch.setattr(openai, "OpenAI", lambda **how: real(
        **how, http_client=httpx.Client(transport=httpx.MockTransport(serve))))
    return OpenRouterChat(api_key=KEY, api_base="https://or.test/v1", role="writer",
                          model=SLUG), asked


def _event(delta: dict, finish: str | None = None, **more) -> str:
    return "data: " + json.dumps({
        "id": "gen-1", "object": "chat.completion.chunk", "created": 1, "model": SLUG,
        "provider": "Prov", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        **more}) + "\n\n"


def test_an_answer_that_never_ends_is_left(monkeypatch, sleeps, log):
    """Un fornitore bloccato può mandare solo segni di vita: l'SDK li salta, e per il timeout sono
    già qualcosa."""
    class Stuck(httpx.SyncByteStream):
        closed = 0

        def __iter__(self):
            while not self.closed:
                yield b": OPENROUTER PROCESSING\n\n"

        def close(self):
            self.closed += 1

    stuck, asked = Stuck(), []
    good = _event({"content": "Sì"}, "stop") + "data: [DONE]\n\n"

    def serve(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, **(
            {"stream": stuck} if len(asked) == 1 else {"content": good.encode()}))

    real = openai.OpenAI
    monkeypatch.setattr(openai, "OpenAI", lambda **how: real(
        **how, http_client=httpx.Client(transport=httpx.MockTransport(serve))))
    monkeypatch.setattr(client_mod, "_LONGEST_S", 0.0)  # la seconda risposta c'è già tutta
    llm = OpenRouterChat(api_key=KEY, api_base="https://or.test/v1", role="writer", model=SLUG)
    assert llm.complete("p").text == "Sì" and stuck.closed
    first, second = _rows(log)
    assert first["error"] == "ReadTimeout" and "error" not in second and len(sleeps) == 1


def test_with_the_real_sdk_the_answer_is_put_together(monkeypatch, sleeps, log):
    """Com'è fatto un flusso di OpenRouter: segni di vita, ragionamento, testo, e l'uso in fondo. Il
    primo si interrompe con un errore del fornitore, il secondo senza la fine."""
    usage = {"prompt_tokens": 5, "completion_tokens": 9, "total_tokens": 14, "cost": 0.002,
             "completion_tokens_details": {"reasoning_tokens": 6}}
    alive = ": OPENROUTER PROCESSING\n\n"
    good = (alive * 3 + _event({"role": "assistant", "content": "", "reasoning": "penso"}) + alive
            + _event({"content": "La "}) + _event({"content": "risposta è «sì» \ud835"})
            + _event({"content": "\udc00"})  # un carattere diviso fra due pezzi
            + _event({"content": ""}, "stop") + _event({"content": ""}, usage=usage)
            + "data: [DONE]\n\n")
    failed = _event({"content": "La "}) + "data: " + json.dumps(
        {"error": {"code": 502, "message": "Provider disconnected"}, "choices": [
            {"index": 0, "delta": {"content": ""}, "finish_reason": "error"}]}) + "\n\n"
    llm, asked = _served(monkeypatch, failed, _event({"content": "La "}), good)
    answer = llm.complete("p")
    assert answer.text == "La risposta è «sì» 𝐀" and len(asked) == 3 and len(sleeps) == 2
    assert asked[0]["stream"] is True and asked[0]["usage"] == {"include": True}
    *broken, row = _rows(log)
    assert [one["error"] for one in broken] == ["APIError", "BadResponse"]
    assert (row["model"], row["provider"], row["cost"], row["finish_reason"]) == (
        SLUG, "Prov", 0.002, "stop")
    assert row["tokens"] == {"prompt": 5, "completion": 9, "reasoning": 6, "cached": None}


@pytest.mark.parametrize("effort, finishes, asked", [
    ("max", ["length"], ["max", "high"]),  # la stessa domanda finirebbe allo stesso modo
    ("max", ["length", "length"], ["max", "high", None]),
    ("max", ["stop"], ["max", "max"]),
    ("max", ["stop", "stop"], ["max", "max", "high"]),
    ("max", ["stop", "stop", "stop"], ["max", "max", "high", None]),
    ("max", ["stop", "length", "length"], ["max", "max", "high", None]),
    ("high", ["length"], ["high", None]), ("high", ["stop"], ["high", "high"])])
def test_reasoning_goes_down_one_step_at_a_time(log, effort, finishes, asked):
    llm, fake = _chat([*(_completion("", one) for one in finishes), _completion("ok")],
                      reasoning_effort=effort)
    assert llm.complete("p").text == "ok"
    assert [one["extra_body"]["reasoning"].get("effort") for one in fake.requests] == asked
    assert [one.get("fallback") for one in _rows(log)] == [
        None if one == effort else True for one in asked]


def _error_event(code: object, **more) -> str:
    return "data: " + json.dumps({"error": {"code": code, "message": "no", **more}}) + "\n\n"


FLAGGED = {"metadata": {"reasons": ["violence"], "flagged_input": "..."}}
THOUGHT = _event({"content": "", "reasoning": "però"})


@pytest.mark.parametrize("body, kind, recorded, tokens", [
    # Prima di ogni token: come un errore HTTP, che non costa.
    (_error_event(403, **FLAGGED), LLMRefusal, "LLMRefusal", None),
    (_error_event(400), LLMUnavailable, "BadRequestError", None),
    (_error_event(402), LLMUnavailable, "APIStatusError", None),
    (_error_event("401"), LLMUnavailable, "AuthenticationError", None),
    (_error_event(502), "again", "InternalServerError", None),
    (_error_event(429), "again", "RateLimitError", None),
    # Che errore sia non si sa, o la risposta era cominciata: si contano l'ingresso e i byte.
    (_error_event("server_error"), "again", "APIError", 0),
    (THOUGHT + _error_event(502), "again", "APIError", 5),
    (THOUGHT + _event({"content": "La"}) + _error_event(403, **FLAGGED), LLMRefusal,
     "LLMRefusal", 7),
    (THOUGHT + _event({"content": "La"}), "again", "BadResponse", 7)])
def test_an_error_inside_the_answer(monkeypatch, sleeps, log, body, kind, recorded, tokens):
    """OpenRouter può dire un errore a risposta HTTP già cominciata (200), col codice dentro."""
    price_fakes.install(monkeypatch, {SLUG: price_fakes.CHAT_PRICE})
    monkeypatch.setattr(cost_meter, "_active", meter := cost_meter.CostMeter(1000.0))
    usage = {"prompt_tokens": 5, "completion_tokens": 9, "total_tokens": 14, "cost": 0.0}
    llm, asked = _served(monkeypatch, body, _event({"content": "ok"}, "stop", usage=usage))
    if kind == "again":
        assert llm.complete("p").text == "ok" and len(asked) == 2
    else:
        with pytest.raises(kind):
            llm.complete("p")
        assert len(asked) == 1 and sleeps == []
    assert _rows(log)[0]["error"] == recorded
    price = cost_meter.price_for(SLUG, "chat", llm.api_base)
    known = cost_meter.estimate_input_tokens(["p"])
    assert meter.reserved == 0 and meter.spent == pytest.approx(
        0 if tokens is None else price.estimate(known, tokens))


def test_a_service_that_is_down_is_waited_for(sleeps, log, caplog):
    """Un guasto che non costa conta fra i tentativi solo dopo ``patience`` secondi."""
    down = [_status(503)] * 40
    llm, fake = _chat([*down[:7], _completion("ok")], max_retries=1, patience=1000, max_delay=60)
    assert llm.complete("p").text == "ok"
    assert sleeps == [2, 4, 8, 16, 32, 60, 60] and "ancora per 14 minuti" in caplog.text
    sleeps.clear()
    llm, fake = _chat(down, max_retries=1, patience=100, max_delay=60)
    with pytest.raises(LLMUnavailable, match="dopo 8 tentativi"):
        llm.complete("p")
    assert sleeps == [2, 4, 8, 16, 32, 60, 60]  # l'ultimo è il solo tentativo contato
    sleeps.clear()  # un timeout si può pagare: non si aspetta
    llm, fake = _chat([TimeoutError("lento")] * 5, max_retries=1, patience=1000)
    with pytest.raises(LLMUnavailable, match="dopo 2 tentativi"):
        llm.complete("p")
    emb, fake = _embedding([_status(503)] * 4 + [_vectors(4)], max_retries=1, patience=1000)
    assert emb.get_query_embedding("q") == [0.5] * 4


def test_credit_held_by_the_requests_under_way_is_waited_for(sleeps, log, caplog):
    """Molte richieste insieme con poco credito: OpenRouter risponde così, e si aspetta."""
    def held():
        return _status(402, body={"code": 402, "message": "This request would exceed ...",
                                  "metadata": {"reason": "in_flight_budget_exhausted"}})

    llm, fake = _chat([held()] * 6 + [_completion("ok")], max_retries=1, patience=1000)
    assert llm.complete("p").text == "ok" and len(sleeps) == 6
    assert "il credito è tutto impegnato dalle richieste in corso" in caplog.text
    llm, fake = _chat([held()] * 3, max_retries=1)
    with pytest.raises(LLMUnavailable, match="dopo 2 tentativi") as info:
        llm.complete("p")
    assert not client_mod.about_the_request(info.value)


@pytest.mark.parametrize("replies, only_this", [
    ([_status(400)], True), ([_status(413)], True), ([_status(422)], True),
    ([_completion("", "error")] * 3, True), ([_completion("")] * 5, True),
    ([_status(401)], False), ([_status(402)], False), ([_status(404)], False),
    ([_status(503)] * 3, False), ([TimeoutError("lento")] * 3, False)])
def test_what_is_wrong_with_one_request_only(sleeps, replies, only_this):
    llm, _ = _chat(list(replies), max_retries=2)
    with pytest.raises(LLMUnavailable) as info:
        llm.complete("p")
    assert client_mod.about_the_request(info.value) is only_this


def test_no_more_tokens_are_asked_than_the_model_can_give(monkeypatch):
    """``max_output_tokens`` è di tutti i modelli: chi ne dà meno non deve rifiutare."""
    for limits, expected in (([4096, 65536], 65536), ([4096, None], 128000), ([262144], 128000)):
        wire = price_fakes.install(monkeypatch, {SLUG: price_fakes.CHAT_PRICE})
        wire.replies[price_fakes.endpoints_path(SLUG)] = {"data": {"endpoints": [
            {"pricing": price_fakes.CHAT_PRICE, "max_completion_tokens": limit}
            for limit in limits]}}
        monkeypatch.setattr(cost_meter, "_active", cost_meter.CostMeter(1000.0))
        llm, fake = _chat([_completion("ok")], max_tokens=128000)
        llm.complete("p")
        assert fake.requests[0]["max_tokens"] == expected


@pytest.fixture
def cutters(monkeypatch):
    """Il listino, col fornitore delle risposte finte («Prov») e uno col nome in due parole."""
    monkeypatch.setattr(client_mod, "_cutters", {})
    monkeypatch.setattr(cfg.settings.openrouter, "max_price_ratio", None)
    wire = price_fakes.install(monkeypatch, dict.fromkeys([SLUG, "altro/modello"],
                                                          price_fakes.CHAT_PRICE))
    wire.replies[price_fakes.endpoints_path(SLUG)] = {"data": {"endpoints": [
        {"pricing": price_fakes.CHAT_PRICE, "provider_name": name, "tag": tag}
        for name, tag in (("No Tag", None), ("Prov", "prov/fp8"), ("Prov", "prov/fast"),
                          ("Two Words", "two-words"), ("Third", "third/fp4"))]}}
    monkeypatch.setattr(cost_meter, "_active", cost_meter.CostMeter(1000.0))


def test_who_cuts_an_answer_short_is_not_asked_again(cutters, caplog):
    """Un limite che il listino non dice (20 token su 1000): pensare meno non serve, un altro
    fornitore finisce. Vale anche per le domande dopo, e per una risposta cominciata."""
    llm, fake = _chat([_completion("", "length"), _completion("ok"), _completion("a", "length"),
                       _completion(" fine")], max_tokens=1000, reasoning_effort="max",
                      provider_sort="price")
    assert llm.complete("p").text == "ok" and "Prov ha tagliato la risposta a 20" in caplog.text
    assert [one["extra_body"]["reasoning"] for one in fake.requests] == [{"effort": "max"}] * 2
    first, second = (one["extra_body"]["provider"] for one in fake.requests)
    assert first == {"data_collection": "deny", "sort": "price"}
    assert second == first | {"ignore": ["prov"]}
    other, fake = _chat([_completion("a", "length"), _completion(" fine")], max_tokens=1000)
    assert other.complete("p").text == "a fine"
    assert fake.requests[0]["extra_body"]["provider"]["ignore"] == ["prov"]
    assert "ignore" not in _chat([], model="altro/modello")[0]._build_request(
        "p", None)["extra_body"]["provider"]


@pytest.mark.parametrize("tokens, finishes, asked", [
    (22, ["length"], ["max", "high"]),  # li ha finiti davvero
    (1000, ["length"] * 4, ["max"] * 4 + ["high"])])  # non si insegue chiunque
def test_the_same_question_is_not_asked_forever(cutters, tokens, finishes, asked):
    llm, fake = _chat([*(_completion("", one) for one in finishes), _completion("ok")],
                      max_tokens=tokens, reasoning_effort="max")
    assert llm.complete("p").text == "ok"
    assert [one["extra_body"]["reasoning"]["effort"] for one in fake.requests] == asked


def test_the_names_to_ask_for_a_provider(cutters, monkeypatch):
    """Il listino dà «Two Words», ``call/1`` «Two-Words», e la richiesta vuole ``two-words``."""
    assert cost_meter.providers(SLUG) == {
        "Prov": "prov", "Two-Words": "two-words", "Third": "third"}
    monkeypatch.setattr(cost_meter, "_active", None)
    assert cost_meter.providers(SLUG) == {}


def test_a_model_is_never_left_without_providers(cutters, monkeypatch):
    """Chi ne ha uno o due se li tiene, anche se tagliano: si pensa meno, come prima."""
    monkeypatch.setitem(client_mod._cutters, SLUG, frozenset({"third"}))
    llm, fake = _chat([_completion("", "length"), _completion("ok")], max_tokens=1000,
                      reasoning_effort="max")
    assert llm.complete("p").text == "ok" and client_mod._cutters[SLUG] == {"third"}
    assert [one["extra_body"]["reasoning"]["effort"] for one in fake.requests] == ["max", "high"]


@pytest.mark.parametrize("ratio, asked, highest", [
    (None, None, (9e-7, 9e-6)), (5, 0.5, (4e-7, 5e-7)), (1, 0.1, (3e-7, 1e-7))])
def test_no_provider_dearer_than_so_many_times_the_cheapest(monkeypatch, ratio, asked, highest):
    """Lo sa il fornitore a cui si chiede, e lo sa il tetto di spesa: a chi costa di più la
    richiesta non può andare, e non se ne prenota il prezzo."""
    monkeypatch.setattr(cfg.settings.openrouter, "max_price_ratio", ratio)
    wire = price_fakes.install(monkeypatch, {SLUG: {"prompt": "0.0000009",
                                                    "completion": "0.000001"}})
    wire.replies[price_fakes.endpoints_path(SLUG)] = price_fakes.endpoints(
        SLUG, {"prompt": "0.0000003", "completion": "0.0000001"},
        {"prompt": "0.0000004", "completion": "0.0000005"},
        {"prompt": "0.0000002", "completion": "0.000009"})
    meter = cost_meter.CostMeter(1000.0)
    monkeypatch.setattr(cost_meter, "_active", meter)
    price = cost_meter.price_for(SLUG)
    assert (price.prompt, price.completion) == highest
    provider = _chat([])[0]._build_request("p", "max")["extra_body"]["provider"]
    assert provider.get("max_price") == (asked and {"completion": asked})
    monkeypatch.setattr(cost_meter, "_active", None)
    assert "max_price" not in _chat([])[0]._build_request("p", "max")["extra_body"]["provider"]


def test_a_model_that_always_thinks_is_asked_to_think_little():
    """Certi modelli rifiutano (400) di spegnere il ragionamento: anche un recupero o una
    continuazione si riprova una volta col livello minimo."""
    llm, fake = _chat([_completion("", "length"), _status(400), _completion("inizio", "length"),
                       _status(400), _completion(" fine")])
    assert llm.complete("p").text == "inizio fine"
    off, low = {"enabled": False}, {"effort": "low"}
    assert [one["extra_body"]["reasoning"] for one in fake.requests] == [
        {"effort": "high"}, off, low, off, low]

    llm, fake = _chat([_status(400), _status(400), _completion("mai")], thinking_enabled=False)
    with pytest.raises(LLMUnavailable):  # non era quello il motivo
        llm.complete("p")
    assert len(fake.requests) == 2


def test_chat_request_without_thinking_and_recovery_and_continuation_requests():
    llm, fake = _chat([_completion("ok")], thinking_enabled=False)
    llm.complete("p")
    assert fake.requests[0]["extra_body"] == {"reasoning": {"enabled": False}, **DENY}

    llm, fake = _chat([_completion("", "length"), _completion("inizio", "length"),
                       _completion(" fine", "stop")])
    response = llm.complete("p")
    assert response.text == "inizio fine"
    assert response.additional_kwargs["usage"]["cost"] == pytest.approx(0.002)
    first, recovery, continuation = fake.requests
    assert first["extra_body"]["reasoning"] == {"effort": "high"}
    for request in (recovery, continuation):
        assert request["extra_body"] == {"reasoning": {"enabled": False}, **DENY}
    assert "CONTINUATION 1" in continuation["messages"][0]["content"]


def test_embedding_request_denies_data_collection():
    emb, fake = _embedding([_vectors(4, 4)])
    assert emb.get_text_embedding_batch(["a", "b"]) == [[0.5] * 4, [0.5] * 4]
    assert fake.requests == [{
        "model": "google/gemini-embedding-2", "input": ["a", "b"], "encoding_format": "float",
        "extra_body": {"provider": {"data_collection": "deny"}},
    }]


# ============================================================================
# Guasti transitori: tentativi fino al tetto, poi LLMUnavailable
# ============================================================================

TRANSIENT = ["408", "409", "429", "500", "502", "503", "connection", "sdk-timeout", "timeout",
             "socket", "no-choices", "finish-error", "finish-error-empty"]


@pytest.mark.parametrize("kind", TRANSIENT)
def test_transient_failure_is_retried_up_to_the_cap_then_llm_unavailable(kind, sleeps, log):
    errors = [_transient(kind) for _ in range(3)]
    llm, fake = _chat(errors, max_retries=2)
    with pytest.raises(LLMUnavailable, match="dopo 3 tentativi") as info:
        llm.complete("p")
    assert len(fake.requests) == 3
    assert sleeps == [2.0, 4.0]  # esponenziale da base_delay
    cause = info.value.__cause__
    assert cause is errors[-1] or isinstance(cause, BadResponse)
    rows = _rows(log)
    assert [r["attempts"] for r in rows] == [1, 2, 3]
    assert all(r["role"] == "writer" and r["error"] for r in rows)


@pytest.mark.parametrize("kind", ["408", "409", "503", "connection", "no-choices",
                                  "finish-error"])
def test_transient_failure_then_success(kind, sleeps, log):
    llm, fake = _chat([_transient(kind), _completion("ok")])
    assert llm.complete("p").text == "ok"
    assert len(fake.requests) == 2 and len(sleeps) == 1
    rows = _rows(log)
    assert [r["attempts"] for r in rows] == [1, 2]
    assert "error" in rows[0] and "error" not in rows[1]


@pytest.mark.parametrize("code", [400, 401, 402, 403, 404, 422])
def test_non_transient_api_error_is_llm_unavailable_at_once(code, sleeps, log):
    error = _status(code, body=KEY_LIMIT if code == 403 else None)
    llm, fake = _chat([error, _completion("mai")])
    with pytest.raises(LLMUnavailable, match="ha rifiutato la richiesta") as info:
        llm.complete("p")
    assert info.value.__cause__ is error
    assert len(fake.requests) == 1 and sleeps == []
    (row,) = _rows(log)
    assert row["error"] == type(error).__name__


def test_unexpected_exception_is_not_retried_nor_typed(sleeps):
    llm, fake = _chat([ValueError("boh"), _completion("mai")])
    with pytest.raises(ValueError):
        llm.complete("p")
    assert len(fake.requests) == 1 and sleeps == []


# ============================================================================
# Rifiuti, risposte vuote, uscite troncate
# ============================================================================

@pytest.mark.parametrize("body", [
    MODERATION,
    {"error": MODERATION},  # corpo intero, se l'SDK non lo spacchetta
    {"code": 403, "message": "x", "metadata": {"flagged_input": "..."}},
    {"code": 403, "message": "x", "metadata": {"reasons": []}},
], ids=["error", "full-body", "flagged-only", "reasons-only"])
def test_moderation_403_is_a_refusal_not_an_outage(body, sleeps, log):
    llm, fake = _chat([_status(403, "Input flagged", body=body), _completion("mai")])
    with pytest.raises(LLMRefusal) as info:
        llm.complete("p")
    assert not isinstance(info.value, PaperHunterError)
    assert isinstance(info.value.__cause__, openai.PermissionDeniedError)
    assert len(fake.requests) == 1 and sleeps == []
    (row,) = _rows(log)
    assert row["error"] == "LLMRefusal"


@pytest.mark.parametrize("body", [
    None,
    KEY_LIMIT,  # "moderation" nel messaggio non conta: conta il corpo strutturato
    {"code": 403, "message": "flagged by moderation"},
    {"code": 403, "message": "x", "metadata": {"provider_name": "Prov"}},
    {"code": 403, "message": "x", "metadata": "reasons flagged_input"},
    "reasons flagged_input",
], ids=["no-body", "key-limit", "message-only", "other-metadata", "metadata-str", "body-str"])
def test_403_without_moderation_metadata_is_llm_unavailable(body, sleeps, log):
    error = _status(403, "flagged by moderation", body=body)
    llm, fake = _chat([error, _completion("mai")])
    with pytest.raises(LLMUnavailable, match="ha rifiutato la richiesta") as info:
        llm.complete("p")
    assert info.value.__cause__ is error
    assert len(fake.requests) == 1 and sleeps == []
    (row,) = _rows(log)
    assert row["error"] == "PermissionDeniedError"


def test_content_filter_is_a_refusal(sleeps, log):
    llm, fake = _chat([_completion("", "content_filter"), _completion("mai")])
    with pytest.raises(LLMRefusal):
        llm.complete("p")
    assert len(fake.requests) == 1 and sleeps == []
    (row,) = _rows(log)
    assert row["error"] == "LLMRefusal" and row["finish_reason"] == "content_filter"


@pytest.mark.parametrize("empty", ["", "   \n"])
def test_empty_text_is_never_returned(empty, sleeps, log):
    # Con il thinking: la stessa domanda due volte, poi il recupero ritentato fino al tetto.
    llm, fake = _chat([_completion(empty)] * 5, max_retries=2)
    with pytest.raises(LLMUnavailable, match="EmptyResponse"):
        llm.complete("p")
    assert len(fake.requests) == 5
    assert [r.get("fallback") for r in _rows(log)] == [None, None, True, True, True]
    # Senza thinking: nessun recupero, tre tentativi.
    llm, fake = _chat([_completion(empty)] * 3, max_retries=2, thinking_enabled=False)
    with pytest.raises(LLMUnavailable, match="EmptyResponse"):
        llm.complete("p")
    assert len(fake.requests) == 3


@pytest.mark.parametrize("empty", ["", "  \n", None])
def test_empty_continuation_is_an_untyped_error_without_retries(empty, sleeps, log):
    llm, fake = _chat([_completion("inizio", "length"), _completion(empty, "stop"),
                       _completion("mai")], max_continuation_attempts=2)
    with pytest.raises(RuntimeError, match="Continuation vuota") as info:
        llm.complete("p")
    assert type(info.value) is RuntimeError  # come "ancora troncato": non un guasto
    assert len(fake.requests) == 2 and sleeps == []
    first, second = _rows(log)
    assert second["continuation"] is True and second["error"] == "RuntimeError"
    assert second["attempts"] == 1


def test_still_truncated_output_is_an_untyped_error(sleeps):
    llm, fake = _chat([_completion("a", "length"), _completion("b", "length"),
                       _completion("c", "length")], max_continuation_attempts=2)
    with pytest.raises(RuntimeError, match="ancora troncato") as info:
        llm.complete("p")
    assert not isinstance(info.value, PaperHunterError)
    assert len(fake.requests) == 3 and sleeps == []


def _malformed_chat(kind: str):
    broken = SimpleNamespace(choices=[SimpleNamespace(delta=None, finish_reason="stop")])
    return {
        "html": lambda: "<html>bad gateway</html>",
        "nothing": Pieces,  # un corpo che non è fatto di eventi: per l'SDK non c'è niente
        "no-choices-field": lambda: Pieces([SimpleNamespace(model=SLUG)]),
        "choices-none-item": lambda: Pieces([SimpleNamespace(choices=[None])]),
        "delta-none": lambda: Pieces([broken]),
        "content-int": lambda: Pieces([piece(12, "stop")]),
        "finish-int": lambda: Pieces([piece("testo", 3)]),
        "choices-dict": lambda: Pieces([SimpleNamespace(choices={"a": 1})]),
        "cut": lambda: Pieces([piece("il testo comincia, e poi")]),
    }[kind]()


MALFORMED_CHAT = ["html", "nothing", "no-choices-field", "choices-none-item", "delta-none",
                  "content-int", "finish-int", "choices-dict", "cut"]


@pytest.mark.parametrize("kind", MALFORMED_CHAT)
def test_malformed_response_is_retried_then_llm_unavailable(kind, sleeps, log):
    llm, fake = _chat([_malformed_chat(kind) for _ in range(3)], max_retries=2,
                      thinking_enabled=False)
    with pytest.raises(LLMUnavailable, match="dopo 3 tentativi") as info:
        llm.complete("p")
    assert isinstance(info.value.__cause__, BadResponse)
    assert len(fake.requests) == 3 and len(sleeps) == 2
    assert [r["error"] for r in _rows(log)] == [type(info.value.__cause__).__name__] * 3


def test_malformed_then_valid_response_returns_the_text(sleeps):
    llm, fake = _chat([_malformed_chat("html"), _completion("ok")])
    assert llm.complete("p").text == "ok"
    assert len(fake.requests) == 2


def test_stream_complete_yields_the_whole_text_once():
    llm, _ = _chat([_completion("tutto")])
    assert [r.text for r in llm.stream_complete("p")] == ["tutto"]


# ============================================================================
# Tetto dei tentativi della chiamata e adattatore
# ============================================================================

@pytest.mark.parametrize(("requested", "calls"), [(0, 1), (1, 2), (None, 3), (2, 3), (99, 3)])
def test_retry_cap_is_min_of_call_and_config(requested, calls, sleeps):
    llm, fake = _chat([_status(503) for _ in range(5)], max_retries=2)
    with pytest.raises(LLMUnavailable):
        llm_call_with_retry(llm, "p", max_retries=requested, base_delay=3.0, max_delay=5.0)
    assert len(fake.requests) == calls
    assert sleeps == [5.0, 5.0][: calls - 1]  # base_delay e max_delay della chiamata


def test_adapter_returns_the_client_text_and_passes_test_doubles_through(fake_llm):
    llm, fake = _chat([_completion("testo")])
    assert llm_call_with_retry(llm, "p") == "testo"
    assert len(fake.requests) == 1
    fake_llm.response = "dal doppione"
    assert llm_call_with_retry(fake_llm, "q", max_retries=0) == "dal doppione"
    assert fake_llm.calls == ["q"]


def test_role_of_the_rows_is_the_role_of_the_instance(log):
    llm, _ = _chat([_completion("a")], role="critic")
    anonymous, _ = _chat([_completion("b")], role=None)
    llm.complete("p")
    anonymous.complete("p")
    assert [r["role"] for r in _rows(log)] == ["critic", "unscoped"]


# ============================================================================
# Chiave mai nei messaggi, nei log o nelle righe
# ============================================================================

def test_api_key_never_in_errors_logs_rows_or_dumps(sleeps, log, caplog):
    llm, _ = _chat([_status(503, f"upstream said {KEY}")] * 3)
    with caplog.at_level(logging.DEBUG), pytest.raises(LLMUnavailable) as info:
        llm.complete("p")
    assert KEY not in str(info.value) and "***" in str(info.value)
    llm2, _ = _chat([_status(401, f"bad key {KEY}")])
    with pytest.raises(LLMUnavailable) as info2:
        llm2.complete("p")
    assert KEY not in str(info2.value)
    emb, _ = _embedding([_status(401, f"bad key {KEY}")])
    with pytest.raises(EmbeddingError) as info3:
        emb.get_text_embedding("t")
    assert KEY not in str(info3.value)
    assert KEY not in caplog.text and KEY not in log.path.read_text()
    for obj in (llm, emb):
        assert KEY not in repr(obj) and KEY not in json.dumps(obj.model_dump(), default=str)


# ============================================================================
# Embedding
# ============================================================================

def test_embedding_with_the_wrong_dimension_is_embedding_error(sleeps, log):
    emb, fake = _embedding([_vectors(3), _vectors(4)])
    with pytest.raises(EmbeddingError, match="dimensione 3, la config chiede 4"):
        emb.get_query_embedding("q")
    assert len(fake.requests) == 1 and sleeps == []
    (row,) = _rows(log)
    assert (row["kind"], row["role"], row["error"]) == ("embedding", "embedding",
                                                        "EmbeddingError")


def test_embedding_count_mismatch_is_embedding_error(sleeps):
    emb, fake = _embedding([_vectors(4)])
    with pytest.raises(EmbeddingError, match="1 vettori per 2 testi"):
        emb.get_text_embedding_batch(["a", "b"])
    assert len(fake.requests) == 1


@pytest.mark.parametrize("kind", ["408", "409", "503", "429", "connection", "timeout"])
def test_embedding_transient_failure_is_retried_then_embedding_error(kind, sleeps, log):
    errors = [_transient(kind) for _ in range(3)]
    emb, fake = _embedding(errors, max_retries=2)
    with pytest.raises(EmbeddingError, match="dopo 3 tentativi") as info:
        emb.get_text_embedding("t")
    assert info.value.__cause__ is errors[-1]
    assert len(fake.requests) == 3 and sleeps == [2.0, 4.0]
    assert [r["attempts"] for r in _rows(log)] == [1, 2, 3]


def test_embedding_without_vectors_is_retried(sleeps):
    empty = SimpleNamespace(data=[], model=None, provider=None, usage=None)
    emb, fake = _embedding([empty, _vectors(4)])
    assert emb.get_text_embedding("t") == [0.5] * 4
    assert len(fake.requests) == 2 and sleeps == [2.0]


@pytest.mark.parametrize("code, body", [(400, None), (401, None), (402, None), (404, None),
                                        (403, KEY_LIMIT), (403, MODERATION)])
def test_embedding_non_transient_error_is_embedding_error_at_once(code, body, sleeps):
    emb, fake = _embedding([_status(code, body=body), _vectors(4)])
    with pytest.raises(EmbeddingError, match="ha rifiutato"):
        emb.get_text_embedding("t")
    assert len(fake.requests) == 1 and sleeps == []


def _embedding_response(data):
    return SimpleNamespace(data=data, model="google/gemini-embedding-2", provider="Google",
                           usage=None)


def _malformed_embedding(kind: str):
    item = SimpleNamespace
    return {
        "html": lambda: "<html>bad gateway</html>",
        "no-data-field": lambda: SimpleNamespace(model="m"),
        "data-int": lambda: _embedding_response(7),
        "item-none": lambda: _embedding_response([None]),
        "no-embedding": lambda: _embedding_response([item(index=0)]),
        "vector-none": lambda: _embedding_response([item(embedding=None)]),
        "vector-str": lambda: _embedding_response([item(embedding="0.5,0.5,0.5,0.5")]),
        "component-none": lambda: _embedding_response([item(embedding=[0.5, None, 0.5, 0.5])]),
        "component-str": lambda: _embedding_response([item(embedding=[0.5, "0.5", 0.5, 0.5])]),
        "component-bool": lambda: _embedding_response([item(embedding=[0.5, True, 0.5, 0.5])]),
        "component-nan": lambda: _embedding_response([item(embedding=[0.5, float("nan"), 0, 0])]),
        "component-inf": lambda: _embedding_response([item(embedding=[float("inf"), 0, 0, 0])]),
        "null-vector": lambda: _embedding_response([item(embedding=[0.0, 0, -0.0, 0])]),
        "another-text": lambda: _embedding_response([item(embedding=[0.5] * 4, index=1)]),
    }[kind]()


MALFORMED_EMBEDDING = ["html", "no-data-field", "data-int", "item-none", "no-embedding",
                       "vector-none", "vector-str", "component-none", "component-str",
                       "component-bool", "component-nan", "component-inf", "null-vector",
                       "another-text"]


@pytest.mark.parametrize("kind", MALFORMED_EMBEDDING)
def test_malformed_embedding_response_is_retried_then_embedding_error(kind, sleeps, log):
    emb, fake = _embedding([_malformed_embedding(kind) for _ in range(3)], max_retries=2)
    with pytest.raises(EmbeddingError, match="dopo 3 tentativi") as info:
        emb.get_text_embedding("t")
    assert isinstance(info.value.__cause__, BadResponse)
    assert len(fake.requests) == 3 and sleeps == [2.0, 4.0]
    assert [r["error"] for r in _rows(log)] == ["BadResponse"] * 3


def test_every_vector_goes_to_its_text(sleeps):
    """L'ordine è quello di ``index``, non quello di arrivo."""
    def reply(*places):
        return _embedding_response([SimpleNamespace(embedding=[place, 1.0, 0, 0], index=place)
                                    for place in places])

    emb, fake = _embedding([reply(2, 0, 1), reply(0, 0, 1), reply(0, 1, 2)])
    for requests in (1, 3):  # la seconda volta un indice doppio: si ritenta
        assert emb.get_text_embedding_batch(["a", "b", "c"]) == [
            [place, 1.0, 0, 0] for place in (0, 1, 2)]
        assert len(fake.requests) == requests


def test_malformed_then_valid_embedding_returns_the_vector(sleeps):
    emb, fake = _embedding([_malformed_embedding("component-none"), _vectors(4)])
    assert emb.get_text_embedding("t") == [0.5] * 4
    assert len(fake.requests) == 2
