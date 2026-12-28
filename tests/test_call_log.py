"""Log delle chiamate (call/1) e richieste OpenRouter.

Nessuna rete né chiave reale: client e risposte sono finti. Le righe si rileggono col loro
contratto; che l'harness di valutazione legga le stesse lo prova ``tests/test_contracts_runs.py``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from paperhunter.contracts.runs import CallRecord
from paperhunter.llm.client import OpenRouterChat, OpenRouterEmbedding
from paperhunter.utils import call_log
from tests.fakes import streamed

SLUG = "deepseek/deepseek-v4.1-flash"


def _response(text, finish="stop", *, prompt=10, completion=20, reasoning=5, cost=0.001,
              model=SLUG + "-20260910", provider="DeepInfra", with_cost=True):
    usage = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "completion_tokens_details": {"reasoning_tokens": reasoning},
        "prompt_tokens_details": {"cached_tokens": 0},
    }
    if with_cost:
        usage["cost"] = cost
    message = SimpleNamespace(content=text)
    choice = SimpleNamespace(message=message, finish_reason=finish)
    return SimpleNamespace(
        choices=[choice], model=model, provider=provider,
        usage=SimpleNamespace(model_dump=lambda: dict(usage), **usage),
    )


class _FakeChat:
    def __init__(self, items):
        self.items = list(items)
        self.requests = []
        self.completions = self

    @property
    def chat(self):
        return self

    def create(self, **request):
        self.requests.append(request)
        item = self.items.pop(0)
        if isinstance(item, BaseException):
            raise item
        return streamed(item)


def _llm(items, thinking=True, role=None):
    llm = OpenRouterChat(model=SLUG, api_base="https://openrouter.ai/api/v1", api_key="test-key",
                         thinking_enabled=thinking, role=role)
    fake = _FakeChat(items)
    llm._client = fake
    return llm, fake


@pytest.fixture
def log(tmp_path):
    entry = call_log.configure("run_test", tmp_path / "calls.jsonl", default_stage="write")
    yield entry
    call_log.deactivate()


def _rows(path):
    return [CallRecord.from_line(line) for line in path.read_bytes().splitlines()]


def test_one_row_per_call_with_continuation_and_fallback(log):
    # Prima chiamata vuota (reasoning ha mangiato il budget) -> ripiego senza thinking ->
    # troncata ("length") -> continuazione.
    llm, _ = _llm([
        _response("", "length", prompt=100, completion=300, reasoning=300, cost=0.01),
        _response("inizio ", "length", prompt=100, completion=40, reasoning=0, cost=0.002),
        _response("fine.", "stop", prompt=140, completion=10, reasoning=0, cost=0.001),
    ], role="writer")
    out = llm.complete("p")
    assert out.text == "inizio fine."
    rows = _rows(log.path)
    assert len(rows) == 3
    assert [r.fallback for r in rows] == [None, True, None]
    assert [r.continuation for r in rows] == [None, None, True]
    assert all(r.role == "writer" and r.stage == "write" for r in rows)
    assert sum(r.tokens.prompt for r in rows) == 340
    assert sum(r.tokens.completion for r in rows) == 350
    # La somma delle righe include l'usage della prima chiamata (non si perde più).
    assert sum(r.cost for r in rows) == pytest.approx(0.013)
    # modello e provider vengono dalla risposta, non dalla config
    assert rows[0].model == SLUG + "-20260910" and rows[0].provider == "DeepInfra"
    assert rows[0].model_requested == SLUG


def test_failed_call_is_logged_with_error_type_only(log):
    llm, _ = _llm([TimeoutError("secret prompt text")])
    with pytest.raises(TimeoutError):
        llm._call_api("p")
    (row,) = _rows(log.path)
    assert row.error == "TimeoutError"
    assert row.tokens.prompt is None and row.cost is None and row.model is None
    assert "secret" not in log.path.read_text()


def test_a_provider_with_a_space_in_its_name_is_an_identifier(log):
    llm, _ = _llm([_response("x", provider="Amazon Bedrock")])
    llm.complete("domanda")
    assert _rows(log.path)[0].provider == "Amazon-Bedrock"


def test_missing_cost_and_provider_are_null_not_zero(log):
    llm, _ = _llm([_response("x", with_cost=False, provider=None)])
    llm._call_api("p")
    (row,) = _rows(log.path)
    assert row.cost is None and row.provider is None


@pytest.mark.parametrize("thinking", [True, False])
def test_every_openrouter_request_denies_data_collection(thinking):
    llm, _ = _llm([], thinking=thinking)
    for use_thinking in (True, False):
        request = llm._build_request("p", use_thinking)
        extra = request["extra_body"]
        assert extra["provider"] == {"data_collection": "deny"}
        assert extra["usage"] == {"include": True}
        assert "thinking" not in extra and "reasoning_effort" not in request
        assert ("effort" in extra["reasoning"]) is use_thinking


def test_embedding_requests_deny_and_log(log):
    emb = OpenRouterEmbedding(model_name="google/gemini-embedding-2", api_key="test-key",
                              dimensions=2)
    created = []

    def create(**request):
        created.append(request)
        data = [SimpleNamespace(embedding=[0.1, 0.2]) for _ in request["input"]]
        usage = SimpleNamespace(prompt_tokens=7, total_tokens=7, cost=0.0002)
        return SimpleNamespace(data=data, model="gemini-embedding-2", provider="Google",
                               usage=usage)

    emb._client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
    assert emb.get_text_embedding_batch(["a", "b"]) == [[0.1, 0.2], [0.1, 0.2]]
    assert created[0]["extra_body"] == {"provider": {"data_collection": "deny"}}
    (row,) = _rows(log.path)
    assert row.kind == "embedding" and row.tokens.prompt == 7 and row.cost == 0.0002
    assert row.role == "embedding"
    assert row.model == row.model_requested == "google/gemini-embedding-2"  # senza chi lo fa
    assert row.tokens.completion is None  # non riportato: null, non 0


def test_log_off_by_default_writes_nothing(tmp_path):
    call_log.deactivate()
    llm, _ = _llm([_response("x")])
    llm._call_api("p")
    assert not list(tmp_path.iterdir())


def test_no_secrets_or_prompts_in_rows(log):
    llm, _ = _llm([_response("risposta riservata")])
    llm._call_api("prompt riservato")
    text = log.path.read_text()
    assert "riservat" not in text and "test-key" not in text


def test_retry_wrapper_routes_openrouter_and_labels_role_from_instance(log):
    from paperhunter.utils.llm_factory import llm_call_with_retry

    llm, _ = _llm([_response("ok")], role="writer")
    assert llm_call_with_retry(llm, "p") == "ok"
    (row,) = _rows(log.path)
    assert row.role == "writer"
