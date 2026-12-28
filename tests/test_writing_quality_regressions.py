"""Il client con le risposte vuote o troncate di DeepSeek, e la pipeline con le sezioni che mancano:
una sezione non finita non diventa mai un survey."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from paperhunter.agents.state import (
    SectionDraft,
    SectionOutline,
    SectionStatus,
    create_initial_state,
)
from tests.fakes import streamed


def _completion(content: str | None, finish_reason: str, reasoning: str = ""):
    usage = SimpleNamespace(
        prompt_tokens=100,
        completion_tokens=200,
        total_tokens=300,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=190),
    )
    message = SimpleNamespace(content=content, reasoning_content=reasoning)
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    return streamed(SimpleNamespace(choices=[choice], usage=usage))


def _status_error(status: int):
    """Errore HTTP dell'SDK openai (stessa classe che l'SDK solleva per quel codice)."""
    import httpx
    import openai

    request = httpx.Request("POST", "https://openrouter.test/api/v1/chat/completions")
    response = httpx.Response(status, request=request)
    classes = {429: openai.RateLimitError, 503: openai.InternalServerError}
    return classes[status](f"HTTP {status}", response=response, body=None)


def test_deepseek_recovers_once_without_thinking_when_reasoning_exhausts_output():
    """A length+empty response gets one bounded non-thinking recovery, not blind retries."""
    from paperhunter.llm.client import OpenRouterChat

    client = MagicMock()
    client.chat.completions.create.side_effect = [
        _completion("", "length", reasoning="x" * 500),
        _completion("Recovered visible answer", "stop"),
    ]

    with patch("openai.OpenAI", return_value=client) as openai_cls:
        llm = OpenRouterChat(
            api_key="test-key",
            model="deepseek/deepseek-v4.1-flash",
            max_tokens=4096,
            thinking_enabled=True,
            reasoning_effort="high",
        )
        response = llm.complete("Write a grounded section")

    assert response.text == "Recovered visible answer"
    assert client.chat.completions.create.call_count == 2
    first_kwargs = client.chat.completions.create.call_args_list[0].kwargs
    recovery_kwargs = client.chat.completions.create.call_args_list[1].kwargs
    assert first_kwargs["extra_body"]["reasoning"] == {"effort": "high"}
    assert recovery_kwargs["extra_body"]["reasoning"] == {"enabled": False}
    # I tentativi sono del client OpenRouter: l'SDK non deve moltiplicarli.
    assert openai_cls.call_args.kwargs["max_retries"] == 0


def test_deepseek_empty_recovery_is_bounded_to_two_paid_calls():
    """An empty recovery is not a success: with no retries left it stops after two calls."""
    from paperhunter.errors import LLMUnavailable
    from paperhunter.llm.client import OpenRouterChat

    client = MagicMock()
    client.chat.completions.create.side_effect = [
        _completion("", "length", reasoning="x" * 500),
        _completion("", "length", reasoning=""),
    ]
    with patch("openai.OpenAI", return_value=client):
        llm = OpenRouterChat(api_key="test", max_tokens=4096, max_retries=0)
        with pytest.raises(LLMUnavailable, match="EmptyResponse"):
            llm.complete("write")

    assert client.chat.completions.create.call_count == 2


def test_deepseek_provider_retry_cap_overrides_large_caller_request(monkeypatch):
    """Legacy stages asking for 99 retries are capped by `openrouter.max_retries`."""
    from paperhunter.config import settings
    from paperhunter.errors import LLMUnavailable
    from paperhunter.llm.client import OpenRouterChat
    from paperhunter.utils.llm_factory import llm_call_with_retry

    monkeypatch.setattr(settings.openrouter, "max_retries", 2)

    class _Runaway(BaseException):
        """Oltre il tetto di chiamate: un ciclo dei tentativi senza limite fallisce subito."""

    calls = []

    def down(**request):
        calls.append(request)
        if len(calls) > 10:
            raise _Runaway("più di 10 richieste: il tetto dei tentativi non vale")
        raise _status_error(503)

    client = MagicMock()
    client.chat.completions.create.side_effect = down
    with (
        patch("openai.OpenAI", return_value=client),
        patch("paperhunter.llm.client._sleep") as sleep,
    ):
        llm = OpenRouterChat(api_key="test", max_retries=settings.openrouter.max_retries)
        with pytest.raises(LLMUnavailable, match="dopo 3 tentativi"):
            llm_call_with_retry(
                llm,
                "prompt",
                max_retries=99,
                base_delay=0.01,
                max_delay=0.01,
            )

    assert client.chat.completions.create.call_count == 3
    assert sleep.call_count == 2


def test_deepseek_never_returns_a_still_truncated_partial_section():
    """Bounded continuation must fail closed rather than export a fragment."""
    from paperhunter.llm.client import OpenRouterChat

    client = MagicMock()
    client.chat.completions.create.side_effect = [
        _completion("partial", "length"),
        _completion(" more", "length"),
    ]
    with patch("openai.OpenAI", return_value=client):
        llm = OpenRouterChat(
            api_key="test",
            model="deepseek/deepseek-v4.1-flash",
            max_tokens=4096,
            max_continuation_attempts=1,
        )
        with pytest.raises(RuntimeError, match="ancora troncato"):
            llm.complete("write")

    assert client.chat.completions.create.call_count == 2


def test_a_unit_needs_no_more_sources_than_its_papers(monkeypatch):
    from paperhunter.config import settings

    monkeypatch.setattr(settings.agents, "min_citations_per_section", 5)
    wanted = {n: SectionOutline(key="a", title="A", papers=["doi:1"] * n).min_sources
              for n in (0, 3, 9)}
    assert wanted == {0: 5, 3: 3, 9: 5}  # senza paper propri, quella della config


def test_assembly_readiness_is_fail_closed_for_missing_or_unverified_sections():
    """The Assembler may only consume every required, Critic-verified section."""
    from paperhunter.agents.assembler_agent import assemble

    outline = [
        SectionOutline(key="abstract", title="Abstract", section_type="abstract", order=0),
        SectionOutline(key="intro", title="Introduction", section_type="introduction", order=1),
        SectionOutline(key="body", title="Body", section_type="body", order=2),
    ]
    state = create_initial_state(outline=outline)
    state["sections"] = {
        "intro": SectionDraft(
            section_key="intro",
            title="Introduction",
            text="Draft only",
            status=SectionStatus.DRAFTED,
        ).to_dict(),
    }

    found = assemble(state)
    assert found["final_paper"] == "" and found["current_phase"] == "failed"
    assert "Body: not written" in found["errors"]
    assert any(error.startswith("Introduction: not verified") for error in found["errors"])
