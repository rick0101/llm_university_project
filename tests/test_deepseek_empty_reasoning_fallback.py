"""Regression coverage for DeepSeek responses exhausted by hidden reasoning (via OpenRouter)."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from paperhunter.llm.client import OpenRouterChat
from paperhunter.utils import llm_factory
from tests.fakes import streamed


def _response(text: str, finish_reason: str):
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=20, total_tokens=30)
    message = SimpleNamespace(content=text)
    return streamed(SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish_reason)], usage=usage
    ))


def test_retry_wrapper_does_not_duplicate_model_level_empty_reasoning_recovery():
    """L'adattatore accetta il testo già recuperato da OpenRouterChat.complete()."""
    client = MagicMock()
    client.chat.completions.create.side_effect = [
        _response("", "length"),
        _response('[{"key":"intro"}]', "stop"),
    ]
    with patch("openai.OpenAI", return_value=client):
        llm = OpenRouterChat(api_key="test", thinking_enabled=True, max_retries=0)
        result = llm_factory.llm_call_with_retry(
            llm,
            "produce a JSON outline",
            max_retries=0,
            base_delay=0,
            max_delay=0,
        )

    assert result == '[{"key":"intro"}]'
    # Una richiesta con il thinking e un solo recupero senza: l'adattatore non ne aggiunge.
    assert client.chat.completions.create.call_count == 2
