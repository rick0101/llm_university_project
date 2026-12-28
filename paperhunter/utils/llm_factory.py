"""Adattatore tra la pipeline e il client OpenRouter (``paperhunter.llm``).

- ``get_llm(ruolo, **override)``: chat OpenRouter del ruolo, con il modello del ruolo dalla
  config (``openrouter.role_models``, poi ``openrouter.chat_model``) e i parametri di
  ``openrouter:``; override ammessi: ``max_tokens``, ``timeout_seconds``,
  ``thinking_enabled``, ``reasoning_effort``. Ruolo sconosciuto → ``ConfigError``.
- ``get_embedding_model()``: embedding OpenRouter (``embedding.model``), vettori di
  ``qdrant.embedding_dimension`` componenti.
- ``llm_call_with_retry(llm, prompt, max_retries=...)``: il testo di una chiamata. I tentativi
  sono del client: qui si passa solo il tetto della chiamata (mai sopra
  ``openrouter.max_retries``). Un oggetto che non è un ``OpenRouterChat`` (i doppioni dei
  test) risponde con ``llm.complete(prompt)``.

Un guasto di OpenRouter dopo i tentativi è ``LLMUnavailable`` (exit 3): ferma il comando; un
``write`` si riprende con ``--resume``. Nessun ripiego su un guasto.

Uso::

    from paperhunter.utils.llm_factory import get_llm, llm_call_with_retry

    llm = get_llm("writer", max_tokens=4096, thinking_enabled=False)
    text = llm_call_with_retry(llm, "Riassumi in una frase:", max_retries=2)
"""

from __future__ import annotations

from typing import Any, Optional

from paperhunter.errors import ConfigError
from paperhunter.llm.client import OpenRouterChat, OpenRouterEmbedding
from paperhunter.llm.roles import EMBEDDING_ROLE, check_chat_role, model_for_role

__all__ = ["get_llm", "get_embedding_model", "llm_call_with_retry"]


def _api_key(settings: Any) -> str:
    """La chiave OpenRouter dalla config (mai nei log né nei messaggi)."""
    key = settings.openrouter_api_key
    if not key:
        raise ConfigError(
            "OPENROUTER_API_KEY non configurata: impostala nell'ambiente o nel file .env."
        )
    return str(key)


def get_llm(
    role: str,
    *,
    max_tokens: Optional[int] = None,
    timeout_seconds: Optional[float] = None,
    thinking_enabled: Optional[bool] = None,
    reasoning_effort: Optional[str] = None,
) -> OpenRouterChat:
    """La chat OpenRouter del ruolo ``role`` (vedi ``paperhunter.llm.roles``).

    Raises:
        ConfigError: ruolo sconosciuto o ``OPENROUTER_API_KEY`` mancante.
    """
    from paperhunter.config import settings

    check_chat_role(role)
    cfg = settings.openrouter
    return OpenRouterChat(
        role=role,
        model=model_for_role(role, settings),
        api_base=cfg.api_base,
        api_key=_api_key(settings),
        max_tokens=max_tokens or cfg.role_max_output_tokens.get(role, cfg.max_output_tokens),
        timeout=timeout_seconds or cfg.timeout,
        max_retries=cfg.max_retries,
        thinking_enabled=cfg.thinking_enabled if thinking_enabled is None else thinking_enabled,
        reasoning_effort=reasoning_effort or cfg.role_efforts.get(role, cfg.reasoning_effort),
        max_continuation_attempts=cfg.max_continuation_attempts,
        patience=60.0 * cfg.outage_minutes,
        provider_sort=cfg.provider_sort,
    )


def get_embedding_model(embed_batch_size: int = 100) -> OpenRouterEmbedding:
    """L'embedding OpenRouter della config (ruolo ``embedding``).

    Raises:
        ConfigError: ``OPENROUTER_API_KEY`` mancante.
    """
    from paperhunter.config import settings

    return OpenRouterEmbedding(
        model_name=model_for_role(EMBEDDING_ROLE, settings),
        api_base=settings.openrouter.api_base,
        api_key=_api_key(settings),
        dimensions=settings.qdrant.embedding_dimension,
        max_retries=settings.openrouter.max_retries,
        patience=60.0 * settings.openrouter.outage_minutes,
        embed_batch_size=embed_batch_size,
    )


def llm_call_with_retry(
    llm: Any,
    prompt: str,
    max_retries: Optional[int] = None,
    base_delay: float = 2.0,
    max_delay: float = 120.0,
) -> str:
    """Il testo della risposta di ``llm`` a ``prompt``.

    Con un ``OpenRouterChat`` i tentativi sui guasti transitori sono del client: fino a
    ``min(max_retries, openrouter.max_retries)`` (``None``: il tetto della config), attese
    esponenziali da ``base_delay`` a ``max_delay``; poi ``LLMUnavailable``.

    Raises:
        LLMUnavailable: OpenRouter giù dopo i tentativi o errore dell'API non transitorio.
        LLMRefusal: rifiuto del modello (non tipizzato).
        RuntimeError: risposta ancora troncata dopo le continuazioni (non tipizzato).
    """
    if isinstance(llm, OpenRouterChat):
        response = llm.complete(
            prompt, max_retries=max_retries, base_delay=base_delay, max_delay=max_delay,
        )
        return response.text
    # Doppione dei test: nessun protocollo del client (tentativi, log, recupero).
    return str(llm.complete(prompt))
