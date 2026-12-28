"""Le risposte dei modelli: un oggetto JSON con un elenco."""

from __future__ import annotations

from typing import Any

from paperhunter.errors import LLMUnavailable
from paperhunter.llm import answers
from paperhunter.llm.client import OpenRouterChat, about_the_request


class Unusable(Exception):
    """Un rifiuto, una risposta troncata, o che non ha l'elenco chiesto."""


def listed(llm: OpenRouterChat, prompt: str, name: str) -> list[dict[str, Any]]:
    """Gli oggetti dell'elenco ``name`` nella risposta a ``prompt``.

    Raises:
        Unusable: la risposta non si può usare.
        LLMUnavailable: il servizio non risponde.
    """
    try:
        answer = llm.complete(prompt).text
    except (RuntimeError, LLMUnavailable) as exc:
        if isinstance(exc, LLMUnavailable) and not about_the_request(exc):
            raise
        raise Unusable(str(exc)) from exc
    try:
        found = answers.parsed(answer, rf'\{{\s*"{name}"')[name]
    except (ValueError, KeyError) as exc:
        raise Unusable(f"{type(exc).__name__}: {str(exc)[:200]}") from exc
    if not isinstance(found, list):
        raise Unusable(f"«{name}» non è un elenco")
    return [one for one in found if isinstance(one, dict)]
