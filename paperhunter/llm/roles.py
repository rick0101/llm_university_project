"""Ruoli dei client e modello di ciascun ruolo.

Il ruolo dice chi chiama: si passa a ``llm_factory.get_llm(ruolo)``, finisce nella riga
``call/1`` di ogni chiamata e sceglie il modello dalla config:

- chat: ``openrouter.role_models.get(ruolo, openrouter.chat_model)``. ``writer`` scrive le prime
  stesure del corpo, una per sottosezione; ``lead_writer`` quelle delle parti che parlano di tutto
  il survey (introduzione, sfide aperte, conclusione, abstract): quattro richieste, che possono
  andare a un modello più caro; ``reviser`` corregge le frasi di tutte, con tante richieste piccole;
- ``embedding``: ``embedding.model`` (non sta in ``role_models``).

Modulo foglia: importa solo ``paperhunter.errors``; la config si legge quando serve.
"""

from __future__ import annotations

from typing import Any

from paperhunter.errors import ConfigError

CHAT_ROLES: tuple[str, ...] = (
    "writer",
    "lead_writer",
    "reviser",
    "critic",
    "judge",
    "council",
    "relevance_filter",
    "cards",
    "planner",
)
# Un config vecchio può ancora nominarli.
REMOVED_ROLES = frozenset({"level1_summarizer", "assembler", "versioning"})
EMBEDDING_ROLE = "embedding"


def check_chat_role(role: str) -> str:
    """Il ruolo, se è un ruolo di chat noto; altrimenti ``ConfigError``."""
    if role not in CHAT_ROLES:
        raise ConfigError(
            f"Ruolo LLM sconosciuto: {role!r}. Ruoli di chat: {', '.join(CHAT_ROLES)}."
        )
    return role


def critics(settings: Any = None) -> tuple[str, ...]:
    """Chi giudica le citazioni di ``write``, nell'ordine: ``critic``, poi ``judge`` e ``council``
    se la config dà loro un modello."""
    if settings is None:
        from paperhunter.config import settings as current

        settings = current
    return ("critic", *(role for role in ("judge", "council")
                        if role in settings.openrouter.role_models))


def model_for_role(role: str, settings: Any = None) -> str:
    """Lo slug OpenRouter del ruolo, dalla config data (default: ``paperhunter.config.settings``).

    Raises:
        ConfigError: ruolo sconosciuto.
    """
    if settings is None:
        from paperhunter.config import settings as current

        settings = current
    if role == EMBEDDING_ROLE:
        return str(settings.embedding.model)
    check_chat_role(role)
    cfg = settings.openrouter
    return str(cfg.role_models.get(role, cfg.chat_model))
