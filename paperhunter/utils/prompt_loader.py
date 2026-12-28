"""Carica i prompt template dai file elencati in ``prompts/REGISTRY.yaml``.

Il registro (blocco → file → stato → versione) è la fonte unica: i file letti sono
quelli sotto ``files:``, e ogni blocco dichiarato sotto ``blocks:`` deve stare nel file
indicato (e viceversa).

Un prompt vale per ogni tema: dove serve quello del survey c'è ``{topic}``, e ``{scope}`` dove
servono i suoi confini. Li riempie ``get_prompt``, dalle impostazioni (``survey``).

Uso::

    from paperhunter.utils.prompt_loader import get_prompt

    prompt = get_prompt("WRITER_PROMPT").format(title=title, ...)
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

# I file si trovano in <project_root>/prompts/
_PROMPTS_DIR = Path(__file__).resolve().parent.parent.parent / "prompts"
_REGISTRY_FILE = _PROMPTS_DIR / "REGISTRY.yaml"
_SCOPE = " What the survey covers, in the words of who asked for it: {}"


def _parse_prompt_file(path: Path) -> dict[str, str]:
    """Parsa un file prompts, ritornando ``{KEY: template_text}``."""
    content = path.read_text(encoding="utf-8")
    prompts: dict[str, str] = {}
    current_key: str | None = None
    current_lines: list[str] = []

    for line in content.split("\n"):
        # Top-level heading = prompt delimiter (# KEY but NOT ## subheading)
        if line.startswith("# ") and not line.startswith("## "):
            if current_key is not None:
                prompts[current_key] = "\n".join(current_lines).strip()
            current_key = line[2:].strip()
            current_lines = []
        elif current_key is not None:
            current_lines.append(line)

    # Ultimo prompt
    if current_key is not None:
        prompts[current_key] = "\n".join(current_lines).strip()
    return prompts


@lru_cache(maxsize=1)
def _load_registry() -> dict[str, Any]:
    """Legge ``REGISTRY.yaml``; ``{}`` se manca."""
    if not _REGISTRY_FILE.exists():
        logger.warning("Registro prompt non trovato: %s", _REGISTRY_FILE)
        return {}
    return yaml.safe_load(_REGISTRY_FILE.read_text(encoding="utf-8")) or {}


@lru_cache(maxsize=1)
def _load_prompts() -> dict[str, str]:
    """Carica tutti i file del registro, ritornando ``{KEY: template_text}``.

    Raises
    ------
    ValueError
        Se il registro e i file non coincidono (blocco mancante, blocco non registrato,
        chiave duplicata tra file).
    """
    registry = _load_registry()
    if not registry:
        return {}

    prompts: dict[str, str] = {}
    owner: dict[str, str] = {}
    for fname in registry.get("files", []):
        path = _PROMPTS_DIR / fname
        if not path.exists():
            raise ValueError(f"File prompt del registro non trovato: {path}")
        for key, text in _parse_prompt_file(path).items():
            if key in prompts:
                raise ValueError(f"Prompt '{key}' definito in {owner[key]} e in {fname}")
            prompts[key] = text
            owner[key] = fname

    blocks: dict[str, dict[str, Any]] = registry.get("blocks", {})
    missing = sorted(k for k, b in blocks.items() if owner.get(k) != b.get("file"))
    unregistered = sorted(set(prompts) - set(blocks))
    if missing or unregistered:
        raise ValueError(
            f"Registro prompt incoerente con i file: blocchi non nel file indicato {missing}; "
            f"blocchi nei file ma non nel registro {unregistered}"
        )

    logger.debug("Caricati %d prompt da %d file", len(prompts), len(registry.get("files", [])))
    return prompts


def get_prompt(key: str) -> str:
    """Ritorna il template di un prompt per chiave, col tema del survey già scritto.

    Il testo ritornato contiene placeholder ``{...}`` da riempire con ``.format()``.

    Raises
    ------
    KeyError
        Se la chiave non esiste nei file prompts.
    ConfigError
        Se il prompt parla del tema del survey, e non è scritto in nessun posto.
    """
    prompts = _load_prompts()
    if key not in prompts:
        available = ", ".join(sorted(prompts.keys()))
        raise KeyError(f"Prompt '{key}' non trovato. Disponibili: {available}")
    return _about(prompts[key])


def _about(text: str) -> str:
    """``text`` col tema del survey; le graffe del tema restano tali anche dopo ``.format()``."""
    if "{topic}" not in text and "{scope}" not in text:
        return text
    from paperhunter.config import settings  # quelle di adesso: ``--config`` le ricarica

    scope = settings.survey.scope
    for name, said in (("{topic}", settings.topic), ("{scope}", scope and _SCOPE.format(scope))):
        text = text.replace(name, said.replace("{", "{{").replace("}", "}}"))
    return text
