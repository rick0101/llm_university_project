"""I test che leggono i file del programma con l'harness di valutazione (``eval/``), che è un
programma a parte: dove non c'è si saltano. Non è un file di test."""

from __future__ import annotations

from types import ModuleType

import pytest


def harness(module: str) -> ModuleType:
    """Un modulo di ``eval``; se non c'è, il test si salta."""
    return pytest.importorskip(f"eval.{module}", reason="ci vuole l'harness di valutazione")
