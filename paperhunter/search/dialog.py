"""Le domande a chi ha lanciato il comando."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

YES = frozenset({"s", "sì", "si", "y", "yes"})  # anche come lo dice chi non parla italiano


def possible(args: argparse.Namespace) -> bool:
    """Vero se si può chiedere: c'è un terminale, e non si è detto ``--yes``."""
    return not args.yes and sys.stdin.isatty() and sys.stdout.isatty()


def ask(question: str, proposed: str = "") -> str:
    """La risposta; Invio accetta la proposta. Ctrl-D ferma il comando, come Ctrl-C."""
    try:
        return input(question + (f" [{proposed}]: " if proposed else ": ")).strip() or proposed
    except EOFError:
        raise KeyboardInterrupt from None


def agree(question: str) -> bool:
    return choose(f"{question} (s/n)", ("s", "n", "y")) != "n"


def choose(question: str, answers: Sequence[str]) -> str:
    """Una di queste risposte, d'una lettera, anche detta per intero; la prima è la proposta."""
    while (answer := ask(question, answers[0]).lower()[:1]) not in answers:
        pass
    return answer
