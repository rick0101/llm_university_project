"""Il logging della CLI, le barre di avanzamento e i messaggi a video (``logging`` di config.yaml).

Nessun testo si legge come formato di Rich: i messaggi nominano chiavi (``[smith2023attack]``) e
citano i paper (``[/INST]``), che Rich prenderebbe per comandi suoi, togliendoli dal messaggio o
sollevando ``MarkupError``.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, Optional

from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text

console = Console(stderr=True)

_PLAIN = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                           datefmt="%Y-%m-%d %H:%M:%S")
_initialized = False


def setup_logging(level: str | None = None) -> None:
    """Configura il logging una volta sola, come dice la config; ``level`` vale più del suo.

    Un file di log che non si può scrivere è un avviso: il comando gira lo stesso.
    """
    global _initialized
    if _initialized:
        return
    _initialized = True
    from paperhunter.config import settings

    if settings.logging.rich_enabled:
        handler: logging.Handler = RichHandler(console=console, rich_tracebacks=True, markup=False)
        handler.setFormatter(logging.Formatter("%(message)s"))
    else:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(_PLAIN)
    root = logging.getLogger()
    root.setLevel(level or settings.logging.level)
    root.handlers = [handler]

    if settings.logging.log_file:
        path = Path(settings.logging.log_file)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            to_file = logging.FileHandler(path, encoding="utf-8")
        except OSError as exc:
            root.warning("Nessun file di log (%s)", exc)
        else:
            to_file.setFormatter(_PLAIN)
            root.addHandler(to_file)

    # «openai» a DEBUG scrive le richieste intere: i testi dei paper finirebbero nel log.
    for noisy in ("openai", "httpx", "httpcore", "urllib3", "asyncio", "qdrant_client"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Il logger di un modulo, col logging configurato."""
    setup_logging()
    return logging.getLogger(name)


def progress_bar(iterable: Iterable, description: str, total: Optional[int] = None) -> Iterator:
    """Gli elementi di ``iterable``, con una barra di avanzamento (se la config la vuole)."""
    from paperhunter.config import settings

    if not settings.logging.show_progress_bars:
        yield from iterable
        return
    if total is None and hasattr(iterable, "__len__"):
        total = len(iterable)
    with Progress(SpinnerColumn(), TextColumn("[bold blue]{task.description}"),
                  BarColumn(bar_width=40), MofNCompleteColumn(), TaskProgressColumn(),
                  TimeElapsedColumn(), TimeRemainingColumn(), console=console) as progress:
        task = progress.add_task(description, total=total)
        for item in iterable:
            yield item
            progress.advance(task)


def print_table(title: str, data: dict[str, Any] | list[dict[str, Any]]) -> None:
    """Una tabella: campo e valore per un dizionario, una colonna per chiave per una lista."""
    table = Table(title=Text(title), header_style="bold magenta")
    if isinstance(data, dict):
        columns, rows = ["Campo", "Valore"], [list(pair) for pair in data.items()]
    else:
        columns = list(data[0]) if data else ["Nessun dato"]
        rows = [[row.get(name, "") for name in columns] for row in data]
    for name in columns:
        table.add_column(Text(name), style="cyan")
    for row in rows:
        table.add_row(*(Text(str(value)) for value in row))
    console.print(table)


def print_panel(title: str, content: str, style: str = "bold green") -> None:
    """Un riquadro."""
    console.print(Panel(Text(content), title=Text(title), border_style=style))


def print_success(message: str) -> None:
    """Un passo riuscito."""
    _say("✓", "bold green", message)


def print_error(message: str) -> None:
    """Un errore."""
    _say("✗", "bold red", message)


def print_warning(message: str) -> None:
    """Un avviso."""
    _say("⚠", "bold yellow", message)


def _say(sign: str, style: str, message: str) -> None:
    console.print(Text.assemble((sign, style), " ", message))
