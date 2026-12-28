"""Consumo di token dei run: ``paperhunter usage`` e la riga di fine comando.

Legge ``calls.jsonl`` dei run con il contratto ``call/1`` (``CallRecord``): una riga che non lo
rispetta non si conta (si riporta quante sono). Per ruolo: richieste, token d'ingresso (di cui
in cache), d'uscita (di cui di ragionamento), costo in USD e righe senza costo (la spesa è
allora un limite inferiore); un token null vale 0 e la riga si conta tra quelle senza token. Le
righe del ripiego locale (vettore zero, ``call_log.LOCAL_FALLBACK_MODEL``) non sono richieste:
si contano a parte.

Proiezione (``usage --model SLUG``): il costo delle stesse richieste chat ai prezzi base del
listino di OpenRouter di un altro modello (``cost_meter.base_price_for``: né fasce di
``overrides`` né prezzi dei provider): stessi token, token in cache al prezzo pieno d'ingresso,
embedding esclusi. È una stima: un altro modello conta i token con il suo tokenizer e scrive
risposte di lunghezza diversa.

Sola lettura: i run si cercano sotto la cartella dei run con la regola dei link
(``checkpoints.locate_run``); un id che non indica un run è ``ConfigError`` (exit 2), un
``calls.jsonl`` che è un link o non è un file, o una somma dei costi che trabocca, è ``DataError``
(exit 4).
"""

from __future__ import annotations

import math
import os
import stat
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from paperhunter.errors import ConfigError, DataError
from paperhunter.models import CallRecord
from paperhunter.runs.manifest import CALLS_NAME
from paperhunter.utils.call_log import LOCAL_FALLBACK_MODEL


def _sum(costs: list[float]) -> float:
    """Somma esatta dei costi; una somma che trabocca è ``DataError``."""
    try:
        return math.fsum(costs)
    except OverflowError as exc:
        # i costi di call/1 sono finiti: fsum trabocca solo sollevando OverflowError
        raise DataError("calls.jsonl: la somma dei costi trabocca.") from exc


@dataclass
class Usage:
    """Totali di un gruppo di righe ``call/1``."""

    requests: int = 0
    prompt: int = 0
    cached: int = 0
    completion: int = 0
    reasoning: int = 0
    costs: list[float] = field(default_factory=list)
    without_cost: int = 0
    without_tokens: int = 0
    lesser: int = 0  # fatte con meno ragionamento: ripieghi e continuazioni
    # Ripieghi locali (vettore zero): righe senza richiesta, fuori dai totali.
    local: int = 0
    # Solo le righe chat: la base della proiezione.
    chat_requests: int = 0
    chat_prompt: int = 0
    chat_completion: int = 0
    chat_costs: list[float] = field(default_factory=list)
    chat_without_cost: int = 0

    @property
    def cost(self) -> float:
        return _sum(self.costs)

    @property
    def chat_cost(self) -> float:
        return _sum(self.chat_costs)

    def add(self, row: CallRecord) -> None:
        if row.model_requested == LOCAL_FALLBACK_MODEL:
            self.local += 1
            return
        tokens = row.tokens
        self.requests += 1
        prompt, completion = tokens.prompt or 0, tokens.completion or 0
        self.prompt += prompt
        self.cached += tokens.cached or 0
        self.completion += completion
        self.reasoning += tokens.reasoning or 0
        self.lesser += bool(row.fallback or row.continuation)
        if tokens.prompt is None or (row.kind == "chat" and tokens.completion is None):
            self.without_tokens += 1
        if row.cost is None:
            self.without_cost += 1
        else:
            self.costs.append(float(row.cost))
        if row.kind == "chat":
            self.chat_requests += 1
            self.chat_prompt += prompt
            self.chat_completion += completion
            if row.cost is None:
                self.chat_without_cost += 1
            else:
                self.chat_costs.append(float(row.cost))

    def merge(self, other: Usage) -> None:
        for name in ("requests", "prompt", "cached", "completion", "reasoning", "without_cost",
                     "without_tokens", "lesser", "local", "chat_requests", "chat_prompt",
                     "chat_completion", "chat_without_cost"):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        self.costs.extend(other.costs)
        self.chat_costs.extend(other.chat_costs)


@dataclass
class UsageReport:
    """Consumo di uno o più run: per ruolo e per stadio (comando), righe non valide."""

    runs: list[str] = field(default_factory=list)
    roles: dict[str, Usage] = field(default_factory=dict)
    stages: dict[str, Usage] = field(default_factory=dict)
    models: set[str] = field(default_factory=set)
    invalid: int = 0

    def add(self, row: CallRecord) -> None:
        self.roles.setdefault(row.role, Usage()).add(row)
        self.stages.setdefault(row.stage, Usage()).add(row)
        if row.model_requested != LOCAL_FALLBACK_MODEL:
            self.models.add(row.model_requested)

    @property
    def total(self) -> Usage:
        out = Usage()
        for usage in self.roles.values():
            out.merge(usage)
        return out


def _lesser(report: UsageReport) -> str:
    """Quante risposte sono state chieste con meno ragionamento, per ruolo; vuoto se nessuna."""
    return ", ".join(f"{name} {usage.lesser}" for name, usage in sorted(report.roles.items())
                     if usage.lesser)


def read_calls(path: Path, report: Optional[UsageReport] = None) -> UsageReport:
    """Aggiunge a ``report`` le righe ``call/1`` di ``path`` (un file assente: nessuna riga).

    Raises:
        DataError: ``path`` è un link o non è un file regolare.
    """
    report = report if report is not None else UsageReport()
    path = Path(path)
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError:
        return report
    if not stat.S_ISREG(mode):
        raise DataError(f"{path} non è un file regolare (un link non si segue): non letto.")
    for line in path.read_bytes().split(b"\n"):
        if not line.strip():
            continue
        try:
            report.add(CallRecord.from_line(line))
        except ValueError:
            report.invalid += 1
    return report


def run_calls_path(run_id: str, base: Optional[Path] = None) -> Path:
    """``calls.jsonl`` del run ``run_id``.

    Raises:
        ConfigError: l'id non indica un run (non valido, assente, un link, non una cartella).
    """
    from paperhunter.runs import checkpoints

    run_dir, problem = checkpoints.locate_run(run_id, base)
    if problem is not None:
        raise ConfigError(f"Run {run_id!r} in {run_dir.parent}: {problem}.")
    return run_dir / CALLS_NAME


def collect(run_ids: Sequence[str], base: Optional[Path] = None) -> UsageReport:
    """Il consumo dei run indicati (ogni id una volta, nell'ordine dato)."""
    report = UsageReport()
    paths = [(run_id, run_calls_path(run_id, base)) for run_id in dict.fromkeys(run_ids)]
    for run_id, path in paths:
        report.runs.append(run_id)
        read_calls(path, report)
    return report


# ============================================================================
# Testo
# ============================================================================

def _tokens(total: int, part: int) -> str:
    return f"{total:,} ({part:,})"


def table(report: UsageReport) -> list[str]:
    """Righe della tabella per ruolo, con il totale."""
    head = (f"{'ruolo':<20} {'richieste':>9}  {'ingresso (in cache)':>24}  "
            f"{'uscita (ragionamento)':>24}  {'costo $':>12}  {'senza costo':>11}")
    lines = [head, "-" * len(head)]

    def row(name: str, u: Usage) -> str:
        return (f"{name:<20} {u.requests:>9,}  {_tokens(u.prompt, u.cached):>24}  "
                f"{_tokens(u.completion, u.reasoning):>24}  {u.cost:>12.6f}  "
                f"{u.without_cost:>11,}")

    for name in sorted(report.roles):
        if report.roles[name].requests:
            lines.append(row(name, report.roles[name]))
    lines.append("-" * len(head))
    lines.append(row("totale", report.total))
    return lines


def projection(report: UsageReport, slugs: Iterable[str]) -> list[str]:
    """Il costo delle stesse richieste chat ai prezzi base di listino di ogni modello (stima).

    Raises:
        ConfigError: modello assente dal listino o prezzo non valido.
        LLMUnavailable: listino irraggiungibile.
    """
    from paperhunter.llm import cost_meter

    chat_roles = {name: u for name, u in sorted(report.roles.items()) if u.chat_requests}
    total = report.total
    recorded = (f"Costo registrato delle stesse richieste chat: {total.chat_cost:.6f} $ "
                f"({total.chat_requests:,} richieste")
    if total.chat_without_cost:
        recorded += (f", {total.chat_without_cost:,} senza costo: il costo registrato è un "
                     "limite inferiore")
    lines = [
        "Proiezione (stima al prezzo base di listino di OpenRouter, senza fasce né prezzi dei "
        "provider: stesse richieste chat con gli stessi token; token in cache al prezzo pieno; "
        "embedding esclusi).",
        recorded + ").",
    ]
    for slug in dict.fromkeys(slugs):
        price = cost_meter.base_price_for(slug, "chat")
        parts = {name: price.project(u.chat_prompt, u.chat_completion, u.chat_requests)
                 for name, u in chat_roles.items()}
        detail = ", ".join(f"{name} {cost:.6f}" for name, cost in parts.items())
        lines.append(f"  {slug:<44} {math.fsum(parts.values()):>12.6f} $"
                     + (f"   ({detail})" if detail else ""))
    return lines


def report_lines(report: UsageReport) -> list[str]:
    """Intestazione, tabella e note del consumo."""
    total = report.total
    lines = [f"Consumo di token dei run: {', '.join(report.runs)}"]
    if report.models:
        lines.append(f"Modelli richiesti: {', '.join(sorted(report.models))}")
    lines.append("")
    lines.extend(table(report))
    notes = ["Costo in USD dalle risposte di OpenRouter; il tetto di spesa lo conta 1:1 in €."]
    if total.without_cost:
        notes.append(f"{total.without_cost} righe senza costo: la spesa è un limite inferiore.")
    if total.without_tokens:
        notes.append(f"{total.without_tokens} righe senza token (contati 0).")
    if total.lesser:
        notes.append(f"{total.lesser} richieste con meno ragionamento, perché la risposta era "
                     f"vuota o troncata: {_lesser(report)}.")
    if total.local:
        notes.append(f"{total.local} ripieghi locali (vettore zero): non sono richieste, "
                     "esclusi.")
    if report.invalid:
        notes.append(f"{report.invalid} righe non valide (non call/1), escluse.")
    return lines + [""] + notes


def summary_line(run_id: str, path: Path, *, stage: Optional[str] = None,
                 command_spent: Optional[float] = None, cap: Optional[float] = None,
                 source: str = "") -> Optional[str]:
    """La riga di fine comando: token e spesa del run; con ``stage`` anche la spesa del
    comando sul suo tetto (``command_spent`` dal misuratore, altrimenti i costi noti delle
    righe dello stadio). None se il run non ha richieste."""
    report = read_calls(path)
    total = report.total
    if not total.requests:
        return None
    line = (
        f"Run {run_id}: {total.requests:,} richieste; token d'ingresso {total.prompt:,} "
        f"(in cache {total.cached:,}), d'uscita {total.completion:,} (di ragionamento "
        f"{total.reasoning:,}); spesa del run {total.cost:.4f} $"
    )
    if total.without_cost:
        line += f" (limite inferiore: {total.without_cost} righe senza costo)"
    if total.lesser:
        line += f"; con meno ragionamento: {_lesser(report)}"
    if stage is not None:
        if command_spent is None:
            command_spent = report.stages.get(stage, Usage()).cost
        line += f"; {stage}: {command_spent:.4f} €"
        if cap is not None:
            line += " senza tetto" if math.isinf(cap) else f" su un tetto di {cap:.2f} €"
            line += f" ({source})" if source else ""
    return line + "."
