"""Log delle chiamate LLM/embedding (schema ``call/1``).

Una riga JSON per chiamata in ``calls.jsonl``, scritta alla fine della chiamata (anche se
fallita). Lo schema è ``contracts/schemas/call-1.schema.json``, che legge anche l'harness di
valutazione: è un programma a parte, e qui non si importa.
Mai testo dei prompt, mai chiavi: solo modello/provider dalla risposta, token, costo.

Uso: ``configure(run_id, path)`` all'avvio; ``record_call(...)`` lo chiama il client
(``paperhunter.llm.client``) con il ruolo dell'istanza. Senza ``configure`` il log è spento.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional

SCHEMA_CALL = "call/1"
UNSCOPED = "unscoped"
# Modello delle righe del ripiego locale (vettore zero, ``free_local``): nessuna richiesta fatta.
LOCAL_FALLBACK_MODEL = "zero_vector_fallback"
_NAME_RE = re.compile(r"[a-z][a-z0-9_]*")
_ERROR_RE = re.compile(r"[^A-Za-z0-9_.:-]")

_lock = threading.Lock()


def _name(value: Optional[str], default: str = UNSCOPED) -> str:
    value = (value or "").strip().lower().replace("-", "_")
    return value if _NAME_RE.fullmatch(value) else default


class CallLog:
    """Stato del log di un run: percorso, ``run_id`` e stadio di chi non lo dichiara."""

    def __init__(self, run_id: str, path: Path, default_stage: str = UNSCOPED):
        self.run_id = run_id
        self.path = Path(path)
        self.default_stage = _name(default_stage)

    def append(self, row: dict[str, Any]) -> None:
        line = json.dumps(row, ensure_ascii=False, sort_keys=True)
        with _lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")


_active: Optional[CallLog] = None


def configure(run_id: str, path: Path | str, default_stage: str = UNSCOPED) -> CallLog:
    """Attiva il log per questo processo."""
    global _active
    _active = CallLog(run_id, Path(path), default_stage)
    return _active


def deactivate() -> None:
    global _active
    _active = None


def active() -> Optional[CallLog]:
    return _active


# --------------------------------------------------------------------------------------
# Costruzione della riga
# --------------------------------------------------------------------------------------
def _get(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _int_or_none(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    return int(value) if value >= 0 else None


def _cost_or_none(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) and value >= 0 else None


def _id_or_none(value: Any) -> Optional[str]:
    # Stesse regole di MODEL_RE del harness: un identificativo, mai testo libero.
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}", value):
        return value
    return None


def extract_usage(usage: Any) -> dict[str, Any]:
    """Token e costo da un oggetto/dict ``usage`` (OpenAI-compatibile, con ``cost`` OpenRouter).

    Un valore assente vale null (non 0): la riga non finge di sapere.
    """
    prompt = _int_or_none(_get(usage, "prompt_tokens"))
    completion = _int_or_none(_get(usage, "completion_tokens"))
    reasoning = _int_or_none(_get(_get(usage, "completion_tokens_details"), "reasoning_tokens"))
    cached = _int_or_none(_get(_get(usage, "prompt_tokens_details"), "cached_tokens"))
    return {
        "tokens": {"prompt": prompt, "completion": completion,
                   "reasoning": reasoning, "cached": cached},
        "cost": _cost_or_none(_get(usage, "cost")),
    }


def response_cost(response: Any, usage: Any = None) -> Optional[float]:
    """Costo dichiarato da una risposta (``usage.cost``, lo stesso della riga ``call/1``), o
    None se manca o non è un numero finito ≥ 0."""
    return extract_usage(usage if usage is not None else _get(response, "usage"))["cost"]


def provider_of(response: Any) -> Optional[str]:
    """Provider che ha servito la risposta (campo ``provider`` di OpenRouter), se dichiarato: «Amazon
    Bedrock» diventa ``Amazon-Bedrock``, perché un identificativo non ha spazi."""
    value = _get(response, "provider")
    if value is None:
        extra = getattr(response, "model_extra", None)
        value = extra.get("provider") if isinstance(extra, dict) else None
    return _id_or_none(value.strip().replace(" ", "-") if isinstance(value, str) else None)


def _model_of(response: Any, requested: str) -> Optional[str]:
    """Il modello che ha risposto. Google dà ``gemini-embedding-2`` a chi ha chiesto
    ``google/gemini-embedding-2``: è lo stesso, e si scrive come lo si è chiesto."""
    model = _id_or_none(_get(response, "model"))
    return requested if model and requested.partition("/")[2] == model else model


def record_call(
    *,
    kind: str,
    model_requested: str,
    role: Optional[str] = None,
    response: Any = None,
    usage: Any = None,
    finish_reason: Optional[str] = None,
    started: float,
    continuation: bool = False,
    fallback: bool = False,
    error: Optional[BaseException] = None,
    attempts: int = 1,
    free_local: bool = False,
) -> Optional[dict[str, Any]]:
    """Scrive una riga ``call/1`` se il log è attivo; restituisce la riga (o None).

    ``response`` fornisce ``model`` e ``provider`` effettivi (null = "non dichiarato").
    ``role``: il ruolo del client che chiama.
    ``free_local``: chiamata locale gratuita, costo 0 invece di null.
    """
    log = _active
    if log is None:
        return None
    parts = extract_usage(usage if usage is not None else _get(response, "usage"))
    if free_local and parts["cost"] is None:
        parts["cost"] = 0.0
    row: dict[str, Any] = {
        "schema": SCHEMA_CALL,
        "ts": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_id": log.run_id,
        "stage": log.default_stage,
        "role": _name(role),
        "kind": kind,
        "tier": None,  # campo di ``call/1``: qui non ci sono fasce di modelli
        "model_requested": model_requested,
        "model": _model_of(response, model_requested),
        "provider": provider_of(response),
        "tokens": parts["tokens"],
        "cost": parts["cost"],
        "finish_reason": finish_reason or None,
        "latency_ms": max(0.0, round((time.monotonic() - started) * 1000.0, 1)),
        "attempts": max(1, int(attempts)),
    }
    if continuation:
        row["continuation"] = True
    if fallback:
        row["fallback"] = True
    if error is not None:
        row["error"] = (_ERROR_RE.sub("", type(error).__name__) or "Error")[:64]
    log.append(row)
    return row


# --------------------------------------------------------------------------------------
# Che cosa c'è in calls.jsonl, per il manifest del run
# --------------------------------------------------------------------------------------
def models_entries(models) -> Optional[list[dict[str, Any]]]:
    """Voci ``models`` del manifest da tuple (ruolo, tier, richiesto, effettivo, provider)."""
    out = []
    for role, tier, requested, effective, provider in models:
        entry: dict[str, Any] = {"requested": requested, "effective": effective,
                                 "provider": provider}
        if role != UNSCOPED:
            entry["role"] = role
        if tier:
            entry["tier"] = tier
        if "role" not in entry and "tier" not in entry:
            entry["role"] = UNSCOPED
        out.append(entry)
    return out or None


def refused(role: str) -> bool:
    """Se nel run attivo il modello di questo ruolo ha già rifiutato qualcosa, anche in un avvio
    precedente."""
    if _active is None or not _active.path.is_file():
        return False
    with open(_active.path, encoding="utf-8", errors="replace") as lines:
        return any('"LLMRefusal"' in line and f'"role": "{role}"' in line for line in lines)


def summarize_calls(path: Path | str) -> dict[str, Any]:
    """Spesa, righe e modelli effettivi da un ``calls.jsonl`` (righe illeggibili ignorate).

    ``cost`` somma i costi noti (math.fsum); ``rows_without_cost`` > 0 = limite inferiore.
    """
    costs: list[float] = []
    rows = without = 0
    models: dict[tuple, None] = {}
    p = Path(path)
    if p.exists():
        for line in p.read_text(encoding="utf-8", errors="replace").split("\n"):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                cost = row.get("cost")
                model, provider = row.get("model"), row.get("provider")
                rows += 1
                if isinstance(cost, (int, float)) and not isinstance(cost, bool) \
                        and math.isfinite(cost) and cost >= 0:
                    costs.append(float(cost))
                else:
                    without += 1
                if model and provider:
                    models[(_name(row.get("role")), row.get("tier"), row["model_requested"],
                            model, provider)] = None
            except (ValueError, AttributeError, KeyError):
                continue
    return {"cost": math.fsum(costs), "rows": rows, "rows_without_cost": without,
            "models": list(models)}
