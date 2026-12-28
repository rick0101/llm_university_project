"""
Contratti v4, tema run.

Quattro documenti. Il primo lo legge anche l'harness di valutazione, un programma a parte che non è
in questa repo:
- ``CallRecord`` = ``call/1``: una riga di ``calls.jsonl`` per chiamata LLM o embedding. Rispecchia
  lo schema e i controlli dell'harness in modo stretto e senza perdite: le righe scritte da
  ``paperhunter.utils.call_log.record_call`` si rileggono e si riscrivono identiche byte per byte;
  una riga che l'harness accetta torna con lo stesso valore (un facoltativo null vale come
  assente). Unica eccezione: una stringa con un surrogato isolato scritto come escape
  (``"\\ud800"``) è accettata dall'harness e rifiutata qui (pydantic non accetta surrogati
  isolati); ``call_log`` non può scriverla, perché scrive in UTF-8 con Unicode letterale. I byte
  si leggono in UTF-8 stretto, senza BOM, come nell'harness.
- ``RunManifest`` = ``run_manifest/1``: il manifest del run della CLI
  (``paperhunter.runs``), con un elemento di ``starts`` per ogni avvio dello stesso run.
- ``RunCheckpoint`` = ``checkpoint/1``: un checkpoint di un run
  (``output/runs/<run_id>/checkpoints/``, scritto da ``paperhunter.runs.checkpoints``): la busta
  con ordine e chiave attorno allo stato della pipeline o a una sezione del Writer.
- ``Coverage`` = ``coverage/1``: fin dove l'ingest ha portato ogni documento del catalogo
  (``output/runs/<run_id>/coverage.json``).

Parti: ``CallTokens`` (``call/1``);
``RunGit``, ``RunStart``, ``RunCalls``, ``RunModelEntry`` (``run_manifest/1``);
``CheckpointKey`` (``checkpoint/1``); ``StageCoverage``, ``DocumentFailure`` (``coverage/1``).

Le regole dell'harness sono replicate qui, senza importarlo; dove c'è, un test le confronta con le
sue riga per riga. Importa solo la libreria standard, pydantic e ``paperhunter.contracts._base``.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import re
from typing import Annotated, Any, ClassVar, Literal, Optional, Union, get_args

from pydantic import (
    AfterValidator,
    ConfigDict,
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    StrictFloat,
    StrictInt,
    StringConstraints,
    model_serializer,
    model_validator,
)
from paperhunter.contracts._base import Contract, DocId, Part, RunId, Sha256Hex

__all__: list[str] = [
    "CallRecord",
    "CallTokens",
    "CheckpointKey",
    "Coverage",
    "DocumentFailure",
    "RunCalls",
    "RunCheckpoint",
    "RunGit",
    "RunManifest",
    "RunModelEntry",
    "RunStart",
    "StageCoverage",
]


# ============================================================================
# Tipi comuni del tema (non esportati)
# ============================================================================

# Istante ISO 8601 con secondi e fuso: lo stesso "pattern" degli schemi del harness.
_INSTANT_PATTERN = (
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}[Tt][0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]+)?"
    r"([Zz]|[+-][0-9]{2}:[0-9]{2})$"
)
_INSTANT_RE = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})[Tt]([0-9]{2}):([0-9]{2}):([0-9]{2})(?:\.([0-9]+))?"
    r"(?:([Zz])|([+-])([0-9]{2}):([0-9]{2}))"
)


def _check_instant(value: str) -> str:
    """Data, ora e fuso reali, come li vuole l'harness di valutazione.

    Il testo resta quello letto (mai un ``datetime``): il controllo costruisce l'istante solo per
    rifiutare un 30 febbraio, un'ora 24, minuti di fuso oltre 59 o un fuso di 24 ore o più.
    """
    m = _INSTANT_RE.fullmatch(value)
    if m is None:
        raise ValueError("atteso un istante ISO 8601 con secondi e fuso (es. ...T10:30:00Z)")
    year, month, day, hour, minute, second, frac, zulu, sign, off_h, off_m = m.groups()
    if not zulu and int(off_m) > 59:
        raise ValueError("minuti del fuso oltre 59")
    try:
        offset = _dt.timedelta(0) if zulu else _dt.timedelta(hours=int(off_h), minutes=int(off_m))
        tz = _dt.timezone(-offset if sign == "-" else offset)
        micro = int((frac or "0")[:6].ljust(6, "0"))
        _dt.datetime(int(year), int(month), int(day), int(hour), int(minute), int(second), micro,
                     tzinfo=tz)
    except (ValueError, OverflowError) as exc:
        raise ValueError("istante con data, ora o fuso impossibili") from exc
    return value


def _check_float_range(value: Union[int, float]) -> Union[int, float]:
    """Un intero che non sta in un float non si può sommare: rifiutato come nel harness."""
    try:
        finite = math.isfinite(value)
    except OverflowError as exc:
        raise ValueError("intero troppo grande per un float") from exc
    if not finite:
        raise ValueError("atteso un numero finito")
    return value


Instant = Annotated[
    str, StringConstraints(pattern=_INSTANT_PATTERN), AfterValidator(_check_instant)
]
"""Istante ISO 8601 con secondi e fuso (``ts``, ``started_at``, ``ended_at``), come testo."""

Text = Annotated[str, StringConstraints(min_length=1)]
"""Testo di ``call/1`` e del manifest: una stringa non vuota (un valore assente si scrive null)."""

Name = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]
"""Nome di fase o di ruolo (``NAME_RE`` del harness)."""

ModelName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}$")]
"""Identificativo di modello o provider (``MODEL_RE`` del harness), mai testo libero."""

ErrorType = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.:-]{1,64}$")]
"""Tipo d'errore (``ERROR_RE`` del harness): niente spazi, quindi mai il messaggio."""

EnvName = Annotated[str, StringConstraints(pattern=r"^[A-Z_][A-Z0-9_]*$")]
"""Nome di una variabile d'ambiente, mai il valore."""

# ``ge=0`` su ogni ramo: sulla ``Union`` pydantic emetterebbe una parola chiave non standard.
NonNegNumber = Annotated[
    Union[Annotated[StrictInt, Field(ge=0)], Annotated[StrictFloat, Field(ge=0)]],
    AfterValidator(_check_float_range),
]
"""Numero finito ≥ 0: un intero resta intero, un booleano non è un numero."""

NonNegCount = Annotated[StrictInt, Field(ge=0)]

_STRICT = ConfigDict(strict=True)


# ============================================================================
# call/1
# ============================================================================

class CallTokens(Part):
    """Token di una chiamata: tutti e quattro obbligatori, null se la risposta non li dà."""

    model_config = ConfigDict(strict=True, frozen=True)

    prompt: Optional[NonNegCount] = Field(..., description="Token del prompt, o null")
    completion: Optional[NonNegCount] = Field(..., description="Token della risposta, o null")
    reasoning: Optional[NonNegCount] = Field(..., description="Token di ragionamento, o null")
    cached: Optional[NonNegCount] = Field(..., description="Token letti dalla cache, o null")


class CallRecord(Contract):
    """Una riga ``call/1`` di ``calls.jsonl``, scritta alla fine della chiamata.

    Stretto (niente conversioni: ``3.0`` non è un intero, un booleano non è un numero) e
    immutabile. I quattro facoltativi (``call_id``, ``continuation``, ``fallback``, ``error``)
    valgono None quando mancano e non compaiono nel dump: null vale come assente. I null dei
    campi obbligatori restano. ``to_line`` dà la riga senza a capo, con le stesse opzioni di
    ``CallLog.append`` (chiavi ordinate, Unicode letterale).

    Un campo ignoto rende la riga non valida, come per il harness: non c'è nulla da conservare.
    """

    model_config = ConfigDict(strict=True, frozen=True)

    SCHEMA: ClassVar[str] = "call/1"
    OPTIONAL_FIELDS: ClassVar[tuple[str, ...]] = ("call_id", "continuation", "fallback", "error")

    schema_version: Literal["call/1"] = Field("call/1", alias="schema")
    ts: Instant = Field(..., description="Fine della chiamata: istante ISO 8601 con fuso, testo")
    run_id: Text = Field(..., description="Run della chiamata (testo libero non vuoto)")
    stage: Name = Field(..., description="Fase della pipeline (ingest, write, ...)")
    role: Name = Field(..., description="Ruolo del chiamante (writer, critic, embedder, ...)")
    kind: Literal["chat", "embedding"] = Field(..., description="Tipo di chiamata")
    tier: Optional[Text] = Field(..., description="Tier della config, o null")
    model_requested: ModelName = Field(..., description="Modello chiesto dalla config")
    model: Optional[ModelName] = Field(..., description="Modello effettivo dalla risposta, o null")
    provider: Optional[ModelName] = Field(..., description="Provider dalla risposta, o null")
    tokens: CallTokens = Field(..., description="Token della chiamata")
    cost: Optional[NonNegNumber] = Field(
        ..., description="usage.cost in USD; 0 per una chiamata locale gratuita; null se ignoto"
    )
    finish_reason: Optional[Text] = Field(..., description="Motivo di fine, o null")
    latency_ms: NonNegNumber = Field(..., description="Durata della chiamata in millisecondi")
    attempts: Annotated[StrictInt, Field(ge=1)] = Field(..., description="Tentativi (≥ 1)")
    call_id: Optional[Text] = Field(None, description="ID della chiamata (facoltativo)")
    continuation: Optional[bool] = Field(None, description="Continuazione senza thinking")
    fallback: Optional[bool] = Field(None, description="Ripiego")
    error: Optional[ErrorType] = Field(None, description="Tipo d'errore, mai il messaggio")

    @model_serializer(mode="wrap")
    def _drop_absent_optionals(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Senza i facoltativi None: null vale come assente, come nelle righe di ``call_log``."""
        data = handler(self)
        for name in self.OPTIONAL_FIELDS:
            if data.get(name, ...) is None:
                del data[name]
        return data

    @classmethod
    def from_line(cls, line: str | bytes) -> CallRecord:
        """Sinonimo di ``from_json``: una riga di ``calls.jsonl`` senza l'a capo."""
        return cls.from_json(line)

    def to_line(self) -> str:
        """Sinonimo di ``to_json``: la riga da scrivere, senza l'a capo."""
        return self.to_json()


# ============================================================================
# run_manifest/1
# ============================================================================

Commit = Annotated[str, StringConstraints(pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")]
"""Commit git intero (SHA-1 o SHA-256)."""

SettingKey = Annotated[
    str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*$")
]
"""Chiave puntata di un'impostazione (``agents.max_writer_iterations``)."""

ServiceVersion = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,63}$")]
"""Versione di un servizio esterno (``0.8.2``): un identificativo, mai testo libero."""


class RunGit(Part):
    """Commit e stato del working tree a un avvio; null = sconosciuto (git assente o in errore)."""

    model_config = _STRICT

    commit: Optional[Commit] = Field(..., description="Commit intero, o null se sconosciuto")
    dirty: Optional[bool] = Field(
        ..., description="Modifiche non committate, file non tracciati compresi; null se ignoto"
    )


class RunStart(Part):
    """Un avvio di un run (un processo della CLI).

    ``ended_at`` ed ``exit_code`` sono entrambi null (avvio in corso o interrotto senza chiusura)
    o entrambi valorizzati.
    """

    model_config = _STRICT

    at: Instant = Field(..., description="Inizio dell'avvio")
    command: list[str] = Field(..., min_length=1, description="Comando dell'avvio (argv)")
    version: Text = Field(..., description="Versione di paperhunter (paperhunter.__version__)")
    git: RunGit = Field(..., description="Commit e stato del working tree")
    overrides: Optional[dict[SettingKey, JsonValue]] = Field(
        ...,
        description=(
            "Chiave → valore effettivo dove la config effettiva differisce dal solo file "
            "(ambiente, .env, mutazioni della CLI); mai segreti. Null se il file da solo non è "
            "una config valida"
        ),
    )
    inputs: dict[Name, Sha256Hex] = Field(..., description="Nome → sha256 dei file letti")
    services: dict[Name, ServiceVersion] = Field(
        ..., description="Servizio esterno → versione (se ha risposto)"
    )
    ended_at: Optional[Instant] = Field(..., description="Fine dell'avvio, o null")
    exit_code: Optional[StrictInt] = Field(..., description="Codice d'uscita, o null")

    @model_validator(mode="after")
    def _ended_together(self) -> RunStart:
        if (self.ended_at is None) != (self.exit_code is None):
            raise ValueError("ended_at ed exit_code: entrambi null o entrambi valorizzati")
        return self


class RunCalls(Part):
    """Righe di ``calls.jsonl`` del run: tutte e quelle senza costo (spesa = limite inferiore)."""

    model_config = _STRICT

    rows: NonNegCount = Field(..., description="Righe lette")
    without_cost: NonNegCount = Field(..., description="Righe con costo null o non valido")

    @model_validator(mode="after")
    def _without_cost_within_rows(self) -> RunCalls:
        if self.without_cost > self.rows:
            raise ValueError("without_cost non può superare rows")
        return self


class RunModelEntry(Part):
    """Modello usato nel run per ruolo o tier, dalle risposte; ``mismatch`` = effettivo ≠ chiesto.

    Almeno uno tra ``role`` e ``tier``; quelli assenti non compaiono nel dump, come in
    ``call_log.models_entries``.
    """

    model_config = _STRICT

    role: Optional[Name] = Field(None, description="Ruolo del chiamante")
    tier: Optional[Text] = Field(None, description="Tier della config")
    requested: Text = Field(..., description="Modello chiesto")
    effective: Text = Field(..., description="Modello effettivo dalla risposta")
    provider: Text = Field(..., description="Provider dalla risposta")
    mismatch: bool = Field(..., description="Vero se il modello effettivo differisce dal chiesto")

    @model_validator(mode="after")
    def _role_or_tier_and_consistent(self) -> RunModelEntry:
        if self.role is None and self.tier is None:
            raise ValueError("serve almeno uno tra role e tier")
        if self.mismatch != (self.effective != self.requested):
            raise ValueError("mismatch deve valere effective != requested")
        return self

    @model_serializer(mode="wrap")
    def _drop_absent_role_tier(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = handler(self)
        for name in ("role", "tier"):
            if data.get(name, ...) is None:
                del data[name]
        return data


class RunManifest(Contract):
    """Manifest del run della CLI (``output/runs/<run_id>/manifest.json``), ``run_manifest/1``.

    In cima l'identità del run (``config_sha256``, ``settings_sha256``, ``prompts_sha256``: un
    nuovo avvio con lo stesso id e le stesse impronte si aggiunge a ``starts``) e i totali di
    tutto il run, letti da ``calls.jsonl``: ``models``, ``calls``, ``cost`` (limite inferiore se
    ``calls.without_cost`` > 0). ``env_var_names``: unione degli avvii, solo nomi, mai i valori.

    ``to_json()`` ha la forma del file: ``indent=2``, chiavi ordinate, Unicode letterale; il file
    scritto aggiunge un a capo finale.
    """

    model_config = _STRICT

    SCHEMA: ClassVar[str] = "run_manifest/1"

    schema_version: Literal["run_manifest/1"] = Field("run_manifest/1", alias="schema")
    run_id: RunId = Field(..., description="Run (nome della cartella)")
    parent_run_id: Optional[RunId] = Field(
        ..., description="Run da cui deriva (stesso id chiesto, impronte diverse), o null"
    )
    config_sha256: Optional[Sha256Hex] = Field(
        ..., description="sha256 dei byte del file di config, o null se il file non esiste"
    )
    settings_sha256: Sha256Hex = Field(
        ..., description="sha256 della config effettiva all'avvio, segreti esclusi"
    )
    prompts_sha256: Sha256Hex = Field(
        ...,
        description=(
            "Impronta dei file della cartella dei prompt con percorsi relativi (confrontabile "
            "tra macchine)"
        ),
    )
    env_var_names: list[EnvName] = Field(
        ...,
        description=(
            "Nomi presenti nell'ambiente del processo tra quelli letti (campi di primo livello "
            "di Settings, TZ, PAPERHUNTER_*), mai i valori; un .env che Settings legge da sé "
            "senza che sia nell'ambiente non vi compare"
        ),
    )
    timezone: Text = Field(..., description="Fuso orario del processo al primo avvio")
    models: list[RunModelEntry] = Field(
        ..., description="Modelli effettivi per ruolo o tier, da tutto calls.jsonl del run"
    )
    calls: RunCalls = Field(..., description="Righe di calls.jsonl del run")
    cost: NonNegNumber = Field(..., description="Spesa nota del run in USD")
    starts: list[RunStart] = Field(..., min_length=1, description="Avvii del run, in ordine")

    def to_json(self) -> str:
        """Forma del file: ``indent=2``, chiavi ordinate, Unicode letterale, senza a capo."""
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False, sort_keys=True,
                          allow_nan=False)


# ============================================================================
# checkpoint/1
# ============================================================================

_NODE_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")
"""Nome di un nodo della pipeline (``plan``, ``write``, ...): entra nel nome del file."""


class CheckpointKey(Part):
    """Con cosa è stato prodotto un checkpoint: si riprende solo se tutto è uguale ad adesso.

    ``plan_sha256``: sha256 dell'outline dello stato in JSON canonico; ``index_sha256``: sha256
    del manifest dell'indice dei passaggi, null se manca; ``models``: provider e modelli della
    config (nome → valore).
    """

    model_config = _STRICT

    plan_sha256: Sha256Hex = Field(..., description="sha256 dell'outline (JSON canonico)")
    index_sha256: Optional[Sha256Hex] = Field(
        ..., description="sha256 del manifest dell'indice dei passaggi, o null se manca"
    )
    models: dict[Name, str] = Field(..., description="Provider e modelli della config")


class RunCheckpoint(Contract):
    """Un checkpoint di un run, ``checkpoint/1``.

    ``seq`` è l'ordine nel run (1, 2, ...: mai l'orario del file); ``kind`` dice cosa c'è in
    ``data``: ``pipeline`` lo stato dopo il nodo ``unit`` completato, con la sua ``phase``;
    ``section`` la sezione ``unit`` scritta dal Writer (``phase`` null). ``data`` resta un oggetto
    JSON libero: la sua forma è quella dello stato e delle sezioni, non di questo contratto.

    ``to_json()`` è la forma del file, a cui la scrittura aggiunge un a capo finale: una riga,
    Unicode letterale, chiavi nell'ordine dei campi e, dentro ``data``, nell'ordine in cui lo
    stato le ha (non ordinate: l'ordine delle sezioni dello stato si conserva alla ripresa).
    """

    model_config = _STRICT

    SCHEMA: ClassVar[str] = "checkpoint/1"

    schema_version: Literal["checkpoint/1"] = Field("checkpoint/1", alias="schema")
    run_id: RunId = Field(..., description="Run del checkpoint (nome della cartella)")
    seq: Annotated[StrictInt, Field(ge=1)] = Field(..., description="Ordine nel run (≥ 1)")
    kind: Literal["pipeline", "section"] = Field(..., description="Stato della pipeline o sezione")
    unit: Text = Field(..., description="Nodo completato (pipeline) o chiave della sezione")
    phase: Optional[Name] = Field(
        ..., description="Fase dello stato dopo il nodo (pipeline), null per una sezione"
    )
    saved_at: Instant = Field(..., description="Istante di scrittura")
    key: CheckpointKey = Field(..., description="Piano, indice e modelli del checkpoint")
    data: dict[str, JsonValue] = Field(..., description="Stato della pipeline o sezione")

    @model_validator(mode="after")
    def _unit_and_phase_by_kind(self) -> RunCheckpoint:
        if self.kind == "pipeline":
            if _NODE_RE.fullmatch(self.unit) is None:
                raise ValueError("unit di un checkpoint della pipeline: nome di nodo")
        elif self.phase is not None:
            raise ValueError("phase di una sezione: sempre null")
        return self

    def to_json(self) -> str:
        """Forma del file: una riga, Unicode letterale, ordine delle chiavi conservato."""
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False)


# ============================================================================
# coverage/1
# ============================================================================

_Count = Annotated[StrictInt, Field(ge=0)]
DocumentStatus = Literal[
    "pending", "processing", "done", "failed_retryable", "failed_permanent", "excluded"
]


class StageCoverage(Part):
    """Quanti documenti hanno passato uno stadio dell'ingest, e come."""

    model_config = _STRICT

    ok: _Count
    partial: _Count = Field(..., description="Un risultato c'è, ma peggiore del previsto")
    skipped: _Count = Field(..., description="Stadio saltato per scelta")
    failed: _Count


class DocumentFailure(Part):
    """Un documento fermo a uno stadio."""

    model_config = _STRICT

    doc_id: DocId
    path: Optional[Text] = Field(..., description="File, relativo alla cartella dei PDF")
    status: Literal["failed_retryable", "failed_permanent"]
    stage: Name
    reason: Text


class Coverage(Contract):
    """Copertura del corpus alla fine di un ingest, ``coverage/1``: tutto il catalogo, non solo i
    documenti lavorati dal run."""

    model_config = _STRICT

    SCHEMA: ClassVar[str] = "coverage/1"

    schema_version: Literal["coverage/1"] = Field("coverage/1", alias="schema")
    run_id: RunId
    created_at: Instant
    documents: _Count = Field(..., description="Documenti del corpus (esclusi gli excluded)")
    by_status: dict[DocumentStatus, _Count] = Field(..., description="Tutti gli stati, anche a 0")
    by_stage: dict[Name, StageCoverage] = Field(..., description="Stadi dell'ultimo tentativo")
    failures: list[DocumentFailure]

    @model_validator(mode="after")
    def _counts_agree(self) -> Coverage:
        if set(self.by_status) != set(get_args(DocumentStatus)):
            raise ValueError("by_status: serve ogni stato")
        if self.documents != sum(self.by_status.values()) - self.by_status["excluded"]:
            raise ValueError("documents non è la somma degli stati")
        for status in ("failed_retryable", "failed_permanent"):
            if self.by_status[status] != sum(f.status == status for f in self.failures):
                raise ValueError(f"failures: non sono i documenti {status}")
        for stage, counts in self.by_stage.items():
            if counts.ok + counts.partial + counts.skipped + counts.failed > self.documents:
                raise ValueError(f"stadio {stage}: più esiti che documenti")
        return self
