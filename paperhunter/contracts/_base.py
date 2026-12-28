"""
Basi e tipi comuni dei contratti v4.

Contiene:
- ``Part``: parte annidata o tipo in memoria, senza versione propria;
- ``Contract``: documento che finisce in un file, con la versione nella chiave ``schema``;
- ``ContractVersionError``: versione assente, sbagliata o scritta col nome Python;
- i tipi ID (``DocId``, ``WorkId``, ``Sid``, ``EvidenceRef``, ``ChunkId``,
  ``Sha256Hex``, ``BibKey``, ``RunId``, ``Token``, ``ReasonToken``) e ``Span``;
- gli enum usati da più temi (``ResolutionLevel``, ``SectionRole``, ``SentenceRole``);
- gli helper ``doc_work_id``, ``is_doc_work_id``, ``parse_evidence_ref``, ``work_id_filename``.

Regola di import: questo modulo importa solo la libreria standard e pydantic. I temi
(``identity``, ``text``, ``structure``, ``writing``, ``runs``) importano solo la libreria standard,
pydantic e questo modulo.

Forma, non politica: nei tipi stanno solo gli invarianti veri per qualunque record ben formato.
Le regole di scrittura e verifica, le whitelist e le soglie restano ai moduli che le usano.
"""

from __future__ import annotations

import json
import re
import typing
from enum import Enum
from typing import Annotated, Any, ClassVar, TypeVar
from urllib.parse import quote

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

__all__ = [
    "BibKey",
    "ChunkId",
    "Contract",
    "ContractVersionError",
    "DocId",
    "EvidenceRef",
    "Part",
    "ReasonToken",
    "ResolutionLevel",
    "RunId",
    "SectionRole",
    "SentenceRole",
    "Sha256Hex",
    "Sid",
    "Span",
    "Token",
    "WorkId",
    "doc_work_id",
    "is_doc_work_id",
    "parse_evidence_ref",
    "work_id_filename",
]


# ============================================================================
# Errori e lettura JSON
# ============================================================================

class ContractVersionError(ValueError):
    """Versione di un documento assente, diversa da quella attesa o scritta come
    ``schema_version`` invece che ``schema``."""


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """``object_pairs_hook`` che rifiuta lo stesso campo due volte nello stesso oggetto."""
    out: dict[str, Any] = {}
    for name, value in pairs:
        if name in out:
            raise ValueError(f"campo ripetuto nello stesso oggetto JSON: {name!r}")
        out[name] = value
    return out


def _reject_constant(name: str) -> Any:
    """``parse_constant``: NaN e infiniti non sono JSON valido per i contratti."""
    raise ValueError(f"valore non finito nel JSON: {name}")


def _loads(text: str | bytes) -> Any:
    """JSON stretto: campi ripetuti, NaN e infiniti rifiutati; ogni problema è ``ValueError``.

    I byte si decodificano in UTF-8 stretto, come i lettori del harness: un BOM resta nel testo
    e il JSON lo rifiuta; UTF-16, UTF-32 e surrogati codificati non sono UTF-8 valido
    (``json.loads`` sui byte li accetterebbe). Un annidamento troppo profondo diventa
    ``ValueError`` invece di ``RecursionError``.
    """
    if isinstance(text, (bytes, bytearray)):
        text = bytes(text).decode("utf-8")  # UnicodeDecodeError è un ValueError
    try:
        return json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    except RecursionError as exc:
        raise ValueError("JSON annidato troppo in profondità") from exc


# ============================================================================
# Basi
# ============================================================================

# Tipo della classe su cui si chiama un classmethod: ``typing.Self`` esiste solo da Python 3.11.
_PartT = TypeVar("_PartT", bound="Part")
_ContractT = TypeVar("_ContractT", bound="Contract")

class Part(BaseModel):
    """Parte annidata o tipo in memoria, senza versione propria.

    ``extra="forbid"``: un campo non dichiarato rende il record non valido. ``IN_MEMORY`` vale
    ``True`` per i tipi che non finiscono mai in un file (scoperti dal registro come tali).

    La forma canonica di ``to_json`` (una riga, chiavi ordinate, Unicode letterale, separatori di
    default di ``json.dumps``) non dipende dall'ordine dei campi né dal serializzatore JSON di
    pydantic.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True, allow_inf_nan=False)

    IN_MEMORY: ClassVar[bool] = False

    @classmethod
    def from_json(cls: type[_PartT], text: str | bytes) -> _PartT:
        """Legge un oggetto JSON (rifiuta i campi ripetuti e i valori non finiti; i byte devono
        essere UTF-8 senza BOM)."""
        return cls.from_dict(_loads(text))

    @classmethod
    def from_dict(cls: type[_PartT], d: Any) -> _PartT:
        """Valida un dict già letto."""
        return cls.model_validate(d)

    def to_dict(self) -> dict[str, Any]:
        """Dump per alias in modalità JSON, con tutti i campi (null compresi)."""
        return self.model_dump(mode="json", by_alias=True)

    def to_json(self) -> str:
        """Forma canonica: una riga, chiavi ordinate, ``ensure_ascii=False``, niente NaN."""
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, allow_nan=False)


_SCHEMA_TAG_RE = re.compile(r"[a-z][a-z0-9_]*/[0-9]+")


def _require_schema_key(schema: dict[str, Any], *_: Any) -> None:
    """Hook ``json_schema_extra``: la chiave ``schema`` è obbligatoria nei file.

    Col default del campo pydantic non la metterebbe tra i ``required``.
    """
    required = schema.setdefault("required", [])
    if "schema" not in required:
        required.append("schema")


class Contract(Part):
    """Documento che finisce in un file, con una versione e una voce nel registro degli schemi.

    Ogni sottoclasse dichiara::

        SCHEMA: ClassVar[str] = "card/2"
        schema_version: Literal["card/2"] = Field("card/2", alias="schema")

    Nei file la versione sta sempre nella chiave ``schema``; in Python l'attributo si chiama
    ``schema_version`` (un campo ``schema`` oscurerebbe ``BaseModel.schema``).

    I file si leggono solo con ``from_json`` o ``from_dict``: sono loro a rifiutare con
    ``ContractVersionError`` una versione assente o diversa. ``model_validate(d)`` e ``Model(**d)``
    riempiono la versione col default e quindi non la controllano (limite dichiarato).
    """

    model_config = ConfigDict(json_schema_extra=_require_schema_key)

    SCHEMA: ClassVar[str]

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        name = cls.__qualname__
        tag = getattr(cls, "SCHEMA", None)
        if not isinstance(tag, str) or not _SCHEMA_TAG_RE.fullmatch(tag):
            raise TypeError(
                f"{name}: SCHEMA deve rispettare ^[a-z][a-z0-9_]*/[0-9]+$ (trovato {tag!r})"
            )
        if cls.IN_MEMORY is not False:
            raise TypeError(f"{name}: un Contract è un documento, IN_MEMORY deve essere False")
        field = cls.model_fields.get("schema_version")
        if field is None:
            raise TypeError(f"{name}: manca il campo schema_version (alias 'schema')")
        ann = field.annotation
        if typing.get_origin(ann) is not typing.Literal or typing.get_args(ann) != (tag,):
            raise TypeError(
                f"{name}: schema_version deve essere Literal[{tag!r}] (trovato {ann!r})"
            )
        if field.alias != "schema":
            raise TypeError(f"{name}: schema_version deve avere alias 'schema'")
        if field.default != tag:
            raise TypeError(f"{name}: il default di schema_version deve essere {tag!r}")

    @classmethod
    def from_dict(cls: type[_ContractT], d: Any) -> _ContractT:
        """Controlla la versione prima di validare, poi valida."""
        if isinstance(d, dict):
            if "schema_version" in d:
                raise ContractVersionError(
                    f"{cls.__name__}: nei file la versione sta nella chiave 'schema', "
                    "non in 'schema_version'"
                )
            if "schema" not in d:
                raise ContractVersionError(
                    f"{cls.__name__}: manca la chiave 'schema' (attesa {cls.SCHEMA!r})"
                )
            if d["schema"] != cls.SCHEMA:
                raise ContractVersionError(
                    f"{cls.__name__}: versione {d['schema']!r} trovata, attesa {cls.SCHEMA!r}"
                )
        return cls.model_validate(d)


# ============================================================================
# Tipi ID comuni
# ============================================================================

_DOC_ID = r"[0-9a-f]{64}"
_SID = r"s[1-9][0-9]*"
_EVIDENCE_REF_RE = re.compile(rf"({_DOC_ID}):({_SID})")
_DOC_ID_RE = re.compile(_DOC_ID)
_DOC_WORK_REST_RE = re.compile(r"[0-9a-f]{16}")

# Schemi di WorkId rifiutati: ``ctx`` è un'etichetta di contesto, ``ref`` e ``pdf`` sono alias.
_FORBIDDEN_WORK_SCHEMES = frozenset({"ctx", "ref", "pdf"})


def _check_work_id(value: str) -> str:
    scheme, _, rest = value.partition(":")
    if scheme in _FORBIDDEN_WORK_SCHEMES:
        raise ValueError(f"schema {scheme!r} non ammesso in un work_id (alias o etichetta)")
    if scheme == "doc" and not _DOC_WORK_REST_RE.fullmatch(rest):
        raise ValueError("un work_id 'doc:' è 'doc:' seguito dai primi 16 esadecimali del doc_id")
    return value


DocId = Annotated[str, StringConstraints(pattern=rf"^{_DOC_ID}$")]
"""SHA-256 dei byte del PDF (64 esadecimali minuscoli)."""

WorkId = Annotated[
    str,
    StringConstraints(pattern=r"^[a-z][a-z0-9]*:\S{1,256}$"),
    AfterValidator(_check_work_id),
]
"""``<schema>:<valore>``; ``doc:<16 esadecimali>`` per i non ESATTI; niente ctx, ref, pdf."""

Sid = Annotated[str, StringConstraints(pattern=rf"^{_SID}$")]
"""Ordinale della frase nel documento, in ordine di lettura (``s1``, ``s2``, ...)."""

EvidenceRef = Annotated[str, StringConstraints(pattern=rf"^{_DOC_ID}:{_SID}$")]
"""``<DocId>:<Sid>``: un sid vale solo dentro il suo documento."""

ChunkId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{16}$")]
"""ID del passaggio (16 esadecimali); lo compone ``ingestion.passages``."""

Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
"""SHA-256 in esadecimale minuscolo."""

BibKey = Annotated[str, StringConstraints(pattern=r"^[^\s\[\];,]{1,128}$")]
"""Chiave BibTeX: nessuno spazio né separatore delle citazioni raggruppate."""

RunId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")]
"""La regex di ``--run-id``: è un nome di cartella (niente ``/`` né ``.`` iniziale)."""

Token = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.:/-]{1,128}$")]
"""Solo ``section_key`` e ``unit_id``."""

ReasonToken = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
"""Un solo tipo per motivi e nomi in minuscolo (reason_code, ruoli, ecc.)."""


class Span(Part):
    """Intervallo semiaperto ``[start, end)`` di indici di stringa Python, con ``start < end``."""

    start: int = Field(..., ge=0, description="Inizio (incluso)")
    end: int = Field(..., description="Fine (esclusa)")

    @model_validator(mode="after")
    def _start_before_end(self) -> Span:
        if self.start >= self.end:
            raise ValueError(f"span vuoto o rovesciato: start={self.start}, end={self.end}")
        return self


# ============================================================================
# Enum usati da più temi
# ============================================================================

class ResolutionLevel(str, Enum):
    """Livello di risoluzione dell'identità di un'opera."""
    ESATTO = "ESATTO"
    CANDIDATO = "CANDIDATO"
    NON_RISOLTO = "NON_RISOLTO"


class SectionRole(str, Enum):
    """Ruolo della sezione da cui viene un passaggio (``other`` = non classificabile)."""
    ABSTRACT = "abstract"
    INTRODUCTION = "introduction"
    RELATED = "related"
    BACKGROUND = "background"
    METHOD = "method"
    EXPERIMENTS = "experiments"
    RESULTS = "results"
    DISCUSSION = "discussion"
    LIMITATIONS = "limitations"
    CONCLUSION = "conclusion"
    APPENDIX = "appendix"
    CAPTION = "caption"
    TABLE = "table"
    OTHER = "other"


class SentenceRole(str, Enum):
    """Ruolo di attribuzione di una frase del documento (AIM non esiste: si legge OWN)."""
    OWN = "OWN"
    REPORTED = "REPORTED"
    MIXED = "MIXED"
    BACKGROUND = "BACKGROUND"


# ============================================================================
# Helper
# ============================================================================

def doc_work_id(doc_id: str) -> str:
    """``work_id`` provvisorio di un documento non ESATTO: ``doc:`` + i primi 16 caratteri."""
    if not isinstance(doc_id, str) or not _DOC_ID_RE.fullmatch(doc_id):
        raise ValueError(f"doc_id non valido (attesi 64 esadecimali minuscoli): {doc_id!r}")
    return "doc:" + doc_id[:16]


def is_doc_work_id(work_id: str) -> bool:
    """Vero se il ``work_id`` è di schema ``doc`` (documento non ESATTO)."""
    return isinstance(work_id, str) and work_id.startswith("doc:")


def parse_evidence_ref(ref: str) -> tuple[str, str]:
    """``"<doc_id>:<sid>"`` → ``(doc_id, sid)``; ``ValueError`` se la forma è sbagliata."""
    m = _EVIDENCE_REF_RE.fullmatch(ref) if isinstance(ref, str) else None
    if m is None:
        raise ValueError(f"riferimento di evidenza non valido: {ref!r}")
    return m.group(1), m.group(2)


def work_id_filename(work_id: str) -> str:
    """Nome di file sicuro per un ``work_id`` (es. ``data/cards/<nome>.json``)."""
    return quote(work_id, safe="")
