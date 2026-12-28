"""
Contratti v4, tema identità e catalogo.

Contiene:
- ``ReasonCode`` e le costanti ``REASONS_OK`` e ``REASONS_RETRY``;
- ``ResolutionResult``: esito del resolver per un riferimento (tipo in memoria);
- ``WorkRecord``: riga del catalogo delle opere (tipo in memoria);
- ``CorpusRelease``: documento ``corpus_release/1``, accanto al CSV del corpus;
- i Protocol ``CatalogService`` (``catalog.store``) e ``ResolverService`` (``resolve.resolver``).

Né ``ResolutionResult`` né ``WorkRecord`` finiscono in un file JSON: il catalogo è SQLite
(``works``, ``aliases``, ``resolution_log``). Per questo sono ``Part`` con ``IN_MEMORY = True``,
senza versione né voce nel registro degli schemi; se li si scrivesse su file, andrebbero promossi
a documenti.

Forma, non politica: qui stanno solo gli invarianti veri per qualunque record ben formato. Quali
schemi di ``WorkId`` esistono, le regole e le soglie le decidono ``paperhunter.catalog`` e
``paperhunter.resolve``.

Il tema importa solo la libreria standard, pydantic e ``paperhunter.contracts._base``.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from enum import Enum
from typing import Annotated, ClassVar, Literal, Optional, Protocol, runtime_checkable

from pydantic import Field, model_validator

from paperhunter.contracts._base import (
    BibKey,
    Contract,
    DocId,
    Part,
    ResolutionLevel,
    Sha256Hex,
    WorkId,
    is_doc_work_id,
)

__all__ = [
    "REASONS_OK",
    "REASONS_RETRY",
    "CatalogService",
    "CorpusRelease",
    "ReasonCode",
    "ResolutionResult",
    "ResolverService",
    "WorkRecord",
]


# ============================================================================
# Motivi di risoluzione
# ============================================================================

class ReasonCode(str, Enum):
    """Motivo dell'esito del resolver.

    ``OK_*`` sono i motivi degli esiti ESATTI; ``ERROR_NET`` ed ``ERROR_RATE`` sono gli unici
    ritentabili. ``ALONE``: il survey non la nominerebbe, e in rete non si è chiesto chi è: la cita
    un lavoro solo del corpus, o pochi e sempre insieme ad altre. Se cambia, si chiede.
    """
    OK_ARXIV = "OK_ARXIV"
    OK_DOI = "OK_DOI"
    OK_TITLE = "OK_TITLE"
    MISS = "MISS"
    AMBIGUOUS = "AMBIGUOUS"
    LOW_SIM = "LOW_SIM"
    AUTHOR_MISMATCH = "AUTHOR_MISMATCH"
    YEAR_MISMATCH = "YEAR_MISMATCH"
    MISSING_FIELDS = "MISSING_FIELDS"
    ALONE = "ALONE"
    ERROR_NET = "ERROR_NET"
    ERROR_RATE = "ERROR_RATE"


REASONS_OK: frozenset[ReasonCode] = frozenset(
    {ReasonCode.OK_ARXIV, ReasonCode.OK_DOI, ReasonCode.OK_TITLE}
)
"""Motivi che accompagnano un esito ESATTO (e solo quello)."""

REASONS_RETRY: frozenset[ReasonCode] = frozenset({ReasonCode.ERROR_NET, ReasonCode.ERROR_RATE})
"""Motivi per cui ha senso ritentare: solo errori di rete e di limite di frequenza."""


# ============================================================================
# ResolutionResult
# ============================================================================

class ResolutionResult(Part):
    """Esito del resolver per un riferimento (in memoria, non finisce in un file).

    Lo restituisce ``ResolverService.resolve``, che lo scrive anche nelle tabelle SQLite del
    catalogo.
    """

    IN_MEMORY: ClassVar[bool] = True

    level: ResolutionLevel = Field(..., description="ESATTO, CANDIDATO o NON_RISOLTO")
    reason: ReasonCode = Field(..., description="Motivo dell'esito")
    work_id: Optional[WorkId] = Field(
        None,
        description="Opera risolta; obbligatoria (e non 'doc:') se ESATTO, nulla se NON_RISOLTO",
    )
    rule: Optional[str] = Field(
        None,
        pattern=r"^R-[A-Z0-9]+$",
        description="Regola che ha deciso (R-ID1, R-ID2, R-T, ...)",
    )
    ruleset: Optional[str] = Field(None, description="Versione dell'insieme di regole")
    log_id: Optional[str] = Field(None, description="Riga di resolution_log che documenta l'esito")
    candidates: list[WorkId] = Field(
        default_factory=list, description="Opere candidate (esiti CANDIDATO)"
    )
    carrier_count: Optional[int] = Field(
        None, ge=0, description="Carrier che citano la primaria (primarie 'solo identità')"
    )

    @model_validator(mode="after")
    def _check_level_reason_work(self) -> ResolutionResult:
        exact = self.level == ResolutionLevel.ESATTO
        if exact != (self.reason in REASONS_OK):
            raise ValueError(
                f"level e reason incoerenti: ESATTO ⇔ reason in REASONS_OK "
                f"(level={self.level.value}, reason={self.reason.value})"
            )
        if exact:
            if self.work_id is None:
                raise ValueError("un esito ESATTO ha un work_id")
            if is_doc_work_id(self.work_id):
                raise ValueError(f"un esito ESATTO non ha un work_id 'doc:' ({self.work_id!r})")
        if self.level == ResolutionLevel.NON_RISOLTO and self.work_id is not None:
            raise ValueError("un esito NON_RISOLTO non ha un work_id")
        return self


# ============================================================================
# WorkRecord
# ============================================================================

class WorkRecord(Part):
    """Riga del catalogo delle opere (in memoria; il catalogo è SQLite).

    ``citable`` è l'unico punto in cui vive l'invariante ``citabile ⇔ ESATTO ⇔ bibtex_key``.
    """

    IN_MEMORY: ClassVar[bool] = True

    work_id: WorkId = Field(
        ..., description="Identificatore dell'opera (doc:<sha16> se non ESATTA)"
    )
    level: ResolutionLevel = Field(..., description="Livello di risoluzione dell'identità")
    in_corpus: bool = Field(..., description="Vero se almeno un PDF del corpus è questa opera")
    title: str = Field(..., description="Titolo")
    authors: list[str] = Field(default_factory=list, description="Autori, in ordine")
    year: Optional[int] = Field(None, description="Anno di pubblicazione")
    first_public_date: Optional[date] = Field(
        None, description="Prima data pubblica (ISO, es. preprint)"
    )
    venue: Optional[str] = Field(None, description="Sede di pubblicazione")
    bibtex_key: Optional[BibKey] = Field(
        None, description="Chiave BibTeX verificata; presente se e solo se ESATTO"
    )
    doc_ids: list[DocId] = Field(
        default_factory=list, description="PDF del corpus che sono questa opera"
    )
    abstract: Optional[str] = Field(
        None, description="Abstract (fonte arXiv o Crossref), per il pack carrier_reports"
    )
    ruleset: Optional[str] = Field(None, description="Insieme di regole di identità applicato")
    log_id: Optional[str] = Field(None, description="Riga di resolution_log dell'identità")
    bibtex_sha256: Optional[Sha256Hex] = Field(
        None, description="SHA-256 del BibTeX verificato, per il controllo di identità del gate"
    )

    @property
    def citable(self) -> bool:
        """Vero se l'opera è citabile, cioè ESATTA."""
        return self.level == ResolutionLevel.ESATTO

    @model_validator(mode="after")
    def _check_invariants(self) -> WorkRecord:
        if self.citable != (self.bibtex_key is not None):
            raise ValueError(
                "bibtex_key presente ⇔ level == ESATTO "
                f"(level={self.level.value}, bibtex_key={self.bibtex_key!r})"
            )
        if is_doc_work_id(self.work_id):
            if self.citable:
                raise ValueError(f"un work_id 'doc:' non è ESATTO ({self.work_id!r})")
            if not self.in_corpus:
                raise ValueError(f"un work_id 'doc:' è un documento del corpus ({self.work_id!r})")
        if self.in_corpus != bool(self.doc_ids):
            raise ValueError(
                f"in_corpus ⇔ doc_ids non vuoto (in_corpus={self.in_corpus}, "
                f"doc_ids={len(self.doc_ids)})"
            )
        return self


# ============================================================================
# corpus_release/1
# ============================================================================

_Count = Annotated[int, Field(ge=1)]


class CorpusRelease(Contract):
    """Documento ``corpus_release/1``: descrive il CSV del corpus che gli sta accanto.

    Lo scrive ``paperhunter corpus release``. Il CSV ha una riga per documento e nessun
    PDF né percorso; ogni conteggio ripartisce tutti i documenti.
    """

    SCHEMA: ClassVar[str] = "corpus_release/1"

    schema_version: Literal["corpus_release/1"] = Field("corpus_release/1", alias="schema")
    csv_file: str = Field(..., pattern=r"^[^/\\]+$", description="Nome del CSV, senza cartella")
    csv_sha256: Sha256Hex = Field(..., description="SHA-256 dei byte del CSV")
    columns: list[str] = Field(..., min_length=1, description="Colonne del CSV, in ordine")
    documents: int = Field(..., ge=0, description="Documenti (righe del CSV)")
    by_level: dict[ResolutionLevel, _Count] = Field(..., description="Per livello di identità")
    by_category: dict[str, _Count] = Field(..., description="Per categoria")
    by_acquisition: dict[str, _Count] = Field(..., description="Per via d'acquisizione")

    @model_validator(mode="after")
    def _check_counts(self) -> CorpusRelease:
        for name in ("by_level", "by_category", "by_acquisition"):
            if sum(getattr(self, name).values()) != self.documents:
                raise ValueError(f"{name}: la somma non è documents ({self.documents})")
        return self


# ============================================================================
# Protocol
# ============================================================================

@runtime_checkable
class CatalogService(Protocol):
    """Catalogo delle opere. ``isinstance`` controlla solo l'esistenza dei metodi."""

    def get_work(self, work_id: WorkId) -> Optional[WorkRecord]:
        """La riga dell'opera, o ``None`` se il catalogo non la conosce."""
        ...

    def resolve_alias(self, alias: str) -> Optional[WorkId]:
        """``doi:``, ``arxiv:``, ``dblp:``, ``pdf:``, ``ref:``, vecchie chiavi → ``work_id``."""
        ...

    def work_for_doc(self, doc_id: DocId) -> Optional[WorkId]:
        """L'opera a cui appartiene un PDF del corpus."""
        ...

    def work_for_key(self, key: BibKey) -> Optional[WorkId]:
        """``None`` se la chiave non esiste o l'opera non è ESATTA (non è un alias)."""
        ...



@runtime_checkable
class ResolverService(Protocol):
    """Resolver d'identità: un solo metodo, nessun LLM."""

    def resolve(
        self,
        *,
        raw: Optional[str] = None,
        title: Optional[str] = None,
        authors: Sequence[str] = (),
        year: Optional[int] = None,
        doi: Optional[str] = None,
        arxiv_id: Optional[str] = None,
    ) -> ResolutionResult:
        """Risolve un riferimento (testo grezzo o campi) in un ``ResolutionResult``."""
        ...
