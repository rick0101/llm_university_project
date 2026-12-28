"""
Contratti v4, tema scrittura e verifica.

Contiene:
- scrittura: ``EvidenceUnit``, il tipo in memoria ``ContextRequest`` e il documento ``ContextPack``
  (``context_pack/1``) con le sue parti;
- verifica: il documento ``Provenance`` (``provenance/3``) con le sue parti;
- risultati dei servizi, in memoria: ``PaperHit`` e ``PassageHit``;
- il Protocol ``RetrievalService``.

Forma, non politica: i validatori controllano solo la coerenza interna di un record ben formato.

Importa solo la libreria standard, pydantic e ``paperhunter.contracts._base``. I tipi del tema
``text`` (``PassagePayloadV4`` in ``PassageHit``, ``Card`` in ``RetrievalService.get_cards``) sono
riferimenti in avanti, risolti da ``paperhunter/contracts/__init__.py``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from datetime import date
from typing import Annotated, Any, ClassVar, Literal, Optional, Protocol, runtime_checkable

from pydantic import Field, model_validator

from paperhunter.contracts._base import (
    BibKey,
    ChunkId,
    Contract,
    DocId,
    EvidenceRef,
    Part,
    ReasonToken,
    RunId,
    SectionRole,
    SentenceRole,
    Sha256Hex,
    Sid,
    Token,
    WorkId,
)

__all__ = [
    # scrittura
    "EvidenceUnit",
    "ContextRequest",
    "NotShown",
    "DroppedItem",
    "ContextBlock",
    "ContextPack",
    # verifica
    "SourceSentence",
    "ProvenanceRecord",
    "Provenance",
    # servizi
    "PaperHit",
    "PassageHit",
    "RetrievalService",
]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _duplicates(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    dup: list[str] = []
    for v in values:
        if v in seen and v not in dup:
            dup.append(v)
        seen.add(v)
    return dup


# ============================================================================
# Scrittura
# ============================================================================

class EvidenceUnit(Part):
    """Una frase di un documento del corpus mostrata come evidenza, identificata da
    ``(doc_id, sid)`` e fissata dall'hash del testo."""

    doc_id: DocId = Field(..., description="Documento della frase")
    sid: Sid = Field(..., description="Frase nel documento")
    role: SentenceRole = Field(..., description="Ruolo di attribuzione della frase")
    text_sha256: Sha256Hex = Field(..., description="SHA-256 del testo UTF-8 della frase (gate)")
    text: Optional[str] = Field(None, description="Testo della frase, se mostrato")
    work_id: Optional[WorkId] = Field(None, description="Opera del documento")
    cites: list[WorkId] = Field(
        default_factory=list, description="Opere risolte dai callout della frase"
    )
    chunk_id: Optional[ChunkId] = Field(None, description="Passaggio che contiene la frase")
    section_role: Optional[SectionRole] = Field(None, description="Ruolo della sezione")

    @property
    def ref(self) -> str:
        """Riferimento canonico ``"<doc_id>:<sid>"`` (un ``EvidenceRef``)."""
        return f"{self.doc_id}:{self.sid}"

    @model_validator(mode="after")
    def _text_matches_sha(self) -> EvidenceUnit:
        if self.text is not None and _sha256_text(self.text) != self.text_sha256:
            raise ValueError(f"{self.ref}: sha256 del testo diverso da text_sha256")
        return self


class ContextRequest(Part):
    """Richiesta di contesto per un'unità di scrittura (in memoria, nello stesso processo)."""

    IN_MEMORY: ClassVar[bool] = True

    run_id: RunId = Field(..., description="Run")
    unit_id: Token = Field(..., description="Unità di scrittura")
    section_key: Token = Field(..., description="Sezione")
    queries: list[str] = Field(default_factory=list, description="Query di retrieval")
    assigned_primary: list[WorkId] = Field(default_factory=list, description="Opere primarie")
    assigned_secondary: list[WorkId] = Field(
        default_factory=list, description="Opere secondarie"
    )
    outlier_slots: list[WorkId] = Field(default_factory=list, description="Opere outlier")
    token_budget: int = Field(40000, ge=0, description="Budget di token del pack (≥ 0)")
    reserved_tokens: dict[str, Annotated[int, Field(ge=0)]] = Field(
        default_factory=dict,
        description="Token già occupati dalle altre parti del prompt (istruzioni, outline, ...), "
        "ognuno ≥ 0",
    )
    mode: Literal["write", "revise", "coverage", "regen"] = Field(
        "write", description="Modalità della richiesta"
    )
    include_carrier_reports: bool = Field(
        True, description="Includere le frasi REPORTED dei carrier"
    )


class NotShown(Part):
    """Un'opera richiesta ma non mostrata nel pack."""

    work_id: WorkId = Field(..., description="Opera non mostrata")
    reason: ReasonToken = Field(..., description="Motivo (oggi solo budget)")


class DroppedItem(Part):
    """Un elemento tolto dal pack, con la componente e il motivo."""

    component: ReasonToken = Field(..., description="Componente del pack")
    work_id: Optional[WorkId] = Field(None, description="Opera, se l'elemento ne ha una")
    reason: ReasonToken = Field(..., description="Motivo")


class ContextBlock(Part):
    """Un blocco del pack: un'opera, con l'intestazione dal catalogo e le unità di evidenza."""

    work_id: WorkId = Field(..., description="Opera del blocco")
    title: str = Field(..., description="Titolo (dal catalogo)")
    priority: Literal["primary", "secondary", "outlier"] = Field(..., description="Priorità")
    key: Optional[BibKey] = Field(None, description="Chiave, solo se l'opera è ESATTA")
    authors: list[str] = Field(default_factory=list, description="Autori (dal catalogo)")
    first_public_date: Optional[date] = Field(None, description="Prima data pubblica")
    card_view: Optional[Literal["compact", "full"]] = Field(None, description="Vista della scheda")
    units: list[EvidenceUnit] = Field(default_factory=list, description="Unità di evidenza")


class ContextPack(Contract):
    """``context_pack/1``: il contesto preparato per un'unità di scrittura.

    ``carrier_resolved_work_ids`` è contenuto nei ``cites`` delle unità REPORTED
    mostrate: non può allargare la whitelist oltre ciò che è mostrato. L'intersezione col
    catalogo ESATTO la fa chi legge il pack.
    """

    SCHEMA: ClassVar[str] = "context_pack/1"
    schema_version: Literal["context_pack/1"] = Field("context_pack/1", alias="schema")

    run_id: RunId = Field(..., description="Run")
    unit_id: Token = Field(..., description="Unità di scrittura")
    blocks: list[ContextBlock] = Field(..., description="Blocchi mostrati, in ordine")
    tokens: dict[str, Annotated[int, Field(ge=0)]] = Field(
        ..., description="Token per componente, con la chiave 'total'"
    )
    not_shown: list[NotShown] = Field(default_factory=list, description="Opere non mostrate")
    dropped: list[DroppedItem] = Field(default_factory=list, description="Elementi tolti")
    carrier_resolved_work_ids: list[WorkId] = Field(
        default_factory=list,
        description="Opere risolte dai callout delle frasi REPORTED mostrate",
    )
    call_id: Optional[str] = Field(None, description="Chiamata LLM che ha usato il pack")
    shown_chunk_ids: list[ChunkId] = Field(
        default_factory=list, description="Passaggi mostrati"
    )

    @model_validator(mode="after")
    def _coherent(self) -> ContextPack:
        shown = [b.work_id for b in self.blocks]
        dup = _duplicates(shown)
        if dup:
            raise ValueError(f"work_id ripetuti nei blocchi: {dup}")
        both = sorted({n.work_id for n in self.not_shown} & set(shown))
        if both:
            raise ValueError(f"work_id sia mostrati sia in not_shown: {both}")
        if "total" not in self.tokens:
            raise ValueError("tokens senza la chiave 'total'")
        reported_cites = {
            w
            for b in self.blocks
            for u in b.units
            if u.role == SentenceRole.REPORTED
            for w in u.cites
        }
        extra = sorted(set(self.carrier_resolved_work_ids) - reported_cites)
        if extra:
            raise ValueError(
                "carrier_resolved_work_ids fuori dai cites delle frasi REPORTED mostrate: "
                f"{extra}"
            )
        return self

    def shown_work_ids(self) -> list[str]:
        """Le opere mostrate, nell'ordine dei blocchi."""
        return [b.work_id for b in self.blocks]

    def shown_evidence(self) -> list[EvidenceUnit]:
        """Le unità di evidenza mostrate, nell'ordine dei blocchi."""
        return [u for b in self.blocks for u in b.units]

    def whitelist_candidates(self) -> set[str]:
        """Opere mostrate ∪ opere risolte dai carrier; il filtro ESATTO lo fa il catalogo."""
        return set(self.shown_work_ids()) | set(self.carrier_resolved_work_ids)


# ============================================================================
# Verifica
# ============================================================================

class SourceSentence(Part):
    """Una frase della fonte, parola per parola."""

    doc_id: DocId = Field(..., description="Documento in cui sta")
    sid: Sid = Field(..., description="Frase nel documento")
    text: str = Field(..., description="Testo della frase")


class ProvenanceRecord(Part):
    """Una citazione del survey, e le parole della fonte che la sostengono. I nomi sono quelli che
    il lettore dell'harness conosce."""

    section_key: Token = Field(..., description="Sezione")
    citation_key: BibKey = Field(..., description="Chiave citata")
    work_id: Optional[WorkId] = Field(None, description="Opera della chiave; null = non più nota")
    sentence: str = Field(..., description="La frase del survey, senza citazioni")
    before: str = Field(
        ..., description="Che cosa dicono le frasi che continua, o l'intestazione della sua tabella"
    )
    claim_text: str = Field(
        ..., description="La parte che questa fonte deve sostenere, com'è nel survey"
    )
    evidence: list[SourceSentence] = Field(
        ..., min_length=1, description="Le frasi della fonte. Di un'opera che il corpus non ha, "
        "sono di altri paper che ne parlano"
    )
    source_chunk_id: Optional[ChunkId] = Field(None, description="Passaggio della prima frase")
    verification_status: Literal["SUPPORTED"] = Field(
        ..., description="Esito: un survey finito non ne ha altri"
    )
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidenza dichiarata dal Critic")
    reasoning: str = Field(..., description="Motivo dato dal Critic")


class Provenance(Contract):
    """``provenance/3``: da dove viene ogni citazione di un survey finito, com'era quando il Critic
    l'ha letta."""

    SCHEMA: ClassVar[str] = "provenance/3"
    schema_version: Literal["provenance/3"] = Field("provenance/3", alias="schema")

    run_id: Optional[RunId] = Field(None, description="Run; null = fuori da un run")
    critic_model: str = Field(..., description="Modello che ha giudicato")
    records: list[ProvenanceRecord] = Field(..., description="Una riga per citazione, in ordine")


# ============================================================================
# Risultati dei servizi, in memoria
# ============================================================================

class PaperHit(Part):
    """Un'opera trovata da ``search_papers``, col rango e il punteggio."""

    IN_MEMORY: ClassVar[bool] = True

    work_id: WorkId = Field(..., description="Opera")
    rank: int = Field(..., ge=1, description="Rango (da 1)")
    score: float = Field(..., description="Punteggio")
    best_chunk_id: Optional[ChunkId] = Field(None, description="Passaggio migliore")


class PassageHit(Part):
    """Un passaggio trovato dal retrieval, col rango e il punteggio. Non è un documento: se il
    payload cambia, non c'è una seconda versione da aumentare."""

    IN_MEMORY: ClassVar[bool] = True

    passage: PassagePayloadV4 = Field(..., description="Payload del passaggio")  # noqa: F821
    rank: int = Field(..., ge=1, description="Rango (da 1)")
    score: float = Field(..., description="Punteggio")


# ============================================================================
# Protocol del retrieval
# ============================================================================

@runtime_checkable
class RetrievalService(Protocol):
    """Servizio di retrieval della v4 (``indexing.retrieval_service``).

    Raises: ``RetrievalUnavailable``, ``IndexNotReady``, ``EmbeddingError``. Un guasto
    non si traduce mai in ``[]`` restituito in silenzio.

    ``filters``: ``category``, ``doc_id``, ``section_role`` e ``work_ids``, ognuno con uno o più
    valori di cui ne basta uno, e ``year``, una coppia (dal, al) di anni compresi, None dove non
    c'è limite. Valgono tutti insieme; uno sconosciuto è un ``ValueError``.

    ``sids`` di ``fetch_passages`` riceve ``EvidenceRef`` (``"<doc_id>:<sid>"``), perché un sid
    vale solo dentro il suo documento. Il ``work_id`` di un passaggio è di quando si è fatto
    l'indice: chi vuole i passaggi di un'opera com'è adesso li chiede per ``doc_ids`` (il Critic).
    """

    def search_papers(
        self,
        queries: Sequence[str],
        filters: Optional[Mapping[str, Any]] = None,
        k: int = 40,
    ) -> list[PaperHit]:
        """Opere per un insieme di query, ordinate per rango."""
        ...

    def search_passages(
        self,
        query: str,
        work_ids: Optional[Sequence[WorkId]] = None,
        filters: Optional[Mapping[str, Any]] = None,
        k: int = 20,
        mmr: float = 0.7,
        max_per_paper: int = 3,
    ) -> list[PassageHit]:
        """Passaggi per una query, eventualmente ristretti ad alcune opere."""
        ...

    def fetch_passages(
        self,
        chunk_ids: Optional[Sequence[str]] = None,
        sids: Optional[Sequence[EvidenceRef]] = None,
        work_ids: Optional[Sequence[WorkId]] = None,
        doc_ids: Optional[Sequence[DocId]] = None,
    ) -> list[PassageHit]:
        """Passaggi per ID di chunk, per riferimento di evidenza, per opera o per documento."""
        ...

    def get_cards(
        self,
        work_ids: Sequence[WorkId],
        mode: Literal["compact", "full"] = "compact",
    ) -> list[Card]:  # noqa: F821
        """Le schede delle opere, nell'ordine; se a una manca, è un ``InfraError``."""
        ...
