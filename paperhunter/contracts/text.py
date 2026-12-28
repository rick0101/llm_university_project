"""
Contratti v4, tema testo, payload e schede.

Contiene:
- ``Callout`` e il documento ``PassagePayloadV4`` (``passage/1``): il payload di un passaggio,
  con il testo e gli offset di ogni frase;
- il documento ``IndexManifest`` (``index_manifest/1``): che cosa c'è in un indice verificato;
- ``ContributionType``, le parti della scheda e il documento ``Card`` (``card/2``), che valgono per
  ogni campo di ricerca;
- il Protocol ``CardService``.

Importa solo la libreria standard, pydantic e ``paperhunter.contracts._base``.

Forma, non politica: nei tipi stanno solo gli invarianti veri per qualunque record ben formato,
anche per una scheda ``invalid``. Le regole delle schede, i limiti di lunghezza, i minimi di
evidenza e il controllo «evidenze dello stesso documento» stanno in ``cards.validators``.
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated, ClassVar, Literal, Optional, Protocol, runtime_checkable

from pydantic import Field, model_validator

from paperhunter.contracts._base import (
    ChunkId,
    Contract,
    DocId,
    EvidenceRef,
    Part,
    ResolutionLevel,
    SectionRole,
    SentenceRole,
    Sha256Hex,
    Sid,
    Span,
    WorkId,
    doc_work_id,
    is_doc_work_id,
)

__all__: list[str] = [
    "Artifact",
    "Bm25Settings",
    "Callout",
    "Card",
    "CardIdentity",
    "CardProvenance",
    "CardScope",
    "CardService",
    "CardSetup",
    "ContributionType",
    "IndexManifest",
    "Limitation",
    "NamedWork",
    "OwnContribution",
    "OwnResult",
    "PassagePayloadV4",
    "ReportedWork",
    "TextEvidence",
]


def _check_doc_work_id(work_id: str, doc_id: str, where: str) -> None:
    """Un ``work_id`` di schema ``doc`` deve essere quello del proprio documento."""
    if is_doc_work_id(work_id) and work_id != doc_work_id(doc_id):
        raise ValueError(
            f"{where}: work_id {work_id!r} di schema 'doc' non corrisponde al doc_id "
            f"(atteso {doc_work_id(doc_id)!r})"
        )


def _sid_number(sid: str) -> int:
    return int(sid[1:])


# ============================================================================
# Passaggi (passage/1)
# ============================================================================

class Callout(Part):
    """Richiamo a un'opera nel testo di un passaggio: bibliografico (es. ``[12]``) o, nei passaggi
    annotati, il nome con cui il documento la chiama dove non la cita (es. ``GCG``).

    Gli offset sono relativi al ``text`` del passaggio (non alla frase), intervallo semiaperto.
    """

    start: int = Field(..., ge=0, description="Inizio del richiamo nel testo del passaggio")
    end: int = Field(..., description="Fine (esclusa) del richiamo nel testo del passaggio")
    ref_local_id: str = Field(
        ...,
        pattern=r"^[A-Za-z0-9_.:-]{1,64}$",
        description="ID locale del riferimento nel documento (es. b12)",
    )
    work_id: Optional[WorkId] = Field(
        None, description="Opera citata; nullo fino alla risoluzione"
    )
    sid: Optional[Sid] = Field(None, description="Frase che contiene il richiamo")

    @model_validator(mode="after")
    def _start_before_end(self) -> Callout:
        if self.start >= self.end:
            raise ValueError(f"callout vuoto o rovesciato: start={self.start}, end={self.end}")
        return self


class PassagePayloadV4(Contract):
    """Payload v4 di un passaggio (``passage/1``): il JSONL che lo contiene è la fonte di verità.

    ``sent_spans`` dà l'intervallo di ogni frase di ``sids`` nel ``text``: è l'unico modo di avere
    testo e hash di una frase dal JSONL. I campi ``is_citable``, ``bibtex_key`` e
    ``citation_tier`` non esistono: si leggono dal catalogo al momento dell'uso.
    """

    SCHEMA: ClassVar[str] = "passage/1"
    schema_version: Literal["passage/1"] = Field("passage/1", alias="schema")

    chunk_id: ChunkId = Field(
        ..., description="ID del passaggio (lo compone ``ingestion.passages``)")
    doc_id: DocId = Field(..., description="Documento di provenienza")
    work_id: WorkId = Field(..., description="Opera del documento (doc:<16 hex> se non ESATTA)")
    section_path: list[str] = Field(
        ..., description="Intestazioni dalla radice alla sezione; vuota nel ripiego"
    )
    section_role: SectionRole = Field(..., description="Ruolo della sezione")
    sids: list[Sid] = Field(
        ..., min_length=1, description="Frasi del passaggio, uniche e crescenti per numero"
    )
    text: str = Field(..., min_length=1, description="Testo originale, con i richiami intatti")
    sent_spans: list[Span] = Field(
        ..., description="Intervallo di ogni frase nel testo, uno per sid e nello stesso ordine"
    )
    parse_quality: Optional[Literal["tei", "fallback"]] = Field(
        None, description="Origine delle frasi: TEI o splitter del ripiego"
    )
    callouts: list[Callout] = Field(default_factory=list, description="Richiami nel testo")
    cited_work_ids: list[WorkId] = Field(
        default_factory=list, description="Opere citate nel passaggio (attribuzione)"
    )
    has_reported: Optional[bool] = Field(None, description="Il passaggio riporta lavori altrui")
    own_ratio: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Quota di frasi sul lavoro proprio"
    )
    sent_attr: dict[Sid, SentenceRole] = Field(
        default_factory=dict, description="Ruolo di attribuzione di ogni frase"
    )
    order: Optional[int] = Field(None, ge=0, description="Posizione del passaggio nel documento")
    n_tokens: Optional[int] = Field(None, ge=0, description="Lunghezza in token")
    content_sha: Optional[Sha256Hex] = Field(None, description="SHA-256 del testo")
    embed_sha: Optional[Sha256Hex] = Field(None, description="SHA-256 del testo embeddato")
    embed_header_v: Optional[str] = Field(None, description="Versione dell'intestazione embeddata")
    year: Optional[int] = Field(None, description="Anno dell'opera (filtro)")
    category: list[str] = Field(default_factory=list, description="Categorie (filtro)")

    @model_validator(mode="after")
    def _check_shape(self) -> PassagePayloadV4:
        numbers = [_sid_number(s) for s in self.sids]
        if any(a >= b for a, b in zip(numbers, numbers[1:])):
            raise ValueError(f"sids non unici o non crescenti per numero: {self.sids}")
        if len(self.sent_spans) != len(self.sids):
            raise ValueError(
                f"sent_spans: {len(self.sent_spans)} intervalli per {len(self.sids)} sids"
            )
        for prev, cur in zip(self.sent_spans, self.sent_spans[1:]):
            if cur.start < prev.end:
                raise ValueError(
                    f"sent_spans non crescenti o sovrapposte: [{prev.start},{prev.end}) e "
                    f"[{cur.start},{cur.end})"
                )
        if self.sent_spans[-1].end > len(self.text):
            raise ValueError(
                f"sent_spans fuori dal testo: fine {self.sent_spans[-1].end} > {len(self.text)}"
            )
        for c in self.callouts:
            if c.end > len(self.text):
                raise ValueError(
                    f"callout {c.ref_local_id!r} fuori dal testo: fine {c.end} > {len(self.text)}"
                )
            owner = next(
                (
                    i
                    for i, sp in enumerate(self.sent_spans)
                    if sp.start <= c.start and c.end <= sp.end
                ),
                None,
            )
            if owner is None:
                raise ValueError(
                    f"callout {c.ref_local_id!r} [{c.start},{c.end}) non cade in nessuna frase"
                )
            if c.sid is not None and c.sid != self.sids[owner]:
                raise ValueError(
                    f"callout {c.ref_local_id!r}: sid {c.sid!r}, ma cade nella frase "
                    f"{self.sids[owner]!r}"
                )
        extra = sorted(set(self.sent_attr) - set(self.sids))
        if extra:
            raise ValueError(f"sent_attr ha frasi che non sono nel passaggio: {extra}")
        _check_doc_work_id(self.work_id, self.doc_id, "passage")
        return self


# ============================================================================
# Indice (index_manifest/1)
# ============================================================================

class Bm25Settings(Part):
    """Le costanti con cui sono fatti i vettori sparsi."""

    k1: float = Field(..., gt=0)
    b: float = Field(..., ge=0, le=1)
    mean_terms: float = Field(..., gt=0, description="Lunghezza media, fissa, in termini")


class IndexManifest(Contract):
    """Che cosa c'è in una collezione dell'indice, ``index_manifest/1``.

    Lo scrive ``paperhunter index`` solo dopo aver riletto la collezione punto per punto: senza
    manifest la collezione non si usa. Non dice né quando né in quale run: lo stesso contenuto dà
    gli stessi byte, e il loro SHA-256 è l'impronta dell'indice.
    """

    SCHEMA: ClassVar[str] = "index_manifest/1"
    schema_version: Literal["index_manifest/1"] = Field("index_manifest/1", alias="schema")

    collection: str = Field(..., min_length=1, description="Nome della collezione")
    model: str = Field(..., min_length=1, description="Modello dei vettori densi")
    dimension: int = Field(..., ge=1, description="Dimensione dei vettori densi")
    bm25: Bm25Settings
    points: dict[DocId, Annotated[int, Field(ge=1)]] = Field(
        ..., min_length=1, description="Quanti punti ha ogni documento"
    )
    payloads_sha256: Sha256Hex = Field(..., description="SHA-256 di tutti i payload")
    sample: Optional[int] = Field(
        None, ge=1, description="Se l'indice è un campione, quanti documenti si sono chiesti"
    )


# ============================================================================
# Parti della scheda
# ============================================================================

class ContributionType(str, Enum):
    """Che cosa porta un paper, in qualunque campo; come lo si chiama nel suo (un attacco, un
    catalizzatore, uno studio clinico) lo dice ``OwnContribution.kind``."""
    METHOD = "method"
    BENCHMARK_DATASET = "benchmark_dataset"
    EVALUATION_STUDY = "evaluation_study"
    TOOL_FRAMEWORK = "tool_framework"
    THEORY_ANALYSIS = "theory_analysis"
    SURVEY = "survey"
    POSITION = "position"


class CardIdentity(Part):
    """Identità dell'opera, presa dal catalogo e mai generata."""

    work_id: WorkId = Field(..., description="Opera (doc:<16 hex> se non ESATTA)")
    doc_id: DocId = Field(..., description="Documento da cui è stata costruita la scheda")
    title: str = Field(..., description="Titolo dal catalogo")
    authors: list[str] = Field(default_factory=list, description="Autori dal catalogo")
    year: Optional[int] = Field(None, description="Anno")
    venue: Optional[str] = Field(None, description="Sede di pubblicazione")

    @model_validator(mode="after")
    def _doc_work_id_matches(self) -> CardIdentity:
        _check_doc_work_id(self.work_id, self.doc_id, "card.identity")
        return self


class CardScope(Part):
    """Pertinenza del paper al tema della survey, decisa dall'LLM."""

    value: Literal["core", "adjacent", "off_scope"] = Field(..., description="Pertinenza")
    reason: str = Field(..., description="Motivo della pertinenza")


class OwnContribution(Part):
    """Contributo proprio del paper."""

    text: str = Field(..., description="Descrizione del contributo")
    kind: str = Field(..., description="Tipo di contributo")
    name: Optional[str] = Field(None, description="Nome del metodo o artefatto")
    evidence: list[EvidenceRef] = Field(default_factory=list, description="Frasi a sostegno")


class OwnResult(Part):
    """Risultato proprio del paper (comprende i risultati headline)."""

    metric: str = Field(..., description="Metrica")
    value: str = Field(..., description="Valore, come scritto nel paper")
    benchmark: Optional[str] = Field(None, description="Prova o dati su cui è misurato")
    subject: Optional[str] = Field(
        None, description="Che cosa è misurato: un modello, un materiale, delle persone, ...")
    setting: Optional[str] = Field(None, description="Impostazione sperimentale")
    baseline: Optional[str] = Field(None, description="Termine di confronto")
    headline: bool = Field(False, description="Risultato principale")
    evidence: list[EvidenceRef] = Field(default_factory=list, description="Frasi a sostegno")


class Limitation(Part):
    """Limite del lavoro, dichiarato dagli autori o dedotto."""

    text: str = Field(..., description="Descrizione del limite")
    stated_by: Literal["authors", "inferred"] = Field(..., description="Chi lo dichiara")
    evidence: list[EvidenceRef] = Field(default_factory=list, description="Frasi a sostegno")


class CardProvenance(Part):
    """Come è stata prodotta la scheda; la versione sta nella chiave ``schema`` del documento.

    ``valid`` ⇒ nessun errore; ``invalid`` ⇒ almeno un errore (i nomi dei validatori falliti).
    """

    model: str = Field(..., description="Modello che ha prodotto la scheda")
    prompt_sha: Sha256Hex = Field(..., description="SHA-256 del prompt")
    input_sha: Sha256Hex = Field(..., description="SHA-256 dell'input")
    validation: Literal["valid", "invalid"] = Field(..., description="Esito della validazione")
    errors: list[str] = Field(default_factory=list, description="Validatori falliti")

    @model_validator(mode="after")
    def _errors_match_validation(self) -> CardProvenance:
        if self.validation == "valid" and self.errors:
            raise ValueError(f"scheda valid con errori: {self.errors}")
        if self.validation == "invalid" and not self.errors:
            raise ValueError("scheda invalid senza errori: servono i validatori falliti")
        return self


class Artifact(Part):
    """Artefatto prodotto dal paper."""

    name: str = Field(..., description="Nome")
    type: str = Field(..., description="Tipo di artefatto")
    released: Optional[bool] = Field(None, description="Rilasciato pubblicamente")
    evidence: list[EvidenceRef] = Field(default_factory=list, description="Frasi a sostegno")


class ReportedWork(Part):
    """Opera altrui riportata dal paper."""

    name: str = Field(..., description="Nome dell'opera o del metodo")
    work_id: Optional[WorkId] = Field(None, description="Opera, se risolta")
    level: Optional[ResolutionLevel] = Field(None, description="Livello di risoluzione")
    relation: Literal["uses", "extends", "compares", "baseline", "background"] = Field(
        ..., description="Relazione col paper"
    )
    evidence: list[EvidenceRef] = Field(default_factory=list, description="Frasi a sostegno")


class NamedWork(Part):
    """Opera citata per nome (benchmark o dataset)."""

    name: str = Field(..., description="Nome")
    work_id: Optional[WorkId] = Field(None, description="Opera, se risolta")


class CardSetup(Part):
    """Impostazione sperimentale."""

    subjects: list[str] = Field(
        default_factory=list, description="Che cosa è studiato: modelli, materiali, persone, ...")
    benchmarks_datasets: list[NamedWork] = Field(
        default_factory=list, description="Benchmark e dataset usati"
    )
    metrics: list[str] = Field(default_factory=list, description="Metriche")


class TextEvidence(Part):
    """Testo con le sue evidenze (condizioni, lavori futuri, dichiarazioni di novità)."""

    text: str = Field(..., description="Testo")
    evidence: list[EvidenceRef] = Field(default_factory=list, description="Frasi a sostegno")


# ============================================================================
# Scheda (card/2)
# ============================================================================

class Card(Contract):
    """Scheda di un paper (``card/2``), salvata anche nello stadio ``invalid``.

    Il tipo controlla solo la forma: formato delle evidenze, ``work_id`` ``doc:`` coerente col
    ``doc_id`` e coerenza della provenance. Le regole delle schede, ``problem`` e ``method``
    non vuoti, il limite di 80 parole di ``method``, le evidenze del solo ``identity.doc_id`` e i
    minimi di evidenza stanno in ``cards.validators``. Le liste obbligatorie possono essere
    vuote (es. una survey non ha ``own_results``).
    """

    SCHEMA: ClassVar[str] = "card/2"
    schema_version: Literal["card/2"] = Field("card/2", alias="schema")

    identity: CardIdentity = Field(..., description="Identità, dal catalogo")
    scope: CardScope = Field(..., description="Pertinenza")
    contribution_types: list[ContributionType] = Field(..., description="Tipi di contributo")
    problem: str = Field(..., description="Problema affrontato")
    method: str = Field(..., description="Metodo (al più 80 parole: controllo di validate_card)")
    own_contributions: list[OwnContribution] = Field(..., description="Contributi propri")
    own_results: list[OwnResult] = Field(..., description="Risultati propri")
    limitations: list[Limitation] = Field(..., description="Limiti")
    provenance: CardProvenance = Field(..., description="Provenienza della scheda")
    conditions: list[TextEvidence] = Field(
        default_factory=list,
        description="A quali condizioni il lavoro vale: accesso, dati, mezzi, chi o che cosa")
    artifacts: list[Artifact] = Field(default_factory=list, description="Artefatti")
    reported_works: list[ReportedWork] = Field(
        default_factory=list, description="Opere altrui riportate"
    )
    setup: Optional[CardSetup] = Field(None, description="Impostazione sperimentale")
    future_work: list[TextEvidence] = Field(default_factory=list, description="Lavori futuri")
    novelty_claims: list[TextEvidence] = Field(
        default_factory=list, description="Dichiarazioni di novità (mai verità)"
    )


# ============================================================================
# Protocol
# ============================================================================

@runtime_checkable
class CardService(Protocol):
    """Servizio delle schede."""

    def build_card(self, doc_id: DocId) -> Card:
        """Costruisce (o rilegge) la scheda di un documento."""
        ...

    def validate_card(self, card: Card) -> list[str]:
        """Nomi dei validatori falliti; ``[]`` = scheda valida."""
        ...
