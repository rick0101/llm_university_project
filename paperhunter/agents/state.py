"""Lo stato della pipeline di ``write`` e ciò che contiene: le sezioni da scrivere
(``SectionOutline``), quelle scritte (``SectionDraft``), i verdetti del Critic
(``VerificationResult``). Nello stato, e nei checkpoint, stanno come dict.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from enum import Enum
from typing import Annotated, Any, Optional, TypedDict, cast, get_type_hints

from pydantic import BaseModel, Field

from paperhunter.agents import draft
from paperhunter.agents.draft import Defect
from paperhunter.config import settings
from paperhunter.llm.roles import critics
from paperhunter.models import VerificationStatus


class SectionStatus(str, Enum):
    PENDING = "pending"  # non ancora scritta
    DRAFTED = "drafted"  # scritta o corretta, da verificare
    NEEDS_REVISION = "needs_revision"  # il Critic la rimanda, coi difetti
    VERIFIED = "verified"
    FINALIZED = "finalized"  # scritta dal codice: né Writer né Critic


class PipelinePhase(str, Enum):
    INIT = "init"
    WRITING = "writing"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    FAILED = "failed"


class SectionOutline(BaseModel):
    """Una sezione da scrivere (``structure.outline.sections_of``)."""
    key: str = Field(
        ...,
        description="Chiave univoca della sezione (snake_case, es. 's2_1')"
    )
    title: str = Field(..., description="Titolo della sezione")
    description: str = Field(
        "",
        description="Descrizione di cosa deve coprire la sezione"
    )
    target_length_words: int = Field(
        1500,
        ge=100, le=10000,
        description="Lunghezza target in parole"
    )
    key_topics: list[str] = Field(
        default_factory=list,
        description="Topic chiave da coprire nella sezione"
    )
    order: int = Field(
        0, ge=0,
        description="Ordine nella sequenza del paper (0-based)"
    )
    section_type: str = Field(
        "body",
        description="Tipo: 'abstract', 'introduction', 'body', 'discussion', 'conclusion', "
                    "'methodology'; 'part' è il titolo, con la descrizione, sopra le sue "
                    "sottosezioni"
    )
    parent_key: Optional[str] = Field(
        None,
        description="Chiave della sezione padre (per sotto-sezioni)"
    )
    papers: list[str] = Field(
        default_factory=list, description="``work_id`` dei paper di cui la sezione parla"
    )
    also: list[str] = Field(
        default_factory=list, description="``work_id`` di paper d'altre sezioni, da richiamare"
    )
    unlike: dict[str, str] = Field(
        default_factory=dict, description="Dei paper che vede, quelli diversi dagli altri, e che "
                                          "cosa hanno di diverso, se si sa "
                                          "(``structure.differences``)"
    )

    @property
    def is_written(self) -> bool:
        """Se la scrive il Writer: l'abstract è dell'Assembler, un ``part`` è solo un titolo con la
        descrizione dell'outline, la metodologia è del codice (``structure.methodology``)."""
        return self.section_type not in ("abstract", "part", "methodology")

    @property
    def min_words(self) -> int:
        """Sotto l'80% della lunghezza chiesta il Critic rimanda la sezione."""
        return int(self.target_length_words * 0.80)

    @property
    def min_sources(self) -> int:
        """Le fonti distinte che deve citare: non più dei paper di cui parla."""
        wanted = settings.agents.min_citations_per_section
        return min(wanted, len(self.papers)) if self.papers else wanted

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()

    @classmethod
    def from_dict(cls, data: dict[str, Any] | SectionOutline) -> SectionOutline:
        if isinstance(data, SectionOutline):
            return data
        return cls(**data)


class VerificationDetail(BaseModel):
    """Verification result for a single citation within a section."""
    occurrence_id: Optional[int] = Field(
        None,
        ge=0,
        description="Indice 0-based dell'occorrenza citazionale nel testo della sezione",
    )
    citation_key: str = Field(..., description="Chiave BibTeX verificata")
    claim_text: str = Field("", description="Che cosa la fonte deve sostenere, come nel survey")
    sentence: str = Field("", description="Tutta la frase, senza citazioni")
    before: str = Field("", description="Che cosa dicono le frasi che continua")
    evidence: list[str] = Field(
        default_factory=list, description="Le frasi della fonte: ``<doc_id>:<sid>``"
    )
    quotes: list[str] = Field(default_factory=list, description="Il loro testo, una per una")
    source_chunk_id: Optional[str] = Field(None, description="Chunk ID sorgente")
    source_text_excerpt: str = Field(
        "", description="Le stesse in breve: lo legge l'harness di valutazione")
    status: VerificationStatus = Field(
        VerificationStatus.SOURCE_NOT_FOUND,
        description="Esito della verifica"
    )
    confidence: float = Field(0.0, ge=0.0, le=1.0, description="Confidenza della verifica")
    reasoning: str = Field("", description="Spiegazione del Critic per questa verifica")
    judged_by: list[str] = Field(
        default_factory=list, description="I ruoli che l'hanno giudicata (``roles.critics``)")


class VerificationResult(BaseModel):
    """L'esito del Critic su una sezione: ogni citazione giudicata, e se la sezione passa."""
    section_key: str = Field(..., description="Chiave della sezione verificata")
    total_citations: int = Field(0, description="Numero totale di citazioni nella sezione")
    supported: int = Field(0, description="Citazioni SUPPORTED")
    partially_supported: int = Field(0, description="Citazioni PARTIALLY_SUPPORTED")
    not_supported: int = Field(0, description="Citazioni NOT_SUPPORTED")
    source_not_found: int = Field(0, description="Citazioni SOURCE_NOT_FOUND")
    details: list[VerificationDetail] = Field(
        default_factory=list,
        description="Dettaglio per ogni citazione verificata"
    )
    pass_rate: float = Field(
        0.0, ge=0.0, le=1.0,
        description="Percentuale di citazioni pienamente SUPPORTED / total"
    )
    decoys: int = Field(
        0, ge=0, description="Citazioni sbagliate apposta che i giudici hanno letto finora")
    decoys_accepted: int = Field(0, ge=0, description="Quante ne hanno accettate")
    passed: bool = Field(
        False,
        description="Se la sezione supera la soglia di verifica"
    )
    iteration: int = Field(
        1, ge=1,
        description="Numero di iterazione writer↔critic"
    )
    verified_at: Optional[datetime] = Field(None, description="Timestamp della verifica")

    def silent_judges(self) -> list[list[str]]:
        """Di ogni citazione accettata senza il giudizio di tutti, i giudici che non hanno
        risposto."""
        return [silent for one in self.details if one.status is VerificationStatus.SUPPORTED
                if (silent := [role for role in critics() if role not in one.judged_by])]

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict[str, Any] | VerificationResult) -> VerificationResult:
        return data if isinstance(data, VerificationResult) else cls(**data)


class SectionDraft(BaseModel):
    """Una sezione scritta, e a che punto è.

    ``marked`` è il testo con le citazioni e le loro evidenze (``agents.draft``): ``text``, quello
    del survey, si ricava da lì (``rewritten``).
    """
    section_key: str = Field(..., description="Chiave della sezione (corrisponde a SectionOutline.key)")
    title: str = Field("", description="Titolo della sezione")
    text: str = Field("", description="Testo della sezione in Markdown, con le chiavi")
    marked: str = Field("", description="Lo stesso, con la frase da cui viene ogni citazione")
    word_count: int = Field(0, description="Parole, senza le citazioni")
    status: SectionStatus = Field(
        SectionStatus.PENDING,
        description="Stato corrente della sezione"
    )
    iteration: int = Field(
        0, ge=0,
        description="Numero di iterazione di scrittura (0 = non ancora scritta)"
    )
    defects: list[Defect] = Field(
        default_factory=list, description="Che cosa deve correggere il Writer"
    )
    skipped: dict[str, str] = Field(
        default_factory=dict,
        description="I paper assegnati lasciati fuori (per chiave), e perché")
    drafted_at: Optional[datetime] = Field(None, description="Timestamp dell'ultima bozza")
    granted: int = Field(0, ge=0, description="Stesure in più, concesse da un ``--resume``")
    led_by: str = Field("", description="Il modello di ``lead_writer``, se la prima stesura è sua")

    @property
    def attempts_left(self) -> int:
        """Quante volte si può ancora riscrivere."""
        return max(0, settings.agents.max_writer_iterations + self.granted - self.iteration)

    def rewritten(self, marked: str, **fields: Any) -> SectionDraft:
        """La sezione con un altro testo, e gli altri campi dati."""
        return self.model_copy(update={
            "marked": marked, "text": draft.publish(marked),
            "word_count": draft.count_words(marked), **fields})

    def unique_citation_keys(self) -> set[str]:
        """Ritorna le chiavi BibTeX uniche usate nella sezione."""
        return set(draft.keys(self.marked))

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict[str, Any] | SectionDraft) -> SectionDraft:
        return data if isinstance(data, SectionDraft) else cls(**data)


# ============================================================================
# Lo stato
# ============================================================================

def _merged(existing: Mapping[str, dict], new: Mapping[str, dict]) -> dict[str, dict]:
    """Le voci di prima con quelle nuove, chiave per chiave: un nodo dà solo ciò che ha fatto."""
    return {**(existing or {}), **(new or {})}


def _appended(existing: Sequence[str], new: Sequence[str]) -> list[str]:
    """Gli errori di prima e quelli nuovi, senza ripeterli."""
    return list(dict.fromkeys([*(existing or []), *(new or [])]))


class SurveyState(TypedDict):
    """Ciò che i nodi si passano, e che sta nei checkpoint. ``Annotated`` dice come l'aggiornamento
    di un nodo si unisce a ciò che c'è; gli altri campi si sostituiscono."""

    outline: list[dict]  # SectionOutline, in ordine
    sections: Annotated[dict[str, dict], _merged]  # SectionDraft, per chiave
    verification_results: Annotated[dict[str, dict], _merged]  # VerificationResult, per chiave
    bibliography: list[str]  # le chiavi citate nel survey finito
    final_paper: str  # vuoto finché non è finito
    current_phase: str
    iteration_count: int  # giri write↔verify
    errors: Annotated[list[str], _appended]
    metadata: dict


def updated(state: SurveyState, update: Mapping[str, Any]) -> SurveyState:
    """Lo stato dopo un aggiornamento, com'è per LangGraph: il checkpoint si scrive nel nodo, prima
    che lo unisca lui."""
    hints = get_type_hints(SurveyState, include_extras=True)
    return cast(SurveyState, {**state, **{
        key: hints[key].__metadata__[0](state.get(key), value)
        if hasattr(hints[key], "__metadata__") else value for key, value in update.items()}})


def create_initial_state(outline: Sequence[SectionOutline] = (),
                         sections: Mapping[str, SectionDraft] = {},
                         metadata: Optional[dict] = None,
                         results: Mapping[str, VerificationResult] = {}) -> SurveyState:
    """Lo stato da cui parte ``write``. ``sections``: quelle già fatte, che nessuno scrive;
    ``results``: i giudizi di quelle che il Critic ha già letto."""
    return SurveyState(
        outline=[unit.to_dict() for unit in outline],
        sections={key: one.to_dict() for key, one in sections.items()},
        verification_results={key: one.to_dict() for key, one in results.items()},
        bibliography=[],
        final_paper="",
        current_phase=PipelinePhase.INIT.value,
        iteration_count=0,
        errors=[],
        metadata=metadata or {},
    )


def state_from_dict(data: Mapping[str, Any]) -> SurveyState:
    """Lo stato di un checkpoint, coi valori iniziali al posto di ciò che manca."""
    return cast(SurveyState, {key: value if data.get(key) is None else data[key]
                              for key, value in create_initial_state().items()})


def get_outline_from_state(state: Mapping[str, Any]) -> list[SectionOutline]:
    return [SectionOutline.from_dict(one) for one in state.get("outline") or []]


def get_sections_from_state(state: Mapping[str, Any]) -> dict[str, SectionDraft]:
    return {key: SectionDraft.from_dict(one) for key, one in (state.get("sections") or {}).items()}


def get_verifications_from_state(state: Mapping[str, Any]) -> dict[str, VerificationResult]:
    return {key: VerificationResult.from_dict(one)
            for key, one in (state.get("verification_results") or {}).items()}


def collect_all_citation_keys(state: Mapping[str, Any]) -> set[str]:
    """Le chiavi BibTeX citate nelle sezioni."""
    return {key for one in get_sections_from_state(state).values()
            for key in one.unique_citation_keys()}
