"""
Pydantic models for data validation in PaperHunter.

Modelli di dominio per l'intero workflow: ricerca, scrittura multi-agente, post-processing.
"""

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


# ============================================================================
# Enums
# ============================================================================

class SourceType(str, Enum):
    """Dove si è trovato un paper."""
    ARXIV = "arxiv"
    OPENALEX = "openalex"
    SEMANTIC_SCHOLAR = "semantic_scholar"
    HUGGINGFACE = "huggingface"


class VerificationStatus(str, Enum):
    """Stato di verifica di una citazione."""
    SUPPORTED = "SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    NOT_SUPPORTED = "NOT_SUPPORTED"
    SOURCE_NOT_FOUND = "SOURCE_NOT_FOUND"


# ============================================================================
# Paper
# ============================================================================

class Paper(BaseModel):
    """Un paper trovato da una ricerca. L'identità di un documento del corpus è nel catalogo."""

    model_config = ConfigDict(use_enum_values=True, validate_default=True)

    title: str
    authors: list[str] = Field(default_factory=list)
    abstract: str = ""
    url: str  # la sua pagina
    pdf_urls: list[str] = Field(default_factory=list)  # dove può essere il PDF, in ordine
    source: SourceType = SourceType.ARXIV  # chi l'ha trovato per primo
    published_date: Optional[datetime] = None
    arxiv_id: Optional[str] = None
    doi: Optional[str] = None


class DownloadResult(BaseModel):
    """Com'è andato il download di un paper."""

    success: bool
    file_path: Optional[str] = None
    method: Optional[str] = None  # da dove viene (``search.download``); dedup: c'era già
    error_message: Optional[str] = None
    skipped: bool = False  # il PDF c'era già
    temporary: bool = False  # un guasto che può passare: riprovando può arrivare
    silent: bool = False  # non ha risposto nessuno: può essere la rete
    later: bool = False  # adesso è inutile riprovare: chi ce l'ha ha detto più tardi, o domani


# ============================================================================
# Contratti v4: riesportati da paperhunter.contracts
# ============================================================================
# Il resto del codice importa i contratti da qui; nessun nome dei contratti va definito
# in questo file (test di layout).
from paperhunter.contracts import *  # noqa: E402,F401,F403
