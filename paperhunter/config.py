"""
Le impostazioni di PaperHunter.

- config.yaml              → tutti i parametri applicativi (modelli, percorsi, tetti di spesa, ...)
- corpora/<nome>/corpus.yaml → il tema di un corpus e ciò che per lui cambia (``--corpus <nome>``)
- .env                     → solo API keys e segreti (mai committati)

Uso:
    from paperhunter.config import settings
    print(settings.openrouter.chat_model)
    print(settings.qdrant.embedding_dimension)

Chiavi tolte nelle versioni precedenti (``gemini:``, ``deepseek:``, i tier ``agents.*_model``,
``summarization:``, ``embedding.huggingface_model``...) si caricano e si ignorano; un provider
diverso da ``openrouter`` è un errore (``ConfigError``, exit 2).
"""

from __future__ import annotations

import logging
import math
import re
import shlex
from pathlib import Path
from typing import Annotated, Any, Literal, Optional

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsError

from paperhunter.commands import CLI_COMMANDS, REMOVED_COMMANDS
from paperhunter.errors import ConfigError

logger = logging.getLogger("paperhunter.config")

DEFAULT_CORPORA_DIR = "./corpora"
CORPUS_NAME = "corpus.yaml"  # nella cartella di ogni corpus
_CORPUS_NAME = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?")
_WORD = re.compile(r"[^\W\d_][\w'’]*")
_SMALL = frozenset("a an and as at by for from in into of on or over the to via with".split())

# =============================================================================
# Sotto-modelli Pydantic per ogni sezione del config.yaml
# =============================================================================

# Come correggere un provider tolto, per campo.
_PROVIDER_HINTS = {
    "llm_provider": (
        "imposta \"openrouter\" o togli la riga dal config (e LLM_PROVIDER dall'ambiente o "
        "dal .env)"
    ),
    "embedding.provider": (
        "imposta embedding.provider: \"openrouter\" (il modello è embedding.model) o togli la "
        "chiave dal config (e dalla variabile EMBEDDING dell'ambiente o del .env)"
    ),
}


def _only_openrouter(field: str, value: object) -> object:
    """Unico provider ammesso: ``openrouter``; un valore vecchio dà un messaggio chiaro."""
    if value != "openrouter":
        raise ValueError(f"{field} {value!r} non è più supportato: {_PROVIDER_HINTS[field]}")
    return value


def _slug(field: str, value: object) -> object:
    """Uno slug di modello OpenRouter: spazi ai bordi tolti, mai vuoto."""
    if not isinstance(value, str):
        return value  # il tipo lo controlla pydantic
    slug = value.strip()
    if not slug:
        raise ValueError(f"{field}: modello vuoto")
    return slug


class EmbeddingConfig(BaseModel):
    """Embedding via OpenRouter; la dimensione è ``qdrant.embedding_dimension``."""

    provider: Literal["openrouter"] = "openrouter"
    model: str = "google/gemini-embedding-2"

    @field_validator("provider", mode="before")
    @classmethod
    def _check_provider(cls, v: object) -> object:
        return _only_openrouter("embedding.provider", v)

    @field_validator("model", mode="before")
    @classmethod
    def _check_model(cls, v: object) -> object:
        return _slug("embedding.model", v)


class GrobidConfig(BaseModel):
    """Configurazione GROBID Docker per estrazione PDF strutturata."""
    base_url: str = "http://localhost:8070"
    # Se indicata, l'ingest si rifiuta di partire con un'altra versione.
    expected_version: Optional[str] = None
    timeout: int = 120
    # Per un PDF: quante volte si ritenta e quanti secondi si aspetta la prima (poi il doppio).
    max_retries: int = Field(2, ge=0)
    retry_wait: float = Field(5.0, ge=0)
    # Dopo tanti PDF di fila senza una risposta utile il guasto è del servizio: ci si ferma.
    breaker_failures: int = Field(8, ge=1)


class QdrantConfig(BaseModel):
    """``embedding_dimension`` è l'unica dimensione dei vettori: quella che si chiede al modello di
    embedding e quella della collezione dei passaggi (``index.dir``)."""
    embedding_dimension: int = Field(3072, ge=1)


class IngestionConfig(BaseModel):
    """Configurazione pipeline di ingestion incrementale."""
    pdf_base_dir: str = "./scaricati"
    tei_dir: str = "./data/tei"  # il TEI di GROBID di ogni documento
    hash_registry_path: str = "./data/hash_registry.json"  # della v3.6: lo legge corpus migrate
    fallback_to_pymupdf: bool = True
    # Come si chiama una cartella dei PDF, se il suo nome non basta.
    category_mapping: dict[str, str] = Field(default_factory=dict)


class PassagesConfig(BaseModel):
    """I passaggi, le unità dell'indice (``paperhunter.ingestion.passages``): dove si salvano e
    quanto sono lunghi, in token stimati (``token_counter.estimate_tokens``)."""
    dir: str = "./data/passages"
    min_tokens: int = Field(300, ge=1)
    target_tokens: int = 450  # oltre, un passaggio è più lungo di quanto si vorrebbe
    max_tokens: int = 600  # oltre, solo una frase che da sola è più lunga

    @model_validator(mode="after")
    def _in_order(self) -> PassagesConfig:
        if not self.min_tokens <= self.target_tokens <= self.max_tokens:
            raise ValueError("passages: deve essere min_tokens ≤ target_tokens ≤ max_tokens")
        return self


class IndexConfig(BaseModel):
    """L'indice dei passaggi (``paperhunter.indexing.vector_index``)."""
    dir: str = "./data/qdrant_v4"
    # I vettori già pagati (``paperhunter.indexing.embedder``): l'indice si rifà da qui gratis.
    vectors_path: str = "./data/vectors.sqlite"


class CardsConfig(BaseModel):
    """Le schede dei paper (``paperhunter.cards``)."""

    model_config = ConfigDict(extra="forbid")

    dir: str = "./data/cards"  # si pagano: non cancellarla
    workers: int = Field(4, ge=1)  # richieste insieme
    # Su 10 paper veri: 10 schede valide invece di 7, e il doppio dei confronti; costa 3-4 volte.
    thinking: bool = True
    appendix: bool = False  # anche le appendici nel testo dato al modello
    # Impronte di prompt di prima, le cui schede valgono ancora.
    accepted_prompts: list[str] = Field(default_factory=list)


class CatalogConfig(BaseModel):
    """Catalogo del corpus: lavori, documenti e chiavi (``paperhunter.catalog``)."""
    path: str = "./data/catalog.sqlite"


class ResolveConfig(BaseModel):
    """Le fonti del resolver bibliografico (``paperhunter.resolve.sources``)."""
    # Dal dump, con «python -m» sul modulo dblp_dump; vuoto: DBLP non si usa.
    dblp_index: str = "./data/dblp.sqlite"
    cache_path: str = "./cache/resolve.sqlite"  # le risposte di Crossref e arXiv
    cache_days: float = Field(30, gt=0)  # dopo, si chiede di nuovo
    # La variabile d'ambiente con l'indirizzo da dare a Crossref, che in cambio risponde meglio.
    contact_env: str = "CROSSREF_MAILTO"


class RetrievalConfig(BaseModel):
    """La ricerca (``indexing.retrieval_service``)."""
    prefetch: int = Field(50, ge=1)  # passaggi chiesti a ognuno dei due canali
    rrf_k: int = Field(60, ge=1)


class AgentsConfig(BaseModel):
    """Configurazione pipeline multi-agente (LangGraph)."""
    max_writer_iterations: int = 4
    min_citations_per_section: int = Field(
        5,
        ge=1,
        description="Numero minimo di fonti distinte richieste per ogni sezione verificata",
    )
    writer_context_tokens: int = Field(30_000, ge=1)  # il contesto di una sezione
    critic_two_pass: bool = True  # le prime stesure si rileggono intere, e poi tutto il survey


class SurveyConfig(BaseModel):
    """Di che cosa parla il survey. Entra nei prompt (``utils.prompt_loader``), che per il resto
    valgono per ogni tema: qui, e in ``output.title``, sta tutto ciò che è di un tema solo."""

    model_config = ConfigDict(extra="forbid")

    topic: str = ""  # in inglese, come si direbbe dopo «a survey on»
    scope: str = ""  # che cosa sta dentro e che cosa fuori, se il tema da solo non lo dice

    @field_validator("topic", "scope")
    @classmethod
    def _one_line(cls, v: str) -> str:
        return " ".join(v.split())


class OutputConfig(BaseModel):
    """Configurazione output e post-processing."""
    base_dir: str = "./output"
    title: str = ""  # vuoto: «A Survey on», e il tema (``Settings.title``)
    latex_template: str = "acl"
    generate_latex: bool = True

    @field_validator("latex_template")
    @classmethod
    def validate_latex_template(cls, v: str) -> str:
        allowed = {"acl", "ieeetran", "plain"}
        if v not in allowed:
            raise ValueError(f"latex_template deve essere uno di {allowed}, ricevuto: {v}")
        return v


SourceName = Literal["arxiv", "openalex", "semantic_scholar", "huggingface"]


class SearchConfig(BaseModel):
    """Il comando ``search`` (``paperhunter.search``)."""
    sources: list[SourceName] = Field(
        default_factory=lambda: ["arxiv", "openalex", "semantic_scholar"], min_length=1)
    max_results_per_source: int = Field(50, ge=1, le=100)  # per ogni domanda
    arxiv_categories: list[str] = Field(default_factory=list)  # vuoto: tutte
    checkpoint_dir: str = "./cache/search_checkpoints"  # una ricerca per file


class DownloadConfig(BaseModel):
    """Configurazione download PDF."""
    download_dir: str = "./scaricati"
    timeout: int = 30
    request_delay: float = 1.0  # secondi fra due richieste allo stesso sito
    together: int = Field(6, ge=1)  # paper insieme


class RateLimitingConfig(BaseModel):
    """Quante richieste insieme; OpenRouter non ha limiter."""
    grobid_concurrent: int = Field(4, ge=1)


def _without(values: dict, removed: frozenset[str], where: str) -> dict:
    """Le voci di una mappa della config, senza quelle che non servono più."""
    for name in sorted(removed & set(values)):
        logger.warning("%s: «%s» non c'è più, la voce è ignorata", where, name)
    return {name: value for name, value in values.items() if name not in removed}


class OpenRouterConfig(BaseModel):
    """Client OpenRouter unico: modelli per ruolo, generazione e tentativi.

    Il modello di un ruolo di chat è ``role_models.get(ruolo, chat_model)`` (ruoli in
    ``paperhunter.llm.roles``; una chiave che non è un ruolo di chat è un errore). Che cosa usare
    davvero lo dice ``config.yaml``: questi valori sono solo il punto di partenza.
    """

    api_base: str = "https://openrouter.ai/api/v1"
    chat_model: str = "deepseek/deepseek-v4.1-flash"
    role_models: dict[str, str] = Field(default_factory=dict)
    thinking_enabled: bool = True
    reasoning_effort: Literal["high", "max"] = "high"
    # Per i ruoli che ne vogliono un altro. Ai giudici si chiede sempre "max".
    role_efforts: dict[str, Literal["high", "max"]] = Field(default_factory=dict)
    # Lo stesso per i token d'uscita: di un modello caro OpenRouter vuole in cassa il massimo.
    role_max_output_tokens: dict[str, Annotated[int, Field(ge=1)]] = Field(default_factory=dict)
    max_output_tokens: int = Field(32768, ge=1)
    timeout: int = Field(1200, ge=1)  # secondi senza ricevere niente, non la durata
    # Tetto dei tentativi per richiesta: una chiamata può chiederne meno, mai di più.
    max_retries: int = Field(2, ge=0)
    # Minuti, in tutto, in cui si aspetta un servizio giù o pieno prima di contare i tentativi.
    outage_minutes: int = Field(0, ge=0)
    max_continuation_attempts: int = Field(2, ge=0)
    # Chi provare per primo fra i fornitori di uno stesso modello; None: OpenRouter distribuisce le
    # richieste, di preferenza a chi costa meno.
    provider_sort: Optional[Literal["price", "throughput", "latency"]] = None
    # Mai un fornitore che costa più di tante volte il più economico, per i token d'uscita.
    max_price_ratio: Optional[float] = Field(None, ge=1)

    @field_validator("chat_model", mode="before")
    @classmethod
    def _check_chat_model(cls, v: object) -> object:
        return _slug("openrouter.chat_model", v)

    @field_validator("role_models")
    @classmethod
    def _check_role_models(cls, v: dict[str, str]) -> dict[str, str]:
        from paperhunter.llm.roles import CHAT_ROLES, REMOVED_ROLES

        v = _without(v, REMOVED_ROLES, "openrouter.role_models")
        unknown = sorted(set(v) - set(CHAT_ROLES))
        if unknown:
            raise ValueError(
                f"openrouter.role_models: ruoli sconosciuti {unknown}; ruoli di chat: "
                f"{', '.join(CHAT_ROLES)} (il modello dell'embedding è embedding.model)"
            )
        empty = sorted(role for role, slug in v.items() if not slug.strip())
        if empty:
            raise ValueError(f"openrouter.role_models: modello vuoto per {empty}")
        return {role: slug.strip() for role, slug in v.items()}

    @field_validator("role_efforts", "role_max_output_tokens")
    @classmethod
    def _check_role_limits(cls, v: dict[str, Any]) -> dict[str, Any]:
        from paperhunter.llm.roles import CHAT_ROLES

        known = [role for role in CHAT_ROLES if role not in ("critic", "judge", "council")]
        if unknown := sorted(set(v) - set(known)):
            raise ValueError(f"openrouter: {unknown} non può avere un limite suo; ruoli: "
                             f"{', '.join(known)} (ai giudici si chiede sempre il massimo)")
        return v

    @model_validator(mode="after")
    def _check_judges(self) -> OpenRouterConfig:
        more = [self.role_models[role] for role in ("judge", "council") if role in self.role_models]
        models = [self.role_models.get("critic", self.chat_model), *more]
        if len(set(models)) < len(models):
            raise ValueError("openrouter.role_models: due letture dello stesso modello non sono "
                             f"due giudici ({', '.join(models)})")
        if "council" in self.role_models and "judge" not in self.role_models:
            raise ValueError("openrouter.role_models: council è il terzo giudice, manca il secondo "
                             "(judge)")
        return self


def _positive_eur(field: str, value: object) -> object:
    """Un tetto in €: numero finito > 0 (un booleano non è un numero), o la parola ``none``: nessun
    tetto. Un campo lasciato vuoto non lo toglie."""
    if value == "none":
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field}: atteso un numero di euro, o none, trovato {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field}: il tetto deve essere un numero finito > 0, trovato {value!r}")
    return float(value)


class BudgetConfig(BaseModel):
    """Tetto di spesa di un comando nel suo run, in € con 1 $ contato come 1 €.

    Il tetto di un comando è ``commands[comando]`` se c'è, altrimenti ``default_eur``;
    ``--budget-eur`` sulla riga di comando li sostituisce (e non entra nelle impronte del run).
    Conta la spesa del comando nel run (anche quella dei suoi avvii precedenti, per ``write
    --resume``), non quella degli altri comandi con lo stesso ``--run-id``. Le chiavi di
    ``commands`` devono essere comandi della CLI (``paperhunter.commands``). Un ``commands`` nel
    file sostituisce per intero quello di default. ``none`` (None) è nessun tetto.
    """

    model_config = ConfigDict(extra="forbid")

    default_eur: Optional[float] = 1.0
    commands: dict[str, Optional[float]] = Field(
        default_factory=lambda: {"write": 2.0, "index": 2.0, "cards": 2.0}
    )

    @field_validator("default_eur", mode="before")
    @classmethod
    def _check_default(cls, v: object) -> object:
        return _positive_eur("budget.default_eur", v)

    @field_validator("commands", mode="before")
    @classmethod
    def _check_commands(cls, v: object) -> object:
        if not isinstance(v, dict):
            return v  # il tipo lo controlla pydantic
        v = _without(v, REMOVED_COMMANDS, "budget.commands")
        unknown = sorted(str(name) for name in v if name not in CLI_COMMANDS)
        if unknown:
            raise ValueError(
                f"budget.commands: comandi sconosciuti {unknown}; comandi della CLI: "
                f"{', '.join(sorted(CLI_COMMANDS))}"
            )
        return {name: _positive_eur(f"budget.commands.{name}", value)
                for name, value in v.items()}


class CitabilityConfig(BaseModel):
    """Che cosa l'export finale pretende da ogni opera citata.

    Sempre una voce BibTeX uguale a quella verificata e un'identità in DBLP, Crossref (DOI) o arXiv
    (``latex_exporter.validate_citation_integrity``).
    """
    require_dblp: bool = Field(
        False,
        description="Se True, l'identità deve essere in DBLP",
    )
    final_latex_fail_on_error: bool = Field(
        True,
        description="Blocca l'export LaTeX se una citazione è mancante o non verificata",
    )


class StructureConfig(BaseModel):
    """La struttura del survey."""

    model_config = ConfigDict(extra="forbid")

    body_words: int = Field(14_000, ge=1000)  # parole del corpo

    @model_validator(mode="before")
    @classmethod
    def _no_facets(cls, v: object) -> object:
        return _without(v, frozenset({"facets"}), "structure") if isinstance(v, dict) else v


class LoggingConfig(BaseModel):
    """Messaggi a video e file di log (``utils/logging_setup.py``)."""
    level: str = "INFO"
    rich_enabled: bool = True
    log_file: str = "./logs/paperhunter.log"
    show_progress_bars: bool = True

    @field_validator("level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        v_upper = v.upper()
        if v_upper not in allowed:
            raise ValueError(f"Log level deve essere uno di {allowed}, ricevuto: {v}")
        return v_upper


# =============================================================================
# Settings principale — unisce YAML + .env
# =============================================================================

def _find_project_root() -> Path:
    """Risali le directory fino a trovare config.yaml o pyproject.toml."""
    current = Path(__file__).resolve().parent  # paperhunter/
    for parent in [current, current.parent] + list(current.parent.parents):
        if (parent / "config.yaml").exists() or (parent / "pyproject.toml").exists():
            return parent
    return current.parent  # Fallback: directory padre del package


def _load_yaml_config(config_path: Optional[Path] = None) -> dict:
    """Carica la configurazione dal file YAML.

    Args:
        config_path: Percorso esplicito al file YAML. Se None, cerca config.yaml
                     nella root del progetto.

    Returns:
        Dizionario con la configurazione: vuoto se il file è vuoto, o se manca il
        ``config.yaml`` di default (valgono i default del codice).

    Raises:
        ConfigError: percorso esplicito che non esiste o non si legge, YAML non valido,
            contenuto che non è una mappa o che ha chiavi non stringa.
    """
    explicit = config_path is not None
    if config_path is None:
        config_path = _find_project_root() / "config.yaml"

    if not config_path.exists():
        if explicit:
            raise ConfigError(f"File di config non trovato: {config_path}")
        return {}

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
        raise ConfigError(f"Config non leggibile ({config_path}): {e}") from e

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(
            f"Config non valida ({config_path}): attesa una mappa YAML, trovato "
            f"{type(data).__name__}"
        )
    bad_keys = [k for k in data if not isinstance(k, str)]
    if bad_keys:
        raise ConfigError(f"Config non valida ({config_path}): chiavi non stringa {bad_keys!r}")
    return data


def corpus_folder(name: str, corpora_dir: Any = None) -> Path:
    """La cartella del corpus ``name``, che ci sia o no.

    Raises:
        ConfigError: non è il nome di una cartella.
    """
    if not _CORPUS_NAME.fullmatch(name):
        raise ConfigError(f"{name!r} non può essere il nome di un corpus: lettere minuscole, "
                          "cifre, trattini (al più 64)")
    return Path(corpora_dir or settings.corpora_dir) / name


def _of_corpus(data: dict, name: str, config_path: Optional[Path]) -> dict:
    """La configurazione ``data`` (di ``config_path``) per il corpus ``name``: le cartelle sono le
    sue, il tema e il titolo li dice il suo file, e tutto il resto è quello di ``data``, salvo ciò
    che lui cambia."""
    folder = corpus_folder(name, data.get("corpora_dir") or DEFAULT_CORPORA_DIR)
    if not (folder / CORPUS_NAME).is_file():
        there = sorted(path.parent.name for path in folder.parent.glob(f"*/{CORPUS_NAME}"))
        cli = "paperhunter" + (f" --config {shlex.quote(str(config_path))}" if config_path else "")
        raise ConfigError(f"nessun corpus {name!r} in {folder.parent}: " + (
            f"ci sono {', '.join(there)}" if there else "non ce ne sono") +
            f". Per farlo: «{cli} search --corpus {name} --topic TESTO», che ne cerca i paper, o "
            f"«{cli} corpus new {name} --topic TESTO»")
    mine = {
        "ingestion": {"pdf_base_dir": "pdf", "tei_dir": "data/tei",
                      "hash_registry_path": "data/hash_registry.json"},
        "download": {"download_dir": "pdf"},
        "search": {"checkpoint_dir": "searches"},
        "passages": {"dir": "data/passages"},
        "index": {"dir": "data/qdrant_v4", "vectors_path": "data/vectors.sqlite"},
        "cards": {"dir": "data/cards"},
        "catalog": {"path": "data/catalog.sqlite"},
        "output": {"base_dir": "output"},
    }
    paths = {section: {key: str(folder / path) for key, path in some.items()}
             for section, some in mine.items()}
    # Ciò che in config.yaml è di un altro corpus.
    inherited = {key: value for key, value in data.items() if key != "survey"}
    paths["output"]["title"], paths["ingestion"]["category_mapping"] = "", None
    # Una sezione senza più voci non cambia niente.
    own = {key: value for key, value in _load_yaml_config(folder / CORPUS_NAME).items()
           if value is not None}
    return _merged(_merged(inherited, paths), own)


def _merged(below: dict, above: dict) -> dict:
    """``above`` sopra a ``below``, sezione per sezione; una voce ``None`` toglie quella sotto."""
    found = dict(below)
    for key, value in above.items():
        if isinstance(value, dict) and isinstance(found.get(key), dict):
            found[key] = _merged(found[key], value)
        elif value is None:
            found.pop(key, None)
        else:
            found[key] = value
    return found


def _load(config_path: Optional[Path], corpus: str) -> dict:
    """Ciò che dicono i file: ``config.yaml`` e, se si lavora su un corpus, il suo."""
    data = _load_yaml_config(config_path)
    return _of_corpus(data, corpus, config_path) if corpus else data


class Settings(BaseSettings):
    """Configurazione centralizzata dell'applicazione.
    
    Carica da due fonti:
    - config.yaml  → parametri applicativi (sotto-modelli tipizzati)
    - .env          → API keys e segreti
    
    Uso:
        from paperhunter.config import settings
        
        # Accesso a sotto-sezioni
        settings.openrouter.chat_model     # → "deepseek/deepseek-v4.1-flash-1214"
        settings.passages.max_tokens       # → 600

        # API keys (da .env)
        settings.openrouter_api_key
    """
    
    # --- Provider LLM: solo OpenRouter ---
    llm_provider: Literal["openrouter"] = "openrouter"

    # --- API Keys (da .env) ---
    openrouter_api_key: str = ""
    semantic_scholar_api_key: str = ""
    openalex_api_key: str = ""

    # --- I corpus, uno per cartella (``paperhunter.corpora``) ---
    corpora_dir: str = DEFAULT_CORPORA_DIR
    _corpus: str = PrivateAttr("")
    _config: str = PrivateAttr("")

    # --- Sotto-configurazioni (da config.yaml) ---
    survey: SurveyConfig = Field(default_factory=SurveyConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    grobid: GrobidConfig = Field(default_factory=GrobidConfig)
    qdrant: QdrantConfig = Field(default_factory=QdrantConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    passages: PassagesConfig = Field(default_factory=PassagesConfig)
    index: IndexConfig = Field(default_factory=IndexConfig)
    cards: CardsConfig = Field(default_factory=CardsConfig)
    catalog: CatalogConfig = Field(default_factory=CatalogConfig)
    resolve: ResolveConfig = Field(default_factory=ResolveConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    agents: AgentsConfig = Field(default_factory=AgentsConfig)
    openrouter: OpenRouterConfig = Field(default_factory=OpenRouterConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    download: DownloadConfig = Field(default_factory=DownloadConfig)
    rate_limiting: RateLimitingConfig = Field(default_factory=RateLimitingConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    citability: CitabilityConfig = Field(default_factory=CitabilityConfig)
    structure: StructureConfig = Field(default_factory=StructureConfig)
    
    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",  # Ignora campi extra nel .env
    }

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _check_llm_provider(cls, v: object) -> object:
        return _only_openrouter("llm_provider", v)

    @property
    def corpus(self) -> str:
        """Il corpus su cui si lavora (``--corpus``); vuoto per quello di ``config.yaml``."""
        return self._corpus

    @property
    def config_file(self) -> str:
        """Il file letto (``--config``); vuoto per il ``config.yaml`` del progetto."""
        return self._config

    @property
    def topic(self) -> str:
        """Il tema del survey.

        Raises:
            ConfigError: non è scritto.
        """
        if not self.survey.topic:
            raise ConfigError(
                "manca il tema del survey: scrivi survey.topic in " + (
                    str(corpus_folder(self.corpus, self.corpora_dir) / CORPUS_NAME)
                    if self.corpus else "config.yaml") +
                ", in inglese, come si direbbe dopo «a survey on»")
        return self.survey.topic

    @property
    def acronyms(self) -> frozenset[str]:
        """Le sigle scritte nel tema: chi legge il survey le conosce."""
        return frozenset(re.findall(r"\b[A-Z]{2,8}(?=s?\b)", self.survey.topic))

    @property
    def title(self) -> str:
        """Il titolo del survey: ``output.title``, o quello che viene dal tema."""
        return self.output.title.strip() or "A Survey on " + _WORD.sub(
            lambda word: word[0] if word[0] in _SMALL else word[0][0].upper() + word[0][1:],
            self.topic)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        """Le variabili d'ambiente/.env sovrascrivono il profilo YAML.

        ``config.yaml`` resta il default versionato; ambiente e ``.env`` lo correggono senza
        modificare il repository (``LLM_PROVIDER`` ammette solo ``openrouter``).
        """
        return (
            env_settings,
            dotenv_settings,
            init_settings,
            file_secret_settings,
        )
    

def _build_settings(config_path: Optional[Path] = None, corpus: str = "") -> Settings:
    """Costruisce l'istanza Settings unendo YAML + .env.
    
    Args:
        config_path: Percorso esplicito al config.yaml (opzionale).
        corpus: Il corpus su cui lavorare; vuoto per quello di config.yaml.
    
    Returns:
        Istanza Settings completamente inizializzata.

    Raises:
        ConfigError: file non valido (vedi ``_load_yaml_config``), valori che non passano la
            validazione di ``Settings`` (file, variabili d'ambiente o ``.env``) o una variabile
            d'ambiente che non si decodifica (``SettingsError``, es. JSON non valido).
    """
    yaml_data = _load(config_path, corpus)
    try:
        found = Settings(**yaml_data)
    except (ValidationError, SettingsError) as e:
        where = config_path or default_config_path()
        raise ConfigError(f"Config non valida ({where}, " + (
            f"{CORPUS_NAME} di {corpus}, " if corpus else "") + f"ambiente, .env): {e}") from e
    found._corpus, found._config = corpus, str(config_path or "")
    return found


def default_config_path() -> Path:
    """Il ``config.yaml`` letto senza ``--config``: quello della radice del progetto."""
    return _find_project_root() / "config.yaml"


class _FileOnlySettings(Settings):
    """Settings del solo file YAML: niente variabili d'ambiente e niente ``.env``.

    ``env_file=None``: la sorgente ``.env`` si costruisce comunque e, con un nome di file,
    lo leggerebbe anche senza usarlo.
    """

    model_config = {"env_file": None}

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        return (init_settings,)


def load_file_settings(config_path: Optional[Path] = None, corpus: str = "") -> Settings:
    """Settings costruiti dai soli file di config, per confrontarli con quelli effettivi.

    Non legge l'ambiente né ``.env``. Solleva ``ConfigError`` se il file non si legge o non è
    una mappa (vedi ``_load_yaml_config``) e ``ValidationError`` se il file da solo non è una
    config valida (per esempio un valore che solo l'ambiente corregge).
    """
    return _FileOnlySettings(**_load(config_path, corpus))


# Istanza globale singleton. Si costruisce all'import dal config.yaml di default: se quello è
# rotto ogni comando esce con 2 (ConfigError), anche con un --config valido.
settings = _build_settings()


def reload_settings(config_path: Optional[Path] = None, corpus: str = "") -> Settings:
    """Ricarica la configurazione (utile per test o cambio config a runtime).
    
    Args:
        config_path: Percorso esplicito al config.yaml (opzionale).
        corpus: Il corpus su cui lavorare; vuoto per quello di config.yaml.
    
    Returns:
        Nuova istanza Settings.
    """
    global settings
    settings = _build_settings(config_path, corpus)
    return settings
