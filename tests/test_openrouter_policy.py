"""Politica OpenRouter: un solo provider, modello per ruolo, niente SDK Google o HF.

Qui resta anche la prova che non c'è più un percorso per le figure dei PDF.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.real_factory  # verifica le vere fabbriche

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "paperhunter"
# Default del codice e modello del run in config.yaml.
SLUG = "deepseek/deepseek-v4.1-flash"
RUN_SLUG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["openrouter"][
    "chat_model"
]  # il modello del run si cambia solo in config.yaml


def _load(monkeypatch, tmp_path: Path, text: str):
    """``_build_settings`` su un file in tmp, senza ``.env`` né ``LLM_PROVIDER`` nell'ambiente."""
    from paperhunter.config import _build_settings

    monkeypatch.chdir(tmp_path)  # nessun .env
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return _build_settings(path)


# ============================================================================
# Profilo versionato e fabbriche
# ============================================================================

def test_runtime_profile_uses_v41_flash_via_openrouter_for_every_role(monkeypatch):
    """Tutti i ruoli di chat sullo stesso slug tranne chi scrive il corpo, chi scrive le parti che
    parlano di tutto il survey, che costa caro e risponde quattro volte, e il secondo giudice; chi
    scrive non è della famiglia di chi giudica, e i giudici sono di due. Il ragionamento al massimo,
    coi token e i tentativi per arrivare in fondo, tranne a chi scrive e a chi fa molte domande
    piccole (piani, righe delle tabelle, titoli e abstract)."""
    from paperhunter.config import settings
    from paperhunter.llm.roles import CHAT_ROLES, critics, model_for_role
    from paperhunter.utils.llm_factory import get_embedding_model, get_llm

    cfg = settings.openrouter
    assert settings.llm_provider == "openrouter"
    assert cfg.chat_model == RUN_SLUG
    assert set(cfg.role_models) == {"writer", "lead_writer", "judge"}
    assert critics() == ("critic", "judge")
    judges = {model_for_role(role).split("/")[0] for role in critics()}
    assert len(judges) == 2 and not judges & {
        model_for_role(role).split("/")[0] for role in ("writer", "lead_writer")}
    assert (cfg.thinking_enabled, cfg.reasoning_effort) == (True, "max")
    assert (cfg.max_output_tokens, cfg.timeout, cfg.max_retries,
            cfg.max_continuation_attempts) == (384000, 600, 5, 2)
    assert settings.cards.thinking
    assert set(CHAT_ROLES) - set(critics()) == {
        "writer", "lead_writer", "reviser", "council", "relevance_filter", "cards", "planner"}
    assert {model_for_role(role) for role in set(CHAT_ROLES) - set(cfg.role_models)} == {RUN_SLUG}

    monkeypatch.setattr(settings, "openrouter_api_key", "test-key")
    for role in CHAT_ROLES:
        llm = get_llm(role)
        assert (llm.role, llm.model, llm.provider) == (role, model_for_role(role), "openrouter")
        effort = "high" if role in {
            "planner", "writer", "lead_writer", "relevance_filter"} else "max"
        tokens = {"lead_writer": 32000, "relevance_filter": 65536}.get(role, 384000)
        assert (llm.thinking_enabled, llm.reasoning_effort) == (True, effort)
        assert (llm.max_tokens, llm.timeout, llm.max_retries) == (tokens, 600, 5)
        assert llm.max_continuation_attempts == 2
        assert llm.patience == 60 * cfg.outage_minutes == 3600
        assert llm.provider_sort == cfg.provider_sort == "price" and cfg.max_price_ratio == 5
    assert get_embedding_model().patience == 3600
    short = get_llm("writer", max_tokens=4096, timeout_seconds=90, thinking_enabled=False)
    assert (short.max_tokens, short.timeout, short.thinking_enabled) == (4096, 90, False)


def test_role_models_override_only_their_role(monkeypatch):
    from paperhunter.config import settings
    from paperhunter.llm.roles import model_for_role
    from paperhunter.utils.llm_factory import get_llm

    monkeypatch.setattr(settings, "openrouter_api_key", "test-key")
    monkeypatch.setattr(settings.openrouter, "role_models", {"critic": "altro/critic"})
    assert model_for_role("critic") == "altro/critic"
    assert model_for_role("writer") == RUN_SLUG
    assert get_llm("critic").model == "altro/critic"
    assert get_llm("writer").model == RUN_SLUG


def test_embedding_comes_from_the_embedding_section(monkeypatch):
    from paperhunter.config import settings
    from paperhunter.llm.roles import model_for_role
    from paperhunter.utils.llm_factory import get_embedding_model

    assert (settings.embedding.provider, settings.embedding.model) == (
        "openrouter", "google/gemini-embedding-2")
    assert settings.qdrant.embedding_dimension == 3072
    assert model_for_role("embedding") == "google/gemini-embedding-2"

    monkeypatch.setattr(settings, "openrouter_api_key", "test-key")
    emb = get_embedding_model()
    assert (emb.model_name, emb.dimensions, emb.max_retries) == (
        "google/gemini-embedding-2", 3072, 5)


def test_embedding_dimension_and_retries_come_from_the_config(monkeypatch):
    """La dimensione attesa dei vettori è ``qdrant.embedding_dimension`` (mai un numero fisso), i
    tentativi ``openrouter.max_retries``."""
    from paperhunter.config import settings
    from paperhunter.utils.llm_factory import get_embedding_model

    monkeypatch.setattr(settings, "openrouter_api_key", "test-key")
    monkeypatch.setattr(settings.qdrant, "embedding_dimension", 1536)
    monkeypatch.setattr(settings.openrouter, "max_retries", 0)
    emb = get_embedding_model()
    assert (emb.dimensions, emb.max_retries) == (1536, 0)


def test_versioned_config_file_alone_selects_openrouter():
    """Il ``config.yaml`` versionato da solo (senza l'``LLM_PROVIDER`` che il conftest mette
    nell'ambiente e senza ``.env``) sceglie OpenRouter per chat ed embedding."""
    from paperhunter.config import load_file_settings

    s = load_file_settings(ROOT / "config.yaml")
    assert (s.llm_provider, s.embedding.provider) == ("openrouter", "openrouter")
    assert (s.openrouter.chat_model, s.embedding.model) == (RUN_SLUG, "google/gemini-embedding-2")


@pytest.mark.parametrize("role", ["flash", "pro", "judge_safety", "embedding", ""])
def test_unknown_chat_role_is_a_config_error(monkeypatch, role):
    from paperhunter.config import settings
    from paperhunter.errors import ConfigError
    from paperhunter.utils.llm_factory import get_llm

    monkeypatch.setattr(settings, "openrouter_api_key", "test-key")
    with pytest.raises(ConfigError, match="Ruolo LLM sconosciuto"):
        get_llm(role)


def test_missing_api_key_is_a_config_error_before_any_client(monkeypatch):
    import openai

    from paperhunter.config import settings
    from paperhunter.errors import ConfigError
    from paperhunter.utils.llm_factory import get_embedding_model, get_llm

    def no_client(*args, **kwargs):
        raise AssertionError("nessun client senza chiave")

    monkeypatch.setattr(openai, "OpenAI", no_client)
    monkeypatch.setattr(settings, "openrouter_api_key", "")
    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
        get_llm("writer")
    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
        get_embedding_model()


# ============================================================================
# Config: provider tolti, chiavi vecchie, role_models
# ============================================================================

@pytest.mark.parametrize("text", [
    "llm_provider: deepseek\n",
    "llm_provider: google\n",
    "llm_provider: huggingface\n",
    "embedding:\n  provider: huggingface\n",
    "embedding:\n  provider: google\n",
])
def test_removed_providers_in_the_file_are_config_errors(monkeypatch, tmp_path, text):
    from paperhunter.errors import ConfigError

    with pytest.raises(ConfigError, match="openrouter"):
        _load(monkeypatch, tmp_path, text)


def test_removed_provider_from_the_environment_is_a_config_error(monkeypatch, tmp_path):
    from paperhunter.errors import ConfigError

    assert _load(monkeypatch, tmp_path, "llm_provider: openrouter\n").llm_provider == "openrouter"
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    from paperhunter.config import _build_settings

    with pytest.raises(ConfigError, match="togli la riga"):
        _build_settings(tmp_path / "config.yaml")


@pytest.mark.parametrize("role_models", [
    "    embedding: google/gemini-embedding-2\n",
    "    judge_safety: x/y\n",
    "    flash: x/y\n",
    "    writer: ''\n",
    "    critic: x/y\n    judge: x/y\n",  # due letture dello stesso modello non sono due giudici
    "    judge: deepseek/deepseek-v4.1-flash\n",
    "    judge: x/y\n    council: x/y\n",
    "    judge: x/y\n    council: deepseek/deepseek-v4.1-flash\n",
    "    council: x/y\n",  # un terzo senza il secondo
])
def test_bad_role_models_are_config_errors(monkeypatch, tmp_path, role_models):
    from paperhunter.errors import ConfigError

    with pytest.raises(ConfigError, match="role_models"):
        _load(monkeypatch, tmp_path, "openrouter:\n  role_models:\n" + role_models)


@pytest.mark.parametrize(("text", "match"), [
    ("openrouter:\n  chat_model: ''\n", "openrouter.chat_model: modello vuoto"),
    ("openrouter:\n  chat_model: '   '\n", "openrouter.chat_model: modello vuoto"),
    ("embedding:\n  model: ''\n", "embedding.model: modello vuoto"),
    ("embedding:\n  model: ' '\n", "embedding.model: modello vuoto"),
    ("openrouter:\n  role_models:\n    critic: '  '\n", r"role_models: modello vuoto"),
    ("qdrant:\n  embedding_dimension: 0\n", "qdrant.embedding_dimension"),
    ("openrouter:\n  max_retries: -1\n", "openrouter.max_retries"),
])
def test_bad_model_values_are_config_errors(monkeypatch, tmp_path, text, match):
    from paperhunter.errors import ConfigError

    with pytest.raises(ConfigError, match=match):
        _load(monkeypatch, tmp_path, text)


def test_model_slugs_are_stripped(monkeypatch, tmp_path):
    from paperhunter.llm.roles import model_for_role

    s = _load(monkeypatch, tmp_path, (
        "openrouter:\n  chat_model: ' acme/chat '\n  role_models:\n    critic: ' acme/critic\t'\n"
        "embedding:\n  model: ' acme/embed '\n"
    ))
    assert s.openrouter.chat_model == "acme/chat"
    assert s.openrouter.role_models == {"critic": "acme/critic"}
    assert s.embedding.model == "acme/embed"
    assert (model_for_role("writer", s), model_for_role("critic", s),
            model_for_role("embedding", s)) == ("acme/chat", "acme/critic", "acme/embed")


def test_legacy_embedding_provider_hint_names_its_own_key(monkeypatch, tmp_path):
    from paperhunter.errors import ConfigError

    with pytest.raises(ConfigError) as info:
        _load(monkeypatch, tmp_path, "embedding:\n  provider: huggingface\n")
    text = str(info.value)
    assert "embedding.provider 'huggingface' non è più supportato" in text
    assert "imposta embedding.provider" in text and "LLM_PROVIDER" not in text


def test_the_model_of_a_role_is_part_of_the_write_fingerprint(monkeypatch, tmp_path):
    """``write --resume`` rifiuta se cambia il modello di un ruolo di write."""
    from paperhunter.runs.checkpoints import config_models

    base = config_models(_load(monkeypatch, tmp_path, "llm_provider: openrouter\n"))
    other = config_models(_load(monkeypatch, tmp_path, (
        "openrouter:\n  role_models:\n    critic: acme/critic\n")))
    assert (base["critic"], other["critic"]) == (SLUG, "acme/critic")
    assert other != base and {k: v for k, v in other.items() if k != "critic"} == {
        k: v for k, v in base.items() if k != "critic"}


def test_old_keys_load_and_are_ignored(monkeypatch, tmp_path):
    """Un config della v3.6 si carica: le sezioni e le chiavi tolte si ignorano."""
    s = _load(monkeypatch, tmp_path, (
        "llm_provider: openrouter\n"
        "google_api_key: x\n"
        "deepseek:\n  flash_model: deepseek-v4-flash\n  reasoning_effort: max\n"
        "gemini:\n  flash_model: gemini-2.5-flash\n"
        "embedding:\n  provider: openrouter\n  huggingface_model: BAAI/bge-m3\n"
        "  dimension: 1024\n"
        "agents:\n  writer_model: pro\n  critic_model: flash\n  cross_encoder_model: x\n"
        "summarization:\n  use_pro_for_l1: true\n  allow_flash_fallback: true\n"
        "rate_limiting:\n  gemini_rpm: 5\n"
        "openrouter:\n  max_tokens: 10\n"
    ))
    assert s.llm_provider == "openrouter"
    assert s.embedding.model == "google/gemini-embedding-2"
    assert s.qdrant.embedding_dimension == 3072  # unica dimensione: quella di qdrant
    assert s.openrouter.max_output_tokens == 32768
    for name in ("deepseek", "gemini", "google_api_key", "deepseek_api_key"):
        assert not hasattr(s, name)
    assert not hasattr(s.agents, "writer_model")
    assert not hasattr(s, "summarization")
    assert not hasattr(s.embedding, "huggingface_model")


# ============================================================================
# Niente SDK Google/HF, né i resti del profilo DeepSeek nativo
# ============================================================================

def test_no_google_or_huggingface_sdk_and_no_native_deepseek_left():
    pattern = re.compile(
        r"google\.genai|google_genai|langchain_google_genai|ApiKeyManager|"
        r"ProAvailabilityTracker|HuggingFaceEmbedding|sentence_transformers|DeepSeekLLM|"
        r"get_flash_llm|get_pro_llm|api\.deepseek\.com"
    )
    this_file = Path(__file__).resolve()
    offenders = []
    for base in (ROOT / "paperhunter", ROOT / "tests"):
        for path in base.rglob("*.py"):
            if path.resolve() == this_file or "__pycache__" in path.parts:
                continue
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if pattern.search(line):
                    offenders.append(f"{path.relative_to(ROOT)}:{number}")
    assert offenders == []

    removed = {"google-genai", "llama-index-llms-google-genai",
               "llama-index-embeddings-google-genai", "langchain-google-genai",
               "llama-index-embeddings-huggingface", "sentence-transformers"}
    tomllib = pytest.importorskip("tomllib")  # da Python 3.11
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    declared = list(project["dependencies"])
    for extra in project.get("optional-dependencies", {}).values():
        declared += extra
    names = {re.split(r"[<>=!~\[ ;]", dep, maxsplit=1)[0].lower() for dep in declared if dep}
    assert names & removed == set()
    assert "openai" in names


# ============================================================================
# Ogni punto di chiamata chiede l'LLM del suo ruolo
# ============================================================================

# Modulo → ruoli passati a ``get_llm`` (letterali). Un ruolo di un altro modulo è un errore:
# la riga ``call/1`` e il modello per ruolo della config sarebbero sbagliati.
ROLE_OF_MODULE = {
    "paperhunter/agents/critic_agent.py": {"<role>", "reviser"},  # ``roles.critics``, e chi ricuce
    "paperhunter/agents/writer_agent.py": {"<role>", "lead_writer", "reviser"},  # writer o planner
    "paperhunter/cards/builder.py": {"cards"},
    "paperhunter/search/queries.py": {"planner"},
    "paperhunter/search/screening.py": {"relevance_filter"},
    "paperhunter/structure/outline.py": {"planner"},
}


def test_each_module_asks_get_llm_only_for_its_own_role():
    found: dict[str, set[str]] = {}
    for path in sorted(PKG.rglob("*.py")):
        if {"graphify-out", "__pycache__"} & set(path.parts):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            func = getattr(node, "func", None)
            name = getattr(func, "id", None) or getattr(func, "attr", None)
            if not isinstance(node, ast.Call) or name != "get_llm":
                continue
            arg = node.args[0] if node.args else next(
                (k.value for k in node.keywords if k.arg == "role"), None)
            role = arg.value if isinstance(arg, ast.Constant) else f"<{ast.unparse(arg)}>"
            found.setdefault(path.relative_to(ROOT).as_posix(), set()).add(role)
    assert found == ROLE_OF_MODULE


def test_the_questions_of_a_search_do_not_wait_for_the_longest_reasoning(monkeypatch):
    """Chi cerca aspetta le domande davanti al terminale; il ruolo è lo stesso dell'outline."""
    from paperhunter.config import settings
    from paperhunter.search import queries

    monkeypatch.setattr(settings, "openrouter_api_key", "test-key")
    llm = queries.chat()
    assert (llm.role, llm.reasoning_effort) == ("planner", "high")


class _Asked(BaseException):
    """Il ruolo chiesto a ``get_llm``: ferma la funzione lì (attraversa ``except Exception``)."""


@pytest.fixture
def asked_role(monkeypatch):
    """``get_llm`` finto, ovunque sia stato importato: solleva ``_Asked(ruolo)``."""
    import paperhunter.agents.critic_agent  # noqa: F401  (import prima della sostituzione)
    import paperhunter.agents.writer_agent  # noqa: F401
    from paperhunter.utils import llm_factory

    def spy(role, **kwargs):
        raise _Asked(role)

    monkeypatch.setattr(llm_factory, "get_llm", spy)
    for name, mod in list(sys.modules.items()):
        if name.startswith("paperhunter") and "get_llm" in getattr(mod, "__dict__", {}):
            monkeypatch.setattr(mod, "get_llm", spy)

    def run(call) -> str:
        with pytest.raises(_Asked) as info:
            call()
        return info.value.args[0]

    return run


def test_each_call_site_passes_its_own_role(asked_role):
    from paperhunter.agents import critic_agent, writer_agent
    from paperhunter.agents.state import SectionDraft
    from paperhunter.search import queries, screening

    calls = {
        "relevance_filter": [screening.chat],
        "planner": [queries.chat],
        "critic": [lambda: critic_agent._ask("testo", "critic", [])],
        "writer": [lambda: writer_agent.first_draft("testo", re.compile("x"), "writer")],
        "lead_writer": [lambda: writer_agent.led("testo", re.compile("."), [], {})],
        "reviser": [lambda: writer_agent.corrected(
            "testo", SectionDraft(section_key="a", marked="One."), [], {})],
    }
    for role, sites in calls.items():
        assert [asked_role(site) for site in sites] == [role] * len(sites), role


# ============================================================================
# Nessun percorso per le figure dei PDF
# ============================================================================

def test_runtime_profile_has_only_openrouter_and_no_image_settings():
    """Il profilo versionato non ha più impostazioni per le immagini."""
    from paperhunter.config import Settings, settings

    assert settings.llm_provider == "openrouter"
    assert settings.embedding.provider == "openrouter"
    for name in (
        "visual_features_enabled",
        "figure_extraction",
        "image_filtering",
        "figure_agent",
    ):
        assert name not in Settings.model_fields
        assert not hasattr(settings, name)
    assert set(type(settings.qdrant).model_fields) == {"embedding_dimension"}


def test_figures_cli_is_gone():
    """`cmd_figures` e il sottocomando `figures` non esistono più (prima: uscita 2)."""
    from paperhunter import main

    assert not hasattr(main, "cmd_figures")
    with pytest.raises(SystemExit):
        main.build_parser().parse_args(["figures"])


def test_visual_modules_are_gone_from_the_package():
    """`render_figure` e il resto del percorso visuale non sono più importabili."""
    import importlib

    for module in (
        "paperhunter.agents.figure_agent",
        "paperhunter.agents.figure_agent.renderer",
        "paperhunter.ingestion.figure_extractor",
        "paperhunter.ingestion.image_relevance_filter",
        "paperhunter.utils.multimodal_embedder",
        "paperhunter.postprocessing.figure_resolver",
    ):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(module)


def test_package_and_prompts_have_no_visual_path_left():
    """Nel package e nei prompt non resta il percorso visuale (grep = 0)."""
    import paperhunter

    root = Path(paperhunter.__file__).resolve().parent
    pattern = re.compile(
        r"figure_agent|FigureAgent|FIGURE_|figure_extractor|image_relevance_filter|"
        r"multimodal_embedder|visual_features_enabled|search_figure_descriptions|"
        r"get_figure_for_section|image_embeddings|figure_descriptions|google\.genai\.types.*Image",
    )
    offenders = []
    for base in (root, root.parent / "prompts"):
        for path in base.rglob("*"):
            if not path.is_file() or path.suffix not in {".py", ".md", ".yaml"}:
                continue
            if "graphify-out" in path.parts or "__pycache__" in path.parts:
                continue
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if pattern.search(line):
                    offenders.append(f"{path.relative_to(root.parent)}:{number}")
    assert offenders == []
