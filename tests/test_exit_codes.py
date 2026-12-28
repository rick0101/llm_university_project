"""Codici d'uscita della CLI per gli errori tipizzati (``paperhunter.errors``).

Cosa prova (la CLI vera con ``main.run()``; LLM, embedding e servizi esterni finti; Qdrant
locale, indice, registro e output sotto ``tmp_path``):

(a) **matrice nel handler**: per ognuno degli 11 sottocomandi e per ogni classe della tabella
    (le foglie della gerarchia, ``ConfigError`` e la base ``PaperHunterError``) il processo esce
    con il codice della tabella; se il comando ha un run (automatico, o con ``--run-id`` per
    stats, cleanup, checkpoint e reset) ``starts[-1]`` registra quel codice con ``ended_at``.
    La tabella del test coincide con ``exit_code`` delle classi e con le classi tipizzate
    definite nel package; quelle rimaste fuori (rifiuti del run, contratti) non lo sono.
    Prima del dispatch: ``--config`` inesistente, YAML illeggibile, YAML che non è una mappa o
    ha chiavi non stringa, config che non passa la validazione, variabile d'ambiente che non si
    decodifica → 2, nessun run creato e handler mai chiamato; il ``config.yaml`` di default si
    legge come prima (assente → ``{}``).
(b) **iniezioni profonde** con i fake, attraverso gli ``except`` veri (nessun ``cmd_*``
    sostituito):
    - write: l'LLM va giù (``LLMUnavailable``) alla prima stesura, oppure in revisione dopo che
      il Critic finto ha mandato una sezione in NEEDS_REVISION → 3, nessun retry, chiamate LLM
      contate, checkpoint già salvati (piano, sezioni, write, verify) intatti, manifest 3; lo
      stesso per l'abstract dell'Assembler in ``--resume``; ``CitationIntegrityError``
      nell'export automatico → 4 (prima 1); la ricerca per la sezione o la rilettura del Critic
      vero che sollevano ``RetrievalUnavailable`` → 3 al primo tentativo;
    - ingest: ``GrobidUnavailable`` a metà → 3 (stati e copertura in ``tests/test_ingest.py``);
    - query: l'embedding della domanda è giù → 3, non «Nessun risultato» con 0 (gli altri guasti in
      ``test_retrieval_service.py``);
    - stats: un componente guasto si mostra con tipo e messaggio (testo semplice e tabella di
      rich), gli altri si mostrano lo stesso, exit = codice del primo guasto (1 se non
      tipizzato); indice mai costruito → 0; la riga Catalogo conta i documenti;
    - export: ``CitationIntegrityError`` dall'export LaTeX vero → 4 (report d'integrità scritto,
      niente .tex); versioni illeggibili → 1 senza ripiego su ``output/survey.md`` (un tipizzato
      passa col suo codice); BibTeX fallito → LaTeX non generato, 1;
    - search: una sorgente (Semantic Scholar, sotto-query di una OR) solleva un tipizzato che
      attraversa retry, ciclo delle sotto-query e ``asyncio.gather`` → codice della tabella.
    reset e ``checkpoint clear|delete`` sono in ``tests/test_run_checkpoints.py``; cleanup ha
    solo la matrice.

Ermetico: nessuna rete (le sorgenti e GROBID sono finti, nessun tentativo bloccato), nessuna
scrittura nella repo (la ricerca gira con la cartella corrente in ``tmp_path``).
"""

from __future__ import annotations

import ast
import json
import logging
import sys
import types
from pathlib import Path

import httpx
import pytest
import yaml

import paperhunter.config as cfg
from paperhunter import errors
from paperhunter.agents import critic_agent, pipeline
from paperhunter.agents.state import SectionOutline
from paperhunter.catalog.store import Catalog
from paperhunter.contracts import ContractVersionError
from paperhunter.errors import (
    BudgetExhausted,
    CatalogError,
    GrobidUnavailable,
    LLMUnavailable,
    PaperHunterError,
    RetrievalUnavailable,
)
from paperhunter.indexing import vector_index
from paperhunter.ingestion import grobid_client
from paperhunter.postprocessing import latex_exporter, survey_files
from paperhunter.postprocessing.latex_exporter import CitationIntegrityError
from paperhunter.runs.checkpoints import CheckpointDirError, ResumeRefused
from paperhunter.runs.context import RunNotResumable
from tests import index_fakes, price_fakes, search_fakes
from tests.test_run_checkpoints import WRITABLE, _interrupted_run, env  # noqa: F401  (fixture)
from tests.test_runs_manifest import (  # noqa: F401  (_isolated: fixture autouse)
    ALL_COMMANDS,
    ARGV,
    AUTO,
    _cli,
    _clear_settings_env,
    _config,
    _handler,
    _isolated,
    _only_run,
    _raise,
    _read,
    _runs_dir,
)
from tests.test_write_outline import FIXTURE, _approve_all
from tests.writing_fakes import FakeEvidence

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "paperhunter"

# Tabella: classe → codice d'uscita. Le foglie della gerarchia, più
# ``ConfigError`` e la base ``PaperHunterError``.
TABLE: dict[type[PaperHunterError], int] = {
    PaperHunterError: 1,
    errors.ConfigError: 2,
    errors.LLMUnavailable: 3,
    errors.EmbeddingError: 3,
    errors.GrobidUnavailable: 3,
    errors.RetrievalUnavailable: 3,
    errors.IndexNotReady: 3,
    errors.CatalogError: 4,
    errors.ContractViolation: 4,
    errors.Incomplete: 4,
    CitationIntegrityError: 4,
    errors.BudgetExhausted: 5,
}
# Basi intermedie: non entrano nella matrice, ma il loro codice è quello della famiglia.
BASES = {errors.InfraError: 3, errors.DataError: 4}
# Restano fuori dalla gerarchia, con il loro exit 1 (rifiuti del run, contratti).
OUTSIDE = (RunNotResumable, ResumeRefused, CheckpointDirError, ContractVersionError)


def _ids(cls) -> str:
    return cls.__name__


# ============================================================================
# (a) Tabella e matrice nel handler
# ============================================================================

def _typed_class_names_in_source() -> set[str]:
    """Nomi delle classi di ``paperhunter/`` che discendono (per nome) da ``PaperHunterError``."""
    bases: dict[str, set[str]] = {}
    for path in PKG.rglob("*.py"):
        if {"graphify-out", "__pycache__"} & set(path.parts):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ClassDef):
                names = {b.id if isinstance(b, ast.Name) else getattr(b, "attr", "")
                         for b in node.bases}
                bases.setdefault(node.name, set()).update(names)
    typed = {"PaperHunterError"}
    grown = True
    while grown:
        new = {name for name, parents in bases.items() if parents & typed} - typed
        typed |= new
        grown = bool(new)
    return typed


def test_table_matches_the_exit_code_of_every_typed_class():
    for cls, code in {**TABLE, **BASES}.items():
        assert cls.exit_code == code, cls
        assert errors.exit_code_for(cls("x")) == code, cls
    assert errors.exit_code_for(RuntimeError("x")) == 1
    assert errors.exit_code_for(KeyboardInterrupt()) == 130
    # tutte le classi tipizzate del package sono nella tabella o tra le basi, e viceversa
    assert _typed_class_names_in_source() == {c.__name__ for c in (*TABLE, *BASES)}
    # chi la intercettava come prima continua a farlo
    assert issubclass(errors.ConfigError, ValueError)
    assert issubclass(CitationIntegrityError, RuntimeError)
    for cls in OUTSIDE:
        assert not issubclass(cls, PaperHunterError), cls


@pytest.mark.parametrize("exc_type", list(TABLE), ids=_ids)
@pytest.mark.parametrize("command", ALL_COMMANDS)
def test_typed_error_in_the_handler_exits_with_the_table_code(monkeypatch, caplog, command,
                                                             exc_type):
    code = TABLE[exc_type]
    argv = ARGV.get(command, [command])
    _handler(monkeypatch, command, _raise(exc_type(f"guasto finto in {command}")))
    with caplog.at_level(logging.ERROR):
        assert _cli(monkeypatch, *argv) == code
    assert f"{exc_type.__name__}: guasto finto in {command} (exit {code})" in caplog.text
    if command not in AUTO:  # senza --run-id nessun run; con --run-id il codice va nel manifest
        assert not _runs_dir().exists()
        assert _cli(monkeypatch, "--run-id", f"{command}-x", *argv) == code
    start = _only_run().starts[-1]
    assert start.exit_code == code and start.ended_at is not None


# ----------------------------------------------------------------------------
# Prima del dispatch: config
# ----------------------------------------------------------------------------

def _bad_config(tmp_path: Path, kind: str) -> Path:
    path = tmp_path / "bad.yaml"
    if kind == "missing":
        return tmp_path / "non_esiste.yaml"
    if kind == "directory":
        path.mkdir()
    elif kind == "not_utf8":
        path.write_bytes(b"llm_provider: openrouter\nnote: \xff\xfe\n")
    elif kind == "bad_yaml":
        path.write_text("output:\n  base_dir: [non chiusa\n", encoding="utf-8")
    elif kind == "list":
        path.write_text("- llm_provider\n- deepseek\n", encoding="utf-8")
    elif kind == "scalar":
        path.write_text("42\n", encoding="utf-8")
    elif kind == "invalid_value":
        path = _config(tmp_path)  # valida, salvo un numero che non lo è
        path.write_text(path.read_text().replace("grobid_concurrent: 4",
                                                 "grobid_concurrent: forse"), encoding="utf-8")
    elif kind == "unknown_provider":
        path.write_text("llm_provider: nessuno\n", encoding="utf-8")
    elif kind == "non_string_key":
        path.write_text("llm_provider: openrouter\n1: uno\n", encoding="utf-8")
    elif kind == "legacy_provider":  # provider tolto
        path.write_text("llm_provider: deepseek\n", encoding="utf-8")
    elif kind == "legacy_embedding_provider":
        path.write_text("embedding:\n  provider: huggingface\n", encoding="utf-8")
    elif kind == "empty_model":
        path.write_text("openrouter:\n  chat_model: '  '\n", encoding="utf-8")
    elif kind == "zero_dimension":
        path.write_text("qdrant:\n  embedding_dimension: 0\n", encoding="utf-8")
    elif kind == "negative_retries":
        path.write_text("openrouter:\n  max_retries: -1\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("kind", ["missing", "directory", "not_utf8", "bad_yaml", "list",
                                  "scalar", "invalid_value", "unknown_provider",
                                  "non_string_key", "legacy_provider",
                                  "legacy_embedding_provider", "empty_model", "zero_dimension",
                                  "negative_retries"])
@pytest.mark.parametrize("argv", [("query", "domanda"), ("--run-id", "r", "stats")],
                         ids=["auto-run", "run-id"])
def test_invalid_config_exits_2_before_any_run(monkeypatch, tmp_path, capsys, kind, argv):
    monkeypatch.chdir(tmp_path)  # nessun .env
    _clear_settings_env(monkeypatch)
    called = []
    _handler(monkeypatch, "query" if "query" in argv else "stats",
             lambda args: called.append(args) or 0)
    before = cfg.settings
    config = _bad_config(tmp_path, kind)
    assert _cli(monkeypatch, "--config", str(config), *argv) == 2
    assert called == []
    assert not _runs_dir().exists() and not (tmp_path / "output").exists()
    assert cfg.settings is before  # la config precedente resta quella attiva
    assert "ConfigError: " in capsys.readouterr().err


@pytest.mark.parametrize(("kind", "message"), [
    ("legacy_provider", "llm_provider 'deepseek' non è più supportato"),
    ("legacy_embedding_provider", "embedding.provider 'huggingface' non è più supportato"),
    ("empty_model", "openrouter.chat_model: modello vuoto"),
    ("zero_dimension", "qdrant.embedding_dimension"),
    ("negative_retries", "openrouter.max_retries"),
])
def test_config_error_names_the_bad_field(monkeypatch, tmp_path, capsys, kind, message):
    monkeypatch.chdir(tmp_path)  # nessun .env
    _clear_settings_env(monkeypatch)
    _handler(monkeypatch, "stats", lambda args: 0)
    config = _bad_config(tmp_path, kind)
    assert _cli(monkeypatch, "--config", str(config), "--run-id", "r", "stats") == 2
    err = " ".join(capsys.readouterr().err.split())
    assert message in err
    if kind == "legacy_embedding_provider":  # il suggerimento parla della sua chiave
        assert "imposta embedding.provider" in err and "LLM_PROVIDER" not in err


def test_undecodable_environment_variable_exits_2(monkeypatch, tmp_path, capsys):
    """Una variabile d'ambiente di un campo composto che non è JSON (``SettingsError`` di
    pydantic-settings) è config non valida come il file: 2, non un traceback con 1."""
    monkeypatch.chdir(tmp_path)  # nessun .env
    _clear_settings_env(monkeypatch)
    monkeypatch.setenv("LOGGING", "non json")
    called = []
    _handler(monkeypatch, "stats", lambda args: called.append(args) or 0)
    before = cfg.settings
    assert _cli(monkeypatch, "--config", str(_config(tmp_path)), "--run-id", "r", "stats") == 2
    assert called == [] and not _runs_dir().exists()
    assert cfg.settings is before
    assert "ConfigError: " in capsys.readouterr().err


def test_config_error_at_config_import_exits_2(monkeypatch, capsys):
    """Senza ``--config`` la config si importa (e si valida) all'avvio del logging, dentro la
    tabella: il modulo finto solleva come l'import con un ``config.yaml`` di default non valido."""

    class BrokenConfig(types.ModuleType):
        def __getattr__(self, name):
            raise errors.ConfigError("config.yaml di default non valida (finta)")

    called = []
    _handler(monkeypatch, "query", lambda args: called.append(args) or 0)
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "paperhunter.config", BrokenConfig("paperhunter.config"))
        assert _cli(m, "query", "domanda") == 2
    assert called == [] and not _runs_dir().exists()
    assert "ConfigError: config.yaml di default non valida (finta)" in capsys.readouterr().err


def test_default_config_is_still_read_as_before(monkeypatch, tmp_path):
    default = cfg.default_config_path()
    data = cfg._load_yaml_config()
    assert isinstance(data, dict) and data
    assert data == yaml.safe_load(default.read_text(encoding="utf-8"))
    monkeypatch.setattr(cfg, "_find_project_root", lambda: tmp_path)
    assert cfg._load_yaml_config() == {}  # assente: valgono i default del codice
    (tmp_path / "config.yaml").write_text("", encoding="utf-8")
    assert cfg._load_yaml_config() == {}  # vuoto: idem
    (tmp_path / "config.yaml").write_text("llm_provider: openrouter\n", encoding="utf-8")
    assert cfg._load_yaml_config() == {"llm_provider": "openrouter"}


# ============================================================================
# (b) Iniezioni profonde: aiuti
# ============================================================================

class _RunawayError(BaseException):
    """Troppe chiamate LLM: un ciclo che non si ferma. Attraversa ogni ``except Exception`` e
    anche ``run()``, così il test fallisce subito invece di girare a vuoto."""


class _LLMDown:
    """L'LLM finto del conftest che va giù e resta giù: dalla prima chiamata armata per cui
    ``when(prompt)`` è vero, ogni chiamata solleva ``LLMUnavailable``.

    Il messaggio contiene «503», che un ``except`` largo tratterebbe da errore transitorio e
    ritenterebbe: un nuovo tentativo si vede nel numero di chiamate (``llm.calls``, ``failed``).
    Oltre ``limit`` chiamate solleva ``_RunawayError``.
    """

    def __init__(self, monkeypatch, llm, when=lambda prompt: True, armed: bool = True,
                 limit: int = 40) -> None:
        self.llm = llm
        self.when = when
        self.armed = armed
        self.down = False
        self.failed: list[str] = []
        real = llm.complete

        def complete(prompt, *args, **kwargs):
            text = str(prompt)
            if len(llm.calls) >= limit:
                raise _RunawayError(f"più di {limit} chiamate LLM: il guasto non ferma il comando")
            if self.down or (self.armed and self.when(text)):
                self.down = True
                llm.calls.append(text)
                self.failed.append(text)
                raise LLMUnavailable("503 Service Unavailable (LLM finto)")
            return real(prompt, *args, **kwargs)

        monkeypatch.setattr(llm, "complete", complete)


def _writer_prompt(prompt: str) -> bool:
    """Vero per i prompt del Writer: piano, stesura e correzione."""
    return prompt.startswith(("You plan ", "You are writing one section"))


def _setting(monkeypatch, section: str, name: str, value, *modules) -> None:
    """``settings.<section>.<name> = value`` sulla config attiva e su quella importata dai
    ``modules`` (di norma lo stesso oggetto)."""
    for s in {id(s): s for s in (cfg.settings, *(m.settings for m in modules))}.values():
        monkeypatch.setattr(getattr(s, section), name, value)


# ============================================================================
# (b) write
# ============================================================================

def test_write_llm_down_at_first_draft_exits_3(env, monkeypatch):
    down = _LLMDown(monkeypatch, env.llm, when=_writer_prompt)
    assert env.cli(monkeypatch, "--run-id", "w", "write", "--outline", str(FIXTURE),
                   "--no-export") == 3
    assert len(env.llm.calls) == len(down.failed) == 1  # la prima stesura, nessun retry
    assert env.nodes == ["write"]
    assert env.checkpoint_names("w") == ["000001-pipeline-plan.json"]
    start = env.manifest("w").starts[-1]
    assert start.exit_code == 3 and start.ended_at is not None


REVISED = "s1_1"
FEEDBACK = "Manca il confronto tra le difese: aggiungilo con le fonti date."


def test_write_llm_down_in_revision_exits_3_and_keeps_the_checkpoints(env, monkeypatch):
    monkeypatch.setattr(SectionOutline, "min_words", 0)  # le bozze finte sono corte: vanno bene
    monkeypatch.setattr(cfg.settings.openrouter, "role_models", {})  # nessun altro a cui chiedere
    down = _LLMDown(monkeypatch, env.llm, when=_writer_prompt, armed=False)
    verified: list[int] = []

    def critic(state, *, evidence):
        """Critic finto: tutte verificate salvo una, rimandata al Writer con un difetto."""
        result = _approve_all(state)
        result["sections"][REVISED].update(status="needs_revision", defects=[{"said": FEEDBACK}])
        result["verification_results"][REVISED].update(
            passed=False, supported=5, not_supported=1, pass_rate=5 / 6)
        verified.append(len(env.llm.calls))
        down.armed = True  # da qui la prossima stesura trova l'LLM giù
        return result

    monkeypatch.setattr(pipeline, "verify", critic)
    assert env.cli(monkeypatch, "--run-id", "r", "write", "--outline", str(FIXTURE),
                   "--no-export") == 3

    # Un piano o una stesura per sezione, poi le correzioni di chi rilegge; il Critic una volta.
    first = [one for one in env.llm.calls[:verified[0]]
             if _writer_prompt(one) and "The section is written." not in one]
    assert len(verified) == 1 and len(first) == len(WRITABLE)
    revision = env.llm.calls[verified[0]:]
    assert len(revision) == 1 and down.failed == revision and FEEDBACK in revision[0]
    assert env.nodes == ["write", "write"]
    names = env.checkpoint_names("r")
    assert names == ["000001-pipeline-plan.json", "000002-section.json", "000003-section.json",
                     "000004-section.json", "000005-section.json",
                     "000006-pipeline-write.json", "000007-pipeline-verify.json"]
    entries = env.entries("r")
    assert all(e.problem is None for e in entries)  # leggibili, non toccati dal guasto
    assert {e.checkpoint.unit for e in entries if e.checkpoint.kind == "section"} == set(WRITABLE)
    start = env.manifest("r").starts[-1]
    assert start.exit_code == 3 and start.ended_at is not None


def test_write_resume_llm_down_in_assemble_exits_3(env, monkeypatch):
    """Ripresa dopo verify: l'abstract dell'Assembler trova l'LLM giù → 3, checkpoint intatti."""
    _interrupted_run(env, monkeypatch, "a", at="assemble")
    folder = env.runs / "a" / "checkpoints"
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    env.llm.calls.clear()
    env.nodes.clear()
    down = _LLMDown(monkeypatch, env.llm)
    assert env.cli(monkeypatch, "write", "--resume", "a", "--no-export") == 3
    assert down.failed == env.llm.calls and len(env.llm.calls) == 1  # l'abstract, una volta
    assert env.nodes == ["assemble"]
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before
    start = env.manifest("a").starts[-1]
    assert start.exit_code == 3 and start.ended_at is not None


def test_write_citation_integrity_error_in_the_auto_export_exits_4(env, monkeypatch):
    """Export automatico dopo il write: citazioni senza un manifest che le verifichi → 4."""
    _strict(monkeypatch, strict=True, dblp=True)
    assert env.cli(monkeypatch, "--run-id", "e", "write", "--outline", str(FIXTURE)) == 4
    (report_path,) = env.out.rglob("citation_integrity_report.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["passed"] is False
    assert any(error.startswith("manifest assente") for error in report["errors"])
    assert not list(env.out.rglob("*.tex"))
    start = env.manifest("e").starts[-1]
    assert start.exit_code == 4 and start.ended_at is not None


def test_write_search_down_exits_3_at_the_first_section(env, monkeypatch):
    """La ricerca della sezione solleva ``RetrievalUnavailable``: niente altre sezioni, niente
    verify, 3."""
    calls = []

    def down(self, *args, **kwargs):
        calls.append(1)
        if len(calls) > 5:
            raise _RunawayError("il guasto della ricerca non ferma il write")
        raise RetrievalUnavailable("Qdrant giù (finto)")

    monkeypatch.setattr(FakeEvidence, "for_unit", down)
    assert env.cli(monkeypatch, "--run-id", "w", "write", "--outline", str(FIXTURE),
                   "--no-export") == 3
    assert calls == [1]
    assert env.nodes == ["write"]
    assert env.manifest("w").starts[-1].exit_code == 3


def test_write_real_critic_with_the_index_down_exits_3(env, monkeypatch):
    """Il Critic vero (non quello finto che approva) non legge i passaggi: 3, nessuna revisione."""
    def verify(state, *, evidence):
        env.nodes.append("verify")
        return critic_agent.verify(state, evidence=evidence)

    monkeypatch.setattr(pipeline, "verify", verify)
    calls = []

    def down(self, *args, **kwargs):
        calls.append(1)
        if len(calls) > 5:
            raise _RunawayError("il guasto dell'indice non ferma il Critic")
        raise RetrievalUnavailable("Qdrant giù nel Critic (finto)")

    monkeypatch.setattr(FakeEvidence, "passages", down)
    assert env.cli(monkeypatch, "--run-id", "w", "write", "--outline", str(FIXTURE),
                   "--no-export") == 3
    assert 1 <= len(calls) <= critic_agent._SECTIONS  # quelle in corso, una volta ognuna
    assert env.nodes == ["write", "verify"]
    assert env.manifest("w").starts[-1].exit_code == 3


# ============================================================================
# (b) ingest
# ============================================================================

def test_ingest_grobid_down_mid_run_exits_3(monkeypatch, tmp_path, caplog):
    """GROBID risponde all'inizio e poi sparisce (il resto è in tests/test_ingest.py)."""
    pdf_dir = tmp_path / "pdf"
    pdf_dir.mkdir()
    for name in "abc":
        (pdf_dir / f"{name}.pdf").write_text(name)
    monkeypatch.setattr(cfg.settings.ingestion, "pdf_base_dir", str(pdf_dir))
    monkeypatch.setattr(cfg.settings.ingestion, "hash_registry_path", str(tmp_path / "r.json"))
    monkeypatch.setattr(cfg.settings.catalog, "path", str(tmp_path / "data" / "c.sqlite"))
    client = grobid_client.GrobidClient
    monkeypatch.setattr(client, "preflight", lambda self: "0.8.2")

    def down(self, pdf_path):
        raise GrobidUnavailable("GROBID non risponde (finto)")

    monkeypatch.setattr(client, "fetch_tei", down)
    with caplog.at_level(logging.ERROR):
        assert _cli(monkeypatch, "ingest") == 3
    assert "GrobidUnavailable: GROBID non risponde (finto) (exit 3)" in caplog.text
    start = _only_run().starts[-1]
    assert start.exit_code == 3 and start.ended_at is not None


# ============================================================================
# (b) query
# ============================================================================

@pytest.mark.real_factory
def test_query_with_the_embedding_down_exits_3(monkeypatch, tmp_path, capsys):
    """L'embedding della query è giù (client OpenRouter vero, SDK finto): 3 dopo i tentativi
    della config, mai un vettore zero né «Nessun risultato»."""
    import openai

    from paperhunter.llm import client as llm_client

    index_fakes.build(monkeypatch, tmp_path / "data", index_fakes.two_papers())
    monkeypatch.setattr(cfg.settings, "openrouter_api_key", "sk-or-test-key")
    monkeypatch.setattr(cfg.settings.openrouter, "max_retries", 2)
    requests: list[dict] = []

    def create(**request):
        requests.append(request)
        if len(requests) > 10:
            raise _RunawayError("l'embedding giù non ferma la query")
        raise openai.APIConnectionError(
            request=httpx.Request("POST", "https://openrouter.ai/api/v1/embeddings"))

    sdk = types.SimpleNamespace(embeddings=types.SimpleNamespace(create=create))
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: sdk)
    monkeypatch.setattr(llm_client, "_sleep", lambda seconds: None)
    # La CLI prenota la spesa prima di ogni richiesta (listino dei prezzi finto)
    price_fakes.install(monkeypatch, *price_fakes.configured(cfg.settings))
    assert _cli(monkeypatch, "--run-id", "e", "query", "prompt injection") == 3
    assert len(requests) == 3
    assert "Nessun risultato" not in capsys.readouterr().out
    assert _read(_runs_dir() / "e").starts[-1].exit_code == 3
    rows = [json.loads(line) for line in
            (_runs_dir() / "e" / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(r["role"], r["model_requested"], r["error"]) for r in rows] == [
        ("embedding", cfg.settings.embedding.model, "APIConnectionError")] * 3


# ============================================================================
# (b) stats
# ============================================================================

@pytest.fixture
def stats_env(monkeypatch, tmp_path):
    """Componenti di stats tutti in tmp e sani."""
    monkeypatch.setattr(cfg.settings.cards, "dir", str(tmp_path / "data" / "cards"))
    monkeypatch.setattr(cfg.settings.index, "dir", str(tmp_path / "data" / "index"))
    monkeypatch.setattr(cfg.settings.catalog, "path", str(tmp_path / "data" / "catalog.sqlite"))
    return tmp_path


def _break(monkeypatch, tmp_path: Path, component: str) -> str:
    """Rompe un componente di stats; restituisce la riga d'errore attesa (prefisso)."""
    if component == "catalog":
        catalog = Path(cfg.settings.catalog.path)
        catalog.parent.mkdir(parents=True, exist_ok=True)
        catalog.write_bytes(b"non un database")
        return "Catalogo: errore (CatalogError: "
    if component == "index":
        manifest = vector_index.manifest_path(vector_index.collection_name())
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_bytes(b"non un manifest")
        return "Indice: errore (IndexNotReady: "
    if component == "cards":
        cards = Path(cfg.settings.cards.dir)
        cards.parent.mkdir(parents=True, exist_ok=True)
        cards.write_bytes(b"un file, non una cartella")
        return "Schede: errore (NotADirectoryError: "
    if component == "survey":
        def broken():
            raise PermissionError("cartella non leggibile (finto)")
        monkeypatch.setattr(survey_files, "latest", broken)
        return "Survey: errore (PermissionError: "
    raise AssertionError(component)


HEALTHY = {"catalog": "Catalogo: non creato", "index": "Indice: non costruito",
           "cards": "Schede: 0", "survey": "Survey: nessuno", "runs": "Run: 1 "}


def test_stats_counts_the_documents_of_the_catalog(stats_env, monkeypatch, capsys):
    with Catalog(cfg.settings.catalog.path, create=True) as catalog:
        for i, category in enumerate("AABC"):
            catalog.add_document(str(i) * 64, files=[f"{i}.pdf"], title="T", source="ingest",
                                 category=category)
        catalog._execute("UPDATE documents SET status = 'excluded' WHERE doc_id = ?", ("3" * 64,))
    assert _cli(monkeypatch, "--run-id", "s", "stats") == 0
    out = capsys.readouterr().out
    assert "Catalogo: 3 documenti" in out and "pending: 3" in out
    assert "A: 2" in out and "B: 1" in out and "C: 1" not in out


def test_stats_counts_the_index_and_the_cards(stats_env, monkeypatch, capsys):
    index_fakes.build(monkeypatch, stats_env / "data", index_fakes.two_papers())
    cards = Path(cfg.settings.cards.dir)
    cards.mkdir()
    for name in ("a.json", "b.json", "appunti.txt"):
        (cards / name).write_text("{}", encoding="utf-8")
    assert _cli(monkeypatch, "--run-id", "s", "stats") == 0
    out = capsys.readouterr().out
    assert "Indice: 4 passaggi di 2 documenti" in out and "Schede: 2\n" in out


def test_stats_with_nothing_built_exits_0(stats_env, monkeypatch, capsys):
    assert _cli(monkeypatch, "--run-id", "s", "stats") == 0
    out = capsys.readouterr().out
    for line in HEALTHY.values():
        assert line in out
    assert "errore" not in out
    assert _read(_runs_dir() / "s").starts[-1].exit_code == 0


@pytest.mark.parametrize("broken,code", [
    (("index",), 3),
    (("survey",), 1),
    (("cards",), 1),
    (("catalog", "index"), 4),  # il primo guasto (in ordine di lettura) decide
    (("index", "survey"), 3),
])
def test_stats_shows_every_component_and_exits_with_the_first_failure(
        stats_env, monkeypatch, capsys, caplog, broken, code):
    expected = {c: _break(monkeypatch, stats_env, c) for c in broken}
    with caplog.at_level(logging.ERROR):
        assert _cli(monkeypatch, "--run-id", "s", "stats") == code
    out = capsys.readouterr().out
    for component, healthy in HEALTHY.items():
        assert (expected.get(component) or healthy) in out, component
    for component in broken:
        assert expected[component].replace("errore", "non si legge") in caplog.text
    assert _read(_runs_dir() / "s").starts[-1].exit_code == code


# ============================================================================
# (b) export
# ============================================================================

def _survey(path: Path, keys: tuple[str, ...]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cites = " ".join(f"Finding {i} [{key}]." for i, key in enumerate(keys, start=1))
    path.write_text(f"# Survey\n\n## Prompt Injection\n\n{cites}\n", encoding="utf-8")
    return path


def _bib(keys: tuple[str, ...]) -> str:
    return "\n\n".join(
        f"@article{{{key},\n  title = {{Paper {i}}},\n  author = {{Author{i}, A.}},\n"
        f"  journal = {{Journal}},\n  year = {{202{i}}}\n}}"
        for i, key in enumerate(keys, start=1)
    ) + "\n"


def _strict(monkeypatch, *, strict: bool, dblp: bool) -> None:
    _setting(monkeypatch, "citability", "final_latex_fail_on_error", strict, latex_exporter)
    _setting(monkeypatch, "citability", "require_dblp", dblp, latex_exporter)


def test_export_citation_integrity_error_exits_4(monkeypatch, tmp_path):
    _strict(monkeypatch, strict=True, dblp=True)
    survey = _survey(tmp_path / "in" / "survey.md", ("Alpha_2024_Attack",))
    out = tmp_path / "tex"
    assert _cli(monkeypatch, "export", "--input", str(survey), "--latex", "-o", str(out)) == 4
    report = json.loads((out / "citation_integrity_report.json").read_text(encoding="utf-8"))
    assert report["passed"] is False and "file BibTeX finale assente" in report["errors"]
    assert not (out / "survey.tex").exists()
    assert _only_run().starts[-1].exit_code == 4


@pytest.mark.parametrize("strict", [True, False])
def test_export_of_a_bibliography_with_nothing_in_it_exits_4(monkeypatch, tmp_path, strict):
    _strict(monkeypatch, strict=strict, dblp=False)
    survey, into = _survey(tmp_path / "survey.md", ("Alpha_2024_Attack",)), tmp_path / "bib"
    assert _cli(monkeypatch, "export", "--input", str(survey), "--bib-only", "-o", str(into)) == 4
    assert not list(tmp_path.rglob("*.bib")) and _only_run().starts[-1].exit_code == 4


def test_export_without_a_finished_survey_exits_1(monkeypatch, caplog):
    """Un file che non viene da un ``write`` finito non si esporta da solo: si indica."""
    _strict(monkeypatch, strict=False, dblp=False)
    base = Path(cfg.settings.output.base_dir)
    _survey(base / "survey.md", ())
    _survey(base / "runs" / "w" / "survey" / survey_files.DRAFT, ())
    with caplog.at_level(logging.ERROR):
        assert _cli(monkeypatch, "export") == 1
    assert "Nessun survey finito" in caplog.text and "--input" in caplog.text
    assert not list(base.rglob("survey.tex")) and not list(base.rglob("*.bib"))


def test_export_with_failed_bibtex_does_not_generate_latex(monkeypatch, tmp_path, caplog):
    _strict(monkeypatch, strict=True, dblp=False)
    base = Path(cfg.settings.output.base_dir)
    _setting(monkeypatch, "output", "base_dir", str(base), survey_files)
    keys = ("Alpha_2024_Attack", "Beta_2023_Defense")
    (base / "references.bib").parent.mkdir(parents=True, exist_ok=True)
    (base / "references.bib").write_text(_bib(keys[:1]), encoding="utf-8")  # manca Beta
    survey = _survey(tmp_path / "in" / "survey.md", keys)
    out = tmp_path / "tex"
    out.mkdir()
    stale = out / "references_final.bib"  # di un export precedente, con tutte le chiavi
    stale.write_text(_bib(keys), encoding="utf-8")
    with caplog.at_level(logging.ERROR):
        assert _cli(monkeypatch, "export", "--input", str(survey), "-o", str(out)) == 4
    assert "Bibliografia finale bloccata: chiavi mancanti: Beta_2023_Defense" in caplog.text
    assert sorted(p.name for p in out.iterdir()) == ["references_final.bib"]
    assert stale.read_text(encoding="utf-8") == _bib(keys)
    assert _only_run().starts[-1].exit_code == 4 and "Traceback" not in caplog.text


def test_export_makes_the_pdf_or_says_why_not(monkeypatch, tmp_path, caplog):
    _strict(monkeypatch, strict=False, dblp=False)
    survey, bin_dir = _survey(tmp_path / "in" / "survey.md", ()), tmp_path / "bin"
    monkeypatch.setenv("PATH", str(bin_dir))
    assert _cli(monkeypatch, "export", "--input", str(survey), "--pdf") == 3
    assert "ci vuole un LaTeX" in caplog.text and "Traceback" not in caplog.text
    assert (survey.parent / "survey.tex").is_file()
    bin_dir.mkdir()
    (bin_dir / "tectonic").write_text("#!/bin/sh\necho PDF > ${1#*=}/survey.pdf\n")
    (bin_dir / "tectonic").chmod(0o755)
    assert _cli(monkeypatch, "export", "--input", str(survey), "--pdf") == 0
    assert (survey.parent / "survey.pdf").read_text() == "PDF\n" and "di prima" not in caplog.text
    assert _cli(monkeypatch, "export", "--input", str(survey)) == 0
    assert "survey.pdf è di prima: lo rifà export, con le stesse opzioni e --pdf" in caplog.text
    # Un .tex corretto a mano si mette da parte; uno rifatto da un testo cambiato no.
    tex = survey.with_name("survey.tex")
    survey.write_text(survey.read_text().replace("# ", "# New ", 1))
    assert _cli(monkeypatch, "export", "--input", str(survey)) == 0
    assert not survey.with_name("survey.1.tex").exists() and "a mano" not in caplog.text
    tex.write_text(mine := tex.read_text().replace(r"\author{}", r"\author{A. Rossi}"))
    (bin_dir / "tectonic").write_text("#!/bin/sh\necho 'too many braces'; exit 1\n")
    assert _cli(monkeypatch, "export", "--input", str(survey), "--pdf") == 3
    assert survey.with_name("survey.1.tex").read_text() == mine != tex.read_text()
    assert "quello corretto a mano è in survey.1.tex" in caplog.text
    assert "survey.pdf è ancora quello di prima" in caplog.text


def test_export_of_a_file_that_is_not_text(monkeypatch, tmp_path, caplog):
    (tmp_path / "survey.md").write_bytes(b"# Caf\xe9")
    assert _cli(monkeypatch, "export", "--input", str(tmp_path / "survey.md")) == 4
    assert "non è un testo UTF-8" in caplog.text and "Traceback" not in caplog.text


# ============================================================================
# (b) search
# ============================================================================

@pytest.mark.parametrize("exc_type", [RetrievalUnavailable, CatalogError, BudgetExhausted],
                         ids=_ids)
def test_search_typed_error_is_not_a_source_that_does_not_answer(monkeypatch, tmp_path,
                                                                 exc_type):
    monkeypatch.chdir(tmp_path)
    broken = search_fakes.Source(exc_type("guasto del programma (finto)"))
    search_fakes.use(monkeypatch, search_fakes.Source([], "OpenAlex"), broken)
    code = _cli(monkeypatch, "search", "-k", "prompt injection OR jailbreak", "-y",
                "--no-download", "-o", str(tmp_path / "pdf"))
    assert code == exc_type.exit_code
    assert broken.asked == ["prompt injection"]  # la prima domanda, e una volta sola
    assert _only_run().starts[-1].exit_code == code


def test_the_latex_uses_the_final_bibliography_or_the_file_it_is_given(monkeypatch, tmp_path):
    """``--bib-file``: un ``.bib`` accanto al survey, se la bibliografia finale non c'è."""
    _strict(monkeypatch, strict=False, dblp=False)
    survey = _survey(tmp_path / "in" / "survey.md", ("Alpha_2024_Attack",))
    (survey.parent / "mine.bib").write_text(_bib(("Alpha_2024_Attack",)), encoding="utf-8")
    out = tmp_path / "tex"
    argv = ("export", "--input", str(survey), "--latex", "--bib-file", "mine.bib", "-o", str(out))
    assert _cli(monkeypatch, *argv) == 0
    assert r"\bibliography{mine}" in (out / "survey.tex").read_text()
    assert (out / "mine.bib").read_text() == (survey.parent / "mine.bib").read_text()
    (out / "references_final.bib").write_text(_bib(("Alpha_2024_Attack",)), encoding="utf-8")
    assert _cli(monkeypatch, *argv) == 0
    assert r"\bibliography{references_final}" in (out / "survey.tex").read_text()
    for template, name in (("plain", "article"), ("ieeetran", "IEEEtran")):
        assert _cli(monkeypatch, *argv, "--template", template) == 0
        assert f"{{{name}}}" in (out / "survey.tex").read_text()
