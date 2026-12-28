"""Un corpus per tema: cartelle sue, tema suo, e per il resto le impostazioni di tutti."""

import ast
import re
import sys
from pathlib import Path

import pytest
import yaml

import paperhunter.config as cfg
from paperhunter import corpora, main
from paperhunter.commands import CLI_COMMANDS
from paperhunter.errors import ConfigError
from paperhunter.utils import prompt_loader

TOPIC = "the degradation of perovskite solar cells"


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Un ``config.yaml`` con un corpus suo, e la cartella degli altri; nessuno ancora."""
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.delenv("PAPERHUNTER_CORPUS", raising=False)
    monkeypatch.setattr(cfg, "settings", cfg.settings)  # la CLI le ricarica: dopo, quelle di prima
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "corpora_dir": str(tmp_path / "corpora"),
        "survey": {"topic": "bread", "scope": "no cakes"},
        "ingestion": {"pdf_base_dir": str(tmp_path / "scaricati"),
                      "category_mapping": {"Lievito1": "Yeast"}},
        "output": {"base_dir": str(tmp_path / "output"), "title": "On Bread",
                   "latex_template": "plain"},
        "cards": {"workers": 7}, "logging": {"log_file": ""}}), encoding="utf-8")
    cfg.reload_settings(config)
    return tmp_path


def cli(monkeypatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["paperhunter", *argv])
    with pytest.raises(SystemExit) as stop:
        main.run()
    return stop.value.code


def pdf(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"%PDF")


def test_a_corpus_has_its_own_folders_topic_and_title(home):
    corpora.create("celle", TOPIC, scope="only  lead\nhalides")
    own = cfg._build_settings(home / "config.yaml", "celle")
    folder = home / "corpora" / "celle"
    assert (own.corpus, own.topic, own.survey.scope) == ("celle", TOPIC, "only lead halides")
    assert own.title == "A Survey on the Degradation of Perovskite Solar Cells"
    assert {own.ingestion.pdf_base_dir, own.download.download_dir} == {str(folder / "pdf")}
    paths = [own.ingestion.tei_dir, own.ingestion.hash_registry_path, own.passages.dir,
             own.index.dir, own.index.vectors_path, own.cards.dir, own.catalog.path,
             own.output.base_dir, own.search.checkpoint_dir]
    assert len(set(paths)) == len(paths) and all(path.startswith(str(folder)) for path in paths)
    # Ciò che non è di un tema solo resta quello di config.yaml.
    assert (own.cards.workers, own.output.latex_template) == (7, "plain")
    assert own.ingestion.category_mapping == {}
    assert own.resolve.cache_path == cfg.ResolveConfig().cache_path


@pytest.mark.parametrize("there", [True, False])
def test_without_the_index_of_dblp_a_new_corpus_does_without(home, monkeypatch, caplog, there):
    """È solo di informatica: un altro tema non deve fermarsi per lui, e chi lo vuole lo sa."""
    index = home / "dblp.sqlite"
    monkeypatch.setattr(cfg.settings.resolve, "dblp_index", str(index))
    if there:
        index.touch()
    folder = corpora.create("celle", TOPIC)
    own = cfg._build_settings(home / "config.yaml", "celle").resolve.dblp_index
    assert (own == "") is not there
    assert ("Manca l'indice di DBLP" in caplog.text) is not there
    assert ("dblp_index" in (folder / "corpus.yaml").read_text(encoding="utf-8")) is not there


def test_a_new_corpus_comes_from_the_config_not_from_the_one_in_use(home, monkeypatch):
    """Quello in uso fa già a meno di DBLP; il nuovo no, e senza l'indice si fermerebbe."""
    config = home / "config.yaml"
    config.write_text(config.read_text() + f"resolve: {{dblp_index: '{home / 'no.sqlite'}'}}\n")
    for used, name in ((), "uno"), (("--corpus", "uno"), "due"):
        assert cli(monkeypatch, "--config", str(config), *used, "corpus", "new", name,
                   "--topic", TOPIC) == 0
        assert cfg._build_settings(config, name).resolve.dblp_index == ""
    # Fatto l'indice si toglie quella voce, e la sua sezione resta vuota: vale config.yaml.
    path = home / "corpora" / "due" / "corpus.yaml"
    path.write_text(path.read_text().replace("  dblp_index: ''\n", ""))
    assert path.read_text().rstrip().endswith("resolve:")
    assert cfg._build_settings(config, "due").resolve.dblp_index == str(home / "no.sqlite")


def test_its_file_can_change_any_setting(home, monkeypatch):
    path = corpora.create("celle", TOPIC, title="Cells") / "corpus.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    path.write_text(yaml.safe_dump(data | {"cards": {"workers": 2}, "output": {
        "title": "Cells", "latex_template": "acl"}}), encoding="utf-8")
    monkeypatch.chdir(home)  # dove un .env, che lì vale di più, non c'è
    own = cfg._build_settings(home / "config.yaml", "celle")
    assert (own.title, own.cards.workers, own.output.latex_template) == ("Cells", 2, "acl")
    assert own.output.base_dir == str(home / "corpora" / "celle" / "output")
    assert cfg.load_file_settings(home / "config.yaml", "celle").model_dump() == own.model_dump()


def test_without_a_corpus_nothing_changes(home):
    corpora.create("celle", TOPIC)
    assert (cfg.settings.corpus, cfg.settings.topic, cfg.settings.title) == (
        "", "bread", "On Bread")


@pytest.mark.parametrize("name", ["", "Celle", "../fuori", "a/b", "-a", "a b", "a" * 65])
def test_a_name_that_is_not_a_folder(home, name):
    with pytest.raises(ConfigError, match="nome di un corpus"):
        corpora.create(name, TOPIC)


def test_what_cannot_be_created(home):
    with pytest.raises(ConfigError, match="tema"):
        corpora.create("celle", "  ")
    corpora.create("celle", TOPIC)
    with pytest.raises(ConfigError, match="c'è già"):
        corpora.create("celle", "another")


def test_a_folder_of_pdfs_becomes_a_corpus(home):
    """Chi ha fatto la cartella prima del corpus: gli si direbbe di usare un corpus che non c'è."""
    pdf = home / "corpora" / "miei" / "pdf" / "a.pdf"
    pdf.parent.mkdir(parents=True)
    pdf.write_text("x")
    assert corpora.create("miei", TOPIC) == home / "corpora" / "miei" and pdf.read_text() == "x"
    assert [(one.name, one.pdfs) for one in corpora.known()] == [("miei", 1)]


def test_an_unknown_corpus_names_those_there_are(home, monkeypatch, capsys):
    assert cli(monkeypatch, "--config", str(home / "config.yaml"), "--corpus", "x", "stats") == 2
    shown = capsys.readouterr().err
    assert "non ce ne sono" in shown
    assert "config.yaml search --corpus x --topic TESTO»" in shown
    corpora.create("celle", TOPIC)
    assert cli(monkeypatch, "--config", str(home / "config.yaml"), "--corpus", "x", "stats") == 2
    assert "ci sono celle" in capsys.readouterr().err


def test_the_corpora_and_their_pdfs(home, monkeypatch, capsys):
    corpora.create("celle", TOPIC)
    corpora.create("acqua", "water")
    pdf(home / "corpora" / "celle" / "pdf" / "luce" / "a.pdf")
    pdf(home / "corpora" / "celle" / "pdf" / "luce" / "in" / "b.PDF")
    pdf(home / "corpora" / "celle" / "pdf" / "c.pdf")
    (home / "corpora" / "celle" / "pdf" / "vuota").mkdir()
    pdf(home / "scaricati" / "Lievito1" / "d.pdf")
    assert [(one.name, one.pdfs) for one in corpora.known()] == [("acqua", 0), ("celle", 3)]
    assert corpora.known()[1].folders == {"": 1, "luce": 2, "vuota": 0}
    assert corpora.current() == ("", "bread", {"Lievito1": 1})
    config = str(home / "config.yaml")
    assert cli(monkeypatch, "--config", config, "corpus", "list") == 0
    assert capsys.readouterr().out.splitlines() == [
        "(config.yaml): 1 PDF, «bread»", "acqua: 0 PDF, «water»", f"celle: 3 PDF, «{TOPIC}»"]


def test_new_from_the_command_line_and_both_places_of_the_option(home, monkeypatch, capsys):
    config = str(home / "config.yaml")
    assert cli(monkeypatch, "--config", config, "corpus", "new", "celle", "--topic", TOPIC) == 0
    assert f"paperhunter --config {config} --corpus celle" in capsys.readouterr().out
    for argv in (("--corpus", "celle", "stats"), ("stats", "--corpus", "celle")):
        assert cli(monkeypatch, "--config", config, *argv) == 0
        shown = capsys.readouterr().out
        assert f"Corpus: celle, sul tema «{TOPIC}»: 0 PDF" in shown
        assert f"non creato (paperhunter --config {config} --corpus celle ingest)" in shown
    for argv in (("corpus", "list"), ("checkpoint", "list")):  # i comandi con un'azione
        assert cli(monkeypatch, "--config", config, *argv, "--corpus", "celle") == 0
        assert cfg.settings.corpus == "celle"
    monkeypatch.setenv("PAPERHUNTER_CORPUS", "celle")
    assert cli(monkeypatch, "--config", config, "stats") == 0
    assert "Corpus: celle" in capsys.readouterr().out


def test_an_advised_command_works_like_this_one(home, monkeypatch):
    """Con la stessa config e sullo stesso corpus: se no farebbe, e pagherebbe, altro."""
    config = home / "config.yaml"
    assert corpora.command("write") == f"paperhunter --config {config} write"
    corpora.create("celle", TOPIC)
    cfg.reload_settings(config, "celle")
    assert corpora.command("write") == f"paperhunter --config {config} --corpus celle write"
    monkeypatch.setattr(cfg.settings, "_config", "mia config.yaml")
    assert corpora.command("map") == "paperhunter --config 'mia config.yaml' --corpus celle map"
    monkeypatch.setattr(cfg.settings, "_config", "")
    assert corpora.command("map") == "paperhunter --corpus celle map"
    assert corpora.command("map", "acqua") == "paperhunter --corpus acqua map"
    monkeypatch.setattr(cfg.settings, "_corpus", "")
    assert corpora.command("map") == "paperhunter map"


def test_so_does_the_one_that_an_error_names(home, monkeypatch, caplog):
    config = str(home / "config.yaml")
    corpora.create("celle", TOPIC)
    assert cli(monkeypatch, "--config", config, "--corpus", "celle", "cards") == 4
    assert f"«paperhunter --config {config} --corpus celle ingest»" in caplog.text
    (home / "corpora" / "celle" / "pdf").rmdir()
    assert cli(monkeypatch, "--config", config, "--corpus", "celle", "ingest") == 2
    assert f"«paperhunter --config {config} --corpus celle search»" in caplog.text


HELP = {("main.py", "build_parser"), ("main.py", "cmd_checkpoint")}


def test_an_advised_command_is_never_written_out():
    """Lo scrive ``corpora.command``: scritto a mano lavorerebbe su un altro corpus."""
    written = re.compile(rf"paperhunter ({'|'.join(sorted(CLI_COMMANDS))})\b")
    found = set()
    for path in Path(main.__file__).parent.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        parent = {kid: node for node in ast.walk(tree) for kid in ast.iter_child_nodes(node)}
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Constant) and isinstance(node.value, str)
                    and written.search(node.value)):
                continue
            above = [node]
            while above[-1] in parent:
                above.append(parent[above[-1]])
            if not isinstance(above[1], ast.Expr):  # una docstring
                found.add((path.name, next((one.name for one in above if isinstance(
                    one, (ast.FunctionDef, ast.AsyncFunctionDef))), "")))
    assert found == HELP


def test_an_unreadable_file_is_said(home):
    path = corpora.create("celle", TOPIC) / "corpus.yaml"
    path.write_text("survey: [", encoding="utf-8")
    with pytest.raises(ConfigError, match="corpus.yaml"):
        corpora.known()
    with pytest.raises(ConfigError, match="corpus.yaml"):
        cfg._build_settings(home / "config.yaml", "celle")


@pytest.mark.parametrize("text, name", [
    ("The degradation of perovskite solar cells under light and heat",
     "degradation-perovskite-solar-cells-under"),
    ("Études sur l'eau", "etudes-sur-l-eau"), ("光", ""), ("prompt-injection!", "prompt-injection")])
def test_the_name_suggested_for_a_folder(text, name):
    assert corpora.slug(text) == name


# ============================================================================
# Il tema nei prompt
# ============================================================================

@pytest.fixture
def prompt(monkeypatch):
    monkeypatch.setattr(prompt_loader, "_load_prompts", lambda: {
        "P": "A survey on {topic}, for {reader}.{scope}", "Q": "Nothing of it, {reader}"})
    return lambda key="P": prompt_loader.get_prompt(key).format(reader="you")


def test_a_prompt_speaks_of_the_topic_of_the_survey(home, prompt):
    cfg.settings.survey = cfg.SurveyConfig(topic="sets such as {a}", scope="")
    assert prompt() == "A survey on sets such as {a}, for you."
    cfg.settings.survey = cfg.SurveyConfig(topic="bread", scope="no cakes")
    assert prompt() == ("A survey on bread, for you. What the survey covers, in the words of who "
                        "asked for it: no cakes")


def test_without_a_topic_it_says_where_to_write_it(home, prompt):
    cfg.settings.survey = cfg.SurveyConfig()
    assert prompt("Q") == "Nothing of it, you"
    with pytest.raises(ConfigError, match="survey.topic in config.yaml"):
        prompt()
    corpora.create("celle", TOPIC)
    (home / "corpora" / "celle" / "corpus.yaml").write_text("survey: {}\n", encoding="utf-8")
    cfg.reload_settings(home / "config.yaml", "celle")
    with pytest.raises(ConfigError, match=r"celle.corpus\.yaml"):
        prompt()
