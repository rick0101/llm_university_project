"""``paperhunter search`` da capo a fondo: dove salva, che cosa cerca e che cosa tiene, la ripresa.

Si lancia dalla CLI; finti sono le fonti, i modelli, i PDF e chi risponde alle domande.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote, unquote

import httpx
import pytest
import yaml

import paperhunter.config as cfg
from paperhunter import corpora, main
from paperhunter.catalog import Catalog
from paperhunter.catalog import acquisition as acq
from paperhunter.errors import BudgetExhausted, ConfigError, InfraError, LLMUnavailable
from paperhunter.llm.client import BadResponse, LLMRefusal
from paperhunter.models import Paper, ReasonCode
from paperhunter.resolve.records import SourceError
from paperhunter.search import (
    by_hand,
    checkpoint,
    command,
    dialog,
    download,
    queries,
    screening,
    where,
)
from paperhunter.search.answers import Unusable, listed
from paperhunter.search.checkpoint import Search
from tests import price_fakes, search_fakes
from tests.search_fakes import Source, judged, pdf

TOPIC = "the degradation of perovskite solar cells"
SLUG = "degradation-perovskite-solar-cells"
DOWN = SourceError(ReasonCode.ERROR_NET, "openalex: HTTP 503")


def paper(title: str, **fields) -> Paper:
    page = f"https://example.org/{quote(title.replace(' ', '-'), safe='!,')}"
    return Paper(**{"title": title, "url": page, "authors": ["Ada Rossi"],
                    "abstract": f"About {title}.", "pdf_urls": [f"{page}.pdf"], **fields})


class Site:
    """Il sito che ha tutti i PDF: ``answers``, per titolo, dice che cosa risponde invece (un
    codice, un errore da sollevare); ``asked`` sono i titoli dei PDF che gli si sono chiesti."""

    def __init__(self, monkeypatch) -> None:
        self.answers: dict[str, int | BaseException] = {}
        self.asked: list[str] = []
        # Il testo di un PDF finto è il suo titolo.
        monkeypatch.setattr(download, "first_pages", lambda content: content[4:].decode())
        monkeypatch.setattr(httpx.HTTPTransport, "handle_request", self._answer)
        monkeypatch.setattr(download, "_AGAIN_S", 0.0)

    def _answer(self, request: httpx.Request) -> httpx.Response:
        name = unquote(request.url.path[1:])
        title = name.removesuffix(".pdf").replace("-", " ")
        if name.isdecimal():  # quelli di ``search_fakes.papers``
            title = f"Prompt injection paper {name}"
        elif not name.endswith(".pdf"):
            return httpx.Response(404)
        self.asked.append(title)
        answer = self.answers.get(title, 200)
        if isinstance(answer, BaseException):
            raise answer
        return httpx.Response(answer, content=f"%PDF{title}".encode())


class Model:
    """Chi propone le domande e chi giudica: a ogni domanda la risposta del suo mestiere."""

    def __init__(self) -> None:
        self.first, self.second = ["moisture ingress", "ion migration"], ["lead leakage"]
        self.judge = judged
        self.planned: list[str] = []  # le richieste di domande
        self.judged: list[str] = []

    def __call__(self, prompt: str) -> str:
        if "choosing the queries" not in prompt:
            self.judged.append(prompt)
            return self.judge(prompt)
        self.planned.append(prompt)
        found = self.second if "The second round" in prompt else self.first
        return found if isinstance(found, str) else "Eccole:\n" + json.dumps(
            {"queries": [{"query": query, "aim": "perché"} for query in found]})


class Person:
    """Chi risponde al terminale: le risposte in fila, e le domande che ha visto."""

    def __init__(self, monkeypatch) -> None:
        self.answers: list[str | BaseException] = []
        self.asked: list[str] = []
        monkeypatch.setattr(dialog, "possible", lambda args: not args.yes)
        monkeypatch.setattr("builtins.input", self._input)

    def _input(self, question: str) -> str:
        self.asked.append(question)
        answer = self.answers.pop(0)  # IndexError: una domanda di troppo
        if isinstance(answer, BaseException):
            raise answer
        return answer


@pytest.fixture
def model(fake_llm) -> Model:
    fake_llm.response = Model()
    return fake_llm.response


@pytest.fixture
def person(monkeypatch) -> Person:
    return Person(monkeypatch)


@pytest.fixture
def source(monkeypatch) -> Source:
    """Una fonte che a ogni domanda dà due paper suoi, e uno che hanno tutte."""
    found = Source(lambda query: [paper(f"{query} one"), paper(f"{query} two"), paper("Common")])
    search_fakes.use(monkeypatch, found)
    return found


class Clock(datetime):
    """Ogni ricerca comincia un minuto dopo quella di prima."""

    minutes = 0

    @classmethod
    def now(cls, tz=None):
        cls.minutes += 1
        return datetime(2026, 12, 24, 10) + timedelta(minutes=cls.minutes)


@pytest.fixture
def site(monkeypatch) -> Site:
    return Site(monkeypatch)


@pytest.fixture
def home(tmp_path, monkeypatch, model, source, site):
    """Un ``config.yaml`` con un corpus suo sul pane, e nessun altro ancora."""
    monkeypatch.setattr(checkpoint, "datetime", Clock)
    monkeypatch.setattr(cfg, "settings", cfg.settings)  # la CLI le ricarica: dopo, quelle di prima
    for name in ("PAPERHUNTER_CORPUS", "SEMANTIC_SCHOLAR_API_KEY", "OPENALEX_API_KEY"):
        monkeypatch.setenv(name, "")
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({
        "corpora_dir": str(tmp_path / "corpora"),
        "survey": {"topic": "bread making", "scope": "no cakes"},
        "ingestion": {"pdf_base_dir": str(tmp_path / "scaricati"),
                      "hash_registry_path": str(tmp_path / "data" / "registry.json")},
        "download": {"download_dir": str(tmp_path / "scaricati"), "request_delay": 0,
                     "together": 1},
        "search": {"checkpoint_dir": str(tmp_path / "searches")},
        "catalog": {"path": str(tmp_path / "data" / "catalog.sqlite")},
        "resolve": {"cache_path": str(tmp_path / "cache.sqlite")},
        "output": {"base_dir": str(tmp_path / "output")},
        "logging": {"log_file": ""}}), encoding="utf-8")
    cfg.reload_settings(tmp_path / "config.yaml")
    price_fakes.install(monkeypatch, *price_fakes.configured(cfg.settings))
    return tmp_path


@pytest.fixture
def launch(home, monkeypatch):
    def run(*argv: str) -> int:
        monkeypatch.setattr(sys, "argv", [
            "paperhunter", "--config", str(home / "config.yaml"), "search", *argv])
        with pytest.raises(SystemExit) as stop:
            main.run()
        return stop.value.code
    return run


def saved(folder: Path) -> list[Search]:
    """Le ricerche di un corpus, dalla più vecchia."""
    found = [Search.model_validate_json(path.read_bytes())
             for path in (folder / "searches").glob("*.json")]
    return sorted(found, key=lambda search: search.created_at)


def pdfs(folder: Path) -> list[str]:
    return sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*.pdf"))


# ============================================================================
# Dove salvare
# ============================================================================

def test_a_new_corpus_made_by_answering(launch, home, person, capsys):
    person.answers = ["2", "", f"  {TOPIC} ", "", "", "", "s"]
    assert launch() == 0
    shown, folder = capsys.readouterr().out, home / "corpora" / SLUG
    assert "1. bread making (config.yaml, 0 PDF)" in shown and "2. uno nuovo" in shown
    assert yaml.safe_load((folder / "corpus.yaml").read_text())["survey"]["topic"] == TOPIC
    assert len(pdfs(folder / "pdf" / SLUG)) == 7  # tre domande, due paper l'una e uno di tutte
    assert (folder / "data" / "catalog.sqlite").is_file()
    assert len(list((folder / "output" / "runs").glob("search-*/manifest.json"))) == 1
    assert not (home / "output").exists() and not (home / "searches").exists()
    assert "PDF nuovi: 7 in " in shown
    assert f"Ora: paperhunter --config {home / 'config.yaml'} --corpus {SLUG} prepare" in shown
    assert "Quali PDF scarico in " in person.asked[-1]
    assert "? tutti e 7 (s), quanti ne vuoi (un numero), nessuno (n)" in person.asked[-1]
    assert "Leggerli tutti, dopo, costerà tra 0.27 e" in shown


@pytest.mark.parametrize("answer, downloaded, left, reserve", [
    ("t", 2, 0, 5), ("solo i 2 sul tema", 2, 0, 5), ("", 7, 0, 0), ("tutti", 7, 0, 0),
    ("Sì", 7, 0, 0), ("yes", 7, 0, 0), ("n", 0, 7, 0), ("no", 0, 7, 0), ("3", 3, 0, 4),
    ("30", 7, 0, 0)])
def test_only_the_papers_on_the_topic(launch, home, person, model, capsys, answer, downloaded,
                                      left, reserve):
    """Leggere un paper si paga: di quelli vicini al tema si può fare a meno, o dire quanti."""
    corpora.create("celle", TOPIC)
    model.judge = lambda prompt: judged(prompt, ion="adjacent", lead="adjacent", Common="adjacent")
    person.answers = ["", "", "forse", "non tutti", "tanti", answer]
    assert launch("--corpus", "celle") == 0
    shown = capsys.readouterr().out
    assert "7 (2 sul tema, 5 vicini)" in shown and ("Di riserva: " in shown) is bool(reserve)
    assert "tutti e 7 (s), solo i 2 sul tema (t), che costano tra 0.08 e" in person.asked[-1]
    (search,), root = saved(home / "corpora" / "celle"), home / "corpora" / "celle" / "pdf"
    assert len(pdfs(root)) == len(search.having("downloaded")) == downloaded
    assert (len(search.having("relevant")), len(search.having("reserve"))) == (left, reserve)
    assert search.phase == ("filter_complete" if left else "complete")


def test_a_folder_of_a_corpus_that_is_there(launch, home, person, capsys):
    root = corpora.create("celle", TOPIC) / "pdf"
    (root / "luce").mkdir()
    (root / "luce" / "a.pdf").write_text("a")
    (root / "acqua").mkdir()
    person.answers = ["2", "2", "", "s"]
    assert launch("-k", "light soaking") == 0
    shown = capsys.readouterr().out
    assert f"2. {TOPIC} (celle, 1 PDF)" in shown and "3. uno nuovo" in shown
    assert "1. acqua (0 PDF)" in shown and "2. luce (1 PDF)" in shown
    assert "[light-soaking]" in person.asked[1]
    assert len(pdfs(root)) == len(pdfs(root / "luce")) == 4


def test_an_answer_that_does_not_work_is_asked_again(launch, home, person, capsys):
    pdf = home / "scaricati" / "luce" / "a.pdf"
    pdf.parent.mkdir(parents=True)
    pdf.write_text("a")
    corpora.create("celle", "water")
    person.answers = ["0", "boh", "3", TOPIC, "a/b", "celle", "", "../x", "", "", "forse", "s"]
    assert launch() == 0
    shown = capsys.readouterr().out
    assert shown.count("Serve un numero da 1 a 3.") == 2
    assert "nome di un corpus" in shown and "celle c'è già" in shown
    assert "'../x' non può essere il nome di una cartella" in shown
    names = [question for question in person.asked if question.startswith("Nome della sua")]
    assert len(names) == 3 and all(name.endswith(f"[{SLUG}]: ") for name in names)
    assert pdfs(home / "corpora" / SLUG / "pdf" / SLUG)


def test_a_folder_by_its_number_only_if_it_is_there(launch, home, person, capsys):
    root = corpora.create("celle", TOPIC) / "pdf"
    (root / "2024").mkdir()
    person.answers = ["3", "nuova", "n"]
    assert launch("--corpus", "celle", "-k", "light") == 0
    assert "Le cartelle che ci sono vanno da 1 a 1." in capsys.readouterr().out
    assert saved(root.parent)[0].params.output_dir == str(root / "nuova")


def test_a_script_is_asked_nothing(launch, home, person):
    """Una cartella nuova per ogni ricerca; quella detta con ``--folder``, se c'è."""
    folder = corpora.create("celle", TOPIC)
    assert launch("--corpus", "celle", "-y") == 0
    assert launch("--corpus", "celle", "-y", "-k", "light") == 0
    assert launch("--corpus", "celle", "-y", "-k", "light OR heat") == 0
    assert launch("--corpus", "celle", "-y", "-k", "dust", "--folder", "light") == 0
    assert person.asked == []
    assert {Path(search.params.output_dir).name for search in saved(folder)} == {
        SLUG, "light", "light-heat"}
    assert [name.split("/")[0] for name in pdfs(folder / "pdf")].count("light") == 4


def test_a_new_folder_does_not_take_the_name_of_another(tmp_path):
    for name in ("light", "light-2"):
        (tmp_path / name).mkdir()
    assert [where._free(tmp_path, name) for name in ("light", "heat")] == ["light-3", "heat"]


def test_a_corpus_named_by_the_options(launch, home, capsys):
    assert launch("--corpus", "celle", "-y") == 2
    assert "nessun corpus 'celle'" in capsys.readouterr().err
    for _ in range(2):  # la seconda volta il corpus, e la ricerca, ci sono già
        assert launch("--corpus", "celle", "--topic", TOPIC, "-y", "-k", "light") == 0
    assert launch("--corpus", "celle", "--topic", "water", "-y") == 2
    assert "c'è già" in capsys.readouterr().err
    assert launch("--topic", "the taste of water", "-y") == 0
    assert [(one.name, one.pdfs) for one in corpora.known()] == [("celle", 3), ("taste-water", 7)]


def test_the_corpus_is_chosen_before_anyone_keeps_the_settings():
    """Un modulo che si tiene ``settings`` quando lo si importa, importato prima di aver scelto il
    corpus terrebbe quelle di un altro; così il log, che si accende una volta sola. In un processo
    suo: qui sono già tutti importati."""
    code = ("import sys, paperhunter.main, paperhunter.search.where\n"
            "print([name for name, module in sys.modules.items() if name.startswith('paperhunter.')"
            " and name != 'paperhunter.config' and (hasattr(module, 'settings')"
            " or getattr(module, '_initialized', False))])")
    done = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True,
                          cwd=Path(main.__file__).parents[1], timeout=60)
    assert (done.stdout.strip(), done.returncode) == ("[]", 0), done.stderr[-2000:]


@pytest.mark.parametrize("argv, said", [
    (("--folder", "../x"), "non può essere il nome"), (("--folder", ".x"), "non può essere"),
    (("--folder", "a/b"), "non può essere"),
    (("--folder", "x", "-o", "y"), "not allowed with"), (("-n", "101"), "al più 100"),
    (("--date-from", "2025-13"), "serve un mese o un giorno"), (("-k", " "), "vuoto")])
def test_options_that_make_no_sense(launch, home, capsys, argv, said):
    assert launch("-y", *argv) == 2
    assert said in capsys.readouterr().err
    assert not (home / "output").exists()


def test_without_a_topic_it_says_how_to_give_one(launch, home, capsys):
    config = home / "config.yaml"
    config.write_text(config.read_text().replace("topic: bread making", "topic: ''"))
    assert launch("-y") == 2
    assert "--topic" in capsys.readouterr().err


@pytest.mark.parametrize("how", [KeyboardInterrupt(), EOFError()], ids=["ctrl-c", "ctrl-d"])
def test_leaving_at_the_first_question_leaves_nothing(launch, home, person, how):
    before = sorted(home.rglob("*"))
    person.answers = [how]
    assert launch() == 130
    assert sorted(home.rglob("*")) == before


def test_a_folder_anywhere_asks_nothing_about_it(launch, home, person, capsys):
    person.answers = ["s"]
    assert launch("-o", str(home / "altrove"), "-k", "light") == 0
    assert len(pdfs(home / "altrove")) == 3
    assert "prepare" not in capsys.readouterr().out  # non è nella cartella del corpus


# ============================================================================
# Che cosa cercare
# ============================================================================

def test_the_model_plans_from_the_topic_and_what_there_is(launch, home, model, source):
    folder = corpora.create("celle", TOPIC, scope="only lead halides")
    model.second = ["Moisture ingress", "lead leakage"]  # una l'ha già fatta
    assert launch("--corpus", "celle", "-y", "-c", "outdoor tests") == 0
    first, second = model.planned
    assert f"a survey on {TOPIC}." in first and "asked for it: only lead halides" in first
    assert "adds: outdoor tests" in first and "(none)" in first
    # Il secondo giro vede quanto ha dato ogni domanda, e i titoli.
    assert second.startswith(first)
    assert "- moisture ingress: ArXiv 3" in second and "- ion migration two" in second
    assert source.asked == ["moisture ingress", "ion migration", "lead leakage"]
    # Una ricerca dopo parte da ciò che si è già chiesto, e da ciò che si è scaricato.
    model.first, model.second = ["Moisture  Ingress", "(delamination OR NOT cracks)"], []
    assert launch("--corpus", "celle", "-y", "-c", "outdoor tests") == 0
    third = model.planned[2]
    assert "- ion migration\n- lead leakage" in third and "- moisture ingress two" in third
    assert source.asked[3:] == ["delamination cracks"]
    assert len(saved(folder)) == 2


def test_a_question_may_be_repeated_if_its_papers_were_not_taken(launch, home, model, source):
    """Una ricerca che non ha portato PDF, o che cercava altri paper, non ha esaurito le sue
    domande: fra queste ci sono quelle centrali del tema."""
    corpora.create("celle", TOPIC)
    assert launch("--corpus", "celle", "-y", "--no-download") == 0
    asked = source.asked[:]
    assert launch("--corpus", "celle", "-y", "-c", "only outdoor tests") == 0
    assert source.asked[3:] == asked and "(none)" in model.planned[2]
    assert launch("--corpus", "celle", "-y", "-c", "only indoor tests") == 0
    assert source.asked[6:] == asked


def test_the_questions_are_reviewed_by_who_searches(launch, home, person, source, capsys):
    corpora.create("celle", TOPIC)
    # Tolte tutte, Invio non basta; «no» non è una domanda.
    person.answers = ["", "1, 2, 7", "", "no", 'self-healing OR "crack closure" OR dust', "1", "",
                      "s"]
    assert launch("--corpus", "celle") == 0
    assert source.asked == ['"crack closure"', "dust", "lead leakage"]
    shown = capsys.readouterr().out
    assert "1. moisture ingress  (perché)" in shown and "3. dust\n" in shown


@pytest.mark.parametrize("yes", ["s", "Sì", "y", "Yes", "ok"])
def test_a_yes_is_not_a_question_for_the_sources(launch, home, person, source, yes):
    """Chi non parla italiano dice «yes»: non è una domanda in più, che si paga."""
    corpora.create("celle", TOPIC)
    person.answers = ["", yes, "s"]
    assert launch("--corpus", "celle") == 0
    assert source.asked == ["moisture ingress", "ion migration", "lead leakage"]


def test_leaving_at_the_review_does_not_pay_the_questions_again(launch, home, person, model):
    folder = corpora.create("celle", TOPIC)
    person.answers = ["", "2", KeyboardInterrupt()]
    assert launch("--corpus", "celle") == 130
    person.answers = ["s", "1", "", "n"]
    assert launch("--corpus", "celle") == 0
    assert len(model.planned) == 2  # una per giro
    assert [query.text for query in saved(folder)[0].queries] == ["ion migration", "lead leakage"]


def test_no_more_questions_than_asked(launch, home, model, source):
    corpora.create("celle", TOPIC)
    model.first, model.second = [f"a{n}" for n in range(15)], [f"b{n}" for n in range(9)]
    assert launch("--corpus", "celle", "-y") == 0
    assert source.asked == [*(f"a{n}" for n in range(12)), *(f"b{n}" for n in range(5))]


def test_the_words_of_who_searches_need_no_model(launch, home, model, source):
    assert launch("-y", "-k", '"moisture ingress" OR  dust or sand') == 0
    assert (source.asked, model.planned) == (['"moisture ingress"', "dust or sand"], [])


@pytest.mark.parametrize("answer", ["non saprei", '{"queries": "x"}', '{"queries": []}', "[1]"])
def test_a_plan_that_cannot_be_used(launch, home, model, source, capsys, answer):
    """Il primo si richiede, poi ci si ferma; senza il secondo si va avanti."""
    model.first = answer
    assert launch("-y") == 4
    assert (len(model.planned), source.asked) == (2, [])
    assert "riprende" not in capsys.readouterr().out  # non c'è niente da riprendere
    model.first, model.second = ["moisture ingress"], answer
    assert launch("-y") == 0
    assert source.asked == ["moisture ingress"]


# ============================================================================
# Dove cercare
# ============================================================================

def test_a_paper_found_twice_is_one():
    search = search_fakes.search()
    preprint = paper("Cells", arxiv_id="2401.00001", authors=["Ada Rossi", "Bo Li"], abstract="",
                     pdf_urls=[])
    assert search.add(preprint, 0)
    assert not search.add(paper("cells!", authors=["A. Rossi"], doi="10.1000/a"), 1)
    assert not search.add(paper("Cells, revised", doi="10.1000/a"), 1)
    assert search.add(paper("Cells", authors=["Eva Moretti"]), 2)  # un altro, con lo stesso titolo
    one, other = search.papers
    assert (one.arxiv_id, one.doi, one.queries, other.queries) == (
        "2401.00001", "10.1000/a", [0, 1], [2])
    assert one.abstract == "About cells!."
    assert one.pdf_urls == ["https://example.org/cells!.pdf",
                            "https://example.org/Cells,-revised.pdf"]
    # Riletta dal disco li riconosce ancora.
    again = Search.model_validate_json(search.model_dump_json())
    assert not again.add(preprint, 3) and again.papers[0].queries == [0, 1, 3]


def test_a_source_that_does_not_answer_does_not_stop_the_others(launch, home, monkeypatch, caplog):
    down, up = Source(DOWN, "OpenAlex"), Source([paper("Cells")])
    search_fakes.use(monkeypatch, up, down)
    assert launch("-y", "-k", "a OR b OR c") == 0
    # Dopo due silenzi non si insiste; si riprova una volta, alla fine.
    assert (up.asked, down.asked) == (["a", "b", "c"], ["a", "b"] * 2)
    (search,) = saved(home)
    assert search.search_meta.sources_queried == ["ArXiv"]
    assert search.search_meta.errors == [
        "OpenAlex: 3 domande su 3 senza risposta (openalex: HTTP 503)"]
    assert search.search_meta.errors[0] in caplog.text
    (shown,) = (home / "searches").glob("*.md")
    assert f"- Guasti: {search.search_meta.errors[0]}\n" in shown.read_text()
    assert "- [Cells](https://example.org/Cells), domande 1, 2, 3: about Cells" in shown.read_text()


def test_a_source_that_was_only_busy_answers_at_the_end(launch, home, monkeypatch):
    """OpenAlex senza una chiave frena, a volte per un minuto: in molti campi è la fonte più
    importante, e non si perde per questo."""
    answers = iter([DOWN, DOWN, [paper("A")], [paper("B")], [paper("C")]])
    busy = Source(lambda query: next(answers), "OpenAlex")
    search_fakes.use(monkeypatch, busy, Source([paper("Cells")]))
    assert launch("-y", "-k", "a OR b OR c") == 0
    assert busy.asked == ["a", "b", "a", "b", "c"]
    (search,) = saved(home)
    assert [one.title for one in search.papers] == ["Cells", "A", "B", "C"]
    assert search.search_meta.errors == []


def test_a_source_that_misses_some_questions_is_asked_again(launch, home, monkeypatch):
    answers = iter([DOWN, [paper("B")], DOWN, [paper("D")], [paper("A")], [paper("C")]])
    flaky = Source(lambda query: next(answers))
    search_fakes.use(monkeypatch, flaky)
    assert launch("-y", "-k", "a OR b OR c OR d") == 0
    assert flaky.asked == ["a", "b", "c", "d", "a", "c"]
    (search,) = saved(home)
    assert [one.title for one in search.papers] == ["B", "D", "A", "C"]
    assert search.search_meta.errors == []


def test_no_answer_from_any_source_is_not_no_papers(launch, home, monkeypatch, model, caplog):
    down = Source(DOWN, "OpenAlex")
    search_fakes.use(monkeypatch, down, Source(DOWN))
    assert launch("-y") == 3
    assert "nessuna fonte risponde (2 domande su 2): openalex: HTTP 503" in caplog.text
    up = Source([paper("Cells")])
    search_fakes.use(monkeypatch, up)
    assert launch("-y") == 0  # con le domande di prima
    assert up.asked == ["moisture ingress", "ion migration", "lead leakage"]
    assert len(model.planned) == 2 and len(saved(home)) == 1


@pytest.mark.parametrize("without, code, missing", [
    ("b d", 0, ["ArXiv: 2 domande su 5 senza risposta", "OpenAlex: 5 domande su 5 senza risposta"]),
    ("b c d", 3, [])])
def test_a_question_that_no_source_answers_does_not_stop_the_search(
        launch, home, monkeypatch, without, code, missing):
    """A certe domande una fonte non risponde mai: la stessa ricerca, rilanciata, si fermerebbe
    sempre lì. Se sono più di metà, invece, conviene riprovare più tardi."""
    odd = Source(lambda query: DOWN if query in without.split() else [paper(query.upper())])
    search_fakes.use(monkeypatch, odd, Source(DOWN, "OpenAlex"))
    assert launch("-y", "-k", "a OR b OR c OR d OR e") == code
    (search,) = saved(home)
    assert [one.split(" (")[0] for one in search.search_meta.errors] == missing


# ============================================================================
# Che cosa tenere
# ============================================================================

def test_what_the_corpus_has_is_not_judged_again(launch, home, model, source, monkeypatch):
    """Dal catalogo, per identificatore e per titolo, e dai nomi dei file di ogni cartella."""
    search_fakes.use(monkeypatch, Source([
        paper("First one"), paper("Common", doi="10.1000/C", arxiv_id="2401.00001v1")]))
    assert launch("-y", "-k", "first") == 0
    (home / "scaricati" / "a mano").mkdir()
    (home / "scaricati" / "a mano" / "By_Hand.pdf").write_text("x")
    search_fakes.use(monkeypatch, Source([
        paper("FIRST one."), paper("By hand"), paper("Fresh"), paper("Renamed", doi="10.1000/c"),
        paper("Renamed again", arxiv_id="2401.00001")]))
    asked = len(model.judged)
    assert launch("-y", "-k", "second") == 0
    assert [line for prompt in model.judged[asked:] for line in prompt.splitlines()
            if line.startswith("[")] == ["[1] Fresh"]
    assert [one.status for one in saved(home)[-1].papers] == [
        "dedup_skipped", "dedup_skipped", "downloaded", "dedup_skipped", "dedup_skipped"]


def test_papers_are_judged_in_groups_with_all_that_is_known(launch, home, model, monkeypatch):
    long = paper("Long", abstract="x" * 9000)
    bare = paper("Bare", abstract="")
    search_fakes.use(monkeypatch, Source([long, bare, *search_fakes.papers(21)]))
    model.judge = lambda prompt: judged(prompt, Prompt="off", Bare="adjacent")
    assert launch("-y", "-k", "x", "-c", "outdoor tests", "--no-download") == 0
    assert sorted(prompt.count("\n[") for prompt in model.judged) == [3, 10, 10]
    (first,) = [prompt for prompt in model.judged if "] Long" in prompt]
    assert "a survey on bread making." in first and "asked for it: no cakes" in first
    assert "adds: outdoor tests" in first
    assert "x" * 3000 in first and "x" * 3001 not in first and "(no abstract)" in first
    (search,) = saved(home)
    assert [(one.relevance, one.status) for one in search.papers[:3]] == [
        ("core", "relevant"), ("adjacent", "relevant"), ("off", "not_relevant")]
    assert search.papers[0].relevance_reasoning == "about Long"


@pytest.mark.parametrize("said, kept", [
    ("Core", "core"), ("off-topic", "off"), (" off scope ", "off"), ("adjacent", "adjacent"),
    ("yes", None), (None, None), ("core | adjacent", None)])
def test_only_a_clear_verdict_counts(fake_llm, said, kept):
    fake_llm.response = json.dumps({"papers": [
        {"paper": "[1]", "reason": "a\n b", "relevance": said}, {"paper": 9, "relevance": "off"},
        "x"]})
    search = search_fakes.search(paper("A"))
    screening.judge(search, fake_llm)
    assert search.papers[0].relevance == kept
    assert search.papers[0].status == {"off": "not_relevant", None: "pending"}.get(kept, "relevant")


def test_an_answer_that_cannot_be_used_is_not_a_no(launch, home, model, monkeypatch, capsys):
    """Si richiede a gruppi più piccoli; poi il paper resta da giudicare, e lo si dice."""
    search_fakes.use(monkeypatch, Source(search_fakes.papers(8)))
    judge = model.judge
    model.judge = lambda prompt: "Non posso." if "paper 7" in prompt else judge(prompt)
    assert launch("-y", "-k", "x") == 1
    assert "Senza un giudizio: 2 (lo stesso comando lo richiede)" in capsys.readouterr().out
    assert [prompt.count("\n[") for prompt in model.judged[:1]] == [8]
    assert len(pdfs(home)) == 6
    model.judge = judge
    asked = len(model.judged)
    assert launch("-y", "-k", "x") == 0
    assert [prompt.count("\n[") for prompt in model.judged[asked:]] == [2]
    assert len(pdfs(home)) == 8


# ============================================================================
# Scaricare e riprendere
# ============================================================================

def test_a_search_declined_and_then_taken_up_again(launch, home, person, model, capsys):
    folder = corpora.create("celle", TOPIC)
    person.answers = ["", "", "n"]
    assert launch("--corpus", "celle") == 0
    assert "Da scaricare: 7 (lo stesso comando riprende da qui)" in capsys.readouterr().out
    assert pdfs(folder) == [] and saved(folder)[0].phase == "filter_complete"
    paid = len(model.planned) + len(model.judged)
    person.answers = ["s", "s"]
    assert launch("--corpus", "celle") == 0
    assert "è rimasta a metà" in person.asked[-2] and len(pdfs(folder)) == 7
    assert len(model.planned) + len(model.judged) == paid
    assert saved(folder)[0].phase == "complete"


def test_a_search_not_taken_up_again_is_another_one(launch, home, person):
    folder = corpora.create("celle", TOPIC)
    person.answers = ["", "n"]
    assert launch("--corpus", "celle", "-k", "light") == 0
    person.answers = ["n", "altra", "n"]
    assert launch("--corpus", "celle", "-k", "light") == 0
    assert {Path(search.params.output_dir).name for search in saved(folder)} == {"light", "altra"}


def test_the_same_question_for_another_folder_is_another_search(launch, home):
    for folder in ("a", "b", "a"):
        assert launch("-y", "-k", "light", "--folder", folder) == 0
    assert [Path(search.params.output_dir).name for search in saved(home)] == ["a", "b"]


def test_downloads_start_from_the_topic_and_resume(launch, home, model, site, monkeypatch):
    search_fakes.use(monkeypatch, Source([paper("Near"), paper("Far"), paper("Topic")]))
    model.judge = lambda prompt: judged(prompt, Near="adjacent", Far="adjacent")
    site.answers["Near"] = KeyboardInterrupt()
    assert launch("-y", "-k", "x") == 130
    with Catalog(home / "data" / "catalog.sqlite") as catalog:
        assert acq.summary(catalog).downloaded_records == 1  # anche a metà è nel registro
    site.answers.clear()
    assert launch("-y", "-k", "x") == 0
    assert site.asked == ["Topic", "Near", "Near", "Far"]
    (search,) = saved(home)
    assert len(model.judged) == 1 and len(search.having("downloaded")) == 3


def test_a_pdf_saved_just_before_stopping_is_of_the_search(launch, home, site, monkeypatch):
    keep = download.Downloader.keep

    def killed(*args):
        keep(*args)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(download.Downloader, "keep", killed)
        assert launch("-y", "-k", "x") == 130
    assert len(pdfs(home)) == 1 and not saved(home)[0].having("downloaded")
    assert launch("-y", "-k", "x") == 0
    (search,) = saved(home)
    assert len(search.having("downloaded")) == len(pdfs(home)) == 3
    assert not search.having("dedup_skipped") and len(site.asked) == 3


def test_as_many_pdfs_as_one_wants_from_every_question(launch, home, model, source, capsys):
    """Presi a turno fra le domande: anche quella di cui parlano in pochi ha i suoi. Con un numero
    più grande lo stesso comando riprende dagli altri, senza cercare né giudicare di nuovo."""
    model.judge = lambda prompt: judged(prompt, ion="adjacent")
    assert launch("-y", "--pdfs", "3") == 0
    (search,) = saved(home)
    assert {one.title for one in search.having("downloaded")} == {
        "moisture ingress one", "Common", "lead leakage one"}
    assert search.phase == "complete" and len(search.having("reserve")) == 4
    assert "Di riserva: 4 (con un --pdfs più grande" in capsys.readouterr().out
    asked, paid = list(source.asked), len(model.planned) + len(model.judged)
    assert launch("-y", "--pdfs", "5") == 0
    (search,) = saved(home)
    assert len(search.having("downloaded")) == len(pdfs(home / "scaricati")) == 5
    assert (source.asked, len(model.planned) + len(model.judged)) == (asked, paid)
    model.first, model.second = ["dust"], []
    assert launch("-y", "--pdfs", "5") == 0  # ce li ha: è un'altra ricerca
    assert len(saved(home)) == 2


def test_those_on_the_topic_come_before_the_others():
    """Poi i vicini; e gli uni e gli altri a turno fra le domande."""
    search = search_fakes.search()
    search.queries = [checkpoint.Query(text=one) for one in ("a", "b")]
    for title, relevance, asked in (
            ("near a", "adjacent", [0]), ("a1", "core", [0]), ("a2", "core", [0]),
            ("near both", "adjacent", [1, 0]), ("b1", "core", [1]), ("both", "core", [0, 1])):
        search.papers.append(checkpoint.Found(**paper(title).model_dump(), queries=asked,
                                              status="relevant", relevance=relevance))
    assert [one.title for one in command._by_turns(search)] == [
        "a1", "b1", "a2", "both", "near a", "near both"]


def test_a_number_that_the_others_do_not_reach(launch, home, site):
    """Chi non arriva non conta: si prosegue con quelli dopo."""
    site.answers |= {"dust one": 403, "dust two": 503}
    assert launch("-y", "-k", "dust", "--pdfs", "1") == 0
    (search,) = saved(home)
    assert [one.title for one in search.having("downloaded")] == ["Common"]
    assert [one.title for one in search.having("download_failed")] == ["dust one"]
    assert [one.title for one in search.having("reserve")] == ["dust two"]
    assert site.asked == ["dust one", "dust two", "dust two", "Common"]


def test_more_than_one_paper_at_a_time_and_never_too_many(launch, home, site, monkeypatch):
    names = [f"Prompt injection paper {n}" for n in range(12)]
    search_fakes.use(monkeypatch, Source(search_fakes.papers(12)))
    monkeypatch.setattr(cfg.DownloadConfig.model_fields["together"], "default", 4)
    inside, most, answer = [], [], site._answer

    def slow(self, request):
        inside.append(1)
        most.append(len(inside))
        threading.Event().wait(0.01)
        inside.pop()
        return answer(request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", slow)
    config = home / "config.yaml"
    data = yaml.safe_load(config.read_text())
    data["download"]["together"] = 4
    config.write_text(yaml.safe_dump(data))
    site.answers[names[0]] = 403
    search_fakes.use(monkeypatch, Source([paper(name, pdf_urls=[
        f"https://s{n}.org/{name.replace(' ', '-')}.pdf"]) for n, name in enumerate(names)]))
    assert launch("-y", "-k", "x", "--pdfs", "7") == 0
    assert 1 < max(most) <= 4 and len(pdfs(home)) == 7
    assert len(site.asked) == 8


def test_a_finished_search_pays_nothing_more(launch, home, model, monkeypatch, capsys):
    """Si chiede solo a una fonte che allora non aveva risposto."""
    up, down = Source([paper("Cells")]), Source(DOWN, "OpenAlex")
    search_fakes.use(monkeypatch, up, down)
    assert launch("-y", "-k", "x") == 0
    down.answer = [paper("Cells"), paper("Late")]
    capsys.readouterr()
    assert launch("-y", "-k", "x") == 0
    assert "--date-from" in capsys.readouterr().out
    assert up.asked == ["x"] and len(model.judged) == 2 and "[1] Late" in model.judged[1]
    assert pdfs(home / "scaricati") == ["x/Cells.pdf", "x/Late.pdf"]


def test_a_finished_search_is_not_offered_again(launch, home, person):
    person.answers = ["", "", "s"]
    assert launch("-k", "light") == 0
    person.answers = [""]  # per quale survey, e basta
    assert launch("-k", "light") == 0
    assert person.answers == [] and len(saved(home)) == 1


def test_a_finished_search_with_planned_questions_looks_for_more(launch, home, model, source):
    assert launch("-y") == 0
    model.first, model.second = ["dust"], []
    assert launch("-y") == 0
    assert source.asked[-1] == "dust"
    assert [Path(search.params.output_dir).name for search in saved(home)] == [
        "bread-making", "bread-making-2"]


def test_a_failed_download_is_said_and_shown(launch, home, model, source, site, capsys):
    site.answers |= {"dust one": 403, "dust two": 403}
    model.judge = lambda prompt: judged(prompt, Common="off")
    assert launch("-y", "-k", "dust", "--date-from", "2020", ) == 2
    assert launch("-y", "-k", "dust", "--date-from", "2020-01", "-c", "outdoor") == 0
    page = home / "searches" / "da_scaricare.html"
    assert f"Non scaricati: 2. I link per farlo a mano sono in {page}" in capsys.readouterr().out
    (shown,) = (home / "searches").glob("*.md")
    text = shown.read_text()
    assert "- Tema: bread making\n- Criteri: outdoor\n- Usciti dal: 2020-01\n" in text
    assert "1. dust (ArXiv 3)" in text
    assert "- [dust one](https://example.org/dust-one), domanda 1: about dust one; " \
           "example.org: HTTP 403; example.org: HTTP 404" in text
    assert "## Fuori tema (1)" in text


def test_a_pdf_lost_to_a_passing_failure_is_tried_once_more(launch, home, site, capsys):
    """Dopo gli altri, e poi con lo stesso comando: la seconda volta è perso davvero."""
    site.answers |= {"dust one": 503, "Common": 503}
    assert launch("-y", "-k", "dust") == 1
    assert "Da scaricare: 2 (lo stesso comando riprende da qui)" in capsys.readouterr().out
    assert saved(home)[0].phase == "filter_complete"
    assert site.asked == [*["dust one"] * 2, "dust two", *["Common"] * 2, *["dust one"] * 2,
                          *["Common"] * 2]
    site.asked.clear()
    del site.answers["dust one"]
    assert launch("-y", "-k", "dust") == 0
    assert site.asked[:1] == ["dust one"] and set(site.asked[1:]) == {"Common"}
    assert "Non scaricati: 1. I link" in capsys.readouterr().out
    assert saved(home)[0].phase == "complete"


def test_the_network_that_falls_loses_no_paper(launch, home, site, monkeypatch, caplog):
    names = [f"Prompt injection paper {n}" for n in range(8)]
    search_fakes.use(monkeypatch, Source([paper(name) for name in names]))
    down = httpx.ConnectError("no route")
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda self, request: site._answer(
        request) if request.url.path.endswith(".pdf") else (_ for _ in ()).throw(down))
    for _ in range(2):  # nemmeno se alla ripresa è ancora giù
        site.answers = dict.fromkeys(names[2:], down)
        assert launch("-y", "-k", "x") == 3
        assert "5 PDF di fila non arrivano" in caplog.text
        assert len(saved(home)[0].having("relevant")) == 6
        assert not any(one.download_error for one in saved(home)[0].papers)
    site.answers = {}
    assert launch("-y", "-k", "x") == 0
    assert len(pdfs(home)) == 8


def test_a_site_that_is_down_is_not_the_network(launch, home, site, monkeypatch):
    names = [f"Prompt injection paper {n}" for n in range(8)]
    search_fakes.use(monkeypatch, Source([paper(name) for name in names]))
    site.answers = dict.fromkeys(names, 503)
    assert launch("-y", "-k", "x") == 1
    assert len(saved(home)[0].having("relevant")) == 8


def test_links_that_are_dead_do_not_stop_a_search_forever(launch, home, site, monkeypatch):
    """Sette paper che stanno solo in siti che non ci sono più: la rete c'è, e la seconda volta
    sono persi come gli altri."""
    names = [f"Prompt injection paper {n}" for n in range(8)]
    search_fakes.use(monkeypatch, Source([paper(name, pdf_urls=[], url=(
        f"https://s{n}.org/{name.replace(' ', '-')}.pdf")) for n, name in enumerate(names)]))
    site.answers = dict.fromkeys(names[1:], httpx.ConnectError("no route"))
    assert launch("-y", "-k", "x") == 1
    assert len(saved(home)[0].having("relevant")) == 7
    assert launch("-y", "-k", "x") == 0
    assert len(saved(home)[0].having("download_failed")) == 7
    assert (home / "searches" / "da_scaricare.html").exists()


def test_the_second_time_counts_only_if_it_was_really_tried(launch, home, site, monkeypatch):
    """Non se manca la rete, e non se si è arrivati prima al numero voluto."""
    names = [f"Prompt injection paper {n}" for n in range(5)]
    search_fakes.use(monkeypatch, Source([paper(name) for name in names]))
    site.answers = dict.fromkeys(names[2:], 503)
    assert launch("-y", "-k", "x", "--pdfs", "4") == 1
    with monkeypatch.context() as patch:
        patch.setattr(httpx.HTTPTransport, "handle_request",
                      lambda self, request: (_ for _ in ()).throw(httpx.ConnectError("no route")))
        assert launch("-y", "-k", "x", "--pdfs", "4") == 1
    assert len(saved(home)[0].having("relevant")) == 3
    site.answers = {names[2]: 503}
    assert launch("-y", "-k", "x", "--pdfs", "4") == 0
    (search,) = saved(home)
    assert [one.title for one in search.having("download_failed")] == [names[2]]
    assert len(search.having("downloaded")) == 4 and search.phase == "complete"
    site.answers = {}


def test_who_says_later_is_not_lost(launch, home, site, monkeypatch):
    """Con OpenAlex che ha finito i PDF gratis di oggi: domani lo stesso comando li prende."""
    search_fakes.use(monkeypatch, Source([paper("One"), paper("Two")]))
    fetch = download.Downloader.download_paper
    tries = []

    def later(self, one):
        tries.append(one.title)
        return fetch(self, one) if one.title == "One" else command.DownloadResult(
            success=False, temporary=True, later=True, error_message="OpenAlex: domani")

    with monkeypatch.context() as patch:
        patch.setattr(download.Downloader, "download_paper", later)
        for _ in range(3):
            assert launch("-y", "-k", "x") == 1
    assert tries == ["One", "Two", "Two", "Two"]  # e in uno stesso lancio non si insiste
    assert launch("-y", "-k", "x") == 0 and len(pdfs(home)) == 2


def test_titles_that_differ_after_a_point_or_in_another_script(launch, home, monkeypatch):
    titles = ["PM2.5 and asthma", "PM2.5 sensors", "Warming of 1.5 °C", "Warming of 1.5 °C: crops",
              "钙钛矿太阳能电池", "Устойчивость", "ペロブスカイト"]
    search_fakes.use(monkeypatch, Source(map(paper, titles[:-1])))
    assert launch("-y", "-k", "x") == 0
    assert len(pdfs(home)) == 6
    search_fakes.use(monkeypatch, Source([*map(paper, titles)]))
    assert launch("-y", "-k", "y") == 0
    assert [one.title for one in saved(home)[-1].having("downloaded")] == titles[-1:]


def test_authors_in_another_script_tell_two_papers_apart(launch, home, monkeypatch, capsys):
    title = "Research progress of perovskite solar cells"
    search_fakes.use(monkeypatch, Source([
        paper(title, authors=["李伟"], doi="10.1/a"), paper(title, authors=["王芳"], doi="10.1/b"),
        paper(title, authors=["李伟"])]))
    assert launch("-y", "-k", "x", "--no-download") == 0
    assert [one.authors for one in saved(home)[0].papers] == [["李伟"], ["王芳"]]
    assert "Da scaricare: 2 (lo stesso comando, senza --no-download, riprende da qui)" in (
        capsys.readouterr().out)


def test_the_registry_has_the_questions_and_why_each_paper(launch, home, source):
    assert launch("-y", "-c", "outdoor") == 0
    with Catalog(home / "data" / "catalog.sqlite") as catalog:
        (session,) = catalog._query("SELECT * FROM search_sessions")
        records = catalog._query("SELECT * FROM search_records ORDER BY idx")
        known = acq.known(catalog, session["criteria"])
    assert session["keywords"] == "moisture ingress OR ion migration OR lead leakage"
    assert session["criteria"] == "bread making no cakes outdoor"
    assert (session["in_corpus"], session["phase"]) == (1, "complete")
    assert [record["reason"] for record in records[:2]] == [
        "about moisture ingress one", "about moisture ingress two"]
    assert known.queries == ["moisture ingress", "ion migration", "lead leakage"]
    assert "Common" in known.titles and len(known.titles) == 7


def test_an_unreadable_search_is_left_alone(launch, home, caplog):
    (home / "searches").mkdir()
    (home / "searches" / "rotta.json").write_text("{")
    (home / "searches" / "altra.json").write_text('{"version": 2}')
    (home / "searches" / "vecchia.json").write_text('{"search_id": "0a1b", "papers": []}')
    assert launch("-y", "-k", "x") == 0
    assert "rotta.json non si legge" in caplog.text and "altra.json non si legge" in caplog.text
    assert "vecchia.json" not in caplog.text  # di prima della v4: non è rotta


# ============================================================================
# I PDF presi a mano
# ============================================================================

@pytest.fixture
def by_browser(launch, home, site, monkeypatch, tmp_path):
    """Due PDF che il sito non dà a un programma, e la cartella di chi li scarica col browser."""
    site.answers |= {"dust one": 403, "dust two": 403}
    assert launch("-y", "-k", "dust") == 0

    def take(*argv: str) -> int:
        monkeypatch.setattr(sys, "argv", [
            "paperhunter", "--config", str(home / "config.yaml"), "corpus", "import", *argv])
        with pytest.raises(SystemExit) as stop:
            main.run()
        return stop.value.code

    (tmp_path / "Downloads").mkdir()
    return tmp_path / "Downloads", take


def test_the_page_with_the_links(by_browser, home, launch, model, site):
    page = home / "searches" / by_hand.PAGE
    text = page.read_text()
    assert '<a href="https://example.org/dust-one">dust one</a>' in text
    assert '<a href="https://example.org/dust-one.pdf">PDF</a>' in text
    assert "a mano: 2</h1>" in text and "Sul tema (2)" in text and "Vicini al tema" not in text
    assert f"--config {home / 'config.yaml'} corpus import ~/Downloads" in text
    assert "Common" not in text
    # Un'altra ricerca aggiunge i suoi; chi intanto è arrivato non c'è più.
    site.answers["rust one"] = 403
    (home / "scaricati" / "dust" / "dust_two.pdf").write_text("preso")
    model.judge = lambda prompt: judged(prompt, rust="adjacent")
    assert launch("-y", "-k", "rust") == 0
    text = page.read_text()
    assert "a mano: 2</h1>" in text and "rust one" in text and "dust two" not in text
    assert text.index("Sul tema (1)") < text.index("dust one") < text.index("Vicini al tema (1)")


def test_titles_from_outside_do_not_become_html(launch, home, site, monkeypatch):
    title = 'A <b>"bold"</b> & more'
    search_fakes.use(monkeypatch, Source([paper(title, url="javascript:alert(1)", pdf_urls=[
        'https://x.org/"><script>'])]))
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request",
                        lambda self, request: httpx.Response(403))
    assert launch("-y", "-k", "x") == 0
    text = (home / "searches" / by_hand.PAGE).read_text()
    assert "A &lt;b&gt;&quot;bold&quot;&lt;/b&gt; &amp; more" in text
    assert "<script" not in text and "javascript:" not in text and "<b>" not in text


def page_of(title: str, author: str = "Ada Rossi", before: str = "") -> bytes:
    return pdf(f"{before}{title}\n{author}\nAbstract. We looked at dust.")


def test_pdfs_taken_by_hand_go_to_their_place(by_browser, home, capsys):
    folder, take = by_browser
    (folder / "1-s2.0-S000-main.pdf").write_bytes(page_of("Dust  One"))
    (folder / "bolletta.PDF").write_bytes(pdf("Una bolletta della luce"))
    (folder / "scansione.pdf").write_bytes(pdf())
    (folder / "rotto.pdf").write_bytes(b"%PDF")
    (folder / "accesso.pdf").write_bytes(b"<!doctype html><html><body><h1>dust two</h1></body>")
    (folder / "note.txt").write_text("dust two")
    capsys.readouterr()
    assert take(str(folder)) == 0
    shown = capsys.readouterr().out
    assert "✓ 1-s2.0-S000-main.pdf: dust one" in shown and "PDF presi: 1\n" in shown
    assert "✗ scansione.pdf: è una scansione senza testo" in shown
    assert all(f"✗ {name}.pdf: non è un PDF, o non si apre" in shown
               for name in ("rotto", "accesso"))
    assert "restano fuori: 1 (bolletta.PDF). Con --all" in shown
    assert "Ne mancano ancora 1: " in shown
    assert f"Ora: paperhunter --config {home / 'config.yaml'} prepare" in shown
    assert pdfs(home / "scaricati") == ["dust/Common.pdf", "dust/dust_one.pdf"]
    assert (folder / "1-s2.0-S000-main.pdf").exists()  # se ne prende una copia
    (search,) = saved(home)
    (one,) = [found for found in search.having("downloaded") if found.title == "dust one"]
    assert (one.download_from, one.download_error) == ("by_hand", None)
    with Catalog(home / "data" / "catalog.sqlite") as catalog:
        assert acq.summary(catalog).downloaded_records == 2


def test_the_same_folder_again(by_browser, home, capsys):
    """Chi c'è già non si confronta con chi manca: può nominarlo. E chi ha messo il PDF da sé nella
    cartella del corpus vuole solo che si sappia di che paper è."""
    folder, take = by_browser
    (folder / "a.pdf").write_bytes(page_of("dust one", before="dust two\n"))
    mine = home / "scaricati" / "dust" / "main.pdf"
    mine.write_bytes(page_of("dust one"))
    assert take(str(mine)) == 0 and "✓ main.pdf: dust one" in capsys.readouterr().out
    assert take(str(mine)) == 1 and take(str(mine), "--all") == 1
    shown = capsys.readouterr().out
    assert shown.count("= main.pdf: c'è già") == 2 and "restano fuori" not in shown
    (search,) = saved(home)
    paths = {one.title: one.download_path for one in search.having("downloaded")}
    assert paths["dust one"] == str(mine) and pdfs(home / "scaricati") == [
        "dust/Common.pdf", "dust/main.pdf"]
    assert [one.title for one in search.having("download_failed")] == ["dust two"]


def test_the_article_and_what_is_beside_it(by_browser, home, capsys):
    """L'allegato di un articolo ne porta il titolo, e in ordine alfabetico spesso viene prima."""
    folder, take = by_browser
    beside = page_of("dust one", before="Supplementary Information for\n")
    (folder / "41586_MOESM1.pdf").write_bytes(beside)
    assert take(str(folder)) == 1
    assert "✗ 41586_MOESM1.pdf: è un allegato di «dust one», non l'articolo" in (
        capsys.readouterr().out)
    (folder / "s41586.pdf").write_bytes(article := page_of("dust one"))
    assert take(str(folder)) == 0
    shown = capsys.readouterr().out
    assert "✓ s41586.pdf: dust one" in shown
    assert "✗ 41586_MOESM1.pdf: un altro PDF di «dust one»" in shown
    assert (home / "scaricati" / "dust" / "dust_one.pdf").read_bytes() == article


def test_every_pdf_of_a_folder_when_one_wants_them(by_browser, home, capsys):
    folder, take = by_browser
    (folder / "libreria").mkdir()
    for name, text in (("a", "dust one"), ("b", "dust two"), ("mio articolo", "Altro"),
                       ("libreria/uno", "Altro ancora")):
        (folder / f"{name}.pdf").write_bytes(page_of(text))
    (folder / "copia.pdf").write_bytes((folder / "mio articolo.pdf").read_bytes())
    assert take(str(folder / "a.pdf"), str(folder)) == 0
    assert "Nelle sottocartelle ce ne sono altri 1, che non si sono guardati" in (
        capsys.readouterr().out)
    assert take(str(folder), "--all") == 0
    assert pdfs(home / "scaricati") == ["a-mano/copia.pdf", "a-mano/uno.pdf", "dust/Common.pdf",
                                        "dust/dust_one.pdf", "dust/dust_two.pdf"]
    assert "mio articolo.pdf: c'è già" in capsys.readouterr().out
    assert not (home / "searches" / by_hand.PAGE).exists()  # non manca più niente
    with Catalog(home / "data" / "catalog.sqlite") as catalog:
        counts = acq.summary(catalog)
    assert (counts.downloaded_records, counts.documents_manual) == (3, 2)


def test_what_was_taken_stays_taken(by_browser, home, monkeypatch):
    """Se il comando si ferma a metà, di ciò che è entrato si sa di che paper è."""
    folder, take = by_browser
    for name, text in (("a", "dust one"), ("b", "dust two")):
        (folder / f"{name}.pdf").write_bytes(page_of(text))
    keep = download.Downloader.keep

    def full(self, paper, *args):
        if paper.title == "dust two":
            raise InfraError("disco pieno")
        return keep(self, paper, *args)

    monkeypatch.setattr(download.Downloader, "keep", full)
    assert take(str(folder)) == 3
    (search,) = saved(home)
    assert {one.title for one in search.having("downloaded")} == {"Common", "dust one"}
    with Catalog(home / "data" / "catalog.sqlite") as catalog:
        assert acq.summary(catalog).downloaded_records == 2


def test_two_papers_with_one_title_are_both_asked_for(launch, home, site, monkeypatch):
    """Il primo è arrivato; del secondo, che ha un altro autore, il PDF manca ancora."""
    one, two = paper("dust one"), paper("dust one", authors=["Eva Moretti"],
                                        url="https://example.org/altro", pdf_urls=[])
    search_fakes.use(monkeypatch, Source([one, two]))
    assert launch("-y", "-k", "x") == 0
    assert [one.paper.authors for one in by_hand.missing()] == [["Eva Moretti"]]


def test_a_folder_that_is_not_there(by_browser, tmp_path):
    _, take = by_browser
    assert take(str(tmp_path / "Niente")) == 2


LONG = "The effect of the daily use of a smoke detector in the kitchens of old houses"
WANTED = [
    paper("Smoke in the kitchen", authors=["Ada Rossi"], doi="10.1234/abc.12"),
    paper("Smoke in the kitchen", authors=["Eva Moretti"], doi="10.1234/abc.123"),
    paper("Smoke in the kitchen: a review", authors=["Ada Rossi"]), paper(LONG),
    paper("Smoke", authors=[]), paper("A randomised study of the smoke of burnt toast")]


@pytest.mark.parametrize("text, found", [
    ("Journal\nSmoke in the kitchen\nEva Moretti\n", 1),
    ("Journal\nSmoke in the\nkit-\nchen\nAda Rossi\n", 0),
    ("Smoke in the kitchen (Review)\nRossi A\n", 0),  # così li scrive Cochrane
    ("SMOKE IN THE KITCHEN: A REVIEW\nAda Rossi\n", 2),
    # Il DOI dice di quale dei due è, anche spezzato; uno più lungo è di un altro.
    ("Smoke in the kitchen\nRossi, Moretti\nhttps://doi.org/10.1234/\nabc.123\n", 1),
    ("Smoke in the kitchen\nRossi, Moretti\n", None),
    ("doi 10.1234/abc.1234\nAltro\n", None),
    ("See 10.9999/x and then 10.1234/abc.12\nAltro\n", None),  # il suo è il primo che stampa
    # Un titolo lungo basta; uno corto vuole l'autore; chi ne parla soltanto non è lui.
    (f"{LONG}\nNobody\n", 3), ("Smoke in the kitchen\nNobody\n", None), ("Smoke\n", None),
    ("Toast\nAda Rossi\nWe look at smoke in the kitchen, and at what follows.\n", None),
    (f"Toast\nAda Rossi\n{'We looked at it. ' * 150}\n{LONG}\n", None),
    ("A randomized study of the smoke of burnt toast\nAda Rossi\n", 5),
    ("A study of the smoke of burnt toast\nAda Rossi\n", None)])
def test_which_paper_a_pdf_is(text, found):
    """Il primo DOI che stampa, o il titolo in cima, su righe sue; nel dubbio nessuno."""
    wanted = [by_hand.Missing(search_fakes.search(), checkpoint.Found(**one.model_dump()))
              for one in WANTED]
    assert by_hand.which(text, wanted) is (None if found is None else wanted[found])


@pytest.mark.parametrize("text, beside", [
    ("Supporting Information\nfor Smoke\nAda Rossi", True), ("Smoke\nSupplementary data", False),
    ("Supplementary Material. Table 1", True), ("Toast 12 (Suppl 2)\nSmoke\nAda", False)])
def test_what_is_beside_an_article(text, beside):
    assert by_hand.is_beside(text, "Smoke") is beside


# ============================================================================
# Le parti
# ============================================================================

def test_many_titles_are_shown_from_first_to_last():
    shown = queries._titles([f"t{n}" for n in range(1000)]).splitlines()
    assert (len(shown), shown[0], shown[1], shown[-1]) == (
        251, "- t0", "- t4", "(750 more are not shown)")


def _only_this_one() -> LLMUnavailable:
    error = LLMUnavailable("mai una risposta usabile")
    error.__cause__ = BadResponse("vuota")
    return error


@pytest.mark.parametrize("error, about_the_answer", [
    (LLMRefusal("rifiuto"), True), (RuntimeError("troncata"), True), (_only_this_one(), True),
    (LLMUnavailable("servizio giù"), False), (ConfigError("modello sconosciuto"), False),
    (BudgetExhausted("tetto"), False)], ids=lambda value: type(value).__name__)
def test_a_refusal_is_not_a_failure_of_the_service(fake_llm, error, about_the_answer):
    """Il primo riguarda quella domanda, e le altre vanno avanti; il secondo ferma il comando."""
    def fail(prompt):
        raise error

    fake_llm.response = fail
    with pytest.raises(Unusable if about_the_answer else type(error)):
        listed(fake_llm, "domanda", "papers")


def test_four_groups_are_judged_together(fake_llm):
    together = threading.Barrier(4, timeout=10)

    def judge(prompt):
        together.wait()  # se non sono quattro, qui ci si ferma con un errore
        return judged(prompt)

    fake_llm.response = judge
    search = search_fakes.search(*search_fakes.papers(80))
    screening.judge(search, fake_llm)
    assert len(search.having("relevant")) == 80 and len(fake_llm.calls) == 8


def test_who_can_be_asked(monkeypatch):
    class Terminal:
        def isatty(self):
            return True

    args = main.build_parser().parse_args(["search"])
    assert not dialog.possible(args)  # qui non c'è un terminale
    monkeypatch.setattr(sys, "stdin", Terminal())
    monkeypatch.setattr(sys, "stdout", Terminal())
    assert dialog.possible(args)
    assert not dialog.possible(main.build_parser().parse_args(["search", "-y"]))
