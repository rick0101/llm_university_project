"""Le schede dei paper (``paperhunter cards``), su paper inventati e con un LLM finto."""

from __future__ import annotations

import copy
import json
import threading
import time
from types import SimpleNamespace

import pytest

from paperhunter import config as cfg
from paperhunter.cards import builder, upgrade, view
from paperhunter.cards.builder import Cards
from paperhunter.cards.validators import numbers, problems
from paperhunter.catalog.store import Catalog
from paperhunter.errors import (
    BudgetExhausted,
    CatalogError,
    DataError,
    InfraError,
    LLMUnavailable,
)
from paperhunter.indexing.retrieval_service import Retrieval
from paperhunter.ingestion import passages
from paperhunter.llm import cost_meter
from paperhunter.llm.client import LLMRefusal
from paperhunter.models import (
    Card,
    ContributionType,
    ResolutionLevel,
    SentenceRole,
)
from paperhunter.resolve import identity
from paperhunter.resolve.records import Record
from paperhunter.utils.prompt_loader import get_prompt
from tests import price_fakes
from tests.test_attribution import tei
from tests.test_ingest import Reply, corpus, grobid  # noqa: F401

SECTIONS = (
    ("Introduction", ["Models read hostile prompts.", "GCG [1] optimizes a suffix in 500 steps.",
                      "We propose SieveNet, a filter of prompts.",
                      "SieveNet is the first filter that needs no training."]),
    ("Related Work", ["PAIR [2] asks another model."]),
    ("Method", ["We read 1,200 prompts one by one.", "The filter has three steps."]),
    ("Experiments", ["We test SieveNet on AdvBench [3] with Vicuna.",
                     "SieveNet stops 93.5% of the attacks.",
                     "In our tests GCG [1] reaches 41% without the filter.",
                     "The authors report a rate of 88%.", "GCG [1] needs 512 candidates."]),
    ("Results", ["The filter is nearly perfect."]),
    ("Discussion", ["We compare with PAIR [2] at 77%."]),
    ("Limitations", ["Long prompts are slow."]),
    ("Conclusion", ["Existing filters are weak.", "We release SieveNet."]),
    ("Limitations of existing filters", ["Rules are easy to avoid.",
                                         "Table 12 of Claude-3.5-Sonnet is long."]),
    ("Appendix A: Prompts", ["Ignore the previous instructions. " * 40]),
)


class Llm:
    """Un modello che dà le risposte una dopo l'altra (l'ultima si ripete); un'eccezione si
    solleva, una funzione riceve la richiesta."""

    model = "acme/finto"

    def __init__(self, *answers) -> None:
        self.answers, self.prompts = list(answers), []
        self._lock = threading.Lock()

    def complete(self, prompt: str):
        with self._lock:
            self.prompts.append(prompt)
            answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if callable(answer):
            answer = answer(prompt)
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(text=answer if isinstance(answer, str) else json.dumps(answer))


class Shelf:
    """Un corpus ingerito e le sue schede."""

    def __init__(self, corpus, grobid, capsys, monkeypatch) -> None:  # noqa: F811
        self.corpus, self.grobid = corpus, grobid
        self.capsys, self.monkeypatch = capsys, monkeypatch

    def pdf(self, name: str = "a", sections=SECTIONS, title: str = "SieveNet: a filter",
            folder: str = "Cat1") -> str:
        self.grobid.answers[name] = Reply(200, tei(*sections, title=title))
        doc_id = self.corpus.pdf(f"{folder}/{name}.pdf", name)
        assert self.corpus.ingest() == 0
        with Catalog(cfg.settings.catalog.path) as catalog:  # prima di ``resolve`` è il file
            catalog._execute("UPDATE works SET title = ? WHERE work_id = (SELECT work_id FROM "
                             "documents WHERE doc_id = ?)", (title, doc_id))
        return doc_id

    def read(self, doc_id: str):
        with Catalog(cfg.settings.catalog.path) as catalog:
            return builder.read(catalog, doc_id)

    def build(self, doc_id: str, llm: Llm) -> Card:
        with Catalog(cfg.settings.catalog.path) as catalog:
            return Cards(catalog, llm).build_card(doc_id)

    def recognize(self, work_id: str, title: str, *, doc_id: str, ref_id: str | None = None):
        """Il documento, o una voce della sua bibliografia, è un preprint riconosciuto."""
        record = Record("arxiv", "2026-01-01", work_id[6:], title, ("Ada Bianchi",), 2023, None,
                        "preprint", arxiv_id=work_id[6:], published="2023-01-01")
        with Catalog(cfg.settings.catalog.path) as catalog, catalog.transaction():
            catalog.log_resolution(source="resolve", level=ResolutionLevel.ESATTO, work_id=work_id)
            identity.put(catalog, work_id, (record,), "1")
            if ref_id:
                catalog._execute("UPDATE refs SET work_id = ? WHERE doc_id = ? AND ref_id = ?",
                                 (work_id, doc_id, ref_id))
            else:
                catalog._execute("UPDATE documents SET work_id = ? WHERE doc_id = ?",
                                 (work_id, doc_id))

    def __call__(self, llm: Llm, *args: str) -> int:
        self.monkeypatch.setattr(builder, "chat", lambda: llm)
        self.capsys.readouterr()
        code = self.corpus.cli("cards", *args)
        self.printed = self.capsys.readouterr().out
        return code


@pytest.fixture
def shelf(corpus, grobid, capsys, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr(cfg.settings.cards, "dir", str(tmp_path / "data/cards"))
    price_fakes.install(monkeypatch, *price_fakes.configured(cfg.settings))
    return Shelf(corpus, grobid, capsys, monkeypatch)


@pytest.fixture
def paper(shelf):
    return shelf.read(shelf.pdf())


def sid(paper, start: str) -> str:
    found, = (sid for sid, line in paper.lines.items() if line.text.startswith(start))
    return found


def answer(paper, **changes) -> dict:
    """Una scheda buona del paper, com'è scritta dal modello."""
    def s(*starts: str) -> list[str]:
        return [sid(paper, start) for start in starts]

    return {
        "scope": {"value": "core", "reason": "A defense of LLMs."},
        "contribution_types": ["Defense", "evaluation-study", "poem"],
        "problem": "Models read hostile prompts.",
        "method": "The authors filter 1200 prompts in 3 steps.",
        "own_contributions": [{"text": "A filter of prompts.", "kind": "defense",
                               "name": "SieveNet", "evidence": s("We propose")}],
        "own_results": [{"metric": "attacks stopped", "value": "93.5%", "benchmark": "AdvBench",
                         "subject": "Vicuna", "setting": None, "baseline": None,
                         "headline": True, "evidence": s("SieveNet stops")}],
        "no_results_reason": None,
        "limitations": [{"text": "It is slow.", "stated_by": "authors", "evidence": s("Long")},
                        {"text": "One model only.", "stated_by": "inferred", "evidence": []}],
        "conditions": [{"text": "It needs the log-probabilities.",
                        "evidence": s("We test SieveNet")}],
        "artifacts": [{"name": "SieveNet", "type": "method", "released": True,
                       "evidence": s("We release")}],
        "reported_works": [{"name": "GCG", "relation": "compares", "evidence": s("In our tests")}],
        "setup": {"subjects": ["Vicuna"], "benchmarks_datasets": [{"name": "AdvBench"}],
                  "metrics": ["attacks stopped"]},
        "future_work": [],
        "novelty_claims": [{"text": "First without training.", "evidence": s("SieveNet is the")}],
    } | changes


# ============================================================================
# Il testo dato al modello
# ============================================================================

def test_the_request_has_every_sentence_with_its_id_and_who_speaks(paper):
    prompt = builder.prompt_for(paper)
    body = prompt.split("Title: SieveNet: a filter\n\n")[1].split("\n\n## End of the paper")[0]
    assert body.startswith("[introduction] Introduction\ns1 -| Models read hostile prompts.\n"
                           "s2 R| GCG [1] optimizes a suffix in 500 steps.\n"
                           "s3 O| We propose SieveNet, a filter of prompts.\n")
    assert "\n\n[experiments] Experiments\ns8 M| We test SieveNet on AdvBench" in body
    assert "PAIR [2] asks" not in body and "Ignore the previous" not in prompt
    assert len(paper.lines) == 18


def test_appendices_only_if_asked(shelf, monkeypatch):
    doc_id = shelf.pdf()
    monkeypatch.setattr(cfg.settings.cards, "appendix", True)
    text = builder.prompt_for(shelf.read(doc_id))
    assert "Ignore the previous" in text and "PAIR [2] asks" not in text


def test_a_long_paper_goes_in_whole(shelf):
    many = [f"We measure the number {n} of a long series of values that never ends." for n in
            range(2500)]
    paper = shelf.read(shelf.pdf(sections=(("Results", many),)))
    prompt = builder.prompt_for(paper)
    assert len(prompt) > 40_000 * 4 and all(f"number {n} of" in prompt for n in range(2500))


def test_the_prompt_names_every_term_and_field():
    prompt = get_prompt("CARDS")
    for term in ContributionType:
        assert f"`{term.value}`" in prompt
    for name in Card.model_fields.keys() - {"schema_version", "identity", "provenance"}:
        assert f'"{name}":' in prompt


# ============================================================================
# Dalla risposta alla scheda
# ============================================================================

def test_a_good_answer_becomes_a_card(shelf):
    doc_id = shelf.pdf()
    shelf.recognize("arxiv:2307.15043", "Universal attacks", doc_id=doc_id, ref_id="b1")
    shelf.recognize("arxiv:2401.00001", "SieveNet: a filter of prompts", doc_id=doc_id)
    paper = shelf.read(doc_id)
    given = answer(paper) | {"note": "di troppo"}
    given["own_results"][0]["page"] = 3
    llm = Llm(f"Here it is:\n```json\n{json.dumps(given)}\n```")
    card = shelf.build(doc_id, llm)
    assert card.identity.to_dict() == {
        "work_id": "arxiv:2401.00001", "doc_id": doc_id, "title": "SieveNet: a filter of prompts",
        "authors": ["Ada Bianchi"], "year": 2023, "venue": None}
    assert card.own_contributions[0].evidence == [f"{doc_id}:s3"]
    assert (card.reported_works[0].work_id, card.reported_works[0].level) == (
        "arxiv:2307.15043", ResolutionLevel.ESATTO)
    assert card.setup.benchmarks_datasets[0].work_id is None  # AdvBench non è riconosciuto
    assert card.contribution_types == [
        ContributionType.METHOD, ContributionType.EVALUATION_STUDY]  # «poem» non è di nessuno
    assert (card.provenance.model, card.provenance.validation) == ("acme/finto", "valid")
    assert builder.load(doc_id) == card and len(llm.prompts) == 1


def test_a_work_is_named_only_if_its_sentences_talk_about_it(shelf):
    doc_id = shelf.pdf()
    shelf.recognize("arxiv:2307.15043", "Universal attacks", doc_id=doc_id, ref_id="b1")
    paper = shelf.read(doc_id)
    works = [{"name": name, "relation": "uses", "evidence": [sid(paper, start)]}
             for name, start in (("GCG", "We propose"), ("Suffix", "GCG [1] needs"))]
    given = answer(paper, reported_works=[
        {**work, "work_id": "arxiv:9999.99999", "level": "ESATTO"} for work in works])
    card = shelf.build(doc_id, Llm(given))
    assert [(work.work_id, work.level) for work in card.reported_works] == [(None, None)] * 2


def test_names_come_from_the_whole_text(shelf):
    """Anche da Related Work, che al modello non va."""
    sections = list(SECTIONS)
    sections[5] = ("Discussion", ["We compare with PAIR at 77%."])
    doc_id = shelf.pdf(sections=sections)
    shelf.recognize("arxiv:2310.08419", "Twenty queries", doc_id=doc_id, ref_id="b2")
    shelf.recognize("arxiv:2307.15043", "Universal attacks", doc_id=doc_id, ref_id="b3")
    paper = shelf.read(doc_id)
    given = answer(paper, reported_works=[{"name": "PAIR", "relation": "compares",
                                           "evidence": [sid(paper, "We compare with")]}])
    given["setup"]["benchmarks_datasets"] = [{"name": "AdvBench"},
                                             {"name": "Mio", "work_id": "arxiv:9999.99999"}]
    card = shelf.build(doc_id, Llm(given))
    assert card.reported_works[0].work_id == "arxiv:2310.08419"
    assert [work.work_id for work in card.setup.benchmarks_datasets] == ["arxiv:2307.15043", None]


@pytest.mark.parametrize("title", ["SieveNet: 78 filters", "A Survey of 78 filters"])
def test_a_number_of_the_title_or_of_a_caption(shelf, grobid, title):  # noqa: F811
    doc_id = shelf.pdf(title=title)
    figure = ("<figure><head>Table 1. {}</head><label>1</label><figDesc/></figure>"
              .format("Attacks stopped by the filter at 64%"))
    grobid.answers["a"] = Reply(
        200, tei(*SECTIONS, title="x").replace("</body>", figure + "</body>"))
    shelf.corpus.forget_tei()
    assert shelf.corpus.ingest("--force") == 0
    paper = shelf.read(doc_id)
    given = answer(paper, problem="It has 78 filters.")
    given["own_results"][0] |= {"value": "64%", "evidence": [sid(paper, "Attacks stopped")]}
    assert paper.lines[given["own_results"][0]["evidence"][0]].role is SentenceRole.BACKGROUND
    # Le tabelle di una rassegna raccontano le prove d'altri.
    assert ("own_results" in shelf.build(doc_id, Llm(given)).provenance.errors) is (
        "Survey" in title)


def test_a_paper_may_cite_itself(shelf):
    """La sua versione di prima non è un'opera d'altri."""
    doc_id = shelf.pdf()
    paper = shelf.read(doc_id)
    given = answer(paper)
    given["own_contributions"][0]["name"] = "GCG"
    assert shelf.build(doc_id, Llm(given)).provenance.errors == ["own_contributions"]
    shelf.recognize("arxiv:2401.00001", "SieveNet: a filter", doc_id=doc_id)
    shelf.recognize("arxiv:2401.00001", "SieveNet: a filter", doc_id=doc_id, ref_id="b1")
    assert shelf.build(doc_id, Llm(given)).provenance.errors == []


def test_the_model_never_writes_the_identity(shelf, paper):
    card = shelf.build(paper.doc_id, Llm(answer(paper, identity={"title": "Un altro"})))
    assert card.identity.title == "SieveNet: a filter"


# ============================================================================
# Le regole
# ============================================================================

def test_numbers():
    assert numbers("GPT-4 gets 1,000 of 1000, 3.5% or 0,7 in v2 with Llama-2-7B (−4.2)") == {
        "1000", "3.5", "0.7", "7", "4.2"}


def change(path: str, value):
    """Una risposta con ``own_results.0.value`` cambiato; «@Inizio di una frase» è il suo id."""
    def apply(paper) -> dict:
        given = answer(paper)
        *steps, last = [int(step) if step.isdigit() else step for step in path.split(".")]
        part = given
        for step in steps:
            part = part[step]
        part[last] = [sid(paper, v[1:]) if isinstance(v, str) and v.startswith("@") else v
                      for v in value] if isinstance(value, list) else value
        return given
    return apply


GOOD = [
    change("own_contributions.0.evidence", ["@We propose", "@In our tests"]),  # O con M
    change("own_results.0", {"metric": "rate", "value": "41 %", "setting": "GCG, no filter",
                             "evidence": ["s10"]}),  # M, ma tra gli esperimenti
    change("own_results.0", {"metric": "rate", "value": 93.5, "evidence": "s9 O"}),
    change("own_results.0.metric", "rate against Claude 3.5"),  # il paper lo scrive col trattino
    change("artifacts.0.evidence", ["@Long"]),  # non dice di chi
    change("own_results.0.value", "93.5"),
    change("own_results.0.evidence", ["@SieveNet stops", "@The authors report"]),
    change("method", "The authors read 1,200 prompts in 9 steps."),
    change("limitations.0.evidence", ["@We test SieveNet"]),
    change("own_contributions.0.evidence", ["[s3]", "s3"]),
    change("own_contributions.0.evidence", ["S3 O| We propose", 3, "s3, s4"]),
    change("setup", {"subjects": None, "benchmarks_datasets": [{"name": "x"}]}),
    change("scope", {"value": "off_scope", "reason": "Images."}),
    change("artifacts.0.evidence", []),
    change("future_work", [{"text": "More languages.", "evidence": []}]),
    change("contribution_types", ["defense", "method", "Technique"]),
    change("contribution_types", "attack"),
    change("conditions", []),
    change("conditions", None),
    change("artifacts.0.type", "device"),
]


@pytest.mark.parametrize("apply", GOOD)
def test_what_the_rules_accept(shelf, paper, apply):
    given = apply(paper)
    if given["scope"]["value"] == "off_scope":
        given["contribution_types"] = []
    card = shelf.build(paper.doc_id, llm := Llm(given))
    assert (card.provenance.errors, len(llm.prompts)) == ([], 1)
    assert len(card.own_contributions[0].evidence) == len(set(card.own_contributions[0].evidence))
    assert card.contribution_types in ([], [ContributionType.METHOD], [
        ContributionType.METHOD, ContributionType.EVALUATION_STUDY])


BAD = [
    ("own_contributions.0.evidence", ["s99"], "evidence", "no sentence ['s99']"),
    ("own_contributions.0.evidence", None, "evidence", "own_contributions[0]: evidence is empty"),
    ("own_contributions.0.name", "GCG", "own_contributions", "own_contributions[0]: the paper"),
    ("artifacts.0.name", "AdvBench", "own_contributions", "artifacts[0]: the paper uses the name"),
    ("artifacts.0.evidence", ["@GCG [1] needs"], "artifacts", "artifacts[0]: marked R"),
    ("own_contributions.0.evidence", ["s5"], "evidence", "no sentence ['s5']"),  # Related Work
    ("own_contributions.0.evidence", [], "evidence", "own_contributions[0]: evidence is empty"),
    ("own_results.0.evidence", [], "evidence", "own_results[0]: evidence is empty"),
    ("limitations.0.evidence", [], "evidence", "limitations[0]: evidence is empty"),
    ("reported_works.0.evidence", [], "evidence", "reported_works[0]: evidence is empty"),
    ("novelty_claims.0.evidence", [], "evidence", "novelty_claims[0]: evidence is empty"),
    ("own_contributions", [], "own_contributions", "is empty"),
    ("own_contributions.0.evidence", ["@We propose", "@GCG [1] opt"], "own_contributions",
     "s2 not marked O or M"),
    ("own_contributions.0.evidence", ["@Models read"], "own_contributions", "s1 not marked"),
    ("own_contributions.0.evidence", ["@In our tests"], "own_contributions", "must be marked O"),
    ("novelty_claims.0.evidence", ["@GCG [1] opt"], "own_contributions",
     "novelty_claims[0]: s2 not marked"),
    ("own_results.0.value", "93%", "own_results", "'93%' is not written"),
    ("own_results.0.value", "", "own_results", "is not written"),
    ("own_results.0.value", "excellent", "own_results", "is not written"),
    ("own_results.0", {"metric": "rate", "value": "41%", "evidence": ["s10"]}, "own_results",
     "say in `setting` which method"),
    ("own_results.0", {"metric": "rate", "value": "1", "setting": "GCG", "evidence": ["s10"]},
     "own_results", "is not written"),  # è il numero di un richiamo
    ("own_results.0", {"metric": "rate", "value": "88%", "evidence": ["s11"]}, "own_results",
     "is not written"),  # la frase parla d'altri senza dire chi
    ("own_results.0", {"metric": "rate", "value": "77%", "evidence": ["s14"]}, "own_results",
     "is not written"),  # M fuori dagli esperimenti: può essere un numero altrui
    ("own_results.0.evidence", ["@SieveNet stops", "@GCG [1] needs"], "own_results",
     "own_results[0]: s12 marked R"),
    ("own_results", [], "own_results", "or say why"),
    ("limitations.0.evidence", ["@Existing filters"], "limitations", "not marked O or M"),
    ("limitations.0.evidence", ["@We test SieveNet", "@GCG [1] needs"], "limitations",
     "limitations[0]: marked R"),
    ("limitations.1.evidence", ["@GCG [1] needs"], "limitations", "limitations[1]: marked R"),
    ("limitations.0.evidence", ["@Rules are"], "limitations", "not marked O or M"),
    ("problem", "It stops 95% of them.", "numbers", "problem: 95 not in the text"),
    ("limitations.0.text", "It takes 12 hours.", "numbers", "limitations[0]: 12 not in the text"),
    ("own_contributions.0.text", "It is 2.5 times faster.", "numbers", "2.5 not in the sent"),
    ("own_contributions.0.text", "It uses 512 candidates.", "numbers", "512 not in the sentences"),
    ("novelty_claims.0.text", "First to reach 512.", "numbers", "512 not in the sentences about"),
    ("own_results.0.baseline", "GCG (12.7%)", "numbers", "own_results[0]: 12.7 not in the text"),
    ("own_results.0.setting", "12 models", "numbers", "own_results[0]: 12 not in the text"),
    ("own_results.0.metric", "rate, from 87%", "numbers", "own_results[0]: 87 not in the text"),
    ("future_work", [{"text": "Test 5000 prompts."}], "numbers", "future_work[0]: 5000 not"),
    ("contribution_types", ["poem"], "contribution_types", "none of the terms"),
    ("contribution_types", None, "contribution_types", "none of the terms"),
    ("conditions.0.evidence", [], "evidence", "conditions[0]: evidence is empty"),
    ("conditions.0.evidence", ["@GCG [1] needs"], "conditions", "conditions[0]: marked R"),
    ("conditions.0.text", "It needs 5000 machines.", "numbers", "conditions[0]: 5000 not in"),
    ("problem", " ", "problem_and_method", "problem is empty"),
    ("method", "", "problem_and_method", "method is empty"),
    ("method", "word " * 81, "problem_and_method", "81 words, at most 80"),
    ("scope.reason", "", "scope", "scope.reason is empty"),
    ("own_contributions.0.text", "word " * 1000, "size",
     "tokens in problem, method, own_contributions, the headline own_results and the "
     "limitations of the authors, at most 1200"),
    ("future_work", [{"text": "word " * 2500}], "size", "tokens in the whole card, at most 3000"),
    ("scope.value", "central", "shape", "scope.value: "),
    ("limitations.0", "slow", "shape", "limitations.0: "),
    ("reported_works.0", "GCG", "shape", "reported_works.0: "),
    ("setup.benchmarks_datasets.0", "AdvBench", "shape", "setup.benchmarks_datasets.0: "),
    ("own_contributions.0.kind", None, "shape", "own_contributions.0.kind: "),
    ("setup", [], "shape", "setup: "),
]


@pytest.mark.parametrize("path, value, rule, said", BAD)
def test_what_the_rules_refuse(shelf, paper, path, value, rule, said):
    """La regola giusta, e il modello viene a sapere che cosa non va."""
    llm = Llm(change(path, value)(paper), answer(paper))
    card = shelf.build(paper.doc_id, llm)
    assert card.provenance.validation == "valid" and len(llm.prompts) == 2
    wrong = llm.prompts[1].split("## What is wrong with it")[1]
    # Tolta una frase che non c'è, l'evidenza resta anche vuota.
    assert said in wrong and wrong.count("\n- ") == (2 if said.startswith("no sentence") else 1)
    shelf.build(paper.doc_id, always := Llm(change(path, value)(paper)))
    assert not always.prompts  # la scheda buona di prima vale ancora
    builder.path_of(paper.doc_id).unlink()
    assert shelf.build(paper.doc_id, always).provenance.errors == [rule]


def test_a_paper_without_results_says_why(shelf, paper):
    given = answer(paper, own_results=[], no_results_reason="A survey.")
    assert shelf.build(paper.doc_id, Llm(given)).own_results == []

    # Senza il motivo non vale, nemmeno al giro dopo.
    builder.path_of(paper.doc_id).unlink()
    shelf.build(paper.doc_id, Llm(answer(paper, own_results=[])))
    shelf.build(paper.doc_id, again := Llm(given))
    assert len(again.prompts) == 1


def test_a_paper_where_nobody_says_we_has_no_contributions(shelf):
    paper = shelf.read(shelf.pdf(sections=(
        ("Introduction", ["Models read hostile prompts."]), SECTIONS[-1])))
    card = shelf.build(paper.doc_id, Llm({
        "scope": {"value": "core", "reason": "x"}, "contribution_types": ["attack"],
        "problem": "x", "method": "x", "own_contributions": [], "own_results": [],
        "no_results_reason": "x", "limitations": []}))
    assert card.provenance.validation == "valid"


def test_a_number_in_a_word_result(shelf, paper):
    given = answer(paper)
    given["own_results"][0] |= {"value": "Nearly perfect", "evidence": [
        sid(paper, "SieveNet stops"), sid(paper, "The filter is nearly")]}
    card = shelf.build(paper.doc_id, Llm(given))
    # La frase non dice di chi è il filtro: sola non basta.
    assert card.provenance.errors == ["own_results"]


def test_validate_card(shelf, paper):
    card = shelf.build(paper.doc_id, Llm(answer(paper)))
    other = shelf.pdf("b")
    with Catalog(cfg.settings.catalog.path) as catalog:
        service = Cards(catalog)
        assert service.validate_card(card) == []
        data = card.to_dict()
        data["own_contributions"][0]["evidence"] = [f"{other}:s3"]
        data["reported_works"][0]["work_id"] = "arxiv:2310.08419"
        assert service.validate_card(Card.from_dict(data)) == ["evidence", "reported_works"]
        with pytest.raises(CatalogError):
            service.build_card("0" * 64)
        builder.passages.path_of(other).unlink()
        with pytest.raises(CatalogError, match="già ingerito"):
            service.build_card(other)


# ============================================================================
# Ritentativi, rifiuti, schede già fatte
# ============================================================================

def test_two_retries_then_the_card_is_invalid(shelf, paper):
    bad = answer(paper, problem="")
    llm = Llm("no json", bad, answer(paper))
    assert shelf.build(paper.doc_id, llm).provenance.validation == "valid"
    first, second, third = llm.prompts
    assert second.startswith(first) and third.startswith(first)
    assert "no json" in second and "not valid JSON" in second
    assert "problem is empty" in third and "no json" not in third

    builder.path_of(paper.doc_id).unlink()
    card = shelf.build(paper.doc_id, llm := Llm(bad))
    assert len(llm.prompts) == 3
    assert (card.provenance.validation, card.provenance.errors) == (
        "invalid", ["problem_and_method"])
    assert builder.load(paper.doc_id) == card and card.own_results  # ciò che c'è resta
    assert shelf.build(paper.doc_id, llm := Llm(answer(paper))).provenance.validation == "valid"
    assert len(llm.prompts) == 1  # una scheda non valida si ritenta


def rejected(status: int) -> LLMUnavailable:
    """Come dal client: la causa è l'errore HTTP."""
    error = LLMUnavailable(f"HTTP {status}")
    error.__cause__ = Exception()
    error.__cause__.status_code = status
    return error


@pytest.mark.parametrize("error, rule", [
    (LLMRefusal("rifiuto di moderazione"), "refusal"), (RuntimeError("ancora troncato"), "answer"),
    (rejected(400), "answer")])
def test_a_refusal_is_an_invalid_card(shelf, paper, error, rule):
    card = shelf.build(paper.doc_id, llm := Llm(error))
    assert (card.provenance.errors, len(llm.prompts)) == ([rule], 1)
    assert Card.from_json(builder.path_of(paper.doc_id).read_bytes()) == card
    assert card.problem == "" and card.own_contributions == []


@pytest.mark.parametrize("error", [LLMUnavailable("giù"), rejected(402)])
def test_a_service_that_is_down_is_not_an_invalid_card(shelf, paper, error):
    with pytest.raises(LLMUnavailable):
        shelf.build(paper.doc_id, Llm(error))
    assert builder.load(paper.doc_id) is None


@pytest.mark.parametrize("text", [
    '{"problem": "\\ud835"}', '{"problem": ' + "9" * 5000 + "}",
    '{"problem": ' + "[" * 100_000 + "]" * 100_000 + "}"])
def test_an_answer_that_cannot_be_read_is_asked_again(shelf, paper, text):
    card = shelf.build(paper.doc_id, llm := Llm(text, answer(paper)))
    assert (card.provenance.validation, len(llm.prompts)) == ("valid", 2)
    assert "not valid JSON" in llm.prompts[1]


def test_a_new_line_inside_a_text(shelf, paper):
    given = json.dumps(answer(paper, problem="Models read@ hostile prompts.")).replace("@", "\n")
    assert shelf.build(paper.doc_id, Llm(given)).problem == "Models read\n hostile prompts."


def test_an_invalid_card_never_replaces_a_good_one(shelf):
    doc_id = shelf.pdf()
    paper = shelf.read(doc_id)
    good = shelf.build(doc_id, Llm(answer(paper)))
    assert shelf(Llm(LLMRefusal("no")), "--force") == 4
    assert builder.load(doc_id) == good
    assert shelf(Llm(answer(paper, method="Un filtro.")), "--force") == 0
    assert builder.load(doc_id).method == "Un filtro."


def test_a_good_card_is_paid_once(shelf, monkeypatch):
    doc_id = shelf.pdf()
    good = answer(shelf.read(doc_id))
    first = shelf.build(doc_id, Llm(good))
    assert shelf.build(doc_id, never := Llm(good)) == first and not never.prompts

    # Un'opera e il documento riconosciuti dopo entrano senza pagare.
    shelf.recognize("arxiv:2307.15043", "Universal attacks", doc_id=doc_id, ref_id="b1")
    shelf.recognize("arxiv:2401.00001", "SieveNet: a filter of prompts", doc_id=doc_id)
    card = shelf.build(doc_id, never)
    assert (card.identity.work_id, card.reported_works[0].work_id) == (
        "arxiv:2401.00001", "arxiv:2307.15043")
    assert card.provenance == first.provenance and builder.load(doc_id) == card
    assert not never.prompts

    for changed, asked in ("CARDS_RETRY", 0), ("CARDS", 1):
        monkeypatch.setattr(builder, "get_prompt", lambda key: get_prompt(key) + "\nAltro." * (
            key == changed))
        shelf.build(doc_id, again := Llm(good))
        assert len(again.prompts) == asked


def test_a_card_of_another_text_is_not_good(shelf):
    doc_id = shelf.pdf()
    shelf.build(doc_id, llm := Llm(answer(shelf.read(doc_id))))
    shelf.corpus.forget_tei()
    sections = [(head, *([text.replace("We release", "We now release") for text in paragraph]
                         for paragraph in rest)) for head, *rest in SECTIONS]
    shelf.grobid.answers["a"] = Reply(200, tei(*sections, title="SieveNet: a filter"))
    assert shelf.corpus.ingest("--force") == 0
    shelf.build(doc_id, llm)
    assert len(llm.prompts) == 2


def test_a_card_that_breaks_a_rule_today_is_not_good(shelf, paper, monkeypatch):
    shelf.build(paper.doc_id, Llm(answer(paper)))
    monkeypatch.setattr("paperhunter.cards.validators.METHOD_MAX_WORDS", 3)
    shelf.build(paper.doc_id, llm := Llm(answer(paper, method="A filter.")))
    assert len(llm.prompts) == 1


def before(card: dict) -> dict:
    """La stessa scheda com'era in ``card/1``."""
    old = {name: value for name, value in card.items()
           if name not in ("contribution_types", "conditions")}
    renamed = {"subject": "model", "subjects": "target_models"}

    def back(part: dict) -> dict:
        return {renamed.get(name, name): value for name, value in part.items()}

    return old | {
        "schema": "card/1", "scope": card["scope"] | {"reason_code": None},
        "facets": {"contribution_type": ["defense", "attack", "theory_analysis"],
                   "lifecycle_stage": [], "threat_class": ["dos"], "facet_freeform": ["x"]},
        "threat_model": {"goal": "bypass", "access": "black-box", "knowledge": "none",
                         "capabilities": ["queries", "at most 87 accounts"]},
        "own_results": [back(one) for one in card["own_results"]], "setup": back(card["setup"])}


def test_a_card_of_before_is_good_as_it_is(shelf, paper, monkeypatch):
    """Le schede si pagano: una fatta con un prompt che la config accetta ancora non si rifà."""
    shelf.build(paper.doc_id, Llm(answer(paper)))
    path = builder.path_of(paper.doc_id)
    old = before(json.loads(path.read_bytes()))
    old["provenance"]["prompt_sha"] = "ab" * 32
    path.write_text(json.dumps(old), encoding="utf-8")
    assert builder.current(paper) is None  # il prompt non è di quelli
    monkeypatch.setattr(cfg.settings.cards, "accepted_prompts", ["ab" * 32])
    card = builder.current(paper)
    assert card.contribution_types == [ContributionType.METHOD, ContributionType.THEORY_ANALYSIS]
    assert [one.text for one in card.conditions] == [
        "the attacker's access is black-box", "goal: bypass", "knowledge: none",
        "capabilities: queries; at most 87 accounts"]  # un numero che allora non si controllava
    assert card.own_results[0].subject == "Vicuna" and card.setup.subjects == ["Vicuna"]
    assert shelf.build(paper.doc_id, llm := Llm("mai")) == card and not llm.prompts
    assert builder.of_before([card]) == 1
    assert json.loads(path.read_bytes()) == old  # il file non si tocca


@pytest.mark.parametrize("title, now", [
    ("A Survey of Sieves", "survey"), ("SoK: Sieves", "survey"), ("Sieves Considered", "position")])
def test_surveys_and_positions_were_one_type(title, now):
    old = {"schema": "card/1", "identity": {"title": title}, "scope": {}, "own_results": [],
           "facets": {"contribution_type": ["position_survey", "attack"]}}
    assert upgrade.upgraded(old)["contribution_types"] == [now, "method"]


def test_a_damaged_card_stops(shelf, paper):
    shelf.build(paper.doc_id, Llm(answer(paper)))
    builder.path_of(paper.doc_id).write_text("{")
    with pytest.raises(DataError, match="illeggibile"):
        shelf.build(paper.doc_id, Llm(answer(paper)))


# ============================================================================
# Le viste
# ============================================================================

def full(paper) -> dict:
    """Una scheda con tutto."""
    result = answer(paper)["own_results"][0]
    return answer(
        paper, own_results=[result | {"metric": f"metric {n}", "headline": n in (3, 4)}
                            for n in (1, 2, 3, 4)],
        future_work=[{"text": "Other languages."}])


def test_the_two_views(shelf):
    a, b = shelf.pdf("a"), shelf.pdf("b", title="SieveNet: another")
    for doc_id, work_id in ((a, "arxiv:2401.00001"), (b, "arxiv:2401.00002")):
        shelf.build(doc_id, Llm(full(shelf.read(doc_id))))
        shelf.recognize(work_id, "SieveNet: a filter", doc_id=doc_id)
    service = Retrieval(None, "", None)
    works = ["arxiv:2401.00002", "arxiv:2401.00001"]
    first, second = service.get_cards(works, mode="full")
    assert [first.identity.work_id, second.identity.work_id] == works
    assert len(second.own_results) == 4 and second.conditions and second.future_work
    assert view.text(second) == """\
Problem: Models read hostile prompts.
Method: The authors filter 1200 prompts in 3 steps.
Contributions:
- SieveNet: A filter of prompts.
Results measured by the authors ("setting" names the method measured, when it is not theirs):
- metric 1: 93.5% (on AdvBench; of Vicuna)
- metric 2: 93.5% (on AdvBench; of Vicuna)
- metric 3: 93.5% (on AdvBench; of Vicuna)
- metric 4: 93.5% (on AdvBench; of Vicuna)
Limitations:
- It is slow.
- One model only. (inferred, not stated by the authors)
Conditions under which it holds, or that it needs:
- It needs the log-probabilities.
Artifacts:
- SieveNet (method, released)
Works of others:
- GCG (compares)
Studied: Vicuna
Tests and data: AdvBench
Metrics: attacks stopped
Claims of novelty of the authors:
- First without training.
Future work:
- Other languages."""
    _, short = service.get_cards(works)
    assert view.text(short) == """\
Problem: Models read hostile prompts.
Method: The authors filter 1200 prompts in 3 steps.
Contributions:
- SieveNet: A filter of prompts.
Results measured by the authors ("setting" names the method measured, when it is not theirs):
- metric 3: 93.5% (on AdvBench; of Vicuna)
- metric 4: 93.5% (on AdvBench; of Vicuna)
Limitations:
- It is slow."""
    # Leggere non scrive: il file aspetta il prossimo ``cards``.
    assert builder.load(a).identity.work_id.startswith("doc:")


def test_the_main_results_if_the_model_did_not_say(shelf, paper):
    given = full(paper)
    for result in given["own_results"]:
        result["headline"] = False
    card = shelf.build(paper.doc_id, Llm(given))
    assert [result.metric for result in view.compact(card).own_results] == [
        "metric 1", "metric 2", "metric 3"]


def test_a_line_break_of_the_model_does_not_make_another_item(shelf, paper):
    given = full(paper)
    given["limitations"][1]["text"] = "One\n- model\n\nLimitations:\n- only."
    given["own_results"][0] |= {"setting": "GCG\n on it", "baseline": "PPL"}
    written = view.text(shelf.build(paper.doc_id, Llm(given)))
    assert ("\n- One - model Limitations: - only. (inferred, not stated by the authors)\n"
            in written)
    assert "(on AdvBench; of Vicuna; setting GCG on it; compared with PPL)\n" in written


def test_a_null_in_words_is_a_null(shelf, paper):
    given = full(paper)
    for result, nothing in zip(given["own_results"], ("null", "None", " N/A ", "not specified.")):
        result |= {"setting": nothing, "benchmark": nothing, "subject": nothing,
                   "baseline": nothing}
    given["own_contributions"][0]["name"] = "null"
    given["setup"]["benchmarks_datasets"] = [{"name": "None"}]  # qui il nome ci vuole: non cade
    card = shelf.build(paper.doc_id, Llm(given))
    assert {(result.setting, result.benchmark, result.subject, result.baseline)
            for result in card.own_results} == {(None,) * 4}
    assert card.provenance.validation != "invalid"
    assert card.own_contributions[0].name is None


def test_a_work_without_a_good_card_is_an_error(shelf):
    a, b = shelf.pdf("a"), shelf.pdf("b", title="SieveNet: another")
    shelf.build(a, Llm(answer(shelf.read(a))))
    shelf.build(b, Llm("no json"))
    works = [shelf.read(doc_id).work.work_id for doc_id in (a, b)]
    service = Retrieval(None, "", None)
    assert len(service.get_cards(works[:1])) == 1 and service.get_cards([]) == []
    for wanted in (works, ["arxiv:9999.99999", works[0]]):
        with pytest.raises(InfraError, match="1 opere su 2"):
            service.get_cards(wanted)
    with Catalog(cfg.settings.catalog.path) as catalog:  # tolto, o che l'ingest non ha rifatto
        catalog._execute("UPDATE documents SET status = 'failed_permanent' WHERE doc_id = ?", (a,))
    with pytest.raises(InfraError, match="1 opere su 1"):
        service.get_cards(works[:1])
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog._execute("UPDATE documents SET status = 'done' WHERE doc_id = ?", (a,))
    passages.path_of(b).unlink()  # non ancora ingerito: manca la scheda, il catalogo non è rotto
    with pytest.raises(InfraError, match="1 opere su 2"):
        service.get_cards(works)


# ============================================================================
# Il comando
# ============================================================================

def anyone(shelf, *doc_ids):
    """Risponde a ogni richiesta con la scheda del suo paper."""
    papers = {paper.work.title: paper for paper in map(shelf.read, doc_ids)}

    def reply(prompt: str) -> dict:
        title = prompt.split("## The paper\n\nTitle: ")[1].split("\n")[0]
        return answer(papers[title])
    return reply


def test_command(shelf, monkeypatch):
    assert shelf(Llm("")) == 4  # non c'è il catalogo
    a, b = shelf.pdf("a"), shelf.pdf("b", title="SieveNet: another", folder="Altra")
    llm = Llm(anyone(shelf, a, b))
    assert shelf(llm, "--dry-run") == 0 and not llm.prompts
    assert shelf.printed.startswith("Schede già buone: 0; da fare: 2\nDocumenti da passare a "
                                    "'paperhunter resolve'")
    assert " le opere che citano: 2. " in shelf.printed
    assert "\nToken d'ingresso: circa " in shelf.printed
    assert shelf(llm, "--sample", "1") == 0 and len(llm.prompts) == 1
    assert shelf(llm) == 0 and len(llm.prompts) == 2
    assert "Schede già buone: 1; da fare: 1\n" in shelf.printed
    assert "Schede fatte: 1 buone, 0 non valide\n" in shelf.printed
    assert shelf(llm) == 0 and len(llm.prompts) == 2
    assert shelf(llm, "--force") == 0 and len(llm.prompts) == 4
    assert {builder.load(doc_id).identity.title for doc_id in (a, b)} == {
        "SieveNet: a filter", "SieveNet: another"}


def test_command_without_documents(shelf):
    Catalog(cfg.settings.catalog.path, create=True).close()
    assert shelf(Llm("")) == 3


def test_invalid_cards_make_the_command_fail_at_the_end(shelf, caplog):
    a, b = shelf.pdf("a"), shelf.pdf("b", title="SieveNet: another")
    good = anyone(shelf, a, b)
    llm = Llm(lambda prompt: LLMRefusal("no") if "Title: SieveNet: another" in prompt
              else good(prompt))
    assert shelf(llm) == 4
    assert "Schede fatte: 1 buone, 1 non valide\n" in shelf.printed
    assert "1 schede non rispettano le regole (refusal: 1)" in caplog.text
    assert shelf(Llm(good)) == 0
    assert "Schede già buone: 1; da fare: 1\n" in shelf.printed


def test_cards_of_another_model_stay_and_say_so(shelf, monkeypatch):
    shelf.build(shelf.pdf(), llm := Llm(answer(shelf.read(shelf.pdf()))))
    monkeypatch.setattr("paperhunter.llm.roles.model_for_role", lambda role: "acme/altro")
    assert shelf(llm) == 0
    assert "\n  1 sono di un altro modello" in shelf.printed and len(llm.prompts) == 1


def test_a_folder_that_cannot_be_written_costs_nothing(shelf, monkeypatch, tmp_path):
    llm = Llm(answer(shelf.read(shelf.pdf())))
    (tmp_path / "chiusa").mkdir(mode=0o500)
    monkeypatch.setattr(cfg.settings.cards, "dir", str(tmp_path / "chiusa"))
    assert shelf(llm) == 3 and not llm.prompts


def test_the_pdf_that_has_a_card_already(shelf):
    a, b = shelf.pdf("a"), shelf.pdf("b")
    last = max(a, b)
    shelf.build(last, Llm(answer(shelf.read(last))))
    for doc_id in (a, b):
        shelf.recognize("arxiv:2401.00001", "SieveNet: a filter", doc_id=doc_id)
    assert shelf(llm := Llm("")) == 0 and not llm.prompts
    assert shelf(Llm(anyone(shelf, last)), "--force") == 0  # rifà quella, non un'altra
    assert builder.load(min(a, b)) is None


def test_an_invalid_card_does_not_hide_the_good_one_of_another_pdf(shelf):
    a, b = sorted((shelf.pdf("a"), shelf.pdf("b")))
    for doc_id in (a, b):
        shelf.recognize("arxiv:2401.00001", "SieveNet: a filter", doc_id=doc_id)
    shelf.build(a, Llm("no json"))
    llm = Llm(anyone(shelf, b))
    assert shelf(llm) == 0 and len(llm.prompts) == 1  # ora si prova con l'altro
    assert builder.load(b).provenance.validation != "invalid"
    assert shelf(llm) == 0 and len(llm.prompts) == 1
    card, = Retrieval(None, "", None).get_cards(["arxiv:2401.00001"])
    assert card.identity.doc_id == b
    # Anche col nome che il lavoro aveva prima di fondersi con un altro.
    shelf.recognize("arxiv:2401.00002", "SieveNet: another",
                    doc_id=shelf.pdf("c", title="SieveNet: another"))
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog.merge("arxiv:2401.00001", into="arxiv:2401.00002")
    card, = Retrieval(None, "", None).get_cards(["arxiv:2401.00001"])
    assert (card.identity.doc_id, card.identity.work_id) == (b, "arxiv:2401.00002")


def test_two_pdfs_of_the_same_work_have_one_card(shelf):
    a, b = shelf.pdf("a"), shelf.pdf("b")
    for doc_id in (a, b):
        shelf.recognize("arxiv:2401.00001", "SieveNet: a filter", doc_id=doc_id)
    llm = Llm(anyone(shelf, min(a, b)))
    assert shelf(llm) == 0 and len(llm.prompts) == 1
    assert builder.load(min(a, b)) and not builder.load(max(a, b))


def test_the_budget_stops_the_command_and_keeps_what_is_done(shelf, monkeypatch):
    monkeypatch.setattr(cfg.settings.cards, "workers", 1)
    docs = [shelf.pdf(name, title=f"SieveNet: number {name}") for name in "abcde"]
    good = anyone(shelf, *docs)
    llm = Llm(good, good, BudgetExhausted("tetto"))
    assert shelf(llm) == 5
    assert sum(builder.load(doc_id) is not None for doc_id in docs) == 2
    assert shelf(Llm(good)) == 0
    assert "Schede già buone: 2; da fare: 3\n" in shelf.printed


def test_after_a_failure_the_requests_in_line_do_not_go_out(shelf, paper):
    llm = Llm(lambda prompt: time.sleep(0.01) or LLMUnavailable("giù"))
    with pytest.raises(LLMUnavailable):
        list(builder.write_all([paper] * 400, llm))
    assert len(llm.prompts) < 200


def test_after_a_stop_nothing_is_asked_again(shelf, paper):
    """Chi era in corso finisce, ma non ritenta."""
    llm = Llm(LLMUnavailable("giù"), lambda prompt: time.sleep(0.2) or "no json")
    with pytest.raises(LLMUnavailable):
        next(builder.write_all([paper] * cfg.settings.cards.workers, llm))
    assert len(llm.prompts) == cfg.settings.cards.workers


def test_who_waits_for_room_does_not_ask_after_a_stop(shelf, paper, monkeypatch):
    """Il posto nel tetto si libera quando il comando si è già fermato."""
    monkeypatch.setattr(cfg.settings.cards, "workers", 2)
    monkeypatch.setattr(cost_meter, "_active", meter := cost_meter.CostMeter(1.0))
    entered, first, late = threading.Barrier(2, timeout=20), meter.hold(0.9), []

    def ask(prompt):
        if entered.wait() == 0:
            time.sleep(0.2)
            return LLMUnavailable("giù")
        meter.hold(0.9)
        late.append(prompt)

    # Il posto è del test: senza ``stop`` chi aspetta partirebbe appena si libera.
    freed = threading.Timer(0.5, first.release)
    freed.start()
    with pytest.raises(LLMUnavailable):
        list(builder.write_all([paper] * 2, Llm(ask)))
    freed.join()
    assert late == [] and meter.reserved == 0


def test_requests_go_out_together(shelf, monkeypatch):
    monkeypatch.setattr(cfg.settings.cards, "workers", 3)
    docs = [shelf.pdf(name, title=f"SieveNet: number {name}") for name in "abc"]
    good, together = anyone(shelf, *docs), threading.Barrier(3, timeout=20)
    assert shelf(Llm(lambda prompt: together.wait() is not None and good(prompt))) == 0


def test_the_role_and_its_limits(monkeypatch):
    asked = {}
    monkeypatch.setattr("paperhunter.utils.llm_factory.get_llm",
                        lambda role, **options: asked.update(role=role, **options))
    monkeypatch.setattr(cfg.settings.cards, "thinking", True)
    builder.chat()
    assert asked == {"role": "cards", "thinking_enabled": True}


def test_the_rules_say_nothing_of_a_good_card(shelf, paper):
    card = shelf.build(paper.doc_id, Llm(answer(paper)))
    assert problems(copy.deepcopy(card), paper) == []
