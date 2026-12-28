"""La metodologia, coi numeri che vengono dai dati, e le survey correlate."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest

from paperhunter import config as cfg
from paperhunter.agents import assembler_agent
from paperhunter.agents.state import (
    SectionDraft,
    SectionStatus,
    VerificationDetail,
    VerificationResult,
)
from paperhunter.cards import builder
from paperhunter.catalog import acquisition
from paperhunter.catalog.acquisition import SearchRecord, SearchSession
from paperhunter.catalog.store import Catalog
from paperhunter.resolve import identity
from paperhunter.resolve.records import Record
from paperhunter.runs.checkpoints import runs_base
from paperhunter.structure import methodology, outline
from paperhunter.structure.methodology import Fact
from tests.index_fakes import sha
from tests.test_context import in_two, survey, work  # noqa: F401
from tests.test_corpus_map import world  # noqa: F401
from tests.test_index import index, model  # noqa: F401
from tests.test_ingest import corpus, grobid  # noqa: F401

WORKS = [f"arxiv:2301.0000{number}" for number in range(10)]


def searched(world, name, started, *records: SearchRecord, **fields) -> None:  # noqa: F811
    with Catalog(cfg.settings.catalog.path) as catalog:
        acquisition.record_session(catalog, SearchSession(
            session_id=name, origin="checkpoint", started_at=started, output_dir="x",
            keywords="k", criteria="c", max_results=9, screening_model="m/screen",
            records=records, **fields), "x")
        catalog._execute("UPDATE search_sessions SET in_corpus = ? WHERE session_id = ?",
                         (int(name != "trial"), name))


def outlined(world, *papers: str, map_sha: str = "", made_by: str = "model") -> list:  # noqa: F811
    """L'outline di questi paper, com'è dopo ``complete``."""
    path = world.folder / "outline.json"
    path.write_text(json.dumps({
        "schema": "outline/1", "made_by": made_by, "map_sha": map_sha or world.found().input_sha,
        "sections": [{"title": "Attacks", "description": "D.", "units": [
            {"title": "One", "description": "D.", "topics": [], "papers": list(papers),
             "also": []}]}]}))
    return methodology.complete(outline.read(path), world.folder)


@pytest.fixture
def ten(world):  # noqa: F811
    """Dieci lavori: 5 per l'outline, uno senza posto, e quattro fuori, ognuno per un motivo. Il
    primo ha due PDF e due versioni; un dodicesimo PDF è escluso. Due ricerche vere, una di prova
    e una lista."""
    world.papers("cccccc" + "oc" + "cc" + "cc")
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog._execute("UPDATE documents SET work_id = ? WHERE doc_id = ?",
                         (WORKS[0], world.docs[10]))
        catalog._execute("UPDATE documents SET status = 'excluded' WHERE doc_id = ?",
                         (world.docs[11],))
        title, authors = "Paper 0", ("Ada Bianchi",)
        with catalog.transaction():
            identity.put(catalog, WORKS[0], (
                Record("dblp", "2026-01-01", "conf/x/Bianchi21", title, authors, 2021, "X",
                       "conference"),
                Record("arxiv", "2026-01-01", "2301.00000", title, authors, 2023, None, "preprint",
                       arxiv_id="2301.00000", published="2023-01-01")), "1")
        catalog.add_category(world.docs[7], "Related Surveys", source="manual", reason="a mano")
        catalog._execute("UPDATE documents SET status = 'pending' WHERE doc_id = ?",
                         (world.docs[8],))
        catalog._execute("UPDATE documents SET work_id = ? WHERE doc_id = ?",
                         (f"doc:{world.docs[9][:16]}", world.docs[9]))
        acquisition.add_event(catalog, "manual", world.docs[5], reason="serve")

    def found(number: int, download: str = "downloaded") -> SearchRecord:
        return SearchRecord(f"Paper {number}", "relevant", download, doc_id=world.docs[number])

    searched(world, "one", "2026-03-02T10:00:00", *map(found, range(4)),
             SearchRecord("Bees", "not_relevant"), sources=("ArXiv", "Hugging Face"))
    searched(world, "two", "2026-05-09T10:00:00", found(4, "failed"),
             SearchRecord("paper 0", "relevant", "duplicate"), sources=("ArXiv",))
    searched(world, "trial", "2025-01-01T10:00:00", SearchRecord("Wasps", "relevant"),
             sources=("Bing",))
    searched(world, "list", "2026-06-01T10:00:00", found(6), kind="snowball")
    assert world.map() == 0
    return world


def test_the_whole_story(ten):
    made = outlined(ten, *WORKS[:5])
    assert made.sections["methodology"].marked == """### Collection

We ran 2 searches between March 2026 and May 2026. Sources: ArXiv and Hugging Face. This gave 7 \
results, with 6 distinct titles. A language model (m/screen) read titles and abstracts, and judged \
5 titles relevant.

The corpus has 11 papers: 4 from a search, 1 that could not be downloaded at first, 1 from the \
works that the corpus cites, chosen by hand, 1 added by hand and 4 of unknown origin.

### Selection

The corpus has 10 distinct works. The sections of the body have 5 papers assigned to them, \
published from 2021 to 2023. Of 4 of these we know only a preprint. The other works of the corpus \
are not assigned to them: 1 not processed yet or \
without extractable text, 1 without a record verified in DBLP, Crossref or arXiv, 1 not about the \
topic of the survey, 1 without a place in the structure of the survey and 1 related survey, \
discussed in a separate section.

| Step | Papers |
|---|---|
| Results of the searches | 7 |
| Distinct titles | 6 |
| Judged relevant from title and abstract | 5 |
| Papers in the corpus | 11 |
| Distinct works | 10 |
| Not assigned: no text | 1 |
| Not assigned: no verified record | 1 |
| Not assigned: off topic | 1 |
| Not assigned: no place in the structure | 1 |
| Related surveys | 1 |
| Assigned to the sections of the body | 5 |

### Organization and writing

""" + made.sections["methodology"].marked.split("### Organization and writing\n\n")[1]
    assert made.facts["accepted"] == Fact(5, "catalog: search_records")


def test_the_papers_unlike_the_others_are_marked_for_the_writer(ten):
    found = ten.found()
    [alone] = [work_id for work_id, work in found.works.items() if work.isolated]
    papers = [*dict.fromkeys((alone, *WORKS[:4]))]
    made = outlined(ten, *papers)
    [unit] = [unit for unit in made.outline if unit.key == "s1_1"]
    assert unit.unlike == {alone: ""} and made.facts["unlike"].value == 1
    assert ("1 paper resembles the rest of the corpus least. It had a mark, so that the plan of "
            "each section would give it a place for what it does differently."
            in made.sections["methodology"].marked)
    # Lo sa anche chi parla di tutto il survey.
    assert {one.section_type for one in made.outline if one.unlike} == {
        "body", "introduction", "discussion", "conclusion"}
    assert all(not unit.unlike for unit in methodology.asked(made.outline))
    # Con l'appunto di chi l'ha letto accanto ai più vicini; se non ha niente di diverso è come gli
    # altri.
    note = {"read_sha": "0" * 64, "brings": "It asks why.", "changes": "",
            "compare": ["arxiv:2399.00001", papers[1]]}  # il primo qui non c'è
    path = ten.folder / "differences.json"
    path.write_text(json.dumps({"schema": "differences/1", "papers": {alone: note}}))
    made = outlined(ten, *papers)
    [unit] = [unit for unit in made.outline if unit.key == "s1_1"]
    assert re.fullmatch(r'It asks why\. Set it against: "Paper \d"\.', unit.unlike[alone])
    assert {one.unlike[alone] for one in made.outline if one.unlike and not one.papers} == {
        "It asks why."}
    read = "least. A language model read it beside the papers closest to it, and found "
    assert (f"{read}in it something that those do not do. It had a mark, so that"
            in made.sections["methodology"].marked)
    path.write_text(path.read_text().replace("It asks why.", ""))
    made = outlined(ten, *papers)
    assert all(not unit.unlike for unit in made.outline) and "marked" not in made.facts
    assert (f"{read}nothing that those do not do. A language model"
            in made.sections["methodology"].marked)
    path.unlink()
    # Di un'altra mappa non si sa.
    made = outlined(ten, *papers, map_sha="0" * 64)
    assert all(not unit.unlike for unit in made.outline) and "unlike" not in made.facts


def test_dblp_is_named_only_if_it_was_asked(ten, monkeypatch):
    monkeypatch.setattr(cfg.settings.resolve, "dblp_index", "")
    text = outlined(ten, *WORKS[:5]).sections["methodology"].marked
    assert "1 without a record verified in Crossref or arXiv," in text and "DBLP" not in text


def test_every_number_is_a_fact(ten):
    """Le frasi fisse non hanno cifre: ogni numero viene dai fatti, e ogni fatto dice da dove."""
    empty = methodology.text({})
    assert not re.search(r"\d", empty) and "| Step |" not in empty
    assert re.findall("### (.*)", empty) == ["Organization and writing", "Limitations"]
    made = outlined(ten, *WORKS[:5])
    letters = methodology.text({
        name: Fact("x", "s") if isinstance(fact.value, int) else fact._replace(value="y")
        for name, fact in made.facts.items()})
    assert not re.search(r"\d", letters)
    assert all(re.match(r"(cards|catalog|(corpus_map|differences|outline)\.json|config\.yaml): ",
                        fact.source) for fact in made.facts.values())
    assert "{" not in made.sections["methodology"].marked


def test_one_and_many():
    text = methodology.text({"works": Fact(1, "s"), "covered": Fact(1234, "s"),
                             "published": Fact("in 2024", "s"), "via_manual": Fact(2, "s")})
    assert ("### Selection\n\nThe corpus has 1 distinct work. The sections of the body have 1,234 "
            "papers assigned to them, published in 2024.") in text
    assert "added by hand" not in text  # di quanti non si sa


@pytest.mark.parametrize("unlike, read, apart, marked, said", [
    (3, 3, 3, 3, "A language model read them beside the papers closest to each, and found in each "
     "something that those do not do. They had a mark, so that the plan of each section would give "
     "them a place for what they do differently."),
    (3, 2, 1, 2, "Of these, a language model read 2 beside the papers closest to each, and found "
     "in 1 of them something that those do not do. 2 had a mark, so that the plan of each section "
     "would give them a place for what they do differently.")])
def test_what_is_said_of_who_is_unlike_the_others(unlike, read, apart, marked, said):
    text = methodology.text({name: Fact(value, "s") for name, value in dict(
        unlike=unlike, read_beside=read, apart=apart, marked=marked).items()})
    assert f"3 papers resemble the rest of the corpus least. {said} The introduction, " in text


def test_who_was_retracted_is_told(ten):
    made = outlined(ten, *WORKS[:3])
    assert "retracted" not in made.sections["methodology"].marked
    with Catalog(cfg.settings.catalog.path) as catalog:
        acquisition.remove(catalog, ten.docs[3], reason=acquisition.RETRACTED)
        acquisition.remove(catalog, ten.docs[4], reason="non serve")
    text = outlined(ten, *WORKS[:3]).sections["methodology"].marked
    assert " and 4 of unknown origin. We removed 1 paper retracted after publication.\n" in text


def test_a_paper_that_has_another_name_now(ten):
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog.add_alias("doi:10.1234/x", WORKS[0], source="t")
        catalog.add_alias("doi:10.1234/y", WORKS[7], source="t")  # una survey, rimessa a mano
    found = outlined(ten, "doi:10.1234/x", *WORKS[1:5], "doi:10.1234/y")
    facts = {name: fact.value for name, fact in found.facts.items()}
    assert (facts["published"], facts["preprints"], facts["covered"]) == ("from 2021 to 2023", 5, 6)
    assert facts["homeless"] == 1 and "out_related_survey" not in facts
    assert "related_surveys" not in {unit.key for unit in found.outline}


@pytest.mark.parametrize("models, said", [
    (("m/a, m/b", "m/a"), "A language model (m/a and m/b) read titles"),
    (("m/a", None), "A language model read titles"),  # di una non si sa
])
def test_who_judged_the_titles(ten, models, said):
    with Catalog(cfg.settings.catalog.path) as catalog:
        for name, who in zip(("one", "two"), models):
            catalog._execute("UPDATE search_sessions SET screening_model = ? WHERE session_id = ?",
                             (who, name))
    assert said in outlined(ten, *WORKS[:5]).sections["methodology"].marked


def test_a_card_says_who_made_it(ten, monkeypatch):
    monkeypatch.setitem(cfg.settings.openrouter.role_models, "cards", "another/model")
    text = outlined(ten, *WORKS[:5]).sections["methodology"].marked
    assert "A language model (m) summarized the papers" in text


@pytest.mark.parametrize("models, corrected", [
    ({}, False), ({"writer": "a/one"}, True), ({"writer": "a/one", "lead_writer": "a/one"}, True),
    ({"lead_writer": "b/two", "planner": "c/three"}, True),
    ({"writer": "a/one", "lead_writer": "a/one", "reviser": "a/one"}, False)])
def test_who_wrote_and_who_corrected(ten, monkeypatch, models, corrected):
    """Ogni modello col suo nome; se chi scrive corregge anche, non lo si dice."""
    monkeypatch.setattr(cfg.settings.openrouter, "role_models", models)
    text = outlined(ten, *WORKS[:5]).sections["methodology"].marked
    chat = cfg.settings.openrouter.chat_model
    assert f"A language model ({models.get('planner', chat)}) read the papers assigned" in text
    assert f"From this plan {models.get('writer', chat)} wrote the section, " in text
    assert ("compares the papers of a section were filled by "
            f"{models.get('planner', chat)}, each from its paper alone.") in text
    assert "of their own: they rest on those of the other sections, and" in text
    assert "each in one go" not in text  # chi ha scritto queste lo si sa alla fine
    assert ("Single sentences of these drafts were corrected by "
            f"{models.get('reviser', chat)}, which" in text) == corrected


@pytest.mark.parametrize("made_by, said", [("model", "proposed by a language model from"),
                                           ("code", "made from")])
def test_who_made_the_structure(ten, made_by, said):
    """Dopo ``outline --keep`` i gruppi di adesso, e dei paper, possono essere arrivati dopo."""
    text = outlined(ten, *WORKS[:5], made_by=made_by).sections["methodology"].marked
    assert (f"The structure of the survey was {said} groups of similar papers, and could be "
            "corrected by hand, also for papers added later.") in text


@pytest.mark.parametrize("papers", [
    [0], [0, 1, 2, 3, 4, 5], [0, 1, 6], [5, 7],  # chi corregge può rimettere un escluso
])
def test_the_steps_add_up(ten, papers):
    facts = {name: fact.value for name, fact in outlined(
        ten, *(WORKS[n] for n in papers)).facts.items()}
    out = sum(value for name, value in facts.items() if name.startswith("out_"))
    assert facts["works"] == out + facts.get("homeless", 0) + facts["covered"]
    assert facts["covered"] == len(papers)
    assert facts["documents"] == sum(
        value for name, value in facts.items() if name.startswith("via_"))


def test_what_is_not_known_is_not_said(world, caplog):  # noqa: F811
    """Nessuna ricerca nel registro, e un outline di un'altra mappa, poi nessuna mappa."""
    world.papers("cco")
    assert world.map() == 0
    known = outlined(world, *WORKS[:2])
    text = known.sections["methodology"].marked
    assert "### Collection\n\nThe corpus has 3 papers: 3 of unknown origin." in text
    assert "assigned to them: 1 not about" in text and caplog.text.count("metodologia") == 0
    for _ in range(2):
        other = outlined(world, *WORKS[:2], map_sha="0" * 64)
        text = other.sections["methodology"].marked
        assert "The other works" not in text and "put in" not in text
        assert "have 2 papers assigned to them, published in 2023." in text
        (world.folder / "corpus_map.json").unlink(missing_ok=True)
    assert caplog.text.count("La metodologia non dirà come si sono scelti i paper") == 2


@pytest.mark.parametrize("surveys", [[], WORKS[:1], WORKS])
def test_where_the_two_sections_go(ten, surveys):
    outlined(ten, *WORKS[:5])
    asked = outline.sections_of(outline.read(ten.folder / "outline.json"), 20000)
    made = methodology.placed(asked, surveys)
    assert [unit.key for unit in made] == [
        "abstract", "introduction", *["related_surveys"] * bool(surveys), "methodology", "s1",
        "s1_1", "open_challenges", "conclusion"]
    assert [unit.order for unit in made] == list(range(len(made)))
    assert [unit.key for unit in made if unit.is_written and unit.key not in (
        "introduction", "open_challenges", "conclusion")] == [
            *["related_surveys"] * bool(surveys), "s1_1"]
    assert methodology.asked(made) == asked == methodology.asked(asked)
    if surveys:
        assert made[2].papers == surveys and "it covers: Attacks." in made[2].description
        assert made[2].target_length_words == (300 if len(surveys) == 1 else 900)
        # Nella misura del corpo: lì, per cinque paper, metà delle parole.
        less = [unit.model_copy(update={"target_length_words": unit.target_length_words // 2})
                for unit in asked]
        assert methodology.placed(less, surveys)[2].target_length_words == (
            300 if len(surveys) == 1 else 60 * len(surveys))


@pytest.mark.parametrize("base, text, levels", [
    ("##", "### A\n\nx\n\n#### B\n\n### C", ["### A", "#### B", "### C"]),
    ("###", "### A\n\n#### B", ["#### A", "##### B"]),
    ("##", "# A\n\n## B", ["### A", "#### B"]),
    ("##", "## A\n\n#### B", ["### A", "#### B"]),  # un livello saltato
    ("###", "## A\n\n### B\n\n#### C", ["#### A", "##### B", "##### C"]),  # LaTeX non va oltre
])
def test_the_headings_of_a_section_follow_its_own(base, text, levels):
    found = assembler_agent._clean_section_text(text, "Title", base_level=base)
    assert [line for line in found.split("\n") if line.startswith("#")] == levels


def test_only_the_title_of_the_section_goes_away():
    """Un capoverso che comincia col titolo in grassetto non è il titolo."""
    rest = ("**Jailbreak attacks** craft prompts [K_2020_A].\n\n"
            "### Jailbreak attacks on agents\n\nX.")
    assert assembler_agent._clean_section_text(
        f"\n## 2.1 Jailbreak Attacks\n\n{rest}", "Jailbreak attacks") == rest
    assert assembler_agent._clean_section_text("## Title", "Title") == ""
    assert assembler_agent._clean_section_text("### Title of it\n\nX.", "Title") == (
        "### Title of it\n\nX.")


# ============================================================================
# Un ``write`` intero
# ============================================================================

def map_it(survey) -> dict:  # noqa: F811
    """La mappa, con ``g`` tra le survey correlate, e l'outline che viene da lì."""
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog.add_category(sha("g"), "Related Surveys", source="manual", reason="a mano")
    assert survey.index() == survey.index.corpus.cli("map") == 0
    found = json.loads((survey.outline.parent / "corpus_map.json").read_text())
    survey.outline.write_text(json.dumps(survey.plan | {"map_sha": found["input_sha"]}))
    return found["left_out"]


@pytest.fixture
def mapped(survey):  # noqa: F811
    assert map_it(survey) == {work(7): "related_survey"}
    return survey


def made(name: str) -> str:
    return (runs_base() / "w/survey" / name).read_text()


def test_the_survey_says_how_it_was_made(mapped):
    assert mapped() == 0
    text, latex = made("survey.md"), made("survey.tex")
    heads = re.findall(r"^## (.*)", text, re.M)
    assert heads[2:6] == ["Introduction", "Related Surveys", "Methodology", "Attacks"]
    assert "The sections of the body have 6 papers assigned to them" in text
    assert r"\section{Methodology}" in latex and "{figures/selection.pdf}" in latex
    assert {path.name for path in (runs_base() / "w/survey/figures").iterdir()} == {
        f"{name}.{kind}" for name in ("selection", "map") for kind in ("pdf", "svg")}
    facts = json.loads((mapped.dir / methodology.FACTS_NAME).read_text())
    assert facts["schema"] == "facts/1" and facts["facts"]["covered"] == {
        "value": 6, "source": "outline.json: papers"}
    # Il Writer scrive le survey correlate coi loro paper, e nessuno paga per la metodologia.
    titles = [re.search(r"\*\*Title:\*\* (.*)", prompt)[1]
              for prompt in mapped.llm.asked("writer")]
    assert titles == ["Related Surveys", "One", "Two", "Open Challenges and Future Directions",
                      "Conclusion", "Introduction"]
    assert "=== P1 ASSIGNED" in mapped.llm.asked("writer")[0]
    assert not any("**Title:** Methodology" in prompt for _, prompt in mapped.llm.seen)
    assert "- **Methodology**: " in mapped.llm.asked("writer")[-1]
    row = json.loads((mapped.dir / "paper_coverage.json").read_text())["papers"][0]
    assert row["work_id"] == work(7) and "related_surveys" in row["cited_in"]


def test_a_resumed_write_keeps_its_methodology(mapped, caplog):
    assert mapped() == 0
    whole = made("survey.md")
    in_two(mapped)
    facts = (mapped.dir / methodology.FACTS_NAME).read_bytes()
    with Catalog(cfg.settings.catalog.path) as catalog:  # una ricerca in più
        acquisition.record_session(catalog, SearchSession(
            session_id="new", origin="checkpoint", started_at="2026-05-01", output_dir="x",
            keywords="k", criteria="c", max_results=9), "x")
        catalog._execute("UPDATE search_sessions SET in_corpus = 1")
    other = mapped.outline.with_name("other.json")
    other.write_text(mapped.outline.read_text().replace("The first.", "Another."))
    assert mapped("--resume", "w", "--outline", str(other)) == 1
    assert "l'outline passato è diverso dal piano del run" in caplog.text
    assert mapped("--resume", "w", "--outline", str(mapped.outline)) == 0
    assert made("survey.md") == whole
    after = json.loads((mapped.dir / methodology.FACTS_NAME).read_text())
    assert after["facts"].pop("fewer_judgments")["value"] == 0  # si sanno solo alla fine
    after["facts"].pop("led", None), after["facts"].pop("not_led", None)
    after["facts"].pop("lead_writer_model", None)
    assert after == json.loads(facts)


@pytest.mark.parametrize("single, decoys, accepted, said", [
    (0, 0, 0, None),
    (1, 0, 0, "1 citation in the sections had fewer judgments, because"),
    (0, 41, 0, "of 41, none was accepted."),
    (0, 41, 1, "of 41, 1 was accepted."),
    (3, 1041, 2, "of 1,041, 2 were accepted."),
])
def test_the_survey_says_how_the_judges_did(monkeypatch, tmp_path, single, decoys, accepted, said):
    monkeypatch.setattr(cfg.settings.openrouter, "role_models", {
        "judge": "other/model", "council": "third/model"})
    monkeypatch.setattr(methodology.runs, "current", lambda: SimpleNamespace(run_dir=tmp_path))
    methodology.save({"critic_model": Fact("a/critic", "x"), "judge_model": Fact("b/judge", "x"),
                      "council_model": Fact("c/council", "x"),
                      "writer_model": Fact("a/writer", "x")})
    detail = VerificationDetail(citation_key="K", status="SUPPORTED",
                                judged_by=["critic", "judge", "council"])
    refused = VerificationDetail(citation_key="K", status="NOT_SUPPORTED", judged_by=["critic"])
    alone = detail.model_copy(update={"judged_by": ["judge", "council"]})
    draft = methodology.after_the_judges(
        SectionDraft(section_key="methodology", status=SectionStatus.FINALIZED), {}, {
            "a": VerificationResult(section_key="a", details=[detail, refused] + [alone] * single),
            "b": VerificationResult(section_key="b", decoys=decoys, decoys_accepted=accepted)})
    assert ("read by a second model (b/judge), which could reject it. What that one accepted was "
            "read by a third (c/council), which could reject it too.") in draft.text
    assert ("had fewer judgments" in draft.text, "mixed with the real ones" in draft.text) == (
        single > 0, decoys > 0)
    assert said is None or said in draft.text
    assert draft.status is SectionStatus.FINALIZED
    known = json.loads((tmp_path / methodology.FACTS_NAME).read_text())["facts"]
    assert known["fewer_judgments"]["value"] == single and ("decoys" in known) == (decoys > 0)


@pytest.mark.parametrize("led, said", [
    ("", ["corpus finds. The open challenges and the conclusion were planned and written like the "
          "sections of the body. small/model wrote the introduction in one go. Every"]),
    ("introduction", ["big/model wrote the introduction in one go. The open challenges and "
                      "the conclusion were planned"]),
    ("introduction open_challenges conclusion",
     ["big/model wrote the introduction, the open challenges and the conclusion, each in one go. "
      "Every"]),
    ("introduction conclusion", ["The open challenges were planned"]),
    ("introduction open_challenges", ["The conclusion was planned"]),
])
def test_the_survey_says_who_wrote_the_parts_about_all_of_it(monkeypatch, tmp_path, led, said):
    """Chi le ha scritte davvero: il modello che dovrebbe può aver rifiutato."""
    monkeypatch.setattr(methodology.runs, "current", lambda: SimpleNamespace(run_dir=tmp_path))
    monkeypatch.setattr(cfg.settings.openrouter, "role_models", {"writer": "small/model"})
    methodology.save({"writer_model": Fact("small/model", "x")})
    sections = {key: SectionDraft(section_key=key, led_by="big/model" * (key in led.split()))
                for key in ("introduction", "open_challenges", "conclusion", "s1_1")}
    text = methodology.after_the_judges(SectionDraft(section_key="methodology"), sections, {}).text
    assert all(one in text for one in said), text
    assert ("big/model" in text) == bool(led)
    assert (" planned and written like" in text) == (len(led.split()) < 3)


def test_without_its_facts_the_methodology_stays_as_it_was(monkeypatch, tmp_path):
    ours = SectionDraft(section_key="methodology").rewritten("How we did it.")
    for run in (None, SimpleNamespace(run_dir=tmp_path)):
        monkeypatch.setattr(methodology.runs, "current", lambda run=run: run)
        assert methodology.after_the_judges(ours, {}, {}) == ours
    (tmp_path / methodology.FACTS_NAME).write_text("{")
    assert methodology.after_the_judges(ours, {}, {}) == ours


def test_a_write_that_does_not_start_leaves_the_run_as_it_was(mapped):
    in_two(mapped)
    before = {path.name: path.read_bytes() for path in mapped.dir.iterdir() if path.is_file()
              and path.name not in ("manifest.json", "calls.jsonl")}
    builder.path_of(sha("a")).unlink()
    assert mapped() == 3
    assert before.items() <= {path.name: path.read_bytes() for path in mapped.dir.iterdir()
                              if path.is_file()}.items()


def test_a_related_survey_without_a_card_does_not_stop_the_write(survey):  # noqa: F811
    """``cards`` può non riuscirci mai: resta fuori, e la metodologia dice perché."""
    builder.path_of(sha("g")).unlink()
    assert map_it(survey) == {work(7): "no_card"} and survey() == 0
    assert "Related Surveys" not in made("survey.md")
    assert "assigned to them: 1 without a valid summary." in made("survey.md")


def test_one_more_pdf_does_not_take_the_related_surveys_away(mapped, caplog):
    """La mappa è quella dell'outline, ma il catalogo è andato avanti: mancano solo i conti."""
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog.add_document("f" * 64, files=["x/new.pdf"], title="New", source="corpus_fetch",
                             category="Prompt Injection", ts="2026-01-01")
    assert mapped() == 0
    text = made("survey.md")
    assert "## Related Surveys" in text and "The other works" not in text
    assert "La metodologia non dirà come si sono scelti i paper: " in caplog.text
