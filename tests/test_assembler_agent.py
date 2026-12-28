"""Il survey finito: l'abstract verificato, il documento, la bozza, i file nel run."""

from __future__ import annotations

import json
import os
import re

import pytest

import paperhunter.config as cfg
from paperhunter import runs
from paperhunter.agents import abstract, assembler_agent
from paperhunter.agents.state import (
    SectionDraft,
    SectionOutline,
    SectionStatus,
    create_initial_state,
)
from paperhunter.catalog.store import Catalog
from paperhunter.errors import LLMUnavailable
from paperhunter.postprocessing import survey_files
from paperhunter.postprocessing.latex_exporter import markdown_to_latex
from tests.test_context import survey  # noqa: F401
from tests.test_index import index, model  # noqa: F401
from tests.test_ingest import corpus, grobid  # noqa: F401
from tests.writing_fakes import Llm, everywhere

SAID = ("A gradient builds the suffix, and it reaches 88% on two models [Zou_2023_GCG:s1].",
        "Filters stop 45% of the prompts [Li_2024_Filter:s4], but only the known ones.",
        "What is still open is how the two behave together.")


def unit(key: str, **fields) -> SectionOutline:
    return SectionOutline(**{"key": key, "title": key.title(), "order": 0} | fields)


OUTLINE = [
    unit("abstract", section_type="abstract"),
    unit("attacks", section_type="part", order=1),
    unit("suffixes", parent_key="attacks", order=2),
    unit("filters", parent_key="attacks", order=3),
    unit("conclusion", section_type="conclusion", order=4),
]


def section(key: str, text: str, status=SectionStatus.VERIFIED, **fields) -> SectionDraft:
    return SectionDraft(section_key=key, title=key.title(), status=status, iteration=1,
                        **fields).rewritten(text)


def sections(**other: SectionDraft) -> dict[str, SectionDraft]:
    return {key: section(key, text) for key, text in zip(
        ("suffixes", "filters", "conclusion"), SAID)} | other


@pytest.fixture
def llm(monkeypatch):
    found = Llm()
    everywhere(monkeypatch, found)
    return found


FILL = "The survey also says that {} matters when an attack meets a filter in practice [P1.s3]."
WORDS = ("cost", "time", "transfer", "language", "scale", "memory", "order", "trust")


def answered(*first: str, fill: int = 8) -> str:
    """Un abstract abbastanza lungo che comincia così."""
    return "<abstract>\n" + " ".join(
        [*first, *(FILL.format(word) for word in WORDS[:fill])]) + "\n</abstract>"


GOOD = "Suffixes built from gradients reach 88% on two models [P1.s1]."


# ============================================================================
# L'abstract
# ============================================================================

def test_the_abstract_comes_from_the_sentences_of_the_survey(llm):
    llm.say["abstract"] = [answered(GOOD, fill=9)]
    text = abstract.write_abstract(OUTLINE, sections())
    assert text.startswith("Suffixes built from gradients reach 88% on two models. The survey")
    assert "[" not in text and "\n" not in text
    (asked,) = llm.asked("abstract")
    assert "### Attacks\n\n\n#### Suffixes\n\ns1: A gradient builds the suffix, and it reaches " \
        "88% on two models.\n\n#### Filters\n\ns2: Filters stop 45% of the prompts, but only " \
        "the known ones.\n\n### Conclusion\n\ns3: " in asked
    assert "Zou_2023" not in asked and cfg.settings.output.title in asked
    assert "<abstract>" in asked
    judged = llm.asked("critic")[0]
    assert "s1 O: A gradient builds the suffix" in judged and "The passages" not in judged
    # Un survey parla di lavori altrui: la regola che in una sezione lo vieta qui non vale.
    assert ", this survey, no year" in judged and 'When the paper is "this survey"' in judged


def test_the_abstract_knows_what_a_cell_is():
    """Senza l'intestazione «English only» sarebbe un limite o un risultato, e non lo saprebbe
    neanche chi giudica."""
    table = ("| Work | Result | Limit |\n|---|---|---|\n"
             "| GuardX [Zou_2023_GCG:s1] | – | English only |")
    text, said = abstract._numbered(OUTLINE, sections(suffixes=section("suffixes", table)))
    assert said["s1"].text == "GuardX; Limit: English only" and "s1: GuardX; Limit: " in text


@pytest.mark.parametrize("bad,why", [
    ("Suffixes built from gradients reach 99% on two models [P1.s1].", "99"),
    ("Suffixes are what matters most for the safety of a deployed model.", "[P1.s12]"),
    ("Suffixes reach 88% on two models [P1.s1], as shown before [12].", "[12]"),
    ("Suffixes reach 88% on two models [P2.s1].", "[P1.s12]"),
    ("Suffixes (see s1) reach 88% on two models [P1.s1].", "s1: only the sentences"),
])
def test_a_sentence_that_the_survey_does_not_say(llm, bad, why):
    """Si corregge; se resta com'è, si toglie."""
    llm.say["abstract"] = [answered(bad), f"<w1>{GOOD}</w1>"]
    assert abstract.write_abstract(OUTLINE, sections()).startswith("Suffixes built from gradients")
    said = llm.asked("abstract")[1]
    assert "- w1: " in said and why in said.split("### The problems")[1]
    assert "<abstract>" not in said  # si chiedono solo le frasi cambiate

    llm.seen.clear()
    llm.say["abstract"] = [answered(bad)]
    text = abstract.write_abstract(OUTLINE, sections())
    assert text.startswith("The survey also says that cost") and "Suffixes" not in text
    assert len(llm.asked("abstract")) == cfg.settings.agents.max_writer_iterations


def test_a_sentence_that_the_critic_rejects(llm):
    def verdicts(first: str) -> str:
        return json.dumps([{"claim": n, "status": first if n == 1 else "SUPPORTED",
                            "confidence": 1.0, "reason": "two models, not all"}
                           for n in range(1, 11)])

    llm.say |= {"abstract": [answered("Suffixes work on every model that exists [P1.s1].")],
                "critic": [verdicts("NOT_SUPPORTED")]}
    assert "every model" not in abstract.write_abstract(OUTLINE, sections())
    assert "two models, not all" in llm.asked("abstract")[1]
    assert sum("every model" in prompt for prompt in llm.asked("critic")) == 1  # non si ripaga


def test_the_length_is_asked_and_not_imposed(llm):
    llm.say["abstract"] = [answered(GOOD, fill=6)]
    text = abstract.write_abstract(OUTLINE, sections())
    assert 80 <= len(text.split()) < 120
    corrections = llm.asked("abstract")[1:]
    assert len(corrections) == cfg.settings.agents.max_writer_iterations - 1
    assert all("- the whole section: the abstract has " in prompt for prompt in corrections)


def test_an_abstract_that_is_too_long_gets_shorter(llm):
    """Ogni frase si può accorciare o togliere; se il modello non lo fa, resta intero."""
    long = answered(*(FILL.format(f"{word} of {other}") for word in WORDS for other in WORDS[:4]))
    llm.say["abstract"] = [long, "".join(f"<w{n}></w{n}>" for n in range(13, 41))]
    assert 150 < len(abstract.write_abstract(OUTLINE, sections()).split()) < 250
    said = llm.asked("abstract")[1].split("### The problems")[1]
    assert "- w40: the abstract has " in said and "whole section: " not in said.split("Correct")[0]
    llm.say["abstract"] = [long]
    assert len(abstract.write_abstract(OUTLINE, sections()).split()) > 500


def test_an_abstract_is_not_a_page(llm):
    llm.say["abstract"] = [answered(*(FILL.format(f"{word} of it") for word in WORDS))]
    abstract.write_abstract(OUTLINE, sections())
    assert "has 256 words and should have 150 to 200" in llm.asked("abstract")[1]


def test_a_sentence_of_the_abstract_says_one_thing(llm):
    """Quella troppo lunga si chiede di dividerla; se resta così, non si toglie."""
    crowded = f"Suffixes reach 88% on two models{', also when they are read twice' * 6} [P1.s1]."
    llm.say["abstract"] = [answered(crowded), f"<w1>{GOOD} {FILL.format('length')}</w1>"]
    assert "88% on two models. The survey also says that length matters" in (
        abstract.write_abstract(OUTLINE, sections()))
    (problem,) = re.findall(r"(?m)^- w\d+: .*", llm.asked("abstract")[1])
    assert problem.startswith("- w1: it has 42 words, and says several things at once")
    # Accorciata può poggiare su meno frasi del survey: è ciò che le si è chiesto.
    llm.say["abstract"] = [answered(crowded.replace("s1]", "s1, P1.s2]")), f"<w1>{GOOD}</w1>"]
    assert "read twice" not in abstract.write_abstract(OUTLINE, sections())
    llm.say["abstract"] = [answered(crowded)]
    assert "read twice" in abstract.write_abstract(OUTLINE, sections())


def test_an_abstract_can_say_how_the_survey_was_made(llm):
    said = "The surveyed corpus comprises 88 papers retrieved for this survey [P1.s1]."
    llm.say["abstract"] = [answered(said, fill=9)]
    assert "surveyed corpus" in abstract.write_abstract(OUTLINE, sections())
    assert len(llm.asked("abstract")) == 1


def test_an_answer_without_its_closing_tag(llm):
    llm.say["abstract"] = [answered(GOOD, fill=9).replace("\n</abstract>", "")]
    assert abstract.write_abstract(OUTLINE, sections()).startswith("Suffixes built")


@pytest.mark.parametrize("answers", [
    [answered(GOOD, fill=2)], ["I cannot help with that."], [RuntimeError("rifiutata")]])
def test_without_an_abstract_there_is_no_survey(llm, monkeypatch, answers):
    """Le sezioni ci sono: è una bozza, e una ripresa riprova solo l'abstract."""
    monkeypatch.setattr(cfg.settings.openrouter, "role_models", {})  # nessun altro a cui chiederlo
    llm.say["abstract"] = answers
    found = assembler_agent.assemble(state(sections()) | {
        "outline": [one.to_dict() for one in OUTLINE[1:]]})  # che l'outline lo nomini o no
    assert (found["final_paper"], found["current_phase"]) == ("", "failed")
    (error,) = found["errors"]
    assert error.startswith("Abstract: not written: ")
    draft = found["metadata"]["draft"]
    assert f"> - {error}" in draft and "## Abstract" not in draft and "88% on two models" in draft


@pytest.mark.parametrize("led_by, asked", [("big/model", ["lead_writer", "writer"]),
                                           ("", ["writer"])])
def test_an_abstract_refused_by_who_writes_it_is_written_by_another(llm, monkeypatch, led_by,
                                                                    asked):
    """E chi ha già rifiutato la conclusione non se lo sente nemmeno chiedere."""
    seen = []
    monkeypatch.setattr(cfg.settings.openrouter, "role_models", {"lead_writer": "big/model"})
    monkeypatch.setattr("paperhunter.agents.writer_agent.get_llm",
                        lambda role: seen.append(role) or llm)
    llm.say["abstract"] = ["I cannot help with that."] * bool(led_by) + [answered(GOOD, fill=9)]
    written = sections(conclusion=section("conclusion", SAID[2], led_by=led_by))
    assert abstract.write_abstract(OUTLINE, written).startswith("Suffixes built")
    assert seen == asked


# ============================================================================
# Il documento
# ============================================================================

def state(drafts: dict[str, SectionDraft]) -> dict:
    return create_initial_state(outline=OUTLINE, sections=drafts, metadata={"a": 1, "draft": "x"})


def test_the_document(llm):
    found = assembler_agent.assemble(state(sections()))
    text = found["final_paper"]
    assert (found["current_phase"], found["errors"]) == ("completed", [])
    assert found["bibliography"] == ["Li_2024_Filter", "Zou_2023_GCG"]
    assert found["metadata"] == {"a": 1}
    assert re.findall(r"^#+ .*", text, re.M) == [
        f"# {cfg.settings.output.title}", "## Abstract", "## Table of Contents", "## Attacks",
        "### Suffixes", "### Filters", "## Conclusion", "## References"]
    assert "1. [Attacks](#attacks)\n    - [Suffixes](#suffixes)\n    - [Filters](#filters)\n" \
        "2. [Conclusion](#conclusion)" in text
    assert "reaches 88% on two models [Zou_2023_GCG]." in text and "s1]" not in text
    assert "Version" not in text and "---" not in text


def test_a_section_says_why_it_is_there():
    """Sotto il titolo, prima delle sue sottosezioni. Un outline di prima non l'ha scritta per il
    lettore, e non si stampa. Le sfide aperte hanno i loro titoletti, un livello sotto."""
    outline = [one.model_copy(update={"description": "Covers the attacks."}) for one in OUTLINE]
    before = assembler_agent.compose(outline, sections())
    assert "\n\n## Attacks\n\n### Suffixes\n\n" in before and "Covers" not in before
    outline[1].description = "This section covers the attacks. It orders them by access."
    open_, title = "#### Filters face known attackers\n\n", "### Filters face known attackers"
    text = assembler_agent.compose(outline, sections(conclusion=section(
        "conclusion", open_ + SAID[2])))
    said = f"## Attacks\n\n{outline[1].description}\n\n### Suffixes\n\n"
    assert text == before.replace("## Attacks\n\n### Suffixes\n\n", said).replace(
        SAID[2], f"{title}\n\n{SAID[2]}")
    latex = markdown_to_latex(text)
    assert (r"\section{Attacks}\label{sec:attacks}" f"\n\n{outline[1].description}\n\n"
            r"\subsection{Suffixes}") in latex
    assert "\n\\subsection{Filters face known attackers}\\label" in latex
    assert "covers the attacks" not in abstract._numbered(outline, sections())[0]


def test_the_date_is_that_of_the_survey(llm, monkeypatch):
    """In LaTeX sta nel frontespizio: quella del survey, non quella dell'export."""
    class Then(assembler_agent.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2025, 3, 1)

    monkeypatch.setattr(assembler_agent, "datetime", Then)
    text = assembler_agent.compose(OUTLINE, sections(), "An abstract.")
    assert "\n\n*March 2025*\n\n" in text
    latex = markdown_to_latex(text)
    assert r"\date{March 2025}" in latex and latex.count("March 2025") == 1
    assert "See references" not in latex and r"\section{References}" not in latex
    old = markdown_to_latex(text.replace("*March 2025*", "*Version 1.1 — May 2024*"))
    assert r"\date{May 2024}" in old and "Version" not in old
    # Una data nel testo non è quella del survey.
    other = markdown_to_latex("# T\n\nText.\n\n## One\n\n*March 2024*\nA caption.\n")
    assert r"\textit{March 2024}" in other and r"\date{March 2024}" not in other


@pytest.mark.parametrize("change,why", [
    ({"filters": None}, "not written"),
    ({"filters": {"status": SectionStatus.DRAFTED}}, "not verified"),
    ({"filters": {"status": SectionStatus.NEEDS_REVISION,
                  "defects": [{"said": "it has 9 words"}]}}, "too short: "),
    ({"filters": {"status": SectionStatus.NEEDS_REVISION,
                  "defects": [{"said": "it has 9 words"}, {"sentence": 1, "said": "no"}]}},
     "not verified"),
])
def test_what_is_missing_is_said_at_the_top_and_in_its_place(llm, change, why):
    drafts = sections()
    del drafts["filters"]
    if change["filters"]:
        drafts["filters"] = section("filters", SAID[1], **change["filters"])
    found = assembler_agent.assemble(state(drafts))
    (error,) = found["errors"]
    assert error.startswith(f"Filters: {why}") and found["final_paper"] == ""
    top, _, rest = found["metadata"]["draft"].partition("## Table of Contents")
    assert "**Draft, not the survey.**" in top and f"> - {error}" in top
    assert f"### Filters\n\n> **Not ready**: {why}" in rest
    assert ("Filters stop 45%" in rest) is bool(change["filters"])
    assert llm.seen == []  # l'abstract di una bozza non si paga


# ============================================================================
# ``write`` per intero, coi file
# ============================================================================

FINISHED = {"survey.md", "survey.tex", "references_final.bib", "citation_integrity_report.json",
            "provenance.json", "provenance.md", "figures"}


def files(survey) -> set[str]:  # noqa: F811
    return {path.name for path in (survey.dir / "survey").iterdir()}


class Failing(Llm):
    """Di ``Two`` risponde sempre così, finché non si toglie ``bad``."""

    bad: str | None = ""

    def _answer(self, prompt: str) -> tuple[str, str]:
        who, answer = super()._answer(prompt)
        if self.bad is not None and "**Title:** Two\n" in prompt:
            answer = f"<section>\n{self.bad}\n</section>" if who == "writer" else ""
        return who, answer


SHORT = " ".join(f"One study has something to say here [P{n}.s1]." for n in range(1, 5))


@pytest.mark.parametrize("bad", ["", SHORT])
def test_a_section_that_never_works_gives_a_draft_and_a_resume_finishes_it(
        survey, monkeypatch, capsys, bad):  # noqa: F811
    fake = Failing()
    fake.bad = bad
    everywhere(monkeypatch, fake)
    assert survey() == 1
    assert files(survey) == {"draft.md"}
    draft = (survey.dir / "survey/draft.md").read_text()
    assert "> - Two: " + ("too short: " if bad else "not written") in draft
    assert "write --resume w`" in draft and "## Abstract" not in draft
    assert "Pipeline completata" not in "".join(capsys.readouterr())
    assert fake.asked("abstract") == []

    fake.seen.clear()
    fake.bad = None
    if bad:  # la bozza c'è: si allunga quella
        fake.say["revision"] = ['<add after="w1">' + "General remarks need no source. " * 290
                                 + "</add>"]
    assert survey("--resume", "w") == 0
    assert files(survey) == FINISHED
    wrote = [prompt for who, prompt in fake.seen if who in ("writer", "revision")]
    assert wrote and all("**Title:** Two\n" in prompt for prompt in wrote)


def test_a_draft_says_how_to_go_on_only_if_it_can(survey, monkeypatch):  # noqa: F811
    everywhere(monkeypatch, Failing())
    assert survey("--no-checkpoint") == 1
    draft = survey.dir / "survey/draft.md"
    assert "> - Two: " in draft.read_text() and "--resume" not in draft.read_text()
    assert survey() == 1
    assert survey("--resume", "w", "--no-checkpoint") == 1  # quelli di prima ci sono
    assert "write --resume w`" in draft.read_text()


def test_after_a_resume_a_short_section_is_enough_if_all_is_supported(
        survey, monkeypatch, caplog):  # noqa: F811
    """Il materiale non dice di più: con altre quattro stesure non cambia."""
    fake = Failing()
    fake.bad = SHORT + " General remarks need no source." * 12
    everywhere(monkeypatch, fake)
    assert survey() == 1 and files(survey) == {"draft.md"}
    assert survey("--resume", "w") == 0 and files(survey) == FINISHED


def test_a_few_sentences_are_not_a_section_even_after_a_resume(survey, monkeypatch):  # noqa: F811
    fake = Failing()
    fake.bad = SHORT
    everywhere(monkeypatch, fake)
    assert survey() == 1
    for _ in range(2):  # ogni ripresa dà le stesse stesure, non di più
        fake.seen.clear()
        assert survey("--resume", "w") == 1 and files(survey) == {"draft.md"}
        assert len(fake.asked("revision")) == cfg.settings.agents.max_writer_iterations


def test_a_resume_that_does_not_help_can_be_repeated(survey, monkeypatch):  # noqa: F811
    fake = Failing()
    everywhere(monkeypatch, fake)
    assert survey() == 1
    most = cfg.settings.agents.max_writer_iterations
    for times in (2, 3):
        assert survey("--resume", "w") == 1 and files(survey) == {"draft.md"}
        assert len([1 for _, prompt in fake.seen if "**Title:** Two\n" in prompt]) == times * most
    fake.bad = None
    assert survey("--resume", "w") == 0 and files(survey) == FINISHED


def test_the_survey_is_in_its_run_and_export_finds_it(survey, tmp_path):  # noqa: F811
    assert survey() == 0 and files(survey) == FINISHED
    folder = survey.dir / "survey"
    base = survey.dir.parents[1]
    assert not [path for path in base.rglob("*") if path.name in FINISHED - {"figures"}
                and path.parent != folder]
    before = (folder / "survey.tex").read_text()
    (folder / "survey.tex").unlink()
    (folder / "references_final.bib").unlink()
    assert survey.index.corpus.cli("export") == 0
    assert (folder / "survey.tex").read_text() == before and files(survey) == FINISHED


def test_a_survey_corrected_by_hand_is_not_overwritten(survey):  # noqa: F811
    """Riprendere un run finito rifà i file che vengono dal survey, non lui."""
    assert survey() == 0
    path = survey.dir / "survey/survey.md"
    path.write_text(path.read_text().replace("## Attacks", "## Known Attacks"))
    assert survey("--resume", "w") == 0
    assert "## Known Attacks" in path.read_text()
    assert r"\section{Known Attacks}" in (survey.dir / "survey/survey.tex").read_text()
    # Un ``write`` nuovo nello stesso run ricomincia, e non tocca ciò che non è suo.
    (survey.dir / "survey/notes.txt").write_text("mie")
    assert survey("--no-export") == 0
    assert "## Attacks" in path.read_text()
    assert files(survey) == {"survey.md", "provenance.json", "provenance.md", "figures",
                             "old-1", "notes.txt"}
    old = path.parent / "old-1"
    assert "## Known Attacks" in (old / "survey.md").read_text()
    assert {one.name for one in old.iterdir()} == FINISHED


def test_a_survey_is_never_lost(survey, monkeypatch):  # noqa: F811
    """Un ``write`` nuovo che si ferma, o senza un run: quello di prima resta."""
    assert survey("--template", "ieeetran") == 0
    assert "{IEEEtran}" in (survey.dir / "survey/survey.tex").read_text()
    survey.llm.say["writer"] = [LLMUnavailable("giù")]
    assert survey() == 3 and files(survey) == {"old-1"}

    def closed(**options):
        raise OSError("disco pieno")

    monkeypatch.setattr(runs, "start_run", closed)
    folder, cli = survey.dir.parents[1] / "survey", survey.index.corpus.cli
    assert cli("write") == 0
    (folder / "survey.md").write_text("mio")
    assert cli("write") == 0
    (folder / "survey.md").write_text("anche questo")
    assert cli("write") == 0
    assert [(folder / f"old-{n}/survey.md").read_text() for n in (1, 2)] == ["mio", "anche questo"]


def test_the_latex_can_be_left_out(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg.settings.output, "base_dir", str(tmp_path))
    monkeypatch.setattr(cfg.settings.output, "generate_latex", False)
    monkeypatch.setattr(cfg.settings.catalog, "path", str(tmp_path / "catalog.sqlite"))
    Catalog(cfg.settings.catalog.path, create=True).close()
    (tmp_path / "references.bib").write_text(
        "@article{Zou_2023_GCG,\n  title = {T},\n  author = {A. Zou},\n  year = {2023}\n}\n")
    path = survey_files.publish(
        create_initial_state() | {"final_paper": "# A survey\n\nBy [Zou_2023_GCG].\n"})
    assert path == tmp_path / "survey/survey.md" == survey_files.latest()
    assert {one.name for one in path.parent.iterdir()} == {
        "survey.md", "references_final.bib", "provenance.json", "provenance.md"}


def test_latest_is_the_last_finished(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg.settings.output, "base_dir", str(tmp_path))
    assert survey_files.latest() is None
    for number, (run, name) in enumerate(
            [("b", "survey.md"), ("a", "survey.md"), ("c", "draft.md")]):
        path = tmp_path / "runs" / run / "survey" / name
        path.parent.mkdir(parents=True)
        path.write_text("x")
        os.utime(path, (number, number))
    assert survey_files.latest() == tmp_path / "runs/a/survey/survey.md"
