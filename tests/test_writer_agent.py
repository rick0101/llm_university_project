"""Il Writer: una chiamata per scrivere una sezione, una per correggerne le frasi che non vanno."""

from __future__ import annotations

import json
import re
import signal
import threading
import time
from concurrent.futures import CancelledError

import pytest

from paperhunter.agents import writer_agent as writer
from paperhunter.agents.draft import Defect
from paperhunter.agents.state import SectionDraft, SectionOutline, SectionStatus
from paperhunter.config import settings
from paperhunter.errors import BudgetExhausted, LLMUnavailable
from paperhunter.llm import cost_meter
from paperhunter.llm.client import LLMRefusal
from paperhunter.utils import call_log
from paperhunter.utils.prompt_loader import get_prompt
from tests.writing_fakes import GENERAL, FakeEvidence, Llm, everywhere, material, source

UNIT = SectionOutline(key="a", title="Attacks", description="What {attacks} do", order=1,
                      key_topics=["suffixes", "transfer"], target_length_words=100,
                      papers=["doi:1", "doi:2"])
MATERIAL = material(
    source(1, ("O", "GuardX blocks 47% of {json} prompts."), ("R", "GCG reaches 88%.")),
    source(2, ("O", "Suffixes transfer to other models.")))
GOOD = "GuardX blocks 47% of prompts [P1.s1]. Suffixes transfer [P2.s1]."


@pytest.fixture(autouse=True)
def without_the_whole_reading(monkeypatch):
    monkeypatch.setattr(settings.agents, "critic_two_pass", False)
    monkeypatch.setattr(settings.openrouter, "role_models", {})  # un modello solo per tutti


@pytest.fixture
def read_twice(monkeypatch):
    """La rilettura prima dei giudici, con bozze corte che vanno bene."""
    monkeypatch.setattr(settings.agents, "critic_two_pass", True)
    monkeypatch.setattr(SectionOutline, "min_words", 0)


@pytest.fixture
def say(monkeypatch):
    def fake(**answers) -> Llm:
        llm = Llm(**answers)
        everywhere(monkeypatch, llm)
        return llm

    return fake


def section(text: str) -> list[str]:
    return [f"Some words.\n<section>\n{text}\n</section>\n<skipped>P2: off topic</skipped>"]


def test_a_section_is_one_request(say):
    llm = say(writer=section(f"### Suffixes\n\n{GOOD}"))
    written = writer.write_section(UNIT, MATERIAL)
    assert written.text == ("### Suffixes\n\nGuardX blocks 47% of prompts [Rossi_2021_P1]. "
                            "Suffixes transfer [Rossi_2022_P2].")
    assert written.marked.count("P1:s1") == 1
    assert (written.section_key, written.title, written.status, written.iteration) == (
        "a", "Attacks", SectionStatus.DRAFTED, 1)
    assert (written.skipped, written.defects) == ({"Rossi_2022_P2": "off topic"}, [])
    assert written.word_count == 8 and written.drafted_at
    ((who, prompt),) = llm.seen
    assert who == "writer"
    for piece in (MATERIAL.text, "What {attacks} do", "suffixes; transfer", "about 100 words",
                  "at least 2 "):
        assert piece in prompt


@pytest.mark.parametrize("kind, role", [
    ("introduction", "lead_writer"), ("discussion", "lead_writer"), ("conclusion", "lead_writer"),
    (UNIT.section_type, "writer")])
def test_who_writes_the_parts_that_speak_of_the_whole_survey(monkeypatch, kind, role):
    """Sono poche, e possono andare a un modello più caro; le frasi le corregge quello di tutte."""
    asked = []
    text = section(f"{GOOD} It reaches 99% [P1.s1].")
    llm = Llm(writer=text, revision=["<w3></w3>"])
    monkeypatch.setattr(writer, "get_llm", lambda who: asked.append(who) or llm)
    monkeypatch.setattr(writer.settings.openrouter, "role_models", {"lead_writer": "big/model"})
    written = writer.write_section(UNIT.model_copy(update={"section_type": kind}), MATERIAL)
    assert asked == [role, "reviser"]
    assert written.led_by == ("big/model" if role == "lead_writer" else "")


@pytest.mark.parametrize("refusal", [LLMRefusal("moderato"), "I cannot help with attacks.",
                                     RuntimeError("troncata")])
def test_who_refuses_one_of_them_is_not_asked_for_the_others(monkeypatch, caplog, refusal):
    """Il materiale è lo stesso, e un rifiuto costa quanto una risposta: le scrivono gli altri."""
    asked = []
    big, small = Llm(writer=[refusal]), Llm(writer=section(GOOD) * 3)
    monkeypatch.setattr(writer, "get_llm", lambda who: asked.append(who) or (
        big if who == "lead_writer" else small))
    monkeypatch.setattr(writer.settings.openrouter, "role_models", {"lead_writer": "big/model"})
    parts = [UNIT.model_copy(update={"key": kind, "section_type": kind})
             for kind in ("introduction", "abstract")]
    first = writer.write_section(parts[0], MATERIAL, outline=parts)
    assert (first.led_by, asked) == ("", ["lead_writer", "writer"])
    assert "GuardX blocks 47%" in first.text and "big/model non ha scritto" in caplog.text
    asked.clear()
    assert writer.led("testo", writer._SECTION, parts, {"introduction": first}) == ""
    assert asked == []  # e senza una parte già scritta da altri, sì
    assert writer.led("testo", re.compile("."), parts, {}) and asked == ["lead_writer"]


def test_a_refusal_is_remembered_by_the_run(monkeypatch, tmp_path):
    """Se il comando si ferma mentre gli altri scrivono la parte rifiutata, quella non c'è ancora:
    lo dice il registro delle chiamate, che una ripresa ritrova."""
    asked = []
    monkeypatch.setattr(writer, "get_llm", lambda who: asked.append(who) or Llm())
    monkeypatch.setattr(writer.settings.openrouter, "role_models", {"lead_writer": "big/model"})
    call_log.configure("w", tmp_path / "calls.jsonl")
    try:
        for role, error, again in (("lead_writer", LLMUnavailable("giù"), True),
                                   ("writer", LLMRefusal("moderato"), True),
                                   ("lead_writer", LLMRefusal("moderato"), False)):
            call_log.record_call(kind="chat", role=role, model_requested="m", started=0.0,
                                 error=error)
            assert bool(writer.led("testo", re.compile("."), [], {})) is again
        assert asked == ["lead_writer"] * 2
    finally:
        call_log.deactivate()


@pytest.mark.parametrize("refusal", [LLMRefusal("moderato"), "I cannot help with attacks.",
                                     RuntimeError("troncata")])
def test_who_does_not_want_to_write_leaves_it_to_who_corrects(monkeypatch, caplog, refusal):
    """Un modello moderato può rifiutare una sezione sugli attacchi: la scrive l'altro. Se è lo
    stesso modello, la sezione non c'è."""
    llms = {"writer": Llm(writer=[refusal]), "reviser": Llm(writer=section(GOOD))}
    monkeypatch.setattr(writer, "get_llm", lambda role: llms[role])
    monkeypatch.setattr(writer.settings.openrouter, "role_models", {"writer": "big/model"})
    written = writer.write_section(UNIT, MATERIAL)
    assert "GuardX blocks 47%" in written.text and "big/model non ha scritto" in caplog.text
    assert llms["writer"].seen == llms["reviser"].seen[:1]

    monkeypatch.setattr(writer.settings.openrouter, "role_models", {})
    llms["writer"] = Llm(writer=[refusal])
    with pytest.raises(RuntimeError, match="moderato|non ha il testo|troncata"):
        writer.write_section(UNIT, MATERIAL)


def test_what_is_wrong_is_corrected_at_once(say):
    """Un numero inventato e un merito altrui: il modello rifà quelle frasi, il resto non cambia."""
    text = f"{GOOD} It reaches 99% [P1.s1]. {GENERAL} The suffix reaches 88% [P1.s2]."
    llm = say(writer=section(text), revision=[
        "<w1>Rewritten without being asked [P1.s1].</w1>\n"
        "<w3>It reaches 47% [P1.s1].</w3>\n<w5></w5>"])
    written = writer.write_section(UNIT, MATERIAL)
    assert written.text == (
        "GuardX blocks 47% of prompts [Rossi_2021_P1]. Suffixes transfer [Rossi_2022_P2]. "
        f"It reaches 47% [Rossi_2021_P1]. {GENERAL}")
    assert (written.iteration, written.defects) == (1, [])
    first, second = (prompt for _, prompt in llm.seen)
    assert "<w3>It reaches 99% [P1.s1].</w3>" in second
    assert "- w3: 99: not in the sentences that it cites" in second
    assert "- w5: s2 of P1: marked R" in second
    # Stesso inizio: il provider non fa ripagare il materiale.
    head = first[:first.index("## The rest of the survey")]
    assert MATERIAL.text in head and second.startswith(head)


@pytest.mark.parametrize("kind, block", [
    ("introduction", "WRITER_INTRODUCTION"), ("discussion", "WRITER_CHALLENGES"),
    ("conclusion", "WRITER_CONCLUSION"), ("body", None)])
def test_the_parts_about_the_whole_survey_know_what_they_do(say, monkeypatch, kind, block):
    """Chi introduce o conclude non fa ciò che fa una sottosezione: anche quando corregge."""
    llm = say(writer=section(f"{GOOD} It reaches 99% [P1.s1]."))
    monkeypatch.setattr(writer.settings.openrouter, "role_models", {"lead_writer": "big/model"})
    writer.write_section(UNIT.model_copy(update={"section_type": kind}), MATERIAL)
    parts = {name: get_prompt(name) for name in writer._PARTS.values()}
    assert len(llm.seen) == 2
    for _, prompt in llm.seen:
        assert [name for name, text in parts.items() if text in prompt] == [block] * bool(block)
        # Gli argomenti di queste parti, uno per sezione del survey, servono solo alla ricerca.
        assert ("**Topics:** as above\n" in prompt) is bool(block)


@pytest.mark.parametrize("papers, there", [(0, False), (3, False), (4, True)])
def test_a_table_only_where_there_are_papers_to_compare(say, papers, there):
    """L'introduzione e le sfide aperte non hanno paper loro: rifarebbero le tabelle del corpo."""
    llm = say(writer=section(GOOD))
    many = material(*(source(n, ("O", "It works.")) for n in range(1, 6)))
    writer.write_section(UNIT.model_copy(update={
        "papers": [f"arxiv:{n}" for n in range(papers)]}), many)
    assert len(llm.asked("row")) == papers * there
    assert there or "After the section comes a table" not in llm.seen[0][1]


def test_what_is_hard_to_read_is_said_once_and_costs_no_sentence(say):
    """Solo alla prima stesura; la frase è giusta, e una correzione che la toglie non vale."""
    under, falls = "Under D2 GuardX blocks 47% of prompts [P1.s1].", "Suffixes transfer [P2.s1]."
    llm = say(writer=section(f"{under} {falls}"), revision=["<w1></w1>"])
    written = writer.write_section(UNIT, MATERIAL)
    assert "- w1: D2 is a label of the paper" in llm.asked("revision")[0]
    assert "Under D2 GuardX blocks 47% of prompts" in written.text
    back = written.model_copy(update={"defects": [Defect(sentence=2, said="it is vague")]})
    writer.write_section(UNIT, MATERIAL, back)
    assert "a label of the paper" not in llm.asked("revision")[1]


def test_the_first_draft_is_read_as_a_whole_before_it_is_judged(say, read_twice):
    """Chi rivede trova un difetto vero, il lettore una frase che non capisce e un capoverso senza
    un esito: il Writer li corregge insieme. Poi si rilegge ciò che ha corretto: qui va bene."""
    text = f"{GOOD} {GENERAL} {GENERAL}"
    llm = say(writer=section(text), editor=['{"issues": [{"sentence": "w4", "problem": "again"}]}'],
              reader=['{"issues": [{"sentence": "w1", "problem": "47% of what?"}, '
                      '{"sentence": "w2", "problem": "Which models?"}], '
                      '"paragraphs": [{"sentence": "w4", "problem": "Which one to choose?"}]}'],
              revision=["<w1></w1><w2>Suffixes transfer to other models [P2.s1].</w2><w4></w4>"
                        "<add after=\"w4\">The two can be used together.</add>"])
    before = SectionDraft(section_key="b", title="Before").rewritten("SmoothLLM and GuardX differ.")
    outline = [UNIT.model_copy(update={"key": "b", "title": "Before"}), UNIT]
    written = writer.write_section(UNIT, MATERIAL, outline=outline, sections={"b": before})
    # La frase che il lettore non capisce resta, se la correzione la toglie; l'altra no.
    assert written.text == (
        "GuardX blocks 47% of prompts [Rossi_2021_P1]. Suffixes transfer to other models "
        f"[Rossi_2022_P2]. {GENERAL} The two can be used together.")
    assert sorted(who for who, _ in llm.seen) == [
        "editor", "editor", "reader", "reader", "revision", "writer"]
    (asked,), (read, again) = llm.asked("revision"), llm.asked("reader")
    assert "to other models" in again and "to other models" not in read
    assert "- w4: again.\n" in asked and "- w1: a reader who has not seen the papers" in asked
    assert "- the whole section: the paragraph that ends with w4" in asked
    assert "in the sections before:** GuardX\n" in read  # ha due maiuscole, ed è già comparso
    writer.write_section(UNIT, MATERIAL, written.model_copy(update={"defects": [
        Defect(sentence=2, said="it is vague")]}))
    assert len(llm.asked("reader")) == len(llm.asked("editor")) == 2  # solo la prima stesura


def test_a_first_draft_is_corrected_twice_at_most(say, read_twice):
    """La seconda volta si guarda il testo corretto, anche ciò che si vede senza un modello."""
    again = '{"issues": [{"sentence": "w1", "problem": "It repeats itself."}]}'
    llm = say(writer=section(GOOD), editor=[again] * 9, revision=[
        "<w1>GuardX blocks 99% of prompts [P1.s1].</w1>",
        "<w1>GuardX blocks 47% of the prompts [P1.s1].</w1>"])
    written = writer.write_section(UNIT, MATERIAL)
    assert written.text.startswith("GuardX blocks 47% of the prompts [Rossi_2021_P1].")
    assert written.iteration == 1
    assert [len(llm.asked(who)) for who in ("reader", "editor", "revision")] == [2, 2, 2]
    second = llm.asked("revision")[1]
    assert "<w1>GuardX blocks 99% of prompts" in second and "- w1: 99: not in the sent" in second


def test_a_correction_that_changes_nothing_is_the_last(say, read_twice):
    llm = say(writer=section(GOOD), reader=[
        '{"issues": [{"sentence": "w1", "problem": "47% of what?"}]}'] * 9)
    assert writer.write_section(UNIT, MATERIAL).iteration == 1
    assert [len(llm.asked(who)) for who in ("reader", "revision")] == [1, 1]


@pytest.mark.parametrize("papers, asked", [
    (["doi:1", "doi:2"], "develop the points that it makes"),
    ([], "add a point that the body makes, with papers that it does not cite yet")])
def test_a_short_first_draft_grows_before_it_is_judged(say, monkeypatch, papers, asked):
    """Dopo i giudici si allungherebbe senza che nessuno guardi se si ripete."""
    monkeypatch.setattr(settings.agents, "critic_two_pass", True)
    monkeypatch.setattr(settings.agents, "min_citations_per_section", 2)
    monkeypatch.setattr(settings.openrouter, "role_models", {"lead_writer": "big/model"})
    llm = say(writer=section(GOOD), revision=[f'<add after="w2">{GENERAL * 20}</add>'])
    writer.write_section(UNIT.model_copy(update={
        "papers": papers, "section_type": "body" if papers else "conclusion"}), MATERIAL)
    first = llm.asked("revision")[0]
    assert "- the whole section: it has 7 words of prose and should have about 100: " in first
    assert asked in first


def test_a_name_without_its_source_is_corrected_at_once(say):
    guard, other = (MATERIAL.sources[n] for n in (1, 2))
    llm = say(writer=section("GuardX resists GCG [P1.s1]."),
              revision=["<w1>GuardX resists GCG [P2.s1].</w1>"])
    written = writer.write_section(UNIT, material(guard, other._replace(name="GCG")))
    assert "it names GCG, the work of P2" in llm.asked("revision")[0]
    assert "[Rossi_2022_P2]" in written.text


@pytest.mark.parametrize("answer", ["", "I am sorry.", RuntimeError("troncata")])
def test_a_correction_that_does_not_come_leaves_the_text(say, answer):
    say(writer=section(f"{GOOD} It reaches 99% [P1.s1]."), revision=[answer])
    assert "It reaches 99% [Rossi_2021_P1]." in writer.write_section(UNIT, MATERIAL).text


def test_a_revision_starts_from_the_defects(say):
    llm = say(revision=["<w2>They move to other models [P2.s1].</w2>"
                        "<add after=\"w2\">They also differ.</add>"])
    before = SectionDraft(section_key="a", title="Attacks", iteration=1,
                          skipped={"Rossi_2023_P3": "why"},
                          status=SectionStatus.NEEDS_REVISION, defects=[
                              Defect(said="it has 9 words"),
                              Defect(sentence=2, said=(
                                  "[Rossi_2022_P2].s1 does not support it: [1] is «x»"))
                          ]).rewritten(writer.draft.mark(GOOD, MATERIAL.sources))
    after = writer.write_section(UNIT, MATERIAL, before)
    assert after.text == ("GuardX blocks 47% of prompts [Rossi_2021_P1]. They move to other models "
                          "[Rossi_2022_P2]. They also differ.")
    assert (after.iteration, after.status, after.defects, after.skipped) == (
        2, SectionStatus.DRAFTED, [], {"Rossi_2023_P3": "why"})
    assert before.iteration == 1 and len(before.defects) == 2  # non si tocca
    (prompt,) = llm.asked("revision")
    assert len(llm.seen) == 1
    assert ("- the whole section: it has 9 words\n"
            "- w2: P2.s1 does not support it: [1] is «x»") in prompt


def test_the_last_correction_says_so(say, monkeypatch):
    """Dopo, ciò che ha un difetto si toglie: una riga di tabella con tutto il suo paper."""
    monkeypatch.setattr(settings.agents, "max_writer_iterations", 3)
    llm = say(writer=section(GOOD), revision=["", ""])
    back = writer.write_section(UNIT, MATERIAL).model_copy(update={
        "defects": [Defect(sentence=2, said="it is vague")]})
    for iteration in (1, 2):
        writer.write_section(UNIT, MATERIAL, back.model_copy(update={"iteration": iteration}))
    assert ["- w2: it is vague" in asked for asked in llm.asked("revision")] == [True, True]
    assert ["This is the last correction" in one for one in llm.asked("revision")] == [False, True]


@pytest.mark.parametrize("answer", ["", "no tags at all", "<section>\n\n</section>",
                                    "<section>\n### Only a title\n</section>"])
def test_an_answer_without_a_section(say, answer):
    say(writer=[answer])
    with pytest.raises(RuntimeError, match="non ha il testo"):
        writer.write_section(UNIT, MATERIAL)


def test_a_section_without_enough_papers_is_not_asked(say):
    llm = say()
    thin = material(source(1), source(2)._replace(said={}))
    with pytest.raises(RuntimeError, match="1 opere da citare, ne servono 2"):
        writer.write_section(UNIT, thin)
    assert llm.seen == []


# ============================================================================
# Il nodo
# ============================================================================

def outline(*keys: str, **fields) -> list[dict]:
    return [UNIT.model_copy(update={"key": key, "order": n, **fields}).to_dict()
            for n, key in enumerate(keys)]


def drafted(key: str, **fields) -> dict:
    return SectionDraft(section_key=key, title="Attacks", **{
        "status": SectionStatus.VERIFIED, "iteration": 1, **fields}).rewritten(
            f"What {key} says.").to_dict()


def test_the_node_writes_what_is_missing_and_corrects_what_came_back(say, monkeypatch):
    monkeypatch.setattr(settings.agents, "max_writer_iterations", 3)
    llm, found = say(), FakeEvidence()
    units = [*outline("new", "good", "back", "stuck", "waits"),
             *outline("abstract", section_type="abstract"), *outline("part", section_type="part")]
    back = {"status": SectionStatus.NEEDS_REVISION, "defects": [Defect(said="too short")]}
    out = writer.write({"outline": units, "metadata": {"kept": 1}, "sections": {
        "good": drafted("good"), "back": drafted("back", **back),
        "stuck": drafted("stuck", iteration=3, **back),
        "waits": drafted("waits", status=SectionStatus.DRAFTED)}}, evidence=found)
    assert {key: one["iteration"] for key, one in out["sections"].items()} == {"new": 1, "back": 2}
    assert found.units == ["new", "back"] and found.owns == ["back"]  # ciò che cita le resta
    assert [who for who, _ in llm.seen] == ["writer", "revision"]
    assert out["errors"] == []
    assert out["metadata"] == {"kept": 1, "writer_model": settings.openrouter.chat_model}


def test_who_sums_up_gets_the_body_as_it_is_now(say):
    """Tutto il corpo, anche le sezioni che c'erano già, e niente altro."""
    say()
    found = FakeEvidence()
    units = [*outline("introduction", papers=[]), *outline("new", "good"),
             *outline("conclusion", papers=[])]
    writer.write({"outline": units, "sections": {"good": drafted("good")}}, evidence=found)
    assert found.bodies == {"new": [], "conclusion": ["new", "good"],
                            "introduction": ["new", "good"]}


def test_the_next_section_does_not_wait_for_the_corrections(monkeypatch):
    """``b`` si scrive mentre ``a`` si corregge, e ne legge la prima stesura; chi parla di tutto il
    survey aspetta che il corpo sia finito, e lo legge corretto."""
    begun, read = threading.Event(), []

    class Slow(Llm):
        def _answer(self, prompt):
            who, answer = super()._answer(prompt)
            if who == "revision":
                assert begun.wait(20)
                return who, "<w1>Corrected [P1.s1].</w1>"
            if "**Title:** Second" in prompt:
                begun.set()
            text = "First draft reaches 99% [P1.s1]."
            return who, answer if "**Title:** Last" in prompt else f"<section>{text}</section>"

    class Reads(FakeEvidence):
        def for_unit(self, unit, body=(), own=None):
            read.append([one.text for one in body])
            return super().for_unit(unit, body, own)

    llm = Slow()
    everywhere(monkeypatch, llm)
    units = [UNIT.model_copy(update={"key": key, "title": title, "papers": papers}).to_dict()
             for key, title, papers in (("a", "First", ["doi:1"]), ("b", "Second", ["doi:2"]),
                                        ("c", "Last", []))]
    out = writer.write({"outline": units}, evidence=Reads())
    assert out["errors"] == [] and list(out["sections"]) == ["a", "b", "c"]
    first, second, last = llm.asked("writer")
    assert "First draft reaches 99%" in second and "First draft" not in last
    assert read == [[], [], ["Corrected [Rossi_2021_P1]."] * 2]


def test_the_parts_about_the_whole_survey_wait_for_a_first_draft_only(monkeypatch):
    """La seconda si scrive mentre la prima si corregge, e sa che cosa ha già portato."""
    begun = threading.Event()

    class Slow(Llm):
        def _answer(self, prompt):
            who, answer = super()._answer(prompt)
            if who == "revision":
                assert begun.wait(20)
                return who, "<w1>Corrected [P1.s1].</w1>"
            if "**Title:** Last" in prompt:
                begun.set()
            first = "**Title:** First" in prompt
            return who, "<section>First draft reaches 99% [P1.s1].</section>" if first else answer

    llm = Slow()
    everywhere(monkeypatch, llm)
    units = [UNIT.model_copy(update={"key": title, "title": title, "papers": []}).to_dict()
             for title in ("First", "Last")]
    out = writer.write({"outline": units}, evidence=FakeEvidence())
    assert out["errors"] == [] and list(out["sections"]) == ["First", "Last"]
    assert "First draft reaches 99%" in llm.asked("writer")[1]


def chapters(*keys: str) -> list[dict]:
    """Il corpo in capitoli («a1», «a2», «b1»: ``a`` e ``b``), e una sezione che parla di tutto."""
    return [UNIT.model_copy(update={"key": key, "title": key, "order": n, **fields}).to_dict()
            for n, (key, fields) in enumerate([
                *((key, {"parent_key": key[0]}) for key in keys), ("last", {"papers": []})])]


def test_chapters_are_drafted_together_and_their_sections_in_order(monkeypatch):
    """La prima di ogni capitolo insieme alle altre; la seconda legge la prima; chi parla di tutto
    il survey le aspetta tutte."""
    together, running, most = threading.Barrier(2, timeout=20), [], []

    class Meets(Llm):
        def _answer(self, prompt):
            who, answer = super()._answer(prompt)
            if who != "writer":
                return who, answer
            title = re.search(r"^\*\*Title:\*\* (\w+)$", prompt, re.M)[1]
            running.append(title)
            most.append(sorted(running))
            if title in ("a1", "b1"):
                together.wait()  # insieme: se no qui ci si ferma
            running.remove(title)
            return who, f"<section>So says {title} of it all [P1.s1].</section>"

    llm = Meets()
    everywhere(monkeypatch, llm)
    found = FakeEvidence()
    out = writer.write({"outline": chapters("a1", "a2", "a3", "b1", "b2")}, evidence=found)
    assert out["errors"] == [] and list(out["sections"]) == ["a1", "a2", "a3", "b1", "b2", "last"]
    assert {len({title[0] for title in some}) for some in most if len(some) > 1} == {2}
    asked = {re.search(r"^\*\*Title:\*\* (\w+)$", one, re.M)[1]: one
             for one in llm.asked("writer")}
    assert "So says a1" in asked["a2"] and "So says a2" in asked["a3"]
    assert "So says b1" in asked["b2"] and "So says a1" not in asked["b1"]
    assert found.units[-1] == "last" and found.bodies["last"] == ["a1", "a2", "a3", "b1", "b2"]


def test_of_two_chapters_that_say_the_same_only_one_changes(monkeypatch, read_twice):
    """Scritte insieme, non si sono lette: si vede quando si rileggono, e tocca a chi è arrivata
    dopo. L'altra resta com'è, anche se quando si rilegge le ha tutte e due davanti."""
    said, arrived = "Attacks have a common shape and all start from the prompt", threading.Event()

    class Meets(Llm):
        def _answer(self, prompt):
            who, answer = super()._answer(prompt)
            if who == "reader":
                arrived.set()
            elif who == "writer" and "**Title:** a1\n" in prompt:
                assert arrived.wait(20)
            elif who == "revision":
                return who, "<w1>Here it is another matter [P1.s1].</w1>"
            return (who, answer) if who != "writer" else (
                who, f"<section>{said} [P1.s1].</section>")

    llm = Meets()
    everywhere(monkeypatch, llm)
    out = writer.write({"outline": chapters("a1", "b1")[:2]}, evidence=FakeEvidence())
    assert [out["sections"][key]["text"].startswith(said) for key in ("a1", "b1")] == [False, True]
    assert re.findall(r"- w1: (.*? already says the same)", "\n".join(llm.asked("revision"))) == [
        '"b1" already says the same']


def test_a_section_is_saved_while_the_next_is_written(monkeypatch):
    """Uno spegnimento secco durante una prima stesura non perde quelle già finite."""
    saved, seen = threading.Event(), []

    class Saves(Store):
        def save_section(self, key, section, outline):
            super().save_section(key, section, outline)
            saved.set()

    class Waits(Llm):
        def _answer(self, prompt):
            if "**Title:** b\n" in prompt:
                seen.append(saved.wait(20))
            return super()._answer(prompt)

    everywhere(monkeypatch, Waits())
    monkeypatch.setattr(writer.run_checkpoints, "active", lambda: Saves(False))
    units = [UNIT.model_copy(update={"key": key, "title": key}).to_dict() for key in "ab"]
    assert list(writer.write({"outline": units}, evidence=FakeEvidence())["sections"]) == ["a", "b"]
    assert seen[0] is True


@pytest.mark.parametrize("stop", [LLMUnavailable("giù"), BudgetExhausted("finito")])
@pytest.mark.parametrize("twice", [False, True])
def test_one_that_stops_the_command_loses_no_finished_section(monkeypatch, stop, twice):
    """``a`` si ferma mentre ``b`` si corregge e ``c`` si scrive: ``b``, pagata, si salva, anche se
    non si potrà rileggere una seconda volta."""
    monkeypatch.setattr(settings.agents, "critic_two_pass", twice)
    monkeypatch.setattr(SectionOutline, "min_words", 0)
    meter = cost_meter.CostMeter(1.0)
    monkeypatch.setattr(cost_meter, "_active", meter)
    correcting, broken = threading.Event(), threading.Event()

    class Broken(Llm):
        def complete(self, prompt, *args, **kwargs):
            who, _ = self._answer(prompt)
            if meter._stopped:  # come ``CostMeter.hold``
                raise CancelledError
            if who == "revision" and "**Title:** a\n" in prompt:
                assert correcting.wait(20)
                broken.set()
                raise stop
            if who == "revision":
                correcting.set()
                while not meter._stopped:
                    time.sleep(0.01)
            elif "**Title:** c\n" in prompt:
                assert broken.wait(20)
            return super().complete(prompt)

    everywhere(monkeypatch, Broken(writer=section(f"{GOOD} It reaches 99% [P1.s1].") * 3))
    store = Store(False)
    monkeypatch.setattr(writer.run_checkpoints, "active", lambda: store)
    units = [UNIT.model_copy(update={"key": key, "title": key}).to_dict() for key in "abcd"]
    with pytest.raises(type(stop)):
        writer.write({"outline": units}, evidence=FakeEvidence(*MATERIAL.sources.values()))
    assert list(store.saved) == ["b"] and store.saved["b"]["iteration"] == 1


def test_a_paper_that_nobody_mentions_is_asked_for(say):
    """Assegnato, citabile, e il testo non ne parla: si aggiunge, o si dice perché no."""
    answer = f"<section>GuardX blocks 47% of prompts [P1.s1]. {GENERAL}</section>"
    llm = say(writer=[answer, answer], revision=[
        "<add after=\"w1\">Suffixes transfer [P2.s1].</add>",
        "Nothing to add.\n<skipped>\n- **P2**: it is about\n vision.\nP9: no\n</skipped>"])
    added, left = (writer.write_section(UNIT, MATERIAL) for _ in range(2))
    assert "- the whole section: it does not cite P2, assigned to it" in llm.asked("revision")[0]
    assert added.text == ("GuardX blocks 47% of prompts [Rossi_2021_P1]. Suffixes transfer "
                          f"[Rossi_2022_P2]. {GENERAL}") and added.skipped == {}
    assert left.skipped == {"Rossi_2022_P2": "it is about"}
    assert left.unique_citation_keys() == {"Rossi_2021_P1"}


@pytest.mark.parametrize("said, left", [
    ("P1: about vision", {1: "about vision"}),
    ("- **P1**: about vision\n- **P2**: a survey", {1: "about vision", 2: "a survey"}),
    ("P1, P2: about vision", {1: "about vision", 2: "about vision"}),
    ("P1 and P2 are about vision", {1: "are about vision", 2: "are about vision"}),
    ("P1–P3: about vision", dict.fromkeys((1, 2, 3), "about vision")),
    ("P1: off topic; P2: a survey. P3 – old", {1: "off topic", 2: "a survey", 3: "old"}),
    ("P1: weaker. P2 already covers it", {1: "weaker. [Rossi_2022_P2] already covers it"}),
    ("P1: same as P2", {1: "same as [Rossi_2022_P2]"}),
    ("1. P1: off topic", {1: "off topic"}), ("Paper P1: off topic", {1: "off topic"}),
    ("P1:\nP2: off topic", {2: "off topic"}),  # del primo non dice perché
    ("P1, P2", {}), ("P12: off topic", {}), ("none", {}),
])
def test_who_is_left_out_and_why(said, left):
    sources = {n: source(n) for n in (1, 2, 3)}
    assert writer._skipped(f"<skipped>{said}</skipped>", sources) == {
        sources[n].key: why for n, why in left.items()}


def test_a_method_seen_only_in_another_section(say):
    """Il digest non è una fonte."""
    llm = say(writer=[f"<section>{GOOD} SmoothLLM changes the characters. {GENERAL}</section>"])
    writer.write_section(UNIT, MATERIAL, sections={"b": SectionDraft(
        section_key="b").rewritten("SmoothLLM reads GuardX twice [Rossi_2020_P7:s1].")})
    assert "- w3: it names SmoothLLM, which the material" in llm.asked("revision")[0]


def test_a_section_knows_the_others(say, monkeypatch):
    """Il corpo prima, l'introduzione alla fine; ognuna legge ciò che c'è già."""
    monkeypatch.setattr(settings.agents, "min_citations_per_section", 1)
    units = [*outline("introduction", papers=[]), *outline("a", "b")]
    for unit, title in zip(units, ("Introduction", "Attacks", "Defenses")):
        unit["title"] = title
    llm = say(writer=[f"<section>{text}</section>" for text in (
        "Attacks have a common shape and all start from the prompt [P1.s1]. Rossi et al. go on "
        "[P2.s1].",
        "Attacks have a common shape and all start from the prompt [P2.s1]. Rest [P1.s1]. It moves "
        "(see \"Attacks\"). It stays (see \"Nothing\").",
        "All of it is new [P1.s1] here [P2.s1].")], revision=["<w1>Not so here [P2.s1].</w1>"])
    short = [("O", "One.")], [("O", "Two.")]
    out = writer.write({"outline": units}, evidence=FakeEvidence(*(
        source(n, *said, authors=["Anna Rossi"]) for n, said in enumerate(short, start=1))))
    first, second, last = llm.asked("writer")
    assert "What they say" not in first and "- Attacks (this section)" in first
    assert "- **Attacks**: Attacks have a common shape and all" in second
    assert "- **Attacks**" in last and "- **Defenses**: Not so here." in last
    assert "- Introduction (this section)" in last
    assert out["sections"]["b"]["text"] == (
        "Not so here [Rossi_2022_P2]. Rest [Rossi_2021_P1]. It moves (see \"Attacks\"). It stays.")


def test_a_section_written_later_knows_those_of_before(say):
    llm = say()
    writer.write({"outline": outline("a", "b", "c"), "sections": {"a": drafted("a")}},
                 evidence=FakeEvidence())
    assert ["What a says." in prompt for prompt in llm.asked("writer")] == [True, True]
    assert "One study has something to say here." in llm.asked("writer")[1].split(
        "### What they say")[1]


def test_a_section_that_fails_does_not_stop_the_others(say):
    say(writer=["nothing", *section(GOOD.replace("GuardX", "It").replace("47% of ", ""))])
    out = writer.write({"outline": outline("a", "b")}, evidence=FakeEvidence(
        source(1, ("O", "It blocks prompts.")), source(2)))
    assert list(out["sections"]) == ["b"]
    assert out["errors"] == ["Sezione 'a' non scritta: la risposta non ha il testo della sezione"]


@pytest.mark.parametrize("who", ["writer", "whole"])
def test_an_unreachable_model_stops_the_command(say, read_twice, who):
    say(**{"writer": section(GOOD) * 2, who: [LLMUnavailable("giù")]})
    with pytest.raises(LLMUnavailable):
        writer.write({"outline": outline("a", "b")}, evidence=FakeEvidence(
            *MATERIAL.sources.values()))


class Store:
    """I checkpoint di un run; ``saved``: le sezioni che ha."""

    saving = True

    def __init__(self, resuming: bool, **saved: dict) -> None:
        self.resuming, self.saved, self.fault = resuming, saved, OSError("disco pieno")

    def load_sections(self, outline):
        return dict(self.saved)

    def save_section(self, key, section, outline):
        if key == "full":
            raise self.fault
        self.saved[key] = section


def test_the_whole_survey_is_read_before_the_judges(say, read_twice, monkeypatch):
    """Ciò che non torna fra due sezioni si ritocca, e non conta come un tentativo; poi si rilegge,
    al più una volta. Dopo i giudizi mai: ciò che cambia si ripagherebbe."""
    problem = json.dumps({"problems": [{"kind": "names", "sentence": "b.w2", "other": "a.w2",
                                        "problem": "two names", "change": "Use one"}]})
    llm = say(writer=section(GOOD) * 2, whole=[problem],
              revision=["<w2>Endings transfer [P2.s1].</w2><w1></w1>"])
    store, found = Store(False), FakeEvidence(*MATERIAL.sources.values())
    monkeypatch.setattr(writer.run_checkpoints, "active", lambda: store)
    state = {"outline": [UNIT.model_copy(update={"key": key, "title": key.upper()}).to_dict()
                         for key in "ab"]}
    out = writer.write(state, evidence=found)
    before, after = (out["sections"][key] for key in "ab")
    assert before["text"].endswith("Suffixes transfer [Rossi_2022_P2].")
    assert after["text"] == ("GuardX blocks 47% of prompts [Rossi_2021_P1]. Endings transfer "
                             "[Rossi_2022_P2].")
    assert (after["iteration"], after["status"], after["defects"]) == (1, "drafted", [])
    assert store.saved["b"] == after and found.owns == ["b"] and out["errors"] == []
    (prompt,) = llm.asked("revision")
    assert "- w2: whoever reads the whole survey stops here, because \"A\" says: " in prompt
    first, second = llm.asked("whole")
    assert "<b.w2>Suffixes transfer" in first and "<b.w2>Endings transfer" in second
    writer.write({**state, "sections": out["sections"], "verification_results": {"a": {}}},
                 evidence=found)
    assert len(llm.asked("whole")) == 2
    for more in ({}, {"whole": [problem], "revision": [""]}):  # niente è cambiato: non si rilegge
        llm = say(writer=section(GOOD) * 2, **more)
        writer.write(state, evidence=found)
        assert len(llm.asked("whole")) == 1


def test_a_section_that_cannot_be_retouched_stays(say, read_twice):
    problem = json.dumps({"problems": [{"sentence": "b.w2", "other": "a.w2", "problem": "x"}]})
    say(writer=section(GOOD) * 2, whole=[problem], revision=[TypeError("difetto")])
    out = writer.write({"outline": [UNIT.model_copy(update={"key": key}).to_dict()
                                    for key in "ab"]}, evidence=FakeEvidence(
        *MATERIAL.sources.values()))
    assert out["sections"]["a"]["text"] == out["sections"]["b"]["text"]
    assert out["errors"] == ["Sezione 'b' non ritoccata: difetto"]


def test_what_is_paid_stays_if_the_survey_cannot_be_read(say, read_twice, monkeypatch):
    """Senza le sezioni finite, il prossimo giro le riscriverebbe tutte."""
    def broken(*_):
        raise TypeError("difetto")

    say(writer=section(GOOD) * 2)
    monkeypatch.setattr(writer.critic_agent, "between", broken)
    out = writer.write({"outline": outline("a", "b")}, evidence=FakeEvidence(
        *MATERIAL.sources.values()))
    assert set(out["sections"]) == {"a", "b"}
    assert out["errors"] == ["Il survey intero non è stato riletto: difetto"]


def test_who_stops_the_command_while_the_survey_is_read_is_heard_at_once(
        say, read_twice, monkeypatch):
    """La lettura dura minuti: intanto non deve partire altro che si paga."""
    stopped, heard = threading.Event(), []

    def reading(*_):
        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
        heard.append(stopped.wait(20))

    say(writer=section(GOOD) * 2)
    monkeypatch.setattr(writer.critic_agent, "between", reading)
    monkeypatch.setattr(writer.cost_meter, "stop", stopped.set)
    before = signal.signal(signal.SIGINT, signal.default_int_handler)  # con «&» sarebbe ignorato
    try:
        with pytest.raises(KeyboardInterrupt):
            writer.write({"outline": outline("a", "b")}, evidence=FakeEvidence(
                *MATERIAL.sources.values()))
    finally:
        signal.signal(signal.SIGINT, before)
    assert heard == [True]


@pytest.mark.parametrize("fault", [OSError, ValueError, TypeError])
def test_every_section_is_saved_as_soon_as_it_is_written(say, monkeypatch, fault):
    say()
    store = Store(False, a=drafted("a", iteration=2))  # di un altro run: non si legge
    store.fault = fault("non si salva")
    monkeypatch.setattr(writer.run_checkpoints, "active", lambda: store)
    units = outline("a", "full", "back")
    back = drafted("back", status=SectionStatus.NEEDS_REVISION, defects=[Defect(said="short")])
    out = writer.write({"outline": units, "sections": {"back": back}}, evidence=FakeEvidence())
    assert set(out["sections"]) == {"a", "full", "back"} and out["errors"] == []
    assert {key: store.saved[key]["iteration"] for key in store.saved} == {"a": 1, "back": 2}


def test_a_section_that_failed_knows_those_saved_after_it(say, monkeypatch):
    llm = say()
    store = Store(True, after=drafted("after"))
    monkeypatch.setattr(writer.run_checkpoints, "active", lambda: store)
    out = writer.write({"outline": outline("failed", "after")}, evidence=FakeEvidence())
    assert set(out["sections"]) == {"failed", "after"}
    assert "What after says." in llm.asked("writer")[0]


def test_a_resumed_run_takes_the_sections_that_are_ahead(say, monkeypatch):
    llm = say()
    back = {"status": SectionStatus.NEEDS_REVISION, "defects": [Defect(said="too short")]}
    store = Store(True, lost=drafted("lost"), ahead=drafted("ahead", iteration=2),
                  behind=drafted("behind"), gone=drafted("gone"))
    monkeypatch.setattr(writer.run_checkpoints, "active", lambda: store)
    out = writer.write({"outline": outline("lost", "ahead", "behind"), "sections": {
        "ahead": drafted("ahead", **back), "behind": drafted("behind", **back)}},
        evidence=FakeEvidence())
    assert {key: one["iteration"] for key, one in out["sections"].items()} == {
        "lost": 1, "ahead": 2, "behind": 2}
    assert [who for who, _ in llm.seen] == ["revision"]  # solo quella rimasta indietro
