"""``write --reuse``: che cosa resta di un survey già scritto quando l'outline cambia, e che cosa si
riscrive."""

from __future__ import annotations

import json

import pytest

from paperhunter.agents import reuse
from paperhunter.agents import writer_agent as writer
from paperhunter.agents.draft import Defect
from paperhunter.agents.state import (
    SectionDraft,
    SectionOutline,
    SectionStatus,
    VerificationDetail,
    VerificationResult,
    create_initial_state,
    get_sections_from_state,
    get_verifications_from_state,
)
from paperhunter.config import settings
from paperhunter.errors import LLMUnavailable
from paperhunter.runs.checkpoints import (
    CheckpointStore,
    last_point,
    plan_sha256,
    store_for_listing,
)
from paperhunter.structure.methodology import SURVEYS
from tests.test_write_outline import _run_cli, out_dir  # noqa: F401 (fixture)
from tests.writing_fakes import FakeEvidence, Llm, everywhere, fake_evidence, source

SOURCES = [source(n) for n in range(1, 7)]
KEY = SOURCES[0].key
TEXT = f"One study says it [{KEY}:s1]. More is in (see \"Defenses\")."


def unit(key: str, title: str, *papers: str, **fields) -> SectionOutline:
    return SectionOutline(key=key, title=title, papers=list(papers), **{
        "description": "What it covers.", "key_topics": ["a topic"], "parent_key": "s1"} | fields)


def written(key: str, text: str = TEXT, status=SectionStatus.VERIFIED) -> SectionDraft:
    return SectionDraft(section_key=key, title="Old", iteration=4, status=status).rewritten(text)


def judged(key: str, **fields) -> VerificationResult:
    detail = {"citation_key": KEY, "evidence": [SOURCES[0].ref("s1")],
              "quotes": [SOURCES[0].said["s1"].text]} | fields
    return VerificationResult(section_key=key, passed=True, details=[VerificationDetail(**detail)])


OLD = [unit("s1_1", "Attacks", "arxiv:1", "arxiv:2"), unit("s1_2", "Defenses", "arxiv:3"),
       SectionOutline(key="conclusion", title="Conclusion", section_type="conclusion")]


def before(units=OLD, **sections) -> dict:
    sections = sections or {one.key: written(one.key) for one in units}
    return create_initial_state(units, sections, {}, {key: judged(key) for key in sections})


@pytest.fixture(autouse=True)
def bibliography(monkeypatch):
    """Le opere che mancano in bibliografia."""
    lacks: set[str] = set()
    monkeypatch.setattr(reuse, "uncovered", lambda cited: ", ".join(lacks & set(cited)))
    return lacks


def test_a_section_stays_while_what_is_asked_of_it_does_not_change():
    now = [unit("s1_1", "Something new", "arxiv:4"),
           unit("s2_1", "Attacks, again", "arxiv:2", "arxiv:1", target_length_words=300),
           *OLD[2:]]
    assert reuse.matching(now, before()) == {"s2_1": "s1_1"}  # titolo, posto e parole non contano
    for changed in ({"description": "Other."}, {"key_topics": ["other"]}, {"also": ["arxiv:9"]}):
        assert reuse.matching([unit("s1_1", "Attacks", "arxiv:1", "arxiv:2", **changed)],
                              before()) == {}
    assert reuse.matching([unit("s1_1", "Attacks", "arxiv:1")], before()) == {}


@pytest.mark.parametrize("status", [SectionStatus.DRAFTED, SectionStatus.NEEDS_REVISION])
def test_only_what_the_judges_accepted_stays(status):
    state = before(s1_1=written("s1_1", status=status), s1_2=written("s1_2"))
    assert reuse.matching(OLD, state) == {"s1_2": "s1_2"}


def test_the_section_on_other_surveys_follows_the_parts_of_this_one():
    """Dice che cosa copre questo survey, e nessun giudice legge quella frase: non ha citazioni."""
    old = [unit(SURVEYS, "Related Surveys", "arxiv:7", description="It covers: Attacks.")]
    now = [unit(SURVEYS, "Related Surveys", "arxiv:7", description="It covers: Attacks; Money.")]
    assert reuse.matching(now, before(old)) == {} != reuse.matching(old, before(old))
    # Chi la scrive legge tutto l'indice: anche una sottosezione può essere ciò che c'è in più.
    old, money = [*old, *OLD], unit("s1_2", "Money", "arxiv:8")
    assert reuse.matching(old, before(old)).keys() == {SURVEYS, "s1_1", "s1_2"}
    assert reuse.matching([*old[:2], money], before(old)) == {"s1_1": "s1_1"}


def test_what_stays_has_its_new_place_and_its_judgments():
    now = [unit("s3_1", "Protecting", "arxiv:3"), unit("s3_2", "Attacking", "arxiv:1", "arxiv:2")]
    kept = reuse.of(now, before(), FakeEvidence(*SOURCES))
    assert kept.sections.keys() == kept.results.keys() == {"s3_1", "s3_2"}
    assert kept.was == {"s1_1": "s3_2", "s1_2": "s3_1"}
    for key, title in (("s3_1", "Protecting"), ("s3_2", "Attacking")):
        one = kept.sections[key]
        assert (one.section_key, one.title, kept.results[key].section_key) == (key, title, key)
        assert one.status is SectionStatus.VERIFIED
    same = reuse.of(OLD, before(), FakeEvidence(*SOURCES)).sections["s1_1"]
    assert same.marked == TEXT


@pytest.mark.parametrize("others, link", [
    ([unit("s1_2", "Protecting", "arxiv:3")], ' (see "Protecting")'),  # ha cambiato titolo
    ([unit("s1_2", "Protecting", "arxiv:3"), unit("s1_3", "Defenses", "arxiv:8")],
     ' (see "Protecting")'),  # e il suo l'ha preso un'altra
    ([unit("s1_2", "Defenses", "arxiv:8")], ' (see "Defenses")'),  # si riscrive, ma c'è
    ([unit("s1_2", "Money", "arxiv:8")], "")])  # non c'è più
def test_a_link_follows_the_section_it_leads_to(others, link):
    one = reuse.of([OLD[0], *others], before(), FakeEvidence(*SOURCES)).sections["s1_1"]
    assert one.marked == TEXT.replace(' (see "Defenses")', link)
    assert one.status is SectionStatus.VERIFIED  # i giudici non leggono i rimandi


@pytest.mark.parametrize("title", ["## Attacks", "### 2.1 Attacks", "\n#### ATTACKS."])
def test_an_old_title_does_not_stay_at_the_top(title):
    state = before(s1_1=written("s1_1", f"{title}\n\n### Attacks by hand\n\n{TEXT}"),
                   s1_2=written("s1_2"))
    now = [unit("s1_1", "Attacking", "arxiv:1", "arxiv:2"), OLD[1]]
    assert reuse.of(now, state, FakeEvidence(*SOURCES)).sections["s1_1"].marked == (
        f"### Attacks by hand\n\n{TEXT}")


@pytest.mark.parametrize("changed", [
    {"quotes": ["What it said before."]}, {"evidence": [SOURCES[0].ref("s1"), SOURCES[1].ref("s1")],
                                           "quotes": [SOURCES[0].said["s1"].text, "Other."]}])
def test_a_source_that_says_something_else_takes_its_section_away(changed):
    state = before() | {"verification_results": {
        "s1_1": judged("s1_1", **changed).to_dict(), "s1_2": judged("s1_2").to_dict()}}
    assert reuse.of(OLD, state, FakeEvidence(*SOURCES)).sections.keys() == {"s1_2"}


def test_a_work_out_of_the_bibliography_takes_its_section_away(bibliography):
    bibliography.add(f"[{KEY}]")
    assert reuse.of(OLD, before(), FakeEvidence(*SOURCES)) == ({}, {}, {})


@pytest.mark.parametrize("kept, readings", [(["a"], 1), ([], 0)])
def test_what_is_new_is_read_with_the_whole_survey(monkeypatch, kept, readings):
    """Una sezione tenuta è già giudicata, ma con quelle nuove il survey nessuno l'ha letto."""
    read = []
    monkeypatch.setattr(settings.agents, "critic_two_pass", True)
    monkeypatch.setattr(writer.critic_agent, "between", lambda *_: read.append(1) or {})
    everywhere(monkeypatch, Llm())
    units = [unit(key, key.upper(), *(f"arxiv:{n}" for n in range(3)), target_length_words=100)
             for key in "ab"]
    state = create_initial_state(units, {"a": written("a")}, {"reused": kept}, {"a": judged("a")})
    out = writer.write(state, evidence=FakeEvidence(*SOURCES))
    assert set(out["sections"]) == {"b"} and len(read) == readings


def test_what_is_already_judged_is_not_retouched(monkeypatch, caplog):
    """Nessuno la rileggerebbe: il suo materiale oggi può essere un altro."""
    monkeypatch.setattr(settings.agents, "critic_two_pass", True)
    monkeypatch.setattr(writer.critic_agent, "between", lambda *_: {
        key: [Defect(sentence=1, said="it says the opposite")] for key in "ab"})
    everywhere(monkeypatch, Llm())
    units = [unit(key, f"Title {key}", "arxiv:1", target_length_words=100) for key in "ab"]
    state = create_initial_state(units, {"a": written("a")}, {"reused": ["a"]}, {"a": judged("a")})
    found = FakeEvidence(*SOURCES)
    assert set(writer.write(state, evidence=found)["sections"]) == {"b"}
    assert set(found.units) == {"b"}
    assert ("«Title a» è di un altro run e non si ritocca, ma la sua frase 1 non torna col resto: "
            "it says the opposite") in caplog.text


# ── dalla riga di comando ──

LONG = " ".join([f"Study {n} reports a distinct finding [P{n}.s1]." for n in range(1, 7)]
                + ["General remarks need no source."] * 130)


def outline_file(tmp_path, name: str, *units: tuple[str, list[int]]) -> str:
    path = tmp_path / name
    path.write_text(json.dumps({
        "schema": "outline/1", "map_sha": "0" * 64, "made_by": "model", "sections": [{
            "title": "Attacks", "description": "How models are attacked.", "units": [{
                "title": title, "description": f"About {papers}.", "topics": ["x"], "also": [],
                "papers": [f"arxiv:2001.0000{n}" for n in papers]} for title, papers in units]}]}))
    return str(path)


@pytest.fixture
def one(monkeypatch, tmp_path, fake_llm, out_dir):  # noqa: F811
    """Il run «one», finito, con due sottosezioni; quante richieste ha fatto."""
    fake_evidence(monkeypatch)
    fake_llm.response = lambda prompt: (
        f"<section>\n{LONG}\n</section>" if prompt.startswith("You are writing one section")
        and "The section is written." not in prompt else Llm()._answer(prompt)[1])
    path = outline_file(tmp_path, "one.json", ("Injection", [1, 2]), ("Leaks", [3, 4]))
    assert _run_cli(monkeypatch, "--run-id", "one", "write", "--outline", path, "--no-export") == 0
    paid = len(fake_llm.calls)
    fake_llm.calls.clear()
    return paid


def test_only_what_changed_is_paid_again(one, monkeypatch, tmp_path, capsys, fake_llm,
                                         out_dir):  # noqa: F811
    state = last_point(store_for_listing(out_dir / "runs" / "one"))[0].checkpoint.data
    second = outline_file(tmp_path, "two.json", ("Poison", [5]), ("Prompt Injection", [1, 2]))
    argv = ("write", "--outline", second, "--reuse", "one")
    assert _run_cli(monkeypatch, *argv, "--dry-run") == 0 and fake_llm.calls == []
    said = capsys.readouterr().out
    assert "restano 1 sottosezioni su 2" in said and "«Poison»" in said and "su 1 paper" in said
    evidence = fake_evidence(monkeypatch)
    assert _run_cli(monkeypatch, "--run-id", "two", *argv, "--no-export") == 0
    assert "s1_2" not in evidence.units  # quella che resta
    assert {"s1_1", "introduction", "conclusion", "open_challenges"} <= set(evidence.units)
    assert 0 < len(fake_llm.calls) < one

    again = last_point(store_for_listing(out_dir / "runs" / "two"))[0].checkpoint.data
    old, new = get_sections_from_state(state), get_sections_from_state(again)
    assert new["s1_2"].marked == old["s1_1"].marked and new["s1_2"].title == "Prompt Injection"
    assert get_verifications_from_state(again)["s1_2"].details == (
        get_verifications_from_state(state)["s1_1"].details) != []
    survey = (out_dir / "runs" / "two" / "survey" / "survey.md").read_text(encoding="utf-8")
    assert "### Prompt Injection" in survey and "Leaks" not in survey
    assert "1 section was kept from an earlier run, written and checked in the same way." in survey
    manifest = json.loads((out_dir / "runs" / "two" / "manifest.json").read_text())
    assert "reused" in json.dumps(manifest)


def test_a_stopped_one_goes_on_with_what_it_had_kept(one, monkeypatch, tmp_path, fake_llm,
                                                     out_dir):  # noqa: F811
    path = outline_file(tmp_path, "two.json", ("Injection", [1, 2]), ("Poison", [5]))
    answer = fake_llm.response

    def down(prompt):
        raise LLMUnavailable("giù")
    fake_llm.response = down
    assert _run_cli(monkeypatch, "--run-id", "two", "write", "--outline", path, "--reuse", "one",
                    "--no-export") == 3
    fake_llm.response = answer
    evidence = fake_evidence(monkeypatch)
    assert _run_cli(monkeypatch, "write", "--resume", "two", "--no-export") == 0
    assert "s1_1" not in evidence.units and "s1_2" in evidence.units
    old, new = (get_sections_from_state(last_point(store_for_listing(
        out_dir / "runs" / name))[0].checkpoint.data)["s1_1"].marked for name in ("one", "two"))
    assert old == new


@pytest.mark.parametrize("role, model, code", [
    ("writer", "new/model", 1), ("judge", "new/model", 1), ("lead_writer", "new/model", 0),
    ("council", "new/model", 1), ("judge", None, 1)])  # un giudice in più, uno in meno
def test_the_models_that_made_them_must_be_these(role, model, code, one, monkeypatch, tmp_path,
                                                 caplog, fake_llm, out_dir):  # noqa: F811
    """La metodologia dice chi ha scritto e chi ha giudicato, uno per ruolo."""
    if model:
        monkeypatch.setitem(settings.openrouter.role_models, role, model)
    else:
        monkeypatch.delitem(settings.openrouter.role_models, role)
    path = str(tmp_path / "one.json")
    assert _run_cli(monkeypatch, "write", "--outline", path, "--reuse", "one", "--dry-run") == code
    assert (f"altri modelli ({role}: " in caplog.text) == bool(code) and fake_llm.calls == []


def test_a_run_of_an_older_version(one, monkeypatch, tmp_path, caplog, fake_llm,
                                   out_dir):  # noqa: F811
    """``unlike`` una volta era una lista: quel run non si legge, e lo si dice."""
    for path in (out_dir / "runs" / "one" / "checkpoints").glob("*pipeline*.json"):
        saved = json.loads(path.read_text())
        for each in (outline := saved["data"]["outline"]):
            each["unlike"] = []
        saved["key"]["plan_sha256"] = plan_sha256(outline)
        path.write_text(json.dumps(saved))
    path = str(tmp_path / "one.json")
    assert _run_cli(monkeypatch, "write", "--outline", path, "--reuse", "one") == 1
    assert "una versione del programma che questa non sa leggere" in caplog.text
    assert "Traceback" not in caplog.text and fake_llm.calls == []


def test_with_nothing_to_keep_it_does_not_start(one, monkeypatch, tmp_path, caplog, fake_llm,
                                                out_dir):  # noqa: F811
    """Chi lo chiede vuole spendere poco: tutto da capo lo si chiede senza."""
    path = outline_file(tmp_path, "two.json", ("Poison", [5]), ("Money", [6]))
    assert _run_cli(monkeypatch, "write", "--outline", path, "--reuse", "one") == 1
    assert "togli --reuse" in caplog.text and fake_llm.calls == []


def test_a_run_that_cannot_be_reused_stops_before_everything(monkeypatch, tmp_path, caplog,
                                                             fake_llm, out_dir):  # noqa: F811
    path = outline_file(tmp_path, "one.json", ("Injection", [1, 2]))
    assert _run_cli(monkeypatch, "--run-id", "empty", "checkpoint", "list") == 0
    kept = CheckpointStore.for_run(out_dir / "runs" / "empty", "empty")
    kept.save_section("s1_1", written("s1_1").to_dict(), [])
    for run_id, said in (("missing", "non esiste"), ("empty", "non ha checkpoint della pipeline"),
                         ("", "id di run non valido")):
        caplog.clear()
        assert _run_cli(monkeypatch, "write", "--outline", path, "--reuse", run_id) == 1
        assert said in caplog.text and "comando non eseguito" in caplog.text
    caplog.clear()
    assert _run_cli(monkeypatch, "--run-id", "empty", "write", "--outline", path,
                    "--reuse", "empty") == 1
    assert "è il run di adesso" in caplog.text and len(kept.entries()) == 1
    said = _run_cli(monkeypatch, "write", "--resume", "empty", "--reuse", "one")
    assert "uno dei due" in str(said)
    assert fake_llm.calls == []
