"""Il Critic: ogni frase citata la dice davvero la sua fonte, e la sezione regge."""

from __future__ import annotations

import json
import re
import signal
import threading
import time
from concurrent.futures import CancelledError
from types import SimpleNamespace

import httpx
import openai
import pytest

from paperhunter.agents import assembler_agent
from paperhunter.agents import critic_agent as critic
from paperhunter.agents import draft as drafts
from paperhunter.agents.state import (
    SectionDraft,
    SectionOutline,
    SectionStatus,
    VerificationResult,
    create_initial_state,
    state_from_dict,
)
from paperhunter.config import settings
from paperhunter.errors import BudgetExhausted, LLMUnavailable
from paperhunter.llm import cost_meter
from paperhunter.llm.client import BadResponse
from paperhunter.models import VerificationStatus as Status
from paperhunter.runs import checkpoints as run_checkpoints
from tests.evaluation import harness
from tests.writing_fakes import GENERAL, FakeEvidence, Llm, everywhere, source

UNIT = SectionOutline(key="a", title="Attacks", target_length_words=100, papers=["doi:1", "doi:2"])
PART = SectionOutline(key="s1", title="Threats", section_type="part",
                      description="This section covers attacks.")
SOURCES = (source(1, ("O", "GuardX blocks 47% of prompts."), ("R", "GCG reaches 88%."),
                  ("O", "It needs no training.")),
           source(2, ("O", "Suffixes transfer to other models.")))
FILL = " ".join([GENERAL] * 8)
GOOD = f"GuardX blocks 47% of prompts [P1.s1]. Suffixes transfer [P2.s1]. {FILL}"


@pytest.fixture(autouse=True)
def three_drafts(monkeypatch):
    monkeypatch.setattr(settings.agents, "max_writer_iterations", 3)
    monkeypatch.setattr(settings.agents, "critic_two_pass", False)
    monkeypatch.setattr(settings.openrouter, "role_models", {})  # un giudice solo
    monkeypatch.setattr(critic, "_SECTIONS", 1)  # le risposte finte vanno in ordine
    monkeypatch.setattr(critic, "_TOGETHER", 1)


@pytest.fixture
def say(monkeypatch):
    def fake(**answers) -> Llm:
        llm = Llm(**answers)
        everywhere(monkeypatch, llm)
        return llm

    return fake


def named(monkeypatch) -> None:
    """La seconda fonte ha un nome, GCG."""
    monkeypatch.setitem(globals(), "SOURCES", (SOURCES[0], SOURCES[1]._replace(name="GCG")))


def draft(text: str, iteration: int = 1, **fields) -> SectionDraft:
    return SectionDraft(section_key="a", title="Attacks", status=SectionStatus.DRAFTED,
                        iteration=iteration, **fields).rewritten(
                            drafts.mark(text, FakeEvidence(*SOURCES).material.sources))


def verdicts(*statuses: str, reason: str = "because") -> str:
    return json.dumps([{"claim": n, "status": status, "confidence": 0.9, "reason": reason}
                       for n, status in enumerate(statuses, start=1)])


def verify(text: str, iteration: int = 1, previous=None, unit=UNIT):
    return critic.verify_section(unit, draft(text, iteration), FakeEvidence(*SOURCES), previous)


# ============================================================================
# Una sezione
# ============================================================================

def test_a_section_that_holds(say):
    llm = say()
    after, result = verify(GOOD)
    assert (after.status, after.defects) == (SectionStatus.VERIFIED, [])
    assert (result.passed, result.pass_rate, result.supported, result.total_citations,
            result.iteration) == (True, 1.0, 2, 2, 1)
    first, second = result.details
    assert first.claim_text == "GuardX blocks 47% of prompts [Rossi_2021_P1]."
    assert first.evidence == [f"{SOURCES[0].doc_id}:s1"]
    assert first.source_text_excerpt == "GuardX blocks 47% of prompts."
    assert first.source_chunk_id and first.source_chunk_id != second.source_chunk_id
    assert [who for who, _ in llm.seen] == ["critic"]


def test_what_the_judge_reads(say):
    llm = say()
    verify(f"GuardX blocks 47% of prompts [P1.s1, P1.s3], while suffixes transfer [P2.s1]. {FILL}")
    (prompt,) = llm.asked("critic")
    asked = prompt[prompt.index("### 1"):prompt.index("## How to decide")]
    one, two = asked.split("### 2")
    whole = "Claim: GuardX blocks 47% of prompts, while suffixes transfer."
    assert whole in one and whole in two
    assert ("Part to check: GuardX blocks 47% of prompts\nPaper: «Title 1», Anna Rossia, 2021"
            in one)
    assert "Part to check: while suffixes transfer.\nPaper: «Title 2», Anna Rossib, 2022" in two
    assert "Before it" not in asked
    assert ("Sentences it cites:\ns1 O: GuardX blocks 47% of prompts.\n"
            "s3 O: It needs no training.\nThe passages they come from:\n") in one
    assert "It continues." in one  # il resto del passaggio
    assert "GCG" not in asked


def test_the_judge_knows_who_it_is(say):
    llm = say()
    _, first = verify(f"GuardX is known. It is small. It needs no training [P1.s3]. {FILL}\n\n"
                      "| Name | Blocks |\n|---|---|\n| GuardX | 47% [P1.s1] |")
    (prompt,) = llm.asked("critic")
    assert "Before it: GuardX is known. It is small.\nClaim: It needs no training." in prompt
    assert "Before it: | Name | Blocks |\nClaim: | GuardX | 47% |" in prompt
    # La stessa frase dopo un'altra è un altro giudizio.
    verify(f"GCG is known. It needs no training [P1.s3]. {FILL}", iteration=2, previous=first)
    assert "Before it: GCG is known.\n" in llm.asked("critic")[1]


def test_a_sentence_with_a_visible_defect_is_not_judged(say):
    """Un merito altrui non passa nemmeno se il modello lo approverebbe, e non costa."""
    llm = say()
    after, result = verify(f"{GOOD} It reaches 88% [P1.s2]. GuardX blocks 99% [P1.s1].")
    assert [(one.sentence, one.said[:12]) for one in after.defects] == [
        (11, "s2 of [Rossi"), (12, "99: not in t")]
    assert (after.status, result.passed, result.total_citations) == (
        SectionStatus.NEEDS_REVISION, False, 2)
    assert "88%" not in "".join(llm.asked("critic"))


def test_a_section_does_not_talk_about_how_the_survey_is_made(say):
    say()
    after, _ = verify(f"{GOOD} The surveyed corpus comprises many prompts [P1.s1].")
    assert "«surveyed corpus» is about how this survey is made" in after.defects[0].said


def test_what_the_judge_refuses(say):
    say(critic=[verdicts("NOT_SUPPORTED", "partially supported")])
    after, result = verify(GOOD)
    assert [one.model_dump() for one in after.defects] == [
        {"sentence": 1, "said": "[Rossi_2021_P1].s1 does not support it: because"},
        {"sentence": 2, "said": "[Rossi_2022_P2].s1 supports it only in part: because"}]
    assert (result.passed, result.not_supported, result.partially_supported, result.pass_rate) == (
        False, 1, 1, 0.0)


@pytest.mark.parametrize("answer, judged", [
    ("```json\n" + verdicts("SUPPORTED", "SUPPORTED") + "\n```", 2),
    ("Thinking {a} first.\n" + verdicts("SUPPORTED", "SUPPORTED")[:-40], 1),
    ('{"results": ' + verdicts("SUPPORTED", "SUPPORTED") + "}", 2),
    (verdicts("SUPPORTED", "MAYBE"), 1),
    ('[{"claim": "1", "status": "SUPPORTED", "confidence": "high"}, {"claim": 7, '
     '"status": "SUPPORTED"}, {"claim": 2, "status": "SUPPORTED", "reason": null}]', 2),
    ('[{"Claim": "Claim 1", "Status": "supported"}, {"claim": 2.0, "status": "SUPPORTED", '
     '"confidence": 1' + "0" * 400 + "}]", 2),
    (verdicts("SUPPORTED", "SUPPORTED") + verdicts("SUPPORTED", "MAYBE"), 2),
    ("", 0), ("I cannot help with that.", 0), (RuntimeError("rifiuto"), 0),
])
def test_unusable_answers(say, answer, judged):
    """Ciò che manca si chiede da solo; ciò che manca ancora non è verificato."""
    llm = say(critic=[answer, "", ""])
    _, result = verify(GOOD)
    counts = (result.supported, result.source_not_found)
    assert counts == (judged, 2 - judged)
    assert len(llm.seen) == 1 + 2 - judged
    assert result.passed is (judged == 2)


def test_of_two_judgments_the_worst_one_counts(say):
    for some in (("SUPPORTED", "NOT_SUPPORTED"), ("NOT_SUPPORTED", "SUPPORTED")):
        say(critic=["".join(verdicts(status, "SUPPORTED") for status in some)])
        _, result = verify(GOOD)
        assert [one.status for one in result.details] == [Status.NOT_SUPPORTED, Status.SUPPORTED]


def test_a_citation_that_cannot_be_judged(say):
    say(critic=["", verdicts("SUPPORTED"), RuntimeError("rifiuto")])
    after, result = verify(GOOD)
    assert [one.said for one in after.defects] == [
        "[Rossi_2022_P2].s1: it could not be verified; say it more plainly, or remove it"]
    assert result.details[1].status is Status.SOURCE_NOT_FOUND
    # Un guasto, non un giudizio: da queste parole l'harness li conta a parte.
    assert result.details[1].reasoning == "Verification failed due to LLM error."


# ============================================================================
# Gli altri giudici
# ============================================================================

@pytest.fixture
def judges(monkeypatch):
    """Tanti giudici quante liste, ognuno con le sue risposte."""
    def fake(*answers: list) -> list[Llm]:
        llms = {role: Llm(critic=list(given))
                for role, given in zip(("critic", "judge", "council"), answers)}
        monkeypatch.setattr(settings.openrouter, "role_models", {
            role: f"{role}/model" for role in llms if role != "critic"})
        monkeypatch.setattr(critic, "get_llm", lambda role, **_: llms[role])
        return list(llms.values())

    return fake


def test_a_citation_needs_both_judges(judges):
    _, second = judges([verdicts("SUPPORTED", "NOT_SUPPORTED", reason="one")],
                       [verdicts("PARTIALLY_SUPPORTED", reason="two")])
    after, result = verify(GOOD)
    assert [one.said for one in after.defects] == [
        "[Rossi_2021_P1].s1 supports it only in part: two",
        "[Rossi_2022_P2].s1 does not support it: one"]
    assert [one.judged_by for one in result.details] == [["critic", "judge"], ["critic"]]
    (asked,) = second.asked("critic")  # solo ciò che il primo ha accettato
    assert "Claim: GuardX blocks" in asked and "Claim: Suffixes transfer" not in asked


def test_the_third_judge_reads_what_the_others_accept(judges):
    text = f"{GOOD} It needs no training [P1.s3]."
    _, second, third = judges([verdicts("SUPPORTED", "NOT_SUPPORTED", "SUPPORTED")],
                              [verdicts("SUPPORTED", "PARTIALLY_SUPPORTED", reason="two")],
                              [verdicts("NOT_SUPPORTED", reason="three")])
    after, result = verify(text)
    assert [(one.status, one.reasoning, one.judged_by) for one in result.details] == [
        (Status.NOT_SUPPORTED, "three", ["critic", "judge", "council"]),
        (Status.NOT_SUPPORTED, "because", ["critic"]),
        (Status.PARTIALLY_SUPPORTED, "two", ["critic", "judge"])]
    assert [len(re.findall(r"^Claim: ", llm.asked("critic")[0], re.M)) for llm in (
        second, third)] == [3, 2]  # con quella sbagliata apposta, che finora è passata
    assert result.silent_judges() == [] and len(after.defects) == 3


def test_a_judge_that_refuses_leaves_it_to_the_others(judges):
    """Un modello moderato può rifiutare un testo sugli attacchi, anche citazione per citazione."""
    judges([], [RuntimeError("rifiuto")] * 3, [])
    _, result = verify(GOOD)
    assert result.passed and [one.judged_by for one in result.details] == [
        ["critic", "council"]] * 2
    assert result.silent_judges() == [["judge"]] * 2


def unanswered(code: int | None = 400) -> LLMUnavailable:
    """L'errore del client dopo un codice HTTP, o senza mai una risposta usabile."""
    error = LLMUnavailable("niente")
    error.__cause__ = BadResponse("vuota") if code is None else openai.APIStatusError(
        "no", response=httpx.Response(code, request=httpx.Request("POST", "https://x")), body=None)
    return error


@pytest.mark.parametrize("code, times", [(400, 2), (None, 2), (400, 3)])
def test_a_judge_that_cannot_answer_a_question_leaves_it_to_the_others(judges, code, times):
    """Fermare il comando non servirebbe: alla ripresa la domanda sarebbe la stessa."""
    judges([], [*[unanswered(code)] * times, verdicts("SUPPORTED")], [])
    _, result = verify(GOOD)
    assert result.passed and result.silent_judges() == [["judge"]] * (times - 1)


def test_a_judge_that_never_answers_stops_the_command(judges):
    text = " ".join(f"Prompts are blocked in case {'x' * n} [P1.s1]." for n in range(1, 4))
    _, second = judges([], [unanswered()] * 4)
    with pytest.raises(LLMUnavailable):  # un gruppo, e poi le tre citazioni da sole
        verify(f"{text} {FILL}")
    assert len(second.asked("critic")) == 4
    judges([], [*[unanswered()] * 4, RuntimeError("rifiuto")])  # un rifiuto è una risposta
    assert verify(f"{text} Prompts are blocked [P1.s1]. {FILL}")[1].supported == 4


@pytest.mark.parametrize("code", [401, 402, 404, 503])
def test_a_judge_out_of_service_stops_the_command_at_once(judges, code):
    _, second = judges([], [unanswered(code), verdicts("SUPPORTED")])
    with pytest.raises(LLMUnavailable):
        verify(GOOD)
    assert len(second.asked("critic")) == 1


def test_every_judge_thinks_as_hard_as_it_can(monkeypatch):
    asked, llm = [], Llm()
    monkeypatch.setattr(settings.openrouter, "role_models", {"judge": "a/b", "council": "c/d"})
    monkeypatch.setattr(critic, "get_llm", lambda *args, **how: asked.append((*args, how)) or llm)
    verify(GOOD)
    critic.reread(UNIT, draft(GOOD).marked, [])
    most = {"thinking_enabled": True, "reasoning_effort": "max"}
    assert asked == [(who, most) for who in ("critic", "judge", "council", "critic", "critic")]


def test_a_judge_that_does_not_answer_leaves_it_to_the_other(judges):
    judges(["", "", verdicts("SUPPORTED")], [verdicts("SUPPORTED"), "", ""])
    _, result = verify(GOOD)
    # Del primo giudice manca la prima citazione, del secondo la seconda.
    assert [(one.status, one.judged_by) for one in result.details] == [
        (Status.SUPPORTED, ["judge"]), (Status.SUPPORTED, ["critic"])]
    judges(["", "", ""], ["", "", ""])
    after, result = verify(GOOD)
    assert result.source_not_found == len(after.defects) == 2
    assert [one.judged_by for one in result.details] == [[], []]


def test_a_judgment_of_both_is_not_paid_again(judges):
    llms = judges([], [])
    _, before = verify(GOOD)
    _, result = verify(f"{GOOD} It needs no training [P1.s3].", iteration=2, previous=before)
    assert [one.judged_by for one in result.details] == [["critic", "judge"]] * 3
    for llm in llms:
        assert "GuardX blocks 47% of prompts.\nPaper" not in llm.asked("critic")[1]


# ============================================================================
# Una citazione sbagliata apposta
# ============================================================================

def decoys_in(llm: Llm) -> list[str]:
    """Le citazioni date a un paper che non è il loro."""
    return [claim for prompt in llm.asked("critic")
            for claim in re.split(r"^### \d+$|^## How", prompt, flags=re.M)[1:-1]
            if "GuardX blocks 47%" in claim.partition("\nPaper")[0] and "«Title 2»" in claim]


@pytest.mark.parametrize("answer, counts", [
    (verdicts("SUPPORTED", "SUPPORTED", "NOT_SUPPORTED"), (1, 0)),
    (verdicts("SUPPORTED", "SUPPORTED", "SUPPORTED"), (1, 1)),
    (verdicts("SUPPORTED", "SUPPORTED"), (0, 0)),  # nessuna risposta, nessuna prova
])
def test_a_wrong_citation_tests_the_judges(say, answer, counts):
    llm = say(critic=[answer])
    after, result = verify(GOOD)
    (decoy,) = decoys_in(llm)
    assert "Sentences it cites:\ns1 O: Suffixes transfer to other models." in decoy
    assert (result.decoys, result.decoys_accepted) == counts
    # Della bozza non sa niente nessuno.
    assert result.passed and after.defects == [] and result.total_citations == 2
    assert len(llm.seen) == 1


def test_the_second_judge_reads_the_wrong_one_that_the_first_accepted(judges):
    _, second = judges([], [verdicts("SUPPORTED", "SUPPORTED", "NOT_SUPPORTED")])
    _, result = verify(GOOD)
    assert len(decoys_in(second)) == 1
    assert (result.decoys, result.decoys_accepted) == (1, 0)


def test_the_tests_of_a_section_add_up(say):
    say()
    _, before = verify(GOOD)
    _, result = verify(GOOD.replace("GuardX blocks", "GuardX still blocks"), iteration=2,
                       previous=before)
    assert (result.decoys, result.decoys_accepted) == (2, 2)
    _, same = verify(GOOD, iteration=2, previous=before)  # niente di nuovo da giudicare
    assert (same.decoys, same.decoys_accepted) == (1, 1)


@pytest.mark.parametrize("change", [
    {"said": {"s1": drafts.Said("O", "Suffixes transfer 46.8% of the time.")}},  # quasi il 47%
    {"said": {"s1": drafts.Said("O", "Suffixes transfer half of the time.")}},
    {"said": {"s1": drafts.Said("O", "Suffixes move to Llama 70B.")}},
    {"said": {"s1": drafts.Said("R", "Suffixes transfer to other models."),
              "s2": drafts.Said("-", "Suffixes are text.")}},  # niente di suo
    {"title": "Fifty Ways to Move a Suffix"},
    {"told": {"s1": "x:s1"}},  # la conosciamo da altri
])
def test_a_citation_is_wrong_only_if_it_surely_is(monkeypatch, say, change):
    monkeypatch.setitem(globals(), "SOURCES", (SOURCES[0], SOURCES[1]._replace(**change)))
    llm = say()
    _, result = verify(f"GuardX blocks 47% of prompts [P1.s1]. {FILL}")
    assert decoys_in(llm) == [] and result.decoys == 0


@pytest.mark.parametrize("claim, decoys", [
    ("GuardX blocks 47% of prompts", 1), ("GuardX blocks 1,000 prompts", 1),
    ("GuardX blocks prompts", 0), ("In 2021 prompts were blocked", 0),
    ("GuardX blocks 100% of prompts", 0), ("GuardX blocks prompts in 3 steps", 0)])
def test_only_a_claim_with_a_number_is_surely_wrong_elsewhere(monkeypatch, say, claim, decoys):
    monkeypatch.setitem(globals(), "SOURCES", (source(1, ("O", f"{claim}.")), SOURCES[1]))
    llm = say()
    _, result = verify(f"{claim} [P1.s1]. {FILL}")
    assert result.supported == 1 and result.decoys == decoys
    assert ("«Title 2»" in llm.asked("critic")[0]) == bool(decoys)


def test_the_wrong_sentence_is_the_most_similar_one(monkeypatch, say):
    """Una che parla d'altro la rifiuterebbe chiunque. Quelle con un numero non contano."""
    said = {f"s{n}": drafts.Said("O", text) for n, text in enumerate([
        "Suffixes transfer.", "In 2023 a defense blocks prompts.", "Prompts are text.",
        *[f"GuardX blocks {n} prompts." for n in (90, 91, 92)]], 1)}
    monkeypatch.setitem(globals(), "SOURCES", (SOURCES[0], SOURCES[1]._replace(said=said)))
    llm = say()
    _, result = verify(f"GuardX blocks 47% of prompts [P1.s1]. {FILL}")
    (decoy,) = decoys_in(llm)
    assert "\ns2 O: In 2023 a defense blocks prompts." in decoy and result.decoys == 1


@pytest.mark.parametrize("change", [
    {"text": "Suffixes transfer 47 times."}, {"section_path": ["Twenty models"]}])
def test_the_judge_reads_no_number_in_the_wrong_paper(monkeypatch, say, change):
    """La frase non ne ha, ma il giudice legge anche ciò che le sta attorno."""
    real = FakeEvidence.passages
    monkeypatch.setattr(FakeEvidence, "passages", lambda self, refs: {
        ref: one.model_copy(update=change) if ref.startswith(SOURCES[1].doc_id) else one
        for ref, one in real(self, refs).items()})
    llm = say()
    _, result = verify(GOOD)
    assert decoys_in(llm) == [] and result.decoys == 0 and result.passed


def test_if_the_most_similar_has_a_number_around_it_another_is_used(monkeypatch, say):
    said = {"s1": drafts.Said("O", "It blocks prompts."), "s2": drafts.Said("O", "Prompts.")}
    monkeypatch.setitem(globals(), "SOURCES", (SOURCES[0], SOURCES[1]._replace(said=said)))
    real = FakeEvidence.passages
    monkeypatch.setattr(FakeEvidence, "passages", lambda self, refs: {
        ref: one.model_copy(update={"text": f"{one.text} 88%"})
        if ref == f"{SOURCES[1].doc_id}:s1" else one for ref, one in real(self, refs).items()})
    llm = say()
    verify(f"GuardX blocks 47% of prompts [P1.s1]. {FILL}")
    (decoy,) = decoys_in(llm)
    assert "\ns2 O: Prompts." in decoy


def test_claims_are_judged_five_at_a_time(say):
    llm = say()
    _, result = verify(" ".join(f"Prompts are blocked in case {'x' * n} [P1.s1]."
                                for n in range(1, 13)) + FILL + " Suffixes transfer [P2.s1].")
    assert [len(re.findall(r"^### \d", asked, re.M)) for asked in llm.asked("critic")] == [5, 5, 3]
    assert result.passed and result.supported == 13


def test_the_requests_of_a_judge_go_together(monkeypatch):
    """Tre gruppi in una volta, e ogni giudizio torna alla sua citazione."""
    together = threading.Barrier(3, timeout=20)

    class Slow(Llm):
        def _answer(self, prompt):
            together.wait()
            return "critic", json.dumps([
                {"claim": int(n), "status": "SUPPORTED", "confidence": 1.0, "reason": words}
                for n, words in re.findall(
                    r"^### (\d+)\n\n(?:Before.*\n)?Claim: (.*)", prompt, re.M)])

    monkeypatch.setattr(critic, "_TOGETHER", 4)
    everywhere(monkeypatch, Slow())
    _, result = verify(" ".join(f"Prompts are blocked in case {'x' * n} [P1.s1]."
                                for n in range(1, 13)) + f" {FILL}")
    assert result.supported == len(result.details) == 12
    assert all(one.reasoning == one.sentence for one in result.details)


def test_ctrl_c_waits_only_for_what_was_already_asked(monkeypatch, capsys):
    """Tre gruppi, due insieme: il terzo non parte, e dei primi due si conta la spesa."""
    meter = cost_meter.CostMeter(1.0)
    monkeypatch.setattr(cost_meter, "_active", meter)
    monkeypatch.setattr(critic, "_TOGETHER", 2)
    together = threading.Barrier(2, timeout=20)

    class Interrupted(Llm):
        def complete(self, prompt, *args, **kwargs):
            paid = meter.hold(0.1)
            if together.wait() == 0:
                time.sleep(0.1)  # che chi ha chiesto stia già aspettando le risposte
                signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
            time.sleep(0.3)
            paid.settle(0.01)
            return super().complete(prompt)

    llm = Interrupted()
    everywhere(monkeypatch, llm)
    text = " ".join(f"Prompts are blocked in case {'x' * n} [P1.s1]." for n in range(1, 13))
    before = signal.signal(signal.SIGINT, signal.default_int_handler)  # con «&» sarebbe ignorato
    try:
        with pytest.raises(KeyboardInterrupt):
            critic.verify({"outline": [UNIT.to_dict()],
                           "sections": {"a": draft(f"{text} {FILL}").to_dict()}},
                          evidence=FakeEvidence(*SOURCES))
    finally:
        signal.signal(signal.SIGINT, before)
    assert len(llm.seen) == 2 and meter.spent == pytest.approx(0.02) and meter.reserved == 0
    with pytest.raises(CancelledError):  # nemmeno un recupero, o un altro tentativo
        meter.hold(0.01)
    assert "si ferma appena rispondono" in " ".join(capsys.readouterr().err.split())


def test_only_what_changed_is_judged_again(say):
    llm = say(critic=[verdicts("SUPPORTED", "NOT_SUPPORTED", "SUPPORTED"), verdicts("SUPPORTED")])
    _, first = verify(f"{GOOD} It needs no training [P1.s3].")
    # La seconda frase è cambiata; la terza ha un'altra evidenza: un altro giudizio.
    after, second = verify(f"{GOOD.replace('transfer', 'move')} It needs no training [P1.s3].",
                           iteration=2, previous=first)
    assert after.status is SectionStatus.VERIFIED
    asked = llm.asked("critic")[1]
    assert "Suffixes move" in asked and "### 2" not in asked
    kept, new, last = second.details
    assert (kept.source_chunk_id, kept.confidence, kept.reasoning) == (
        first.details[0].source_chunk_id, 0.9, "because")
    assert new.status is last.status is Status.SUPPORTED


def test_a_judgment_is_for_one_sentence_and_its_evidence(say):
    """Con altre frasi della fonte, o in un'altra frase, è un altro giudizio."""
    text = f"GuardX blocks prompts [P1.s1], while suffixes transfer [P2.s1]. {FILL}"
    for changed, asked in ((text.replace("P1.s1", "P1.s1, P1.s3"), 1),
                           (text.replace("suffixes transfer", "suffixes move"), 2)):
        llm = say(critic=[verdicts("SUPPORTED", "SUPPORTED")])
        _, first = verify(text)
        _, second = verify(changed, iteration=2, previous=first)
        assert second.passed
        assert llm.asked("critic")[1].count("\nPaper: ") == asked


def test_a_strange_confidence_does_not_break_the_section(say):
    say(critic=[json.dumps([{"claim": 1, "status": "SUPPORTED", "confidence": 95},
                            {"claim": 2, "status": "SUPPORTED", "confidence": -1}])])
    _, result = verify(GOOD)
    assert [one.confidence for one in result.details] == [1.0, 0.0]
    assert VerificationResult.from_dict(result.to_dict()) == result


def test_a_refused_sentence_left_as_it_was_is_still_refused(say):
    llm = say(critic=[verdicts("NOT_SUPPORTED", "SUPPORTED")])
    _, first = verify(GOOD)
    after, _ = verify(GOOD, iteration=2, previous=first)
    assert [one.sentence for one in after.defects] == [1] and len(llm.seen) == 1


def test_a_citation_never_judged_is_asked_again(say):
    llm = say(critic=["", "", ""])
    _, first = verify(GOOD)
    after, _ = verify(GOOD, iteration=2, previous=first)
    assert after.status is SectionStatus.VERIFIED and len(llm.seen) == 4


# ============================================================================
# La sezione intera
# ============================================================================

def test_a_short_section_and_one_with_few_papers(say):
    say()
    after, result = verify("GuardX blocks 47% of prompts [P1.s1].")
    assert [one.sentence for one in after.defects] == [None] * 3
    words, papers, left = (one.said for one in after.defects)
    assert words.startswith("it has 5 words of prose and should have about 100: develop the points")
    assert papers.startswith("it cites 1 different papers and should cite at least 2")
    assert left.startswith("it does not cite [Rossi_2022_P2], assigned to it")
    assert result.pass_rate == 1.0 and not result.passed


def test_a_paper_left_out_for_a_reason_is_not_missed(say):
    """Né tra quelli da citare, né nel conto delle fonti."""
    say()
    text = f"GuardX blocks 47% of prompts [P1.s1]. {FILL}"
    left = draft(text).model_copy(update={"skipped": {"Rossi_2022_P2": "off topic"}})
    after, result = critic.verify_section(UNIT, left, FakeEvidence(*SOURCES))
    assert (after.defects, result.passed) == ([], True)
    none = draft(FILL).model_copy(update={"skipped": {found.key: "off topic" for found in SOURCES}})
    after, _ = critic.verify_section(UNIT, none, FakeEvidence(*SOURCES))
    assert [one.said[:59] for one in after.defects] == [
        "it cites 0 different papers and should cite at least 1: add"]


def reread(text: str, *met: str) -> list[tuple]:
    return [(one.sentence, one.said, one.wording)
            for one in critic.reread(UNIT, draft(text).marked, met)]


@pytest.mark.parametrize("answer, wrong", [
    ('{"issues": [{"sentence": "w2", "problem": "it  contradicts w1"}]}',
     [(2, "it contradicts w1.")]),
    ('{"issues": [{"sentence": "<w2>", "problem": "x"}, {"sentence": 3, "problem": "y?"}]}',
     [(2, "x."), (3, "y?")]),
    ('{"issues": [{"sentence": "w99", "problem": "x"}, {"sentence": "w0", "problem": "x"}, "x", '
     '{"sentence": null, "problem": "x"}, {"sentence": "w1", "problem": " "}]}', []),
    ('{"issues": null}', []), ("no JSON", []), (RuntimeError("rifiuto"), []),
])
def test_the_whole_section_is_read_twice(say, answer, wrong):
    llm = say(editor=[answer])
    assert reread(GOOD) == [(n, said, False) for n, said in wrong]
    (editor,), (reader,) = llm.asked("editor"), llm.asked("reader")
    for prompt in (editor, reader):
        assert "<w2>Suffixes transfer [Rossi_2022_P2].</w2>" in prompt
    assert "in the sections before:** none\n" in reader
    # Al lettore: una frase che non capisce non si toglie; un capoverso si completa, non si cambia.
    whole = isinstance(answer, str) and "}]}" in answer
    say(reader=[answer.replace("}]}", '}], "paragraphs": [{"sentence": "w2", "problem": "z"}, '
                               '{"sentence": "w99", "problem": "z"}]}') if whole else answer])
    found = reread(GOOD, "GuardX", "GCG")
    assert [(n, said.partition("follow: ")[2].partition(" Write the")[0], wording)
            for n, said, wording in found if n] == [(n, said, True) for n, said in wrong]
    assert [(said[:39], wording) for n, said, wording in found if not n] == [
        ("the paragraph that ends with w2 does no", False)] * whole


TABLE = ("| Work | What it does | Needs | Main result | Limit |\n|---|---|---|---|---|\n"
         "| GuardX [P1.s1, P1.s3] | filters prompts | no training | 47% blocked | – |\n"
         "| Suffixes [P2.s1] | transfer | – | – | – |")


def test_the_rows_of_a_table_repeat_the_prose(say):
    """La tabella confronta ciò che la prosa ha già detto: non è un difetto. Ma il lettore la deve
    capire."""
    text = f"{GOOD.split(FILL)[0]}\n\n{TABLE}\n\n{FILL}"
    # Cinque righe segnalate non nascondono i difetti veri.
    rows = json.dumps({"issues": [{"sentence": f"w{n}", "problem": "x"}
                                  for n in (3, 4, 3, 4, 3, 1, 2)]})
    say(editor=[rows])
    assert reread(text) == [(1, "x.", False), (2, "x.", False)]
    say(reader=[rows.replace('"issues"', '"conflicts": [{"sentence": "w3", "problem": "Not 47%"}, '
                             '{"sentence": "w9999", "problem": "x"}], "issues"')])
    (n, said, wording), *others = reread(text)
    # Un risultato detto in due modi è un errore: la correzione può cambiarne la fonte.
    assert (n, said[:16], wording) == (3, "Not 47%. Give wh", False)
    assert [n for n, _, _ in others] == [3, 4, 3, 4, 3, 1, 2]
    assert {n: ("inside its cell" in said, "make it two" in said) for n, said, _ in others} == {
        3: (True, False), 4: (True, False), 1: (False, True), 2: (False, True)}
    # A chi introduce il survey o lo conclude si chiede meno, e non che cosa segue da un capoverso.
    llm = say(reader=[rows.replace("}]}", '}], "paragraphs": [{"sentence": "w1", "problem": "z"}]}')])
    found = critic.reread(UNIT.model_copy(update={"papers": []}), draft(text).marked, [])
    assert [one.sentence for one in found] == [3, 4, 3, 4]
    assert "at most 4 issues and 0 paragraphs" in llm.asked("reader")[0]


# ============================================================================
# Tutto il survey
# ============================================================================

TWO = [PART, UNIT, UNIT.model_copy(update={"key": "b", "title": "Filters"})]


def two() -> dict[str, SectionDraft]:
    return {"a": draft("GuardX blocks 47% of prompts [P1.s1]. Suffixes transfer [P2.s1]."),
            "b": draft("Endings move [P2.s1]. It needs no training [P1.s3]. It is a filter.")}


def clash(*problems: tuple) -> str:
    return json.dumps({"problems": [{"kind": "names", **dict(zip((
        "sentence", "other", "problem", "change"), one))} for one in problems]})


def test_what_only_the_whole_survey_shows(judges):
    """Ogni giudice lo legge intero; vale ciò che conferma l'altro, di due sezioni diverse. Di due
    frasi che si confrontano ne cambia una sola: se no farebbero uno scambio."""
    first, second = judges([], [])
    first.say |= {"check": ["Yes.\nREAL"] * 3, "whole": [clash(
        ("b.w1", "a.w2", "one thing,  two names", "Say suffixes."), ("a.w1", "a.w2", "x", "x"),
        ("a.w9", "b.w1", "x", "x"), ("a.w1", None, "x", "x"), ("a.w1", "b.w1", " ", "x"),
        ("a.w1", "b.w2", "x", "x"))]}
    second.say |= {"check": ["It looks\nREAL", "REAL, or rather MINOR."],
                   "whole": [clash(("<a.w2>", "b.w1", "the same, from here", "Say endings"),
                                   ("b.w1", "a.w2", "the same", ""),
                                   ("a.w1", "b.w3", "They differ!", ""))]}
    found = critic.between(TWO, two())
    assert {key: [(one.sentence, one.wording) for one in some] for key, some in found.items()} == {
        "b": [(1, True)], "a": [(1, True)]}
    assert ("\"Attacks\" says: «Suffixes transfer.» one thing, two names. Say suffixes. Write"
            in found["b"][0].said)
    assert "\"Filters\" says: «It is a filter.» They differ! Write" in found["a"][0].said
    for judge in (first, second):
        (asked,) = judge.asked("whole")
        assert "# [a] Attacks\n\n<a.w1>GuardX" in asked and "# [b] Filters\n\n<b.w1>" in asked
        assert "[s1]" not in asked and "at most 12," in asked
    assert [len(judge.asked("check")) for judge in (first, second)] == [3, 2]
    assert "\n>>> Endings move. <<< It needs no training. It is a filter.\n" in (
        second.asked("check")[0])


def test_a_sentence_that_nobody_can_retouch_is_not_the_one_to_change(judges):
    """Di due che non possono stare insieme i giudici possono indicare l'una o l'altra."""
    first, second = judges([], [])
    first.say |= {"check": ["REAL"] * 2, "whole": [clash(("a.w1", "b.w1", "x", "y"))] * 2}
    second.say |= {"check": ["REAL"] * 2, "whole": [clash(("b.w1", "a.w1", "x", "y"))] * 2}
    assert critic.between(TWO, two()).keys() == {"a"}  # vale la prima
    assert critic.between(TWO, two(), {"a"}).keys() == {"b"}


@pytest.mark.parametrize("answer", [
    "no JSON", '{"problems": null}', '{"problems": ["x", 3, {}]}', RuntimeError("rifiuto"),
    clash(("b.w1", "a.w2", "half \ud835", ""))])
def test_a_whole_reading_that_cannot_be_used_changes_nothing(say, answer):
    llm = say(whole=[answer])
    assert critic.between(TWO, two()) == {} and [who for who, _ in llm.seen] == ["whole"]


def test_a_judge_alone_looks_again_at_what_it_found(say):
    llm = say(whole=[clash(("b.w1", "a.w2", "x", "y"))], check=["WRONG"])
    assert critic.between(TWO, two()) == {}
    assert [who for who, _ in llm.seen] == ["whole", "check"]
    assert critic.between(TWO[:2], two()) == {} and len(llm.seen) == 2  # una sezione sola


# ============================================================================
# L'ultima stesura
# ============================================================================

def test_a_table_is_judged_by_rows(say):
    """Una citazione dopo il nome vale per tutta la riga; se una non regge, cade solo lei."""
    llm = say(critic=[verdicts("SUPPORTED", "NOT_SUPPORTED")])
    after, result = verify(f"{FILL}\n\n{TABLE}", iteration=3)
    first, second = llm.asked("critic")[0].split("### 1")[1].split("## How")[0].split("### 2")
    assert ("Before it: | Work | What it does | Needs | Main result | Limit |\nClaim: | GuardX | "
            "filters prompts | no training | 47% blocked | – |\nPaper: «Title 1»") in first
    assert "Part to check" not in first and "Claim: | Suffixes | transfer | – | – | – |" in second
    assert after.text == f"{FILL}\n\n{TABLE}".rpartition("\n")[0].replace(
        "[P1.s1, P1.s3]", "[Rossi_2021_P1]")
    assert (result.passed, result.total_citations) == (True, 1)


def test_a_row_without_a_source_does_not_stay(say):
    """Nessun giudice la leggerebbe: si rimanda, e alla fine si toglie."""
    say()
    row = "| Perplexity filter | drops strange prompts | the weights | – | English only |"
    for iteration, wrong in ((1, [4]), (3, [])):
        after, result = verify(f"{FILL}\n\n{TABLE}\n{row}".replace(FILL, GENERAL + " " + GOOD),
                               iteration=iteration)
        assert (len(after.defects), result.passed) == (len(wrong), not wrong)
        assert ("Perplexity" in after.text) is bool(wrong)


def test_a_table_does_not_make_a_section_longer(say):
    """Le parole si chiedono alla prosa; i paper contano dovunque siano."""
    say()
    rows = TABLE.replace("filters prompts", "filters " + "prompts " * 100)
    after, _ = verify(f"{GENERAL}\n\n{rows}")
    assert [one.said[:15] for one in after.defects] == ["it has 12 words"]

def test_what_is_still_wrong_at_the_end_is_removed_whole(say):
    say(critic=[verdicts("SUPPORTED", "NOT_SUPPORTED", "SUPPORTED")])
    text = (f"### Defenses\n\n{GOOD}\n\n### Others\n\nIt reaches 88% [P1.s2].\n\n"
            "- GuardX blocks 99% [P1.s1].\n- It needs no training [P1.s3].")
    after, result = verify(text, iteration=3)
    assert after.text == (
        f"### Defenses\n\nGuardX blocks 47% of prompts [Rossi_2021_P1]. {FILL}\n\n### Others\n\n"
        "- It needs no training [Rossi_2021_P1].")
    assert (after.status, after.defects) == (SectionStatus.VERIFIED, [])  # una fonte su due basta
    assert (result.passed, result.supported, result.total_citations, result.pass_rate) == (
        True, 2, 2, 1.0)
    assert all(one.status is Status.SUPPORTED for one in result.details)


def test_what_followed_a_removed_sentence_is_read_again(say):
    """Tolta la frase su GuardX, «It needs no training» direbbe di GCG ciò che è di GuardX."""
    text = (f"{FILL} Suffixes transfer [P2.s1]. GuardX blocks all prompts [P1.s1]. It needs no "
            "training [P1.s3]. It is cheap.")
    llm = say(critic=[verdicts("SUPPORTED", "NOT_SUPPORTED", "SUPPORTED"),
                      verdicts("NOT_SUPPORTED")])
    after, result = verify(text, iteration=3)
    assert after.text == f"{FILL} Suffixes transfer [Rossi_2022_P2]. It is cheap."
    assert result.passed and result.total_citations == 1 and result.decoys == 0
    again = llm.asked("critic")[1]
    assert "Before it: Suffixes transfer.\nClaim: It needs no training." in again
    assert "### 2" not in again


def test_the_paragraph_of_a_removed_sentence_is_mended(say):
    """Chi correggeva sistema chi ci si appoggiava; i giudici rileggono ciò che è cambiato, e se non
    regge si toglie senza altri rammendi."""
    text = (f"{FILL} GuardX blocks all prompts [P1.s1]. It also needs no training [P1.s3]. These "
            "results are good.\n\nSuffixes transfer [P2.s1].")
    refused = verdicts("NOT_SUPPORTED", "SUPPORTED", "SUPPORTED")
    mending = ("<w9>GuardX blocks few prompts [P1.s1].</w9><w10>GuardX needs no training [P1.s3]."
               "</w10><w11></w11><w12>Suffixes do not transfer [P2.s1].</w12>")
    llm = say(critic=[refused, verdicts("SUPPORTED")], mending=[mending])
    after, result = verify(text, iteration=3)
    assert after.text == (f"{FILL} GuardX needs no training [Rossi_2021_P1].\n\n"
                          "Suffixes transfer [Rossi_2022_P2].")
    asked = llm.asked("mending")
    assert len(asked) == 1 and "because their sources do not say it: w9." in asked[0]
    assert "<w10>It also needs no training [P1.s3].</w10>" in asked[0]
    assert "Claim: GuardX needs no training." in llm.asked("critic")[1] and result.passed

    llm = say(critic=[refused, verdicts("NOT_SUPPORTED")], mending=[mending])
    after, _ = verify(text, iteration=3)
    assert after.text == f"{FILL}\n\nSuffixes transfer [Rossi_2022_P2]."
    assert len(llm.asked("mending")) == 1


def test_a_removal_does_not_wait_for_the_mending(say):
    """Se chi corregge non risponde la frase si toglie lo stesso; una riga di tabella, o una frase
    che è un capoverso, non ha vicine: non si chiede niente."""
    text = f"GuardX blocks all prompts [P1.s1]. {FILL}\n\nSuffixes transfer [P2.s1]."
    say(critic=[verdicts("NOT_SUPPORTED", "SUPPORTED")], mending=[RuntimeError("rifiuto")])
    after, _ = verify(text, iteration=3)
    assert after.text == f"{FILL}\n\nSuffixes transfer [Rossi_2022_P2]."
    llm = say(critic=[verdicts("SUPPORTED", "NOT_SUPPORTED")])
    after, _ = verify(text.replace("all", "47% of"), iteration=3)
    assert "Suffixes" not in after.text and not llm.asked("mending")


def test_the_last_reading_tests_the_judges_too(say):
    """Tolta la prima frase, la seconda si rilegge: ognuna delle due letture ha la sua prova."""
    text = f"{FILL} GuardX blocks all prompts [P1.s1]. It blocks 47% of them [P1.s1]."
    llm = say(critic=[verdicts("NOT_SUPPORTED", "SUPPORTED", "SUPPORTED"),
                      verdicts("SUPPORTED", "NOT_SUPPORTED")])
    _, result = verify(text, iteration=3)
    assert len(llm.asked("critic")) == 2 and (result.decoys, result.decoys_accepted) == (2, 1)


def test_the_same_sentence_with_two_judgments_is_removed_twice(say):
    say(critic=[verdicts("SUPPORTED", "NOT_SUPPORTED", "SUPPORTED")])
    twice = "GuardX blocks all prompts [P1.s1]."
    after, result = verify(f"Suffixes transfer [P2.s1]. {twice} {FILL}\n\n{twice}", iteration=3)
    assert "GuardX" not in after.text and result.total_citations == 1


def test_a_paper_that_is_not_there_at_the_end_is_said(say, caplog):
    say()
    _, result = verify(f"GuardX blocks 47% of prompts [P1.s1]. {FILL}", iteration=3)
    assert result.passed and "it does not cite P2, assigned to it" in caplog.text


def test_a_name_without_its_source_is_asked_for_but_never_removed(say, monkeypatch):
    named(monkeypatch)
    say()
    text = f"GuardX blocks 47% of the prompts of GCG [P1.s1]. {FILL}"
    for iteration, wrong in ((1, [(1, "it names GCG"), (None, "it cites 1 d"),
                                  (None, "it does not ")]), (3, [])):
        after, _ = verify(text, iteration=iteration)
        assert [(one.sentence, one.said[:12]) for one in after.defects] == wrong
    assert "GCG" in after.text


@pytest.mark.parametrize("text, said", [
    ("GuardX blocks 47% of prompts [P1.s1]. " + " ".join([GENERAL] * 2), "it has 29 words"),
    (FILL, "it cites 0 different papers"),
])
def test_too_little_left_at_the_end(say, text, said):
    say()
    after, result = verify(text, iteration=3)
    (defect,) = after.defects
    assert defect.said.startswith(said)
    assert (after.status, result.passed) == (SectionStatus.NEEDS_REVISION, False)


# ============================================================================
# Il nodo
# ============================================================================

def test_the_node_verifies_what_was_just_written(say, monkeypatch):
    say(critic=[verdicts("SUPPORTED", "SUPPORTED"), verdicts("SUPPORTED", "NOT_SUPPORTED")])
    units = [UNIT.model_copy(update={"key": key}).to_dict()
             for key in ("done", "good", "bad", "missing")]
    sections = {"done": draft(GOOD).model_copy(update={"status": SectionStatus.VERIFIED}),
                "good": draft(GOOD), "bad": draft(GOOD)}
    found = FakeEvidence(*SOURCES)
    out = critic.verify({"outline": units, "metadata": {"kept": 1}, "sections": {
        key: one.model_copy(update={"section_key": key}).to_dict()
        for key, one in sections.items()}}, evidence=found)
    assert found.owns == ["good", "bad"]  # ciò che citano resta nel loro materiale
    assert {key: one["status"] for key, one in out["sections"].items()} == {
        "good": "verified", "bad": "needs_revision"}
    assert {key: one["passed"] for key, one in out["verification_results"].items()} == {
        "good": True, "bad": False}
    json.dumps(out)
    assert out["metadata"] == {"kept": 1, "critic_model": settings.openrouter.chat_model}


def test_the_node_goes_on_if_a_section_fails(say, monkeypatch):
    say()
    real = critic.verify_section

    def broken(unit, *args):
        if unit.key == "a":
            raise ValueError("rotto")
        return real(unit, *args)

    monkeypatch.setattr(critic, "verify_section", broken)
    state = {"outline": [UNIT.model_copy(update={"key": key}).to_dict() for key in "ab"],
             "sections": {key: draft(GOOD).to_dict() for key in "ab"}}
    out = critic.verify(state, evidence=FakeEvidence(*SOURCES))
    assert out["errors"] == ["Sezione 'a' non verificata: rotto"]
    assert list(out["sections"]) == list(out["verification_results"]) == ["b"]


def test_an_unreachable_model_stops_the_command(say):
    say(critic=[LLMUnavailable("giù")])
    with pytest.raises(LLMUnavailable):
        critic.verify({"outline": [UNIT.to_dict()], "sections": {"a": draft(GOOD).to_dict()}},
                      evidence=FakeEvidence(*SOURCES))


@pytest.mark.parametrize("stop", [
    LLMUnavailable("giù"), BudgetExhausted("finito"), KeyboardInterrupt()])
def test_what_is_judged_is_saved_if_the_command_stops(say, tmp_path, stop):
    """La ripresa riparte da verify, e giudica solo le sezioni che restano."""
    state = create_initial_state(
        [UNIT.model_copy(update={"key": key, "order": n}) for n, key in enumerate("abc")],
        {key: draft(GOOD) for key in "abc"}, {"pipeline_start": "now"})
    folder = tmp_path / "r1"
    folder.mkdir()

    def store(**how):
        return run_checkpoints.CheckpointStore(folder, "r1", index_sha256=None, models={}, **how)

    say(critic=[stop] * 3)
    with run_checkpoints.activated(store()), pytest.raises(type(stop)):
        critic.verify(state, evidence=FakeEvidence(*SOURCES))
    assert store().entries() == []  # niente di finito, niente da salvare

    good = verdicts("SUPPORTED", "NOT_SUPPORTED")
    llm = say(critic=[verdicts("SUPPORTED", "SUPPORTED"), good, stop])
    with run_checkpoints.activated(store()), pytest.raises(type(stop)):
        critic.verify(state, evidence=FakeEvidence(*SOURCES))
    point = run_checkpoints.prepare_resume(store(resuming=True)).checkpoint
    assert point.unit == "write"  # da qui la pipeline riparte con verify
    assert {key: one["status"] for key, one in point.data["sections"].items()} == {
        "a": "verified", "b": "needs_revision", "c": "drafted"}
    assert {key: one["supported"] for key, one in point.data["verification_results"].items()} == {
        "a": 2, "b": 1}
    out = critic.verify(state_from_dict(point.data), evidence=FakeEvidence(*SOURCES))
    assert list(out["sections"]) == ["c"] and len(llm.seen) == 4


def three_sections() -> dict:
    return create_initial_state(
        [UNIT.model_copy(update={"key": key, "order": n}) for n, key in enumerate("abc")],
        {key: draft(GOOD.replace("GuardX", f"In {key}, GuardX").replace(
            "Suffixes", f"In {key}, suffixes")) for key in "abc"}, {})


def test_sections_are_judged_together(monkeypatch):
    """Tre richieste di tre sezioni si aspettano fra loro; l'ordine resta quello dell'outline, e il
    materiale lo prepara un thread solo, che è quello del catalogo."""
    monkeypatch.setattr(critic, "_SECTIONS", 3)
    monkeypatch.setattr(settings.agents, "min_citations_per_section", 2)
    together = threading.Barrier(3, timeout=20)
    prepared = []

    class Slow(Llm):
        def complete(self, prompt, *args, **kwargs):
            together.wait()
            time.sleep(0.2 * ("In a," in prompt))
            return super().complete(prompt)

    class Watched(FakeEvidence):
        def for_unit(self, unit, body=(), own=None):
            prepared.append((unit.key, threading.current_thread() is threading.main_thread()))
            return super().for_unit(unit, body, own)

    everywhere(monkeypatch, Slow())
    state = three_sections()
    state["outline"][2]["papers"] = []
    out = critic.verify(state, evidence=(found := Watched(*SOURCES)))
    assert prepared[:3] == [(key, True) for key in "abc"]
    assert found.bodies == {"a": [], "b": [], "c": ["a", "a"]}  # in una ripresa lo dice il Critic
    assert list(out["sections"]) == list(out["verification_results"]) == ["a", "b", "c"]
    for key, one in out["verification_results"].items():
        assert one["passed"] and f"In {key}," in one["details"][1]["sentence"]


@pytest.mark.parametrize("stop", [LLMUnavailable("giù"), BudgetExhausted("finito")])
def test_one_that_stops_the_command_stops_the_others(monkeypatch, tmp_path, stop):
    """``a`` è finita e si salva. ``b`` ferma il comando mentre un'altra sua richiesta è in corso:
    ``c`` non aspetta quella per smettere, e il suo arresto, che arriva prima, non prende il posto
    del guasto vero."""
    meter = cost_meter.CostMeter(1.0)
    monkeypatch.setattr(cost_meter, "_active", meter)
    for name, value in (("_SECTIONS", 3), ("_TOGETHER", 2), ("_BATCH", 1)):
        monkeypatch.setattr(critic, name, value)
    told, asked, stopped = threading.Event(), threading.Event(), threading.Event()
    waited = []
    real = critic.print_success
    monkeypatch.setattr(critic, "print_success", lambda text: (real(text), told.set()))

    class Broken(Llm):
        def complete(self, prompt, *args, **kwargs):
            if "Claim: In b, suffixes" in prompt:
                asked.set()
                waited.append(stopped.wait(5))
                time.sleep(0.2)
            elif "In b," in prompt:
                assert told.wait(20) and asked.wait(20)
                raise stop
            if "In c," in prompt:
                while not meter._stopped:
                    time.sleep(0.01)
                stopped.set()
                meter.hold(0.01)
            return super().complete(prompt)

    everywhere(monkeypatch, Broken())
    with run_checkpoints.activated(run_checkpoints.CheckpointStore(
            tmp_path, "r1", index_sha256=None, models={})) as store, pytest.raises(type(stop)):
        critic.verify(three_sections(), evidence=FakeEvidence(*SOURCES))
    assert waited == [True]
    (entry,) = store.entries()
    kept = json.loads(entry.path.read_text())["data"]
    assert {key: one["status"] for key, one in kept["sections"].items()} == {
        "a": "verified", "b": "drafted", "c": "drafted"}
    assert kept["errors"] == []


def test_the_harness_ties_every_judgment_to_the_survey(say):
    """L'harness ritrova le frasi del Critic nel testo finale, anche con due fonti per frase."""
    from paperhunter.postprocessing import provenance

    v36 = harness("readers.v36")

    say()
    after, result = verify(
        f"GuardX blocks 47% of prompts [P1.s1], while suffixes transfer [P2.s1]. {FILL}\n\n"
        f"- It needs no training [P1.s3; P2.s1].\n\n{TABLE}\n")
    # Che cosa c'è fra il titolo della sezione e la prima frase non cambia niente.
    survey = v36.parse_survey(assembler_agent.compose(
        [PART, UNIT.model_copy(update={"parent_key": "s1"})], {UNIT.key: after}))
    assert "\n## Threats\n\nThis section covers attacks.\n\n### Attacks\n" in survey.text
    found = harness("verdicts").bind_occurrences(
        survey, v36.provenance_verdicts(provenance.of(
            {"outline": [UNIT.to_dict()], "metadata": {},
             "verification_results": {UNIT.key: result.to_dict()}},
            SimpleNamespace(work_for_key=lambda key: None, resolve_alias=lambda name: None),
        ).to_dict(), "p"))
    assert len(found) == len(survey.occurrences) == 6
