"""Writer e Critic insieme, con un modello che sbaglia in ogni modo: che cosa resta alla fine."""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from types import SimpleNamespace

import pytest

from paperhunter.agents import assembler_agent, critic_agent, draft, table, writer_agent
from paperhunter.agents.state import SectionDraft, SectionOutline, SectionStatus
from paperhunter.config import settings
from paperhunter.postprocessing import provenance
from tests.writing_fakes import GENERAL, FakeEvidence, Llm, everywhere, source

SOURCES = [source(n, ("O", f"System {n} blocks {n}7% of prompts."), ("R", f"GCG reaches {n}8%."),
                  ("-", "Prompts are text."), name=f"Guard{n}X") for n in range(1, 5)]
GOOD = ["System {n} blocks {n}7% of prompts [P{n}.s1].",
        "It blocks some of them [P{n}.s1, P{n}.s3].",
        GENERAL, "Prompts can be blocked, as systems show [P{n}.s1; P1.s1].",
        "System {n} blocks {n}7% of prompts [P{n}.s1]. It is the SAME{n} as before [P{n}.s1]."]
# Con altro attorno: titoli, elenchi, tabelle, rimandi.
SHAPES = ["{}"] * 6 + ["**Filters of prompts**\n{}", "**A** {}", "**1.2 A**\n\n{}", "### B\n\n{}",
                       "Two kinds:\n\n- {}\n- {}", "- {}\n\n#### C\n\n- {}",
                       "| System | Blocked |\n|---|---|\n| Any | {} |\n| Other | {} |",
                       "| System | Blocked | Limit |\n|---|---|---|\n"
                       "| System 2 [P2.s1] | 27% | – |\n| Other | {} | – |",
                       'Others do it too (see "Another").', "{} And more (on two models)."]
BAD = ["It blocks 99% of prompts [P{n}.s1].",  # numero inventato
       "GCG reaches {n}8% [P{n}.s2].",  # merito altrui
       "Prompts are text [P{n}.s3].",  # non è degli autori
       # Frasi che non ci sono.
       "It says so [P{n}.s9].", "It says so [P9.s1].", "It says so [P{n}].",
       "Guard{n}X is the first to do so.", "Zou et al. do it as well [P{n}.s1].",
       "The provided papers agree.", "As P{n}.s1 says, it works."]
LIES = ["LIE: it blocks all of them [P{n}.s1].", "- LIE: every model is safe [P{n}.s1; P2.s1]."]


class Sloppy(Llm):
    """Scrive e corregge a caso, o toglie solo la citazione; il giudice riconosce le bugie e chi è
    «it», ma a volte non risponde."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        self.pick = random.Random(seed)
        self.whole = seed % 2  # non fa piani: la sezione è una richiesta sola

    def sentence(self) -> str:
        kind = self.pick.choices([GOOD, BAD, LIES], [6, 2, 1])[0]
        return self.pick.choice(kind).format(n=self.pick.randint(1, 4))

    def _answer(self, prompt: str) -> tuple[str, str]:
        who, answer = super()._answer(prompt)
        if who == "planner" and self.whole:
            answer = "I would rather write it in one go."
        elif who == "paragraph":
            answer = f"<p>{' '.join(self.sentence() for _ in range(self.pick.randint(1, 5)))}</p>"
        elif who == "row":
            answer = json.dumps({name: {
                "words": self.pick.choice(["system blocks", "of prompts", "it wins"]),
                "sentences": [f"s{self.pick.randint(1, 4)}"],
                "text": re.sub(r" *\[.*?\]", "", self.sentence())}
                for name in ("What it does", "Needs", "Main result", "Limit")})
        elif who == "writer":
            blocks = [self.pick.choice(SHAPES).replace("{}", "{0}", 1).replace("{}", "{1}").format(
                " ".join(self.sentence() for _ in range(self.pick.randint(1, 5))),
                self.sentence()) for _ in range(self.pick.randint(3, 8))]
            answer = "<section>\n### Title\n\n" + "\n\n".join(blocks) + "\n</section>"
        elif who == "revision":
            wrong = re.findall(r"^- w(\d+):", prompt, re.M)
            text = dict(re.findall(r"<w(\d+)>(.*?)</w\1>", prompt, re.S))
            bare = {n: re.sub(r" *\[.*?\]", "", said) for n, said in text.items()}
            answer = "\n".join(f"<w{n}>{self.pick.choice([self.sentence(), '', bare[n]])}</w{n}>"
                               for n in wrong if self.pick.random() < 0.8)
            answer += f'\n<add after="w1">{self.sentence()}</add>'
        elif who == "editor":
            answer = json.dumps({"issues": [{"sentence": f"w{self.pick.randint(0, 9)}",
                                             "problem": "it repeats another one"}]})
        elif who == "reader":
            answer = json.dumps({name: [{"sentence": f"w{self.pick.randint(0, 9)}",
                                         "problem": "compared to what?"}]
                                 for name in ("issues", "paragraphs")})
        elif who == "critic":
            claims = re.findall(r"^### (\d+)\n\n(.*?)(?=^### |^## How)", prompt, re.M | re.S)
            answer = json.dumps([
                {"claim": int(n), "status": "SUPPORTED" if self.holds(claim) else "NOT_SUPPORTED",
                 "confidence": 1, "reason": "x"}
                for n, claim in claims if self.pick.random() < 0.9])
        return who, answer

    @staticmethod
    def holds(claim: str) -> bool:
        said = re.search(r"Claim: .*SAME(\d)", claim)
        before = re.findall(r"System (\d)", claim.partition("Claim: ")[0])
        return "LIE" not in claim and (not said or before[-1:] == [said[1]])


def survey(monkeypatch, seed: int):
    """Il ciclo fino a una sezione verificata, o a tre stesure: la sezione, il suo esito."""
    monkeypatch.setattr(settings.agents, "max_writer_iterations", 3)
    monkeypatch.setattr(settings.agents, "critic_two_pass", True)
    monkeypatch.setattr(settings.openrouter, "role_models", [
        {}, {"judge": "x/y"}, {"judge": "x/y", "council": "x/z"}][seed % 3])
    for module in (critic_agent, table):  # lo stesso seme, le stesse risposte
        monkeypatch.setattr(module, "_TOGETHER", 1)
    everywhere(monkeypatch, Sloppy(seed))
    found = FakeEvidence(*SOURCES)
    unit = SectionOutline(key="a", title="A", target_length_words=100,
                          papers=[f"doi:{n}" for n in range(4)])
    state = {"outline": [unit.to_dict()], "sections": {}, "verification_results": {}}
    for iteration in (1, 2, 3):
        for node in (writer_agent.write, critic_agent.verify):
            out = json.loads(json.dumps(node(state, evidence=found)))  # come da un checkpoint
            assert out["errors"] == []
            for name in ("sections", "verification_results"):
                state[name] |= out.get(name, {})
        section = SectionDraft.from_dict(state["sections"]["a"])
        assert section.iteration == iteration
        if section.status is SectionStatus.VERIFIED:
            break
        assert section.defects
    return section, state["verification_results"]["a"]


@pytest.mark.parametrize("seed", range(150))
def test_only_what_a_source_says_is_left(monkeypatch, tmp_path, seed):
    section, result = survey(monkeypatch, seed)
    assert draft.defects_of(section.marked, FakeEvidence(*SOURCES).material.sources) == []
    assert "LIE" not in section.text
    for same in re.finditer(r"SAME(\d)", section.text):  # «it» è ancora quel sistema
        assert re.findall(r"System (\d)", section.text[:same.start()])[-1] == same[1]
    assert not re.search(r"\bP\d|:s\d|<w|</w|<add", section.text)
    # Ogni citazione che resta è stata giudicata, con la frase di quel paper, e regge.
    doc_of = {one.key: one.doc_id for one in SOURCES}
    left = [(one.key, one.claim, [f"{doc_of[one.key]}:{sid}" for sid in one.sids])
            for sentence in draft.sentences(section.marked)
            for one in draft.citations(sentence.text)]
    said = {ref: one.text for source in SOURCES for ref, one in (
        (source.ref(sid), one) for sid, one in source.said.items())}
    assert all(one["quotes"] == [said[ref] for ref in one["evidence"]]
               for one in result["details"])
    assert [(one["citation_key"], one["claim_text"], one["evidence"], one["status"])
            for one in result["details"]] == [(*each, "SUPPORTED") for each in left]
    assert result["passed"] is (section.status is SectionStatus.VERIFIED)
    if result["passed"]:
        assert section.word_count >= 40 and len(section.unique_citation_keys()) >= 2
        # Nel survey finito l'export ritrova ogni citazione come il Critic l'ha letta.
        unit = SectionOutline(key="a", title="A", order=1)
        made = provenance.of({"outline": [unit.to_dict()], "metadata": {},
                              "verification_results": {"a": result}}, SimpleNamespace(
            work_for_key=lambda key: None, resolve_alias=lambda name: None))
        (tmp_path / "provenance.json").write_text(made.to_json())
        text = assembler_agent.compose([unit], {"a": section}, "An abstract.")
        assert provenance.unverified(text, tmp_path) == []
        assert len(provenance.unverified(text.replace(" ", " not "), tmp_path)) > 0


def test_the_seeds_reach_every_end(monkeypatch):
    ends = Counter()
    for seed in range(200):
        section, *_ = survey(monkeypatch, seed)
        ends[section.status.value, section.iteration] += 1
    assert min(ends[end] for end in (
        ("verified", 2), ("verified", 3), ("needs_revision", 3))) >= 3, ends
