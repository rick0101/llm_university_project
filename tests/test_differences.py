"""Che cosa portano i paper diversi dagli altri (``structure.differences``), con un modello
finto."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

from paperhunter.errors import LLMUnavailable
from paperhunter.llm.client import BadResponse, LLMRefusal
from paperhunter.models import Difference
from paperhunter.structure import corpus_map, differences
from tests.test_corpus_map import around, card, corpus
from tests.test_outline import CARDS, MAP, small_map

ID = "arxiv:2301.{:05}".format
SAID = {"brings": "It asks  who\nlives there.", "changes": "The others never did.",
        "compare": ["p2", "p1"]}


class Reader:
    """Risponde a ognuno ciò che gli tocca, a chi non c'è ``SAID``; un'eccezione si solleva."""

    def __init__(self, **by_title) -> None:
        self.by_title, self.prompts = by_title, []

    def complete(self, prompt: str):
        self.prompts.append(prompt)
        title = re.search(r"## The paper\n\n(\w+)", prompt)[1]
        given = self.by_title.get(title, SAID)
        if isinstance(given, list):
            given = given.pop(0)
        if isinstance(given, Exception):
            raise given
        return SimpleNamespace(text=given if isinstance(given, str) else json.dumps(given))


def vectors(spread: float = 0.3) -> np.ndarray:
    return around(*(number % 6 for number in range(60)), spread=spread)


@pytest.fixture
def asked():
    """Venti paper che parlano di due cose, e due che parlano d'altro."""
    cards = [card(n, f"T{n} paper") for n in range(22)]
    near = around(*[0] * 10, *[1] * 10, 2, 3, spread=0.2)
    return differences.questions(corpus_map.build(corpus(*cards), near, "m"), cards, near)


# ============================================================================
# Che cosa si legge
# ============================================================================

def test_each_is_read_beside_the_closest():
    asked = differences.questions(MAP, CARDS, vectors())
    assert asked.keys() == corpus_map.unlike(MAP, CARDS) and len(asked) == 6
    likeness = vectors() @ vectors().T
    for work_id, question in asked.items():
        mine = int(work_id[-5:])
        closest = sorted(set(range(60)) - {mine}, key=lambda n: -likeness[mine, n])[:8]
        assert question.near == {ID(n): f"Topic{n % 6} paper {n}" for n in closest}
        own, others = question.prompt.split("## The papers that come closest to it")
        assert own.count(" (2023)\n") == 1 and f"\nTopic{mine % 6} paper {mine} (2023)\n" in own
        assert [int(n) for n in re.findall(r"(?m)^\[p\d\] Topic\d paper (\d+) \(2023\)$",
                                           others)] == closest
        assert own.count("Problem: ") == 1 and others.count("Problem: ") == 8


def test_in_a_small_corpus_they_are_all_close():
    cards = [card(n, scope="core") for n in range(7)]
    near = around(*[0] * 6, 1)
    found = corpus_map.build(corpus(*cards), near, "m")
    [(work_id, question)] = differences.questions(found, cards, near).items()
    assert len(question.near) == 6 and work_id not in question.near


# ============================================================================
# Che cosa se ne ricava
# ============================================================================

def test_what_each_one_brings(asked, tmp_path):
    lonely = [ID(20), ID(21)]
    assert set(lonely) <= asked.keys()
    ordinary = {"brings": " ", "changes": "Nothing.", "compare": ["p1"]}
    notes = differences.read(asked, Reader(T21=ordinary), tmp_path)
    assert notes.keys() == asked.keys() and differences.saved(tmp_path) == notes
    one = notes[ID(20)]
    assert (one.brings, one.changes) == ("It asks who lives there.", "The others never did.")
    assert one.compare == near(asked, 1, 0)
    assert notes[ID(21)].model_dump(exclude={"read_sha"}) == {
        "brings": "", "changes": "", "compare": []}


def near(asked, *places: int) -> list[str]:
    return [list(asked[ID(20)].near)[n] for n in places]


def test_what_is_known_is_not_paid_again(asked, tmp_path):
    first = differences.read(asked, Reader(), tmp_path)
    again = Reader()
    assert differences.read(asked, again, tmp_path) == first and not again.prompts
    # Cambiata la scheda, o quella di un vicino, si rilegge solo lui; chi non serve più si toglie.
    changed = {ID(20): asked[ID(20)]._replace(prompt=asked[ID(20)].prompt + " new"),
               ID(21): asked[ID(21)]}
    notes = differences.read(changed, again, tmp_path)
    assert len(again.prompts) == 1 and notes.keys() == {ID(20), ID(21)}
    assert differences.saved(tmp_path) == notes and notes[ID(21)] == first[ID(21)]


def test_a_paper_that_joined_another_is_read_again(asked, tmp_path):
    """Il testo è lo stesso, ma chi ha preso l'appunto conosceva un vicino con un altro nome."""
    first = differences.read(asked, Reader(), tmp_path)
    one = asked[ID(20)]
    moved = asked | {ID(20): one._replace(near={f"{name}v": title
                                                for name, title in one.near.items()})}
    assert differences.known(moved, tmp_path).keys() == first.keys() - {ID(20)}


@pytest.mark.parametrize("answer", [
    "I would rather not.", '{"brings": 3, "changes": ""}', '{"brings": "It', LLMRefusal("moderato"),
    {"brings": "It asks.", "changes": ["No."]}])
def test_one_without_an_answer_has_no_note(asked, tmp_path, answer, caplog):
    llm = Reader(T20=[answer, answer], T21=[answer, SAID])
    notes = differences.read(asked, llm, tmp_path)
    assert ID(20) not in notes and notes[ID(21)].brings
    assert len(llm.prompts) == len(asked) + 2
    assert [line.count("«T20 paper»") for line in caplog.messages] == [1]
    later = Reader()
    assert differences.read(asked, later, tmp_path)[ID(20)].brings and len(later.prompts) == 1


def test_a_question_that_the_service_rejects_stops_only_itself(asked, tmp_path):
    def rejected() -> LLMUnavailable:
        exc = LLMUnavailable("no")
        exc.__cause__ = BadResponse("mai una risposta")
        return exc

    llm = Reader(T20=rejected())
    assert ID(20) not in differences.read(asked, llm, tmp_path) and len(llm.prompts) == len(asked)


@pytest.mark.parametrize("compare, places", [
    (["p1", "p9", "p1", "p2", "p3", "p4"], [0, 1, 2]), (["[P02]", "p1: the first"], [1, 0]),
    ("p1", [0]), (None, []), ([], []), ([3, {"a": 1}], [])])
def test_whom_to_set_it_against(asked, tmp_path, compare, places):
    notes = differences.read(asked, Reader(T20=SAID | {"compare": compare}), tmp_path)
    assert notes[ID(20)].compare == near(asked, *places)


@pytest.mark.parametrize("nothing", [None, "", " none. ", "N/A", "-"])
def test_nothing_is_said_in_many_ways(asked, tmp_path, nothing):
    notes = differences.read(asked, Reader(T20=SAID | {"brings": nothing}, T21=SAID | {
        "changes": nothing}), tmp_path)
    assert (notes[ID(20)].brings, notes[ID(20)].compare) == ("", [])
    assert notes[ID(21)].brings and notes[ID(21)].changes == ""


def test_the_codes_of_the_question_stay_there(asked, tmp_path):
    """«p2» è di quella domanda: nell'elenco dell'outline, e nel materiale di chi scrive, è un
    altro paper."""
    llm = Reader(T20=SAID | {"brings": "It does what p2 and [P1] do not, on P2 receptors or p53."})
    second, first = (asked[ID(20)].near[one] for one in near(asked, 1, 0))
    assert differences.read(asked, llm, tmp_path)[ID(20)].brings == (
        f'It does what "{second}" and "{first}" do not, on P2 receptors or p53.')


def test_a_note_that_no_longer_holds_is_not_kept(asked, tmp_path):
    differences.read(asked, Reader(), tmp_path)
    changed = asked | {ID(20): asked[ID(20)]._replace(prompt=asked[ID(20)].prompt + " new")}
    assert ID(20) not in differences.read(changed, Reader(T20=["No.", "No."]), tmp_path)
    assert differences.saved(tmp_path).keys() == asked.keys() - {ID(20)}


def test_an_error_that_stops_the_command_keeps_the_rest(asked, tmp_path, monkeypatch):
    monkeypatch.setattr(differences.settings.cards, "workers", 1)
    first, *_ = asked
    broken = Reader(**{f"T{int(work_id[-5:])}": LLMUnavailable("giù") for work_id in asked
                       if work_id != first})
    with pytest.raises(LLMUnavailable):
        differences.read(asked, broken, tmp_path)
    assert differences.saved(tmp_path).keys() == {first}


# ============================================================================
# A chi lo si dice
# ============================================================================

def note(brings: str = "It asks why.", *compare: str) -> Difference:
    return Difference(read_sha="0" * 64, brings=brings, changes="They did not.",
                      compare=list(compare))


def test_one_that_does_what_the_others_do_is_like_them():
    found, cards = small_map()
    one, two, *left = sorted(corpus_map.unlike(found, cards))
    notes = {one: note(""), two: note(), ID(0): note()}  # l'ultimo non è fra i diversi
    assert ID(0) not in left
    assert differences.unlike(found, cards, notes) == {two: notes[two], **dict.fromkeys(left)}


def test_a_note_in_words():
    assert differences.told(None, {}) == ""
    assert differences.told(note(), {}) == "It asks why. They did not."
    assert differences.told(note("It asks why.", ID(1), ID(2), ID(3)), {
        ID(1): "p1", ID(3): "p3"}) == "It asks why. They did not. Set it against: p1; p3."


@pytest.mark.parametrize("content", ["{", '{"schema": "differences/1"}', '{"schema": "x/1"}'])
def test_a_broken_file_is_as_if_it_were_not_there(tmp_path, caplog, content):
    assert differences.saved(tmp_path) == {} and not caplog.text
    (tmp_path / differences.NAME).write_text(content)
    assert differences.saved(tmp_path) == {} and "non si legge" in caplog.text
