"""La tabella di una sezione, una riga per paper: ogni cella con le parole della fonte."""

from __future__ import annotations

import json

import pytest

from paperhunter.agents import draft, table
from paperhunter.agents.state import SectionOutline
from paperhunter.errors import LLMUnavailable
from tests.writing_fakes import material, source

UNIT = SectionOutline(key="a", title="Filters", papers=["doi:1", "doi:2"])
SAID = (("O", "SieveNet reads each prompt twice."), ("O", "It needs the weights of the model."),
        ("O", "It cuts attacks by up to 76% on Vicuna, from 80% to 19%, with about 12 words."),
        ("R", "GCG reaches 88%."),
        ("M", "We tried it only on English prompts."),
        ("O", "It could fail on long prompts, and may be slow."))
MATERIAL = material(source(1, *SAID, name="SieveNet"), source(2, ("O", "We count 12 lists.")))
GOOD = {
    "Work": ("SieveNet", ["s1"], "SieveNet"),
    "What it does": ("reads each prompt twice", ["s1"], "reads every prompt twice"),
    "Needs": ("needs the weights", ["P1.s2"], "the model's weights."), "Studied on": ("", [], ""),
    "Main result": ("cuts attacks … from 80% to 19%", ["s3"], "attacks on Vicuna: 80% before, 19%"),
    "Limits and scope": ("only on English prompts", "s5", "tested only in English")}
LISTS = {"What it does": ("We count 12 lists", ["s1"], "counts 12 lists")}


def answer(cells: dict, **changed) -> str:
    return "Here it is.\n" + json.dumps({
        name: dict(zip(("words", "sentences", "text"), cell)) if isinstance(cell, tuple) else cell
        for name, cell in (cells | {name.replace("_", " "): cell
                                    for name, cell in changed.items()}).items()})


class Ask:
    """Le risposte per ogni paper, in ordine; ``prompts``: che cosa si è chiesto."""

    def __init__(self, *first, others=(answer(LISTS),)) -> None:
        self.say = {"=== P1 ": list(first), "=== P2 ": list(others)}
        self.prompts: dict[str, list[str]] = {name: [] for name in self.say}

    def __call__(self, prompt: str, wanted, role: str) -> str:
        [name] = [name for name in self.say if name in prompt]
        self.prompts[name].append(prompt)
        given = self.say[name].pop(0) if len(self.say[name]) > 1 else self.say[name][0]
        if isinstance(given, Exception):
            raise given
        assert role == "planner" and wanted.search(given)
        return given

    @property
    def first(self) -> list[str]:
        return self.prompts["=== P1 "]


HEADER = ("| Work | What it does | Needs | Main result | Limits and scope |\n"
          "|---|---|---|---|---|\n")
ROW = ("| SieveNet [Rossi_2021_P1:s1,s2,s3,s5] | Reads every prompt twice | The model's weights | "
       "Attacks on Vicuna: 80% before, 19% | Tested only in English |")
OTHER = "| Rossib (2022) [Rossi_2022_P2:s1] | Counts 12 lists | – | – | – |"


def test_each_paper_fills_its_own_row():
    ask = Ask(answer(GOOD))
    assert table.rows(UNIT, MATERIAL, ask) == f"{HEADER}{ROW}\n{OTHER}"
    assert draft.defects_of(f"{HEADER}{ROW}\n{OTHER}", MATERIAL.sources) == []
    [prompt] = ask.first
    assert MATERIAL.papers[1].strip() in prompt and "12 lists" not in prompt
    assert "**The section:** Filters\n" in prompt and '- "Needs" (at most 12 words): ' in prompt


@pytest.mark.parametrize("name, cell, said, kept", [
    ("Main_result", ("cuts attacks by up to 76%", ["s3"], "attacks fall by 99%"), "99: not in", ""),
    ("Main_result", ("GCG reaches 88%", ["s4"], "GCG reaches 88%"), "s4 of P1: marked R", ""),
    ("Main_result", ("it wins by far", ["s3"], "it wins"), '"words" are not words of', ""),
    ("Needs", ("needs the weights", [], "the weights"), "give the sentences", ""),
    ("Needs", ("needs the weights", ["s9"], "the weights"), "s9 of P1: not in the material", ""),
    ("Needs", ("needs the weights", ["s2"], "the weights " * 10), "20 words: at most 12", ""),
    ("Needs", None, "it is missing", ""),
    # Un nome che le frasi non hanno: può essere un altro modo di dire, e deciderà un giudice.
    ("Limits_and_scope", ("only on English", ["s5"], "tested only on GPT-9"),
     "not in the cited sentences: GPT-9", "Tested only on GPT-9"),
    ("Limits_and_scope", ("only on English", ["s5"], "tested only in Three tongues"),
     "not in the cited sentences: three", "Tested only in Three tongues"),
    ("Limits_and_scope", ("It could fail", ["s6"], "fails on long prompts"),
     "say it with could, may: if", "Fails on long prompts")])
def test_what_is_wrong_with_a_cell_is_said_once(name, cell, said, kept):
    """Poi la cella resta vuota: le altre no."""
    column = name.replace("_", " ")
    ask = Ask(answer(GOOD, **{name: cell}), answer(GOOD))
    assert ROW in table.rows(UNIT, MATERIAL, ask)
    first, second = ask.first
    assert second.startswith(first) and f'- "{column}": ' in second[len(first):]
    assert said in second[len(first):]

    ask = Ask(answer(GOOD, **{name: cell}))
    row = table.rows(UNIT, MATERIAL, ask).splitlines()[2]
    cells = dict(zip((one for one in table._OF_WORKS if one is not table._STUDIED),
                     (one.strip() for one in row.strip("| ").split("|")[1:])))
    assert {one.name: text for one, text in cells.items()}[column] == (kept or "–")
    assert len(ask.first) == 2 and list(cells.values()).count("–") == (not kept)


def test_the_better_of_two_answers():
    """Una cella che andava bene non si perde se la seconda volta è peggiore."""
    wrong = ("it wins", ["s3"], "it wins")
    ask = Ask(answer(GOOD, Main_result=wrong), answer(GOOD, Needs=wrong))
    assert ROW in table.rows(UNIT, MATERIAL, ask)


@pytest.mark.parametrize("copied, text, put", [
    ("cuts attacks by up to 76%", "attacks fall by 76%", "Attacks fall by up to 76%"),
    ("with about 12 words", "19% with 12 words", "19% with about 12 words")])
def test_the_limit_of_a_number_is_put_back(copied, text, put):
    ask = Ask(answer(GOOD, Main_result=(copied, ["s3"], text)))
    assert f"| {put} |" in table.rows(UNIT, MATERIAL, ask)
    assert len(ask.first) == 1


@pytest.mark.parametrize("name, row, again", [
    (("", [], ""), "| Rossia (2021) [", False),  # gli autori non gliene hanno dato uno
    (("SieveNet", ["s1"], "Sieve-Net"), "| Sieve-Net [", False),  # scritto in un altro modo
    (("reads each", ["s1"], "PromptGuard"), "| Rossia (2021) [", True),
    (("reads each prompt", ["s1"], "Each prompt"), "| Rossia (2021) [", False),  # che cos'è
    (None, "| Rossia (2021) [", True)])
def test_the_name_of_a_row_is_in_its_sentences(name, row, again):
    ask = Ask(answer(GOOD, Work=name))
    assert table.rows(UNIT, MATERIAL, ask).splitlines()[2].startswith(row)
    assert len(ask.first) == 1 + again


@pytest.mark.parametrize("answers", [
    ["{\"What it does\": 1"], ["{ \"other\": 2}"], [RuntimeError("moderato")],
    [answer(GOOD, What_it_does=("", [], "–"))]])
def test_without_what_a_paper_does_there_is_no_row(answers):
    assert table.rows(UNIT, MATERIAL, Ask(*answers)) == f"{HEADER}{OTHER}"
    assert table.rows(UNIT, MATERIAL, Ask(*answers, others=answers)) == ""


def test_a_refusal_after_a_good_answer_keeps_it():
    ask = Ask(answer(GOOD, Needs=None), RuntimeError("moderato"))
    assert "| Reads every prompt twice | – | Attacks on" in table.rows(UNIT, MATERIAL, ask)


def test_a_row_knows_what_the_text_says_of_its_paper():
    """Con un altro risultato dello stesso lavoro, chi legge crede a un errore."""
    ask = Ask(answer(GOOD))
    table.rows(UNIT, MATERIAL, ask, marked=(
        "Lists fail. SieveNet cuts attacks by up to 76% [Rossi_2021_P1:s3]. It reads twice, and "
        "others count [Rossi_2021_P1:s1; Rossi_2022_P2:s1].\n\n"
        "| Work | What it does |\n|---|---|\n"))
    both = "- It reads twice, and others count.\n"
    assert f"says of it:**\n\n- SieveNet cuts attacks by up to 76%.\n{both}\n#" in ask.first[0]
    assert f"says of it:**\n\n{both}\n#" in ask.prompts["=== P2 "][0]
    ask = Ask(answer(GOOD))
    table.rows(UNIT, MATERIAL, ask)
    assert "says of it:**\n\n(nothing)\n" in ask.first[0]


@pytest.mark.parametrize("title, said, result", [
    ("Two alarms at home: study protocol for a trial", "We will visit 40 homes.", True),
    ("Two alarms at home: a trial protocol", "We will visit 40 homes.", True),
    ("Two alarms at home: protocol for a series of small trials", "It will be tried.", True),
    ("Two alarms at home: a trial protocol", "We visited 40 homes.", False),  # è già fatto
    # Un protocollo di un altro genere, e un futuro che non è un piano degli autori.
    ("A protocol for a network of alarms", "We will visit 40 homes.", False),
    ("A protocol for structural studies", "We will visit 40 homes.", False),
    ("Protocol buffers and alarms: an empirical study", "We will visit 40 homes.", False),
    ("Two alarms at home: a trial protocol", "A bell will ring at once.", False),
    ("An exercise protocol for patients", "We will visit 40 homes.", False)])
def test_a_protocol_has_no_result_yet(title, said, result):
    one = material(source(1, ("O", "We compare two alarms."), ("O", said), title=title),
                   source(2, ("O", "We count 12 lists.")))
    does = {"What it does": ("We compare two alarms", ["s1"], "compares two alarms")}
    row = table.rows(UNIT, one, Ask(answer(does))).splitlines()[2]
    assert row == ("| Rossia (2021) [Rossi_2021_P1:s1,s2] | Compares two alarms | – | "
                   "None yet: it is a protocol | – |" if result else
                   "| Rossia (2021) [Rossi_2021_P1:s1] | Compares two alarms | – | – | – |")
    given = does | {"Main result": ("We compare two alarms", ["s1"], "both ring")}
    assert "| Both ring |" in table.rows(UNIT, one, Ask(answer(given)))


@pytest.mark.parametrize("cell, shown", [
    ("a list of prompts", "A list of prompts"), ("low-cost sensors", "Low-cost sensors"),
    ("mHealth app", "mHealth app"), ("p = 0.03 at once", "p = 0.03 at once"),
    ("k-means on prompts", "k-means on prompts"), ("12 lists", "12 lists")])
def test_a_cell_starts_with_a_capital(cell, shown):
    one = material(source(1, ("O", f"We tried {cell}.")), source(2, ("O", "We count 12 lists.")))
    row = table.rows(UNIT, one, Ask(answer({"What it does": (cell, ["s1"], cell)})))
    assert row.splitlines()[2].split(" | ")[1] == shown


def test_an_unreachable_model_stops():
    with pytest.raises(LLMUnavailable):
        table.rows(UNIT, MATERIAL, Ask(LLMUnavailable("giù")))


def test_a_paper_left_out_has_no_row():
    assert table.rows(UNIT, MATERIAL, Ask(answer(GOOD)), {"Rossi_2022_P2"}) == f"{HEADER}{ROW}"


def test_surveys_have_their_own_columns():
    covers = {"What it covers": ("It covers 12 lists", ["s1"], "12 lists")}
    some = material(*(source(n, ("O", "It covers 12 lists."), title=f"A survey of lists {n}")
                      for n in (1, 2)))
    # Nel corpo ce n'è solo di quelle con un risultato loro, come le meta-analisi.
    found = table.rows(UNIT, some, Ask(answer(covers), others=[answer(covers)]))
    assert found.startswith("| Work | What it covers | Main result | Limits and scope |\n")
    assert found.count("| 12 lists | – | – |") == 2
    # Nella loro sezione anche se il titolo non lo dice.
    theirs = UNIT.model_copy(update={"key": "related_surveys"})
    found = table.rows(theirs, MATERIAL, Ask(answer(
        {"What it covers": ("only on English prompts", ["s5"], "English prompts")})))
    assert found.startswith("| Work | What it covers | How it orders it | What it leaves open |\n")


@pytest.mark.parametrize("given, fields, names", [
    ("ListX", [{}, {}], ["ListX (2021)", "ListX (2022)"]),
    ("", [{"authors": ["Ada Müller", "B. Wei 0001"]}, {"authors": ["Zou, Andy", "C D", "E F"]}],
     ["Müller and Wei (2021)", "Zou et al. (2022)"]),
    ("", [{"authors": []}, {"years": set()}], ["Title 1 (2021)", "Rossib"]),
    (["ListX", "", "", ""], [{}] * 4, [f"Rossi{one} (202{n})" for n, one in enumerate("abcd", 1)]),
    (["ListX", "ListY", "", ""], [{}] * 4, ["ListX", "ListY", "Rossic (2023)", "Rossid (2024)"])])
def test_the_name_of_a_row(given, fields, names):
    """I nomi, se ne ha uno almeno la metà; se no, come fra gli studi clinici, gli autori."""
    given = given or [""] * len(fields) if not isinstance(given, str) else [given] * len(fields)
    rows = {n: (name, source(n, **some)) for n, (name, some) in enumerate(zip(given, fields), 1)}
    assert list(table._names(rows).values()) == names


@pytest.mark.parametrize("name, said, is_one", [
    *((name, f"{name} reads.", True) for name in (
        "SieveNet", "Llama Guard", "Tree of Attacks", "Llama Guard 2", "UK Biobank", "Mask R-CNN",
        "Women's Health Initiative", "CheckMate 067", "Greedy Search (GS)", "T5", "word2vec",
        "fastText", "ResNet-50", "BERT", "β-VAE", "Tübingen Study")),
    ("Reformer", "We introduce Reformer, which hashes.", True),
    ("Crescendo", "We present a new attack, called Crescendo.", True),
    ("Pilates", "We propose Pilates exercises.", False), ("Pilates", "Pilates helps.", False),
    ("Network meta-analysis", "Network meta-analysis ranks them.", False),
    ("Umbrella Review", "This umbrella review ranks them.", False),
    ("MCE on LBP", "We study MCE on LBP.", False), ("RCT", "This RCT has two arms.", False),
    ("exercise by mode", "We split exercise by mode.", False)])
def test_what_a_work_is_is_not_its_name(name, said, is_one):
    cell = table._cell({"words": said, "sentences": ["s1"], "text": name}, 1,
                       source(1, ("O", said)), table._WORK)
    assert (cell.text, cell.wrong) == (name if is_one else "", ())


@pytest.mark.parametrize("name, fields, is_one", [
    ("Mamba", {"title": "Mamba: Linear-Time Sequences"}, True),
    ("Tree of Attacks", {"title": "Tree of Attacks: Attacking Models"}, True),
    ("Umbrella Review", {"title": "An Umbrella Review of Sensors"}, False),
    ("Yoga", {"title": "Yoga: a systematic review"}, False), ("Yoga", {"title": "Yoga"}, False),
    ("Pilates", {"name": "Pilates"}, True)])
def test_the_title_can_give_the_name(name, fields, is_one):
    cell = table._cell({"words": "It reads the prompt", "sentences": ["s1"], "text": name}, 1,
                       source(1, ("O", f"It reads the prompt: {name.lower()}."), **fields),
                       table._WORK)
    assert (cell.text, cell.wrong) == (name if is_one else "", ())


@pytest.mark.parametrize("usable, needs, studied, column", [
    ("yy", "yy", "yy", "Needs"), ("yy", "yn", "yy", "Studied on"), ("yy", "yn", "yn", "Needs"),
    ("yy", "nn", "nn", "Needs"), ("yy", "nn", "ny", "Studied on"), ("yn", "yy", "yy", "Needs"),
    ("nn", "yy", "yy", "Studied on"), ("nn", "yy", "yn", "Needs"),
    ("nn", "nn", "nn", "Studied on")])
def test_a_table_asks_what_its_papers_say(usable, needs, studied, column):
    """Di cose da usare che cosa serve, di studi su chi sono stati fatti; o l'altra colonna, se
    quella che va resta quasi vuota."""
    said = {"Studied on": ("count 12 lists", ["s1"], "12 lists"), "Needs": ("We", ["s1"], "lists")}
    asks = [answer({"What it does": ("We count 12 lists", ["s1"], "counts 12 lists")} | {
        name: cell for name, cell in said.items()
        if {"Needs": needs, "Studied on": studied}[name][n] == "y"}) for n in (0, 1)]
    some = material(*(source(n, ("O", "We count 12 lists."), usable=usable[n - 1] == "y")
                      for n in (1, 2)))
    ask = Ask(asks[0], others=[asks[1]])
    found = table.rows(UNIT, some, ask)
    assert found.startswith(f"| Work | What it does | {column} | Main result | Limits and scope |")
    assert all(f'- "{name}" (at most' in ask.first[0] for name in said)
    cells = [line.split(" | ")[2] for line in found.splitlines()[2:]]
    full = needs if column == "Needs" else studied
    assert [cell != "–" for cell in cells] == [one == "y" for one in full]
