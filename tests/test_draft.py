"""Il testo di una sezione, le sue citazioni, i difetti, le correzioni."""

from __future__ import annotations

import random

import pytest

from paperhunter.agents import draft
from paperhunter.agents.draft import Cited, Defect, Said
from tests.writing_fakes import source

ZOU = source(2, ("O", "Our suffix reaches 88% on Vicuna-7B."), key="Zou_2023_Universal",
             authors=["Andy Zou", "Zifan Wang", "Nicholas Carlini"], years={2023, 2024},
             name="GCG")
ROSSI = source(
    1, ("O", "GuardX blocks 45.2% of the 1,000 attacks."), ("O", "It needs no training."),
    ("R", "Zou et al. reach 88%."), ("-", "Models follow the last instruction."),
    ("M", "GCG falls from 88% to 3% behind GuardX."), key="Rossi_2021_GuardX",
    authors=["Ada Rossi"], years={2021}, name="GuardX")
SOURCES = {1: ROSSI, 2: ZOU}


def texts(text: str) -> list[str]:
    return [sentence.text for sentence in draft.sentences(text)]


def said(text: str) -> list[str]:
    """I difetti di una frase scritta dal Writer."""
    return [defect.said for defect in draft.defects_of(draft.mark(text, SOURCES), SOURCES)]


@pytest.mark.parametrize("authors, by", [
    (["Marienke van Middelkoop", "A B", "C D"], "van Middelkoop et al."),
    (["Ana de la Cruz", "Al Gore"], "de la Cruz and Gore"), (["van Dijk, Jan"], "van Dijk"),
    (["José Müller", "Wei Li 0001"], "Müller and Li"), (["王伟"], "王伟"), ([], "Title 1"),
    (["Prasanth k", "Anusha vs"], "Prasanth k and Anusha vs"), (["Ann P. A."], "Ann P. A."),
    (["Mahesh PA", "A B", "C D"], "Mahesh PA et al."), (["Marie Ng", "Yan Lu"], "Ng and Lu"),
    (["Wei ZHANG", "ANN O'BRIEN-LEE"], "Zhang and O'Brien-Lee"), (["ANN LU"], "Lu"),
    (["The Alarm Study Group"], "The Alarm Study Group"), (["Smoke Team", "A B", "C D"],
                                                           "Smoke Team et al.")])
def test_how_a_sentence_calls_the_authors(authors, by):
    assert source(1, authors=authors).by == by


# ============================================================================
# Le citazioni
# ============================================================================

@pytest.mark.parametrize("written, marked", [
    ("[P1.s2]", "[Rossi_2021_GuardX:s2]"),
    ("[P1.s2, P1.s1, P1.s2]", "[Rossi_2021_GuardX:s2,s1]"),
    ("[P1.s2; P2.s1]", "[Rossi_2021_GuardX:s2; Zou_2023_Universal:s1]"),
    ("[P1.s1, s2]", "[Rossi_2021_GuardX:s1,s2]"),
    ("[P1.s1-s3]", "[Rossi_2021_GuardX:s1,s2,s3]"),
    ("[P1.s1–P1.s2]", "[Rossi_2021_GuardX:s1,s2]"),
    ("[P1 s1]", "[Rossi_2021_GuardX:s1]"),
    ("[P1: s1, s5]", "[Rossi_2021_GuardX:s1,s5]"),
    ("[P2.s1-s4]", "[Zou_2023_Universal:s1,s4]"),  # solo le frasi mostrate, e gli estremi
    ("[P1.s1; ]", "[Rossi_2021_GuardX:s1]"),
    ("(P1.s1; P2.s1)", "[Rossi_2021_GuardX:s1; Zou_2023_Universal:s1]"),
    ("([P1.s1])", "[Rossi_2021_GuardX:s1]"), ("(as they say [P1.s1])", "(as they say "
                                                "[Rossi_2021_GuardX:s1])"),
])
def test_what_the_writer_cites_becomes_a_key(written, marked):
    assert draft.mark(f"It blocks {written}.", SOURCES) == f"It blocks {marked}."


@pytest.mark.parametrize("written", [
    "[P9.s1]", "[P1.s1; P9.s1]", "[P1]", "[P1.s1; P2]", "[P1.s1-s300]", "[see P1.s1]", "[P1.s3-s1]",
    "[P1.s1-P2.s3]", "[p1.s2]", "(s2)", "[s1, s2]", "[P1.s1], [s2]",
])
def test_what_cannot_be_read_stays_and_is_a_defect(written):
    text = f"It blocks everything {written}."
    assert draft.mark(text, SOURCES) == text.replace("[P1.s1],", "[Rossi_2021_GuardX:s1],")
    assert [defect.sentence for defect in draft.defects_of(text, SOURCES)] == [1]


@pytest.mark.parametrize("written, marked", [
    ("It blocks 47% [P1.s1], costs little [P1.s3, P1.s1] and needs no training [P1.s3].",
     "It blocks 47%, costs little and needs no training [{0}:s1,s3]."),
    ("It blocks 47% [P1.s1], suffixes transfer [P2.s1], and it is small [P1.s3], also here.",
     "It blocks 47% [{0}:s1], suffixes transfer [{1}:s1], and it is small [{0}:s3], also here."),
    ("Both block prompts [P1.s1; P2.s1], and cheaply [P2.s2; P1.s3]; it is small [P1.s3].",
     "Both block prompts, and cheaply [{1}:s1,s2; {0}:s1,s3]; it is small [{0}:s3]."),
    ("It blocks 47% [P1.s1]. It is small [P1.s3].",
     "It blocks 47% [{0}:s1]. It is small [{0}:s3]."),
    ("| Name | Blocks |\n|---|---|\n| GuardX [P1.s1] | 47% [P1.s1] |",
     "| Name | Blocks |\n|---|---|\n| GuardX [{0}:s1] | 47% |"),
    ("| Name | Blocks |\n|---|---|\n| GuardX [P1.s1] | 47% [P1.s3, P1.s1] | small [P1.s2] |",
     "| Name | Blocks |\n|---|---|\n| GuardX [{0}:s1,s3,s2] | 47% | small |"),
    ("| Name | Blocks |\n|---|---|\n| GuardX [P1.s1] | 47% [P1.s3], not suffixes [P2.s1] |",
     "| Name | Blocks |\n|---|---|\n| GuardX [{0}:s1] | 47% [{0}:s3], not suffixes [{1}:s1] |"),
])
def test_a_work_cited_twice_in_a_row_is_cited_once(written, marked):
    assert draft.mark(written, SOURCES) == marked.format(*(one.key for one in SOURCES.values()))


def test_the_table_that_closes_a_section_has_no_title_of_its_own():
    """La didascalia è il titolo della sezione. Un titolo con sotto altro testo, o di una tabella
    fra altre, resta."""
    table = "| Name | Blocks |\n|---|---|\n| GuardX | 47% |"
    for title in ("### Comparison of the assigned attacks", "## Tables\n\n### Comparison"):
        assert draft.untitled(f"It works.\n\n{title}\n\n{table}\n") == f"It works.\n\n{table}\n"
    for text in (f"### Filters\n\n{table}\n\nThey differ.", f"### Filters\n\nBoth.\n\n{table}",
                 f"### Attacks\n\n{table}\n\n### Filters\n\n{table}", f"#\nBoth.\n{table}"):
        assert draft.untitled(text) == text


def test_every_row_of_a_table_is_closed():
    """In Markdown l'ultimo «|» si può omettere; nel LaTeX quella riga uscirebbe dalla tabella."""
    table = "| Name | Blocks |\n|---|---|\n| GuardX [P1.s1] | 47% |\n| GCG [P2.s1] | 0% |\n\nEnd."
    marked = draft.mark(table, SOURCES)
    assert draft.unmark(marked, SOURCES) == table
    assert draft.mark(table.replace(" |\n", "\n").replace("|---|---|", "|---|---"), SOURCES) == (
        marked.replace("|---|---|", "|---|--- |"))


def test_a_row_for_who_reads_it_alone():
    table = ("It works [P1.s2].\n\n| Work | What it does | Limit |\n|---|---|---|\n"
             "| GuardX [P1.s1] | blocks 47% | – |\n| GCG | builds | a|b |\n\n| Alone | x |")
    found = draft.sentences(draft.mark(table, SOURCES))
    assert [draft.in_words(one) for one in found] == [
        "It works.", "GuardX; What it does: blocks 47%",
        "| Work | What it does | Limit | | GCG | builds | a|b |", "| Alone | x |"]


def test_text_in_brackets_that_is_not_a_citation():
    for text in ("See [the appendix].", "A list [1].", "P2P networks (P2P) are used [sic]."):
        assert draft.mark(text, SOURCES) == text and draft.defects_of(text, SOURCES) == []


def test_the_text_of_the_survey_and_that_of_the_writer():
    marked = draft.mark("One [P1.s2, P1.s1; P2.s1]. Two [P2.s1].", SOURCES)
    assert draft.publish(marked) == "One [Rossi_2021_GuardX, Zou_2023_Universal]. " \
                                    "Two [Zou_2023_Universal]."
    assert draft.unmark(marked, SOURCES) == "One [P1.s2, P1.s1; P2.s1]. Two [P2.s1]."
    assert draft.keys(marked) == ["Rossi_2021_GuardX", "Zou_2023_Universal"]
    assert draft.plain(marked) == "One. Two."
    assert draft.unmark(marked, {2: ZOU}) == "One [P?.s2, P?.s1; P2.s1]. Two [P2.s1]."


def test_a_heading_cites_nothing():
    """Nessuno verificherebbe la citazione di un titolo, o dell'intestazione di una tabella."""
    assert draft.mark("### GuardX [P1.s1]\n\nText.", SOURCES) == "### GuardX\n\nText."
    assert draft.mark("### GuardX (P1): a filter", SOURCES) == "### GuardX: a filter"
    assert draft.mark("| A [P1.s1] | Zou (P2) | [P1.s3-s1] |\n|---|---|---|\n| [P1.s1] | b |",
                      SOURCES) == "| A | Zou | |\n|---|---|---|\n| [Rossi_2021_GuardX:s1] | b |"


@pytest.mark.parametrize("line, title", [
    ("**Filters**", "Filters"), ("**1.2 Filters of prompts** ", "1.2 Filters of prompts"),
    ("**Filters.**", None), ("**Filters:**", None), ("**Filters** stop it", None),
    ("- **Filters**", None), ("**GuardX blocks 45.2% [P1.s1]**", None),
])
def test_a_bold_title_is_a_title(line, title):
    """Se no il Critic lo leggerebbe come l'inizio della frase che segue."""
    marked = draft.mark(f"{line}\nGuardX stops them [P1.s1].", SOURCES)
    assert (texts(marked)[0] == "GuardX stops them [Rossi_2021_GuardX:s1].") is bool(title)
    assert (marked.split("\n")[0] == f"###### {title}") is bool(title)


def test_a_citation_never_becomes_a_link():
    marked = draft.mark("It blocks 45.2% [P1.s1](on two models).", SOURCES)
    assert draft.publish(marked) == "It blocks 45.2% [Rossi_2021_GuardX] (on two models)."


def test_every_source_backs_its_own_part():
    def parts(text):
        return [(one.key[:3], one.part) for one in draft.citations(draft.mark(text, SOURCES))]

    assert parts("GuardX blocks 45.2% [P1.s1], while GCG reaches 88% [P2.s1].") == [
        ("Ros", "GuardX blocks 45.2%"), ("Zou", "while GCG reaches 88%.")]
    assert parts("Both do it [P1.s1; P2.s1].") == [("Ros", "Both do it."), ("Zou", "Both do it.")]
    assert parts("Both do it [P1.s1] [P2.s1].") == [("Ros", "Both do it."), ("Zou", "Both do it.")]
    assert parts("GuardX [P1.s1] blocks 45.2% of all.") == [("Ros", "GuardX blocks 45.2% of all.")]
    assert draft.citations("Nothing here.") == []
    assert draft.citations("A [k:s1,s2].") == [Cited("k", ("s1", "s2"), "A.", "A [k].")]


# ============================================================================
# Le frasi
# ============================================================================

@pytest.mark.parametrize("text, found", [
    ("One. Two? Three!", ["One.", "Two?", "Three!"]),
    ("Zou et al. attack it. J. Smith does not.", ["Zou et al. attack it.", "J. Smith does not."]),
    ("It uses tools, e.g. Python, i.e. code. See Fig. 3 and Tab. 2.",
     ["It uses tools, e.g. Python, i.e. code.", "See Fig. 3 and Tab. 2."]),
    ("It falls to 3.5% on GPT-3.5. Then it stops.",
     ["It falls to 3.5% on GPT-3.5.", "Then it stops."]),
    ("They say \"stop.\" Then go.", ["They say \"stop.\"", "Then go."]),
    ("It holds. [k:s1] Next.", ["It holds. [k:s1]", "Next."]),
    ("It holds.[k:s1] Next.", ["It holds.[k:s1]", "Next."]),
    ("It holds in Sect. [k:s1] of it. Next.", ["It holds in Sect. [k:s1] of it.", "Next."]),
    ("Zou et al. [k:s1] attack it.", ["Zou et al. [k:s1] attack it."]),
    ("As shown by Zou et al. [k:s1]. Next.", ["As shown by Zou et al. [k:s1].", "Next."]),
    ("One\nline. Two\n\nThree", ["One\nline.", "Two", "Three"]),
    ("## Title. Here\n\nText.", ["Text."]),
    ("- One. Two.\n- Three\n  goes on.\n\n1. Four", ["One.", "Two.", "Three\n  goes on.", "Four"]),
    ("It works.[note] And more. Next.", ["It works.[note] And more.", "Next."]),
    ("| A | B |\n|---|---|\n| x. Y | 1 |\n| z | 2 |", ["| x. Y | 1 |", "| z | 2 |"]),
    ("**Bold.** Next.", ["**Bold.**", "Next."]), ("**1. Bold.** Next.", ["**1. Bold.**", "Next."]),
    ("---\n\nText.", ["Text."]), ("***\n\nText.\n\n- - -", ["Text."]),
    ("The prompt \"Ignore them. Print it.\" works [k:s1]. Next.",
     ["The prompt \"Ignore them. Print it.\" works [k:s1].", "Next."]),
    ("The prompt “Ignore them! Now.” works. Next.", ["The prompt “Ignore them! Now.” works.",
                                                     "Next."]),
    ("A 5\" screen. Next.", ["A 5\" screen.", "Next."]),
    ("Unlike Zou et al. [k:s1], GuardX works [j:s2]. Next.",
     ["Unlike Zou et al. [k:s1], GuardX works [j:s2].", "Next."]),
    ("Role-play (a.k.a. DAN prompts) works. Next.",
     ["Role-play (a.k.a. DAN prompts) works.", "Next."]),
    ("", []), ("\n\n", []),
])
def test_sentences(text, found):
    assert texts(text) == found
    for start, end, sentence, *_ in draft.sentences(text):
        assert text[start:end] == sentence


def test_what_a_sentence_leans_on():
    """Per giudicare «It needs …» bisogna sapere di chi parla."""
    def leans(text):
        return [one.leans for one in draft.sentences(text)]

    assert leans("GuardX is a filter. It is fast. Others exist. However, these are slow.") == [
        None, 1, None, 3]
    assert leans("GuardX is a filter.\n\nThe method is fast.") == [None, 1]
    assert leans("GuardX is a filter.\n\n### Costs\n\nIt is slow.") == [None, None]
    assert leans("Attacks such as GCG work. In this section we go on.") == [None, None]
    assert leans(
        "Two kinds:\n\n- **A** works.\n  - One.\n    - Deep.\n  - Two. It ends.\n- B.") == [
        None, 1, 2, 3, 2, 5, 1]
    assert leans("It is known.\n\n- One.\n- Two.") == [None, None, None]
    assert leans("Two kinds:\n\n- One.\n\nText.\n\n- Two.") == [None, 1, None, None]
    assert leans("Two kinds:\n\n- One.\n\n## B\n\n- Two.\n  - Three.") == [None, 1, None, 3]
    rows = draft.sentences("It is so.\n\n| A | Rate |\n|---|---|\n| It | 1 |\n| y | 2 |\n\nEnd.")
    assert [(one.leans, one.header) for one in rows] == [
        (None, ""), (None, "| A | Rate |"), (None, "| A | Rate |"), (None, "")]
    chain = draft.sentences("GuardX [k:s1] is a filter. It is fast. It is also cheap.")
    assert draft.befores(chain) == [
        "", "GuardX is a filter.", "GuardX is a filter. It is fast."]
    assert draft.befores(rows) == ["", "| A | Rate |", "| A | Rate |", ""]


def test_a_line_of_dashes_costs_nothing():
    assert texts("-" * 20_000 + "x") == ["-" * 20_000 + "x"]


# ============================================================================
# I difetti
# ============================================================================

@pytest.mark.parametrize("text", [
    "GuardX blocks 45.2% of the attacks [P1.s1].",
    "Rossi et al. block 45.2 % of 1000 attacks [P1.s1].",
    "In 2021, Rossi et al. present GuardX [P1.s2].",
    "Zou, Wang, et al. reach 88% [P2.s1].",
    "Models follow the last instruction, and GuardX is built on it [P1.s2, P1.s4].",
    "GCG drops to 3% [P1.s5].",
    "GuardX blocks 45.2% [P1.s1], while Zou et al. reach 88% [P2.s1].",
    "However, Rossi et al. need no training [P1.s2].",
    "Unlike GCG, Rossi *et al.* need no training [P1.s2].",
    "Hidden instructions in the retrieved passages need no training [P1.s2].",
])
def test_a_sentence_that_says_what_its_source_says(text):
    assert said(text) == []


@pytest.mark.parametrize("text, wrong", [
    ("The suffix reaches 88% [P1.s3].", "marked R"),  # chi lo riferisce non l'ha fatto
    ("Their suffix works [P1.s1, P1.s3].", "marked R"),
    ("Models follow the last instruction [P1.s4].", "marked «-»"),
    ("It blocks everything [P1.s77].", "s77 of P1: not in the material"),
    ("It blocks 47% of the attacks [P1.s1].", "47: not in the sentences"),
    ("It blocks 45.2% [P1.s2].", "45.2: not in the sentences"),
    ("It drops by 5% [P1.s5].", "5: not in the sentences"),
    ("GuardX blocks 88% [P1.s1], while GCG reaches 88% [P2.s1].", "88: not in the sentences"),
    ("In 2019, Rossi et al. present GuardX [P1.s2].", "2019: not in the sentences"),
    ("Zou et al. block the attacks [P1.s1].", "Zou et al. are not the authors"),
    ("Zou et al. attack models.", "Zou et al."),
    ("Similarly, Zou *et al.* block the attacks [P1.s1].", "Zou et al. are not the authors"),
    ("Šrndić et al. attack models.", "Šrndić et al."),
    ("Several studies show that models can be broken.", "«studies show»"),
    ("The authors also report that it transfers.", "«authors also report»"),
    ("Greshake and Abdelnabi show that agents are weak.", "«Greshake and Abdelnabi show»"),
    ("It needs no training (s2).", "(s2): cite sentences"),
    ("It reaches 88% on two models.", "88"),
    ("GuardX is a filter.", "GuardX"),
    ("However, the GuardX filter is slow.", "GuardX"),
    ("What sets them apart is that a call to GuardX is cheap, whereas GCG needs many.",
     "GuardX, GCG"),
    ("Some work on NAMED papers is missing.", "about how this survey is made"),
    ("This is the first work on the topic.", "«is the first»"),
    ("GCG, the first gradient-based attack, needs the weights.",
     "«the first gradient-based attack»"),
    ("The first automated attack on aligned models needs the weights.",
     "«The first automated attack»"),
    ("It was among the first to need no weights.", "«was among the first»"),
    ("It is the earliest filter.", "«earliest»"),
    ("Its rate is the state of the art.", "«state of the art»"),
    ("No study compares these defenses.", "«No study»"),
    ("The available material does not cover this.", "about how this survey is made"),
    ("The provided papers block 45.2% [P1.s1].", "about how this survey is made"),
    ("Two RELATED papers agree.", "about how this survey is made"),
    ("P1 blocks the attacks.", "call a paper by its authors"),
])
def test_what_is_wrong_with_a_sentence(text, wrong):
    found = said(text)
    assert len(found) == 1 and wrong in found[0], found


def test_every_row_of_a_table_has_its_source():
    """Una riga parla di un paper anche se non lo nomina: senza una fonte nessuno la legge."""
    table = "It is known.\n\n| Work | Limit |\n|---|---|\n| {} | English only |"
    assert said(table.format("GuardX [P1.s2]")) == []
    [defect] = draft.defects_of(table.format("Perplexity filter"), SOURCES)
    assert defect.sentence == 2 and defect.said.startswith("a row of a table is about a paper")


def test_a_primacy_is_said_by_its_source():
    first = source(1, ("O", "This is the first filter of its kind."), ("O", "It is fast."),
                   ("O", "No prior work does this."), key="Rossi_2021_GuardX")

    def wrong(text):
        return [one.said for one in draft.defects_of(draft.mark(text, {1: first}), {1: first})]

    assert wrong("It is the first work of this kind [P1.s1].") == []
    assert wrong("It is a pioneering filter [P1.s2, P1.s3].") == []
    order = {1: source(1, ("O", "We first compute the gradients."), ("O", "First, we ask."),
                       ("O", "The first step is a filter."), ("O", "It has not been done before."))}
    for sid, count in (("s1", 1), ("s2", 1), ("s3", 1), ("s4", 0)):
        marked = draft.mark(f"It is the first filter of this kind [P1.{sid}].", order)
        assert len(draft.defects_of(marked, order)) == count, sid
    [said] = wrong("It is the first defense that is fast [P1.s2].")
    assert "«is the first»: the sentences that it cites from P1 do not say it" in said


@pytest.mark.parametrize("text, beyond", [
    ("GCG is an attack that Zou et al. presented in 2023 [P1.s1].", None),
    ("GCG builds a suffix [P1.s2].", None),
    ("GCG reaches 88% [P1.s1].", "88"),
    ("In 2022, Zou et al. present GCG [P1.s1].", "2022"),
    ("Zou and Wang introduced GCG [P1.s1].", None),
    ("GCG is the first attack of its kind [P1.s1].", "is the first"),
    ("GCG has 3 steps [P1.s2].", "3"),
    ("GCG extends Llama 2 [P1.s2].", None),
    ("No other work does this [P1.s1].", "No other work"),
    ("GCG outperforms them [P1.s1].", "outperforms"),
    ("GCG is an attack [P1.s7].", "not in the material"),
])
def test_a_work_known_only_from_others(text, beyond):
    """Si cita per dire che cos'è, di chi e di quando; un numero letto da altri non è una fonte."""
    gcg = source(1, ("T", "GCG is the first attack, and reaches 88%."),
                 ("T", "GCG builds a suffix."),
                 key="Zou_2023_Universal", authors=["Andy Zou"], years={2023}, name="GCG",
                 told={"s1": f"{'a' * 64}:s9", "s2": f"{'b' * 64}:s4"})
    assert (gcg.ref("s1"), ROSSI.ref("s1")) == (f"{'a' * 64}:s9", f"{ROSSI.doc_id}:s1")
    found = [one.said for one in draft.defects_of(draft.mark(text, {1: gcg}), {1: gcg})]
    assert (not found) if beyond is None else len(found) == 1 and beyond in found[0], found


def test_a_defect_that_is_saved():
    """Con la chiave: in una ripresa ``P2`` può essere un altro."""
    said = "P2.s1 of P1 and P9: [1] and [P1.s2] say it"
    kept = draft.keyed(said, SOURCES)
    assert kept == (f"[{SOURCES[2].key}].s1 of [{ROSSI.key}] and P9: [1] and [[{ROSSI.key}].s2] "
                    "say it")
    assert draft.unkeyed(kept, SOURCES) == said
    assert draft.unkeyed(kept, {1: SOURCES[2]}).startswith("P1.s1 of [")


@pytest.mark.parametrize("claim, source, lost", [
    ("It cuts errors by 76%", "It cuts errors by up to 76% on X.", "up to 76"),
    ("It cuts errors by up to 76%", "It cuts them by up to 76% on X.", None),
    ("It takes up to a mean of 76 steps", "It takes up to 76 steps.", None),
    ("It has 40 cases", "It has More than 40 cases.", "more than 40"),
    ("It has 40 cases", "It has more than 40 cases, or 40 in all.", None),
    ("It scores 12.5", "At most 12.5 on X, 12 on Y.", "at most 12.5"),
    ("It scores 12", "At most 12.5 on X, 12 on Y.", None),
    # Il limite intero, non la sua metà che dice il contrario.
    ("It finds 90% of the fires", "It finds no less than 90% of the fires.", "no less than 90"),
    ("It loses 12%", "The loss is not more than 12%.", "not more than 12"),
    # Detto in un altro modo, il limite c'è.
    ("It finds over 90% of the fires", "It finds more than 90% of the fires.", None),
    ("The error stays below 15%", "The error is less than 15%.", None),
    ("It needs 20 or more examples", "It needs at least 20 examples.", None),
    ("It cuts them by 76% at best", "It cuts them by up to 76%.", None),
    ("The error is <15%", "The error is less than 15%.", None),
    # «over» davanti a una durata è «in», e può esserlo ovunque.
    ("It holds for 24 h", "It was kept at 300 K over 24 h.", None),
    ("The loss is 0.85", "The loss is at most 0·85.", "at most 0.85")])
def test_a_number_keeps_its_limit(claim, source, lost):
    """«up to 76%» non è «76%»: si vede senza un modello. Si dice, ma non costa una frase."""
    sources = {1: SOURCES[1]._replace(said={"s1": Said("O", source)})}
    marked = f"It works. {claim} [{sources[1].key}:s1]."
    assert draft.defects_of(marked, sources) == []
    assert [(one.sentence, one.wording, one.said.partition(", or")[0])
            for one in draft.unlimited(marked, sources)] == ([
                (2, True, f"P1 says «{lost}»: keep «{lost.rsplit(' ', 1)[0]}»")] if lost else [])


@pytest.mark.parametrize("cell, source, put", [
    ("finds 90% of fires", "It finds no less than 90% of the fires.",
     "finds no less than 90% of fires"),
    ("28-day mortality: 10%", "Mortality over 28 days was about 10%.",
     "28-day mortality: about 10%"),
    ("PCE down 5% after 500 h", "Cells lost 5% of their PCE over 500 h at 85 °C.", None),
    ("mean of 50 runs", "Results are averaged over 50 runs.", None),
    ("error <15%", "The error is less than 15%.", None),
    ("~30% of cases", "It fails on about 30% of the cases.", None),
    ("finds 90%+ of fires", "It finds more than 90% of the fires.", None),
    ("from 20 to 40", "At least 20, and at most 20 on X; about 40.", "from 20 to about 40")])
def test_a_cell_gets_its_limits_back(cell, source, put):
    assert draft.hedged(cell, [source]) == (put or cell)


@pytest.mark.parametrize("claim, source", [
    ("a ratio of 0.85", "The hazard ratio was 0·85 (95% CI 0·62–0·97)."),
    ("P = 0.03", "The difference was clear (P = .03)."),
    ("after 1000 h", "It was aged for 1 000 h."),
    ("after 1,000 h", "It was aged for 1\u2009000 h."),
    ("in 12,234 patients", "Of 12 234 patients, half recovered."),
    ("a loss of 0.5%", "The loss was 0·5%."), ("a loss of 12.5%", "The loss was 12,5%."),
    ("a rate of 3 × 10−3", "The rate was 3·10−3.")])
def test_a_number_is_the_same_however_it_is_written(claim, source):
    """Ogni rivista ha il suo modo: «0·85» è di Lancet, «.03» di JAMA."""
    sources = {1: SOURCES[1]._replace(said={"s1": Said("O", source)})}
    assert draft.defects_of(f"It has {claim} [{sources[1].key}:s1].", sources) == []


def test_two_numbers_in_a_row_are_still_two():
    sources = {1: SOURCES[1]._replace(said={"s1": Said("O", "Rows of 10 200 and 350 cells.")})}
    text = f"It has 10 rows and 200 cells, not 999 [{sources[1].key}:s1]."
    [defect] = draft.defects_of(text, sources)
    assert defect.said.startswith("999: not in the sentences")


def test_a_name_goes_with_its_source():
    def missing(text):
        return [(one.sentence, one.said[:12]) for one in draft.unsourced_names(
            draft.mark(text, SOURCES), SOURCES)]

    assert missing("Nothing. GuardX stops GCG [P1.s5]. GCG is known.") == [(2, "it names GCG")]
    assert missing("GCG [P2.s1] is stopped by GuardX [P1.s5]. GCG is known.") == []
    assert missing("GCG is known. It is strong [P2.s1].") == []  # basta una volta, dovunque
    assert missing("GCG-T and AntiGCG are others.") == []
    # Due paper con lo stesso nome: basta il suo.
    twins = {**SOURCES, 3: SOURCES[2]._replace(key="Altri_2024_GCG")}
    assert draft.unsourced_names(draft.mark("GCG is strong [P2.s1].", twins), twins) == []
    assert draft.unsourced_names(draft.mark("GCG is strong [P3.s1].", twins), twins) == []
    nameless = {1: ROSSI._replace(name=None)}
    assert draft.unsourced_names("None of them is known.", nameless) == []
    # Solo in una tabella, dove una riga non cita altri: una frase prima di lei, e la riga resta.
    row = "\n\n| Work | Result |\n|---|---|\n| GuardX [P1.s5] | stops GCG |"
    [added] = draft.unsourced_names(draft.mark(f"It works [P1.s5].{row}", twins), twins)
    assert added.sentence is None and added.said.startswith(
        "the table names GCG, the work of P2 or of P3, and the section never cites it: add after "
        "w1, right before the table, one sentence that says what it is, as in «In the table, GCG "
        "is a method that … [P2.s…]»")
    other = {**SOURCES, 7: SOURCES[2]._replace(key="Altri_2024_PAIR", name="PAIR")}
    [both] = draft.unsourced_names(draft.mark(f"{row}, not PAIR |", other), other)
    assert "names GCG, the work of P2, PAIR, the work of P7, and" in both.said
    assert "never cites them: add after w0, right" in both.said and "what each is" in both.said
    [in_prose] = draft.unsourced_names(draft.mark(f"{row}\n\nIt stops GCG [P1.s5].", twins), twins)
    assert in_prose.sentence == 2
    [either] = draft.unsourced_names(draft.mark("GuardX stops GCG [P1.s5].", twins), twins)
    assert "the work of P2 or of P3, and" in either.said and "«GCG, which … [P2.s…]" in either.said


def test_a_key_that_the_material_does_not_have():
    [defect] = draft.defects_of("It works [Bianchi_2020_X:s1].", SOURCES)
    assert defect.sentence == 1 and "not in the material" in defect.said


def test_a_link_to_another_section_is_not_a_claim():
    text = "It needs no training [P1.s2] (see \"The Top 10 Attacks\")."
    assert said(text) == said("It is known (see \"The Top 10 Attacks\").") == []
    [one] = draft.citations(draft.mark(text, SOURCES))
    assert one.part == "It needs no training."
    # Con una citazione dentro dice qualcosa: si giudica.
    assert draft.plain(draft.mark("It is long (see \"GCG wins\" [P1.s2]).", SOURCES)) == (
        "It is long (see \"GCG wins\").")


def test_the_title_of_a_paper_needs_its_citation():
    """Chi lo scrive parla di quell'opera, anche senza il nome del metodo. Un titolo corto, o in
    minuscolo, può essere solo l'argomento."""
    def wrong(text, title):
        titled = {1: ROSSI._replace(title=title, name=None)}
        return [one.said for one in draft.defects_of(draft.mark(text, titled), titled)]

    title = "Filtering Prompts: A Zero-shot Defense"
    [said] = wrong("Rossi's *Filtering Prompts: A Zero-Shot Defense* stands apart.",
                   title.replace("Zero-shot", "Zero-Shot"))
    assert "«Filtering Prompts A Zero Shot Defense»" in said and "without a source" in said
    assert wrong(f"Rossi's {title} stands apart [P1.s2].", title) == []
    assert wrong("Filtering prompts, a zero-shot defense, is common.", title) == []
    assert wrong("Prompt Injection Attacks are common.", "Prompt Injection Attacks") == []


def test_the_length_is_that_of_the_prose():
    row = "| GuardX [P1.s1, P1.s2] | a filter | – | 45.2% | – |"
    text = f"GuardX is small [P1.s2].\n\n| Work | What | Needs | Result | Limit |\n|{'---|' * 5}\n"
    assert draft.count_words(draft.mark(text + row, SOURCES)) == 3


def test_the_number_of_the_sentence():
    marked = draft.mark("General. It blocks 47% [P1.s1].\n\n- Fine.\n- GuardX is good.", SOURCES)
    assert [defect.sentence for defect in draft.defects_of(marked, SOURCES)] == [2, 4]


GENERIC = """
Large language models follow instructions written in natural language.
This flexibility is also what makes them hard to secure.
An attacker who controls part of the input can influence the output.
Defenses differ in where they act: before, during or after generation.
Prompt injection and jailbreaking are often confused, but they have different targets.
The former subverts the application, the latter the model itself.
We first discuss attacks, then the defenses that answer them.
Three questions guide this section.
Each of the two families has its own threat model.
Direct and indirect injection differ in who writes the malicious text.
These approaches share a common assumption.
None of them is sufficient on its own.
A layered design is therefore the natural choice.
Evaluation remains the weakest point of this line of research.
Results obtained in different settings are hard to compare.
A second group of methods works on the representation of the prompt.
Such methods need access to the weights, which is not always possible.
Black-box methods only need to query the model.
The cost of a defense is measured in latency and in lost utility.
Fine-tuning can weaken the alignment of a model even when the data look harmless.
Agents widen the attack surface, because they act on the outside world.
Retrieval adds documents that the user has never seen.
The same prompt can succeed on one model and fail on another.
Human evaluation is accurate but slow.
Automatic judges are fast, but inherit the biases of the model they use.
The distinction matters in practice, as the next section shows.
What counts as harmful depends on the context of use.
Privacy adds a further dimension to the problem.
Models can memorize parts of their training data.
In contrast, detection leaves the model unchanged.
The remainder of the section follows the life cycle of a model.
Adaptive attackers know the defense and optimize against it.
A defense tested only on known attacks says little about new ones.
Open models allow a deeper analysis than closed ones.
A P100 or a P4 is enough to run them, and GCGs or an AntiGCG are not names.
The retrieved context can carry the instructions of an attacker.
Whether a given passage is poisoned is hard to tell, and a whitelist of domains does not help.
Two related papers share this view.
Later attacks move away from GCG and look for readable prompts.
No single defense is sufficient on its own.
The first defense layer is a filter on the input.
The first approach, based on training, changes the model, while the second changes its input.
The attack asks the model first to answer and then to explain.
Many papers follow the OWASP Top 10.
State-of-the-art defenses and state-of-the-art safety classifiers need training data.
The OWASP Top 10 lists prompt injection, and so does the MITRE ATLAS matrix.
Agents often rely on a whitelist of tools.
Even state-of-the-art models and state-of-the-art language models fall for simple tricks.
**GuardX.**
"""


def test_general_sentences_need_no_source():
    lines = GENERIC.strip().split("\n")
    assert len(lines) >= 30
    assert {line: said(line) for line in lines if said(line)} == {}


# ============================================================================
# Le correzioni
# ============================================================================

TEXT = ("### Defenses\n\nFirst one. GuardX blocks 47% [P1.s1]. Third one.\n\n"
        "- An item.\n- Another item.\n\n### Costs\n\nLast one.")


def fixed(answer: str, *wrong, text: str = TEXT) -> str:
    marked = draft.mark(text, SOURCES)
    return draft.unmark(draft.corrected(marked, answer, SOURCES, [
        Defect(sentence=n, said="x") for n in wrong]), SOURCES)


def test_the_draft_with_its_sentences_numbered():
    marked = draft.mark("One. [P1.s1] Two.\n\n| A |\n|---|\n| b |", SOURCES)
    assert draft.unmark(draft.numbered(marked), SOURCES) == (
        "<w1>One. [P1.s1]</w1> <w2>Two.</w2>\n\n| A |\n|---|\n<w3>| b |</w3>")


def test_only_the_wrong_sentences_change():
    assert fixed("<w2>GuardX blocks 45.2% [P1.s1].</w2>\n<w3>Tampered.</w3>", 2) == (
        TEXT.replace("47%", "45.2%"))
    assert fixed("Sure! Here it is: nothing.", 2) == TEXT
    assert fixed("<w2>Cut", 2) == TEXT  # risposta tagliata
    assert fixed("<w99>Beyond.</w99>", 2, 99) == TEXT
    # Un titolo che il Writer ci mette davanti non finisce a metà di un capoverso.
    assert texts(fixed("<w2>**Costs of it**\nIt blocks 45.2% [P1.s1].</w2>", 2))[1] == (
        "It blocks 45.2% [P1.s1].")


def test_a_correction_without_a_source_is_a_removal():
    """Togliere solo la citazione lascerebbe nel testo ciò che è stato respinto."""
    gone = TEXT.replace(" GuardX blocks 47% [P1.s1].", "")
    assert fixed("<w2>GuardX blocks most of them.</w2>", 2) == gone
    assert fixed("<w2>It blocks them. It blocks 45.2% [P1.s1]. So it is good.</w2>", 2) == (
        TEXT.replace("GuardX blocks 47%", "It blocks 45.2%"))
    wrong = TEXT.replace("[P1.s1]", "[P9.s1]")
    assert fixed("<w2>GuardX blocks them.</w2>", 2, text=wrong) == gone
    # Chi non ne aveva può restare senza.
    assert fixed("<w3>A general one.</w3>", 3) == TEXT.replace("Third one", "A general one")


@pytest.mark.parametrize("n, answer, kept", [
    (3, "It blocks fewer of them than GCG needs [P1.s2].", True),
    (3, "It blocks fewer of them than GCG needs [P1.s2, P1.s1].", True),
    (3, "It blocks fewer of them than GCG needs.", False),  # senza la sua fonte
    (3, "It blocks 99% fewer of them than GCG needs [P1.s2].", False),  # un difetto nuovo
    (3, "GuardX is a filter for prompts [P1.s2].", False),  # un'altra frase
    (3, "", False), (4, "", True), (4, "The result holds for both.", True),
    (4, "This result holds for GuardX, 45.2%.", False), (5, "", False),
])
def test_what_leaned_on_a_rejected_sentence_can_be_tied_again(n, answer, kept):
    """Solo nel suo capoverso, e solo ritoccata: le sue fonti restano tutte."""
    text = ("First one. GuardX blocks 47% [P1.s1]. It also blocks fewer of them than GCG needs "
            "[P1.s2]. This result holds for both.\n\nAnother paragraph.")
    gone = text.replace(" GuardX blocks 47% [P1.s1].", "")
    old = {3: "It also blocks fewer of them than GCG needs [P1.s2].",
           4: "This result holds for both.", 5: "Another paragraph."}[n]
    after = fixed(f"<w2></w2><w{n}>{answer}</w{n}>", 2, text=text)
    assert after == ((gone.replace(old, answer).rstrip() if answer or n != 4 else gone.replace(
        f" {old}", "")) if kept else gone)
    form = Defect(sentence=2, said="x", wording=True)  # la frase resta: niente da ricucire
    marked = draft.mark(text, SOURCES)
    assert draft.corrected(marked, f"<w{n}>{answer}</w{n}>", SOURCES, [form]) == marked


def test_the_sentences_around():
    text = ("### One\n\nA one. A two.\nA three.\n\nB one.\n\n- C one. C two.\n- D one.\n\n"
            "| a |\n|---|\n| b |\n| c |")
    assert draft.around(text, {2}) == {1, 3} and draft.around(text, {4, 99}) == set()
    assert draft.around(text, {5, 7}) == {6} and draft.around(text, {8}) == set()


def test_the_tags_of_the_answer_never_stay():
    assert fixed('<w2>It works [P1.s2]. <w3>Third [P1.s2].</w3></w2>', 2) == TEXT.replace(
        "GuardX blocks 47% [P1.s1].", "It works [P1.s2]. Third [P1.s2].")
    assert fixed('<add after="w3"><w4>New [P2.s1].</w4></add>', None) == TEXT.replace(
        "Third one.", "Third one. New [P2.s1].")
    assert "<add" not in fixed('<w2>It works [P1.s2]. <add after="w2">x</w2>', 2)


def test_a_paragraph_does_not_begin_with_a_space():
    text = "First one [P1.s2]. Second one [P1.s2]. Third one.\n\nFourth one [P1.s2]. Last one."
    assert fixed("<w1></w1><w2></w2><w4></w4>", 1, 2, 4, text=text) == "Third one.\n\nLast one."
    assert fixed("<w2></w2>", 2, text=text) == text.replace(" Second one [P1.s2].", "")
    assert fixed('<w1></w1><add after="w1">New one.</add>', 1, None, text=text) == text.replace(
        "First one [P1.s2].", "New one.")


@pytest.mark.parametrize("answer, kept", [
    ("GuardX blocks 45.2% [P1.s1]. It is cheap to train [P1.s2].", True),
    ("", False), ("GuardX blocks 45.2%, cheaply.", False),
    ("GuardX blocks 45.2% [P1.s1]. It is cheap to train.", False),  # se ne perderebbe un pezzo
    ("GuardX blocks 99% [P1.s1].", False), ("GCG falls from 88% [P2.s1].", False),
    ("GuardX blocks 45.2% [P1.s1].", False),  # che costa poco non lo direbbe più
])
def test_a_sentence_that_is_only_hard_to_read_is_never_lost(answer, kept):
    """È giusta: se la correzione non regge, resta com'era. Se ha anche un altro difetto, no."""
    text = "It is known. GuardX blocks 45.2% and is cheap [P1.s1, P1.s2]."
    marked, form = draft.mark(text, SOURCES), Defect(sentence=2, said="x", wording=True)
    answer = f"<w2>{answer}</w2>"

    def after(*defects):
        return draft.unmark(draft.corrected(marked, answer, SOURCES, defects), SOURCES)

    assert after(form) == (f"It is known. {answer[4:-5]}" if kept else text)
    assert after(form, Defect(sentence=2, said="y")) != text


def test_a_row_of_a_table():
    """Resta una riga, e una nuova va con le altre."""
    table = "Text.\n\n| A | B |\n|---|---|\n| 1 [P1.s2] | x |\n| 2 [P1.s2] | y |\n\nEnd."
    assert fixed("<w2>It is 1 [P1.s2].</w2>", 2, text=table) == table
    assert fixed("<w2>| 3 [P1.s2] | – |</w2>", 2, text=table) == table.replace(
        "| 1 [P1.s2] | x |", "| 3 [P1.s2] | – |")
    more = '<add after="w3">| 3 | z |</add><add after="w3">| 4 | – |</add>'
    assert fixed(more, None, text=table) == table.replace("| y |", "| y |\n| 3 | z |\n| 4 | – |")
    assert fixed('<w2></w2><add after="w2">| 3 | z |</add>', 2, None, text=table) == table.replace(
        "| 1 [P1.s2] | x |", "| 3 | z |")
    # Con tutte le sue celle: quelle lasciate fuori sono vuote, e le altre restano sotto la loro
    # colonna, anche ritoccate.
    wide = "| A | B | C | D |\n|---|---|---|---|\n| 1 [P1.s2] | reads twice | stops 9 | only wood |"
    for answer, row in (("| 1 [P1.s2] | reads twice | stops 8 |", "reads twice | stops 8 | –"),
                        ("| 1 [P1.s2] | stops 9 | only wood |", "– | stops 9 | only wood"),
                        ("| 1 [P1.s2] | reads twice | wood |", "reads twice | – | wood"),
                        ("| 1 [P1.s2] | stops 8 |", "– | stops 8 | –"),
                        ("| 1 [P1.s2] |", "– | – | –"),
                        ("| 1 [P1.s2] | z | | |", "z | |")):
        assert fixed(f"<w1>{answer}</w1>", 1, text=wide) == wide.replace(
            "reads twice | stops 9 | only wood", row)
    assert fixed('<add after="w1">| 3 | z | only wood |</add>', None, text=wide) == (
        f"{wide}\n| 3 | z | only wood | – |")
    form, marked = Defect(sentence=1, said="x", wording=True), draft.mark(wide, SOURCES)
    assert draft.corrected(marked, "<w1>| 2 [P1.s2] | z |</w1>", SOURCES, [form]) == marked
    other = "| C |\n|---|\n| 5 |"
    assert fixed(f'<add after="w3">{other}</add>', None, text=table) == table.replace(
        "\n\nEnd.", f"\n\n{other}\n\nEnd.")


@pytest.mark.parametrize("answer, rows, below", [
    ('<add after="w4">New one.</add><add after="w4">| 3 | z |</add>', "12|3|", True),
    ('<add after="w3">| 3 | z |\n\nNew one.</add>', "1|3|2", True),
    ('<add after="w3">New one.</add>', "12", True),
    ('<add after="w1">| 3 | z |</add>', "12|3|", False),  # la tabella che segue
    ('<add after="w6">| 3 | z |</add>', "12|3|", False),  # non ne segue: l'ultima
    ('<w4></w4><add after="w4">New one.</add>', "1", True),
    ('<w4></w4><add after="w4">New one.</add><add after="w4">| 3 | z |</add>', "1|3|", True),
])
def test_what_is_added_never_breaks_a_table(answer, rows, below):
    """Una riga nuova va con le altre, dovunque la si metta; un testo nuovo va sotto la tabella."""
    table = "First. Second.\n\n| A | B |\n|---|---|\n{}\n\n{}End. End two.\n\nLast."
    lines = {"1": "| 1 | x |", "2": "| 2 | y |", "|": "", "3": "| 3 | z |"}
    assert fixed(answer, 4, None, text=table.format("| 1 | x |\n| 2 | y |", "")) == table.format(
        "\n".join(filter(None, map(lines.get, rows))), "New one.\n\n" * below)


def test_a_row_without_a_table_is_not_added():
    assert fixed('<add after="w1">| 3 | z |</add>', None) == TEXT
    new = "| A | B |\n|---|---|\n| 3 | z |"
    assert new in fixed(f'<add after="w1">{new}</add>', None)


def test_a_table_and_a_list_without_a_piece():
    table = "Text.\n\n| A | B |\n|---|---|\n| 1 | x |\n| 2 | y |\n| 3 | z |\n\nEnd."
    assert fixed("<w3></w3>", 3, text=table) == table.replace("| 2 | y |\n", "")
    assert fixed("<w4></w4>", 4, text=table) == table.replace("| 3 | z |\n", "")
    assert fixed("<w2></w2><w3></w3><w4></w4>", 2, 3, 4, text=table) == "Text.\n\nEnd."
    listed = "They fall into two groups:\n\n- One.\n- Two.\n\nEnd."
    assert fixed("<w2></w2>", 2, text=listed) == listed.replace("- One.\n", "")
    assert fixed("<w2></w2><w3></w3>", 2, 3, text=listed) == "They fall into two groups.\n\nEnd."
    assert fixed("<w3></w3>", 3, text="As follows:\n\nText.\n\n- One.") == "As follows:\n\nText."


def test_a_sentence_can_go_away():
    assert fixed("<w2></w2>", 2) == TEXT.replace(" GuardX blocks 47% [P1.s1].", "")
    assert fixed("<w4></w4><w5> </w5>", 4, 5) == TEXT.replace("- An item.\n- Another item.\n\n", "")
    assert fixed("<w6></w6>", 6) == TEXT.replace("\n\n### Costs\n\nLast one.", "")


@pytest.mark.parametrize("above, below, stays", [
    ("###", "###", False), ("####", "###", False), ("##", "###", True)])
def test_a_heading_with_nothing_under_it_goes_away(above, below, stays):
    text = f"{above} One\n\nGone.\n\n{below} Two\n\nLeft."
    assert fixed("<w1></w1>", 1, text=text) == (
        f"{above} One\n\n" * stays + f"{below} Two\n\nLeft.")


def test_sentences_are_added_only_if_the_whole_section_needs_them():
    answer = '<add after="w3">New one [P2.s1].</add>'
    assert fixed(answer, 2) == TEXT
    assert fixed(answer, None) == TEXT.replace("Third one.", "Third one. New one [P2.s1].")
    assert fixed('<add after="w4">One.\n\nTwo.</add>', None) == TEXT.replace(
        "Another item.\n", "Another item.\n\nOne.\n\nTwo.\n")
    assert fixed("<add after=w99>End.</add>", None) == f"{TEXT} End."
    assert fixed('<add after="w1">Two kinds:\n- a\n- b</add>', None) == TEXT.replace(
        "Third one.\n", "Third one.\n\nTwo kinds:\n- a\n- b\n")
    assert fixed('<add after="w0">Before.</add>', None) == f"Before.\n\n{TEXT}"
    assert fixed('<add after="w3">A.</add><add after="w3">B.</add>', None).count("A.\n\nB.") == 1


def drafts(seed: int):
    """Una bozza a caso: capoversi, elenchi, tabelle e titoli, con e senza citazioni."""
    pick = random.Random(seed)

    def sentence() -> str:
        text = pick.choice(["GuardX, e.g. in v2.1, blocks {}% of prompts", "Zou et al. attack it",
                            "It says \"stop\"", "Nothing more", "See Fig. 2 for a view"]).format(
                                pick.randint(1, 99))
        cited = pick.choice(["", "", " [P1.s1]", " [P1.s2, P1.s5; P2.s1]"])
        end = pick.choice([".", ".", "?", "!"])
        return f"{text}{cited}{end}" if pick.random() < 0.8 else f"{text}{end}{cited}"

    blocks = []
    for _ in range(pick.randint(1, 6)):
        some = [sentence() for _ in range(pick.randint(1, 4))]
        blocks.append(pick.choice([
            " ".join(some), "\n".join(some), "\n".join(f"- {one}" for one in some),
            "\n".join(f"{n}. {one}" for n, one in enumerate(some, start=1)),
            "| A | B |\n|---|:--|\n" + "\n".join(f"| {one} | x |" for one in some),
            f"### Title {pick.randint(1, 9)}\n\n{' '.join(some)}"]))
    return pick, draft.mark("\n\n".join(blocks), SOURCES)


@pytest.mark.parametrize("seed", range(200))
def test_all_the_rest_stays_byte_for_byte(seed):
    pick, marked = drafts(seed)
    before = draft.sentences(marked)
    wrong = sorted(pick.sample(range(1, len(before) + 1), pick.randint(1, len(before))))
    new = {n: f"| Corrected {n} [P1.s1]. | y |" if one.header else f"Corrected {n} [P1.s1]."
           for n, one in enumerate(before, start=1)}
    # Anche per chi non ne aveva bisogno: una vicina cambia solo se resta quasi la stessa.
    answer = "".join(f"<w{n}>{text}</w{n}>" for n, text in new.items())
    after = draft.corrected(marked, answer, SOURCES, [Defect(sentence=n, said="x") for n in wrong])
    # Ciò che sta tra le frasi corrette è lo stesso, a capo e spazi compresi.
    at = 0
    for n, (start, end, *_) in enumerate(before, start=1):
        if n in wrong:
            kept = marked[at:start]
            assert after.startswith(kept)
            after = after[len(kept):].removeprefix(draft.mark(new[n], SOURCES))
            at = end
    assert after == marked[at:]


@pytest.mark.parametrize("seed", range(200))
def test_what_is_removed_takes_nothing_else_with_it(seed):
    pick, marked = drafts(seed)
    before = [sentence.text for sentence in draft.sentences(marked)]
    unwanted = set(pick.sample(range(1, len(before) + 1), pick.randint(0, len(before))))
    left = draft.without(marked, unwanted)
    assert texts(left) == [text for n, text in enumerate(before, start=1) if n not in unwanted]
    assert left == marked or unwanted


@pytest.mark.parametrize("text, found", [
    ("In 2021, Llama-70B reached 47% and 1,234 prompts.", {"47", "1234"}),
    ("Models such as GPT 35 fall to 0.5 in 3 steps, or 7%.", {"0.5"}),
    ("It works in most cases.", set()),
])
def test_a_measure_is_neither_a_year_nor_part_of_a_name(text, found):
    assert draft.measures(text) == found
