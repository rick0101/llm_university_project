"""Una sezione per punti: il piano, un capoverso alla volta, la chiusura, la tabella."""

from __future__ import annotations

import json
import re

import pytest

from paperhunter.agents import draft, points
from paperhunter.agents import writer_agent as writer
from paperhunter.agents.state import SectionOutline
from paperhunter.config import settings
from paperhunter.errors import LLMUnavailable
from paperhunter.llm.client import LLMRefusal
from paperhunter.utils.prompt_loader import get_prompt
from tests.writing_fakes import Llm, everywhere, material, source

UNIT = SectionOutline(key="a", title="Filters", description="What {filters} do", order=1,
                      key_topics=["lists"], target_length_words=320,
                      papers=[f"doi:{n}" for n in range(1, 5)])
MATERIAL = material(
    source(1, ("O", "ListX blocks 91% of {known} prompts."), ("R", "GCG reaches 88%."),
           ("-", "Prompts are text."), name="ListX"),
    source(2, ("O", "MeaningX loses only six points on paraphrases."), name="MeaningX"),
    source(3, ("O", "Our attack passes every list."), name="PassX"),
    source(4, ("O", "We count 12 lists.")),
    source(5, ("O", "GCG builds a suffix."), name="GCG"))


def item(work: str, *sentences: str, fact: str = "it blocks prompts") -> dict:
    return {"work": work, "role": "shows", "does": "It reads the prompt.", "fact": fact,
            "sentences": list(sentences)}


def plan(*changed: tuple, **fields) -> str:
    """Un piano di due punti; ``changed``: (punto, voce, che cosa c'è al suo posto)."""
    made = {"points": [
        {"claim": "A list protects until it changes.", "link": "What does a list know?",
         "evidence": [item("ListX", "P1.s1"), item("PassX", "P3.s1")],
         "so_what": "A list needs its paraphrases."},
        {"claim": "Meaning resists rewording", "link": "What is left?",
         "evidence": [item("MeaningX", "P2.s1"), item("Lists", "P4.s1")], "so_what": "Ask why."}],
        "rule": "First who writes the prompts.", "then": "Give up the long lists.",
        "choice": [{"case": "A public service", "evidence": [item("MeaningX", "P2.s1")]}]} | fields
    for point, place, other in changed:
        made["points"][point]["evidence"][place] = other
    return f"```json\n{json.dumps(made)}\n```"


PARAGRAPHS = ["<p>A list protects until it changes. ListX blocks 91% of prompts [P1.s1].\n"
              "Another attack passes it [P3.s1].</p>",
              "<p>Meaning resists rewording. MeaningX loses six points [P2.s1].</p>",
              "<p>The choice depends on who writes. MeaningX serves a public service [P2.s1].</p>"]


@pytest.fixture(autouse=True)
def without_the_whole_reading(monkeypatch):
    monkeypatch.setattr(settings.agents, "critic_two_pass", False)
    monkeypatch.setattr(SectionOutline, "min_words", 0)


@pytest.fixture
def say(monkeypatch):
    def fake(**answers) -> Llm:
        llm = Llm(**{"planner": [plan()], "paragraph": list(PARAGRAPHS), **answers})
        everywhere(monkeypatch, llm)
        return llm

    return fake


def test_a_section_is_written_point_by_point(say):
    llm = say()
    written = writer.write_section(UNIT, MATERIAL)
    assert [who for who, _ in llm.seen] == ["planner", *["paragraph"] * 3, *["row"] * 4, "revision"]
    assert written.text == (
        "A list protects until it changes. ListX blocks 91% of prompts [Rossi_2021_P1]. Another "
        "attack passes it [Rossi_2023_P3].\n\n"
        "Meaning resists rewording. MeaningX loses six points [Rossi_2022_P2].\n\n"
        "The choice depends on who writes. MeaningX serves a public service [Rossi_2022_P2].\n\n"
        "| Work | What it does | Needs | Main result | Limits and scope |\n|---|---|---|---|---|\n"
        "| ListX [Rossi_2021_P1] | One thing | – | – | – |\n"
        "| MeaningX [Rossi_2022_P2] | One thing | – | – | – |\n"
        "| Rossic (2023) [Rossi_2023_P3] | One thing | – | – | – |\n"
        "| Rossid (2024) [Rossi_2024_P4] | One thing | – | – | – |")
    asked, first, second, last, *rows, correction = (prompt for _, prompt in llm.seen)
    assert "- the whole section: it speaks of P4 only in the table" in correction
    for piece in (MATERIAL.text, "What {filters} do", "lists", "**Points.** 2,"):
        assert piece in asked

    # Chi scrive vede solo le frasi del suo punto, e il testo fin lì.
    assert ("- **ListX** (shows): It reads the prompt; it blocks prompts.\n"
            "  Paper: «Title 1», Anna Rossia, 2021\n"
            "  [P1.s1] ListX blocks 91% of {known} prompts.\n\n- **PassX**") in first
    for piece in ("**It argues that:** A list protects until it changes.\n",
                  "What does a list know?", "opens the section", "At most 130 words"):
        assert piece in first
    assert "six points on paraphrases" not in first and "GCG" not in first
    assert "Another attack passes it [P3.s1].\n" in second and "ListX blocks 91% of {" not in second
    assert "cases follow: First who writes the prompts.\n" in last
    assert "**Case 1:** A public service\n\n- **MeaningX**" in last
    assert "loses six points [P2.s1].\n\n## This paragraph" in last
    assert "A list needs its paraphrases." in first and "Ask why." not in second
    assert "opens like this**, and yours must not sound like them:\n\n(no other sec" in last

    # Una riga alla volta, e ognuna ha solo il suo paper.
    assert sorted(re.findall(r"^=== P(\d)", prompt, re.M) for prompt in rows) == [
        ["1"], ["2"], ["3"], ["4"]]


def test_the_code_decides_how_a_paragraph_ends(say):
    """Lasciati a sé, finiscono tutti con una morale: qui quello prima della chiusura finisce sui
    fatti, e poi uno sì e uno no."""
    three = json.loads(plan().strip("`json\n"))
    three["points"].insert(0, three["points"][0] | {"so_what": "Count what a list misses."})
    llm = say(planner=[json.dumps(three)], paragraph=[])
    writer.write_section(UNIT.model_copy(update={"target_length_words": 520}), MATERIAL)
    first, second, third, _ = llm.asked("paragraph")
    assert '"A list needs its paraphrases." It says what changes' in second
    for one, lesson in ((first, "Count what a list misses."), (third, "Ask why.")):
        assert "- It ends on its evidence" in one and lesson not in one
    # Senza una morale nel piano non se ne chiede una.
    for point in three["points"]:
        point.pop("so_what")
    llm = say(planner=[json.dumps(three)], paragraph=[])
    writer.write_section(UNIT.model_copy(update={"target_length_words": 520}), MATERIAL)
    assert all("- It ends on its evidence" in one for one in llm.asked("paragraph")[:3])


def test_only_the_last_section_of_a_chapter_says_what_to_give_up(say):
    chapter = SectionOutline(key="c", title="Chapter", order=0)
    one, two = (UNIT.model_copy(update={"key": key, "parent_key": "c"}) for key in "ab")
    for unit, then, last in ((one, "Give up the long lists.", False), (two, "", False),
                             (two, "Give up the long lists.", True)):
        llm = say(planner=[plan(then=then)])
        writer.write_section(unit, MATERIAL, outline=[chapter, one, two])
        closing = llm.asked("paragraph")[-1]
        assert ('as the facts of the cases show it: "Give up the long lists."' in closing) == last
        assert ("It ends on its last case" in closing) != last


@pytest.mark.parametrize("fact, seen", [
    ("it loses 6.5 points", True), ("it loses 7.5 points", False), ("it holds", False)])
def test_the_closing_knows_which_results_the_text_has_given(say, fact, seen):
    case = {"case": "A public service", "evidence": [item("MeaningX", "P2.s1", fact=fact)]}
    some = material(*(source(n, ("O", f"{name} loses 6.5 points, or 7.5 points, on paraphrases."),
                             name=name) for n, name in enumerate("ABCD", start=1)))
    llm = say(planner=[plan(choice=[case])], paragraph=[
        PARAGRAPHS[0], "<p>Meaning resists. MeaningX loses 6.5 points [P2.s1].</p>", PARAGRAPHS[2]])
    writer.write_section(UNIT, some)
    first, second, last = llm.asked("paragraph")
    told = ("The text so far has given its numbers: say in words what they decide, without them, "
            "in a sentence that can be checked alone.\n")
    assert (f"  Paper: «Title 2», Anna Rossib, 2022\n  {told}  [P2.s1] B loses" in last) == seen
    assert (told in last) == seen and told not in first + second


PROBLEMS = [{"title": "Lists that age", "hard": "Nobody owns the words."},
            {"title": "What nobody lists", "hard": "Meaning has no edges."}]
WHOLE = UNIT.model_copy(update={"papers": []})


def problems(**changed) -> str:
    """Il piano delle sfide aperte: due, ognuna con perché resta e che cosa la chiuderebbe."""
    made = json.loads(plan().strip("`json\n"))
    return json.dumps({"points": [
        point | one | {"settle": f"Try {one['title'].lower()} twice."} | changed
        for point, one in zip(made["points"], PROBLEMS)]})


def test_the_open_problems_are_written_one_by_one(say, monkeypatch):
    """Ognuno ha il suo titolo, e finisce con che cosa lo chiuderebbe: nessuna chiusura in fondo."""
    monkeypatch.setattr(settings.agents, "min_citations_per_section", 1)
    monkeypatch.delitem(settings.openrouter.role_models, "lead_writer")
    llm = say(planner=[problems()])
    unit = WHOLE.model_copy(update={"section_type": "discussion"})
    written = writer.write_section(unit, MATERIAL)
    assert re.findall(r"(?m)^### .*", written.text) == ["### Lists that age",
                                                        "### What nobody lists"]
    assert "### Lists that age\n\nA list protects until it changes. ListX" in written.text
    (prompt,), (first, second) = llm.asked("planner"), llm.asked("paragraph")
    assert "**Problems.** 2 of them." in prompt and not llm.asked("row")
    for said in ("**Its heading:** What nobody lists", "still open:** Meaning has no edges.",
                 "settle it:** Try what nobody lists twice.", "About 160 words",
                 "### Lists that age\n\nA list protects until it changes. ListX"):
        assert said in second and said not in first.replace("About 160 words", "")
    # Chi scrive ripete il titolo: tolto quello, resta un capoverso, e non un titolo lungo.
    for repeated in ("### Lists that age\n\n", "## Lists that age\n", "### "):
        say(planner=[problems()], paragraph=[PARAGRAPHS[0].replace("<p>", f"<p>{repeated}"),
                                             *PARAGRAPHS[1:]])
        assert writer.write_section(unit, MATERIAL).text.startswith(
            "### Lists that age\n\nA list protects until it changes. ListX blocks 91% of prompts [")
    # Un problema senza che cosa lo chiuderebbe si richiede, come un punto che non sta in piedi.
    llm = say(planner=[problems(settle=""), problems()])
    writer.write_section(unit, MATERIAL)
    assert '- point 2 has no "settle"' in llm.asked("planner")[1]


def lessons(**changed) -> str:
    """Il piano della conclusione: che cosa hanno in comune le sezioni, e consigli senza opere."""
    made = json.loads(plan().strip("`json\n"))
    return json.dumps(made | {
        "points": [point | {"across": f"Pattern {n}."} for n, point in enumerate(
            made["points"] + [made["points"][0] | {"so_what": "Count them."}])],
        "choice": [{"case": "A public service", "do": "Read the meaning.", "where": "Filters"}
                   | changed]})


def test_the_conclusion_says_what_no_section_says_alone(say, monkeypatch):
    """Ogni capoverso ha ciò che le sezioni hanno in comune, e le opere solo come prova; l'ultimo
    dice che cosa fare e dove lo si mostra, e finisce con l'ultima frase del survey."""
    monkeypatch.setattr(settings.agents, "min_citations_per_section", 1)
    monkeypatch.delitem(settings.openrouter.role_models, "lead_writer")
    llm = say(planner=[lessons()], paragraph=[*PARAGRAPHS[:2], *PARAGRAPHS[:1], PARAGRAPHS[2]])
    unit = WHOLE.model_copy(update={"section_type": "conclusion"})
    written = writer.write_section(unit, MATERIAL)
    (prompt,), (first, second, third, last) = llm.asked("planner"), llm.asked("paragraph")
    assert "You plan the conclusion" in prompt and "**What the survey covers:** " in prompt
    assert "**Points.** 3, each" in prompt  # con due citerebbe meno opere di quante ne servono
    assert "sections of the survey:** Pattern 0.\n" in first and "ListX blocks 91%" in first
    assert "sections of the survey:** Pattern 1.\n" in second
    assert '"Ask why." It says what changes' in second  # uno sì e uno no, come nel corpo
    assert "- It ends on its evidence" in first and "- It ends on its evidence" in third
    assert last.startswith("You write the last paragraph of a survey") and "a table" not in last
    assert ('**Case 1:** A public service\n\nWhat to do there: Read the meaning.\n'
            'The section that shows it: "Filters"\n') in last and "[P2.s1] Mean" not in last
    assert 'the last sentence of the survey: "Give up the long lists."' in last
    assert written.text.count("\n\n") == 3 and "|" not in written.text and not written.led_by
    # Un consiglio che non dice dove lo si mostra si richiede.
    llm = say(planner=[lessons(where=""), lessons()])
    writer.write_section(unit, MATERIAL)
    assert '- case 1 has no "where"' in llm.asked("planner")[1]


@pytest.mark.parametrize("words, number, each", [
    (100, "2", 130), (400, "2", 140), (642, "3 or 4", 170), (2000, "6 or 7", 170)])
def test_the_length_decides_how_many_points(say, words, number, each):
    llm = say(planner=[], paragraph=[])
    writer.write_section(UNIT.model_copy(update={"target_length_words": words}), MATERIAL)
    assert f"**Points.** {number}, each" in llm.asked("planner")[0]
    # Il piano finto dà il minimo dei punti che gli si chiedono.
    assert len(llm.asked("paragraph")) == int(number[0]) + 1
    assert f"At most {each} words" in llm.asked("paragraph")[0]


@pytest.mark.parametrize("changed, said", [
    ((1, 0, item("MeaningX", "P1.s2")), "point 2, MeaningX: s2 of P1: marked R"),
    ((1, 0, item("MeaningX", "P2.s7")), "point 2, MeaningX: s7 of P2: not in the material"),
    ((1, 0, item("MeaningX", "P9.s1")), "point 2, MeaningX: P9.s1: cite sentences"),
    ((1, 0, item("MeaningX")), "point 2, MeaningX: it does not give its sentences"),
    ((1, 0, item("Lists", "P4.s1")), "point 2 rests on 1 work: add another")])
def test_a_plan_with_a_point_that_does_not_stand_is_asked_again(say, changed, said):
    """Una voce si controlla come una frase della bozza."""
    llm = say(planner=[plan(changed), plan()])
    written = writer.write_section(UNIT, MATERIAL)
    first, second = llm.asked("planner")
    asked = second[len(first):]
    assert second.startswith(first) and f"- {said}" in asked and "- point 2 rests on 1 w" in asked
    assert "ListX blocks 91%" in written.text and len(llm.asked("paragraph")) == 3


@pytest.mark.parametrize("fact, seen", [
    ("it blocks 99%", ""), ("it was tried on GCG", ": It reads the prompt; it was tried on GCG.")])
def test_a_slip_does_not_cost_a_whole_plan(say, fact, seen):
    """Di una voce che non regge chi scrive vede solo le parole della fonte; un nome che nessuno
    cita lo trova chi rilegge la prosa."""
    llm = say(planner=[plan((0, 0, item("ListX", "P1.s1", fact=fact)))])
    writer.write_section(UNIT, MATERIAL)
    assert len(llm.asked("planner")) == 1
    assert (f"- **ListX** (shows){seen}\n  Paper: «Title 1», Anna Rossia, 2021\n"
            "  [P1.s1] ListX blocks 91% of {known} prompts.\n") in llm.asked("paragraph")[0]


def test_a_paper_called_by_its_label_has_its_authors(say):
    """«P3» è un'etichetta del materiale: la voce è giusta, e non perde le sue parole."""
    llm = say(planner=[plan((0, 1, item("P3", "P3.s1", fact="P3 passes every list (P3), as P9")))])
    writer.write_section(UNIT, MATERIAL)
    first = next(prompt for who, prompt in llm.seen if who == "paragraph")
    assert "- **Rossic** (shows): It reads the prompt; Rossic passes every list, as P9.\n" in first
    assert "[P3.s1] Our attack passes every list." in first


@pytest.mark.parametrize("unlike, again", [([4], 0), ([1], 0), ([], 0), ([3, 5], 1)])
def test_a_paper_unlike_the_others_has_its_place_in_the_argument(say, unlike, again):
    """In tabella non basta: è il più facile da lasciare fuori. ``P5`` non è della sezione."""
    alone = plan((0, 1, item("Lists", "P4.s1")))  # PassX non serve a nessun punto
    llm = say(planner=[alone, plan()])
    writer.write_section(UNIT.model_copy(update={
        "unlike": {f"doi:{n}": "" for n in unlike}}), MATERIAL)
    first, *others = llm.asked("planner")
    assert len(others) == again
    if others:
        assert "- P3 is marked UNLIKE THE OTHERS, and no point rests on it" in others[0]
        assert "- P5 is marked" not in others[0] and "[P3.s1]" in llm.asked("paragraph")[0]


@pytest.mark.parametrize("note, said", [
    ("", points._APART.format(note="")),
    ('It asks {why}. Set it against: "Title 9".', points._APART.format(
        note=points._NOTED.format("It asks {why}.")))])
@pytest.mark.parametrize("changed, there", [
    ((), True), (((1, 1, item("ListX", "P1.s1")),), False)])  # torna nel secondo punto
def test_a_paper_unlike_the_others_with_one_place_has_two_sentences(say, changed, there, note,
                                                                    said):
    llm = say(planner=[plan(*changed)])
    writer.write_section(UNIT.model_copy(update={"unlike": {"doi:1": note}}), MATERIAL)
    first, second, last = llm.asked("paragraph")
    assert (("  Paper: «Title 1», Anna Rossia, 2021\n" + said + "  [P1.s1] ListX")
            in first) is there
    assert (first + second + last).count("unlike the others of the section") == there


def test_the_better_plan_is_used_without_what_cannot_be_cited(say):
    """Chi scrive non vede mai la frase su altri, né una che non c'è."""
    wrong = (0, 0, item("ListX", "P1.s1", "P1.s2", "P1.s8", fact="it blocks 99%"))
    lost = (1, 1, item("GCG", "P1.s2"))
    llm = say(planner=[plan(wrong, lost), plan(wrong, lost, (1, 0, item("MeaningX", "P2.s7")))])
    writer.write_section(UNIT, MATERIAL)
    first, second, _ = llm.asked("paragraph")
    assert re.findall(r"^  \[(P.*?)\]", first, re.M) == ["P1.s1", "P3.s1"]
    assert re.findall(r"^  \[(P.*?)\]", second, re.M) == ["P2.s1"] and "**GCG**" not in second


@pytest.mark.parametrize("answers", [
    ["I cannot plan it.", "Still not."], [plan(points=[]), "{\"points\": [1, 2"],
    [plan(choice=[]), plan(choice=[])], [LLMRefusal("moderato")]])
def test_without_a_plan_the_section_is_one_request(say, caplog, answers):
    text = "ListX blocks 91% of prompts [P1.s1].\n\n| Work | Its own table |\n|---|---|\n| A | b |"
    llm = say(planner=list(answers), writer=[
        f"<section>\n{text}\n</section>\n<skipped>P4: it only counts</skipped>"])
    written = writer.write_section(UNIT, MATERIAL)
    prose, table = written.text.split("\n\n")
    assert prose == "ListX blocks 91% of prompts [Rossi_2021_P1]."
    assert table.startswith("| Work | What it does |") and table.count("One thing") == 3
    assert "Its own table" not in table and "P4]" not in table  # chi resta fuori non ha la riga
    assert [who for who, _ in llm.seen if who != "revision"] == [
        *["planner"] * len(answers), "writer", *["row"] * 3]
    assert "'a' non scritta per punti" in caplog.text
    [(_, prompt)] = [one for one in llm.seen if one[0] == "writer"]
    assert get_prompt("WRITER_CLOSING") in prompt


def test_who_does_not_write_a_paragraph_leaves_it_to_who_corrects(monkeypatch):
    llms = {"planner": Llm(planner=[plan()]), "writer": Llm(paragraph=[
        PARAGRAPHS[0], LLMRefusal("moderato"), "No.", *PARAGRAPHS[2:]])}
    llms["reviser"] = Llm(paragraph=PARAGRAPHS[1:])
    monkeypatch.setattr(writer, "get_llm", lambda role: llms[role])
    monkeypatch.setattr(settings.openrouter, "role_models", {"writer": "big/model"})
    written = writer.write_section(UNIT, MATERIAL)
    assert "MeaningX loses six points" in written.text
    assert [len(llms[who].asked("paragraph")) for who in ("writer", "reviser")] == [3, 2]


def test_a_paragraph_that_nobody_writes(say):
    """Il resto non si butta a metà: la sezione si chiede in una volta sola."""
    llm = say(paragraph=[PARAGRAPHS[0], "No.", LLMRefusal("moderato")],
              writer=["<section>\nIt is one [P1.s1].\n</section>"])
    assert writer.write_section(UNIT, MATERIAL).text.startswith("It is one [")
    assert len(llm.asked("writer")) == 1


def test_without_the_table_the_papers_that_miss_are_asked_for(say):
    llm = say(row=[LLMRefusal("moderato")] * 8, revision=[
        '<add after="w6">They count 12 lists [P4.s1].</add>'])
    written = writer.write_section(UNIT, MATERIAL)
    assert "|" not in written.text and "They count 12 lists [Rossi_2024_P4]." in written.text
    [prompt] = llm.asked("revision")
    assert "it does not cite P4, assigned to it" in prompt


def test_an_unreachable_model_stops_the_command(say):
    say(planner=[LLMUnavailable("giù")])
    with pytest.raises(LLMUnavailable):
        writer.write_section(UNIT, MATERIAL)


@pytest.mark.parametrize("given, refs", [
    (["P3.s17", " P3.s18 "], "P3.s17, P3.s18"), ("[P3.s17]", "P3.s17"),
    (["[P3.s17, P3.s18]", 4], "P3.s17, P3.s18"), (None, "")])
def test_the_sentences_of_an_item(given, refs):
    assert points._refs(given) == refs


@pytest.mark.parametrize("given, said", [
    ("It reads. Then it acts!", "It reads; Then it acts"), (["no"], ""),
    ("Zou et al. show it.", "Zou et al. show it"), ("Zou et al.", "Zou et al."),
    ("By 3.5 points, e.g. on X.", "By 3.5 points, e.g. on X")])
def test_an_item_is_one_sentence(given, said):
    """Se no la citazione, in fondo, varrebbe solo per l'ultima."""
    assert points._sentence(given) == said
    marked = draft.mark(f"{said} [P1.s1].", MATERIAL.sources)
    assert len(draft.sentences(marked)) == 1
