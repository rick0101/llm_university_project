"""L'outline dalla mappa del corpus (``paperhunter outline``), con un modello finto."""

from __future__ import annotations

import json
import random
import re
from types import SimpleNamespace

import pytest

from paperhunter import config as cfg
from paperhunter.agents.state import SectionOutline
from paperhunter.cards import builder
from paperhunter.catalog.store import Catalog
from paperhunter.errors import ConfigError
from paperhunter.models import CorpusMap, Difference, Outline
from paperhunter.postprocessing.latex_exporter import markdown_to_latex
from paperhunter.structure import corpus_map, differences, outline
from paperhunter.structure.outline import check
from tests import price_fakes
from tests.test_corpus_map import World, around, card, corpus, world  # noqa: F401
from tests.test_index import model  # noqa: F401
from tests.test_openrouter_acceptance import _cli
from tests.test_write_outline import VERIFIED_KEYS, _green_run


def small_map(papers: int = 60, topics: int = 6) -> tuple[CorpusMap, list]:
    """Sei argomenti da dieci paper: ``p001`` è del primo, ``p002`` del secondo..."""
    cards = [card(number, f"Topic{number % topics} paper {number}") for number in range(papers)]
    vectors = around(*(number % topics for number in range(papers)), spread=0.3)
    return corpus_map.build(corpus(*cards), vectors, "m"), cards


MAP, CARDS = small_map()
CODES = list(outline.codes_of(MAP))
OTHERS = differences.unlike(MAP, CARDS, {})


def answer(sections: int = 4, units: int = 3, codes=tuple(CODES)) -> dict:
    """Una proposta buona: i paper in ordine, divisi in parti uguali."""
    n = sections * units
    return {"sections": [{"title": f"Theme {i}", "description": "Why.", "subsections": [
        {"title": f"Part {i}.{j}", "description": "What.", "topics": ["one", "two"],
         "papers": list(codes[i * units + j::n]), "also": []} for j in range(units)]}
        for i in range(sections)]}


class Llm:
    """Dà le risposte una dopo l'altra (l'ultima si ripete); un'eccezione si solleva."""

    model = "acme/finto"

    def __init__(self, *answers) -> None:
        self.answers, self.prompts = list(answers), []

    def complete(self, prompt: str):
        if "resembles the others least" in prompt:  # di che cosa portano parla test_differences.py
            return SimpleNamespace(text='{"brings": "", "changes": "", "compare": []}')
        self.prompts.append(prompt)
        given = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(given, Exception):
            raise given
        return SimpleNamespace(text=given if isinstance(given, str) else json.dumps(given))


def placed(made: Outline) -> list[str]:
    return sorted(paper for section in made.sections for unit in section.units
                  for paper in unit.papers)


# ============================================================================
# La richiesta
# ============================================================================

def test_the_model_sees_every_paper_in_its_group():
    prompt = outline.prompt_for(MAP, CARDS, OTHERS)
    assert prompt == outline.prompt_for(MAP, CARDS[::-1], OTHERS)
    assert "\np001 | 2023 | defense | " in prompt and prompt.count(" | 2023 | ") == 60
    assert " | Topic0 paper 0 | A filter of prompts.\n" in prompt
    lines = prompt.splitlines()
    for name, group in MAP.groups.items():
        start = next(n for n, line in enumerate(lines) if line.startswith(f"[{name}] "))
        code = {work_id: code for code, work_id in outline.codes_of(MAP).items()}
        assert [line[:4] for line in lines[start + 1:start + 1 + len(group.works)]] == [
            code[work_id] for work_id in group.works]
    assert "arxiv:" not in prompt and "about 8 subsections" in prompt
    assert " | central | " not in prompt  # i più sono centrali: si segnala solo chi non lo è
    code = {work_id: code for code, work_id in outline.codes_of(MAP).items()}
    marked = re.findall(r"(?m)^(p\d+) \| 2023 \| defense \| outlier \| ", prompt)
    assert {code[work_id] for work_id in OTHERS} == set(marked) != set()
    assert "\n-> " not in prompt


def note(*compare: str, brings: str = "It asks who lives there.") -> Difference:
    return Difference(read_sha="0" * 64, brings=brings, changes="The others never did.",
                      compare=list(compare))


def test_a_paper_unlike_the_others_comes_with_what_it_brings():
    """L'appunto è sotto di lui, e chiama gli altri come li chiama l'elenco."""
    work_of = outline.codes_of(MAP)
    one = next(iter(OTHERS))
    lines = outline.prompt_for(MAP, CARDS, {
        **OTHERS, one: note(work_of["p007"], work_of["p012"])}).splitlines()
    place = next(n for n, line in enumerate(lines) if line.startswith("-> "))
    assert work_of[lines[place - 1][:4]] == one and " | outlier | " in lines[place - 1]
    assert lines[place] == ("-> It asks who lives there. The others never did. Set it against: "
                            "p007; p012.")
    assert sum(line.startswith("-> ") for line in lines) == 1


@pytest.mark.parametrize("there, also, expected", [
    ((), (), ["x:c"]), ((), ("u", "v"), ["x:c", "u", "v"]), (("x:d",), (), []),
    ((), ("x:d",), ["x:d"]), ((), tuple("uvwyz"), ["x:c", *"uvwy"]),
    ((), (*"uvwyz", "x:d"), ["x:d", *"uvwy"]),
    (("e",), (*"uvwy", "x:d"), ["x:d", "x:f", *"uvw"])])
def test_whom_to_set_it_against_is_beside_it(there, also, expected):
    """Se la sottosezione non ne ha già uno, il primo le si aggiunge fra i richiami; quelli che
    servono a questo non si tagliano. Uno che nell'outline non c'è non si può mettere."""
    sections = [{"units": [{"papers": ["a", *there], "also": list(also)}, {
        "papers": ["b", "x:c", "x:f"] + ["x:d"] * ("x:d" not in there)}]}]
    [found] = outline._beside(sections, {
        "a": note("x:gone", "x:c", "x:d"), "b": None, "e": note("x:f"), "x:c": note("x:gone")})
    assert [unit["also"] for unit in found["units"]] == [expected, []]


def test_everyone_has_someone_beside_it():
    """Anche se per farlo i richiami sono più del solito."""
    notes = {f"x:a{n}": note(f"x:b{n}") for n in range(7)}
    [found] = outline._beside([{"units": [{"papers": list(notes), "also": ["x:b9"]}, {
        "papers": [f"x:b{n}" for n in range(10)]}]}], notes)
    assert found["units"][0]["also"] == [f"x:b{n}" for n in range(7)]


# ============================================================================
# La risposta
# ============================================================================

def test_a_good_answer():
    llm = Llm("Here it is:\n```json\n" + json.dumps(answer()) + "\n```")
    made = outline.propose(MAP, CARDS, OTHERS, llm)
    assert len(llm.prompts) == 1 and made.made_by == "model" and made.map_sha == MAP.input_sha
    assert [len(section.units) for section in made.sections] == [3] * 4
    assert placed(made) == sorted(MAP.works)
    unit = made.sections[1].units[2]
    assert (unit.title, unit.description, unit.topics) == ("Part 1.2", "What.", ["one", "two"])
    assert unit.papers == [f"arxiv:2301.{number:05}" for number in range(5, 60, 12)]


def spoiled(change) -> dict:
    data = answer()
    change(data["sections"])
    return data


@pytest.mark.parametrize("change, problem", [
    (lambda s: s.__delitem__(slice(1, None)), "1 sections: they must be 4-9"),
    (lambda s: s.extend({**s[0], "title": f"X{n}"} for n in range(6)), "10 sections"),
    (lambda s: s[0].update(subsections=s[0]["subsections"][:1]), "«Theme 0» has 1 subsections"),
    (lambda s: s[2]["subsections"][0].update(papers=["p007"]), "«Part 2.0» has 1 papers"),
    (lambda s: s[0]["subsections"][0]["papers"].extend(CODES[1:14]), "«Part 0.0» has 17 papers"),
    (lambda s: s[0]["subsections"][0].update(title="PART 0.1"), "two headings are called «part 0"),
    (lambda s: s[0].update(title="Introduction"), "remove «introduction»"),
    (lambda s: s[0]["subsections"][0].update(title=" "), "has no title"),
    (lambda s: s[0]["subsections"][0].update(papers=[]), "papers in no subsection: p001, p013"),
    (lambda s: s[0]["subsections"][0]["papers"].extend(["p002", "p003", "p004", "p005"]),
     "papers in more than one `papers`: p002, p003, p004, p005"),
    (lambda s: s[0]["subsections"][0]["papers"].extend(["g01", "p900", "p901", "x"]),
     "codes that do not exist: g01, p900, p901, x"),
])
def test_every_flaw_is_found_and_told(change, problem):
    llm = Llm(spoiled(change), answer())
    made = outline.propose(MAP, CARDS, OTHERS, llm)
    assert len(llm.prompts) == 2 and made.made_by == "model"
    assert llm.prompts[1].startswith(llm.prompts[0]) and problem in llm.prompts[1]
    assert placed(made) == sorted(MAP.works)
    assert made == outline.propose(MAP, CARDS, OTHERS, Llm(answer()))


@pytest.mark.parametrize("broken", ["no json", "{", "[]", '{"sections": 3}', '{"sections": [1]}',
                                    '{"a":' * 100_000 + "}"])
def test_an_answer_that_cannot_be_read_is_asked_again(broken):
    llm = Llm(broken, broken, answer())
    assert outline.propose(MAP, CARDS, OTHERS, llm).made_by == "model" and len(llm.prompts) == 3


def test_after_a_refusal_the_question_is_the_same():
    llm = Llm(spoiled(lambda s: s[0].update(title="Introduction")), RuntimeError("troncata"),
              answer())
    assert outline.propose(MAP, CARDS, OTHERS, llm).made_by == "model"
    assert llm.prompts[1] == llm.prompts[2] != llm.prompts[0]


def test_codes_and_json_written_carelessly():
    data = answer()
    for section in data["sections"]:
        for n, unit in enumerate(section["subsections"]):
            unit["papers"] = [(code.upper(), f"[{code}]", f"p{int(code[1:])} | 2023")[n]
                              for code in unit["papers"]]
    llm = Llm("The set {p001, p002} goes first.\n" + json.dumps(data) + "\nDone {ok}.")
    assert outline.propose(MAP, CARDS, OTHERS, llm) == outline.propose(
        MAP, CARDS, OTHERS, Llm(answer()))
    assert len(llm.prompts) == 1


def test_a_few_papers_out_of_place_are_put_right_without_asking():
    """Tre su sessanta: dimenticato, ripetuto, inventato."""
    data = answer(6, 2)  # un'unità per argomento, due volte
    first, second = (data["sections"][0]["subsections"][n]["papers"] for n in (0, 1))
    first.remove("p001")
    second.append("p013")
    second.append("p999")
    llm = Llm(data)
    made = outline.propose(MAP, CARDS, OTHERS, llm)
    assert len(llm.prompts) == 1 and placed(made) == sorted(MAP.works)
    units = [unit for section in made.sections for unit in section.units]
    home = next(unit for unit in units if "arxiv:2301.00000" in unit.papers)
    assert {int(paper[-5:]) % 6 for paper in home.papers} == {0}  # coi suoi
    assert units[1].also == ["arxiv:2301.00012"]


def test_where_a_forgotten_paper_goes():
    """Coi suoi; se non ce ne sono, col gruppo più vicino; se no, dove ce n'è meno."""
    group = {"a": ("g1", "g2"), "b": ("g2", "g1"), "c": ("g3", "g2"), "d": ("g4", "g5")}
    names = [f"{letter}{n}" for letter in "abcd" for n in range(9)]
    works = {name: SimpleNamespace(group=group[name[0]][0], next_group=group[name[0]][1])
             for name in names}
    units = [{"title": "A", "papers": names[:8], "also": []},
             {"title": "B", "papers": [*names[9:14], "a8"], "also": []},
             {"title": "Tiny", "papers": ["d0"], "also": []}]
    left = {name: works[name] for name in [*names[:14], "a8", "d0", "b8", "c0"]}
    outline._settle([{"title": "S", "units": units}], SimpleNamespace(works=left))
    assert [unit["papers"][-2:] for unit in units] == [["a6", "a7"], ["b8", "c0"], ["d0"]]
    outline._settle([{"title": "S", "units": units}], SimpleNamespace(
        works=left | {"e0": SimpleNamespace(group="g8", next_group="g9")}))
    assert units[2]["papers"] == ["d0", "e0"]
    more = {f"a{n}": SimpleNamespace(group="g1", next_group="g2") for n in range(10, 24)}
    more["e0"] = SimpleNamespace(group="g8", next_group="g9")
    outline._settle([{"title": "S", "units": units}], SimpleNamespace(works=left | more))
    assert [len(unit["papers"]) for unit in units] == [15, 15, 2]  # pieno, si passa agli altri


def test_who_is_only_mentioned():
    data = answer()
    data["sections"][0]["subsections"][0]["also"] = ["p002", "p002", "p013", "p777"]
    data["sections"][0]["subsections"][1]["also"] = CODES[2:12]
    units = outline.propose(MAP, CARDS, OTHERS, Llm(data)).sections[0].units
    assert units[0].also == ["arxiv:2301.00001"]  # una volta, e non chi c'è già
    assert len(units[1].also) == 5


def test_the_best_of_three_flawed_answers():
    worse = spoiled(lambda s: [part["subsections"][0].update(title="Abstract") for part in s])
    better = spoiled(lambda s: s[1].update(title="Theme 0"))
    made = outline.propose(MAP, CARDS, OTHERS, llm := Llm(worse, better, worse))
    assert len(llm.prompts) == 3 and made.made_by == "model"
    assert [section.title for section in made.sections] == [
        "Theme 0", "Theme 0", "Theme 2", "Theme 3"]
    assert outline.propose(MAP, CARDS, OTHERS, Llm("no", better, "no")) == made


def test_papers_out_of_place_are_worse_than_other_flaws():
    """Un'unità troppo grande non si può usare; poi conta quanti paper metterebbe il codice."""
    titles = spoiled(lambda s: [part.update(title="Same") or part["subsections"][0].update(
        title="Methodology") or part["subsections"][1].update(title="Abstract") for part in s])
    lost = spoiled(lambda s: [unit["papers"].pop() for unit in s[0]["subsections"] * 2])
    huge = answer(3, 2)
    huge["sections"][0]["subsections"][0]["papers"] = CODES[::6] + CODES[1::6] + ["p003"]
    huge["sections"][0]["subsections"][1]["papers"] = []
    assert len(check(json.dumps(huge), MAP).problems) < len(check(json.dumps(titles), MAP).problems)
    for worse in (lost, huge):
        for answers in ((titles, worse, "no"), (worse, titles, "no")):
            made = outline.propose(MAP, CARDS, OTHERS, Llm(*answers))
            assert made.made_by == "model" and made.sections[0].title == "Same"


@pytest.mark.parametrize("title", ["Open Challenges and Future Directions", "introduction",
                                   "Conclusion and Future Work", "Related Work"])
def test_the_fixed_parts_are_not_in_the_body(title):
    problems = check(json.dumps(spoiled(lambda s: s[0].update(title=title))), MAP).problems
    assert problems == [f"remove «{title.casefold()}»: that part is written separately"]


@pytest.mark.parametrize("answers", [
    ["no", "no", "no"],
    [spoiled(lambda s: [part.update(subsections=[]) for part in s])],
    [spoiled(lambda s: s.__delitem__(slice(1, None)))
     | {"sections": [{"title": "All", "subsections": [{"title": "One", "papers": CODES}]}]}],
])
def test_without_a_usable_answer_the_groups_make_the_outline(answers):
    made = outline.propose(MAP, CARDS, OTHERS, llm := Llm(*answers))
    assert len(llm.prompts) == 3 and made.made_by == "code"
    assert made == outline.by_groups(MAP, OTHERS) and placed(made) == sorted(MAP.works)


def test_the_outline_of_the_groups():
    """Una sezione per catena di gruppi vicini; un gruppo grande si divide."""
    found, cards = small_map(100, 4)
    ids = [one.identity.work_id for one in cards]
    names, near = ["g01", "g02", "g03", "g04"], ["g03", "g04", "g01", "g02"]
    found = found.model_copy(update={
        "groups": {name: found.groups["g01"].model_copy(update={
            "works": ids[n::4], "terms": [name, "big", "group", "more"]})
            for n, name in enumerate(names)},
        "works": {work_id: found.works[work_id].model_copy(update={
            "group": names[n % 4], "next_group": near[n % 4]}) for n, work_id in enumerate(ids)}})
    made = outline.by_groups(found, {})
    assert [(section.title, [len(unit.papers) for unit in section.units])
            for section in made.sections] == [
        ("G01, big, group", [13, 12, 13, 12]), ("G02, big, group", [13, 12, 13, 12])]
    assert [unit.title for unit in made.sections[0].units][1:3] == [
        "G01, big, group (g01, part 2)", "G03, big, group (g03, part 1)"]


def test_whatever_the_model_says_every_paper_has_one_place():
    """Mille risposte a caso, con pezzi mancanti, ripetuti e del tipo sbagliato."""
    chance = random.Random(5)

    def some(kind: str):
        if chance.random() < 0.08:
            return chance.choice([None, 3, "x", [], {}, [None], ["p001"], [["p001"]]])
        if kind == "codes":
            return [chance.choice(CODES + ["p999", " p004 ", "g01"])
                    for _ in range(chance.randrange(14))]
        return chance.choice(["A title", "Another", "", "Introduction", "a title"])

    for _ in range(1000):
        data = {"sections": some("x") if chance.random() < 0.02 else [
            {"title": some("text"), "subsections": [
                {"title": some("text"), "topics": some("codes"), "papers": some("codes"),
                 "also": some("codes")} for _ in range(chance.randrange(5))]}
            for _ in range(chance.randrange(6))]}
        proposal = check(json.dumps(data), MAP)
        if proposal.sections:
            made = outline._outline(MAP, "model", proposal.sections)
            assert placed(made) == sorted(MAP.works)
        assert proposal.problems


@pytest.mark.parametrize("papers", [1, 2, 3, 7, 14, 23])
def test_a_small_corpus(papers):
    found, cards = small_map(papers, 2)
    codes = tuple(outline.codes_of(found))
    sections, units = {1: (1, 1), 2: (1, 1), 3: (1, 1), 7: (1, 2), 14: (2, 2), 23: (3, 2)}[papers]
    llm = Llm(answer(sections, units, codes))
    assert placed(outline.propose(found, cards, {}, llm)) == sorted(found.works)
    assert len(llm.prompts) == 1
    assert placed(outline.by_groups(found, {})) == sorted(found.works)


# ============================================================================
# Le sezioni da scrivere
# ============================================================================

def test_the_fixed_parts_and_the_body():
    made = outline.propose(MAP, CARDS, OTHERS, Llm(answer(4, 2)))
    found = outline.sections_of(made, 14_000)
    assert [(section.key, section.section_type, section.parent_key) for section in found][:6] == [
        ("abstract", "abstract", None), ("introduction", "introduction", None),
        ("s1", "part", None), ("s1_1", "body", "s1"), ("s1_2", "body", "s1"), ("s2", "part", None)]
    assert [section.key for section in found[-2:]] == ["open_challenges", "conclusion"]
    assert [section.order for section in found] == list(range(len(found)))
    assert [section.key for section in found if not section.is_written] == [
        "abstract", "s1", "s2", "s3", "s4"]
    assert found[3].papers == made.sections[0].units[0].papers
    assert found[3].key_topics == ["one", "two"]
    assert found[3].target_length_words == 900  # otto paper, e c'è posto
    # Quanto fanno scrivere i loro blocchi: chiedendo di più tornerebbe il catalogo.
    assert {section.key: section.target_length_words for section in found if not section.papers
            and section.is_written} == {"introduction": 700, "open_challenges": 800,
                                        "conclusion": 460}


def test_the_words_follow_the_papers_and_fit_the_body():
    found, cards = small_map(280, 28)
    codes = tuple(outline.codes_of(found))
    data = answer(7, 4, codes)
    data["sections"][1]["subsections"][1]["also"] = list(codes[:3])
    taken = data["sections"][1]["subsections"][0]["papers"]
    data["sections"][3]["subsections"][0]["papers"] += [
        data["sections"][1]["subsections"][1]["papers"].pop() for _ in range(5)]
    data["sections"][2]["subsections"][0]["papers"] += [taken.pop() for _ in range(5)]
    made = outline.propose(found, cards, {}, Llm(data))
    words = {section.key: section.target_length_words
             for section in outline.sections_of(made, 14_000) if section.section_type == "body"}
    assert 13_950 <= sum(words.values()) <= 14_050
    # Cinque paper invece di dieci, e nel secondo caso tre da richiamare; poi quindici.
    assert words["s2_1"] < words["s2_2"] < words["s1_1"] < 0.8 * words["s3_1"]
    # Ognuna almeno 300, anche se le altre ne avranno meno; se non basta, tutte uguali.
    few = {section.key: section.target_length_words
           for section in outline.sections_of(made, 9_000) if section.section_type == "body"}
    assert min(few.values()) == 300 < few["s1_1"] < few["s3_1"] and abs(
        sum(few.values()) - 9_000) < 30
    assert {section.target_length_words for section in outline.sections_of(made, 5_600)
            if section.section_type == "body"} == {200}
    alone = outline.sections_of(made, 100_000)
    assert {section.target_length_words for section in alone if section.section_type == "body"} == {
        600, 780, 900}


# ============================================================================
# Il comando
# ============================================================================

@pytest.fixture
def desk(world, monkeypatch):  # noqa: F811
    """Trenta paper con la loro mappa, e il modello finto."""
    world.papers("c" * 30)
    assert world.map() == 0
    found = world.found()

    def run(*args: str, llm=None) -> int:
        run.llm = llm or Llm(answer(4, 2, tuple(outline.codes_of(found))))
        monkeypatch.setattr(outline, "chat", lambda: run.llm)
        return _cli(monkeypatch, "outline", *args)

    price_fakes.install(monkeypatch, *price_fakes.configured(cfg.settings, Llm.model))
    run.world, run.map, run.folder = world, found, world.folder
    return run


def test_the_command(desk, capsys):
    assert desk() == 0 and len(desk.llm.prompts) == 1
    printed = capsys.readouterr().out
    assert "4 sezioni, 8 sottosezioni, da 3 a 4 paper" in printed and "Theme" not in printed
    made = Outline.from_json((desk.folder / "outline.json").read_bytes())
    assert placed(made) == sorted(desk.map.works)
    readable = (desk.folder / "outline.md").read_text(encoding="utf-8")
    assert "\n### 1.2 Part 0.1\n" in readable and "- Paper 1 `arxiv:2301.00001`" in readable
    # Uno che c'è non si rifà, e può avere correzioni.
    (desk.folder / "outline.json").write_text(made.to_json().replace("Theme 0", "Mio"))
    assert desk() == 0 and not desk.llm.prompts
    assert "c'è già" in capsys.readouterr().out
    assert desk("--force") == 0 and len(desk.llm.prompts) == 1
    assert "Mio" in (desk.folder / "outline.1.json").read_text()
    assert "Mio" not in (desk.folder / "outline.json").read_text()
    assert desk("--force") == 0 and (desk.folder / "outline.2.json").exists()


def test_the_surveys_are_shown_apart(world, monkeypatch, capsys):  # noqa: F811
    world.papers("c" * 30 + "s")
    assert world.map() == 0
    llm = Llm(answer(4, 2, tuple(outline.codes_of(world.found()))))
    price_fakes.install(monkeypatch, *price_fakes.configured(cfg.settings, Llm.model))
    monkeypatch.setattr(outline, "chat", lambda: llm)
    assert _cli(monkeypatch, "outline") == 0
    assert "paper; 1 rassegne in Related Surveys\n" in capsys.readouterr().out
    assert "Paper 30" not in llm.prompts[0]
    readable = world.folder / "outline.md"
    assert readable.read_text(encoding="utf-8").rstrip().endswith(
        "scrivila in una sottosezione.\n\n- Paper 30 `arxiv:2301.00030`")
    path = world.folder / "outline.json"  # chi cura il survey la vuole nel corpo
    data = json.loads(path.read_text(encoding="utf-8"))
    data["sections"][0]["units"][0]["papers"].append("arxiv:2301.00030")
    path.write_text(json.dumps(data))
    assert _cli(monkeypatch, "outline") == 0
    assert "Related Surveys" not in readable.read_text(encoding="utf-8")


def test_an_outline_of_another_map_is_not_touched(desk, caplog):
    assert desk() == 0
    before = (desk.folder / "outline.json").read_bytes()
    desk.world.decide(_9="no")
    assert desk() == 3 and "paperhunter map" in caplog.text and not desk.llm.prompts
    assert desk.world.map() == 0
    assert desk() == 2 and "--force" in caplog.text and not desk.llm.prompts
    assert (desk.folder / "outline.json").read_bytes() == before
    assert desk("--force") == 0
    made = Outline.from_json((desk.folder / "outline.json").read_bytes())
    gone = desk.map.works.keys() - desk.world.found().works.keys()
    assert len(gone) == 1 and not gone & set(placed(made))


def test_an_outline_can_stay_when_the_map_changes(desk, capsys, caplog):
    """Con un paper in più, ciò che si è corretto resta, e quello lo mette chi lo cura."""
    desk.world.decide(_9="no")
    assert desk.world.map() == 0
    assert desk("--keep") == 2 and "niente da tenere" in caplog.text and not desk.llm.prompts
    fewer = tuple(outline.codes_of(desk.world.found()))
    assert desk(llm=Llm(answer(4, 2, fewer))) == 0
    path = desk.folder / "outline.json"
    mine = path.read_text(encoding="utf-8").replace("Theme 0", "Mio")
    path.write_text(mine)
    desk.world.decide(_9="yes")
    assert desk.world.map() == 0
    capsys.readouterr()
    assert desk("--keep") == 0 and not desk.llm.prompts
    said = capsys.readouterr().out
    assert "resta, sulla mappa di adesso" in said and "sottosezione: 1, in fondo" in said
    made = Outline.from_json(path.read_bytes())
    assert made.map_sha == desk.world.found().input_sha
    assert made.sections == Outline.from_json(mine).sections
    assert (desk.folder / "outline.1.json").read_text(encoding="utf-8") == mine
    assert desk("--keep") == 0 and not (desk.folder / "outline.2.json").exists()  # è già sua
    # Se è un suo paper a non esserci più lo dice, e non tocca niente.
    before, gone = path.read_bytes(), made.sections[0].units[0].papers[0]
    desk.world.decide(**{f"_{gone[-1]}": "no"})
    assert desk.world.map() == 0
    assert desk("--keep") == 4 and "nella mappa non ci sono" in caplog.text
    assert path.read_bytes() == before


def test_without_a_map_or_with_a_broken_file(desk, caplog):
    assert desk() == 0
    (desk.folder / "outline.json").write_text("{")
    assert desk() == 4
    (desk.folder / "corpus_map.json").write_text("{")
    assert desk() == 4
    (desk.folder / "corpus_map.json").unlink()
    assert desk() == 3 and "paperhunter map" in caplog.text


def test_the_groups_when_the_model_fails(desk, capsys):
    assert desk(llm=Llm("no")) == 0
    assert "dai soli gruppi" in capsys.readouterr().out
    assert Outline.from_json((desk.folder / "outline.json").read_bytes()).made_by == "code"


def test_the_readable_file_follows_the_corrections(desk, capsys):
    """Rilanciare è gratis: rilegge il file corretto e dice chi è rimasto senza posto."""
    assert desk() == 0
    path = desk.folder / "outline.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    unit = data["sections"][0]["units"][0]
    unit["title"], lost = "Mio titolo", unit["papers"].pop()
    path.write_text(json.dumps(data))
    capsys.readouterr()
    assert desk() == 0 and not desk.llm.prompts
    assert "in nessuna sottosezione: 1, in fondo" in capsys.readouterr().out
    readable = (desk.folder / "outline.md").read_text(encoding="utf-8")
    assert "### 1.1 Mio titolo\n" in readable
    assert readable.rstrip().endswith(f"`{lost}`") and readable.count(f"`{lost}`") == 1
    unit["papers"].append("arxiv:2399.00001")
    path.write_text(json.dumps(data))
    assert desk() == 4


def test_a_corrected_file_is_loaded_or_refused(desk, tmp_path):
    assert desk() == 0
    path = desk.folder / "outline.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    one, two = data["sections"][0]["units"]
    two["papers"].append(one["papers"].pop())  # spostato: le parole si rifanno da sole
    path.write_text(json.dumps(data))
    found = {section.key: section for section in outline.sections_of(outline.read(path), 20000)}
    assert found["s1_1"].target_length_words < found["s1_2"].target_length_words
    one["papers"].append(two["papers"][-1])  # e anche rimasto dov'era
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=f"due volte: {two['papers'][-1]};"):
        outline.sections_of(outline.read(path), 20000)
    two["papers"].pop()
    for wrong in (one["papers"][0], "arxiv:2399.00001"):
        two["also"] = [wrong]
        one["also"] = [wrong]
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match=f"un'altra unità, non {wrong}"):
            outline.sections_of(outline.read(path), 20000)
    # Persi i gruppi, non passa per un outline scritto a mano
    path.write_text(json.dumps({**data, "sections": [{"title": "S", "description": "D."}]}))
    with pytest.raises(ValueError):
        outline.sections_of(outline.read(path), 20000)
    two["also"] = one["also"] = []
    for schema in ("outline/2", None):  # non si legge come un outline di prima
        path.write_text(json.dumps({**data, "schema": schema} if schema else {
            name: value for name, value in data.items() if name != "schema"}))
        with pytest.raises(ConfigError, match="paperhunter outline"):
            outline.read(path)


def test_write_follows_it(monkeypatch, fake_llm, tmp_path):
    """Planner, Writer e Assembler veri: un ``part`` è solo un titolo, le sue unità si scrivono."""
    made = outline.propose(MAP, CARDS, OTHERS, Llm(answer(4, 2)))
    path = outline.save(made, MAP, CARDS, OTHERS, tmp_path)
    monkeypatch.setattr(cfg.settings.catalog, "path", str(tmp_path / "catalog.sqlite"))
    Catalog(cfg.settings.catalog.path, create=True).close()
    run = _green_run(monkeypatch, fake_llm, tmp_path, path)
    assert run["code"] == 0
    assert VERIFIED_KEYS - {"methodology"} == {"introduction", "open_challenges", "conclusion"} | {
        f"s{n}_{m}" for n in range(1, 5) for m in (1, 2)}
    headings = [line for line in run["survey"].splitlines() if line.startswith("#")]
    start = headings.index("## Introduction")
    assert headings[start + 1:start + 4] == [
        "## Methodology", "### Selection", "### Organization and writing"]
    assert headings[start + 4:start + 17] == ["### Limitations", *[
        line for n in range(4) for line in (
            f"## Theme {n}", f"### Part {n}.0", f"### Part {n}.1")]]
    assert "\n1. [Introduction](#introduction)\n2. [Methodology](#methodology)\n3. [Theme 0](#theme-0)\n    - [Part 0.0]" in (
        run["survey"])
    assert "\n4. [Theme 1](#theme-1)\n    - [Part 1.0]" in run["survey"]
    assert "not yet written" not in " ".join(fake_llm.calls)
    assert "\n## Theme 0\n\n### Part 0.0\n" in run["survey"].replace("\n\n\n", "\n\n")


def test_what_the_critic_asks_of_a_section():
    """L'80% delle parole chieste, e non più fonti dei paper che ha."""
    made = outline.propose(MAP, CARDS, OTHERS, Llm(answer()))
    for section in outline.sections_of(made, 5000):
        assert section.min_words == int(section.target_length_words * 0.8)
        assert section.min_sources == 5
    assert SectionOutline(key="s", title="S", papers=["a", "b", "c"]).min_sources == 3


def test_sections_with_the_same_title_are_all_in_the_latex():
    latex = markdown_to_latex(
        "## Same\n\nOne.\n\n### Part\n\nTwo.\n\n## Same\n\nThree, longer.\n")
    assert "One." in latex and "Two." in latex and "Three, longer." in latex
    latex = markdown_to_latex("# T\n\n## Table of Contents\n\n1. [Same](#same)\n"
                              "    - [Part](#part)\n\n---\n\n## Same\n\nOne.\n")
    assert "Contents" not in latex and "Part" not in latex and "One." in latex


def test_write_takes_it_by_itself(desk, monkeypatch, caplog):
    assert _cli(monkeypatch, "write") == 2 and "paperhunter outline" in caplog.text
    (desk.folder / "outline.json").write_text("{}")
    assert _cli(monkeypatch, "write") == 2
    assert f"outline {desk.folder / 'outline.json'}: non si può usare" in caplog.text
