"""Che cosa una sezione sa delle altre, e che cosa non deve ripetere."""

from __future__ import annotations

import pytest

from paperhunter.agents import survey
from paperhunter.agents.state import SectionDraft, SectionOutline
from paperhunter.utils.token_counter import estimate_tokens
from tests.test_draft import GENERIC
from tests.writing_fakes import source


def unit(key: str, title: str = "", papers=(), **fields) -> SectionOutline:
    return SectionOutline(key=key, title=title or key.title(), papers=list(papers), **fields)


OUTLINE = [
    unit("abstract", section_type="abstract"), unit("introduction"),
    unit("s1", "Attacks", section_type="part"),
    unit("s1_1", "Prompt Injection", ["arxiv:1"], parent_key="s1"),
    unit("s1_2", "Jailbreaks", ["arxiv:2"], parent_key="s1", key_topics=["Adversarial suffixes"]),
    unit("s2", "Defenses", section_type="part"),
    unit("s2_1", "Filters", ["arxiv:3"], parent_key="s2"),
    unit("open_challenges", "Open Challenges"), unit("conclusion")]
BY_KEY = {one.key: one for one in OUTLINE}


def drafts(**texts: str) -> dict[str, SectionDraft]:
    return {key: SectionDraft(section_key=key).rewritten(text) for key, text in texts.items()}


def test_the_body_comes_first_and_the_introduction_last():
    assert [one.key for one in survey.writing_order(OUTLINE)] == [
        "s1_1", "s1_2", "s2_1", "open_challenges", "conclusion", "introduction"]
    plain = [unit("introduction"), unit("a"), unit("b")]
    assert survey.writing_order(plain) == plain
    middle = [unit("a", papers=["arxiv:1"]), unit("all"), unit("b", papers=["arxiv:2"])]
    assert [one.key for one in survey.writing_order(middle)] == ["a", "b", "all"]


SOURCES = {1: source(1), 2: source(2)}
SECTIONS = drafts(
    s1_1=("An injected instruction is followed by the model. It is a known problem.\n\n"
          "### Direct\nProbes work [Rossi_2021_P1:s1]. Rossi et al. test them again "
          "[Rossi_2021_P1:s2].\n\n- A list.\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n"
          "Prompt injection is an attack in which data become instructions."),
    s2_1="Filters read the prompt before the model does [Rossi_2022_P2:s1].")


def test_the_digest():
    text = survey.digest(BY_KEY["s1_2"], OUTLINE, SECTIONS, SOURCES)
    assert text == """### Its sections
- Introduction
- Attacks
  - Prompt Injection
  - Jailbreaks (this section)
- Defenses
  - Filters
- Open Challenges
- Conclusion

### Your papers in the other sections
- P1, in "Prompt Injection": Probes work.
- P2, in "Filters": Filters read the prompt before the model does.

### Terms already defined
- prompt injection, in "Prompt Injection"

### What they say
- **Prompt Injection**: An injected instruction is followed by the model. Probes work. \
Prompt injection is an attack in which data become instructions.
- **Filters**: Filters read the prompt before the model does."""
    alone = survey.digest(BY_KEY["s1_1"], OUTLINE, {}, SOURCES)
    assert alone.endswith("- Conclusion") and "Prompt Injection (this section)" in alone


def test_a_paper_of_many_sections():
    """Le prime due bastano; di un termine vale la prima definizione, in una sezione del corpo."""
    again = "Probes work [Rossi_2021_P1:s1]. Prompt injection is an attack that hides instructions."
    others = drafts(introduction=again, s1_1=again, s1_2=again, conclusion=again)
    text = survey.digest(BY_KEY["s2_1"], OUTLINE, others, SOURCES)
    assert "- prompt injection, in \"Prompt Injection\"\n" in text
    del others["introduction"]
    text = survey.digest(BY_KEY["s2_1"], OUTLINE, others, SOURCES)
    assert [line[:22] for line in text.split("\n") if line.startswith("- P1")] == [
        "- P1, in \"Prompt Injec", "- P1, in \"Jailbreaks\":"]
    text = survey.digest(BY_KEY["introduction"], OUTLINE, others, SOURCES)
    assert "Terms already defined" not in text  # chi legge comincia da qui


def test_who_sums_up_starts_from_the_body():
    """L'introduzione e la conclusione: di ogni capoverso anche l'ultima frase; dove si è parlato
    dei suoi paper sta nel materiale. Senza un corpo sono sezioni come le altre."""
    said = ("Filters differ. One is fast [Rossi_2021_P1:s1]. All fail in Chinese.\n\n"
            "Cost matters.\n\nThey are three:\n| a |\n|---|\n| fast |")
    others = drafts(s1_1=said, open_challenges=said)
    text = survey.digest(BY_KEY["conclusion"], OUTLINE, others, SOURCES)
    line = "**: Filters differ. All fail in Chinese. Cost matters. They are three:"
    assert text.count(line) == 2 and "Your papers" not in text
    # Che cosa ne ha detto il corpo sta nel materiale; quali ha già usato come prova un'altra che
    # parla di tutto, qui.
    assert text.count("One is fast") == 1 and (
        "### Already given as proof in the other parts that speak of the whole survey\n"
        "- P1, in \"Open Challenges\": One is fast.\n") in text
    del others["open_challenges"]
    assert "Already given" not in survey.digest(BY_KEY["conclusion"], OUTLINE, others, SOURCES)
    others["open_challenges"] = others["s1_1"]
    assert survey.body(BY_KEY["conclusion"], OUTLINE, others) == [others["s1_1"]]
    assert survey.body(BY_KEY["s2_1"], OUTLINE, others) == []

    plain = [one.model_copy(update={"papers": []}) for one in OUTLINE]
    text = survey.digest(BY_KEY["conclusion"], plain, others, SOURCES)
    assert text.count("**: Filters differ. Cost matters. They are three:") == 2
    assert "- P1, in \"Prompt Injection\": One is fast." in text


def test_a_part_says_what_it_is_for():
    outline = [one.model_copy(update={"description": f"About\n{one.title}."}) for one in OUTLINE]
    lines = survey.digest(outline[3], outline, {}, {}).split("\n")
    assert "- Defenses: About Defenses." in lines and "  - Filters" in lines


def test_what_the_body_says_of_a_paper():
    """La frase intera, se no non si sa di chi parla, con in grassetto la parte che tocca a ognuna;
    senza richiami né numeri di altre sezioni. Una riga di tabella coi nomi delle colonne."""
    sections = drafts(
        s1_1="A blocks all [A:s1,s2], but fails on B [B:s3]. It is new.\n\n"
             "| Work | Result |\n|---|---|\n| A [A:s9] | 9% |",
        s2_1="A fails [P9.s1] in Chinese (see \"Filters\") [A:s4; B:s5].")
    assert survey.established(sections.values()) == {
        "A": [("**A blocks all**, but fails on B.", ("s1", "s2")), ("A; Result: 9%", ("s9",)),
              ("A fails in Chinese.", ("s4",))],
        "B": [("A blocks all, **but fails on B.**", ("s3",)), ("A fails in Chinese.", ("s5",))]}


def test_a_row_is_shown_to_other_sections_only_if_there_is_nothing_else():
    table = "| Work | Limit |\n|---|---|\n| A [Rossi_2021_P1:s1] | English only |"
    for text, told in ((table, "A; Limit: English only"),
                       (f"{table}\n\nA is slow [Rossi_2021_P1:s2].", "A is slow.")):
        lines = survey.digest(BY_KEY["s2_1"], OUTLINE, drafts(s1_1=text), SOURCES).split("\n")
        assert f"- P1, in \"Prompt Injection\": {told}" in lines


def test_the_papers_of_the_section_do_not_take_all_the_room():
    """Una sezione ha molte opere, tutte già citate altrove: i primi paper, e poi il resto del
    survey."""
    sources = {n: source(n) for n in range(1, 41)}
    said = " ".join(f"Something new and long enough is said here about what {found.key} does "
                    f"[{found.key}:s1]." for found in sources.values())
    text = survey.digest(BY_KEY["s2_1"], OUTLINE, drafts(s1_1=said, s1_2=said), sources)
    told = [line.split(",")[0] for line in text.split("\n") if line.startswith("- P")]
    assert told[:3] == ["- P1", "- P1", "- P2"] and 20 < len(told) < 60
    assert "- **Jailbreaks**: Something" in text and estimate_tokens(text) < survey._ROOM


def test_a_label_of_another_section_is_not_shown():
    text = survey.digest(BY_KEY["s1_2"], OUTLINE, drafts(
        s1_1="It is new [Rossi_2021_P1:s1; P9.s4] there [P9.s1]."), SOURCES)
    assert "It is new there." in text and "P9" not in text


def test_its_own_text_is_not_of_the_others():
    text = survey.digest(BY_KEY["s1_1"], OUTLINE, SECTIONS, SOURCES)
    assert "Probes" not in text and "Terms" not in text and "Filters read" in text


def test_a_long_survey_stays_in_its_room(monkeypatch):
    """Le sorelle per intero, poi una frase per ognuna, a turno."""
    many = [unit(f"s{n}_{m}", f"Unit {n}.{m}", ["arxiv:1"], parent_key=f"s{n}")
            for n in range(8) for m in range(5)]
    said = {one.key: "\n\n".join(f"Paragraph {k} of {one.key} " + "says something new " * 7 + "."
                                 for k in range(6)) for one in many}
    text = survey.digest(many[7], many, drafts(**said), {})
    assert estimate_tokens(text) <= survey._ROOM
    assert all(f"Paragraph {k} of s1_{m} " in text for k in range(6) for m in (0, 1, 3, 4))
    assert all(f"Paragraph 0 of {one.key} " in text for one in many if one.parent_key != "s1"
               and one.key < "s5")
    assert "Paragraph 5 of s0_0" not in text
    # L'introduzione non ha sorelle: nemmeno la conclusione, che come lei non sta in una parte.
    ends = [unit("introduction"), unit("conclusion")]
    monkeypatch.setattr(survey, "_WHOLE", 6_000)
    text = survey.digest(ends[0], [*many, *ends], drafts(
        **said, conclusion=said["s0_0"].replace("s0_0", "conclusion")), {})
    assert "Paragraph 0 of conclusion " in text and "Paragraph 5 of conclusion " not in text
    # Chi tira le somme ha più posto, non quanto ne vuole: il primo capoverso di tutte ci sta.
    monkeypatch.setattr(survey, "_WHOLE", 8_000)
    said = {key: "\n\n".join(f"{one} It is said of {key} at {n}." for n, one in enumerate(
        text.split("\n\n"))) for key, text in said.items()}
    text = survey.digest(ends[1], [*many, *ends], drafts(**said), {})
    assert survey._ROOM < estimate_tokens(text) <= survey._WHOLE
    assert all(f"It is said of {one.key} at 0." in text for one in many)
    assert "at 5." not in text


@pytest.mark.parametrize("text, term", [
    ("Prompt injection is an attack in which data become instructions.", "prompt injection"),
    ("The term “prompt injection” refers to instructions hidden in data.", "prompt injection"),
    ("Prompt injection is the insertion of instructions in the input.", "prompt injection"),
    ("Jailbreaks are prompts designed to bypass alignment.", "jailbreak"),
    ("In this survey, a jailbreak is a prompt-level technique that bypasses alignment.",
     "jailbreak"),
    ("**Adversarial suffixes** (GCG) are defined as strings appended to a request.",
     "adversarial suffix"),
    ("Prompt injection is a growing concern.", None),
    ("Prompt injection is the main threat to these systems.", None),
    ("Prompt injection is the most studied attack that they face.", None),
    ("Jailbreaks are a common method that needs no access.", None),
    ("Jailbreaks are a persistent threat to commercial systems.", None),
    ("Jailbreaks are a cheaper method that covers less.", None),
    ("This attack is a technique that works.", None),
    ("The result is a method that nobody uses.", None),
    ("Jailbreaks are studied by many papers.", None),
    ("Watermarking is a technique that marks the text.", None),  # non è un tema del survey
])
def test_what_is_a_definition(text, term):
    found = survey.defined(OUTLINE, [BY_KEY["s1_1"]], drafts(s1_1=text))
    assert list(found) == ([term] if term else [])


def test_what_another_section_already_says():
    def wrong(key, text):
        return [(one.sentence, one.said.split(":")[0]) for one in survey.misplaced(
            BY_KEY[key], text, OUTLINE, SECTIONS)]

    same = "Filters read the prompt before the model does it [Rossi_2021_P1:s1]."
    assert wrong("s1_2", same) == wrong("conclusion", same) == [
        (1, "\"Filters\" already says the same")]
    assert wrong("s2_1", same) == []  # è il suo testo
    # Se ha una fonte quel paper può essere citato solo lì.
    assert "keep the citation" in survey.misplaced(BY_KEY["s1_2"], same, OUTLINE, SECTIONS)[0].said
    assert "or remove it" in survey.misplaced(
        BY_KEY["s1_2"], same.split(" [")[0], OUTLINE, SECTIONS)[0].said
    assert wrong("s1_2", "It is a known problem.") == []  # corta: capita
    assert wrong("s1_2", "Filters read the answer before the model writes it.") == []
    assert wrong("s1_2", "Filters read it. Filters read every prompt, but only after the model "
                         "has answered.") == []


def test_two_results_are_not_the_same_sentence():
    said = "On Llama 2 {} the attack reaches {}% of the requests with a suffix of twenty tokens."
    sections = drafts(s1_1=said.format("7B", 88))
    for model, result, wrong in (("7B", 88, 1), ("13B", 56, 0), ("13B", 88, 0)):
        assert len(survey.misplaced(BY_KEY["s1_2"], said.format(model, result), OUTLINE,
                                    sections)) == wrong


@pytest.mark.parametrize("text, names", [
    ("SmoothLLM changes the characters of a request.", "SmoothLLM"),
    ("Against GCG and SmoothLLMs it fails.", "GCG, SmoothLLM"),
    ("SmoothLLM changes the characters of a request [Rossi_2021_P1:s1].", None),  # al Critic
    ("FilterX and AutoRed do it.", None),  # l'una è nel materiale, l'altra non viene da lì
    ("LLM-based filters and LLMs do it.", None),
])
def test_a_name_from_another_section_has_no_source_here(text, names):
    sections = drafts(
        s1_1="SmoothLLM and FilterX beat GCG on LLMs [Rossi_2021_P1:s1]. AutoRed too.")
    found = survey.borrowed(f"General. {text}", sections, "s1 O: filterx protects an LLM.")
    assert [(one.sentence, one.said.split(",")[0].split("names ")[1]) for one in found] == (
        [(2, names.split(",")[0])] if names else [])
    assert not names or f"it names {names}, which" in found[0].said


@pytest.mark.parametrize("text, wrong", [
    ("Section 3.2 has more.", ["Section 3.2"]),
    ("As Sections 2 and 3 show, it moves.", ["Sections 2"]),
    ("It moves (§4).", ["§4"]),
    ("Section 5 of the GDPR forbids it.", []),
    ("Section 230 protects them.", []),
    ("The next section has more.", []),
    ("It moves (see Section 3.2).", []),  # si toglie e basta
])
def test_a_section_is_not_a_number(text, wrong):
    assert [one.said.split(":")[0] for one in survey.misplaced(
        BY_KEY["s1_2"], text, OUTLINE, SECTIONS)] == wrong


def test_general_sentences_are_not_of_another_section():
    lines = GENERIC.strip().split("\n")
    sections = SECTIONS | drafts(s1_2="\n\n".join(lines[::2]), introduction="\n\n".join(
        f"{line} Prompt injection is an attack that hides instructions."
        for line in lines[:6:2]))
    assert survey.misplaced(BY_KEY["s2_1"], "\n\n".join(lines[1::2]), OUTLINE, sections) == []


def test_a_paper_that_is_only_in_the_table_is_there():
    table = ("It works [Rossi_2021_P1:s1].\n\n| Work | Limit |\n|---|---|\n"
             "| B [Rossi_2022_P2:s1] | – |")
    asked = unit("a", papers=["arxiv:1", "arxiv:2"])
    assert survey.uncovered(asked, drafts(a=table)["a"], SOURCES) == []


def test_a_paper_left_out_without_saying_so():
    asked = unit("a", papers=["arxiv:1", "arxiv:2", "arxiv:3", "arxiv:4"], also=["arxiv:5"])
    sources = {n: source(n) for n in (1, 2, 3, 5)} | {4: source(4, ("-", "Nobody says it."))}
    section = drafts(a="It works [Rossi_2021_P1:s1].")["a"]
    [defect] = survey.uncovered(asked, section, sources)
    assert defect.sentence is None and defect.said.startswith("it does not cite P2, P3, assigned")
    said = section.model_copy(update={"skipped": {"Rossi_2022_P2": "off topic",
                                                  "Rossi_2023_P3": "same as P1"}})
    assert survey.uncovered(asked, said, sources) == []


def test_a_sentence_only_about_a_paper_of_another_section():
    """Il paper 5 è di un'altra sezione: si racconta lì. Il 6 l'ha trovato la ricerca."""
    asked = unit("a", papers=[f"arxiv:{n}" for n in (1, 2, 3, 4)], also=["arxiv:5"])
    sources = {n: source(n) for n in range(1, 7)}
    text = ("It works [Rossi_2021_P1:s1]. Others [Rossi_2026_P6:s1].\n\nThat one moves "
            "[Rossi_2025_P5:s1]. It moves fast.\n\nIt stops P5 [Rossi_2021_P1:s1], which moves "
            "[Rossi_2025_P5:s1].")
    [defect] = survey.out_of_place(asked, drafts(a=text)["a"], sources)
    assert defect.sentence == 3 and defect.said.startswith("it is only about P5, which another")
    assert not defect.wording  # si può togliere
    # Accanto a un paper di questa, in un capoverso, è una prova come le altre.
    beside = text.replace(".\n\nThat", ". That")
    assert survey.out_of_place(asked, drafts(a=beside)["a"], sources) == []
    found = text.replace("It moves fast.", "Others move too [Rossi_2026_P6:s1].")
    assert len(survey.out_of_place(asked, drafts(a=found)["a"], sources)) == 1
    # Dice che cos'è un metodo, e poi un paper della sezione ne parla: serve.
    sources[5] = source(5, name="P5")
    assert survey.out_of_place(asked, drafts(a=text)["a"], sources) == []
    assert survey.out_of_place(asked.model_copy(update={"also": []}), drafts(a=text)["a"],
                               sources) == []


def test_a_result_is_given_once():
    """Nella prosa, della stessa opera: la frase resta, e il Writer può togliere il numero."""
    first = "It blocks 47% of 12 attacks on Llama-2-13B [Rossi_2021_P1:s1]."
    row = "\n\n| Work | Rate |\n|---|---|\n| A [Rossi_2021_P1:s1] | 47% |"
    text = f"{first} That one blocks 60% [Rossi_2022_P2:s1]. "
    [defect] = survey.repeated(
        unit("a"), f"{text}It wins with 47% [Rossi_2021_P1:s1]; so does 60% [Rossi_2022_P2:s1]."
        + row, SOURCES)
    assert defect.sentence == 3 and defect.wording
    assert defect.said.startswith("w1 already gives 47, 60: if it is the same result")
    # Un altro risultato, un confronto con uno nuovo, un'altra opera, un conto, la taglia di un
    # modello.
    for other in ("From 47% it falls to 15% [Rossi_2021_P1:s1].",
                  "It blocks 70% [Rossi_2022_P2:s1], not 47% [Rossi_2021_P1:s1].",
                  "This one too blocks 47% [Rossi_2022_P2:s1].",
                  "It has 12 parts and runs on Llama-2-13B [Rossi_2021_P1:s1]."):
        assert survey.repeated(unit("a"), text + other + row, SOURCES) == []


def test_a_sentence_that_tells_another_again():
    """Anche senza numeri, e in un altro ordine: chi corregge ne tiene solo ciò che aggiunge."""
    first = ("Only the trials whose nurses had been trained showed fewer false calls at night "
             "[Rossi_2021_P1:s1].")
    row = ("\n\n| Work | Rate |\n|---|---|\n"
           "| Trained nurses, fewer false calls [Rossi_2021_P1:s1] | – |")
    [defect] = survey.repeated(unit("a"), (
        f"{first} It rains.\n\nAt night, fewer false calls showed in the trials whose nurses had "
        f"been trained, and in one of them by day too [Rossi_2021_P1:s2].{row}"), SOURCES)
    assert (defect.sentence, defect.wording) == (3, False)  # si può anche togliere
    assert defect.said.startswith("it tells again what w1 says of the same work: keep only what")
    for other in ("Its trained nurses slept at home, and the false calls cost them a night of rest "
                  "[Rossi_2021_P1:s2].",  # un'altra cosa
                  "Only the trials whose nurses had been trained showed fewer false calls at night "
                  "[Rossi_2022_P2:s1].",  # un'altra opera
                  "Trained nurses had fewer calls [Rossi_2021_P1:s2].",  # troppo poche parole
                  "Not even the trials whose nurses had been trained showed fewer false calls by "
                  "day [Rossi_2021_P1:s2]."):  # il contrario
        assert survey.repeated(unit("a"), f"{first} {other}", SOURCES) == []
    # Con un numero in più la ridice, e lo aggiunge.
    more = first.replace("the trials", "the 12 trials").replace("P1:s1", "P1:s2")
    assert [one.sentence for one in survey.repeated(unit("a"), f"{first} {more}", SOURCES)] == [2]
    # Due risultati detti allo stesso modo non si ripetono.
    pair = ("On open {} the alarm cuts the false calls of small homes to {}% [Rossi_2021_P1:s1]. ")
    assert survey.repeated(unit("a"), pair.format("models", 12) + pair.format("days", 40),
                           SOURCES) == []


def test_a_paper_is_a_proof_once_in_introduction_and_conclusion():
    text = ("It works [Rossi_2021_P1:s1]. That one moves [Rossi_2022_P2:s1]. It also stops "
            "[Rossi_2021_P1:s1], and stays [Rossi_2021_P1:s2].")
    for kind in ("introduction", "conclusion"):
        found = survey.repeated(unit("a", section_type=kind), text, SOURCES)
        assert [one.sentence for one in found] == [1, 3]
        assert all(one.said.startswith("w1, w3 all cite P1: here") for one in found)
    assert survey.repeated(unit("a", section_type="discussion"), text, SOURCES) == []


ROWS = ("\n\n| Work | Rate |\n|---|---|\n| A [Rossi_2021_P1:s1] | – |\n"
        "| B [Rossi_2022_P2:s1] | – |")
ONE = "One more word about every method of the section [Rossi_2021_P1:s1]."


def test_a_closing_paragraph_does_not_tell_the_table_again():
    """Prima della tabella di confronto, se è lungo e di opere già dette: di ogni sua frase."""
    many = unit("a", papers=[f"arxiv:{n}" for n in range(survey.COMPARED)])
    closing = " ".join([ONE] * 20)
    before = f"The first paragraph. {ONE}"
    for text in (f"{before}\n\n{closing}{ROWS}", f"{before}\n### Choosing\n{closing}{ROWS}",
                 f"{before}\n\n{closing}\n\nThe table compares them.{ROWS}"):
        found = survey.crowded(many, text)
        assert [one.sentence for one in found] == list(range(3, 23))
        assert found[0].said.startswith(
            "w3 to w22 are the paragraph that closes the section, and it has 180 words: ")
        assert "between the tags of w3, and leave the tags of w4 to w22 empty" in found[0].said
        assert "one without is thrown away" in found[0].said
        assert "nor a number that the section has given already" in found[0].said
        assert {one.said for one in found[1:]} == {"see w3"}
        assert not any(one.wording for one in found)
    for opens, ends, kept in (("Where it hangs decides.", "", "opens with what w3 says, without a"),
                              ("Where it hangs decides.", "Nobody has tried the rest.",
                               "opens with what w3 says, and ends with what w")):
        found = survey.crowded(many, f"{before}\n\n{opens} {closing} {ends}{ROWS}")[0].said
        assert kept in found and "thrown away" not in found
    others = closing.replace("P1:s1", "P3:s1", 1).replace("2021_P1:s1", "2024_P4:s1", 1)
    for text in (f"{before}\n\n{closing}\n\nIn short, {ONE}{ROWS}", f"{before}\n\n{closing}",
                 f"{before}\n\n{others}{ROWS}", f"{before}\n\n{closing}{ROWS}\n\nIt ends.",
                 ROWS.strip()):
        assert survey.crowded(many, text) == []
    assert "has 189 words" in survey.crowded(many, f"{before}\n\n{others} {ONE}{ROWS}")[0].said
    assert survey.crowded(unit("a"), f"{before}\n\n{closing}{ROWS}") == []  # niente da confrontare


def test_who_sums_up_reads_the_closing_paragraphs_and_has_their_works():
    text = (f"First. {ONE} Last one.\n\nWith the weights use C [Rossi_2023_P3:s1]. Behind an API "
            f"use B [Rossi_2022_P2:s1]. Else none.{ROWS}")
    body = drafts(s1_1=text, s1_2="It works [Rossi_2024_P4:s1].", s2_1="No source.")
    said = survey.digest(unit("conclusion"), OUTLINE, body, {})
    assert ("- **Prompt Injection**: First. Last one. With the weights use C. Behind an API use B. "
            "Else none.\n") in said
    # A turno: prima chi è nelle chiusure, e di una sezione senza tabella nell'ultimo capoverso.
    assert survey.chosen(body.values()) == [
        "Rossi_2023_P3", "Rossi_2024_P4", "Rossi_2022_P2", "Rossi_2021_P1"]


def test_a_closing_does_not_begin_like_the_others():
    outline = [unit(f"s{n}", papers=[f"arxiv:{n}{one}" for one in range(4 - (n == 3))])
               for n in range(12)]
    sections = drafts(**{f"s{n}": f"It opens. {ONE}\n\nCase {n} decides. {ONE} It ends.{ROWS}"
                         for n in range(12) if n not in (5, 7)}, s7="No source at all.")
    # Dalle più vicine; non di sé, né di chi non ha una tabella, una chiusura o ancora un testo.
    assert survey.endings(outline[4], outline, sections) == [
        f"Case {n} decides." for n in (2, 6, 1, 0, 8, 9, 10)]
    assert survey.endings(outline[0], outline, sections)[:2] == [
        "Case 1 decides.", "Case 2 decides."]
    assert survey.endings(unit("a"), (), {}) == []


def test_the_conclusion_forgets_no_part_of_the_body():
    end = BY_KEY["conclusion"].model_copy(update={"section_type": "conclusion"})
    # P1 è di Attacks, che lo ha in tabella, anche se Defenses lo nomina.
    sections = drafts(s1_1=f"It works [Rossi_2023_P3:s1].{ROWS}",
                      s2_1="Filters [Rossi_2024_P4:s1] stop A [Rossi_2021_P1:s1]. They read "
                           "[Rossi_2024_P4:s2].")
    sources = {n: source(n, ("O", "It works.")) for n in (1, 2, 3, 4)}

    def forgotten(text: str, one=end, sources=sources) -> list[str]:
        return [defect.said for defect in survey.forgotten(
            one, drafts(a=text)["a"], OUTLINE, sections, sources)]

    [said] = forgotten("It works.")
    assert said.startswith('nothing in it comes from "Attacks" (P1, P2, P3), "Defenses" (P4): add')
    [said] = forgotten("A works [Rossi_2021_P1:s1].")
    assert said.startswith('nothing in it comes from "Defenses" (P4): add')
    assert forgotten("A works [Rossi_2021_P1:s1]; not here [Rossi_2024_P4:s1].") == []
    assert forgotten('A works [Rossi_2021_P1:s1]. Use a filter (see "Filters").') == []
    # Le survey correlate non sono una parte del corpo.
    surveys = unit("related_surveys", papers=["arxiv:9"])
    assert survey.forgotten(end, drafts(a="A works [Rossi_2021_P1:s1]; not here "
                                          "[Rossi_2024_P4:s1].")["a"], [surveys, *OUTLINE],
                            sections | drafts(related_surveys="They say [Rossi_2023_P3:s1]. "
                                              "More [Rossi_2023_P3:s2]."), sources) == []
    # Se il materiale non ne ha niente da citare; e le altre parti che parlano di tutto.
    only = {1: sources[1], 4: source(4, ("R", "Others did it."))}
    assert forgotten("A works [Rossi_2021_P1:s1].", sources=only) == []
    assert forgotten("It works.", BY_KEY["introduction"]) == []


def test_a_paper_that_the_prose_has_and_the_table_does_not():
    table = "\n\n| Work | Limit |\n|---|---|\n| B [Rossi_2022_P2:s1] | – |"
    text = "It works [Rossi_2021_P1:s1]. That moves [Rossi_2023_P3:s1; Rossi_2022_P2:s1]."
    asked = unit("a", papers=[f"arxiv:{n}" for n in (1, 2, 3, 4)])
    sources = {n: source(n) for n in (1, 2, 3, 4)}
    [defect] = survey.out_of_place(asked, drafts(a=text + table)["a"], sources)
    assert defect.sentence is None
    assert defect.said == "the table has no row for P1, P3: add it after w3"
    # Senza tabella; con una riga che non si sa di chi è; con pochi paper; e in una tabella che non
    # è l'ultima.
    for marked, papers in ((text, 4), (f"{text}{table}\n| A | – |", 4), (text + table, 3)):
        assert survey.out_of_place(asked.model_copy(update={"papers": asked.papers[:papers]}),
                                   drafts(a=marked)["a"], sources) == []
    other = "\n\n| Setting | Rate |\n|---|---|\n| Any [Rossi_2021_P1:s1] | 1 |"
    [defect] = survey.out_of_place(asked, drafts(a=text + other + table)["a"], sources)
    assert defect.said == "the table has no row for P1, P3: add it after w4"


def test_a_paper_that_only_the_table_has():
    """Chi non serve al piano resta fuori dall'argomento: è il più facile da dimenticare."""
    table = ("\n\n| Work | Limit |\n|---|---|\n| A [Rossi_2021_P1:s1] | – |\n"
             "| B [Rossi_2022_P2:s1] | – |\n| C [Rossi_2023_P3:s1] | – |")
    asked = unit("a", papers=[f"arxiv:{n}" for n in (1, 2, 3)], also=["arxiv:4"])
    sources = {n: source(n) for n in (1, 2, 3, 4)}

    def said(text: str) -> list[str]:
        return [one.said for one in survey.out_of_place(asked, drafts(a=text)["a"], sources)]

    [both] = said("It works [Rossi_2021_P1:s1]." + table)
    assert both.startswith("it speaks of P2, P3 only in the table: add one sentence on each, in")
    [one] = said("It works [Rossi_2021_P1:s1], unlike B [Rossi_2022_P2:s1]." + table)
    assert one.startswith("it speaks of P3 only in the table: add one sentence on it, in")
    assert said("They all work [Rossi_2021_P1:s1; Rossi_2022_P2:s1; Rossi_2023_P3:s1]."
                + table) == []
    # Chi corregge ha detto perché resta fuori: non glielo si richiede.
    left = drafts(a="It works [Rossi_2021_P1:s1], unlike B [Rossi_2022_P2:s1]." + table)["a"]
    assert survey.out_of_place(asked, left.model_copy(update={
        "skipped": {"Rossi_2023_P3": "another subject"}}), sources) == []


MATERIAL = ("s1 O: The attack success rate (ASR) falls.\nThe attack success rate of GCG is low.\n"
            "We use a Tool Dependency Graph (TDG).\nIts Clean Harm Rate (CHR) is low.\n"
            "Pull requests (PRs) help.\nA large language model (LLM) and greedy gradient (GG).")


def hard(text: str, key: str = "s1_2", sections=SECTIONS, **said) -> list[tuple[int, str]]:
    sources = {1: source(1, *((("O", one) for one in said.values())), name="GG")}
    found = survey.hard_to_read(BY_KEY[key], text, OUTLINE, sections, sources, MATERIAL)
    assert all(one.wording for one in found)
    return [(one.sentence, one.said) for one in found]


def test_what_the_reader_has_already_met():
    """Nomi con una maiuscola sola e termini definiti compresi; ciò che viene dopo non conta."""
    told = drafts(s1_1="Prompt injection is an attack in which text acts as an order. SmoothLLM and "
                       "Crescendo differ.", s2_1="GuardX is a filter.")
    sources = {n: source(n, name=name) for n, name in enumerate(("Crescendo", "GuardX", None), 1)}
    text = "Prompt injection is old. SmoothLLM, Crescendo and GuardX resist it."
    assert survey.met(BY_KEY["s1_2"], text, OUTLINE, told, sources) == [
        "Crescendo", "SmoothLLM", "prompt injection"]
    assert survey.met(BY_KEY["introduction"], text, OUTLINE, told, sources) == []


def test_a_short_form_is_written_out_the_first_time():
    text = "It is known. The ASR falls. The ASR of an LLM is low."
    assert hard(text) == [(2, "ASR: write it out at its first use, as the paper does: attack "
                              "success rate (ASR)")]
    assert hard("The rate of success of attacks (ASR) falls. The ASR is low.") == []
    assert hard("Attack-success rates fall. The ASR is low.") == []
    # L'ha già detto una sezione che viene prima; una che viene dopo non conta.
    told = drafts(s1_1="The attack success rate (ASR) is a share.")
    assert hard(text, sections=told) == [] and hard(text, "introduction", told) != []
    # Una misura, anche se il paper la scrive solo con le maiuscole; il nome di una cosa no.
    assert [said[:3] for _, said in hard("The CHR of a TDG, a GG and a QQQ is low.")] == ["CHR"]


def test_a_short_form_with_two_meanings_is_not_corrected(monkeypatch):
    """Il primo che si trova può non essere quello del paper citato: «as the paper does» sarebbe
    falso. Singolare, plurale e trattini sono lo stesso significato."""
    text = "The ASR falls."
    monkeypatch.setitem(globals(), "MATERIAL", f"{MATERIAL}\nAttack-success rates (ASRs) fall.")
    assert len(hard(text)) == 1
    monkeypatch.setitem(globals(), "MATERIAL", "Automatic speech recognition model (ASR) is no "
                        f"name. Use automatic speech recognition (ASR): automatic speech "
                        f"recognition helps.\n{MATERIAL}")
    assert hard(text) == []


@pytest.mark.parametrize("text, labels", [
    ("Under V2, D3 raises it and L2a does not.", ["V2", "D3", "L2a"]),
    ("Its F1 falls on T5, on DeepSeek V3, on GPT-4 and on CodeT5.", []),
    ("DeepSeek V3 and Qwen2.5 stay close in L2 distance and in L1 and L2 norms.", []),
    ("The input filter (D2) stops it. Without D2 it passes.", []),
    ("| GuardX | L1 screening |\n", ["L1"]),
    ("Under D2 it holds. D2 is slow.", ["D2"]),
    ("J2 breaks it.\n\n| Work | Key idea |\n|---|---|\n| J2 (2025) | it asks J2 |", []),
])
def test_the_labels_of_a_paper_mean_nothing_here(text, labels):
    assert [said.split(" is ")[0] for _, said in hard(text)] == labels


@pytest.mark.parametrize("text, said", [
    ("None of the cited sentences addresses dose.", "cited sentences"),
    ("The evidence given here says little.", "evidence given here"),
    ("Among the provided papers two disagree.", "the provided papers"),
    ("The source sentence is translated twice, and the evidence is thin.", None),
    ("It checks the cited passages.", None)])
def test_the_reader_does_not_have_the_material(monkeypatch, text, said):
    monkeypatch.setitem(globals(), "MATERIAL", "We score the cited passages of each answer.")
    assert [one.split('" is what')[0].strip('"') for _, one in hard(text)] == (
        [said] if said else [])


def test_a_sentence_too_long_or_copied():
    words = [f"word{chr(97 + n % 26)}{chr(97 + n // 26)}" for n in range(60)]
    said = " ".join(words[:14])
    assert hard(f"{' '.join(words[:45])}.") == []
    assert hard(f"{' '.join(words[:46])}.") == [
        (1, "it has 46 words: make it two or three sentences")]
    assert hard(f"{' '.join(words[20:50])} [Rossi_2021_P1:s1], {' '.join(words[:16])}.")[0][1] == (
        "it has 46 words: make it two or three sentences, each with its citation, and keep a "
        "result and what limits it in the same one")
    # Chi parla di tutto il survey non la divide: un'opera è lì in una frase sola.
    [(_, said)] = hard(f"{' '.join(words[:46])}.", "conclusion")
    assert said.startswith("it has 46 words: say it in at most 40")
    copied = f"They say that {said} [Rossi_2021_P1:s1]."
    [(n, why)] = hard(copied, a=said.capitalize())
    assert n == 1 and why.startswith("it copies its source")
    assert hard(copied, a=" ".join(words[:11])) == []
    assert hard(copied.replace(said, f'"{said}"'), a=said) == []  # è una citazione
    # Nomi e numeri non si possono dire in altro modo.
    names = "HumanEval, MBPP, APPS, Llama 2 70B, Llama 2 7B, GPT-4, GPT-3.5 and 12 others"
    assert hard(f"It runs on {names} [Rossi_2021_P1:s1].", a=f"We use {names}.") == []
    # Una riga di tabella è fatta di parole della fonte, e non è una frase.
    row = f"| GuardX [Rossi_2021_P1:s1] | {said} {said} |"
    assert hard(f"| A | B |\n|---|---|\n{row}", a=said) == []
    # Ma ogni cella è corta.
    row = f"| GuardX [Rossi_2021_P1:s1] | {said} {said} {said} | – |"
    [(n, why)] = hard(f"| A | B | C |\n|---|---|---|\n{row}", a=said)
    assert n == 1 and why.startswith(
        f'its cell "{" ".join(said.split()[:4])} …" has {3 * len(said.split())} words: say in at')


@pytest.mark.parametrize("text, kept", [
    ("It moves (see \"Filters\").", "It moves (see \"Filters\")."),
    ("It moves (See also “filters.”).", "It moves (See also “filters.”)."),
    ("It moves (see \"Attacks\").", "It moves (see \"Attacks\")."),
    ("It moves (see \"Watermarks\").", "It moves."),
    ("It moves (see \"Jailbreaks\").", "It moves."),  # è lei
    ("It moves (see \"Abstract\").", "It moves."),
    ("It moves (see Section 3.2).", "It moves."),
    ("It moves (cf. Sections 3, 4 and 5.1).", "It moves."),
    ("It moves (see \"Filters\" and \"Attacks\").", "It moves (see \"Filters\" and \"Attacks\")."),
    ("It moves (see \"Filters\", \"Nothing\").", "It moves."),
    ("It moves. (See \"Nothing\".)", "It moves."),
    ("It moves (see also the section \"Nothing\").", "It moves."),
    ("It moves (see \"Nothing\" for more details).", "It moves."),
    ("It moves (see “What’s Open‑Ended”).", "It moves (see “What’s Open‑Ended”)."),
    ("It is long (see \"GCG wins\" [Rossi_2021_P1:s1]).",
     "It is long (see \"GCG wins\" [Rossi_2021_P1:s1])."),  # lo legge il Critic
    ("It says (\"Ignore this\").", "It says (\"Ignore this\")."),
    ("It moves (see \"Search (RAG)\").", "It moves (see \"Search (RAG)\")."),
    ("It moves (see \"Nothing (at all)\" and \"Filters\").", "It moves."),
])
def test_a_link_leads_somewhere(text, kept):
    outline = [*OUTLINE, unit("odd", "What's Open-Ended"), unit("rag", "Search (RAG)")]
    assert survey.linked(BY_KEY["s1_2"], text, outline) == kept


@pytest.mark.parametrize("text, wanted", [
    ("In the alarm group of a long trial, false calls fell at once, but that effect did not last "
     "[a:s1]. In the trial's alarm group, false calls fell at once, but that effect did not last "
     "[a:s1]. It is one trial.",
     "In the alarm group of a long trial, false calls fell at once, but that effect did not last "
     "[a:s1]. It is one trial."),
    ("False calls fell at once with the new alarm [a:s1]. It is small. False calls fell at once "
     "with the new alarm, and not later [a:s2].",
     "It is small. False calls fell at once with the new alarm, and not later [a:s2]."),
    ("The new alarm could create false calls at night, which paradoxically raise the costs of a "
     "small home [a:s1]. This new alarm could also create false calls, and those paradoxically "
     "raise costs [a:s1]. This new alarm could not create false calls that raise costs [a:s1].",
     "The new alarm could create false calls at night, which paradoxically raise the costs of a "
     "small home [a:s1]. This new alarm could not create false calls that raise costs [a:s1]."),
    *(2 * (text,) for text in (
        "False calls fell at once with the new alarm [a:s1]. Real calls fell at once with the new "
        "alarm [a:s1].",  # un'altra cosa
        "False calls fell at once with the new alarm [a:s1]. False calls fell at once with the "
        "new alarm [b:s1].",  # un'altra opera
        "Alarm one is better than alarm two in small homes [a:s1]. In small homes, alarm two is "
        "better than alarm one [a:s1].",  # il contrario
        "Alarm one was beaten by alarm two in small homes at night [a:s1]. Alarm one has beaten "
        "alarm two in small homes at night [a:s1].",  # il contrario, col passivo
        "False calls per small home fell to 40 with the alarm [a:s1]. False calls per small home "
        "fell by 40 with the alarm [a:s1].",
        "It fell at once [a:s1]. It fell at once [a:s1].",  # troppo poche parole per dirlo
        "| Work | Result |\n|---|---|\n| A [a:s1] | false calls fell at once with the new alarm |"
        "\n\nWork a: false calls fell at once with the new alarm [a:s1]."))])
def test_a_sentence_is_not_written_twice(text, wanted):
    assert survey.said_once(text) == wanted


@pytest.mark.parametrize("text, wanted", [
    ("The attack success rate (ASR) is 9%.\n\nIts attack success rate (ASR) [a:s1] falls. ASR is 1.",
     "The attack success rate (ASR) is 9%.\n\nIts ASR [a:s1] falls. ASR is 1."),
    ("Language models (LMs) and one language model (LM). Attack-success rate (ASR).",
     "Language models (LMs) and one LM. Attack-success rate (ASR)."),
    ("Prompt injection (PI). Private information (PI), and the paper (PI).",
     "Prompt injection (PI). PI, and the paper (PI)."),
    ("GuardX (GX) and GuardX (GX).", "GuardX (GX) and GuardX (GX).")])
def test_a_short_form_is_written_out_once(text, wanted):
    assert survey.spelled_once(text) == wanted
