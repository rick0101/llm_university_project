"""Dal TEI a frasi, sezioni, richiami e bibliografia.

I TEI sono sintetici ma con la forma di quelli di GROBID 0.8.2 (``tests/tei_fakes.py``); i casi
vengono da ciò che si è visto nei TEI veri del corpus.
"""

from __future__ import annotations

import pymupdf
import pytest
from lxml import etree

from paperhunter.ingestion.callouts import Entry, Marker, link
from paperhunter.ingestion.headings import Heading, locate, role_of
from paperhunter.ingestion.pdf_text import parse_pdf
from paperhunter.ingestion.sentences import split_sentences
from paperhunter.ingestion.tei_parser import (
    NoText,
    Reference,
    parse_tei,
)
from paperhunter.models import SectionRole
from tests.tei_fakes import div, entry, ref, s, tei

R = SectionRole


def parse(*args, **kwargs):
    return parse_tei(tei(*args, **kwargs).encode())


# ============================================================================
# Frasi (dove GROBID non le segna)
# ============================================================================

@pytest.mark.parametrize("text,sentences", [
    ("Una frase. Un'altra!  E una terza? Sì.", ["Una frase.", "Un'altra!", "E una terza?", "Sì."]),
    ("See Fig. 3 and Smith et al. (2020). Then e.g. Nothing.",
     ["See Fig. 3 and Smith et al. (2020).", "Then e.g. Nothing."]),
    ("By J. Smith vs. B. Jones. Next.", ["By J. Smith vs. B. Jones.", "Next."]),
    ("It is 3.5 times. so it goes", ["It is 3.5 times. so it goes"]),
    ('He said "no." (Really.) "Yes" came.', ['He said "no."', "(Really.)", '"Yes" came.']),
    ("  spazi intorno.  ", ["spazi intorno."]),
    ("It works. Fig. 3 shows it. Then more.", ["It works.", "Fig. 3 shows it.", "Then more."]),
    ("Dr. Rossi et al. Then e.g. Gemma. No. 5 too.", [
        "Dr. Rossi et al. Then e.g. Gemma.", "No. 5 too."]),
    ("Uguale. Uguale. Uguale.", ["Uguale."] * 3),
    ("", []), ("   ", []),
])
def test_split_sentences(text, sentences):
    spans = split_sentences(text)
    assert [text[a:b] for a, b in spans] == sentences
    assert all(end <= start for (_, end), (start, _) in zip(spans, spans[1:]))


# ============================================================================
# Sezioni
# ============================================================================

def outline(*headings) -> list[str]:
    """«Titolo > Sotto: ruolo» di ogni titolo; un titolo è un testo o (numero, testo[, in back])."""
    given = [Heading(h) if isinstance(h, str) else Heading(h[1], h[0], *h[2:]) for h in headings]
    return [f"{' > '.join(p.path)}: {p.role.value}" for p in locate(given)]


@pytest.mark.parametrize("title,role", [
    ("Abstract", R.ABSTRACT), ("1 Introduction", None), ("Introduction", R.INTRODUCTION),
    ("INTRODUCTION AND OVERVIEW", R.INTRODUCTION), ("Motivation", R.INTRODUCTION),
    ("Related Work", R.RELATED), ("Background and Related Work", R.RELATED),
    ("Prior studies", R.RELATED), ("Threat Model", R.BACKGROUND), ("Preliminaries", R.BACKGROUND),
    ("Problem Formulation", R.BACKGROUND), ("Methodology", R.METHOD), ("Our Approach", R.METHOD),
    ("Experimental Setup", R.EXPERIMENTS), ("Evaluation", R.EXPERIMENTS),
    ("Experimental Results", R.RESULTS), ("Ablation Study", R.RESULTS), ("Ablations", R.RESULTS),
    ("Results and Discussion", R.RESULTS), ("Discussion", R.DISCUSSION),
    ("Discussion and Limitations", R.LIMITATIONS), ("Threats to Validity", R.LIMITATIONS),
    ("Limitations and Future Work", R.LIMITATIONS), ("Conclusion and Future Work", R.CONCLUSION),
    ("Concluding Remarks.", R.CONCLUSION), ("Appendix", R.APPENDIX), ("Supplementary", R.APPENDIX),
    ("Acknowledgments", R.OTHER), ("Ethical Considerations", R.OTHER), ("Data Availability",
                                                                         R.OTHER),
    ("Poisoned Datasets", R.EXPERIMENTS), ("Jailbreaking Aligned Models", None),
])
def test_role_of(title, role):
    assert role_of(title) == role


def test_arabic_numbers_give_the_hierarchy():
    assert outline(("1", "Introduction"), ("3", "Our Method"), ("3.1", "Overview"),
                   ("3.1.1", "Loss"), "Run-in title.", ("3.2.", "Training"), ("4", "Experiments"),
                   ("4.2", "Metrics"), "Conclusion", "Acknowledgments") == [
        "Introduction: introduction", "Our Method: method", "Our Method > Overview: method",
        "Our Method > Overview > Loss: method",
        "Our Method > Overview > Loss > Run-in title: method", "Our Method > Training: method",
        "Experiments: experiments", "Experiments > Metrics: experiments", "Conclusion: conclusion",
        "Acknowledgments: other"]


def test_a_subsection_stays_under_its_number():
    """Anche dopo un titolo senza numero, se il padre manca o se i numeri ricominciano."""
    assert outline(("5", "Results"), "Limitations", ("5.2", "Costs"), ("7.1", "Orphan"),
                   ("5.3", "Late"), "Appendix", ("5.1", "Other")) == [
        "Results: results", "Limitations: limitations", "Results > Costs: results",
        "Orphan: other", "Results > Late: results", "Appendix: appendix", "Other: appendix"]


def test_titles_that_grobid_joined():
    assert outline(("5", "Study Design 5.1 Scenarios 5.1.1 Setup"), ("5.2", "Data"),
                   ("8", "Appendix 8.1. Prompts"), ("8.2", "Few 8.3 Shots")) == [
        "Study Design > Scenarios > Setup: experiments", "Study Design > Data: method",
        "Appendix > Prompts: appendix", "Appendix > Few 8.3 Shots: appendix"]


def test_roman_numbers_with_letters():
    """IEEE: lettere che ricominciano a ogni capitolo e titoli persi («IV», «B»)."""
    assert outline("I. INTRODUCTION", "II. RELATED WORK A. Attacks", "B. Defenses", "III. METHOD",
                   "A. Overview", "1) Loss", "C. Training", "V. EXPERIMENTS", "A. Setup",
                   "ACKNOWLEDGMENT") == [
        "INTRODUCTION: introduction", "RELATED WORK > Attacks: related",
        "RELATED WORK > Defenses: related", "METHOD: method", "METHOD > Overview: method",
        "METHOD > Overview > Loss: method", "METHOD > Training: method",
        "EXPERIMENTS: experiments", "EXPERIMENTS > Setup: experiments", "ACKNOWLEDGMENT: other"]


def test_a_version_in_a_title_is_not_a_joined_subsection():
    assert outline(("3", "Attacking Llama 3.1 Models"), ("3.1", "Data")) == [
        "Attacking Llama 3.1 Models: other", "Attacking Llama 3.1 Models > Data: other"]


@pytest.mark.parametrize("title", ["APPENDIX", "APPENDIX A PROOFS", "Appendix A: Proofs"])
def test_the_appendix_of_a_roman_paper(title):
    """Non è una sottosezione dei ringraziamenti, e le sue lettere non lo sono di nulla."""
    found = outline("I. INTRODUCTION", "II. METHOD", "A. Loss", "III. CONCLUSION",
                    "ACKNOWLEDGMENT", title, "B. Prompts", "B.1 System")
    assert found[2] == "METHOD > Loss: method" and found[4] == "ACKNOWLEDGMENT: other"
    assert found[5].endswith(": appendix") and " > " not in found[5]
    assert found[6:] == ["Prompts: appendix", "Prompts > System: appendix"]


def test_roman_letters_are_not_always_numbers():
    """«C», «D» e «I» dopo «H» sono lettere; un romano in un documento arabo è una parola."""
    letters = [f"{ch}. Part {ch}" for ch in "ABCDEFGHI"]
    found = outline("I. INTRODUCTION", "II. METHOD", *letters, "III. RESULTS")
    assert found[2:11] == [f"METHOD > Part {ch}: method" for ch in "ABCDEFGHI"]
    assert found[11] == "RESULTS: results"
    assert outline(("1", "Method"), ("2", "Results"), "II. Case") == [
        "Method: method", "Results: results", "Results > II. Case: results"]


def test_lettered_appendix():
    assert outline(("5", "Conclusion"), "A Proofs", "A.1 Lemma", "B.2 Results", ("1", "a list"),
                   "D Prompts", "Input:", "C Late", "I Think", "E1 Extra") == [
        "Conclusion: conclusion", "Proofs: appendix", "Proofs > Lemma: appendix",
        "Results: appendix", "Results > a list: appendix", "Prompts: appendix",
        "Prompts > Input: appendix", "Late: appendix", "Late > I Think: appendix",
        "Extra: appendix"]
    letters = [f"{ch} Part" for ch in "ABCDEFGH"]
    assert outline(("5", "Conclusion"), *letters, "I Ideas", "I.1 First", "A Case Study")[-3:] == [
        "Ideas: appendix", "Ideas > First: appendix", "Ideas > First > A Case Study: appendix"]


@pytest.mark.parametrize("title", [
    "Q1: Is it robust?", "C1: Cost", "P Tuning", "T5 Small", "A. Models", "A Unified Framework"])
@pytest.mark.parametrize("last", ["Conclusion", ("5", "Results")])
def test_a_letter_in_the_body_does_not_start_the_appendix(title, last):
    """Il corpo riprende, anche se dopo c'è un'altra lettera."""
    before = "Method" if last == "Conclusion" else ("4", "Method")
    for others in ([], ["B. Data"]):
        found = outline(before, title, *others, last, "A Proofs", "B Prompts")
        assert not any("appendix" in x for x in found[:-2]), found
        assert found[-2:] == ["Proofs: appendix", "Prompts: appendix"]



@pytest.mark.parametrize("headings,last", [
    # «A» articolo: la numerazione continua, o niente dice che comincia un'appendice
    ([("2", "Method"), "A Hidden Markov Model", ("3", "Results")], "Results: results"),
    ([("2", "Method"), "A Hidden Markov Model"], "Method > A Hidden Markov Model: method"),
    ([("2", "Method"), "A Model", "Q: why", "B: because"], "Method > B: because: method"),
    (["Method", "A Hidden Model", "Data", (None, "B Prompts", True)], "Prompts: appendix"),
    # «A» lettera
    ([("2", "Conclusion"), "A Details", "B Prompts"], "Prompts: appendix"),
    ([("2", "Conclusion"), "A. Details"], "Details: appendix"),
    ([("2", "Conclusion"), "Appendix A Details"], "Details: appendix"),
    ([("2", "Conclusion"), "A Appendix"], "Appendix: appendix"),
    ([("2", "Conclusion"), "Appendix A"], "Appendix A: appendix"),
    ([("2", "Conclusion"), (None, "A Details", True)], "Details: appendix"),
    # le altre lettere non sono parole, a meno che la numerazione continui
    ([("2", "Conclusion"), "C Special Cases"], "Special Cases: appendix"),
    ([("1", "Method"), "C Programs", ("2", "Results")], "Results: results"),
    # i numeri dopo un'appendice sono un elenco, non la prossima sezione
    ([("2", "Conclusion"), "A Details", "A.1 More", ("3", "Third point")],
     "Details > More > Third point: appendix"),
    ([("2", "Conclusion"), "A Details", "B Prompts", ("3", "Third")],
     "Prompts > Third: appendix"),
    ([("2", "Limitations"), "A Details", "B Prompts", ("3", "Third")],
     "Prompts > Third: appendix"),
    ([("2", "Ethics Statement"), "A Details", "B Prompts", ("3", "Third")],
     "Prompts > Third: appendix"),
])
def test_where_the_appendix_starts(headings, last):
    assert outline(*headings)[-1] == last


def test_an_article_is_not_confirmed_by_an_appendix_far_away():
    assert outline("Method", "A Hidden Model", "Data", (None, "A Proofs", True),
                   (None, "B Prompts", True))[1:3] == ["A Hidden Model: other", "Data: other"]
    assert outline("Method", "A Hidden Model", (None, "B Prompts", True))[1] == (
        "A Hidden Model: other")
    # e ciò che sta dopo la bibliografia non è il corpo che riprende
    assert outline(("2", "Conclusion"), "A. Details", ("3", "Third", True))[1] == (
        "Details: appendix")
    assert outline("Method", "A Hidden Model", "Data", "A Proofs", "B Prompts") == [
        "Method: method", "A Hidden Model: other", "Data: other", "Proofs: appendix",
        "Prompts: appendix"]


def test_after_the_bibliography_everything_is_appendix_but_a_late_subsection():
    assert outline(("4", "Results"), ("4.1", "Main"), ("4.2", "Ablation", True),
                   (None, "More results", True), ("4.3", "Extra", True)) == [
        "Results: results", "Results > Main: results", "Results > Ablation: results",
        "More results: appendix", "Extra: appendix"]


def test_a_supplement_inside_a_section_is_not_the_appendix():
    assert outline(("5", "Results"), ("5.1", "Supplementary note"), ("6", "Discussion")) == [
        "Results: results", "Results > Supplementary note: results", "Discussion: discussion"]


def test_without_numbers_every_title_is_on_top():
    assert outline("Introduction", "Our Trick", "Methods", "Data") == [
        "Introduction: introduction", "Our Trick: other", "Methods: method", "Data: other"]


def test_the_parts_of_an_article_without_numbers():
    """Medicina, biologia, chimica: sotto «Methods» e «Results» stanno i titoli che seguono."""
    assert outline("Introduction", "Materials and Methods", "Participants", "Statistical analysis",
                   "Results", "Mortality", "Model evaluation", "Side effects", "Discussion",
                   "Clinical meaning", "Limitations", "Later", "Conclusions", "Funding") == [
        "Introduction: introduction", "Materials and Methods: method",
        "Materials and Methods > Participants: method",
        "Materials and Methods > Statistical analysis: method", "Results: results",
        "Results > Mortality: results", "Results > Model evaluation: experiments",
        "Results > Side effects: results", "Discussion: discussion",
        "Discussion > Clinical meaning: discussion", "Limitations: limitations", "Later: other",
        "Conclusions: conclusion", "Funding: other"]
    # Con una parte sola, o coi numeri, i titoli restano quelli di prima.
    assert outline("Our Attack", "Results", "Transfer") == [
        "Our Attack: other", "Results: results", "Transfer: other"]
    assert outline(("1", "Methods"), ("2", "Results"), "Mortality", ("3", "Later"))[2:] == [
        "Results > Mortality: results", "Later: other"]


def test_methods_after_the_bibliography():
    """Certe riviste li mettono lì, con le loro sottosezioni; ciò che segue è un'appendice."""
    late = [(None, title, True) for title in (
        "Methods", "Cell culture", "Data availability", "Extended tables", "Discussion")]
    assert outline("Main", "The cells grow", "Discussion", *late) == [
        "Main: introduction", "The cells grow: other", "Discussion: discussion",
        "Methods: method", "Methods > Cell culture: method", "Data availability: appendix",
        "Extended tables: appendix", "Discussion: appendix"]


def test_a_bibliography_for_each_chapter():
    """Il testo riprende: non è ancora un'appendice."""
    assert outline(("1", "Introduction"), "References", ("2", "Methods"), ("2.1", "Data"),
                   "References", ("3", "Conclusion"), "References", "Tables")[2:] == [
        "Methods: method", "Methods > Data: method", "References: other",
        "Conclusion: conclusion", "References: appendix", "References > Tables: appendix"]
    assert outline("Introduction", "References", "Methods", "Results")[2:] == [
        "Methods: method", "Results: results"]
    assert outline(("1", "Methods"), "References", ("2", "Appendix"), ("3", "Proofs"))[1:] == [
        "References: appendix", "Appendix: appendix", "Proofs: appendix"]


def test_titles_with_the_letters_apart():
    """Le rassegne Cochrane li stampano così, e GROBID ne unisce due o lascia la coda nel corpo: una
    «B» da sola non è la lettera di un'appendice."""
    assert outline("a b s t r a c t", "B A C K G R O U N D", "M E T H O D S Types of studies",
                   "R E S U L T S", "Effects of the lamps", "Search D I S C U S S I O N",
                   "A U T H O R S ' C O N C L U S I O N S", "R E F E R E N C E S", "Methods",
                   "D A T A A N D A N A L Y S E S") == [
        "abstract: abstract", "BACKGROUND: background",
        "METHODS > Types of studies: method", "RESULTS: results",
        "RESULTS > Effects of the lamps: results", "DISCUSSION: discussion",
        "AUTHORS'CONCLUSIONS: conclusion", "REFERENCES: appendix", "Methods: appendix",
        "DATAANDANALYSES: appendix"]
    assert outline(("1", "Aim"), ("2", "M E T H O D S A priori plan"), ("2.1", "Lamps")) == [
        "Aim: other", "METHODS > A priori plan: method", "METHODS > Lamps: method"]
    assert outline("Vitamins A D E K in adults") == ["Vitamins A D E K in adults: other"]
    # Una sigla e una lettera d'appendice restano ciò che sono.
    assert outline(("1", "The A B C of lamps"), "A Proofs", "B Data", "C Prompts")[0] == (
        "The A B C of lamps: other")


@pytest.mark.parametrize("title, role", [
    ("Participants", "method"), ("Study population", "method"), ("Data collection", "method"),
    ("Device fabrication", "method"), ("Synthesis of the ligand", "method"),
    ("Empirical strategy", "method"), ("Outlook", "conclusion"), ("Interpretation", "discussion"),
    ("Filters", "other")])
def test_titles_of_other_fields(title, role):
    """Valgono solo se la sezione di sopra non dice altro."""
    assert outline(title) == [f"{title}: {role}"]
    assert outline(("4", "Experiments"), ("4.1", title))[1].endswith(": experiments")


# ============================================================================
# Richiami
# ============================================================================

def linked(text: str, *given, entries=()) -> list[tuple[str, str | None, str | None]]:
    """I richiami di ``text``: (testo, voce, da dove). ``given``: (marcatore, voce di GROBID)."""
    markers, at = [], 0
    for marker, target in given:
        at = text.index(marker, at)
        markers.append(Marker(at, at + len(marker), marker, target))
        at += len(marker)
    (found,) = link([(text, markers)], entries)
    return [(text[c.start:c.end], c.ref_id, c.link) for c in found]


NUMBERED = [Entry(f"b{i}", f"Autore{i}", 2000 + i, f"Autore{i}, 20{i:02}") for i in range(60)]


def numbered(text, *given):
    """Con dei richiami semplici che dicono dove stanno 1, 9, 20 e 50."""
    known = " ".join(f"[{n}]" for n in (1, 9, 20, 50))
    return linked(f"{known} {text}", *((f"[{n}]", f"b{n - 1}") for n in (1, 9, 20, 50)),
                  *given, entries=NUMBERED)[4:]


@pytest.mark.parametrize("text,given,expected", [
    ("[3]", [("[3]", "b2")], [("[3]", "b2", "grobid")]),
    ("[3]", [("[3]", None)], [("[3]", "b2", "number")]),
    ("[3, 5-7; 12]", [("[3, 5-7; 12]", None)], [
        ("3", "b2", "number"), *(("5-7", f"b{i}", "number") for i in (4, 5, 6)),
        ("12", "b11", "number")]),
    ("[9]–[12]", [("[9]", "b8"), ("[12]", None)], [
        ("[9]", "b8", "grobid"), ("[9]–[12]", "b9", "number"), ("[9]–[12]", "b10", "number"),
        ("[12]", "b11", "number")]),
    ("[9] and [12]", [("[9]", "b8"), ("[12]", None)], [
        ("[9]", "b8", "grobid"), ("[12]", "b11", "number")]),
    ("[12]–[9]", [("[12]", None), ("[9]", "b8")], [
        ("[12]", "b11", "number"), ("[9]", "b8", "grobid")]),
    ("[33]", [("[33]", "b3")], [("[33]", "b32", "number")]),  # GROBID legge solo la prima cifra
    ("[70]", [("[70]", None)], [("[70]", None, None)]),  # oltre l'ultimo noto
    ("[0, 1]", [("[0, 1]", "b0")], [("[0, 1]", None, None)]),
    ("[3-300]", [("[3-300]", None)], [("[3-300]", None, None)]),
])
def test_numeric_markers(text, given, expected):
    assert numbered(text, *given) == expected


def test_numbers_follow_the_known_ones_when_the_list_is_broken():
    """Una voce spezzata in due (b4 e b5 sono la 5) sposta le altre; dove, non si sa."""
    markers = [("[2]", "b1"), ("[4]", "b3"), ("[7]", "b7"), ("[8]", "b8")]
    text = " ".join(m for m, _ in markers) + " [3] [5] [1]"
    assert linked(text, *markers, ("[3]", None), ("[5]", None), ("[1]", None),
                  entries=NUMBERED)[4:] == [
        ("[3]", "b2", "number"), ("[5]", None, None), ("[1]", "b0", "number")]


@pytest.mark.parametrize("markers,expected", [
    # GROBID sbaglia una volta: vale la voce più votata, e l'ordine dice qual è la 3
    ([("[1]", "b0"), *[("[2]", "b1")] * 5, ("[3]", "b1"), ("[4]", "b3"), ("[5]", "b4")],
     ["b0", *["b1"] * 5, "b2", "b3", "b4"]),
    ([("[1]", "b0"), ("[2]", "b1"), ("[2]", "b1"), ("[2]", "b5"), ("[9]", "b8")],
     ["b0", "b1", "b1", "b1", "b8"]),
    # un pareggio non dice niente, l'ordine sì
    ([("[1]", "b0"), ("[3]", "b5"), ("[3]", "b2"), ("[3]", None), ("[9]", "b8")],
     ["b0", "b2", "b2", "b2", "b8"]),
    # un solo richiamo contro quelli intorno: errore di GROBID o voci spezzate, non si sa
    ([("[1]", "b0"), ("[4]", "b4"), ("[9]", "b8"), ("[3]", None)], ["b0", None, "b8", None]),
    ([("[1]", "b0"), ("[4]", "b4"), ("[4]", "b4"), ("[9]", "b8")], ["b0", "b4", "b4", "b8"]),
    # due voci unite: la 3 e la 4 sono b2
    ([("[2]", "b1"), ("[7]", "b5"), ("[8]", "b6"), ("[5]", None), ("[6]", None)],
     ["b1", "b5", "b6", None, None]),
    # con le quadre, una tonda è un'equazione
    ([("[1]", "b0"), ("[2]", "b1"), ("[5]", "b4"), ("(3)", None), ("(2)", "b1")],
     ["b0", "b1", "b4", None, None]),
    ([("(1)", "b0"), ("(2)", "b1"), ("(5)", "b4"), ("(3)", None)], ["b0", "b1", "b4", "b2"]),
])
def test_grobid_votes_and_the_order_decides(markers, expected):
    text = " ".join(marker for marker, _ in markers)
    assert [ref_id for _, ref_id, _ in linked(text, *markers, entries=NUMBERED)] == expected


def test_an_author_among_numbers():
    assert numbered("Autore5 (2005)", ("Autore5 (2005)", None)) == [
        ("Autore5 (2005)", "b5", "author_year")]


AUTHORS = [
    Entry("b0", "Chiang", 2023, "Wei-Lin Chiang, Zhuohan Li, and Ying Sheng. Vicuna. 2023."),
    Entry("b1", "Wei", 2023, "Alexander Wei, Nika Haghtalab. Jailbroken. 2023."),
    Entry("b2", "Liu", 2023, "Yi Liu, Gelei Deng. 2023a. Prompt injection."),
    Entry("b3", "Liu", 2023, "Yupei Liu, Yuqi Jia. 2023b. Formalizing."),
    Entry("b4", "", None, "OpenAI. 2023. GPT-4 technical report."),
    Entry("b5", "Na", 2023, "Na, C.; Choi, Y.; and Lee, J.-H. 2023. DIP."),
    Entry("b6", "Müller", 2021, "Jörg Müller and Ada O'Neil. Titolo. 2021."),
    Entry("b7", "Müller", 2021, "Jörg Müller and Bo Rossi. Titolo. 2021."),
    Entry("b8", "Craswell", 2021, "Nick Craswell. Overview of TREC 2020. 2021."),
    Entry("b9", "Craswell", 2020, "Nick Craswell. Overview of TREC 2019. 2020."),
    Entry("b10", "van der Berg", 2019, "van der Berg, A. (2019). Titolo."),
    Entry("b11", "Kim", 2019, "Kim, A. Titolo. In Proc. of ICML 2018, 2019."),
    Entry("b12", "Wang", 2020, "Xin Wang, Bo Li, and Jun Xu. 2020. A."),
    Entry("b13", "Li", 2020, "Mo Li, Ada Rossi, and Jun Xu. 2020. B."),
    Entry("b14", "Park", 2022, "Yi Park. 2022. Uno. arXiv:2012.01234, 2015-2016."),
    Entry("b15", "Park", None, "Bo Park. Due. 2022."),
    Entry("b16", "Meta", 2022, "Meta. 2022. Un modello."),
    Entry("b17", "AI", 2022, "Mistral AI. 2022. Un altro."),
    Entry("b18", "", 2022, "learnprompting. 2022. Una guida."),
    Entry("b19", "Devlin", 2018, "Jacob Devlin and Ada Lin. BERT. 2018."),
]


@pytest.mark.parametrize("marker,target,expected", [
    ("(Wei et al., 2023)", "b0", ("b1", "author_year")),  # Wei-Lin è un nome
    ("Wei et al. (2023)", "b1", ("b1", "grobid")),
    ("Wei et al., 2022", "b1", (None, None)),
    ("Liu et al., 2023", "b2", (None, None)),  # due possibili: GROBID sceglie a caso
    ("(Liu et al., 2023b;", "b2", ("b3", "author_year")),
    ("OpenAI, 2023", None, ("b4", "author_year")),
    ("(Na, Choi, and Lee 2023)", None, ("b5", "author_year")),
    ("Na and Rossi (2023)", "b5", (None, None)),
    ("Muller and O'Neil, 2021", None, ("b6", "author_year")),
    ("Müller et al., 2021", None, (None, None)),
    ("(Craswell et al., 2020)", None, ("b9", "author_year")),
    ("(van der Berg, 2019)", None, ("b10", "author_year")),
    ("Kim, 2018", None, ("b11", "author_year")),
    ("(see e.g. Wei et al. 2023)", None, ("b1", "author_year")),
    ("Nessuno et al., 2023", "b4", (None, None)),
    ("the Vicuna paper", "b0", ("b0", "grobid")),  # senza autore né anno decide GROBID
    ("the Vicuna paper", "b99", (None, None)),
    ("(3)", "b3", (None, None)),  # un'equazione
    # il primo autore è il primo dell'elenco, anche con le iniziali e prima di «et al.»
    ("(Wang, Li, et al., 2020)", "b12", ("b12", "grobid")),
    ("J. Wang and M. Li (2020)", "b13", ("b12", "author_year")),
    ("(Adams, Li, Rossi, Dean, and Xu, 2020)", "b13", (None, None)),
    ("(Devlin et al., 2018)", None, ("b19", "author_year")),
    # l'altro Park potrebbe essere del 2022: lo dice il testo, l'anno non è stato letto
    ("(Park et al., 2022)", "b14", (None, None)),
    ("Park (2012)", "b14", (None, None)),  # un id di arXiv
    ("Park (2015)", "b14", (None, None)),  # delle pagine
    ("Park (2016)", "b14", (None, None)),
    ("See also Wei et al. (2023)", None, ("b1", "author_year")),
    # di un'organizzazione conta tutto il nome
    ("(Meta AI, 2022)", "b16", (None, None)),
    ("(Mistral AI, 2022)", None, ("b17", "author_year")),
    ("(DeepSeek-AI, 2022)", None, (None, None)),
    ("(learnprompting, 2022)", None, ("b18", "author_year")),
])
def test_author_year_markers(marker, target, expected):
    others = [("Kim et al., 2019", "b11")] * 2  # la bibliografia non è numerata
    text = " ".join([marker, *(m for m, _ in others)])
    assert linked(text, (marker, target), *others, entries=AUTHORS)[0] == (marker, *expected)


def test_a_marker_can_cite_more_works():
    marker = "(see Wei et al., 2023; Kim, 2018, 2019; OpenAI 2023)"
    assert linked(marker, (marker, "b4"), entries=AUTHORS) == [
        ("see Wei et al., 2023", "b1", "author_year"), ("Kim, 2018", "b11", "author_year"),
        ("2019", "b11", "author_year"), ("OpenAI 2023", "b4", "grobid")]
    marker = "(Kim, 2018; §3 2019)"  # il secondo non dice di chi è
    assert linked(marker, (marker, None), entries=AUTHORS) == [(marker, "b11", "author_year")]


# ============================================================================
# Documento
# ============================================================================

def test_reading_order_sids_and_pages():
    document = parse(
        div(s("Prima.") + " " + s("Seconda.", page=2), "", s("Terza."), head="Introduction", n="1")
        + div(s("Continua.")) + div(head="Vuota", n="2")
        + '<figure xml:id="f0"><head>Figure 1 :</head><label>1</label><figDesc><div><p>'
          f"{s('Una didascalia.')}</p></div></figDesc></figure>"
        + '<figure type="table"><head>Table II. Risultati per ogni modello</head><label>II</label>'
          "<figDesc/><table><row><cell>cella</cell></row></table></figure>"
        + '<note place="foot">Una nota.</note>',
        abstract=f"<div><p>{s('Riassunto.')}</p></div>",
        annex=div(s("Appendice."), head="More details"))
    assert [(" > ".join(x.path), x.role.value, [[f.text for f in p] for p in x.paragraphs])
            for x in document.sections] == [
        ("Abstract", "abstract", [["Riassunto."]]),
        ("Introduction", "introduction", [["Prima.", "Seconda."], ["Terza."]]),
        ("Introduction", "introduction", [["Continua."]]),
        ("Figure 1", "caption", [["Una didascalia."]]),
        ("Table II", "table", [["Risultati per ogni modello"]]),
        ("More details", "appendix", [["Appendice."]])]
    assert [(f.sid, f.page) for f in document.sentences()] == [
        ("s1", 1), ("s2", 1), ("s3", 2), ("s4", 1), ("s5", 1), ("s6", 1), ("s7", None), ("s8", 1)]
    assert document.parse_quality == "tei"


def test_captions_without_appendices_and_an_appendix_without_title():
    figure = ('<figure xml:id="f0"><head>{}</head><label>1</label><figDesc><div><p>{}</p></div>'
              "</figDesc></figure>")
    body = div(s("Fine."), head="Conclusion", n="5") + figure.format("Figure 1 :", s("Una rete."))
    assert [(x.path, x.role) for x in parse(body, annex=None).sections] == [
        (("Conclusion",), R.CONCLUSION), (("Figure 1",), R.CAPTION)]
    assert [(x.path, x.role) for x in parse(body, annex=div(s("Altro."))).sections] == [
        (("Conclusion",), R.CONCLUSION), (("Figure 1",), R.CAPTION), ((), R.APPENDIX)]


@pytest.mark.parametrize("head,text", [
    ("Figure 1 : Statistics of the data", "Statistics of the data"),
    ("Statistics of the data", "Statistics of the data"),
    ("Illustration of the attack", "Illustration of the attack"),
    ("Fig. S3 | Loss of each model", "Loss of each model"),
    ("Table IV. Loss of each model", "Loss of each model"),
    ("Tables of the best values", "Tables of the best values"),
    ("Table Loss of each model", "Loss of each model"),
    ("7 Figure 14 :", None), ("FPR", None), ("2 : x 3 : y 4", None),
])
def test_the_title_of_a_figure(head, text):
    """Senza l'etichetta ripetuta; i pezzi della figura letti come titolo non sono testo."""
    document = parse(div(s("Testo.")) + f"<figure><head>{head}</head><figDesc/></figure>")
    assert [f.text for f in document.sentences()] == ["Testo.", *([text] if text else [])]


def test_equal_sentences_have_their_own_place():
    document = parse(div(s("Uguale."), s("Uguale.") + "<s/>" + s("Uguale."), "Uguale. Uguale."))
    assert [f.sid for f in document.sentences()] == ["s1", "s2", "s3", "s4", "s5"]


def test_a_callout_is_never_cut_by_the_rules():
    marker = "(Rossi. Preprint)"
    document = parse(div(f"Come detto {ref(marker, 'b0')} prima. Poi."),
                     bibliography=entry("b0", "Rossi", "2020"))
    assert [(f.text, [c.ref_id for c in f.callouts]) for f in document.sentences()] == [
        (f"Come detto {marker} prima.", ["b0"]), ("Poi.", [])]


def test_the_same_tei_gives_the_same_document():
    text = tei(div(s(f"Come {ref('[1]', 'b0')}."), head="Method", n="1"),
               bibliography=entry("b0", "Rossi", "2020")).encode()
    assert parse_tei(text) == parse_tei(text)
    assert parse_tei(text).to_json() == parse_tei(text).to_json()


def test_text_is_whole_and_spaces_are_single():
    document = parse(div(
        s("Un\n  testo <hi>in <b>corsivo</b></hi> , con\tspazi") + "\n" + s("  E altro. "),
        "Senza frasi segnate. Divise qui.",
        s("Segnata a metà.") + " Il resto segue. Ma resta."))
    assert [f.text for f in document.sentences()] == [
        "Un testo in corsivo , con spazi", "E altro.", "Senza frasi segnate.", "Divise qui.",
        "Segnata a metà.", "Il resto segue.", "Ma resta."]


def test_callouts_are_spans_of_their_sentence():
    document = parse(
        div(s(f"Come  dicono {ref(' [1] ', 'b0')} e {ref('[2, 3]')}, forse {ref('')}."),
            f"Poi {ref('[2]', 'b1')} qui. E {ref('[3]', 'b2')} là.",
            s(f"Vedi {ref('[1]', 'b77')} e <ref type='figure' target='#f0'>Fig. 1</ref>.")),
        bibliography="".join(entry(f"b{i}", f"Autore{i}", "2020") for i in range(3)))
    assert [[(f.text[c.start:c.end], c.ref_id, c.link) for c in f.callouts]
            for f in document.sentences()] == [
        [("[1]", "b0", "grobid"), ("2", "b1", "number"), ("3", "b2", "number")],
        [("[2]", "b1", "grobid")], [("[3]", "b2", "grobid")], [("[1]", "b0", "number")]]


def test_references():
    def struct(ref_id, inner, monogr="<imprint/>", raw="", url=""):
        note = f'<note type="raw_reference">{raw}</note>' if raw else ""
        return (f'<biblStruct xml:id="{ref_id}"><analytic>{inner}</analytic><monogr>{monogr}'
                f"</monogr>{url}{note}</biblStruct>")

    author = "<author><persName><forename>{}</forename><surname>{}</surname></persName></author>"
    site = '<ptr target="https://example.org/a"/>'
    document = parse(div(s("Testo.")), bibliography="".join((
        struct("b0", '<title level="a">Un <hi>titolo</hi></title>' + author.format("Xi", "Yu")
               + '<idno type="arXiv">arXiv:2301.00001v2 [cs.CL]</idno>'
                 '<idno type="DOI">10.1000/ABC.1</idno>',
               '<title level="j">Rivista</title><imprint><date when="2023-01-05"/></imprint>',
               "Yu X. Un titolo. 2023."),
        struct("b1", "", '<title level="m">Un libro</title>' + author.format("Li", "Wu")
               + "<imprint><date>circa 1999</date></imprint>"),
        struct("b2", '<title level="a">Pagina</title>', url=site, raw="Pagina."),
        struct("b3", '<title level="a">Preprint</title>', url=site.replace(
            "example.org/a", "arxiv.org/abs/2302.00002")),
        struct("b4", '<title level="a">X</title><idno type="DOI">10.48550/arXiv.2303.00003</idno>'),
        struct("b5", '<title level="a">Y</title><idno type="DOI">non un doi</idno>',
               raw="Y. arXiv preprint arXiv:cs/9901001, 1999."),
        struct("b6", ""),
        struct("b7", "", raw="Data. arXiv, https://example.org/record/1234567, 2020."),
        struct("b8", '<title level="a">Un articolo</title>' + author.format("Bo", "Xu")
               + author.format("Al", "Li"), '<title level="m">Atti di un convegno</title>'
               '<imprint><date when="2021"/></imprint>',
               url='<ptr target="https://doi.org/10.1145/12.34."/>'),
        struct("b9", '<title level="a">Z</title><idno type="arXiv">2304.00004v1</idno>',
               raw="Z. arXiv:cond-mat.str-el/9901001."),
        struct("b10", '<title level="a">V</title>', '<title level="m">Atti</title>', url=site),
        struct("b11", '<title level="a">W</title><idno type="DOI">10.1000/w</idno>', url=site),
        struct("b12", "", raw="arXiv:cond-mat.str-el/9901001."))))
    full, book, page, preprint, doi, old, empty, record, paper, bare, *more = (
        document.references)
    assert full == Reference(
        "b0", "paper", "Un titolo", ("Xi Yu",), "Yu", 2023, "Rivista", "10.1000/abc.1",
        "2301.00001", None, "Yu X. Un titolo. 2023.")
    assert (book.title, book.authors, book.year, book.venue) == ("Un libro", ("Li Wu",), 1999, None)
    assert (page.kind, page.url, page.doi, page.arxiv_id) == (
        "url", "https://example.org/a", None, None)
    assert (preprint.kind, preprint.arxiv_id) == ("paper", "2302.00002")
    assert (doi.doi, doi.arxiv_id) == (None, "2303.00003")
    assert (old.doi, old.arxiv_id) == (None, "cs/9901001")
    assert empty == Reference("b6", "paper")
    assert record.arxiv_id is None
    assert paper == Reference(
        "b8", "paper", "Un articolo", ("Bo Xu", "Al Li"), "Xu", 2021, "Atti di un convegno",
        "10.1145/12.34", None, "https://doi.org/10.1145/12.34.")
    assert bare.arxiv_id == "2304.00004"
    assert [(x.kind, x.arxiv_id) for x in more] == [
        ("paper", None), ("paper", None), ("paper", "cond-mat/9901001")]


def test_author_year_callouts_of_a_document():
    """Due omonimi: di uno GROBID non ha letto l'anno, l'altro è quello che ha scelto."""
    def cited(second_year):
        return [[c.ref_id for c in f.callouts] for f in parse(
            div(s(f"Come {ref('(Liu et al., 2023)', 'b1')}."), s(f"E {ref('Na (2020)')}.")),
            bibliography=entry("b0", "Liu", "2023", raw="Yi Liu and Bo Xu. 2023. A.")
            + entry("b1", "Liu", second_year, raw="Yupei Liu and Bo Geng. 2023. B.")
            + entry("b2", "Na", "2020", raw="[12]")).sentences()]
    assert cited("") == cited("2023") == [[None], ["b2"]]
    assert cited("2022") == [["b0"], ["b2"]]


def test_header_has_no_filters():
    """A16: nomi corti, di aziende o di modelli sono autori come gli altri; il titolo è intero."""
    def author(forenames, surname):
        names = "".join(f"<forename>{name}</forename>" for name in forenames)
        return f"<author><persName>{names}<surname>{surname}</surname></persName></author>"

    header = ("<sourceDesc><biblStruct><analytic>" + author(["Xu"], "") + author(["Meta"], "Li")
              + author(["Ada", "B."], "Claude") + "<author><orgName>Un'azienda</orgName></author>"
              + "</analytic></biblStruct></sourceDesc>")
    document = parse(div(s("Testo.")), title="Un titolo <hi>in</hi>\n due righe", header=header)
    assert document.title == "Un titolo in due righe"
    assert document.authors == ("Xu", "Meta Li", "Ada B. Claude") and document.year is None


@pytest.mark.parametrize("ids, doi, arxiv_id", [
    ('<idno type="arXiv">arXiv:2305.00001v2 [cs.CL] 3 May 2023</idno>', None, "2305.00001"),
    ('<idno type="DOI">10.1145/123.456</idno><idno type="arXiv">2305.00001</idno>',
     "10.1145/123.456", "2305.00001"),
    ('<idno type="DOI">10.48550/arXiv.2305.00001</idno>', None, "2305.00001"),
    ('<idno type="MD5">0123456789ABCDEF</idno>', None, None),
    ("", None, None),
])
def test_the_identifiers_printed_in_the_pdf(ids, doi, arxiv_id):
    header = f"<sourceDesc><biblStruct><analytic/>{ids}</biblStruct></sourceDesc>"
    # Quelli delle opere citate non sono i suoi.
    cited = entry("b0", "Rossi", "2020", inner='<idno type="arXiv">2001.00001</idno>')
    document = parse(div(s("Testo.")), header=header, bibliography=cited)
    assert (document.doi, document.arxiv_id) == (doi, arxiv_id)


@pytest.mark.parametrize("date,year", [
    ('<date type="published" when="2024-05"/>', 2024), ('<date type="published">May 2023</date>',
                                                        2023),
    ('<date type="published" when="May 2022"/>', None), ('<date when="2021"/>', None),
    ('<idno type="DOI">10.1/2019.3</idno>', None),
])
def test_the_year_is_only_the_publication_date(date, year):
    header = f"<publicationStmt>{date}</publicationStmt>"
    assert parse(div(s("Testo nel 2020.")), header=header).year == year


@pytest.mark.parametrize("text", [tei(), tei(div("", head="Titolo")), "<TEI/>"])
def test_a_tei_without_text(text):
    with pytest.raises(NoText):
        parse_tei(text.encode())


def test_xml_entities_are_not_read(tmp_path):
    secret = tmp_path / "segreto"
    secret.write_text("SEGRETO")
    text = tei(div(s("Prima &x; dopo."))).replace(
        "<TEI ", f'<!DOCTYPE TEI [<!ENTITY x SYSTEM "{secret.as_uri()}">]>\n<TEI ', 1)
    assert "SEGRETO" not in parse_tei(text.encode()).to_json()
    with pytest.raises(etree.XMLSyntaxError):
        parse_tei(b"<TEI>troncato")


# ============================================================================
# PyMuPDF
# ============================================================================

def test_fallback_text(tmp_path):
    path = tmp_path / "a.pdf"
    with pymupdf.open() as pdf:
        first = pdf.new_page()
        first.insert_text((50, 50), "Un titolo lungo")
        first.insert_text((50, 150), ["Una frase spez-", "zata a fine riga. Seconda frase."])
        pdf.new_page().insert_text((50, 50), "Altra pagina.")
        pdf.save(path)
    document = parse_pdf(path)
    assert (document.title, document.parse_quality) == ("Un titolo lungo", "fallback")
    assert document.references == () and document.authors == () and document.year is None
    (section,) = document.sections
    assert section.path == () and section.role is R.OTHER
    assert [[(f.sid, f.text, f.page) for f in p] for p in section.paragraphs] == [
        [("s1", "Un titolo lungo", 1)],
        [("s2", "Una frase spezzata a fine riga.", 1), ("s3", "Seconda frase.", 1)],
        [("s4", "Altra pagina.", 2)]]


@pytest.mark.parametrize("content", [
    b"", b"non un pdf", b"<html><body><p>Pagina non trovata.</p></body></html>", "vuoto",
    "cifrato"])
def test_fallback_without_text(tmp_path, content):
    path = tmp_path / "a.pdf"
    if isinstance(content, str):
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            if content == "cifrato":
                page.insert_text((50, 50), "Un testo.")
                pdf.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y")
            else:
                pdf.save(path)
    else:
        path.write_bytes(content)
    with pytest.raises(NoText):
        parse_pdf(path)
