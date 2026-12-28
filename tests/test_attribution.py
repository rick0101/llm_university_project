"""Di chi parla ogni frase: nomi delle opere citate e ruoli, su documenti inventati."""

import re

import pytest

from paperhunter import config as cfg
from paperhunter.attribution import aliases
from paperhunter.attribution.aliases import Mark
from paperhunter.attribution.roles import annotate, pools_studies
from paperhunter.catalog.store import Catalog
from paperhunter.indexing import vector_index
from paperhunter.ingestion import passages
from paperhunter.ingestion.tei_parser import parse_tei
from paperhunter.models import PassagePayloadV4, ResolutionLevel, SentenceRole
from paperhunter.resolve import identity
from paperhunter.resolve.records import Record
from tests import tei_fakes
from tests.test_index import index, model  # noqa: F401
from tests.test_ingest import Reply, corpus, grobid  # noqa: F401

DOC = "ab" * 32
SURNAMES = ("Rossi", "Bianchi", "Verdi", "Neri", "Russo", "Gallo")


def sentence(text: str) -> str:
    """``[2]`` è un richiamo alla voce b2, ``[?]`` uno che GROBID non ha collegato."""
    return tei_fakes.s(re.sub(r"\[(\d|\?)\]", lambda found: tei_fakes.ref(
        found[0], f"b{found[1]}" if found[1] != "?" else ""), text))


def tei(*sections: tuple, title: str = "Un titolo", abstract: str = "") -> str:
    """Sezioni come (titolo, paragrafo, …); un paragrafo è una lista di frasi."""
    return tei_fakes.tei(
        "".join(tei_fakes.div(*("".join(map(sentence, paragraph)) for paragraph in paragraphs),
                              head=head) for head, *paragraphs in sections),
        title=title, abstract=abstract,
        bibliography="".join(tei_fakes.entry(f"b{n}", surname, str(2015 + n))
                             for n, surname in enumerate(SURNAMES)))


def annotated(*sections: tuple, work_of={}, **options) -> list[PassagePayloadV4]:
    document = parse_tei(tei(*sections, **options).encode())
    marks = {sentence.sid: [Mark(c.start, c.end, c.ref_id) for c in sentence.callouts]
             for sentence in document.sentences()}
    return annotate(passages.build(document, DOC), marks, work_of, document.title)


def roles(*sections: tuple, **options) -> list[str]:
    return [passage.sent_attr[sid].value for passage in annotated(*sections, **options)
            for sid in passage.sids]


# ============================================================================
# I nomi
# ============================================================================

def marked(*texts: str) -> list[tuple[str, list[Mark]]]:
    """Come in ``sentence``: ``[2]`` è la voce b2, ``[?]`` un richiamo senza voce."""
    return [(text, [
        Mark(found.start(), found.end(), f"b{found[1]}" if found[1] != "?" else None)
        for found in re.finditer(r"\[(\d|\?)\]", text)]) for text in texts]


def named(*texts: str, own=None, work_of={}) -> dict[str, str]:
    return aliases.find(marked(*texts), own, work_of)


@pytest.mark.parametrize("text, name", [
    ("We test GCG [1] here", "GCG"),
    ("Greedy Coordinate Gradient (GCG) [1]", "GCG"),
    ("the HarmBench dataset [1]", "HarmBench"),
    ("on Do-Not-Answer [1].", "Do-Not-Answer"),
    ("Rossi et al. [1] propose GCG, an attack", "GCG"),
    ("Later, [1] introduced AutoDAN.", "AutoDAN"),
    ("[1] propose a defense against GCG", None),
    ("[1] introduce the GCG attack", "GCG"),
    ("[1] propose the Greedy Coordinate Gradient (GCG) attack", "GCG"),
    ("[1] propose GCG to find suffixes", "GCG"), ("[1] develop GCG variants with momentum", None),
    ("filters are defenses against GCG [1]", None), ("a variant of the GCG [1]", None),
    ("we evaluate on HarmBench [1]", "HarmBench"),
    ("the Attack Success Rate (ASR) [1]", None), ("RLHF [1]", None), ("an NVIDIA GPU [1]", None),
    ("[1] introduces GCG-style prompts", None), ("the GCG-based attack [1]", None),
    ("GCG is an attack [1]", None),
    ("GPT-4 [1]", None), ("PaLM2 [1]", None), ("ChatGPT [1]", None), ("LLaMA [1]", None),
    ("LLMs [1]", None), ("SoK [1]", None), ("Rossi [1]", None),
    ("the attack success rate (ASR) [1]", None),
    ("GANs exist, and a GAN [1]", None),
    ("GCG [1] [2]", None), ("GCG [1], [2]", None), ("GCG [2]–[1]", None), ("GCG [1][?]", None),
    ("GCG [?]", None),
    # Parole di altri mestieri, formule chimiche; in maiuscolo può essere una sigla.
    ("genomic DNA [1]", None), ("an MRI [1]", None), ("the ZnO [1] layer", None),
    ("NaOH [1]", None), ("COCO [1]", "COCO"), ("the disease (COPD) [1]", None),
])
def test_the_name_beside_a_reference(text, name):
    assert named(text) == ({name: "b1"} if name else {})


def test_a_range_of_references_is_not_one_work():
    assert aliases.find([("GCG [1-3]", [Mark(4, 9, f"b{n}") for n in (1, 2, 3)])]) == {}


def test_each_name_of_a_list_has_its_own_work():
    assert named("such as GCG [1], PAIR [2], and TAP [3]") == {"GCG": "b1", "PAIR": "b2",
                                                               "TAP": "b3"}


def test_a_name_of_two_works_belongs_to_neither():
    texts = ("AutoDAN [1] and later", "AutoDAN [1] again", "the other AutoDAN [2]")
    assert named(*texts) == {}
    assert named(*texts, work_of={"b1": "arxiv:1", "b2": "arxiv:2"}) == {}
    assert named(*texts, work_of={"b1": "arxiv:1", "b2": "arxiv:1"}) == {"AutoDAN": "b1"}


def test_the_name_of_an_attack_is_not_that_of_its_defense():
    """«GCG» accanto a [1] e «against GCG [3]»: la 3 è la difesa, e GCG resta della 1."""
    assert named("[1] propose the Greedy Coordinate Gradient (GCG) attack.",
                 "Filters are effective defenses against GCG [3].") == {"GCG": "b1"}


def test_a_word_already_in_use_is_not_the_name_of_a_work():
    """«PTAA» usata tre volte prima di avere accanto un richiamo è una parola del mestiere, e così
    un luogo; il sommario, dove nessuno cita, non conta."""
    bare = "PTAA is a layer.", "On PTAA the cell lasts.", "PTAA is thin."
    assert named("Cells degrade [2].", *bare, "Films of PTAA [1] are thin.") == {}
    assert named(*bare, "Cells degrade [2].", "Films of PTAA [1] are thin.") == {"PTAA": "b1"}
    assert named("Cells degrade [2].", *bare[:2], "Films of PTAA [1].") == {"PTAA": "b1"}
    assert named("Cells degrade [2].", *(one.replace("PTAA", "HarmBench") for one in bare),
                 "On HarmBench [1].") == {"HarmBench": "b1"}
    places = "In Kenya it rains.", "Kenya is large.", "Rains fall on Kenya."
    assert aliases.others(marked("Rain falls [2].", *places, "It rains in Kenya [1].")) == set()
    assert aliases.others(marked("Rain falls [2].", "It rains in Kenya [1].", *places)) == {"Kenya"}


def test_the_documents_own_name_is_never_someone_elses():
    assert named("AutoDAN [1]", own="AutoDAN") == {}


def test_the_names_of_others():
    """Nomi altrui, anche di opere che non si sa quali siano; non i modelli che si provano, i
    concetti, le parole comuni a inizio frase o il nome del documento."""
    found = aliases.others(marked(
        "Crescendo [1] and Llama Guard [?].", "Attacks [2] exist, and attacks grow.", "RLHF [3]",
        "Vicuna [4] and GPT-4 [5].", "AutoDAN [1]"), own="AutoDAN")
    assert found == {"Crescendo", "Llama Guard"}


def test_homonyms_stay_apart():
    """I due AutoDAN (2310.04451 e 2310.15140): ogni documento parla di quello che cita."""
    first, second = (annotated(("Introduction", [
        f"There is AutoDAN [{ref}].", "AutoDAN is fast."]), work_of={
        "b1": "arxiv:2310.04451", "b2": "arxiv:2310.15140"}) for ref in (1, 2))
    assert [[callout.work_id for callout in found[0].callouts] for found in (first, second)] == [
        ["arxiv:2310.04451"] * 2, ["arxiv:2310.15140"] * 2]


# ============================================================================
# I ruoli
# ============================================================================

@pytest.mark.parametrize("head, texts, expected", [
    # Cita e basta; parla di sé; tutte e due; nessun segnale.
    ("Method", ["GCG [1] optimizes a suffix."], ["REPORTED"]),
    ("Related Work", ["We introduce a new attack."], ["OWN"]),
    ("Introduction", ["In this paper a defense is studied."], ["OWN"]),
    ("Introduction", ["The present work has a goal."], ["OWN"]),
    ("Experiments", ["We evaluate GCG [1]."], ["MIXED"]),
    ("Method", ["We minimize a loss.", "The loss is new."], ["OWN", "OWN"]),
    ("Method", ["The loss is minimized."], ["BACKGROUND"]),  # chi parla non si sa
    ("Results", ["Table 2 shows the results.", "The rate is 90%."], ["OWN", "OWN"]),
    ("Introduction", ["Models are vulnerable."], ["BACKGROUND"]),
    ("Preliminaries", ["Models are vulnerable."], ["BACKGROUND"]),
    ("Something Else", ["Models are vulnerable."], ["BACKGROUND"]),
    # Un richiamo senza voce o senza segni resta un richiamo.
    ("Method", ["An attack optimizes a suffix [?]."], ["REPORTED"]),
    ("Method", ["Rossi et al. optimize a suffix."], ["REPORTED"]),
    # Il nome vale come il richiamo, ma dove parlano gli autori il risultato è anche loro.
    ("Related Work", ["GCG [1] is slow.", "Many tools use GCG today."], ["REPORTED"] * 2),
    ("Results", ["GCG [1] is slow.", "On Vicuna, GCG reaches 45%."], ["REPORTED", "MIXED"]),
    # Dopo una frase su altri, quella che la riprende parla di loro; le altre non si sa.
    ("Method", ["GCG [1] optimizes a suffix.", "They use gradients.", "The suffix is short.",
                "It is unreadable.", "We change this.", "The loss is new."],
     ["REPORTED", "REPORTED", "BACKGROUND", "REPORTED", "OWN", "OWN"]),
    ("Related Work", ["GCG [1] optimizes a suffix.", "This work instead trains our model."],
     ["REPORTED", "MIXED"]),
    ("Method", ["We test it.", "They use gradients.", "The use of oil is bad."], ["OWN"] * 3),
    # Dopo una frase anche su altri, «it» può essere la cosa di altri.
    ("Experiments", ["We use the AdvBench dataset [1].", "It contains 520 behaviors.",
                     "The dataset was built by hand.", "We sample 50 of them.", "All are short."],
     ["MIXED", "BACKGROUND", "BACKGROUND", "OWN", "OWN"]),
    # «This work» e «the proposed» possono essere quelli di altri.
    ("Related Work", ["Rossi et al. [1] study models.", "In this work, the authors propose GAs."],
     ["REPORTED", "BACKGROUND"]),
    ("Related Work", ["In [1], a detector is presented.", "The proposed method reaches 95%."],
     ["REPORTED", "BACKGROUND"]),
    ("Introduction", ["In this work, the authors propose GAs."], ["BACKGROUND"]),
    ("Method", ["The proposed method has two steps."], ["OWN"]),
    ("Introduction", ['The page reads "we propose a defense".', "It is short."],
     ["BACKGROUND"] * 2),
    # Gli altri, senza dire chi.
    ("Discussion", ["We discuss the limits.", "Previous studies have shown that training fails.",
                    "It is slow."], ["OWN", "BACKGROUND", "BACKGROUND"]),
    ("Results", ["We test it.", "Existing attacks need gradients."], ["OWN", "BACKGROUND"]),
    ("Results", ["We test it.", "The authors report a rate of 88%."], ["OWN", "BACKGROUND"]),
    ("Results", ["We test it.", "Rossi et. al. optimize a suffix."], ["OWN", "REPORTED"]),
    ("Results", ["Unlike prior work, we train a model."], ["OWN"]),
    # Un nome altrui che non si sa di quale opera sia.
    ("Results", ["Crescendo [1] is an attack.", "We test it.", "Crescendo escalates.",
                 "In all the cases it stops.", "We test Vicuna [2].", "We stop.",
                 "Vicuna refuses."],
     ["REPORTED", "OWN", "BACKGROUND", "BACKGROUND", "MIXED", "OWN", "OWN"]),
    ("Results", ["Llama Guard [1] and Llama are models.", "We stop.", "Llama Guard refuses.",
                 "We stop.", "Llama refuses."],
     ["REPORTED", "OWN", "BACKGROUND", "OWN", "OWN"]),
    # Sezioni che parlano di altri.
    ("Existing Methods", ["We list them.", "White-box methods use gradients."],
     ["OWN", "BACKGROUND"]),
    ("Introduction", ["The US and the EU regulate models.", "It gives us a goal."],
     ["BACKGROUND", "OWN"]),
    ("Baselines", ["We list them.", "The filter is old."], ["OWN", "BACKGROUND"]),
    ("Baseline methods", ["We list them.", "The filter is old."], ["OWN", "BACKGROUND"]),
    ("Baseline characteristics", ["We list the patients.", "All are adults."],
     ["OWN", "BACKGROUND"]),
    # Al passato, dove gli autori dicono ciò che hanno fatto, è cosa loro; il resto non lo diventa.
    ("Method", ["Films are thin.", "The films were heated.", "Heat is a stress."],
     ["BACKGROUND", "OWN", "BACKGROUND"]),
    ("Results", ["Mortality fell to 3%."], ["OWN"]),
    ("Introduction", ["The films were heated."], ["BACKGROUND"]),
    ("Conclusion", ["The films were heated."], ["BACKGROUND"]),
    ("Appendix", ["The films were heated."], ["BACKGROUND"]),
    ("Results", ["GCG [1] is slow.", "The suffix was short."], ["REPORTED", "BACKGROUND"]),
    ("Results", ['The answer was "we refuse".'], ["OWN"]),
    # Gli altri, in altri campi.
    ("Results", ["We test it.", "Existing drugs reach 40%."], ["OWN", "BACKGROUND"]),
    ("Results", ["We test it.", "However, previously reported cells last less."],
     ["OWN", "BACKGROUND"]),
    ("Results", ["We test it.", "It has been shown that water is a stress."],
     ["OWN", "BACKGROUND"]),
    ("Results", ["The planet was first described in 1995."], ["BACKGROUND"]),
    ("Results", ["The films were first heated."], ["OWN"]),
    ("Results", ["We test it.", "Rossi and colleagues heat the films."], ["OWN", "REPORTED"]),
    # «The present trial» e lo scopo di «this trial» sono di chi scrive, anche dopo gli altri.
    ("Introduction", ["Rossi et al. [1] study cells.", "The aim of this pilot trial is to go on."],
     ["REPORTED", "OWN"]),
    ("Introduction", ["Rossi et al. [1] study cells.", "The present randomized trial goes on."],
     ["REPORTED", "OWN"]),
    ("Introduction", ["This systematic review looks at cells."], ["OWN"]),
    ("Introduction", ["This line of work looks at cells."], ["BACKGROUND"]),
])
def test_the_role_of_a_sentence(head, texts, expected):
    assert roles((head, texts)) == expected


@pytest.mark.parametrize("text, own", [
    ("I argue that cells degrade.", True), ("Then I describe the cells.", True),
    ("Here, I show it.", True), ("What my method does is simple.", True),
    ("Patients with type I diabetes are adults.", False), ("Phase I trials are short.", False),
    ("Levels II and I are high.", False)])
def test_who_writes_alone_says_i(text, own):
    """Se gli autori sono più d'uno, «I» può essere di chi hanno intervistato."""
    document = parse_tei(tei(("Introduction", [text])).encode())
    found = passages.build(document, DOC)
    assert [annotate(found, {}, {}, "Un titolo", alone=alone)[0].sent_attr["s1"]
            for alone in (True, False)] == [
        SentenceRole.OWN if own else SentenceRole.BACKGROUND, SentenceRole.BACKGROUND]


def test_a_new_paragraph_starts_afresh():
    assert roles(("Method", ["GCG [1] optimizes a suffix."], ["This is minimized."])) == [
        "REPORTED", "BACKGROUND"]
    assert roles(("Method", ["We test it."], ["This is minimized."])) == ["OWN", "BACKGROUND"]


def test_after_a_formula_the_paragraph_goes_on():
    assert roles(("Method", ["We minimize the loss"], ["where the target is an answer."])) == [
        "OWN", "OWN"]
    assert roles(("Method", ["GCG [1] minimizes the loss"], ["where the target is an answer."],
                  ["This is minimized."])) == ["REPORTED", "BACKGROUND", "BACKGROUND"]


def test_a_survey_describes_the_work_of_others():
    section = ("Attack Methods", ["We list the attacks.", "White-box methods use gradients."])
    assert roles(section, title="A Survey of Attacks") == ["OWN", "BACKGROUND"]
    assert roles(section, title="A Fast Attack") == ["OWN", "OWN"]
    assert roles(section, title="A cross-sectional survey of nurses") == ["OWN", "OWN"]


def test_a_text_that_mostly_cites_is_a_survey_too():
    """Anche se il titolo non lo dice; ma non se è corto, o se cita solo ogni tanto."""
    def last(cites: int, others: int) -> str:
        paragraphs = [["We list them.", "The cell is new."]]
        return roles(("Results", ["GCG [1] is slow."] * cites, *[["Cells are thin."]] * others,
                      *paragraphs), title="Recent advances in cells")[-1]
    assert last(30, 30) == "BACKGROUND"
    assert last(15, 45) == last(20, 20) == "OWN"


def test_who_gathers_the_studies_has_results_too():
    """Ciò che si vede mettendoli insieme è di chi l'ha fatto; ciò che dice uno di loro, no."""
    section = ("Results", ["We pooled ten trials.", "The effect is small.",
                           "One small trial was stopped early.", "The cause is unknown."],
               ["Pain fell by 12 points.", "GCG [1] was the largest.", "It had 90 patients."])
    whose = ["OWN", "OWN", "BACKGROUND", "BACKGROUND", "OWN", "REPORTED", "REPORTED"]
    for title in ("Yoga: a systematic review", "A Scoping Literature Review of Yoga",
                  "Yoga for pain: an umbrella review", "A meta-analysis of yoga"):
        assert roles(section, title=title) == whose
    none = ["OWN", *(role.replace("OWN", "BACKGROUND") for role in whose[1:])]
    assert roles(section, title="A review of yoga") == none
    # Di chi non lo dice nel titolo lo dicono le sezioni, se almeno due sono di chi fa così.
    steps = [(name, ["Pain lasts."]) for name in ("Search strategy", "Risk of bias assessment")]
    assert roles(*steps, section, title="A review of yoga")[2:] == whose
    assert roles(steps[0], section, title="A review of yoga")[1:] == none


@pytest.mark.parametrize("text, own", [
    ("Pain fell by 12 points.", True), ("The mean study duration was 12 weeks.", True),
    ("The quality of each study was assessed.", True), ("In March 2020 the search was run.", True),
    ("In a large, multicentre, randomised trial, mortality was 12%.", False),
    ("The study by Brown was stopped early.", False), ("The SPRINT study showed harm.", False),
    ("In Smith 2010, patients were given morphine.", False), ("One cohort did better.", False)])
def test_one_of_the_studies_that_a_review_gathers(text, own):
    title = "Yoga for pain: a systematic review"
    assert roles(("Results", [text]), title=title) == ["OWN" if own else "BACKGROUND"]


def test_the_tables_of_who_gathers_studies_are_of_who_made_them():
    said = ("Characteristics of the studies in our review.", "Forty women were given yoga.")
    table = ('<figure type="table"><head>Table 1</head><label>1</label><figDesc><div><p>'
             f'{"".join(map(sentence, said))}</p></div></figDesc></figure>')
    for title, whose in (("Yoga for pain: a systematic review", ["OWN", "BACKGROUND"]),
                         ("Yoga for pain", ["OWN", "OWN"])):
        document = parse_tei(tei(("Results", ["Pain fell."]), title=title).replace(
            "</body>", f"{table}</body>").encode())
        [found] = [one for one in annotate(passages.build(document, DOC), {}, {}, title)
                   if one.section_role.value == "table"]
        assert [found.sent_attr[sid].value for sid in found.sids][-2:] == whose


@pytest.mark.parametrize("title, pools", [
    ("Yoga: a meta-analytic review", True), ("Results of a systematic review of yoga", True),
    ("Bias in meta-analysis: a scoping review", True),
    ("Which lamp is best? A network meta-analysis", True),
    ("Bias in meta-analysis detected by a test", False), ("Software for meta-analysis", False),
    ("Automating evidence synthesis with models", False), ("A systematic chart review", False),
    ("Meta-analytic reinforcement learning", False),
    ("A plan for a systematic review and meta-analysis", False)])
def test_who_gathers_studies_says_it_of_itself(title, pools):
    assert pools_studies(title) is pools


def test_an_abstract_of_a_review_is_its_own():
    """«This trial», in un sommario, è chi scrive anche se il titolo parla di una rassegna; «one
    trial» no."""
    texts = "This trial has two arms.", "One small trial halved pain."
    abstract = f"<p>{''.join(map(sentence, texts))}</p>"
    assert roles(("Method", ["The loss is small."]), abstract=abstract,
                 title="A systematic review and a trial of yoga")[:2] == ["OWN", "BACKGROUND"]


def test_the_abstract_is_about_the_authors_once_they_speak():
    texts = "Models are vulnerable.", "We propose a defense.", "It stops 90% of the attacks."
    abstract = f"<p>{''.join(map(sentence, texts))}</p>"
    assert roles(("Method", ["The loss is minimized."]), abstract=abstract) == [
        "BACKGROUND", "OWN", "OWN", "BACKGROUND"]


def test_an_abstract_is_about_its_paper():
    """Anche dopo una frase su ciò che si sapeva già, e se gli autori si chiamano «the authors»."""
    texts = ("Previous studies have shown that films degrade.", "This trial compares two of them.",
             "Films are thin.", "The authors heat them.", "The first was stable.",
             "These results suggest a cause.", "Water has been studied.")
    abstract = f"<p>{''.join(map(sentence, texts))}</p>"
    assert roles(("Method", ["The loss is minimized."]), abstract=abstract)[:-1] == [
        "BACKGROUND", "OWN", "OWN", "OWN", "OWN", "OWN", "BACKGROUND"]


@pytest.mark.parametrize("texts, expected", [
    # Dai metodi in poi è ciò che gli autori hanno fatto e visto, anche al presente.
    (["Background: Pain is common.", "It is costly.", "Methods: Thirty adults took part.",
      "Groups of ten.", "Results: Pain falls by 3 points.", "No harm.",
      "Conclusion: Exercise helps a little."],
     "BACKGROUND BACKGROUND OWN OWN OWN OWN OWN"),
    (["OBJECTIVE To compare two plans.", "Pain is common.", "DESIGN, SETTING AND PARTICIPANTS "
      "Thirty adults.", "MAIN OUTCOMES AND MEASURES Pain at 12 weeks.", "MEANING Both plans work."],
     "OWN OWN OWN OWN OWN"),
    # Una parola del testo non è il nome di una parte, neanche con la maiuscola o un trattino.
    (["Methods of care differ.", "Results are mixed.", "Conclusions vary."],
     "BACKGROUND BACKGROUND BACKGROUND"),
    (["Exposure-based therapy helps.", "Dropout is high."], "BACKGROUND BACKGROUND"),
    (["Design Thinking is a method.", "It is new."], "BACKGROUND BACKGROUND"),
    (["RESULTS Pain falls.", "It is safe."], "OWN OWN"),
    (["Results Pain falls.", "It is safe.", "Conclusions-Yoga helps."], "OWN OWN OWN"),
    # Chi parla d'altri lo fa anche lì; e dopo una conclusione può cominciare l'introduzione.
    (["Results: Pain falls.", "Previous trials disagree.", "Conclusion: It helps.",
      *["Pain is common."] * 7], "OWN BACKGROUND OWN OWN OWN OWN OWN OWN BACKGROUND BACKGROUND"),
    (["Conclusion: It helps.", "\n", "Pain is common."], "OWN BACKGROUND"),
    (["Conclusion: It helps.", "Pain [1] is common.", "It lasts.", "Care is dear."],
     "OWN REPORTED REPORTED BACKGROUND")])
def test_an_abstract_in_parts(texts, expected):
    abstract = f"<p>{''.join(map(sentence, texts))}</p>".replace(sentence("\n"), "</p><p>")
    assert roles(("Method", ["The loss is minimized."]), abstract=abstract)[:-1] == expected.split()


def test_what_was_done_long_ago_does_not_make_the_rest_of_an_abstract_its_own():
    """Fuori da una parte che lo dice, un passato vale per la sua frase."""
    texts = "Penicillin was a turning point.", "Resistance is now a threat.", "We screen compounds."
    abstract = f"<p>{''.join(map(sentence, texts))}</p>"
    assert roles(("Method", ["The loss is minimized."]), abstract=abstract)[:-1] == [
        "OWN", "BACKGROUND", "OWN"]


def test_the_name_of_the_work_speaks_for_the_authors():
    section = ("Introduction", ["AutoDAN is fast.", "AutoDAN [1] has the same name."])
    assert roles(section, title="AutoDAN: a fast attack") == ["OWN", "MIXED"]
    assert roles(section) == ["REPORTED", "REPORTED"]


def test_between_two_passages_the_paragraph_may_go_on(monkeypatch):
    monkeypatch.setattr(cfg.settings.passages, "max_tokens", 12)
    texts = ["GCG [1] optimizes a suffix with many steps.", "They use the gradients of the model."]
    found = annotated(("Method", texts))
    assert len(found) == 2 and found[1].sent_attr == {"s2": SentenceRole.REPORTED}
    # In un'altra sezione no.
    assert roles(("Method", texts[:1]), ("Results", texts[1:])) == ["REPORTED", "BACKGROUND"]
    # Chi era sicuro prima non lo è più: può essere cominciato un altro paragrafo.
    texts = ["We optimize a suffix with many steps and few seeds.", "The model has many layers."]
    assert roles(("Method", texts)) == ["OWN", "BACKGROUND"]


# ============================================================================
# I passaggi
# ============================================================================

def test_a_passage_says_whose_work_it_is_about():
    sections = ("Results", ["We run GCG [1] and PAIR [2].", "GCG reaches 45%.",
                            "The loss is low.", "PAIR beats GCG and GCG [1]."])
    (found,) = annotated(sections, work_of={"b1": "arxiv:2307.15043", "b3": "arxiv:1"})
    assert [(found.text[c.start:c.end], c.sid, c.ref_local_id, c.work_id)
            for c in found.callouts] == [
        ("[1]", "s1", "b1", "arxiv:2307.15043"), ("[2]", "s1", "b2", None),
        ("GCG", "s2", "b1", "arxiv:2307.15043"), ("PAIR", "s4", "b2", None),
        ("[1]", "s4", "b1", "arxiv:2307.15043")]
    assert found.cited_work_ids == ["arxiv:2307.15043"]
    assert found.has_reported and found.own_ratio == 0
    assert annotated(("Results", ["We run it.", "It ends.", "GCG [1]."]))[0].own_ratio == 2 / 3
    assert PassagePayloadV4.from_dict(found.to_dict()) == found
    assert not annotated(("Results", ["The loss is low."]))[0].has_reported
    assert annotated(("Results", ["We run GCG [1]."]))[0].has_reported


def test_longer_names_are_other_names():
    (found,) = annotated(("Results", [
        "We run GCG [1].",
        "GCG-T, GCG\u2011T, GCG–T, GCG++, GCG*, I-GCG, GCG-based and GCG 2 differ from GCG."]))
    assert [found.text[c.start:c.end + 1] for c in found.callouts] == ["[1].", "GCG."]


# ============================================================================
# Nell'indice
# ============================================================================

def test_the_index_follows_who_is_recognized_without_paying_again(index):  # noqa: F811
    doc_id = index.pdf("a")
    index.grobid.answers["a"] = Reply(200, tei(
        ("Introduction", ["GCG [1] optimizes a suffix.", "We study GCG.", "We run PAIR [2].",
                          "The other PAIR [3] is old.", "Models like PAIR. " * 80])))
    index.ingest()
    assert index() == 0
    index.model.paid()
    (before,) = index.points().values()
    assert before.payload["sent_attr"] == {
        "s1": "REPORTED", "s2": "MIXED", "s3": "MIXED", "s4": "REPORTED", "s5": "BACKGROUND"}
    assert before.payload["cited_work_ids"] == []

    record = Record("arxiv", "2026-01-01", "2307.15043", "Un lavoro di Bianchi", ("Ada Bianchi",),
                    2016, None, "preprint", arxiv_id="2307.15043", published="2016-01-01")
    with Catalog(cfg.settings.catalog.path) as catalog, catalog.transaction():
        catalog.log_resolution(source="resolve", level=ResolutionLevel.ESATTO,
                               work_id="arxiv:2307.15043")
        identity.put(catalog, "arxiv:2307.15043", (record,), "1")
        catalog._execute("UPDATE refs SET work_id = 'arxiv:2307.15043' WHERE doc_id = ? "
                         "AND ref_id = 'b1'", (doc_id,))
    assert index() == 0
    assert index.model.paid() == 0
    (after,) = index.points().values()
    assert after.payload["cited_work_ids"] == ["arxiv:2307.15043"]
    assert [callout["work_id"] for callout in after.payload["callouts"]] == [
        "arxiv:2307.15043", "arxiv:2307.15043", None, None]
    assert after.payload["embed_sha"] == before.payload["embed_sha"]
    assert after.vector[vector_index.DENSE] == before.vector[vector_index.DENSE]
