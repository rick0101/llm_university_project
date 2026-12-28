"""Il contesto di una sottosezione, e che fine fa ogni paper dell'outline."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest

from paperhunter import config as cfg
from paperhunter import main, runs
from paperhunter.agents import assembler_agent, context, critic_agent, draft, evidence
from paperhunter.agents import survey as survey_of
from paperhunter.agents.state import SectionDraft, SectionOutline
from paperhunter.cards import builder, view
from paperhunter.catalog import acquisition
from paperhunter.catalog.store import Catalog
from paperhunter.errors import InfraError
from paperhunter.indexing import vector_index
from paperhunter.indexing.retrieval_service import Retrieval
from paperhunter.models import Card, ContextPack, Outline
from paperhunter.runs.checkpoints import runs_base
from paperhunter.utils.token_counter import estimate_tokens
from tests import index_fakes
from tests.index_fakes import build, passage, sha
from tests.test_corpus_map import card as plain_card
from tests.test_evidence import carded, known, paper, recognized, release
from tests.test_index import Index, index, model  # noqa: F401
from tests.test_ingest import corpus, grobid  # noqa: F401
from tests.writing_fakes import Llm, everywhere


def work(number: int) -> str:
    return f"arxiv:2001.{number:05}"


def key(number: int) -> str:
    return f"Rossi_{2020 + number}_P{number}"


def unit(mine, others=(), **fields) -> SectionOutline:
    """La sottosezione coi paper ``P<n>`` di quei numeri: i suoi e quelli da richiamare."""
    return SectionOutline(**{"key": "s1_1", "title": "q", "parent_key": "s1",
                             "papers": list(map(work, mine)), "also": list(map(work, others))}
                          | fields)


@pytest.fixture
def library(monkeypatch, tmp_path, model):  # noqa: F811
    """``library(passaggi, schede)``: un indice vero, coi paper ``P<n>`` citabili; una scheda, se
    non c'è, è quella di ``test_corpus_map``. Le domande non si pagano."""
    opened = []

    def make(passages, cards=(), vectors={}) -> evidence.Evidence:
        build(monkeypatch, tmp_path, passages, {"q.": [1.0] + [0] * 7} | dict(vectors))
        names = dict.fromkeys(found.doc_id for found in passages)
        numbers = [n for n in range(100) if sha(f"P{n}") in names]
        for number in numbers:
            known(f"P{number}", number, key(number))
        of = {work(number): plain_card(number) for number in numbers} | dict(cards)

        def get_cards(self, work_ids, mode="compact"):
            found = []
            for work_id in work_ids:
                data = of[work_id].to_dict()
                data["identity"]["doc_id"] = sha(f"P{int(work_id[-5:])}")
                found.append(Card.from_dict(data))
            return [view.compact(card) for card in found] if mode == "compact" else found

        monkeypatch.setattr(Retrieval, "get_cards", get_cards)
        monkeypatch.setattr(vector_index, "require_current", lambda catalog: None)
        monkeypatch.setattr(evidence, "_require_bibliography", lambda catalog: None)
        opened.append(evidence.opened())
        return opened[-1].__enter__()

    yield make
    for manager in opened:
        manager.__exit__(None, None, None)


def shown(found: evidence.Evidence, asked: SectionOutline) -> context.Context:
    found.prepare([asked])
    return found.for_unit(asked)


def sentences(paper: int, order: int, *said: tuple[str, str], **fields):
    """Un passaggio dalle sue frasi, ognuna col suo ruolo."""
    text = " ".join(sentence for _, sentence in said)
    sids = [f"s{100 * order + n}" for n in range(1, len(said) + 1)]
    spans, start = [], 0
    for _, sentence in said:
        spans.append({"start": start, "end": start + len(sentence)})
        start += len(sentence) + 1
    return passage(f"P{paper}", order, text, sids=sids, sent_spans=spans,
                   sent_attr={sid: role for sid, (role, _) in zip(sids, said)}, **fields)


# ============================================================================
# Il testo
# ============================================================================

def test_what_the_writer_reads(library):
    found = library([
        sentences(1, 0, ("OWN", "We propose a filter."), ("OWN", "It is\nfast."),
                  ("REPORTED", "Zou et al. attack models."), ("BACKGROUND", "Models are used.")),
        sentences(1, 1, ("MIXED", "GCG fails on our filter."), section_path=["4 Results", "Main"],
                  section_role="results"),
        sentences(2, 0, ("OWN", "We measure."), section_path=[])])
    pack, text, sources, _ = shown(found, unit([1], [2]))
    first, second = passage("P1", 0).chunk_id, passage("P1", 1).chunk_id
    card = view.text(view.compact(plain_card(1)), {})
    assert text == f"""{context._FORMAT}

=== P1 ASSIGNED ===
P1. Ada Rossi, 2021
Card:
{card}
--- Method ---
s1 O: We propose a filter.
s2 O: It is fast.
s3 R: Zou et al. attack models.
s4 -: Models are used.
--- 4 Results > Main ---
s101 M: GCG fails on our filter.

=== P2 RELATED ===
P2. Ada Rossi, 2022
Card:
{card}
--- method ---
s1 O: We measure.
"""
    assert [(n, one.key, one.doc_id, one.authors, one.years) for n, one in sources.items()] == [
        (n, key(n), sha(f"P{n}"), ["Ada Rossi"], {2020 + n}) for n in (1, 2)]
    assert sources[1].said == {"s1": ("O", "We propose a filter."), "s2": ("O", "It is fast."),
                               "s3": ("R", "Zou et al. attack models."),
                               "s4": ("-", "Models are used."),
                               "s101": ("M", "GCG fails on our filter.")}
    assert [(block.work_id, block.key, block.priority) for block in pack.blocks] == [
        (work(1), key(1), "primary"), (work(2), key(2), "secondary")]
    said = pack.blocks[0].units
    assert [(one.sid, one.role.value, one.text) for one in said[:3]] == [
        ("s1", "OWN", "We propose a filter."), ("s2", "OWN", "It is\nfast."),
        ("s3", "REPORTED", "Zou et al. attack models.")]
    assert pack.shown_chunk_ids == [first, second, passage("P2", 0).chunk_id]
    assert (pack.unit_id, pack.not_shown, pack.dropped) == ("s1_1", [], [])


def test_the_writer_knows_how_the_results_were_measured(library):
    """A quali condizioni, e su che cosa: per confrontare i paper assegnati. Il resto della scheda
    intera no."""
    data = plain_card(1).to_dict() | {
        "conditions": [{"text": "It needs the weights.", "evidence": [f"{sha('P1')}:s2"]},
                       {"text": "Known before.", "evidence": []}],
        "setup": {"subjects": ["Llama-2"], "benchmarks_datasets": [], "metrics": ["ASR"]},
        "future_work": [{"text": "More languages.", "evidence": [f"{sha('P1')}:s1"]}]}
    _, text, sources, _ = shown(library([sentences(
        1, 0, ("OWN", "We propose a filter."), ("OWN", "We read the weights."))],
        {work(1): Card.from_dict(data)}), unit([1]))
    assert ("\nConditions under which it holds, or that it needs:\n- It needs the weights. (s2)\n"
            "- Known before.\n") in text and sources[1].said["s2"].mark == "O"
    assert "\nStudied: Llama-2\nMetrics: ASR\n" in text and "Future work" not in text


def test_the_works_a_paper_reports_are_known(library):
    cited = {"start": 0, "end": 3, "ref_local_id": "b1", "work_id": work(50)}
    found = library([sentences(
        1, 0, ("REPORTED", "GCG is strong."), ("OWN", "We beat it."),
        callouts=[cited | {"sid": "s1"}, cited | {
            "sid": "s2", "work_id": work(51), "start": 15, "end": 17}])])
    pack, _, _, _ = shown(found, unit([1]))
    assert [one.cites for one in pack.blocks[0].units] == [[work(50)], [work(51)]]
    assert pack.carrier_resolved_work_ids == [work(50)]  # solo ciò che riferisce di altri


def test_many_authors_and_an_earlier_preprint(library):
    found = library([passage("P1"), passage("P2")])
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog._execute("UPDATE works SET first_public_date = '2019-05-01', authors_json = ? "
                         "WHERE work_id = ?", (json.dumps(["A B", "C D", "E F", "G H"]), work(1)))
        catalog._execute("UPDATE works SET first_public_date = '2022-01-03' WHERE work_id = ?",
                         (work(2),))
    _, text, _, _ = shown(found, unit([1, 2]))
    assert "\nP2. Ada Rossi, 2022\n" in text
    assert "\nP1. A B, C D, E F et al., 2021 (first public in 2019)\n" in text


# ============================================================================
# Quali passaggi
# ============================================================================

def orders(made: context.Context, paper: int, count: int) -> list[int]:
    """I passaggi mostrati di un paper, nell'ordine del testo."""
    number = {passage(f"P{paper}", n).chunk_id: n for n in range(count)}
    return [number[found] for found in made.pack.shown_chunk_ids if found in number]


def test_half_answer_the_section_and_half_back_the_card(library):
    """Venti passaggi: gli ultimi rispondono alla domanda, la scheda si regge su s3 e s5."""
    near = {f"Text {n}": [1.0, (20 - n) / 10] + [0] * 6 for n in range(20)}
    data = plain_card(1).to_dict()
    data["own_contributions"] = [
        data["own_contributions"][0] | {"evidence": [f"{sha('P1')}:{sid}"]} for sid in ("s5", "s3")]
    found = library([passage("P1", n, f"Text {n}", sent_attr={f"s{n + 1}": "OWN"})
                     for n in range(20)] + [passage("P2")], {work(1): Card.from_dict(data)}, near)
    mine = shown(found, unit([1]))
    assert orders(mine, 1, 20) == [2, 4, 16, 17, 18, 19]
    also = shown(found, unit([2], [1], key="s2_1"))
    assert orders(also, 1, 20) == [4, 19]  # a un richiamo due: il migliore di ogni metà
    # Una frase della scheda che nessun passaggio mostra si vede lo stesso: chi la cita la legge.
    behind = "--- Sentences behind the card ---\n"
    assert behind not in mine.text and f"\n{behind}s3 O: Text 2\n---" in also.papers[2]
    assert also.text.endswith("".join(also.papers.values())) and also.papers.keys() == {1, 2}


def test_a_paper_unlike_the_others_says_so(library):
    """E che cosa porta, se si sa: anche come richiamo di un'altra sezione, e a chi cerca in tutto
    il survey."""
    found = library([passage(f"P{n}", 0) for n in range(1, 4)])
    apart = {work(2): "It asks why.", work(3): ""}
    found.prepare([mine := unit([1, 2], [3], unlike=apart), unit([3], key="s2_1")])
    text = found.for_unit(mine).text
    assert re.findall(r"=== (P.*) ===", text) == [
        "P1 ASSIGNED", "P2 ASSIGNED UNLIKE THE OTHERS", "P3 RELATED UNLIKE THE OTHERS"]
    assert re.findall(r"(?m)^What sets it apart: (.*)\n(\w+)", text) == [("It asks why.", "Card")]
    text = found.for_unit(SectionOutline(key="open", title="q", unlike=apart)).text
    assert len(re.findall(r"=== P\d UNLIKE THE OTHERS ===", text)) == 2
    assert text.count("What sets it apart: It asks why.\n") == 1


def test_the_open_problems_look_at_who_is_unlike_the_others(library, monkeypatch):
    found = library([passage(f"P{n}", 0) for n in range(1, 5)])
    found.prepare([unit([1, 2, 3, 4])])
    monkeypatch.setattr(survey_of, "_CHOSEN", 1)
    body = [SectionDraft(section_key="s1_1").rewritten(
        f"One [{key(1)}:s1]. Two [{key(2)}:s1]. Four [{key(4)}:s1].")]
    asked = {kind: found._first(SectionOutline(key="a", title="q", section_type=kind, unlike={
        work(2): "", work(3): ""}), body) for kind in ("discussion", "conclusion")}
    first = asked["conclusion"]
    assert len(first) == 1 and asked["discussion"] == [*first, *{key(2)} - set(first)]


def test_the_sections_about_others_and_the_appendix_are_not_shown(library):
    found = library([
        passage("P1", 0, section_role="related"), passage("P1", 1, section_role="background"),
        passage("P1", 2, section_role="appendix"), passage("P1", 3, section_role="other"),
        passage("P1", 4, section_role="table")])
    assert orders(shown(found, unit([1])), 1, 5) == [3, 4]


def test_other_papers_do_not_take_the_place(library):
    """Trenta paper rispondono meglio alla domanda: la sottosezione non è loro."""
    near = {f"P{n} {order}": [1.0] + [0] * 7 for n in range(2, 32) for order in range(3)}
    near |= {f"P1 {order}": [1.0, 2.0 + order] + [0] * 6 for order in range(3)}
    found = library([passage(f"P{n}", order, f"P{n} {order}")
                     for n in range(1, 32) for order in range(3)], {}, near)
    made = shown(found, unit([1]))
    assert made.pack.shown_work_ids() == [work(1)] and orders(made, 1, 3) == [0, 1, 2]


def test_a_sentence_without_a_role_is_not_the_authors_own(library):
    said = library([passage("P1", 0, "Said by someone.", sent_attr={})])
    pack, text, _, _ = shown(said, unit([1]))
    assert "\ns1 -: Said by someone.\n" in text
    assert [one.role.value for one in pack.shown_evidence()] == ["BACKGROUND"]


@pytest.mark.parametrize("title, table, limits", [
    ("Some Jailbreak Attacks", "O", "O"), ("A Survey of Jailbreak Attacks", "-", "-"),
    ("Jailbreak Attacks: a meta-analysis", "-", "O")])
def test_the_table_of_a_survey_is_about_the_work_of_others(library, title, table, limits):
    """Anche quella di chi raccoglie gli studi con metodo; i limiti che dice, invece, sono suoi."""
    found = library([passage("P1", n, "GCG 88% on Vicuna.", section_role=role, sent_attr={})
                     for n, role in enumerate(("table", "limitations"))])
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog._execute("UPDATE works SET title = ? WHERE work_id = ?", (title, work(1)))
    _, text, sources, _ = shown(found, unit([1]))
    assert [sources[1].said[sid].mark for sid in ("s1", "s2")] == [table, limits]
    assert f"\ns1 {table}: GCG 88%" in text and f"\ns2 {limits}: GCG 88%" in text
    assert sources[1].title == title


def test_only_the_papers_of_the_section(library):
    found = library([passage(f"P{n}", order) for n in range(1, 6) for order in range(2)])
    pack, text, sources, _ = shown(found, unit([4, 2], [5]))
    assert pack.shown_work_ids() == [work(4), work(2), work(5)]
    assert [sources[n].key for n in (1, 2, 3)] == [key(4), key(2), key(5)]
    assert re.findall(r"=== (P.*) ===\n(P\d)", text) == [
        ("P1 ASSIGNED", "P4"), ("P2 ASSIGNED", "P2"), ("P3 RELATED", "P5")]
    assert found.for_unit(unit([4, 2], [5])).pack is pack  # il Critic la rimanda: non si rifà


# ============================================================================
# Che cosa ne dice già il survey
# ============================================================================

WHOLE = unit([], key="conclusion", parent_key=None)


@pytest.fixture
def promising(library):
    """La ricerca trova di ``P1`` ciò che promette; la riserva è dove non cerca."""
    return library([
        sentences(1, 0, ("OWN", "It blocks all prompts.")),
        sentences(1, 5, ("OWN", "In Chinese it falls to 5%."), ("MIXED", "GCG passes it."),
                  ("REPORTED", "Others fall."), ("BACKGROUND", "So it goes."),
                  section_role="appendix"), passage("P2")])


def in_body(text: str) -> list[SectionDraft]:
    """Una sezione del corpo; ``@s1`` è una frase di ``P1``."""
    return [SectionDraft(section_key="s1_1").rewritten(re.sub(
        r"@(\S+?)([,.]?)(?=\s|$)", rf"[{key(1)}:\1]\2", text))]


BODY = ("It blocks all @s1, but in Chinese it falls to 5% @s501,s504. GCG passes it @s502. "
        "Others fall @s503. So it goes @s504. So does this @s999.")


def test_who_sums_up_knows_what_the_body_found(promising):
    """Si citano le frasi degli autori anche se il passaggio non si mostra, e quelle che le
    continuano: senza, l'affermazione del corpo non si reggerebbe più. Quelle su altri no."""
    made = promising.for_unit(WHOLE, in_body(BODY))
    assert """
What this survey already says of it:
- **It blocks all**, but in Chinese it falls to 5%. (s1)
- It blocks all, **but in Chinese it falls to 5%.** (s501, s504)
- GCG passes it. (s502)
--- Method ---
s1 O: It blocks all prompts.
""" in made.text
    assert made.text.count("already says of it:\n") == 1  # di ``P2`` il corpo non parla
    [first] = [one for one in made.sources.values() if one.key == key(1)]
    assert first.said.keys() == {"s1", "s501", "s502", "s504"}
    assert estimate_tokens(made.text) <= made.pack.tokens["total"]


def test_the_works_of_the_body_come_first_even_if_nobody_finds_them(library):
    """La ricerca trova ``P1`` e ``P2``; il corpo parla di ``P3``, e di ``P4`` solo per ciò che
    questo dice di altri. ``P2`` lo nomina la chiusura."""
    found = library([passage("P1"), passage("P2"), *(
        sentences(n, 0, (role, f"System {n} asks twice."), section_role="appendix")
        for n, role in ((3, "OWN"), (4, "REPORTED")))])
    body = SectionDraft(section_key="s1_1").rewritten(
        f"System 3 asks twice [{key(3)}:s1]. So does 4 [{key(4)}:s1].\n\nUse 2 [{key(2)}:s1].")
    made = found.for_unit(WHOLE, [body])
    assert [one.key for one in made.sources.values()] == [key(2), key(3), key(1)]
    assert [f"P{n}" in made.text for n in (1, 2, 3, 4)] == [True, True, True, False]
    assert "2023\nWhat this survey already says of it:\n- System 3 asks twice. (s1)\n" in made.text
    assert made.sources[2].said["s1"].text == "System 3 asks twice."
    # Le survey correlate non sono fra le opere da cui si parte.
    found._contexts.clear()
    made = found.for_unit(WHOLE, [body.model_copy(update={"section_key": "related_surveys"})])
    assert {one.key for one in made.sources.values()} == {key(1), key(2)}
    # Senza corpo, solo ciò che si trova; ciò che la bozza cita già resta citabile.
    found._contexts.clear()
    assert {one.key for one in found.for_unit(WHOLE).sources.values()} == {key(1), key(2)}
    found._contexts.clear()
    own = SectionDraft(section_key="conclusion").rewritten(f"It asks twice [{key(3)}:s1].")
    made = found.for_unit(WHOLE, [], own)
    assert [one.key for one in made.sources.values()][0] == key(3)
    assert "already says of it:\n" not in made.text


def test_a_source_says_whether_it_brings_something_to_use(library):
    cards = {work(n): Card.from_dict(plain_card(n).to_dict() | {"contribution_types": kinds})
             for n, kinds in ((1, ["evaluation_study", "method"]), (2, ["survey"]))}
    sources = shown(library([passage("P1"), passage("P2")], cards), unit([1, 2])).sources
    assert [source.usable for source in sources.values()] == [True, False]


def test_a_work_of_the_body_has_its_name_and_the_document_that_the_body_cites(library, monkeypatch):
    """Il nome del metodo viene dalla scheda, che non si mostra: se no nessuno direbbe che manca la
    fonte. E se la ricerca trova un altro PDF della stessa opera, vale quello della scheda."""
    data = plain_card(3).to_dict()
    data["own_contributions"][0]["name"] = "GuardX"
    found = library([passage("P1"), passage("P2"), sentences(
        3, 0, ("OWN", "It asks twice."), section_role="appendix")], {work(3): Card.from_dict(data)})
    with Catalog(cfg.settings.catalog.path) as catalog:  # il PDF di P2 è di P3
        catalog._execute("UPDATE documents SET work_id = ? WHERE doc_id = ?", (work(3), sha("P2")))
    body = SectionDraft(section_key="s1_1").rewritten(f"It asks twice [{key(3)}:s1].")
    first = found.for_unit(WHOLE, [body]).sources[1]
    assert (first.key, first.doc_id, first.name) == (key(3), sha("P3"), "GuardX")
    assert [said.text for said in first.said.values()] == ["It asks twice."]


def test_the_critic_reads_what_the_writer_read(promising):
    """Nello stesso comando il materiale non cambia più. In una ripresa si rifà uguale, senza le
    schede delle sezioni già verificate; se il corpo è cambiato, ciò che la sezione cita già resta
    citabile, ma non è più una cosa che il survey dice."""
    made = promising.for_unit(WHOLE, in_body(BODY))
    assert promising.for_unit(WHOLE) is made
    promising._contexts.clear()
    promising.prepare([WHOLE])
    assert promising.for_unit(WHOLE, in_body(BODY)).text == made.text
    [own] = in_body("In Chinese it falls to 5% @s501,s504. Others fall @s503.")
    for body in ("It blocks all @s1.", "It is new."):  # anche se il corpo non ne parla più
        promising._contexts.clear()
        after = promising.for_unit(WHOLE, in_body(body), own)
        [defect] = draft.defects_of(own.marked, after.sources)
        assert defect.said.startswith("s503 of P") and "not in the material" in defect.said
        assert "falls to 5%" not in after.text
    promising._contexts.clear()
    after = promising.for_unit(WHOLE, in_body("It blocks all @s1."))
    assert len(draft.defects_of(own.marked, after.sources)) == 2


@pytest.mark.parametrize("card", ["none", "another document"])
def test_the_sentences_of_another_document_are_not_these(promising, monkeypatch, card):
    """Un'opera può avere due PDF: il corpo ha citato le frasi di quello della scheda."""
    def get_cards(self, work_ids, mode="compact"):
        if card == "none":
            raise InfraError("manca una scheda valida")
        data = plain_card(1).to_dict()
        data["identity"]["doc_id"] = sha("P2")
        return [Card.from_dict(data)]

    monkeypatch.setattr(Retrieval, "get_cards", get_cards)
    made = promising.for_unit(WHOLE, in_body(BODY))
    assert "already says of it:\n" not in made.text
    assert all("s501" not in one.said for one in made.sources.values())


# ============================================================================
# Il budget
# ============================================================================

def longest(number: int) -> Card:
    """Una scheda la cui vista compatta è al tetto."""
    data = plain_card(number).to_dict()
    data["problem"] = "word " * 850
    found = Card.from_dict(data)
    assert 1000 < estimate_tokens(view.text(view.compact(found))) <= view.COMPACT_TOKENS
    return found


def shelf(papers: int) -> list:
    """Sei passaggi lunghi per paper."""
    return [passage(f"P{n}", order, f"P{n} {order} " + "text " * 400)
            for n in range(papers) for order in range(6)]


def test_fifteen_papers_with_the_longest_cards(library, monkeypatch):
    monkeypatch.setattr(cfg.settings.agents, "writer_context_tokens", 30_000)
    found = library(shelf(15), {work(n): longest(n) for n in range(15)})
    pack, text, _, _ = shown(found, unit(range(15)))
    budget = cfg.settings.agents.writer_context_tokens
    assert estimate_tokens(text) <= pack.tokens["total"] <= budget == 30_000
    assert pack.tokens["total"] > budget - 700  # e il posto che c'è si usa
    assert len(pack.blocks) == 15 and pack.not_shown == []
    whole = {one.text for one in shelf(15)}
    assert {one.text for one in pack.shown_evidence()} < whole
    assert all(" ".join(one.text.split()) in text for one in pack.shown_evidence())
    per_paper = {len(block.units) for block in pack.blocks}
    assert per_paper == {1, 2} and len(pack.dropped) == 15 * 6 - len(pack.shown_evidence())
    assert {(one.component, one.reason) for one in pack.dropped} == {("passage", "budget")}


def test_what_goes_out_first(library, monkeypatch):
    """Prima i richiami; la scheda di un paper assegnato mai."""
    found = library(shelf(5))
    states = []
    # Fitti dove si perdono le schede: ogni stato dura poche decine di token.
    for budget in (*range(20_000, 5_000, -200), *range(5_000, 0, -10)):
        monkeypatch.setattr(cfg.settings.agents, "writer_context_tokens", budget)
        found._contexts.clear()
        pack, _, sources, _ = shown(found, unit([0, 1, 2], [3, 4]))
        counts = {block.work_id: len(block.units) for block in pack.blocks}
        mine = [counts[work(n)] for n in range(3)]  # sempre mostrati
        others = [counts.get(work(n)) for n in (3, 4)]
        assert max(mine) - min(mine) <= 1  # a turno
        if any(others):
            assert mine == [6] * 3
        if None in others:
            assert max(mine) <= 1 and {one.work_id for one in pack.not_shown} == {
                work(n) for n in (3, 4) if counts.get(work(n)) is None}
        assert [one.key for one in sources.values()] == [block.key for block in pack.blocks]
        assert pack.tokens["total"] <= budget or (sum(mine), others) == (0, [None, None])
        states.append((sum(mine), others))
    assert states[0] == (18, [2, 2]) and states[-1] == (0, [None, None])
    assert (3, [0, 0]) in states and (2, [None, None]) in states


# ============================================================================
# I paper dell'outline e il catalogo di adesso
# ============================================================================

def test_the_key_is_that_of_the_catalog_now(library):
    """Dopo l'index il lavoro si è fuso con un altro: l'outline ha ancora il nome di prima."""
    found = library([passage("P1"), passage("P2")])
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog._execute("INSERT INTO aliases (alias, work_id, source) VALUES (?, ?, 'prova')",
                         ("arxiv:2101.00009", work(1)))
    pack, _, sources, _ = shown(found, unit([], papers=["arxiv:2101.00009", work(2)]))
    assert pack.shown_work_ids() == [work(1), work(2)] and sources[1].key == key(1)
    with pytest.raises(InfraError, match=f"stessa opera \\({work(1)}\\)"):
        found.prepare([unit([], papers=["arxiv:2101.00009"]), unit([1], key="s1_2")])


def test_a_paper_that_cannot_be_shown_stops_before_writing(library, monkeypatch):
    found = library([passage("P1"), passage("altro"), passage("P3")])
    with pytest.raises(InfraError, match=r"1 paper .* \(arxiv:2001.00009\).*outline --keep"):
        found.prepare([unit([1, 9])])
    with Catalog(cfg.settings.catalog.path) as catalog:
        acquisition.remove(catalog, sha("P3"), reason="prova")
    for gone in (work(3), f"doc:{sha('altro')[:16]}"):  # tolto dal corpus; senza identità
        with pytest.raises(InfraError, match=re.escape(f"({gone})")):
            found.prepare([unit([], papers=[work(1), gone])])
    points = vector_index.read_manifest().points
    monkeypatch.setattr(vector_index, "read_manifest", lambda: SimpleNamespace(
        points={doc: n for doc, n in points.items() if doc != sha("P1")}))
    with pytest.raises(InfraError, match="paperhunter index"):
        found.prepare([unit([1])])


# ============================================================================
# ``write`` per intero: dai PDF alle schede, all'outline, al survey
# ============================================================================

NAMES = "abcdefg"


@pytest.fixture
def survey(index, monkeypatch):  # noqa: F811
    """Sette opere con la scheda; ``survey(...)`` è ``write`` su un outline di due sottosezioni:
    ``a`` ``b`` ``c`` con ``d`` da richiamare, e ``d`` ``e`` ``f``. ``g`` non ha un posto."""
    folder = index.corpus.root.parent
    for name in NAMES:
        index.pdf(name, "Prompt Injection")
        index.grobid.answers[name] = paper(name)
    index.ingest()
    for number, name in enumerate(NAMES, start=1):
        recognized(name, number)
    assert index() == 0
    release(index)
    carded(index, monkeypatch, NAMES)
    llm = Llm()
    everywhere(monkeypatch, llm)
    index.model.paid()

    def write(*args: str) -> int:
        llm.seen.clear()
        return index.corpus.cli("--run-id", "w", "write", *args)

    write.llm, write.index, write.dir = llm, index, runs_base() / "w"
    write.outline = folder / "out/map/outline.json"
    write.outline.parent.mkdir(parents=True)
    write.plan = {"schema": "outline/1", "made_by": "model", "map_sha": "0" * 64, "sections": [{
        "title": "Attacks", "description": "What they do.", "units": [
            {"title": "One", "description": "The first.", "topics": ["filters"],
             "papers": [work(1), work(2), work(3)], "also": [work(4)]},
            {"title": "Two", "description": "The second.", "topics": [],
             "papers": [work(4), work(5), work(6)], "also": []}]}]}
    write.outline.write_text(json.dumps(write.plan))
    return write


def coverage(survey) -> dict[str, dict]:
    found = json.loads((survey.dir / context.COVERAGE_NAME).read_text())
    return {row["work_id"]: row for row in found["papers"]}


def packs(survey) -> list[ContextPack]:
    """Quelli delle due sottosezioni."""
    found = [ContextPack.from_json(line)
             for line in (survey.dir / context.CONTEXT_NAME).read_text().split("\n") if line]
    return [pack for pack in found if pack.unit_id.startswith("s1_")]


def of_units(survey) -> dict[str, str]:
    """Titolo della sottosezione → domanda al Writer."""
    return {re.search(r"\*\*Title:\*\* (.*)", prompt)[1]: prompt
            for prompt in survey.llm.asked("writer") if "=== P1 ASSIGNED" in prompt}


def test_write_shows_the_papers_of_the_outline(survey):
    assert survey() == 0
    asked = of_units(survey)
    assert asked.keys() == {"One", "Two"}
    assert re.findall(r"^=== P\d (\w+)", asked["One"], re.M) == [
        "ASSIGNED"] * 3 + ["RELATED"]
    assert "at least 3 different papers" in asked["One"]
    assert "s1 O: We propose a filter of prompts called a, sentence 0." in asked["One"]
    assert "Others attack" not in asked["One"] + asked["Two"]
    # Introduzione, sfide aperte e conclusione non hanno paper loro: li cercano in tutto l'indice.
    assert len(survey.llm.asked("writer")) == 5
    one, two = packs(survey)
    assert (one.run_id, one.unit_id, two.unit_id) == ("w", "s1_1", "s1_2")
    assert one.shown_work_ids() == [work(n) for n in (1, 2, 3, 4)]
    assert one.shown_evidence() and all(unit.text is None for unit in one.shown_evidence())
    kinds = [(row["kind"], row["section"]) for row in map(
        json.loads, (survey.dir / "probes.jsonl").read_text().splitlines())]
    assert kinds.count(("section", "s1_1")) == 2 and kinds.count(("context", "s1_1")) == 1


def test_what_became_of_every_paper(survey, capsys, monkeypatch):
    """Il Writer finto cita ciò che vede; una sezione che ne tace due lo si legge nel file."""
    whole = Llm.section

    def forgetful(prompt):
        return whole(re.sub(r"=== P3 ASSIGNED(.|\n)*?(?=\n===|\n## Rules)", "", prompt))

    monkeypatch.setattr(Llm, "section", staticmethod(forgetful))
    survey.llm.say["revision"] = ["<skipped>P3: it is about vision</skipped>"]
    assert survey() == 0
    found = coverage(survey)
    assert [row["skipped"] for row in found.values()].count("it is about vision") == 1
    assert list(found) == [work(n) for n in range(1, 7)]  # quelli dell'outline
    assert {row["unit"] for row in found.values()} == {"s1_1", "s1_2"}
    assert all(row["shown"] for row in found.values())
    cited = {work_id for work_id, row in found.items() if {"s1_1", "s1_2"} & set(row["cited_in"])}
    assert cited == {work(n) for n in (1, 2, 4, 5)}
    assert "s1_1" in found[work(4)]["cited_in"]  # dove è solo da richiamare
    everywhere = sum(bool(row["cited_in"]) for row in found.values())
    assert (f"Paper dell'outline: 6, mostrati al Writer 6, citati {everywhere} "
            "(paper_coverage.json)") in capsys.readouterr().out
    assert found[work(3)]["sentences"] < found[work(1)]["sentences"]
    assert not any(row["unlike"] for row in found.values())  # nessuna mappa che lo dica


def test_the_room_of_who_is_unlike_the_others_is_said(capsys):
    row = {"shown": True, "cited_in": ["a"], "unlike": False, "sentences": 4}
    main._say_coverage([row, row, row | {"unlike": True, "sentences": 3}])
    assert "I 1 che somigliano meno agli altri: 3.0 frasi l'uno, gli altri 4.0" in (
        capsys.readouterr().out)
    main._say_coverage([row])
    assert "somigliano" not in capsys.readouterr().out


@pytest.mark.parametrize("damage", ["card", "corpus", "outline"])
def test_a_paper_that_cannot_be_shown_costs_nothing(survey, damage, caplog):
    assert survey() == 0
    before = {path: path.read_bytes() for path in survey.dir.rglob("*")
              if path.is_file() and path.name != "manifest.json"}
    if damage == "card":
        builder.path_of(sha("b")).unlink()
    elif damage == "corpus":
        assert survey.index.corpus.cli("corpus", "remove", sha("b"), "--reason", "prova") == 0
        assert survey.index() == 0
    else:
        survey.outline.write_text(json.dumps(survey.plan).replace(work(2), work(99)))
    survey.index.model.paid()
    assert survey() == 3
    assert survey.llm.seen == [] and survey.index.model.paid() == 0
    assert {"card": "paperhunter cards", "corpus": work(2), "outline": work(99)}[
        damage] in caplog.text
    if damage != "card":  # rifare l'outline butterebbe le correzioni fatte a mano
        assert "correggili in outline.json" in caplog.text and "--force" not in caplog.text
    assert {path: path.read_bytes() for path in before} == before


def test_a_resumed_write_goes_on_from_there(survey, monkeypatch):
    """La prima sottosezione è scritta: non si rifà, e nemmeno il suo contesto."""
    real = Llm.complete

    def stop(self, prompt, *args, **kwargs):
        if "**Title:** Two" in str(prompt):
            raise KeyboardInterrupt
        return real(self, prompt, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Llm, "complete", stop)
        assert survey() == 130
    assert [pack.unit_id for pack in packs(survey)] == ["s1_1", "s1_2"]
    first = (survey.dir / context.CONTEXT_NAME).read_text()
    builder.path_of(sha("b")).unlink()
    assert survey("--resume", "w") == 3 and survey.llm.seen == []
    with Catalog(cfg.settings.catalog.path) as catalog:
        builder.write(builder.read(catalog, sha("b")), SimpleNamespace(
            model="m", complete=lambda prompt: SimpleNamespace(text=index_fakes.CARD)))
    assert survey("--resume", "w") == 0
    assert of_units(survey).keys() == {"Two"}
    now = (survey.dir / context.CONTEXT_NAME).read_text()
    assert now.startswith(first) and [pack.unit_id for pack in packs(survey)] == [
        "s1_1", "s1_2", "s1_2", "s1_1"]  # l'ultimo per il Critic
    assert all(row["shown"] for row in coverage(survey).values())


def interrupted(survey, module, name: str, unless=None) -> None:
    """``write`` fermato da un Ctrl-C a quella funzione."""
    real = getattr(module, name)

    def stop(*args, **kwargs):
        if unless and unless(args):
            return real(*args, **kwargs)
        raise KeyboardInterrupt

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, name, stop)
        assert survey() == 130


def in_two(survey) -> None:
    """Fermato mentre scrive la seconda sottosezione."""
    interrupted(survey, Llm, "complete", lambda args: "**Title:** Two" not in str(args[1]))


def merged(one: int, other: int) -> None:
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog.merge(work(one), into=work(other))


def test_what_is_verified_can_change(survey, caplog):
    """Tutto è verificato, manca l'assemblaggio: due paper che ora sono uno non lo fermano."""
    interrupted(survey, assembler_agent, "write_abstract")
    merged(5, 6)
    assert survey("--resume", "w") == 0 and of_units(survey) == {}


@pytest.mark.parametrize("written", [False, True])
def test_what_is_still_to_write_cannot(survey, caplog, written):
    if written:  # ma non ancora verificato: il Critic può rimandarlo
        interrupted(survey, critic_agent, "verify_section")
    else:
        in_two(survey)
    merged(5, 6)
    assert survey("--resume", "w") == 3 and "un 'write' nuovo" in caplog.text
    assert survey.llm.seen == []


def test_after_a_merge_a_paper_is_still_the_one_shown_and_cited(survey):
    interrupted(survey, assembler_agent, "write_abstract")
    merged(1, 7)  # ``g``, che non è nell'outline
    survey("--resume", "w")
    found = coverage(survey)
    assert list(found) == [work(n) for n in (7, 2, 3, 4, 5, 6)]
    assert found[work(7)]["shown"] and "s1_1" in found[work(7)]["cited_in"]


def test_a_new_run_starts_from_what_another_wrote(survey, monkeypatch):
    """Con lo stesso outline si riscrivono solo le parti che parlano di tutto. I giudici leggono il
    survey intero, e dei paper delle sezioni tenute si sa ancora che il Writer li ha visti."""
    monkeypatch.setattr(cfg.settings.agents, "critic_two_pass", True)
    assert survey() == 0
    survey.llm.seen.clear()
    assert survey.index.corpus.cli("--run-id", "two", "write", "--reuse", "w") == 0
    assert of_units(survey) == {} and survey.llm.asked("whole")
    survey.dir = runs_base() / "two"
    rows = coverage(survey).values()
    assert len(rows) == 6 and all(row["shown"] and row["cited_in"] for row in rows)


def test_a_resumed_write_makes_the_same_survey(survey):
    """Quello che una sezione sa delle altre si ricava dalle bozze: in ripresa è lo stesso."""
    def made() -> str:
        return (survey.dir / "survey/survey.md").read_text()

    assert survey() == 0
    whole, asked = made(), survey.llm.asked("writer")
    titles = [re.search(r"\*\*Title:\*\* (.*)", prompt)[1] for prompt in asked]
    assert titles[:2] == ["One", "Two"] and titles[-1].startswith("Introduction")
    assert "- **One**: One study has something to say here." in asked[1]
    assert "- P1, in \"One\": One study" in asked[1]  # ``d``, lì solo richiamato
    assert "- **Methodology**: The corpus has 7 papers" in asked[0]
    assert "- **Two**: " not in asked[0] and "- **Two**: " in asked[-1]
    assert ["survey already says of it:\n- One study" in one for one in asked] == [
        False, False, True, True, True]
    in_two(survey)
    assert survey("--resume", "w") == 0
    assert survey.llm.asked("writer") == asked[1:] and made() == whole


def test_a_verified_section_must_still_be_in_the_bibliography(survey, caplog):
    """Se no lo direbbe solo l'export, dopo aver pagato il resto."""
    interrupted(survey, assembler_agent, "write_abstract")
    merged(5, 6)
    release(survey.index)
    assert survey("--resume", "w") == 3 and survey.llm.seen == []
    assert "una sezione già verificata cita" in caplog.text


@pytest.mark.parametrize("tail", [
    '{"schema": "context_pa'.encode(), '{"schema": "context_pack/1", "title": "Mü'.encode()[:-1]])
def test_a_line_cut_in_the_middle(survey, tail):
    """Il processo è morto mentre la scriveva: la ripresa ne scrive una intera, non in coda."""
    in_two(survey)
    path = survey.dir / context.CONTEXT_NAME
    path.write_bytes(path.read_bytes().split(b"\n")[0] + b"\n" + tail)
    assert survey("--resume", "w") == 0
    assert all(row["shown"] for row in coverage(survey).values())


def test_the_survey_is_exported_even_without_the_coverage(survey, monkeypatch):
    def full(*args, **kwargs):
        raise OSError("disco pieno")

    monkeypatch.setattr(context, "write_atomic", full)
    assert survey() == 0
    assert list(runs_base().parent.rglob("survey.tex"))


def test_the_coverage_of_another_survey_goes_away(survey):
    assert survey() == 0 and coverage(survey)
    in_two(survey)
    assert not (survey.dir / context.COVERAGE_NAME).exists()


def test_a_new_write_in_the_same_run_starts_over(survey, monkeypatch):
    assert survey() == 0
    with open(survey.dir / context.CONTEXT_NAME, "a") as file:
        file.write('{"schema": "context_pa')  # il processo è morto a metà
    with (Catalog(cfg.settings.catalog.path) as catalog, monkeypatch.context() as patch):
        patch.setattr(runs, "current", lambda: SimpleNamespace(run_dir=survey.dir, run_id="w"))
        cited, left = (catalog.get_work(work(n)).bibtex_key for n in (1, 2))
        section = SectionDraft(section_key="s1_1", skipped={cited: "old", left: "why"})
        rows = context.coverage(catalog, [unit([1, 2, 7])], {
            "s1_1": section.rewritten(f"It works [{cited}:s1].")})
    assert [row["shown"] for row in rows] == [True, True, False]
    assert [row["skipped"] for row in rows] == [None, "why", None]  # il primo poi è entrato
    assert survey() == 0 and len(packs(survey)) == 2


def test_what_the_outline_leaves_out_is_said(survey, caplog):
    """La mappa ha anche ``g``; poi la mappa cambia."""
    assert survey() == 0 and "della mappa" not in caplog.text  # nessuna mappa da confrontare
    works = [work(n) for n in range(1, 8)]
    corpus_map = {
        "schema": "corpus_map/1", "input_sha": "0" * 64, "stability": None, "left_out": {},
        "groups": {"g01": {"terms": ["prompts"], "works": works}},
        "works": {each: {"group": "g01", "next_group": None, "role": "central", "centrality": 0.9,
                         "isolated": False, "cited_by": 0} for each in works}}
    path = survey.outline.parent / "corpus_map.json"
    path.write_text(json.dumps(corpus_map))
    assert survey() == 0 and "1 paper della mappa non sono in nessuna sottosezione" in caplog.text
    path.write_text(json.dumps(corpus_map | {"input_sha": "1" * 64}))
    assert survey() == 0 and "viene da una mappa di prima" in caplog.text
    assert Outline.from_json(survey.outline.read_bytes()).map_sha == "0" * 64
