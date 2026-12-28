"""Le opere che i paper di una sezione nominano, ognuna con la sua fonte."""

from __future__ import annotations

import json
import re

import pytest

import paperhunter.config as cfg
from paperhunter.agents import context, draft, evidence
from paperhunter.agents.critic_agent import verify_section
from paperhunter.agents.state import SectionDraft, SectionStatus
from paperhunter.catalog import acquisition, citations
from paperhunter.catalog.release import release
from paperhunter.catalog.store import Catalog
from paperhunter.errors import DataError, IndexNotReady, InfraError
from paperhunter.indexing.retrieval_service import Retrieval
from paperhunter.models import Card, ReasonCode, SectionRole
from paperhunter.postprocessing.latex_exporter import validate_citation_integrity
from paperhunter.resolve import identity, rules
from paperhunter.resolve.rules import Query, Verdict
from paperhunter.runs.checkpoints import runs_base
from tests import tei_fakes
from tests.index_fakes import sha
from tests.test_context import key as key_of
from tests.test_context import library, sentences, shown, unit, work  # noqa: F401
from tests.test_corpus_map import card as plain_card
from tests.test_critic_agent import FILL
from tests.test_evidence import carded, known
from tests.test_index import index, model  # noqa: F401
from tests.test_ingest import Reply, corpus, grobid  # noqa: F401
from tests.test_resolver import preprint
from tests.test_write_outline import FIXTURE
from tests.writing_fakes import Llm, everywhere

ZOU = "arxiv:2307.15043"
REQUIRE = evidence._require_bibliography  # quella vera: la fixture la toglie


def about(paper: int, text: str, *works: str, role: str = "REPORTED", order: int = 0, **fields):
    """Un passaggio di una frase, ``s<100 * order + 1>``, che cita queste opere dove c'è ``@``."""
    text = text.replace("@", " ".join(f"[{n}]" for n in range(1, len(works) + 1)))
    at = [text.index(f"[{n}]") for n in range(1, len(works) + 1)]
    sid = f"s{100 * order + 1}"
    return sentences(paper, order, (role, text), callouts=[
        {"start": start, "end": start + 3, "ref_local_id": f"b{n}", "work_id": name, "sid": sid}
        for n, (start, name) in enumerate(zip(at, works))], **fields)


def zou(catalog, refs) -> None:
    """Queste voci di bibliografia sono ``ZOU``."""
    record = preprint("Universal and Transferable Attacks", arxiv_id="2307.15043",
                      authors=("Andy Zou", "Zifan Wang"), year=2023)
    verdict = Verdict(ReasonCode.OK_TITLE, rules.BY_TITLE, ((record,),))
    assert identity.write(catalog, Query(record.title), verdict, None, refs).work_id == ZOU


def cited(*passages, authors=()) -> None:
    """Le stesse citazioni nel catalogo, con le opere che ha e ``ZOU``; ``authors``: paper →
    autori."""
    with Catalog(cfg.settings.catalog.path) as catalog:
        refs = []
        for found in passages:
            for callout in found.callouts:
                ref_id = f"{callout.sid}{callout.ref_local_id}"
                position = catalog._query("SELECT count(*) FROM refs WHERE doc_id = ?",
                                          (found.doc_id,))[0][0]
                catalog._insert("refs", {
                    "doc_id": found.doc_id, "ref_id": ref_id, "position": position,
                    "kind": "paper", "title": callout.work_id, "authors_json": "[]",
                    "work_id": callout.work_id if catalog.get_work(callout.work_id) else None})
                catalog._insert("mentions", {
                    "doc_id": found.doc_id, "sid": callout.sid, "position": position,
                    "char_start": callout.start, "char_end": callout.end, "marker": "[1]",
                    "ref_id": ref_id, "link": "grobid"})
                if callout.work_id == ZOU:
                    refs.append((found.doc_id, ref_id))
        if refs:
            zou(catalog, refs)
        for number, names in dict(authors).items():
            catalog._execute("UPDATE works SET authors_json = ? WHERE work_id = ?",
                             (json.dumps(names), work(number)))


def backed(number: int):
    """La scheda di ``P<number>``, col contributo sostenuto dalla sua prima frase."""
    data = plain_card(number).to_dict()
    data["own_contributions"][0]["evidence"] = [f"{sha(f'P{number}')}:s1"]
    data["identity"]["doc_id"] = sha(f"P{number}")
    return Card.from_dict(data)


def texts(made) -> list[tuple[str, list[str]]]:
    """Le opere nominate di cui parlano altri: chiave e testi delle frasi."""
    found = named(made)
    assert all(re.fullmatch(r"s\d{4}", sid) and one.mark == "T"
               for _, said in found for sid, one in said.items())
    return [(key, [one.text for one in said.values()]) for key, said in found]


def named(made) -> list[tuple[str, dict]]:
    """Le opere nominate: chiave e frasi."""
    return [(source.key, dict(source.said)) for n, source in made.sources.items()
            if "NAMED" in made.text.split(f"=== P{n}")[1].split("===")[0]]


TWO = {1: ["Ada Rossi"], 2: ["Bo Li"]}
SAY = [about(1, "GCG @ builds a suffix.", ZOU), about(2, "The GCG attack @ uses gradients.", ZOU)]


def test_a_work_of_the_corpus_speaks_for_itself(library):  # noqa: F811
    """Il paper sta in un'altra sezione: qui c'è col suo primo contributo."""
    made = shown(library([about(1, "It resists the filter @.", work(3)),
                          sentences(3, 0, ("OWN", "We propose a filter."), ("OWN", "It is fast."))],
                         [(work(3), backed(3))]), unit([1]))
    assert "=== P2 NAMED ===\nP3. Ada Rossi, 2023\nCard:\nProblem: " in made.text
    [(key, said)] = named(made)
    assert key == "Rossi_2023_P3" and said == {"s1": ("O", "We propose a filter.")}
    assert made.sources[2].ref("s1") == f"{sha('P3')}:s1"
    assert made.pack.tokens["named"] > 0


@pytest.mark.parametrize("target, mine, others", [
    (work(1), [1], []), (work(3), [1, 3], []), (work(3), [1], [3]),
    ("doi:10.1234/x", [1], [3]), ("doi:10.1234/altro", [1], []),
])
def test_who_is_already_there_is_not_named(library, target, mine, others):  # noqa: F811
    found = library([about(1, "It resists the filter @.", target),
                     sentences(3, 0, ("OWN", "We propose a filter."))], [(work(3), backed(3))])
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog.add_alias("doi:10.1234/x", work(3), source="test")
    assert named(shown(found, unit(mine, others))) == []


@pytest.mark.parametrize("again", ["doi:10.1234/x", work(3)])
def test_a_merged_work_is_named_once(library, again):  # noqa: F811
    found = library([about(1, "It resists the filter @.", "doi:10.1234/x"),
                     about(1, "It resists it again @.", again, order=1),
                     sentences(3, 0, ("OWN", "We propose a filter."))], [(work(3), backed(3))])
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog.add_alias("doi:10.1234/x", work(3), source="test")
    assert [key for key, _ in named(shown(found, unit([1])))] == [key_of(3)]


def test_only_the_first_contribution_that_is_theirs(library):  # noqa: F811
    data = backed(3).to_dict()
    first = data["own_contributions"][0]
    data["own_contributions"] = [first | {"text": f"Contribution {n}", "evidence": [
        f"{sha('P3')}:s{n}"]} for n in (1, 2, 3)]
    made = shown(library(
        [about(1, "It resists the filter @.", work(3)),
         sentences(3, 0, ("REPORTED", "Zou made an attack."), ("OWN", "We propose a filter."),
                   ("OWN", "We measure it."))], [(work(3), Card.from_dict(data))]), unit([1]))
    assert named(made) == [(key_of(3), {"s2": ("O", "We propose a filter.")})]
    assert "Contribution 2" in made.text and "Contribution 3" not in made.text


def without_card(monkeypatch, error=InfraError) -> None:
    """``P3`` non ha una scheda."""
    cards = Retrieval.get_cards

    def get_cards(self, work_ids, mode="compact"):
        if work(3) in work_ids:
            raise error("manca")
        return cards(self, work_ids, mode)

    monkeypatch.setattr(Retrieval, "get_cards", get_cards)


@pytest.mark.parametrize("why", ["no card", "a damaged card", "not in the index"])
def test_a_work_of_the_corpus_that_cannot_speak(library, monkeypatch, why):  # noqa: F811
    """Ne parlano gli altri, come di una che non c'è."""
    say = [about(1, "The filter @ is fast.", work(3)), about(2, "One filter @ is slow.", work(3))]
    alone = sentences(3, 0, ("OWN", "We propose a filter."))
    found = library([*say, *([alone] if "card" in why else [])], [(work(3), backed(3))])
    if "card" in why:
        without_card(monkeypatch, InfraError if why == "no card" else DataError)
    else:
        with Catalog(cfg.settings.catalog.path) as catalog:
            catalog.add_document(sha("P3"), files=["c.pdf"], title="P3", category="A", source="t")
        known("P3", 3, key_of(3))
    cited(*say, authors=TWO)
    assert texts(shown(found, unit([1]))) == [(key_of(3), [
        "The filter [1] is fast.", "One filter [1] is slow."])]


def test_the_work_itself_is_not_one_of_the_others(library, monkeypatch):  # noqa: F811
    say = [about(1, "The filter @ is fast.", work(3)), about(3, "The filter @ is good.", work(3))]
    found = library(say)
    without_card(monkeypatch)
    cited(*say, authors={1: ["Ada Rossi"], 3: ["Bo Li"]})
    assert named(shown(found, unit([1]))) == []


@pytest.mark.parametrize("title, names, name", [
    ("P3", ["a filter", "GuardX", "Other"], "GuardX"),
    ("P3", ["GPT", "GPT-4"], None),  # un modello non è il loro lavoro
    ("SafeY: A Filter", ["GuardX"], "SafeY"),
])
def test_the_name_of_what_they_made(library, title, names, name):  # noqa: F811
    """Dal titolo, se no dalla scheda: serve a chiedere la fonte a chi lo nomina."""
    data = backed(3).to_dict()
    data["own_contributions"] = [data["own_contributions"][0] | {"name": one} for one in names]
    found = library([sentences(3, 0, ("OWN", "We propose a filter."))],
                    [(work(3), Card.from_dict(data))])
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog._execute("UPDATE works SET title = ? WHERE work_id = ?", (title, work(3)))
    assert shown(found, unit([3])).sources[1].name == name


def test_a_work_that_two_papers_describe(library):  # noqa: F811
    found = library(SAY)
    cited(*SAY, authors=TWO)
    made = shown(found, unit([1]))
    [(key, said)] = texts(made)
    assert key.startswith("Zou_2023_")
    assert said == ["GCG [1] builds a suffix.", "The GCG attack [1] uses gradients."]
    source = made.sources[2]
    assert (source.name, source.years) == ("GCG", {2023})
    units = made.pack.blocks[1].units
    assert [(one.doc_id, one.sid, one.work_id) for one in units] == [
        (sha("P1"), "s1", None), (sha("P2"), "s1", None)]  # non le ha scritte lei
    assert [source.ref(sid) for sid in source.said] == [f"{sha('P1')}:s1", f"{sha('P2')}:s1"]
    assert ("=== P2 NAMED ===\nUniversal and Transferable Attacks. Andy Zou, Zifan Wang, 2023\n"
            f"What other papers say of it:\n{next(iter(source.said))} T: GCG [1] ") in made.text


@pytest.mark.parametrize("passages, authors", [
    (SAY[:1], TWO),  # uno solo
    (SAY, {1: ["Ada Rossi", "Bo Li"], 2: ["Li, Bo", "Cy Wu"]}),  # uno stesso autore
    (SAY, {1: ["Ada Rossi"], 2: []}),  # non si sa di chi è
    ([SAY[0], about(2, "Suffixes are built by some attacks @.", ZOU, work(1))], TWO),  # di gruppo
    ([SAY[0], about(2, "We use GCG @.", ZOU, role="OWN")], TWO),  # parla di sé
    ([SAY[0], about(2, "GCG @ 88.0 45.2 12.1", ZOU, section_role="table")], TWO),
    ([SAY[0], about(2, "Liu et al. extend GCG @.", ZOU)], TWO),  # dice che cosa fa un altro
    (SAY, {1: ["Łukasz Kowal"], 2: ["Kowal, Lukasz"]}),
    (SAY, {1: ["Laurens van der Maaten"], 2: ["van der Maaten, L."]}),
])
def test_a_work_that_nobody_else_confirms(library, passages, authors):  # noqa: F811
    found = library(passages)
    cited(*passages, authors=authors)
    assert named(shown(found, unit([1]))) == []


def test_a_sentence_that_names_its_authors(library):  # noqa: F811
    say = [SAY[0], about(2, "Zou et al. @ use gradients.", ZOU)]
    found = library(say)
    cited(*say, authors=TWO)
    assert texts(shown(found, unit([1])))[0][1][1] == "Zou et al. [1] use gradients."


def test_only_the_sentences_about_it(library):  # noqa: F811
    say = [SAY[0], about(2, "Some attacks build a suffix @.", ZOU, work(1))]
    library(say)
    cited(*say)
    with Catalog(cfg.settings.catalog.path) as catalog:
        assert citations.only_about(catalog, ZOU) == [(sha("P1"), "s1")]


def test_who_left_the_corpus_says_nothing(library):  # noqa: F811
    """L'indice di una ripresa ha ancora i suoi passaggi."""
    say = [*SAY, about(4, "GCG @ is an optimizer.", ZOU)]
    found = library(say)
    cited(*say, authors=TWO | {4: ["Eva Bianchi"]})
    with Catalog(cfg.settings.catalog.path) as catalog:
        acquisition.remove(catalog, sha("P2"), reason="prova")
    assert texts(shown(found, unit([1])))[0][1] == [
        "GCG [1] builds a suffix.", "GCG [1] is an optimizer."]


def test_a_sentence_about_the_work_that_extends_it(library):  # noqa: F811
    """Il richiamo è uno solo, ma la frase nomina anche un'altra opera, ed è di lei che parla."""
    text = "AutoDAN extends GCG [1] with a genetic algorithm."
    other = {"start": 0, "end": 7, "ref_local_id": "b9", "work_id": work(9), "sid": "s1"}
    zous = {"start": 20, "end": 23, "ref_local_id": "b1", "work_id": ZOU, "sid": "s1"}
    found = library([sentences(1, 0, ("REPORTED", text), callouts=[other, zous]), SAY[1]])
    cited(sentences(1, 0, ("REPORTED", text), callouts=[zous]), SAY[1], authors=TWO)
    assert named(shown(found, unit([1]))) == []


def test_the_same_sentence_has_the_same_number(library):  # noqa: F811
    """Tra un avvio e la ripresa ``resolve`` riconosce un altro richiamo: le frasi scelte sono
    altre, e una citazione già scritta resta alla sua o a nessuna."""
    third = about(4, "GCG @ is an optimizer.", ZOU, section_role=SectionRole.INTRODUCTION.value)
    found = library([*SAY, third])
    cited(*SAY, authors=TWO)
    before = shown(found, unit([1])).sources[2]
    cited(third, authors={4: ["Eva Bianchi"]})
    found._contexts.clear()
    after = shown(found, unit([1])).sources[2]
    assert list(after.said)[0] not in before.said and len(after.said) == 3
    assert {sid: after.said[sid] for sid in before.said} == before.said
    assert {sid: after.ref(sid) for sid in before.said} == {
        sid: before.ref(sid) for sid in before.said}


def test_three_papers_are_enough_and_first_those_who_describe(library):  # noqa: F811
    role = {n: SectionRole.INTRODUCTION if n % 2 else SectionRole.RESULTS for n in range(1, 7)}
    say = [about(n, f"Paper {n} says that @ builds a suffix.", ZOU, section_role=role[n].value)
           for n in role]
    # Lo stesso cognome con un'altra iniziale è un'altra persona.
    found = library(say)
    cited(*say, authors={n: [f"{chr(64 + n)}. Li"] for n in role})
    [(_, said)] = named(shown(found, unit([2])))
    assert sorted(text.split()[1] for _, text in said.values()) == ["1", "3", "5"]


def test_the_name_that_others_give_it(library):  # noqa: F811
    """Chi è nella sezione non lo dice: lo dicono le altre frasi che si mostrano."""
    say = [about(1, "One attack @ builds a suffix.", ZOU), *(
        about(n, "The GCG attack @ uses gradients.", ZOU) for n in (2, 3))]
    found = library([say[0].model_copy(update={"section_role": SectionRole.RESULTS}), *say[1:]])
    cited(*say, authors=TWO | {3: ["Cy Wu"]})
    assert shown(found, unit([1])).sources[2].name == "GCG"


def test_a_name_of_two_works_is_of_neither():
    def called(*passages):
        return context._called(passages)

    both = [about(n, "The GCG attack @ is known.", ZOU) for n in (1, 2)]
    assert called(*both) == {ZOU: "GCG"}
    # Uno solo può voler dire «le prove di GCG», citando chi le ha raccolte.
    assert called(both[0]) == called(both[0], about(1, both[0].text, ZOU, order=1)) == {}
    assert called(*both, about(3, "The GCG attack @ is known.", work(5))) == {}
    linked = [about(n, "The attack @ is known.", ZOU) for n in (1, 2)]
    for one in linked:
        one.text = one.text.replace("[1]", "GCG")  # il nome stesso è il richiamo
    assert called(*linked) == {ZOU: "GCG"}
    for one in both:
        one.callouts[0].work_id = None
    assert called(*both) == {}


def test_a_cited_work_without_an_identity_is_not_named(library):  # noqa: F811
    assert named(shown(library(SAY), unit([1]))) == []


def test_a_document_that_nobody_recognized_is_not_named(library):  # noqa: F811
    other = f"doc:{sha('altro')[:16]}"  # nel corpus, ma non si sa quale opera è
    say = [about(n, "The filter @ is fast.", other) for n in (1, 2)]
    found = library(say)
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog.add_document(sha("altro"), files=["c.pdf"], title="A", category="A", source="t")
    cited(*say, authors=TWO)
    assert named(shown(found, unit([1]))) == []


def test_the_most_named_come_first_and_only_in_their_place(library, monkeypatch):  # noqa: F811
    others = [sentences(n, 0, ("OWN", f"We propose method {n}.")) for n in range(10, 30)]
    found = library([about(1, "Some defenses exist @.", *map(work, range(10, 30))),
                     about(1, "One is better @.", work(25), order=1), *others],
                    [(work(n), backed(n)) for n in range(10, 30)])
    made = shown(found, unit([1]))
    keys = [key for key, _ in named(made)]
    assert keys[0] == "Rossi_2045_P25" and len(keys) == 12
    monkeypatch.setattr(cfg.settings.agents, "writer_context_tokens",
                        made.pack.tokens["total"] - made.pack.tokens["named"] + 300)
    found._contexts.clear()
    less = shown(found, unit([1]))
    assert 0 < len(named(less)) < 12 and less.pack.tokens["passages"] == made.pack.tokens[
        "passages"]


def test_the_named_works_have_their_place(library, monkeypatch):  # noqa: F811
    """Un decimo: anche se i passaggi del paper lo riempirebbero."""
    found = library([*(about(1, f"Defense {n} is like this one @. " + "It is a long story. " * 40,
                             work(3), order=n) for n in range(5)),
                     sentences(3, 0, ("OWN", "We propose a filter.")),
                     sentences(4, 0, ("OWN", "It works."))], [(work(3), backed(3))])
    whole = shown(found, unit([1])).pack
    room = whole.tokens["total"] - whole.tokens["named"]
    monkeypatch.setattr(cfg.settings.agents, "writer_context_tokens", room)
    found._contexts.clear()
    pack = (made := shown(found, unit([1]))).pack
    assert len(named(made)) == 1 and pack.tokens["total"] <= room
    assert len(pack.dropped) == 1 and len(pack.shown_chunk_ids) == 4

    # Senza posto resta la scheda del suo paper: di un altro non si dice che ha perso un passaggio.
    monkeypatch.setattr(cfg.settings.agents, "writer_context_tokens", 1)
    found._contexts.clear()
    pack = shown(found, unit([1], [4])).pack
    assert [one.work_id for one in pack.dropped] == [work(1)] * 5
    assert [one.work_id for one in pack.not_shown] == [work(4)]


def test_the_judge_reads_what_the_others_say(library, monkeypatch):  # noqa: F811
    found = library(SAY)
    cited(*SAY, authors=TWO)
    asked = unit([1], target_length_words=100)
    sources = shown(found, asked).sources
    everywhere(monkeypatch, llm := Llm())
    one, two = sources[2].said
    text = (f"GCG is an attack [P2.{two}]. Zou et al. presented it in 2023 [P2.{one}, P2.{two}]. "
            + FILL)
    after, result = verify_section(asked, SectionDraft(
        section_key="s1_1", iteration=1, status=SectionStatus.DRAFTED).rewritten(
            draft.mark(text, sources)), found)
    assert after.status is SectionStatus.VERIFIED, after.defects
    assert result.details[1].evidence == [f"{sha('P1')}:s1", f"{sha('P2')}:s1"]
    prompt = llm.asked("critic")[0]
    assert ("Paper: «Universal and Transferable Attacks», Andy Zou, Zifan Wang, 2023\n"
            f"What other papers say of it:\n{two} T: The GCG attack [1] uses gradients.\n\n"
            "### 2") in prompt
    assert "The passages they come from" not in prompt  # sono di chi ne parla


def test_the_bibliography_has_the_works_that_can_be_named(library, tmp_path):  # noqa: F811
    library(SAY)
    cited(*SAY, authors=TWO)
    with Catalog(cfg.settings.catalog.path) as catalog:
        assert citations.named_by_many(catalog) == {ZOU}
        catalog._execute("UPDATE refs SET work_id = NULL WHERE doc_id = ?", (sha("P2"),))
        assert citations.named_by_many(catalog) == set()  # uno solo non basta
        catalog._execute("UPDATE refs SET work_id = ? WHERE doc_id = ?", (ZOU, sha("P2")))
        key = catalog.get_work(ZOU).bibtex_key
        document = release(catalog, tmp_path / "out")
    assert document.documents == 2  # non è nel corpus
    validate_citation_integrity(f"[{key}]", tmp_path / "out" / "references.bib")


def test_write_wants_them_in_the_bibliography(library, tmp_path, monkeypatch):  # noqa: F811
    """Con una bibliografia di prima si ferma, e non dopo aver scritto."""
    library(SAY)
    monkeypatch.setattr(cfg.settings.output, "base_dir", str(tmp_path / "out"))
    with Catalog(cfg.settings.catalog.path) as catalog:
        for number in (1, 2):
            identity.put(catalog, work(number), (preprint(
                f"P{number}", arxiv_id=work(number).removeprefix("arxiv:"),
                authors=("Ada Rossi",), year=2020 + number),), "1", sha(f"P{number}"))
        release(catalog, tmp_path / "out")
        REQUIRE(catalog)
    cited(*SAY, authors=TWO)
    with Catalog(cfg.settings.catalog.path) as catalog:
        with pytest.raises(IndexNotReady, match="corpus release"):
            REQUIRE(catalog)
        release(catalog, tmp_path / "out")
        REQUIRE(catalog)


def test_a_whole_write_cites_a_work_that_the_corpus_does_not_have(index, monkeypatch):  # noqa: F811
    """Dal PDF al LaTeX: due paper dicono che cos'è GCG, il survey lo cita con la sua chiave."""
    names = "abcdef"
    for name in names:
        index.pdf(name, "Prompt Injection")
        index.grobid.answers[name] = Reply(200, tei_fakes.tei("".join(
            tei_fakes.div("".join(map(tei_fakes.s, said)), head=head, n=str(n))
            for n, (head, said) in enumerate((
                ("Introduction", [f"The GCG attack {tei_fakes.ref('[1]', 'b0')} builds a suffix. ",
                                  *["Models refuse some prompts. "] * 30]),
                ("Results", [f"We propose the filter {name}, sentence {i}. " for i in range(30)])
            ), start=1)), title=f"Paper {name}", bibliography=tei_fakes.entry("b0", "Zou", "2023")))
    index.ingest()
    with Catalog(cfg.settings.catalog.path) as catalog, catalog.transaction():
        for n, name in enumerate(names, start=1):
            identity.put(catalog, work(n), (preprint(
                f"Paper {name}", arxiv_id=work(n).removeprefix("arxiv:"),
                authors=(f"Ada Rossi{name}",), year=2020),), "1", sha(name))
        zou(catalog, [(sha(name), "b0") for name in names])
        key = catalog.get_work(ZOU).bibtex_key
    assert index() == 0
    out = cfg.settings.output
    assert index.corpus.cli("corpus", "release", "--out", out.base_dir) == 0
    carded(index, monkeypatch, names, "s32")

    class Names(Llm):
        @staticmethod
        def section(prompt: str) -> str:
            [(number, sid)] = re.findall(
                r"=== P(\d+) NAMED ===\n.*\nWhat other papers say of it:\n(s\d+) T: ", prompt)
            return f"GCG is an attack of 2023 [P{number}.{sid}]. {Llm.section(prompt)}"

    everywhere(monkeypatch, Names())
    assert index.corpus.cli("--run-id", "w", "write", "--outline", str(FIXTURE)) == 0
    made = runs_base().parent
    assert f"GCG is an attack of 2023 [{key}]." in next(made.rglob("survey.md")).read_text()
    assert f"\\cite{{{key}}}" in next(made.rglob("survey.tex")).read_text()
