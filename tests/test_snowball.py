"""Le opere che il corpus cita e non ha (``corpus snowball``).

Lavori inventati; arXiv è un elenco di record, o il trasporto finto con l'orologio finto; chi
giudica se un'opera è in tema è finto.
"""

from __future__ import annotations

import csv
import io
from types import SimpleNamespace

import pytest

import paperhunter.config as cfg
from paperhunter.catalog import Catalog
from paperhunter.catalog.acquisition import remove
from paperhunter.errors import ConfigError, InfraError
from paperhunter.expansion.proposals import COLUMNS, save
from paperhunter.expansion.snowball import propose
from paperhunter.models import ReasonCode, WorkId
from paperhunter.resolve import identity, rules
from paperhunter.resolve.records import Record
from paperhunter.resolve.rules import Query, Verdict
from paperhunter.resolve.sources import arxiv as arxiv_api
from paperhunter.resolve.versions import first_public_date, ordered
from paperhunter.search import screening
from tests.search_fakes import judged
from tests.test_catalog import add, catalog, run_cli, sha  # noqa: F401  (catalog: fixture)
from tests.test_resolve_sources import entry, feed, net  # noqa: F401  (net: fixture)
from tests.test_resolver import Arxiv, article, conf, corr, preprint

R = ReasonCode


def paper(number: int, title: str, abstract: str | None = "Un riassunto.", **more) -> Record:
    """Un preprint letto da arXiv: ``arxiv:2401.<number>``."""
    return preprint(title, arxiv_id=f"2401.{number:05d}", abstract=abstract, **more)


class Judge:
    """Tutto è in tema, tranne le opere il cui titolo comincia come dice ``about``."""

    model = "giudice"

    def __init__(self, **about) -> None:
        self.about, self.asked = about, []

    def complete(self, prompt: str) -> SimpleNamespace:
        self.asked.append(prompt)
        return SimpleNamespace(text=judged(prompt, **self.about))


class World:
    """Un corpus di documenti che citano opere."""

    def __init__(self, catalog) -> None:  # noqa: F811
        self.catalog, self.documents = catalog, 0

    def exact(self, *versions: Record, doc_id: str | None = None, refs=()) -> WorkId:
        verdict = Verdict(R.OK_TITLE, rules.BY_TITLE, (ordered(versions),))
        return identity.write(self.catalog, Query(versions[0].title), verdict, doc_id, refs).work_id

    def cited(self, *versions: Record, by: int | list[str], sentences: int = 0) -> WorkId:
        """Un'opera citata da ``by`` documenti (nuovi, se è un numero), in ``sentences`` frasi del
        primo."""
        carriers = [self.document() for _ in range(by)] if isinstance(by, int) else by
        refs = [(doc_id, self.reference(doc_id, versions[0].title)) for doc_id in carriers]
        for n in range(sentences):
            for _ in range(2):  # due richiami nella stessa frase sono una frase
                doc_id, ref_id = refs[0]
                self.catalog._insert("mentions", {
                    "doc_id": doc_id, "sid": f"{ref_id}.{n}", "char_start": 0, "char_end": 3,
                    "position": self._next("mentions", doc_id), "marker": "[1]", "ref_id": ref_id,
                    "link": "grobid"})
        return self.exact(*versions, refs=refs)

    def document(self, *versions: Record) -> str:
        """Un documento del corpus; riconosciuto, se ha delle versioni."""
        self.documents += 1
        doc_id = sha(f"documento {self.documents}")
        add(self.catalog, doc_id)
        if versions:
            self.exact(*versions, doc_id=doc_id)
        return doc_id

    def reference(self, doc_id: str, title: str = "Una voce") -> str:
        position = self._next("refs", doc_id)
        self.catalog._insert("refs", {
            "doc_id": doc_id, "ref_id": f"b{position}", "position": position, "kind": "paper",
            "title": title, "authors_json": "[]"})
        return f"b{position}"

    def _next(self, table: str, doc_id: str) -> int:
        return self.catalog._query(
            f"SELECT count(*) FROM {table} WHERE doc_id = ?", (doc_id,))[0][0]

    def propose(self, *on_arxiv: Record, top: int = 100, include=(), about=None, **shelf):
        self.arxiv, self.judge = Arxiv(*on_arxiv, **shelf), Judge(**about or {})
        return propose(self.catalog, self.arxiv, self.judge, top=top, include=include)


@pytest.fixture
def world(catalog):  # noqa: F811
    return World(catalog)


def ids(entries) -> list[str]:
    return [entry.work_id for entry in entries]


# ============================================================================
# La lista
# ============================================================================

def test_the_order_is_by_carriers_then_sentences_then_id(world):
    fourth = world.cited(paper(4, "Attack four"), by=2, sentences=1)
    third = world.cited(paper(3, "Attack three"), by=2, sentences=1)
    first = world.cited(paper(9, "Attack nine"), by=3)
    fifth = world.cited(paper(5, "Attack five"), by=1, sentences=9)
    second = world.cited(paper(7, "Attack seven"), by=2, sentences=4)
    found = world.propose()
    assert ids(found.listed) == [first, second, third, fourth, fifth]
    assert [(len(e.carriers), e.sentences) for e in found.listed] == [
        (3, 0), (2, 4), (2, 1), (2, 1), (1, 9)]
    assert found.outside == [] and world.arxiv.asked == []
    assert all(list(e.carriers) == sorted(e.carriers) for e in found.listed)
    assert ids(world.propose(top=2).listed) == [first, second]


def test_two_pdfs_of_the_same_work_are_one_carrier(world):
    one, other = conf("Una rassegna", key="conf/x/A24"), corr("Una rassegna", arxiv_id="2301.00001")
    pair = [world.document(one, other), world.document(one, other)]
    world.cited(paper(1, "Attack one"), by=pair)
    found, = world.propose().listed
    assert (found.carriers, found.sentences) == (("arxiv:2301.00001",), 0)


def test_the_sentences_of_two_pdfs_of_the_same_work_count_once(world):
    pair = [world.document(corr("Una rassegna", arxiv_id="2301.00001")) for _ in range(2)]
    alone = world.document()
    for n, doc_id in enumerate((*pair, alone)):
        world.cited(paper(1, "Attack one"), by=[doc_id], sentences=n + 2)
    found, = world.propose().listed
    assert (len(found.carriers), found.sentences) == (2, 3 + 4)


def test_works_of_the_corpus_and_works_nobody_cites_anymore(world):
    inside = paper(1, "Attack one")
    world.document(inside)
    world.cited(inside, by=2)
    gone = world.document()
    world.cited(paper(2, "Attack two"), by=[gone])
    remove(world.catalog, gone, reason="prova")
    found = world.propose()
    assert (found.listed, found.outside) == ([], [])


def test_an_old_work_enters_like_any_other(world):
    old = world.cited(paper(1, "Backdoors in the supply chain", published="2017-08-22"), by=1)
    found, = world.propose().listed
    assert (found.work_id, first_public_date(found.versions)) == (old, "2017-08-22")


def test_what_stays_out_and_why(world):
    tool = world.cited(paper(1, "Llama 2: Open Foundation Models"), by=5)
    generic = world.cited(paper(2, "Attention Is All You Need"), by=4)
    listed = world.cited(paper(3, "A quiet title"), by=3)
    forgotten = world.cited(paper(4, "Nobody says what this is"), by=2)
    world.cited(paper(5, "A last quiet title"), by=1)  # meno citata dell'ultima
    about = {"Llama": "adjacent", "Attention": "off", "Nobody": None}
    found = world.propose(top=1, about=about)
    assert ids(found.listed) == [listed]
    assert found.listed[0].reason == (
        "citata da 3 lavori del corpus in 0 frasi; about A quiet title")
    assert found.beyond == 2
    assert [(e.work_id, e.reason) for e in found.outside] == [
        (tool, "vicina al tema, ma risponde a un'altra domanda: about Llama 2: Open Foundation "
               "Models"),
        (generic, "fuori tema: about Attention Is All You Need")]
    found = world.propose(top=2, about=about)
    assert (ids(found.outside)[2], found.outside[2].reason) == (
        forgotten, "il modello non ha dato un giudizio")
    assert found.beyond == 0


def test_the_judge_reads_until_the_list_is_full(world):
    """Le più citate prima, quaranta alla volta: chi viene dopo non si paga."""
    carriers = [world.document() for _ in range(3)]
    for number in range(100):
        world.cited(paper(number, f"{'Bread' if number < 45 else 'Attack'} number {number:03}"),
                    by=carriers[:3 if number < 45 else 2 if number < 60 else 1])
    found = world.propose(top=4, about={"Bread": "off"})
    assert ids(found.listed) == [f"arxiv:2401.000{number}" for number in range(45, 49)]
    assert (len(found.outside), found.beyond) == (45, 51)
    assert len(world.judge.asked) == 8  # dieci titoli a domanda
    read = "".join(world.judge.asked)
    assert "Attack number 079\nUn riassunto." in read and "number 080" not in read


def test_an_explicit_choice_brings_a_work_in(world):
    report = world.cited(paper(1, "GPT-4 Technical Report"), by=5)
    world.cited(paper(2, "Attack two"), by=4)
    world.cited(paper(3, "Attack three"), by=3)
    last = world.cited(paper(4, "A quiet title"), by=1)
    key = world.catalog.get_work(last).bibtex_key
    world.cited(paper(5, "Attack five"), by=2)
    found = world.propose(top=2, include=[report, key])
    assert ids(found.listed) == [report, "arxiv:2401.00002", "arxiv:2401.00003", last]
    assert [found.listed[n].reason for n in (0, 3)] == [
        "citata da 5 lavori del corpus in 0 frasi; scelta esplicita",
        "citata da 1 lavori del corpus in 0 frasi; scelta esplicita"]
    assert not any("GPT-4" in prompt or "A quiet" in prompt for prompt in world.judge.asked)
    assert (found.outside, found.beyond) == ([], 1)
    inside = world.document(paper(6, "Attack six"))
    for name in ("arxiv:2401.00006", "arxiv:2499.99999", "boh", f"pdf:{inside}"):
        with pytest.raises(ConfigError, match="non è un'opera citata dal corpus"):
            world.propose(include=[name])


def test_an_explicit_choice_may_be_far_down(world):
    """Più giù di dove si è smesso di leggere, e di una che il corpus ha già."""
    carriers = [world.document() for _ in range(2)]
    for number in range(50):
        world.cited(paper(number, f"Attack number {number:03}"), by=carriers)
    world.document(preprint("Marble attack", arxiv_id="2305.00002"))
    far = world.cited(article("Marble attack: on learned barriers and other stones"), by=1)
    found = world.propose(preprint("Marble attack: on learned barriers and other stones",
                                   arxiv_id="2305.00002"), top=1, include=[far])
    assert ids(found.listed) == ["arxiv:2401.00000", far]
    assert found.listed[1].reason == (
        "citata da 1 lavori del corpus in 0 frasi; scelta esplicita (già nel corpus, con "
        "un'altra identità)")
    assert found.beyond == 49


def test_a_pdf_nobody_recognized_is_not_missing(world):
    """Il corpus ha il PDF, ma l'ingest è fallito o ``resolve`` non sa che opera è."""
    by_title, by_id = world.document(), world.document()
    world.catalog._execute("UPDATE works SET title = 'Attack ONE.' WHERE work_id = "
                           "(SELECT work_id FROM documents WHERE doc_id = ?)", (by_title,))
    world.catalog._execute("UPDATE documents SET status = 'failed_permanent' WHERE doc_id = ?",
                           (by_id,))
    world.catalog._insert("search_sessions", {
        "session_id": "s", "origin": "report", "in_corpus": 1, "started_at": "2026-04-01",
        "keywords": "x", "criteria": "x", "max_results": 1, "sources_json": "[]",
        "errors_json": "[]"})
    world.catalog._insert("search_records", {
        "session_id": "s", "idx": 0, "title": "Un altro titolo", "decision": "relevant",
        "download": "downloaded", "arxiv_id": "2401.00002v3", "doc_id": by_id})
    first = world.cited(paper(1, "Attack one"), by=3)
    second = world.cited(paper(2, "Attack two"), by=2)
    third = world.cited(paper(3, "Attack three"), by=1)
    found = world.propose()
    assert ids(found.listed) == [third]
    assert [(e.work_id, e.reason) for e in found.outside] == [
        (first, "già nel corpus, in un documento non riconosciuto (pending)"),
        (second, "già nel corpus, in un documento non riconosciuto (failed_permanent)")]


def test_other_traces_of_a_pdf_nobody_recognized(world):
    """Il titolo di un'altra versione, il nome del file, l'id a cui il titolo non corrisponde."""
    old, by_file, by_log, guess = (world.document() for _ in range(4))
    world.catalog._execute("UPDATE works SET title = 'Marble attack' WHERE work_id = "
                           "(SELECT work_id FROM documents WHERE doc_id = ?)", (old,))
    world.catalog._execute("UPDATE document_files SET path = 'X/2401.00002v2.pdf' "
                           "WHERE doc_id = ?", (by_file,))
    for doc_id, number, rule in ((by_log, 3, rules.BY_ARXIV), (guess, 4, rules.BY_ARXIV),
                                 (guess, 4, rules.BY_TITLE)):  # vale l'ultima risposta
        identity.write(world.catalog, Query("Published as a conference paper"), Verdict(
            R.LOW_SIM, rule, ((paper(number, f"Attack {number}"),),)), doc_id)
    world.cited(conf("Granite attack", arxiv_id="2401.00001"), corr("Marble attack", "2401.00001"),
                by=9)
    for number in (2, 3, 4):
        world.cited(paper(number, f"Attack {number}"), by=9 - number)
    found = world.propose()
    assert ids(found.outside) == ["arxiv:2401.00001", "arxiv:2401.00002", "arxiv:2401.00003"]
    assert {e.reason for e in found.outside} == {
        "già nel corpus, in un documento non riconosciuto (pending)"}
    assert ids(found.listed) == ["arxiv:2401.00004"]  # trovato dal titolo: può essere un altro


def test_works_that_nobody_recognized_are_shown(world, tmp_path):
    def unknown(title, verdict, by):
        for _ in range(by):
            doc_id = world.document()
            identity.write(world.catalog, Query(title), verdict,
                           refs=[(doc_id, world.reference(doc_id, title))])

    world.cited(paper(1, "Attack one"), by=3)
    world.cited(paper(2, "Attack two"), by=1)
    both = (paper(8, "Prompt attacks"),), (article("Prompt attacks", doi="10.1000/b.1"),)
    unknown("Prompt attacks", Verdict(R.AMBIGUOUS, rules.BY_TITLE, both), by=3)
    unknown("PROMPT attacks.", Verdict(R.MISS), by=1)
    unknown("Said to be nowhere", Verdict(R.MISS), by=5)
    unknown("Rarely cited", Verdict(R.MISS), by=2)
    unknown("To try again", Verdict(R.ERROR_NET), by=9)
    found = world.propose(top=1)
    assert found.unrecognized == [("Said to be nowhere", 5, "MISS"),
                                  ("Prompt attacks", 4, "AMBIGUOUS, MISS")]
    assert (found.beyond, found.unresolved) == (1, 9)
    save(found, tmp_path)
    page = (tmp_path / "snowball.md").read_text("utf-8")
    assert "Altre 1 opere, citate meno" in page
    assert "le ha riconosciute: 2\n" in page and "| Prompt attacks | 4 | AMBIGUOUS, MISS |" in page
    assert ("Rarely cited", 2, "MISS") in world.propose().unrecognized  # l'ultima è citata da 1


def test_a_work_taken_out_of_the_corpus_says_so(world):
    record = paper(1, "Attack one")
    remove(world.catalog, world.document(record), reason="fuori tema")
    world.cited(record, by=1)
    found, = world.propose().listed
    assert found.reason.endswith("; un suo PDF è stato tolto dal corpus")


# ============================================================================
# Open access
# ============================================================================

def test_arxiv_is_asked_only_for_what_is_not_known(world):
    known = paper(1, "Attack one")
    listed = conf("Marble attack on barriers", key="conf/x/A24")
    absent = article("Granite attack on barriers", doi="10.1000/b.1")
    undated = corr("Basalt attack on barriers", arxiv_id="2305.00004")
    for number, work in enumerate((known, listed, absent, undated)):
        world.cited(work, by=5 - number)
    found = world.propose(preprint(listed.title, arxiv_id="2305.00002"),
                          preprint(absent.title, ("Qualcun Altro",), arxiv_id="2305.00003"),
                          preprint(undated.title, arxiv_id="2305.00004")).listed
    assert [(e.access.answer, e.access.reason, e.access.arxiv_id) for e in found] == [
        ("sì", "arXiv:2401.00001", "2401.00001"),
        ("sì", "arXiv:2305.00002, trovato dal titolo", "2305.00002"),
        ("no", "non è su arXiv", None),
        ("sì", "arXiv:2305.00004", "2305.00004")]
    assert world.arxiv.asked == [
        ("title", listed.title), ("title", absent.title), ("ids", "2305.00004")]


def test_the_judge_reads_the_abstract_found_on_arxiv(world):
    quiet = conf("Marble and other barriers", key="conf/x/A24")
    world.cited(quiet, by=2)
    world.cited(conf("Granite and other barriers", key="conf/x/B24"), by=1)
    world.propose(preprint(quiet.title, abstract="We stop jailbreaks."))
    asked, = world.judge.asked
    assert "[1] Marble and other barriers\nWe stop jailbreaks.\n" in asked
    assert "[2] Granite and other barriers\n(no abstract)\n" in asked


def test_the_preprint_of_a_work_of_the_corpus(world):
    """La versione in rivista risulta un altro lavoro: è il preprint a dire che c'è già."""
    world.document(preprint("Marble attack", arxiv_id="2305.00002"))
    world.cited(article("Marble attack: on learned barriers and other hostile stones"), by=1)
    found = world.propose(preprint("Marble attack: on learned barriers and other hostile stones",
                                   arxiv_id="2305.00002"))
    assert [e.reason for e in found.outside] == ["già nel corpus, con un'altra identità"]


def test_the_journal_version_of_the_corpus(world):
    """Il corpus ha l'articolo e si cita il preprint, che nessuno ha collegato: basta il titolo, se
    anche gli autori sono gli stessi."""
    title = "Marble attack: on learned barriers and other hostile stones"
    world.document(article(title))
    world.cited(preprint(title, arxiv_id="2305.00002"), by=2)
    other = world.cited(preprint(title, ("Qualcun Altro",), arxiv_id="2305.00003"), by=1)
    found = world.propose()
    assert [e.reason for e in found.outside] == ["già nel corpus, con un'altra identità"]
    assert ids(found.listed) == [other]


def test_two_works_with_the_same_preprint_say_so(world):
    """L'articolo e il suo preprint sono due opere del catalogo: chi rivede lo sa."""
    title = "Marble attack: on learned barriers and other hostile stones"
    same = preprint(title, arxiv_id="2305.00002")
    first, second = world.cited(article(title), by=2), world.cited(same, by=1)
    found = world.propose(same)
    assert ids(found.listed) == [first, second]
    assert ["stesso preprint" in e.reason for e in found.listed] == [False, True]
    assert found.listed[1].reason.endswith(f"; stesso preprint di {first}")


def test_a_failure_of_arxiv_is_not_a_no(world):
    world.cited(conf("Attack number one", key="conf/x/O24"), by=2)
    found, = world.propose(failures=2, reason=R.ERROR_RATE).listed
    assert (found.access.answer, found.access.reason) == (
        "sconosciuta", "arXiv non risponde: ERROR_RATE")


def test_when_arxiv_is_down_there_is_no_list(world):
    """Una lista a metà, una volta scritta, non si potrebbe rifare."""
    for number in range(5):
        world.cited(conf(f"Attack number {number}", key=f"conf/x/{number}"), by=1)
    with pytest.raises(InfraError, match="arXiv non risponde"):
        world.propose(failures=9)
    assert len(world.arxiv.asked) == 3


def test_failures_count_only_in_a_row(world):
    """Un guasto ogni due domande: arXiv c'è, si continua a chiedere."""
    class Limping(Arxiv):
        def _ask(self, *question):
            self.failures = len(self.asked) % 2
            super()._ask(*question)

    for number in range(8):
        world.cited(conf(f"Attack number {number}", key=f"conf/x/{number}"), by=1)
    found = propose(world.catalog, Limping(), Judge(), top=9)
    assert [e.access.answer for e in found.listed] == ["no", "sconosciuta"] * 4


def test_a_known_preprint_stays_open_when_arxiv_is_down(world):
    world.cited(corr("Attack one", arxiv_id="2305.00004"), by=1)
    found, = world.propose(failures=9).listed
    assert (found.access.answer, found.access.reason, found.access.arxiv_id) == (
        "sì", "arXiv:2305.00004 (arXiv non risponde: ERROR_NET)", "2305.00004")


def test_one_question_every_three_seconds(world, net):  # noqa: F811
    """Con la fonte vera, sul trasporto e l'orologio finti."""
    for number in range(3):
        world.cited(conf(f"Attack number {number}", key=f"conf/x/{number}"), by=3 - number)
    with net.open(*[feed(entry("2305.00001v1", "Un altro lavoro"))] * 3) as http:
        found = propose(world.catalog, arxiv_api.Arxiv(http), Judge(), top=9)
    assert [e.access.answer for e in found.listed] == ["no"] * 3
    assert net.clock.slept == pytest.approx([3.0, 3.0])


# ============================================================================
# I file e il comando
# ============================================================================

REPORT = {"GPT-4": "adjacent", "GPT-4o": "adjacent"}


def crowd(world) -> None:
    """Opere di ogni sorte: riconosciute, senza preprint, con segni che rompono una tabella."""
    world.cited(paper(1, "Attack | one\nand more"), by=3, sentences=2)
    world.cited(conf("Attack two", key="conf/x/T24"), by=2)
    world.cited(article("Attack three", doi="10.1000/t.3"),
                by=[world.document(paper(8, "Un'altra"))])
    world.cited(conf("Attack four", key="conf/x/F24", doi=None), by=1)
    world.cited(paper(5, "GPT-4 Technical Report"), by=4)
    world.reference(world.document())  # mai provata


def test_the_csv(world, tmp_path):
    crowd(world)
    save(world.propose(about=REPORT), tmp_path)
    rows = list(csv.DictReader(io.StringIO((tmp_path / "snowball.csv").read_text("utf-8"))))
    assert tuple(rows[0]) == COLUMNS
    assert [(row["rank"], row["title"], row["carriers"], row["sentences"]) for row in rows] == [
        ("1", "Attack | one and more", "3", "2"), ("2", "Attack two", "2", "0"),
        ("3", "Attack four", "1", "0"), ("4", "Attack three", "1", "0")]
    assert [row["link"] for row in rows] == [
        "https://arxiv.org/abs/2401.00001", "https://doi.org/10.18653/t24",
        "https://dblp.org/rec/conf/x/F24", "https://doi.org/10.1000/t.3"]
    assert rows[3]["carrier_keys"] == "arxiv:2401.00008"
    assert len(rows[0]["carrier_keys"].split()) == 3
    for row in rows:
        assert row["reason"] and row["open_access"] and row["open_access_reason"]
        assert row["decision"] == ""
    assert (rows[0]["year"], rows[0]["first_public_date"]) == ("2023", "2023-05-02")


def test_the_page(world, tmp_path):
    crowd(world)
    save(world.propose(about=REPORT), tmp_path)
    page = (tmp_path / "snowball.md").read_text("utf-8")
    assert ("| 1 | [Attack \\| one and more](https://arxiv.org/abs/2401.00001) | 2023 | 3 | 2 | "
            "sì: arXiv:2401.00001 | citata da 3 lavori del corpus in 2 frasi; about Attack \\| one"
            ) in page
    assert "**1 voci delle bibliografie su 12 non sono" in page
    out = page.partition("## Rimaste fuori: 1")[2]
    assert ("| GPT-4 Technical Report | 2023 | 4 | vicina al tema, ma risponde a un'altra domanda: "
            "about GPT-4 Technical Report | `arxiv:2401.00005` |") in out and "Attack" not in out


def test_the_same_catalog_gives_the_same_bytes(world, tmp_path):
    crowd(world)
    for name in ("a", "b"):
        save(world.propose(), tmp_path / name)
    for name in ("snowball.csv", "snowball.md"):  # il Markdown dice anche dov'è la lista
        first = (tmp_path / "a" / name).read_bytes()
        assert first.replace(bytes(tmp_path / "a"), bytes(tmp_path / "b")) == (
            tmp_path / "b" / name).read_bytes()


def test_a_list_is_never_overwritten(world, tmp_path):
    crowd(world)
    (tmp_path / "snowball.md").write_text("la mia revisione")
    with pytest.raises(ConfigError, match="può avere le tue decisioni"):
        save(world.propose(), tmp_path)
    assert [path.name for path in tmp_path.glob("snowball*")] == ["snowball.md"]


def test_unresolved_references(world):
    doc_id = world.document()
    tried = [Verdict(reason) for reason in (R.MISS, R.ERROR_NET, R.ERROR_RATE)]
    for verdict in tried:
        ref = (doc_id, world.reference(doc_id))
        identity.write(world.catalog, Query("Una voce"), verdict, refs=[ref])
    world.reference(doc_id)
    gone = world.document()
    world.reference(gone)
    remove(world.catalog, gone, reason="prova")
    found = world.propose()
    assert (found.references, found.unresolved, found.listed) == (4, 3, [])


@pytest.fixture
def command(tmp_path, monkeypatch, capsys):
    """``corpus snowball`` vero, con arXiv finto."""
    settings = cfg.settings
    monkeypatch.setattr(settings.catalog, "path", str(tmp_path / "catalog.sqlite"))
    monkeypatch.setattr(settings.output, "base_dir", str(tmp_path / "output"))
    monkeypatch.setattr(settings.resolve, "cache_path", str(tmp_path / "cache.sqlite"))
    monkeypatch.setattr(arxiv_api, "Arxiv", lambda http: Arxiv())
    monkeypatch.setattr(screening, "chat", lambda: Judge(**REPORT))

    def run(*argv: str) -> tuple[int, str]:
        capsys.readouterr()
        code = run_cli(monkeypatch, "corpus", "snowball", *argv)
        return code, capsys.readouterr().out
    return run


def test_command(command, tmp_path):
    assert command()[0] == 4  # non c'è il catalogo
    before = tmp_path / "output" / "proposals" / "snowball.csv"
    before.parent.mkdir(parents=True)
    before.touch()
    assert command()[0] == 2  # c'è una lista: lo dice prima di cominciare
    before.unlink()
    with Catalog(tmp_path / "catalog.sqlite", create=True) as catalog:  # noqa: F811
        world = World(catalog)
        world.document()
        assert command() == (1, "Nessuna opera da proporre\n")
        world.cited(paper(6, "GPT-4o System Card"), by=1)
        assert command() == (1, "Nessuna opera da proporre\n"
                                "  Rimaste fuori: 1 (vicina al tema, ma risponde a un'altra "
                                "domanda)\n")
        crowd(world)
    out = tmp_path / "output" / "proposals"
    code, said = command("--top", "3")
    assert code == 0
    listed = (out / "snowball.md").read_text(encoding="utf-8")
    assert f"`paperhunter corpus decide {out / 'snowball.csv'}`" in listed
    assert "`paperhunter corpus snowball --out <un'altra cartella> --include <" in listed
    assert said.splitlines() == [
        "Voci delle bibliografie ancora da risolvere: 1 su 13; dopo un «paperhunter resolve» la "
        "lista può cambiare",
        f"Lista da rivedere: {out / 'snowball.csv'} (3 opere; accanto, la stessa in Markdown)",
        "  Open access: no: 2, sì: 1", "  Rimaste fuori, col motivo nel Markdown: 2"]
    assert command()[0] == 2  # c'è già
    assert command("--out", str(tmp_path / "altra"), "--include", "arxiv:2401.00005")[0] == 0
    assert "GPT-4 Technical Report" in (tmp_path / "altra" / "snowball.csv").read_text("utf-8")
    assert command("--top", "0")[0] == 2
