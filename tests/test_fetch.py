"""I PDF delle opere approvate (``corpus fetch``), con arXiv e il suo orologio finti."""

from __future__ import annotations

import hashlib

import pytest

import paperhunter.config as cfg
from paperhunter.catalog import Catalog, citations, documents
from paperhunter.catalog.acquisition import acquisitions, remove, summary
from paperhunter.errors import ConfigError, InfraError, PaperHunterError
from paperhunter.expansion import fetch, proposals, snowball
from paperhunter.resolve.sources import arxiv as arxiv_api
from paperhunter.resolve.sources import http as http_api
from tests.test_catalog import catalog, run_cli  # noqa: F401  (catalog: fixture)
from tests.test_decide import review
from tests.test_resolve_sources import net, reply  # noqa: F401  (net: fixture)
from tests.test_resolver import conf, corr, resolver
from tests.test_snowball import World, paper

KINDS = {kind.name: kind for kind in (snowball.KIND, proposals.RELATED)}
MAPPING = {"Cartella1": "Prompt Injection"}
CATEGORY = FOLDER = "X"  # quella dei documenti di ``World``


def pdf(number: int) -> bytes:
    return b"%PDF-1.7 " + str(number).encode()


def doc(number: int) -> str:
    return hashlib.sha256(pdf(number)).hexdigest()


@pytest.fixture
def world(catalog, tmp_path, net):  # noqa: F811
    found = World(catalog)
    found.dir, found.net = tmp_path / "pdf", net
    found.dir.mkdir()
    return found


def approve(world, *decisions: str) -> None:
    """Rivede la lista di ora: una decisione per riga."""
    decide(world, proposals.save(world.propose(), world.dir.parent / "lista"), *decisions)


def decide(world, path, *decisions: str) -> None:
    review(path, **{f"_{n}": decision for n, decision in enumerate(decisions, start=1)})
    kind, rows = proposals.read(path, KINDS)
    proposals.decide(world.catalog, resolver(world.catalog), kind, rows, pdf_dir=world.dir)


def run(world, *replies, **options):
    with world.net.open(*replies) as http:
        return fetch.fetch(world.catalog, arxiv_api.Arxiv(http), fetch.wanted(world.catalog, KINDS),
                           pdf_dir=world.dir, mapping=MAPPING, **options)


def rows(world) -> list[tuple]:
    return [tuple(row) for row in world.catalog._query(
        "SELECT work_id, download, error, doc_id FROM search_records ORDER BY rowid")]


def test_an_approved_work_enters_with_its_list(world):
    for number in (1, 2, 3):
        world.cited(paper(number, f"Attack: number {number}?"), by=4 - number)
    approve(world, "sì", "no", "sì")
    assert run(world, reply(pdf(1)), reply(pdf(3))) == {"downloaded": 2}
    assert [str(request.url) for request in world.net.requests] == [
        "https://export.arxiv.org/pdf/2401.00001", "https://export.arxiv.org/pdf/2401.00003"]
    assert world.net.times[1] - world.net.times[0] == pytest.approx(3.0)

    first, second = doc(1), doc(3)
    assert (world.dir / FOLDER / "Attack_number_1.pdf").read_bytes() == pdf(1)
    assert rows(world) == [("arxiv:2401.00001", "downloaded", None, first),
                           ("arxiv:2401.00002", None, None, None),
                           ("arxiv:2401.00003", "downloaded", None, second)]
    found = acquisitions(world.catalog)[first]
    assert (found.via, found.record["arxiv_id"]) == ("snowball", "2401.00001")
    assert world.catalog.category_of(first) == CATEGORY
    status, title = world.catalog._query(
        "SELECT status, title FROM documents JOIN works USING (work_id) WHERE doc_id = ?",
        (first,))[0]
    assert (status, title) == ("pending", "Attack: number 1?")
    counted = summary(world.catalog)
    assert (counted.documents_from_lists, counted.documents_from_search) == (2, 0)
    # La cartella e il catalogo tornano, e non c'è più niente da scaricare.
    assert documents.scan(world.dir) == {row["path"]: row["doc_id"] for row in world.catalog._query(
        "SELECT path, doc_id FROM document_files WHERE doc_id IN (?, ?)", (first, second))}
    assert fetch.wanted(world.catalog, KINDS) == []


def test_the_category_of_those_who_cite_it(world):
    """Dove le sezioni del survey la cercano."""
    carriers = [world.document() for _ in range(5)]
    for doc_id, name in zip(carriers, ("B", "B", "C", "C", "A")):
        world.catalog.add_category(doc_id, name, source="corpus_move")
    world.cited(paper(1, "Attack one"), by=carriers)
    world.cited(paper(2, "Attack two"), by=carriers[2:])
    path = proposals.save(world.propose(), world.dir.parent / "lista")
    decide(world, path, "sì", "sì")
    assert [want.category for want in fetch.wanted(world.catalog, KINDS)] == ["B", "C"]
    # Le survey già scaricate e i documenti senza categoria la citano, ma non dicono di che parla.
    for doc_id, name in zip(carriers, ("Related Surveys", "Related Surveys", "uncategorized",
                                       "uncategorized", "A")):
        world.catalog.add_category(doc_id, name, source="corpus_move")
    assert [want.category for want in fetch.wanted(world.catalog, KINDS)] == ["A", "A"]
    # Una survey correlata non è di nessuna famiglia, e può non citarla nessuno.
    text = path.read_text("utf-8").replace(",snowball,", ",related_survey,")
    path.write_text(text, "utf-8")
    decide(world, path, "sì", "sì")
    assert run(world, reply(pdf(1)), reply(pdf(2))) == {"downloaded": 2}
    assert (world.dir / "Related Surveys" / "Attack_one.pdf").exists()


def test_without_a_category_nothing_is_downloaded(world):
    """Dopo ``ingest --force`` e prima di ``resolve`` nessuno risulta citarla."""
    carrier = world.document()
    world.cited(paper(1, "Attack one"), by=[carrier])
    approve(world, "sì")
    citations.clear(world.catalog, carrier)
    assert run(world) == {fetch.NO_CATEGORY: 1} and not world.net.requests
    assert run(world, reply(pdf(1)), category="Prompt Injection") == {"downloaded": 1}


def test_a_stop_between_the_file_and_the_catalog(world, monkeypatch):
    """L'ingest che trova il file gli dà la stessa categoria; il giro dopo, la sua lista."""
    world.cited(paper(1, "Attack one"), by=1)
    path = proposals.save(world.propose(), world.dir.parent / "lista")
    path.write_text(path.read_text("utf-8").replace(",snowball,", ",related_survey,"), "utf-8")
    decide(world, path, "sì")
    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(world.catalog, "add_document", lambda *_, **__: (_ for _ in ()).throw(
            KeyboardInterrupt()))
        run(world, reply(pdf(1)))
    documents.sync(world.catalog, documents.scan(world.dir), mapping=MAPPING)
    assert world.catalog.category_of(doc(1)) == "Related Surveys"
    assert run(world, reply(pdf(1))) == {"downloaded": 1}
    assert acquisitions(world.catalog)[doc(1)].via == "related_survey"


def test_a_category_for_all(world):
    world.cited(paper(1, "Attack one"), by=1)
    approve(world, "sì")
    with pytest.raises(ConfigError):
        run(world, reply(pdf(1)), category="Prompt Injektion")
    assert not world.net.requests
    assert run(world, reply(pdf(1)), category="Prompt Injection") == {"downloaded": 1}
    assert (world.dir / "Cartella1" / "Attack_one.pdf").exists()
    assert world.catalog.category_of(doc(1)) == "Prompt Injection"


def test_what_cannot_be_downloaded_says_why_and_is_tried_again_last(world):
    world.cited(conf("Attack without a preprint", key="conf/x/A24"), by=4)
    for number in (1, 2, 3):
        world.cited(paper(number, f"Attack {number}"), by=4 - number)
    approve(world, "sì", "sì", "sì", "")
    done = run(world, reply("no", 404), reply(b"<html>Are you a robot?"))
    assert done == {fetch.NO_PREPRINT: 1, fetch.NO_PDF: 1, "arxiv: la risposta non è un PDF": 1}
    assert [row[1:] for row in rows(world)] == [
        ("failed", fetch.NO_PREPRINT, None), ("failed", fetch.NO_PDF, None),
        ("failed", "arxiv: la risposta non è un PDF", None), (None, None, None)]
    assert not list(world.dir.iterdir())

    decide(world, world.dir.parent / "lista" / "snowball.csv", "no", "sì", "sì", "sì")
    assert [want.arxiv_id for want in fetch.wanted(world.catalog, KINDS)] == [
        "2401.00003", "2401.00001", "2401.00002"]
    assert run(world, reply(pdf(3)), reply(pdf(1)), reply(pdf(2))) == {"downloaded": 3}
    assert [row[1:3] for row in rows(world)] == [(None, None)] + [("downloaded", None)] * 3


def test_failures_count_only_in_a_row(world):
    """E un PDF che non c'è non è un guasto: arXiv ha risposto."""
    for number in range(1, 8):
        world.cited(paper(number, f"Attack {number}"), by=8 - number)
    approve(world, *["sì"] * 7)
    no, absent = reply("no", 403), reply("no", 404)
    assert run(world, no, no, reply(pdf(3)), no, no, absent, no) == {
        "downloaded": 1, "arxiv: HTTP 403": 5, fetch.NO_PDF: 1}
    assert run(world, *[absent] * 6) == {fetch.NO_PDF: 6}


def test_a_second_thought(world):
    """Una lista dopo, che la ripropone apposta, vale più di quella di prima."""
    work_id = world.cited(paper(1, "Attack one"), by=1)
    approve(world, "sì")
    world.cited(paper(2, "Attack two"), by=1)
    again = proposals.save(world.propose(include=[work_id]), world.dir.parent / "altra")
    decide(world, again, "no", "")
    assert fetch.wanted(world.catalog, KINDS) == []


def test_when_arxiv_is_down_everything_stops(world):
    for number in range(1, 6):
        world.cited(paper(number, f"Attack {number}"), by=6 - number)
    approve(world, *["sì"] * 5)
    with pytest.raises(InfraError, match="HTTP 403"):
        run(world, reply(pdf(1)), reply("no", 403))
    assert [row[1] for row in rows(world)] == ["downloaded", "failed", "failed", "failed", None]


def test_the_same_pdf_twice(world):
    """Il PDF è di un documento che c'è: con la sua provenienza, o senza."""
    known, unknown = doc(1), doc(2)
    for doc_id, name in ((known, "a"), (unknown, "b")):
        world.catalog.add_document(doc_id, files=[f"x/{name}.pdf"], title=name, category="C",
                                   source="ingest")
    world.catalog._insert("acquisition_events", {
        "ts": "2026-12-22T10:00:00+00:00", "kind": "manual", "doc_id": known, "reason": "prova"})
    for number in (1, 2):
        world.cited(paper(number, f"Attack {number}"), by=3 - number)
    approve(world, "sì", "sì")
    assert run(world, reply(pdf(1)), reply(pdf(2))) == {"duplicate": 1, "downloaded": 1}
    vias = acquisitions(world.catalog)
    assert (vias[known].via, vias[unknown].via) == ("manual", "snowball")
    assert not list(world.dir.iterdir()) and fetch.wanted(world.catalog, KINDS) == []


def test_a_pdf_that_was_removed_does_not_come_back_by_itself(world):
    world.catalog.add_document(doc(1), files=["X/a.pdf"], title="a", category="X", source="ingest")
    remove(world.catalog, doc(1), reason="non serve")
    world.cited(paper(1, "Attack one"), by=1)
    approve(world, "sì")
    assert run(world, reply(pdf(1))) == {fetch.REMOVED: 1}
    assert documents.statuses(world.catalog)[doc(1)] == "excluded" and not list(world.dir.iterdir())
    assert rows(world) == [("arxiv:2401.00001", "failed", fetch.REMOVED, None)]


def test_the_path_of_a_file_that_is_gone(world):
    """``cleanup`` ha cancellato il file, ma nel catalogo quel percorso è ancora suo."""
    (world.dir / FOLDER).mkdir()
    for number, name in ((8, "Attack_1.pdf"), (9, "2401.00001_Attack_1.pdf")):
        (world.dir / FOLDER / name).write_bytes(pdf(number))
        world.catalog.add_document(doc(number), files=[f"{FOLDER}/{name}"], title=name,
                                   category=CATEGORY, source="ingest")
        documents.delete_file(world.catalog, world.dir, f"{FOLDER}/{name}", reason="cleanup")
    for number in (1, 2):
        world.cited(paper(number, f"Attack {number}"), by=3 - number)
    approve(world, "sì", "sì")
    assert run(world, reply(pdf(1)), reply(pdf(2))) == {"downloaded": 2}
    assert {path.name for path in (world.dir / FOLDER).iterdir()} == {
        "Attack_2.pdf", f"{doc(1)[:16]}_Attack_1.pdf"}


def test_two_works_with_the_same_title_and_a_file_already_there(world):
    for number in (1, 2):
        world.cited(paper(number, "Attack", authors=(f"Ada {number}",)), by=3 - number)
    approve(world, "sì", "sì")
    # Un giro di prima s'era fermato tra il file e il catalogo.
    (world.dir / FOLDER).mkdir()
    (world.dir / FOLDER / "Attack.pdf").write_bytes(pdf(1))
    assert run(world, reply(pdf(1)), reply(pdf(2))) == {"downloaded": 2}
    assert sorted(path.name for path in (world.dir / FOLDER).iterdir()) == [
        "2401.00002_Attack.pdf", "Attack.pdf"]
    # Rivedere la lista non confonde i due documenti.
    before = rows(world)
    decide(world, world.dir.parent / "lista" / "snowball.csv", "sì", "sì")
    assert rows(world) == before


def test_deciding_again_keeps_what_was_downloaded(world):
    for number in (1, 2):
        world.cited(paper(number, f"Attack {number}"), by=3 - number)
    approve(world, "sì", "")
    run(world, reply(pdf(1)))
    path = world.dir.parent / "lista" / "snowball.csv"
    header, one, two = path.read_text("utf-8").splitlines()
    path.write_text("\n".join([header, two, one]), "utf-8")  # riordinata in un foglio di calcolo
    decide(world, path, "sì")
    assert rows(world) == [("arxiv:2401.00002", None, None, None),
                           ("arxiv:2401.00001", "downloaded", None, doc(1))]
    assert [want.arxiv_id for want in fetch.wanted(world.catalog, KINDS)] == ["2401.00002"]
    for changed in ("no", ""):
        with pytest.raises(PaperHunterError, match="corpus remove"):
            decide(world, path, "sì", changed)
    assert rows(world)[1][1] == "downloaded"
    # Anche in un'altra lista; lì però non decidere non vuol dire niente.
    again = proposals.save(world.propose(include=["arxiv:2401.00001"]), world.dir.parent / "altra")
    with pytest.raises(PaperHunterError, match="corpus remove"):
        decide(world, again, "no")
    decide(world, again, "")
    remove(world.catalog, doc(1), reason="non serve")
    decide(world, path, "sì", "no")
    assert [want.arxiv_id for want in fetch.wanted(world.catalog, KINDS)] == ["2401.00002"]


def test_deciding_again_does_not_change_where_a_pdf_comes_from(world, monkeypatch):
    """Il preprint l'ha trovato ``resolve`` dopo la lista, e la data è quella del PDF."""
    published = conf("Attack one", key="conf/x/A24")
    world.cited(published, by=1)
    approve(world, "sì")
    world.exact(published, paper(1, "Attack one"))
    run(world, reply(pdf(1)))
    before = acquisitions(world.catalog)[doc(1)]
    assert before.record["arxiv_id"] == "2401.00001"
    monkeypatch.setattr(proposals, "now", lambda: "2099-01-01T00:00:00+00:00")
    decide(world, world.dir.parent / "lista" / "snowball.csv", "sì")
    after = acquisitions(world.catalog)[doc(1)]
    assert (after.ts, after.record["arxiv_id"]) == (before.ts, "2401.00001")


def test_what_is_not_wanted(world):
    """Approvate, ma già nel corpus, tolte dopo averle scaricate, o scartate ripensandoci."""
    for number in (1, 2, 3):
        world.cited(paper(number, f"Attack {number}"), by=4 - number)
    approve(world, "sì", "sì", "sì")
    run(world, reply(pdf(1)), reply("no", 404))
    remove(world.catalog, doc(1), reason="non serve")
    world.document(paper(2, "Attack 2"))
    assert [want.arxiv_id for want in fetch.wanted(world.catalog, KINDS)] == ["2401.00003"]
    decide(world, world.dir.parent / "lista" / "snowball.csv", "sì", "sì", "no")
    assert fetch.wanted(world.catalog, KINDS) == []


def test_command(tmp_path, monkeypatch, capsys, net):  # noqa: F811
    settings = cfg.settings
    monkeypatch.setattr(settings.catalog, "path", str(tmp_path / "catalog.sqlite"))
    monkeypatch.setattr(settings.ingestion, "pdf_base_dir", str(tmp_path / "pdf"))

    def cli(*argv: str) -> tuple[int, str]:
        capsys.readouterr()
        return run_cli(monkeypatch, "corpus", "fetch", *argv), capsys.readouterr().out

    assert cli()[0] == 4  # non c'è il catalogo
    with Catalog(tmp_path / "catalog.sqlite", create=True) as catalog:  # noqa: F811
        assert cli() == (0, "Opere approvate senza PDF: 0, di cui 0 non sono su arXiv\n")
        world = World(catalog)
        world.dir = tmp_path / "pdf"
        world.dir.mkdir()
        world.cited(conf("Attack without a preprint", key="conf/x/A24"), by=3)
        for number in (1, 2):
            world.cited(corr(f"Attack {number}", arxiv_id=f"2401.0000{number}"), by=3 - number)
        approve(world, "sì", "sì", "sì")
    monkeypatch.setattr(http_api, "Http", lambda: net.open(reply(pdf(1)), reply("no", 403)))
    said = "Opere approvate senza PDF: 3, di cui 1 non sono su arXiv\n"
    assert cli("--dry-run") == (0, said) and not net.requests
    assert cli() == (1, said + "Scaricati: 1, già nel corpus: 0. Ora: paperhunter prepare\n"
                               "  Non scaricati: 1 (arxiv: HTTP 403)\n")
    monkeypatch.setattr(http_api, "Http", lambda: net.open(reply("no", 404)))
    code, printed = cli()  # non c'è: riprovare non serve
    assert code == 0 and printed.endswith(f"\n  Non scaricati: 1 ({fetch.NO_PDF})\n")
    monkeypatch.setattr(http_api, "Http", lambda: net.open(reply(pdf(2))))
    assert cli()[0] == 0
