"""Le decisioni su una lista di opere (``corpus decide``): quelle di ``corpus snowball``, e quelle
delle survey correlate che faceva ``corpus surveys``.

Lavori inventati; DBLP è un elenco di record.
"""

from __future__ import annotations

import csv
import io
from contextlib import nullcontext

import pytest

import paperhunter.config as cfg
from paperhunter.catalog import Catalog
from paperhunter.catalog.acquisition import acquisitions, decided, summary
from paperhunter.errors import ConfigError, DataError
from paperhunter.expansion import proposals, snowball
from paperhunter.expansion.proposals import RELATED, Access, Entry, Proposals
from paperhunter.models import ReasonCode
from paperhunter.resolve.sources import arxiv as arxiv_api
from paperhunter.resolve.sources import crossref as crossref_api
from paperhunter.resolve.sources import dblp_dump
from paperhunter.resolve.versions import names_of, ordered
from tests.test_catalog import catalog, run_cli  # noqa: F401  (catalog: fixture)
from tests.test_resolver import Arxiv, Crossref, Dblp, article, conf, corr, preprint, resolver
from tests.test_snowball import World, paper

R = ReasonCode
KINDS = {kind.name: kind for kind in (RELATED, snowball.KIND)}
SURVEY = "Attacks on Language Models: a Survey"
OTHER = "SoK: Backdoors in LLMs"
NEWEST = "A Review of LLM Jailbreaks"


@pytest.fixture
def world(catalog):  # noqa: F811
    return World(catalog)


def related(folder, *works: tuple):
    """Il CSV di una lista di survey, ognuna con le sue versioni."""
    found = Proposals(RELATED, "DBLP 2026-12-01+abcdef012345")
    for one in map(ordered, works):
        arxiv_id = next((version.arxiv_id for version in one if version.arxiv_id), None)
        found.listed.append(Entry(names_of(one)[0], one, (), 0, "una survey",
                                  Access("sì" if arxiv_id else "no", "", arxiv_id)))
    return proposals.save(found, folder)


# ============================================================================
# Le decisioni
# ============================================================================

def review(path, **decisions: str) -> None:
    """Scrive le decisioni per numero di riga: ``_1="sì"``."""
    rows = list(csv.DictReader(io.StringIO(path.read_text("utf-8"))))
    for name, decision in decisions.items():
        rows[int(name[1:]) - 1]["decision"] = decision
    rewrite(path, rows)


def rewrite(path, rows, delimiter: str = ",", encoding: str = "utf-8") -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, rows[0], delimiter=delimiter)
    writer.writeheader()
    writer.writerows(rows)
    path.write_bytes(buffer.getvalue().encode(encoding))


def session(catalog) -> tuple:  # noqa: F811
    row, = catalog._query("SELECT * FROM search_sessions")
    return row


def records(catalog) -> list[tuple]:  # noqa: F811
    return [tuple(row) for row in catalog._query(
        "SELECT work_id, decision, reason, arxiv_id FROM search_records ORDER BY idx")]


def test_the_decisions_go_into_the_register(world, tmp_path):
    """Una survey approvata che il catalogo non aveva ci entra, con tutte le sue versioni."""
    versions = conf(NEWEST, year=2026, key="conf/x/R26"), corr(NEWEST, year=2025,
                                                              arxiv_id="2501.00001")
    others = corr(SURVEY, arxiv_id="2305.00001"), corr(OTHER, year=2022, arxiv_id="2205.00002")
    path = related(tmp_path, versions, *((one,) for one in others))
    review(path, _1=" Sì ", _2="NO")
    kind, rows = proposals.read(path, KINDS)
    counts = proposals.decide(world.catalog, resolver(world.catalog, Dblp(*versions, *others)),
                              kind, rows, pdf_dir=tmp_path)
    assert (kind, counts) == (RELATED, {"relevant": 1, "not_relevant": 1, "pending": 1})
    assert decided(world.catalog, "related_survey") == {
        "arxiv:2501.00001": "relevant", "arxiv:2305.00001": "not_relevant"}
    work = world.catalog.get_work("arxiv:2501.00001")
    assert (work.citable, work.venue, work.in_corpus) == (True, "ACL", False)
    assert world.catalog.get_work("arxiv:2305.00001") is None
    row = session(world.catalog)
    assert (row["kind"], row["origin"], row["in_corpus"], row["sources_json"]) == (
        "related_survey", "report", 1, '["DBLP 2026-12-01+abcdef012345"]')
    assert [record[1] for record in records(world.catalog)] == [
        "relevant", "not_relevant", "pending"]
    assert summary(world.catalog).sessions == summary(world.catalog).records == 0


def test_deciding_again_replaces_the_decisions(world, tmp_path):
    for number in (1, 2):
        world.cited(paper(number, f"Attack {number}"), by=3 - number)
    path = proposals.save(world.propose(), tmp_path)
    for first, second in (("sì", ""), ("no", "sì")):
        review(path, _1=first, _2=second)
        kind, rows = proposals.read(path, KINDS)
        proposals.decide(world.catalog, resolver(world.catalog), kind, rows, pdf_dir=tmp_path)
    assert [record[1] for record in records(world.catalog)] == ["not_relevant", "relevant"]
    found = world.propose()
    assert (found.listed, sorted(e.reason for e in found.outside)) == (
        [], ["già approvata", "già scartata"])


def test_the_preprint_of_an_approved_work_enters_with_it(world, tmp_path):
    """Lo snowballing l'ha trovato cercando il titolo: il catalogo non lo sapeva."""
    known = conf("Marble attack on learned barriers", key="conf/x/A24")
    found_there = preprint(known.title, arxiv_id="2305.00002")
    work_id = world.cited(known, by=1)
    path = proposals.save(world.propose(found_there), tmp_path)
    assert ",arxiv:2305.00002," in path.read_text("utf-8")  # mai un numero
    review(path, _1="si")
    kind, rows = proposals.read(path, KINDS)
    proposals.decide(world.catalog, resolver(world.catalog, (known,), arxiv=(found_there,)), kind,
                     rows, pdf_dir=tmp_path)
    assert world.catalog.resolve_alias("arxiv:2305.00002") == work_id
    assert decided(world.catalog, "snowball") == {work_id: "relevant"}
    assert decided(world.catalog, "related_survey") == {}
    assert world.propose().outside[0].reason == "già approvata"


def test_the_last_list_wins(world, tmp_path, monkeypatch):
    known = [(corr(NEWEST, arxiv_id="2501.00001"),)]
    for number, decision in enumerate(("no", "sì", "no", "sì")):
        path = related(tmp_path / str(number), *known)
        review(path, _1=decision)
        kind, rows = proposals.read(path, KINDS)
        monkeypatch.setattr(proposals, "now", lambda: f"2027-01-0{number + 1}T00:00:00+00:00")
        proposals.decide(world.catalog, resolver(world.catalog, known[0]), kind, rows,
                         pdf_dir=tmp_path)
        known.append((corr(f"LLM Threats: Survey {number}", arxiv_id=f"2502.0000{number}"),))
        assert decided(world.catalog, "related_survey")["arxiv:2501.00001"] == (
            "relevant" if decision == "sì" else "not_relevant")


@pytest.mark.parametrize("failures, why", [(0, "MISS"), (1, "ERROR_NET")])
def test_an_approved_work_nobody_can_verify_stays_out(world, tmp_path, failures, why):
    path = related(tmp_path, (article(NEWEST, doi="10.1000/n.1"),))
    review(path, _1="sì")
    kind, rows = proposals.read(path, KINDS)
    counts = proposals.decide(world.catalog, resolver(world.catalog, crossref=Crossref(
        failures=failures)), kind, rows, pdf_dir=tmp_path)
    assert counts == {"error": 1} and decided(world.catalog, "related_survey") == {}
    assert records(world.catalog) == [
        ("doi:10.1000/n.1", "error", f"identità non verificata: {why}", None)]


def test_a_merged_work_keeps_its_decision(world, tmp_path):
    first, second = conf(SURVEY, key="conf/x/S24"), corr(NEWEST, arxiv_id="2501.00001")
    old, new = world.cited(first, by=2), world.cited(second, by=1)
    path = proposals.save(world.propose(), tmp_path)
    review(path, _1="sì")
    kind, rows = proposals.read(path, KINDS)
    proposals.decide(world.catalog, resolver(world.catalog), kind, rows, pdf_dir=tmp_path)
    world.catalog.merge(old, into=new)
    assert decided(world.catalog, "snowball") == {new: "relevant"}


def test_a_spreadsheet_may_have_rewritten_the_file(world, tmp_path):
    world.cited(paper(1, "Attack «più»; one", authors=("Zoë Ñandú", "Bo Li")), by=1)
    path = proposals.save(world.propose(), tmp_path)
    wanted = proposals.read(path, KINDS)
    rows = list(csv.DictReader(io.StringIO(path.read_text("utf-8"))))
    for delimiter, encoding in ((";", "cp1252"), (";", "utf-8-sig"), ("\t", "utf-8")):
        rewrite(path, rows, delimiter, encoding)
        assert proposals.read(path, KINDS) == wanted


def test_a_file_that_is_not_a_reviewed_list(world, tmp_path):
    for number in (1, 2):
        world.cited(paper(number, f"Attack {number}"), by=3 - number)
    path = proposals.save(world.propose(), tmp_path)
    rows = list(csv.DictReader(io.StringIO(path.read_text("utf-8"))))

    def refused(message: str, *changed: dict) -> None:
        rewrite(path, changed)
        with pytest.raises(DataError, match=message):
            proposals.read(path, KINDS)

    refused("riga 3: la decisione è «sì», «no» o niente", rows[0], rows[1] | {"decision": "forse"})
    refused("scritte due volte", rows[0], rows[0])
    refused("«list» non valida", rows[0] | {"list": "altro"})
    refused("«list» non valida", rows[0], rows[1] | {"list": "related_survey"})
    refused("l'anno di arxiv:.* non è un numero", rows[0] | {"year": "2024.0"})
    refused("riga 2: manca «work_id»", rows[0] | {"work_id": "", "decision": "no"})
    refused("mancano decision", {name: text for name, text in rows[0].items()
                                 if name != "decision"})
    path.write_text("")
    with pytest.raises(DataError, match="non è una lista"):
        proposals.read(path, KINDS)
    with pytest.raises(ConfigError):
        proposals.read(tmp_path / "assente.csv", KINDS)


def test_the_command(tmp_path, monkeypatch, capsys):
    settings = cfg.settings
    monkeypatch.setattr(settings.catalog, "path", str(tmp_path / "catalog.sqlite"))
    monkeypatch.setattr(settings.output, "base_dir", str(tmp_path / "output"))
    monkeypatch.setattr(settings.resolve, "cache_path", str(tmp_path / "cache.sqlite"))
    monkeypatch.setattr(settings.ingestion, "pdf_base_dir", str(tmp_path / "pdf"))
    survey = corr(SURVEY, arxiv_id="2305.00001")
    library = Dblp(survey)

    def cli(path) -> tuple[int, str]:
        capsys.readouterr()
        return run_cli(monkeypatch, "corpus", "decide", str(path)), capsys.readouterr().out

    with Catalog(tmp_path / "catalog.sqlite", create=True):
        pass
    monkeypatch.setattr(settings.resolve, "dblp_index", str(tmp_path / "assente.sqlite"))
    path = related(tmp_path / "una", (survey,))
    review(path, _1="sì")
    assert cli(path)[0] == 3
    monkeypatch.setattr(dblp_dump, "DblpIndex", lambda: nullcontext(library))
    monkeypatch.setattr(crossref_api, "Crossref", lambda http: Crossref())
    monkeypatch.setattr(arxiv_api, "Arxiv", lambda http: Arxiv())
    assert cli(path) == (0, "Survey correlate: 1 approvate, 0 scartate, 0 da decidere\n")
    with Catalog(tmp_path / "catalog.sqlite") as catalog:  # noqa: F811
        assert list(decided(catalog, "related_survey")) == ["arxiv:2305.00001"]
        assert acquisitions(catalog) == {}
    library.records = []
    assert cli(path)[0] == 0  # l'opera è già nel catalogo
    review(path, _1="forse")
    assert cli(path)[0] == 4
    path = related(tmp_path / "altra", (article(NEWEST, doi="10.1000/n.1"),))
    review(path, _1="sì")
    code, said = cli(path)
    assert code == 1 and said.splitlines()[1] == (
        "Approvate, ma di identità non verificata (restano fuori): 1")
