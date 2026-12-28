"""La mappa del corpus (``paperhunter map``), su schede inventate e vettori finti."""

from __future__ import annotations

import csv
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from paperhunter import config as cfg
from paperhunter.cards import builder
from paperhunter.catalog.store import Catalog
from paperhunter.models import Card, CorpusMap, ResolutionLevel
from paperhunter.resolve import identity
from paperhunter.resolve.records import Record
from paperhunter.structure import corpus_map
from paperhunter.structure.corpus_map import Corpus
from tests import index_fakes
from tests.test_index import model  # noqa: F401
from tests.test_openrouter_acceptance import _cli


def card(number: int, title: str = "", contribution: str = "A filter of prompts.",
         types=("method",), scope: str = "core") -> Card:
    data = json.loads(index_fakes.CARD)
    data["own_contributions"][0] |= {"text": contribution, "evidence": [f"{number:064x}:s1"]}
    data["contribution_types"] = list(types)
    data["scope"]["value"] = scope
    return Card.from_dict({k: v for k, v in data.items() if k != "no_results_reason"} | {
        "schema": "card/2", "identity": {"work_id": f"arxiv:2301.{number:05}",
                                         "doc_id": f"{number:064x}", "title": title or f"T{number}",
                                         "authors": [], "year": 2023},
        "provenance": {"model": "m", "prompt_sha": "0" * 64, "input_sha": "0" * 64,
                       "validation": "valid", "errors": []}})


def corpus(*cards: Card, cited_by=(), left_out=()) -> Corpus:
    ids = [found.identity.work_id for found in cards]
    return Corpus(list(cards), [], dict(left_out), dict.fromkeys(ids, 0) | dict(cited_by))


def around(*centers: int, spread: float = 0.1, dimension: int = 64) -> np.ndarray:
    """Un vettore per ogni numero: vicino all'asse che il numero dice."""
    noise = np.random.default_rng(7).normal(size=(len(centers), dimension)) * spread
    found = np.eye(dimension)[list(centers)] + noise / np.sqrt(dimension)
    return found / np.linalg.norm(found, axis=1, keepdims=True)


# ============================================================================
# I gruppi
# ============================================================================

def test_papers_that_say_the_same_things_are_together():
    """Trenta argomenti da dieci paper, mescolati: escono quelli, coi loro nomi e le loro parole."""
    topics = [number % 30 for number in range(300)]
    found = corpus_map.build(corpus(*(
        card(number, f"Topic{topic} attack", f"Studies word{topic} on models.")
        for number, topic in enumerate(topics))), around(*topics), "m")
    assert len(found.groups) == 30 and found.stability > 0.95
    for group in found.groups.values():
        topic, = {int(work_id[-5:]) % 30 for work_id in group.works}
        assert {f"topic{topic}", f"word{topic}"} <= set(group.terms[:6])
        near = [found.works[work_id].centrality for work_id in group.works]
        assert near == sorted(near, reverse=True) and near[0] <= 1
    assert list(found.groups) == [f"g{number:02}" for number in range(1, 31)]


def test_the_terms_do_not_join_two_papers():
    cards = [card(number, "Alpha beta", "Gamma delta.") for number in range(6)]
    found = corpus_map.build(corpus(*cards), around(*[0] * 6), "m")
    assert sorted(found.groups["g01"].terms) == [
        "alpha", "alpha beta", "beta", "beta gamma", "delta", "gamma", "gamma delta"]


def test_groups_are_named_from_the_largest_and_know_their_neighbor():
    topics = [0] * 12 + [1] * 30 + [2] * 18
    vectors = around(*topics, spread=0.01)
    vectors[:12] += 0.5 * vectors[42]  # il primo argomento è vicino al terzo
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    found = corpus_map.build(corpus(*map(card, range(60))), vectors, "m")
    sizes = [len(group.works) for group in found.groups.values()]
    assert sizes == sorted(sizes, reverse=True)
    topic_of = {name: {topics[int(work_id[-5:])] for work_id in group.works}
                for name, group in found.groups.items()}
    assert all(len(topic) == 1 for topic in topic_of.values())
    for work in found.works.values():
        assert work.next_group != work.group and work.next_group in found.groups


@pytest.mark.parametrize("papers, groups", [(1, 1), (5, 1), (6, 2), (250, 25), (700, 45)])
def test_how_many_groups(papers, groups):
    assert corpus_map._how_many(papers) == groups
    found = corpus_map._groups(
        around(*(number % groups for number in range(papers)), spread=0.01), groups)
    assert found.max() + 1 == groups and len(found) == papers


def test_a_group_too_small_joins_the_nearest():
    """Due paper soli non fanno un gruppo: vanno con quelli a cui somigliano di più."""
    vectors = around(*([0] * 10 + [1] * 10 + [2, 2]), spread=0.01)
    vectors[20:] += 0.4 * vectors[0]
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    labels = corpus_map._groups(vectors, 7)
    assert np.bincount(labels).min() >= 3
    assert set(labels[20:]) <= set(labels[:10]) and not set(labels[:10]) & set(labels[10:20])


def test_a_small_corpus_has_a_map_too():
    for papers in (1, 2, 5, 7):
        found = corpus_map.build(corpus(*map(card, range(papers))), around(*range(papers)), "m")
        assert len(found.works) == papers
    alone = corpus_map.build(corpus(card(0)), around(0), "m")
    assert (alone.stability, alone.works["arxiv:2301.00000"].next_group) == (None, None)
    assert not alone.works["arxiv:2301.00000"].isolated


def test_who_has_no_neighbors_is_isolated():
    """Cinque paper che si somigliano solo tra loro hanno quattro vicini, non cinque."""
    topics = [0] * 25 + [1] * 25 + [2] * 5 + [3]
    found = corpus_map._isolated(around(*topics, spread=0.3))
    assert {n for n, isolated in enumerate(found) if isolated} == set(range(50, 56))


def test_the_other_groups_do_not_change_when_a_small_one_goes():
    vectors = np.random.default_rng(1).normal(size=(90, 4))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    ward = corpus_map.AgglomerativeClustering(20, linkage="ward").fit_predict(vectors)
    found = corpus_map._groups(vectors, 20)
    sizes = np.bincount(ward)
    assert sizes.min() < 3 and found.max() + 1 == (sizes >= 3).sum()
    big = sizes[ward] >= 3
    assert len(set(zip(ward[big], found[big]))) == (sizes >= 3).sum()


def test_the_role_is_the_first_that_fits():
    """Ottanta lavori, anche quelli fuori: è fondativo chi è citato da quattro, uno su venti."""
    cards = [card(number, types=("benchmark_dataset",) if number in (0, 1) else ("method",))
             for number in range(58)]
    vectors = around(*([0] * 28 + [1] * 29 + [2]), spread=0.2)
    left = [(f"arxiv:2401.{number:05}", "off_scope") for number in range(22)]
    found = corpus_map.build(corpus(*cards, left_out=left, cited_by=[
        ("arxiv:2301.00000", 4), ("arxiv:2301.00002", 3)]), vectors, "m")
    role = {int(work_id[-5:]): work.role for work_id, work in found.works.items()}
    assert (role[0], role[1], role[57]) == ("foundational", "benchmark", "outlier")
    assert role[2] != "foundational" and {"central", "member"} <= set(role.values())
    for group in found.groups.values():
        assert sum(found.works[work_id].role == "central" for work_id in group.works) <= 3
        for work_id in group.works[3:]:
            assert found.works[work_id].role != "central"


def test_who_is_unlike_the_others():
    """Di chi somiglia poco agli altri, solo chi parla del tema: uno «adjacent» può farlo perché
    parla d'altro."""
    vectors = around(*([0] * 28 + [1] * 28 + [2, 3]), spread=0.2)
    cards = [card(n, types=("benchmark_dataset",) if n == 56 else ("method",)) for n in range(58)]
    found = corpus_map.build(corpus(*cards), vectors, "m")
    alone = {work_id for work_id, work in found.works.items() if work.isolated}
    lonely = {cards[56].identity.work_id, cards[57].identity.work_id}
    assert lonely <= alone == corpus_map.unlike(found, cards)
    cards[57] = card(57, scope="adjacent")
    assert corpus_map.unlike(found, cards) == alone - {cards[57].identity.work_id}


def test_one_citation_makes_nobody_foundational():
    found = corpus_map.build(corpus(*map(card, range(6)), cited_by=[
        ("arxiv:2301.00000", 1), ("arxiv:2301.00001", 2)]), around(*range(6)), "m")
    assert [work_id for work_id, work in found.works.items() if work.role == "foundational"] == [
        "arxiv:2301.00001"]


def test_the_same_corpus_gives_the_same_map():
    topics = [number % 9 for number in range(90)]
    some = corpus(*map(card, range(90)))
    first, second = (corpus_map.build(some, around(*topics), "m").to_json() for _ in range(2))
    assert first == second


def test_the_fingerprint_changes_with_what_the_map_is_made_of(monkeypatch):
    base = [card(number) for number in range(6)]
    vectors = around(*range(6))

    def sha(*cards, name="m", **more):
        return corpus_map.build(corpus(*cards, **more), vectors, name).input_sha

    same = sha(*base)
    assert same == sha(*base)
    others = {sha(*base, name="altro"), sha(*base[:5], card(5, "Another title")),
              sha(*base[:5], card(5, types=("theory_analysis",))),
              sha(*base, cited_by=[("arxiv:2301.00001", 4)]),
              sha(*base, left_out=[("arxiv:2401.00001", "off_scope")]),
              sha(*base[:5], card(5, types=("survey",))),
              sha(*base[:5], card(5, types=("survey",), scope="adjacent")),
              corpus_map.build(corpus(*base), around(*range(6), dimension=32), "m").input_sha}
    monkeypatch.setattr(corpus_map, "RULES", corpus_map.RULES + 1)
    others.add(sha(*base))
    assert len(others) == 9 and same not in others


def test_the_surveys_on_the_topic_stand_apart():
    """Le racconta una sezione loro. Restano nel corpo quelle che portano anche dell'altro, come un
    risultato, quelle solo vicine al tema, le più diverse dagli altri paper e, se sono troppe, le
    meno citate."""
    def apart(some: Corpus, far: tuple[int, ...] = ()) -> set[int]:
        ids = [one.identity.work_id for one in some.cards]
        angle = np.array([1 if int(work_id[-2:]) in far else 0.1 + n / 1000
                          for n, work_id in enumerate(ids)])  # uguale agli altri: 0
        found = corpus_map.build(
            some, np.hstack([np.cos(angle)[:, None], np.diag(np.sin(angle))]), "m")
        assert found.works.keys() | found.left_out.keys() == {*ids, *some.left_out}
        assert not found.works.keys() & found.left_out.keys()
        assert found.input_sha == corpus_map._input_sha(some, "m", len(ids) + 1)
        return {int(work_id[-2:]) for work_id in ids
                if found.left_out.get(work_id) == "related_survey"}

    cited = [("arxiv:2301.00003", 2), ("arxiv:2301.00001", 1)]
    reviews = [card(number, types=("survey",)) for number in range(1, 5)]
    others = [card(5, types=("survey", "benchmark_dataset")), card(7, types=("position",)),
              card(6, types=("survey",), scope="adjacent"),
              card(8, types=("survey", "evaluation_study"))]
    works = list(map(card, range(9, 17)))
    some = corpus(*reviews, *others, *works, cited_by=cited, left_out=[("x:1", "no_card")])
    assert apart(some) == {1, 2, 3, 4}
    assert apart(some, far=(2, 6)) == {1, 3, 4}
    pooled = Card.from_dict(reviews[3].to_dict() | {"own_results": [
        {"metric": "pain", "value": "12", "evidence": [f"{4:064x}:s1"]}]})
    assert apart(corpus(*reviews[:3], pooled, *others, *works)) == {1, 2, 3}
    assert apart(corpus(*reviews, *others[:2], cited_by=cited)) == {1, 3}  # una su tre
    assert apart(corpus(*reviews, *works, left_out=[
        (f"doi:{number}", "related_survey") for number in range(20)])) == set()


def test_four_hundred_papers_are_quick():
    topics = [number % 40 for number in range(400)]
    some, vectors = corpus(*map(card, range(400))), around(*topics, dimension=3072)
    start = time.perf_counter()
    corpus_map.build(some, vectors, "m")
    assert time.perf_counter() - start < 60


# ============================================================================
# Il comando
# ============================================================================

class World:
    """Un corpus ingerito, coi lavori riconosciuti e le schede."""

    def __init__(self, monkeypatch, tmp_path, model) -> None:  # noqa: F811
        self.monkeypatch, self.model = monkeypatch, model
        self.folder = tmp_path / "out" / "map"
        self.root = tmp_path / "data"
        monkeypatch.setattr(cfg.settings.output, "base_dir", str(tmp_path / "out"))
        self.docs: list[str] = []

    def papers(self, scopes: str) -> None:
        """Un paper per lettera: ``c``ore, ``a``djacent, ``o``ff_scope, ``s``urvey."""
        index_fakes.ingested(self.monkeypatch, self.root, len(scopes))
        with Catalog(cfg.settings.catalog.path) as catalog:
            for number, letter in enumerate(scopes):
                doc_id = index_fakes.passage(f"Ingested {number}").doc_id
                self.docs.append(doc_id)
                self.recognize(catalog, doc_id, number)
                self.card(catalog, doc_id, letter)

    @staticmethod
    def recognize(catalog: Catalog, doc_id: str, number: int) -> None:
        work_id = f"arxiv:2301.{number:05}"
        record = Record("arxiv", "2026-01-01", work_id[6:], f"Paper {number}", ("Ada Bianchi",),
                        2023, None, "preprint", arxiv_id=work_id[6:], published="2023-01-01")
        with catalog.transaction():
            catalog.log_resolution(source="resolve", level=ResolutionLevel.ESATTO, work_id=work_id)
            identity.put(catalog, work_id, (record,), "1")
            catalog._execute("UPDATE documents SET work_id = ? WHERE doc_id = ?", (work_id, doc_id))

    @staticmethod
    def card(catalog: Catalog, doc_id: str, letter: str) -> None:
        data = json.loads(index_fakes.CARD)
        if letter == "a":
            data["scope"]["value"] = "adjacent"
        if letter == "o":
            data["scope"] = {"value": "off_scope", "reason": "About\nweather."}
        if letter == "s":
            data["contribution_types"] = ["survey"]
        llm = SimpleNamespace(model="m", complete=lambda _: SimpleNamespace(text=json.dumps(data)))
        assert builder.Cards(catalog, llm).build_card(doc_id).provenance.errors == []

    def map(self) -> int:
        return _cli(self.monkeypatch, "map")

    def found(self) -> CorpusMap:
        return CorpusMap.from_json((self.folder / "corpus_map.json").read_bytes())

    def review(self) -> dict[str, dict[str, str]]:
        text = (self.folder / "scope_review.csv").read_text(encoding="utf-8-sig")
        rows = csv.DictReader(text.splitlines(), delimiter=max(",;", key=text.count))
        return {row["work_id"][-1]: row for row in rows}

    def decide(self, **said: str) -> None:
        """Come le scrive l'utente, con un foglio di calcolo che cambia i separatori."""
        rows = self.review()
        for last, decision in said.items():
            rows.setdefault(last[1:], dict.fromkeys(corpus_map._COLUMNS, "") | {
                "work_id": f"arxiv:2301.0000{last[1:]}"})["decision"] = decision
        with (self.folder / "scope_review.csv").open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, corpus_map._COLUMNS, delimiter=";")
            writer.writeheader()
            writer.writerows(rows.values())


@pytest.fixture
def world(monkeypatch, tmp_path, model):  # noqa: F811
    return World(monkeypatch, tmp_path, model)


def test_the_command_writes_the_map_and_pays_once(world, capsys):
    world.papers("caco")
    assert world.map() == 0
    found = world.found()
    assert sorted(found.works) == [f"arxiv:2301.0000{number}" for number in range(3)]
    assert found.left_out == {"arxiv:2301.00003": "off_scope"}
    assert world.model.paid() == 3
    printed = capsys.readouterr().out
    assert "Vettori da pagare: 3" in printed and "Paper da coprire: 3 in 1 gruppi" in printed
    assert "1 fuori tema" in printed and "Paper 0" not in printed
    before = [(world.folder / name).read_bytes() for name in ("corpus_map.json",
                                                              "scope_review.csv")]
    assert world.map() == 0 and world.model.paid() == 0
    assert before == [(world.folder / name).read_bytes() for name in ("corpus_map.json",
                                                                      "scope_review.csv")]


def test_the_text_of_a_paper_is_its_title_contributions_and_method(world):
    world.papers("c")
    assert world.map() == 0
    assert world.model.asked == ["Paper 0\nA filter of prompts.\nThe authors filter prompts."]


def test_who_is_not_in_the_map_and_why(world, monkeypatch, capsys):
    world.papers("c" * 9)
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog._execute("UPDATE documents SET work_id = ? WHERE doc_id = ?",
                         (provisional := f"doc:{world.docs[1][:16]}", world.docs[1]))
        catalog.add_category(world.docs[3], "Related Surveys", source="manual", reason="a mano")
        for number, status in ((4, "failed_retryable"), (5, "pending"), (6, "excluded")):
            catalog._execute("UPDATE documents SET status = ? WHERE doc_id = ?",
                             (status, world.docs[number]))
    for number in (2, 3):  # senza la scheda nemmeno una survey si può mostrare
        builder.path_of(world.docs[number]).unlink()
    monkeypatch.setattr(corpus_map, "listed", lambda catalog, kind: {
        "arxiv:2301.00007": "relevant", "arxiv:2301.00008": "not_relevant",
    } if kind == "related_survey" else {})
    assert world.map() == 0
    assert list(world.found().works) == ["arxiv:2301.00000", "arxiv:2301.00008"]
    assert world.found().left_out == {
        provisional: "not_citable", "arxiv:2301.00002": "no_card",
        "arxiv:2301.00003": "no_card", "arxiv:2301.00004": "not_ingested",
        "arxiv:2301.00005": "not_ingested", "arxiv:2301.00007": "related_survey"}
    assert ("Fuori dalla mappa: 2 non finiti dall'ingest, 1 non citabili, 2 senza una scheda "
            "valida, 1 rassegne sul tema, in una sezione loro\n") in capsys.readouterr().out


def test_a_decision_that_arrives_while_the_map_is_made(world, monkeypatch, caplog):
    world.papers("cco")
    assert world.map() == 0
    before = (world.folder / "corpus_map.json").read_bytes()
    real = corpus_map.build

    def slow(*args):
        world.decide(_2="sì")
        return real(*args)

    monkeypatch.setattr(corpus_map, "build", slow)
    assert world.map() == 1 and "scope_review.csv è cambiato" in caplog.text
    assert world.review()["2"]["decision"] == "sì"
    assert (world.folder / "corpus_map.json").read_bytes() == before
    monkeypatch.setattr(corpus_map, "build", real)
    assert world.map() == 0 and "arxiv:2301.00002" in world.found().works


@pytest.mark.parametrize("second, code", [("no", 4), ("sì", 0)])
def test_two_decisions_on_the_same_work(world, second, code, caplog):
    world.papers("coo")
    assert world.map() == 0
    world.decide(_1="sì", _2=second)
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog.merge("arxiv:2301.00002", into="arxiv:2301.00001")
    assert world.map() == code
    if code:
        assert "arxiv:2301.00001 e arxiv:2301.00002 sono la stessa opera" in caplog.text
        assert world.review().keys() == {"1", "2"}
    else:
        assert "arxiv:2301.00001" in world.found().works
        assert {last: row["decision"] for last, row in world.review().items()} == {"1": "sì"}


def test_a_decision_without_effect_is_told(world, capsys):
    world.papers("ccoo")
    assert world.map() == 0
    builder.path_of(world.docs[1]).unlink()
    world.decide(_0="sì", _1="sì", _2="no", _3="sì", _9="no")
    capsys.readouterr()
    assert world.map() == 0
    assert "non è nel corpus: 2\n" in capsys.readouterr().out
    assert world.review().keys() == {"0", "1", "2", "3", "9"}


def test_the_list_as_a_spreadsheet_leaves_it(world):
    """Letta con la firma e riscritta in cp1252, senza le colonne che non servono; a capo di un
    vecchio Mac, righe vuote."""
    world.papers("coo")
    assert world.map() == 0
    path = world.folder / "scope_review.csv"
    assert path.read_bytes().startswith("\ufeff".encode())
    path.write_bytes("decision;work_id\r;\r;\rsì;arxiv:2301.00001\r".encode("cp1252"))
    assert world.map() == 0 and "arxiv:2301.00001" in world.found().works
    path.write_text("decision,title,work_id\nno,Un titolo\n")
    assert world.map() == 4


def test_when_everything_is_out_of_scope_there_is_still_a_list(world, caplog):
    world.papers("oo")
    assert world.map() == 3 and "tutti i paper risultano fuori tema" in caplog.text
    assert world.model.paid() == 0 and not (world.folder / "corpus_map.json").exists()
    world.decide(_1="sì")
    assert world.map() == 0 and list(world.found().works) == ["arxiv:2301.00001"]


def test_a_decision_is_worth_more_than_the_card_and_stays(world):
    world.papers("ccoo")
    assert world.map() == 0
    assert {last: (row["decision"], row["scope"], row["reason"])
            for last, row in world.review().items()} == {
        "2": ("", "off_scope", "About weather."), "3": ("", "off_scope", "About weather.")}
    world.decide(_2=" Sì ", _1="no")
    for _ in range(2):
        assert world.map() == 0
        assert sorted(world.found().works) == ["arxiv:2301.00000", "arxiv:2301.00002"]
        assert {last: row["decision"] for last, row in world.review().items()} == {
            "1": "no", "2": "sì", "3": ""}
    assert world.review()["1"]["title"] == "Paper 1"


def test_a_decision_outlives_the_card_and_the_name_of_the_work(world):
    """Una scheda da rifare, o un'opera fusa con un'altra: la decisione resta."""
    world.papers("coo")
    assert world.map() == 0
    world.decide(_1="sì", _2="no")
    builder.path_of(world.docs[1]).unlink()
    with Catalog(cfg.settings.catalog.path) as catalog:
        world.recognize(catalog, world.docs[2], 7)
        catalog.merge("arxiv:2301.00002", into="arxiv:2301.00007")
    assert world.map() == 0
    assert {last: row["decision"] for last, row in world.review().items()} == {
        "1": "sì", "7": "no"}
    assert world.found().left_out == {"arxiv:2301.00001": "no_card",
                                      "arxiv:2301.00007": "off_scope"}


def test_a_wrong_decision_stops_everything(world):
    world.papers("co")
    assert world.map() == 0
    before = (world.folder / "corpus_map.json").read_bytes()
    world.decide(_1="forse")
    asked = (world.folder / "scope_review.csv").read_bytes()
    assert world.map() == 4
    assert (world.folder / "corpus_map.json").read_bytes() == before
    assert (world.folder / "scope_review.csv").read_bytes() == asked


def test_isolated_papers_are_to_be_reviewed(world):
    world.papers("c" * 8)
    assert world.map() == 0
    isolated = {work_id[-1] for work_id, work in world.found().works.items() if work.isolated}
    assert isolated and world.review().keys() == isolated
    assert {row["isolated"] for row in world.review().values()} == {"sì"}
    before = world.found()
    assert world.map() == 0 and world.found() == before  # senza decisione restano nella mappa


def test_who_cites_itself_does_not_count(world):
    world.papers("ccc")
    with Catalog(cfg.settings.catalog.path) as catalog:
        for doc_id in world.docs:
            catalog._execute(
                "INSERT INTO refs (doc_id, ref_id, position, kind, authors_json, work_id) "
                "VALUES (?, 'b0', 0, 'paper', '[]', 'arxiv:2301.00000')", (doc_id,))
    assert world.map() == 0
    assert [work.cited_by for work in world.found().works.values()] == [2, 0, 0]


def test_without_cards_there_is_no_map(world):
    index_fakes.ingested(world.monkeypatch, world.root, 2)
    assert world.map() == 3
    assert not world.folder.exists() and world.model.paid() == 0
