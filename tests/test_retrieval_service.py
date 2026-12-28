"""La ricerca sull'indice dei passaggi e il comando ``query``."""

import sqlite3
import sys
from collections import Counter

import numpy as np
import pytest
from qdrant_client import QdrantClient

from paperhunter import config as cfg
from paperhunter import main
from paperhunter.catalog.store import Catalog
from paperhunter.errors import EmbeddingError, RetrievalUnavailable
from paperhunter.indexing import embedder, retrieval_service, vector_index
from paperhunter.models import ResolutionLevel, RunManifest, SectionRole, WorkRecord
from tests import price_fakes
from tests.fakes import FakeRetrieval
from tests.index_fakes import build, passage, sha


class Model:
    """Il modello di embedding: conta le domande che paga."""

    embed_batch_size = 100

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.down = False

    def get_text_embedding_batch(self, texts):
        self.asked += texts
        if self.down:
            raise EmbeddingError("OpenRouter giù (finto)")
        return [np.random.default_rng(len(text)).normal(
            size=cfg.settings.qdrant.embedding_dimension).tolist() for text in texts]


@pytest.fixture(autouse=True)
def model(monkeypatch, tmp_path):
    fake = Model()
    monkeypatch.setattr(embedder, "get_embedding_model", lambda: fake)
    monkeypatch.setattr(cfg.settings.output, "base_dir", str(tmp_path / "out"))
    price_fakes.install(monkeypatch, *price_fakes.configured(cfg.settings))
    return fake


def names(hits) -> list[str]:
    """Il testo dei passaggi trovati, o l'opera."""
    return [hit.passage.text if hasattr(hit, "passage") else hit.work_id for hit in hits]


def at(cosine: float, other: int = 1, dimension: int = 8) -> list[float]:
    """Un vettore a quel coseno dalla domanda, che è il primo asse; ``other``: l'altro asse."""
    vector = [0.0] * dimension
    vector[0], vector[other] = cosine, (1 - cosine ** 2) ** 0.5
    return vector


# ============================================================================
# Ordine
# ============================================================================

# Coseno con la domanda e volte che dice «autodan», in passaggi lunghi uguale.
CHANNELS = {"A": (0.9, 0), "B": (0.8, 0), "C": (0.7, 0), "D": (0.6, 1), "E": (0.5, 2)}


@pytest.fixture
def two_channels(monkeypatch, tmp_path):
    text = {name: " ".join([name * 3] + ["autodan"] * times + ["filler"] * (3 - times))
            for name, (_, times) in CHANNELS.items()}
    build(monkeypatch, tmp_path, [passage(name, text=text[name]) for name in CHANNELS],
          {text[name]: at(cosine, axis) for axis, (name, (cosine, _)) in
           enumerate(CHANNELS.items(), start=1)} | {"AutoDAN?": at(1)})
    return {text[name]: name for name in CHANNELS}


def test_the_rank_is_the_fusion_of_the_two_channels(two_channels, monkeypatch):
    """Densi: A B C D E; parole: E D."""
    monkeypatch.setattr(embedder, "get_embedding_model", lambda: pytest.fail("già pagata"))
    with retrieval_service.opened() as service:
        hits = service.search_passages("AutoDAN?", mmr=1)
        assert [two_channels[text] for text in names(hits)] == ["E", "D", "A", "B", "C"]
        assert [hit.rank for hit in hits] == [1, 2, 3, 4, 5]
        assert [hit.score for hit in hits] == pytest.approx(
            [1 / 65 + 1 / 61, 1 / 64 + 1 / 62, 1 / 61, 1 / 62, 1 / 63])
        # Coi pesi della v3.6 sarebbe passato avanti D: la prova sa vedere un peso.
        assert 0.6 / 64 + 0.3 / 62 > 0.6 / 65 + 0.3 / 61

        monkeypatch.setattr(cfg.settings.retrieval, "prefetch", 2)  # densi: A B; parole: E D
        hits = service.search_passages("AutoDAN?", k=2, mmr=1)
        assert [two_channels[text] for text in names(hits)] == ["A", "E"]
        assert len(service.search_passages("AutoDAN?", k=5)) == 5
        monkeypatch.setattr(cfg.settings.retrieval, "rrf_k", 1)
        assert service.search_passages("AutoDAN?", k=1)[0].score == pytest.approx(1 / 2)


def test_a_name_the_embedding_does_not_know_is_found_by_its_words(monkeypatch, tmp_path):
    """I vettori sono a caso: quello che si trova, lo trova BM25."""
    tools = [f"{first}{last}" for first in ("Auto", "Prompt", "Jail", "Guard", "Shield", "Red")
             for last in ("DAN", "Bench", "Fuzz-2", "LLM", "Smith")]
    build(monkeypatch, tmp_path, [
        *(passage(tool, text=f"We introduce {tool}, a system for language model safety.")
          for tool in tools),
        *(passage(f"Case {n}", text=f"A language model system for safety, case {n}.")
          for n in range(300))], dimension=32)
    with retrieval_service.opened() as service:
        def recall() -> float:
            found = [service.search_passages(f"How does the {tool} system work?")
                     for tool in tools]
            return np.mean([any(f" {tool}," in text for text in names(hits))
                            for tool, hits in zip(tools, found)])
        assert recall() >= 0.9
        monkeypatch.setattr(retrieval_service.sparse, "encode_query",
                            lambda query: vector_index.sparse.encode(""))
        assert recall() < 0.2


def test_passages_that_say_the_same_are_not_all_shown_first(monkeypatch, tmp_path):
    build(monkeypatch, tmp_path, [passage(name, text=name) for name in ("uno", "copia", "altro")],
          {"uno": at(0.9), "copia": at(0.89), "altro": at(0.5, 2), "domanda": at(1)})
    with retrieval_service.opened() as service:
        assert names(service.search_passages("domanda", mmr=1)) == ["uno", "copia", "altro"]
        hits = service.search_passages("domanda", k=2)
        assert names(hits) == ["uno", "altro"]
        assert [hit.score for hit in hits] == pytest.approx([1 / 61, 1 / 63])


def test_a_paper_does_not_take_all_the_places(monkeypatch, tmp_path):
    build(monkeypatch, tmp_path, [
        *(passage("Alpha", n, f"alpha {n}") for n in range(5)), passage("Beta", text="beta")],
        {f"alpha {n}": at(0.9 - n / 100, n + 1) for n in range(5)}
        | {"beta": at(0.1), "domanda": at(1)})
    with retrieval_service.opened() as service:
        assert names(service.search_passages("domanda", mmr=1)) == [
            "alpha 0", "alpha 1", "alpha 2", "beta"]
        assert names(service.search_passages("domanda", mmr=1, max_per_paper=1)) == [
            "alpha 0", "beta"]
        assert len(service.search_passages("domanda", mmr=1, max_per_paper=9)) == 6


def test_papers_are_ranked_by_their_best_passage_for_each_question(monkeypatch, tmp_path):
    papers = {"Alpha": ([0.9, 0.8, 0.1], 1), "Beta": ([0.7, 0.2, 0.9], 2),
              "Gamma": ([0.1, 0.1, 0.8], 3)}
    vectors = {}
    for paper, (cosines, axis) in papers.items():
        for n, cosine in enumerate(cosines):
            vectors[f"{paper} {n}"] = at(cosine, axis) if n < 2 else [
                0.0, 0, 0, 0, 0, cosine, 0, (1 - cosine ** 2) ** 0.5]
    build(monkeypatch, tmp_path, [
        passage(paper, n, f"{paper} {n}") for paper in papers for n in range(3)],
        vectors | {"prima": at(1), "seconda": [0, 0, 0, 0, 0, 1, 0, 0]})
    work = {paper: f"doc:{sha(paper)[:16]}" for paper in papers}
    with retrieval_service.opened() as service:
        first = service.search_papers(["prima"])
        assert names(first) == [work["Alpha"], work["Beta"], work["Gamma"]]
        both = service.search_papers(["prima", "seconda"])
        # Alpha: prima e terza; Beta: seconda e prima; Gamma: terza e seconda.
        assert names(both) == [work["Beta"], work["Alpha"], work["Gamma"]]
        assert [hit.score for hit in both] == pytest.approx(
            [1 / 62 + 1 / 61, 1 / 61 + 1 / 63, 1 / 63 + 1 / 62])
        assert [hit.best_chunk_id for hit in both] == [
            passage(paper, n).chunk_id for paper, n in (("Beta", 2), ("Alpha", 0), ("Gamma", 2))]
        assert names(service.search_papers(["prima", "seconda"], k=1)) == [work["Beta"]]


# ============================================================================
# Filtri e letture: come il fake
# ============================================================================

LIBRARY = [passage(paper, n, f"Prompt injection {paper} {n}.", **payload)
           for paper, payload in {
               "Alpha": {"year": 2022, "category": ["Attacks"], "work_id": "arxiv:2201.00001"},
               "Beta": {"year": 2023, "category": ["Defenses"], "section_role": "results"},
               "Gamma": {"year": 2024, "category": ["Benchmarks", "Attacks"]},
               "Delta": {"category": []}}.items() for n in range(3)]


@pytest.fixture(params=["vero", "finto"])
def library(request, monkeypatch, tmp_path):
    if request.param == "finto":
        yield FakeRetrieval(LIBRARY)
        return
    build(monkeypatch, tmp_path, LIBRARY)
    with retrieval_service.opened() as service:
        yield service


@pytest.mark.parametrize("filters, papers", [
    (None, "Alpha Beta Gamma Delta"),
    ({}, "Alpha Beta Gamma Delta"),
    ({"category": "Attacks"}, "Alpha Gamma"),
    ({"category": ["Attacks", "Defenses"]}, "Alpha Beta Gamma"),
    ({"category": []}, ""),
    ({"year": (2023, 2024)}, "Beta Gamma"),
    ({"year": (None, 2022)}, "Alpha"),
    ({"year": (2023, None)}, "Beta Gamma"),
    ({"section_role": SectionRole.RESULTS}, "Beta"),
    ({"section_role": ["results", "table"]}, "Beta"),
    ({"doc_id": sha("Delta")}, "Delta"),
    ({"work_ids": ["arxiv:2201.00001"]}, "Alpha"),
    ({"category": "Attacks", "year": (2023, None)}, "Gamma"),
])
def test_filters(library, filters, papers):
    wanted = {found.work_id for paper in papers.split() for found in LIBRARY
              if found.doc_id == sha(paper)}
    hits = library.search_passages("prompt injection", filters=filters)
    assert {hit.passage.work_id for hit in hits} == wanted and len(hits) == 3 * len(wanted)
    assert set(names(library.search_papers(["prompt injection"], filters=filters))) == wanted


def test_only_some_works(library):
    hits = library.search_passages("prompt injection", ["arxiv:2201.00001"], {"year": (2000, None)})
    assert {hit.passage.doc_id for hit in hits} == {sha("Alpha")}
    assert library.search_passages("prompt injection", []) == []


def test_an_unknown_filter_is_an_error(library):
    with pytest.raises(ValueError, match="'venue'"):
        library.search_passages("prompt injection", filters={"venue": "ACL"})


def test_passages_by_name(library):
    a, b = LIBRARY[1], LIBRARY[5]
    assert library.fetch_passages() == library.fetch_passages(["0" * 16]) == []
    for hits, wanted in (
            (library.fetch_passages([b.chunk_id, a.chunk_id]), [a, b]),
            (library.fetch_passages(sids=[f"{a.doc_id}:s2", f"{b.doc_id}:s3"]), [a, b]),
            (library.fetch_passages(work_ids=["arxiv:2201.00001"]), LIBRARY[:3]),
            (library.fetch_passages([b.chunk_id], [f"{a.doc_id}:s2"], ["arxiv:2201.00001"]),
             [*LIBRARY[:3], b])):
        wanted = sorted(wanted, key=lambda found: (found.doc_id, found.order))
        assert [hit.passage for hit in hits] == wanted
        assert [(hit.rank, hit.score) for hit in hits] == [
            (rank, 1) for rank in range(1, len(wanted) + 1)]


def test_a_question_is_paid_once(monkeypatch, tmp_path, model):
    build(monkeypatch, tmp_path, LIBRARY)
    for _ in range(2):
        with retrieval_service.opened() as service:
            service.search_passages("a new question")
            service.search_papers(["a new question", "another", "another"])
    assert model.asked == ["a new question", "another"]


def test_a_question_without_words_to_search_uses_the_vectors(monkeypatch, tmp_path):
    build(monkeypatch, tmp_path, LIBRARY)
    with retrieval_service.opened() as service:
        assert len(service.search_passages("what is this?")) == len(LIBRARY)


def broken(*args, **kwargs):
    raise sqlite3.OperationalError("disk I/O error")


@pytest.mark.parametrize("ask", [
    lambda service: service.search_passages("  "), lambda service: service.search_papers([]),
    lambda service: service.search_papers(["una domanda", ""])])
def test_a_blank_question_is_an_error(monkeypatch, tmp_path, model, ask):
    build(monkeypatch, tmp_path, LIBRARY)
    with retrieval_service.opened() as service, pytest.raises(ValueError, match="vuota"):
        ask(service)
    assert model.asked == []


def test_a_failure_is_never_an_empty_answer(monkeypatch, tmp_path, model):
    build(monkeypatch, tmp_path, LIBRARY)
    model.down = True
    with retrieval_service.opened() as service, pytest.raises(EmbeddingError):
        service.search_passages("a new question")
    model.down = False
    for name in ("query_points", "retrieve"):
        with monkeypatch.context() as broke:
            broke.setattr(QdrantClient, name, broken)
            with pytest.raises(RetrievalUnavailable, match="I/O"), (
                    retrieval_service.opened()) as service:
                service.search_passages("a new question")


def test_a_work_with_many_passages_does_not_hide_the_others(monkeypatch, tmp_path):
    """Quelli di Book rispondono tutti meglio, nei due canali, e sono più dei posti."""
    book = [passage("Book", n, f"AutoDAN AutoDAN chapter {n}.") for n in range(60)]
    others = [passage(f"Paper {n}", text=f"A long study number {n} that cites AutoDAN once.")
              for n in range(30)]
    build(monkeypatch, tmp_path, book + others,
          {found.text: at(0.9) for found in book} | {found.text: at(0.5) for found in others}
          | {"AutoDAN": at(1), "Zed": at(1)})
    with retrieval_service.opened() as service:
        found = service.search("AutoDAN", k=20)
        assert len(found.hits) == 20
        assert Counter(hit.passage.doc_id for hit in found.hits).most_common(2)[0][1] == 3
        assert len(service.search_passages("Zed", k=20)) == 20  # senza parole in comune
        assert len(service.search_papers(["AutoDAN"], k=2)) == 2
        # Finiti i passaggi ci si ferma.
        assert len(service.search_passages("AutoDAN", k=500)) == 33
        assert len(service.search_papers(["AutoDAN"], k=500)) == 31


def test_a_search_says_what_it_searched(monkeypatch, tmp_path):
    build(monkeypatch, tmp_path, LIBRARY)
    with retrieval_service.opened() as service:
        work = f"doc:{sha('Beta')[:16]}"
        assert service.search("injection", [work], {"category": "Defenses"}).filters == {
            "category": "Defenses", "work_ids": [work]}
        assert service.search("injection").filters is None


def test_a_question_that_cannot_be_encoded(monkeypatch, tmp_path):
    build(monkeypatch, tmp_path, LIBRARY)
    with retrieval_service.opened() as service:
        assert service.search("prompt \ud83d injection").query == "prompt ? injection"
        assert service.search_papers(["prompt \ud83d injection"])


# ============================================================================
# query
# ============================================================================

@pytest.fixture
def query(monkeypatch, tmp_path, capsys):
    build(monkeypatch, tmp_path, LIBRARY)

    def run(*args: str) -> tuple[int, str]:
        monkeypatch.setattr(sys, "argv", ["paperhunter", "--run-id", "q", "query", *args])
        capsys.readouterr()
        with pytest.raises(SystemExit) as stop:
            main.run()
        return stop.value.code, capsys.readouterr().out

    return run


def test_query_command(query, tmp_path):
    """Il nome e il titolo sono quelli di adesso, anche se l'indice non li sa ancora."""
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog.put_work(WorkRecord(
            work_id="arxiv:2301.00001", level=ResolutionLevel.ESATTO, title="The Beta paper",
            year=2023, authors=["Ada Beta"], bibtex_key="Beta_2023_Paper", in_corpus=True,
            doc_ids=[sha("Beta")]))
    code, printed = query("prompt injection", "--year-min", "2023", "--year-max", "2023")
    assert code == 0 and printed.count("(punteggio") == 3
    assert printed.count("[Beta_2023_Paper] The Beta paper (2023) (punteggio") == 3
    assert "Method" in printed and "Prompt injection Beta 0." in printed
    manifest = RunManifest.from_json((tmp_path / "out/runs/q/manifest.json").read_bytes())
    index = vector_index.manifest_path(vector_index.collection_name())
    assert manifest.starts[-1].inputs["index_manifest"] == sha(index.read_text())

    code, printed = query("prompt injection", "--category", "Attacks", "--year-min", "2023",
                          "-n", "2")
    assert code == 0 and printed.count("(punteggio") == 2
    assert printed.count(
        f"[doc:{sha('Gamma')[:16]}] Paper {sha('Gamma')[:8]} (punteggio") == 2


def test_nothing_found_is_not_a_failure(query):
    assert query("prompt injection", "--category", "Nessuna") == (
        0, "\nNessun risultato trovato.\n\n")


def test_query_still_shows_a_document_removed_after_the_index(query):
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog._execute("UPDATE documents SET status = 'excluded' WHERE doc_id = ?",
                         (sha("Beta"),))
    code, printed = query("prompt injection", "--category", "Defenses")
    assert code == 0
    assert printed.count(f"[doc:{sha('Beta')[:16]}] non è più nel corpus") == 3


def test_query_stops_on_a_failure(query, model, monkeypatch):
    model.down = True
    code, printed = query("a new question")
    assert code == 3 and "Nessun risultato" not in printed
    model.down, model.asked = False, []
    with monkeypatch.context() as broke:
        broke.setattr(QdrantClient, "query_points", broken)
        code, printed = query("prompt injection")
    assert code == 3 and "Nessun risultato" not in printed
    model.asked = []
    vector_index.manifest_path(vector_index.collection_name()).unlink()
    code, printed = query("a new question")
    assert code == 3 and "Nessun risultato" not in printed
    assert model.asked == []


def test_query_interactive(query, monkeypatch):
    answers = iter(["prompt injection", "defenses", "quit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    code, printed = query("-n", "1")
    assert code == 0 and printed.count("[1] ") == 2

    def closed(prompt):
        raise EOFError
    monkeypatch.setattr("builtins.input", closed)
    assert query()[0] == 0


@pytest.mark.parametrize("args", [("",), ("x", "-n", "0"), ("x", "--no-rerank")])
def test_query_usage(query, args):
    assert query(*args)[0] == 2
