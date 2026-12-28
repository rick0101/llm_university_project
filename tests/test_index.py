"""L'indice dei passaggi: vettori sparsi, vettori densi pagati una volta, collezione verificata."""

import hashlib
import json
import math
import shutil
import sqlite3
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import openai
import pytest
from qdrant_client import QdrantClient, models

from paperhunter import config as cfg
from paperhunter.catalog.store import Catalog
from paperhunter.errors import DataError, EmbeddingError, IndexNotReady, InfraError
from paperhunter.indexing import embedder, sparse, vector_index
from paperhunter.indexing.embedder import Embedder
from paperhunter.ingestion import passages
from paperhunter.llm.client import BadResponse
from paperhunter.models import IndexManifest, PassagePayloadV4, ResolutionLevel
from paperhunter.resolve import identity
from paperhunter.resolve.records import Record
from tests import price_fakes, tei_fakes
from tests.test_ingest import Reply, corpus, grobid  # noqa: F401


# ============================================================================
# Vettori sparsi
# ============================================================================

@pytest.mark.parametrize("text, found", [
    ("Defenses against a defense", ["defens", "defens"]),
    ("Prompt-injection", ["prompt-inject", "prompt", "inject"]),
    ("the GPT-4 model of 2023", ["gpt-4", "gpt", "4", "model", "2023"]),
    ("GPT\u20114 GPT\u20134 jail\u00adbreak", ["gpt-4", "gpt", "4"] * 2 + ["jailbreak"]),
    ("Claude 3.5 e il caso x", ["claud", "3", "5", "il", "caso"]),
    ("Tramèr, ﬁne_tuned ＬＬＭ", ["tramèr", "fine", "tune", "llm"]),
    ("of the and", []),
])
def test_terms(text, found):
    assert sparse.terms(text) == found


def test_sparse_vectors_are_the_same_everywhere():
    """Se questo cambia, i vettori già scritti non valgono più: va alzato ``SCHEMA``."""
    vector = sparse.encode("AutoDAN writes readable jailbreaks; AutoDAN is a jailbreak attack.")
    written = json.dumps([vector.indices, [round(value, 9) for value in vector.values]])
    assert vector_index.SCHEMA == 1
    assert hashlib.sha256(written.encode()).hexdigest()[:16] == "65a7e6c473d86ad5"


def test_a_search_on_sparse_vectors_is_bm25():
    texts = ["AutoDAN attacks AutoDAN", "attacks " * 40, "a defense"]
    client = QdrantClient(":memory:")
    client.create_collection("c", vectors_config={}, sparse_vectors_config={
        "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)})
    client.upsert("c", [models.PointStruct(id=n, payload={}, vector={"bm25": sparse.encode(text)})
                        for n, text in enumerate(texts)])
    found = client.query_points("c", using="bm25",
                                query=sparse.encode_query("the AutoDAN attack attack")).points

    def score(text: str) -> float:
        terms = Counter(sparse.terms(text))
        length = sum(terms.values()) / sparse.MEAN_TERMS
        with_term = {term: sum(term in sparse.terms(other) for other in texts)
                     for term in ("autodan", "attack")}
        return sum(math.log(1 + (len(texts) - n + 0.5) / (n + 0.5)) * terms[term] * 2.2
                   / (terms[term] + 1.2 * (0.25 + 0.75 * length))
                   for term, n in with_term.items())

    assert [point.id for point in found] == [0, 1]
    assert [point.score for point in found] == pytest.approx([score(texts[0]), score(texts[1])])


# ============================================================================
# Vettori densi
# ============================================================================

class Model:
    """Un modello di embedding che conta i testi e a cui si può dire di guastarsi."""

    embed_batch_size = 2
    why: Exception = BadResponse("vettore nullo")

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.breaks_after = math.inf
        self.refuses = ""  # un testo che contiene questo fa fallire la richiesta intera

    @staticmethod
    def vector(text: str) -> list[float]:
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
        return np.random.default_rng(seed).normal(
            size=cfg.settings.qdrant.embedding_dimension).tolist()

    def get_text_embedding_batch(self, texts: list[str]) -> list[list[float]]:
        assert len(texts) <= self.embed_batch_size
        if len(self.asked) + len(texts) > self.breaks_after:
            raise EmbeddingError("OpenRouter giù (finto)")
        self.asked += texts
        if self.refuses and any(self.refuses in text for text in texts):
            raise EmbeddingError("vettore nullo (finto)") from self.why
        return [self.vector(text) for text in texts]

    def paid(self) -> int:
        """Quanti testi dall'ultima volta."""
        self.asked, asked = [], self.asked
        return len(asked)


@pytest.fixture
def model(monkeypatch, tmp_path):
    fake = Model()
    monkeypatch.setattr(embedder, "get_embedding_model", lambda: fake)
    monkeypatch.setattr(cfg.settings.qdrant, "embedding_dimension", 16)
    monkeypatch.setattr(cfg.settings.index, "dir", str(tmp_path / "data/index"))
    monkeypatch.setattr(cfg.settings.index, "vectors_path", str(tmp_path / "data/v.sqlite"))
    chat, embeddings = price_fakes.configured(cfg.settings)
    price_fakes.install(monkeypatch, chat, embeddings | {"altro/modello": price_fakes.EMBED_PRICE})
    return fake


TEXTS = {hashlib.sha256(text.encode()).hexdigest(): text for text in ("uno", "due", "tre")}
NAMES = {sha: f"documento {text}" for sha, text in TEXTS.items()}


def test_a_vector_is_paid_once(model, monkeypatch):
    with Embedder() as vectors:
        vectors.pay(TEXTS, NAMES)
        found = vectors.vectors(list(TEXTS))
    assert model.paid() == 3
    assert np.linalg.norm(found, axis=1) == pytest.approx([1, 1, 1])
    right = np.array(Model.vector("due"))
    assert found[1] == pytest.approx(right / np.linalg.norm(right), abs=1e-6)
    with Embedder() as vectors:
        vectors.pay(TEXTS, NAMES)
        assert model.paid() == 0
    for section, name, value in (("embedding", "model", "altro/modello"),
                                 ("qdrant", "embedding_dimension", 8)):
        monkeypatch.setattr(getattr(cfg.settings, section), name, value)
        with Embedder() as vectors:
            vectors.pay(TEXTS, NAMES)
            assert model.paid() == 3


def test_what_was_paid_before_a_stop_is_kept(model):
    model.breaks_after = 2
    with pytest.raises(EmbeddingError), Embedder() as vectors:
        vectors.pay(TEXTS, NAMES)
    model.breaks_after = math.inf
    assert model.paid() == 2
    with Embedder() as vectors:
        assert len(vectors.missing([*TEXTS, *TEXTS])) == 1
        vectors.pay(TEXTS, NAMES)
    assert model.paid() == 1


def refused(status: int) -> openai.APIStatusError:
    response = httpx.Response(status, request=httpx.Request("POST", "http://x"))
    return openai.APIStatusError("no", response=response, body=None)


@pytest.mark.parametrize("why, kept", [
    (BadResponse("vettore nullo"), True), (refused(400), True), (refused(413), True),
    (refused(401), False), (None, False)])
def test_a_text_the_model_does_not_take_is_named_and_the_others_kept(model, why, kept):
    model.refuses, model.why = "due", why
    with pytest.raises(EmbeddingError) as error, Embedder() as vectors:
        vectors.pay(TEXTS, NAMES)
    assert ("documento due" in str(error.value)) == kept
    assert model.paid() == (4 if kept else 2)
    with Embedder() as vectors:
        assert len(vectors.missing(TEXTS)) == (2 if kept else 3)
        model.refuses = ""
        vectors.pay(TEXTS, NAMES)
        assert vectors.missing(TEXTS) == []


def test_nothing_is_paid_that_cannot_be_kept(model):
    with Embedder() as vectors:
        other = sqlite3.connect(cfg.settings.index.vectors_path, isolation_level=None)
        other.execute("BEGIN IMMEDIATE")
        vectors._db.execute("PRAGMA busy_timeout = 10")
        with pytest.raises(InfraError, match="locked"):
            vectors.pay(TEXTS, NAMES)
        other.close()
    assert model.paid() == 0


@pytest.mark.parametrize("blob", [
    np.zeros(16, "<f4").tobytes(), np.full(16, np.nan, "<f4").tobytes(),
    np.ones(15, "<f4").tobytes(), b"123", None])
def test_a_bad_vector_is_never_used(model, blob):
    sha = next(iter(TEXTS))
    with Embedder() as vectors:
        if blob is not None:
            vectors._sql("INSERT INTO vectors VALUES (?, ?, ?, ?)", sha, vectors.model, 16, blob)
        with pytest.raises(DataError, match="nullo o guasto"):
            vectors.vectors([sha])


# ============================================================================
# Indice
# ============================================================================

class Index:
    """``ingest`` e ``index`` veri dalla CLI, su PDF finti e un modello finto."""

    def __init__(self, corpus, grobid, model, capsys) -> None:  # noqa: F811
        self.corpus, self.grobid, self.model, self.capsys = corpus, grobid, model, capsys

    def pdf(self, name: str, folder: str = "Cat1", sentences: int = 60) -> str:
        self.grobid.answers[name] = Reply(200, tei_fakes.tei(
            tei_fakes.div("".join(tei_fakes.s(f"Text of {name}, sentence {n}. ")
                                  for n in range(sentences)), head="Introduction", n="1"),
            title=f"Paper {name}"))
        return self.corpus.pdf(f"{folder}/{name}.pdf", name)

    def ingest(self) -> None:
        assert self.corpus.ingest() == 0

    def __call__(self, *args: str) -> int:
        self.capsys.readouterr()
        code = self.corpus.cli("index", *args)
        self.printed = self.capsys.readouterr().out
        return code

    def points(self) -> dict[int, models.Record]:
        with vector_index.opened() as client:
            name, _ = vector_index.require_verified(client)
            return {point.id: point
                    for point in client.scroll(name, limit=10_000, with_vectors=True)[0]}

    def documents(self) -> Counter:
        return Counter(point.payload["doc_id"] for point in self.points().values())

    def is_verified(self) -> bool:
        with vector_index.opened() as client:
            try:
                vector_index.require_verified(client)
            except IndexNotReady:
                return False
            return True


@pytest.fixture
def index(corpus, grobid, model, capsys):  # noqa: F811
    return Index(corpus, grobid, model, capsys)


def manifest_file():
    return vector_index.manifest_path(vector_index.collection_name())


def test_index_command(index):
    a, b = index.pdf("a"), index.pdf("b", "Altra", sentences=200)
    index.ingest()
    assert index() == 0
    on_disk = {doc_id: passages.load(doc_id) for doc_id in (a, b)}
    assert len(on_disk[b]) > 1
    assert index.documents() == {doc_id: len(found) for doc_id, found in on_disk.items()}
    assert index.model.paid() == sum(map(len, on_disk.values()))
    works = dict(index.corpus.query("SELECT doc_id, work_id FROM documents"))
    points = index.points()
    for doc_id, category in ((a, "Categoria uno"), (b, "Altra")):
        for passage in on_disk[doc_id]:
            point = points[int(passage.chunk_id, 16)]
            payload = PassagePayloadV4.from_dict(point.payload)
            text = f"{'a' if doc_id == a else 'b'}\nIntroduction\n\n{passage.text}"
            assert payload.to_dict() == passage.to_dict() | {
                "work_id": works[doc_id], "category": [category], "has_reported": False,
                "own_ratio": 0, "sent_attr": dict.fromkeys(passage.sids, "BACKGROUND"),
                "embed_header_v": embedder.HEADER_V,
                "embed_sha": hashlib.sha256(text.encode()).hexdigest()}
            vector = np.array(Model.vector(text))
            assert point.vector["dense"] == pytest.approx(vector / np.linalg.norm(vector),
                                                          abs=1e-5)
            assert point.vector["bm25"].indices == sparse.encode(text).indices
    manifest = IndexManifest.from_json(manifest_file().read_bytes())
    assert manifest.points == index.documents() and manifest.sample is None
    assert (manifest.model, manifest.dimension) == (cfg.settings.embedding.model, 16)
    with vector_index.opened() as client:
        info = client.get_collection(manifest.collection).config.params
    assert info.sparse_vectors["bm25"].modifier == models.Modifier.IDF


def test_nothing_new_nothing_done(index, monkeypatch):
    index.pdf("a")
    index.ingest()
    assert index() == 0
    index.model.paid()
    before = manifest_file().read_bytes()
    for name in ("upsert", "delete", "create_collection"):
        monkeypatch.setattr(QdrantClient, name, lambda *a, **k: pytest.fail("scritto"))
    assert index() == 0
    assert index.model.paid() == 0 and manifest_file().read_bytes() == before


def test_passages_of_other_rules_are_told(index, monkeypatch):
    index.pdf("a")
    index.ingest()
    assert index("--dry-run") == 0 and "regole di prima" not in index.printed
    monkeypatch.setattr(passages, "RULES", passages.RULES + 1)
    assert index("--dry-run") == 0 and "con regole di prima: 1." in index.printed


def test_the_index_follows_the_catalog(index):
    a, b = index.pdf("a"), index.pdf("b")
    index.ingest()
    assert index() == 0
    index.model.paid()
    before = manifest_file().read_bytes()

    c = index.pdf("c")
    index.ingest()
    assert index.corpus.cli("corpus", "remove", a, "--reason", "prova") == 0
    assert index() == 0
    assert "fuori dall'indice" not in index.printed
    assert "le opere che citano: 2." in index.printed
    assert set(index.documents()) == {b, c}
    assert index.model.paid() == len(passages.load(c))

    # Un dato del lavoro che il modello non vede: il payload cambia, i vettori no.
    known_as(b, "b", 2020)
    log(c, "v36")
    assert index() == 0
    assert "le opere che citano: 1." in index.printed
    assert index.model.paid() == 0
    assert {tuple(point.payload[name] for name in ("doc_id", "work_id", "year"))
            for point in index.points().values()} == {
                (b, "arxiv:2001.00001", 2020), (c, f"doc:{c[:16]}", None)}
    assert manifest_file().read_bytes() != before

    # Il titolo invece lo vede.
    known_as(b, "Un altro titolo", 2020)
    log(c, "resolve")
    assert index() == 0
    assert "paperhunter resolve" not in index.printed
    assert index.model.paid() == len(passages.load(b))


def test_query_warns_when_the_index_is_behind(index, caplog):
    a = index.pdf("a")
    index.ingest()
    assert index() == 0 and index.corpus.cli("query", "text") == 0
    assert "ultime modifiche al catalogo" not in caplog.text
    known_as(a, "a", 2020)
    assert index.corpus.cli("query", "text") == 0
    assert "ultime modifiche al catalogo" in caplog.text


def known_as(doc_id: str, title: str, year: int) -> None:
    """Quello che fa ``resolve`` quando riconosce il documento."""
    record = Record("arxiv", "2026-01-01", "2001.00001", title, ("Ada Rossi",), year, None,
                    "preprint", arxiv_id="2001.00001", published=f"{year}-01-01")
    with Catalog(cfg.settings.catalog.path) as catalog, catalog.transaction():
        identity.put(catalog, "arxiv:2001.00001", (record,), "1", doc_id)


def log(doc_id: str, source: str) -> None:
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog.log_resolution(source=source, level=ResolutionLevel.NON_RISOLTO, doc_id=doc_id)


def test_dry_run_costs_and_writes_nothing(index):
    index.pdf("a", sentences=200)
    index.ingest()
    assert index("--dry-run") == 0
    found = vector_index_entries()
    tokens = sum(math.ceil(len(entry.text) / 4) for entry in found)
    assert f"Passaggi: {len(found)} di 1 documenti" in index.printed
    assert (f"Vettori da pagare: {len(found)} (circa {tokens} token, tra 0.00 e "
            "0.00 $, secondo il fornitore)") in index.printed
    assert index.model.paid() == 0 and not index.is_verified()
    assert index() == 0 and index("--dry-run") == 0
    assert "Vettori da pagare: 0 (circa 0 token, 0.00 $)" in index.printed and index.is_verified()


def vector_index_entries():
    with Catalog(cfg.settings.catalog.path) as catalog:
        return vector_index.entries(catalog)


def test_a_sample_takes_every_category_in_turn(index):
    for name in "abcd":
        index.pdf(name)
    index.pdf("e", "Altra")
    index.ingest()
    assert index("--sample", "3") == 0
    category = dict(index.corpus.query("SELECT doc_id, category FROM doc_category_history"))
    chosen = index.documents()
    assert sorted(category[doc_id] for doc_id in chosen) == ["Altra"] + ["Categoria uno"] * 2
    assert IndexManifest.from_json(manifest_file().read_bytes()).sample == 3
    paid = index.model.paid()
    assert index("--sample", "3") == 0 and index.documents() == chosen
    assert index() == 0 and len(index.documents()) == 5
    assert index.model.paid() == len(index.points()) - paid


def test_a_model_down_leaves_the_index_as_it_was(index):
    index.pdf("a")
    index.ingest()
    assert index() == 0
    before = manifest_file().read_bytes()
    index.pdf("b", sentences=300)
    index.ingest()
    index.model.paid()
    index.model.breaks_after = 2
    assert index() == 3
    assert manifest_file().read_bytes() == before and index.is_verified()
    index.model.breaks_after = math.inf
    assert index() == 0 and len(index.documents()) == 2


def test_another_model_takes_over_only_when_it_is_ready(index, monkeypatch):
    index.pdf("a")
    index.ingest()
    assert index() == 0
    first, slug = vector_index.collection_name(), cfg.settings.embedding.model
    monkeypatch.setattr(cfg.settings.embedding, "model", "altro/modello")
    assert not index.is_verified()
    index.model.breaks_after = 0
    assert index() == 3 and not index.is_verified()
    monkeypatch.setattr(cfg.settings.embedding, "model", slug)
    assert index.is_verified()
    monkeypatch.setattr(cfg.settings.embedding, "model", "altro/modello")
    index.model.breaks_after = math.inf
    with vector_index.opened() as client:
        client.create_collection("un_altro_indice", vectors_config={})
    assert index() == 0 and index.is_verified()
    with vector_index.opened() as client:
        assert {found.name for found in client.get_collections().collections} == {
            vector_index.collection_name(), "un_altro_indice"} - {first}
    assert not vector_index.manifest_path(first).exists()


def spoil_nothing(points):
    return points


def lose_one(points):
    return points[1:]


def change_payload(points):
    points[0].payload["year"] = 1900
    return points


def change_dense(points):
    points[0].vector["dense"] = points[0].vector["dense"][::-1]
    return points


def change_words(points):
    points[0].vector["bm25"] = sparse.encode("parole di altri")
    return points


def change_a_word(points):
    vector = points[0].vector["bm25"]
    points[0].vector["bm25"] = models.SparseVector(
        indices=[*vector.indices[:-1], vector.indices[-1] + 1], values=vector.values)
    return points


def change_weights(points):
    vector = points[0].vector["bm25"]
    points[0].vector["bm25"] = models.SparseVector(
        indices=vector.indices, values=[value * 2 for value in vector.values])
    return points


@pytest.mark.parametrize("spoil, code", [
    (spoil_nothing, 0), (lose_one, 4), (change_payload, 4), (change_dense, 4), (change_words, 4),
    (change_a_word, 4), (change_weights, 4)])
def test_an_index_that_came_out_wrong_is_not_used(index, monkeypatch, spoil, code):
    index.pdf("a", sentences=200)
    index.ingest()
    upsert = QdrantClient.upsert
    with monkeypatch.context() as wrong:
        wrong.setattr(QdrantClient, "upsert",
                      lambda self, name, points: upsert(self, name, spoil(points)))
        assert index() == code
    assert index.is_verified() == (code == 0)
    index.model.paid()
    assert index() == 0 and index.is_verified() and index.model.paid() == 0


@pytest.mark.parametrize("spoil", [lose_one, change_payload, change_dense, change_words])
def test_a_wrong_point_is_written_again(index, monkeypatch, spoil):
    index.pdf("a", sentences=200)
    index.ingest()
    upsert, spoils = QdrantClient.upsert, [spoil]
    monkeypatch.setattr(QdrantClient, "upsert", lambda self, name, points: upsert(
        self, name, (spoils.pop() if spoils else spoil_nothing)(points)))
    assert index() == 0 and not spoils and index.is_verified()


def test_an_index_left_half_updated_is_not_used(index, monkeypatch):
    """Tanti punti quanti ne dice il manifest, ma non più i suoi."""
    a = index.pdf("a")
    index.ingest()
    assert index() == 0
    known_as(a, "a", 2020)
    with monkeypatch.context() as stopped:
        stopped.setattr(QdrantClient, "upsert", lambda *a, **k: 1 / 0)
        assert index() == 1
    assert not index.is_verified()
    assert index() == 0 and index.is_verified()


def test_a_point_that_cannot_be_removed(index, monkeypatch):
    index.pdf("a")
    b = index.pdf("b")
    index.ingest()
    assert index() == 0
    assert index.corpus.cli("corpus", "remove", b, "--reason", "prova") == 0
    monkeypatch.setattr(QdrantClient, "delete", lambda *a: None)
    assert index() == 4 and not index.is_verified()


def test_a_bad_vector_on_disk_stops_the_build(index, monkeypatch):
    index.pdf("a")
    index.ingest()
    assert index() == 0
    with sqlite3.connect(cfg.settings.index.vectors_path) as db:
        db.execute("UPDATE vectors SET vector = ?", (np.zeros(16, "<f4").tobytes(),))
    assert index() == 4 and index.is_verified()  # l'indice di prima ha ancora quelli buoni
    # Si tolgono, come dice il messaggio, e il modello non ridà gli stessi numeri.
    with sqlite3.connect(cfg.settings.index.vectors_path) as db:
        db.execute("DELETE FROM vectors")
    ((_, before),) = index.points().items()
    monkeypatch.setattr(index.model, "vector", lambda text: Model.vector(text)[::-1])
    assert index() == 0 and index.is_verified()
    ((_, after),) = index.points().items()
    assert after.payload == before.payload
    assert after.vector["dense"] == pytest.approx(before.vector["dense"][::-1], abs=1e-6)


def test_a_folder_left_half_written(index, caplog):
    index.pdf("a")
    index.ingest()
    assert index() == 0
    meta = Path(cfg.settings.index.dir) / "meta.json"
    for content in ("", meta.read_text()[:-5]):
        meta.write_text(content)
        caplog.clear()
        assert index() == 3 and "Cancella la cartella" in caplog.text
    index.model.paid()
    shutil.rmtree(cfg.settings.index.dir)
    assert index() == 0 and index.is_verified() and index.model.paid() == 0


def test_an_index_that_is_not_its_manifest_is_refused(index, monkeypatch):
    index.pdf("a", sentences=200)
    index.ingest()
    assert not index.is_verified()
    assert index() == 0 and index.is_verified()
    monkeypatch.setattr(cfg.settings.qdrant, "embedding_dimension", 8)
    assert not index.is_verified()
    monkeypatch.setattr(cfg.settings.qdrant, "embedding_dimension", 16)
    good = manifest_file().read_bytes()
    slug = cfg.settings.embedding.model
    for bad in (good[:-10], good.replace(b'"dimension": 16', b'"dimension": 8'),
                good.replace(slug.encode(), b"altro/modello"),
                good.replace(b'"collection": "ph4', b'"collection": "ph5')):
        assert bad != good
        manifest_file().write_bytes(bad)
        assert not index.is_verified()
    manifest_file().write_bytes(good)
    assert index.is_verified()
    with vector_index.opened() as client:
        client.delete(vector_index.collection_name(), models.PointIdsList(
            points=[next(iter(entry.id for entry in vector_index_entries()))]))
    assert not index.is_verified()
    with vector_index.opened() as client:
        client.delete_collection(vector_index.collection_name())
    assert not index.is_verified()


def test_what_index_needs(index, caplog):
    assert index() == 4  # nessun catalogo
    index.grobid.answers["a"] = Reply(503)
    index.pdf("b")
    a = index.pdf("a")
    index.grobid.answers["a"] = Reply(503)
    assert index.corpus.ingest() == 1
    assert index() == 0
    assert "fuori dall'indice: 1" in index.printed and a not in index.documents()
    assert "le opere che citano: 1." in index.printed
    with vector_index.opened():
        index.model.paid()
        index.pdf("a")
        index.ingest()
        # L'indice lo sta usando un altro: ci si ferma prima di leggere il catalogo.
        assert index() == 3 and index.model.paid() == 0 and "Passaggi" not in index.printed
        assert index("--dry-run") == 0
    path = passages.path_of(a)
    path.write_bytes(path.read_bytes().replace(b"sentence 1.", b"sentence X."))
    caplog.clear()
    assert index() == 4 and "ingest --force" in caplog.text
    path.unlink()
    with Catalog(cfg.settings.catalog.path) as catalog, catalog.transaction():
        catalog._execute("DELETE FROM doc_stages WHERE stage = 'passages'")
    caplog.clear()
    assert index() == 4 and "ingest --force" in caplog.text


def test_no_document_no_index(index):
    index.pdf("a")
    index.grobid.answers["a"] = Reply(503)
    assert index.corpus.ingest() == 1
    assert index() == 3


@pytest.mark.real_factory
def test_the_budget_stops_the_index_and_another_goes_on(index, monkeypatch):
    """Col client vero e un SDK finto: ogni richiesta passa dal tetto e lascia la sua riga."""
    requests = []

    def create(**request):
        requests.append(request["input"])
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=Model.vector(text)) for text in request["input"]],
            usage=SimpleNamespace(prompt_tokens=1000, total_tokens=1000, cost=0.4), id="x",
            model=request["model"])

    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: SimpleNamespace(
        embeddings=SimpleNamespace(create=create)))
    monkeypatch.setattr(cfg.settings, "openrouter_api_key", "chiave-finta")
    from paperhunter.utils import llm_factory
    monkeypatch.setattr(embedder, "get_embedding_model",
                        lambda: llm_factory.get_embedding_model(embed_batch_size=1))
    index.pdf("a", sentences=200)
    index.ingest()
    assert index("--budget-eur", "0.5") == 5
    assert len(requests) == 2 and not index.is_verified()
    assert index("--budget-eur", "100") == 0
    texts = [text for request in requests for text in request]
    assert sorted(texts) == sorted(entry.text for entry in vector_index_entries())
