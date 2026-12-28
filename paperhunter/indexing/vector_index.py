"""L'indice dei passaggi: una collezione Qdrant con un vettore denso e uno sparso per passaggio.

Dipende solo da ciò che c'è su disco, i passaggi, il catalogo e i vettori già pagati. ``build``
corregge i punti che non sono come dovrebbero, la rilegge tutta e solo allora le scrive accanto il
manifest: una collezione senza manifest non si usa (``require_verified``). Il nome dice il modello,
la dimensione e la forma dei vettori: cambiato uno dei tre è un'altra collezione, e quella di prima
resta buona finché la nuova non è verificata.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import re
import sqlite3
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from qdrant_client import QdrantClient, models

from paperhunter import corpora
from paperhunter.attribution import roles
from paperhunter.catalog.store import Catalog
from paperhunter.config import settings
from paperhunter.errors import DataError, IndexNotReady, RetrievalUnavailable
from paperhunter.indexing import sparse
from paperhunter.indexing.embedder import HEADER_V, Embedder, embedded_text
from paperhunter.ingestion import passages
from paperhunter.models import Bm25Settings, IndexManifest, PassagePayloadV4
from paperhunter.utils.files import write_atomic

DENSE = "dense"
SPARSE = "bm25"
SCHEMA = 1  # da alzare quando cambiano ``sparse`` o la forma della collezione
_PREFIX = "ph4_passages__"
_BATCH = 200


@dataclass(frozen=True)
class Entry:
    """Un punto dell'indice: il payload, che è il passaggio intero, e il testo dei suoi vettori."""

    payload: Mapping[str, Any]
    text: str

    @property
    def id(self) -> int:
        return int(self.payload["chunk_id"], 16)

    @property
    def sha(self) -> str:
        """Il nome del suo vettore denso (``Embedder``)."""
        return self.payload["embed_sha"]


# ============================================================================
# Che cosa ci deve essere
# ============================================================================

def entries(catalog: Catalog, sample: Optional[int] = None) -> list[Entry]:
    """I passaggi dei documenti ``done``, col ruolo delle frasi e con quello che del lavoro e delle
    opere citate sa il catalogo.

    ``sample``: come in ``passages.ready``.
    """
    found = []
    for row in passages.ready(catalog, sample):
        for passage in roles.passages_of(catalog, row["doc_id"], row["title"]):
            text = embedded_text(row["title"], passage)
            found.append(Entry(PassagePayloadV4.from_dict({
                **passage.to_dict(), "work_id": row["work_id"], "year": row["year"],
                "category": [row["category"]] if row["category"] else [],
                "embed_header_v": HEADER_V,
                "embed_sha": hashlib.sha256(text.encode()).hexdigest()}).to_dict(), text))
    return found


# ============================================================================
# Collezione
# ============================================================================

def collection_name() -> str:
    """La collezione che va con la config di adesso."""
    slug = re.sub(r"[^a-z0-9]+", "-", settings.embedding.model.lower())
    return f"{_PREFIX}{slug}__d{settings.qdrant.embedding_dimension}__s{SCHEMA}"


def manifest_path(collection: str) -> Path:
    return Path(settings.index.dir) / f"{collection}.manifest.json"


@contextmanager
def opened() -> Iterator[QdrantClient]:
    """Il Qdrant dell'indice, che sta in una cartella e si apre da un processo alla volta."""
    where = f"indice {settings.index.dir}"
    try:
        client = QdrantClient(path=settings.index.dir)
    except (ValueError, EOFError, pickle.UnpicklingError) as exc:  # fermato mentre scriveva
        raise RetrievalUnavailable(
            f"{where}: file guasto ({exc}). Cancella la cartella e rilancia "
            f"'{corpora.command('index')}': i vettori già pagati stanno altrove") from exc
    except (OSError, RuntimeError, sqlite3.Error) as exc:
        raise RetrievalUnavailable(f"{where}: {exc}") from exc
    try:
        yield client
    except sqlite3.Error as exc:
        raise RetrievalUnavailable(f"{where}: {exc}") from exc
    finally:
        client.close()


def read_manifest() -> IndexManifest:
    """Il manifest della collezione che va con la config di adesso, o ``IndexNotReady``."""
    name = collection_name()
    try:
        return IndexManifest.from_json(manifest_path(name).read_bytes())
    except (OSError, ValueError) as exc:
        raise IndexNotReady(f"l'indice {name} non c'è o non è verificato ({type(exc).__name__}): "
                            f"esegui '{corpora.command('index')}'") from exc


def require_current(catalog: Catalog) -> None:
    """``IndexNotReady`` se 'paperhunter index' cambierebbe l'indice: dall'ultima volta il
    catalogo ha documenti, lavori o categorie diversi."""
    manifest = read_manifest()
    if _payloads_sha256(entries(catalog, manifest.sample)) != manifest.payloads_sha256:
        raise IndexNotReady("l'indice è di prima delle ultime modifiche al catalogo: esegui "
                            f"'{corpora.command('index')}'")


def require_verified(client: QdrantClient) -> tuple[str, IndexManifest]:
    """La collezione da interrogare e il suo manifest, o ``IndexNotReady``."""
    name, manifest = collection_name(), read_manifest()
    if (manifest.collection, manifest.model, manifest.dimension) != (
            name, settings.embedding.model, settings.qdrant.embedding_dimension) or (
            not client.collection_exists(name)) or (
            client.count(name).count != sum(manifest.points.values())):
        raise IndexNotReady(f"l'indice {name} non è quello del suo manifest: esegui "
                            f"'{corpora.command('index')}'")
    return name, manifest


def build(client: QdrantClient, embedder: Embedder, wanted: Sequence[Entry],
          sample: Optional[int] = None) -> IndexManifest:
    """Porta la collezione a contenere proprio ``wanted``; i vettori devono essere già pagati."""
    name = collection_name()
    entry_of = {entry.id: entry for entry in wanted}
    if not client.collection_exists(name):
        client.create_collection(
            name,
            vectors_config={DENSE: models.VectorParams(size=embedder.dimension,
                                                       distance=models.Distance.COSINE)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(
                modifier=models.Modifier.IDF)})
    for writes in range(3):
        extra, wrong = _differences(client, name, embedder, entry_of)
        if not extra and not wrong:
            break
        manifest_path(name).unlink(missing_ok=True)
        if writes == 2:
            raise DataError(f"indice {name}: scritto due volte, {len(wrong)} passaggi su "
                            f"{len(entry_of)} non sono come dovrebbero e {len(extra)} sono di "
                            "troppo: non si può usare. Cancella la cartella "
                            f"{settings.index.dir} e rilancia '{corpora.command('index')}': si "
                            "rifà senza ripagare i vettori")
        for ids in _batches(extra):
            client.delete(name, models.PointIdsList(points=ids))
        for batch in _batches(wrong):
            client.upsert(name, [
                models.PointStruct(id=entry.id, payload=dict(entry.payload), vector={
                    DENSE: vector.tolist(), SPARSE: sparse.encode(entry.text)})
                for entry, vector in zip(batch, embedder.vectors([entry.sha for entry in batch]))])
    manifest = IndexManifest(
        collection=name, model=embedder.model, dimension=embedder.dimension,
        bm25=Bm25Settings(k1=sparse.K1, b=sparse.B, mean_terms=sparse.MEAN_TERMS),
        points=Counter(entry.payload["doc_id"] for entry in wanted), sample=sample,
        payloads_sha256=_payloads_sha256(wanted))
    write_atomic(manifest_path(name), manifest.to_json().encode())
    for other in client.get_collections().collections:
        if other.name.startswith(_PREFIX) and other.name != name:
            manifest_path(other.name).unlink(missing_ok=True)
            client.delete_collection(other.name)
    return manifest


def _payloads_sha256(wanted: Sequence[Entry]) -> str:
    return hashlib.sha256("".join(
        f"{json.dumps(entry.payload, sort_keys=True)}\n" for entry in wanted
    ).encode()).hexdigest()


def _differences(client: QdrantClient, name: str, embedder: Embedder,
                 entry_of: Mapping[int, Entry]) -> tuple[list[int], list[Entry]]:
    """Rilegge la collezione: i punti di troppo, e i passaggi che mancano o hanno un payload o un
    vettore diverso dal loro."""
    extra: list[int] = []
    wrong = dict(entry_of)
    for batch in scroll(client, name, with_vectors=True):
        extra += [point.id for point in batch if point.id not in entry_of]
        pairs = [(point, entry_of[point.id]) for point in batch if point.id in entry_of]
        dense = embedder.vectors([entry.sha for _, entry in pairs])
        for (point, entry), vector in zip(pairs, dense):
            words, expected = point.vector[SPARSE], sparse.encode(entry.text)
            if (point.payload == entry.payload
                    and np.allclose(point.vector[DENSE], vector, atol=1e-5)
                    and words.indices == expected.indices
                    and np.allclose(words.values, expected.values)):
                del wrong[point.id]
    return extra, list(wrong.values())


def scroll(client: QdrantClient, name: str, **options: Any) -> Iterator[list[models.Record]]:
    """Tutti i punti di una collezione, a lotti; ``options`` di ``QdrantClient.scroll``."""
    offset = None
    while True:
        points, offset = client.scroll(name, limit=_BATCH, offset=offset, **options)
        yield points
        if offset is None:
            return


def _batches(items: list) -> Iterator[list]:
    return (items[start:start + _BATCH] for start in range(0, len(items), _BATCH))
