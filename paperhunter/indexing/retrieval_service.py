"""La ricerca sull'indice dei passaggi: ``contracts.RetrievalService`` sopra ``vector_index``.

Due canali, i vettori densi e BM25, uniti coi soli ranghi (reciprocal rank fusion, Cormack et al.
2009): nessun peso e nessun boost, né per la sede né per l'anno. Un guasto è sempre un errore
tipizzato; una lista vuota vuol dire che nell'indice non c'è niente che risponda.

Le opere sono quelle dell'ultimo ``paperhunter index``: dopo un ``resolve`` va rilanciato.
"""

from __future__ import annotations

import hashlib
import time
from collections import Counter, defaultdict
from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal, Optional, TypeVar

import numpy as np
from qdrant_client import QdrantClient, models

from paperhunter import runs
from paperhunter.cards import builder, view
from paperhunter.catalog.store import Catalog
from paperhunter.config import settings
from paperhunter.indexing import sparse, vector_index
from paperhunter.indexing.embedder import Embedder
from paperhunter.models import (
    Card,
    DocId,
    EvidenceRef,
    PaperHit,
    PassageHit,
    PassagePayloadV4,
    WorkId,
    parse_evidence_ref,
)

# I filtri di ``contracts.RetrievalService``, oltre a ``year``: nome → campo del payload.
_FIELDS = {"category": "category", "doc_id": "doc_id", "section_role": "section_role",
           "work_ids": "work_id"}
_PASSAGES_PER_PAPER = 5  # quanti passaggi per canale si guardano per ogni opera chiesta

_Item = TypeVar("_Item", bound=Hashable)
_Points = list[tuple[models.Record, float]]


@dataclass(frozen=True)
class Search:
    """Una ricerca di passaggi e da dove viene quello che ha trovato (``diagnostics``)."""

    query: str
    filters: Optional[Mapping[str, Any]]
    k: int
    channels: Mapping[str, Sequence[PassageHit]]  # DENSE e SPARSE, col loro rango e punteggio
    hits: Sequence[PassageHit]
    seconds: float


@contextmanager
def opened() -> Iterator[Retrieval]:
    """Il servizio sull'indice della config, che nessun altro processo può usare intanto.

    Raises:
        IndexNotReady: l'indice non c'è o non è verificato; prima di ogni chiamata a pagamento.
        RetrievalUnavailable: l'indice è guasto o lo sta usando un altro processo.
    """
    with vector_index.opened() as client, Embedder() as embedder:
        collection, _ = vector_index.require_verified(client)
        runs.record_input("index_manifest", vector_index.manifest_path(collection))
        yield Retrieval(client, collection, embedder)


class Retrieval:
    """Le ricerche su una collezione verificata. Si apre con ``opened``."""

    def __init__(self, client: QdrantClient, collection: str, embedder: Embedder) -> None:
        self._client = client
        self._collection = collection
        self._embedder = embedder

    # ------------------------------------------------------------------ #
    # Ricerca
    # ------------------------------------------------------------------ #

    def search_papers(
        self,
        queries: Sequence[str],
        filters: Optional[Mapping[str, Any]] = None,
        k: int = 40,
    ) -> list[PaperHit]:
        """Le opere che rispondono meglio all'insieme delle domande: ognuna vale, per ogni domanda,
        quanto il suo passaggio migliore."""
        where = _where(filters)
        limit = max(settings.retrieval.prefetch, _PASSAGES_PER_PAPER * k)
        queries = [_clean(query) for query in queries]
        rankings: list[list[WorkId]] = []
        best: dict[WorkId, tuple[int, str]] = {}
        for query, vector in zip(queries, self._vectors(queries)):
            chunk_of: dict[WorkId, str] = {}
            for found, _ in self._candidates(query, vector, where, limit, ["work_id", "chunk_id"]):
                chunk_of = {}
                for point, _ in found:
                    chunk_of.setdefault(point.payload["work_id"], point.payload["chunk_id"])
                if len(chunk_of) >= k:
                    break
            rankings.append(list(chunk_of))
            for place, (work_id, chunk_id) in enumerate(chunk_of.items()):
                best[work_id] = min(best.get(work_id, (place, chunk_id)), (place, chunk_id))
        return [PaperHit(work_id=work_id, rank=rank, score=score, best_chunk_id=best[work_id][1])
                for rank, (work_id, score) in enumerate(fuse(rankings)[:k], start=1)]

    def search_passages(
        self,
        query: str,
        work_ids: Optional[Sequence[WorkId]] = None,
        filters: Optional[Mapping[str, Any]] = None,
        k: int = 20,
        mmr: float = 0.7,
        max_per_paper: int = 3,
    ) -> list[PassageHit]:
        """I passaggi per una domanda, al più ``max_per_paper`` per opera.

        ``mmr``: quanto conta rispondere alla domanda rispetto a non ripetere un passaggio già
        scelto (Carbonell e Goldstein, 1998); con 1 l'ordine è quello della sola domanda. Il
        punteggio è sempre quello della domanda, quindi non sempre scende col rango.
        """
        return list(self.search(query, work_ids, filters, k, mmr, max_per_paper).hits)

    def search(
        self,
        query: str,
        work_ids: Optional[Sequence[WorkId]] = None,
        filters: Optional[Mapping[str, Any]] = None,
        k: int = 20,
        mmr: float = 0.7,
        max_per_paper: int = 3,
    ) -> Search:
        """``search_passages``, con quello che ha trovato ogni canale."""
        start = time.perf_counter()
        query = _clean(query)
        (vector,) = self._vectors([query])
        chosen: _Points = []
        channels: dict[str, _Points] = {}
        for found, channels in self._candidates(
                query, vector, _where(filters, work_ids), max(settings.retrieval.prefetch, k), True,
                vectors=[vector_index.DENSE]):
            chosen = _diverse(found, k, mmr, max_per_paper)
            if len(chosen) >= k:
                break
        if work_ids is not None:
            filters = {**(filters or {}), "work_ids": list(work_ids)}
        return Search(query, filters, k, {name: _hits(points) for name, points in channels.items()},
                      _hits(chosen), time.perf_counter() - start)

    def _vectors(self, queries: Sequence[str]) -> np.ndarray:
        """I vettori delle domande, pagati una volta sola come quelli dei passaggi."""
        if not queries or not all(query.strip() for query in queries):
            raise ValueError("domanda vuota")
        shas = [hashlib.sha256(query.encode()).hexdigest() for query in queries]
        self._embedder.pay(dict(zip(shas, queries)),
                           {sha: f"domanda «{query[:80]}»" for sha, query in zip(shas, queries)})
        return self._embedder.vectors(shas)

    def _candidates(self, query: str, vector: np.ndarray, where: Optional[models.Filter],
                    limit: int, payload: bool | list[str], vectors: bool | list[str] = False,
                    ) -> Iterator[tuple[_Points, dict[str, _Points]]]:
        """``_search``, ogni volta con più candidati finché ce ne sono: un'opera di molti passaggi
        può occupare da sola tutti i posti e nascondere le altre."""
        while True:
            found, channels = self._search(query, vector, where, limit, payload, vectors)
            yield found, channels
            if all(len(points) < limit for points in channels.values()):
                return
            limit *= 4

    def _search(self, query: str, vector: np.ndarray, where: Optional[models.Filter], limit: int,
                payload: bool | list[str], vectors: bool | list[str] = False,
                ) -> tuple[_Points, dict[str, _Points]]:
        """I passaggi trovati, dal migliore, e quelli di ogni canale; ognuno col suo punteggio."""
        channels = {
            using: [(point.id, point.score) for point in self._client.query_points(
                self._collection, query=what, using=using, query_filter=where, limit=limit,
                with_payload=False).points]
            for using, what in ((vector_index.DENSE, vector.tolist()),
                                (vector_index.SPARSE, sparse.encode_query(query)))}
        found = fuse([known for known, _ in ranking] for ranking in channels.values())
        points = {point.id: point for point in self._client.retrieve(
            self._collection, [known for known, _ in found], with_payload=payload,
            with_vectors=vectors)}
        return ([(points[known], score) for known, score in found],
                {using: [(points[known], score) for known, score in ranking]
                 for using, ranking in channels.items()})

    # ------------------------------------------------------------------ #
    # Lettura
    # ------------------------------------------------------------------ #

    def fetch_passages(
        self,
        chunk_ids: Optional[Sequence[str]] = None,
        sids: Optional[Sequence[EvidenceRef]] = None,
        work_ids: Optional[Sequence[WorkId]] = None,
        doc_ids: Optional[Sequence[DocId]] = None,
    ) -> list[PassageHit]:
        """I passaggi chiesti in uno dei quattro modi, nell'ordine dei documenti. Uno che non c'è
        manca dalla lista."""
        wanted: list[models.Condition] = []
        if chunk_ids:
            wanted.append(models.HasIdCondition(has_id=[int(known, 16) for known in chunk_ids]))
        if work_ids:
            wanted.append(_any("work_id", work_ids))
        if doc_ids:
            wanted.append(_any("doc_id", doc_ids))
        found = self._read(models.Filter(should=wanted)) if wanted else []
        if refs := set(map(parse_evidence_ref, sids or ())):
            # Un filtro per documento costerebbe un giro dell'indice ognuno: uno, e poi si scarta.
            docs, names = (sorted(set(some)) for some in zip(*refs))
            found += (passage for passage in self._read(models.Filter(
                must=[_any("doc_id", docs), _any("sids", names)]))
                if any((passage.doc_id, sid) in refs for sid in passage.sids))
        return _in_order(found)

    def _read(self, where: models.Filter) -> list[PassagePayloadV4]:
        return [PassagePayloadV4.from_dict(point.payload) for batch in vector_index.scroll(
            self._client, self._collection, scroll_filter=where) for point in batch]

    def get_cards(self, work_ids: Sequence[WorkId],
                  mode: Literal["compact", "full"] = "compact") -> list[Card]:
        """Le schede di queste opere, nell'ordine; non stanno nell'indice ma in ``cards.dir``.

        Raises:
            InfraError: a un'opera manca una scheda valida.
        """
        with Catalog(settings.catalog.path) as catalog:
            cards = builder.of_works(catalog, work_ids)
        return [view.compact(card) for card in cards] if mode == "compact" else cards


# ============================================================================
# Ranghi
# ============================================================================

def _clean(query: str) -> str:
    """Un surrogato solitario (JSON di un modello, riga di comando) non si può codificare."""
    return query.encode("utf-8", "replace").decode("utf-8")


def _hits(points: _Points) -> list[PassageHit]:
    return [PassageHit(passage=PassagePayloadV4.from_dict(point.payload), rank=rank, score=score)
            for rank, (point, score) in enumerate(points, start=1)]


def _in_order(found: Iterable[PassagePayloadV4]) -> list[PassageHit]:
    """Passaggi letti, non cercati: ognuno una volta, nell'ordine dei documenti."""
    once = {passage.chunk_id: passage for passage in found}
    return [PassageHit(passage=passage, rank=rank, score=1.0) for rank, passage in enumerate(sorted(
        once.values(), key=lambda passage: (passage.doc_id, passage.order)), start=1)]


def fuse(rankings: Iterable[Sequence[_Item]]) -> list[tuple[_Item, float]]:
    """Reciprocal rank fusion: a ogni cosa 1 / (k + rango) per ogni lista in cui compare. A parità
    viene prima chi si è visto prima."""
    scores: dict[_Item, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1 / (settings.retrieval.rrf_k + rank)
    return sorted(scores.items(), key=lambda pair: -pair[1])


def _diverse(found: _Points, k: int, mmr: float, max_per_paper: int) -> _Points:
    """Ne sceglie ``k`` uno alla volta: ogni volta il migliore tra quanto risponde alla domanda, da
    0 a 1, e quanto somiglia (coseno) al più simile dei già scelti."""
    if not found:
        return []
    vectors = np.array([point.vector[vector_index.DENSE] for point, _ in found])
    relevance = np.array([score for _, score in found]) / found[0][1]
    likeness = np.zeros(len(found))
    chosen: _Points = []
    taken: Counter[WorkId] = Counter()
    left = list(range(len(found)))
    while left and len(chosen) < k:
        best = max(left, key=lambda place: mmr * relevance[place] - (1 - mmr) * likeness[place])
        left.remove(best)
        work_id = found[best][0].payload["work_id"]
        if taken[work_id] < max_per_paper:
            taken[work_id] += 1
            chosen.append(found[best])
            likeness = np.maximum(likeness, vectors @ vectors[best])
    return chosen


# ============================================================================
# Filtri
# ============================================================================

def _where(filters: Optional[Mapping[str, Any]],
           work_ids: Optional[Sequence[WorkId]] = None) -> Optional[models.Filter]:
    """Le condizioni valgono tutte insieme; un filtro sconosciuto è un errore, non si ignora."""
    must = [] if work_ids is None else [_any("work_id", work_ids)]
    for name, value in (filters or {}).items():
        if name == "year":
            low, high = value
            must.append(models.FieldCondition(key="year", range=models.Range(gte=low, lte=high)))
        elif name in _FIELDS:
            must.append(_any(_FIELDS[name], value))
        else:
            raise ValueError(f"filtro sconosciuto: {name!r}")
    return models.Filter(must=must) if must else None


def _any(field: str, values: str | Sequence[str]) -> models.FieldCondition:
    """Il campo, o uno dei suoi elementi se è una lista, è uno di ``values``."""
    return models.FieldCondition(key=field, match=models.MatchAny(
        any=[values] if isinstance(values, str) else list(values)))
