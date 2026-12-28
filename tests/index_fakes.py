"""Un indice dei passaggi vero e verificato, col suo catalogo, senza passare dall'ingest; e dei
paper già ingeriti, per le schede.

I vettori densi li sceglie il test e nessuno li paga; quelli non scelti sono casuali, cioè trovano
a caso.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from paperhunter import config as cfg
from paperhunter.catalog import documents
from paperhunter.catalog.store import Catalog
from paperhunter.indexing import vector_index
from paperhunter.indexing.embedder import Embedder
from paperhunter.ingestion import passages as passage_files
from paperhunter.models import PassagePayloadV4

# Una scheda buona di ogni paper di ``ingested``, com'è scritta dal modello.
CARD = json.dumps({
    "scope": {"value": "core", "reason": "A defense of LLMs."},
    "contribution_types": ["defense"],
    "problem": "Models read hostile prompts.", "method": "The authors filter prompts.",
    "own_contributions": [{"text": "A filter of prompts.", "kind": "defense", "name": None,
                           "evidence": ["s1"]}],
    "own_results": [], "no_results_reason": "The paper reports no measured results.",
    "limitations": [], "conditions": [], "artifacts": [], "reported_works": [], "setup": None,
    "future_work": [], "novelty_claims": []})


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def passage(paper: str, order: int = 0, text: str = "", **payload: Any) -> PassagePayloadV4:
    """Il passaggio ``order`` di un paper, di una frase sola: ``s<order + 1>``."""
    text = text or f"Evidence {order} on prompt injection from {paper}."
    return PassagePayloadV4.from_dict({
        "schema": "passage/1", "chunk_id": sha(f"{paper}/{order}")[:16], "doc_id": sha(paper),
        "work_id": f"doc:{sha(paper)[:16]}", "section_path": ["Method"], "section_role": "method",
        "sids": [f"s{order + 1}"], "text": text, "sent_spans": [{"start": 0, "end": len(text)}],
        "order": order, "embed_sha": sha(text)} | payload)


def two_papers() -> list[PassagePayloadV4]:
    return [passage(paper, order) for paper in ("Alpha", "Beta") for order in range(2)]


def build(monkeypatch, folder: Path, passages: Sequence[PassagePayloadV4],
          vectors: Mapping[str, Sequence[float]] = {}, dimension: int = 8) -> None:
    """Indice, vettori e catalogo in ``folder``. ``vectors``: testo → vettore, anche di una domanda,
    che allora non si paga."""
    monkeypatch.setattr(cfg.settings.qdrant, "embedding_dimension", dimension)
    monkeypatch.setattr(cfg.settings.index, "dir", str(folder / "index"))
    monkeypatch.setattr(cfg.settings.index, "vectors_path", str(folder / "vectors.sqlite"))
    monkeypatch.setattr(cfg.settings.catalog, "path", str(folder / "catalog.sqlite"))
    folder.mkdir(parents=True, exist_ok=True)
    with Catalog(folder / "catalog.sqlite", create=True) as catalog:
        for doc_id in dict.fromkeys(found.doc_id for found in passages):
            catalog.add_document(doc_id, files=[f"{doc_id[:8]}.pdf"], title=f"Paper {doc_id[:8]}",
                                 category="Attacks", source="test")
    texts = dict.fromkeys(found.text for found in passages) | vectors
    with vector_index.opened() as client, Embedder() as embedder:
        for text, vector in texts.items():
            if vector is None:
                vector = np.random.default_rng(int(sha(text)[:8], 16)).normal(size=dimension)
            embedder._sql("INSERT INTO vectors VALUES (?, ?, ?, ?)", sha(text), embedder.model,
                          dimension, np.array(vector, "<f4").tobytes())
        vector_index.build(client, embedder,
                           [vector_index.Entry(found.to_dict(), found.text) for found in passages])


def ingested(monkeypatch, folder: Path, papers: int) -> None:
    """Tanti paper già passati dall'ingest, nel catalogo di ``folder`` (che può già esserci)."""
    monkeypatch.setattr(cfg.settings.catalog, "path", str(folder / "catalog.sqlite"))
    monkeypatch.setattr(cfg.settings.passages, "dir", str(folder / "passages"))
    monkeypatch.setattr(cfg.settings.cards, "dir", str(folder / "cards"))
    folder.mkdir(parents=True, exist_ok=True)
    with Catalog(folder / "catalog.sqlite", create=True) as catalog:
        for number in range(papers):
            found = passage(f"Ingested {number}", text="We propose a filter of prompts.")
            catalog.add_document(found.doc_id, files=[f"ingested {number}.pdf"],
                                 title=f"Paper {number}", category="Attacks", source="test")
            documents.record(catalog, found.doc_id, "grobid", output="{}")
            documents.record(catalog, found.doc_id, "passages",
                             output=passage_files.save(found.doc_id, [found]))
            documents.finish(catalog, found.doc_id)
