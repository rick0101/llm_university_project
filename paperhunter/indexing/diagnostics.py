"""Le ricerche di un run in ``output/runs/<id>/probes.jsonl``: una riga ``probe/1`` per domanda e
una per il contesto di ogni sezione. ``append`` aggiunge una riga anche agli altri file del run.

La forma è quella che legge l'harness di valutazione, un programma a parte: con gli stessi numeri si
confrontano un run e l'indice. Fuori da un run non si scrive nulla.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import uuid
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, Optional

from paperhunter import runs
from paperhunter.indexing import retrieval_service, vector_index
from paperhunter.indexing.retrieval_service import Search
from paperhunter.models import PassageHit, SectionRole

logger = logging.getLogger(__name__)

PROBES_NAME = "probes.jsonl"
# I ruoli che distingue ``probe/1``; ogni altro è "other".
_ROLES = {SectionRole.ABSTRACT: "abstract", SectionRole.METHOD: "methods",
          SectionRole.EXPERIMENTS: "results", SectionRole.RESULTS: "results"}


def record_search(section: str, found: Search) -> None:
    """Una domanda per una sezione."""
    append(PROBES_NAME, search_row("section", section, found))


def record_context(section: str, queries: Sequence[str], k: int, hits: Sequence[PassageHit],
                   seconds: float) -> None:
    """I passaggi scelti per la sezione dopo tutte le sue domande."""
    append(PROBES_NAME, _row(
        "context", section, "\n".join(queries), k,
        {vector_index.DENSE: None, vector_index.SPARSE: None}, hits, None, seconds))


def search_row(kind: str, section: Optional[str], found: Search) -> dict[str, Any]:
    """Una domanda, coi due canali e i passaggi restituiti; il ``run_id`` lo mette chi scrive."""
    return _row(kind, section, found.query, found.k,
                {name: _rows(hits) for name, hits in found.channels.items()}, found.hits,
                found.filters, found.seconds)


def _row(kind: str, section: Optional[str], query: str, k: int, channels: Mapping[str, Any],
         hits: Sequence[PassageHit], filters: Optional[Mapping[str, Any]],
         seconds: float) -> dict[str, Any]:
    return {
        "schema": "probe/1", "query_id": uuid.uuid4().hex, "kind": kind,
        "section": section, "query": query, "k": k, "channels": channels, "fused": _rows(hits),
        "fallback": None, "filters": filters, "latency_ms": round(seconds * 1000, 3),
        "relevant": None, "tool_sha256": _TOOL_SHA256}


def append(name: str, row: Mapping[str, Any]) -> None:
    """Una riga in fondo a un file del run, se c'è un run."""
    run = runs.current()
    if run is None:
        return
    path = run.run_dir / name
    size = path.stat().st_size if path.exists() else 0
    line = json.dumps({**row, "run_id": run.run_id}, ensure_ascii=False) + "\n"
    try:
        with open(path, "ab+") as file:
            if size:
                file.seek(-1, os.SEEK_END)
                if file.read(1) != b"\n":  # il processo di prima è morto mentre scriveva
                    line = "\n" + line
            file.write(line.encode("utf-8", errors="backslashreplace"))
    except OSError as exc:  # è solo diagnostica: la scrittura del survey continua
        logger.warning("Riga non registrata in %s: %s", name, exc)
        with suppress(OSError):  # una riga a metà renderebbe illeggibile tutto il file
            os.truncate(path, size)


def _rows(hits: Sequence[PassageHit]) -> list[dict[str, Any]]:
    collection = vector_index.collection_name()
    return [{"rank": hit.rank, "chunk_id": hit.passage.chunk_id, "doc": hit.passage.doc_id,
             "score": hit.score, "arxiv": None,
             "section_role": role_of(hit.passage.section_role),
             "collection": collection} for hit in hits]


def role_of(role: SectionRole) -> str:
    """Il ruolo di una sezione come lo dicono ``probe/1`` e ``inventory/1``."""
    return _ROLES.get(role, "other")


_TOOL_SHA256 = hashlib.sha256(Path(retrieval_service.__file__).read_bytes()).hexdigest()
