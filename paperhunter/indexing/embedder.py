"""I vettori densi dei testi da indicizzare: ciascuno si paga una volta e resta su disco.

La chiave è il testo che il modello vede, con lo slug e la dimensione: cambiato uno dei tre, il
vettore è un altro. Si scrive a ogni richiesta, così un comando fermato riparte da lì.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from typing import Any, Optional

import numpy as np

from paperhunter.config import settings
from paperhunter.errors import DataError, EmbeddingError, InfraError
from paperhunter.llm.client import BadResponse
from paperhunter.models import PassagePayloadV4
from paperhunter.utils.llm_factory import get_embedding_model

HEADER_V = "title-section/1"


def embedded_text(title: Optional[str], passage: PassagePayloadV4) -> str:
    """Un passaggio come lo vede il modello: preceduto dal titolo del lavoro e della sezione, che
    dicono di che si parla quando il passaggio da solo non lo dice."""
    header = [line for line in (title, " > ".join(passage.section_path)) if line]
    return "\n".join([*header, "", passage.text] if header else [passage.text])


class Embedder:
    """I vettori per il modello della config. Si usa come context manager."""

    def __init__(self) -> None:
        self.model = settings.embedding.model
        self.dimension = settings.qdrant.embedding_dimension
        self.path = Path(settings.index.vectors_path)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(self.path)
        except (OSError, sqlite3.Error) as exc:
            raise InfraError(f"vettori {self.path}: {exc}") from exc
        self._sql("CREATE TABLE IF NOT EXISTS vectors (sha256 TEXT, model TEXT, dimension INTEGER,"
                  " vector BLOB NOT NULL, PRIMARY KEY (sha256, model, dimension)) WITHOUT ROWID")

    def __enter__(self) -> Embedder:
        return self

    def __exit__(self, *_: object) -> None:
        self._db.close()

    def missing(self, shas: Iterable[str]) -> list[str]:
        """Quelli ancora da pagare, senza ripetizioni."""
        return [sha for sha in dict.fromkeys(shas) if not self._sql(
            "SELECT 1 FROM vectors WHERE sha256 = ? AND model = ? AND dimension = ?",
            sha, self.model, self.dimension)]

    def pay(self, texts: Mapping[str, str], names: Mapping[str, str]) -> None:
        """Chiede al modello i vettori che mancano. ``texts``: sha256 → testo; ``names``: sha256 →
        di chi è, per dire su quale ci si è fermati."""
        missing = self.missing(texts)
        if not missing:
            return
        left = iter(missing)
        model = get_embedding_model()
        while batch := list(islice(left, getattr(model, "embed_batch_size", 100))):
            self._ask(model, texts, names, batch)

    def _ask(self, model: Any, texts: Mapping[str, str], names: Mapping[str, str],
             batch: Sequence[str]) -> None:
        """Una richiesta. Se è il contenuto a non andare, i testi si chiedono uno alla volta: uno
        che il modello non accetta non deve far ripagare gli altri."""
        try:
            with self._writing():  # prima di spendere: se non si può scrivere ci si ferma qui
                vectors = model.get_text_embedding_batch([texts[sha] for sha in batch])
                self._db.executemany("INSERT INTO vectors VALUES (?, ?, ?, ?)", [
                    (sha, self.model, self.dimension, np.asarray(vector, dtype="<f4").tobytes())
                    for sha, vector in zip(batch, vectors, strict=True)])
        except EmbeddingError as exc:
            why = exc.__cause__
            if not isinstance(why, BadResponse) and (
                    getattr(why, "status_code", None) not in (400, 413, 422)):
                raise
            if len(batch) == 1:
                raise EmbeddingError(f"{names[batch[0]]}: {exc}") from exc
            for sha in batch:
                self._ask(model, texts, names, [sha])

    def vectors(self, shas: Collection[str]) -> np.ndarray:
        """I vettori, di lunghezza uno, nell'ordine chiesto.

        Uno mancante, nullo o guasto è un ``DataError``: nell'indice sarebbe un passaggio che non si
        trova mai.
        """
        rows = np.empty((len(shas), self.dimension), dtype="<f4")
        for position, sha in enumerate(shas):
            found = self._sql("SELECT vector FROM vectors WHERE sha256 = ? AND model = ? AND "
                              "dimension = ?", sha, self.model, self.dimension)
            blob = found[0][0] if found else b""
            vector = np.frombuffer(blob, dtype="<f4") if len(blob) == 4 * self.dimension else (
                np.zeros(1))
            norm = np.linalg.norm(vector)
            if not np.isfinite(norm) or not norm:
                raise DataError(f"vettori {self.path}: {sha[:16]} è nullo o guasto (togli la riga "
                                "dalla tabella «vectors» e rilancia)")
            rows[position] = vector / norm
        return rows

    @contextmanager
    def _writing(self) -> Iterator[None]:
        try:
            with self._db:
                self._db.execute("BEGIN IMMEDIATE")
                yield
        except sqlite3.Error as exc:
            raise InfraError(f"vettori {self.path}: {exc}") from exc

    def _sql(self, statement: str, *values: Any) -> list[tuple]:
        try:
            with self._db:
                return self._db.execute(statement, values).fetchall()
        except sqlite3.Error as exc:
            raise InfraError(f"vettori {self.path}: {exc}") from exc
