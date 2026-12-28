"""I TEI di GROBID su disco: ``<ingestion.tei_dir>/<doc_id>.tei.xml.gz``.

GROBID è il passo più lento dell'ingest e il suo risultato dipende solo dal PDF, dalla versione e
dai parametri, che lui stesso scrive nel TEI: finché sono quelli voluti, il file salvato vale quanto
una richiesta nuova. Per rifare un documento con GROBID basta cancellare il suo file.
"""

from __future__ import annotations

import gzip
import hashlib
import re
import zlib
from pathlib import Path
from typing import Optional

from paperhunter.catalog.store import Catalog
from paperhunter.config import settings
from paperhunter.models import DocId
from paperhunter.utils.files import write_atomic

PARAMETERS: tuple[tuple[str, str], ...] = (
    ("segmentSentences", "1"),
    ("includeRawCitations", "1"),
    # Il consolidamento interroga CrossRef: lento, e il risultato cambierebbe col suo stato.
    ("consolidateHeader", "0"),
    ("consolidateCitations", "0"),
    *(("teiCoordinates", tag) for tag in ("s", "head", "ref", "biblStruct", "figure")),
)
"""I parametri di ``processFulltextDocument``: il parser conta su di loro."""

# Gli stessi, come GROBID 0.8.2 li scrive in <label type="parameters">.
_WRITTEN = ("sentenceSegmentation=true", "includeRawCitations=true", "consolidateHeader=0",
            "consolidateCitations=0",
            "generateTeiCoordinates=[s, head, ref, biblStruct, figure]")
_VERSION = re.compile(rb'<application\b[^>]*\bversion="([^"]+)"[^>]*\bident="GROBID"')
_LABEL = re.compile(rb'<label type="parameters">([^<]*)</label>')


def path_of(doc_id: DocId) -> Path:
    """Dove sta il TEI di un documento."""
    return Path(settings.ingestion.tei_dir) / f"{doc_id}.tei.xml.gz"


def fingerprint(tei: bytes) -> str:
    """L'impronta di un TEI: del contenuto, non del file compresso."""
    return hashlib.sha256(tei).hexdigest()


def read(doc_id: DocId) -> Optional[bytes]:
    """Il TEI salvato, None se non c'è o il file è rovinato."""
    try:
        return gzip.decompress(path_of(doc_id).read_bytes())
    except (OSError, EOFError, zlib.error):
        return None


def save(doc_id: DocId, tei: bytes) -> None:
    """Salva il TEI di un documento al posto di quello di prima."""
    write_atomic(path_of(doc_id), gzip.compress(tei, mtime=0))


def version_of(tei: bytes) -> Optional[str]:
    """La versione di GROBID scritta nel TEI, None se il TEI non viene dai ``PARAMETERS``."""
    version, label = _VERSION.search(tei), _LABEL.search(tei)
    if version is None or label is None:
        return None
    written = label[1].decode("utf-8", "replace")
    return version[1].decode("utf-8", "replace") if all(p in written for p in _WRITTEN) else None


def usable(doc_id: DocId, version: Optional[str], sha256: Optional[str] = None) -> Optional[bytes]:
    """Il TEI salvato, se è di questa ``version`` di GROBID (None: qualunque), coi parametri di
    adesso e, quando si sa, con l'impronta ``sha256``."""
    tei = read(doc_id)
    if tei is None or sha256 not in (None, fingerprint(tei)):
        return None
    found = version_of(tei)
    return tei if found is not None and version in (None, found) else None


def verify(catalog: Catalog) -> list[str]:
    """I documenti il cui TEI salvato non è quello da cui viene il loro testo."""
    problems = []
    for row in catalog._query(
            "SELECT doc_id, tei_sha256 FROM documents JOIN doc_stages USING (doc_id) "
            "WHERE stage = 'grobid' AND outcome = 'ok' AND status <> 'excluded' ORDER BY doc_id"):
        tei = read(row["doc_id"])
        if tei is None or fingerprint(tei) != row["tei_sha256"]:
            problems.append(f"documento {row['doc_id'][:16]}: TEI "
                            f"{'mancante o illeggibile' if tei is None else 'cambiato'}")
    return problems
