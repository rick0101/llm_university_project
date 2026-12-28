"""DBLP dal suo dump: un indice SQLite, costruito una volta e poi solo letto.

Il dump (``dblp.xml.gz`` col suo ``dblp.dtd``) si scarica a mano da https://dblp.org/xml/; poi::

    python -m paperhunter.resolve.sources.dblp_dump dblp.xml.gz dblp.dtd

scrive ``resolve.dblp_index`` (circa 3 GB, più 1–2 di appoggio in ``TMPDIR``). Restano fuori le
persone e i lavori ritirati. Si cerca per chiave, DOI, id arXiv e titolo: ogni nome con cui si può
cercare un record sta nella tabella ``names`` come impronta a 64 bit.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import os
import re
import sqlite3
import sys
import zlib
from collections.abc import Iterator
from contextlib import closing
from difflib import SequenceMatcher
from pathlib import Path
from typing import BinaryIO, Optional
from urllib.parse import unquote

from lxml import etree

from paperhunter.config import settings
from paperhunter.errors import DataError, IndexNotReady, InfraError, PaperHunterError
from paperhunter.resolve.records import Record, identifier, title_form
from paperhunter.resolve.sources.dblp_bibtex import Fields, compose, first
from paperhunter.utils.logging_setup import get_logger

logger = get_logger(__name__)

SOURCE = "dblp"
_CORR = "CoRR"  # la rivista sotto cui DBLP mette arXiv

_KINDS = ("article", "inproceedings", "proceedings", "book", "incollection", "phdthesis",
          "mastersthesis", "data")
_FIELDS = ("author", "editor", "title", "booktitle", "journal", "series", "volume", "number",
           "pages", "publisher", "school", "year", "ee", "crossref")

# ============================================================================
# Costruzione
# ============================================================================

_FORMAT = 1  # da alzare quando cambia ciò che l'indice contiene
_CACHE_KB = 64 * 1024
_BLOCK = 1 << 20

# Più valori di uno stesso campo stanno in una colonna, uno per riga.
_SCHEMA = f"""
CREATE TABLE dump (release TEXT NOT NULL);
CREATE TABLE records (
    id INTEGER PRIMARY KEY, key TEXT NOT NULL, kind TEXT NOT NULL, publtype TEXT,
    {", ".join(f'"{name}" TEXT' for name in _FIELDS)}
);
CREATE TABLE names (hash INTEGER, record INTEGER, PRIMARY KEY (hash, record)) WITHOUT ROWID;
CREATE TEMP TABLE unsorted (hash INTEGER, record INTEGER);
"""


def build_index(dump: str | Path, dtd: str | Path, index: str | Path) -> str:
    """Costruisce l'indice e rende la release: data dell'ultima modifica nel dump e sha256 del file.

    L'indice di prima resta al suo posto finché il nuovo non è completo. Lo stesso dump dà lo stesso
    file, byte per byte.
    """
    index = Path(index)
    partial = index.with_name(index.name + ".partial")
    try:
        index.parent.mkdir(parents=True, exist_ok=True)
        partial.unlink(missing_ok=True)
        with closing(sqlite3.connect(partial, isolation_level=None)) as db:
            release = _fill(db, Path(dump), Path(dtd).read_bytes())
        os.replace(partial, index)
    except (OSError, EOFError, zlib.error, etree.XMLSyntaxError) as exc:
        raise DataError(f"dump di DBLP non utilizzabile ({dump}, {dtd}): {exc}") from exc
    except sqlite3.Error as exc:
        raise InfraError(f"indice di DBLP non scritto ({partial}): {exc}") from exc
    finally:
        partial.unlink(missing_ok=True)
    return release


def _fill(db: sqlite3.Connection, dump: Path, dtd: bytes) -> str:
    # Un guasto butta via tutto il file: il journal non serve.
    db.executescript(f"PRAGMA journal_mode = OFF; PRAGMA synchronous = OFF; "
                     f"PRAGMA cache_size = -{_CACHE_KB}; PRAGMA user_version = {_FORMAT};")
    db.executescript(_SCHEMA)
    db.execute("BEGIN")
    insert = f"INSERT INTO records VALUES ({', '.join('?' * (4 + len(_FIELDS)))})"
    count, modified = 0, ""
    with open(dump, "rb") as file:
        hashed = _Hashed(file)
        for block in _elements(hashed, dtd):
            records, names = [], []
            for element in block:
                modified = max(modified, element.get("mdate", ""))
                publtype = element.get("publtype", "")
                if element.tag == "www" or "withdrawn" in publtype:
                    continue
                count += 1
                key, fields = element.get("key"), _read(element)
                records.append((count, key, element.tag, publtype,
                                *("\n".join(fields.get(name, ())) or None for name in _FIELDS)))
                names += ((_hash(name), count) for name in _names(key, fields))
            db.executemany(insert, records)
            db.executemany("INSERT INTO unsorted VALUES (?, ?)", names)
            if (count - len(records)) // 1_000_000 < count // 1_000_000:
                logger.info("DBLP: %d record letti", count)
    if not modified or not count:
        raise DataError(f"{dump}: non è il dump di DBLP (nessun record)")
    db.execute("INSERT INTO names SELECT hash, record FROM unsorted ORDER BY hash, record")
    release = f"{modified}+{hashed.sha256.hexdigest()[:12]}"
    db.execute("INSERT INTO dump VALUES (?)", (release,))
    db.execute("COMMIT")
    return release


class _Hashed:
    """Un file, con lo sha256 di ciò che se ne legge."""

    def __init__(self, file: BinaryIO) -> None:
        self.file, self.sha256 = file, hashlib.sha256()

    def read(self, size: int = -1) -> bytes:
        block = self.file.read(size)
        self.sha256.update(block)
        return block


class _Dtd(etree.Resolver):
    """Il DTD, con le entità dei caratteri accentati, è quello dato: mai dalla rete."""

    def __init__(self, dtd: bytes) -> None:
        super().__init__()
        self.dtd = dtd

    def resolve(self, system_url, public_id, context):  # noqa: ANN001, ANN201
        return self.resolve_string(self.dtd, context)


def _elements(dump: _Hashed, dtd: bytes) -> Iterator[list[etree._Element]]:
    """Gli elementi del dump a blocchi. Un blocco già letto si toglie dall'albero, che altrimenti
    crescerebbe quanto il dump."""
    parser = etree.XMLPullParser(events=("end",), tag=(*_KINDS, "www"), load_dtd=True,
                                 no_network=True, huge_tree=True)
    parser.resolvers.add(_Dtd(dtd))
    with gzip.GzipFile(fileobj=dump, mode="rb") as xml:
        while text := xml.read(_BLOCK):
            parser.feed(text)
            block = [element for _, element in parser.read_events()]
            if block:
                yield block
                del block[-1].getparent()[:-1]  # l'ultimo figlio può essere ancora aperto
    parser.close()


def _read(element: etree._Element) -> dict[str, list[str]]:
    """I campi di un record; nei titoli restano solo i caratteri, senza ``<i>``, ``<sub>``..."""
    fields: dict[str, list[str]] = {}
    for child in element:
        if child.tag in _FIELDS:
            text = "".join(child.itertext()) if len(child) else child.text or ""
            fields.setdefault(child.tag, []).append(" ".join(text.split()))
    return fields


# ============================================================================
# Nomi con cui si cerca un record
# ============================================================================

_DOI_URL = re.compile(r"https?://(?:dx\.)?doi\.org/(.+)")
_ARXIV_URL = re.compile(r"https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/(.+?)(?:\.pdf)?")

# Quanto devono somigliarsi due titoli (``SequenceMatcher``) per essere quasi uguali: meno di quanto
# serva a dirli lo stesso, che lo decide chi cerca.
_ALIKE = 0.9


def _hash(name: str) -> int:
    return int.from_bytes(hashlib.blake2b(name.encode(), digest_size=8).digest(), "big",
                          signed=True)


def _names(key: str, fields: Fields) -> Iterator[str]:
    yield f"key:{key}"
    yield from _identifiers(fields)
    form = title_form(first(fields, "title"))
    yield from _halves(form, len(form) // 2)


def _halves(form: str, half: int) -> tuple[str, ...]:
    """I primi e gli ultimi ``half`` caratteri di un titolo. Un refuso ne guasta una metà sola:
    l'altra basta a ritrovarlo."""
    return (f"head:{form[:half]}", f"tail:{form[-half:]}") if half else ()


def _identifiers(fields: Fields) -> list[str]:
    """``doi:`` e ``arxiv:`` di un record. Anche un lavoro di conferenza può avere un id arXiv."""
    found = []
    for url in fields.get("ee", ()):
        if match := _DOI_URL.fullmatch(url):
            found.append(identifier("doi", unquote(match[1])))
        elif match := _ARXIV_URL.fullmatch(url):
            found.append(identifier("arxiv", match[1]))
    if first(fields, "journal") == _CORR:  # «abs/1706.03762», o «cs.CL/0205028»
        found.append(identifier("arxiv", first(fields, "volume").removeprefix("abs/")))
    return list(dict.fromkeys(name for name in found if name))


# ============================================================================
# Lettura
# ============================================================================

class DblpIndex:
    """L'indice, in sola lettura. Si usa come context manager o si chiude con ``close``.

    Con ``resolve.dblp_index`` vuoto non ha niente: DBLP è solo di informatica, e per un altro tema
    bastano Crossref e arXiv. Un indice che manca, invece, è un errore: chi scrive di informatica
    perderebbe le versioni pubblicate, senza saperlo.
    """

    def __init__(self, path: Optional[str | Path] = None) -> None:
        self.path = Path(path or settings.resolve.dblp_index)
        if not (path or settings.resolve.dblp_index):
            self._db, self.release = sqlite3.connect(":memory:"), "not-used"
            self._db.row_factory = sqlite3.Row
            self._db.executescript(_SCHEMA)
            return
        try:
            self._db = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro&immutable=1",
                                       uri=True)
            self._db.row_factory = sqlite3.Row
            (found,) = self._db.execute("PRAGMA user_version").fetchone()
            if found != _FORMAT:
                raise sqlite3.DatabaseError(f"formato {found}, atteso {_FORMAT}")
            (self.release,) = self._db.execute("SELECT release FROM dump").fetchone()
        except sqlite3.Error as exc:
            raise IndexNotReady(
                f"Indice di DBLP assente o non valido: {self.path} ({exc}). Lo costruisce «python "
                "-m paperhunter.resolve.sources.dblp_dump dblp.xml.gz dblp.dtd», coi due file di "
                "https://dblp.org/xml/. Se il tema non è di informatica se ne può fare a meno, con "
                "«resolve: {dblp_index: \"\"}» nella config del corpus"
            ) from exc

    def __enter__(self) -> DblpIndex:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._db.close()

    def get(self, key: str) -> Optional[Record]:
        """Il record di una chiave (``conf/naacl/DevlinCLT19``)."""
        return next(iter(self._records(f"key:{key}")), None)

    def by_doi(self, doi: str) -> list[Record]:
        """I record con questo DOI, scritto in qualunque modo."""
        name = identifier("doi", doi)
        return self._records(name) if name else []

    def by_arxiv(self, arxiv_id: str) -> list[Record]:
        """I record con questo id arXiv: quello di CoRR, e quello di una conferenza se DBLP rimanda
        ad arXiv anche da lì."""
        name = identifier("arxiv", arxiv_id)
        return self._records(name) if name else []

    def by_title(self, title: str) -> list[Record]:
        """I record con lo stesso titolo o quasi (``title_form``), dal più simile.

        Con un errore solo un titolo si ritrova (se ha almeno dieci lettere); con uno per metà no.
        """
        form = title_form(title)
        shortest, longest = _ALIKE / (2 - _ALIKE), (2 - _ALIKE) / _ALIKE
        halves = range(int(len(form) * shortest) // 2, int(len(form) * longest) // 2 + 1)
        found = []
        for row in self._rows(*{name for half in halves for name in _halves(form, half)}):
            similarity = _similarity(form, title_form(row["title"]))
            if similarity >= _ALIKE:
                found.append((-similarity, row["id"], row))
        return [self._record(row) for _, _, row in sorted(found, key=lambda item: item[:2])]

    def _rows(self, *names: str) -> list[sqlite3.Row]:
        marks = ", ".join("?" * len(names))
        try:
            return self._db.execute(
                "SELECT * FROM records WHERE id IN (SELECT record FROM names WHERE hash IN "
                f"({marks})) ORDER BY id", [_hash(name) for name in names]).fetchall()
        except sqlite3.Error as exc:
            raise IndexNotReady(f"Indice di DBLP {self.path}: {exc}") from exc

    def _records(self, name: str) -> list[Record]:
        return [self._record(row) for row in self._rows(name)]

    def _book(self, fields: Fields) -> dict[str, list[str]]:
        """I campi del volume di cui un lavoro fa parte."""
        keys = fields.get("crossref")
        rows = self._rows(f"key:{keys[0]}") if keys else []
        return _fields(rows[0]) if rows else {}

    def _record(self, row: sqlite3.Row) -> Record:
        fields = _fields(row)
        found = _identifiers(fields)
        doi = next((name[4:] for name in found if name.startswith("doi:")), None)
        arxiv_id = next((name[6:] for name in found if name.startswith("arxiv:")), None)
        if doi is None and arxiv_id:
            doi = f"10.48550/arxiv.{arxiv_id}"
        return Record(
            source=SOURCE,
            release=self.release,
            key=row["key"],
            title=first(fields, "title").rstrip("."),
            authors=tuple(fields.get("author", ())),
            year=_year(fields),
            venue=first(fields, "journal") or first(fields, "booktitle") or None,
            kind=_kind(row),
            doi=doi,
            arxiv_id=arxiv_id,
            bibtex=compose(row["kind"], row["key"], fields, self._book(fields), doi=doi,
                           eprint=arxiv_id if first(fields, "journal") == _CORR else None),
        )


def _fields(row: sqlite3.Row) -> dict[str, list[str]]:
    """I campi di un record, coi nomi senza il numero degli omonimi (``Wei Li 0001``)."""
    fields = {name: row[name].split("\n") for name in _FIELDS if row[name]}
    for people in ("author", "editor"):
        if people in fields:
            fields[people] = [re.sub(r"\s+\d{4}$", "", name) for name in fields[people]]
    return fields


def _year(fields: Fields) -> Optional[int]:
    year = first(fields, "year")
    return int(year) if year.isdecimal() else None


def _kind(row: sqlite3.Row) -> str:
    """«informal» vuol dire senza revisione: CoRR e simili, o atti mai pubblicati."""
    if "informal" in row["publtype"] or row["journal"] == _CORR:
        return "preprint" if row["kind"] == "article" else "other"
    return {"article": "journal", "inproceedings": "conference"}.get(row["kind"], "other")


def _similarity(form: str, other: str) -> float:
    """Quanto si somigliano due titoli ridotti, da 0 a 1; il conto intero solo se può contare."""
    matcher = SequenceMatcher(None, other, form, autojunk=False)
    if min(matcher.real_quick_ratio(), matcher.quick_ratio()) < _ALIKE:
        return 0.0
    return matcher.ratio()


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m paperhunter.resolve.sources.dblp_dump",
        description="Costruisce l'indice di DBLP (resolve.dblp_index) dal dump.")
    parser.add_argument("dump", help="dblp.xml.gz")
    parser.add_argument("dtd", help="dblp.dtd della stessa data")
    args = parser.parse_args()
    if not settings.resolve.dblp_index:
        parser.error("resolve.dblp_index è vuoto: scrivi dove mettere l'indice")
    try:
        release = build_index(args.dump, args.dtd, settings.resolve.dblp_index)
    except PaperHunterError as exc:
        print(f"Errore: {exc}", file=sys.stderr)
        sys.exit(exc.exit_code)
    print(f"Indice di DBLP {release}: {settings.resolve.dblp_index}")


if __name__ == "__main__":
    main()
