"""``Catalog``: il catalogo SQLite del corpus (implementa ``CatalogService``).

Regole:

- un documento è un contenuto (``doc_id`` = sha256 del PDF); ogni documento appartiene a un lavoro,
  all'inizio il provvisorio ``doc:<sha16>``;
- citabile ⇔ ESATTO ⇔ ha una ``bibtex_key`` ⇔ ``work_id`` non è ``doc:``; la chiave non cambia più
  e un lavoro ESATTO non si declassa. Lo controlla anche il database, per chi scrive in SQL (i
  trigger vedono REPLACE solo con ``recursive_triggers`` acceso, come qui);
- quando un documento passa dal lavoro provvisorio a uno vero, il provvisorio sparisce e resta come
  alias;
- ogni scrittura è una transazione; il journal è quello normale (non WAL), così a commit avvenuto
  il file è completo e il suo sha256 identifica il catalogo.

Un solo scrittore alla volta. Ogni guasto (file assente, non SQLite, bloccato, vincolo violato) è un
``CatalogError``.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional

from pydantic import ValidationError

from paperhunter.catalog import keys
from paperhunter.catalog.schema import MIGRATIONS, SCHEMA_VERSION, WORK_SCHEMES
from paperhunter.errors import CatalogError
from paperhunter.models import (
    BibKey,
    DocId,
    ReasonCode,
    ResolutionLevel,
    WorkId,
    WorkRecord,
    doc_work_id,
    is_doc_work_id,
)

_WORK_COLUMNS = (
    "work_id", "level", "title", "authors_json", "year", "first_public_date", "venue", "abstract",
    "bibtex_key", "bibtex_sha256", "ruleset", "log_id",
)
_BUSY_TIMEOUT_S = 10.0
# Oltre a sqlite3.Error: testo non UTF-8 (nomi di file, file danneggiato), interi oltre 64 bit.
_DB_ERRORS = (sqlite3.Error, UnicodeError, OverflowError)


class Catalog:
    """Catalogo aperto su un file. Si usa come context manager o si chiude con ``close``."""

    def __init__(self, path: str | Path, *, create: bool = False) -> None:
        """Apre il catalogo e applica le migrazioni di schema che mancano.

        Con ``create`` lo crea se non c'è; senza, un file assente è un ``CatalogError``.
        """
        self.path = Path(path)
        try:
            if create:
                self.path.parent.mkdir(parents=True, exist_ok=True)
            elif not self.path.is_file():
                from paperhunter import corpora  # che importa questo package
                raise CatalogError(
                    f"Catalogo assente: {self.path} (lo crea «{corpora.command('ingest')}», o "
                    f"dai file della v3.6 «{corpora.command('corpus migrate')}»)"
                )
            # isolation_level=None: le transazioni le apre solo ``transaction``.
            self._db = sqlite3.connect(self.path, timeout=_BUSY_TIMEOUT_S, isolation_level=None)
        except (sqlite3.Error, OSError) as exc:
            raise CatalogError(f"Catalogo {self.path}: {exc}") from exc
        self._depth = 0
        try:
            self._db.row_factory = sqlite3.Row
            # Con REPLACE i trigger di cancellazione scattano solo così.
            self._execute("PRAGMA recursive_triggers = ON")
            # Prima di accendere le chiavi esterne: una migrazione può dover rifare una tabella.
            self._upgrade(create)
            self._execute("PRAGMA foreign_keys = ON")
        except BaseException:
            self._db.close()
            raise

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> Catalog:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ------------------------------------------------------------------ #
    # Transazioni e schema
    # ------------------------------------------------------------------ #

    def _execute(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        if self._depth and not self._db.in_transaction:
            # Con il disco pieno o guasto SQLite annulla da solo l'intera transazione: proseguire
            # salverebbe solo le scritture successive.
            raise CatalogError(f"Catalogo {self.path}: transazione già annullata da un guasto")
        try:
            return self._db.execute(sql, tuple(params))
        except _DB_ERRORS as exc:
            raise CatalogError(f"Catalogo {self.path}: {exc}") from exc

    def _query(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        cursor = self._execute(sql, params)
        try:
            return cursor.fetchall()
        except _DB_ERRORS as exc:
            raise CatalogError(f"Catalogo {self.path}: {exc}") from exc

    def _insert(self, table: str, values: Mapping[str, Any]) -> None:
        """Una riga nuova; nomi di tabella e colonne vengono dal codice, mai dai dati."""
        self._execute(
            f"INSERT INTO {table} ({', '.join(values)}) VALUES ({', '.join('?' * len(values))})",
            values.values())

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Tutto o niente. Una transazione dentro un'altra si annulla da sola (savepoint), ma si
        salva solo con quella più esterna."""
        name = f"nested_{self._depth}"
        if self._depth:
            begin, commit = f"SAVEPOINT {name}", (f"RELEASE {name}",)
            rollback: tuple[str, ...] = (f"ROLLBACK TO {name}", f"RELEASE {name}")
        else:
            begin, commit, rollback = "BEGIN IMMEDIATE", ("COMMIT",), ("ROLLBACK",)
        self._execute(begin)
        self._depth += 1
        try:
            yield
            for sql in commit:
                self._execute(sql)
        except BaseException:
            if self._db.in_transaction:  # un guasto del disco può averla già annullata
                try:
                    for sql in rollback:
                        self._db.execute(sql)
                except sqlite3.Error:
                    # Es. Ctrl-C subito dopo il RELEASE: si annulla tutto, l'errore resta il primo.
                    self._db.rollback()
            raise
        finally:
            self._depth -= 1

    @property
    def schema_version(self) -> int:
        return self._query("PRAGMA user_version")[0][0]

    def _upgrade(self, create: bool) -> None:
        if self.schema_version == SCHEMA_VERSION:
            return
        with self.transaction():
            version = self.schema_version  # riletta con il lock preso
            if version > SCHEMA_VERSION:
                raise CatalogError(
                    f"Catalogo {self.path}: schema {version}, questo codice arriva a "
                    f"{SCHEMA_VERSION}"
                )
            if version == 0 and (not create or self._query("SELECT 1 FROM sqlite_master LIMIT 1")):
                raise CatalogError(f"{self.path} non è un catalogo")
            for statements in MIGRATIONS[version:]:
                for statement in statements:
                    self._execute(statement)
            if self._query("PRAGMA foreign_key_check"):
                raise CatalogError(f"Catalogo {self.path}: la migrazione lascia righe orfane")
            self._execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    # ------------------------------------------------------------------ #
    # CatalogService
    # ------------------------------------------------------------------ #

    def get_work(self, work_id: WorkId) -> Optional[WorkRecord]:
        """La riga del lavoro, o ``None`` se il catalogo non la conosce.

        ``None`` anche per un lavoro provvisorio ``doc:`` il cui documento è ``excluded``: non è
        più un'opera del corpus.
        """
        # Una sola lettura: due vedrebbero stati diversi se un altro processo scrive in mezzo.
        rows = self._query(
            f"SELECT {', '.join(_WORK_COLUMNS)}, (SELECT group_concat(doc_id) FROM documents "
            "WHERE work_id = works.work_id AND status <> 'excluded') AS docs "
            "FROM works WHERE work_id = ?", (work_id,))
        if not rows:
            return None
        row = rows[0]
        doc_ids = sorted(row["docs"].split(",")) if row["docs"] else []
        if is_doc_work_id(work_id) and not doc_ids:
            return None
        fields = {name: row[name] for name in _WORK_COLUMNS if name != "authors_json"}
        try:
            return WorkRecord(authors=json.loads(row["authors_json"]), doc_ids=doc_ids,
                              in_corpus=bool(doc_ids), **fields)
        except (ValidationError, ValueError) as exc:
            raise CatalogError(
                f"Catalogo {self.path}: riga non valida per {work_id}: {exc}") from exc

    def resolve_alias(self, alias: str) -> Optional[WorkId]:
        """``work_id`` di un identificatore (``doi:``, ``arxiv:``, ``dblp:``, ``pdf:<doc_id>``) o di
        una vecchia chiave; ``None`` se ``get_work`` non lo darebbe. Un ``work_id`` del catalogo
        vale sé stesso."""
        try:
            name = keys.normalize_id(alias)
        except CatalogError:
            return None  # malformato: nessun lavoro ha quell'identificatore
        if name.startswith("pdf:"):
            return self.work_for_doc(name.removeprefix("pdf:"))
        rows = self._query("SELECT work_id FROM works WHERE work_id = ? "
                           "UNION ALL SELECT work_id FROM aliases WHERE alias = ?", (name, name))
        if not rows:
            return None
        work_id = rows[0]["work_id"]
        if is_doc_work_id(work_id) and self.get_work(work_id) is None:
            return None  # documento escluso dal corpus
        return work_id

    def work_for_doc(self, doc_id: DocId) -> Optional[WorkId]:
        """Il lavoro di un documento del corpus (``None`` se è sconosciuto o ``excluded``)."""
        rows = self._query(
            "SELECT work_id FROM documents WHERE doc_id = ? AND status <> 'excluded'", (doc_id,))
        return rows[0]["work_id"] if rows else None

    def work_for_key(self, key: BibKey) -> Optional[WorkId]:
        """Il lavoro ESATTO con quella chiave v4; le vecchie chiavi stanno negli alias."""
        rows = self._query("SELECT work_id FROM works WHERE bibtex_key = ?", (key,))
        return rows[0]["work_id"] if rows else None

    # ------------------------------------------------------------------ #
    # Scritture
    # ------------------------------------------------------------------ #

    def add_document(
        self,
        doc_id: DocId,
        *,
        files: Iterable[str],
        title: str,
        category: str,
        source: str,
        ts: Optional[str] = None,
        level: ResolutionLevel = ResolutionLevel.NON_RISOLTO,
        log_id: Optional[str] = None,
    ) -> WorkId:
        """Documento nuovo, ``pending``, con il suo lavoro provvisorio ``doc:<sha16>``.

        ``files``: percorsi relativi alla cartella dei PDF; il primo è quello canonico, gli altri
        sono copie identiche (``duplicate``). ``source`` e ``ts`` sono quelli della categoria.
        """
        paths = list(files)
        if not paths:
            raise CatalogError(f"documento {doc_id}: nessun file")
        try:
            record = WorkRecord(work_id=doc_work_id(doc_id), level=level, title=title,
                                in_corpus=True, doc_ids=[doc_id], log_id=log_id)
        except (ValidationError, ValueError) as exc:
            raise CatalogError(f"documento non valido: {exc}") from exc
        with self.transaction():
            self._write_work(record, insert=True)
            self._execute("INSERT INTO documents (doc_id, work_id) VALUES (?, ?)",
                          (doc_id, record.work_id))
            for i, path in enumerate(paths):
                self._execute("INSERT INTO document_files (path, doc_id, role) VALUES (?, ?, ?)",
                              (path, doc_id, "duplicate" if i else "canonical"))
            self.add_category(doc_id, category, source=source, ts=ts)
        return record.work_id

    def add_category(self, doc_id: DocId, category: str, *, source: str,
                     ts: Optional[str] = None, reason: Optional[str] = None) -> None:
        """Nuova categoria di un documento: una riga in più nella sua storia."""
        with self.transaction():
            self._execute(
                "INSERT INTO doc_category_history (doc_id, category, source, ts, reason) "
                "VALUES (?, ?, ?, ?, ?)", (doc_id, category, source, ts, reason))

    def category_of(self, doc_id: DocId) -> Optional[str]:
        """La categoria attuale (l'ultima della storia)."""
        rows = self._query("SELECT category FROM doc_category_history WHERE doc_id = ? "
                           "ORDER BY seq DESC LIMIT 1", (doc_id,))
        return rows[0]["category"] if rows else None

    def put_work(self, record: WorkRecord) -> None:
        """Scrive un lavoro e gli assegna i suoi documenti.

        ``record`` è la riga intera: riletta dal catalogo deve essere uguale, altrimenti nulla
        cambia e l'errore è un ``CatalogError`` (es. un documento sconosciuto o dimenticato).
        ``work_id`` deve essere di uno schema ammesso e in forma normale; un identificatore vero
        (``arxiv:``, ``doi:``, ``dblp:``) solo per un lavoro ESATTO: quello di un candidato sta in
        ``resolution_log``.
        """
        self._check_work_id(record.work_id)
        with self.transaction():
            current = self._query("SELECT level, bibtex_key FROM works WHERE work_id = ?",
                                  (record.work_id,))
            if current and current[0]["bibtex_key"] not in (None, record.bibtex_key):
                raise CatalogError(
                    f"{record.work_id}: è ESATTO con chiave {current[0]['bibtex_key']!r}; la "
                    "chiave non cambia e il lavoro non si declassa"
                )
            if self._query("SELECT 1 FROM aliases WHERE alias = ?", (record.work_id,)):
                raise CatalogError(f"{record.work_id} è già l'alias di un altro lavoro")
            self._write_work(record, insert=not current)
            for doc_id in record.doc_ids:
                self._assign(doc_id, record.work_id)
            stored = self.get_work(record.work_id)
            wanted = record.model_copy(update={"doc_ids": sorted(record.doc_ids)})
            if stored != wanted:
                raise CatalogError(
                    f"{record.work_id}: la riga riletta è diversa da quella scritta "
                    f"(documenti nel catalogo: {len(stored.doc_ids) if stored else 0}, "
                    f"nel record: {len(record.doc_ids)})"
                )

    def add_alias(self, alias: str, work_id: WorkId, *, source: str) -> None:
        """Un altro nome del lavoro. Un alias che indica già un altro lavoro è un
        ``CatalogError``; ripeterlo uguale non fa nulla.

        Un identificatore è un'identità: lo riceve solo un lavoro ESATTO. Un provvisorio ``doc:``
        ha come alias solo vecchie chiavi.
        """
        name = keys.normalize_id(alias)
        if not name:
            raise CatalogError("alias vuoto")
        if name.startswith("pdf:"):
            raise CatalogError(f"{name}: i documenti si assegnano con put_work, non con un alias")
        if is_doc_work_id(work_id) and name.partition(":")[0] in WORK_SCHEMES:
            raise CatalogError(f"alias {name!r}: {work_id} non ha un'identità verificata")
        with self.transaction():
            if not self._query("SELECT 1 FROM works WHERE work_id = ?", (work_id,)):
                raise CatalogError(f"alias {name!r}: lavoro sconosciuto {work_id}")
            known = self.resolve_alias(name)
            if known == work_id:
                return
            if known is not None:
                raise CatalogError(f"alias {name!r}: indica già {known}, non {work_id}")
            self._execute("INSERT INTO aliases (alias, work_id, source) VALUES (?, ?, ?)",
                          (name, work_id, source))

    def key_for(self, work_id: WorkId, *, authors: Iterable[str], year: int,
                title: str) -> BibKey:
        """La chiave BibTeX del lavoro: quella già emessa, altrimenti una nuova e libera.

        Non scrive: la chiave si fissa con ``put_work``.
        """
        rows = self._query("SELECT bibtex_key FROM works WHERE work_id = ?", (work_id,))
        if rows and rows[0]["bibtex_key"] is not None:
            return rows[0]["bibtex_key"]
        names = list(authors)
        for digest_len in range(6, 65, 2):
            key = keys.make_key(work_id, authors=names, year=year, title=title,
                                digest_len=digest_len)
            if self.work_for_key(key) is None:
                return key
        raise CatalogError(f"{work_id}: nessuna chiave BibTeX libera")

    def merge(self, work_id: WorkId, *, into: WorkId) -> None:
        """Unisce a un lavoro ESATTO un altro ESATTO che risulta lo stesso: documenti, versioni,
        voci e alias passano al primo, e del secondo restano come alias ``work_id`` e chiave."""
        works = {name: self.get_work(name) for name in (work_id, into)}
        if work_id == into or not all(work and work.citable for work in works.values()):
            raise CatalogError(f"{work_id} e {into}: si fondono solo due lavori ESATTI diversi")
        with self.transaction():
            for table in ("documents", "versions", "refs", "aliases"):
                self._execute(f"UPDATE {table} SET work_id = ? WHERE work_id = ?", (into, work_id))
            self._execute("INSERT INTO aliases (alias, work_id, source) VALUES (?, ?, 'catalog')",
                          (works[work_id].bibtex_key, into))
            self._execute("DELETE FROM works WHERE work_id = ?", (work_id,))
            self._execute("INSERT INTO aliases (alias, work_id, source) VALUES (?, ?, 'catalog')",
                          (work_id, into))

    def log_resolution(
        self,
        *,
        source: str,
        level: ResolutionLevel,
        work_id: Optional[WorkId] = None,
        doc_id: Optional[DocId] = None,
        reason: Optional[ReasonCode] = None,
        rule: Optional[str] = None,
        ruleset: Optional[str] = None,
        ts: Optional[str] = None,
        detail: Optional[Mapping[str, Any]] = None,
    ) -> str:
        """Aggiunge una riga a ``resolution_log`` e ne restituisce il ``log_id``.

        ``ts`` nullo: data non nota (dati della v3.6).
        """
        text = json.dumps(dict(detail or {}), ensure_ascii=False, sort_keys=True)
        with self.transaction():
            cursor = self._execute(
                "INSERT INTO resolution_log (ts, source, work_id, doc_id, level, reason, rule, "
                "ruleset, detail) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (ts, source, work_id, doc_id, level.value, reason.value if reason else None, rule,
                 ruleset, text))
            return str(cursor.lastrowid)

    # ------------------------------------------------------------------ #
    # Interni
    # ------------------------------------------------------------------ #

    @staticmethod
    def _check_work_id(work_id: str) -> None:
        if work_id.partition(":")[0] not in WORK_SCHEMES:
            raise CatalogError(
                f"work_id {work_id!r}: schema non ammesso (ammessi: {', '.join(WORK_SCHEMES)})")
        normal = keys.normalize_id(work_id)
        if normal != work_id:
            raise CatalogError(f"work_id {work_id!r} non in forma normale: {normal!r}")

    def _write_work(self, record: WorkRecord, *, insert: bool) -> None:
        values = record.model_dump(mode="json")
        values["authors_json"] = json.dumps(record.authors, ensure_ascii=False)
        params = [values[name] for name in _WORK_COLUMNS]
        if insert:
            marks = ", ".join("?" * len(_WORK_COLUMNS))
            self._execute(
                f"INSERT INTO works ({', '.join(_WORK_COLUMNS)}) VALUES ({marks})", params)
        else:
            sets = ", ".join(f"{name} = ?" for name in _WORK_COLUMNS[1:])
            self._execute(f"UPDATE works SET {sets} WHERE work_id = ?",
                          [*params[1:], record.work_id])

    def _assign(self, doc_id: str, work_id: str) -> None:
        """Sposta un documento in un lavoro; un provvisorio rimasto vuoto diventa un alias."""
        rows = self._query("SELECT work_id FROM documents WHERE doc_id = ?", (doc_id,))
        if not rows:
            raise CatalogError(f"{work_id}: documento sconosciuto {doc_id}")
        previous = rows[0]["work_id"]
        if previous == work_id:
            return
        if not is_doc_work_id(previous):
            raise CatalogError(f"documento {doc_id}: appartiene già a {previous}")
        if is_doc_work_id(work_id):
            raise CatalogError(f"documento {doc_id}: {work_id} è il provvisorio di un altro")
        self._execute("UPDATE documents SET work_id = ? WHERE doc_id = ?", (work_id, doc_id))
        for table in ("aliases", "refs"):
            self._execute(f"UPDATE {table} SET work_id = ? WHERE work_id = ?", (work_id, previous))
        self._execute("DELETE FROM works WHERE work_id = ?", (previous,))
        self._execute("INSERT INTO aliases (alias, work_id, source) VALUES (?, ?, 'catalog')",
                      (previous, work_id))
