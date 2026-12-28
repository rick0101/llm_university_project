"""Schema del catalogo: migrazioni numerate.

``MIGRATIONS[i]`` porta il database dalla versione ``i`` alla ``i + 1`` (``PRAGMA user_version``).
Una migrazione pubblicata non si modifica: un cambio di schema è una voce nuova in fondo. Ogni
tabella nasce col comando che la riempie. Le istruzioni sono separate perché ``executescript``
chiuderebbe la transazione.
"""

from __future__ import annotations

from paperhunter.models import ResolutionLevel

WORK_SCHEMES = ("arxiv", "doi", "dblp", "doc")
"""Schemi ammessi di ``work_id``: i primi tre se ESATTO, ``doc`` (provvisorio) se non lo è."""

DOCUMENT_STATUSES = (
    "pending", "processing", "done", "failed_retryable", "failed_permanent", "excluded",
)
"""Stati di un documento nell'ingest; ``excluded``: non fa più parte del corpus."""


def _sql_list(values) -> str:
    return ", ".join(f"'{v}'" for v in values)


_LEVELS = _sql_list(level.value for level in ResolutionLevel)
_SCHEMES = " OR ".join(f"work_id GLOB '{scheme}:?*'" for scheme in WORK_SCHEMES)

_V1: tuple[str, ...] = (
    # Un lavoro. ESATTO ⇔ ha la chiave ⇔ ha un identificatore vero: le CHECK valgono anche per chi
    # scrive in SQL. Se il lavoro è nel corpus lo dicono i documenti, non una colonna.
    f"""
    CREATE TABLE works (
        work_id           TEXT PRIMARY KEY NOT NULL CHECK ({_SCHEMES}),
        level             TEXT NOT NULL CHECK (level IN ({_LEVELS})),
        title             TEXT NOT NULL,
        authors_json      TEXT NOT NULL DEFAULT '[]',
        year              INTEGER,
        first_public_date TEXT,
        venue             TEXT,
        abstract          TEXT,
        bibtex_key        TEXT UNIQUE,
        bibtex_sha256     TEXT,
        ruleset           TEXT,
        log_id            TEXT,
        CHECK ((level = 'ESATTO') = (bibtex_key IS NOT NULL)),
        CHECK ((level = 'ESATTO') = (work_id NOT GLOB 'doc:*'))
    )
    """,
    # La chiave è immutabile: una volta emessa non cambia e non si toglie.
    """
    CREATE TRIGGER works_key_immutable BEFORE UPDATE ON works
    WHEN OLD.bibtex_key IS NOT NULL
         AND (NEW.bibtex_key IS NOT OLD.bibtex_key OR NEW.work_id IS NOT OLD.work_id)
    BEGIN SELECT RAISE(ABORT, 'la chiave BibTeX di un lavoro è immutabile'); END
    """,
    """
    CREATE TRIGGER works_key_no_delete BEFORE DELETE ON works WHEN OLD.bibtex_key IS NOT NULL
    BEGIN SELECT RAISE(ABORT, 'un lavoro con chiave BibTeX non si cancella'); END
    """,
    # Altri nomi di un lavoro: identificatori in forma normale e chiavi della v3.6.
    """
    CREATE TABLE aliases (
        alias   TEXT PRIMARY KEY NOT NULL,
        work_id TEXT NOT NULL REFERENCES works(work_id) DEFERRABLE INITIALLY DEFERRED,
        source  TEXT NOT NULL
    )
    """,
    "CREATE INDEX aliases_work ON aliases(work_id)",
    # Un documento è un contenuto (sha256 del PDF), non un file.
    f"""
    CREATE TABLE documents (
        doc_id         TEXT PRIMARY KEY NOT NULL
                       CHECK (length(doc_id) = 64 AND doc_id NOT GLOB '*[^0-9a-f]*'),
        work_id        TEXT NOT NULL REFERENCES works(work_id) DEFERRABLE INITIALLY DEFERRED,
        status         TEXT NOT NULL DEFAULT 'pending'
                       CHECK (status IN ({_sql_list(DOCUMENT_STATUSES)})),
        attempts       INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
        last_error     TEXT,
        tei_path       TEXT,
        tei_sha256     TEXT,
        grobid_version TEXT
    )
    """,
    "CREATE INDEX documents_work ON documents(work_id)",
    # I file di un documento, relativi alla cartella dei PDF; uno solo è quello canonico.
    """
    CREATE TABLE document_files (
        path   TEXT PRIMARY KEY NOT NULL,
        doc_id TEXT NOT NULL REFERENCES documents(doc_id),
        role   TEXT NOT NULL CHECK (role IN ('canonical', 'duplicate'))
    )
    """,
    """
    CREATE UNIQUE INDEX document_files_canonical ON document_files(doc_id)
    WHERE role = 'canonical'
    """,
    "CREATE INDEX document_files_doc ON document_files(doc_id)",
    # La categoria è un attributo con storia: vale l'ultima riga.
    """
    CREATE TABLE doc_category_history (
        seq      INTEGER PRIMARY KEY,
        doc_id   TEXT NOT NULL REFERENCES documents(doc_id),
        category TEXT NOT NULL,
        source   TEXT NOT NULL,
        ts       TEXT,
        reason   TEXT
    )
    """,
    "CREATE INDEX doc_category_history_doc ON doc_category_history(doc_id, seq)",
    # Registro delle risoluzioni, solo in aggiunta. Niente chiavi esterne: una riga resta vera
    # anche se il lavoro provvisorio che nomina è stato assorbito.
    f"""
    CREATE TABLE resolution_log (
        log_id  INTEGER PRIMARY KEY,
        ts      TEXT,
        source  TEXT NOT NULL,
        work_id TEXT,
        doc_id  TEXT,
        level   TEXT NOT NULL CHECK (level IN ({_LEVELS})),
        reason  TEXT,
        rule    TEXT,
        ruleset TEXT,
        detail  TEXT NOT NULL DEFAULT '{{}}'
    )
    """,
    "CREATE INDEX resolution_log_doc ON resolution_log(doc_id)",
    """
    CREATE TRIGGER resolution_log_no_update BEFORE UPDATE ON resolution_log
    BEGIN SELECT RAISE(ABORT, 'resolution_log è solo in aggiunta'); END
    """,
    """
    CREATE TRIGGER resolution_log_no_delete BEFORE DELETE ON resolution_log
    BEGIN SELECT RAISE(ABORT, 'resolution_log è solo in aggiunta'); END
    """,
)

_V2: tuple[str, ...] = (
    # Una ricerca di ``paperhunter search``. ``in_corpus`` 0: scaricava fuori dalla cartella dei
    # PDF (una prova), non conta.
    """
    CREATE TABLE search_sessions (
        session_id      TEXT PRIMARY KEY NOT NULL,
        origin          TEXT NOT NULL CHECK (origin IN ('checkpoint', 'report')),
        in_corpus       INTEGER NOT NULL CHECK (in_corpus IN (0, 1)),
        started_at      TEXT NOT NULL,
        phase           TEXT,
        keywords        TEXT NOT NULL,
        criteria        TEXT NOT NULL,
        max_results     INTEGER NOT NULL,
        date_from       TEXT,
        date_to         TEXT,
        screening_model TEXT,
        total_found     INTEGER,
        sources_json    TEXT NOT NULL,
        errors_json     TEXT NOT NULL
    )
    """,
    # Un risultato di una ricerca. ``doc_id`` è il suo PDF: senza chiave esterna, perché il file
    # si scarica prima che l'ingest lo registri tra i documenti.
    """
    CREATE TABLE search_records (
        session_id TEXT NOT NULL REFERENCES search_sessions(session_id),
        idx        INTEGER NOT NULL,
        title      TEXT NOT NULL,
        decision   TEXT NOT NULL
                   CHECK (decision IN ('pending', 'relevant', 'not_relevant', 'error')),
        download   TEXT CHECK (download IN ('downloaded', 'failed', 'duplicate')),
        source     TEXT,
        url        TEXT,
        arxiv_id   TEXT,
        doi        TEXT,
        published  TEXT,
        reason     TEXT,
        confidence REAL,
        error      TEXT,
        doc_id     TEXT,
        PRIMARY KEY (session_id, idx),
        CHECK (download IS NULL OR decision = 'relevant'),
        CHECK (doc_id IS NULL OR download IS NOT NULL)
    )
    """,
    "CREATE INDEX search_records_doc ON search_records(doc_id)",
    # Ciò che non viene da una ricerca, solo in aggiunta.
    """
    CREATE TABLE acquisition_events (
        event_id INTEGER PRIMARY KEY,
        ts       TEXT NOT NULL,
        kind     TEXT NOT NULL CHECK (kind IN ('manual', 'removed')),
        doc_id   TEXT NOT NULL REFERENCES documents(doc_id),
        reason   TEXT NOT NULL CHECK (trim(reason) <> '')
    )
    """,
    "CREATE INDEX acquisition_events_doc ON acquisition_events(doc_id)",
    """
    CREATE TRIGGER acquisition_events_no_update BEFORE UPDATE ON acquisition_events
    BEGIN SELECT RAISE(ABORT, 'acquisition_events è solo in aggiunta'); END
    """,
    """
    CREATE TRIGGER acquisition_events_no_delete BEFORE DELETE ON acquisition_events
    BEGIN SELECT RAISE(ABORT, 'acquisition_events è solo in aggiunta'); END
    """,
)

STAGE_OUTCOMES = ("ok", "partial", "skipped", "failed")
"""Esiti di uno stadio; ``partial``: c'è un risultato, ma peggiore del previsto."""

_V3: tuple[str, ...] = (
    # Gli stadi dell'ultimo tentativo d'ingest di un documento. I nomi non hanno una CHECK: gli
    # stadi cambiano con la pipeline (``paperhunter.catalog.documents.STAGES``).
    f"""
    CREATE TABLE doc_stages (
        doc_id        TEXT NOT NULL REFERENCES documents(doc_id),
        stage         TEXT NOT NULL,
        outcome       TEXT NOT NULL CHECK (outcome IN ({_sql_list(STAGE_OUTCOMES)})),
        reason        TEXT,
        output_sha256 TEXT,
        ts            TEXT NOT NULL,
        PRIMARY KEY (doc_id, stage),
        CHECK ((outcome = 'ok') = (reason IS NULL))
    )
    """,
)

_V4: tuple[str, ...] = (
    # La bibliografia di un documento, dal suo TEI. ``work_id``: il lavoro citato, se si sa.
    """
    CREATE TABLE refs (
        doc_id       TEXT NOT NULL REFERENCES documents(doc_id),
        ref_id       TEXT NOT NULL,
        position     INTEGER NOT NULL,
        kind         TEXT NOT NULL CHECK (kind IN ('paper', 'url')),
        title        TEXT,
        authors_json TEXT NOT NULL,
        year         INTEGER,
        venue        TEXT,
        doi          TEXT,
        arxiv_id     TEXT,
        url          TEXT,
        raw          TEXT,
        work_id      TEXT REFERENCES works(work_id) DEFERRABLE INITIALLY DEFERRED,
        PRIMARY KEY (doc_id, ref_id)
    )
    """,
    "CREATE INDEX refs_work ON refs(work_id)",
    # Un richiamo nel testo: la frase, l'intervallo al suo interno e, solo se è certa, la voce;
    # ``link`` dice da dove viene il collegamento.
    """
    CREATE TABLE mentions (
        doc_id     TEXT NOT NULL REFERENCES documents(doc_id),
        position   INTEGER NOT NULL,
        sid        TEXT NOT NULL,
        char_start INTEGER NOT NULL,
        char_end   INTEGER NOT NULL,
        marker     TEXT NOT NULL,
        ref_id     TEXT,
        link       TEXT CHECK (link IN ('grobid', 'number', 'author_year')),
        PRIMARY KEY (doc_id, position),
        FOREIGN KEY (doc_id, ref_id) REFERENCES refs(doc_id, ref_id),
        CHECK (0 <= char_start AND char_start < char_end),
        CHECK ((ref_id IS NULL) = (link IS NULL))
    )
    """,
    "CREATE INDEX mentions_ref ON mentions(doc_id, ref_id)",
    # Il percorso del TEI si ricava dal ``doc_id``.
    "ALTER TABLE documents DROP COLUMN tei_path",
)

_V5: tuple[str, ...] = (
    # Ogni record bibliografico (DBLP, Crossref, arXiv) di un lavoro ESATTO: una riga per uscita.
    """
    CREATE TABLE versions (
        source       TEXT NOT NULL CHECK (source IN ('dblp', 'crossref', 'arxiv')),
        key          TEXT NOT NULL,
        work_id      TEXT NOT NULL REFERENCES works(work_id) DEFERRABLE INITIALLY DEFERRED,
        release      TEXT NOT NULL,
        title        TEXT NOT NULL,
        authors_json TEXT NOT NULL,
        year         INTEGER NOT NULL,
        venue        TEXT,
        kind         TEXT NOT NULL
                     CHECK (kind IN ('conference', 'journal', 'preprint', 'other')),
        doi          TEXT,
        arxiv_id     TEXT,
        published    TEXT,
        abstract     TEXT,
        bibtex       TEXT,
        PRIMARY KEY (source, key)
    )
    """,
    "CREATE INDEX versions_work ON versions(work_id)",
    # L'esito dell'ultima risoluzione di una voce; NULL: mai provata.
    "ALTER TABLE refs ADD COLUMN log_id INTEGER REFERENCES resolution_log(log_id)",
    "CREATE INDEX refs_log ON refs(log_id)",
    # Due lavori che risultano lo stesso si fondono: quello che sparisce lascia la chiave all'altro.
    "DROP TRIGGER works_key_no_delete",
    """
    CREATE TRIGGER works_key_no_delete BEFORE DELETE ON works
    WHEN OLD.bibtex_key IS NOT NULL AND NOT EXISTS (
        SELECT 1 FROM aliases WHERE alias = OLD.bibtex_key AND work_id <> OLD.work_id)
    BEGIN SELECT RAISE(ABORT, 'un lavoro con chiave BibTeX non si cancella'); END
    """,
)

_V6: tuple[str, ...] = (
    # L'ingest non cerca più metadati né BibTeX. Chi si era fermato lì si rifà: non ha più uno
    # stadio fallito che dica perché è fallito.
    """
    UPDATE documents SET status = 'pending', last_error = NULL
    WHERE status = 'failed_retryable' AND doc_id IN (
        SELECT doc_id FROM doc_stages WHERE stage IN ('s2', 'bibtex') AND outcome = 'failed')
    """,
    "DELETE FROM doc_stages WHERE stage IN ('s2', 'bibtex')",
)

_V7: tuple[str, ...] = (
    # Una lista di opere rivista a mano è una sessione come una ricerca, e i suoi record sanno di
    # quale lavoro parlano.
    """
    ALTER TABLE search_sessions ADD COLUMN kind TEXT NOT NULL DEFAULT 'search'
    CHECK (kind IN ('search', 'snowball', 'related_survey'))
    """,
    "ALTER TABLE search_records ADD COLUMN work_id TEXT",
)

_V8: tuple[str, ...] = (
    # Con quali regole è stato fatto uno stadio: se cambiano, l'ingest lo rifà.
    "ALTER TABLE doc_stages ADD COLUMN recipe TEXT",
)

MIGRATIONS: tuple[tuple[str, ...], ...] = (_V1, _V2, _V3, _V4, _V5, _V6, _V7, _V8)
SCHEMA_VERSION = len(MIGRATIONS)
