"""Registro di acquisizione: come ogni PDF è entrato nel corpus.

- ``search_sessions`` e ``search_records``: le ricerche, dai checkpoint di ``paperhunter search`` o,
  per le più vecchie, che non ne hanno, dai report ``report_*.txt``. Un record scaricato
  porta il ``doc_id`` del suo PDF: il download automatico si legge da lì. Anche una lista di opere
  rivista a mano (``expansion.proposals``) è una sessione, con il suo ``kind``.
- ``acquisition_events``: ciò che non viene da una ricerca (aggiunte manuali, rimozioni).
- La categoria e i suoi cambi stanno in ``doc_category_history`` (``Catalog.add_category``).

Una sessione che scaricava fuori dalla cartella dei PDF (una prova) è registrata con
``in_corpus = 0`` e non entra nei conteggi né nelle vie d'acquisizione.

``record_session`` è l'unico scrittore delle sessioni ed è idempotente: riscrive la sessione dal suo
checkpoint, senza perdere i documenti già collegati. Un file non leggibile è un ``CatalogError``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple, Optional

from paperhunter.catalog.keys import bare, doc_id_of
from paperhunter.catalog.store import Catalog
from paperhunter.errors import CatalogError, ConfigError
from paperhunter.models import DocId, WorkId
from paperhunter.resolve.records import identifier, title_form
from paperhunter.utils.files import sanitize_filename

# Stato di un paper nel checkpoint → (decisione dello screening, esito del download).
_STATUSES: dict[str, tuple[str, Optional[str]]] = {
    "pending": ("pending", None),
    "relevant": ("relevant", None),
    "reserve": ("relevant", None),
    "not_relevant": ("not_relevant", None),
    "filter_error": ("error", None),
    "downloaded": ("relevant", "downloaded"),
    "download_failed": ("relevant", "failed"),
    "dedup_skipped": ("relevant", "duplicate"),
}
_FILTER_FAILED = "Analysis failed"  # inizio del motivo quando lo screening non è riuscito
_OR = " OR "  # tra le domande di una ricerca

_SET_ASIDE = "di riserva"  # il motivo per cui non c'è il PDF di chi non si è voluto

UNCATEGORIZED = "uncategorized"
BY_HAND = "a-mano"  # la cartella dei PDF presi a mano che nessuna ricerca ha trovato

VIA_SEARCH = "search"  # scaricato da una ricerca; da una lista approvata, è il suo ``kind``
VIA_MANUAL = "manual"  # aggiunto a mano, con il motivo
VIA_RECOVERED = "recovered"  # il download risulta fallito, ma il PDF c'è
VIA_UNKNOWN = "unknown"  # nessuna traccia

RETRACTED = "ritirato dopo la pubblicazione"  # il motivo di ``remove`` quando lo toglie ``resolve``


@dataclass(frozen=True)
class SearchRecord:
    """Un risultato di una ricerca; ``path`` è quello scritto dal downloader."""

    title: str
    decision: str
    download: Optional[str] = None
    source: Optional[str] = None
    url: Optional[str] = None
    arxiv_id: Optional[str] = None
    doi: Optional[str] = None
    published: Optional[str] = None
    reason: Optional[str] = None
    confidence: Optional[float] = None
    error: Optional[str] = None
    path: Optional[str] = None
    work_id: Optional[WorkId] = None
    doc_id: Optional[DocId] = None  # il suo PDF, se si sa già


@dataclass(frozen=True)
class SearchSession:
    """Una ricerca con i suoi parametri e i suoi risultati, in ordine."""

    session_id: str
    origin: str  # "checkpoint" o "report"
    started_at: str
    output_dir: str
    keywords: str
    criteria: str
    max_results: int
    kind: str = "search"  # o quello di una lista: "snowball", "related_survey"
    phase: Optional[str] = None
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    screening_model: Optional[str] = None
    total_found: Optional[int] = None
    sources: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    records: tuple[SearchRecord, ...] = ()

    @property
    def identity(self) -> tuple[Any, ...]:
        """Ciò che un report e il checkpoint della stessa ricerca hanno in comune.

        I titoli distinguono due ricerche uguali tranne le date, che nel report non ci sono.
        """
        titles = sorted(" ".join(record.title.split()) for record in self.records)
        return (" ".join(self.keywords.split()), " ".join(self.criteria.split()),
                self.max_results, *titles)


def now() -> str:
    """Adesso, in UTC."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def is_pdf(name: str) -> bool:
    """Vero se il nome è quello di un PDF, comunque sia scritta l'estensione."""
    return name.lower().endswith(".pdf")


def title_from_path(path: str) -> str:
    """Il titolo provvisorio di un PDF: il nome del file."""
    return " ".join(Path(path).stem.replace("_", " ").split()) or path


def category_from_path(path: str, mapping: Mapping[str, str]) -> str:
    """La categoria di un PDF alla prima registrazione: la sua cartella, con il nome della config
    (``ingestion.category_mapping``). Dopo, la cartella non fa più fede."""
    parts = Path(path).parts
    folder = parts[0] if len(parts) > 1 else UNCATEGORIZED
    return mapping.get(folder, folder)


# ============================================================================
# Checkpoint di search
# ============================================================================

def session_from_checkpoint(data: Mapping[str, Any]) -> SearchSession:
    """La sessione di un checkpoint di ``search``, anche di quelli scritti prima della v4.

    L'id unisce quello del checkpoint e l'istante di creazione: la stessa ricerca rifatta da capo è
    un'altra sessione. Ciò che si è cercato sono le domande, se il checkpoint le ha.
    """
    try:
        params, meta = data["params"], data["search_meta"]
        started = datetime.fromisoformat(data["created_at"])
        records = []
        for paper in data["papers"]:
            decision, download = _STATUSES[paper["status"]]
            records.append(SearchRecord(
                title=paper["title"], decision=decision, download=download,
                source=paper["source"], url=paper["url"], arxiv_id=paper["arxiv_id"],
                doi=paper["doi"], published=(paper["published_date"] or "")[:10] or None,
                reason=paper["relevance_reasoning"], confidence=paper.get("relevance_confidence"),
                error=_SET_ASIDE if paper["status"] == "reserve" else paper["download_error"],
                path=paper["download_path"],
            ))
        queries = [query["text"] for query in data.get("queries", ())] or [params["keywords"]]
        return SearchSession(
            session_id=f"{data['search_id']}-{started:%Y%m%dT%H%M%S}", origin="checkpoint",
            started_at=started.isoformat(timespec="seconds"), phase=data["phase"],
            output_dir=params["output_dir"], keywords=_OR.join(queries), criteria=asked(params),
            max_results=params["max_results"],
            date_from=params["date_from"], date_to=params["date_to"],
            screening_model=", ".join(meta.get("screening_models", ())) or None,
            total_found=meta["total_found"], sources=tuple(meta["sources_queried"]),
            errors=tuple(meta["errors"]), records=tuple(records),
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise CatalogError(f"checkpoint di ricerca non valido: {type(exc).__name__} {exc}") from exc


def asked(params: Mapping[str, Any]) -> str:
    """Che paper si cercavano: il tema e i criteri di una ricerca, in una riga."""
    return " ".join(filter(None, (params.get("topic"), params.get("scope"), params["criteria"])))


# ============================================================================
# Report di search
# ============================================================================

_RULE = "=" * 70
_SECTION = re.compile(rf"^{_RULE}\n  (\d)\. [^\n]*\n{_RULE}$", re.MULTILINE)
_FOOTER = f"\n{_RULE}\n  END OF REPORT\n{_RULE}"
_CRITERIA = re.compile(r"^  -{66}\n(.*?)^  -{66}$", re.MULTILINE | re.DOTALL)
_ENTRY = re.compile(r"  \[(\d+|OK|FAILED)\] (.*)")
_FIELD = re.compile(
    r"      (Source|URL|PDF URL|Authors|Published|ArXiv ID|DOI|GitHub|Categories|Citations|"
    r"Confidence|Reasoning|File|Method|Error):(?: +(.*))?"
)


def _report_entries(body: str) -> Iterator[dict[str, str]]:
    """Le voci di una sezione: ``mark``, ``title`` e i campi.

    Un titolo, un percorso o un motivo può continuare sulle righe dopo: ogni riga che non apre una
    voce né un campo si aggiunge, con il suo a capo, all'ultimo valore letto.
    """
    entry: dict[str, str] = {}
    last = ""
    for line in body.split("\n"):
        if match := _ENTRY.fullmatch(line):
            if entry:
                yield {name: value.rstrip("\n") for name, value in entry.items()}
            entry, last = {"mark": match[1], "title": match[2]}, "title"
        elif not entry:
            if line.strip():
                raise CatalogError("riga inattesa prima della prima voce")
        elif match := _FIELD.fullmatch(line):
            last = match[1]
            entry[last] = match[2] or ""
        else:
            entry[last] += "\n" + line
    if entry:
        yield {name: value.rstrip("\n") for name, value in entry.items()}


def _report_value(section: str, name: str, end: str = r"$") -> str:
    match = re.search(rf"^  {re.escape(name)}: +(.*?){end}", section, re.MULTILINE | re.DOTALL)
    if match is None:
        raise CatalogError(f"manca «{name}»")
    return match[1].strip()


def _report_record(entry: Mapping[str, str], outcome: Optional[Mapping[str, str]],
                   relevant: bool) -> SearchRecord:
    reason = entry["Reasoning"]
    decision = "relevant" if relevant else (
        "error" if reason.startswith(_FILTER_FAILED) else "not_relevant")
    download = path = None
    if outcome is not None:
        if outcome["mark"] == "FAILED":
            download = "failed"
        elif outcome["File"] == "None":
            download = "duplicate"
        else:
            download, path = "downloaded", outcome["File"]
    return SearchRecord(
        title=entry["title"], decision=decision, download=download, source=entry["Source"],
        url=entry["URL"], arxiv_id=entry.get("ArXiv ID"), doi=entry.get("DOI"),
        published=entry.get("Published"), reason=reason,
        confidence=float(entry["Confidence"]) if "Confidence" in entry else None,
        error=outcome.get("Error") if outcome else None, path=path,
    )


def session_from_report(path: Path) -> SearchSession:
    """La sessione di un ``report_*.txt``; le voci lette devono tornare coi conteggi del report."""
    try:
        text = path.read_text(encoding="utf-8")
        parts = _SECTION.split(text.replace(_FOOTER, ""))
        sections = dict(zip(parts[1::2], parts[2::2]))
        relevant = list(_report_entries(sections["6"]))
        outcomes = list(_report_entries(sections.get("7", "")))
        rejected = list(_report_entries(sections.get("8", "")))

        declared = {name: int(_report_value(sections["5"], f"Papers {name}")) for name in (
            "judged relevant", "judged NOT relevant", "downloaded OK", "download FAILED")}
        failed = sum(1 for o in outcomes if o["mark"] == "FAILED")
        read = {"judged relevant": len(relevant), "judged NOT relevant": len(rejected),
                "downloaded OK": len(outcomes) - failed, "download FAILED": failed}
        if read != declared:
            raise CatalogError("le voci lette non tornano coi conteggi della sezione 5")
        # Si scarica in ordine: una ricerca chiusa dopo un'interruzione ha solo i primi download.
        if [o["title"] for o in outcomes] != [r["title"] for r in relevant[:len(outcomes)]]:
            raise CatalogError("i download non corrispondono ai paper rilevanti")

        started = datetime.strptime(_report_value(sections["1"], "Timestamp"), "%Y-%m-%d %H:%M:%S")
        criteria = _CRITERIA.search(sections["3"])
        if criteria is None:
            raise CatalogError("mancano i criteri")
        records = [_report_record(entry, outcomes[i] if i < len(outcomes) else None, True)
                   for i, entry in enumerate(relevant)]
        records += [_report_record(entry, None, False) for entry in rejected]
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return SearchSession(
            session_id=f"report-{digest[:16]}", origin="report", phase="complete",
            started_at=started.isoformat(), output_dir=str(path.parent),
            keywords=_report_value(sections["2"], "Keywords", r"\n  Max results per source:"),
            criteria="\n".join(line[4:] for line in criteria[1].splitlines()),
            max_results=int(_report_value(sections["2"], "Max results per source")),
            screening_model=_report_value(sections["3"], "LLM model"),
            total_found=int(_report_value(sections["5"], "Total papers found")),
            sources=tuple(re.findall(r"^    • (.*)$", sections["4"], re.MULTILINE)),
            errors=tuple(re.findall(r"^    ⚠  (.*)$", sections["4"], re.MULTILINE)),
            records=tuple(records),
        )
    except (OSError, KeyError, ValueError) as exc:
        raise CatalogError(f"{path}: report non leggibile ({type(exc).__name__} {exc})") from exc
    except CatalogError as exc:
        raise CatalogError(f"{path}: {exc}") from exc


# ============================================================================
# Scrittura
# ============================================================================

def relative_to(pdf_dir: str | Path, path: str | Path) -> Optional[str]:
    """Il percorso di un file relativo alla cartella dei PDF, ``None`` se ne è fuori.

    Un file che è un link vale per dove sta, non per dove porta (come in ``corpus migrate``).
    """
    root, full = Path(pdf_dir).resolve(), Path(path).parent.resolve() / Path(path).name
    return full.relative_to(root).as_posix() if full.is_relative_to(root) else None


class _Files:
    """Dal percorso o dal titolo di un record al documento del corpus."""

    def __init__(self, catalog: Catalog, pdf_dir: str | Path) -> None:
        self.pdf_dir = Path(pdf_dir).resolve()
        self.by_path: dict[str, DocId] = {}
        self.by_name: dict[str, set[DocId]] = defaultdict(set)
        for row in catalog._query("SELECT path, doc_id FROM document_files"):
            self.by_path[row["path"]] = row["doc_id"]
            self.by_name[bare(Path(row["path"]).stem)].add(row["doc_id"])

    def in_corpus(self, session: SearchSession) -> bool:
        """Vero se la ricerca scaricava nella cartella dei PDF."""
        return Path(session.output_dir).resolve().is_relative_to(self.pdf_dir)

    def relative(self, path: str | Path) -> Optional[str]:
        return relative_to(self.pdf_dir, path)

    def document(self, record: SearchRecord) -> Optional[DocId]:
        """Il PDF del record: per percorso, poi per contenuto, poi per nome del file.

        Il nome serve quando il file è stato spostato o recuperato dopo un download fallito; se
        indica più documenti non si sceglie.
        """
        if record.download is None:
            return None
        if record.path is not None:
            relative = self.relative(record.path)
            if relative in self.by_path:
                return self.by_path[relative]
            if relative is not None and Path(record.path).is_file():
                return _hash(record.path)
        name = Path(record.path).stem if record.path else sanitize_filename(record.title)
        found = self.by_name.get(bare(name), set())
        return next(iter(found)) if len(found) == 1 else None


def record_session(catalog: Catalog, session: SearchSession, pdf_dir: str | Path) -> None:
    """Scrive o aggiorna una sessione con tutti i suoi record."""
    _record(catalog, session, _Files(catalog, pdf_dir))


def _record(catalog: Catalog, session: SearchSession, files: _Files) -> None:
    with catalog.transaction():
        known = {row["idx"]: row["doc_id"] for row in catalog._query(
            "SELECT idx, doc_id FROM search_records WHERE session_id = ? AND work_id IS NULL",
            (session.session_id,))}  # le righe di una lista possono cambiare ordine
        catalog._execute("DELETE FROM search_records WHERE session_id = ?", (session.session_id,))
        catalog._execute("DELETE FROM search_sessions WHERE session_id = ?", (session.session_id,))
        in_corpus = files.in_corpus(session)
        catalog._insert("search_sessions", {
            "session_id": session.session_id, "origin": session.origin, "in_corpus": in_corpus,
            "kind": session.kind,
            "started_at": session.started_at, "phase": session.phase,
            "keywords": session.keywords, "criteria": session.criteria,
            "max_results": session.max_results, "date_from": session.date_from,
            "date_to": session.date_to, "screening_model": session.screening_model,
            "total_found": session.total_found,
            "sources_json": json.dumps(session.sources, ensure_ascii=False),
            "errors_json": json.dumps(session.errors, ensure_ascii=False),
        })
        for idx, record in enumerate(session.records):
            doc_id = record.doc_id or (files.document(record) if in_corpus else None)
            catalog._insert("search_records", {
                "session_id": session.session_id, "idx": idx, "title": record.title,
                "decision": record.decision, "download": record.download,
                "source": record.source, "url": record.url, "arxiv_id": record.arxiv_id,
                "doi": record.doi, "published": record.published, "reason": record.reason,
                "confidence": record.confidence, "error": record.error,
                "doc_id": doc_id or known.get(idx), "work_id": record.work_id,
            })


def import_searches(catalog: Catalog, *, checkpoint_dir: str | Path, pdf_dir: str | Path) -> None:
    """Tutte le ricerche passate: ogni checkpoint, poi i report delle ricerche che non ne hanno."""
    files = _Files(catalog, pdf_dir)
    started: dict[tuple[Any, ...], str] = {}
    for path in sorted(Path(checkpoint_dir).glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise CatalogError(f"{path}: checkpoint di ricerca non leggibile ({exc})") from exc
        session = session_from_checkpoint(data)
        if files.in_corpus(session):
            started[session.identity] = min(session.started_at,
                                            started.get(session.identity, session.started_at))
        _record(catalog, session, files)
    for path in sorted(Path(pdf_dir).rglob("report_*.txt")):
        session = session_from_report(path)
        # Un report scritto prima che il checkpoint nascesse è di una ricerca precedente.
        if session.started_at < started.get(session.identity, "9"):
            _record(catalog, session, files)


def add_event(catalog: Catalog, kind: str, doc_id: DocId, *, reason: str,
              ts: Optional[str] = None) -> None:
    """Un fatto che non viene da una ricerca: ``manual`` o ``removed``, sempre con il motivo."""
    with catalog.transaction():
        catalog._insert("acquisition_events", {
            "ts": ts or now(), "kind": kind, "doc_id": doc_id, "reason": reason.strip()})


def check_category(catalog: Catalog, category: str, mapping: Mapping[str, str]) -> None:
    """Una categoria è quella di un documento del catalogo o una della config: il resto è un
    errore di battitura."""
    known = {row["category"] for row in catalog._query(
        "SELECT DISTINCT category FROM doc_category_history")} | {*mapping.values(), BY_HAND}
    known.discard(UNCATEGORIZED)
    if category not in known:
        raise ConfigError(
            f"categoria {category!r} sconosciuta: indicane una con --category (note: "
            f"{', '.join(sorted(known))}); una nuova si aggiunge in ingestion.category_mapping")


def _hash(file: str | Path) -> DocId:
    try:
        return doc_id_of(file)
    except OSError as exc:
        raise CatalogError(f"{file}: PDF non leggibile ({exc})") from exc


def add_manual(catalog: Catalog, file: str | Path, *, pdf_dir: str | Path, reason: str,
               mapping: Mapping[str, str], category: Optional[str] = None) -> DocId:
    """Registra un PDF messo a mano nella cartella dei PDF; senza ``category`` vale la cartella.

    Un documento già nel catalogo riceve solo la sua provenienza, se gli manca; se ce l'ha già è un
    ``CatalogError``. Uno escluso dal corpus ci torna, da ingerire.
    """
    files = _Files(catalog, pdf_dir)
    relative = files.relative(file)
    if relative is None or not is_pdf(relative) or not Path(file).is_file():
        raise ConfigError(f"{file}: serve un file .pdf dentro {pdf_dir}")
    doc_id = _hash(file)
    if files.by_path.get(relative, doc_id) != doc_id:
        raise CatalogError(f"{file}: nel catalogo questo percorso è di un altro documento; "
                           "dai al file un altro nome")
    with catalog.transaction():
        if catalog._query("SELECT 1 FROM documents WHERE doc_id = ?", (doc_id,)):
            via = acquisitions(catalog).get(doc_id)
            new_category = category not in (None, catalog.category_of(doc_id))
            if via is None:
                catalog._execute("UPDATE documents SET status = 'pending', last_error = NULL "
                                 "WHERE doc_id = ?", (doc_id,))
                if doc_id not in files.by_path.values():  # sostituito: aveva perso il suo file
                    catalog._insert("document_files", {
                        "path": relative, "doc_id": doc_id, "role": "canonical"})
                if new_category:
                    check_category(catalog, category, mapping)
                    catalog.add_category(doc_id, category, source="corpus_add", ts=now(),
                                         reason=reason)
            elif via.via != VIA_UNKNOWN:
                raise CatalogError(f"{file}: già nel corpus, con provenienza «{via.via}»")
            elif new_category:
                raise CatalogError(f"{file}: già nel corpus con un'altra categoria (corpus move)")
        else:
            category = category or category_from_path(relative, mapping)
            check_category(catalog, category, mapping)
            catalog.add_document(doc_id, files=[relative], title=title_from_path(relative),
                                 category=category, source="corpus_add", ts=now())
        add_event(catalog, "manual", doc_id, reason=reason)
    return doc_id


def find(catalog: Catalog, document: str | Path, pdf_dir: str | Path) -> DocId:
    """Il documento del corpus indicato da un PDF, che vale per il contenuto, da un percorso che
    non c'è più, anche dentro la cartella dei PDF come lo scrive l'ingest, o da un ``doc_id``."""
    if Path(document).is_file():
        doc_id = _hash(document)
    else:
        files = _Files(catalog, pdf_dir)
        doc_id = files.by_path.get(files.relative(document) or "") or files.by_path.get(
            Path(document).as_posix(), str(document))
    if catalog.work_for_doc(doc_id) is None:
        raise ConfigError(f"{document}: nessun documento del corpus ha questo file o doc_id")
    return doc_id


def remove(catalog: Catalog, doc_id: DocId, *, reason: str) -> None:
    """Toglie un documento dal corpus (``excluded``) e scrive perché; i file restano dove sono."""
    with catalog.transaction():
        catalog._execute("UPDATE documents SET status = 'excluded' WHERE doc_id = ?", (doc_id,))
        add_event(catalog, "removed", doc_id, reason=reason)


def move(catalog: Catalog, document: str | Path, category: str, *, pdf_dir: str | Path,
         reason: str, mapping: Mapping[str, str]) -> tuple[DocId, str]:
    """Cambia la categoria di un documento (vedi ``find``); il file resta dov'è.

    Restituisce il ``doc_id`` e la categoria di prima.
    """
    doc_id = find(catalog, document, pdf_dir)
    with catalog.transaction():
        check_category(catalog, category, mapping)
        previous = catalog.category_of(doc_id)
        if previous == category:
            raise CatalogError(f"{document}: è già in «{category}»")
        catalog.add_category(doc_id, category, source="corpus_move", ts=now(), reason=reason)
    return doc_id, previous


# ============================================================================
# Lettura
# ============================================================================

@dataclass(frozen=True)
class Acquisition:
    """Da dove viene un documento; ``record`` è la riga di ``search_records``, se c'è (anche per
    un'aggiunta manuale, quando una ricerca l'aveva trovato senza riuscire a scaricarlo)."""

    via: str
    ts: Optional[str] = None
    session_id: Optional[str] = None
    record: Mapping[str, Any] = field(default_factory=dict)


def acquisitions(catalog: Catalog) -> dict[DocId, Acquisition]:
    """La via d'acquisizione di ogni documento non ``excluded``.

    Vale la prima traccia: un download riuscito, poi un'aggiunta manuale, poi un download fallito
    il cui PDF però è nel corpus. Una lista si può rivedere anche dopo: per i suoi documenti la data
    è quella in cui sono entrati.
    """
    found: dict[str, dict[DocId, Acquisition]] = {"downloaded": {}, "failed": {}, "manual": {}}
    for row in catalog._query(
        "SELECT r.*, s.kind, coalesce(CASE WHEN s.kind <> 'search' THEN (SELECT ts "
        "FROM doc_category_history h WHERE h.doc_id = r.doc_id ORDER BY seq LIMIT 1) END, "
        "s.started_at) AS acquired FROM search_records r "
        "JOIN search_sessions s USING (session_id) WHERE s.in_corpus = 1 "
        "AND r.doc_id IS NOT NULL AND r.download IN ('downloaded', 'failed') "
        "ORDER BY s.started_at, s.session_id, r.idx"
    ):
        via = row["kind"] if row["download"] == "downloaded" else VIA_RECOVERED
        found[row["download"]].setdefault(row["doc_id"], Acquisition(
            via=via, ts=row["acquired"], session_id=row["session_id"], record=dict(row)))
    for row in catalog._query(
        "SELECT * FROM acquisition_events WHERE kind = 'manual' ORDER BY event_id"
    ):
        failed = found["failed"].get(row["doc_id"], Acquisition(via=VIA_UNKNOWN))
        found["manual"].setdefault(row["doc_id"], Acquisition(
            via=VIA_MANUAL, ts=row["ts"], session_id=failed.session_id, record=failed.record))
    return {
        row["doc_id"]: next((found[kind][row["doc_id"]]
                             for kind in ("downloaded", "manual", "failed")
                             if row["doc_id"] in found[kind]), Acquisition(via=VIA_UNKNOWN))
        for row in catalog._query(
            "SELECT doc_id FROM documents WHERE status <> 'excluded' ORDER BY doc_id")
    }


class Known(NamedTuple):
    """Ciò che il corpus ha già, per chi cerca altri paper."""

    names: set[str]  # identificatori
    titles: list[str]
    queries: list[str]


def known(catalog: Catalog, criteria: str) -> Known:
    """I lavori che hanno un PDF, ingerito o appena scaricato, e le domande già fatte. Anche i
    documenti tolti dal corpus: chi li ha tolti non li vuole di nuovo.

    Una domanda è già fatta se la sua ricerca è finita, ha portato dei PDF e cercava gli stessi
    paper (``asked``): con altri criteri, la stessa domanda ne fa tenere altri.
    """
    names = {row["name"] for row in catalog._query(
        "SELECT work_id AS name FROM documents UNION "
        "SELECT alias FROM aliases JOIN documents USING (work_id)")}
    titles = {row["title"] for row in catalog._query(
        "SELECT DISTINCT title FROM works JOIN documents USING (work_id)")}
    for row in catalog._query(
        "SELECT title, arxiv_id, doi FROM search_records JOIN search_sessions USING (session_id) "
        "WHERE in_corpus = 1 AND doc_id IS NOT NULL"
    ):
        titles.add(row["title"])
        names |= {identifier("arxiv", row["arxiv_id"]), identifier("doi", row["doi"])} - {None}
    one_each = {title_form(title) or title: title for title in sorted(titles)}
    queries = [query for row in catalog._query(
        "SELECT keywords FROM search_sessions s WHERE in_corpus = 1 AND kind = 'search' "
        "AND phase = 'complete' AND criteria = ? AND EXISTS (SELECT 1 FROM search_records r "
        "WHERE r.session_id = s.session_id AND r.download IN ('downloaded', 'duplicate')) "
        "ORDER BY started_at", (criteria,)) for query in row["keywords"].split(_OR)]
    return Known(names, list(one_each.values()), list(dict.fromkeys(queries)))


def decided(catalog: Catalog, kind: str) -> dict[WorkId, str]:
    """Le opere già decise nelle liste di un tipo, e come; vale l'ultima volta."""
    found = {}
    for row in catalog._query(
        "SELECT r.work_id, r.decision FROM search_records r JOIN search_sessions s "
        "USING (session_id) WHERE s.kind = ? AND r.decision IN ('relevant', 'not_relevant') "
        "ORDER BY s.started_at, s.session_id, r.idx", (kind,)
    ):  # un lavoro fuso con un altro resta come alias
        found[catalog.resolve_alias(row["work_id"]) or row["work_id"]] = row["decision"]
    return found


@dataclass
class AcquisitionSummary:
    """Conteggi del registro (solo le ricerche del corpus, salvo ``external_sessions``)."""

    sessions: int = 0
    external_sessions: int = 0
    records: int = 0
    titles: int = 0
    accepted_titles: int = 0
    set_aside_titles: int = 0
    downloaded_records: int = 0
    failed_records: int = 0
    duplicate_records: int = 0
    documents_from_search: int = 0
    documents_from_lists: int = 0
    documents_manual: int = 0
    documents_recovered: int = 0
    documents_untraced: int = 0

    def lines(self) -> list[str]:
        width = max(len(label) for label in _LABELS.values())
        return [f"  {_LABELS[f.name]:<{width}}  {getattr(self, f.name):>5d}" for f in fields(self)]


_LABELS = {
    "sessions": "Ricerche del corpus",
    "external_sessions": "Ricerche di prova (fuori dal corpus)",
    "records": "Risultati delle ricerche",
    "titles": "Titoli distinti",
    "accepted_titles": "Titoli accettati almeno una volta",
    "set_aside_titles": "Titoli tenuti di riserva",
    "downloaded_records": "Risultati scaricati",
    "failed_records": "Risultati con download fallito",
    "duplicate_records": "Risultati saltati (già presenti)",
    "documents_from_search": "Documenti scaricati da una ricerca",
    "documents_from_lists": "Documenti da una lista di opere approvate",
    "documents_manual": "Documenti aggiunti a mano",
    "documents_recovered": "Documenti recuperati dopo un download fallito",
    "documents_untraced": "Documenti senza traccia",
}


def summary(catalog: Catalog) -> AcquisitionSummary:
    """L'imbuto delle ricerche e la provenienza dei documenti, in soli conteggi."""
    rows = catalog._query("SELECT r.title, r.decision, r.download, r.reason, r.error "
                          "FROM search_records r JOIN search_sessions s USING (session_id) "
                          "WHERE s.in_corpus = 1 AND s.kind = 'search'")
    titles: dict[str, bool] = defaultdict(bool)
    aside, wanted = set(), set()  # di riserva; e quelli che, in una ricerca, si sono voluti
    for row in rows:  # uno saltato perché c'era già può non averlo giudicato nessuno
        if row["error"] == _SET_ASIDE:
            aside.add(bare(row["title"]))
        elif row["download"]:
            wanted.add(bare(row["title"]))
        titles[bare(row["title"])] |= row["decision"] == "relevant" and (
            row["download"] != "duplicate" or row["reason"] is not None)
    vias = [a.via for a in acquisitions(catalog).values()]
    downloads = [row["download"] for row in rows]
    sessions = [row["in_corpus"] for row in catalog._query(
        "SELECT in_corpus FROM search_sessions WHERE kind = 'search'")]
    return AcquisitionSummary(
        sessions=sessions.count(1), external_sessions=sessions.count(0), records=len(rows),
        titles=len(titles), accepted_titles=sum(titles.values()),
        set_aside_titles=len(aside - wanted),
        downloaded_records=downloads.count("downloaded"), failed_records=downloads.count("failed"),
        duplicate_records=downloads.count("duplicate"),
        documents_from_search=vias.count(VIA_SEARCH),
        documents_from_lists=sum(via not in (VIA_SEARCH, VIA_MANUAL, VIA_RECOVERED, VIA_UNKNOWN)
                                 for via in vias),
        documents_manual=vias.count(VIA_MANUAL),
        documents_recovered=vias.count(VIA_RECOVERED), documents_untraced=vias.count(VIA_UNKNOWN),
    )
