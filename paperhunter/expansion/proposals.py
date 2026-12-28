"""Una lista di opere da rivedere: un CSV con la colonna ``decision`` da riempire, lo stesso elenco
in Markdown con anche chi è rimasto fuori, e la decisione che torna nel registro di acquisizione.

Nel registro una lista rivista è una sessione, come una ricerca: criteri, fonti e un record per
opera (``relevant`` se approvata, ``not_relevant`` se scartata, ``pending`` se non ancora decisa).
"""

from __future__ import annotations

import csv
import hashlib
import io
import shlex
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

from paperhunter import corpora
from paperhunter.catalog.acquisition import (
    SearchRecord,
    SearchSession,
    decided,
    now,
    record_session,
)
from paperhunter.catalog.bib_file import RECORD_URL
from paperhunter.catalog.store import Catalog
from paperhunter.errors import ConfigError, DataError, PaperHunterError
from paperhunter.models import ResolutionLevel, WorkId
from paperhunter.resolve.resolver import Resolver
from paperhunter.resolve.rules import Work
from paperhunter.resolve.versions import first_public_date
from paperhunter.utils.files import write_atomic

COLUMNS = (
    "rank", "title", "authors", "year", "first_public_date", "venue", "carriers", "sentences",
    "reason", "in_corpus", "open_access", "open_access_reason", "link", "decision", "work_id",
    "preprint", "carrier_keys", "list", "source",
)
_READ = ("title", "authors", "year", "reason", "link", "decision", "work_id", "preprint", "list",
         "source")
_ASKED = {"arxiv": "arxiv_id", "doi": "doi"}  # schema di un identificatore → come lo si chiede
_UNRECOGNIZED = 100  # quante voci non riconosciute si elencano
YES, NO, UNKNOWN = "sì", "no", "sconosciuta"
_DECISIONS = {"": "pending", **dict.fromkeys(("sì", "si", "yes", "ok"), "relevant"),
              "no": "not_relevant"}


@dataclass(frozen=True)
class Kind:
    """Un tipo di lista; ``name`` è anche il nome dei suoi file."""

    name: str
    title: str
    criteria: str
    include: str = ""  # il comando che mette nella lista un'opera rimasta fuori
    category: Optional[str] = None  # dei documenti che ne vengono; se no, quella di chi li cita


# Le rassegne le trova ``search``; queste liste le faceva ``corpus surveys``.
RELATED = Kind(name="related_survey", title="Survey correlate", criteria="",
               category="Related Surveys")


@dataclass(frozen=True)
class Access:
    """Il preprint su arXiv di un'opera: c'è, non c'è o non si è potuto sapere, e perché."""

    answer: str
    reason: str
    arxiv_id: Optional[str] = None
    abstract: Optional[str] = None


@dataclass(frozen=True)
class Entry:
    """Un'opera della lista (``access`` c'è sempre) o una rimasta fuori."""

    work_id: WorkId
    versions: Work  # dalla preferita
    carriers: tuple[WorkId, ...]
    sentences: int
    reason: str
    access: Optional[Access] = None
    in_corpus: bool = False


@dataclass
class Proposals:
    """La lista e chi ne è rimasto fuori. ``unresolved``: quante voci delle bibliografie, su
    ``references``, ``resolve`` deve ancora provare o riprovare. ``beyond``: quante opere, citate
    meno dell'ultima, non sono state guardate. ``unrecognized``: titolo, lavori citanti ed esito
    delle voci non riconosciute che sono citate almeno quanto l'ultima della lista."""

    kind: Kind
    source: str
    listed: list[Entry] = field(default_factory=list)
    outside: list[Entry] = field(default_factory=list)
    unresolved: int = 0
    references: int = 0
    beyond: int = 0
    unrecognized: list[tuple[str, int, str]] = field(default_factory=list)


# ============================================================================
# I due file
# ============================================================================

def check(kind: Kind, out: Path) -> None:
    """``ConfigError`` se in ``out`` c'è già la lista: può avere decisioni scritte a mano."""
    for name in (f"{kind.name}.csv", f"{kind.name}.md"):
        if (out / name).exists():
            raise ConfigError(f"{out / name} c'è già e può avere le tue decisioni: scegli "
                              "un'altra cartella con --out")


def save(found: Proposals, out: Path) -> Path:
    """Scrive i due file; rende il CSV."""
    check(found.kind, out)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(_rows(found))
    path = out / f"{found.kind.name}.csv"
    write_atomic(path, buffer.getvalue().encode("utf-8"))
    text = "\n".join(_markdown(found, path))
    write_atomic(out / f"{found.kind.name}.md", text.encode("utf-8"))
    return path


def _rows(found: Proposals) -> Iterator[dict[str, object]]:
    for rank, entry in enumerate(found.listed, start=1):
        cited, access = entry.versions[0], entry.access
        yield {
            "rank": rank, "title": _line(cited.title), "authors": "; ".join(cited.authors),
            "year": cited.year, "first_public_date": first_public_date(entry.versions),
            "venue": cited.venue, "carriers": len(entry.carriers), "sentences": entry.sentences,
            "reason": entry.reason, "in_corpus": YES if entry.in_corpus else NO,
            "open_access": access.answer, "open_access_reason": access.reason,
            "link": (RECORD_URL["arxiv"] + access.arxiv_id if access.arxiv_id
                     else RECORD_URL["crossref"] + cited.doi if cited.doi
                     else RECORD_URL[cited.source] + cited.key),
            "decision": None, "work_id": entry.work_id,
            # Con lo schema: da solo un foglio di calcolo lo legge come un numero e toglie gli zeri.
            "preprint": access.arxiv_id and f"arxiv:{access.arxiv_id}",
            "carrier_keys": " ".join(entry.carriers), "list": found.kind.name,
            "source": found.source,
        }


def _markdown(found: Proposals, path: Path) -> Iterator[str]:
    """La lista da leggere; ``path``: quella da riempire."""
    kind = found.kind
    yield f"# {kind.title}\n"
    yield f"{kind.criteria} Fonte: {found.source}.\n"
    decide = corpora.command(f"corpus decide {shlex.quote(str(path))}")
    yield (f"La decisione si scrive in `{path.name}`, colonna `decision`: «sì», «no» o niente "
           f"se è da vedere. Poi: `{decide}`.\n")
    if found.unresolved:
        yield (f"**{found.unresolved} voci delle bibliografie su {found.references} non sono "
               f"ancora state risolte: dopo un `{corpora.command('resolve')}` la lista può "
               "cambiare.**\n")
    yield "| # | Opera | Anno | Lavori | Frasi | Open access | Motivo |"
    yield "|---|---|---|---|---|---|---|"
    for row in _rows(found):
        yield _cells(row["rank"], f"[{row['title']}]({row['link']})", row["year"], row["carriers"],
                     row["sentences"], f"{row['open_access']}: {row['open_access_reason']}",
                     row["reason"])
    yield f"\n## Rimaste fuori: {len(found.outside)}\n"
    if kind.include:
        yield f"Per averne una nella lista: `{corpora.command(kind.include)}`.\n"
    yield "| Opera | Anno | Lavori | Motivo | Identificatore |"
    yield "|---|---|---|---|---|"
    for entry in found.outside:
        cited = entry.versions[0]
        yield _cells(cited.title, cited.year, len(entry.carriers), entry.reason,
                     f"`{entry.work_id}`")
    if found.beyond:
        yield f"\nAltre {found.beyond} opere, citate meno, non sono state guardate."
    if found.unrecognized:
        yield f"\n## Citate, ma `resolve` non le ha riconosciute: {len(found.unrecognized)}\n"
        yield (f"Sono citate almeno quanto l'ultima della lista (al più {_UNRECOGNIZED} righe). "
               "Non si possono approvare: se una serve, il suo PDF si aggiunge a mano con "
               f"`{corpora.command('corpus import --all FILE')}`.\n")
        yield "| Titolo, com'è scritto in una bibliografia | Lavori | Esito |"
        yield "|---|---|---|"
        for title, carriers, reason in found.unrecognized[:_UNRECOGNIZED]:
            yield _cells(title, carriers, reason)
    yield ""


def _line(text: str) -> str:
    return " ".join(text.split())


def _cells(*values: object) -> str:
    return "| " + " | ".join(_line(str(value)).replace("|", "\\|") for value in values) + " |"


# ============================================================================
# Le decisioni
# ============================================================================

def rows_of(path: Path, columns: Sequence[str]) -> list[dict[str, str]]:
    """Le righe di un CSV rivisto a mano, anche se un foglio di calcolo l'ha riscritto coi suoi
    separatori; ``decision`` diventa quella del registro."""
    try:
        content = path.read_bytes()
    except OSError as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("cp1252", errors="replace")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    header = text.partition("\n")[0]
    delimiter = max(",;\t", key=header.count)
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    rows = [(reader.line_num, row) for row in reader if any(row.values())]
    missing = [name for name in columns if name not in (reader.fieldnames or ())]
    if missing:
        raise DataError(f"{path}: non è una lista da rivedere (mancano {', '.join(missing)})")
    names = Counter(row["work_id"] for _, row in rows)
    if repeated := [name for name, n in names.items() if n > 1]:
        raise DataError(f"{path}: {len(repeated)} opere sono scritte due volte")
    for number, row in rows:
        row["decision"] = _DECISIONS.get((row["decision"] or "").strip().lower())
        if row["decision"] is None:
            raise DataError(f"{path}, riga {number}: la decisione è «sì», «no» o niente")
        if row["decision"] != "pending" and not row["work_id"]:
            raise DataError(f"{path}, riga {number}: manca «work_id»")
    return [row for _, row in rows]


def read(path: Path, kinds: Mapping[str, Kind]) -> tuple[Kind, list[dict[str, str]]]:
    """Le righe di una lista rivista."""
    rows = rows_of(path, _READ)
    names = {row["list"] for row in rows}
    if len(names) != 1 or not names <= kinds.keys():
        raise DataError(f"{path}: colonna «list» non valida")
    for row in rows:
        if not (row["year"] or "").isdecimal():
            raise DataError(f"{path}: l'anno di {row['work_id']} non è un numero")
    return kinds[names.pop()], rows


def before(catalog: Catalog, kind: Kind) -> dict[WorkId, str]:
    """Le opere già decise in una lista dello stesso tipo: non si ripropongono."""
    labels = {"relevant": "già approvata", "not_relevant": "già scartata"}
    return {work_id: labels[decision] for work_id, decision in decided(catalog, kind.name).items()}


def decide(catalog: Catalog, resolver: Resolver, kind: Kind, rows: list[dict[str, str]], *,
           pdf_dir: str | Path) -> Counter[str]:
    """Scrive una lista rivista nel registro; rende quante opere per decisione.

    Un'opera approvata che il catalogo non ha, o di cui non sa il preprint, ci entra se il resolver
    la riconosce; se no resta fuori (``error``) col motivo.
    """
    digest = hashlib.sha256("\n".join(sorted(row["work_id"] for row in rows)).encode())
    session_id = f"{kind.name}-{digest.hexdigest()[:16]}"
    fetched = {row["work_id"]: dict(row) for row in catalog._query(
        "SELECT work_id, arxiv_id, download, error, doc_id FROM search_records "
        "WHERE session_id = ? AND download IS NOT NULL", (session_id,))}
    kept: dict[WorkId, set[str]] = defaultdict(set)  # nel corpus grazie a queste liste
    for row in catalog._query(
            "SELECT r.work_id, r.session_id FROM search_records r JOIN documents USING (doc_id) "
            "WHERE r.work_id IS NOT NULL AND status <> 'excluded'"):
        kept[catalog.resolve_alias(row["work_id"]) or row["work_id"]].add(row["session_id"])
    records = []
    for row in rows:
        decision, reason, name = row["decision"], row["reason"], row["preprint"] or row["work_id"]
        if decision == "relevant" and catalog.resolve_alias(name) is None:
            scheme, _, value = name.partition(":")
            result = resolver.resolve(
                title=row["title"], authors=row["authors"].split("; "), year=int(row["year"]),
                **({_ASKED[scheme]: value} if scheme in _ASKED else {}))
            if result.level is not ResolutionLevel.ESATTO:
                decision, reason = "error", f"identità non verificata: {result.reason.value}"
        records.append(SearchRecord(
            title=row["title"], decision=decision, source=row["source"], url=row["link"],
            arxiv_id=row["preprint"].removeprefix("arxiv:") or None, reason=reason,
            work_id=row["work_id"]))
        lists = kept.get(catalog.resolve_alias(row["work_id"]) or row["work_id"], ())
        if decision == "relevant":
            records[-1] = replace(records[-1], **fetched.get(row["work_id"], {}))
        elif session_id in lists or lists and decision == "not_relevant":
            remove = corpora.command("corpus remove FILE --reason PERCHÉ")
            raise PaperHunterError(f"«{row['title']}» è già stata scaricata: per toglierla dal "
                                   f"corpus usa «{remove}»")
    record_session(catalog, SearchSession(
        session_id=session_id, origin="report", kind=kind.name, started_at=now(),
        output_dir=str(pdf_dir), keywords=kind.title, criteria=kind.criteria,
        max_results=len(rows), sources=tuple(sorted({row["source"] for row in rows})),
        phase="complete", total_found=len(rows), records=tuple(records)), pdf_dir)
    return Counter(record.decision for record in records)
