"""Primo catalogo dai file della v3.6 (``paperhunter corpus migrate``).

Legge la cartella dei PDF, il registro degli hash (``hash_registry.json``), il master ``.bib`` e
``references_dblp_manifest.json``. Fanno fede i PDF: un documento è un contenuto (sha256), e il
registro si collega per hash, non per percorso.

La v3.6 non dà identità, solo indizi da riverificare:

- ogni documento nasce ``pending`` con il lavoro provvisorio ``doc:<sha16>``, mai ESATTO: nessuna
  chiave v4. È CANDIDATO se la sua vecchia chiave ha un solo record DBLP verificato nel manifest;
- una vecchia chiave di un solo documento diventa un suo alias; una chiave di più documenti,
  anche se di qualcuno non c'è più il PDF, non diventa alias di nessuno e le righe di
  ``resolution_log`` dei documenti dicono ``AMBIGUOUS``;
- le ricerche passate (checkpoint e report di ``paperhunter search``) entrano nel registro di
  acquisizione (``paperhunter.catalog.acquisition``);
- DOI, chiavi DBLP, stato di GROBID e vecchi percorsi stanno in ``resolution_log`` (``detail``),
  comprese le voci che non hanno più un PDF. Non sono alias: un alias è un'identità.

I lettori sono severi: un file corrotto o un PDF illeggibile ferma la migrazione. Il catalogo si
costruisce in un file provvisorio e prende il suo posto solo se tutto riesce. Stessi file → stesso
contenuto (nessuna data di oggi).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Optional

from paperhunter.catalog.acquisition import (
    category_from_path,
    import_searches,
    title_from_path,
)
from paperhunter.catalog.bib_file import load_master_bib
from paperhunter.catalog.documents import by_document, scan
from paperhunter.catalog.store import Catalog
from paperhunter.errors import CatalogError, ConfigError
from paperhunter.models import ReasonCode, ResolutionLevel

SOURCE = "v36"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_DBLP_FIELDS = ("dblp_key", "dblp_url", "dblp_title", "title_similarity", "bibtex_sha256",
                "verified")


def waiting(registry: str | Path, catalog: str | Path) -> bool:
    """Vero se c'è il registro della v3.6 e il catalogo no: lo deve fare ``corpus migrate``."""
    return Path(registry).is_file() and not Path(catalog).exists()


@dataclass
class MigrationReport:
    """Conteggi della migrazione; ``lines`` li scrive senza titoli, chiavi né percorsi."""

    files: int = 0
    documents: int = 0
    duplicate_files: int = 0
    documents_without_entry: int = 0
    candidates: int = 0
    registry_entries: int = 0
    invalid_entries: int = 0
    entries_without_pdf: int = 0
    old_keys: int = 0
    aliases: int = 0
    ambiguous_keys: int = 0
    documents_with_ambiguous_key: int = 0
    manifest_records: int = 0
    bib_entries: int = 0
    keys_without_document: int = 0
    manifest_not_in_bib: int = 0
    manifest_sha_mismatch: int = 0

    def lines(self) -> list[str]:
        width = max(len(label) for label in _LABELS.values())
        return [f"  {_LABELS[f.name]:<{width}}  {getattr(self, f.name):>5d}" for f in fields(self)]


_LABELS = {
    "files": "File PDF",
    "documents": "Documenti (contenuti distinti)",
    "duplicate_files": "File doppi (copie identiche)",
    "documents_without_entry": "Documenti senza voce nel registro",
    "candidates": "Documenti con un record DBLP candidato",
    "registry_entries": "Voci del registro v3.6",
    "invalid_entries": "Voci del registro senza hash valido",
    "entries_without_pdf": "Voci del registro senza PDF",
    "old_keys": "Vecchie chiavi dei documenti",
    "aliases": "Vecchie chiavi diventate alias",
    "ambiguous_keys": "Vecchie chiavi di più documenti",
    "documents_with_ambiguous_key": "Documenti con una chiave ambigua",
    "manifest_records": "Record del manifest DBLP",
    "bib_entries": "Voci del master .bib",
    "keys_without_document": "Chiavi di manifest e .bib senza documento",
    "manifest_not_in_bib": "Record del manifest assenti dal .bib",
    "manifest_sha_mismatch": "Record del manifest con BibTeX diverso",
}


@dataclass(frozen=True)
class _Entry:
    """Una voce del registro v3.6."""

    path: str
    doc_id: Optional[str]
    key: Optional[str]
    data: Mapping[str, Any]

    @property
    def ingested_at(self) -> Optional[str]:
        value = self.data.get("ingested_at")
        return value if isinstance(value, str) else None

    @property
    def order(self) -> tuple[str, str]:
        return (self.ingested_at or "", self.path)

    def detail(self) -> dict[str, Any]:
        return {"path": self.path, "bibtex_key": self.key,
                **{k: self.data.get(k) for k in ("doi", "category_folder", "grobid_status",
                                                 "ingested_at")}}


def _read_json_map(path: Path) -> dict[str, dict[str, Any]]:
    """Un oggetto JSON di oggetti, o ``CatalogError``."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CatalogError(f"{path}: non leggibile come JSON ({exc})") from exc
    if not isinstance(data, dict) or not all(isinstance(v, dict) for v in data.values()):
        raise CatalogError(f"{path}: atteso un oggetto JSON di oggetti")
    return data


def _read_bib(path: Path) -> dict[str, str]:
    """Il master ``.bib`` (chiave → voce), o ``CatalogError`` se è troncato o vuoto.

    ``load_master_bib`` si ferma alla prima voce non chiusa con un solo avviso: qui le voci lette
    devono essere quante ne dichiara l'intestazione (senza, quante ne iniziano, almeno una).
    """
    try:
        text = path.read_text(encoding="utf-8")
        bib = load_master_bib(path)
    except (OSError, UnicodeDecodeError) as exc:
        raise CatalogError(f"{path}: non leggibile ({exc})") from exc
    declared = re.search(r"^% Totale entry[^:\n]*: (\d+)$", text, re.MULTILINE)
    starts = len(re.findall(r"^\s*@\w+\s*\{", text, re.MULTILINE))
    expected = int(declared.group(1)) if declared else max(starts, 1)
    if len(bib) != expected:
        raise CatalogError(f"{path}: lette {len(bib)} voci, attese {expected} (file troncato?)")
    return bib


def _entries(registry: Mapping[str, Mapping[str, Any]]) -> list[_Entry]:
    entries = []
    for path, data in registry.items():
        doc_id, key = data.get("hash"), data.get("bibtex_key")
        entries.append(_Entry(
            path=path,
            doc_id=doc_id if isinstance(doc_id, str) and _SHA256.fullmatch(doc_id) else None,
            key=key.strip() if isinstance(key, str) and key.strip() else None,
            data=data,
        ))
    return sorted(entries, key=lambda e: e.order)


def migrate(
    target: str | Path,
    *,
    pdf_dir: str | Path,
    registry_path: str | Path,
    bib_path: str | Path,
    manifest_path: str | Path,
    checkpoint_dir: str | Path,
    category_mapping: Mapping[str, str],
) -> MigrationReport:
    """Costruisce ``target`` e ne restituisce i conteggi.

    ``ConfigError`` se manca un file di partenza; ``CatalogError`` se ``target`` esiste già o se un
    file non è valido. In caso d'errore ``target`` non viene creato.
    """
    target, pdf_dir = Path(target), Path(pdf_dir)
    registry_path, bib_path, manifest_path = map(Path, (registry_path, bib_path, manifest_path))
    missing = [str(p) for p in (registry_path, bib_path, manifest_path) if not p.is_file()]
    missing += [str(p) for p in (pdf_dir, checkpoint_dir) if not Path(p).is_dir()]
    if missing:
        raise ConfigError(f"Migrazione dalla v3.6: mancano {', '.join(missing)}")
    # Un journal rimasto da un altro catalogo verrebbe applicato a quello nuovo, rovinandolo.
    for path in (target, *(target.with_name(target.name + end) for end in ("-journal", "-wal"))):
        if os.path.lexists(path):
            raise CatalogError(f"{path} esiste già: la migrazione non lo sovrascrive")

    entries = _entries(_read_json_map(registry_path))
    manifest = _read_json_map(manifest_path)
    bib = _read_bib(bib_path)
    pdfs = by_document(scan(pdf_dir))
    if not pdfs:
        raise CatalogError(f"{pdf_dir}: nessun PDF")

    partial = target.with_name(f"{target.name}.partial")
    leftovers = (partial, partial.with_name(f"{partial.name}-journal"))
    try:
        for path in leftovers:
            path.unlink(missing_ok=True)
        with Catalog(partial, create=True) as catalog, catalog.transaction():
            report = _fill(catalog, pdfs, entries, manifest, bib, category_mapping)
            import_searches(catalog, checkpoint_dir=checkpoint_dir, pdf_dir=pdf_dir)
        os.replace(partial, target)
    except OSError as exc:
        raise CatalogError(f"Catalogo {target} non scritto: {exc}") from exc
    finally:
        for path in leftovers:
            path.unlink(missing_ok=True)
    return report


def _fill(
    catalog: Catalog,
    pdfs: Mapping[str, list[str]],
    entries: list[_Entry],
    manifest: Mapping[str, Mapping[str, Any]],
    bib: Mapping[str, str],
    category_mapping: Mapping[str, str],
) -> MigrationReport:
    entries_of: dict[str, list[_Entry]] = defaultdict(list)
    docs_of_key: dict[str, set[str]] = defaultdict(set)  # anche i contenuti senza più il PDF
    orphans: list[_Entry] = []
    for entry in entries:
        if entry.key and entry.doc_id:
            docs_of_key[entry.key].add(entry.doc_id)
        if entry.doc_id in pdfs:
            entries_of[entry.doc_id].append(entry)
        else:
            orphans.append(entry)
    old_keys = {key for key, docs in docs_of_key.items() if docs & pdfs.keys()}
    ambiguous = {key for key in old_keys if len(docs_of_key[key]) > 1}

    def dblp_record(key: str) -> Optional[dict[str, Any]]:
        record = manifest.get(key)
        return None if record is None else {name: record.get(name) for name in _DBLP_FIELDS}

    report = MigrationReport(
        files=sum(len(paths) for paths in pdfs.values()),
        documents=len(pdfs),
        registry_entries=len(entries),
        invalid_entries=sum(1 for e in entries if e.doc_id is None),
        entries_without_pdf=sum(1 for e in orphans if e.doc_id is not None),
        old_keys=len(old_keys),
        ambiguous_keys=len(ambiguous),
        documents_with_ambiguous_key=len(
            {d for key in ambiguous for d in docs_of_key[key] & pdfs.keys()}),
        manifest_records=len(manifest),
        bib_entries=len(bib),
    )
    report.duplicate_files = report.files - report.documents

    for doc_id in sorted(pdfs):
        own = entries_of.get(doc_id, [])
        report.documents_without_entry += not own
        keys = sorted({e.key for e in own if e.key})
        records = {key: record for key in keys if (record := dblp_record(key)) is not None}
        # Un candidato: un solo record DBLP verificato, da chiavi di questo solo documento.
        verified = {r["dblp_key"]: r for key, r in records.items()
                    if key not in ambiguous and r["verified"] is True and r["dblp_key"]}
        candidate = next(iter(verified.values())) if len(verified) == 1 else None
        unclear = len(verified) > 1 or any(key in ambiguous for key in keys)
        level = ResolutionLevel.CANDIDATO if candidate else ResolutionLevel.NON_RISOLTO
        report.candidates += candidate is not None

        # Canonico: il file che la v3.6 ha ingerito, altrimenti il primo in ordine alfabetico.
        ingested = {e.path for e in own if e.key}
        files = sorted(pdfs[doc_id], key=lambda p: (p not in ingested, p))
        history = _categories(own, files[0], category_mapping)
        log_id = catalog.log_resolution(
            source=SOURCE, level=level, work_id=f"doc:{doc_id[:16]}", doc_id=doc_id,
            reason=ReasonCode.AMBIGUOUS if unclear else None,
            ts=max((e.ingested_at for e in own if e.ingested_at), default=None),
            detail={"registry": [e.detail() for e in own], "dblp": records,
                    "candidate": candidate["dblp_key"] if candidate else None},
        )
        work_id = catalog.add_document(
            doc_id, files=files, source=SOURCE, level=level, log_id=log_id,
            title=(candidate or {}).get("dblp_title") or title_from_path(files[0]),
            category=history[0][0], ts=history[0][1],
        )
        for category, ts in history[1:]:
            catalog.add_category(doc_id, category, source=SOURCE, ts=ts)
        for key in keys:
            if key not in ambiguous:
                catalog.add_alias(key, work_id, source=SOURCE)
                report.aliases += 1

    for entry in orphans:
        catalog.log_resolution(
            source=SOURCE, level=ResolutionLevel.NON_RISOLTO, doc_id=entry.doc_id,
            ts=entry.ingested_at, detail={"registry": [entry.detail()], "missing": "pdf"},
        )
    for key in sorted((set(manifest) | set(bib)) - old_keys):
        report.keys_without_document += 1
        record = dblp_record(key)
        catalog.log_resolution(
            source=SOURCE, level=ResolutionLevel.NON_RISOLTO,
            detail={"bibtex_key": key, "dblp": {key: record} if record else {},
                    "in_bib": key in bib, "missing": "document"},
        )
    for key, record in manifest.items():
        if key not in bib:
            report.manifest_not_in_bib += 1
        elif hashlib.sha256(bib[key].strip().encode("utf-8")).hexdigest() != record.get(
            "bibtex_sha256"
        ):
            report.manifest_sha_mismatch += 1
    return report


def _categories(
    entries: list[_Entry], canonical_path: str, mapping: Mapping[str, str]
) -> list[tuple[str, Optional[str]]]:
    """Storia della categoria: quelle registrate, in ordine, poi la cartella di oggi."""
    seen = [(mapping.get(folder, folder), e.ingested_at) for e in entries
            if isinstance(folder := e.data.get("category_folder"), str) and folder]
    seen.append((category_from_path(canonical_path, mapping), None))
    return [item for i, item in enumerate(seen) if i == 0 or item[0] != seen[i - 1][0]]
