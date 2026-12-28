"""
I file del survey, tutti in una cartella del suo run: ``output/runs/<id>/survey/``.

Finito: ``survey.md`` con le sue ``figures/``, ``references_final.bib``, ``survey.tex`` col rapporto
d'integrità, e ``provenance.json`` con ``provenance.md``. Se manca qualcosa solo ``draft.md``, che
dice che cosa.
"""

from __future__ import annotations

import shlex
import shutil
from collections.abc import Collection
from pathlib import Path
from typing import Optional

from paperhunter import corpora, runs
from paperhunter.agents.state import SurveyState
from paperhunter.catalog.bib_file import load_master_bib, save_master_bib, validate_bibtex_entry
from paperhunter.catalog.release import BIB_NAME
from paperhunter.catalog.store import Catalog
from paperhunter.config import settings
from paperhunter.errors import DataError
from paperhunter.postprocessing import provenance
from paperhunter.postprocessing.latex_exporter import (
    CitationIntegrityError, cited_in, export_latex, make_pdf)
from paperhunter.runs.checkpoints import run_dirs
from paperhunter.structure import figures
from paperhunter.utils.files import write_atomic
from paperhunter.utils.logging_setup import get_logger, print_success

logger = get_logger(__name__)

FOLDER, SURVEY, DRAFT, BIB = "survey", "survey.md", "draft.md", "references_final.bib"
_MADE = (SURVEY, DRAFT, BIB, "survey.tex", "survey.pdf", "citation_integrity_report.json",
         provenance.NAME, provenance.READABLE, figures.FOLDER)


def folder() -> Path:
    """Quella del run attivo; senza un run, una sotto ``output.base_dir``."""
    run = runs.current()
    return (run.run_dir if run else Path(settings.output.base_dir)) / FOLDER


def latest() -> Optional[Path]:
    """Il survey finito più di recente."""
    found = [path for run in (*run_dirs(), Path(settings.output.base_dir))
             if (path := run / FOLDER / SURVEY).is_file()]
    return max(found, key=lambda path: path.stat().st_mtime, default=None)


def pdf_command(survey: Path, template: Optional[str] = None) -> str:
    """Il comando che ne fa il PDF, con lo stesso template."""
    return corpora.command("export --pdf" + f" --template {template}" * bool(template) + (
        "" if survey == latest() else f" --input {shlex.quote(str(survey))}"))


def clear() -> None:
    """Prima di un ``write`` nuovo: ciò che quello di prima ha scritto va, tutto insieme, in
    ``old-<n>/``. È pagato, e può avere correzioni fatte a mano."""
    into = folder()
    if made := [path for name in _MADE if (path := into / name).exists()]:
        number = 1
        while (old := into / f"old-{number}").exists():
            number += 1
        old.mkdir()
        for path in made:
            path.rename(old / path.name)
        logger.info("Il survey di prima è in %s", old)


def write_bib(cited: Collection[str], path: Path, *, strict: bool = False) -> bool:
    """Scrive in ``path`` le voci delle opere citate, prese dal ``references.bib`` che scrive
    ``corpus release``. Se non ce n'è nessuna non scrive niente.

    Raises:
        CitationIntegrityError: con ``strict``, se di un'opera citata la voce manca o non è
            completa.

    Returns:
        Se l'ha scritto.
    """
    every = load_master_bib(Path(settings.output.base_dir) / BIB_NAME)
    entries = {key: every[key] for key in sorted(cited) if key in every}
    missing = sorted(set(cited) - set(every)) if every else []  # senza file si ferma il LaTeX
    invalid = [key for key, entry in entries.items() if not validate_bibtex_entry(entry)[0]]
    for what, keys in (("chiavi mancanti", missing), ("entry BibTeX non valide", invalid)):
        if keys and strict:
            raise CitationIntegrityError(
                f"Bibliografia finale bloccata: {what}: {', '.join(keys)}")
        if keys:
            logger.warning("Bibliografia finale, %s: %s", what, ", ".join(keys))
    if entries:
        save_master_bib(entries.values(), path)
        print_success(f"Bibliografia: {path} ({len(entries)} voci)")
    else:
        logger.warning("%s non scritto: di nessuna opera citata c'è la voce", path.name)
    return bool(entries)


def _bring_figures(source: Path, into: Path) -> None:
    """Le figure che stanno accanto a un survey, accanto a dove va il suo LaTeX."""
    if source.resolve() != into.resolve() and (drawn := source / figures.FOLDER).is_dir():
        for path in sorted(drawn.iterdir()):
            if path.is_file():
                write_atomic(into / figures.FOLDER / path.name, path.read_bytes())


def export_survey(source: Path, into: Path, *, bib: bool = True, latex: bool = True,
                  other_bib: Optional[str] = None, template: Optional[str] = None,
                  title: Optional[str] = None, author: str = "", pdf: bool = False) -> None:
    """Scrive in ``into`` la bibliografia finale e il LaTeX di un ``survey.md``, e con ``pdf``
    anche quello.

    ``other_bib``: il file, accanto a ``source``, che il LaTeX usa se in ``into`` la bibliografia
    finale non c'è. ``template``, ``title`` e ``author`` sono quelli di ``export_latex``.

    Raises:
        DataError: niente da scrivere; col LaTeX lo dice il suo controllo.
        InfraError: con ``pdf``, se non si riesce a farlo (``make_pdf``).
    """
    try:
        document = source.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise DataError(f"{source}: non è un testo UTF-8 ({exc})") from exc
    changed = provenance.unverified(document, source.parent)
    strict = settings.citability.final_latex_fail_on_error
    final = into / BIB
    written = bib and write_bib(set(cited_in(document)), final, strict=strict)
    if bib and not latex and not written:
        raise DataError(f"Nessuna bibliografia da scrivere: di ciò che {source} cita non c'è "
                        f"niente in {Path(settings.output.base_dir) / BIB_NAME}")
    if latex:
        _bring_figures(source.parent, into)
        used = source.parent / other_bib if other_bib and not final.exists() else final
        export_latex(document, into / "survey.tex", bib=used, template=template, title=title,
                     author=author, strict_citations=strict, unverified=changed)
        if pdf:
            make_pdf(into / "survey.tex")
        elif (old := into / "survey.pdf").exists():
            logger.warning("%s è di prima: lo rifà export, con le stesse opzioni e --pdf", old)


def publish(state: SurveyState, *, export: bool = True,
            template: Optional[str] = None) -> Optional[Path]:
    """Scrive ciò che la pipeline ha fatto; con ``export`` anche bibliografia e LaTeX.
    Un ``survey.md`` che c'è già (la ripresa di un run finito) può essere stato corretto a mano:
    resta, ed è quello che si esporta. ``template``: del LaTeX, al posto di quello della config.

    Returns:
        ``survey.md``, o None se non è finito.
    """
    into = folder()
    if not (document := str(state.get("final_paper") or "")):
        if draft := (state.get("metadata") or {}).get("draft"):
            into.mkdir(parents=True, exist_ok=True)
            write_atomic(into / DRAFT, draft.encode("utf-8", "replace"))
            logger.warning("Il survey non è finito: la bozza, con ciò che manca, è in %s",
                           into / DRAFT)
        return None
    path = into / SURVEY
    into.mkdir(parents=True, exist_ok=True)
    (into / DRAFT).unlink(missing_ok=True)
    if not path.exists():
        write_atomic(path, document.encode("utf-8", "replace"))
    if run := runs.current():
        _bring_figures(run.run_dir, into)
    with Catalog(settings.catalog.path) as catalog:
        provenance.save(state, catalog, into)
    if export:
        export_survey(path, into, latex=settings.output.generate_latex, template=template)
    print_success(f"Survey: {path}")
    return path
