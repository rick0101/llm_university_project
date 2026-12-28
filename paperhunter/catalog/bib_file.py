"""Il file ``.bib``: leggerlo, scriverlo, controllarne una voce.

Qui le voci restano testo, com'è scritto; la forma canonica è in ``paperhunter.catalog.bibtex``.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable
from pathlib import Path

from paperhunter.utils.logging_setup import get_logger

logger = get_logger(__name__)

RECORD_URL = {"dblp": "https://dblp.org/rec/", "crossref": "https://doi.org/",
              "arxiv": "https://arxiv.org/abs/"}
"""Dove sta il record di una voce, per fonte: manca solo la sua chiave (chiave DBLP, DOI, id)."""


def closing_brace(text: str, start: int) -> int:
    """L'indice della graffa che chiude quella aperta appena prima di ``start``; ``-1`` se manca.

    Le graffe precedute da ``\\`` non contano.
    """
    depth = 1
    for i in range(start, len(text)):
        if text[i] in "{}" and text[i - 1:i] != "\\":
            depth += 1 if text[i] == "{" else -1
            if depth == 0:
                return i
    return -1


def load_master_bib(bib_path: str | Path) -> dict[str, str]:
    """Le voci di un file .bib, chiave → voce; nessuna se il file non c'è."""
    bib_path = Path(bib_path)
    if not bib_path.exists():
        logger.warning("File .bib non trovato: %s", bib_path)
        return {}

    content = bib_path.read_text(encoding="utf-8")

    # Si contano le graffe invece di dividere sulla «@»: nei valori di DBLP possono esserci sia
    # chiocciole («SemEval@ACL») sia graffe annidate («{LLM}»).
    entries: dict[str, str] = {}
    entry_start = re.compile(r"@\w+\s*\{")
    position = 0
    while True:
        match = entry_start.search(content, position)
        if match is None:
            break
        line_start = content.rfind("\n", 0, match.start()) + 1
        if content[line_start:match.start()].lstrip().startswith("%"):
            position = match.end()
            continue

        cursor = closing_brace(content, match.end()) + 1
        if not cursor:
            logger.warning("Entry BibTeX non chiusa in %s", bib_path)
            break

        entry = content[match.start():cursor].strip()
        key_match = re.match(r"@\w+\s*\{([^,]+),", entry)
        if key_match:
            entries[key_match.group(1).strip()] = entry
        position = cursor

    logger.debug("Caricate %d entry da %s", len(entries), bib_path)
    return entries


def bib_text(entries: Collection[str]) -> str:
    """Il contenuto del file: l'intestazione, poi le voci nell'ordine dato."""
    header = (
        "% ==========================================================================\n"
        "% Riferimenti bibliografici del survey (CITABLE)\n"
        "% Generato automaticamente da PaperHunter\n"
        f"% Totale entry citable: {len(entries)}\n"
        "% Identità verificate (DBLP, Crossref o arXiv): references_dblp_manifest.json\n"
        "% ==========================================================================\n"
        "\n"
    )
    return header + "".join(f"{entry}\n\n" for entry in entries)


def save_master_bib(entries: Iterable[str], output_path: str | Path) -> Path:
    """Scrive le voci in ``output_path``, in ordine alfabetico; di più voci con la stessa chiave
    resta la prima."""
    kept: dict[str, str] = {}
    for entry in entries:
        entry = entry.strip()
        key_match = re.search(r"@\w+\{([^,]+),", entry)
        if key_match:
            kept.setdefault(key_match.group(1).strip(), entry)
        elif entry:
            logger.warning("Entry BibTeX senza chiave valida, skip: %s", entry[:60])

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(bib_text(sorted(kept.values(), key=str.lower)), encoding="utf-8")
    logger.info("File .bib salvato: %s (%d entry)", output_path, len(kept))
    return output_path


def validate_bibtex_entry(entry: str) -> tuple[bool, list[str]]:
    """Se una voce ha ``@tipo{chiave,`` e i campi title, author e year; se no, che cosa manca."""
    issues: list[str] = []

    if not entry or not entry.strip():
        return False, ["Entry vuota"]

    if not re.search(r"@\w+\{[^,]+,", entry):
        issues.append("Struttura @type{key, mancante")

    for field in ("title", "author", "year"):
        if not re.search(rf"\b{field}\s*=", entry, re.IGNORECASE):
            issues.append(f"Campo obbligatorio mancante: {field}")

    return len(issues) == 0, issues
