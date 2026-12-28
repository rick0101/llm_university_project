"""Che cosa dice un PDF di sé nelle prime pagine.

Il suo DOI è il primo che stampa, e il suo titolo è in cima, su righe sue: un articolo ne nomina
altri, coi loro titoli e i loro DOI, ma non così. Serve a sapere di che paper è un PDF preso a mano
(``search.by_hand``), e a ``rules`` quando GROBID il titolo non l'ha letto, o l'ha mischiato con
altro: in medicina succede a uno su sette.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from difflib import SequenceMatcher
from itertools import islice
from threading import Lock
from typing import Optional

import pymupdf

from paperhunter.catalog.keys import bare

LONG = 40  # lettere di un titolo che è di un paper solo; uno più corto vuole anche l'autore
_PAGES = 3
_TOP = 1500  # lettere in cui un paper dice il suo titolo
_LINES = 9  # di un titolo, al più
_ALIKE = 0.95  # un titolo scritto in due modi: «randomised», «randomized»
_DOI = re.compile(r"\b10\.\d{4,9}\s*/")
_COCHRANE = re.compile(r"\s*\((?:review|protocol)\)\s*$", re.IGNORECASE)  # lo aggiunge ai titoli

_reading = Lock()  # PyMuPDF non si usa da due thread insieme


def first_pages(content: bytes) -> Optional[str]:
    """Il testo delle prime pagine di un PDF, vuoto se è una scansione; None se non si apre, o se
    è un altro file col nome di un PDF: spesso la pagina che chiede di entrare."""
    with _reading:
        pymupdf.TOOLS.mupdf_display_errors(False)
        try:
            with pymupdf.open(stream=content, filetype="pdf") as pdf:
                return None if pdf.needs_pass or not pdf.is_pdf else " ".join(
                    page.get_text() for page in islice(pdf, _PAGES)).strip()
        except (RuntimeError, ValueError, pymupdf.mupdf.FzErrorBase):  # rovinato, o vuoto
            return None


def from_first_doi(text: str) -> str:
    """Un testo dal primo DOI che stampa in poi; vuoto se non ne ha."""
    found = _DOI.search(text)
    return text[found.start():] if found else ""


def begins_with(text: str, doi: str) -> bool:
    """Se un testo comincia con questo DOI, anche spezzato a fine riga, e non con uno più lungo."""
    letters = iter(text.casefold())
    return all(next((one for one in letters if not one.isspace()), "") == letter
               for letter in doi.casefold()) and not next(letters, " ").isalnum()


def on_top(text: str, titles: Iterable[str], *, anywhere: bool = False) -> Iterator[str]:
    """Quali di questi titoli (``keys.bare``) sono in cima a un testo (o ``anywhere``), su righe
    loro: prima quelli scritti proprio così."""
    titles = {title for title in titles if title}
    lines, letters = [], 0
    for line in (bare(_COCHRANE.sub("", line)) for line in text.splitlines()):
        if line and (anywhere or letters < _TOP):
            lines.append(line)
            letters += len(line)
    runs = ["".join(lines[n:end]) for n in range(len(lines))
            for end in range(min(n + _LINES, len(lines)), n, -1)]
    yield from (run for run in runs if run in titles)
    top, alike = "".join(lines), SequenceMatcher(autojunk=False)
    near = [title for title in titles if _may_be(title, top)]
    for run in runs:
        alike.set_seq2(run)
        for title in near:
            if abs(len(title) - len(run)) <= 2 * (1 - _ALIKE) * len(run):
                alike.set_seq1(title)
                if alike.quick_ratio() >= _ALIKE and alike.ratio() >= _ALIKE:
                    yield title


def _may_be(title: str, there: str) -> bool:
    """Se un testo ha quasi tutti i pezzi di un titolo: si vede in un attimo, prima di confrontarli
    lettera per lettera."""
    parts = [title[n:n + 6] for n in range(0, len(title), 6)]
    return sum(part in there for part in parts) >= 0.6 * len(parts)
