"""Forma canonica di una voce BibTeX: due voci con lo stesso contenuto danno lo stesso testo.

Tipo e campi in minuscolo, campi in un ordine fisso, valori tra graffe in Unicode NFC con gli spazi
ridotti a uno, mese come macro (``month = jan``). Il contenuto non cambia: le graffe interne, i
comandi LaTeX e la chiave restano come sono. Ciò che non si può scrivere così senza cambiarne il
senso (concatenazioni ``#``, macro, campi ripetuti) è un ``CatalogError``.
"""

from __future__ import annotations

import re
import unicodedata

from paperhunter.catalog.bib_file import closing_brace
from paperhunter.errors import CatalogError

_FIELD_ORDER = (
    "author", "editor", "title", "booktitle", "journal", "series", "volume", "number", "pages",
    "publisher", "organization", "institution", "school", "address", "year", "month", "doi", "url",
)
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MONTH_NAMES = ("january", "february", "march", "april", "may", "june", "july", "august",
                "september", "october", "november", "december")
_MONTH = {name: _MONTHS[i] for i in range(12)
          for name in (_MONTHS[i], _MONTH_NAMES[i], str(i + 1), f"{i + 1:02d}")} | {"sept": "sep"}
_HEAD = re.compile(r"\s*@(\w+)\s*\{\s*([^\s,{}\"#%=]+)\s*(?=[,}])")
_NAME = re.compile(r"\s*([A-Za-z][\w:.+/-]*)\s*=\s*")
_NOT_ENTRIES = {"comment", "preamble", "string"}


def _closing_quote(text: str, start: int) -> int:
    """L'indice delle virgolette che chiudono il valore: quelle fuori da ogni graffa."""
    i = start
    while i < len(text) and text[i] != '"':
        i = closing_brace(text, i + 1) + 1 if text[i] == "{" and text[i - 1] != "\\" else i + 1
        if not i:
            break
    return i if 0 < i < len(text) else -1


def _value(text: str, start: int) -> tuple[str, str, int]:
    """Un valore: come è scritto (``{``, ``"`` o vuoto), contenuto, posizione dopo la fine."""
    mark = text[start:start + 1]
    if mark == "{" or mark == '"':
        end = (closing_brace if mark == "{" else _closing_quote)(text, start + 1)
        if end < 0:
            raise CatalogError("voce BibTeX: valore non chiuso")
        return mark, text[start + 1:end], end + 1
    bare = re.compile(r"[^\s,{}\"#%=]*").match(text, start)[0]
    return "", bare, start + len(bare)


def parse_entry(entry: str) -> tuple[str, str, dict[str, str]]:
    """``(tipo, chiave, campi)`` di una voce sola; i valori sono già in forma canonica."""
    head = _HEAD.match(entry)
    if head is None or head[1].lower() in _NOT_ENTRIES:
        raise CatalogError("voce BibTeX: attesa «@tipo{chiave, campo = {valore}, ...}»")
    fields: dict[str, str] = {}
    position = head.end()
    while True:
        rest = re.compile(r"\s*(,?)\s*(\}?)").match(entry, position)
        position = rest.end()
        if rest[2]:
            break
        match = _NAME.match(entry, position) if rest[1] else None
        if match is None:
            raise CatalogError(f"voce BibTeX {head[2]}: campo non leggibile (o voce non chiusa)")
        name = match[1].lower()
        mark, raw, position = _value(entry, match.end())
        value = " ".join(unicodedata.normalize("NFC", raw).split())
        month = _MONTH.get(value.strip("{}. ").lower()) if name == "month" else None
        if not mark and not value.isdigit() and month is None:
            raise CatalogError(f"voce BibTeX {head[2]}: {name} non è un valore ma una macro")
        if closing_brace(value + "}", 0) != len(value):
            raise CatalogError(f"voce BibTeX {head[2]}: graffe non bilanciate in {name}")
        if name in fields:
            raise CatalogError(f"voce BibTeX {head[2]}: campo {name} ripetuto")
        fields[name] = month or f"{{{value}}}"
    if entry[position:].strip():
        raise CatalogError(f"voce BibTeX {head[2]}: testo dopo la fine")
    return head[1].lower(), head[2], fields


def canonicalize(entry: str) -> str:
    """La voce in forma canonica, senza a capo finale."""
    kind, key, fields = parse_entry(entry)
    rank = {name: i for i, name in enumerate(_FIELD_ORDER)}
    names = sorted(fields, key=lambda name: (rank.get(name, len(rank)), name))
    return "\n".join([f"@{kind}{{{key},", *(f"  {name} = {fields[name]}," for name in names), "}"])
