"""Il BibTeX di un record di DBLP, ricostruito dai campi del dump.

``dblp.org/rec/<chiave>.bib`` è dietro un anti-bot; le convenzioni sono le stesse (acronimi tra
graffe, DOI maiuscolo, ``DBLP:<chiave>``), senza ``timestamp`` e ``biburl``.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Optional

Fields = Mapping[str, Sequence[str]]
"""I campi di un record: elemento del dump → i suoi valori, in ordine."""

# Diacritici Unicode combinanti → comando di accento LaTeX
_LATEX_ACCENTS = {
    "\u0300": "`", "\u0301": "'", "\u0302": "^", "\u0303": "~", "\u0304": "=",
    "\u0306": "u", "\u0307": ".", "\u0308": '"', "\u030a": "r", "\u030b": "H",
    "\u030c": "v", "\u0327": "c", "\u0328": "k",
}
_LATEX_SPECIAL = {"ß": r"{\ss}", "ø": r"{\o}", "Ø": r"{\O}", "æ": r"{\ae}", "Æ": r"{\AE}",
                  "ł": r"{\l}", "Ł": r"{\L}", "ı": r"{\i}", "œ": r"{\oe}", "å": r"{\aa}"}


def latex_escape(text: str) -> str:
    """Converte testo Unicode in LaTeX sicuro per BibTeX (accenti, &, %, _, #, $)."""
    text = re.sub(r"([&%_#$])", r"\\\1", text)
    out: list[str] = []
    for char in unicodedata.normalize("NFD", text):
        if char in _LATEX_ACCENTS and out:
            base = out.pop()
            if base == "i":
                base = r"\i"
            out.append("{\\" + _LATEX_ACCENTS[char] + "{" + base + "}}")
        else:
            out.append(char)
    return "".join(_LATEX_SPECIAL.get(c, c) for c in unicodedata.normalize("NFC", "".join(out)))


def protect_title(title: str) -> str:
    """Protegge con graffe acronimi e CamelCase (convenzione DBLP), es. ``{RLHF}``.

    Gli stili BibTeX come ``plain`` portano il titolo in minuscolo tranne la
    prima lettera e le parti tra graffe.
    """
    def _protect(match: re.Match) -> str:
        word = match.group(0)
        upper_inside = any(c.isupper() for c in word[1:])
        single_cap = len(word) == 1 and word.isupper() and match.start() > 0
        return "{" + word + "}" if upper_inside or single_cap else word

    return re.sub(r"[A-Za-z][\w']*", _protect, title)


def first(fields: Fields, name: str) -> str:
    """Il primo valore di un campo, vuoto se il record non ce l'ha."""
    return next(iter(fields.get(name, ())), "")


def _title(title: str) -> str:
    """DBLP chiude i titoli con un punto, che gli stili BibTeX aggiungono da sé."""
    return latex_escape(protect_title(title.rstrip(".")))


def compose(kind: str, key: str, fields: Fields, book: Fields, *, doi: Optional[str],
            eprint: Optional[str]) -> str:
    """La voce di un record; ``kind`` è il suo elemento nel dump.

    ``book`` sono i campi del volume di cui il lavoro fa parte (vuoti se non si conosce): da lì
    vengono titolo degli atti, curatori, collana col suo numero ed editore. Graffe e barre
    rovesciate si tolgono: una fonte può averle spaiate, e la voce non si leggerebbe più.
    """
    fields, book = ({name: [re.sub(r"[{}\\]", "", value) for value in values]
                     for name, values in given.items()} for given in (fields, book))
    part = kind in ("inproceedings", "incollection")
    around = book if part and book else fields
    url = re.sub(r"^https?://(?:dx\.)?doi\.org/(.+)",
                 lambda match: f"https://doi.org/{match[1].upper()}", first(fields, "ee"))
    entry = {
        "author": " and ".join(map(latex_escape, fields.get("author", ()))),
        "editor": " and ".join(map(latex_escape, around.get("editor", ()))),
        "title": _title(first(fields, "title")),
        "booktitle": _title(first(book, "title") or first(fields, "booktitle")) if part else "",
        "journal": latex_escape(first(fields, "journal")),
        "series": latex_escape(first(around, "series")),
        "volume": first(around, "volume"),
        "number": first(fields, "number"),
        "pages": first(fields, "pages").replace("-", "--"),
        "publisher": latex_escape(protect_title(first(around, "publisher"))),
        "school": latex_escape(first(fields, "school")),
        "year": first(fields, "year"),
        "url": latex_escape(url) if "_" in url else url,
        "doi": latex_escape((doi or "").upper()),
        "eprinttype": "arXiv" if eprint else "",
        "eprint": eprint or "",
    }
    body = ",\n".join(f"  {name:<12} = {{{value}}}" for name, value in entry.items() if value)
    return f"@{'misc' if kind == 'data' else kind}{{DBLP:{key},\n{body}\n}}"
