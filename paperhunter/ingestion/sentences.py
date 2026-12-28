"""Divisione in frasi a regole, per il testo che GROBID non ha già diviso."""

from __future__ import annotations

import re
from collections.abc import Collection

_ABBREVIATIONS = (
    r"al|approx|cf|ch|dr|e\.g|eq|eqs|etc|fig|figs|i\.e|jr|mr|mrs|ms|no|nos|p|pp|prof|ref|refs|resp|"
    r"sec|secs|st|tab|vol|vs|w\.r\.t|[a-z]"
)
# Fine frase: punteggiatura, chiusure, spazio, poi qualcosa che può cominciare una frase.
_END = re.compile(r"[.!?][\"'”’)\]]*\s+(?=[\"'“‘(\[]*[A-Z0-9À-ÖØ-Þ])")
_ABBREVIATED = re.compile(rf"(?:^|[\s(\[])(?:{_ABBREVIATIONS})\.$", re.IGNORECASE)


def split_sentences(text: str, whole: Collection[tuple[int, int]] = ()) -> list[tuple[int, int]]:
    """Gli intervalli delle frasi di ``text``, in ordine e senza gli spazi ai bordi.

    Nel dubbio non divide, e mai dentro uno degli intervalli ``whole``. Un testo non vuoto dà almeno
    una frase.
    """
    spans, start = [], 0
    for match in _END.finditer(text):
        if _ABBREVIATED.search(text[start:match.start() + 1]) or any(
                first < match.end() < last for first, last in whole):
            continue
        spans.append((start, match.end()))
        start = match.end()
    spans.append((start, len(text)))
    trimmed = []
    for start, end in spans:
        if part := text[start:end].strip():
            start = text.index(part, start)
            trimmed.append((start, start + len(part)))
    return trimmed
