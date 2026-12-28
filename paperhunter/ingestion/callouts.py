"""A quale voce della bibliografia rimanda ogni richiamo del testo.

GROBID ne collega la maggior parte, ma lascia aperti i richiami composti (``[37-42, 46]``) e quelli
di autori con più lavori nello stesso anno, e ogni tanto sbaglia. Un collegamento si tiene o si
aggiunge solo se è certo: un richiamo senza voce non fa danni, uno sbagliato attribuisce a
qualcuno il lavoro di un altro.
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Optional

BY_GROBID, BY_NUMBER, BY_AUTHOR = "grobid", "number", "author_year"


@dataclass(frozen=True)
class Marker:
    """Un richiamo come sta nel TEI: intervallo nella frase, testo, voce data da GROBID."""

    start: int
    end: int
    text: str
    target: Optional[str] = None


@dataclass(frozen=True)
class Callout:
    """Un richiamo a una voce: intervallo nella frase, voce (None se non è certa) e da dove viene
    il collegamento."""

    start: int
    end: int
    ref_id: Optional[str] = None
    link: Optional[str] = None


@dataclass(frozen=True)
class Entry:
    """Ciò che serve di una voce per riconoscerla."""

    ref_id: str
    surname: str
    year: Optional[int]
    raw: str


def link(sentences: Sequence[tuple[str, Sequence[Marker]]],
         entries: Sequence[Entry]) -> list[tuple[Callout, ...]]:
    """I richiami di ogni frase (testo e marcatori), con la loro voce."""
    markers = [marker for _, found in sentences for marker in found]
    numeric = sum(_numbers(marker.text) is not None for marker in markers)
    authors = _Authors(entries)
    if numeric * 2 <= len(markers):
        return [tuple(callout for marker in found for callout in authors.link(marker))
                for _, found in sentences]
    numbers = _Numbers(markers, [entry.ref_id for entry in entries], authors)
    return [tuple(numbers.link(text, found)) for text, found in sentences]


# ============================================================================
# Bibliografia numerata
# ============================================================================

_DASH = "-\u2010\u2011\u2012\u2013\u2014"
_ITEM = rf"\d{{1,3}}(?:\s*[{_DASH}]\s*\d{{1,3}})?"
_NUMBERS = re.compile(rf"[\[(,;\s]*({_ITEM}(?:\s*[,;]\s*{_ITEM})*)[\]),;.\s]*")
_RANGE = re.compile(rf"(\d+)(?:\s*[{_DASH}]\s*(\d+))?")
_ONLY_DASH = re.compile(rf"\s*[{_DASH}]\s*")
_LONGEST_RANGE = 40


def _numbers(text: str) -> Optional[list[tuple[int, int, int, int]]]:
    """I numeri di un richiamo numerico: (primo, ultimo, inizio, fine), None se non lo è."""
    match = _NUMBERS.fullmatch(text)
    if match is None:
        return None
    found = []
    for item in _RANGE.finditer(text, match.start(1), match.end(1)):
        first, last = int(item[1]), int(item[2] or item[1])
        if not 0 < first <= last <= first + _LONGEST_RANGE:
            return None
        found.append((first, last, item.start(), item.end()))
    return found


class _Numbers:
    """Numero → voce, dai richiami che GROBID ha collegato e che tornano con l'ordine.

    La lista di GROBID può avere voci unite o spezzate, quindi il numero non è la posizione; ma
    numeri e posizioni crescono insieme.
    """

    def __init__(self, markers: Sequence[Marker], ref_ids: Sequence[str],
                 authors: _Authors) -> None:
        self.ref_ids, self.authors = ref_ids, authors
        opening = Counter(marker.text.lstrip()[:1] for marker in markers if _numbers(marker.text))
        self.square = opening["["] > opening["("]
        position = {ref_id: i for i, ref_id in enumerate(ref_ids)}
        votes: dict[int, Counter[int]] = defaultdict(Counter)
        for marker in markers:
            numbers = self.read(marker)
            if marker.target in position and numbers and len(numbers) == 1:
                first, last, _, _ = numbers[0]
                if first == last:
                    votes[first][position[marker.target]] += 1
        trusted = {number: (top, count) for number, found in votes.items()
                   for top, count in found.most_common(1) if count * 2 > sum(found.values())}
        self.position = _increasing(trusted)
        self.numbers = sorted(self.position)
        # Un richiamo solo che contraddice quelli intorno, d'accordo tra loro: un errore di GROBID o
        # una voce spezzata e una unita lì vicino, non si sa.
        shift = {0: -1, **{number: found - number for number, found in self.position.items()}}
        self.doubtful = {
            number for below, number, above in zip([0, *self.numbers], self.numbers,
                                                   self.numbers[1:])
            if trusted[number][1] == 1 and shift[below] == shift[above] != shift[number]}

    def read(self, marker: Marker) -> Optional[list[tuple[int, int, int, int]]]:
        """I numeri di un richiamo; se quelli del documento sono «[3]», «(3)» è un'equazione."""
        if self.square and marker.text.lstrip().startswith("("):
            return None
        return _numbers(marker.text)

    def ref_id(self, number: int) -> Optional[str]:
        """La voce di un numero: quella nota, o quella tra due note alla stessa distanza."""
        if number in self.doubtful:
            return None
        found = self.position.get(number)
        if found is None:
            i = bisect_left(self.numbers, number)
            above = self.numbers[i] if i < len(self.numbers) else None
            below = self.numbers[i - 1] if i else 0  # prima della 1 c'è l'inizio della lista
            if above is None:
                return None
            start = self.position[below] if below else -1
            if self.position[above] - start != above - below:
                return None
            found = start + number - below
        return self.ref_ids[found]

    def link(self, text: str, markers: Sequence[Marker]) -> Iterator[Callout]:
        """I richiami di una frase, uno per voce citata."""
        previous: Optional[tuple[int, Marker]] = None  # ultimo numero e il suo marcatore
        for marker in markers:
            numbers = self.read(marker)
            if numbers is None:
                yield from self.authors.link(marker)
                previous = None
                continue
            first = numbers[0][0]
            if previous and _ONLY_DASH.fullmatch(text[previous[1].end:marker.start]) and (
                    0 < first - previous[0] <= _LONGEST_RANGE):  # [9]–[12]
                for number in range(previous[0] + 1, first):
                    yield self._callout(number, previous[1].start, marker.end, marker)
            for low, high, start, end in numbers:
                span = (marker.start, marker.end) if len(numbers) == 1 else (
                    marker.start + start, marker.start + end)
                for number in range(low, high + 1):
                    yield self._callout(number, *span, marker)
            previous = numbers[-1][1], marker

    def _callout(self, number: int, start: int, end: int, marker: Marker) -> Callout:
        ref_id = self.ref_id(number)
        if ref_id is None:
            return Callout(start, end)
        return Callout(start, end, ref_id, BY_GROBID if ref_id == marker.target else BY_NUMBER)


def _increasing(votes: Mapping[int, tuple[int, int]]) -> dict[int, int]:
    """Numero → posizione, da numero → (posizione, voti): il gruppo con più voti tra quelli in cui
    le posizioni crescono coi numeri; gli altri sono errori."""
    best: dict[int, tuple[int, Optional[int]]] = {}  # voti fin lì, numero di prima
    for number in sorted(votes):
        position, count = votes[number]
        total, before = max(((best[last][0], last) for last in best
                             if votes[last][0] < position), default=(0, None))
        best[number] = total + count, before
    kept: dict[int, int] = {}
    number = max(best, key=lambda last: best[last][0], default=None)
    while number is not None:
        kept[number] = votes[number][0]
        number = best[number][1]
    return kept


# ============================================================================
# Bibliografia per autore e anno
# ============================================================================

_CITED_YEAR = re.compile(r"(?<!\w)((?:19|20)\d\d)([a-z]?)(?!\w)")
# Nel testo di una voce: non l'inizio di un id di arXiv, né delle pagine.
_WRITTEN_YEAR = re.compile(r"(?<![\w.:/\-–])((?:19|20)\d\d[a-z]?)(?!\w|[.:/\-–]+\d)")
_NAMES_BEFORE = re.compile(r"[^;()\[\]]*$")
_BETWEEN_NAMES = re.compile(r",|;|&|\band\b|\bet\s+al\b\.?")
_LEADING = re.compile(r"^(?:(?:see|also|cf|e\.?g|i\.?e|in|from|by|both)\b[\s.,:]*)+(?=\w)",
                      re.IGNORECASE)

# Fin dove arriva il primo autore nel testo di una voce («Tom B. Brown, ...», «OpenAI. 2023. ...»).
_FIRST_AUTHOR = re.compile(r"[,;:(]|&|\band\b|\bet\s+al\b|(?<=\w\w)\.\s")


def _plain(text: str) -> list[str]:
    """Le parole di un testo: minuscole, senza accenti né segni."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[\W_]+", " ", text).lower().split()


@dataclass(frozen=True)
class _Cited:
    """Un lavoro citato per autore e anno: intervallo nel richiamo, cognome del primo autore, altre
    parole che la voce deve avere (il resto del suo nome, i cognomi degli altri), anno, lettera."""

    start: int
    end: int
    surname: str
    words: frozenset[str]
    year: str
    letter: str

    @classmethod
    def read(cls, text: str) -> list[_Cited]:
        """I lavori di un richiamo, nessuno se mancano gli autori o l'anno.

        Conta tutto ciò che sta tra l'anno e quello di prima: di «J. Wang and M. Li (2020)» il primo
        autore è Wang, e chi leggesse solo «Li (2020)» lo darebbe a un altro.
        """
        found: list[_Cited] = []
        last = 0
        for year in _CITED_YEAR.finditer(text):
            before = text[last:year.start()].rstrip(" ,([")
            names = _NAMES_BEFORE.search(before)
            assert names is not None  # può essere vuoto
            start = last + names.start()
            start += len(text[start:]) - len(text[start:].lstrip(" ,"))
            last = year.end()
            who = _surnames(names[0])
            if who is None and found and not names[0].strip(" ,;"):  # «Li et al., 2020, 2021»
                who = found[-1].surname, found[-1].words
            if who:
                found.append(cls(start, year.end(), *who, year[1], year[2]))
        return found


def _surnames(text: str) -> Optional[tuple[str, frozenset[str]]]:
    """Cognome del primo autore e altre parole che la sua voce deve avere, da «Meta AI, Li, et al.»;
    None se non sono nomi. Il cognome è l'ultima parola di un nome."""
    people = []
    for name in _BETWEEN_NAMES.split(_LEADING.sub("", text.strip())):
        written = [word for word in name.split() if word.lower() != word]
        if not (written or people):  # «learnprompting»
            written = name.split()[-1:]
        words = [word for part in written for word in _plain(part) if len(word) > 1]
        if words:  # se no sono le iniziali di «Li, X.» o parole di contorno
            people.append(words)
    if not people:
        return None
    first, *others = people
    return first[-1], frozenset([*first, *(words[-1] for words in others)])


class _Authors:
    """Cognome del primo autore e anno → voce.

    GROBID cerca il cognome in tutto il testo della voce, quindi manda «Wei et al.» da «Wei-Lin
    Chiang»: qui deve essere quello del primo autore.
    """

    def __init__(self, entries: Sequence[Entry]) -> None:
        self.words = {entry.ref_id: {*_plain(entry.surname), *_plain(entry.raw)}
                      for entry in entries}
        self.written = {entry.ref_id: set(_WRITTEN_YEAR.findall(entry.raw)) for entry in entries}
        self.years = {entry.ref_id: entry.year for entry in entries}
        self.by_surname: dict[str, list[str]] = defaultdict(list)
        for entry in entries:
            first = _plain(_FIRST_AUTHOR.split(entry.raw, maxsplit=1)[0])
            names = [_plain(entry.surname), [word for word in first if len(word) > 1]]
            for surname in {words[-1] for words in names if words}:
                self.by_surname[surname].append(entry.ref_id)

    def link(self, marker: Marker) -> Iterator[Callout]:
        """I richiami di un marcatore, uno per lavoro citato."""
        works = _Cited.read(marker.text)
        if not works:
            # senza autore e anno ci si fida di GROBID, tranne che per dei numeri: qui sono
            # un'equazione, un elenco o un intervallo
            trusted = marker.target in self.words and not _NUMBERS.fullmatch(marker.text)
            yield self._callout(marker, marker.start, marker.end,
                                [marker.target] if trusted and marker.target else [])
        for work in works:
            start, end = (0, len(marker.text)) if len(works) == 1 else (work.start, work.end)
            yield self._callout(marker, marker.start + start, marker.start + end, self.find(work))

    @staticmethod
    def _callout(marker: Marker, start: int, end: int, found: Sequence[str]) -> Callout:
        if len(found) != 1:
            return Callout(start, end)
        return Callout(start, end, found[0], BY_GROBID if found[0] == marker.target else BY_AUTHOR)

    def find(self, cited: _Cited) -> list[str]:
        """Le voci che il richiamo può indicare."""
        named = [ref_id for ref_id in self.by_surname.get(cited.surname, [])
                 if self.words[ref_id] >= cited.words]
        if cited.letter:
            return [ref_id for ref_id in named
                    if cited.year + cited.letter in self.written[ref_id]]
        written = [ref_id for ref_id in named
                   if cited.year in {year[:4] for year in self.written[ref_id]}]
        # l'anno può comparire anche nel titolo o nella sede: prima vale quello della voce, se c'è
        return [ref_id for ref_id in named if self.years[ref_id] == int(cited.year) or (
            self.years[ref_id] is None and ref_id in written)] or written
