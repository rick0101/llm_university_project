"""Quando due record descrivono lo stesso lavoro, e quale delle sue versioni si cita.

Un lavoro esce spesso più volte: su arXiv, in una conferenza, poi in una rivista. DBLP, Crossref e
arXiv danno un record per ogni uscita.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from difflib import SequenceMatcher
from functools import lru_cache
from os.path import commonprefix
from typing import Optional

from paperhunter.catalog.keys import to_ascii
from paperhunter.resolve.records import Record, identifier, title_form

SAME, NEAR = 0.95, 0.90
"""Somiglianza di due titoli che sono lo stesso, e di due che potrebbero esserlo."""

_NAMELESS = 0.96  # lo stesso titolo, a uno dei due manca il nome prima dei due punti
_KNOWN = 0.9  # parole dei nomi che devono essere le stesse
_KEPT = 50_000  # nomi e titoli già letti da tenere in memoria
_MAX_YEARS = 4  # tra la prima e l'ultima uscita di un lavoro

# «Qwen2 …» e «Qwen3 …», «GPT-4» e «GPT-4o», «… part I» e «… part II», «Sieve» e «Sieve++» sono
# lavori diversi.
_NUMBERS = re.compile(r"\d+[a-z]*|\+\+|\b(?:ii|iii|iv|vi|vii|viii|ix)\b")
# «CH3NH3PbI3» in un PDF può diventare «CH 3 NH 3 PbI 3».
_SUBSCRIPT = re.compile(r"(?<=[a-z]) +(?=\d)|(?<=\d) +(?=[a-z])")
# Il nome prima dei due punti. «Poster: …» o «Correction to: …» non è un nome: dice che è un'altra
# pubblicazione.
_NAME = re.compile(
    r"^\s*(?!(?:poster|demo|extended abstract|correct|corrig|errat|retract|addend|comment|repl"
    r"|respon)\w*\b)\S+(?:\s+\S+){0,2}?\s*:\s+(?=.{25})", re.IGNORECASE)
_LINKS = frozenset("a an and at by for from in of on the to via with".split())
_NOT_A_NAME = frozenset({"jr", "sr", "ii", "iii", "iv", "team", "group", "et", "al"})


def alike(one: str, other: str) -> float:
    """Quanto due titoli sono lo stesso, da 0 a 1: 0 se hanno numeri diversi, mai ``SAME`` se a uno
    manca una parola o ne ha un'altra («… with labels» e «… without labels»)."""
    if _numbers(one) != _numbers(other) and _numbers(one, True) != _numbers(other, True):
        return 0.0
    best = _ratio(one, other)
    short = [_NAME.sub("", title, count=1) for title in (one, other)]
    if (short[0] == one) != (short[1] == other):
        best = max(best, min(_NAMELESS, _ratio(*short)))
    return best


def _ratio(one: str, other: str) -> float:
    a, b = title_form(one), title_form(other)
    if not a or not b:
        return 0.0
    # Il confronto vero è lento: solo se la lunghezza e le lettere non lo escludono già.
    enough = NEAR * (len(a) + len(b)) / 2
    if min(len(a), len(b)) < enough or (_letters(a) & _letters(b)).total() < enough:
        return 0.0
    ratio = SequenceMatcher(None, *sorted((a, b)), autojunk=False).ratio()
    return ratio if ratio < SAME or a == b or _same_words(one, other) else NEAR


@lru_cache(maxsize=_KEPT)
def _letters(form: str) -> Counter[str]:
    return Counter(form)


def _same_words(one: str, other: str) -> bool:
    """Vero se le parole sono le stesse, salvo dove sono spezzate, una lettera e le congiunzioni."""
    a, b = (re.findall(r"[a-z0-9]+", to_ascii(title).lower()) for title in (one, other))
    return all(
        "".join(a[i:j]) == "".join(b[k:n]) or _nearly(*(
            "".join(word for word in words if word not in _LINKS) for words in (a[i:j], b[k:n])))
        for _, i, j, k, n in SequenceMatcher(None, a, b, autojunk=False).get_opcodes())


def _nearly(one: str, other: str) -> bool:
    """Vero se una parola è l'altra con una lettera in più, in meno o cambiata, non la prima:
    «unlabeled» non è «labeled»."""
    if one == other:
        return True
    start = len(commonprefix((one, other)))
    end = len(commonprefix((one[start:][::-1], other[start:][::-1])))
    longest = max(len(one), len(other))
    return start > 0 and longest > 3 and longest - start - end == 1


@lru_cache(maxsize=_KEPT)
def _numbers(title: str, joined: bool = False) -> str:
    """I numeri di un titolo; ``joined``: senza lo spazio fra un numero e una lettera."""
    title = to_ascii(title).lower()
    return "".join(_NUMBERS.findall(_SUBSCRIPT.sub("", title) if joined else title))


# ============================================================================
# Persone
# ============================================================================

@lru_cache(maxsize=_KEPT)
def _words(author: str) -> tuple[str, ...]:
    """Le parole di un nome, in lettere ASCII minuscole; nessuna se il nome non è latino."""
    words = (re.sub(r"[^a-z]", "", word) for word in re.split(r"[\s-]+", to_ascii(author).lower()))
    return tuple(word for word in words if word and word not in _NOT_A_NAME)


def same_person(one: str, other: str) -> bool:
    """Vero se il cognome di uno sta nel nome dell'altro e il resto non lo smentisce: «A. Zou»,
    «Zou Andy» e «Andy Zou», ma non «W. Zhang» e «Jie Zhang»."""
    a, b = _words(one), _words(other)
    for (*given, surname), whole in ((a, b), (b, a)) if a and b else ():
        if len(surname) > 1 and surname in whole:
            rest = list(whole)
            rest.remove(surname)
            if not given or any(_same_name(x, y) for x in given for y in rest):
                return True
    return False


def same_names(declared: Sequence[str], authors: Sequence[str]) -> bool:
    """Vero se i nomi dichiarati sono fatti con le parole di quegli autori, quasi tutte e quasi solo
    quelle, anche se le coppie non tornano: GROBID unisce a volte il nome di uno col cognome del
    vicino. Con meno di tre nomi, o con le sole iniziali, può essere un caso."""
    said, true = (Counter(word for name in names for word in _words(name) if len(word) > 1)
                  for names in (declared, authors))
    return (len(declared) > 2 and said.total() > len(declared)
            and (said & true).total() >= _KNOWN * max(said.total(), true.total()))


def _same_name(one: str, other: str) -> bool:
    """Vero se due nomi propri possono essere lo stesso; di due lettere possono essere iniziali."""
    return (one.startswith(other) or other.startswith(one)
            or (one[0] == other[0] and min(len(one), len(other)) <= 2))


def _same_people(one: Record, other: Record) -> bool:
    """Vero se gli autori sono gli stessi, in qualunque ordine e con qualcuno in più o in meno."""
    left = list(other.authors)
    for author in one.authors:
        if (same := next((x for x in left if same_person(author, x)), None)) is not None:
            left.remove(same)
    sizes = len(one.authors), len(other.authors)
    common = len(other.authors) - len(left)
    return common >= 0.8 * min(sizes) and 2 * common > max(sizes)


# ============================================================================
# Lavori
# ============================================================================

def same_work(one: Record, other: Record) -> bool:
    """Vero se i due record sono versioni dello stesso lavoro."""
    if ((one.arxiv_id and one.arxiv_id == other.arxiv_id) or (one.doi and one.doi == other.doi)):
        # Un identificatore solo può essere sbagliato: qualcos'altro deve concordare.
        return _same_people(one, other) or alike(one.title, other.title) >= NEAR
    if one.year and other.year and abs(one.year - other.year) > _MAX_YEARS:
        return False
    if one.kind in ("conference", "journal") and (
            (one.source, one.kind, one.venue) == (other.source, other.kind, other.venue)):
        return False  # la stessa sede non pubblica due volte un lavoro: è una rubrica
    return alike(one.title, other.title) >= SAME and _same_people(one, other)


def group(records: Iterable[Record]) -> list[tuple[Record, ...]]:
    """I lavori a cui appartengono i record, ognuno con le sue versioni dalla preferita."""
    works: list[list[Record]] = []
    for record in records:
        joined = [work for work in works if any(same_work(record, version) for version in work)]
        works = [work for work in works if work not in joined]
        works.append([record, *(version for work in joined for version in work)])
    return sorted(map(ordered, works), key=lambda work: _preference(work[0]))


def ordered(records: Iterable[Record]) -> tuple[Record, ...]:
    """Le versioni di un lavoro, dalla preferita: è quella che si cita."""
    return tuple(sorted(records, key=_preference))


def _preference(record: Record) -> tuple:
    """Prima le versioni con revisione, poi le fonti più curate, poi l'uscita più vecchia."""
    kinds = ("conference", "journal", "preprint", "other")
    return (max(1, kinds.index(record.kind)), ("dblp", "crossref", "arxiv").index(record.source),
            record.year or 9999, record.key)


def names_of(work: Sequence[Record]) -> list[str]:
    """Gli identificatori del lavoro, in forma normale: prima quello che ne diventa il ``work_id``.

    arXiv, poi DOI: esistono anche per chi non è in DBLP. Il DOI scritto su arXiv da un autore non è
    un identificatore: lo diventa se la fonte che lo registra dà lo stesso lavoro.
    """
    found: dict[str, list[str]] = {"arxiv": [], "doi": [], "dblp": []}
    for record in work:
        ids = {"arxiv": record.arxiv_id}
        if record.source != "arxiv":
            ids["doi"] = record.doi
        if record.source == "dblp":
            ids["dblp"] = record.key
        for scheme, value in ids.items():
            if name := identifier(scheme, value):  # il DOI di un preprint è il suo id arXiv
                found[name.partition(":")[0]].append(name)
    return list(dict.fromkeys(name for names in found.values() for name in names))


def first_public_date(work: Sequence[Record]) -> Optional[str]:
    """La data della prima uscita; None se non si sa: una versione senza data intera è di un anno
    prima, o manca quella di arXiv."""
    dates = [record.published for record in work if record.published]
    if not dates or (any(record.arxiv_id for record in work)
                     and not any(record.source == "arxiv" for record in work)):
        return None
    first = min(dates)
    return first if all(int(first[:4]) <= (record.year or 9999) for record in work) else None
