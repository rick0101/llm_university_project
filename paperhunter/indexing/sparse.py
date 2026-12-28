"""BM25 come vettori sparsi: un termine è una dimensione, il suo peso nel testo il valore.

Qui si calcola la parte di BM25 che dipende dal solo testo (quante volte c'è il termine, quanto è
lungo il testo); la rarità dei termini (IDF) la mette Qdrant quando si cerca, perché cambia con ciò
che c'è nell'indice. Per la stessa ragione la lunghezza media è una costante: calcolata sul corpus,
ogni documento aggiunto sposterebbe i pesi di tutti gli altri.

Cambiare qualcosa qui cambia i vettori: va alzato ``vector_index.SCHEMA``, che rifà l'indice.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from functools import lru_cache

from nltk.stem.porter import PorterStemmer
from qdrant_client.models import SparseVector

K1 = 1.2
B = 0.75
MEAN_TERMS = 127  # termini di un passaggio, in media: misurati su 18.224, di 383 paper

_WORD = re.compile(r"[^\W_]+(?:-[^\W_]+)*")
# I PDF scrivono il trattino di «GPT-4» in molti modi; quello di andata a capo non è un trattino.
_HYPHENS = str.maketrans(dict.fromkeys("\u2010\u2012\u2013\u2212", "-") | {"\u00ad": None})
_STOPWORDS = frozenset("""
    a about above after again against al all also although am an and any are as at be because been
    before being below between both but by can cannot could did do does doing down during each et
    few for from further had has have having he hence her here hers herself him himself his how
    however i if in into is it its itself just may me might more most must my myself no nor not of
    off on once only or other our ours ourselves out over own same shall she should so some such
    than that the their theirs them themselves then there therefore these they this those through
    thus to too under until up very was we were what when where which while who whom why will with
    would yet you your yours yourself yourselves
""".split())
_stem = lru_cache(maxsize=None)(PorterStemmer().stem)


def terms(text: str) -> list[str]:
    """I termini di un testo, nell'ordine. Una parola col trattino vale intera e a pezzi:
    «prompt-injection» si trova anche cercando «prompt injection». Le cifre da sole restano: sono la
    versione di un modello."""
    found = []
    for word in _WORD.findall(unicodedata.normalize("NFKC", text).translate(_HYPHENS).casefold()):
        parts = word.split("-")
        for part in parts if len(parts) == 1 else (word, *parts):
            if (len(part) > 1 or part.isdigit()) and part not in _STOPWORDS:
                found.append(_stem(part))
    return found


def encode(text: str) -> SparseVector:
    """Il vettore di un testo da indicizzare."""
    found = terms(text)
    length = K1 * (1 - B + B * len(found) / MEAN_TERMS)
    return _vector({index: count * (K1 + 1) / (count + length)
                    for index, count in Counter(map(_index, found)).items()})


def encode_query(text: str) -> SparseVector:
    """Il vettore di una domanda: ogni termine conta uno."""
    return _vector({_index(term): 1.0 for term in terms(text)})


def _index(term: str) -> int:
    return int.from_bytes(hashlib.blake2b(term.encode(), digest_size=4).digest(), "big")


def _vector(weights: dict[int, float]) -> SparseVector:
    indices = sorted(weights)
    return SparseVector(indices=indices, values=[weights[index] for index in indices])
