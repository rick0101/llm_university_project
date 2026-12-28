"""Chiave BibTeX della v4 e forma normale degli identificatori.

La chiave è ``Cognome_Anno_Parola_h6`` con ``h6`` = primi 6 esadecimali di sha256(``work_id``):
dipende solo dal lavoro, non dall'ordine d'ingest né dagli altri lavori. La emette il catalogo
una volta sola, alla prima risoluzione ESATTA (``Catalog.key_for``). ``doc_id_of`` dà l'identità di
un PDF: il suo contenuto.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path

from paperhunter.errors import CatalogError
from paperhunter.models import DocId

# Lettere che la scomposizione Unicode non riduce ad ASCII.
_TRANSLITERATION = str.maketrans({
    "ß": "ss", "ẞ": "SS", "æ": "ae", "Æ": "Ae", "œ": "oe", "Œ": "Oe", "ø": "o", "Ø": "O",
    "ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "ð": "d", "Ð": "D", "þ": "th", "Þ": "Th",
    "ħ": "h", "Ħ": "H", "ı": "i", "ŋ": "n", "Ŋ": "N",
})

# Parole che non distinguono un titolo: funzionali, più quelle comuni a tutto il corpus.
_SKIP_WORDS = frozenset(
    "a an and are as at be been being between by can could did do does for from had has have how "
    "in into is it its may might more most not of on or our should that the their this through to "
    "toward towards via vs was we were what when where which who why will with would you your "
    "ai artificial intelligence language large llm llms model models".split()
)
_NAME_SUFFIXES = frozenset({"jr", "sr", "ii", "iii", "iv"})
_MAX_PART = 30

_ARXIV_ID = re.compile(r"(?:\d{4}\.\d{4,5}|[a-z-]+/\d{7})")
_SCHEME = re.compile(r"(arxiv|doi|dblp|doc|pdf|ref):(.*)", re.IGNORECASE | re.DOTALL)


def doc_id_of(file: str | Path) -> DocId:
    """Il ``doc_id`` di un PDF: sha256 dei suoi byte. ``OSError`` se non si legge."""
    digest = hashlib.sha256()
    with open(file, "rb") as pdf:
        while block := pdf.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def to_ascii(text: str) -> str:
    """Testo in ASCII: traslitterazione (ß → ss, ø → o), poi via accenti e altri segni."""
    decomposed = unicodedata.normalize("NFKD", text.translate(_TRANSLITERATION))
    return decomposed.encode("ascii", "ignore").decode("ascii")


def bare(text: str) -> str:
    """Un testo per confrontarlo: solo lettere e cifre, di qualunque alfabeto, senza accenti né
    legature, che in un PDF sono spesso segni a parte («Poincar´e»). Di un file si dà il nome senza
    estensione: un punto può essere quello di «PM2.5», e qui non si taglia."""
    letters = unicodedata.normalize("NFKD", text.translate(_TRANSLITERATION).casefold())
    return re.sub(r"[\W_]+", "", letters)


def surname(author: str) -> str:
    """Cognome da ``Nome Cognome`` o ``Cognome, Nome``.

    Ignora il numero degli omonimi di DBLP (``Wei Li 0001``) e i suffissi (``Jr.``, ``III``);
    ``Anon`` se il nome non ha lettere latine.
    """
    name = author.split(",")[0] if "," in author else author
    tokens = [re.sub(r"[^A-Za-z]", "", to_ascii(token)) for token in name.split()]
    tokens = [token for token in tokens if token]
    while len(tokens) > 1 and tokens[-1].lower() in _NAME_SUFFIXES:
        tokens.pop()
    if not tokens:
        return "Anon"
    surname = "".join(tokens) if "," in author else tokens[-1]
    return surname[0].upper() + surname[1:]


def family(author: str) -> str:
    """Un autore per un confronto: il cognome, o il nome intero se non ha lettere latine. Sta in un
    testo passato da ``bare``."""
    return bare(author) if (name := surname(author)) == "Anon" else name.lower()


def _title_word(title: str) -> str:
    """Prima parola del titolo che dice qualcosa; altrimenti la prima parola."""
    words = re.findall(r"[A-Za-z][A-Za-z0-9]*", re.sub(r"[{}]", "", to_ascii(title)))
    if not words:
        return "Paper"
    word = next((w for w in words if len(w) >= 3 and w.lower() not in _SKIP_WORDS), words[0])
    return word[0].upper() + word[1:]


def make_key(
    work_id: str, *, authors: Sequence[str], year: int, title: str, digest_len: int = 6
) -> str:
    """Chiave di un lavoro ESATTO; ``digest_len`` si allunga solo se la chiave è già presa."""
    if not authors or not authors[0].strip():
        raise CatalogError(f"{work_id}: chiave BibTeX senza autori")
    if year is None:
        raise CatalogError(f"{work_id}: chiave BibTeX senza anno")
    digest = hashlib.sha256(work_id.encode("utf-8")).hexdigest()[:digest_len]
    return f"{surname(authors[0])[:_MAX_PART]}_{year}_{_title_word(title)[:_MAX_PART]}_{digest}"


def normalize_id(value: str) -> str:
    """Forma normale di un identificatore con schema; un testo senza schema noto (una vecchia
    chiave BibTeX) resta com'è, senza spazi ai bordi.

    ``doi:`` è minuscolo e senza ``https://doi.org/``; il DOI di arXiv
    (``10.48550/arXiv.<id>``) diventa ``arxiv:<id>``; ``arxiv:`` è senza versione e, negli id
    vecchi, senza sottoclasse (``cs.CL/0205999`` → ``cs/0205999``). ``CatalogError`` per un
    identificatore arXiv o DOI malformato e per l'URL di un record DBLP al posto della chiave.
    """
    text = value.strip()
    match = _SCHEME.fullmatch(text)
    if match is None:
        return text
    scheme, rest = match.group(1).lower(), match.group(2).strip()
    if scheme == "doi":
        rest = re.sub(r"^(?:https?://)?(?:dx\.)?doi\.org/", "", rest.lower())
        if not re.fullmatch(r"10\.\d{4,9}/\S+", rest):
            raise CatalogError(f"DOI non valido: {value!r}")
        if not rest.startswith("10.48550/arxiv."):
            return f"doi:{rest}"
        scheme, rest = "arxiv", rest.removeprefix("10.48550/arxiv.")
    if scheme == "arxiv":
        rest = re.sub(r"\.[a-z-]+(?=/)", "", re.sub(r"v\d+$", "", rest.lower()))
        if not _ARXIV_ID.fullmatch(rest):
            raise CatalogError(f"identificatore arXiv non valido: {value!r}")
    if scheme == "dblp" and "://" in rest:
        raise CatalogError(f"serve la chiave DBLP, non l'URL: {value!r}")
    return f"{scheme}:{rest}"
