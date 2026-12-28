"""Dal TEI di GROBID al documento: sezioni, frasi con ``sid``, richiami e bibliografia.

Le frasi si numerano in ordine di lettura: abstract, corpo, didascalie, appendici. Lo stesso TEI dà
sempre gli stessi ``sid``; un TEI rifatto (altra versione di GROBID, altri parametri) può darne di
diversi, e ciò che li cita va rifatto. Restano fuori note a piè di pagina, formule, celle delle
tabelle e ringraziamenti.

Il documento è un valore in memoria: su disco c'è il TEI (``tei_store``).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from typing import Literal, Optional

from lxml import etree

from paperhunter.catalog.keys import normalize_id
from paperhunter.errors import CatalogError
from paperhunter.ingestion.callouts import Callout, Entry, Marker, link
from paperhunter.ingestion.headings import Heading, locate
from paperhunter.ingestion.sentences import split_sentences
from paperhunter.models import SectionRole, Sid

_NS = {"t": "http://www.tei-c.org/ns/1.0"}
_T = "{http://www.tei-c.org/ns/1.0}"
_XML_ID = "{http://www.w3.org/XML/1998/namespace}id"
_YEAR = re.compile(r"(?:19|20)\d\d")
# «arXiv:2301.00001», «arXiv preprint 2301.00001», «ArXiv, abs/2301.00001», gli URL, gli id vecchi.
_ARXIV = re.compile(
    r"arxiv\D{0,30}?(\d{4}\.\d{4,5}|\b(?:astro-ph|cmp-lg|cond-mat|cs|gr-qc|hep-(?:ex|lat|ph|th)|"
    r"math(?:-ph)?|nlin|nucl-(?:ex|th)|physics|q-bio|quant-ph|stat)(?:\.[a-z-]+)?/\d{7})(?!\d)",
    re.IGNORECASE)


class NoText(Exception):
    """Un TEI valido senza nemmeno una frase (di solito un PDF di sole immagini)."""


@dataclass(frozen=True)
class Sentence:
    """Una frase: testo con gli spazi normalizzati, pagina, richiami."""

    sid: Sid
    text: str
    page: Optional[int] = None
    callouts: tuple[Callout, ...] = ()


@dataclass(frozen=True)
class Section:
    """Una sezione, l'abstract o una didascalia: titoli dalla radice, ruolo, paragrafi di frasi."""

    path: tuple[str, ...]
    role: SectionRole
    paragraphs: tuple[tuple[Sentence, ...], ...]


@dataclass(frozen=True)
class Reference:
    """Una voce della bibliografia. ``kind`` è ``url`` per una pagina web: ha un indirizzo ma non
    una sede né un DOI o un arXiv."""

    ref_id: str
    kind: Literal["paper", "url"]
    title: Optional[str] = None
    authors: tuple[str, ...] = ()
    surname: str = ""
    year: Optional[int] = None
    venue: Optional[str] = None
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    url: Optional[str] = None
    raw: Optional[str] = None


@dataclass(frozen=True)
class ParsedDocument:
    """Ciò che si sa di un documento dal suo solo PDF."""

    title: str
    authors: tuple[str, ...]
    year: Optional[int]
    sections: tuple[Section, ...]
    references: tuple[Reference, ...] = ()
    parse_quality: Literal["tei", "fallback"] = "tei"
    # Quelli stampati nel PDF, per esempio sul bordo della prima pagina di un preprint.
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None

    def sentences(self) -> Iterator[Sentence]:
        """Le frasi, in ordine di ``sid``."""
        for section in self.sections:
            for paragraph in section.paragraphs:
                yield from paragraph

    def to_json(self) -> str:
        """Forma stabile, per l'impronta dello stadio."""
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True)


def parse_tei(tei: bytes) -> ParsedDocument:
    """Il documento descritto da un TEI.

    Raises:
        etree.XMLSyntaxError: non è XML.
        NoText: non c'è nessuna frase.
    """
    root = etree.fromstring(tei, etree.XMLParser(
        huge_tree=True, resolve_entities=False, no_network=True, remove_comments=True))
    references = tuple(_reference(el, i) for i, el in enumerate(
        root.iterfind(".//t:text//t:listBibl/t:biblStruct", _NS)))
    drafts = [draft for draft in _drafts(root) if draft.paragraphs]
    raw = [sentence for draft in drafts for paragraph in draft.paragraphs for sentence in paragraph]
    if not raw:
        raise NoText("il TEI non ha testo")
    linked = link([(sentence.text, sentence.markers) for sentence in raw], [
        Entry(ref.ref_id, ref.surname, ref.year, ref.raw or "") for ref in references])
    numbered = iter([Sentence(f"s{i}", sentence.text, sentence.page, callouts)
                     for i, (sentence, callouts) in enumerate(zip(raw, linked), start=1)])
    header = root.find("t:teiHeader", _NS)
    if header is None:
        header = etree.Element("vuoto")
    doi, arxiv_id = _printed(header.iterfind(".//t:sourceDesc//t:idno", _NS))
    return ParsedDocument(
        title=_text(header.find(".//t:titleStmt/t:title", _NS)),
        authors=tuple(name for name, _ in _people(
            header.iterfind(".//t:sourceDesc//t:author", _NS))),
        year=_year(header.find(".//t:date[@type='published']", _NS)),
        sections=tuple(Section(draft.path, draft.role, tuple(
            tuple(next(numbered) for _ in paragraph) for paragraph in draft.paragraphs))
            for draft in drafts),
        references=references,
        doi=doi,
        arxiv_id=arxiv_id,
    )


# ============================================================================
# Testo
# ============================================================================

@dataclass(frozen=True)
class _Raw:
    """Una frase non ancora numerata, coi richiami come li dà GROBID."""

    text: str
    page: Optional[int] = None
    markers: tuple[Marker, ...] = ()


@dataclass(frozen=True)
class _Draft:
    path: tuple[str, ...]
    role: SectionRole
    paragraphs: list[list[_Raw]]


def _drafts(root: etree._Element) -> Iterator[_Draft]:
    """Abstract, corpo, didascalie e appendici, in ordine di lettura."""
    abstract = root.find(".//t:profileDesc/t:abstract", _NS)
    if abstract is not None:
        yield _Draft(("Abstract",), SectionRole.ABSTRACT, _paragraphs(abstract.iter(f"{_T}p")))
    body = root.find("t:text/t:body", _NS)
    annexes = root.findall("t:text/t:back//t:div[@type='annex']", _NS)
    divs = [(div, False) for div in (_divs(body) if body is not None else ())]
    divs += [(div, True) for annex in annexes for div in _divs(annex)]
    heads = [div.find("t:head", _NS) for div, _ in divs]
    places = iter(locate([
        Heading(_text(head), head.get("n"), in_back)
        for head, (_, in_back) in zip(heads, divs) if head is not None and _text(head)]))
    path: tuple[str, ...] = ()
    role = SectionRole.OTHER
    captions: Optional[list[_Draft]] = list(_captions(root))
    for head, (div, in_back) in zip(heads, divs):
        if in_back and captions is not None:
            yield from captions
            captions, path, role = None, (), SectionRole.APPENDIX
        if head is not None and _text(head):  # senza titolo continua la sezione di prima
            place = next(places)
            path, role = place.path, place.role
        yield _Draft(path, role, _paragraphs(div.iterfind("t:p", _NS)))
    yield from captions or ()


def _divs(container: etree._Element) -> Iterator[etree._Element]:
    """Un contenitore e i suoi ``div``, a ogni profondità, nell'ordine del testo."""
    yield container
    for div in container.iterfind("t:div", _NS):
        yield from _divs(div)


# Etichetta ripetuta in testa a una didascalia: «Figure 3.», «Table II:».
_CAPTION_LABEL = re.compile(
    r"(?i:fig(?:ure)?|table|algorithm|listing)\b\.?\s*(?:(?:[A-Z]?[.\d]*\d[a-z]?|[IVXL]+)\b)?"
    r"\s*[.:|]*\s*")


def _captions(root: etree._Element) -> Iterator[_Draft]:
    """Le didascalie: il titolo della sezione è l'etichetta («Figure 3»)."""
    for figure in root.iterfind("t:text//t:figure", _NS):
        table = figure.get("type") == "table"
        label = _text(figure.find("t:label", _NS)).strip(" .:")
        paragraphs = _paragraphs(figure.iterfind("t:figDesc//t:p", _NS))
        head = _text(figure.find("t:head", _NS))
        if label_there := _CAPTION_LABEL.match(head):
            head = head[label_there.end():]
        # GROBID a volte lascia lì l'inizio della didascalia; se no sono pezzi della figura
        if len(re.findall(r"[^\W\d_]{2,}", head)) > 2:
            paragraphs.insert(0, [_Raw(head)])
        kind = "Table" if table else "Figure"
        yield _Draft((f"{kind} {label}".strip(),),
                     SectionRole.TABLE if table else SectionRole.CAPTION, paragraphs)


def _paragraphs(elements: Iterator[etree._Element]) -> list[list[_Raw]]:
    return [found for found in map(_paragraph, elements) if found]


def _paragraph(element: etree._Element) -> list[_Raw]:
    """Le frasi di un ``<p>``: quelle di GROBID, o divise qui se non le ha segnate tutte."""
    marked = [_sentence(s) for s in element.iterfind("t:s", _NS)]
    whole = _sentence(element)
    if len("".join(s.text for s in marked).replace(" ", "")) == len(whole.text.replace(" ", "")):
        return [s for s in marked if s.text]
    return [_Raw(whole.text[start:end], whole.page, tuple(
        Marker(m.start - start, m.end - start, m.text, m.target)
        for m in whole.markers if start <= m.start and m.end <= end))
        for start, end in split_sentences(whole.text, [(m.start, m.end) for m in whole.markers])]


def _sentence(element: etree._Element) -> _Raw:
    """Testo di un elemento con gli spazi normalizzati e i richiami al loro posto."""
    parts: list[str] = []
    spans: list[tuple[int, int, Optional[str]]] = []
    length = 0

    def add(text: Optional[str]) -> None:
        nonlocal length
        if text:
            # uno spazio solo, mai in testa: lo spazio va tolto se prima ce n'è già uno
            clean = re.sub(r"\s+", " ", text)
            if clean[0] == " " and (not parts or parts[-1][-1] == " "):
                clean = clean[1:]
            if clean:
                parts.append(clean)
                length += len(clean)

    def visit(node: etree._Element) -> None:
        add(node.text)
        for child in node:
            start = length
            visit(child)
            if child.tag == f"{_T}ref" and child.get("type") == "bibr":
                spans.append((start, length, (child.get("target") or "").removeprefix("#") or None))
            add(child.tail)

    visit(element)
    text = "".join(parts)
    markers = []
    for start, end, target in spans:
        while start < end and text[start] == " ":
            start += 1
        while start < end and text[end - 1] == " ":
            end -= 1
        if start < end:
            markers.append(Marker(start, end, text[start:end], target))
    return _Raw(text.rstrip(), _page(element), tuple(markers))


def _text(element: Optional[etree._Element]) -> str:
    return " ".join("".join(element.itertext()).split()) if element is not None else ""


def _page(element: etree._Element) -> Optional[int]:
    """La prima pagina delle coordinate (``pagina,x,y,larghezza,altezza;...``)."""
    first = (element.get("coords") or "").partition(",")[0]
    return int(first) if first.isdecimal() else None


# ============================================================================
# Persone, date, bibliografia
# ============================================================================

def _people(authors: Iterator[etree._Element]) -> list[tuple[str, str]]:
    """(nome intero, cognome) degli autori che hanno un nome."""
    people = []
    for author in authors:
        person = author.find("t:persName", _NS)
        if person is not None:
            surname = _text(person.find("t:surname", _NS))
            names = [_text(el) for el in person.iterfind("t:forename", _NS)]
            if full := " ".join(part for part in (*names, surname) if part):
                people.append((full, surname))
    return people


def _year(date: Optional[etree._Element]) -> Optional[int]:
    if date is None:
        return None
    match = _YEAR.match(date.get("when") or "") or _YEAR.search(_text(date))
    return int(match[0]) if match else None


def _reference(element: etree._Element, index: int) -> Reference:
    analytic, monograph = element.find("t:analytic", _NS), element.find("t:monogr", _NS)
    nodes = [node for node in (analytic, monograph) if node is not None]
    titles = [(node is analytic, title.get("level"), text) for node in nodes
              for title in node.iterfind("t:title", _NS) if (text := _text(title))]
    title = next((text for own, level, text in titles if own or level != "j"), None)
    venue = next((text for own, _, text in titles if not own and text != title), None)
    people = next((found for node in nodes
                   if (found := _people(node.iterfind("t:author", _NS)))), [])
    raw = _text(element.find("t:note[@type='raw_reference']", _NS)) or None
    links = [target for ptr in element.iter(f"{_T}ptr") if (target := ptr.get("target"))]
    doi, arxiv = _printed(element.iter(f"{_T}idno"), links, raw or "")
    url = links[0] if links else None
    return Reference(
        ref_id=element.get(_XML_ID) or f"b{index}",
        kind="url" if url and not (doi or arxiv or venue) else "paper",
        title=title,
        authors=tuple(name for name, _ in people),
        surname=people[0][1] or people[0][0] if people else "",
        year=_year(element.find("t:monogr/t:imprint/t:date", _NS)),
        venue=venue, doi=doi, arxiv_id=arxiv, url=url, raw=raw,
    )


def _printed(idnos: Iterable[etree._Element], links: Sequence[str] = (),
             raw: str = "") -> tuple[Optional[str], Optional[str]]:
    """DOI e id arXiv di un lavoro, da ciò che ne scrive GROBID; None quello che non c'è."""
    written = [(idno.get("type") or "", _text(idno)) for idno in idnos]
    dois = [_identifier("doi", text) for text in (
        *(text for kind, text in written if kind == "DOI"),
        *(target for target in links if "doi.org/" in target))]
    names = (*(_identifier("arxiv", f"arXiv:{text}") for kind, text in written if kind == "arXiv"),
             *dois, *(_identifier("arxiv", text) for text in (*links, raw)))
    return tuple(next((name.removeprefix(scheme) for name in found
                       if name and name.startswith(scheme)), None)
                 for scheme, found in (("doi:", dois), ("arxiv:", names)))


def _identifier(scheme: Literal["arxiv", "doi"], text: str) -> Optional[str]:
    """L'identificatore in forma normale, None se non ce n'è uno valido."""
    if scheme == "arxiv":
        match = _ARXIV.search(text)
        if match is None:
            return None
        text = match[1]
    try:
        return normalize_id(f"{scheme}:{text.rstrip(' .,;')}")
    except CatalogError:
        return None
