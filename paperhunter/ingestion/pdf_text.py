"""Il testo di un PDF con PyMuPDF, ripiego per quelli che GROBID rifiuta.

Solo paragrafi e frasi con la pagina: niente sezioni, richiami né bibliografia.
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf

from paperhunter.ingestion.sentences import split_sentences
from paperhunter.ingestion.tei_parser import NoText, ParsedDocument, Section, Sentence
from paperhunter.models import SectionRole

_MIN_TITLE = 6


def parse_pdf(pdf_path: str | Path) -> ParsedDocument:
    """Il documento, con ``parse_quality`` a ``fallback``.

    Raises:
        NoText: non è un PDF, non si apre, è cifrato o non ha testo.
    """
    try:
        with pymupdf.open(str(pdf_path)) as pdf:
            if not pdf.is_pdf or pdf.needs_pass:  # di solito una pagina HTML salvata come PDF
                raise NoText("PDF cifrato" if pdf.is_pdf else "non è un PDF")
            blocks = [(block[4], page.number + 1) for page in pdf
                      for block in page.get_text("blocks")]
    except (RuntimeError, pymupdf.mupdf.FzErrorBase) as exc:  # PDF rovinato
        raise NoText(f"PyMuPDF: {exc}") from exc
    # le parole spezzate a fine riga si ricuciono; un surrogato isolato non si può scrivere
    texts = [(" ".join(re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text).split())
              .encode("utf-8", "replace").decode(), page) for text, page in blocks]
    paragraphs: list[tuple[Sentence, ...]] = []
    count = 0
    for text, page in texts:
        spans = split_sentences(text)
        if spans:
            paragraphs.append(tuple(Sentence(f"s{count + i}", text[start:end], page)
                                    for i, (start, end) in enumerate(spans, start=1)))
            count += len(spans)
    if not paragraphs:
        raise NoText("PyMuPDF non trova testo")
    return ParsedDocument(
        title=next((text for text, _ in texts if len(text) >= _MIN_TITLE), ""),
        authors=(), year=None, parse_quality="fallback",
        sections=(Section((), SectionRole.OTHER, tuple(paragraphs)),),
    )
