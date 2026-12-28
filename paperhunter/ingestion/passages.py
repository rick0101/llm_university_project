"""I passaggi di un documento, le unità dell'indice: frasi vicine, intere, in ordine di lettura.

Ogni frase del documento sta in un passaggio e in uno solo. Un passaggio non mette mai insieme due
sezioni di primo livello con titoli diversi né due ruoli; sottosezioni corte vicine ne condividono
uno, che ha come ``section_path`` i titoli comuni. Una didascalia sta da sola.

Su disco: ``<passages.dir>/<doc_id>.jsonl``, una riga ``passage/1`` per passaggio. Il file dipende
solo dal testo e dalle misure della config: ``work_id`` è sempre quello provvisorio del documento, e
quello vero, che cambia quando il lavoro è riconosciuto, lo mette chi legge
(``Catalog.work_for_doc``).
"""

from __future__ import annotations

import hashlib
import os
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Any, Optional

from paperhunter import corpora
from paperhunter.catalog.store import Catalog
from paperhunter.config import settings
from paperhunter.errors import DataError
from paperhunter.ingestion.tei_parser import ParsedDocument, Section, Sentence
from paperhunter.models import (
    Callout,
    DocId,
    PassagePayloadV4,
    SectionRole,
    Span,
    doc_work_id,
)
from paperhunter.utils.files import write_atomic
from paperhunter.utils.token_counter import estimate_tokens

# Da alzare quando cambiano le regole che fanno i passaggi: qui, in ``tei_parser``, ``headings``,
# ``callouts`` o ``pdf_text``. Il prossimo ingest li rifà tutti, dai TEI salvati.
RULES = 4

_ALONE = (SectionRole.CAPTION, SectionRole.TABLE)
# In token, quanto si è disposti a scostarsi dalle misure per non fare una di queste cose.
_JOIN_SECTIONS = 150
_CUT_PARAGRAPH = 50


def recipe() -> str:
    """Le regole e le misure con cui si fanno ora i passaggi."""
    sizes = settings.passages
    return f"{RULES}:{sizes.min_tokens}-{sizes.target_tokens}-{sizes.max_tokens}"


def build(document: ParsedDocument, doc_id: DocId) -> list[PassagePayloadV4]:
    """I passaggi del documento."""
    passages: list[PassagePayloadV4] = []
    for block in _blocks(document.sections):
        text, placed = _lay_out(block)
        for first, last in _cut(text, placed):
            inside = placed[first:last + 1]
            start = inside[0].start
            body = text[start:inside[-1].end]
            sids = [p.sentence.sid for p in inside]
            passages.append(PassagePayloadV4(
                chunk_id=_chunk_id(doc_id, sids[0], sids[-1]),
                doc_id=doc_id,
                work_id=doc_work_id(doc_id),
                section_path=_common([block[p.section].path for p in inside]),
                section_role=block[0].role,
                sids=sids,
                text=body,
                sent_spans=[Span(start=p.start - start, end=p.end - start) for p in inside],
                parse_quality=document.parse_quality,
                callouts=[Callout(start=p.start - start + c.start, end=p.start - start + c.end,
                                  ref_local_id=c.ref_id, sid=p.sentence.sid)
                          for p in inside for c in p.sentence.callouts if c.ref_id],
                order=len(passages),
                n_tokens=estimate_tokens(body),
                content_sha=hashlib.sha256(body.encode()).hexdigest(),
            ))
    return passages


def _chunk_id(doc_id: DocId, first: str, last: str) -> str:
    return hashlib.sha256(f"{doc_id}|{first}|{last}".encode()).hexdigest()[:16]


def _common(paths: Sequence[tuple[str, ...]]) -> list[str]:
    """I titoli che tutte le sezioni hanno in comune."""
    return list(os.path.commonprefix(paths))


# ============================================================================
# Taglio
# ============================================================================

@dataclass(frozen=True)
class _Placed:
    """Una frase al suo posto nel testo del blocco. ``ends``: chiude un paragrafo."""

    sentence: Sentence
    section: int
    start: int
    end: int
    ends: bool


def _blocks(sections: Sequence[Section]) -> Iterator[list[Section]]:
    """Le sezioni consecutive che possono stare in uno stesso passaggio."""
    def key(numbered: tuple[int, Section]) -> tuple:
        index, section = numbered
        return section.role, section.path[:1], index if section.role in _ALONE else None

    for _, group in groupby(enumerate(sections), key):
        # Un pezzo di testo senza titolo continua la sezione di prima: insieme sono una sola.
        yield [Section(path, role, tuple(p for part in parts for p in part.paragraphs))
               for (path, role), parts in groupby(
                   (section for _, section in group), lambda part: (part.path, part.role))]


def _lay_out(block: Sequence[Section]) -> tuple[str, list[_Placed]]:
    """Il testo del blocco: uno spazio tra due frasi, una riga vuota tra due paragrafi."""
    parts: list[str] = []
    placed: list[_Placed] = []
    length = 0
    for index, section in enumerate(block):
        for paragraph in section.paragraphs:
            for number, sentence in enumerate(paragraph, start=1):
                between = "" if not parts else "\n\n" if number == 1 else " "
                start = length + len(between)
                length = start + len(sentence.text)
                parts += between, sentence.text
                placed.append(_Placed(sentence, index, start, length, number == len(paragraph)))
    return "".join(parts), placed


def _cut(text: str, placed: Sequence[_Placed]) -> Iterator[tuple[int, int]]:
    """Prima e ultima frase di ogni passaggio, col taglio che si scosta meno dalle misure.

    Oltre ``max_tokens`` va solo una frase che da sola è più lunga.
    """
    sizes = settings.passages
    best = [0]  # costo del miglior taglio delle prime n frasi
    begins = [0]  # dove comincia il suo ultimo passaggio
    for last, end in enumerate(placed):
        cut = 0 if end.ends else _CUT_PARAGRAPH
        found = None
        for first in range(last, -1, -1):
            tokens = estimate_tokens(text[placed[first].start:end.end])
            if tokens > sizes.max_tokens and first < last:
                break
            cost = (best[first] + cut + max(0, sizes.min_tokens - tokens)
                    + max(0, tokens - sizes.target_tokens)
                    + _JOIN_SECTIONS * (end.section - placed[first].section))
            if found is None or cost < found[0]:
                found = cost, first
        best.append(found[0])
        begins.append(found[1])
    cuts = []
    last = len(placed)
    while last:
        cuts.append((begins[last], last - 1))
        last = begins[last]
    yield from reversed(cuts)


# ============================================================================
# Su disco
# ============================================================================

def path_of(doc_id: DocId) -> Path:
    """Dove stanno i passaggi di un documento."""
    return Path(settings.passages.dir) / f"{doc_id}.jsonl"


def save(doc_id: DocId, passages: Sequence[PassagePayloadV4]) -> str:
    """Scrive i passaggi di un documento al posto di quelli di prima e rende ciò che ha scritto."""
    text = "".join(f"{passage.to_json()}\n" for passage in passages)
    write_atomic(path_of(doc_id), text.encode())
    return text


def load(doc_id: DocId) -> list[PassagePayloadV4]:
    """I passaggi di un documento come li ha scritti l'ingest."""
    with open(path_of(doc_id), "rb") as lines:
        return [PassagePayloadV4.from_json(line) for line in lines]


def ready(catalog: Catalog, sample: Optional[int] = None) -> list[dict[str, Any]]:
    """I documenti ``done`` coi passaggi al loro posto: ``doc_id``, lavoro, titolo, anno, categoria.

    ``sample``: solo tanti documenti, sempre gli stessi e presi a turno da ogni categoria.

    Raises:
        DataError: passaggi diversi da quelli che ha scritto l'ingest.
    """
    if problems := verify(catalog):
        raise DataError(f"passaggi diversi da quelli dell'ingest in {len(problems)} documenti "
                        f"({problems[0]}): rifalli con «{corpora.command('ingest --force')}»")
    rows = [{**dict(row), "category": catalog.category_of(row["doc_id"])}
            for row in catalog._query(
                "SELECT doc_id, work_id, title, year FROM documents JOIN works USING (work_id) "
                "WHERE status = 'done' ORDER BY doc_id")]
    turns: Counter = Counter()
    order = []
    for row in rows:
        order.append((turns[row["category"]], row["doc_id"]))
        turns[row["category"]] += 1
    chosen = {doc_id for _, doc_id in sorted(order)[:sample]}
    return [row for row in rows if row["doc_id"] in chosen]


def verify(catalog: Catalog) -> list[str]:
    """I documenti ``done`` il cui file di passaggi non è quello che l'ingest ha scritto."""
    problems = []
    for row in catalog._query(
        "SELECT d.doc_id, s.output_sha256 FROM documents d LEFT JOIN doc_stages s "
        "ON s.doc_id = d.doc_id AND s.stage = 'passages' WHERE d.status = 'done' ORDER BY d.doc_id"
    ):
        try:
            content = path_of(row["doc_id"]).read_bytes()
        except OSError:
            content = None
        if content is None or hashlib.sha256(content).hexdigest() != row["output_sha256"]:
            problems.append(f"documento {row['doc_id'][:16]}: passaggi "
                            f"{'mancanti o illeggibili' if content is None else 'cambiati'}")
    return problems
