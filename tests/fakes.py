"""
Fake dei servizi dei contratti: uno per Protocol, in memoria e deterministici.

- ``FakeCatalog`` (``CatalogService``) e ``FakeResolver`` (``ResolverService``): tema identità;
- ``FakeCardService`` (``CardService``): tema testo;
- ``FakeRetrieval`` (``RetrievalService``): tema scrittura.

Servono agli altri test per non dipendere dal catalogo SQLite, dal resolver, dal
retrieval e dalle schede veri. Importano solo ``paperhunter.models`` e la libreria standard. Si
importano come ``tests.fakes`` (il conftest mette la radice della repo in ``sys.path``). Le prove
contro i Protocol stanno in ``tests/test_contracts_protocols.py``; ``FakeLLM`` e
``FakeEmbedder`` restano nel conftest.

``streamed`` dà a pezzi, come fa OpenRouter, la risposta intera che un test ha scritto.

``FakeRetrieval``, deterministico:
- ricerca per parole in comune tra la query e il testo del passaggio;
- ``fetch_passages`` ordina per ``(doc_id, order)``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from types import SimpleNamespace
from typing import Any, Literal, Optional

from paperhunter.models import (
    Card,
    DocId,
    EvidenceRef,
    PaperHit,
    PassageHit,
    PassagePayloadV4,
    ReasonCode,
    ResolutionLevel,
    ResolutionResult,
    WorkId,
    WorkRecord,
    parse_evidence_ref,
)

__all__ = ["FakeCatalog", "FakeResolver", "FakeCardService", "FakeRetrieval"]


# ============================================================================
# Identità: catalogo e resolver
# ============================================================================

class FakeCatalog:
    """Catalogo in memoria.

    Gli invarianti (citabile ⇔ ESATTO ⇔ ``bibtex_key``) valgono già in ``WorkRecord``.
    ``aliases`` mappa un alias (``doi:...``, ``arxiv:...``, una vecchia chiave) a un ``work_id``;
    la ricerca è per stringa esatta.
    """

    def __init__(
        self,
        works: Iterable[WorkRecord] = (),
        aliases: Optional[Mapping[str, str]] = None,
    ) -> None:
        self._works: dict[str, WorkRecord] = {}
        for work in works:
            if work.work_id in self._works:
                raise ValueError(f"work_id ripetuto: {work.work_id}")
            self._works[work.work_id] = work
        self._aliases: dict[str, str] = dict(aliases or {})

    def get_work(self, work_id: str) -> Optional[WorkRecord]:
        return self._works.get(work_id)

    def resolve_alias(self, alias: str) -> Optional[str]:
        return self._aliases.get(alias)

    def work_for_doc(self, doc_id: str) -> Optional[str]:
        for work in self._works.values():
            if doc_id in work.doc_ids:
                return work.work_id
        return None

    def work_for_key(self, key: str) -> Optional[str]:
        """``None`` se la chiave non esiste o l'opera non è ESATTA."""
        for work in self._works.values():
            if work.citable and work.bibtex_key == key:
                return work.work_id
        return None


class FakeResolver:
    """Resolver con una tabella fissa.

    ``table`` mappa una chiave di ricerca a un ``ResolutionResult``: ``"doi:<doi>"`` (minuscolo),
    ``"arxiv:<id>"``, oppure un testo grezzo o un titolo (minuscolo, senza spazi ai bordi).
    Si cerca nell'ordine doi, arXiv, testo grezzo, titolo; altrimenti ``NON_RISOLTO``/``MISS``.
    ``calls`` registra gli argomenti di ogni chiamata.
    """

    def __init__(self, table: Optional[Mapping[str, ResolutionResult]] = None) -> None:
        self._table: dict[str, ResolutionResult] = {
            self._norm(k): v for k, v in (table or {}).items()
        }
        self.calls: list[dict[str, object]] = []

    @staticmethod
    def _norm(text: str) -> str:
        return " ".join(text.split()).lower()

    def resolve(
        self,
        *,
        raw: Optional[str] = None,
        title: Optional[str] = None,
        authors: Sequence[str] = (),
        year: Optional[int] = None,
        doi: Optional[str] = None,
        arxiv_id: Optional[str] = None,
    ) -> ResolutionResult:
        self.calls.append(
            {
                "raw": raw,
                "title": title,
                "authors": tuple(authors),
                "year": year,
                "doi": doi,
                "arxiv_id": arxiv_id,
            }
        )
        keys: list[str] = []
        if doi:
            keys.append("doi:" + doi)
        if arxiv_id:
            keys.append("arxiv:" + arxiv_id)
        if raw:
            keys.append(raw)
        if title:
            keys.append(title)
        for key in keys:
            hit = self._table.get(self._norm(key))
            if hit is not None:
                return hit
        return ResolutionResult(level=ResolutionLevel.NON_RISOLTO, reason=ReasonCode.MISS)


# ============================================================================
# Testo: schede
# ============================================================================

# Limite di parole di ``method`` (validatore di ``cards.validators``).
METHOD_MAX_WORDS = 80


def _card_evidence(card: Card) -> list[str]:
    """Tutte le evidenze della scheda, in ordine di campo."""
    refs: list[str] = []
    for item in card.own_contributions:
        refs.extend(item.evidence)
    for item in card.own_results:
        refs.extend(item.evidence)
    for item in card.limitations:
        refs.extend(item.evidence)
    for item in card.artifacts:
        refs.extend(item.evidence)
    for item in card.reported_works:
        refs.extend(item.evidence)
    for item in card.future_work:
        refs.extend(item.evidence)
    for item in card.novelty_claims:
        refs.extend(item.evidence)
    return refs


class FakeCardService:
    """Servizio delle schede in memoria: una scheda per ``doc_id``.

    ``validate_card`` controlla solo due dei validatori veri: ``method`` di al più 80 parole
    e le evidenze tutte del documento della scheda.
    """

    def __init__(self, cards: Iterable[Card] = ()) -> None:
        self._cards: dict[str, Card] = {}
        for card in cards:
            if card.identity.doc_id in self._cards:
                raise ValueError(f"due schede per lo stesso doc_id {card.identity.doc_id!r}")
            self._cards[card.identity.doc_id] = card

    def build_card(self, doc_id: DocId) -> Card:
        """La scheda del documento; ``KeyError`` se manca (mai una scheda inventata)."""
        try:
            return self._cards[doc_id]
        except KeyError:
            raise KeyError(f"nessuna scheda per il doc_id {doc_id!r}") from None

    def validate_card(self, card: Card) -> list[str]:
        """Nomi dei validatori falliti; ``[]`` = scheda valida."""
        failed: list[str] = []
        if len(card.method.split()) > METHOD_MAX_WORDS:
            failed.append("method_max_words")
        doc_id = card.identity.doc_id
        if any(parse_evidence_ref(ref)[0] != doc_id for ref in _card_evidence(card)):
            failed.append("evidence_same_doc")
        return failed


# ============================================================================
# Scrittura: retrieval
# ============================================================================

_WORD_RE = re.compile(r"[a-z0-9]+")


def _words(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


def _overlap(query: str, passage: PassagePayloadV4) -> float:
    q = _words(query)
    if not q:
        return 0.0
    return len(q & _words(passage.text)) / len(q)


def _sort_key(p: PassagePayloadV4) -> tuple[str, int, str]:
    return (p.doc_id, p.order if p.order is not None else -1, p.chunk_id)


def _hits(passages: Iterable[PassagePayloadV4], score: float = 1.0) -> list[PassageHit]:
    return [PassageHit(passage=p, rank=i, score=score) for i, p in enumerate(passages, start=1)]


def _matches_filters(p: PassagePayloadV4, filters: Optional[Mapping[str, Any]]) -> bool:
    """I filtri di ``contracts.RetrievalService``."""
    has = {"category": p.category, "doc_id": [p.doc_id], "work_ids": [p.work_id],
           "section_role": [p.section_role]}
    for name, value in (filters or {}).items():
        if name == "year":
            low, high = value
            if p.year is None or p.year < (low or p.year) or p.year > (high or p.year):
                return False
        elif name not in has:
            raise ValueError(f"filtro sconosciuto: {name!r}")
        elif not set(has[name]) & set([value] if isinstance(value, str) else value):
            return False
    return True


class FakeRetrieval:
    """Retrieval in memoria su un elenco di ``PassagePayloadV4`` e di ``Card``."""

    def __init__(
        self,
        passages: Iterable[PassagePayloadV4] = (),
        cards: Iterable[Card] = (),
    ) -> None:
        self.passages: list[PassagePayloadV4] = sorted(passages, key=_sort_key)
        self.cards: dict[str, Card] = {c.identity.work_id: c for c in cards}

    # ------------------------------------------------------------------ ricerca

    def search_papers(
        self,
        queries: Sequence[str],
        filters: Optional[Mapping[str, Any]] = None,
        k: int = 40,
    ) -> list[PaperHit]:
        best: dict[str, tuple[float, str]] = {}
        for p in self.passages:
            if not _matches_filters(p, filters):
                continue
            score = max((_overlap(q, p) for q in queries), default=0.0)
            if score <= 0.0:
                continue
            if p.work_id not in best or score > best[p.work_id][0]:
                best[p.work_id] = (score, p.chunk_id)
        ranked = sorted(best.items(), key=lambda kv: (-kv[1][0], kv[0]))[:k]
        return [
            PaperHit(work_id=w, rank=i, score=s, best_chunk_id=c)
            for i, (w, (s, c)) in enumerate(ranked, start=1)
        ]

    def search_passages(
        self,
        query: str,
        work_ids: Optional[Sequence[WorkId]] = None,
        filters: Optional[Mapping[str, Any]] = None,
        k: int = 20,
        mmr: float = 0.7,
        max_per_paper: int = 3,
    ) -> list[PassageHit]:
        allowed = set(work_ids) if work_ids is not None else None
        scored = []
        for p in self.passages:
            if allowed is not None and p.work_id not in allowed:
                continue
            if not _matches_filters(p, filters):
                continue
            score = _overlap(query, p)
            if score > 0.0:
                scored.append((score, p))
        scored.sort(key=lambda sp: (-sp[0], _sort_key(sp[1])))
        per_paper: dict[str, int] = {}
        out: list[PassageHit] = []
        for score, p in scored:
            if per_paper.get(p.work_id, 0) >= max_per_paper:
                continue
            per_paper[p.work_id] = per_paper.get(p.work_id, 0) + 1
            out.append(PassageHit(passage=p, rank=len(out) + 1, score=score))
            if len(out) >= k:
                break
        return out

    def fetch_passages(
        self,
        chunk_ids: Optional[Sequence[str]] = None,
        sids: Optional[Sequence[EvidenceRef]] = None,
        work_ids: Optional[Sequence[WorkId]] = None,
        doc_ids: Optional[Sequence[DocId]] = None,
    ) -> list[PassageHit]:
        chunks = set(chunk_ids or ())
        refs = {parse_evidence_ref(r) for r in (sids or ())}
        works, documents = set(work_ids or ()), set(doc_ids or ())
        picked = [
            p
            for p in self.passages
            if p.chunk_id in chunks
            or p.work_id in works
            or p.doc_id in documents
            or any((p.doc_id, s) in refs for s in p.sids)
        ]
        return _hits(picked)

    # ------------------------------------------------------------------ schede

    def get_cards(
        self,
        work_ids: Sequence[WorkId],
        mode: Literal["compact", "full"] = "compact",
    ) -> list[Card]:
        return [self.cards[w] for w in work_ids if w in self.cards]


class Pieces(list):
    """I pezzi di una risposta; ``closed``: quante volte è stata chiusa."""

    closed = 0

    @property
    def response(self) -> Any:
        """La risposta HTTP da cui verrebbero."""
        return SimpleNamespace(stream=None)

    def close(self) -> None:
        self.closed += 1


def piece(text: Optional[str] = None, finish: Optional[str] = None, **fields: Any) -> Any:
    """Un pezzo di risposta, con una choice se c'è il testo o la fine."""
    choices = [SimpleNamespace(delta=SimpleNamespace(content=text), finish_reason=finish)]
    return SimpleNamespace(**{"model": None, "provider": None, "usage": None,
                              "choices": [] if text is None and finish is None else choices}
                           | fields)


def streamed(whole: Any) -> Any:
    """``whole`` a pezzi: il testo in due, la fine, e l'uso per ultimo. Ciò che non è una risposta
    resta com'è."""
    if not hasattr(whole, "choices"):
        return whole
    who = {name: getattr(whole, name, None) for name in ("model", "provider")}
    pieces = Pieces()
    for choice in whole.choices:
        text = choice.message.content or ""
        half = len(text) // 2
        pieces += [piece(text[:half], **who), piece(text[half:], **who),
                   piece(finish=choice.finish_reason, **who)]
    return Pieces([*pieces, piece(usage=getattr(whole, "usage", None), **who)])
