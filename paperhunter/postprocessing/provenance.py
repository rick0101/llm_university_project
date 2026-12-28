"""
Da dove viene ogni citazione di un survey finito: ``provenance.json`` (``provenance/3``) e lo stesso
da leggere, ``provenance.md``, con le parole della fonte sotto ogni frase.

Si ricava alla fine dai verdetti delle sezioni verificate: nella pipeline non si accumula niente.
Chi corregge ``survey.md`` a mano cambia frasi che il Critic aveva letto: ``unverified`` dice quali
citazioni non sono più quelle verificate.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from itertools import groupby
from pathlib import Path
from typing import Any, Mapping, Optional

from paperhunter import runs
from paperhunter.agents import draft as drafts
from paperhunter.agents.state import (
    SurveyState,
    get_outline_from_state,
    get_verifications_from_state,
)
from paperhunter.catalog.store import Catalog
from paperhunter.models import Provenance, ProvenanceRecord, SourceSentence, WorkId
from paperhunter.postprocessing.latex_exporter import cited_in
from paperhunter.utils.files import write_atomic
from paperhunter.utils.logging_setup import get_logger

logger = get_logger(__name__)

NAME, READABLE = "provenance.json", "provenance.md"


def of(state: SurveyState, catalog: Catalog) -> Provenance:
    """La provenance di un survey finito: le sezioni nell'ordine dell'outline, le citazioni in
    quello del testo."""
    verified = get_verifications_from_state(state)
    records = []
    for unit in get_outline_from_state(state):
        for one in verified[unit.key].details if unit.key in verified else ():
            refs = [ref.rsplit(":", 1) for ref in one.evidence]
            records.append(ProvenanceRecord(
                section_key=unit.key, citation_key=one.citation_key,
                work_id=catalog.work_for_key(one.citation_key) or catalog.resolve_alias(
                    one.citation_key), sentence=one.sentence, before=one.before,
                claim_text=one.claim_text, source_chunk_id=one.source_chunk_id,
                evidence=[SourceSentence(doc_id=doc_id, sid=sid, text=text)
                          for (doc_id, sid), text in zip(refs, one.quotes, strict=True)],
                verification_status=one.status.value, confidence=one.confidence,
                reasoning=one.reasoning))
    run = runs.current()
    return Provenance(run_id=run.run_id if run else None, records=records,
                      critic_model=state["metadata"].get("critic_model", ""))


def save(state: SurveyState, catalog: Catalog, into: Path) -> None:
    """Scrive in ``into`` i due file di un survey finito."""
    made = of(state, catalog)
    titles = {unit.key: unit.title for unit in get_outline_from_state(state)}
    write_atomic(into / NAME, (made.to_json() + "\n").encode("utf-8", "replace"))
    write_atomic(into / READABLE, "\n".join(_lines(made, titles, catalog)).encode(
        "utf-8", "replace"))


def _lines(made: Provenance, titles: Mapping[str, str], catalog: Catalog) -> Iterator[str]:
    """``provenance.md``."""
    def title_of(work_id: Optional[WorkId]) -> str:
        work = catalog.get_work(work_id) if work_id else None
        return f"*{work.title}*" if work else "opera non più nel catalogo"

    yield "# Provenance\n"
    yield ("Ogni frase del survey che cita qualcosa, com'era quando è stata verificata, e sotto le "
           "parole delle sue fonti.")
    for section, inside in groupby(made.records, key=lambda one: one.section_key):
        yield f"\n## {titles[section]}"
        for (before, sentence), cited in groupby(
                inside, key=lambda one: (one.before, one.sentence)):
            yield f"\n> {sentence}\n" + (f"\nDopo: {before}\n" if before else "")
            for one in cited:
                part = drafts.plain(_marked(one.claim_text))
                yield (f"- **{one.citation_key}**, {title_of(one.work_id)}"
                       + (f", per «{part}»" if part != sentence else ""))
                for said in one.evidence:
                    by = catalog.work_for_doc(said.doc_id)
                    yield f"  - «{said.text}»" + (
                        "" if by == one.work_id else f" (lo dice {title_of(by)})" if by
                        else " (di un documento che non è più nel corpus)")
    yield ""


# ============================================================================
# Il survey è ancora quello verificato?
# ============================================================================

def unverified(document: str, folder: Path) -> Optional[list[dict[str, Any]]]:
    """Le citazioni di ``document`` che non sono fra quelle verificate, con la loro frase: la frase,
    la parte che la fonte deve sostenere o ciò che le viene prima (``before``) ha altre parole. La
    punteggiatura non conta. None se in ``folder`` la provenance non c'è o non si legge."""
    if not (path := folder / NAME).is_file():
        return None
    try:
        made = Provenance.from_json(path.read_bytes())
    except ValueError as exc:
        logger.warning("%s non si legge, non si sa che cosa è cambiato dopo la verifica: %s", path,
                       str(exc).splitlines()[0])
        return None
    known = {(one.citation_key, *map(_words, (
        one.sentence, drafts.plain(_marked(one.claim_text)), one.before))) for one in made.records}
    found = []
    sentences, rest, at = drafts.sentences(marked := _marked(document)), "", 0
    for sentence, before in zip(sentences, drafts.befores(sentences)):
        text = drafts.plain(sentence.text)
        found += [{"key": one.key, "sentence": text, "before": before}
                  for one in drafts.citations(sentence.text)
                  if (one.key, *map(_words, (text, one.part, before))) not in known]
        rest, at = rest + marked[at:sentence.start], sentence.end
    # In un titolo o nell'intestazione di una tabella il Writer non cita niente.
    found += [{"key": key, "sentence": drafts.plain(line), "before": ""}
              for line in (rest + marked[at:]).splitlines() for key in drafts.keys(line)]
    if found:
        logger.warning("%d citazioni non sono fra quelle verificate, in frasi corrette o aggiunte "
                       "a mano: %s", len(found), ", ".join(sorted({one["key"] for one in found})))
    return found


def _marked(text: str) -> str:
    """Il testo del survey con le citazioni come in una bozza (``agents.draft``): le stesse che
    vede l'export, con una frase di fonte che non c'è."""
    def marked(found: re.Match[str]) -> str:
        cited = sorted(set(cited_in(found[0])))
        return f"[{'; '.join(f'{key}:s0' for key in cited)}]" if cited else found[0]
    return re.sub(r"\[[^\[\]]+\](?!\()", marked, text)


def _words(text: str) -> str:
    """Le parole, e i segni che cambiano ciò che dicono: «p < 0.05», «-12%»."""
    return " ".join(re.findall(r"[^\W_]+|(?<!\w)-(?=\.?\d)|[<>=≤≥≠≈±×+%~$€£]",
                               re.sub("[−–]", "-", text).casefold()))
