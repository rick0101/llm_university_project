"""
Assembler — Dalle sezioni verificate al survey, in Markdown.

Se tutte le sezioni sono verificate scrive l'abstract (``agents.abstract``) e mette insieme il
documento, nell'ordine dell'outline. Se qualcosa manca il documento è una bozza: dice in cima e
al suo posto che cosa non è pronto, e la pipeline finisce ``failed``. I file li scrive il comando
(``postprocessing.survey_files``).

Come nodo LangGraph: ``assemble``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from paperhunter import corpora
from paperhunter.agents.abstract import write_abstract
from paperhunter.agents.state import (
    PipelinePhase,
    SectionDraft,
    SectionOutline,
    SectionStatus,
    SurveyState,
    collect_all_citation_keys,
    get_outline_from_state,
    get_sections_from_state,
    get_verifications_from_state,
)
from paperhunter.config import settings
from paperhunter.runs import checkpoints
from paperhunter.structure import methodology
from paperhunter.utils.logging_setup import get_logger, print_success, print_warning

logger = get_logger(__name__)


def assemble(state: SurveyState) -> dict[str, Any]:
    """Nodo LangGraph: il survey, o una bozza se non è finito.

    Returns:
        Dict parziale con ``final_paper`` (vuoto se è una bozza, che sta in ``metadata["draft"]``),
        ``bibliography``, ``current_phase``, ``errors``, ``metadata``.
    """
    outline = sorted(get_outline_from_state(state), key=lambda unit: unit.order)
    sections = get_sections_from_state(state)
    missing = unfinished(outline, sections)
    abstract = ""
    if not missing:
        if ours := sections.get(methodology.METHODOLOGY):
            sections[ours.section_key] = methodology.after_the_judges(
                ours, sections, get_verifications_from_state(state))
        try:
            abstract = write_abstract(outline, sections)
        except RuntimeError as exc:  # le sezioni ci sono: una ripresa riprova solo questo
            missing["abstract"] = f"not written: {exc}"
    document = compose(outline, sections, abstract, missing)
    metadata = {key: value for key, value in state.get("metadata", {}).items() if key != "draft"}
    if missing:
        said = _said(outline, missing)
        print_warning(f"Il survey non è finito, mancano {len(said)} parti: " + "; ".join(said))
        return {
            "final_paper": "",
            "current_phase": PipelinePhase.FAILED.value,
            "errors": said,
            "metadata": metadata | {"draft": document},
        }
    cited = sorted(collect_all_citation_keys(state))
    print_success(f"Survey: {len(document.split())} parole, {len(cited)} opere citate")
    return {
        "final_paper": document,
        "bibliography": cited,
        "current_phase": PipelinePhase.COMPLETED.value,
        "errors": [],
        "metadata": metadata,
    }


def unfinished(outline: Sequence[SectionOutline],
               sections: Mapping[str, SectionDraft]) -> dict[str, str]:
    """Chiave → che cosa manca, delle sezioni che non sono verificate. In inglese: finisce nella
    bozza."""
    found = {}
    for unit in outline:
        draft = sections.get(unit.key)
        if not unit.is_written or draft and draft.status in (
                SectionStatus.VERIFIED, SectionStatus.FINALIZED):
            continue
        if draft is None:
            why = "not written"
        elif draft.status is SectionStatus.NEEDS_REVISION and draft.defects and not any(
                defect.sentence for defect in draft.defects):
            why = (f"too short: {draft.word_count} words of about {unit.target_length_words}, "
                   f"{len(draft.unique_citation_keys())} papers cited")
        else:
            why = "not verified: some of its citations do not hold, or were not checked"
        found[unit.key] = why
    return found


def _said(outline: Sequence[SectionOutline], missing: Mapping[str, str]) -> list[str]:
    titles = {unit.key: unit.title for unit in outline}
    return [f"{titles.get(key, 'Abstract')}: {why}" for key, why in missing.items()]


def compose(outline: Sequence[SectionOutline], sections: Mapping[str, SectionDraft],
            abstract: str = "", missing: Mapping[str, str] = {}) -> str:
    """Il documento. ``missing``: che cosa non è pronto (``unfinished``), se è una bozza."""
    parts = [f"# {settings.title}", f"*{datetime.now():%B %Y}*"]
    if missing:
        store = checkpoints.active()
        parts.append("\n".join([
            "> **Draft, not the survey.** These parts are not ready:", ">",
            *(f"> - {one}" for one in _said(outline, missing)),
            *([">", f"> To finish it: `{corpora.command(f'write --resume {store.run_id}')}`"]
              if store and (store.saving or store.resuming) else [])]))
    if abstract:
        parts += ["## Abstract", abstract]

    shown = [unit for unit in outline if unit.section_type != "abstract"]
    number, contents = 0, ["## Table of Contents\n"]
    for unit in shown:
        number += not unit.parent_key
        contents.append(f"{'    -' if unit.parent_key else f'{number}.'} "
                        f"[{unit.title}](#{_slugify(unit.title)})")
    parts.append("\n".join(contents))

    for unit in shown:
        level = "###" if unit.parent_key else "##"
        parts.append(f"{level} {unit.title}")
        if unit.section_type == "part" and unit.description.startswith("This section"):
            parts.append(unit.description)  # nell'outline può esserci un appunto, non da stampare
        if unit.key in missing:
            parts.append(f"> **Not ready**: {missing[unit.key]}")
        if unit.key in sections:
            parts.append(_clean_section_text(sections[unit.key].text, unit.title,
                                             base_level=level))
    parts += ["## References", "*See `references_final.bib`.*"]
    return "\n\n".join(part for part in parts if part) + "\n"


def _slugify(text: str) -> str:
    """Converte un titolo in slug per anchor link Markdown."""
    slug = text.lower()
    slug = re.sub(r'[^\w\s-]', '', slug)
    slug = re.sub(r'[\s_]+', '-', slug)
    slug = slug.strip('-')
    return slug


def without_title(text: str, title: str) -> str:
    """Il testo di una sezione senza il suo titolo in cima, se il Writer lo ripete a modo suo."""
    lines = text.strip().split("\n")
    while lines and (not lines[0].strip() or (first := _HEADING.match(lines[0])) and
                     _bare(first[2]) == _bare(title)):
        lines.pop(0)
    return "\n".join(lines)


def _clean_section_text(text: str, expected_title: str, *, base_level: str = "##") -> str:
    """Il testo di una sezione coi titoli al loro posto: via quello della sezione, e gli altri sotto
    ``base_level``, il suo livello, senza saltarne uno. Il resto non si tocca: è ciò che il Critic
    ha letto."""
    lines = without_title(text, expected_title).split("\n")
    headings = {n: found for n, line in enumerate(lines) if (found := _HEADING.match(line))}
    levels = sorted({len(found[1]) for found in headings.values()})
    for n, found in headings.items():
        level = len(base_level) + 1 + levels.index(len(found[1]))
        lines[n] = f"{'#' * min(level, 5)} {found[2]}"  # LaTeX non va oltre
    return "\n".join(lines).strip()


_HEADING = re.compile(r"\s{0,3}(#{1,6})\s+(.+?)\s*$")


def _bare(title: str) -> str:
    """Un titolo senza numero, maiuscole e segni."""
    return " ".join(re.findall(r"\w+", re.sub(r"^\W*\d+(\.\d+)*\.?\s+", "", title).casefold()))
