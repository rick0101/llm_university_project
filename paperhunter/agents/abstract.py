"""
L'abstract: una sezione la cui sola fonte è il survey già scritto.

Il modello dice da quali frasi del survey viene ogni cosa che scrive (``[P1.s12]``: ``P1`` è il
survey): valgono i controlli delle altre sezioni (``agents.draft``) e il giudizio del Critic. Le
frasi che dopo ``agents.max_writer_iterations`` stesure non reggono si tolgono. I richiami non si
stampano.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence

from paperhunter.agents import critic_agent, writer_agent
from paperhunter.agents import draft as drafts
from paperhunter.agents.draft import Defect, Said, Source, Sources
from paperhunter.agents.state import SectionDraft, SectionOutline, VerificationDetail
from paperhunter.config import settings
from paperhunter.utils.logging_setup import get_logger
from paperhunter.utils.prompt_loader import get_prompt

logger = get_logger(__name__)

_WORDS = 150, 200  # quante ne chiede il prompt
_ABSTRACT = re.compile(r"<abstract>(.*?)(?:</abstract>|\Z)", re.DOTALL)
_ENOUGH = 80  # con meno, dopo aver tolto le frasi che non reggono, non è un abstract
_LONG = 32  # parole di una frase, al più: oltre dice più cose insieme, a chi non ha letto altro


def write_abstract(outline: Sequence[SectionOutline], sections: Mapping[str, SectionDraft]) -> str:
    """Un capoverso, senza citazioni.

    Raises:
        RuntimeError: la risposta del modello non si può usare, o di vero non ne resta abbastanza.
    """
    text, said = _numbered(outline, sections)
    sources = {1: Source("survey", "survey", settings.title, ["this survey"], (), None,
                         said)}
    head = get_prompt("ABSTRACT_PROMPT").format(
        title=settings.title, survey=text, least=_WORDS[0], most=_WORDS[1])
    prompt = f"{head}\n\n{get_prompt('ABSTRACT_DRAFT')}"
    answer = writer_agent.led(prompt, _ABSTRACT, outline, sections) or writer_agent.first_draft(
        prompt, _ABSTRACT, "writer")
    found = _ABSTRACT.search(answer)
    draft = SectionDraft(section_key="abstract", title="Abstract", marked=drafts.mark(
        (found[1] if found else answer).strip(), sources))
    judged: list[VerificationDetail] = []
    left = settings.agents.max_writer_iterations
    while defects := _defects(draft.marked, sources, judged, whole=left > 1):
        left -= 1
        if left > 0:
            draft = writer_agent.corrected(head, draft, defects, sources)
        else:
            unwanted = {defect.sentence for defect in defects}
            logger.warning("Abstract: tolte %d frasi che il survey non sostiene", len(unwanted))
            draft = draft.rewritten(drafts.without(draft.marked, unwanted))
    text = " ".join(drafts.plain(one.text) for one in drafts.sentences(draft.marked))
    if (words := drafts.count_words(text)) < _ENOUGH:
        raise RuntimeError(f"only {words} words of it are supported by the survey")
    return text


def _numbered(outline: Sequence[SectionOutline],
              sections: Mapping[str, SectionDraft]) -> tuple[str, dict[str, Said]]:
    """Il survey con le frasi numerate, senza citazioni né rimandi, e le stesse per numero. Di una
    riga di tabella ogni cella ha il nome della colonna: non la capirebbe neanche chi giudica."""
    text, said = [], {}
    for unit in outline:
        if unit.section_type == "part":
            text.append(f"\n### {unit.title}\n")
        elif unit.key in sections and unit.section_type != "abstract":
            text.append(f"\n{'####' if unit.parent_key else '###'} {unit.title}\n")
            for one in drafts.sentences(sections[unit.key].marked):
                sid = f"s{len(said) + 1}"
                said[sid] = Said("O", " ".join(drafts.in_words(one).split()))
                text.append(f"{sid}: {said[sid].text}")
    return "\n".join(text).strip(), said


def _defects(marked: str, sources: Sources, judged: list[VerificationDetail], *,
             whole: bool) -> list[Defect]:
    """Che cosa non va; i giudizi nuovi si aggiungono a ``judged``. ``whole``: anche la lunghezza,
    di tutto e di ogni frase."""
    defects, cited, _ = critic_agent.checked(marked, sources, None, judged)
    judged += [one.detail for one in cited]
    defects += _unsaid(marked)
    if whole:
        defects += [Defect(sentence=n, said=(
            f"it has {long} words, and says several things at once to somebody who has read "
            "nothing else: say the one that matters most, in plain words and in at most 25; what "
            "does not fit, leave out, or give it a sentence of its own"))
            for n, one in enumerate(drafts.sentences(marked), start=1)
            if (long := drafts.count_words(drafts.plain(one.text))) > _LONG]
    words = drafts.count_words(marked)
    if whole and not _WORDS[0] * 0.8 <= words <= _WORDS[1] * 1.2:
        long = f"the abstract has {words} words and should have {_WORDS[0]} to {_WORDS[1]}: "
        if words < _WORDS[0]:
            defects.append(Defect(said=(
                f"{long}add what else the survey finds, with the sentences that say it")))
        else:  # di tutte le frasi: il Writer cambia solo quelle che hanno un difetto
            defects += [Defect(sentence=n, said=(
                f"{long}make this sentence shorter, or remove it if it matters less than others"))
                for n in range(1, len(drafts.sentences(marked)) + 1)]
    return defects


def _unsaid(marked: str) -> Iterator[Defect]:
    """Le frasi che non dicono da dove vengono, e quelle con altri richiami."""
    for n, sentence in enumerate(drafts.sentences(marked), start=1):
        if not drafts.keys(sentence.text):
            yield Defect(sentence=n, said=(
                "it does not say which sentences of the survey it comes from: give them, as in "
                "[P1.s12], or remove it"))
        elif found := re.search(r"\[[^\[\]]*\]|\bs\d+\b", drafts.plain(sentence.text)):
            yield Defect(sentence=n, said=(
                f"{found[0]}: only the sentences it comes from go in brackets; remove it"))
