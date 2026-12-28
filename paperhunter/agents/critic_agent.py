"""
Critic Agent — Decide se una sezione regge: ogni frase citata la dice davvero la sua fonte.

Prima i controlli che non costano (``draft.defects_of``), poi un giudizio del modello su ogni
citazione delle altre frasi, con le frasi del paper che il Writer ha indicato; un giudizio già dato
su una frase che non è cambiata non si ripaga. Se la config ha altri giudici (``roles.critics``),
ciò che uno accetta lo legge anche il seguente, e basta un no. A tutti si chiede il massimo del
ragionamento; se finisce i token prima di rispondere, il client ripete la domanda senza (nella riga
``call/1`` è un ``fallback``).

La prima stesura il primo giudice la rilegge anche per intero (``reread``), prima che si paghi il
giudizio delle sue citazioni; finite tutte, i giudici leggono il survey dall'inizio alla fine
(``between``). Le chiama il Writer, che corregge subito.

Fra le citazioni vere ce n'è una sbagliata apposta (``_decoys``): quante ne passano dice se i
giudici leggono le fonti.

Una sezione passa se non ha difetti; se no torna al Writer, che corregge le frasi indicate. Dopo
``agents.max_writer_iterations`` stesure si tolgono, intere, le frasi che ne hanno ancora, e si
rileggono quelle che continuavano il loro discorso («It needs …», detto ora di un altro). La
sezione passa se di parole e di fonti ne resta almeno la metà di quelle chieste (un quinto, se è già
stata riscritta dopo un ``--resume``), altrimenti resta da rivedere e l'Assembler non esporta un
survey incompleto.

Un LLM giù dopo i tentativi (``LLMUnavailable``) ferma il comando, e le sezioni già giudicate si
salvano. Una risposta che non si può usare, o che non arriva mai a questa sola domanda, è un
giudizio che manca: decidono gli altri giudici, e senza nessuno la citazione non è verificata. Un
giudice che rifiuta tutto ciò che gli si chiede è una configurazione sbagliata, e ferma il comando.

Come nodo LangGraph: ``verify``, a cui ``agents.pipeline`` dà i passaggi.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any, NamedTuple, Optional, TypeVar

from paperhunter.agents import draft as drafts
from paperhunter.agents import hints, survey
from paperhunter.agents.context import passage_text
from paperhunter.agents.draft import Defect, Source, Sources
from paperhunter.agents.evidence import Evidence
from paperhunter.agents.state import (
    PipelinePhase,
    SectionDraft,
    SectionOutline,
    SectionStatus,
    SurveyState,
    VerificationDetail,
    VerificationResult,
    get_outline_from_state,
    get_sections_from_state,
    get_verifications_from_state,
    updated,
)
from paperhunter.cards.validators import written
from paperhunter.errors import LLMUnavailable, PaperHunterError
from paperhunter.llm import answers, cost_meter
from paperhunter.llm.client import about_the_request
from paperhunter.llm.roles import critics, model_for_role
from paperhunter.models import PassagePayloadV4, Sid, VerificationStatus
from paperhunter.runs import checkpoints as run_checkpoints
from paperhunter.utils.llm_factory import get_llm, llm_call_with_retry
from paperhunter.utils.logging_setup import get_logger, print_success, print_warning
from paperhunter.utils.prompt_loader import get_prompt

logger = get_logger(__name__)

_BATCH = 5  # citazioni in una richiesta
_SECTIONS = 8  # sezioni insieme: una fa poche richieste, e aspetta la più lunga
_TOGETHER = 12  # richieste insieme, al più, di una sezione: una dura un minuto
_ENOUGH = 4  # richieste, tutte senza risposta, per dire che un giudice non ne dà mai
_PASSAGES = 3  # al più, per intero, attorno alle frasi citate
# Il motivo di una citazione senza giudizio: l'harness di valutazione la conta fra i guasti.
_UNJUDGED = "Verification failed due to LLM error."
_WORST = (VerificationStatus.NOT_SUPPORTED, VerificationStatus.PARTIALLY_SUPPORTED,
          VerificationStatus.SUPPORTED)  # di due giudizi sulla stessa citazione vale il peggiore
_JUDGED = {status.value: status for status in _WORST}
_DECOY = -1  # al posto del numero di una citazione
_CANDIDATES = 3  # frasi fra cui se ne cerca una sbagliata, per ogni citazione
_ISSUES = 5  # difetti di una rilettura, al più
_CLASHES = 12  # problemi fra le sezioni, al più, di chi legge tutto il survey
_QUESTIONS, _LOOSE = 8, 2  # frasi che il lettore non capisce, e capoversi senza un esito, al più
_IN_WORDS = re.compile(
    r"\b(?:ten|eleven|twelve|dozens?|(?:thir|four|fif|six|seven|eigh|nine)teen|"
    r"(?:twen|thir|for|fif|six|seven|eigh|nine)ty|hundreds?|thousands?|millions?|billions?|"
    r"half|halves|halved|quarters?|thirds|(?:one|a)[ -]third|twice|doubled?|tripled?)\b",
    re.IGNORECASE)

Verdict = tuple[VerificationStatus, float, str]
_Answer = TypeVar("_Answer")


class _Occurrence(NamedTuple):
    """Una citazione da giudicare: il numero della sua frase, la parte che le tocca, e le frasi del
    materiale."""

    sentence: int
    part: str
    sids: tuple[Sid, ...]
    detail: VerificationDetail


class Checked(NamedTuple):
    """I difetti di ogni frase, le citazioni giudicate, e se i giudici hanno accettato quella
    sbagliata apposta (None: non c'era, o nessuno ha risposto)."""

    defects: list[Defect]
    cited: list[_Occurrence]
    fooled: Optional[bool]


class Verified(NamedTuple):
    """Una sezione dopo il Critic: verificata, o da rivedere coi difetti da correggere."""

    draft: SectionDraft
    result: VerificationResult


# ============================================================================
# Una sezione
# ============================================================================

def verify_section(unit: SectionOutline, draft: SectionDraft, evidence: Evidence,
                   previous: Optional[VerificationResult] = None) -> Verified:
    """La sezione verificata, con lo stesso materiale che ha avuto il Writer. ``previous``: l'esito
    della stesura di prima."""
    sources = evidence.for_unit(unit).sources
    known = previous.details if previous else []
    defects, cited, fooled = checked(draft.marked, sources, evidence, known)
    decoys = [fooled]
    if draft.attempts_left:
        defects += drafts.unsourced_names(draft.marked, sources)
        defects += short(unit, draft, sources) + survey.uncovered(unit, draft, sources)
    else:
        mend = True
        while defects:
            unwanted = {defect.sentence for defect in defects}
            logger.warning("Sezione '%s': tolte %d frasi che dopo %d stesure hanno ancora un "
                           "difetto", unit.key, len(unwanted), draft.iteration)
            draft = draft.rewritten(_mended(draft.marked, unwanted, sources) if mend
                                    else drafts.without(draft.marked, unwanted))
            mend = False  # ciò che si è ricucito e non regge si toglie, e basta
            known = [*known, *(one.detail for one in cited)]
            defects, cited, fooled = checked(draft.marked, sources, evidence, known)
            decoys.append(fooled)
        for defect in short(unit, draft, sources) + survey.uncovered(unit, draft, sources):
            logger.warning("Sezione '%s': %s", unit.key, defect.said)
        # Riscritta anche dopo un --resume ed è ancora corta: il materiale non dice di più.
        defects = short(unit, draft, sources, share=0.2 if draft.granted else 0.5)
    details = [one.detail for one in cited]
    counts = Counter(detail.status for detail in details)
    result = VerificationResult(
        section_key=unit.key, details=details,
        total_citations=len(details), supported=counts[VerificationStatus.SUPPORTED],
        partially_supported=counts[VerificationStatus.PARTIALLY_SUPPORTED],
        not_supported=counts[VerificationStatus.NOT_SUPPORTED],
        source_not_found=counts[VerificationStatus.SOURCE_NOT_FOUND],
        pass_rate=counts[VerificationStatus.SUPPORTED] / len(details) if details else 0.0,
        decoys=(previous.decoys if previous else 0) + len(decoys) - decoys.count(None),
        decoys_accepted=(previous.decoys_accepted if previous else 0) + decoys.count(True),
        passed=not defects, iteration=draft.iteration, verified_at=datetime.now())
    return Verified(draft.model_copy(update={
        "defects": [Defect(sentence=one.sentence, said=drafts.keyed(one.said, sources))
                    for one in defects],
        "status": SectionStatus.NEEDS_REVISION if defects else SectionStatus.VERIFIED}), result)


def _mended(marked: str, unwanted: Collection[int], sources: Sources) -> str:
    """La bozza senza queste frasi, coi loro capoversi ricuciti da chi corregge: una vicina può
    restare senza ciò di cui parla. Non ha il materiale, perché non deve dire niente di nuovo; ciò
    che cambia lo rileggono i giudici."""
    answer = ""
    if drafts.around(marked, unwanted):
        try:
            answer = llm_call_with_retry(get_llm("reviser"), get_prompt("WRITER_MENDING").format(
                draft=drafts.unmark(drafts.numbered(marked), sources),
                gone=", ".join(f"w{n}" for n in sorted(unwanted))), base_delay=15.0)
        except RuntimeError as exc:
            logger.warning("Capoversi non ricuciti: %s", exc)
    return drafts.corrected(marked, answer + "".join(f"<w{n}></w{n}>" for n in unwanted), sources,
                            [Defect(sentence=n, said="removed") for n in unwanted])


_DEVELOP = ("develop the points that it makes, with what else the material says of them, and its "
            "citations")
# La conclusione si ripeterebbe, sui paper che cita già; le altre due ne hanno abbastanza.
_LONGER = {
    "introduction": "say more of the problem, of the terms or of what tells one part of the "
                    "topic from another, with no more than ten papers in all",
    "discussion": "say more of why each problem stays open, and of what would settle it",
    "conclusion": "add a point that the body makes, with papers that it does not cite yet, each "
                  "in one sentence"}


def short(unit: SectionOutline, draft: SectionDraft, sources: Sources,
          share: float = 1.0) -> list[Defect]:
    """Che cosa manca alla sezione intera, chiedendole questa parte di ciò che le si chiede. Un
    paper lasciato fuori con un motivo non si aspetta più."""
    found = []
    wanted = unit.min_sources
    if unit.papers:
        assigned = {source.key for n, source in sources.items() if n <= len(unit.papers)}
        wanted = max(1, min(wanted, len(assigned - draft.skipped.keys())))
    words = drafts.count_words(draft.marked)
    if words < unit.min_words * share:
        found.append(Defect(said=(
            f"it has {words} words of prose and should have about "
            f"{unit.target_length_words}: {_LONGER.get(unit.section_type, _DEVELOP)}")))
    if (cited := len(draft.unique_citation_keys())) < wanted * share:
        found.append(Defect(said=(
            f"it cites {cited} different papers and should cite at least {wanted}: add "
            "what other papers of the material say about the topics")))
    return found


# ============================================================================
# Le citazioni
# ============================================================================

def checked(marked: str, sources: Sources, evidence: Optional[Evidence],
            known: Sequence[VerificationDetail]) -> Checked:
    """Una bozza controllata. ``evidence``: per mostrare al modello anche i passaggi da cui vengono
    le frasi citate; None per l'abstract, che parla del survey."""
    defects = drafts.defects_of(marked, sources, of_survey=evidence is None)
    cited = _occurrences(marked, sources, {defect.sentence for defect in defects})
    fooled = _judge(cited, sources, evidence, known)
    return Checked(defects + [Defect(sentence=one.sentence, said=_refused(one, sources))
                              for one in cited
                              if one.detail.status is not VerificationStatus.SUPPORTED],
                   cited, fooled)


def _occurrences(marked: str, sources: Sources,
                 wrong: set[Optional[int]]) -> list[_Occurrence]:
    """Le citazioni da giudicare: quelle delle frasi senza altri difetti."""
    by_key = {source.key: source for source in sources.values()}
    found: list[_Occurrence] = []
    sentences = drafts.sentences(marked)
    for n, (sentence, before) in enumerate(zip(sentences, drafts.befores(sentences)), start=1):
        if n in wrong:
            continue
        for one in drafts.citations(sentence.text):
            found.append(_Occurrence(n, one.part, one.sids, VerificationDetail(
                occurrence_id=len(found), citation_key=one.key, claim_text=one.claim,
                sentence=drafts.plain(sentence.text), before=before, reasoning=_UNJUDGED,
                evidence=[by_key[one.key].ref(sid) for sid in one.sids],
                quotes=[by_key[one.key].said[sid].text for sid in one.sids])))
    return found


def _asked(detail: VerificationDetail) -> tuple[Any, ...]:
    """Da che cosa dipende un giudizio."""
    return (detail.citation_key, detail.claim_text, detail.sentence, detail.before,
            tuple(detail.evidence))


def _judge(cited: Sequence[_Occurrence], sources: Sources, evidence: Optional[Evidence],
           known: Sequence[VerificationDetail]) -> Optional[bool]:
    """Scrive in ogni citazione il suo giudizio: uno già dato (``known``), se niente è cambiato, o
    quello dei modelli. Senza un giudizio resta ``SOURCE_NOT_FOUND``. Restituisce
    ``Checked.fooled``."""
    # Una frase scritta due volte può avere due giudizi: resta il peggiore.
    given = {_asked(old): old for status in reversed(_WORST) for old in known
             if old.status is status}
    new = []
    for one in cited:
        if old := given.get(_asked(one.detail)):
            for name in ("status", "confidence", "reasoning", "source_chunk_id",
                         "source_text_excerpt", "judged_by"):
                setattr(one.detail, name, getattr(old, name))
        else:
            new.append(one)
    if not new:
        return None
    by_key = {source.key: source for source in sources.values()}
    decoys = list(_decoys(new, sources)) if evidence else []
    passage_of = evidence.passages([ref for one in new for ref in one.detail.evidence] + [
        source.ref(sid) for _, source, sid in decoys]) if evidence else {}
    claims = {}
    for one in new:
        source, detail = by_key[one.detail.citation_key], one.detail
        passages = list({passage_of[ref].chunk_id: passage_of[ref]
                         for ref in detail.evidence if ref in passage_of}.values())
        detail.source_chunk_id = passages[0].chunk_id if passages else None
        detail.source_text_excerpt = " ".join(source.said[sid].text for sid in one.sids)[:300]
        claims[detail.occurrence_id] = _question(one, source, one.sids, passages)
    for one, source, sid in decoys:
        passage = passage_of.get(source.ref(sid))
        if passage and not _gives_numbers(source.title, *passage.section_path, passage.text):
            claims[_DECOY] = _question(one, source, [sid], [passage])
            break
    verdicts: dict[Optional[int], Verdict] = {}
    judged_by: dict[Optional[int], list[str]] = {n: [] for n in claims}
    for role in critics():
        # Ognuno legge ciò che quelli di prima accettano, o su cui non hanno risposto.
        left = {n: claim for n, claim in claims.items()
                if n not in verdicts or verdicts[n][0] is VerificationStatus.SUPPORTED}
        for n, verdict in _verdicts(left, role).items():
            verdicts[n] = verdict
            judged_by[n].append(role)
    for one in new:
        if verdict := verdicts.get(one.detail.occurrence_id):
            one.detail.status, one.detail.confidence, one.detail.reasoning = verdict
            one.detail.judged_by = judged_by[one.detail.occurrence_id]
    if _DECOY not in verdicts:
        return None
    return verdicts[_DECOY][0] is VerificationStatus.SUPPORTED


def _question(one: _Occurrence, source: Source, sids: Sequence[Sid],
              passages: Sequence[PassagePayloadV4]) -> str:
    """La citazione come la legge un giudice, con queste frasi di ``source``, e che cosa si nota
    confrontandole (``hints``); non per l'abstract, che riassume e non ha passaggi."""
    detail = one.detail
    # Il passaggio di un altro paper dice «we» di chi lo scrive, non di quest'opera.
    around = [] if source.told else [
        passage_text(passage, source.title).rstrip() for passage in passages[:_PASSAGES]]
    noticed = hints.noticed(one.part, source, [source.said[sid].text for sid in sids],
                            " ".join(around), detail.before) if passages else []
    return "\n".join([
        *([f"Before it: {detail.before}"] if detail.before else []),
        f"Claim: {detail.sentence}",
        *([f"Part to check: {one.part}"] if one.part != detail.sentence else []),
        f"Paper: {source.who}",
        "What other papers say of it:" if source.told else "Sentences it cites:",
        *(f"{sid} {source.said[sid].mark}: {source.said[sid].text}" for sid in sids),
        *(["The passages they come from:", *around] if around else []),
        *([f"Look at: {'; '.join(noticed)}."] if noticed else [])])


def _verdicts(claims: Mapping[Optional[int], str], role: str) -> dict[Optional[int], Verdict]:
    """I giudizi di un modello, a gruppi; ciò che manca si chiede ancora, da solo: un rifiuto può
    venire da un'altra citazione dello stesso gruppo.

    Raises:
        LLMUnavailable: il servizio risponde, ma a questo modello nemmeno una volta.
    """
    numbers = [n for n in claims if n != _DECOY]
    groups = [numbers[start:start + _BATCH] for start in range(0, len(numbers), _BATCH)]
    if _DECOY in claims:
        groups = [*groups[:-1], [*(groups[-1] if groups else []), _DECOY]]
    found: dict[Optional[int], Verdict] = {}
    failed: list[LLMUnavailable] = []

    def ask(group: Sequence[int]) -> dict[Optional[int], Verdict]:
        return _answered({n: claims[n] for n in group}, role, failed)

    for some in _together(ask, groups):
        found |= some
    alone = [[n] for n in numbers if n not in found]
    for some in _together(ask, alone):
        found |= some
    if len(failed) == len(groups) + len(alone) >= _ENOUGH:
        raise failed[-1]
    return found


def _together(ask: Callable[[Any], _Answer], items: Iterable[Any]) -> list[_Answer]:
    """``ask`` su ognuno, ``_TOGETHER`` insieme. Se il comando si ferma non partono altre richieste,
    e si aspettano quelle in corso: la loro spesa va contata."""
    with ThreadPoolExecutor(_TOGETHER, thread_name_prefix="critic") as pool:
        try:
            return list(pool.map(ask, items))
        except PaperHunterError:
            cost_meter.stop()  # subito: chi aspetta questa sezione lo sa solo dopo
            raise


# ============================================================================
# Una citazione sbagliata apposta
# ============================================================================

def _decoys(new: Sequence[_Occurrence], sources: Sources
            ) -> Iterator[tuple[_Occurrence, Source, Sid]]:
    """Le citazioni che danno un numero, col paper sbagliato: di ognuna le frasi più simili di altri
    paper, fra quelle senza numeri. Che cosa dice un paper lo si può discutere; un numero o c'è o
    non c'è."""
    for one in new:
        if not drafts.measures(one.part) - {"100"}:  # il 100% può essere un «all»
            continue
        words = _words(one.part)
        others = sorted(((len(words & _words(said.text)), n, sid) for n, source in sources.items()
                         if source.key != one.detail.citation_key and not source.told
                         for sid, said in source.said.items()
                         if said.mark in "OM" and not _gives_numbers(said.text)), reverse=True)
        yield from ((one, sources[n], sid) for _, n, sid in others[:_CANDIDATES])


def _gives_numbers(*texts: str) -> bool:
    """Se in questi testi c'è un numero da dieci in su, in cifre o in lettere; gli anni no."""
    return any(_IN_WORDS.search(text) for text in texts) or any(
        len(number) > 1 and not drafts.YEAR.fullmatch(number) for number in written(*texts))


def _words(text: str) -> set[str]:
    return {word for word in re.findall(r"\w+", text.casefold()) if len(word) > 3}


def _answered(claims: Mapping[Optional[int], str], role: str,
              failed: list[LLMUnavailable]) -> dict[Optional[int], Verdict]:
    """I giudizi di una richiesta: solo quelli che il modello ha dato."""
    numbers = {str(n): key for n, key in enumerate(claims, start=1)}
    answer = _ask(get_prompt("VERIFICATION_PROMPT").format(claims="\n\n".join(
        f"### {n}\n\n{claims[key]}" for n, key in numbers.items())), role, failed)
    found: dict[Optional[int], Verdict] = {}
    for data in _objects(answer):
        data = {str(name).lower(): value for name, value in data.items()}
        status = _JUDGED.get(str(data.get("status")).strip().upper().replace(" ", "_"))
        number = re.search(r"\d+", str(data.get("claim")))  # anche «Claim 1» o 1.0
        if status is None or number is None or number[0] not in numbers:
            continue
        key = numbers[number[0]]
        try:
            confidence = min(1.0, max(0.0, float(data.get("confidence", 0.0))))
        except (TypeError, ValueError, OverflowError):
            confidence = 0.0
        if key not in found or _WORST.index(status) < _WORST.index(found[key][0]):
            found[key] = status, confidence, " ".join(str(data.get("reason") or "").split())
    return found


def _refused(one: _Occurrence, sources: Sources) -> str:
    """Il difetto di una citazione che non ha retto, per il Writer."""
    detail = one.detail
    number = next(n for n, source in sources.items() if source.key == detail.citation_key)
    label = ", ".join(f"P{number}.{sid}" for sid in one.sids)
    if detail.status is VerificationStatus.SOURCE_NOT_FOUND:
        return f"{label}: it could not be verified; say it more plainly, or remove it"
    how = ("supports it only in part" if detail.status is VerificationStatus.PARTIALLY_SUPPORTED
           else "does not support it")
    return f"{label} {how}: {detail.reasoning or 'no reason given'}"


# ============================================================================
# La sezione intera
# ============================================================================

def reread(unit: SectionOutline, marked: str, met: Sequence[str]) -> list[Defect]:
    """I difetti che si vedono solo leggendo tutta la prima stesura, da due letture insieme: chi la
    rivede (``COHERENCE_PROMPT``) e chi non ha letto i paper (``READER_PROMPT``), che dice
    che cosa non ha capito. ``met``: i nomi che ha già incontrato nelle sezioni di prima.

    Una frase che il lettore non capisce è giusta: la correzione non la può togliere. A chi parla di
    tutto il survey si chiede meno: ciò che riassume è spiegato nelle altre sezioni."""
    found = drafts.sentences(marked)
    most, loose = (_QUESTIONS, _LOOSE) if unit.papers else (_QUESTIONS // 2, 0)
    apart = ", or make it two" if unit.papers else ""
    whole = {"title": unit.title, "description": unit.description or unit.title,
             "text": drafts.publish(drafts.numbered(marked))}
    edited, read = _together(lambda prompt: list(_objects(_ask(prompt, "critic", []))), [
        get_prompt("COHERENCE_PROMPT").format(**whole),
        get_prompt("READER_PROMPT").format(**whole, met=", ".join(met) or "none",
                                           most=most, loose=loose)])
    # Una riga di tabella ripete per forza ciò che dice la prosa: al primo non la si chiede.
    wrong = [Defect(sentence=n, said=said) for n, said in _issues(edited, "issues", found)
             if not found[n - 1].header][:_ISSUES]
    wrong += [Defect(sentence=n, said=(
        f"{said} Give what the material says, with its sentences, or name the setting in which the "
        "two differ")) for n, said in _issues(read, "conflicts", found)[:_ISSUES]]
    unclear = [Defect(sentence=n, wording=True, said=(
        f"a reader who has not seen the papers does not follow: {said} " + (
            "Answer inside its cell, in a few words, only with sentences of the paper of the row"
            if found[n - 1].header else
            f"Write the sentence again so that it answers too, in a few words{apart}: keep the "
            "citations that it has and add the one of the answer") +
        ". If the material does not say, leave it as it is"))
        for n, said in _issues(read, "issues", found)[:most]]
    endless = [Defect(said=(
        f"the paragraph that ends with w{n} does not say what follows from its papers: {said} If "
        f"what it says bears an answer out, add it after w{n}, in one sentence of at most 30 words "
        "that says what divides them, and does not tell again what each one did: without names and "
        "numbers or, if it has to name a work, with its citations"))
        for n, said in _issues(read, "paragraphs", found) if not found[n - 1].header][:loose]
    return wrong + unclear + endless


def _issues(answer: Sequence[Mapping[str, Any]], name: str,
            sentences: Sequence[drafts.Sentence]) -> list[tuple[int, str]]:
    """Il numero di una di queste frasi e che cosa non va, da una lista della risposta."""
    found = []
    for issue in next((data[name] for data in answer if isinstance(data.get(name), list)), []):
        if isinstance(issue, dict):
            number = str(issue.get("sentence")).strip("<>w ")
            said = " ".join(str(issue.get("problem") or "").split())
            if number.isdecimal() and 0 < int(number) <= len(sentences) and said:
                found.append((int(number), said if said[-1] in ".?!" else f"{said}."))
    return found


# ============================================================================
# Tutto il survey
# ============================================================================

class _Place(NamedTuple):
    """Una frase del survey: la sua sezione, il testo di quella, il suo numero."""

    unit: SectionOutline
    marked: str
    n: int

    def text(self, around: int = 0) -> str:
        """Senza citazioni; con ``around``, fra le frasi che ha attorno."""
        return " ".join(
            f">>> {said} <<<" if around and n == self.n else said
            for n, one in enumerate(drafts.sentences(self.marked), start=1)
            if abs(n - self.n) <= around for said in [drafts.plain(drafts.in_words(one))])

    @property
    def at(self) -> tuple[str, int]:
        return self.unit.key, self.n


class _Clash(NamedTuple):
    """Un problema fra due frasi di sezioni diverse, trovato da un giudice: ``here`` è quella da
    cambiare."""

    role: str
    kind: str
    problem: str
    change: str
    here: _Place
    there: _Place


def between(outline: Sequence[SectionOutline], sections: Mapping[str, SectionDraft],
            kept: Collection[str] = ()) -> dict[str, list[Defect]]:
    """I difetti che si vedono solo leggendo tutto il survey, per sezione: due frasi che non possono
    essere giuste insieme, una cosa con due nomi, una spiegazione data due volte. Ogni giudice lo
    legge intero (``WHOLE_PROMPT``), e di ciò che trova resta solo ciò che un altro conferma
    (``WHOLE_CHECK``): in due prove 7 problemi su 11, quasi tutti dove si parla di tutto il survey.

    La frase da cambiare è giusta: la correzione non la può togliere, e nemmeno le sue fonti. Quella
    con cui la si confronta non cambia insieme a lei: di due nomi, le due correzioni farebbero uno
    scambio. ``kept``: le sezioni che nessuno ritocca: se si può cambiare l'altra frase, si cambia
    quella."""
    parts, places = [], {}
    for unit in outline:
        if unit.is_written and unit.key in sections:
            marked = sections[unit.key].marked
            parts.append(f"# [{unit.key}] {unit.title}\n\n" + re.sub(
                r"<(/?)(w\d+)>", rf"<\1{unit.key}.\2>", drafts.publish(drafts.numbered(marked))))
            places |= {f"{unit.key}.w{n}": _Place(unit, marked, n)
                       for n in range(1, len(drafts.sentences(marked)) + 1)}
    if len(parts) < 2:
        return {}
    logger.info("I giudici leggono il survey intero: può volerci un quarto d'ora")
    prompt = get_prompt("WHOLE_PROMPT").format(text="\n\n".join(parts), most=_CLASHES)
    clashes = [clash for some in _together(
        lambda role: list(_clashes(_ask(prompt, role, []), role, places))[:_CLASHES], critics())
        for clash in some]
    real = [clash for clash, yes in zip(clashes, _together(_is_real, clashes)) if yes]
    wrong: list[_Clash] = []
    for clash in sorted(real, key=lambda one: one.here.unit.key in kept):
        here, there = clash.here.at, clash.there.at
        if not any(here == old.there.at or there == old.here.at or (
                here, there) == (old.here.at, old.there.at) for old in wrong):
            wrong.append(clash)
    logger.info("Lettura di tutto il survey: %d problemi fra le sezioni, %d da correggere",
                len(clashes), len(wrong))
    found: dict[str, list[Defect]] = defaultdict(list)
    for clash in wrong:
        title = clash.there.unit.title
        said = (f"whoever reads the whole survey stops here, because \"{title}\" says: "
                f"«{clash.there.text()}»", clash.problem, clash.change,
                f"Write the sentence again with all its citations; (see \"{title}\") can take "
                "the place of an explanation")
        found[clash.here.unit.key].append(
            Defect(sentence=clash.here.n, wording=True, said=" ".join(filter(None, said))))
    return found


def _clashes(answer: str, role: str, places: Mapping[str, _Place]) -> Iterator[_Clash]:
    """I problemi di una risposta, se le due frasi ci sono e stanno in sezioni diverse."""
    for one in next((data["problems"] for data in _objects(answer)
                     if isinstance(data.get("problems"), list)), []):
        if not isinstance(one, dict):
            continue
        here, there = (places.get(str(one.get(name)).strip("<> ")) for name in (
            "sentence", "other"))
        kind, problem, change = (" ".join(str(one.get(name) or "").split()) for name in (
            "kind", "problem", "change"))
        if here and there and here.unit.key != there.unit.key and problem:
            yield _Clash(role, kind, *(said if not said or said[-1] in ".?!" else f"{said}."
                                       for said in (problem, change)), here, there)


def _is_real(clash: _Clash) -> bool:
    """Se lo conferma un altro giudice, o lo stesso se è solo."""
    answer = _ask(get_prompt("WHOLE_CHECK").format(
        kind=clash.kind, problem=clash.problem, change=clash.change or "none",
        title=clash.here.unit.title, sentence=clash.here.text(around=2),
        other_title=clash.there.unit.title, other=clash.there.text(around=2)),
        next((role for role in critics() if role != clash.role), clash.role), [])
    return re.findall(r"\b(?:REAL|MINOR|WRONG)\b", answer)[-1:] == ["REAL"]


# ============================================================================
# Il modello
# ============================================================================

def _ask(prompt: str, role: str, failed: list[LLMUnavailable]) -> str:
    """La risposta del modello, vuota se rifiuta, non la finisce o a questa domanda non ne dà
    (``about_the_request``: gli errori vanno in ``failed``)."""
    try:
        return llm_call_with_retry(get_llm(role, thinking_enabled=True, reasoning_effort="max"),
                                   prompt, base_delay=5.0, max_delay=60.0)
    except LLMUnavailable as exc:
        if not about_the_request(exc):
            raise
        failed.append(exc)
        logger.warning("Dal Critic (%s) nessuna risposta: %s", role, exc)
    except RuntimeError as exc:
        logger.warning("Risposta del Critic (%s) non utilizzabile: %s", role, exc)
    return ""


def _objects(answer: str) -> Iterator[dict[str, Any]]:
    """Gli oggetti JSON di una risposta e quelli delle loro liste, anche se attorno c'è altro o se
    l'ultimo è tagliato."""
    decoder = json.JSONDecoder(strict=False)
    at = answer.find("{")
    while at >= 0:
        try:
            data, end = decoder.raw_decode(answer, at)
            answers.whole(data)
        except (ValueError, RecursionError):
            end = at + 1
        else:
            yield data
            yield from (one for inside in data.values() if isinstance(inside, list)
                        for one in inside if isinstance(one, dict))
        at = answer.find("{", end)


# ============================================================================
# Il nodo
# ============================================================================

def verify(state: SurveyState, *, evidence: Evidence) -> dict[str, Any]:
    """Nodo LangGraph: verifica le sezioni appena scritte o corrette, ``_SECTIONS`` insieme.

    Returns:
        Dict parziale con ``verification_results``, ``sections``, ``current_phase``, ``errors``,
        ``metadata``.
    """
    sections, before = get_sections_from_state(state), get_verifications_from_state(state)
    outline = get_outline_from_state(state)
    drafted = [(unit, sections[unit.key]) for unit in outline
               if unit.key in sections and sections[unit.key].status == SectionStatus.DRAFTED]
    start = time.perf_counter()
    for unit, draft in drafted:
        # Legge il catalogo, che è di questo thread solo; dopo una ripresa serve anche il corpo.
        evidence.for_unit(unit, survey.body(unit, outline, sections), draft)
    asked: dict[Future[Verified], str] = {}
    try:
        with ThreadPoolExecutor(_SECTIONS, thread_name_prefix="section") as pool:
            try:
                for unit, draft in drafted:
                    asked[pool.submit(
                        verify_section, unit, draft, evidence, before.get(unit.key))] = unit.key
                for done in as_completed(asked):
                    _tell(asked[done], done)
            except (PaperHunterError, KeyboardInterrupt):
                cost_meter.stop()
                pool.shutdown(wait=False, cancel_futures=True)
                print_warning("Il comando si ferma appena rispondono le richieste già partite.")
                raise
    except (PaperHunterError, KeyboardInterrupt):
        if (kept := _judged(asked))["sections"]:
            # Sono pagate: la ripresa ricomincia da qui, con quelle che restano.
            run_checkpoints.save("write", updated(state, kept))
        raise
    out = _judged(asked)
    passed = sum(result["passed"] for result in out["verification_results"].values())
    logger.info("Critic: %d sezioni verificate, %d da rivedere, %d fallite, %.0f s", passed,
                len(out["sections"]) - passed, len(out["errors"]), time.perf_counter() - start)
    return {
        **out,
        "current_phase": PipelinePhase.VERIFYING.value,
        "metadata": {**state.get("metadata", {}), "critic_model": ", ".join(
            map(model_for_role, critics()))},
    }


def _tell(key: str, done: Future[Verified]) -> None:
    """Dice com'è andata una sezione; un guasto che ferma il comando si rilancia."""
    failed = done.exception()
    if isinstance(failed, (PaperHunterError, KeyboardInterrupt)):
        raise failed
    if isinstance(failed, CancelledError):
        return  # l'ha fermata il guasto di un'altra, che arriva
    if failed:  # le altre si pagano: vanno avanti
        logger.error("Sezione '%s' non verificata: %s", key, failed, exc_info=failed)
        return
    draft, result = done.result()
    said = (f"Sezione '{key}': {result.supported} citazioni sostenute su "
            f"{result.total_citations}")
    if result.passed:
        print_success(f"{said}, verificata")
    else:
        print_warning(f"{said}, {len(draft.defects)} difetti da correggere")


def _judged(asked: Mapping[Future[Verified], str]) -> dict[str, Any]:
    """Ciò che le sezioni finite cambiano nello stato, nell'ordine dell'outline."""
    checked: dict[str, dict[str, Any]] = {}
    results: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for done, key in asked.items():
        failed = done.exception() if done.done() and not done.cancelled() else CancelledError()
        if failed is None:
            draft, result = done.result()
            checked[key], results[key] = draft.to_dict(), result.to_dict()
        elif not isinstance(failed, (CancelledError, PaperHunterError, KeyboardInterrupt)):
            errors.append(f"Sezione '{key}' non verificata: {failed}")
    return {"sections": checked, "verification_results": results, "errors": errors}
