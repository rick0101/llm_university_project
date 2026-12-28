"""Il ruolo di ogni frase di un documento (``SentenceRole``) e le opere di cui parla.

- **OWN**: gli autori parlano di sé («we», «this paper», «Table 2», il nome del loro lavoro), o una
  frase senza segnali che nello stesso paragrafo ne continua una così, dove gli autori dicono ciò
  che hanno fatto (non nei Related Work, né in una rassegna, se non è di quelle che raccolgono gli
  studi con metodo: ciò che si vede mettendoli insieme è di chi l'ha fatto). In molti campi si
  scrive al passivo: una frase al passato dei metodi o dei risultati, se lì non si è parlato
  d'altri, è loro («The films were heated»).
- **REPORTED**: cita o nomina un'opera e non parla degli autori, o riprende la frase prima che lo
  faceva («They …», «This attack …»).
- **MIXED**: le due cose insieme, o un'opera altrui nominata dove gli autori dicono ciò che hanno
  fatto («GCG reaches 45%» nei risultati).
- **BACKGROUND**: tutto il resto, cioè chi parla non si sa.

OWN si dà solo quando è sicuro: serve a dire che un contributo è degli autori, e darlo a chi non
l'ha fatto è l'errore peggiore.
"""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Optional

from paperhunter.attribution import aliases
from paperhunter.attribution.aliases import Mark
from paperhunter.catalog import citations
from paperhunter.catalog.store import Catalog
from paperhunter.ingestion import passages
from paperhunter.models import Callout, DocId, PassagePayloadV4, SectionRole, SentenceRole, WorkId

OWN, REPORTED, MIXED, BACKGROUND = (SentenceRole.OWN, SentenceRole.REPORTED, SentenceRole.MIXED,
                                    SentenceRole.BACKGROUND)

_KIND_OF_STUDY = (
    r"(?:randomi[sz]ed|controlled|clinical|pilot|prospective|retrospective|cross-sectional|cohort|"
    r"observational|longitudinal|case-control|double-blind|multi-?cent(?:er|re)|systematic|scoping|"
    r"narrative|literature|critical|short|theoretical|numerical|computational|experimental|"
    r"qualitative|quantitative|exploratory|descriptive|comparative|research|review|survey|"
    r"position)")
_WORK = (rf"(?: {_KIND_OF_STUDY}){{0,3}} (?:paper|work|study|survey|article|research|thesis|report|"
         r"dissertation|sok|review|meta-analysis|trial|essay|chapter|investigation)\b")
_WE = re.compile(
    r"\b(?:we|our|ours|(?-i:us)|ourselves)\b|\b(?:the|these) authors of this\b|"
    r"\b(?-i:Tables?|Figures?|Figs?\.?|Schemes?|Sections?|Appendix|Algorithm|Theorem|Lemma|"
    r"Proposition|Corollary)\s*[\dA-Z]|"
    rf"\bthe (?:present|current){_WORK}|"
    rf"\b(?:aims?|purposes?|objectives?|goals?|scope) of this{_WORK}", re.IGNORECASE)
# Chi scrive da solo dice «I»: non «type I» né «phase I», e non dove gli autori sono più d'uno, che
# possono riportare le parole di chi hanno intervistato.
_I = re.compile(
    r"(?:^|[,;:(—–]\s*|\b(?i:that|as|while|when|if|which|because|where|whether|so|then|what|how|"
    r"than|paper|article|essay|work|chapter|thesis|here|now|first|second|finally|therefore|thus|"
    r"also|although|though|since|before|after|below|above|and|but|or)\s+)"
    r"I\s+(?!(?:is|are|and|or|of|in|for|to|with|on|at)\b)[a-z]|\b(?i:my|myself)\b")
# Dopo una frase su altri può essere il loro: «In this work, the authors …», «The proposed method …»
_THIS_WORK = re.compile(rf"\bthis{_WORK}|\bthe proposed\b", re.IGNORECASE)
# In un sommario sono quelli del paper: «The authors compare …», «These results suggest …».
_ITS_OWN = re.compile(r"\b(?:the|these) (?:authors?|study|paper|article|trial|research|results|"
                      r"findings|review|analys[ei]s|experiments?)\b", re.IGNORECASE)
_QUOTED = re.compile(r"“[^”]*”|\"[^\"]*\"")
_ET_AL = re.compile(r"\bet\.? al\b|\b(?:and|&) (?:colleagues|co-?workers)\b")
# Gli altri senza un nome: «Prior work shows …», «Existing drugs …», «The authors report …», «It has
# been shown that …».
_BEFORE_US = r"(?:prior|previous|earlier|existing|recent|related|past|original)"
_OTHERS = re.compile(
    rf"\b{_BEFORE_US}\s+(?:[\w-]+\s+){{0,3}}?"
    r"(?:work|stud(?:y|ies)|research|paper|article|report|literature|trial|review|meta-analys[ei]s|"
    r"investigation|finding|evidence|theor(?:y|ies)|attack|defen[cs]e|method|approach|technique|"
    r"algorithm|benchmark|dataset|system|survey|effort)(?:e?s)?\b|"
    r"^(?:[\w-]+(?: [\w-]+)?, )?(?:(?:the|these|those|many|most|some|several|all|few) )?"
    r"(?:prior|previous|earlier|existing|recent|past)(?:ly)? [a-z]|"
    r"\b(?:has|have) (?:\w+ )?been (?:\w+ly )?(?:shown|reported|demonstrated|proposed|suggested|"
    r"described|studied|investigated|established|known)\b|"
    r"\b(?:was|were) (?:recently|previously|originally|first|initially) (?:shown|reported|"
    r"demonstrated|proposed|described|discovered|introduced|developed|observed|identified|found|"
    r"published|intended)\b|"
    r"\b(?:authors|researchers|investigators|scholars)\b(?! of this)", re.IGNORECASE)
_SURVEY = re.compile(r"\b(?:survey|review|overview|sok|taxonomy)\b", re.IGNORECASE)
# Un'indagine fatta con un questionario o con un telescopio, e altre parole con dentro «review».
_NOT_A_SURVEY = re.compile(
    r"\b(?:cross-sectional|national|nationwide|online|web-based|internet|telephone|postal|field|"
    r"population(?:-based)?|household|questionnaire|health|panel|sky|geological|x-ray|photometric|"
    r"spectroscopic)(?: [\w-]+){0,2} survey\b|"
    r"\bsurvey (?:data|experiment|study|evidence|respondents?|results|questions?|among)\b|"
    r"\b(?:peer|code|judicial|chart|record|product|book)[- ]review\b", re.IGNORECASE)
# Una rassegna che raccoglie gli studi con metodo ha risultati suoi: ciò che si vede mettendoli
# insieme. Se il titolo non lo dice lo dicono quelli delle sue sezioni: almeno due di questi passi.
_POOLS = re.compile(
    r"\b(?:systematic|scoping|umbrella|realist|rapid|integrative)(?: [\w-]+){0,2} (?:re|over)view|"
    r"\bmeta[- ]?(?:analys[ei]s\b|analytic(?:al)?(?: [\w-]+)? (?:review|study|synthes|evaluation)|"
    r"synthe|regression|ethnograph|research)|\bevidence synthes", re.IGNORECASE)
# Non è una di loro chi ne parla: «A method for network meta-analysis», «Automating systematic
# reviews», «Bias in meta-analysis».
_OF_POOLS = re.compile(
    r"\b(?:for|in|about|automat\w+|conducting|reporting|performing|writing|screening)(?: (?:an?|"
    r"the|network|living|updated|cochrane|rapid|faster|systematic reviews?|and|or))*\s*$",
    re.IGNORECASE)
_STEPS = tuple(re.compile(step, re.IGNORECASE) for step in (
    r"\bsearch (?:strateg|method)|\bliterature search", r"\bdata extraction\b", r"\brisk of bias\b",
    r"\bstud(?:y|ies) selection\b|\bselection (?:criteria|of (?:\w+ )?studies)\b",
    r"\bincluded (?:studies|trials)\b"))
# Di uno solo di quegli studi parla «one large, blinded trial», «the study by Brown», «the SPRINT
# study was …», «Smith 2010» («this study» è la rassegna).
_STUDY = r"(?i:study|trial|RCT|paper|article|cohort)"
_LIKE = (r"(?:(?!(?i:and|are|at|by|each|every|for|from|in|is|of|on|or|per|that|to|was|were|when|"
         r"which|with|present|current|whole|entire|overall)\b)[\w-]+,? )")
_NO_AUTHOR = (r"(?:January|February|March|April|May|June|July|August|September|October|November|"
              r"December|Spring|Summer|Autumn|Fall|Winter|In|Since|Until|Between|From|By|After|"
              r"Before|During|Of|Early|Late|Year|Version|Excel|Office|Windows|Handbook|Statement)")
_ONE_OF_THEM = re.compile(
    rf"\b(?i:one|another|an?) {_LIKE}{{0,5}}?{_STUDY}\b|\b{_STUDY} (?:by|from) [A-Z]|"
    rf"\b(?i:this|that|the) {_LIKE}{{1,3}}?(?i:study|cohort)(?=[,;]| (?:was|were|had|has|found|"
    r"show(?:ed|s)|reported|did|used|compared|included|concluded|suggested|also|in which)\b)|"
    rf"(?<![\w-])(?!{_NO_AUTHOR}\b)[A-Z][a-z][\w'’-]* (?:19|20)\d\d[a-z]?\b")
_THE_TRIAL = re.compile(rf"\b(?i:this|that|the) {_LIKE}{{0,3}}?(?i:trial|RCT)\b")
# Un testo lungo almeno tante frasi parla del lavoro d'altri, se ne ha tante con un richiamo.
_LONG, _MOSTLY_CITES = 50, 0.4
# Il titolo di una sezione che parla di lavori altrui: non «Baseline characteristics» dei pazienti,
# né «Treatment-related events».
ABOUT_OTHERS = re.compile(
    r"\b(?:existing|prior|previous|baselines)\b|(?<!-)\brelated\b(?! to\b)|"
    r"(?<!from )(?<!at )(?<!to )\bbaseline(?=\W*$| (?:method|model|approach|algorithm|system|"
    r"attack|defen[cs]e|technique|comparison|selection|detail|configuration|implementation)"
    r"(?:e?s)?\b)",
    re.IGNORECASE)
_RESUMES = re.compile(
    r"(?:They|Their|These|Those|It|Its|He|She|His|Her|This|That|Such|The (?:authors?|former|latter|"
    r"(?:same|resulting|original) \w+))\b")
# Ciò che si è fatto e visto si racconta al passato, anche senza dire chi: «The films were heated»,
# «Mortality fell to 3%». Ciò che si sapeva già è al presente.
_TOLD = re.compile(
    r"\b(?:was|were|had|did|showed|exhibited|fell|rose|began|became|underwent|gave|led|took)\b",
    re.IGNORECASE)
# Le parti di un sommario diviso in parti, «METHODS: …», «Results 58 patients …»: dai metodi in poi
# dice che cosa si è fatto e visto, prima che cosa si sapeva.
_PART = (r"(?:study |trial |research |main |primary |key |principal |authors['’]? )?(?:{0})"
         r"(?: (?:measures?|analys[ei]s|registration))?")
_KNOWN_PARTS = _PART.format(
    r"backgrounds?|introduction|context|importance|rationale|objectives?|purposes?|aims?|goals?|"
    r"hypothes[ei]s|questions?|problem|summary of background data")
_DONE_PARTS = _PART.format(
    r"methods?|methodology|materials?|designs?|settings?|participants|patients|subjects|sample|"
    r"interventions?|exposures?|outcomes?|measure(?:ment)?s?|data sources?|(?:study|studies) "
    r"selection|(?:data )?(?:extraction|synthesis|collection)|search methods|selection criteria|"
    r"eligibility criteria|results?|findings|conclusions?|interpretation|discussion|"
    r"implications?|significance|meaning|limitations?")
_LAST_PARTS = _PART.format(
    r"conclusions?|interpretation|discussion|implications?|significance|meaning")


def _label(part: str) -> re.Pattern[str]:
    """Una frase che comincia col nome di una parte, staccato dal resto; in ``bare`` il nome, se a
    dirlo sono solo le maiuscole: «RESULTS Thirty adults …», ma anche «Design Thinking is …»."""
    names = rf"{part}(?:(?: and | & |[/,] ?){part})*"
    return re.compile(rf"\W*(?:(?i:{names})(?:\s*[:.]| [–—-] |[–—])|"
                      rf"(?=[A-Z])(?P<bare>(?i:{names}))[ -](?=[A-Z\d]))")


_KNOWN, _DONE, _ENDS = map(_label, (_KNOWN_PARTS, _DONE_PARTS, _LAST_PARTS))
_AIM = re.compile(rf"\W*(?i:{_KNOWN_PARTS})\W*(?:(?:was|were|is|are) )?(?i:to)\b")
_ENDING = 6  # frasi di una conclusione: più in là può esserci l'introduzione, finita nel sommario
_FLOATS = frozenset({SectionRole.CAPTION, SectionRole.TABLE})
_DONE_BY_US = frozenset({
    SectionRole.ABSTRACT, SectionRole.METHOD, SectionRole.EXPERIMENTS, SectionRole.RESULTS,
    SectionRole.DISCUSSION, SectionRole.LIMITATIONS, SectionRole.CONCLUSION, SectionRole.APPENDIX,
    SectionRole.CAPTION, SectionRole.TABLE})
# Dove una frase al passato lo è quasi sempre: non nelle didascalie e nelle appendici, che riportano
# anche esempi e testi d'altri, né nelle conclusioni.
_TOLD_THERE = _DONE_BY_US - {
    SectionRole.CONCLUSION, SectionRole.APPENDIX, SectionRole.CAPTION, SectionRole.TABLE}


def is_survey(title: str) -> bool:
    """Vero per il titolo di una rassegna, che parla soprattutto del lavoro d'altri."""
    return bool(_SURVEY.search(_NOT_A_SURVEY.sub(" ", title))) or _is_pooled(title)


def pools_studies(title: str, sections: Collection[str] = ()) -> bool:
    """Vero per una rassegna sistematica o una meta-analisi, dal suo titolo e da quelli delle sue
    sezioni."""
    return _is_pooled(title) or sum(
        any(step.search(section) for section in sections) for step in _STEPS) >= 2


def _is_pooled(title: str) -> bool:
    title = _NOT_A_SURVEY.sub(" ", title)
    return any(not _OF_POOLS.search(title, 0, found.start()) for found in _POOLS.finditer(title))


def passages_of(catalog: Catalog, doc_id: DocId, title: str) -> list[PassagePayloadV4]:
    """I passaggi di un documento, col ruolo di ogni frase e le opere di cui parlano."""
    marks, work_of = citations.marks(catalog, doc_id)
    work = catalog.get_work(catalog.work_for_doc(doc_id) or "")
    return annotate(passages.load(doc_id), marks, work_of, title,
                    alone=work is not None and len(work.authors) == 1)


def annotate(found: Sequence[PassagePayloadV4], marks: Mapping[str, Sequence[Mark]],
             work_of: Mapping[str, WorkId], title: str, *, alone: bool = False
             ) -> list[PassagePayloadV4]:
    """I passaggi con i campi di attribuzione.

    Args:
        found: Tutti i passaggi di un documento, in ordine.
        marks: I richiami di ogni frase, anche quelli senza voce.
        work_of: L'opera di ogni voce, se è riconosciuta.
        title: Il titolo del lavoro.
        alone: L'autore è uno solo, e può parlare di sé con «I».
    """
    texts = {sid: passage.text[span.start:span.end]
             for passage in found for sid, span in zip(passage.sids, passage.sent_spans)}
    marked = [(text, marks.get(sid, ())) for sid, text in texts.items()]
    own = aliases.title_name(title)
    ref_of = aliases.find(marked, own, work_of)
    known = aliases.pattern([*ref_of, *([own] if own else [])])
    unknown = aliases.pattern(aliases.others(marked, own) - ref_of.keys())
    names = {sid: list(known.finditer(text)) if known else [] for sid, text in texts.items()}
    pools = pools_studies(title, {name for passage in found for name in passage.section_path})
    abstract = {sid for passage in found if passage.section_role is SectionRole.ABSTRACT
                for sid in passage.sids}
    signals = {}
    for sid, text in texts.items():
        ours = _QUOTED.sub("", text)
        signals[sid] = _Signals(
            we=bool(_WE.search(ours) or alone and _I.search(ours)) or any(
                name[0] == own for name in names[sid]),
            this_work=bool(_THIS_WORK.search(ours)), its_own=bool(_ITS_OWN.search(ours)),
            cites=bool(marks.get(sid) or _ET_AL.search(text)),
            names=any(name[0] != own for name in names[sid]),
            others=bool(_OTHERS.search(text) or unknown and unknown.search(text)
                        or pools and (_ONE_OF_THEM.search(text)
                                      or sid not in abstract and _THE_TRIAL.search(text))),
            told=bool(_TOLD.search(ours)))
    body = [bool(marks.get(sid)) for passage in found for sid in passage.sids
            if passage.section_role is not SectionRole.APPENDIX]
    roles = _roles(found, texts, signals, _opened({
        sid: text for sid, text in texts.items() if sid in abstract}), pools=pools, survey=(
            not pools and (is_survey(title) or (
                len(body) >= _LONG and sum(body) > _MOSTLY_CITES * len(body)))))
    annotated = []
    for passage in found:
        callouts = [callout.model_copy(update={"work_id": work_of.get(callout.ref_local_id)})
                    for callout in passage.callouts]
        cited = {(callout.sid, callout.ref_local_id) for callout in callouts}
        callouts += [
            Callout(start=span.start + name.start(), end=span.start + name.end(),
                    ref_local_id=ref_of[name[0]], work_id=work_of.get(ref_of[name[0]]), sid=sid)
            for sid, span in zip(passage.sids, passage.sent_spans) for name in names[sid]
            if name[0] != own and (sid, ref_of[name[0]]) not in cited]
        sent_attr = {sid: roles[sid] for sid in passage.sids}
        annotated.append(passage.model_copy(update={
            "callouts": sorted(callouts, key=lambda callout: (callout.start, callout.end)),
            "cited_work_ids": sorted({c.work_id for c in callouts if c.work_id}),
            "has_reported": not {REPORTED, MIXED}.isdisjoint(sent_attr.values()),
            "own_ratio": sum(role is OWN for role in sent_attr.values()) / len(sent_attr),
            "sent_attr": sent_attr}))
    return annotated


@dataclass(frozen=True)
class _Signals:
    """Che cosa si vede in una frase da sola."""

    we: bool  # gli autori parlano di sé
    this_work: bool  # anche, se la frase prima non parlava d'altri
    its_own: bool  # anche, in un sommario
    cites: bool
    names: bool  # nomina un'opera citata altrove
    others: bool  # parla d'altri, senza dire quale opera
    told: bool  # racconta che cosa è stato fatto o visto, senza dire da chi


def _opened(abstract: Mapping[str, str]) -> dict[str, float]:
    """Le frasi che aprono una parte di un sommario, e per quante frasi, questa compresa, vi si dice
    che cosa si è fatto e visto: nessuna, dove si dice che cosa si sapeva. Un nome che solo le
    maiuscole staccano dal resto vale se è tutto maiuscolo, o se il sommario ne ha un altro."""
    found = {sid: (label, 0) for sid, text in abstract.items() if (label := _KNOWN.match(text))}
    found |= {sid: (label, _ENDING if _ENDS.match(text) else math.inf) for sid, text
              in abstract.items() if sid not in found and (label := _DONE.match(text))}
    return {sid: long for sid, (label, long) in found.items()
            if len(found) > 1 or not label["bare"] or label["bare"].isupper()}


def _roles(found: Sequence[PassagePayloadV4], texts: Mapping[str, str],
           signals: Mapping[str, _Signals], opened: Mapping[str, float], *, pools: bool,
           survey: bool) -> dict[str, SentenceRole]:
    """Il ruolo di ogni frase. ``voice`` è di chi si stava parlando nel paragrafo: OWN, REPORTED,
    MIXED (di altri, ma forse anche degli autori) o nessuno. ``opened``: v. ``_opened``."""
    roles: dict[str, SentenceRole] = {}
    voice: Optional[SentenceRole] = None
    path: Optional[list[str]] = None
    left = 0.0  # frasi del sommario che dicono ancora che cosa si è fatto e visto
    begun = False  # in quel sommario gli autori hanno già parlato di sé
    for passage in found:
        # Le righe di una tabella di chi raccoglie gli studi sono di chi li ha fatti.
        ours = passage.section_role in _DONE_BY_US and not survey and not (
            pools and passage.section_role in _FLOATS) and not any(
            ABOUT_OTHERS.search(title) for title in passage.section_path)
        abstract = passage.section_role is SectionRole.ABSTRACT
        end = None
        for sid, span in zip(passage.sids, passage.sent_spans):
            if end is None:  # tra due passaggi non si sa se il paragrafo è lo stesso
                voice = voice if voice is not OWN and passage.section_path == path else None
            elif "\n\n" in passage.text[end:span.start] and not texts[sid][:1].islower():
                voice = None  # in minuscolo continua quello di prima, dopo una formula
                left = left if left == math.inf else 0
            end = span.end
            said = signals[sid]
            if left == 1:  # la conclusione finisce qui
                voice = None
            left = opened.get(sid, max(0, left - 1)) if abstract else 0
            # Un sommario parla del suo paper, anche dopo una frase su ciò che si sapeva già.
            itself = said.we or (
                said.this_work or said.its_own or _AIM.match(texts[sid]) is not None if abstract
                else said.this_work and not said.others and voice in (None, OWN))
            resumes = voice is REPORTED and _RESUMES.match(texts[sid]) is not None
            if said.cites or said.names or resumes:
                only_named = not said.cites and not resumes
                role = MIXED if itself or only_named and ours else REPORTED
            elif itself or voice is OWN and ours and not said.others:
                role = OWN
            else:
                role = BACKGROUND
            told = not said.others and ours and (left > 0 or (
                said.told and passage.section_role in _TOLD_THERE
                and (voice is None or abstract and _RESUMES.match(texts[sid]) is None)))
            # Vale per questa frase da sola: la prossima può essere una cosa che si sapeva già.
            roles[sid] = OWN if role is BACKGROUND and told else role
            if role is REPORTED and left != math.inf:
                left = 0
            begun = abstract and (begun or itself)
            if role is not BACKGROUND or (left > 0 or begun) and roles[sid] is OWN:
                voice = roles[sid]
            elif said.others:
                voice = MIXED
        path = passage.section_path
    return roles
