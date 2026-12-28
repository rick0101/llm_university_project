"""
Una sezione scritta per punti.

Un modello piccolo, con tutto il materiale davanti, racconta i paper uno dopo l'altro. Qui il lavoro
è diviso: chi fa il piano (ruolo ``planner``) legge tutto e sceglie che cosa sostenere, con le opere
che lo provano o lo limitano e le loro frasi; chi scrive (``writer``) fa un capoverso alla volta, e
vede solo le frasi del suo punto e il testo fin lì; l'ultimo capoverso dice che cosa scegliere. La
tabella è una richiesta a parte (``writer_agent``). Anche le sfide aperte e la conclusione, che
parlano di tutto il survey, si scrivono così, coi loro prompt (``_FORMS``): un punto delle prime è
un problema, con perché resta aperto e che cosa lo chiuderebbe, e non hanno una chiusura.

Come finisce un capoverso lo decide il codice. Lasciato a sé, un modello piccolo mette in fondo a
ognuno la sua morale, quasi sempre che qualcosa «non si sa», e a ogni chiusura a che cosa si
rinuncia: chi legge il survey intero sente la stessa frase cento volte. Così uno sì e uno no finisce
sui fatti, che la tesi con cui si apre ha già spiegato, e una rinuncia la può dire solo la chiusura
dell'ultima sezione di un capitolo.

Una voce del piano si controlla come una frase della bozza (``draft.defects_of``): se non regge, chi
scrive ne vede solo le frasi della fonte, e se non ne ha una da citare si toglie. Il piano si
richiede, una volta, solo se così un punto intero non sta più in piedi, o se un paper diverso dagli
altri (``SectionOutline.unlike``) non serve a nessun punto: rifarlo per una svista costa quanto
farlo. Se il piano lo usa una volta sola, chi scrive gli dà due frasi: con una ne avrebbe metà degli
altri.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any, NamedTuple

from paperhunter.agents import draft as drafts
from paperhunter.agents.context import Context
from paperhunter.agents.draft import Sources
from paperhunter.agents.state import SectionOutline
from paperhunter.llm import answers
from paperhunter.models import BibKey
from paperhunter.structure.differences import AGAINST
from paperhunter.utils.logging_setup import get_logger
from paperhunter.utils.prompt_loader import get_prompt

logger = get_logger(__name__)

_CLOSING, _EACH = 130, 130  # parole che si chiedono per la chiusura e per un capoverso
_A_PROBLEM = 160  # e per una sfida aperta: anche perché lo è, e che cosa la chiuderebbe
_COMES = 150  # quante ne ha poi l'una o l'altro, in media: due survey, 180 capoversi
_FEWEST, _MOST = 2, 7  # punti di una sezione
SHORTEST = _COMES * (_FEWEST + 1)  # parole della prosa più corta che confronta dei paper
_APART = ("  This paper is unlike the others of the section. {note}Give it two sentences, from "
          "those below: one on what it does differently, one on what that changes for the claim.\n")
_NOTED = ("A reader who compared it with the papers closest to it noted: \"{}\" This says where to "
          "look, and is not a source: write nothing about other papers that the sentences below do "
          "not say. ")
_ON_FACTS = (
    "It ends on its evidence: the last sentence is the fact that limits or sharpens the claim "
    "most, with its citation. What the facts mean together is the claim, which opens the "
    "paragraph: do not say it again at the end.")
_ON_LESSON = (
    "Its last sentence is yours, without a citation, and so without names and numbers: what the "
    "reader takes from these facts together, which none of them says alone, and no more firmly "
    "than they allow. It could be: \"{}\" It says what changes, or what to do, and for whom, as "
    "in \"Whoever cannot measure how a detector does under a cover should assume that it does far "
    "worse\": not the claim again, nor only that something is not shown, or stays open.")
_ON_CASE = "It ends on its last case, without general advice after it."
_ON_THEN = (
    "It ends with this, as far as the facts of the cases show it: \"{}\" One sentence, in words of "
    "your own, without names, numbers and citations, as in \"Whoever can afford only one can "
    "rather do without the convenience: a sensor to change costs less than a fire that nobody has "
    "noticed\".")
_ON_LAST = (
    "It ends with this, the last sentence of the survey: \"{}\" In words of your own, without "
    "names, numbers and citations, as in \"Whoever tests the next detector should first let it "
    "grow old\".")
_TOLD = ("  The text so far has given its numbers: say in words what they decide, without them, in "
         "a sentence that can be checked alone.\n")
_PLAN = re.compile(r'\{\s*"points"')
_BARE = re.compile(r"\s*(\(P\d+\))|\bP(\d+)\b(?!\W{0,2}s\d)")  # «(P3)», «P3»; non «P3.s17»
_PARAGRAPH = re.compile(r"<p>\s*(\S.*?)\s*(?:</p>|\Z)", re.DOTALL)
_HEADING = re.compile(r"\A(?:#+ [^\n\[]*\n\s*)*(?:#+ )?")  # chi scrive ripete il titolo in cima
_STOP = re.compile(r"(?<!\bal)(?<!\bvs)(?<!\.\w)[.!?]+(?=\s+[A-Z(\"“]|\s*$)")

Ask = Callable[[str, re.Pattern[str], str], str]  # ``writer_agent.first_draft``


class _Item(NamedTuple):
    """Un'opera in un punto: che cosa fa e che cosa ne è venuto, come una frase della bozza.
    ``wrong``: che cosa quella frase ha che non va."""

    work: str
    role: str
    marked: str
    wrong: tuple[str, ...]


class _Part(NamedTuple):
    """Un punto, con che cosa lo lega al precedente e che cosa se ne ricava, o un caso della
    scelta. Un problema aperto ha anche un titolo, perché lo è ancora e che cosa lo chiuderebbe;
    una cosa da ricordare, che cosa hanno in comune le sezioni che la dicono; un consiglio, che
    cosa fare e in quale sezione lo si mostra, invece delle opere."""

    says: str
    evidence: list[_Item]
    link: str = ""
    so_what: str = ""
    title: str = ""
    hard: str = ""
    settle: str = ""
    across: str = ""
    do: str = ""
    where: str = ""


class _Plan(NamedTuple):
    """``then``: a che cosa rinunciare, o che cosa ancora non si sa."""

    points: list[_Part]
    rule: str
    cases: list[_Part]
    then: str = ""


class _Form(NamedTuple):
    """Come si scrive un tipo di sezione: i prompt del piano, di un punto e della chiusura, se ce
    l'ha, e come finisce; ``asks`` e ``advice``: che cosa vuole di ogni punto e di ogni caso oltre
    alle opere; ``fewest``: quanti punti, almeno."""

    plan: str
    point: str
    closing: str = ""
    then: str = ""
    asks: tuple[str, ...] = ()
    advice: tuple[str, ...] = ()
    fewest: int = _FEWEST


_BODY = _Form("WRITER_PLAN", "WRITER_PARAGRAPH", "WRITER_CHOICE", _ON_THEN)
# Le parti di tutto il survey che si scrivono per punti, per tipo.
_FORMS = {"discussion": _Form("WRITER_PROBLEMS", "WRITER_PROBLEM",
                              asks=("title", "hard", "settle")),
          # I consigli non citano: con due punti avrebbe quattro opere, meno di quante ne servono.
          "conclusion": _Form("WRITER_LESSONS", "WRITER_LESSON", "WRITER_ADVICE", _ON_LAST,
                              asks=("across",), advice=("do", "where"), fewest=3)}


def for_whole(unit: SectionOutline) -> bool:
    """Se è una parte che parla di tutto il survey e si scrive per punti."""
    return unit.section_type in _FORMS


def paragraphs(unit: SectionOutline) -> int:
    """Quanti ne ha una sezione prima della chiusura, uno per punto."""
    form = _FORMS.get(unit.section_type, _BODY)
    return min(max(round((unit.target_length_words - _CLOSING) / _EACH if form.closing else
                         unit.target_length_words / _A_PROBLEM), form.fewest), _MOST)


def length(unit: SectionOutline) -> int:
    """Quante parole avrà la prosa di una sezione, più o meno: almeno due capoversi e la chiusura,
    anche se se ne chiedono meno."""
    return _COMES * (paragraphs(unit) + 1)


def prose(unit: SectionOutline, material: Context, rest: str, ask: Ask,
          endings: Sequence[str] = (), last: bool = False) -> str:
    """La prosa della sezione come la scrive il modello, senza la tabella. ``rest``: il resto del
    survey (``survey.digest``); ``endings``: come comincia la chiusura delle altre sezioni;
    ``last``: se è l'ultima del suo capitolo.

    Raises:
        RuntimeError: il piano non si può usare, o un capoverso non arriva.
    """
    form = _FORMS.get(unit.section_type, _BODY)
    plan = _planned(unit, form, material, rest, paragraphs(unit), ask)
    words = max(unit.target_length_words - _CLOSING * bool(form.closing),
                _FEWEST * _EACH) // len(plan.points)
    text: list[str] = []
    used = Counter(key for part in (*plan.points, *plan.cases) for item in part.evidence
                   for key in set(drafts.keys(item.marked)))
    # Con chi confrontarlo l'ha già deciso il piano.
    apart = {source.key: unit.unlike[name].partition(AGAINST)[0].strip()
             for n, name in enumerate(unit.papers, start=1)
             if name in unit.unlike and (source := material.sources.get(n))
             and used[source.key] == 1}

    def write(block: str, **fields: Any) -> None:
        answer = ask(get_prompt(block).format(
            title=unit.title, before="\n\n".join(text) or
            "(nothing: this paragraph opens the section, and goes straight to its claim)",
            **fields), _PARAGRAPH, "writer")
        if not (found := _PARAGRAPH.search(answer)):
            raise RuntimeError("un capoverso non arriva")
        text.append(" ".join(_HEADING.sub("", found[1]).split()))

    for left, point in zip(range(len(plan.points), 0, -1), plan.points):
        write(form.point, claim=point.says, link=point.link or "-",
              words=int(round(min(words, 1.3 * _EACH), -1)),
              evidence=_shown(point.evidence, material.sources, apart),
              ending=_ON_FACTS if left % 2 or not point.so_what else _ON_LESSON.format(
                  point.so_what), heading=point.title, hard=point.hard, settle=point.settle,
              across=point.across)
        if point.title and not form.closing:
            text[-1] = f"### {point.title}\n\n{text[-1]}"
    if not form.closing:
        return "\n\n".join(text)
    told = _results(drafts.mark("\n\n".join(text), material.sources))
    ends = plan.then and (last or for_whole(unit))
    write(form.closing, rule=plan.rule or "first what the reader has in hand",
          endings="\n".join(f"- {one}" for one in endings) or "(no other section yet)",
          ending=form.then.format(plan.then) if ends else _ON_CASE,
          cases="\n\n".join(f"**Case {n}:** {case.says}\n\n" + (
              f"What to do there: {case.do}\nThe section that shows it: \"{case.where}\""
              if form.advice else _shown(case.evidence, material.sources, told=told))
              for n, case in enumerate(plan.cases, start=1)))
    return "\n\n".join(text)


# ============================================================================
# Il piano
# ============================================================================

def _planned(unit: SectionOutline, form: _Form, material: Context, rest: str, most: int,
             ask: Ask) -> _Plan:
    """Il piano con meno difetti fra due risposte; la seconda solo se la prima va rifatta."""
    least = max(most - 1, form.fewest)
    first = prompt = get_prompt(form.plan).format(
        title=unit.title, description=unit.description or unit.title,
        key_topics="; ".join(unit.key_topics) or "as above", material=material.text, survey=rest,
        points=f"{least} or {most}" if least < most else most)
    unlike = [n for n, name in enumerate(unit.papers, start=1) if name in unit.unlike]
    found: list[tuple[int, _Plan]] = []
    for again in (True, False):
        answer = ask(prompt, _PLAN, "planner")
        plan, problems, slips = _read(answer, form, material.sources, least, most, unlike)
        if len(plan.points) >= _FEWEST and (plan.cases or not form.closing):
            found.append((len(problems), plan))
        if not problems:
            break
        logger.warning("Sezione '%s': piano con %d difetti%s", unit.key, len(problems),
                       ", si richiede" if again else "")
        prompt = first + "\n\n" + get_prompt("PLANNER_RETRY").format(
            answer=answer.strip(), problems="\n".join(f"- {one}" for one in problems + slips))
    if not found:
        raise RuntimeError("il piano non si può usare")
    return min(found, key=lambda one: one[0])[1]


def _read(answer: str, form: _Form, sources: Sources, least: int, most: int,
          unlike: Sequence[int] = ()) -> tuple[_Plan, list[str], list[str]]:
    """Il piano di una risposta, con le sole voci che si possono citare; perché va rifatto, e le
    sviste di una voce sola: in inglese, le legge chi lo rifà. ``unlike``: i paper diversi dagli
    altri, che senza un posto nell'argomento finirebbero solo in tabella."""
    try:
        data = _by_authors(answers.parsed(answer, _PLAN), sources)
    except (ValueError, RecursionError) as exc:
        return _Plan([], "", []), [f"the answer is not valid JSON: {str(exc)[:200]}"], []
    points = [_part(one, "claim", ("link", "so_what", *form.asks), sources)
              for one in _dicts(data.get("points"))]
    cases = [_part(one, "case", form.advice, sources) for one in _dicts(data.get("choice"))]
    slips = [f"{name} {n}, {item.work or 'an item'}: {said}"
             for name, parts in (("point", points), ("case", cases))
             for n, part in enumerate(parts, start=1) for item in part.evidence
             for said in item.wrong]
    slips += [one.said for one in drafts.unsourced_names("\n\n".join(
        item.marked for part in (*points, *cases) for item in part.evidence), sources)]
    problems = []
    if not least <= len(points) <= most:
        problems.append(f"it has {len(points)} points: give {least} to {most}")
    if form.closing and not cases:
        problems.append("\"choice\" has no case")
    problems += [f"{kind} {n} has no \"{name}\"" for kind, parts, names in (
        ("point", points, form.asks), ("case", cases, form.advice))
        for n, one in enumerate(parts, start=1) for name in names if not getattr(one, name)]

    def usable(name: str, parts: Sequence[_Part], least_works: int) -> list[_Part]:
        kept = []
        for n, part in enumerate(parts, start=1):
            part = part._replace(evidence=[one for one in part.evidence if any(
                sources[p].said[sid].mark in "OMT" for p, sid in _said(one, sources))])
            works = len({key for one in part.evidence for key in drafts.keys(one.marked)})
            if not part.says:
                problems.append(f"{name} {n} does not say what it is")
            if works < least_works:
                problems.append(f"{name} {n} rests on {works or 'no'} "
                                f"{'work' if works == 1 else 'works'}: "
                                "add another one that shows it, limits it or contrasts with it")
            if part.says and (part.evidence if least_works else all(
                    getattr(part, name) for name in form.advice)):
                kept.append(part)
        return kept

    kept = usable("point", points, 2)
    there = {key for part in kept for one in part.evidence for key in drafts.keys(one.marked)}
    problems += [f"P{n} is marked UNLIKE THE OTHERS, and no point rests on it: make it evidence of "
                 "the point that it changes most, for what it does differently, or change a point"
                 for n in unlike if n in sources and sources[n].key not in there and any(
                     said.mark in "OM" for said in sources[n].said.values())]
    return _Plan(kept, _text(data.get("rule")), usable("case", cases, 0 if form.advice else 1),
                 _text(data.get("then"))), problems, slips


def _by_authors(value: Any, sources: Sources) -> Any:
    """Il piano con gli autori al posto di «P3», che è solo un'etichetta del materiale: una voce che
    la usa è giusta, e senza le sue parole chi scrive avrebbe solo le frasi della fonte."""
    if isinstance(value, dict):
        return {name: one if name == "sentences" else _by_authors(one, sources)
                for name, one in value.items()}
    if isinstance(value, list):
        return [_by_authors(one, sources) for one in value]
    return _BARE.sub(lambda found: "" if found[1] else (
        sources[int(found[2])].by if int(found[2]) in sources else found[0]), value) if isinstance(
            value, str) else value


def _part(given: dict[str, Any], says: str, names: Sequence[str], sources: Sources) -> _Part:
    return _Part(_text(given.get(says)), _items(given, sources), **{
        name: _text(given.get(name)) for name in names})


def _items(given: dict[str, Any], sources: Sources) -> list[_Item]:
    items = []
    for one in _dicts(given.get("evidence")):
        marked = drafts.mark(
            f"{'; '.join(filter(None, (_sentence(one.get(name)) for name in ('does', 'fact'))))} "
            f"[{_refs(one.get('sentences'))}].", sources)
        wrong = tuple(defect.said for defect in drafts.defects_of(marked, sources))
        if not wrong and not drafts.keys(marked):
            wrong = ("it does not give its sentences, as in \"P3.s17\"",)
        items.append(_Item(_text(one.get("work")), _text(one.get("role")) or "shows", marked,
                           wrong))
    return items


def _said(item: _Item, sources: Sources) -> list[tuple[int, str]]:
    """Le frasi di una voce che ci sono e che si possono citare: il numero del paper e il loro."""
    number = {source.key: n for n, source in sources.items()}
    return [(n, sid) for one in drafts.citations(item.marked) if (n := number.get(one.key))
            for sid in one.sids if (said := sources[n].said.get(sid)) and said.mark != "R"]


def _results(marked: str) -> set[tuple[BibKey, str]]:
    """I numeri che un testo dà come risultati, ognuno con la sua opera."""
    return {(one.key, number) for sentence in drafts.sentences(marked)
            for one in drafts.citations(sentence.text) for number in drafts.results(one.part)}


def _shown(evidence: Sequence[_Item], sources: Sources, apart: Mapping[BibKey, str] = {},
           told: Collection[tuple[BibKey, str]] = ()) -> str:
    """Le voci per chi scrive il capoverso, con le parole delle fonti; di una che non regge, solo
    quelle. ``apart``: i paper diversi dagli altri di cui non si parla altrove, e in che cosa lo
    sono; ``told``: i risultati che la sezione ha già dato."""
    parts = []
    for item in evidence:
        lines = _said(item, sources)
        who = "; ".join(dict.fromkeys(sources[n].who for n, _ in lines))
        said = "" if item.wrong else f": {drafts.plain(item.marked)}"
        notes = {key: apart[key] for n, _ in lines if (key := sources[n].key) in apart}
        role = "" if item.role == "serves" else f" ({item.role})"  # in un caso sono tutte così
        parts.append(f"- **{item.work}**{role}{said}\n"
                     f"  Paper: {who}\n" + _TOLD * bool(
                         (found := _results(item.marked)) and found <= set(told)) + "".join(
                         _APART.format(note=_NOTED.format(note) if note else "")
                         for note in notes.values()) + "".join(
                         f"  [P{n}.{sid}] {sources[n].said[sid].text}\n" for n, sid in lines))
    return "\n".join(parts).rstrip()


def _refs(value: Any) -> str:
    """«P3.s17, P3.s18», da una lista o da una riga sola, anche con le parentesi."""
    given = value if isinstance(value, list) else [value]
    return re.sub(r"[\[\]()]", "", ", ".join(one.strip() for one in given if isinstance(one, str)))


def _dicts(value: Any) -> list[dict[str, Any]]:
    return [one for one in value if isinstance(one, dict)] if isinstance(value, list) else []


def _text(value: Any) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def _sentence(value: Any) -> str:
    """Una frase sola, senza il punto: ciò che è scritto in due diventa due parti della stessa."""
    return _STOP.sub(";", _text(value)).rstrip("; ")
