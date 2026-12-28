"""
La tabella che chiude una sezione: una riga per paper, ognuna chiesta da sola.

Con tutti i paper davanti, un modello piccolo scrive righe che sembrano giuste: perde un «up to», dà
per limite una scelta degli autori, aggiunge un particolare senza la frase che lo dice. Qui chi
scrive una riga vede solo il suo paper, e di ogni cella copia prima le parole della fonte: il codice
controlla che siano quelle, che i numeri vengano da lì col loro «up to», che la cella sia corta. Ciò
che non va si dice una volta; una cella che ancora non regge resta vuota.

Chi scrive una riga vede anche che cosa il testo della sezione dice già di quel paper: con due
risultati diversi dello stesso lavoro, uno sopra e uno in tabella, chi legge crede a un errore.

Un metodo dice che cosa serve per usarlo, uno studio su chi è fatto: si chiedono tutte e due le
cose, e la tabella ha quella che i suoi paper dicono. Una riga ha il nome del lavoro se è un nome
proprio e se in quella tabella ne ha uno almeno la metà; se no i suoi autori, con l'anno.

Le righe le scrive il ruolo ``planner``, come il piano: trovare la frase giusta in un paper vuole
ragionamento più che bella prosa.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable, Collection, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, NamedTuple

from paperhunter.agents import draft as drafts
from paperhunter.agents import hints
from paperhunter.agents.context import Context
from paperhunter.agents.draft import Source
from paperhunter.agents.state import SectionOutline
from paperhunter.attribution import aliases
from paperhunter.attribution.roles import is_survey
from paperhunter.llm import answers
from paperhunter.models import BibKey, Sid
from paperhunter.structure.methodology import SURVEYS
from paperhunter.utils.logging_setup import get_logger
from paperhunter.utils.prompt_loader import get_prompt

logger = get_logger(__name__)

_TOGETHER = 12  # righe chieste insieme: una dura un minuto
_ENOUGH = 2 / 3  # delle righe che riempiono una colonna, perché la tabella la tenga
# Uno studio che deve ancora cominciare, dal titolo e da ciò che gli autori dicono che faranno: non
# «a protocol for a network of agents», «a synthesis protocol for structural studies» o «an exercise
# protocol for patients». Nel dubbio la cella resta vuota.
_PLANNED = re.compile(r"(?i)\b(?:study|trial|review) protocol\b|\bprotocol (?:for|of) (?:an?|the) "
                      r"(?:[\w-]+ ){0,12}?(?:trials?|study|review|meta-analysis)\b")
_WILL = re.compile(r"(?i)\b(?:we|authors|participants) will\b|\bwill (?:also |then )?be (?:\w+ly )?"
                   r"(?:\w+ed|undertaken)\b")
_NOT_YET = "None yet: it is a protocol"
# La prima parola di una cella: non «mHealth», «p = 0.03» o «k-means», che si scrivono così.
_FIRST = re.compile(r"\A(?:a(?= )|[a-z]{2,}(?![\w.]))")
_ANSWER = re.compile(r'\{\s*"')
_NOTHING = re.compile(r"(?:[\s.–—-]*|none|null|n/?a|not (?:stated|said|given|reported|"
                      r"specified))\.?", re.IGNORECASE)

_COUNTED = dict(zip("two three four five six seven eight nine ten".split(), range(2, 11)))
_COUNT = re.compile(rf"(?i)\b(?:{'|'.join(_COUNTED)})\b")
# Parole che, dimenticate, fanno dire alla cella più della fonte.
_PERHAPS = re.compile(r"(?i)\b(?:may|might|could|potentially|possibly|likely|seems?|appears?|"
                      r"suggests?|tends?|suspect(?:ed)?|partially|in most cases|mostly|"
                      r"occasionally|sometimes|averaged?|on average|"
                      r"we (?:believe|conjecture|hypothesi[sz]e|speculate))\b")

_SMALL = frozenset("a an and at by for from in of on or the to with".split())
# «We introduce Reformer, …», «an attack called Crescendo.»; non «we propose Pilates exercises».
_NAMED = (r"\b(?:introduc|present|propos|call|nam|dub|term|releas)\w*\b[^.;:]{{0,60}}?(?<![\w-]){}"
          r"(?=\W*$|[^\w\s-]| (?:an?|as|for|in|is|on|that|the|to|which|with|and)\b)")

Ask = Callable[[str, re.Pattern[str], str], str]  # ``writer_agent.first_draft``


class _Column(NamedTuple):
    name: str
    asks: str
    words: int = 12  # al più


# Il nome della riga: la scheda ne ha uno, ma non sempre di ciò di cui le celle parlano.
_WORK = _Column("Work", "the name that the authors gave to what all the other cells are about, "
                "such as \"SenseA\"; empty if they gave it none", 5)
_NEEDS = _Column(
    "Needs", "what one must have in order to use it: the access, the data, the equipment, the "
    "components, the time; not what the authors happened to use in their tests. If only one part "
    "or one variant of it needs that, the cell says which; empty if it is not something to use")
_STUDIED = _Column(
    "Studied on", "on whom or on what the authors tried it or looked: who or what, how many, for "
    "how long, as in \"212 homes of two towns, for a year\"; of a plan, on whom it will be", 14)
_RESULT = _Column(
    "Main result", "the one result that weighs most for this section: what was measured, on what, "
    "how far it got and compared to what, as in \"fires found in ten minutes: 34% by the old "
    "model, 91% by SenseA\", never \"91%, better than the old model\" if the sentences give the "
    "number of the old model. Against more than one rival take the closest one, or the best if the "
    "work does worse", 24)
_OF_WORKS = (
    _Column("What it does", "what the authors made or studied, as one would tell a colleague: "
            "what it does, and to what"),
    _NEEDS, _STUDIED, _RESULT,
    _Column("Limits and scope", "what the authors say that their work does not do, does not reach "
            "or was not tried on, even by choice, or a loss or a failure that they state. What was "
            "not tried is told as such, \"tested only on wood fires\", never as a failure. Not a "
            "difficulty that they got over, a plan for the future, a warning to the users or a "
            "weakness of the work of others; if all the methods that they tried share it, the "
            "cell says that"))
_OF_SURVEYS = (
    _Column("What it covers", "the subject and its borders, with the number of works if it gives "
            "it"),
    _Column("How it orders it", "by which criterion it divides the subject"),
    _Column("What it leaves open", "what the authors say that is still to be done or understood",
            18))


class _Cell(NamedTuple):
    """``wrong``: perché non si può tenere; ``doubts``: che cosa riguardare, una volta."""

    text: str = ""
    sids: tuple[Sid, ...] = ()
    wrong: tuple[str, ...] = ()
    doubts: tuple[str, ...] = ()


def rows(unit: SectionOutline, material: Context, ask: Ask, skipped: Collection[BibKey] = (),
         marked: str = "") -> str:
    """La tabella dei paper della sezione, che nel materiale sono i primi, con le citazioni della
    bozza; vuota se non arriva nessuna riga. ``skipped``: quelli che la sezione lascia fuori;
    ``marked``: la sua prosa."""
    asked = [n for n in range(1, len(unit.papers) + 1)
             if n in material.papers and material.sources[n].key not in skipped]
    columns = (_WORK, *_OF_WORKS)
    if unit.key == SURVEYS:
        columns = (_WORK, *_OF_SURVEYS)
    elif 2 * sum(is_survey(material.sources[n].title) for n in asked) > len(asked):
        # Quelle rimaste nel corpo, come le meta-analisi, hanno un risultato loro.
        columns = (_WORK, _OF_SURVEYS[0], *_OF_WORKS[3:])
    told: dict[BibKey, list[str]] = defaultdict(list)
    for sentence in drafts.sentences(marked):
        for key in dict.fromkeys(drafts.keys(sentence.text)):
            told[key].append(drafts.plain(sentence.text))
    with ThreadPoolExecutor(_TOGETHER, thread_name_prefix="row") as pool:
        found = dict(zip(asked, pool.map(lambda n: _row(
            unit, material, n, columns, ask, told[material.sources[n].key]), asked)))
    found = {n: cells for n, cells in found.items() if cells}
    if _NEEDS in columns:
        # Di cose da usare, che cosa serve; di studi, su chi: l'altra, se questa resta vuota.
        usable = 2 * sum(material.sources[n].usable for n in found) >= len(found)
        fits, other = (_NEEDS, _STUDIED) if usable else (_STUDIED, _NEEDS)
        full = {one: sum(bool(cells[columns.index(one)].text) for cells in found.values())
                for one in (fits, other)}
        out = columns.index(fits if full[fits] < min(full[other], _ENOUGH * len(found)) else other)
        found = {n: [*cells[:out], *cells[out + 1:]] for n, cells in found.items()}
        columns = (*columns[:out], *columns[out + 1:])
    names = _names({n: (cells[0].text, material.sources[n]) for n, cells in found.items()})
    lines = [f"| {name} [{material.sources[n].key}:{','.join(_sids(found[n]))}] | "
             + " | ".join(_FIRST.sub(lambda word: word[0].capitalize(), cell.text) or "–"
                          for cell in found[n][1:]) + " |"
             for n, name in names.items()]
    header = " | ".join(column.name for column in columns)
    return "\n".join([f"| {header} |", "|---" * len(columns) + "|", *lines]) if lines else ""


def _row(unit: SectionOutline, material: Context, number: int, columns: Sequence[_Column],
         ask: Ask, told: Sequence[str]) -> list[_Cell]:
    """Le celle di un paper; nessuna, se non si sa nemmeno che cosa fa. ``told``: che cosa ne dice
    il testo."""
    source = material.sources[number]
    first = prompt = get_prompt("WRITER_ROW").format(
        title=unit.title, paper=material.papers[number].strip(),
        told="\n".join(f"- {one}" for one in told) or "(nothing)", columns="\n".join(
            f"- \"{one.name}\" (at most {one.words} words): {one.asks}." for one in columns),
        example=json.dumps({one.name: {"words": "…", "sentences": ["s12", "s13"], "text": "…"}
                            for one in columns}, ensure_ascii=False))
    cells = [_Cell(wrong=("",)) for _ in columns]
    for again in (True, False):
        try:
            answer = ask(prompt, _ANSWER, "planner")
        except RuntimeError as exc:
            logger.warning("Riga di P%d nella sezione '%s': %s", number, unit.key, exc)
            break
        given = _read(answer, number, source, columns)
        cells = [before if now.wrong and not before.wrong else now
                 for before, now in zip(cells, given)]
        notes = [f"- \"{column.name}\": {said}" for column, cell in zip(columns, given)
                 for said in (*cell.wrong, *cell.doubts)]
        if not notes:
            break
        prompt = first + "\n\n" + get_prompt("PLANNER_RETRY").format(
            answer=answer.strip(), problems="\n".join(notes))
    cells = [_Cell() if cell.wrong else cell for cell in cells]
    if not cells[1].text:
        return []
    if _RESULT in columns and not cells[at := columns.index(_RESULT)].text and _PLANNED.search(
            source.title) and (planned := [sid for sid, line in source.said.items() if
                                           line.mark != "R" and _WILL.search(line.text)]):
        cells[at] = _Cell(_NOT_YET, (planned[0],))
    return cells


def _read(answer: str, number: int, source: Source, columns: Sequence[_Column]) -> list[_Cell]:
    """Le celle di una risposta, ognuna con ciò che non va: in inglese, lo legge chi la rifà."""
    try:
        given = answers.parsed(answer, _ANSWER)
    except ValueError as exc:
        return [_Cell(wrong=(f"the answer is not valid JSON: {str(exc)[:200]}",)) for _ in columns]
    return [_cell(given.get(column.name), number, source, column) for column in columns]


def _cell(given: Any, number: int, source: Source, column: _Column) -> _Cell:
    if not isinstance(given, dict):
        return _Cell(wrong=("it is missing",))
    text, copied = (" ".join(value.split()) if isinstance(value := given.get(name), str) else ""
                    for name in ("text", "words"))
    text = text.replace("|", "/").rstrip(". ")
    if _NOTHING.fullmatch(text):
        return _Cell()
    sids = tuple(dict.fromkeys(re.findall(r"\bs\d+\b", str(given.get("sentences")))))
    said = [source.said[sid].text for sid in sids if sid in source.said]
    text = drafts.hedged(text, said)
    wrong = [one.said for one in drafts.defects_of(
        f"{text} [{source.key}:{','.join(sids)}]", {number: source})] if sids else [
        "give the sentences that say it, as in \"s12\""]
    if said and not _is_copied(copied, " ".join(said)):
        wrong.append("\"words\" are not words of the sentences that it gives: copy them from "
                     "there, and write \"text\" from those alone")
    if column is _WORK and said:
        if hints.flat(text) not in hints.flat(" ".join([*said, source.title])):
            wrong.append("the sentences that it gives do not have this name")
        elif not _is_name(text, source, said):
            return _Cell()
    if (length := len(text.split())) > 1.5 * column.words:
        wrong.append(f"it has {length} words: at most {column.words}")
    return _Cell(text, sids, tuple(wrong), tuple(_doubts(text, source, said)))


def _is_name(text: str, source: Source, said: Sequence[str]) -> bool:
    """Se è un nome che gli autori hanno dato, «SieveNet», «T5», «Llama Guard 2»: non che cos'è il
    loro lavoro, «umbrella review», o di che cosa parla, «MCE on LBP». Una parola con la sola
    iniziale maiuscola può essere tutte e due le cose, «Reformer» e «Pilates»: vale se apre il
    titolo, o se gli autori dicono di averla data."""
    if hints.flat(text) == hints.flat(source.name or ""):
        return True
    head = source.title.partition(":")[0] if ":" in source.title else ""
    words = [one for one in re.sub(r"\s*\([^()]*\)$", "", text).split() if one not in _SMALL]
    marked = [any(char.isupper() or char.isdigit() for char in one) for one in words]
    if len(words) > 1:
        return (all(marked) and re.search(r"[^\W\d_A-Z]|\d", " ".join(words)) is not None
                and any(text in one for one in (*said, head)))
    if any(char.isdigit() for char in text) or any(char.isupper() for char in text[1:]):
        return not aliases.is_term(text)
    named = _NAMED.format(re.escape(text))
    return text == head.strip() and not is_survey(source.title) or any(
        re.search(named, one.text) for one in source.said.values() if one.mark in "OM")


def _doubts(text: str, source: Source, said: Sequence[str]) -> Iterator[str]:
    """Ciò che la cella dice in più delle sue frasi, e che un giudice respinge quasi sempre."""
    yield from hints.names_beyond(text, source, said)
    there = " ".join(said)
    if counted := [word for word in dict.fromkeys(map(str.casefold, _COUNT.findall(text)))
                   if not re.search(rf"(?i)\b(?:{word}|{_COUNTED[word]})\b", there)]:
        yield f"not in the cited sentences: {', '.join(counted)}"
    if (perhaps := _PERHAPS.findall(there)) and not _PERHAPS.search(text):
        yield (f"the sentences say it with {', '.join(dict.fromkeys(map(str.casefold, perhaps)))}: "
               "if that is about what the cell says, the cell must say it too")


def _is_copied(copied: str, said: str) -> bool:
    """Se le parole sono delle frasi: nove su dieci, perché chi copia unisce pezzi lontani."""
    words, there = (re.findall(r"\w+", text.casefold()) for text in (copied, said))
    return bool(words) and sum(word in there for word in words) >= 0.9 * len(words)


def _sids(cells: Sequence[_Cell]) -> list[Sid]:
    return list(dict.fromkeys(sid for cell in cells for sid in cell.sids))


def _names(rows: dict[int, tuple[str, Source]]) -> dict[int, str]:
    """Come si chiama ogni riga: il nome di ciò di cui parla, se ne ha uno almeno la metà, o i suoi
    autori con l'anno. L'anno ce l'hanno anche due righe con lo stesso nome."""
    named = 2 * sum(bool(name) for name, _ in rows.values()) >= len(rows)
    names = {n: name if named and name else source.by for n, (name, source) in rows.items()}
    alone = {n for n, (name, _) in rows.items()
             if named and name and list(names.values()).count(name) == 1}
    return {n: name if n in alone or not rows[n][1].years else f"{name} ({max(rows[n][1].years)})"
            for n, name in names.items()}
