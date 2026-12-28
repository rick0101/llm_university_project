"""Il resto del survey, per chi ne scrive una sezione.

Una sezione si scrive da sola ma si legge con le altre: ``digest`` dice al Writer com'è fatto il
survey, che cosa dicono le sezioni già scritte e dove si è già parlato dei suoi paper; una sezione
che parla di tutto parte dal corpo (``body``) e da ciò che dice di ogni opera (``established``);
``misplaced`` trova ciò che lei ripete, ``borrowed`` i nomi che prende da lì senza una fonte,
``uncovered`` i paper che dimentica, ``out_of_place`` quelli che racconta al posto di un'altra,
``repeated`` ciò che ridice di suo, ``crowded`` una chiusura che rifà la tabella, ``forgotten`` le
parti del corpo di cui la conclusione tace, ``hard_to_read`` ciò che un lettore non capirebbe;
``linked`` toglie i rimandi a sezioni che non ci sono, ``said_once`` le frasi scritte due volte,
``spelled_once`` le sigle sciolte di nuovo.
Tutto si ricava dalle bozze che ci sono, senza un modello e senza una memoria da salvare. Il digest
orienta e basta: non è una fonte.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from difflib import SequenceMatcher
from itertools import combinations, takewhile
from typing import Optional

from paperhunter.agents import draft as drafts
from paperhunter.agents.draft import Defect, Sources
from paperhunter.agents.state import SectionDraft, SectionOutline
from paperhunter.config import settings
from paperhunter.models import BibKey, Sid
from paperhunter.utils.token_counter import estimate_tokens

_ROOM, _TOLD = 4_000, 1_300  # token del digest, e al più di dove si è parlato dei suoi paper
_WHOLE = 24_000  # token del digest di chi parla di tutto: le chiusure di 38 sottosezioni e il resto
_CHOSEN = 80  # opere del corpo che ha nel materiale chi parla di tutto
_PROOF = "Already given as proof in the other parts that speak of the whole survey"
_SHOWN = 4  # opere proposte per ogni parte che la conclusione dimentica
_SAME, _WORDS = 0.8, 8  # due frasi si ripetono se hanno in comune questa parte delle parole
# Nella stessa sezione e sulla stessa opera si contano solo quelle che dicono qualcosa.
_AGAIN, _TELLING = 0.7, 6
# Parole che una frase può cambiare senza dire altro. Chi toglie una frase da sé guarda solo queste:
# «beaten by» non è «has beaten», né «fell by 40» è «fell to 40».
_FILLERS = frozenset("a also an and both it its so that the their them then these they this those "
                     "thus which who".split())
_LINKS = _FILLERS | frozenset(
    "al are as at authors be been being by colleagues et for from found had has have in into is of "
    "on or report reported reports show showed shows to was were whereas while whose with".split())
_NOT = frozenset("no not nor never neither cannot without".split())
COMPARED = 4  # paper di una sezione, da cui si confrontano in una tabella
_CLOSING = 150  # parole del capoverso che chiude, prima della tabella: gliene si chiedono 120
_TOO_LONG = 180  # tante sono troppe anche se parla di opere nuove
_ENDINGS = 8  # chiusure di altre sezioni di cui chi ne scrive una vede l'inizio
_APART = re.compile(r"\n\s*\n|\n\s{0,3}#")  # fra due capoversi
_LONG, _COPIED = 45, 12  # parole di una frase, al più; di fila come nella fonte, meno di queste
_CELL = 36  # parole di una cella, al più: chi le corregge ci aggiunge volentieri

Drafts = Mapping[str, SectionDraft]


def writing_order(outline: Sequence[SectionOutline]) -> list[SectionOutline]:
    """Le sezioni da scrivere: prima quelle coi loro paper, poi quelle che parlano di tutto, e per
    ultimo ciò che nel survey viene prima del corpo."""
    written = [unit for unit in outline if unit.is_written]
    first = next((n for n, unit in enumerate(written) if unit.papers), 0)
    return [unit for _, _, unit in sorted(
        ((not unit.papers) + (n < first), n, unit) for n, unit in enumerate(written))]


# ============================================================================
# Che cosa c'è già
# ============================================================================

def body(unit: SectionOutline, outline: Sequence[SectionOutline],
         sections: Drafts) -> list[SectionDraft]:
    """Le sezioni coi loro paper già scritte, per una che non ne ha di suoi: introduce il survey, o
    ne tira le somme. Per le altre nessuna."""
    return [] if unit.papers else [
        sections[one.key] for one in outline if one.papers and one.key in sections]


def established(sections: Iterable[SectionDraft]
                ) -> dict[BibKey, list[tuple[str, tuple[Sid, ...]]]]:
    """Che cosa queste sezioni dicono di ogni opera, e le sue frasi che lo sostengono. La frase è
    intera, se no può restare senza soggetto; in grassetto la parte che tocca a quell'opera."""
    found = defaultdict(list)
    for section in sections:
        for sentence in drafts.sentences(section.marked):
            whole = _clean(drafts.in_words(sentence))
            for one in drafts.citations(sentence.text):
                part = "" if sentence.header else _clean(one.part)
                found[one.key].append((whole if part in ("", whole) else whole.replace(
                    part, f"**{part}**", 1), one.sids))
    return found


def chosen(sections: Iterable[SectionDraft]) -> list[BibKey]:
    """Le opere del corpo da cui parte chi parla di tutto il survey, a turno fra le sottosezioni:
    prima quelle della chiusura, che dice quali servono e quando, poi le altre."""
    turns = []
    for place, section in enumerate(sections):
        first, last = _closing(section.marked)
        ends = " ".join(one.text for one in drafts.sentences(section.marked)[first:last])
        turns += [(turn, place, key) for turn, key in enumerate(
            dict.fromkeys((*drafts.keys(ends), *drafts.keys(section.marked))))]
    return list(dict.fromkeys(key for _, _, key in sorted(turns)))[:_CHOSEN]


def endings(unit: SectionOutline, outline: Sequence[SectionOutline],
            sections: Drafts) -> list[str]:
    """La prima frase della chiusura delle altre sezioni con una tabella, dalle più vicine: chi
    scrive questa le vede, perché non cominci come loro."""
    place = {one.key: n for n, one in enumerate(outline)}
    near = sorted((one for one in outline if one.key != unit.key and one.key in sections
                   and len(one.papers) >= COMPARED),
                  key=lambda one: abs(place[one.key] - place.get(unit.key, 0)))
    found = []
    for one in near[:_ENDINGS]:
        first, last = _closing(marked := sections[one.key].marked)
        found += [_clean(said.text) for said in drafts.sentences(marked)[first:last][:1]]
    return found


def _closing(marked: str) -> tuple[int, int]:
    """La prima frase, da 0, e quella dopo l'ultima del capoverso che chiude una sezione: prima
    della sua ultima tabella, se dopo non c'è altra prosa. Una frase che dice solo che cosa c'è
    nella tabella non lo è. Le due sono uguali se non cita niente."""
    found = drafts.sentences(marked)
    last = len(found)
    while last and found[last - 1].header:
        last -= 1
    for _ in range(2):
        first = last
        while first and not found[first - 1].header and (first == last or not _APART.search(
                marked, found[first - 1].end, found[first].start)):
            first -= 1
        if any(drafts.keys(one.text) for one in found[first:last]):
            return first, last
        if last - first > 1:
            break
        last = first
    return last, last


def digest(unit: SectionOutline, outline: Sequence[SectionOutline], sections: Drafts,
           sources: Sources) -> str:
    """Il resto del survey in al più ``_ROOM`` token: l'indice, dove si è già parlato dei paper di
    ``unit``, i termini già definiti e, finché c'è posto, la prima frase di ogni capoverso: tutte
    quelle delle sezioni sorelle, poi a turno le altre.

    Chi introduce il corpo o ne tira le somme ha più posto (``_WHOLE``): di ogni sezione legge per
    prima cosa la chiusura intera, e poi anche l'ultima frase di ogni capoverso; che cosa si è detto
    dei suoi paper lo ha nel materiale, e qui quali ha già portato come prova chi, come lui, parla
    di tutto: gli stessi tre esempi in ogni parte stancano. Può definire di nuovo un termine: si
    legge anche da solo."""
    others = [other for other in outline if other.key != unit.key and other.key in sections]
    whole = bool(body(unit, outline, sections))
    text = "### Its sections\n" + "\n".join(
        f"{'  ' if one.parent_key else ''}- {one.title}{_purpose(one)}"
        f"{' (this section)' * (one.key == unit.key)}"
        for one in outline if one.section_type != "abstract")
    if told := list(_elsewhere([one for one in others if not one.papers] if whole else others,
                               sections, sources)):
        text += f"\n\n### {_PROOF if whole else 'Your papers in the other sections'}\n" + (
            "\n".join(told))
    if unit.papers and (known := defined(outline, others, sections)):
        text += "\n\n### Terms already defined\n" + "\n".join(
            f"- {term}, in \"{where.title}\"" for term, where in known.items())

    said = sorted((other.parent_key != unit.parent_key or not unit.parent_key, turn, place, n, one)
                  for place, other in enumerate(others)
                  for turn, (n, one) in enumerate(_edges(sections[other.key].marked, whole)))
    kept: dict[int, list[tuple[int, str]]] = defaultdict(list)
    room = (_WHOLE if whole else _ROOM) - estimate_tokens(text) - 20
    for _, _, place, n, one in said:
        cost = estimate_tokens(f"{one} ") + (
            0 if place in kept else estimate_tokens(others[place].title) + 3)
        if cost <= room:
            kept[place].append((n, one))
            room -= cost
    if kept:
        text += "\n\n### What they say\n" + "\n".join(
            f"- **{others[place].title}**: {' '.join(one for _, one in sorted(kept[place]))}"
            for place in sorted(kept))
    return text


def _purpose(unit: SectionOutline) -> str:
    """Di una sezione che è solo un titolo, che cosa tiene insieme le sue sottosezioni."""
    said = " ".join(unit.description.split()) if unit.section_type == "part" else ""
    return said and f": {said}"


def _edges(marked: str, both: bool) -> Iterator[tuple[int, str]]:
    """Dalla più utile, col suo posto: la prima frase di ogni capoverso, che dice di che cosa parla;
    ``both``: anche l'ultima, che dice che cosa se ne ricava, e prima di tutto la chiusura, se c'è
    una tabella."""
    sentences, ends = drafts.sentences(marked), ""
    first, last = _closing(marked)
    if both and last < len(sentences) and first < last:
        ends = marked[sentences[first].start:sentences[last - 1].end]
        yield 2 * len(marked), " ".join(_clean(one.text) for one in sentences[first:last])
    for n, block in enumerate(re.split(r"\n\s*\n", marked)):
        found = [one for one in drafts.sentences(block) if not one.header]
        if not re.search(r"^\s*(?:[-*+•]|\d+[.)])\s", block) and not (ends and ends in block):
            yield from ((2 * n + end, _clean(one.text)) for end, one in enumerate(
                found[:1] + found[1:][-1:] * both))


def _elsewhere(others: Sequence[SectionOutline], sections: Drafts,
               sources: Sources) -> Iterator[str]:
    """Di ogni paper, le prime due sezioni che ne parlano e la prima frase che lo cita (una riga di
    tabella solo se non c'è altro), finché c'è posto: i primi sono quelli assegnati a questa."""
    room = _TOLD
    for number, source in sources.items():
        there = [other for other in others
                 if source.key in sections[other.key].unique_citation_keys()]
        for other in there[:2]:
            said = min((sentence for sentence in drafts.sentences(sections[other.key].marked)
                        if source.key in drafts.keys(sentence.text)),
                       key=lambda sentence: bool(sentence.header))
            line = f"- P{number}, in \"{other.title}\": {_clean(drafts.in_words(said))}"
            if (room := room - estimate_tokens(line) - 1) < 0:
                return
            yield line


def _clean(text: str) -> str:
    """Una frase per un'altra sezione: senza citazioni, e senza un ``[P9.s1]`` che lì sarebbe un
    altro paper."""
    return " ".join(re.sub(r"\s*\[[^\[\]]*\bP\d[^\[\]]*\]", "", drafts.plain(text)).split())


# «Prompt injection is an attack in which …», non «Prompt injection is a growing threat to …».
_DEFINES = re.compile(
    r"\W*(?:In [^,]{1,40}, )?(?:the term |an? )?[\"“*_]*(?P<term>[a-z][\w-]*(?: [\w-]+){0,3}?)"
    r"[\"”*_]*(?: \([^()]{1,40}\))? "
    r"(?:refers? to|denotes?|(?:is|are) defined as|(?:is (?:an?|the)|are(?: the)?) "
    r"(?:(?!(?:common|first|main|major|popular|second|serious|third|weak|\w+er|\w*[eo]st)\b)"
    r"[\w-]+ ){0,2}(?:abilit(?:y|ies)|acts?|algorithms?|approach(?:es)?|attacks?|behaviou?rs?|"
    r"branch|class(?:es)?|components?|compounds?|conditions?|defen[sc]es?|devices?|diseases?|"
    r"disorders?|elements?|family|field|forms?|functions?|generation|group|injection|inputs?|"
    r"insertion|instructions|kinds?|manipulations?|materials?|measures?|mechanisms?|methods?|"
    r"models|molecules?|networks?|outputs?|phenomen(?:on|a)|practice|procedures?|process|prompts?|"
    r"propert(?:y|ies)|reactions?|removal|rules|structures?|strateg(?:y|ies)|substances?|"
    r"systems?|task|techniques?|threats?|treatments?|types?|vulnerabilit(?:y|ies)) "
    r"(?:(?:by|in) which|crafted|designed|of|that|where|whereby)) ", re.IGNORECASE)


def defined(outline: Sequence[SectionOutline], where: Sequence[SectionOutline],
            sections: Drafts) -> dict[str, SectionOutline]:
    """I termini dell'outline che queste sezioni del corpo definiscono, e la prima che lo fa."""
    found: dict[str, SectionOutline] = {}
    for unit in (one for one in where if one.papers):
        for sentence in drafts.sentences(sections[unit.key].marked):
            if term := _term(drafts.plain(sentence.text), outline):
                found.setdefault(term, unit)
    return found


def _term(sentence: str, outline: Sequence[SectionOutline]) -> Optional[str]:
    """Il termine che la frase definisce, se è uno di quelli di cui parla il survey."""
    if not (found := _DEFINES.match(sentence)):
        return None
    term = _singular(found["term"])
    return term if any(re.search(rf"\b{re.escape(term)}\b", _singular(topic)) for unit in outline
                       for topic in (unit.title, *unit.key_topics)) else None


def _singular(text: str) -> str:
    return re.sub(r"(?:(?<=x)e|(?<=ss)e|(?<=[^\Wsiu]))s\b", "", text.lower())


# ============================================================================
# Che cosa non va
# ============================================================================

_NUMBERED = re.compile(r"\b(?:Sections?|Sec\.|Sect\.)\s+\d{1,2}(?:\.\d+)*\b(?! of\b)|§\s*\d")


def misplaced(unit: SectionOutline, marked: str, outline: Sequence[SectionOutline],
              sections: Drafts) -> list[Defect]:
    """Le frasi che dicono ciò che un'altra sezione ha già detto, o rimandano a una col numero."""
    said = [(other, _words(drafts.plain(sentence.text))) for other in outline
            if other.key != unit.key and other.key in sections
            for sentence in drafts.sentences(sections[other.key].marked)]
    found = []
    for n, sentence in enumerate(drafts.sentences(marked), start=1):
        text = drafts.plain(sentence.text)
        words = _words(text)
        if len(words) >= _WORDS and (twin := next((
                other for other, theirs in said
                if len(words & theirs) >= _SAME * len(words | theirs)
                and _numbers(words) == _numbers(theirs)), None)):
            found.append(Defect(sentence=n, said=f"\"{twin.title}\" already says the same: " + (
                "keep the citation, and say only what matters to this section"
                if drafts.keys(sentence.text) else "say what is new here, or remove it")))
        if number := _NUMBERED.search(text):
            found.append(Defect(sentence=n, said=(
                f"{number[0]}: sections have no numbers; drop the reference")))
    return found


def borrowed(marked: str, sections: Drafts, material: str) -> list[Defect]:
    """Le frasi senza fonte che nominano un metodo di cui parlano altre sezioni, con la loro fonte,
    e che nel materiale di questa non c'è, o c'è solo in un appunto."""
    theirs = {name for section in sections.values()
              for sentence in drafts.sentences(section.marked) if drafts.keys(sentence.text)
              for name in _coined(drafts.plain(sentence.text))}
    here = re.sub(r"(?m)^What sets it apart: .*", "", material).lower()
    found = []
    for n, sentence in enumerate(drafts.sentences(marked), start=1):
        names = sorted(name for name in _coined(drafts.plain(sentence.text)) & theirs
                       if name.lower() not in here)
        if names and not drafts.keys(sentence.text):
            found.append(Defect(sentence=n, said=(
                f"it names {', '.join(names)}, which the material of this section does not have: "
                "say it without the name, or remove it")))
    return found


def _coined(text: str) -> set[str]:
    """«SmoothLLM», «GCG»: le parole con almeno due maiuscole, al singolare."""
    return {name for name in re.findall(r"([^\W_]+?)(?:(?<=[A-Z])s)?(?![^\W_])", text)
            if len(re.findall(r"[A-Z]", name)) > 1}


def _numbers(words: frozenset[str]) -> set[str]:
    return {word for word in words if re.search(r"\d", word)}


def _words(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"\w+", text.lower()))


def uncovered(unit: SectionOutline, section: SectionDraft, sources: Sources) -> list[Defect]:
    """I paper assegnati di cui la sezione non parla, senza dire perché. Nel materiale sono i
    primi."""
    cited = section.unique_citation_keys() | section.skipped.keys()
    left = [f"P{n}" for n in range(1, len(unit.papers) + 1)
            if n in sources and sources[n].key not in cited
            and any(said.mark in "OM" for said in sources[n].said.values())]
    return [Defect(said=(
        f"it does not cite {', '.join(left)}, assigned to it: add each where it serves a point, and "
        "a row for it to the table if there is one, or say in <skipped> why it has nothing to do "
        "with the section"))] if left else []


def out_of_place(unit: SectionOutline, section: SectionDraft, sources: Sources) -> list[Defect]:
    """Le frasi solo sui paper d'altre sezioni (``also``), che lì hanno già il loro posto, in un
    capoverso che non ne ha di questa: accanto ai suoi sono una prova come le altre, e chiedere un
    confronto per ognuna ne farebbe di forzati. Non quella che dice che cos'è un metodo di cui poi
    parla un paper di questa. E i paper assegnati che mancano dalla tabella di confronto, o che
    stanno solo lì: chi non serve al piano sparirebbe dall'argomento. Si dice alla prima stesura.
    Nel materiale vengono prima gli assegnati, poi gli altri."""
    own = len(unit.papers)
    guests = {sources[n].key: n for n in range(own + 1, own + len(unit.also) + 1) if n in sources}
    sentences = drafts.sentences(section.marked)
    ours = " ".join(drafts.plain(one.text) for one in sentences
                    if set(drafts.keys(one.text)) - guests.keys())
    assigned = {sources[n].key for n in range(1, own + 1) if n in sources}
    at_home = {n for n, one in enumerate(sentences, start=1)
               if assigned & set(drafts.keys(one.text))}
    found = []
    for n, sentence in enumerate(sentences, start=1):
        cited = drafts.keys(sentence.text)
        if (cited and not sentence.header and guests.keys() >= set(cited)
                and not any((name := sources[guests[key]].name) and name in ours for key in cited)
                and not at_home & drafts.around(section.marked, [n])):
            found.append(Defect(sentence=n, said=(
                f"it is only about {', '.join(f'P{guests[key]}' for key in cited)}, which another "
                "section presents, and nothing in its paragraph is about a paper of this one: say "
                "there what it means for one of them, or remove it")))
    last = max((n for n, one in enumerate(sentences, start=1) if one.header), default=0)
    rows = [drafts.keys(one.text) for one in sentences if one.header == sentences[last - 1].header
            ] if last and own >= COMPARED else []
    there = {key for row in rows for key in row} | section.skipped.keys()
    # Una riga senza citazione ha già il suo difetto, e può essere quella che manca.
    left = [f"P{n}" for n in range(1, own + 1) if n in sources and rows and all(rows)
            and sources[n].key in section.unique_citation_keys() - there]
    if left:
        found.append(Defect(said=f"the table has no row for {', '.join(left)}: add it after "
                                 f"w{last}"))
    prose = {key for one in sentences if not one.header for key in drafts.keys(one.text)}
    if only := [f"P{n}" for n in range(1, own + 1) if n in sources and sources[n].key in
                section.unique_citation_keys() - prose - section.skipped.keys()]:
        found.append(Defect(said=(
            f"it speaks of {', '.join(only)} only in the table: add one sentence on "
            f"{'each' if len(only) > 1 else 'it'}, in the paragraph whose claim it shows, limits "
            "or contradicts, on what it did about that claim")))
    return found


def repeated(unit: SectionOutline, marked: str, sources: Sources) -> list[Defect]:
    """Le frasi i cui risultati sono già tutti nella prosa di prima, della stessa opera: giuste, e
    una correzione può solo togliere il numero. Quelle che ne ridicono una con quasi le stesse
    parole (``_again``). E, nell'introduzione e nella conclusione, quelle su un'opera che ne ha più
    d'una: lì è una prova, e ne basta una. Una riga di tabella ripete per forza la prosa. Si dice
    prima dei giudici."""
    papers = {source.key: f"P{n}" for n, source in sources.items()}
    where: dict[BibKey, list[int]] = defaultdict(list)
    given: dict[tuple[BibKey, str], int] = {}
    told: list[tuple[int, set[BibKey], frozenset[str]]] = []
    found = []
    for n, sentence in enumerate(drafts.sentences(marked), start=1):
        cited = [one for one in drafts.citations(sentence.text) if one.key in papers
                 ] if not sentence.header else []
        for key in dict.fromkeys(one.key for one in cited):
            where[key].append(n)
        here = {(one.key, number) for one in cited for number in drafts.results(one.part)}
        if here and here <= given.keys():
            first = min(given[one] for one in here)
            found.append(Defect(sentence=n, wording=True, said=(
                f"w{first} already gives {', '.join(sorted({number for _, number in here}))}: if it "
                "is the same result, call the work by name and say here only what it means for this "
                "point, without the number and with all the citations of the sentence; if it is "
                "another result, leave the sentence as it is")))
        elif cited:
            keys = {one.key for one in cited}
            words = frozenset(_telling(sentence.text, _LINKS))
            if first := next((there for there, too, theirs in told
                              if keys & too and _again(words, theirs)), 0):
                found.append(Defect(sentence=n, said=(
                    f"it tells again what w{first} says of the same work: keep only what it adds "
                    "to it, or leave its tags empty; if it is about another case or another "
                    "result, leave the sentence as it is")))
            told.append((n, keys, words))
        given |= dict.fromkeys(here - given.keys(), n)
    if unit.section_type in ("introduction", "conclusion"):
        found += [Defect(sentence=n, said=(
            f"{', '.join(f'w{one}' for one in there)} all cite {papers[key]}: here a paper is a "
            "proof, in one sentence. Keep the one that serves the argument best, with what it "
            "needs of the others, and remove them or make their point with another paper"))
            for key, there in where.items() if len(there) > 1 for n in there]
    return found


def crowded(unit: SectionOutline, marked: str) -> list[Defect]:
    """Le frasi della chiusura (``_closing``) di una sezione con la tabella di confronto, se è lunga
    e cita quasi solo opere di cui si è già detto, o se è lunghissima: invece di dire che cosa
    scegliere rifà l'elenco dei metodi. Si accorciano i casi: la frase senza fonte che la apre, e
    quella che la finisce, dicono che cosa ne segue. Si dice prima dei giudici."""
    found = drafts.sentences(marked)
    first, last = _closing(marked)
    if len(unit.papers) < COMPARED or not first < last < len(found):
        return []
    words = drafts.count_words(marked[found[first].start:found[last - 1].end])
    before = {key for one in found[:first] for key in drafts.keys(one.text)}
    here = {key for one in found[first:last] for key in drafts.keys(one.text)}
    if words <= _CLOSING or words <= _TOO_LONG and len(here - before) > 1:
        return []
    rest = f"w{first + 2}" + f" to w{last}" * (last > first + 2)
    opens, ends = (not drafts.keys(found[n].text) for n in (first, last - 1))
    return [Defect(sentence=first + 1, said=(
        f"w{first + 1} to w{last} are the paragraph that closes the section, and it has {words} "
        "words: write it again in at most 120, all of it between the tags of "
        f"w{first + 1}, and leave the tags of {rest} empty. " + (
            f"It still opens with what w{first + 1} says" + (
                f", and ends with what w{last} says" * ends) + ", without a citation, as far as "
            "the cases that stay bear it out; every other sentence has its own. " if opens else
            "Each sentence of it needs its citation: one without is thrown away. ")
        + "Of the cases keep the two or three that divide these works best, each in one sentence: "
        "the situation, what was found there or how far the work gets in it, and what it needs or "
        "leaves unsure; not how it works, nor a number that the section has given already"
        ))] + [
        Defect(sentence=n, said=f"see w{first + 1}") for n in range(first + 2, last + 1)]


def forgotten(unit: SectionOutline, section: SectionDraft, outline: Sequence[SectionOutline],
              sections: Drafts, sources: Sources) -> list[Defect]:
    """Le parti del corpo da cui la conclusione non prende niente, né un'opera né un rimando, se nel
    materiale c'è una loro opera. Un'opera è della parte che ne parla di più. Si dice prima dei
    giudici."""
    if unit.section_type != "conclusion":
        return []
    said: dict[BibKey, Counter[str]] = defaultdict(Counter)
    for one in outline:  # le survey correlate non sono di nessuna parte
        for sentence in drafts.sentences(sections[one.key].marked) if (
                one.papers and one.parent_key and one.key in sections) else ():
            for key in drafts.keys(sentence.text):  # nella tabella c'è chi è suo
                said[key][one.parent_key] += 10 if sentence.header else 1
    home = {key: parts.most_common(1)[0][0] for key, parts in said.items()}
    linked_to = {_title(title) for link in drafts.LINK.finditer(section.marked)
                 for title in re.findall(drafts.QUOTED, link[0])}
    there = {home.get(key) for key in section.unique_citation_keys()} | {
        name for one in outline if _title(one.title) in linked_to
        for name in (one.key, one.parent_key)}
    left = []
    for part in outline:
        theirs = [f"P{n}" for n, source in sources.items() if home.get(source.key) == part.key
                  and any(one.mark in "OM" for one in source.said.values())]
        if theirs and part.key not in there:
            left.append(f"\"{part.title}\" ({', '.join(theirs[:_SHOWN])})")
    return [Defect(said=(
        f"nothing in it comes from {', '.join(left)}: add what the reader should take from there, "
        "in one sentence for two of these parts, or for one of them and a part that is there, "
        "each half with a paper that this section does not cite yet"))] if left else []


# Non si sciolgono: le conosce chiunque, come quelle del tema.
_KNOWN = frozenset("AI API CPU DNA EU GPS GPT GPU HTML HTTP JSON NLP PDF RNA SQL UK URL US USA XML"
                   .split())
_SMALL = r"(?:(?:an?|and|for|from|in|of|on|or|the|to|under|with)[ -])*"
# Ciò che ha davanti chi scrive, e chi legge no; se ne parla una fonte, è l'argomento.
_OURS = re.compile(
    r"(?i)\b(?:cited (?:sentence|excerpt|passage)s?|the (?:provided|available) (?:excerpts?|"
    r"passages|sentences|papers)|(?:sentences|excerpts|passages) (?:cited|provided|shown)|"
    r"evidence (?:given|provided|shown) here)\b")
# «D2», «L2a»: come un paper chiama le sue prove. Non un nome («DeepSeek R1», «T5»), una misura
# («F1») o una norma («L2 distance»).
_LABEL = re.compile(
    r"(?<![\w.-])(?:(?:(?<=\w )[A-Z]\w+|\w*[a-z][A-Z]\w*) [A-Z]\d{1,2}[a-z]?|"
    r"(?!(?:F[12]|T[045]|C[24]|E5|K2|K8s|O[13]|R1|S3|V8)\b|"
    r"L\d(?: (?:and|or) L\d)?[ -](?:distance|loss|norm|penalt|regulari))"
    r"([A-Z]\d{1,2}[a-z]?))(?![\w-])")


def hard_to_read(unit: SectionOutline, marked: str, outline: Sequence[SectionOutline],
                 sections: Drafts, sources: Sources, material: str) -> list[Defect]:
    """Le frasi giuste che si leggono male: una sigla mai sciolta, un'etichetta interna di un paper,
    il materiale di chi scrive, troppe parole, parole copiate dalla fonte. Si dicono solo alla prima
    stesura, e per una di queste nessuna frase si toglie (``Defect.wording``)."""
    names = _KNOWN | settings.acronyms | {source.name for source in sources.values()}
    long = {short: said for short, said in _spelled(material).items() if short not in names}
    by_key = {source.key: source for source in sources.values()}
    read = _read(unit, outline, sections)
    named = set(re.findall(r"(?m)^\| *([A-Z]\d+[a-z]?)\b", marked))  # un lavoro si chiama «J2»
    found = []
    for n, sentence in enumerate(drafts.sentences(marked), start=1):
        text = drafts.plain(sentence.text)
        read = f"{read} {text}"
        said = []
        for short in sorted(_coined(text) & long.keys()):
            full = long.pop(short)  # conta la prima volta
            if not _is_spelled(short, full, read):
                said.append(f"{short}: write it out at its first use, as the paper does: {full} "
                            f"({short})")
        labels = [label for label in dict.fromkeys(_LABEL.findall(text))
                  if label and label not in named and f"({label})" not in marked]
        said += [f"{label} is a label of the paper: say what it stands for" for label in labels]
        named.update(labels)  # conta la prima volta
        said += [f"\"{one[0]}\" is what you have in front of you, and the reader does not: say it "
                 "of the study, or leave it out" for one in _OURS.finditer(text)
                 if one[0].lower() not in material.lower()]
        said += [f"its cell \"{' '.join(cell.split()[:4])} …\" has {words} words: say in at most "
                 "20 the one thing that the column asks" for cell in text.split("|") * bool(
                     sentence.header) if (words := len(cell.split())) > _CELL]
        if (words := drafts.count_words(text)) > _LONG:
            said.append(f"it has {words} words: " + (
                "say it in at most 40, without what the argument does not need"
                if not unit.papers else "make it two or three sentences, each with its citation, "
                "and keep a result and what limits it in the same one"
                if drafts.keys(sentence.text) else "make it two or three sentences"))
        if not sentence.header and any(
                _copies(text, source.said[sid].text) for one in drafts.citations(sentence.text)
                if (source := by_key.get(one.key)) for sid in one.sids if sid in source.said):
            said.append("it copies its source: say it in your own words, and keep names, terms and "
                        "numbers")
        found += [Defect(sentence=n, said=one, wording=True) for one in said]
    return found


def met(unit: SectionOutline, marked: str, outline: Sequence[SectionOutline],
        sections: Drafts, sources: Sources) -> list[str]:
    """I nomi di metodi, le sigle e i termini di questa sezione che chi legge ha già trovato nelle
    precedenti."""
    text, read = drafts.plain(marked), _read(unit, outline, sections)
    before = [one for one in takewhile(lambda one: one.key != unit.key, outline)
              if one.key in sections]
    return sorted(_coined(text) & _coined(read)
                  | {name for source in sources.values() if (name := source.name)
                     and name in text and name in read}
                  | {term for term in defined(outline, before, sections)
                     if term in _singular(text)})


def _read(unit: SectionOutline, outline: Sequence[SectionOutline], sections: Drafts) -> str:
    """Ciò che il lettore ha già letto; l'introduzione si scrive per ultima, ma si legge per
    prima."""
    return " ".join(drafts.plain(sections[one.key].marked) for one in takewhile(
        lambda one: one.key != unit.key, outline) if one.key in sections)


def _spelled(material: str) -> dict[str, str]:
    """Le sigle che il materiale scioglie, «attack success rate (ASR)», e come. Non quelle che
    scrive solo con le maiuscole, «Tool Dependency Graph (TDG)»: sono nomi, se non di una misura o
    di un tipo di modello. Una che per due paper vuol dire cose diverse non si sa qual è."""
    found: dict[str, dict[str, str]] = defaultdict(dict)
    for one in re.finditer(r"\(([A-Z]{2,8})s?\)", material):  # «GoBA» è un nome
        said = re.search(rf"(?i)\b{_words_of(one[1])}(?= $)",
                         material[max(0, one.start() - 100):one.start()])
        if said and ((lower := said[0].lower()) in material
                     or re.search(r"\b(?:model|rate|score)s?$", lower)):
            found[one[1]].setdefault(_singular(lower).replace("-", " "), lower)
    return {short: lower for short, said in found.items() if len(said) == 1
            for lower in said.values()}


def spelled_once(text: str) -> str:
    """Il testo con ogni sigla sciolta solo la prima volta: chi scrive un capoverso alla volta la
    scioglie in ognuno."""
    for short in dict.fromkeys(re.findall(r"\(([A-Z]{2,8})s?\)", text)):
        first, *_ = [*re.finditer(rf"\({short}s?\)", text)]
        text = text[:first.end()] + re.sub(
            rf"\b(?i:{_words_of(short)}) \(({short}s?)\)", r"\1", text[first.end():])
    return text


def _words_of(short: str) -> str:
    """Le parole di cui una sigla ha le iniziali, come espressione regolare."""
    return (r"[ -]" + _SMALL).join(rf"{letter}[^\W\d_]*" for letter in short)


def _is_spelled(short: str, long: str, text: str) -> bool:
    """Se un testo ha già detto che cosa vuol dire una sigla, anche con parole sue."""
    return bool(re.search(rf"\({short}s?[),;]", text)) or (
        _singular(long).replace("-", " ") in _singular(text).replace("-", " "))


def _copies(text: str, source: str) -> bool:
    """Se una frase ha di fila troppe parole della sua fonte; nomi e numeri non contano, e neanche
    ciò che sta fra virgolette."""
    text = re.sub(r"\"[^\"]*\"|“[^”]*”", " 0 ", text)
    mine, theirs = (re.findall(r"[^\W_]+(?:[.,'’-][^\W_]+)*", one) for one in (text, source))
    same = SequenceMatcher(None, [word.lower() for word in mine],
                           [word.lower() for word in theirs], False).find_longest_match()
    return sum(map(str.islower, mine[same.a:same.a + same.size])) >= _COPIED


def linked(unit: SectionOutline, marked: str, outline: Sequence[SectionOutline],
           now: Mapping[str, str] = {}) -> str:
    """Il testo senza i rimandi a sezioni che non ci sono, o a sé stessa. ``now``: il titolo di
    adesso di una che ne aveva un altro."""
    titles = {_title(one.title) for one in outline
              if one.section_type != "abstract" and one.key != unit.key}
    now = {_title(was): title for was, title in now.items()}

    def there(found: re.Match[str]) -> str:
        said = re.sub(drafts.QUOTED, lambda one: one[0].replace(
            one[1], now.get(_title(one[1]), one[1])), found[0])
        named = {_title(title) for title in re.findall(drafts.QUOTED, said)}
        return said if named and named <= titles else ""

    return drafts.LINK.sub(there, marked)


def _telling(text: str, unless: Collection[str]) -> list[str]:
    """Le parole di una frase, in ordine, senza queste."""
    return [word for word in re.findall(r"\w+", re.sub(
        r"['’]s\b", "", drafts.plain(text).lower())) if word not in unless]


def _again(words: frozenset[str], theirs: frozenset[str]) -> bool:
    """Se le parole di una frase ne ridicono un'altra. Due risultati dello stesso lavoro, detti allo
    stesso modo, no: hanno ognuno i suoi numeri, o un «not» in uno solo."""
    least, new, old = min(len(words), len(theirs)), _numbers(words), _numbers(theirs)
    return (least >= _TELLING and len(words & theirs) >= _AGAIN * least
            and (new <= old or old <= new) and not (words ^ theirs) & _NOT)


def said_once(marked: str) -> str:
    """Il testo senza le frasi che un'altra, con le stesse fonti, dice già con tutte le loro parole
    e nello stesso ordine: chi ne corregge due può scrivere la stessa due volte."""
    found = [(n, set(drafts.keys(one.text)), _telling(one.text, _FILLERS))
             for n, one in enumerate(drafts.sentences(marked), start=1)
             if not one.header and drafts.keys(one.text)]
    gone: set[int] = set()
    for (n, cited, words), (other, too, theirs) in combinations(found, 2):
        less, more = (words, theirs) if len(words) < len(theirs) else (theirs, words)
        if cited == too and len(less) >= _TELLING and set(less) <= set(more) and sum(
                block.size for block in SequenceMatcher(None, less, more, autojunk=False)
                .get_matching_blocks()) >= _SAME * len(less) and not gone & {n, other}:
            gone.add(n if less is words else other)
    return drafts.without(marked, gone)


def _title(text: str) -> str:
    """Un titolo com'è scritto, senza badare a maiuscole, apostrofi, trattini e punto finale."""
    plain = re.sub(r"[\u2010-\u2013]", "-", text.replace("’", "'"))
    return " ".join(plain.lower().rstrip(".,").split())
