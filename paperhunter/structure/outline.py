"""``paperhunter outline``: le sezioni del survey, dalla mappa del corpus.

Un modello vede tutti i paper, coi loro gruppi, e propone sezioni e sottosezioni dicendo di quali
paper parla ognuna. Una proposta che non rispetta le regole torna indietro coi suoi difetti, al più
due volte; se non basta l'outline lo fa il codice, dai gruppi. In ogni caso un paper della mappa è
di una e una sola unità.

Il file si può correggere a mano: le parole di ogni unità, e le parti fisse (introduzione, sfide
aperte, conclusione), si mettono quando lo si legge (``sections_of``).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, Optional

from paperhunter import corpora
from paperhunter.agents.state import SectionOutline
from paperhunter.cards.builder import Llm
from paperhunter.errors import ConfigError, DataError
from paperhunter.llm import answers
from paperhunter.models import Card, CorpusGroup, CorpusMap, Difference, Outline, WorkId
from paperhunter.structure.corpus_map import MAP_NAME
from paperhunter.structure.differences import told
from paperhunter.utils.files import write_atomic
from paperhunter.utils.logging_setup import get_logger
from paperhunter.utils.prompt_loader import get_prompt

logger = get_logger(__name__)

NAME = "outline.json"
RETRIES = 2
TYPICAL_OUTPUT = 8000  # token di una proposta, per stimare il costo

_SECTIONS, _UNITS, _PAPERS = (4, 9), (2, 8), (3, 15)
_FORGIVEN = 0.05  # dei paper fuori posto si possono sistemare senza richiederli
_LARGEST = 20  # paper in un'unità, dopo i ritentativi
_MENTIONED = 5  # richiami in un'unità
Others = Mapping[WorkId, Optional[Difference]]  # ``differences.unlike``
_OURS = re.compile(r"(abstract|introduction|conclusions?|methodology|related (surveys|work)|"
                   r"(open|future) (challenges|problems|directions|work))( and .*)?")

_WORDS = (300, 900)  # di una sottosezione
_WORDS_PER_PAPER, _WORDS_PER_ALSO = 120, 60


class Proposal(NamedTuple):
    """Ciò che resta di una risposta, coi paper al loro posto, e che cosa non andava."""

    sections: list[dict[str, Any]]
    problems: list[str]
    misplaced: int = 0  # paper dimenticati, ripetuti o inventati, se sono troppi

    @property
    def usable(self) -> bool:
        return bool(self.sections) and max(len(unit["papers"]) for section in self.sections
                                           for unit in section["units"]) <= _LARGEST

    @property
    def badness(self) -> tuple[bool, int, int]:
        return not self.usable, self.misplaced, len(self.problems)


# ============================================================================
# La richiesta
# ============================================================================

def codes_of(found: CorpusMap) -> dict[str, WorkId]:
    """Un nome corto per ogni paper: gli identificatori veri si copiano male."""
    return {f"p{number:03}": work_id for number, work_id in enumerate(found.works, 1)}


def prompt_for(found: CorpusMap, cards: Sequence[Card], others: Others) -> str:
    """La richiesta: un paper per riga, nei gruppi della mappa. ``others``: quelli diversi dagli
    altri, con un appunto su che cosa portano."""
    code = {work_id: name for name, work_id in codes_of(found).items()}
    card_of = {card.identity.work_id: card for card in cards}
    lines = []
    for name, group in found.groups.items():
        near = found.works[group.works[0]].next_group
        lines.append(f"\n[{name}] {', '.join(group.terms)}" + (f" (near {near})" if near else ""))
        for work_id in group.works:
            card, work = card_of[work_id], found.works[work_id]
            kinds = "/".join(dict.fromkeys(
                part.kind.strip().lower() for part in card.own_contributions)) or "-"
            role = "outlier" if work_id in others else (
                work.role if work.role == "foundational" else "-")
            made = " ".join(part.text for part in card.own_contributions)
            lines.append(f"{code[work_id]} | {card.identity.year or '-'} | {kinds} | {role} | "
                         + " ".join(f"{card.identity.title} | {made}".split()))
            if note := told(others.get(work_id), code):
                lines.append(f"-> {note}")
    sections, units = _fewest(len(found.works))
    return get_prompt("PLANNER_PROMPT").format(
        n_papers=len(found.works), n_units=max(sections * units, round(len(found.works) / 9)),
        n_sections=f"{sections}-{_SECTIONS[1]}", per_section=f"{units}-{_UNITS[1]}",
        papers="\n".join(lines).strip())


# ============================================================================
# La proposta
# ============================================================================

def propose(found: CorpusMap, cards: Sequence[Card], others: Others, llm: Llm) -> Outline:
    """L'outline del modello, o quello dei gruppi se dopo i ritentativi non ne dà uno buono."""
    first = prompt = prompt_for(found, cards, others)
    best: Optional[Proposal] = None
    for left in reversed(range(1 + RETRIES)):
        try:
            answer = llm.complete(prompt).text
        except RuntimeError as exc:  # un rifiuto, o una risposta troncata: si ripete la domanda
            logger.warning("Outline non proposto (%s)%s", exc, "; si richiede" if left else "")
            continue
        proposal = check(answer, found)
        if best is None or proposal.badness < best.badness:
            best = proposal
        if not proposal.problems:
            break
        logger.warning("Outline proposto con %d difetti%s", len(proposal.problems),
                       "; si richiede" if left else "")
        prompt = first + "\n\n" + get_prompt("PLANNER_RETRY").format(
            answer=answer.strip(), problems="\n".join(f"- {one}" for one in proposal.problems))
    if best and best.usable:
        return _outline(found, "model", _beside(best.sections, others))
    logger.warning("Nessuna proposta utilizzabile: l'outline viene dai gruppi della mappa")
    return by_groups(found, others)


def _beside(sections: Sequence[Mapping[str, Any]], others: Others) -> Sequence[Mapping[str, Any]]:
    """Le sezioni, con almeno uno dei paper con cui va confrontato accanto a ognuno di quelli
    diversi dagli altri: senza, chi scrive non saprebbe da che cosa è diverso."""
    units = [unit for section in sections for unit in section["units"]]
    known = {work_id for unit in units for work_id in unit["papers"]}
    for unit in units:
        also, first = unit.get("also", []), []
        for note in filter(None, map(others.get, unit["papers"])):
            compare = [work_id for work_id in note.compare if work_id in known]
            if compare and not {*unit["papers"], *first} & set(compare):
                first.append(next((one for one in compare if one in also), compare[0]))
        unit["also"] = [*first, *(one for one in also if one not in first)][
            :max(_MENTIONED, len(first))]
    return sections


def _outline(found: CorpusMap, made_by: str, sections: Sequence[Mapping[str, Any]]) -> Outline:
    return Outline.from_dict({"schema": "outline/1", "map_sha": found.input_sha,
                              "made_by": made_by, "sections": list(sections)})


def check(answer: str, found: CorpusMap) -> Proposal:
    """Legge una risposta. I paper dimenticati vanno dove c'è più gente del loro gruppo; di uno
    ripetuto vale il primo posto, e negli altri resta come richiamo."""
    try:
        data = answers.parsed(answer, r'\{\s*"sections"')
    except ValueError as exc:
        return Proposal([], [f"the answer is not valid JSON: {str(exc)[:200]}"])
    work_of = codes_of(found)
    sections, seen, unknown, repeated = [], set(), [], []
    for given in _dicts(data.get("sections")):
        units = []
        for part in _dicts(given.get("subsections")):
            papers, also = [], []
            for code in _codes(part.get("papers")):
                if code not in work_of:
                    unknown.append(code)
                elif code in seen:
                    repeated.append(code)
                    also.append(work_of[code])
                else:
                    seen.add(code)
                    papers.append(work_of[code])
            also += [work_of[code] for code in _codes(part.get("also")) if code in work_of]
            units.append({"title": _text(part.get("title")), "papers": papers, "also": also,
                          "description": _text(part.get("description")),
                          "topics": _strings(part.get("topics"))})
        sections.append({"title": _text(given.get("title")), "units": units,
                         "description": _text(given.get("description"))})
    problems = _shape(sections, len(work_of))
    forgotten = [code for code in work_of if code not in seen]
    misplaced = len(forgotten) + len(unknown) + len(repeated)
    if misplaced <= _FORGIVEN * len(work_of):
        return Proposal(_settle(sections, found), problems)
    problems += [f"{what}: {', '.join(codes)}" for what, codes in (
        ("papers in no subsection", forgotten), ("papers in more than one `papers`", repeated),
        ("codes that do not exist", unknown)) if codes]
    return Proposal(_settle(sections, found), problems, misplaced)


def _fewest(papers: int) -> tuple[int, int]:
    """Quante sezioni, e quante sottosezioni in ognuna, almeno: un corpus piccolo ne ha di meno."""
    return (min(_SECTIONS[0], max(1, papers // (_UNITS[0] * _PAPERS[0]))),
            min(_UNITS[0], max(1, papers // _PAPERS[0])))


def _shape(sections: Sequence[Mapping[str, Any]], papers: int) -> list[str]:
    """Che cosa non va in sezioni e sottosezioni."""
    problems = []
    fewest, fewest_units = _fewest(papers)
    if not fewest <= len(sections) <= _SECTIONS[1]:
        problems.append(f"{len(sections)} sections: they must be {fewest}-{_SECTIONS[1]}")
    titles: Counter[str] = Counter()
    for section in sections:
        titles[section["title"].casefold()] += 1
        name, units = section["title"] or "a section", section["units"]
        if not fewest_units <= len(units) <= _UNITS[1]:
            problems.append(f"«{name}» has {len(units)} subsections: they must be "
                            f"{fewest_units}-{_UNITS[1]}")
        for unit in units:
            titles[unit["title"].casefold()] += 1
            if not min(_PAPERS[0], papers) <= len(unit["papers"]) <= _PAPERS[1]:
                problems.append(f"«{unit['title'] or 'a subsection'}» has {len(unit['papers'])} "
                                f"papers: they must be {_PAPERS[0]}-{_PAPERS[1]}")
    problems += [f"two headings are called «{title}»" for title, n in titles.items()
                 if title and n > 1]
    problems += [f"remove «{title}»: that part is written separately" for title in titles
                 if _OURS.fullmatch(title)]
    if "" in titles:
        problems.append("a section or subsection has no title")
    return problems


def _settle(sections: Sequence[Mapping[str, Any]], found: CorpusMap) -> list[dict[str, Any]]:
    """La proposta con ogni paper al suo posto, senza unità vuote né senza titolo; niente, se non
    ne resta nessuna."""
    kept = [{**section, "units": units} for section in sections if section["title"] and (
        units := [unit for unit in section["units"] if unit["title"] and unit["papers"]])]
    units = [unit for section in kept for unit in section["units"]]
    if not units:
        return []
    placed = {work_id for unit in units for work_id in unit["papers"]}
    people = [Counter(found.works[work_id].group for work_id in unit["papers"]) for unit in units]
    for work_id, work in found.works.items():
        if work_id in placed:
            continue
        best = max(range(len(units)), key=lambda n: (
            len(units[n]["papers"]) < _PAPERS[1], people[n][work.group],
            people[n][work.next_group], -len(units[n]["papers"])))
        units[best]["papers"].append(work_id)
    for unit in units:
        unit["also"] = [work_id for work_id in dict.fromkeys(unit["also"])
                        if work_id not in unit["papers"]][:_MENTIONED]
    return kept


def _dicts(value: Any) -> list[dict[str, Any]]:
    return [one for one in value if isinstance(one, dict)] if isinstance(value, list) else []


def _strings(value: Any) -> list[str]:
    return [_text(one) for one in value if _text(one)] if isinstance(value, list) else []


def _codes(value: Any) -> list[str]:
    """I codici come li dà ``codes_of``, anche se copiati male: «P1», «[p001]», «p001 | 2023»."""
    return [f"p{int(found[1]):03}" if (found := re.match(r"\W*p0*(\d{1,6})\b", code, re.I))
            else code for code in _strings(value)]


def _text(value: Any) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


# ============================================================================
# Senza il modello
# ============================================================================

def by_groups(found: CorpusMap, others: Others) -> Outline:
    """Un'unità per gruppo, più d'una se è grande; una sezione è una catena di gruppi, ognuno col
    più vicino."""
    head = {name: name for name in found.groups}

    def first(name: str) -> str:
        while head[name] != name:
            name = head[name]
        return name

    for name, group in found.groups.items():
        if near := found.works[group.works[0]].next_group:
            low, high = sorted((first(name), first(near)))
            head[high] = low  # il gruppo più grande ha il numero più basso
    sections: dict[str, list[dict[str, Any]]] = {}
    for name, group in found.groups.items():
        parts = -(-len(group.works) // _PAPERS[1])
        for part in range(parts):
            sections.setdefault(first(name), []).append({
                "title": f"{_named(group, name)} ({name}" + (
                    f", part {part + 1})" if parts > 1 else ")"),
                "topics": group.terms[:5], "papers": group.works[part::parts]})
    return _outline(found, "code", _beside([
        {"title": _named(found.groups[name], name), "units": units}
        for name, units in sections.items()], others))


def _named(group: CorpusGroup, name: str) -> str:
    return ", ".join(group.terms[:3]).capitalize() or f"Group {name}"


# ============================================================================
# Il file
# ============================================================================

def save(found: Outline, corpus: CorpusMap, cards: Sequence[Card], others: Others,
         folder: Path) -> Path:
    """``outline.json``, e la sua versione da leggere. Un outline che c'è già si mette da parte: può
    avere correzioni fatte a mano."""
    path = folder / NAME
    if path.exists():
        number = 1
        while (old := folder / f"outline.{number}.json").exists():
            number += 1
        path.rename(old)
        logger.info("L'outline di prima è in %s", old)
    write_atomic(path, (json.dumps(found.to_dict(), ensure_ascii=False, indent=1) + "\n").encode())
    show(found, corpus, cards, others, folder)
    return path


def show(found: Outline, corpus: CorpusMap, cards: Sequence[Card], others: Others,
         folder: Path) -> Path:
    """``outline.md``: l'outline coi titoli dei paper, che cosa portano quelli diversi dagli altri,
    e chi è rimasto senza posto."""
    title = {card.identity.work_id: " ".join(card.identity.title.split()) for card in cards}

    def item(work_id: WorkId) -> str:
        note = told(others.get(work_id), title)
        return f"- {title[work_id]} `{work_id}`" + f"\n  - *Diverso dagli altri.* {note}" * bool(
            note)

    lines = ["# Outline", "", "Da correggere in `outline.json`; qui i paper hanno il titolo."]
    for n, section in enumerate(found.sections, start=1):
        lines += ["", f"## {n}. {section.title}", "", section.description]
        for m, unit in enumerate(section.units, start=1):
            lines += ["", f"### {n}.{m} {unit.title}", "", unit.description, "",
                      f"Argomenti: {'; '.join(unit.topics)}", ""]
            lines += map(item, unit.papers)
            lines += [f"- (richiamo) {title[work_id]} `{work_id}`" for work_id in unit.also]
    if surveys := [work_id for work_id in _surveys(corpus) if work_id not in _placed(found)]:
        lines += ["", "## Related Surveys", "", "Rassegne sul tema: le racconta una sezione a "
                  "parte. Se una serve al corpo, scrivila in una sottosezione.", ""]
        lines += [f"- {title[work_id]} `{work_id}`" for work_id in surveys]
    if left := homeless(found, corpus):
        lines += ["", "## Paper della mappa che non sono in nessuna sottosezione", ""]
        lines += map(item, left)
    path = folder / "outline.md"
    write_atomic(path, ("\n".join(lines) + "\n").encode("utf-8"))
    return path


def homeless(found: Outline, corpus: CorpusMap) -> list[WorkId]:
    """I paper della mappa che l'outline non assegna: chi lo corregge può averli tolti."""
    placed = _placed(found)
    return [work_id for work_id in corpus.works if work_id not in placed]


def _placed(found: Outline) -> set[WorkId]:
    return {work_id for section in found.sections for unit in section.units
            for work_id in unit.papers}


def _surveys(corpus: CorpusMap) -> list[WorkId]:
    return [work_id for work_id, why in corpus.left_out.items() if why == "related_survey"]


def read(path: Path) -> Outline:
    """L'outline da scrivere, anche corretto a mano.

    Raises:
        ConfigError: il file non c'è, o non è un outline che si possa usare.
    """
    try:
        return Outline.from_json(path.read_bytes())
    except (OSError, ValueError) as exc:
        why = "non c'è" if isinstance(exc, FileNotFoundError) else f"non si può usare ({exc})"
        raise ConfigError(f"outline {path}: {why}. Lo fa «{corpora.command('outline')}»; uno "
                          "corretto a mano si passa con "
                          f"«{corpora.command('write --outline FILE')}»") from exc


def behind(found: Outline, folder: Path) -> Optional[str]:
    """Che cosa manca all'outline rispetto alla mappa che c'è adesso, da dire prima di scrivere."""
    try:
        corpus = CorpusMap.from_json((folder / MAP_NAME).read_bytes())
    except (OSError, ValueError):
        return None  # nessuna mappa: non c'è niente da confrontare
    if found.map_sha != corpus.input_sha:
        return ("l'outline viene da una mappa di prima: il survey non parlerà dei paper arrivati "
                f"dopo, né di come si sono scelti («{corpora.command('outline --keep')}» lo porta "
                "su questa mappa, --force lo rifà)")
    if left := homeless(found, corpus):
        return (f"{len(left)} paper della mappa non sono in nessuna sottosezione: il survey non ne "
                f"parlerà (l'elenco è in outline.md, rilanciando «{corpora.command('outline')}»)")
    return None


def _wanted(papers: int, also: int = 0) -> int:
    return _WORDS_PER_PAPER * papers + _WORDS_PER_ALSO * also


def _shared(wanted: Sequence[int], words: int) -> list[int]:
    """Le parole divise secondo quante ne vuole ognuna, fra la più corta e la più lunga che si
    chiedono (``_WORDS``): chi arriva a un limite lascia il resto alle altre."""
    fewest, most = min(_WORDS[0], words / len(wanted)), _WORDS[1]

    def scaled(scale: float) -> list[float]:
        return [min(max(one * scale, fewest), most) for one in wanted]

    low, high = 0.0, 1.0
    if sum(scaled(high)) > words:
        for _ in range(40):
            middle = (low + high) / 2
            low, high = (middle, high) if sum(scaled(middle)) <= words else (low, middle)
        high = low
    return [round(one) for one in scaled(high)]


def words_like(planned: Sequence[SectionOutline], papers: int) -> int:
    """Quante parole a una sezione con tanti paper, nella misura di quelle del corpo."""
    body = [unit for unit in planned if unit.papers]
    scale = sum(unit.target_length_words for unit in body) / sum(
        _wanted(len(unit.papers), len(unit.also)) for unit in body) if body else 1
    return round(min(max(scale * _wanted(papers), _WORDS[0]), _WORDS[1]))


def sections_of(outline: Outline, body_words: int) -> list[SectionOutline]:
    """Le sezioni da scrivere, in ordine: le parti fisse e il corpo. ``body_words`` si divide tra
    le unità secondo i paper che hanno."""
    units = [unit for section in outline.sections for unit in section.units]
    words = iter(_shared([_wanted(len(unit.papers), len(unit.also)) for unit in units],
                         body_words))
    found = [SectionOutline(key="abstract", title="Abstract", section_type="abstract",
                            target_length_words=250),
             SectionOutline(key="introduction", title="Introduction", section_type="introduction",
                            target_length_words=700, key_topics=[
                                section.title for section in outline.sections],
                            description="Why the topic matters, what the survey covers and how it "
                                        "is organized: " + " ".join(
                                            f"{section.title}: {section.description}".strip()
                                            for section in outline.sections))]
    for n, section in enumerate(outline.sections, start=1):
        found.append(SectionOutline(key=f"s{n}", title=section.title, section_type="part",
                                    description=section.description))
        for m, unit in enumerate(section.units, start=1):
            found.append(SectionOutline(
                key=f"s{n}_{m}", title=unit.title, description=unit.description,
                key_topics=unit.topics, parent_key=f"s{n}", papers=unit.papers, also=unit.also,
                target_length_words=max(100, next(words))))
    found += [
        SectionOutline(key="open_challenges", title="Open Challenges and Future Directions",
                       section_type="discussion", target_length_words=800,
                       description="The problems of the field that the surveyed papers, taken "
                                   "together, leave open.",
                       key_topics=[f"Limitations and future work: {section.title}"
                                   for section in outline.sections]),
        SectionOutline(key="conclusion", title="Conclusion", section_type="conclusion",
                       # Ogni parte del corpo ci torna almeno una volta.
                       target_length_words=min(300 + 40 * len(outline.sections), 600),
                       description="What the survey shows.",
                       key_topics=[section.title for section in outline.sections])]
    for order, section in enumerate(found):
        section.order = order
    return found


def there(folder: Path, corpus: CorpusMap, keep: bool = False) -> Optional[Outline]:
    """L'outline di questa mappa, se c'è già. ``keep``: anche se è di un'altra (``map_sha``), purché
    in questa ci siano tutti i suoi paper.

    Raises:
        DataError: non si legge, o assegna paper che nella mappa non ci sono.
        ConfigError: è di un'altra mappa: può avere correzioni fatte a mano, e a rifarlo decide
            l'utente; o con ``keep`` non c'è.
    """
    path = folder / NAME
    if not path.exists():
        if keep:
            raise ConfigError(f"{path} non c'è: niente da tenere. Senza --keep se ne propone uno")
        return None
    try:
        found = Outline.from_json(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise DataError(f"{path}: outline illeggibile ({exc}); correggilo, o rifallo con "
                        "--force") from exc
    if found.map_sha != corpus.input_sha and not keep:
        raise ConfigError(f"{path} viene da una mappa di prima. Con --keep resta questo, e si dice "
                          "quali paper non hanno un posto; con --force se ne fa un altro, e questo "
                          "si mette da parte")
    if strangers := sorted(_placed(found) - corpus.works.keys() - set(_surveys(corpus))):
        raise DataError(f"{path}: nella mappa non ci sono {', '.join(strangers)}. Toglili da "
                        "«papers» e «also», poi rilancia lo stesso comando")
    return found


def chat() -> Llm:
    """Il modello del ruolo ``planner``."""
    from paperhunter.utils.llm_factory import get_llm

    return get_llm("planner")
