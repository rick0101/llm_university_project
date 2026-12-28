"""Dai titoli di un documento alla posizione e al ruolo di ogni sezione.

GROBID dà le sezioni in fila, senza gerarchia: il livello si ricava dalla numerazione. Quella araba
sta nell'attributo ``n`` (``3.1``); lettere delle appendici (``A.1``) e numeri romani (``II.``)
restano invece nel testo del titolo, dove una «A» può anche essere un articolo.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from itertools import accumulate
from typing import Optional

from paperhunter.models import SectionRole


@dataclass(frozen=True)
class Heading:
    """Un titolo come sta nel TEI: testo, numero letto da GROBID, se è dopo la bibliografia."""

    text: str
    number: Optional[str] = None
    in_back: bool = False


@dataclass(frozen=True)
class Position:
    """Titoli dalla radice alla sezione (senza numeri) e ruolo."""

    path: tuple[str, ...]
    role: SectionRole


# La prima regola che si applica vince. OTHER ferma l'eredità dal titolo di sopra.
_ROLES: tuple[tuple[SectionRole, re.Pattern[str]], ...] = tuple(
    (role, re.compile(pattern)) for role, pattern in (
        (SectionRole.ABSTRACT, r"^abstract$"),
        # Le ultime tre sono di Cochrane, che stacca le lettere dei titoli (``_SPACED``).
        (SectionRole.APPENDIX, r"^appendi(x|ces)\b|^supplement(ary|al)\b|"
         r"^(additionaltables|characteristicsofstudies|dataandanalyses)$"),
        (SectionRole.OTHER,
         r"^acknowledge?ments?\b|^funding\b|\bethic|\bimpact statement|^broader impact|"
         r"\breproducibility\b|\bavailability\b|^author contributions?|^references$|"
         r"^bibliography$|^keywords$|\bchecklist$|\bconflicts? of interest|\bcompeting interest"),
        (SectionRole.LIMITATIONS, r"\blimitations?\b|\bthreats? to validity\b"),
        (SectionRole.RELATED,
         r"\brelated (works?|stud|research|literature)|\b(prior|previous) (works?|stud|research)|"
         r"\bliterature review"),
        (SectionRole.CONCLUSION,
         r"\bconclu(sions?|ding)\b|\bfuture (works?|directions?|research)\b|^summary$"),
        (SectionRole.INTRODUCTION, r"^introduction\b|^motivations?$"),
        (SectionRole.BACKGROUND,
         r"\bbackground\b|\bpreliminar|\bthreat models?\b|"
         r"\bproblem (formulation|definition|statement|setup|setting)|^notations?$"),
        (SectionRole.RESULTS, r"\bresults?\b|\bfindings\b|\bablations?\b"),
        (SectionRole.EXPERIMENTS,
         r"\bexperiment|\bevaluations?\b|\bset-?ups?\b|\bsettings?$|\bdatasets?$|\bbenchmarks?$|"
         r"\bmetrics?$|\bbaselines?$|\b(implementation|training) details\b|\bhyper-?parameters?\b|"
         r"\bcase stud"),
        (SectionRole.METHOD,
         r"\bmethod|\bapproach(es)?$|\bframework$|\balgorithm|\barchitecture$|\bdesign$"),
        (SectionRole.DISCUSSION, r"\bdiscussions?\b|\bimplications$|^analysis$"),
    ))

# Titoli di altri campi: si guardano solo se né un titolo né quello sopra di lui dicono altro.
_MAYBE: tuple[tuple[SectionRole, re.Pattern[str]], ...] = tuple(
    (role, re.compile(pattern)) for role, pattern in (
        (SectionRole.METHOD,
         r"^materials?\b|^(study )?(participants|patients|subjects|population|samples?)\b|"
         r"\bstatistical anal|\bdata (collection|sources?|extraction)\b|\bprocedures?$|"
         r"\bfabrication\b|\bsynthesis\b|\bcharacteri[sz]ation\b|\bmeasurements?\b|"
         r"\bprotocols?$|\bsearch strategy\b|\b(inclusion|exclusion|eligibility) criteria\b|"
         r"\bempirical (strategy|model|specification)\b|\bfield ?work\b"),
        (SectionRole.DISCUSSION, r"^interpretations?$"),
        (SectionRole.CONCLUSION, r"^outlook\b|^(future )?perspectives?$"),
        (SectionRole.INTRODUCTION, r"^main( text)?$"),
    ))

# Le parti di un articolo come si usa in medicina, in biologia, in chimica. Dove i titoli non hanno
# numeri, quelli che vengono dopo una di loro ne sono sottosezioni, fino alla prossima.
_PART = re.compile(
    r"materials? (?:and|&) methods?|(?:online )?methods?(?: (?:and|&) materials?)?|methodology|"
    r"(?:patients|subjects|participants) (?:and|&) methods?|experiments?|"
    r"experimental(?: (?:section|part|procedures?|methods?|details))?|findings|"
    r"results?(?: (?:and|&) (?:discussions?|analysis))?|discussions?(?: (?:and|&) conclusions?)?")

# Titoli che stanno in cima anche quando gli altri sono numerati.
_TOP_ROLES = frozenset({
    SectionRole.ABSTRACT, SectionRole.APPENDIX, SectionRole.OTHER, SectionRole.LIMITATIONS,
    SectionRole.RELATED, SectionRole.CONCLUSION, SectionRole.INTRODUCTION,
})

# Titoli che, senza un numero, stanno nel corpo e non in un'appendice.
_BODY_ROLES = frozenset({SectionRole.RELATED, SectionRole.CONCLUSION})
# Dopo uno di questi titoli il corpo può essere finito.
_LAST_ROLES = frozenset({SectionRole.CONCLUSION, SectionRole.LIMITATIONS, SectionRole.OTHER})

_ARABIC = re.compile(r"(\d{1,2}(?:\.\d{1,2})*)\.?")
_IN_TEXT = re.compile(
    r"(?P<appendix>appendix\s+)?"
    r"(?:(?P<letter>[A-Z])(?P<sub>(?:\.?\d{1,2})(?:\.\d{1,2})*)?|(?P<roman>[IVXL]{2,}))"
    r"(?P<end>\s*[.:)]\s*|\s+|$)(?P<title>.*)",
    re.IGNORECASE)
_ROMAN_AND_LETTER = re.compile(r"(?P<above>[IVXL]+\.\s+\S.*?)\s+(?P<below>A\.\s+\S.*)")
# «M E T H O D S Types of studies»: unite le lettere, le parole non si distinguono più.
_SPACED = re.compile(r"(?<!\S)[^\W\d_](?: (?:[^\W\d_]|['’&])){3,}(?!\S)")
_SOURCES = frozenset({"references", "bibliography"})
# I più comuni fra quei titoli: dopo uno intero, una lettera è la prima parola di ciò che segue.
_WHOLE = frozenset("""abstract acknowledgements acknowledgments appendices background conclusion
    conclusions discussion introduction methods objective objectives references results""".split())
_PARENTHESIS = re.compile(r"\d{1,2}\)\s*(?P<title>\S.*)")
_ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50}


def role_of(title: str) -> Optional[SectionRole]:
    """Il ruolo che un titolo dichiara da sé, None se non si capisce."""
    return _first(_ROLES, title)


def _first(roles: Sequence[tuple[SectionRole, re.Pattern[str]]],
           title: str) -> Optional[SectionRole]:
    return next((role for role, pattern in roles if pattern.search(_plain(title))), None)


def _plain(title: str) -> str:
    return " ".join(title.lower().split()).strip(" .:")


def _part(title: str) -> bool:
    return _PART.fullmatch(_plain(title)) is not None


def locate(headings: Sequence[Heading]) -> list[Position]:
    """La posizione di ogni titolo, nell'ordine di lettura."""
    numbers = {(heading.number or "").strip(" .") for heading in headings}
    split = [_split(heading, numbers) for heading in headings]
    parts = [part for found in split for part in found]
    # Ciò che viene dopo la bibliografia è in fondo anche se GROBID lo lascia nel corpo.
    last = next((i for i, part in enumerate(parts) if _plain(part.text) in _SOURCES
                 and not _goes_on(parts[:i], parts[i + 1:])), len(parts))
    parts[last:] = [replace(part, in_back=True) for part in parts[last:]]
    marks = [_read(part) for part in parts]
    walk = _Walk(roman=_has_roman_numbers(marks), parted=_has_parts(marks))
    places = [walk.place(part, mark, marks[i + 1:])
              for i, (part, mark) in enumerate(zip(parts, marks))]
    ends = accumulate(len(found) for found in split)
    return [places[end - 1] for end in ends]


def _goes_on(before: Sequence[Heading], after: Sequence[Heading]) -> bool:
    """Se dopo una bibliografia il testo riprende, come fra i capitoli di una tesi: con la sezione
    che viene dopo l'ultima numerata, o con una parte di un articolo che ancora non c'era."""
    there, rest = ([_read(part) for part in found if not part.in_back] for found in (before, after))
    top = max((int(mark.number[0]) for mark in there if mark.kind == "arabic"), default=0)
    parts = {role_of(mark.title) for mark in there if _part(mark.title)}
    return any(
        mark.kind == "arabic" and mark.number == (str(top + 1),) and top
        and role_of(mark.title) is not SectionRole.APPENDIX
        or _part(mark.title) and role_of(mark.title) not in parts for mark in rest)


def _split(heading: Heading, numbers: Collection[str]) -> list[Heading]:
    """I titoli che GROBID ha unito: «5 Study Design 5.1 Scenarios», «IV. METHOD A. Overview»,
    «R E S U L T S Description of studies».

    Se la 3.1 c'è già tra i ``numbers``, «3 Attacking Llama 3.1 Models» è un titolo solo.
    """
    text = " ".join(heading.text.split())
    if (match := _SPACED.search(text)) and (title := _joined(match[0])):
        before, after = text[:match.start()].strip(), text[match.start() + 2 * len(title):].strip()
        said = re.search(r"\w", before) is not None
        return [*([Heading(before, heading.number, heading.in_back)] if said else ()),
                Heading(title, None if said else heading.number, heading.in_back),
                *(_split(Heading(after, None, heading.in_back), numbers) if after else ())]
    above: Optional[Heading] = None
    if match := _ARABIC.fullmatch((heading.number or "").strip()):
        first = f"{match[1]}.1"
        inner = re.search(rf"(?<=\S)\s+{re.escape(first)}\.?\s+(?=\S)", text)
        if inner and first not in numbers:
            above = Heading(text[:inner.start()], heading.number, heading.in_back)
            below = Heading(text[inner.end():], first, heading.in_back)
    elif match := _ROMAN_AND_LETTER.fullmatch(text):
        above = Heading(match["above"], None, heading.in_back)
        below = Heading(match["below"], None, heading.in_back)
    return [heading] if above is None else [above, *_split(below, numbers)]


@dataclass(frozen=True)
class _Mark:
    """La numerazione che un titolo potrebbe avere: ``kind`` è ``arabic``, ``letter`` (solo un
    sospetto, finché la sequenza non la conferma), ``roman``, ``parenthesis`` o ``none``.

    Di una lettera, ``sure`` dice se ha la forma di un numero («A.», «A.1») e ``appendix`` se è
    scritto «Appendix A».
    """

    kind: str
    number: tuple[str, ...] = ()
    title: str = ""
    in_back: bool = False
    sure: bool = False
    appendix: bool = False


def _read(heading: Heading) -> _Mark:
    text, back = " ".join(heading.text.split()), heading.in_back
    if match := _ARABIC.fullmatch((heading.number or "").strip()):
        return _Mark("arabic", tuple(match[1].split(".")), text, back)
    if match := _PARENTHESIS.fullmatch(text):
        return _Mark("parenthesis", (), match["title"], back)
    match = _IN_TEXT.fullmatch(text)
    if match is None or not (match["letter"] or match["roman"]).isupper():
        return _Mark("none", (), text, back)
    if match["roman"]:
        return _Mark("roman", (match["roman"],), match["title"], back)
    sub = tuple(part for part in (match["sub"] or "").split(".") if part)
    title = match["title"] or (text if match["appendix"] else "")
    if not title or (":" in match["end"] and not (match["appendix"] or sub)):  # «Q: ...»
        return _Mark("none", (), text, back)
    appendix = bool(match["appendix"]) or role_of(title) is SectionRole.APPENDIX
    return _Mark("letter", (match["letter"], *sub), title, back, appendix=appendix,
                 sure=appendix or "." in f"{match['sub']}{match['end']}")


def _joined(spaced: str) -> str:
    """Un titolo con le lettere staccate, riunito; vuoto se è corto e non è un titolo noto, come in
    «vitamins A D E K». L'ultima può essere la prima parola di ciò che segue: «M E T H O D S A
    priori analyses»."""
    title = spaced.replace(" ", "")
    if title[:-1].lower() in _WHOLE and title.lower() not in _WHOLE:
        return title[:-1]
    return title if len(title) > 5 or role_of(title) else ""


def _roman_value(token: str) -> int:
    values = [_ROMAN.get(ch, 0) for ch in token]
    if 0 in values:
        return 0
    return sum(-v if v < max(values[i:]) else v for i, v in enumerate(values))


def _has_roman_numbers(marks: Sequence[_Mark]) -> bool:
    found = {_roman_value(mark.number[0]) for mark in marks if mark.kind == "roman"}
    arabic = sum(mark.kind == "arabic" and len(mark.number) == 1 for mark in marks)
    return bool({2, 3} & found) and arabic < 2


def _has_parts(marks: Sequence[_Mark]) -> bool:
    """Se i titoli non hanno numeri, e almeno due sono le parti di un articolo."""
    return (not any(mark.kind in ("arabic", "roman") for mark in marks)
            and len({role_of(mark.title) for mark in marks if _part(mark.title)}) > 1)


_Open = tuple[int, tuple[str, ...], str, SectionRole]


class _Walk:
    """I titoli già letti; in ``open`` quelli ancora aperti: (livello, numero, titolo, ruolo)."""

    def __init__(self, *, roman: bool, parted: bool) -> None:
        self.roman, self.parted = roman, parted
        self.appendix = False
        self.numbered = False
        self.concluded = False
        self.last_letter: Optional[str] = None
        self.last_roman = 0
        self.last_top = 0  # ultima sezione araba di primo livello
        self.roles: set[SectionRole] = set()
        self.open: list[_Open] = []
        self.by_number: dict[tuple[str, ...], _Open] = {}  # le sezioni arabe

    def place(self, heading: Heading, mark: _Mark, after: Sequence[_Mark]) -> Position:
        if heading.in_back and not (self._resumes(mark) or self._late(mark.title)):
            self._enter_appendix()
        level, number, title = self._level(heading, mark, after)
        title = title.strip(" .:") or title
        if mark.kind == "arabic" and number:  # un titolo senza numero può averle chiuse
            above = (self.by_number.get(number[:i]) for i in range(1, len(number)))
            self.open = [entry for entry in above if entry]
        while self.open and (self.open[-1][0] >= level or not _inside(number, self.open[-1][1])):
            self.open.pop()
        own = role_of(title)
        if own is SectionRole.APPENDIX:
            if level == 1:
                self._enter_appendix()
            else:  # «5.3 Supplementary note»
                own = None
        self.concluded |= level == 1 and own in _LAST_ROLES
        role = (SectionRole.APPENDIX if self.appendix else own
                or (self.open[-1][3] if self.open else _first(_MAYBE, title) or SectionRole.OTHER))
        self.roles.add(role)
        entry = (level, number, title, role)
        self.open.append(entry)
        if mark.kind == "arabic" and number:
            self.by_number[number] = entry
        return Position(tuple(entry[2] for entry in self.open), role)

    def _resumes(self, mark: _Mark) -> bool:
        """Se è una sottosezione del corpo che GROBID ha messo dopo la bibliografia."""
        return (mark.kind == "arabic" and not self.appendix and mark.number not in self.by_number
                and mark.number[:-1] in self.by_number)

    def _late(self, title: str) -> bool:
        """Se è una parte che certe riviste mettono dopo la bibliografia («Methods»), o una sua
        sottosezione."""
        if self.appendix or not self.parted:
            return False
        role = role_of(title)
        return role not in self.roles if _part(title) else (
            role not in _TOP_ROLES and self._in_a_part())

    def _in_a_part(self) -> bool:
        return self.parted and bool(self.open) and _part(self.open[0][2])

    def _enter_appendix(self) -> None:
        if not self.appendix:
            self.appendix = True
            self.open.clear()
            self.by_number.clear()  # la numerazione può ricominciare

    def _level(self, heading: Heading, mark: _Mark,
               after: Sequence[_Mark]) -> tuple[int, tuple[str, ...], str]:
        # tra appendici a lettere un numero solo è un elenco o un prompt, non una sezione
        listed = self.appendix and self.last_letter is not None and len(mark.number) == 1
        if mark.kind == "arabic" and not listed:
            self.numbered = True
            if len(mark.number) == 1:
                self.last_top = int(mark.number[0])
            return len(mark.number), mark.number, mark.title
        if self.roman and self._is_next_roman(mark):
            self.numbered, self.last_letter = True, None
            self.last_roman = _roman_value(mark.number[0])
            return 1, mark.number, mark.title
        if mark.kind == "letter" and self._is_letter(heading, mark, after):
            self.numbered, self.last_letter = True, mark.number[0]
            if self.roman and not (self.appendix or mark.appendix):
                chapter = self.open[0][1] if self.open else ()
                return 1 + len(mark.number), (*chapter, *mark.number), mark.title
            self._enter_appendix()
            return len(mark.number), mark.number, mark.title
        if self.roman and mark.kind == "parenthesis":
            return 3, (), mark.title
        text = " ".join(heading.text.split())
        if role_of(text) in _TOP_ROLES or not self.numbered:
            below = self._in_a_part() and not _part(text) and role_of(text) not in _TOP_ROLES
            return 1 + below, (), text
        numbered = [entry[0] for entry in self.open if entry[1]] or [1]
        return numbered[-1] + 1, (), text

    def _is_next_roman(self, mark: _Mark) -> bool:
        """GROBID perde qualche titolo, quindi la sequenza può saltare un paio di numeri."""
        value = _roman_value(mark.number[0]) if len(mark.number) == 1 else 0
        if not self.last_roman < value <= self.last_roman + 3:
            return False
        return mark.kind == "roman" or value == 1 or self.last_roman > 0

    def _follows(self, letter: str) -> bool:
        """Se ``letter`` continua la sequenza delle lettere."""
        return self.last_letter is not None and letter == chr(ord(self.last_letter) + 1)

    def _is_letter(self, heading: Heading, mark: _Mark, after: Sequence[_Mark]) -> bool:
        """Se la lettera è un numero di sezione e non la prima parola del titolo."""
        letter = mark.number[0]
        if self._follows(letter) or (letter == self.last_letter and mark.sure):
            return True
        if letter != "A":  # nessun titolo comincia per «C ...»; l'ordine di lettura può saltare
            return letter not in _ROMAN and (
                self.appendix or self.roman or not self._goes_on(after))
        if self.roman or (self.appendix and mark.sure):
            return True
        if self.last_letter is not None:
            return False
        # Prima appendice: poi non riprendono le sezioni numerate, e la sequenza va avanti (se il
        # titolo è già dopo la bibliografia basta quello).
        if self._goes_on(after):
            return False
        near = next((m for m in after if m.in_back or m.kind == "letter" and m.number[0] in "AB"),
                    None)
        return mark.sure or mark.in_back or (near is not None and not near.in_back and (
            near.number[0] == "B" or near.sure))

    def _goes_on(self, after: Sequence[_Mark]) -> bool:
        """Se più avanti il corpo riprende: con la prossima sezione numerata o, senza numeri, con un
        titolo come «Conclusion». Dopo le conclusioni si guarda solo fino al prossimo titolo
        d'appendice, perché lì un numero può essere la voce di un elenco."""
        for mark in after:
            if mark.in_back or (self.concluded and mark.kind == "letter" and (
                    mark.sure or mark.number[0] not in {"A", *_ROMAN})):
                return False
            if self.last_top:
                if mark.kind == "arabic" and mark.number == (str(self.last_top + 1),):
                    return True
            elif mark.kind == "none" and role_of(mark.title) in _BODY_ROLES:
                return True
        return False


def _inside(number: tuple[str, ...], parent: tuple[str, ...]) -> bool:
    """Se una sezione ``number`` può stare sotto ``parent`` (senza numero: sì)."""
    return not number or not parent or number[:len(parent)] == parent
