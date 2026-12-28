"""Il testo di una sezione: le sue frasi, che cosa citano, che cosa non va e come si corregge.

Il Writer non scrive chiavi BibTeX: indica le frasi dei paper che ha davanti, ``[P3.s17]``, e la
chiave la mette il codice (``mark``). Nella bozza resta ``[chiave:s17,s18]``, da cui si ricava tutto
il resto: il testo del survey (``publish``), le citazioni con la loro evidenza (``citations``), i
difetti che si vedono senza un modello (``defects_of``). Una correzione cambia solo le frasi
indicate (``corrected``).
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from difflib import SequenceMatcher
from itertools import combinations
from typing import NamedTuple, Optional

from pydantic import BaseModel, Field

from paperhunter.cards.validators import numbers, usual, written
from paperhunter.catalog.keys import surname
from paperhunter.models import BibKey, DocId, EvidenceRef, Sid


class Said(NamedTuple):
    """Una frase di un paper. ``mark``: di chi parla (``O M R - T``: ``context``)."""

    mark: str
    text: str


class Source(NamedTuple):
    """Un paper che la sezione può citare, e le sue frasi che il Writer ha davanti."""

    key: BibKey
    doc_id: DocId
    title: str
    authors: Sequence[str]
    years: Collection[int]
    name: Optional[str]  # come si chiama ciò che gli autori hanno fatto, se si sa
    said: Mapping[Sid, Said]
    # Un'opera che il corpus non ha: le frasi sono di altri paper, e queste dicono di quali.
    told: Mapping[Sid, EvidenceRef] = {}
    usable: bool = True  # se porta qualcosa da usare, e non solo un risultato

    def ref(self, sid: Sid) -> EvidenceRef:
        """La frase di ``P3.s17`` nel suo documento."""
        return self.told.get(sid, f"{self.doc_id}:{sid}")

    @property
    def who(self) -> str:
        """Il titolo, gli autori e gli anni, per un prompt."""
        authors = ", ".join(self.authors[:3]) + (" et al." if len(self.authors) > 3 else "")
        years = "/".join(map(str, sorted(self.years)))
        return f"«{self.title}», {authors or 'authors unknown'}, {years or 'no year'}"

    @property
    def by(self) -> str:
        """I suoi autori come li chiama una frase: «Zou et al.», «van Dijk and Li»."""
        who = [_family(author) for author in self.authors]
        if len(who) > 2:
            return f"{who[0]} et al."
        return " and ".join(who) or self.title


Sources = Mapping[int, Source]  # il numero è quello di ``P3``

_PARTICLES = frozenset(
    "al bin da das de del della den der di do dos du el ibn la le ten ter van von zu zur".split())


# «Mahesh PA», «Prasanth k», «Anusha vs»: in fondo ci sono le iniziali. «Ng» è un cognome.
_INITIALS = re.compile(r"\w|[A-Z]{2}|(?!Ng$)(?i:[^\Waeiouy\d_]{2})")
_GROUP = re.compile(r"\b(?:Association|Collaborat\w+|Committee|Consortium|Group|Investigators|"
                    r"Network|Organi[sz]ation|Society|Team)\b")


def _family(author: str) -> str:
    """Il cognome com'è scritto, con gli accenti e le particelle, che ``surname`` toglie, ma non
    tutto in maiuscole; il nome intero, se al suo posto ci sono delle iniziali, o se è un gruppo."""
    if _GROUP.search(author):
        return author
    author = author.title() if author.isupper() else " ".join(
        word.title() if len(word) > 2 and word.isupper() else word for word in author.split())
    if "," in author:
        return author.partition(",")[0].strip() or surname(author)
    words = author.split()
    last = next((n for n, word in enumerate(words) if surname(word) == surname(author)), None)
    if last is None:
        return surname(author)
    if _INITIALS.fullmatch(words[last].replace(".", "")):
        return author
    first = last
    while first > 1 and words[first - 1].lower() in _PARTICLES:  # il primo è un nome
        first -= 1
    return " ".join(words[first:last + 1])


class Defect(BaseModel):
    """Che cosa non va in una frase (da 1), o in tutta la sezione. In inglese: lo legge il
    Writer."""

    sentence: Optional[int] = Field(None, ge=1, description="Numero della frase nel testo")
    said: str = Field(..., description="Che cosa non va")
    # La frase è giusta e si legge male: la correzione non la può togliere. Non si salva: vale nel
    # giro in cui lo si dice.
    wording: bool = Field(False, exclude=True)


class Cited(NamedTuple):
    """Una fonte di una frase, e la parte della frase che deve sostenere: ``part``, com'è nel survey
    ``claim``."""

    key: BibKey
    sids: tuple[Sid, ...]
    part: str
    claim: str


class Sentence(NamedTuple):
    """Una frase, e che cosa bisogna aver letto per capirla: la frase ``leans`` (da 1), da cui viene
    il suo «It …» o di cui è una voce, o l'intestazione della sua tabella (``header``)."""

    start: int
    end: int
    text: str
    leans: Optional[int] = None
    header: str = ""


# ============================================================================
# Le citazioni
# ============================================================================

_ONE = r"[^\s\[\];,]+:s\d+(?:,s\d+)*"
_MARK = re.compile(rf"\[({_ONE}(?:; {_ONE})*)\]")
_MARKS = re.compile(rf"(?:\s*{_MARK.pattern})+[.;,]?")
_LABELS = re.compile(r"\[([^\[\]]*\bP\d[^\[\]]*)\]|\(([^()\[\]]*\bP\d+\W{0,2}s\d[^()\[\]]*)\)")
_LABEL = re.compile(r"(?:P(\d+)\W{0,2})?(?:s(\d+)(?:\s*[-–]\s*(?:P(\d+)\W)?s?(\d+))?)?")
_LEFT = re.compile(r"\b[Pp]\d+\W{0,2}s\d+|\bP(\d+)\b|[\[(]s\d+(?:\s*[,;–-]\s*s?\d+)*[\])]")
_NUMBER_IN_TITLE = re.compile(r"\s*[\[(][^\[\]()]*\bP\d+\b[^\[\]()]*[\])]")
_WIDEST = 10  # frasi in un intervallo: oltre, non è un'evidenza
_TABLE_TITLE = re.compile(
    r"(?:^ {0,3}#{1,6}[ \t][^\n]*\n\s*)+(?=(?:[ \t]*\|[^\n]*(?:\n|\Z))+\s*\Z)", re.M)
_OPEN_ROW = re.compile(r"^([ \t]*\|.*[^|\s])[ \t]*$", re.M)


def mark(text: str, sources: Sources) -> str:
    """Le citazioni come le scrive il Writer, con la chiave al posto di ``P3``. Quelle che non si
    capiscono restano com'erano: le trova ``defects_of``. Un titolo e l'intestazione di una tabella
    non citano niente: nessuno le verificherebbe. Un titolo in grassetto diventa un titolo: se no
    sarebbe l'inizio della frase che segue. Una riga di tabella finisce con «|»: senza, il LaTeX non
    la riconosce. Un'opera citata due volte di seguito in una frase si cita una volta
    (``_once``)."""
    def keyed(found: re.Match[str]) -> str:
        cited: dict[BibKey, list[Sid]] = {}
        paper = None
        for piece in re.split(r"\s*[;,]\s*", (found[1] or found[2]).strip()):
            label = _LABEL.fullmatch(piece)
            if not label:
                return found[0]
            paper = int(label[1]) if label[1] else paper
            if paper not in sources or label[3] and int(label[3]) != paper:
                return found[0]
            sids = cited.setdefault(sources[paper].key, [])
            if label[2]:
                first, last = int(label[2]), int(label[4] or label[2])
                if not first <= last <= first + _WIDEST:
                    return found[0]
                sids += [f"s{n}" for n in range(first, last + 1)
                         if n in (first, last) or f"s{n}" in sources[paper].said]
        if not all(cited.values()):
            return found[0]
        return f"[{'; '.join(_one(key, sids) for key, sids in cited.items())}]"

    text = _BOLD_TITLE.sub(lambda found: found[0] if _LABELS.search(found[0])
                           else f"###### {found[1].strip()}", text)
    text = re.sub(r"\((\[[^\[\]()]*\])\)", r"\1", text)  # «([P1.s2])»
    lines = _OPEN_ROW.sub(r"\1 |", _LABELS.sub(keyed, text)).split("\n")
    return _once("\n".join(
        _NUMBER_IN_TITLE.sub("", _without_marks(line)) if _HEADING.match(line)
        or _is_header(lines, n) else line for n, line in enumerate(lines)))


def untitled(marked: str) -> str:
    """Una sezione senza il titolo della tabella che la chiude, se ne ha una sola: è il suo."""
    lines = marked.split("\n")
    one = sum(_is_header(lines, n) for n in range(len(lines))) == 1
    return _TABLE_TITLE.sub("", marked) if one else marked


def _once(marked: str) -> str:
    """«A [X:s1], B [X:s2]» diventa «A, B [X:s1,s2]»: una citazione copre ciò che viene prima, fino
    a quella di un'altra opera. Una riga di tabella che parla di un'opera sola la cita una volta,
    la prima: vale per tutta la riga."""
    changed = {}
    for n, sentence in enumerate(sentences(marked), start=1):
        found = list(_MARK.finditer(sentence.text))
        cited = [{key: list(sids) for key, sids in _read(one[1])} for one in found]
        if sentence.text.startswith("|"):
            if len(found) > 1 and len({frozenset(one) for one in cited}) == 1:
                every = "; ".join(_one(key, [sid for one in cited for sid in one[key]])
                                  for key in cited[0])
                start, end = found[0].span()
                changed[n] = (f"{sentence.text[:start]}[{every}]"
                              f"{_without_marks(sentence.text[end:])}")
            continue
        parts, at = [], 0
        for k, one in enumerate(found):
            parts.append(sentence.text[at:one.start()])
            at = one.end()
            if k + 1 < len(found) and cited[k].keys() == cited[k + 1].keys():
                parts[-1] = parts[-1].rstrip()
                cited[k + 1] = {key: cited[k][key] + sids for key, sids in cited[k + 1].items()}
            else:
                parts.append(f"[{'; '.join(_one(key, sids) for key, sids in cited[k].items())}]")
        if len(parts) < 2 * len(found):
            changed[n] = "".join([*parts, sentence.text[at:]])
    return _edited(marked, changed) if changed else marked


def unmark(marked: str, sources: Sources) -> str:
    """La bozza come la legge il Writer, con ``P3`` al posto della chiave."""
    number = {source.key: n for n, source in sources.items()}
    return _MARK.sub(lambda found: "[" + "; ".join(
        ", ".join(f"P{number[key]}.{sid}" if key in number else f"P?.{sid}" for sid in sids)
        for key, sids in _read(found[1])) + "]", marked)


def publish(marked: str) -> str:
    """Il testo del survey: di ogni citazione resta la chiave. Con una parentesi subito dopo sarebbe
    un link."""
    return re.sub(rf"{_MARK.pattern}(\(?)", lambda found: (
        f"[{', '.join(key for key, _ in _read(found[1]))}]{found[2] and ' ('}"), marked)


def keys(marked: str) -> list[BibKey]:
    """Le chiavi citate, ognuna una volta."""
    return list(dict.fromkeys(key for found in _MARK.finditer(marked)
                              for key, _ in _read(found[1])))


# Un rimando ad altre sezioni, col titolo; uno col numero non porta da nessuna parte.
QUOTED = r"[\"“]([^\"“”\n]+)[\"”]"
_QUOTED = QUOTED.replace("(", "(?:", 1)
LINK = re.compile(r"\s*\((?:see|cf\.)(?: also)?(?: the)?(?: sections?)? "
                  rf"(?:{_QUOTED}(?:(?:,|,? and|,? or) {_QUOTED})*"
                  r"(?: for (?:more )?details?)?|(?:Sections?|Sec\.|Sect\.|§)\s*\d[\d., and]*)"
                  r"\.?\)", re.IGNORECASE)


def plain(text: str) -> str:
    """Una frase senza le sue citazioni e i suoi rimandi. Uno con dentro una citazione dice
    qualcosa: resta."""
    return _without_marks(LINK.sub("", text)).strip()


def in_words(one: Sentence) -> str:
    """Una frase per chi la legge da sola, senza citazioni: di una riga di tabella ogni cella ha il
    nome della sua colonna, e quelle vuote mancano."""
    if one.header in ("", "|"):
        return plain(one.text)
    names, cells = ([cell.strip() for cell in plain(row).strip("| ").split("|")]
                    for row in (one.header, one.text))
    if len(names) != len(cells):  # un «|» dentro una cella: non si sa di che colonna è
        return f"{plain(one.header)} {plain(one.text)}"
    return "; ".join(f"{name}: {cell}" if n else cell for n, (name, cell) in enumerate(
        zip(names, cells)) if cell.strip("–- "))


def count_words(marked: str) -> int:
    """Le parole di un testo, senza le citazioni, i segni del Markdown e le tabelle: una lunghezza
    si chiede alla prosa."""
    prose = "\n".join(line for line in marked.split("\n") if not line.lstrip().startswith("|"))
    return sum(bool(re.search(r"\w", word)) for word in _without_marks(prose).split())


def citations(sentence: str) -> list[Cited]:
    """Le fonti di una frase. Se ne ha in più punti, ognuna sostiene ciò che viene prima di lei,
    dalla precedente in poi; l'ultima anche ciò che la segue."""
    groups: list[tuple[int, list[re.Match[str]]]] = []
    end = 0
    for found in _MARK.finditer(sentence):
        if groups and not re.search(r"\w", sentence[end:found.start()]):
            groups[-1][1].append(found)
        else:
            groups.append((end, [found]))
        end = found.end()
    cited = []
    for n, (start, marks) in enumerate(groups):
        stop = marks[-1].end() if n < len(groups) - 1 else len(sentence)
        claim = sentence[start:stop].strip().lstrip(" ,;:")
        cited += [Cited(key, sids, plain(claim), publish(claim))
                  for found in marks for key, sids in _read(found[1])]
    return cited


def _one(key: BibKey, sids: Iterable[Sid]) -> str:
    return f"{key}:{','.join(dict.fromkeys(sids))}"


def _read(inside: str) -> Iterator[tuple[BibKey, tuple[Sid, ...]]]:
    for one in inside.split("; "):
        key, _, sids = one.rpartition(":")
        yield key, tuple(sids.split(","))


def _without_marks(text: str) -> str:
    return re.sub(rf"\s*{_MARK.pattern}", "", text)


# ============================================================================
# Le frasi
# ============================================================================

_HEADING = re.compile(r"\s{0,3}#{1,6}\s")
# «**1.2 Filters**» da solo su una riga; con un punto in fondo è una frase.
_BOLD_TITLE = re.compile(r"^ {0,3}\*\*((?=[A-Z\d])[^*\n]{3,80}(?<![.:,;!?]))\*\*[ \t]*$", re.M)
_BULLET = re.compile(r"\s*(?:[-*+•]|\d{1,2}[.)])\s+")
_STOP = re.compile(r"[.!?]+[\"'”’)*_]*")
_ABBREVIATED = re.compile(
    r"(?:\b(?:et al|e\.g|i\.e|a\.k\.a|w\.r\.t|vs|cf|viz|resp|approx|ca|Figs?|Tabs?|Algs?|Secs?|"
    r"Eqs?|Refs?|Nos?|Dr|Prof|St)|(?<!\w)[A-Z])\.$")


# Comincia parlando di ciò che ha nominato la frase prima.
_GOES_ON = re.compile(
    r"\W*(?:(?:[\w-]+,?\s+){0,3}?(?:its?|they|their|them|these|those|both|such(?! as\b)|"
    r"this(?! (?:section|survey|paper)\b))|(?:[\w-]+,\s+)?the (?:same|two|three|latter|former|"
    r"authors?|algorithm|approach|attack|benchmark|compound|dataset|defen[sc]e|design|device|drug|"
    r"experiment|framework|material|method|model|process|sensor|study|system|technique|tool|"
    r"treatment|trial|work))\b", re.IGNORECASE)


def sentences(text: str) -> list[Sentence]:
    """Le frasi di un testo Markdown, in ordine. Una riga di tabella è una frase; i titoli e
    l'intestazione di una tabella non lo sono."""
    found: list[Sentence] = []
    items: list[tuple[int, int]] = []  # rientro e prima frase delle voci d'elenco aperte
    lead: Optional[int] = None  # la frase che introduce l'elenco
    for block in _blocks(text):
        if block.indent is None and block.start < block.end:
            items, lead = [], None
        for turn, (start, end) in enumerate(_split(text, block.start, block.end)):
            before = len(found) or None
            if found and any(map(_HEADING.match, text[found[-1].end:start].split("\n"))):
                items, lead, before = [], None, None  # sotto un altro titolo si ricomincia
            leans = before if _GOES_ON.match(text, start, end) else None
            if block.indent is not None and turn == 0:
                if not items and before and plain(found[-1].text).rstrip("*_ ").endswith(":"):
                    lead = before
                items = [item for item in items if item[0] < block.indent]
                leans = items[-1][1] if items else lead
                items.append((block.indent, len(found) + 1))
            found.append(Sentence(start, end, text[start:end], None if block.header else leans,
                                  block.header))
    return found


def befores(found: Sequence[Sentence]) -> list[str]:
    """Di ogni frase, che cosa bisogna aver letto prima: le frasi che continua, o l'intestazione
    della sua tabella."""
    said: list[str] = []
    for one in found:
        said.append(plain(one.header) or (
            f"{said[one.leans - 1]} {plain(found[one.leans - 1].text)}".strip()
            if one.leans else ""))
    return said


class _Block(NamedTuple):
    """Un capoverso, una voce d'elenco (``indent``) o una riga di tabella (``header``)."""

    start: int
    end: int
    indent: Optional[int] = None
    header: str = ""


def _blocks(text: str) -> Iterator[_Block]:
    lines = text.splitlines(keepends=True)
    block, at, header = _Block(0, 0), 0, ""
    for n, line in enumerate(lines):
        row, bullet = line.lstrip().startswith("|"), _BULLET.match(line)
        apart = not line.strip() or _HEADING.match(line) or _is_rule(line)
        if apart or row or bullet:
            yield block._replace(end=at)
            block = _Block(at + len(line), 0)
            if bullet and not apart:
                block = _Block(at + bullet.end(), 0, len(line) - len(line.lstrip()))
        if not row:
            header = ""
        elif _is_header(lines, n):
            header = line.strip()
        elif not apart:
            yield _Block(at, at + len(line), header=header or "|")
        at += len(line)
    yield block._replace(end=at)


def _is_rule(line: str) -> bool:
    """La riga tra due parti del testo, o sotto l'intestazione di una tabella."""
    signs = set(line) - set(" \t\r\n")
    return line.count("-") > 2 and "---" in line and signs <= set("-:|") or (
        len(signs) == 1 and signs <= set("-*_") and sum(map(line.count, signs)) > 2)


def _is_header(lines: Sequence[str], n: int) -> bool:
    return (lines[n].lstrip().startswith("|") and n + 1 < len(lines) and _is_rule(lines[n + 1])
            and lines[n + 1].lstrip().startswith("|"))


def _split(text: str, start: int, last: int) -> Iterator[tuple[int, int]]:
    """Le frasi di un blocco; una citazione dopo il punto è ancora della frase, e una citazione tra
    virgolette non si divide."""
    while start < last and text[start].isspace():
        start += 1
    while last > start and text[last - 1].isspace():
        last -= 1
    if text[start:last].startswith("|"):
        yield start, last
        return
    for stop in _STOP.finditer(text, start, last):
        end = stop.end()
        if stop.start() < start or end < last and not re.match(r"\s|\[", text[end:last]):
            continue
        quoted = text[start:end]
        if (quoted.count('"') % 2 or quoted.count("“") > quoted.count("”")) and re.search(
                r'["”]', text[end:last]):
            continue
        marks = _MARKS.match(text, end, last)
        cut = _ABBREVIATED.search(text, start, stop.start() + 1) or re.fullmatch(
            r"\W*\d{1,2}\.", text[start:stop.start() + 1])  # «**1. Filters.**»
        if marks:
            if cut and not marks[0].endswith(".") or re.match(
                    r"\s*[a-z]", text[marks.end():last]):
                continue
            end = marks.end()
        elif cut or re.match(r"\s*[a-z]", text[end:last]):
            continue
        if end < last and not text[end].isspace():
            continue
        yield start, end
        start = end
        while start < last and text[start].isspace():
            start += 1
    if start < last:
        yield start, last


# ============================================================================
# I difetti
# ============================================================================

_ET_AL = re.compile(r"([^\W\d_][\w'’-]+)[*_]*,?\s+[*_]*et\.? al\b")
_PERCENT = re.compile(r"(?<![\w.,-])\d(?=\s?(?:%|percent\b|[x×](?!\w)))")
# Con l'unità di una lettera ci vuole lo spazio: «5 K», non «100K tokens» né «the 1990s».
_RESULT = re.compile(
    r"\d[\d.,]*\s?(?:%|‰|percent\b|points?\b|[x×](?!\w)|°|(?-i:(?:(?<=\s)|[fpnµμmkMGT])"
    r"(?:A|Ah|Bq|eV|F|g|Hz|J|K|L|m|M|mol|N|Pa|s|T|V|W|Wh)(?:[²³]|\^?-?[123])?(?![\w'’-])))|"
    r"\d+\.\d+")
YEAR = re.compile(r"(?:19|20)\d\d")
# In un nome un numero non misura niente: «OWASP Top 10», «Llama 2 70B»; un anno sì.
_NAMED = re.compile(r"(?<=\w[ -])[A-Z][\w.]*(?:[ -](?!(?:19|20)\d\d\b)\d[\w.]*)+(?![\w.]|\s?%)")
# Ciò che una fonte mette davanti a un numero, e che cambia che cosa dice. Non «over»: «over 24 h»
# può essere «in 24 ore».
_HEDGE = (r"(?:(?:no|not) )?(?:more|less|fewer|greater) than|up to|at most|at least|"
          r"as (?:low|high|many|few|much) as|an average of|a (?:maximum|minimum) of")
_ROUGHLY = r"about|approximately|around|roughly|nearly|almost|close to"
# Come altro lo si può dire, prima del numero o dopo.
_LIMITED = (rf"(?:\b(?:{_HEDGE}|{_ROUGHLY}|over|above|below|under|beyond|within|exceed\w*|some|"
            r"max(?:im\w+)?|min(?:im\w+)?|averag\w+|mean|best|worst|peak\w*|reach\w*|down to)\b"
            r"[^.;]{0,40}?|[<>≤≥~≈±]\s?)")
_LIMITED_AFTER = (r"(?:\s?(?:%|percent\b|°?\w+))?(?:\+|,? (?:or (?:more|less|fewer|higher|lower|"
                  r"above|below)|at (?:best|worst|most|least)|on average|in the best case)\b)")
# Chi è arrivato prima: «the first gradient-based attack on …», «GCG, the first attack, …»; non «the
# first attack, GCG, asks …» né «the first defense layer», che contano.
_THING = (r"first (?:[\w-]+ ){0,3}?(?:algorithm|analysis|approach|attack|benchmark|compound|"
          r"dataset|defen[sc]e|demonstration|design|device|drug|evaluation|experiment|framework|"
          r"jailbreak|material|measurement|method|model|paper|proof|report|sensor|study|survey|"
          r"synthesis|system|technique|theory|tool|treatment|trial|work)s?")
_FIRST = re.compile(
    rf"\bthe (?:[\w'’]+ )?{_THING}(?= (?:against|by|for|in|of|on|that|to|using|which|with)\b)|"
    rf"(?<=[,(—–] )(?:the )?{_THING}(?= ?[,;.)—–]|\s*$)|(?<=\()(?:the )?{_THING}(?=\))|"
    r"\b(?:are|as|be|being|is|the|was|were) first to\b|"
    r"\b(?:are|is|was|were) (?:among |one of )?the first\b"
    r"(?! (?:half|layer|line|message|part|phase|sentence|stage|step|token|turn|word)s?\b)|"
    r"\bfor the first time\b|\bearliest\b|\bas early as\b|\bpioneer\w*|\bseminal\b", re.IGNORECASE)
# Una fonte che lo dice; «we first compute …» e «first, …» sono un ordine.
_SAYS_FIRST = re.compile(
    r"(?<!\bwe )\bfirst\b(?!,| (?:half|layer|part|phase|stage|step|then|we)\b)|\bearliest\b|"
    r"\bpioneer\w*|\bseminal\b|\bno (?:\w+ )?(?:benchmark|existing|method|other|paper|previous|"
    r"prior|research|study|work)\b|\b(?:has|have) (?:never|not(?: yet)?) been\b", re.IGNORECASE)
# Un primato, un confronto o un'assenza: anche senza numeri né nomi, qualcuno l'ha misurato.
_RANKED = re.compile(
    _FIRST.pattern + r"|\bstate[- ]of[- ]the[- ]art\b(?! (?:\w+ )?(?:classifier|defen[sc]e|"
    r"detector|filter|guardrail|LLM|model|system)s)|\boutperform\w*|"
    r"\b(?:no|few) (?:\w+ )?(?:works?|stud(?:y|ies)|papers?|research|surveys?|benchmarks?)\b",
    re.IGNORECASE)
# Tutto questo, e che cosa ha trovato qualcuno.
_CLAIMED = re.compile(
    _RANKED.pattern + r"|"
    r"(?:\b(?:authors|researchers|stud(?:y|ies)|works?|papers?|experiments|evaluations)|"
    r"(?-i:\b[A-Z][\w'’-]+ and [A-Z][\w'’-]+)) (?:\w+ )?"
    r"(?:show|report|f[io]u?nd|demonstrat|observ|prov|confirm|propos|introduc)\w*", re.IGNORECASE)
_LEAD_IN = re.compile(r"\W*\*\*[^*]{1,60}\*\*\W*")  # «**GuardX.**» è un titolo
# Non «retrieved context» o «whitelist»: possono essere l'argomento.
_JARGON = re.compile(
    r"\b(?:citable|bibtex|corpus of sources|source set|retrieved literature|"
    r"(?:provided|surveyed|available) corpus|"
    r"(?:the|these) (?:provided|supplied|available) (?:passages|excerpts|papers|sources|material)|"
    r"(?:the|this) (?:material|excerpts?) (?:does|do) not|"
    r"(?:papers|sources|works|studies) (?:retrieved|considered|available) (?:for|in) this survey|"
    r"(?-i:ASSIGNED|RELATED|NAMED) (?:papers?|works?))\b", re.IGNORECASE)


_BARE_ROW = ("a row of a table is about a paper: cite, right after its name, the sentences that "
             "say what is in the row, or remove it")


def defects_of(marked: str, sources: Sources, *, of_survey: bool = False) -> list[Defect]:
    """Che cosa non va nelle citazioni di un testo, e nelle frasi che dovrebbero averne una: una
    riga di tabella sempre, se no nessuno la verifica. ``of_survey``: il testo può parlare di come è
    fatto il survey."""
    by_key = {source.key: (n, source) for n, source in sources.items()}
    names = [source.name for source in sources.values() if source.name]
    return [Defect(sentence=n, said=said)
            for n, sentence in enumerate(sentences(marked), start=1)
            for said in (*_wrong(sentence.text, by_key, names),
                         *([_BARE_ROW] if sentence.header and not keys(sentence.text) else ()),
                         *(() if of_survey else _about_itself(sentence.text)))]


def unsourced_names(marked: str, sources: Sources) -> list[Defect]:
    """I metodi che il testo nomina senza mai citare chi li ha fatti: la prima frase di ognuno.
    Quelli che nomina solo la tabella si spiegano tutti in una frase, prima di lei: una riga cita
    solo la sua opera, e un'aggiunta in mezzo a un capoverso ne rompe il filo."""
    cited, found, there = set(keys(marked)), [], sentences(marked)
    tabled: list[tuple[int, str, str]] = []
    made: dict[str, list[int]] = {}
    for number, source in sources.items():
        if source.name:
            made.setdefault(source.name, []).append(number)
    for name, papers in made.items():
        if cited.isdisjoint(sources[number].key for number in papers):
            where = [n for n, sentence in enumerate(there, start=1) if re.search(
                rf"(?<![\w-]){re.escape(name)}(?![\w-])", plain(sentence.text))]
            which = " or of ".join(f"P{number}" for number in papers)
            if prose := [n for n in where if not there[n - 1].header]:
                found.append(Defect(sentence=prose[0], said=(
                    f"it names {name}, the work of {which}, and the section never cites it: say "
                    f"what {name} is in a clause of its own, as in «{name}, which … "
                    f"[P{papers[0]}.s…], …», before what others do with it")))
            elif where:
                tabled.append((where[0], name, which))
    if tabled:
        before = enumerate(there[:min(tabled)[0]], start=1)
        last = max((n for n, sentence in before if not sentence.header), default=0)
        them, each = ("them", "each") if len(tabled) > 1 else ("it", "it")
        _, name, which = tabled[0]
        found.append(Defect(said=(
            "the table names " + ", ".join(f"{one}, the work of {of}" for _, one, of in tabled) +
            f", and the section never cites {them}: add after w{last}, right before the table, one "
            f"sentence that says what {each} is, as in «In the table, {name} is a method that … "
            f"[{which.split()[0]}.s…]»; the table stays as it is")))
    return found


def _speaks_of(text: str, name: str) -> bool:
    """«GuardX blocks …», «However, GuardX …»: la frase dice qualcosa di lui, non lo nomina solo."""
    return bool(re.match(
        rf"\W*(?:[\w '’-]{{1,40}}, )?(?:both |the )?{re.escape(name)}(?![\w-])", text))


def _about_itself(sentence: str) -> Iterator[str]:
    if jargon := _JARGON.search(plain(sentence)):
        yield f"«{jargon[0]}» is about how this survey is made: write about the topic"


def _wrong(sentence: str, by_key: Mapping[BibKey, tuple[int, Source]],
           names: Sequence[str]) -> Iterator[str]:
    cited, text = citations(sentence), plain(sentence)
    if left := _left(text, {n for n, _ in by_key.values()}):
        yield (f"{', '.join(left)}: cite sentences that are "
               "in the material, in square brackets, as [P1.s2] or [P1.s2; P4.s7], and call a "
               "paper by its authors")
    for one in cited:
        if one.key not in by_key:
            yield f"{', '.join(one.sids)}: cited from a paper that is not in the material"
            continue
        number, source = by_key[one.key]
        yield from _evidence(one, number, source)
    people = {surname(author).casefold() for one in cited if one.key in by_key
              for author in by_key[one.key][1].authors}
    if cited:
        for name in strangers(text, people):
            yield (f"{name} et al. are not the authors of what it cites: cite their own paper, "
                   "or do not name them")
    elif specific := [*(f"{name} et al." for name in strangers(text)), *_specific(text, names, [
            source.title for _, source in by_key.values()])]:
        yield (f"it says something specific ({', '.join(dict.fromkeys(specific))}) without a "
               "source: cite the sentences that say it, make it general, or remove it")


def strangers(text: str, people: Collection[str] = ()) -> list[str]:
    """Gli autori che il testo nomina («Zou et al.») e che non sono tra questi cognomi."""
    return [found[1] for found in _ET_AL.finditer(text)
            if surname(found[1]).casefold() not in people]


def _left(text: str, papers: Collection[int]) -> list[str]:
    """Le citazioni che non si sono capite, e i ``P3`` di questi paper."""
    return list(dict.fromkeys(found[0] for found in _LEFT.finditer(text)
                              if found[1] is None or int(found[1]) in papers))


def _evidence(one: Cited, number: int, source: Source) -> Iterator[str]:
    """Una citazione e le sue frasi: ci sono, sono degli autori, hanno i numeri."""
    missing = [sid for sid in one.sids if sid not in source.said]
    if missing:
        yield f"{', '.join(missing)} of P{number}: not in the material"
        return
    said = [source.said[sid] for sid in one.sids]
    if source.told:
        if beyond := [*sorted(numbers(_NAMED.sub(" ", one.part)) - {
                str(year) for year in source.years}),
                      *(found[0] for found in _RANKED.finditer(one.part))]:
            yield (f"{', '.join(beyond)}: P{number} is known only from what other papers say of "
                   "it; cite it for what it is, who made it and when, and nothing more")
        return
    if others := [sid for sid, line in zip(one.sids, said) if line.mark == "R"]:
        yield (f"{', '.join(others)} of P{number}: marked R, it is about the work of others; "
               f"P{number} cannot be cited for it")
    elif not any(line.mark in "OM" for line in said):
        yield (f"{', '.join(one.sids)} of P{number}: marked «-»; cite with it the O or M sentence "
               "that it continues, or remove it")
    known = written(*(line.text for line in said)) | {str(year) for year in source.years}
    if invented := sorted(_figures(one.part) - known):
        yield (f"{', '.join(invented)}: not in the sentences that it cites from P{number}; copy "
               "the number as it is written there, and cite the sentence that has it")
    first = _FIRST.search(one.part)
    if first and not any(_SAYS_FIRST.search(line.text) for line in said):
        yield (f"«{first[0]}»: the sentences that it cites from P{number} do not say it; cite the "
               "one that does, or leave it out")


def limits_lost(part: str, said: Sequence[str], words: str = _HEDGE) -> list[tuple[str, str]]:
    """I numeri di ``part`` che le fonti danno sempre con lo stesso limite davanti, «up to 76%», e
    che qui non ne hanno nessuno; col limite."""
    part, said, lost = usual(part), [usual(text) for text in said], []
    for number in sorted(_figures(part)):
        exact = rf"(?<![\d.,-]){re.escape(number)}(?!\d|[.,]\d)"
        there = {(found[1] or "").casefold() for text in said
                 for found in re.finditer(rf"(?i)(?:\b({words})\s+)?{exact}", text)}
        if len(there) == 1 and "" not in there and not re.search(
                rf"(?i){_LIMITED}{exact}|{exact}{_LIMITED_AFTER}", part):
            lost.append((number, *there))
    return lost


def unlimited(marked: str, sources: Sources) -> list[Defect]:
    """Le frasi che di una fonte lasciano cadere uno di questi limiti: «76%» per «up to 76%». Si
    dice prima dei giudici, a cui poi lo dice ``hints``."""
    papers = {source.key: (n, source) for n, source in sources.items()}
    return [Defect(sentence=n, wording=True, said=(
        f"P{number} says «{word} {figure}»: keep «{word}», or say it in another way; without it, "
        "the claim says more than the paper does"))
        for n, sentence in enumerate(sentences(marked), start=1)
        for one in citations(sentence.text) if one.key in papers
        for number, source in [papers[one.key]]
        for figure, word in limits_lost(one.part, [
            source.said[sid].text for sid in one.sids if sid in source.said])]


def hedged(part: str, said: Sequence[str]) -> str:
    """``part`` con questi limiti al loro posto, e con gli «about» che in una frase si possono anche
    lasciar cadere: in una cella non costano niente."""
    for number, word in limits_lost(part, said, f"{_HEDGE}|{_ROUGHLY}"):
        part = re.sub(rf"(?<![\d.,-]){re.escape(number)}(?!\d|[.,]\d)", f"{word} {number}", part)
    return part


def _figures(text: str) -> set[str]:
    """I numeri che dicono qualcosa: una cifra sola è un conto («three steps»), se non è un «5%»."""
    return {number for number in numbers(text) if len(number) > 1} | set(
        _PERCENT.findall(usual(text)))


def measures(text: str) -> set[str]:
    """I numeri da dieci in su che una frase dà come misure: né gli anni né quelli di un nome."""
    return {number for number in numbers(_NAMED.sub(" ", text))
            if len(number) > 1 and not YEAR.fullmatch(number)}


def results(text: str) -> set[str]:
    """Di queste, quelle con un'unità o dei decimali: «47%», «3.5x», «0.96», non «100 prompts»."""
    return measures(text) & numbers(" ".join(
        found[0] for found in _RESULT.finditer(usual(text))))


def _specific(text: str, names: Sequence[str], titles: Iterable[str]) -> Iterator[str]:
    """Che cosa, in una frase senza fonti, ne vuole una. Un titolo corto può essere un argomento."""
    yield from sorted(_figures(_NAMED.sub(" ", text)))
    there = [name for name in names if re.search(
        rf"(?<![\w-]){re.escape(name)}(?![\w-])", text) and not _LEAD_IN.fullmatch(text)]
    # Chi ne nomina due li confronta, ovunque stiano nella frase.
    yield from (name for name in there if len(there) > 1 or _speaks_of(text, name))
    said, *entitled = (" ".join(re.findall(r"\w+", one)) for one in (text, *titles))
    yield from (f"«{title}»" for title in entitled if title.count(" ") > 2 and re.search(
        rf"\b{title}\b", said))
    if claimed := _CLAIMED.search(text):
        yield f"«{claimed[0]}»"


def keyed(said: str, sources: Sources) -> str:
    """Un difetto da salvare: la chiave invece di ``P3``, che in una ripresa può essere un altro."""
    return re.sub(r"\bP(\d+)\b", lambda found: f"[{sources[int(found[1])].key}]"
                  if int(found[1]) in sources else found[0], said)


def unkeyed(said: str, sources: Sources) -> str:
    """Il contrario, per il Writer."""
    number = {source.key: n for n, source in sources.items()}
    return re.sub(r"\[([^\[\]\s]+)\]", lambda found: f"P{number[found[1]]}"
                  if found[1] in number else found[0], said)


# ============================================================================
# Le correzioni
# ============================================================================

_CHANGED = re.compile(r"<w(\d+)>(.*?)</w\1>", re.DOTALL)
_ADDED = re.compile(r"<add after=\"?w(\d+)\"?>(.*?)</add>", re.DOTALL)
_TAGS = re.compile(r"</?w\d+>|</?add\b[^>]*>")
_GONE = "\0"  # al posto di una frase tolta, finché non si vede che cosa le resta attorno


def numbered(marked: str) -> str:
    """La bozza con ogni frase tra ``<w12>`` e ``</w12>``: si numera prima di cambiare le citazioni,
    che decidono dove finisce una frase."""
    return _edited(marked, {n: f"<w{n}>{sentence.text}</w{n}>"
                            for n, sentence in enumerate(sentences(marked), start=1)})


def corrected(marked: str, answer: str, sources: Sources, defects: Collection[Defect]) -> str:
    """La bozza con le frasi che il Writer ha rifatto, tolto o aggiunto. Vale solo per quelle con un
    difetto; si aggiunge solo se il difetto è di tutta la sezione. Delle altre, solo quelle nel
    capoverso di una respinta, che possono restare senza ciò a cui si legavano: ritoccate
    (``_retouched``) con tutte le loro frasi di fonte o, se non ne hanno, tolte.

    Al posto di una frase con una fonte ne va un'altra con una fonte: togliere solo la citazione a
    ciò che è stato respinto lo lascerebbe nel testo, e più nessuno lo leggerebbe. Una frase giusta
    che si legge male (``Defect.wording``) resta com'era, se quella nuova non va o non cita tutte le
    sue frasi di fonte: direbbe di meno. Una riga di tabella resta una riga; una nuova va in una
    tabella, e un testo nuovo non la spezza."""
    before = {n: sentence.text for n, sentence in enumerate(sentences(marked), start=1)}
    rejected = {defect.sentence for defect in defects if not defect.wording}
    wrong = rejected | {defect.sentence for defect in defects}
    near = around(marked, {n for n in rejected if n}) - wrong
    changed = {}
    for found in _CHANGED.finditer(answer):
        n, text = int(found[1]), mark(_TAGS.sub("", found[2]).strip(), sources)
        if n in wrong | near and n in before:
            bare = [k for k, one in enumerate(sentences(text), start=1) if not keys(one.text)
                    ] if keys(before[n]) or _left(before[n], sources) else []
            if n not in rejected and (
                    not text and (n in wrong or bool(keys(before[n]))) or bare
                    or not _backing(before[n]) <= _backing(text) or defects_of(text, sources)
                    or n in near and not _retouched(before[n], text)):
                continue
            text = without(text, bare)
            if text and text.startswith("|") != before[n].startswith("|"):
                continue
            row = _filled(text, before[n]) if text.startswith("|") else text
            if row != text and n not in rejected:
                continue
            changed[n] = f"\n\n{text}" if _HEADING.match(text) else row
    last = _last_rows(marked)
    rows: dict[int, list[str]] = defaultdict(list)
    texts: dict[int, list[str]] = defaultdict(list)
    for found in _ADDED.finditer(answer) if None in wrong else ():
        text = mark(_TAGS.sub("", found[2]).strip(), sources)
        place = min(int(found[1]), len(before))
        loose = {n: one.text for n, one in enumerate(sentences(text), start=1)
                 if one.header == "|"}  # righe senza la loro intestazione
        if loose and last:  # nella tabella che segue, o nell'ultima
            there = place if place in last else last[min(
                (n for n in last if n > place), default=max(last))]
            rows[there] += [row + " – |" * (before[there].count("|") - row.count("|"))
                            for row in loose.values()]
        if text := without(text, loose):
            texts[last.get(place, place)].append(text)
    return _edited(marked, changed, {n: "\n\n".join(filter(None, (
        "\n".join(rows[n]), *texts[n]))) for n in rows.keys() | texts.keys()})


def _filled(row: str, before: str) -> str:
    """Una riga rifatta con tante celle quante ne aveva: quelle che chi corregge lascia fuori sono
    vuote. Le altre, in ordine, stanno dov'erano quelle che somigliano loro di più: se no un
    risultato finirebbe sotto il nome di un'altra colonna."""
    new, old = ([cell.strip() for cell in one.strip()[1:-1].split("|")] for one in (row, before))
    if len(new) >= len(old):
        return row
    places = max(combinations(range(len(old)), len(new)), key=lambda some: sum(
        SequenceMatcher(None, one, old[n], autojunk=False).ratio() for one, n in zip(new, some)))
    cells = dict(zip(places, new))
    return f"| {' | '.join(cells.get(n, '–') for n in range(len(old)))} |"


def around(marked: str, wanted: Collection[int]) -> set[int]:
    """Le altre frasi dei capoversi di queste. Una riga di tabella sta da sola."""
    found = list(enumerate(sentences(marked), start=1))
    theirs = [block for block in _blocks(marked) if not block.header and any(
        n in wanted and block.start <= one.start < block.end for n, one in found)]
    return {n for n, one in found if n not in wanted
            and any(block.start <= one.start < block.end for block in theirs)}


def _retouched(before: str, after: str) -> bool:
    """Se è ancora la stessa frase: metà delle parole, nello stesso ordine; o non c'è più."""
    old, new = plain(before).casefold().split(), plain(after).casefold().split()
    same = sum(block.size for block in SequenceMatcher(None, old, new).get_matching_blocks())
    return not new or 2 * same >= max(len(old), len(new))


def _backing(marked: str) -> set[tuple[BibKey, Sid]]:
    """Le frasi di fonte che un testo cita."""
    return {(key, sid) for found in _MARK.finditer(marked) for key, sids in _read(found[1])
            for sid in sids}


def _last_rows(marked: str) -> dict[int, int]:
    """Di ogni riga di tabella (il numero della sua frase), l'ultima della stessa tabella."""
    found, last = sentences(marked), dict[int, int]()
    for n in range(len(found), 0, -1):
        if found[n - 1].header:
            goes_on = n + 1 in last and marked[found[n - 1].end:found[n].start].count("\n") == 1
            last[n] = last[n + 1] if goes_on else n
    return last


def without(marked: str, unwanted: Iterable[int]) -> str:
    """La bozza senza queste frasi: intere, non solo le loro chiavi."""
    return _edited(marked, dict.fromkeys(unwanted, ""))


def _edited(text: str, changed: Mapping[int, str], added: Mapping[int, str] = {}) -> str:
    """Il testo con altre frasi al posto di quelle con lo stesso numero (nessuna, se il testo nuovo
    è vuoto), e con quelle da aggiungere dopo: a una riga di tabella altre righe e, se è l'ultima,
    il testo che segue la tabella."""
    edits = [(0, 0, f"{added[0]}\n\n")] if 0 in added else []
    for n, (start, end, sentence, _, _) in enumerate(sentences(text), start=1):
        if n in changed:
            if sentence.startswith("|") and not changed[n]:  # una riga vuota spezza la tabella
                end = re.compile(r"[ \t]*\n?").match(text, end).end()
            edits.append((start, end, changed[n] or _GONE))
        if n in added:
            if sentence.startswith("|"):
                rows = added[n].startswith("|") and not _is_header(added[n].split("\n"), 0)
                new = added[n] if rows else f"\n{added[n]}"
                edits.append((end, end, f"\n{new}" if changed.get(n, True) else f"{new}\n"))
            elif re.search(r"(?m)\n\s*\n|^\s*(?:#|\||[-*] |\d+\. )", added[n]):
                close = re.compile(r"\n[ \t]*\n|\Z").search(text, end)
                edits.append((close.start(), close.start(), f"\n\n{added[n]}"))
            else:
                edits.append((end, end, f" {added[n]}"))
    parts, at = [], 0
    for start, end, new in sorted(edits, key=lambda edit: edit[:2]):
        parts += [text[at:start], new]
        at = end
    text = "".join([*parts, text[at:]])
    if all(changed.values()):
        return text
    # Se apriva il capoverso, anche lo spazio che la seguiva.
    return _tidy(re.sub(rf"(?m)^(?:{_GONE}[ \t]*)+|{_GONE}", "", text))


def _tidy(text: str) -> str:
    """Senza ciò che resta attorno a una frase tolta: spazi, voci vuote, titoli e tabelle di
    niente."""
    text = re.sub(r"(?<=\S)[ \t]{2,}(?=\S)", " ", text)
    lines = text.split("\n")
    kept: list[str] = []
    below = 0  # il livello del titolo che segue subito, 0 se segue del testo
    emptied = False  # qui sotto c'era una voce d'elenco
    for n, line in reversed(list(enumerate(lines))):
        line = line.rstrip()
        if _BULLET.fullmatch(f"{line} "):
            emptied = True
            continue
        if _is_header(lines, n) and (n + 2 == len(lines) or not lines[n + 2].lstrip().startswith(
                "|")):
            kept.pop()
            continue
        if line:
            if emptied and line.endswith(":") and not _BULLET.match(next(filter(None, reversed(
                    kept)), "")):
                line = f"{line[:-1]}."
            emptied = False
        if heading := re.match(r"\s{0,3}(#{1,6})\s", line):
            level = len(heading[1])
            if below and level >= below or not any(kept):
                continue
            below = level
        elif line:
            below = 0
        kept.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(reversed(kept))).strip()
