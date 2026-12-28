"""``paperhunter corpus snowball``: le opere che il corpus cita e non ha, da rivedere una per una.

Solo una proposta: niente entra nel catalogo e niente si scarica. In ordine: quanti lavori del
corpus la citano (due PDF dello stesso lavoro valgono uno), in quante frasi, ``work_id``. L'età di
un'opera non conta: un filtro sulla data aveva tenuto fuori proprio le più citate.

Resta fuori dalla lista, col motivo:

- chi è già nel corpus sotto un documento non riconosciuto o mai ingerito;
- chi risponde a una domanda che non è del survey: il corpus cita anche i metodi e gli strumenti che
  usa. Lo dice lo stesso modello che sceglie i paper di ``search``, da titolo e abstract.

``include`` riporta dentro un'opera qualunque sia il motivo che l'ha esclusa, senza togliere posti
alle altre. Open access vuol dire che c'è il preprint su arXiv, l'unico posto da cui poi si scarica.

Di ciò che ``resolve`` non ha riconosciuto non si può dire che opera è: si elenca a parte, col
titolo com'è scritto nelle bibliografie.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import PurePosixPath
from typing import Optional

from paperhunter.catalog.acquisition import acquisitions
from paperhunter.catalog.citations import cited_by
from paperhunter.catalog.store import Catalog
from paperhunter.errors import ConfigError, InfraError
from paperhunter.expansion.proposals import (
    NO,
    UNKNOWN,
    YES,
    Access,
    Entry,
    Kind,
    Proposals,
    before,
)
from paperhunter.llm.client import OpenRouterChat
from paperhunter.models import REASONS_RETRY, ReasonCode, ResolutionLevel, WorkId
from paperhunter.resolve.identity import versions
from paperhunter.resolve.records import Record, SourceError, identifier, title_form
from paperhunter.resolve.rules import BY_ARXIV, BY_DOI, Work
from paperhunter.resolve.sources.arxiv import Arxiv
from paperhunter.resolve.versions import names_of, same_work
from paperhunter.search.screening import Text, verdicts

KIND = Kind(
    name="snowball", title="Opere citate dal corpus e che gli mancano",
    criteria="In ordine di lavori del corpus che le citano, poi di frasi. Fuori quelle che, da "
             "titolo e abstract, rispondono a una domanda che non è del survey.",
    include="corpus snowball --out <un'altra cartella> --include <identificatore>")

_GIVE_UP = 3  # guasti di arXiv di fila prima di fermare tutto
_AT_ONCE = 40  # opere giudicate insieme, dalle più citate, finché la lista non è piena
_EXACT = ResolutionLevel.ESATTO.value
_OUT = {"adjacent": "vicina al tema, ma risponde a un'altra domanda", "off": "fuori tema"}


@dataclass
class _Candidate:
    """Un'opera citata che manca al corpus, e che cosa se ne sa."""

    work_id: WorkId
    versions: Work
    carriers: tuple[WorkId, ...]
    sentences: int
    explicit: bool  # chiesta da chi cura il corpus
    out: Optional[str] = None  # perché resta fuori
    about: str = ""  # che cosa c'entra col tema, secondo il modello
    access: Optional[Access] = None

    @property
    def abstract(self) -> Optional[str]:
        return next((one.abstract for one in self.versions if one.abstract),
                    self.access and self.access.abstract)

    def entry(self, reason: str) -> Entry:
        return Entry(self.work_id, self.versions, self.carriers, self.sentences, reason,
                     self.access)


def propose(catalog: Catalog, arxiv: Arxiv, llm: OpenRouterChat, *, top: int,
            include: Collection[str] = ()) -> Proposals:
    """Le prime ``top`` opere da aggiungere, più quelle di ``include`` (identificatori o chiavi)."""
    inside = {row["work_id"] for row in catalog._query(
        "SELECT work_id FROM documents WHERE status <> 'excluded'")}
    cited = {work_id: by for work_id, by in cited_by(catalog).items() if work_id not in inside}
    chosen = set()
    for name in include:
        work_id = catalog.work_for_key(name) or catalog.resolve_alias(name)
        if work_id not in cited:
            raise ConfigError(f"{name}: non è un'opera citata dal corpus e che gli manca")
        chosen.add(work_id)
    present, removed, shelf = _Corpus(catalog), _removed(catalog), _Shelf(arxiv)
    decided = before(catalog, KIND)
    retry = ", ".join(f"'{reason.value}'" for reason in sorted(REASONS_RETRY))
    found = Proposals(
        KIND, "bibliografie del corpus", references=_count(catalog),
        unresolved=_count(catalog, f"AND (r.log_id IS NULL OR l.reason IN ({retry}))"))
    ranked = sorted(cited, key=lambda work_id: (
        -len(cited[work_id][0]), -cited[work_id][1], work_id))
    rest = iter(ranked)
    seats, fewest = top, 1  # posti ancora liberi; da quanti lavori è citata l'ultima della lista
    preprints: dict[str, WorkId] = {}

    def look(one: _Candidate) -> None:
        """Il suo preprint, che può dire che il corpus ce l'ha già."""
        one.access = shelf.find(one.versions)
        if one.access.arxiv_id and not one.out:
            one.out = present.where([f"arxiv:{one.access.arxiv_id}"])

    while names := (list(islice(rest, _AT_ONCE)) if seats
                    else [work_id for work_id in rest if work_id in chosen]):
        batch = [_Candidate(work_id, versions(catalog, work_id), *cited[work_id],
                            explicit=work_id in chosen) for work_id in names]
        for one in batch:
            one.out = decided.get(one.work_id) or present.where(
                names_of(one.versions), one.versions)
            if one.explicit or not one.out and not one.abstract:  # un titolo da solo dice poco
                look(one)
        _judge([one for one in batch if not one.explicit and not one.out], llm)
        for one in batch:
            if not one.explicit and not seats:
                continue
            if not one.out and not one.access:
                look(one)
            if one.out and not one.explicit:
                found.outside.append(one.entry(one.out))
                continue
            notes = [f"citata da {len(one.carriers)} lavori del corpus in {one.sentences} frasi"]
            notes += [one.about] if one.about else []
            if one.explicit:
                notes.append("scelta esplicita" + (f" ({one.out})" if one.out else ""))
            else:
                seats, fewest = seats - 1, len(one.carriers)
            notes += ["un suo PDF è stato tolto dal corpus"] if one.work_id in removed else []
            if one.access.arxiv_id:
                other = preprints.setdefault(one.access.arxiv_id, one.work_id)
                notes += [f"stesso preprint di {other}"] if other != one.work_id else []
            found.listed.append(one.entry("; ".join(notes)))
    found.beyond = len(ranked) - len(found.listed) - len(found.outside)
    found.unrecognized = _unrecognized(catalog, fewest)
    return found


def _judge(candidates: Sequence[_Candidate], llm: OpenRouterChat) -> None:
    """Chi parla del tema, e chi resta fuori col motivo."""
    given = verdicts([Text(one.versions[0].title, one.abstract) for one in candidates], llm)
    for n, one in enumerate(candidates):
        if n not in given:
            one.out = "il modello non ha dato un giudizio"
        elif given[n].relevance in _OUT:
            one.out = f"{_OUT[given[n].relevance]}: {given[n].reason}"
        else:
            one.about = given[n].reason


# ============================================================================
# Dal catalogo
# ============================================================================

def _count(catalog: Catalog, which: str = "") -> int:
    return catalog._query(
        "SELECT count(*) FROM refs r JOIN documents d USING (doc_id) "
        "LEFT JOIN resolution_log l ON l.log_id = r.log_id "
        f"WHERE r.kind = 'paper' AND d.status <> 'excluded' {which}")[0][0]


def _removed(catalog: Catalog) -> set[WorkId]:
    return {row["work_id"] for row in catalog._query(
        "SELECT work_id FROM documents WHERE status = 'excluded'")}


def _unrecognized(catalog: Catalog, at_least: int) -> list[tuple[str, int, str]]:
    """Titolo, lavori citanti ed esito delle voci che ``resolve`` ha provato senza riconoscerle."""
    titles: dict[str, str] = {}
    carriers: dict[str, set[WorkId]] = defaultdict(set)
    reasons: dict[str, set[str]] = defaultdict(set)
    for row in catalog._query(
        "SELECT r.title, d.work_id, l.reason FROM refs r JOIN documents d USING (doc_id) "
        "JOIN resolution_log l ON l.log_id = r.log_id WHERE r.kind = 'paper' "
        "AND r.work_id IS NULL AND d.status <> 'excluded' ORDER BY r.doc_id, r.position"
    ):
        form = title_form(row["title"] or "") or row["title"]
        if form and ReasonCode(row["reason"]) not in REASONS_RETRY:
            titles.setdefault(form, row["title"])
            carriers[form].add(row["work_id"])
            reasons[form].add(row["reason"])
    found = [(titles[form], len(carriers[form]), ", ".join(sorted(reasons[form])))
             for form in titles if len(carriers[form]) >= at_least]
    return sorted(found, key=lambda item: (-item[1], item[0]))


class _Corpus:
    """Ciò che il corpus ha già. Di un documento non riconosciuto valgono il titolo e gli
    identificatori che lo accompagnano: della ricerca che l'ha trovato, del nome del file, del
    lavoro che ``resolve`` ha trovato dal suo identificatore ma non ha confermato dal titolo."""

    def __init__(self, catalog: Catalog) -> None:
        self._catalog = catalog
        self._names: dict[str, str] = {}
        self._titles: dict[str, str] = {}
        self._known: dict[str, list[Work]] = defaultdict(list)  # i riconosciuti, per titolo
        found = acquisitions(catalog)
        for row in catalog._query(
            "SELECT d.doc_id, d.status, d.work_id, w.title, w.level FROM documents d "
            "JOIN works w USING (work_id) WHERE d.status <> 'excluded' ORDER BY d.doc_id"
        ):
            if row["level"] == _EXACT:
                records = versions(catalog, row["work_id"])
                for form in {title_form(version.title) for version in records}:
                    self._known[form].append(records)
                continue
            record = found[row["doc_id"]].record
            for name in (identifier("arxiv", record.get("arxiv_id")),
                         identifier("doi", record.get("doi")), *self._hints(row["doc_id"])):
                if name:
                    self._names.setdefault(name, row["status"])
            for title in (row["title"], record.get("title")):
                if form := title_form(title or ""):
                    self._titles.setdefault(form, row["status"])

    def _hints(self, doc_id: str) -> list[Optional[str]]:
        files = self._catalog._query("SELECT path FROM document_files WHERE doc_id = ?", (doc_id,))
        names = [identifier("arxiv", PurePosixPath(row["path"]).stem) for row in files]
        for row in self._catalog._query(
            "SELECT rule, detail FROM resolution_log WHERE doc_id = ? ORDER BY log_id DESC LIMIT 1",
            (doc_id,)
        ):
            if row["rule"] in (BY_ARXIV, BY_DOI):
                names += json.loads(row["detail"]).get("candidates", [])
        return names

    def where(self, names: Collection[str], work: Work = ()) -> Optional[str]:
        """Perché l'opera è già nel corpus, None se non c'è."""
        forms = [title_form(version.title) for version in work]
        status = next((self._names[name] for name in names if name in self._names), None) or next(
            (self._titles[form] for form in forms if form in self._titles), None)
        if status:
            return f"già nel corpus, in un documento non riconosciuto ({status})"
        owners = [self._catalog.resolve_alias(name) for name in names]
        if any(work_id and self._catalog.get_work(work_id).in_corpus for work_id in owners) or any(
                same_work(version, other) for form in forms for known in self._known.get(form, ())
                for version in work for other in known):
            return "già nel corpus, con un'altra identità"
        return None


# ============================================================================
# arXiv
# ============================================================================

class _Shelf:
    """Dove si cerca il preprint di un'opera. ``resolve`` ha già letto quelli delle opere di cui
    conosce l'id; delle altre si cerca il titolo, una alla volta."""

    def __init__(self, arxiv: Arxiv) -> None:
        self._arxiv = arxiv
        self._failures = 0  # di fila

    def find(self, work: Work) -> Access:
        known = next((record.arxiv_id for record in work if record.arxiv_id), None)
        abstract = next((record.abstract for record in work if record.abstract), None)
        if known and abstract:
            return Access(YES, f"arXiv:{known}", known, abstract)
        try:
            record = self._ask(work, known)
        except SourceError as exc:
            self._failures += 1
            if self._failures >= _GIVE_UP:
                raise InfraError(f"arXiv non risponde: {exc}. Rilanciando il comando ciò che ha "
                                 "già risposto non si richiede; i giudizi, pochi centesimi, "
                                 "sì") from exc
            reason = f"arXiv non risponde: {exc.reason.value}"
            return Access(YES if known else UNKNOWN, f"arXiv:{known} ({reason})" if known
                          else reason, known, abstract)
        self._failures = 0
        if record is None:
            return Access(YES, f"arXiv:{known}", known, abstract) if known else Access(
                NO, "non è su arXiv", abstract=abstract)
        return Access(YES, f"arXiv:{record.key}" + ("" if known else ", trovato dal titolo"),
                      record.key, record.abstract or abstract)

    def _ask(self, work: Work, known: Optional[str]) -> Optional[Record]:
        if known:
            return self._arxiv.by_ids([known]).get(known)
        return next((record for record in self._arxiv.by_title(work[0].title)
                     if any(same_work(record, version) for version in work)), None)

