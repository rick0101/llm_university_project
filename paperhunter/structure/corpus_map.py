"""``paperhunter map``: quali paper il survey deve coprire, e come si raggruppano.

Entrano i lavori del corpus che si possono citare e che la loro scheda dice in tema. Si raggruppano
per significato di titolo, contributi e metodo; chi ha pochi vicini si segnala, perché un outline
fatto solo coi gruppi lo perderebbe. Dallo stesso ingresso esce sempre la stessa mappa.

Se un paper è in tema lo dice un modello: i fuori tema e gli isolati vanno in ``scope_review.csv``,
da rivedere a mano. Una decisione scritta lì vale più della scheda, e resta.
"""

from __future__ import annotations

import csv
import hashlib
import io
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score

from paperhunter import corpora
from paperhunter.cards import builder
from paperhunter.catalog import citations, documents
from paperhunter.catalog.acquisition import decided as listed
from paperhunter.catalog.store import Catalog
from paperhunter.config import settings
from paperhunter.errors import DataError, InfraError, PaperHunterError
from paperhunter.expansion import proposals
from paperhunter.indexing.embedder import Embedder
from paperhunter.models import (
    Card,
    ContributionType,
    CorpusGroup,
    CorpusMap,
    MappedWork,
    WorkId,
)
from paperhunter.utils.files import write_atomic

MAP_NAME, REVIEW_NAME = "corpus_map.json", "scope_review.csv"
RULES = 3  # da alzare quando cambia il modo di fare la mappa

_PER_GROUP = 10  # paper in un gruppo, circa
_GROUPS = (20, 45)
_SMALLEST = 3  # un gruppo più piccolo si scioglie
_NEIGHBORS = 5
_ISOLATED_PERCENT = 10
_CENTRAL = 3  # per gruppo
_FOUNDATIONAL = 0.05  # dei lavori del corpus
_TERMS = 10
_SUBSAMPLES, _SUBSAMPLE = 20, 0.9
_COLUMNS = ("decision", "title", "year", "scope", "reason", "isolated", "work_id")
_SURVEYS, _SURVEYS_SHARE = 15, 3  # nella sezione a parte: al più tante, e un paper su tre
_ONLY_A_SURVEY = frozenset({ContributionType.SURVEY, ContributionType.POSITION})


class Corpus(NamedTuple):
    """Ciò che si sa del corpus prima di raggruppare."""

    cards: list[Card]  # di chi entra, per ``work_id``
    off_scope: list[Card]
    left_out: dict[WorkId, str]
    cited_by: dict[WorkId, int]


def read(catalog: Catalog, decided: Mapping[WorkId, Mapping[str, str]]) -> Corpus:
    """Chi entra nella mappa e chi no. ``decided``: le decisioni dell'utente (``decisions``)."""
    plan = builder.plan(catalog)
    card_of = {card.identity.work_id: card for card in plan.good}
    status: dict[WorkId, set[str]] = defaultdict(set)
    related = {work_id for work_id, decision in listed(catalog, proposals.RELATED.name).items()
               if decision == "relevant"}
    for doc_id, one in documents.statuses(catalog).items():
        if work_id := catalog.work_for_doc(doc_id):  # non i documenti tolti dal corpus
            status[work_id].add(one)
            if catalog.category_of(doc_id) == proposals.RELATED.category:
                related.add(work_id)
    found = Corpus([], [], {}, {})
    for work_id in sorted(status):
        card, said = card_of.get(work_id), decided.get(work_id)
        if "done" not in status[work_id]:
            found.left_out[work_id] = "not_ingested"
        elif not catalog.get_work(work_id).citable:
            found.left_out[work_id] = "not_citable"
        elif card is None:
            found.left_out[work_id] = "no_card"
        elif work_id in related:
            found.left_out[work_id] = "related_survey"
        elif said["decision"] == "relevant" if said else card.scope.value != "off_scope":
            found.cards.append(card)
        else:
            found.left_out[work_id] = "off_scope"
            found.off_scope.append(card)
    cited = citations.cited_by(catalog)
    for card in found.cards:
        work_id = card.identity.work_id
        carriers, _ = cited.get(work_id, ((), 0))
        found.cited_by[work_id] = len(set(carriers) - {work_id})
    return found


def _only_a_review(card: Card) -> bool:
    """Una rassegna sul tema che di suo non porta altro, nemmeno un risultato: una meta-analisi, o
    chi conta che cosa dicono gli studi, ne ha."""
    return (card.scope.value == "core" and not card.own_results
            and ContributionType.SURVEY in card.contribution_types
            and _ONLY_A_SURVEY.issuperset(card.contribution_types))


def _surveys_apart(corpus: Corpus, vectors: np.ndarray) -> tuple[Corpus, np.ndarray]:
    """Il corpus senza le rassegne sul tema, e i vettori di chi resta: una sezione loro dice che
    cosa coprono già, e il corpo si regge su chi ha fatto il lavoro. Nel corpo restano anche quelle
    che somigliano meno agli altri paper, perché dicono ciò che gli altri non dicono, e se sono
    troppe le meno citate."""
    room = min(_SURVEYS - sum(why == "related_survey" for why in corpus.left_out.values()),
               len(corpus.cards) // _SURVEYS_SHARE)
    reviews = sorted(
        (card.identity for card, isolated in zip(corpus.cards, _isolated(vectors))
         if _only_a_review(card) and not isolated),
        key=lambda one: (-corpus.cited_by[one.work_id], -(one.year or 0), one.work_id))
    apart = {one.work_id for one in reviews[:max(room, 0)]}
    kept = [n for n, card in enumerate(corpus.cards) if card.identity.work_id not in apart]
    return corpus._replace(
        cards=[corpus.cards[n] for n in kept],
        left_out=corpus.left_out | dict.fromkeys(apart, "related_survey")), vectors[kept]


def unlike(found: CorpusMap, cards: Iterable[Card]) -> set[WorkId]:
    """I paper che parlano del tema e che somigliano meno agli altri. Sono i più facili da lasciare
    da parte: che cosa portino si legge apposta (``differences``)."""
    return {work_id for card in cards if card.scope.value == "core"
            and (work := found.works.get(work_id := card.identity.work_id)) and work.isolated}


def text_of(card: Card) -> str:
    """Il paper com'è dato al modello dei vettori."""
    return "\n".join([card.identity.title, *(part.text for part in card.own_contributions),
                      card.method])


def sha_of(card: Card) -> str:
    return hashlib.sha256(text_of(card).encode("utf-8", "surrogatepass")).hexdigest()


def vectors_of(cards: Sequence[Card], embedder: Embedder) -> np.ndarray:
    """I vettori di questi paper, nell'ordine: si pagano solo quelli che mancano."""
    shas = [sha_of(card) for card in cards]
    embedder.pay({sha: text_of(card) for sha, card in zip(shas, cards)},
                 {sha: f"paper {card.identity.work_id}" for sha, card in zip(shas, cards)})
    return embedder.vectors(shas)


# ============================================================================
# La mappa
# ============================================================================

def build(corpus: Corpus, vectors: np.ndarray, model: str) -> CorpusMap:
    """La mappa di ``corpus.cards``, meno le rassegne che hanno una sezione loro. ``vectors``: i
    vettori di tutti, di lunghezza uno."""
    input_sha = _input_sha(corpus, model, vectors.shape[1])
    corpus, vectors = _surveys_apart(corpus, vectors)
    ids = [card.identity.work_id for card in corpus.cards]
    labels = _groups(vectors, _how_many(len(ids)))
    centers = _centers(vectors, labels)
    closeness = vectors @ centers.T
    own = closeness[np.arange(len(ids)), labels]
    others = closeness.copy()
    others[np.arange(len(ids)), labels] = -np.inf
    members = {label: sorted(np.flatnonzero(labels == label), key=lambda n: (-own[n], ids[n]))
               for label in range(len(centers))}
    order = sorted(members, key=lambda label: (-len(members[label]), ids[members[label][0]]))
    names = {label: f"g{number:02}" for number, label in enumerate(order, start=1)}
    terms = _terms(corpus.cards, labels)
    isolated = _isolated(vectors)
    central = {n for label in order for n in members[label][:_CENTRAL]}
    threshold = max(2, _FOUNDATIONAL * (len(ids) + len(corpus.left_out)))

    def role(n: int) -> str:
        types = corpus.cards[n].contribution_types
        return ("foundational" if corpus.cited_by[ids[n]] >= threshold
                else "benchmark" if ContributionType.BENCHMARK_DATASET in types
                else "outlier" if isolated[n] else "central" if n in central else "member")

    return CorpusMap(
        input_sha=input_sha,
        left_out=dict(sorted(corpus.left_out.items())),
        groups={names[label]: CorpusGroup(works=[ids[n] for n in members[label]],
                                          terms=terms[label]) for label in order},
        works={work_id: MappedWork(
            group=names[labels[n]], centrality=round(float(own[n]), 3), role=role(n),
            next_group=names[int(others[n].argmax())] if len(centers) > 1 else None,
            isolated=isolated[n], cited_by=corpus.cited_by[work_id])
            for n, work_id in enumerate(ids)},
        stability=_stability(vectors, labels))


def _input_sha(corpus: Corpus, model: str, dimension: int) -> str:
    seen = [str(RULES), model, str(dimension)]
    for card in corpus.cards:
        work_id = card.identity.work_id
        types = " ".join(kind.value for kind in card.contribution_types)
        seen += [work_id, sha_of(card), types, str(corpus.cited_by[work_id])]
        if _only_a_review(card):
            seen.append(f"review {card.identity.year}")
    seen += [f"{work_id} {why}" for work_id, why in sorted(corpus.left_out.items())]
    return hashlib.sha256("\n".join(seen).encode()).hexdigest()


def _how_many(papers: int) -> int:
    fewest, most = _GROUPS
    return max(1, min(max(fewest, round(papers / _PER_GROUP)), most, papers // _SMALLEST))


def _groups(vectors: np.ndarray, wanted: int) -> np.ndarray:
    """Il gruppo di ogni paper, da 0. I gruppi troppo piccoli si sciolgono nel più vicino, quindi
    possono essere meno di ``wanted``."""
    if wanted == 1:
        return np.zeros(len(vectors), dtype=int)
    labels = AgglomerativeClustering(wanted, linkage="ward").fit_predict(vectors)
    sizes = np.bincount(labels)
    kept = np.flatnonzero(sizes >= _SMALLEST)
    centers = np.stack([_center(vectors[labels == label]) for label in kept])
    moved = (vectors @ centers.T).argmax(axis=1)
    place = np.isin(labels, kept)
    return np.where(place, np.searchsorted(kept, labels), moved)


def _centers(vectors: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return np.stack([_center(vectors[labels == label]) for label in range(labels.max() + 1)])


def _center(vectors: np.ndarray) -> np.ndarray:
    mean = vectors.mean(axis=0)
    return mean / (np.linalg.norm(mean) or 1)


def _isolated(vectors: np.ndarray) -> list[bool]:
    """Il decimo dei paper meno simili ai loro cinque vicini."""
    if len(vectors) <= _NEIGHBORS:
        return [False] * len(vectors)
    likeness = vectors @ vectors.T
    np.fill_diagonal(likeness, -np.inf)
    nearest = np.sort(likeness, axis=1)[:, -_NEIGHBORS:].mean(axis=1)
    return (nearest <= np.percentile(nearest, _ISOLATED_PERCENT)).tolist()


def _terms(cards: Sequence[Card], labels: np.ndarray) -> list[list[str]]:
    """Le parole più frequenti in un gruppo che negli altri (c-TF-IDF), su titoli e contributi."""
    counter = CountVectorizer(stop_words="english", ngram_range=(1, 2),
                              token_pattern=r"(?u)\b[^\W\d][\w-]+\b")
    each = counter.fit_transform(" ".join([card.identity.title, *(
        part.text for part in card.own_contributions)]) for card in cards)
    counts = np.stack([np.asarray(each[labels == group].sum(axis=0)).ravel()
                       for group in range(labels.max() + 1)])
    words = counts.sum(axis=1)
    weight = counts / np.maximum(words, 1)[:, None] * np.log(
        1 + words.mean() / counts.sum(axis=0))
    names = counter.get_feature_names_out()
    return [[str(names[n]) for n in np.lexsort((names, -row))[:_TERMS] if row[n] > 0]
            for row in weight]


def _stability(vectors: np.ndarray, labels: np.ndarray) -> float | None:
    """Quanto si somigliano i gruppi fatti con nove paper su dieci (1: gli stessi)."""
    if labels.max() < 1:
        return None
    chance = np.random.default_rng(0)
    scores = []
    for _ in range(_SUBSAMPLES):
        some = np.sort(chance.choice(len(vectors), int(len(vectors) * _SUBSAMPLE), replace=False))
        scores.append(adjusted_rand_score(
            labels[some], _groups(vectors[some], _how_many(len(vectors)))))
    return round(float(np.mean(scores)), 3)


# ============================================================================
# I file
# ============================================================================

def decisions(catalog: Catalog, folder: Path) -> dict[WorkId, dict[str, str]]:
    """Le righe di ``scope_review.csv`` con una decisione, per opera com'è chiamata adesso.

    Raises:
        DataError: il file non si legge, o di un'opera dice sia sì sia no.
    """
    path = folder / REVIEW_NAME
    if not path.exists():
        return {}
    found: dict[WorkId, dict[str, str]] = {}
    for row in proposals.rows_of(path, ("decision", "work_id")):
        if row["decision"] != "pending":
            work_id = catalog.resolve_alias(row["work_id"]) or row["work_id"]
            if found.setdefault(work_id, row)["decision"] != row["decision"]:
                raise DataError(f"{path}: {found[work_id]['work_id']} e {row['work_id']} sono la "
                                "stessa opera, con decisioni diverse")
    return found


def saved(folder: Path) -> CorpusMap:
    """La mappa dell'ultimo ``paperhunter map``.

    Raises:
        InfraError: non c'è.
        DataError: non si legge.
    """
    path = folder / MAP_NAME
    try:
        return CorpusMap.from_json(path.read_bytes())
    except FileNotFoundError as exc:
        raise InfraError("manca la mappa del corpus: esegui prima "
                         f"'{corpora.command('map')}'") from exc
    except (OSError, ValueError) as exc:
        raise DataError(f"{path}: mappa illeggibile ({exc}); rilancia "
                        f"'{corpora.command('map')}'") from exc


def current(catalog: Catalog, folder: Path) -> CorpusMap:
    """La mappa salvata, se è quella che ``paperhunter map`` farebbe adesso.

    Raises:
        InfraError: non c'è, o è di prima.
    """
    found = saved(folder)
    if found.input_sha != _input_sha(read(catalog, decisions(catalog, folder)),
                                     settings.embedding.model,
                                     settings.qdrant.embedding_dimension):
        raise InfraError("la mappa del corpus è di prima (schede, decisioni o citazioni sono "
                         f"cambiate): rilancia '{corpora.command('map')}', che paga solo i paper "
                         "nuovi")
    return found


def check_unchanged(catalog: Catalog, folder: Path,
                    decided: Mapping[WorkId, Mapping[str, str]]) -> None:
    """La lista si riscrive: una decisione arrivata mentre si faceva la mappa andrebbe persa."""
    if decisions(catalog, folder) != decided:
        raise PaperHunterError(f"{folder / REVIEW_NAME} è cambiato mentre si faceva la mappa: "
                               f"rilancia '{corpora.command('map')}', che non ripaga niente")


def save(found: Optional[CorpusMap], corpus: Corpus, decided: Mapping[WorkId, Mapping[str, str]],
         folder: Path) -> None:
    """La mappa, se c'è, e la lista da rivedere: i fuori tema, gli isolati e chi ha già una
    decisione, anche se adesso non ha una scheda."""
    rows = {work_id: {name: row.get(name) for name in _COLUMNS} for work_id, row in decided.items()}
    for card in [*corpus.off_scope, *corpus.cards]:
        work_id = card.identity.work_id
        isolated = bool(found and work_id in found.works and found.works[work_id].isolated)
        if isolated or card.scope.value == "off_scope" or work_id in decided:
            rows[work_id] = {
                "decision": rows.get(work_id, {}).get("decision"),
                "title": " ".join(card.identity.title.split()), "year": card.identity.year,
                "scope": card.scope.value, "reason": " ".join(card.scope.reason.split()),
                "isolated": proposals.YES if isolated else proposals.NO, "work_id": work_id}
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, _COLUMNS, lineterminator="\n")
    writer.writeheader()
    said = {"relevant": proposals.YES, "not_relevant": proposals.NO}
    for _, row in sorted(rows.items()):
        writer.writerow(row | {"decision": said.get(row["decision"])})
    # Con la firma: senza, un foglio di calcolo legge «sì» in un'altra codifica.
    write_atomic(folder / REVIEW_NAME, buffer.getvalue().encode("utf-8-sig"))
    if found:
        write_atomic(folder / MAP_NAME, found.to_json().encode("utf-8"))


def summary(found: CorpusMap, decided: Mapping[WorkId, Mapping[str, str]]) -> list[str]:
    """La mappa in numeri."""
    sizes = [len(group.works) for group in found.groups.values()]
    roles = Counter(work.role for work in found.works.values())
    why = {"not_ingested": "non finiti dall'ingest", "not_citable": "non citabili",
           "no_card": "senza una scheda valida", "off_scope": "fuori tema",
           "related_survey": "rassegne sul tema, in una sezione loro"}
    out = Counter(found.left_out.values())
    idle = sum(not (work_id in found.works or found.left_out.get(work_id) == "off_scope")
               for work_id in decided)
    return [
        f"Paper da coprire: {len(found.works)} in {len(sizes)} gruppi (da {min(sizes)} a "
        f"{max(sizes)}); isolati: {sum(work.isolated for work in found.works.values())}",
        "Ruoli: " + ", ".join(f"{role} {n}" for role, n in sorted(roles.items())),
        f"Stabilità dei gruppi: {found.stability} (1: sempre gli stessi; paper a caso: circa 0,3)",
        "Fuori dalla mappa: " + (", ".join(
            f"{out[name]} {label}" for name, label in why.items() if out[name]) or "nessuno"),
        *([f"Decisioni senza effetto, perché l'opera è fuori per un altro motivo o non è nel "
           f"corpus: {idle}"] if idle else [])]
