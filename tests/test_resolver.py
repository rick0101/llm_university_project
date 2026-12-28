"""Regole, versioni, scrittura nel catalogo e comando ``resolve``.

I lavori sono inventati; le forme (nomi persi, numeri nel titolo, id sbagliati) sono quelle che si
vedono nelle bibliografie vere. Nessuna rete: le fonti sono elenchi di record.
"""

from __future__ import annotations

import json
import random
import re
from contextlib import closing
from dataclasses import replace
from difflib import SequenceMatcher
from pathlib import Path

import pymupdf
import pytest

import paperhunter.config as cfg
from paperhunter.catalog import Catalog, documents
from paperhunter.catalog.acquisition import Acquisition, remove
from paperhunter.catalog.bib_file import load_master_bib
from paperhunter.catalog.bibtex import canonicalize, parse_entry
from paperhunter.catalog.keys import doc_id_of
from paperhunter.errors import CatalogError, InfraError
from paperhunter.ingestion import passages
from paperhunter.models import ReasonCode, ResolutionLevel, doc_work_id
from paperhunter.postprocessing.latex_exporter import (
    CitationIntegrityError,
    validate_citation_integrity,
)
from paperhunter.resolve import identity, opening, rules
from paperhunter.resolve import run as resolution
from paperhunter.resolve.records import Record, SourceError, title_form
from paperhunter.resolve.resolver import Resolver
from paperhunter.resolve.rules import Query
from paperhunter.resolve.sources import arxiv as arxiv_api
from paperhunter.resolve.sources import crossref as crossref_api
from paperhunter.resolve.sources import dblp_dump
from paperhunter.resolve.versions import (
    NEAR,
    SAME,
    alike,
    first_public_date,
    group,
    names_of,
    same_names,
    same_person,
    same_work,
)
from tests import tei_fakes
from tests.test_catalog import add, catalog, sha  # noqa: F401  (catalog: fixture)
from tests.test_ingest import Reply, corpus, grobid  # noqa: F401  (fixture)

R = ReasonCode
EXACT, CANDIDATE, UNKNOWN = (ResolutionLevel.ESATTO, ResolutionLevel.CANDIDATO,
                             ResolutionLevel.NON_RISOLTO)

TITLE = "Marble Sieve: Filtering Hostile Prompts with Learned Barriers"
PEOPLE = ("Ada Rossi", "Bo Lindqvist", "Chen Wei")


def corr(title=TITLE, authors=PEOPLE, year=2023, arxiv_id="2305.00001", **more) -> Record:
    """Un preprint come lo dà DBLP."""
    return Record(**{"source": "dblp", "release": "d1", "title": title, "authors": authors,
                     "key": f"journals/corr/abs-{arxiv_id.replace('.', '-')}", "year": year,
                     "venue": "CoRR", "kind": "preprint", "arxiv_id": arxiv_id,
                     "doi": f"10.48550/arxiv.{arxiv_id}", **more})


def conf(title=TITLE, authors=PEOPLE, year=2024, key="conf/acl/RossiLW24", **more) -> Record:
    return Record(**{"source": "dblp", "release": "d1", "key": key, "title": title,
                     "authors": authors, "year": year, "venue": "ACL", "kind": "conference",
                     "doi": f"10.18653/{key.rpartition('/')[2].lower()}", **more})


def preprint(title=TITLE, authors=PEOPLE, published="2023-05-02", arxiv_id="2305.00001",
             **more) -> Record:
    """Lo stesso preprint come lo dà arXiv."""
    return Record(**{"source": "arxiv", "release": "2026-01-01", "key": arxiv_id, "title": title,
                     "authors": authors, "year": int(published[:4]), "venue": "arXiv",
                     "kind": "preprint", "arxiv_id": arxiv_id, "published": published,
                     "abstract": "Un riassunto.", **more})


def article(title=TITLE, authors=PEOPLE, year=2024, doi="10.1000/xyz.1", **more) -> Record:
    return Record(**{"source": "crossref", "release": "2026-01-01", "key": doi, "title": title,
                     "authors": authors, "year": year, "venue": "Journal of Barriers",
                     "kind": "journal", "doi": doi, **more})


class Shelf:
    """Una fonte: i suoi record, le domande ricevute e i guasti da simulare."""

    release = "d1"

    def __init__(self, *records: Record, failures: int = 0, reason=R.ERROR_NET) -> None:
        self.records, self.failures, self.reason = list(records), failures, reason
        self.asked: list[tuple] = []

    def _ask(self, *question):
        self.asked.append(question)
        if self.failures:
            self.failures -= 1
            raise SourceError(self.reason, "giù")

    def get(self, key):
        return next((r for r in self.records if r.key == key), None)

    def by_arxiv(self, arxiv_id):
        return [r for r in self.records if r.arxiv_id == arxiv_id]

    def by_title(self, title, author=""):
        form = title_form(title)
        return [r for r in self.records if form and SequenceMatcher(
            None, form, title_form(r.title), autojunk=False).ratio() >= 0.9]


class Dblp(Shelf):
    def by_doi(self, doi):
        return [r for r in self.records if r.doi == doi]


class Crossref(Shelf):
    gone: set[str] = set()  # i DOI dei lavori ritirati

    def retracted(self, dois):
        return self.gone & set(dois)

    def down(self):
        raise SourceError(self.reason, "giù")

    def by_doi(self, doi):
        self._ask("doi", doi)
        return next((r for r in self.records if r.doi == doi), None)

    def by_dois(self, dois):
        self._ask("dois", *dois)
        return {r.doi: r for r in self.records if r.doi in set(dois)}

    def by_title(self, title, author=""):
        self._ask("title", title, author)
        return super().by_title(title)


class Arxiv(Shelf):
    def by_ids(self, ids):
        self._ask("ids", *ids)
        return {r.key: r for r in self.records if r.key in set(ids)}

    def by_title(self, title):
        self._ask("title", title)
        return super().by_title(title)


def resolver(catalog, dblp=(), crossref=(), arxiv=()) -> Resolver:  # noqa: F811
    def shelf(kind, given):
        return given if isinstance(given, Shelf) else kind(*given)

    return Resolver(catalog, shelf(Dblp, dblp), shelf(Crossref, crossref), shelf(Arxiv, arxiv))


def cite(title=TITLE, authors=("A. Rossi",), year=2023, **more) -> Query:
    return Query(title, tuple(authors), year, **more)


# ============================================================================
# Che cosa dice un PDF di sé
# ============================================================================

LONG_AGO = "Ne parliamo più avanti.\n" * 100


@pytest.mark.parametrize("read, printed, reason", [
    # GROBID non ha letto il titolo, o l'ha mischiato con altro: lo dice il PDF, in cima.
    ("", f"Journal of Barriers\n{TITLE}\nAda Rossi", R.OK_DOI),
    ("", "Marble Sieve: Filtering Hostile\nPrompts with Learned Bar-\nriers\nAda Rossi", R.OK_DOI),
    (f"ORIGINAL ARTICLE {TITLE} Open Access", f"{TITLE}\nAda Rossi", R.OK_DOI),
    ("Marble Sieve", f"{TITLE.upper()}\nAda Rossi", R.OK_DOI),
    # Ha letto un altro titolo: è un altro articolo, che ne parla.
    ("Marble sieves do not hold water", f"{TITLE}\nAda Rossi", R.LOW_SIM),
    ("", f"Comment on {TITLE}\nEva Novak", R.MISSING_FIELDS),
    ("", f"{LONG_AGO}{TITLE}\nAda Rossi", R.MISSING_FIELDS),
    ("", "", R.MISSING_FIELDS),
    # Il primo DOI che stampa è il suo: il titolo può stare anche più giù, ma su righe sue.
    ("Open Access", f"doi:10.1000/\nXYZ.1\n{LONG_AGO}{TITLE}\nAda Rossi", R.OK_DOI),
    ("Course Information Sheet", f"{LONG_AGO}Rossi A. {TITLE}. 10.1000/xyz.1", R.LOW_SIM),
    # O di un altro.
    ("", f"{TITLE}\nAda Rossi\ndoi:10.1000/xyz.12", R.MISSING_FIELDS),
    ("", f"{TITLE}\nAda Rossi\ndoi:10.1000/abc, 10.1000/xyz.1", R.MISSING_FIELDS)])
def test_what_a_pdf_says_of_itself(read, printed, reason):
    query = Query(read, opening=printed)
    assert rules.by_identifier(query, rules.BY_DOI, (article(),)).reason is reason


@pytest.mark.parametrize("printed, reason", [
    ("Barrier pain\nAda Rossi", R.OK_DOI), ("Barrier pain\nEva Novak", R.MISSING_FIELDS),
    ("Barrier pain\nEva Novak\n10.1000/xyz.1", R.OK_DOI)])
def test_a_short_title_is_of_many(printed, reason):
    """«Barrier pain» è anche il titolo di un paragrafo, o una parola chiave."""
    work = (article("Barrier pain"),)
    assert rules.by_identifier(Query(opening=printed), rules.BY_DOI, work).reason is reason


# ============================================================================
# Titoli e persone
# ============================================================================

@pytest.mark.parametrize("one, other, same", [
    (TITLE, TITLE.lower().replace(":", " -"), True),
    ("Vision-Language Barriers", "Visionlanguage bar- riers", True),  # trattini di fine riga
    ("Filtering hostile prompts with learned barriers and more words", TITLE, False),
    ("Filtering hostile prompts with learned barriers", TITLE, True),  # senza il nome
    ("Marble Sieve: Filtering hostile prompt with learned barriers", TITLE, True),  # un refuso
    ("Granite Sieve: Filtering hostile prompts with learned barriers", TITLE, False),
    ("a. " + TITLE, TITLE, True),
    # I numeri distinguono lavori diversi.
    ("Basalt2 technical report", "Basalt3 technical report", False),
    ("Basalt technical report", "Basalt2 technical report", False),
    ("Basalt-4o system card", "Basalt-4 system card", False),
    ("Basalt-4V(ision) system card", "Basalt-4 system card", False),
    ("Basalt 2. 5 technical report", "Basalt2.5 technical report", True),
    # Una formula, che un PDF scrive coi pedici staccati.
    ("Degradation of CH3NH3PbI3 solar cells in wet air",
     "Degradation of CH 3 NH 3 PbI 3 solar cells in wet air", True),
    ("Stability of CsPbI2Br films", "Stability of CsPbI 2 Br films", True),
    ("Stability of CsPbI2Br films", "Stability of CsPbI 3 Br films", False),
    ("Stability of CsPbI2Br films", "Stability of CsPbIBr2 films", False),
    ("TiO2 and SnO2 layers", "TiO 2 and SnO 2 layers", True),
    ("Growth of H2O and O2 layers", "Growth of H 2 O and O 3 layers", False),
    ("Overview of the 2019 barrier challenge track", "Overview of the 2020 barrier challenge track",
     False),
    ("Sieves in practice, part I", "Sieves in practice, part II", False),
    ("Basalt 2: Filtering hostile prompts with learned barriers",
     "Filtering hostile prompts with learned barriers", False),
    ("Sieve++: Filtering hostile prompts", "Sieve: Filtering hostile prompts", False),
    # E così le parole, non i refusi.
    ("Findings of the second learned barriers challenge for hostile prompts",
     "Findings of the learned barriers challenge for hostile prompts", False),
    ("Learning barriers for hostile prompts and models with labeled data",
     "Learning barriers for hostile prompts and models without labeled data", False),
    ("Learning barriers for hostile prompts and models with labeled data",
     "Learning barriers for hostile prompts and models with unlabeled data", False),
    ("Learned barriers for hostile prompts in practice, part A",
     "Learned barriers for hostile prompts in practice, part B", False),
    ("Learned barriers for hostile prompts in typical models",
     "Learned barriers for hostile prompts in atypical models", False),
    ("Learned barriers for hostile prompts in every GAN",
     "Learned barriers for hostile prompts in every GAT", False),
    ("Learned barriers for the attack of hostile prompts",
     "Learned barriers for the attacker of hostile prompts", False),
    ("Filtering hostile to- kens with learned barriers",
     "Filtering hostile tokens with learned barriers", True),
    ("Filtering hostile to- kens with learned barrier",
     "Filtering hostile tokens with learned barriers", True),
    ("Set up set", "Setup set", True),
    ("Learned barriers in defence of hostile prompts", "Learned barriers in defense of hostile "
     "prompts", True),
    ("Learned barriers for the fine-tuning of hosts", "Learned barriers for finetuning of hosts",
     True),
    # Prima dei due punti c'è un nome, non che cosa è la pubblicazione né un pezzo del titolo.
    ("Poster: Filtering hostile prompts with learned barriers",
     "Filtering hostile prompts with learned barriers", False),
    ("Correction to: Filtering hostile prompts with learned barriers",
     "Filtering hostile prompts with learned barriers", False),
    ("Hostile prompt detection in clinical settings: a benchmark of twelve open models",
     "Hostile prompt detection. A benchmark of twelve open models", False),
    ("Sieve: a", "a", False),  # troppo corto per dire che manca solo il nome
    ("", "", False),
    ("大型语言模型", "大型语言模型", False),  # niente lettere latine: non si confronta
])
def test_titles(one, other, same):
    assert (alike(one, other) >= SAME) is same
    assert alike(one, other) == alike(other, one)


def test_a_title_with_a_few_letters_more_is_near():
    """Chi scarta prima le coppie impossibili non deve scartare quelle al limite."""
    title = "a" * 45 + "b" * 45
    assert NEAR <= alike(title, title + "c" * 19) < SAME
    assert alike(title, title + "c" * 21) < NEAR


def test_a_title_that_lost_its_name_is_not_equal():
    """Uguale (1.0) esclude i quasi uguali: un nome mancante non basta."""
    assert SAME <= alike("Filtering hostile prompts with learned barriers", TITLE) < 1.0
    assert alike(TITLE, TITLE.upper()) == 1.0


@pytest.mark.parametrize("one, other, same", [
    ("A. Rossi", "Ada Rossi", True),
    ("Rossi Ada", "Ada Rossi", True),
    ("Ada Rossi", "Bo Rossini", False),
    ("Ada M. Rossi Jr.", "Ada Rossi", True),
    ("Jörg Müller", "J. Muller", True),
    ("Basalt Team", "Granite Team", False),
    ("Basalt Team", "Basalt", True),
    ("Team", "Basalt Team", False),
    ("OpenRock", "OpenRock", True),
    ("R. A", "A. Bianchi", False),  # un'iniziale non è un cognome
    ("W. Zhang", "Jie Zhang", False),
    ("Wei Zhang", "Wenjie Zhang", False),
    ("Y. Li", "Li Chen", False),
    ("Zhang W.", "Wei Zhang", True),
    ("WX Zhang", "Wei Xin Zhang", True),
    ("Zhang", "Wei Zhang", True),
    ("Zhang", "Zhang Wei", True),
    ("Bo Lindqvist", "J. Bo Lindqvist", True),
    ("Xiao-Ming Li", "Xiaoming Li", True),
    ("M. Garcia Perez", "María García-Pérez", True),
    ("王伟", "王伟", False),
    ("", "Ada Rossi", False),
])
def test_people(one, other, same):
    assert same_person(one, other) is same
    assert same_person(other, one) is same


# ============================================================================
# Versioni
# ============================================================================

@pytest.mark.parametrize("one, other, same", [
    (corr(), conf(), True),
    (corr(), conf(authors=PEOPLE[::-1]), True),  # ordine diverso
    (corr(), conf(authors=(*PEOPLE, "Dora Klein")), True),
    (corr(), conf(authors=("Ada Rossi", "Eva Novak", "Finn Olsen")), False),
    (corr(), conf(authors=("Eva Novak",)), False),
    (corr(authors=(*PEOPLE, "Dora Klein", "Eva Novak")),
     conf(authors=(*PEOPLE, "Finn Olsen", "Gil Haddad")), False),  # tre in comune su cinque
    (corr(), conf(title="Granite Net: Filtering Hostile Prompts"), False),
    (corr(), preprint(title="Hostile Prompts and How to Stop Them"), True),  # titolo cambiato
    (corr(), conf(year=2027), True),
    (corr(), conf(year=2028), False),
    (corr(title="Basalt2 technical report"), conf(title="Basalt3 technical report"), False),
    # Un id uguale non basta se niente altro concorda.
    (corr(), corr(title="Altro lavoro", authors=("Eva Novak",)), False),
    # Una tesi e un articolo.
    (corr(authors=("Ada Rossi",)), conf(authors=PEOPLE), False),
    (corr(authors=("Ada Rossi",)), conf(authors=PEOPLE[:2]), False),
    (corr(authors=PEOPLE[:2]), conf(), True),
    (corr(authors=PEOPLE[:2]), conf(authors=(*PEOPLE, "Dora Klein")), False),
    # Omonimi: stessi cognomi, altri nomi.
    (corr(authors=("Wei Wang", "Li Zhang")), conf(authors=("Jie Wang", "Hao Zhang")), False),
    (corr(authors=("Wei Wang", "Jie Wang", "Bo Wang")), conf(authors=("Wei Wang",)), False),
    # Una rubrica: la stessa sede non pubblica due volte lo stesso lavoro.
    (conf(), conf(year=2025, key="conf/acl/RossiLW25"), False),
    (conf(venue=None), conf(year=2025, key="conf/acl/RossiLW25", venue=None), False),
    (conf(), conf(year=2025, key="conf/x/RossiLW25", venue="X"), True),
    (article(), article(year=2025, doi="10.1000/xyz.2"), False),
    (conf(), article(kind="conference", venue="ACL"), True),  # un'altra fonte
    (corr(), corr(arxiv_id="2306.00001"), True),  # arXiv non è una sede
])
def test_same_work(one, other, same):
    assert same_work(one, other) is same
    assert same_work(other, one) is same


def test_versions_are_grouped_through_each_other():
    """arXiv porta il titolo nuovo, DBLP quello della prima versione: li unisce l'id."""
    renamed = "Hostile Prompts and How to Stop Them"
    records = [corr(), preprint(title=renamed), conf(title=renamed),
               conf(title="Un altro", authors=("Eva Novak",), key="conf/x/N24")]
    for seed in range(20):
        random.Random(seed).shuffle(records)
        works = group(records)
        assert sorted(map(len, works)) == [1, 3]
        assert next(work for work in works if len(work) == 3)[0].kind == "conference"


def test_the_version_to_cite():
    """Conferenza o rivista prima del preprint; tra due uscite con revisione, la prima; tra le
    fonti, DBLP."""
    journal = article(year=2025, doi="10.1000/j")
    late = conf(key="journals/tacl/RossiLW25", kind="journal", year=2025, doi=None)
    work, = group([preprint(), journal, late, corr(), conf()])
    assert [(r.source, r.kind) for r in work] == [
        ("dblp", "conference"), ("dblp", "journal"), ("crossref", "journal"), ("dblp", "preprint"),
        ("arxiv", "preprint")]
    # L'ordine lo dà l'anno, non se è una rivista.
    early = article(year=2023, doi="10.1000/j")
    assert group([conf(), early, corr()])[0][:2] == (conf(), early)  # DBLP prima
    journal = conf(key="journals/tacl/RossiLW23", kind="journal", year=2023, doi=None)
    assert group([conf(), journal, corr()])[0][0] == journal


def test_names():
    """Il primo dà il ``work_id``: arXiv, poi DOI, poi DBLP."""
    work, = group([conf(), corr(), preprint(doi="10.9999/scritto.a.mano")])
    assert names_of(work) == ["arxiv:2305.00001", "doi:10.18653/rossilw24",
                              "dblp:conf/acl/RossiLW24", "dblp:journals/corr/abs-2305-00001"]
    assert names_of((conf(doi=None),)) == ["dblp:conf/acl/RossiLW24"]
    assert names_of((article(),)) == ["doi:10.1000/xyz.1"]


@pytest.mark.parametrize("work, day", [
    ((conf(), corr(), preprint()), "2023-05-02"),
    ((conf(),), None),  # DBLP dà solo l'anno
    ((article(published="2023-08-01", year=2023), corr()), None),  # manca la data di arXiv
    ((article(published="2023-08-01", year=2023), corr(), preprint()), "2023-05-02"),
    ((preprint(published="2025-02-01"), conf(year=2024)), None),  # uscito prima, non si sa quando
    ((preprint(), article(published="2023-04-01", year=2023)), "2023-04-01"),
])
def test_first_public_date(work, day):
    assert first_public_date(work) == day


# ============================================================================
# Regole
# ============================================================================

WORK = (conf(), corr())
RENAMED = (conf(title="Hostile Prompts and How to Stop Them"), corr())


@pytest.mark.parametrize("query, work, reason", [
    (cite(arxiv_id="x"), WORK, R.OK_ARXIV),
    (cite(arxiv_id="x", authors=(), year=None), WORK, R.OK_ARXIV),  # id e titolo bastano
    (cite("Hostile prompts and how to stop them", arxiv_id="x"), RENAMED, R.OK_ARXIV),
    (cite(arxiv_id="x"), RENAMED, R.OK_ARXIV),
    # Quasi uguale: decide l'autore.
    (cite("Marble Sieve: Filtering Hostile Prompts by Learnt Barriers", arxiv_id="x"), WORK,
     R.OK_ARXIV),
    (cite("Marble Sieve: Filtering Hostile Prompts by Learnt Barriers", ("E. Novak",),
          arxiv_id="x"), WORK, R.LOW_SIM),
    # GROBID ha tagliato il titolo, ma nella voce c'è tutto.
    (cite("Marble", raw=f"A. Rossi. {TITLE}. arXiv, 2023.", arxiv_id="x"), WORK, R.OK_ARXIV),
    (Query(raw=f"A. Rossi. {TITLE}. arXiv, 2023.", arxiv_id="x"), WORK, R.OK_ARXIV),
    # Due voci unite: il titolo letto è di un'altra.
    (cite("Granite Nets for Everyone", raw=f"Granite Nets for Everyone. {TITLE}.", arxiv_id="x"),
     WORK, R.LOW_SIM),
    # Un titolo corto può stare per caso nel testo di un'altra voce.
    (Query(raw="E. Novak. Signals in marble quarries. 2023.", arxiv_id="x"),
     (corr("Marble"),), R.LOW_SIM),
    (cite("Un altro lavoro", arxiv_id="x"), WORK, R.LOW_SIM),
    (Query(arxiv_id="x"), WORK, R.MISSING_FIELDS),
    (cite("Un altro lavoro", PEOPLE, arxiv_id="x"), WORK, R.LOW_SIM),
    (Query(raw="A. Rossi, arXiv 2305.00001", arxiv_id="x"), WORK, R.LOW_SIM),
])
def test_by_identifier(query, work, reason):
    for rule, right in ((rules.BY_ARXIV, R.OK_ARXIV), (rules.BY_DOI, R.OK_DOI)):
        verdict = rules.by_identifier(query, rule, work)
        assert verdict.reason is (right if reason is R.OK_ARXIV else reason)
        assert verdict.rule == rule and verdict.works == (work,)
        assert verdict.level is (EXACT if reason is R.OK_ARXIV else CANDIDATE)


@pytest.mark.parametrize("declared, authors, same", [
    (("Ada Lindqvist", "Bo Wei", "Chen Rossi"), PEOPLE, True),
    (("Ada Lindqvist", "Bo Wei", "Chen"), PEOPLE, False),  # manca una parola su sei
    # Una su dieci può essere diversa, due no.
    (("Ada Wei", "Bo Rossi", "Chen Klein", "Dora Novak", "Eva Oslen"),
     ("Ada Rossi", "Bo Wei", "Chen Novak", "Dora Olsen", "Eva Klein"), True),
    (("Ada Wei", "Bo Rossi", "Chen Klein", "Dora Novag", "Eva Oslen"),
     ("Ada Rossi", "Bo Wei", "Chen Novak", "Dora Olsen", "Eva Klein"), False),
    (("Ada Wei", "Bo Rossi", "Chen Klein", "Dora Oslen"),
     ("Ada Rossi", "Bo Wei", "Chen Novak", "Dora Klein"), False),
    # Nomi comuni: tra tanti autori, o con le sole iniziali, si trovano sempre.
    (("Wei Zhang", "Yang Liu"), ("Wei Liu", "Yang Zhang"), False),
    (("Wei Zhang", "Yang Liu", "Jie Chen"),
     ("Wei Liu", "Yang Zhang", "Hao Chen", "Jie Wang", "Li Xu"), False),
    (("Y. Zhang", "J. Liu", "W. Chen"), ("J. Zhang", "Y. Liu", "W. Chen"), False),
    (("Zhang", "Liu", "Chen"), ("Zhang", "Liu", "Chen"), False),
    (("Ada Wei", "Bo Wei", "Chen Wei"), PEOPLE, False),
    ((), PEOPLE, False), (PEOPLE, (), False),
])
def test_names_put_together_wrongly(declared, authors, same):
    assert same_names(declared, authors) is same


@pytest.mark.parametrize("title, authors, found", [
    ("Un altro lavoro", PEOPLE, True), (None, ("A. Rossi", "C. Wei", "Un Ente"), True),
    # Il PDF può nominare anche altri, ma almeno metà degli autori ci dev'essere.
    ("Un altro lavoro", ("E. Novak", "F. Olsen", "X. Y", "Rossi", "Wei"), True),
    ("Un altro lavoro", ("A. Rossi",), False), ("Un altro lavoro", (), False)])
def test_a_pdf_fetched_by_its_identifier(title, authors, found):
    """Il titolo può essere cambiato, o letto male: bastano gli autori. Ma l'id è quello di arXiv,
    e di un DOI non garantisce niente."""
    query = Query(title, authors, 2023, arxiv_id="x", fetched=True)
    unsure = R.LOW_SIM if title else R.MISSING_FIELDS
    assert rules.by_identifier(query, rules.BY_ARXIV, WORK).reason is (
        R.OK_ARXIV if found else unsure)
    assert rules.by_identifier(query, rules.BY_DOI, WORK).reason is unsure


@pytest.mark.parametrize("work, found", [
    ((corr(authors=(*PEOPLE, "Dora Klein")),), True),  # due su quattro
    ((corr(authors=(*PEOPLE, "Dora Klein", "Eva Novak")),), False),
    ((corr(authors=("Eva Novak",)), conf()), True)])  # anche di una versione che non si cita
def test_half_of_the_authors_of_a_pdf(work, found):
    query = Query("Un altro lavoro", ("A. Rossi", "B. Lindqvist"), 2023, arxiv_id="x", fetched=True)
    reason = rules.by_identifier(query, rules.BY_ARXIV, work).reason
    assert reason is (R.OK_ARXIV if found else R.LOW_SIM)


OTHER = (conf(authors=("Ada Rossi", "Eva Novak", "Finn Olsen"), key="conf/x/RossiNO24"),)
CLOSE = (conf("Marble Sieve: Filtering Hostile Prompts by Learnt Barriers",
              ("Ada Rossi", "Eva Novak"), key="conf/x/RossiN24"),)


@pytest.mark.parametrize("query, works, reason, found", [
    (cite(), [WORK], R.OK_TITLE, 1),
    (cite(year=2022), [WORK], R.OK_TITLE, 1),  # un anno di scarto
    (cite(year=2025), [WORK], R.OK_TITLE, 1),
    (cite(year=2021), [WORK], R.YEAR_MISMATCH, 1),
    (cite(year=2026), [WORK], R.YEAR_MISMATCH, 1),
    (cite(year=2024), [(corr(year=2021), conf(year=2026))], R.OK_TITLE, 1),  # tra le due uscite
    (cite(authors=("Chen Wei",)), [WORK], R.OK_TITLE, 1),  # l'ordine può cambiare
    (cite(authors=("E. Novak",)), [WORK], R.AUTHOR_MISMATCH, 1),
    (cite(authors=("B. Rossi",)), [WORK], R.AUTHOR_MISMATCH, 1),
    (cite(authors=("E. Novak", "A. Rossi")), [WORK], R.AUTHOR_MISMATCH, 1),  # il primo conta
    (cite(authors=("A. Rossi", "et al.")), [WORK], R.OK_TITLE, 1),
    (cite(authors=("A. Rossi", "E. Novak", "F. Olsen")), [WORK], R.AUTHOR_MISMATCH, 1),
    # GROBID ha scambiato i cognomi: le parole sono tutte loro.
    (cite(authors=("Ada Lindqvist", "Bo Wei", "Chen Rossi")), [WORK], R.OK_TITLE, 1),
    (cite(authors=("Ada Lindqvist", "Bo Wei", "Chen Novak")), [WORK], R.AUTHOR_MISMATCH, 1),
    (cite(authors=("Ada Lindqvist", "Bo Wei", "Chen Rossi")), [(conf(), corr(authors=("X",)))],
     R.OK_TITLE, 1),
    (cite(authors=("Ada Lindqvist", "Bo Wei", "Chen Rossi")), [(corr(authors=("X",)), conf())],
     R.OK_TITLE, 1),
    # Ma se c'è un lavoro con quei nomi proprio così, l'altro è di omonimi.
    (cite(authors=("Ada Lindqvist", "Bo Wei", "Chen Rossi")),
     [WORK, (conf(authors=("Ada Lindqvist", "Bo Wei", "Chen Rossi"), key="conf/x/L24"),)],
     R.OK_TITLE, 1),
    (cite(authors=("Ada Lindqvist",)), [WORK], R.AUTHOR_MISMATCH, 1),
    (cite(authors=("Rossi", "Wei")), [WORK], R.OK_TITLE, 1),
    (cite(authors=("Lindqvist Rossi", "Wei")), [WORK], R.AUTHOR_MISMATCH, 1),  # troppo poche
    (cite(authors=("Ada Wei", "Bo Wei", "Chen Wei")), [WORK], R.AUTHOR_MISMATCH, 1),
    (cite(authors=()), [WORK], R.MISSING_FIELDS, 1),
    (cite(year=None), [WORK], R.MISSING_FIELDS, 1),
    (cite("Marble Sieve: Filtering Hostile Prompts by Learnt Barriers"), [WORK], R.LOW_SIM, 1),
    (cite("Granite Nets"), [WORK], None, 0),
    (cite(), [], None, 0),
    (cite(), [WORK, OTHER], R.AMBIGUOUS, 2),
    (cite(authors=("B. Lindqvist",)), [WORK, OTHER], R.OK_TITLE, 1),  # solo uno è suo
    (cite(), [WORK, CLOSE], R.OK_TITLE, 1),  # uno è proprio uguale
    (cite("Marble Sieve: Filtering Hostile Prompt with Learned Barriers"), [WORK, CLOSE],
     R.AMBIGUOUS, 2),
    (cite("Basalt2 technical report"), [(corr("Basalt3 technical report"),)], None, 0),
])
def test_by_title(query, works, reason, found):
    verdict = rules.by_title(query, works)
    if reason is None:
        assert verdict is None
        return
    assert (verdict.reason, verdict.rule, len(verdict.works)) == (reason, rules.BY_TITLE, found)


# ============================================================================
# Ricerca
# ============================================================================

def test_dblp_is_enough(catalog):  # noqa: F811
    """La rete non si tocca se decide DBLP, che è locale."""
    crossref, arxiv = Crossref(failures=99), Arxiv(failures=99)
    seeker = resolver(catalog, (corr(), conf()), crossref, arxiv)
    for query, reason in [(cite(arxiv_id="2305.00001"), R.OK_ARXIV),
                          (cite(arxiv_id="2305.00001v3"), R.OK_ARXIV),
                          (cite(doi="10.18653/RossiLW24"), R.OK_DOI),
                          (cite(doi="10.48550/arXiv.2305.00001"), R.OK_ARXIV),
                          (cite(), R.OK_TITLE)]:
        assert seeker.find(query).reason is reason
    assert not crossref.asked and not arxiv.asked


def test_the_written_identifier_is_of_another_work(catalog):  # noqa: F811
    """Chi cita ha sbagliato l'id: decidono titolo, autore e anno, e il registro lo dice."""
    other = corr("Granite Nets for Everyone", ("Eva Novak",), arxiv_id="2309.00009")
    seeker = resolver(catalog, (corr(), other))
    result = seeker.settle(cite(arxiv_id="2309.00009"))
    assert (result.reason, result.rule, result.work_id) == (R.OK_TITLE, "R-T", "arxiv:2305.00001")
    assert detail(catalog, result.log_id)["discarded"] == ["2309.00009"]
    # Se nemmeno il titolo si trova resta un candidato, mai il lavoro dell'id.
    lone = seeker.settle(cite("Mai scritto da nessuno", arxiv_id="2309.00009"))
    assert (lone.level, lone.reason, lone.work_id) == (CANDIDATE, R.LOW_SIM, None)
    assert lone.candidates == ["arxiv:2309.00009"]


def test_the_written_identifier_is_of_a_homonym(catalog):  # noqa: F811
    """Stesso titolo, ma gli autori dichiarati sono quelli dell'altro."""
    other = corr(authors=("Eva Novak", "Finn Olsen"), arxiv_id="2309.00009")
    seeker = resolver(catalog, (corr(), other))
    for doi in (None, "10.48550/arXiv.2309.00009"):
        query = cite(doi=doi, arxiv_id=None if doi else "2309.00009")
        assert seeker.settle(query).work_id == "arxiv:2305.00001"
    # Lo stesso lavoro, coi nomi ricomposti male: è l'id che l'ha trovato.
    mixed = seeker.settle(cite(authors=("Ada Lindqvist", "Bo Wei", "Chen Rossi"),
                               arxiv_id="2305.00001"))
    assert (mixed.rule, mixed.work_id) == ("R-ID1", "arxiv:2305.00001")
    # Se gli autori non portano a nessuno, o non ci sono, vale l'id.
    for authors in (("Dora Klein",), ()):
        found = seeker.settle(cite(authors=authors, arxiv_id="2309.00009"))
        assert (found.reason, found.work_id) == (R.OK_ARXIV, "arxiv:2309.00009")


@pytest.mark.parametrize("query, dblp, crossref, arxiv, reason", [
    # DBLP non ce l'ha: Crossref. Ad arXiv si chiedono solo gli id.
    (cite(), (), (article(),), (), R.OK_TITLE),
    (cite(), (), (), (preprint(),), R.MISS),
    (cite(doi="10.1000/xyz.1"), (), (article(),), (), R.OK_DOI),
    (cite(arxiv_id="2305.00001"), (), (), (preprint(),), R.OK_ARXIV),
    # Il titolo nuovo lo sa solo arXiv.
    (cite("Hostile Prompts and How to Stop Them", arxiv_id="2305.00001"), (corr(),), (),
     (preprint("Hostile Prompts and How to Stop Them"),), R.OK_ARXIV),
    # Un omonimo in DBLP non ferma la ricerca.
    (cite(), (conf(authors=("Eva Novak",)),), (article(),), (), R.OK_TITLE),
    (cite(), (conf(authors=("Eva Novak",)),), (), (), R.AUTHOR_MISMATCH),
    # Due lavori possibili restano due anche se un'altra fonte ne conosce uno solo.
    (cite(), (*WORK, *OTHER), (article(),), (preprint(),), R.AMBIGUOUS),
    # Il motivo è quello della prima strada.
    (cite(arxiv_id="2309.00009"), (corr("Granite Nets", ("Eva Novak",), arxiv_id="2309.00009"),
                                   conf(authors=("Eva Novak",))), (), (), R.LOW_SIM),
    (cite(), (), (), (), R.MISS),
    (cite(arxiv_id="2305.00001"), (), (), (), R.MISS),
    (Query(), (), (), (), R.MISSING_FIELDS),
    # Un record senza autori non identifica nessuno.
    (cite(), (conf(authors=()),), (), (), R.MISS),
])
def test_where_a_work_is_found(catalog, query, dblp, crossref, arxiv, reason):  # noqa: F811
    assert resolver(catalog, dblp, crossref, arxiv).find(query).reason is reason


@pytest.mark.parametrize("query", [cite(arxiv_id="2305.00001"), cite(doi="10.1000/xyz.1"), cite()])
def test_a_homonym_is_another_work(catalog, query):  # noqa: F811
    """Stesso titolo, altri autori: non si cita, e non diventa una versione."""
    other = conf(authors=("Eva Novak", "Finn Olsen"), key="conf/x/NovakO24")
    mine = article(year=2023, arxiv_id="2305.00001")
    seeker = resolver(catalog, (other, corr()), (mine,), (preprint(),))
    versions = identity.versions(catalog, seeker.settle(query).work_id)
    assert versions and other not in versions


def test_versions_with_another_title_come_through_the_identifiers(catalog):  # noqa: F811
    """La rete trova il titolo nuovo; il suo id porta al record di DBLP, che ha quello vecchio."""
    renamed = "Hostile Prompts and How to Stop Them"
    old = conf(doi="10.1000/xyz.1")
    result = resolver(catalog, (old,), (article(renamed),)).settle(cite(renamed, year=2024))
    assert identity.versions(catalog, result.work_id) == (old, article(renamed))
    old = corr("Barriers, First Draft", ("Dora Klein",), 2021, "2101.00001")
    new = preprint("Barriers Revisited at Length", ("Dora Klein",), "2021-01-01", "2101.00001")
    result = resolver(catalog, (old,), (), (new,)).settle(
        cite("Barriers revisited at length", ("D. Klein",), 2021, arxiv_id="2101.00001"))
    assert identity.versions(catalog, result.work_id) == (old, new)


@pytest.mark.parametrize("query", [cite(authors=()), cite(year=None), Query("Solo un titolo")])
def test_no_request_that_could_not_decide(catalog, query):  # noqa: F811
    crossref, arxiv = Crossref(article()), Arxiv(preprint())
    assert resolver(catalog, (), crossref, arxiv).find(query).level is UNKNOWN
    assert not crossref.asked and not arxiv.asked


@pytest.mark.parametrize("reason", [R.ERROR_NET, R.ERROR_RATE])
@pytest.mark.parametrize("query", [cite(), cite(doi="10.1/x"), cite(arxiv_id="2305.00001")])
def test_a_failure_is_never_a_miss(catalog, query, reason):  # noqa: F811
    """Neanche se le altre fonti hanno risposto che non c'è, o hanno solo un candidato."""
    for crossref, arxiv in [(Crossref(failures=2, reason=reason), Arxiv()),
                            (Crossref(), Arxiv(failures=2, reason=reason))]:
        if arxiv.failures and not query.arxiv_id:
            continue  # ad arXiv non si chiede niente
        seeker = resolver(catalog, (conf(authors=("Eva Novak",)),), crossref, arxiv)
        result = seeker.settle(query)
        assert (result.level, result.reason, result.work_id) == (UNKNOWN, reason, None)


def test_a_failure_does_not_hide_a_find(catalog):  # noqa: F811
    seeker = resolver(catalog, (corr(),), Crossref(), Arxiv(failures=1))
    assert seeker.find(cite(arxiv_id="2309.00009")).reason is R.OK_TITLE


def test_a_source_that_stays_down_stops_everything(catalog):  # noqa: F811
    crossref = Crossref(failures=99)
    seeker = resolver(catalog, (), crossref)
    for _ in range(2):
        assert seeker.settle(cite()).reason is R.ERROR_NET
    with pytest.raises(InfraError, match="Crossref"):
        seeker.settle(cite())
    # Una risposta in mezzo azzera il conto.
    crossref = Crossref(failures=2)
    seeker = resolver(catalog, (), crossref)
    assert [seeker.find(cite()).reason for _ in range(3)] == [R.ERROR_NET, R.ERROR_NET, R.MISS]
    crossref.failures = 2
    assert [seeker.find(cite()).reason for _ in range(3)] == [R.ERROR_NET, R.ERROR_NET, R.MISS]


def test_a_failure_does_not_become_a_doubt(catalog):  # noqa: F811
    """Due lavori possibili col titolo, ma l'id scritto avrebbe deciso: si riprova."""
    dblp = conf(year=2023, doi=None), conf(authors=("Ada Rossi", "Eva Novak"), year=2023,
                                           key="conf/x/RossiN23", venue="X")
    seeker = resolver(catalog, dblp, (), Arxiv(preprint(), failures=1))
    assert seeker.find(cite(arxiv_id="2305.00001")).reason is R.ERROR_NET
    assert seeker.find(cite(arxiv_id="2305.00001")).reason is R.OK_ARXIV
    assert seeker.find(cite()).reason is R.AMBIGUOUS


def test_a_title_of_too_many_names_nobody(catalog):  # noqa: F811
    column = [conf("Editorial of the month", (f"Ada Rossi{'abcdefghij'[n % 10]}{n}",), 2023,
                   f"conf/x/{n}") for n in range(51)]
    crossref = Crossref(article("Editorial of the month", ("Ada Rossi",), 2023))
    query = cite("Editorial of the month", ("Ada Rossi",), 2023)
    result = resolver(catalog, column, crossref).settle(query)
    assert (result.level, result.reason) == (UNKNOWN, R.AMBIGUOUS) and not crossref.asked
    assert resolver(catalog, column[:50], crossref).settle(query).level is EXACT


def test_a_record_with_an_identifier_nobody_can_use(catalog):  # noqa: F811
    assert resolver(catalog, (), (article(doi="10.1/f"),)).settle(cite()).reason is R.MISS


def test_prefetch_asks_arxiv_once(catalog):  # noqa: F811
    arxiv = Arxiv(preprint(), preprint("Altro", ("Eva Novak",), arxiv_id="2309.00009"))
    seeker = resolver(catalog, (corr(),), (), arxiv)
    queries = [cite(), cite("Altro", ("Eva Novak",), arxiv_id="2309.00009"),
               cite("Manca", arxiv_id="2101.00001")]
    seeker.prefetch(queries)
    seeker.prefetch(queries)
    assert arxiv.asked == [("ids", "2101.00001", "2305.00001", "2309.00009")]
    assert seeker.find(queries[1]).reason is R.OK_ARXIV
    assert seeker.settle(queries[0]).work_id == "arxiv:2305.00001"
    # Data e riassunto vengono da arXiv anche per chi si trova col titolo in DBLP.
    work = catalog.get_work("arxiv:2305.00001")
    assert (str(work.first_public_date), work.abstract) == ("2023-05-02", "Un riassunto.")
    assert len(arxiv.asked) == 1


def test_prefetch_asks_crossref_for_many_at_once(catalog):  # noqa: F811
    """Uno per volta sarebbe mezzo secondo l'uno. Chi nel lotto non torna si chiede da solo: può
    avere cambiato DOI."""
    crossref = Crossref(article(), article("Altro", ("Eva Novak",), doi="10.1000/altro"))
    seeker = resolver(catalog, (conf(),), crossref)
    one, other = cite(doi="10.1000/xyz.1"), cite("Altro", ("E. Novak",), 2024, doi="10.1000/altro")
    lost = cite("Manca", doi="10.1000/manca")
    seeker.prefetch([one, cite(doi="10.1000/XYZ.1", year=2022), other, lost, cite(
        "Solo", doi="10.1000/solo", alone=True), cite(doi=conf().doi)])
    assert crossref.asked == [("dois", "10.1000/xyz.1", "10.1000/altro", "10.1000/manca")]
    assert [seeker.find(query).reason for query in (one, other)] == [R.OK_DOI] * 2
    assert len(crossref.asked) == 1
    assert seeker.find(lost).reason is R.MISS and crossref.asked[1] == ("doi", "10.1000/manca")


def test_many_at_once_or_one_by_one(catalog, monkeypatch):  # noqa: F811
    monkeypatch.setattr(crossref_api, "BATCH", 1)
    crossref = Crossref(article(), article("Altro", doi="10.1000/altro"), failures=1)
    seeker = resolver(catalog, (), crossref)
    seeker.prefetch([cite(doi="10.1000/xyz.1"), cite("Altro", doi="10.1000/altro")])
    assert [question[0] for question in crossref.asked] == ["dois", "dois"]
    assert seeker.find(cite(doi="10.1000/xyz.1")).reason is R.OK_DOI
    assert crossref.asked[2:] == [("doi", "10.1000/xyz.1")]


def test_prefetch_survives_a_failure(catalog):  # noqa: F811
    seeker = resolver(catalog, (corr(),), (), Arxiv(failures=1))
    seeker.prefetch([cite()])
    assert seeker.find(cite()).reason is R.OK_TITLE


def test_a_source_down_from_the_start_is_not_asked_again(catalog):  # noqa: F811
    """Chi non ha bisogno di arXiv si risolve; gli altri si riprovano, senza aspettarlo ogni volta
    e senza fermare il comando."""
    arxiv = Arxiv(preprint("Altro", ("Eva Novak",), arxiv_id="2309.00009"), failures=1)
    seeker = resolver(catalog, (corr(),), (), arxiv)
    lost = [cite("Altro", ("Eva Novak",), arxiv_id=f"2309.0000{n}") for n in range(5, 10)]
    seeker.prefetch([*lost, cite()])
    assert [seeker.settle(query).reason for query in lost] == [R.ERROR_NET] * 5
    assert seeker.settle(cite()).reason is R.OK_TITLE
    assert len(arxiv.asked) == 1


def test_prefetch_keeps_what_came_before_a_failure(catalog, monkeypatch):  # noqa: F811
    """arXiv risponde a due lotti e poi frena: quei due restano, il terzo si chiede dopo."""
    monkeypatch.setattr(arxiv_api, "BATCH", 1)
    ids = ["2101.00001", "2305.00001", "2309.00009", "2401.00001"]
    arxiv = Arxiv(*(preprint(f"Lavoro {i}", arxiv_id=i) for i in ids))
    seeker, ask = resolver(catalog, (), (), arxiv), arxiv.by_ids

    def by_ids(some):
        arxiv.failures = int(len(arxiv.asked) == 2)
        return ask(some)

    monkeypatch.setattr(arxiv, "by_ids", by_ids)
    assert seeker.prefetch([], ids) == set(ids[:2])
    assert [question[1:] for question in arxiv.asked] == [(i,) for i in ids[:3]]


# ============================================================================
# Catalogo
# ============================================================================

def detail(catalog, log_id) -> dict:  # noqa: F811
    row, = catalog._query("SELECT detail FROM resolution_log WHERE log_id = ?", (log_id,))
    return json.loads(row["detail"])


def aliases(catalog, work_id) -> set[str]:  # noqa: F811
    return {row["alias"] for row in catalog._query(
        "SELECT alias FROM aliases WHERE work_id = ?", (work_id,))}


def reference(catalog, doc_id, ref_id, query: Query) -> None:  # noqa: F811
    catalog._insert("refs", {
        "doc_id": doc_id, "ref_id": ref_id, "position": int(ref_id[1:]), "kind": "paper",
        "title": query.title, "authors_json": json.dumps(query.authors), "year": query.year})


def test_an_exact_work_in_the_catalog(catalog):  # noqa: F811
    """Titolo, autori e anno dalla versione preferita, non dalla voce."""
    result = resolver(catalog, (corr(), conf())).settle(cite(TITLE.lower(), arxiv_id="2305.00001"))
    assert (result.level, result.reason, result.rule, result.ruleset) == (
        EXACT, R.OK_ARXIV, "R-ID1", rules.RULESET)
    work = catalog.get_work(result.work_id)
    assert (work.work_id, work.title, tuple(work.authors), work.year, work.venue) == (
        "arxiv:2305.00001", TITLE, PEOPLE, 2024, "ACL")
    assert re.fullmatch(r"Rossi_2024_Marble_[0-9a-f]{6}", work.bibtex_key)
    assert (work.in_corpus, work.log_id, work.ruleset) == (False, result.log_id, rules.RULESET)
    assert aliases(catalog, work.work_id) == {
        "doi:10.18653/rossilw24", "dblp:conf/acl/RossiLW24", "dblp:journals/corr/abs-2305-00001"}
    assert detail(catalog, result.log_id) == {
        "versions": ["dblp:conf/acl/RossiLW24", "dblp:journals/corr/abs-2305-00001"]}
    assert identity.versions(catalog, work.work_id) == (conf(), corr())


def test_asking_again_changes_nothing(catalog):  # noqa: F811
    seeker = resolver(catalog, (corr(), conf()))
    first = seeker.settle(cite())
    before = catalog.get_work(first.work_id)
    again = seeker.settle(cite(arxiv_id="2305.00001"))
    assert again.work_id == first.work_id and again.log_id != first.log_id
    assert catalog.get_work(first.work_id) == before


def test_a_work_keeps_its_versions_and_its_key(catalog):  # noqa: F811
    """Ritrovato da solo su arXiv, un articolo di rivista non torna preprint; un'uscita nuova
    cambia ciò che si cita, non la chiave."""
    published = article(authors=PEOPLE)
    first = resolver(catalog, (), (published,)).settle(cite(doi=published.doi))
    key = catalog.get_work(first.work_id).bibtex_key
    assert first.work_id == f"doi:{published.doi}"
    seeker = resolver(catalog, (corr(),), (), (preprint(),))
    # Il DOI non dice ancora che sono lo stesso; il titolo sì, quando la rivista è tra i record.
    joined = resolver(catalog, (corr(),), (published,)).settle(cite(doi=published.doi))
    assert joined.work_id == first.work_id
    assert "arxiv:2305.00001" in aliases(catalog, first.work_id)
    again = seeker.settle(cite(arxiv_id="2305.00001"))
    work = catalog.get_work(first.work_id)
    assert again.work_id == first.work_id
    assert (work.venue, work.bibtex_key) == ("Journal of Barriers", key)
    assert {r.source for r in identity.versions(catalog, first.work_id)} == {"crossref", "dblp"}


@pytest.mark.parametrize("first, then", [
    (cite(arxiv_id="2305.00001"), cite(doi="10.1000/xyz.1")),
    (cite(doi="10.1000/xyz.1"), cite(arxiv_id="2305.00001"))])
@pytest.mark.parametrize("declared", ["10.1000/xyz.1", None])
def test_without_dblp_a_preprint_and_its_article_are_one_work(
        catalog, first, then, declared):  # noqa: F811
    """Lo dice il DOI che arXiv dà dell'articolo o, se non lo dà, lo stesso titolo coi suoi
    autori: ciò che uno dei due comandi ha letto è nel catalogo."""
    found = [resolver(catalog, (), (article(),), (preprint(doi=declared),)).settle(query)
             for query in (first, then)]
    work = catalog.get_work(catalog.resolve_alias(found[0].work_id) or found[0].work_id)
    assert found[1].work_id == work.work_id
    assert len(identity.versions(catalog, work.work_id)) == 2
    assert work.venue == "Journal of Barriers"  # si cita l'articolo
    assert len(catalog._query("SELECT 1 FROM works")) == 1


@pytest.mark.parametrize("other", [
    article("Granite Nets for Everyone", ("Eva Novak",)),  # il DOI scritto su arXiv è sbagliato
    article(authors=("Eva Novak", "Finn Olsen"), doi="10.1000/xyz.2"),  # un omonimo
    article(year=2031, doi="10.1000/xyz.2")])  # troppo dopo
def test_without_dblp_another_work_stays_another(catalog, other):  # noqa: F811
    seeker = resolver(catalog, (), (other,), (preprint(doi="10.1000/xyz.1"),))
    found = [seeker.settle(cite(arxiv_id="2305.00001")), seeker.settle(cite(
        other.title, other.authors, other.year, doi=other.doi))]
    assert [result.work_id for result in found] == ["arxiv:2305.00001", f"doi:{other.doi}"]


def test_the_article_can_come_later(catalog):  # noqa: F811
    """Crossref che non risponde non toglie il preprint: l'articolo lo trova ``refresh``."""
    down = resolver(catalog, (), Crossref(article(), failures=2),
                    (preprint(title="Marble Sieve", doi="10.1000/xyz.1"),))
    found = down.settle(cite("Marble Sieve", arxiv_id="2305.00001"))
    assert (found.reason, len(identity.versions(catalog, found.work_id))) == (R.OK_ARXIV, 1)
    assert down.refresh(found.work_id)
    assert catalog.get_work(found.work_id).venue == "Journal of Barriers"


def test_two_works_that_are_the_same_are_merged(catalog):  # noqa: F811
    """Il titolo della conferenza porta al preprint solo quando si legge quello di arXiv."""
    renamed = "Hostile Prompts and How to Stop Them"
    dblp = (corr(), conf(title=renamed))
    doc = sha("a")
    add(catalog, doc)
    old = resolver(catalog, dblp).settle(cite(arxiv_id="2305.00001"))
    venue = resolver(catalog, dblp).settle(cite(renamed, year=2024), doc)
    assert {old.work_id, venue.work_id} == {"arxiv:2305.00001", "doi:10.18653/rossilw24"}
    keys = {name: catalog.get_work(name).bibtex_key for name in (old.work_id, venue.work_id)}
    seeker = resolver(catalog, dblp, (), (preprint(title=renamed),))
    seeker.prefetch([cite(arxiv_id="2305.00001")])
    result = seeker.settle(cite(arxiv_id="2305.00001"))
    # Resta quello col PDF nel corpus, anche se è arrivato dopo; l'altro è un suo alias.
    assert result.work_id == venue.work_id
    work = catalog.get_work(venue.work_id)
    assert (work.bibtex_key, work.doc_ids) == (keys[venue.work_id], [doc])
    assert catalog.get_work(old.work_id) is None
    assert catalog.resolve_alias(old.work_id) == catalog.resolve_alias(keys[old.work_id]) == (
        venue.work_id)
    assert len(identity.versions(catalog, venue.work_id)) == 3
    assert len(catalog._query("SELECT 1 FROM works")) == 1


def test_merge(catalog):  # noqa: F811
    """Tutto ciò che indicava il lavoro sparito indica l'altro. Senza PDF resta il più vecchio."""
    renamed = conf(title="Hostile Prompts and How to Stop Them")
    doc = sha("a")
    add(catalog, doc)
    reference(catalog, doc, "b0", cite())
    reference(catalog, doc, "b1", cite(renamed.title, year=2024))
    seeker = resolver(catalog, (corr(), renamed))
    venue = seeker.settle(cite(renamed.title, year=2024), refs=[(doc, "b1")]).work_id
    old = seeker.settle(cite(), refs=[(doc, "b0")]).work_id
    assert (old, venue) == ("arxiv:2305.00001", "doi:10.18653/rossilw24")
    key, before = catalog.get_work(old).bibtex_key, catalog.get_work(venue)
    names = aliases(catalog, old) | aliases(catalog, venue) | {old, key}
    with pytest.raises(ZeroDivisionError), catalog.transaction():
        catalog.merge(old, into=venue)
        assert catalog.get_work(venue) == before
        assert aliases(catalog, venue) == names
        assert {tuple(row) for row in catalog._query("SELECT DISTINCT work_id FROM refs")} == {
            (venue,)}
        assert set(identity.versions(catalog, venue)) == {corr(), renamed}
        1 / 0  # si torna a prima: sotto lo fa il resolver
    seeker = resolver(catalog, (corr(renamed.title), renamed))
    assert seeker.settle(cite(renamed.title, arxiv_id="2305.00001")).work_id == venue
    assert aliases(catalog, venue) == names


NETS = conf("Granite Nets for Everyone", ("Eva Novak",), 2022, "conf/y/Novak22",
            doi="10.18653/rossilw24")  # il DOI è quello di ``conf()``


@pytest.mark.parametrize("first, second", [
    ((cite(), conf()), (cite(NETS.title, NETS.authors, 2022), NETS)),
    ((cite(NETS.title, NETS.authors, 2022), NETS), (cite(), conf()))])
def test_an_identifier_shared_by_mistake_joins_nobody(catalog, first, second):  # noqa: F811
    seeker = resolver(catalog, (conf(), NETS))
    found = seeker.settle(first[0])
    before = catalog.get_work(found.work_id)
    assert before.title == first[1].title
    for query in (second[0], replace(second[0], doi=conf().doi)):
        result = seeker.settle(query)
        assert (result.level, result.reason, len(result.candidates)) == (
            CANDIDATE, R.AMBIGUOUS, 2)
    assert catalog.get_work(found.work_id) == before
    assert identity.versions(catalog, found.work_id) == (first[1],)


def test_a_refresh_joins_nobody_by_mistake(catalog):  # noqa: F811
    """DBLP dà a un preprint l'id di un altro lavoro, già nel catalogo."""
    nets = replace(NETS, doi="10.1000/nets", arxiv_id="2209.00009")
    seeker = resolver(catalog, (corr(), nets))
    works = [seeker.settle(cite()).work_id,
             seeker.settle(cite(nets.title, nets.authors, 2022)).work_id]
    before = [catalog.get_work(work_id) for work_id in works]
    seeker = resolver(catalog, (corr(), replace(nets, arxiv_id="2305.00001")))
    assert [seeker.refresh(work_id) for work_id in works] == [True, True]
    assert [catalog.get_work(work_id) for work_id in works] == before


def test_a_document_removed_in_the_meantime(catalog):  # noqa: F811
    for name, query in (("a", cite()), ("b", cite("Mai scritto da nessuno"))):
        add(catalog, sha(name))
        remove(catalog, sha(name), reason="prova")
        result = resolver(catalog, (corr(),)).settle(query, sha(name))
        assert result.reason is (R.OK_TITLE if name == "a" else R.MISS)
        assert catalog.work_for_doc(sha(name)) is None


def test_merge_only_two_exact_works(catalog):  # noqa: F811
    add(catalog, sha("a"))
    seeker = resolver(catalog, (corr(),))
    work_id = seeker.settle(cite()).work_id
    for one, other in [(work_id, work_id), (doc_work_id(sha("a")), work_id),
                       (work_id, "arxiv:2101.00001")]:
        with pytest.raises(CatalogError, match="si fondono solo"):
            catalog.merge(one, into=other)
    with pytest.raises(CatalogError, match="non si cancella"):
        catalog._execute("DELETE FROM works WHERE work_id = ?", (work_id,))


def test_a_document(catalog):  # noqa: F811
    """Riconosciuto, prende il lavoro vero; se no tiene il provvisorio, con ciò che dice il PDF."""
    known, unknown = sha("a"), sha("b")
    add(catalog, known)
    add(catalog, unknown)
    seeker = resolver(catalog, (corr(), conf()))
    result = seeker.settle(cite(arxiv_id="2305.00001"), known)
    assert catalog.work_for_doc(known) == result.work_id
    assert catalog.get_work(result.work_id).doc_ids == [known]
    assert catalog.resolve_alias(doc_work_id(known)) == result.work_id
    # Un candidato: la chiave DBLP va nel registro, dove la legge «corpus release».
    lone = seeker.settle(cite(authors=("E. Novak", "F. Olsen")), unknown)
    work = catalog.get_work(doc_work_id(unknown))
    assert (work.level, work.title, work.authors, work.year, work.log_id) == (
        CANDIDATE, TITLE, ["E. Novak", "F. Olsen"], 2023, lone.log_id)
    assert detail(catalog, lone.log_id) == {"candidate": "conf/acl/RossiLW24",
                                            "candidates": ["arxiv:2305.00001"]}
    # Senza un titolo resta quello di prima.
    seeker.settle(Query(), unknown)
    assert catalog.get_work(doc_work_id(unknown)).title == TITLE


def test_two_documents_of_the_same_work(catalog):  # noqa: F811
    for name in "ab":
        add(catalog, sha(name))
    seeker = resolver(catalog, (corr(), conf()))
    works = {seeker.settle(query, sha(name)).work_id
             for name, query in (("a", cite()), ("b", cite(arxiv_id="2305.00001")))}
    assert catalog.get_work(works.pop()).doc_ids == sorted([sha("a"), sha("b")]) and not works


@pytest.mark.parametrize("record, kind, fields", [
    (preprint(), "article", {"journal": "{arXiv preprint arXiv:2305.00001}",
                             "eprint": "{2305.00001}",
                             "url": "{https://arxiv.org/abs/2305.00001}"}),
    (article(), "article", {"journal": "{Journal of Barriers}", "doi": "{10.1000/XYZ.1}"}),
    (article(kind="conference"), "inproceedings", {"booktitle": "{Journal of Barriers}"}),
    (article(kind="other", venue=None), "misc", {"year": "{2024}"}),
    (article("Learning $\\ell_{1$ norms", ("Ada {Rossi",), venue="Barriers } and { Nets \\"),
     "article", {"title": r"{Learning \$ell\_1\$ norms}", "author": "{Ada Rossi}",
                 "journal": "{Barriers and Nets}"}),
    (conf(bibtex="@inproceedings{DBLP:conf/acl/RossiLW24,\n  title = {{X}},\n  year = 2024\n}"),
     "inproceedings", {"title": "{{X}}"}),
])
def test_bibtex(record, kind, fields):
    """Chi non è in DBLP ha comunque una voce, in forma canonica e con la chiave del catalogo;
    anche se ha una graffa di troppo."""
    entry = identity.bibtex(record, "Rossi_2024_Marble_abcdef")
    assert canonicalize(entry) == entry
    found_kind, key, found = parse_entry(entry)
    assert (found_kind, key) == (kind, "Rossi_2024_Marble_abcdef")
    assert fields.items() <= found.items()


# ============================================================================
# A caso
# ============================================================================

def _is_named(declared: str, authors: tuple[str, ...]) -> bool:
    """Come in ``_library``: nome e cognome interi, o l'iniziale."""
    first, last = declared.split()
    return any(last == surname and name.startswith(first.rstrip("."))
               for name, surname in (author.split() for author in authors))


def _library(rng: random.Random):
    """Lavori inventati con le loro versioni, e voci che li citano come fa chi scrive."""
    words = ("sieve barrier prompt marble hostile learned filter granite basalt network signal "
             "probe audit shield mirror anchor cipher lattice beacon turbine").split()
    # Pochi nomi e pochi cognomi: due gruppi diversi possono avere le stesse parole.
    names = [f"{first} {last}" for first in ("Ada", "Bo", "Chen", "Dora", "Eva")
             for last in ("Rossi", "Lindqvist", "Wei", "Klein", "Novak")]
    dblp, crossref, arxiv, queries = [], [], [], []
    base = [" ".join(rng.sample(words, 6)) for _ in range(6)]
    for n in range(14):
        # Titoli che si ripetono o differiscono per un numero: i casi pericolosi.
        title = rng.choice([f"Name{n}x: {rng.choice(base)}", rng.choice(base),
                            f"{rng.choice(base)} {n % 3 + 1}"])
        people, year = tuple(rng.sample(names, rng.randint(1, 4))), rng.randint(2018, 2024)
        arxiv_id = f"{year % 100}01.{n:05d}" if rng.random() < 0.7 else None
        versions = []
        if arxiv_id:
            old = title if rng.random() < 0.8 else f"early {title}"
            versions += [corr(old, people, year, arxiv_id)] * (rng.random() < 0.8)
            versions += [preprint(title, people, f"{year}-01-05", arxiv_id)]
        if not arxiv_id or rng.random() < 0.6:
            venue = conf if rng.random() < 0.7 else article
            extra = {"key": f"conf/x/{n}"} if venue is conf else {"doi": f"10.1000/{n}"}
            if rng.random() < 0.1:  # la fonte ha sbagliato il DOI: è quello di un altro
                extra["doi"] = f"10.1000/{rng.randrange(14)}"
            versions += [venue(title, rng.sample(people, len(people)), year + rng.randint(0, 2),
                               **extra)]
        versions = [replace(version, authors=tuple(version.authors)) for version in versions]
        dblp += [v for v in versions if v.source == "dblp"]
        crossref += [v for v in versions if v.source == "crossref"]
        arxiv += [v for v in versions if v.source == "arxiv"]
        for _ in range(4):
            seen = rng.choice(versions)
            shown = people if rng.random() < 0.5 else people[:1]
            if rng.random() < 0.5:
                shown = [name[0] + ". " + name.split()[1] for name in shown]
            query = Query(seen.title, tuple(shown), seen.year)
            if rng.random() < 0.4:
                query = replace(query, arxiv_id=arxiv_id)
            if rng.random() < 0.3 and seen.source != "arxiv":
                query = replace(query, doi=seen.doi)
            if rng.random() < 0.1:  # un id sbagliato
                query = replace(query, arxiv_id=f"{year % 100}01.{rng.randrange(14):05d}")
            if rng.random() < 0.1:
                query = replace(query, authors=())
            queries.append((n, query))
    return dblp, crossref, arxiv, queries


@pytest.mark.parametrize("block", range(4))
def test_nobody_gets_the_work_of_another(tmp_path, block):
    """Qualunque ordine e qualunque guasto: un ESATTO è il lavoro citato, o uno indistinguibile."""
    exacts = 0
    for seed in range(block * 12, block * 12 + 12):
        rng = random.Random(seed)
        dblp, crossref, arxiv, queries = _library(rng)
        truth: dict[int, set[tuple]] = {}
        for n, _ in queries:
            truth.setdefault(n, set())
        rng.shuffle(queries)
        with Catalog(tmp_path / f"{seed}.sqlite", create=True) as catalog:  # noqa: F811
            sources = Crossref(*crossref), Arxiv(*arxiv)
            seeker = Resolver(catalog, Dblp(*dblp), *sources)
            if rng.random() < 0.7:
                seeker.prefetch(query for _, query in queries)
            for n, query in queries:
                if rng.random() < 0.05:
                    rng.choice(sources).failures = 1
                    seeker._failures.clear()  # guasti isolati: tre di fila fermerebbero tutto
                result = seeker.settle(query)
                if result.level is not EXACT:
                    continue
                exacts += 1
                versions = identity.versions(catalog, catalog.resolve_alias(result.work_id))
                # Il lavoro trovato ha una versione con quel titolo e quell'autore.
                assert any(alike(query.title, version.title) >= NEAR for version in versions)
                # (Se l'id scritto e il titolo dicono lo stesso lavoro, l'autore non si chiede.)
                assert result.rule != rules.BY_TITLE or any(
                    _is_named(query.authors[0], version.authors) for version in versions)
                # E le sue versioni sono tutte di un lavoro solo: titoli o id legati, le stesse
                # persone e una pubblicazione per sede.
                assert len(group(versions)) == 1
                assert all(set(one.authors) & set(other.authors) or (
                    title_form(one.title), one.doi) == (title_form(other.title), other.doi)
                           for one in versions for other in versions)
                venues = [(v.source, v.venue) for v in versions if v.kind != "preprint"]
                assert len(venues) == len(set(venues))
                truth[n].add(catalog.resolve_alias(result.work_id))
            rows = catalog._query("SELECT work_id, COUNT(*) AS n FROM versions GROUP BY work_id")
            assert {row["work_id"] for row in rows} == {
                row["work_id"] for row in catalog._query("SELECT work_id FROM works")}
            names = [name for row in rows for name in names_of(
                identity.versions(catalog, row["work_id"]))]
            assert len(names) == len(set(names))  # nessun identificatore in due lavori
    assert exacts > 250


# ============================================================================
# Il comando
# ============================================================================

class Command:
    """``ingest`` e ``resolve`` veri dalla CLI, con GROBID e le fonti finti."""

    def __init__(self, corpus, grobid, monkeypatch, capsys) -> None:  # noqa: F811
        self.corpus, self.grobid, self.capsys = corpus, grobid, capsys
        self.dblp, self.crossref, self.arxiv = Dblp(), Crossref(), Arxiv()
        self.dblp.close = lambda: None
        monkeypatch.setattr(dblp_dump, "DblpIndex", lambda: closing(self.dblp))
        monkeypatch.setattr(crossref_api, "Crossref", lambda http: self.crossref)
        monkeypatch.setattr(arxiv_api, "Arxiv", lambda http: self.arxiv)

    def pdf(self, name: str, query: Query, *cited: Query, together: bool = False) -> str:
        """Un PDF nella cartella: che cosa dice di sé e che cosa cita, ognuno in una frase sua o
        tutti in una (``together``)."""
        marks = [tei_fakes.ref(f"[{n + 1}]", f"b{n}") for n in range(len(cited))]
        said = [" ".join(marks)] if together else marks
        people = "".join(f"<author><persName><surname>{author}</surname></persName></author>"
                         for author in query.authors)
        date = f'<date type="published" when="{query.year}"/>' if query.year else ""
        ids = f'<idno type="arXiv">{query.arxiv_id}</idno>' if query.arxiv_id else ""
        self.grobid.answers[name] = Reply(200, tei_fakes.tei(
            tei_fakes.div("".join(tei_fakes.s(f"Una frase del testo, la {n}. ") for n in range(60))
                          + "".join(tei_fakes.s(f"Ne parla {one}. ") for one in said),
                          head="Introduction", n="1"),
            title=query.title or "",
            header=f"<publicationStmt>{date}</publicationStmt><sourceDesc><biblStruct><analytic>"
                   f"{people}</analytic>{ids}</biblStruct></sourceDesc>",
            bibliography="".join(self._entry(n, one) for n, one in enumerate(cited))))
        return self.corpus.pdf(f"Cat1/{name}.pdf", name)

    @staticmethod
    def _entry(n: int, query: Query) -> str:
        return (f'<biblStruct xml:id="b{n}"><analytic><title level="a">{query.title or ""}</title>'
                + "".join(f"<author><persName><surname>{author}</surname></persName></author>"
                          for author in query.authors)
                + (f'<idno type="arXiv">{query.arxiv_id}</idno>' if query.arxiv_id else "")
                + (f'<idno type="DOI">{query.doi}</idno>' if query.doi else "")
                + f'</analytic><monogr><imprint><date type="published" when="{query.year}"/>'
                f'</imprint></monogr><note type="raw_reference">{query.raw or query.title}</note>'
                + ('<ptr target="https://example.org/pagina"/>' if query is PAGE else "") +
                "</biblStruct>")

    def __call__(self, *args: str) -> tuple[int, str]:
        """``resolve``: codice d'uscita e ciò che ha stampato."""
        self.capsys.readouterr()
        return self.corpus.cli("resolve", *args), self.capsys.readouterr().out

    def asked(self) -> list[tuple]:
        """Le domande fatte in rete dall'ultima volta."""
        found = [*self.crossref.asked, *self.arxiv.asked]
        self.crossref.asked, self.arxiv.asked = [], []
        return found

    def documents(self) -> dict[str, tuple]:
        return {path: (work_id, level) for path, work_id, level in self.corpus.query(
            "SELECT f.path, w.work_id, w.level FROM documents d JOIN document_files f "
            "USING (doc_id) JOIN works w USING (work_id)")}

    def references(self) -> dict[tuple[str, str], tuple]:
        return {(path, ref_id): (work_id, reason) for path, ref_id, work_id, reason in
                self.corpus.query("SELECT f.path, r.ref_id, r.work_id, l.reason FROM refs r JOIN "
                                  "document_files f USING (doc_id) LEFT JOIN resolution_log l "
                                  "USING (log_id)")}

    def log(self) -> int:
        return self.corpus.query("SELECT COUNT(*) FROM resolution_log WHERE source = 'resolve'"
                                 )[0][0]


@pytest.fixture
def command(corpus, grobid, monkeypatch, capsys):  # noqa: F811
    return Command(corpus, grobid, monkeypatch, capsys)


GRANITE = corr("Granite Nets for Everyone", ("Eva Novak",), 2022, "2209.00009")
NET = cite("Granite Nets for Everyone", ("E. Novak",), 2022)
GRANITE_ON_ARXIV = preprint(GRANITE.title, GRANITE.authors, "2022-09-01", "2209.00009")
NOWHERE = cite("Mai scritto da nessuno al mondo", ("F. Olsen",), 2020)
PAGE = Query("Una pagina", (), 2024, raw="Una pagina. https://example.org/pagina")


def test_the_references_that_do_not_change_keep_their_work(command, monkeypatch):
    """Rifatti i passaggi, resta da risolvere solo la voce che adesso dice un'altra cosa."""
    command.pdf("a", cite(arxiv_id="2305.00001"), NET, NOWHERE, cite(), PAGE)
    command.dblp.records, command.arxiv.records = [corr(), GRANITE], [preprint(), GRANITE_ON_ARXIV]
    assert command.corpus.ingest() == 0 and command()[0] == 0
    before = command.references()
    assert [work_id for work_id, _ in before.values()] == [
        "arxiv:2209.00009", None, "arxiv:2305.00001", None]
    monkeypatch.setattr(passages, "RULES", passages.RULES + 1)
    assert command.corpus.ingest() == 0 and command.references() == before

    def untried() -> int:
        with Catalog(cfg.settings.catalog.path) as catalog:
            return resolution.untried(catalog)

    assert untried() == 0
    command.pdf("a", cite(arxiv_id="2305.00001"), NOWHERE, NET, cite(year=2021))  # stesso PDF
    command.corpus.forget_tei()
    assert command.corpus.ingest("--force") == 0
    assert command.references() == {
        ("Cat1/a.pdf", "b0"): (None, "ALONE"),
        ("Cat1/a.pdf", "b1"): ("arxiv:2209.00009", "OK_TITLE"),
        ("Cat1/a.pdf", "b2"): (None, None)}
    assert untried() == 1 and command()[0] == 0 and untried() == 0


def test_command(command):
    """I documenti e ciò che citano: una domanda sola per ciò che è uguale, a video solo numeri."""
    command.pdf("a", cite(arxiv_id="2305.00001"), NET, NOWHERE)
    command.pdf("b", NOWHERE, NET, cite(), NOWHERE)
    command.dblp.records = [corr(), conf(), GRANITE]
    command.arxiv.records = [preprint(), GRANITE_ON_ARXIV]
    assert command.corpus.ingest() == 0
    code, out = command("--run-id", "r")[0], None
    assert code == 2  # le opzioni globali vengono prima del comando
    code, out = command()
    assert code == 0
    assert command.documents() == {
        "Cat1/a.pdf": ("arxiv:2305.00001", EXACT.value),
        "Cat1/b.pdf": (doc_work_id(sha("b")), UNKNOWN.value)}
    assert command.references() == {
        ("Cat1/a.pdf", "b0"): ("arxiv:2209.00009", "OK_TITLE"),
        ("Cat1/a.pdf", "b1"): (None, "MISS"),
        ("Cat1/b.pdf", "b0"): ("arxiv:2209.00009", "OK_TITLE"),
        ("Cat1/b.pdf", "b1"): ("arxiv:2305.00001", "OK_TITLE"),
        ("Cat1/b.pdf", "b2"): (None, "MISS")}
    assert command.log() == 5  # due documenti e tre voci diverse
    assert [line.split() for line in out.splitlines() if line.startswith("  ")] == [
        ["ESATTO", "OK_ARXIV", "1"], ["NON_RISOLTO", "MISS", "1"],
        ["ESATTO", "OK_TITLE", "3"], ["NON_RISOLTO", "MISS", "2"]]
    assert "Documenti: 2" in out and "Voci: 5" in out
    for private in ("Granite", "Marble", "Rossi", "2305", "conf/"):
        assert private not in out
    # Chi è già risolto, o cercato senza trovarlo, non si cerca più.
    # Ad arXiv, tutto insieme: prima per i documenti, poi per le voci.
    assert [question for question in command.asked() if question[0] == "ids"] == [
        ("ids", "2305.00001"), ("ids", "2209.00009")]
    assert command() == (0, out) and not command.asked() and command.log() == 5
    # Il manifest dice con quale DBLP.
    start = json.loads(max(Path(cfg.settings.output.base_dir).glob(
        "runs/resolve-*/manifest.json")).read_text())["starts"][-1]
    assert start["services"] == {"dblp": "d1", "resolve": rules.RULESET}
    # Il catalogo rimane buono per chi lo usa dopo.
    assert command.corpus.cli("corpus", "verify") == 0


def test_a_retracted_paper_leaves_the_corpus(command, monkeypatch, caplog):
    """Lui solo; se una persona lo rimette, resta."""
    command.pdf("a", cite(doi="10.1000/xyz.1"), NET)
    command.pdf("b", cite("Granite Nets for Everyone", ("Novak",), 2022, arxiv_id="2209.00009"))
    command.crossref.records, command.arxiv.records = [article()], [GRANITE_ON_ARXIV]
    assert command.corpus.ingest() == 0
    with monkeypatch.context() as patch:
        patch.setattr(Crossref, "retracted", lambda self, dois: self.down())
        assert command()[0] == 0 and set(command.corpus.status().values()) == {"done"}
    assert "Non si sa se fra 1 lavori ce ne sono di ritirati" in caplog.text
    command.crossref.gone = {"10.1000/xyz.1"}
    assert command()[0] == 0 and command.corpus.status() == {"a": "excluded", "b": "done"}
    assert f"ritirato: {TITLE} (doi:10.1000/xyz.1)" in caplog.text
    pdf = str(command.corpus.root / "Cat1/a.pdf")
    assert command.corpus.cli("corpus", "add", pdf, "--reason", "serve") == 0
    assert command.corpus.ingest() == 0 and command()[0] == 0
    assert command.corpus.status() == {"a": "done", "b": "done"}


def test_a_title_that_grobid_did_not_read(command, monkeypatch):
    """Lo dicono le prime pagine. Con regole nuove si riprova chi non aveva un lavoro certo, e lui
    solo."""
    unread = replace(cite("", ("Rossi",), 2024), doi="10.1000/xyz.1")
    monkeypatch.setattr(resolution, "acquisitions", lambda _: {
        sha(name): Acquisition("search", record={"doi": "10.1000/xyz.1"}) for name in "ab"})
    command.pdf("a", unread)
    command.pdf("b", cite(arxiv_id="2305.00001"))
    command.dblp.records, command.crossref.records = [corr()], [article("Barriers That Hold")]
    said = {b"a": "Barriers that hold\nMario Bianchi"}
    monkeypatch.setattr(opening, "first_pages", lambda content: said.get(content, ""))
    assert command.corpus.ingest() == 0 and command()[0] == 0
    assert command.documents()["Cat1/a.pdf"][1] == CANDIDATE.value and command.log() == 2
    said[b"a"] = "Barriers that hold\nAda Rossi"
    assert command()[0] == 0 and command.log() == 2
    monkeypatch.setattr(rules, "RULESET", "nuove")
    monkeypatch.setattr(resolution, "RULESET", "nuove")
    assert command()[0] == 0 and command.log() == 3
    assert command.documents()["Cat1/a.pdf"] == ("doi:10.1000/xyz.1", EXACT.value)


def test_who_is_cited_once_is_not_looked_for(command):
    """Il survey non lo nomina: si cerca in rete quando lo cita un altro lavoro. Due PDF dello
    stesso ne fanno uno."""
    command.dblp.records = [corr(), GRANITE]
    command.crossref.records = [article("Mai", doi="10.1000/mai")]
    lonely = cite("Mai", year=2024)

    def titles() -> list[tuple]:
        return [question for question in command.asked() if question[0] == "title"]

    command.pdf("a", cite(), lonely)
    command.pdf("b", cite(), lonely)
    command.corpus.ingest()
    code, out = command()
    assert code == 0 and "NON_RISOLTO  ALONE " in out and "le cita un paper solo" in out
    assert {reason for _, reason in command.references().values()} == {"ALONE"} and not titles()
    assert command()[0] == 0 and command.log() == 3 and not titles()
    command.pdf("c", NET, lonely)
    command.corpus.ingest()
    code, out = command()
    assert code == 0 and "ALONE" not in out and titles() == [("title", "Mai", "A. Rossi")]
    assert set(command.references().values()) == {("doi:10.1000/mai", "OK_TITLE")}


def test_a_title_that_the_survey_would_not_name_is_not_looked_for(command):
    """Citato sempre insieme ad altri, non ha due frasi che dicano che cos'è. In rete costa 6
    secondi; ma se lo citano in quattro può essere un paper che manca al corpus. Chi ha il DOI si
    chiede lo stesso, perché sono cento per volta."""
    command.crossref.records = [article("Mai", doi="10.1000/mai"), article("Sale")]
    lonely, named = cite("Mai", year=2024), cite("Sale", year=2024, doi="10.1000/xyz.1")

    def reasons(*names: str) -> set[str]:
        for name in names:
            command.pdf(name, cite(f"Un paper del corpus {name}"), lonely, named, together=True)
        command.corpus.ingest()
        assert command()[0] == 0
        return {reason for (_, ref_id), (_, reason) in command.references().items()
                if ref_id == "b0"}

    def asked() -> bool:
        return ("title", "Mai", "A. Rossi") in command.asked()

    assert reasons("a", "b", "c") == {"ALONE"} and not asked()
    assert set(command.references().values()) >= {("doi:10.1000/xyz.1", "OK_DOI")}
    assert reasons("d") == {"OK_TITLE"}


def test_two_papers_that_speak_of_a_title_are_enough(command):
    command.crossref.records = [article("Mai", doi="10.1000/mai")]
    lonely, other = cite("Mai", year=2024), cite("Altro", year=2024)
    command.pdf("a", cite("Uno"), lonely, other)
    command.pdf("b", cite("Due"), lonely, other, together=True)
    command.corpus.ingest()
    assert command()[0] == 0
    assert {reason for _, reason in command.references().values()} == {"ALONE"}
    command.pdf("c", cite("Tre"), lonely)
    command.corpus.ingest()
    assert command()[0] == 0
    assert [reason for (_, ref_id), (_, reason) in sorted(command.references().items())
            if ref_id == "b0"] == ["OK_TITLE"] * 3


def test_who_has_only_the_title_is_known_from_who_has_the_identifier(command):
    """Prima si chiede chi ha un identificatore; poi per lo stesso titolo non si chiede più. Di un
    omonimo, invece, sì."""
    command.dblp.records, command.crossref.records = [corr(), GRANITE], [article("Sette sale")]
    named, other = cite("Sette sale", arxiv_id="2401.00007"), cite("Sette sale", ("P. Neri",))
    command.arxiv.records = [preprint("Sette sale", arxiv_id="2401.00007")]
    command.pdf("a", cite(), cite("Sette sale"), other)
    command.pdf("b", NET, other, named)
    command.corpus.ingest()
    assert command()[0] == 0
    assert command.references() == {
        ("Cat1/a.pdf", "b0"): ("arxiv:2401.00007", "OK_TITLE"),
        ("Cat1/a.pdf", "b1"): (None, "AUTHOR_MISMATCH"),
        ("Cat1/b.pdf", "b0"): (None, "AUTHOR_MISMATCH"),
        ("Cat1/b.pdf", "b1"): ("arxiv:2401.00007", "OK_ARXIV")}
    assert [question for question in command.asked() if question[0] == "title"] == [
        ("title", "Sette sale", "P. Neri")]


@pytest.mark.parametrize("later", [False, True])
def test_a_work_of_the_corpus_is_known_even_if_one_paper_cites_it(command, later):
    """Anche se il suo PDF arriva dopo che la voce si era lasciata da parte."""
    command.dblp.records, command.crossref.records = [corr()], [article("Sale a sette")]
    command.pdf("a", cite(), cite("Sale a sette", year=2024))
    if later:
        command.corpus.ingest()
        assert command()[0] == 0
        assert command.references() == {("Cat1/a.pdf", "b0"): (None, "ALONE")}
    command.pdf("b", cite("Sale a sette", year=2024))
    command.corpus.ingest()
    assert command()[0] == 0
    assert command.references() == {("Cat1/a.pdf", "b0"): ("doi:10.1000/xyz.1", "OK_TITLE")}


def test_command_tries_again_after_a_fault(command):
    """Vale per un documento e per una voce; gli altri esiti non si rifanno."""
    command.pdf("a", cite(), NET, NOWHERE)
    command.pdf("b", NET, NOWHERE)
    command.dblp.records = [GRANITE]
    command.crossref.records = [article()]
    command.corpus.ingest()
    command.crossref.failures = 2
    code, out = command()
    assert code == 1 and "Da riprovare per un guasto di rete: 3" in out  # un documento e due voci
    assert command.documents()["Cat1/a.pdf"][1] == UNKNOWN.value
    assert command.references()["Cat1/a.pdf", "b1"] == (None, "ERROR_NET")
    before = command.log()
    code, out = command()
    assert code == 0 and "riprovare" not in out
    assert command.documents()["Cat1/a.pdf"] == ("doi:10.1000/xyz.1", EXACT.value)
    assert command.references()["Cat1/a.pdf", "b1"] == (None, "MISS")
    assert command.log() == before + 2


def test_the_date_comes_when_arxiv_is_back(command):
    """arXiv è giù, ma a DBLP il lavoro lo si trova lo stesso: gli manca solo la data."""
    command.pdf("a", cite())
    command.dblp.records = [corr(), conf()]
    command.arxiv.records, command.arxiv.failures = [preprint()], 1
    command.corpus.ingest()
    sql = "SELECT first_public_date, abstract, venue FROM works"
    assert command()[0] == 0
    assert command.corpus.query(sql) == [(None, None, "ACL")]
    assert command()[0] == 0
    assert command.corpus.query(sql) == [("2023-05-02", "Un riassunto.", "ACL")]
    command.asked()
    assert command()[0] == 0 and not command.asked()


def test_new_questions_come_before_those_that_always_fail(command):
    refused = [cite(f"{word} senza traccia in nessun archivio", ("F. Olsen",), 2020)
               for word in ("Uno", "Quattro", "Diciassette")]
    command.pdf("a", cite(), *refused)
    command.pdf("c", NET, *refused)
    command.dblp.records = [corr(), GRANITE]
    command.corpus.ingest()
    command.crossref.failures = 99
    assert command()[0] == 3
    assert command.pdf("g", NOWHERE, NET) > sha("a")  # per ``doc_id`` verrebbe dopo
    command.corpus.ingest()
    assert command()[0] == 3
    assert command.references()["Cat1/g.pdf", "b0"] == ("arxiv:2209.00009", "OK_TITLE")


def test_new_documents_come_before_those_that_always_fail(command):
    for name in "bcd":
        command.pdf(name, cite(f"Senza traccia {name * 12}", ("F. Olsen",), 2020))
    command.dblp.records = [corr()]
    command.corpus.ingest()
    command.crossref.failures = 99
    assert command()[0] == 3
    assert command.pdf("g", cite()) > max(map(sha, "bcd"))
    command.corpus.ingest()
    assert command()[0] == 3
    assert command.documents()["Cat1/g.pdf"] == ("arxiv:2305.00001", EXACT.value)


def test_two_entries_with_other_authors_are_two_questions(command):
    command.pdf("a", NOWHERE, cite(), cite(authors=("A. Rossi", "E. Novak", "F. Olsen")))
    command.dblp.records = [corr()]
    command.corpus.ingest()
    command()
    assert command.references() == {("Cat1/a.pdf", "b0"): ("arxiv:2305.00001", "OK_TITLE"),
                                    ("Cat1/a.pdf", "b1"): (None, "ALONE")}


def test_counts_tell_what_happened_to_each_document(command):
    """Il motivo è del documento, non di chi aveva già citato lo stesso lavoro; chi non è più
    ingerito non conta."""
    command.pdf("a", NOWHERE, cite())
    command.dblp.records = [corr()]
    command.corpus.ingest()
    command.crossref.failures = 1
    code, out = command()
    assert code == 1
    b = command.pdf("b", cite(arxiv_id="2305.00001"))
    command.grobid.answers["a"] = Reply(500, "[BAD_INPUT_DATA] x")
    command.corpus.forget_tei()
    assert command.corpus.ingest("--force") == 1 and b
    code, out = command()
    assert "Documenti: 1" in out and "OK_ARXIV" in out.split("Voci")[0]
    assert code == 0


def test_dates_for_cleanup_do_not_get_worse(command, monkeypatch):
    """L'anno di DBLP non prende il posto della data intera della ricerca: ``cleanup`` cancella."""
    doc_id = command.pdf("a", cite(year=2024))
    command.dblp.records = [conf()]
    command.corpus.ingest()
    monkeypatch.setattr(documents, "acquisitions", lambda catalog: {
        doc_id: Acquisition(via="search", record={"published": "2023-11-20"})})
    command()
    with Catalog(cfg.settings.catalog.path) as cat:
        assert documents.publication_dates(cat) == {"Cat1/a.pdf": "2023-11-20"}


def test_command_stops_when_a_source_is_down_and_goes_on_later(command):
    lost = [cite(f"{word} senza traccia in nessun archivio", ("F. Olsen",), 2020)
            for word in ("Uno", "Quattro", "Diciassette", "Ventitre", "Cinquanta")]
    command.pdf("a", cite(), *lost)
    command.pdf("b", NET, *lost)
    command.dblp.records = [corr(), GRANITE]
    command.corpus.ingest()
    command.crossref.failures = 99
    assert command()[0] == 3
    assert command.documents()["Cat1/a.pdf"][1] == EXACT.value
    assert sorted(str(reason) for _, reason in command.references().values()) == [
        "ERROR_NET"] * 4 + ["None"] * 6
    command.crossref.failures = 0
    assert command()[0] == 0
    assert {reason for _, reason in command.references().values()} == {"MISS"}


def test_refresh(command):
    """Riprova chi non era riconosciuto e aggiorna gli altri: la chiave non cambia."""
    command.pdf("a", cite(arxiv_id="2305.00001"), NET)
    command.dblp.records = [corr()]
    command.corpus.ingest()
    assert command()[0] == 0
    sql = "SELECT work_id, bibtex_key, venue FROM works WHERE work_id = 'arxiv:2305.00001'"
    (_, key, venue), = command.corpus.query(sql)
    assert venue == "CoRR"
    command.dblp.records = [corr(), conf(), GRANITE]
    command()
    assert command.corpus.query(sql) == [("arxiv:2305.00001", key, "CoRR")]
    code, out = command("--refresh")
    assert code == 0 and "non ha più" not in out
    assert command.corpus.query(sql) == [("arxiv:2305.00001", key, "ACL")]
    assert command.references()["Cat1/a.pdf", "b0"] == ("arxiv:2209.00009", "OK_TITLE")
    # Un refresh che non trova niente di nuovo non scrive niente.
    rows = "SELECT COUNT(*) FROM resolution_log"
    before = command.corpus.query(rows)
    command("--refresh")
    assert command.corpus.query(rows) == before
    # Se DBLP toglie il preprint non cambia ciò che si cita.
    command.dblp.records = [conf(), GRANITE]
    assert "non ha più" not in command("--refresh")[1]
    # Se toglie la versione citata lo si dice; il lavoro resta.
    command.dblp.records = [corr(), GRANITE]
    code, out = command("--refresh")
    assert code == 0 and "Versioni citate che DBLP non ha più: 1" in out
    assert command.corpus.query(sql) == [("arxiv:2305.00001", key, "ACL")]


def test_refresh_can_join_two_works(command):
    """DBLP aggiorna il titolo di un preprint: è quello della conferenza, già nel catalogo."""
    renamed = conf(title="Hostile Prompts and How to Stop Them")
    command.pdf("a", cite(arxiv_id="2305.00001"), cite(renamed.title, year=2024))
    command.dblp.records = [corr(), renamed]
    command.corpus.ingest()
    command()
    assert command.references()["Cat1/a.pdf", "b0"][0] == "doi:10.18653/rossilw24"
    command.dblp.records = [corr(renamed.title), renamed]
    assert command("--refresh")[0] == 0
    assert command.corpus.query("SELECT work_id FROM works") == [("arxiv:2305.00001",)]
    assert command.references()["Cat1/a.pdf", "b0"][0] == "arxiv:2305.00001"


def test_a_new_ingest_does_not_lose_the_identity(command):
    command.pdf("a", cite(arxiv_id="2305.00001"), NET)
    command.dblp.records = [corr(), GRANITE]
    command.corpus.ingest()
    command()
    found = command.documents(), command.references()
    assert command.corpus.ingest("--force") == 0
    assert command.documents() == found[0]
    command()
    assert (command.documents(), command.references()) == found


def test_what_is_left_out(command):
    """Le pagine web, i documenti tolti dal corpus e quelli non ancora ingeriti."""
    command.pdf("a", cite(), PAGE)
    removed = command.pdf("b", NET, NOWHERE)
    command.grobid.answers["c"] = Reply(500, "[BAD_INPUT_DATA] x")
    command.corpus.pdf("Cat1/c.pdf", "c")
    command.dblp.records = [corr(), GRANITE]
    command.corpus.ingest()
    assert command.corpus.cli("corpus", "remove", removed, "--reason", "prova") == 0
    code, out = command()
    assert code == 0 and command.log() == 1
    assert "Voci: 0" in out


@pytest.mark.parametrize("opening, reason", [(TITLE, "OK_ARXIV"), ("Tutt'altro testo", "LOW_SIM")])
def test_a_document_grobid_cannot_read(command, monkeypatch, opening, reason):
    """Dice chi è con l'id della ricerca che l'ha trovato, se il suo testo comincia col titolo."""
    monkeypatch.setattr(cfg.settings.ingestion, "fallback_to_pymupdf", True)
    command.grobid.answers["*"] = Reply(500, "[BAD_INPUT_DATA] x")
    path = command.corpus.root / "Cat1" / "a.pdf"
    path.parent.mkdir()
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((40, 60), "\n".join([
            opening, "Ada Rossi, Bo Lindqvist", *(f"Una riga del testo di questo lavoro, la {n}." for n in range(55))]),
            fontsize=8)
        pdf.save(path)
    doc_id = doc_id_of(path)
    command.dblp.records = [corr()]
    assert command.corpus.ingest() == 0
    monkeypatch.setattr(resolution, "acquisitions", lambda catalog: {
        doc_id: Acquisition(via="search", record={
            "arxiv_id": "2305.00001", "doi": None, "published": "2023-05-02"})})
    assert command()[0] == 0
    assert command.corpus.query("SELECT reason FROM resolution_log WHERE source = 'resolve'") == [
        (reason,)]


def test_the_identifier_of_the_pdf_comes_first(command, monkeypatch):
    """Quello della ricerca vale solo se il PDF non ne ha uno; l'anno solo se manca."""
    asked = []
    monkeypatch.setattr(Resolver, "find",
                        lambda self, query: asked.append(query) or rules.Verdict(R.MISS))
    ids = {command.pdf("a", cite(arxiv_id="2305.00001")): None,
           command.pdf("b", cite("Altro", year=None)): None}
    command.corpus.ingest()
    monkeypatch.setattr(resolution, "acquisitions", lambda catalog: {
        doc_id: Acquisition(via="search", record={
            "arxiv_id": "2401.00001", "doi": "10.1/x", "published": "2024-01-02"})
        for doc_id in ids})
    command()
    assert {(q.title, q.arxiv_id, q.doi, q.year) for q in asked} == {
        (TITLE, "2305.00001", None, 2023), ("Altro", "2401.00001", "10.1/x", 2024)}


@pytest.mark.parametrize("printed, found, reason", [
    ("2305.00001", "2305.00001", "OK_ARXIV"), ("2305.00001", "2305.00001v2", "OK_ARXIV"),
    (None, "2305.00001", "LOW_SIM"), ("2305.00001", "2401.00001", "LOW_SIM"),
    ("2305.00001", None, "LOW_SIM")])
def test_a_pdf_whose_title_has_changed(command, monkeypatch, printed, found, reason):
    """Lo si riconosce dagli autori se porta stampato l'id con cui la ricerca lo ha trovato. Senza,
    può essere un altro PDF: il file non viene sempre da arXiv."""
    doc_id = command.pdf("a", cite("Come si chiamava prima", PEOPLE, arxiv_id=printed))
    command.dblp.records = [corr()]
    command.corpus.ingest()
    monkeypatch.setattr(resolution, "acquisitions", lambda catalog: {
        doc_id: Acquisition(via="search", record={"arxiv_id": found, "doi": None,
                                                  "published": None})})
    assert command()[0] == 0
    assert command.corpus.query("SELECT reason FROM resolution_log WHERE source = 'resolve'") == [
        (reason,)]


def test_command_without_index_or_with_the_catalog_in_use(corpus, capsys):  # noqa: F811
    corpus.pdf("Cat1/a.pdf")
    assert corpus.ingest() == 0
    assert corpus.cli("resolve") == 3  # nessun indice di DBLP
    assert "dblp_dump" in "".join(capsys.readouterr())
    with Catalog(cfg.settings.catalog.path) as cat, documents.exclusive(cat):
        assert corpus.cli("resolve") == 1


def test_the_network_never_waits_inside_a_transaction(command, monkeypatch):
    """Chi aspetta una fonte non tiene fermi gli altri comandi."""
    command.pdf("a", cite(), NOWHERE)
    command.corpus.ingest()
    real = Crossref._ask

    def ask(self, *question):
        with Catalog(cfg.settings.catalog.path) as other, other.transaction():
            pass
        return real(self, *question)

    monkeypatch.setattr(Crossref, "_ask", ask)
    assert command()[0] == 0 and command.asked()


# ============================================================================
# corpus release: la bibliografia dei lavori riconosciuti
# ============================================================================

def test_the_bibliography_of_the_release(command, tmp_path):
    """Ciò che ``resolve`` ha riconosciuto, dal PDF alla voce che l'export accetta."""
    official = conf(venue="ACL@Home", bibtex=(
        "@inproceedings{DBLP:conf/acl/RossiLW24,\n  author = {Ada Rossi and Bo Lindqvist},\n"
        "  title = {Marble Sieve: {LLM}s in {ACL@Home}},\n  editor = {Zo\u00eb \u0141},\n"
        "  year = {2024}\n}"))
    journal = article("Quarry Locks for Shared Models", ("Ida Berg",), doi="10.1000/quarry.7")
    alone = preprint("Slate Doors Seldom Close", ("Lu Yang",), arxiv_id="2404.00004",
                     published="2024-04-01")
    left_out = corr("Shale Walls and Other Stories", ("Noor Haddad",), 2022, "2208.00008")
    command.dblp.records = [official, corr(), left_out, GRANITE]
    command.crossref.records, command.arxiv.records = [journal], [alone]
    command.pdf("a", cite(arxiv_id="2305.00001"), NET)  # NET si cita, ma non è nel corpus
    command.pdf("a2", cite())
    command.pdf("b", cite(journal.title, ("I. Berg",), 2024, doi=journal.doi))
    command.pdf("c", cite(alone.title, ("L. Yang",), 2024, arxiv_id="2404.00004"))
    command.pdf("d", NOWHERE)
    command.pdf("e", cite(left_out.title, ("N. Haddad",), 2022))

    def untried() -> int:
        with Catalog(cfg.settings.catalog.path) as catalog:
            return resolution.untried(catalog)

    assert command.corpus.ingest() == 0 and untried() == 6
    assert command()[0] == 0 and untried() == 0
    assert command.corpus.cli("corpus", "remove", str(command.corpus.root / "Cat1/e.pdf"),
                              "--reason", "x") == 0

    folders = [tmp_path / "r1", tmp_path / "r2"]
    for folder in folders:
        assert command.corpus.cli("corpus", "release", "--out", str(folder)) == 0
    assert "references.bib" in command.capsys.readouterr().out
    first, second = ({path.name: path.read_bytes() for path in folder.iterdir()}
                     for folder in folders)
    assert first == second and len(first) == 4
    assert str(tmp_path).encode() not in b"".join(first.values())

    works = {work_id: row for work_id, *row in command.corpus.query(
        "SELECT work_id, bibtex_key, bibtex_sha256, log_id FROM works")}
    manifest = json.loads(first["references_dblp_manifest.json"])
    dblp_url = "https://dblp.org/rec/conf/acl/RossiLW24"
    expected = {
        "arxiv:2305.00001": (official, "d1", dblp_url, "conf/acl/RossiLW24", dblp_url,
                             "dblp_dump"),
        "doi:10.1000/quarry.7": (journal, "2026-01-01", "https://doi.org/10.1000/quarry.7", None,
                                 None, "composed_from_record"),
        "arxiv:2404.00004": (alone, "2026-01-01", "https://arxiv.org/abs/2404.00004", None, None,
                             "composed_from_record")}
    assert manifest == {works[work_id][0]: dict(
        verified=True, work_id=work_id, bibtex_sha256=works[work_id][1], ruleset=rules.RULESET,
        log_id=works[work_id][2], source=record.source, title=record.title, doi=record.doi,
        **dict(zip(("release", "url", "dblp_key", "dblp_url", "bibtex_origin"), rest)))
        for work_id, (record, *rest) in expected.items()}

    entries = load_master_bib(folders[0] / "references.bib")
    assert list(entries) == sorted(manifest)
    key = works["arxiv:2305.00001"][0]
    assert entries[key] == canonicalize(official.bibtex.replace("DBLP:conf/acl/RossiLW24", key))
    assert b"% Totale entry citable: 3\n" in first["references.bib"]

    text = " ".join(f"Un risultato [{key}]." for key in manifest)
    assert validate_citation_integrity(text, folders[0] / "references.bib")["passed"]
    with pytest.raises(CitationIntegrityError) as blocked:
        validate_citation_integrity(text, folders[0] / "references.bib", require_dblp=True)
    assert len(blocked.value.report["errors"]) == 2
