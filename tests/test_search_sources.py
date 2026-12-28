"""Le fonti di ``search``: che cosa si chiede a ognuna, e che cosa se ne legge.

Le risposte hanno la forma di quelle vere (dicembre 2026); la rete è finta.
"""

from __future__ import annotations

from urllib.parse import parse_qs

import pytest

from paperhunter.config import settings
from paperhunter.errors import ConfigError
from paperhunter.resolve.records import SourceError
from paperhunter.search.sources import (
    Arxiv,
    HuggingFace,
    OpenAlex,
    SemanticScholar,
    chosen,
    days,
)
from tests.test_resolve_sources import CHALLENGE, entry, feed, net, reply  # noqa: F401  (net)

KEY = "chiave-finta-di-prova"


def asked(net) -> dict[str, str]:
    """I parametri dell'ultima richiesta."""
    return {name: values[0] for name, values in parse_qs(
        net.requests[-1].url.query.decode()).items()}


# ============================================================================
# arXiv
# ============================================================================

def test_arxiv_asks_for_every_word_that_counts_in_order_of_relevance(net):
    with net.open(feed(entry("2401.00001v2"), entry("2401.00002v1", "Another <i>one</i>"))) as http:
        found = Arxiv(http).find('"moisture ingress" in the long-term tests of cells', 20, "", "")
        Arxiv(http).find("lead", 20, "", "")
    assert parse_qs(net.requests[0].url.query.decode()) == {
        "search_query": ['(all:"moisture ingress" AND all:long-term AND all:tests AND all:cells)'],
        "max_results": ["20"], "sortBy": ["relevance"]}
    assert net.times[1] - net.times[0] >= 3
    first, second = found
    assert (first.title, first.abstract, first.authors) == (
        "A Title", "We propose a thing & more.", ["Ashish Vaswani", "Łukasz Kaiser"])
    assert (first.arxiv_id, first.url, first.source, f"{first.published_date:%Y-%m-%d}") == (
        "2401.00001", "https://arxiv.org/abs/2401.00001", "arxiv", "2017-06-12")
    assert second.arxiv_id == "2401.00002"


def test_arxiv_words_are_whole(net):
    """A pezzi («PM2», «5», «s») arXiv non trova più niente."""
    with net.open(feed()) as http:
        Arxiv(http).find("PM2.5 exposure in Alzheimer\u2019s disease, a follow-up", 20, "", "")
    assert asked(net)["search_query"] == ("(all:PM2.5 AND all:exposure AND all:Alzheimer's AND "
                                          "all:disease AND all:follow-up)")


def test_arxiv_limits_hold_for_the_whole_question(net, monkeypatch):
    monkeypatch.setattr(settings.search, "arxiv_categories", ["cs.CL", "cs.CR"])
    with net.open(feed()) as http:
        assert Arxiv(http).find("prompt injection", 20, "2025-10-01", "") == []
        assert asked(net)["search_query"] == (
            "(all:prompt AND all:injection) AND (cat:cs.CL OR cat:cs.CR) AND "
            "(submittedDate:[202510010000 TO 299912312359])")
        Arxiv(http).find("x", 20, "", "2025-12-31")
        assert "[199101010000 TO 202512312359]" in asked(net)["search_query"]


def test_arxiv_is_not_asked_a_question_without_words(net):
    with net.open(feed()) as http:
        assert Arxiv(http).find("to be or not to be", 20, "", "") == []
    assert net.requests == []


# ============================================================================
# OpenAlex
# ============================================================================

def place(pdf: str | None, page: str | None = None, kind: str | None = "journal", free=True):
    return {"is_oa": free, "pdf_url": pdf, "landing_page_url": page,
            "source": {"type": kind} if kind else None}


WORK = {
    "id": "https://openalex.org/W1", "doi": "https://doi.org/10.1000/ABC",
    "display_name": "CO<sub>2</sub> &amp; <i>perovskite</i>\n cells", "ids": {},
    "publication_date": "2021-08-20",
    "authorships": [{"author": {"display_name": "Ada Rossi"}}, {"author": {"display_name": None}}],
    "abstract_inverted_index": {"cells": [2, 5], "We": [0], "test": [1], "and": [3], "more": [4]},
    "locations": [place("https://closed.org/1.pdf", free=False), place(None, "https://free.org/1"),
                  place("https://journal.org/1.pdf", "https://journal.org/1"),
                  place("https://arxiv.org/pdf/2101.00001", "http://arxiv.org/abs/2101.00001v2",
                        "repository")]}


def test_openalex_asks_only_for_papers_with_a_free_pdf(net):
    with net.open(reply({"meta": {"count": 1}, "results": [WORK]})) as http:
        (paper,) = OpenAlex(http).find('"perovskite solar cells" humidity', 20, "2020-01-01",
                                       "2021-12-31")
    sent = asked(net)
    assert (sent["search"], sent["per_page"]) == ('"perovskite solar cells" humidity', "20")
    limits = sent["filter"].split(",")
    assert {"is_oa:true", "has_pdf_url:true", "is_retracted:false",
            "from_publication_date:2020-01-01", "to_publication_date:2021-12-31"} < set(limits)
    (kinds,) = [limit for limit in limits if limit.startswith("type:")]
    assert "article" in kinds and "dissertation" not in kinds
    assert (paper.title, paper.abstract) == ("CO2 & perovskite cells",
                                             "We test cells and more cells")
    assert (paper.doi, paper.url) == ("10.1000/abc", "https://doi.org/10.1000/ABC")
    assert paper.authors == ["Ada Rossi"]
    # Prima l'archivio, che il PDF lo dà a chiunque; l'id arXiv è quello della sua pagina.
    assert paper.pdf_urls == ["https://arxiv.org/pdf/2101.00001", "https://journal.org/1.pdf"]
    assert paper.arxiv_id == "2101.00001"


def test_openalex_works_that_cannot_be_downloaded_or_named_are_left_out(net):
    bare = {"id": "https://openalex.org/W2", "doi": None, "display_name": "Bare", "ids": None,
            "publication_date": None, "authorships": None, "abstract_inverted_index": None,
            "locations": [place("https://x.org/2.pdf", kind=None)]}
    with net.open(reply({"results": [WORK | {"locations": WORK["locations"][:2]},
                                     WORK | {"display_name": None}, bare]})) as http:
        (paper,) = OpenAlex(http).find("x", 20, "", "")
    assert (paper.title, paper.url, paper.abstract) == ("Bare", "https://openalex.org/W2", "")


def test_an_article_of_pubmed_central_has_its_page_before_the_other_addresses(net, monkeypatch):
    """È da lì che si scarica: un editore spesso risponde solo a un browser."""
    monkeypatch.setattr(settings, "semantic_scholar_api_key", KEY)
    page = "https://www.ncbi.nlm.nih.gov/pmc/articles/123456"
    with net.open(reply({"results": [WORK | {"ids": {"pmcid": page}}]}), reply({"data": [
            {"title": "A", "url": "https://s2.org/a", "authors": [], "abstract": None,
             "externalIds": {"PubMedCentral": "123456"}, "publicationDate": None,
             "openAccessPdf": None}]})) as http:
        assert OpenAlex(http).find("x", 20, "", "")[0].pdf_urls[0] == page
        assert SemanticScholar(http).find("x", 20, "", "")[0].pdf_urls == [
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC123456"]


def test_the_openalex_key_goes_only_in_the_header(net, monkeypatch):
    monkeypatch.setattr(settings, "openalex_api_key", KEY)
    with net.open(reply({"results": []})) as http:
        OpenAlex(http).find("x", 20, "", "")
    (request,) = net.requests
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    assert KEY not in str(request.url) and KEY.encode() not in net.path.read_bytes()


def test_openalex_out_of_free_questions_says_what_a_key_gives(net, monkeypatch):
    limit = reply("{}", 429, retry_after="60000")
    with net.open(limit) as http:
        with pytest.raises(SourceError, match="OPENALEX_API_KEY nel .env"):
            OpenAlex(http).find("x", 20, "", "")
        monkeypatch.setattr(settings, "openalex_api_key", KEY)
        with pytest.raises(SourceError) as told:
            OpenAlex(http).find("y", 20, "", "")
    assert "OPENALEX_API_KEY" not in str(told.value)
    assert len(net.requests) == 1  # non si insiste con chi chiede di aspettare ore


# ============================================================================
# Semantic Scholar e Hugging Face
# ============================================================================

def test_semantic_scholar(net, monkeypatch):
    monkeypatch.setattr(settings, "semantic_scholar_api_key", KEY)
    work = {"title": "A", "url": "https://s2.org/a", "authors": [{"name": "Ada Rossi"}],
            "abstract": None, "externalIds": {"DOI": "10.1000/A"}, "publicationDate": None,
            "openAccessPdf": {"url": "https://x.org/a.pdf"}}
    preprint = work | {"title": "B", "externalIds": {"ArXiv": "2101.00001"}, "openAccessPdf": None}
    closed = work | {"title": "C", "externalIds": None, "openAccessPdf": {"url": ""}}
    with net.open(reply({"total": 3, "data": [work, preprint, closed]}),
                  reply({"total": 0})) as http:
        first, second = SemanticScholar(http).find('"long-term" tests', 20, "2020-01-01", "")
        sent = asked(net)
        assert SemanticScholar(http).find("none", 20, "", "") == []
    assert (sent["query"], sent["limit"], sent["publicationDateOrYear"]) == (
        "long term tests", "20", "2020-01-01:")
    assert net.requests[0].headers["x-api-key"] == KEY and KEY not in str(net.requests[0].url)
    assert (first.doi, first.pdf_urls) == ("10.1000/a", ["https://x.org/a.pdf"])
    assert (second.arxiv_id, second.pdf_urls) == ("2101.00001", [])


def test_hugging_face_names_the_papers_and_arxiv_describes_them(net):
    page = reply('<a href="/papers/2401.00001">A</a> <a href="/papers/2401.00001#x">A</a>'
                 '<a href="/papers/2401.00002">B</a> <a href="/papers/2401.00003">C</a>')
    with net.open(page, feed(entry("2401.00001v1"), entry("2401.00002v1", "B"))) as http:
        found = HuggingFace(http).find("x", 2, "2017-06-12", "")
        assert HuggingFace(http).find("x", 2, "2017-06-13", "") == []
    assert [(paper.arxiv_id, paper.source) for paper in found] == [
        ("2401.00001", "huggingface"), ("2401.00002", "huggingface")]
    assert asked(net)["id_list"] == "2401.00001,2401.00002"
    with net.open(CHALLENGE) as http, pytest.raises(SourceError):
        HuggingFace(http).find("y", 2, "", "")


# ============================================================================
# Tutte
# ============================================================================

def test_semantic_scholar_slows_down_often_and_for_a_moment(net, monkeypatch):
    monkeypatch.setattr(settings, "semantic_scholar_api_key", KEY)
    with net.open(reply("", 429), reply("", 429), reply(b'{"total": 0}')) as http:
        assert SemanticScholar(http).find("tests", 20, "", "") == []
    assert net.clock.slept == [3, 6]


@pytest.mark.parametrize("source", [Arxiv, OpenAlex, SemanticScholar])
@pytest.mark.parametrize("answer", [
    CHALLENGE, reply("[]"), reply({"results": ["x"], "data": ["x"]}),
    reply({"results": [{"id": "W"}], "data": [{"title": "A"}]}), reply("no", 403)],
    ids=["anti-bot", "un-elenco", "voci-di-testo", "voci-senza-campi", "403"])
def test_an_unexpected_answer_is_a_source_that_does_not_answer(net, monkeypatch, source, answer):
    """Mai «nessun paper»: chi cerca crederebbe che non ce ne siano."""
    monkeypatch.setattr(settings, "semantic_scholar_api_key", KEY)
    with net.open(answer) as http, pytest.raises(SourceError):
        source(http).find("x", 20, "", "")


def test_the_same_question_is_asked_once_a_day(net):
    with net.open(reply({"results": []})) as http:
        for _ in range(2):
            OpenAlex(http).find("x", 20, "", "")
        assert len(net.requests) == 1
        net.clock.now += 86401
        OpenAlex(http).find("x", 20, "", "")
    assert len(net.requests) == 2


def test_the_sources_of_the_config(net, monkeypatch, caplog):
    names = ["arxiv", "openalex", "semantic_scholar", "arxiv"]
    monkeypatch.setattr(settings.search, "sources", names)
    with net.open(feed()) as http:
        with caplog.at_level("INFO"):
            assert [source.NAME for source in chosen(http)] == ["ArXiv", "OpenAlex"]
        assert "SEMANTIC_SCHOLAR_API_KEY" in caplog.text
        monkeypatch.setattr(settings, "semantic_scholar_api_key", KEY)
        assert [source.NAME for source in chosen(http)] == [
            "ArXiv", "OpenAlex", "Semantic Scholar"]
        monkeypatch.setattr(settings, "semantic_scholar_api_key", "")
        monkeypatch.setattr(settings.search, "sources", ["semantic_scholar"])
        with pytest.raises(ConfigError, match="SEMANTIC_SCHOLAR_API_KEY"):
            chosen(http)


@pytest.mark.parametrize("first, last, limits", [
    (None, None, ("", "")), ("2025-10", "2025-10", ("2025-10-01", "2025-10-31")),
    ("2025-10-05", "2028-02", ("2025-10-05", "2028-02-29"))])
def test_a_month_is_all_its_days(first, last, limits):
    assert days(first, last) == limits
