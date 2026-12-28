"""Le fonti del resolver: DBLP dal dump, Crossref, arXiv e il trasporto comune.

Il mini-dump e le risposte hanno la forma di quelle vere (record e feed noti, dicembre 2026). Rete
e attese sono finte: ``httpx.MockTransport`` e ``Clock``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import sys
from pathlib import Path
from urllib.parse import parse_qs, unquote

import httpx
import pytest

from paperhunter.catalog.bibtex import canonicalize
from paperhunter.config import settings
from paperhunter.errors import ConfigError, DataError, IndexNotReady, InfraError
from paperhunter.models import ReasonCode
from paperhunter.resolve.records import SourceError, plain, title_form
from paperhunter.resolve.sources import dblp_dump
from paperhunter.resolve.sources.arxiv import Arxiv
from paperhunter.resolve.sources.crossref import Crossref
from paperhunter.resolve.sources.dblp_dump import DblpIndex, build_index
from paperhunter.resolve.sources.http import Http

# ============================================================================
# Il mini-dump
# ============================================================================

DTD = b"""<!ENTITY % field "author|editor|title|booktitle|pages|year|journal|volume|number|url|ee|
publisher|note|crossref|isbn|series|school">
<!ELEMENT dblp (article|inproceedings|proceedings|book|incollection|phdthesis|www|data)*>
<!ELEMENT article (%field;)*>
<!ATTLIST article key CDATA #REQUIRED mdate CDATA #IMPLIED publtype CDATA #IMPLIED>
<!ENTITY % titlecontents "#PCDATA|sub|sup|i|tt|ref">
<!ELEMENT title (%titlecontents;)*>
<!ENTITY uuml "&#252;" ><!ENTITY Uuml "&#220;" ><!ENTITY eacute "&#233;" ><!ENTITY oslash "&#248;">
"""

BERT = "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"

RECORDS = """
<www mdate="2026-11-30" key="homepages/184/3736"><author>Ashish Vaswani</author>
<title>Home Page</title></www>
<inproceedings mdate="2021-08-06" key="conf/naacl/DevlinCLT19">
<author orcid="0000-0001-2345-6789">Jacob Devlin</author><author>Ming-Wei Chang</author>
<author>Kenton Lee 0001</author><author>Kristina Toutanova</author>
<title>BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.</title>
<pages>4171-4186</pages><year>2019</year><booktitle>NAACL-HLT (1)</booktitle>
<ee type="oa">https://doi.org/10.18653/v1/n19-1423</ee>
<ee>https://aclanthology.org/N19-1423/</ee>
<crossref>conf/naacl/2019-1</crossref><url>db/conf/naacl/naacl2019-1.html#DevlinCLT19</url>
</inproceedings>
<proceedings mdate="2022-01-01" key="conf/naacl/2019-1"><editor>Jill Burstein</editor>
<editor>Christy Doran 0002</editor><editor>Thamar Solorio</editor>
<title>Proceedings of the 2019 Conference of the NAACL &amp; HLT, June 2-7, 2019.</title>
<booktitle>NAACL-HLT (1)</booktitle><publisher>Association for Computational Linguistics</publisher>
<series href="db/series/x/index.html">Lecture Notes in X</series><volume>11_7</volume>
<year>2020</year><isbn>978-1-950737-13-0</isbn></proceedings>
<article publtype="informal" mdate="2018-10-15" key="journals/corr/abs-1810-04805">
<author>Jacob Devlin</author><author>Ming-Wei Chang</author><author>Kenton Lee 0001</author>
<author>Kristina Toutanova</author>
<title>BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.</title>
<year>2018</year><volume>abs/1810.04805</volume><journal>CoRR</journal>
<ee type="oa">https://doi.org/10.48550/arXiv.1810.04805</ee></article>
<article publtype="informal" mdate="2018-08-13" key="journals/corr/cs-CL-0205028">
<author>Edward Loper</author><author>Steven Bird</author>
<title>NLTK: The Natural Language Toolkit</title><year>2002</year>
<volume>cs.CL/0205028</volume><journal>CoRR</journal>
<ee type="oa">https://arxiv.org/abs/cs/0205028</ee></article>
<inproceedings mdate="2019-07-25" key="journals/corr/KingmaB14"><author>Diederik P. Kingma</author>
<author>Jimmy Ba</author><title>Adam: A Method for Stochastic Optimization.</title>
<year>2015</year><booktitle>ICLR (Poster)</booktitle>
<ee type="oa">http://arxiv.org/abs/1412.6980v9</ee><crossref>conf/iclr/2015</crossref>
</inproceedings>
<article publtype="informal withdrawn" mdate="2024-02-02" key="journals/corr/abs-2401-00001">
<author>Ann Other</author><title>A Withdrawn Paper on Prompt Injection.</title><year>2024</year>
<volume>abs/2401.00001</volume><journal>CoRR</journal>
<ee type="oa">https://doi.org/10.48550/arXiv.2401.00001</ee></article>
<article mdate="2020-01-01" key="journals/x/MullerO20"><author>J&uuml;rgen M&uuml;ller 0002</author>
<author>S\xf8ren &Oslash;rsted</author>
<title>&Uuml;ber <i>Caf&eacute;</i> &amp; CO<sub>2</sub>: R&#38;D
 in <tt>GPT-4</tt> &#8211; 50% off.</title>
<pages>1-12</pages><year>2020</year><volume>7</volume><journal>J. X_Y</journal><number>3</number>
<ee>https://doi.org/10.1002/(SICI)1097-0258(1998)17:15%3C1661::AID-SIM968%3E3.0.CO;2-2</ee>
</article>
<article mdate="2020-01-01" key="journals/a/Church11"><author>Kenneth Church</author>
<title>Language Models.</title><year>2011</year><journal>A</journal>
<ee>https://doi.org/10.1000/A</ee></article>
<article mdate="2020-01-01" key="journals/b/Hiemstra09"><author>Djoerd Hiemstra</author>
<title>Language Models.</title><year>2009</year><volume>5</volume><journal>B</journal>
<crossref>conf/naacl/2019-1</crossref></article>
<article publtype="informal" mdate="2020-01-01" key="journals/corr/abs-0704-0002">
<author>A B</author><title>Sparsity Certifying Graph Decompositions.</title><year>2007</year>
<volume>abs/0704.0002</volume><journal>CoRR</journal></article>
<article mdate="2020-01-01" key="journals/c/L23"><author>A B</author><title>LLM.</title>
<year>2023</year><journal>C</journal></article>
<article mdate="2020-01-01" key="journals/d/R24"><author>A B</author>
<title>&#1054;&#1073;&#1079;&#1086;&#1088; LLM.</title><year>2024</year><journal>D</journal>
</article>
<inproceedings publtype="informal" mdate="2020-01-01" key="conf/w/T20"><author>A B</author>
<title>Notes for a Tutorial.</title><year>2020</year><booktitle>W</booktitle>
<pages>3-4</pages></inproceedings>
<phdthesis mdate="2020-01-01" key="phd/P20"><author>A B</author><title>A Thesis.</title>
<year>2020</year><school>University of X, Y</school></phdthesis>
<incollection mdate="2020-01-01" key="books/sp/I20"><author>A B</author><title>A Chapter.</title>
<year>2020</year><booktitle>The Handbook</booktitle><pages>1-2</pages></incollection>
""".replace("&Oslash;", "&#216;")


def dump_bytes(records: str = RECORDS, end: str = "</dblp>\n") -> bytes:
    text = ('<?xml version="1.0" encoding="ISO-8859-1"?>\n<!DOCTYPE dblp SYSTEM "dblp.dtd">\n'
            f"<dblp>\n{records}{end}")
    return gzip.compress(text.encode("latin-1"), mtime=0)


@pytest.fixture
def files(tmp_path):
    """Il mini-dump, il suo DTD e dove va l'indice."""
    (tmp_path / "dblp.xml.gz").write_bytes(dump_bytes())
    (tmp_path / "dblp.dtd").write_bytes(DTD)
    return tmp_path / "dblp.xml.gz", tmp_path / "dblp.dtd", tmp_path / "x" / "dblp.sqlite"


@pytest.fixture
def index(files):
    build_index(*files)
    with DblpIndex(files[2]) as opened:
        yield opened


def keys(records) -> list[str]:
    return [record.key for record in records]


# ============================================================================
# DBLP: costruzione
# ============================================================================

def test_same_dump_same_file_and_release(files, tmp_path, monkeypatch):
    first = build_index(*files)
    monkeypatch.setattr(dblp_dump, "_BLOCK", 100)
    assert build_index(files[0], files[1], tmp_path / "again.sqlite") == first
    assert files[2].read_bytes() == (tmp_path / "again.sqlite").read_bytes()
    # la data più recente è quella di una persona: conta anche se la persona resta fuori
    assert first == f"2026-11-30+{hashlib.sha256(files[0].read_bytes()).hexdigest()[:12]}"
    with DblpIndex(files[2]) as opened:
        assert opened.release == opened.get("journals/c/L23").release == first
        assert opened.get("homepages/184/3736") is None


def test_the_tree_does_not_grow_with_the_dump(files, monkeypatch):
    monkeypatch.setattr(dblp_dump, "_BLOCK", 200)
    with open(files[0], "rb") as file:
        sizes = [len(block[-1].getparent())
                 for block in dblp_dump._elements(dblp_dump._Hashed(file), DTD)]
    assert len(sizes) > 10 and max(sizes) <= 3


def _bad(files, content=None, dtd=None):
    dump, old_dtd, _ = files
    if content is not None:
        dump.write_bytes(content)
    if dtd is not None:
        old_dtd.write_bytes(dtd)


@pytest.mark.parametrize("content, dtd", [
    (dump_bytes()[:-400], None),  # scaricato a metà
    (dump_bytes(end=""), None),  # compresso intero, ma XML incompleto
    (b"<!doctype html><title>Making sure you're not a bot!</title>", None),
    (gzip.compress(b"<html><body>no</body></html>"), None),
    (dump_bytes(records=""), None),
    (None, DTD.replace(b"eacute", b"other")),  # un'entità ignota sparirebbe dal titolo
], ids=["troncato", "xml-a-meta", "anti-bot", "altro-xml", "vuoto", "dtd-di-un-altro"])
def test_bad_dump_is_an_error_and_keeps_the_old_index(files, content, dtd):
    build_index(*files)
    before = files[2].read_bytes()
    _bad(files, content, dtd)
    with pytest.raises(DataError):
        build_index(*files)
    assert files[2].read_bytes() == before
    assert [path.name for path in files[2].parent.iterdir()] == ["dblp.sqlite"]


def test_missing_files(files, tmp_path):
    with pytest.raises(DataError):
        build_index(tmp_path / "none.gz", files[1], files[2])
    with pytest.raises(DataError):
        build_index(files[0], tmp_path / "none.dtd", files[2])


def test_missing_index_says_how_to_build_it(tmp_path):
    with pytest.raises(IndexNotReady, match="paperhunter.resolve.sources.dblp_dump"):
        DblpIndex(tmp_path / "none.sqlite")
    assert not (tmp_path / "none.sqlite").exists()
    (tmp_path / "text.sqlite").write_text("non è un database " * 100)
    with pytest.raises(IndexNotReady):
        DblpIndex(tmp_path / "text.sqlite")


def test_without_dblp_nothing_is_found(monkeypatch):
    """Per un tema che non è di informatica: lo decide la config, un indice perso è un errore."""
    monkeypatch.setattr(settings.resolve, "dblp_index", "")
    with DblpIndex() as empty:
        assert empty.release == "not-used" and empty.get("conf/x/A24") is None
        assert empty.by_title("Attention Is All You Need") == []
        assert empty.by_doi("10.1000/a.1") == empty.by_arxiv("1706.03762") == []


def test_index_of_another_format_is_refused(files, monkeypatch):
    build_index(*files)
    monkeypatch.setattr(dblp_dump, "_FORMAT", dblp_dump._FORMAT + 1)
    with pytest.raises(IndexNotReady, match="formato"):
        DblpIndex(files[2])


def test_command_builds_the_configured_index(files, monkeypatch, capsys):
    monkeypatch.setattr(settings.resolve, "dblp_index", str(files[2]))
    monkeypatch.setattr(sys, "argv", ["dblp_dump", str(files[0]), str(files[1])])
    dblp_dump.main()
    with DblpIndex() as opened:
        assert opened.release in capsys.readouterr().out
    _bad(files, b"")
    with pytest.raises(SystemExit) as exit_:
        dblp_dump.main()
    assert exit_.value.code == 4


# ============================================================================
# DBLP: ricerche
# ============================================================================

def test_record_of_a_conference_paper(index):
    record = index.get("conf/naacl/DevlinCLT19")
    assert (record.source, record.title, record.authors) == (
        "dblp", BERT, ("Jacob Devlin", "Ming-Wei Chang", "Kenton Lee", "Kristina Toutanova"))
    assert (record.year, record.venue, record.kind) == (2019, "NAACL-HLT (1)", "conference")
    assert (record.doi, record.arxiv_id) == ("10.18653/v1/n19-1423", None)
    assert (record.published, record.abstract) == (None, None)


def test_kinds(index):
    kinds = {key: index.get(key).kind for key in (
        "journals/corr/abs-1810-04805", "journals/corr/KingmaB14", "journals/a/Church11",
        "conf/w/T20", "phd/P20", "conf/naacl/2019-1")}
    assert list(kinds.values()) == ["preprint", "conference", "journal", "other", "other", "other"]


@pytest.mark.parametrize("doi", ["10.18653/v1/n19-1423", "10.18653/V1/N19-1423",
                                 "https://doi.org/10.18653/v1/N19-1423",
                                 " http://dx.doi.org/10.18653/v1/n19-1423"])
def test_by_doi_in_any_form(index, doi):
    assert keys(index.by_doi(doi)) == ["conf/naacl/DevlinCLT19"]


def test_by_doi_of_arxiv_escaped_and_wrong(index):
    assert keys(index.by_doi("10.48550/ARXIV.1810.04805")) == ["journals/corr/abs-1810-04805"]
    # il DOI di un preprint che nel dump ha solo il link ad arXiv
    assert keys(index.by_doi("10.48550/arXiv.cs/0205028")) == ["journals/corr/cs-CL-0205028"]
    found = index.by_doi("10.1002/(SICI)1097-0258(1998)17:15<1661::AID-SIM968>3.0.CO;2-2")
    assert keys(found) == ["journals/x/MullerO20"]
    assert found[0].doi == "10.1002/(sici)1097-0258(1998)17:15<1661::aid-sim968>3.0.co;2-2"
    assert index.by_doi("10.18653/v1/n19-1424") == index.by_doi("Devlin 2019") == []


def test_by_arxiv(index):
    corr = index.by_arxiv("1810.04805v2")
    assert keys(corr) == ["journals/corr/abs-1810-04805"]
    assert (corr[0].arxiv_id, corr[0].doi) == ("1810.04805", "10.48550/arxiv.1810.04805")
    old = index.by_arxiv("cs.CL/0205028")
    assert keys(old) == keys(index.by_arxiv("cs/0205028")) == ["journals/corr/cs-CL-0205028"]
    assert (old[0].arxiv_id, old[0].doi) == ("cs/0205028", "10.48550/arxiv.cs/0205028")
    assert keys(index.by_arxiv("0704.0002")) == ["journals/corr/abs-0704-0002"]  # senza link
    # un lavoro di conferenza di cui DBLP dà il link ad arXiv
    assert keys(index.by_arxiv("1412.6980")) == ["journals/corr/KingmaB14"]
    assert index.by_arxiv("9999.99999") == index.by_arxiv("non un id") == []


def test_withdrawn_papers_are_left_out(index):
    assert index.get("journals/corr/abs-2401-00001") is None
    assert index.by_arxiv("2401.00001") == []
    assert index.by_title("A Withdrawn Paper on Prompt Injection") == []


@pytest.mark.parametrize("title", [
    BERT,
    BERT.upper() + ".",
    "BERT: Pre-training of Deep Bidirec-\ntional Transformers for Lan- guage Understanding",
    "8ERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
    "ERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
    "BERT: Pre-training of Deep Bidirectional Transformers for Language Understandlng",
    "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding 1",
    "BERT: Pre-training of Deep Bidirectional Transfomers for Language Understanding",
])
def test_by_title_equal_or_almost(index, title):
    assert keys(index.by_title(title)) == ["conf/naacl/DevlinCLT19", "journals/corr/abs-1810-04805"]


def test_a_single_mistake_anywhere_is_forgiven(index):
    form = title_form(BERT)
    for i in range(len(form)):
        for wrong in (form[:i] + form[i + 1:], form[:i] + "z" + form[i:],
                      form[:i] + "z" + form[i + 1:]):
            assert "conf/naacl/DevlinCLT19" in keys(index.by_title(wrong)), wrong


def test_by_title_does_not_return_half_equal_titles(index):
    assert index.by_title("BERT: Pre-training of Deep Bidirectional Transformers for Image "
                          "Segmentation and Object Detection") == []
    assert index.by_title("Attention Is All You Need") == []


def test_by_title_puts_the_equal_one_first(files):
    titles = {"journals/q/1": "Robust Backdoor Attacks on Language Model.",
              "journals/q/2": "Robust Backdoor Attacks on Language Models."}
    _bad(files, dump_bytes("".join(
        f'<article mdate="2020-01-01" key="{key}"><title>{title}</title><year>2020</year></article>'
        for key, title in titles.items())))
    build_index(*files)
    with DblpIndex(files[2]) as opened:
        assert keys(opened.by_title("Robust backdoor attacks on language models")) == [
            "journals/q/2", "journals/q/1"]


def test_homonymous_titles_are_all_returned(index):
    assert keys(index.by_title("Language models")) == [
        "journals/a/Church11", "journals/b/Hiemstra09"]


def test_titles_in_other_scripts_do_not_match_their_latin_leftovers(index):
    assert keys(index.by_title("LLM")) == ["journals/c/L23"]
    assert index.by_title("Обзор LLM") == index.by_title("大语言模型") == index.by_title("") == []
    assert index.get("journals/d/R24").title == "Обзор LLM"


def test_title_form():
    assert title_form("Über Straße, Søren’s ﬁne 𝐆𝐏𝐓-4!") == "uberstrassesorensfinegpt4"
    assert title_form("μ-Calculus Revisited") == "calculusrevisited"  # un segno su tanti si perde


def test_entities_and_markup(index):
    record = index.get("journals/x/MullerO20")
    assert record.title == "Über Café & CO2: R&D in GPT-4 – 50% off"
    assert record.authors == ("Jürgen Müller", "Søren Ørsted")
    assert index.by_title("Uber Cafe & CO 2: R&D in GPT-4 - 50% off") == [record]


# ============================================================================
# DBLP: BibTeX
# ============================================================================

def test_bibtex_of_a_paper_takes_its_volume_from_the_proceedings(index):
    """Come lo dà DBLP: confrontato una volta, su chiavi a caso, con l'RDF di sparql.dblp.org."""
    assert canonicalize(index.get("conf/naacl/DevlinCLT19").bibtex).splitlines() == [
        "@inproceedings{DBLP:conf/naacl/DevlinCLT19,",
        "  author = {Jacob Devlin and Ming-Wei Chang and Kenton Lee and Kristina Toutanova},",
        "  editor = {Jill Burstein and Christy Doran and Thamar Solorio},",
        "  title = {{BERT}: Pre-training of Deep Bidirectional Transformers for Language Understanding},",
        '  booktitle = {Proceedings of the 2019 Conference of the {NAACL} \\& {HLT}, June 2-7, 2019},',
        "  series = {Lecture Notes in X},",
        "  volume = {11_7},",
        "  pages = {4171--4186},",
        "  publisher = {Association for Computational Linguistics},",
        "  year = {2019},",
        "  doi = {10.18653/V1/N19-1423},",
        "  url = {https://doi.org/10.18653/V1/N19-1423},",
        "}"]
    assert canonicalize(index.get("journals/corr/abs-1810-04805").bibtex).splitlines() == [
        "@article{DBLP:journals/corr/abs-1810-04805,",
        "  author = {Jacob Devlin and Ming-Wei Chang and Kenton Lee and Kristina Toutanova},",
        "  title = {{BERT}: Pre-training of Deep Bidirectional Transformers for Language Understanding},",
        "  journal = {CoRR},",
        "  volume = {abs/1810.04805},",
        "  year = {2018},",
        "  doi = {10.48550/ARXIV.1810.04805},",
        "  url = {https://doi.org/10.48550/ARXIV.1810.04805},",
        "  eprint = {1810.04805},",
        "  eprinttype = {arXiv},",
        "}"]


def test_bibtex_of_an_article_escapes_and_protects(index):
    assert canonicalize(index.get("journals/x/MullerO20").bibtex).splitlines() == [
        "@article{DBLP:journals/x/MullerO20,",
        r"""  author = {J{\"{u}}rgen M{\"{u}}ller and S{\o}ren {\O}rsted},""",
        r"  title = {{\"{U}}ber Caf{\'{e}} \& {CO2}: {R}\&{D} in {GPT}-4 – 50\% off},",
        r"  journal = {J. X\_Y},",
        "  volume = {7},",
        "  number = {3},",
        "  pages = {1--12},",
        "  year = {2020},",
        "  doi = {10.1002/(SICI)1097-0258(1998)17:15<1661::AID-SIM968>3.0.CO;2-2},",
        "  url = {https://doi.org/10.1002/"
        "(SICI)1097-0258(1998)17:15%3C1661::AID-SIM968%3E3.0.CO;2-2},",
        "}",
    ]


def test_bibtex_of_other_records(index):
    old = canonicalize(index.get("journals/corr/cs-CL-0205028").bibtex)
    assert "  volume = {cs.CL/0205028}," in old and "  eprint = {cs/0205028}," in old
    chapter = canonicalize(index.get("books/sp/I20").bibtex)
    assert chapter.startswith("@incollection{") and "booktitle = {The Handbook}" in chapter
    assert "  school = {University of X, Y}," in canonicalize(index.get("phd/P20").bibtex)
    # un articolo che rimanda a degli atti resta un articolo
    article = canonicalize(index.get("journals/b/Hiemstra09").bibtex)
    assert "  volume = {5}," in article and "editor" not in article and "series" not in article
    # atti che nel dump non ci sono: valgono i campi del lavoro
    adam = canonicalize(index.get("journals/corr/KingmaB14").bibtex)
    assert "booktitle = {{ICLR} (Poster)}" in adam and "eprint" not in adam


# ============================================================================
# Trasporto
# ============================================================================

class Clock:
    """Un orologio che va avanti solo quando si dorme."""

    def __init__(self) -> None:
        self.now = 1_797_942_748.0  # 2026-12-22
        self.slept: list[float] = []

    def time(self) -> float:
        return self.now

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        assert seconds > 0 and len(self.slept) < 200
        self.slept.append(seconds)
        self.now += seconds


class Net:
    """Una rete finta: risposte in fila (l'ultima si ripete), richieste e loro istanti."""

    def __init__(self, tmp_path) -> None:
        self.clock, self.path = Clock(), tmp_path / "cache" / "answers.sqlite"
        self.replies: list = []
        self.requests: list[httpx.Request] = []
        self.times: list[float] = []

    def _reply(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        self.times.append(self.clock.now)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if callable(reply):
            reply = reply(request)
        if isinstance(reply, Exception):
            raise reply
        return httpx.Response(reply.status_code, headers=reply.headers, content=reply.content)

    def open(self, *replies) -> Http:
        self.replies = list(replies)
        return Http(self.path, transport=httpx.MockTransport(self._reply), clock=self.clock)


@pytest.fixture
def net(tmp_path, monkeypatch):
    monkeypatch.delenv(settings.resolve.contact_env, raising=False)
    return Net(tmp_path)


@pytest.mark.parametrize("sent, title", [
    ("CO<sub>2</sub> &amp; <i>perovskite</i>\n cells", "CO2 & perovskite cells"),
    ("&lt;p&gt;Back pain in the elderly&lt;/p&gt;", "Back pain in the elderly"),
    ("&lt;b&gt;Dry Needling &lt;/b&gt;&lt;b&gt;in Adults&lt;/b&gt;", "Dry Needling in Adults"),
    ("Rehabilitation &amp;ndash; it&amp;rsquo;s time", "Rehabilitation – it’s time"),
    ("Mean &lt;v&gt; when a < b and c > d", "Mean <v> when a < b and c > d"),
    ('<mml:math xmlns:mml="http://w3.org/M" altimg="s1.svg"><mml:mi>x</mml:mi></mml:math>', "x"),
    ("Half \ud83d", "Half"), (None, "")])
def test_a_text_loses_its_markup_even_if_it_was_written_twice(sent, title):
    assert plain(sent) == title


def reply(content, status: int = 200, **headers: str) -> httpx.Response:
    if isinstance(content, dict):
        content = json.dumps(content)
    return httpx.Response(status, content=content, headers={
        name.replace("_", "-"): value for name, value in headers.items()})


WORK = {
    "publisher": "ACM", "DOI": "10.1145/3605764.3623985", "type": "proceedings-article",
    "title": ["Not What You've Signed Up For"],
    "subtitle": ["Compromising <i>Real</i> Apps &amp; R\n D"],
    "author": [{"given": "Kai", "family": "Greshake", "sequence": "first", "affiliation": []},
               {"name": "The LLM Group", "sequence": "additional", "affiliation": []},
               {"name": " ", "sequence": "additional", "affiliation": []},
               {"family": "Fritz", "sequence": "additional", "affiliation": []}],
    "container-title": ["Proceedings of the 16th ACM Workshop on AI &amp; Security"],
    "issued": {"date-parts": [[2023, 11, 26]]}, "relation": {},
    "abstract": "<jats:title>Abstract</jats:title><jats:p>First.</jats:p><jats:p>x &lt; y</jats:p>",
}


def one(**changes) -> httpx.Response:
    return reply({"status": "ok", "message-type": "work", "message-version": "1.0.0",
                  "message": WORK | changes})


def many(*works: dict) -> httpx.Response:
    return reply({"status": "ok", "message-type": "work-list", "message-version": "1.0.0",
                  "message": {"facets": {}, "total-results": 329, "items": list(works)}})


def entry(arxiv_id: str, title: str = "A\n  Title", extra: str = "") -> str:
    return f"""<entry><id>http://arxiv.org/abs/{arxiv_id}</id><title>{title}</title>
<updated>2023-08-02T00:41:18Z</updated>
<link href="https://arxiv.org/abs/{arxiv_id}" rel="alternate" type="text/html"/>
<summary>  We propose
 a thing &amp; more.</summary><category term="cs.CL" scheme="http://arxiv.org/schemas/atom"/>
<published>2017-06-12T17:57:34Z</published><arxiv:comment>15 pages</arxiv:comment>{extra}
<author><name>Ashish Vaswani</name></author><author><name>Łukasz Kaiser</name></author></entry>"""


def feed(*entries: str, total: int | None = None, per_page: int = 10,
         status: int = 200) -> httpx.Response:
    return reply(f"""<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"
 xmlns:arxiv="http://arxiv.org/schemas/atom" xmlns="http://www.w3.org/2005/Atom">
<id>https://arxiv.org/api/x</id><title>arXiv Query</title><updated>2026-12-22T12:36:47Z</updated>
<opensearch:itemsPerPage>{per_page}</opensearch:itemsPerPage>
<opensearch:totalResults>{len(entries) if total is None else total}</opensearch:totalResults>
<opensearch:startIndex>0</opensearch:startIndex>{"".join(entries)}</feed>""".encode(), status)


def rejected(what: str = "incorrect_id_format_for_cs/0299028", status: int = 400) -> httpx.Response:
    return feed(f"<entry><id>https://arxiv.org/api/errors#{what}</id><title>Error</title>"
                f"<summary>{what}</summary></entry>", status=status)


CHALLENGE = reply("<!doctype html><html><head><title>Making sure you're not a bot!</title></head>"
                  "<body><p>Loading</body></html>", content_type="text/html")
XHTML = reply("<html><body><p>Loading</p></body></html>", content_type="text/html")

ASK = {
    "crossref-doi": lambda http: Crossref(http).by_doi("10.1145/1"),
    "crossref-titolo": lambda http: Crossref(http).by_title("A title", "Rossi"),
    "arxiv-id": lambda http: Arxiv(http).by_ids(["1706.03762"]),
    "arxiv-titolo": lambda http: Arxiv(http).by_title("A title"),
}
GOOD = {"crossref-doi": one(), "crossref-titolo": many(WORK),
        "arxiv-id": feed(entry("1706.03762v7")), "arxiv-titolo": feed(entry("1706.03762v7"))}


@pytest.mark.parametrize("ask", ASK)
@pytest.mark.parametrize("fault, reason, tries", [
    (httpx.ConnectError("giù"), "ERROR_NET", 5),
    (httpx.ReadTimeout("lento"), "ERROR_NET", 5),
    (reply("", 500), "ERROR_NET", 5),
    (reply("Service Unavailable", 503), "ERROR_NET", 5),
    (reply("", 429), "ERROR_RATE", 5),
    (reply("Forbidden", 403), "ERROR_NET", 1),
    (CHALLENGE, "ERROR_NET", 1),
    (XHTML, "ERROR_NET", 1),
    (reply("[]"), "ERROR_NET", 1),
    (reply({"status": "failed", "message": [{"type": "x"}]}), "ERROR_NET", 1),
    (reply(""), "ERROR_NET", 1),
], ids=["connessione", "timeout", "500", "503", "429", "403", "anti-bot", "xhtml", "lista",
        "rifiuto", "vuota"])
def test_a_fault_is_never_a_miss(net, ask, fault, reason, tries):
    with net.open(fault) as http:
        with pytest.raises(SourceError) as error:
            ASK[ask](http)
        assert error.value.reason is ReasonCode(reason)
        assert len(net.requests) == tries
        # e non resta in cache: quando la fonte torna, si vede
        net.replies = [GOOD[ask]]
        assert ASK[ask](http)


def test_missing_is_an_answer(net):
    with net.open(reply("Resource not found.", 404, content_type="text/plain")) as http:
        assert Crossref(http).by_doi("10.1145/1") is None
        assert Crossref(http).by_doi("10.1145/1") is None
        assert len(net.requests) == 1  # anche un «non c'è» si tiene
        # ma un 404 su una ricerca vuol dire che l'indirizzo non va più
        for ask in ("crossref-titolo", "arxiv-id", "arxiv-titolo"):
            with pytest.raises(SourceError):
                ASK[ask](http)
        net.replies = [many()]
        assert Crossref(http).by_title("Altro") == []
        net.replies = [feed()]
        assert Arxiv(http).by_ids(["2399.99999"]) == {}
        assert Arxiv(http).by_title("Altro") == []


def test_many_dois_in_one_request(net):
    """Chi manca nella risposta può non esserci o avere cambiato nome: sta a chi chiede."""
    other = WORK | {"DOI": "10.1000/ALTRO"}
    with net.open(many(WORK, other, WORK | {"DOI": "10.1000/mai-chiesto"})) as http:
        found = Crossref(http).by_dois([
            WORK["DOI"].upper(), "10.1000/altro", "10.1000/a,b", "10.48550/arxiv.1706.03762", "?",
            "10.1000/manca"])
        assert found.keys() == {WORK["DOI"].lower(), "10.1000/altro"}
        assert found["10.1000/altro"].title and Crossref(http).by_dois(["non è un DOI"]) == {}
    [request] = net.requests
    assert request.url.params["filter"] == (
        f"doi:{WORK['DOI'].lower()},doi:10.1000/altro,doi:10.1000/manca")
    assert request.url.params["rows"] == "3"


def test_crossref_tells_who_was_retracted(net):
    def updated(doi: str, *kinds: str) -> dict:
        return {"DOI": doi, "updated-by": [{"type": kind, "source": "x"} for kind in kinds]}

    works = [updated("10.1000/A", "correction", "retraction"), updated("10.1000/b", "erratum"),
             updated("10.1000/c", "withdrawal"), {"DOI": "10.1000/d"}]
    with net.open(many(*works)) as http:
        assert Crossref(http).retracted([one["DOI"] for one in works]) == {"10.1000/a", "10.1000/c"}
        assert Crossref(http).retracted([]) == set()
    [request] = net.requests
    assert request.url.params["select"] == "DOI,updated-by"


def test_retries_wait_longer_each_time(net):
    with net.open(reply("", 500), httpx.ReadTimeout("x"), reply("", 502), one()) as http:
        assert Crossref(http).by_doi("10.1145/1").key == WORK["DOI"]
    assert net.clock.slept == [2, 4, 8]


def test_a_source_that_says_too_many_requests_is_left_alone_for_minutes(net):
    """arXiv frena senza dire per quanto: pochi secondi non bastano."""
    with net.open(reply("Rate exceeded.", 429), reply("Rate exceeded.", 429),
                  reply("Rate exceeded.", 429), reply("Rate exceeded.", 429), feed()) as http:
        assert Arxiv(http).by_title("Uno") == []
    assert net.clock.slept == [30, 60, 120, 120]


@pytest.mark.parametrize("value, wait", [("17", 17), ("Tue, 22 Dec 2026 12:33:05 GMT", 37),
                                         ("1", 2), ("presto", 2)])
def test_retry_after_is_respected(net, value, wait):
    with net.open(reply("", 429, Retry_After=value), one()) as http:
        assert Crossref(http).by_doi("10.1145/1")
    assert net.clock.slept == [wait]


def test_a_long_retry_after_gives_up_until_then(net):
    with net.open(reply("", 503, Retry_After="3600"), one()) as http:
        crossref = Crossref(http)
        for _ in range(2):
            with pytest.raises(SourceError) as error:
                crossref.by_doi("10.1145/1")
            assert error.value.reason is ReasonCode.ERROR_RATE
        assert net.clock.slept == [] and len(net.requests) == 1
        net.clock.now += 3601
        assert crossref.by_doi("10.1145/1")


@pytest.mark.parametrize("contact, doi, title", [("", 0.2, 1.0), ("io@example.org", 0.1, 0.34)])
def test_pauses_of_crossref(net, monkeypatch, contact, doi, title):
    monkeypatch.setenv(settings.resolve.contact_env, contact)
    with net.open(one()) as http:
        crossref = Crossref(http)
        for i in range(3):
            crossref.by_doi(f"10.1145/{i}")
        net.replies = [many()]
        crossref.by_title("Uno")
        crossref.by_title("Due")
    assert net.clock.slept == pytest.approx([doi, doi, doi, title])


def test_pauses_of_arxiv_do_not_hold_the_others(net):
    with net.open(feed()) as http:
        Arxiv(http).by_title("Uno")
        net.replies = [one()]
        Crossref(http).by_doi("10.1145/1")
        assert net.clock.slept == []
        net.replies = [feed()]
        Arxiv(http).by_title("Due")
        assert net.clock.slept == pytest.approx([3])


def test_cache_lasts_as_long_as_configured(net, monkeypatch):
    monkeypatch.setattr(settings.resolve, "cache_days", 10)
    with net.open(one()) as http:
        assert Crossref(http).by_doi("10.1145/1").release == "2026-12-22"
    net.clock.now += 9 * 86400
    with net.open(one(title=["Nuovo"])) as http:  # un altro processo
        kept = Crossref(http).by_doi("10.1145/1")
        assert (kept.release, len(net.requests)) == ("2026-12-22", 1)
        net.clock.now += 2 * 86400
        fresh = Crossref(http).by_doi("10.1145/1")
        assert (fresh.release, len(net.requests)) == ("2027-01-02", 2)
        assert fresh.title.startswith("Nuovo")
        net.replies = [reply("", 500)]
        assert Crossref(http).by_doi("10.1145/1") == fresh


def test_unusable_cache_is_a_typed_error(net):
    net.path.parent.mkdir()
    net.path.write_text("non è un database " * 100)
    with pytest.raises(InfraError):
        net.open(one())


# ============================================================================
# Privacy
# ============================================================================

def test_contact_goes_only_in_the_header(net, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG, logger="httpx")  # logga ogni URL
    monkeypatch.setenv(settings.resolve.contact_env, "io@example.org")
    with net.open(one()) as http:
        crossref = Crossref(http)
        crossref.by_doi("10.1145/1")
        net.replies = [many(WORK)]
        crossref.by_title("Un titolo", "Rossi")
        net.replies = [feed(entry("1706.03762v7"))]
        Arxiv(http).by_title("Un titolo")
        net.replies = [reply("", 500)]
        with pytest.raises(SourceError) as error:
            crossref.by_doi("10.1145/2")
    agents = [request.headers["User-Agent"] for request in net.requests]
    assert agents[:2] == ["bibliographic-lookup/1.0 (mailto:io@example.org)"] * 2
    assert agents[2] == "bibliographic-lookup/1.0"
    assert "api.crossref.org" in caplog.text
    seen = caplog.text + str(error.value) + "".join(unquote(str(r.url)) for r in net.requests)
    assert "example.org" not in seen and b"example.org" not in net.path.read_bytes()


def test_without_contact_nothing_says_who_asks(net):
    with net.open(one()) as http:
        Crossref(http).by_doi("10.1145/1")
    sent = net.requests[0]
    assert sent.headers["User-Agent"] == "bibliographic-lookup/1.0"
    assert "paperhunter" not in f"{sent.url}{sent.headers}".lower()


@pytest.mark.parametrize("contact", ["Mario Rossi", "a@b.org)\nX: y", "josé@example.org"])
def test_bad_contact_is_refused_without_showing_it(net, monkeypatch, contact):
    monkeypatch.setenv(settings.resolve.contact_env, contact)
    with net.open(one()) as http, pytest.raises(ConfigError) as error:
        Crossref(http)
    assert contact not in str(error.value)


# ============================================================================
# Crossref
# ============================================================================

def test_crossref_record(net):
    with net.open(one()) as http:
        record = Crossref(http).by_doi("https://doi.org/10.1145/3605764.3623985")
    assert str(net.requests[0].url) == "https://api.crossref.org/works/10.1145%2F3605764.3623985"
    assert record.title == "Not What You've Signed Up For: Compromising Real Apps & R D"
    assert record.authors == ("Kai Greshake", "The LLM Group", "Fritz")
    assert (record.year, record.published) == (2023, "2023-11-26")
    assert record.venue == "Proceedings of the 16th ACM Workshop on AI & Security"
    assert (record.source, record.kind, record.doi, record.key) == (
        "crossref", "conference", "10.1145/3605764.3623985", "10.1145/3605764.3623985")
    assert (record.abstract, record.bibtex, record.arxiv_id) == ("First. x < y", None, None)


@pytest.mark.parametrize("parts, year, published", [
    ([[2019, 6]], 2019, None), ([[2019]], 2019, None), ([[None]], None, None), ([], None, None),
    ([[2019, 2, 30]], 2019, None)])
def test_crossref_partial_dates(net, parts, year, published):
    with net.open(one(issued={"date-parts": parts})) as http:
        record = Crossref(http).by_doi("10.1145/1")
    assert (record.year, record.published) == (year, published)


def test_crossref_sparse_works(net):
    bare = {"DOI": "10.21203/RS.3.rs-1/V1", "type": "posted-content"}
    repeated = WORK | {"title": ["LoRA: Low-Rank"], "subtitle": ["Low-rank"],
                       "type": "book-chapter"}
    with net.open(many(bare, repeated)) as http:
        first, second = Crossref(http).by_title("x")
    assert (first.key, first.title, first.authors, first.year, first.venue, first.kind) == (
        "10.21203/rs.3.rs-1/v1", "", (), None, None, "preprint")
    assert (second.title, second.kind) == ("LoRA: Low-Rank", "other")


def test_crossref_queries(net):
    with net.open(many(WORK)) as http:
        crossref = Crossref(http)
        assert keys(crossref.by_title("Un  titolo & altro", "Rossi")) == [WORK["DOI"]]
        crossref.by_title("parola " * 500)
        assert crossref.by_title("  ") == []
        # non sono DOI, o non di Crossref: non si chiede nemmeno
        assert crossref.by_doi("10.48550/arXiv.1706.03762") is crossref.by_doi("boh") is None
    assert len(net.requests) == 2
    query = parse_qs(net.requests[0].url.query.decode())
    assert query["query.bibliographic"] == ["Un titolo & altro Rossi"]
    # il solo «select» accettato da Crossref: un nome in più e risponde 400
    assert query["select"] == ["DOI,type,title,subtitle,author,issued,container-title,abstract"]
    assert len(str(net.requests[1].url)) < 1000


def test_crossref_doi_with_reserved_characters(net):
    with net.open(one()) as http:
        Crossref(http).by_doi("10.1002/(SICI)1097(1998)17:15/16<1661::AID?x#y>3.0.CO;2-2")
    path = net.requests[0].url.raw_path.decode()
    assert "?" not in path and "#" not in path
    assert unquote(path) == "/works/10.1002/(sici)1097(1998)17:15/16<1661::aid?x#y>3.0.co;2-2"


# ============================================================================
# arXiv
# ============================================================================

def test_arxiv_record(net):
    doi = "<arxiv:doi>10.1103/PhysRevD.76.013009 10.1/x</arxiv:doi>"
    with net.open(feed(entry("cs/0205028v3", extra=doi), entry("1706.03762v7"))) as http:
        found = Arxiv(http).by_ids(["1706.03762v5", "cs.CL/0205028", "2399.99999", "boh"])
    assert set(found) == {"1706.03762v5", "cs.CL/0205028"}  # com'erano stati chiesti
    query = parse_qs(net.requests[0].url.query.decode())
    assert query == {"id_list": ["1706.03762,2399.99999,cs/0205028"], "max_results": ["3"]}
    record = found["1706.03762v5"]
    assert (record.source, record.key, record.arxiv_id) == ("arxiv", "1706.03762", "1706.03762")
    assert (record.title, record.abstract) == ("A Title", "We propose a thing & more.")
    assert record.authors == ("Ashish Vaswani", "Łukasz Kaiser")
    assert (record.published, record.year) == ("2017-06-12", 2017)  # la v1, non la v7
    assert (record.kind, record.venue, record.doi) == ("preprint", "arXiv", None)
    old = found["cs.CL/0205028"]
    assert (old.key, old.doi) == ("cs/0205028", "10.1103/physrevd.76.013009")


def _arxiv(existing: set[str], impossible: set[str]):
    """arXiv: i lavori che esistono; un id impossibile fa rifiutare tutta la richiesta."""
    def answer(request: httpx.Request) -> httpx.Response:
        query = parse_qs(request.url.query.decode())
        ids = query["id_list"][0].split(",")
        assert len(ids) <= 100 and int(query["max_results"][0]) >= len(ids)
        if impossible.intersection(ids):
            return rejected()
        return feed(*(entry(f"{i}v1") for i in ids if i in existing), per_page=len(ids))
    return answer


def test_arxiv_batches(net):
    ids = [f"2401.{i:05d}" for i in range(250)]
    with net.open(_arxiv(set(ids), set())) as http:
        assert set(Arxiv(http).by_ids(reversed(ids))) == set(ids)
        assert len(net.requests) == 3
        assert min(b - a for a, b in zip(net.times, net.times[1:])) >= 3
        assert set(Arxiv(http).by_ids(ids)) == set(ids)  # stesso insieme, stesse richieste
        assert len(net.requests) == 3
        assert Arxiv(http).by_ids([]) == {}


def test_arxiv_impossible_id_does_not_spoil_the_batch(net):
    ids = [f"2401.{i:05d}" for i in range(20)] + ["cs/0299028", "cs/0299029"]
    with net.open(_arxiv(set(ids[:15]), set(ids[20:]))) as http:
        assert set(Arxiv(http).by_ids(ids)) == set(ids[:15])


@pytest.mark.parametrize("bad", [
    feed(total=1),  # annuncia un lavoro e non lo dà
    rejected("other_error"),
    rejected(status=200),
])
def test_arxiv_incomplete_feed_is_a_fault(net, bad):
    with net.open(bad) as http, pytest.raises(SourceError) as error:
        Arxiv(http).by_ids(["1706.03762"])
    assert error.value.reason is ReasonCode.ERROR_NET


def test_arxiv_by_title_asks_for_words(net):
    found = [entry("2401.00001v1", "Uno"), entry("2401.00002v2", "Due")]
    with net.open(feed(*found, total=126872, per_page=2)) as http:
        arxiv = Arxiv(http)
        assert keys(arxiv.by_title('LoRA: Low-Rank Adap- tion "AND" of_LLMs')) == [
            "2401.00001", "2401.00002"]
        assert arxiv.by_title("?!") == []
        arxiv.by_title("parola " * 500)
    assert len(net.requests) == 2
    assert parse_qs(net.requests[0].url.query.decode())["search_query"] == [
        "ti:lora OR ti:low OR ti:rank OR ti:adap OR ti:tion OR ti:and OR ti:of OR ti:llms"]
    assert len(str(net.requests[1].url)) < 2000
