"""I PDF di una ricerca (``search.download``): che cosa c'è già, dove si cercano, quali si tengono.

I siti sono finti, i PDF veri.
"""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pymupdf
import pytest

from paperhunter import config
from paperhunter.errors import InfraError
from paperhunter.models import DownloadResult, Paper
from paperhunter.resolve.sources.http import AGENT
from paperhunter.search import download
from paperhunter.search.download import Downloader, bare, first_pages, is_of, unusable
from paperhunter.utils.files import sanitize_filename
from tests.search_fakes import Web, pdf

ARCHIVE = "https://scholar.archive.org/api/fatcat/v2/release/lookup/fulltext?id_type=doi&id_value="
PMC = "https://pmc-oa-opendata.s3.amazonaws.com/"
TITLE = "Smoke detectors in a kitchen"
GOOD = pdf(TITLE)


def paper(**fields) -> Paper:
    return Paper(**{"title": TITLE, "authors": ["Ada Rossi"], "url": "https://x.org/p", **fields})


@pytest.fixture
def waited(monkeypatch) -> list[float]:
    """I secondi che il downloader avrebbe aspettato."""
    found: list[float] = []
    monkeypatch.setattr(Downloader, "_sleep", lambda self, seconds: found.append(seconds))
    return found


@pytest.fixture
def fetch(tmp_path, waited):
    """Scarica un paper da siti finti; rende com'è andata e che cosa si è chiesto."""
    def run(pages: dict, folder: Path = tmp_path / "pdf", **fields) -> SimpleNamespace:
        web = Web(pages)
        with Downloader(folder, transport=web) as files:
            result = files.download_paper(paper(**fields))
        assert web.agents <= {AGENT}
        return SimpleNamespace(result=result, asked=web.asked, why=result.error_message,
                               path=Path(result.file_path) if result.file_path else None)
    return run


# ============================================================================
# Che cosa c'è già
# ============================================================================

@pytest.mark.parametrize("one, other", [
    ("Hello_World", "hello  world"), ("Paper - (v2) [final]", "PAPER_v2_final"),
    ("PM2.5_and_asthma", "PM2.5 and asthma"), ("大模型的安全", "大模型 的安全"),
    ("\u1100\u1161", "\uac00"),  # la stessa sillaba, scritta in due modi
    ("Schrödinger", "SCHRÖDINGER"), ("e\ufb03cacy", "efficacy"),
    ("Schrödinger", "Schr\xa8odinger"), ("Rényi", "R\xb4enyi"),  # come TeX scrive gli accenti
    ("CO₂", "CO2"), ("Sørensen", "Sorensen"), ("\ufe97\ufe84\ufe9b\ufef4\ufeae", "تأثير")])
def test_names_of_the_same_paper(one, other):
    assert bare(one) == bare(other) != ""


@pytest.mark.parametrize("one, other", [
    ("PM2.5 and asthma", "PM2.5 sensors"), ("Warming of 1.5 °C and crops", "Warming of 1.5 °C"),
    ("大模型", "语言模型"), ("Токсичность", "Устойчивость")])
def test_names_of_different_papers(one, other):
    assert bare(one) != bare(other)


@pytest.mark.parametrize("name, fields, there", [
    ("Smoke_Detectors_in_a_Kitchen.pdf", {}, True), ("sub/2305.12345.pdf", {
        "title": "Altro", "arxiv_id": "2305.12345v3"}, True),
    ("Altro.pdf", {}, False), ("Smoke_detectors_in_a_kitchen.txt", {}, False)])
def test_what_is_there_is_known_by_its_name(tmp_path, name, fields, there):
    (tmp_path / name).parent.mkdir(exist_ok=True)
    (tmp_path / name).touch()
    assert Downloader(tmp_path).has(paper(**fields)) is there


def test_the_whole_corpus_counts_not_only_the_folder(tmp_path):
    """Ciò che un'altra ricerca ha già scaricato, in un'altra cartella dello stesso corpus."""
    (tmp_path / "prima").mkdir()
    (tmp_path / "prima" / f"{sanitize_filename(TITLE)}.pdf").touch()
    files = Downloader(tmp_path / "nuova", corpus=tmp_path)
    assert files.has(paper()) and files.download_paper(paper()).skipped
    assert not Downloader(tmp_path / "nuova").has(paper())
    assert not (tmp_path / "nuova").exists()  # la cartella si fa solo se c'è un PDF da metterci


def test_what_was_just_saved_is_known_by_title_and_id(tmp_path):
    files = Downloader(tmp_path)
    assert not files.keep(paper(arxiv_id="2401.99999v2"), GOOD, "direct").skipped
    assert files.has(paper(title="Smoke detectors in a kitchen!"))
    assert files.has(paper(title="Altro", arxiv_id="2401.99999"))
    files.keep(paper(title="Uno", arxiv_id="solv-int/9901001v1"), b"uno", "arxiv")
    assert files.has(paper(title="Altro", arxiv_id="solv-int/9901001"))
    assert not files.has(paper(title="Altro", arxiv_id="solv-int/9901002"))


def test_what_a_search_left_behind_is_its_own(tmp_path):
    """Si è fermata dopo aver scritto il file e prima di dirlo: non è un paper che c'era già."""
    left = tmp_path / f"{sanitize_filename(TITLE)}.pdf"
    left.write_bytes(GOOD)
    found = Downloader(tmp_path).download_paper(paper())
    assert (found.skipped, found.file_path) == (False, str(left))
    assert Downloader(tmp_path, whose=[(str(left), paper())]).download_paper(paper()).skipped
    files = Downloader(tmp_path)
    assert [files.download_paper(paper()).skipped for _ in range(2)] == [False, True]


def test_a_paper_found_twice_is_downloaded_once(tmp_path, waited):
    """Due thread insieme: intanto che uno scarica, l'altro l'ha già salvato."""
    def answer(request: httpx.Request) -> httpx.Response:
        files.keep(paper(), pdf(TITLE, "altri byte"), "direct")
        return httpx.Response(200, content=GOOD)

    with Downloader(tmp_path, transport=httpx.MockTransport(answer)) as files:
        assert files.download_paper(paper()).skipped
    assert len(list(tmp_path.iterdir())) == 1


def test_two_papers_with_the_same_title_are_two(tmp_path):
    """Il nome del file non li distingue: li distingue l'autore, o il resto di un titolo lungo."""
    files, long = Downloader(tmp_path), "On the long term " + "x" * 100
    papers = [paper(title=title, authors=authors) for title, authors in (
        ("Cells", ["Ada Rossi"]), ("Cells", ["Eva Moretti"]), ("CELLS", ["A. Rossi"]),
        ("Cells", []), (f"{long} I", ["Ada Rossi"]), (f"{long} II", ["Ada Rossi"]),
        ("?!", ["Ada Rossi"]), ("?!", ["Eva Moretti"]))]
    skipped = [files.has(one) or files.keep(one, b"%d" % n, "direct").skipped
               for n, one in enumerate(papers)]
    assert skipped == [False, False, True, True, False, False, False, False]
    assert sorted(file.stem for file in tmp_path.iterdir()) == sorted([
        "Cells", "Cells-2", sanitize_filename(long), f"{sanitize_filename(long)[:95]}-2",
        "!", "!-2"])


def test_the_same_content_is_kept_once(tmp_path):
    """Il titolo è diverso ma il PDF è lo stesso, byte per byte; se quello di prima non c'è più, si
    tiene. Un file che c'è non si sovrascrive mai."""
    (tmp_path / "Cat").mkdir()
    old, dots = tmp_path / "Cat" / "Vecchio.pdf", tmp_path / "….pdf"
    old.write_bytes(b"uguale")
    dots.write_bytes(b"puntini")
    files = Downloader(tmp_path)
    assert files.keep(paper(title="Copia"), b"uguale", "direct").skipped
    assert files.keep(paper(title="Altro"), b"divers", "direct").file_path == str(
        tmp_path / "Altro.pdf")
    assert files.keep(paper(title="Ancora"), b"divers", "direct").skipped
    assert files.keep(paper(title="…"), b"altro", "direct").file_path == str(tmp_path / "…-2.pdf")
    assert dots.read_bytes() == b"puntini"
    old.unlink()
    copy = files.keep(paper(title="Copia"), b"uguale", "by_hand", tmp_path / "Cat")
    assert copy.file_path == str(tmp_path / "Cat" / "Copia.pdf")


def test_a_disk_that_is_full_stops_everything(tmp_path, fetch):
    (tmp_path / "file").write_text("non è una cartella")
    with pytest.raises(InfraError, match="non scritto"):
        fetch({"https://x.org/p": GOOD}, tmp_path / "file" / "pdf")


def test_filename_has_no_control_characters_and_keeps_its_length():
    title = "Attacchi\n  a\tmodelli\x00: " + "x" * 200
    name = sanitize_filename(title)
    assert name.startswith("Attacchi___a_modelli__") and not re.search(r"[\x00-\x20]", name)
    # come prima dove c'erano solo spazi
    assert sanitize_filename("Due  spazi, uno") == "Due__spazi,_uno"


@pytest.mark.parametrize("title", ["การ" * 40, "钙钛矿太阳能电池" * 13, "𝒜" * 100])
def test_a_long_name_in_another_script_fits_the_file_system(tmp_path, title):
    files = Downloader(tmp_path)
    for n in range(2):
        name = Path(files.keep(paper(title=title, authors=[f"A{n} B{n}"]), b"%d" % n, "direct")
                    .file_path).name
        assert 200 < len(f"{name}.partial".encode()) <= 255
    assert Downloader(tmp_path).has(paper(title=title))


# ============================================================================
# Dove si cerca
# ============================================================================

def test_every_place_in_order_and_each_once(fetch, monkeypatch):
    monkeypatch.setattr(config.settings, "openalex_api_key", "chiave")
    done = fetch({}, arxiv_id="2401.99999", doi="10.1/a(b)", pdf_urls=[
        "https://arxiv.org/pdf/2401.99999v1", "https://repo.org/p.pdf",
        "https://www.ncbi.nlm.nih.gov/pmc/articles/123456", "https://repo.org/p.pdf"])
    assert done.asked == [
        "https://arxiv.org/pdf/2401.99999", f"{PMC}?list-type=2&prefix=PMC123456.",
        "https://repo.org/p.pdf", "https://x.org/p", f"{ARCHIVE}10.1%2Fa%28b%29",
        "https://api.openalex.org/works/doi:10.1/a%28b%29?select=id,has_content"]
    assert (done.result.success, done.result.temporary, done.result.silent) == (False,) * 3
    assert done.why == ("arxiv.org: HTTP 404; pmc-oa-opendata.s3.amazonaws.com: HTTP 404; "
                        "repo.org: HTTP 404; x.org: HTTP 404; l'Internet Archive non ne ha una "
                        "copia; api.openalex.org: HTTP 404")


def test_the_first_good_one_is_kept(fetch):
    done = fetch({"https://a.org/1.pdf": 403, "https://b.org/2.pdf": GOOD}, pdf_urls=[
        "https://a.org/1.pdf", "https://b.org/2.pdf", "https://c.org/3.pdf"])
    assert done.result.method == "direct" and done.path.read_bytes() == GOOD
    assert done.asked == ["https://a.org/1.pdf", "https://b.org/2.pdf"]
    assert [file.name for file in done.path.parent.iterdir()] == [
        "Smoke_detectors_in_a_kitchen.pdf"]


@pytest.mark.parametrize("tag, gives", [
    ('<meta name="citation_pdf_url" content="/get?a=1&amp;b=2">', "https://j.org/get?a=1&b=2"),
    ("<META CONTENT='https://j.org/v.pdf' NAME='citation_pdf_url' />", "https://j.org/v.pdf"),
    ('<meta name="citation_pdf_url" content="https://[j.org]/v.pdf">', None),
    ('<meta name="citation_pdf_url" content="https://j.org/p">', None),  # la pagina stessa
    ('<meta name="citation_title" content="x">', None)])
def test_a_page_says_where_its_pdf_is(fetch, tag, gives):
    done = fetch({"https://doi.org/10.1/x": "https://j.org/p", "https://j.org/p": f"<html>{tag}"
                  .encode(), gives: GOOD}, url="https://doi.org/10.1/x",
                 pdf_urls=["https://j.org/p"])
    assert done.result.success is bool(gives)
    assert gives in done.asked or done.why == "j.org: non è un PDF"


def _files(*versions) -> bytes:
    """L'elenco dei file di un articolo, come lo dà l'archivio di PubMed Central."""
    return ("<ListBucketResult>" + "".join(
        f"<Contents><Key>PMC123456.{v}/{name}</Key></Contents>" for v in versions
        for name in (f"PMC123456.{v}.json", "a001-supplement.pdf", f"PMC123456.{v}.pdf"))
        + "</ListBucketResult>").encode()


def test_an_article_of_pubmed_central_comes_from_its_archive(fetch):
    """Il sito ai programmi è vietato: non gli si chiede niente, nemmeno se l'archivio non ce
    l'ha. Dei file si prende l'ultima versione."""
    listed, there = f"{PMC}?list-type=2&prefix=PMC123456.", f"{PMC}PMC123456.10/PMC123456.10.pdf"
    places = ["https://europepmc.org/articles/pmc123456?pdf=render",
              "https://pmc.ncbi.nlm.nih.gov/articles/PMC123456/pdf/main.pdf"]
    done = fetch({listed: _files(9, 10, 2), there: GOOD}, pdf_urls=places)
    assert done.result.method == "pmc" and done.asked == [listed, there]
    done = fetch({listed: _files()}, pdf_urls=places, title=f"{TITLE} 2")
    assert done.asked == [listed, "https://x.org/p"]
    assert done.why == "PubMed Central non lo dà ai programmi; x.org: HTTP 404"


@pytest.mark.parametrize("page", [
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC123456/",
    b'<meta name="citation_pdf_url" content="https://europepmc.org/articles/PMC123456/pdf">'])
def test_whoever_sends_to_pubmed_central_sends_to_its_archive(fetch, page):
    """Un DOI o la pagina di una rivista: il sito resta vietato."""
    listed, there = f"{PMC}?list-type=2&prefix=PMC123456.", f"{PMC}PMC123456.1/PMC123456.1.pdf"
    done = fetch({"https://x.org/p": page, listed: _files(1), there: GOOD})
    assert done.result.success and done.asked == ["https://x.org/p", listed, there]


@pytest.mark.parametrize("url", [
    "https://pubmed.ncbi.nlm.nih.gov/12345678/", "https://conf.org/PMC2019/123456.pdf",
    "https://x.org/articles/123456"])
def test_other_addresses_are_not_of_pubmed_central(fetch, url):
    assert fetch({url: GOOD}, pdf_urls=[url]).asked == [url]


@pytest.mark.parametrize("answer, copy, method, why", [
    ("https://web.archive.org/web/1/x.pdf", GOOD, "internet_archive", None),
    ("https://web.archive.org/web/1/x.pdf", b"<html>", None, "web.archive.org: non è un PDF"),
    ("https://altrove.org/x.pdf", GOOD, None, "l'Internet Archive non ne ha una copia"),
    (404, None, None, "l'Internet Archive non ne ha una copia"),
    (403, None, None, "scholar.archive.org: HTTP 403"),
    (503, None, None, "scholar.archive.org: HTTP 503")])
def test_the_copy_of_the_internet_archive(fetch, answer, copy, method, why):
    pages = {f"{ARCHIVE}10.1%2Fx": answer}
    done = fetch(pages | ({answer: copy} if copy else {}), doi="10.1/x")
    assert (done.result.method, done.why) == (method, why and f"x.org: HTTP 404; {why}")
    assert done.result.temporary is (answer == 503)


CATALOGUE = "https://api.openalex.org/works/doi:10.1/x?select=id,has_content"
COPY = "https://content.openalex.org/works/W7.pdf?api_key=segreta"
THERE = b'{"id": "https://openalex.org/W7", "has_content": {"pdf": true, "grobid_xml": true}}'


@pytest.mark.parametrize("work, copy, why", [
    (THERE, GOOD, None), (THERE, 500, "content.openalex.org: HTTP 500"),
    (THERE, 401, "OpenAlex: la chiave non va, o i PDF gratis di oggi sono finiti"),
    (THERE, 429, "OpenAlex: la chiave non va, o i PDF gratis di oggi sono finiti"),
    (THERE.replace(b"true", b"false"), None, "OpenAlex non ne ha una copia"),
    (b'{"id": null}', None, "OpenAlex non ne ha una copia"),
    (b"<html>", None, "OpenAlex non ne ha una copia")])
def test_the_copy_of_openalex(fetch, monkeypatch, work, copy, why, caplog):
    monkeypatch.setattr(config.settings, "openalex_api_key", "segreta")
    with caplog.at_level("DEBUG", "paperhunter.search.download"):
        done = fetch({CATALOGUE: work, COPY: copy}, doi="10.1/x")
    assert done.result.method == (None if why else "openalex")
    assert why is None or done.why.endswith(f"; {why}")
    assert "segreta" not in caplog.text + str(done.why)


def test_only_the_free_copies_of_openalex(tmp_path, waited, monkeypatch):
    """Cento al giorno; quando dice che sono finiti non gliene si chiede più: si possono avere
    domani, e lo si dice."""
    monkeypatch.setattr(config.settings, "openalex_api_key", "segreta")
    monkeypatch.setattr(download, "_OPENALEX_FREE", 2)
    titles = [f"{TITLE} {n}" for n in range(4)]
    for answers, taken in (([pdf(title) for title in titles], 2), ([pdf(titles[0]), 429], 1)):
        web = Web({CATALOGUE: THERE, COPY: answers})
        with Downloader(tmp_path / str(taken), transport=web) as files:
            done = [files.download_paper(paper(title=title, doi="10.1/x")) for title in titles]
        assert [one.success for one in done] == [True] * taken + [False] * (4 - taken)
        assert web.asked.count(COPY) == (2 if taken == 2 else 3)  # il 429 si riprova una volta
        assert all(one.later and one.temporary for one in done[taken:])
        assert "i PDF gratis di oggi sono finiti" in done[-1].error_message


# ============================================================================
# Guasti
# ============================================================================

@pytest.mark.parametrize("answer, passes, silent", [
    (403, False, False), (404, False, False), (202, False, False), (429, True, False),
    (503, True, False), (httpx.ConnectError("no route"), True, True),
    (httpx.ReadTimeout("slow"), True, True), (httpx.RemoteProtocolError("tronca"), True, True),
    (httpx.ProxyError("503 Service Unavailable"), True, True),
    (httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED] expired"), False, False),
    (httpx.UnsupportedProtocol("ftp"), False, False)])
def test_a_failure_that_may_pass_is_told_from_one_that_does_not(fetch, waited, answer, passes,
                                                               silent):
    """Quello che può passare si riprova una volta; basta che sia di uno dei posti."""
    done = fetch({"https://a.org/1.pdf": answer}, pdf_urls=["https://a.org/1.pdf"])
    assert done.asked == ["https://a.org/1.pdf"] * (1 + passes) + ["https://x.org/p"]
    assert (done.result.success, done.result.temporary) == (False, passes)
    assert not done.result.silent  # l'altro ha risposto
    alone = fetch({"https://x.org/p": answer}).result
    assert (alone.temporary, alone.silent) == (passes, silent) and "x.org: " in alone.error_message


@pytest.mark.parametrize("url", ["http://[x", "https://", "ftp://x.org/a.pdf", "", "x"])
def test_an_address_that_is_not_one(fetch, url):
    done = fetch({"https://x.org/p": GOOD}, pdf_urls=[url])
    assert done.result.success


@pytest.mark.parametrize("to", ["http://[x/p", "https://[journal]/a.pdf"])
def test_a_redirect_that_leads_nowhere(fetch, to):
    done = fetch({"https://a.org/1": to, "https://x.org/p": GOOD}, pdf_urls=["https://a.org/1"])
    assert done.result.success and done.asked == ["https://a.org/1", "https://x.org/p"]


@pytest.mark.parametrize("asked, waits", [
    ({}, 5), ({"Retry-After": "20"}, 20), ({"Retry-After": "0"}, 5),
    ({"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}, 5), ({"Retry-After": "domani"}, 5)])
def test_who_asks_to_wait_is_waited_for(fetch, waited, asked, waits):
    busy = httpx.Response(429, headers=asked)
    done = fetch({"https://x.org/p": [busy, GOOD]})
    assert done.result.success and max(waited) == pytest.approx(waits, abs=0.5)


def test_who_wants_a_long_wait_is_left_for_later(tmp_path, waited):
    """Per tutti i suoi paper, che non stanno in fila ad aspettarlo; gli altri vanno avanti."""
    web = Web({"https://x.org/1.pdf": httpx.Response(429, headers={"Retry-After": "900"}),
               "https://y.org/3.pdf": GOOD})
    with Downloader(tmp_path, transport=web) as files:
        one, two, three = (files.download_paper(paper(title=f"{TITLE}{n}", url=url)) for n, url in (
            ("!", "https://x.org/1.pdf"), ("!!", "https://x.org/2.pdf"),
            ("", "https://y.org/3.pdf")))
    assert web.asked == ["https://x.org/1.pdf", "https://y.org/3.pdf"] and three.success
    assert all(lost.later and lost.temporary and not lost.silent for lost in (one, two))
    assert two.error_message == "x.org: chiede di aspettare 15 minuti" and max(waited) < 6


def test_a_site_that_does_not_answer_is_not_asked_for_every_paper(tmp_path, waited):
    """Ogni domanda è mezzo minuto in cui gli altri stanno in fila: dopo due basta, fino al giro
    dopo. Uno che risponde, anche di no, si chiede ancora."""
    slow = httpx.ReadTimeout("slow")
    web = Web({f"https://{site}.org/{n}": answer for n in range(4) for site, answer in (
        ("dead", slow), ("no", 403), ("flaky", [slow, 503]))})
    with Downloader(tmp_path, transport=web) as files:
        def ask(site: str) -> list[DownloadResult]:
            return [files.download_paper(paper(title=f"T{site}{n}", url=f"https://{site}.org/{n}"))
                    for n in range(4)]

        dead = ask("dead")
        assert len(web.asked) == 2 and all(one.silent and one.temporary for one in dead)
        assert dead[-1].error_message == "dead.org: non risponde"
        assert not any(one.temporary for one in ask("no")) and len(web.asked) == 2 + 4
        assert not any(one.silent for one in ask("flaky")[1:]) and len(web.asked) == 6 + 8
        files.afresh()
        ask("dead")
        assert len(web.asked) == 14 + 2


@pytest.mark.parametrize("doi, arxiv, there", [
    (404, None, True), (httpx.ConnectError("x"), 200, True), (429, None, True),
    (httpx.ConnectError("x"), httpx.ReadTimeout("x"), False)])
def test_whether_there_is_a_network(tmp_path, waited, doi, arxiv, there):
    web = Web({"https://doi.org/": doi, "https://arxiv.org/": arxiv})
    with Downloader(tmp_path, transport=web) as files:
        assert [files.online(), files.online(), files.online()] == [there] * 3


def test_redirects_have_an_end(fetch):
    done = fetch({"https://x.org/p": "/p"})
    assert len(done.asked) == 10 and done.why == "x.org: troppi rimandi"


def test_a_file_that_never_ends_is_left(fetch, monkeypatch):
    done = fetch({"https://x.org/p": httpx.Response(200, content=b"%PDF" + b"x" * 200)})
    assert "non si apre" in done.why
    monkeypatch.setattr(download, "_LARGEST", 100)
    done = fetch({"https://x.org/p": httpx.Response(200, content=b"%PDF" + b"x" * 200)})
    assert done.why == "x.org: più di 0 MB" and not done.result.temporary
    monkeypatch.setattr(download, "_LONGEST_S", -1.0)
    monkeypatch.setattr(download, "_LARGEST", 1000)
    done = fetch({"https://x.org/p": httpx.Response(200, content=b"%PDF" + b"x" * 200)})
    assert done.why == "x.org: troppo lento" and done.result.temporary


def test_a_site_is_asked_one_thing_at_a_time_with_its_pauses(tmp_path, monkeypatch):
    """Siti diversi insieme, lo stesso mai: e fra due richieste passa il tempo che vuole."""
    monkeypatch.setattr(config.settings.download, "request_delay", 0.05)
    monkeypatch.setitem(download._PAUSES, "arxiv.org", 0.15)
    both, inside, most, times = threading.Barrier(2, timeout=5), [], [], []

    def answer(request: httpx.Request) -> httpx.Response:
        site = request.url.host
        inside.append(site)
        most.append(inside.count(site))
        times.append((site, time.monotonic()))
        if request.url.path.endswith("0"):
            both.wait()  # i primi due siti insieme: se no qui ci si ferma
        inside.remove(site)
        return httpx.Response(404)

    with Downloader(tmp_path, transport=httpx.MockTransport(answer)) as files:
        def ask(site: str) -> None:
            for n in range(3):
                with pytest.raises(download._NoPdf):
                    files._ask(f"https://{site}/{n}")

        threads = [threading.Thread(target=ask, args=(site,)) for site in (
            "arxiv.org", "x.org")]
        for one in threads:
            one.start()
        for one in threads:
            one.join(10)
    assert max(most) == 1 and len(times) == 6
    for site, pause in (("arxiv.org", 0.15), ("x.org", 0.05)):
        mine = [when for one, when in times if one == site]
        assert all(after - before >= pause for before, after in zip(mine, mine[1:]))


def test_who_is_stopped_does_not_wait(tmp_path, monkeypatch):
    monkeypatch.setattr(download, "_AGAIN_S", 60.0)
    with Downloader(tmp_path, transport=Web({"https://x.org/p": 503})) as files:
        threading.Timer(0.1, files.stop).start()
        start = time.monotonic()
        result = files.download_paper(paper())
    assert result.temporary and time.monotonic() - start < 5


# ============================================================================
# Quali si tengono
# ============================================================================

def _locked() -> bytes:
    with pymupdf.open("pdf", GOOD) as made:
        return made.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y")


@pytest.mark.parametrize("content, why", [
    (GOOD, ""), (pdf("copertina", "Smoke detec-\ntors in a KITCHEN"), ""),
    (pdf("Rauchmelder in der Küche", "doi:10.1234/smoke.7"), ""),
    (pdf("Detectors of smoke for kitchen use"), ""),  # le parole ci sono tutte
    (pdf("Fire doors in a kitchen"), "il PDF è di un altro documento"),
    (pdf("a", "b", "c", TITLE), "il PDF è di un altro documento"),  # troppo in là
    (pdf(), "il PDF è una scansione senza testo"), (b"%PDF-1.4 rotto", "il PDF non si apre"),
    (b"", "il PDF non si apre"), (_locked(), "il PDF non si apre")])
def test_a_pdf_that_is_not_that_paper_is_not_kept(fetch, content, why):
    assert unusable(content, paper(doi="10.1234/smoke.7")) == why


def test_after_a_wrong_pdf_the_next_place_is_tried(fetch):
    done = fetch({"https://a.org/1.pdf": pdf("Fire doors"), "https://x.org/p": GOOD},
                 pdf_urls=["https://a.org/1.pdf"])
    assert done.result.success and done.path.read_bytes() == GOOD
    done = fetch({"https://x.org/p": pdf("Fire doors")}, title="Another title")
    assert done.why == "il PDF è di un altro documento" and not done.result.temporary


@pytest.mark.parametrize("title, text, same", [
    ("钙钛矿太阳能电池", "研究 钙钛矿 太阳能电池 的", True), ("钙钛矿太阳能电池", "太阳能", False),
    ("On AI", "Notes. On AI. We say", True), ("On AI", "Notes on everything", False),
    ("Exercise and pain: a trial", "exercise pain", False),
    ("Exercise and pain: a trial", "a trial of exercise in pain", True), ("?", "qualcosa", False),
    ("Search for $\\mathrm{t\\bar{t}}$ resonances", "Search for tt\xaf resonances", True),
    ("The $B \\to K^* \\mu^+ \\mu^-$ decay", "The B → K∗µ+µ− decay", True),
    ("Rényi entropy estimation", "R\xb4enyi en-\ntropy estimation", True),
    ("Poincaré embeddings", "Hyperbolic neural embeddings", False)])
def test_titles_short_or_written_in_another_way(title, text, same):
    assert is_of(paper(title=title), text) is same


def test_a_pdf_with_the_arxiv_id_of_its_paper():
    assert is_of(paper(title="On AI", arxiv_id="2401.00001v2"), "Notes\narXiv:2401.00001v3 [cs]")
    assert not is_of(paper(title="On AI", arxiv_id="2401.00001v2"), "Notes\narXiv:2401.00002v3")


def test_the_text_of_the_first_pages_only():
    assert first_pages(pdf("uno", "due", "tre", "quattro")).split() == ["uno", "due", "tre"]


def test_a_result_as_it_is_saved():
    made = DownloadResult(success=True, skipped=True, method="dedup")
    assert DownloadResult(**made.model_dump()) == made and not (made.temporary or made.silent)
