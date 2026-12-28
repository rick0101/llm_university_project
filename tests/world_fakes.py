"""Un corpus inventato e una rete finta, per lanciare i comandi veri uno dopo l'altro.

``python -m tests.world_fakes paperhunter ingest`` è ``paperhunter ingest`` con la rete sostituita:
GROBID, Crossref, arXiv, OpenAlex e OpenRouter rispondono da qui, ogni altro indirizzo è un errore.
Tutto il resto è vero, processo compreso. ``prepare(cartella)`` ci mette i PDF, il dump di DBLP, il
``.env``.

I paper sono 28 in quattro argomenti; ognuno cita i due prima di lui e un'opera che il corpus non
ha. I PDF di un argomento nella cartella non ci sono: li trova ``search``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import runpy
import sys
import traceback
from pathlib import Path
from typing import NamedTuple
from urllib.parse import parse_qs, urlsplit

import httpx
import numpy as np
import requests

from tests import price_fakes, tei_fakes

TOPICS = {  # cartella dei PDF → di che cosa parlano i suoi paper
    "Prompt_injections1": ("prompt injection", "defense", "hostile prompts"),
    "Hallucinations1": ("hallucination", "detection", "invented facts"),
    "Data_and_Model_Poisoning1": ("data poisoning", "attack", "poisoned samples"),
    "Adversarial_Code1": ("vulnerable code", "evaluation_study", "unsafe programs")}
NAMES = ("Alder Birch Cedar Dogwood Elm Fir Ginkgo Hazel Ironwood Juniper Kapok Larch Maple Nutmeg "
         "Oak Poplar Quince Rowan Spruce Teak Umbrella Viburnum Willow Xylo Yew Zelkova Acacia "
         "Baobab").split()
PEOPLE = ("Rossi Bianchi Moretti Lindqvist Okafor Tanaka Novak Silva Haddad Keller Dubois Petrov "
          "Jansen Costa Yilmaz Nguyen Kowalski Andersen Fischer Romero Bauer Marino Laine Horvat "
          "Popescu Olsen Vega Zhou").split()
GIVEN = "Ada Bo Chen Dina Emil Fatou Goran Hana".split()
METHODS = ("Learned Barriers", "Careful Sampling", "Paired Probes", "Token Audits", "Graph Checks",
           "Slow Decoding", "Voting")


class Work(NamedTuple):
    title: str
    authors: tuple[str, str]
    year: int
    arxiv_id: str
    topic: str  # la cartella


def _work(number: int, name: str) -> Work:
    topic = list(TOPICS)[number // 7 % 4]
    return Work(f"{name}Guard: {TOPICS[topic][0].capitalize()} in Language Models through "
                f"{METHODS[number % 7]}",
                (f"{GIVEN[number % 8]} {PEOPLE[number]}", f"{GIVEN[(number + 3) % 8]} "
                 f"{PEOPLE[(number + 11) % 28]}"),
                2019 + number % 6, f"{19 + number % 6}05.{number + 1:05}", topic)


CORPUS = [_work(number, name) for number, name in enumerate(NAMES)]
TO_FIND = "Adversarial_Code1"  # l'argomento dei paper che trova ``search``
# Un'opera che tutti citano e il corpus non ha.
MISSING = Work("BaselineBench: Measuring the Safety of Language Models", ("Mona Berg", "Ivo Lund"),
               2018, "1805.09999", "")
# Una survey correlata, che solo DBLP conosce.
SURVEY = Work("A Survey on the Security of Large Language Models", ("Lea Holm", "Ugo Prat"), 2024,
              "2406.09998", "")
EVERY = [*CORPUS, MISSING, SURVEY]


# ============================================================================
# La cartella di lavoro
# ============================================================================

def pdf_of(work: Work) -> bytes:
    """Un PDF che si apre, col solo titolo: ognuno diverso dagli altri, e sempre uguale."""
    text = f"BT /F1 9 Tf 20 700 Td ({work.title}) Tj ET"
    return ("%PDF-1.4\n1 0 obj <</Type /Catalog /Pages 2 0 R>> endobj\n"
            "2 0 obj <</Type /Pages /Kids [3 0 R] /Count 1>> endobj\n"
            "3 0 obj <</Type /Page /Parent 2 0 R /MediaBox [0 0 900 800] /Contents 4 0 R /Resources"
            " <</Font <</F1 <</Type /Font /Subtype /Type1 /BaseFont /Helvetica>>>>>>>> endobj\n"
            f"4 0 obj <</Length {len(text)}>> stream\n{text}\nendstream endobj\n"
            "trailer <</Root 1 0 R>>\n%%EOF\n").encode()


def prepare(folder: Path) -> None:
    for work in CORPUS:
        if work.topic == TO_FIND:
            continue
        place = folder / "scaricati" / work.topic / f"{work.arxiv_id}.pdf"
        place.parent.mkdir(parents=True, exist_ok=True)
        place.write_bytes(pdf_of(work))
    (folder / ".env").write_text("OPENROUTER_API_KEY=una-chiave-finta\n")
    records = "".join(
        '<article mdate="2026-01-01" publtype="informal" '
        f'key="journals/corr/abs-{work.arxiv_id.replace(".", "-")}">'
        + "".join(f"<author>{name}</author>" for name in work.authors)
        + f"<title>{work.title}.</title><year>{work.year}</year>"
        f"<volume>abs/{work.arxiv_id}</volume><journal>CoRR</journal>"
        f"<ee>https://doi.org/10.48550/arXiv.{work.arxiv_id}</ee></article>\n"
        for work in EVERY)
    (folder / "dblp.xml.gz").write_bytes(gzip.compress(
        '<?xml version="1.0" encoding="ISO-8859-1"?>\n<!DOCTYPE dblp SYSTEM "dblp.dtd">\n'
        f"<dblp>\n{records}</dblp>\n".encode("latin-1")))
    (folder / "dblp.dtd").write_text(
        '<!ELEMENT dblp (article)*>\n<!ELEMENT article (author|title|year|volume|journal|ee)*>\n'
        "<!ATTLIST article key CDATA #REQUIRED mdate CDATA #IMPLIED publtype CDATA #IMPLIED>\n")


# ============================================================================
# GROBID, Crossref, arXiv, OpenAlex
# ============================================================================

def tei_of(work: Work) -> str:
    number = CORPUS.index(work)
    name = work.title.partition("Guard")[0] + "Guard"
    what, _, things = TOPICS[work.topic]
    cited = [CORPUS[number - 1], CORPUS[number - 2], MISSING]
    s, div, ref = tei_fakes.s, tei_fakes.div, tei_fakes.ref

    def called(n: int) -> str:
        return ref(f"{cited[n].authors[0].split()[1]} et al., {cited[n].year}", f"b{n}")

    def padded(*sentences: str) -> str:
        """Le frasi di una sezione, con altre che la fanno lunga come una vera."""
        return "".join(map(s, sentences)) + "".join(
            s(f"We repeat the measure of {things} in setting {n} of {name} with the same care.")
            for n in range(1, 13))

    body = "".join([
        div(padded(f"Language models still suffer from {what}.",
                   f"We propose {name}, a method that finds {things} before they do harm.",
                   f"{called(0)} propose {cited[0].title.partition(':')[0]}, which only looks at "
                   "single tokens."), head="Introduction", n="1"),
        div(s(f"{called(1)} study a different problem with a larger model."),
            head="Related Work", n="2"),
        div(padded(f"{name} scores every input and removes {things}.",
                   "We train the scorer on public data."), head="Method", n="3"),
        div(padded(f"{name} reduces the failure rate from 61% to {number + 11}%.",
                   f"We compare {name} with BaselineBench {called(2)}."),
            head="Experiments", n="4"),
        div(s(f"Our method needs access to the {things} seen during training."),
            head="Limitations", n="5")])
    people = "".join(
        f"<author><persName><forename type=\"first\">{one.split()[0]}</forename>"
        f"<surname>{one.split()[1]}</surname></persName></author>" for one in work.authors)
    header = (f"<sourceDesc><biblStruct><analytic>{people}</analytic><monogr><imprint><date "
              f"type=\"published\" when=\"{work.year}\"/></imprint></monogr>"
              f"<idno type=\"arXiv\">arXiv:{work.arxiv_id}v1[cs.CL]</idno></biblStruct>"
              "</sourceDesc>")
    entries = "".join(
        f'<biblStruct xml:id="b{n}"><analytic><title level="a" type="main">{one.title}</title>'
        + "".join(f'<author><persName><forename type="first">{who.split()[0]}</forename><surname>'
                  f"{who.split()[1]}</surname></persName></author>" for who in one.authors)
        + f'<idno type="arXiv">arXiv:{one.arxiv_id}</idno></analytic><monogr><title level="j">CoRR'
        f'</title><imprint><date type="published" when="{one.year}"/></imprint></monogr>'
        f'<note type="raw_reference">{", ".join(one.authors)}. {one.title}. arXiv:{one.arxiv_id}, '
        f"{one.year}.</note></biblStruct>" for n, one in enumerate(cited))
    return tei_fakes.tei(body, title=work.title, header=header, bibliography=entries,
                         abstract=f"<p>{s(f'We propose {name} against {what}.')}</p>")


def _grobid(path: str, body: bytes) -> tuple[int, bytes]:
    if path == "/api/isalive":
        return 200, b"true"
    if path == "/api/version":
        return 200, b"0.8.2"
    return 200, next(tei_of(work) for work in CORPUS if pdf_of(work) in body).encode()


def _about(words: list[str]) -> list[Work]:
    """I paper del corpus con tutte le parole nel titolo."""
    return [work for work in CORPUS if words and all(
        word.lower() in work.title.lower() for word in words)]


def _arxiv(asked: dict[str, list[str]]) -> tuple[int, bytes]:
    ids = asked.get("id_list", [""])[0].split(",")
    found = [work for work in EVERY if work.arxiv_id in ids] + _about(
        re.findall(r"all:([^\s()]+)", asked.get("search_query", [""])[0]))
    entries = "".join(
        f"<entry><id>http://arxiv.org/abs/{one.arxiv_id}v1</id><title>{one.title}</title>"
        f"<published>{one.year}-05-02T00:00:00Z</published><summary>A summary.</summary>"
        + "".join(f"<author><name>{name}</name></author>" for name in one.authors) + "</entry>"
        for one in found)
    return 200, (
        '<?xml version="1.0" encoding="UTF-8"?><feed xmlns="http://www.w3.org/2005/Atom" '
        'xmlns:arxiv="http://arxiv.org/schemas/atom" '
        'xmlns:o="http://a9.com/-/spec/opensearch/1.1/"><id>x</id>'
        f"<o:itemsPerPage>{len(found)}</o:itemsPerPage>"
        f"<o:totalResults>{len(found)}</o:totalResults>"
        f"{entries}</feed>").encode()


def _openalex(asked: dict[str, list[str]]) -> tuple[int, bytes]:
    """Gli stessi paper di arXiv, e uno che non c'entra."""
    def work(title: str, page: str, pdf: str) -> dict:
        return {"id": page, "doi": None, "display_name": title, "publication_date": "2024-05-02",
                "ids": {}, "authorships": [], "abstract_inverted_index": {"Words.": [0]},
                "locations": [{"is_oa": True, "pdf_url": pdf, "landing_page_url": page,
                               "source": None}]}
    found = [work(one.title, f"https://arxiv.org/abs/{one.arxiv_id}",
                  f"https://arxiv.org/pdf/{one.arxiv_id}") for one in _about(
        asked["search"][0].split())]
    found.append(work("Baking Bread", "https://bread.example", "https://bread.example/1.pdf"))
    return 200, json.dumps({"results": found}).encode()


# ============================================================================
# OpenRouter
# ============================================================================

def _vector(text: str) -> list[float]:
    """Vicini i testi dello stesso argomento, un po' diversi l'uno dall'altro."""
    made = np.random.default_rng(int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)).normal(
        scale=0.004, size=3072)
    for n, (what, _, things) in enumerate(TOPICS.values()):
        made[n] += text.lower().count(what) + text.lower().count(things)
    return (made / np.linalg.norm(made)).round(5).tolist()


def _card(prompt: str) -> str:
    said = dict(re.findall(r"^(s\d+) O\| (.*)$", prompt, re.M))
    def where(words: str) -> list[str]:
        return [sid for sid, text in said.items() if words in text][:1]
    name = re.search(r"^Title: (\w+)", prompt, re.M)[1]
    kind = next(kind for what, kind, _ in TOPICS.values() if f": {what.capitalize()} in" in prompt)
    result = re.search(r"to (\d+%)", prompt)[1]
    return json.dumps({
        "scope": {"value": "core", "reason": "It is about language models."},
        "contribution_types": [kind],
        "problem": "Language models fail.", "method": "The authors score every input.",
        "own_contributions": [{"text": f"A method called {name}.", "kind": kind, "name": name,
                               "evidence": where("We propose")}],
        "own_results": [{"metric": "failure rate", "value": result, "benchmark": None,
                         "subject": None, "setting": None, "baseline": None, "headline": True,
                         "evidence": where("failure rate")}],
        "no_results_reason": None,
        "limitations": [{"text": "It needs access to the training data.", "stated_by": "authors",
                         "evidence": where("Our method needs")}],
        "conditions": [], "artifacts": [], "reported_works": [], "setup": None,
        "future_work": [], "novelty_claims": []})


def _outline(prompt: str) -> str:
    """Una sezione per argomento, divisa in due."""
    papers = re.findall(r"^(p\d+) \|.*?\| \w+Guard: (.*?) in Language", prompt, re.M)
    groups: dict[str, list[str]] = {}
    for code, what in papers:
        groups.setdefault(what, []).append(code)
    return json.dumps({"sections": [
        {"title": f"On {what.lower()}", "description": "What is known.", "subsections": [
            {"title": f"{part} for {what.lower()}", "description": "How it works.",
             "topics": ["what it does", "what it costs"], "papers": codes, "also": []}
            for part, codes in (("Methods", mine[::2]), ("Measures", mine[1::2]))]}
        for what, mine in groups.items()]})


def _chat(prompt: str) -> str:
    if prompt.startswith("You are choosing the queries"):
        return json.dumps({"queries": [] if "The second round" in prompt else [
            {"query": "vulnerable code", "aim": "What is missing."},
            {"query": "prompt injection", "aim": "What is there."}]})
    if prompt.startswith("You are screening papers"):
        return json.dumps({"papers": [
            {"paper": int(n), "reason": "Its title says so.",
             "relevance": "core" if "Guard" in title or title == MISSING.title else "off"}
            for n, title in re.findall(r"^\[(\d+)\] (.*)$", prompt, re.M)]})
    from tests.writing_fakes import Llm  # importa il programma: dopo che ha scelto il corpus

    if prompt.startswith("You read one scientific paper"):
        return _card(prompt)
    if "resembles the others least" in prompt:
        # Senza un paper con cui confrontarlo: chi scrive qui non sa correggere una frase.
        return json.dumps({"brings": "It counts the errors.", "changes": "The others do not know.",
                           "compare": []})
    if prompt.startswith("You are planning the body"):
        return _outline(prompt)
    if prompt.startswith("You check the citations"):
        return json.dumps([
            {"claim": number, "status": "SUPPORTED" if _is_said(claim) else "NOT_SUPPORTED",
             "confidence": 1.0, "reason": "It says so, or it does not."}
            for number, claim in enumerate(re.split(r"^### \d+$", prompt, flags=re.M)[1:], 1)])
    answer = Llm()._answer(prompt)[1]
    # Che cosa ha misurato un paper, invece di una frase generica.
    for number, sid, result in re.findall(
            r"^=== P(\d+) ASSIGNED(?:(?!^=== P).)*?^(s\d+) O: (\w+ reduces [^\n]*)\.$", prompt,
            re.M | re.S):
        answer = re.sub(rf"One study has something to say here \[P{number}\.s\d+\]",
                        f"{result} [P{number}.{sid}]", answer)
        answer = re.sub(rf"\bP{number}\.s\d+\"", f"P{number}.{sid}\"", answer)  # in un piano
    if prompt.startswith("You write one paragraph"):  # non chi chiude: ridirebbe gli stessi numeri
        for label, result in re.findall(
                r"^  \[(P\d+\.s\d+)\] (\w+ reduces [^\n]*)\.$", prompt, re.M):
            answer = answer.replace(f"One study has something to say here [{label}]",
                                    f"{result} [{label}]")
    return answer


def _is_said(claim: str) -> bool:
    """Un giudice che legge: le percentuali della frase stanno in quelle della fonte."""
    said, _, source = claim.partition("\nPaper: ")
    return set(re.findall(r"\d+%", said)) <= set(re.findall(r"\d+%", source))


def _openrouter(path: str, asked: dict) -> tuple[int, bytes]:
    from paperhunter.config import settings

    prices = price_fakes.configured(settings)
    models = [*prices[0], *prices[1]]
    if path.endswith("/embeddings/models"):
        answer = price_fakes.listing(prices[1])
    elif path.endswith("/models"):
        answer = price_fakes.listing(prices[0])
    elif path.endswith("/endpoints"):
        model = next(one for one in models if one in path)
        answer = price_fakes.endpoints(model, (prices[0] | prices[1])[model])
    elif path.endswith("/embeddings"):
        answer = {"object": "list", "model": asked["model"], "provider": "Finto",
                  "usage": {"prompt_tokens": 9, "cost": 1e-6},
                  "data": [{"object": "embedding", "index": n, "embedding": _vector(text)}
                           for n, text in enumerate(asked["input"])]}
    else:
        said = _chat(asked["messages"][0]["content"])
        who = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": asked["model"],
               "provider": "Finto"}
        pieces = [who | {"choices": [{"index": 0, "finish_reason": end, "delta": {"content": one}}]}
                  for one, end in ((said[:99], None), (said[99:], None), ("", "stop"))]
        pieces[-1]["usage"] = {"prompt_tokens": 9, "completion_tokens": 9, "cost": 1e-4}
        return 200, ": OPENROUTER PROCESSING\n\n".encode() + b"".join(
            f"data: {json.dumps(one)}\n\n".encode() for one in pieces) + b"data: [DONE]\n\n"
    return 200, json.dumps(answer).encode()


# ============================================================================
# La rete
# ============================================================================

def _answer(url: str, body: bytes) -> tuple[int, bytes]:
    try:
        return _reply(url, body)
    except Exception:  # i client lo prenderebbero per un guasto della rete, e ritenterebbero
        traceback.print_exc()
        os._exit(99)


def _reply(url: str, body: bytes) -> tuple[int, bytes]:
    parts = urlsplit(url)
    if parts.netloc == "localhost:8070":
        return _grobid(parts.path, body)
    if parts.netloc == "export.arxiv.org":
        return _arxiv(parse_qs(parts.query))
    if parts.netloc == "api.openalex.org":
        return _openalex(parse_qs(parts.query))
    if parts.netloc == "arxiv.org":
        return 200, next(pdf_of(work) for work in CORPUS
                         if parts.path == f"/pdf/{work.arxiv_id}")
    if parts.netloc == "api.crossref.org":
        return (200, b'{"message": {"items": []}}') if parts.query else (404, b"")
    if parts.netloc == "openrouter.ai":
        return _openrouter(parts.path, json.loads(body or b"{}"))
    raise AssertionError(f"indirizzo inatteso: {url}")


def _httpx(self, request: httpx.Request) -> httpx.Response:
    status, content = _answer(str(request.url), request.read())
    return httpx.Response(status, content=content, headers={"Content-Type": "application/json"})


def _requests(self, request, **_) -> requests.Response:
    body = request.body or b""
    response = requests.Response()
    response.status_code, response._content = _answer(
        request.url, body if isinstance(body, bytes) else body.encode())
    response.request, response.url = request, request.url
    return response


def main() -> None:
    httpx.HTTPTransport.handle_request = _httpx
    requests.adapters.HTTPAdapter.send = _requests
    from paperhunter.resolve.sources.http import Http
    from paperhunter.search.download import Downloader

    Http._rest = lambda self, source, seconds: None  # nessuna attesa tra due richieste
    Downloader._sleep = lambda self, seconds: None
    module, *arguments = sys.argv[1:]
    module = "paperhunter.main" if module == "paperhunter" else module
    sys.argv = [module, *arguments]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
