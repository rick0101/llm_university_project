"""Ciò che serve a provare ``search`` senza rete né modelli: fonti, siti e giudizi finti."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, Union

import httpx
import pymupdf

from paperhunter import config
from paperhunter.models import Paper
from paperhunter.search import command
from paperhunter.search.checkpoint import Request, Search


class Source:
    """Una fonte: ``answer`` è ciò che risponde a ogni domanda, o la funzione che lo dice; un errore
    si solleva."""

    def __init__(self, answer: Union[Iterable[Paper], Exception, Callable], name: str = "ArXiv"):
        self.NAME, self.answer, self.asked = name, answer, []

    def find(self, query: str, most: int, since: str, until: str) -> list[Paper]:
        self.asked.append(query)
        found = self.answer(query) if callable(self.answer) else self.answer
        if isinstance(found, Exception):
            raise found
        return list(found)


def use(monkeypatch, *sources: Source) -> None:
    monkeypatch.setattr(command, "chosen", lambda http: list(sources))


def papers(many: int) -> list[Paper]:
    return [Paper(title=f"Prompt injection paper {n}", url=f"https://example.org/{n}",
                  abstract="About prompt injection.") for n in range(many)]


def judged(prompt: str, **relevance: str) -> str:
    """La risposta a RELEVANCE: ogni paper è ``core``, tranne quelli il cui titolo comincia come
    dice ``relevance``."""
    asked = re.findall(r"^\[(\d+)\] (\S+)(.*)$", prompt, re.M)
    return json.dumps({"papers": [
        {"paper": int(n), "reason": f"about {first}{rest}", "relevance": relevance.get(
            first, "core")} for n, first, rest in asked]})


def search(*found: Paper, folder: str = "pdf", **request) -> Search:
    """Una ricerca che ha già trovato dei paper."""
    settings = config.settings
    made = Search.new(Request(**{"max_results": 20, "topic": settings.topic,
                                 "scope": settings.survey.scope, **request}), Path(folder))
    for paper in found:
        made.add(paper, 0)
    return made


class Web(httpx.MockTransport):
    """I siti: a ogni indirizzo un contenuto, un codice, un altro indirizzo a cui rimanda, una
    risposta intera o un errore; una lista è ciò che risponde una volta dopo l'altra. Dove non c'è
    niente, 404."""

    def __init__(self, pages: Mapping[str, Any]) -> None:
        super().__init__(self._answer)
        self.pages, self.asked, self.agents = dict(pages), [], set()

    def _answer(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.asked.append(url)
        self.agents.add(request.headers["User-Agent"])
        answer = self.pages.get(url, 404)
        if isinstance(answer, list):
            answer = answer.pop(0) if len(answer) > 1 else answer[0]
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, int):
            return httpx.Response(answer)
        if isinstance(answer, str):
            return httpx.Response(302, headers={"Location": answer})
        return answer if isinstance(answer, httpx.Response) else httpx.Response(
            200, content=answer)


def pdf(*pages: str) -> bytes:
    """Un PDF vero, con questo testo in ogni pagina."""
    with pymupdf.open() as made:
        for text in pages or ("",):
            made.new_page().insert_text((40, 60), text)
        return made.tobytes()
