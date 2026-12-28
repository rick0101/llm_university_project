"""Materiale, passaggi e modello finti per Writer e Critic."""

from __future__ import annotations

import json
import re
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

from paperhunter.agents.context import Context
from paperhunter.agents.draft import Said, Source
from tests.index_fakes import passage, sha

GENERAL = "General remarks of a survey do not need any kind of source."


def source(number: int, *said: tuple[str, str], **fields) -> Source:
    """``P<number>``, di Anna Rossi<number> (2020 + number); ``said``: segno e testo delle sue
    frasi, da ``s1``."""
    said = said or (("O", f"We present system number {number}."),)
    return Source(**{
        "key": f"Rossi_{2020 + number}_P{number}", "doc_id": sha(f"P{number}"),
        "title": f"Title {number}",
        "authors": [f"Anna Rossi{chr(96 + number)}"], "years": {2020 + number}, "name": None,
        "said": {f"s{n}": Said(*one) for n, one in enumerate(said, start=1)}} | fields)


def material(*sources: Source) -> Context:
    """Il materiale con queste fonti, numerate da ``P1``."""
    numbered = dict(enumerate(sources, start=1))
    texts = {n: f"\n=== P{n} ASSIGNED ===\nTitle {n}\n--- Method ---\n" + "".join(
        f"{sid} {one.mark}: {one.text}\n" for sid, one in found.said.items())
        for n, found in numbered.items()}
    return Context(SimpleNamespace(blocks=[]), "".join(texts.values()), numbered, texts)


class FakeEvidence:
    """Lo stesso materiale per ogni sezione: nessun indice. ``units``: quelle chieste; ``bodies``:
    il corpo che aveva ognuna la prima volta; ``owns``: quelle chieste con la loro bozza."""

    def __init__(self, *sources: Source) -> None:
        self.material = material(*(sources or [source(n) for n in range(1, 7)]))
        self.units: list[str] = []
        self.bodies: dict[str, list[str]] = {}
        self.owns: list[str] = []
        self.read: list[str] = []

    def prepare(self, outline, cited=()) -> None:
        list(outline), list(cited)

    def for_unit(self, unit, body=(), own=None) -> Context:
        self.units.append(unit.key)
        self.owns += [own.section_key] if own else []
        self.bodies.setdefault(unit.key, [one.section_key for one in body])
        return self.material

    def passages(self, refs):
        self.read += refs
        texts = {f"{one.doc_id}:{sid}": said.text for one in self.material.sources.values()
                 for sid, said in one.said.items()}
        names = {one.doc_id: f"P{n}" for n, one in self.material.sources.items()}
        found = {}
        for ref in refs:
            doc_id, _, sid = ref.partition(":")
            text = f"{texts[ref]} It continues."
            cut = len(texts[ref])
            found[ref] = passage(
                names[doc_id], int(sid[1:]), text, sids=[sid, f"{sid}00"],
                sent_spans=[{"start": 0, "end": cut}, {"start": cut + 1, "end": len(text)}],
                sent_attr={sid: "OWN"}).model_copy(update={"doc_id": doc_id})
        return found

    def holds(self, judged):
        said = {f"{one.doc_id}:{sid}": said.text for one in self.material.sources.values()
                for sid, said in one.said.items()}
        return all(said.get(ref) == quote for one in judged
                   for ref, quote in zip(one.evidence, one.quotes))

    def coverage(self, state):
        return []


def fake_evidence(monkeypatch, *sources: Source) -> FakeEvidence:
    """``write`` prende i passaggi da qui, invece che dall'indice; il catalogo è vuoto."""
    from paperhunter.agents import evidence
    from paperhunter.catalog.store import Catalog
    from paperhunter.config import settings

    found = FakeEvidence(*sources)

    def opened(**_):
        if not Path(settings.catalog.path).exists():
            Catalog(settings.catalog.path, create=True).close()
        return nullcontext(found)

    monkeypatch.setattr(evidence, "opened", opened)
    return found


class Llm:
    """Un modello che risponde a ognuno secondo la sua domanda; ``seen``: chi ha chiesto cosa.

    Il Writer cita la prima frase degli autori di ogni paper, il Critic approva tutto. ``say``
    prende le risposte da dare al posto di quelle, per chi le chiede: una lista, in ordine.
    """

    model = model_name = "finto"

    def __init__(self, **say: list) -> None:
        self.seen: list[tuple[str, str]] = []
        self.say = say

    def complete(self, prompt, *args, **kwargs):
        prompt = str(prompt)
        who, answer = self._answer(prompt)
        self.seen.append((who, prompt))
        if self.say.get(who):
            answer = self.say[who].pop(0)
            if isinstance(answer, BaseException):
                raise answer
        return type("Completion", (), {"text": answer, "__str__": lambda self: self.text})()

    def _answer(self, prompt: str) -> tuple[str, str]:
        if prompt.startswith("You check the citations"):
            return "critic", json.dumps([
                {"claim": int(n), "status": "SUPPORTED", "confidence": 1.0, "reason": "ok"}
                for n in re.findall(r"^### (\d+)$", prompt, re.M)])
        if prompt.startswith("You are the editor"):
            return "editor", '{"issues": []}'
        if prompt.startswith("You know the basics of the field"):
            return "reader", '{"issues": [], "paragraphs": []}'
        if prompt.startswith("You read a survey on"):
            return "whole", '{"problems": []}'
        if prompt.startswith("Whoever read a whole survey"):
            return "check", "It is so.\nREAL"
        if prompt.startswith("You mend one section"):
            return "mending", "none"
        if prompt.startswith("You are writing the abstract"):
            if "The section is written." in prompt:
                return "abstract", ""
            sids = re.findall(r"^(s\d+): ", prompt, re.M)
            return "abstract", "<abstract>\n{}\n</abstract>".format(" ".join(
                f"This survey says {word} things about the matter that every reader of it will "
                f"want to know [P1.{sids[n % len(sids)]}]." for n, word in enumerate(
                    "some many few other older newer simpler harder clear open".split())))
        if prompt.startswith(("You plan one section", "You plan the part", "You plan the concl")):
            return "planner", self.plan(prompt)
        if prompt.startswith(("You write one paragraph", "You write the paragraph that closes",
                              "You write one part", "You write the last paragraph")):
            cited = re.findall(r"^  \[(P\d+\.s\d+)\]", prompt, re.M)
            return "paragraph", "<p>{}</p>".format(" ".join(
                [f"One study has something to say here [{one}]." for one in cited]
                + ["General remarks need no source."] * (
                    10 if re.search("that closes|the last para", prompt[:60]) else 60)))
        if prompt.startswith("You fill in one row"):
            return "row", self.row(prompt)
        if not prompt.startswith("You are writing one section"):
            return "other", GENERAL
        if "The section is written." in prompt:
            return "revision", ""
        return "writer", f"<section>\n{self.section(prompt)}\n</section>"

    @staticmethod
    def firsts(prompt: str) -> list[tuple[str, str]]:
        """Di ogni paper del materiale, la prima frase degli autori."""
        first = {number: re.search(r"^(s\d+) O:", block, re.M) for number, block in re.findall(
            r"^=== P(\d+)[^\n]*===\n(.*?)(?=^=== P|^## |\Z)", prompt, re.M | re.S)}
        return [(number, found[1]) for number, found in first.items() if found]

    @classmethod
    def row(cls, prompt: str) -> str:
        """Che cosa fa il paper, col nome con cui comincia la sua prima frase, e nient'altro."""
        cells = dict.fromkeys(("Work", "Needs", "Studied on", "Main result", "Limits and scope"),
                              {"text": "–"})
        for _, sid in cls.firsts(prompt)[:1]:
            said = re.search(rf"^{sid} O: (.*)$", prompt, re.M)[1]
            cells["What it does"] = {"words": said, "sentences": [sid], "text": "one thing"}
            if name := re.match(r"[A-Z][a-z]+[A-Z]\w*", said):
                cells["Work"] = {"words": name[0], "sentences": [sid], "text": name[0]}
        return json.dumps(cells)

    @classmethod
    def plan(cls, prompt: str) -> str:
        """Tanti punti quanti ne chiede, ognuno con due paper: a turno, tutti."""
        items = [{"work": f"Study {number}", "role": "shows", "does": "It says something",
                  "fact": "it has something to say.", "sentences": [f"P{number}.{sid}"]}
                 for number, sid in cls.firsts(prompt)]
        return json.dumps({
            "points": [{"claim": f"One thing depends on another, says point {n}", "link": "why",
                        "evidence": [items[2 * n % len(items)], items[(2 * n + 1) % len(items)]],
                        "so_what": "Choose with care.", "title": f"Problem {n}",
                        "hard": "It cannot be seen.", "settle": "Try it twice.",
                        "across": "It happens again in the other sections."}
                       for n in range(int(re.search(
                           r"\*\*(?:Points|Problems)\.\*\* (\d+)", prompt)[1]))],
            "rule": "First the access.",
            "choice": [{"case": "Behind an API", "evidence": items[:1], "do": "Read it twice.",
                        "where": "Filters"}]})

    @classmethod
    def section(cls, prompt: str) -> str:
        return " ".join(
            [f"One study has something to say here [P{number}.{sid}]."
             for number, sid in cls.firsts(prompt)]
            # Corta: due sezioni con le stesse frasi lunghe si ripetono, e si correggono.
            + ["General remarks need no source."] * 290)

    def asked(self, who: str) -> list[str]:
        return [prompt for name, prompt in self.seen if name == who]


def answers(section: str):
    """Le risposte di ``Llm``, ma ogni sezione è ``section``."""
    return lambda prompt: section if prompt.startswith(
        "You are writing one section") else Llm()._answer(prompt)[1]


def everywhere(monkeypatch, llm) -> None:
    """Lo stesso modello per Writer, Critic e abstract."""
    for module in ("writer_agent", "critic_agent"):
        monkeypatch.setattr(f"paperhunter.agents.{module}.get_llm", lambda *a, **k: llm)
