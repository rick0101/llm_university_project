"""
Che cosa si nota confrontando le parole di una citazione con quelle della sua fonte.

Non è un giudizio: è dove un giudice sbaglia più spesso, e glielo si dice nella domanda
(``critic_agent``). Con questi avvisi, e coi fatti da elencare uno per uno, i due giudici respingono
20 su 30 delle citazioni che prima respingeva solo un terzo giudice, tre volte più caro; senza, 10.
Su 30 accettate da tutti nessuna delle due domande ne respinge una (2026-12-24).
"""

from __future__ import annotations

import re
from collections.abc import Collection

from paperhunter.agents.draft import Source, limits_lost
from paperhunter.config import settings

# «SmoothLLM», «GCG», «GPT-4», «Llama-2-7B»: i nomi che si riconoscono dalla forma.
_NAME = re.compile(r"(?<![\w-])(?:[A-Z][a-z]+[A-Z]\w*|[A-Z]{2,}[\w-]*|"
                   r"[A-Za-z]+-?\d[\w.]*(?:-[\w.]+)*)(?![\w-])")
_LIMITS = re.compile(
    r"\b(?:can|could|may|might|up to|at most|at least|somewhat|slight(?:ly)?|not entirely|"
    r"not fully|partial(?:ly)?|preliminary|likely|suggests?|hypothesi[sz]e|in most cases|"
    r"on average|average|mostly|nearly|almost|approximately|only|except|however|but|although|"
    r"while|generally|typically|often|sometimes|conjecture)\b", re.IGNORECASE)


def flat(text: str) -> str:
    """Un nome com'è comunque scritto: «Smooth-LLM» e «SmoothLLM» sono lo stesso."""
    return re.sub(r"[\W_]+", "", text).casefold()


# Non sono di nessuno.
_PLAIN = frozenset(map(flat, "LLM LLMs ASR ASRs AI API APIs CPU CPUs DNA EU GPU GPUs RAG RNA HTML "
                              "JSON SQL PDF NLP UK US USA II III".split()))


def names_beyond(part: str, source: Source, sentences: Collection[str],
                 around: str = "") -> list[str]:
    """I nomi di ``part`` che le frasi non hanno: in un avviso solo, se ce ne sono."""
    said, near = flat(" ".join(sentences)), flat(around)
    own = {flat(word) for word in (source.name or "", *settings.acronyms,
                                   *re.findall(r"[\w-]+", source.title))}
    names = [name for name in dict.fromkeys(_NAME.findall(part))
             if (word := flat(name)) not in _PLAIN | own and word not in said
             and word.rstrip("s") not in said]
    return ["not in the cited sentences: " + ", ".join(
        f"{name}{' (only in the passages around them)' * (flat(name) in near)}"
        for name in names)] if names else []


def noticed(part: str, source: Source, sentences: Collection[str], around: str,
            header: str = "") -> list[str]:
    """Gli avvisi su ``part``, ciò che queste frasi di ``source`` devono dire. ``around``: i
    passaggi da cui vengono; ``header``: l'intestazione, se è una riga di tabella, che comincia col
    nome dell'opera."""
    row = part.startswith("|")
    if row:
        part = "|".join(part.split("|")[2:])
    cited = " ".join(sentences)
    found = names_beyond(part, source, sentences, around)
    lost = limits_lost(part, sentences)
    found += [f"the sentences say \"{word} {number}\", the claim says {number}"
              for number, word in lost]
    if limits := [word for word in dict.fromkeys(
            one.casefold() for one in _LIMITS.findall(cited))
            if word not in {word for _, word in lost}
            and not re.search(rf"\b{re.escape(word)}\b", part, re.IGNORECASE)]:
        found.append("words of the sentences that the claim does not have: " + ", ".join(limits))
    if row and header.rstrip("| ").endswith("Limits and scope") and part.rstrip("| ").split(
            "|")[-1].strip(" –-"):
        found.append("the cell \"Limits and scope\": is it something that this work does not do, "
                     "reach or try, or a difficulty that the authors got over, a plan, or "
                     "something shared by all the methods they tried?")
    return found
