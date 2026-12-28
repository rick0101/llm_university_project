"""I nomi con cui un documento chiama le opere che cita: «GCG [12]» vuol dire che, in quel
documento, GCG è la voce 12 anche dove il richiamo non c'è.

Vale solo dentro il documento: due opere con lo stesso nome (i due AutoDAN) restano distinte perché
ognuno cita la sua. Un nome che nello stesso documento va a due opere non è di nessuna: uno
sbagliato attribuirebbe a qualcuno il lavoro di un altro. Resta però un nome altrui (``others``):
la frase che lo usa non parla degli autori.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Mark:
    """Un richiamo: dove sta nella frase e, se è certa, la sua voce."""

    start: int
    end: int
    ref_id: Optional[str] = None


# Una parola con due maiuscole e nessuna cifra: GCG, AutoDAN, Do-Not-Answer. Con una cifra è quasi
# sempre un modello (GPT-4, Qwen2): nominarlo non è parlare del lavoro di chi l'ha fatto.
_NAME = r"(?=[\w+-]*[A-Z][\w+-]*[A-Z])(?![\w+-]*\d)[A-Za-z][\w+]*(?:-[A-Z][\w+]*)*"
MODELS = frozenset("""gpt chatgpt instructgpt llama codellama tinyllama palm opt glm chatglm
    deepseek minigpt llava bert roberta deberta distilbert albert bart internlm wizardlm starcoder
    openai alpaca baichuan bloom claude clip dolly falcon flamingo gemini gemma gopher granite grok
    guanaco kimi koala lamda mistral mixtral mpt olmo orca phi pythia qwen t5 vicuna yi
    zephyr""".split())
# Concetti ed enti: chi li cita accanto a un'opera non le sta dando quel nome.
_WORDS = re.compile(
    r"(?:LLM|VLM|MLLM|LRM|SLM|LM|AI|ML|NLP|API|GPU|CPU|SoK|ASR|RLHF|RLAIF|RAG|CoT|SFT|RL|PPO|DPO|"
    r"GRPO|ICL|PEFT|PII|SQL|GAN|CNN|RNN|LSTM|MLP|SVM|PCA|NER|QA|KL|SGD|OOD|MCP|IPI|DPI|IoT|GPS|GIS|"
    r"US|USA|EU|UK|UN|NIST|NVIDIA|IBM|WHO|FDA|EMA|CDC|NIH|NHS|NASA|ESA|NOAA|IPCC|OECD|IMF|GDP|"
    r"m?RNA|(?:mi|si|t|r|lnc|sg)RNA|[cdmt]?DNA|q?PCR|HIV|AIDS|HPV|HBV|HCV|f?MRI|CT|PET|EEG|ECG|BMI|"
    r"ICU|COPD|SARS|MERS|LDL|HDL|TNF|ATP|GFP|BSA|PBS|DMSO|DMF|ELISA|IgG|IgM|UV|IR|NIR|NMR|SEM|TEM|"
    r"AFM|XRD|XPS|EDX|EDS|FTIR|HPLC|DFT|TGA|DSC|LED|OLED|PCE|ANOVA|ANCOVA|OLS|RCT|SD|SE|CI|RR|HR)"
    r"s?")
# Una formula chimica con una minuscola: ZnO, NaOH, LiF. In maiuscolo può essere una sigla (COCO).
_ELEMENT = (r"(?:A[cglmrstu]|B[aeir]?|C[adelorsu]?|Dy|E[ru]|F[er]?|G[ade]|H[efgo]?|I[nr]?|Kr?|"
            r"L[aiu]|M[gno]|N[abdeip]?|Os?|P[bdrt]?|R[behu]|S[bceimnr]?|T[abeilm]|U|V|W|Xe|Yb?|"
            r"Z[nr])")
_FORMULA = re.compile(rf"(?=[A-Z]*[a-z]){_ELEMENT}{{2,}}")
_KIND = (r"(?:attack|algorithm|approach|benchmark|corpus|dataset|defen[sc]e|framework|judge|"
         r"library|method|model|suite|system|technique|tool|toolkit)s?")
_THING = rf"(?:\s+{_KIND})?"
# «GCG [12]», «Greedy Coordinate Gradient (GCG) [12]», «the HarmBench dataset (Li et al., 2024)»
_BEFORE = re.compile(rf"(?<![\w-])({_NAME})\)?{_THING}\s*[\[(]?$")
# «a defense against GCG [12]», «a variant of GCG [12]»: la 12 può essere la difesa, o la variante.
_ABOUT = re.compile(r"\b(?:against|(?:defen[sc]e|attack|variant|version|limitation|extension|"
                    r"improvement|poisoning)s?\s+(?:of|on|to|for|over))\s+(?:the\s+)?$")
# «Zou et al. (2023) propose GCG», «… the Greedy Coordinate Gradient (GCG) attack»; non «propose a
# defense against GCG» né «propose GCG variants»
_AFTER = re.compile(r"[\])]?\s*(?:(?:first|also|recently|then)\s+)?(?:propos|introduc|present|"
                    r"develop|design|releas)(?:e|es|ed|s)?\s+(?:the\s+)?(?:(?:[A-Z][\w-]*\s+)+\()?"
                    rf"({_NAME})(?![\w-])\)?(?!\s+(?!(?:{_KIND}|an?|and|as|at|based|by|for|from|"
                    r"in|on|or|that|the|to|using|via|where|which|whose|with)\b)[a-z])")
_WINDOW = 80  # quanto testo si guarda prima di un richiamo
# Un nome qualunque accanto a un richiamo: «Crescendo [2]», «Llama Guard [3]».
_BESIDE_NAME = re.compile(
    rf"(?<![\w-])((?:[A-Z][\w+-]*\s+){{0,2}}[A-Z][\w+-]*)\)?{_THING}\s*[\[(]?$")
# Una sigla che ha un plurale o sta per parole comuni è un concetto: «GANs», «success rate (ASR)».
_CONCEPT = re.compile(rf"(?<![\w-])(?:({_NAME})s(?![\w-])|[a-z][\w-]*\s+\(({_NAME})\))")
_BESIDE = re.compile(r"[\s,;\[\]()–-]*")  # tra due richiami dello stesso gruppo
_USED = 3  # volte che un nome, usato senza un richiamo, è una parola del mestiere


def title_name(title: str) -> Optional[str]:
    """Il nome proprio che apre un titolo: «AutoDAN: Generating …»."""
    found = re.match(rf"\s*({_NAME})\s*:", title)
    return found[1] if found and _may_be_a_work(found[1]) else None


def find(sentences: Iterable[tuple[str, Sequence[Mark]]], own: Optional[str] = None,
         work_of: Mapping[str, str] = {}) -> dict[str, str]:
    """Nome → voce, dalle frasi di un documento.

    Args:
        sentences: Testo e richiami di ogni frase.
        own: Il nome del lavoro del documento, che non è mai di un altro.
        work_of: Voce → opera, per quelle riconosciute: due voci della stessa opera sono una sola.
    """
    sentences = list(sentences)
    votes: dict[str, Counter[str]] = defaultdict(Counter)
    first: dict[str, int] = {}
    for n, (text, marks) in enumerate(sentences):
        for name, ref_id in _named(text, marks):
            votes[name][ref_id] += 1
            first.setdefault(name, n)
    concepts = {name for text, _ in sentences for found in _CONCEPT.finditer(text)
                for name in found.groups() if name} if votes else set()
    concepts |= _in_use(sentences, first)
    return {name: found.most_common(1)[0][0] for name, found in votes.items()
            if name != own and _may_be_a_work(name)
            and len({work_of.get(ref_id, ref_id) for ref_id in found}) == 1
            and name not in concepts}


def others(sentences: Iterable[tuple[str, Sequence[Mark]]], own: Optional[str] = None) -> set[str]:
    """I nomi altrui di un documento, anche se non si sa di quale opera: ogni parola con la
    maiuscola, o più d'una di fila, che da qualche parte sta subito prima di un richiamo. Non i
    modelli, che gli autori usano nelle loro prove, né le parole comuni a inizio frase."""
    sentences = list(sentences)
    found: dict[str, int] = {}
    for n, (text, marks) in enumerate(sentences):
        for mark in marks:
            if match := _BESIDE_NAME.search(text[max(0, mark.start - _WINDOW):mark.start]):
                found.setdefault(match[1], n)
    if not found:
        return set()
    common = {word for text, _ in sentences for word in re.findall(r"(?<![\w-])[a-z][\w-]*", text)}
    return {name for name in found.keys() - _in_use(sentences, found) if name != own and (
        _WORDS.fullmatch(name) is None and _FORMULA.fullmatch(name) is None) and any(
        word.lower() not in common and re.split(r"[\d-]", word.lower())[0] not in MODELS
        for word in name.split())}


def _in_use(sentences: Sequence[tuple[str, Sequence[Mark]]], first: Mapping[str, int]) -> set[str]:
    """I nomi che il documento usa più volte prima di mettere loro accanto un richiamo (``first``:
    in che frase): parole del mestiere o luoghi, non il nome di quell'opera. Si conta da dove il
    documento comincia a citare: il sommario, che non ha richiami, non dice niente."""
    known = pattern(name for name in first if name.isupper() or name.istitle())
    if known is None:
        return set()
    start = next(n for n, (_, marks) in enumerate(sentences) if marks)
    uses = Counter(name for n in range(start, max(first.values()))
                   for name in set(known.findall(sentences[n][0])) if n < first[name])
    return {name for name, times in uses.items() if times >= _USED}


def _named(text: str, marks: Sequence[Mark]) -> Iterator[tuple[str, str]]:
    """I nomi accanto a un richiamo di una voce sola."""
    marks = sorted(marks, key=lambda mark: (mark.start, mark.end))
    for i, mark in enumerate(marks):
        beside = [other for other in (*marks[max(0, i - 1):i], *marks[i + 1:i + 2])
                  if _BESIDE.fullmatch(text[min(mark.end, other.end):max(mark.start, other.start)])]
        if mark.ref_id is None or beside:
            continue
        before = text[max(0, mark.start - _WINDOW):mark.start]
        found = _BEFORE.search(before)
        if found and not _ABOUT.search(before[:found.start()]):
            yield found[1], mark.ref_id
        if found := _AFTER.match(text, mark.end):
            yield found[1], mark.ref_id


def is_name(text: str) -> bool:
    """Vero per un nome come quelli di ``find``, non per un richiamo («[12]», «Zou et al.»)."""
    return bool(re.fullmatch(_NAME, text)) and _may_be_a_work(text)


def is_term(text: str) -> bool:
    """Vero per la sigla di un concetto o di un ente, e per una formula: «RCT», «WHO», «ZnO»."""
    return bool(_WORDS.fullmatch(text) or _FORMULA.fullmatch(text))


def _may_be_a_work(name: str) -> bool:
    return name.lower() not in MODELS and not is_term(name)


def pattern(names: Iterable[str]) -> Optional[re.Pattern[str]]:
    """Riconosce i nomi interi: non «GCG-T», «GCG++» né «GCG 2», che possono essere altro."""
    ordered = sorted(names, key=len, reverse=True)
    if not ordered:
        return None
    return re.compile(rf"(?<![\w-])(?:{'|'.join(map(re.escape, ordered))})(?![\w+*‐‑–-]|\s\d)")
