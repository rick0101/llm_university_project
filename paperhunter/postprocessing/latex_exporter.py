"""
Il survey in LaTeX: da ``survey.md`` a ``survey.tex``, con uno di tre template.

Si converte il Markdown che la pipeline scrive e quello che può metterci chi corregge a mano (note,
immagini, codice, formule). Un carattere o è testo, e si protegge, o è LaTeX scritto da qui
(``_tex``): nel ``.tex`` c'è solo ASCII, e nessuna parte si ritocca dopo.

Prima di scrivere, ``validate_citation_integrity`` controlla che testo, ``.bib`` e manifest
concordino.
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import shutil
import subprocess
import tempfile
import unicodedata
from collections.abc import Callable
from datetime import datetime
from functools import cache
from itertools import groupby
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote, unquote

from paperhunter import corpora
from paperhunter.catalog.bib_file import RECORD_URL, load_master_bib
from paperhunter.config import settings
from paperhunter.errors import DataError, InfraError
from paperhunter.utils.files import write_atomic
from paperhunter.utils.logging_setup import get_logger, print_success

logger = get_logger(__name__)

NOT_IN_DBLP = "non è in DBLP, e citability.require_dblp lo chiede"


class CitationIntegrityError(DataError, RuntimeError):
    """L'export finale è stato bloccato da una violazione citazionale.

    Dati non validi: la CLI esce con 4 (``DataError``); resta anche un ``RuntimeError``.
    """

    def __init__(self, message: str, report: Optional[dict[str, Any]] = None):
        super().__init__(message)
        self.report = report or {}


# ============================================================================
# Che cosa è una citazione
# ============================================================================

_BRACKETS = re.compile(r"\[([^\[\]]+)\](?!\()")  # seguite da una tonda sono un link
# «Table_1», non «Figueroa_2020_Attacks»
_NOT_A_KEY = re.compile(r"(?:Table|Tab|Figure|Fig|Section|Sec|Appendix|Equation|Eq|Algorithm|Step)"
                        r"s?_?\w{0,4}")


def _is_key(key: str) -> bool:
    return bool("_" in key and re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*\d[A-Za-z0-9_-]*", key)
                and not _NOT_A_KEY.fullmatch(key))


def cited_in(text: str) -> list[str]:
    """Le chiavi citate in un testo Markdown, una per volta che ci sono; anche ``[key1, key2]``.
    Il codice e le formule non citano niente."""
    return [key for found in _BRACKETS.finditer(_hide(text))
            for raw in re.split(r"[,;]", found[1]) if _is_key(key := raw.strip())]


def _cite(brackets: re.Match[str]) -> str:
    """Le stesse chiavi in ``\\cite``; il resto delle quadre, se c'è, è testo."""
    pieces = re.split(r"([,;])", brackets[1])
    keys = [piece.strip() for piece in pieces[::2]]
    if all(map(_is_key, keys)):
        return _tex(f"\\cite{{{', '.join(keys)}}}")
    return "[" + "".join(_tex(f"\\cite{{{piece.strip()}}}") if _is_key(piece.strip()) else piece
                         for piece in pieces) + "]"


def _find_dblp_manifest(bib_path: Path) -> Optional[Path]:
    candidates = [
        bib_path.with_name("references_dblp_manifest.json"),
        Path(settings.output.base_dir) / "references_dblp_manifest.json",
    ]
    return next((path for path in candidates if path.exists()), None)


def validate_citation_integrity(
    md_content: str,
    bib_path: str | Path | None,
    *,
    require_dblp: bool = False,
) -> dict[str, Any]:
    """Fail-closed gate: testo, BibTeX e manifest devono concordare.

    Di ogni opera citata il manifest deve avere un record verificato, con l'impronta della voce e
    un'identità canonica: DBLP, DOI (Crossref) o arXiv; solo DBLP con ``require_dblp``.
    """
    cited_keys = set(cited_in(md_content))
    internal_refs = sorted(set(re.findall(r"\[(?:l2_|cluster_)[^\]]+\]", md_content)))
    errors: list[str] = []
    if internal_refs:
        errors.append(f"placeholder interni presenti: {', '.join(internal_refs[:10])}")
    if not cited_keys:
        errors.append("nessuna citazione bibliografica rilevata nel survey")

    if bib_path is None or not Path(bib_path).exists():
        errors.append("file BibTeX finale assente")
        entries: dict[str, str] = {}
        duplicate_keys: set[str] = set()
        resolved_bib = None
    else:
        resolved_bib = Path(bib_path)
        raw_bib = resolved_bib.read_text(encoding="utf-8")
        raw_keys = re.findall(r"@\w+\{([^,]+),", raw_bib)
        duplicate_keys = {key for key in raw_keys if raw_keys.count(key) > 1}
        entries = load_master_bib(resolved_bib)

    if duplicate_keys:
        errors.append(f"chiavi BibTeX duplicate: {', '.join(sorted(duplicate_keys))}")
    missing = cited_keys - set(entries)
    if missing:
        errors.append(f"citazioni senza entry BibTeX: {', '.join(sorted(missing))}")

    manifest_path: Optional[Path] = None
    manifest: dict[str, Any] = {}
    if resolved_bib is not None:
        manifest_path = _find_dblp_manifest(resolved_bib)
        if manifest_path is None:
            errors.append("manifest assente: references_dblp_manifest.json va accanto al .bib")
        else:
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                errors.append(f"manifest illeggibile: {exc}")

        for key in sorted(cited_keys & set(entries)):
            record = manifest.get(key)
            if not isinstance(record, dict) or not record.get("verified"):
                errors.append(f"{key}: record non verificato nel manifest")
                continue
            source, url = record.get("source"), str(record.get("url") or "")
            if source not in ("crossref", "arxiv"):  # nella v3.6 ``source`` non c'è: è DBLP
                dblp_key = str(record.get("dblp_key") or "")
                dblp_url = str(record.get("dblp_url") or "")
                if not dblp_key or "dblp.org/rec/" not in dblp_url:
                    errors.append(f"{key}: identità/URL DBLP canonici mancanti")
            elif require_dblp:
                errors.append(f"{key}: {NOT_IN_DBLP}")
            elif not url.startswith(RECORD_URL[source]) or url == RECORD_URL[source]:
                errors.append(f"{key}: identità/URL canonici mancanti")
            expected_hash = record.get("bibtex_sha256")
            actual_hash = hashlib.sha256(entries[key].strip().encode("utf-8")).hexdigest()
            if expected_hash != actual_hash:
                errors.append(f"{key}: entry BibTeX diversa da quella verificata")

    report = {
        "cited_keys": sorted(cited_keys),
        "bibtex_keys": sorted(entries),
        "manifest_path": str(manifest_path) if manifest_path else None,
        "errors": errors,
        "passed": not errors,
    }
    if errors:
        said = "Export LaTeX bloccato: " + "; ".join(errors)
        if manifest_path is None:
            release = f"corpus release --out {shlex.quote(str(settings.output.base_dir))}"
            said += f". La bibliografia verificata la scrive «{corpora.command(release)}»"
        raise CitationIntegrityError(said, report=report)
    return report


# ============================================================================
# Il documento
# ============================================================================

# Senza ``geometry`` i margini di ``article`` lasciano al testo, e alle tabelle, metà del foglio
_PAGE = r"""\usepackage{microtype}
\usepackage[margin=2.5cm]{geometry}
\usepackage[skip=6pt,font=small,labelfont=bf]{caption}
\usepackage[numbers,sort&compress]{natbib}"""
# Come comincia, e lo stile della bibliografia: questi stampano l'indirizzo di ogni voce
_TEMPLATES = {
    "acl": ("\\documentclass[11pt,a4paper]{article}\n\\usepackage{times}\n" + _PAGE,
            "IEEEtranN"),
    # Tante tabelle in poco testo: di suo LaTeX ne tiene in sospeso poche, e poi si ferma
    "ieeetran": (r"""\documentclass[conference]{IEEEtran}
\usepackage{cite}
\extrafloats{500}
\maxdeadcycles=1000""", "IEEEtran"),
    "plain": ("\\documentclass[12pt,a4paper]{article}\n" + _PAGE, "IEEEtranN"),
}
_TWO_COLUMNS = {"ieeetran"}  # qui ``longtable`` non può stare
_MANY = 12  # sezioni e sottosezioni: chi ne ha di più ha un indice, su una colonna

_DOCUMENT = r"""{start}
\usepackage[T1]{{fontenc}}
\usepackage{{amsmath,amssymb}}
\usepackage{{graphicx}}
\usepackage{{array,booktabs,longtable}}
\usepackage{{xurl}}
\usepackage[hidelinks]{{hyperref}}
{declared}
\title{{{title}}}
\author{{{author}}}
\date{{{date}}}

\setlength{{\emergencystretch}}{{3em}}
\frenchspacing

\begin{{document}}
\maketitle

{body}

\bibliographystyle{{{style}}}
\bibliography{{{bibfile}}}

\end{{document}}
"""

# «*December 2026*» sotto il titolo; prima della v4 c'era anche la versione
_DATED = re.compile(r"\A(\s*#[^\n]*\n)\s*\*(?:Version [\d.]+ — )?((?:January|February|March|April|"
                    r"May|June|July|August|September|October|November|December) \d{4})\*\n")


def markdown_to_latex(md_content: str, *, template: str = "acl", bib_file: str = "references",
                      bib: str = "", title: Optional[str] = None, author: str = "") -> str:
    """Il documento LaTeX di un survey in Markdown.

    ``bib_file``: il nome del ``.bib``, anche senza estensione; ``bib``: che cosa c'è dentro.
    ``title``: al posto di quello del survey.
    """
    if template not in _TEMPLATES:
        raise ValueError(f"Template '{template}' non supportato. Usa uno di: {list(_TEMPLATES)}")
    text = _BRACKETS.sub(_cite, _hide(md_content))
    # Una citazione non va a capo da sola
    text = re.sub(rf"(?<=[^\s|]) (?={_tex(chr(92) + 'cite')})", _tex("~"), text)

    # La data che il survey porta sotto il titolo; un testo che non ne ha prende quella di oggi
    dated = _DATED.search(text)
    date = dated[2] if dated else f"{datetime.now():%B %Y}"
    text = _DATED.sub(r"\1\n", text)
    # Il titolo va nel frontespizio, e le sezioni salgono di un livello
    if heading := re.search(r"(?m)^#[ \t]+(\S.*)$", text):
        text = text[:heading.start()] + re.sub(r"(?m)^ {0,3}#(?=#+\s)", "", text[heading.end():])
        title = heading[1] if title is None else title
    level = r"#" if heading else r"##?"
    # In LaTeX le sezioni si numerano da sole e l'indice si fa da sé; il rimando al .bib non serve
    text = re.sub(r"(?m)^#+ Table of Contents\n(?:\s*(?:-|\d+\.) \[.*\]\(#.*(?:\n|\Z))*", "", text)
    text = re.sub(r"(?m)^#+ References\n+\*See [^\n]*\*\s*\Z", "", text)
    text = re.sub(
        rf"(?msi)^{level}[ \t]+Abstract[ \t]*\n\s*(\S.*?)(?:\n\s*[-*_]{{3,}}\s*)?(?=^{level}\s|\Z)",
        lambda found: "\n".join(["", _tex("\\begin{abstract}"), _untitled(found[1].strip()),
                                 _tex("\\end{abstract}"), "", ""]), _footnotes(text), count=1)

    title = _inline(settings.title if title is None else title, _label)
    start, style = _TEMPLATES[template]
    body = _printed(_blocks(_numbered(text), template in _TWO_COLUMNS))
    if template not in _TWO_COLUMNS and len(re.findall(r"(?m)^\\(?:sub)?section\{", body)) > _MANY:
        abstract, end, rest = body.rpartition("\\end{abstract}\n")
        body = f"{abstract}{end}\n\\tableofcontents\n\\clearpage\n\n{rest}"
    return _DOCUMENT.format(
        start=start, style=style, bibfile=bib_file.removesuffix(".bib"), date=date,
        title=_printed(title), author=_printed(author),
        body=re.sub(r"\n{3,}", "\n\n", body).strip(), declared=_declared(bib))


# ============================================================================
# Testo e LaTeX: ogni carattere una volta sola
# ============================================================================

_HIDDEN = {code: 0xF0000 + code for code in range(128)}


def _tex(latex: str) -> str:
    """Del LaTeX in un piano privato di Unicode: le regole del Markdown non lo vedono, e
    ``_printed`` lo riporta com'era mentre protegge il resto."""
    return latex.translate(_HIDDEN)


def _printed(text: str) -> str:
    """Il LaTeX di un testo che può averne già (``_tex``)."""
    text = unicodedata.normalize("NFC", text)
    # Una parola senza fine (una chiave, un payload) uscirebbe dalla pagina
    text = re.sub(r"[!-~]{30}(?=[!-~])", lambda found: found[0] + _tex("\\allowbreak{}"), text)
    # Segni che LaTeX leggerebbe come uno solo: «--», «''», «<<»
    text = re.sub(r"['‘’“”](?=['‘’“”])|[-–—](?=[-–—])|([<>,])(?=\1)|[?!](?=[‘“])",
                  lambda found: found[0] + _tex("{}"), text)
    text = re.sub(r"(\w)([\u0300-\u036f])", lambda found: _tex(_accented(*found.groups())), text)
    return "".join(chr(ord(c) - 0xF0000) if c >= "\U000F0000" else _char(c) for c in text)


def _table_of(pairs: str) -> dict[str, str]:
    return {pair[0]: pair[1:] for pair in pairs.split()}


# Un carattere, e come si scrive nel testo
_WRITTEN = _table_of(r"""
    &\& %\% $\$ #\# _\_ {\{ }\} ~\textasciitilde{} ^\textasciicircum{} \\textbackslash{}
    `\textasciigrave{} [{[} ]{]} *{*} ’' ‘` “`` ”'' ´' „\quotedblbase{} ‚\quotesinglbase{}
    «\guillemotleft{} »\guillemotright{} ‹\guilsinglleft{} ›\guilsinglright{} ‐- ‒-- –-- —--- ―---
    …\ldots{} •\textbullet{} ·\textperiodcentered{} §\S{} ¶\P{} †\dag{} ‡\ddag{} ©\copyright{}
    ®\textregistered{} €\texteuro{} £\pounds{} ¥\textyen{} ¢\textcent{} °\textdegree{}
    ‰\textperthousand{} ¡\textexclamdown{} ¿\textquestiondown{} ß\ss{} æ\ae{} Æ\AE{} œ\oe{} Œ\OE{}
    ø\o{} Ø\O{} ł\l{} Ł\L{} đ\dj{} Đ\DJ{} ð\dh{} Ð\DH{} þ\th{} Þ\TH{} ı\i{} ⁄/""")
# In una formula
_SYMBOLS = _table_of(r"""
    α\alpha β\beta γ\gamma δ\delta ε\varepsilon ϵ\epsilon ζ\zeta η\eta θ\theta ι\iota κ\kappa
    λ\lambda μ\mu ν\nu ξ\xi π\pi ρ\rho σ\sigma ς\varsigma τ\tau υ\upsilon φ\varphi ϕ\phi χ\chi ψ\psi
    ω\omega Γ\Gamma Δ\Delta ∆\Delta Θ\Theta Λ\Lambda Ξ\Xi Π\Pi Σ\Sigma Υ\Upsilon Φ\Phi Ψ\Psi Ω\Omega
    −- ±\pm ∓\mp ×\times ÷\div ⋅\cdot ∙\cdot ∗* ∘\circ ⊕\oplus ⊗\otimes ⊙\odot √\surd ∞\infty
    ∂\partial ∇\nabla ∑\sum ∏\prod ∫\int ℓ\ell ′\prime ∅\emptyset ≠\neq ≤\leq ≥\geq ⩽\leqslant
    ⩾\geqslant ≪\ll ≫\gg ≲\lesssim ≳\gtrsim ≈\approx ≃\simeq ≅\cong ≡\equiv ∼\sim ∝\propto ≔:= ∣\mid
    ∥\parallel ‖\Vert ⊥\perp ⊤\top ⊨\models ∈\in ∉\notin ⊂\subset ⊃\supset ⊆\subseteq ⊇\supseteq
    ∪\cup ∩\cap ∖\setminus ∧\wedge ∨\vee ¬\neg ∀\forall ∃\exists ←\leftarrow →\rightarrow ↑\uparrow
    ↓\downarrow ↔\leftrightarrow ⇐\Leftarrow ⇒\Rightarrow ⇔\Leftrightarrow ↦\mapsto ↗\nearrow
    ↘\searrow ⟹\Longrightarrow ⟨\langle ⟩\rangle ⌈\lceil ⌉\rceil ⌊\lfloor ⌋\rfloor ⋯\cdots
    ✓\checkmark ✔\checkmark ✅\checkmark ✗\times ✘\times ✕\times ❌\times ★\bigstar ●\bullet ○\circ
    ◦\circ ■\blacksquare □\square ℝ\mathbb{R} ℕ\mathbb{N} ℤ\mathbb{Z} ℚ\mathbb{Q} ℂ\mathbb{C}
    𝔼\mathbb{E}""")
_ACCENTS = dict(zip("\u0300\u0301\u0302\u0303\u0304\u0306\u0307\u0308\u030a\u030b\u030c\u0323\u0327"
                    "\u0328\u0331", "`'^~=u.\"rHvdckb"))


def _accented(letter: str, accent: str) -> str:
    if accent not in _ACCENTS:
        return _char(letter) + _char(accent)
    return f"\\{_ACCENTS[accent]}{{{_char(letter)}}}"


@cache
def _char(c: str) -> str:
    """Un carattere del testo, in ASCII. Uno che i font di LaTeX non hanno (un'emoji, un ideogramma)
    esce col suo codice: ``[U+6F22]``."""
    if c in _WRITTEN or c.isascii() and (c.isprintable() or c in "\n\t"):
        return _WRITTEN.get(c, c)
    if c in _SYMBOLS:
        return f"${_SYMBOLS[c]}$"
    kind, *codes = unicodedata.decomposition(c).split() or [""]
    if codes and kind[0] != "<":  # una lettera, e il suo accento
        return _accented(chr(int(kind, 16)), chr(int(codes[0], 16)))
    if codes:
        frame = {"<super>": r"\textsuperscript{%s}", "<sub>": r"\textsubscript{%s}",
                 "<fraction>": " %s"}.get(kind, "%s")
        return frame % "".join(_char(chr(int(code, 16))) for code in codes)
    category = unicodedata.category(c)
    if category[0] in "ZC" or "\ufe00" <= c <= "\ufe0f":  # non si vede neanche nel Markdown
        return " " if category[0] == "Z" else ""
    logger.warning("Il LaTeX non ha «%s»: al suo posto c'è il codice, U+%04X", c, ord(c))
    return f"{{[}}U+{ord(c):04X}{{]}}"


# XeTeX e LuaTeX (e tectonic, che è XeTeX) non hanno ``\DeclareUnicodeCharacter``, e il font
# lascerebbe un vuoto: lì il carattere diventa un comando.
_DECLARED = (
    r"\ifdefined\DeclareUnicodeCharacter\DeclareUnicodeCharacter{%(code)s}{%(said)s}\else"
    r'\catcode"%(code)s=13\begingroup\lccode`\~="%(code)s\lowercase{\endgroup\protected\def~}'
    r"{%(said)s}\fi")


def _declared(bib: str) -> str:
    """Le stesse scritture per i caratteri del ``.bib``, che BibTeX copia come sono."""
    return "".join(_DECLARED % {"code": f"{ord(c):04X}", "said": _printed(c)} + "\n"
                   for c in sorted(set(bib)) if not c.isascii())


# ============================================================================
# Ciò che non si converte: codice, formule, caratteri con «\»
# ============================================================================

# A capo, ma nello stesso capoverso
_ON = r"\n(?![\s|>\#*+-]|\d+[.)]\s)"
_OPAQUE = re.compile(rf"""(?mx)
    <!--[\s\S]*?--> | <br\s*/?>
    | ^[ \t]* (?P<fence>```+|~~~+) [^\n`]* \n (?P<block>[\s\S]*?) (?:^[ \t]*(?P=fence)[ \t]*$|\Z)
    | (?<!`)(?P<ticks>`+)(?!`) (?P<code>(?:.|{_ON})+?) (?<!`)(?P=ticks)(?!`)
    | ^[ \t]* \$\$ (?P<display>(?:(?!\$\$|\n\s*\n)[\s\S])+) \$\$ [ \t]*$
    # Come pandoc: niente spazi accanto ai «$», e dopo quello che chiude niente cifre
    | (?P<dollars>\$\$?)(?=[^\s$]) (?P<formula>(?:\\.|[^\\$`\n]|{_ON})+?) (?<!\s)(?P=dollars)(?!\d)
    | \\(?P<escaped>[!-/:-@\[-`{{-~])""")


def _hide(text: str) -> str:
    """``text`` con codice, formule e caratteri protetti già in LaTeX (``_tex``)."""
    return _OPAQUE.sub(_hidden, re.sub(r"[\U000F0000-\U0010FFFF]", "\ufffd", text))


def _hidden(found: re.Match[str]) -> str:
    if found["fence"]:
        lines = [f"\\mbox{{}}{_code(line)}" for line in found["block"].rstrip("\n").split("\n")]
        return _tex("\\begin{flushleft}\\ttfamily\\small\n" + "\\\\\n".join(lines)
                    + "\n\\end{flushleft}")
    if found["code"]:
        return _tex(f"\\texttt{{{_code(found['code'].strip())}}}")
    if content := found["display"] or found["formula"]:
        if (latex := _formula(content.strip())) is None:  # sono dollari
            return "$" + _hide(found[0][1:])
        return _tex(f"\\[{latex}\\]" if found["display"] else f"${latex}$")
    return _tex(_char(found["escaped"])) if found["escaped"] else " "


def _code(line: str) -> str:
    """Con gli spazi e gli apici com'erano. Non ``verbatim``, che non va a capo e vuole solo i
    caratteri del font."""
    line = re.sub(r"^ | (?= )", _tex("~"), line.expandtabs(4))
    return _printed(line.replace("'", _tex("\\textquotesingle{}")))


def _formula(content: str) -> Optional[str]:
    """La formula in LaTeX, o None se LaTeX non la leggerebbe (graffe spaiate, «a_b_c») o se prende
    in mezzo una citazione: allora è testo fra due dollari."""
    rest, before = re.sub(r"'+", "^x", re.sub(r"\\(?:[A-Za-z]+|.)", "x", content)), ""
    while rest != before:  # le graffe, da quelle più interne
        if re.search(r"([_^])\s*[^\s{}]\s*(?:[_^]\s*[^\s{}]\s*)?\1|[_^]\s*(?:[_^}]|$)|_\d{4}_",
                     rest):
            return None
        before, rest = rest, re.sub(r"\{[^{}]*\}", "x", rest)
    if re.search(r"[{}]", rest):
        return None
    # In «\[ \]» ``align`` non può stare, ``aligned`` sì; e solo dentro un ambiente «&» allinea
    content = re.sub(r"(\\(?:begin|end)\{(?:align|gather))\*?\}", r"\1ed}", content)
    content = re.sub(r"(?<!\\)[%#]" if "\\begin" in content else r"(?<!\\)[%#&]", r"\\\g<0>",
                     content)
    return "".join(c if c.isascii() else f"{_SYMBOLS[c]} " if c in _SYMBOLS
                   else f"\\text{{{_char(c)}}}" for c in content)


_TARGET = r"<?([^\s<>()\U000F0000-\U0010FFFF]*(?:\([^\s()]*\)[^\s<>()\U000F0000-\U0010FFFF]*)*)>?"
_LINK = re.compile(rf"""(!?)\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\({_TARGET}(?:\s+"[^"]*")?\)|"""
                   r"""<?(https?://(?:[^\s<>()\[\]*\U000F0000-\U0010FFFF]|\([^\s<>()]*\))+"""
                   r"""(?<![.,;:!?'"’”_]))>?""")


def _label(found: re.Match[str]) -> str:
    return found[2] or found[3] or found[4]


def _link(found: re.Match[str]) -> str:
    target, label = found[3] or found[4], _label(found)
    if found[1]:
        return _tex(_image(target)) + (f" ({found[2]})" if found[2] else "")
    if not re.match(r"(?:https?|ftp|mailto):", target):  # «(#sezione)»: nel .tex non c'è
        return label
    url = re.sub(r"[%#&]", r"\\\g<0>", quote(target, safe="%#/:?=+,;@!()'*&~_.-"))
    if label == target and target.isascii():
        return _tex(f"\\url{{{url}}}")
    return _tex(f"\\href{{{url}}}{{") + label + _tex("}")


def _image(path: str) -> str:
    """L'immagine, o il suo nome in un riquadro se il file non c'è o LaTeX non lo sa leggere. Di un
    SVG, che LaTeX non legge, si usa il PDF che gli sta accanto."""
    path, wide = unquote(path), "0.8\\linewidth"
    if path.endswith(".svg"):
        path, wide = path.removesuffix(".svg") + ".pdf", "\\linewidth"
    name = f"\\fbox{{{_printed(path)}}}"
    if not re.fullmatch(r"(?ai)[\w ./+:@=,-]+\.(?:png|jpe?g|pdf)", path):
        return name
    graphics = (f"\\includegraphics[width={wide},height=0.85\\textheight,keepaspectratio]"
                f"{{{path}}}")
    return f"\\IfFileExists{{{path}}}{{{graphics}}}{{{name}}}"


def _inline(text: str, linked: Callable[[re.Match[str]], str] = _link) -> str:
    """Un pezzo di testo. ``_label`` per un titolo, che va anche nei segnalibri del PDF: dei link
    vogliono solo il testo."""
    text = _LINK.sub(linked, text)
    for command, marks in (
            ("textbf", r"(\*\*)(?=\S)(.+?)(?<=\S)\*\*|\b(__)(?=\S)(.+?)(?<=\S)__\b"),
            ("textit", r"(\*)(?=\S)(.+?)(?<=\S)\*|\b(_)(?=\S)(.+?)(?<=\S)_\b")):
        text = re.sub(marks, lambda found: (
            _tex(f"\\{command}{{") + (found[2] or found[4]) + _tex("}")), text, flags=re.DOTALL)
    return text


# ============================================================================
# Le righe: titoli, elenchi, tabelle
# ============================================================================

_KIND = re.compile(r"""(?x)\s*(?:(?P<blank>$)|(?P<rule>([-*_])(?:\s*\3){2,}\s*$)|(?P<row>\|.+\|\s*$)
    |(?P<heading>\#{1,6}\s+\S)|(?P<quote>>)|(?P<item>(?:[-*+]|\d{1,9}[.)])\s+\S))""")


def _numbered(text: str) -> str:
    """Una sezione nominata nel testo porta anche il suo numero: su carta il titolo non basta."""
    titles = dict.fromkeys(re.findall(r"(?m)^##?#?[ \t]+(.+?)[ \t#]*$", text))
    number = {title: _tex(f"Section~\\ref{{sec:{_slug(title)}}}") for title in titles}
    if not titles:
        return text
    one = "|".join(re.escape(title) for title in sorted(titles, key=len, reverse=True))
    # Una parola sola («Methodology») può essere una parola qualsiasi
    named = re.compile(rf"[“\"]({one})[,.]?[”\"]|(?<!\w)({one})(?![\w“”\"])")
    return "\n".join(line if re.match(r"\s*[#|]", line) else named.sub(
        lambda found: number[found[1]] if found[1] else
        f"{found[0]} ({number[found[2]]})" if " " in found[2] else found[0], line)
        for line in text.split("\n"))


def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", _visible(title).lower()).strip("-")


def _blocks(text: str, two_columns: bool = False) -> str:
    lines, kinds = text.split("\n"), list[Optional[str]]()
    for line in lines:
        kind = found.lastgroup if (found := _KIND.match(line)) else "text"
        if kind == "text" and kinds and kinds[-1] == "item" and line[0].isspace():
            kind = "item"  # il seguito della voce
        elif line.startswith("!") and _LINK.fullmatch(line.rstrip()):
            kind = "image"
        elif kind == "item" and kinds[-2:] == ["item", "blank"]:  # lo stesso elenco
            kinds[-1] = "item"
        kinds.append(kind)
    titles = [""]  # delle sezioni e delle sottosezioni, fin qui

    def headings(some: list[str]) -> str:
        titles.extend(re.findall(r"(?m)^\s*##?\s+(.+?)(?:\s+#+)?\s*$", "\n".join(some)))
        return _headings(some)

    made: dict[Optional[str], Callable[[list[str]], str]] = {
        "row": lambda some: _table(some, titles[-1], two_columns), "item": _list,
        "heading": headings, "image": lambda some: _figures(some, two_columns),
        "quote": lambda some: _quote(some, two_columns),
        "rule": lambda _: _tex("\\par\\noindent\\rule{\\linewidth}{0.4pt}\\par")}
    groups = groupby(zip(kinds, lines), lambda one: one[0])
    return "\n".join(made.get(kind, lambda text: _inline("\n".join(text)))(
        [line for _, line in group]) for kind, group in groups)


def _headings(lines: list[str]) -> str:
    commands = [r"\%s{" % ("sub" * level + "section") for level in range(3)] + [r"\paragraph{"] * 3
    found = [re.match(r"\s*(#+)\s+(.+?)(?:\s+#+)?\s*$", line).groups() for line in lines]
    return "\n".join(
        _tex(commands[len(marks) - 1]) + _inline(title, _label) + _tex(
            "}\\leavevmode" if len(marks) > 3 else f"}}\\label{{sec:{_slug(title)}}}")
        for marks, title in found)


def _untitled(text: str) -> str:
    """Una citazione a blocchi e l'abstract non hanno sezioni: un titolo è una riga in grassetto."""
    return re.sub(r"(?m)^[ \t]*#+[ \t]+(\S.*?)[ \t#]*$", r"\n**\1**\n", text)


def _quote(lines: list[str], two_columns: bool) -> str:
    text = "\n".join(re.sub(r"^\s*> ?", "", line) for line in lines)
    return "\n".join([_tex("\\begin{quote}"), _blocks(_untitled(text), two_columns),
                      _tex("\\end{quote}")])


def _figures(lines: list[str], two_columns: bool) -> str:
    """Un disegno (SVG) è largo come la pagina, anche se il testo è su due colonne."""
    def one(found: re.Match[str]) -> str:
        kind = "figure" + "*" * (two_columns and found[3].endswith(".svg"))
        return (_tex(f"\\begin{{{kind}}}[htbp]\n\\centering\n{_image(found[3])}\n\\caption{{")
                + _inline(found[2]) + _tex(f"}}\n\\end{{{kind}}}"))
    return "\n".join(one(_LINK.match(line)) for line in lines)


def _list(lines: list[str]) -> str:
    """Un elenco, con quelli che ha dentro. I numeri sono quelli del testo: LaTeX ricomincerebbe da
    1 a ogni interruzione."""
    result, indents = [], []
    for line in lines:
        item = re.match(r"(\s*)([-*+]|\d+[.)])\s+(.+)", line)
        if not item or not _KIND.match(line):
            result.append(_inline(line.strip()))
            continue
        indent = len(item[1].expandtabs(4))
        while len(indents) > 1 and indent < indents[-1]:
            indents.pop()
            result.append(_tex("\\end{itemize}"))
        if not indents or indent > indents[-1] + 1 and len(indents) < 4:  # LaTeX non ne ha di più
            indents.append(indent)
            result.append(_tex("\\begin{itemize}"))
        number = f"[{item[2]}]" if item[2][0].isdigit() else ""
        result.append(_tex(f"\\item{number} ") + _inline(item[3]))
    return "\n".join(result + [_tex("\\end{itemize}")] * len(indents))


def _cell(text: str) -> str:
    """Una cella è stretta: «BERT/CodeGPT/PLBART» deve poter andare a capo."""
    return _inline(text if _LINK.search(text) or "://" in text else re.sub(
        r"(?<=[^\W_]{3})/(?=[^\W_]{3})", "/" + _tex("\\allowbreak{}"), text))


def _visible(text: str) -> str:
    """Che cosa si vede di un testo: del LaTeX che ha già, solo i numeri delle citazioni."""
    return re.sub(r"[\U000F0000-\U0010FFFF]+", lambda found: "[00]" * (
        1 + found[0].count(_tex(","))) if _tex("\\cite") in found[0] else "", text)


_LINE = 104  # i caratteri di una riga di tabella, larga quanto la pagina


def _columns(rows: list[list[str]]) -> str:
    """Le colonne di una tabella. Se ci sta, larghe quanto ciò che hanno dentro; se no ognuna
    secondo le sue celle più lunghe, che fanno alta la riga."""
    cells = [[_visible(cell) for cell in column] for column in zip(*rows)]
    if sum(max(map(len, column)) + 2 for column in cells) <= _LINE:
        return "@{}" + "l" * len(cells) + "@{}"
    # Minimizza la somma, su tutte le celle, di (lunghezza / larghezza)^4: conta quasi solo la
    # più alta di ogni riga. Nessuna colonna più stretta della sua parola più lunga, se si può
    share = [sum(len(cell) ** 4 for cell in column) ** 0.2 for column in cells]
    least = [min(30, max(map(len, " ".join(column).split()), default=1)) / _LINE
             for column in cells]
    widths, fixed = [part / sum(share) for part in share], set[int]()
    while tight := {at for at, width in enumerate(widths) if width < least[at]} - fixed:
        fixed |= tight
        rest, free = 1 - sum(least[at] for at in fixed), sum(
            part for at, part in enumerate(share) if at not in fixed)
        if rest <= 0 or not free:
            break
        widths = [least[at] if at in fixed else rest * part / free
                  for at, part in enumerate(share)]
    room = rf"\dimexpr\linewidth-{2 * len(cells) - 2}\tabcolsep\relax"
    return "@{}" + "".join(
        rf">{{\raggedright\arraybackslash\hspace{{0pt}}}}p{{{int(1000 * width) / 1000:.3f}{room}}}"
        for width in widths) + "@{}"


def _table(lines: list[str], title: str, two_columns: bool) -> str:
    """Due righe ``| … |`` di seguito, o di più. Sta dov'è nel testo, e una lunga continua nella
    pagina dopo; su due colonne LaTeX non lo sa fare, e una lunga si divide. La didascalia dice di
    quale sezione è (``title``)."""
    if len(lines) < 2:
        return _inline(lines[0])
    rows = [[cell.strip() for cell in line.strip()[1:-1].split("|")] for line in lines]
    if all(re.fullmatch(r":?-+:?", cell) for cell in rows[1]):
        del rows[1]
    width = max(map(len, rows))
    rows = [row + [""] * (width - len(row)) for row in rows]
    columns = _tex(f"{{{_columns(rows)}}}\n")
    header, *written = [_tex(" & ").join(map(_cell, row)) + _tex(" \\\\\n") for row in rows]
    header = _tex("\\toprule\n") + header + _tex("\\midrule\n")
    small = _tex("\\footnotesize\\setlength{\\tabcolsep}{4pt}\n")
    stripe = _tex("\\addlinespace[3pt]\n")

    def caption(more: str = "", listed: str = "") -> str:
        return (_tex(f"\\caption{listed}{{") + _inline(title, _label) + _tex(f"{more}}}")
                if title else "")

    if not two_columns:
        end = _tex("\\\\\n" * bool(title))
        return (_tex("{") + small + _tex("\\begin{longtable}") + columns
                + caption() + end + header + _tex("\\endfirsthead\n")
                + caption(" (continued)", "[]") + end + header
                + _tex("\\endhead\n\\bottomrule\n\\endfoot\n") + stripe.join(written)
                + _tex("\\end{longtable}}"))
    parts, full = [list[str]()], 0
    for row, latex in zip(rows[1:], written):
        full += max(80, width * max(map(len, row)))  # i caratteri che ci starebbero
        if full > 2000 and parts[-1]:
            parts.append([])
            full = 0
        parts[-1].append(latex)
    return "\n".join(
        _tex("\\begin{table*}[htbp]\n\\centering") + small + caption(" (continued)" * bool(number))
        + _tex("\n\\begin{tabular}") + columns + header + stripe.join(part)
        + _tex("\\bottomrule\n\\end{tabular}\n\\end{table*}") for number, part in enumerate(parts))


def _footnotes(text: str) -> str:
    """``testo[^1]`` e ``[^1]: nota`` → ``\\footnote``; fra parentesi dove LaTeX non ne accetta. Una
    nota che nessuno richiama resta dov'è."""
    definition = re.compile(r"(?m)^\[\^([^\]\s]+)\]:[ \t]*(\S.*)$\n?")
    notes, used, lines = dict(definition.findall(text)), set(), []
    for line in text.split("\n"):
        start, end = (" (", ")") if line.lstrip()[:1] in ("|", "#", "!") else (
            _tex("\\footnote{"), _tex("}"))
        for name in () if definition.match(line) else re.findall(r"\[\^([^\]\s]+)\]", line):
            if name in notes:
                line = line.replace(f"[^{name}]", start + notes[name] + end)
                used.add(name)
        lines.append(line)
    return definition.sub(lambda found: "" if found[1] in used and notes[found[1]] == found[2]
                          else found[0], "\n".join(lines))


# ============================================================================
# Il file
# ============================================================================

def export_latex(md_content: str, output_path: Path, *, bib: Path, template: Optional[str] = None,
                 title: Optional[str] = None, author: str = "", strict_citations: bool = False,
                 unverified: Optional[list[dict[str, Any]]] = None) -> None:
    """Scrive il survey in ``output_path``.

    Args:
        bib: le voci delle opere citate; se non è accanto al ``.tex``, se ne mette lì una copia.
        template: al posto di quello della config.
        strict_citations: senza citazioni in ordine (``validate_citation_integrity``) non si scrive.
        unverified: le citazioni che non sono fra quelle verificate (``provenance.unverified``), per
            il rapporto; None se non si sa.

    Raises:
        CitationIntegrityError: con ``strict_citations``; che cosa non va è anche nel rapporto.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if strict_citations:
        blocked = None
        try:
            report = validate_citation_integrity(md_content, bib,
                                                 require_dblp=settings.citability.require_dblp)
        except CitationIntegrityError as exc:
            report, blocked = exc.report, exc
        output_path.with_name("citation_integrity_report.json").write_text(
            json.dumps(report | {"unverified": unverified}, ensure_ascii=False, indent=2,
                       sort_keys=True), encoding="utf-8")
        if blocked:
            raise blocked

    made = _stamped(markdown_to_latex(
        md_content, template=template or settings.output.latex_template, bib_file=bib.stem,
        bib=bib.read_text(encoding="utf-8") if bib.is_file() else "", title=title, author=author))
    if output_path.exists():
        there = output_path.read_text(encoding="utf-8", errors="replace")
        if there != _stamped(there.partition("\n")[2]):  # l'ha corretto qualcuno
            number = 1
            while (old := output_path.with_suffix(f".{number}.tex")).exists():
                number += 1
            output_path.rename(old)
            logger.warning("%s si rifà dal Markdown: quello corretto a mano è in %s", output_path,
                           old.name)
    output_path.write_text(made, encoding="utf-8")
    beside = output_path.with_name(f"{bib.stem}.bib")
    if not bib.is_file():
        logger.warning("%s cita %s, che non c'è", output_path, bib)
    elif not (beside.exists() and beside.samefile(bib)):
        shutil.copy2(bib, beside)
    print_success(f"LaTeX: {output_path}")


def _stamped(tex: str) -> str:
    """Il ``.tex`` con la sua impronta in cima: così si riconosce quello corretto a mano."""
    return (f"% Made again from the Markdown at every export. Sha256 of what follows: "
            f"{hashlib.sha256(tex.encode('utf-8')).hexdigest()}\n{tex}")


# Chi fa il PDF, in ordine: il primo si scarica da sé i pacchetti che gli mancano, e non legge il
# .aux che chi ha compilato a mano può aver lasciato a metà; l'altro non legge ~/.latexmkrc
_COMPILERS = {"tectonic": ["--hide=survey.aux"],
              "latexmk": ["-norc", "-pdf", "-interaction=nonstopmode", "-halt-on-error"]}
_LONGEST_S = 900  # il primo survey, coi pacchetti da scaricare


def make_pdf(tex: Path) -> Path:
    """Il PDF di un ``.tex``, accanto a lui, col compilatore che c'è sul computer. Si compila dov'è,
    con le sue immagini; i file di passaggio vanno in una cartella a parte.

    Raises:
        InfraError: non c'è un compilatore, o non ce l'ha fatta.
    """
    name, program = next(((one, found) for one in _COMPILERS if (found := shutil.which(one))),
                         ("", ""))
    if not program:
        raise InfraError(f"Per il PDF ci vuole un LaTeX, e non c'è né tectonic né latexmk: {tex} è "
                         "pronto, e si può compilare altrove col suo .bib")
    with tempfile.TemporaryDirectory(prefix="paperhunter-") as folder:
        try:
            done = subprocess.run([program, f"--outdir={folder}", *_COMPILERS[name], tex.name],
                                  cwd=tex.parent, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, timeout=_LONGEST_S)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise InfraError(f"{name} non ha fatto il PDF di {tex}: {exc}") from exc
        made = Path(folder, tex.name).with_suffix(".pdf")
        if done.returncode or not made.is_file():
            raise InfraError(f"{name} non ha fatto il PDF di {tex} (uscita {done.returncode}):\n"
                             + done.stdout.decode("utf-8", "replace").strip()[-1500:]
                             + "\nUn errore del testo si corregge nel Markdown: il .tex si rifà"
                             + f". {tex.stem}.pdf è ancora quello di prima" * tex.with_suffix(
                                 ".pdf").exists())
        write_atomic(path := tex.with_suffix(".pdf"), made.read_bytes())
    print_success(f"PDF: {path}")
    return path
