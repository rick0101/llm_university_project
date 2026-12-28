"""Dal Markdown al LaTeX. Che compili si è provato con tectonic, fuori di qui; qui si prova ciò che
lo garantisce. Il controllo delle citazioni è in ``test_deepseek_strict_citations.py``, i file di un
``write`` intero in ``test_assembler_agent.py``.
"""

from __future__ import annotations

import json
import random
import re

import pytest

import paperhunter.config as cfg
from paperhunter.errors import InfraError
from paperhunter.postprocessing.latex_exporter import (
    CitationIntegrityError,
    cited_in,
    export_latex,
    make_pdf,
    markdown_to_latex,
)


def body_of(markdown):
    latex = markdown_to_latex("# T\n\n" + markdown)
    return latex[latex.index("\\maketitle") + 10:latex.index("\\bibliographystyle")].strip()


def keys_of(latex):
    return [key.strip() for found in re.findall(r"\\cite\{(.*?)\}", latex)
            for key in found.split(",")]


@pytest.mark.parametrize("markdown, latex", [
    # Ciò che è testo è testo
    ("R&D, 100%, #1, a_b_c, x^2, ~5, {k}, C:\\temp and 2 * 3",
     r"R\&D, 100\%, \#1, a\_b\_c, x\textasciicircum{}2, \textasciitilde{}5, \{k\}, "
     r"C:\textbackslash{}temp and 2 {*} 3"),
    (r"50\% of \*all\* \[x\]", r"50\% of {*}all{*} {[}x{]}"),
    ("The [MASK] of [Table_1], [INST]", r"The {[}MASK{]} of {[}Table\_1{]}, {[}INST{]}"),
    ("- [ ] To do\n- [x] Done",
     "\\begin{itemize}\n\\item {[} {]} To do\n\\item {[}x{]} Done\n\\end{itemize}"),
    ("% not a comment", r"\% not a comment"),
    # Dollari e formule
    ("From $5 to $6, $5M-$10M", r"From \$5 to \$6, \$5M-\$10M"),
    ("If $x_1 ≤ 10%$ and $a_b_c$, $\\frac{a}{b$",
     r"If $x_1 \leq  10\%$ and \$a\_b\_c\$, \$\textbackslash{}frac\{a\}\{b\$"),
    ("$$\nx^2\n$$", r"\[x^2\]"),
    # Codice
    ("`a_b  --c [Zou_2023_GCG] $x$`",
     r"\texttt{a\_b~ -{}-c {[}Zou\_2023\_GCG{]} \$x\$}"),
    ("```python\n# it's\n  **x** & [Zou_2023_GCG]\n```",
     "\\begin{flushleft}\\ttfamily\\small\n\\mbox{}\\# it\\textquotesingle{}s\\\\\n"
     "\\mbox{}~ {*}{*}x{*}{*} \\& {[}Zou\\_2023\\_GCG{]}\n\\end{flushleft}"),
    # Unicode: con pdfLaTeX un carattere sconosciuto ferma la compilazione
    ("τ‑bench × 10⁻³, “two ‘one’” — x̄ Mu\u0308ller\u202fß 5\u2126 漢",
     r"$\tau$-bench $\times$ 10\textsuperscript{$-$}\textsuperscript{3}, ``two `one'{}'' --- "
     r"\={x} M\"{u}ller \ss{} 5$\Omega$ {[}U+6F22{]}"),
    # Link, immagini, note
    ("[a_b](https://a.org/a_b?x&y#z), https://a.org/100%25. [Here](#there)",
     r"\href{https://a.org/a_b?x\&y\#z}{a\_b}, \url{https://a.org/100\%25}. Here"),
    ("One[^1] and [^2].\n\n[^1]: A **note**.",
     r"One\footnote{A \textbf{note}.} and {[}\textasciicircum{}2{]}."),
    # In una citazione a blocchi LaTeX non accetta sezioni
    ("> # A\n> B", "\\begin{quote}\n\n\\textbf{A}\n\nB\n\\end{quote}"),
    # Elenchi: i numeri sono quelli del testo
    ("3. A\n   - *B*\n\n4. C\nD",
     "\\begin{itemize}\n\\item[3.] A\n\\begin{itemize}\n\\item \\textit{B}\n\n\\end{itemize}\n"
     "\\item[4.] C\n\\end{itemize}\nD"),
])
def test_what_the_reader_sees(markdown, latex):
    assert body_of(markdown) == latex


def test_a_table_keeps_every_cell():
    table = body_of("| A | B |\n|:--|---|\n| [MASK] |\n| 1 | `x|y` | [Zou_2023_GCG] |")
    head, *rows = re.findall(r"(?m)^(?:\\addlinespace\[3pt\]\n)?(.*) \\\\$", table)
    assert [head, *rows] == [  # il titolo due volte: la seconda per la pagina dopo
        "A & B & ", "A & B & ", "{[}MASK{]} &  & ", r"1 & \texttt{x|y} & \cite{Zou_2023_GCG}"]
    long = "| Name | About |\n|---|---|\n" + "\n".join(
        f"| n{number} | {'word ' * 30} |" for number in range(40))
    names = [str(number) for number in range(40)]
    assert re.findall(r"n(\d+) &", body_of(long)) == names
    assert body_of(long).count(r"\begin{longtable}") == 1
    # Su due colonne una tabella non continua nella pagina dopo: si divide
    two = markdown_to_latex(long, template="ieeetran")
    assert two.count("Name & About") == two.count(r"\end{table*}") > 1
    assert re.findall(r"n(\d+) &", two) == names and "longtable}{" not in two


def widths_of(markdown):
    return [float(width) for width in re.findall(r"p\{([\d.]+)\\dimexpr", body_of(markdown))]


def test_a_column_is_as_wide_as_what_it_says():
    """Le celle lunghe hanno più spazio, e una parola non si spezza se si può; una tabella piccola
    non si allarga a tutta la pagina."""
    row = f"| DefensiveTokens [Zou_2023_GCG] | {'a few words ' * 3} | {'many words ' * 20} |"
    name, few, many = widths_of(f"| A | B | C |\n|---|---|---|\n{row}\n{row}")
    assert name * 104 > len("DefensiveTokens [1]") - 0.2 and many > 2 * few
    assert 0.98 < name + few + many <= 1
    assert sum(widths_of(f"| A | B |\n|---|---|\n| {'x' * 300} | {'y' * 300} |")) <= 1
    assert "\\begin{longtable}{@{}ll@{}}" in body_of("| Papers | 383 |\n| Cards | 383 |")


def test_a_list_of_names_in_a_cell_can_go_to_the_next_line():
    """«BERT/CodeGPT/PLBART» uscirebbe dalla colonna; «and/or» sta com'è."""
    cells = body_of("| Work | Tested on |\n|---|---|\n| A | BERT/CodeGPT/PLBART and/or T5 |")
    assert "BERT/\\allowbreak{}CodeGPT/\\allowbreak{}PLBART and/or T5" in cells
    linked = body_of("| Work |\n|---|\n| ![a](figs/plot.png) |")
    assert "\\includegraphics" in linked and "allowbreak" not in linked


def test_a_table_says_what_section_it_is_of():
    """Porta il titolo della sezione o della sottosezione, non di ciò che c'è dentro. Senza una
    sezione non ha didascalia."""
    table = "| A | B |\n|---|---|\n"
    markdown = (f"{table}| 1 | 2 |\n\n## One\n\n### Two ###\n\n#### Three\n\n{table}"
                + f"| n | {'word ' * 30} |\n" * 20
                + f"\n## R&D [here](https://a.org)\n\n{table}| 1 | 2 |")
    captions = re.findall(r"\\caption(\[\])?\{(.*)\}\\\\\n\\toprule", body_of(markdown))
    assert captions == [("", "Two"), ("[]", "Two (continued)"),
                        ("", r"R\&D here"), ("[]", r"R\&D here (continued)")]
    two = markdown_to_latex("# T\n\n" + markdown, template="ieeetran")
    first, *others, last = re.findall(r"\n\\caption\{(.*)\}\n\\begin\{tabular\}", two)
    assert (first, set(others), last) == ("Two", {"Two (continued)"}, r"R\&D here")


def test_a_section_named_in_the_text_has_its_number():
    """Su carta il titolo non basta. Una parola sola può non essere un titolo."""
    latex = body_of("## Methodology\n\nAfter Methodology, Jailbreak Attacks follow (see “Prompt "
                    "Defenses”).\n\n| Jailbreak Attacks |\n|---|\n| x |\n\n"
                    "## Jailbreak Attacks\n\nJailbreak Attacksters.\n\n### Prompt Defenses ###")
    assert ("After Methodology, Jailbreak Attacks (Section~\\ref{sec:jailbreak-attacks}) follow "
            "(see Section~\\ref{sec:prompt-defenses}).") in latex
    assert "\\section{Jailbreak Attacks}\\label{sec:jailbreak-attacks}" in latex
    assert "\\subsection{Prompt Defenses}\\label{sec:prompt-defenses}" in latex
    assert latex.count("\\ref") == 2


BLOCKS = [
    "W costs $5 [Zou_2023_GCG], *W* $6 [Li_2024_X; Zou_2023_GCG]. 100% **W_a & b**",
    "- W [MASK]\n- [ ] W\n    - W `x_W` $a_1$\n      W", "7. W\n\n8. [Li_2024_X, see W]\nW",
    "| W | R&D |\n|---|---|\n| [W] | **W | `a|W` |\n| [Zou_2023_GCG]: W[^1] |", "| W | alone |",
    "![W of [Li_2024_X] #1](figs/W_a.png)", "## W & [W](https://a.org/#x) [Li_2024_X]",
    "##### W_a", "> # W\n> - W 50%\n>\n> W", "```\nW # 'x' % \\ { [Dup_2020_X]\n\n~W\n```",
    "W ``` {W} \\W ^ ~ $",
    "W[^1] “W” α≤3 漢 https://a.org/W_a?x=1&y=2#z%20 \\cite{W}", "[^1]: W ~^ [Zou_2023_GCG]", "---",
    "$$\\sum_{W} x_i \\% ≤ 3$$\nW", "<!-- c -->\n% W", "**W *W** W* _W_ __W",
    "[W](a_a) [^2]\n\n[^2]: W",
]


@pytest.mark.parametrize("seed", range(60))
def test_whatever_the_survey_the_latex_is_sound(seed):
    """Graffe e ambienti si chiudono, è tutto ASCII, nessuna parola manca, e si cita ciò che
    ``cited_in`` dice."""
    chance, words = random.Random(seed), []

    def word(_):
        words.append(f"w{len(words)}w")
        return words[-1]

    markdown = "\n\n".join(re.sub("W", word, block) for block in chance.choices(BLOCKS, k=12))
    latex = body_of(markdown)
    assert latex.isascii() and not re.search(r"(?<!\\)[#%]", latex)
    assert not set(words) - set(re.findall(r"w\d+w", latex))
    assert set(keys_of(latex)) == set(cited_in(markdown)) <= {"Zou_2023_GCG", "Li_2024_X"}
    open_ones = []
    for what, name in re.findall(r"\\(begin|end)\{(.*?)\}", latex):
        assert what == "begin" or open_ones.pop() == name
        open_ones += [name] * (what == "begin")
    depth = [0]
    for brace in re.findall(r"[{}]", re.sub(r"\\[\\{}]", "", latex)):
        depth.append(depth[-1] + (1 if brace == "{" else -1))
    assert not open_ones and min(depth) == depth[-1] == 0


@pytest.mark.parametrize("text, keys", [
    ("As [Stephan_2020_Words_ab12cd] and [Figueroa_2021_Tables_ab12cd; Table_1] say.",
     ["Stephan_2020_Words_ab12cd", "Figueroa_2021_Tables_ab12cd"]),
    ("A score in [0, 1) means it [Zou_2023_GCG].", ["Zou_2023_GCG"]),
    ("As [Tableau_2020_Words_ab12cd] says.", ["Tableau_2020_Words_ab12cd"]),
    ("Twice [Zou_2023_GCG, Li_2024_X] and [Zou_2023_GCG].",
     ["Zou_2023_GCG", "Li_2024_X", "Zou_2023_GCG"]),
    ("Not `[Zou_2023_GCG]` nor $x$, but $5 [Zou_2023_GCG], 6$.", ["Zou_2023_GCG"]),
    ("See [Table_1], [Figure_3a], [Step_2], [Section 2_1] and [Zou_2023_GCG](https://a.org).", []),
])
def test_what_is_a_citation(text, keys):
    """La bibliografia, il rapporto e il LaTeX le trovano allo stesso modo."""
    assert cited_in(text) == keys
    assert keys_of(body_of(text)) == keys


# ============================================================================
# Il documento
# ============================================================================

SURVEY = """\
# A Survey on LLM Security

## Abstract

This survey reviews attacks [Zou_2023_GCG].

---

## Introduction

Large language models have vulnerabilities [Zou_2023_GCG].
"""


@pytest.mark.parametrize("template, first, style", [
    ("acl", r"\documentclass[11pt,a4paper]{article}", "IEEEtranN"),
    ("ieeetran", r"\documentclass[conference]{IEEEtran}", "IEEEtran"),
    ("plain", r"\documentclass[12pt,a4paper]{article}", "IEEEtranN"),
])
def test_the_document(template, first, style):
    latex = markdown_to_latex(SURVEY, template=template, bib_file="refs.bib", author="J. & K.")
    assert latex.startswith(first)
    assert "\\title{A Survey on LLM Security}\n\\author{J. \\& K.}" in latex
    assert latex.endswith(
        "\\maketitle\n\n\\begin{abstract}\nThis survey reviews attacks~\\cite{Zou_2023_GCG}.\n"
        "\\end{abstract}\n\n\\section{Introduction}\\label{sec:introduction}\n\n"
        "Large language models have vulnerabilities~\\cite{Zou_2023_GCG}.\n\n"
        f"\\bibliographystyle{{{style}}}\n\\bibliography{{refs}}\n\n\\end{{document}}\n")
    # Citazioni a numeri: per natbib quelle di partenza sono autore-anno
    assert (r"\usepackage[numbers,sort&compress]{natbib}" in latex) == (template != "ieeetran")


@pytest.mark.parametrize("markdown, title", [
    ("\n\n# Title *here* & [there](#x)\n\nBody.", r"Title \textit{here} \& there"),
    ("\nNo heading\n\nText.", r"Ours \& theirs"),
])
def test_the_title(markdown, title, monkeypatch):
    monkeypatch.setattr(cfg.settings.output, "title", "Ours & theirs")
    assert f"\\title{{{title}}}" in markdown_to_latex(markdown)
    assert r"\title{Mine \& yours}" in markdown_to_latex(markdown, title="Mine & yours")


def test_the_abstract_is_not_a_section_too():
    latex = markdown_to_latex("# T\n\n## ABSTRACT\n\nAbout.\n\n---\n\n## Intro\n\nText.\n")
    assert "\\begin{abstract}\nAbout.\n\\end{abstract}\n\n\\section{Intro}" in latex
    assert r"\begin{abstract}" not in markdown_to_latex("# T\n\n## Intro\n\nText.\n")


@pytest.mark.parametrize("template", ["acl", "plain", "ieeetran"])
def test_a_long_survey_has_its_contents(template):
    """Dopo il sommario, o in cima se non c'è; mai su due colonne."""
    def body(parts, abstract=""):
        return markdown_to_latex("# T\n\n" + abstract + "".join(
            f"## Part {n}\n\n### One\n\nText.\n\n" for n in range(parts)), template=template)

    contents = "\\tableofcontents\n\\clearpage\n\n\\section{Part 0}"
    for latex, before in ((body(7, "## Abstract\n\nAbout.\n\n"), "\\end{abstract}"),
                          (body(7), "\\maketitle")):
        assert (f"{before}\n\n{contents}" in latex) == (template != "ieeetran")
    assert "\\tableofcontents" not in body(6)


def test_what_bibtex_copies_from_the_bibliography():
    """Le voci del ``.bib`` hanno caratteri che pdfLaTeX non conosce, e che con XeTeX il font può
    non avere: lì mancherebbero senza un errore."""
    latex = markdown_to_latex(SURVEY, bib="title = {A {$x$} → ạ B漢}")
    said = [("1EA1", r"\d{a}"), ("2192", r"$\rightarrow$"), ("6F22", "{[}U+6F22{]}")]
    assert re.findall(r"\\DeclareUnicodeCharacter\{(\w+)\}\{(.*)\}\\else", latex) == said
    assert re.findall(r'\\else\\catcode"(\w+)=13.*"\1\\lowercase\{.*\\def~\}\{(.*)\}\\fi',
                      latex) == said


def test_an_unknown_template_is_refused():
    with pytest.raises(ValueError, match="non supportato"):
        markdown_to_latex(SURVEY, template="unknown")


# ============================================================================
# Il file
# ============================================================================

@pytest.fixture
def compiler(tmp_path, monkeypatch):
    """Un LaTeX finto: il nome e che cosa fa, in sh. Nel PATH c'è solo lui."""
    (folder := tmp_path / "bin").mkdir()
    monkeypatch.setenv("PATH", str(folder))

    def install(name, script):
        (folder / name).write_text("#!/bin/sh\nfor a; do case $a in --outdir=*) out=${a#*=};; esac"
                                   f"; done\n{script}\n")
        (folder / name).chmod(0o755)
    return install


def test_the_pdf(tmp_path, compiler):
    """Lo fa il compilatore che c'è, in una cartella sua, col ``.tex`` e il suo ``.bib``."""
    (into := tmp_path / "survey").mkdir()
    (tex := into / "survey.tex").write_text("T")
    (into / "refs.bib").write_text("B")
    (into / "figures").mkdir()
    (into / "figures" / "a.png").write_text("I")
    with pytest.raises(InfraError, match="né tectonic né latexmk"):
        make_pdf(tex)
    whole = ("read t < survey.tex; read b < refs.bib; read i < figures/a.png; "
             "echo aux > $out/survey.aux; echo $t$b$i $@")
    compiler("latexmk", f"{whole} > $out/survey.pdf")
    assert make_pdf(tex) == into / "survey.pdf"
    assert re.match("TBI --outdir=.* -norc -pdf ", (into / "survey.pdf").read_text())
    compiler("tectonic", f"{whole} > $out/survey.pdf")
    assert make_pdf(tex).read_text().startswith("TBI --outdir=")  # se ci sono tutti e due
    assert sorted(one.name for one in into.iterdir()) == [
        "figures", "refs.bib", "survey.pdf", "survey.tex"]


@pytest.mark.parametrize("script, said", [
    ("echo 'too many braces' >&2; echo x > $out/survey.pdf; exit 1",
     r"uscita 1\):\ntoo many braces"),
    ("echo done", r"uscita 0\):\ndone")])
def test_a_pdf_that_does_not_come(tmp_path, compiler, script, said):
    compiler("tectonic", script)
    (tmp_path / "survey.tex").write_text("T")
    with pytest.raises(InfraError, match=said):
        make_pdf(tmp_path / "survey.tex")
    assert not (tmp_path / "survey.pdf").exists()


def test_the_bibliography_goes_beside_the_latex(tmp_path):
    bib = tmp_path / "refs.bib"
    bib.write_text("@article{test, title={Test}}")
    out = tmp_path / "deep/nested/survey.tex"
    for _ in range(2):  # la seconda volta quella copiata è già lì
        export_latex(SURVEY, out, bib=bib, template="plain")
        assert (out.parent / "refs.bib").read_text() == bib.read_text()
        bib.write_text("@article{other, title={Test}}")
    assert "\n\\documentclass[12pt" in out.read_text() and "{refs}" in out.read_text()
    export_latex(SURVEY, out, bib=out.parent / "refs.bib")
    assert (out.parent / "refs.bib").read_text() == bib.read_text()


def test_without_a_bibliography_only_a_strict_export_stops(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(cfg.settings.output, "latex_template", "ieeetran")
    out, bib = tmp_path / "survey.tex", tmp_path / "none.bib"
    unverified = [{"key": "Zou_2023_GCG"}]
    with pytest.raises(CitationIntegrityError, match="file BibTeX finale assente"):
        export_latex(SURVEY, out, bib=bib, strict_citations=True, unverified=unverified)
    report = json.loads((tmp_path / "citation_integrity_report.json").read_text())
    assert not report["passed"] and report["unverified"] == unverified and not out.exists()
    export_latex(SURVEY, out, bib=bib)
    assert "{IEEEtran}" in out.read_text() and "none.bib, che non c'è" in caplog.text
