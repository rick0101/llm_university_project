"""I comandi del README, uno dopo l'altro in una cartella vuota: dalla ricerca al survey.

Ogni comando è un processo vero, con la ``config.yaml`` del progetto; è finta solo la rete
(``tests/world_fakes.py``). Ciò che i comandi si lasciano l'uno all'altro si prova solo qui.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest

from tests import world_fakes
from tests.test_docs import README, ROOT, _commands


class Shell:
    """Una cartella di lavoro coi PDF, il ``.env`` e un LaTeX finto; una chiamata lancia una riga
    del README."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        world_fakes.prepare(folder)
        (latex := folder / "bin" / "tectonic").parent.mkdir()
        latex.write_text("#!/bin/sh\ncat survey.tex references_final.bib > ${1#*=}/survey.pdf\n")
        latex.chmod(0o755)

    def __call__(self, words: list[str]) -> str:
        module = words[words.index("-m") + 1:] if words[0] == "python" else words
        env = {"PATH": f"{self.folder / 'bin'}{os.pathsep}{os.environ['PATH']}",
               "HOME": str(self.folder), "PYTHONPATH": str(ROOT),
               # Chi li ha nel suo .env cercherebbe anche lì, o su un altro corpus.
               "SEMANTIC_SCHOLAR_API_KEY": "", "PAPERHUNTER_CORPUS": ""}
        done = subprocess.run([sys.executable, "-B", "-m", "tests.world_fakes", *module], env=env,
                              cwd=self.folder, capture_output=True, text=True, timeout=300)
        assert done.returncode == 0, "\n".join([" ".join(words), done.stdout[-3000:],
                                                 done.stderr[-3000:]])
        return done.stdout

    def run_dir(self, command: str) -> Path:
        return max((self.folder / "output/runs").glob(f"{command}-*"))  # l'ultimo


@pytest.fixture(scope="module")
def shell(tmp_path_factory):
    return Shell(tmp_path_factory.mktemp("from_pdfs"))


def _section(title: str) -> list[list[str]]:
    """I comandi del progetto in una sezione del README."""
    text = re.search(rf"^## {title}\n(.*?)(?=^## )", README, re.M | re.S)[1]
    return [words for words in _commands(text)
            if words[0] == "paperhunter" or words[:2] == ["python", "-m"] and "." in words[2]]


def test_from_the_pdfs_to_the_survey(shell):
    commands = [*_section("Installazione"), *_section("Un survey dall'inizio alla fine")]
    names = [words[1] for words in commands if words[0] == "paperhunter"]
    assert names[:4] == ["search", "prepare", "write", "write"]
    said = defaultdict(str)
    for words in commands:
        said[words[1]] += shell([shell.run_dir("write").name if word == "RUN_ID" else word
                                 for word in words])
        if words[1:] == ["write"]:
            _check_survey(shell.run_dir("write"))
            if (ROOT / "eval").is_dir():  # l'harness di valutazione, un programma a parte
                from eval.tests import from_a_run

                from_a_run.check(shell.run_dir("write"), shell.folder / "measures",
                                 len(world_fakes.CORPUS))
    # Gli altri paper sono nella cartella: quelli che mancano li ha trovati e scaricati la ricerca.
    assert "15 paper trovati: 7 già nel corpus, 8 da giudicare" in said["search"]
    assert "PDF nuovi: 7 in " in said["search"] and "Ora: paperhunter prepare" in said["search"]
    assert "Non tutti i documenti" not in said["prepare"]
    assert "Costo stimato coi modelli di adesso" in said["write"]
    assert "28 documenti" in said["stats"] and "BaselineBench" in (
        shell.folder / "output/proposals/snowball.md").read_text()
    assert "Guard" in said["query"] and "writer" in said["usage"]
    assert "Per il PDF: paperhunter export --pdf" in said["write"]
    assert "{IEEEtran}" in (shell.run_dir("write") / "survey/survey.pdf").read_text()  # l'ultimo


def test_another_topic_has_a_corpus_of_its_own(tmp_path):
    """Un modulo che si tenesse le impostazioni prima che il corpus sia scelto lavorerebbe su un
    altro: si vede solo con un processo per comando."""
    shell = Shell(tmp_path)
    said = shell(["paperhunter", "search", "--topic", "vulnerable code", "--corpus", "codice"])
    assert "15 paper trovati: 0 già nel corpus" in said
    assert "Ora: paperhunter --corpus codice prepare" in said
    shell(["paperhunter", "--corpus", "codice", "ingest"])
    said = shell(["paperhunter", "stats", "--corpus", "codice"])
    assert "«vulnerable code»: 14 PDF" in said and "14 documenti" in said
    # Senza l'indice di DBLP, come dice il README per un tema che non è di informatica.
    with (tmp_path / "corpora/codice/corpus.yaml").open("a") as file:
        file.write('resolve:\n  dblp_index: ""\n')
    said = shell(["paperhunter", "--corpus", "codice", "resolve"])
    assert "ESATTO" in said and "Da riprovare" not in said
    (run,) = (tmp_path / "corpora/codice/output/runs").glob("resolve-*/manifest.json")
    assert json.loads(run.read_text())["starts"][0]["services"]["dblp"] == "not-used"
    assert {path.name for path in (tmp_path / "corpora/codice").iterdir()} == {
        "corpus.yaml", "data", "output", "pdf", "searches"}
    assert not (tmp_path / "output").exists() and not (tmp_path / "data").exists()


def _check_survey(run: Path) -> None:
    text = (run / "survey/survey.md").read_text()
    assert {path.name for path in (run / "survey").iterdir()} == {
        "survey.md", "survey.tex", "references_final.bib", "provenance.json", "provenance.md",
        "citation_integrity_report.json", "figures"}
    assert text.count("](figures/") == 3
    papers = json.loads((run / "paper_coverage.json").read_text())["papers"]
    assert len(papers) == len(world_fakes.CORPUS)
    for paper in papers:
        assert paper["shown"] and paper["cited_in"], paper
    assert "The corpus has 28 papers" in text and "## Abstract" in text
    assert not re.search(r"\[P\d", text) and "Draft" not in text
    # Due giudici, e nessuno si fa ingannare.
    assert "second model (mistralai/mistral-5-flash)" in text
    assert ("anthropic/claude-opus-5.6 wrote the introduction, the open challenges and the "
            "conclusion, each in one go. Every specific statement") in text
    assert "which also wrote" in text and "by a third" not in text
    assert re.search(r"of \d+, none was accepted", text)
