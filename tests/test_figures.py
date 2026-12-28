"""Le tre figure del survey: che cosa dicono, e i file che ne escono."""

from __future__ import annotations

import re
from datetime import date
from types import SimpleNamespace

import pymupdf
import pytest

from paperhunter import config as cfg
from paperhunter.agents.state import SectionOutline
from paperhunter.catalog.store import Catalog
from paperhunter.postprocessing import survey_files
from paperhunter.postprocessing.latex_exporter import markdown_to_latex
from paperhunter.resolve import identity
from paperhunter.resolve.records import Record
from paperhunter.structure import figures, methodology
from paperhunter.structure.figures import Column, Row, Step
from paperhunter.structure.methodology import Fact
from tests.test_corpus_map import world  # noqa: F401
from tests.test_index import index, model  # noqa: F401
from tests.test_ingest import corpus, grobid  # noqa: F401
from tests.test_methodology import WORKS, outlined, searched, ten  # noqa: F401


def read(path) -> tuple[str, pymupdf.Rect]:
    """Il testo del disegno; niente deve uscire dalla pagina."""
    with pymupdf.open(path.with_suffix(".pdf")) as pdf:
        (page,) = pdf
        words = page.get_text("words")
        assert all(page.rect.contains(pymupdf.Rect(word[:4])) for word in words)
        return " ".join(page.get_text().split()), page.rect


LONG = "Pneumonoultramicroscopicsilicovolcanoconiosis" * 3
DRAWINGS = {
    "flow": lambda into: figures.flow(
        [Step("Results", 1234, ["from β-lactam trials 中文", "word " * 60]), Step(LONG, 5)], into),
    "columns": lambda into: figures.columns(
        [Column("Q4", "2023", 0, 1200), Column("Q1", "2024", 0, 0), Column("Q2", "2024", 3, 4)],
        ("published", "preprint"), into),
    "tree": lambda into: figures.tree(
        [Row("Part", None, False), Row(LONG, 7, True), Row("Alone", 12, False)], into)}


@pytest.mark.parametrize("name, said", [
    ("flow", ["Results 1,234", "β-lactam", "中文"]),
    ("columns", ["1,200", "Q1", "2023", "published", "7"]), ("tree", ["Part", "Alone", "12"])])
def test_a_drawing_is_two_files_always_the_same(tmp_path, name, said):
    DRAWINGS[name](tmp_path / "figures/a")
    text, page = read(tmp_path / "figures/a")
    assert page.width == figures.WIDTH and all(one in text for one in said), text
    files = sorted((tmp_path / "figures").iterdir())
    assert [path.name for path in files] == ["a.pdf", "a.svg"]
    before = [path.read_bytes() for path in files]
    assert before[1].lstrip().startswith((b"<?xml", b"<svg")) and b"<text" not in before[1]
    DRAWINGS[name](tmp_path / "figures/a")
    assert [path.read_bytes() for path in files] == before


@pytest.fixture
def run(monkeypatch, tmp_path):
    monkeypatch.setattr(methodology.runs, "current", lambda: SimpleNamespace(run_dir=tmp_path))
    return tmp_path


def drawn(world, papers) -> tuple:  # noqa: F811
    made = outlined(world, *papers)
    return made, methodology.illustrated(made.outline, made.facts)


def test_the_figures_have_the_numbers_of_the_text(ten, run):  # noqa: F811
    made, facts = drawn(ten, WORKS[:5])
    assert facts["figures"].value == "selection, dates, map"
    selection, _ = read(run / "figures/selection")
    for step in ("Results of the searches 7", "Distinct titles 6", "Papers in the corpus 11",
                 "Distinct works 10", "Assigned to the sections of the body 5"):
        assert step in selection, selection
    for beside in ("2 searches in ArXiv and Hugging Face, between March 2026 and May 2026",
                   "1 added by hand", "The others:", "1 not about the topic of the survey"):
        assert beside in selection, selection
    last = methodology._chain(methodology._shown(facts))[-1]
    assert last.number == 5 and last.notes[0] == "The others:"  # accanto a chi ha un posto
    dates, _ = read(run / "figures/dates")
    assert "1 2021 0 2022 4 2023" in dates, dates  # cinque: la rassegna non c'è
    tree, _ = read(run / "figures/map")
    assert re.search(r"Related Surveys 1 Attacks One 5", tree), tree

    text = methodology.text(facts)
    assert "| Step |" not in text and "| Step |" in made.sections["methodology"].marked
    assert re.findall(r"!\[(.*?)\.? ?[^.]*\]\((.*)\)", text) and [
        name for name in re.findall(r"\]\((figures/\w+)\.svg\)", text)] == [
            "figures/selection", "figures/dates", "figures/map"]
    assert ("![When the 5 papers assigned to the body were first made public. The searches were "
            "run between March 2026 and May 2026, and could not find what came later.]") in text


def test_without_a_run_there_is_the_table(ten, monkeypatch):  # noqa: F811
    monkeypatch.setattr(methodology.runs, "current", lambda: None)
    made, facts = drawn(ten, WORKS[:5])
    assert facts == made.facts and "| Step |" in methodology.text(facts)


def put(number: int, published: str | None, year: int, kind: str = "preprint") -> str:
    """Un lavoro pubblicato quel giorno; senza il giorno se ne sa solo l'anno."""
    name = f"arxiv:2001.0{number:04}"
    with Catalog(cfg.settings.catalog.path) as catalog, catalog.transaction():
        identity.put(catalog, name, (Record(
            "arxiv", "2026-01-01", name[6:], f"Work {number}", ("Ada Rossi",), year, None, kind,
            arxiv_id=name[6:], published=published),), "1")
    return name


def by_date(world, *works) -> tuple:  # noqa: F811
    world.papers("c")
    names = [put(number, *work) for number, work in enumerate(works)]
    with Catalog(cfg.settings.catalog.path) as catalog:
        assert catalog.get_work(names[0]).first_public_date in (None, date(2024, 2, 1))
        return methodology._by_date(catalog, [*names, names[0]])  # uno due volte vale uno


def test_few_years_are_shown_by_quarter_without_gaps(world):  # noqa: F811
    bars, undated = by_date(world, ("2024-02-01", 2024), ("2024-03-31", 2024, "journal"),
                            ("2024-10-01", 2025), *[("2024-11-01", 2024)] * 7, (None, 2024))
    assert bars == [Column("Q1", "2024", 1, 1), Column("Q2", "2024", 0, 0),
                    Column("Q3", "2024", 0, 0), Column("Q4", "2024", 0, 8)] and undated == 1


def test_if_too_many_have_only_a_year_they_are_shown_by_year(world):  # noqa: F811
    bars, undated = by_date(world, ("2024-02-01", 2024), (None, 2024, "journal"), (None, 2026))
    assert bars == [Column("2024", "", 1, 1), Column("2025", "", 0, 0),
                    Column("2026", "", 0, 1)] and undated == 0


def test_an_old_topic_has_its_first_years_together(world):  # noqa: F811
    bars, _ = by_date(world, ("2024-02-01", 2024), ("1990-01-01", 1990), ("2007-05-01", 2007),
                      ("2008-05-01", 2008))
    assert len(bars) == methodology._MOST_YEARS and bars[:2] == [
        Column("to 2007", "", 0, 2), Column("2008", "", 0, 1)] and bars[-1].label == "2024"


def test_what_has_only_one_step_is_not_drawn(world, run):  # noqa: F811
    world.papers("c")
    facts = methodology.illustrated([SectionOutline(key="a", title="A", section_type="body")],
                                    {"covered": Fact(3, "x")})
    assert "figures" not in facts and not (run / "figures").exists()


@pytest.mark.parametrize("template, kind", [("plain", "figure"), ("ieeetran", "figure*")])
def test_latex_uses_the_pdf_of_a_drawing(template, kind):
    latex = markdown_to_latex("# T\n\n## M\n\n![How 5% were chosen.](figures/selection.svg)\n\n"
                              "![A photo](figures/a.png)", template=template)
    assert (f"\\begin{{{kind}}}[htbp]\n\\centering\n\\IfFileExists{{figures/selection.pdf}}"
            "{\\includegraphics[width=\\linewidth,") in latex
    assert f"\\caption{{How 5\\% were chosen.}}\n\\end{{{kind}}}" in latex
    assert "\\begin{figure}[htbp]\n\\centering\n\\IfFileExists{figures/a.png}" in latex
    assert "width=0.8\\linewidth" in latex and ".svg" not in latex


def test_the_figures_follow_the_latex(tmp_path):
    (there := tmp_path / "run/survey/figures").mkdir(parents=True)
    (there / "map.pdf").write_bytes(b"x")
    survey_files._bring_figures(there.parent, tmp_path / "other")
    assert (tmp_path / "other/figures/map.pdf").read_bytes() == b"x"
    survey_files._bring_figures(there.parent, there.parent)  # è già lì
    survey_files._bring_figures(tmp_path / "other/figures", tmp_path / "none")
    assert not (tmp_path / "none").exists()
