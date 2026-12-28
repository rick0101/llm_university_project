"""La bibliografia finale: le voci di ``references.bib`` delle opere citate.

Il resto di ``postprocessing.survey_files`` si prova con un ``write`` intero, in
``test_assembler_agent.py``, e con ``export``, in ``test_exit_codes.py``.
"""

from __future__ import annotations

import re

import pytest

import paperhunter.config as cfg
from paperhunter.catalog.bib_file import bib_text
from paperhunter.postprocessing.latex_exporter import CitationIntegrityError
from paperhunter.postprocessing.survey_files import write_bib

ZOU, LI, GRESHAKE = ("Zou_2023_GCG", "Li_2023_Halueval", "Greshake_2023_LLM")
ENTRIES = {key: f"@article{{{key},\n  title = {{On {{LLM}}s}},\n  author = {{A. {key[:2]}}},\n"
                f"  year = {{2023}}\n}}" for key in (ZOU, LI, GRESHAKE)}
ENTRIES["Bad_2023_X"] = "@article{Bad_2023_X,\n  title = {T},\n  year = {2023}\n}"


@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg.settings.output, "base_dir", str(tmp_path))
    (tmp_path / "references.bib").write_text("% Tutte\n\n" + "\n\n".join(ENTRIES.values()))
    return tmp_path / "survey" / "references_final.bib"


@pytest.mark.parametrize("strict", [False, True])
def test_only_the_cited_works(out, strict):
    write_bib([ZOU, LI, ZOU], out, strict=strict)
    assert out.read_text() == bib_text([ENTRIES[LI], ENTRIES[ZOU]])


@pytest.mark.parametrize("cited, problem, kept", [
    ({ZOU, "No_2025_B", "No_2025_A"}, "chiavi mancanti: No_2025_A, No_2025_B", [ZOU]),
    ({ZOU, "Bad_2023_X"}, "entry BibTeX non valide: Bad_2023_X", ["Bad_2023_X", ZOU]),
    ({"No_2025_A"}, "chiavi mancanti: No_2025_A", []),
])
def test_what_is_wrong_stops_a_strict_export(out, caplog, cited, problem, kept):
    said = re.escape(f"Bibliografia finale bloccata: {problem}")
    with pytest.raises(CitationIntegrityError, match=said):
        write_bib(cited, out, strict=True)
    assert not out.exists()
    write_bib(cited, out)
    assert problem in caplog.text and out.exists() is bool(kept)
    if kept:
        assert out.read_text() == bib_text([ENTRIES[key] for key in kept])


@pytest.mark.parametrize("bib", [None, ""])
def test_without_a_bibliography_there_is_nothing_to_write(out, tmp_path, bib):
    """Non è qui che ci si ferma: senza ``.bib`` il LaTeX non passa il controllo."""
    (tmp_path / "references.bib").unlink()
    if bib is not None:
        (tmp_path / "references.bib").write_text(bib)
    write_bib({ZOU}, out, strict=True)
    assert not out.exists()
