"""Il file ``.bib``: ciò che si scrive si rilegge uguale."""

from __future__ import annotations

import pytest

from paperhunter.catalog.bib_file import (
    load_master_bib,
    save_master_bib,
    validate_bibtex_entry,
)

FIRST = """@inproceedings{Elchafei_2025_LLM,
  author = {Omar El Chafei and Jane Doe},
  title = {Hallucination Detectives for {LLM}-Generated Answers},
  booktitle = {SemEval@ACL 2025},
  year = {2025},
  url = {https://aclanthology.org/2025.semeval-1.84/}
}"""
SECOND = """@article{Other_2025_Paper,
  author = {Zoë Smith},
  title = {A Complete Second Entry},
  journal = {CoRR},
  year = {2025}
}"""


def test_load_master_bib_preserves_at_signs_and_nested_braces(tmp_path):
    """An @ inside a field value must not truncate the surrounding entry; una voce commentata non
    si legge."""
    bib_path = tmp_path / "references.bib"
    bib_path.write_text(f"% header\n% @misc{{Fuori, title = {{x}}}}\n\n{FIRST}\n\n{SECOND}\n",
                        encoding="utf-8")
    assert load_master_bib(bib_path) == {"Elchafei_2025_LLM": FIRST, "Other_2025_Paper": SECOND}


def test_a_saved_file_reads_back(tmp_path):
    """Ordine alfabetico, una voce per chiave (la prima), il totale nell'intestazione."""
    again = SECOND.replace("Complete", "Different")
    path = save_master_bib([FIRST, f"\n{SECOND}\n", again, "", "senza chiave"],
                           tmp_path / "nuova" / "references.bib")
    text = path.read_text(encoding="utf-8")
    assert "% Totale entry citable: 2\n" in text
    assert text.endswith(f"\n\n{SECOND}\n\n{FIRST}\n\n")
    assert load_master_bib(path) == {"Other_2025_Paper": SECOND, "Elchafei_2025_LLM": FIRST}


@pytest.mark.parametrize("entry,issues", [
    (FIRST, []), (" ", ["Entry vuota"]),
    ("@misc{k,\n  title = {T},\n  author = {A}\n}", ["Campo obbligatorio mancante: year"]),
    ("title = {T}, author = {A}, year = {2024}", ["Struttura @type{key, mancante"]),
])
def test_validate_bibtex_entry(entry, issues):
    assert validate_bibtex_entry(entry) == (not issues, issues)
