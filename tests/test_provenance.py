"""Da dove viene ogni citazione del survey finito, e quali non sono più quelle verificate."""

from __future__ import annotations

import json
import logging
import re
from types import SimpleNamespace

import pytest

from paperhunter.agents.state import SectionOutline, create_initial_state
from paperhunter.models import Provenance
from paperhunter.postprocessing import provenance
from tests.test_assembler_agent import SHORT, Failing
from tests.test_context import survey  # noqa: F401
from tests.test_index import index, model  # noqa: F401
from tests.test_ingest import corpus, grobid  # noqa: F401
from tests.writing_fakes import everywhere


def read(survey) -> Provenance:  # noqa: F811
    return Provenance.from_json((survey.dir / "survey/provenance.json").read_bytes())


def cited(survey) -> list[str]:  # noqa: F811
    """Le chiavi del survey, una per volta che c'è."""
    return re.findall(r"\bRossi_\w+", (survey.dir / "survey/survey.md").read_text())


# ============================================================================
# ``provenance.json`` e ``provenance.md``
# ============================================================================

def test_every_citation_has_its_row(survey, tmp_path):  # noqa: F811
    assert survey() == 0
    made = read(survey)
    assert made.run_id == "w" and made.critic_model
    assert [one.citation_key for one in made.records] == cited(survey) != []
    passages = [json.loads(line) for path in (survey.index.corpus.root.parent).rglob("*.jsonl")
                if path.parent.name == "passages" for line in path.read_text().splitlines()]
    said = {(one["doc_id"], sid): one["text"][span["start"]:span["end"]] for one in passages
            for sid, span in zip(one["sids"], one["sent_spans"])}
    for record in made.records:
        assert record.work_id.startswith("arxiv:") and record.reasoning == "ok"
        assert record.claim_text.endswith(f"[{record.citation_key}].")
        for one in record.evidence:
            assert one.text == " ".join(said[one.doc_id, one.sid].split())


def test_a_section_written_again_has_only_its_last_text(survey, monkeypatch):  # noqa: F811
    fake = Failing()
    fake.bad = SHORT
    everywhere(monkeypatch, fake)
    assert survey() == 1 and not (survey.dir / "survey/provenance.json").exists()
    fake.bad = None
    fake.say["revision"] = [
        '<add after="w1">' + "General remarks need no source. " * 290 + "</add>"]
    assert survey("--resume", "w") == 0
    first = read(survey)
    assert [one.citation_key for one in first.records] == cited(survey)
    assert survey("--resume", "w") == 0 and read(survey) == first


def test_what_a_reviewer_reads():
    def record(key: str, sentence: str, claim: str, *evidence: str, before: str = "") -> dict:
        return {"citation_key": key, "sentence": sentence, "claim_text": claim, "reasoning": "",
                "before": before,
                "evidence": list(evidence), "quotes": [f"Words of {ref}." for ref in evidence],
                "status": "SUPPORTED", "confidence": 1.0}

    a, b, c, d = ("a" * 64, "b" * 64, "c" * 64, "d" * 64)
    both = "GCG reaches 88%, and filters stop it."
    state = create_initial_state(
        outline=[SectionOutline(key=key, title=f"On {key}", order=n)
                 for n, key in enumerate(("intro", "one", "two"))], metadata={"critic_model": "m"})
    state["verification_results"] = {
        "two": {"section_key": "two", "details": [
            record("New_2024_X", "It is new.", "It is new [New_2024_X].", f"{b}:s4", f"{d}:s5",
                   before="X is an attack.")]},
        "one": {"section_key": "one", "details": [
            record("Zou_2023_G", both, "GCG reaches 88% [Zou_2023_G]", f"{a}:s1", f"{a}:s2"),
            record("Li_2024_F", both, "and filters stop it [Li_2024_F].", f"{b}:s3")]}}
    # Di ``New_2024_X`` il corpus non ha il PDF: ne parla un altro paper.
    keys = {"Zou_2023_G": "arxiv:1", "Li_2024_F": "arxiv:2"}
    catalog = SimpleNamespace(
        work_for_key=keys.get, resolve_alias={"New_2024_X": "doi:10.1234/x"}.get,
        work_for_doc={a: "arxiv:1", b: "arxiv:2", c: "arxiv:3"}.get,
        get_work={"arxiv:1": SimpleNamespace(title="On GCG"),
                  "arxiv:2": SimpleNamespace(title="On Filters"),
                  "doi:10.1234/x": SimpleNamespace(title="On X")}.get)
    made = provenance.of(state, catalog)
    assert [(one.section_key, one.work_id) for one in made.records] == [
        ("one", "arxiv:1"), ("one", "arxiv:2"), ("two", "doi:10.1234/x")]
    text = "\n".join(provenance._lines(made, {"one": "On one", "two": "On two"}, catalog))
    assert text.split("## ", 1)[1] == (
        f"On one\n\n> {both}\n\n"
        f"- **Zou_2023_G**, *On GCG*, per «GCG reaches 88%»\n"
        f"  - «Words of {a}:s1.»\n  - «Words of {a}:s2.»\n"
        f"- **Li_2024_F**, *On Filters*, per «and filters stop it.»\n  - «Words of {b}:s3.»\n\n"
        f"## On two\n\n> It is new.\n\nDopo: X is an attack.\n\n- **New_2024_X**, *On X*\n"
        f"  - «Words of {b}:s4.» (lo dice *On Filters*)\n"
        f"  - «Words of {d}:s5.» (di un documento che non è più nel corpus)\n")


def test_a_run_that_could_not_write_it_can_go_on(survey, monkeypatch):  # noqa: F811
    """Il survey è già pagato: la ripresa scrive ciò che manca."""
    def full(*_):
        raise OSError("disco pieno")

    with monkeypatch.context() as patched:
        patched.setattr(provenance, "save", full)
        assert survey() == 1
    folder = survey.dir / "survey"
    assert (folder / "survey.md").is_file() and not (folder / "survey.tex").exists()
    monkeypatch.setattr("paperhunter.utils.llm_factory.get_llm", None)
    assert survey("--resume", "w") == 0
    assert (folder / "survey.tex").is_file() and len(read(survey).records) > 0


# ============================================================================
# Dopo una correzione a mano
# ============================================================================

def report(survey) -> dict:  # noqa: F811
    return json.loads((survey.dir / "survey/citation_integrity_report.json").read_text())


def test_what_changed_after_the_verification(survey, caplog):  # noqa: F811
    assert survey() == 0 and report(survey)["unverified"] == []
    path = survey.dir / "survey/survey.md"
    first, *_, last = keys = list(dict.fromkeys(cited(survey)))
    text = path.read_text()
    was = f"One study has something to say here [{first}]."
    assert was in text
    path.write_text(text.replace(was, was.replace("say here", "say, here"), 1)
                    + f"\nOne study proves it all [{last}]. Nothing more.\n")
    with caplog.at_level(logging.WARNING):
        assert survey.index.corpus.cli("export") == 0
    (one,) = report(survey)["unverified"]
    assert one["key"] == last and one["sentence"] == "One study proves it all."
    assert "1 citazioni non sono fra quelle verificate" in caplog.text
    assert report(survey)["passed"] is True and len(keys) > 1

    # Lo stesso senza la provenance, o con quella di un formato di prima: non si sa.
    path = survey.dir / "survey/provenance.json"
    for old in ('{"version": "1.0", "records": []}', "[]", "{", ""):
        path.write_text(old)
        assert survey.index.corpus.cli("export") == 0
        assert report(survey)["unverified"] is None
    path.unlink()
    assert survey.index.corpus.cli("export") == 0
    assert report(survey)["unverified"] is None


def test_a_resume_says_it_too(survey):  # noqa: F811
    assert survey() == 0
    path = survey.dir / "survey/survey.md"
    path.write_text(path.read_text().replace("One study has something", "One study has nothing", 1))
    assert survey("--resume", "w") == 0
    (one,) = report(survey)["unverified"]
    assert one["sentence"].startswith("One study has nothing")


KEPT = ("GCG reaches 88% on two models [Zou_2023_G], and filters stop 45% of it "
        "[Li_2024_F, Wu_2025_H].")


@pytest.mark.parametrize("text,left", [
    (KEPT, []),
    (KEPT.replace("[Li_2024_F, Wu_2025_H]", "[Wu_2025_H; Li_2024_F]").replace(", and", " and"), []),
    (f"Intro.\n\n### A title\n\n- **{KEPT}**", []),
    (KEPT.replace("88%", "98%"), ["Zou_2023_G", "Li_2024_F", "Wu_2025_H"]),
    (KEPT.replace("two models [Zou_2023_G]", "two models [Zou_2023_G, Li_2024_F]"), ["Li_2024_F"]),
    (KEPT.replace(" [Zou_2023_G]", ""), ["Li_2024_F", "Wu_2025_H"]),
    (KEPT.replace("[Zou_2023_G]", "[Hand_2020_A]"), ["Hand_2020_A"]),
    (f"### A title [Zou_2023_G]\n\n{KEPT}", ["Zou_2023_G"]),
    (f"{KEPT}\n\n| A | B [Hand_2020_A] |\n|---|---|\n| x | y |", ["Hand_2020_A"]),
    (f"{KEPT} See [Hand_2020_A](https://a.org) and [Figure 2].", []),
])
def test_a_citation_is_verified_for_a_sentence_and_its_part(tmp_path, text, left):
    plain = re.sub(r" \[[^\]]*\]", "", KEPT)
    parts = {"Zou_2023_G": "GCG reaches 88% on two models [Zou_2023_G]"} | dict.fromkeys(
        ("Li_2024_F", "Wu_2025_H"), "and filters stop 45% of it [Li_2024_F, Wu_2025_H].")
    known(tmp_path, *((key, plain, part, "") for key, part in parts.items()))
    assert [one["key"] for one in provenance.unverified(text, tmp_path)] == left


def known(folder, *rows: tuple[str, str, str, str]) -> None:
    """Una provenance con queste righe: chiave, frase, parte e che cosa viene prima."""
    made = Provenance.from_dict({"schema": "provenance/3", "critic_model": "m", "records": [{
        "section_key": "a", "citation_key": key, "sentence": sentence, "claim_text": part,
        "before": before, "evidence": [{"doc_id": "a" * 64, "sid": "s1", "text": "It does."}],
        "verification_status": "SUPPORTED", "confidence": 1, "reasoning": ""}
        for key, sentence, part, before in rows]})
    (folder / "provenance.json").write_text(made.to_json())


@pytest.mark.parametrize("was, now, same", [
    ("p < 0.05", "p > 0.05", False), ("≥ 20", "≤ 20", False), ("-12%", "12%", False),
    ("−12%", "-12%", True), ("-12%", "-12", False), ("GPT-4", "GPT 4", True),
    ("88%", "88 %", True), ("2020-2023", "2020–2023", True), ("one, two", "_one_ **two**", True),
    ('(see "Other")', '(see "Another")', True),  # un rimando non è un'affermazione
])
def test_a_sign_can_change_what_a_sentence_says(tmp_path, was, now, same):
    said = f"It holds at {was} for all"
    known(tmp_path, ("Zou_2023_G", re.sub(r" \(see.*?\)", "", f"{said}."), f"{said} [Zou_2023_G].",
                     ""))
    assert provenance.unverified(f"{said} [Zou_2023_G].", tmp_path) == []
    found = provenance.unverified(f"{said} [Zou_2023_G].".replace(was, now), tmp_path)
    assert (found == []) is same


def test_what_comes_before_counts_too(tmp_path):
    """Il Critic sapeva di chi parla «It», e che cosa dice la colonna."""
    table = "| Attack | ASR |\n|---|---|\n| GCG | 88% [Zou_2023_G] |"
    text = f"GCG is an attack. It needs the weights [Zou_2023_G].\n\n{table}\n"
    known(tmp_path, ("Zou_2023_G", "It needs the weights.", "It needs the weights [Zou_2023_G].",
                     "GCG is an attack."),
          ("Zou_2023_G", "| GCG | 88% |", "| GCG | 88% [Zou_2023_G] |", "| Attack | ASR |"))
    assert provenance.unverified(text, tmp_path) == []
    (one,) = provenance.unverified(text.replace("GCG is", "PAIR is"), tmp_path)
    assert one == {"key": "Zou_2023_G", "sentence": "It needs the weights.",
                   "before": "PAIR is an attack."}
    (one,) = provenance.unverified(text.replace("ASR", "Refusals"), tmp_path)
    assert one["before"] == "| Attack | Refusals |"
    (one,) = provenance.unverified(text.replace("ASR", "ASR [Zou_2023_G]"), tmp_path)
    assert one["sentence"] == "| Attack | ASR |"


def test_a_link_with_a_source_inside(tmp_path):
    said = 'GCG reaches 88% (see "Other things" [Zou_2023_G]).'
    known(tmp_path, ("Zou_2023_G", said.replace(" [Zou_2023_G]", ""), said, ""))
    assert provenance.unverified(said, tmp_path) == []
