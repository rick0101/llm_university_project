"""Lo stato della pipeline: andata e ritorno in JSON, come si fondono gli aggiornamenti dei nodi."""

from __future__ import annotations

import json
from datetime import datetime

import pytest

from paperhunter.agents import state as st
from paperhunter.agents.draft import Defect
from paperhunter.agents.state import (
    SectionDraft,
    SectionOutline,
    SectionStatus,
    VerificationDetail,
    VerificationResult,
)
from paperhunter.models import VerificationStatus

OUTLINE = SectionOutline(key="attacks", title="Attacks", target_length_words=2000, order=2,
                         key_topics=["goal hijacking"], papers=["doi:1"])
DRAFT = SectionDraft(section_key="attacks", title="Attacks", status=SectionStatus.NEEDS_REVISION,
                     iteration=1, defects=[Defect(sentence=2, said="wrong")],
                     drafted_at=datetime(2026, 12, 1)).rewritten(
    "Suffixes transfer [Zou_2023_GCG:s1,s2; Li_2023_Halu:s3]. The rest follows [Zou_2023_GCG:s4].")
RESULT = VerificationResult(
    section_key="attacks", total_citations=1, supported=1, pass_rate=1.0, passed=True,
    verified_at=datetime(2026, 12, 1), details=[VerificationDetail(
        citation_key="Zou_2023_GCG", claim_text="Suffixes transfer", evidence=["d:s1"],
        status=VerificationStatus.SUPPORTED, confidence=0.9)])


def full_state() -> dict:
    state = st.create_initial_state(outline=[OUTLINE], metadata={"run_id": "x"})
    state["sections"] = {"attacks": DRAFT.to_dict()}
    state["verification_results"] = {"attacks": RESULT.to_dict()}
    state["bibliography"] = ["Zou_2023_GCG", "Other_2020_Key"]
    return state


def test_what_a_draft_says():
    assert DRAFT.text == ("Suffixes transfer [Zou_2023_GCG, Li_2023_Halu]. "
                          "The rest follows [Zou_2023_GCG].")
    assert (DRAFT.word_count, DRAFT.unique_citation_keys()) == (
        5, {"Zou_2023_GCG", "Li_2023_Halu"})


@pytest.mark.parametrize("one", [OUTLINE, DRAFT, RESULT])
def test_models_survive_json(one):
    assert type(one).from_dict(json.loads(json.dumps(one.to_dict()))) == one
    assert type(one).from_dict(one) is one


def test_the_state_survives_json():
    state = full_state()
    back = st.state_from_dict(json.loads(json.dumps(state)))
    assert back == state
    assert st.get_outline_from_state(back) == [OUTLINE]
    assert st.get_sections_from_state(back) == {"attacks": DRAFT}
    assert st.get_verifications_from_state(back) == {"attacks": RESULT}
    assert back["metadata"] == {"run_id": "x"}


def test_a_new_state_and_a_partial_one():
    state = st.create_initial_state()
    assert (state["current_phase"], state["iteration_count"], state["sections"],
            state["errors"]) == ("init", 0, {}, [])
    partial = st.state_from_dict({"current_phase": "writing", "iteration_count": 5})
    assert (partial["iteration_count"], partial["sections"]) == (5, {})


def test_an_update_changes_only_what_it_says():
    """Sezioni e verdetti si uniscono per chiave, gli errori si aggiungono; il resto si cambia."""
    before = full_state() | {"errors": ["A", "B"], "sections": {"a": 1, "b": 1}}
    after = st.updated(before, {"sections": {"b": 2, "c": 2}, "verification_results": {"c": 3},
                                "errors": ["B", "C"], "metadata": {"other": "y"}})
    assert after == before | {
        "sections": {"a": 1, "b": 2, "c": 2}, "errors": ["A", "B", "C"], "metadata": {"other": "y"},
        "verification_results": {"attacks": RESULT.to_dict(), "c": 3}}
    assert before["sections"] == {"a": 1, "b": 1} and st.updated(before, {}) == before


def test_what_is_read_from_the_state():
    state = full_state()
    assert st.collect_all_citation_keys(state) == {"Zou_2023_GCG", "Li_2023_Halu"}
