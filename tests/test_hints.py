"""Che cosa si fa notare a chi giudica una citazione: nomi, limiti e la cella dei limiti."""

from __future__ import annotations

import pytest

from paperhunter.agents import hints, table
from tests.writing_fakes import source

LIMITS = table._OF_WORKS[-1].name
HEADER = f"| Work | What it does | Main result | {LIMITS} |"
PAPER = source(1, title="GuardX: Filters for Llama-2", name="GuardX")


@pytest.mark.parametrize("part, said, names", [
    ("GuardX blocks GCG on Vicuna-7B", "It blocks GCG.", ["Vicuna-7B"]),
    ("It blocks SmoothLLM's prompts, and AutoDAN", "It blocks smooth-LLM.", ["AutoDAN"]),
    ("It protects LLMs behind an API from GCGs", "It works against GCG.", []),  # comuni, plurali
    ("GuardX filters what Llama-2 reads", "It is a filter.", []),  # sono nel titolo del paper
    ("It blocks 47% of 100 prompts", "It blocks some.", [])])  # i numeri li controlla ``draft``
def test_a_name_that_the_cited_sentences_do_not_have(part, said, names):
    found = hints.noticed(part, PAPER, [said], "")
    assert found == (["not in the cited sentences: " + ", ".join(names)] if names else [])


def test_a_name_that_is_only_nearby():
    [said] = hints.noticed("It blocks GCG and PAIR", PAPER, ["It blocks attacks."],
                           "We try GCG, among others.")
    assert said == ("not in the cited sentences: GCG (only in the passages around them), PAIR")


def test_a_limit_that_the_claim_leaves_out():
    said = ["It blocks up to 47% of prompts.", "However, it can fail on long ones, up to a point."]
    assert hints.noticed("It blocks 47%, but can fail", PAPER, said, "") == [
        "the sentences say \"up to 47\", the claim says 47",
        "words of the sentences that the claim does not have: however"]
    assert hints.noticed("It scans prompts", PAPER, ["It scans candles."], "") == []


@pytest.mark.parametrize("cell, header, there", [
    ("only English", HEADER, True), ("–", HEADER, False),
    ("only English", "| Work | Scope | Order | What it leaves open |", False)])
def test_the_cell_of_a_limit_is_looked_at(cell, header, there):
    """La prima cella è il nome dell'opera: non lo dicono le sue frasi."""
    row = f"| AutoDAN | filters | 47% | {cell} |"
    found = hints.noticed(row, PAPER, ["It filters 47%."], "", header)
    assert [one.startswith(f"the cell \"{LIMITS}\"") for one in found] == [True] * there
