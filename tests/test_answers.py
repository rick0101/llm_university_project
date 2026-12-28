"""Il JSON nella risposta di un modello, che attorno può avere altro (``llm/answers.py``)."""

from __future__ import annotations

import pytest

from paperhunter.llm import answers

START = r'\{\s*"points"'


@pytest.mark.parametrize("answer, found", [
    ('Ecco:\n```json\n{ "points": [1]}\n``` Fatto {}', {"points": [1]}),
    ('Un esempio, {"x": 1}, e poi {"points": "a\nb"}', {"points": "a\nb"}),
    ('{"choice": 2, "points": []} e altro', {"choice": 2, "points": []}),
    ('{"points": "\\ud835\\udc00"}', {"points": "𝐀"})])
def test_what_is_read(answer, found):
    assert answers.parsed(answer, START) == found


@pytest.mark.parametrize("answer", [
    "", "nessun oggetto", '["points"]', '{"points": [1', '{"points": "mezzo \\ud835"}',
    '{"points": {"\\udc00": 1}}', '{"points": ' + "[" * 100_000 + "]" * 100_000 + "}"],
    ids=["vuota", "testo", "elenco", "tagliata", "mezzo-carattere", "mezza-chiave", "annidata"])
def test_what_cannot_be_used(answer):
    with pytest.raises(ValueError):
        answers.parsed(answer, START)
