"""Contratti del tema testo, payload e schede (``paperhunter.contracts.text``).

Ogni validatore ha un caso positivo e uno negativo; i negativi controllano anche il messaggio,
così un errore sollevato da un altro controllo non fa passare il test. Le fixture scritte a mano
(``tests/fixtures/contracts/text/``) fanno il round-trip byte per byte.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from paperhunter.contracts import (
    Callout,
    Card,
    CardProvenance,
    ContractVersionError,
    PassagePayloadV4,
    doc_work_id,
    registry,
)
from tests.contracts_support import (
    FIXTURES_ROOT,
    assert_fixture_roundtrip,
    expected_fixture,
    fixture_class,
    fixture_paths,
)

FIX = FIXTURES_ROOT / "text"
DOC_ID = "3f2a9c0b7d1e4a5f0123456789abcdef0123456789abcdef0123456789abcdef"
OTHER_DOC_ID = "ab" * 32


def _load(name: str) -> dict[str, Any]:
    return json.loads((FIX / name).read_text(encoding="utf-8"))


@pytest.fixture
def passage() -> dict[str, Any]:
    """Il dict della fixture ``passage-1.json``, da modificare nei singoli test."""
    return _load("passage-1.json")


@pytest.fixture
def card() -> dict[str, Any]:
    """Il dict della fixture ``card-2.json``, da modificare nei singoli test."""
    return _load("card-2.json")


def _minimal_passage() -> dict[str, Any]:
    """Solo i campi obbligatori."""
    return {
        "schema": "passage/1",
        "chunk_id": "0011223344556677",
        "doc_id": DOC_ID,
        "work_id": "arxiv:2401.00001",
        "section_path": [],
        "section_role": "other",
        "sids": ["s1"],
        "text": "Una frase.",
        "sent_spans": [{"start": 0, "end": 10}],
    }


def _minimal_card() -> dict[str, Any]:
    """Solo i campi obbligatori, con le liste obbligatorie vuote: il tipo accetta una scheda
    senza contributi, risultati né limiti (i minimi di evidenza li controlla ``validate_card``)."""
    return {
        "schema": "card/2",
        "identity": {"work_id": "arxiv:2401.00001", "doc_id": DOC_ID, "title": "T"},
        "scope": {"value": "core", "reason": "r"},
        "contribution_types": [],
        "problem": "",
        "method": "",
        "own_contributions": [],
        "own_results": [],
        "limitations": [],
        "provenance": {
            "model": "m",
            "prompt_sha": "d4" * 32,
            "input_sha": "c3" * 32,
            "validation": "valid",
        },
    }


# ============================================================================
# Fixture e scoperta
# ============================================================================

def test_theme_fixtures_roundtrip_byte_for_byte():
    paths = fixture_paths("text")
    assert sorted(p.name for p in paths) == [
        "card-2.json",
        "index_manifest-1.json",
        "passage-1.json",
    ]
    for path in paths:
        assert_fixture_roundtrip(path)


def test_theme_fixtures_match_discovered_models():
    """Ogni documento e tipo in memoria del tema ha la sua fixture, letta dalla classe giusta."""
    docs = [m for m in registry.documents() if m.__module__ == "paperhunter.contracts.text"]
    mems = [m for m in registry.in_memory() if m.__module__ == "paperhunter.contracts.text"]
    assert {m.SCHEMA for m in docs} == {"passage/1", "card/2", "index_manifest/1"}
    assert mems == []
    for model in [*docs, *mems]:
        path = expected_fixture(model)
        assert path.is_file(), path
        assert fixture_class(path) is model


def test_fixtures_are_complete():
    """Le fixture valorizzano ogni campo facoltativo almeno una volta (non null, non vuoto)."""
    p = PassagePayloadV4.from_json((FIX / "passage-1.json").read_text(encoding="utf-8"))
    for name in PassagePayloadV4.model_fields:
        assert getattr(p, name) not in (None, [], {}), f"passage-1: {name} vuoto"
    assert any(c.work_id for c in p.callouts) and any(c.sid for c in p.callouts)

    c = Card.from_json((FIX / "card-2.json").read_text(encoding="utf-8"))
    for name in Card.model_fields:
        assert getattr(c, name) not in (None, [], {}), f"card-2: {name} vuoto"
    assert c.identity.year and c.identity.venue and c.identity.authors
    assert c.provenance.errors
    assert c.artifacts[0].released is True
    assert c.reported_works[0].work_id and c.reported_works[0].level
    assert c.setup.benchmarks_datasets[0].work_id and c.setup.metrics and c.setup.subjects
    r = c.own_results[0]
    assert r.benchmark and r.subject and r.setting and r.baseline and r.headline
    assert c.own_contributions[0].name


def test_fixture_roundtrip_detects_changed_text():
    """Il round-trip è sensibile: un byte in più nella fixture lo fa fallire."""
    from tests.contracts_support import assert_text_roundtrip

    text = (FIX / "passage-1.json").read_text(encoding="utf-8")
    with pytest.raises(AssertionError):
        assert_text_roundtrip(PassagePayloadV4, text.replace('"order": 7', '"order":  7'))


# ============================================================================
# PassagePayloadV4
# ============================================================================

def test_passage_minimal_and_defaults():
    p = PassagePayloadV4.from_dict(_minimal_passage())
    assert p.callouts == [] and p.cited_work_ids == [] and p.sent_attr == {}
    assert p.parse_quality is None and p.own_ratio is None and p.category == []
    assert p.to_dict()["schema"] == "passage/1"


def test_passage_wrong_version_rejected(passage):
    passage["schema"] = "passage/2"
    with pytest.raises(ContractVersionError, match="passage/2"):
        PassagePayloadV4.from_dict(passage)


@pytest.mark.parametrize("field", ["is_citable", "bibtex_key", "citation_tier"])
def test_passage_rejects_citability_fields(passage, field):
    passage[field] = True if field == "is_citable" else "x"
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        PassagePayloadV4.from_dict(passage)


def test_passage_parse_quality(passage):
    for value in ("tei", "fallback", None):
        passage["parse_quality"] = value
        assert PassagePayloadV4.from_dict(passage).parse_quality == value
    passage["parse_quality"] = "grobid"
    with pytest.raises(ValidationError, match="parse_quality"):
        PassagePayloadV4.from_dict(passage)


def test_passage_text_and_sids_required_non_empty():
    d = _minimal_passage()
    d["text"] = ""
    with pytest.raises(ValidationError, match="text"):
        PassagePayloadV4.from_dict(d)
    d = _minimal_passage()
    d["sids"], d["sent_spans"] = [], []
    with pytest.raises(ValidationError, match="sids"):
        PassagePayloadV4.from_dict(d)
    d = _minimal_passage()
    del d["sent_spans"]
    with pytest.raises(ValidationError, match="sent_spans"):
        PassagePayloadV4.from_dict(d)


def test_passage_sids_increasing_by_number():
    d = _minimal_passage()
    d["text"] = "Uno. Due."
    d["sent_spans"] = [{"start": 0, "end": 4}, {"start": 5, "end": 9}]
    # crescenti per numero anche se non in ordine lessicografico
    d["sids"] = ["s9", "s10"]
    assert PassagePayloadV4.from_dict(d).sids == ["s9", "s10"]
    for bad in (["s10", "s9"], ["s3", "s3"]):
        d["sids"] = bad
        with pytest.raises(ValidationError, match="sids non unici o non crescenti"):
            PassagePayloadV4.from_dict(d)


def test_passage_sent_spans_count(passage):
    passage["sent_spans"] = passage["sent_spans"][:1]
    passage["callouts"] = passage["callouts"][:1]
    with pytest.raises(ValidationError, match="1 intervalli per 2 sids"):
        PassagePayloadV4.from_dict(passage)


def test_passage_sent_spans_touching_ok_overlapping_rejected(passage):
    passage["callouts"] = []
    passage["sent_spans"] = [{"start": 0, "end": 56}, {"start": 56, "end": 158}]
    PassagePayloadV4.from_dict(passage)
    passage["sent_spans"] = [{"start": 0, "end": 57}, {"start": 56, "end": 158}]
    with pytest.raises(ValidationError, match="sovrapposte"):
        PassagePayloadV4.from_dict(passage)
    passage["sent_spans"] = [{"start": 56, "end": 158}, {"start": 0, "end": 55}]
    with pytest.raises(ValidationError, match="sovrapposte"):
        PassagePayloadV4.from_dict(passage)


def test_passage_sent_spans_inside_text(passage):
    passage["sent_spans"][1]["end"] = len(passage["text"])
    PassagePayloadV4.from_dict(passage)
    passage["sent_spans"][1]["end"] = len(passage["text"]) + 1
    with pytest.raises(ValidationError, match="sent_spans fuori dal testo"):
        PassagePayloadV4.from_dict(passage)


def test_callout_start_before_end():
    Callout(start=3, end=4, ref_local_id="b1")
    for start, end in ((4, 4), (5, 4)):
        with pytest.raises(ValidationError, match="callout vuoto o rovesciato"):
            Callout(start=start, end=end, ref_local_id="b1")
    with pytest.raises(ValidationError, match="ref_local_id"):
        Callout(start=0, end=1, ref_local_id="b 1")


def test_callout_outside_text(passage):
    passage["sent_spans"][1]["end"] = len(passage["text"])
    passage["callouts"][1].update(start=len(passage["text"]) - 1, end=len(passage["text"]) + 2)
    with pytest.raises(ValidationError, match="fuori dal testo"):
        PassagePayloadV4.from_dict(passage)


def test_callout_must_fall_inside_one_sentence(passage):
    # esattamente sui bordi della frase: accettato
    passage["callouts"][1].update(start=56, end=158, sid="s5")
    PassagePayloadV4.from_dict(passage)
    # nello spazio tra le due frasi
    passage["callouts"][1].update(start=55, end=56, sid=None)
    with pytest.raises(ValidationError, match="non cade in nessuna frase"):
        PassagePayloadV4.from_dict(passage)
    # a cavallo tra due frasi
    passage["callouts"][1].update(start=50, end=60)
    with pytest.raises(ValidationError, match="non cade in nessuna frase"):
        PassagePayloadV4.from_dict(passage)


def test_callout_sid_must_be_its_sentence(passage):
    passage["callouts"][1]["sid"] = "s5"
    PassagePayloadV4.from_dict(passage)
    passage["callouts"][1]["sid"] = "s4"
    with pytest.raises(ValidationError, match="cade nella frase 's5'"):
        PassagePayloadV4.from_dict(passage)


def test_passage_sent_attr_subset_of_sids(passage):
    passage["sent_attr"] = {"s4": "OWN"}
    PassagePayloadV4.from_dict(passage)
    passage["sent_attr"] = {"s4": "OWN", "s6": "OWN"}
    with pytest.raises(ValidationError, match=r"sent_attr ha frasi.*s6"):
        PassagePayloadV4.from_dict(passage)
    passage["sent_attr"] = {"s4": "AIM"}
    with pytest.raises(ValidationError, match="sent_attr"):
        PassagePayloadV4.from_dict(passage)


def test_passage_doc_work_id_must_match_doc_id(passage):
    assert passage["work_id"] == doc_work_id(DOC_ID)
    PassagePayloadV4.from_dict(passage)
    passage["work_id"] = doc_work_id(OTHER_DOC_ID)
    with pytest.raises(ValidationError, match="non corrisponde al doc_id"):
        PassagePayloadV4.from_dict(passage)
    # un work_id ESATTO non ha legami di forma col doc_id
    passage["work_id"] = "arxiv:2401.00001"
    PassagePayloadV4.from_dict(passage)


def test_passage_own_ratio_and_counts_ranges(passage):
    for name, bad in (("own_ratio", 1.5), ("own_ratio", -0.1), ("order", -1), ("n_tokens", -1)):
        d = copy.deepcopy(passage)
        d[name] = bad
        with pytest.raises(ValidationError, match=name):
            PassagePayloadV4.from_dict(d)


# ============================================================================
# Card
# ============================================================================

def test_card_minimal_with_empty_lists():
    c = Card.from_dict(_minimal_card())
    assert c.own_contributions == [] and c.own_results == [] and c.limitations == []
    assert c.conditions == [] and c.setup is None and c.artifacts == []


@pytest.mark.parametrize("field", ["own_contributions", "own_results", "limitations"])
def test_card_required_lists_must_be_present(field):
    d = _minimal_card()
    del d[field]
    with pytest.raises(ValidationError, match=field):
        Card.from_dict(d)


def test_card_doc_work_id_must_match(card):
    Card.from_dict(card)
    card["identity"]["work_id"] = doc_work_id(OTHER_DOC_ID)
    with pytest.raises(ValidationError, match="card.identity: work_id"):
        Card.from_dict(card)


def test_card_invalid_stage_is_accepted_by_the_type():
    """Una scheda ``invalid`` con evidenza di un altro documento e ``method`` di 120 parole è
    accettata dal tipo: evidenza dello stesso documento e limiti di lunghezza sono controlli di
    ``validate_card``, non invarianti del tipo."""
    d = _minimal_card()
    d["method"] = " ".join(["word"] * 120)
    d["problem"] = ""
    d["own_contributions"] = [
        {"text": "t", "kind": "method", "evidence": [f"{OTHER_DOC_ID}:s3"]}
    ]
    d["provenance"].update(validation="invalid", errors=["method_max_words"])
    c = Card.from_dict(d)
    assert len(c.method.split()) == 120
    assert c.own_contributions[0].evidence[0].startswith(OTHER_DOC_ID)


def test_card_evidence_ref_shape(card):
    card["own_results"][0]["evidence"] = [DOC_ID]
    with pytest.raises(ValidationError, match="evidence"):
        Card.from_dict(card)


def test_card_provenance_coherence():
    base = {"model": "m", "prompt_sha": "d4" * 32, "input_sha": "c3" * 32}
    CardProvenance(**base, validation="valid")
    CardProvenance(**base, validation="invalid", errors=["v1"])
    with pytest.raises(ValidationError, match="scheda valid con errori"):
        CardProvenance(**base, validation="valid", errors=["v1"])
    with pytest.raises(ValidationError, match="scheda invalid senza errori"):
        CardProvenance(**base, validation="invalid")
    with pytest.raises(ValidationError, match="prompt_sha"):
        CardProvenance(**{**base, "prompt_sha": "x"}, validation="valid")


@pytest.mark.parametrize(
    "path,bad",
    [
        (("scope", "value"), "central"),
        (("contribution_types", 0), "attack"),
        (("reported_works", 0, "relation"), "cites"),
        (("reported_works", 0, "level"), "EXACT"),
        (("limitations", 0, "stated_by"), "reviewers"),
        (("reported_works", 0, "work_id"), "ref:b12"),
        (("provenance", "validation"), "unknown"),
    ],
)
def test_card_closed_values(card, path, bad):
    Card.from_dict(copy.deepcopy(card))
    target: Any = card
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = bad
    with pytest.raises(ValidationError, match=str(path[0])):
        Card.from_dict(card)


def test_card_extra_field_rejected(card):
    card["claims"] = []
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Card.from_dict(card)
