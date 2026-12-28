"""Contratti del tema scrittura e verifica (``paperhunter.contracts.writing``).

- fixture scritte a mano dei 2 documenti e di ``ContextRequest`` e ``PaperHit``: round-trip
  byte per byte (``PassageHit.json`` dipende da ``text.py`` e si prova in
  ``test_contracts_protocols``);
- ogni validatore del tema con un caso positivo e uno negativo;
- nei tipi: evidenze di più carrier, ``whitelist_candidates()``,
  ``carrier_resolved_work_ids`` ⊆ ``cites`` delle frasi REPORTED mostrate.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest
from pydantic import ValidationError

import paperhunter.models as models
from paperhunter.contracts import (
    ContextBlock,
    ContextPack,
    ContextRequest,
    ContractVersionError,
    EvidenceUnit,
    PaperHit,
    PassageHit,
    Provenance,
    parse_evidence_ref,
)
from paperhunter.contracts import registry
from tests.contracts_support import (
    FIXTURES_ROOT,
    assert_fixture_roundtrip,
    fixture_class,
    fixture_paths,
)

FIX = FIXTURES_ROOT / "writing"
DOC1 = "5e884898da28047151d0e56f8dc6292773603d0d6aabbdd62a11ef721d1542d8"
DOC2 = "2c26b46b68ffc68ff99b453c1d30413413422d706483bfa0f98a5e886266e7ae"
DOC3 = "fcde2b2edba56bf408601fb721fe9b5c338d10ee429ea04fae5511b68fbf8fb9"
RUN = "b1-2026-12-16"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _fixture(name: str) -> dict[str, Any]:
    return json.loads((FIX / name).read_text(encoding="utf-8"))


# ============================================================================
# Fixture scritte a mano
# ============================================================================

# Fixture del tema provate qui; ``PassageHit.json`` dipende da ``text.py``.
TESTED_HERE = {
    "context_pack-1.json": ContextPack,
    "provenance-3.json": Provenance,
    "ContextRequest.json": ContextRequest,
    "PaperHit.json": PaperHit,
}


def test_writing_fixture_set_is_complete():
    names = sorted(p.name for p in fixture_paths("writing"))
    assert names == sorted([*TESTED_HERE, "PassageHit.json"])


@pytest.mark.parametrize("name", sorted(TESTED_HERE))
def test_fixture_roundtrip_byte_for_byte(name):
    path = FIX / name
    assert fixture_class(path) is TESTED_HERE[name]
    assert_fixture_roundtrip(path, TESTED_HERE[name])


def test_documents_and_in_memory_of_the_theme_are_discovered():
    docs = {m.SCHEMA for m in registry.documents() if m.__module__.endswith(".writing")}
    assert docs == {"context_pack/1", "provenance/3"}
    mems = {m.__name__ for m in registry.in_memory() if m.__module__.endswith(".writing")}
    assert mems == {"ContextRequest", "PaperHit", "PassageHit"}


def test_fixtures_set_every_optional_field_at_least_once():
    """Le fixture dei documenti sono complete: ogni campo di primo livello compare non nullo."""
    for name, model in TESTED_HERE.items():
        d = _fixture(name)
        empty = sorted(k for k, v in d.items() if v is None or v == [] or v == {})
        assert empty == [], (name, empty)
        assert set(d) == {f.alias or n for n, f in model.model_fields.items()}, name


def test_models_reexports_the_theme():
    assert models.Provenance is Provenance


# ============================================================================
# EvidenceUnit
# ============================================================================

def _unit(**kw: Any) -> dict[str, Any]:
    text = "Zou et al. reported an attack success rate of 88% on Vicuna."
    d = {"doc_id": DOC2, "sid": "s4", "role": "REPORTED", "text_sha256": _sha(text), "text": text}
    d.update(kw)
    return d


def test_evidence_unit_sha_and_ref():
    u = EvidenceUnit.from_dict(_unit())
    assert u.ref == f"{DOC2}:s4"
    assert parse_evidence_ref(u.ref) == (DOC2, "s4")
    # senza testo l'hash non si può controllare: accettato
    assert EvidenceUnit.from_dict(_unit(text=None, text_sha256="0" * 64)).text is None
    with pytest.raises(ValidationError, match="sha256"):
        EvidenceUnit.from_dict(_unit(text="Testo diverso."))
    with pytest.raises(ValidationError):
        EvidenceUnit.from_dict(_unit(role="AIM"))
    with pytest.raises(ValidationError):
        EvidenceUnit.from_dict(_unit(is_citable=True))


# ============================================================================
# ContextPack
# ============================================================================

def test_context_pack_whitelist_candidates():
    pack = ContextPack.from_dict(_fixture("context_pack-1.json"))
    shown = ["arxiv:2301.99999", "doc:2c26b46b68ffc68f", "doi:10.0000/simple.filters"]
    assert pack.shown_work_ids() == shown
    assert [u.ref for u in pack.shown_evidence()] == [f"{DOC1}:s3", f"{DOC2}:s4"]
    assert pack.whitelist_candidates() == set(shown) | {"arxiv:2307.15043"}
    # senza carrier la whitelist è solo ciò che è mostrato
    no_carrier = pack.model_copy(update={"carrier_resolved_work_ids": []})
    assert no_carrier.whitelist_candidates() == set(shown)


def test_carrier_resolved_must_come_from_shown_reported_sentences():
    base = _fixture("context_pack-1.json")
    with pytest.raises(ValidationError, match="carrier_resolved_work_ids"):
        ContextPack.from_dict(dict(base, carrier_resolved_work_ids=["arxiv:2310.03684"]))
    # lo stesso work_id nei cites di una frase OWN non basta
    own = json.loads(json.dumps(base))
    own["blocks"][1]["units"][0]["role"] = "OWN"
    with pytest.raises(ValidationError, match="carrier_resolved_work_ids"):
        ContextPack.from_dict(own)
    own["carrier_resolved_work_ids"] = []
    assert ContextPack.from_dict(own).carrier_resolved_work_ids == []


def test_context_pack_validators():
    base = _fixture("context_pack-1.json")
    dup = json.loads(json.dumps(base))
    dup["blocks"][2]["work_id"] = dup["blocks"][0]["work_id"]
    with pytest.raises(ValidationError, match="ripetuti nei blocchi"):
        ContextPack.from_dict(dup)
    with pytest.raises(ValidationError, match="not_shown"):
        ContextPack.from_dict(dict(base, not_shown=[{"work_id": "arxiv:2301.99999",
                                                     "reason": "budget"}]))
    with pytest.raises(ValidationError, match="total"):
        ContextPack.from_dict(dict(base, tokens={"cards": 1}))
    with pytest.raises(ValidationError):
        ContextPack.from_dict(dict(base, tokens={"total": -1}))
    with pytest.raises(ValidationError):
        ContextPack.from_dict(dict(base, not_shown=[{"work_id": "arxiv:1", "reason": "Budget"}]))
    with pytest.raises(ValidationError):
        ContextPack.from_dict(dict(base, run_id="../x"))
    bad_block = json.loads(json.dumps(base))
    bad_block["blocks"][0]["priority"] = "tertiary"
    with pytest.raises(ValidationError):
        ContextPack.from_dict(bad_block)
    minimal = ContextPack(run_id=RUN, unit_id="u1", blocks=[], tokens={"total": 0})
    assert minimal.whitelist_candidates() == set()


def test_context_block_and_request_defaults():
    block = ContextBlock(work_id="arxiv:1", title="T", priority="primary")
    assert block.units == [] and block.key is None and block.card_view is None
    req = ContextRequest(run_id=RUN, unit_id="u1", section_key="s")
    assert (req.token_budget, req.mode, req.include_carrier_reports) == (40000, "write", True)
    assert req.queries == [] and req.reserved_tokens == {}
    assert ContextRequest.IN_MEMORY is True and PaperHit.IN_MEMORY is True
    assert PassageHit.IN_MEMORY is True and ContextPack.IN_MEMORY is False
    with pytest.raises(ValidationError):
        ContextRequest(run_id=RUN, unit_id="u1", section_key="s", mode="draft")
    with pytest.raises(ValidationError):
        ContextRequest(run_id=RUN, unit_id="u 1", section_key="s")


def test_context_request_token_counts_are_not_negative():
    base = {"run_id": RUN, "unit_id": "u1", "section_key": "s"}
    ok = ContextRequest(**base, token_budget=0, reserved_tokens={"outline": 0, "istruzioni": 900})
    assert ok.token_budget == 0 and ok.reserved_tokens == {"outline": 0, "istruzioni": 900}
    with pytest.raises(ValidationError, match="token_budget"):
        ContextRequest(**base, token_budget=-1)
    with pytest.raises(ValidationError, match="reserved_tokens"):
        ContextRequest(**base, reserved_tokens={"outline": -1})
    with pytest.raises(ValidationError, match="reserved_tokens"):
        ContextRequest(**base, reserved_tokens={"outline": 10, "istruzioni": -5})


# ============================================================================
# Provenance
# ============================================================================

def test_a_record_says_whose_words_support_it():
    given = _fixture("provenance-3.json")
    record = Provenance.from_dict(given).records[0]
    assert record.evidence[0].text and record.verification_status == "SUPPORTED"
    for bad in ({"evidence": []}, {"verification_status": "NOT_SUPPORTED"}, {"confidence": 1.5},
                {"citation_key": "a b"}, {"work_id": "zou"}, {"claim_type": "a"}):
        with pytest.raises(ValidationError):
            Provenance.from_dict(given | {"records": [given["records"][0] | bad]})
    with pytest.raises(ContractVersionError):
        Provenance.from_dict(given | {"schema": "provenance/2"})


# ============================================================================
# PaperHit
# ============================================================================

def test_paper_hit():
    base = _fixture("PaperHit.json")
    assert PaperHit.from_dict(base).rank == 1
    for bad in ({"rank": 0}, {"best_chunk_id": "xyz"}, {"work_id": "ref:b12"}):
        with pytest.raises(ValidationError):
            PaperHit.from_dict(dict(base, **bad))
    with pytest.raises(ValueError):
        PaperHit.from_json('{"work_id": "arxiv:1", "rank": 1, "score": NaN}')
    with pytest.raises(ValidationError):
        PaperHit(work_id="arxiv:1", rank=1, score=float("inf"))
