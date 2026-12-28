"""Basi dei contratti (``Part``, ``Contract``), tipi ID comuni, ``Span``, enum
condivisi e helper di ``paperhunter.contracts._base``.

Tutto su modelli sintetici definiti qui (non esportati, quindi fuori dalla scoperta del
registro). Ogni controllo positivo ha il suo negativo.
"""

from __future__ import annotations

import json
from typing import ClassVar, Literal, Optional

import pytest
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from paperhunter.contracts import (
    BibKey,
    ChunkId,
    Contract,
    ContractVersionError,
    DocId,
    EvidenceRef,
    Part,
    ReasonToken,
    ResolutionLevel,
    RunId,
    SectionRole,
    SentenceRole,
    Sha256Hex,
    Sid,
    Span,
    Token,
    WorkId,
    doc_work_id,
    is_doc_work_id,
    parse_evidence_ref,
    work_id_filename,
)
from tests.contracts_support import assert_text_roundtrip

DOC_ID = "ab" * 32
OTHER_DOC_ID = "0123456789abcdef" * 4


# ============================================================================
# Modelli sintetici
# ============================================================================

class Inner(Part):
    label: str
    weight: Optional[float] = None


class DocA(Contract):
    SCHEMA: ClassVar[str] = "test_doc/1"
    schema_version: Literal["test_doc/1"] = Field("test_doc/1", alias="schema")
    name: str
    score: Optional[float] = None
    inner: Optional[Inner] = None
    tags: list[str] = Field(default_factory=list)


class DocAReordered(Contract):
    """Stessi campi di ``DocA`` in un altro ordine: la forma canonica non cambia."""
    SCHEMA: ClassVar[str] = "test_doc/1"
    tags: list[str] = Field(default_factory=list)
    inner: Optional[Inner] = None
    score: Optional[float] = None
    name: str
    schema_version: Literal["test_doc/1"] = Field("test_doc/1", alias="schema")


class DocASerAlias(Contract):
    """Mutazione: alias di serializzazione cambiato su ``name``."""
    SCHEMA: ClassVar[str] = "test_doc/1"
    schema_version: Literal["test_doc/1"] = Field("test_doc/1", alias="schema")
    name: str = Field(..., serialization_alias="nome")
    score: Optional[float] = None
    inner: Optional[Inner] = None
    tags: list[str] = Field(default_factory=list)


class DocAAlias(Contract):
    """Mutazione: alias cambiato su ``name`` (in lettura e in scrittura)."""
    SCHEMA: ClassVar[str] = "test_doc/1"
    schema_version: Literal["test_doc/1"] = Field("test_doc/1", alias="schema")
    name: str = Field(..., alias="nome")
    score: Optional[float] = None
    inner: Optional[Inner] = None
    tags: list[str] = Field(default_factory=list)


# Fixture scritta a mano in forma canonica (una riga, chiavi ordinate, un a capo).
DOC_A_FIXTURE = (
    '{"inner": {"label": "è", "weight": 0.5}, "name": "Zoë", "schema": "test_doc/1", '
    '"score": null, "tags": ["b", "a"]}\n'
)


# ============================================================================
# Versione nei file
# ============================================================================

def test_constructor_fills_version_and_dump_uses_schema_key():
    doc = DocA(name="x")
    assert doc.schema_version == "test_doc/1"
    d = doc.to_dict()
    assert d["schema"] == "test_doc/1"
    assert "schema_version" not in d


def test_from_json_without_version_is_rejected():
    with pytest.raises(ContractVersionError, match="manca la chiave 'schema'"):
        DocA.from_json('{"name": "x"}')
    # controllo: lo stesso dict con la versione passa
    assert DocA.from_json('{"name": "x", "schema": "test_doc/1"}').name == "x"


def test_schema_version_key_in_dict_is_rejected():
    d = {"name": "x", "schema_version": "test_doc/1"}
    # controllo: senza il divieto pydantic lo accetterebbe (populate_by_name)
    assert DocA.model_validate(d).schema_version == "test_doc/1"
    with pytest.raises(ContractVersionError, match="schema_version"):
        DocA.from_dict(d)
    with pytest.raises(ContractVersionError):
        DocA.from_dict({**d, "schema": "test_doc/1"})


def test_wrong_version_is_rejected_with_found_and_expected():
    with pytest.raises(ContractVersionError) as exc:
        DocA.from_dict({"name": "x", "schema": "test_doc/2"})
    assert "test_doc/2" in str(exc.value) and "test_doc/1" in str(exc.value)
    assert isinstance(exc.value, ValueError)


def test_from_dict_non_dict_goes_to_validation():
    with pytest.raises(ValidationError):
        DocA.from_dict(["name", "x"])


def test_repeated_field_is_rejected_also_nested():
    with pytest.raises(ValueError, match="campo ripetuto"):
        DocA.from_json('{"name": "x", "name": "y", "schema": "test_doc/1"}')
    with pytest.raises(ValueError, match="campo ripetuto"):
        DocA.from_json(
            '{"name": "x", "schema": "test_doc/1", "inner": {"label": "a", "label": "b"}}'
        )
    with pytest.raises(ValueError, match="campo ripetuto"):
        Inner.from_json('{"label": "a", "label": "b"}')
    # controllo: json.loads da solo tiene l'ultimo valore senza errori
    assert json.loads('{"label": "a", "label": "b"}') == {"label": "b"}


def test_extra_field_is_rejected():
    with pytest.raises(ValidationError, match="extra"):
        DocA.from_dict({"name": "x", "schema": "test_doc/1", "nuovo": 1})
    with pytest.raises(ValidationError, match="extra"):
        Inner.from_dict({"label": "a", "nuovo": 1})
    with pytest.raises(ValidationError, match="extra"):
        DocA(name="x", inner={"label": "a", "nuovo": 1})


# ============================================================================
# Controlli sulle sottoclassi di Contract
# ============================================================================

@pytest.mark.parametrize("tag", ["Test/1", "test", "test/x", "test/1/2", "1test/1", "te-st/1"])
def test_malformed_schema_tag_is_rejected(tag):
    with pytest.raises(TypeError, match="SCHEMA"):
        type(
            "BadTag",
            (Contract,),
            {
                "__module__": __name__,
                "__annotations__": {"SCHEMA": ClassVar[str], "schema_version": Literal[tag]},
                "SCHEMA": tag,
                "schema_version": Field(tag, alias="schema"),
            },
        )


def test_missing_schema_tag_is_rejected():
    with pytest.raises(TypeError, match="SCHEMA"):
        class NoTag(Contract):
            name: str


def test_literal_different_from_schema_is_rejected():
    with pytest.raises(TypeError, match="Literal"):
        class WrongLiteral(Contract):
            SCHEMA: ClassVar[str] = "x_doc/2"
            schema_version: Literal["x_doc/1"] = Field("x_doc/1", alias="schema")

    with pytest.raises(TypeError, match="Literal"):
        class PlainStr(Contract):
            SCHEMA: ClassVar[str] = "x_doc/1"
            schema_version: str = Field("x_doc/1", alias="schema")


def test_missing_alias_is_rejected():
    with pytest.raises(TypeError, match="alias"):
        class NoAlias(Contract):
            SCHEMA: ClassVar[str] = "x_doc/1"
            schema_version: Literal["x_doc/1"] = "x_doc/1"


def test_version_default_different_from_schema_is_rejected():
    # Literal e alias giusti, default sbagliato: pydantic non valida i default, lo fa il controllo
    with pytest.raises(TypeError, match="default di schema_version"):
        class WrongDefault(Contract):
            SCHEMA: ClassVar[str] = "x_doc/1"
            schema_version: Literal["x_doc/1"] = Field("x_doc/2", alias="schema")

    # nessun default: la versione non si riempirebbe da sola
    with pytest.raises(TypeError, match="default di schema_version"):
        class NoDefault(Contract):
            SCHEMA: ClassVar[str] = "x_doc/1"
            schema_version: Literal["x_doc/1"] = Field(..., alias="schema")


def test_missing_version_field_is_rejected():
    with pytest.raises(TypeError, match="schema_version"):
        class NoField(Contract):
            SCHEMA: ClassVar[str] = "x_doc/1"
            name: str


def test_in_memory_contract_is_rejected():
    with pytest.raises(TypeError, match="IN_MEMORY"):
        class MemDoc(Contract):
            SCHEMA: ClassVar[str] = "x_doc/1"
            IN_MEMORY: ClassVar[bool] = True
            schema_version: Literal["x_doc/1"] = Field("x_doc/1", alias="schema")


def test_well_formed_contract_is_accepted():
    class GoodDoc(Contract):
        SCHEMA: ClassVar[str] = "good_doc_2/10"
        schema_version: Literal["good_doc_2/10"] = Field("good_doc_2/10", alias="schema")

    assert GoodDoc().to_dict() == {"schema": "good_doc_2/10"}
    assert Part.IN_MEMORY is False


# ============================================================================
# Forma canonica
# ============================================================================

def test_to_json_is_canonical_and_order_independent():
    a = DocA(name="Zoë", tags=["b", "a"], inner=Inner(label="è", weight=0.5))
    b = DocAReordered(name="Zoë", tags=["b", "a"], inner=Inner(label="è", weight=0.5))
    text = a.to_json()
    assert text == b.to_json()
    assert "\n" not in text
    assert "Zoë" in text and "\\u" not in text  # Unicode letterale
    keys = list(json.loads(text))
    assert keys == sorted(keys)
    assert text == json.dumps(a.to_dict(), ensure_ascii=False, sort_keys=True)
    # null presenti nel dump
    assert json.loads(text)["score"] is None
    # controllo: il dump di pydantic in ordine dei campi non è la forma canonica
    assert a.model_dump_json(by_alias=True) != text


def test_nan_is_rejected_in_input_and_json():
    with pytest.raises(ValidationError):
        DocA(name="x", score=float("nan"))
    with pytest.raises(ValidationError):
        Inner(label="x", weight=float("inf"))
    with pytest.raises(ValueError, match="non finito"):
        DocA.from_json('{"name": "x", "schema": "test_doc/1", "score": NaN}')
    # controllo: un float finito passa
    assert DocA(name="x", score=1.5).score == 1.5


def test_schema_key_is_required_in_exported_schema():
    js = DocA.model_json_schema(by_alias=True)
    assert "schema" in js["required"] and "name" in js["required"]
    assert js["properties"]["schema"]["const"] == "test_doc/1"

    # controllo: senza l'hook della base pydantic non la metterebbe tra i required
    class Plain(BaseModel):
        schema_version: Literal["p/1"] = Field("p/1", alias="schema")
        name: str

    assert "schema" not in Plain.model_json_schema(by_alias=True)["required"]


def test_handwritten_fixture_roundtrip_and_alias_mutation():
    assert_text_roundtrip(DocA, DOC_A_FIXTURE)
    # mutazione 1: alias di serializzazione cambiato → il round-trip diventa rosso
    with pytest.raises(AssertionError, match="round-trip"):
        assert_text_roundtrip(DocASerAlias, DOC_A_FIXTURE)
    # mutazione 2: alias cambiato anche in lettura → rosso (con populate_by_name il vecchio nome
    # si legge ancora, ma si riscrive col nuovo alias)
    with pytest.raises(AssertionError, match="round-trip"):
        assert_text_roundtrip(DocAAlias, DOC_A_FIXTURE)
    # forma non canonica (chiavi non ordinate) → rossa
    unsorted = '{"name": "Zoë", "schema": "test_doc/1", "inner": {"label": "è", "weight": 0.5}, ' \
               '"score": null, "tags": ["b", "a"]}\n'
    with pytest.raises(AssertionError):
        assert_text_roundtrip(DocA, unsorted)
    with pytest.raises(AssertionError, match="a capo"):
        assert_text_roundtrip(DocA, DOC_A_FIXTURE + "\n")


# ============================================================================
# Tipi ID
# ============================================================================

def _ok(tp, value) -> bool:
    try:
        TypeAdapter(tp).validate_python(value)
    except ValidationError:
        return False
    return True


ID_CASES = [
    # (tipo, validi, non validi)
    (DocId, [DOC_ID], ["AB" * 32, "ab" * 31, DOC_ID + "\n", "g" * 64, ""]),
    (
        WorkId,
        ["doi:10.1145/3600", "arxiv:2307.15043", "dblp:conf/x/Y23", "doc:" + DOC_ID[:16],
         "w:" + "x" * 256],
        ["doc:" + DOC_ID[:15], "doc:" + "AB" * 8, "doc:" + DOC_ID[:17], "ctx:abc", "ref:b12",
         "pdf:abc", "DOI:10.1/x", "doi:", "doi:a b", "noscheme", "1doi:x", "w:" + "x" * 257,
         "doi:x\n"],
    ),
    (Sid, ["s1", "s10", "s999"], ["s0", "s01", "S1", "w1", "s", "s1\n", "s-1"]),
    (EvidenceRef, [f"{DOC_ID}:s3"],
     [f"{DOC_ID}:s0", f"{DOC_ID.upper()}:s3", DOC_ID, f"{DOC_ID}:w1", f"{DOC_ID[:16]}:s3",
      f"{DOC_ID}:s3\n"]),
    (ChunkId, ["0123456789abcdef"], ["0123456789ABCDEF", "0123456789abcde", "x" * 16]),
    (Sha256Hex, [DOC_ID], ["AB" * 32, DOC_ID[:-1]]),
    (BibKey, ["Zou_2023_GCG", "a:b/c-d.e", "x" * 128],
     ["a b", "a,b", "a;b", "[a]", "a]", "", "x" * 129, "a\tb"]),
    (RunId, ["b1", "Run_v36.run-1", "a" * 64, "0"],
     ["a/b", ".hidden", "a" * 65, "", "-a", "_a", "a b"]),
    (Token, ["prompt_injection", "sec/1.2:x-y", "x" * 128], ["a b", "", "x" * 129, "é"]),
    (ReasonToken, ["invalid_key", "budget", "a" * 64],
     ["Budget", "a" * 65, "1abc", "a-b", "", "_a", "a b"]),
]


@pytest.mark.parametrize("tp,valid,invalid", ID_CASES, ids=lambda x: getattr(x, "__name__", ""))
def test_id_types_positive_and_negative(tp, valid, invalid):
    for value in valid:
        assert _ok(tp, value), f"atteso valido: {value!r}"
    for value in invalid:
        assert not _ok(tp, value), f"atteso non valido: {value!r}"


def test_id_types_cover_every_exported_id_type():
    import paperhunter.contracts._base as base

    tested = {id(tp) for tp, _, _ in ID_CASES}
    names = ["DocId", "WorkId", "Sid", "EvidenceRef", "ChunkId", "Sha256Hex",
             "BibKey", "RunId", "Token", "ReasonToken"]
    assert all(id(getattr(base, n)) in tested for n in names)


def test_work_id_doc_scheme_matches_doc_work_id():
    assert _ok(WorkId, doc_work_id(DOC_ID))
    assert _ok(WorkId, doc_work_id(OTHER_DOC_ID))


# ============================================================================
# Span
# ============================================================================

def test_span_bounds():
    assert Span(start=0, end=1).end == 1
    with pytest.raises(ValidationError, match="span"):
        Span(start=3, end=3)
    with pytest.raises(ValidationError, match="span"):
        Span(start=4, end=2)
    with pytest.raises(ValidationError):
        Span(start=-1, end=2)
    with pytest.raises(ValidationError, match="extra"):
        Span(start=0, end=1, length=1)
    assert Span.from_json('{"end": 5, "start": 2}').to_json() == '{"end": 5, "start": 2}'


# ============================================================================
# Enum condivisi
# ============================================================================

def test_shared_enums_values():
    assert [e.value for e in ResolutionLevel] == ["ESATTO", "CANDIDATO", "NON_RISOLTO"]
    assert [e.value for e in SentenceRole] == ["OWN", "REPORTED", "MIXED", "BACKGROUND"]
    assert "AIM" not in {e.value for e in SentenceRole}
    assert [e.value for e in SectionRole] == [
        "abstract", "introduction", "related", "background", "method", "experiments",
        "results", "discussion", "limitations", "conclusion", "appendix", "caption", "table",
        "other",
    ]
    assert issubclass(SectionRole, str)


# ============================================================================
# Helper
# ============================================================================

def test_doc_work_id_and_is_doc_work_id():
    assert doc_work_id(DOC_ID) == "doc:" + DOC_ID[:16]
    for bad in ["AB" * 32, DOC_ID[:-1], 123, DOC_ID + "\n"]:
        with pytest.raises(ValueError):
            doc_work_id(bad)
    assert is_doc_work_id("doc:" + DOC_ID[:16])
    assert not is_doc_work_id("doi:10.1/x")
    assert not is_doc_work_id(None)


def test_parse_evidence_ref():
    assert parse_evidence_ref(f"{DOC_ID}:s12") == (DOC_ID, "s12")
    for bad in [f"{DOC_ID}:s0", f"{DOC_ID}s1", "x:s1", f"{DOC_ID}:s1\n", None]:
        with pytest.raises(ValueError):
            parse_evidence_ref(bad)


def test_work_id_filename():
    assert work_id_filename("doi:10.1145/abc") == "doi%3A10.1145%2Fabc"
    assert work_id_filename("doc:" + DOC_ID[:16]) == "doc%3A" + DOC_ID[:16]
    assert "/" not in work_id_filename("dblp:conf/a/b")
