"""Protocol dei servizi e fake (``tests/fakes.py``).

- ``IMPLEMENTATIONS``: coppie (Protocol, fabbrica), i 4 fake e le classi vere: il test di firma
  gira anche sull'implementazione e non solo sui fake scritti per soddisfare il Protocol;
- ``protocol_mismatches(obj, P)``: oltre a ``isinstance`` (che vede solo i nomi dei metodi)
  confronta nomi, tipo (posizionale, solo per nome), tipi risolti, default e ordine dei
  parametri e il tipo restituito;
- comportamento dei fake che gli altri test danno per scontato (catalogo, resolver, schede,
  retrieval);
- fixture ``PassageHit.json``, che dipende da ``text.py`` (riferimento in avanti di
  ``writing.py``).

Ogni controllo ha il suo caso negativo.
"""

from __future__ import annotations

import ast
import inspect
import sys
import types
import typing
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Optional

import pytest

import paperhunter.contracts as contracts
from paperhunter.cards.builder import Cards
from paperhunter.catalog import Catalog
from paperhunter.contracts import registry
from paperhunter.indexing.retrieval_service import Retrieval
from paperhunter.models import (
    Card,
    CardService,
    CatalogService,
    PassageHit,
    PassagePayloadV4,
    ReasonCode,
    ResolutionLevel,
    ResolutionResult,
    ResolverService,
    RetrievalService,
    WorkRecord,
)
from paperhunter.resolve.resolver import Resolver
from tests.contracts_support import FIXTURES_ROOT, PROJECT_ROOT, assert_fixture_roundtrip
from tests.fakes import FakeCardService, FakeCatalog, FakeResolver, FakeRetrieval

# Protocol → fabbrica. Una fabbrica con un parametro obbligatorio riceve ``tmp_path``; senza,
# si chiama senza argomenti. Chi implementa un servizio aggiunge qui la classe vera.
IMPLEMENTATIONS: tuple[tuple[type, Callable[..., Any]], ...] = (
    (CatalogService, FakeCatalog),
    (CatalogService, lambda tmp_path: Catalog(tmp_path / "catalog.sqlite", create=True)),
    (ResolverService, FakeResolver),
    (ResolverService, lambda tmp_path: Resolver(
        Catalog(tmp_path / "catalog.sqlite", create=True), None, None, None)),
    (CardService, FakeCardService),
    (CardService, lambda tmp_path: Cards(Catalog(tmp_path / "catalog.sqlite", create=True))),
    (RetrievalService, FakeRetrieval),
    (RetrievalService, lambda tmp_path: Retrieval(None, "", None)),
)

EXPECTED_PROTOCOLS = {CatalogService, ResolverService, CardService, RetrievalService}


# ============================================================================
# Confronto delle firme
# ============================================================================

_NONE = type(None)


def _norm_type(tp: Any) -> Any:
    """Forma confrontabile di un tipo risolto.

    ``Optional[X]`` e ``X | None`` coincidono, come ``typing.Sequence[X]`` e
    ``collections.abc.Sequence[X]``; l'ordine dei valori di ``Literal`` e dei membri di un'unione
    non conta. I metadati di ``Annotated`` (pattern di ``WorkId``, ``DocId``, ...) sono già tolti
    da ``get_type_hints``: un'implementazione può scrivere ``str`` dove il Protocol ha
    ``WorkId``.
    """
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if origin is typing.Union or origin is types.UnionType:
        return ("union", frozenset(_norm_type(a) for a in args))
    if origin is typing.Literal:
        return ("literal", frozenset(args))
    if origin is not None:
        return (origin, tuple(_norm_type(a) for a in args)) if args else origin
    return tp


def _hints(func: Any, localns: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    func = getattr(func, "__func__", func)
    return typing.get_type_hints(func, localns=localns)


def _describe(tp: Any) -> str:
    return getattr(tp, "__name__", None) or repr(tp)


def protocol_methods(protocol: type) -> list[str]:
    """I metodi pubblici dichiarati nel corpo del Protocol, in ordine di definizione."""
    return [
        name
        for name, value in vars(protocol).items()
        if not name.startswith("_") and inspect.isfunction(value)
    ]


def protocol_mismatches(obj: Any, protocol: type) -> list[str]:
    """Differenze tra i metodi di ``obj`` e quelli del Protocol; ``[]`` se coincidono.

    Per ogni metodo: stessi parametri nello stesso ordine, con lo stesso nome, tipo di passaggio
    (posizionale o solo per nome), tipo risolto e default; stesso tipo restituito.
    L'implementazione può aggiungere parametri dopo quelli del Protocol solo se hanno un default
    (resta sostituibile). Le annotazioni del Protocol si risolvono con i nomi esportati da
    ``paperhunter.contracts``, per i riferimenti in avanti tra temi.
    """
    localns = vars(contracts)
    problems: list[str] = []
    for name in protocol_methods(protocol):
        where = f"{type(obj).__name__}.{name}"
        impl = getattr(obj, name, None)
        if impl is None or not callable(impl):
            problems.append(f"{where}: metodo mancante")
            continue
        proto_func = vars(protocol)[name]
        proto_params = list(inspect.signature(proto_func).parameters.values())[1:]  # senza self
        impl_params = list(inspect.signature(impl).parameters.values())
        proto_hints = _hints(proto_func, localns)
        try:
            impl_hints = _hints(impl)
        except Exception as exc:  # annotazione non risolvibile nell'implementazione
            problems.append(f"{where}: annotazioni non risolvibili ({exc})")
            continue
        for i, pp in enumerate(proto_params):
            if i >= len(impl_params):
                problems.append(f"{where}: manca il parametro {pp.name!r}")
                continue
            ip = impl_params[i]
            if ip.name != pp.name:
                problems.append(f"{where}: parametro {i + 1} è {ip.name!r}, atteso {pp.name!r}")
                continue
            if ip.kind != pp.kind:
                problems.append(
                    f"{where}({pp.name}): passaggio {ip.kind.description}, "
                    f"atteso {pp.kind.description}"
                )
            if not (type(ip.default) is type(pp.default) and ip.default == pp.default):
                problems.append(
                    f"{where}({pp.name}): default {ip.default!r}, atteso {pp.default!r}"
                )
            if pp.name not in impl_hints:
                problems.append(f"{where}({pp.name}): parametro senza annotazione")
            elif _norm_type(impl_hints[pp.name]) != _norm_type(proto_hints[pp.name]):
                problems.append(
                    f"{where}({pp.name}): tipo {_describe(impl_hints[pp.name])}, "
                    f"atteso {_describe(proto_hints[pp.name])}"
                )
        for ip in impl_params[len(proto_params):]:
            if ip.default is inspect.Parameter.empty and ip.kind not in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                problems.append(f"{where}: parametro in più {ip.name!r} senza default")
        if "return" not in impl_hints:
            problems.append(f"{where}: tipo restituito non annotato")
        elif _norm_type(impl_hints["return"]) != _norm_type(proto_hints["return"]):
            problems.append(
                f"{where}: restituisce {_describe(impl_hints['return'])}, "
                f"atteso {_describe(proto_hints['return'])}"
            )
    return problems


def _build(factory: Callable[..., Any], tmp_path: Path) -> Any:
    required = [
        p
        for p in inspect.signature(factory).parameters.values()
        if p.default is inspect.Parameter.empty
        and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    return factory(tmp_path) if required else factory()


# ============================================================================
# Protocol e IMPLEMENTATIONS
# ============================================================================

def _exported_protocols() -> set[type]:
    return {
        obj
        for name in contracts.__all__
        if isinstance(obj := getattr(contracts, name), type)
        and getattr(obj, "_is_protocol", False)
    }


def test_exported_protocols_are_the_four_and_runtime_checkable():
    assert _exported_protocols() == EXPECTED_PROTOCOLS
    for protocol in EXPECTED_PROTOCOLS:
        assert getattr(protocol, "_is_runtime_protocol", False), protocol.__name__
        assert protocol_methods(protocol), protocol.__name__


def test_implementations_cover_every_protocol():
    assert {p for p, _ in IMPLEMENTATIONS} == _exported_protocols()


@pytest.mark.parametrize(
    "protocol,factory", IMPLEMENTATIONS, ids=[p.__name__ for p, _ in IMPLEMENTATIONS]
)
def test_implementation_is_instance_and_matches_signatures(protocol, factory, tmp_path):
    obj = _build(factory, tmp_path)
    assert isinstance(obj, protocol)
    assert protocol_mismatches(obj, protocol) == []


def test_protocol_annotations_resolve_forward_refs():
    # RetrievalService usa Card e PassageHit (che contiene PassagePayloadV4) da altri temi
    hints = _hints(vars(RetrievalService)["get_cards"], vars(contracts))
    assert _norm_type(hints["return"]) == (list, (Card,))
    with pytest.raises(NameError):  # controllo: senza i nomi esportati non si risolve
        typing.get_type_hints(vars(RetrievalService)["get_cards"])


@pytest.mark.parametrize(
    "protocol,factory", IMPLEMENTATIONS, ids=[p.__name__ for p, _ in IMPLEMENTATIONS]
)
def test_class_without_a_method_is_not_an_instance(protocol, factory, tmp_path):
    impl_cls = type(_build(factory, tmp_path))
    methods = protocol_methods(protocol)
    for dropped in methods:
        partial_cls = type(
            "Partial", (), {m: getattr(impl_cls, m) for m in methods if m != dropped}
        )
        partial = partial_cls()
        assert not isinstance(partial, protocol), (protocol.__name__, dropped)
        assert protocol_mismatches(partial, protocol) == [f"Partial.{dropped}: metodo mancante"]


# --- casi negativi del confronto delle firme, su CardService e ResolverService ------------

class _CardOk:
    def build_card(self, doc_id: str) -> Card: ...

    def validate_card(self, card: Card) -> list[str]: ...


class _CardRenamed:
    def build_card(self, document_id: str) -> Card: ...

    def validate_card(self, card: Card) -> list[str]: ...


class _CardWrongType:
    def build_card(self, doc_id: int) -> Card: ...

    def validate_card(self, card: Card) -> list[str]: ...


class _CardWrongReturn:
    def build_card(self, doc_id: str) -> Card: ...

    def validate_card(self, card: Card) -> list[int]: ...


class _CardExtraRequired:
    def build_card(self, doc_id: str, force: bool) -> Card: ...

    def validate_card(self, card: Card) -> list[str]: ...


class _CardExtraOptional:
    def build_card(self, doc_id: str, force: bool = False) -> Card: ...

    def validate_card(self, card: Card) -> list[str]: ...


class _CardMissingParam:
    def build_card(self) -> Card: ...

    def validate_card(self, card: Card) -> list[str]: ...


class _CardUnannotated:
    def build_card(self, doc_id) -> Card: ...  # noqa: ANN001

    def validate_card(self, card: Card): ...  # noqa: ANN201


class _ResolverPositional:
    def resolve(
        self,
        raw: Optional[str] = None,
        title: Optional[str] = None,
        authors: Sequence[str] = (),
        year: Optional[int] = None,
        doi: Optional[str] = None,
        arxiv_id: Optional[str] = None,
    ) -> ResolutionResult: ...


class _ResolverWrongDefault:
    def resolve(
        self,
        *,
        raw: Optional[str] = None,
        title: Optional[str] = None,
        authors: Sequence[str] = [],  # noqa: B006
        year: Optional[int] = None,
        doi: Optional[str] = None,
        arxiv_id: Optional[str] = None,
    ) -> ResolutionResult: ...


class _ResolverReordered:
    def resolve(
        self,
        *,
        title: Optional[str] = None,
        raw: Optional[str] = None,
        authors: Sequence[str] = (),
        year: Optional[int] = None,
        doi: Optional[str] = None,
        arxiv_id: Optional[str] = None,
    ) -> ResolutionResult: ...


class _ResolverPep604:
    """Stessa firma del Protocol scritta con ``X | None`` e ``typing.Sequence``."""

    def resolve(
        self,
        *,
        raw: str | None = None,
        title: str | None = None,
        authors: typing.Sequence[str] = (),  # noqa: UP006
        year: int | None = None,
        doi: str | None = None,
        arxiv_id: str | None = None,
    ) -> ResolutionResult: ...


def test_signature_check_accepts_equivalent_signatures():
    assert protocol_mismatches(_CardOk(), CardService) == []
    assert protocol_mismatches(_CardExtraOptional(), CardService) == []
    assert protocol_mismatches(_ResolverPep604(), ResolverService) == []


@pytest.mark.parametrize(
    "obj,protocol,fragment",
    [
        (_CardRenamed(), CardService, "parametro 1 è 'document_id', atteso 'doc_id'"),
        (_CardWrongType(), CardService, "build_card(doc_id): tipo int, atteso str"),
        (_CardWrongReturn(), CardService, "validate_card: restituisce"),
        (_CardExtraRequired(), CardService, "parametro in più 'force' senza default"),
        (_CardMissingParam(), CardService, "manca il parametro 'doc_id'"),
        (_CardUnannotated(), CardService, "build_card(doc_id): parametro senza annotazione"),
        (_ResolverPositional(), ResolverService, "resolve(raw): passaggio positional or keyword"),
        (_ResolverWrongDefault(), ResolverService, "resolve(authors): default []"),
        (_ResolverReordered(), ResolverService, "parametro 1 è 'title', atteso 'raw'"),
    ],
    ids=["rinominato", "tipo", "ritorno", "in-piu-obbligatorio", "mancante", "non-annotato",
         "posizionale", "default", "ordine"],
)
def test_signature_check_reports_differences(obj, protocol, fragment):
    assert isinstance(obj, protocol)  # isinstance non vede la differenza
    problems = protocol_mismatches(obj, protocol)
    assert any(fragment in p for p in problems), problems


def test_unannotated_return_is_reported():
    problems = protocol_mismatches(_CardUnannotated(), CardService)
    assert "_CardUnannotated.validate_card: tipo restituito non annotato" in problems


def test_norm_type_equivalences_and_differences():
    from collections.abc import Sequence as AbcSequence

    assert _norm_type(Optional[str]) == _norm_type(str | None)
    assert _norm_type(typing.Sequence[str]) == _norm_type(AbcSequence[str])  # noqa: UP006
    assert _norm_type(typing.Literal["a", "b"]) == _norm_type(typing.Literal["b", "a"])
    assert _norm_type(Optional[str]) != _norm_type(str)
    assert _norm_type(list[str]) != _norm_type(list[int])
    assert _norm_type(typing.Literal["a"]) != _norm_type(typing.Literal["a", "b"])


# ============================================================================
# I fake importano solo paperhunter.models e la libreria standard
# ============================================================================

FAKES_PATH = PROJECT_ROOT / "tests" / "fakes.py"


def import_problems(source: str) -> list[str]:
    """Import non ammessi in un modulo di fake (AST, a qualunque profondità)."""
    problems = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                problems.append(f"import relativo: {ast.unparse(node)}")
                continue
            mods = [node.module or ""]
        else:
            continue
        for mod in mods:
            top = mod.split(".")[0]
            if mod == "paperhunter.models" or top == "__future__":
                continue
            if top in sys.stdlib_module_names:
                continue
            problems.append(mod)
    return problems


def test_fakes_import_only_models_and_stdlib():
    assert import_problems(FAKES_PATH.read_text(encoding="utf-8")) == []


def test_import_check_on_synthetic_source():
    bad = (
        "import json\nfrom paperhunter.models import Card\n"
        "from paperhunter.contracts import Card\nimport pydantic\nfrom . import x\n"
        "def f():\n    from paperhunter.config import settings\n"
    )
    assert import_problems(bad) == [
        "paperhunter.contracts",
        "pydantic",
        "import relativo: from . import x",
        "paperhunter.config",
    ]


# ============================================================================
# Comportamento dei fake
# ============================================================================

def _fixture(theme: str, name: str) -> str:
    return (FIXTURES_ROOT / theme / name).read_text(encoding="utf-8")


DOC_B = "cd" * 32
DOC_C = "ef" * 32


def _works() -> tuple[WorkRecord, WorkRecord, WorkRecord]:
    exact = WorkRecord.from_json(_fixture("identity", "WorkRecord.json"))
    candidate = WorkRecord(
        work_id="arxiv:2310.03684",
        level=ResolutionLevel.CANDIDATO,
        in_corpus=True,
        doc_ids=[DOC_B],
        title="SmoothLLM",
    )
    doc_work = WorkRecord(
        work_id="doc:efefefefefefefef",
        level=ResolutionLevel.NON_RISOLTO,
        in_corpus=True,
        doc_ids=[DOC_C],
        title="Senza identità",
    )
    return exact, candidate, doc_work


class TestFakeCatalog:
    def test_work_for_key_only_for_exact_keys(self):
        exact, candidate, doc_work = _works()
        catalog = FakeCatalog([exact, candidate, doc_work])
        assert catalog.work_for_key(exact.bibtex_key) == exact.work_id
        assert catalog.work_for_key("Rossi_2023_Filter_ffffff") is None
        # una chiave di un'opera non più ESATTA (lo stesso catalogo senza l'opera) non risolve
        assert FakeCatalog([candidate, doc_work]).work_for_key(exact.bibtex_key) is None

    def test_lookup_methods(self):
        exact, candidate, doc_work = _works()
        catalog = FakeCatalog(
            [exact, candidate, doc_work], aliases={"doi:10.48550/arxiv.2307.15043": exact.work_id}
        )
        assert catalog.get_work(candidate.work_id) is candidate
        assert catalog.get_work("arxiv:0000.00000") is None
        assert catalog.resolve_alias("doi:10.48550/arxiv.2307.15043") == exact.work_id
        assert catalog.resolve_alias("doi:10.1/other") is None
        assert catalog.work_for_doc(exact.doc_ids[0]) == exact.work_id
        assert catalog.work_for_doc(DOC_C) == doc_work.work_id
        assert catalog.work_for_doc("00" * 32) is None

    def test_repeated_work_id_is_rejected(self):
        exact, _, _ = _works()
        with pytest.raises(ValueError, match="ripetuto"):
            FakeCatalog([exact, exact])


class TestFakeResolver:
    def test_lookup_order_and_miss(self):
        by_doi = ResolutionResult(
            level=ResolutionLevel.ESATTO, reason=ReasonCode.OK_DOI, work_id="doi:10.1/a"
        )
        by_arxiv = ResolutionResult(
            level=ResolutionLevel.ESATTO, reason=ReasonCode.OK_ARXIV, work_id="arxiv:2307.15043"
        )
        by_title = ResolutionResult(
            level=ResolutionLevel.CANDIDATO, reason=ReasonCode.LOW_SIM, work_id="arxiv:2310.03684"
        )
        resolver = FakeResolver(
            {"doi:10.1/A": by_doi, "arxiv:2307.15043": by_arxiv, "  SmoothLLM ": by_title}
        )
        assert resolver.resolve(doi="10.1/a", arxiv_id="2307.15043") is by_doi
        assert resolver.resolve(arxiv_id="2307.15043", title="smoothllm") is by_arxiv
        assert resolver.resolve(title="smoothllm") is by_title
        miss = resolver.resolve(raw="nessuna corrispondenza", authors=["A"], year=2020)
        assert (miss.level, miss.reason, miss.work_id) == (
            ResolutionLevel.NON_RISOLTO, ReasonCode.MISS, None
        )
        assert len(resolver.calls) == 4
        assert resolver.calls[-1]["authors"] == ("A",)

    def test_resolve_is_keyword_only(self):
        with pytest.raises(TypeError):
            FakeResolver().resolve("raw text")  # type: ignore[misc]


def _card_dict() -> dict[str, Any]:
    return Card.from_json(_fixture("text", "card-2.json")).to_dict()


class TestFakeCardService:
    def test_build_and_validate(self):
        card = Card.from_json(_fixture("text", "card-2.json"))
        service = FakeCardService([card])
        assert service.build_card(card.identity.doc_id) is card
        with pytest.raises(KeyError):
            service.build_card("00" * 32)
        assert service.validate_card(card) == []

    def test_validate_reports_long_method_and_foreign_evidence(self):
        long_method = _card_dict()
        long_method["method"] = " ".join(["word"] * 81)
        assert FakeCardService().validate_card(Card.from_dict(long_method)) == [
            "method_max_words"
        ]
        at_limit = _card_dict()
        at_limit["method"] = " ".join(["word"] * 80)
        assert FakeCardService().validate_card(Card.from_dict(at_limit)) == []
        foreign = _card_dict()
        foreign["own_results"][0]["evidence"] = [f"{DOC_B}:s1"]
        assert FakeCardService().validate_card(Card.from_dict(foreign)) == ["evidence_same_doc"]

    def test_two_cards_for_the_same_doc_are_rejected(self):
        card = Card.from_json(_fixture("text", "card-2.json"))
        with pytest.raises(ValueError):
            FakeCardService([card, card])


# --- retrieval ------------------------------------------------------------------------

def _passage_hit() -> PassageHit:
    return PassageHit.from_json(_fixture("writing", "PassageHit.json"))


def _retrieval() -> tuple[FakeRetrieval, PassagePayloadV4, PassagePayloadV4]:
    """Il passaggio della fixture (opera A, frase REPORTED con callout risolto) e uno di
    un'altra opera, senza callout."""
    a = _passage_hit().passage
    b_dict = PassagePayloadV4.from_json(_fixture("text", "passage-1.json")).to_dict()
    b_dict["callouts"] = []
    b_dict["cited_work_ids"] = []
    b_dict["sent_attr"] = {}
    b_dict["has_reported"] = False
    b = PassagePayloadV4.from_dict(b_dict)
    return FakeRetrieval([b, a]), a, b


class TestFakeRetrieval:
    def test_search_and_fetch(self):
        retrieval, a, b = _retrieval()
        hits = retrieval.search_passages("GCG suffixes filter")
        assert hits and hits[0].passage.work_id == a.work_id and hits[0].rank == 1
        assert retrieval.search_passages("GCG", work_ids=[b.work_id]) == []
        papers = retrieval.search_papers(["prompt injection"])
        assert [p.work_id for p in papers] == [b.work_id]
        fetched = retrieval.fetch_passages(sids=[f"{a.doc_id}:s4"])
        assert [h.passage.chunk_id for h in fetched] == [a.chunk_id]
        # s3 esiste solo nel documento di a: con il doc_id di b non si trova
        assert retrieval.fetch_passages(sids=[f"{b.doc_id}:s3"]) == []
        assert [h.passage.chunk_id for h in retrieval.fetch_passages(work_ids=[b.work_id])] == [
            b.chunk_id
        ]


# ============================================================================
# Fixture PassageHit.json (dipende da text.py)
# ============================================================================

def test_passage_hit_fixture_roundtrip():
    path = FIXTURES_ROOT / "writing" / "PassageHit.json"
    assert_fixture_roundtrip(path, PassageHit)
    hit = _passage_hit()
    assert isinstance(hit.passage, PassagePayloadV4)
    assert PassageHit.__pydantic_complete__
    assert PassageHit in registry.in_memory()


def test_passage_hit_rejects_an_invalid_nested_passage():
    data = _passage_hit().to_dict()
    data["passage"]["sids"] = ["s4", "s3"]  # sids non crescenti: il payload annidato si valida
    with pytest.raises(ValueError):
        PassageHit.from_dict(data)
