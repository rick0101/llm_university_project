"""Contratti del tema identità (``paperhunter.contracts.identity``).

``ReasonCode`` e costanti, ``ResolutionResult``, ``WorkRecord`` (con ``citable``), forma dei
Protocol ``CatalogService`` e ``ResolverService``, fixture scritte a mano (round-trip byte per
byte). Ogni validatore ha almeno un caso positivo e uno negativo. I fake e la conformità ai
Protocol li prova ``test_contracts_protocols``.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

import paperhunter.contracts as contracts
from paperhunter.contracts import (
    REASONS_OK,
    REASONS_RETRY,
    CatalogService,
    Part,
    ReasonCode,
    ResolutionLevel,
    ResolutionResult,
    ResolverService,
    WorkRecord,
)
from tests.contracts_support import (
    assert_fixture_roundtrip,
    assert_text_roundtrip,
    fixture_class,
    fixture_paths,
)

DOC_ID = "ab" * 32
OTHER_DOC_ID = "0123456789abcdef" * 4
SHA = "0123456789abcdef" * 4
DOC_WORK = "doc:" + DOC_ID[:16]

ESATTO = ResolutionLevel.ESATTO
CANDIDATO = ResolutionLevel.CANDIDATO
NON_RISOLTO = ResolutionLevel.NON_RISOLTO

NOT_OK_REASONS = [r for r in ReasonCode if r not in REASONS_OK]


def make_result(**over):
    base = {"level": ESATTO, "reason": ReasonCode.OK_DOI, "work_id": "doi:10.1234/abc"}
    base.update(over)
    return ResolutionResult(**base)


def make_work(**over):
    """Opera ESATTA fuori corpus, la più semplice che rispetta gli invarianti."""
    base = {
        "work_id": "arxiv:2307.15043",
        "level": ESATTO,
        "in_corpus": False,
        "title": "Un titolo",
        "bibtex_key": "Zou_2023_Universal_a1b2c3",
    }
    base.update(over)
    return WorkRecord(**base)


def make_doc_work(**over):
    """Documento del corpus non risolto: ``doc:``, CANDIDATO, in corpus, senza chiave."""
    base = {
        "work_id": DOC_WORK,
        "level": CANDIDATO,
        "in_corpus": True,
        "title": "Un documento",
        "doc_ids": [DOC_ID],
    }
    base.update(over)
    return WorkRecord(**base)


# ============================================================================
# ReasonCode e costanti
# ============================================================================

class TestReasonCode:
    def test_valori(self):
        assert {r.value for r in ReasonCode} == {
            "OK_ARXIV", "OK_DOI", "OK_TITLE", "MISS", "AMBIGUOUS", "LOW_SIM",
            "AUTHOR_MISMATCH", "YEAR_MISMATCH", "MISSING_FIELDS", "ALONE", "ERROR_NET",
            "ERROR_RATE",
        }  # fmt: skip

    def test_valore_uguale_al_nome(self):
        assert all(r.value == r.name for r in ReasonCode)

    def test_reasons_ok(self):
        assert REASONS_OK == {ReasonCode.OK_ARXIV, ReasonCode.OK_DOI, ReasonCode.OK_TITLE}
        assert all(r.name.startswith("OK_") for r in REASONS_OK)
        assert {r for r in ReasonCode if r.name.startswith("OK_")} == set(REASONS_OK)

    def test_reasons_retry_solo_errori_di_rete_e_di_frequenza(self):
        assert REASONS_RETRY == {ReasonCode.ERROR_NET, ReasonCode.ERROR_RATE}
        # Un esito di mancato incontro o ambiguo non si ritenta.
        for reason in (ReasonCode.MISS, ReasonCode.AMBIGUOUS, ReasonCode.LOW_SIM):
            assert reason not in REASONS_RETRY

    def test_ok_e_retry_disgiunti(self):
        assert REASONS_OK.isdisjoint(REASONS_RETRY)

    def test_costanti_immutabili(self):
        assert isinstance(REASONS_OK, frozenset)
        assert isinstance(REASONS_RETRY, frozenset)

    def test_valore_sconosciuto_rifiutato(self):
        with pytest.raises(ValueError):
            ReasonCode("OK_ISBN")


# ============================================================================
# ResolutionResult
# ============================================================================

class TestResolutionResult:
    def test_tipo_in_memoria_senza_versione(self):
        assert ResolutionResult.IN_MEMORY is True
        assert issubclass(ResolutionResult, Part)
        assert not issubclass(ResolutionResult, contracts.Contract)
        assert "schema" not in make_result().to_dict()

    def test_esempio_minimo_e_default(self):
        r = make_result()
        assert (r.rule, r.ruleset, r.log_id, r.carrier_count) == (None, None, None, None)
        assert r.candidates == []
        d = r.to_dict()
        assert d["level"] == "ESATTO" and d["reason"] == "OK_DOI"
        assert set(d) == {
            "level", "reason", "work_id", "rule", "ruleset", "log_id", "candidates",
            "carrier_count",
        }  # fmt: skip
        assert_text_roundtrip(ResolutionResult, r.to_json() + "\n")

    @pytest.mark.parametrize("reason", sorted(REASONS_OK, key=lambda r: r.value))
    def test_esatto_con_ogni_motivo_ok(self, reason):
        assert make_result(reason=reason).level == ESATTO

    @pytest.mark.parametrize("reason", NOT_OK_REASONS, ids=lambda r: r.value)
    def test_esatto_con_motivo_non_ok_rifiutato(self, reason):
        with pytest.raises(ValidationError, match="REASONS_OK"):
            make_result(reason=reason)

    @pytest.mark.parametrize("level", [CANDIDATO, NON_RISOLTO])
    @pytest.mark.parametrize("reason", sorted(REASONS_OK, key=lambda r: r.value))
    def test_non_esatto_con_motivo_ok_rifiutato(self, level, reason):
        # L'equivalenza vale nei due versi: OK_* solo con ESATTO.
        with pytest.raises(ValidationError, match="REASONS_OK"):
            ResolutionResult(level=level, reason=reason)

    @pytest.mark.parametrize("reason", NOT_OK_REASONS, ids=lambda r: r.value)
    def test_candidato_con_ogni_motivo_non_ok(self, reason):
        r = ResolutionResult(level=CANDIDATO, reason=reason)
        assert r.work_id is None  # CANDIDATO può non avere ancora un work_id

    def test_candidato_con_work_id(self):
        r = ResolutionResult(
            level=CANDIDATO,
            reason=ReasonCode.AMBIGUOUS,
            work_id="arxiv:2307.15043",
            candidates=["arxiv:2307.15043", "doc:" + DOC_ID[:16]],
        )
        assert r.candidates == ["arxiv:2307.15043", "doc:" + DOC_ID[:16]]

    def test_esatto_senza_work_id_rifiutato(self):
        with pytest.raises(ValidationError, match="work_id"):
            make_result(work_id=None)

    def test_esatto_con_work_id_doc_rifiutato(self):
        with pytest.raises(ValidationError, match="doc:"):
            make_result(work_id=DOC_WORK)

    def test_non_risolto_con_work_id_rifiutato(self):
        with pytest.raises(ValidationError, match="NON_RISOLTO"):
            ResolutionResult(level=NON_RISOLTO, reason=ReasonCode.MISS, work_id="doi:10.1/x")

    def test_non_risolto_senza_work_id(self):
        r = ResolutionResult(level=NON_RISOLTO, reason=ReasonCode.ERROR_NET)
        assert r.work_id is None and r.reason in REASONS_RETRY

    def test_work_id_non_valido_rifiutato(self):
        for bad in ("ctx:abc", "ref:b12", "pdf:/tmp/x", "Doi:10.1/x", "doc:abc", "senza_schema"):
            with pytest.raises(ValidationError):
                make_result(work_id=bad)

    @pytest.mark.parametrize("rule", ["R-ID1", "R-ID2", "R-T", "R-0"])
    def test_rule_valida(self, rule):
        assert make_result(rule=rule).rule == rule

    @pytest.mark.parametrize("rule", ["r-id1", "R-", "R-id1", "ID1", "R_ID1", "R-ID1 ", ""])
    def test_rule_non_valida_rifiutata(self, rule):
        with pytest.raises(ValidationError):
            make_result(rule=rule)

    def test_carrier_count(self):
        assert make_result(carrier_count=0).carrier_count == 0
        assert make_result(carrier_count=7).carrier_count == 7
        with pytest.raises(ValidationError):
            make_result(carrier_count=-1)

    def test_candidates_con_work_id_non_valido_rifiutati(self):
        with pytest.raises(ValidationError):
            make_result(candidates=["arxiv:2307.15043", "ctx:abc"])

    def test_campo_in_piu_rifiutato(self):
        with pytest.raises(ValidationError, match="Extra"):
            make_result(confidence=0.9)
        d = make_result().to_dict()
        d["extra"] = 1
        with pytest.raises(ValidationError, match="Extra"):
            ResolutionResult.from_dict(d)

    def test_chiave_schema_rifiutata(self):
        # Non è un documento: nessuna versione nel dict.
        d = make_result().to_dict()
        d["schema"] = "resolution_result/1"
        with pytest.raises(ValidationError):
            ResolutionResult.from_dict(d)

    def test_level_e_reason_sconosciuti_rifiutati(self):
        d = make_result().to_dict()
        with pytest.raises(ValidationError):
            ResolutionResult.from_dict({**d, "level": "esatto"})
        with pytest.raises(ValidationError):
            ResolutionResult.from_dict({**d, "reason": "OK_ISBN"})

    def test_campo_ripetuto_in_json_rifiutato(self):
        with pytest.raises(ValueError, match="ripetuto"):
            ResolutionResult.from_json(
                '{"level": "NON_RISOLTO", "level": "NON_RISOLTO", "reason": "MISS"}'
            )

    def test_roundtrip_json_di_ogni_livello(self):
        for r in (
            make_result(rule="R-ID1", carrier_count=3),
            ResolutionResult(level=CANDIDATO, reason=ReasonCode.LOW_SIM, candidates=["doi:1/2"]),
            ResolutionResult(level=NON_RISOLTO, reason=ReasonCode.MISSING_FIELDS),
        ):
            again = ResolutionResult.from_json(r.to_json())
            assert again == r and again.to_json() == r.to_json()


# ============================================================================
# WorkRecord
# ============================================================================

class TestWorkRecord:
    def test_tipo_in_memoria_senza_versione(self):
        assert WorkRecord.IN_MEMORY is True
        assert issubclass(WorkRecord, Part)
        assert not issubclass(WorkRecord, contracts.Contract)
        assert "schema" not in make_work().to_dict()

    def test_esempio_minimo_e_default(self):
        w = make_work()
        assert (w.authors, w.doc_ids) == ([], [])
        assert w.year is None and w.first_public_date is None and w.venue is None
        assert w.abstract is None and w.ruleset is None and w.log_id is None
        assert w.bibtex_sha256 is None
        assert_text_roundtrip(WorkRecord, w.to_json() + "\n")

    def test_citable_vero_solo_per_esatto(self):
        assert make_work().citable is True
        assert make_doc_work(level=CANDIDATO).citable is False
        assert make_doc_work(level=NON_RISOLTO).citable is False

    def test_citable_coincide_con_la_chiave(self):
        # L'equivalenza citabile ⇔ ESATTO ⇔ bibtex_key, in entrambi i versi.
        esatta = make_work()
        assert esatta.citable and esatta.bibtex_key is not None
        for level in (CANDIDATO, NON_RISOLTO):
            w = make_doc_work(level=level)
            assert not w.citable and w.bibtex_key is None

    def test_citable_non_e_un_campo(self):
        w = make_work()
        assert "citable" not in w.to_dict()
        assert "citable" not in WorkRecord.model_fields
        with pytest.raises(ValidationError, match="Extra"):
            WorkRecord(**{**w.to_dict(), "citable": True})

    def test_esatto_senza_bibtex_key_rifiutato(self):
        with pytest.raises(ValidationError, match="bibtex_key"):
            make_work(bibtex_key=None)

    @pytest.mark.parametrize("level", [CANDIDATO, NON_RISOLTO])
    def test_non_esatto_con_bibtex_key_rifiutato(self, level):
        with pytest.raises(ValidationError, match="bibtex_key"):
            make_doc_work(level=level, bibtex_key="Zou_2023_Universal_a1b2c3")

    def test_doc_con_esatto_rifiutato(self):
        with pytest.raises(ValidationError, match="doc:"):
            make_doc_work(level=ESATTO, bibtex_key="Zou_2023_Universal_a1b2c3")

    def test_doc_non_in_corpus_rifiutato(self):
        with pytest.raises(ValidationError, match="doc:"):
            make_doc_work(in_corpus=False, doc_ids=[])

    @pytest.mark.parametrize("level", [CANDIDATO, NON_RISOLTO])
    def test_doc_non_esatto_in_corpus_accettato(self, level):
        w = make_doc_work(level=level)
        assert w.work_id == DOC_WORK and w.in_corpus and w.doc_ids == [DOC_ID]

    def test_in_corpus_senza_doc_ids_rifiutato(self):
        with pytest.raises(ValidationError, match="in_corpus"):
            make_work(in_corpus=True, doc_ids=[])

    def test_doc_ids_senza_in_corpus_rifiutato(self):
        with pytest.raises(ValidationError, match="in_corpus"):
            make_work(in_corpus=False, doc_ids=[DOC_ID])

    def test_esatta_in_corpus_con_piu_pdf(self):
        w = make_work(in_corpus=True, doc_ids=[DOC_ID, OTHER_DOC_ID])
        assert w.in_corpus and w.citable and len(w.doc_ids) == 2

    def test_esatta_fuori_corpus_accettata(self):
        # Una primaria ESATTA non presente nel corpus (regola a2).
        w = make_work(in_corpus=False, doc_ids=[])
        assert w.citable and not w.in_corpus

    def test_campi_obbligatori(self):
        base = make_work().to_dict()
        for name in ("work_id", "level", "in_corpus", "title"):
            d = dict(base)
            d.pop(name)
            with pytest.raises(ValidationError, match="Field required"):
                WorkRecord.from_dict(d)

    def test_work_id_non_valido_rifiutato(self):
        for bad in ("ctx:abc", "ref:b12", "pdf:/tmp/x", "doc:" + "a" * 15, "DOC:" + DOC_ID[:16]):
            with pytest.raises(ValidationError):
                make_work(work_id=bad)

    def test_bibtex_key_non_valida_rifiutata(self):
        for bad in ("a b", "a;b", "a,b", "[a]", "", "k" * 129):
            with pytest.raises(ValidationError):
                make_work(bibtex_key=bad)
        assert make_work(bibtex_key="k" * 128).bibtex_key == "k" * 128

    def test_bibtex_sha256(self):
        assert make_work(bibtex_sha256=SHA).bibtex_sha256 == SHA
        for bad in (SHA.upper(), SHA[:-1], SHA + "0", "xyz"):
            with pytest.raises(ValidationError):
                make_work(bibtex_sha256=bad)

    def test_doc_ids_non_validi_rifiutati(self):
        for bad in (DOC_ID.upper(), DOC_ID[:-1], "abc"):
            with pytest.raises(ValidationError):
                make_work(in_corpus=True, doc_ids=[bad])

    def test_data_in_iso(self):
        w = make_work(first_public_date="2023-07-27")
        assert w.to_dict()["first_public_date"] == "2023-07-27"
        assert WorkRecord.from_json(w.to_json()).first_public_date == w.first_public_date
        for bad in ("2023-02-30", "27/07/2023", "2023-13-01"):
            with pytest.raises(ValidationError):
                make_work(first_public_date=bad)

    def test_unicode_letterale_nel_json(self):
        w = make_work(authors=["José Müller"], title="Più sicuro")
        text = w.to_json()
        assert "José Müller" in text and "\\u" not in text
        assert WorkRecord.from_json(text) == w

    def test_campo_in_piu_rifiutato(self):
        with pytest.raises(ValidationError, match="Extra"):
            make_work(doi="10.1234/abc")
        d = make_work().to_dict()
        d["schema"] = "work/1"
        with pytest.raises(ValidationError, match="Extra"):
            WorkRecord.from_dict(d)

    def test_campo_ripetuto_in_json_rifiutato(self):
        text = make_work().to_json()
        assert text.endswith("}")
        with pytest.raises(ValueError, match="ripetuto"):
            WorkRecord.from_json(text[:-1] + ', "title": "altro"}')

    def test_nan_rifiutato_nella_lettura(self):
        text = make_work().to_json()[:-1] + ', "year": NaN}'
        with pytest.raises(ValueError):
            WorkRecord.from_json(text)


# ============================================================================
# Protocol
# ============================================================================

class _Complete:
    """Classe con i metodi (non l'implementazione) del catalogo: basta per ``isinstance``."""

    def get_work(self, work_id): ...
    def resolve_alias(self, alias): ...
    def work_for_doc(self, doc_id): ...
    def work_for_key(self, key): ...


class _NoWorkForKey:
    def get_work(self, work_id): ...
    def resolve_alias(self, alias): ...
    def work_for_doc(self, doc_id): ...


def _params(protocol, method):
    sig = inspect.signature(getattr(protocol, method))
    return [(n, p.kind, p.default) for n, p in sig.parameters.items() if n != "self"]


class TestProtocol:
    CATALOG_PARAMS = {
        "get_work": ["work_id"],
        "resolve_alias": ["alias"],
        "work_for_doc": ["doc_id"],
        "work_for_key": ["key"],
    }

    def test_catalog_metodi_e_parametri(self):
        methods = {
            n for n, v in vars(CatalogService).items() if callable(v) and not n.startswith("_")
        }
        assert methods == set(self.CATALOG_PARAMS)
        for name, expected in self.CATALOG_PARAMS.items():
            assert [n for n, _, _ in _params(CatalogService, name)] == expected

    def test_catalog_runtime_checkable(self):
        assert isinstance(_Complete(), CatalogService)
        # Basta un metodo mancante (qui work_for_key, gli altri ci sono) perché isinstance
        # fallisca: il controllo a runtime vede tutti i metodi del Protocol.
        assert not isinstance(_NoWorkForKey(), CatalogService)
        assert not isinstance(object(), CatalogService)

    def test_resolver_un_solo_metodo_solo_per_nome(self):
        methods = {
            n for n, v in vars(ResolverService).items() if callable(v) and not n.startswith("_")
        }
        assert methods == {"resolve"}
        params = _params(ResolverService, "resolve")
        assert [n for n, _, _ in params] == [
            "raw", "title", "authors", "year", "doi", "arxiv_id",
        ]  # fmt: skip
        assert all(kind is inspect.Parameter.KEYWORD_ONLY for _, kind, _ in params)
        assert {n: d for n, _, d in params} == {
            "raw": None, "title": None, "authors": (), "year": None, "doi": None,
            "arxiv_id": None,
        }  # fmt: skip

    def test_resolver_runtime_checkable(self):
        class Ok:
            def resolve(self, *, raw=None): ...

        assert isinstance(Ok(), ResolverService)
        assert not isinstance(object(), ResolverService)

    def test_ritorno_del_resolver_e_un_resolution_result(self):
        hints = inspect.get_annotations(ResolverService.resolve)
        assert hints["return"] == "ResolutionResult"
        assert inspect.get_annotations(CatalogService.get_work)["return"] == "Optional[WorkRecord]"


# ============================================================================
# Esportazione
# ============================================================================

class TestEsportazione:
    NAMES = {
        "ReasonCode", "REASONS_OK", "REASONS_RETRY", "ResolutionResult", "WorkRecord",
        "CatalogService", "CorpusRelease", "ResolverService",
    }  # fmt: skip

    def test_all_del_tema(self):
        from paperhunter.contracts import identity

        assert set(identity.__all__) == self.NAMES
        assert len(identity.__all__) == len(set(identity.__all__))

    def test_stessi_oggetti_in_models_e_nel_package(self):
        import paperhunter.models as models

        for name in self.NAMES:
            assert getattr(models, name) is getattr(contracts, name), name
            assert name in contracts.__all__

    def test_scoperta_dei_tipi_in_memoria(self):
        from paperhunter.contracts import registry

        mem = {m.__name__ for m in registry.in_memory()}
        assert {"ResolutionResult", "WorkRecord"} <= mem
        docs = {m.__name__ for m in registry.documents()}
        assert not ({"ResolutionResult", "WorkRecord"} & docs)

    def test_modelli_completi(self):
        assert ResolutionResult.__pydantic_complete__ and WorkRecord.__pydantic_complete__


# ============================================================================
# Fixture scritte a mano
# ============================================================================

class TestFixture:
    def test_ci_sono_esattamente_le_fixture_del_tema(self):
        names = sorted(p.name for p in fixture_paths("identity"))
        assert names == ["ResolutionResult.json", "WorkRecord.json", "corpus_release-1.json"]

    @pytest.mark.parametrize("path", fixture_paths("identity"), ids=lambda p: p.name)
    def test_roundtrip_byte_per_byte(self, path):
        model = fixture_class(path)
        name = getattr(model, "SCHEMA", path.stem).replace("/", "-")
        assert model is not None and name == path.stem
        assert_fixture_roundtrip(path)

    @pytest.mark.parametrize("path", fixture_paths("identity"), ids=lambda p: p.name)
    def test_fixture_completa(self, path):
        # Fixture completa: ogni campo facoltativo compare valorizzato, così il round-trip
        # prova anche i facoltativi.
        model = fixture_class(path)
        d = model.from_json(path.read_text(encoding="utf-8")).to_dict()
        assert set(json.loads(path.read_text(encoding="utf-8"))) == set(d)
        empty = [k for k, v in d.items() if v is None or v == [] or v == ""]
        assert empty == []

    def test_fixture_resolution_result_valori_attesi(self):
        path = fixture_paths("identity")[0]
        r = ResolutionResult.from_json(path.read_text(encoding="utf-8"))
        assert r.level == CANDIDATO and r.reason is ReasonCode.AMBIGUOUS
        assert r.rule == "R-T" and r.carrier_count == 2 and len(r.candidates) == 2

    def test_fixture_work_record_valori_attesi(self):
        path = next(p for p in fixture_paths("identity") if p.name == "WorkRecord.json")
        w = WorkRecord.from_json(path.read_text(encoding="utf-8"))
        assert w.citable and w.in_corpus and w.first_public_date.isoformat() == "2023-07-27"
        assert "José Müller" in w.authors

    def test_il_roundtrip_vede_un_cambio_della_forma(self):
        # Prova di mutazione: se la forma serializzata cambia, il round-trip diventa rosso.
        path = next(p for p in fixture_paths("identity") if p.name == "WorkRecord.json")
        text = path.read_text(encoding="utf-8")
        assert_text_roundtrip(WorkRecord, text)
        obj = json.loads(text)
        variants = {
            "chiavi non ordinate": json.dumps(obj, ensure_ascii=False, sort_keys=False),
            "ascii escapato": json.dumps(obj, sort_keys=True),
            "indentato": json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=1),
            "separatori compatti": json.dumps(
                obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ),
        }
        for label, variant in variants.items():
            if variant == text.rstrip("\n"):
                continue  # la variante coincide con la forma canonica: nessuna mutazione
            with pytest.raises(AssertionError):
                assert_text_roundtrip(WorkRecord, variant + "\n")
        # senza a capo finale o con due a capo il confronto fallisce
        for bad in (text.rstrip("\n"), text + "\n"):
            with pytest.raises(AssertionError):
                assert_text_roundtrip(WorkRecord, bad)
        assert any(
            v != text.rstrip("\n") for v in variants.values()
        ), "almeno una variante deve differire"

    def test_il_roundtrip_vede_un_valore_cambiato_dal_tipo(self):
        # Se la classe riscrivesse un campo (es. data in altro formato), la fixture non tornerebbe.
        path = next(p for p in fixture_paths("identity") if p.name == "WorkRecord.json")
        text = path.read_text(encoding="utf-8").replace("2023-07-27", "2023-07-27T00:00:00")
        with pytest.raises((AssertionError, ValueError)):
            assert_text_roundtrip(WorkRecord, text)

    def test_fixture_in_posizione_attesa(self):
        from tests.contracts_support import FIXTURES_ROOT, expected_fixture

        for model in (ResolutionResult, WorkRecord):
            path = expected_fixture(model)
            assert path.parent == FIXTURES_ROOT / "identity"
            assert Path(path).is_file()
