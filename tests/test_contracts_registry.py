"""Registro degli schemi dei contratti (``paperhunter.contracts.registry``).

- ``check_registry`` su modelli sintetici, registro in memoria e schemi in ``tmp_path``: ogni
  controllo (a)-(g) ha un caso che lo fa scattare e uno pulito;
- registro vero: controlli strutturali sempre, (a) e (c) saltati con motivo solo se la pydantic
  installata ha un major.minor diverso dal generatore registrato;
- copertura delle fixture scritte a mano e ``SUPERSEDED``;
- il comando ``python -m paperhunter.contracts`` (``main``) su una copia in ``tmp_path``: uscite
  0, 1, 2 e 3. Nessuna scrittura nella repo.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import ClassVar, Literal, Optional

import pytest
from pydantic import Field

import paperhunter.contracts as contracts
from paperhunter.contracts import Contract, Part, registry
from paperhunter.contracts.registry import (
    SCHEMAS_DIR,
    canonical_schema,
    canonical_sha,
    check_registry,
    documents,
    export_text,
    exported_models,
    generator_mismatch,
    in_memory,
    installed_generator,
    load_registry,
    main,
    schema_filename,
)
from tests.contracts_support import (
    FIXTURES_ROOT,
    assert_fixture_roundtrip,
    fixture_class,
    fixture_coverage_problems,
    fixture_paths,
)

# Versione registrata non più corrente → classe che la legge, o None = rifiutata con
# ContractVersionError dalla classe corrente. Vuoto: di ogni documento ne è registrata una sola.
SUPERSEDED: dict[str, Optional[type]] = {}


# ============================================================================
# Modelli sintetici
# ============================================================================

class PartX(Part):
    value: int = Field(..., description="valore")


class PartY(Part):
    title: str = Field(..., description="campo di nome title")


class Orphan(Part):
    note: str


class DocA(Contract):
    SCHEMA: ClassVar[str] = "test_a/1"
    schema_version: Literal["test_a/1"] = Field("test_a/1", alias="schema")
    title: str = Field(..., description="titolo")
    x: Optional[PartX] = None


class DocAField(Contract):
    """Mutazione di ``DocA``: un campo facoltativo in più con la stessa versione."""
    SCHEMA: ClassVar[str] = "test_a/1"
    schema_version: Literal["test_a/1"] = Field("test_a/1", alias="schema")
    title: str = Field(..., description="titolo")
    x: Optional[PartX] = None
    extra_note: Optional[str] = None


class DocADescription(Contract):
    """``DocA`` con una sola descrizione diversa."""
    SCHEMA: ClassVar[str] = "test_a/1"
    schema_version: Literal["test_a/1"] = Field("test_a/1", alias="schema")
    title: str = Field(..., description="titolo del documento, descrizione nuova")
    x: Optional[PartX] = None


class DocA2(Contract):
    """``DocA`` con la versione aumentata e un campo in più."""
    SCHEMA: ClassVar[str] = "test_a/2"
    schema_version: Literal["test_a/2"] = Field("test_a/2", alias="schema")
    title: str = Field(..., description="titolo")
    x: Optional[PartX] = None
    extra_note: Optional[str] = None


class MemB(Part):
    IN_MEMORY: ClassVar[bool] = True
    y: PartY
    items: list[Orphan] = Field(default_factory=list)


class MemBNoOrphan(Part):
    IN_MEMORY: ClassVar[bool] = True
    y: PartY


def _order_models(reverse: bool) -> tuple[type, type]:
    """Una parte e un documento con gli stessi campi obbligatori; con ``reverse`` dichiarati in
    ordine inverso, alla radice e nella parte. I nomi delle classi sono gli stessi, quindi anche
    le chiavi dei ``$defs``: cambia solo l'ordine dei campi."""
    if not reverse:
        class Inner(Part):
            x: int
            y: str

        class DocOrder(Contract):
            SCHEMA: ClassVar[str] = "test_order/1"
            schema_version: Literal["test_order/1"] = Field("test_order/1", alias="schema")
            a: int
            b: str
            inner: Inner
    else:
        class Inner(Part):  # type: ignore[no-redef]
            y: str
            x: int

        class DocOrder(Contract):  # type: ignore[no-redef]
            SCHEMA: ClassVar[str] = "test_order/1"
            schema_version: Literal["test_order/1"] = Field("test_order/1", alias="schema")
            inner: Inner
            b: str
            a: int
    return Inner, DocOrder


SYNTHETIC = (PartX, PartY, Orphan, DocA, DocAField, DocADescription, DocA2, MemB, MemBNoOrphan)


def _registry_for(models, generator=None) -> dict:
    reg = {"contracts": {}, "generator": {"pydantic": generator or installed_generator()}}
    for m in documents(models):
        name = m.SCHEMA.split("/")[0]
        reg["contracts"].setdefault(name, {})[m.SCHEMA] = canonical_sha(m)
    return reg


def _write_schemas(folder: Path, models, registry_dict: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for m in documents(models):
        (folder / schema_filename(m.SCHEMA)).write_text(export_text(m), encoding="utf-8")
    (folder / "REGISTRY.json").write_text(registry.registry_text(registry_dict), encoding="utf-8")


def _letters(problems: list[str]) -> set[str]:
    return {p[:3] for p in problems}


# ============================================================================
# Schema canonico
# ============================================================================

def test_canonical_schema_drops_annotations_but_keeps_field_names():
    canon = canonical_schema(DocA)
    text = json.dumps(canon)
    assert '"description"' not in text
    # il campo `title` resta, come nome di proprietà, in DocA e nei $defs (PartY tramite MemB)
    assert "title" in canon["properties"]
    assert "title" in canonical_schema(MemB)["$defs"]["PartY"]["properties"]
    assert "title" not in canon["properties"]["title"]  # la parola chiave title tolta
    full = DocA.model_json_schema(by_alias=True, mode="validation")
    assert "title" in full and "description" in full["properties"]["title"]  # controllo
    assert "schema" in canon["required"]


def test_canonical_sha_ignores_descriptions_but_not_fields():
    assert canonical_sha(DocADescription) == canonical_sha(DocA)
    assert export_text(DocADescription) != export_text(DocA)
    assert canonical_sha(DocAField) != canonical_sha(DocA)


def test_canonical_sha_does_not_depend_on_field_order():
    inner_xy, doc_xy = _order_models(reverse=False)
    inner_yx, doc_yx = _order_models(reverse=True)
    # stessi campi obbligatori in ordine diverso, alla radice e nei $defs: stesso sha
    assert canonical_sha(inner_yx) == canonical_sha(inner_xy)
    assert canonical_sha(doc_yx) == canonical_sha(doc_xy)
    canon = canonical_schema(doc_yx)
    assert canon["required"] == ["a", "b", "inner", "schema"]
    assert canon["$defs"]["Inner"]["required"] == ["x", "y"]
    # controllo: pydantic elenca i required nell'ordine dei campi, quindi senza ordinamento gli
    # sha sarebbero diversi
    raw_xy = doc_xy.model_json_schema(by_alias=True, mode="validation")
    raw_yx = doc_yx.model_json_schema(by_alias=True, mode="validation")
    assert raw_xy["required"] != raw_yx["required"]
    assert raw_xy["$defs"]["Inner"]["required"] != raw_yx["$defs"]["Inner"]["required"]
    # un campo obbligatorio diverso cambia comunque lo sha
    assert canonical_sha(inner_xy) != canonical_sha(PartX)


def test_export_text_format():
    text = export_text(DocA)
    assert text.endswith("}\n")
    data = json.loads(text)
    assert data["$id"] == "paperhunter:test_a/1"
    assert data["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert text == json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


# ============================================================================
# check_registry su modelli sintetici
# ============================================================================

BASE_MODELS = [PartX, PartY, Orphan, DocA, MemB]


def test_clean_registry_has_no_problems(tmp_path):
    reg = _registry_for(BASE_MODELS)
    _write_schemas(tmp_path, BASE_MODELS, reg)
    assert check_registry(BASE_MODELS, reg, tmp_path) == []


def test_a_field_added_without_version(tmp_path):
    reg = _registry_for(BASE_MODELS)
    _write_schemas(tmp_path, BASE_MODELS, reg)
    models = [PartX, PartY, Orphan, DocAField, MemB]
    problems = check_registry(models, reg, tmp_path)
    assert "(a)" in _letters(problems)
    assert any("schema cambiato senza aumentare la versione" in p for p in problems)
    # (a) dipende dal generatore: saltato con generator_checks=False
    assert check_registry(models, reg, tmp_path, generator_checks=False) == []


def test_b_new_version_not_registered(tmp_path):
    reg = _registry_for(BASE_MODELS)
    _write_schemas(tmp_path, BASE_MODELS, reg)
    problems = check_registry([PartX, PartY, Orphan, DocA2, MemB], reg, tmp_path)
    assert _letters(problems) == {"(b)"}
    assert check_registry(
        [PartX, PartY, Orphan, DocA2, MemB], reg, tmp_path, generator_checks=False
    ) != []


def test_description_only_change_keeps_sha_and_only_needs_rewrite(tmp_path):
    reg = _registry_for(BASE_MODELS)
    _write_schemas(tmp_path, BASE_MODELS, reg)
    problems = check_registry([PartX, PartY, Orphan, DocADescription, MemB], reg, tmp_path)
    assert "(a)" not in _letters(problems)
    assert _letters(problems) == {"(c)"}  # solo il file da rigenerare (--write lo riscrive)


def test_c_exported_file_differs(tmp_path):
    reg = _registry_for(BASE_MODELS)
    _write_schemas(tmp_path, BASE_MODELS, reg)
    path = tmp_path / schema_filename("test_a/1")
    path.write_text(path.read_text(encoding="utf-8").replace("titolo", "TITOLO"), "utf-8")
    problems = check_registry(BASE_MODELS, reg, tmp_path)
    assert _letters(problems) == {"(c)"}
    assert check_registry(BASE_MODELS, reg, tmp_path, generator_checks=False) == []


def test_d_registered_file_missing(tmp_path):
    reg = _registry_for(BASE_MODELS)
    reg["contracts"]["test_a"]["test_a/0"] = "0" * 64
    _write_schemas(tmp_path, BASE_MODELS, reg)
    problems = check_registry(BASE_MODELS, reg, tmp_path, generator_checks=False)
    assert problems == ["(d) test_a/0: manca il file test_a-0.schema.json"]
    (tmp_path / "test_a-0.schema.json").write_text("{}\n", encoding="utf-8")
    assert check_registry(BASE_MODELS, reg, tmp_path) == []
    (tmp_path / schema_filename("test_a/1")).unlink()
    assert _letters(check_registry(BASE_MODELS, reg, tmp_path)) == {"(d)"}


def test_f_document_without_entry(tmp_path):
    reg = _registry_for([])
    _write_schemas(tmp_path, [], reg)
    problems = check_registry(BASE_MODELS, reg, tmp_path, generator_checks=False)
    assert problems == ["(f) test_a/1 (DocA): documento senza voce nel registro"]


def test_g_unreachable_model_and_reachable_through_in_memory(tmp_path):
    reg = _registry_for(BASE_MODELS)
    _write_schemas(tmp_path, BASE_MODELS, reg)
    models = [PartX, PartY, Orphan, DocA, MemBNoOrphan]
    problems = check_registry(models, reg, tmp_path)
    assert problems and all(p.startswith("(g) Orphan") for p in problems)
    # lo stesso Orphan raggiungibile da un tipo in memoria (MemB.items) non è un problema
    assert check_registry(BASE_MODELS, reg, tmp_path) == []
    # PartX è raggiungibile solo dal documento: senza DocA scatta (g)
    no_doc = [PartX, PartY, Orphan, MemB]
    assert any(p.startswith("(g) PartX") for p in check_registry(no_doc, _registry_for([]),
                                                                  tmp_path))


def test_base_models_are_exempt_from_g(tmp_path):
    reg = _registry_for([])
    _write_schemas(tmp_path, [], reg)
    assert check_registry([contracts.Span, Part, Contract], reg, tmp_path) == []


def test_malformed_registry_is_reported(tmp_path):
    for bad in ({"contracts": {}}, {"contracts": [], "generator": {"pydantic": "2.12"}},
                {"contracts": {"test_a": {"other/1": "0" * 64}},
                 "generator": {"pydantic": "2.12"}},
                {"contracts": {}, "generator": {"pydantic": 2.12}}):
        problems = check_registry(BASE_MODELS, bad, tmp_path)
        assert problems and all(p.startswith("(registro)") for p in problems)


def test_generator_mismatch():
    assert generator_mismatch({"contracts": {}, "generator": {"pydantic": installed_generator()}}) \
        is None
    msg = generator_mismatch({"contracts": {}, "generator": {"pydantic": "1.0"}})
    assert msg is not None and "1.0" in msg and installed_generator() in msg
    assert "--rebase-generator" in msg
    assert generator_mismatch({"contracts": {}}) is not None


def test_discovery_sees_only_exported_models():
    exported = exported_models()
    names = set(contracts.__all__)
    assert all(m.__name__ in names for m in exported)
    assert Part not in exported and Contract not in exported
    for m in SYNTHETIC:
        assert m not in exported and m not in documents() and m not in in_memory()
    # controllo: dai modelli sintetici la scoperta li trova
    assert documents(SYNTHETIC) == [DocA, DocAField, DocADescription, DocA2]
    assert in_memory(SYNTHETIC) == [MemB, MemBNoOrphan]


# ============================================================================
# Registro vero
# ============================================================================

def test_real_registry_structural_checks():
    reg = load_registry(SCHEMAS_DIR)
    assert check_registry(exported_models(), reg, SCHEMAS_DIR, generator_checks=False) == []


def test_real_registry_snapshot():
    reg = load_registry(SCHEMAS_DIR)
    mismatch = generator_mismatch(reg)
    if mismatch is not None:
        pytest.skip(mismatch)
    assert check_registry(exported_models(), reg, SCHEMAS_DIR) == []


def test_real_registry_text_is_canonical():
    text = (SCHEMAS_DIR / "REGISTRY.json").read_text(encoding="utf-8")
    assert text == registry.registry_text(json.loads(text))


# ============================================================================
# Fixture scritte a mano
# ============================================================================

def test_real_fixture_coverage_and_superseded():
    reg = load_registry(SCHEMAS_DIR)
    tags = [t for entry in reg["contracts"].values() for t in entry]
    assert fixture_coverage_problems(
        FIXTURES_ROOT, documents(), in_memory(), tags, SUPERSEDED
    ) == []


def test_real_fixtures_roundtrip_byte_for_byte():
    for path in fixture_paths():
        model = fixture_class(path, superseded=SUPERSEDED)
        if model is None:  # versione dichiarata rifiutata
            current = next(m for m in documents()
                           if m.SCHEMA.split("/")[0] == path.name.rsplit("-", 1)[0])
            with pytest.raises(contracts.ContractVersionError):
                current.from_json(path.read_bytes().decode("utf-8"))
        else:
            assert_fixture_roundtrip(path, model)


def test_fixture_coverage_on_synthetic_tree(tmp_path):
    docs, mems = [DocA], [MemB]
    theme = DocA.__module__.rsplit(".", 1)[-1]
    folder = tmp_path / theme
    folder.mkdir()
    problems = fixture_coverage_problems(tmp_path, docs, mems, ["test_a/1"], {})
    assert len(problems) == 2 and all(p.startswith("manca la fixture") for p in problems)

    doc_line = DocA(title="t", x=PartX(value=1)).to_json() + "\n"
    (folder / "test_a-1.json").write_text(doc_line, encoding="utf-8")
    mem_line = MemB(y=PartY(title="y")).to_json() + "\n"
    (folder / "MemB.json").write_text(mem_line, encoding="utf-8")
    assert fixture_coverage_problems(tmp_path, docs, mems, ["test_a/1"], {}) == []

    # versione vecchia registrata: deve stare in SUPERSEDED e avere la sua fixture
    problems = fixture_coverage_problems(tmp_path, docs, mems, ["test_a/0", "test_a/1"], {})
    assert any("assente da SUPERSEDED" in p for p in problems)
    assert any("senza fixture" in p for p in problems)
    (folder / "test_a-0.json").write_text('{"schema": "test_a/0", "title": "t"}\n', "utf-8")
    assert fixture_coverage_problems(
        tmp_path, docs, mems, ["test_a/0", "test_a/1"], {"test_a/0": None}
    ) == []
    # la versione vecchia è rifiutata dalla classe corrente
    with pytest.raises(contracts.ContractVersionError):
        DocA.from_json('{"schema": "test_a/0", "title": "t"}')

    # fixture estranee
    (folder / "Unknown.json").write_text("{}\n", encoding="utf-8")
    (folder / "test_z-1.json").write_text("{}\n", encoding="utf-8")
    problems = fixture_coverage_problems(
        tmp_path, docs, mems, ["test_a/0", "test_a/1"], {"test_a/0": None}
    )
    assert len(problems) == 2

    # round-trip con la classe ricavata dal nome del file
    assert fixture_class(folder / "test_a-1.json", docs=docs, mems=mems) is DocA
    assert fixture_class(folder / "MemB.json", docs=docs, mems=mems) is MemB
    assert fixture_class(folder / "test_a-0.json", docs=docs, mems=mems,
                         superseded={"test_a/0": None}) is None
    with pytest.raises(LookupError):
        fixture_class(folder / "Unknown.json", docs=docs, mems=mems)
    assert_fixture_roundtrip(folder / "test_a-1.json", DocA)
    assert_fixture_roundtrip(folder / "MemB.json", MemB)


# ============================================================================
# Comando, su una copia in tmp_path
# ============================================================================

@pytest.fixture
def schemas_copy(tmp_path) -> Path:
    dst = tmp_path / "schemas"
    shutil.copytree(SCHEMAS_DIR, dst)
    return dst


def _tree(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir())}


def test_command_check_on_real_copy_is_zero(schemas_copy, capsys):
    before = _tree(schemas_copy)
    assert main(["--check"], schemas_dir=schemas_copy) == 0
    assert main([], schemas_dir=schemas_copy) == 0
    assert _tree(schemas_copy) == before


def test_command_write_then_check(schemas_copy, capsys):
    models = BASE_MODELS
    assert main(["--check"], schemas_dir=schemas_copy, models=models) == 1  # (f)
    assert "(f)" in capsys.readouterr().err
    assert main(["--write"], schemas_dir=schemas_copy, models=models) == 0
    reg = load_registry(schemas_copy)
    assert reg["contracts"]["test_a"] == {"test_a/1": canonical_sha(DocA)}
    assert (schemas_copy / "test_a-1.schema.json").read_text("utf-8") == export_text(DocA)
    assert main(["--check"], schemas_dir=schemas_copy, models=models) == 0

    # campo aggiunto senza versione: --write rifiuta con 2 e non scrive niente
    before = _tree(schemas_copy)
    changed = [PartX, PartY, Orphan, DocAField, MemB]
    assert main(["--write"], schemas_dir=schemas_copy, models=changed) == 2
    assert "aumentare schema_version di DocAField" in capsys.readouterr().err
    assert _tree(schemas_copy) == before
    assert main(["--check"], schemas_dir=schemas_copy, models=changed) == 1

    # solo descrizione: --write riscrive il file e lascia lo sha
    described = [PartX, PartY, Orphan, DocADescription, MemB]
    assert main(["--check"], schemas_dir=schemas_copy, models=described) == 1  # (c)
    assert main(["--write"], schemas_dir=schemas_copy, models=described) == 0
    assert load_registry(schemas_copy)["contracts"]["test_a"] == {"test_a/1": canonical_sha(DocA)}
    assert (schemas_copy / "test_a-1.schema.json").read_text("utf-8") == export_text(
        DocADescription
    )

    # versione nuova: voce e file aggiunti, i vecchi restano
    bumped = [PartX, PartY, Orphan, DocA2, MemB]
    assert main(["--write"], schemas_dir=schemas_copy, models=bumped) == 0
    reg = load_registry(schemas_copy)
    assert set(reg["contracts"]["test_a"]) == {"test_a/1", "test_a/2"}
    assert reg["contracts"]["test_a"]["test_a/1"] == canonical_sha(DocA)
    assert (schemas_copy / "test_a-1.schema.json").is_file()
    assert (schemas_copy / "test_a-2.schema.json").is_file()
    assert main(["--check"], schemas_dir=schemas_copy, models=bumped) == 0


def _set_generator(folder: Path, value: str) -> None:
    reg = load_registry(folder)
    reg["generator"] = {"pydantic": value}
    (folder / "REGISTRY.json").write_text(registry.registry_text(reg), encoding="utf-8")


def test_command_generator_mismatch(schemas_copy, capsys):
    models = BASE_MODELS
    assert main(["--write"], schemas_dir=schemas_copy, models=models) == 0
    _set_generator(schemas_copy, "1.0")
    assert main(["--check"], schemas_dir=schemas_copy, models=models) == 3
    assert "--rebase-generator" in capsys.readouterr().err
    before = _tree(schemas_copy)
    assert main(["--write"], schemas_dir=schemas_copy, models=models) == 3
    assert _tree(schemas_copy) == before

    # generatore diverso e problema strutturale: --check 1, --rebase-generator rifiuta con 1
    with_new_doc = [PartX, PartY, Orphan, DocA2, MemB]  # (b)
    assert main(["--check"], schemas_dir=schemas_copy, models=with_new_doc) == 1
    assert main(["--rebase-generator"], schemas_dir=schemas_copy, models=with_new_doc) == 1
    assert _tree(schemas_copy) == before

    # rebase: sha ricalcolati, generatore aggiornato, poi --check 0
    assert main(["--rebase-generator"], schemas_dir=schemas_copy, models=models) == 0
    assert load_registry(schemas_copy)["generator"] == {"pydantic": installed_generator()}
    assert main(["--check"], schemas_dir=schemas_copy, models=models) == 0


def test_command_rebase_refused_when_generator_is_already_installed(schemas_copy, capsys):
    # registro vero, generatore uguale a quello installato: uscita 2, nessuna scrittura
    before = _tree(schemas_copy)
    assert main(["--rebase-generator"], schemas_dir=schemas_copy) == 2
    assert "già pydantic" in capsys.readouterr().err
    assert _tree(schemas_copy) == before

    # schema cambiato con la stessa versione: il rebase non deve registrare il nuovo sha
    models = BASE_MODELS
    assert main(["--write"], schemas_dir=schemas_copy, models=models) == 0
    changed = [PartX, PartY, Orphan, DocAField, MemB]
    before = _tree(schemas_copy)
    assert main(["--rebase-generator"], schemas_dir=schemas_copy, models=changed) == 2
    assert _tree(schemas_copy) == before
    assert load_registry(schemas_copy)["contracts"]["test_a"] == {"test_a/1": canonical_sha(DocA)}
    assert main(["--check"], schemas_dir=schemas_copy, models=changed) == 1  # (a) resta


def test_command_unreadable_registry(tmp_path, capsys):
    assert main(["--check"], schemas_dir=tmp_path) == 1
    (tmp_path / "REGISTRY.json").write_text('{"contracts": {}, "contracts": {}}', "utf-8")
    assert main(["--check"], schemas_dir=tmp_path) == 1
    assert "campo ripetuto" in capsys.readouterr().err


def test_command_options_are_exclusive(schemas_copy):
    with pytest.raises(SystemExit) as exc:
        main(["--check", "--write"], schemas_dir=schemas_copy)
    assert exc.value.code == 2
