"""Layout del package dei contratti.

- import (AST): ``_base`` solo libreria standard e pydantic; i temi in più solo
  ``paperhunter.contracts._base``; nessun modulo dei contratti importa il resto di
  ``paperhunter``; ``registry.py`` importa il package solo dentro le funzioni; dentro
  ``paperhunter/`` solo ``models.py`` importa ``paperhunter.contracts``;
- riesportazione: ogni nome di ``contracts.__all__`` è lo stesso oggetto in
  ``paperhunter.models``, e nessuno di quei nomi è definito in ``models.py`` (una definizione
  locale oscurerebbe il contratto riesportato);
- nessun nome ripetuto tra i moduli; ogni modello esportato è completo (riferimenti in avanti
  risolti).

I controlli AST e di ombra si provano anche su sorgenti sintetici che li violano.
"""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path
from typing import Optional

import pytest
from pydantic import BaseModel

import paperhunter.contracts as contracts
import paperhunter.models as models
from paperhunter.contracts import Part

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "paperhunter"
CONTRACTS = PKG / "contracts"
THEMES = ("identity", "text", "structure", "writing", "runs")
STDLIB = set(sys.stdlib_module_names) | {"__future__"}


# ============================================================================
# Aiuti AST
# ============================================================================

def _imports(source: str, module: str, is_package: bool = False) -> list[tuple[str, bool]]:
    """(modulo importato assoluto, al livello del modulo?) per ogni import del sorgente.

    ``from pkg import nome`` produce ``pkg.nome`` (può essere un sottomodulo) e ``pkg``.
    """
    tree = ast.parse(source)
    package = module if is_package else module.rpartition(".")[0]
    top = {id(n) for n in tree.body}
    for node in tree.body:  # anche dentro if/try al livello del modulo
        if isinstance(node, (ast.If, ast.Try)):
            top |= {id(n) for n in ast.walk(node)}
    out: list[tuple[str, bool]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [(a.name, id(node) in top) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - (node.level - 1)]
                mod = ".".join(base + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            names = [a.name for a in node.names if a.name != "*"]
            if names:
                out += [(f"{mod}.{n}", id(node) in top) for n in names]
            else:
                out.append((mod, id(node) in top))
    return out


def _allowed(mod: str, extra: tuple[str, ...]) -> bool:
    root = mod.split(".")[0]
    if root in STDLIB or root == "pydantic":
        return True
    return any(mod == e or mod.startswith(e + ".") for e in extra)


def import_violations(source: str, module: str, extra: tuple[str, ...] = ()) -> list[str]:
    """Import fuori da libreria standard, pydantic e i moduli ``extra``."""
    return [m for m, _ in _imports(source, module) if not _allowed(m, extra)]


def imports_contracts(source: str, module: str, is_package: bool = False) -> bool:
    return any(
        m == "paperhunter.contracts" or m.startswith("paperhunter.contracts.")
        for m, _ in _imports(source, module, is_package)
    )


def bound_names(source: str) -> set[str]:
    """Nomi legati al livello del modulo (classi, funzioni, assegnazioni, import nominati)."""
    tree = ast.parse(source)
    names: set[str] = set()

    def targets(t: ast.AST) -> None:
        if isinstance(t, ast.Name):
            names.add(t.id)
        elif isinstance(t, (ast.Tuple, ast.List)):
            for e in t.elts:
                targets(e)

    def visit(body: list[ast.stmt]) -> None:
        for node in body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                names.add(node.name)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    targets(t)
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                targets(node.target)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for a in node.names:
                    if a.name != "*":
                        names.add((a.asname or a.name).split(".")[0])
            elif isinstance(node, (ast.If, ast.Try, ast.With, ast.For, ast.While)):
                for field in ("body", "orelse", "finalbody"):
                    visit(getattr(node, field, []) or [])
                for h in getattr(node, "handlers", []) or []:
                    visit(h.body)

    visit(tree.body)
    return names


def has_reexport(source: str) -> bool:
    """``from paperhunter.contracts import *`` al livello del modulo."""
    return any(
        isinstance(n, ast.ImportFrom)
        and n.module == "paperhunter.contracts"
        and n.level == 0
        and [a.name for a in n.names] == ["*"]
        for n in ast.parse(source).body
    )


def _module_name(path: Path) -> str:
    rel = path.relative_to(ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# ============================================================================
# Import
# ============================================================================

def test_base_imports_only_stdlib_and_pydantic():
    assert import_violations(_read(CONTRACTS / "_base.py"), "paperhunter.contracts._base") == []
    # controllo su un sorgente che viola la regola
    bad = "import json\nimport numpy\nfrom paperhunter.models import Paper\n"
    assert import_violations(bad, "paperhunter.contracts._base") == [
        "numpy", "paperhunter.models.Paper"
    ]


@pytest.mark.parametrize("theme", THEMES)
def test_themes_import_only_stdlib_pydantic_and_base(theme):
    source = _read(CONTRACTS / f"{theme}.py")
    module = f"paperhunter.contracts.{theme}"
    assert import_violations(source, module, ("paperhunter.contracts._base",)) == []


def test_theme_import_rule_catches_other_themes_and_paperhunter():
    module = "paperhunter.contracts.writing"
    allowed = ("paperhunter.contracts._base",)
    ok = "from __future__ import annotations\nfrom paperhunter.contracts._base import Part\n" \
         "from paperhunter.contracts import _base\nfrom ._base import Span\n"
    assert import_violations(ok, module, allowed) == []
    for bad in ("from paperhunter.contracts.text import Card\n",
                "from paperhunter.contracts import text\n",
                "from .text import Card\n",
                "import paperhunter.config\n",
                "from paperhunter.models import Paper\n",
                "def f():\n    import yaml\n"):
        assert import_violations(bad, module, allowed) != [], bad


def test_contracts_modules_do_not_import_rest_of_paperhunter():
    for path in sorted(CONTRACTS.glob("*.py")):
        module = _module_name(path)
        for mod, _ in _imports(_read(path), module, path.name == "__init__.py"):
            if mod.startswith("paperhunter"):
                assert mod.startswith("paperhunter.contracts"), f"{path.name}: {mod}"


def test_registry_imports_package_only_inside_functions():
    source = _read(CONTRACTS / "registry.py")
    top_level = [m for m, top in _imports(source, "paperhunter.contracts.registry") if top]
    assert not any(m.startswith("paperhunter") for m in top_level)
    # controllo: le importazioni dentro le funzioni ci sono e vengono viste
    assert any(m.startswith("paperhunter.contracts") for m, top in
               _imports(source, "paperhunter.contracts.registry") if not top)
    bad = "import paperhunter.contracts\n"
    assert [m for m, top in _imports(bad, "paperhunter.contracts.registry") if top]


def test_only_models_imports_contracts_inside_paperhunter():
    offenders = []
    for path in sorted(PKG.rglob("*.py")):
        if CONTRACTS in path.parents or "__pycache__" in path.parts:
            continue
        if imports_contracts(_read(path), _module_name(path), path.name == "__init__.py"):
            offenders.append(path.relative_to(ROOT).as_posix())
    assert offenders == ["paperhunter/models.py"]
    # controllo: le forme relative e assolute sono riconosciute
    assert imports_contracts("from .contracts import Span\n", "paperhunter.models")
    assert imports_contracts("from ..contracts import Span\n", "paperhunter.agents.state")
    assert imports_contracts("import paperhunter.contracts.registry\n", "paperhunter.x")
    assert not imports_contracts("from paperhunter.models import Span\n", "paperhunter.x")


# ============================================================================
# Riesportazione e ombre
# ============================================================================

def test_models_reexports_every_contract_name():
    assert has_reexport(_read(PKG / "models.py"))
    for name in contracts.__all__:
        assert getattr(models, name) is getattr(contracts, name), name
    assert not has_reexport("from paperhunter.contracts import Span\n")
    assert not has_reexport("def f():\n    from paperhunter.contracts import *\n")


def test_models_does_not_define_contract_names():
    shadowed = bound_names(_read(PKG / "models.py")) & set(contracts.__all__)
    assert shadowed == set()
    # controllo su sorgenti che violano la regola (classe, funzione, assegnazione, import)
    for src, name in (("class Span:\n    pass\n", "Span"),
                      ("def doc_work_id(x):\n    return x\n", "doc_work_id"),
                      ("Token = str\n", "Token"),
                      ("Sid: type = str\n", "Sid"),
                      ("from typing import Any as RunId\n", "RunId"),
                      ("try:\n    from x import Part\nexcept ImportError:\n    pass\n", "Part")):
        assert name in bound_names(src) & set(contracts.__all__), src
    assert bound_names("from paperhunter.contracts import *\n") == set()


def test_no_repeated_names_and_reserved_names():
    merge = contracts._merge_exports
    mods = [types.ModuleType(f"m{i}") for i in range(2)]
    mods[0].__all__ = ["A", "B"]
    mods[1].__all__ = ["C"]
    assert merge(tuple(mods)) == ["A", "B", "C"]
    mods[1].__all__ = ["C", "A"]
    with pytest.raises(ImportError, match="'A'"):
        merge(tuple(mods))
    mods[1].__all__ = ["text"]
    with pytest.raises(ImportError, match="sottomodulo"):
        merge(tuple(mods))
    # il package vero: __all__ = unione senza ripetizioni dei moduli
    union = [n for m in (contracts._base, *(getattr(contracts, t) for t in THEMES))
             for n in m.__all__]
    assert len(union) == len(set(union))
    assert sorted(contracts.__all__) == sorted(union)


def test_every_exported_model_is_complete():
    exported = [getattr(contracts, n) for n in contracts.__all__]
    exported_models = [o for o in exported if isinstance(o, type) and issubclass(o, BaseModel)]
    assert exported_models  # almeno Part, Contract, Span
    assert [m.__name__ for m in exported_models if not m.__pydantic_complete__] == []


def test_forward_reference_completion():
    """Il completamento risolve un riferimento in avanti presente nei nomi esportati e lascia
    incompleto (quindi visibile al test sopra) uno che non c'è."""

    class Holder(Part):
        target: "FwdTarget"  # noqa: F821

    class Dangling(Part):
        target: "Missing"  # noqa: F821

    class FwdTarget(Part):
        value: int

    assert not Holder.__pydantic_complete__ and not Dangling.__pydantic_complete__
    contracts._complete_forward_refs({"Holder": Holder, "Dangling": Dangling,
                                      "FwdTarget": FwdTarget})
    assert Holder.__pydantic_complete__
    assert Holder(target={"value": 1}).target.value == 1
    assert not Dangling.__pydantic_complete__


# ============================================================================
# Packaging
# ============================================================================

def test_pyproject_ships_schema_files():
    tomllib = pytest.importorskip(
        "tomllib", reason="tomllib è nella libreria standard solo da Python 3.11"
    )
    data = tomllib.loads(_read(ROOT / "pyproject.toml"))
    package_data: Optional[dict] = data["tool"]["setuptools"].get("package-data")
    assert package_data == {"paperhunter.contracts": ["schemas/*.json"]}
    assert (CONTRACTS / "schemas" / "REGISTRY.json").is_file()
