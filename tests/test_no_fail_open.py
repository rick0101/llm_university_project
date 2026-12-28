"""
Divieto del fail-open: regole AST sugli ``except`` larghi di ``paperhunter/``.

Un ``except`` è *largo* se cattura ``Exception`` o ``BaseException`` (anche in una tupla) o è
nudo (``except:``); ``contextlib.suppress(Exception)`` conta come un ``except`` largo che non
rilancia.

- **I1, nessun nuovo fail-open.** Un ``except`` largo che non rilancia (nel suo corpo nessun
  ``raise`` né ``sys.exit``, senza contare quelli dentro i rami di un ``try`` annidato, che
  rilanciano l'eccezione interna) è ammesso solo dove c'era già: allowlist
  ``tests/fixtures/fail_open_allowlist.json`` per ``file::funzione`` con il conteggio. Può solo
  scendere: un conteggio reale più alto (o un posto nuovo) fa fallire, uno più basso anche, con il
  valore da scrivere, così l'allowlist resta esatta. Il totale è registrato nel file.
- **I2, gli errori tipizzati arrivano alla CLI.** Ogni ``except`` largo che non si limita a
  rilanciare (ultima istruzione ``raise`` nudo, nessun altro ``raise``/``return``/``continue``/
  ``break``) nomina ``PaperHunterError``, oppure lo nomina un ramo precedente dello stesso
  ``try``. Nessuna eccezione; ``suppress`` di un'eccezione larga è sempre vietato.
- **I3, il ramo tipizzato rilancia.** Ogni ``except`` che nomina ``PaperHunterError`` rilancia
  (``raise`` o ``sys.exit``), salvo i punti dichiarati in ``TYPED_SWALLOW`` con il motivo.

Limiti noti (il controllo è sintattico): un ``raise`` condizionale conta come rilancio, e un
alias (``_BROAD = (OSError, Exception)``) non si riconosce come largo.

Per abbassare l'allowlist dopo aver tolto un fail-open: scrivere nel JSON il conteggio indicato
dal messaggio (togliendo la voce a 0) e aggiornare ``total``.
"""

from __future__ import annotations

import ast
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / "paperhunter"
ALLOWLIST = Path(__file__).resolve().parent / "fixtures" / "fail_open_allowlist.json"
GENERATED_PARTS = {"graphify-out", "__pycache__"}
BROAD = {"Exception", "BaseException"}
TYPED = "PaperHunterError"


@dataclass(frozen=True)
class Site:
    """Un ``except`` largo (o un ``suppress`` largo) nel sorgente."""

    where: str  # "percorso::funzione"
    line: int
    swallows: bool  # I1: non rilancia
    unguarded: bool  # I2: nessun ramo su PaperHunterError prima (o nel ramo stesso)


def _names(node: ast.expr | None) -> set[str]:
    if node is None:
        return set()
    if isinstance(node, ast.Tuple):
        return set().union(*(_names(e) for e in node.elts))
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, ast.Attribute):
        return {node.attr}
    return set()


def _is_broad(handler: ast.ExceptHandler) -> bool:
    return handler.type is None or bool(_names(handler.type) & BROAD)


def _own_nodes(body: list[ast.stmt], *, skip_handlers: bool = False):
    """I nodi del corpo, senza entrare in funzioni, classi e lambda annidate.

    Con ``skip_handlers`` non entra nemmeno nei rami ``except`` di un ``try`` annidato.
    """
    nested: tuple[type, ...] = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
    if skip_handlers:
        nested += (ast.ExceptHandler,)
    stack: list[ast.AST] = [n for n in body if not isinstance(n, nested)]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(c for c in ast.iter_child_nodes(node) if not isinstance(c, nested))


def _is_exit_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    f = node.func
    return (isinstance(f, ast.Attribute) and f.attr == "exit"
            and isinstance(f.value, ast.Name) and f.value.id == "sys")


def _swallows(handler: ast.ExceptHandler) -> bool:
    """Nessun ``raise``/``sys.exit`` nel ramo, fuori dai rami di un ``try`` annidato."""
    return not any(isinstance(n, ast.Raise) or _is_exit_call(n)
                   for n in _own_nodes(handler.body, skip_handlers=True))


def _reraise_only(handler: ast.ExceptHandler) -> bool:
    """Il ramo fa pulizia e rilancia la stessa eccezione, senza altre uscite."""
    last = handler.body[-1]
    if not isinstance(last, ast.Raise) or last.cause is not None:
        return False
    same = isinstance(last.exc, ast.Name) and last.exc.id == handler.name
    if last.exc is not None and not same:
        return False
    return not any(isinstance(n, (ast.Raise, ast.Return, ast.Continue, ast.Break))
                   for n in _own_nodes(handler.body[:-1]))


def _is_broad_suppress(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    f = node.func
    name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
    return name == "suppress" and any(_names(a) & BROAD for a in node.args)


def scan_source(source: str, rel: str) -> list[Site]:
    """Gli ``except`` e i ``suppress`` larghi di un sorgente, con la funzione che li contiene."""
    tree = ast.parse(source)
    parents: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def qualname(node: ast.AST) -> str:
        names = []
        while node in parents:
            node = parents[node]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.append(node.name)
        return ".".join(reversed(names)) or "<module>"

    sites: list[Site] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Try, getattr(ast, "TryStar", ast.Try))):
            guarded = False
            for handler in node.handlers:
                guarded = guarded or TYPED in _names(handler.type)
                if not _is_broad(handler):
                    continue
                sites.append(Site(
                    where=f"{rel}::{qualname(handler)}",
                    line=handler.lineno,
                    swallows=_swallows(handler),
                    unguarded=not guarded and not _reraise_only(handler),
                ))
        elif _is_broad_suppress(node):
            sites.append(Site(where=f"{rel}::{qualname(node)}", line=node.lineno,
                              swallows=True, unguarded=True))
    return sites


def scan_typed_swallows(source: str, rel: str) -> list[str]:
    """I3: i rami che nominano ``PaperHunterError`` e non rilanciano (``file::funzione``)."""
    tree = ast.parse(source)
    found: list[str] = []
    for site_rel, handler in _handlers_with_qualname(tree, rel):
        if TYPED in _names(handler.type) and _swallows(handler):
            found.append(site_rel)
    return found


def _handlers_with_qualname(tree: ast.AST, rel: str):
    parents: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    for node in ast.walk(tree):
        if not isinstance(node, ast.ExceptHandler):
            continue
        names, cur = [], node
        while cur in parents:
            cur = parents[cur]
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.append(cur.name)
        yield f"{rel}::{'.'.join(reversed(names)) or '<module>'}", node


def _package_files():
    for path in sorted(PKG.rglob("*.py")):
        if GENERATED_PARTS & set(path.relative_to(PKG).parts):
            continue
        yield path.relative_to(REPO).as_posix(), path.read_text(encoding="utf-8")


def package_sites() -> list[Site]:
    sites: list[Site] = []
    for rel, source in _package_files():
        sites.extend(scan_source(source, rel))
    return sites


def _allowlist() -> tuple[int, dict[str, int]]:
    data = json.loads(ALLOWLIST.read_text(encoding="utf-8"))
    return data["total"], data["sites"]


# ============================================================================
# Regole sul package
# ============================================================================


def test_allowlist_is_consistent():
    total, sites = _allowlist()
    assert total == sum(sites.values()), "total deve essere la somma dei conteggi"
    assert all(isinstance(v, int) and v > 0 for v in sites.values()), "voci a 0: toglierle"
    assert list(sites) == sorted(sites), "voci in ordine alfabetico"
    for key in sites:
        path = REPO / key.split("::", 1)[0]
        assert path.is_file(), f"{key}: file inesistente"


def test_no_new_fail_open_and_allowlist_only_goes_down():
    """I1: ogni ``except`` largo che non rilancia è nell'allowlist, col conteggio esatto."""
    _, allowed = _allowlist()
    lines: dict[str, list[int]] = {}
    found: Counter[str] = Counter()
    for site in package_sites():
        if site.swallows:
            found[site.where] += 1
            lines.setdefault(site.where, []).append(site.line)
    problems = []
    for where in sorted(set(found) | set(allowed)):
        have, ok = found.get(where, 0), allowed.get(where, 0)
        if have > ok:
            problems.append(f"NUOVO fail-open {where} righe {lines[where]}: {have} > {ok} ammessi "
                            "(rilancia un errore tipizzato o cattura un'eccezione stretta)")
        elif have < ok:
            problems.append(f"allowlist da abbassare: {where} → {have} (era {ok})")
    assert not problems, "\n".join(problems)


def test_typed_errors_are_never_swallowed():
    """I2: ogni ``except`` largo ha prima (o in sé) un ramo su ``PaperHunterError``."""
    bad = [f"{s.where} riga {s.line}" for s in package_sites() if s.unguarded]
    assert not bad, "except largo senza ramo su PaperHunterError:\n" + "\n".join(bad)


# Quanti ne restano (stesso scanner): erano 141 all'inizio della v4. Può solo scendere.
RECORDED_TOTAL = 4

# I3: rami tipizzati che non rilanciano, voluti. Il conteggio è esatto.
TYPED_SWALLOW = {
    # stats mostra tutti i componenti, poi esce col codice del primo guasto.
    "paperhunter/main.py::cmd_stats": 1,
    # Il manifest del run non cambia mai l'esito del comando.
    "paperhunter/runs/context.py::record_input": 1,
    "paperhunter/runs/context.py::record_service": 1,
}


def test_typed_branches_reraise_except_the_declared_ones():
    """I3: un ramo su ``PaperHunterError`` rilancia, salvo i punti di ``TYPED_SWALLOW``."""
    found = Counter(w for rel, src in _package_files() for w in scan_typed_swallows(src, rel))
    assert dict(found) == TYPED_SWALLOW


def test_allowlist_size_is_recorded():
    total, _ = _allowlist()
    assert total <= RECORDED_TOTAL


# ============================================================================
# Le regole su sorgenti sintetici (ognuno deve poter fallire)
# ============================================================================

_SWALLOW = """
def f():
    try:
        g()
    except Exception:
        return []
"""

_GUARDED = """
from paperhunter.errors import PaperHunterError
def f():
    try:
        g()
    except PaperHunterError:
        raise
    except Exception:
        return []
"""


def _one(source: str) -> Site:
    sites = scan_source(source, "x.py")
    assert len(sites) == 1, sites
    return sites[0]


def test_swallowing_handler_is_seen_and_unguarded():
    s = _one(_SWALLOW)
    assert (s.where, s.swallows, s.unguarded) == ("x.py::f", True, True)


def test_typed_branch_before_guards_but_still_swallows():
    s = _one(_GUARDED)
    assert s.swallows and not s.unguarded


@pytest.mark.parametrize("clause", ["except:", "except BaseException:",
                                    "except (ValueError, Exception) as e:",
                                    "except builtins.Exception:"])
def test_every_broad_form_counts(clause):
    s = _one(f"def f():\n    try:\n        g()\n    {clause}\n        pass\n")
    assert s.swallows and s.unguarded


def test_narrow_handler_is_not_a_site():
    assert scan_source("try:\n    g()\nexcept ValueError:\n    pass\n", "x.py") == []


def test_typed_name_in_the_same_handler_guards():
    s = _one("try:\n    g()\nexcept (PaperHunterError, Exception) as e:\n    log(e)\n")
    assert s.swallows and not s.unguarded


def test_typed_branch_after_the_broad_one_does_not_guard():
    sites = scan_source("try:\n    g()\nexcept Exception:\n    pass\n"
                        "except PaperHunterError:\n    raise\n", "x.py")
    assert [s.unguarded for s in sites] == [True]


def test_cleanup_and_bare_reraise_needs_no_guard():
    s = _one("try:\n    g()\nexcept Exception:\n    cleanup()\n    raise\n")
    assert not s.swallows and not s.unguarded


@pytest.mark.parametrize("body", ["raise RuntimeError('x') from e",
                                  "if c:\n        raise\n    return None"])
def test_wrapping_or_conditional_raise_needs_a_guard(body):
    s = _one(f"try:\n    g()\nexcept Exception as e:\n    {body}\n")
    assert not s.swallows and s.unguarded


def test_sys_exit_is_not_a_swallow():
    s = _one("try:\n    g()\nexcept Exception:\n    sys.exit(1)\n")
    assert not s.swallows


def test_nested_function_and_method_qualname():
    src = "class C:\n    def m(self):\n        def inner():\n            try:\n" \
          "                g()\n            except Exception:\n                pass\n"
    assert _one(src).where == "x.py::C.m.inner"


def test_raise_inside_nested_function_does_not_count():
    s = _one("try:\n    g()\nexcept Exception:\n    def h():\n        raise\n")
    assert s.swallows


@pytest.mark.parametrize("call", ["contextlib.suppress(Exception)",
                                  "suppress(OSError, BaseException)"])
def test_broad_suppress_is_always_a_violation(call):
    s = _one(f"with {call}:\n    g()\n")
    assert s.swallows and s.unguarded


def test_narrow_suppress_is_fine():
    assert scan_source("with contextlib.suppress(OSError):\n    g()\n", "x.py") == []


def test_raise_in_a_nested_handler_does_not_count():
    """Il passaggio tipizzato di un ``try`` interno non rende il ramo esterno un rilancio."""
    src = ("def f():\n    try:\n        g()\n    except Exception:\n        try:\n"
           "            h()\n        except PaperHunterError:\n            raise\n"
           "        return []\n")
    outer = [s for s in scan_source(src, "x.py") if s.line == 4]
    assert len(outer) == 1 and outer[0].swallows


def test_raise_after_a_nested_try_counts():
    src = ("try:\n    g()\nexcept Exception:\n    try:\n        h()\n"
           "    except OSError:\n        pass\n    raise\n")
    assert not _one(src).swallows


@pytest.mark.parametrize("body,swallows", [
    ("raise", False),
    ("sys.exit(e.exit_code)", False),
    ("return []", True),
    ("continue", True),
    ("pass", True),
])
def test_typed_branch_must_reraise(body, swallows):
    src = (f"def f():\n    for x in y:\n        try:\n            g()\n"
           f"        except PaperHunterError as e:\n            {body}\n")
    assert scan_typed_swallows(src, "x.py") == (["x.py::f"] if swallows else [])


def test_typed_name_in_a_broad_tuple_is_a_typed_branch():
    src = ("def f():\n    try:\n        g()\n    except (PaperHunterError, Exception):\n"
           "        pass\n")
    assert scan_typed_swallows(src, "x.py") == ["x.py::f"]
