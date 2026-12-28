"""
Registro degli schemi JSON dei contratti.

- ``documents()`` e ``in_memory()``: scoperta automatica da ``paperhunter.contracts.__all__``
  (nessun elenco da mantenere).
- ``canonical_schema`` / ``canonical_sha``: lo schema di validazione per alias senza le parole
  chiave di annotazione; il suo sha256 identifica la forma di una versione.
- ``export_text``: il file ``schemas/<nome>-<n>.schema.json`` (schema completo, con descrizioni).
- ``check_registry``: controlli (a)-(g) del progetto, funzione pura; ``generator_mismatch``:
  versione di pydantic diversa da quella che ha generato gli schemi.
- ``main``: il comando ``python -m paperhunter.contracts`` (``--check``, ``--write``,
  ``--rebase-generator``).

``schemas/REGISTRY.json`` è append-only: ``{"contracts": {<nome>: {<nome>/<n>: <sha>}},
"generator": {"pydantic": "<major.minor>"}}``. Una versione registrata non cambia mai sha: un
cambio di forma richiede di aumentare la versione.

Questo modulo importa ``paperhunter.contracts`` solo dentro le funzioni (nessun ciclo).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import typing
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Optional

import pydantic
from pydantic import BaseModel

SCHEMAS_DIR = Path(__file__).resolve().parent / "schemas"
BASE_MODULE = "paperhunter.contracts._base"
REGISTRY_NAME = "REGISTRY.json"
JSON_SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
ID_PREFIX = "paperhunter:"

# Parole chiave di annotazione tolte dallo schema canonico (solo come parole chiave).
ANNOTATION_KEYWORDS = frozenset({"title", "description", "examples", "$comment"})
# Parole chiave il cui valore è una mappa nome → schema: i nomi non sono parole chiave.
_SCHEMA_MAP_KEYWORDS = frozenset(
    {"properties", "$defs", "definitions", "patternProperties", "dependentSchemas"}
)
# Parole chiave il cui valore è un dato, non uno schema: si copia così com'è.
_DATA_KEYWORDS = frozenset({"enum", "const", "default", "required", "dependentRequired"})

EXIT_OK = 0
EXIT_PROBLEMS = 1
EXIT_VERSION_REQUIRED = 2
EXIT_REBASE_REFUSED = 2
EXIT_GENERATOR = 3


# ============================================================================
# Scoperta
# ============================================================================

def exported_models() -> list[type[BaseModel]]:
    """I modelli pydantic esportati da ``paperhunter.contracts.__all__``, basi escluse."""
    import paperhunter.contracts as contracts

    bases = (contracts.Part, contracts.Contract)
    out = []
    for name in contracts.__all__:
        obj = getattr(contracts, name)
        if isinstance(obj, type) and issubclass(obj, BaseModel) and obj not in bases:
            out.append(obj)
    return out


def _is_document(model: type) -> bool:
    from paperhunter.contracts import Contract

    return isinstance(model, type) and issubclass(model, Contract) and model is not Contract


def _is_in_memory(model: type) -> bool:
    from paperhunter.contracts import Part

    return (
        isinstance(model, type)
        and issubclass(model, Part)
        and not _is_document(model)
        and model.IN_MEMORY is True
    )


def documents(models: Optional[Iterable[type[BaseModel]]] = None) -> list[type[BaseModel]]:
    """I documenti (``Contract``) tra i modelli dati, o tra gli esportati; ordinati per SCHEMA."""
    pool = exported_models() if models is None else list(models)
    docs = [m for m in pool if _is_document(m)]
    return sorted(docs, key=lambda m: m.SCHEMA)  # type: ignore[attr-defined]


def in_memory(models: Optional[Iterable[type[BaseModel]]] = None) -> list[type[BaseModel]]:
    """I tipi in memoria (``IN_MEMORY = True``) tra i modelli dati, o tra gli esportati."""
    pool = exported_models() if models is None else list(models)
    return sorted((m for m in pool if _is_in_memory(m)), key=lambda m: m.__name__)


def split_tag(tag: str) -> tuple[str, str]:
    """``"card/2"`` → ``("card", "2")``."""
    name, _, version = tag.partition("/")
    return name, version


def schema_filename(tag: str) -> str:
    """``"card/2"`` → ``"card-2.schema.json"``."""
    name, version = split_tag(tag)
    return f"{name}-{version}.schema.json"


# ============================================================================
# Schema canonico ed esportato
# ============================================================================

def _strip_annotations(node: Any) -> Any:
    if isinstance(node, list):
        return [_strip_annotations(x) for x in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key in ANNOTATION_KEYWORDS:
            continue
        if key in _SCHEMA_MAP_KEYWORDS and isinstance(value, dict):
            out[key] = {name: _strip_annotations(sub) for name, sub in value.items()}
        elif key == "required" and isinstance(value, list):
            # l'ordine di ``required`` segue l'ordine dei campi: non fa parte della forma
            out[key] = sorted(value)
        elif key in _DATA_KEYWORDS:
            out[key] = value
        else:
            out[key] = _strip_annotations(value)
    return out


def canonical_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Schema di validazione per alias, senza ``title``, ``description``, ``examples`` e
    ``$comment`` come parole chiave (i nomi dei campi restano, anche ``title``).

    Ogni elenco ``required`` (radice, ``$defs`` e ogni schema annidato) è ordinato: lo sha non
    dipende dall'ordine in cui i campi sono dichiarati. Il file esportato invece resta quello di
    pydantic (un riordino dei campi cambia il file, non lo sha: basta ``--write``)."""
    return _strip_annotations(model.model_json_schema(by_alias=True, mode="validation"))


def canonical_sha(model: type[BaseModel]) -> str:
    """sha256 dello schema canonico in forma compatta a chiavi ordinate."""
    text = json.dumps(
        canonical_schema(model), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def export_text(model: type[BaseModel]) -> str:
    """Il file esportato: schema completo più ``$schema`` e ``$id``, indentato, con a capo."""
    schema = dict(model.model_json_schema(by_alias=True, mode="validation"))
    schema["$schema"] = JSON_SCHEMA_DIALECT
    schema["$id"] = ID_PREFIX + model.SCHEMA  # type: ignore[attr-defined]
    return json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


# ============================================================================
# Registro
# ============================================================================

def installed_generator() -> str:
    """major.minor della pydantic installata."""
    return ".".join(pydantic.VERSION.split(".")[:2])


def empty_registry() -> dict[str, Any]:
    return {"contracts": {}, "generator": {"pydantic": installed_generator()}}


def load_registry(schemas_dir: Path) -> dict[str, Any]:
    """Legge ``REGISTRY.json`` (rifiuta i campi ripetuti)."""
    from paperhunter.contracts._base import _loads

    return _loads((Path(schemas_dir) / REGISTRY_NAME).read_text(encoding="utf-8"))


def registry_text(registry: dict[str, Any]) -> str:
    return json.dumps(registry, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _registry_shape_problems(registry: Any) -> list[str]:
    if not isinstance(registry, dict) or set(registry) != {"contracts", "generator"}:
        return ["(registro) le chiavi devono essere esattamente 'contracts' e 'generator'"]
    problems = []
    gen = registry["generator"]
    if not isinstance(gen, dict) or set(gen) != {"pydantic"} or not isinstance(
        gen["pydantic"], str
    ):
        problems.append("(registro) 'generator' deve essere {\"pydantic\": \"<major.minor>\"}")
    contracts = registry["contracts"]
    if not isinstance(contracts, dict):
        problems.append("(registro) 'contracts' deve essere un oggetto")
        return problems
    for name, entry in contracts.items():
        ok = isinstance(entry, dict) and all(
            isinstance(tag, str)
            and split_tag(tag)[0] == name
            and isinstance(sha, str)
            and len(sha) == 64
            for tag, sha in entry.items()
        )
        if not ok:
            problems.append(
                f"(registro) voce {name!r} non valida: attese {{'{name}/<n>': sha256}}"
            )
    return problems


def generator_mismatch(registry: dict[str, Any]) -> Optional[str]:
    """Messaggio se la pydantic installata ha un major.minor diverso dal generatore registrato."""
    recorded = None
    if isinstance(registry, dict) and isinstance(registry.get("generator"), dict):
        recorded = registry["generator"].get("pydantic")
    installed = installed_generator()
    if recorded == installed:
        return None
    return (
        f"schemi generati con pydantic {recorded}, installato {installed}: rigenerare con "
        "`python -m paperhunter.contracts --rebase-generator`, verificare che il diff di "
        "`paperhunter/contracts/schemas/` cambi solo la forma (nessun campo, tipo o vincolo "
        "nuovo) e dichiararlo nel commit"
    )


def _reachable_models(roots: Iterable[type[BaseModel]]) -> set[type]:
    """Modelli raggiungibili dai campi delle radici (gli stessi che finiscono nei ``$defs``).

    Si segue il tipo risolto di ogni campo (``Optional``, ``list``, ``dict``, ``Union``,
    ``Annotated``), quindi il risultato non dipende dai titoli dei ``$defs``.
    """
    seen: set[type] = set()
    stack: list[Any] = list(roots)

    def push_type(tp: Any) -> None:
        if isinstance(tp, type) and issubclass(tp, BaseModel):
            stack.append(tp)
            return
        for arg in typing.get_args(tp):
            push_type(arg)

    while stack:
        model = stack.pop()
        if model in seen:
            continue
        seen.add(model)
        for field in model.model_fields.values():
            push_type(field.annotation)
    return seen


def check_registry(
    models: Iterable[type[BaseModel]],
    registry: dict[str, Any],
    schemas_dir: Path,
    *,
    generator_checks: bool = True,
) -> list[str]:
    """Problemi del registro rispetto ai modelli dati; ``[]`` se tutto torna.

    - (a) sha canonico diverso con la stessa versione;
    - (b) versione corrente assente dal registro (il documento ha una voce);
    - (c) file esportato diverso da quello rigenerato;
    - (d) file di una versione registrata mancante;
    - (f) documento scoperto senza voce;
    - (g) modello di un tema che non è un documento né un tipo in memoria e non è raggiungibile
      da nessuno dei due. Sono esclusi di proposito i modelli di ``_base`` (``Part``,
      ``Contract``, ``Span``): sono mattoni comuni che i temi possono usare o no (``Span`` oggi
      sta in ``writing``), quindi (g) vale solo per i modelli definiti nei temi.

    (a) e (c) dipendono dal generatore (la versione di pydantic che produce gli schemi): con
    ``generator_checks=False`` si saltano, e restano i soli controlli strutturali.
    """
    from paperhunter.contracts import Contract, Part

    schemas_dir = Path(schemas_dir)
    models = [m for m in models if m not in (Part, Contract)]
    problems = _registry_shape_problems(registry)
    if problems:
        return problems
    contracts: dict[str, dict[str, str]] = registry["contracts"]
    docs = documents(models)
    mems = in_memory(models)

    for model in docs:
        tag = model.SCHEMA  # type: ignore[attr-defined]
        name, _ = split_tag(tag)
        entry = contracts.get(name)
        if entry is None:
            problems.append(f"(f) {tag} ({model.__name__}): documento senza voce nel registro")
            continue
        if tag not in entry:
            problems.append(
                f"(b) {tag} ({model.__name__}): versione corrente assente dal registro "
                f"(registrate: {sorted(entry)})"
            )
            continue
        if not generator_checks:
            continue
        sha = canonical_sha(model)
        if entry[tag] != sha:
            problems.append(
                f"(a) {tag} ({model.__name__}): schema cambiato senza aumentare la versione "
                f"(registrato {entry[tag][:12]}, attuale {sha[:12]})"
            )
        path = schemas_dir / schema_filename(tag)
        if path.is_file() and path.read_text(encoding="utf-8") != export_text(model):
            problems.append(f"(c) {tag}: {path.name} diverso dallo schema rigenerato")

    for name in sorted(contracts):
        for tag in sorted(contracts[name]):
            if not (schemas_dir / schema_filename(tag)).is_file():
                problems.append(f"(d) {tag}: manca il file {schema_filename(tag)}")

    reachable = _reachable_models([*docs, *mems])
    for model in models:
        if model.__module__ == BASE_MODULE:
            continue
        if model not in reachable:
            problems.append(
                f"(g) {model.__name__}: non è un documento né un tipo in memoria e nessuno dei "
                "due lo contiene"
            )
    return problems


# ============================================================================
# Comando
# ============================================================================

def _write_if_changed(path: Path, text: str) -> bool:
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return False
    path.write_text(text, encoding="utf-8")
    return True


def _report(problems: list[str]) -> None:
    for line in problems:
        print(line, file=sys.stderr)


def _cmd_check(models: list, registry: dict, schemas_dir: Path) -> int:
    mismatch = generator_mismatch(registry)
    if mismatch is not None:
        structural = check_registry(models, registry, schemas_dir, generator_checks=False)
        if structural:
            _report(structural)
            return EXIT_PROBLEMS
        print(mismatch, file=sys.stderr)
        return EXIT_GENERATOR
    problems = check_registry(models, registry, schemas_dir)
    if problems:
        _report(problems)
        return EXIT_PROBLEMS
    print(f"registro degli schemi in ordine: {len(documents(models))} documenti")
    return EXIT_OK


def _cmd_write(models: list, registry: dict, schemas_dir: Path) -> int:
    shape = _registry_shape_problems(registry)
    if shape:
        _report(shape)
        return EXIT_PROBLEMS
    mismatch = generator_mismatch(registry)
    if mismatch is not None:
        print(f"--write rifiutato (serve --rebase-generator): {mismatch}", file=sys.stderr)
        return EXIT_GENERATOR
    contracts = registry["contracts"]
    docs = documents(models)
    refusals = []
    for model in docs:
        tag = model.SCHEMA
        entry = contracts.get(split_tag(tag)[0], {})
        if tag in entry and entry[tag] != canonical_sha(model):
            refusals.append(
                f"{tag}: schema cambiato con la stessa versione; aumentare schema_version di "
                f"{model.__name__}"
            )
    if refusals:
        _report(refusals)
        return EXIT_VERSION_REQUIRED
    for model in docs:
        tag = model.SCHEMA
        entry = contracts.setdefault(split_tag(tag)[0], {})
        if tag not in entry:
            entry[tag] = canonical_sha(model)
            print(f"registrato {tag}")
        if _write_if_changed(schemas_dir / schema_filename(tag), export_text(model)):
            print(f"scritto {schema_filename(tag)}")
    _write_if_changed(schemas_dir / REGISTRY_NAME, registry_text(registry))
    return _cmd_check(models, registry, schemas_dir)


def _cmd_rebase(models: list, registry: dict, schemas_dir: Path) -> int:
    """Ricalcola sha e file delle versioni correnti dopo un cambio di generatore.

    Rifiuta senza scrivere (uscita 2) se il generatore registrato è già quello installato:
    a generatore uguale uno sha diverso è un cambio di forma, che richiede una versione nuova,
    e il rebase lo nasconderebbe. Rifiuta con 1 se ci sono problemi strutturali.
    """
    if generator_mismatch(registry) is None:
        print(
            f"--rebase-generator rifiutato: il generatore registrato è già pydantic "
            f"{installed_generator()}; per uno schema cambiato aumentare la versione e usare "
            "--write",
            file=sys.stderr,
        )
        return EXIT_REBASE_REFUSED
    structural = check_registry(models, registry, schemas_dir, generator_checks=False)
    if structural:
        _report(structural)
        print("--rebase-generator rifiutato: correggere prima i problemi strutturali",
              file=sys.stderr)
        return EXIT_PROBLEMS
    contracts = registry["contracts"]
    for model in documents(models):
        tag = model.SCHEMA
        contracts[split_tag(tag)[0]][tag] = canonical_sha(model)
        _write_if_changed(schemas_dir / schema_filename(tag), export_text(model))
    registry["generator"] = {"pydantic": installed_generator()}
    _write_if_changed(schemas_dir / REGISTRY_NAME, registry_text(registry))
    print(f"generatore aggiornato a pydantic {installed_generator()}")
    return _cmd_check(models, registry, schemas_dir)


def main(
    argv: Optional[list[str]] = None,
    schemas_dir: Optional[Path] = None,
    *,
    models: Optional[Iterable[type[BaseModel]]] = None,
) -> int:
    """Ingresso di ``python -m paperhunter.contracts``.

    Uscite: 0 tutto torna; 1 problema strutturale o differenza a generatore uguale; 2 ``--write``
    rifiutato perché uno schema è cambiato senza aumentare la versione, o ``--rebase-generator``
    rifiutato perché il generatore registrato è già quello installato; 3 generatore diverso
    (con ``--check`` e ``--write``; con ``--check`` solo se i controlli strutturali passano).

    ``schemas_dir`` e ``models`` servono ai test (copia in ``tmp_path``, modelli sintetici); di
    default la cartella del package e i modelli esportati.
    """
    parser = argparse.ArgumentParser(
        prog="python -m paperhunter.contracts",
        description="Controlla o rigenera il registro degli schemi dei contratti.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="sola lettura (default)")
    mode.add_argument("--write", action="store_true", help="registra le versioni nuove")
    mode.add_argument(
        "--rebase-generator",
        action="store_true",
        help="solo dopo un aggiornamento di pydantic: ricalcola sha e file delle versioni correnti",
    )
    args = parser.parse_args(argv)
    schemas_dir = Path(schemas_dir) if schemas_dir is not None else SCHEMAS_DIR
    pool = exported_models() if models is None else list(models)
    try:
        registry = load_registry(schemas_dir)
    except (OSError, ValueError) as exc:
        print(f"registro illeggibile in {schemas_dir}: {exc}", file=sys.stderr)
        return EXIT_PROBLEMS
    if args.write:
        return _cmd_write(pool, registry, schemas_dir)
    if args.rebase_generator:
        return _cmd_rebase(pool, registry, schemas_dir)
    return _cmd_check(pool, registry, schemas_dir)
