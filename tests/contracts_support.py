"""
Aiuti per i test dei contratti. Non è un file di test: pytest non lo raccoglie.

- ``fixture_paths(tema)``: le fixture scritte a mano di un tema
  (``tests/fixtures/contracts/<tema>/*.json``);
- ``fixture_class(path)``: la classe che legge una fixture (documento ``<nome>-<n>.json`` o tipo
  in memoria ``<NomeClasse>.json``);
- ``assert_text_roundtrip`` / ``assert_fixture_roundtrip``: ``M.from_json(testo).to_json() + "\\n"``
  deve tornare identico al testo, byte per byte;
- ``fixture_coverage_problems``: ogni versione registrata e ogni tipo in memoria ha la sua
  fixture, e ogni fixture corrisponde a una versione registrata o a un tipo in memoria.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_ROOT = PROJECT_ROOT / "tests" / "fixtures" / "contracts"
THEMES = ("identity", "text", "structure", "writing", "runs")
THEME_PACKAGE = "paperhunter.contracts"

_DOC_FIXTURE_RE = re.compile(r"([a-z][a-z0-9_]*)-([0-9]+)")


def fixture_paths(theme: Optional[str] = None, root: Path = FIXTURES_ROOT) -> list[Path]:
    """Le fixture ``.json`` di un tema, o di tutte le sottocartelle di ``root``, ordinate;
    ``[]`` se la cartella manca."""
    root = Path(root)
    if theme is not None:
        folders = [root / theme]
    else:
        folders = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    out: list[Path] = []
    for folder in folders:
        if folder.is_dir():
            out.extend(sorted(p for p in folder.glob("*.json") if p.is_file()))
    return out


def fixture_tag(path: Path) -> Optional[str]:
    """``card-2.json`` → ``"card/2"``; ``None`` per una fixture di tipo in memoria."""
    m = _DOC_FIXTURE_RE.fullmatch(Path(path).name[: -len(".json")])
    return f"{m.group(1)}/{m.group(2)}" if m else None


def theme_of(model: type) -> str:
    """Il tema di un modello: ultimo componente del modulo (``paperhunter.contracts.text``)."""
    return model.__module__.rsplit(".", 1)[-1]


def expected_fixture(model: type, root: Path = FIXTURES_ROOT) -> Path:
    """Dove sta la fixture di un documento o di un tipo in memoria."""
    tag = getattr(model, "SCHEMA", None)
    if tag is not None and not getattr(model, "IN_MEMORY", False):
        name, version = tag.split("/")
        return Path(root) / theme_of(model) / f"{name}-{version}.json"
    return Path(root) / theme_of(model) / f"{model.__name__}.json"


def fixture_class(
    path: Path,
    *,
    docs: Optional[Iterable[type]] = None,
    mems: Optional[Iterable[type]] = None,
    superseded: Optional[Mapping[str, Optional[type]]] = None,
) -> Optional[type]:
    """La classe che legge la fixture; ``None`` se la versione è dichiarata rifiutata.

    ``LookupError`` se la fixture non corrisponde a niente di noto.
    """
    from paperhunter.contracts import registry

    docs = registry.documents() if docs is None else list(docs)
    mems = registry.in_memory() if mems is None else list(mems)
    superseded = superseded or {}
    tag = fixture_tag(path)
    if tag is not None:
        for model in docs:
            if model.SCHEMA == tag:
                return model
        if tag in superseded:
            return superseded[tag]
        raise LookupError(f"{path.name}: nessun documento con schema {tag!r}")
    stem = Path(path).name[: -len(".json")]
    for model in mems:
        if model.__name__ == stem:
            return model
    raise LookupError(f"{path.name}: nessun tipo in memoria di nome {stem!r}")


def assert_text_roundtrip(model: Any, text: str) -> None:
    """Il testo è ``to_json()`` più un solo a capo, e rilegge e riscrive identico.

    La forma canonica è quella di ``to_json()`` del modello: una riga per tutti i contratti,
    ``indent=2`` per il manifest (``RunManifest``). Il confronto byte per byte con ``to_json()``
    basta a rifiutare qualunque altra forma (righe in più, chiavi non ordinate, separatori
    diversi).
    """
    assert text.endswith("\n") and not text.endswith("\n\n"), "serve un solo a capo finale"
    obj = model.from_json(text[:-1])
    assert obj.to_json() + "\n" == text, f"round-trip non identico per {model.__name__}"


def assert_fixture_roundtrip(path: Path, model: Any = None) -> None:
    """Round-trip byte per byte di una fixture scritta a mano."""
    text = Path(path).read_bytes().decode("utf-8")
    model = fixture_class(path) if model is None else model
    assert model is not None, f"{Path(path).name}: versione dichiarata rifiutata"
    assert_text_roundtrip(model, text)


def fixture_coverage_problems(
    root: Path,
    docs: Iterable[type],
    mems: Iterable[type],
    registered_tags: Iterable[str],
    superseded: Mapping[str, Optional[type]],
) -> list[str]:
    """Copertura delle fixture scritte a mano dei contratti.

    - ogni documento corrente e ogni tipo in memoria ha la sua fixture;
    - ogni versione registrata non corrente è dichiarata in ``superseded`` e ha la sua fixture;
    - ogni fixture corrisponde a una versione registrata o a un tipo in memoria.
    """
    docs, mems = list(docs), list(mems)
    problems: list[str] = []
    current = {m.SCHEMA for m in docs}
    registered = set(registered_tags)
    for model in [*docs, *mems]:
        path = expected_fixture(model, root)
        if not path.is_file():
            problems.append(f"manca la fixture {path.relative_to(root)} di {model.__name__}")
    for tag in sorted(registered - current):
        if tag not in superseded:
            problems.append(f"{tag}: versione registrata non corrente, assente da SUPERSEDED")
    mem_names = {m.__name__ for m in mems}
    found_old = set()
    for path in fixture_paths(root=root):
        tag = fixture_tag(path)
        if tag is None:
            if path.name[: -len(".json")] not in mem_names:
                problems.append(f"{path.name}: nessun tipo in memoria con questo nome")
        elif tag not in registered:
            problems.append(f"{path.name}: {tag} non è una versione registrata")
        elif tag not in current:
            found_old.add(tag)
    for tag in sorted((registered - current) - found_old):
        problems.append(f"{tag}: versione registrata senza fixture")
    return problems
