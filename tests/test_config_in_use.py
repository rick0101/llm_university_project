"""Ciò che si può impostare serve a qualcosa: config.yaml, .env.example, le dipendenze, la CLI."""

import ast
import re
from functools import cache
from importlib import metadata
from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel

from paperhunter import main
from paperhunter.commands import CLI_COMMANDS
from paperhunter.config import Settings

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "paperhunter" / "config.py"
SOURCES = sorted((ROOT / "paperhunter").rglob("*.py"))


def _fields(model: type[BaseModel], above: tuple[str, ...] = ()) -> dict[tuple[str, ...], bool]:
    """I campi della config (il percorso) e se sono foglie."""
    found = {}
    for name, field in model.model_fields.items():
        inner = field.annotation
        nested = isinstance(inner, type) and issubclass(inner, BaseModel)
        found[(*above, name)] = not nested
        if nested:
            found |= _fields(inner, (*above, name))
    return found


FIELDS = _fields(Settings)


@cache
def _names(path: Path) -> frozenset[str]:
    """Gli attributi e le stringhe di un modulo: come si legge un campo."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return frozenset(node.attr if isinstance(node, ast.Attribute) else node.value
                     for node in ast.walk(tree)
                     if isinstance(node, ast.Attribute)
                     or isinstance(node, ast.Constant) and isinstance(node.value, str))


@pytest.mark.parametrize("field", [path for path, leaf in FIELDS.items() if leaf], ids=".".join)
def test_every_setting_is_read(field):
    """Un campo che nessuno legge è una promessa falsa: chi lo cambia crede di aver cambiato
    qualcosa. Si legge dove un modulo nomina il campo e la sua sezione."""
    wanted = set(field[-2:])
    assert any(wanted <= _names(path) for path in SOURCES if path != CONFIG)


def test_config_yaml_has_only_known_fields():
    """Una voce sconosciuta si ignora senza dirlo: nel file del progetto non ce ne sono."""
    def paths(node, above=()):
        for name, value in node.items():
            here = (*above, name)
            yield here
            if FIELDS.get(here) is False:
                yield from paths(value, here)

    data = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    assert [".".join(path) for path in paths(data) if path not in FIELDS] == []


def test_env_example_names_only_what_is_read():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    names = set(re.findall(r"^([A-Z_]+)=", text, re.M))
    assert names == {"OPENROUTER_API_KEY", "OPENALEX_API_KEY", "SEMANTIC_SCHOLAR_API_KEY",
                     "CROSSREF_MAILTO"}
    assert re.findall(r"^[A-Z_]+=(.+)$", text, re.M) == []  # nessun valore, nemmeno finto
    known = {name.upper() for name in Settings.model_fields} | {
        Settings.model_fields["resolve"].default_factory().contact_env}
    assert names <= known


def test_every_dependency_is_imported():
    tomllib = pytest.importorskip("tomllib")  # da Python 3.11
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    owners = metadata.packages_distributions()
    imported = set()
    for path in SOURCES:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            modules = [alias.name for alias in node.names] if isinstance(node, ast.Import) else (
                [node.module] if isinstance(node, ast.ImportFrom) and not node.level else [])
            imported |= {_canonical(owner) for module in modules
                         for owner in owners.get(module.split(".")[0], ())}
    declared = {_canonical(re.split(r"[<>=!~\[ ;]", line)[0]) for line in project["dependencies"]}
    assert declared - imported == set()


def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def test_the_cli_has_exactly_the_known_commands(capsys):
    parser = main.build_parser()
    (commands,) = [action.choices for action in parser._actions if action.dest == "command"]
    assert set(commands) == set(CLI_COMMANDS)
    for name in commands:  # l'aiuto di ognuno si stampa: un «%» di troppo lo rompe
        with pytest.raises(SystemExit) as done:
            parser.parse_args([name, "--help"])
        assert done.value.code == 0 and f"paperhunter {name}" in capsys.readouterr().out
