"""README.md e AGENTS.md dicono cose vere: i comandi si possono lanciare, i file ci sono.

``AGENTS.md`` non è versionato: si controlla solo dove c'è.
"""

import re
import shlex
from importlib.util import find_spec
from pathlib import Path

import pytest

from paperhunter import main
from paperhunter.commands import CLI_COMMANDS

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
AGENTS = ROOT / "AGENTS.md"
TEXTS = {"README.md": README} | (
    {"AGENTS.md": AGENTS.read_text(encoding="utf-8")} if AGENTS.is_file() else {})
# Le cartelle che i comandi riempiono: nella repo non ci sono, o non sono per tutti le stesse.
MADE = ("output/", "data/", "cache/", "scaricati/", "corpora/", "logs/", "qdrant_db/", "docs/",
        "checkpoints/", "survey/", "figures/")


def _commands(text: str) -> list[list[str]]:
    """I comandi nei blocchi di shell, senza i commenti."""
    blocks = re.findall(r"```bash\n(.*?)```", text, re.S)
    return [words for block in blocks for line in block.splitlines()
            if (words := shlex.split(line, comments=True))]


@pytest.mark.parametrize("words", [words for words in _commands(README)
                                   if words[0] == "paperhunter"], ids=" ".join)
def test_a_command_of_the_readme_is_understood(words):
    main.build_parser().parse_args(words[1:])


def test_the_python_modules_of_the_readme_exist():
    modules = [words[words.index("-m") + 1] for words in _commands(README) if "-m" in words]
    assert "paperhunter.resolve.sources.dblp_dump" in modules
    assert [name for name in modules if find_spec(name) is None] == []


def _parser(command: str) -> tuple[set[str], set[str]]:
    """Le opzioni e i sottocomandi di un comando."""
    def options(parser) -> set[str]:
        return {name for action in parser._actions for name in action.option_strings}

    top = main.build_parser()
    (every,) = [one.choices for one in top._actions if one.dest == "command"]
    inner = {name: parser for action in every[command]._actions
             if isinstance(action.choices, dict) for name, parser in action.choices.items()}
    return options(top).union(options(every[command]), *map(options, inner.values())), set(inner)


@pytest.mark.parametrize("name", TEXTS)
def test_named_commands_and_options_exist(name):
    """``corpus fetch``, ``write --resume``: il comando c'è e ha quell'opzione, scritta intera."""
    known = {command: _parser(command) for command in CLI_COMMANDS}
    said = [*(line.split() for line in re.findall(r"`([^`\n]+)`", TEXTS[name])),
            *_commands(TEXTS[name])]
    wrong = []
    for words in said:
        command, *rest = words[1:] if words[0] == "paperhunter" and words[1:] else words
        if command in known:
            options, inner = known[command]
            named = {found[0] for word in rest
                     if (found := re.match(r"--[a-z-]+", word.strip("[]")))}
            if named - options or inner and rest and not set(rest[0].split("|")) <= inner:
                wrong.append(" ".join(words))
    assert wrong == []


@pytest.mark.parametrize("name", TEXTS)
def test_named_files_exist(name):
    found = re.findall(r"`((?:[\w.-]+/)+[\w.-]*)`|\]\((?!https?:|#)([^)]+)\)", TEXTS[name])
    paths = {one or other for one, other in found}
    assert paths
    assert sorted(path for path in paths if not path.startswith(MADE)
                  and not re.search(r"/\d$", path)  # ``card/2`` è uno schema
                  and not (ROOT / path).exists() and not (ROOT / "paperhunter" / path).exists()
                  ) == []


def test_links_inside_the_readme_reach_a_title():
    titles = {re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
              for title in re.findall(r"^#+ (.+)$", README, re.M)}
    assert set(re.findall(r"\]\(#([^)]+)\)", README)) <= titles
