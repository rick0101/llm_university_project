"""Dove vanno i PDF di una ricerca: in quale corpus, e in quale sua cartella.

Si decide prima di tutto il resto: il run si apre nella cartella del corpus, e molti moduli prendono
le impostazioni quando si importano. Ciò che le opzioni non dicono si chiede, se c'è un terminale.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from paperhunter import config, corpora
from paperhunter.errors import ConfigError
from paperhunter.search import dialog
from paperhunter.search.checkpoint import Request, Search, last


def choose(args: argparse.Namespace) -> Search:
    """La ricerca chiesta: una nuova, o la stessa rimasta a metà, che si riprende dov'era. Da qui
    valgono le impostazioni del suo corpus (``args.corpus``).

    Raises:
        ConfigError: il corpus non c'è, o quello nuovo non si può fare; manca il tema.
    """
    path = Path(args.config) if args.config else None
    if path:
        config.reload_settings(path)
    asks, topic = dialog.possible(args) and not args.output_dir, args.topic
    if asks and not (args.corpus or topic):
        args.corpus, topic = _which()
    if topic:
        args.corpus = _made(" ".join(topic.split()), args.corpus, asks)
    if args.corpus:
        config.reload_settings(path, args.corpus)
    settings = config.settings
    if not (args.corpus or settings.survey.topic):
        raise ConfigError("di che cosa parla il survey? Lo si dice con --topic, che fa un corpus "
                          "nuovo, o in survey.topic di config.yaml; --corpus indica uno che c'è")
    request = Request(
        keywords=args.keywords or "", criteria=args.criteria or "", topic=settings.topic,
        scope=settings.survey.scope, date_from=args.date_from, date_to=args.date_to,
        max_results=args.max_results or settings.search.max_results_per_source)
    root = Path(settings.download.download_dir)
    folder = Path(args.output_dir) if args.output_dir else (
        root / _checked(args.folder) if args.folder else None)
    found = last(request, folder, args.pdfs or 0)
    if found and (not asks or found.phase == "complete" or dialog.agree(
            f"La stessa ricerca è rimasta a metà il {found.created_at:%Y-%m-%d} "
            f"({len(found.papers)} paper trovati). La riprendo?")):
        return found
    if folder is None:
        name = _free(root, corpora.slug(request.keywords or request.topic) or "search")
        folder = root / (_which_folder(root, name) if asks else name)
    return Search.new(request, folder)


def _which() -> tuple[str, str]:
    """Il nome di un corpus che c'è, o il tema di uno nuovo."""
    there = [one for one in (corpora.current(), *corpora.known()) if one.topic or one.pdfs]
    if there:
        print("Per quale survey sono i paper?")
        for n, one in enumerate(there, 1):
            print(f"  {n}. {one.topic or 'senza un tema'} ({one.name or 'config.yaml'}, "
                  f"{one.pdfs} PDF)")
        print(f"  {len(there) + 1}. uno nuovo")
        while not (picked := _number(dialog.ask("Numero", "1"), len(there) + 1)):
            print(f"Serve un numero da 1 a {len(there) + 1}.")
        if picked <= len(there):
            return there[picked - 1].name, ""
    while not (topic := dialog.ask("Di che cosa parla? In inglese, come dopo «a survey on»")):
        pass
    return "", topic


def _made(topic: str, name: str, asks: bool) -> str:
    """Il nome del corpus di questo tema, che si crea se non c'è."""
    proposed = name or corpora.slug(topic)
    while True:
        found = proposed if name or not asks else dialog.ask(
            f"Nome della sua cartella, in {config.settings.corpora_dir}", proposed)
        if any((one.name, one.topic) == (found, topic) for one in corpora.known()):
            return found
        try:
            folder = corpora.create(found, topic)
        except ConfigError as exc:
            if name or not asks:
                raise
            print(exc)
        else:
            print(f"Fatto {folder}. Il tema e i suoi confini si cambiano in "
                  f"{folder / config.CORPUS_NAME}")
            return found


def _which_folder(root: Path, proposed: str) -> str:
    """Una cartella dei PDF che c'è, o il nome di una nuova."""
    there = [(name, pdfs) for name, pdfs in corpora.folders_of(root).items() if name]
    if there:
        print(f"In quale cartella di {root}?")
        for n, (name, pdfs) in enumerate(there, 1):
            print(f"  {n}. {name} ({pdfs} PDF)")
    while True:
        answer = dialog.ask("Numero, o il nome di una nuova" if there else
                            "Nome della cartella dei PDF", proposed)
        if picked := _number(answer, len(there)):
            return there[picked - 1][0]
        try:
            if not (there and answer.isdecimal()):
                return _checked(answer)
            print(f"Le cartelle che ci sono vanno da 1 a {len(there)}.")
        except ConfigError as exc:
            print(exc)


def _number(answer: str, most: int) -> int:
    """Il numero di una voce, 0 se la risposta non lo è."""
    return int(answer) if answer.isdecimal() and int(answer) <= most else 0


def _checked(name: str) -> str:
    if name.startswith(".") or name != Path(name).name:
        raise ConfigError(f"{name!r} non può essere il nome di una cartella dei PDF")
    return name


def _free(root: Path, name: str) -> str:
    """``name``, o ``name-2``, ``name-3``… se c'è già."""
    return next(one for one in (name, *(f"{name}-{n}" for n in range(2, 1000)))
                if not (root / one).exists())
