"""I corpus: ognuno ha un tema, i suoi PDF e tutto ciò che se ne ricava, in una cartella sola.

    corpora/<nome>/
        corpus.yaml      il tema, e ogni voce di config.yaml che per lui cambia
        pdf/<ricerca>/   i PDF, una cartella per ricerca
        data/            catalogo, TEI, passaggi, vettori, schede
        output/          mappa, outline, run, survey
        searches/        le ricerche fatte

Li creano ``search`` e ``corpus new``; ogni comando ci lavora con ``--corpus <nome>``, e senza con
quello di ``config.yaml``, che ha le cartelle scritte lì. In comune restano l'indice di DBLP e le
risposte delle fonti bibliografiche.
"""

from __future__ import annotations

import logging
import re
import shlex
from collections import Counter
from datetime import date
from pathlib import Path
from typing import NamedTuple, Optional

import yaml

from paperhunter import config
from paperhunter.catalog.keys import to_ascii
from paperhunter.errors import ConfigError
from paperhunter.utils.files import write_atomic

logger = logging.getLogger(__name__)  # si importa prima di sapere quale config vale

_HEAD = """\
# Il corpus «{name}», fatto il {day}. Qui sta ciò che è solo suo: il resto è in config.yaml, e ogni
# sua voce si può cambiare anche qui, per questo corpus e basta.
#   survey.topic: di che cosa parla il survey, in inglese, come si direbbe dopo «a survey on».
#   survey.scope: che cosa sta dentro e che cosa fuori, se il tema da solo non lo dice.
#   output.title: il titolo; vuoto, «A Survey on» e il tema.
# Cambiare topic o scope vuol dire rifare le schede: dicono se un paper è in tema.
"""
# Parole che non dicono niente di un tema, nel nome della sua cartella.
_EMPTY = frozenset(
    "a an and as at by for from in into of on or over the to towards via with".split())


class Corpus(NamedTuple):
    """Un corpus che c'è già. ``name``: vuoto per quello di config.yaml."""

    name: str
    topic: str
    folders: dict[str, int]  # le cartelle dei PDF, e quanti PDF ha ognuna

    @property
    def pdfs(self) -> int:
        return sum(self.folders.values())


def known() -> list[Corpus]:
    """I corpus in ``corpora_dir``, in ordine di nome."""
    found = []
    for path in sorted(Path(config.settings.corpora_dir).glob(f"*/{config.CORPUS_NAME}")):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            topic = str((data.get("survey") or {}).get("topic") or "")
        except (OSError, UnicodeDecodeError, yaml.YAMLError, AttributeError) as exc:
            raise ConfigError(f"{path} non si legge: {exc}") from exc
        found.append(Corpus(path.parent.name, topic, folders_of(path.parent / "pdf")))
    return found


def current() -> Corpus:
    """Il corpus su cui lavora il comando."""
    settings = config.settings
    return Corpus(settings.corpus, settings.survey.topic,
                  folders_of(Path(settings.ingestion.pdf_base_dir)))


def command(words: str, corpus: Optional[str] = None) -> str:
    """Un comando da copiare, che lavora come questo: con la sua config, e sul suo corpus se non se
    ne dice un altro."""
    file = config.settings.config_file
    name = config.settings.corpus if corpus is None else corpus
    return " ".join(["paperhunter", *[f"--config {shlex.quote(file)}"] * bool(file),
                     *[f"--corpus {name}"] * bool(name), words])


def folders_of(pdfs: Path) -> dict[str, int]:
    """Le cartelle di primo livello con dei PDF, e quanti; «» per quelli sciolti."""
    count = Counter(parts[0] if len(parts := path.relative_to(pdfs).parts) > 1 else ""
                    for path in pdfs.rglob("*") if path.suffix.lower() == ".pdf")
    empty = [path.name for path in pdfs.iterdir() if path.is_dir()
             and not path.name.startswith(".")] if pdfs.is_dir() else []
    return dict(sorted({**dict.fromkeys(empty, 0), **count}.items()))


def create(name: str, topic: str, *, scope: str = "", title: str = "") -> Path:
    """La cartella di un corpus nuovo, col suo ``corpus.yaml``. Se l'indice di DBLP non c'è, il
    corpus ne fa a meno: serve solo a chi scrive di informatica.

    Raises:
        ConfigError: manca il tema, il nome non va bene o c'è già.
    """
    folder = config.corpus_folder(name)
    if not topic.strip():
        raise ConfigError("un corpus nuovo vuole un tema (--topic), in inglese, come si direbbe "
                          "dopo «a survey on»")
    if (folder / config.CORPUS_NAME).exists():  # una cartella coi soli PDF diventa un corpus
        raise ConfigError(f"{folder} c'è già: per lavorarci, --corpus {name}")
    (folder / "pdf").mkdir(parents=True, exist_ok=True)
    path, dblp = folder / config.CORPUS_NAME, config.settings.resolve.dblp_index
    own = {"survey": {"topic": " ".join(topic.split()), "scope": " ".join(scope.split())},
           "output": {"title": " ".join(title.split())}}
    if dblp and not Path(dblp).exists():
        own["resolve"] = {"dblp_index": ""}
        logger.warning("Manca l'indice di DBLP, che riconosce i lavori di informatica: questo "
                       "corpus ne fa a meno. Se il suo tema è di informatica conviene farlo (vedi "
                       "README), e poi togliere «dblp_index» da %s", path)
    body = yaml.safe_dump(own, allow_unicode=True, sort_keys=False, width=100)
    write_atomic(path, (_HEAD.format(name=name, day=date.today()) + "\n" + body).encode("utf-8"))
    return folder


def slug(text: str, words: int = 5) -> str:
    """Il nome di una cartella per un testo: le sue prime parole che dicono qualcosa."""
    said = [word for word in re.findall(r"[a-z0-9]+", to_ascii(text).lower())
            if word not in _EMPTY]
    return "-".join(said[:words])[:64].strip("-")
