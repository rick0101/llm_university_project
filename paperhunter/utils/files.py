"""Scrittura dei file interi, e il nome di file di un titolo."""

from __future__ import annotations

import os
import re
from pathlib import Path

from paperhunter.errors import InfraError


def write_atomic(path: Path, content: bytes) -> None:
    """Scrive ``path`` al posto di quello di prima: chi legge vede il vecchio o il nuovo, mai uno a
    metà. Crea la cartella se manca.

    Raises:
        InfraError: non si può scrivere (disco pieno, permessi).
    """
    partial = path.with_name(path.name + ".partial")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial.write_bytes(content)
        os.replace(partial, path)
    except OSError as exc:
        raise InfraError(f"{path.name} non scritto in {path.parent}: {exc}") from exc


def sanitize_filename(title: str) -> str:
    """Il nome di file di un titolo, senza estensione.

    È quello dei PDF già su disco: cambiarlo vorrebbe dire non riconoscerli più. Un file system
    ne tiene 255 byte, e fuori dall'alfabeto latino un carattere ne prende fino a quattro.
    """
    name = re.sub(r'[<>:"/\\|?*]', "", title)
    # Un carattere per uno (spazi, a capo, caratteri di controllo), così il taglio a 100 cade dove
    # cadeva nei nomi già su disco.
    name = re.sub(r"[\s\x00-\x1f\x7f-\x9f]", "_", name)[:100]
    return name.encode("utf-8", "ignore")[:230].decode("utf-8", "ignore").strip("_") or "paper"
