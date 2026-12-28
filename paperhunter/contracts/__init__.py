"""
Contratti condivisi della v4.

Il package raccoglie i tipi che passano tra i moduli: una base comune (``_base``) e cinque temi
(``identity``, ``text``, ``structure``, ``writing``, ``runs``). Un tema non importa un altro tema; se usa un suo
tipo lo scrive come riferimento in avanti (annotazione testuale), che questo modulo risolve dopo
gli import.

Il resto del codice importa i contratti da ``paperhunter.models``, che riesporta ``__all__`` di
questo package; solo ``models.py`` e i test dei contratti importano ``paperhunter.contracts``.

``__all__`` è l'unione degli ``__all__`` della base e dei temi: un nome esportato da due moduli
(o uguale al nome di un sottomodulo) solleva ``ImportError``. Aggiungere un contratto richiede solo
di esportarlo nel ``__all__`` del proprio tema: registro e scoperta lo trovano da soli
(``paperhunter.contracts.registry``).
"""

from __future__ import annotations

from types import ModuleType
from typing import Any

from pydantic import BaseModel

from paperhunter.contracts import _base, identity, runs, structure, text, writing
from paperhunter.contracts._base import *  # noqa: F401,F403
from paperhunter.contracts.identity import *  # noqa: F401,F403
from paperhunter.contracts.runs import *  # noqa: F401,F403
from paperhunter.contracts.structure import *  # noqa: F401,F403
from paperhunter.contracts.text import *  # noqa: F401,F403
from paperhunter.contracts.writing import *  # noqa: F401,F403

# Nomi riservati: un nome esportato uguale a un sottomodulo ne oscurerebbe l'attributo.
_SUBMODULE_NAMES = frozenset(
    {"_base", "identity", "text", "structure", "writing", "runs", "registry", "schemas"}
)


def _merge_exports(modules: tuple[ModuleType, ...]) -> list[str]:
    """Unione degli ``__all__``; ``ImportError`` su un nome ripetuto o riservato."""
    owner: dict[str, str] = {}
    merged: list[str] = []
    for mod in modules:
        for name in mod.__all__:
            if name in _SUBMODULE_NAMES:
                raise ImportError(
                    f"paperhunter.contracts: {mod.__name__} esporta {name!r}, "
                    "che è il nome di un sottomodulo"
                )
            if name in owner:
                raise ImportError(
                    f"paperhunter.contracts: {name!r} esportato sia da {owner[name]} "
                    f"sia da {mod.__name__}"
                )
            owner[name] = mod.__name__
            merged.append(name)
    return merged


def _complete_forward_refs(namespace: dict[str, Any]) -> None:
    """Completa i modelli con riferimenti in avanti tra temi.

    Per ogni modello esportato non completo chiama ``model_rebuild`` con i nomi esportati; ripete
    finché qualcosa cambia (un modello può dipendere da un altro ancora incompleto). Un
    riferimento che resta non risolto non solleva qui: lo segnala il test di layout (modello non
    completo).
    """
    models = [
        obj
        for obj in namespace.values()
        if isinstance(obj, type) and issubclass(obj, BaseModel)
    ]
    for _ in range(len(models) + 1):
        pending = [m for m in models if not m.__pydantic_complete__]
        if not pending:
            return
        for model in pending:
            model.model_rebuild(_types_namespace=namespace, raise_errors=False)
        if all(not m.__pydantic_complete__ for m in pending):
            return


__all__ = _merge_exports((_base, identity, text, structure, writing, runs))

_complete_forward_refs({name: globals()[name] for name in __all__})
