"""Il JSON che c'è nella risposta di un modello."""

from __future__ import annotations

import json
import re
from typing import Any


def parsed(answer: str, start: str | re.Pattern[str]) -> dict[str, Any]:
    """L'oggetto JSON che comincia dove c'è ``start``, o se no alla prima graffa: attorno può
    esserci altro.

    Raises:
        ValueError: non c'è, non è JSON, o ha mezzo carattere (``whole``).
    """
    found = re.search(start, answer) or re.search(r"\{", answer)
    if not found:
        raise ValueError("there is no object in it")
    try:
        data, _ = json.JSONDecoder(strict=False).raw_decode(answer, found.start())
        return whole(data)
    except RecursionError as exc:
        raise ValueError("it is too deeply nested") from exc


def whole(data: Any) -> Any:
    """``data``, se ogni suo testo si può scrivere: in JSON può esserci mezzo carattere
    (``"\\ud835"``), che non si può né salvare né rimandare a un modello.

    Raises:
        ValueError: ce n'è uno.
    """
    json.dumps(data, ensure_ascii=False).encode()
    return data
