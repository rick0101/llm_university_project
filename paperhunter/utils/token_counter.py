"""Stima dei token di un testo.

Il conteggio è approssimato: circa 4 caratteri per token nel testo inglese accademico.
"""

from __future__ import annotations

import math


# ---------------------------------------------------------------------------
# Costanti
# ---------------------------------------------------------------------------

# Rapporto medio caratteri-per-token per modelli Gemini/GPT.
# Gemini usa SentencePiece; ~4 char/token è un'approssimazione conservativa
# per testo inglese accademico (con formule, citazioni, ecc.).
CHARS_PER_TOKEN: float = 4.0


# ---------------------------------------------------------------------------
# Funzioni base
# ---------------------------------------------------------------------------

def estimate_tokens(text: str, chars_per_token: float = CHARS_PER_TOKEN) -> int:
    """Stima il numero di token per un testo.

    Args:
        text: Il testo da stimare.
        chars_per_token: Rapporto caratteri/token (default: 4.0).

    Returns:
        Numero stimato di token (arrotondato per eccesso).
    """
    if not text:
        return 0
    return math.ceil(len(text) / chars_per_token)
