"""Errori tipizzati di PaperHunter e codice d'uscita della CLI.

Un guasto che deve fermare il comando si solleva come sottoclasse di ``PaperHunterError``; la CLI
(``paperhunter.main.run``) esce con ``exit_code`` della classe e lo scrive nel manifest del run.

Tabella dei codici d'uscita:

====  =====================================================================================
0     comando riuscito
1     errore non tipizzato, oppure comando rifiutato o fallito (run non aperto, ripresa
      rifiutata, pipeline FAILED, voci non elaborate)
2     uso o configurazione: argomenti (argparse), ``ConfigError`` (config, outline)
3     servizio o indice non disponibile: ``InfraError``
4     dati non validi: ``DataError``
5     tetto di spesa raggiunto: ``BudgetExhausted``
130   interrotto dall'utente (Ctrl-C, ``kill``)
====  =====================================================================================

Regola del package (``tests/test_no_fail_open.py``): un ``except Exception`` che non rilancia
ha prima, nello stesso ``try``, un ramo su ``PaperHunterError`` che rilancia; così un errore
tipizzato arriva alla CLI. Fanno eccezione solo i punti dichiarati nel test (``TYPED_SWALLOW``:
lettura dei componenti di ``stats``, aggiornamenti del manifest del run, un distruttore). Chi
vuole degradare su un guasto lo fa con un ``except`` stretto sul tipo.

Modulo foglia: non importa nulla del package.
"""

from __future__ import annotations

__all__ = [
    "PaperHunterError",
    "ConfigError",
    "InfraError",
    "LLMUnavailable",
    "EmbeddingError",
    "GrobidUnavailable",
    "RetrievalUnavailable",
    "IndexNotReady",
    "DataError",
    "CatalogError",
    "ContractViolation",
    "BudgetExhausted",
    "Partial",
    "Incomplete",
    "EXIT_OK",
    "EXIT_ERROR",
    "EXIT_INTERRUPTED",
    "exit_code_for",
]

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_INTERRUPTED = 130


class Partial(int):
    """Il codice d'uscita di un comando finito, ma non per tutti i documenti: ``prepare`` va avanti
    con gli altri. Lo stesso numero senza questo tipo è un guasto, e lo ferma."""


class PaperHunterError(Exception):
    """Base degli errori tipizzati: un guasto che ferma il comando."""

    exit_code: int = EXIT_ERROR


class ConfigError(PaperHunterError, ValueError):
    """Configurazione o input dell'utente non validi (config, opzioni, outline)."""

    exit_code = 2


class InfraError(PaperHunterError):
    """Servizio o indice non disponibile: si riprova dopo averlo ripristinato."""

    exit_code = 3


class LLMUnavailable(InfraError):
    """LLM non raggiungibile o in errore dopo i tentativi previsti."""


class EmbeddingError(InfraError):
    """Modello di embedding non caricabile o in errore."""


class GrobidUnavailable(InfraError):
    """GROBID non raggiungibile (server giù, timeout, 5xx)."""


class RetrievalUnavailable(InfraError):
    """Vector store o retriever non utilizzabili (store bloccato, query fallita)."""


class IndexNotReady(InfraError):
    """Indice assente o vuoto: va costruito prima."""


class DataError(PaperHunterError):
    """Dati non validi o incoerenti (catalogo, contratti, citazioni)."""

    exit_code = 4


class CatalogError(DataError):
    """Catalogo dei lavori o metadati bibliografici non coerenti."""


class ContractViolation(DataError):
    """Documento che non rispetta il suo contratto."""


class Incomplete(DataError):
    """Comando finito, ma non per tutti i documenti (``Partial``)."""

    exit_code = Partial(DataError.exit_code)


class BudgetExhausted(PaperHunterError):
    """Tetto di spesa del run raggiunto."""

    exit_code = 5


def exit_code_for(exc: BaseException) -> int:
    """Codice d'uscita per un'eccezione: quello della classe se tipizzata, altrimenti 1."""
    if isinstance(exc, PaperHunterError):
        return exc.exit_code
    if isinstance(exc, KeyboardInterrupt):
        return EXIT_INTERRUPTED
    return EXIT_ERROR
