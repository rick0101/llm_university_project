"""Nomi dei comandi della CLI (modulo foglia: non importa nulla del package).

``paperhunter.main`` ha un gestore per ciascuno; ``budget.commands`` di config.yaml ammette solo
questi (``paperhunter.config``).
"""

REMOVED_COMMANDS = frozenset({"summarize"})
"""Comandi che non ci sono più: un config vecchio può ancora nominarli."""

CLI_COMMANDS = frozenset(
    {"search", "ingest", "index", "write", "query", "stats", "export", "cleanup",
     "checkpoint", "reset", "usage", "corpus", "resolve", "cards", "map", "outline", "prepare"}
)
