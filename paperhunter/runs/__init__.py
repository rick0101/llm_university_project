"""
Run della CLI: ogni comando lascia ``output/runs/<run_id>/`` con ``manifest.json``
(``run_manifest/1``: codice, config, prompt, modelli realmente usati, spesa, esito di ogni avvio)
e ``calls.jsonl`` (``call/1``, scritto da ``paperhunter.utils.call_log``).

- ``context``: il run attivo (``start_run``, ``finish_run``, ``current``, ``record_input``,
  ``record_service``), i comandi con un run automatico (``AUTO_RUN_COMMANDS``) e gli errori che
  apertura e chiusura possono sollevare (``RUN_ERRORS``);
- ``manifest``: impronte, git in sola lettura, override senza segreti, totali di
  ``calls.jsonl``, regola degli id, regola dei link sotto la cartella dei run, scrittura
  atomica;
- ``checkpoints``: i checkpoint del run in ``output/runs/<run_id>/checkpoints/``
  (``checkpoint/1``), la regola della ripresa e il negozio attivo letto da pipeline e Writer.
"""

from paperhunter.runs.context import (
    AUTO_RUN_COMMANDS,
    RUN_ERRORS,
    RunContext,
    RunNotResumable,
    current,
    finish_run,
    record_input,
    record_service,
    start_run,
)

__all__ = [
    "AUTO_RUN_COMMANDS",
    "RUN_ERRORS",
    "RunContext",
    "RunNotResumable",
    "current",
    "finish_run",
    "record_input",
    "record_service",
    "start_run",
]
