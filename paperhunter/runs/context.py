"""
Contesto del run della CLI: ``output/runs/<run_id>/`` con ``manifest.json`` (``run_manifest/1``)
e ``calls.jsonl`` (lo scrive ``call_log``).

Uso da ``main``: ``start_run(...)`` prima del comando, ``finish_run(exit_code)`` dopo; entrambi
sollevano solo ``RUN_ERRORS``. I comandi aggiungono dati con ``record_input`` e
``record_service``, che senza un run attivo non fanno nulla e non sollevano mai. Il manifest si
riscrive (in modo atomico) all'avvio, a ogni dato nuovo e alla fine.

Con ``strict`` (``write --resume <run_id>``) si riapre esattamente il run chiesto: se non
esiste, se il suo manifest non è un ``run_manifest/1`` di quella cartella o se un'impronta è
cambiata, ``start_run`` solleva ``RunNotResumable`` senza creare nulla (niente ``<id>.<n>``).

Un run nuovo prende la sua cartella con ``mkdir`` esclusivo: se esiste già (anche vuota, o
presa un attimo prima da un altro processo) non è sua. Un id automatico non riprende mai: se è
già preso se ne estrae un altro. Lo stesso ``--run-id`` con le stesse impronte
(byte del file di config, config effettiva senza segreti, prompt) riprende il run e aggiunge un
avvio a ``starts``. Se un'impronta cambia, o nella cartella c'è altro (un manifest illeggibile o di
un altro formato, la copia di un altro run, un ``calls.jsonl`` senza manifest, niente),
il run diventa ``<id>.<n>`` con ``parent_run_id``: un manifest di un altro run non si riscrive
mai. Due processi che riprendono insieme lo stesso run non si escludono (nessun lock): ognuno
riscrive il manifest intero e vince l'ultima scrittura, con gli avvii dell'altro persi dal
manifest (le righe di ``calls.jsonl`` restano tutte).
"""

from __future__ import annotations

import copy
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

import yaml

from paperhunter.errors import PaperHunterError
from paperhunter.models import RunManifest
from paperhunter.runs import manifest as _m
from paperhunter.utils import call_log

logger = logging.getLogger("paperhunter.runs")

# Comandi con un run automatico; gli altri (stats, cleanup, checkpoint, reset, usage) solo con
# --run-id.
AUTO_RUN_COMMANDS = frozenset(
    {"search", "ingest", "resolve", "index", "cards", "map", "outline", "write", "query", "export"}
)

# Errori di start_run e finish_run: disco o cartella (OSError), manifest non valido o non
# scrivibile (ValueError, ValidationError compreso), nessun id libero o run da riprendere che
# non si riapre (RuntimeError, RunNotResumable compreso).
RUN_ERRORS: tuple[type[Exception], ...] = (OSError, ValueError, RuntimeError)


class RunNotResumable(RuntimeError):
    """Il run chiesto con ``strict`` non esiste o non si riapre con le stesse impronte."""

_current: Optional[RunContext] = None


def _settings():
    from paperhunter import config

    return config.settings  # letto ogni volta: --config lo sostituisce con reload_settings


class RunContext:
    """Stato di un run attivo: cartella, manifest in memoria e config del solo file."""

    def __init__(self, run_dir: Path, data: dict[str, Any],
                 file_flat: Optional[dict[str, Any]]) -> None:
        self.run_dir = Path(run_dir)
        self._data = data
        self._file_flat = file_flat
        self.call_log: Optional[call_log.CallLog] = None

    @property
    def path(self) -> Path:
        return self.run_dir / _m.MANIFEST_NAME

    @property
    def run_id(self) -> str:
        return str(self._data["run_id"])

    def _update(self, change: Callable[[dict[str, Any]], None]) -> RunManifest:
        """Applica ``change`` a una copia, ricalcola override e totali, valida e scrive.

        Il manifest in memoria cambia solo se la copia è valida e scritta.
        """
        data = copy.deepcopy(self._data)
        change(data)
        start = data["starts"][-1]
        start["overrides"] = _m.compute_overrides(
            _m.flatten_settings(_settings()), self._file_flat
        )
        data.update(_m.calls_totals(self.run_dir / _m.CALLS_NAME))
        manifest = RunManifest.from_dict(data)
        _m.write_manifest(self.path, manifest)
        self._data = data
        return manifest

    def write(self) -> RunManifest:
        return self._update(lambda data: None)

    def record_input(self, name: str, path: Path) -> None:
        """Registra il sha256 dei byte di un file letto dal comando (es. l'outline di write)."""
        digest = _m.sha256_file(path)
        if digest is None:
            raise OSError(f"input non leggibile: {path}")
        self._update(lambda data: data["starts"][-1]["inputs"].__setitem__(name, digest))

    def record_service(self, name: str, version: str) -> None:
        """Registra la versione di un servizio esterno che ha risposto (es. GROBID)."""
        self._update(lambda data: data["starts"][-1]["services"].__setitem__(name, version))

    def finish(self, exit_code: int) -> RunManifest:
        """Chiude l'avvio (``ended_at``, ``exit_code``) e avvisa su modelli e spesa."""

        def close(data: dict[str, Any]) -> None:
            data["starts"][-1]["ended_at"] = _m.now_utc()
            data["starts"][-1]["exit_code"] = int(exit_code)

        manifest = self._update(close)
        for entry in manifest.models:
            if entry.mismatch:
                logger.warning(
                    "Modello effettivo diverso dal richiesto: %s -> %s (%s)",
                    entry.requested, entry.effective, entry.provider,
                )
        if manifest.calls.without_cost:
            logger.warning(
                "%d chiamate senza costo: la spesa nel manifest è un limite inferiore.",
                manifest.calls.without_cost,
            )
        return manifest


def current() -> Optional[RunContext]:
    """Il run attivo in questo processo, o None."""
    return _current


def _claim(run_dir: Path) -> bool:
    """Prende la cartella in modo atomico: True se l'ha creata questa chiamata, False se il
    nome esisteva già (cartella anche vuota, file o link)."""
    try:
        run_dir.mkdir()
    except FileExistsError:
        return False
    return True


def _resumable(run_dir: Path, candidate: str, requested: str,
               identity: dict[str, Any]) -> Optional[RunManifest]:
    """Il manifest da riprendere nella cartella esistente ``run_dir``, o None se è d'altri.

    Si riprende solo un ``run_manifest/1`` di questa cartella (``run_id`` = nome: una copia di
    un altro run è d'altri) con le stesse impronte; un ``<id>.<n>`` solo se deriva dall'id
    chiesto (``parent_run_id``). Un link non si segue: le scritture restano nella cartella dei
    run.
    """
    if run_dir.is_symlink():
        return None
    existing = _m.read_manifest(run_dir / _m.MANIFEST_NAME)
    if existing is None or existing.run_id != candidate:
        return None
    if candidate != requested and existing.parent_run_id != requested:
        return None
    if any(getattr(existing, key) != value for key, value in identity.items()):
        return None
    return existing


def _resolve(base: Path, requested: str,
             identity: dict[str, Any]) -> tuple[str, Path, Optional[RunManifest]]:
    """(id, cartella, manifest da riprendere o None) per l'id chiesto.

    Con None la cartella è nuova e l'ha creata questa chiamata (``_claim``).
    """
    base.mkdir(parents=True, exist_ok=True)
    for candidate in _m.candidate_run_ids(requested):
        run_dir = base / candidate
        if _claim(run_dir):
            return candidate, run_dir, None
        existing = _resumable(run_dir, candidate, requested, identity)
        if existing is not None:
            return candidate, run_dir, existing
    raise RuntimeError(f"nessun id libero per il run {requested!r}")


def _resolve_strict(base: Path, requested: str,
                    identity: dict[str, Any]) -> tuple[str, Path, RunManifest]:
    """(id, cartella, manifest) del run ``requested`` da riprendere così com'è.

    Non crea nulla: ``RunNotResumable`` se la cartella non è una cartella vera (non c'è, o è un
    link: ``base`` si segue, la cartella del run no), se il manifest non è un ``run_manifest/1``
    di questa cartella, o se un'impronta è cambiata.
    """
    run_dir = base / requested
    problem = _m.dir_problem(run_dir)
    if problem is not None:
        raise RunNotResumable(f"il run {requested!r} in {base}: {problem}")
    existing = _resumable(run_dir, requested, requested, identity)
    if existing is None:
        manifest = _m.read_manifest(run_dir / _m.MANIFEST_NAME)
        if manifest is None or manifest.run_id != requested:
            reason = "manifest run_manifest/1 assente, illeggibile o di un altro run"
        else:
            changed = [k for k, v in identity.items() if getattr(manifest, k) != v]
            reason = f"impronte cambiate dal run ({', '.join(changed)})"
        raise RunNotResumable(f"il run {requested!r} non si riapre: {reason}")
    return requested, run_dir, existing


def _resolve_auto(base: Path, command: str) -> tuple[str, Path, None]:
    """(id, cartella, None) per un run automatico: un id nuovo a ogni tentativo, mai un run
    da riprendere (due comandi con lo stesso id casuale restano due run)."""
    base.mkdir(parents=True, exist_ok=True)
    for _ in range(100):
        candidate = _m.auto_run_id(command)
        run_dir = base / candidate
        if _claim(run_dir):
            return candidate, run_dir, None
    raise RuntimeError(f"nessun id automatico libero per {command!r}")


def _remove_if_empty(run_dir: Path) -> None:
    """Toglie una cartella creata da questo avvio se è rimasta vuota (temporanei del manifest
    a parte, che si tolgono con lei); se c'è altro, o qualcosa non riesce, la lascia."""
    try:
        entries = list(run_dir.iterdir())
        if any(not _m.is_manifest_leftover(p.name) for p in entries):
            return
        for p in entries:
            p.unlink()
        run_dir.rmdir()
    except OSError:
        pass


def start_run(
    *,
    command: str,
    argv: list[str],
    requested_id: Optional[str] = None,
    config_path: Optional[Path] = None,
    strict: bool = False,
) -> RunContext:
    """Apre (o riprende) il run: cartella, ``calls.jsonl`` attivo, poi il manifest iniziale.

    Senza ``requested_id`` l'id è automatico (``<comando>-<UTC>-<4 esadecimali>``) e il run è
    sempre nuovo. Con ``strict`` (serve ``requested_id``) si riprende solo quel run, identico,
    o si solleva ``RunNotResumable`` senza creare nulla. Se qualcosa
    non riesce solleva uno dei ``RUN_ERRORS`` lasciando le cose come prima: ``calls.jsonl``
    spento e la cartella creata qui tolta se è rimasta vuota.
    """
    global _current
    import paperhunter
    from paperhunter import config

    settings = _settings()
    config_file = Path(config_path) if config_path else config.default_config_path()
    try:
        # senza --config: None, così un config.yaml di default assente resta «solo default»
        file_flat: Optional[dict[str, Any]] = _m.flatten_settings(
            config.load_file_settings(Path(config_path) if config_path else None, settings.corpus)
        )
    except (OSError, ValueError, yaml.YAMLError) as exc:
        # il file da solo non è una config valida (o non si rilegge): override ignoti
        logger.warning("Override non calcolabili: %s non è valido da solo (%s)",
                       config_file, type(exc).__name__)
        file_flat = None
    identity = {
        "config_sha256": _m.sha256_file(config_file) if config_file.is_file() else None,
        "settings_sha256": _m.settings_sha256(_m.flatten_settings(settings)),
        "prompts_sha256": _m.sha256_tree(_m.PROMPTS_DIR),
    }
    env_names = _m.env_var_names(list(type(settings).model_fields))
    start = {
        "at": _m.now_utc(),
        "command": _m.safe_argv(argv),
        "version": paperhunter.__version__,
        "git": _m.git_info(_m.PROJECT_ROOT),
        "overrides": None,
        "inputs": {},
        "services": {},
        "ended_at": None,
        "exit_code": None,
    }
    base = Path(settings.output.base_dir) / "runs"
    if strict:
        if not requested_id:
            raise RunNotResumable("serve l'id del run da riprendere")
        requested = requested_id
        run_id, run_dir, existing = _resolve_strict(base, requested, identity)
    elif requested_id:
        requested = requested_id
        run_id, run_dir, existing = _resolve(base, requested, identity)
    else:
        run_id, run_dir, existing = _resolve_auto(base, command)
        requested = run_id
    log = call_log.configure(run_id, run_dir / _m.CALLS_NAME, default_stage=command or "run")
    try:
        if existing is not None:
            data = existing.to_dict()
            data["starts"].append(start)
            data["env_var_names"] = sorted(set(data["env_var_names"]) | set(env_names))
        else:
            data = {
                "schema": RunManifest.SCHEMA,
                "run_id": run_id,
                "parent_run_id": requested if run_id != requested else None,
                **identity,
                "env_var_names": env_names,
                "timezone": time.tzname[0] or "UTC",
                "models": [],
                "calls": {"rows": 0, "without_cost": 0},
                "cost": 0,
                "starts": [start],
            }
        ctx = RunContext(run_dir, data, file_flat)
        ctx.call_log = log
        ctx.write()
    except BaseException:
        if call_log.active() is log:
            call_log.deactivate()
        if existing is None:
            _remove_if_empty(run_dir)
        raise
    if run_id != requested:
        logger.warning(
            "Run %s: la cartella è d'altri (config, impostazioni o prompt diversi, un altro "
            "documento, la copia di un altro run o una cartella senza manifest); si usa %s",
            requested, run_id,
        )
    _current = ctx
    return ctx


def finish_run(exit_code: int) -> Optional[RunManifest]:
    """Chiude il run attivo (se c'è) e spegne il suo ``calls.jsonl``."""
    global _current
    ctx, _current = _current, None
    if ctx is None:
        return None
    try:
        return ctx.finish(exit_code)
    finally:
        if ctx.call_log is not None and call_log.active() is ctx.call_log:
            call_log.deactivate()


def record_input(name: str, path: Path) -> None:
    """sha256 di un file letto dal comando nel run attivo; nessun effetto senza run."""
    ctx = _current
    if ctx is None:
        return
    try:
        ctx.record_input(name, Path(path))
    # Anche un tipizzato: il manifest non deve mai cambiare l'esito del comando.
    except (PaperHunterError, Exception) as exc:
        logger.warning("Manifest del run non aggiornato (input %s): %s", name, exc)


def record_service(name: str, version: str) -> None:
    """Versione di un servizio esterno nel run attivo; nessun effetto senza run."""
    ctx = _current
    if ctx is None:
        return
    try:
        ctx.record_service(name, version)
    # Anche un tipizzato: il manifest non deve mai cambiare l'esito del comando.
    except (PaperHunterError, Exception) as exc:
        logger.warning("Manifest del run non aggiornato (servizio %s): %s", name, exc)
