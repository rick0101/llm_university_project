"""
Checkpoint di un run: ``output/runs/<run_id>/checkpoints/``.

Ogni checkpoint è un documento ``checkpoint/1`` (``RunCheckpoint``), in un file suo:
- ``<seq>-pipeline-<nodo>.json``: lo stato della pipeline dopo il nodo completato (plan, write,
  verify, assemble), con la fase dello stato; se verify si ferma a metà, un altro ``write`` con
  ciò che ha già giudicato;
- ``<seq>-section.json``: una sezione nuova scritta dal Writer.

``seq`` (almeno 6 cifre) è l'ordine nel run, assegnato alla scrittura: la ripresa segue quello,
mai l'orario dei file. La busta porta la chiave (``CheckpointKey``): hash del piano (l'outline
dello stato in JSON canonico), hash del manifest dell'indice dei passaggi (null se manca: dice che
cosa c'è nell'indice, e rifatto uguale è lo stesso) e modelli della config (``config_models``). Un
file nasce con un nome nuovo (link esclusivo da un temporaneo): un checkpoint esistente non si
riscrive mai.

Regole d'uso (``main.cmd_write`` e ``agents.pipeline``):
- ``write`` senza ``--resume`` non legge alcun checkpoint; in un run riaperto svuota prima la
  cartella (``CheckpointStore.clear``), e se le cartelle non sono vere non parte;
- ``write --resume <run_id>`` passa da ``prepare_resume``, che rifiuta (``ResumeRefused``) un run
  senza checkpoint validi della pipeline, con soli checkpoint FAILED, o con un checkpoint il cui
  piano, indice o modelli differiscono da quelli attuali; altrimenti dà l'ultimo checkpoint della
  pipeline non FAILED (un FAILED non è mai un run completato);
- solo in ripresa il Writer riusa le sezioni del run con la stessa chiave (``load_sections``).

Un file con il nome di un checkpoint che non è un ``checkpoint/1`` valido di questo run
(illeggibile, troncato, di un altro run, nome e busta in disaccordo, un link, una cartella) non
si usa mai: si segnala e si salta, senza errori. Cancellazioni (``clear``, ``delete_sections``)
solo dei nomi dei checkpoint e dei loro temporanei, dentro la cartella del run: una voce che non
si toglie si segnala e si salta.

Link (``manifest.dir_problem``): la cartella dei run (``<output.base_dir>/runs``) è
configurazione e si segue anche se è un link (i run possono stare su un altro disco); sotto di lei
nulla si segue. Una cartella di run che è un link si salta e si segnala (``run_dirs``) o si
rifiuta (``locate_run``); se la cartella del run o ``checkpoints/`` non sono cartelle vere,
lettura, scrittura e cancellazione si rifiutano con ``CheckpointDirError``; un file di checkpoint
che è un link non si legge mai (se ne toglie solo il link).

I testi si scrivono sempre in UTF-8: i surrogati solitari (testo non UTF-8 arrivato nello stato)
diventano U+FFFD prima dell'hash del piano e della scrittura (``plain_json``).

Il negozio attivo (``activated``/``active``) è quello del comando in corso: la pipeline lo
attiva per la durata dell'esecuzione, il Writer lo legge. Due processi sullo stesso run non sono
supportati (come per il manifest).
"""

from __future__ import annotations

import contextlib
import copy
import datetime as _dt
import hashlib
import json
import logging
import os
import re
import secrets
import stat
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from paperhunter.models import CheckpointKey, RunCheckpoint
from paperhunter.runs.manifest import (
    DIR_LINK,
    DIR_MISSING,
    dir_problem,
    is_valid_run_id,
    sha256_file,
)

logger = logging.getLogger("paperhunter.runs")

CHECKPOINTS_DIR = "checkpoints"
KIND_PIPELINE = "pipeline"
KIND_SECTION = "section"
FAILED_PHASE = "failed"
# Nome di un checkpoint: ordine, poi ``pipeline-<nodo>`` o ``section``.
_FILE_RE = re.compile(r"([0-9]{6,})-(?:pipeline-([a-z][a-z0-9_]{0,63})|section)\.json")
_NODE_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")
_TMP_PREFIX = ".checkpoint."
_TMP_SUFFIX = ".tmp"
_SURROGATE_RE = re.compile("[\ud800-\udfff]")


class ResumeRefused(Exception):
    """Ripresa rifiutata prima di eseguire qualunque nodo (la CLI esce con 1)."""


class CheckpointDirError(OSError):
    """La cartella del run o ``checkpoints/`` non sono cartelle vere (un link, un file): i
    checkpoint non si leggono, non si scrivono e non si cancellano attraverso di loro."""


def _settings():
    from paperhunter import config

    return config.settings  # letto ogni volta: --config lo sostituisce con reload_settings


def _now_utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _scrub(value: Any) -> Any:
    """``value`` con i surrogati solitari di ogni stringa (chiavi comprese) sostituiti da
    U+FFFD."""
    if isinstance(value, str):
        return _SURROGATE_RE.sub("\ufffd", value)
    if isinstance(value, dict):
        return {_scrub(k): _scrub(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub(v) for v in value]
    return value


def plain_json(value: Any) -> Any:
    """``value`` come lo rilegge un file JSON (``json.dumps(..., default=str)``, ordine delle
    chiavi conservato), con i surrogati solitari (testo non UTF-8) sostituiti da U+FFFD in ogni
    stringa, chiavi comprese: il file si scrive sempre in UTF-8 e ``from_json`` lo rilegge. Una
    coppia di surrogati diventa il suo carattere."""
    return _scrub(json.loads(json.dumps(value, default=str)))


def plan_sha256(outline: Any) -> str:
    """sha256 del piano: l'outline dello stato (lista di sezioni) in JSON canonico (chiavi
    ordinate, separatori compatti, Unicode letterale); un outline assente vale una lista vuota."""
    text = json.dumps(plain_json(outline or []), sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def index_sha256() -> Optional[str]:
    """sha256 del manifest dell'indice dei passaggi; None se l'indice non c'è."""
    from paperhunter.indexing import vector_index

    return sha256_file(vector_index.manifest_path(vector_index.collection_name()))



def config_models(settings: Any = None) -> dict[str, str]:
    """Provider e modelli della config, come li sceglie ``llm_factory``: chi fa il piano di una
    sezione, chi scrive il corpo e chi le parti che parlano di tutto, chi corregge, chi giudica, e
    l'embedding (provider e modello)."""
    from paperhunter.llm.roles import EMBEDDING_ROLE, critics, model_for_role

    s = settings if settings is not None else _settings()
    models: dict[str, Any] = {"provider": s.llm_provider}
    for role in ("planner", "writer", "lead_writer", "reviser", *critics(s)):
        models[role] = model_for_role(role, s)
    models["embedding_provider"] = s.embedding.provider
    models["embedding"] = model_for_role(EMBEDDING_ROLE, s)
    return {name: str(value) for name, value in models.items()}


@dataclass(frozen=True)
class Entry:
    """Un file con il nome di un checkpoint: la busta letta, o il motivo per cui non vale."""

    path: Path
    seq: int
    checkpoint: Optional[RunCheckpoint]
    problem: Optional[str] = None


def _is_checkpoint_name(name: str) -> bool:
    return _FILE_RE.fullmatch(name) is not None


def _is_tmp_name(name: str) -> bool:
    return name.startswith(_TMP_PREFIX) and name.endswith(_TMP_SUFFIX)


def _next_seq(names: Iterable[str]) -> int:
    """Il primo ordine libero: il massimo dei nomi dei checkpoint (validi o no) più uno."""
    seqs = [int(m.group(1)) for name in names if (m := _FILE_RE.fullmatch(name)) is not None]
    return max(seqs, default=0) + 1


def _listdir(directory: Path) -> list[str]:
    """I nomi nella cartella ``checkpoints/`` di un run; [] se non c'è.

    ``CheckpointDirError`` se c'è ma non è una cartella vera (un link non si segue mai) o non si
    legge.
    """
    problem = dir_problem(directory)
    if problem == DIR_MISSING:
        return []
    if problem is not None:
        raise CheckpointDirError(f"{directory}: {problem}")
    try:
        return sorted(os.listdir(directory))
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise CheckpointDirError(
            f"{directory}: non leggibile ({type(exc).__name__})") from exc


def _file_problem(path: Path) -> Optional[str]:
    """None se ``path`` è un file vero (``lstat``); altrimenti perché non si legge."""
    try:
        mode = os.lstat(path).st_mode
    except OSError as exc:
        return f"non leggibile ({type(exc).__name__})"
    if stat.S_ISLNK(mode):
        return "non è un file (è un link: non si segue)"
    if not stat.S_ISREG(mode):
        return "non è un file"
    return None


def _read_file(path: Path) -> bytes:
    """I byte di un file vero, aperto senza seguire un link né fermarsi su una FIFO."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with open(os.open(path, flags), "rb") as fh:
        if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
            raise OSError(f"{path.name}: non è un file")
        return fh.read()


def _read_entry(path: Path, run_id: str) -> Entry:
    match = _FILE_RE.fullmatch(path.name)
    assert match is not None
    seq = int(match.group(1))
    problem = _file_problem(path)
    if problem is not None:
        return Entry(path, seq, None, problem)
    try:
        cp = RunCheckpoint.from_json(_read_file(path))
    except (OSError, ValueError, RecursionError) as exc:
        return Entry(path, seq, None, f"non è un checkpoint/1 valido ({type(exc).__name__})")
    node = match.group(2)
    if cp.run_id != run_id:
        return Entry(path, seq, None, f"di un altro run ({cp.run_id})")
    if cp.seq != seq:
        return Entry(path, seq, None, "ordine del nome diverso da quello della busta")
    if (cp.kind == KIND_PIPELINE) != (node is not None) or (node is not None and cp.unit != node):
        return Entry(path, seq, None, "tipo o nodo del nome diversi da quelli della busta")
    return Entry(path, seq, cp)


def read_entries(directory: Path, run_id: str) -> list[Entry]:
    """I file con il nome di un checkpoint in ``directory`` (la cartella ``checkpoints/`` di un
    run), in ordine di ``seq``; [] se la cartella manca.

    ``CheckpointDirError`` se ``directory`` non è una cartella vera (un link non si segue). Una
    voce che non vale (anche una cartella o un link) è nell'elenco con il suo ``problem``.
    """
    directory = Path(directory)
    entries = [_read_entry(directory / name, run_id) for name in _listdir(directory)
               if _is_checkpoint_name(name)]
    return sorted(entries, key=lambda e: (e.seq, e.path.name))


@dataclass(frozen=True)
class ResumePoint:
    """Il checkpoint della pipeline da cui riprendere e il suo file."""

    path: Path
    checkpoint: RunCheckpoint


class CheckpointStore:
    """I checkpoint di un run, con la chiave attuale (indice e modelli calcolati all'apertura).

    ``resuming``: il comando riprende il run (il Writer può riusare le sezioni con la stessa
    chiave); ``saving``: il comando scrive checkpoint nuovi.
    """

    def __init__(self, run_dir: Path, run_id: str, *, index_sha256: Optional[str],
                 models: Mapping[str, str], resuming: bool = False,
                 saving: bool = True) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self.index_sha256 = index_sha256
        self.models = dict(models)
        self.resuming = resuming
        self.saving = saving
        # voci che l'ultima cancellazione non ha tolto (nomi dei file)
        self.skipped: list[str] = []

    @classmethod
    def for_run(cls, run_dir: Path, run_id: str, *, resuming: bool = False,
                saving: bool = True) -> CheckpointStore:
        """Il negozio del run con indice e modelli di adesso."""
        return cls(run_dir, run_id, index_sha256=index_sha256(), models=config_models(),
                   resuming=resuming, saving=saving)

    @property
    def directory(self) -> Path:
        return self.run_dir / CHECKPOINTS_DIR

    def key_for(self, outline: Any) -> CheckpointKey:
        """La chiave attuale per un piano."""
        return CheckpointKey(plan_sha256=plan_sha256(outline), index_sha256=self.index_sha256,
                             models=dict(self.models))

    def _check_run_dir(self) -> None:
        """``CheckpointDirError`` se la cartella del run non è una cartella vera (un link non si
        segue: ``checkpoints/`` sarebbe altrove)."""
        problem = dir_problem(self.run_dir)
        if problem is not None:
            raise CheckpointDirError(f"cartella del run {self.run_id}: {problem}")

    def files(self) -> list[Path]:
        """I file con il nome di un checkpoint, senza leggerli; ``CheckpointDirError`` se la
        cartella del run o ``checkpoints/`` non sono cartelle vere."""
        self._check_run_dir()
        return [self.directory / name for name in _listdir(self.directory)
                if _is_checkpoint_name(name)]

    def entries(self) -> list[Entry]:
        """Le voci del run in ordine di ``seq`` (``read_entries``); ``CheckpointDirError`` se la
        cartella del run o ``checkpoints/`` non sono cartelle vere."""
        self._check_run_dir()
        return read_entries(self.directory, self.run_id)

    # ------------------------------------------------------------------ scrittura

    def _write(self, kind: str, unit: str, phase: Optional[str], key: CheckpointKey,
               data: Mapping[str, Any]) -> Path:
        """Scrive un checkpoint nuovo: temporaneo esclusivo, poi link esclusivo al nome finale
        (un nome già preso fa passare all'ordine successivo, mai una sovrascrittura).

        ``CheckpointDirError`` (nulla scritto) se la cartella del run o ``checkpoints/`` non sono
        cartelle vere.
        """
        self._check_run_dir()
        with contextlib.suppress(FileExistsError):
            self.directory.mkdir()  # creata qui, o già lì: _listdir la controlla
        unit = _scrub(unit)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        for _ in range(100):
            seq = _next_seq(_listdir(self.directory))
            suffix = f"pipeline-{unit}" if kind == KIND_PIPELINE else KIND_SECTION
            final = self.directory / f"{seq:06d}-{suffix}.json"
            envelope = RunCheckpoint.from_dict({
                "schema": RunCheckpoint.SCHEMA,
                "run_id": self.run_id,
                "seq": seq,
                "kind": kind,
                "unit": unit,
                "phase": phase,
                "saved_at": _now_utc(),
                "key": key.to_dict(),
                "data": dict(data),
            })
            payload = (envelope.to_json() + "\n").encode("utf-8")
            tmp = self.directory / f"{_TMP_PREFIX}{secrets.token_hex(8)}{_TMP_SUFFIX}"
            fd = os.open(tmp, flags, 0o666)
            try:
                with open(fd, "wb") as fh:
                    fh.write(payload)
                try:
                    os.link(tmp, final)
                except FileExistsError:
                    continue
                return final
            finally:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
        raise FileExistsError(f"nessun ordine libero in {self.directory}")

    def save_pipeline(self, node: str, state: Mapping[str, Any]) -> Path:
        """Checkpoint della pipeline: ``state`` (già serializzato) dopo il nodo ``node``."""
        if _NODE_RE.fullmatch(node) is None:
            raise ValueError(f"nome di nodo non valido: {node!r}")
        data = plain_json(dict(state))
        phase = data.get("current_phase")
        path = self._write(KIND_PIPELINE, node, phase if phase else None,
                           self.key_for(data.get("outline")), data)
        logger.info("Checkpoint salvato: %s/%s", self.run_id, path.name)
        return path

    def save_section(self, section_key: str, section: Mapping[str, Any], outline: Any) -> Path:
        """Checkpoint di una sezione scritta, con il piano dello stato che l'ha prodotta."""
        path = self._write(KIND_SECTION, section_key, None, self.key_for(outline),
                           plain_json(dict(section)))
        logger.info("[checkpoint] Sezione '%s' salvata → %s/%s", section_key, self.run_id,
                    path.name)
        return path

    # ------------------------------------------------------------------ lettura

    def load_sections(self, outline: Any) -> dict[str, dict[str, Any]]:
        """Sezioni del run con la chiave attuale per ``outline`` (per sezione quella con l'ordine
        più alto); vuoto se il comando non riprende il run o se le cartelle non sono vere."""
        if not self.resuming:
            return {}
        key = self.key_for(outline)
        try:
            entries = self.entries()
        except CheckpointDirError as exc:
            logger.warning("Sezioni del run non lette: %s", exc)
            return {}
        latest: dict[str, RunCheckpoint] = {}
        for entry in entries:
            cp = entry.checkpoint
            if cp is not None and cp.kind == KIND_SECTION and cp.key == key:
                latest[cp.unit] = cp
        return {unit: copy.deepcopy(cp.data) for unit, cp in latest.items()}

    # ------------------------------------------------------------------ cancellazione

    def _remove(self, paths: list[Path]) -> int:
        """Toglie i file ``paths`` (di un link solo il link, mai il file a cui punta); una voce
        che non si toglie (una cartella, un errore del disco) si segnala, si salta e finisce in
        ``self.skipped`` (chi cancella per l'utente esce poi con 1)."""
        removed = 0
        self.skipped = []
        for path in paths:
            try:
                if stat.S_ISDIR(os.lstat(path).st_mode):
                    logger.warning("Checkpoint %s/%s non tolto: è una cartella",
                                   self.run_id, path.name)
                    self.skipped.append(path.name)
                    continue
                path.unlink()
                removed += 1
            except FileNotFoundError:
                pass
            except OSError as exc:
                logger.warning("Checkpoint %s/%s non tolto (%s: %s)", self.run_id, path.name,
                               type(exc).__name__, exc)
                self.skipped.append(path.name)
        return removed

    def clear(self) -> int:
        """Toglie tutti i checkpoint del run (e i temporanei rimasti); la cartella resta.

        ``CheckpointDirError`` (nulla tolto) se la cartella del run o ``checkpoints/`` non sono
        cartelle vere.
        """
        self._check_run_dir()
        return self._remove([self.directory / name for name in _listdir(self.directory)
                             if _is_checkpoint_name(name) or _is_tmp_name(name)])

    def delete_sections(self, section_key: str) -> int:
        """Toglie i checkpoint validi della sezione ``section_key`` (mai quelli della
        pipeline); ``CheckpointDirError`` come ``clear``."""
        return self._remove([e.path for e in self.entries()
                             if e.checkpoint is not None and e.checkpoint.kind == KIND_SECTION
                             and e.checkpoint.unit == section_key])


def last_point(store: CheckpointStore) -> tuple[ResumePoint, list[tuple[Path, RunCheckpoint]]]:
    """L'ultimo checkpoint della pipeline non FAILED del run, e tutti i suoi checkpoint validi.

    Solleva ``ResumeRefused`` se il run non ha checkpoint validi della pipeline, se sono tutti
    FAILED, o se il piano di quello scelto non è quello del suo stato. I file non validi si
    segnalano e non si usano; se la cartella del run o ``checkpoints/`` non sono cartelle vere
    (``CheckpointDirError``) si rifiuta.
    """
    try:
        entries = store.entries()
    except CheckpointDirError as exc:
        raise ResumeRefused(f"checkpoint non letti: {exc}") from exc
    for entry in entries:
        if entry.checkpoint is None:
            logger.warning("Checkpoint ignorato %s: %s", entry.path.name, entry.problem)
    valid = [(e.path, e.checkpoint) for e in entries if e.checkpoint is not None]
    pipeline = [(p, cp) for p, cp in valid if cp.kind == KIND_PIPELINE]
    if not pipeline:
        raise ResumeRefused(f"il run {store.run_id} non ha checkpoint della pipeline")
    usable = [(p, cp) for p, cp in pipeline if cp.phase != FAILED_PHASE]
    if not usable:
        raise ResumeRefused(f"il run {store.run_id} ha solo checkpoint FAILED")
    path, point = max(usable, key=lambda item: item[1].seq)
    plan = point.key.plan_sha256
    if plan_sha256(point.data.get("outline")) != plan:
        raise ResumeRefused(f"{path.name}: il piano della chiave non è quello del suo stato")
    return ResumePoint(path, point), valid


def prepare_resume(store: CheckpointStore) -> ResumePoint:
    """Da dove riprende il run (``last_point``), se la ripresa è ammessa.

    Solleva ``ResumeRefused`` anche se un checkpoint del run ha piano, indice o modelli diversi da
    quelli attuali (indice e modelli di ``store``, piano del checkpoint scelto).
    """
    found, valid = last_point(store)
    path, plan = found.path, found.checkpoint.key.plan_sha256
    for cp_path, cp in valid:
        if cp.key.plan_sha256 != plan:
            raise ResumeRefused(f"{cp_path.name}: piano diverso da quello di {path.name}")
        if cp.key.index_sha256 != store.index_sha256:
            raise ResumeRefused(f"{cp_path.name}: l'indice dei passaggi manca o è cambiato")
        if cp.key.models != store.models:
            changed = sorted(k for k in set(cp.key.models) | set(store.models)
                             if cp.key.models.get(k) != store.models.get(k))
            raise ResumeRefused(f"{cp_path.name}: modelli cambiati ({', '.join(changed)})")
    return found


def run_status(entries: list[Entry]) -> str:
    """Stato del run secondo i suoi checkpoint della pipeline: ``completato`` solo se l'ultimo
    è ``assemble`` e non FAILED; un FAILED non è mai completato."""
    pipeline = [e.checkpoint for e in entries
                if e.checkpoint is not None and e.checkpoint.kind == KIND_PIPELINE]
    if not pipeline:
        return "senza checkpoint della pipeline"
    last = pipeline[-1]
    if last.phase == FAILED_PHASE:
        return f"fallito ({last.unit})"
    if last.unit == "assemble":
        return "completato"
    return f"interrotto dopo {last.unit}"


# ============================================================================
# Run con checkpoint (per checkpoint, stats e reset della CLI)
# ============================================================================

def runs_base() -> Path:
    """La cartella dei run: ``<output.base_dir>/runs`` (configurazione: si segue anche se è un
    link)."""
    return Path(_settings().output.base_dir) / "runs"


def locate_run(run_id: str, base: Optional[Path] = None) -> tuple[Path, Optional[str]]:
    """(cartella, motivo) del run ``run_id`` sotto la cartella dei run (``base``, di default
    ``runs_base()``, seguita anche se è un link).

    Il motivo è None solo per una cartella vera; altrimenti dice perché il run non si usa: id non
    valido, non esiste, è un link (non si segue), non è una cartella.
    """
    base = runs_base() if base is None else Path(base)
    if not is_valid_run_id(run_id):
        return base, "id di run non valido"
    path = base / run_id
    return path, dir_problem(path)


def run_dirs(base: Optional[Path] = None) -> list[Path]:
    """Le cartelle dei run (``locate_run`` senza motivo), ordinate; un run che è un link si
    salta con un avviso."""
    base = runs_base() if base is None else Path(base)
    try:
        names = sorted(os.listdir(base))
    except OSError:
        return []
    found = []
    for name in names:
        path, problem = locate_run(name, base)
        if problem is None:
            found.append(path)
        elif problem == DIR_LINK:
            logger.warning("Run %s ignorato: %s", name, problem)
    return found


def checkpoint_files(run_dir: Path) -> list[Path]:
    """I file con il nome di un checkpoint nella cartella del run (senza leggerli); [] con un
    avviso se la cartella del run o ``checkpoints/`` non sono cartelle vere."""
    try:
        return store_for_listing(run_dir).files()
    except CheckpointDirError as exc:
        logger.warning("Checkpoint non contati: %s", exc)
        return []


def store_for_listing(run_dir: Path) -> CheckpointStore:
    """Un negozio solo per leggere o cancellare (chiave attuale non calcolata)."""
    return CheckpointStore(run_dir, Path(run_dir).name, index_sha256=None, models={},
                           saving=False)


# ============================================================================
# Negozio attivo
# ============================================================================

_active: Optional[CheckpointStore] = None


def active() -> Optional[CheckpointStore]:
    """Il negozio del comando in corso, o None (nessun checkpoint)."""
    return _active


@contextlib.contextmanager
def activated(store: Optional[CheckpointStore]) -> Iterator[Optional[CheckpointStore]]:
    """Rende ``store`` il negozio attivo per la durata del blocco (None: nessuno)."""
    global _active
    previous, _active = _active, store
    try:
        yield store
    finally:
        _active = previous


def save(node: str, state: Mapping[str, Any]) -> None:
    """Il checkpoint dopo ``node`` nel negozio attivo, se il comando ne scrive."""
    if _active and _active.saving:
        try:
            _active.save_pipeline(node, state)
        except (OSError, TypeError, ValueError) as exc:  # ciò che è pagato non si butta
            logger.warning("Checkpoint dopo '%s' non salvato: %s", node, exc)
