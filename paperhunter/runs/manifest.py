"""
Pezzi del manifest del run (``run_manifest/1``): impronte, git, override, modelli, scrittura.

Funzioni senza stato, usate da ``paperhunter.runs.context``:
- ``git_info``: commit e flag dirty con git in sola lettura (``--no-optional-locks``, timeout);
  senza git o con un errore valgono null;
- ``sha256_file`` (byte di un file) e ``sha256_tree`` (cartella dei prompt, percorsi relativi);
- ``flatten_settings``, ``is_secret_key``, ``redact_urls``, ``settings_sha256``,
  ``compute_overrides``: la config effettiva in chiavi puntate, senza segreti;
- ``env_var_names``: nomi delle variabili d'ambiente presenti che Settings legge, mai i valori;
- ``calls_totals``: modelli effettivi, righe e spesa da tutto ``calls.jsonl`` del run;
- ``safe_argv``, ``is_valid_run_id``, ``auto_run_id``, ``candidate_run_ids``,
  ``read_manifest``, ``write_manifest``, ``is_manifest_leftover``;
- ``dir_problem``: la regola dei link sotto la cartella dei run (usata anche dai checkpoint).
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import hashlib
import json
import os
import re
import math
import secrets
import stat
import subprocess
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from paperhunter.models import RunManifest
from paperhunter.utils import call_log

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROMPTS_DIR = PROJECT_ROOT / "prompts"
MANIFEST_NAME = "manifest.json"
CALLS_NAME = "calls.jsonl"
GIT_TIMEOUT_S = 10.0
MAX_RUN_ID = 64
# File temporanei della scrittura atomica del manifest (``.manifest.json.<casuale>.tmp``).
TMP_PREFIX = f".{MANIFEST_NAME}."
TMP_SUFFIX = ".tmp"

_RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_COMMIT_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_ENV_NAME_RE = re.compile(r"[A-Z_][A-Z0-9_]*")
# Un segmento della chiave puntata (``agents``, ``openrouter_api_key``) che nomina un segreto.
# Si applica a ogni segmento, senza distinguere le maiuscole:
# - ``key``/``keys`` alla fine di una parola: api_key, apikey, secret_key,
#   semantic_scholar_api_key;
# - ``token``, ma non il plurale ``tokens`` a fine parola, che qui è un conteggio
#   (max_output_tokens, reasoning_tokens): hf_token, access_token, token_ro;
# - ``secret``, ``passw`` (password, passwd), ``passphrase``, ``credential``, ``bearer``,
#   ``cookie``;
# - ``auth`` (auth, oauth, basic_auth, authorization), ma non ``author`` né ``authenticated``,
#   che descrive una modalità e non è un segreto (rate_limit_rpm_authenticated).
_SECRET_RE = re.compile(
    r"""
    keys?(?:_|$)
    | token(?!s(?:_|$))
    | secret | passw | passphrase | credential | bearer | cookie
    | auth(?!or(?!iz)|enticated)
    """,
    re.IGNORECASE | re.VERBOSE,
)
# Un URL dentro un testo: schema://resto, fino a uno spazio (virgolette e apostrofi compresi:
# possono stare in una password).
_URL_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://\S*")
# Host di un URL, con la porta facoltativa: nome o IPv4, oppure IPv6 tra parentesi.
_HOST_RE = re.compile(r"(?:\[[0-9A-Fa-f:.]*\]|[^:@\[\]]*)(?::[0-9]*)?")
# Variabili lette fuori da Settings: il fuso del processo e quelle di paperhunter.
_EXTRA_ENV_NAMES = ("TZ",)
_EXTRA_ENV_PREFIX = "PAPERHUNTER_"

GitRunner = Callable[..., Any]


def now_utc() -> str:
    """Istante attuale in UTC, al secondo (``2026-12-18T10:15:00Z``)."""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ============================================================================
# git in sola lettura
# ============================================================================

def _git(root: Path, args: list[str], runner: GitRunner) -> Optional[str]:
    try:
        out = runner(
            ["git", "--no-optional-locks", *args],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if getattr(out, "returncode", 1) != 0 or not isinstance(getattr(out, "stdout", None), str):
        return None
    return out.stdout


def git_info(root: Path = PROJECT_ROOT, runner: Optional[GitRunner] = None) -> dict[str, Any]:
    """``{"commit", "dirty"}`` della repo in ``root``; null dove git non risponde.

    Solo lettura: ``--no-optional-locks`` impedisce a ``git status`` di riscrivere l'indice.
    ``dirty`` conta anche i file non tracciati (``status --porcelain``).
    """
    runner = runner or subprocess.run
    head = _git(root, ["rev-parse", "HEAD"], runner)
    commit = head.strip() if head is not None else None
    if commit is not None and not _COMMIT_RE.fullmatch(commit):
        commit = None
    status = _git(root, ["status", "--porcelain"], runner)
    dirty = bool(status.strip()) if status is not None else None
    return {"commit": commit, "dirty": dirty}


# ============================================================================
# Impronte
# ============================================================================

def sha256_file(path: Path) -> Optional[str]:
    """sha256 dei byte di un file; None se il file non si legge."""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def sha256_tree(folder: Path = PROMPTS_DIR) -> str:
    """Impronta dei file di una cartella (``prompts_sha256``), confrontabile tra macchine.

    Per ogni file, in ordine di percorso relativo alla cartella: percorso relativo (``/``),
    zero, contenuto, zero.
    """
    folder = Path(folder)
    files = [p for p in folder.rglob("*") if p.is_file()] if folder.is_dir() else []
    rel = sorted((p.relative_to(folder).as_posix(), p) for p in files)
    h = hashlib.sha256()
    for name, p in rel:
        h.update(name.encode("utf-8", "surrogateescape"))
        h.update(b"\0")
        try:
            h.update(p.read_bytes())
        except OSError:
            pass
        h.update(b"\0")
    return h.hexdigest()


# ============================================================================
# Config effettiva, segreti e override
# ============================================================================

def is_secret_key(key: str) -> bool:
    """Vero se un segmento della chiave puntata nomina un segreto (regola in ``_SECRET_RE``)."""
    return any(_SECRET_RE.search(part) for part in key.split("."))


def _redact_url(match: re.Match) -> str:
    url = match.group(0)
    scheme_only = url.split("://", 1)[0] + "://"
    try:
        parts = urlsplit(url)
    except ValueError:  # URL non analizzabile (es. IPv6 malformato)
        return scheme_only
    host = parts.netloc.rpartition("@")[2]  # via utente e password
    # Una "@" dopo l'host, o un host che non è host[:porta], vuol dire una password con "/",
    # "?" o "#" non codificati: parte di essa starebbe nell'host o nel percorso.
    if "@" in parts.path + parts.query + parts.fragment or not _HOST_RE.fullmatch(host):
        return scheme_only
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


def _redact_text(text: str) -> str:
    out = _URL_RE.sub(_redact_url, text)
    first = _URL_RE.search(out)
    # Una "@" rimasta dopo il primo URL vuol dire una password con spazi: dal primo URL in poi
    # resta solo lo schema.
    if first is not None and "@" in out[first.start():]:
        return out[: first.start()] + first.group(0).split("://", 1)[0] + "://"
    return out


def redact_urls(value: Any) -> Any:
    """``value`` senza segreti: ogni URL nei testi (anche dentro liste e dizionari) perde utente,
    password, query e frammento (resta ``schema://host:porta/percorso``), e le voci di un
    dizionario con il nome di un segreto (``is_secret_key``) si tolgono."""
    if isinstance(value, str):
        return _redact_text(value)
    if isinstance(value, list):
        return [redact_urls(v) for v in value]
    if isinstance(value, dict):
        return {k: redact_urls(v) for k, v in value.items()
                if not (isinstance(k, str) and is_secret_key(k))}
    return value


def _plain(value: Any) -> Any:
    """Un valore JSON sempre scrivibile: testi in UTF-8 valido (i surrogati diventano escape
    ``\\x..``), numeri non finiti come testo (``nan``, ``inf``), anche dentro liste e
    dizionari."""
    if isinstance(value, str):
        try:
            value.encode("utf-8")
            return value
        except UnicodeEncodeError:
            return value.encode("utf-8", "surrogatepass").decode("utf-8", "backslashreplace")
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {_plain(k): _plain(v) for k, v in value.items()}
    return value


def flatten_settings(model: BaseModel, prefix: str = "") -> dict[str, Any]:
    """Chiave puntata → valore JSON per ogni campo; si scende solo nei sotto-modelli.

    I valori passano da ``_plain``: impronta e override si scrivono sempre, anche con un byte non
    UTF-8 o un NaN nella config effettiva.
    """
    out: dict[str, Any] = {}
    for name in type(model).model_fields:
        value = getattr(model, name)
        key = prefix + name
        if isinstance(value, BaseModel):
            out.update(flatten_settings(value, key + "."))
        else:
            out[key] = _plain(to_jsonable_python(value))
    return out


def _without_secrets(flat: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in flat.items() if not is_secret_key(k)}


def settings_sha256(flat: Mapping[str, Any]) -> str:
    """sha256 della config effettiva senza le chiavi dei segreti (JSON compatto a chiavi
    ordinate). Gli altri valori entrano interi, URL compresi: un'impronta non li rivela."""
    text = json.dumps(_without_secrets(flat), sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_overrides(
    effective: Mapping[str, Any], file_only: Optional[Mapping[str, Any]]
) -> Optional[dict[str, Any]]:
    """Chiave → valore effettivo dove differisce dal solo file; mai le chiavi dei segreti.

    Il confronto usa i valori veri; nel risultato gli URL perdono utente, password, query e
    frammento, e le voci dei dizionari con il nome di un segreto si tolgono (``redact_urls``).
    None se manca il termine di confronto (il file da solo non è
    una config valida).
    """
    if file_only is None:
        return None
    missing = object()
    return {
        k: redact_urls(v)
        for k, v in sorted(effective.items())
        if not is_secret_key(k) and file_only.get(k, missing) != v
    }


def env_var_names(field_names: list[str], environ: Optional[Mapping[str, str]] = None) -> list[str]:
    """Nomi (maiuscoli) presenti in ``environ`` tra quelli che il programma legge, mai i valori.

    Si cercano: i campi di primo livello di ``Settings`` (pydantic-settings non distingue le
    maiuscole), ``TZ`` e le ``PAPERHUNTER_*``. Conta solo l'ambiente del processo (di default
    ``os.environ``), compreso quanto vi è già stato caricato (per esempio da ``load_dotenv`` in
    ``main``); un ``.env`` della cartella corrente che Settings legge da sé non è
    nell'ambiente, e i suoi nomi non compaiono. Il file ``.env`` non si apre mai qui.
    """
    environ = os.environ if environ is None else environ
    present = {name.upper() for name in environ}
    wanted = {name.upper() for name in field_names} | set(_EXTRA_ENV_NAMES)
    names = {n for n in present if n in wanted or n.startswith(_EXTRA_ENV_PREFIX)}
    return sorted(n for n in names if _ENV_NAME_RE.fullmatch(n))


# ============================================================================
# calls.jsonl
# ============================================================================

def calls_totals(path: Path) -> dict[str, Any]:
    """``models``, ``calls`` e ``cost`` di ``run_manifest/1`` da tutto ``calls.jsonl``.

    Le righe le aggrega ``call_log.summarize_calls``; si tengono solo le voci di modello con
    testi non vuoti (una riga guasta non deve rendere il manifest non valido).
    """
    try:
        summary = call_log.summarize_calls(path)
    except (TypeError, ArithmeticError) as exc:  # valore non hashable (es. tier lista), costi
        # che sommati vanno oltre il float
        raise ValueError(f"calls.jsonl non aggregabile: {exc}") from exc
    models = []
    for entry in call_log.models_entries(summary["models"]) or []:
        if not all(isinstance(entry.get(k), str) and entry[k]
                   for k in ("requested", "effective", "provider")):
            continue
        if not isinstance(entry.get("tier", ""), str) or not isinstance(entry.get("role", ""), str):
            continue
        models.append({**entry, "mismatch": entry["effective"] != entry["requested"]})
    return {
        "models": models,
        "calls": {"rows": summary["rows"], "without_cost": summary["rows_without_cost"]},
        "cost": round(summary["cost"], 8),
    }


# ============================================================================
# Id dei run e file del manifest
# ============================================================================

def safe_argv(argv: list[str]) -> list[str]:
    """Argomenti come testo UTF-8 sempre valido: i byte non UTF-8 (che Python porta come
    surrogati) diventano escape (``\\xff``)."""
    return [os.fsencode(a).decode("utf-8", "backslashreplace") for a in argv]


def is_valid_run_id(run_id: str) -> bool:
    """La regola unica degli id dei run: lettere, cifre, ``. _ -``, al più 64 caratteri, il
    primo lettera o cifra."""
    return isinstance(run_id, str) and _RUN_ID_RE.fullmatch(run_id) is not None


DIR_MISSING = "non esiste"
DIR_LINK = "è un link (sotto la cartella dei run i link non si seguono)"
DIR_NOT_DIR = "non è una cartella"


def dir_problem(path: Path) -> Optional[str]:
    """None se ``path`` è una cartella vera; altrimenti il motivo (``DIR_MISSING``,
    ``DIR_LINK``, ``DIR_NOT_DIR`` o non leggibile).

    La regola dei link dei run: la cartella dei run (``<output.base_dir>/runs``) è configurazione
    e si segue anche se è un link; sotto di lei nulla si segue. Si guarda solo l'ultimo componente
    di ``path`` (``lstat``): un link non è mai una cartella vera.
    """
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError:
        return DIR_MISSING
    except OSError as exc:
        return f"non leggibile ({type(exc).__name__})"
    if stat.S_ISLNK(mode):
        return DIR_LINK
    if not stat.S_ISDIR(mode):
        return DIR_NOT_DIR
    return None


def auto_run_id(command: str, at: Optional[_dt.datetime] = None) -> str:
    """``<comando>-<UTC>-<4 esadecimali>``, es. ``write-20261218T101500Z-a3f9``."""
    at = at or _dt.datetime.now(_dt.timezone.utc)
    stamp = at.astimezone(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{command}-{stamp}-{secrets.token_hex(2)}"


def candidate_run_ids(requested: str, limit: int = 1000) -> Iterator[str]:
    """``requested``, poi ``requested.2``, ``requested.3``, ...; la base si accorcia se l'id
    supererebbe 64 caratteri."""
    yield requested
    for n in range(2, limit + 2):
        suffix = f".{n}"
        yield requested[: MAX_RUN_ID - len(suffix)] + suffix


def read_manifest(path: Path) -> Optional[RunManifest]:
    """Il manifest ``run_manifest/1`` in ``path``; None se manca, non si legge o è un altro
    documento."""
    try:
        return RunManifest.from_json(Path(path).read_bytes())
    except (OSError, ValueError):
        return None


def is_manifest_leftover(name: str) -> bool:
    """Vero per un temporaneo di ``write_manifest`` rimasto da un processo interrotto."""
    return name.startswith(TMP_PREFIX) and name.endswith(TMP_SUFFIX)


def write_manifest(path: Path, manifest: RunManifest) -> None:
    """Scrittura atomica nella cartella del run, che deve esistere.

    Il temporaneo ha un nome casuale nella stessa cartella e nasce con ``O_CREAT | O_EXCL``
    (più ``O_NOFOLLOW``): un nome già presente, link compresi, non si apre mai. I permessi sono
    ``0666`` meno la umask, come per gli altri file del programma. Si scrive dal descrittore e
    si sostituisce il manifest con ``os.replace``; se la sostituzione non avviene il temporaneo
    si toglie.
    """
    path = Path(path)
    data = (manifest.to_json() + "\n").encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    for _ in range(100):
        tmp = path.parent / f"{TMP_PREFIX}{secrets.token_hex(8)}{TMP_SUFFIX}"
        try:
            fd = os.open(tmp, flags, 0o666)
            break
        except FileExistsError:
            continue
    else:
        raise FileExistsError(f"nessun nome temporaneo libero in {path.parent}")
    replaced = False
    try:
        with open(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
        replaced = True
    finally:
        if not replaced:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
