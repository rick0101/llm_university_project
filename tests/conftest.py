"""
conftest.py — Configurazione pytest per la cartella tests/: suite ermetica.

Garanzie per ogni test non marcato `live`:
- nessuna connessione di rete (socket bloccati, salvo AF_UNIX; il loopback solo con il marker
  `local_server`);
- nessuna chiave API nell'ambiente né in `settings` (anche se letta da un `.env` vero);
- `LLM_PROVIDER=openrouter` nell'ambiente prima di importare `paperhunter`: il `.env` dello
  sviluppatore (letto da `Settings` e dal `load_dotenv` di `main`) non sceglie il provider;
- `get_llm`, `get_embedding_model` sostituiti da doppioni (`fake_llm`, `fake_embedder`), mai il
  client OpenRouter reale;
- log su file spento;
- tutti i percorsi scrivibili di `settings` puntati su una radice unica sotto
  `tmp_path_factory`;
- ogni scrittura dentro la repo bloccata prima che avvenga (audit hook), anche dai
  percorsi cablati fuori da `settings`; non copre sottoprocessi e I/O in C (resta `test_zz`).
I test con marker `live` (esclusi di default da `addopts`) restano liberi, salvo la guardia di
scrittura, che vale per tutti.
"""
import os
import re
import socket
import sys
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import pytest

# Root del progetto (cartella padre di tests/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Prima di ogni import di `paperhunter`: l'ambiente vince sul `.env`, e `load_dotenv` non lo
# sovrascrive. Un `.env` con un provider tolto (es. deepseek) renderebbe la config non valida.
os.environ["LLM_PROVIDER"] = "openrouter"
os.environ["PAPERHUNTER_CORPUS"] = ""  # chi prova il programma può averne scelto uno

API_KEY_ENV_VARS = (
    "DEEPSEEK_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    "SEMANTIC_SCHOLAR_API_KEY",
    "OPENALEX_API_KEY",
    "S2_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
)

# Nomi delle fabbriche da sostituire, ovunque siano state importate.
_LLM_FACTORY_NAMES = ("get_llm", "get_embedding_model")

_SNAPSHOT_SKIP_DIRS = {".git", "venv", ".venv", "__pycache__", "node_modules", ".pytest_cache"}


class NetworkBlockedError(RuntimeError):
    """Sollevata quando un test tenta di usare la rete."""


# --------------------------------------------------------------------------- #
# Doppioni di LLM ed embedder
# --------------------------------------------------------------------------- #
class FakeLLM:
    """LLM finto: una risposta fissa, o una funzione della domanda; registra le chiamate."""

    def __init__(self, response: str = "OK"):
        self.response = response
        self.calls: list[str] = []
        self.model = "fake-llm"
        self.model_name = "fake-llm"

    def _record(self, prompt) -> object:
        self.calls.append(str(prompt))
        text = self.response(str(prompt)) if callable(self.response) else self.response
        return type("FakeCompletion", (), {"text": text, "__str__": lambda s: s.text})()

    def complete(self, prompt, *args, **kwargs):
        return self._record(prompt)

    async def acomplete(self, prompt, *args, **kwargs):
        return self._record(prompt)

    def chat(self, messages, *args, **kwargs):
        self.calls.append(str(messages))
        msg = type("FakeMessage", (), {"content": self.response, "role": "assistant"})()
        return type("FakeChatResponse", (), {"message": msg, "text": self.response})()

    def invoke(self, prompt, *args, **kwargs):
        self.calls.append(str(prompt))
        return type("FakeAIMessage", (), {"content": self.response})()


class FakeEmbedder:
    """Embedder finto e deterministico: vettore a dimensione fissa dal testo."""

    def __init__(self, dim: int = 8):
        self.dim = dim
        self.model_name = "fake-embedder"

    def _vec(self, text: str) -> list[float]:
        h = sum(ord(c) for c in str(text)) or 1
        return [((h * (i + 1)) % 97) / 97.0 for i in range(self.dim)]

    def get_text_embedding(self, text: str) -> list[float]:
        return self._vec(text)

    def get_query_embedding(self, query: str) -> list[float]:
        return self._vec(query)

    def get_text_embedding_batch(self, texts, *args, **kwargs) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    async def aget_text_embedding(self, text: str) -> list[float]:
        return self._vec(text)

    async def aget_query_embedding(self, query: str) -> list[float]:
        return self._vec(query)

    async def aget_text_embedding_batch(self, texts, *args, **kwargs) -> list[list[float]]:
        return [self._vec(t) for t in texts]


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


# --------------------------------------------------------------------------- #
# Fixture autouse
# --------------------------------------------------------------------------- #
def _is_live(request) -> bool:
    return request.node.get_closest_marker("live") is not None


@pytest.fixture(autouse=True)
def _block_network(request, monkeypatch):
    """Blocca ogni connessione di rete (tranne AF_UNIX; loopback solo con `local_server`) salvo marker `live`."""
    if _is_live(request):
        return
    allow_loopback = request.node.get_closest_marker("local_server") is not None

    loopback = {"localhost", "127.0.0.1", "::1", "0.0.0.0", ""}

    def _is_loopback(host) -> bool:
        if isinstance(host, bytes):
            host = host.decode(errors="ignore")
        if not allow_loopback:
            return False
        return host in loopback or str(host).startswith("127.")

    def _deny(*_a, **_k):
        raise NetworkBlockedError("rete bloccata nei test (usa il marker `live`)")

    def _deny_unless_loopback(real):
        def inner(host, *a, **k):
            if _is_loopback(host):
                return real(host, *a, **k)
            raise NetworkBlockedError(f"rete bloccata nei test: {host!r}")

        return inner

    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def _guard(real):
        def inner(self, address, *a, **k):
            if getattr(self, "family", None) == getattr(socket, "AF_UNIX", object()):
                return real(self, address, *a, **k)
            if isinstance(address, tuple) and _is_loopback(address[0]):
                return real(self, address, *a, **k)
            raise NetworkBlockedError(f"rete bloccata nei test: {address!r}")

        return inner

    monkeypatch.setattr(socket.socket, "connect", _guard(real_connect))
    monkeypatch.setattr(socket.socket, "connect_ex", _guard(real_connect_ex))
    monkeypatch.setattr(socket, "getaddrinfo", _deny_unless_loopback(socket.getaddrinfo))
    monkeypatch.setattr(socket, "gethostbyname", _deny_unless_loopback(socket.gethostbyname))


@pytest.fixture(autouse=True)
def _no_api_keys(request, monkeypatch):
    """Toglie le chiavi API dall'ambiente e da `settings` salvo marker `live`.

    `settings` nasce all'import e legge il `.env` dello sviluppatore: ogni campo `*_api_key`
    torna vuoto, così nessun test vede una chiave vera. Chi ne ha bisogno ne imposta una finta.
    """
    if _is_live(request):
        return
    for name in API_KEY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    from paperhunter.config import settings

    for field in type(settings).model_fields:
        if field.endswith("_api_key"):
            monkeypatch.setattr(settings, field, "")


@pytest.fixture(autouse=True)
def _fake_providers(request, monkeypatch, fake_llm, fake_embedder):
    """Sostituisce le fabbriche di LLM/embedding con i doppioni (salvo `live`), e toglie il listino
    dei prezzi: `write` allora non dice quanto costerà, e va avanti.

    I test che verificano le fabbriche stesse usano il marker `real_factory`; chi ha bisogno dei
    prezzi installa `tests.price_fakes`.
    """
    if _is_live(request) or request.node.get_closest_marker("real_factory"):
        return
    import paperhunter.utils.llm_factory as factory
    from paperhunter.errors import LLMUnavailable
    from paperhunter.llm import cost_meter

    def no_prices(url, timeout):
        raise LLMUnavailable(f"nessun listino nei test ({url})")

    monkeypatch.setattr(cost_meter, "_http_get_json", no_prices)

    fakes = {
        "get_llm": lambda *a, **k: fake_llm,
        "get_embedding_model": lambda *a, **k: fake_embedder,
    }
    assert set(fakes) == set(_LLM_FACTORY_NAMES)
    for name, fake in fakes.items():
        monkeypatch.setattr(factory, name, fake)
    # Moduli che hanno importato il nome con `from ... import`.
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or not mod_name.startswith("paperhunter") or mod is factory:
            continue
        for name, fake in fakes.items():
            if name in getattr(mod, "__dict__", {}):
                monkeypatch.setattr(mod, name, fake)


def _redirect_writable_paths() -> Path:
    """Radice unica dei percorsi scrivibili: tutti i path di `settings` su una cartella tmp.

    Va eseguita all'import del conftest, prima di qualunque modulo di test.
    """
    import tempfile

    import paperhunter.config as cfg

    root = Path(tempfile.mkdtemp(prefix="paperhunter_root_"))
    s = cfg.settings
    s.logging.log_file = ""  # log su file spento
    s.output.base_dir = str(root / "output")
    s.ingestion.pdf_base_dir = str(root / "scaricati")
    s.ingestion.tei_dir = str(root / "data" / "tei")
    s.ingestion.hash_registry_path = str(root / "data" / "hash_registry.json")
    s.passages.dir = str(root / "data" / "passages")
    s.index.dir = str(root / "data" / "qdrant_v4")
    s.index.vectors_path = str(root / "data" / "vectors.sqlite")
    s.catalog.path = str(root / "data" / "catalog.sqlite")
    s.resolve.dblp_index = str(root / "data" / "dblp.sqlite")
    s.resolve.cache_path = str(root / "cache" / "resolve.sqlite")
    s.download.download_dir = str(root / "scaricati")
    s.search.checkpoint_dir = str(root / "cache" / "search_checkpoints")
    s.corpora_dir = str(root / "corpora")
    return root


WRITABLE_ROOT = _redirect_writable_paths()


def _import_everything() -> None:
    """Tutti i moduli, con le ``settings`` di sopra: uno importato la prima volta mentre un test
    passa ``--config`` terrebbe quelle del test, e gli altri dipenderebbero dall'ordine."""
    import importlib
    import pkgutil

    import paperhunter

    for module in pkgutil.walk_packages(paperhunter.__path__, "paperhunter."):
        if not module.name.endswith("__main__"):
            importlib.import_module(module.name)


_import_everything()


# --------------------------------------------------------------------------- #
# Guardia di scrittura nella repo (audit hook)
# --------------------------------------------------------------------------- #
class RepoWriteBlockedError(PermissionError):
    """Sollevata quando un test prova a scrivere dentro la repo."""


try:  # percorso di un descrittore aperto: F_GETPATH su macOS
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None

# Confronto sul percorso reale (symlink e ".." risolti) e senza distinzione di maiuscole
# (il file system di macOS di solito non le distingue).
_REPO_KEY = os.path.normcase(os.path.realpath(str(PROJECT_ROOT))).casefold() + os.sep
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_BYTECODE = re.compile(r"\.pyc(\.\d+)?$")
# Eventi di audit che modificano il file system: (indice del percorso, indice del suo dir_fd o
# None, cosa si controlla). "entry": la voce di cartella, senza seguire l'ultimo link (togliere o
# spostare un link della repo cambia la repo anche se il link punta fuori; un link in tmp che punta
# nella repo invece no). "target": il file a cui il percorso porta (link seguiti). "both": tutti e
# due (metadati: con follow_symlinks il sistema segue il link, senza no). CPython passa dir_fd = -1
# (o AT_FDCWD) quando non è dato; un dir_fd >= 0 si risolve nella sua cartella.
_MUTATING_EVENTS = {
    "os.remove": ((0, 1, "entry"),), "os.rmdir": ((0, 1, "entry"),),
    "os.mkdir": ((0, 2, "entry"),), "os.truncate": ((0, None, "target"),),
    "os.rename": ((0, 2, "entry"), (1, 3, "entry")),
    "os.replace": ((0, 2, "entry"), (1, 3, "entry")),
    "os.link": ((0, 2, "both"), (1, 3, "entry")), "os.symlink": ((1, 2, "entry"),),
    "os.chmod": ((0, 2, "both"),), "os.chown": ((0, 3, "both"),),
    "os.utime": ((0, 3, "both"),), "os.chflags": ((0, None, "both"),),
    "shutil.rmtree": ((0, 1, "entry"),),
    "shutil.move": ((0, None, "entry"), (1, None, "both")),
    "shutil.copyfile": ((1, None, "target"),),
    "socket.bind": ((1, None, "entry"),),  # socket AF_UNIX: crea un file
}


def _fd_path(fd: int) -> str | None:
    """Percorso di un descrittore aperto, o None se non si ricava."""
    try:
        if fcntl is not None and hasattr(fcntl, "F_GETPATH"):
            buf = fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024))
            return os.fsdecode(buf.split(b"\0", 1)[0]) or None
        return os.readlink(f"/proc/self/fd/{fd}")
    except (OSError, ValueError):
        return None


def _entry_path(raw: str) -> str:
    """La voce di cartella: si risolve la cartella madre, non l'ultimo elemento."""
    head, tail = os.path.split(raw)
    if tail in ("", ".", ".."):
        return os.path.realpath(raw)
    return os.path.join(os.path.realpath(head or os.curdir), tail)


def _in_repo(full: str) -> bool:
    if not (os.path.normcase(full).casefold() + os.sep).startswith(_REPO_KEY):
        return False
    parts = full.split(os.sep)
    if parts[-1] == "__pycache__":
        return False  # cartella del bytecode
    if "__pycache__" in parts[:-1] and _BYTECODE.search(parts[-1]):
        return False  # bytecode: lo gestisce Python
    return True


def _is_fd(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _hits_repo(path, dir_fd=None, how: str = "target") -> bool:
    """Vero se l'operazione su `path` (eventualmente relativo a `dir_fd`) tocca la repo."""
    if path is None or isinstance(path, bool):
        return False
    if isinstance(path, int):  # descrittore (fchmod, futimes, ftruncate): il suo file
        fd_target = _fd_path(path) if path >= 0 else None
        return fd_target is not None and _in_repo(os.path.realpath(fd_target))
    try:
        raw = os.fsdecode(path)
    except (TypeError, ValueError):
        return False
    if not raw or raw.startswith("\0"):
        return False  # socket astratto di Linux
    if _is_fd(dir_fd) and not os.path.isabs(raw):
        base = _fd_path(dir_fd)
        if base is None:
            return True  # cartella non ricavabile: per prudenza si blocca
        raw = os.path.join(base, raw)
    if how == "entry":
        return _in_repo(_entry_path(raw))
    if how == "both":
        return _in_repo(_entry_path(raw)) or _in_repo(os.path.realpath(raw))
    return _in_repo(os.path.realpath(raw))


def _sqlite_hits_repo(database) -> bool:
    try:
        raw = os.fsdecode(database)
    except (TypeError, ValueError):
        return False
    if raw in ("", ":memory:"):
        return False  # database in memoria o temporaneo
    if not raw.startswith("file:"):
        return _hits_repo(raw)
    uri = urlsplit(raw)  # URI sqlite: autorità vuota o "localhost", %XX nel percorso
    mode = parse_qs(uri.query).get("mode", [""])[-1]
    path = unquote(uri.path)
    if uri.netloc not in ("", "localhost") or mode in ("memory", "ro") or path in ("", ":memory:"):
        return False  # rifiutato da sqlite, in memoria o in sola lettura
    return _hits_repo(path)


def _repo_write_guard(event: str, args: tuple) -> None:
    """Blocca prima che avvenga ogni scrittura dentro la repo (il test `test_zz` la vede solo dopo).

    Limiti noti: non copre i sottoprocessi (non ereditano l'hook), l'I/O fatto in C senza eventi
    di audit (ATTACH e VACUUM INTO di sqlite, os.mkfifo, os.mknod) né `os.open` con `dir_fd`
    (l'evento "open" non lo riporta: il percorso relativo si legge dalla cwd). Per questi resta il
    controllo a posteriori di `test_zz_repo_tree_unchanged`.
    """
    if event == "open":
        path, mode, flags = (tuple(args) + (None, None, None))[:3]
        if isinstance(mode, str):
            writing = any(c in mode for c in "wax+")
        else:
            writing = isinstance(flags, int) and bool(flags & _WRITE_FLAGS)
        # un descrittore già aperto non apre nulla di nuovo: si controlla solo un percorso
        blocked = writing and not isinstance(path, int) and _hits_repo(path)
        target = path
    elif event == "sqlite3.connect":
        target = args[0] if args else None
        blocked = _sqlite_hits_repo(target)
    elif event in _MUTATING_EVENTS:
        blocked, target = False, None
        for i, fd_i, how in _MUTATING_EVENTS[event]:
            if i >= len(args):
                continue
            if event == "socket.bind" and not isinstance(args[i], (str, bytes, os.PathLike)):
                continue  # indirizzo di rete, non un file
            dir_fd = args[fd_i] if fd_i is not None and fd_i < len(args) else None
            if _hits_repo(args[i], dir_fd, how):
                blocked, target = True, args[i]
                break
    else:
        return
    if blocked:
        raise RepoWriteBlockedError(f"scrittura nella repo bloccata nei test: {target!r}")


sys.addaudithook(_repo_write_guard)


@pytest.fixture(scope="session", autouse=True)
def _writable_root():
    """Espone la radice scrivibile e la elimina a fine sessione."""
    import shutil

    yield WRITABLE_ROOT
    shutil.rmtree(WRITABLE_ROOT, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Snapshot dell'albero della repo (test di sessione)
# --------------------------------------------------------------------------- #
def snapshot_tree(root: Path = PROJECT_ROOT) -> dict[str, tuple[int, int]]:
    """{percorso relativo: (dimensione, mtime_ns)} per i file della repo."""
    snap: dict[str, tuple[int, int]] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SNAPSHOT_SKIP_DIRS]
        for fn in filenames:
            if fn.endswith(".pyc"):
                continue
            p = Path(dirpath) / fn
            try:
                st = p.stat()
            except OSError:
                continue
            snap[str(p.relative_to(root))] = (st.st_size, st.st_mtime_ns)
    return snap


def pytest_configure(config):
    config.addinivalue_line("markers", "local_server: il test apre un proprio server su loopback")
    config.addinivalue_line("markers", "real_factory: il test usa le vere fabbriche LLM/embedding")
    config._repo_snapshot_before = snapshot_tree()
