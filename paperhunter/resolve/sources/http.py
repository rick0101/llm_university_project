"""Le richieste alle API bibliografiche: una alla volta, coi tempi che ogni fonte chiede.

Una risposta si tiene su disco per ``resolve.cache_days``, anche quando dice «non c'è»; un guasto
mai, e diventa ``SourceError``. In cache vanno solo l'URL e la risposta. ``transport`` e ``clock``
(di norma il modulo ``time``) si sostituiscono nei test.
"""

from __future__ import annotations

import sqlite3
import time
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Generic, Optional, TypeVar

import httpx

from paperhunter.config import settings
from paperhunter.errors import InfraError
from paperhunter.models import ReasonCode
from paperhunter.resolve.records import SourceError
from paperhunter.utils.logging_setup import get_logger

logger = get_logger(__name__)

T = TypeVar("T")

AGENT = "bibliographic-lookup/1.0"
TITLE_WORDS = 60  # oltre, il testo non è un titolo e l'URL diventa troppo lungo

_ATTEMPTS = 5
_BACKOFF_S = 2.0  # dopo il primo guasto; poi il doppio ogni volta
_RATE_S = 30.0  # lo stesso dopo un 429 che non dice quanto aspettare: arXiv frena per minuti
_LONGEST_WAIT_S = 120.0  # se una fonte chiede di aspettare di più, si rinuncia
_TIMEOUT_S = 60.0


@dataclass(frozen=True)
class Answer(Generic[T]):
    """Ciò che una fonte ha risposto, e il giorno (ISO, UTC) in cui l'ha fatto."""

    content: T
    day: str


class Http:
    """Il trasporto comune alle fonti. Si usa come context manager o si chiude con ``close``; da un
    solo thread."""

    def __init__(self, cache: Optional[str | Path] = None, *,
                 transport: Optional[httpx.BaseTransport] = None, clock: Any = time) -> None:
        self._clock = clock
        self._ready: dict[str, float] = {}  # fonte → quando le si può scrivere di nuovo
        self.path = Path(cache or settings.resolve.cache_path)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._cache = sqlite3.connect(self.path, isolation_level=None)
        except (OSError, sqlite3.Error) as exc:
            raise InfraError(f"cache delle fonti {self.path}: {exc}") from exc
        self._sql("CREATE TABLE IF NOT EXISTS answers (url TEXT PRIMARY KEY, fetched REAL NOT NULL,"
                  " status INTEGER NOT NULL, body BLOB NOT NULL)")
        self._client = httpx.Client(transport=transport, timeout=_TIMEOUT_S, follow_redirects=True)

    def __enter__(self) -> Http:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()
        self._cache.close()

    def get(self, source: str, url: str, params: Mapping[str, Any], *, interval: float,
            parse: Callable[[int, bytes], T], answers: tuple[int, ...] = (200,),
            agent: str = AGENT, headers: Optional[Mapping[str, str]] = None,
            days: Optional[float] = None, slowdown: float = _RATE_S) -> Answer[T]:
        """La risposta a una richiesta, dalla cache o dalla fonte.

        ``interval``: i secondi da lasciar passare prima della richiesta dopo. ``answers``: i codici
        HTTP con cui la fonte risponde davvero; ogni altro è un guasto. ``parse`` legge codice e
        corpo e solleva ``ValueError`` se non sono della fonte (la pagina di un anti-bot).
        ``headers``: per una chiave, che nell'URL finirebbe in cache. ``days``: per quanto vale una
        risposta in cache, se non per ``resolve.cache_days``. ``slowdown``: quanto aspettare dopo un
        429 che non lo dice; poi il doppio.
        """
        full = str(httpx.URL(url, params=params))
        kept = self._sql("SELECT fetched, status, body FROM answers WHERE url = ? AND fetched > ?",
                         full, self._clock.time() - (days or settings.resolve.cache_days) * 86400)
        if kept:
            fetched, status, body = kept[0]
            body = zlib.decompress(body)
        else:
            status, body = self._fetch(source, full, interval, answers,
                                       {"User-Agent": agent, **(headers or {})}, slowdown)
            fetched = self._clock.time()
        try:
            content = parse(status, body)
        except ValueError as exc:
            raise SourceError(ReasonCode.ERROR_NET,
                              f"{source}: risposta non riconosciuta ({exc})") from exc
        if not kept:
            self._sql("INSERT OR REPLACE INTO answers VALUES (?, ?, ?, ?)",
                      full, fetched, status, zlib.compress(body))
        return Answer(content, datetime.fromtimestamp(fetched, timezone.utc).date().isoformat())

    def download(self, source: str, url: str, *, interval: float) -> Optional[bytes]:
        """Un file della fonte, coi suoi tempi; None se non c'è (404). In cache non ci va."""
        status, content = self._fetch(source, url, interval, (200, 404), {"User-Agent": AGENT})
        return content if status == 200 else None

    def _sql(self, statement: str, *values: Any) -> list[tuple]:
        try:
            return self._cache.execute(statement, values).fetchall()
        except sqlite3.Error as exc:
            raise InfraError(f"cache delle fonti {self.path}: {exc} (si può cancellare)") from exc

    def _fetch(self, source: str, url: str, interval: float, answers: tuple[int, ...],
               headers: Mapping[str, str], slowdown: float = _RATE_S) -> tuple[int, bytes]:
        """Codice e corpo di una risposta della fonte. Si ritenta dopo un errore di rete, un 429 o
        un 5xx: gli altri codici non cambierebbero."""
        for attempt in range(_ATTEMPTS):
            self._wait(source)
            pause = _BACKOFF_S * 2 ** attempt
            try:
                response = self._client.get(url, headers=headers)
            except httpx.RequestError as exc:
                failure = SourceError(ReasonCode.ERROR_NET, f"{source}: {type(exc).__name__}")
            else:
                status = response.status_code
                if status in answers:
                    self._rest(source, interval)
                    return status, response.content
                failure = SourceError(
                    ReasonCode.ERROR_RATE if status == 429 else ReasonCode.ERROR_NET,
                    f"{source}: HTTP {status}")
                if status != 429 and status < 500:
                    self._rest(source, interval)
                    raise failure
                if status == 429 and "Retry-After" not in response.headers:
                    pause = min(slowdown * 2 ** attempt, _LONGEST_WAIT_S)
                    logger.info("%s: troppe richieste, aspetto %.0f s", source, pause)
                pause = max(pause, asked_wait(response, self._clock.time()))
            self._rest(source, max(interval, pause))
        raise failure

    def _rest(self, source: str, seconds: float) -> None:
        self._ready[source] = self._clock.monotonic() + seconds

    def _wait(self, source: str) -> None:
        delay = self._ready.get(source, 0.0) - self._clock.monotonic()
        if delay > _LONGEST_WAIT_S:
            raise SourceError(ReasonCode.ERROR_RATE,
                              f"{source}: chiede di aspettare ancora {delay:.0f} s")
        if delay > 0:
            self._clock.sleep(delay)


def asked_wait(response: httpx.Response, now: float) -> float:
    """I secondi chiesti da ``Retry-After`` (un numero o una data), 0 se manca."""
    value = response.headers.get("Retry-After", "")
    if value.isdecimal():
        return float(value)
    try:
        return parsedate_to_datetime(value).timestamp() - now
    except ValueError:
        return 0.0
