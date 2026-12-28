"""
Client del servizio GROBID: manda un PDF e riceve il suo TEI-XML, che legge ``tei_parser``.

Un PDF che non dà un TEI solleva ``GrobidFailure``, che dice se ritentare può servire.

Setup GROBID:
    docker run --rm -p 8070:8070 lfoppiano/grobid:0.8.2-full

Uso:
    client = GrobidClient()
    client.preflight()
    document = parse_tei(client.fetch_tei("/path/to/paper.pdf"))
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Optional

import requests

from paperhunter.config import settings
from paperhunter.errors import ConfigError, GrobidUnavailable
from paperhunter.ingestion import tei_store
from paperhunter.utils.logging_setup import get_logger

logger = get_logger(__name__)

# Versione di GROBID come identificativo (``0.8.2``), mai testo libero.
_VERSION_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,63}")

# GROBID 0.8.2 risponde 500 a ogni guasto e ne scrive il tipo nel testo (GrobidExceptionStatus):
# questi dipendono dal PDF, gli altri (TIMEOUT, GENERAL, ...) possono essere passeggeri.
_PDF_FAULT_RE = re.compile(r"\[(BAD_INPUT_DATA|NO_BLOCKS|TOO_MANY_BLOCKS|TOO_MANY_TOKENS)\]")


class GrobidFailure(Exception):
    """Un PDF senza testo. ``permanent``: dipende dal PDF, ritentare non serve."""

    def __init__(self, reason: str, *, permanent: bool) -> None:
        super().__init__(reason)
        self.permanent = permanent


class GrobidClient:
    """Client per il servizio GROBID. ``fetch_tei`` si può chiamare da più thread insieme.

    Args:
        base_url: URL del servizio (es. http://localhost:8070). Default da config.
        timeout: Secondi per ogni richiesta. Default da config.
    """

    def __init__(self, base_url: Optional[str] = None, timeout: Optional[int] = None) -> None:
        cfg = settings.grobid
        self.base_url = (base_url or cfg.base_url).rstrip("/")
        self.timeout = timeout if timeout is not None else cfg.timeout
        self.max_retries = cfg.max_retries
        self.retry_wait = cfg.retry_wait
        self.expected_version = cfg.expected_version
        self._cancelled = threading.Event()

    # =========================================================================
    # Connessione
    # =========================================================================

    def test_connection(self) -> bool:
        """Vero se GROBID risponde a ``/api/isalive``."""
        try:
            resp = requests.get(f"{self.base_url}/api/isalive", timeout=10)
        except requests.RequestException as exc:
            logger.warning("GROBID non risponde su %s (%s)", self.base_url, type(exc).__name__)
            return False
        if resp.status_code != 200:
            logger.warning("GROBID risponde HTTP %d su %s", resp.status_code, self.base_url)
        return resp.status_code == 200

    def version(self) -> Optional[str]:
        """Versione del servizio (``GET /api/version``), per il manifest del run.

        La risposta è testo semplice (``0.8.2``); si accetta anche un JSON con ``version``.
        None se GROBID non risponde, risponde con un errore o con qualcosa che non è una
        versione (mai testo libero nel manifest).
        """
        try:
            resp = requests.get(f"{self.base_url}/api/version", timeout=5)
            text = (resp.text or "").strip() if resp.status_code == 200 else ""
            if text.startswith("{"):
                text = str(json.loads(text).get("version") or "").strip()
        except (requests.RequestException, ValueError):
            return None
        return text if _VERSION_RE.fullmatch(text) else None

    def preflight(self) -> Optional[str]:
        """La versione di GROBID, dopo aver controllato che risponda e sia quella attesa.

        Raises:
            GrobidUnavailable: non risponde.
            ConfigError: non è ``grobid.expected_version`` (se la config la indica).
        """
        if not self.test_connection():
            raise GrobidUnavailable(
                f"GROBID non risponde su {self.base_url}: va lasciato acceso, in un altro "
                "terminale, con «docker run --rm -p 8070:8070 lfoppiano/grobid:0.8.2-full»")
        version = self.version()
        if self.expected_version and version != self.expected_version:
            raise ConfigError(
                f"GROBID su {self.base_url} è {version or 'di versione ignota'}, la config vuole "
                f"{self.expected_version} (grobid.expected_version)")
        return version

    def cancel(self) -> None:
        """Le ``fetch_tei`` in corso non ritentano più."""
        self._cancelled.set()

    # =========================================================================
    # Dal PDF al TEI
    # =========================================================================

    def fetch_tei(self, pdf_path: str | Path) -> bytes:
        """Il TEI del PDF, chiesto coi parametri di ``tei_store``; se il guasto può passare ritenta,
        aspettando ogni volta il doppio.

        Raises:
            GrobidFailure: GROBID non dà un TEI.
            OSError: il PDF non si legge.
        """
        path, start = Path(pdf_path), time.monotonic()
        for attempt in range(self.max_retries + 1):
            try:
                tei = self._call_grobid(path)
            except requests.Timeout:
                failure = GrobidFailure(f"nessuna risposta in {self.timeout} s", permanent=False)
            except requests.RequestException as exc:
                failure = GrobidFailure(f"{type(exc).__name__}: {exc}", permanent=False)
            except GrobidFailure as exc:
                failure = exc
            else:
                logger.info("GROBID OK: %s (%.1fs)", path.name, time.monotonic() - start)
                return tei
            if failure.permanent or attempt == self.max_retries:
                break
            logger.info("GROBID su %s: %s; ritento", path.name, failure)
            if self._cancelled.wait(self.retry_wait * 2**attempt):
                break
        logger.warning("GROBID fallito per %s dopo %.1fs: %s", path.name,
                       time.monotonic() - start, failure)
        raise failure

    def _call_grobid(self, pdf_path: Path) -> bytes:
        with open(pdf_path, "rb") as f:
            resp = requests.post(
                f"{self.base_url}/api/processFulltextDocument",
                files={"input": (pdf_path.name, f, "application/pdf")},
                data=list(tei_store.PARAMETERS), timeout=self.timeout)
        if resp.status_code == 200:
            return resp.content
        if resp.status_code == 204:
            raise GrobidFailure("GROBID non trova testo nel PDF (HTTP 204)", permanent=True)
        detail = " ".join((resp.text or "").split())[:300]
        raise GrobidFailure(f"HTTP {resp.status_code} {detail}".strip(),
                            permanent=_PDF_FAULT_RE.search(detail) is not None)
