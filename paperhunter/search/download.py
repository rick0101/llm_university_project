"""I PDF dei paper, da chi a un programma li dà.

Si provano in ordine: arXiv; l'archivio di PubMed Central, che è buona parte della medicina e della
biologia; gli indirizzi trovati con la ricerca e, se rispondono con una pagina, quello del PDF che
lei dichiara; la copia che ne ha l'Internet Archive; quella di OpenAlex, che vuole una chiave. Un
sito che a un programma dice di no non si aggira: quel paper si scarica a mano (``by_hand``).

Un PDF si tiene se è quel paper e se ha del testo: a un indirizzo possono esserci la copertina, un
altro articolo o una scansione. Uno che il corpus ha già non si scarica: si riconosce dal nome del
file (che è il titolo) o dall'id arXiv; uno uguale a un altro, byte per byte, non si tiene. Due
paper con lo stesso titolo ma un altro primo autore sono due, se il PDF che c'è l'ha preso una
ricerca (``whose``): degli altri l'autore non si sa.
"""

from __future__ import annotations

import html
import json
import logging
import re
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from functools import partial
from pathlib import Path
from threading import Event, Lock, RLock
from typing import NamedTuple, Optional
from urllib.parse import quote, urljoin, urlsplit

import httpx

from paperhunter import config
from paperhunter.catalog.keys import bare, family
from paperhunter.models import DownloadResult, Paper
from paperhunter.resolve.opening import first_pages
from paperhunter.resolve.sources.http import AGENT, asked_wait
from paperhunter.utils.files import sanitize_filename, write_atomic

logger = logging.getLogger(__name__)

_ARXIV_ID = re.compile(r"\d{4}\.\d{4,5}")
_ARXIV = re.compile(r"//(?:export\.|www\.)?arxiv\.org/")
# Gli articoli con una licenza libera: https://pmc.ncbi.nlm.nih.gov/tools/pmcaws
_PMC_FILES = "https://pmc-oa-opendata.s3.amazonaws.com/"
_PMC = re.compile(r"//[\w.]*(?:ncbi\.nlm\.nih\.gov|europepmc\.org)/\S*?"
                  r"(?:PMC|/articles/)0*(\d{4,9})\b", re.IGNORECASE)
# Risponde col rimando alla copia, o con 404: https://guide.fatcat.wiki
_ARCHIVE = "https://scholar.archive.org/api/fatcat/v2/release/lookup/fulltext"
# https://help.openalex.org/access/fulltext
_OPENALEX = "https://api.openalex.org/works/"
_OPENALEX_FILES = "https://content.openalex.org/works/"
_OPENALEX_FREE = 100  # PDF al giorno con una chiave gratuita: oltre si pagano
_CATALOG = "openalex.org"  # la pagina di un paper lì non dichiara mai un PDF
_DECLARED = re.compile(rb"<meta\b[^>]*\bcitation_pdf_url\b[^>]*>", re.IGNORECASE)

# Secondi fra due richieste, per chi non vuole ``download.request_delay``: arXiv ne chiede tre nelle
# sue condizioni d'uso, doi.org fa solo i rimandi.
_PAUSES = {"arxiv.org": 3.0, "doi.org": 0.2}
_AGAIN_S, _LONGEST_WAIT_S = 5.0, 60.0  # prima di riprovare; e quanto si aspetta chi lo chiede
_MUTE = 2  # domande di fila senza risposta, e a un sito non se ne fanno più
_LONGEST_S = 180.0  # per un file intero
_LARGEST = 200_000_000  # byte
_HOPS = 10  # rimandi di fila
_WORDS = 0.75  # delle parole lunghe di un titolo, da trovare nelle prime pagine


class _NoPdf(Exception):
    """Un posto che non ha dato il PDF, e perché. ``passes``: è un guasto che può passare, e
    ``wait`` quanti secondi chiede; ``silent``: non ha risposto nessuno, o non in tempo; ``later``:
    passa, ma non adesso."""

    def __init__(self, why: str, *, passes: bool = False, silent: bool = False,
                 later: bool = False, wait: float = 0.0) -> None:
        super().__init__(why)
        self.passes, self.silent, self.later, self.wait = passes or later, silent, later, wait


class _Answer(NamedTuple):
    url: str
    content: bytes
    leads_to: str  # un altro indirizzo, se risponde con un rimando


class Downloader:
    """Scarica in ``download_dir``, anche da più thread; per farlo si usa con ``with``. ``corpus``:
    la cartella di tutti i PDF, per non riprendere ciò che c'è già in un'altra sua sottocartella;
    ``whose``: di quei PDF, i percorsi e i paper di quelli che si sanno. ``transport`` si
    sostituisce nei test."""

    def __init__(self, download_dir: Path, *, corpus: Optional[Path] = None,
                 whose: Iterable[tuple[str, Paper]] = (),
                 transport: Optional[httpx.BaseTransport] = None) -> None:
        self.download_dir = Path(download_dir)
        self.timeout = config.settings.download.timeout
        self._transport = transport
        self._stopped, self._lock = Event(), RLock()
        # Di ogni sito: chi gli sta parlando, da quando gli si può parlare di nuovo, e da quante
        # domande non risponde.
        self._turn: defaultdict[str, Lock] = defaultdict(Lock)
        self._ready: defaultdict[str, float] = defaultdict(float)
        self._mute: defaultdict[str, int] = defaultdict(int)
        self._openalex_left = _OPENALEX_FREE if config.settings.openalex_api_key else 0
        # Il nome di ogni file, coi paper che l'hanno, se si sanno.
        self._existing_files: dict[str, list[Paper]] = {}
        self._existing_arxiv_ids: set[str] = set()
        self._by_size: dict[int, set[Path]] = defaultdict(set)
        for folder in {self.download_dir, Path(corpus or download_dir)}:
            for pdf in folder.rglob("*.pdf"):
                if pdf.is_file():
                    self._by_size[pdf.stat().st_size].add(pdf)
                self._existing_files[bare(pdf.stem)] = []
                self._existing_arxiv_ids.update(_ARXIV_ID.findall(pdf.stem)[:1])
        self._existing_files.pop("", None)
        for path, paper in whose:
            if (name := bare(Path(path).stem)) in self._existing_files:
                self._existing_files[name].append(paper)

    def __enter__(self) -> Downloader:
        self._client = httpx.Client(
            timeout=self.timeout, transport=self._transport,
            headers={"User-Agent": AGENT, "Accept": "application/pdf,*/*"})
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
        self._client.close()

    def stop(self) -> None:
        """Chi sta scaricando smette appena può."""
        self._stopped.set()

    def afresh(self) -> None:
        """Si torna a chiedere anche a chi non rispondeva."""
        self._mute.clear()

    def online(self) -> bool:
        """Se la rete c'è, a giudicare da due siti che ci sono sempre."""
        for site in ("doi.org", "arxiv.org"):
            self._mute.pop(site, None)
            try:
                self._once(f"https://{site}/", again=False)
            except _NoPdf as exc:
                if exc.silent:
                    continue
            return True
        return False

    # ------------------------------------------------------------------ #
    # Ciò che c'è già
    # ------------------------------------------------------------------ #

    def has(self, paper: Paper) -> bool:
        """Vero se il PDF di un paper c'è già, a giudicare dai nomi dei file."""
        if _unversioned(paper.arxiv_id) in self._existing_arxiv_ids:
            return True
        there = self._existing_files.get(bare(sanitize_filename(paper.title)))
        return there is not None and (not there or any(_same(paper, one) for one in there))

    def same(self, content: bytes) -> Optional[Path]:
        """Il PDF che c'è già ed è uguale a questo, byte per byte."""
        return next((old for old in self._by_size[len(content)]
                     if old.is_file() and old.read_bytes() == content), None)

    def _free(self, folder: Path, paper: Paper) -> Path:
        """Il file di un paper; il nome ha un numero, se senza è già di un altro."""
        name = sanitize_filename(paper.title)
        return next(path for one in (name, *(f"{name[:95]}-{n}" for n in range(2, 1000)))
                    if bare(one) not in self._existing_files
                    and not (path := folder / f"{one}.pdf").exists())

    def keep(self, paper: Paper, content: bytes, method: str,
             folder: Optional[Path] = None) -> DownloadResult:
        """Salva il PDF di un paper, in ``folder`` se è detta, se non c'è già lo stesso.

        Raises:
            InfraError: non si può scrivere.
        """
        with self._lock:
            if old := self.same(content):
                logger.info("È lo stesso PDF di «%s»: %s", old.name, paper.title[:60])
                return DownloadResult(success=True, skipped=True, method="dedup")
            path = self._free(folder or self.download_dir, paper)
            write_atomic(path, content)
            self._by_size[len(content)].add(path)
            for name in {bare(path.stem), bare(sanitize_filename(paper.title))} - {""}:
                self._existing_files.setdefault(name, []).append(paper)
            if paper.arxiv_id:
                self._existing_arxiv_ids.add(_unversioned(paper.arxiv_id))
        return DownloadResult(success=True, file_path=str(path), method=method)

    # ------------------------------------------------------------------ #
    # Dove si prende
    # ------------------------------------------------------------------ #

    def download_paper(self, paper: Paper) -> DownloadResult:
        """Scarica un paper, dal primo posto che ne dà uno buono. Se non ce n'è, ``temporary`` dice
        che uno di loro ha avuto un guasto che può passare (``later``: ma non adesso), e ``silent``
        che non ha risposto nessuno.

        Raises:
            InfraError: il file non si può scrivere.
        """
        if self.has(paper):
            return self._there(paper)
        failures: list[_NoPdf] = []
        for method, get in self._places(paper):
            try:
                content = get()
                if wrong := unusable(content, paper):
                    raise _NoPdf(wrong)
            except _NoPdf as exc:
                logger.debug("%s: %s", paper.title[:60], exc)
                failures.append(exc)
            else:
                with self._lock:  # trovato due volte, può averlo preso adesso un altro thread
                    return self._there(paper) if self.has(paper) else (
                        self.keep(paper, content, method))
        return DownloadResult(
            success=False, temporary=any(one.passes for one in failures),
            later=any(one.later for one in failures),
            silent=bool(failures) and all(one.silent for one in failures),
            error_message="; ".join(dict.fromkeys(map(str, failures))) or "nessun indirizzo")

    def _there(self, paper: Paper) -> DownloadResult:
        """Un paper che c'è già. Se è nella cartella della ricerca, e di nessuno che si sappia, l'ha
        preso lei: si è fermata prima di scriverlo."""
        path = self.download_dir / f"{sanitize_filename(paper.title)}.pdf"
        if self._existing_files.get(bare(path.stem)) == [] and path.is_file():
            self._existing_files[bare(path.stem)].append(paper)
            return DownloadResult(success=True, file_path=str(path), method="")
        return DownloadResult(success=True, skipped=True, method="dedup")

    def _places(self, paper: Paper) -> Iterator[tuple[str, Callable[[], bytes]]]:
        """Dove cercare il PDF, dal posto migliore, col nome di ogni strada."""
        urls = list(dict.fromkeys([*paper.pdf_urls, paper.url]))
        if paper.arxiv_id:
            yield "arxiv", partial(self._direct, f"https://arxiv.org/pdf/{paper.arxiv_id}", set())
        if number := next((found[1] for url in urls if (found := _PMC.search(url))), None):
            yield "pmc", partial(self._from_pmc, number)
        seen: set[str] = set()
        for url in urls:
            if not (url in seen or _PMC.search(url) or _site(url) == _CATALOG
                    or paper.arxiv_id and _ARXIV.search(url)):
                yield "direct", partial(self._direct, url, seen)
        if paper.doi:
            yield "internet_archive", partial(self._from_archive, paper.doi)
            if config.settings.openalex_api_key:
                yield "openalex", partial(self._from_openalex, paper.doi)

    def _direct(self, url: str, seen: set[str]) -> bytes:
        """Il PDF che sta a un indirizzo, o quello che dichiara la sua pagina."""
        seen.add(url)
        answer = self._ask(url)
        if not _is_pdf(answer.content):
            declared = _declared(answer)
            if not declared or declared in seen:
                raise _NoPdf(f"{_site(answer.url)}: non è un PDF")
            seen.add(declared)
            answer = self._ask(declared)
        return _pdf(answer)

    def _from_pmc(self, number: str) -> bytes:
        """L'ultima versione di un articolo di PubMed Central, dal suo archivio: il sito ai
        programmi è vietato."""
        listed = self._ask(f"{_PMC_FILES}?list-type=2&prefix=PMC{number}.").content.decode(
            "utf-8", "replace")
        # Gli altri file dell'articolo sono allegati.
        found = re.findall(rf"<Key>(PMC{number}\.(\d+)/PMC{number}\.\2\.pdf)</Key>", listed)
        if not found:
            raise _NoPdf("PubMed Central non lo dà ai programmi")
        return _pdf(self._ask(_PMC_FILES + max(found, key=lambda one: int(one[1]))[0]))

    def _from_archive(self, doi: str) -> bytes:
        """La copia dell'Internet Archive."""
        try:
            copy = self._once(f"{_ARCHIVE}?id_type=doi&id_value={quote(doi, safe='')}").leads_to
        except _NoPdf as exc:
            if not str(exc).endswith("HTTP 404"):
                raise
            copy = ""
        if not re.match(r"https?://(?:[\w-]+\.)*archive\.org/", copy):
            raise _NoPdf("l'Internet Archive non ne ha una copia")
        return _pdf(self._ask(copy))

    def _from_openalex(self, doi: str) -> bytes:
        """La copia di OpenAlex, finché è gratis."""
        work = self._ask(f"{_OPENALEX}doi:{quote(doi, safe='/')}?select=id,has_content").content
        try:
            data = json.loads(work)
            there, name = data["has_content"]["pdf"], data["id"].rsplit("/", 1)[1]
        except (ValueError, KeyError, TypeError, AttributeError, IndexError):
            there = name = None
        if not there:
            raise _NoPdf("OpenAlex non ne ha una copia")
        with self._lock:
            if self._openalex_left <= 0:
                raise _NoPdf("OpenAlex ce l'ha, ma i PDF gratis di oggi sono finiti", later=True)
            self._openalex_left -= 1
        try:
            # La chiave va nell'indirizzo: per questo di lui si scrive solo il sito.
            return _pdf(self._ask(
                f"{_OPENALEX_FILES}{name}.pdf?api_key={config.settings.openalex_api_key}"))
        except _NoPdf as exc:
            if not re.search(r"HTTP 4(?:01|02|03|29)$", str(exc)):
                raise
            self._openalex_left = 0
            raise _NoPdf("OpenAlex: la chiave non va, o i PDF gratis di oggi sono finiti",
                         later=True) from exc

    # ------------------------------------------------------------------ #
    # Le richieste
    # ------------------------------------------------------------------ #

    def _ask(self, url: str) -> _Answer:
        """Ciò che sta a un indirizzo, seguendo i rimandi: ogni sito coi suoi tempi. Chi porta a
        PubMed Central trova il suo archivio.

        Raises:
            _NoPdf: non c'è, o non lo dà.
        """
        for _ in range(_HOPS):
            if found := _PMC.search(url):
                return _Answer(url, self._from_pmc(found[1]), "")
            answer = self._once(url)
            if not answer.leads_to:
                return answer
            if not (url := _joined(answer.url, answer.leads_to)):
                raise _NoPdf(f"{_site(answer.url)}: un rimando che non è un indirizzo")
        raise _NoPdf(f"{_site(url)}: troppi rimandi")

    def _once(self, url: str, again: bool = True) -> _Answer:
        """La risposta di un sito, a cui si fa una domanda per volta; un guasto che può passare si
        riprova una volta. A un sito che non risponde più non si chiede altro, e nemmeno a chi vuole
        che si aspetti a lungo: se no i paper degli altri starebbero in fila dietro ai suoi."""
        site = _site(url)
        with self._lock:
            turn = self._turn[site]
        while True:
            pause = _PAUSES.get(site, config.settings.download.request_delay)
            with turn:
                if self._mute[site] >= _MUTE:
                    raise _NoPdf(f"{site}: non risponde", passes=True, silent=True)
                wait = self._ready[site] - time.monotonic()
                if wait > max(pause, _LONGEST_WAIT_S):
                    raise _NoPdf(f"{site}: chiede di aspettare {wait / 60:.0f} minuti", later=True)
                self._sleep(wait)
                try:
                    answer = self._answer(url, site)
                except _NoPdf as exc:
                    self._mute[site] = self._mute[site] + 1 if exc.silent else 0
                    pause = max(pause, exc.wait)
                    if not (again and exc.passes):
                        raise
                else:
                    self._mute[site] = 0
                    return answer
                finally:
                    self._ready[site] = time.monotonic() + pause
            again = False
            self._sleep(_AGAIN_S)

    def _answer(self, url: str, site: str) -> _Answer:
        start, body = time.monotonic(), bytearray()
        try:
            with self._client.stream("GET", url) as response:
                for some in response.iter_bytes():
                    body += some
                    if len(body) > _LARGEST:
                        raise _NoPdf(f"{site}: più di {_LARGEST // 1_000_000} MB")
                    if self._stopped.is_set() or time.monotonic() - start > _LONGEST_S:
                        raise _NoPdf(f"{site}: troppo lento", passes=True, silent=True)
        except httpx.TimeoutException as exc:
            raise _NoPdf(f"{site}: nessuna risposta in {self.timeout} s", passes=True,
                         silent=True) from exc
        except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
            # Un certificato scaduto resta scaduto, e chi rimanda a un indirizzo che non è un
            # indirizzo ha risposto.
            down = isinstance(exc, (httpx.NetworkError, httpx.RemoteProtocolError, httpx.ProxyError)
                              ) and not re.search("certificate|location header", str(exc).lower())
            raise _NoPdf(f"{site}: {type(exc).__name__}", passes=down, silent=down) from exc
        status = response.status_code
        if status == 200 or response.has_redirect_location:
            return _Answer(str(response.url), bytes(body), response.headers["Location"]
                           if response.has_redirect_location else "")
        raise _NoPdf(f"{site}: HTTP {status}", passes=status in (408, 425, 429) or status >= 500,
                     wait=asked_wait(response, time.time()))

    def _sleep(self, seconds: float) -> None:
        """Aspetta, se intanto il comando non si ferma."""
        if self._stopped.wait(max(0.0, seconds)):
            raise _NoPdf("il comando si è fermato", passes=True)


# ============================================================================
# Che cos'è un file
# ============================================================================

def unusable(content: bytes, paper: Paper) -> str:
    """Perché un PDF non va bene per un paper; vuoto se va bene."""
    text = first_pages(content)
    if not text:
        return "il PDF non si apre" if text is None else "il PDF è una scansione senza testo"
    return "" if is_of(paper, text) else "il PDF è di un altro documento"


def is_of(paper: Paper, text: str) -> bool:
    """Se queste prime pagine sono di un paper: ne hanno un identificatore, il titolo o quasi tutte
    le sue parole lunghe (tutte, se sono una o due), perché in un PDF un titolo può essere spezzato,
    e scritto con altri segni. Nel dubbio sì: un altro articolo sullo stesso tema non fa danni, che
    lavoro è lo dice ``resolve``."""
    there = bare(text)
    if any(name and name in there for name in map(bare, (
            paper.doi or "", _unversioned(paper.arxiv_id), paper.title))):
        return True
    # In un titolo di arXiv «\mathrm» è un comando, non una parola.
    words = {bare(word) for word in re.findall(r"(?<![\\\w])[^\W\d_]{4,}", paper.title)}
    found = sum(word in there for word in words)
    return found >= _WORDS * len(words) if len(words) > 2 else 0 < len(words) == found


def _same(one: Paper, other: Paper) -> bool:
    """Vero se due paper col nome di file uguale sono lo stesso: il nome si ferma a 100 caratteri, e
    un titolo può essere di più d'uno."""
    authors = {family(paper.authors[0]) for paper in (one, other) if paper.authors}
    return bare(one.title) == bare(other.title) and len(authors) < 2


def _unversioned(arxiv_id: Optional[str]) -> str:
    return re.sub(r"v\d+$", "", arxiv_id or "")


def _is_pdf(content: bytes) -> bool:
    return b"%PDF" in content[:1024]


def _pdf(answer: _Answer) -> bytes:
    if not _is_pdf(answer.content):
        raise _NoPdf(f"{_site(answer.url)}: non è un PDF")
    return answer.content


def _declared(page: _Answer) -> str:
    """L'indirizzo del PDF che la pagina di un paper dichiara ai motori di ricerca, o vuoto."""
    tag = _DECLARED.search(page.content)
    found = re.search(r"""\bcontent\s*=\s*["']\s*([^"']+)""", tag[0].decode("utf-8", "replace"),
                      re.IGNORECASE) if tag else None
    return _joined(page.url, html.unescape(found[1]).strip()) if found else ""


def _joined(url: str, to: str) -> str:
    """L'indirizzo a cui una pagina manda, o vuoto se non è un indirizzo («http://[x»)."""
    try:
        return urljoin(url, to)
    except ValueError:
        return ""


def _site(url: str) -> str:
    """Il nome di un sito, da mostrare: l'indirizzo intero può avere una chiave."""
    try:
        return urlsplit(url).hostname or "?"
    except ValueError:
        return "?"
