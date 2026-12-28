"""I passi di una ricerca, in ordine: le domande, le fonti, il filtro, i PDF.

Ogni passo fa solo ciò che manca e salva man mano: riprendere una ricerca è rifare gli stessi passi.
Comunque finisca, resta nel registro del catalogo. I PDF che non arrivano si prendono a mano
(``take_in``).
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from math import inf
from pathlib import Path
from typing import Optional

from paperhunter import config, corpora
from paperhunter.cards import builder
from paperhunter.catalog import acquisition, migrate_v36
from paperhunter.catalog.store import Catalog
from paperhunter.errors import CatalogError, ConfigError, InfraError
from paperhunter.llm import cost_meter
from paperhunter.llm.roles import model_for_role
from paperhunter.models import DownloadResult, Paper
from paperhunter.resolve.opening import first_pages
from paperhunter.resolve.records import SourceError, title_form
from paperhunter.resolve.sources.http import Http
from paperhunter.search import by_hand, dialog, queries, screening
from paperhunter.search.checkpoint import Found, Search, names_of
from paperhunter.search.download import Downloader
from paperhunter.search.sources import Source, chosen, days
from paperhunter.utils.logging_setup import get_logger, progress_bar

logger = get_logger(__name__)

_GIVE_UP = 2  # domande di fila senza risposta, e una fonte non si interroga più
_SILENT = 5  # paper di fila per cui non risponde nessuno: può essere la rete
# Le parole con cui si risponde a quali PDF scaricare.
_ALL, _TOPIC, _NONE = dialog.YES | {"tutti"}, {"t", "tema"}, {"n", "no", "non", "nessuno"}
_FROM = {"arxiv": "arXiv", "pmc": "PubMed Central", "direct": "editori e archivi aperti",
         "internet_archive": "Internet Archive", "openalex": "OpenAlex", "by_hand": "presi a mano"}


def run(search: Search, *, asks: bool, download: bool, most: float = inf) -> int:
    """Fa ciò che manca a una ricerca. ``asks``: se si può chiedere a chi l'ha lanciata; ``most``:
    quanti PDF, al più.

    Esce con 1 se non ha trovato niente da tenere, o se dei paper sono rimasti senza un giudizio, o
    senza il PDF per un guasto che può passare.
    """
    try:
        code = _work(search, asks, download, most)
    except BaseException:
        # Anche una ricerca interrotta va nel registro; l'errore da mostrare resta il primo.
        if search.path.exists():
            print("Ricerca interrotta: lo stesso comando la riprende da qui.")
            try:
                _register(search)
            except CatalogError as exc:
                logger.warning("Ricerca non registrata nel catalogo: %s", exc)
        raise
    _register(search)
    return code


def _work(search: Search, asks: bool, download: bool, most: float) -> int:
    if search.phase == "complete" and not search.having("reserve"):
        print(f"Questa ricerca è già fatta. Per i paper usciti dopo: --date-from "
              f"{search.created_at:%Y-%m-%d}")
    judge, known = screening.chat(), _known(search)
    folder = Path(search.params.output_dir)
    files = Downloader(folder, corpus=Path(config.settings.download.download_dir),
                       whose=by_hand.arrived())
    planned = not search.params.keywords
    if not search.queries:
        search.queries = queries.split(search.params.keywords) if not planned else (
            queries.plan(search, known, queries.chat()))
        search.save()
    if planned and asks and not any(query.found for query in search.queries):
        search.queries = queries.review(search.queries)
        search.save()
    with Http() as http:
        sources = chosen(http)
        _look(search, sources)
        if planned and not search.widened:
            search.queries += queries.more(search, known, queries.chat())
            search.widened = True
            search.save()
            _look(search, sources)
    if not search.papers:
        search.path.unlink()  # rifatta, deve chiedere di nuovo
        logger.warning("Nessun paper trovato: prova con altre domande")
        return 1

    _skip_known(search, known, files)
    print(f"{len(search.papers)} paper trovati: {len(search.having('dedup_skipped'))} già nel "
          f"corpus, {len(search.having('pending'))} da giudicare")
    search.phase = "filtering"
    screening.judge(search, judge)

    room: Optional[float] = most - len(search.having("downloaded"))
    if 0 < room < inf:
        for paper in search.having("reserve"):
            paper.status = "relevant"
    kept = search.having("relevant")
    about = Counter(paper.relevance for paper in kept)
    print(f"Da scaricare {len(kept)} ({about['core']} sul tema, {about['adjacent']} vicini), "
          f"fuori tema {len(search.having('not_relevant'))}")
    if kept and download and asks and room > 0:
        room = _agreed(kept, about["core"], folder, room)
    if kept and download and room is not None:
        search.phase = "downloading"
        _fetch(search, files, room)
    unjudged, waiting = search.having("pending"), search.having("relevant")
    search.phase = "filtering" if unjudged else "filter_complete" if waiting else "complete"
    search.save()
    _say(search, folder, download)
    return 1 if (unjudged or any(paper.download_error for paper in waiting)
                 or len(search.having("not_relevant")) == len(search.papers)) else 0


def _agreed(kept: Sequence[Found], core: int, folder: Path, room: float) -> Optional[float]:
    """Quanti PDF scaricare, chiesto dopo aver detto quanto costa leggerli; None se nessuno. Quelli
    vicini al tema che non si vogliono restano di riserva."""
    print(f"Leggerli tutti, dopo, costerà {_to_read(len(kept))}")
    if room < len(kept):
        return room if dialog.agree(f"Ne scarico {room} in {folder}? Leggerli costerà "
                                    f"{_to_read(int(room))}") else None
    topic = 0 < core < len(kept)
    question = f"Quali PDF scarico in {folder}? tutti e {len(kept)} (s), " + (
        f"solo i {core} sul tema (t), che costano {_to_read(core)}, " * topic) + (
        "quanti ne vuoi (un numero), nessuno (n)")
    while True:
        answer = dialog.ask(question, "s").lower()
        if answer.isdecimal() and int(answer):
            return int(answer)
        said = [words for words in (_ALL, _TOPIC, _NONE) if words & set(answer.split())]
        if len(said) == 1 and (topic or said != [_TOPIC]):
            break
    if said == [_TOPIC]:
        for paper in kept:
            if paper.relevance != "core":
                paper.status = "reserve"
    return None if said == [_NONE] else inf


def _to_read(papers: int) -> str:
    """Quanto costano le schede e i vettori di tanti paper di lunghezza normale."""
    tokens = papers * builder.TYPICAL_INPUT
    output = builder.TYPICAL_OUTPUT + builder.TYPICAL_THINKING * config.settings.cards.thinking
    low, top = map(sum, zip(
        cost_meter.between(model_for_role("cards"), tokens, papers * output),
        cost_meter.between(config.settings.embedding.model, tokens, kind="embedding")))
    return f"tra {low:.2f} e {top:.2f} $"


def _known(search: Search) -> acquisition.Known:
    """Ciò che dice il catalogo del corpus, se c'è già."""
    path = config.settings.catalog.path
    if not Path(path).exists():
        return acquisition.Known(set(), [], [])
    with Catalog(path) as catalog:
        return acquisition.known(catalog, acquisition.asked(search.params.model_dump()))


def _look(search: Search, sources: Sequence[Source]) -> None:
    """Fa a ogni fonte le domande a cui non ha ancora risposto.

    Raises:
        InfraError: più di metà non ha risposta da nessuna. Per meno si va avanti e lo si dice: a
            una domanda può non rispondere mai.
    """
    since, until = days(search.params.date_from, search.params.date_to)
    why: dict[str, SourceError] = {}
    # Il secondo giro è per le domande rimaste senza una risposta nel primo. Riprova anche con chi
    # non rispondeva più: spesso una fonte frena, e per un minuto.
    for _ in range(2):
        failed: Counter[str] = Counter()
        for n, query in enumerate(search.queries):
            asked = [source for source in sources
                     if source.NAME not in query.found and failed[source.NAME] < _GIVE_UP]
            new = 0
            for source in asked:
                try:
                    papers = source.find(query.text, search.params.max_results, since, until)
                except SourceError as exc:
                    failed[source.NAME] += 1
                    why[source.NAME] = exc
                    continue
                failed[source.NAME] = 0
                query.found[source.NAME] = len(papers)
                new += sum([search.add(paper, n) for paper in papers])
            if asked:
                search.save()
                logger.info("«%s»: %s, %d nuovi", query.text, ", ".join(
                    f"{source.NAME} {query.found.get(source.NAME, 'non risponde')}"
                    for source in asked), new)
    silent = sum(not query.found for query in search.queries)
    if silent > len(search.queries) / 2:
        raise InfraError(f"nessuna fonte risponde ({silent} domande su {len(search.queries)}): "
                         + "; ".join(map(str, why.values())))
    search.search_meta.errors = [
        f"{source.NAME}: {missing} domande su {len(search.queries)} senza risposta "
        f"({why[source.NAME]})" for source in sources
        if (missing := sum(source.NAME not in query.found for query in search.queries))]
    for error in search.search_meta.errors:
        logger.warning(error)


def _skip_known(search: Search, known: acquisition.Known, files: Downloader) -> None:
    """Non si giudica ciò che il corpus ha già."""
    titles = {form for title in known.titles if (form := title_form(title))}
    for paper in search.having("pending"):
        if (not known.names.isdisjoint(names_of(paper)) or title_form(paper.title) in titles
                or files.has(paper)):
            paper.status = "dedup_skipped"


def _fetch(search: Search, files: Downloader, room: float) -> None:
    """Scarica i paper da tenere, finché non ne sono arrivati ``room``: gli altri restano di
    riserva. Uno perso per un guasto che può passare si riprova dopo tutti gli altri; se non basta
    resta da scaricare, per lo stesso comando rilanciato, e la seconda volta è perso davvero: ma non
    se manca la rete, o se chi ce l'ha ha detto di tornare più tardi.

    Raises:
        InfraError: manca la rete. Restano tutti da scaricare.
    """
    before = {id(paper) for paper in search.having("relevant") if paper.download_error}
    waiting, most = _by_turns(search), room + len(search.having("downloaded"))
    tried: dict[int, DownloadResult] = {}
    with files:
        while waiting:
            files.afresh()
            silent: list[Found] = []  # di fila
            for paper, result in progress_bar(_arriving(
                    files, waiting, lambda: most - len(search.having("downloaded"))),
                    "PDF", len(waiting)):
                paper.status = ("dedup_skipped" if result.skipped else "downloaded"
                                if result.success else "relevant" if result.temporary
                                else "download_failed")
                paper.download_path, paper.download_error = result.file_path, result.error_message
                paper.download_from = result.method
                tried[id(paper)] = result
                silent = [*silent, paper] if result.silent else []
                if len(silent) == _SILENT and files.online():
                    silent = []  # sono i loro siti a non esserci
                if len(silent) == _SILENT:
                    for one in silent:
                        one.status, one.download_error = "relevant", None
                search.save()
                if not result.success:
                    logger.info("Non scaricato (%s): %s", result.error_message, paper.title[:80])
                if len(silent) == _SILENT:
                    raise InfraError(f"{_SILENT} PDF di fila non arrivano, e la rete non c'è: "
                                     f"{result.error_message}")
            again = [paper for paper in waiting if paper.status == "relevant"
                     and paper.download_error and not tried[id(paper)].later]
            waiting = again if len(again) < len(waiting) else []
        lost = [paper for paper in search.having("relevant") if id(paper) in before
                and id(paper) in tried and not tried[id(paper)].later]
        if any(tried[id(paper)].silent for paper in lost) and not files.online():
            lost = [paper for paper in lost if not tried[id(paper)].silent]
    for paper in lost:
        paper.status = "download_failed"
    if len(search.having("downloaded")) >= most:
        for paper in search.having("relevant"):
            paper.status, paper.download_error = "reserve", None


def _by_turns(search: Search) -> list[Found]:
    """I paper da scaricare: prima quelli sul tema, poi i vicini, e gli uni e gli altri a turno fra
    le domande. Se se ne vogliono meno, ogni parte del tema ha i suoi, anche quella di cui parlano
    in pochi."""
    found: dict[int, Found] = {}
    for core in (True, False):
        each = [deque(paper for paper in search.having("relevant") if n in paper.queries
                      and (paper.relevance == "core") is core) for n in range(len(search.queries))]
        while any(each):
            for mine in each:
                while mine and id(mine[0]) in found:  # l'ha già preso un'altra: tocca al prossimo
                    mine.popleft()
                if mine:
                    paper = mine.popleft()
                    found[id(paper)] = paper
    return list(found.values())


def _arriving(files: Downloader, waiting: Sequence[Found], room: Callable[[], float]
              ) -> Iterator[tuple[Found, DownloadResult]]:
    """I paper man mano che si sa com'è andata: più d'uno insieme, e mai più di quanti ne possono
    ancora entrare (``room``)."""
    together, queue, running = config.settings.download.together, iter(waiting), {}
    with ThreadPoolExecutor(together, thread_name_prefix="pdf") as pool:
        try:
            while True:
                while len(running) < min(together, room()) and (paper := next(queue, None)):
                    running[pool.submit(files.download_paper, paper)] = paper
                if not running:
                    return
                for done in wait(running, return_when=FIRST_COMPLETED).done:
                    yield running.pop(done), done.result()
        except BaseException:
            files.stop()
            raise


def _say(search: Search, folder: Path, download: bool) -> None:
    """Com'è finita, e che cosa fare adesso."""
    new = search.having("downloaded")
    where = ", ".join(f"{_FROM[name]} {many}" for name, many in Counter(
        paper.download_from for paper in new).most_common() if name in _FROM)
    print(f"PDF nuovi: {len(new)} in {folder}{f' ({where})' * bool(where)}. Tutti i paper, coi "
          f"motivi: {search.show()}")
    for status, said, what in (
            ("relevant", "Da scaricare", "lo stesso comando" + ", senza --no-download," * (
                not download) + " riprende da qui"),
            ("reserve", "Di riserva", "con un --pdfs più grande arrivano anche loro"),
            ("pending", "Senza un giudizio", "lo stesso comando lo richiede")):
        if papers := search.having(status):
            print(f"{said}: {len(papers)} ({what})")
    if page := by_hand.write_page():
        print(f"Non scaricati: {len(by_hand.missing())}. I link per farlo a mano sono in {page}")
    if search.having("downloaded") and _in_corpus(folder):
        print(f"Ora: {corpora.command('prepare')}")


def _in_corpus(path: str | Path) -> bool:
    """Se sta nella cartella dei PDF del corpus: ``prepare`` guarda solo lì."""
    return Path(path).resolve().is_relative_to(
        Path(config.settings.ingestion.pdf_base_dir).resolve())


# ============================================================================
# I PDF presi a mano
# ============================================================================

def take_in(paths: Sequence[Path], *, everything: bool) -> int:
    """Mette nel corpus dei PDF presi a mano, o quelli di una cartella: ognuno al posto del paper
    che mancava, come dicono le sue prime pagine. Uno che nessuna ricerca ha trovato entra solo se
    si vuole tutto (``everything``), e allora si guardano anche le sottocartelle. I file di partenza
    restano dove sono. Esce con 1 se non ne è entrato nessuno.

    Raises:
        ConfigError: un percorso non c'è, o una cartella non si legge.
    """
    root, there = Path(config.settings.download.download_dir), by_hand.arrived()
    given, unseen = _pdfs(paths, everything)
    files, wanted = Downloader(root, whose=there), by_hand.missing(everything=True)
    known = {Path(path).resolve() for path, _ in there}
    ours: defaultdict[int, list[tuple[bool, Path]]] = defaultdict(list)  # e se è un allegato
    strangers = []
    for path in progress_bar(given, "Riconosco i PDF", len(given)):
        try:
            content = path.read_bytes()
        except OSError as exc:
            print(f"✗ {path.name}: non si legge ({exc.strerror})")
            continue
        old = files.same(content)
        if old and old.resolve() in known:
            print(f"= {path.name}: c'è già")
        elif not (text := first_pages(content)):
            print(f"✗ {path.name}: " + ("non è un PDF, o non si apre" if text is None else
                                        "è una scansione senza testo"))
        elif one := by_hand.which(text, wanted):
            ours[wanted.index(one)].append((by_hand.is_beside(text, one.paper.title), path))
        elif old:
            print(f"= {path.name}: c'è già")
        else:
            strangers.append(path)
    changed: dict[Path, Search] = {}
    taken: list[str] = []  # dove sono finiti
    try:
        for n, some in ours.items():
            search, paper = wanted[n]
            (beside, path), *others = sorted(some, key=lambda one: one[0])
            for _, other in others:
                print(f"✗ {other.name}: un altro PDF di «{paper.title}»")
            if beside:
                print(f"✗ {path.name}: è un allegato di «{paper.title}», non l'articolo")
                continue
            content = path.read_bytes()
            result = files.keep(paper, content, "by_hand", Path(search.params.output_dir))
            paper.status, paper.download_from, paper.download_error = "downloaded", "by_hand", None
            paper.download_path = result.file_path or str(files.same(content))
            changed[search.path] = search
            search.save()
            taken.append(paper.download_path)
            print(f"✓ {path.name}: {paper.title}")
        if everything:
            for path in strangers:
                result = files.keep(Paper(title=path.stem, url=""), path.read_bytes(), "by_hand",
                                    root / acquisition.BY_HAND)
                print(f"✓ {path.name}" if result.file_path else f"= {path.name}: c'è già")
                if result.file_path:
                    _register_by_hand(result.file_path)
                    taken.append(result.file_path)
    finally:
        for search in changed.values():
            search.show()
            _register(search)
    print(f"PDF presi: {len(taken)}")
    if strangers and not everything:
        print(f"Non sono fra quelli che mancano, e restano fuori: {len(strangers)} "
              f"({', '.join(path.name for path in strangers[:5])}{', …' * (len(strangers) > 5)}). "
              "Con --all entrano anche loro")
    if unseen:
        print(f"Nelle sottocartelle ce ne sono altri {unseen}, che non si sono guardati: si "
              "guardano dando la loro cartella, o con --all")
    if page := by_hand.write_page():
        print(f"Ne mancano ancora {len(by_hand.missing())}: {page}")
    if any(map(_in_corpus, taken)):
        print(f"Ora: {corpora.command('prepare')}")
    return 0 if taken else 1


def _pdfs(paths: Sequence[Path], deep: bool) -> tuple[list[Path], int]:
    """I PDF da guardare, e quanti altri ce n'è nelle sottocartelle, se non si guardano (``deep``).
    """
    found: dict[Path, None] = {}
    unseen = 0
    for path in (one.expanduser() for one in paths):
        try:
            if path.is_dir():
                list(path.iterdir())  # ``rglob`` una cartella che non si legge la salta
                pdfs = sorted(one for one in path.rglob("*")
                              if acquisition.is_pdf(one.name) and one.is_file())
                here = pdfs if deep else [one for one in pdfs if one.parent == path]
                found |= dict.fromkeys(here)
                unseen += len(pdfs) - len(here)
            elif path.is_file():
                found[path] = None
            else:
                raise ConfigError(f"{path} non c'è")
        except OSError as exc:
            raise ConfigError(f"{path} non si legge: {exc.strerror}") from exc
    return list(found), unseen


def _register_by_hand(file: str) -> None:
    """Scrive nel catalogo che un PDF l'ha messo una persona: se no nessuno saprebbe da dove viene.
    """
    settings = config.settings
    if _in_corpus(file) and not _to_migrate():
        with Catalog(settings.catalog.path, create=True) as catalog:
            acquisition.add_manual(
                catalog, file, pdf_dir=settings.ingestion.pdf_base_dir, reason="corpus import",
                mapping=settings.ingestion.category_mapping, category=acquisition.BY_HAND)


def _to_migrate() -> bool:
    """Se c'è un corpus della v3.6 che aspetta ``corpus migrate``: il catalogo lo fa lei."""
    return migrate_v36.waiting(config.settings.ingestion.hash_registry_path,
                               config.settings.catalog.path)


def _register(search: Search) -> None:
    """Scrive la ricerca nel registro di acquisizione. Se c'è un corpus della v3.6 da migrare resta
    solo nel suo file: la importa ``corpus migrate``."""
    settings = config.settings
    if not search.papers:
        return
    if _to_migrate():
        logger.warning("La ricerca resta solo nel suo file: la importa «%s»",
                       corpora.command("corpus migrate"))
        return
    with Catalog(settings.catalog.path, create=True) as catalog:
        acquisition.record_session(
            catalog, acquisition.session_from_checkpoint(search.model_dump(mode="json")),
            settings.ingestion.pdf_base_dir)
