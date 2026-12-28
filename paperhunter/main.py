"""
PaperHunter — la CLI: un comando per passo, dalla ricerca dei paper al survey.

``paperhunter --help`` elenca i comandi, ``paperhunter <comando> --help`` le opzioni. Ogni comando
importa i suoi moduli solo quando serve. Codici d'uscita: ``paperhunter/errors.py``.
"""

import argparse
import logging
import math
import os
import re
import signal
import sys
from collections import Counter
from contextlib import suppress
from datetime import date
from itertools import chain
from pathlib import Path
from typing import NoReturn

from dotenv import load_dotenv

from paperhunter import __version__
from paperhunter.errors import (
    CatalogError,
    DataError,
    IndexNotReady,
    InfraError,
    PaperHunterError,
)

# Carica .env prima di tutto il resto
load_dotenv()

logger = logging.getLogger("paperhunter.cli")

_CORPUS = "PAPERHUNTER_CORPUS"  # la variabile d'ambiente al posto di --corpus


# ═══════════════════════════════════════════════════════════════════════════
# Lazy imports — caricati solo quando il subcommand corrispondente è invocato,
# per evitare di importare TUTTO all'avvio (pesante).
# ═══════════════════════════════════════════════════════════════════════════

def _init_logging(verbose: bool = False) -> None:
    """Il logging della config; con ``verbose`` tutto (DEBUG)."""
    from paperhunter.config import settings
    from paperhunter.utils.logging_setup import setup_logging

    setup_logging("DEBUG" if verbose else settings.logging.level)


# ═══════════════════════════════════════════════════════════════════════════
# Subcommand: search
# ═══════════════════════════════════════════════════════════════════════════

def cmd_search(args: argparse.Namespace) -> int:
    """Trova i paper di un survey e li scarica (``paperhunter.search``); quale ricerca è, e dove
    salva, si è deciso prima di aprire il run (``search.where``)."""
    from paperhunter.search import command, dialog

    return command.run(args.search, asks=dialog.possible(args), download=not args.no_download,
                       most=args.pdfs or math.inf)


# ═══════════════════════════════════════════════════════════════════════════
# Subcommand: ingest
# ═══════════════════════════════════════════════════════════════════════════

def cmd_ingest(args: argparse.Namespace) -> int:
    """Porta nel corpus i PDF della cartella non ancora ingeriti (``ingestion_pipeline``).

    Esce con 1 se alla fine un documento della cartella chiesta non è né fatto né escluso, o il suo
    file è sparito; con 2 se lì di PDF non ce n'è e non ne manca nessuno; con 3 se GROBID non
    risponde. ``coverage.json`` nella cartella del run dice sempre fin dove è arrivato ogni
    documento.
    """
    from paperhunter import corpora
    from paperhunter.catalog.migrate_v36 import waiting
    from paperhunter.catalog.store import Catalog
    from paperhunter.config import settings
    from paperhunter.errors import ConfigError, Partial
    from paperhunter.ingestion.ingestion_pipeline import IngestionPipeline, ingest_folder

    logger = logging.getLogger("paperhunter.ingest")

    pdf_path = Path(args.pdf_dir or settings.ingestion.pdf_base_dir)
    whence = (f"li trova e li scarica «{corpora.command('search')}»; quelli che hai già li prende "
              f"«{corpora.command('corpus import --all')} CARTELLA»")
    if not pdf_path.is_dir():
        raise ConfigError(f"la cartella dei PDF non c'è: {pdf_path}. I PDF {whence}")
    ingest_folder(pdf_path)  # ConfigError prima di creare il catalogo
    registry = settings.ingestion.hash_registry_path
    if waiting(registry, settings.catalog.path):
        raise ConfigError(f"c'è il registro della v3.6 ({registry}) ma non il catalogo: prima "
                          f"«{corpora.command('corpus migrate')}»")

    logger.info(f"Ingestion pipeline — directory: {pdf_path}")
    with Catalog(settings.catalog.path, create=True) as catalog:
        report = IngestionPipeline(catalog, pdf_base_dir=pdf_path, force=args.force).run()
        if not report.total_on_disk and not report.missing:
            raise ConfigError(f"nessun PDF in {pdf_path}: {whence}")
    return Partial(1) if report.unfinished or report.missing else 0


# ═══════════════════════════════════════════════════════════════════════════
# Subcommand: resolve
# ═══════════════════════════════════════════════════════════════════════════

def cmd_resolve(args: argparse.Namespace) -> int:
    """Dà un'identità verificata ai documenti ingeriti e alle opere che citano (``resolve.run``).

    A video solo conteggi. Esce con 1 se un guasto di rete ha lasciato qualcosa da riprovare, con 3
    se una fonte non risponde più o manca l'indice di DBLP.
    """
    from paperhunter import runs
    from paperhunter.catalog import documents
    from paperhunter.catalog.store import Catalog
    from paperhunter.config import settings
    from paperhunter.errors import Partial
    from paperhunter.models import REASONS_RETRY, ReasonCode
    from paperhunter.resolve import run as resolution
    from paperhunter.resolve.resolver import Resolver
    from paperhunter.resolve.rules import RULESET
    from paperhunter.resolve.sources.arxiv import Arxiv
    from paperhunter.resolve.sources.crossref import Crossref
    from paperhunter.resolve.sources.dblp_dump import DblpIndex
    from paperhunter.resolve.sources.http import Http

    with (Catalog(settings.catalog.path) as catalog, documents.exclusive(catalog),
          DblpIndex() as dblp, Http() as http):
        runs.record_service("dblp", dblp.release)
        runs.record_service("resolve", RULESET)
        resolver = Resolver(catalog, dblp, Crossref(http), Arxiv(http))
        lost = resolution.run(catalog, resolver, refresh=args.refresh)
        counts = resolution.counts(catalog)
    again = 0
    for name, found in counts.items():
        print(f"{name.capitalize()}: {sum(found.values())}")
        for (level, reason), number in sorted(found.items()):
            print(f"  {level:<12} {reason:<16} {number:>6}")
            again += number if reason in {reason.value for reason in REASONS_RETRY} else 0
    if any(reason == ReasonCode.ALONE.value for _, reason in counts["voci"]):
        print("ALONE: il survey non le nominerebbe, e non si sono cercate: le cita un paper solo, "
              "o pochi e sempre insieme ad altre")
    if lost:
        print(f"Versioni citate che DBLP non ha più: {len(lost)} (restano com'erano)")
    if again:
        print(f"Da riprovare per un guasto di rete: {again}")
    return Partial(1) if again else 0


def _cost(model: str, tokens: int, output: int = 0, kind: str = "chat") -> str:
    from paperhunter.llm import cost_meter

    low, top = cost_meter.between(model, tokens, output, kind)
    return f"tra {low:.2f} e {top:.2f} $, secondo il fornitore"


# ═══════════════════════════════════════════════════════════════════════════
# Subcommand: index
# ═══════════════════════════════════════════════════════════════════════════

def cmd_index(args: argparse.Namespace) -> int:
    """Porta l'indice dei passaggi a ciò che c'è nel catalogo (``indexing.vector_index``).

    Si pagano solo i vettori che non si sono mai chiesti; con ``--dry-run`` si vede quanto.
    """
    from contextlib import nullcontext

    from paperhunter import corpora
    from paperhunter.catalog import documents
    from paperhunter.catalog.store import Catalog
    from paperhunter.config import settings
    from paperhunter.indexing import vector_index
    from paperhunter.indexing.embedder import Embedder
    from paperhunter.ingestion import passages
    from paperhunter.resolve.run import untried
    from paperhunter.utils.token_counter import estimate_tokens

    # L'indice si apre prima di leggere il catalogo: due 'index' insieme non si scavalcano.
    with Catalog(settings.catalog.path) as catalog, Embedder() as embedder, (
            nullcontext() if args.dry_run else vector_index.opened()) as client:
        with documents.exclusive(catalog):
            wanted = vector_index.entries(catalog, args.sample)
            waiting = sum(status not in ("done", "excluded")
                          for status in documents.statuses(catalog).values())
            provisional = untried(catalog)
            old = len(documents.outdated(catalog, "passages", passages.recipe()))
        if not wanted:
            raise IndexNotReady("nessun documento pronto: esegui prima "
                                f"«{corpora.command('ingest')}»")
        print(f"Passaggi: {len(wanted)} di {len({entry.payload['doc_id'] for entry in wanted})} "
              "documenti")
        if waiting:
            print(f"Documenti che l'ingest non ha finito, fuori dall'indice: {waiting}")
        if old:
            print(f"Documenti coi passaggi fatti con regole di prima: {old}. Li rifà "
                  f"'{corpora.command('ingest')}'")
        if provisional:
            print(f"Documenti da passare a '{corpora.command('resolve')}', per il titolo o per le "
                  f"opere che citano: {provisional}. Il titolo entra nei vettori: se dopo cambia, "
                  "i loro si pagano di nuovo")
        texts = {entry.sha: entry.text for entry in wanted}
        missing = embedder.missing(texts)
        tokens = sum(estimate_tokens(texts[sha]) for sha in missing)
        cost = _cost(embedder.model, tokens, kind="embedding") if missing else "0.00 $"
        print(f"Vettori da pagare: {len(missing)} (circa {tokens} token, {cost})")
        if args.dry_run:
            return 0
        embedder.pay(texts, {entry.sha: f"documento {entry.payload['doc_id']}, passaggio "
                                        f"{entry.payload['chunk_id']}" for entry in wanted})
        manifest = vector_index.build(client, embedder, wanted, args.sample)
    print(f"Indice verificato: {manifest.collection}")
    return 0


# ═══════════════════════════════════════════════════════════════════════════
# Subcommand: cards
# ═══════════════════════════════════════════════════════════════════════════


def cmd_cards(args: argparse.Namespace) -> int:
    """Una scheda per ogni lavoro ingerito (``cards.builder``); una ancora buona non si ripaga.

    Una scheda che dopo i ritentativi non rispetta le regole si salva ``invalid`` e a fine comando
    dà ``Incomplete``: il prossimo ``cards`` la ritenta.
    """
    from paperhunter import corpora
    from paperhunter.cards import builder
    from paperhunter.catalog import documents
    from paperhunter.catalog.store import Catalog
    from paperhunter.config import settings
    from paperhunter.errors import Incomplete
    from paperhunter.llm.roles import model_for_role
    from paperhunter.resolve.run import untried
    from paperhunter.utils.logging_setup import progress_bar
    from paperhunter.utils.token_counter import estimate_tokens

    with Catalog(settings.catalog.path) as catalog, documents.exclusive(catalog):
        plan = builder.plan(catalog, args.sample, force=args.force)
        if not plan.papers and not plan.good:
            raise InfraError("nessun documento pronto: esegui prima "
                             f"«{corpora.command('ingest')}»")
        print(f"Schede già buone: {len(plan.good)}; da fare: {len(plan.papers)}")
        model = model_for_role("cards")
        if others := sum(card.provenance.model != model for card in plan.good):
            print(f"  {others} sono di un altro modello: restano, se non le rifai con --force")
        if before := builder.of_before(plan.good):
            print(f"  {before} sono fatte con un prompt di prima (cards.accepted_prompts), e "
                  "restano: se da allora hai cambiato tema o scope, vanno rifatte con --force")
        if not plan.papers:
            return 0
        if provisional := untried(catalog):
            print(f"Documenti da passare a '{corpora.command('resolve')}', per il titolo o per le "
                  f"opere che citano: {provisional}. Dicono quali frasi parlano del lavoro: senza, "
                  "una scheda può risultare non valida")
        tokens = sum(estimate_tokens(builder.prompt_for(paper)) for paper in plan.papers)
        output = builder.TYPICAL_OUTPUT + builder.TYPICAL_THINKING * settings.cards.thinking
        cost = _cost(model, tokens, output * len(plan.papers))
        print(f"Token d'ingresso: circa {tokens}; costo, senza ritentativi: {cost}")
        if args.dry_run:
            return 0
        failed: Counter = Counter()
        invalid = 0
        for card in progress_bar(builder.write_all(plan.papers, builder.chat()), "Schede",
                                 total=len(plan.papers)):
            invalid += bool(card.provenance.errors)
            failed.update(card.provenance.errors)
    print(f"Schede fatte: {len(plan.papers) - invalid} buone, {invalid} non valide")
    if invalid:
        rules = ", ".join(f"{rule}: {n}" for rule, n in failed.most_common())
        raise Incomplete(f"{invalid} schede non rispettano le regole ({rules}): "
                         f"«{corpora.command('cards')}» le ritenta")
    return 0


# ═══════════════════════════════════════════════════════════════════════════
# Subcommand: map
# ═══════════════════════════════════════════════════════════════════════════


def cmd_map(args: argparse.Namespace) -> int:
    """La mappa del corpus dalle schede (``structure.corpus_map``), in ``<output.base_dir>/map``.

    Si pagano solo i vettori dei paper nuovi o con una scheda cambiata.
    """
    from paperhunter import corpora
    from paperhunter.catalog import documents
    from paperhunter.catalog.store import Catalog
    from paperhunter.config import settings
    from paperhunter.indexing.embedder import Embedder
    from paperhunter.structure import corpus_map

    folder = Path(settings.output.base_dir) / "map"
    with Catalog(settings.catalog.path) as catalog, documents.exclusive(catalog), (
            Embedder()) as embedder:
        decided = corpus_map.decisions(catalog, folder)
        corpus = corpus_map.read(catalog, decided)
        if corpus.off_scope and not corpus.cards:
            corpus_map.save(None, corpus, decided, folder)
            raise InfraError("tutti i paper risultano fuori tema: rivedili in "
                             f"{folder / corpus_map.REVIEW_NAME} (colonna «decision»: sì, no)")
        if not corpus.cards:
            raise InfraError("nessun paper da mettere nella mappa: servono schede valide di lavori "
                             f"riconosciuti («{corpora.command('resolve')}», poi "
                             f"«{corpora.command('cards')}»)")
        print("Vettori da pagare: "
              f"{len(embedder.missing(map(corpus_map.sha_of, corpus.cards)))}")
        found = corpus_map.build(corpus, corpus_map.vectors_of(corpus.cards, embedder),
                                 embedder.model)
        corpus_map.check_unchanged(catalog, folder, decided)
        corpus_map.save(found, corpus, decided, folder)
    print("\n".join(corpus_map.summary(found, decided)))
    print(f"Mappa: {folder / corpus_map.MAP_NAME}\nDa rivedere (colonna «decision»: sì, no), poi "
          f"rilancia: {folder / corpus_map.REVIEW_NAME}")
    return 0


# ═══════════════════════════════════════════════════════════════════════════
# Subcommand: outline
# ═══════════════════════════════════════════════════════════════════════════


def cmd_outline(args: argparse.Namespace) -> int:
    """L'outline del survey dalla mappa del corpus (``structure.outline``), da rivedere a mano prima
    di ``write``. Uno che c'è già non si rifà senza ``--force``; ``--keep`` lo tiene anche se la
    mappa è cambiata."""
    from paperhunter import corpora, runs
    from paperhunter.cards import builder
    from paperhunter.catalog import documents
    from paperhunter.catalog.store import Catalog
    from paperhunter.config import settings
    from paperhunter.indexing.embedder import Embedder
    from paperhunter.structure import corpus_map, differences, outline
    from paperhunter.utils.token_counter import estimate_tokens

    folder = Path(settings.output.base_dir) / "map"
    with Catalog(settings.catalog.path) as catalog, documents.exclusive(catalog):
        found = corpus_map.current(catalog, folder)
        made = None if args.force else outline.there(folder, found, args.keep)
        surveys = [work_id for work_id, why in found.left_out.items() if why == "related_survey"]
        cards = builder.of_works(catalog, [*found.works, *surveys])
    def homeless() -> None:
        if left := len(outline.homeless(made, found)):
            print(f"Paper della mappa che non sono in nessuna sottosezione: {left}, in fondo a "
                  f"{folder / 'outline.md'}, coi codici da mettere in «papers»")

    if made and made.map_sha == found.input_sha:
        others = differences.unlike(found, cards, differences.saved(folder))
        print(f"L'outline di questa mappa c'è già: {folder / outline.NAME} (--force ne fa un "
              "altro e mette da parte questo). Riscritto "
              f"{outline.show(made, found, cards, others, folder)}")
        homeless()
        return 0
    runs.record_input("corpus_map", folder / corpus_map.MAP_NAME)
    llm = outline.chat()
    with Embedder() as embedder:
        mapped = cards[:len(found.works)]
        asked = differences.questions(found, mapped, corpus_map.vectors_of(mapped, embedder))
    if left := asked.keys() - differences.known(asked, folder).keys():
        cost = _cost(llm.model, sum(estimate_tokens(asked[one].prompt) for one in left))
        print(f"Paper che somigliano meno agli altri: {len(asked)}, da leggere accanto ai più "
              f"vicini: {len(left)}. Costo, senza ragionamento: {cost}")
    notes = differences.read(asked, llm, folder)
    others = differences.unlike(found, cards, notes)
    if asked:
        print(f"Dei {len(asked)} che somigliano meno agli altri, {sum(map(bool, others.values()))} "
              f"hanno qualcosa che gli altri non hanno: {folder / differences.NAME}")
    if left := len(asked) - len(notes):
        print(f"Senza una risposta su che cosa hanno di diverso: {left}")
    if made:  # quello di prima, sulla mappa di adesso
        path = outline.save(made.model_copy(update={"map_sha": found.input_sha}), found, cards,
                            others, folder)
        print(f"L'outline di prima resta, sulla mappa di adesso: {path}")
        homeless()
        return 0
    tokens = estimate_tokens(outline.prompt_for(found, cards, others))
    cost = _cost(llm.model, tokens, outline.TYPICAL_OUTPUT)
    print(f"Paper: {len(found.works)}. Token d'ingresso dell'outline: circa {tokens}; costo, senza "
          f"ragionamento e ritentativi: {cost}")
    made = outline.propose(found, cards, others, llm)
    path = outline.save(made, found, cards, others, folder)
    units = [len(unit.papers) for section in made.sections for unit in section.units]
    print(f"Outline: {len(made.sections)} sezioni, {len(units)} sottosezioni, da {min(units)} a "
          f"{max(units)} paper"
          + (f"; {len(surveys)} rassegne in Related Surveys" if surveys else ""))
    if made.made_by == "code":
        print("Le proposte del modello non andavano: viene dai soli gruppi della mappa, coi titoli "
              "da riscrivere (o --force per riprovare)")
    print(f"Da rivedere: {path.with_suffix('.md')}; si corregge in {path}, poi "
          f"«{corpora.command('write')}»")
    _say_forecast(outline.sections_of(made, settings.structure.body_words))
    return 0


# ═══════════════════════════════════════════════════════════════════════════
# Subcommand: prepare
# ═══════════════════════════════════════════════════════════════════════════

# L'outline è l'ultimo: se ce n'è uno di un'altra mappa il comando si ferma lì, e a rifarlo decide
# chi lo ha corretto.
_STEPS = (("ingest",), ("resolve",), ("index",), ("cards",), ("map",), ("corpus", "release"),
          ("outline",))


def cmd_prepare(args: argparse.Namespace) -> int:
    """Dai PDF a ciò che ``write`` pretende: i comandi che servono, uno dopo l'altro, ognuno nel suo
    run e col suo tetto di spesa.

    Ognuno fa solo ciò che manca: dopo un arresto si riprende da lì. Se dei documenti restano
    indietro (``Partial``) il passo si rifà una volta, poi si va avanti con gli altri, e alla fine
    lo si dice.
    """
    from paperhunter import corpora
    from paperhunter.config import settings
    from paperhunter.errors import Partial
    from paperhunter.resolve.sources.dblp_dump import DblpIndex

    DblpIndex().close()  # se manca, meglio saperlo prima dell'ingest, che può durare ore
    shared = [*(("--config", args.config) if args.config else ()),
              *(("--corpus", args.corpus) if args.corpus else ()),
              *(("--verbose",) if args.verbose else ())]
    parser, behind = build_parser(), []
    for n, step in enumerate(_STEPS, start=1):
        name, words = " ".join(step), [*shared, *step]
        if name == "corpus release":  # la bibliografia, dove la cerca ``write``
            words += ["--out", str(settings.output.base_dir)]
        print(f"\n── {n}/{len(_STEPS)}: {name} ──")
        for _ in range(2):
            try:
                _execute(argparse.Namespace(**vars(parser.parse_args(words)), words=words))
            except SystemExit as exc:
                code = _exit_status(exc.code)
            if not isinstance(code, Partial):
                break
        else:
            behind.append(name)
            continue
        if code:
            print(f"\nFermo a «{name}» (exit {code}). " + (
                "Tutto il resto è pronto: per tenere l'outline che c'è, e aggiungerci a mano i "
                f"paper nuovi, «{corpora.command('outline --keep')}»; per uno nuovo, che lo mette "
                f"da parte, «{corpora.command('outline --force')}»"
                if name == "outline" and code == 2 else
                "Lo stesso comando riprende da qui."))
            return code
    if behind:
        print(f"\nNon tutti i documenti sono passati da: {', '.join(behind)}. Il survey si può "
              "scrivere, senza di loro; che cosa manca lo dicono quei comandi")
    print(f"\nPronto: rivedi l'outline, poi «{corpora.command('write')}»")
    return 0


# ═══════════════════════════════════════════════════════════════════════════
# Subcommand: write
# ═══════════════════════════════════════════════════════════════════════════


def cmd_write(args: argparse.Namespace) -> int:
    """Scrive il survey dall'outline (``agents.pipeline``), o ne riprende uno (``--resume``); con
    ``--reuse`` tiene le sezioni di un altro run che l'outline chiede ancora uguali."""
    if args.resume:
        return _write_resume(args)
    from paperhunter import runs
    from paperhunter.agents import context, evidence, reuse
    from paperhunter.agents.pipeline import run_pipeline
    from paperhunter.config import settings
    from paperhunter.runs.checkpoints import CheckpointDirError, ResumeRefused
    from paperhunter.structure import methodology
    from paperhunter.structure import outline as outlines

    logger = logging.getLogger("paperhunter.write")
    folder = Path(settings.output.base_dir) / "map"
    path = Path(args.outline) if args.outline else folder / outlines.NAME
    planned = outlines.read(path)
    logger.info(f"Outline: {path}")
    if warning := outlines.behind(planned, folder):
        logger.warning(warning)
    units, before = outlines.sections_of(planned, settings.structure.body_words), None
    if args.reuse is None:
        _say_forecast(units, args.budget_eur, by_role=args.dry_run)
        if args.dry_run:
            return 0
    else:
        try:
            before = _written_before(args.reuse)
        except ResumeRefused as e:
            logger.error(f"--reuse {args.reuse}: {e}; comando non eseguito")
            return 1
    # Ciò che il run ha già si toglie solo quando si sa di poter scrivere.
    with evidence.opened() as found:
        outline, sections, facts = methodology.complete(planned, folder)
        kept = reuse.Kept({}, {}, {})
        if before:
            # Che cosa resta dipende anche dall'indice: solo adesso si sa quanto costa il resto.
            kept = reuse.of(outline, before.checkpoint.data, found)
            if not kept.sections:
                logger.error(f"--reuse {args.reuse}: nessuna sua sottosezione approvata è ancora "
                             "come la chiede l'outline, con le stesse fonti. Se quel run si è "
                             "fermato prima dei giudici, riprendilo con --resume; per scrivere "
                             "tutto da capo togli --reuse; comando non eseguito")
                return 1
            _say_kept(outline, kept.sections, args.reuse)
            _say_forecast([unit for unit in outline if unit.key not in kept.sections | sections],
                          args.budget_eur, by_role=args.dry_run, whole=outline)
            if args.dry_run:
                return 0
            runs.record_input("reused", before.path)
            facts["reused"] = methodology.Fact(len(kept.sections), "checkpoint: metadata.reused")
        runs.record_input("outline", path)
        found.prepare(outline)
        try:
            store = _fresh_checkpoint_store(saving=not args.no_checkpoint)
        except CheckpointDirError as e:
            logger.error(f"Checkpoint del run non utilizzabili ({e}); comando non eseguito")
            return 1
        methodology.save(methodology.illustrated(outline, facts))
        if before:
            context.carry(before.path.parent.parent, kept.was)
        state = run_pipeline(outline, sections=sections | kept.sections, results=kept.results,
                             evidence=found, store=store)
        _say_coverage(found.coverage(state))
    return _publish(state, args)


def _written_before(run_id: str):
    """L'ultimo checkpoint di quel run, per ``--reuse``.

    ``ResumeRefused`` se non ne ha uno che si possa usare; se è il run di adesso, perché un
    ``write`` nuovo gli toglie i checkpoint; se le sue sezioni le hanno fatte altri modelli, perché
    la metodologia ne nomina uno per ruolo. ``lead_writer`` può cambiare: ciò che scrive lui si
    rifà comunque.
    """
    from paperhunter import runs
    from paperhunter.agents import reuse
    from paperhunter.runs import checkpoints

    ctx = runs.current()
    if ctx is not None and ctx.run_id == run_id:
        raise checkpoints.ResumeRefused("è il run di adesso: serve un altro --run-id")
    folder, problem = checkpoints.locate_run(run_id)
    if problem:
        raise checkpoints.ResumeRefused(f"{folder}: {problem}")
    point = checkpoints.last_point(checkpoints.store_for_listing(folder))[0]
    try:
        reuse.check(point.checkpoint.data)
    except (KeyError, TypeError, ValueError) as exc:
        raise checkpoints.ResumeRefused("l'ha scritto una versione del programma che questa non sa "
                                        f"leggere ({type(exc).__name__})") from exc
    then, now = point.checkpoint.key.models, checkpoints.config_models()
    if changed := sorted(role for role in then.keys() | now.keys()
                         if then.get(role) != now.get(role) and role not in (
                             "lead_writer", "embedding", "embedding_provider")):
        raise checkpoints.ResumeRefused("le sue sezioni le hanno fatte altri modelli (" + ", ".join(
            f"{role}: {then.get(role, 'nessuno')}" for role in changed) + ")")
    return point


def _say_kept(outline, kept, run_id: str) -> None:
    """Che cosa resta di quel run, e che cosa si riscrive."""
    body = [unit for unit in outline if unit.papers]
    print(f"Dal run {run_id} restano {len(kept)} sottosezioni su {len(body)}, già approvate. Si "
          "riscrivono le parti che parlano di tutto il survey" + "".join(
              f"\n  e «{unit.title}»" for unit in body if unit.key not in kept))


def _say_forecast(sections, budget: float | None = None, by_role: bool = False,
                  whole=()) -> None:
    """Quanto c'è da scrivere, quanto costerà, circa, e il tetto di ``write`` (``budget``: quello
    di ``--budget-eur``); ``by_role``: il costo anche ruolo per ruolo; ``whole``: tutto l'outline,
    se se ne scrive solo una parte. Senza il listino di OpenRouter non si sa, e ``write`` si fermerà
    da sé alla prima richiesta."""
    from paperhunter.agents import forecast
    from paperhunter.errors import LLMUnavailable
    from paperhunter.llm import cost_meter

    asked, words, forced = forecast.words(sections)
    print(f"Da scrivere: circa {words} parole su {sum(len(unit.papers) for unit in sections)} "
          "paper, e le tabelle")
    if forced > asked / 10:
        print(f"  (ne chiedi {asked}, ma chi confronta dei paper ha bisogno di almeno due "
              "capoversi e una chiusura:\n  per un testo più corto ci vogliono meno sottosezioni)")
    try:
        uses = forecast.of(sections, whole)
    except LLMUnavailable as exc:
        logger.warning("Costo non stimato: %s", exc)
        return
    low = sum(use.cost for use in uses)
    high = low * forecast.DEARER
    if by_role:
        for use in uses:
            print(f"  {use.role:<12} {use.model:<36} {use.read / 1e6:>6.2f} M token letti "
                  f"{use.written / 1e6:>6.2f} M scritti {use.cost:>7.2f} $")
    print(f"Costo stimato coi modelli di adesso: fra {low:.1f} e {high:.1f} $")
    cap, source = cost_meter.cap_for("write", budget)
    print("Tetto di spesa: " + ("nessuno" if math.isinf(cap) else f"{cap:.2f} € ({source})"))
    if cap < high:
        logger.warning("Il tetto può non bastare: raggiunto quello, write si ferma (exit 5), e si "
                       "riprende con --resume e un --budget-eur più alto")


def _publish(state, args) -> int:
    """I file del survey, o della bozza (allora esce con 1)."""
    from paperhunter.agents.state import PipelinePhase
    from paperhunter.postprocessing import survey_files

    made = survey_files.publish(state, export=not args.no_export, template=args.template)
    if made and made.with_name("survey.tex").is_file():
        print(f"Per il PDF: {survey_files.pdf_command(made, args.template)}")
    return 0 if state["current_phase"] == PipelinePhase.COMPLETED.value else 1


def _say_coverage(papers) -> None:
    """Quanti paper dell'outline il survey ha mostrato al Writer e citato."""
    if papers:
        from paperhunter.agents.context import COVERAGE_NAME

        shown = sum(paper["shown"] for paper in papers)
        cited = sum(bool(paper["cited_in"]) for paper in papers)
        print(f"Paper dell'outline: {len(papers)}, mostrati al Writer {shown}, citati {cited} "
              f"({COVERAGE_NAME})")
        unlike, others = ([paper["sentences"] for paper in papers if paper["unlike"] is which]
                          for which in (True, False))
        if unlike and others:
            print(f"I {len(unlike)} che somigliano meno agli altri: "
                  f"{sum(unlike) / len(unlike):.1f} frasi l'uno, gli altri "
                  f"{sum(others) / len(others):.1f}")


def _fresh_checkpoint_store(*, saving: bool):
    """I checkpoint del run per un ``write`` nuovo, vuoti; None senza un run. Va da parte anche il
    survey di prima.

    ``CheckpointDirError`` (nulla tolto) se la cartella del run o ``checkpoints/`` non sono
    cartelle vere.
    """
    from paperhunter import runs
    from paperhunter.agents.context import CONTEXT_NAME, COVERAGE_NAME
    from paperhunter.postprocessing import survey_files
    from paperhunter.runs import checkpoints

    logger = logging.getLogger("paperhunter.write")
    ctx = runs.current()
    if ctx is None:
        survey_files.clear()
        logger.warning("Nessun run attivo: write senza checkpoint")
        return None
    store = checkpoints.CheckpointStore.for_run(ctx.run_dir, ctx.run_id, saving=saving)
    removed = store.clear()
    survey_files.clear()
    for name in (CONTEXT_NAME, COVERAGE_NAME):  # dicono cose del write di prima
        (ctx.run_dir / name).unlink(missing_ok=True)
    if removed:
        logger.info(f"Run {ctx.run_id} riaperto senza --resume: tolti {removed} checkpoint")
    return store


def _write_resume(args) -> int:
    """Riprende il run ``--resume <run_id>`` dal suo ultimo checkpoint della pipeline non FAILED.

    Il run è già stato riaperto da ``_start_run_log`` (stesse impronte, altrimenti exit 1
    prima del comando). Qui si rifiuta con exit 1, senza eseguire alcun nodo, un run senza
    checkpoint utilizzabili o con piano, indice o modelli cambiati; con ``--outline`` anche un
    outline diverso dal piano del run.
    """
    from paperhunter import runs
    from paperhunter.agents import evidence
    from paperhunter.agents.pipeline import run_pipeline_from_checkpoint
    from paperhunter.agents.state import (SectionStatus, get_outline_from_state,
                                          get_sections_from_state)
    from paperhunter.config import settings
    from paperhunter.runs import checkpoints
    from paperhunter.structure import methodology
    from paperhunter.structure import outline as outlines

    logger = logging.getLogger("paperhunter.write")
    ctx = runs.current()
    if ctx is None or ctx.run_id != args.resume:
        logger.error(f"--resume {args.resume}: run non aperto; comando non eseguito")
        return 1
    store = checkpoints.CheckpointStore.for_run(ctx.run_dir, ctx.run_id, resuming=True,
                                                saving=not args.no_checkpoint)
    given = None
    if args.outline:
        given = outlines.sections_of(outlines.read(Path(args.outline)),
                                     settings.structure.body_words)
        runs.record_input("outline", Path(args.outline))
    try:
        point = checkpoints.prepare_resume(store)
        planned = get_outline_from_state(point.checkpoint.data)
        if given is not None and given != methodology.asked(planned):
            raise checkpoints.ResumeRefused("l'outline passato è diverso dal piano del run")
    except checkpoints.ResumeRefused as e:
        logger.error(f"Ripresa del run {ctx.run_id} rifiutata: {e}")
        return 1
    runs.record_input("checkpoint", point.path)

    with evidence.opened(resuming=True) as found:
        # Una sezione verificata non si riscrive: che ai suoi paper sia successo qualcosa non conta.
        done = {key: draft for key, draft in get_sections_from_state(point.checkpoint.data).items()
                if draft.status in (SectionStatus.VERIFIED, SectionStatus.FINALIZED)}
        found.prepare((unit for unit in planned if unit.key not in done),
                      {key for draft in done.values() for key in draft.unique_citation_keys()})
        state = run_pipeline_from_checkpoint(store, point, evidence=found)
        _say_coverage(found.coverage(state))
    return _publish(state, args)


# ═══════════════════════════════════════════════════════════════════════════
# Subcommand: query
# ═══════════════════════════════════════════════════════════════════════════

def cmd_query(args: argparse.Namespace) -> int:
    """Cerca nell'indice dei passaggi (``indexing.retrieval_service``), anche in modo interattivo.

    «Nessun risultato» vuol dire che la ricerca è riuscita e non c'è niente: un guasto esce col suo
    codice.
    """
    from paperhunter.catalog.store import Catalog
    from paperhunter.config import settings
    from paperhunter.errors import DataError, IndexNotReady
    from paperhunter.indexing import retrieval_service, vector_index

    filters: dict = {}
    if args.category:
        filters["category"] = args.category
    if args.year_min or args.year_max:
        filters["year"] = (args.year_min, args.year_max)

    with (retrieval_service.opened() as retrieval,
          Catalog(settings.catalog.path) as catalog):
        try:
            vector_index.require_current(catalog)
        except (IndexNotReady, DataError) as exc:  # si cerca lo stesso in quello che c'è
            logging.getLogger("paperhunter.query").warning("Risultati forse incompleti: %s", exc)

        def answer(question: str) -> None:
            hits = retrieval.search_passages(question, filters=filters, k=args.n_results)
            print(f"\n--- {question[:80]} ---" if hits else "\nNessun risultato trovato.\n")
            for hit in hits:
                work = catalog.get_work(
                    catalog.work_for_doc(hit.passage.doc_id) or hit.passage.work_id)
                about = "non è più nel corpus" if work is None else (
                    f"{work.title} ({work.year})" if work.year else work.title)
                name = work and work.bibtex_key or hit.passage.work_id
                print(f"\n[{hit.rank}] [{name}] {about} (punteggio {hit.score:.4f})")
                print(f"    {' > '.join(hit.passage.section_path)}")
                print(f"    {hit.passage.text[:300]}")

        if args.question:
            answer(args.question)
            return 0
        print("\n  Query interattiva — digita 'quit' per uscire\n")
        while True:
            try:
                question = input("  Domanda: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\n")
                return 0
            if question.lower() in ("quit", "exit", "q", ""):
                return 0
            answer(question)


# ═══════════════════════════════════════════════════════════════════════════
# Subcommand: stats
# ═══════════════════════════════════════════════════════════════════════════

def cmd_stats(args: argparse.Namespace) -> int:
    """Che cosa c'è: catalogo, indice, schede, ultimo survey, run.

    Ciò che non si legge si mostra col suo errore, non come assente, e il resto si mostra lo stesso;
    il comando esce col codice del primo guasto. Un catalogo o un indice mai creato non è un guasto.
    """
    from paperhunter.errors import exit_code_for

    code = 0
    for name, read in (("Corpus", _corpus_stats), ("Catalogo", _catalog_stats),
                       ("Indice", _index_stats),
                       ("Schede", _cards_stats), ("Survey", _survey_stats), ("Run", _run_stats)):
        try:
            print(f"{name}: {read()}")
        except (PaperHunterError, OSError) as exc:
            said = f"{type(exc).__name__}: {exc}"
            print(f"{name}: errore ({said})")
            logging.getLogger("paperhunter.stats").error("%s: non si legge (%s)", name, said)
            code = code or exit_code_for(exc)
    return code


def _corpus_stats() -> str:
    from paperhunter import corpora

    found = corpora.current()
    return (f"{found.name or 'quello di config.yaml'}, sul tema "
            f"«{found.topic or 'non ancora scritto'}»: {found.pdfs} PDF")


def _catalog_stats() -> str:
    from paperhunter import corpora
    from paperhunter.catalog.documents import counts
    from paperhunter.catalog.store import Catalog
    from paperhunter.config import settings

    if not Path(settings.catalog.path).exists():
        return f"non creato ({corpora.command('ingest')})"
    with Catalog(settings.catalog.path) as catalog:
        found = counts(catalog)
    return "\n".join([f"{found['total']} documenti",
                      *(f"  {name}: {count}" for part in ("by_status", "by_category")
                        for name, count in found[part].items())])


def _index_stats() -> str:
    from paperhunter import corpora
    from paperhunter.indexing import vector_index

    if not vector_index.manifest_path(vector_index.collection_name()).exists():
        return f"non costruito ({corpora.command('index')})"
    points = vector_index.read_manifest().points
    return f"{sum(points.values())} passaggi di {len(points)} documenti"


def _cards_stats() -> str:
    from paperhunter.config import settings

    try:
        return str(sum(p.suffix == ".json" for p in Path(settings.cards.dir).iterdir()))
    except FileNotFoundError:
        return "0"


def _survey_stats() -> str:
    from paperhunter.postprocessing import survey_files

    return str(survey_files.latest() or "nessuno")


def _run_stats() -> str:
    from paperhunter.runs import checkpoints

    found = checkpoints.run_dirs()
    saved = sum(bool(checkpoints.checkpoint_files(folder)) for folder in found)
    return f"{len(found)} (con checkpoint: {saved})"


# ═══════════════════════════════════════════════════════════════════════════
# Subcommand: export
# ═══════════════════════════════════════════════════════════════════════════

def cmd_export(args: argparse.Namespace) -> int:
    """Esporta il survey in LaTeX / BibTeX, e in PDF."""
    from paperhunter import corpora
    from paperhunter.postprocessing import survey_files
    logger = logging.getLogger("paperhunter.export")

    source = Path(args.input_file) if args.input_file else survey_files.latest()
    if source is None:
        logger.error(f"Nessun survey finito tra i run: esegui '{corpora.command('write')}', o "
                     "indica il file con --input.")
        return 1
    if not source.is_file():
        logger.error(f"File non trovato: {source}")
        return 1

    logger.info(f"Sorgente: {source}")
    survey_files.export_survey(
        source, Path(args.output) if args.output else source.parent,
        bib=args.bib_only or not args.latex, latex=args.latex or args.pdf or not args.bib_only,
        other_bib=args.bib_file, template=args.template, title=args.title,
        author=args.author or "", pdf=args.pdf,
    )
    return 0


# ═══════════════════════════════════════════════════════════════════════════
# Subcommand: cleanup
# ═══════════════════════════════════════════════════════════════════════════

def _estimate_paper_date(pdf_path: Path, published: str | None = None,
                         ) -> tuple[int | None, int | None]:
    """Anno e mese di un paper, dal nome del file o dalla data del catalogo (``AAAA``, ``AAAA-MM``
    o ``AAAA-MM-GG``); None ciò che non si sa."""
    stem = pdf_path.stem

    # 1. Prova a estrarre ArXiv ID dal filename (YYMM.NNNNN)
    m = re.search(r'(\d{2})(\d{2})\.\d{4,5}', stem)
    if m:
        yr = 2000 + int(m.group(1))
        mo = int(m.group(2))
        if 1 <= mo <= 12 and 2000 <= yr <= 2100:
            return yr, mo

    # 2. Dalla data nota al catalogo
    m = re.match(r"(\d{4})(?:-(\d{2}))?", published or "")
    if m:
        return int(m.group(1)), int(m.group(2)) if m.group(2) else None

    # 3. Ripiego: anno dal nome del file (cerco un 4-digit che sembri un anno)
    for m2 in re.finditer(r'(\d{4})', stem):
        yr = int(m2.group(1))
        if 2015 <= yr <= 2100:
            return yr, None

    return None, None


def _date_in_range(
    year: int | None,
    month: int | None,
    date_from: str | None,
    date_to: str | None,
) -> bool | None:
    """Verifica se (year, month) cade nell'intervallo [date_from, date_to].

    Restituisce None se year è None (impossibile determinare).
    date_from/date_to sono in formato YYYY-MM.
    """
    if year is None:
        return None  # indeterminato

    def _parse_ym(s: str) -> tuple[int, int]:
        parts = s.split("-")
        return int(parts[0]), int(parts[1])

    paper_ym = (year, month or 1)  # se mese ignoto, usa gennaio (conservativo per range)

    if date_from:
        from_y, from_m = _parse_ym(date_from)
        if paper_ym < (from_y, from_m):
            return False

    if date_to:
        to_y, to_m = _parse_ym(date_to)
        # mese ignoto → conservativo: potrebbe essere qualsiasi mese dell'anno
        if month is None:
            # Se l'anno è fuori range sicuro, filtra
            if year < (int(date_from.split("-")[0]) if date_from else 0):
                return False
            if year > int(date_to.split("-")[0]) if date_to else 9999:
                return False
            # Se anno uguale a to_y, lo includiamo perché non sappiamo il mese
            return True
        if paper_ym > (to_y, to_m):
            return False

    return True


def cmd_cleanup(args: argparse.Namespace) -> int:
    """Elimina paper scaricati in base a un intervallo di date.

    Se c'è il catalogo, un documento che perde l'ultimo file esce dal corpus con il motivo.
    """
    from paperhunter.catalog import documents
    from paperhunter.catalog.store import Catalog
    from paperhunter.config import settings

    if not Path(settings.catalog.path).exists():
        return _cleanup(args, None)

    class Undo(Exception):
        """Annulla l'allineamento del catalogo: un'anteprima non cambia niente."""

    with Catalog(settings.catalog.path) as catalog:
        if not args.dry_run:
            with documents.exclusive(catalog):
                return _cleanup(args, catalog)
        with suppress(Undo), catalog.transaction():
            code = _cleanup(args, catalog)
            raise Undo
        return code


def _cleanup(args: argparse.Namespace, catalog) -> int:
    from paperhunter.catalog.acquisition import relative_to
    from paperhunter.catalog.documents import delete_file, publication_dates, scan, sync
    from paperhunter.config import settings
    from paperhunter.search import dialog

    logger = logging.getLogger("paperhunter.cleanup")

    pdf_root = settings.ingestion.pdf_base_dir
    pdf_dir = Path(args.pdf_dir or pdf_root)
    date_from = args.date_from
    date_to = args.date_to
    dry_run = args.dry_run
    include_unknown = args.include_unknown

    if not date_from and not date_to:
        logger.error("Specifica almeno --date-from o --date-to.")
        return 1

    if not pdf_dir.is_dir():
        logger.error(f"Directory non trovata: {pdf_dir}")
        return 1

    published = {}
    if catalog is not None:
        if Path(pdf_root).is_dir():
            # Un file copiato o spostato dopo l'ultimo ingest cambia date e ultime copie.
            sync(catalog, scan(pdf_root), mapping=settings.ingestion.category_mapping)
        published = publication_dates(catalog)

    # Scansiona tutti i PDF
    category_filter = getattr(args, "category", None)
    if category_filter:
        # Cerca sottocartella
        cat_dir = pdf_dir / category_filter
        if cat_dir.is_dir():
            all_pdfs = sorted(cat_dir.rglob("*.pdf"))
        else:
            # Cerca partial match
            candidates = [d for d in pdf_dir.iterdir() if d.is_dir() and category_filter.lower() in d.name.lower()]
            if candidates:
                all_pdfs = []
                for c in candidates:
                    all_pdfs.extend(c.rglob("*.pdf"))
                all_pdfs = sorted(all_pdfs)
            else:
                logger.error(f"Categoria non trovata: {category_filter}")
                return 1
    else:
        all_pdfs = sorted(pdf_dir.rglob("*.pdf"))
    logger.info(f"Trovati {len(all_pdfs)} PDF in {pdf_dir}")

    to_delete: list[tuple[Path, int | None, int | None, str]] = []
    unknown: list[Path] = []

    for pdf in all_pdfs:
        year, month = _estimate_paper_date(pdf, published.get(relative_to(pdf_root, pdf)))

        if year is None:
            unknown.append(pdf)
            if include_unknown:
                to_delete.append((pdf, None, None, "data sconosciuta"))
            continue

        in_range = _date_in_range(year, month, date_from, date_to)
        if in_range is True:
            month_str = f"-{month:02d}" if month else ""
            to_delete.append((pdf, year, month, f"{year}{month_str}"))
        elif in_range is None:
            unknown.append(pdf)
            if include_unknown:
                to_delete.append((pdf, None, None, "data sconosciuta"))

    # Report
    range_str = f"{date_from or '*'} → {date_to or '*'}"
    logger.info(f"Intervallo richiesto: {range_str}")
    logger.info(f"Paper nel range: {len(to_delete)}")
    logger.info(f"Paper con data sconosciuta: {len(unknown)}")

    if not to_delete:
        logger.info("Nessun paper da eliminare.")
        return 0

    for i, (pdf, _, _, date_label) in enumerate(to_delete, 1):
        print(f"  {i:3d}. [{date_label}] {pdf.name}")

    if dry_run:
        logger.info(f"[DRY RUN] {len(to_delete)} file verrebbero eliminati. Nessuna modifica effettuata.")
        return 0

    # Conferma interattiva (se non --yes)
    if not args.yes:
        answer = dialog.ask(f"\nEliminare {len(to_delete)} file? (s/n)", "n")
        if answer.lower() not in dialog.YES:
            logger.info("Operazione annullata.")
            return 0

    # Eliminazione
    deleted = 0
    errors = 0

    for pdf, yr, mo, date_label in to_delete:
        relative = relative_to(pdf_root, pdf)
        try:
            if catalog is not None and relative is not None:
                delete_file(catalog, pdf_root, relative,
                            reason=f"cleanup {range_str}: {date_label}")
            else:
                pdf.unlink()
            deleted += 1
            logger.debug(f"Eliminato: {pdf}")
        except OSError as e:
            logger.error(f"Errore eliminando {pdf}: {e}")
            errors += 1

    logger.info(f"Cleanup completato: {deleted} eliminati, {errors} errori")
    return 0 if errors == 0 else 1


def cmd_checkpoint(args: argparse.Namespace) -> int:
    """Checkpoint dei run (``output/runs/<run_id>/checkpoints/``): list, delete, clear.

    La cartella dei run si segue anche se è un link; sotto di lei nulla (``locate_run``): un run
    o una cartella ``checkpoints/`` che sono link si saltano nell'elenco e si rifiutano (exit 1)
    se nominati.
    """
    from paperhunter.runs import checkpoints

    action = getattr(args, "ckpt_action", None)
    run_id = getattr(args, "ckpt_run", None)
    if action not in ("list", "delete", "clear", None):
        print("Usa: paperhunter checkpoint [list [RUN_ID] | delete RUN_ID CHIAVE | clear RUN_ID]")
        return 1
    base = checkpoints.runs_base()

    if action in ("list", None) and run_id is None:
        rows = []
        for run_dir in checkpoints.run_dirs(base):
            try:
                entries = checkpoints.store_for_listing(run_dir).entries()
            except checkpoints.CheckpointDirError as e:
                rows.append(f"  {run_dir.name:44s} checkpoint non letti: {e}")
                continue
            if not entries:
                continue
            kinds = [e.checkpoint.kind for e in entries if e.checkpoint is not None]
            bad = sum(1 for e in entries if e.checkpoint is None)
            rows.append(
                f"  {run_dir.name:44s} pipeline {kinds.count(checkpoints.KIND_PIPELINE):>3d}  "
                f"sezioni {kinds.count(checkpoints.KIND_SECTION):>3d}  "
                f"{checkpoints.run_status(entries)}"
                + (f"  (non validi: {bad})" if bad else "")
            )
        if not rows:
            print("Nessun run con checkpoint.")
            return 0
        print("\n".join(rows))
        print(f"\nTotale: {len(rows)} run con checkpoint")
        return 0

    run_dir, problem = checkpoints.locate_run(run_id, base)
    if problem is not None:
        print(f"Run '{run_id}' in {base}: {problem}. Nessun checkpoint toccato.")
        return 1
    store = checkpoints.store_for_listing(run_dir)
    try:
        if action in ("list", None):
            return _print_run_checkpoints(store, run_id)
        if action == "delete":
            key = args.section_key
            removed = store.delete_sections(key)
            if not removed and not store.skipped:
                print(f"Nessun checkpoint della sezione '{key}' nel run '{run_id}'.")
                return 1
            print(f"Eliminati {removed} checkpoint della sezione '{key}' nel run '{run_id}'.")
            return _report_skipped(store, run_id)
        removed = store.clear()
    except checkpoints.CheckpointDirError as e:
        print(f"Checkpoint del run '{run_id}' non toccati: {e}")
        return 1
    print(f"Eliminati {removed} checkpoint del run '{run_id}'.")
    return _report_skipped(store, run_id)


def cmd_usage(args: argparse.Namespace) -> int:
    """Consumo di token e spesa dei run indicati, per ruolo; con ``--model`` la proiezione del
    costo delle stesse richieste chat ai prezzi base di listino di altri modelli
    (``paperhunter.runs.usage``).

    Sola lettura. Un id che non indica un run esce con 2 (``ConfigError``); con ``--model`` un
    modello assente dal listino esce con 2, il listino irraggiungibile con 3.
    """
    from paperhunter.runs import usage

    report = usage.collect(args.usage_runs)
    lines = usage.report_lines(report)
    if args.usage_models:
        lines += [""] + usage.projection(report, args.usage_models)
    print("\n".join(lines))
    return 0


_MAX_PROBLEMS = 20  # differenze che «corpus verify» elenca


def cmd_corpus(args: argparse.Namespace) -> int:
    """Catalogo del corpus (``catalog.path``): ``migrate`` lo crea, gli altri lo usano.

    ``import`` prende i PDF scaricati a mano, ognuno al posto del paper che mancava; ``add`` ne
    registra uno messo a mano nella cartella dei PDF, ``move`` cambia la categoria di un
    documento e ``remove`` lo toglie dal corpus (il file resta dov'è), ``release`` scrive l'elenco
    pubblicabile del corpus e la sua bibliografia. ``verify`` confronta cartella, catalogo, stadi
    dell'ingest e TEI salvati: esce con 4 se non tornano. ``snowball``, ``decide`` e ``fetch``: le
    opere che il corpus cita e non ha. ``new`` e ``list``: gli altri corpus, uno per tema
    (``paperhunter.corpora``).
    """
    from paperhunter import corpora
    from paperhunter.catalog import acquisition, documents
    from paperhunter.catalog.release import BIB_NAME, CSV_NAME, release
    from paperhunter.catalog.store import Catalog
    from paperhunter.config import settings

    if args.corpus_action == "new":
        folder = corpora.create(args.name, args.topic, scope=args.scope, title=args.title)
        print(f"Fatto {folder}. I PDF vanno in {folder / 'pdf'}, anche in sottocartelle; il tema "
              f"e il resto si cambiano in {folder / 'corpus.yaml'}.\n"
              f"Per lavorarci: {corpora.command('<comando>', args.name)}")
        return 0
    if args.corpus_action == "list":
        for one in (corpora.current(), *(
                other for other in corpora.known() if other.name != settings.corpus)):
            print(f"{one.name or '(config.yaml)'}: {one.pdfs} PDF, "
                  f"«{one.topic or 'senza un tema'}»")
        return 0
    if args.corpus_action == "import":
        from paperhunter.search import command

        return command.take_in([Path(one) for one in args.paths], everything=args.all)
    if args.corpus_action == "migrate":
        return _corpus_migrate(args)
    if args.corpus_action in (steps := {"snowball": _corpus_snowball, "decide": _corpus_decide,
                                        "fetch": _corpus_fetch}):
        return steps[args.corpus_action](args)
    pdf_dir, mapping = settings.ingestion.pdf_base_dir, settings.ingestion.category_mapping
    with Catalog(settings.catalog.path) as catalog:
        if args.corpus_action == "add":
            doc_id = acquisition.add_manual(catalog, args.file, pdf_dir=pdf_dir, mapping=mapping,
                                            category=args.category, reason=args.reason)
            print(f"Registrato {doc_id} in «{catalog.category_of(doc_id)}».")
        elif args.corpus_action == "move":
            doc_id, previous = acquisition.move(catalog, args.document, args.category,
                                                pdf_dir=pdf_dir, mapping=mapping,
                                                reason=args.reason)
            print(f"{doc_id}: da «{previous}» a «{args.category}».")
        elif args.corpus_action == "remove":
            doc_id = acquisition.find(catalog, args.document, pdf_dir)
            acquisition.remove(catalog, doc_id, reason=args.reason)
            print(f"{doc_id}: escluso dal corpus.")
        elif args.corpus_action == "verify":
            from paperhunter.ingestion import passages, tei_store

            problems = (documents.verify(catalog, pdf_dir) + tei_store.verify(catalog)
                        + passages.verify(catalog))
            for problem in problems[:_MAX_PROBLEMS]:
                print(f"  {problem}")
            if len(problems) > _MAX_PROBLEMS:
                print(f"  … e altri {len(problems) - _MAX_PROBLEMS}")
            if problems:
                raise CatalogError(f"cartella dei PDF e catalogo non tornano: {len(problems)} "
                                   f"differenze (un «{corpora.command('ingest')}» allinea file "
                                   "nuovi, spostati e riscritti; con --force rifà TEI e passaggi)")
            counts = documents.counts(catalog)
            print(f"Cartella e catalogo tornano: {counts['total']} documenti ("
                  + ", ".join(f"{name}: {n}" for name, n in counts["by_status"].items()) + ")")
        else:
            out = Path(args.out or Path(settings.output.base_dir) / "corpus_release")
            document = release(catalog, out)
            print(f"Release del corpus: {out / CSV_NAME} ({document.documents} documenti)")
            print(f"Bibliografia dei lavori riconosciuti: {out / BIB_NAME}")
            for counts in (document.by_level, document.by_category, document.by_acquisition):
                print("  " + ", ".join(f"{getattr(name, 'value', name)}: {n}"
                                       for name, n in counts.items()))
    return 0


def _corpus_snowball(args: argparse.Namespace) -> int:
    """``corpus snowball``: la lista delle opere che il corpus cita e non ha, da rivedere (exit 1 se
    è vuota). A video solo conteggi."""
    from paperhunter import corpora
    from paperhunter.catalog import documents
    from paperhunter.catalog.store import Catalog
    from paperhunter.config import settings
    from paperhunter.expansion import proposals, snowball
    from paperhunter.resolve.sources.arxiv import Arxiv
    from paperhunter.resolve.sources.http import Http
    from paperhunter.search import screening

    out = Path(args.out or Path(settings.output.base_dir) / "proposals")
    proposals.check(snowball.KIND, out)
    with Catalog(settings.catalog.path) as catalog, documents.exclusive(catalog), Http() as http:
        found = snowball.propose(catalog, Arxiv(http), screening.chat(), top=args.top,
                                 include=args.include)
    if found.unresolved:
        print(f"Voci delle bibliografie ancora da risolvere: {found.unresolved} su "
              f"{found.references}; dopo un «{corpora.command('resolve')}» la lista può cambiare")
    if not found.listed:
        print("Nessuna opera da proporre")
        for reason, n in sorted(Counter(
                entry.reason.partition(":")[0] for entry in found.outside).items()):
            print(f"  Rimaste fuori: {n} ({reason})")
        return 1
    access = Counter(entry.access.answer for entry in found.listed)
    print(f"Lista da rivedere: {proposals.save(found, out)} ({len(found.listed)} opere; accanto, "
          "la stessa in Markdown)")
    print("  Open access: " + ", ".join(f"{name}: {n}" for name, n in sorted(access.items())))
    print(f"  Rimaste fuori, col motivo nel Markdown: {len(found.outside)}")
    if found.unrecognized:
        print(f"  Citate altrettanto, ma non riconosciute da resolve: {len(found.unrecognized)}")
    return 0


def _corpus_decide(args: argparse.Namespace) -> int:
    """``corpus decide``: riporta nel catalogo le decisioni scritte in una lista. Esce con 1 se di
    un'opera approvata non si è potuta verificare l'identità."""
    from paperhunter.catalog import documents
    from paperhunter.catalog.store import Catalog
    from paperhunter.config import settings
    from paperhunter.expansion import proposals, snowball
    from paperhunter.resolve.resolver import Resolver
    from paperhunter.resolve.sources.arxiv import Arxiv
    from paperhunter.resolve.sources.crossref import Crossref
    from paperhunter.resolve.sources.dblp_dump import DblpIndex
    from paperhunter.resolve.sources.http import Http

    kind, rows = proposals.read(Path(args.list), {
        one.name: one for one in (snowball.KIND, proposals.RELATED)})
    with (Catalog(settings.catalog.path) as catalog, documents.exclusive(catalog),
          DblpIndex() as dblp, Http() as http):
        resolver = Resolver(catalog, dblp, Crossref(http), Arxiv(http))
        counts = proposals.decide(catalog, resolver, kind, rows,
                                  pdf_dir=settings.ingestion.pdf_base_dir)
    print(f"{kind.title}: {counts['relevant']} approvate, {counts['not_relevant']} "
          f"scartate, {counts['pending']} da decidere")
    if counts["error"]:
        print(f"Approvate, ma di identità non verificata (restano fuori): {counts['error']}")
    return 1 if counts["error"] else 0


def _corpus_fetch(args: argparse.Namespace) -> int:
    """``corpus fetch``: da arXiv i PDF delle opere approvate con ``corpus decide``.

    Esce con 1 se un PDF che su arXiv c'è non si è potuto scaricare: rilanciandolo riprova.
    """
    from paperhunter import corpora
    from paperhunter.catalog import documents
    from paperhunter.catalog.store import Catalog
    from paperhunter.config import settings
    from paperhunter.expansion import fetch, proposals, snowball
    from paperhunter.resolve.sources.arxiv import Arxiv
    from paperhunter.resolve.sources.http import Http

    kinds = {kind.name: kind for kind in (snowball.KIND, proposals.RELATED)}
    with Catalog(settings.catalog.path) as catalog, documents.exclusive(catalog):
        wants = fetch.wanted(catalog, kinds)
        absent = sum(want.arxiv_id is None for want in wants)
        print(f"Opere approvate senza PDF: {len(wants)}, di cui {absent} non sono su arXiv")
        if args.dry_run or not wants:
            return 0
        with Http() as http:
            done = fetch.fetch(catalog, Arxiv(http), wants, category=args.category,
                               pdf_dir=settings.ingestion.pdf_base_dir,
                               mapping=settings.ingestion.category_mapping)
    print(f"Scaricati: {done.pop('downloaded', 0)}, già nel corpus: {done.pop('duplicate', 0)}. "
          f"Ora: {corpora.command('prepare')}")
    del done[fetch.NO_PREPRINT]
    for reason, n in done.most_common():
        print(f"  Non scaricati: {n} ({reason})")
    return 1 if done.keys() - {fetch.NO_PDF} else 0


def _corpus_migrate(args: argparse.Namespace) -> int:
    """``corpus migrate``: crea il catalogo dai file della v3.6 e dalle ricerche passate.

    I tre file della v3.6 stanno nei percorsi della config o, con ``--from``, tutti in una cartella
    (es. quelli di un run fatto altrove). A video solo conteggi. Se il catalogo c'è già il comando
    è rifiutato (exit 1); un file di partenza che manca esce con 2, uno non valido con 4
    (``paperhunter.catalog.migrate_v36``).
    """
    from paperhunter import runs
    from paperhunter.catalog.acquisition import summary
    from paperhunter.catalog.migrate_v36 import migrate
    from paperhunter.catalog.store import Catalog
    from paperhunter.config import settings

    target = Path(settings.catalog.path)
    if os.path.lexists(target):
        print(f"Il catalogo {target} esiste già: per rifare la migrazione spostalo altrove "
              "(con il file «-journal», se c'è).")
        return 1
    registry, output = Path(settings.ingestion.hash_registry_path), Path(settings.output.base_dir)
    if args.source_dir:
        output = Path(args.source_dir)
        registry = output / "hash_registry.json"
    sources = {
        "registry_path": registry,
        "bib_path": output / "references.bib",
        "manifest_path": output / "references_dblp_manifest.json",
    }
    report = migrate(target, pdf_dir=settings.ingestion.pdf_base_dir,
                     checkpoint_dir=settings.search.checkpoint_dir,
                     category_mapping=settings.ingestion.category_mapping, **sources)
    for name, path in sources.items():
        runs.record_input(f"v36_{name.removesuffix('_path')}", path)
    with Catalog(target) as catalog:
        searches = summary(catalog)
    print("\n".join([f"Catalogo creato: {target}", *report.lines(),
                     "Registro di acquisizione:", *searches.lines()]))
    return 0


def _report_skipped(store, run_id: str) -> int:
    """1 se la cancellazione ha lasciato voci (cartelle, errori del disco), 0 altrimenti."""
    if not store.skipped:
        return 0
    print(f"Non tolti {len(store.skipped)} checkpoint del run '{run_id}': "
          f"{', '.join(store.skipped)}")
    return 1


def _print_run_checkpoints(store, run_id: str) -> int:
    """Stampa i checkpoint di un run (i non validi con il motivo); ``CheckpointDirError`` se le
    cartelle non sono vere."""
    from paperhunter.runs import checkpoints

    entries = store.entries()
    if not entries:
        print(f"Nessun checkpoint nel run '{run_id}'.")
        return 0
    for e in entries:
        cp = e.checkpoint
        if cp is None:
            print(f"  {e.path.name:36s} non valido: {e.problem}")
        elif cp.kind == checkpoints.KIND_PIPELINE:
            print(f"  {e.path.name:36s} {cp.unit:10s} fase {cp.phase or '?':12s} "
                  f"{cp.saved_at}")
        else:
            print(f"  {e.path.name:36s} sezione {cp.unit:30s} "
                  f"{cp.data.get('word_count', 0)} parole  {cp.saved_at}")
    print(f"\nStato: {checkpoints.run_status(entries)}")
    print(f"Totale: {len(entries)} checkpoint")
    return 0


# ═══════════════════════════════════════════════════════════════════════════
# Subcommand: reset
# ═══════════════════════════════════════════════════════════════════════════

def cmd_reset(args: argparse.Namespace) -> int:
    """Toglie i checkpoint di tutti i run (il resto dei run resta) e quelli di ``search``.

    Ciò che non si toglie si dice, e si prosegue col resto: il comando esce con 1.
    """
    from paperhunter.config import settings
    from paperhunter.runs import checkpoints
    from paperhunter.search import dialog
    from paperhunter.search.by_hand import PAGE

    logger = logging.getLogger("paperhunter.reset")
    if not (args.dry_run or args.yes):
        print("\nATTENZIONE: si tolgono i checkpoint di tutti i run (il resto dei run resta) e "
              "quelli di search. Non si torna indietro.\n")
        if dialog.ask("Procedere? (s/n)", "n").lower() not in dialog.YES:
            logger.info("Reset annullato dall'utente.")
            return 0

    removed = failed = 0
    for folder in checkpoints.run_dirs():
        store = checkpoints.store_for_listing(folder)
        try:
            found = len(store.files())
            if found and args.dry_run:
                logger.info("[DRY RUN] run %s: %d checkpoint", folder.name, found)
            elif found:
                done = store.clear()
                removed += done
                failed += len(store.skipped)
                logger.info("Run %s: rimossi %d checkpoint", folder.name, done)
        except OSError as exc:  # le sue cartelle non sono vere: gli altri run si puliscono
            logger.warning("Run %s: checkpoint non toccati (%s)", folder.name, exc)
            failed += 1

    folder = Path(settings.search.checkpoint_dir)
    searches = [path for path in sorted(folder.iterdir())
                if (path.suffix in (".json", ".md") or path.name == PAGE)
                and path.is_file()] if folder.is_dir() else []
    if searches and args.dry_run:
        logger.info("[DRY RUN] ricerche: %d file in %s", len(searches), folder)
    elif searches:
        for path in searches:
            try:
                path.unlink()
                removed += 1
            except OSError as exc:
                logger.warning("%s non tolto: %s", path, exc)
                failed += 1

    logger.info("[DRY RUN] Nessun file eliminato." if args.dry_run
                else f"Reset completato: {removed} file eliminati in totale.")
    if failed:
        logger.error("Reset incompleto: %d voci non tolte (vedi sopra).", failed)
        return 1
    return 0


# ═══════════════════════════════════════════════════════════════════════════
# Parser principale
# ═══════════════════════════════════════════════════════════════════════════

def _nonblank(text: str) -> str:
    """Un testo non vuoto, senza spazi ai bordi (``--reason``)."""
    if not text.strip():
        raise argparse.ArgumentTypeError("serve un testo non vuoto")
    return text.strip()


def _positive_int(text: str) -> int:
    """Un intero ≥ 1 dalla riga di comando."""
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"atteso un intero ≥ 1, trovato {text!r}")
    return value


def _up_to_100(text: str) -> int:
    value = _positive_int(text)
    if value > 100:
        raise argparse.ArgumentTypeError(f"al più 100, trovato {value}")
    return value


def _day(text: str) -> str:
    """Un mese o un giorno: ``2025-10``, ``2025-10-31``."""
    try:
        if not re.fullmatch(r"\d{4}-\d{2}(-\d{2})?", text):
            raise ValueError
        date.fromisoformat(text if len(text) > 7 else f"{text}-01")
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"serve un mese o un giorno, es. 2025-10, non {text!r}") from None
    return text


def _budget_eur(text: str) -> float:
    """Valore di ``--budget-eur``: un numero finito > 0 (euro; 1 $ conta come 1 €), o ``none``, cioè
    infinito."""
    if text.strip().lower() == "none":
        return math.inf
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"non è un numero, né none: {text!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"serve un numero finito > 0, non {text!r}")
    return value


_BUDGET_HELP = (
    "Tetto di spesa del comando nel run in € (1 $ = 1 €; conta la spesa del comando, anche dei "
    "suoi avvii precedenti), o none per nessun tetto; senza, budget.commands.<comando> o "
    "budget.default_eur di "
    "config.yaml. Non entra nelle impronte del run"
)


def _add_budget(parser: argparse.ArgumentParser, extra: str = "") -> None:
    """``--budget-eur`` per un comando che può spendere."""
    parser.add_argument("--budget-eur", type=_budget_eur, metavar="EUR", default=None,
                        help=_BUDGET_HELP + extra)


def build_parser() -> argparse.ArgumentParser:
    """Costruisce il parser con tutti i subcommand."""
    parser = argparse.ArgumentParser(
        prog="paperhunter",
        description=(
            "PaperHunter — dai PDF che trova, un survey su qualunque tema.\n\n"
            "search → prepare (ingest → resolve → index → cards → map → corpus release → outline) "
            "→ write"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Di solito:\n"
            "  1. paperhunter search             # trova i paper e li scarica, dove dici tu\n"
            "  2. paperhunter prepare            # dai PDF all'outline, che poi si rivede\n"
            "  3. paperhunter write --dry-run    # quanto costerà\n"
            "  4. paperhunter write              # il survey\n"
            "Un corpus per tema: paperhunter --corpus NOME <comando>; «corpus list» li elenca\n"
        ),
    )

    # --- Opzioni globali ---
    parser.add_argument("--config", type=str, metavar="PATH",
                        help="Percorso al file config.yaml")
    parser.add_argument("--corpus", type=str, metavar="NOME", default=os.environ.get(_CORPUS, ""),
                        help="Il corpus su cui lavorare, in corpora/NOME (anche dopo il comando, o "
                             f"nella variabile {_CORPUS}); senza, quello di config.yaml")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Abilita output verbose (DEBUG)")
    parser.add_argument("--run-id", type=str, metavar="ID", default=None,
                        help="Id del run: calls.jsonl (call/1) e manifest.json (run_manifest/1) "
                             "in output/runs/<ID>/; senza, id automatico per search, ingest, "
                             "resolve, index, cards, map, outline, write, query, export")
    parser.add_argument("--version", action="version", version=f"paperhunter {__version__}")

    sub = parser.add_subparsers(dest="command", help="Comandi disponibili")

    # ── search ──
    p_search = sub.add_parser(
        "search", help="Trova e scarica i paper di un survey",
        description=(
            "Trova i paper per il survey di un corpus e ne scarica i PDF: che cosa cercare lo\n"
            "propone un modello, dal tema; un altro legge titoli e abstract e dice quali tenere.\n"
            "Ciò che le opzioni non dicono si chiede, se c'è un terminale. Una ricerca interrotta\n"
            "riprende con lo stesso comando.\n\n"
            "Esempi:\n"
            "  paperhunter search                                  # chiede tutto\n"
            "  paperhunter search --corpus celle --topic \"the degradation of perovskite solar "
            "cells\" -y --pdfs 300\n"
            "  paperhunter search --corpus celle --folder umidita -k \"moisture OR \\\"water "
            "ingress\\\"\"\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_search.add_argument("--topic", type=_nonblank, metavar="TESTO",
                          help="Fa un corpus nuovo su questo tema, in inglese, come dopo «a survey "
                               "on»: si chiama come dice --corpus, o come il tema")
    folder = p_search.add_mutually_exclusive_group()
    folder.add_argument("--folder", type=_nonblank, metavar="NOME",
                        help="La cartella dei PDF nel corpus, nuova o no (default: una nuova, col "
                             "nome della ricerca)")
    folder.add_argument("-o", "--output-dir", type=_nonblank, metavar="CARTELLA",
                        help="Una cartella qualunque, anche fuori dal corpus")
    p_search.add_argument("-k", "--keywords", type=_nonblank, metavar="PAROLE",
                          help="Che cosa cercare, invece delle domande del modello; più d'una con "
                               "OR (es. '\"prompt injection\" OR jailbreak attacks')")
    p_search.add_argument("-c", "--criteria", type=_nonblank, metavar="TESTO",
                          help="Che cosa tenere, oltre a ciò che dice il tema (survey.scope)")
    p_search.add_argument("-n", "--max-results", type=_up_to_100, metavar="N",
                          help="Quanti risultati per ogni domanda da ogni fonte (default: "
                               "search.max_results_per_source; al più 100)")
    for option, what in (("--date-from", "dal"), ("--date-to", "fino al")):
        p_search.add_argument(option, type=_day, metavar="YYYY-MM[-DD]",
                              help=f"Solo i paper usciti {what} giorno o mese")
    p_search.add_argument("--pdfs", type=_positive_int, metavar="N",
                          help="Quanti PDF, al più, presi a turno fra le domande (default: tutti "
                               "quelli scelti). Gli altri restano di riserva: con un numero più "
                               "grande lo stesso comando riprende da loro")
    p_search.add_argument("--no-download", action="store_true",
                          help="Si ferma prima di scaricare: lo stesso comando, senza, riprende")
    p_search.add_argument("-y", "--yes", action="store_true",
                          help="Nessuna domanda: il corpus indicato, una cartella nuova")
    _add_budget(p_search)

    # ── prepare ──
    sub.add_parser(
        "prepare", help="Dai PDF all'outline da rivedere, in un comando solo",
        description="Uno dopo l'altro: ingest, resolve, index, cards, map, corpus release e "
                    "outline, ognuno col suo tetto di spesa (budget in config.yaml). Fa solo ciò "
                    "che manca: dopo un arresto, o con dei PDF nuovi, si rilancia. Un outline di "
                    "prima non lo tocca: con dei PDF nuovi, poi, «outline --keep» per tenerlo, o "
                    "«outline --force» per farne un altro.",
    )

    # ── ingest ──
    p_ingest = sub.add_parser(
        "ingest", help="Pipeline di ingestion incrementale dei PDF",
        description="PDF → GROBID → bibliografia, richiami e passaggi. L'identità: resolve.",
    )
    p_ingest.add_argument("--pdf-dir", type=str,
                          help="Cartella dei PDF della config (default) o una sua sottocartella")
    p_ingest.add_argument("--force", action="store_true",
                          help="Rifà anche i documenti già fatti o falliti per sempre")

    # ── resolve ──
    p_resolve = sub.add_parser(
        "resolve", help="Identità verificata dei documenti e delle opere che citano",
        description="Cerca in DBLP (indice locale), in Crossref e, se è scritto l'id, in arXiv i "
                    "lavori non ancora risolti.",
    )
    p_resolve.add_argument("--refresh", action="store_true",
                           help="Riprova i non riconosciuti e aggiorna le versioni degli altri")

    # ── index ──
    p_index = sub.add_parser(
        "index", help="Costruisci/aggiorna l'indice dei passaggi",
        description="Porta l'indice ai passaggi dei documenti ingeriti e lo verifica. Paga solo i "
                    "vettori nuovi: conviene lanciare prima 'resolve', che può cambiare i titoli.",
    )
    p_index.add_argument("--dry-run", action="store_true",
                         help="Conta i vettori da pagare e ne stima il costo, senza farlo")
    p_index.add_argument("--sample", type=_positive_int, metavar="N",
                         help="Indicizza solo N documenti, sempre gli stessi, presi a turno da "
                              "ogni categoria")
    _add_budget(p_index)

    # ── cards ──
    p_cards = sub.add_parser(
        "cards", help="Scrivi le schede dei paper",
        description="Una scheda per ogni lavoro ingerito: contributi, risultati e limiti, ognuno "
                    "con le frasi che lo dicono. Paga solo quelle nuove o non valide.",
    )
    p_cards.add_argument("--dry-run", action="store_true",
                         help="Conta le schede da fare e ne stima il costo, senza farle")
    p_cards.add_argument("--sample", type=_positive_int, metavar="N",
                         help="Solo N documenti, gli stessi di 'index --sample N'")
    p_cards.add_argument("--force", action="store_true",
                         help="Rifai, e ripaga, anche le schede buone")
    _add_budget(p_cards)

    # ── map ──
    p_map = sub.add_parser(
        "map", help="Raggruppa i paper da coprire nel survey",
        description="Dalle schede: i gruppi di paper simili, quelli isolati, quelli fuori tema da "
                    "rivedere a mano. Paga solo i vettori dei paper nuovi.",
    )
    _add_budget(p_map)

    # ── outline ──
    p_outline = sub.add_parser(
        "outline", help="Propone le sezioni del survey, da rivedere",
        description="Dalla mappa: sezioni e sottosezioni, coi paper di cui parla ognuna.",
    )
    again = p_outline.add_mutually_exclusive_group()
    again.add_argument("--force", action="store_true",
                       help="Fanne un altro; quello che c'è si mette da parte")
    again.add_argument("--keep", action="store_true",
                       help="La mappa è cambiata: tieni quello che c'è, e di' quali paper nuovi "
                            "non hanno un posto")
    _add_budget(p_outline)

    # ── write ──
    p_write = sub.add_parser(
        "write", help="Scrive il survey dall'outline",
        description="Writer ↔ Critic → Assembler: ogni citazione si verifica sulla sua fonte.",
    )
    p_write.add_argument("--outline", type=str, metavar="PATH",
                         help="File JSON dell'outline (se manca, quello di 'paperhunter outline')")
    how = p_write.add_mutually_exclusive_group()
    how.add_argument("--dry-run", action="store_true",
                     help="Dice quanto c'è da scrivere e quanto costerà, ruolo per ruolo, coi "
                          "modelli di adesso, senza farlo")
    how.add_argument("--resume", type=str, metavar="RUN_ID",
                     help="Riprendi il run RUN_ID dal suo ultimo checkpoint (rifiuta se "
                          "config, prompt, piano, indice o modelli sono cambiati)")
    p_write.add_argument("--reuse", type=str, metavar="RUN_ID",
                         help="Tieni le sottosezioni approvate di RUN_ID che l'outline chiede "
                              "ancora uguali (stessi paper, descrizione, argomenti e richiami): si "
                              "scrive e si paga il resto. Le correzioni fatte a mano in survey.md "
                              "non ci sono")
    p_write.add_argument("--no-checkpoint", action="store_true",
                         help="Disabilita checkpoint")
    p_write.add_argument("--no-export", action="store_true",
                         help="No export automatico LaTeX/BibTeX")
    p_write.add_argument("--template", type=str, choices=["acl", "ieeetran", "plain"],
                         help="Template LaTeX (default: config.yaml)")
    _add_budget(p_write, ": con --resume riprende un run fermato dal tetto (exit 5)")

    # ── query ──
    p_query = sub.add_parser(
        "query", help="Cerca nell'indice dei passaggi",
        description="Cerca nell'indice dei passaggi, per significato e per parole. Senza domanda, "
                    "modalità interattiva.",
    )
    p_query.add_argument("question", nargs="?", default=None, type=_nonblank,
                         help="Domanda (ometti per interattivo)")
    p_query.add_argument("-n", "--n-results", type=_positive_int, default=10,
                         help="Numero risultati (default: 10)")
    p_query.add_argument("--category", type=str, help="Filtra per categoria")
    p_query.add_argument("--year-min", type=int, help="Anno minimo")
    p_query.add_argument("--year-max", type=int, help="Anno massimo")
    _add_budget(p_query)

    # ── stats ──
    sub.add_parser("stats", help="Che cosa c'è: catalogo, indice, schede, survey, run",
                   description="Catalogo, indice, schede, ultimo survey, run.")

    # ── export ──
    p_export = sub.add_parser(
        "export", help="Esporta survey in LaTeX / BibTeX, e in PDF",
        description="Converte Markdown → LaTeX e genera .bib filtrato; con --pdf lo compila.",
    )
    p_export.add_argument("--input", dest="input_file", type=str, metavar="PATH",
                          help="File Markdown del survey (default: l'ultimo finito tra i run)")
    p_export.add_argument("-o", "--output", type=str, metavar="DIR",
                          help="Directory output")
    p_export.add_argument("--template", type=str, choices=["acl", "ieeetran", "plain"],
                          help="Template LaTeX (default: config.yaml)")
    p_export.add_argument("--title", type=str, help="Titolo override")
    p_export.add_argument("--author", type=str, help="Autore override")
    p_export.add_argument("--bib-file", type=str, default="references.bib",
                          help="Nome .bib (default: references.bib)")
    p_export.add_argument("--pdf", action="store_true",
                          help="Anche il PDF, con tectonic o latexmk, se sul computer c'è")
    p_export.add_argument("--latex", action="store_true", help="Solo LaTeX")
    p_export.add_argument("--bib-only", action="store_true", help="Solo BibTeX filtrato")

    # ── cleanup ──
    p_cleanup = sub.add_parser(
        "cleanup", help="Elimina paper scaricati per intervallo di date",
        description=(
            "Elimina PDF scaricati in base alla data di pubblicazione stimata.\n"
            "La data è quella dell'id arXiv nel nome del file, del catalogo o, se non c'è altro,\n"
            "l'anno nel nome del file.\n\n"
            "Esempi:\n"
            "  paperhunter cleanup --date-from 2023-01 --date-to 2023-12   # Paper del 2023\n"
            "  paperhunter cleanup --date-to 2024-06 --dry-run             # Preview pre-Lug 2024\n"
            "  paperhunter cleanup --date-from 2025-10 --date-to 2026-03 --yes  # Senza conferma\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_cleanup.add_argument("--date-from", type=str, metavar="YYYY-MM",
                           help="Data minima (inclusa), es. 2025-10")
    p_cleanup.add_argument("--date-to", type=str, metavar="YYYY-MM",
                           help="Data massima (inclusa), es. 2026-03")
    p_cleanup.add_argument("--pdf-dir", type=str,
                           help="Directory PDF (default: scaricati/)")
    p_cleanup.add_argument("--dry-run", action="store_true",
                           help="Mostra cosa verrebbe eliminato senza cancellare")
    p_cleanup.add_argument("--yes", "-y", action="store_true",
                           help="Salta conferma interattiva")
    p_cleanup.add_argument("--include-unknown", action="store_true",
                           help="Includi paper con data non determinabile")
    p_cleanup.add_argument("--category", type=str,
                           help="Limita a una sotto-cartella/categoria")

    # ── checkpoint ──
    p_ckpt = sub.add_parser(
        "checkpoint", help="Checkpoint dei run (list/delete/clear)",
        description=(
            "Gestisce i checkpoint dei run (output/runs/<run_id>/checkpoints/):\n"
            "stato della pipeline dopo ogni nodo e sezioni scritte dal Writer.\n\n"
            "Esempi:\n"
            "  paperhunter checkpoint list                         # Run con checkpoint\n"
            "  paperhunter checkpoint list RUN_ID                  # Checkpoint di un run\n"
            "  paperhunter checkpoint delete RUN_ID introduction   # Una sezione di un run\n"
            "  paperhunter checkpoint clear RUN_ID                 # Tutti quelli di un run\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ckpt_sub = p_ckpt.add_subparsers(dest="ckpt_action", help="Azione")
    ckpt_list = ckpt_sub.add_parser("list", help="Run con checkpoint, o i checkpoint di un run")
    ckpt_list.add_argument("ckpt_run", nargs="?", metavar="RUN_ID", help="Run da elencare")
    ckpt_del = ckpt_sub.add_parser("delete", help="Elimina i checkpoint di una sezione di un run")
    ckpt_del.add_argument("ckpt_run", metavar="RUN_ID", help="Run")
    ckpt_del.add_argument("section_key", metavar="CHIAVE", help="Chiave della sezione")
    ckpt_clear = ckpt_sub.add_parser("clear", help="Elimina tutti i checkpoint di un run")
    ckpt_clear.add_argument("ckpt_run", metavar="RUN_ID", help="Run")

    # ── reset ──
    p_reset = sub.add_parser(
        "reset", help="Elimina i checkpoint dei run e di search",
        description=(
            "Elimina i checkpoint dei run (output/runs/<run_id>/checkpoints/) e quelli di\n"
            "search. Il resto dei run, manifest e survey compresi, resta.\n\n"
            "Esempi:\n"
            "  paperhunter reset              # Elimina tutto\n"
            "  paperhunter reset --dry-run     # Mostra cosa verrebbe eliminato\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_reset.add_argument("--dry-run", action="store_true",
                         help="Mostra cosa verrebbe eliminato senza cancellare")
    p_reset.add_argument("--yes", "-y", action="store_true",
                         help="Salta conferma interattiva")

    # ── usage ──
    p_usage = sub.add_parser(
        "usage", help="Consumo di token e spesa dei run, per ruolo",
        description=(
            "Legge calls.jsonl dei run (call/1) e mostra per ruolo richieste, token d'ingresso\n"
            "(di cui in cache), d'uscita (di cui di ragionamento), costo e righe senza costo.\n"
            "Con --model, il costo delle stesse richieste chat ai prezzi base del listino\n"
            "OpenRouter di altri modelli (stima: stessi token). Sola lettura.\n\n"
            "Esempi:\n"
            "  paperhunter usage RUN_ID\n"
            "  paperhunter usage RUN_A RUN_B --model deepseek/deepseek-v4.1-flash openai/gpt-5\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_usage.add_argument("usage_runs", nargs="+", metavar="RUN_ID", help="Run da leggere")
    p_usage.add_argument("--model", dest="usage_models", nargs="+", action="extend",
                         default=[], metavar="SLUG",
                         help="Modelli OpenRouter su cui proiettare il costo (stima)")

    # ── corpus ──
    p_corpus = sub.add_parser(
        "corpus", help="Catalogo del corpus: lavori, documenti e chiavi",
        description="Gestisce il catalogo del corpus (catalog.path, un file SQLite).",
    )
    corpus_sub = p_corpus.add_subparsers(dest="corpus_action", required=True, metavar="AZIONE")
    p_new = corpus_sub.add_parser(
        "new", help="Fa la cartella di un corpus nuovo, per un survey su un altro tema")
    p_new.add_argument("name", metavar="NOME", help="Lettere minuscole, cifre e trattini")
    p_new.add_argument("--topic", required=True, type=_nonblank, metavar="TESTO",
                       help="Di che cosa parla il survey, in inglese, come dopo «a survey on»")
    p_new.add_argument("--scope", default="", metavar="TESTO",
                       help="Che cosa sta dentro e che cosa fuori, se il tema non basta a dirlo")
    p_new.add_argument("--title", default="", metavar="TESTO",
                       help="Il titolo (default: «A Survey on» e il tema)")
    corpus_sub.add_parser("list", help="I corpus che ci sono, col loro tema")
    p_migrate = corpus_sub.add_parser(
        "migrate", help="Crea il catalogo dai file della v3.6",
        description=(
            "Crea il catalogo dai PDF, dal registro degli hash, dal master .bib e dal manifest\n"
            "DBLP della v3.6 e dalle ricerche passate (solo lettura). A video solo conteggi. Un\n"
            "catalogo che c'è già non viene toccato (exit 1)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_migrate.add_argument(
        "--from", dest="source_dir", default=None, metavar="CARTELLA",
        help="Cartella con hash_registry.json, references.bib e references_dblp_manifest.json "
             "(default: i percorsi della config; i PDF sono sempre quelli della config)",
    )
    p_import = corpus_sub.add_parser(
        "import", help="Prende i PDF scaricati a mano, e li mette al posto di quelli che mancano",
        description=(
            "Prende dei PDF scaricati a mano, col nome che hanno: dalle prime pagine riconosce\n"
            "quali sono fra quelli che «search» non ha potuto scaricare, e ne mette una copia al\n"
            "loro posto. I link per scaricarli sono in da_scaricare.html, accanto alle ricerche."),
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p_import.add_argument("paths", nargs="+", metavar="CARTELLA|FILE",
                          help="La cartella in cui sono finiti (es. ~/Downloads), o i PDF")
    p_import.add_argument("--all", action="store_true",
                          help="Anche i PDF che nessuna ricerca ha trovato, e quelli delle "
                               "sottocartelle")
    p_add = corpus_sub.add_parser(
        "add", help="Registra un PDF messo a mano nella cartella dei PDF")
    p_add.add_argument("file", metavar="FILE", help="Il PDF, già nella cartella dei PDF")
    p_add.add_argument("--category", default=None, metavar="CATEGORIA",
                       help="Categoria (default: quella della cartella)")
    p_move = corpus_sub.add_parser(
        "move", help="Cambia la categoria di un documento (il file resta dov'è)")
    p_move.add_argument("document", metavar="FILE|DOC_ID", help="Il suo PDF o il suo sha256")
    p_move.add_argument("--category", required=True, metavar="CATEGORIA", help="Quella nuova")
    p_remove = corpus_sub.add_parser(
        "remove", help="Toglie un documento dal corpus (il file resta dov'è; «add» lo riammette)")
    p_remove.add_argument("document", metavar="FILE|DOC_ID", help="Il suo PDF o il suo sha256")
    corpus_sub.add_parser(
        "verify", help="Confronta cartella dei PDF, catalogo, stadi dell'ingest e TEI (exit 4 se "
                       "non tornano)")
    for action in (p_add, p_move, p_remove):
        action.add_argument("--reason", required=True, type=_nonblank, metavar="TESTO",
                            help="Il motivo, che resta nel registro")
    p_release = corpus_sub.add_parser(
        "release", help="Scrive l'elenco del corpus e la sua bibliografia, senza PDF né percorsi")
    p_release.add_argument("--out", default=None, metavar="CARTELLA",
                           help="Cartella di uscita (default: output.base_dir/corpus_release)")
    p_snowball = corpus_sub.add_parser(
        "snowball", help="Propone le opere che il corpus cita e non ha, in un CSV da rivedere")
    p_snowball.add_argument("--top", type=_positive_int, default=100, metavar="N",
                            help="Quante opere (default: 100)")
    p_snowball.add_argument("--out", default=None, metavar="CARTELLA",
                            help="Cartella di uscita, dove la lista non c'è ancora (default: "
                                 "output.base_dir/proposals)")
    _add_budget(p_snowball)
    p_snowball.add_argument("--include", nargs="+", action="extend", default=[], metavar="ID",
                            help="Opere da proporre comunque: arxiv:…, doi:…, dblp:… o chiave")
    p_decide = corpus_sub.add_parser(
        "decide", help="Riporta nel catalogo le decisioni scritte in una lista rivista")
    p_decide.add_argument("list", metavar="LISTA.csv",
                          help="Il CSV di snowball, con la colonna decision riempita")
    p_fetch = corpus_sub.add_parser(
        "fetch", help="Scarica da arXiv i PDF delle opere approvate con decide (3 s l'uno)")
    p_fetch.add_argument("--dry-run", action="store_true", help="Dice solo quanti sono")
    p_fetch.add_argument("--category", default=None, metavar="CATEGORIA",
                         help="Categoria dei documenti nuovi (default: la più frequente tra i lavori "
                              "che citano l'opera; si cambia con move)")

    # «paperhunter write --corpus X» vale come l'altro ordine
    for command in chain(*(one.choices.values() for one in (sub, ckpt_sub, corpus_sub))):
        command.add_argument("--corpus", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    return parser


# ═══════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════

def _start_run_log(args: argparse.Namespace):
    """Apre il run del comando: ``output/runs/<id>/`` con ``calls.jsonl`` e manifest.

    Run automatico per i comandi di ``AUTO_RUN_COMMANDS`` e per ``corpus snowball``, che paga un
    modello; per gli altri solo con ``--run-id``.
    Con ``--run-id`` il run è richiesto: se non si apre (cartella o manifest non scrivibili,
    nessun id libero) il comando non parte ed esce con 1. ``write --resume <run_id>`` riapre
    esattamente quel run (``strict``): se non esiste o le impronte sono cambiate, o se
    ``--run-id`` indica un altro run, il comando non parte ed esce con 1. Con un id automatico
    l'errore è un avviso e il comando gira senza run (niente ``calls.jsonl``).
    """
    from paperhunter.config import settings
    from paperhunter.runs.manifest import is_valid_run_id

    if args.run_id and not is_valid_run_id(args.run_id):
        raise SystemExit("--run-id non valido: lettere, cifre, . _ - (max 64)")
    if args.run_id and args.command == "prepare":
        raise SystemExit("--run-id non vale per prepare: ognuno dei suoi passi ha il suo run")
    resume = getattr(args, "resume", None) if args.command == "write" else None
    if resume is not None:
        if not is_valid_run_id(resume):
            raise SystemExit("--resume non valido: lettere, cifre, . _ - (max 64)")
        if args.run_id and args.run_id != resume:
            raise SystemExit(
                f"--resume {resume} e --run-id {args.run_id} indicano run diversi; "
                "comando non eseguito"
            )
        if args.reuse is not None:
            raise SystemExit("--resume continua un run, --reuse ne comincia un altro con le sue "
                             "sezioni: uno dei due; comando non eseguito")
    from paperhunter import runs

    requested = resume or args.run_id
    if not (requested or args.command in runs.AUTO_RUN_COMMANDS
            or getattr(args, "corpus_action", None) == "snowball"):
        return None
    try:
        return runs.start_run(
            command=args.command,
            argv=["paperhunter", *getattr(args, "words", sys.argv[1:])],
            requested_id=requested,
            config_path=Path(args.config) if args.config else None,
            strict=resume is not None,
        )
    except runs.RUN_ERRORS as exc:
        where = Path(settings.output.base_dir) / "runs"
        if requested:
            option = "--resume" if resume is not None else "--run-id"
            raise SystemExit(
                f"{option} {requested}: run non aperto in {where} "
                f"({type(exc).__name__}: {exc}); comando non eseguito"
            ) from exc
        logger.warning("Run non aperto in %s (%s: %s): il comando prosegue senza run",
                       where, type(exc).__name__, exc)
        return None


def _start_cost_meter(args: argparse.Namespace) -> None:
    """Apre il misuratore della spesa del comando (``paperhunter.llm.cost_meter``): tetto da
    ``--budget-eur``, ``budget.commands`` o ``budget.default_eur``. La spesa già fatta dal
    comando nel run (``calls.jsonl``) e il listino dei prezzi si leggono solo alla prima
    richiesta a pagamento."""
    from paperhunter.llm import cost_meter

    meter = cost_meter.configure(args.command, getattr(args, "budget_eur", None))
    logger.debug("Tetto di spesa di %s: %.2f € (%s), run %s", args.command, meter.cap,
                 meter.source, meter.run_id or "(nessuno)")


def _log_usage_line() -> None:
    """La riga di fine comando (``usage.summary_line``) se c'è un log delle chiamate attivo:
    token e spesa del run, spesa del comando sul suo tetto. Se ``calls.jsonl`` non si legge, un
    avviso."""
    from paperhunter.errors import DataError
    from paperhunter.llm import cost_meter
    from paperhunter.runs import usage
    from paperhunter.utils import call_log

    log = call_log.active()
    if log is None:
        return
    meter = cost_meter.active()
    try:
        line = usage.summary_line(
            log.run_id, log.path, stage=log.default_stage,
            command_spent=meter.spent if meter is not None and meter.loaded else None,
            cap=meter.cap if meter is not None else None,
            source=meter.source if meter is not None else "",
        )
    except (OSError, DataError) as exc:
        logger.warning("Consumo del run %s non letto: %s", log.run_id, exc)
        return
    if line:
        logger.info(line)


def _end_run_log(ctx, exit_code: int) -> None:
    """Scrive la riga di fine comando, chiude il run (fine, esito, modelli, spesa; un errore
    resta un avviso) e poi il misuratore della spesa."""
    from paperhunter.llm import cost_meter

    try:
        _log_usage_line()
        if ctx is None:
            return
        from paperhunter import runs

        try:
            runs.finish_run(exit_code)
        except runs.RUN_ERRORS as exc:
            logger.warning("Manifest del run non chiuso: %s: %s",
                           type(exc).__name__, exc)
    finally:
        cost_meter.deactivate()


def _exit_status(code) -> int:
    """Codice d'uscita del processo per ``SystemExit(code)``: None → 0, intero, altro → 1."""
    if code is None:
        return 0
    return code if isinstance(code, int) else 1


def _report_typed_error(exc: PaperHunterError, verbose: bool) -> int:
    """Scrive l'errore tipizzato (classe e messaggio) e restituisce il suo codice d'uscita."""
    logger.error("%s: %s (exit %d)", type(exc).__name__, exc, exc.exit_code, exc_info=verbose)
    return exc.exit_code


def run() -> None:
    """Entry point principale (da pyproject.toml → paperhunter).

    Codici d'uscita: tabella in ``paperhunter.errors``. Un ``PaperHunterError`` esce con il
    codice della sua classe, anche se nasce prima del comando (``--config``, config non valida);
    ogni altra eccezione con 1, Ctrl-C e ``kill`` con 130; il tetto di spesa (``BudgetExhausted``) con 5.
    Il codice va nel manifest del run. Ogni comando ha il suo misuratore della spesa, aperto
    dopo il run e chiuso con lui.
    """
    parser = build_parser()
    args = parser.parse_args()

    try:
        # Config custom
        if args.command == "search":  # può chiedere quale corpus, o farne uno
            from paperhunter.search.where import choose
            args.search = choose(args)
        elif args.config or args.corpus:
            from paperhunter.config import reload_settings
            if getattr(args, "corpus_action", "") == "new":
                args.corpus = ""  # nasce da config.yaml, non da quello su cui si lavora
            reload_settings(Path(args.config) if args.config else None, args.corpus)

        # Logging
        _init_logging(verbose=args.verbose)
    except KeyboardInterrupt:
        print("\n\nInterrotto dall'utente.")
        sys.exit(130)
    except PaperHunterError as exc:
        # La config non è valida: niente run né logging configurato, solo il messaggio.
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(exc.exit_code)

    # Dispatch
    if not args.command:
        parser.print_help()
        sys.exit(0)

    # ``kill`` come Ctrl-C: chi salva ciò che ha pagato prima di uscire lo fa anche così. È il solo
    # modo di fermare con ordine un comando lanciato con «&», dove la shell fa ignorare Ctrl-C.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    _execute(args)


def _execute(args: argparse.Namespace) -> NoReturn:
    """Un comando nel suo run, col suo misuratore della spesa; esce col suo codice."""
    handlers = {
        "search": cmd_search,
        "ingest": cmd_ingest,
        "resolve": cmd_resolve,
        "prepare": cmd_prepare,
        "index": cmd_index,
        "cards": cmd_cards,
        "map": cmd_map,
        "outline": cmd_outline,
        "write": cmd_write,
        "query": cmd_query,
        "stats": cmd_stats,
        "export": cmd_export,
        "cleanup": cmd_cleanup,
        "checkpoint": cmd_checkpoint,
        "reset": cmd_reset,
        "usage": cmd_usage,
        "corpus": cmd_corpus,
    }

    run_ctx = _start_run_log(args)
    try:
        _start_cost_meter(args)
        exit_code = handlers[args.command](args)
    except SystemExit as exc:
        _end_run_log(run_ctx, _exit_status(exc.code))
        raise
    except KeyboardInterrupt:
        print("\n\nInterrotto dall'utente.")
        _end_run_log(run_ctx, 130)
        sys.exit(130)
    except PaperHunterError as e:
        code = _report_typed_error(e, args.verbose)
        _end_run_log(run_ctx, code)
        sys.exit(code)
    except Exception as e:
        # Un errore senza tipo è un difetto del codice: senza traceback non si trova.
        logger.error("Errore fatale: %s: %s", type(e).__name__, e, exc_info=True)
        _end_run_log(run_ctx, 1)
        sys.exit(1)
    else:
        _end_run_log(run_ctx, exit_code or 0)
        sys.exit(exit_code or 0)


if __name__ == "__main__":
    run()
