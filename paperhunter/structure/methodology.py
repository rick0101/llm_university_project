"""Le sezioni che dicono come è fatto il survey: Methodology, scritta dal codice, e Related Surveys,
che scrive il Writer.

La metodologia è fatta di frasi fisse, e ogni suo numero è un ``Fact``: il valore e il posto da cui
viene. Una frase che nomina un fatto che non c'è, o che vale zero, non si scrive. Si fa all'inizio
di ``write`` e sta nello stato: una ripresa la ritrova uguale, anche se il catalogo è cambiato.
I fatti restano in ``facts.json``, nella cartella del run; alla fine se ne aggiungono altri, su
com'è andata la verifica (``after_the_judges``). Anche le tre figure vengono da lì, dal catalogo e
dall'outline: si disegnano a inizio ``write`` (``illustrated``), nella cartella del run.
"""

from __future__ import annotations

import json
import string
from calendar import month_name
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple, Optional

from paperhunter import runs
from paperhunter.agents.state import (
    SectionDraft,
    SectionOutline,
    SectionStatus,
    VerificationResult,
)
from paperhunter.cards import builder
from paperhunter.catalog import acquisition, documents
from paperhunter.catalog.store import Catalog
from paperhunter.config import settings
from paperhunter.errors import DataError, InfraError
from paperhunter.llm.roles import critics, model_for_role
from paperhunter.models import Card, CorpusMap, Difference, Outline, WorkId
from paperhunter.resolve import identity
from paperhunter.structure import corpus_map, differences, figures
from paperhunter.structure.outline import sections_of, words_like
from paperhunter.utils.files import write_atomic
from paperhunter.utils.logging_setup import get_logger

logger = get_logger(__name__)

FACTS_NAME = "facts.json"
METHODOLOGY, SURVEYS = "methodology", "related_surveys"
# Le parti che parlano di tutto il survey, come le nomina il testo.
_WHOLE = {"introduction": "the introduction", "open_challenges": "the open challenges",
          "conclusion": "the conclusion"}

Plan = Sequence[SectionOutline]


class Fact(NamedTuple):
    value: int | str
    source: str  # il file o la tabella, e il campo


class Completed(NamedTuple):
    outline: list[SectionOutline]
    sections: dict[str, SectionDraft]  # quelle già scritte
    facts: dict[str, Fact]


def complete(outline: Outline, folder: Path) -> Completed:
    """Le sezioni dell'outline più le due di qui, e il testo della metodologia. ``folder``: dove sta
    la mappa."""
    with Catalog(settings.catalog.path) as catalog:
        inside = {catalog.resolve_alias(paper) or paper for paper in _papers(outline)}
        cards, others, notes = builder.plan(catalog).good, {}, {}
        corpus, left_out = None, {}
        try:
            corpus = corpus_map.saved(folder)
            if corpus.input_sha != outline.map_sha:
                raise InfraError("l'outline viene da un'altra mappa")
            others = differences.unlike(corpus, cards, notes := differences.saved(folder))
            # Chi corregge l'outline può aver rimesso un escluso.
            left_out = {work_id: why for work_id, why in corpus.left_out.items()
                        if work_id not in inside}
            corpus_map.current(catalog, folder)
        except (InfraError, DataError) as exc:
            logger.warning("La metodologia non dirà come si sono scelti i paper%s: %s",
                           "" if left_out else ", e non ci sarà una sezione sulle survey "
                           "correlate", exc)
            corpus = None
        known = facts(catalog, outline, corpus, left_out, cards, others, notes)
        title = {card.identity.work_id: f"\"{' '.join(card.identity.title.split())}\""
                 for card in cards}
        now = {paper: catalog.resolve_alias(paper) or paper for paper in _papers(outline)}
        planned = []
        for unit in sections_of(outline, settings.structure.body_words):
            # Chi scrive vede solo questi: con altri non lo potrebbe confrontare. Chi parla di tutto
            # il survey non sa ancora quali vedrà.
            here = [*unit.papers, *unit.also]
            names = {now[paper]: title[now[paper]] for paper in here if now[paper] in title}
            planned.append(unit.model_copy(update={"unlike": {
                paper: differences.told(others[now[paper]], names) for paper in here or (
                    now if unit.is_written else ()) if now[paper] in others}}))
    draft = SectionDraft(section_key=METHODOLOGY, title="Methodology", iteration=1,
                         status=SectionStatus.FINALIZED).rewritten(text(known))
    return Completed(placed(planned, [work_id for work_id, why in left_out.items()
                                      if why == "related_survey"]), {METHODOLOGY: draft}, known)


def save(known: Mapping[str, Fact]) -> None:
    if known and (run := runs.current()):
        write_atomic(run.run_dir / FACTS_NAME, (json.dumps({"schema": "facts/1", "facts": {
            name: fact._asdict() for name, fact in known.items()}}, ensure_ascii=False, indent=1)
            + "\n").encode("utf-8"))


def _saved() -> dict[str, Fact]:
    """I fatti che questo run ha già scritto; nessuno, se non c'è un run o il file non si legge."""
    if (run := runs.current()) and (path := run.run_dir / FACTS_NAME).is_file():
        try:
            return {name: Fact(**one) for name, one in json.loads(
                path.read_text(encoding="utf-8"))["facts"].items()}
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            logger.warning("%s non si legge, la metodologia non dirà com'è andata la verifica: %s",
                           path, exc)
    return {}


def illustrated(outline: Plan, known: Mapping[str, Fact]) -> dict[str, Fact]:
    """I fatti, dopo aver disegnato nella cartella del run le figure: come si sono scelti i paper,
    di quando sono, dove stanno nel survey. Senza un run non se ne fanno."""
    found = dict(known)
    if not (run := runs.current()):
        return found
    into, drawn = run.run_dir / figures.FOLDER, []
    if len(steps := _chain(_shown(known))) > 1:
        figures.flow(steps, into / "selection")
        drawn.append("selection")
    papers = list(dict.fromkeys(paper for unit in outline if unit.key != SURVEYS
                                for paper in unit.papers))
    with Catalog(settings.catalog.path) as catalog:
        bars, undated = _by_date(catalog, papers)
    if len(bars) > 1:
        figures.columns(bars, ("published", "known only as a preprint"), into / "dates")
        drawn.append("dates")
        if undated:
            found["undated"] = Fact(undated, "catalog: works.first_public_date")
    rows = [figures.Row(unit.title, len(unit.papers) or None, bool(unit.parent_key))
            for unit in outline if unit.papers or unit.section_type == "part"]
    if len(rows) > 1:
        figures.tree(rows, into / "map")
        drawn.append("map")
    if drawn:
        found["figures"] = Fact(", ".join(drawn), "catalog; outline.json; facts.json")
    return found


def _by_date(catalog: Catalog, papers: Iterable[WorkId]) -> tuple[list[figures.Column], int]:
    """Quanti paper per trimestre se sono di pochi anni, se no per anno, dal primo all'ultimo; e
    di quanti non si sa il trimestre, o l'anno. La data è la prima in cui il lavoro è stato
    pubblico."""
    when: list[tuple[int, Optional[int], bool]] = []
    papers = {catalog.resolve_alias(paper) or paper for paper in papers}
    for paper in sorted(papers):
        work, versions = catalog.get_work(paper), identity.versions(catalog, paper)
        first = work.first_public_date if work else None
        years = [version.year for version in versions if version.year]
        if first or years:
            when.append((first.year if first else min(years),
                         (first.month + 2) // 3 if first else None,
                         bool(versions) and versions[0].kind == "preprint"))
    if not when:
        return [], len(papers)
    years = range(min(year for year, _, _ in when), max(year for year, _, _ in when) + 1)
    dated = [one for one in when if one[1]]
    if len(years) <= _FEW_YEARS and len(dated) >= 0.9 * len(when):
        count = Counter(dated)
        spans = [(year, quarter) for year in years for quarter in range(1, 5)]
        full = [span for span in spans if any(count[(*span, kind)] for kind in (False, True))]
        return [figures.Column(f"Q{quarter}", str(year), count[year, quarter, False],
                               count[year, quarter, True]) for year, quarter in spans[
                                   spans.index(full[0]):spans.index(full[-1]) + 1]
                ], len(papers) - len(dated)
    # Di un tema vecchio i primi anni stanno in una colonna sola.
    start = max(years[0], years[-1] - _MOST_YEARS + 1)
    by_year = Counter((max(year, start), preprint) for year, _, preprint in when)
    return [figures.Column(f"to {year}" if year == start > years[0] else str(year), "",
                           by_year[year, False], by_year[year, True])
            for year in range(start, years[-1] + 1)], len(papers) - len(when)


def after_the_judges(draft: SectionDraft, sections: Mapping[str, SectionDraft],
                     results: Mapping[str, VerificationResult]) -> SectionDraft:
    """La metodologia con ciò che si sa solo a sezioni verificate: chi ha scritto le parti che
    parlano di tutto il survey, perché un modello può averle rifiutate; le citazioni accettate senza
    il giudizio di tutti; quante di quelle sbagliate apposta sono passate."""
    if not (known := _saved()):
        return draft
    source = "checkpoint: sections.led_by"
    wrote = {key: sections[key].led_by for key in _WHOLE if key in sections}
    if led := [name for name in wrote.values() if name]:
        known |= {"lead_writer_model": Fact(_all(led), source), "led": Fact(
            _join([_WHOLE[key] for key, name in wrote.items() if name])
            + ", each" * (len(led) > 1), source)}
    others = [key for key, name in wrote.items() if not name]
    if planned := _join([_WHOLE[key] for key in others if key != "introduction"]):
        known["not_led"] = Fact(planned[0].upper() + planned[1:] + (
            " was" if planned == _WHOLE["conclusion"] else " were"), source)
    if "introduction" in others:
        known["introduced_by"] = Fact(model_for_role("writer"), "config.yaml: openrouter")
    known["fewer_judgments"] = Fact(sum(len(result.silent_judges()) for result in results.values()),
                                    "checkpoint: verification_results.details.judged_by")
    if decoys := sum(result.decoys for result in results.values()):
        source = "checkpoint: verification_results.decoys"
        passed = sum(result.decoys_accepted for result in results.values())
        known |= {"decoys": Fact(decoys, source), "decoys_accepted": Fact(
            f"{passed or 'none'} {'was' if passed < 2 else 'were'} accepted", f"{source}_accepted")}
    save(known)
    return draft.rewritten(text(known))


def placed(planned: Plan, surveys: Sequence[WorkId]) -> list[SectionOutline]:
    """Le due sezioni al loro posto, dopo l'introduzione; senza survey, solo la metodologia."""
    ours = [SectionOutline(key=METHODOLOGY, title="Methodology", section_type=METHODOLOGY)]
    if surveys:
        ours.insert(0, SectionOutline(
            key=SURVEYS, title="Related Surveys", papers=list(surveys),
            target_length_words=words_like(planned, len(surveys)),
            description=f"What earlier surveys on {settings.topic} cover and how they organize "
                        "it. What this survey does differently goes in sentences of its own, "
                        "without citations; it covers: " + "; ".join(
                            unit.title for unit in planned if unit.section_type == "part") + ".",
            key_topics=["Scope", "How they organize the topic", "Open problems they point out"]))
    place = next(n for n, unit in enumerate(planned, 1) if unit.section_type == "introduction")
    return _numbered([*planned[:place], *ours, *planned[place:]])


def asked(outline: Plan) -> list[SectionOutline]:
    """Le sezioni com'erano nell'outline, senza ciò che aggiunge ``complete``."""
    return _numbered(unit.model_copy(update={"unlike": {}}) for unit in outline
                     if unit.key not in (METHODOLOGY, SURVEYS))


def _numbered(outline: Iterable[SectionOutline]) -> list[SectionOutline]:
    return [unit.model_copy(update={"order": n}) for n, unit in enumerate(outline)]


# ============================================================================
# I fatti
# ============================================================================

def _papers(outline: Outline) -> list[WorkId]:
    return [paper for section in outline.sections for unit in section.units
            for paper in unit.papers]


def facts(catalog: Catalog, outline: Outline, corpus: Optional[CorpusMap],
          left_out: Mapping[WorkId, str], cards: Sequence[Card],
          others: Mapping[WorkId, Optional[Difference]] = {},
          notes: Mapping[WorkId, Difference] = {}) -> dict[str, Fact]:
    """I numeri del survey. ``corpus``: la mappa da cui viene l'outline, se è quella di adesso;
    ``left_out``: chi non è nell'outline, e perché; ``others``: chi è diverso dagli altri
    (``differences.unlike``), e ``notes`` che cosa si è letto di quelli che lo sembravano."""
    found: dict[str, Fact] = {}

    def add(source: str, **values: int | str) -> None:
        found.update({name: Fact(value, source) for name, value in values.items() if value})

    funnel = acquisition.summary(catalog)
    searches = catalog._query("SELECT * FROM search_sessions WHERE in_corpus = 1 "
                              "AND kind = 'search' ORDER BY started_at")
    screened_by = [row["screening_model"] for row in searches]
    add("catalog: search_sessions", searches=funnel.sessions,
        searched_in=_all(name for row in searches for name in json.loads(row["sources_json"])),
        searched_when=_months([row["started_at"] for row in searches]),
        # Se di una ricerca non si sa, i giudizi non sono tutti di quelli che si sanno.
        screened_by=_all(screened_by) if all(screened_by) else "")
    add("catalog: search_records", results=funnel.records, titles=funnel.titles,
        accepted=funnel.accepted_titles, set_aside=funnel.set_aside_titles)
    add("catalog: search_records, acquisition_events", **{f"via_{via}": number for via, number in (
        Counter(one.via for one in acquisition.acquisitions(catalog).values()).items())})
    add("catalog: acquisition_events", retracted=catalog._query(
        "SELECT count(DISTINCT doc_id) FROM acquisition_events JOIN documents USING (doc_id) "
        "WHERE kind = 'removed' AND reason = ? AND status = 'excluded'",
        (acquisition.RETRACTED,))[0][0])
    inside = [doc_id for doc_id, status in documents.statuses(catalog).items()
              if status != "excluded"]
    add("catalog: documents", documents=len(inside),
        works=len({catalog.work_for_doc(doc_id) for doc_id in inside}))
    covered = {catalog.resolve_alias(paper) or paper for paper in _papers(outline)}
    if corpus:
        add("corpus_map.json: left_out", **{
            f"out_{why}": number
            for why, number in Counter(left_out.values()).items()})
        add("corpus_map.json: groups", groups=len(corpus.groups))
        add("corpus_map.json: works; outline.json: papers",
            homeless=len(corpus.works.keys() - covered))
    add("outline.json: papers", covered=len(covered))
    if corpus:
        least = covered & corpus_map.unlike(corpus, cards)
        read = [notes[paper].brings for paper in least if paper in notes]
        add("corpus_map.json: works.isolated; cards: scope", unlike=len(least))
        add("differences.json: papers", read_beside=len(read),
            apart=sum(map(bool, read)) or "none")
        add("corpus_map.json: works.isolated; differences.json: papers",
            marked=len(least & others.keys()))
    add("outline.json: made_by", structure={
        "model": "proposed by a language model", "code": "made"}[outline.made_by])
    if best := [versions[0] for paper in sorted(covered)
                if (versions := identity.versions(catalog, paper))]:
        years = sorted({version.year for version in best if version.year})
        add("catalog: versions", published=_span("in {}", "from {} to {}", years), preprints=sum(
            version.kind == "preprint" for version in best))
    # Una scheda resta buona anche se il modello della config cambia: lo dice lei chi l'ha fatta.
    add("cards: provenance.model", cards_model=_all(
        card.provenance.model for card in cards
        if card.identity.work_id in covered))
    add("config.yaml: resolve.dblp_index", verified_in="DBLP, Crossref or arXiv"
        if settings.resolve.dblp_index else "Crossref or arXiv")
    models = {role: model_for_role(role) for role in (
        "planner", "writer", "reviser", *critics())}
    if {models["reviser"]} == {models["writer"], *(
            [model_for_role("lead_writer")] * ("lead_writer" in settings.openrouter.role_models))}:
        del models["reviser"]  # chi ha scritto corregge anche: lo si tace
    add("config.yaml: openrouter", **{f"{role}_model": name for role, name in models.items()})
    return found


def _all(names: Iterable[Optional[str]]) -> str:
    """I nomi, ognuno una volta: uno può già essere un elenco («m/a, m/b»)."""
    return _join(sorted({name for some in names if some for name in some.split(", ")}))


def _join(parts: Iterable[str]) -> str:
    *most, last = [part for part in parts if part] or [""]
    return f"{', '.join(most)} and {last}" if most else last


def _months(dates: Sequence[str]) -> str:
    """«in March 2026», «between March 2026 and April 2026»; le date sono ISO, in ordine."""
    return _span("in {}", "between {} and {}", list(dict.fromkeys(
        f"{month_name[int(date[5:7])]} {date[:4]}" for date in dates)))


def _span(one: str, more: str, values: Sequence[object]) -> str:
    if not values:
        return ""
    return more.format(values[0], values[-1]) if len(values) > 1 else one.format(values[0])


# ============================================================================
# Il testo
# ============================================================================

_COLLECTED = (
    "{via_search} from a search",
    "{via_recovered} that could not be downloaded at first",
    "{via_snowball} from the works that the corpus cites, chosen by hand",
    "{via_related_survey} from a list of related surveys, chosen by hand",
    "{via_manual} added by hand",
    "{via_unknown} of unknown origin",
)
# Nel testo, e nella tabella. Non «esclusi»: l'introduzione può citarne uno, perché cerca in tutto
# l'indice.
_OTHERS = {
    "{out_not_ingested} not processed yet or without extractable text": "Not assigned: no text",
    "{out_not_citable} without a record verified in {verified_in}":
        "Not assigned: no verified record",
    "{out_no_card} without a valid summary": "Not assigned: no valid summary",
    "{out_off_scope} not about the topic of the survey": "Not assigned: off topic",
    "{homeless} without a place in the structure of the survey":
        "Not assigned: no place in the structure",
    "{out_related_survey:related survey/related surveys}, discussed in a separate section":
        "Related surveys",
}
_STEPS = {
    "Results of the searches": "{results}",
    "Distinct titles": "{titles}",
    "Judged relevant from title and abstract": "{accepted}",
    "Papers in the corpus": "{documents}",
    "Distinct works": "{works}",
    **{why: said.split()[0].replace(":related", "}") for said, why in _OTHERS.items()},
    "Assigned to the sections of the body": "{covered}",
}
_CAPTIONS = {
    "selection": ["How the papers were chosen."],
    "dates": [
        "When the {covered:paper/papers} assigned to the body were first made public.",
        "{undated:paper/papers} without a full date left out.",
        "The searches were run {searched_when}, and could not find what came later."],
    "map": ["The structure of the survey, with the number of papers assigned to each section. A "
            "paper counts where it is assigned, also if other sections cite it."],
}
_FEW_YEARS, _MOST_YEARS = 5, 18
_LIMITS = (
    "Screening, summaries and checks rely on language models, which make mistakes, and were not "
    "all checked by hand. The corpus has only papers whose full text was available: what it does "
    "not cover is not necessarily missing from the literature. Results measured in different "
    "settings are reported as they are, not ranked.")


class _Shown(NamedTuple):
    """Un fatto in una frase: ``{papers:paper/papers}`` è «1 paper» o «1,234 papers»."""

    value: int | str

    def __format__(self, names: str) -> str:
        if isinstance(self.value, str):
            return self.value
        one, _, many = names.partition("/")
        return f"{self.value:,} {one if self.value == 1 else many}".strip()


def _unlike(known: Mapping[str, Fact]) -> Iterable[str]:
    """Chi somiglia meno agli altri, che cosa si è letto di loro e a che cosa è servito."""
    many, read, apart, marked = (known[name].value if name in known else None
                                 for name in ("unlike", "read_beside", "apart", "marked"))
    it, each, they_do = ("it", "it", "it does") if many == 1 else ("them", "each", "they do")
    yield "{unlike:paper resembles/papers resemble} the rest of the corpus least."
    if read:
        yield (f"A language model read {it}" if read == many else
               "Of these, a language model read {read_beside}") + (
            f" beside the papers closest to {each}, and found " + (
                "nothing" if apart == "none" else f"in {each} something" if apart == read else
                "in {apart} of them something") + " that those do not do.")
    if marked:
        yield ("{marked} had a mark" if marked != many else
               f"{'It' if many == 1 else 'They'} had a mark") + (
            f", so that the plan of each section would give {it} a place for what {they_do} "
            "differently.")


def _shown(known: Mapping[str, Fact]) -> dict[str, _Shown]:
    return {name: _Shown(fact.value) for name, fact in known.items() if fact.value}


def _say(shown: Mapping[str, _Shown], *sentences: str) -> str:
    """Le frasi di cui si sanno tutti i fatti."""
    return " ".join(sentence.format_map(shown) for sentence in sentences if all(
        name in shown for _, name, _, _ in string.Formatter().parse(sentence) if name))


def _chain(shown: Mapping[str, _Shown]) -> list[figures.Step]:
    """I passi di ``_STEPS`` in fila, e accanto a ognuno da dove viene o chi è rimasto fuori."""
    def notes(title: str, parts: Iterable[str]) -> list[str]:
        found = [said for part in parts if (said := _say(shown, part))]
        return [title, *found] if title and found else found

    beside = {
        "{results}": notes("", ["{searches:search/searches} in {searched_in}, {searched_when}"]),
        "{accepted}": notes("", [
            "{set_aside:was/were} then set aside, as fewer papers were wanted"]),
        "{documents}": [*notes("", _COLLECTED), *notes("", [
            "{retracted} more removed, retracted after publication"])],
        "{covered}": notes("The others:", _OTHERS)}
    chain = [(name, what) for name, what in _STEPS.items()
             if what in ("{results}", "{titles}", "{accepted}", "{documents}", "{covered}")
             or what == "{works}" and "works" in shown and shown["works"] != shown.get("documents")]
    return [figures.Step(name, shown[what[1:-1]].value, beside.get(what, []))
            for name, what in chain if what[1:-1] in shown]


def text(known: Mapping[str, Fact]) -> str:
    """La metodologia, coi soli fatti che si sanno."""
    shown = _shown(known)

    def say(*sentences: str) -> str:
        return _say(shown, *sentences)

    def each(start: str, parts: Iterable[str]) -> str:
        found = _join(map(say, parts))
        return f"{start} {found}." if start and found else ""

    drawn = str(known["figures"].value).split(", ") if "figures" in known else []

    def figure(name: str) -> str:
        return f"![{say(*_CAPTIONS[name])}]({figures.FOLDER}/{name}.svg)" if name in drawn else ""

    rows = [f"| {name} | {number} |" for name, what in _STEPS.items() if (number := say(what))]
    parts = {
        "Collection": [
            say("We ran {searches:search/searches} {searched_when}.",
                "Sources: {searched_in}.",
                "This gave {results:result/results}, with "
                "{titles:distinct title/distinct titles}.",
                "A language model" + " ({screened_by})" * ("screened_by" in known) +
                " read titles and abstracts, and judged {accepted:title/titles} relevant.",
                "As fewer papers were wanted, {set_aside:of these was/of these were} set aside: "
                "those on the topic itself were taken before those that only touch it, from each "
                "search query in turn."),
            " ".join(filter(None, [
                each(say("The corpus has {documents:paper/papers}:"), _COLLECTED),
                say("We removed {retracted:paper/papers} retracted after publication.")]))],
        "Selection": [
            " ".join(filter(None, [
                say("The corpus has {works:distinct work/distinct works}.",
                    "The sections of the body have {covered:paper/papers} assigned to them, "
                    "published {published}.",
                    "Of {preprints} of these we know only a preprint."),
                each("The other works of the corpus are not assigned to them:", _OTHERS)])),
            figure("selection") or "\n".join(
                ["| Step | Papers |", "|---|---|", *rows] if rows else []),
            figure("dates")],
        "Organization and writing": [
            say("A language model ({cards_model}) summarized the papers: what they contribute, "
                "what they measure and their limitations, each with the sentences of the paper "
                "that say it.",
                "The papers were put in {groups:group/groups} by the similarity of these "
                "summaries.",
                # Con ``outline --keep`` i gruppi, e i paper, possono essere cambiati dopo.
                "The structure of the survey was {structure} from groups of similar papers, and "
                "could be corrected by hand, also for papers added later.",
                *_unlike(known),
                "A language model ({planner_model}) read the papers assigned to each section and "
                "planned it: the claims to make and, for each, the sentences of the papers that "
                "bear it out or limit it.",
                "From this plan {writer_model} wrote the section, one paragraph for each claim and "
                "from those sentences alone; a section with fewer than four papers, or without a "
                "usable plan, was written in one go from the papers.",
                "The rows of the table that compares the papers of a section were filled by "
                "{planner_model}, each from its paper alone.",
                "{reused:section was/sections were} kept from an earlier run, written and checked "
                "in the same way.",
                "The introduction, the open challenges and the conclusion have no papers of their "
                "own: they rest on those of the other sections, and on what a search in the whole "
                "corpus finds.",
                "{lead_writer_model} wrote {led} in one go.",
                "{not_led} planned and written like the sections of the body.",
                "{introduced_by} wrote the introduction in one go.",
                "Every specific statement cites the sentences behind it.",
                "Single sentences of these drafts were corrected by {reviser_model}, which also "
                "wrote what the models that plan and write the sections refused to write.",
                "Another pass ({critic_model}) compared every citation with those sentences; what "
                "they did not support was corrected or removed.",
                "What it accepted was read by a second model ({judge_model}), which could reject "
                "it.",
                "What that one accepted was read by a third ({council_model}), which could reject "
                "it too.",
                "{fewer_judgments:citation/citations} in the sections had fewer judgments, because "
                "a model gave no answer.",
                "To test this step, some wrong citations were mixed with the real ones, a result "
                "with its number credited to a paper whose words give no number: of {decoys}, "
                "{decoys_accepted}.",
                "The abstract was written last, from the text of the sections alone, and checked "
                "against it in the same way.",
                "Titles, authors, years and venues come from bibliographic records, and the "
                "numbers of this section from the records of the work: no model wrote them."),
            figure("map")],
        "Limitations": [_LIMITS]}
    return "\n\n".join("\n\n".join([f"### {title}", *filter(None, said)])
                       for title, said in parts.items() if any(said))
