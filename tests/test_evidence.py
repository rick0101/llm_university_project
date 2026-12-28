"""I passaggi di ``write``: scelti per il Writer, riletti per il Critic, registrati nel run."""

import json
import re
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest

from paperhunter import config as cfg
from paperhunter import runs
from paperhunter.agents import context, evidence
from paperhunter.agents.state import SectionDraft, SectionOutline, VerificationDetail
from paperhunter.cards import builder
from paperhunter.catalog import acquisition
from paperhunter.catalog.release import BIB_NAME, MANIFEST_NAME
from paperhunter.catalog.store import Catalog
from paperhunter.errors import IndexNotReady
from paperhunter.indexing import diagnostics, vector_index
from paperhunter.models import ContextRequest, ResolutionLevel, WorkRecord
from paperhunter.resolve import identity
from paperhunter.resolve.records import Record
from paperhunter.runs.checkpoints import runs_base
from tests import index_fakes, tei_fakes
from tests.evaluation import harness
from tests.index_fakes import build, passage, sha
from tests.test_index import Index, index, model  # noqa: F401
from tests.test_ingest import Reply, corpus, grobid  # noqa: F401
from tests.test_write_outline import FIXTURE
from tests.writing_fakes import Llm, everywhere


def known(paper: str, number: int, key: str) -> None:
    """Il paper è un'opera riconosciuta, con la sua chiave."""
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog.put_work(WorkRecord(
            work_id=f"arxiv:2001.{number:05}", level=ResolutionLevel.ESATTO, title=paper,
            year=2020 + number, authors=["Ada Rossi"], bibtex_key=key, in_corpus=True,
            doc_ids=[sha(paper)]))


@pytest.fixture
def found(monkeypatch, tmp_path, model):  # noqa: F811
    """``Evidence`` su tre passaggi di Alpha, due di Beta (citabili) e tre di Gamma (no).

    La domanda ``q`` li trova in quest'ordine: tutti quelli di Alpha, Gamma, Beta; ``z`` al
    contrario.
    """
    passages = [passage(paper, order, f"{paper} {order}", category=["Attacks"],
                        sent_attr={"s1": "OWN"} if order == 0 else {},
                        **({"work_id": work_id} if work_id else {}))
                for paper, count, work_id in (("Alpha", 3, "arxiv:2001.00001"), ("Gamma", 3, None),
                                              ("Beta", 2, "arxiv:2001.00002"))
                for order in range(count)]
    near = {found.text: [1 - rank / 20, rank / 20] + [0] * 6
            for rank, found in enumerate(passages)}
    build(monkeypatch, tmp_path, passages, near | {"q": near["Alpha 0"], "z": near["Beta 1"]})
    known("Alpha", 1, "Alpha_2021_A")
    known("Beta", 2, "Beta_2022_B")
    monkeypatch.setattr(vector_index, "require_current", lambda catalog: None)
    monkeypatch.setattr(evidence, "_require_bibliography", lambda catalog: None)
    with evidence.opened() as service:
        yield service


def searched(found, *queries: str) -> context.Context:
    """Il materiale di una parte senza paper suoi, che fa queste domande."""
    return context.search_context(found._service, found._catalog, ContextRequest(
        run_id="r", unit_id="s", section_key="s", queries=queries, token_budget=30_000))


def texts(made: context.Context) -> dict[str, list[str]]:
    """Chiave → le frasi che se ne possono citare."""
    return {source.key: [said.text for said in source.said.values()]
            for source in made.sources.values()}


# ============================================================================
# Il Writer
# ============================================================================

def test_two_passages_of_every_citable_work(found):
    made = searched(found, "q")
    assert texts(made) == {"Alpha_2021_A": ["Alpha 0", "Alpha 1"],
                           "Beta_2022_B": ["Beta 0", "Beta 1"]}
    assert "=== P1 ===\nAlpha. Ada Rossi, 2021\n--- Method ---\ns1 O: Alpha 0\n" in made.text
    assert "Gamma" not in made.text and "P1 ASSIGNED" not in made.text
    assert [block.key for block in made.pack.blocks] == ["Alpha_2021_A", "Beta_2022_B"]
    assert made.pack.shown_chunk_ids == [passage(*one).chunk_id for one in (
        ("Alpha", 0), ("Alpha", 1), ("Beta", 0), ("Beta", 1))]


def test_every_work_has_one_before_any_has_two(found, monkeypatch):
    monkeypatch.setattr(context, "_FOUND", 3)
    assert texts(searched(found, "q")) == {"Alpha_2021_A": ["Alpha 0", "Alpha 1"],
                                           "Beta_2022_B": ["Beta 0"]}


def test_the_answers_to_all_the_questions_are_merged(found, model):  # noqa: F811
    both = texts(searched(found, "q", "z"))
    assert set(both) == {"Alpha_2021_A", "Beta_2022_B"}
    assert "Alpha 0" in both["Alpha_2021_A"] and "Beta 1" in both["Beta_2022_B"]
    assert model.paid() == 0


def test_key_and_citability_are_those_of_the_catalog_now(found):
    known("Gamma", 3, "Gamma_2023_C")
    with Catalog(cfg.settings.catalog.path) as catalog:
        acquisition.remove(catalog, sha("Alpha"), reason="prova")
    assert texts(searched(found, "q")) == {"Gamma_2023_C": ["Gamma 0", "Gamma 1"],
                                           "Beta_2022_B": ["Beta 0", "Beta 1"]}


def test_the_sentences_of_a_work_come_from_one_document(found):
    """Dopo l'index il documento di Beta passa all'opera di Gamma: ``s1`` di chi dei due?"""
    known("Gamma", 4, "Delta_2024_D")
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog._execute("UPDATE documents SET work_id = 'arxiv:2001.00004' WHERE doc_id = ?",
                         (sha("Beta"),))
    made = searched(found, "q")
    assert texts(made) == {"Alpha_2021_A": ["Alpha 0", "Alpha 1"],
                           "Delta_2024_D": ["Gamma 0", "Gamma 1"]}
    assert made.sources[2].doc_id == sha("Gamma")


# ============================================================================
# Il Critic
# ============================================================================

def test_the_passages_of_the_cited_sentences(found):
    refs = [f"{sha('Beta')}:s2", f"{sha('Alpha')}:s1", f"{sha('Alpha')}:s99"]
    assert {ref: one.text for ref, one in found.passages(refs).items()} == {
        refs[0]: "Beta 1", refs[1]: "Alpha 0"}
    assert found.passages([]) == {}


def detail(key: str, *said: tuple[str, str]) -> VerificationDetail:
    return VerificationDetail(citation_key=key, evidence=[ref for ref, _ in said],
                              quotes=[quote for _, quote in said])


def test_what_was_judged_holds_while_its_sentences_are_the_same(found):
    alpha = f"{sha('Alpha')}:s1", "Alpha 0"
    assert found.holds([detail("Alpha_2021_A", alpha), detail(
        "Beta_2022_B", (f"{sha('Beta')}:s1", "Beta 0"), (f"{sha('Beta')}:s2", "Beta 1"))])
    for changed in ((alpha[0], "Alpha 1"), (f"{sha('Alpha')}:s99", "Alpha 0")):
        assert not found.holds([detail("Alpha_2021_A", alpha, changed)])
    assert not found.holds([VerificationDetail(citation_key="Alpha_2021_A", evidence=[alpha[0]])])
    # Una frase generica accompagna una degli autori, ma da sola oggi non si potrebbe citare.
    assert not found.holds([detail("Beta_2022_B", (f"{sha('Beta')}:s2", "Beta 1"))])


@pytest.mark.parametrize("section, good", [("limitations", True), ("table", True),
                                           ("method", False)])
def test_a_generic_sentence_is_judged_as_who_wrote_saw_it(found, monkeypatch, section, good):
    """Nei limiti e in una tabella è degli autori anche ciò che non dice di chi è: chi scrive lo
    vede così, e lo cita."""
    one = passage("Alpha", 0, "It says so.", section_role=section, sent_attr={"s1": "BACKGROUND"})
    monkeypatch.setattr(found, "passages", lambda refs: dict.fromkeys(refs, one))
    assert found.holds([detail("Alpha_2021_A", (f"{sha('Alpha')}:s1", "It says so."))]) is good


def test_the_words_of_a_work_that_is_now_another_do_not_hold(found):
    """Fra due comandi ``resolve`` può riconoscere un PDF: ciò che dice non è più di Beta."""
    known("Gamma", 4, "Delta_2024_D")
    with Catalog(cfg.settings.catalog.path) as catalog:
        catalog._execute("UPDATE documents SET work_id = 'arxiv:2001.00004' WHERE doc_id = ?",
                         (sha("Beta"),))
    said = f"{sha('Beta')}:s1", "Beta 0"
    assert not found.holds([detail("Beta_2022_B", said)])
    assert found.holds([detail("Delta_2024_D", said)])


@pytest.mark.parametrize("role, about, key, good", [
    ("OWN", [], "Alpha_2021_A", True), ("REPORTED", ["2"], "Alpha_2021_A", False),
    ("REPORTED", ["2"], "Beta_2022_B", True), ("OWN", ["2"], "Beta_2022_B", False),
    ("REPORTED", ["2", "3"], "Beta_2022_B", False), ("REPORTED", [None], "Beta_2022_B", False),
    ("REPORTED", ["9"], "Beta_2022_B", True)])  # un id di prima
def test_of_whom_a_sentence_speaks(found, role, about, key, good):
    """Un paper si cita per ciò che dice di sé; un'altra opera, per una frase tutta su di lei."""
    found._catalog.add_alias("arxiv:2001.00009", "arxiv:2001.00002", source="prova")
    one = passage("Alpha", 0, "It says so.", sent_attr={"s1": role}, callouts=[
        {"sid": "s1", "start": 0, "end": 2, "ref_local_id": "b1",
         "work_id": n and f"arxiv:2001.0000{n}"} for n in about])
    assert context.speaks_of(found._catalog, one, "s1", key) is good


def test_the_open_challenges_start_also_from_who_is_unlike_the_others(found, monkeypatch):
    """Anche in una ripresa che del corpo non ha più niente da scrivere, e non ne prepara i
    paper."""
    monkeypatch.setattr(evidence.survey, "_CHOSEN", 1)
    found.prepare([])
    body = [SectionDraft(section_key="s1_1").rewritten(
        "One stops them [Alpha_2021_A:s1]. Another does not [Beta_2022_B:s1].")]
    last = SectionOutline(key="open_challenges", title="Open", section_type="discussion")
    assert found._first(last, body) == ["Alpha_2021_A"]
    last.unlike = {"arxiv:2001.00002": "", "arxiv:2001.00003": ""}
    assert found._first(last, body) == ["Alpha_2021_A", "Beta_2022_B"]


# ============================================================================
# L'indice giusto
# ============================================================================

def test_a_sample_is_said(index, caplog):  # noqa: F811
    index.pdf("a")
    index.pdf("b")
    index.ingest()
    assert index("--sample", "1") == 0
    with pytest.raises(IndexNotReady, match="nessuna opera"), evidence.opened():
        pass
    assert "campione di 1 documenti" in caplog.text


def test_an_index_behind_the_catalog_is_refused_only_to_a_new_write(index,  # noqa: F811
                                                                    monkeypatch):
    index.pdf("a")
    index.ingest()
    with pytest.raises(IndexNotReady), evidence.opened():
        pass
    assert index() == 0
    with pytest.raises(IndexNotReady, match="nessuna opera"), evidence.opened():
        pass  # nessuna opera riconosciuta: non si potrebbe citare niente
    known("a", 1, "Alpha_2021_A")
    with pytest.raises(IndexNotReady, match="prima delle ultime modifiche"), evidence.opened():
        pass
    monkeypatch.setattr(evidence, "_require_bibliography", lambda catalog: None)
    with evidence.opened(resuming=True):
        pass


# ============================================================================
# Diagnostica
# ============================================================================

def test_no_run_no_diagnostics(found, tmp_path):
    assert runs.current() is None
    searched(found, "q")
    assert not list(tmp_path.rglob(diagnostics.PROBES_NAME))


def test_a_file_that_cannot_be_written_does_not_stop_the_survey(found, monkeypatch, tmp_path,
                                                                caplog):
    run = type("Run", (), {"run_id": "r", "run_dir": tmp_path / "manca"})
    monkeypatch.setattr(runs, "current", lambda: run)
    assert len(texts(searched(found, "q"))) == 2
    assert "non registrata" in caplog.text


def test_the_file_stays_readable(found, monkeypatch, tmp_path):
    """Con un testo che non si può codificare, e quando il disco si riempie a metà di una riga."""
    monkeypatch.setattr(runs, "current",
                        lambda: type("Run", (), {"run_id": "r", "run_dir": tmp_path}))
    file = tmp_path / diagnostics.PROBES_NAME
    searched(found, "q\ud83d")
    before = file.read_bytes()

    def full(path, *args, **kwargs):
        with open(path, "ab") as out:
            out.write(b'{"schema": "pro')
        raise OSError("disco pieno (finto)")

    with monkeypatch.context() as patch:
        patch.setattr(diagnostics, "open", full, raising=False)
        searched(found, "q")
    assert file.read_bytes() == before
    rows = [json.loads(line) for line in before.splitlines()]
    assert len(rows) == 2 and rows[0]["query"] == "q?"


# ============================================================================
# ``write`` per intero: ingest, opere riconosciute, indice, bibliografia, survey
# ============================================================================

NAMES = "abcdef"


def paper(name: str) -> Reply:
    """Un paper coi suoi risultati e i Related Work."""
    return Reply(200, tei_fakes.tei("".join(
        tei_fakes.div("".join(tei_fakes.s(f"{said} {name}, sentence {n}. ") for n in range(40)),
                      head=head, n=str(number))
        for number, (head, said) in enumerate((
            ("Results", "We propose a filter of prompts called"),
            ("Related Work", "Others attack the filter")), start=1)), title=f"Paper {name}"))


def recognized(name: str, number: int) -> None:
    """Quello che fa ``resolve`` quando riconosce il documento."""
    record = Record("arxiv", "2026-01-01", f"2001.0000{number}", f"Paper {name}", ("Ada Rossi",),
                    2020, None, "preprint", arxiv_id=f"2001.0000{number}", published="2020-01-01")
    with Catalog(cfg.settings.catalog.path) as catalog, catalog.transaction():
        identity.put(catalog, f"arxiv:2001.0000{number}", (record,), "1", sha(name))


def release(index) -> None:  # noqa: F811
    assert index.corpus.cli("corpus", "release", "--out", cfg.settings.output.base_dir) == 0


def carded(index, monkeypatch, names: str, sid: str = "s1") -> None:  # noqa: F811
    """Ognuno di questi paper ha la sua scheda. ``sid``: la frase che dice che cosa propone."""
    monkeypatch.setattr(cfg.settings.cards, "dir", str(index.corpus.root.parent / "cards"))
    with Catalog(cfg.settings.catalog.path) as catalog:
        for name in names:
            card = builder.write(builder.read(catalog, sha(name)), SimpleNamespace(
                model="m", complete=lambda prompt: SimpleNamespace(
                    text=index_fakes.CARD.replace("s1", sid))))
            assert card.provenance.validation == "valid"


@pytest.fixture
def survey(index, monkeypatch):  # noqa: F811
    """Sei opere riconosciute, con scheda e indice, e la bibliografia; ``survey(...)`` è
    ``write``."""
    for name in NAMES:
        index.pdf(name, "Prompt Injection")
        index.grobid.answers[name] = paper(name)
    index.ingest()
    for number, name in enumerate(NAMES, start=1):
        recognized(name, number)
    assert index() == 0
    release(index)
    carded(index, monkeypatch, NAMES)
    llm = Llm()
    everywhere(monkeypatch, llm)
    index.model.paid()

    def write(*args: str) -> int:
        return index.corpus.cli("--run-id", "w", "write", *args)

    write.llm, write.index, write.dir = llm, index, runs_base() / "w"
    return write


def rows(survey) -> list[dict]:
    return [json.loads(line)
            for line in (survey.dir / diagnostics.PROBES_NAME).read_text().splitlines()]


def test_write_on_a_real_index(survey):
    assert survey("--outline", str(FIXTURE)) == 0
    written = rows(survey)
    assert len({row["query_id"] for row in written}) == len(written)
    asked = [row for row in written if row["kind"] == "section"]
    contexts = [row for row in written if row["kind"] == "context"]
    # Una stesura per sezione: in una richiesta, o da un piano.
    assert len(contexts) == len(survey.llm.asked("writer")) + len(survey.llm.asked("planner"))
    assert {row["section"] for row in asked} == {row["section"] for row in contexts}
    for row in asked:
        scores = [hit["score"] for hit in row["channels"]["dense"]]
        assert row["fused"] and scores == sorted(scores, reverse=True) and scores[0] > scores[-1]
    # Le domande vengono dall'outline: se ne paga solo il vettore, una volta.
    assert survey.index.model.paid() == len({row["query"] for row in asked})

    # Il Critic ha letto il testo dei PDF delle opere citate, e tutto è verificato.
    read = "".join(survey.llm.asked("critic"))
    assert all(f"We propose a filter of prompts called {name}, sentence" in read for name in NAMES)
    assert "Others attack" not in read
    text = next(survey.dir.parents[1].rglob("survey.md")).read_text()
    assert len(set(re.findall(r"\[(Rossi_\w+)\]", text))) == len(NAMES)
    assert "P1" not in text and not re.search(r":s\d", text)
    start = json.loads((survey.dir / "manifest.json").read_text())["starts"][-1]
    assert "index_manifest" in start["inputs"]


def test_the_harness_reads_the_probes(survey):
    probe_row_errors = harness("readers.probes").probe_row_errors
    assert survey("--outline", str(FIXTURE)) == 0
    written = rows(survey)
    assert [probe_row_errors(row) for row in written] == [[]] * len(written)
    row = written[0]
    for change in ({"kind": "altro"}, {"fused": None}, {"in_più": 1}):
        assert probe_row_errors(row | change)
    row.pop("query_id")
    assert probe_row_errors(row)


def test_who_wants_only_dblp_is_told_which_setting_to_change(survey, monkeypatch, caplog):
    monkeypatch.setattr(cfg.settings.citability, "require_dblp", True)
    assert survey("--outline", str(FIXTURE)) == 2 and survey.llm.seen == []
    assert "citability.require_dblp" in caplog.text and "mettila a false" in caplog.text
    assert "corpus release" not in caplog.text


def test_the_bibliography_is_asked_for_this_corpus(survey, monkeypatch, caplog):
    """Un comando senza ``--corpus`` scriverebbe qui quella di un altro."""
    out = Path(cfg.settings.output.base_dir)
    (out / MANIFEST_NAME).unlink()
    monkeypatch.setattr(cfg.settings, "_corpus", "celle")
    assert survey("--outline", str(FIXTURE)) == 3 and survey.llm.seen == []
    assert set(re.findall(r"paperhunter [^»]+", caplog.text)) == {
        f"paperhunter --corpus celle corpus release --out {shlex.quote(str(out))}"}


@pytest.mark.parametrize("damage", ["missing", "behind", "unfinished", "no bibliography"])
def test_write_without_a_good_index_pays_nothing_and_changes_nothing(survey, damage, monkeypatch):
    assert survey("--outline", str(FIXTURE)) == 0
    before = {path: path.read_bytes() for path in (survey.dir / "checkpoints").iterdir()}
    survey.llm.seen.clear()
    survey.index.model.paid()
    manifest = vector_index.manifest_path(vector_index.collection_name())
    if damage == "missing":
        manifest.unlink()
    elif damage == "behind":
        survey.index.pdf("g", "Prompt Injection")
        survey.index.ingest()
    elif damage == "no bibliography":
        path = Path(cfg.settings.output.base_dir) / BIB_NAME
        path.write_text(path.read_text().replace("Rossi_2020", "Altri_2020", 1))
    else:  # la collezione non ha tutti i punti del suo manifest
        monkeypatch.setattr(vector_index, "require_current", lambda catalog: None)
        point = next(iter(survey.index.points()))
        with vector_index.opened() as client:
            client.delete(vector_index.collection_name(), [point])
    assert survey("--outline", str(FIXTURE)) == 3
    assert survey.llm.seen == [] and survey.index.model.paid() == 0
    assert {path: path.read_bytes() for path in (survey.dir / "checkpoints").iterdir()} == before


def test_works_recognized_after_the_index_can_be_cited_by_a_resumed_write(survey, monkeypatch):
    """L'indice ha ancora il lavoro provvisorio di ``g``: Writer e Critic usano il catalogo."""
    from paperhunter.agents import pipeline

    survey.index.pdf("g", "Prompt Injection")
    survey.index.grobid.answers["g"] = paper("g")
    survey.index.ingest()
    assert survey.index() == 0

    def stop(state, **_):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "write", stop)
        assert survey("--outline", str(FIXTURE)) == 130
    recognized("g", 7)
    assert survey("--resume", "w") == 3  # la bibliografia non la conosce ancora
    assert survey.llm.asked("writer") == []
    release(survey.index)
    assert survey("--resume", "w") == 0
    assert "prompts called g, sentence" in "".join(survey.llm.asked("critic"))


def test_a_resumed_write_wants_its_own_index(survey, monkeypatch):
    from paperhunter.agents import pipeline

    def stop(state, **_):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "verify", stop)
        assert survey("--outline", str(FIXTURE)) == 130
    searched = rows(survey)
    survey.llm.seen.clear()
    survey.index.model.paid()
    # Il catalogo va avanti, l'indice resta quello del run.
    survey.index.pdf("g", "Prompt Injection")
    survey.index.ingest()
    assert survey("--resume", "w") == 0
    assert survey.llm.asked("writer") == [] and survey.llm.asked("critic")
    # Il Critic ritrova lo stesso materiale, senza pagarlo.
    again = rows(survey)
    assert again[:len(searched)] == searched and survey.index.model.paid() == 0
    assert sorted((row["section"], row["query"], json.dumps(row["fused"]))
                  for row in again[len(searched):]) == sorted(
        (row["section"], row["query"], json.dumps(row["fused"])) for row in searched)

    assert survey.index() == 0
    survey.llm.seen.clear()
    assert survey("--resume", "w") == 1 and survey.llm.seen == []
