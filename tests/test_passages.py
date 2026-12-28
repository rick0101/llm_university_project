"""Dal documento ai passaggi, e i loro file."""

from __future__ import annotations

import hashlib
import random

import pymupdf
import pytest
from pydantic import ValidationError

import paperhunter.config as cfg
from paperhunter.errors import InfraError
from paperhunter.ingestion import passages
from paperhunter.ingestion.pdf_text import parse_pdf
from paperhunter.ingestion.tei_parser import ParsedDocument, Section, Sentence, parse_tei
from paperhunter.models import PassagePayloadV4, SectionRole
from paperhunter.utils import files
from paperhunter.utils.files import write_atomic
from tests.tei_fakes import div, entry, ref, s, tei

DOC = "ab" * 32
WORK = "doc:" + DOC[:16]
R = SectionRole


@pytest.fixture(autouse=True)
def sizes(monkeypatch):
    """Le misure della config, scritte qui: i test non dipendono da come si tarano."""
    for name, value in (("min_tokens", 300), ("target_tokens", 450), ("max_tokens", 600)):
        monkeypatch.setattr(cfg.settings.passages, name, value)


def document(*sections) -> ParsedDocument:
    """Ogni sezione è (titoli, ruolo, paragrafi); un paragrafo, le lunghezze in token delle frasi.
    Una frase di n token occupa 4n caratteri, compreso lo spazio che la segue."""
    count, built = 0, []
    for path, role, *paragraphs in sections:
        texts = []
        for lengths in paragraphs:
            row = []
            for tokens in lengths:
                count += 1
                row.append(Sentence(f"s{count}", f"{count:>{4 * tokens - 1}}".replace(" ", "x")))
            texts.append(tuple(row))
        built.append(Section(tuple(path), role, tuple(texts)))
    return ParsedDocument("Titolo", (), None, tuple(built))


def cut(*sections) -> list[tuple[int, int]]:
    """Numero della prima e dell'ultima frase di ogni passaggio."""
    return [(int(p.sids[0][1:]), int(p.sids[-1][1:]))
            for p in passages.build(document(*sections), DOC)]


BODY = (("1 Intro",), R.INTRODUCTION)


# ============================================================================
# Dove si taglia
# ============================================================================

def test_a_short_text_is_one_passage():
    assert cut((*BODY, [10])) == [(1, 1)]
    assert cut((*BODY, [50, 50], [50, 50], [300])) == [(1, 5)]


def test_passages_end_at_a_paragraph_when_the_sizes_allow_it():
    assert cut((*BODY, [100] * 3, [100] * 4, [100] * 3)) == [(1, 3), (4, 7), (8, 10)]
    # un paragrafo troppo lungo si taglia tra due frasi, in parti simili
    assert cut((*BODY, [100] * 8)) == [(1, 4), (5, 8)]
    # meglio un taglio dentro il paragrafo che un pezzo troppo corto
    assert cut((*BODY, [100] * 6 + [60], [40])) == [(1, 4), (5, 8)]


def test_a_sentence_is_never_split():
    assert cut((*BODY, [100, 700, 100])) == [(1, 1), (2, 2), (3, 3)]
    long = passages.build(document((*BODY, [700])), DOC)[0]
    assert long.n_tokens > 600 and long.sids == ["s1"]


@pytest.mark.parametrize("tokens,count", [(600, 1), (601, 2)])
def test_the_maximum_holds(tokens, count):
    assert len(cut((*BODY, [40, tokens - 40]))) == count


def test_short_sections_share_a_passage():
    def three(size):
        return passages.build(document(
            (("3 Method",), R.METHOD, [size]),
            (("3 Method", "3.1 A"), R.METHOD, [size]),
            (("3 Method", "3.2 B"), R.METHOD, [size])), DOC)

    assert [(p.section_path, len(p.sids)) for p in three(100)] == [(["3 Method"], 3)]
    # se non sono corte, ognuna il suo: anche se insieme ci starebbero
    assert [p.section_path for p in three(250)] == [
        ["3 Method"], ["3 Method", "3.1 A"], ["3 Method", "3.2 B"]]
    # il titolo è quello comune, non quello della prima
    twins = [(("3 Method", title), R.METHOD, [100]) for title in ("3.1 A", "3.2 B")]
    assert [p.section_path for p in passages.build(document(*twins), DOC)] == [["3 Method"]]


@pytest.mark.parametrize("path,role", [
    (("2 Related",), R.INTRODUCTION),  # un'altra sezione di primo livello
    (("1 Intro", "1.1 Limits"), R.LIMITATIONS),  # un altro ruolo
])
def test_some_sections_never_share_a_passage(path, role):
    built = passages.build(document((*BODY, [20]), (path, role, [20])), DOC)
    assert [(tuple(p.section_path), p.section_role) for p in built] == [
        (("1 Intro",), R.INTRODUCTION), (path, role)]


def test_a_text_without_a_title_continues_the_section():
    """GROBID spezza a volte una sezione in due ``div``: il taglio non deve accorgersene."""
    path = ("4 Results",)
    whole = [(path, R.EXPERIMENTS, [250], [250])]
    broken = [(path, R.EXPERIMENTS, [250]), (path, R.EXPERIMENTS, [250])]
    assert cut(*whole) == cut(*broken) == [(1, 2)]


def test_a_caption_stands_alone():
    figures = [(("Figure 1",), R.CAPTION, [20]), (("Figure 1",), R.CAPTION, [20]),
               (("Table 1",), R.TABLE, [20], [20]), (("Table 1",), R.TABLE, [20])]
    assert cut((*BODY, [20]), *figures) == [(1, 1), (2, 2), (3, 3), (4, 5), (6, 6)]


def test_the_sizes_come_from_the_config(monkeypatch):
    for name, value in (("min_tokens", 100), ("target_tokens", 150), ("max_tokens", 200)):
        monkeypatch.setattr(cfg.settings.passages, name, value)
    assert cut((*BODY, [100] * 4)) == [(1, 1), (2, 2), (3, 3), (4, 4)]


@pytest.mark.parametrize("sizes", [(451, 450, 600), (300, 601, 600), (0, 450, 600)])
def test_sizes_out_of_order_are_refused(sizes):
    with pytest.raises(ValidationError):
        cfg.PassagesConfig(**dict(zip(("min_tokens", "target_tokens", "max_tokens"), sizes)))


def test_nothing_is_lost_or_moved():
    """Documenti a caso: ogni frase in un passaggio solo, in ordine, ai suoi offset."""
    rng = random.Random(4)
    for _ in range(60):
        titles = [((f"{i} T", f"{i}.{j} U")[:rng.randint(0, 2)],
                   rng.choice([R.METHOD, R.OTHER, R.CAPTION])) for i in range(4) for j in range(3)]
        doc = document(*[(path, role, *[[rng.choice([1, 5, 30, 90, 400, 650])
                                         for _ in range(rng.randint(1, 9))]
                                        for _ in range(rng.randint(1, 4))])
                         for path, role in titles])
        built = passages.build(doc, DOC)
        texts = {x.sid: x.text for x in doc.sentences()}
        assert [sid for p in built for sid in p.sids] == list(texts)
        assert [p.order for p in built] == list(range(len(built)))
        assert len({p.chunk_id for p in built}) == len(built)
        for p in built:
            assert [p.text[a.start:a.end] for a in p.sent_spans] == [texts[x] for x in p.sids]
            assert p.n_tokens <= 600 or len(p.sids) == 1
            assert p.n_tokens == -(-len(p.text) // 4)
            assert p.content_sha == hashlib.sha256(p.text.encode()).hexdigest()


# ============================================================================
# Dal TEI al file
# ============================================================================

def example(**kwargs) -> ParsedDocument:
    return parse_tei(tei(
        div(s("Una frase.") + " "
            + s(f"Come dice {ref('[2]', 'b1')} e {ref('[9]')}, {ref('[1]', 'b0')}."),
            s(f"{ref('[1]', 'b0')} no."), head="Method", n="3"),
        abstract=f"<p>{s('Il riassunto.')}</p>", annex=div(s("In fondo."), head="Proofs", n="A"),
        bibliography=entry("b0", "Rossi", "2020") + entry("b1", "Bianchi", "2021"),
        **kwargs).encode())


def test_the_payload_of_a_passage():
    abstract, method, appendix = passages.build(example(), DOC)
    assert abstract.section_role is R.ABSTRACT and appendix.section_role is R.APPENDIX
    assert appendix.section_path == ["Proofs"]
    assert method.to_dict() == {
        **PassagePayloadV4.from_json(method.to_json()).to_dict(),
        "chunk_id": hashlib.sha256(f"{DOC}|s2|s4".encode()).hexdigest()[:16],
        "doc_id": DOC, "work_id": WORK, "order": 1, "parse_quality": "tei",
        "section_path": ["Method"], "section_role": "method", "sids": ["s2", "s3", "s4"],
        "text": "Una frase. Come dice [2] e [9], [1].\n\n[1] no.",
        "content_sha": hashlib.sha256(method.text.encode()).hexdigest(),
        "n_tokens": 12,
    }
    assert [(method.text[c.start:c.end], c.ref_local_id, c.sid, c.work_id)
            for c in method.callouts] == [
        ("[2]", "b1", "s3", None), ("[1]", "b0", "s3", None), ("[1]", "b0", "s4", None)]


def test_a_document_without_a_tei_has_passages_too():
    doc = document(((), R.OTHER, [100] * 3, [200] * 4))
    built = passages.build(
        ParsedDocument("T", (), None, doc.sections, parse_quality="fallback"), DOC)
    assert {p.parse_quality for p in built} == {"fallback"} and len(built) == 3
    assert all(p.section_path == [] and p.section_role is R.OTHER for p in built)


def test_the_file_is_the_same_every_time(tmp_path):
    first = passages.save(DOC, passages.build(example(), DOC))
    path = passages.path_of(DOC)
    assert path.read_text(encoding="utf-8") == first
    assert passages.save(DOC, passages.build(example(), DOC)) == first
    rows = [PassagePayloadV4.from_json(line) for line in first.splitlines()]
    assert rows == passages.build(example(), DOC)
    assert [p.name for p in path.parent.iterdir()] == [f"{DOC}.jsonl"]


def test_a_file_is_never_left_halfway(tmp_path, monkeypatch):
    path = tmp_path / "nuova" / "f.json"
    write_atomic(path, b"vecchio")

    def full(*_):
        raise OSError("disco pieno (finto)")

    monkeypatch.setattr(files.os, "replace", full)
    with pytest.raises(InfraError, match="f.json non scritto"):
        write_atomic(path, b"nuovo")
    assert path.read_bytes() == b"vecchio"


def test_the_text_of_a_pdf_can_always_be_written(tmp_path, monkeypatch):
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(tmp_path / "a.pdf")
    monkeypatch.setattr(pymupdf.Page, "get_text",
                        lambda self, kind: [(0, 0, 0, 0, "Un \ud800 isolato.", 0, 0)])
    built = passages.build(parse_pdf(tmp_path / "a.pdf"), DOC)
    assert "Un ? isolato." in passages.save(DOC, built)


def test_who_changes_the_rules_raises_their_number():
    """Se questo cambia, i passaggi già scritti non sono quelli che si farebbero ora: va alzato
    ``RULES``, se no nessun ingest li rifà."""
    figure = ('<figure xml:id="f0"><head>Figure 1 : A network of filters</head><label>1</label>'
              "<figDesc/></figure>")
    text = " ".join(s(f"Sentence number {n} of this section says something new.")
                    for n in range(60))
    parsed = parse_tei(tei(
        div(s(f"Attacks {ref('[1, 2]', 'b0')} and {ref('Verdi et al., 2021', 'b2')} are known."),
            "No marks here. Dr. Rossi et al. agree with Fig. 3. The end.",
            head="Introduction", n="1")
        + div(text, s("A last one."), head="Threat Model", n="2")
        + div(s(f"As in {ref('[3]')}."), head="2.1 Goals 2.2 Access of the attacker")
        + div(text, head="Discussion and Limitations", n="6") + figure
        + div(s("We thank them."), head="Acknowledgments"),
        abstract=f"<div><p>{s('We study filters.')}</p></div>",
        annex=div(s("More prompts."), head="A Prompts"),
        bibliography="".join(entry(f"b{n}", name, year) for n, (name, year) in enumerate(
            [("Rossi", "2020"), ("Bianchi", "2019"), ("Verdi", "2021")]))).encode())
    written = "\n".join([repr(parsed), *(
        passage.to_json() for passage in passages.build(parsed, DOC))])
    assert (passages.RULES, hashlib.sha256(written.encode()).hexdigest()[:16]) == (
        4, "10bb687a871c8c2b")
