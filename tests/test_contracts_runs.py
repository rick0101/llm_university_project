"""Contratti del tema run: ``CallRecord`` (``call/1``),
``RunManifest`` (``run_manifest/1``) e ``RunCheckpoint`` (``checkpoint/1``).

Cosa prova:
1. le righe vere di ``call_log.record_call`` (log configurato su ``tmp_path``, risposte finte)
   si rileggono e si riscrivono identiche byte per byte, in 6 casi;
2. le righe scritte a mano di ``tests/fixtures/contracts/runs/call1_rows.jsonl`` tornano con lo
   stesso valore (null ≡ assente per i facoltativi), e il harness le accetta;
3. batteria di accordo col harness: per ogni riga, il lettore del harness la accetta se e solo se
   ``CallRecord.from_line`` la accetta (almeno 20 valide e 50 non valide), sia come testo sia
   come byte; in byte anche BOM, UTF-16, UTF-32, Latin-1, surrogati codificati e annidamento
   troppo profondo. L'unico disaccordo, dichiarato e provato a parte: un surrogato isolato
   scritto come escape (il harness accetta, ``CallRecord`` rifiuta, ``call_log`` non lo scrive).
   Dove l'harness non c'è si controlla quante ne accetta ``CallRecord``, le stesse su cui i due
   sono d'accordo;
4. campi obbligatori e proprietà uguali allo schema del harness (anche ``tokens``);
5. fixture scritta a mano ``call-1.json`` e validatori del tema, ognuno con un caso positivo e uno
   negativo;
6. ``RunManifest`` (``run_manifest/1``): fixture scritta a mano, versione, validatori delle parti
   (avvio chiuso o aperto, righe senza costo, ``mismatch`` coerente, commit, chiavi e valori).
   Il manifest scritto dalla CLI si prova in ``tests/test_runs_manifest.py``.
7. ``RunCheckpoint`` (``checkpoint/1``): fixture scritta a mano (ordine delle chiavi di ``data``
   conservato, non ordinato), versione, validatori (nodo, fase, ordine, chiave, campi ignoti).
   I checkpoint scritti dalla CLI si provano in ``tests/test_run_checkpoints.py``.

Ermetico: nessuna rete, nessun processo; i file si scrivono solo in ``tmp_path``. L'harness di
valutazione (``eval``) è un programma a parte: dove non c'è, i test che lo usano si saltano.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from paperhunter.contracts import ContractVersionError
from paperhunter.contracts.runs import (
    CallRecord,
    CallTokens,
    CheckpointKey,
    Coverage,
    RunCalls,
    RunCheckpoint,
    RunGit,
    RunManifest,
    RunModelEntry,
    RunStart,
)
from paperhunter.utils import call_log
from tests.contracts_support import FIXTURES_ROOT, assert_fixture_roundtrip

try:
    from eval.readers import calls as harness
except ModuleNotFoundError:
    harness = None  # è un programma a parte: non è in ogni copia della repo
with_harness = pytest.mark.skipif(harness is None, reason="ci vuole l'harness di valutazione")

RUNS_FIXTURES = FIXTURES_ROOT / "runs"

SLUG = "acme/flash-1"
DROP = object()  # sentinella: toglie il campo


# ============================================================================
# Aiuti
# ============================================================================

def tok(prompt, completion, reasoning, cached) -> dict:
    return {"prompt": prompt, "completion": completion, "reasoning": reasoning, "cached": cached}


def call_row(**overrides) -> dict:
    """Una riga ``call/1`` valida; ``campo=DROP`` toglie il campo."""
    row = {"schema": "call/1", "ts": "2026-12-20T10:00:00Z", "run_id": "toy-run-001",
           "stage": "write", "role": "writer", "kind": "chat", "tier": "flash",
           "model_requested": SLUG, "model": SLUG, "provider": "prov-a",
           "tokens": tok(100, 10, 0, 0), "cost": 0.5, "finish_reason": "stop",
           "latency_ms": 1200.5, "attempts": 1}
    row.update(overrides)
    return {k: v for k, v in row.items() if v is not DROP}


def harness_accepts(line: str) -> bool:
    """Verdetto del lettore del harness su una riga (JSON, campi ripetuti, ``row_problems``)."""
    try:
        harness.parse_calls(line.encode("utf-8"), "file 1")
    except harness.CallsError:
        return False
    return True


def contract_accepts(line: str) -> bool:
    try:
        CallRecord.from_line(line)
    except ValueError:  # ValidationError, ContractVersionError e JSON non valido
        return False
    return True


def without_null_optionals(row: dict) -> dict:
    return {k: v for k, v in row.items()
            if not (k in CallRecord.OPTIONAL_FIELDS and v is None)}


def canonical(value) -> str:
    """Confronto per valore che distingue ``0`` da ``0.0`` (``0 == 0.0`` in Python)."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _response(*, model="acme/pro-1-20261201", provider="prov-a", cost=0.00125, prompt=1800,
              completion=210, reasoning=64, cached=0):
    usage = {"prompt_tokens": prompt, "completion_tokens": completion,
             "completion_tokens_details": {"reasoning_tokens": reasoning},
             "prompt_tokens_details": {"cached_tokens": cached}}
    if cost is not None:
        usage["cost"] = cost
    return SimpleNamespace(model=model, provider=provider, usage=SimpleNamespace(**usage))


@pytest.fixture
def log(tmp_path):
    entry = call_log.configure("corsa-di-prova-è", tmp_path / "calls.jsonl",
                               default_stage="write")
    yield entry
    call_log.deactivate()


# ============================================================================
# 1. Righe vere di record_call, byte per byte
# ============================================================================

def _six_calls(started: float) -> None:
    """I 6 casi: chat con costo, senza costo né provider, errore, continuazione, ripiego,
    embedding locale gratuito."""
    for given in (
            dict(response=_response(), finish_reason="stop"),
            dict(response=_response(cost=None, provider=None), finish_reason="length"),
            dict(response=None, error=TimeoutError("testo segreto"), attempts=3),
            dict(response=_response(cost=0.5), finish_reason="stop", continuation=True)):
        call_log.record_call(kind="chat", role="writer", model_requested="acme/pro-1",
                             started=started, **given)
    call_log.record_call(kind="chat", role="summarizer", model_requested=SLUG,
                         response=_response(model=SLUG, cost=0.25), finish_reason="stop",
                         started=started, fallback=True, attempts=2)
    call_log.record_call(kind="embedding", role="embedder", model_requested="BAAI/bge-m3",
                         response=SimpleNamespace(model="BAAI/bge-m3", provider="local"),
                         usage=SimpleNamespace(prompt_tokens=3000), started=started,
                         free_local=True)


def test_record_call_rows_round_trip_byte_for_byte(log):
    import time

    _six_calls(time.monotonic() - 1.5)
    text = log.path.read_text(encoding="utf-8")
    lines = text.split("\n")
    assert lines[-1] == "" and len(lines) == 7, "attese 6 righe terminate da a capo"
    lines = lines[:-1]
    for line in lines:
        assert CallRecord.from_line(line).to_line() == line
    # i 6 casi ci sono davvero (altrimenti il round-trip proverebbe meno di quanto dice)
    recs = [CallRecord.from_line(line) for line in lines]
    assert [r.cost is not None for r in recs] == [True, False, False, True, True, True]
    assert recs[1].provider is None and recs[2].error == "TimeoutError"
    assert recs[2].tokens.prompt is None and recs[2].attempts == 3
    assert [r.continuation for r in recs] == [None, None, None, True, None, None]
    assert [r.fallback for r in recs] == [None, None, None, None, True, None]
    assert recs[5].kind == "embedding" and recs[5].cost == 0.0
    assert isinstance(recs[5].cost, float) and recs[5].provider == "local"
    assert "è" in lines[0]  # Unicode letterale, come in CallLog.append
    if harness:  # le legge tutte
        assert len(harness.parse_calls(text.encode("utf-8"), "file 1")) == 6


def test_to_dict_omits_only_absent_optionals():
    rec = CallRecord.from_dict(call_row(call_id=None, continuation=False, error=None))
    d = rec.to_dict()
    assert "call_id" not in d and "error" not in d and "fallback" not in d
    assert d["continuation"] is False  # False non è assente
    # i null dei campi obbligatori restano
    rec = CallRecord.from_dict(call_row(tier=None, cost=None, model=None))
    d = rec.to_dict()
    assert d["tier"] is None and d["cost"] is None and d["model"] is None


def test_from_line_and_to_line_are_synonyms():
    line = json.dumps(call_row(call_id="c1"), sort_keys=True, ensure_ascii=False)
    assert CallRecord.from_line(line) == CallRecord.from_json(line)
    rec = CallRecord.from_line(line)
    assert rec.to_line() == rec.to_json() == line


def test_call_record_is_frozen():
    rec = CallRecord.from_dict(call_row())
    with pytest.raises(ValueError):
        rec.cost = 1.0  # type: ignore[misc]
    with pytest.raises(ValueError):
        rec.tokens.prompt = 1  # type: ignore[misc]


# ============================================================================
# 2. Righe scritte a mano: stesso valore (null ≡ assente)
# ============================================================================

def test_handwritten_rows_keep_their_value():
    text = (RUNS_FIXTURES / "call1_rows.jsonl").read_text(encoding="utf-8")
    lines = [line for line in text.split("\n") if line]
    assert len(lines) == 6
    for line in lines:
        original = json.loads(line)
        back = json.loads(CallRecord.from_line(line).to_line())
        assert canonical(back) == canonical(without_null_optionals(original))
    rows = [json.loads(line) for line in lines]
    # copertura dichiarata: call_id presente, null esplicito, cost intero 0, tier testuale,
    # Unicode, righe non canoniche (chiavi non ordinate, separatori compatti)
    assert any(isinstance(r.get("call_id"), str) for r in rows)
    assert any("call_id" in r and r["call_id"] is None for r in rows)
    assert any(type(r["cost"]) is int and r["cost"] == 0 for r in rows)
    assert any(isinstance(r["tier"], str) for r in rows)
    assert any(not line.isascii() for line in lines)
    assert any(CallRecord.from_line(line).to_line() != line for line in lines)
    zero = next(CallRecord.from_line(line) for line in lines if '"cost": 0,' in line)
    assert type(zero.cost) is int and '"cost": 0,' in zero.to_line()


@with_harness
def test_the_harness_reads_the_handwritten_rows():
    text = (RUNS_FIXTURES / "call1_rows.jsonl").read_text(encoding="utf-8")
    text += (RUNS_FIXTURES / "call-1.json").read_text(encoding="utf-8")
    lines = [line for line in text.split("\n") if line]
    assert len(lines) == 7 and all(map(harness_accepts, lines))


# ============================================================================
# 3. Batteria di accordo col harness
# ============================================================================

def _battery() -> list[str]:
    rows: list = [call_row(), call_row(call_id="c1", continuation=False, fallback=True,
                                       error="http_429")]
    rows += [call_row(**{name: DROP}) for name in call_row()]
    values = {
        "schema": ["call/2", None, "call/1 "],
        "ts": ["2026-12-20T10:00:00Z", "2026-12-20t10:00:00z",
               "2026-12-20T10:00:00.123456+01:00", "2026-12-20T10:00:00.1234567-05:30",
               "2026-12-20T10:00:00+23:59", "9999-12-31T23:59:59Z",
               "2026-12-20T10:00:00", "2026-12-20T10:00Z", "2026-12-20 10:00:00Z",
               "20261220T100000Z", "2026-12-20T10:00:00+0100", "", 7,
               "2026-02-30T10:00:00Z", "2024-02-29T10:00:00Z", "2026-12-20T24:00:00Z",
               "2026-12-20T10:00:60Z", "2026-12-20T10:00:00+01:60", "2026-12-20T10:00:00+24:00",
               "0000-01-01T00:00:00Z", "2026-12-20T10:00:00Z\n", "２026-12-20T10:00:00Z"],
        "run_id": ["", None, 3, " ", "corsa ü → β", "a/b", ".x"],
        "stage": ["write_2", "Write", "1write", "write-x", "", "write\n", "scrittùra", None],
        "role": ["critic", "Critic", "", ["writer"]],
        "kind": ["embedding", "completion", None, "Chat"],
        "tier": [None, "", 3, " ", "piano β"],
        "model_requested": ["", None, "acme/x@v1+2:3", "-acme", "a" * 128, "a" * 129,
                            "modèl", "a b"],
        "model": [None, "", 3, "provider/model.v2"],
        "provider": [None, "", "prov a"],
        "finish_reason": [None, "length", "", 0],
        "cost": [None, 0, 3, 0.0, -0.0, 1e308, -1, -1e-9, True, "1", 2 ** 70, 10 ** 400],
        "latency_ms": [0, 1.5, -0.1, None, False, "1", 10 ** 400],
        "attempts": [1, 5, 10 ** 25, 0, -1, True, None, 1.0, "1"],
        "call_id": ["", 3, None, "c-ü"],
        "continuation": ["yes", 1, None, True],
        "fallback": [None, 0, False],
        "error": ["RateLimitError", "a b", "", "x" * 64, "x" * 65, None, "http:429.x-y",
                  "Errore!"],
        "tokens": [tok(0, None, None, None), tok(None, 1, 1, 1), tok(-1, 0, 0, 0),
                   tok(1, -1, 0, 0), tok(1, 0, True, 0), tok(1, 0, 0, "2"),
                   tok(3.0, 0, 0, 0), tok(10 ** 30, 0, 0, 0),
                   {"prompt": 1, "completion": 0, "reasoning": 0},
                   {**tok(1, 0, 0, 0), "extra": 0}, [1], None],
    }
    rows += [call_row(**{name: v}) for name, vs in values.items() for v in vs]
    rows += [call_row(prompt_text="x"), call_row(schema_version="call/1"), [], "row", None, 3]
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    base = json.dumps(call_row())
    lines += [
        base[:-1] + ', "cost": 0.5}',  # campo ripetuto al primo livello
        base.replace('"tokens": {', '"tokens": {"prompt": 1, '),  # campo ripetuto annidato
        base.replace('"cost": 0.5', '"cost": NaN'),
        base.replace('"cost": 0.5', '"cost": Infinity'),
        base.replace('"latency_ms": 1200.5', '"latency_ms": 1e400'),
        base[:-1],  # JSON troncato
        "{}",
        '"' + "x" * 10 + '"',
        json.dumps(call_row(), separators=(",", ":")),  # forma compatta: valida
    ]
    return lines


def test_how_many_rows_of_the_batteries_are_accepted():
    assert sum(map(contract_accepts, _battery())) == 52
    assert sum(contract_accepts_bytes(raw) for _, raw in _byte_battery()) == 53


@with_harness
def test_battery_agrees_with_the_harness():
    lines = _battery()
    verdicts = [(harness_accepts(line), contract_accepts(line)) for line in lines]
    disagreements = [(i, lines[i]) for i, (h, c) in enumerate(verdicts) if h != c]
    assert disagreements == [] and set(call_row()) == set(harness.REQUIRED_FIELDS)
    valid = sum(h for h, _ in verdicts)
    assert valid >= 20 and len(verdicts) - valid >= 50, (valid, len(verdicts) - valid)


def harness_accepts_bytes(raw: bytes) -> bool:
    """Verdetto del lettore del harness sui byte di un file di una riga (decodifica compresa)."""
    try:
        harness.parse_calls(raw, "file 1")
    except harness.CallsError:
        return False
    return True


def contract_accepts_bytes(raw: bytes) -> bool:
    try:
        CallRecord.from_line(raw)
    except ValueError:  # anche UnicodeDecodeError e annidamento troppo profondo
        return False
    return True


def _byte_battery() -> list[tuple[str, bytes]]:
    """La batteria in UTF-8 più i casi che stanno solo nei byte: codifica e profondità."""
    out = [(f"utf8-{i}", line.encode("utf-8")) for i, line in enumerate(_battery())]
    base = json.dumps(call_row(), ensure_ascii=False)
    accented = json.dumps(call_row(run_id="corsa ü → β"), ensure_ascii=False)
    deep = "[" * 100_000 + "]" * 100_000
    out += [
        ("utf8-accenti", accented.encode("utf-8")),  # valida
        ("bom-utf8", b"\xef\xbb\xbf" + base.encode("utf-8")),
        ("bom-utf8-accenti", b"\xef\xbb\xbf" + accented.encode("utf-8")),
        ("utf16", base.encode("utf-16")),  # con BOM
        ("utf16-le", base.encode("utf-16-le")),
        ("utf16-be", accented.encode("utf-16-be")),
        ("utf32", base.encode("utf-32")),
        ("latin1", json.dumps(call_row(run_id="corsa ü"), ensure_ascii=False).encode("latin-1")),
        ("surrogato-codificato",  # surrogato isolato scritto come byte (non UTF-8 valido)
         base.replace("toy-run-001", "x\ud800").encode("utf-8", "surrogatepass")),
        ("byte-non-utf8", base.replace("toy-run-001", "x").encode("utf-8").replace(
            b'"x"', b'"x\xff"')),
        ("annidato-profondo-cost", base.replace('"cost": 0.5', f'"cost": {deep}')
         .encode("utf-8")),
        ("annidato-profondo-tokens", base.replace('"tokens": {', '"tokens": {"x": ' + deep
                                                  + ', ').encode("utf-8")),
    ]
    return out


@with_harness
def test_byte_battery_agrees_with_the_harness():
    cases = _byte_battery()
    verdicts = {name: (harness_accepts_bytes(raw), contract_accepts_bytes(raw))
                for name, raw in cases}
    disagreements = sorted(name for name, (h, c) in verdicts.items() if h != c)
    assert disagreements == []
    # i casi solo-byte sono tutti rifiutati, tranne il testo UTF-8 senza BOM
    extra = {name: h for name, (h, _) in verdicts.items()
             if not name.startswith("utf8-") or name == "utf8-accenti"}
    assert len(extra) == 12
    assert extra == {name: name == "utf8-accenti" for name in extra}


def test_lone_surrogate_escape_is_the_declared_disagreement(log):
    """Unico disaccordo dichiarato col harness: un surrogato isolato scritto come escape
    (``"\\ud800"``) è JSON valido e il harness accetta la riga; ``CallRecord`` la rifiuta
    (pydantic non accetta stringhe con surrogati isolati). ``call_log`` non può scriverla: la
    riga va scritta in UTF-8 con Unicode letterale e la scrittura fallisce."""
    line = json.dumps(call_row(run_id="x\ud800"))  # ensure_ascii: l'escape \ud800
    assert "\\ud800" in line
    assert not contract_accepts(line) and (harness is None or harness_accepts(line))
    with pytest.raises(UnicodeEncodeError):
        log.append(call_row(run_id="x\ud800"))
    assert not log.path.exists() or log.path.read_bytes() == b""


def test_valid_battery_rows_keep_their_value():
    # ogni riga accettata torna con lo stesso valore (null ≡ assente)
    for line in _battery():
        if contract_accepts(line):
            back = json.loads(CallRecord.from_line(line).to_line())
            assert canonical(back) == canonical(without_null_optionals(json.loads(line)))


# ============================================================================
# 4. Forma uguale allo schema del harness
# ============================================================================

def _load(name: str) -> dict:
    return json.loads(Path(harness.CALL_SCHEMA_PATH).with_name(name).read_text(encoding="utf-8"))


def _resolve(schema: dict, node: dict) -> dict:
    """Segue un ``$ref`` locale (anche dentro un ``anyOf`` con null)."""
    if "$ref" in node:
        return schema["$defs"][node["$ref"].rsplit("/", 1)[-1]]
    for alt in node.get("anyOf", []):
        if "$ref" in alt:
            return schema["$defs"][alt["$ref"].rsplit("/", 1)[-1]]
    return node


def _shape(node: dict) -> tuple:
    return (set(node.get("required", [])), set(node["properties"]),
            node.get("additionalProperties"))


@with_harness
def test_call_record_fields_match_call_1_schema():
    ref = _load("call-1.schema.json")
    ours = CallRecord.model_json_schema(by_alias=True, mode="validation")
    assert _shape(ours) == _shape(ref)
    assert set(ours["required"]) == set(harness.REQUIRED_FIELDS)
    assert set(ours["properties"]) - set(ours["required"]) == set(harness.OPTIONAL_FIELDS)
    assert set(CallRecord.OPTIONAL_FIELDS) == set(harness.OPTIONAL_FIELDS)
    tokens = _resolve(ours, ours["properties"]["tokens"])
    assert _shape(tokens) == _shape(ref["properties"]["tokens"])
    assert set(tokens["properties"]) == set(harness.TOKEN_FIELDS)


def test_call_fixture_round_trips_byte_for_byte_and_is_complete():
    path = RUNS_FIXTURES / "call-1.json"
    assert_fixture_roundtrip(path, CallRecord)
    rec = CallRecord.from_json(path.read_text(encoding="utf-8"))
    assert all(getattr(rec, name) is not None for name in CallRecord.OPTIONAL_FIELDS)


# ============================================================================
# 5. Validatori del tema: un caso positivo e uno negativo ciascuno
# ============================================================================

def test_version_key_is_checked():
    with pytest.raises(ContractVersionError):
        CallRecord.from_dict(call_row(schema="call/2"))
    with pytest.raises(ContractVersionError):
        CallRecord.from_dict(call_row(schema=DROP))


@pytest.mark.parametrize("ts,ok", [
    ("2026-12-20T10:00:00+23:59", True), ("2024-02-29T00:00:00Z", True),
    ("2026-02-30T10:00:00Z", False), ("2026-12-20T10:00:00+01:60", False),
    ("2026-12-20T10:00:00+24:00", False), ("2026-12-20T10:00:00", False),
])
def test_instant_check(ts, ok):
    line = json.dumps(call_row(ts=ts))
    assert contract_accepts(line) is ok
    assert harness is None or harness_accepts(line) is ok


def test_number_check_int_stays_int_and_huge_int_is_rejected():
    rec = CallRecord.from_dict(call_row(cost=2 ** 70, latency_ms=3))
    assert type(rec.cost) is int and type(rec.latency_ms) is int
    assert '"latency_ms": 3,' in rec.to_line()
    with pytest.raises(ValueError):
        CallRecord.from_dict(call_row(cost=10 ** 400))


def test_the_tokens_of_a_call_are_all_there_even_if_null():
    assert CallTokens.from_dict(tok(None, None, None, None)).prompt is None
    with pytest.raises(ValueError):
        CallTokens.from_dict({"prompt": None, "completion": None, "reasoning": None})


# ============================================================================
# 6. run_manifest/1
# ============================================================================

def _run_manifest_dict() -> dict:
    return json.loads((RUNS_FIXTURES / "run_manifest-1.json").read_text(encoding="utf-8"))


def test_run_manifest_fixture_round_trips_and_covers_every_optional():
    text = (RUNS_FIXTURES / "run_manifest-1.json").read_bytes().decode("utf-8")
    assert text.endswith("}\n") and not text.endswith("\n\n")
    manifest = RunManifest.from_json(text)  # l'a capo finale del file è ammesso
    assert manifest.to_json() + "\n" == text
    assert manifest.parent_run_id and manifest.config_sha256
    assert {m.mismatch for m in manifest.models} == {True, False}
    assert {(m.role is not None, m.tier is not None) for m in manifest.models} == {
        (True, True), (False, True)}
    closed, open_ = manifest.starts
    assert closed.exit_code == 130 and closed.overrides and closed.inputs and closed.services
    assert open_.ended_at is None and open_.overrides is None and open_.git.commit is None
    assert "schéma.json" in text  # Unicode letterale


def test_run_manifest_version_is_checked():
    with pytest.raises(ContractVersionError):
        RunManifest.from_json((RUNS_FIXTURES / "call-1.json").read_bytes())
    data = _run_manifest_dict()
    data["schema"] = "run_manifest/2"
    with pytest.raises(ContractVersionError):
        RunManifest.from_dict(data)


def test_run_start_is_closed_or_open_never_half():
    start = _run_manifest_dict()["starts"][0]
    assert RunStart.from_dict(start).exit_code == 130
    assert RunStart.from_dict({**start, "ended_at": None, "exit_code": None}).exit_code is None
    for half in ({"ended_at": None}, {"exit_code": None}):
        with pytest.raises(ValueError):
            RunStart.from_dict({**start, **half})
    for bad in ({"exit_code": 1.0}, {"command": []}, {"version": ""}, {"at": "2026-12-18"},
                {"overrides": {"Agents.x": 1}}, {"overrides": {"agents..x": 1}},
                {"inputs": {"outline": "f" * 63}}, {"inputs": {"Outline": "f" * 64}},
                {"services": {"grobid": "0.8.2 (build)"}}, {"services": {"grobid": ""}},
                {"extra": 1}):
        with pytest.raises(ValueError):
            RunStart.from_dict({**start, **bad})


def test_run_calls_without_cost_within_rows():
    assert RunCalls.from_dict({"rows": 2, "without_cost": 2}).without_cost == 2
    for bad in ({"rows": 1, "without_cost": 2}, {"rows": -1, "without_cost": 0},
                {"rows": 1.0, "without_cost": 0}):
        with pytest.raises(ValueError):
            RunCalls.from_dict(bad)


def test_run_model_entry_role_or_tier_and_consistent_mismatch():
    ok = {"requested": SLUG, "effective": SLUG + "-x", "provider": "prov-a", "mismatch": True}
    assert RunModelEntry.from_dict({**ok, "tier": "flash"}).to_dict() == {**ok, "tier": "flash"}
    assert RunModelEntry.from_dict({**ok, "role": "writer", "effective": SLUG,
                                    "mismatch": False}).mismatch is False
    for bad in (ok, {**ok, "role": "writer", "mismatch": False},
                {**ok, "role": "writer", "effective": SLUG}, {**ok, "role": "Writer"},
                {**ok, "role": "writer", "mismatch": 1}):
        with pytest.raises(ValueError):
            RunModelEntry.from_dict(bad)


def test_run_git_commit_is_full_or_null():
    assert RunGit.from_dict({"commit": None, "dirty": None}).commit is None
    assert RunGit.from_dict({"commit": "c" * 64, "dirty": False}).dirty is False
    for bad in ({"commit": "", "dirty": False}, {"commit": "abc1234", "dirty": False},
                {"commit": "a" * 40, "dirty": "false"}, {"commit": "a" * 40}):
        with pytest.raises(ValueError):
            RunGit.from_dict(bad)


def test_run_manifest_top_level_values():
    for name, value in (("run_id", "x/y"), ("run_id", ".x"), ("run_id", "x" * 65),
                        ("parent_run_id", ""), ("settings_sha256", None),
                        ("config_sha256", "F" * 64), ("env_var_names", ["lower"]),
                        ("cost", -1), ("cost", None), ("starts", []), ("models", None),
                        ("timezone", "")):
        data = _run_manifest_dict()
        data[name] = value
        with pytest.raises(ValueError):
            RunManifest.from_dict(data)
    data = _run_manifest_dict()
    data.update(parent_run_id=None, config_sha256=None, env_var_names=[], models=[], cost=0)
    assert RunManifest.from_dict(data).config_sha256 is None


# ============================================================================
# 7. checkpoint/1
# ============================================================================

def _checkpoint_dict() -> dict:
    return json.loads((RUNS_FIXTURES / "checkpoint-1.json").read_text(encoding="utf-8"))


def test_checkpoint_fixture_round_trips_and_keeps_the_order_of_data():
    path = RUNS_FIXTURES / "checkpoint-1.json"
    assert_fixture_roundtrip(path, RunCheckpoint)
    cp = RunCheckpoint.from_json(path.read_bytes())
    assert cp.kind == "pipeline" and cp.unit == "verify" and cp.seq == 3
    # le sezioni restano nell'ordine dello stato (non ordinate per chiave)
    assert list(cp.data["sections"]) == ["prompt_injection", "introduction"]
    sections = cp.to_json().split('"sections": ', 1)[1]
    assert sections.index('"prompt_injection"') < sections.index('"introduction"')
    assert cp.key.index_sha256 and cp.key.models["provider"] == "deepseek"
    assert "è voluto" in path.read_text(encoding="utf-8")  # Unicode letterale


def test_checkpoint_version_is_checked():
    with pytest.raises(ContractVersionError):
        RunCheckpoint.from_json((RUNS_FIXTURES / "run_manifest-1.json").read_bytes())
    data = _checkpoint_dict()
    data["schema"] = "checkpoint/2"
    with pytest.raises(ContractVersionError):
        RunCheckpoint.from_dict(data)


def test_checkpoint_unit_and_phase_follow_the_kind():
    section = {**_checkpoint_dict(), "kind": "section", "unit": "Prompt Injection/1",
               "phase": None, "data": {"text": "t"}}
    assert RunCheckpoint.from_dict(section).unit == "Prompt Injection/1"
    with pytest.raises(ValueError):
        RunCheckpoint.from_dict({**section, "phase": "writing"})  # una sezione non ha fase
    for unit in ("Verify", "../plan", "plan.json", ""):
        with pytest.raises(ValueError):
            RunCheckpoint.from_dict({**_checkpoint_dict(), "unit": unit})
    assert RunCheckpoint.from_dict({**_checkpoint_dict(), "phase": None}).phase is None


def test_checkpoint_top_level_and_key_values():
    for name, value in (("seq", 0), ("seq", 1.0), ("seq", True), ("run_id", "../x"),
                        ("kind", "writer"), ("saved_at", "2026-12-19"), ("data", []),
                        ("data", None), ("phase", "FAILED"), ("extra", 1)):
        data = _checkpoint_dict()
        data[name] = value
        with pytest.raises(ValueError):
            RunCheckpoint.from_dict(data)
    key = _checkpoint_dict()["key"]
    assert CheckpointKey.from_dict({**key, "index_sha256": None}).index_sha256 is None
    for bad in ({"plan_sha256": "F" * 64}, {"index_sha256": ""}, {"models": {"Writer": "x"}},
                {"models": {"writer": 1}}, {"extra": 1}):
        with pytest.raises(ValueError):
            CheckpointKey.from_dict({**key, **bad})
    text = (RUNS_FIXTURES / "checkpoint-1.json").read_text(encoding="utf-8")
    with pytest.raises(ValueError):  # NaN non è JSON valido per i contratti
        RunCheckpoint.from_json(text.replace("0.875", "NaN"))


# ============================================================================
# 9. coverage/1
# ============================================================================

def _coverage_dict(**overrides) -> dict:
    return {**json.loads((RUNS_FIXTURES / "coverage-1.json").read_text(encoding="utf-8")),
            **overrides}


def test_coverage_fixture_round_trips():
    path = RUNS_FIXTURES / "coverage-1.json"
    assert_fixture_roundtrip(path, Coverage)
    coverage = Coverage.from_json(path.read_bytes())
    assert coverage.documents == 5 and coverage.by_status["excluded"] == 3
    assert coverage.by_stage["bibtex"].partial == 2 and coverage.failures[1].path is None
    with pytest.raises(ContractVersionError):
        Coverage.from_dict(_coverage_dict(schema="coverage/2"))


def test_coverage_counts_must_agree():
    good = _coverage_dict()
    without = {k: v for k, v in good["by_status"].items() if k != "excluded"}
    stage = good["by_stage"]["grobid"]
    first, second = good["failures"]
    for bad in ({"documents": 8}, {"by_status": without}, {"failures": [first]},
                {"by_status": {**good["by_status"], "altro": 0}},
                {"by_stage": {"grobid": {**stage, "ok": 4}}}, {"documents": 5.0},
                {"by_stage": {"grobid": {**stage, "skipped": 2}}},
                {"failures": [first, {**second, "status": "done"}]},
                {"failures": [first, {**second, "doc_id": "9f"}]},
                {"failures": [first, {**second, "reason": ""}]}, {"extra": 1}):
        with pytest.raises(ValueError):
            Coverage.from_dict(_coverage_dict(**bad))
