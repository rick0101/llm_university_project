"""Regression test per DeepSeek thinking e gate citazionale dell'export."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import paperhunter
from paperhunter.config import CitabilityConfig, _build_settings
from paperhunter.postprocessing import latex_exporter
from paperhunter.postprocessing.latex_exporter import (
    CitationIntegrityError,
    validate_citation_integrity,
)
from paperhunter.llm.client import OpenRouterChat
from tests.fakes import streamed

PACKAGE = Path(paperhunter.__file__).parent


class _FakeUsage:
    def model_dump(self):
        return {"prompt_tokens": 10, "completion_tokens": 20}


class _FakeCompletions:
    def __init__(self):
        self.request = None

    def create(self, **kwargs):
        self.request = kwargs
        message = SimpleNamespace(content="verified response")
        choice = SimpleNamespace(message=message, finish_reason="stop")
        return streamed(SimpleNamespace(choices=[choice], usage=_FakeUsage()))


def test_openrouter_reasoning_max_without_temperature():
    """La richiesta deve usare esattamente il profilo qualità massimo richiesto."""
    llm = OpenRouterChat(
        api_key="test-key",
        model="deepseek/deepseek-v4.1-flash",
        thinking_enabled=True,
        reasoning_effort="max",
    )
    fake = _FakeCompletions()
    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=fake))

    response = llm.complete("Check this source")

    assert response.text == "verified response"
    assert fake.request["model"] == "deepseek/deepseek-v4.1-flash"
    assert "reasoning_effort" not in fake.request
    assert fake.request["extra_body"] == {
        "reasoning": {"effort": "max"},
        "provider": {"data_collection": "deny"},
        "usage": {"include": True},
    }
    assert "temperature" not in fake.request
    assert "top_p" not in fake.request


def test_google_llm_provider_is_rejected_by_environment(monkeypatch):
    """Un provider tolto (Google) fa fallire la config con l'indicazione di usare openrouter."""
    monkeypatch.setenv("LLM_PROVIDER", "google")
    with pytest.raises(ValueError, match="openrouter"):
        _build_settings()


def _write_verified_fixture(tmp_path):
    key = "Vaswani_2017_Attention_0123abcd"
    entry = (
        f"@inproceedings{{{key},\n"
        "  author = {Ashish Vaswani and Noam Shazeer},\n"
        "  title = {Attention is All you Need},\n"
        "  booktitle = {Advances in Neural Information Processing Systems 30},\n"
        "  year = {2017}\n"
        "}"
    )
    bib_path = tmp_path / "references_final.bib"
    bib_path.write_text(entry + "\n", encoding="utf-8")
    manifest = {
        key: {
            "dblp_key": "conf/nips/VaswaniSPUJGKP17",
            "dblp_url": "https://dblp.org/rec/conf/nips/VaswaniSPUJGKP17",
            "dblp_title": "Attention is All you Need",
            "title_similarity": 1.0,
            "bibtex_sha256": hashlib.sha256(entry.encode("utf-8")).hexdigest(),
            "verified": True,
        }
    }
    manifest_path = tmp_path / "references_dblp_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return key, entry, bib_path, manifest_path


def test_final_integrity_gate_accepts_only_matching_dblp_manifest(tmp_path):
    key, _, bib_path, _ = _write_verified_fixture(tmp_path)
    report = validate_citation_integrity(
        f"This result is established by [{key}].",
        bib_path,
        require_dblp=True,
    )
    assert report["passed"] is True
    assert report["cited_keys"] == [key]


def test_final_integrity_gate_blocks_bibtex_drift(tmp_path):
    key, entry, bib_path, _ = _write_verified_fixture(tmp_path)
    bib_path.write_text(
        entry.replace("year = {2017}", "year = {2018}") + "\n",
        encoding="utf-8",
    )

    with pytest.raises(CitationIntegrityError, match="diversa da quella verificata"):
        validate_citation_integrity(
            f"This result is established by [{key}].",
            bib_path,
            require_dblp=True,
        )


def test_final_integrity_gate_blocks_a_key_without_an_entry(tmp_path):
    key, _, bib_path, _ = _write_verified_fixture(tmp_path)
    with pytest.raises(CitationIntegrityError, match="senza entry BibTeX: Rossi_2024_X_abcdef"):
        validate_citation_integrity(f"Un risultato [{key}, Rossi_2024_X_abcdef].", bib_path)


@pytest.mark.parametrize("require_dblp", [False, True])
def test_final_integrity_gate_blocks_missing_manifest(tmp_path, monkeypatch, require_dblp):
    key, _, bib_path, manifest_path = _write_verified_fixture(tmp_path)
    manifest_path.unlink()
    # Evita che un manifest di una run reale funga da fallback per il fixture.
    monkeypatch.setattr(latex_exporter.settings.output, "base_dir", tmp_path)

    with pytest.raises(CitationIntegrityError,
                       match=f"manifest assente.*corpus release --out {tmp_path}"):
        validate_citation_integrity(
            f"This result is established by [{key}].",
            bib_path,
            require_dblp=require_dblp,
        )


RECORDS = {
    # v3.6: il record non dice la fonte, ed è DBLP.
    "v36": {"dblp_key": "conf/x/A17", "dblp_url": "https://dblp.org/rec/conf/x/A17"},
    "dblp": {"source": "dblp", "url": "https://dblp.org/rec/conf/x/A17",
             "dblp_key": "conf/x/A17", "dblp_url": "https://dblp.org/rec/conf/x/A17"},
    "crossref": {"source": "crossref", "url": "https://doi.org/10.1000/x.1", "dblp_key": None,
                 "dblp_url": None},
    "arxiv": {"source": "arxiv", "url": "https://arxiv.org/abs/2301.00001", "dblp_key": None,
              "dblp_url": None},
}


def _gate(tmp_path, record, **options):
    """Il gate su una citazione sola, col suo ``record`` nel manifest."""
    key, _, bib_path, manifest_path = _write_verified_fixture(tmp_path)
    sha = json.loads(manifest_path.read_text())[key]["bibtex_sha256"]
    manifest_path.write_text(json.dumps(
        {key: {"verified": True, "bibtex_sha256": sha, **record}} if record else {}))
    return validate_citation_integrity(f"Un risultato [{key}].", bib_path, **options)


@pytest.mark.parametrize("name", RECORDS)
def test_gate_accepts_every_verified_identity(tmp_path, name):
    assert _gate(tmp_path, RECORDS[name])["passed"] is True


@pytest.mark.parametrize("name", RECORDS)
def test_gate_can_be_restricted_to_dblp(tmp_path, name):
    if name in ("v36", "dblp"):
        assert _gate(tmp_path, RECORDS[name], require_dblp=True)["passed"] is True
    else:
        with pytest.raises(CitationIntegrityError, match="non è in DBLP"):
            _gate(tmp_path, RECORDS[name], require_dblp=True)


@pytest.mark.parametrize("name,change,problem", [
    ("v36", None, "record non verificato"),
    *((name, {"verified": False}, "record non verificato") for name in RECORDS),
    *((name, {"bibtex_sha256": "0" * 64}, "diversa da quella verificata") for name in RECORDS),
    ("v36", {"dblp_key": ""}, "URL DBLP canonici mancanti"),
    ("v36", {"dblp_url": "https://example.org/A17"}, "URL DBLP canonici mancanti"),
    ("dblp", {"dblp_key": None}, "URL DBLP canonici mancanti"),
    ("crossref", {"source": "openalex"}, "URL DBLP canonici mancanti"),  # fonte mai vista
    ("crossref", {"url": None}, "URL canonici mancanti"),
    ("crossref", {"url": "https://doi.org/"}, "URL canonici mancanti"),
    ("crossref", {"url": "https://example.org/?https://doi.org/10.1/x"}, "URL canonici mancanti"),
    ("arxiv", {"url": "https://doi.org/10.1000/x.1"}, "URL canonici mancanti"),
])
def test_gate_blocks(tmp_path, name, change, problem):
    with pytest.raises(CitationIntegrityError, match=problem) as blocked:
        _gate(tmp_path, change and {**RECORDS[name], **change})
    assert len(blocked.value.report["errors"]) == 1 and not blocked.value.report["passed"]


@pytest.mark.parametrize("require_dblp", [False, True])
def test_the_export_uses_the_configured_gate(tmp_path, monkeypatch, require_dblp):
    key, _, bib_path, manifest_path = _write_verified_fixture(tmp_path)
    record = json.loads(manifest_path.read_text())[key]
    manifest_path.write_text(json.dumps({key: {**record, **RECORDS["arxiv"]}}))
    monkeypatch.setattr(latex_exporter.settings.citability, "require_dblp", require_dblp)

    def export():
        latex_exporter.export_latex(f"# Titolo\n\nUn risultato [{key}].\n",
                                    tmp_path / "survey.tex", bib=bib_path, strict_citations=True)

    if require_dblp:
        with pytest.raises(CitationIntegrityError, match="non è in DBLP"):
            export()
    else:
        export()
    assert (tmp_path / "survey.tex").exists() is not require_dblp


def test_every_citability_setting_is_read():
    """Una chiave che nessuno legge promette un controllo che non c'è."""
    read = {node.attr for path in PACKAGE.rglob("*.py")
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute)
            and node.value.attr == "citability"}
    assert read == set(CitabilityConfig.model_fields)


def test_citability_of_the_config_files(monkeypatch, tmp_path):
    """Un config della v3.6 si carica con le chiavi tolte, e chiede DBLP come allora."""
    monkeypatch.delenv("CITABILITY", raising=False)
    old = tmp_path / "old.yaml"
    old.write_text("llm_provider: openrouter\ncitability:\n  require_dblp: true\n"
                   "  allow_s2_high_conf: false\n  minimum_title_similarity: 0.90\n")
    assert _build_settings(old).citability.model_dump() == {
        "require_dblp": True, "final_latex_fail_on_error": True}
    assert _build_settings(PACKAGE.parent / "config.yaml").citability == CitabilityConfig()
    assert CitabilityConfig().model_dump() == {
        "require_dblp": False, "final_latex_fail_on_error": True}
