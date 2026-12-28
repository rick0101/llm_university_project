"""Quanto costerà un survey, detto prima di scriverlo: per ruolo, coi modelli di adesso."""

from __future__ import annotations

from pathlib import Path

import pytest

from paperhunter import config as cfg, main
from paperhunter.agents import forecast
from paperhunter.agents.state import SectionOutline
from paperhunter.errors import ConfigError
from tests import price_fakes
from tests.test_write_outline import _run_cli

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "outline.json"


@pytest.fixture
def models(monkeypatch):
    """Un modello per ruolo, tutti allo stesso prezzo salvo uno."""
    monkeypatch.setattr(cfg.settings.openrouter, "chat_model", "a/plain")
    monkeypatch.setattr(cfg.settings.openrouter, "role_models",
                        {"lead_writer": "b/dear", "judge": "a/plain"})
    dear = {"prompt": "0.00003", "completion": "0.00012", "request": "0"}
    price_fakes.install(monkeypatch, {"a/plain": price_fakes.CHAT_PRICE, "b/dear": dear},
                        {cfg.settings.embedding.model: price_fakes.EMBED_PRICE})


def body(papers: int = 9, words: int = 640, **changed) -> SectionOutline:
    return SectionOutline(**{"key": "s1_1", "title": "T", "target_length_words": words,
                             "papers": [f"doi:{n}" for n in range(papers)], **changed})


def costs(*units: SectionOutline) -> dict[str, float]:
    return {use.role: use.cost for use in forecast.of(units)}


def test_a_section_that_compares_papers(models):
    found = forecast.of([body()])
    assert {use.role for use in found} == {"planner", "writer", "reviser", "critic", "judge"}
    assert all(use.model == "a/plain" and use.read and use.written for use in found)
    assert [use.cost for use in found] == sorted((use.cost for use in found), reverse=True)
    once, longer, wider = costs(body()), costs(body(words=1280)), costs(body(papers=18))
    assert longer["writer"] == pytest.approx(2 * once["writer"], rel=0.01)
    assert longer["planner"] == once["planner"] < wider["planner"]
    assert once["judge"] < min(longer["judge"], wider["judge"])
    twice = costs(body(), body(key="s1_2"))
    assert twice == pytest.approx({role: 2 * cost for role, cost in once.items()}, rel=0.01)


def test_the_other_sections(models, monkeypatch):
    assert forecast.of([body(papers=0, section_type="part"), body(papers=0)]) == []
    few = costs(body(papers=2))
    assert "planner" not in few and few["writer"] > 0
    whole = costs(body(papers=0, section_type="introduction"))
    assert "writer" not in whole and whole["lead_writer"] == max(whole.values())
    more = [body(papers=90), body(papers=0, section_type="introduction")]
    assert costs(*more)["lead_writer"] > 2 * whole["lead_writer"]  # legge le schede di tutti
    # Senza un modello per loro le scrivono gli altri; sfide e conclusione, per punti.
    monkeypatch.delitem(cfg.settings.openrouter.role_models, "lead_writer")
    drafted = {kind: costs(body(papers=0, section_type=kind)) for kind in (
        "introduction", "discussion", "abstract")}
    assert ["planner" in one for one in drafted.values()] == [False, True, False]
    assert all(one["writer"] > 0 for one in drafted.values())
    # Di un survey che si riusa si scrive solo l'introduzione, ma lei legge tutto lo stesso.
    last = body(papers=0, section_type="introduction")
    reused = {use.role: use.cost for use in forecast.of([last], [body(papers=90), last])}
    assert reused["writer"] > costs(last)["writer"]
    # Un terzo giudice costa come il secondo, allo stesso prezzo.
    monkeypatch.setitem(cfg.settings.openrouter.role_models, "council", "a/plain")
    three = costs(body())
    assert three["council"] == three["judge"] > 0


def test_the_words_that_will_come(monkeypatch, capsys):
    short, long = body(words=300), body(words=640)
    assert forecast.words([short]) == (300, 450, 150)  # due capoversi e la chiusura
    assert forecast.words([long]) == (640, 750, 0)
    # Le altre vengono come si chiedono, e di una parte c'è solo il titolo.
    assert forecast.words([body(papers=3), body(papers=0, section_type="part"), body(
        papers=0, words=700, section_type="introduction")]) == (1340, 1340, 0)
    main._say_forecast([short, long])
    assert "circa 1200 parole su 18 paper, e le tabelle\n  (ne chiedi 940, " in (
        capsys.readouterr().out)
    for sections in ([body(papers=2)], [body(words=900)] * 5):  # non è il minimo ad allungarle
        main._say_forecast(sections)
        assert "ne chiedi" not in capsys.readouterr().out


def test_a_model_without_a_price(models, monkeypatch):
    monkeypatch.setattr(cfg.settings.openrouter, "chat_model", "c/unknown")
    with pytest.raises(ConfigError, match="c/unknown"):
        forecast.of([body()])


@pytest.mark.parametrize("budget, said, enough", [
    ((), "(budget.commands.write)", True), (("--budget-eur", "none"), "nessuno", True),
    (("--budget-eur", "0.01"), "0.01 € (--budget-eur)", False)])
def test_a_dry_run_says_it_and_does_nothing(models, monkeypatch, capsys, caplog, fake_llm, budget,
                                            said, enough):
    monkeypatch.setitem(cfg.settings.budget.commands, "write", 50.0)
    assert _run_cli(monkeypatch, "write", "--dry-run", "--outline", str(FIXTURE), *budget) == 0
    out = capsys.readouterr().out
    assert "Da scrivere: circa " in out and "Costo stimato coi modelli di adesso: fra " in out
    assert "  lead_writer  b/dear " in out
    assert f"Tetto di spesa: {'50.00 € ' * (not budget)}{said}\n" in out
    assert ("Il tetto può non bastare" in caplog.text) is not enough
    assert not fake_llm.calls


def test_a_dry_run_does_not_resume(models, monkeypatch):
    assert _run_cli(monkeypatch, "write", "--dry-run", "--resume", "r") == 2


def test_without_the_price_list_it_is_not_known(monkeypatch, capsys, caplog):
    assert _run_cli(monkeypatch, "write", "--dry-run", "--outline", str(FIXTURE)) == 0
    assert "Costo stimato" not in capsys.readouterr().out and "Costo non stimato" in caplog.text
