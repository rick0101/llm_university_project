"""I messaggi a video: il testo dei paper e le chiavi non sono comandi di Rich."""

import io
import logging

import pytest
from rich.console import Console

import paperhunter.config as cfg
from paperhunter import main
from paperhunter.utils import logging_setup

SAID = "chiave [smith2023attack], testo [/INST] e [red]"


@pytest.fixture
def screen(monkeypatch):
    """Il logging non ancora configurato, e la console in memoria; poi tutto com'era."""
    out = io.StringIO()
    monkeypatch.setattr(logging_setup, "console", Console(file=out, width=200))
    monkeypatch.setattr(logging_setup, "_initialized", False)
    root = logging.getLogger()
    level, handlers = root.level, root.handlers
    yield out
    for handler in root.handlers:
        if handler not in handlers:
            handler.close()
    root.setLevel(level)
    root.handlers = handlers


def test_text_in_brackets_is_shown_as_it_is(screen):
    logging_setup.get_logger("prova").warning(SAID)
    for show in (logging_setup.print_success, logging_setup.print_error,
                 logging_setup.print_warning):
        show(SAID)
    logging_setup.print_panel(SAID, SAID)
    logging_setup.print_table(SAID, {SAID: SAID})
    logging_setup.print_table("lista", [{SAID: SAID, "due": 2}])
    assert screen.getvalue().count(SAID) == 11


def test_logging_follows_the_config(screen, monkeypatch, tmp_path):
    path = tmp_path / "logs" / "a.log"
    monkeypatch.setattr(cfg.settings.logging, "log_file", str(path))
    monkeypatch.setattr(cfg.settings.logging, "level", "WARNING")
    logger = logging_setup.get_logger("prova")
    logger.info("taciuto")
    logger.warning(SAID)
    logging_setup.setup_logging("DEBUG")  # una volta sola
    assert "taciuto" not in path.read_text() and SAID in path.read_text()
    assert logging.getLogger().level == logging.WARNING


def test_the_prompts_do_not_go_in_the_log(screen):
    logging_setup.setup_logging("DEBUG")
    logging.getLogger("openai._base_client").debug("Request options: %s", "un prompt")
    assert "un prompt" not in screen.getvalue()


def test_a_log_file_that_cannot_be_written_is_a_warning(screen, monkeypatch, tmp_path):
    (tmp_path / "logs").write_text("un file, non una cartella")
    monkeypatch.setattr(cfg.settings.logging, "log_file", str(tmp_path / "logs" / "a.log"))
    logging_setup.setup_logging("DEBUG")
    assert "Nessun file di log" in screen.getvalue()


@pytest.mark.parametrize("options, level", [([], "WARNING"), (["--verbose"], "DEBUG")])
def test_verbose_shows_everything(screen, monkeypatch, options, level):
    monkeypatch.setattr(cfg.settings.logging, "level", "WARNING")
    monkeypatch.setattr(main, "cmd_stats", lambda args: 0)
    monkeypatch.setattr("sys.argv", ["paperhunter", *options, "stats"])
    with pytest.raises(SystemExit):
        main.run()
    assert logging.getLogger().level == getattr(logging, level)


@pytest.mark.parametrize("bars", [True, False])
def test_progress_bar_gives_every_element(screen, monkeypatch, bars):
    monkeypatch.setattr(cfg.settings.logging, "show_progress_bars", bars)
    assert list(logging_setup.progress_bar(iter("abc"), "Prova", total=3)) == ["a", "b", "c"]
    assert ("Prova" in screen.getvalue()) == bars


def test_an_unexpected_error_always_shows_where_it_was_born(monkeypatch, caplog):
    """Un errore senza tipo è un difetto del codice: il traceback c'è anche senza ``--verbose``."""
    def broken(args):
        raise ZeroDivisionError("nato qui")

    monkeypatch.setattr(main, "cmd_stats", broken)
    monkeypatch.setattr("sys.argv", ["paperhunter", "stats"])
    with pytest.raises(SystemExit) as done:
        main.run()
    assert done.value.code == 1
    (record,) = [one for one in caplog.records if one.exc_info]
    assert record.getMessage() == "Errore fatale: ZeroDivisionError: nato qui"
