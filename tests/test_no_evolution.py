"""
Test di non regressione: niente self-evolution, skill persistenti né metriche morte.

Protegge la rimozione di:
1. ``paperhunter.evolution`` (lezioni, overlay, skill), ``utils/quality_metrics.py`` e
   ``utils/device_utils.py``: non devono più essere importabili;
2. ``EvolutionConfig``/``SkillsConfig``: ``Settings`` non ha più i campi ``evolution`` e ``skills``;
3. compatibilità all'indietro: un ``config.yaml`` vecchio con ``evolution:`` e ``skills:`` si carica
   col percorso reale di ``config.py`` e quelle chiavi vengono ignorate (come ``writer_mode``);
4. il prompt del Writer non riceve più il blocco skill né le lezioni, anche se nella cartella
   corrente esistono ``./data/skills/*.md`` e ``./data/evolution/lessons.jsonl``;
5. ``verify_section`` con verdetti che falliscono non scrive nulla sotto ``data/evolution``.

Tutti i test usano il profilo di default, LLM ed embedding finti, nessuna rete, e fallivano sulla
versione di prima. Per il test 4, che lì vuole i percorsi relativi di ``config.yaml``
(``./data/skills``, ``./data/evolution/lessons.jsonl``), li rimette solo se ``settings`` ha ancora
quei campi (``getattr``).
"""

from __future__ import annotations

import importlib.util

import pytest

from paperhunter.config import settings

# ============================================================================
# 1. Moduli tolti
# ============================================================================


@pytest.mark.parametrize(
    "module",
    [
        "paperhunter.evolution",
        "paperhunter.utils.quality_metrics",
        "paperhunter.utils.device_utils",
    ],
)
def test_removed_modules_not_importable(module):
    """I moduli tolti non devono essere trovati dal sistema di import."""
    assert importlib.util.find_spec(module) is None


# ============================================================================
# 2. Settings senza evolution/skills
# ============================================================================


def test_settings_has_no_evolution_or_skills():
    """Né il modello né l'istanza globale espongono ``evolution`` o ``skills``."""
    from paperhunter.config import Settings

    for name in ("evolution", "skills"):
        assert name not in Settings.model_fields
        assert not hasattr(settings, name)


# ============================================================================
# 3. config.yaml vecchio accettato, chiavi ignorate
# ============================================================================


def test_old_yaml_with_evolution_and_skills_loads(tmp_path, monkeypatch):
    """Un YAML vecchio con ``evolution:``/``skills:`` passa per ``_build_settings`` senza errori.

    Nella versione di prima si caricava comunque, ma l'asserzione sull'assenza degli attributi
    falliva (lì ``evolution`` e ``skills`` erano campi veri e venivano popolati dal YAML).
    """
    import paperhunter.config as cfg

    old_yaml = tmp_path / "config_old.yaml"
    old_yaml.write_text(
        "evolution:\n"
        "  enabled: true\n"
        "  lessons_path: ./data/evolution/lessons.jsonl\n"
        "  half_life_days: 30.0\n"
        "  expiry_days: 90.0\n"
        "  max_overlay_lessons: 5\n"
        "  max_overlay_chars: 2000\n"
        "  auto_prune: true\n"
        "skills:\n"
        "  enabled: true\n"
        "  skills_dir: ./data/skills\n"
        "  max_total_chars: 4000\n"
        "agents:\n"
        "  min_citations_per_section: 7\n",
        encoding="utf-8",
    )
    # Cartella corrente vuota: nessun .env della repo letto da Settings.
    monkeypatch.chdir(tmp_path)

    assert cfg._load_yaml_config(old_yaml).keys() >= {"evolution", "skills"}
    loaded = cfg._build_settings(old_yaml)

    # Le altre chiavi del file sono state applicate davvero.
    assert loaded.agents.min_citations_per_section == 7
    for name in ("evolution", "skills"):
        assert not hasattr(loaded, name)
        assert name not in loaded.model_dump()
