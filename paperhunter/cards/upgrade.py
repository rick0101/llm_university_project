"""Le schede di prima nella forma di adesso, senza rifarle: sono pagate.

``card/1`` era fatta per la sicurezza dei modelli linguistici: attacchi e difese erano tipi di
contributo, e le condizioni di un lavoro erano un modello di minaccia. Una rassegna e una presa di
posizione erano lo stesso tipo: le distingue il titolo.
"""

from __future__ import annotations

from typing import Any

from paperhunter.attribution.roles import is_survey

_NOW = dict.fromkeys(("attack", "defense", "detection"), "method")


def upgraded(data: dict[str, Any]) -> dict[str, Any]:
    """La scheda di un file, in ``card/2``."""
    if data.get("schema") != "card/1":
        return data
    old = dict(data)
    now = _NOW | {"position_survey": "survey" if is_survey(old["identity"]["title"])
                  else "position"}
    types = [str(one) for one in (old.pop("facets", None) or {}).get("contribution_type") or ()]
    threat = old.pop("threat_model", None)
    said = threat and [
        f"the attacker's access is {threat['access']}", f"goal: {threat['goal']}",
        f"knowledge: {threat['knowledge']}",
        *[f"capabilities: {'; '.join(threat['capabilities'])}"][:len(threat["capabilities"])]]
    setup = old.get("setup")
    return old | {
        "schema": "card/2",
        "contribution_types": list(dict.fromkeys(now.get(one, one) for one in types)),
        "scope": {name: value for name, value in old["scope"].items() if name != "reason_code"},
        "conditions": [{"text": text, "evidence": []} for text in said or ()],
        "own_results": [_renamed(result, "model", "subject") for result in old["own_results"]],
        "setup": setup and _renamed(setup, "target_models", "subjects")}


def _renamed(part: dict[str, Any], before: str, now: str) -> dict[str, Any]:
    return {now if name == before else name: value for name, value in part.items()}
