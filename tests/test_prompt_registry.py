"""Registro dei prompt (`prompts/REGISTRY.yaml`) e loader.

Test ermetico: legge solo i file di `prompts/`. L'impronta è del testo del file, prima che ci entri
il tema: chi modifica un blocco aggiorna qui l'hash, e nel registro la `version`.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

from paperhunter.utils import prompt_loader
from paperhunter.utils.prompt_loader import get_prompt

PROMPTS_DIR = Path(prompt_loader.__file__).resolve().parents[2] / "prompts"

SNAPSHOT = {
    "ABSTRACT_DRAFT": "c51d186d0650283a519792384dedcffaf0b2183b5ad70087ada8dc5abe6d3a66",
    "ABSTRACT_PROMPT": "b86cd0250242880d796a5e6db9c223d2105d5a42559828f788d6b021537074be",
    "CARDS": "72e71f7739822cc9f8650c05e57f2d8e8e138256f3c531a2712a93b4222bb83b",
    "CARDS_RETRY": "1a2aecf23ccddca8ed9b3a6817ac4f0c0f2f7362eb296045d57bf3149c3000aa",
    "COHERENCE_PROMPT": "f0f0af796928470366bac9bb3d08d5e00630601967f6df7d341792e3c53d215b",
    "PLANNER_DIFFERENCE": "4e58f885bd3c871882963092cac9bdbfb2e0ff82a0c864723c46f4c2b7f66d41",
    "PLANNER_PROMPT": "b7bcededf586c19fb4bfbf3aadf0f121585df22c5c008c7b239109770a1f21bc",
    "PLANNER_RETRY": "830237c25f2b0076c6712ac0cefd09f82d7e2b1f65df529a5fd7a346d7392edf",
    "READER_PROMPT": "ec59db598c51a0347b9e9411dac8912aa8c96fdd73b54ca1e6cf4c8d59927d3e",
    "RELEVANCE": "40f9f3e8330e88446f2ba1e95e962b7b2c72807b9bfd8b42c4e6411fc1978af2",
    "SEARCH_MORE": "72149c244dfbfeecb11558ee440de35eeb6df6f37325c54f0b3fcd935d5daeac",
    "SEARCH_PLAN": "9d06c086a251974c692c64d7403cc8219a171459a8a0e46c4498de28aa594e0d",
    "VERIFICATION_PROMPT": "c7828098ea9c9d141d8757cae867583ef104ca70001342977db8454d226ec49a",
    "WHOLE_CHECK": "9b44fdf7c2dcee2df0d765b3970d3ac8cb2c4ca1973e524d16a9e4f81d7f0c86",
    "WHOLE_PROMPT": "2c7c881ef0aa6c1f57eac054b84d32bc5b4d5822e142e2f710fd2eaa03fbc921",
    "WRITER_ADVICE": "ece644802d81f52f46762d140037ca8e56bc98c02f2efbafe15a369430dfc739",
    "WRITER_CHALLENGES": "155d5f4a0aad75f3cf9d7b53cf409c60145edb23ac4c3a5deb2a082744bc2b07",
    "WRITER_CHOICE": "6974bcf06a6fead741f4cec5cfcfb40c546c00c5923af30371418f36ec14009e",
    "WRITER_CLOSING": "5a89bbc3b1eea031f192dc75e3631ee691ff722850d8a8ad4d8a87b1bc98cd0b",
    "WRITER_CONCLUSION": "59475bd5b82ad59a1efd101495ad770ecf0d8bb259ef4a986d9f4400a19cefd5",
    "WRITER_CONTEXT_FORMAT": "5453646dcaceb6b272e5b9d654f966199888b2c86bf94ca9a0fa28fae6d79071",
    "WRITER_DRAFT": "4e0d2bab39203f3c6474e7afe7289cded1c79cb7b367c128fad861908ef9777c",
    "WRITER_INTRODUCTION": "ec770fad37d0c8e456540dab225ca283f765914f190ff24e3cb68e92a0cbeb6e",
    "WRITER_LESSON": "454b22058ccfd02e8ae089488197cfbe39e65c34b982f54abbde8bbcc7bae2b1",
    "WRITER_LESSONS": "b3b16b37276e36b8c81f1ad46bf343a0748476e8db86c76f8d161972e46c14df",
    "WRITER_PARAGRAPH": "d2bf8647f1ed0ab8f5e41ee1d761a13f623af2066b325e7294052888df8fabdd",
    "WRITER_PLAN": "6473edc5c6ebbc4f33ae74636ae6eddabe9e0df39726d3cbbf46510f55b1345e",
    "WRITER_PROBLEM": "74422fc6af24349b113f8e26f28973b19cbeae799081d10fe92f7e060185a00b",
    "WRITER_PROBLEMS": "3c6942afe496b77cc6f45b2b926d9b46cb005378863de4866d734f63844b96d6",
    "WRITER_PROMPT": "3e45fc745fe8e573beaaeb259a17f7c7ad67524a58a3046fff71c0542fbfc0bf",
    "WRITER_MENDING": "083e0a04194ca7252a095cf187ea35bc749b1bf0bff482144b89de3a894d112e",
    "WRITER_REVISION": "03b79ea137a4f55ac63702061aa12a14a054e28d4b13252fa39d5b0a8413c0af",
    "WRITER_ROW": "6f2af12dd3183e1071a87321c91da799ce1daf2746ab5fd0e6a37f5e638143f9",
}


@pytest.mark.parametrize("key", sorted(SNAPSHOT))
def test_prompt_identical_to_snapshot(key: str) -> None:
    """Com'è nel file: il tema lo mette la config."""
    digest = hashlib.sha256(prompt_loader._load_prompts()[key].encode("utf-8")).hexdigest()
    assert digest == SNAPSHOT[key]


def test_no_prompt_is_about_one_field() -> None:
    """Il tema è ``{topic}``: nemmeno gli esempi parlano di uno vero."""
    field = re.compile(r"(?i)\bLLMs?\b|language model|jailbreak|\bGPT|Llama|injection|security|"
                       r"red.team|malware|\bvirus|backdoor|adversar|hallucinat|\bpain\b|patient|"
                       r"disease|therap")
    for key, text in prompt_loader._load_prompts().items():
        assert not field.search(text), f"{key}: {field.search(text)}"
    written = [key for key, text in prompt_loader._load_prompts().items() if "{topic}" in text]
    assert {"CARDS", "PLANNER_PROMPT", "WRITER_PROMPT", "READER_PROMPT"} <= set(written)


def test_registry_and_files_agree() -> None:
    registry = prompt_loader._load_registry()
    blocks = registry["blocks"]
    assert set(prompt_loader._load_prompts()) == set(blocks)
    # ogni file del registro esiste, ogni file .md in prompts/ è nel registro
    assert {p.name for p in PROMPTS_DIR.glob("*.md")} == set(registry["files"])
    for key, block in blocks.items():
        assert block["file"] in registry["files"]
        assert block["status"] in {"active", "placeholder", "legacy"}
        assert block["version"] >= 1, key


def test_registry_covers_snapshot_and_placeholders_are_empty() -> None:
    blocks = prompt_loader._load_registry()["blocks"]
    assert set(SNAPSHOT) <= set(blocks)
    for key, block in blocks.items():
        if block["status"] == "placeholder":
            assert get_prompt(key) == ""
        else:
            assert get_prompt(key) != ""


def test_inconsistent_registry_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    registry = prompt_loader._load_registry()
    broken = {**registry, "blocks": {**registry["blocks"], "GHOST_PROMPT": {"file": "planner.md"}}}
    monkeypatch.setattr(prompt_loader, "_load_registry", lambda: broken)
    prompt_loader._load_prompts.cache_clear()
    try:
        with pytest.raises(ValueError, match="GHOST_PROMPT"):
            prompt_loader._load_prompts()
    finally:
        monkeypatch.undo()
        prompt_loader._load_prompts.cache_clear()
