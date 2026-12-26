"""Exercise native profile round trips with actual YAML, validation, and persisted records."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from horde_worker_regen.dashboard import configuration, history
from horde_worker_regen.tui import config_form


@pytest.fixture
def config(tmp_path: Path) -> Path:
    """Seed public and private settings mixed with a username, custom YAML and comments."""
    path = tmp_path / "bridgeData.yaml"
    path.write_text(
        "# Private note\napi_key: private-key\ncivitai_api_token: private-token\n"
        "text_backend_password: private-password\ndreamer_name: PrivateWorker\n"
        "horde_url: https://private.example.org\ntext_model: private-path\n"
        "models_to_load: [private-model]\ncustom_models: [{name: private-name}]\n"
        "queue_size: 1\nmax_threads: 2\nmodel_pool:\n  seats: 3\n",
        encoding="utf-8",
    )
    return path


def test_profile_never_contains_secret_or_unconstrained_data(config: Path) -> None:
    """A secret in a free-text field or even a malformed numeric field cannot enter the export."""
    with config.open("a", encoding="utf-8") as handle:
        handle.write("max_power: private-value\nforms: [private-value]\n")
    revision = history.view(config)["revision"]
    profile = history.perform(config, {"action": "export", "revision": revision})
    history.perform(config, {"action": "capture", "revision": revision})
    assert "private" not in json.dumps(profile).lower()
    assert "private" not in history._file(config).read_text(encoding="utf-8").lower()
    assert profile["settings"]["queue_size"] == 1
    assert profile["settings"]["model_pool_seats"] == 3
    assert "forms" not in profile["settings"]
    assert "max_power" not in profile["settings"]
    assert "api_key" not in profile["settings"]


def test_selective_restore_preserves_other_fields_and_checks_revision(config: Path) -> None:
    """The usual save hook captures both versions. Preview cannot mutate the file or its history."""
    revision = history.view(config)["revision"]
    configuration.apply(
        config, {"revision": revision, "changes": {"max_threads": 3, "queue_size": 2}}, setup=False, preview=False
    )
    page = history.view(config)
    assert len(page["entries"]) == 2
    payload = {"revision": page["revision"], "id": page["entries"][1]["id"]}
    comparison = history.perform(config, {**payload, "action": "compare"})
    assert {row["key"] for row in comparison["rows"]} == {"queue_size", "max_threads"}
    selection = {**payload, "selected": ["queue_size"]}
    preview = history.perform(config, {**selection, "action": "preview"})
    assert preview["restart"] == ["queue_size"]
    assert history.view(config) == page
    saved = history.perform(config, {**selection, "action": "restore"})
    assert saved["changed"] == ["queue_size"]
    data = config_form.load_config(config)
    assert data["queue_size"] == 1
    assert data["max_threads"] == 3
    assert data["api_key"] == "private-key"
    assert "# Private note" in config.read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        history.perform(config, {**selection, "action": "restore"})


@pytest.mark.parametrize(
    "settings",
    [
        {"api_key": "replacement"},
        {"text_backend_executable": "external"},
        {"unsupported": 1},
        {"queue_size": 99},
        {"queue_size": "2"},
        {"queue_size": False},
        {"forms": ["unknown"]},
        {"nsfw": 1},
        {"dashboard_web_host": "0.0.0.0"},
    ],
)
def test_import_filters_untrusted_values(config: Path, settings: dict[str, object]) -> None:
    """Validate the whole profile even when the requested selection looks harmless."""
    revision = history.view(config)["revision"]
    profile = {"format": history.PROFILE_FORMAT, "settings": {**settings, "max_threads": 4}}
    payload = {"revision": revision, "action": "restore", "profile": profile, "selected": ["max_threads"]}
    with pytest.raises(ValueError):
        history.perform(config, payload)
    assert history.view(config)["revision"] == revision


def test_import_reuses_developer_guard(config: Path) -> None:
    """The Developer confirmation remains mandatory after exporting from another machine."""
    profile = history.perform(config, {"revision": history.view(config)["revision"], "action": "export"})
    profile["settings"]["process_timeout"] = 250
    payload = {
        "revision": history.view(config)["revision"],
        "action": "restore",
        "profile": profile,
        "selected": ["process_timeout"],
    }
    with pytest.raises(ValueError, match="Developer"):
        history.perform(config, payload)
    result = history.perform(config, {**payload, "developer": True})
    assert result["changed"] == ["process_timeout"]


def test_history_bounded_and_repeated_versions_coalesced(config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A repeated version does not add an entry, and entries beyond the limit are dropped."""
    monkeypatch.setattr(history, "HISTORY_LIMIT", 2)
    for size in [1, 2, 3, 3]:
        assert history.record(config, data={"queue_size": size})
    assert [item["settings"]["queue_size"] for item in history._read(config)] == [3, 2]


def test_corrupt_history_cannot_block_config_save(config: Path) -> None:
    """Preserve the damaged journal while committing a valid edit."""
    revision = config_form.load_revision(config)[1]
    file = history._file(config)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("broken", encoding="utf-8")
    result = configuration.apply(
        config, {"revision": revision, "changes": {"queue_size": 2}}, setup=False, preview=False
    )
    assert result["changed"] == ["queue_size"]
    assert file.read_text(encoding="utf-8") == "broken"
    assert history.view(config)["warning"]
