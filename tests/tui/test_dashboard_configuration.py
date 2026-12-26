"""Contract checks for shared setup, versioned writes and the browser's allowlist."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from horde_worker_regen.dashboard import configuration, presets
from horde_worker_regen.tui import config_form
from horde_worker_regen.tui.model_catalog import ModelInfo, TextModelInfo


def test_each_setting_has_one_category(tmp_path: Path) -> None:
    """The browser mirrors the Config tabs and never drops or duplicates a control."""
    view = configuration.describe(tmp_path / "bridgeData.yaml", setup=False, demo=True)
    groups = view["groups"]
    assert list(groups.items())[: len(config_form.CONFIG_SUBTABS)] == list(config_form.CONFIG_SUBTABS)
    sections = [section for group in groups.values() for section in group]
    for field in view["fields"]:
        assert sections.count(field["section"]) == 1, field["key"]


def test_setup_explains_the_device_reading_and_processing_choices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Size the offer from the reported memory, without suggesting a model has been tested on this card."""
    monkeypatch.setattr(presets, "_detect_installed_torch_build", lambda: "cu128")
    monkeypatch.setattr(presets, "_detect_total_vram_mb", lambda: 24576)
    path = tmp_path / "bridgeData.yaml"
    view = configuration.describe(path, setup=True)
    assert "24.0 GB" in view["image_recommendation"]
    assert "5 popular" in view["image_recommendation"]
    tasks = next(field for field in view["fields"] if field["key"] == "forms")
    assert tasks["choice_labels"] == [configuration.PROCESSING_LABELS[task] for task in config_form.ALCHEMY_FORMS]
    monkeypatch.setattr(presets, "_detect_total_vram_mb", lambda: None)
    assert "unknown" in configuration.describe(path, setup=True)["image_recommendation"]
    assert not configuration.describe(path, setup=True, demo=True)["image_recommendation"]


def test_keep_existing_models_and_external_text_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Revisiting role setup leaves existing custom feature choices and attached text service intact."""
    monkeypatch.setattr(presets, "_detect_installed_torch_build", lambda: None)
    path = tmp_path / "bridgeData.yaml"
    path.write_text(
        "api_key: private\ndreamer_name: ImageWorker\nmodels_to_load: [Custom]\nallow_controlnet: true\n"
        "scribe: true\nscribe_name: TextWorker\ntext_backend_managed: false\n"
    )
    view = configuration.describe(path, setup=True)
    assert view["keep_images"]
    payload = {"revision": view["revision"], "changes": {"scribe_name": "Writer"}, "preset": "keep"}
    configuration.apply(path, payload, setup=True, preview=False)
    saved = config_form.load_config(path)
    assert saved["models_to_load"] == ["Custom"] and saved["allow_controlnet"]
    assert not saved["text_backend_managed"] and saved["scribe_name"] == "Writer"


@pytest.mark.parametrize("mask", range(1, 8))
def test_setup_registers_only_enabled_roles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mask: int) -> None:
    """Every non-empty subset can preview without writes and save without later prompting."""
    monkeypatch.setattr(presets, "_detect_installed_torch_build", lambda: "cpu" if mask == 2 else None)
    monkeypatch.setattr(configuration, "_models", lambda data: [TextModelInfo("small-text", True)])
    path = tmp_path / "bridgeData.yaml"
    text = "# my notes\napi_key: '0000000000'\ndreamer_name: An Awesome Dreamer\nnsfw: true\nunknown: 17\n"
    path.write_text(text, encoding="utf-8")
    view = configuration.describe(path, setup=True)
    assert view["incomplete"]
    assert view["cpu_only"] is (mask == 2)
    fields = {field["key"]: field for field in view["fields"]}
    assert fields["nsfw"]["value"] is False
    assert fields["api_key"]["configured"] is False
    changes: dict[str, object] = {"api_key": "secret-key"}
    for bit, role in enumerate(("dreamer", "alchemist", "scribe")):
        enabled = bool(mask & (1 << bit))
        changes[role] = enabled
        if enabled:
            changes[f"{role}_name"] = f"Volunteer {role}"
    if mask & 4:
        changes["text_model"] = "small-text"
    payload = {"revision": view["revision"], "changes": changes, "preset": "recommended"}
    preview = configuration.apply(path, payload, setup=True, preview=True)
    assert path.read_text(encoding="utf-8") == text
    result = configuration.apply(path, payload, setup=True, preview=False)
    assert result["revision"] != view["revision"]
    assert not configuration.is_setup_incomplete(path)
    assert result["changed"] == preview["changed"]
    saved = config_form.load_config(path)
    assert saved["unknown"] == 17 and "# my notes" in path.read_text(encoding="utf-8")
    assert not saved["nsfw"]
    assert ("models_to_load" in saved) == bool(mask & 1)
    assert not saved.get("allow_lora", False)
    if mask & 1:
        assert any("LoRA stays off" in message for message in result["warnings"])
    assert "secret-key" not in json.dumps([preview, result, configuration.describe(path, setup=False)])


def test_concurrent_edit_rejected_by_both_clients(tmp_path: Path) -> None:
    """An edit cannot silently overwrite a save from the other dashboard."""
    path = tmp_path / "bridgeData.yaml"
    path.write_text("dreamer_name: volunteer\napi_key: example\n", encoding="utf-8")
    data, revision = config_form.load_revision(path)
    payload = {"revision": revision, "changes": {"max_threads": 2}}
    configuration.apply(path, payload, setup=False, preview=False)
    with pytest.raises(FileExistsError):
        config_form.save_config(data, path, expected_revision=revision)
    with pytest.raises(FileExistsError):
        configuration.apply(path, payload, setup=False, preview=False)
    assert config_form.load_config(path)["max_threads"] == 2


def test_credential_omission_and_unchanged_file(tmp_path: Path) -> None:
    """Blank credential inputs preserve every saved secret and do not rewrite the file."""
    path = tmp_path / "bridgeData.yaml"
    path.write_text(
        "dreamer_name: Volunteer\napi_key: key-abc\ncivitai_api_token: token-xyz\ntext_backend_password: pass-xyz\n",
        encoding="utf-8",
    )
    original = path.stat().st_mtime_ns
    view = configuration.describe(path, setup=False)
    assert all(secret not in json.dumps(view) for secret in ("key-abc", "token-xyz", "pass-xyz"))
    changes = {field["key"]: "" for field in view["fields"] if field["secret"]}
    assert len(changes) == 3
    result = configuration.apply(path, {"revision": view["revision"], "changes": changes}, setup=False, preview=False)
    assert result["changed"] == []
    assert path.stat().st_mtime_ns == original


@pytest.mark.parametrize(
    "key,value",
    [
        ("unknown_field", True),
        ("dreamer", "false"),
        ("allow_lora", True),
        ("max_threads", 0),
        ("forms", ["unsupported"]),
        ("gpu_overrides", "0: {max_threads: 100}"),
        ("gpu_device_indices", ["0", "0"]),
        ("gpu_overrides", "0: {api_key: exposed}"),
        ("max_threads", True),
    ],
)
def test_invalid_edit_does_not_write(tmp_path: Path, key: str, value: object) -> None:
    """Only typed, allowed changes that pass the normal interlocks can be applied."""
    path = tmp_path / "bridgeData.yaml"
    path.write_text("dreamer_name: volunteer\napi_key: example\n", encoding="utf-8")
    _, revision = config_form.load_revision(path)
    with pytest.raises(ValueError):
        configuration.apply(path, {"revision": revision, "changes": {key: value}}, setup=False, preview=False)
    assert config_form.load_revision(path)[1] == revision


def test_per_card_edits_and_secret_replacement(tmp_path: Path) -> None:
    """Per-card override settings are typed and secrets are replaceable."""
    path = tmp_path / "bridgeData.yaml"
    path.write_text("dreamer_name: volunteer\napi_key: example\n", encoding="utf-8")
    _, revision = config_form.load_revision(path)
    changes = {
        "gpu_device_indices": ["0", "1"],
        "gpu_overrides": "1: {max_threads: 2}",
        "civitai_api_token": "replacement",
        "allow_lora": True,
    }
    result = configuration.apply(path, {"revision": revision, "changes": changes}, setup=False, preview=False)
    assert "replacement" not in json.dumps(result)
    data = config_form.load_config(path)
    assert data["gpu_device_indices"] == [0, 1]
    assert data["gpu_overrides"] == {1: {"max_threads": 2}}
    assert data["civitai_api_token"] == "replacement" and data["allow_lora"]


def test_hardware_preview_tracks_token_precondition(tmp_path: Path) -> None:
    """Preset previews share the editor's selection rule and do not write the file."""
    path = tmp_path / "bridgeData.yaml"
    before = configuration.hardware_presets(path)
    assert before and not path.exists()
    offers = [row for preset in before for row in preset["changes"] if row["key"] == "allow_lora" and row["value"]]
    assert offers and not any(row["selected"] for row in offers)
    path.write_text("civitai_api_token: my-private-key\n", encoding="utf-8")
    after = configuration.hardware_presets(path)
    assert "my-private-key" not in json.dumps(after)
    assert all(row["key"] != "civitai_api_token" for preset in after for row in preset["changes"])


def test_image_model_projection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Model search includes popularity and availability without arbitrary file-system paths."""
    model = ModelInfo("demo", "SDXL", False, False, on_disk=True, target_path="private-path")
    monkeypatch.setattr(presets, "_catalog_state", lambda: ([model], {"demo": 23}))
    models = configuration.image_models()
    assert models[0]["popularity"] == 23
    assert models[0]["on_disk"]
    assert "private-path" not in json.dumps(models)


def test_custom_model_builder_reviews_before_writing(tmp_path: Path) -> None:
    """Custom models compose with unsaved definitions and use the regular save path."""
    path = tmp_path / "bridgeData.yaml"
    path.write_text("dreamer_name: Volunteer\napi_key: sample\n", encoding="utf-8")
    view = configuration.describe(path, setup=False)
    baseline = next(row["value"] for row in view["custom_baselines"] if row["value"] == "stable_diffusion_xl")
    record = {"name": "New checkpoint", "baseline": baseline, "filepath": "D:/images/new.safetensors"}
    first = {"name": "First checkpoint", "baseline": baseline, "filepath": "D:/images/first.safetensors"}
    draft = {"revision": view["revision"], "custom_model": {"yaml": json.dumps([first]), "record": record}}
    result = configuration.apply(path, draft, setup=False, preview=True)
    assert "custom_models" not in config_form.load_config(path)
    with pytest.raises(ValueError):
        configuration.apply(path, draft, setup=False, preview=False)
    changes = {"custom_models": result["yaml"], "models_to_load": [record["name"]]}
    save = configuration.apply(path, {"revision": view["revision"], "changes": changes}, setup=False, preview=False)
    assert "custom_models" in save["restart"]
    data = config_form.load_config(path)
    assert data["custom_models"] == [first, record]
    assert data["models_to_load"] == ["New checkpoint"]


def test_custom_model_builder_rejects_invalid_or_conflicting_entries() -> None:
    """Both interfaces reject malformed drafts, unsupported baselines and duplicate names."""
    record = {"name": "My model", "baseline": "stable_diffusion_1", "filepath": "/model.safetensors"}
    text = configuration.custom_model_draft("", record)
    with pytest.raises(ValueError, match="already defined"):
        configuration.custom_model_draft(text, {**record, "name": "MY MODEL"})
    with pytest.raises(ValueError):
        configuration.custom_model_draft("", {**record, "baseline": "unknown"})
    with pytest.raises(ValueError):
        configuration.custom_model_draft("broken: [", record)


def test_per_card_draft(tmp_path: Path) -> None:
    """Editing one override preserves other cards and does not write the file."""
    path = tmp_path / "bridgeData.yaml"
    revision = configuration.describe(path, setup=False)["revision"]
    draft = {"device": 1, "key": "max_threads", "value": "2", "yaml": "0: {queue_size: 1}"}
    payload = {"revision": revision, "gpu_override": draft}
    first = configuration.apply(path, payload, setup=False, preview=True)
    assert first["cards"] == {0: {"queue_size": 1}, 1: {"max_threads": 2}}
    draft.update(yaml=first["yaml"], inherit=True)
    assert configuration.apply(path, payload, setup=False, preview=True)["cards"] == {0: {"queue_size": 1}}
    assert not path.exists()


def test_live_validation_gathers_interlocks_and_type_errors(tmp_path: Path) -> None:
    """Invalid input in one row keeps independent dependency errors visible without writing."""
    path = tmp_path / "bridgeData.yaml"
    path.write_text("api_key: example\ndreamer_name: Test\n", encoding="utf-8")
    view = configuration.describe(path, setup=False)
    fields = {f["key"]: f for f in view["fields"]}
    assert fields["allow_lora"]["dependency"] == "civitai_api_token"
    assert fields["api_key"]["default"] is None
    assert fields["max_threads"]["default"] == 1
    assert "concurrency" in fields["max_threads"]["aliases"]
    payload = {
        "revision": view["revision"],
        "changes": {"allow_lora": True, "max_threads": -1, "dreamer_name": ""},
        "validate": True,
    }
    result = configuration.apply(path, payload, setup=False, preview=True)
    blocking = {item["key"] for item in result["issues"] if item["blocking"]}
    assert blocking == {"allow_lora", "max_threads", "dreamer_name"}
    with pytest.raises(ValueError):
        configuration.apply(path, payload, setup=False, preview=False)
    assert config_form.load_revision(path)[1] == view["revision"]


def test_history_records_only_committed_edits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A successful real edit records both versions including their nested settings."""
    from horde_worker_regen.dashboard import history

    path = tmp_path / "bridgeData.yaml"
    path.write_text("dreamer_name: Volunteer\napi_key: example\nmodel_pool: {seats: 2}\n", encoding="utf-8")
    _, revision = config_form.load_revision(path)
    seen = []
    monkeypatch.setattr(history, "record", lambda path, data: seen.append(data["model_pool"]["seats"]))
    payload = {"revision": revision, "changes": {"model_pool_seats": 3}}
    configuration.apply(path, payload, setup=False, preview=True)
    assert seen == []
    configuration.apply(path, payload, setup=False, preview=False)
    assert seen == [2, 3]
