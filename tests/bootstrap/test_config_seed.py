"""Unit tests for config seeding (copy the template once, never clobber)."""

from __future__ import annotations

from pathlib import Path

from worker_bootstrap import config_seed


def test_seeds_when_absent(tmp_path: Path) -> None:
    """A fresh install copies the template to bridgeData.yaml."""
    template = tmp_path / "bridgeData_template.yaml"
    target = tmp_path / "bridgeData.yaml"
    template.write_text("api_key: 0000000000\n", encoding="utf-8")
    assert config_seed.seed_config(template=template, target=target) is True
    assert target.read_text(encoding="utf-8") == "api_key: 0000000000\n"


def test_never_clobbers_existing(tmp_path: Path) -> None:
    """An existing bridgeData.yaml (the user's API key/worker name) is left untouched."""
    template = tmp_path / "bridgeData_template.yaml"
    target = tmp_path / "bridgeData.yaml"
    template.write_text("api_key: template\n", encoding="utf-8")
    target.write_text("api_key: MINE\n", encoding="utf-8")
    assert config_seed.seed_config(template=template, target=target) is False
    assert target.read_text(encoding="utf-8") == "api_key: MINE\n"


def test_noop_without_template(tmp_path: Path) -> None:
    """A missing template is a no-op rather than an error."""
    target = tmp_path / "bridgeData.yaml"
    assert config_seed.seed_config(template=tmp_path / "missing.yaml", target=target) is False
    assert not target.exists()


def test_cpu_install_enables_alchemist_only(tmp_path: Path) -> None:
    """A fresh CPU install seeds an explicit alchemist-only config (alchemist on, dreamer off)."""
    template = tmp_path / "bridgeData_template.yaml"
    target = tmp_path / "bridgeData.yaml"
    template.write_text(
        'api_key: 0000000000\ndreamer: true\nalchemist: false\nmodels_to_load:\n    - "top 2"\n',
        encoding="utf-8",
    )

    assert config_seed.seed_config(template=template, target=target, backend_token="cpu") is True

    text = target.read_text(encoding="utf-8")
    assert "alchemist: true" in text
    assert "alchemist: false" not in text
    assert "dreamer: false" in text
    assert "dreamer: true" not in text


def test_gpu_install_leaves_roles(tmp_path: Path) -> None:
    """A GPU install copies the template verbatim (the role flags stay as the template had them)."""
    template = tmp_path / "bridgeData_template.yaml"
    target = tmp_path / "bridgeData.yaml"
    template.write_text("dreamer: true\nalchemist: false\n", encoding="utf-8")

    assert config_seed.seed_config(template=template, target=target, backend_token="cu132") is True
    assert target.read_text(encoding="utf-8") == "dreamer: true\nalchemist: false\n"


def test_browser_preference_seeds_only_on_a_fresh_install(tmp_path: Path) -> None:
    """A new install starts on the browser dashboard, and an existing app state is never rewritten."""
    from horde_worker_regen.app_state import AppStateStore

    template = tmp_path / "template.yaml"
    target = tmp_path / "bridgeData.yaml"
    state = AppStateStore(tmp_path / ".horde_worker_regen" / "state.json")
    template.write_text("dreamer: true\n", encoding="utf-8")
    assert config_seed.seed_config(template=template, target=target)
    assert state.load().browser_dashboard == "native"
    assert not state.load().needs_experience_introduction
    state.set_browser_dashboard("textual")
    target.unlink()
    assert config_seed.seed_config(template=template, target=target)
    assert state.load().browser_dashboard == "textual"
    state.path.unlink()
    assert not config_seed.seed_config(template=template, target=target)
    assert not state.path.exists()
