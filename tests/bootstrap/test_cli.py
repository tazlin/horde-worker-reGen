"""Unit tests for CLI dispatch (no real uv/subprocess is invoked)."""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

import pytest

from worker_bootstrap import backend, cli, detect, paths, utilities_env

# The real probes, captured before the env fixture stubs them, for the tests that drive detection itself.
_REAL_DESCRIBE_BACKEND_SELECTION = detect.describe_backend_selection
_REAL_NVIDIA_GPU_QUERY = detect._nvidia_gpu_query


def _decision(token: str) -> detect.BackendDecision:
    """A minimal detect-stage BackendDecision resolving to *token* (the hardware-probe seam in tests)."""
    return detect.BackendDecision(stage="detect", final_token=token, reason="test")


def _gpus(*capabilities: tuple[int, int], driver_version: str | None = "610.88") -> detect.GpuQuery:
    """A live GPU reading of the given cards (an empty reading means unreadable)."""
    return detect.GpuQuery(capabilities=capabilities, driver_version=driver_version)


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, list[tuple[str, object]]]:
    """Isolate the install root in a tmp dir and record uv calls instead of running them."""
    monkeypatch.setattr(cli.paths, "install_root", lambda: tmp_path)
    (tmp_path / "pyproject.toml").write_text(
        '[project.optional-dependencies]\ncu126 = ["torch"]\ncu130 = ["torch"]\ncpu = ["torch"]\n',
        encoding="utf-8",
    )
    monkeypatch.delenv("HORDE_WORKER_BACKEND", raising=False)
    # The hardware-probe seam: the CLI resolves the detected token (and records its decision) through
    # describe_backend_selection. Stub it to cu126 so tests never touch real nvidia-smi.
    monkeypatch.setattr(cli.detect, "describe_backend_selection", lambda **_: _decision("cu126"))
    # The sync path reconciles the resolved token against the live GPU's compute capability. Stub it to
    # "unreadable" so the default is a no-op; tests that exercise the arch self-heal override this.
    monkeypatch.setattr(cli.detect, "_nvidia_gpu_query", lambda: _gpus())
    # The post-sync self-check would otherwise spawn `uv run python -c import torch`. Stub it to "no arch
    # list" so it is a no-op by default; the dedicated post-sync tests override this to a real arch list.
    monkeypatch.setattr(cli.runner, "query_torch_arch_list", lambda uv, **kw: None)
    # Keep launch tests hermetic: no launch-time update check reaches the network unless a test opts in.
    monkeypatch.setenv("HORDE_WORKER_AUTO_UPDATE", "off")

    # Keep the install path hermetic: don't really prompt for consent or shell out to git.
    monkeypatch.setattr(cli.consent, "ensure_consent", lambda **kw: True)
    monkeypatch.setattr(cli.gitbin, "find_system_git", lambda: "git")
    monkeypatch.setattr(
        cli.gitbin,
        "ensure_git",
        lambda root=None, **kw: cli.gitbin.GitResolution("git", "system", "ok"),
    )

    calls: list[tuple[str, object]] = []
    monkeypatch.setattr(cli.runner, "uv_sync", lambda uv, extra, **kw: calls.append(("sync", extra)) or 0)
    monkeypatch.setattr(cli.runner, "uv_run", lambda uv, command, **kw: calls.append(("run", command)) or 0)
    # Pruning runs after every successful sync; fake it so tests never shell out and `calls` stays clean.
    monkeypatch.setattr(cli.runner, "uv_cache_prune", lambda uv, **kw: (0, 0))
    return tmp_path, calls


def _make_venv(root: Path) -> None:
    (root / ".venv").mkdir()


def test_detect_prints_token(env: tuple[Path, list], capsys: pytest.CaptureFixture[str]) -> None:
    """`detect` prints the resolved token and exits 0."""
    assert cli.main(["detect"]) == 0
    assert capsys.readouterr().out.strip() == "cu126"


def test_detect_write_persists_backend(env: tuple[Path, list]) -> None:
    """`detect --write` persists the token to bin/backend."""
    root, _ = env
    assert cli.main(["detect", "--write"]) == 0
    assert backend.read_backend_file(root / "bin" / "backend") == "cu126"


def test_sync_calls_uv_sync(env: tuple[Path, list]) -> None:
    """`sync` resolves the default build and runs uv sync."""
    _, calls = env
    assert cli.main(["sync"]) == 0
    assert calls == [("sync", "cu126")]


def test_uv_repair_failure_stops_before_environment_or_worker(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Launch never enters a stale venv when the exact private uv cannot be established."""
    _, calls = env
    monkeypatch.setattr(
        cli.uvbin,
        "ensure_compatible_uv",
        lambda *args, **kwargs: (_ for _ in ()).throw(cli.uvbin.UvCompatibilityError("download blocked")),
    )

    assert cli.main(["launch", "web"]) == 1
    assert calls == []
    assert "ERROR: download blocked" in capsys.readouterr().err


def test_sync_backend_flag_overrides(env: tuple[Path, list]) -> None:
    """`sync --backend cu130` forces that build."""
    _, calls = env
    assert cli.main(["sync", "--backend", "cu130"]) == 0
    assert calls == [("sync", "cu130")]


def test_sync_shortcut_flag(env: tuple[Path, list]) -> None:
    """The legacy `--cu130` shortcut maps to `--backend cu130` (back-compat with update-runtime.cmd)."""
    _, calls = env
    assert cli.main(["sync", "--cu130"]) == 0
    assert calls == [("sync", "cu130")]


def test_sync_self_heals_stale_cu126_on_blackwell(env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch) -> None:
    """A persisted cu126 on a Blackwell GPU is clamped up to cu130 (and re-persisted), not reinstalled.

    cu126 carries no sm_120 kernel image, so reinstalling it would leave torch unable to launch a single
    kernel ("PyTorch cannot use this GPU"). The live compute capability must override the stale token.
    """
    root, calls = env
    backend.write_backend_file(root / "bin" / "backend", "cu126")
    monkeypatch.setattr(cli.detect, "_nvidia_gpu_query", lambda: _gpus((12, 0)))
    assert cli.main(["sync"]) == 0
    assert calls == [("sync", "cu130")]
    assert backend.read_backend_file(root / "bin" / "backend") == "cu130"


def test_sync_detects_backend_when_no_file(env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch) -> None:
    """With no persisted bin/backend, sync uses live detection rather than blindly defaulting to cu126."""
    _, calls = env
    monkeypatch.setattr(cli.detect, "describe_backend_selection", lambda **_: _decision("cu130"))
    assert cli.main(["sync"]) == 0
    assert calls == [("sync", "cu130")]


def test_sync_overrides_unrunnable_explicit_backend(env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch) -> None:
    """Even an explicit --backend cu126 is clamped on a Blackwell GPU: an unrunnable build helps nobody."""
    root, calls = env
    monkeypatch.setattr(cli.detect, "_nvidia_gpu_query", lambda: _gpus((12, 0)))
    assert cli.main(["sync", "--backend", "cu126"]) == 0
    assert calls == [("sync", "cu130")]
    assert backend.read_backend_file(root / "bin" / "backend") == "cu130"


def test_sync_keeps_cpu_choice_without_probing(env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch) -> None:
    """A deliberate CPU/alchemist token is never probed or clamped (reconcile is CUDA-only)."""
    root, calls = env
    backend.write_backend_file(root / "bin" / "backend", "cpu")

    def _boom() -> detect.GpuQuery:
        raise AssertionError("reconcile probed nvidia-smi for a non-CUDA token")

    monkeypatch.setattr(cli.detect, "_nvidia_gpu_query", _boom)
    assert cli.main(["sync"]) == 0
    assert calls == [("sync", "cpu")]


def test_sync_warns_when_installed_wheel_lacks_kernels(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The post-sync check flags a wheel that cannot run the GPU as a worker bug (stale build map)."""
    _, calls = env
    # Blackwell sm_120 card: the arch floor first upgrades the install to cu130, but (in this stubbed
    # world) the installed wheel still only covers through Hopper -- a residual gap the table failed to
    # predict, which reinstalling the same build cannot fix.
    monkeypatch.setattr(cli.runner, "query_torch_arch_list", lambda uv, **kw: ["sm_80", "sm_90"])
    monkeypatch.setattr(cli.detect, "_nvidia_gpu_query", lambda: _gpus((12, 0)))
    assert cli.main(["sync"]) == 0  # the install still succeeded; the warning never fails it
    err = capsys.readouterr().err
    assert "does not carry CUDA kernels for this GPU" in err
    assert "sm_120" in err
    assert "worker bug" in err
    assert calls == [("sync", "cu130")]  # the floor upgraded cu126 -> cu130 before the post-check ran


def test_sync_silent_when_installed_wheel_supports_gpu(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A wheel that does carry kernels for the live GPU produces no post-sync warning."""
    _, _ = env
    monkeypatch.setattr(cli.runner, "query_torch_arch_list", lambda uv, **kw: ["sm_90", "sm_100", "sm_120"])
    monkeypatch.setattr(cli.detect, "_nvidia_gpu_query", lambda: _gpus((12, 0)))
    assert cli.main(["sync"]) == 0
    assert "does not carry CUDA kernels" not in capsys.readouterr().err


def test_sync_post_check_skips_non_cuda_wheel(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A ROCm/CPU wheel (no sm_ tags) short-circuits before the compatibility predicate is consulted."""
    _, _ = env
    monkeypatch.setattr(cli.runner, "query_torch_arch_list", lambda uv, **kw: ["gfx1100", "gfx1151"])

    def _boom(*_args: object, **_kwargs: object) -> bool:
        raise AssertionError("ran the arch-compatibility predicate on a non-CUDA wheel")

    # Spy on the predicate (not the compute-cap probe, which the reconcile step legitimately uses): the
    # post-sync check must return on the missing sm_ tags before it ever evaluates compatibility.
    monkeypatch.setattr(cli.detect, "gpu_arch_supported", _boom)
    assert cli.main(["sync"]) == 0
    assert "does not carry CUDA kernels" not in capsys.readouterr().err


def test_launch_web_passthrough(env: tuple[Path, list]) -> None:
    """`launch web` runs the web console script with passthrough args, no re-sync when .venv exists."""
    root, calls = env
    _make_venv(root)
    assert cli.main(["launch", "web", "--host", "0.0.0.0"]) == 0
    assert calls == [("run", ["horde-worker-web", "--host", "0.0.0.0"])]


def test_launch_bridge_downloads_then_runs(env: tuple[Path, list]) -> None:
    """`launch bridge` downloads models, then starts run_worker.py with passthrough args."""
    root, calls = env
    _make_venv(root)
    assert cli.main(["launch", "bridge", "--amd"]) == 0
    assert calls == [
        ("run", ["python", "-s", "download_models.py"]),
        ("run", ["python", "-s", "run_worker.py", "--amd"]),
    ]


def test_launch_syncs_when_no_venv(env: tuple[Path, list]) -> None:
    """A first launch with no .venv syncs before running."""
    _, calls = env
    assert cli.main(["launch", "terminal"]) == 0
    assert calls == [("sync", "cu126"), ("run", ["horde-worker"])]


def test_launch_resyncs_when_lock_changed(env: tuple[Path, list]) -> None:
    """An in-place update overlays a new uv.lock but keeps the venv; launch must re-sync to match it."""
    root, calls = env
    _make_venv(root)
    (root / "uv.lock").write_text("lock-after-update", encoding="utf-8")
    # No stamp recorded for this lock -> the venv is stale -> re-sync before running, then record the lock.
    assert cli.main(["launch", "terminal"]) == 0
    assert calls == [("sync", "cu126"), ("run", ["horde-worker"])]
    assert (root / ".venv" / ".horde-sync-stamp").read_text(encoding="utf-8").strip() == cli._lock_fingerprint(root)


def test_launch_skips_sync_when_stamp_matches_lock(env: tuple[Path, list]) -> None:
    """An unchanged install (stamp matches the current lock) starts immediately, without re-syncing."""
    root, calls = env
    _make_venv(root)
    (root / "uv.lock").write_text("lock-current", encoding="utf-8")
    (root / ".venv" / ".horde-sync-stamp").write_text(cli._lock_fingerprint(root), encoding="utf-8")
    assert cli.main(["launch", "terminal"]) == 0
    assert calls == [("run", ["horde-worker"])]


def test_launch_provisions_utilities_when_main_venv_is_already_current(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A launch repairs the independent utilities venv even when it can skip the main sync."""
    root, calls = env
    _in_sync_venv(root)
    _write_utilities_lock(root)
    provisioned: list[str] = []
    monkeypatch.setattr(
        cli.runner,
        "provision_utilities",
        lambda uv, *, backend_token, **kw: provisioned.append(backend_token),
    )

    assert cli.main(["launch", "terminal"]) == 0
    assert provisioned == ["cu126"]
    assert calls == [("run", ["horde-worker"])]


def _in_sync_venv(root: Path) -> None:
    """A venv whose recorded sync stamp matches the current lock, so a launch would otherwise skip syncing."""
    _make_venv(root)
    (root / "uv.lock").write_text("lock-current", encoding="utf-8")
    (root / ".venv" / ".horde-sync-stamp").write_text(cli._lock_fingerprint(root), encoding="utf-8")


def test_launch_forces_resync_when_installed_torch_cannot_run_gpu(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A lock-matching venv whose torch does not carry kernels for the live GPU is re-synced before starting.

    This is the launch-path backstop for a persisted build that cannot run the card actually present (a
    cu126 install on a Blackwell GPU): the runtime guard alone would refuse every job on every relaunch
    forever, because nothing on the pure-launch path re-runs the installer.
    """
    root, calls = env
    _in_sync_venv(root)
    backend.write_backend_file(root / "bin" / "backend", "cu126")
    # Live Blackwell card; the installed cu126 wheel carries no sm_120 kernel image.
    monkeypatch.setattr(cli.detect, "_nvidia_gpu_query", lambda: _gpus((12, 0)))
    monkeypatch.setattr(cli.runner, "query_torch_arch_list", lambda uv, **kw: ["sm_80", "sm_90"])
    assert cli.main(["launch", "terminal"]) == 0
    # The forced sync reconciles cu126 -> cu130 (the runnable build) before the worker starts.
    assert calls == [("sync", "cu130"), ("run", ["horde-worker"])]
    assert backend.read_backend_file(root / "bin" / "backend") == "cu130"
    assert "does not carry CUDA kernels for this GPU" in capsys.readouterr().err


def test_launch_stamps_healthy_torch_and_skips_reprobe(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A wheel that runs the live GPU is verified once, stamped, and not re-probed on the next launch."""
    root, calls = env
    _in_sync_venv(root)
    monkeypatch.setattr(cli.detect, "_nvidia_gpu_query", lambda: _gpus((12, 0)))
    monkeypatch.setattr(cli.runner, "query_torch_arch_list", lambda uv, **kw: ["sm_90", "sm_100", "sm_120"])
    assert cli.main(["launch", "terminal"]) == 0
    assert calls == [("run", ["horde-worker"])]
    assert cli.paths.gpu_check_stamp_file(root).is_file()

    # A second launch must not re-run the torch-arch probe now that the check is stamped current.
    def _boom(uv: str, **kw: object) -> list[str]:
        raise AssertionError("re-probed torch arch despite a current GPU-check stamp")

    monkeypatch.setattr(cli.runner, "query_torch_arch_list", _boom)
    calls.clear()
    assert cli.main(["launch", "terminal"]) == 0
    assert calls == [("run", ["horde-worker"])]


def test_launch_warns_but_starts_when_no_corrective_build_exists(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """When the installed build is already the best for the card yet still cannot run it, do not loop-resync.

    This is the stale-selection-table case (a worker bug): reinstalling the same build cannot help, so the
    launch starts and lets the worker's runtime guard surface the report-worthy specifics.
    """
    root, calls = env
    _in_sync_venv(root)
    backend.write_backend_file(root / "bin" / "backend", "cu130")
    monkeypatch.setattr(cli.detect, "_nvidia_gpu_query", lambda: _gpus((12, 0)))
    # The installed wheel still cannot run sm_120 even though cu130 is the correct token for the card.
    monkeypatch.setattr(cli.runner, "query_torch_arch_list", lambda uv, **kw: ["sm_80", "sm_90"])
    assert cli.main(["launch", "terminal"]) == 0
    assert calls == [("run", ["horde-worker"])]  # started, never re-synced
    assert "the locked builds do not include one known to run it" in capsys.readouterr().err


def test_detect_records_decision_breadcrumb(env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch) -> None:
    """`detect` writes the full selection decision to bin/backend-decision.json for a support bundle."""
    root, _ = env
    monkeypatch.setattr(
        cli.detect,
        "describe_backend_selection",
        lambda **_: detect.BackendDecision(
            stage="detect",
            final_token="cu130",
            reason="floored for Blackwell",
            driver_cuda_version=(12, 8),
            compute_capabilities=((12, 0),),
            clamp_action=detect.CLAMP_FLOORED,
        ),
    )
    assert cli.main(["detect"]) == 0
    recorded = cli.json.loads(cli.paths.backend_decision_file(root).read_text(encoding="utf-8"))
    assert recorded["detect"]["final_token"] == "cu130"
    assert recorded["detect"]["clamp_action"] == detect.CLAMP_FLOORED
    assert recorded["detect"]["compute_capabilities"] == ["12.0"]


def test_sync_reconcile_records_decision_breadcrumb(env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch) -> None:
    """The reconcile step records its own decision stage (why a stale token was clamped) in the breadcrumb."""
    root, _ = env
    backend.write_backend_file(root / "bin" / "backend", "cu126")
    monkeypatch.setattr(cli.detect, "_nvidia_gpu_query", lambda: _gpus((12, 0)))
    assert cli.main(["sync"]) == 0
    recorded = cli.json.loads(cli.paths.backend_decision_file(root).read_text(encoding="utf-8"))
    assert recorded["reconcile"]["final_token"] == "cu130"
    assert recorded["reconcile"]["input_token"] == "cu126"
    assert recorded["reconcile"]["clamp_action"] == detect.CLAMP_FLOORED


def _available_info() -> object:
    """An UpdateInfo describing an available update (assets present)."""
    return cli.updater.UpdateInfo(
        current="1.0.0",
        latest="v2.0.0",
        available=True,
        bundle_url="https://example/horde-worker-reGen.zip",
        checksums_url="https://example/SHA256SUMS",
    )


def test_update_check_reports_available(
    env: tuple[Path, list],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`update --check` reports an available update without applying it."""
    monkeypatch.setattr(cli.updater, "check_for_update", lambda root, **kw: _available_info())
    assert cli.main(["update", "--check"]) == 0
    assert "Update available" in capsys.readouterr().out


def test_update_applies_then_resyncs(env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch) -> None:
    """`update --yes` applies the update and then re-syncs so the new deps are installed."""
    _, calls = env
    monkeypatch.setattr(cli.updater, "check_for_update", lambda root, **kw: _available_info())
    applied: list[bool] = []
    monkeypatch.setattr(
        cli.updater,
        "perform_update",
        lambda root, info: (
            applied.append(True) or cli.updater.UpdateResult(True, "Updated to v2.0.0.", "1.0.0", "2.0.0")
        ),
    )
    assert cli.main(["update", "--yes"]) == 0
    assert applied == [True]
    assert calls == [("sync", "cu126")]  # reconcile after the overlay


def test_update_retries_sync_when_source_is_already_current(
    env: tuple[Path, list],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A prior overlay with a failed sync can be repaired by running the same update command again."""
    _, calls = env
    current = cli.updater.UpdateInfo(
        current="18.0.2",
        latest="v18.0.2",
        available=False,
        bundle_url=None,
        checksums_url=None,
    )
    monkeypatch.setattr(cli.updater, "check_for_update", lambda root, **kw: current)

    assert cli.main(["update", "--yes", "--cpu", "--no-sync-preview"]) == 0
    assert calls == [("sync", "cpu")]
    assert "Already up to date (18.0.2)" in capsys.readouterr().out


def test_update_syncs_local_dependencies_when_release_check_fails(
    env: tuple[Path, list],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A GitHub API outage cannot block repair of the already-installed source and lockfile."""
    _, calls = env
    unavailable = cli.updater.UpdateInfo(
        current="18.0.2",
        latest=None,
        available=False,
        bundle_url=None,
        checksums_url=None,
    )
    monkeypatch.setattr(cli.updater, "check_for_update", lambda root, **kw: unavailable)

    assert cli.main(["update", "--yes", "--cpu", "--no-sync-preview"]) == 1
    assert calls == [("sync", "cpu")]
    output = capsys.readouterr()
    assert "Dependencies are up to date" in output.err
    assert "could not be checked" in output.err


def test_update_applies_cache_mode_before_sync(
    env: tuple[Path, list],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The update command honors the shared sync flags it exposes, including cache ownership."""
    _, calls = env
    current = cli.updater.UpdateInfo(
        current="18.0.2",
        latest="v18.0.2",
        available=False,
        bundle_url=None,
        checksums_url=None,
    )
    monkeypatch.setattr(cli.updater, "check_for_update", lambda root, **kw: current)
    monkeypatch.setenv("UV_CACHE_DIR", "shim-isolated-cache")

    assert cli.main(["update", "--yes", "--cache-mode", "shared", "--no-sync-preview"]) == 0
    assert calls == [("sync", "cu126")]
    assert cli.paths.uv_cache_mode() == "shared"
    assert "UV_CACHE_DIR" not in cli.os.environ
    cli.os.environ.pop("HORDE_WORKER_UV_CACHE_MODE", None)


def test_update_after_legacy_git_pull_syncs_without_overlay(
    env: tuple[Path, list],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A v10-era `git pull && update.cmd` habit converges deps without overwriting git-owned source."""
    root, calls = env
    (root / ".git").mkdir()
    (root / "conda").mkdir()  # representative legacy runtime; the new uv environment ignores it
    (root / "micromamba.exe").write_bytes(b"legacy")
    monkeypatch.setattr(
        cli.updater,
        "check_for_update",
        lambda *args, **kwargs: pytest.fail("git checkout must not query or apply a release overlay"),
    )
    monkeypatch.setattr(
        cli.updater,
        "perform_update",
        lambda *args, **kwargs: pytest.fail("git checkout must not apply a release overlay"),
    )

    assert cli.main(["update", "--yes", "--cpu", "--no-sync-preview"]) == 0
    assert calls == [("sync", "cpu")]
    output = capsys.readouterr().out
    assert "Git checkout detected" in output
    assert "dependencies are up to date" in output


def test_update_repairs_uv_again_after_overlay(env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch) -> None:
    """A release may raise required-version, so update must re-resolve uv after applying its bundle."""
    _, calls = env
    monkeypatch.setattr(cli.updater, "check_for_update", lambda root, **kw: _available_info())
    monkeypatch.setattr(
        cli.updater,
        "perform_update",
        lambda root, info: cli.updater.UpdateResult(True, "Updated to v2.0.0.", "1.0.0", "2.0.0"),
    )
    repairs: list[str | None] = []

    def fake_repair(root: Path, executable: str | None = None) -> str:
        repairs.append(executable)
        return "OLD_UV" if executable is None else "REPAIRED_UV"

    synced_with: list[str] = []
    monkeypatch.setattr(cli.uvbin, "ensure_compatible_uv", fake_repair)
    monkeypatch.setattr(
        cli.runner,
        "uv_sync",
        lambda uv, extra, **kw: synced_with.append(uv) or calls.append(("sync", extra)) or 0,
    )

    assert cli.main(["update", "--yes"]) == 0
    assert repairs == [None, "OLD_UV"]
    assert synced_with == ["REPAIRED_UV"]


def test_already_updated_install_repairs_uv_before_sync(
    env: tuple[Path, list],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A user whose bundle already landed self-heals on the next update-runtime or launch invocation."""
    repaired: list[bool] = []
    synced_with: list[str] = []
    monkeypatch.setattr(
        cli.uvbin,
        "ensure_compatible_uv",
        lambda root, executable=None: repaired.append(True) or "REPAIRED_UV",
    )
    monkeypatch.setattr(
        cli.runner,
        "uv_sync",
        lambda uv, extra, **kw: synced_with.append(uv) or 0,
    )

    assert cli.main(["sync"]) == 0
    assert repaired == [True]
    assert synced_with == ["REPAIRED_UV"]


def test_launch_auto_update_reconciles_deps_when_lock_changes(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A launch-time update that moves uv.lock must re-sync before running, not start on the old deps."""
    root, calls = env
    _make_venv(root)
    # Begin in sync: a lockfile and a matching stamp, so a plain launch would otherwise skip the sync.
    (root / "uv.lock").write_text("lock-old\n", encoding="utf-8")
    cli.paths.sync_stamp_file(root).write_text(cli.hashlib.sha256(b"lock-old\n").hexdigest(), encoding="utf-8")
    monkeypatch.setenv("HORDE_WORKER_AUTO_UPDATE", "auto")
    monkeypatch.setattr(cli.updater, "check_for_update", lambda r: _available_info())

    def fake_apply(r: Path, info: object) -> object:
        # Mimic a real overlay: a new lockfile lands and the sync stamp is invalidated.
        (root / "uv.lock").write_text("lock-new\n", encoding="utf-8")
        cli.updater._invalidate_sync_stamp(root)
        return cli.updater.UpdateResult(True, "Updated.", "1.0.0", "2.0.0")

    monkeypatch.setattr(cli.updater, "perform_update", fake_apply)
    assert cli.main(["launch", "terminal"]) == 0
    assert calls == [("sync", "cu126"), ("run", ["horde-worker"])]


def test_launch_auto_update_applies_before_sync(env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch) -> None:
    """With policy=auto, launch applies an available update, then proceeds to sync/run."""
    root, calls = env
    _make_venv(root)
    monkeypatch.setenv("HORDE_WORKER_AUTO_UPDATE", "auto")
    monkeypatch.setattr(cli.updater, "check_for_update", lambda r: _available_info())
    applied: list[bool] = []
    monkeypatch.setattr(
        cli.updater,
        "perform_update",
        lambda r, info: applied.append(True) or cli.updater.UpdateResult(True, "Updated.", "1.0.0", "2.0.0"),
    )
    assert cli.main(["launch", "terminal"]) == 0
    assert applied == [True]
    assert calls == [("run", ["horde-worker"])]


def test_launch_update_off_never_checks(env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch) -> None:
    """With policy=off (the fixture default), the launch path never calls the update check."""
    root, calls = env
    _make_venv(root)
    checked: list[bool] = []
    monkeypatch.setattr(cli.updater, "check_for_update", lambda r: checked.append(True) or _available_info())
    assert cli.main(["launch", "terminal"]) == 0
    assert checked == []


def test_update_refused_on_winget_install(
    env: tuple[Path, list],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`update` refuses to self-apply a winget-managed install (winget owns the version) and never checks."""
    _, calls = env
    monkeypatch.setattr(cli.updater, "resolve_install_method", lambda root=None: "winget")
    checked: list[bool] = []
    monkeypatch.setattr(cli.updater, "check_for_update", lambda root: checked.append(True) or _available_info())
    assert cli.main(["update", "--yes"]) == 1
    assert "winget upgrade" in capsys.readouterr().err
    assert checked == []  # gated before the network call
    assert calls == []  # nothing applied or synced


def test_launch_bows_out_of_self_update_on_dev_checkout(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a git checkout, launch never runs the self-updater (it would overlay the working tree)."""
    root, _ = env
    _make_venv(root)
    monkeypatch.setenv("HORDE_WORKER_AUTO_UPDATE", "auto")
    monkeypatch.setattr(cli.updater, "resolve_install_method", lambda root=None: "dev")
    checked: list[bool] = []
    monkeypatch.setattr(cli.updater, "check_for_update", lambda r: checked.append(True) or _available_info())
    assert cli.main(["launch", "terminal"]) == 0
    assert checked == []


def test_launch_warns_old_managed_install_to_refresh_preserved_launchers(
    env: tuple[Path, list],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A v18.0.1-style managed marker gets a non-blocking launcher migration instruction."""
    root, calls = env
    _make_venv(root)
    marker = root / "bin" / "install-info"
    marker.parent.mkdir()
    marker.write_text("method=one-line\nrepo=Haidra-Org/horde-worker-reGen\n", encoding="utf-8")

    assert cli.main(["launch", "web"]) == 0
    assert calls == [("run", ["horde-worker-web"])]
    assert "Launcher safety update available" in capsys.readouterr().err


def test_launch_skip_persists_and_suppresses_reoffer(env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch) -> None:
    """Answering 'skip' records the version and a later launch does not re-offer it."""
    root, _ = env
    _make_venv(root)
    state = root / ".update-state.json"
    monkeypatch.setattr(cli.updater.paths, "update_state_file", lambda root=None: state)
    monkeypatch.setenv("HORDE_WORKER_AUTO_UPDATE", "prompt")
    # Force the check to always be due so this exercises skip suppression, not the time throttle.
    monkeypatch.setattr(cli.updater, "should_check_now", lambda root: True)
    monkeypatch.setattr(cli.consent, "is_interactive", lambda: True)
    monkeypatch.setattr(cli.updater, "check_for_update", lambda r: _available_info())
    applied: list[bool] = []
    monkeypatch.setattr(
        cli.updater,
        "perform_update",
        lambda r, info: applied.append(True) or cli.updater.UpdateResult(True, "Updated.", "1.0.0", "2.0.0"),
    )

    monkeypatch.setattr("builtins.input", lambda prompt="": "skip")
    assert cli.main(["launch", "terminal"]) == 0
    assert applied == []  # the user skipped, so nothing was applied
    assert cli.updater.is_version_skipped(root, "v2.0.0") is True

    # A second launch must not re-prompt for the same version; a stray prompt would raise here.
    monkeypatch.setattr("builtins.input", lambda prompt="": (_ for _ in ()).throw(AssertionError("re-prompted")))
    assert cli.main(["launch", "terminal"]) == 0
    assert applied == []


def test_sync_writes_lock_stamp(env: tuple[Path, list]) -> None:
    """A successful sync records the lock it installed so later launches can detect staleness."""
    root, _ = env
    (root / "uv.lock").write_text("lock-v1", encoding="utf-8")
    assert cli.main(["sync"]) == 0
    assert (root / ".venv" / ".horde-sync-stamp").read_text(encoding="utf-8").strip() == cli._lock_fingerprint(root)


def test_preload_runs_download(env: tuple[Path, list]) -> None:
    """`preload` runs the model downloader."""
    root, calls = env
    _make_venv(root)
    assert cli.main(["preload"]) == 0
    assert calls == [("run", ["python", "-s", "download_models.py"])]


def test_install_writes_backend_syncs_no_launch(env: tuple[Path, list]) -> None:
    """`install --no-launch` detects+persists the backend and syncs, but does not start the worker."""
    root, calls = env
    assert cli.main(["install", "--no-launch"]) == 0
    assert backend.read_backend_file(root / "bin" / "backend") == "cu126"
    assert calls == [("sync", "cu126")]


def test_install_aborts_when_consent_declined(env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch) -> None:
    """Declining the consent gate aborts before any dependency sync."""
    _, calls = env
    monkeypatch.setattr(cli.consent, "ensure_consent", lambda **kw: False)
    assert cli.main(["install", "--no-launch"]) == 1
    assert calls == []


def test_sync_aborts_when_git_unavailable(env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch) -> None:
    """An unresolvable git (e.g. POSIX with no git) aborts the sync with a non-zero code."""
    _, calls = env
    monkeypatch.setattr(
        cli.gitbin,
        "ensure_git",
        lambda root=None, **kw: cli.gitbin.GitResolution(None, "missing", "install git"),
    )
    assert cli.main(["sync"]) == 1
    assert calls == []


def test_run_passthrough(env: tuple[Path, list]) -> None:
    """`run <command>` runs an arbitrary command in the venv via uv run --no-sync."""
    _, calls = env
    assert cli.main(["run", "python", "-s", "download_models.py"]) == 0
    assert calls == [("run", ["python", "-s", "download_models.py"])]


def test_bare_command_falls_back_to_run(env: tuple[Path, list]) -> None:
    """A bare command (old runtime.cmd contract, e.g. the Dockerfiles README) is treated as `run ...`."""
    _, calls = env
    assert cli.main(["python", "-s", "-m", "convert_config_to_env"]) == 0
    assert calls == [("run", ["python", "-s", "-m", "convert_config_to_env"])]


def test_amd_unsupported_aborts(env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch) -> None:
    """An AMD-on-Windows detection makes `detect` exit non-zero rather than silently choosing CPU."""
    monkeypatch.setattr(cli.detect, "describe_backend_selection", lambda **_: _decision("amd-unsupported"))
    assert cli.main(["detect"]) == 2


def test_env_override_beats_detection(env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch) -> None:
    """HORDE_WORKER_BACKEND=cpu lets an AMD user opt into the CPU build."""
    root, _ = env
    monkeypatch.setattr(cli.detect, "describe_backend_selection", lambda **_: _decision("amd-unsupported"))
    monkeypatch.setenv("HORDE_WORKER_BACKEND", "cpu")
    assert cli.main(["detect", "--write"]) == 0
    assert backend.read_backend_file(root / "bin" / "backend") == "cpu"


def test_sync_amd_windows_profile_uses_rocm_path(
    env: tuple[Path, list],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AMD Windows ROCm profile tokens bypass locked-extra validation and use the ad-hoc ROCm path."""
    _, calls = env

    def fake_rocm_sync(uv: str, *, token: str, **kw: object) -> int:
        calls.append(("rocm", token))
        return 0

    from worker_bootstrap import rocm

    monkeypatch.setattr(rocm, "sync_rocm", fake_rocm_sync)
    assert cli.main(["sync", "--backend", "rocm-windows"]) == 0
    assert calls == [("rocm", "rocm-windows")]


# --- installed torch build against the backend token (after a successful sync) ---------------------


@pytest.fixture(autouse=True)
def _unread_torch_version(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub the torch version probe to "unread" so tests do not spawn `uv run python -c import torch`."""
    monkeypatch.setattr(cli.runner, "query_torch_version", lambda uv, **kw: None)


@pytest.mark.parametrize(
    ("token", "torch_version", "expected"),
    [
        ("rocm-windows", "2.9.1+rocm7.2.1", cli._TorchBuildAgreement.MATCHES),
        ("rocm-windows", "2.9.1+cpu", cli._TorchBuildAgreement.CONTRADICTS),
        ("rocm-windows", "2.9.1", cli._TorchBuildAgreement.UNKNOWN),
        ("rocm", "2.9.1+cu130", cli._TorchBuildAgreement.CONTRADICTS),
        ("cu130", "2.12.0+cu130", cli._TorchBuildAgreement.MATCHES),
        ("cu130", "2.12.0+cpu", cli._TorchBuildAgreement.CONTRADICTS),
        ("cu130", "2.9.1+rocm7.2.1", cli._TorchBuildAgreement.CONTRADICTS),
        ("cpu", "2.12.0+cpu", cli._TorchBuildAgreement.UNKNOWN),
        ("cpu", "2.12.0+cu130", cli._TorchBuildAgreement.UNKNOWN),
        ("rocm-windows", None, cli._TorchBuildAgreement.UNKNOWN),
        ("cu130", None, cli._TorchBuildAgreement.UNKNOWN),
    ],
)
def test_compare_torch_build(token: str, torch_version: str | None, expected: cli._TorchBuildAgreement) -> None:
    """Only a CPU tag or the other GPU family's tag contradicts a GPU token. Any other unmatched case is unknown."""
    assert cli._compare_torch_build(token, torch_version) == expected


def _stub_rocm_sync(monkeypatch: pytest.MonkeyPatch, root: Path, torch_version: str | None) -> list[str]:
    """Make the ROCm sync succeed with *torch_version* installed, and return a record of prune calls."""
    from worker_bootstrap import rocm

    (root / "uv.lock").write_text("lock-current", encoding="utf-8")
    monkeypatch.setattr(rocm, "sync_rocm", lambda uv, **kw: 0)
    monkeypatch.setattr(cli.runner, "query_torch_version", lambda uv, **kw: torch_version)
    prunes: list[str] = []
    monkeypatch.setattr(cli, "_maybe_prune", lambda uv, root, options: prunes.append("prune"))
    return prunes


def test_rocm_sync_fails_when_cpu_torch_remains(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A ROCm sync whose venv ends with the CPU build fails, and does not prune or write the sync stamp."""
    root, _ = env
    prunes = _stub_rocm_sync(monkeypatch, root, "2.9.1+cpu")
    assert cli.main(["sync", "--backend", "rocm-windows"]) != 0
    err = capsys.readouterr().err
    assert "rocm-windows" in err
    assert "2.9.1+cpu" in err
    assert "Run the installer again" in err
    assert prunes == []
    assert not paths.sync_stamp_file(root).exists()


@pytest.mark.parametrize("torch_version", ["2.9.1+rocm7.2.1", "2.9.1", None])
def test_rocm_sync_succeeds_on_match_or_unknown(
    env: tuple[Path, list],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    torch_version: str | None,
) -> None:
    """With a ROCm build, or a version without a readable build tag, the sync completes and writes the stamp."""
    root, _ = env
    prunes = _stub_rocm_sync(monkeypatch, root, torch_version)
    assert cli.main(["sync", "--backend", "rocm-windows"]) == 0
    assert "ERROR" not in capsys.readouterr().err
    assert prunes == ["prune"]
    assert paths.sync_stamp_file(root).read_text(encoding="utf-8").strip() == cli._lock_fingerprint(root)


def test_locked_sync_warns_without_failing_on_contradicting_torch(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """When a locked token's venv holds another family's torch, the sync warns, succeeds and writes the stamp."""
    root, calls = env
    (root / "uv.lock").write_text("lock-current", encoding="utf-8")
    monkeypatch.setattr(cli.runner, "query_torch_version", lambda uv, **kw: "2.12.0+cpu")
    assert cli.main(["sync", "--backend", "cu130"]) == 0
    err = capsys.readouterr().err
    assert "WARNING" in err
    assert "2.12.0+cpu" in err
    assert calls == [("sync", "cu130")]
    assert paths.sync_stamp_file(root).read_text(encoding="utf-8").strip() == cli._lock_fingerprint(root)


# --- utilities-venv provisioning wire-in (after a successful sync) ---------------------------------


def _write_utilities_lock(root: Path, *, torch_version: str | None = None) -> None:
    """Write a stand-in utilities uv.lock so provisioning has a lock to sync from.

    The default body is valid minimal TOML: provisioning only needs a lock to exist. Passing
    *torch_version* writes a parseable lock carrying one ``torch`` entry, which is what the hold check reads.
    """
    lock = paths.utilities_lock_file(root)
    lock.parent.mkdir(parents=True, exist_ok=True)
    body = "version = 1\n"
    if torch_version is not None:
        body = f'[[package]]\nname = "torch"\nversion = "{torch_version}"\n'
    lock.write_text(body, encoding="utf-8")


def _install_main_env_torch(root: Path, version: str) -> None:
    """Record an installed torch in the fake main venv so the hold check has a version to compare."""
    site = paths.venv_dir(root) / "Lib" / "site-packages"
    site.mkdir(parents=True, exist_ok=True)
    (site / f"torch-{version}.dist-info").mkdir()


def test_sync_provisions_utilities_when_wanted_and_pinned(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A successful sync provisions the utilities venv when features are wanted and a pin exists."""
    root, _ = env
    _write_utilities_lock(root)
    provisioned: list[str] = []
    monkeypatch.setattr(
        cli.runner,
        "provision_utilities",
        lambda uv, *, backend_token, **kw: provisioned.append(backend_token),
    )
    assert cli.main(["sync"]) == 0
    assert provisioned == ["cu126"]


def test_sync_provisions_utilities_before_pruning_cache(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The utilities venv is built before `uv cache prune`, so it reuses the wheels the main sync fetched.

    `uv cache prune` reclaims the reusable unpacked wheels (torch and its multi-GB CUDA stack among them),
    and a venv's own hardlinks survive a prune but can no longer serve a fresh install. Pruning before the
    second venv is created would therefore force it to re-download torch; provisioning must come first so
    both environments share one download.
    """
    root, _ = env
    # Make the cache "owned" so the auto-prune actually fires (mirrors test_sync_prunes_only_when_cache_owned).
    monkeypatch.delenv("UV_CACHE_DIR", raising=False)
    monkeypatch.delenv("HORDE_WORKER_UV_CACHE_MODE", raising=False)
    _write_utilities_lock(root)
    order: list[str] = []
    monkeypatch.setattr(cli.runner, "provision_utilities", lambda *a, **k: order.append("provision"))
    monkeypatch.setattr(cli.runner, "uv_cache_prune", lambda uv, **kw: (order.append("prune"), (0, 0))[1])
    assert cli.main(["sync"]) == 0
    assert order == ["provision", "prune"]


def test_sync_warns_and_skips_when_full_backend_lock_is_missing(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A full backend whose utilities lock is absent warns (it should ship one) and provisions nothing.

    This is the broken-install signal: the default token (cu126) ships the utilities project by policy, so a
    missing lock means the tree never received requirements/utilities/ (the release-bundle omission this
    guards). It must be diagnosable, not a silent lane-disable, while never failing the completed worker sync.
    """
    _, _ = env
    called: list[bool] = []
    monkeypatch.setattr(cli.runner, "provision_utilities", lambda *a, **k: called.append(True))
    assert cli.main(["sync"]) == 0
    assert called == []
    err = capsys.readouterr().err
    assert "image-utilities lane is enabled" in err
    assert "dependency lock is missing" in err


def test_sync_skip_utilities_flag_suppresses_provision(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    """--skip-utilities suppresses provisioning even when it would otherwise run."""
    root, _ = env
    _write_utilities_lock(root)
    called: list[bool] = []
    monkeypatch.setattr(cli.runner, "provision_utilities", lambda *a, **k: called.append(True))
    assert cli.main(["sync", "--skip-utilities"]) == 0
    assert called == []


def test_sync_skip_utilities_env_suppresses_provision(env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch) -> None:
    """HORDE_WORKER_SKIP_UTILITIES=1 suppresses provisioning (the emergency env guard)."""
    root, _ = env
    _write_utilities_lock(root)
    monkeypatch.setenv("HORDE_WORKER_SKIP_UTILITIES", "1")
    called: list[bool] = []
    monkeypatch.setattr(cli.runner, "provision_utilities", lambda *a, **k: called.append(True))
    assert cli.main(["sync"]) == 0
    assert called == []


def test_sync_features_none_does_not_want_utilities(env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch) -> None:
    """HORDE_WORKER_FEATURES=none strips the feature set, so the utilities venv is not wanted."""
    root, _ = env
    _write_utilities_lock(root)
    monkeypatch.setenv("HORDE_WORKER_FEATURES", "none")
    called: list[bool] = []
    monkeypatch.setattr(cli.runner, "provision_utilities", lambda *a, **k: called.append(True))
    assert cli.main(["sync"]) == 0
    assert called == []


def test_sync_utilities_provision_failure_is_non_fatal(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A utilities-provision failure warns but never turns a completed worker sync into a failure."""
    root, calls = env
    _write_utilities_lock(root)

    def boom(uv: str, *, backend_token: str, **kw: object) -> None:
        raise utilities_env.UtilitiesProvisionError("could not create the utilities venv (exit code 2).")

    monkeypatch.setattr(cli.runner, "provision_utilities", boom)
    assert cli.main(["sync"]) == 0  # the worker sync succeeded; the utilities failure is post-success
    assert calls == [("sync", "cu126")]
    assert "could not create the utilities venv" in capsys.readouterr().err


def test_maybe_provision_lean_backend_missing_lock_is_silent(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A lean backend opted into a feature it ships no utilities lock for stays a quiet no-op (no warning).

    Unlike a full build, a lean backend (e.g. rocm) is not expected to ship a utilities lock, so an absent
    one is the benign "no pin published yet" case, not a broken install: provision nothing and say nothing.
    """
    root, _ = env
    monkeypatch.setenv("HORDE_WORKER_FEATURES", "controlnet")  # opts the lean backend into wanting the lane
    called: list[bool] = []
    monkeypatch.setattr(cli.runner, "provision_utilities", lambda *a, **k: called.append(True))
    options = cli._SyncOptions(
        preview=False,
        hold=False,
        confirm_threshold_bytes=0,
        headless_policy="proceed",
        prune=False,
        skip_utilities=False,
    )
    cli._maybe_provision_utilities("UV", root, "rocm", options)
    assert called == []
    assert capsys.readouterr().err == ""


def test_maybe_provision_defers_while_the_main_env_holds_an_older_torch(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A held main venv defers the utilities venv instead of fetching the declined torch a second time.

    The regenerated utilities lock pins the newer torch, so syncing it would download that torch for the lane
    while the worker stays on the held one: a second multi-GB copy, on a different build. Provisioning waits
    for the sync that takes the newer torch, and says so rather than leaving a stale lane unexplained.
    """
    root, _ = env
    _write_utilities_lock(root, torch_version="2.14.0+cu132")
    _install_main_env_torch(root, "2.12.1+cu132")
    called: list[bool] = []
    monkeypatch.setattr(cli.runner, "provision_utilities", lambda *a, **k: called.append(True))
    options = cli._SyncOptions(
        preview=False,
        hold=True,
        confirm_threshold_bytes=0,
        headless_policy="proceed",
        prune=False,
        skip_utilities=False,
    )

    cli._maybe_provision_utilities("UV", root, "cu132", options)

    assert called == []
    out = capsys.readouterr().out
    assert "2.12.1+cu132" in out
    assert "2.14.0+cu132" in out


def test_maybe_provision_runs_once_the_main_env_took_the_locked_torch(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The deferral ends by itself: a main venv on the pinned release provisions the lane as usual."""
    root, _ = env
    _write_utilities_lock(root, torch_version="2.14.0+cu132")
    _install_main_env_torch(root, "2.14.0+cu132")
    called: list[str] = []
    monkeypatch.setattr(
        cli.runner, "provision_utilities", lambda uv, *, backend_token, **kw: called.append(backend_token)
    )
    options = cli._SyncOptions(
        preview=False,
        hold=True,
        confirm_threshold_bytes=0,
        headless_policy="proceed",
        prune=False,
        skip_utilities=False,
    )

    cli._maybe_provision_utilities("UV", root, "cu132", options)

    assert called == ["cu132"]


# --- preview / hold / prune path (existing .venv, so the dry-run preview runs) ---------------------

_TORCH_BUMP_DRY_RUN = (
    " - torch==2.11.0+cu126\n + torch==2.12.1+cu126\n - torchvision==0.26.0\n + torchvision==0.27.1\n"
)


def _fake_preview(monkeypatch: pytest.MonkeyPatch, calls: list, *, dry_run_output: str, hold_feasible_rc: int) -> None:
    """Wire the dry-run preview: the normal dry-run returns *dry_run_output*; the held probe returns a rc."""
    monkeypatch.setattr(cli.runner, "uv_sync_dry_run", lambda uv, extra, **kw: (0, dry_run_output))

    def fake_held(uv: str, extra: str, *, dry_run: bool = False, **kw: object) -> int:
        if dry_run:
            return hold_feasible_rc
        calls.append(("held", extra))
        return 0

    monkeypatch.setattr(cli.runner, "uv_sync_held", fake_held)


def test_sync_preview_proceeds_full_when_no_torch_change(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a venv but no large upgrade in the dry-run, sync proceeds normally (locked)."""
    root, calls = env
    _make_venv(root)
    monkeypatch.setattr(cli.runner, "uv_sync_dry_run", lambda uv, extra, **kw: (0, " + somepkg==1.0.0\n"))
    assert cli.main(["sync"]) == 0
    assert calls == [("sync", "cu126")]


def test_sync_hold_takes_held_path_for_optional_upgrade(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    """--hold-torch on a resolvable (optional) torch bump runs the held sync, not the locked one."""
    root, calls = env
    _make_venv(root)
    _fake_preview(monkeypatch, calls, dry_run_output=_TORCH_BUMP_DRY_RUN, hold_feasible_rc=0)
    assert cli.main(["sync", "--hold-torch"]) == 0
    assert calls == [("held", "cu126")]


def test_sync_hold_refused_when_upgrade_mandatory(env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch) -> None:
    """When the held dry-run cannot resolve, the upgrade is mandatory: the normal locked sync runs."""
    root, calls = env
    _make_venv(root)
    _fake_preview(monkeypatch, calls, dry_run_output=_TORCH_BUMP_DRY_RUN, hold_feasible_rc=1)
    assert cli.main(["sync", "--hold-torch"]) == 0
    assert calls == [("sync", "cu126")]  # forced full upgrade, never the held path


def test_sync_hold_defers_the_utilities_venv(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A held sync covers both environments: the utilities venv is not synced onto the declined torch.

    One hold, one download: the lane has to wait for the sync that takes the newer torch, otherwise the
    update the operator asked to make cheap would pull the multi-GB torch anyway, for the second venv.
    """
    root, calls = env
    _make_venv(root)
    _install_main_env_torch(root, "2.12.1+cu126")
    _write_utilities_lock(root, torch_version="2.14.0+cu126")
    _fake_preview(monkeypatch, calls, dry_run_output=_TORCH_BUMP_DRY_RUN, hold_feasible_rc=0)
    provisioned: list[bool] = []
    monkeypatch.setattr(cli.runner, "provision_utilities", lambda *a, **k: provisioned.append(True))

    assert cli.main(["sync", "--hold-torch"]) == 0

    assert calls == [("held", "cu126")]
    assert provisioned == []
    assert "The image-utilities environment was not installed" in capsys.readouterr().out


def test_sync_prunes_only_when_cache_owned(env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch) -> None:
    """Auto-prune fires for the owned isolated cache but never in shared mode."""
    root, _ = env
    pruned: list[bool] = []
    monkeypatch.setattr(cli.runner, "uv_cache_prune", lambda uv, **kw: pruned.append(True) or (0, 0))

    monkeypatch.delenv("UV_CACHE_DIR", raising=False)
    monkeypatch.delenv("HORDE_WORKER_UV_CACHE_MODE", raising=False)
    assert cli.main(["sync"]) == 0
    assert pruned == [True]  # owned (isolated default) => pruned

    pruned.clear()
    monkeypatch.setenv("HORDE_WORKER_UV_CACHE_MODE", "shared")
    assert cli.main(["sync"]) == 0
    assert pruned == []  # shared cache is never auto-pruned

    pruned.clear()
    monkeypatch.delenv("HORDE_WORKER_UV_CACHE_MODE", raising=False)
    assert cli.main(["sync", "--no-prune"]) == 0
    assert pruned == []  # explicitly disabled


def test_sync_prune_timeout_is_non_fatal(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A stalled/timed-out prune still leaves the install reported as success, with an honest skip note."""
    root, _ = env
    monkeypatch.setattr(cli.runner, "uv_cache_prune", lambda uv, **kw: (cli.runner.PRUNE_TIMED_OUT, 0))
    monkeypatch.delenv("UV_CACHE_DIR", raising=False)
    monkeypatch.delenv("HORDE_WORKER_UV_CACHE_MODE", raising=False)

    assert cli.main(["sync"]) == 0  # install succeeded; cleanup failure must not change that
    err = capsys.readouterr().err
    assert "Cache cleanup timed out" in err


# --- provenance, re-pick on update, and mixed cards -------------------------------------------------------

_SOURCE = backend.BackendSource


def _all_builds_pyproject(root: Path) -> None:
    """Lock every CUDA build, so a re-pick to cu132 validates."""
    (root / "pyproject.toml").write_text(
        '[project.optional-dependencies]\ncu126 = ["torch"]\ncu130 = ["torch"]\ncu132 = ["torch"]\ncpu = ["torch"]\n',
        encoding="utf-8",
    )


def _real_detection(monkeypatch: pytest.MonkeyPatch, *, driver: tuple[int, int], gpus: detect.GpuQuery) -> None:
    """Run the real detection over one stubbed driver ceiling and one stubbed GPU reading."""
    monkeypatch.setattr(cli.detect, "describe_backend_selection", _REAL_DESCRIBE_BACKEND_SELECTION)
    monkeypatch.setattr(cli.detect, "_nvidia_present", lambda: True)
    monkeypatch.setattr(cli.detect, "_nvidia_smi_path", lambda: "nvidia-smi")
    monkeypatch.setattr(cli.detect, "_nvidia_cuda_version", lambda: driver)
    monkeypatch.setattr(cli.detect, "_nvidia_gpu_query", lambda: gpus)


def _breadcrumb(root: Path) -> dict:
    """The parsed bin/backend-decision.json."""
    return json.loads(paths.backend_decision_file(root).read_text(encoding="utf-8"))


def _persist(root: Path, token: str, source: backend.BackendSource) -> None:
    """Persist a bin/backend token with its provenance, as an earlier install would have."""
    cli._persist_backend(root, backend.InstallRecord(token=token, source=source))


def _interactive(monkeypatch: pytest.MonkeyPatch, answers: list[str]) -> None:
    """Make the run interactive and feed the answers to the prompts in order. A further prompt raises EOFError.

    The prompt helpers bind ``input`` as a default argument, so the answers are fed through stdin.
    """
    monkeypatch.setattr(cli.consent, "is_interactive", lambda: True)
    monkeypatch.setattr(cli.consent, "consent_env_var", lambda: None)
    monkeypatch.setattr("sys.stdin", io.StringIO("".join(f"{answer}\n" for answer in answers)))


def test_sync_repicks_detected_cu126_when_driver_allows_cu132(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A detection-derived cu126 moves to the newest build the live driver and card allow, with the reason."""
    root, calls = env
    _all_builds_pyproject(root)
    _persist(root, "cu126", _SOURCE.DETECTED)
    _real_detection(monkeypatch, driver=(13, 3), gpus=_gpus((8, 9)))
    assert cli.main(["sync"]) == 0
    assert calls == [("sync", "cu132")]
    assert backend.read_backend_file(root / "bin" / "backend") == "cu132"
    install = _breadcrumb(root)["install"]
    assert (install["final_token"], install["source"], install["replaced_token"]) == ("cu132", "detected", "cu126")
    assert "now allows cu132" in install["reason"]
    assert "Changing the torch build from cu126 to cu132" in capsys.readouterr().out


@pytest.mark.parametrize("source", [_SOURCE.CLI, _SOURCE.ENV, _SOURCE.INTERACTIVE, _SOURCE.FILE])
def test_sync_keeps_an_explicit_token(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch, source: backend.BackendSource
) -> None:
    """A persisted token chosen by flag, environment, prompt or hand stays as chosen."""
    root, calls = env
    _all_builds_pyproject(root)
    _persist(root, "cu126", source)
    _real_detection(monkeypatch, driver=(13, 3), gpus=_gpus((8, 9)))
    assert cli.main(["sync"]) == 0
    assert calls == [("sync", "cu126")]
    assert backend.read_backend_file(root / "bin" / "backend") == "cu126"


def test_sync_env_override_is_never_repicked(env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch) -> None:
    """HORDE_WORKER_BACKEND wins over a detection-derived file token and is not replaced by the live pick."""
    root, calls = env
    _all_builds_pyproject(root)
    _persist(root, "cu130", _SOURCE.DETECTED)
    monkeypatch.setenv("HORDE_WORKER_BACKEND", "cu126")
    _real_detection(monkeypatch, driver=(13, 3), gpus=_gpus((8, 9)))
    assert cli.main(["sync"]) == 0
    assert calls == [("sync", "cu126")]
    assert backend.read_backend_file(root / "bin" / "backend") == "cu130"


def test_sync_keeps_cu130_when_the_driver_ceiling_is_unreadable(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A detection-derived CUDA 13 install is not downgraded when the driver ceiling cannot be read."""
    root, calls = env
    _all_builds_pyproject(root)
    _persist(root, "cu130", _SOURCE.DETECTED)
    _real_detection(monkeypatch, driver=(0, 0), gpus=_gpus((8, 9)))
    assert cli.main(["sync"]) == 0
    assert calls == [("sync", "cu130")]
    assert backend.read_backend_file(root / "bin" / "backend") == "cu130"


def test_sync_returns_to_cu126_when_the_driver_no_longer_supports_cu130(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A detection-derived cu130 follows a driver whose ceiling dropped back to CUDA 12."""
    root, calls = env
    _all_builds_pyproject(root)
    _persist(root, "cu130", _SOURCE.DETECTED)
    _real_detection(monkeypatch, driver=(12, 8), gpus=_gpus((8, 9)))
    assert cli.main(["sync"]) == 0
    assert calls == [("sync", "cu126")]
    install = _breadcrumb(root)["install"]
    assert "no longer supports cu130" in install["reason"]


def test_sync_repicks_a_cuda_token_with_no_provenance(env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch) -> None:
    """An install from before provenance was recorded counts its CUDA token as detected."""
    root, calls = env
    _all_builds_pyproject(root)
    backend.write_backend_file(root / "bin" / "backend", "cu126")
    _real_detection(monkeypatch, driver=(13, 3), gpus=_gpus((8, 9)))
    assert cli.main(["sync"]) == 0
    assert calls == [("sync", "cu132")]
    assert _breadcrumb(root)["install"]["source"] == "detected"


def test_sync_keeps_a_cpu_token_with_no_provenance(env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch) -> None:
    """A persisted cpu with no provenance beside a detected GPU was deliberate and is not re-picked."""
    root, calls = env
    _all_builds_pyproject(root)
    backend.write_backend_file(root / "bin" / "backend", "cpu")
    _real_detection(monkeypatch, driver=(13, 3), gpus=_gpus((8, 9)))
    assert cli.main(["sync"]) == 0
    assert calls == [("sync", "cpu")]
    assert backend.read_backend_file(root / "bin" / "backend") == "cpu"


def test_cancelled_repick_leaves_the_recorded_build(env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch) -> None:
    """The re-pick goes through the large-download confirmation, and a cancel does not change the record."""
    root, calls = env
    _all_builds_pyproject(root)
    _make_venv(root)
    _persist(root, "cu126", _SOURCE.DETECTED)
    _real_detection(monkeypatch, driver=(13, 3), gpus=_gpus((8, 9)))
    _fake_preview(
        monkeypatch,
        calls,
        dry_run_output=" - torch==2.12.0+cu126\n + torch==2.12.0+cu132\n",
        hold_feasible_rc=0,
    )
    _switch_preview(monkeypatch, installed="cu126", offered="cu132")
    _interactive(monkeypatch, ["c"])
    # The switch is declined, so the lock is synced on the installed build and the command succeeds.
    assert cli.main(["sync"]) == 0
    assert calls == [("sync", "cu126")]
    assert backend.read_backend_file(root / "bin" / "backend") == "cu126"
    assert _breadcrumb(root)["install"]["source"] == "detected"
    assert _breadcrumb(root)["install"]["replaced_token"] is None


def _installed_torch(root: Path, version: str) -> None:
    """Leave a torch dist-info in the fake venv so the sync preview can read the installed build."""
    (root / ".venv" / "Lib" / "site-packages" / f"torch-{version}.dist-info").mkdir(parents=True)


def _switch_preview(monkeypatch: pytest.MonkeyPatch, *, installed: str, offered: str) -> None:
    """Make the dry-run show a torch build switch for ``offered`` and no large change for ``installed``."""

    def fake_dry_run(uv: str, extra: str, **kw: object) -> tuple[int, str]:
        if extra == offered:
            return 0, f" - torch==2.12.0+{installed}\n + torch==2.12.0+{offered}\n"
        return 0, " + somepkg==1.0.0\n"

    monkeypatch.setattr(cli.runner, "uv_sync_dry_run", fake_dry_run)


def test_held_build_switch_is_declined(env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch) -> None:
    """Holding torch across a build switch would still download the new build, so the hold declines the switch."""
    root, calls = env
    _all_builds_pyproject(root)
    _make_venv(root)
    _installed_torch(root, "2.12.0+cu126")
    _persist(root, "cu126", _SOURCE.DETECTED)
    _real_detection(monkeypatch, driver=(13, 3), gpus=_gpus((8, 9)))
    _fake_preview(
        monkeypatch,
        calls,
        dry_run_output=" - torch==2.12.0+cu126\n + torch==2.12.0+cu132\n",
        hold_feasible_rc=0,
    )
    _switch_preview(monkeypatch, installed="cu126", offered="cu132")
    _interactive(monkeypatch, ["h"])
    assert cli.main(["sync"]) == 0
    assert calls == [("sync", "cu126")]
    assert backend.read_backend_file(root / "bin" / "backend") == "cu126"


def test_headless_hold_policy_keeps_the_installed_build_and_syncs(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A service install with the hold policy does not stall on a re-pick, and the lock installs on the old build."""
    root, calls = env
    _all_builds_pyproject(root)
    _make_venv(root)
    _installed_torch(root, "2.12.0+cu126")
    _persist(root, "cu126", _SOURCE.DETECTED)
    _real_detection(monkeypatch, driver=(13, 3), gpus=_gpus((8, 9)))
    _fake_preview(
        monkeypatch,
        calls,
        dry_run_output=" - torch==2.12.0+cu126\n + torch==2.12.0+cu132\n",
        hold_feasible_rc=0,
    )
    _switch_preview(monkeypatch, installed="cu126", offered="cu132")
    monkeypatch.setattr(cli.consent, "is_interactive", lambda: False)
    monkeypatch.setenv("HORDE_WORKER_SYNC_HEADLESS_POLICY", "hold")
    assert cli.main(["sync"]) == 0
    assert calls == [("sync", "cu126")]
    assert backend.read_backend_file(root / "bin" / "backend") == "cu126"


def test_launch_declined_repick_starts_on_the_installed_build(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A launch offers the newer build once, and declining it starts the worker on the installed build.

    The installed build still runs the card, so a declined download is not a failure. The GPU-check stamp
    then covers this lock, cards and driver, so the next launch starts without asking again. ``update``
    always offers the switch again.
    """
    root, calls = env
    _all_builds_pyproject(root)
    _in_sync_venv(root)
    _installed_torch(root, "2.12.0+cu126")
    _persist(root, "cu126", _SOURCE.DETECTED)
    _real_detection(monkeypatch, driver=(13, 3), gpus=_gpus((8, 9)))
    monkeypatch.setattr(cli.runner, "query_torch_arch_list", lambda uv, **kw: ["sm_80", "sm_90"])
    _fake_preview(
        monkeypatch,
        calls,
        dry_run_output=" - torch==2.12.0+cu126\n + torch==2.12.0+cu132\n",
        hold_feasible_rc=0,
    )
    _switch_preview(monkeypatch, installed="cu126", offered="cu132")
    _interactive(monkeypatch, ["c"])
    assert cli.main(["launch", "terminal"]) == 0
    # The declined switch still syncs the lock on the installed build, then the worker starts.
    assert calls == [("sync", "cu126"), ("run", ["horde-worker"])]
    assert backend.read_backend_file(root / "bin" / "backend") == "cu126"
    assert cli.paths.gpu_check_stamp_file(root).is_file()
    assert "Keeping the installed cu126 build" in capsys.readouterr().out

    # The stamp covers this driver and card set, so a second launch starts without asking again (an unexpected
    # prompt would read the exhausted stdin and raise EOFError).
    calls.clear()
    assert cli.main(["launch", "terminal"]) == 0
    assert calls == [("run", ["horde-worker"])]

    # `update` is the explicit act and offers the switch again. Accepting it installs and records cu132.
    calls.clear()
    current = cli.updater.UpdateInfo(
        current="18.0.2", latest="v18.0.2", available=False, bundle_url=None, checksums_url=None
    )
    monkeypatch.setattr(cli.updater, "check_for_update", lambda root, **kw: current)
    _interactive(monkeypatch, ["u"])
    assert cli.main(["update"]) == 0
    assert ("sync", "cu132") in calls
    assert backend.read_backend_file(root / "bin" / "backend") == "cu132"


def test_install_records_the_token_source(env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch) -> None:
    """`install` records whether the token came from detection, a flag or the CPU prompt."""
    root, _ = env
    _all_builds_pyproject(root)
    _real_detection(monkeypatch, driver=(13, 3), gpus=_gpus((8, 9)))
    assert cli.main(["install", "--no-launch"]) == 0
    assert _breadcrumb(root)["install"]["source"] == "detected"

    assert cli.main(["install", "--no-launch", "--cu126"]) == 0
    assert _breadcrumb(root)["install"]["source"] == "cli"
    assert backend.read_backend_file(root / "bin" / "backend") == "cu126"

    _interactive(monkeypatch, ["c"])
    assert cli.main(["install", "--no-launch"]) == 0
    assert _breadcrumb(root)["install"]["source"] == "interactive"
    assert backend.read_backend_file(root / "bin" / "backend") == "cpu"


def test_interactive_install_asks_the_mixed_card_policy_once(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cards that need different builds prompt once, and the answer sets the build and is recorded."""
    root, calls = env
    _all_builds_pyproject(root)
    _real_detection(monkeypatch, driver=(13, 3), gpus=_gpus((6, 1), (12, 0)))
    # The policy prompt, then the CPU-or-GPU prompt. The sync must not ask again.
    _interactive(monkeypatch, ["l", "g"])
    assert cli.main(["install", "--no-launch"]) == 0
    assert calls == [("sync", "cu126")]
    assert _breadcrumb(root)["mixed_cards"]["policy"] == "lowest"
    assert _breadcrumb(root)["detect"]["mixed_card_policy"] == "lowest"


def test_recorded_policy_applies_to_later_detections(env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch) -> None:
    """A recorded policy applies to a later re-pick without asking again."""
    root, calls = env
    _all_builds_pyproject(root)
    _persist(root, "cu126", _SOURCE.DETECTED)
    cli._write_breadcrumb_entry(root, "mixed_cards", {"policy": "highest"})
    _real_detection(monkeypatch, driver=(13, 3), gpus=_gpus((6, 1), (7, 5)))
    _interactive(monkeypatch, [])
    assert cli.main(["sync"]) == 0
    # The default (all) would keep cu126 for the Pascal card, and the recorded highest policy moves to cu132.
    assert calls == [("sync", "cu132")]


def test_uniform_box_neither_prompts_nor_records_a_policy(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Identical cards do not prompt for a policy or record one."""
    root, calls = env
    _all_builds_pyproject(root)
    _real_detection(monkeypatch, driver=(13, 3), gpus=_gpus((8, 6), (8, 6)))
    _interactive(monkeypatch, ["g"])
    assert cli.main(["install", "--no-launch"]) == 0
    assert calls == [("sync", "cu132")]
    assert "mixed_cards" not in _breadcrumb(root)
    assert _breadcrumb(root)["detect"]["mixed_card_policy"] is None


def test_headless_mixed_box_warns_about_the_card_left_without_kernels(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With no build for every card, a headless run installs for the highest card and warns about the other."""
    root, calls = env
    _all_builds_pyproject(root)
    _real_detection(monkeypatch, driver=(13, 3), gpus=_gpus((6, 1), (12, 0)))
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert cli.main(["sync"]) == 0
    assert calls == [("sync", "cu132")]
    err = capsys.readouterr().err
    assert "a single PyTorch build cannot run every NVIDIA card" in err
    assert "compute capability 6.1" in err
    assert "mixed_cards" not in _breadcrumb(root)


# --- end to end over a stubbed nvidia-smi ---------------------------------------------------------------------

_UMD_HEADER = "| NVIDIA-SMI 610.88                 KMD Version: 610.88        CUDA UMD Version: 13.3     |\n"
_FAKE_SMI = "nvidia-smi-stub"


def _fake_nvidia_smi(monkeypatch: pytest.MonkeyPatch, *, header: str, query: str) -> list[list[str]]:
    """Stub nvidia-smi to print *header* (bare call) or *query* (any arguments), and return the recorded calls."""
    invocations: list[list[str]] = []
    real_run = subprocess.run

    def fake_run(command: list[str], *args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        if not command or command[0] != _FAKE_SMI:
            return real_run(command, *args, **kwargs)
        invocations.append(list(command[1:]))
        stdout = header if len(command) == 1 else query
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(cli.detect.subprocess, "run", fake_run)
    monkeypatch.setattr(cli.detect, "_nvidia_smi_path", lambda: _FAKE_SMI)
    monkeypatch.setattr(cli.detect, "describe_backend_selection", _REAL_DESCRIBE_BACKEND_SELECTION)
    monkeypatch.setattr(cli.detect, "_nvidia_gpu_query", _REAL_NVIDIA_GPU_QUERY)
    return invocations


def test_fresh_install_on_a_umd_header_driver_records_cu132(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A driver that prints only "CUDA UMD Version" installs cu132 and records it as detected."""
    root, calls = env
    _all_builds_pyproject(root)
    _fake_nvidia_smi(monkeypatch, header=_UMD_HEADER, query="8.9, 610.88\n")
    assert cli.main(["install", "--no-launch"]) == 0
    assert calls == [("sync", "cu132")]
    assert backend.read_backend_file(root / "bin" / "backend") == "cu132"
    recorded = _breadcrumb(root)
    assert (recorded["install"]["final_token"], recorded["install"]["source"]) == ("cu132", "detected")
    assert recorded["detect"]["driver_cuda_version"] == "13.3"


def test_launch_switches_a_stale_cu126_install_and_then_stops_probing(
    env: tuple[Path, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A launch finds a no-provenance cu126 on a newer driver, switches it, and later launches read nvidia-smi once."""
    root, calls = env
    _all_builds_pyproject(root)
    _in_sync_venv(root)
    backend.write_backend_file(root / "bin" / "backend", "cu126")
    monkeypatch.setenv("HORDE_WORKER_SYNC_PREVIEW", "0")
    invocations = _fake_nvidia_smi(monkeypatch, header=_UMD_HEADER, query="8.9, 610.88\n")

    assert cli.main(["launch", "terminal"]) == 0
    assert calls == [("sync", "cu132"), ("run", ["horde-worker"])]
    install = _breadcrumb(root)["install"]
    assert (install["final_token"], install["source"], install["replaced_token"]) == ("cu132", "detected", "cu126")
    assert "now allows cu132" in install["reason"]

    # The next launch verifies the new build and stamps the check, and the one after reads only the GPU query.
    calls.clear()
    assert cli.main(["launch", "terminal"]) == 0
    assert calls == [("run", ["horde-worker"])]
    invocations.clear()
    assert cli.main(["launch", "terminal"]) == 0
    assert invocations == [["--query-gpu=compute_cap,driver_version", "--format=csv,noheader"]]
