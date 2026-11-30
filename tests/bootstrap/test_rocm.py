"""Unit tests for ad-hoc ROCm dependency installation profiles."""

from __future__ import annotations

import contextlib
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from email.message import Message
from pathlib import Path

import pytest

from worker_bootstrap import detect, rocm

_WINDOWS_DIRECTORY = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/"
_WINDOWS_FILE_NAMES = (
    "rocm_sdk_core-7.2.1-py3-none-win_amd64.whl",
    "rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl",
    "rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl",
    "rocm-7.2.1.tar.gz",
    "torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl",
    "torchvision-0.24.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl",
    "torchaudio-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl",
)
_WINDOWS_VARIABLES = ("HORDE_WORKER_ROCM_WINDOWS_VERSION", "HORDE_WORKER_ROCM_WINDOWS_BASE")

Calls = list[tuple[str, object]]
Opener = Callable[..., contextlib.AbstractContextManager[object]]


def _write_pyproject(root: Path) -> None:
    """Write the minimal pyproject needed by the base cpu sync."""
    (root / "pyproject.toml").write_text(
        '[project.optional-dependencies]\ncpu = ["torch"]\n',
        encoding="utf-8",
    )


def _write_go_fast_script(root: Path) -> Path:
    """Write an empty go-fast script where ``sync_rocm`` looks for it and return its path."""
    amd_go_fast = root / "horde_worker_regen" / "amd_go_fast" / "install_amd_go_fast.sh"
    amd_go_fast.parent.mkdir(parents=True)
    amd_go_fast.write_text("", encoding="utf-8")
    return amd_go_fast


def _fake_runner(monkeypatch: pytest.MonkeyPatch, *, pip_rc: int = 0) -> Calls:
    """Replace the uv runner calls with recorders and return the shared call log."""
    calls: Calls = []
    monkeypatch.setattr(rocm.runner, "uv_sync", lambda uv, extra, **kw: calls.append(("sync", extra)) or 0)
    monkeypatch.setattr(rocm.runner, "run_uv", lambda uv, args, **kw: calls.append(("pip", args)) or pip_rc)
    monkeypatch.setattr(rocm.runner, "uv_run", lambda uv, command, **kw: calls.append(("run", command)) or 0)
    monkeypatch.setattr(rocm, "_patch_wsl_libhsa", lambda root: None)
    return calls


def _recording_opener(requested: list[urllib.request.Request], fail: Callable[[str], None] | None = None) -> Opener:
    """Return an opener that records each request and calls *fail* with its URL before succeeding."""

    @contextlib.contextmanager
    def opener(request: urllib.request.Request, *, timeout: float) -> Iterator[object]:
        requested.append(request)
        if fail is not None:
            fail(request.full_url)
        yield object()

    return opener


def _windows_urls(directory: str = _WINDOWS_DIRECTORY) -> list[str]:
    """Return the 7.2.1 overlay URLs under *directory* in manifest order."""
    return [f"{directory}{file_name}" for file_name in _WINDOWS_FILE_NAMES]


def test_linux_rocm_install_keeps_stable_overlay_shape(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The generic Linux ROCm profile keeps the stable PyTorch ROCm index and triton sidecar."""
    _write_pyproject(tmp_path)
    calls = _fake_runner(monkeypatch)
    amd_go_fast = _write_go_fast_script(tmp_path)

    def refuse_network(
        request: urllib.request.Request, *, timeout: float
    ) -> contextlib.AbstractContextManager[object]:
        raise AssertionError("the Linux profile does not check reachability")

    assert rocm.sync_rocm("UV", root=tmp_path, token=detect.ROCM, opener=refuse_network) == 0

    assert calls == [
        ("sync", "cpu"),
        (
            "pip",
            [
                "pip",
                "install",
                "--reinstall",
                "torch==2.9.1",
                "torchvision",
                "torchaudio",
                "pytorch-triton-rocm",
                "--extra-index-url",
                "https://download.pytorch.org/whl/rocm6.4",
            ],
        ),
        ("pip", ["pip", "uninstall", "pynvml", "nvidia-ml-py"]),
        # The resolved uv is handed to the script so its own `uv pip` calls never reach a system uv.
        ("run", [str(amd_go_fast), "UV"]),
    ]


def test_windows_rocm_profile_installs_manifest_urls(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The Windows profile checks then installs the seven 7.2.1 files in manifest order, and skips go-fast."""
    _write_pyproject(tmp_path)
    calls = _fake_runner(monkeypatch)
    _write_go_fast_script(tmp_path)
    requested: list[urllib.request.Request] = []

    rc = rocm.sync_rocm("UV", root=tmp_path, token=detect.ROCM_WINDOWS, opener=_recording_opener(requested))

    assert rc == 0
    assert [request.full_url for request in requested] == _windows_urls()
    assert {request.get_method() for request in requested} == {"HEAD"}
    assert calls == [
        ("sync", "cpu"),
        ("pip", ["pip", "install", "--reinstall", *_windows_urls()]),
        ("pip", ["pip", "uninstall", "pynvml", "nvidia-ml-py"]),
    ]


def test_windows_manifest_accessor_lists_every_record_url() -> None:
    """The public accessor returns every manifest release with the URLs of its files."""
    releases = rocm.windows_rocm_releases()

    assert [release.rocm_version for release in releases] == ["7.2.1"]
    assert list(releases[0].urls()) == _windows_urls()


def test_windows_base_override_keeps_file_names(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A base override replaces the directory and keeps the record's file names."""
    _write_pyproject(tmp_path)
    calls = _fake_runner(monkeypatch)
    monkeypatch.setenv("HORDE_WORKER_ROCM_WINDOWS_BASE", "https://mirror.example/rocm")
    requested: list[urllib.request.Request] = []

    rc = rocm.sync_rocm("UV", root=tmp_path, token=detect.ROCM_GFX120X, opener=_recording_opener(requested))

    assert rc == 0
    mirror_urls = _windows_urls("https://mirror.example/rocm/")
    assert [request.full_url for request in requested] == mirror_urls
    assert calls[1] == ("pip", ["pip", "install", "--reinstall", *mirror_urls])


def test_windows_unknown_version_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An unknown version stops the install before any request or sync, and the message lists the known versions."""
    _write_pyproject(tmp_path)
    calls = _fake_runner(monkeypatch)
    monkeypatch.setenv("HORDE_WORKER_ROCM_WINDOWS_VERSION", "9.9.9")
    requested: list[urllib.request.Request] = []

    rc = rocm.sync_rocm("UV", root=tmp_path, token=detect.ROCM_WINDOWS, opener=_recording_opener(requested))

    assert rc != 0
    assert calls == []
    assert requested == []
    output = capsys.readouterr().out
    assert "9.9.9" in output
    assert "Known versions: 7.2.1" in output
    assert "9.9.9-" not in output


def test_windows_missing_file_stops_before_base_sync(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """After a 404 the install stops before the base sync. The message lists the file, directory and variables."""
    _write_pyproject(tmp_path)
    calls = _fake_runner(monkeypatch)
    requested: list[urllib.request.Request] = []

    def fail_devel(url: str) -> None:
        if "rocm_sdk_devel" in url:
            raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=Message(), fp=None)

    rc = rocm.sync_rocm(
        "UV", root=tmp_path, token=detect.ROCM_WINDOWS, opener=_recording_opener(requested, fail_devel)
    )

    assert rc != 0
    assert calls == []
    assert len(requested) == len(_WINDOWS_FILE_NAMES)
    output = capsys.readouterr().out
    assert "rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl" in output
    assert "rocm_sdk_core" not in output
    assert _WINDOWS_DIRECTORY in output
    for variable in _WINDOWS_VARIABLES:
        assert variable in output


def test_windows_timeout_warns_and_proceeds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A timeout prints one warning line and the install proceeds."""
    _write_pyproject(tmp_path)
    calls = _fake_runner(monkeypatch)
    requested: list[urllib.request.Request] = []

    def time_out(url: str) -> None:
        raise TimeoutError("timed out")

    rc = rocm.sync_rocm("UV", root=tmp_path, token=detect.ROCM_WINDOWS, opener=_recording_opener(requested, time_out))

    assert rc == 0
    assert calls[0] == ("sync", "cpu")
    assert calls[1] == ("pip", ["pip", "install", "--reinstall", *_windows_urls()])
    warning_lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("WARNING")]
    assert len(warning_lines) == 1
    assert "TimeoutError" in warning_lines[0]


def test_windows_overlay_failure_message_lists_windows_variables(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The message for a failed Windows overlay lists the Windows variables and reports CPU torch."""
    _write_pyproject(tmp_path)
    calls = _fake_runner(monkeypatch, pip_rc=1)
    requested: list[urllib.request.Request] = []

    rc = rocm.sync_rocm("UV", root=tmp_path, token=detect.ROCM_WINDOWS, opener=_recording_opener(requested))

    assert rc == 1
    assert calls == [("sync", "cpu"), ("pip", ["pip", "install", "--reinstall", *_windows_urls()])]
    output = capsys.readouterr().out
    for variable in _WINDOWS_VARIABLES:
        assert variable in output
    assert "CPU build of torch" in output
    assert "HORDE_WORKER_ROCM_INDEX" not in output


def test_release_check_fails_only_on_a_missing_file(capsys: pytest.CaptureFixture[str]) -> None:
    """The manifest check returns 1 for a missing file and 0 when a file is unconfirmed but not missing."""

    def fail_missing(url: str) -> None:
        if "torchaudio" in url:
            raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=Message(), fp=None)

    def fail_timeout(url: str) -> None:
        raise TimeoutError("timed out")

    assert rocm.check_windows_releases(opener=_recording_opener([])) == 0
    assert "OK: ROCm 7.2.1, 7 files" in capsys.readouterr().out

    assert rocm.check_windows_releases(opener=_recording_opener([], fail_missing)) == 1
    assert "MISSING: ROCm 7.2.1 torchaudio-2.9.1+rocm7.2.1-cp312-cp312-win_amd64.whl" in capsys.readouterr().out

    assert rocm.check_windows_releases(opener=_recording_opener([], fail_timeout)) == 0
    assert "UNCONFIRMED: ROCm 7.2.1, 7 files (TimeoutError)" in capsys.readouterr().out


def _write_sync_stamp(root: Path) -> Path:
    """Write a sync stamp as an earlier successful sync leaves it and return its path."""
    stamp = rocm.paths.sync_stamp_file(root)
    stamp.parent.mkdir(parents=True)
    stamp.write_text("earlier-lock-fingerprint", encoding="utf-8")
    return stamp


def test_failed_overlay_clears_the_sync_stamp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A failed overlay deletes the stamp, so the next launch syncs again and does not run on CPU torch."""
    _write_pyproject(tmp_path)
    stamp = _write_sync_stamp(tmp_path)
    _fake_runner(monkeypatch, pip_rc=1)

    rc = rocm.sync_rocm("UV", root=tmp_path, token=detect.ROCM_WINDOWS, opener=_recording_opener([]))

    assert rc == 1
    assert not stamp.exists()


def test_missing_file_keeps_the_sync_stamp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A stop before the base sync does not change the environment, so the sync stamp stays valid."""
    _write_pyproject(tmp_path)
    stamp = _write_sync_stamp(tmp_path)
    _fake_runner(monkeypatch)

    def fail_all(url: str) -> None:
        raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=Message(), fp=None)

    rc = rocm.sync_rocm("UV", root=tmp_path, token=detect.ROCM_WINDOWS, opener=_recording_opener([], fail_all))

    assert rc != 0
    assert stamp.read_text(encoding="utf-8") == "earlier-lock-fingerprint"


def test_linux_overlay_failure_message_lists_linux_variables(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The message for a failed Linux overlay still lists the Linux variables."""
    _write_pyproject(tmp_path)
    _fake_runner(monkeypatch, pip_rc=1)

    assert rocm.sync_rocm("UV", root=tmp_path, token=detect.ROCM) == 1

    output = capsys.readouterr().out
    assert "HORDE_WORKER_ROCM_TORCH" in output
    assert "HORDE_WORKER_ROCM_INDEX" in output
    assert "HORDE_WORKER_ROCM_WINDOWS_VERSION" not in output
