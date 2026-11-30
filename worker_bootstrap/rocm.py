"""Ad-hoc ROCm torch install, ported from update-runtime-rocm.sh plus ComfyUI's AMD Windows guidance.

ROCm is intentionally not part of ``uv.lock`` (torch 2.12.0 has no locked ROCm wheel matching the worker's
supported targets), so it is installed out-of-band: a base sync of the cpu extra, then a torch stack from
the right ROCm wheel source. Linux defaults are stable PyTorch ROCm wheels. Overrides
``HORDE_WORKER_ROCM_TORCH`` / ``HORDE_WORKER_ROCM_INDEX`` mirror the previous shell script for Linux.

On Windows AMD, the installer takes the files of one AMD ROCm Windows release from a frozen manifest, which
``windows_rocm_releases`` returns. Each record holds AMD's ROCm SDK wheels and AMD's torch, torchvision
and torchaudio builds. ``HORDE_WORKER_ROCM_WINDOWS_VERSION`` selects a record and
``HORDE_WORKER_ROCM_WINDOWS_BASE`` replaces its directory URL for a mirror. The installer requests every
file before the base sync, so it stops on a release that AMD has moved or withdrawn before the CPU torch
build replaces a working GPU build.

The CLI imports this module lazily, so a non-ROCm install does not load it.
"""

from __future__ import annotations

import contextlib
import http.client
import os
import shutil
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from worker_bootstrap import backend, detect, paths, runner, sync_plan

_DEFAULT_TORCH = "2.9.1"
_DEFAULT_INDEX = "https://download.pytorch.org/whl/rocm6.4"
_DEFAULT_WINDOWS_ROCM = "7.2.1"
_WINDOWS_VERSION_VARIABLE = "HORDE_WORKER_ROCM_WINDOWS_VERSION"
_WINDOWS_BASE_VARIABLE = "HORDE_WORKER_ROCM_WINDOWS_BASE"
_WINDOWS_ROCM_TOKENS = {
    detect.ROCM_WINDOWS,
    detect.ROCM_GFX110X,
    detect.ROCM_GFX1151,
    detect.ROCM_GFX120X,
}
_LIBHSA = "libhsa-runtime64.so"
_SYSTEM_LIBHSA = Path("/opt/rocm/lib") / _LIBHSA
# Each request blocks the install, and an unreachable host fails every request in turn.
_REACHABILITY_TIMEOUT_SECONDS = 5.0
_MISSING_FILE_STATUSES = frozenset({404, 410})
_USER_AGENT = "horde-worker-regen-bootstrap"


@dataclass(frozen=True)
class WindowsRocmRelease:
    """Represents one published AMD ROCm Windows release and the files that the installer takes from it."""

    rocm_version: str
    directory_url: str
    file_names: tuple[str, ...]

    def urls(self, directory_url: str | None = None) -> tuple[str, ...]:
        """Return the URL of every file in manifest order, under *directory_url* when one is given.

        A ``+`` in a wheel's local version is percent-encoded because some servers decode a literal ``+`` in a
        URL path as a space.
        """
        directory = directory_url or self.directory_url
        if not directory.endswith("/"):
            directory = f"{directory}/"
        return tuple(f"{directory}{file_name.replace('+', '%2B')}" for file_name in self.file_names)


_WINDOWS_ROCM_RELEASES: tuple[WindowsRocmRelease, ...] = (
    WindowsRocmRelease(
        rocm_version="7.2.1",
        directory_url="https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/",
        file_names=(
            "rocm_sdk_core-7.2.1-py3-none-win_amd64.whl",
            "rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl",
            "rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl",
            "rocm-7.2.1.tar.gz",
            "torch-2.9.1+rocm7.2.1-cp312-cp312-win_amd64.whl",
            "torchvision-0.24.1+rocm7.2.1-cp312-cp312-win_amd64.whl",
            "torchaudio-2.9.1+rocm7.2.1-cp312-cp312-win_amd64.whl",
        ),
    ),
)


def windows_rocm_releases() -> tuple[WindowsRocmRelease, ...]:
    """Return every AMD ROCm Windows release in the installer's manifest."""
    return _WINDOWS_ROCM_RELEASES


class UnknownWindowsRocmReleaseError(ValueError):
    """Raised when the requested ROCm Windows version does not have a record in the manifest."""


class _UrlOpener(Protocol):
    """The ``urllib.request.urlopen`` call shape, injectable so tests never reach the network."""

    def __call__(self, request: urllib.request.Request, /, *, timeout: float) -> AbstractContextManager[object]: ...


@dataclass(frozen=True)
class _RocmInstallPlan:
    """The ad-hoc torch install command shape for a ROCm backend token."""

    token: str
    index: str
    index_option: str
    torch_specs: tuple[str, ...]
    packages: tuple[str, ...]
    pre: bool
    reinstall: bool


@dataclass(frozen=True)
class _ReachabilityReport:
    """Represents the outcome of requesting every overlay URL before the install."""

    missing_urls: tuple[str, ...]
    unconfirmed_reasons: tuple[str, ...]


def is_rocm_token(token: str) -> bool:
    """Return whether *token* is one of the ad-hoc ROCm install profiles."""
    return token == detect.ROCM or token in _WINDOWS_ROCM_TOKENS


def _windows_release(rocm_version: str) -> WindowsRocmRelease:
    """Return the manifest record for *rocm_version*.

    Raises:
        UnknownWindowsRocmReleaseError: The manifest does not have a record for *rocm_version*.
    """
    for release in _WINDOWS_ROCM_RELEASES:
        if release.rocm_version == rocm_version:
            return release
    known_versions = ", ".join(release.rocm_version for release in _WINDOWS_ROCM_RELEASES)
    raise UnknownWindowsRocmReleaseError(
        f"{_WINDOWS_VERSION_VARIABLE}={rocm_version} is not a ROCm Windows release in the installer's "
        f"manifest. Known versions: {known_versions}.",
    )


def _install_plan(token: str) -> _RocmInstallPlan:
    """Return the torch package/index plan for a ROCm backend token.

    Raises:
        UnknownWindowsRocmReleaseError: The selected Windows version does not have a manifest record.
    """
    override_index = os.environ.get("HORDE_WORKER_ROCM_INDEX")
    if token in _WINDOWS_ROCM_TOKENS:
        release = _windows_release(os.environ.get(_WINDOWS_VERSION_VARIABLE, _DEFAULT_WINDOWS_ROCM))
        directory_url = os.environ.get(_WINDOWS_BASE_VARIABLE) or release.directory_url
        if not directory_url.endswith("/"):
            directory_url = f"{directory_url}/"
        return _RocmInstallPlan(
            token=token,
            index=directory_url,
            index_option="",
            torch_specs=release.urls(directory_url),
            packages=(),
            pre=False,
            reinstall=True,
        )
    torch_version = os.environ.get("HORDE_WORKER_ROCM_TORCH", _DEFAULT_TORCH)
    return _RocmInstallPlan(
        token=token,
        index=override_index or _DEFAULT_INDEX,
        index_option="--extra-index-url",
        torch_specs=(f"torch=={torch_version}",),
        packages=("torchvision", "torchaudio", "pytorch-triton-rocm"),
        pre=False,
        reinstall=True,
    )


def _check_reachability(urls: Sequence[str], *, opener: _UrlOpener) -> _ReachabilityReport:
    """Return the *urls* that the server reports as missing and the reasons why others could not be confirmed.

    Only a 404 or 410 counts as missing. pip performs the real download, and some proxies refuse ``HEAD``.
    """
    missing_urls: list[str] = []
    unconfirmed_reasons: list[str] = []
    for url in urls:
        request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": _USER_AGENT})
        try:
            with opener(request, timeout=_REACHABILITY_TIMEOUT_SECONDS):
                pass
        except urllib.error.HTTPError as error:
            if error.code in _MISSING_FILE_STATUSES:
                missing_urls.append(url)
            else:
                unconfirmed_reasons.append(f"HTTP {error.code}")
        except (OSError, http.client.HTTPException) as error:
            unconfirmed_reasons.append(type(error).__name__)
    return _ReachabilityReport(missing_urls=tuple(missing_urls), unconfirmed_reasons=tuple(unconfirmed_reasons))


def _file_name(url: str) -> str:
    """Return the decoded file name at the end of *url*."""
    return urllib.parse.unquote(url.rsplit("/", 1)[-1])


def _report_reachability(report: _ReachabilityReport, *, directory_url: str, file_count: int) -> bool:
    """Print the outcome of the reachability check and return whether the install may proceed."""
    if report.missing_urls:
        missing_names = ", ".join(_file_name(url) for url in report.missing_urls)
        known_versions = ", ".join(release.rocm_version for release in _WINDOWS_ROCM_RELEASES)
        print(
            f"ERROR: {directory_url} does not hold these ROCm Windows files: {missing_names}. "
            "The installer did not install anything. "
            f"Set {_WINDOWS_VERSION_VARIABLE} to another release in the installer's manifest "
            f"(known versions: {known_versions}), or set {_WINDOWS_BASE_VARIABLE} to a mirror that holds these "
            "files, then run the install again.",
        )
        return False
    if report.unconfirmed_reasons:
        reasons = ", ".join(sorted(set(report.unconfirmed_reasons)))
        print(
            f"WARNING: could not confirm {len(report.unconfirmed_reasons)} of {file_count} ROCm Windows files "
            f"at {directory_url} ({reasons}). The install continues, and pip reports any download that fails.",
        )
    return True


def check_windows_releases(*, opener: _UrlOpener = urllib.request.urlopen) -> int:
    """Request every file of every manifest release and return 1 when the server reports one missing.

    The check prints each file that could not be confirmed and does not fail on it, so an unreachable
    server is not reported as a release that AMD moved.
    """
    exit_code = 0
    for release in _WINDOWS_ROCM_RELEASES:
        urls = release.urls()
        report = _check_reachability(urls, opener=opener)
        for url in report.missing_urls:
            print(f"MISSING: ROCm {release.rocm_version} {_file_name(url)} at {release.directory_url}")
            exit_code = 1
        if report.unconfirmed_reasons:
            reasons = ", ".join(sorted(set(report.unconfirmed_reasons)))
            print(f"UNCONFIRMED: ROCm {release.rocm_version}, {len(report.unconfirmed_reasons)} files ({reasons})")
        if not report.missing_urls and not report.unconfirmed_reasons:
            print(f"OK: ROCm {release.rocm_version}, {len(urls)} files at {release.directory_url}")
    return exit_code


def _is_wsl() -> bool:
    """Return True when running under WSL2 (its kernel string contains WSL2)."""
    try:
        out = subprocess.run(["uname", "-a"], capture_output=True, text=True, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return "WSL2" in out


def _patch_wsl_libhsa(root: Path) -> None:
    """Under WSL, overwrite any bundled libhsa-runtime64.so with the host ROCm one (mirrors the script)."""
    if not _is_wsl() or not _SYSTEM_LIBHSA.exists():
        return
    print("WSL environment detected. Patching ROCm libhsa-runtime64.so")
    for found in root.rglob(_LIBHSA):
        with contextlib.suppress(OSError):
            shutil.copyfile(_SYSTEM_LIBHSA, found)


def _rocm_torch_already_satisfies(root: Path, target: str) -> bool:
    """Return whether the installed ROCm torch already meets *target* (so a reinstall is optional)."""
    installed = sync_plan.installed_versions(paths.venv_dir(root)).get("torch")
    if installed is None:
        return False
    return sync_plan.version_at_least(installed, target)


def _overlay_failure_message(plan: _RocmInstallPlan) -> str:
    """Return the error text printed when the overlay install fails after the base sync."""
    if plan.token in _WINDOWS_ROCM_TOKENS:
        return (
            f"ERROR: the ROCm Windows PyTorch install from {plan.index} failed. The environment now has the CPU "
            "build of torch, so the worker does not use the GPU until this install succeeds. "
            f"Set {_WINDOWS_VERSION_VARIABLE} to another release or {_WINDOWS_BASE_VARIABLE} to a mirror, "
            "then run the install again."
        )
    return (
        f"ERROR: ad-hoc ROCm PyTorch install failed. Confirm {plan.index} publishes the requested "
        "torch stack, or set HORDE_WORKER_ROCM_TORCH / HORDE_WORKER_ROCM_INDEX."
    )


def sync_rocm(
    uv: str,
    *,
    root: Path | None = None,
    hold: bool = False,
    token: str = detect.ROCM,
    opener: _UrlOpener = urllib.request.urlopen,
) -> int:
    """Install the base environment then the ad-hoc ROCm torch stack; return the final exit code.

    With ``hold=True`` (the user opted to limp along), the ad-hoc torch reinstall is skipped when the
    installed torch already satisfies the target version: the ROCm stack is not in the lock, so "holding"
    simply means not re-pulling the ~GB torch wheel when nothing requires it.

    For a Windows token, the function requests every overlay URL through *opener* before the base sync,
    because the base sync replaces any GPU torch build with the CPU one.
    """
    if not is_rocm_token(token):
        raise ValueError(f"not a ROCm backend token: {token}")
    root = root or paths.install_root()
    try:
        plan = _install_plan(token)
    except UnknownWindowsRocmReleaseError as error:
        print(f"ERROR: {error}")
        return 1
    # The hold below applies only to a ``torch==`` spec, so a Windows install always reaches the overlay.
    if token in _WINDOWS_ROCM_TOKENS:
        print(f"Checking the ROCm Windows files at {plan.index}...")
        report = _check_reachability(plan.torch_specs, opener=opener)
        if not _report_reachability(report, directory_url=plan.index, file_count=len(plan.torch_specs)):
            return 1

    # ROCm is a lean "others" backend: the cpu extra provides only the universal deps. Feature extras
    # (rembg/onnxruntime) are off by default and opt-in via HORDE_WORKER_FEATURES (their CPU wheels do
    # exist on x86), resolved against the ROCm token so the cpu base does not auto-pull them.
    feature_extras = backend.desired_feature_extras(token, env_value=os.environ.get("HORDE_WORKER_FEATURES"))
    features_note = ", ".join(feature_extras) if feature_extras else "none"
    print(f"Installing the base environment (everything except the GPU torch build; features: {features_note})...")
    # The base sync replaces the GPU torch build with the CPU one. A stamp left from an earlier sync would
    # let a launch skip the sync and run on that CPU build if the overlay then fails, so this function deletes
    # the stamp here and the caller writes it again after a confirmed install.
    with contextlib.suppress(OSError):
        paths.sync_stamp_file(root).unlink(missing_ok=True)
    base_rc = runner.uv_sync(uv, "cpu", extras=feature_extras, root=root)
    if base_rc != 0:
        return base_rc

    first_torch_spec = next((spec for spec in plan.torch_specs if "torch-" in spec or spec.startswith("torch")), "")
    held_target = first_torch_spec.removeprefix("torch==")
    if hold and first_torch_spec.startswith("torch==") and _rocm_torch_already_satisfies(root, held_target):
        print(f"Keeping the installed ROCm torch (target {held_target} already satisfied).")
        return 0
    print(f"Installing the ROCm PyTorch stack ad-hoc ({token} from {plan.index})...")
    args = ["pip", "install"]
    if plan.pre:
        args.append("--pre")
    if plan.reinstall:
        args.append("--reinstall")
    args += [*plan.torch_specs, *plan.packages]
    if plan.index_option:
        args += [plan.index_option, plan.index]
    torch_rc = runner.run_uv(uv, args, root=root)
    if torch_rc != 0:
        print(_overlay_failure_message(plan))
        return torch_rc

    # Ensure no NVIDIA-only helpers leaked into the ROCm environment (best effort).
    runner.run_uv(uv, ["pip", "uninstall", "pynvml", "nvidia-ml-py"], root=root)
    _patch_wsl_libhsa(root)

    # The script installs flash-attention for the Triton backend. AMD publishes Triton wheels for Linux
    # only, and Windows cannot execute a bash script.
    amd_go_fast = root / "horde_worker_regen" / "amd_go_fast" / "install_amd_go_fast.sh"
    if token == detect.ROCM and amd_go_fast.exists():
        return runner.uv_run(uv, [str(amd_go_fast), uv], root=root)
    return 0
