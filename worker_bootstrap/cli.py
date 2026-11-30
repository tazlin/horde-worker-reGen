"""Command-line entry for the worker bootstrap brain (detect / sync / launch / preload / install)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum, auto
from pathlib import Path

from worker_bootstrap import backend as backend_mod
from worker_bootstrap import (
    config_seed,
    consent,
    detect,
    gitbin,
    paths,
    runner,
    sync_plan,
    updater,
    utilities_env,
    uvbin,
)

_BACKEND_ENV = "HORDE_WORKER_BACKEND"
_FEATURES_ENV = "HORDE_WORKER_FEATURES"

_DEFAULT_CONFIRM_MB = 1500

# launch mode -> the uv-run command (console scripts from pyproject [project.scripts]). "bridge" is handled
# separately because it downloads models before starting the worker, matching the old horde-bridge.cmd.
_LAUNCH_COMMANDS: dict[str, list[str]] = {
    "web": ["horde-worker-web"],
    "terminal": ["horde-worker"],
    "host": ["horde-worker-host"],
    "benchmark": ["horde-benchmark"],
}


def _print_amd_unsupported() -> None:
    """Explain that no usable AMD backend was found and how to force a choice."""
    print(
        "An AMD GPU was detected, but the installer has no GPU build for it. The installer supports "
        "ComfyUI's experimental AMD Windows ROCm profile for supported Radeon/Ryzen AI GPUs, plus Linux "
        "ROCm when the ROCm runtime is present. "
        "Re-run with HORDE_WORKER_BACKEND=cpu for the CPU build (~100x slower), or force a known profile "
        "with HORDE_WORKER_BACKEND=rocm-windows if your card is supported but was not recognized.",
        file=sys.stderr,
    )


def _print_cpu_notice() -> None:
    """Explain that the CPU build runs in alchemist-only mode (image generation disabled)."""
    print(
        "Using the CPU build. Image generation is disabled because CPU inference is ~100x slower, so the "
        "worker runs in alchemist-only mode (upscaling, face-fixing, interrogation). Set alchemist: true in "
        "bridgeData.yaml (done automatically for a fresh CPU install). Reinstall a GPU build later with "
        "update-runtime --cu132 (or the matching build) to enable image generation.",
        file=sys.stderr,
    )


@dataclass(frozen=True)
class _SyncOptions:
    """Resolved knobs for the preview/hold/prune behaviour of a sync (CLI flag > env var > default)."""

    preview: bool
    hold: bool
    confirm_threshold_bytes: int
    headless_policy: str
    prune: bool
    skip_utilities: bool


def _env_bool(name: str, default: bool) -> bool:
    """Read a boolean env var; unset/empty falls back to *default*; ``0/false/no/off`` mean False."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _sync_options(args: argparse.Namespace) -> _SyncOptions:
    """Resolve sync behaviour from CLI flags (when present), then env vars, then safe defaults.

    ``args`` may lack the sync flags (e.g. a ``launch`` first-run sync), in which case every flag reads
    ``None`` and the env/default takes over.
    """
    preview = not getattr(args, "no_sync_preview", False) and _env_bool("HORDE_WORKER_SYNC_PREVIEW", True)

    hold_flag = getattr(args, "hold_torch", None)
    hold = hold_flag if hold_flag is not None else _env_bool("HORDE_WORKER_SYNC_HOLD", False)

    confirm_mb = getattr(args, "confirm_above_mb", None)
    if confirm_mb is None:
        raw_mb = os.environ.get("HORDE_WORKER_SYNC_CONFIRM_MB", "")
        try:
            confirm_mb = int(raw_mb) if raw_mb.strip() else _DEFAULT_CONFIRM_MB
        except ValueError:
            confirm_mb = _DEFAULT_CONFIRM_MB

    policy = getattr(args, "headless_policy", None) or os.environ.get("HORDE_WORKER_SYNC_HEADLESS_POLICY") or "proceed"
    policy = policy.strip().lower()
    if policy not in ("proceed", "hold"):
        policy = "proceed"

    prune = not getattr(args, "no_prune", False) and _env_bool("HORDE_WORKER_SYNC_PRUNE", True)

    skip_utilities = getattr(args, "skip_utilities", False) or _env_bool("HORDE_WORKER_SKIP_UTILITIES", False)

    return _SyncOptions(
        preview=preview,
        hold=hold,
        confirm_threshold_bytes=max(confirm_mb, 0) * 1024 * 1024,
        headless_policy=policy,
        prune=prune,
        skip_utilities=skip_utilities,
    )


def _apply_cache_mode_flag(args: argparse.Namespace) -> None:
    """Honour ``--cache-mode`` by setting the env var the shims/runner read (CLI flag > env var).

    Shared mode also clears any ``UV_CACHE_DIR`` a shim pre-set, so uv falls back to its own default
    (system) cache rather than the isolated one for this run.
    """
    mode = getattr(args, "cache_mode", None)
    if mode is None:
        return
    os.environ["HORDE_WORKER_UV_CACHE_MODE"] = mode
    if mode == "shared":
        os.environ.pop("UV_CACHE_DIR", None)


def _cache_is_owned(root: Path) -> bool:
    """Return whether uv's cache for this run is the isolated cache we created (so safe to auto-prune)."""
    if paths.uv_cache_mode() == "shared":
        return False
    preset = os.environ.get("UV_CACHE_DIR")
    return preset is None or Path(preset) == paths.uv_cache_dir(root)


def _effective_cache_dir(root: Path) -> str:
    """Return a human label for the uv cache uv will use this run (for the preview footer)."""
    if paths.uv_cache_mode() == "shared":
        return "uv default (shared) cache"
    return os.environ.get("UV_CACHE_DIR") or str(paths.uv_cache_dir(root))


def _maybe_prune(uv: str, root: Path, options: _SyncOptions) -> None:
    """Auto-prune the owned uv cache after a successful sync (never a shared/redirected cache).

    The install is already complete and on disk by the time this runs, so every non-success outcome
    below is reported as a skipped cleanup, never a failed install. The progress line is printed (and
    flushed) before the blocking call so a slow prune cannot look like a hang.
    """
    if not options.prune or not _cache_is_owned(root):
        return
    print("Removing old packages from the worker's uv cache. This can take a moment...", flush=True)
    rc, reclaimed = runner.uv_cache_prune(uv, root=root)
    if rc == 0:
        if reclaimed:
            reclaimed_human = sync_plan.human_bytes(reclaimed)
            print(f"Reclaimed {reclaimed_human} from the worker's uv cache ({_effective_cache_dir(root)}).")
        else:
            print("The uv cache has nothing to remove.")
        return
    if rc == runner.PRUNE_TIMED_OUT:
        print(
            "Cache cleanup timed out and was skipped. The install is complete. "
            "Raise HORDE_WORKER_PRUNE_TIMEOUT to allow more time, or pass --no-prune to skip the cleanup.",
            file=sys.stderr,
        )
    elif rc == runner.PRUNE_INTERRUPTED:
        print("Cache cleanup was interrupted and skipped. The install is complete.", file=sys.stderr)
    else:
        print("Cache cleanup failed. The install is complete.", file=sys.stderr)


def _maybe_provision_utilities(uv: str, root: Path, token: str, options: _SyncOptions) -> None:
    """Provision the image-utilities capability venv after a successful sync, when wanted and stale.

    The utilities venv is a separate environment for the ``horde-image-utilities`` capability service; the
    worker runs without it, so its provisioning is post-success and non-fatal (a failure warns but never
    turns an otherwise-complete install into a reported failure, mirroring :func:`_maybe_prune`). It is
    skipped entirely when the resolved feature set is empty (nothing wants it), when a matching stamp shows
    it is already current, when it is disabled via ``--skip-utilities`` /
    ``HORDE_WORKER_SKIP_UTILITIES``, or while the worker environment's torch differs from the build the
    utilities lock pins (:func:`worker_bootstrap.utilities_env.torch_hold`): a held update or backend mismatch
    must not fetch a second accelerator stack for the lane.

    A wanted-but-absent utilities lock is reported rather than silently skipped when the backend is one that
    ships the utilities project by policy (see :func:`worker_bootstrap.backend.expects_utilities_lock`): its
    absence is a broken install (most often a tree that never received the ``requirements/utilities/``
    directory), which otherwise disables the lane with no clue as to why. A lean backend opted into a feature
    the utilities project does not cover stays a quiet no-op, as before.
    """
    if options.skip_utilities:
        return
    env_value = os.environ.get(_FEATURES_ENV)
    if not utilities_env.utilities_provision_wanted(token=token, env_value=env_value):
        return
    lock = paths.utilities_lock_file(root)
    if not lock.is_file():
        if backend_mod.expects_utilities_lock(token):
            print(
                f"WARNING: the image-utilities lane is enabled for backend '{token}', but its dependency "
                f"lock is missing at {lock}, so its environment cannot be installed. The worker still runs, "
                f"without ControlNet annotation and background removal. The install is probably missing "
                f"the requirements/utilities/ directory. Reinstall or restore that directory, then re-run "
                f"the sync.",
                file=sys.stderr,
            )
        return
    if not utilities_env.needs_provision(backend_token=token, root=root):
        return
    hold = utilities_env.torch_hold(backend_token=token, root=root)
    if hold is not None:
        print(
            f"The image-utilities environment was not installed. The worker environment has torch "
            f"{hold.installed_version} and the image-utilities lock needs {hold.locked_version}. The next "
            f"sync that installs torch {hold.locked_version} also installs it.",
            flush=True,
        )
        return
    print("Installing the image-utilities environment (a separate Python environment)...", flush=True)
    try:
        runner.provision_utilities(uv, backend_token=token, root=root)
    except utilities_env.UtilitiesProvisionError as error:
        print(f"WARNING: {error}", file=sys.stderr)
        return
    print("The image-utilities environment is ready.")


def _ensure_utilities_for_current_backend(
    uv: str,
    root: Path,
    gpus: detect.GpuQuery,
    *,
    cli_flag: str | None,
    options: _SyncOptions,
) -> None:
    """Ensure the utilities venv after a launch discovers an already-current worker venv.

    A developer can create ``.venv`` with ``uv sync`` directly, and a managed install can retain a
    matching worker venv while a utilities pin is added in a later release. In either case
    :func:`_ensure_synced` correctly skips the main sync; it must not also skip the independent
    image-utilities environment.

    The launch's GPU reading is reused for the reconcile, and hardware detection runs only when a flag,
    environment variable or persisted token does not set the build, so a routine launch does not run
    nvidia-smi again.

    Provisioning stays best-effort: resolution failures and install failures are reported by the normal
    bootstrap paths, while a worker that does not need the optional lane remains launchable.
    """
    env_value = os.environ.get(_BACKEND_ENV)
    persisted = backend_mod.read_backend_file(paths.backend_file(root))
    named = any(value and value.strip() for value in (cli_flag, env_value, persisted))
    resolved = backend_mod.resolve_backend(
        cli_flag=cli_flag,
        env_value=env_value,
        file_value=persisted,
        detected=None if named else _detected_decision(root, may_prompt=False).final_token,
    )
    if resolved.token == detect.AMD_UNSUPPORTED:
        return
    token = _reconcile_backend(root, resolved, gpus=gpus)
    try:
        _maybe_provision_utilities(uv, root, token, options)
    except ValueError as error:
        print(
            f"WARNING: could not work out whether to install the image-utilities environment: {error}", file=sys.stderr
        )


def _is_headless() -> bool:
    """Return whether this run is non-interactive (no terminal) or consent was captured upstream."""
    return consent.consent_env_var() is not None or not consent.is_interactive()


SYNC_DECLINED_RC = 3
"""Exit code of a sync the user declined at the download confirmation. The environment is unchanged.

Distinct from a failure so a launch that offered a build switch can separate "keep the installed build
and start" from "the install broke".
"""


def _is_build_switch(installed_torch: str | None, token: str) -> bool:
    """Whether installing ``token`` replaces the installed torch wheel's CUDA build (its ``+cuNNN`` tag)."""
    if (
        installed_torch is None
        or "+" not in installed_torch
        or token not in (detect.CU126, detect.CU130, detect.CU132)
    ):
        return False
    return installed_torch.rsplit("+", 1)[1] != token


def _run_sync(uv: str, root: Path, token: str, feature_extras: tuple[str, ...], options: _SyncOptions) -> int:
    """Run the sync, first showing a download preview and honouring a hold/cancel when one applies.

    Falls back to the plain locked sync whenever the preview is disabled, there is no venv yet (nothing
    to limp along on), or the dry-run cannot be produced/parsed: the preview must never block an update.

    A build switch (the installed torch has a different ``+cuNNN`` tag than ``token``) cannot be
    held, because the held override pins torch's public version and the new build's index would still
    supply the new wheel. A hold would download the new build while reporting the old one as kept, so a
    hold requested for a switch declines it (``SYNC_DECLINED_RC``) and the installed build stays.
    """
    if not options.preview or not paths.venv_dir(root).exists():
        return runner.uv_sync(uv, token, extras=feature_extras, root=root)

    rc_dry, output = runner.uv_sync_dry_run(uv, token, extras=feature_extras, root=root)
    changes = sync_plan.parse_dry_run(output) if rc_dry == 0 else []
    if rc_dry != 0 or not changes:
        if rc_dry != 0:
            print("Could not preview the download. Continuing with the normal sync.", file=sys.stderr)
        return runner.uv_sync(uv, token, extras=feature_extras, root=root)

    overrides_path = paths.sync_overrides_file(root)
    installed = sync_plan.installed_versions(paths.venv_dir(root))
    switching_build = _is_build_switch(installed.get("torch"), token)
    overrides_text = sync_plan.held_overrides_text(changes, installed)
    holdable = False
    if overrides_text is not None and _write_overrides(overrides_path, overrides_text):
        holdable = (
            runner.uv_sync_held(
                uv,
                token,
                overrides_path=overrides_path,
                extras=feature_extras,
                root=root,
                dry_run=True,
            )
            == 0
        )

    plan = sync_plan.build_plan(
        changes,
        holdable=holdable,
        cache_dir=_effective_cache_dir(root),
        cache_is_owned=_cache_is_owned(root),
        free_disk_bytes=sync_plan.free_bytes(root),
    )
    print(sync_plan.format_sync_plan(plan))

    action = sync_plan.decide(
        plan,
        hold_requested=options.hold,
        headless=_is_headless(),
        headless_policy=options.headless_policy,
        confirm_threshold_bytes=options.confirm_threshold_bytes,
        interactive=consent.is_interactive(),
    )
    if action == "abort":
        print("Sync cancelled. The current environment is unchanged.")
        return SYNC_DECLINED_RC
    if action == "hold" and switching_build:
        print(
            f"The installed torch build cannot be kept while switching to {token}, so the switch is declined and "
            "the installed build stays. Run the update again and choose Upgrade to switch.",
        )
        return SYNC_DECLINED_RC
    if action == "hold":
        print("Keeping torch and torchvision at the installed version and updating everything else.")
        return runner.uv_sync_held(uv, token, overrides_path=overrides_path, extras=feature_extras, root=root)
    return runner.uv_sync(uv, token, extras=feature_extras, root=root)


def _write_overrides(path: Path, text: str) -> bool:
    """Write the uv override file used to hold packages; return False (skip the hold) if it cannot be written."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError:
        return False
    return True


_INSTALL_ENTRY = "install"
_MIXED_CARDS_ENTRY = "mixed_cards"


def _read_breadcrumb(root: Path) -> dict[str, object]:
    """Return the parsed ``bin/backend-decision.json``, or an empty mapping when absent or unreadable."""
    try:
        existing = json.loads(paths.backend_decision_file(root).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return existing if isinstance(existing, dict) else {}


def _write_breadcrumb_entry(root: Path, key: str, entry: dict[str, object]) -> None:
    """Merge one entry into ``bin/backend-decision.json`` under ``key``, stamped with the time it was recorded.

    The write is best-effort. A failure loses only the breadcrumb and does not fail the install, so it is
    swallowed. A lost
    ``install`` entry makes a later sync fall back to the rule for a token with no recorded provenance.
    """
    existing = _read_breadcrumb(root)
    existing[key] = {**entry, "recorded_at": datetime.now().isoformat(timespec="seconds")}
    path = paths.backend_decision_file(root)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    except OSError:
        pass


def _write_decision(root: Path, decision: detect.BackendDecision) -> None:
    """Persist a backend-selection decision to ``bin/backend-decision.json``, keyed by its stage.

    Merges into any existing file so the ``detect``, ``reconcile`` and ``install`` entries of one install
    are all kept. The breadcrumb is the audit trail in a support bundle that records *why* a build was
    chosen when the installed wheel cannot run the GPU.
    """
    _write_breadcrumb_entry(root, decision.stage, decision.to_dict())


def _read_install_record(root: Path) -> backend_mod.InstallRecord | None:
    """Return the provenance recorded for the persisted ``bin/backend`` token, or None when absent."""
    return backend_mod.InstallRecord.from_dict(_read_breadcrumb(root).get(_INSTALL_ENTRY))


def _persist_backend(root: Path, record: backend_mod.InstallRecord) -> None:
    """Write ``bin/backend`` and record where its token came from."""
    backend_mod.write_backend_file(paths.backend_file(root), record.token)
    _write_breadcrumb_entry(root, _INSTALL_ENTRY, record.to_dict())


def _token_source(root: Path, resolved: backend_mod.ResolvedBackend) -> backend_mod.BackendSource:
    """Return the provenance of a resolved token, reading the install record for a persisted one."""
    if resolved.source is not backend_mod.BackendSource.FILE:
        return resolved.source
    return backend_mod.persisted_source(resolved.token, _read_install_record(root))


def _read_mixed_card_policy(root: Path) -> detect.MixedCardPolicy | None:
    """Return the mixed-card policy the operator chose, or None when a policy was not recorded."""
    entry = _read_breadcrumb(root).get(_MIXED_CARDS_ENTRY)
    if not isinstance(entry, dict):
        return None
    policy = entry.get("policy")
    if policy not in set(detect.MixedCardPolicy):
        return None
    return detect.MixedCardPolicy(policy)


def _warn_cards_without_kernels(
    decision: detect.BackendDecision,
    requested: detect.MixedCardPolicy | None,
) -> None:
    """Warn when the ``all`` policy could not cover every card and the build for the highest card was used."""
    capabilities = decision.compute_capabilities or ()
    if requested not in (None, detect.MixedCardPolicy.ALL):
        return
    if detect.effective_policy(capabilities, requested) is detect.MixedCardPolicy.ALL:
        return
    stranded = detect.cards_without_kernels(decision.final_token, capabilities)
    if not stranded:
        return
    stranded_tag = ", ".join(detect.format_capability(cap) for cap in stranded)
    print(
        f"WARNING: a single PyTorch build cannot run every NVIDIA card in this machine. {decision.final_token} "
        f"is installed for the highest card and does not carry kernels for compute capability {stranded_tag}, so "
        f"that card cannot run jobs. Set {_BACKEND_ENV} or pass --backend to choose a different build.",
        file=sys.stderr,
    )


def _detected_decision(root: Path, *, may_prompt: bool) -> detect.BackendDecision:
    """Detect the backend, applying the recorded mixed-card policy, and record the decision trail.

    When the cards need different builds, a policy has not been recorded and ``may_prompt`` is set on an
    interactive run, the operator is asked once and the answer is recorded for later detections. Every
    other run applies the recorded policy or the non-interactive default.
    """
    policy = _read_mixed_card_policy(root)
    decision = detect.describe_backend_selection(policy=policy)
    if may_prompt and policy is None and decision.mixed_card_policy is not None and not _is_headless():
        capabilities = decision.compute_capabilities or ()
        builds = detect.mixed_card_builds(decision.driver_cuda_version or (0, 0), capabilities)
        policy = backend_mod.choose_mixed_card_policy_interactively(builds, capabilities)
        _write_breadcrumb_entry(
            root,
            _MIXED_CARDS_ENTRY,
            {
                "policy": str(policy),
                "compute_capabilities": [detect.format_capability(cap) for cap in capabilities],
            },
        )
        decision = detect.apply_mixed_card_policy(decision, policy)
    if may_prompt:
        _warn_cards_without_kernels(decision, policy)
    _write_decision(root, decision)
    return decision


def _repick(
    root: Path,
    resolved: backend_mod.ResolvedBackend,
    detection: detect.BackendDecision,
) -> backend_mod.InstallRecord | None:
    """Return the record replacing a detection-derived persisted token with the live pick, or None.

    Only a persisted token whose provenance is detection is re-picked. A token from a flag, the
    environment, the CPU prompt or a hand-written file stays as chosen.
    """
    if resolved.source is not backend_mod.BackendSource.FILE:
        return None
    if _token_source(root, resolved) not in backend_mod.DETECTION_SOURCES:
        return None
    target = detect.repick_detected_build(resolved.token, detection)
    if target == resolved.token:
        return None
    return backend_mod.InstallRecord(
        token=target,
        source=backend_mod.BackendSource.DETECTED,
        replaced_token=resolved.token,
        reason=detect.explain_repick(resolved.token, detection),
    )


def _reconcile_backend(
    root: Path,
    resolved: backend_mod.ResolvedBackend,
    *,
    gpus: detect.GpuQuery | None = None,
) -> str:
    """Clamp the resolved token to the live GPU's arch window so an unrunnable build is never installed.

    A persisted ``bin/backend`` (or the cu126 default) can name a build without a kernel image for the
    card (a cu126 token on a Blackwell GPU, say), which torch only rejects at the first kernel launch
    ("does not carry CUDA kernels for this GPU"). When the live capability says the token cannot run, swap to the
    build that can and re-persist it so the correction sticks across future syncs instead of reasserting
    the broken token on every update. The clamp applies the recorded mixed-card policy, and the corrected
    token keeps the provenance of the token it replaced. A non-CUDA token, or an unreadable capability,
    is left untouched.
    """
    token = resolved.token
    decision = detect.describe_reconcile(token, policy=_read_mixed_card_policy(root), gpus=gpus)
    _write_decision(root, decision)
    reconciled = decision.final_token
    if reconciled == token:
        return token
    print(
        f"Changing the torch build from {token} to {reconciled}. The {token} build does not carry a kernel "
        f"image for this GPU's compute capability, so it would install and then fail the first time the GPU "
        f"is used. {reconciled} is installed and recorded for future updates.",
        file=sys.stderr,
    )
    _persist_backend(
        root,
        backend_mod.InstallRecord(
            token=reconciled,
            source=_token_source(root, resolved),
            replaced_token=token,
            reason=decision.reason,
        ),
    )
    return reconciled


def _verify_installed_torch_arch(uv: str, root: Path, token: str) -> None:
    """Compare the freshly-installed torch wheel's kernels against the live GPU, warning on a true mismatch.

    Closes the loop on the *prediction* the build selection makes: the build was chosen on the belief it
    has kernels for this GPU, so if the installed wheel's own arch list proves otherwise, the table in
    :mod:`worker_bootstrap.detect` is out of date for this card. That is a worker bug, not something the
    user can fix by reinstalling the same build, so it is surfaced here as a maintainer-actionable report
    (with a user stopgap) rather than left to the worker's later generic "unsupported GPU" runtime fault.

    Best-effort and never fatal: the install already succeeded on disk. A genuinely too-old driver is a
    different case and is not flagged here -- the wheel would still list the card's architecture, so this
    fires only on a real kernel-image gap.
    """
    arch_list = runner.query_torch_arch_list(uv, root=root)
    if not arch_list or not any(arch.startswith("sm_") for arch in arch_list):
        return  # torch absent, or a CPU/ROCm build whose arch tags do not apply
    effective = detect.effective_capabilities(detect.live_gpu_query().capabilities, _read_mixed_card_policy(root))
    unsupported = [capability for capability in effective if not detect.gpu_arch_supported(arch_list, capability)]
    if not unsupported:
        return
    capability = unsupported[0]
    cap_tag = f"sm_{capability[0]}{capability[1]}"
    print(
        f"WARNING: the torch build just installed ({token}) does not carry CUDA kernels for this GPU "
        f"(compute capability {capability[0]}.{capability[1]}, {cap_tag}). The wheel was built for "
        f"{' '.join(arch_list)}. The installer chose this build expecting it to run this GPU, so this is "
        f"most likely a worker bug. The build-selection table in worker_bootstrap.detect is out of date "
        f"for {cap_tag}. Please report it, quoting this message, at "
        f"https://github.com/Haidra-Org/horde-worker-reGen/issues . Until it is fixed, a newer build set "
        f"with HORDE_WORKER_BACKEND (for example cu132) may work if it has kernels for your card.",
        file=sys.stderr,
    )


class _TorchBuildAgreement(StrEnum):
    """Represents how the installed torch build compares with the backend token used for the install."""

    MATCHES = auto()
    CONTRADICTS = auto()
    UNKNOWN = auto()


_ROCM_LOCAL_TAG_PREFIX = "rocm"
_CUDA_LOCAL_TAG_PREFIX = "cu"
_CPU_LOCAL_TAG = "cpu"


def _expected_local_tag_prefix(token: str) -> str | None:
    """Return the torch local version tag prefix for the build of *token*, or None when *token* is not compared."""
    from worker_bootstrap import rocm

    if rocm.is_rocm_token(token):
        return _ROCM_LOCAL_TAG_PREFIX
    is_cuda_token = token.startswith(_CUDA_LOCAL_TAG_PREFIX) and token[len(_CUDA_LOCAL_TAG_PREFIX) :].isdigit()
    if is_cuda_token:
        return _CUDA_LOCAL_TAG_PREFIX
    return None


def _compare_torch_build(token: str, torch_version: str | None) -> _TorchBuildAgreement:
    """Return whether the local tag of *torch_version* matches or contradicts the build for *token*.

    Only a CPU tag or a tag of the other GPU family contradicts. Any other tag, a version without one, an
    unread version and a token outside the ROCm and CUDA families give ``UNKNOWN``, and callers do not act on it.
    """
    expected_prefix = _expected_local_tag_prefix(token)
    if expected_prefix is None or torch_version is None:
        return _TorchBuildAgreement.UNKNOWN
    local_tag = torch_version.partition("+")[2]
    if not local_tag:
        return _TorchBuildAgreement.UNKNOWN
    if local_tag.startswith(expected_prefix):
        return _TorchBuildAgreement.MATCHES
    other_family_prefix = (
        _CUDA_LOCAL_TAG_PREFIX if expected_prefix == _ROCM_LOCAL_TAG_PREFIX else _ROCM_LOCAL_TAG_PREFIX
    )
    if local_tag == _CPU_LOCAL_TAG or local_tag.startswith(other_family_prefix):
        return _TorchBuildAgreement.CONTRADICTS
    return _TorchBuildAgreement.UNKNOWN


def _rocm_torch_build_confirmed(uv: str, root: Path, token: str) -> bool:
    """Return False, after printing an error, when the venv holds a torch build that is not a ROCm build.

    The ROCm overlay comes from outside the lockfile, so a successful pip exit does not prove that the GPU
    build replaced the CPU build installed by the base sync.
    """
    torch_version = runner.query_torch_version(uv, root=root)
    if _compare_torch_build(token, torch_version) != _TorchBuildAgreement.CONTRADICTS:
        return True
    print(
        f"ERROR: the {token} install finished, but the environment holds torch {torch_version}, which is not a "
        f"ROCm build. The worker does not use the GPU with this build. Run the installer again to retry the "
        f"ROCm torch install.",
        file=sys.stderr,
    )
    return False


def _warn_on_contradicting_torch_build(uv: str, root: Path, token: str) -> None:
    """Print a warning when the venv holds a torch build from a different family than the locked *token* selects.

    Never fatal, for the same reason as :func:`_verify_installed_torch_arch`. The lockfile fixes the build for
    these tokens and the install already succeeded on disk.
    """
    torch_version = runner.query_torch_version(uv, root=root)
    if _compare_torch_build(token, torch_version) != _TorchBuildAgreement.CONTRADICTS:
        return
    print(
        f"WARNING: the {token} install finished, but the environment holds torch {torch_version}, which is "
        f"not a {token} build. The worker may not use the GPU. Run the installer again, and if this "
        f"warning repeats, report it with this message at https://github.com/Haidra-Org/horde-worker-reGen/issues .",
        file=sys.stderr,
    )


def _sync(uv: str, root: Path, *, cli_flag: str | None, options: _SyncOptions) -> int:
    """Disclose, gain consent, ensure git, seed config, then run the sync (with preview) or ROCm path.

    A detection-derived persisted token is first replaced by the live pick when the driver ceiling or the
    cards need a different build. The replacement installs through the same preview and confirmation as
    any other sync, and is recorded only once that sync succeeds, so after a cancelled or failed switch
    ``bin/backend`` still holds the installed build.
    """
    # Detect here as well as at install and detect time, because an absent bin/backend must pick the build
    # this machine can actually run, and a detection-derived bin/backend is re-picked against it.
    detection = _detected_decision(root, may_prompt=True)
    resolved = backend_mod.resolve_backend(
        cli_flag=cli_flag,
        env_value=os.environ.get(_BACKEND_ENV),
        file_value=backend_mod.read_backend_file(paths.backend_file(root)),
        detected=detection.final_token,
    )
    if resolved.token == detect.AMD_UNSUPPORTED:
        _print_amd_unsupported()
        return 2
    repick = _repick(root, resolved, detection)
    installed_token = resolved.token
    if repick is not None:
        print(f"Changing the torch build from {repick.replaced_token} to {repick.token} because {repick.reason}.")
        resolved = backend_mod.ResolvedBackend(token=repick.token, source=repick.source)
    # Belt-and-suspenders: detection can be bypassed by a stale persisted token or a forced override, so
    # cross-check whatever was resolved against the live GPU and clamp an unrunnable build before installing.
    token = _reconcile_backend(root, resolved)

    # Disclose what is about to be installed (and from where) and gain consent before any heavy download.
    # The git line tells the user up front whether their existing git is used or a portable one is fetched.
    system_git = gitbin.find_system_git()
    if not consent.ensure_consent(
        notice_path=paths.install_notice(root),
        marker_path=paths.consent_marker(root),
        detail_lines=[f"  - GPU backend to install: {token}", gitbin.notice_line(system_git)],
    ):
        return 1

    # Resolve git now (during the long install), not mid-job: hordelib clones ComfyUI with a bare `git`.
    git_resolution = gitbin.ensure_git(root)
    if not git_resolution.ok:
        print(git_resolution.message, file=sys.stderr)
        return 1

    config_seed.seed_config(
        template=paths.template_config(root),
        target=paths.bridge_config(root),
        backend_token=token,
    )
    from worker_bootstrap import rocm

    if rocm.is_rocm_token(token):
        rc = rocm.sync_rocm(uv, root=root, hold=options.hold, token=token)
        if rc != 0:
            return rc
        if not _rocm_torch_build_confirmed(uv, root, token):
            return 1
        _maybe_prune(uv, root, options)
        _write_sync_stamp(root)
        return 0
    try:
        backend_mod.validate_locked_extra(token, paths.pyproject_path(root))
        feature_extras = backend_mod.desired_feature_extras(token, env_value=os.environ.get(_FEATURES_ENV))
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    features_note = ", ".join(feature_extras) if feature_extras else "none"
    print(f"Installing dependencies for GPU backend: {token} (features: {features_note})")
    rc = _run_sync(uv, root, token, feature_extras, options)
    if rc == SYNC_DECLINED_RC and repick is not None:
        # A declined switch is not a declined sync. The lockfile still has to be installed on the build that
        # stays, or a launch after an update would run the worker ahead of its dependencies. The installed
        # build runs the card, so that sync proceeds under the same hold and preview rules as any other.
        token = installed_token
        repick = None
        print(f"Keeping the installed {token} build. Run update and choose Upgrade to switch later.")
        feature_extras = backend_mod.desired_feature_extras(token, env_value=os.environ.get(_FEATURES_ENV))
        rc = _run_sync(uv, root, token, feature_extras, options)
    if rc == 0:
        if repick is not None and repick.token == token:
            _persist_backend(root, repick)
        # Verify the prediction against ground truth now that torch is on disk: an arch mismatch here
        # means the build map is stale, which the user cannot fix by reinstalling the same build.
        _verify_installed_torch_arch(uv, root, token)
        _warn_on_contradicting_torch_build(uv, root, token)
        _write_sync_stamp(root)
        # Build the utilities venv while the uv cache is still warm, then prune once. `uv cache prune`
        # reclaims the reusable unpacked wheels the main sync just fetched (torch and its multi-GB CUDA
        # stack among them); pruning before the second venv is created would strip exactly those wheels and
        # force it to re-download them, since a venv's own hardlinks survive a prune but can no longer serve
        # a fresh install. Provision first so both environments share one download, then prune to tidy both.
        _maybe_provision_utilities(uv, root, token, options)
        _maybe_prune(uv, root, options)
    return rc


def _lock_fingerprint(root: Path) -> str:
    """Return a content fingerprint of ``uv.lock``, or ``""`` when it cannot be read.

    The lockfile pins every resolved version a sync installs, so its hash is what distinguishes an
    install whose dependencies have moved (an in-place update overlaid a new lock) from one that has not.
    """
    try:
        return hashlib.sha256(paths.lock_path(root).read_bytes()).hexdigest()
    except OSError:
        return ""


def _venv_matches_lock(root: Path) -> bool:
    """Whether the venv's recorded sync stamp matches the current lockfile.

    A missing lock cannot prove staleness, so it is treated as current (never forces a re-sync loop). A
    missing stamp (an install predating this check, or one never synced through here) is treated as stale
    so the venv is reconciled once.
    """
    fingerprint = _lock_fingerprint(root)
    if fingerprint == "":
        return True
    try:
        recorded = paths.sync_stamp_file(root).read_text(encoding="utf-8").strip()
    except OSError:
        return False
    return recorded == fingerprint


def _write_sync_stamp(root: Path) -> None:
    """Record the current lock fingerprint after a successful sync (best-effort).

    A missing stamp only costs one extra reconcile sync on the next launch, so any write failure is
    swallowed rather than failing an otherwise-successful install.
    """
    fingerprint = _lock_fingerprint(root)
    if fingerprint == "":
        return
    stamp = paths.sync_stamp_file(root)
    try:
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.write_text(fingerprint, encoding="utf-8")
    except OSError:
        pass


def _installed_torch_runs_gpu(uv: str, root: Path, capabilities: tuple[tuple[int, int], ...]) -> bool:
    """Whether the installed torch wheel has kernels for every GPU in ``capabilities``.

    Reads the installed wheel's own compiled arch list (cheap, no GPU context) and applies the same
    cubin/PTX compatibility rule the installer uses. Returns True (do not force a re-sync) whenever the
    answer cannot be established: torch absent, a non-CUDA build whose ``sm_`` tags do not apply, or an
    arch list that could not be read. Only a wheel that provably cannot run a card returns False.
    """
    arch_list = runner.query_torch_arch_list(uv, root=root)
    if not arch_list or not any(arch.startswith("sm_") for arch in arch_list):
        return True
    return all(detect.gpu_arch_supported(arch_list, capability) for capability in capabilities)


def _gpu_check_token(root: Path, gpus: detect.GpuQuery) -> str:
    """The stamp value pinning the launch checks to one lock, one set of cards and one driver.

    Holds ``<lock>:<capabilities>:<driver version>``. The driver version is in the key because a driver
    update can raise or lower the CUDA ceiling, and the ceiling sets whether a detection-derived build is
    re-picked.
    """
    capabilities = ",".join(detect.format_capability(cap) for cap in gpus.capabilities)
    return f"{_lock_fingerprint(root)}:{capabilities}:{gpus.driver_version or ''}"


def _gpu_check_is_current(root: Path, gpus: detect.GpuQuery) -> bool:
    """Whether the launch checks already passed for this exact lock, set of cards and driver."""
    try:
        recorded = paths.gpu_check_stamp_file(root).read_text(encoding="utf-8").strip()
    except OSError:
        return False
    return recorded == _gpu_check_token(root, gpus)


def _write_gpu_check_stamp(root: Path, gpus: detect.GpuQuery) -> None:
    """Record that the launch checks passed for this lock, set of cards and driver (best-effort)."""
    stamp = paths.gpu_check_stamp_file(root)
    try:
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.write_text(_gpu_check_token(root, gpus), encoding="utf-8")
    except OSError:
        pass


def _repick_on_launch(uv: str, root: Path, *, cli_flag: str | None, options: _SyncOptions) -> int | None:
    """Sync to the live pick when a detection-derived ``bin/backend`` is out of date; else return None.

    A driver update can raise the CUDA ceiling without moving ``uv.lock``, so a launch that skips the sync
    would keep the older build until the next release. The check reads the driver ceiling only when the
    persisted token is detection-derived, and :func:`_sync` performs and records the switch.

    A switch the user declines at the download confirmation (or holds, which a switch does not allow) is
    not a failure, because :func:`_sync` then installs the lock on the build that stays and the launch
    continues on it. The caller's GPU-check stamp then covers this lock, set of cards and driver, so the
    offer returns on the next ``update`` or when any of those change, and later launches do not repeat it.
    """
    resolved = backend_mod.resolve_backend(
        cli_flag=cli_flag,
        env_value=os.environ.get(_BACKEND_ENV),
        file_value=backend_mod.read_backend_file(paths.backend_file(root)),
    )
    if resolved.source is not backend_mod.BackendSource.FILE:
        return None
    if _token_source(root, resolved) not in backend_mod.DETECTION_SOURCES:
        return None
    if _repick(root, resolved, _detected_decision(root, may_prompt=False)) is None:
        return None
    return _sync(uv, root, cli_flag=cli_flag, options=options)


def _ensure_torch_runs_gpu(
    uv: str,
    root: Path,
    gpus: detect.GpuQuery,
    *,
    cli_flag: str | None,
    options: _SyncOptions,
) -> int | None:
    """Force a corrective sync when the installed build is out of date or cannot run the live GPUs.

    A matching lock proves the right *versions* are installed, not that the installed torch has kernels for
    the cards actually present, since a GPU swap, or a build persisted from a different machine, leaves torch
    unable to launch a single kernel while ``uv.lock`` is untouched. The worker's runtime guard already
    fails fast on this, but on the pure-launch path nothing re-runs the installer, so the worker would
    refuse every job on every relaunch forever. Verify the installed wheel against the live cards (once per
    lock, set of cards and driver, stamped so a healthy launch stays instant) and, when it cannot run and a
    different build could, re-sync so the reconcile step installs the runnable build. The same stamp gates
    the re-pick of a detection-derived build (see :func:`_repick_on_launch`), so a routine launch reads
    nvidia-smi once.

    Returns a sync exit code when a corrective sync ran, or None to let the caller start normally.
    """
    if not gpus.capabilities:
        return None  # no readable NVIDIA GPU (non-NVIDIA, or nvidia-smi absent): nothing to verify
    if _gpu_check_is_current(root, gpus):
        return None
    repick_rc = _repick_on_launch(uv, root, cli_flag=cli_flag, options=options)
    if repick_rc is not None and repick_rc != 0:
        return repick_rc
    # A completed re-pick sync (accepted or declined) falls through to the kernel check, which stamps this
    # lock, set of cards and driver so the next launch does not probe again or offer the switch again.
    policy = _read_mixed_card_policy(root)
    effective = detect.effective_capabilities(gpus.capabilities, policy)
    if _installed_torch_runs_gpu(uv, root, effective):
        _write_gpu_check_stamp(root, gpus)
        return None
    cap_tag = ", ".join(detect.format_capability(cap) for cap in effective)
    persisted = backend_mod.read_backend_file(paths.backend_file(root))
    would_install = (
        detect.reconcile_backend_for_gpu(persisted, policy=policy, gpus=gpus)
        if persisted
        else detect.describe_backend_selection(policy=policy).final_token
    )
    if persisted is None or would_install != persisted:
        print(
            f"The installed PyTorch does not carry CUDA kernels for this GPU (compute capability {cap_tag}). "
            f"Installing {would_install} before starting.",
            file=sys.stderr,
        )
        return _sync(uv, root, cli_flag=cli_flag, options=options)
    # The installed build is already the best locked build for this card yet still cannot run it: a stale
    # selection table (a worker bug), not something a reinstall of the same build fixes. Do not loop-resync;
    # start and let the worker's runtime guard surface the actionable, report-worthy specifics.
    print(
        f"WARNING: the installed PyTorch ({persisted}) cannot run this GPU (compute capability {cap_tag}) "
        f"and the locked builds do not include one known to run it. This is likely a worker or driver problem. The "
        f"worker starts anyway, and its log has the details.",
        file=sys.stderr,
    )
    return None


def _ensure_synced(uv: str, root: Path, *, cli_flag: str | None, options: _SyncOptions) -> int:
    """Sync the venv when it is missing or stale relative to ``uv.lock``.

    An in-place update overlays a new lockfile but preserves the existing venv, so a plain launch must
    notice the venv no longer matches the lock and re-sync; otherwise the worker code runs ahead of its
    installed dependencies (the cause of the post-update crash-loop). An unchanged install matches its
    stamp and starts immediately, with no re-resolve, unless the installed build is out of date for the
    driver or does not carry kernels for the live GPUs (see :func:`_ensure_torch_runs_gpu`).
    """
    if paths.venv_dir(root).exists() and _venv_matches_lock(root):
        gpus = detect.live_gpu_query()
        corrective_rc = _ensure_torch_runs_gpu(uv, root, gpus, cli_flag=cli_flag, options=options)
        if corrective_rc is not None:
            return corrective_rc
        _ensure_utilities_for_current_backend(uv, root, gpus, cli_flag=cli_flag, options=options)
        return 0
    return _sync(uv, root, cli_flag=cli_flag, options=options)


def _offer_cpu_mode(args: argparse.Namespace, resolved: backend_mod.ResolvedBackend) -> backend_mod.ResolvedBackend:
    """Let an interactive user opt into CPU/alchemist-only mode when a GPU build was auto-detected.

    A backend chosen explicitly (a ``--backend`` flag or ``HORDE_WORKER_BACKEND``) is respected as-is; a
    non-interactive run never prompts. See :func:`worker_bootstrap.backend.choose_backend_interactively`.
    A changed answer is reported with the ``interactive`` source.
    """
    explicitly_chosen = bool(args.backend) or bool(os.environ.get(_BACKEND_ENV))
    token = backend_mod.choose_backend_interactively(
        resolved.token,
        explicitly_chosen=explicitly_chosen,
        interactive=consent.is_interactive(),
    )
    if token == resolved.token:
        return resolved
    return backend_mod.ResolvedBackend(token=token, source=backend_mod.BackendSource.INTERACTIVE)


def _cmd_detect(args: argparse.Namespace, root: Path, uv: str) -> int:  # noqa: ARG001  (uv unused here)
    """Detect (and optionally persist) the backend token, honouring a flag/env override."""
    resolved = backend_mod.resolve_backend(
        cli_flag=args.backend,
        env_value=os.environ.get(_BACKEND_ENV),
        detected=_detected_decision(root, may_prompt=args.write).final_token,
    )
    if resolved.token == detect.AMD_UNSUPPORTED:
        _print_amd_unsupported()
        return 2
    resolved = _offer_cpu_mode(args, resolved)
    if resolved.token == detect.CPU:
        _print_cpu_notice()
    if args.write:
        _persist_backend(root, backend_mod.InstallRecord(token=resolved.token, source=resolved.source))
    print(resolved.token)
    return 0


def _cmd_sync(args: argparse.Namespace, root: Path, uv: str) -> int:
    """Install/update dependencies for the resolved backend."""
    _apply_cache_mode_flag(args)
    return _sync(uv, root, cli_flag=args.backend, options=_sync_options(args))


def _maybe_offer_update(root: Path) -> None:
    """On launch, check for a newer release and (per policy) apply it before syncing/starting.

    Best-effort and never fatal: a failed check or a declined prompt simply proceeds with the current
    install. ``off`` skips entirely; ``auto`` applies without asking; ``prompt`` (default) asks on an
    interactive run and only notifies (never blocks) when headless, so an unattended/service start is
    never wedged waiting on input. The applied overlay changes ``uv.lock`` when dependencies moved, which
    the subsequent lock-aware sync then installs before the worker starts.

    The self-applier bows out for installs whose updates are owned elsewhere (winget, a git checkout): the
    in-worker notifier still tells the user how to update those. To avoid a launch being gated on the GitHub
    API every time, the check is throttled, and a version the user explicitly skipped is not re-offered
    until a newer one is released.
    """
    policy = updater.auto_update_policy()
    if policy == "off":
        return
    allowed, _reason = updater.self_update_allowed(root)
    if not allowed:
        return
    if not updater.should_check_now(root):
        return
    try:
        info = updater.check_for_update(root)
    except Exception as error:  # noqa: BLE001 - a launch must never fail because the update check did
        print(f"Update check skipped: {error}", file=sys.stderr)
        return
    updater.record_check(root)
    if not info.available or info.latest is None:
        return
    if updater.is_version_skipped(root, info.latest):
        return

    kind = "beta update" if info.is_prerelease else "update"
    if policy == "prompt":
        if not consent.is_interactive():
            print(
                f"A worker {kind} is available ({info.current} -> {info.latest}). Run `update` to apply it, "
                "or set HORDE_WORKER_AUTO_UPDATE=auto.",
                file=sys.stderr,
            )
            return
        answer = (
            input(f"A worker {kind} is available ({info.current} -> {info.latest}). Update now? [Y/n/skip] ")
            .strip()
            .lower()
        )
        if answer in ("s", "skip"):
            updater.mark_version_skipped(root, info.latest)
            print(f"Skipping {info.latest}. You will be asked again when a newer version is released.")
            return
        if answer in ("n", "no"):
            print("Skipping the update for this launch.")
            return

    print(f"Updating to {info.latest} ...")
    result = updater.perform_update(root, info)
    if result.ok:
        print(result.message)
        updater.clear_skip(root)
        updater.sync_arp_version(root, info.latest)
    else:
        print(f"Update skipped: {result.message}", file=sys.stderr)


def _cmd_launch(args: argparse.Namespace, root: Path, uv: str) -> int:
    """Start the worker in the requested mode, syncing first if the venv is missing or stale."""
    if updater.launchers_need_refresh(root):
        print(
            "Launcher safety update available. The launcher scripts in this folder come from an older "
            "installer and replace uv without verifying the download first. The worker starts normally. "
            "Run the latest installer over this folder once to replace them. Your configuration, "
            "environments and models are kept.",
            file=sys.stderr,
        )
    _maybe_offer_update(root)
    # A launch-time overlay can raise [tool.uv] required-version after ``main`` selected the old private
    # binary. Re-resolve here so this same launch repairs and uses a compatible version before syncing.
    try:
        uv = uvbin.ensure_compatible_uv(root, uv)
    except uvbin.UvCompatibilityError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    rc = _ensure_synced(uv, root, cli_flag=args.backend, options=_sync_options(args))
    if rc != 0:
        return rc
    if args.mode == "bridge":
        rc = runner.uv_run(uv, ["python", "-s", "download_models.py"], root=root)
        if rc != 0:
            return rc
        return runner.uv_run(uv, ["python", "-s", "run_worker.py", *args.rest], root=root)
    return runner.uv_run(uv, [*_LAUNCH_COMMANDS[args.mode], *args.rest], root=root)


def _cmd_preload(args: argparse.Namespace, root: Path, uv: str) -> int:
    """Download/verify models, then exit."""
    rc = _ensure_synced(uv, root, cli_flag=None, options=_sync_options(args))
    if rc != 0:
        return rc
    return runner.uv_run(uv, ["python", "-s", "download_models.py"], root=root)


def _cmd_run(args: argparse.Namespace, root: Path, uv: str) -> int:
    """Run an arbitrary command in the worker venv (uv run --no-sync), for back-compat passthrough."""
    return runner.uv_run(uv, list(args.rest), root=root)


def _cmd_update(args: argparse.Namespace, root: Path, uv: str) -> int:
    """Check for, and (unless ``--check``) apply, the latest release in place, then re-sync dependencies.

    Unlike the launch-time offer, this ignores the skip/throttle state (running ``update`` is itself the
    intent to update now). It refuses to overlay an install whose files are owned by winget. In a git
    checkout it performs the dependency-sync half of an update, so the historical ``git pull`` followed by
    ``update.cmd`` workflow remains safe even though git—not the self-updater—owns the source files.
    """
    repo_override: str | None = getattr(args, "repo", None) or None
    _apply_cache_mode_flag(args)

    if args.check:
        info = updater.check_for_update(root, repo=repo_override)
        channel_note = " (beta channel)" if info.channel == "beta" else ""
        if info.latest is None:
            print("Could not determine the latest version (the update check failed).", file=sys.stderr)
            return 1
        if info.available:
            print(f"Update available{channel_note}: {info.current} -> {info.latest}")
        else:
            print(f"Up to date ({info.current}){channel_note}.")
        return 0

    # A git pull has already performed the source half of the update. Converge its environment instead of
    # refusing `update`: old operators were historically taught `git pull` followed by the update script,
    # and that path must remain a valid migration from pre-bootstrap releases.
    method = updater.resolve_install_method(root)
    if method == "dev":
        print("Git checkout detected. Git updates the source, so only the dependencies are synced.")
        rc = _sync(uv, root, cli_flag=args.backend, options=_sync_options(args))
        if rc != 0:
            print("The dependency sync did not complete. Fix the error above and re-run update.", file=sys.stderr)
            return rc
        print("Git checkout dependencies are up to date.")
        return 0

    # Gate before the network call on the remaining apply path: winget owns both source and version state.
    allowed, reason = updater.self_update_allowed(root)
    if not allowed:
        print(reason, file=sys.stderr)
        return 1

    info = updater.check_for_update(root, repo=repo_override)
    channel_note = " (beta channel)" if info.channel == "beta" else ""
    if info.latest is None:
        rc = _sync(uv, root, cli_flag=args.backend, options=_sync_options(args))
        if rc != 0:
            print(
                "Could not check for source updates, and the dependency sync did not complete. "
                "Resolve the reported error and re-run update.",
                file=sys.stderr,
            )
            return rc
        print(
            "Dependencies are up to date, but whether a newer release exists could not be checked. "
            "The worker can start. Re-run update later to check again.",
            file=sys.stderr,
        )
        return 1

    # Persist a --repo override as soon as the repo proves reachable (info.latest is not None), whether or
    # not an update is actually available. This covers the "switch to official channel" case where both repos
    # are at the same version: the user still wants future plain `update` runs to use the new origin.
    if repo_override:
        updater.write_repo_to_install_info(root, repo_override)

    if not info.available:
        msg = f"Already up to date ({info.current}){channel_note}."
        if repo_override:
            msg += f" Update origin set to {repo_override}."
        rc = _sync(uv, root, cli_flag=args.backend, options=_sync_options(args))
        if rc != 0:
            print(
                f"{msg} The dependency sync did not complete. Fix the error above and re-run update.",
                file=sys.stderr,
            )
            return rc
        print(msg)
        return 0

    if not args.yes and consent.is_interactive():
        answer = input(f"Update {info.current} -> {info.latest}{channel_note}? [Y/n] ")
        if answer.strip().lower() in ("n", "no"):
            print("Update cancelled.")
            return 1

    result = updater.perform_update(root, info)
    if not result.ok:
        print(f"Update failed: {result.message}", file=sys.stderr)
        return 1
    updater.clear_skip(root)
    updater.sync_arp_version(root, info.latest)

    # The overlay may have moved uv.lock; reconcile the venv now so the next launch starts on the new deps.
    # It may also have raised [tool.uv] required-version while the preserved bin/uv is still the version
    # that launched this bootstrap. Repair a versioned sidecar before issuing any project-aware uv command.
    try:
        uv = uvbin.ensure_compatible_uv(root, uv)
    except uvbin.UvCompatibilityError as error:
        print(
            f"{result.message} The update of the worker's uv did not complete: {error} The next launch retries it.",
            file=sys.stderr,
        )
        return 1
    # Hold the success line until the reconcile lands so a failed sync is not reported as a clean update
    # (the overlay invalidated the sync stamp, so the next launch retries the sync regardless).
    rc = _sync(uv, root, cli_flag=args.backend, options=_sync_options(args))
    if rc != 0:
        print(
            f"{result.message} The dependency sync did not complete. The next launch retries it.",
            file=sys.stderr,
        )
        return rc
    print(result.message)
    return 0


def _cmd_apply_bundle(args: argparse.Namespace, root: Path, uv: str) -> int:  # noqa: ARG001  (uv unused here)
    """Overlay an already-extracted release bundle onto this install, mirror-pruning the import roots.

    The one-line installers extract the downloaded release to a temp dir, copy it into place (so the shims
    and this bootstrap exist to run), then call this so a reinstall over an older version applies through
    the SAME pruning overlay the self-updater uses, rather than a plain unzip that would leave a renamed or
    removed module behind to shadow the new code. Stdlib-only, so it runs in the bare bootstrap environment
    before the venv exists.
    """
    bundle = Path(args.bundle).expanduser()
    if not bundle.is_dir():
        print(f"ERROR: bundle directory not found: {bundle}", file=sys.stderr)
        return 1
    try:
        updater.apply_bundle(bundle, root)
    except OSError as error:
        print(f"ERROR: could not apply the release bundle: {error}", file=sys.stderr)
        return 1
    print(f"Applied the release bundle to {root}. Source files the release no longer includes were removed.")
    return 0


def _cmd_install(args: argparse.Namespace, root: Path, uv: str) -> int:
    """One-shot first run: detect + persist backend with its provenance, sync, then launch the web dashboard."""
    resolved = backend_mod.resolve_backend(
        cli_flag=args.backend,
        env_value=os.environ.get(_BACKEND_ENV),
        detected=_detected_decision(root, may_prompt=True).final_token,
    )
    if resolved.token == detect.AMD_UNSUPPORTED:
        _print_amd_unsupported()
        return 2
    resolved = _offer_cpu_mode(args, resolved)
    if resolved.token == detect.CPU:
        _print_cpu_notice()
    _persist_backend(root, backend_mod.InstallRecord(token=resolved.token, source=resolved.source))
    _apply_cache_mode_flag(args)
    # The sync resolves the same token from the flag, the environment or the bin/backend just written, and
    # reads its provenance from there.
    rc = _sync(uv, root, cli_flag=args.backend, options=_sync_options(args))
    if rc != 0 or args.no_launch:
        return rc
    return runner.uv_run(uv, _LAUNCH_COMMANDS["web"], root=root)


def _build_parser() -> argparse.ArgumentParser:
    """Construct the argparse parser with one subcommand per bootstrap action."""
    parser = argparse.ArgumentParser(prog="bootstrap.py", description="AI Horde Worker bootstrap.")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_backend_flag(target: argparse.ArgumentParser) -> None:
        target.add_argument(
            "--backend",
            default=None,
            help=(
                "Use this torch build (cu126/cu130/cu132/cpu/rocm/rocm-windows) instead of the detected "
                "one or the one saved in bin/backend."
            ),
        )
        # Convenience shortcuts kept for back-compat with the old update-runtime.cmd/sh flag interface
        # (e.g. `update-runtime.cmd --cu126`); each is just `--backend <build>`.
        for build in ("cu126", "cu130", "cu132", "cpu", "rocm", "rocm-windows"):
            target.add_argument(
                f"--{build}",
                dest="backend",
                action="store_const",
                const=build,
                help=f"Shortcut for --backend {build}.",
            )

    def add_sync_flags(target: argparse.ArgumentParser) -> None:
        """Add the preview/hold/prune/cache-mode knobs (CLI flag > env var > default)."""
        target.add_argument(
            "--no-sync-preview",
            action="store_true",
            help="Skip the pre-sync download preview (env: HORDE_WORKER_SYNC_PREVIEW=0).",
        )
        target.add_argument(
            "--hold-torch",
            dest="hold_torch",
            action="store_const",
            const=True,
            default=None,
            help="Keep the installed torch/torchvision when no dependency requires the upgrade.",
        )
        target.add_argument(
            "--no-hold-torch",
            dest="hold_torch",
            action="store_const",
            const=False,
            help="Always take torch/torchvision upgrades (opposite of --hold-torch).",
        )
        target.add_argument(
            "--confirm-above-mb",
            type=int,
            default=None,
            help=f"Confirm before downloads larger than N MB on an interactive run (default {_DEFAULT_CONFIRM_MB}).",
        )
        target.add_argument(
            "--headless-policy",
            choices=["proceed", "hold"],
            default=None,
            help="What a non-interactive run does with a large optional upgrade. proceed installs it (the default). "
            "hold keeps the installed version.",
        )
        target.add_argument(
            "--no-prune",
            action="store_true",
            help="Do not remove old packages from the worker's uv cache after a successful sync.",
        )
        target.add_argument(
            "--skip-utilities",
            action="store_true",
            help="Do not install the image-utilities environment (env: HORDE_WORKER_SKIP_UTILITIES=1).",
        )
        target.add_argument(
            "--cache-mode",
            choices=["isolated", "shared"],
            default=None,
            help="Use the isolated worker cache (default) or uv's shared cache (env HORDE_WORKER_UV_CACHE_MODE).",
        )

    p_detect = sub.add_parser("detect", help="Detect the GPU/torch build for this machine.")
    add_backend_flag(p_detect)
    p_detect.add_argument("--write", action="store_true", help="Save the result to bin/backend.")

    p_sync = sub.add_parser("sync", help="Install/update dependencies for the selected build.")
    add_backend_flag(p_sync)
    add_sync_flags(p_sync)

    p_launch = sub.add_parser("launch", help="Start the worker (syncing first if needed).")
    p_launch.add_argument("mode", choices=["web", "terminal", "bridge", "host", "benchmark"])
    add_backend_flag(p_launch)
    # No sync flags here: launch only syncs on first run (no venv), where the preview is skipped anyway,
    # and argparse.REMAINDER below would otherwise swallow them as worker passthrough.
    p_launch.add_argument("rest", nargs=argparse.REMAINDER, help="Arguments passed through to the worker.")

    sub.add_parser("preload", help="Download/verify models, then exit.")

    p_install = sub.add_parser("install", help="Detect, sync, and launch (one-shot first run).")
    add_backend_flag(p_install)
    add_sync_flags(p_install)
    p_install.add_argument("--no-launch", action="store_true", help="Install only; do not start the worker.")

    p_run = sub.add_parser("run", help="Run an arbitrary command in the worker venv (uv run --no-sync).")
    p_run.add_argument("rest", nargs=argparse.REMAINDER, help="The command and its arguments.")

    p_apply = sub.add_parser(
        "apply-bundle",
        help="Copy an extracted release bundle over this install and remove source files it no longer includes. "
        "Used by the installers.",
    )
    p_apply.add_argument("bundle", help="Path to the extracted release bundle directory.")

    p_update = sub.add_parser("update", help="Update the worker to the latest release in place, then re-sync.")
    add_backend_flag(p_update)
    add_sync_flags(p_update)
    p_update.add_argument("--check", action="store_true", help="Only report whether an update is available.")
    p_update.add_argument("--yes", action="store_true", help="Apply without prompting (for non-interactive use).")
    p_update.add_argument(
        "--repo",
        default=None,
        metavar="OWNER/REPO",
        help=(
            "Pull releases from this repo instead of the recorded origin (env: HORDE_WORKER_UPDATE_REPO). "
            "Saved to bin/install-info on a successful check so future updates use the same origin "
            "without the flag. Use this to switch from a beta fork to the official release channel or "
            "vice versa (e.g. --repo Haidra-Org/horde-worker-reGen)."
        ),
    )

    return parser


_HANDLERS = {
    "detect": _cmd_detect,
    "sync": _cmd_sync,
    "launch": _cmd_launch,
    "preload": _cmd_preload,
    "install": _cmd_install,
    "run": _cmd_run,
    "update": _cmd_update,
    "apply-bundle": _cmd_apply_bundle,
}


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch to the matching bootstrap action; return its exit code."""
    argv = list(sys.argv[1:] if argv is None else argv)
    # Back-compat: the old runtime.cmd/.sh were a generic `uv run` wrapper, so things like
    # `runtime.cmd python -s download_models.py` (and the Dockerfiles README) pass a bare command. If the
    # first token is not a known subcommand (and not a flag), treat the whole line as `run <command...>`.
    if argv and not argv[0].startswith("-") and argv[0] not in _HANDLERS:
        argv = ["run", *argv]
    args = _build_parser().parse_args(argv)
    root = paths.install_root()
    try:
        uv = uvbin.ensure_compatible_uv(root)
    except uvbin.UvCompatibilityError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return _HANDLERS[args.command](args, root, uv)
