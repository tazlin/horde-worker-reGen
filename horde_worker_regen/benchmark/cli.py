"""The `horde-benchmark` command.

A benchmark runs test jobs of increasing difficulty and suggests settings for bridgeData.yaml.

Subcommands:
- ``run``: run the benchmark on one worker, with local test jobs and no connection to the horde.
- ``plan``: show what each probe needs and whether it would run or be skipped. No worker is started.
- ``download``: download the models the selected tiers need, ahead of a timed run.
- ``pricing-corpus``: run the fixed set of jobs whose stats records are used to fit a pricing model.
- ``corpus-preflight``: check that this machine can produce admissible pricing-corpus rows.
- ``soak``: run one mix of jobs continuously for a fixed time, to compare performance before and after a change.
- ``report``: re-render the markdown report from an existing output directory.
- ``monitor``: follow a run's progress.jsonl, live or as a replay.
- ``live``: generate load against a live AI Horde API (not implemented yet).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from horde_worker_regen.analysis.session_duty import (
    analyze_stats_files,
    discover_stats_sessions,
    render_session_duty_report,
)
from horde_worker_regen.benchmark.capabilities.capability import CapabilityKind
from horde_worker_regen.benchmark.enums import BenchTier
from horde_worker_regen.benchmark.soak import SOAK_MIXES

if TYPE_CHECKING:
    from collections.abc import Callable

    from horde_worker_regen.analysis.session_duty import SessionDutyReport
    from horde_worker_regen.benchmark.capabilities.catalog import CatalogOptions
    from horde_worker_regen.benchmark.capabilities.probe import CapabilityProbe
    from horde_worker_regen.benchmark.capabilities.result import CapabilityReport, MachineInfo
    from horde_worker_regen.benchmark.corpus_preflight import PreflightReport
    from horde_worker_regen.benchmark.download_progress import DownloadEvent, DownloadModelRow
    from horde_worker_regen.model_download_core import DownloadControls
    from horde_worker_regen.model_download_plan import DownloadPlan

_TIER_NAMES = ", ".join(tier.value for tier in BenchTier)
"""Every tier name, for the ``--tiers`` help text."""


def _add_run_parser(subparsers: argparse._SubParsersAction) -> None:
    """Add the ``run`` subcommand: the capability-engine benchmark (one warm worker, no per-probe rampup)."""
    run = subparsers.add_parser(
        "run",
        help="Run the benchmark: test jobs of increasing difficulty on one worker, then suggested settings "
        "for bridgeData.yaml.",
    )
    run.add_argument(
        "--tiers",
        default="sd15,sdxl",
        help=f"Comma-separated model tiers to test ({_TIER_NAMES}). flux, qwen and zimage are very large, so "
        "they run only when listed here, and are skipped when the machine cannot run them.",
    )
    run.add_argument(
        "--process-mode",
        default="real",
        choices=("fake", "dry_run", "real"),
        help="real runs jobs on the GPU. fake and dry_run test the benchmark itself and run no inference.",
    )
    run.add_argument("--out", type=Path, default=None, help="Output directory (default: benchmark_results/<ts>).")
    run.add_argument("--jobs-per-level", type=int, default=4)
    run.add_argument("--seconds", type=float, default=None, help="Optional overall time limit, including startup.")
    run.add_argument(
        "--job-budget", type=int, default=None, help="Optional job/form limit; otherwise derived from selected checks."
    )
    run.add_argument("--per-card", action="store_true", help="Export per-card settings even when testing one GPU.")
    run.add_argument(
        "--exhaustive",
        action="store_true",
        help="Use the developer capability catalog and per-tier soaks through the shared test harness.",
    )
    run.add_argument("--probe-timeout", type=float, default=900.0, help="Per-probe timeout in seconds.")
    run.add_argument("--only", default=None, help="Run a single probe by its capability slug (e.g. sd15-controlnet).")
    run.add_argument("--include-downloads", action="store_true", help="Include the ad-hoc lora download probe.")
    run.add_argument("--no-alchemy", action="store_true", help="Skip the alchemy probes.")
    run.add_argument("--no-features", action="store_true", help="Skip the feature probes.")
    run.add_argument("--no-concurrency", action="store_true", help="Skip the concurrency probes.")
    run.add_argument(
        "--exclude-capability",
        action="append",
        default=[],
        choices=[kind.value for kind in CapabilityKind],
        metavar="CAPABILITY",
        help="Skip one capability kind, in addition to anything the --no-* flags skip. Repeatable.",
    )
    run.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip joint confirmation (or the sustained-load soaks with --exhaustive). Disables assessment Apply.",
    )
    run.add_argument("--soak-minutes", type=float, default=5.0, help="Exhaustive per-tier soak duration (minutes).")
    run.add_argument(
        "--strict-duty",
        action="store_true",
        help="Fail a soak whose GPU duty cycle is under the 90%% target. Without this flag a miss is only reported.",
    )
    run.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show per-process state in the live view.",
    )


def _add_soak_parser(subparsers: argparse._SubParsersAction) -> None:
    """Add the ``soak`` subcommand: one sustained-traffic mix, run standalone as an A/B arm."""
    soak = subparsers.add_parser(
        "soak",
        help="Run one mix of jobs continuously for a fixed time and score it from the stats it exports.",
    )
    soak.add_argument(
        "--mix",
        default=SOAK_MIXES[0],
        choices=SOAK_MIXES,
        help=f"The mix of jobs to run (default: {SOAK_MIXES[0]}, modelled on measured production traffic).",
    )
    soak.add_argument(
        "--sequence-file",
        type=Path,
        default=None,
        metavar="PATH",
        help="A JSON file that lists the jobs of the scripted mix in serving order. The order repeats until the "
        "run ends. Required with --mix scripted and refused with any other mix.",
    )
    soak.add_argument("--minutes", type=float, default=20.0, help="How long to run the mix (default: 20).")
    soak.add_argument(
        "--process-mode",
        default="real",
        choices=("fake", "dry_run", "real"),
        help="real runs jobs on the GPU. fake and dry_run test the benchmark itself and run no inference.",
    )
    soak.add_argument("--out", type=Path, default=None, help="Output directory (default: benchmark_results/<ts>).")
    soak.add_argument(
        "--label",
        default="",
        help="A label for this run, such as 'baseline' or 'unload-on'. It is recorded in the run manifest.",
    )
    soak.add_argument(
        "--bridge-data",
        type=Path,
        default=Path("bridgeData.yaml"),
        help="Worker config to copy the throughput settings from (default: bridgeData.yaml).",
    )
    soak.add_argument(
        "--ignore-bridge-data",
        action="store_true",
        help="Copy nothing from the worker config. The run uses the benchmark defaults plus any --override.",
    )
    soak.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Set one config value for this run, over the worker config. Repeatable. To compare two runs, "
        "change this between them.",
    )
    soak.add_argument(
        "--no-loras",
        action="store_true",
        help="Remove every LoRA and textual-inversion reference from the mix. In real mode, pass this "
        "unless you give --shared-lora and --unique-lora. The scripted mix does not need it, because its LoRA "
        "references come from the sequence file.",
    )
    soak.add_argument(
        "--shared-lora",
        action="append",
        default=[],
        metavar="REFERENCE",
        help="A downloadable LoRA reference for the pool the mix reuses across jobs, so later uses come "
        "from the cache. Repeatable. Give at least 3. The scripted mix does not use this pool.",
    )
    soak.add_argument(
        "--unique-lora",
        action="append",
        default=[],
        metavar="REFERENCE",
        help="A downloadable LoRA reference for the pool the mix uses once each, so each use is a "
        "download. Repeatable. Give at least 8. The whole_card_streak and scripted mixes do not use this pool.",
    )
    soak.add_argument(
        "--lora-is-version",
        action="store_true",
        help="Treat every LoRA reference in the mix as a CivitAI version id. A version id "
        "identifies one file, so two runs use the same weights. Without this flag a numeric reference is a "
        "CivitAI model id and resolves to its latest version.",
    )


def _add_stage_selection_args(parser: argparse.ArgumentParser) -> None:
    """Add the stage-inclusion flags shared by ``plan`` and ``download`` (so the two stay in lockstep)."""
    parser.add_argument("--include-downloads", action="store_true", help="Include the ad-hoc download probe.")
    parser.add_argument("--no-alchemy", action="store_true", help="Skip the alchemy probes.")
    parser.add_argument("--no-features", action="store_true", help="Skip the feature probes.")
    parser.add_argument("--no-concurrency", action="store_true", help="Skip the concurrency probes.")
    parser.add_argument(
        "--exclude-capability",
        action="append",
        default=[],
        choices=[kind.value for kind in CapabilityKind],
        metavar="CAPABILITY",
        help="Skip one capability kind, in addition to anything the --no-* flags skip. Repeatable.",
    )


def _add_plan_parser(subparsers: argparse._SubParsersAction) -> None:
    plan = subparsers.add_parser(
        "plan",
        help="Show what each level needs and whether it would run or be skipped. No worker is started.",
    )
    plan.add_argument(
        "--tiers",
        default="sd15,sdxl",
        help=f"Comma-separated model tiers to plan ({_TIER_NAMES}).",
    )
    plan.add_argument(
        "--process-mode",
        default="real",
        choices=("fake", "dry_run", "real"),
        help="The VRAM, model, controlnet and CivitAI token checks apply only in real mode. In fake and "
        "dry_run every level runs.",
    )
    _add_stage_selection_args(plan)
    plan.add_argument(
        "--force",
        action="store_true",
        help="Show a level as RUN even when it needs more VRAM than the machine has, controlnet is not "
        "installed, or no CivitAI token is set. A flux, qwen or zimage level whose model is not downloaded "
        "is still skipped.",
    )
    plan.add_argument("--json", action="store_true", help="Emit the plan rows as JSON instead of a table.")


def _add_download_parser(subparsers: argparse._SubParsersAction) -> None:
    download = subparsers.add_parser(
        "download",
        help="Download the models the selected tiers need, so the timed benchmark is not slowed by "
        "downloading mid-run. Lists each model with its size and where it will be stored.",
    )
    download.add_argument(
        "--tiers",
        default="sd15,sdxl",
        help=f"Comma-separated model tiers whose models to download ({_TIER_NAMES}).",
    )
    # The download path always sets up the real worker env (so AIWORKER_CACHE_HOME resolves) and only ever
    # runs in real mode.
    download.set_defaults(process_mode="real")
    _add_stage_selection_args(download)
    download.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the download plan (which models, their size, where they go) without downloading anything.",
    )
    download.add_argument(
        "--json-progress",
        action="store_true",
        help="Emit structured, line-delimited progress events for a parent process (used by the TUI).",
    )
    download.add_argument(
        "--control-stdin",
        action="store_true",
        help="Read pause/resume/rate control commands (one JSON object per line) from stdin (used by the TUI).",
    )
    download.add_argument("--directml", type=int, default=None, help="DirectML device index (for Windows AMD GPUs).")


PRICING_CORPUS_TIERS: tuple[str, ...] = ("smoke", "standard", "census", "heavy")
"""Corpus tiers, shared by ``pricing-corpus`` and ``corpus-preflight`` so the two cannot drift."""


def _add_corpus_tier_argument(parser: argparse.ArgumentParser) -> None:
    """Add the shared ``--tier`` selection for the corpus subcommands."""
    parser.add_argument(
        "--tier",
        default="smoke",
        choices=PRICING_CORPUS_TIERS,
        help="smoke is a short subset that checks the corpus runs. standard is the set used to fit marginal "
        "costs, and takes hours. census runs every value of every categorical axis in the kudos manifest, "
        "plus a sample where several axes vary together, and takes about four hours. heavy is the census "
        "over the large baselines as well.",
    )


def _add_corpus_preflight_parser(subparsers: argparse._SubParsersAction) -> None:
    """Add the ``corpus-preflight`` subcommand: judge a machine before hours are spent measuring on it."""
    preflight = subparsers.add_parser(
        "corpus-preflight",
        help="Check that this machine can produce admissible pricing-corpus rows, and print the fix for "
        "each problem found. Nothing is downloaded and no worker is started.",
    )
    _add_corpus_tier_argument(preflight)
    preflight.add_argument(
        "--model",
        action="append",
        default=[],
        dest="heavy_models",
        metavar="MODEL",
        help="Heavy tier only. Check these models only, for a run that will be restricted to them. Repeatable.",
    )
    preflight.add_argument(
        "--machine",
        required=True,
        metavar="ID",
        help="An id for this machine that stays the same across runs. Lowercase with dashes, "
        "`<owner>-<gpu>` by convention.",
    )


def _add_pricing_corpus_parser(subparsers: argparse._SubParsersAction) -> None:
    """Add the ``pricing-corpus`` subcommand: the cost-attribution corpus used to fit a pricing model."""
    corpus = subparsers.add_parser(
        "pricing-corpus",
        help="Run the pricing corpus, a fixed set of jobs that covers each job setting in turn. Its stats "
        "records are training data for a cost model. Also writes a definition file that records which "
        "settings each job tested.",
    )
    _add_corpus_tier_argument(corpus)
    corpus.add_argument(
        "--machine",
        default=None,
        metavar="ID",
        help="An id for this machine that stays the same across runs. Lowercase with dashes, "
        "`<owner>-<gpu>` by convention. Every row the run produces is keyed on it, so it is required "
        "except for --dry-list and the smoke tier.",
    )
    corpus.add_argument(
        "--keep-learned-footprints",
        action="store_true",
        help=(
            "Keep the worker's learned VRAM footprints for this run. By default a corpus starts from an "
            "empty store, so that one tier's measured peaks do not price the next. Keeping them gives a "
            "warm start and less predictable results."
        ),
    )
    corpus.add_argument(
        "--skip-preflight",
        action="store_true",
        help="Run without checking that this machine can produce admissible rows (not recommended).",
    )
    corpus.add_argument(
        "--model",
        action="append",
        default=[],
        dest="heavy_models",
        metavar="MODEL",
        help="Heavy tier only. Run these models only, for a machine that holds some of them. Repeatable. "
        "The default is every heavy model.",
    )
    corpus.add_argument(
        "--job-budget",
        type=int,
        default=None,
        help="Census tier only. The most jobs the run may use, warmup included (default 950, about four "
        "hours). A smaller budget shortens only the part where several axes vary together. The per-axis "
        "sweeps keep their size.",
    )
    corpus.add_argument(
        "--emit-definition",
        type=Path,
        default=None,
        help="Write the definition file here instead of next to the session stats.",
    )
    corpus.add_argument(
        "--dry-list",
        action="store_true",
        help="Print the cell ids in run order and exit. Nothing is run and no worker is started.",
    )
    corpus.add_argument(
        "--lora-version-id",
        action="append",
        default=[],
        metavar="VERSION_ID",
        help="A real CivitAI LoRA version id for the LoRA cells (repeatable; the standard tier needs five).",
    )
    corpus.add_argument(
        "--ti-name",
        default=None,
        help="A real textual-inversion reference for the TI cell.",
    )
    corpus.add_argument(
        "--no-lora-eviction",
        action="store_true",
        help="Do not delete the corpus's LoRAs from the cache before the run. A LoRA still cached is then "
        "measured as a cache hit in the cell meant to measure its download.",
    )
    corpus.add_argument("--out", type=Path, default=None, help="Output directory (default: benchmark_results/<ts>).")
    corpus.add_argument(
        "--timeout",
        type=float,
        default=6.0 * 60.0 * 60.0,
        help="Overall run timeout in seconds (the standard tier is a multi-hour workload).",
    )
    # The corpus measures real inference costs; a fabricated duration is not a price.
    corpus.set_defaults(process_mode="real")


def _parse_tiers(raw_tiers: str) -> list[BenchTier] | None:
    """Parse the comma-separated ``--tiers`` value into tiers, or None on an unknown tier (logged)."""
    tiers: list[BenchTier] = []
    for token in (token.strip() for token in raw_tiers.split(",")):
        if not token:
            continue
        try:
            tiers.append(BenchTier(token))
        except ValueError:
            logger.error(f"Unknown tier {token!r}; valid tiers: {', '.join(tier.value for tier in BenchTier)}")
            return None
    return tiers


def _prepare_catalog(
    args: argparse.Namespace,
    tiers: list[BenchTier],
    *,
    probe_devices: bool = True,
) -> tuple[list[CapabilityProbe], MachineInfo, CatalogOptions]:
    """Apply the worker env, detect the machine, and build the capability catalog for the selection.

    Shared by ``plan`` and ``download`` so the preview an operator sees is built from the exact same
    catalog (and the same detected VRAM) ``run`` would execute. ``probe_devices`` controls the GPU
    enumeration: callers that do not use the device info (the ``download`` path discards it) pass False
    to skip the out-of-process torch/CUDA probe, which is otherwise a cold, multi-minute startup cost.
    """
    from horde_worker_regen.benchmark.capabilities.catalog import CatalogOptions, build_capability_catalog
    from horde_worker_regen.benchmark.capabilities.executor import detect_machine_info
    from horde_worker_regen.benchmark.worker_env import ensure_worker_env

    # The harness never reads bridgeData.yaml, so set AIWORKER_CACHE_HOME (and friends) here, before any
    # worker boots, so the real inference children resolve the worker's actual model directory instead of
    # hordelib's empty ./models fallback. Passing the tiers also opts into the beta reference when a beta
    # tier (qwen/zimage) is requested.
    ensure_worker_env(args.process_mode, tiers)
    machine = detect_machine_info(probe_devices=probe_devices and args.process_mode == "real")

    options = CatalogOptions(
        tiers=tiers,
        jobs_per_level=getattr(args, "jobs_per_level", 4),
        include_concurrency=not args.no_concurrency,
        include_features=not args.no_features,
        include_alchemy=not args.no_alchemy,
        include_downloads=args.include_downloads,
        excluded_kinds={CapabilityKind(value) for value in getattr(args, "exclude_capability", [])},
        probe_timeout_seconds=getattr(args, "probe_timeout", 900.0),
        total_vram_mb=machine.total_vram_mb,
    )
    probes = build_capability_catalog(options)
    if args.process_mode == "real":
        from horde_worker_regen.benchmark.assessment_policy import installed_models_for_tiers

        installed = installed_models_for_tiers(tiers)
        resolved: list[CapabilityProbe] = []
        for probe in probes:
            model = installed.get(probe.capability.tier)
            if model is None:
                resolved.append(probe)
                continue
            scenario = probe.scenario.model_copy(
                update={
                    "image_jobs": [spec.model_copy(update={"model": model}) for spec in probe.scenario.image_jobs],
                }
            )
            overrides = dict(probe.bridge_data_overrides)
            if "models_to_load" in overrides:
                overrides["models_to_load"] = [model]
            resolved.append(probe.model_copy(update={"scenario": scenario, "bridge_data_overrides": overrides}))
        probes = resolved
    return probes, machine, options


def _run_plan(args: argparse.Namespace) -> int:
    """Print each probe's resource requirements and predicted verdict against the detected machine."""
    from horde_worker_regen.benchmark.capabilities.plan_preview import build_capability_plan_rows
    from horde_worker_regen.benchmark.progress_console import format_plan_table

    tiers = _parse_tiers(args.tiers)
    if tiers is None:
        return 2

    logger.info("Building benchmark plan (detecting hardware; no worker is started) ...")
    probes, machine, _options = _prepare_catalog(args, tiers)
    rows = build_capability_plan_rows(probes, machine=machine, process_mode=args.process_mode, force=args.force)

    if args.json:
        from horde_worker_regen.benchmark.progress_channel import encode_plan_rows

        # Sentinel-wrapped so a reader can isolate the payload from log lines/banners on this same stdout.
        print(encode_plan_rows(rows))  # noqa: T201
    else:
        print(format_plan_table(rows))  # noqa: T201
    return 0


def _format_download_plan(
    tiers: list[BenchTier],
    model_names: list[str],
    plan: DownloadPlan | None,
    annotator_row: DownloadModelRow | None = None,
) -> str:
    """Render the download plan as plain text: which models, their size, present-or-not, and where they go."""
    tier_label = ", ".join(tier.value for tier in tiers)
    lines = [f"Models needed for tiers {tier_label}: {len(model_names)}"]
    if plan is None:
        lines.append("  (model sizes and on-disk state could not be read. Each model is checked when downloading.)")
        lines.extend(f"  [unknown ] {name}" for name in model_names)
        return "\n".join(lines)

    for info in plan.models:
        tag = "on disk " if info.on_disk else "download"
        size = f"{info.size_bytes / 1024**3:.1f} GB" if info.size_bytes else "size unknown"
        path = info.target_path or "(path unknown)"
        lines.append(f"  [{tag}] {info.name} ({size})  ->  {path}")

    free = "unknown" if plan.free_disk_bytes is None else f"{plan.free_disk_bytes / 1024**3:.1f} GB free"
    lines.append(
        f"Already present: {plan.present_bytes / 1024**3:.1f} GB"
        f"  ·  To download: {plan.to_download_bytes / 1024**3:.1f} GB"
        f"  ·  Volume: {free}",
    )
    if not plan.fits:
        lines.append(f"  WARNING: not enough free disk space, about {plan.shortfall_bytes / 1024**3:.1f} GB short.")
    if annotator_row is not None:
        size = f"~{annotator_row.size_bytes / 1024**3:.1f} GB" if annotator_row.size_bytes else "size unknown"
        lines.append(f"Controlnet annotators (downloaded on first use): {size}")
    return "\n".join(lines)


def _catalog_control_types(probes: list[CapabilityProbe]) -> list[str]:
    """Return the distinct controlnet ``control_type``s any probe in the catalog exercises (may be empty)."""
    return sorted({job.control_type for probe in probes for job in probe.scenario.image_jobs if job.control_type})


def _catalog_post_processors(probes: list[CapabilityProbe]) -> list[str]:
    """Return the distinct post-processor names any probe in the catalog exercises (may be empty)."""
    return sorted(
        {
            post_processor
            for probe in probes
            for job in probe.scenario.image_jobs
            for post_processor in (job.post_processing or ())
        },
    )


def _controlnet_annotator_row(
    control_types: list[str],
    *,
    on_disk: bool = False,
    size_bytes: int | None = None,
) -> DownloadModelRow | None:
    """Build the synthetic annotator plan row for *control_types*, or None when none apply.

    Pure and import-light on purpose: ``on_disk`` (resolved torch-free from the annotator catalog) and the
    optional ``size_bytes`` (a hordelib ROM figure the caller supplies only on the real-download path) are
    passed in, so the dry-run preview can build this row without the cold hordelib import that once timed the
    preview out.
    """
    if not control_types:
        return None
    from horde_worker_regen.benchmark.download_progress import DownloadModelRow

    return DownloadModelRow(
        name="ControlNet annotators",
        size_bytes=size_bytes or None,
        on_disk=on_disk,
        target_path="(annotator cache)",
        is_aux=True,  # a synthetic feature row; fetched via the annotator preload, never as an image model
    )


def _download_controlnet_annotators(*, directml: int | None) -> bool:
    """Download (and verify) the controlnet annotators via the worker's standard preload path.

    Mirrors ``download_process._download_controlnet_models``: idempotent and fast once the on-disk preload
    marker exists, so it is safe to call even when annotators are already present. Returns success.
    """
    import hordelib
    from hordelib.api import SharedModelManager

    extra_comfyui_args = [f"--directml={directml}"] if directml is not None else []
    hordelib.initialise(extra_comfyui_args=extra_comfyui_args)
    return bool(SharedModelManager.preload_annotators())


def _start_stdin_control_thread() -> DownloadControls:
    """Apply pause/resume/rate control lines from stdin to a DownloadControls, live during a download.

    The TUI's download modal writes one JSON control object per line to this subprocess's stdin; a daemon
    reader thread folds them into the controls the shared download core reads each chunk.
    """
    import threading

    from horde_worker_regen.benchmark.download_progress import decode_download_control
    from horde_worker_regen.model_download_core import DownloadControls

    controls = DownloadControls()

    def _reader() -> None:
        for line in sys.stdin:
            control = decode_download_control(line)
            if control is None:
                continue
            if control.cmd == "pause":
                controls.set_paused(True)
            elif control.cmd == "resume":
                controls.set_paused(False)
            elif control.cmd == "rate":
                controls.set_rate_limit(control.kbps)

    threading.Thread(target=_reader, name="benchmark-download-control", daemon=True).start()
    return controls


def _download_compvis_models(
    model_names: list[str],
    *,
    emit: Callable[[DownloadEvent], None],
    json_progress: bool,
    controls: DownloadControls | None = None,
) -> int:
    """Download each named image checkpoint; a thin alias for the compvis category of the shared core."""
    return _download_category_models(
        "compvis",
        model_names,
        emit=emit,
        json_progress=json_progress,
        controls=controls,
    )


def _download_category_models(
    category: str,
    model_names: list[str],
    *,
    emit: Callable[[DownloadEvent], None],
    json_progress: bool,
    controls: DownloadControls | None = None,
) -> int:
    """Download each named *category* model via the shared download core; return how many failed.

    The category name is also the ``SharedModelManager`` attribute that owns it (``compvis``, ``controlnet``,
    ``esrgan``, ...), so one path fetches image checkpoints and aux feature checkpoints alike with the same
    dedup + validate/retry the worker's download process uses
    (:func:`horde_worker_regen.model_download_core.ensure_models_present`). Checkpoints need only the model
    managers, not a full ``hordelib.initialise()`` (no torch/ComfyUI), which keeps this phase light and
    GPU-free.
    """
    from hordelib.api import SharedModelManager

    from horde_worker_regen.benchmark.download_progress import DownloadEvent
    from horde_worker_regen.model_download_core import ModelProgress, ensure_models_present

    SharedModelManager(do_not_load_model_mangers=True)
    SharedModelManager.load_model_managers()
    manager = SharedModelManager.manager.get_model_manager_instance(category)
    if manager is None:
        logger.error(f"Failed to load the {category!r} model manager; cannot download {model_names}.")
        return len(model_names)

    def on_start(name: str, index: int, total: int) -> None:
        emit(DownloadEvent(kind="model_started", name=name, index=index, total=total))
        if not json_progress:
            logger.info(f"[{index}/{total}] Downloading {name} ...")

    def on_progress(name: str, index: int, total: int, progress: ModelProgress) -> None:
        emit(
            DownloadEvent(
                kind="model_progress",
                name=name,
                index=index,
                total=total,
                downloaded_bytes=progress.downloaded_bytes,
                total_bytes=progress.total_bytes,
                speed_bps=progress.speed_bps,
                eta_seconds=progress.eta_seconds,
            ),
        )

    def on_finish(name: str, index: int, total: int, ok: bool) -> None:
        if not ok:
            logger.error(f"[{index}/{total}] Failed to download {name}.")
        elif not json_progress:
            logger.success(f"[{index}/{total}] {name}: done.")
        emit(DownloadEvent(kind="model_finished", name=name, index=index, total=total, ok=ok))

    outcome = ensure_models_present(
        manager,
        list(model_names),
        controls=controls,
        on_model_start=on_start,
        on_progress=on_progress,
        on_model_finish=on_finish,
    )
    return outcome.failed


def _run_download(args: argparse.Namespace) -> int:
    """Download the checkpoints the selected tiers need, after showing exactly what will be fetched and where."""
    from horde_worker_regen.benchmark.download_progress import (
        DownloadEvent,
        DownloadModelRow,
        encode_download_event,
    )
    from horde_worker_regen.benchmark.requirements import (
        annotators_present_offline,
        controlnet_checkpoint_files,
        models_disk_plan,
        post_processor_model_files,
    )

    tiers = _parse_tiers(args.tiers)
    if tiers is None:
        return 2

    # The download path only needs the model set (it discards the machine info), so skip the GPU probe:
    # its cold out-of-process torch import is pointless here and, on a cold .exe install, was the dominant
    # cost behind the "Could not work out the download plan: timed out" preview failure. The probed VRAM
    # only sizes the post-processing sweep's *resolution*, which does not change which models are fetched.
    logger.info("Resolving the models the selected tiers need (no worker is started) ...")
    probes, _machine, _options = _prepare_catalog(args, tiers, probe_devices=False)
    model_names = sorted({name for probe in probes for name in probe.scenario.models_referenced()})
    if not model_names:
        logger.warning("The selected tiers reference no image checkpoints; nothing to download.")
        return 0

    plan = models_disk_plan(model_names)
    json_progress: bool = args.json_progress
    controls = _start_stdin_control_thread() if getattr(args, "control_stdin", False) else None

    # A feature exercises more than image checkpoints: controlnet needs its control-type checkpoints AND the
    # annotator ROMs, and post-processing needs its own models. Surface every such file as an explicit plan
    # row with real on-disk state, resolved torch-free from the model reference (no cold hordelib import), so
    # the preview never tells an operator with partially-present controlnets that nothing is missing.
    control_types = _catalog_control_types(probes)
    post_processors = _catalog_post_processors(probes)
    feature_files = controlnet_checkpoint_files(control_types) + post_processor_model_files(post_processors)

    # Annotator presence is now answered torch-free via the reference's annotator catalog (the dry-run no
    # longer has to hardcode them missing to dodge a cold hordelib import). The controlnet *extra*
    # (onnxruntime) is only checkable through hordelib, so that one probe stays on the real-download path.
    annotators_present = annotators_present_offline(control_types) if control_types else None
    annotator_size: int | None = None
    if args.dry_run:
        cn_installed = None
    else:
        from horde_worker_regen.benchmark.requirements import _controlnet_annotator_bytes, controlnet_installed

        cn_installed = controlnet_installed() if control_types else None
        # Size the ROMs only here (the hordelib import that would slow the dry-run preview is off that path).
        if control_types and cn_installed is not False:
            annotator_size = _controlnet_annotator_bytes(control_types) or None
    annotator_row = (
        _controlnet_annotator_row(control_types, on_disk=annotators_present is True, size_bytes=annotator_size)
        if control_types and cn_installed is not False
        else None
    )

    def emit(event: DownloadEvent) -> None:
        if json_progress:
            # Sentinel-wrapped so the TUI can isolate each event from interleaved log lines on this stdout.
            print(encode_download_event(event))  # noqa: T201

    # Feature checkpoints are real model files (unlike the lazy annotator ROMs): a confidently-absent one is
    # fetched alongside the image checkpoints. ``on_disk is True`` keeps an undeterminable file (no reference)
    # out of the present set without claiming it missing.
    feature_rows = [
        DownloadModelRow(
            name=feature.name,
            size_bytes=feature.size_bytes,
            on_disk=feature.on_disk is True,
            target_path=feature.target_path,
            is_aux=True,  # controlnet/post-proc checkpoints: fetched via the aux pass, never as image models
        )
        for feature in feature_files
    ]
    feature_missing = [feature for feature in feature_files if feature.on_disk is False]
    feature_missing_bytes = sum(feature.size_bytes or 0 for feature in feature_missing)

    if plan is not None:
        rows = [
            DownloadModelRow(
                name=info.name,
                size_bytes=info.size_bytes,
                on_disk=info.on_disk,
                target_path=info.target_path,
            )
            for info in plan.models
        ]
        # Only count annotator bytes as "to download" when they are not already on disk.
        annotator_bytes = (
            annotator_row.size_bytes or 0 if annotator_row is not None and not annotator_row.on_disk else 0
        )
        rows.extend(feature_rows)
        if annotator_row is not None:
            rows.append(annotator_row)
        emit(
            DownloadEvent(
                kind="planned",
                models=rows,
                present_bytes=plan.present_bytes,
                # Fold the feature checkpoints and the annotator ROM into the displayed "to download" so the
                # count and the byte figure agree; fits/shortfall stay checkpoint-based (the sized constraint).
                to_download_bytes=plan.to_download_bytes + feature_missing_bytes + annotator_bytes,
                free_disk_bytes=plan.free_disk_bytes,
                fits=plan.fits,
                shortfall_bytes=plan.shortfall_bytes,
            ),
        )
        missing = [info.name for info in plan.models if not info.on_disk]
    else:
        unsized_rows = [DownloadModelRow(name=name) for name in model_names]
        unsized_rows.extend(feature_rows)
        if annotator_row is not None:
            unsized_rows.append(annotator_row)
        emit(DownloadEvent(kind="planned", models=unsized_rows))
        missing = model_names

    if not json_progress:
        print(_format_download_plan(tiers, model_names, plan, annotator_row))  # noqa: T201

    # A controlnet level needs annotators, but the extra is not installed: nothing to fetch, so tell the
    # operator how to enable it rather than silently omitting the annotators from the plan.
    if control_types and cn_installed is False:
        from horde_worker_regen.capabilities import controlnet_install_hint

        with contextlib.suppress(Exception):
            logger.warning(
                f"A selected level uses controlnet, but the controlnet extra is not installed, so its "
                f"annotators were skipped: {controlnet_install_hint()}",
            )

    # Fetch annotators only when the extra is present and they are not already on disk. ``preload_annotators``
    # is idempotent, but skipping the (slow) hordelib.initialise + verify when they are confirmed present
    # is what lets "all required models already on disk" be reported truthfully.
    fetch_annotators = bool(control_types) and cn_installed is not False and annotators_present is not True

    if not missing and not feature_missing and not fetch_annotators:
        logger.success("All required models are already on disk; nothing to download.")
        emit(DownloadEvent(kind="complete", downloaded=0, failed=0))
        return 0

    if args.dry_run:
        if not json_progress:
            todo = [f"{len(missing)} model(s)"] if missing else []
            if feature_missing:
                todo.append(f"{len(feature_missing)} feature model(s)")
            if fetch_annotators:
                todo.append("controlnet annotators")
            print(f"\nDry run: would fetch {', '.join(todo)}. Re-run without --dry-run to fetch.")  # noqa: T201
        emit(DownloadEvent(kind="complete", downloaded=0, failed=0))
        return 0

    if missing and plan is not None and not plan.fits:
        logger.error(
            f"Not enough free disk to download: about {plan.shortfall_bytes / 1024**3:.1f} GB short. "
            "Free up space or select fewer tiers.",
        )
        emit(DownloadEvent(kind="complete", downloaded=0, failed=len(missing), detail="insufficient disk"))
        return 1

    failed = 0
    if missing:
        failed = _download_compvis_models(
            missing,
            emit=emit,
            json_progress=json_progress,
            controls=controls,
        )

    # Fetch the absent feature checkpoints through the same shared core, one model manager per category, so a
    # controlnet/post-processing level finds its weights present rather than cold-loading them mid-run.
    feature_failed = 0
    feature_missing_by_category: dict[str, list[str]] = {}
    for feature in feature_missing:
        feature_missing_by_category.setdefault(feature.category, []).append(feature.name)
    for category, names in feature_missing_by_category.items():
        feature_failed += _download_category_models(
            category,
            names,
            emit=emit,
            json_progress=json_progress,
            controls=controls,
        )

    annotators_failed = 0
    if fetch_annotators:
        emit(DownloadEvent(kind="model_started", name="ControlNet annotators", index=1, total=1))
        if not json_progress:
            logger.info("Downloading controlnet annotators ...")
        annotators_ok = False
        try:
            annotators_ok = _download_controlnet_annotators(directml=args.directml)
        except Exception as e:  # noqa: BLE001 - annotators are best-effort; report, do not crash the download
            logger.error(f"Failed to download controlnet annotators: {type(e).__name__} {e}")
        if not annotators_ok:
            annotators_failed = 1
            logger.error("Controlnet annotators failed to download.")
        elif not json_progress:
            logger.success("Controlnet annotators: done.")
        emit(DownloadEvent(kind="model_finished", name="ControlNet annotators", index=1, total=1, ok=annotators_ok))

    total_failed = failed + feature_failed + annotators_failed
    total_items = len(missing) + len(feature_missing) + (1 if fetch_annotators else 0)
    emit(DownloadEvent(kind="complete", downloaded=total_items - total_failed, failed=total_failed))
    if total_failed:
        logger.error(f"{total_failed} of {total_items} item(s) failed to download.")
        return 1
    logger.success(f"Downloaded {total_items} item(s); the benchmark can now run them without a mid-run fetch.")
    return 0


def _setup_benchmark_file_logging(out_dir: Path) -> None:
    """Give the benchmark controller process its own on-disk log in the run directory.

    The controller's loguru otherwise goes only to its stderr: under the TUI that is captured to the
    run's ``console.log``, but a CLI run leaves it on the terminal only, so nothing of the controller's
    own diagnostics (level lifecycle, abort reasons, "level died without a result", and (in warm mode,
    where the harness runs in-process here) the entire warm session) survives on disk. This writes
    those to ``controller.log`` for both paths. Writes are synchronous so a controller crash keeps its
    final lines. It also points the operator at the per-process child logs, which hordelib writes to
    ``logs/`` relative to the working directory (``bridge_*``/``stdout_*``/``stderr_*``/``trace_*``),
    not into the run directory, so a reader of the run dir knows where to look next.
    """
    with contextlib.suppress(Exception):
        out_dir.mkdir(parents=True, exist_ok=True)
        logger.add(
            out_dir / "controller.log",
            level="DEBUG",
            rotation="25 MB",
            retention=10,
            compression="zip",
            backtrace=True,
            diagnose=True,
        )
        logger.info(f"Benchmark controller log: {(out_dir / 'controller.log').resolve()}")
        logger.info(
            "Per-process worker (subprocess/grand-subprocess) logs are written by hordelib to "
            f"{Path('logs').resolve()} (bridge_*.log, stdout_*/stderr_*/trace_*, *.faulthandler).",
        )


def _run_run(args: argparse.Namespace) -> int:
    """Run the capability-probe benchmark on one warm worker and persist its report."""
    from horde_worker_regen.benchmark.capabilities.catalog import CatalogOptions
    from horde_worker_regen.benchmark.capabilities.executor import ProbeExecutor, detect_machine_info
    from horde_worker_regen.benchmark.progress_channel import (
        PROGRESS_FILENAME,
        JsonlProgressSink,
        MultiProgressSink,
        RampStarting,
    )
    from horde_worker_regen.benchmark.progress_console import ConsoleProgressSink
    from horde_worker_regen.benchmark.worker_env import ensure_worker_env

    if args.process_mode == "real" and not args.exhaustive and args.strict_duty:
        print("--strict-duty requires --exhaustive; bounded assessment does not measure sustained duty.")  # noqa: T201
        return 2

    tiers = _parse_tiers(args.tiers)
    if tiers is None:
        return 2

    out_dir: Path = args.out if args.out is not None else Path("benchmark_results") / time.strftime("%Y%m%d-%H%M%S")
    _setup_benchmark_file_logging(out_dir)

    progress_sink = MultiProgressSink(
        [JsonlProgressSink(out_dir / PROGRESS_FILENAME), ConsoleProgressSink(verbose=args.verbose)],
    )
    progress_sink.emit(
        RampStarting(
            run_id=out_dir.name,
            process_mode=args.process_mode,
            phase="loading worker environment and detecting hardware",
        ),
    )

    # The harness never reads bridgeData.yaml, so set AIWORKER_CACHE_HOME (and friends) before booting the
    # worker, so the real inference children resolve the worker's model directory. Passing the tiers opts
    # into the beta reference when any requested tier is in BETA_TIERS.
    ensure_worker_env(args.process_mode, tiers)
    machine = detect_machine_info(probe_devices=args.process_mode == "real" and args.exhaustive)

    options = CatalogOptions(
        tiers=tiers,
        jobs_per_level=args.jobs_per_level,
        include_concurrency=not args.no_concurrency,
        include_features=not args.no_features,
        include_alchemy=not args.no_alchemy,
        include_downloads=args.include_downloads,
        excluded_kinds={CapabilityKind(value) for value in args.exclude_capability},
        probe_timeout_seconds=args.probe_timeout,
        total_vram_mb=machine.total_vram_mb,
    )
    try:
        if args.process_mode == "real" and not args.exhaustive:
            import asyncio

            from horde_worker_regen.benchmark.assessment import OperatorAssessment

            report = asyncio.run(
                OperatorAssessment(
                    catalog_options=options,
                    out_dir=out_dir,
                    seconds=args.seconds,
                    max_jobs=args.job_budget,
                    validate=not args.no_validate,
                    only_probe=args.only,
                    progress_sink=progress_sink,
                    per_card=args.per_card,
                ).run_async()
            )
        else:
            executor = ProbeExecutor(
                catalog_options=options,
                process_mode=args.process_mode,
                machine=machine,
                out_dir=out_dir,
                run_soak=not args.no_validate,
                soak_seconds=args.soak_minutes * 60.0,
                strict_duty_cycle=args.strict_duty,
                only_probe=args.only,
                progress_sink=progress_sink,
            )
            report = executor.run()
    except Exception:
        logger.exception("The benchmark executor crashed.")
        raise
    finally:
        progress_sink.close()
    _record_capability_benchmark_in_app_state(report, out_dir)

    proven = sum(1 for probe in report.probes if probe.verdict == "proven")
    print(f"\nBenchmark complete: {proven}/{len(report.probes)} probes proven.")  # noqa: T201
    print(f"Report: {out_dir / 'report.md'}")  # noqa: T201
    if report.operator_assessment and report.budget is not None:
        print(f"Stop reason: {report.budget.stop_reason}")  # noqa: T201
    if report.findings:
        print(f"Findings: {len(report.findings)} (see the Findings section of the report)")  # noqa: T201
    if report.suggested_bridge_data.safe_to_apply:
        print("\nSuggested bridgeData:")  # noqa: T201
        print(report.suggested_bridge_data.as_yaml_block())  # noqa: T201
    else:
        print("\nNo combined operating profile was confirmed; no configuration is ready to apply.")  # noqa: T201
    return 0


def _evict_pinned_loras(version_ids: tuple[str, ...]) -> bool:
    """Evict the corpus's LoRA versions from the cache so the first use of each is a genuine miss.

    Deletion goes through the LoRA model manager's ``delete_lora`` (removing the file and its
    reference-db entry together), in a subprocess: the model-manager import chain must stay out of this
    process, which goes on to host the worker parent. An id that is already absent only draws the
    manager's not-found warning, so eviction is idempotent across reruns.

    Returns:
        True when the eviction subprocess completed; False when it failed, since running on without it
        would silently turn the miss cells into hit measurements.
    """
    import subprocess

    script = (
        "import sys\n"
        "from hordelib.model_manager.lora import LoraModelManager\n"
        "manager = LoraModelManager()\n"
        "for version_id in sys.argv[1:]:\n"
        "    manager.delete_lora(version_id)\n"
    )
    logger.info(f"Evicting {len(version_ids)} pinned LoRA version(s) so the miss cells measure real fetches.")
    result = subprocess.run([sys.executable, "-c", script, *version_ids], check=False)
    if result.returncode != 0:
        logger.error(f"LoRA eviction failed (exit {result.returncode}); refusing to run with a warm cache.")
        return False
    return True


def _reset_learned_footprints(*, keep: bool) -> bool:
    """Set the worker's learned VRAM footprint store aside before a corpus run, unless asked to keep it.

    The store carries every measured peak forward: a heavy tier's whole-card peaks would price the next
    tier's small models, and a standard run after it would hold its dispatches on room the earlier models
    needed. A corpus therefore starts from an empty store, for consistent and predictable rows, and the
    previous store is kept beside it under a stamped name so nothing the operator learned is lost. Ordinary
    benchmarks and the live worker keep updating the store as they always did.

    Returns:
        False when the store could not be moved, which the caller treats as a refusal to run.
    """
    from horde_worker_regen.app_state import default_app_state_dir
    from horde_worker_regen.process_management.resources.vram_footprints import FOOTPRINT_STORE_FILENAME

    store_path = default_app_state_dir() / FOOTPRINT_STORE_FILENAME
    if keep:
        logger.warning(
            f"Keeping the learned VRAM footprints at {store_path}: earlier measured peaks may price this run's cells.",
        )
        return True
    if not store_path.exists():
        logger.info("No learned VRAM footprint store to reset; the corpus starts from an empty store.")
        return True
    backup_path = store_path.with_name(f"{store_path.name}.pre-corpus-{time.strftime('%Y%m%d-%H%M%S')}")
    try:
        store_path.replace(backup_path)
    except OSError as move_error:
        logger.error(f"Could not set the learned VRAM footprint store aside ({move_error}); refusing to run.")
        return False
    logger.info(
        f"Reset the learned VRAM footprints for the corpus: the previous store is kept at {backup_path.name}.",
    )
    return True


def _pricing_corpus_bridge_overrides(tier: str) -> dict[str, object]:
    """Return the bridge capabilities a corpus tier's workload needs advertised.

    The harness derives its envelope from the workload, while the census also pins the complete capability
    surface explicitly: the corpus is a declared cross-capability measurement, so a future template or harness
    derivation change must not silently narrow what the worker offers.
    """
    if tier != "census":
        return {}
    return {
        "allow_controlnet": True,
        "extended_controlnet": True,
        "allow_img2img": True,
        "allow_inpainting": True,
        "allow_lora": True,
        "allow_post_processing": True,
    }


def _corpus_preflight_report(tier: str, machine_id: str | None, *, models: list[str]) -> PreflightReport:
    """Run the corpus preflight for a tier, with the worker's own environment applied first.

    The cache-home, on-disk-model and CivitAI-token checks all read the environment a worker run derives
    from ``bridgeData.yaml``, so applying it here is what makes those checks judge the same machine the
    run would measure.
    """
    from horde_worker_regen.benchmark.corpus_preflight import (
        corpus_bench_tiers,
        requires_kudos_manifest,
        run_preflight,
    )
    from horde_worker_regen.benchmark.worker_env import ensure_worker_env

    ensure_worker_env("real", corpus_bench_tiers(tier))
    return run_preflight(tier, machine_id, models=models, require_manifest=requires_kudos_manifest(tier))


def _corpus_build_options(args: argparse.Namespace) -> tuple[int, tuple[str, ...]]:
    """Return the census job budget and the heavy model set an invocation asked for, defaulted where unset."""
    from horde_worker_regen.benchmark.pricing_corpus import CENSUS_JOB_BUDGET, HEAVY_MODELS

    job_budget: int | None = getattr(args, "job_budget", None)
    heavy_models: list[str] = getattr(args, "heavy_models", None) or []
    return (
        job_budget if job_budget is not None else CENSUS_JOB_BUDGET,
        tuple(heavy_models) if heavy_models else HEAVY_MODELS,
    )


def _run_corpus_preflight(args: argparse.Namespace) -> int:
    """Print the corpus preflight for this machine and tier; exit non-zero when anything needs fixing."""
    from horde_worker_regen.benchmark.corpus_preflight import format_report
    from horde_worker_regen.benchmark.pricing_corpus import PricingCorpusError, build_pricing_corpus_scenario

    models: list[str] = []
    try:
        job_budget, heavy_models = _corpus_build_options(args)
        scenario, _definition = build_pricing_corpus_scenario(
            args.tier, job_budget=job_budget, heavy_models=heavy_models
        )
    except PricingCorpusError as error:
        # A tier that cannot be built is itself a preflight finding (the manifest check names the remedy),
        # so report the rest of the machine rather than exiting on the build failure.
        logger.warning(f"Could not build the {args.tier} corpus to resolve its models: {error}")
    else:
        models = scenario.models_referenced()

    report = _corpus_preflight_report(args.tier, args.machine, models=models)
    print(format_report(report))  # noqa: T201
    return 0 if report.passed else 1


def _run_pricing_corpus(args: argparse.Namespace) -> int:
    """Build (and, unless listing, run) the pricing corpus, persisting its definition artifact."""
    from horde_worker_regen.benchmark.corpus_bundle import BundleError, utc_stamp, write_bundle
    from horde_worker_regen.benchmark.corpus_preflight import corpus_bench_tiers, format_report, stamp_definition
    from horde_worker_regen.benchmark.pricing_corpus import (
        PRICING_CORPUS_LORA_VERSION_IDS,
        PRICING_CORPUS_TI_NAME,
        PricingCorpusError,
        build_pricing_corpus_scenario,
        write_definition_artifact,
    )
    from horde_worker_regen.benchmark.worker_env import ensure_worker_env
    from horde_worker_regen.harness import HarnessConfig, run_harness
    from horde_worker_regen.reference_helper import ensure_model_reference_manager_initialized
    from horde_worker_regen.stats_operations import default_stats_dir

    # Rows are keyed on the machine id, so a run that would produce unattributable rows is refused before
    # it starts. The smoke tier is exempt: it exists to prove the corpus runs, not to contribute rows.
    if args.machine is None and not args.dry_list and args.tier != "smoke":
        logger.error(
            f"The {args.tier} tier writes rows that are pooled across machines, so it needs --machine <id> "
            "(lowercase, dashes; `<owner>-<gpu>` by convention).",
        )
        return 2

    lora_version_ids = tuple(args.lora_version_id) if args.lora_version_id else PRICING_CORPUS_LORA_VERSION_IDS
    job_budget, heavy_models = _corpus_build_options(args)
    try:
        scenario, definition = build_pricing_corpus_scenario(
            args.tier,
            lora_version_ids=lora_version_ids,
            ti_name=args.ti_name if args.ti_name else PRICING_CORPUS_TI_NAME,
            job_budget=job_budget,
            heavy_models=heavy_models,
        )
    except PricingCorpusError as error:
        logger.error(str(error))
        return 2

    if args.dry_list:
        # Nothing is measured, so the artifact stays unstamped: it describes the corpus, not a run of it.
        if args.emit_definition is not None:
            write_definition_artifact(definition, args.emit_definition)
            logger.info(f"Wrote the corpus definition to {args.emit_definition.resolve()}.")
        for job in definition.jobs:
            print(f"{job.position:4d}  {job.permutation:8s}  {job.cell_id}")  # noqa: T201
        print(  # noqa: T201
            f"\n{len(definition.jobs)} jobs ({definition.warmup_job_count} warmup) over "
            f"{len(definition.cells)} cells. Shuffle seeds: {', '.join(definition.shuffle_seeds)}.",
        )
        return 0

    # Before anything is spent: the eviction below makes the LoRA cache colder, and the run itself is
    # hours long, so a machine that cannot produce admissible rows must be turned away here.
    if args.skip_preflight:
        logger.warning(
            "Preflight skipped: nothing has checked that this machine can produce admissible rows.",
        )
    else:
        report = _corpus_preflight_report(args.tier, args.machine, models=scenario.models_referenced())
        print(format_report(report))  # noqa: T201
        if not report.passed:
            logger.error("Preflight failed; fix what it names above, or re-run with --skip-preflight.")
            return 2

    definition = stamp_definition(definition, machine_id=args.machine, created_at=time.time())

    # The definition is named by machine and UTC time so runs from many contributors sort and pair on one
    # disk; the local stamp survives only for the unattributed smoke run.
    stamp = time.strftime("%Y%m%d-%H%M%S")
    definition_tag = (
        f"{definition.machine.machine_id}-{utc_stamp(definition.created_at)}"
        if definition.machine is not None and definition.created_at is not None
        else stamp
    )
    out_dir: Path = args.out if args.out is not None else Path("benchmark_results") / f"pricing-corpus-{stamp}"
    _setup_benchmark_file_logging(out_dir)
    if args.emit_definition is not None:
        definition_path = args.emit_definition
    else:
        # The artifact is the only key from a stats record back to the cell (and so to the axis values)
        # that produced it, so it lands with the stats stream rather than in a run directory that a later
        # reader of the stats has no reason to look in.
        definition_path = default_stats_dir() / f"pricing-corpus-{definition.tier}-{definition_tag}.json"
    write_definition_artifact(definition, definition_path)
    logger.info(f"Wrote the corpus definition to {definition_path.resolve()}.")

    if not any(cell.lora_version_ids for cell in definition.cells):
        logger.info(
            f"LoRA eviction skipped: the {definition.tier} tier has no LoRA cells, so no LoRA cache state "
            "can bias its measurements.",
        )
    elif args.no_lora_eviction:
        logger.warning(
            "LoRA eviction skipped: any pinned LoRA already cached makes its miss cell measure a hit.",
        )
    elif not _evict_pinned_loras(lora_version_ids):
        return 2

    if not _reset_learned_footprints(keep=args.keep_learned_footprints):
        return 2
    ensure_worker_env(args.process_mode, corpus_bench_tiers(definition.tier))
    # The corpus exists to price jobs, and price varies by model class, so every job's stats record must
    # include the model's real baseline. Initializing the reference here (a plain sync context, before the
    # harness event loop starts) is what lets the harness resolve real records instead of stubbing them.
    try:
        ensure_model_reference_manager_initialized()
    except Exception as reference_error:  # noqa: BLE001 - a reference miss degrades records, not the run
        logger.warning(
            f"Could not initialize the model reference ({type(reference_error).__name__}). Corpus records "
            "will use placeholder baselines.",
        )
    logger.info(
        f"Running the {definition.tier} pricing corpus: {len(definition.jobs)} jobs over "
        f"{len(definition.cells)} cells, models {', '.join(scenario.models_referenced())}.",
    )
    result = run_harness(
        HarnessConfig.from_scenario(
            scenario,
            process_mode=args.process_mode,
            timeout_seconds=args.timeout,
            bridge_data_overrides=_pricing_corpus_bridge_overrides(definition.tier),
        ),
    )
    logger.info(
        f"Corpus finished: {result.num_jobs_completed}/{result.num_jobs_expected} jobs completed, "
        f"{result.num_jobs_faulted} faulted, in {result.elapsed_seconds:.0f}s ({result.exit_reason}).",
    )
    if definition.machine is not None and args.emit_definition is None:
        try:
            bundle_dir = write_bundle(
                definition,
                definition_path=definition_path,
                stats_dir=default_stats_dir(),
                out_root=Path("benchmark_results"),
            )
        except BundleError as bundle_error:
            logger.error(f"The run finished but could not be bundled: {bundle_error}")
        else:
            logger.info(f"Bundled the run for hand-off: {bundle_dir.resolve()} (send this whole directory).")
    return 0 if result.succeeded else 1


_SOAK_START_MARGIN_SECONDS = 180.0
"""Headroom over the soak period for the cold boot and model load before the mix starts flowing."""

_SOAK_DRAIN_MARGIN_SECONDS = 60.0
"""Headroom after the soak period for in-flight jobs to finish and the worker to shut down cleanly."""

_SOAK_TOP_SLOT_DUTY_BUCKETS = 4
"""How many non-sampling slot-duty buckets the closing summary names."""


def _soak_stats_session(stats_dir: Path, known_session_ids: set[str]) -> tuple[str, list[Path]] | None:
    """The stats session this soak wrote, or None when the export produced nothing.

    Identified as a session id that was not present before the run, so a stats directory holding earlier
    sessions cannot be mistaken for this one. Falls back to the only session present when the directory
    held nothing beforehand, which is the first-run case.
    """
    sessions = discover_stats_sessions(stats_dir)
    fresh = [(session_id, paths) for session_id, paths in sessions if session_id not in known_session_ids]
    if fresh:
        return fresh[-1]
    if len(sessions) == 1 and not known_session_ids:
        return sessions[0]
    return None


def _print_soak_summary(report: SessionDutyReport, *, label: str, stats_paths: list[Path]) -> None:
    """Print the stats paths and the throughput headline a soak arm is compared on.

    Kudos is unavailable offline (no horde priced this work), so the throughput readings are the ones the
    worker measured itself: completed jobs, and the sampling slot-duty seconds that are the denoise time
    those jobs spent on the card. The remaining slot-duty buckets name what the empty slot-seconds were
    waiting on, which is where an arm's difference shows up.
    """
    print(f"\nStats: {', '.join(str(path.resolve()) for path in stats_paths)}")  # noqa: T201
    print(render_session_duty_report([report]))  # noqa: T201
    sampling_seconds = report.slot_duty_seconds.get("sampling", 0.0)
    arm = f" [{label}]" if label else ""
    print(  # noqa: T201
        f"soak{arm}: {report.completed_jobs} jobs completed, {sampling_seconds:.0f}s denoise "
        f"(sampling slot-duty). No kudos figure, because the horde did not price these jobs.",
    )
    other = sorted(
        ((name, seconds) for name, seconds in report.slot_duty_seconds.items() if name != "sampling"),
        key=lambda item: item[1],
        reverse=True,
    )[:_SOAK_TOP_SLOT_DUTY_BUCKETS]
    if other:
        buckets = "  ".join(f"{name} {seconds:.0f}s" for name, seconds in other)
        print(f"top non-sampling slot duty: {buckets}")  # noqa: T201


def _run_soak(args: argparse.Namespace) -> int:
    """Run one sustained-traffic soak mix and score it from the stats export it wrote."""
    from horde_worker_regen.benchmark.gate_driver import _parse_overrides
    from horde_worker_regen.benchmark.soak import (
        SEQUENCE_FILE_MIXES,
        SHARED_LORA_POOL_ONLY_MIXES,
        build_soak_mix_scenario,
        operator_throughput_overrides,
    )
    from horde_worker_regen.benchmark.worker_env import ensure_worker_env
    from horde_worker_regen.harness import HarnessConfig, run_harness
    from horde_worker_regen.reference_helper import ensure_model_reference_manager_initialized
    from horde_worker_regen.stats_operations import default_stats_dir

    try:
        cli_overrides = _parse_overrides(args.override)
        scenario = build_soak_mix_scenario(
            args.mix,
            soak_seconds=args.minutes * 60.0,
            shared_lora_references=args.shared_lora or None,
            unique_lora_references=args.unique_lora or None,
            include_auxiliary_references=not args.no_loras,
            lora_is_version=args.lora_is_version,
            sequence_file=args.sequence_file,
        )
    except (argparse.ArgumentTypeError, ValueError) as error:
        logger.error(str(error))
        return 2

    out_dir: Path = args.out if args.out is not None else Path("benchmark_results") / time.strftime("%Y%m%d-%H%M%S")
    _setup_benchmark_file_logging(out_dir)

    bridge_overrides: dict[str, object] = {}
    if not args.ignore_bridge_data:
        bridge_overrides.update(operator_throughput_overrides(args.bridge_data))
        if not bridge_overrides:
            logger.warning(
                f"No throughput fields were read from {args.bridge_data}; the soak runs on harness defaults, "
                "which are not the configuration this worker serves under.",
            )
    bridge_overrides.update(cli_overrides)

    reads_sequence_file = args.mix in SEQUENCE_FILE_MIXES
    if reads_sequence_file and (args.shared_lora or args.unique_lora):
        logger.warning(
            f"The {args.mix} mix takes its LoRA references from the sequence file, so --shared-lora and "
            "--unique-lora are ignored.",
        )
    uses_unique_pool = args.mix not in SHARED_LORA_POOL_ONLY_MIXES
    if not uses_unique_pool and args.unique_lora:
        logger.warning(f"The {args.mix} mix uses the shared LoRA pool only, so --unique-lora is ignored.")
    pools_supplied = bool(args.shared_lora) and (bool(args.unique_lora) or not uses_unique_pool)
    if args.process_mode == "real" and not args.no_loras and not pools_supplied and not reads_sequence_file:
        pool_flags = "--shared-lora/--unique-lora" if uses_unique_pool else "--shared-lora"
        logger.warning(
            f"The {args.mix} mix includes LoRA references, but they were not supplied, so its LoRA-bearing "
            "templates use synthetic names that cannot resolve: those jobs would measure the prefetch "
            f"failure path. Pass {pool_flags} with resolvable references, or --no-loras.",
        )

    ensure_worker_env(args.process_mode)
    if args.process_mode == "real":
        # Comparing two arms requires every stats record to include the model's real baseline. Initializing
        # the reference here (a plain sync context, before the harness event loop starts) is what lets the
        # harness resolve real records instead of stubbing them.
        try:
            ensure_model_reference_manager_initialized()
        except Exception as reference_error:  # noqa: BLE001 - a reference miss degrades records, not the run
            logger.warning(
                f"Could not initialize the model reference ({type(reference_error).__name__}). Soak records "
                "will use placeholder baselines.",
            )

    stats_dir = default_stats_dir()
    known_session_ids = {session_id for session_id, _ in discover_stats_sessions(stats_dir)}

    logger.info(
        f"Soaking the {scenario.name} mix for {args.minutes:.1f} min in {args.process_mode} mode "
        f"({len(scenario.image_jobs)} templates over {len(scenario.models_referenced())} models); "
        f"bridge overrides: {bridge_overrides or 'none'}.",
    )
    result = run_harness(
        HarnessConfig.from_scenario(
            scenario,
            process_mode=args.process_mode,
            timeout_seconds=args.minutes * 60.0 + _SOAK_START_MARGIN_SECONDS + _SOAK_DRAIN_MARGIN_SECONDS,
            bridge_data_overrides=bridge_overrides,
        ),
    )
    # The harness reconfigures loguru's sinks for the run, so the closing summary goes to stdout to
    # reach the operator, and to the log for the run directory's own record.
    finished = (
        f"Soak finished: {result.num_jobs_completed} jobs completed, {result.num_jobs_faulted} faulted, "
        f"in {result.elapsed_seconds:.0f}s ({result.exit_reason})."
    )
    logger.info(finished)
    print(f"\n{finished}")  # noqa: T201

    manifest: dict[str, object] = {
        "label": args.label,
        "mix": args.mix,
        "scenario_id": scenario.name,
        "minutes": args.minutes,
        "process_mode": args.process_mode,
        "loras_included": not args.no_loras,
        "lora_is_version": args.lora_is_version,
        "bridge_overrides": bridge_overrides,
        "jobs_completed": result.num_jobs_completed,
        "jobs_faulted": result.num_jobs_faulted,
        "elapsed_seconds": result.elapsed_seconds,
        "exit_reason": result.exit_reason,
    }
    if args.sequence_file is not None:
        manifest["sequence_file"] = str(args.sequence_file.resolve())
        manifest["sequence"] = [
            {"model": spec.model, "count": spec.count, "lora_count": len(spec.lora_names)}
            for spec in scenario.image_jobs
        ]

    session = _soak_stats_session(stats_dir, known_session_ids)
    if session is None:
        no_stats = (
            f"No stats session was written to {stats_dir} (the export is real-mode only), so this soak "
            "cannot be scored offline."
        )
        logger.warning(no_stats)
        print(no_stats)  # noqa: T201
    else:
        session_id, stats_paths = session
        manifest["stats_session_id"] = session_id
        manifest["stats_files"] = [str(path.resolve()) for path in stats_paths]
        _print_soak_summary(
            analyze_stats_files(session_id=session_id, paths=stats_paths),
            label=args.label,
            stats_paths=stats_paths,
        )

    manifest_path = out_dir / "soak.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(f"Run manifest: {manifest_path.resolve()}")  # noqa: T201
    return 0 if result.succeeded else 1


def _record_capability_benchmark_in_app_state(report: CapabilityReport, out_dir: Path) -> None:
    """Record a finished capability run in app state, best-effort (bookkeeping must not fail the run)."""
    try:
        from horde_worker_regen.app_state import AppStateStore, build_capability_benchmark_record

        record = build_capability_benchmark_record(report, results_dir=out_dir)
        AppStateStore().record_benchmark(record)
        logger.info(f"Recorded benchmark {record.run_id} in app state ({AppStateStore().path}).")
    except Exception as app_state_error:  # noqa: BLE001 - app-state bookkeeping must not fail the run
        logger.debug(f"Could not record benchmark in app state: {app_state_error}")


_MONITOR_POLL_SECONDS = 0.5
_MONITOR_IDLE_POLLS_BEFORE_EXIT = 3
"""Consecutive empty polls (with a report present) after which `monitor` concludes a finished run."""


def _run_monitor(args: argparse.Namespace) -> int:
    """Tail a run's ``progress.jsonl`` and render it live, for attaching to or replaying a ramp."""
    from horde_worker_regen.benchmark.progress_channel import PROGRESS_FILENAME, ProgressTailer, RampFinished
    from horde_worker_regen.benchmark.progress_console import format_progress_event

    out_dir: Path = args.out_dir
    progress_path = out_dir / PROGRESS_FILENAME
    if not progress_path.exists():
        logger.error(f"No {PROGRESS_FILENAME} found in {out_dir}")
        return 1

    tailer = ProgressTailer(progress_path)
    saw_ramp_finished = False
    idle_polls = 0
    while not saw_ramp_finished:
        events = tailer.poll()
        if not events:
            idle_polls += 1
            if (out_dir / "report.json").exists() and idle_polls >= _MONITOR_IDLE_POLLS_BEFORE_EXIT:
                break
            time.sleep(_MONITOR_POLL_SECONDS)
            continue
        idle_polls = 0
        for event in events:
            line = format_progress_event(event, verbose=args.verbose)
            if line is not None:
                print(line)  # noqa: T201
            if isinstance(event, RampFinished):
                saw_ramp_finished = True
    return 0


def _run_report(args: argparse.Namespace) -> int:
    """Re-render a run's markdown report from its persisted ``report.json``."""
    from horde_worker_regen.benchmark.capabilities.report_render import render_markdown
    from horde_worker_regen.benchmark.capabilities.result import CapabilityReport

    report_path = args.out_dir / "report.json"
    if not report_path.exists():
        logger.error(f"No report.json found in {args.out_dir}")
        return 1
    try:
        report = CapabilityReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        logger.error(f"Could not parse a capability report from {report_path}: {error}")
        return 1

    markdown = render_markdown(report)
    (args.out_dir / "report.md").write_text(markdown, encoding="utf-8")
    print(markdown)  # noqa: T201
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="horde-benchmark",
        description="A benchmark runs test jobs of increasing difficulty and suggests settings for bridgeData.yaml.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    _add_run_parser(subparsers)
    _add_plan_parser(subparsers)
    _add_download_parser(subparsers)
    _add_pricing_corpus_parser(subparsers)
    _add_corpus_preflight_parser(subparsers)
    _add_soak_parser(subparsers)

    report = subparsers.add_parser("report", help="Re-render the markdown report from an output directory.")
    report.add_argument("out_dir", type=Path)

    monitor = subparsers.add_parser("monitor", help="Follow a run's progress.jsonl, live or as a replay.")
    monitor.add_argument("out_dir", type=Path)
    monitor.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show the per-process state summary on each progress line.",
    )

    subparsers.add_parser("live", help="Generate load against a live AI Horde API (not implemented yet).")

    args = parser.parse_args(argv)

    if args.command == "run":
        return _run_run(args)
    if args.command == "plan":
        return _run_plan(args)
    if args.command == "download":
        return _run_download(args)
    if args.command == "pricing-corpus":
        return _run_pricing_corpus(args)
    if args.command == "corpus-preflight":
        return _run_corpus_preflight(args)
    if args.command == "soak":
        return _run_soak(args)
    if args.command == "report":
        return _run_report(args)
    if args.command == "monitor":
        return _run_monitor(args)
    if args.command == "live":
        logger.error("The live load-generation path is a separate phase and not implemented yet.")
        return 2
    return 2


if __name__ == "__main__":
    sys.exit(main())
