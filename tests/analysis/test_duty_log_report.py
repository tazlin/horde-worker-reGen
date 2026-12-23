"""Unit tests for the duty report: the bridge.log epoch parser, the clearance-hold digest and the CLI."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

from horde_worker_regen.analysis.duty_log_report import (
    ArbiterCause,
    IdleAttribution,
    IdleContext,
    IdleSegment,
    analyze_log,
    build_epoch_report,
    epoch_lines_for_stats_session,
    main,
    parse_clearance_hold,
    parse_duty_window,
    render_card_duty,
    render_clearance_hold_digest,
    render_idle_attribution,
    render_report,
    split_into_epochs,
    summarize_card_duty,
    summarize_clearance_holds,
    summarize_idle_attribution,
)
from horde_worker_regen.analysis.log_triage_cli import build_parser
from horde_worker_regen.process_management.resources.vram_footprints import (
    FOOTPRINT_STORE_FILENAME,
    FootprintKey,
    FootprintStage,
    LearnedFootprintStore,
    ResolutionBucket,
)
from tests.analysis.test_job_lifecycle import retry_history

# Two sessions in one appended log: each opens with a process-manager __init__ burst (the epoch
# boundary), prints a status block (identity + perf-mode config), then periodic duty-cycle lines. The
# second session is the "tuned" one (lower churn, higher duty) so a test can assert the split.
_LOG: str = """\
2026-06-19 18:21:00.000 | DEBUG    | horde_worker_regen.process_management.process_manager:__init__:503 - Models to load: [...]
2026-06-19 18:21:00.100 | DEBUG    | horde_worker_regen.process_management.process_manager:__init__:560 - Total RAM: 63.9 GB
2026-06-19 18:21:05.000 | INFO     | horde_worker_regen.reporting.status_reporter:_print_worker_info:425 -   dreamer_name: tazlin-tui-example | (v12.16.0) | horde user: Tazlin#6572 | num_models: 111 | custom_models: False | max_power: 32 (1024x1024) | max_threads: 1 | queue_size: 3 | safety_on_gpu: True
2026-06-19 18:21:05.100 | INFO     | horde_worker_regen.reporting.status_reporter:_print_worker_info:428 -   unload_models_from_vram_often: True | high_performance_mode: True | moderate_performance_mode: False | high_memory_mode: False
2026-06-19 18:24:00.000 | WARNING  | horde_worker_regen.process_management.process_manager:_log_duty_cycle_summary:1955 - GPU duty cycle 50% over last 180s (target 90%, source=nvml, busy=78%). biggest worker-side gaps: queue wait 26.5s/job, submit 3.4s/job; reload churn: 23 model swaps, 18 VRAM evictions. jobs: 15 done | 3 pending | 1 in-flight; processes: inf#1=WAITING_FOR_JOB
2026-06-19 18:27:00.000 | WARNING  | horde_worker_regen.process_management.process_manager:_log_duty_cycle_summary:1955 - GPU duty cycle 60% over last 180s (target 90%, source=nvml, busy=82%). biggest worker-side gaps: queue wait 16.5s/job, submit 4.2s/job; reload churn: 11 model swaps. jobs: 16 done | 3 pending | 1 in-flight; processes: inf#1=WAITING_FOR_JOB
2026-06-19 18:30:00.000 | WARNING  | horde_worker_regen.utils.disk_monitor:sample:71 - Low disk space on G:\\x: 0.1 GB free (floor: 20.0 GB). Model downloads and result writes may start failing.
2026-06-19 19:00:00.000 | DEBUG    | horde_worker_regen.process_management.process_manager:__init__:503 - Models to load: [...]
2026-06-19 19:00:05.000 | INFO     | horde_worker_regen.reporting.status_reporter:_print_worker_info:428 -   unload_models_from_vram_often: False | high_performance_mode: False | moderate_performance_mode: False | high_memory_mode: False
2026-06-19 19:03:00.000 | DEBUG    | horde_worker_regen.process_management.process_manager:_log_duty_cycle_summary:1946 - GPU duty cycle 92% over last 180s (target 90%, source=nvml, busy=96%). biggest worker-side gaps: queue wait 4.0s/job. jobs: 30 done | 4 pending | 1 in-flight; processes: inf#1=INFERENCE_STARTING
"""


class TestEpochSplitting:
    """Splitting an appended log into per-session epochs on the manager-init boundary."""

    def test_init_burst_collapses_to_one_boundary(self) -> None:
        """The two __init__ lines of session one are one epoch, not two."""
        epochs = split_into_epochs(_LOG.splitlines())
        assert len(epochs) == 2

    def test_preamble_before_first_boundary_is_dropped(self) -> None:
        """Lines before the first boundary do not create a phantom epoch."""
        lines = ["2026-06-19 18:20:00.000 | INFO | something before any session", *_LOG.splitlines()]
        assert len(split_into_epochs(lines)) == 2


class TestDutyLineParsing:
    """Parsing one duty-cycle line, including the decimal-safe gap and churn capture."""

    def test_gaps_with_decimals_parse(self) -> None:
        """The decimal in '26.5s/job' must not truncate the gap capture (regression guard)."""
        message = (
            "GPU duty cycle 50% over last 180s (target 90%, source=nvml, busy=78%). "
            "biggest worker-side gaps: queue wait 26.5s/job, submit 3.4s/job; "
            "reload churn: 23 model swaps, 18 VRAM evictions. jobs: 15 done"
        )
        window = parse_duty_window(message, None)
        assert window is not None
        assert window.duty_percent == 50
        assert window.busy_percent == 78
        assert window.gaps == {"queue wait": 26.5, "submit": 3.4}
        assert window.churn == {"model swaps": 23, "VRAM evictions": 18}

    def test_multi_card_breakdown_still_parses(self) -> None:
        """A multi-GPU worker's per-card parenthetical rides beside the headline without hiding the line."""
        message = (
            "GPU duty cycle 61% (card 0: 88%, card 1: 34%) over last 180s "
            "(target 90%, source=nvml, busy=78%). biggest worker-side gaps: queue wait 4.0s/job. jobs: 15 done"
        )
        window = parse_duty_window(message, None)
        assert window is not None
        assert window.duty_percent == 61
        assert window.window_seconds == 180
        assert window.busy_percent == 78
        assert window.gaps == {"queue wait": 4.0}

    def test_non_duty_line_returns_none(self) -> None:
        """A line that is not a duty-cycle report parses to None."""
        assert parse_duty_window("just some other log line", None) is None


class TestEpochReport:
    """End-to-end: the per-epoch aggregates a tuning comparison reads."""

    def test_two_epochs_with_config_and_aggregates(self) -> None:
        """Each epoch includes its own config, duty stats, churn totals, and disk-pressure low-water."""
        reports = analyze_log(_LOG.splitlines())
        assert len(reports) == 2

        first, second = reports
        assert first.config.num_models == 111
        assert first.config.unload_models_from_vram_often is True
        assert first.config.high_performance_mode is True
        assert first.mean_duty() == 55.0  # (50 + 60) / 2
        assert first.churn_totals() == {"model swaps": 34, "VRAM evictions": 18}
        assert first.min_disk_free_gb == 0.1

        # Second epoch is the tuned one: residency on, lower churn, at target.
        assert second.config.unload_models_from_vram_often is False
        assert second.config.high_performance_mode is False
        assert second.mean_duty() == 92.0
        assert second.churn_totals() == {}
        assert second.band_distribution()[">=90%"] == 1

    def test_top_gaps_ranked_biggest_first(self) -> None:
        """The aggregated per-job gaps are ordered largest-first for the report."""
        reports = analyze_log(_LOG.splitlines())
        gaps = list(reports[0].mean_gaps())
        assert gaps[0] == "queue wait"  # 21.5 mean >> submit ~3.8


_GOV_PREFIX = "horde_worker_regen.process_management.scheduling.pop_governor_registry:_default_log:200"


def _gov_enter(ts: str, name: str = "large_model_reentry") -> str:
    return f"2026-06-19 {ts} | INFO | {_GOV_PREFIX} - Pop governor ENTER: {name} (cooling down); expected ~180s"


def _gov_exit(ts: str, name: str = "large_model_reentry") -> str:
    return f"2026-06-19 {ts} | INFO | {_GOV_PREFIX} - Pop governor EXIT: {name} after 3m00s (1x this session, 3m00s total)"


def test_epoch_attributes_pop_governor_spell_time() -> None:
    """An ENTER/EXIT pair within an epoch is reconstructed into per-governor engaged seconds and rendered."""
    lines = [
        "2026-06-19 18:21:00.000 | DEBUG | horde_worker_regen.process_management.process_manager:__init__:503 - Models to load: [...]",
        _gov_enter("18:22:00.000"),
        "2026-06-19 18:23:00.000 | WARNING | horde_worker_regen.process_management.process_manager:_log_duty_cycle_summary:1955 - GPU duty cycle 50% over last 180s (target 90%, source=nvml, busy=78%). jobs: 1 done | 0 pending | 0 in-flight; processes: inf#1=WAITING_FOR_JOB",
        _gov_exit("18:25:00.000"),
    ]

    report = build_epoch_report(0, lines)

    assert report.governor_seconds.get("large_model_reentry") == 180.0
    rendered = render_report([report])
    assert "time not asking the horde for work" in rendered
    assert "the wait before returning to a large model" in rendered


def test_open_governor_spell_counts_to_epoch_end() -> None:
    """A spell still open at the last record is attributed up to that point, not dropped."""
    lines = [
        "2026-06-19 18:21:00.000 | DEBUG | horde_worker_regen.process_management.process_manager:__init__:503 - Models to load: [...]",
        _gov_enter("18:22:00.000", name="whole_card_residency"),
        "2026-06-19 18:24:00.000 | WARNING | horde_worker_regen.process_management.process_manager:_log_duty_cycle_summary:1955 - GPU duty cycle 50% over last 180s (target 90%, source=nvml, busy=78%). jobs: 1 done | 0 pending | 0 in-flight; processes: inf#1=WAITING_FOR_JOB",
    ]

    report = build_epoch_report(0, lines)

    assert report.governor_seconds.get("whole_card_residency") == 120.0


_HOLD_PREFIX = (
    "INFO     | horde_worker_regen.process_management.scheduling.inference_scheduler:_log_clearance_hold:6042 - "
)
_HOLD_TAIL = (
    ". The staged child waits for room (or samples via its lease-acquire timeout); this repeats at most once per "
    "distinct cause."
)
_DEFER_HOLD = (
    "Clearance held for process 4 (Flux.1-Schnell fp8 (Compact)): defer; candidate 13338MB (child already holds "
    "0MB) vs device free 4194MB, available 3038MB, reserve 0MB, outstanding reservations 554MB, noise buffer 602MB; "
    "reclaim run: none" + _HOLD_TAIL
)
"""A literal line ``InferenceScheduler._log_clearance_hold`` wrote on a worker; the regex is pinned to it."""
_MUTEX_HOLD = (
    "Clearance held for process 5 (Z-Image-Turbo): post_processing_coresidency; post-processing co-residency mutex "
    "held the card for an in-flight or pending chain" + _HOLD_TAIL
)


def _hold_line(stamp: str, process: int, model: str, candidate: int, available: int, reclaim: str) -> str:
    return (
        f"{stamp} | {_HOLD_PREFIX}Clearance held for process {process} ({model}): defer; candidate {candidate}MB "
        f"(child already holds 24MB) vs device free 9000MB, available {available}MB, reserve 0MB, outstanding "
        f"reservations 1000MB, noise buffer 602MB; reclaim run: {reclaim}{_HOLD_TAIL}"
    )


def _init_line(stamp: str) -> str:
    return f"{stamp} | DEBUG    | horde_worker_regen.process_management.process_manager:__init__:503 - Models to load"


class TestClearanceHoldParsing:
    """The clearance-hold line's arithmetic, per model."""

    def test_logged_defer_line_parses(self) -> None:
        """Every figure of a real defer line is read, so a reworded emitter fails here."""
        hold = parse_clearance_hold(f"2026-10-09 23:51:05.639 | {_HOLD_PREFIX}{_DEFER_HOLD}")

        assert hold is not None
        assert hold.timestamp == datetime(2026, 10, 9, 23, 51, 5, 639000)
        assert (hold.process_id, hold.model, hold.decision) == (4, "Flux.1-Schnell fp8 (Compact)", "defer")
        assert (hold.candidate_mb, hold.child_holds_mb, hold.device_free_mb, hold.available_mb) == (
            13338,
            0,
            4194,
            3038,
        )
        assert (hold.reserve_mb, hold.outstanding_mb, hold.noise_buffer_mb) == (0, 554, 602)
        assert hold.reclaim_run == "none"

    def test_unpriced_and_unmeasured_terms_parse_as_none(self) -> None:
        """The emitter's ``unpriced``, ``unreported`` and ``n/a`` spellings leave their figures unset."""
        line = (
            "Clearance held for process 3 (SDXL 1.0): defer; candidate unpriced (child already holds unreported) vs "
            "device free n/a, available n/a, reserve 512MB, outstanding reservations 0MB, noise buffer 602MB; "
            "reclaim run: release_cache, evict_idle_model" + _HOLD_TAIL
        )

        hold = parse_clearance_hold(line)

        assert hold is not None
        assert (hold.candidate_mb, hold.child_holds_mb, hold.device_free_mb, hold.available_mb) == (
            None,
            None,
            None,
            None,
        )
        assert hold.reserve_mb == 512
        assert hold.reclaim_run == "release_cache, evict_idle_model"

    def test_outstanding_by_unit_suffix_leaves_the_reclaim_value_whole(self) -> None:
        """The emitter's per-unit breakdown after the reclaim field is not read as part of the reclaim value."""
        line = (
            "Clearance held for process 4 (AlbedoBase XL 3.1): defer; candidate 9907MB (child already holds 24MB) vs "
            "device free 10851MB, available 9221MB, reserve 0MB, outstanding reservations 1029MB, noise buffer 602MB; "
            "reclaim run: none; outstanding by unit: dispatch_admission:4bb3a3bc@p3 1029MB (reports 1706MB)"
            + _HOLD_TAIL
        )

        hold = parse_clearance_hold(line)

        assert hold is not None
        assert hold.reclaim_run == "none"
        assert hold.outstanding_mb == 1029

    def test_mutex_hold_parses_without_arithmetic(self) -> None:
        """A post-processing co-residency hold is a hold with no figures."""
        hold = parse_clearance_hold(_MUTEX_HOLD)

        assert hold is not None
        assert hold.decision == "post_processing_coresidency"
        assert hold.candidate_mb is None
        assert hold.reclaim_run is None

    def test_digest_takes_medians_and_reclaim_distribution_per_model(self) -> None:
        """Holds group by model with median candidate, available and outstanding, and how many ran no reclaim."""
        lines = [
            _hold_line("2026-06-20 01:03:00.000", 1, "Model A", 8000, 3000, "none"),
            _hold_line("2026-06-20 01:04:00.000", 2, "Model A", 9000, 4000, "evict_idle_model"),
            _hold_line("2026-06-20 01:05:00.000", 1, "Model A", 10000, 5000, "none"),
            _hold_line("2026-06-20 01:06:00.000", 1, "Model B", 6000, 2000, "release_cache, evict_idle_model"),
            "2026-06-20 01:07:00.000 | INFO | something else",
        ]

        digests = summarize_clearance_holds(lines)

        assert [digest.model for digest in digests] == ["Model A", "Model B"]
        model_a = digests[0]
        assert model_a.hold_lines == 3
        assert model_a.decisions == {"defer": 3}
        assert (model_a.median_candidate_mb, model_a.median_available_mb, model_a.median_outstanding_mb) == (
            9000.0,
            4000.0,
            1000.0,
        )
        assert model_a.reclaim_runs == {"none": 2, "evict_idle_model": 1}
        rendered = "\n".join(render_clearance_hold_digest(digests))
        assert "times a job waited for free VRAM before sampling (clearance holds): 4" in rendered
        assert (
            "Model A: 3 (defer 3), median VRAM needed 9000MB, available 4000MB, reserved for other jobs 1000MB"
            in rendered
        )
        assert "steps taken to free VRAM: release_cache+evict_idle_model 1" in rendered


_SESSION_LOG_LINES = [
    _init_line("2026-06-19 22:00:00.000"),
    _hold_line("2026-06-19 22:10:00.000", 1, "Earlier Session Model", 7000, 1000, "none"),
    _init_line("2026-06-20 01:01:58.000"),
    _hold_line("2026-06-20 01:10:00.000", 2, "This Session Model", 8000, 2000, "none"),
]
"""Two sessions in one appended log; the stats file below is stamped four seconds after the second banner."""


class TestStatsSessionEpochMatch:
    """A stats session reads the log epoch that started on the host clock beside its filename stamp."""

    def test_epoch_nearest_the_stamp_is_chosen(self) -> None:
        """The epoch whose banner sits seconds before the stamp is the stats session's own."""
        lines = epoch_lines_for_stats_session(_SESSION_LOG_LINES, datetime(2026, 6, 20, 1, 2, 3))

        assert [digest.model for digest in summarize_clearance_holds(lines)] == ["This Session Model"]

    def test_no_epoch_near_the_stamp_reads_nothing(self) -> None:
        """A tail-capped log missing the session's banner yields no lines, never another session's holds."""
        assert epoch_lines_for_stats_session(_SESSION_LOG_LINES, datetime(2026, 6, 21, 9, 0, 0)) == []


def _write_bundle(root: Path) -> Path:
    """Write a minimal support bundle: one stats session, a two-session bridge.log and a footprint store."""
    stats_dir = root / "stats"
    stats_dir.mkdir(parents=True)
    sample = {
        "timestamp": 1000.0,
        "jobs_in_progress": 1,
        "process_state_summary": "inference#1=INFERENCE_PRIMED inference#2=WAITING_FOR_JOB",
        "dispatch_hold_bucket": "clearance_hold",
        "jobs_pending_inference": 1,
    }
    (stats_dir / "stats-v1.0.0-20260620-010203-000.jsonl").write_text(
        json.dumps({"event": "stats_sample", "sample": sample}) + "\n",
        encoding="utf-8",
    )
    logs_dir = root / "logs"
    logs_dir.mkdir()
    (logs_dir / "bridge.log").write_text("\n".join(_SESSION_LOG_LINES) + "\n", encoding="utf-8")
    config_dir = root / "config"
    config_dir.mkdir()
    store = LearnedFootprintStore(path=config_dir / FOOTPRINT_STORE_FILENAME)
    store.observe_peak(
        FootprintKey(
            model_baseline="stable_diffusion_xl",
            resolution_bucket=ResolutionBucket.LE_1024,
            platform="linux",
            stage=FootprintStage.SAMPLE,
            card_total_gb=24,
        ),
        9000.0,
    )
    store.save()
    return root


class TestDutyReportCli:
    """``horde-duty-report`` and ``horde-log duty`` run one report over a bundle."""

    def test_stats_report_adds_the_session_clearance_digest_and_footprints(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """With ``--logs`` the session's own epoch supplies the holds; the bundle's store is read by default."""
        bundle = _write_bundle(tmp_path / "bundle")
        monkeypatch.setattr(
            sys,
            "argv",
            ["horde-duty-report", "--stats", str(bundle / "stats"), "--logs", str(bundle / "logs"), "--last"],
        )

        main()

        output = capsys.readouterr().out
        assert "image processes sampling at once: 0 100.0% of 1 sample" in output
        assert "none sampling, a job is preparing to sample 100.0% (1 sample," in output
        assert "This Session Model: 1 (defer 1)" in output
        assert "Earlier Session Model" not in output
        assert "== Learned footprints (" in output
        assert "stable_diffusion_xl le_1024 24GB card sample [all]: watermark 9000MB" in output

    def test_json_carries_the_clearance_digest(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """The JSON keeps one object per session and adds its clearance holds."""
        bundle = _write_bundle(tmp_path / "bundle")
        monkeypatch.setattr(
            sys,
            "argv",
            ["horde-duty-report", "--stats", str(bundle / "stats"), "--logs", str(bundle / "logs"), "--json"],
        )

        main()

        payload = json.loads(capsys.readouterr().out)
        assert [hold["model"] for hold in payload[0]["clearance_holds"]] == ["This Session Model"]
        assert payload[0]["sampling_concurrency"]["total_samples"] == 1

    def test_horde_log_duty_runs_the_same_report(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        """``horde-log --help`` lists ``duty``, and the subcommand prints the duty report."""
        parser = build_parser()
        assert "duty" in parser.format_help()
        bundle = _write_bundle(tmp_path / "bundle")
        args = parser.parse_args(["duty", "--stats", str(bundle / "stats"), "--logs", str(bundle / "logs")])

        exit_code = args.func(args)

        output = capsys.readouterr().out
        assert exit_code == 0
        assert "== Stats session 20260620-010203 v1.0.0" in output
        assert "This Session Model: 1 (defer 1)" in output


_HOST_UTC_OFFSET_SECONDS = 7200.0
"""The synthetic host runs two hours ahead of UTC; the attribution recovers that from the dispatch stamps."""
_IDLE_DAY = "2026-06-20"
_DISPATCH_PREFIX = (
    "INFO     | horde_worker_regen.process_management.scheduling.inference_scheduler:_commit_dispatch:1 - "
)
_LEASE_PREFIX = "DEBUG    | horde_worker_regen.process_management.scheduling.clearance_lease:_clear:1 - "
_FIRST_STEP_PREFIX = (
    "DEBUG    | horde_worker_regen.process_management.scheduling.performance_model:on_job_finalized:1 - "
)
_GOVERNOR_PREFIX = (
    "INFO     | horde_worker_regen.process_management.scheduling.pop_governor_registry:_default_log:1 - "
)


def _local(clock: str) -> str:
    return f"{_IDLE_DAY} {clock}"


def _epoch_of(clock: str) -> float:
    local = datetime.strptime(_local(clock), "%Y-%m-%d %H:%M:%S.%f")
    return (local - datetime(1970, 1, 1)).total_seconds() - _HOST_UTC_OFFSET_SECONDS


_IDLE_LOG_LINES = [
    _init_line(_local("01:01:58.000")),
    f"{_local('01:10:03.500')} | {_DISPATCH_PREFIX}Starting inference for job aaaaaaaa on process 2",
    f"{_local('01:10:05.500')} | {_LEASE_PREFIX}Clearance lease on device 0: cleared process 2 into its "
    "load-and-sample window.",
    f"{_local('01:10:11.500')} | {_DISPATCH_PREFIX}Starting inference for job bbbbbbbb on process 1",
    f"{_local('01:10:12.000')} | {_FIRST_STEP_PREFIX}Job aaaaaaaa took 5.60s from dispatch to first step (cold) "
    "for signature stable_diffusion_xl|<=1.3MP|<=20|1|nocn|nohires",
    f"{_local('01:10:15.000')} | {_GOVERNOR_PREFIX}Pop governor ENTER: whole_card_residency (Model C holds the "
    "card (established)); expected ~45s",
    f"{_local('01:10:19.200')} | {_DISPATCH_PREFIX}Starting inference for job cccccccc on process 1",
    f"{_local('01:10:30.000')} | {_GOVERNOR_PREFIX}Pop governor EXIT: whole_card_residency after 15s "
    "(1x this session, 15s total)",
    f"{_local('01:10:31.000')} | {_GOVERNOR_PREFIX}Pop governor ENTER: model_stickiness",
]
"""One epoch with three idle stretches.

The first stretch (one to eight seconds past 01:10:00) ends when process 2 samples job aaaaaaaa: three seconds
before its dispatch, two before its sample grant and three after it. The second (11 to 13) ends on job
bbbbbbbb, which has no grant line. The third (16 to 18) has no local work inside a whole-card residency spell.
"""


def _idle_sample(second: int, *, sampling: int | None, hold: str | None = None, pending: int = 1) -> dict:
    lanes = " ".join(
        f"inference#{process}={'INFERENCE_STARTING' if process == sampling else 'WAITING_FOR_JOB'}"
        for process in (1, 2)
    )
    return {
        "timestamp": _epoch_of(f"01:10:{second:02d}.000"),
        "process_state_summary": f"post_process#3=WAITING_FOR_JOB {lanes}",
        "jobs_pending_inference": pending,
        "jobs_in_progress": 0 if sampling is None else 1,
        "dispatch_hold_bucket": hold,
    }


def _idle_samples() -> list[dict]:
    samples = [_idle_sample(0, sampling=1)]
    samples += [_idle_sample(second, sampling=None, hold="clearance_hold") for second in range(1, 9)]
    samples += [_idle_sample(9, sampling=2), _idle_sample(10, sampling=2)]
    samples += [_idle_sample(second, sampling=None, hold="resident_slot_busy") for second in range(11, 14)]
    samples += [_idle_sample(14, sampling=1), _idle_sample(15, sampling=1)]
    samples += [_idle_sample(second, sampling=None, pending=0) for second in range(16, 19)]
    samples += [_idle_sample(19, sampling=1), _idle_sample(20, sampling=1)]
    return samples


def _idle_jobs() -> list[dict]:
    dispatches = {"aaaaaaaa": ("01:10:03.500", "Model A"), "bbbbbbbb": ("01:10:11.500", "Model B")}
    return [
        {
            "job_id": f"{short}-0000-0000-0000-000000000000",
            "model_name": model,
            "stage_timestamps": {"INFERENCE_IN_PROGRESS": _epoch_of(clock)},
        }
        for short, (clock, model) in dispatches.items()
    ]


def _bucket_seconds(attribution: IdleAttribution, segment: IdleSegment, cause: str, model: str | None) -> float:
    return sum(
        bucket.seconds
        for bucket in attribution.buckets
        if bucket.segment is segment and bucket.cause == cause and bucket.model == model
    )


class TestIdleAttribution:
    """Each idle card-second lands on the timeline of the job whose sampling ended its stretch."""

    def test_a_stretch_splits_at_the_dispatch_and_the_grant(self) -> None:
        """Pre-dispatch, arbiter and child-load seconds follow the dispatch, grant and first-step lines."""
        attribution = summarize_idle_attribution(_idle_samples(), _IDLE_LOG_LINES, _idle_jobs())

        assert attribution is not None
        assert (attribution.window_seconds, attribution.idle_seconds, len(attribution.stretches)) == (21.0, 14.0, 3)
        assert _bucket_seconds(attribution, IdleSegment.PRE_DISPATCH, "pre-dispatch hold (clearance_hold)", None) == 3
        assert _bucket_seconds(attribution, IdleSegment.ARBITER, str(ArbiterCause.GRANTED), "Model A") == 2
        assert _bucket_seconds(attribution, IdleSegment.CHILD_LOAD, "cold", "Model A") == 3

    def test_a_stretch_without_a_grant_line_lands_in_the_no_grant_bucket(self) -> None:
        """A job that sampled with no sample grant logged puts its post-dispatch seconds in the no-grant bucket."""
        attribution = summarize_idle_attribution(_idle_samples(), _IDLE_LOG_LINES, _idle_jobs())

        assert attribution is not None
        assert _bucket_seconds(attribution, IdleSegment.ARBITER, str(ArbiterCause.NO_GRANT), "Model B") == 2
        assert (
            _bucket_seconds(attribution, IdleSegment.PRE_DISPATCH, "pre-dispatch hold (resident_slot_busy)", None) == 1
        )

    def test_a_stretch_inside_a_residency_spell_carries_the_residency_context(self) -> None:
        """Idle samples inside a whole-card residency spell are named by it and carry its context."""
        attribution = summarize_idle_attribution(_idle_samples(), _IDLE_LOG_LINES, _idle_jobs())

        assert attribution is not None
        (bucket,) = [
            bucket
            for bucket in attribution.buckets
            if bucket.cause == "no local work: pop governor whole_card_residency"
        ]
        assert bucket.segment is IdleSegment.PRE_DISPATCH
        assert bucket.context_seconds == {str(IdleContext.RUNG_2_RESIDENCY): 3.0}
        assert attribution.rung_2_episodes == 1

    def test_the_rendered_section_carries_the_figures(self) -> None:
        """The text groups the seconds by segment, cause and model with their share of idle."""
        attribution = summarize_idle_attribution(_idle_samples(), _IDLE_LOG_LINES, _idle_jobs())

        rendered = "\n".join(render_idle_attribution(attribution))

        assert "idle card-seconds by the next job's timeline: 14s of 21s (66.7%) over 3 stretches" in rendered
        assert "     pre-dispatch: 7s (50.0%)" in rendered
        assert "     arbiter: 4s (28.6%)" in rendered
        assert "       cold: 3s (21.4%); neither 3s" in rendered
        assert "         Model A: 3s (21.4%) over 1 stretches; neither 3s" in rendered
        assert "       no local work: pop governor whole_card_residency: 3s (21.4%); rung-2 residency 3s" in rendered


def _write_idle_bundle(root: Path, *, stats_stamp: str) -> Path:
    """Write a bundle whose stats session holds the idle samples and jobs beside the idle log."""
    stats_dir = root / "stats"
    stats_dir.mkdir(parents=True)
    rows = [{"event": "stats_sample", "sample": sample} for sample in _idle_samples()]
    rows += [{"event": "job_completed", "job": job} for job in _idle_jobs()]
    (stats_dir / f"stats-v1.0.0-{stats_stamp}-000.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    logs_dir = root / "logs"
    logs_dir.mkdir()
    (logs_dir / "bridge.log").write_text("\n".join(_IDLE_LOG_LINES) + "\n", encoding="utf-8")
    return root


class TestIdleAttributionInTheDutyReport:
    """``horde-log duty`` adds the idle attribution when a log is beside the stats."""

    def test_stats_report_adds_the_idle_attribution(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """The session's own epoch supplies the section."""
        bundle = _write_idle_bundle(tmp_path / "bundle", stats_stamp="20260620-010203")
        monkeypatch.setattr(
            sys,
            "argv",
            ["horde-duty-report", "--stats", str(bundle / "stats"), "--logs", str(bundle / "logs")],
        )

        main()

        output = capsys.readouterr().out
        assert "idle card-seconds by the next job's timeline: 14s of 21s (66.7%) over 3 stretches" in output
        assert "       no sample grant line: 2s (14.3%); neither 2s" in output

    def test_json_carries_the_idle_attribution(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """The JSON includes the same totals and buckets."""
        bundle = _write_idle_bundle(tmp_path / "bundle", stats_stamp="20260620-010203")
        monkeypatch.setattr(
            sys,
            "argv",
            ["horde-duty-report", "--stats", str(bundle / "stats"), "--logs", str(bundle / "logs"), "--json"],
        )

        main()

        idle = json.loads(capsys.readouterr().out)[0]["idle_attribution"]
        assert (idle["window_seconds"], idle["idle_seconds"], idle["stretch_count"]) == (21.0, 14.0, 3)
        assert idle["segment_seconds"] == {"pre-dispatch": 7.0, "arbiter": 4.0, "child load after grant": 3.0}
        child_load = [bucket for bucket in idle["buckets"] if bucket["segment"] == "child load after grant"]
        assert [(bucket["cause"], bucket["model"], bucket["seconds"]) for bucket in child_load] == [
            ("cold", "Model A", 3.0),
        ]

    def test_a_session_with_no_epoch_near_it_renders_no_section(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """A stats session whose start matches no epoch banner gets no idle attribution."""
        bundle = _write_idle_bundle(tmp_path / "bundle", stats_stamp="20260621-090000")
        monkeypatch.setattr(
            sys,
            "argv",
            ["horde-duty-report", "--stats", str(bundle / "stats"), "--logs", str(bundle / "logs")],
        )

        main()

        assert "idle card-seconds" not in capsys.readouterr().out


_CARD_LOG_LINES = [
    f"{_local('01:10:02.000')} | {_DISPATCH_PREFIX}Starting inference for job aaaaaaaa on process 2",
    f"{_local('01:10:07.000')} | {_DISPATCH_PREFIX}Starting inference for job cccccccc on process 3",
    f"{_local('01:10:08.000')} | {_DISPATCH_PREFIX}Starting inference for job bbbbbbbb on process 2",
]
"""A capture without a session banner. Process 2 runs card 0's jobs and process 3 runs card 1's job."""

_CARD_0_STATES = ["WAITING_FOR_JOB"] * 2 + ["INFERENCE_PRIMED"] + ["INFERENCE_STARTING"] * 5
_CARD_0_STATES += ["INFERENCE_PRIMED", "WAITING_FOR_JOB"]
_CARD_1_STATES = ["WAITING_FOR_JOB"] * 7 + ["PRELOADING_MODEL"] + ["INFERENCE_STARTING"] * 2


def _card_samples() -> list[dict]:
    """Ten one-second samples in which card 1 idles for six seconds behind jobs that card 0 later runs.

    The first three samples record a megapixelstep pause on card 1, the next two record its intake without a
    gate, and the rest omit the ``card_intake`` field, as an older worker's samples do.
    """
    samples: list[dict] = []
    for second, (card_0, card_1) in enumerate(zip(_CARD_0_STATES, _CARD_1_STATES, strict=True)):
        sample: dict = {
            "timestamp": _epoch_of(f"01:10:{second:02d}.000"),
            "process_state_summary": (
                f"safety#0=WAITING_FOR_JOB inference#2={card_0} inference#3={card_1} inference#4=WAITING_FOR_JOB"
            ),
        }
        if second < 5:
            sample["card_intake"] = [
                {"device_index": 0, "gate": None},
                {"device_index": 1, "gate": "megapixelstep_wait" if second < 3 else None},
            ]
        samples.append(sample)
    return samples


def _card_jobs(*, second_card: int = 1) -> list[dict]:
    rows = {
        "aaaaaaaa": (0, "01:10:00.000", "01:10:02.000"),
        "bbbbbbbb": (0, "01:10:01.000", "01:10:08.000"),
        "cccccccc": (second_card, "01:10:06.000", "01:10:07.000"),
    }
    return [
        {
            "job_id": f"{short}-0000-0000-0000-000000000000",
            "device_index": card,
            "time_popped": _epoch_of(popped),
            "stage_timestamps": {"INFERENCE_IN_PROGRESS": _epoch_of(dispatched)},
        }
        for short, (card, popped, dispatched) in rows.items()
    ]


class TestCardDuty:
    """A multi-card session's time is split by state for each card, from the stats and the dispatch lines."""

    def test_spawns_and_retry_waits_use_the_card_of_each_dispatch(self) -> None:
        """Waiting follows the next dispatch and the final device never moves the original lane."""
        lines = [_IDLE_DAY + line[10:] for line in retry_history()]
        jobs = _card_jobs()[:2]
        jobs[0]["device_index"] = 1
        jobs[1]["time_popped"] = _epoch_of("01:10:04.000")
        jobs[1]["stage_timestamps"]["INFERENCE_IN_PROGRESS"] = jobs[1]["time_popped"]
        samples = _card_samples()[1:9]
        for second, sample in enumerate(samples, 1):
            a = "INFERENCE_STARTING" if second == 2 or 4 <= second < 8 else "WAITING_FOR_JOB"
            b = "INFERENCE_STARTING" if second >= 6 else "WAITING_FOR_JOB"
            sample.update(
                process_state_summary=f"inference#3={a} inference#4={b}",
                image_jobs_undispatched=int(second == 1 or 3 <= second < 6),
            )
        first, second_card = summarize_card_duty(samples, lines, jobs)
        assert first.processes == [3]
        assert second_card.processes == [4]
        assert first.window_seconds == second_card.window_seconds == 8
        assert first.state_seconds["sampling"] == 5
        assert second_card.state_seconds["sampling"] == 3
        assert first.state_seconds["idle with a job of its own queued"] == 1
        assert second_card.state_seconds["idle with a job of its own queued"] == 3

    def test_queue_disagreement_does_not_count_as_starvation_or_empty(self) -> None:
        """Incomplete waits do not inflate the time attributed to a per-card gate."""
        samples = _card_samples()[:2]
        for sample in samples:
            sample.update(jobs_pending_inference=3, jobs_in_progress=3)
        samples[0]["image_jobs_undispatched"] = 3
        for card in summarize_card_duty(samples, _CARD_LOG_LINES, _card_jobs()):
            assert card.state_seconds == {"idle with incomplete queue evidence": 2.0}
            assert not card.starved_gate_seconds
        for sample in samples:
            sample.update(jobs_pending_inference=1, image_jobs_undispatched=1)
        assert summarize_card_duty(samples, _CARD_LOG_LINES, []) == []
        # One completed dispatch anchors the clock but its pop predates these samples.
        for sample in samples:
            sample["timestamp"] += 20
        for card in summarize_card_duty(samples, _CARD_LOG_LINES, _card_jobs()):
            assert card.state_seconds == {"idle with incomplete queue evidence": 2.0}

    def test_legacy_count_includes_running_images_and_excludes_text(self) -> None:
        """Count both queued and running images when checking the legacy pending figure."""
        sample = _card_samples()[3]
        sample.update(jobs_pending_inference=2, jobs_in_progress=3)
        jobs = _card_jobs()
        jobs[0]["stage_timestamps"]["DETACHED"] = _epoch_of("01:10:04.000")
        _, idle = summarize_card_duty([sample], _CARD_LOG_LINES, jobs)
        assert idle.state_seconds == {"idle with only other cards' jobs queued": 1.0}

    def test_each_card_gets_its_states_and_the_gate_behind_its_starved_seconds(self) -> None:
        """Card 1's six idle seconds behind card 0's jobs are split by the intake gate of each sample."""
        card_0, card_1 = summarize_card_duty(_card_samples(), _CARD_LOG_LINES, _card_jobs())

        assert (card_0.device_index, card_0.processes) == (0, [2])
        assert card_0.state_seconds == {
            "idle with a job of its own queued": 2.0,
            "a process loading or preparing": 2.0,
            "sampling": 5.0,
            "idle with nothing queued": 1.0,
        }
        assert card_0.starved_gate_seconds == {}
        assert (card_1.device_index, card_1.processes) == (1, [3])
        assert card_1.state_seconds == {
            "idle with only other cards' jobs queued": 6.0,
            "idle with a job of its own queued": 1.0,
            "a process loading or preparing": 1.0,
            "sampling": 2.0,
        }
        assert card_1.starved_gate_seconds == {"megapixelstep_wait": 3.0, "no per-card gate": 2.0, "not recorded": 1.0}

    def test_missing_lanes_and_completed_preloads(self) -> None:
        """A completed preload can accept work. Missing lanes cannot be assumed idle."""
        samples = _card_samples()
        samples[0]["process_state_summary"] = "inference#3=PRELOADED_MODEL"
        first, second = summarize_card_duty(samples, _CARD_LOG_LINES, _card_jobs())
        assert first.state_seconds["missing lane observations"] == 1.0
        assert second.state_seconds["idle with only other cards' jobs queued"] == 6.0

    def test_unserved_lane_and_replacement(self) -> None:
        """A process can move cards without a first job on its new card."""
        lines = [
            *_CARD_LOG_LINES,
            f"{_local('01:10:00.000')} | Starting inference process on PID 4 (device 2)",
            f"{_local('01:10:05.000')} | Starting inference process on PID 4 (device 3)",
        ]
        _, _, initial, later = summarize_card_duty(_card_samples(), lines, _card_jobs())
        assert initial.state_seconds["missing lane observations"] == 5.0
        assert initial.state_seconds["idle with only other cards' jobs queued"] == 5.0
        assert later.state_seconds["missing lane observations"] == 5.0
        assert later.state_seconds["idle with only other cards' jobs queued"] == 3.0

    def test_a_worker_with_one_card_has_no_split(self) -> None:
        """Every job ran on card 0, so the processes are on one card and the report does not split the time."""
        assert summarize_card_duty(_card_samples(), _CARD_LOG_LINES, _card_jobs(second_card=0)) == []
        assert render_card_duty([]) == []

    def test_the_gate_line_is_left_out_for_a_file_that_records_no_gate(self) -> None:
        """For samples without the intake field, the report prints the states and leaves out the gate line."""
        samples = [{key: value for key, value in sample.items() if key != "card_intake"} for sample in _card_samples()]

        rendered = "\n".join(render_card_duty(summarize_card_duty(samples, _CARD_LOG_LINES, _card_jobs())))

        assert "idle with only other cards' jobs queued 6s (60.0%)" in rendered
        assert "intake gate" not in rendered

    def test_the_report_adds_the_split_for_a_capture_without_the_session_start(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """The dispatch lines alone place the processes, so a log that begins mid-session is enough."""
        stats_dir = tmp_path / "stats"
        stats_dir.mkdir()
        rows = [{"event": "stats_sample", "sample": sample} for sample in _card_samples()]
        rows += [{"event": "job_completed", "job": job} for job in _card_jobs()]
        (stats_dir / "stats-v1.0.0-20260620-010203-000.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n",
            encoding="utf-8",
        )
        (tmp_path / "bridge.log").write_text("\n".join(_CARD_LOG_LINES) + "\n", encoding="utf-8")
        argv = ["horde-duty-report", "--stats", str(stats_dir), "--logs", str(tmp_path)]

        monkeypatch.setattr(sys, "argv", argv)
        main()
        output = capsys.readouterr().out
        monkeypatch.setattr(sys, "argv", [*argv, "--json"])
        main()
        card_duty = json.loads(capsys.readouterr().out)[0]["card_duty"]

        assert (
            "     card 1 (inference processes 3): sampling 2s (20.0%), a process loading or preparing 1s (10.0%), "
            "idle with a job of its own queued 1s (10.0%), idle with only other cards' jobs queued 6s (60.0%)"
        ) in output
        assert (
            "       the card's intake gate while only other cards' jobs were queued: megapixelstep_wait 3s, "
            "no per-card gate 2s, not recorded 1s"
        ) in output
        assert [duty["device_index"] for duty in card_duty] == [0, 1]
        assert card_duty[1]["window_seconds"] == 10
        assert card_duty[1]["starved_gate_seconds"]["megapixelstep_wait"] == 3.0
