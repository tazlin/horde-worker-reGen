"""Tests for stats-backed session duty-cycle analysis."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pytest

from horde_worker_regen.analysis.duty_log_report import main as duty_report_main
from horde_worker_regen.analysis.session_duty import DutyLossKind, SessionDutyReport, analyze_stats_sessions


def _write_jsonl(path: Path, events: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")


def _sample(timestamp: float, **overrides: object) -> dict[str, object]:
    sample: dict[str, object] = {
        "timestamp": timestamp,
        "gpu_duty_percent": 0.0,
        "gpu_busy_fraction": 0.0,
        "jobs_pending_inference": 0,
        "jobs_in_progress": 0,
        "jobs_pending_safety_check": 0,
        "jobs_being_safety_checked": 0,
        "jobs_pending_submit": 0,
        "pending_megapixelsteps": 0,
        "time_spent_no_jobs_available": 0.0,
        "process_state_summary": "inf#0=WAITING_FOR_JOB",
        "churn_counts": {"model_swap": 0, "vram_eviction": 0},
    }
    sample.update(overrides)
    return {"event": "stats_sample", "sample": sample}


def _job(**overrides: object) -> dict[str, object]:
    job: dict[str, object] = {
        "job_id": "job-1",
        "faulted": False,
        "workload": "image_generation",
        "queue_wait_seconds": 2.0,
        "safety_seconds": 0.5,
        "stage_timestamps": {"PENDING_SUBMIT": 120.0, "FINALIZED": 121.0},
        "model_name": "model-a",
        "phase_metrics": {
            "model_loads": [
                {"phase": "disk_to_ram", "duration_seconds": 3.0},
                {"phase": "ram_to_vram", "duration_seconds": 1.5},
            ],
            "sampling": {"duration_seconds": 8.0, "iterations_per_second": 4.0},
            "phase_seconds": {"vae_decode": 0.7, "clip_encode": 0.2, "model_unload": 0.3},
        },
    }
    job.update(overrides)
    return {"event": "job_completed", "job": job, "baseline": "stable_diffusion_xl"}


def _legacy_job(*, is_alchemy: bool, **overrides: object) -> dict[str, object]:
    """Create a ``job_completed`` event spelled the way sessions before the workload field spelled it."""
    event = _job(is_alchemy=is_alchemy, **overrides)
    job = event["job"]
    assert isinstance(job, dict)
    del job["workload"]
    return event


class TestStatsIngestion:
    """Reading retained stats JSONL sessions."""

    def test_legacy_records_naming_only_is_alchemy_are_still_partitioned(self, tmp_path: Path) -> None:
        """A stats directory holds every session an operator ran, including ones predating ``workload``."""
        stats_dir = tmp_path / "stats"
        stats_dir.mkdir()
        _write_jsonl(
            stats_dir / "stats-v1.0.0-20260620-010203-000.jsonl",
            [_sample(100.0), _legacy_job(is_alchemy=False), _legacy_job(is_alchemy=True, job_id="form-1")],
        )

        report = analyze_stats_sessions(stats_dir)[0]

        assert report.completed_jobs == 1, "the alchemy form was counted as an image job"

    def test_reads_uncompressed_and_gzipped_rotations(self, tmp_path: Path) -> None:
        """Rotated JSONL and JSONL.GZ files are grouped into one session."""
        stats_dir = tmp_path / "stats"
        stats_dir.mkdir()
        first = stats_dir / "stats-v1.0.0-20260620-010203-000.jsonl"
        second = stats_dir / "stats-v1.0.0-20260620-010203-001.jsonl.gz"
        _write_jsonl(first, [_sample(100.0), _job()])
        with gzip.open(second, "wt", encoding="utf-8") as handle:
            handle.write(json.dumps(_sample(101.0, gpu_duty_percent=95.0, gpu_busy_fraction=1.0)) + "\n")
            handle.write(json.dumps({"event": "future_event", "value": 1}) + "\n")

        reports = analyze_stats_sessions(stats_dir)

        assert len(reports) == 1
        report = reports[0]
        assert report.sample_count == 2
        assert report.completed_jobs == 1
        assert report.unknown_event_count == 1
        assert report.model_breakdown == {"model-a": 1}
        assert report.baseline_breakdown == {"stable_diffusion_xl": 1}
        assert report.per_job_phase_medians["model_load"] == 3.0
        assert report.per_job_phase_medians["vram_transfer"] == 1.5
        assert report.inference_queue_wait is not None
        assert report.inference_queue_wait.total_seconds == 2.0
        assert report.inference_queue_wait.top_models[0].model_name == "model-a"
        assert "scheduler_wait" not in report.per_job_phase_medians

    def test_excludes_warmup_samples_before_first_inference(self, tmp_path: Path) -> None:
        """Samples before the first inference (cold-boot model loading) are dropped from the duty figure."""
        stats_dir = tmp_path / "stats"
        stats_dir.mkdir()
        path = stats_dir / "stats-v1.0.0-20260620-010203-000.jsonl"
        _write_jsonl(
            path,
            [
                _sample(100.0, gpu_duty_percent=0.0, gpu_busy_fraction=0.0),  # boot: weights still loading
                _sample(105.0, gpu_duty_percent=0.0, gpu_busy_fraction=0.0),  # boot
                _sample(110.0, gpu_duty_percent=90.0, gpu_busy_fraction=1.0),  # after first inference
                _sample(115.0, gpu_duty_percent=90.0, gpu_busy_fraction=1.0),
                _job(stage_timestamps={"INFERENCE_IN_PROGRESS": 108.0, "FINALIZED": 116.0}),
            ],
        )

        report = analyze_stats_sessions(stats_dir)[0]

        # Only the two post-inference samples count; the cold-boot zeros are excluded from the mean.
        assert report.sample_count == 2
        assert report.mean_gpu_duty_percent == 90.0
        assert report.start_timestamp == 110.0


class TestAttribution:
    """Idle and partial-utilization buckets from samples and job phases."""

    def test_no_jobs_available_maps_to_demand_limited_idle(self, tmp_path: Path) -> None:
        """No-work samples become demand-limited idle loss."""
        stats_dir = tmp_path / "stats"
        stats_dir.mkdir()
        _write_jsonl(
            stats_dir / "stats-v1.0.0-20260620-010203-000.jsonl",
            [
                _sample(100.0, last_pop_no_jobs_available=True, time_spent_no_jobs_available=5.0),
                _sample(110.0, last_pop_no_jobs_available=True, time_spent_no_jobs_available=15.0),
            ],
        )

        report = analyze_stats_sessions(stats_dir)[0]

        bucket = next(item for item in report.buckets if item.kind == DutyLossKind.DEMAND_LIMITED)
        assert bucket.idle_seconds > 0

    def test_pending_jobs_with_idle_gpu_maps_to_scheduler_wait(self, tmp_path: Path) -> None:
        """Queued inference work with an idle GPU is scheduler wait."""
        stats_dir = tmp_path / "stats"
        stats_dir.mkdir()
        _write_jsonl(
            stats_dir / "stats-v1.0.0-20260620-010203-000.jsonl",
            [
                _sample(100.0, jobs_pending_inference=2, pending_megapixelsteps=20),
                _sample(110.0, jobs_pending_inference=2, pending_megapixelsteps=20),
            ],
        )

        report = analyze_stats_sessions(stats_dir)[0]

        bucket = next(item for item in report.buckets if item.kind == DutyLossKind.SCHEDULER_WAIT)
        assert bucket.idle_seconds > 0

    def test_dispatch_gap_counts_only_queued_time_without_active_inference(self, tmp_path: Path) -> None:
        """Queued standby time behind an active inference is not counted as a dispatch gap."""
        stats_dir = tmp_path / "stats"
        stats_dir.mkdir()
        _write_jsonl(
            stats_dir / "stats-v1.0.0-20260620-010203-000.jsonl",
            [
                _sample(
                    100.0, jobs_pending_inference=1, jobs_in_progress=0, process_state_summary="inf#0=PRELOADING_MODEL"
                ),
                _sample(110.0, jobs_pending_inference=1, jobs_in_progress=1, process_state_summary="inf#0=INFERENCE"),
                _sample(120.0, jobs_pending_inference=0, jobs_in_progress=1, process_state_summary="inf#0=INFERENCE"),
            ],
        )

        report = analyze_stats_sessions(stats_dir)[0]

        assert report.inference_dispatch_gap is not None
        assert report.inference_dispatch_gap.queued_seconds == 20.0
        assert report.inference_dispatch_gap.no_active_inference_seconds == 10.0
        assert report.inference_dispatch_gap.no_active_inference_fraction == 0.5
        assert report.inference_dispatch_gap.top_states == {"inf#0=PRELOADING_MODEL": 10.0}

    def test_busy_but_low_mean_duty_maps_to_partial_loss(self, tmp_path: Path) -> None:
        """High busy fraction with low mean duty becomes partial loss."""
        stats_dir = tmp_path / "stats"
        stats_dir.mkdir()
        _write_jsonl(
            stats_dir / "stats-v1.0.0-20260620-010203-000.jsonl",
            [
                _sample(
                    100.0,
                    gpu_duty_percent=45.0,
                    gpu_busy_fraction=1.0,
                    jobs_in_progress=1,
                    process_state_summary="inf#0=PRELOADING_MODEL",
                ),
                _sample(
                    110.0,
                    gpu_duty_percent=45.0,
                    gpu_busy_fraction=1.0,
                    jobs_in_progress=1,
                    process_state_summary="inf#0=PRELOADING_MODEL",
                ),
            ],
        )

        report = analyze_stats_sessions(stats_dir)[0]

        bucket = next(item for item in report.buckets if item.kind == DutyLossKind.MODEL_LOAD)
        assert bucket.partial_utilization_seconds > 0
        assert bucket.idle_seconds == 0

    _ALL_LANES_IDLE = (
        "safety#0=WAITING_FOR_JOB post_process#1=WAITING_FOR_JOB component#2=WAITING_FOR_JOB "
        "vae_lane#3=WAITING_FOR_JOB utilities#4=WAITING_FOR_JOB inference#5={inference} "
        "inference#6=WAITING_FOR_JOB"
    )

    def _partial_loss_report(self, tmp_path: Path, summary: str) -> SessionDutyReport:
        stats_dir = tmp_path / "stats"
        stats_dir.mkdir()
        _write_jsonl(
            stats_dir / "stats-v1.0.0-20260620-010203-000.jsonl",
            [
                _sample(
                    timestamp,
                    gpu_duty_percent=45.0,
                    gpu_busy_fraction=1.0,
                    jobs_in_progress=1,
                    process_state_summary=summary,
                )
                for timestamp in (100.0, 110.0)
            ],
        )
        return analyze_stats_sessions(stats_dir)[0]

    def test_idle_post_process_lane_does_not_claim_partial_loss(self, tmp_path: Path) -> None:
        """A worker that merely *has* a post-processing lane attributes nothing to post-processing.

        Every sample names every lane, so the staging window is read off the inference lane's own
        state rather than from the presence of the word ``post_process`` in the summary.
        """
        report = self._partial_loss_report(
            tmp_path,
            self._ALL_LANES_IDLE.format(inference="INFERENCE_PRIMED"),
        )

        buckets = {bucket.kind: bucket for bucket in report.buckets}
        assert buckets[DutyLossKind.VRAM_TRANSFER].partial_utilization_seconds > 0
        assert buckets[DutyLossKind.POST_PROCESSING].total_seconds == 0

    def test_busy_post_process_lane_maps_to_post_processing(self, tmp_path: Path) -> None:
        """A post-processing lane actually running post-processing owns the loss."""
        report = self._partial_loss_report(
            tmp_path,
            "safety#0=WAITING_FOR_JOB post_process#1=POST_PROCESSING vae_lane#3=WAITING_FOR_JOB "
            "inference#5=WAITING_FOR_JOB",
        )

        buckets = {bucket.kind: bucket for bucket in report.buckets}
        assert buckets[DutyLossKind.POST_PROCESSING].partial_utilization_seconds > 0
        assert buckets[DutyLossKind.VAE_DECODE].total_seconds == 0

    def test_busy_vae_lane_maps_to_vae_decode(self, tmp_path: Path) -> None:
        """The VAE lane reports ``POST_PROCESSING`` but does VAE work, so it gets its own bucket."""
        report = self._partial_loss_report(
            tmp_path,
            "safety#0=WAITING_FOR_JOB post_process#1=WAITING_FOR_JOB vae_lane#3=POST_PROCESSING "
            "inference#5=WAITING_FOR_JOB",
        )

        buckets = {bucket.kind: bucket for bucket in report.buckets}
        assert buckets[DutyLossKind.VAE_DECODE].partial_utilization_seconds > 0
        assert buckets[DutyLossKind.POST_PROCESSING].total_seconds == 0

    def test_busy_component_lane_maps_to_text_encode(self, tmp_path: Path) -> None:
        """The component lane reports ``INFERENCE_STARTING`` while text-encoding, not while sampling."""
        report = self._partial_loss_report(
            tmp_path,
            "safety#0=WAITING_FOR_JOB post_process#1=WAITING_FOR_JOB component#2=INFERENCE_STARTING "
            "vae_lane#3=WAITING_FOR_JOB inference#5=WAITING_FOR_JOB",
        )

        buckets = {bucket.kind: bucket for bucket in report.buckets}
        assert buckets[DutyLossKind.TEXT_ENCODE].partial_utilization_seconds > 0
        assert buckets[DutyLossKind.POST_PROCESSING].total_seconds == 0
        assert buckets[DutyLossKind.VAE_DECODE].total_seconds == 0

    def test_sampling_inference_lane_is_not_text_encode(self, tmp_path: Path) -> None:
        """``INFERENCE_STARTING`` on an inference lane is the denoise loop, so it claims no encode loss.

        The state name is shared with the component lane's encode window, which is why attribution reads
        the lane label rather than the state alone.
        """
        report = self._partial_loss_report(
            tmp_path,
            "safety#0=WAITING_FOR_JOB post_process#1=WAITING_FOR_JOB component#2=WAITING_FOR_JOB "
            "vae_lane#3=WAITING_FOR_JOB inference#5=INFERENCE_STARTING",
        )

        buckets = {bucket.kind: bucket for bucket in report.buckets}
        assert buckets[DutyLossKind.TEXT_ENCODE].total_seconds == 0

    def test_missing_fields_degrade_to_unknown(self, tmp_path: Path) -> None:
        """Sparse legacy samples are counted as unknown, not dropped."""
        stats_dir = tmp_path / "stats"
        stats_dir.mkdir()
        _write_jsonl(
            stats_dir / "stats-v1.0.0-20260620-010203-000.jsonl",
            [
                {"event": "stats_sample", "sample": {"timestamp": 100.0}},
                {"event": "stats_sample", "sample": {"timestamp": 110.0}},
            ],
        )

        report = analyze_stats_sessions(stats_dir)[0]

        bucket = next(item for item in report.buckets if item.kind == DutyLossKind.UNKNOWN)
        assert bucket.total_seconds > 0


class TestDutyReportCli:
    """The horde-duty-report CLI prefers stats and keeps log fallback."""

    def test_json_uses_stats_schema(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """JSON output uses the stats-backed schema when stats are supplied."""
        stats_dir = tmp_path / "stats"
        stats_dir.mkdir()
        _write_jsonl(stats_dir / "stats-v1.0.0-20260620-010203-000.jsonl", [_sample(100.0), _sample(101.0)])
        monkeypatch.setattr(sys, "argv", ["horde-duty-report", "--stats", str(stats_dir), "--json"])

        duty_report_main()

        payload = json.loads(capsys.readouterr().out)
        assert payload[0]["session_id"] == "20260620-010203 v1.0.0"
        assert "buckets" in payload[0]
        assert "inference_queue_wait" in payload[0]
        assert "inference_dispatch_gap" in payload[0]

    def test_text_report_includes_inference_queue_wait(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Text output calls popped-job scheduler wait out explicitly."""
        stats_dir = tmp_path / "stats"
        stats_dir.mkdir()
        _write_jsonl(
            stats_dir / "stats-v1.0.0-20260620-010203-000.jsonl",
            [_sample(100.0, jobs_pending_inference=1), _sample(101.0, jobs_pending_inference=1), _job()],
        )
        monkeypatch.setattr(sys, "argv", ["horde-duty-report", "--stats", str(stats_dir)])

        duty_report_main()

        output = capsys.readouterr().out
        assert "wait from pop to start of generation:" in output
        assert "jobs queued while none was in progress:" in output

    def test_log_only_fallback_preserves_existing_parser(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Explicit log analysis still uses the existing epoch parser."""
        log = tmp_path / "bridge.log"
        log_lines = [
            (
                "2026-06-19 18:21:00.000 | DEBUG | "
                "horde_worker_regen.process_management.process_manager:__init__:503 - Models to load: [...]"
            ),
            (
                "2026-06-19 18:24:00.000 | WARNING | "
                "horde_worker_regen.process_management.process_manager:_log_duty_cycle_summary:1955 - "
                "GPU duty cycle 50% over last 180s (target 90%, source=nvml, busy=78%). "
                "biggest worker-side gaps: queue wait 26.5s/job. "
                "jobs: 15 done | 3 pending | 1 in-flight; processes: inf#1=WAITING_FOR_JOB"
            ),
        ]
        log.write_text("\n".join(log_lines), encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["horde-duty-report", "--logs", str(log)])

        duty_report_main()

        assert "Log session 0" in capsys.readouterr().out


class TestSlotDutyAndOccupancy:
    """The stats stream's slot-duty counters and in-flight occupancy reach the report and its rendering.

    The slot-duty totals are cumulative in the worker (monotonically growing), so the session figure is
    the last-minus-first difference; occupancy is the inter-sample time spent at each jobs_in_progress
    count. Together they answer, from a bundle alone, how much of the configured capacity ran and what
    the empty capacity was waiting on. Stats files from workers predating the fields degrade to empty
    values rather than failing.
    """

    def test_slot_duty_delta_and_occupancy_computed(self, tmp_path: Path) -> None:
        """Cumulative slot-duty counters difference into session totals; occupancy sums sample gaps."""
        stats_dir = tmp_path / "stats"
        stats_dir.mkdir()
        _write_jsonl(
            stats_dir / "stats-v1.0.0-20260101-000000-000.jsonl",
            [
                _job(stage_timestamps={"INFERENCE_STARTED": 90.0, "PENDING_SUBMIT": 99.0, "FINALIZED": 100.0}),
                _sample(
                    100.0,
                    jobs_in_progress=1,
                    slot_duty_totals={"sampling": 100.0, "overlap_headway": 40.0},
                    slot_duty_capacity=2,
                ),
                _sample(
                    110.0,
                    jobs_in_progress=1,
                    slot_duty_totals={"sampling": 110.0, "overlap_headway": 50.0},
                    slot_duty_capacity=2,
                ),
                _sample(
                    120.0,
                    jobs_in_progress=2,
                    slot_duty_totals={"sampling": 130.0, "overlap_headway": 50.0},
                    slot_duty_capacity=2,
                ),
            ],
        )

        reports = analyze_stats_sessions(stats_dir)

        assert len(reports) == 1
        report = reports[0]
        assert report.slot_duty_capacity == 2
        assert report.slot_duty_seconds == {"sampling": 30.0, "overlap_headway": 10.0}
        assert report.concurrency_occupancy["1"] > 0.0
        assert report.concurrency_occupancy["2"] > 0.0

    def test_render_includes_slot_duty_and_occupancy_lines(self, tmp_path: Path) -> None:
        """The text report surfaces both new sections when the fields are present."""
        from horde_worker_regen.analysis.session_duty import render_session_duty_report

        stats_dir = tmp_path / "stats"
        stats_dir.mkdir()
        _write_jsonl(
            stats_dir / "stats-v1.0.0-20260101-000000-000.jsonl",
            [
                _job(stage_timestamps={"INFERENCE_STARTED": 90.0, "PENDING_SUBMIT": 99.0, "FINALIZED": 100.0}),
                _sample(100.0, jobs_in_progress=1, slot_duty_totals={"sampling": 10.0}, slot_duty_capacity=2),
                _sample(
                    130.0,
                    jobs_in_progress=1,
                    slot_duty_totals={"sampling": 40.0, "preload_deferred": 30.0},
                    slot_duty_capacity=2,
                ),
            ],
        )

        output = render_session_duty_report(analyze_stats_sessions(stats_dir))

        assert "image process time by state:" in output
        assert "sampling" in output
        assert "preload_deferred" in output
        assert "jobs in progress at once (limit 2):" in output

    def test_clearance_hold_and_child_preparing_report_apart(self, tmp_path: Path) -> None:
        """The arbiter's hold and the child's own pre-step work are separate rows in both report sections."""
        from horde_worker_regen.analysis.session_duty import NotSamplingLaneState, render_session_duty_report

        stats_dir = tmp_path / "stats"
        stats_dir.mkdir()
        primed = "inference#1=INFERENCE_PRIMED inference#2=WAITING_FOR_JOB"
        _write_jsonl(
            stats_dir / "stats-v1.0.0-20260101-000000-000.jsonl",
            [
                _job(stage_timestamps={"INFERENCE_STARTED": 90.0, "PENDING_SUBMIT": 99.0, "FINALIZED": 100.0}),
                _sample(
                    100.0,
                    jobs_in_progress=1,
                    jobs_pending_inference=1,
                    process_state_summary=primed,
                    slot_duty_totals={"sampling": 10.0},
                    slot_duty_capacity=1,
                    dispatch_hold_bucket="child_preparing",
                ),
                _sample(
                    106.0,
                    jobs_in_progress=1,
                    jobs_pending_inference=1,
                    process_state_summary=primed,
                    slot_duty_totals={"sampling": 10.0, "child_preparing": 6.0},
                    slot_duty_capacity=1,
                    dispatch_hold_bucket="clearance_hold",
                ),
                _sample(
                    108.0,
                    jobs_in_progress=1,
                    jobs_pending_inference=1,
                    process_state_summary=primed,
                    slot_duty_totals={"sampling": 10.0, "child_preparing": 6.0, "clearance_hold": 2.0},
                    slot_duty_capacity=1,
                    dispatch_hold_bucket="clearance_hold",
                ),
            ],
        )

        report = analyze_stats_sessions(stats_dir)[0]

        assert report.slot_duty_seconds == {"sampling": 0.0, "child_preparing": 6.0, "clearance_hold": 2.0}
        assert report.sampling_concurrency is not None
        primed_row = next(
            row for row in report.sampling_concurrency.rows if row.lane_state is NotSamplingLaneState.PRIMED
        )
        assert {(hold.dispatch_hold_bucket, hold.samples) for hold in primed_row.holds} == {
            ("child_preparing", 1),
            ("clearance_hold", 2),
        }
        output = render_session_duty_report([report])
        assert "child_preparing 75% (6s)" in output
        assert "clearance_hold 25% (2s)" in output

    def test_pre_field_stats_files_degrade_gracefully(self, tmp_path: Path) -> None:
        """Sessions recorded before the slot-duty fields existed report empty slot-duty, not errors."""
        stats_dir = tmp_path / "stats"
        stats_dir.mkdir()
        _write_jsonl(
            stats_dir / "stats-v0.9.0-20260101-000000-000.jsonl",
            [
                _job(stage_timestamps={"INFERENCE_STARTED": 90.0, "PENDING_SUBMIT": 99.0, "FINALIZED": 100.0}),
                _sample(100.0, jobs_in_progress=1),
                _sample(110.0, jobs_in_progress=0),
            ],
        )

        reports = analyze_stats_sessions(stats_dir)

        assert len(reports) == 1
        assert reports[0].slot_duty_seconds == {}
        assert reports[0].slot_duty_capacity is None
        assert reports[0].concurrency_occupancy["1"] > 0.0


class TestSamplingConcurrency:
    """Inference lanes in ``INFERENCE_STARTING`` per stats sample, and what held the rest below capacity.

    ``concurrency occupancy`` counts a staged job as in progress while its lane waits for clearance, so it
    cannot tell a primed lane from a sampling one. These rows read each lane's own state.
    """

    @staticmethod
    def _write_session(stats_dir: Path) -> None:
        def lanes_sample(timestamp: float, summary: str, **overrides: object) -> dict[str, object]:
            return _sample(timestamp, process_state_summary=summary, slot_duty_capacity=2, **overrides)

        _write_jsonl(
            stats_dir / "stats-v1.0.0-20260101-000000-000.jsonl",
            [
                lanes_sample(
                    100.0,
                    "inference#1=INFERENCE_STARTING inference#2=WAITING_FOR_JOB",
                    jobs_in_progress=1,
                    jobs_pending_inference=1,
                    dispatch_hold_bucket="overlap_headway",
                ),
                lanes_sample(
                    101.0,
                    "inference#1=INFERENCE_STARTING inference#2=INFERENCE_STARTING",
                    jobs_in_progress=2,
                ),
                lanes_sample(
                    102.0,
                    "inference#1=INFERENCE_PRIMED inference#2=WAITING_FOR_JOB",
                    jobs_in_progress=1,
                    jobs_pending_inference=2,
                    dispatch_hold_bucket="clearance_hold",
                ),
                lanes_sample(
                    103.0,
                    "inference#1=INFERENCE_PRIMED inference#2=WAITING_FOR_JOB",
                    jobs_in_progress=1,
                    jobs_pending_inference=2,
                    dispatch_hold_bucket="clearance_hold",
                ),
                lanes_sample(104.0, "inference#1=PRELOADING_MODEL inference#2=WAITING_FOR_JOB", jobs_in_progress=1),
                lanes_sample(105.0, "component#3=INFERENCE_STARTING inference#1=WAITING_FOR_JOB"),
                lanes_sample(106.0, ""),
            ],
        )

    def test_rows_split_by_sampling_lanes_and_lane_state(self, tmp_path: Path) -> None:
        """A primed lane with a job in progress is a not-sampling row, and a text-encoding component never samples."""
        from horde_worker_regen.analysis.session_duty import NotSamplingLaneState

        stats_dir = tmp_path / "stats"
        stats_dir.mkdir()
        self._write_session(stats_dir)

        summary = analyze_stats_sessions(stats_dir)[0].sampling_concurrency

        assert summary is not None
        assert summary.total_samples == 6, "a sample naming no lane carries no evidence and is skipped"
        assert summary.capacity == 2
        rows = {(row.sampling_lanes, row.lane_state): row for row in summary.rows}
        assert {key: row.samples for key, row in rows.items()} == {
            (0, NotSamplingLaneState.PRIMED): 2,
            (0, NotSamplingLaneState.LOADING): 1,
            (0, NotSamplingLaneState.NO_JOB): 1,
            (1, None): 1,
            (2, None): 1,
        }
        primed_holds = rows[(0, NotSamplingLaneState.PRIMED)].holds
        assert [(hold.dispatch_hold_bucket, hold.work_pending, hold.samples) for hold in primed_holds] == [
            ("clearance_hold", True, 2),
        ]
        loading_holds = rows[(0, NotSamplingLaneState.LOADING)].holds
        assert [(hold.dispatch_hold_bucket, hold.work_pending) for hold in loading_holds] == [("none", False)]
        assert [hold.dispatch_hold_bucket for hold in rows[(1, None)].holds] == ["overlap_headway"]
        assert rows[(2, None)].holds == [], "a row at capacity is full, so nothing held it"

    def test_render_puts_sampling_concurrency_beside_occupancy(self, tmp_path: Path) -> None:
        """The text report keeps ``concurrency occupancy`` and adds the sampling line and its held rows."""
        from horde_worker_regen.analysis.session_duty import render_session_duty_report

        stats_dir = tmp_path / "stats"
        stats_dir.mkdir()
        self._write_session(stats_dir)

        output = render_session_duty_report(analyze_stats_sessions(stats_dir))

        assert "jobs in progress at once (limit 2):" in output
        assert "image processes sampling at once (limit 2): 0 66.7%  1 16.7%  2+ 16.7% of 6 samples" in output
        assert (
            "none sampling, a job is preparing to sample 33.3% (2 samples, 2s), by scheduler hold: "
            "clearance_hold with jobs queued 2 (2s)"
        ) in output
        assert "1 sampling 16.7% (1 sample, 1s), by scheduler hold: overlap_headway with jobs queued 1 (1s)" in output

    def test_samples_without_lane_summaries_leave_it_unset(self, tmp_path: Path) -> None:
        """Stats written without a ``process_state_summary`` report no sampling concurrency."""
        stats_dir = tmp_path / "stats"
        stats_dir.mkdir()
        _write_jsonl(
            stats_dir / "stats-v1.0.0-20260101-000000-000.jsonl",
            [_sample(100.0, process_state_summary=""), _sample(101.0, process_state_summary="")],
        )

        report = analyze_stats_sessions(stats_dir)[0]

        assert report.sampling_concurrency is None
        assert report.to_dict()["sampling_concurrency"] is None


def test_explicit_no_match_verdict_takes_priority_over_old_skips_and_counters() -> None:
    """Keep legacy hints only for samples without a verdict."""
    from horde_worker_regen.analysis.session_duty import _no_jobs_delta_hint

    sample = {"last_pop_skipped_reasons": {"submit_backlog": 1}, "time_spent_no_jobs_available": 50}
    assert _no_jobs_delta_hint(sample, None)
    assert not _no_jobs_delta_hint(dict(sample, last_pop_no_jobs_available=False), None)
