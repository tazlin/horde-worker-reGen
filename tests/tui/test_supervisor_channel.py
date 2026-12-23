"""Unit tests for the supervisor channel: model round-trips and the threaded channel wrapper."""

from __future__ import annotations

import multiprocessing
import pickle
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from loguru import logger

from horde_worker_regen.process_management.ipc.messages import HeldComponentSnapshot
from horde_worker_regen.process_management.ipc.supervisor_channel import (
    SUPERVISOR_PROTOCOL_VERSION,
    TEXT_BACKEND_PROCESS_ID,
    CapacityWorkloadSettings,
    CardWorkloadSettings,
    DisaggStageRow,
    ModelPoolBenchRow,
    ModelPoolSeatReadiness,
    ModelPoolSeatRow,
    ModelPoolSnapshot,
    PreloadAdmissionSnapshot,
    ProcessSnapshot,
    RamGovernanceSnapshot,
    RecentJobRecord,
    SchedulingGovernanceSnapshot,
    StatsRollupRow,
    StatsSample,
    SupervisorChannel,
    SupervisorCommand,
    SupervisorControlMessage,
    TextBackendDetail,
    WorkerConfigSummary,
    WorkerLivenessFrame,
    WorkerStateSnapshot,
    capacity_workload_fingerprint,
)
from horde_worker_regen.process_management.scheduling.workload_flow import WorkloadKind


def _make_snapshot() -> WorkerStateSnapshot:
    config = WorkerConfigSummary(dreamer_name="Tester", worker_version="12.0.0", num_models=2)
    process = ProcessSnapshot(
        process_id=0,
        process_type="INFERENCE",
        last_process_state="INFERENCE_STARTING",
        is_alive=True,
        is_busy=True,
        last_current_step=10,
        last_total_steps=30,
        last_iterations_per_second=8.0,
        vram_usage_mb=8000,
        total_vram_mb=24000,
    )
    return WorkerStateSnapshot(config=config, processes=[process], num_jobs_submitted=7)


def test_protocol_version_pinned() -> None:
    """The supervisor protocol version is pinned so schema changes force a conscious bump here too.

    The TUI refuses mismatched connections, so an incompatible snapshot/command change must bump
    ``SUPERVISOR_PROTOCOL_VERSION`` and update this literal in the same change.
    """
    assert SUPERVISOR_PROTOCOL_VERSION == 36


def test_stats_fields_survive_json_roundtrip() -> None:
    """Stats sample, rollups, and export state are part of the typed snapshot."""
    snapshot = _make_snapshot()
    snapshot.latest_stats_sample = StatsSample(timestamp=123.0, jobs_submitted=4)
    snapshot.stats_model_rollups = [
        StatsRollupRow(model="Deliberate", baseline="stable_diffusion_1", jobs=2, megapixelsteps=3.5),
    ]
    snapshot.stats_export.enabled = True
    snapshot.stats_export.active_file_path = "stats.jsonl"

    restored = WorkerStateSnapshot.model_validate_json(snapshot.model_dump_json())

    assert restored.latest_stats_sample is not None
    assert restored.latest_stats_sample.jobs_submitted == 4
    assert restored.stats_model_rollups[0].megapixelsteps == 3.5
    assert restored.stats_export.enabled is True


def test_stats_export_command_shape() -> None:
    """The stats export toggle is a typed supervisor command."""
    message = SupervisorControlMessage(
        command=SupervisorCommand.SET_STATS_EXPORT,
        stats_export_enabled=True,
    )

    restored = SupervisorControlMessage.model_validate_json(message.model_dump_json())

    assert restored.command is SupervisorCommand.SET_STATS_EXPORT
    assert restored.stats_export_enabled is True


def test_snapshot_pickle_roundtrip() -> None:
    """A snapshot survives a pickle round-trip (the multiprocessing pipe transport)."""
    snapshot = _make_snapshot()
    restored = pickle.loads(pickle.dumps(snapshot))
    assert restored == snapshot
    assert restored.protocol_version == SUPERVISOR_PROTOCOL_VERSION


def test_snapshot_json_roundtrip() -> None:
    """A snapshot survives a JSON round-trip (the socket-fallback transport)."""
    snapshot = _make_snapshot()
    restored = WorkerStateSnapshot.model_validate_json(snapshot.model_dump_json())
    assert restored.processes[0].last_iterations_per_second == 8.0
    assert restored.num_jobs_submitted == 7


def test_recent_job_record_from_metrics_record() -> None:
    """RecentJobRecord projects the lean fields (including job features) from a metrics record."""
    from horde_worker_regen.process_management.resources.run_metrics import JobMetricsRecord

    record = JobMetricsRecord(
        job_id="abc",
        workload=WorkloadKind.ALCHEMY,
        faulted=False,
        queue_wait_seconds=1.5,
        e2e_seconds=12.0,
        safety_seconds=0.4,
        model_name="Deliberate",
        steps=30,
        loras_count=2,
        control_type="canny",
    )
    lean = RecentJobRecord.from_metrics_record(record)
    assert lean.job_id == "abc"
    assert lean.workload == WorkloadKind.ALCHEMY
    assert lean.e2e_seconds == 12.0
    assert lean.model_name == "Deliberate"
    assert lean.features is not None
    assert lean.features.loras == 2
    assert lean.features.control_type == "canny"


def test_recent_job_record_without_features() -> None:
    """A plain job (no LoRAs/controlnet/etc.) projects with no feature summary."""
    from horde_worker_regen.process_management.resources.run_metrics import JobMetricsRecord

    record = JobMetricsRecord(job_id="plain", e2e_seconds=3.0, steps=20)
    lean = RecentJobRecord.from_metrics_record(record)
    assert lean.features is None
    assert lean.steps == 20


def test_recent_job_record_carries_the_jobs_reward() -> None:
    """The reward the worker recorded for a job rides the wire projection, unknown stays unknown."""
    from horde_worker_regen.process_management.resources.run_metrics import JobMetricsRecord

    paid = RecentJobRecord.from_metrics_record(JobMetricsRecord(job_id="paid", kudos_reward=9.75))
    unpaid = RecentJobRecord.from_metrics_record(JobMetricsRecord(job_id="unpaid", faulted=True))
    assert paid.kudos_reward == 9.75
    assert unpaid.kudos_reward is None


def test_recent_job_record_carries_caller_supplied_baseline() -> None:
    """The process manager resolves a baseline the metrics record lacks; the projection carries it."""
    from horde_worker_regen.process_management.resources.run_metrics import JobMetricsRecord

    record = JobMetricsRecord(job_id="b", model_name="AlbedoBase XL", e2e_seconds=2.0)
    lean = RecentJobRecord.from_metrics_record(record, baseline="stable_diffusion_xl")
    assert lean.baseline == "stable_diffusion_xl"
    # Absent a resolved baseline, the field is simply None (never raises).
    assert RecentJobRecord.from_metrics_record(record).baseline is None


def test_queue_and_recent_baseline_survive_json_roundtrip() -> None:
    """The new baseline field on queue and recent records round-trips over the wire."""
    from horde_worker_regen.process_management.ipc.supervisor_channel import JobQueueEntry

    snapshot = _make_snapshot()
    snapshot.pending_jobs = [JobQueueEntry(job_id="q", model="Deliberate", baseline="stable_diffusion_1")]
    snapshot.recent_jobs = [RecentJobRecord(job_id="r", model_name="AlbedoBase XL", baseline="stable_diffusion_xl")]
    restored = WorkerStateSnapshot.model_validate_json(snapshot.model_dump_json())
    assert restored.pending_jobs[0].baseline == "stable_diffusion_1"
    assert restored.recent_jobs[0].baseline == "stable_diffusion_xl"


def test_every_workload_survives_the_recent_job_wire_roundtrip() -> None:
    """The workload discriminator travels as its string value, so each kind comes back comparable."""
    snapshot = _make_snapshot()
    snapshot.recent_jobs = [
        RecentJobRecord(job_id=kind.value, workload=kind.value, model_name="m") for kind in WorkloadKind
    ]

    restored = WorkerStateSnapshot.model_validate_json(snapshot.model_dump_json())

    assert [job.workload for job in restored.recent_jobs] == [kind.value for kind in WorkloadKind]
    assert all(job.workload == WorkloadKind(job.job_id) for job in restored.recent_jobs)


def test_a_recent_job_defaults_to_image_generation() -> None:
    """Every record the worker wrote before the discriminator existed was an image job or an alchemy form."""
    assert RecentJobRecord(job_id="r").workload == WorkloadKind.IMAGE_GENERATION


def test_text_counters_and_scribe_identity_survive_the_wire() -> None:
    """A scribe worker's snapshot includes its backend identity and its own job counters."""
    snapshot = _make_snapshot()
    snapshot.config = WorkerConfigSummary(
        dreamer_name="Tester",
        worker_version="12.0.0",
        scribe=True,
        scribe_name="Tester Scribe",
    )
    snapshot.text_jobs_in_flight = 2
    snapshot.text_total_submitted = 11
    snapshot.text_total_faulted = 1
    snapshot.text_backend_ready = True
    snapshot.text_model_name = "koboldcpp/Llama-3.2-3B-Instruct"
    snapshot.text_context_length = 4096
    snapshot.text_max_length = 512

    restored = WorkerStateSnapshot.model_validate_json(snapshot.model_dump_json())

    assert restored.config.scribe is True
    assert restored.config.scribe_name == "Tester Scribe"
    assert restored.text_jobs_in_flight == 2
    assert (restored.text_total_submitted, restored.text_total_faulted) == (11, 1)
    assert restored.text_backend_ready is True
    assert restored.text_model_name == "koboldcpp/Llama-3.2-3B-Instruct"
    assert (restored.text_context_length, restored.text_max_length) == (4096, 512)


def test_a_worker_with_no_text_flow_reports_text_defaults() -> None:
    """A dreamer-only worker never had a backend, so its text fields are unknown rather than zero."""
    snapshot = _make_snapshot()

    assert snapshot.config.scribe is False
    assert snapshot.config.scribe_name is None
    assert (snapshot.text_jobs_in_flight, snapshot.text_total_submitted, snapshot.text_total_faulted) == (0, 0, 0)
    assert snapshot.text_backend_ready is False
    assert snapshot.text_model_name is None
    assert snapshot.text_context_length is None
    assert snapshot.text_max_length is None


def _fake_process_info() -> SimpleNamespace:
    """A duck-typed stand-in for HordeProcessInfo (only the attributes ProcessSnapshot reads)."""
    return SimpleNamespace(
        process_id=1,
        process_type=SimpleNamespace(name="INFERENCE"),
        device_index=0,
        last_process_state=SimpleNamespace(name="WAITING_FOR_JOB"),
        is_process_alive=lambda: True,
        is_process_busy=lambda: False,
        loaded_horde_model_name="Deliberate",
        loaded_horde_model_baseline="stable_diffusion_1",
        last_job_referenced=SimpleNamespace(id_=SimpleNamespace(root="job-9")),
        last_heartbeat_timestamp=time.time(),
        last_heartbeat_delta=0.2,
        last_heartbeat_type=SimpleNamespace(name="OTHER"),
        heartbeats_inference_steps=3,
        last_heartbeat_percent_complete=50,
        ram_usage_bytes=1024,
        vram_usage_mb=2000,
        total_vram_mb=24000,
        batch_amount=1,
        last_iterations_per_second=None,
        last_current_step=None,
        last_total_steps=None,
        vram_used_high_water_mb=2200,
        ram_used_high_water_mb=512,
        num_jobs_completed=7,
        held_components=None,
    )


def test_process_snapshot_from_process_info() -> None:
    """ProcessSnapshot.from_process_info reads enum names and the current job id without coupling."""
    snapshot = ProcessSnapshot.from_process_info(_fake_process_info())  # type: ignore[arg-type]
    assert snapshot.process_type == "INFERENCE"
    assert snapshot.last_process_state == "WAITING_FOR_JOB"
    assert snapshot.current_job_id == "job-9"
    assert snapshot.loaded_horde_model_baseline == "stable_diffusion_1"
    # An idle process carries no current-job resolution/steps.
    assert snapshot.current_job_width is None
    assert snapshot.current_job_height is None
    assert snapshot.current_job_steps is None
    # No residency reported (held_components None) yields an empty list, not None.
    assert snapshot.resident_components == []


def test_process_snapshot_carries_reported_residency() -> None:
    """A process's reported component-cache residency is projected onto the snapshot for the dashboard."""
    info = _fake_process_info()
    info.held_components = [
        HeldComponentSnapshot(kind="checkpoint", identity="Deliberate", approx_ram_mb=2600.0),
        HeldComponentSnapshot(kind="vae", identity="Deliberate::vae", approx_ram_mb=160.0),
    ]
    snapshot = ProcessSnapshot.from_process_info(info)  # type: ignore[arg-type]

    assert [entry.identity for entry in snapshot.resident_components] == ["Deliberate", "Deliberate::vae"]
    assert [entry.kind for entry in snapshot.resident_components] == ["checkpoint", "vae"]

    # The residency survives the wire (JSON proves it is plain data).
    restored = ProcessSnapshot.model_validate_json(snapshot.model_dump_json())
    assert restored.resident_components == snapshot.resident_components


def test_process_snapshot_carries_busy_job_resolution() -> None:
    """A busy process surfaces the active job's resolution and step count for the dashboards."""
    info = _fake_process_info()
    info.is_process_busy = lambda: True
    info.batch_amount = 4
    info.last_job_referenced = SimpleNamespace(
        id_=SimpleNamespace(root="job-9"),
        payload=SimpleNamespace(
            width=832,
            height=1216,
            ddim_steps=28,
            loras=[],
            tis=[],
            control_type=None,
            post_processing=[],
            hires_fix=False,
            workflow=None,
        ),
    )
    snapshot = ProcessSnapshot.from_process_info(info)  # type: ignore[arg-type]
    assert snapshot.current_job_width == 832
    assert snapshot.current_job_height == 1216
    assert snapshot.current_job_steps == 28
    assert snapshot.batch_amount == 4


def test_snapshot_roundtrip_preserves_new_pipeline_and_job_fields() -> None:
    """The new pipeline-tail count and per-job resolution survive a JSON round-trip."""
    snapshot = _make_snapshot()
    snapshot.jobs_pending_submit = 3
    snapshot.processes[0].current_job_width = 1024
    snapshot.processes[0].current_job_height = 1024
    snapshot.processes[0].current_job_steps = 30
    restored = WorkerStateSnapshot.model_validate_json(snapshot.model_dump_json())
    assert restored.jobs_pending_submit == 3
    assert restored.processes[0].current_job_width == 1024
    assert restored.processes[0].current_job_steps == 30


def test_disagg_job_stages_survive_json_roundtrip() -> None:
    """Per-job pipeline-disaggregation stage rows survive a JSON round-trip and default empty."""
    snapshot = _make_snapshot()
    assert snapshot.disagg_job_stages == []

    snapshot.disagg_job_stages = [
        DisaggStageRow(job_id="job-a", stage="sampling", process_id=3, process_launch_identifier=11),
        DisaggStageRow(job_id="job-b", stage="awaiting_latent_decode"),
    ]

    restored = WorkerStateSnapshot.model_validate_json(snapshot.model_dump_json())

    assert [row.stage for row in restored.disagg_job_stages] == ["sampling", "awaiting_latent_decode"]
    assert restored.disagg_job_stages[0].process_id == 3
    assert restored.disagg_job_stages[0].process_launch_identifier == 11
    assert restored.disagg_job_stages[1].process_id is None


def _recv_first(parent: object, frame_type: type, *, timeout: float = 3.0) -> object | None:
    """Drain the pipe until a frame of ``frame_type`` arrives (liveness frames are interleaved now)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if parent.poll(0.1):  # type: ignore[attr-defined]
            message = parent.recv()  # type: ignore[attr-defined]
            if isinstance(message, frame_type):
                return message
    return None


def test_channel_sends_snapshot_without_blocking_and_receives_commands() -> None:
    """The threaded channel delivers snapshots and drains commands over a real in-process pipe."""
    parent, child = multiprocessing.Pipe(duplex=True)
    channel = SupervisorChannel(child)  # pyrefly: ignore
    try:
        assert channel.send_snapshot(_make_snapshot()) is True

        received = _recv_first(parent, WorkerStateSnapshot)
        assert isinstance(received, WorkerStateSnapshot)
        assert received.num_jobs_submitted == 7

        parent.send(SupervisorControlMessage(command=SupervisorCommand.PAUSE))
        commands: list[SupervisorControlMessage] = []
        deadline = time.time() + 3.0
        while time.time() < deadline and not commands:
            commands = channel.drain_commands()
            time.sleep(0.05)
        assert len(commands) == 1
        assert commands[0].command is SupervisorCommand.PAUSE
    finally:
        channel.close()
        parent.close()
        child.close()


def test_channel_emits_liveness_frames_without_any_snapshot() -> None:
    """The channel heartbeats a liveness frame on its own cadence even when no snapshot is ever queued."""
    parent, child = multiprocessing.Pipe(duplex=True)
    channel = SupervisorChannel(child)  # pyrefly: ignore
    try:
        frame = _recv_first(parent, WorkerLivenessFrame)
        assert isinstance(frame, WorkerLivenessFrame)
        assert frame.protocol_version == SUPERVISOR_PROTOCOL_VERSION
        assert frame.loop_alive_wall_time > 0.0
    finally:
        channel.close()
        parent.close()
        child.close()


def test_note_alive_advances_the_carried_loop_time() -> None:
    """``note_alive`` advances the ``loop_alive_wall_time`` carried by subsequent liveness frames."""
    parent, child = multiprocessing.Pipe(duplex=True)
    channel = SupervisorChannel(child)  # pyrefly: ignore
    try:
        first = _recv_first(parent, WorkerLivenessFrame)
        assert isinstance(first, WorkerLivenessFrame)

        time.sleep(0.05)
        channel.note_alive()
        later = _recv_first(parent, WorkerLivenessFrame, timeout=4.0)
        assert isinstance(later, WorkerLivenessFrame)
        assert later.loop_alive_wall_time > first.loop_alive_wall_time
    finally:
        channel.close()
        parent.close()
        child.close()


def test_closed_channel_emits_no_liveness_frame() -> None:
    """A channel whose pipe has died stops emitting frames rather than spinning on a dead connection."""
    parent, child = multiprocessing.Pipe(duplex=True)
    channel = SupervisorChannel(child)  # pyrefly: ignore
    # Kill the consumer end so the next send fails and the channel marks itself closed.
    parent.close()
    deadline = time.time() + 3.0
    while not channel.closed and time.time() < deadline:
        time.sleep(0.05)
    assert channel.closed is True
    channel.close()
    child.close()


class _SendTrackingConnection:
    """Delegate to a real pipe end and record whether a send is in progress, so a test can wait for one to park."""

    def __init__(self, connection: object) -> None:
        self._connection = connection
        self.in_send = threading.Event()

    def send(self, obj: object) -> None:
        """Send through the real connection, flagging the call while it runs."""
        self.in_send.set()
        try:
            self._connection.send(obj)  # type: ignore[attr-defined]
        finally:
            self.in_send.clear()

    def poll(self, timeout: float | None = 0.0) -> bool:
        """Poll the real connection."""
        return self._connection.poll(timeout)  # type: ignore[attr-defined]

    def recv(self) -> object:
        """Receive from the real connection."""
        return self._connection.recv()  # type: ignore[attr-defined]

    def close(self) -> None:
        """Close the real connection."""
        self._connection.close()  # type: ignore[attr-defined]


def test_a_send_blocked_on_a_full_pipe_does_not_hide_commands() -> None:
    """A supervisor that stops reading must still be able to tell the worker to shut down.

    A dashboard that has stopped draining snapshots leaves the worker's send parked on a full pipe. If the
    command read waited on that send, the worker would never see the ``SHUTDOWN`` sent alongside and would
    run on until it was killed.
    """
    parent, child = multiprocessing.Pipe(duplex=True)
    connection = _SendTrackingConnection(child)
    channel = SupervisorChannel(connection)  # pyrefly: ignore
    try:
        oversized = _make_snapshot()
        # Several megabytes is far past both the Windows named-pipe buffer and a POSIX socketpair buffer.
        oversized.config.dreamer_name = "x" * (4 * 1024 * 1024)
        channel.send_snapshot(oversized)
        assert _wait_for(connection.in_send.is_set, timeout=3.0), "the sender never entered a send"
        time.sleep(0.2)
        assert connection.in_send.is_set(), "the send completed, so the pipe never filled"

        parent.send(SupervisorControlMessage(command=SupervisorCommand.SHUTDOWN))
        commands: list[SupervisorControlMessage] = []
        deadline = time.time() + 3.0
        while time.time() < deadline and not commands:
            commands = channel.drain_commands()
            time.sleep(0.05)

        assert [command.command for command in commands] == [SupervisorCommand.SHUTDOWN]
        assert connection.in_send.is_set(), "the command must arrive while the send is still parked"
    finally:
        channel.close()
        parent.close()
        channel._sender.join(5.0)
        child.close()


class _GatedConnection:
    """A connection stand-in whose first send parks until released, so close() can be raced into it.

    Lets a test hold the sender thread inside a send while a snapshot is handed over and the channel is
    closed, which is the ordering where an accepted frame would otherwise never reach the transport.
    ``fail_after_gate`` makes every later send raise, modelling a pipe that died during the teardown.
    """

    def __init__(self, *, fail_after_gate: bool = False) -> None:
        self.sent: list[object] = []
        self.entered_send = threading.Event()
        self.release = threading.Event()
        self._fail_after_gate = fail_after_gate
        self._gate_passed = False

    def send(self, obj: object) -> None:
        """Record the frame, parking the first caller until the test releases it."""
        if not self.entered_send.is_set():
            self.entered_send.set()
            self.release.wait(5.0)
            self._gate_passed = True
        elif self._fail_after_gate:
            raise BrokenPipeError("pipe is gone")
        self.sent.append(obj)

    def poll(self, timeout: float | None = None) -> bool:
        """No commands ever arrive on this stand-in."""
        return False

    def recv(self) -> object:
        """Never called. The stand-in carries no inbound traffic."""
        raise EOFError

    def close(self) -> None:
        """No resources to release."""


def _channel_on_gated_connection(
    monkeypatch: pytest.MonkeyPatch,
    connection: _GatedConnection,
) -> SupervisorChannel:
    """Start a channel over ``connection`` with a fast liveness cadence, parked inside its first send."""
    monkeypatch.setattr(SupervisorChannel, "_LIVENESS_INTERVAL", 0.01)
    channel = SupervisorChannel(connection)  # pyrefly: ignore
    assert connection.entered_send.wait(5.0), "the sender thread never reached its first send"
    return channel


def test_close_flushes_a_snapshot_handed_over_just_before_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """A snapshot the sender already accepted must still reach the supervisor when the channel stops.

    The worker's final frame is the one carrying ``shutting_down``, and it is handed over at exactly the
    moment the channel is being torn down. Exiting the send loop on the stop flag alone would discard it,
    leaving the supervisor with no record that the worker went quiet on purpose.
    """
    connection = _GatedConnection()
    channel = _channel_on_gated_connection(monkeypatch, connection)

    channel.send_snapshot(_make_snapshot())
    channel.close()
    connection.release.set()
    channel._sender.join(5.0)

    assert not channel._sender.is_alive()
    assert any(isinstance(frame, WorkerStateSnapshot) for frame in connection.sent)


def test_close_with_nothing_pending_exits_promptly(monkeypatch: pytest.MonkeyPatch) -> None:
    """The flush is bounded by what was already accepted; with no frame waiting the loop just ends."""
    connection = _GatedConnection()
    channel = _channel_on_gated_connection(monkeypatch, connection)

    channel.close()
    connection.release.set()
    channel._sender.join(5.0)

    assert not channel._sender.is_alive()
    assert not any(isinstance(frame, WorkerStateSnapshot) for frame in connection.sent)


def test_close_does_not_resend_a_snapshot_already_on_the_wire(monkeypatch: pytest.MonkeyPatch) -> None:
    """The flush covers frames still waiting, not the last one sent; closing repeats nothing."""
    connection = _GatedConnection()
    channel = _channel_on_gated_connection(monkeypatch, connection)
    connection.release.set()

    channel.send_snapshot(_make_snapshot())
    deadline = time.time() + 5.0
    while time.time() < deadline and not any(isinstance(f, WorkerStateSnapshot) for f in connection.sent):
        time.sleep(0.01)

    channel.close()
    channel._sender.join(5.0)

    assert len([f for f in connection.sent if isinstance(f, WorkerStateSnapshot)]) == 1


def test_a_failing_final_flush_neither_hangs_nor_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """A dead pipe at teardown is the ordinary case; the final attempt is best-effort like every other send."""
    connection = _GatedConnection(fail_after_gate=True)
    channel = _channel_on_gated_connection(monkeypatch, connection)

    channel.send_snapshot(_make_snapshot())
    channel.close()
    connection.release.set()
    channel._sender.join(5.0)

    assert not channel._sender.is_alive()
    assert not any(isinstance(frame, WorkerStateSnapshot) for frame in connection.sent)
    assert channel.closed is True


class _FlakyConnection:
    """A connection stand-in that raises queued failures on sends of one frame type, then delivers normally.

    Each send of a ``fail_frame_type`` frame raises the next queued failure until the queue is empty. Every
    other send is recorded in :attr:`sent`.
    """

    def __init__(self, failures: list[BaseException], *, fail_frame_type: type = object) -> None:
        self.sent: list[object] = []
        self._failures = list(failures)
        self._fail_frame_type = fail_frame_type
        self._lock = threading.Lock()

    def send(self, obj: object) -> None:
        """Raise the next queued failure for a matching frame, otherwise record the frame."""
        with self._lock:
            if self._failures and isinstance(obj, self._fail_frame_type):
                raise self._failures.pop(0)
            self.sent.append(obj)

    def frames_of(self, frame_type: type) -> list[object]:
        """Return the recorded frames of ``frame_type``."""
        with self._lock:
            return [frame for frame in self.sent if isinstance(frame, frame_type)]

    def poll(self, timeout: float | None = None) -> bool:
        """No commands ever arrive on this stand-in."""
        return False

    def recv(self) -> object:
        """Never called. The stand-in carries no inbound traffic."""
        raise EOFError

    def close(self) -> None:
        """No resources to release."""


@contextmanager
def _capture_levels() -> Iterator[list[tuple[str, str]]]:
    """Capture ``(level name, message)`` pairs for loguru records emitted inside the block."""
    records: list[tuple[str, str]] = []
    handler_id = logger.add(
        lambda m: records.append((m.record["level"].name, m.record["message"])),
        level="TRACE",
    )
    try:
        yield records
    finally:
        logger.remove(handler_id)


def _wait_for(condition: object, *, timeout: float = 5.0) -> bool:
    """Poll ``condition`` until it holds or ``timeout`` elapses."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if condition():  # type: ignore[operator]
            return True
        time.sleep(0.01)
    return False


def _os_error_with_winerror(winerror: int) -> OSError:
    """Build a plain OSError carrying ``winerror``, as a failed Windows pipe write raises it."""
    error = OSError(f"winerror {winerror}")
    error.winerror = winerror  # pyrefly: ignore
    return error


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(MemoryError(), id="memory_error"),
        pytest.param(_os_error_with_winerror(1455), id="paging_file_too_small"),
        pytest.param(pickle.PicklingError("cannot pickle"), id="pickling_error"),
    ],
)
def test_a_transient_send_failure_keeps_the_channel_alive(
    monkeypatch: pytest.MonkeyPatch,
    failure: BaseException,
) -> None:
    """A send that fails for a reason other than a dead pipe skips that frame and keeps the liveness stream.

    The launcher kills a worker whose frames stop, so closing on a transient failure (host memory
    exhaustion makes pickling or the pipe write fail for a while) would cost a healthy worker its life.
    """
    monkeypatch.setattr(SupervisorChannel, "_LIVENESS_INTERVAL", 0.01)
    connection = _FlakyConnection([failure], fail_frame_type=WorkerLivenessFrame)
    with _capture_levels() as records:
        channel = SupervisorChannel(connection)  # pyrefly: ignore
        try:
            assert _wait_for(lambda: len(connection.frames_of(WorkerLivenessFrame)) >= 1)
            assert channel.closed is False
            assert channel._sender.is_alive()
        finally:
            channel.close()
            channel._sender.join(5.0)

    warnings = [message for level, message in records if level == "WARNING"]
    assert any(type(failure).__name__ in message for message in warnings)
    assert any("recovered" in message for level, message in records)


def test_a_sustained_transient_failure_warns_once_and_reports_the_skipped_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated transient failures produce one warning, and the recovery line counts every skipped frame."""
    monkeypatch.setattr(SupervisorChannel, "_LIVENESS_INTERVAL", 0.01)
    connection = _FlakyConnection([MemoryError() for _ in range(5)], fail_frame_type=WorkerLivenessFrame)
    with _capture_levels() as records:
        channel = SupervisorChannel(connection)  # pyrefly: ignore
        try:
            assert _wait_for(lambda: len(connection.frames_of(WorkerLivenessFrame)) >= 1)
        finally:
            channel.close()
            channel._sender.join(5.0)

    failure_warnings = [m for level, m in records if level == "WARNING" and "MemoryError" in m]
    assert len(failure_warnings) == 1
    recovery_lines = [m for _, m in records if "recovered" in m]
    assert len(recovery_lines) == 1
    assert "5" in recovery_lines[0]


def test_a_snapshot_lost_to_a_transient_failure_is_followed_by_the_next(monkeypatch: pytest.MonkeyPatch) -> None:
    """After a snapshot send fails transiently, the channel still accepts and delivers the next snapshot."""
    monkeypatch.setattr(SupervisorChannel, "_LIVENESS_INTERVAL", 0.01)
    connection = _FlakyConnection([MemoryError()], fail_frame_type=WorkerStateSnapshot)
    channel = SupervisorChannel(connection)  # pyrefly: ignore
    try:
        assert channel.send_snapshot(_make_snapshot()) is True
        assert _wait_for(lambda: not connection._failures)
        assert channel.send_snapshot(_make_snapshot()) is True
        assert _wait_for(lambda: len(connection.frames_of(WorkerStateSnapshot)) >= 1)
        assert channel.closed is False
    finally:
        channel.close()
        channel._sender.join(5.0)


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(BrokenPipeError("pipe is gone"), id="broken_pipe"),
        pytest.param(_os_error_with_winerror(232), id="pipe_being_closed"),
        pytest.param(_os_error_with_winerror(109), id="pipe_ended"),
        pytest.param(EOFError(), id="eof"),
    ],
)
def test_a_dead_pipe_closes_the_channel_and_says_so(
    monkeypatch: pytest.MonkeyPatch,
    failure: BaseException,
) -> None:
    """A dead transport closes the channel, ends the sender thread and logs the close once."""
    monkeypatch.setattr(SupervisorChannel, "_LIVENESS_INTERVAL", 0.01)
    connection = _FlakyConnection([failure], fail_frame_type=WorkerLivenessFrame)
    with _capture_levels() as records:
        channel = SupervisorChannel(connection)  # pyrefly: ignore
        channel._sender.join(5.0)
        assert not channel._sender.is_alive()
        assert channel.closed is True
        assert channel.send_snapshot(_make_snapshot()) is False
        channel.close()

    close_warnings = [m for level, m in records if level == "WARNING" and "receives no more frames" in m]
    assert len(close_warnings) == 1
    assert type(failure).__name__ in close_warnings[0]


def test_scheduling_governance_survives_json_roundtrip() -> None:
    """The RAM-governor posture and latest preload admission are part of the typed snapshot."""
    snapshot = _make_snapshot()
    snapshot.scheduling_governance = SchedulingGovernanceSnapshot(
        ram=RamGovernanceSnapshot(
            measured=True,
            under_pressure=True,
            reason="available 2048 MB below danger floor 4096 MB",
            available_mb=2048,
            floor_mb=4096,
            pop_hold_active=True,
            draining_process_ids=[2],
            shed_card_indices=[0],
        ),
        preload=PreloadAdmissionSnapshot(
            decision="defer_budget",
            model="Flux.1-dev",
            process_id=2,
            reason="VRAM/RAM budget gate",
            timestamp=123.0,
        ),
    )

    restored = WorkerStateSnapshot.model_validate_json(snapshot.model_dump_json())

    assert restored.scheduling_governance.ram.under_pressure is True
    assert restored.scheduling_governance.ram.draining_process_ids == [2]
    assert restored.scheduling_governance.preload.decision == "defer_budget"
    assert restored.scheduling_governance.preload.model == "Flux.1-dev"


def test_model_pool_defaults_to_absent() -> None:
    """A snapshot with the pool disabled carries no ``model_pool`` section, so old supervisors are unaffected."""
    snapshot = _make_snapshot()
    assert snapshot.model_pool is None
    restored = WorkerStateSnapshot.model_validate_json(snapshot.model_dump_json())
    assert restored.model_pool is None


def test_model_pool_snapshot_survives_json_roundtrip() -> None:
    """The pool's seats, bench, lane, demand age, and budget are part of the typed snapshot."""
    snapshot = _make_snapshot()
    snapshot.model_pool = ModelPoolSnapshot(
        enabled=True,
        seats=[
            ModelPoolSeatRow(
                model="Deliberate",
                source="MANUAL",
                state="ACTIVE",
                dwell_seconds=120.0,
                empty_pops=3,
                last_fulfilled_age_seconds=15.0,
                last_match_was_resident=True,
                readiness=ModelPoolSeatReadiness.RESIDENT,
                resident_process_ids=[2],
                resident_device_indices=[0],
            ),
            ModelPoolSeatRow(
                model="AlbedoBase XL",
                source="RANKER",
                state="PENDING_DOWNLOAD",
                dwell_seconds=30.0,
                pending_model="Flux.1-dev",
                rescue_expires_in_seconds=None,
            ),
        ],
        bench=[ModelPoolBenchRow(model="OldModel", reason="EMPTY_POPS", cooldown_remaining_seconds=200.0)],
        current_lane="FIXED",
        last_fixed_seat_count=2,
        demand_age_seconds=42.0,
        download_budget_gb=10.0,
        download_bytes_charged=1024,
        fixed_pops=8,
        fixed_fulfilled=6,
        fixed_resident_hits=5,
        free_pops=3,
        free_fulfilled=1,
        free_resident_hits=0,
    )

    restored = WorkerStateSnapshot.model_validate_json(snapshot.model_dump_json())

    assert restored.model_pool is not None
    assert restored.model_pool.enabled is True
    assert restored.model_pool.seats[0].source == "MANUAL"
    assert restored.model_pool.seats[0].dwell_seconds == 120.0
    assert restored.model_pool.seats[1].pending_model == "Flux.1-dev"
    assert restored.model_pool.bench[0].reason == "EMPTY_POPS"
    assert restored.model_pool.current_lane == "FIXED"
    assert restored.model_pool.demand_age_seconds == 42.0
    assert restored.model_pool.download_bytes_charged == 1024
    assert restored.model_pool.fixed_pops == 8
    assert restored.model_pool.fixed_fulfilled == 6
    assert restored.model_pool.fixed_resident_hits == 5
    assert restored.model_pool.free_pops == 3
    assert restored.model_pool.free_fulfilled == 1
    assert restored.model_pool.free_resident_hits == 0
    assert restored.model_pool.seats[0].readiness is ModelPoolSeatReadiness.RESIDENT
    assert restored.model_pool.seats[0].resident_process_ids == [2]


def _external_process() -> ProcessSnapshot:
    """The supervised text backend's row, as its supervisor projects it."""
    return ProcessSnapshot(
        process_id=TEXT_BACKEND_PROCESS_ID,
        process_type="TEXT_BACKEND",
        device_index=None,
        last_process_state="SERVING",
        is_alive=True,
        is_busy=False,
        is_external=True,
        os_pid=48213,
        display_state="ready",
        loaded_horde_model_name="koboldcpp/Llama-3.2-3B",
        text_backend=TextBackendDetail(
            kind="koboldcpp",
            model_name="koboldcpp/Llama-3.2-3B",
            port=5001,
            context_length=4352,
            max_length=512,
            launch_count=2,
            footprint_mb=2700,
            ready_since=1000.0,
            last_health_ok_at=1000.0,
            tokens_per_second=31.5,
            model_buffer_mb=2227,
            kv_buffer_mb=476,
            compute_buffer_mb=295,
        ),
    )


def test_an_external_process_row_survives_the_json_roundtrip() -> None:
    """A supervised external process reaches the supervisor with its typed detail intact."""
    snapshot = _make_snapshot()
    snapshot.processes.append(_external_process())

    restored = WorkerStateSnapshot.model_validate_json(snapshot.model_dump_json())

    external = restored.processes[1]
    assert external.is_external is True
    assert external.os_pid == 48213
    assert external.display_state == "ready"
    assert external.device_index is None
    assert external.text_backend is not None
    assert external.text_backend.kind == "koboldcpp"
    assert external.text_backend.context_length == 4352
    assert external.text_backend.footprint_mb == 2700
    assert external.text_backend.tokens_per_second == 31.5
    assert (
        external.text_backend.model_buffer_mb,
        external.text_backend.kv_buffer_mb,
        external.text_backend.compute_buffer_mb,
    ) == (2227, 476, 295)


def test_a_map_derived_row_is_never_external() -> None:
    """An inference slot's row leaves the supervised-process fields at their defaults."""
    restored = WorkerStateSnapshot.model_validate_json(_make_snapshot().model_dump_json())

    inference = restored.processes[0]
    assert inference.is_external is False
    assert inference.text_backend is None
    assert inference.display_state is None
    assert inference.os_pid is None


def _capacity_workload_settings() -> CapacityWorkloadSettings:
    return CapacityWorkloadSettings(
        card_profiles=(
            CardWorkloadSettings(
                device_index=0,
                provisioned_threads=2,
                max_threads=2,
                queue_size=1,
                max_power=8,
                max_batch=1,
                safety_on_gpu=False,
                allow_img2img=True,
                allow_inpainting=True,
                allow_lora=False,
                allow_controlnet=False,
                allow_sdxl_controlnet=False,
                allow_post_processing=True,
            ),
        ),
        card_models=((0, ("A", "B", "C")),),
        num_models=3,
        max_power=8,
        max_threads=2,
        queue_size=1,
        max_batch=1,
        safety_on_gpu=False,
        allow_img2img=True,
        allow_lora=False,
        allow_controlnet=False,
        allow_sdxl_controlnet=False,
        allow_post_processing=True,
        high_performance_mode=False,
        moderate_performance_mode=False,
        extra_slow_worker=False,
        alchemist=False,
        alchemy_concurrent=True,
        alchemy_max_concurrency=1,
        alchemy_vram_headroom_mb=2000,
        alchemy_forms=("caption",),
    )


def _changed_value(current: object) -> object:
    if isinstance(current, bool):
        return not current
    if isinstance(current, int):
        return current + 1
    if isinstance(current, tuple):
        return current[:-1]
    raise AssertionError(f"no change rule for {current!r}")


def test_equal_settings_have_equal_fingerprints() -> None:
    """Two separately built equal settings give one fingerprint, so a persisted value matches on reload."""
    assert capacity_workload_fingerprint(_capacity_workload_settings()) == capacity_workload_fingerprint(
        _capacity_workload_settings()
    )


@pytest.mark.parametrize("field_name", list(CapacityWorkloadSettings.model_fields))
def test_changing_any_listed_setting_changes_the_fingerprint(field_name: str) -> None:
    """Every listed integer, flag and form list is part of the fingerprint."""
    settings = _capacity_workload_settings()
    changed = settings.model_copy(update={field_name: _changed_value(getattr(settings, field_name))})

    assert capacity_workload_fingerprint(changed) != capacity_workload_fingerprint(settings)


def test_the_form_order_is_part_of_the_fingerprint() -> None:
    """The forms are fingerprinted as configured, so reordering them counts as a change."""
    settings = _capacity_workload_settings().model_copy(update={"alchemy_forms": ("caption", "nsfw")})
    reordered = settings.model_copy(update={"alchemy_forms": ("nsfw", "caption")})

    assert capacity_workload_fingerprint(reordered) != capacity_workload_fingerprint(settings)
