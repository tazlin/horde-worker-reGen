"""Operator pages share the worker facts and allow only their own local commands."""

import gzip
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from horde_worker_regen.dashboard import operations
from horde_worker_regen.dashboard.live_state import contribution_summary
from horde_worker_regen.dashboard.pages import PAGES, TOOL_PAGES, Page
from horde_worker_regen.dashboard.server import DashboardServer
from horde_worker_regen.process_management.ipc.supervisor_channel import (
    CardSnapshot,
    CurrentDownloadStatus,
    DownloadStatusSnapshot,
    ProcessSnapshot,
    StatsHistoryBackfill,
    StatsRollupRow,
    StatsSample,
    WorkerConfigSummary,
    WorkerStateSnapshot,
    WorkloadTotalsSnapshot,
)
from horde_worker_regen.process_management.scheduling.workload_kind import WorkloadKind
from horde_worker_regen.stats_operations import default_stats_dir
from horde_worker_regen.tui import health
from horde_worker_regen.tui.attach import AttachedWorkerSupervisor
from horde_worker_regen.tui.worker_launcher import SupervisorStatus, WorkerProcessMode


@pytest.fixture
def host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Stand in for an attached local dashboard with a live worker."""
    monkeypatch.chdir(tmp_path)
    host = Mock(spec=AttachedWorkerSupervisor)
    host.connected = True
    host.lifecycle_resolved = True
    host.status = SupervisorStatus.RUNNING
    host.mode = WorkerProcessMode.FAKE
    host.latest_snapshot = WorkerStateSnapshot(
        config=WorkerConfigSummary(dreamer_name="Test worker", worker_version="1.2", horde_username="Tester"),
        downloads=DownloadStatusSnapshot(),
        per_card=[CardSnapshot(device_index=0, device_name="Test GPU")],
        stats_model_rollups=[StatsRollupRow(model="<unsafe>", jobs=2)],
    )
    return host


def _render(page: Page, host: Mock, data: dict[str, object]) -> str:
    """Return a tool page's markup inside the layout that the server supplies."""
    server = DashboardServer(("127.0.0.1", 1), config_path=Path("bridgeData.yaml"))
    server.supervisor = host
    html = server._render(PAGES[page], data=data).text
    assert html is not None
    return html


@pytest.mark.parametrize("page", TOOL_PAGES)
def test_native_operator_page_renders_and_escapes(page: Page, host: Mock) -> None:
    """Render every page with and without live facts, never interpreting model names as markup."""
    host.mode = WorkerProcessMode.REAL
    for live in (True, False):
        if not live:
            host.latest_snapshot = None
        data = operations.view(page, host, {}, files=True)
        html = _render(page, host, data)
        assert 'id="operator"' in html
        assert "<unsafe>" not in html
        if page is Page.STATS and live:
            assert "&lt;unsafe&gt;" in html
        if page is Page.GPUS and live:
            assert "Test GPU" in html


def test_log_tail_masks_credentials_and_restricts_filenames(host: Mock) -> None:
    """Only known logs can be read and secrets are removed before filtering."""
    logs = operations.default_log_dir()
    logs.mkdir(parents=True, exist_ok=True)
    Path("bridgeData.yaml").write_text(
        "api_key: test-private-key\ntext_backend_password: private123\n", encoding="utf-8"
    )
    (logs / "bridge.log").write_text(
        "today | INFO | test-private-key and private123\ntoday | WARNING | other line\n", encoding="utf-8"
    )
    data = operations.view(Page.LOGS, host, {"level": "INFO"}, files=True)
    assert len(data["lines"]) == 1
    assert "private" not in data["lines"][0]
    with pytest.raises(ValueError):
        operations.view(Page.LOGS, host, {"file": "../bridgeData.yaml"}, files=True)


def test_operator_commands_restrict_page_and_value(host: Mock) -> None:
    """Download limits and local pauses reach the right command without accepting arbitrary names."""
    operations.perform(Page.DOWNLOADS, host, {"action": "rate", "limit": 500}, files=True)
    host.request_download_rate_limit.assert_called_once_with(500)
    operations.perform(Page.CONTROL, host, {"action": "pause"}, files=True)
    host.request_pause.assert_called_once_with()
    for invalid in (-1, False, "1"):
        with pytest.raises(ValueError):
            operations.perform(Page.DOWNLOADS, host, {"action": "rate", "limit": invalid}, files=True)
    with pytest.raises(ValueError):
        operations.perform(Page.LOGS, host, {"action": "restart"}, files=True)
    host.request_restart.assert_not_called()
    host.lifecycle_resolved = False
    with pytest.raises(ValueError):
        operations.perform(Page.CONTROL, host, {"action": "restart"}, files=True)


def test_assessment_requires_stopped_worker_and_valid_tiers(host: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    """A live worker cannot be interrupted and launch flags cannot come from the browser."""
    start = Mock()
    monkeypatch.setattr(operations._benchmark, "start", start)
    with pytest.raises(ValueError):
        operations.perform(Page.BENCHMARK, host, {"action": "run", "tiers": ["sdxl"]}, files=True)
    host.status = SupervisorStatus.STOPPED
    host.is_alive.return_value = False
    data = operations.view(Page.BENCHMARK, host, {}, files=True)
    assert data["status"] == "stopped"
    with pytest.raises(ValueError):
        operations.perform(Page.BENCHMARK, host, {"action": "run", "tiers": ["--force"]}, files=True)
    start.assert_not_called()
    operations.perform(Page.BENCHMARK, host, {"action": "run", "tiers": ["sd15"], "force": True}, files=True)
    options = start.call_args.args[0]
    assert not options.force
    assert options.process_mode == "fake"


def test_download_picker_rechecks_selection_before_pausing(host: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stale picker cannot download an arbitrary model or interrupt serving."""
    monkeypatch.setattr(operations, "_download_choices", lambda: {"chosen": "3 GB"})
    with pytest.raises(ValueError):
        operations.perform(Page.DOWNLOADS, host, {"action": "fetch", "models": ["removed"]}, files=True)
    host.request_downloads_only_hold.assert_not_called()
    operations.perform(Page.DOWNLOADS, host, {"action": "fetch", "models": ["chosen"], "aux": True}, files=True)
    host.request_downloads_only_hold.assert_called_once_with()
    host.request_download_models.assert_called_once_with(["chosen"], include_aux=True)


def test_restore_refuses_a_stale_settings_page(tmp_path: Path) -> None:
    """Benchmark restore must leave a concurrent settings edit intact."""
    from horde_worker_regen.tui.benchmark_launcher import apply_known_good_to_config
    from horde_worker_regen.tui.config_form import load_revision

    path = tmp_path / "bridgeData.yaml"
    _, revision = load_revision(path)
    path.write_text("max_threads: 4", encoding="utf-8")
    with pytest.raises(FileExistsError):
        apply_known_good_to_config({"max_threads": 2}, path, expected_revision=revision)
    assert path.read_text(encoding="utf-8") == "max_threads: 4"


def test_native_stats_trends_merge_history_and_count_eligible_time(host: Mock) -> None:
    """Overlap in the recent and decimated series must not count the same increase twice."""
    first = StatsSample(timestamp=10, kudos_this_session=5, jobs_submitted=1)
    last = StatsSample(timestamp=70, kudos_this_session=25, jobs_submitted=4, eligible_seconds_total=30)
    snapshot = host.latest_snapshot
    snapshot.timestamp = 70
    snapshot.session_start_time = 10
    snapshot.stats_history_backfill = StatsHistoryBackfill(all_session_samples=[first, last], recent_samples=[last])
    data = operations.view(Page.STATS, host, {"window": "all"}, files=True)
    jobs, kudos = data["trends"]["charts"]
    assert sum(jobs["bars"]) == 3
    assert kudos["value"] == 2400
    html = _render(Page.STATS, host, data)
    assert "2400.0 per active hour" in html
    assert html.count("<rect ") == 96


def test_native_benchmark_choices_are_bounded(host: Mock) -> None:
    """Each exclusion and tier must come from the terminal dashboard's shared descriptors."""
    options = operations._options({"tiers": ["zimage"], "minutes": 5, "exclude": ["threads"]}, host)
    assert options.time_limit_minutes == 5
    assert options.excluded_capabilities == ["threads"]
    assert options.validate
    for bad in ({"minutes": -3}, {"exclude": ["--force"]}):
        with pytest.raises(ValueError):
            operations._options({"tiers": ["sdxl"], **bad}, host)


def test_history_compares_rotations_without_loading_private_fields(host: Mock) -> None:
    """Only recorded deliveries count and old compressed segments remain available."""
    directory = default_stats_dir()
    directory.mkdir(parents=True, exist_ok=True)
    record = json.dumps(
        {"event": "job_completed", "job": {"workload": "alchemy", "kudos_reward": 10, "job_id": "private-id"}}
    )
    failed = json.dumps({"event": "job_completed", "job": {"faulted": True}})
    (directory / "stats-v1-20260101-010101-000.jsonl").write_text(record + "\n" + failed, encoding="utf-8")
    with gzip.open(directory / "stats-v1-20260102-010101-000.jsonl.gz", "wt", encoding="utf-8") as compressed:
        compressed.write(record)
    (directory / "stats-v1-20260102-010101-001.jsonl").write_text(record + "\n{", encoding="utf-8")
    params = {"history": "1", "session": "20260102-010101 v1", "compare": "20260101-010101 v1"}
    assert "history" not in operations.view(Page.STATS, host, params, files=False)
    host.mode = WorkerProcessMode.REAL
    host.latest_snapshot = None
    data = operations.view(Page.STATS, host, params, files=True)
    rows = {row["label"]: row for row in data["history"]["values_by_metric"]}
    assert rows["Requests delivered"]["difference"] == 1
    assert rows["Alchemy"]["now"] == 2
    assert rows["Recorded kudos"]["difference"] == 10
    assert rows["Faults"]["difference"] == -1
    html = _render(Page.STATS, host, data)
    assert "What was recorded" in html
    assert "private-id" not in html
    with pytest.raises(ValueError):
        operations.view(Page.STATS, host, {**params, "session": "../bridgeData.yaml"}, files=True)


def test_home_distinguishes_quiet_demand_from_uncertain_intake(host: Mock) -> None:
    """An empty reply warrants reassurance, while a long silence alone leaves room for investigation."""
    snap = host.latest_snapshot
    snap.processes = [
        ProcessSnapshot(
            process_id=0, process_type="INFERENCE", last_process_state="WAITING_FOR_JOB", is_alive=True, is_busy=False
        )
    ]
    snap.seconds_since_last_pop = 700
    snap.last_pop_no_jobs_available = True
    report = health.derive(snap, host.status, 0)
    state = contribution_summary(snap, report, lambda _page: True)
    assert state["headline"] == health.home_status(report, snap).headline == "Waiting for requests"
    assert "Quiet spells" in str(state["detail"])
    assert state["next_step"] is None
    snap.last_pop_no_jobs_available = False
    report = health.derive(snap, host.status, 0)
    state = contribution_summary(snap, report, lambda _page: True)
    assert "Quiet spells" not in str(state["detail"])
    assert state["next_step"] == ("See what might be holding up requests", "/native/insights")
    assert contribution_summary(snap, report, lambda _page: False)["next_step"] is None


def test_progress_uses_reported_transfers_and_completed_requests(host: Mock) -> None:
    """Expose estimated completion and a recovery path without sending the target directory."""
    snapshot = host.latest_snapshot
    snapshot.workload_totals = {WorkloadKind.ALCHEMY: WorkloadTotalsSnapshot(completed=5, faulted=2, kudos=44)}
    snapshot.downloads = DownloadStatusSnapshot(
        paused=True,
        current=CurrentDownloadStatus(
            model_name="Small",
            feature="image",
            target_dir="private-dir",
            downloaded_bytes=100,
            total_bytes=400,
            eta_seconds=17,
            speed_bps=50,
        ),
    )
    report = health.derive(snapshot, host.status, 0)
    details = contribution_summary(snapshot, report, lambda _page: True)
    assert details["completed"] == 5
    assert details["next_step"] == ("Check the interrupted downloads", "/native/downloads")
    assert details["transfers"] == [
        {"name": "Small", "percent": 25, "bytes": 100, "size": 400, "speed": 50, "eta": 17}
    ]
    assert "private-dir" not in str(details)
