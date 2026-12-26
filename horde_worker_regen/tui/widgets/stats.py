"""Stats tab: worker-owned counters, rollups, trend detail, and JSONL export control."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.containers import Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Button, Collapsible, Select, Static

from horde_worker_regen.app_state import OverviewTrendWindow
from horde_worker_regen.process_management.ipc.supervisor_channel import (
    ModelPoolSnapshot,
    PopGovernorsSnapshot,
    StatsRollupRow,
    WorkerStateSnapshot,
    WorkloadTotalsSnapshot,
)
from horde_worker_regen.process_management.lifecycle.horde_process import WorkerCapability
from horde_worker_regen.process_management.scheduling.workload_flow import WorkloadKind, capability_for_alchemy_form
from horde_worker_regen.tui.formatters import (
    WORKLOAD_LABELS,
    format_percent,
    human_bytes,
    human_duration,
    human_mb,
    short_baseline,
    shorten,
)
from horde_worker_regen.tui.responsive import ResponsiveModalScreen
from horde_worker_regen.tui.session_history import session_history
from horde_worker_regen.tui.trends import trend_charts
from horde_worker_regen.tui.widgets.earning import CardEarningView
from horde_worker_regen.tui.widgets.startup_measurement import StartupMeasurementView


class SessionHistoryModal(ResponsiveModalScreen[None]):
    """Browse local retained stats or compare two sessions without blocking live updates."""

    BINDINGS = [("escape", "close", "Close")]
    DEFAULT_CSS = """
    SessionHistoryModal {align: center middle;}
    SessionHistoryModal VerticalScroll {
        width: 94%; height: 94%; border: thick $accent; background: $surface; padding: 0 1;
    }
    SessionHistoryModal Static {height: auto;}
    """

    def __init__(self, allowed: Callable[[], bool]) -> None:
        """Check the host and file boundary whenever statistics are requested."""
        super().__init__()
        self._allowed = allowed

    def compose(self) -> ComposeResult:
        """Offer the same recorded sessions and subtraction order as the browser."""
        with VerticalScroll():
            yield Static("Earlier sessions · only records still on disk count.")
            yield Select([], prompt="Choose a session", id="session-first")
            yield Select([], prompt="Compare with (optional)", id="session-second")
            yield Button("Show results", id="session-show", disabled=True)
            yield Static("Looking for saved statistics…", id="session-output", markup=False)
            yield Button("Close", id="session-close")

    def on_mount(self) -> None:
        """Discover files only on explicit request."""
        self._load({})

    @work(exclusive=True, exit_on_error=False)
    async def _load(self, params: dict[str, str]) -> None:
        output = self.query_one("#session-output", Static)
        button = self.query_one("#session-show", Button)
        button.disabled = True
        choices_available = bool(params)
        try:
            if not self._allowed():
                output.update("Open the dashboard on the worker computer to read saved sessions.")
                return
            data = await asyncio.to_thread(session_history, params)
            if not self.is_mounted:
                return
            if not self._allowed():
                output.update("Access to the worker files changed. Reconnect to compare sessions.")
                return
            if not params:
                choices = [(key, key) for key in data["sessions"]]
                if not choices:
                    output.update("No saved sessions. Enable JSONL export on Stats to record future requests.")
                    return
                choices_available = True
                for selector in self.query(Select):
                    selector.set_options(choices)
                self.query_one("#session-first", Select).value = choices[0][1]
                output.update("Choose one session or two to compare. Difference is first minus second.")
                return
            table = Table(expand=True, padding=(0, 0))
            table.add_column("Measure")
            table.add_column("First", justify="right")
            comparing = bool(params.get("compare"))
            if comparing:
                table.add_column("Second", justify="right")
                table.add_column("Diff", justify="right")
            for row in data["values_by_metric"]:
                keys = ("now", "previous", "difference") if comparing else ("now",)
                table.add_row(
                    row["label"],
                    *(
                        "—" if row[k] is None else f"{row[k]:,}" if isinstance(row[k], int) else f"{row[k]:,.2f}"
                        for k in keys
                    ),
                )
            output.update(table)
        except (OSError, ValueError) as exc:
            output.update(f"Could not read saved statistics. {exc}")
        finally:
            if self.is_mounted:
                button.disabled = not self._allowed() or not choices_available

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Read at most two chosen sessions or return to the live figures."""
        if event.button.id == "session-close":
            self.action_close()
            return
        first = self.query_one("#session-first", Select).value
        second = self.query_one("#session-second", Select).value
        if not isinstance(first, str):
            self.notify("Choose a session first.")
            return
        params = {"session": first}
        if second == first:
            self.notify("Choose a different second session or clear the comparison.")
            return
        if isinstance(second, str):
            params["compare"] = second
        self.query_one("#session-output", Static).update("Reading saved statistics…")
        self._load(params)

    def action_close(self) -> None:
        """Dismiss the session picker."""
        self.dismiss()


class StatsView(Vertical):
    """Expanded statistics home for session counters, job rollups, and stats export."""

    class ExportToggled(Message):
        """Request that the worker enable or disable stats JSONL export."""

        def __init__(self, enabled: bool) -> None:
            """Store the requested export state."""
            super().__init__()
            self.enabled = enabled

    DEFAULT_CSS = """
    StatsView #stats-maintenance-clock {
        height: 1;
        padding: 0 1;
    }
    StatsView #stats-body {
        height: 1fr;
    }
    StatsView #stats-export-button {
        width: 26;
        margin-bottom: 1;
    }
    """

    def __init__(self, history_allowed: Callable[[], bool] | None = None) -> None:
        """Initialize the tab with no snapshot yet."""
        super().__init__()
        self._history_allowed = history_allowed
        self._snapshot: WorkerStateSnapshot | None = None
        self._export_enabled: bool | None = None
        self._maintenance_started_at: float | None = None

    def compose(self) -> ComposeResult:
        """Lay out export control and the scrollable stats body."""
        yield Static(id="stats-maintenance-clock")
        yield Button("Enable JSONL export", id="stats-export-button")
        with VerticalScroll(id="stats-body"):
            if self._history_allowed:
                yield Button("Earlier sessions", id="stats-history")
            yield Static(id="stats-headlines")
            with Collapsible(title="Trend values", collapsed=True):
                yield Select(
                    [(window.value, window.value) for window in OverviewTrendWindow],
                    value=OverviewTrendWindow.FIFTEEN_MINUTES.value,
                    allow_blank=False,
                    id="stats-window",
                )
                yield Button("Show latest values", id="stats-values")
                yield Static("Choose a window to read its values from oldest to newest.", id="stats-numbers")
            yield CardEarningView()
            yield StartupMeasurementView()
            yield Static(id="stats-governors")
            yield Static(id="stats-model-pool")
            yield Static(id="stats-export")
            yield Static(id="stats-by-workload")
            yield Static(id="stats-by-model")
            yield Static(id="stats-by-baseline")
            yield Static(id="stats-by-form")

    def on_mount(self) -> None:
        """Hide the maintenance clock banner until maintenance is active."""
        self.query_one("#stats-maintenance-clock").display = False
        self.set_interval(1.0, self._refresh_maintenance_clock)

    def update_maintenance_start(self, started_at: float | None) -> None:
        """Set or clear the maintenance start timestamp; the 1s timer handles rendering."""
        self._maintenance_started_at = started_at

    def _refresh_maintenance_clock(self) -> None:
        """Rerender the maintenance-duration banner every second."""
        static = self.query_one("#stats-maintenance-clock", Static)
        if self._maintenance_started_at is None:
            static.display = False
            return
        elapsed = int(time.monotonic() - self._maintenance_started_at)
        h, remainder = divmod(elapsed, 3600)
        m, s = divmod(remainder, 60)
        text = Text()
        text.append(" MAINTENANCE ", style="bold white on dark_orange")
        text.append(f"  In maintenance mode for {h:02d}:{m:02d}:{s:02d}", style="bold yellow")
        static.update(text)
        static.display = True

    def update_snapshot(self, snapshot: WorkerStateSnapshot | None, *, render_readings: bool = True) -> None:
        """Always update the live export control, even when the stats panels are frozen."""
        if self._history_allowed:
            self.query_one("#stats-history", Button).display = self._history_allowed()
        self._export_enabled = snapshot.stats_export.enabled if snapshot is not None else None
        button = self.query_one("#stats-export-button", Button)
        button.disabled = self._export_enabled is None
        button.label = "Disable JSONL export" if self._export_enabled else "Enable JSONL export"
        if not render_readings:
            return
        self._snapshot = snapshot
        if snapshot is None:
            placeholder = Panel(
                Text("Waiting for the worker's first status update.", style="grey62"),
                title="Stats",
                border_style="grey37",
            )
            self.query_one("#stats-headlines", Static).update(placeholder)
            return
        self.query_one("#stats-headlines", Static).update(self._render_headlines(snapshot))
        # Card earning measures image jobs, so a worker that does not serve them shows the section only once
        # it has figures. Assigning display restyles the subtree even when unchanged, so it is compared first.
        earning_view = self.query_one(CardEarningView)
        shows_earning = snapshot.config.dreamer or bool(snapshot.card_earning.rows)
        if earning_view.display != shows_earning:
            earning_view.display = shows_earning
        if shows_earning:
            earning_view.update_earning(snapshot.card_earning, now=snapshot.timestamp)
        measurement_view = self.query_one(StartupMeasurementView)
        shows_measurement = bool(snapshot.startup_context_readings)
        if measurement_view.display != shows_measurement:
            measurement_view.display = shows_measurement
        if shows_measurement:
            measurement_view.update_readings(snapshot.startup_context_readings)
        governors_static = self.query_one("#stats-governors", Static)
        has_governors = bool(snapshot.pop_governors.governors)
        governors_static.display = has_governors
        if has_governors:
            governors_static.update(self._render_governors(snapshot.pop_governors))
        pool = snapshot.model_pool
        pool_static = self.query_one("#stats-model-pool", Static)
        if pool is not None and pool.enabled:
            pool_static.display = True
            pool_static.update(self._render_model_pool(pool))
            seated_models = frozenset(seat.model for seat in pool.seats if seat.model is not None)
        else:
            pool_static.display = False
            seated_models = frozenset()
        self.query_one("#stats-export", Static).update(self._render_export(snapshot))
        workload_static = self.query_one("#stats-by-workload", Static)
        workload_static.display = self._shows_workload_split(snapshot)
        if workload_static.display:
            workload_static.update(self._render_workload_totals(snapshot.workload_totals))
        self.query_one("#stats-by-model", Static).update(
            self._render_rollups("By model totals", snapshot.stats_model_rollups, seated_models=seated_models)
        )
        self.query_one("#stats-by-baseline", Static).update(
            self._render_rollups("By baseline totals", snapshot.stats_baseline_rollups),
        )
        # The by-form table is alchemy-specific; show it only for an alchemist worker (or once forms exist)
        # so a dreamer worker's Stats tab is unchanged.
        form_static = self.query_one("#stats-by-form", Static)
        form_static.display = snapshot.config.alchemist or bool(snapshot.stats_form_rollups)
        if form_static.display:
            form_static.update(self._render_form_rollups(snapshot.stats_form_rollups))

    def on_select_changed(self, event: Select.Changed) -> None:
        """Refresh numeric readings when the operator changes the trend window."""
        if event.select.id == "stats-window" and isinstance(event.value, str):
            self._show_trends(event.value)

    def _show_trends(self, window: str) -> None:
        output = self.query_one("#stats-numbers", Static)
        values = trend_charts(self._snapshot, {"window": window}) if self._snapshot else {}
        charts = values.get("charts", [])
        if not charts:
            output.update("Waiting for two recorded readings.")
            return
        duration = values["slice_seconds"]
        table = Table(title=f"{window} · {duration:g}s per slice · oldest first", expand=True, padding=(0, 0))
        table.add_column("Slice")
        headlines = []
        for chart in charts:
            table.add_column(chart["heading"] + (" (%)" if chart["units"].startswith("%") else ""), justify="right")
            rate = chart["value"]
            value = f"{rate:,.2f} {chart['units']}" if rate is not None else "Not measured yet"
            headlines.append(Text(f"{chart['heading']} · {value}"))
        for index, row in enumerate(zip(*(chart["numbers"] for chart in charts), strict=True), 1):
            table.add_row(str(index), *("—" if v is None else f"{v:,.2f}" for v in row))
        output.update(Group(*headlines, Text("Empty slices can indicate missing readings."), table))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Inspect recorded sessions or request a live export change."""
        if event.button.id == "stats-values":
            self._show_trends(str(self.query_one("#stats-window", Select).value))
            return
        if event.button.id == "stats-history" and self._history_allowed:
            self.app.push_screen(SessionHistoryModal(self._history_allowed))
            return
        if event.button.id != "stats-export-button" or self._export_enabled is None:
            return
        self.post_message(self.ExportToggled(not self._export_enabled))

    @staticmethod
    def _shows_workload_split(snapshot: WorkerStateSnapshot) -> bool:
        """Whether the by-workload table earns its space on this worker.

        The headline counters include the whole worker's jobs and kudos, so an image-only worker learns
        nothing from a table that restates them. A non-image workload is measured in figures the headline
        has no room for (a text flow's mean generated tokens has nowhere else to appear), so one row is
        worth showing as soon as such a workload has totals.
        """
        return any(workload is not WorkloadKind.IMAGE_GENERATION for workload in snapshot.workload_totals)

    @staticmethod
    def _render_headlines(snapshot: WorkerStateSnapshot) -> Panel:
        sample = snapshot.latest_stats_sample
        grid = Table.grid(padding=(0, 3))
        grid.add_column(style="bold cyan", no_wrap=True)
        grid.add_column(no_wrap=True)
        # The headline figure is a reduction across the driven cards, so a multi-GPU worker gets each
        # card's own duty beside it rather than a number that describes neither card.
        duty_per_card = snapshot.gpu_utilization_mean_percent_per_card
        gpu_duty = format_percent(snapshot.gpu_utilization_mean_percent)
        if len(duty_per_card) > 1:
            breakdown = ", ".join(f"card {index} {value:.0f}%" for index, value in sorted(duty_per_card.items()))
            gpu_duty = f"{gpu_duty} ({breakdown})"
        rows = [
            ("Jobs", f"{snapshot.num_jobs_submitted:,} submitted / {snapshot.num_jobs_faulted:,} faulted"),
            (
                "Kudos/hr",
                "-" if snapshot.kudos_per_hour is None else f"{snapshot.kudos_per_hour:,.0f} while working",
            ),
            ("GPU duty", gpu_duty),
            ("Recoveries", f"{snapshot.num_process_recoveries:,}"),
            ("Lane start failures", f"{snapshot.num_lane_start_failures:,}"),
            ("Slowdowns", f"{snapshot.num_job_slowdowns:,}"),
            ("No-work time", human_duration(snapshot.time_spent_no_jobs_available)),
            ("Pipeline", f"{snapshot.jobs_pending_inference} queued / {snapshot.jobs_in_progress} in progress"),
        ]
        if snapshot.config.alchemist:
            detail = f"{snapshot.alchemy_total_submitted:,} submitted / {snapshot.alchemy_total_faulted:,} faulted"
            graph_forms = sum(
                row.jobs for row in snapshot.stats_form_rollups if StatsView._form_kind_label(row.model) == "graph"
            )
            clip_forms = sum(
                row.jobs for row in snapshot.stats_form_rollups if StatsView._form_kind_label(row.model) == "clip"
            )
            if graph_forms or clip_forms:
                detail += f"  ({graph_forms:,} graph / {clip_forms:,} clip)"
            rows.append(("Alchemy", detail))
        if sample is not None:
            rows.append(("Last sample", human_duration(max(0.0, snapshot.timestamp - sample.timestamp)) + " ago"))
        for label, value in rows:
            grid.add_row(label, value)
        return Panel(grid, title="Session stats", title_align="left", border_style="grey37", padding=(0, 1))

    @staticmethod
    def _render_export(snapshot: WorkerStateSnapshot) -> Panel:
        export = snapshot.stats_export
        lines: list[Text] = []
        state = "enabled" if export.enabled else "off"
        style = "green" if export.enabled else "grey62"
        lines.append(Text.assemble(("Export ", "grey50"), (state, f"bold {style}")))
        if export.active_file_path:
            lines.append(Text.assemble(("File ", "grey50"), (export.active_file_path, "grey70")))
        lines.append(Text.assemble(("Stats files ", "grey50"), (human_bytes(export.bytes_in_stats_files), "grey70")))
        if export.warning_over_50_mib:
            lines.append(
                Text("The stats JSONL files are over 50 MiB. Delete old ones you no longer need.", style="yellow")
            )
        if export.last_write_error:
            lines.append(Text(f"Last write error: {export.last_write_error}", style="red"))
        return Panel(Group(*lines), title="JSONL export", title_align="left", border_style="grey37", padding=(0, 1))

    @staticmethod
    def _render_governors(governors: PopGovernorsSnapshot) -> Panel:
        """Render the per-governor session aggregates: how often each engaged and how long it held.

        Lets an operator compare how much of the session each pop/scheduling governor consumed (the share is
        the clearest signal of which condition is shaping throughput), with the currently-engaged ones marked.
        Ordered by the registry: active governors first, then by total time.
        """
        table = Table(expand=True, border_style="grey37", header_style="bold")
        table.add_column("Governor", no_wrap=True)
        table.add_column("State", no_wrap=True)
        table.add_column("Times", justify="right")
        table.add_column("Total", justify="right")
        table.add_column("% session", justify="right")
        for governor in governors.governors:
            if governor.active:
                if governor.expected_remaining_seconds is not None:
                    state = Text(
                        f"active (~{human_duration(governor.expected_remaining_seconds)} left)", style="yellow"
                    )
                else:
                    state = Text(f"active ({human_duration(governor.current_spell_seconds)})", style="yellow")
            else:
                state = Text("idle", style="grey50")
            table.add_row(
                governor.label,
                state,
                f"{governor.triggers:,}",
                human_duration(governor.total_active_seconds),
                f"{governor.fraction_of_session * 100:.1f}%",
            )
        return Panel(table, title="Pop governors", title_align="left", border_style="grey37", padding=(0, 1))

    @staticmethod
    def _render_model_pool(pool: ModelPoolSnapshot) -> Panel:
        """Render model-pool pop matches, resident hits, seat readiness, and bench size.

        The fixed and free lanes are shown apart. Matches measure successful pop responses; resident hits are
        the subset whose model was already loaded by a live inference process. Neither is completion throughput.
        """
        grid = Table.grid(padding=(0, 3))
        grid.add_column(style="bold cyan", no_wrap=True)
        grid.add_column(no_wrap=True)
        active_seats = sum(1 for seat in pool.seats if seat.model is not None)
        resident_seats = sum(1 for seat in pool.seats if seat.readiness == "RESIDENT")
        grid.add_row("Seats", f"{resident_seats} resident / {active_seats} seated / {len(pool.seats)} total")
        grid.add_row("Bench", str(len(pool.bench)))
        grid.add_row("Last routed lane", pool.current_lane or "-")
        grid.add_row(
            "Fixed lane",
            StatsView._lane_pop_summary(pool.fixed_fulfilled, pool.fixed_pops, pool.fixed_resident_hits),
        )
        grid.add_row(
            "Free lane",
            StatsView._lane_pop_summary(pool.free_fulfilled, pool.free_pops, pool.free_resident_hits),
        )
        return Panel(grid, title="Model pool", title_align="left", border_style="grey37", padding=(0, 1))

    @staticmethod
    def _lane_pop_summary(matches: int, pops: int, resident_hits: int) -> str:
        """Format a lane's matches, pop rate, and resident subset, or a dash before any pop."""
        if pops <= 0:
            return "-"
        return f"{matches:,} / {pops:,} matched ({matches / pops * 100:.0f}%), {resident_hits:,} resident"

    @staticmethod
    def _render_rollups(
        title: str,
        rows: list[StatsRollupRow],
        *,
        seated_models: frozenset[str] = frozenset(),
    ) -> Panel:
        """Render a by-model or by-baseline totals table.

        On the by-model table, a model that currently holds a pool seat is marked with a ``◆`` suffix (a
        legend rides the panel subtitle) so an operator reads a seated model's jobs/megapixelsteps/latency in
        place, without a duplicate per-seat table.
        """
        table = Table(expand=True, border_style="grey37", header_style="bold")
        is_model_table = title == "By model totals"
        first = "Model" if is_model_table else "Baseline"
        table.add_column(first, no_wrap=True)
        if is_model_table:
            table.add_column("Baseline", no_wrap=True)
        table.add_column("Jobs", justify="right")
        table.add_column("Megapixelsteps", justify="right")
        table.add_column("Sampling", justify="right")
        table.add_column("E2E", justify="right")
        table.add_column("Batch>1", justify="right")
        any_seated_shown = False
        if not rows:
            empty = ["no finished image jobs yet"] + ([""] if is_model_table else []) + ["", "", "", "", ""]
            table.add_row(*empty)
        else:
            for row in rows:
                seated = is_model_table and row.model is not None and row.model in seated_models
                any_seated_shown = any_seated_shown or seated
                first_cell: str | Text
                if not is_model_table:
                    first_cell = short_baseline(row.baseline)
                elif seated:
                    first_cell = Text.assemble((shorten(row.model, 32), ""), (" ◆", "cyan"))
                else:
                    first_cell = shorten(row.model, 32)
                cells: list[str | Text] = [first_cell]
                if is_model_table:
                    cells.append(short_baseline(row.baseline))
                cells.extend(
                    [
                        f"{row.jobs:,}",
                        f"{row.megapixelsteps:,.1f}",
                        human_duration(row.sampling_seconds),
                        human_duration(row.e2e_seconds),
                        f"{row.batch_gt_one_jobs:,}",
                    ],
                )
                table.add_row(*cells)
        subtitle = "◆ holds a model-pool seat" if any_seated_shown else None
        return Panel(
            table,
            title=title,
            title_align="left",
            subtitle=subtitle,
            subtitle_align="right",
            border_style="grey37",
            padding=(0, 1),
        )

    @classmethod
    def _render_workload_totals(cls, totals: dict[WorkloadKind, WorkloadTotalsSnapshot]) -> Panel:
        """Render this session's completed, faulted and earned figures split by workload.

        The headline counters are one pair for the whole worker, which says nothing about which flow
        earned what on a worker serving more than one. Only text has a mean token count, and only
        against a backend that counts its own tokens, so the column is otherwise a dash rather than a
        zero a reader would take for a measurement.
        """
        table = Table(expand=True, border_style="grey37", header_style="bold")
        table.add_column("Workload", no_wrap=True)
        table.add_column("Completed", justify="right")
        table.add_column("Faulted", justify="right")
        table.add_column("Kudos", justify="right")
        table.add_column("Mean tokens", justify="right")
        for workload, row in sorted(totals.items(), key=lambda item: item[0].value):
            faulted = Text(f"{row.faulted:,}", style="red" if row.faulted else "grey50")
            mean_tokens = "-" if row.mean_generated_tokens is None else f"{row.mean_generated_tokens:,.0f}"
            table.add_row(
                WORKLOAD_LABELS.get(workload, workload.value),
                f"{row.completed:,}",
                faulted,
                f"{row.kudos:,.1f}",
                mean_tokens,
            )
        return Panel(table, title="By workload totals", title_align="left", border_style="grey37", padding=(0, 1))

    @staticmethod
    def _render_form_rollups(rows: list[StatsRollupRow]) -> Panel:
        """Render finalized alchemy forms by form: count, average and total pop->submit time.

        The alchemist analogue of the by-model table. The diffusion-specific columns (megapixelsteps,
        sampling, batch) do not apply to alchemy forms and are omitted; the per-form average is the headline
        an operator wants for sense of how long each form takes.
        """
        table = Table(expand=True, border_style="grey37", header_style="bold")
        table.add_column("Form", no_wrap=True)
        table.add_column("Kind", no_wrap=True)
        table.add_column("Forms", justify="right")
        table.add_column("Faulted", justify="right")
        table.add_column("Avg E2E", justify="right")
        table.add_column("Total E2E", justify="right")
        table.add_column("Peak VRAM", justify="right")
        if not rows:
            table.add_row("no finished alchemy forms yet", "", "", "", "", "", "")
        else:
            for row in rows:
                average = row.e2e_seconds / row.jobs if row.jobs else 0.0
                faulted = Text(f"{row.faulted_jobs:,}", style="red" if row.faulted_jobs else "grey50")
                table.add_row(
                    shorten(row.model, 32),
                    StatsView._form_kind_label(row.model),
                    f"{row.jobs:,}",
                    faulted,
                    human_duration(average),
                    human_duration(row.e2e_seconds),
                    human_mb(row.vram_high_water_mb) if row.vram_high_water_mb else "-",
                )
        return Panel(table, title="By alchemy form totals", title_align="left", border_style="grey37", padding=(0, 1))

    @staticmethod
    def _form_kind_label(form: str | None) -> str:
        """Classify a form as graph (runs on the post-processing lane) or CLIP (runs on the safety process)."""
        if form is None:
            return "-"
        return "graph" if capability_for_alchemy_form(form) is WorkerCapability.ALCHEMY_GRAPH else "clip"
