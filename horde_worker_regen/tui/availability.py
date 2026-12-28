"""Host-owned, session-safe timers for local intake pauses."""

from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Literal

from loguru import logger
from pydantic import ConfigDict, Field, model_validator

from horde_worker_regen.app_state import AppStateStore, DevicePausePolicy
from horde_worker_regen.tui.worker_launcher import SupervisorStatus

if TYPE_CHECKING:
    from horde_worker_regen.tui.attach import SupervisorLike


_PROBES = ThreadPoolExecutor(max_workers=1, thread_name_prefix="worker-activity")


class AvailabilityRequest(DevicePausePolicy):
    """Represents one timed pause, recurring window on the host clock, or cancellation."""

    model_config = ConfigDict(extra="forbid", strict=True)
    action: Literal["device", "pause_for", "quiet", "clear", "clear_quiet", "clear_break"]
    minutes: int | None = Field(default=None, ge=1, le=1440)
    start: str | None = Field(default=None, pattern=r"^([01][0-9]|2[0-3]):[0-5][0-9]$")
    end: str | None = Field(default=None, pattern=r"^([01][0-9]|2[0-3]):[0-5][0-9]$")

    @model_validator(mode="after")
    def check_window(self) -> AvailabilityRequest:
        """Reject ambiguous windows before sending anything to the worker."""
        if self.action == "quiet" and (not self.start or not self.end or self.start == self.end):
            raise ValueError("Choose two different times.")
        if self.action == "pause_for" and self.minutes is None:
            raise ValueError("Choose a duration.")
        return self


@dataclass
class Availability:
    """Apply only local pauses, releasing only those sent for this worker session."""

    until: float = 0
    start: str = ""
    end: str = ""
    owned_session: float | None = None

    manual_session: float | None = None
    store: AppStateStore | None = None
    skipped_day: int | None = None
    error: str = ""
    policy: DevicePausePolicy = field(default_factory=DevicePausePolicy)
    _probe: Future[tuple[str, ...]] | None = None
    _sampled_policy: DevicePausePolicy | None = None
    _next_probe: float = 0
    _device_session: float | None = None
    _holds: tuple[str, ...] = ()
    _ignored: set[str] = field(default_factory=set)

    @property
    def device_holds(self) -> tuple[str, ...]:
        """Return current reasons except those explicitly skipped until the condition clears."""
        return tuple(reason for reason in self._holds if reason not in self._ignored)

    def _sample_device(self) -> None:
        """Check only opted-in signals, outside the host or terminal event loop."""
        from horde_worker_regen.tui.device_activity import detect_holds

        if not self.policy.enabled:
            return
        if self._probe is not None:
            if not self._probe.done():
                return
            if self.policy == self._sampled_policy:
                try:
                    self._holds = self._probe.result()
                except Exception:
                    logger.exception("Could not check automatic pause conditions")
                    self._holds = ("Computer activity could not be checked",)
                self._ignored.intersection_update(self._holds)
            self._probe = None
        now = time.monotonic()
        if now < self._next_probe:
            return
        self._sampled_policy = self.policy
        self._next_probe = now + 5
        self._probe = _PROBES.submit(
            detect_holds,
            idle_minutes=self.policy.idle_minutes,
            on_battery=self.policy.on_battery,
            applications=self.policy.applications,
        )

    def _use_policy(self, policy: DevicePausePolicy) -> None:
        self.policy = policy
        self._next_probe = 0
        self._ignored.clear()
        self._holds = ()
        self._sampled_policy = None

    @classmethod
    def load(cls, store: AppStateStore | None) -> Availability:
        """Restore only the recurring preference. Simulations have no durable store."""
        schedule = cls(store=store)
        if not store:
            return schedule
        saved = store.load()
        schedule._use_policy(saved.device_pauses)
        window = saved.quiet_hours
        if window:
            try:
                AvailabilityRequest(action="quiet", start=window[0], end=window[1])
            except ValueError:
                schedule.error = "Saved quiet hours are invalid. Set them again."
                logger.warning(schedule.error)
            else:
                schedule.start, schedule.end = window
        return schedule

    def configure(self, request: AvailabilityRequest, now: float, supervisor: SupervisorLike | None = None) -> None:
        """Edit one window. Only a legacy clear command removes both."""
        self.error = ""
        if request.action == "device":
            from horde_worker_regen.tui.device_activity import supports_idle

            if request.idle_minutes and not supports_idle():
                self.error = "Idle detection is unavailable on the worker computer."
                return
            policy = DevicePausePolicy(
                idle_minutes=request.idle_minutes, on_battery=request.on_battery, applications=request.applications
            )
            if self.store:
                try:
                    self.store.set_device_pauses(policy)
                except OSError:
                    self.error = "Could not save automatic pauses. Your earlier rules still apply."
                    logger.exception(self.error)
                    return
            if policy != self.policy:
                self._use_policy(policy)
            return
        if request.action == "pause_for":
            if supervisor is not None:
                snap = supervisor.latest_snapshot
                if supervisor.status is not SupervisorStatus.RUNNING or not snap:
                    self.error = "Wait for the worker to start before taking a timed break."
                    return
                if self.manual_session == snap.session_start_time or (
                    snap.supervisor_paused and self.owned_session != snap.session_start_time
                ):
                    self.error = "Resume the manual pause before taking a timed break."
                    return
            self.until = now + 60 * (request.minutes or 0)
            return
        if request.action in ("clear_break", "clear"):
            self.until = 0
        if request.action == "clear_break":
            return
        window = (request.start or "", request.end or "") if request.action == "quiet" else None
        if self.store:
            try:
                self.store.set_quiet_hours(window)
            except OSError:
                self.error = "Could not save quiet hours. The previous schedule is still in effect."
                logger.exception(self.error)
                return
        self.error = ""
        self.start, self.end = window or ("", "")
        self.skipped_day = None

    def _quiet_day(self, now: float) -> int | None:
        """Identify an occurrence by the date it started, including across midnight and clock changes."""
        if not self.start:
            return None
        local = datetime.fromtimestamp(now).astimezone()
        clock = local.strftime("%H:%M")
        if self.start < self.end:
            return local.toordinal() if self.start <= clock < self.end else None
        if clock >= self.start:
            return local.toordinal()
        return local.toordinal() - 1 if clock < self.end else None

    def manual(self, now: float, supervisor: SupervisorLike, *, resume: bool) -> None:
        """Give a successful manual command ownership. Resume skips just this quiet period."""
        self.until = 0
        self.owned_session = None
        snap = supervisor.latest_snapshot
        self.manual_session = snap.session_start_time if snap and not resume else None
        self.skipped_day = self._quiet_day(now) if resume else None
        self.error = ""
        self._ignored = set(self._holds) if resume else set()

    def active(self, now: float) -> bool:
        """Return whether either independent window currently calls for a pause."""
        day = self._quiet_day(now)
        return bool(self.device_holds) or now < self.until or (day is not None and day != self.skipped_day)

    def _pause_reason(self, now: float) -> str:
        """Describe active holds on the host clock without promising an unconditional resume."""
        reasons = list(self.device_holds)
        if self.until > now:
            end = time.strftime("%a %H:%M %Z", time.localtime(self.until))
            reasons.append(f"Break ends {end}.")
        day = self._quiet_day(now)
        if day is not None and day != self.skipped_day:
            reasons.append(f"Quiet hours end at {self.end} on the worker.")
        return " ".join(reasons)

    def status(self, now: float) -> dict[str, object]:
        """Return only clock and scheduling details for dashboard clients."""
        from horde_worker_regen.tui.device_activity import supports_idle

        day = self._quiet_day(now)
        return {
            "device": {
                **self.policy.model_dump(mode="json"),
                "supports_idle": supports_idle(),
                "reasons": list(self.device_holds),
            },
            "reason": self._pause_reason(now),
            "independent": True,
            "persistent": self.store is not None,
            "error": self.error,
            "skipped": self.skipped_day is not None and day == self.skipped_day,
            "until": self.until if self.until > now else None,
            "start": self.start,
            "end": self.end,
            "clock": time.strftime("%H:%M %Z", time.localtime(now)),
            "active": self.active(now),
            "owned": self.owned_session is not None,
            "manual": self.manual_session is not None,
        }

    def tick(self, supervisor: SupervisorLike, now: float) -> None:
        """Reconcile both windows without starting a worker or releasing a manual pause."""
        if now >= self.until:
            self.until = 0
        snap = supervisor.latest_snapshot
        if supervisor.status is not SupervisorStatus.RUNNING or not snap or not snap.session_start_time:
            self.owned_session = None
            self.manual_session = None
            self._device_session = None
            self._holds = ()
            return
        if self._device_session != snap.session_start_time:
            self._device_session = snap.session_start_time
            self._use_policy(self.policy)
        if self.policy.enabled:
            self._sample_device()
        if self.owned_session != snap.session_start_time:
            self.owned_session = None
        # A manual command may have been accepted while the last snapshot still said unpaused.
        if self.manual_session == snap.session_start_time:
            return
        self.manual_session = None
        if self.active(now):
            if self.owned_session is None and not snap.supervisor_paused and supervisor.request_pause():
                self.owned_session = snap.session_start_time
        elif self.owned_session is not None and supervisor.request_resume(scheduled=True):
            self.owned_session = None
