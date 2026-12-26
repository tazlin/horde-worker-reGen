"""Host-owned, session-safe timers for local intake pauses."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from horde_worker_regen.tui.worker_launcher import SupervisorStatus

if TYPE_CHECKING:
    from horde_worker_regen.tui.worker_launcher import WorkerSupervisor


class AvailabilityRequest(BaseModel):
    """Represents one timed pause, recurring window on the host clock, or cancellation."""

    model_config = ConfigDict(extra="forbid", strict=True)
    action: Literal["pause_for", "quiet", "clear"]
    minutes: int | None = Field(default=None, ge=1, le=1440)
    start: str | None = Field(default=None, pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    end: str | None = Field(default=None, pattern=r"^([01]\d|2[0-3]):[0-5]\d$")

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

    def configure(self, request: AvailabilityRequest, now: float) -> None:
        """Replace the previous window. The next tick reconciles any outstanding pause."""
        self.until = now + 60 * (request.minutes or 0) if request.action == "pause_for" else 0
        self.start = request.start or "" if request.action == "quiet" else ""
        self.end = request.end or "" if request.action == "quiet" else ""

    def active(self, now: float) -> bool:
        """Return whether the timed pause or daily window covers this time. A window may cross midnight."""
        if not self.start:
            return now < self.until
        clock = time.strftime("%H:%M", time.localtime(now))
        if self.start < self.end:
            return self.start <= clock < self.end
        return clock >= self.start or clock < self.end

    def status(self, now: float) -> dict[str, object]:
        """Return only clock and scheduling details for dashboard clients."""
        return {
            "until": self.until if self.until > now else None,
            "start": self.start,
            "end": self.end,
            "clock": time.strftime("%H:%M %Z", time.localtime(now)),
            "active": self.active(now),
            "owned": self.owned_session is not None,
        }

    def tick(self, supervisor: WorkerSupervisor, now: float) -> None:
        """Reconcile a host schedule without starting the worker or releasing a manual pause."""
        if not self.start and not self.until and self.owned_session is None:
            return
        snap = supervisor.latest_snapshot
        if supervisor.status is not SupervisorStatus.RUNNING or not snap or not snap.session_start_time:
            return
        if self.owned_session != snap.session_start_time:
            self.owned_session = None
        if self.active(now):
            if self.owned_session is None and not snap.supervisor_paused and supervisor.request_pause():
                self.owned_session = snap.session_start_time
        else:
            self.until = 0
            if self.owned_session is not None and supervisor.request_resume():
                self.owned_session = None
