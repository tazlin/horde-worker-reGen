"""The native dashboard's pages.

Routes, navigation, page titles, the quick search and the access rules all read this one table, so a
page is added or renamed in one place.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass


class Page(enum.StrEnum):
    """Identifies a native dashboard page. The value is the page's URL segment."""

    HOME = "home"
    ACTIVITY = "activity"
    SETTINGS = "settings"
    HELP = "help"
    SETUP = "setup"
    CONTROL = "control"
    AVAILABILITY = "availability"
    DOWNLOADS = "downloads"
    STATS = "stats"
    GPUS = "gpus"
    LIVE = "live"
    INSIGHTS = "insights"
    LOGS = "logs"
    DIAGNOSTICS = "diagnostics"
    BENCHMARK = "benchmark"
    HISTORY = "history"


class NavSection(enum.StrEnum):
    """Groups pages in the navigation, ordered from everyday use to occasional use."""

    EVERYDAY = "everyday"
    WORKER = "worker"
    ADVANCED = "advanced"
    SUPPORT = "support"
    UNLISTED = "unlisted"
    """Reached from a link on another page and absent from the navigation."""


NAV_SECTION_HEADINGS: dict[NavSection, str] = {
    NavSection.EVERYDAY: "",
    NavSection.WORKER: "Your worker",
    NavSection.ADVANCED: "Advanced tools",
    NavSection.SUPPORT: "",
}
"""Navigation headings in display order. The everyday pages are in the top bar, without a heading."""


@dataclass(frozen=True)
class PageSpec:
    """Represents one page of the browser dashboard and the conditions for opening it."""

    page: Page
    title: str
    """The page heading and browser tab title."""
    nav_label: str
    """The shorter name used in the navigation and the quick search."""
    section: NavSection
    summary: str
    """One plain sentence on what the page is for, shown under its heading and in the quick search."""
    template: str
    needs_files: bool = False
    """Whether the page reads or writes files beside the worker.

    Such a page opens only when the worker host confirms that it uses this dashboard's configuration file.
    A page without the flag works from the worker's live readings and opens on any attached host, including
    a worker configured through environment variables.
    """
    supports_simulation: bool = True
    """Whether the page works with the simulated worker."""
    keywords: str = ""
    """Extra quick-search terms that the title and summary do not contain."""

    @property
    def path(self) -> str:
        """The page's address."""
        if self.page is Page.HOME:
            return "/native"
        if self.page is Page.ACTIVITY:
            return "/native?view=overview"
        return f"/native/{self.page.value}"

    @property
    def has_commands(self) -> bool:
        """Whether the page sends operator commands to ``/native/api/<page>``."""
        return self.page in _COMMAND_PAGES


_COMMAND_PAGES = frozenset({Page.CONTROL, Page.DOWNLOADS, Page.STATS, Page.BENCHMARK})

_SPECS = (
    PageSpec(
        Page.HOME,
        "Home",
        "Home",
        NavSection.EVERYDAY,
        "Whether your worker is running, what it is doing and what it has earned.",
        "home.html",
        keywords="status start stop pause overview",
    ),
    PageSpec(
        Page.ACTIVITY,
        "Activity",
        "Activity",
        NavSection.EVERYDAY,
        "Every request in progress, step by step, with the processes that serve them.",
        "activity.html",
        keywords="jobs queue pipeline progress glance",
    ),
    PageSpec(
        Page.SETTINGS,
        "Settings",
        "Settings",
        NavSection.EVERYDAY,
        "Choose what your worker offers and how much of the worker computer’s capacity to use.",
        "form.html",
        needs_files=True,
        keywords="configuration config models options bridgeData",
    ),
    PageSpec(
        Page.HELP,
        "Help",
        "Help",
        NavSection.SUPPORT,
        "Plain answers to common questions, and how to get support.",
        "help.html",
        keywords="support bundle glossary kudos discord troubleshooting faq",
    ),
    PageSpec(
        Page.SETUP,
        "Set up your worker",
        "Guided setup",
        NavSection.UNLISTED,
        "Choose how your worker helps and connect your AI Horde account.",
        "form.html",
        needs_files=True,
        keywords="wizard first run getting started",
    ),
    PageSpec(
        Page.CONTROL,
        "Worker controls",
        "Controls",
        NavSection.WORKER,
        "Start, pause, restart or stop the worker, and choose whether it starts by itself.",
        "tools/control.html",
        keywords="start stop pause resume restart maintenance reload",
    ),
    PageSpec(
        Page.AVAILABILITY,
        "Schedule",
        "Schedule",
        NavSection.WORKER,
        "Take a timed break, set daily quiet hours, or limit how many image jobs run together.",
        "availability.html",
        keywords="availability quiet hours break pause timer concurrency limit",
    ),
    PageSpec(
        Page.DOWNLOADS,
        "Downloads",
        "Downloads",
        NavSection.WORKER,
        "The model files being downloaded, and controls for download speed.",
        "tools/downloads.html",
        keywords="models files bandwidth rate limit",
    ),
    PageSpec(
        Page.STATS,
        "Statistics",
        "Statistics",
        NavSection.ADVANCED,
        "Requests, kudos and graphics card use over this session, by model.",
        "tools/stats.html",
        keywords="stats trends earnings kudos history sessions",
    ),
    PageSpec(
        Page.GPUS,
        "Graphics cards",
        "Graphics cards",
        NavSection.ADVANCED,
        "Memory and activity on each graphics card.",
        "tools/gpus.html",
        keywords="gpu vram memory cards devices",
    ),
    PageSpec(
        Page.LIVE,
        "Processes",
        "Processes",
        NavSection.ADVANCED,
        "The worker's processes, with each one's activity and memory.",
        "tools/live.html",
        keywords="process lanes ram memory heartbeat",
    ),
    PageSpec(
        Page.INSIGHTS,
        "Insights",
        "Insights",
        NavSection.ADVANCED,
        "Suggestions drawn from what this worker has measured while running.",
        "tools/findings.html",
        needs_files=True,
        keywords="recommendations advice model pool",
    ),
    PageSpec(
        Page.LOGS,
        "Logs",
        "Logs",
        NavSection.ADVANCED,
        "What the worker wrote while running, with secrets removed.",
        "tools/logs.html",
        needs_files=True,
        supports_simulation=False,
        keywords="log errors warnings",
    ),
    PageSpec(
        Page.DIAGNOSTICS,
        "Diagnostics",
        "Diagnostics",
        NavSection.ADVANCED,
        "Problems found in recent worker logs and what to do about each one.",
        "tools/findings.html",
        needs_files=True,
        supports_simulation=False,
        keywords="problems findings troubleshoot",
    ),
    PageSpec(
        Page.BENCHMARK,
        "Benchmark",
        "Benchmark",
        NavSection.ADVANCED,
        "Measure what the worker computer can sustain and apply the settings that passed.",
        "tools/benchmark.html",
        needs_files=True,
        supports_simulation=False,
        keywords="assessment measure performance test",
    ),
    PageSpec(
        Page.HISTORY,
        "Settings history",
        "Settings history",
        NavSection.ADVANCED,
        "Compare earlier settings, restore them, or move a profile between workers.",
        "history.html",
        needs_files=True,
        supports_simulation=False,
        keywords="config history restore compare export import profile",
    ),
)

PAGES: dict[Page, PageSpec] = {spec.page: spec for spec in _SPECS}
"""Every page, in navigation order."""

TOOL_PAGES: tuple[Page, ...] = tuple(spec.page for spec in _SPECS if spec.template.startswith("tools/"))
"""The pages rendered from a projection of the worker's readings or files by ``operations.view``."""


def navigation() -> list[tuple[NavSection, str, list[PageSpec]]]:
    """Return the navigation as ordered sections of pages."""
    return [
        (section, heading, [spec for spec in _SPECS if spec.section is section])
        for section, heading in NAV_SECTION_HEADINGS.items()
    ]
