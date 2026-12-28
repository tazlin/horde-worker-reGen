"""The virtual-clock world the liveness suites drive the real scheduler over.

A modelled card whose free VRAM is *derived* from what is resident on it, a real
:class:`~horde_worker_regen.process_management.scheduling.inference_scheduler.InferenceScheduler`,
:class:`~horde_worker_regen.process_management.jobs.job_tracker.JobTracker`,
:class:`~horde_worker_regen.process_management.lifecycle.process_map.ProcessMap` and reserve ledger, and a
hand-run set of children advanced one scheduling tick at a time on an injected clock. Everything the
scheduler decides is decided by production code; the world only supplies the physics.

Two fidelities live here, selected by the ``closed_loop`` constructor flag.

The default is the *scheduling* fidelity the bounded-dispatch matrix and the generated chaos suite are
written against: a dispatched job occupies its lane for exactly one tick, weights stay on the card once
committed, and the device-free governor is never sampled (so every card reads HEALTHY). It answers questions
about admission, routing and residency ordering, and it deliberately says nothing about time.

Every world pins the admission margin to the conservative 5% device-noise buffer. Production deliberately
uses a smaller default on platforms with a stable device-wide free reading, but host-platform policy is not
an axis in these scheduler scenarios; leaving it implicit would make the same virtual card have different
physics on Windows and Linux. The platform policy itself is covered by the admission-margin unit tests.

``closed_loop=True`` closes the loop between policy and the card. The parent's device-free governor and the
verified reclaim ladder join the tick, a dispatched job occupies its lane for derived load, sample and decode
phases, sampling charges a transient peak to the card for its window, and the scheduler's retention grants
decide whether a finished job leaves its weights behind. That is the fidelity a free-VRAM crater, a governor
trajectory and a duty figure are representable at, and it is what the incident scenarios in
``test_incident_scenarios.py`` are driven at.

Two tenants of the card are not owned by any job and are opt-in per row: ``held_component_mb`` (weights an
idle lane holds device-warm between jobs, returned only by an unload the parent actuates) and
``child_evicts_granted_resident`` (the child freeing the whole of a lane's committed copy to fund a charge,
leaving the parent's retained-resident record standing over an empty device).

Assertion helpers over a completed run live in ``_world_assertions.py``.
"""

from __future__ import annotations

import asyncio
import math
import multiprocessing
import queue
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from multiprocessing import synchronize
from pathlib import Path
from unittest.mock import Mock

from horde_model_reference.meta_consts import KNOWN_IMAGE_GENERATION_BASELINE
from horde_model_reference.model_reference_records import ImageGenerationModelRecord
from horde_sdk.ai_horde_api import GENERATION_STATE
from horde_sdk.ai_horde_api.apimodels import ImageGenerateJobPopResponse
from hordelib.feature_impact import get_baseline_burden
from hordelib.metrics import JobPhaseMetrics, ModelLoadEvent, SamplingStats

from horde_worker_regen.process_management.config.worker_state import WorkerState
from horde_worker_regen.process_management.gpu.card_runtime import CardRuntime
from horde_worker_regen.process_management.ipc.action_ledger import ActionLedger
from horde_worker_regen.process_management.ipc.message_dispatcher import (
    _MIN_STRUCTURAL_QUEUE_WEDGE_SECONDS,
    MessageDispatcher,
)
from horde_worker_regen.process_management.ipc.messages import (
    HeldComponentSnapshot,
    HordeControlFlag,
    HordeControlMessage,
    HordeHeartbeatType,
    HordeImageResult,
    HordeInferenceControlMessage,
    HordeJobMetricsMessage,
    HordeProcessMemoryMessage,
    HordeProcessState,
    HordeWarmInferenceModelMessage,
    ModelLoadState,
)
from horde_worker_regen.process_management.jobs.job_models import HordeJobInfo
from horde_worker_regen.process_management.jobs.job_popper import (
    JobPopper,
    large_teardown_releases,
    released_teardown_incumbents,
)
from horde_worker_regen.process_management.jobs.job_tracker import JobStage, JobTracker
from horde_worker_regen.process_management.jobs.large_model_pop_governor import (
    LargeModelPopDecision,
    LargeModelPopGovernor,
)
from horde_worker_regen.process_management.lifecycle.horde_process import HordeProcessType
from horde_worker_regen.process_management.lifecycle.process_info import ClearanceBoundaryReport, HordeProcessInfo
from horde_worker_regen.process_management.lifecycle.process_lifecycle import (
    SAFETY_READINESS_LATENCY_FLOOR_SECONDS,
    PauseOwner,
    ProcessLifecycleManager,
    safety_residency_is_fixed,
)
from horde_worker_regen.process_management.lifecycle.process_map import ProcessMap
from horde_worker_regen.process_management.models.component_residency_map import CHECKPOINT_KIND
from horde_worker_regen.process_management.models.horde_model_map import HordeModelMap
from horde_worker_regen.process_management.models.lru_cache import LRUCache
from horde_worker_regen.process_management.models.model_sizing import is_extra_large_model
from horde_worker_regen.process_management.process_manager import (
    HordeWorkerProcessManager,
    _performance_mode_megapixelsteps,
)
from horde_worker_regen.process_management.resources.admission_identity import admission_noise_buffer_mb
from horde_worker_regen.process_management.resources.device_free_governor import DeviceFreeGovernor, GovernorState
from horde_worker_regen.process_management.resources.device_memory_source import (
    DeviceMemoryReading,
    child_reported_reading,
    nvml_reading,
)
from horde_worker_regen.process_management.resources.reclaim_ladder import (
    ReclaimRung,
    ReclaimRungKind,
    VerifiedReclaimLadder,
    build_reclaim_ladder,
)
from horde_worker_regen.process_management.resources.resource_budget import (
    CommittedReserveLedger,
    predict_job_decode_spike_mb,
    predict_job_sampler_only_vram_mb,
    predict_job_sampling_vram_mb,
)
from horde_worker_regen.process_management.resources.run_metrics import (
    DecisionEvent,
    DecisionKind,
    DecisionVerdict,
    FlatScalarMap,
    ResourceStateEvent,
    ResourceStateKind,
)
from horde_worker_regen.process_management.resources.vram_arbiter import MeasuredVramSnapshot
from horde_worker_regen.process_management.resources.vram_footprints import (
    SAFETY_PROCESS_BASELINE,
    FootprintKey,
    FootprintStage,
    LearnedFootprintStore,
    card_total_gb,
    learned_post_process_vram_mb,
)
from horde_worker_regen.process_management.scheduling.admission.pricing import staging_charge_mb
from horde_worker_regen.process_management.scheduling.card_earning import CardEarningAccumulator
from horde_worker_regen.process_management.scheduling.clearance_lease import (
    CLEARANCE_LEASE_ACQUIRE_TIMEOUT_SECONDS,
    ClearanceController,
    ClearanceLeaseProxy,
    ClearanceStageLease,
    GrantState,
)
from horde_worker_regen.process_management.scheduling.governance.whole_card import offer_under_pop_claim
from horde_worker_regen.process_management.scheduling.inference_scheduler import InferenceScheduler
from horde_worker_regen.process_management.scheduling.ledgers.safety_check_window import SafetyCheckWindow
from horde_worker_regen.process_management.scheduling.ledgers.safety_placement import SAFETY_GPU_LOAD_CHARGE_MB
from horde_worker_regen.process_management.scheduling.performance_model import PerformanceModel
from horde_worker_regen.process_management.scheduling.slot_duty import SlotDutyBucket
from horde_worker_regen.process_management.scheduling.workload_flow import (
    POST_PROCESS_RESERVE_FLOW,
    SAFETY_CHECK_FLOW,
)
from horde_worker_regen.process_management.simulation._canned_scenarios import CannedJobSource
from horde_worker_regen.process_management.worker_entry_points import FORCE_LOAD_SKIP_BASELINES
from horde_worker_regen.process_management.workers import post_process_orchestrator
from tests.process_management.conftest import (
    make_mock_bridge_data,
    make_mock_model_reference_record,
    make_mock_process_info,
    make_test_api_sessions,
    make_test_card_runtimes,
    make_test_model_metadata,
    make_test_runtime_config,
    track_popped_job_async,
)
from tests.process_management.liveness._host_ram import HostRamLedger

# --------------------------------------------------------------------------------------------------------
# Hardware and model classes
# --------------------------------------------------------------------------------------------------------

# The first (sole) CUDA context costs the one-time runtime allocation; every additional context costs the
# marginal only. Pinned through config so a row's arithmetic does not depend on a measured host.
_FIRST_CONTEXT_MB = 1354.0
_MARGINAL_CONTEXT_MB = 384.0
"""Matches the seeded marginal the forecast falls back to when no probe measurement exists, so the world's
own accounting and the scheduler's forecast charge sibling contexts identically."""


_AMPLE_RAM_MB = 65_536.0

_SIM_LOAD_PEAK_OVER_SETTLED_MB = 512.0
"""How much private RAM a simulated load touches above what it keeps, reported as the load's peak."""
"""The host RAM reading every row runs against. These rows vary VRAM; a live psutil reading would make a
heavy row's outcome depend on the machine running it."""

_CLOCK_EPSILON = 1e-6
"""Slack on a world-clock comparison, so an instant reached by accumulating tick advances still compares
equal to the same instant computed as a multiple of the tick."""

_TICK_SECONDS = 30.0
"""How much of the world's clock one scheduling tick advances.

The scheduler's governance windows are sized in tens of seconds (a churn governor holds a head off the card
for a four-minute dwell, a residency restore takes a one-minute wedge grace, a drain settles inside twenty
seconds). A tick worth a single second would put every one of those bounds outside any tick budget a row
could state, so the table could only ever assert what happens before them. Advancing the shared clock by a
scheduling interval per tick makes them reachable, which is what lets a row assert that a governed head is
eventually served rather than only that it is currently held."""


@dataclass(frozen=True)
class _CardClass:
    """One device-free profile: total VRAM, from which the world derives free VRAM as tenants come and go."""

    label: str
    total_mb: float


_CARD_8GB = _CardClass("8gb", 8192.0)
_CARD_10GB = _CardClass("10gb", 10240.0)
_CARD_16GB = _CardClass("16gb", 16384.0)
_CARD_24GB = _CardClass("24gb", 24576.0)


@dataclass(frozen=True)
class _ModelClass:
    """One model class: the reference record the scheduler prices from, and the world's residency charge.

    ``weights_mb`` is the world's own bookkeeping figure (what a resident copy costs the card), kept equal to
    hordelib's per-baseline resident weight seed so the scheduler's forecast and the world's free-VRAM
    derivation agree about what residency costs.
    """

    label: str
    name: str
    baseline: KNOWN_IMAGE_GENERATION_BASELINE
    weights_mb: float


# stable_diffusion_1: 1650 MB core weights (an fp16 UNet; 2050 MB with CLIP-L and the VAE). The small class that
# co-resides almost anywhere.
_SD15 = _ModelClass("sd15", "sd15-checkpoint", KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_1, 1650.0)
_WORLD_MAX_BATCH = 20
"""The AI Horde's per-request image ceiling: what a simulated card permits, so batch never gates dispatch."""

_SD15_OTHER = _ModelClass("sd15_b", "sd15-checkpoint-b", KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_1, 1650.0)
# stable_diffusion_xl: 4900 MB core weights (6600 MB with its support components).
_SDXL = _ModelClass("sdxl", "sdxl-checkpoint", KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_xl, 4900.0)
_SDXL_OTHER = _ModelClass("sdxl_b", "sdxl-checkpoint-b", KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_xl, 4900.0)
# flux_1: 11500 MB core weights, and EXTRA_LARGE by tier, so it takes the whole-card residency path.
_FLUX = _ModelClass("flux", "Flux.1-Schnell fp8 (Compact)", KNOWN_IMAGE_GENERATION_BASELINE.flux_1, 11500.0)

_MODEL_CLASSES = (_SD15, _SD15_OTHER, _SDXL, _SDXL_OTHER, _FLUX)
"""The pool of classes every row serves unless it asks for more (``extra_model_classes``)."""

_SD15_C = _ModelClass("sd15_c", "sd15-checkpoint-c", KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_1, 1650.0)
_SD15_D = _ModelClass("sd15_d", "sd15-checkpoint-d", KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_1, 1650.0)
_SD15_E = _ModelClass("sd15_e", "sd15-checkpoint-e", KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_1, 1650.0)
_SD15_F = _ModelClass("sd15_f", "sd15-checkpoint-f", KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_1, 1650.0)

_FILLER_MODEL_CLASSES = (_SD15_C, _SD15_D, _SD15_E, _SD15_F)
"""Interchangeable small classes for a row that needs more distinct models than lanes on one card.

Model->process affinity protects the last copy of every wanted model, so a row about a fully-protected pool
needs one distinct class per lane. They are opt-in per world rather than part of the default pool because
every row's advertised set and every card's served set are built from that pool."""

_SD15_G = _ModelClass("sd15_g", "sd15-checkpoint-g", KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_1, 1650.0)
_SD15_H = _ModelClass("sd15_h", "sd15-checkpoint-h", KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_1, 1650.0)
_SD15_I = _ModelClass("sd15_i", "sd15-checkpoint-i", KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_1, 1650.0)
_SDXL_C = _ModelClass("sdxl_c", "sdxl-checkpoint-c", KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_xl, 4900.0)

_ROTATION_MODEL_CLASSES = (_SD15_G, _SD15_H, _SD15_I, _SDXL_C)
"""Further classes for a row whose rotation is wider than the pool and the fillers together.

A fleet holds a rotation of a dozen or so classes across its cards at any moment, which is more than either
group above supplies, and the second weight class in here keeps such a rotation from being uniform: a card's
residency decisions are only interesting where what it holds costs different amounts."""

_SDXL_D = _ModelClass("sdxl_d", "sdxl-checkpoint-d", KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_xl, 4900.0)
_SDXL_E = _ModelClass("sdxl_e", "sdxl-checkpoint-e", KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_xl, 4900.0)
_SDXL_F = _ModelClass("sdxl_f", "sdxl-checkpoint-f", KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_xl, 4900.0)
_SDXL_G = _ModelClass("sdxl_g", "sdxl-checkpoint-g", KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_xl, 4900.0)

_SAME_BASELINE_MODEL_CLASSES = (_SDXL_D, _SDXL_E, _SDXL_F, _SDXL_G)
"""Further SDXL classes, for a row whose traffic is one baseline across more checkpoints than lanes.

Same weight class throughout, so what separates one job's cost from another's is only whether its checkpoint
is still on a lane, in its pages, or on disk."""

# krea2_turbo: 12600 MB core weights, EXTRA_LARGE by tier, and a static sampling peak above a 16 GB card's
# achievable ceiling, so on that card it is served only by a partial load.
_KREA2 = _ModelClass("krea2", "Krea2-Turbo_fp8", KNOWN_IMAGE_GENERATION_BASELINE.krea2_turbo, 12600.0)

_KNOWN_MODEL_CLASSES = (
    *_MODEL_CLASSES,
    _KREA2,
    *_FILLER_MODEL_CLASSES,
    *_ROTATION_MODEL_CLASSES,
    *_SAME_BASELINE_MODEL_CLASSES,
)
"""Every class the world can resolve weights and timings for, whatever pool a given row serves."""

_SAFETY_PROCESS_ID = 100
_POST_PROCESS_LANE_ID = 200
_UTILITIES_LANE_ID = 300
"""Ids for the service processes, kept well clear of the inference lane ids so pool growth (which allocates
the next free inference id) can never collide with one."""


@dataclass(frozen=True)
class _JobShape:
    """The generation size a row's jobs ask for, which is what scales sampling activation.

    Resolution and batch move the activation working set by several gigabytes while leaving the resident
    weights untouched, so the shape axis is what separates a model's persistent residency cost from its
    transient sampling peak.
    """

    label: str
    width: int
    height: int
    batch: int


_SHAPE_SMALL = _JobShape("small", 512, 512, 1)
_SHAPE_HIRES_BATCH = _JobShape("hires_batch", 1280, 1280, 2)
"""A high-resolution batch: an SDXL sampler's activation-inclusive peak roughly doubles against its ~4.9 GB
of weights, which is the regime where an activation spike can be mistaken for permanent residency."""


_SAME_CLASS_PARTNER: dict[str, _ModelClass] = {
    _SD15.name: _SD15_OTHER,
    _SD15_OTHER.name: _SD15,
    _SDXL.name: _SDXL_OTHER,
    _SDXL_OTHER.name: _SDXL,
    _FLUX.name: _SDXL,
}
"""The second checkpoint an interleaved queue alternates with. Same weight class as the head wherever one
exists, so the interleave axis varies residency rotation without also changing what the card can serve."""


# --------------------------------------------------------------------------------------------------------
# Closed-loop time and memory shape
# --------------------------------------------------------------------------------------------------------

_LOAD_SECONDS_PER_GB = 0.96
"""Seconds a lane spends bringing one gigabyte of checkpoint weights from host RAM onto the card.

Calibrated so an SDXL checkpoint (4900 MB) takes roughly the 4.6 s a host-to-device weight upload costs over
a consumer PCIe link, which is the cost retention exists to remove: it is paid once per job for weights that
were still on the card when the previous job ended."""


def _support_component_mb(model: _ModelClass) -> float:
    """Text-encoder and VAE weights (MB) a monolithic job of ``model`` brings onto the card beside its core.

    Read from hordelib's per-baseline seed, the figure the scheduler's residency verdicts also charge.
    """
    burden = get_baseline_burden(str(model.baseline))
    return float(burden.vram_support_weights_mb) if burden is not None else 0.0


_SAMPLE_SECONDS_PER_STEP_PER_MEGAPIXEL: dict[str, float] = {
    KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_1.value: 0.06,
    KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_xl.value: 0.175,
    KNOWN_IMAGE_GENERATION_BASELINE.flux_1.value: 0.5,
}
"""Seconds per sampling step per megapixel of requested output, per model class.

Sampling cost scales with steps and with the activation area the sampler walks, and it is the only phase the
card is actually earning kudos during, so it is what a duty figure is measured against. The SDXL figure puts
a forty-step megapixel job at seven seconds of sampling."""

_DEFAULT_SAMPLE_SECONDS_PER_STEP_PER_MEGAPIXEL = 0.175
"""Sampling pace for a baseline with no entry above; the mid class, so an unlisted model is not free."""

_STAGED_LANE_ALLOCATED_MB = 1400.0
"""What a lane's allocator holds while its checkpoint sits in host RAM: a CUDA context and a text encoder.
A live child reports this against the checkpoint it names as loaded, which is the reading the resident-footprint
observer must refuse: it is not what the checkpoint costs the card."""

_CHILD_FREE_MARGIN_MB = 1024.0
"""Free VRAM (MB) a child's executor keeps clear of the allocation it is about to make.

Its shortfall arithmetic frees for the requirement plus a margin rather than for the requirement exactly, so a
load that only just fits does not leave the device at zero and the next allocation of any kind does not page.
The margin is therefore also the floor a child that computes its shortfall against device truth leaves
standing, and a card sitting below it is evidence the shortfall was computed against something else."""

_OFFLOAD_SAMPLING_PENALTY = 1.0
"""How much slower sampling runs when the whole of a checkpoint is streamed rather than resident.

Weights left in host RAM are fetched across the bus for every step they are needed on, so a fully streamed
model doubles its sampling window and a partially streamed one pays in proportion. This is the price of the
child relieving a shortfall out of its own footprint, and it is why fitting by offload is a cost rather than a
free win."""

_DECODE_SECONDS_PER_MEGAPIXEL: dict[str, float] = {
    KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_1.value: 1.2,
    KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_xl.value: 2.0,
    KNOWN_IMAGE_GENERATION_BASELINE.flux_1.value: 2.5,
}
"""Seconds of VAE decode per megapixel of output, per model class: the tail a successor arrives during."""

_DEFAULT_DECODE_SECONDS_PER_MEGAPIXEL = 2.0
"""Decode pace for a baseline with no entry above."""


@dataclass
class _PendingPreload:
    """One preload the parent has sent, between the command and the staged weights.

    The two instants are separate because the parent's record and the slot's own state are separate: the send
    is optimistic, so the model map reads as loading while the lane still reports itself idle and empty, and
    only once the child reports does the lane read as busy. A shrink that runs in the first window sees a free
    slot; one that runs in the second sees a busy one.
    """

    model: str
    weights_mb: float
    report_at: float
    """When the child first reports ``PRELOADING_MODEL``, ending the window the slot reads idle in."""
    ready_at: float
    """When the weights are staged and the lane reports ``PRELOADED_MODEL``."""


@dataclass
class _SlotOccupancy:
    """One dispatched job's hold on its lane, in world seconds, and the transient it charges the card.

    A job occupies its lane from dispatch until its decode finishes. The phases are what make the hold
    structured rather than a single opaque interval: the load phase is the cost retention removes, the sample
    phase is the only phase that counts toward duty and the one that charges an activation peak, and the
    decode phase is the tail a same-model successor arrives during while the retainer still holds its weights.
    """

    job_id: str
    lane_id: int
    model: str
    weights_mb: float
    transient_mb: float
    """Activation-only peak (MB) the sampling window adds on top of the weights already charged."""
    sample_from: float
    sample_until: float
    decode_until: float
    transient_charged: bool = False
    decode_spike_mb: float = 0.0
    """VAE decode activation (MB) the decode tail adds beside the weights; zero unless the row models phases."""
    decode_charged_mb: float = 0.0
    """What the child actually committed for the decode spike, held until the job completes."""
    step_seconds: float = 0.0
    """Seconds one sampling step takes, so the lane's step position can be reported as the window advances."""
    total_steps: int = 0
    copy_mb: float = 0.0
    """The job's whole weight copy (MB), its device and host-RAM parts together. Set only under ``partial_loads``."""
    sampled_weight_set_mb: float | None = None
    """The weights the lane held on the card while the job sampled (MB), read once its sampling ends; None before."""


@dataclass
class _StagedPrefetch:
    """A staged lane's read of its checkpoint's reclaimed pages, begun at dispatch and overlapping the wait.

    hordelib starts its prefetch-and-touch as the job starts on the lane, so the read runs while the lane waits
    for clearance and the commit pays only what has not finished. An idle lane's warm is the same read begun
    before dispatch, and the dispatch that stages a job of its model on that lane carries it on.
    """

    model: str
    checkpoint_mb: float
    started_at: float
    read_seconds: float
    """The disk read the checkpoint needed when the prefetch began."""
    staged_at: float | None
    """When a job was staged on the lane; None while an idle lane's warm waits for its dispatch."""


@dataclass(frozen=True)
class _LoadPhase:
    """Represents what a job's device load costs in world seconds, and the disk reads that make it up."""

    load_seconds: float
    """Seconds from the weights' commit to the end of their load, unfinished disk read included."""
    warm_read_seconds: float = 0.0
    staged_read_seconds: float = 0.0
    cleared_read_seconds: float = 0.0


@dataclass(frozen=True)
class _StagedWeights:
    """Represents a job's weights committed at its stage grant, waiting for the sample grant that starts its denoise.

    Under two-phase clearance the child uploads its diffusion weights on the stage permit and blocks on the sample
    permit for its activation. The load runs from the stage grant, so a sample grant that comes after
    ``loaded_until`` starts the denoise at once.
    """

    job_id: str
    model: str
    loaded_now: bool
    """Whether the stage paid a host-to-device load, or found the weights already on the device."""
    load: _LoadPhase
    loaded_until: float
    """The world clock at which the staged load finishes."""


@dataclass
class _SafetyCheck:
    """One modelled safety check, from the tick it started to the tick its verdict landed."""

    job_id: str
    job_info: HordeJobInfo
    started_tick: int
    charge_at_tick: int
    """The tick the check's growth reaches the card, some time after the parent sent it."""
    finish_at_tick: int
    on_cpu: bool
    """Whether the parent sent it to the CPU, where it charges the card nothing."""
    free_before_mb: float | None = None
    """The card's true free memory the instant before the check's growth landed, or None until it has."""
    starved: bool = False
    """Whether a device check's growth landed on a card with less free memory than that, which a live child
    meets as an allocation failure."""
    charged_tick: int | None = None
    finished_tick: int | None = None


@dataclass
class _PostProcessChain:
    """One chain the modelled post-processing lane took, from its dispatch to the release of its card charge.

    A chain's allocations reach the device-free reading some time after it is dispatched, so its charge lands
    on the card a configured number of ticks after the lane takes it. Until then the parent sees the chain only
    through what was booked for it at dispatch.
    """

    job_id: str
    job_info: HordeJobInfo
    dispatched_tick: int
    dispatched_at: float
    """The world clock when the lane took the chain, comparable with a job window's instants."""
    charge_at_tick: int
    charged_tick: int | None = None
    """The tick the chain's peak landed on the card; None while its allocations are still to come."""
    released_tick: int | None = None
    """The tick the chain completed and its charge and reserve came off; None while it runs."""
    lane_absent_ticks: int = 0
    """Ticks the chain held, with no progress, while the post-processing lane was paused or had exited."""


@dataclass
class _JobWindow:
    """One dispatched job's instants on the world clock, kept after the job leaves its lane.

    The occupancy is dropped at completion, so this is what a row reads a handoff gap, a dispatch-to-first-step
    delay or a paid device load back from.
    """

    job_id: str
    lane_id: int
    model: str
    dispatched_at: float
    booked_holding: bool
    """Whether the parent's model map recorded the lane as holding the job's model when it dispatched."""
    cleared_at: float | None = None
    """When the job's window opened: its clearance under the lease, its dispatch otherwise."""
    load_from: float | None = None
    sample_from: float | None = None
    sample_until: float | None = None
    loaded_now: bool = False
    """Whether the job paid a host-to-device load of its weights."""
    load_seconds: float = 0.0
    disk_read_seconds: float = 0.0
    """Seconds spent reading checkpoint pages the host had reclaimed, warm, staged and after clearance together."""
    warm_read_seconds: float = 0.0
    """The part of ``disk_read_seconds`` an idle lane's warm paid before dispatch, outside ``load_seconds``."""
    staged_read_seconds: float = 0.0
    """The part of ``disk_read_seconds`` a staged prefetch paid before clearance, outside ``load_seconds``."""
    cleared_read_seconds: float = 0.0
    """The part of ``disk_read_seconds`` paid after clearance, inside ``load_seconds``."""
    load_charge_mb: float | None = None
    """The weight load the child judged at its load decision; None when the job loaded nothing."""
    load_believed_free_mb: float | None = None
    """The free VRAM the child believed the card had at its load decision."""
    load_card_free_mb: float | None = None
    """The free VRAM the card really had at the child's load decision."""
    load_offloaded_mb: float = 0.0
    """The weights the child left in host RAM at its load decision to relieve a believed shortfall."""
    load_margin_mb: float | None = None
    """The free VRAM the child's load decision kept clear. It is the child's margin, or the grant's activation
    reserve where that is larger and the row models partial loads. None when the job loaded nothing."""
    activation_support_released_mb: float = 0.0
    """The support components (MB) the lane released to fund the job's sampling activation."""
    support_released_before_wait_mb: float = 0.0
    """The encoder (MB) the lane released whole after the job's encode, before its clearance wait."""
    load_moved_mb: float = 0.0
    """The weights (MB) the job's load put on the card under ``partial_loads``, a fresh load's or a return's."""
    load_returned_mb: float = 0.0
    """The part of ``load_moved_mb`` returning weights an earlier job on the lane had left in host RAM."""
    decode_unloads: int = 0
    """How many times the decode tail unloaded part of the lane's own weights to fund its spike."""
    decode_unloaded_mb: float = 0.0
    """The weights (MB) the decode tail moved from the card to the lane's host-RAM remainder."""
    decode_support_released_mb: float = 0.0
    """The support components (MB) the decode tail released once the lane's own weights could not fund its spike."""
    retention_granted: bool | None = None
    """Whether the job ended under a retention grant for its model; None until it completes."""


# --------------------------------------------------------------------------------------------------------
# Per-tick dispatch observation: what the world could see about why nothing was dispatched
# --------------------------------------------------------------------------------------------------------

_CYCLING_LANE_STATES = frozenset(
    {
        HordeProcessState.PROCESS_STARTING,
        HordeProcessState.PROCESS_ENDING,
        HordeProcessState.PROCESS_ENDED,
        HordeProcessState.DOWNLOADING_MODEL,
        HordeProcessState.PRELOADING_MODEL,
    },
)
"""Lane states that mean the pool is mid-transition rather than sitting on its hands.

A lane in one of these is on its way to being able to take work (or on its way out), so a tick where one
stands is a tick the card is legitimately between things rather than idle against work it could seat."""


@dataclass(frozen=True)
class _FittingJob:
    """One pending job the card has the room to seat right now, priced the way admission prices it."""

    job_id: str
    model: str
    priced_mb: float

    def __str__(self) -> str:
        """Name the job, its model and its price, for a failing oracle's message."""
        return f"{self.job_id[:8]} ({self.model}, {self.priced_mb:.0f}MB)"


@dataclass(frozen=True)
class _ProtectedDispatchHold:
    """One dispatch declined on behalf of some other entity, with what the world can see of that entity.

    The hold classes the scheduler discloses are read from its own records (the dispatch decision sink for
    head protection, the stall classifier's bucket for the rest), never re-derived here. What this adds is
    the other half the disclosure does not carry: whether the entity the hold is being kept for is itself
    moving toward being served, and the name of the bounded grace it sits inside when it is not.
    """

    kind: str
    """Which disclosed hold class this is."""
    held_subject: str
    """The ready job whose dispatch was declined."""
    protected: str
    """The job or model the hold is being kept for."""
    progressing: bool
    """Whether the protected entity is itself making progress toward being served."""
    grace: str | None
    """The bounded, disclosed grace the protected entity sits inside, or None when it is inside none."""
    detail: str
    """What the world saw of the protected entity, for a failing oracle's message."""

    def __str__(self) -> str:
        """Name both ends of the hold, for a failing oracle's message."""
        return f"{self.kind}: held {self.held_subject[:8]} for {self.protected} ({self.detail})"


@dataclass(frozen=True)
class _LaneObservation:
    """One inference lane at the close of a tick: the state its child reports, and whether it is sampling."""

    lane_id: int
    state: HordeProcessState
    sampling: bool
    """Whether the lane's job is inside its sampling window, which its reported state alone cannot say."""


@dataclass(frozen=True)
class _TickObservation:
    """What one tick looked like to everything that judges whether the card was earning.

    Recorded at the close of every tick so a verdict over a run can ask about a span of ticks rather than
    about the run's average, which is what lets a hundred seconds of idle be distinguished from a duty figure
    it barely moves.
    """

    tick: int
    now: float
    device_free_mb: float
    jobs_in_progress: int
    fitting_pending: tuple[_FittingJob, ...]
    """Pending jobs the card's free VRAM covers at the price admission would charge them."""
    grace_reasons: tuple[str, ...]
    """Named, bounded reasons the world itself recognises for a tick with no dispatch on it."""
    head_job_id: str | None
    head_model: str | None
    head_stall_bucket: str | None
    """The scheduler's own duty-bucket attribution for the parked head, as its stall classifier named it."""
    head_stall_reason: str | None
    protected_holds: tuple[_ProtectedDispatchHold, ...]
    lane_states: tuple[_LaneObservation, ...]
    """Every inference lane's state, so a row can ask what the other lanes were doing while one sampled."""

    @property
    def idle(self) -> bool:
        """Whether the card held no dispatched work at the close of this tick."""
        return self.jobs_in_progress == 0

    def hold_summary(self) -> str:
        """Every hold reason recorded on this tick, as one line."""
        parts = [f"stall={self.head_stall_bucket}" if self.head_stall_bucket is not None else "stall=none"]
        parts.extend(str(hold) for hold in self.protected_holds)
        if self.grace_reasons:
            parts.append("grace=" + "|".join(self.grace_reasons))
        return "; ".join(parts)


@dataclass(frozen=True)
class _DecisionRecord:
    """One verdict the scheduler recorded through its decision sink, stamped with the tick it landed on."""

    tick: int
    decision_kind: DecisionKind
    subject: str
    verdict: DecisionVerdict
    reason: str
    inputs: dict[str, object]


@dataclass(frozen=True)
class _ResourceStateRecord:
    """One device or hold state transition the scheduler recorded, stamped with the tick it landed on."""

    tick: int
    state_kind: ResourceStateKind
    state: str
    device_index: int | None
    reason: str
    inputs: dict[str, object]


_GOVERNOR_SEVERITY = {
    GovernorState.HEALTHY: 0,
    GovernorState.PRESSURE: 1,
    GovernorState.SATURATED: 2,
}
"""How bad each governor state is, so a pool-wide verdict can name its worst card's state."""

_HEAD_PROTECTION_REASON_MARKER = "held for the head"
"""The arbiter's own words for a non-head request declined so the head keeps the room it needs.

Matched rather than re-derived so the oracle reads the same verdict the dispatch path acted on; the arbiter
composes this text in one place (:meth:`VramArbiter._head_protection_defer`)."""


# --------------------------------------------------------------------------------------------------------
# The world: a scheduler driven over a card whose free VRAM follows from what is resident on it
# --------------------------------------------------------------------------------------------------------


class _LadderActuation:
    """One rung the reclaim ladder actually performed, with the tick and target it acted on."""

    def __init__(self, tick: int, kind: ReclaimRungKind, tenant_label: str, target_process_id: int | None) -> None:
        """Record one performed rung."""
        self.tick = tick
        self.kind = kind
        self.tenant_label = tenant_label
        self.target_process_id = target_process_id

    def __repr__(self) -> str:
        """Describe the actuation for a failing assertion's message."""
        return f"tick {self.tick}: {self.kind.value} on {self.tenant_label}"


class _RecordingActuator:
    """The scheduler as the ladder's actuator, with every performed rung recorded on the world.

    The engine dispatches rungs through :func:`~horde_worker_regen.process_management.resources.reclaim_ladder
    .execute_reclaim_rung`, which reaches the actuator by method name and never reports which rung it ran. A
    thin pass-through is therefore the seam that lets a run assert how far down the ladder the card was taken
    without the world second-guessing the engine's ordering.
    """

    def __init__(self, world: _DispatchWorld) -> None:
        """Wrap ``world``'s scheduler, recording onto the world's actuation series."""
        self._world = world
        self._scheduler = world.scheduler

    def _record(self, kind: ReclaimRungKind, tenant_label: str, target_process_id: int | None, acted: bool) -> bool:
        if acted:
            self._world.ladder_actuations.append(
                _LadderActuation(self._world.tick, kind, tenant_label, target_process_id),
            )
        return acted

    def unload_idle_model(self, process_id: int, device_index: int | None) -> bool:
        """Unload the resident model on ``process_id``, recording the rung when the scheduler acted."""
        acted = self._scheduler.unload_idle_model(process_id, device_index)
        return self._record(ReclaimRungKind.UNLOAD_IDLE_MODEL, f"inference#{process_id}", process_id, acted)

    def release_idle_cache(self, process_id: int) -> bool:
        """Release ``process_id``'s allocator cache, recording the rung when the scheduler acted."""
        acted = self._scheduler.release_idle_cache(process_id)
        return self._record(ReclaimRungKind.RELEASE_IDLE_CACHE, f"process#{process_id}", process_id, acted)

    def pause_post_process_lane(self, device_index: int | None) -> bool:
        """Pause the post-processing lane, recording the rung when the scheduler acted."""
        acted = self._scheduler.pause_post_process_lane(device_index)
        return self._record(ReclaimRungKind.PAUSE_PP_LANE, "post_process_lane", None, acted)

    def pause_vae_lane(self, device_index: int | None) -> bool:
        """Pause the VAE/image lane, recording the rung when the scheduler acted."""
        acted = self._scheduler.pause_vae_lane(device_index)
        return self._record(ReclaimRungKind.PAUSE_VAE_LANE, "vae_lane", None, acted)

    def pause_component_lane(self, device_index: int | None) -> bool:
        """Pause the component/text-encode lane, recording the rung when the scheduler acted."""
        acted = self._scheduler.pause_component_lane(device_index)
        return self._record(ReclaimRungKind.PAUSE_COMPONENT_LANE, "component_lane", None, acted)

    def pause_utilities_lane(self, device_index: int | None) -> bool:
        """Pause the image-utilities lane, recording the rung when the scheduler acted."""
        acted = self._scheduler.pause_utilities_lane(device_index)
        return self._record(ReclaimRungKind.PAUSE_UTILITIES_LANE, "utilities_lane", None, acted)

    def demote_safety_weights(self, device_index: int | None) -> bool:
        """Move safety's weights to host RAM in place, recording the rung when the scheduler acted."""
        acted = self._scheduler.demote_safety_weights(device_index)
        return self._record(ReclaimRungKind.DEMOTE_SAFETY_WEIGHTS, "safety_weights", None, acted)

    def safety_off_gpu(self, device_index: int | None) -> bool:
        """Move safety off the card, recording the rung when the scheduler acted."""
        acted = self._scheduler.safety_off_gpu(device_index)
        return self._record(ReclaimRungKind.SAFETY_OFF_GPU, "safety", None, acted)

    def restore_post_process_lane(self, device_index: int | None) -> bool:
        """Restore the post-processing lane the ladder paused."""
        return self._scheduler.restore_post_process_lane(device_index)

    def restore_vae_lane(self, device_index: int | None) -> bool:
        """Restore the VAE/image lane the ladder paused."""
        return self._scheduler.restore_vae_lane(device_index)

    def restore_component_lane(self, device_index: int | None) -> bool:
        """Restore the component/text-encode lane the ladder paused."""
        return self._scheduler.restore_component_lane(device_index)

    def restore_utilities_lane(self, device_index: int | None) -> bool:
        """Restore the image-utilities lane the ladder paused."""
        return self._scheduler.restore_utilities_lane(device_index)

    def restore_live_contexts(self, device_index: int | None) -> bool:
        """Regrow the inference pool a reclaim reduction shrank."""
        return self._scheduler.restore_live_contexts(device_index)

    def record_calibration_event(self, rung: ReclaimRung, *, promised_mb: float, realized_mb: float) -> None:
        """Fold a verified shortfall back into the worker's calibration."""
        self._scheduler.record_calibration_event(rung, promised_mb=promised_mb, realized_mb=realized_mb)


class _HeldHordeSession:
    """Stands in for the horde client session, holding each pop request until the world releases its response."""

    def __init__(self, world: _DispatchWorld) -> None:
        self._world = world

    async def submit_request(self, request: object, _response_type: object) -> ImageGenerateJobPopResponse:
        """Hand the request to the world and wait for the response resolved by the world after the round trip."""
        return await self._world.hold_pop_request(request)


POP_IN_FLIGHT = "pop_in_flight"
"""What :meth:`_DispatchWorld.pop_cycle` returns while a request waits for its response."""


@dataclass(frozen=True)
class CardSettings:
    """Represents the settings of one card in a multi-card row where they differ from the row's settings.

    A field left at None keeps the row's value, so a card without an entry is configured as the row is.
    """

    lanes: int | None = None
    """The number of inference lanes on the card. If one card sets this, every card must set it."""
    queue_size: int | None = None
    max_threads: int | None = None
    served_models: frozenset[str] | None = None
    """The card's served models, which are its ``models_to_load`` less its ``models_to_skip``."""
    max_power: int | None = None
    high_performance_mode: bool | None = None
    moderate_performance_mode: bool | None = None


class _DispatchWorld:
    """Drives a real scheduler over a modelled card, advancing children by hand one tick at a time.

    The card's free VRAM is derived, never dictated: it is the total less every live context and every
    checkpoint committed to VRAM. A dispatch therefore costs the card exactly what its model weighs and an
    unload gives it back, so the reclaim actuations the scheduler orders have a real effect on the next
    tick's admission arithmetic. A staged load costs nothing until the dispatch that commits it, which is the
    gap the admitted-but-unmaterialised planned overlay covers.
    """

    def __init__(
        self,
        *,
        card: _CardClass,
        lane_count: int,
        max_threads: int,
        queue_depth: int,
        whole_card_enabled: bool = True,
        enable_vram_budget: bool = True,
        high_performance_mode: bool = False,
        moderate_performance_mode: bool = False,
        unload_models_from_vram_often: bool = False,
        cooldown_seconds: int = 0,
        max_hold_seconds: int = 180,
        tick_seconds: float = _TICK_SECONDS,
        service_contexts: bool = False,
        disaggregated: bool = False,
        closed_loop: bool = False,
        clearance_lease: bool = False,
        two_phase: bool = False,
        staged_lane_prefetch: bool = False,
        idle_lane_warm: bool = False,
        unretained_components_pinned: bool = False,
        tail_overlap: bool = False,
        gpu_sampling_lease_slots: int | None = None,
        performance_model: bool = False,
        card_earning: CardEarningAccumulator | None = None,
        legacy_comfy_vram_unload: bool = False,
        child_free_view_lie_mb: float = 0.0,
        parent_device_reading: bool = True,
        child_report_platform: str | None = "linux",
        pricing_platform: str = "win32",
        footprint_undershoot: float = 1.0,
        child_reports_card_sized_peaks: bool = False,
        phase_resident_components: bool = False,
        learned_footprints: bool = False,
        safety_off_gpu_allowed: bool = False,
        safety_readiness_seconds: float = 0.0,
        safety_load_transient_mb: float = 0.0,
        unload_release_delay_seconds: float = 0.0,
        child_evicts_granted_resident: bool = False,
        job_end_vram_unload_cards: frozenset[int] = frozenset(),
        child_unload_leaks_mb: float = 0.0,
        preload_report_latency_seconds: float = 0.0,
        preload_latency_seconds: float = 0.0,
        disaggregated_encode_seconds: float = 0.0,
        card_max_pixels: dict[int, int] | None = None,
        card_total_mb: Mapping[int, float] | None = None,
        card_settings: Mapping[int, CardSettings] | None = None,
        safety_card_index: int = 0,
        post_process_card_index: int = 0,
        post_processing_chain_ticks: int = 0,
        post_process_chain_peak_mb: float | None = None,
        post_process_chain_estimate_mb: float | None = None,
        post_process_chain_allocation_lag_ticks: int = 0,
        post_process_chain_hold_ticks: int = 1,
        post_process_chain_measured_admission: bool = False,
        preload_ends_dispatch: bool = False,
        extra_model_classes: tuple[_ModelClass, ...] = (),
        host_ram: HostRamLedger | None = None,
        ram_reserve_mb: float = 8192.0,
        ram_pause_percent: float = 90.0,
        ram_report_interval_seconds: float = 0.0,
        staged_encode_mb_by_model: Mapping[str, float] | None = None,
        service_lane_exit_seconds: float | None = None,
        foreign_vram_mb_by_tick: Mapping[int, float] | None = None,
        foreign_vram_mb_by_card: Mapping[int, Mapping[int, float]] | None = None,
        safety_check_growth_mb: float | None = None,
        safety_check_ticks: int = 1,
        safety_check_allocation_lag_ticks: int = 1,
        safety_cpu_check_ticks: int = 3,
        true_footprint_mb: Callable[[ImageGenerateJobPopResponse], tuple[float, float]] | None = None,
        sample_seconds_by_job: Mapping[str, float] | None = None,
        decode_seconds_by_job: Mapping[str, float] | None = None,
        footprint_store: LearnedFootprintStore | None = None,
        partial_loads: bool = False,
        text_encoder_released_before_wait: bool | None = None,
        lane_start_seconds: float = 0.0,
        lane_reports_carry_context: bool = False,
        admission_noise_mb: float | None = None,
        load_seconds_per_gb: float = _LOAD_SECONDS_PER_GB,
        large_model_switch_min_seconds: float = 0.0,
        large_model_reentry_cooldown_seconds: float = 0.0,
        low_earning_return_seconds: float | None = None,
    ) -> None:
        """Build the process pool, the model map, and the scheduler for one row.

        Args:
            host_ram: Opt-in conserved host RAM, including private pages and reclaimable checkpoint cache. With
                it, a device load of a RAM-held checkpoint also reads back whatever pages the host reclaimed and
                a monolithic job's load includes its text encoder and VAE, so a lane that idled under host
                pressure pays for its cold pages where the parent still books the model as held.
            ram_reserve_mb: Single additive host headroom reserve.
            ram_pause_percent: Hard danger-floor percentage for host-RAM rows.
            ram_report_interval_seconds: How stale children's per-process RAM readings may be. Zero
                publishes every tick. The parent's host-available reading is always live, as psutil is.
            card: The device-free profile the row runs on.
            lane_count: How many inference lanes the pool holds.
            max_threads: The concurrent-sampling cap (the ``max_threads`` config axis).
            queue_depth: The configured queue size, so an at-depth row can express a full queue.
            whole_card_enabled: Whether preventative whole-card exclusive residency is on.
            enable_vram_budget: Whether measured VRAM admission and its recovery actions are enabled.
            high_performance_mode: Whether the high-throughput overlap posture is enabled.
            moderate_performance_mode: Whether the moderate-throughput overlap posture is enabled.
            unload_models_from_vram_often: Whether idle model residency is released eagerly.
            cooldown_seconds: How long a drained residency is retained for a follow-on heavy job. Raised by
                the rows that need the residency to still be standing when they make their assertion.
            max_hold_seconds: The operator ceiling on one residency episode, which is also what bounds its
                claim over the offer.
            tick_seconds: How much of the world's clock one tick advances. The default reaches the governance
                windows these rows turn on; a caller whose scenarios turn on the scheduler's short budgets
                (the affinity line-skip window has a fifteen-second floor) passes a shorter tick, so those
                budgets are sampled several times rather than stepped over in one advance.
            service_contexts: Whether the safety process sits on the card and the post-processing lane holds
                a context. Both are device commitments that stopping idle *inference* siblings cannot
                reclaim, so they are what a card's structural floor is squeezed by without any inference
                context being the cause.
            service_lane_exit_seconds: How long a paused service lane's process takes to exit, in world time.
                None keeps the post-processing lane an unpausable tenant and returns safety's charge the moment
                it is paused, the shape every row about the governor ladder was written against. Set, with
                ``service_contexts``, an image-utilities lane joins the service processes, the post-processing
                and utilities lanes can be paused, and safety reports its whole footprint as its reservation.
                A paused lane's process keeps its context on the card until this long has passed, and then
                leaves the process map (safety is replaced under a new launch), as the lane's replacement state
                machine ends it.
            foreign_vram_mb_by_tick: Device memory on the row's first card that no lane holds, set to the value
                scripted for a tick from that tick on. It stands for a residue the parent cannot attribute, or for
                another program.
                It is in the device-free reading and in no lane's report. None keeps the card the lanes' alone.
            foreign_vram_mb_by_card: The same script for any card, keyed by device index and then by tick, so a
                multi-card row can put foreign memory on a card other than the first. A card it does not list
                holds no foreign memory, unless it is the first card and ``foreign_vram_mb_by_tick`` scripts it.
                Scripting the first card in both is an error.
            disaggregated: Whether the row's jobs are disaggregation-class, so a sampler is priced for the
                UNet it holds alone rather than for a whole job.
            closed_loop: Whether to close the loop between policy and the card: the device-free governor and
                the verified reclaim ladder join the tick, dispatched jobs occupy their lane for derived
                load/sample/decode phases charging a sampling transient, and the scheduler's retention grants
                decide whether a finished job leaves its weights on the device. Off, a dispatch occupies its
                lane for one tick and weights stay put, which is the fidelity the admission-ordering suites
                state their tick bounds against.
            clearance_lease: Whether the per-process GPU denoise clearance lease governs sampling. Under it a
                dispatch only *stages* a job: the lane goes to ``INFERENCE_PRIMED`` carrying its encode working
                set alone, and the diffusion weights land on the card at clearance. The lane goes on reading
                ``INFERENCE_PRIMED`` through that load and reports ``INFERENCE_STARTING`` at its first step,
                as a production child does. Each tick builds the scheduler's own clearance snapshot and steps a real
                :class:`ClearanceController` over it, so the admission that decides the VRAM moment is
                production's. A lane the controller holds for the whole lease-acquire timeout samples anyway
                (liveness over pricing) and the world records the degradation. Off, dispatch is the VRAM
                moment, which is what every row that does not vary this runs against.
            two_phase: Whether the lease grants a job in two permits, as the spawn site builds a lane's proxy under
                ``gpu_sampling_lease_two_phase``. Each lane's proxy has a stage permit, and each controller
                step is given the scheduler's stage admission, so the head waiter of a card whose sampler is
                running may upload its weights alone while that sampler runs. The weights land at the stage grant
                and load while the lane reads ``INFERENCE_PRIMED``; the activation and the sampling window start
                at the sample grant. A lane cleared by one grant takes both permits at once and runs as it does
                without this. Needs the lease; off, no proxy has a stage permit.
            staged_lane_prefetch: Whether a lane staged under the lease reads its checkpoint's reclaimed pages
                while it waits for clearance, as hordelib's prefetch-and-touch does from the moment the job
                starts on the lane, and keeps them resident each staged tick. The commit then pays only the
                unfinished part of the read, plus anything evicted during the wait. Needs ``host_ram`` and the
                lease; off, the whole read is paid after clearance.
            idle_lane_warm: Whether a lane honours the parent's warm message: an idle lane holding the named
                model in RAM reads its checkpoint's reclaimed pages back and keeps them resident while it idles.
                A dispatch of that model to the lane retains the reading, so clearance pays only what the warm
                has not finished. Needs ``host_ram`` and the lease; off, the lane ignores the message and reads
                nothing before its job is staged.
            unretained_components_pinned: Whether a lane's unretained components survive its allocator-cache
                release, as they do when live references still pin them in the child. The lane keeps reporting
                them, so the release returns nothing. Off, the release returns them.
            tail_overlap: Whether each card's clearance controller may clear the next lane inside the outgoing
                sample's tail, as production does by default. With it, each sampling lane reports its step
                position through the parent's heartbeat path every tick, and each finished job that paid a device
                load reports that load's seconds as a ``ram_to_vram`` phase through the parent's job-metrics path,
                which are the two quantities the controller sizes the handoff window from. Off, the controller
                clears only into a free slot and nothing reports progress, which is what every row that does not
                vary this runs against.
            gpu_sampling_lease_slots: The clearance controller's steady-state grant cap, the
                ``gpu_sampling_lease_slots`` config axis. None takes ``max_threads``, which is what every row that
                does not vary this runs against.
            performance_model: Whether the scheduler has an in-memory, unseeded :class:`PerformanceModel`, fed as
                the manager feeds it: each finished closed-loop job's sampling rate as job metrics, and each
                finalized job through the tracker's finalize observer. With it the scheduler stamps a dispatched
                slot's expected sampling seconds once a signature has enough samples; off, that figure is None.
            card_earning: A card earning accumulator the scheduler reads and feeds, as the manager's. A row seeds
                it with figures so a pop claim's earning verdict is measured. The world does not credit kudos to
                it. None, the default, gives the scheduler none, so every verdict is unmeasured and every claim
                stands.
            legacy_comfy_vram_unload: Whether the escape hatch that restores the old flag-based child regime
                is configured. Under it the child's executor returns the card at the end of every prompt below
                anything a grant can suppress, so a closed-loop run evicts on every completion whatever the
                dispatch asked for.
            child_free_view_lie_mb: How much more free VRAM a child believes it has than the card really has.
                A child sees only its own allocations and, under WDDM, memory the driver has not returned still
                reads as free, so its view runs ahead of the device. The gap is what makes the child's own
                shortfall freeing under-free. Zero is a truthful child.
            parent_device_reading: Whether the parent has a device-level reading of each card, as NVML gives an
                NVIDIA card. Off, the governor, the arbiter snapshot and the scheduler's measured reading are
                fed what the lanes report, through the production reading for such a card.
            child_report_platform: The platform whose view the lanes' reports carry when the parent has no
                device reading. ``"linux"`` reports the whole device. ``"win32"`` reports a view that runs
                ``child_free_view_lie_mb`` ahead of the card, and the reading is bounded by the committed
                ledger. None gives the parent no reading at all.
            pricing_platform: The ``sys.platform`` token the scheduler shapes its prices for: the admission
                margin's fraction and ComfyUI's inference reserve both differ on Windows. Pinned to the WDDM
                shape, which every golden and row is sized against, so they read the same on any host; a
                replay of a session recorded elsewhere passes that host's token beside ``admission_noise_mb``.
            footprint_undershoot: Multiplier from what the scheduler's static fit predicts a job costs the card
                to what it actually costs. Above one, admission passes on a figure the load then exceeds, which
                is the regime where the parent's own defenses have already been satisfied and only the child's
                freeing stands between the load and the card.
            child_reports_card_sized_peaks: Whether a sampling child reports its allocator high-water as the
                whole card. A process that overflowed on WDDM, or that cached other checkpoints beside the
                job, reports exactly that against the job it is running; the parent must not learn it as the
                job's cost. Off, a child reports the charge the world actually put on the card.
            phase_resident_components: Whether a monolithic job holds its components only while their phase is
                live, as ComfyUI loads them: the UNet and its activation while it samples (the sampler-only
                figure), then the VAE's decode spike over the decode tail beside the UNet weights. Off, a job
                holds its whole-job sampling peak until sampling ends and nothing extra while it decodes. The
                text-encoder phase is not modelled: it runs before the UNet loads, and its weights are the
                smallest of the three phases for every class the world serves. Opt-in because it lowers what
                every monolithic job costs the card while it samples, which would move every row priced
                against the whole-job figure.
            learned_footprints: Whether the children's per-tick memory reports reach the parent's learned
                footprint store through the production dispatcher, so the scheduler prices later jobs from what
                the children reported. Each finished job's resident weights reach the dispatcher as its job
                metrics carry them, so a job that sampled with its weights whole also teaches the activation its
                class's clearance reserve is priced from. Opt-in per row like the lease: a row about over-commit
                under a fixed misprice must keep its misprice, and a parent that learns the children's true peaks stops
                over-committing within a few jobs.
            safety_off_gpu_allowed: Whether the operator permits safety to be moved off the card to reclaim it.
                Off, the ladder has no safety rung at all, so a run says nothing about what reaching one costs;
                on, the safety pause and its restore are modelled as the process cycle they are.
            safety_readiness_seconds: How long a safety placement flip takes to reach readiness in world time.
                A flip ends the safety process and brings a replacement up, so the card is mid-rebuild for that
                whole window and the lifecycle reports a placement transition pending throughout it. Zero
                collapses the flip to an instant, which no worker's safety process ever does, and leaves the
                placement policy free to decide its next flip on the cycle after the last one.
            safety_check_growth_mb: How much more than its at-rest footprint the safety process holds on the
                card for the length of a check. None keeps the hand-driven safety stage, which passes every
                finished job on the tick it arrives and charges nothing. Set, one check runs at a time for
                ``safety_check_ticks``, the parent's ``InferenceScheduler.safety_check_window`` is asked before
                each, safety reports its at-rest weights as its reservation, and the footprint store is told
                the check's peak. A device check that starts with less free memory than it grows by is
                recorded as starved in ``safety_checks``. Needs ``service_contexts``.
            safety_check_ticks: How long a modelled device check holds its growth.
            safety_check_allocation_lag_ticks: How long after the parent sends a check its growth reaches the
                card. A child allocates after it has read the message, so an admission priced in the same
                control-loop pass as the send reads a card that does not show the check yet.
            safety_cpu_check_ticks: How long a modelled check sent to the CPU takes.
            safety_load_transient_mb: How much more than its at-rest footprint safety charges the card while a
                restore is materialising. The classifier weights are read and copied before the process settles,
                so the peak a restore imposes is above the figure a fit priced, and a restore onto a card with
                barely enough room re-trips the pressure it just left. Zero prices the load at its at-rest
                footprint.
            unload_release_delay_seconds: How long after the parent sends an unload the card actually gets the
                memory back. An unload is an IPC the child services between its own allocations and the driver
                then returns the block, so a multi-gigabyte release lands seconds after the command; at zero the
                release is instantaneous, which no worker's card ever is.
            child_evicts_granted_resident: Whether the child's executor may free the whole of a lane's
                committed weights, retention grant included, when its own shortfall arithmetic runs out of
                anything else to give. ComfyUI frees memory on the device to fund an allocation and its
                requirement is unbounded, so the grant suppresses only the worker's own end-of-job evictor and
                never ComfyUI's; the parent's record of what the slot holds is a prediction made at dispatch
                and nothing in the parent can measure the difference. Off, every lane's device copy survives
                exactly as the record says.
            job_end_vram_unload_cards: Device indices whose inference lanes return the model's weights to host
                RAM at the end of every job, with or without a retention grant. The card then holds only the
                lane's context between jobs, and the next job of the model pays the whole load at the dispatch
                gate. The child reports the model out of VRAM and production clears the slot's retained-resident
                record, so the parent does not price a copy that is not on the card. Without it a whole-card
                residency's lane keeps the model in VRAM between jobs, because production grants retention to
                jobs of a held residency's model while the static fit passes. The default is an empty set, which
                leaves every card to the retention grant.
            child_unload_leaks_mb: How much of a lane's committed weights an unload leaves on the card. A full
                free is a request the child's backend answers by dropping what it can, and a model a live
                reference still pins is skipped: the command returns, the card keeps the weights, and the lane
                goes on reporting them as used. Zero is a backend that gives everything back, which is what
                every unload elsewhere in this world does.
            preload_report_latency_seconds: How long a lane goes on reporting itself idle and empty after the
                parent has sent it a preload. The send is optimistic: the parent's model map records the load
                immediately, while the slot itself does not move until the child wakes and reports
                ``PRELOADING_MODEL``. In that window the slot carries no model name and reads as idle, which
                is the window a shrink can take a slot the parent has already committed to. Zero collapses it,
                so the lane reports the load on the same tick the command was sent.
            preload_latency_seconds: How long a lane stays in ``PRELOADING_MODEL`` before its weights are
                staged. Zero materialises the load on the tick after the report, so a load is never observable
                mid-flight by a governance pass; a value of at least one tick puts the loading state inside a
                pass's view.
            disaggregated_encode_seconds: How long a disaggregation-class sampler waits for the encode lane
                after it is dispatched. The sampler is pinned and owns the job from dispatch, but its child
                reports nothing until the sample stage runs, so through this window the slot reads
                ``WAITING_FOR_JOB`` while owning a dispatched job. Zero samples immediately, which is the
                monolithic shape and what the rows that do not vary this run against.
            card_max_pixels: Per-card ``max_pixels`` for a multi-card pool, keyed by device index. The lanes
                are pinned round-robin over those indices and the scheduler is handed a per-card runtime whose
                effective config differs only in this ceiling, so a job's resolution alone decides which cards
                may serve it. Each index also gets its own entry in the VRAM ledger, so the cards are
                independent memory domains: every card includes its own total, its own committed tenants and its
                own measured free reading. None keeps the single card every other row runs on, where routing is
                a strict no-op and the ledger holds one entry.
            card_total_mb: Per-card device totals for a multi-card pool of mixed sizes, keyed by device index. A
                card listed here carries that total in the ledger, the runtime and the admission margin, which
                production sizes per card from the card's total. A card left out keeps the total of ``card``.
                The keys must be cards that ``card_max_pixels`` lists.
            card_settings: Per-card settings for a multi-card pool whose cards are configured differently, keyed
                by device index: lane count, queue size, threads, served models, ``max_power`` and performance
                mode. Each lands on that card's runtime config, which is read by eligibility, the offer and the
                intake budgets. A card left out, and any field left at None, keeps the row's value. The keys must
                be cards that ``card_max_pixels`` lists.
            safety_card_index: The card the on-GPU safety process is pinned to, which is the card its charge
                lands on and the card its placement policy reasons about. The lowest index is the historical
                fixed pin and what every single-card row runs on.
            post_process_card_index: The card the dedicated post-processing lane is pinned to. The lane is one
                card's tenant, so which card it sits on is what decides whose loads and dispatches a waiting
                chain competes with. The lowest index is the single-card shape.
            post_processing_chain_ticks: How many ticks a finished job's post-processing chain waits in the
                pending queue before the hand-driven lane takes it. Zero drains every chain on the tick it
                arrives, which is what a row not about the lane's queue wants; a positive value is a lane with
                a real backlog, which is the only state in which a pending chain is owed a drain window.
            post_process_chain_peak_mb: The VRAM (MB) a chain on the post-processing lane allocates. None keeps the
                lane hand-driven and free of any charge, the shape every row not about the lane's memory runs
                against. Set, it needs ``service_contexts`` because the lane is a service process. The lane takes
                one chain at a time, holds any chain production's sampling co-residency check defers, books it
                through production's ``book_post_process_chain``, charges this peak to its card after the
                allocation lag, and releases charge and reserve after the hold. The measured arbiter admission is
                modelled only with ``post_process_chain_measured_admission``.
            post_process_chain_estimate_mb: The static estimate (MB) the parent books a chain from, priced through
                production's ``learned_post_process_vram_mb`` against the learned store, while the card is charged
                ``post_process_chain_peak_mb``. With ``learned_footprints`` the lane reports its reservation and
                peak and the dispatcher learns each finished chain. None books the chain at its true peak.
            post_process_chain_allocation_lag_ticks: Ticks between the lane taking a chain and the chain's peak
                landing on the card, the delay before a real chain's allocations reach the device-free reading.
            post_process_chain_hold_ticks: Ticks the chain's peak stays on the card once it has landed.
            post_process_chain_measured_admission: Whether a modelled chain also passes production's measured
                arbiter admission before the lane takes it. A real ``PostProcessOrchestrator`` prices the chain
                against this tick's frozen measurement and, on a refusal, records the deferral and runs the
                verdict's reclaim plan through the scheduler one verified rung at a time, as the running worker
                does. Off, a chain is held only by the sampling co-residency check.
            preload_ends_dispatch: Whether a sent preload ends the tick before any dispatch is attempted. The
                cycle shape a worker had before preload and dispatch were separated; kept as an opt-in so a
                row can state what it costs, and off everywhere else because it is not what the control loop
                does.
            extra_model_classes: Classes this row serves beyond the default pool, so a row needing more
                distinct models than the pool holds can have them without widening every other row's
                advertised and served sets. Empty is the pool every other row runs on. A served class is
                charged its own ``weights_mb`` whether or not the module lists it among the known classes.
            staged_encode_mb_by_model: The encode working set (MB) a staged job of each named model holds on
                the card under the lease. A model it does not name holds the staging charge, so the charge and the
                encode agree and nothing a staged job holds is ever priced twice. A smaller figure is a real
                encode that leaves part of its staging charge describing nothing on the card.
            true_footprint_mb: What a job really costs the card, as (resident weights MB, sampling transient MB
                beyond the weights). Set, a job's weight load and its activation are charged from it instead
                of the class's ``weights_mb`` and the static predictors, so a row can run a workload whose
                footprints were measured rather than forecast. ``footprint_undershoot`` still scales both, so a
                row can state a misprice over true figures. Under ``phase_resident_components`` the decode
                spike stays the predictor's. None prices every job from its class and the predictors.
            sample_seconds_by_job: Sampling seconds per job id, used in place of the per-baseline rate for the
                jobs it names. The offload penalty still applies on top.
            decode_seconds_by_job: Decode seconds per job id, used in place of the per-baseline rate for the
                jobs it names.
            footprint_store: The parent's learned-footprint store at startup, so a row can begin from a prior
                such as a worker's persisted file. With ``learned_footprints`` the children keep feeding it,
                and a store built with a path writes back to that path as it learns. None starts empty.
            partial_loads: Whether a lane's partial load outlives its job, as ComfyUI's loaded-model state does.
                With it, the weights a lane left in host RAM stay there across same-model jobs, and the next load
                of that model returns them through the child's shortfall arithmetic. Any load pays load time
                only for the bytes it puts on the card. A decode tail funds its spike from the lane's own
                diffusion weights before anything else, as ComfyUI's free-memory pass does inside one process,
                and the job's window counts each such unload. A model on the worker's force-load skip list
                loads into believed free less the child margin and frees nothing else its process holds. Under
                ``phase_resident_components`` a monolithic job's text encoder and VAE are a tenant of its lane
                from its commit, in the lane's reservation, kept while retention keeps the model and released
                with it. With ``child_evicts_granted_resident`` the decode still takes its own weights first, so
                a decode tail never frees the whole granted copy. Needs ``closed_loop``. Off, every job forgets
                its offload at its end. A sampling activation the believed free does not cover is funded from the
                lane's support components before its own weights, as ComfyUI's sampling load frees the process's
                other models before it sizes the diffusion model's partial load, and a decode spike its own
                weights cannot fund takes the support components next. Under the clearance lease a weight load
                keeps clear the activation reserve the grant carried where that exceeds the child's margin, as
                hordelib raises ComfyUI's partial sizing to it.
            text_encoder_released_before_wait: Whether a staged lane's text encoder leaves the card whole after
                its encode and before its clearance wait, as hordelib's sampling lease hook releases it to its CPU
                origins. The lane then holds neither its encode working set nor a support tenant through the wait,
                and its commit charges no support tenant, since the VAE loads with the decode, whose spike the
                world charges. Needs the clearance lease, ``partial_loads`` and ``phase_resident_components``. None,
                the default, turns it on wherever those three are on, as every hordelib that holds a sampling lease
                releases the encoder. False states an older child: the encode working set is held through the wait
                and the support tenant lands at the commit.
            lane_start_seconds: How long a lane the pool regrows spends in ``PROCESS_STARTING`` before it waits for
                jobs. Its CUDA context is not on the card until the start completes, so the card is charged for
                it only then. Zero adds the lane waiting for jobs with its context charged at once.
            lane_reports_carry_context: Whether each process's reservation includes its share of the card's
                context charge, as a live NVML per-process figure does. The parent adds one resolved context
                constant per reporting process, while the world charges a card 1354 MB for its first context, 384
                MB for each further one and safety's whole-process figure. So each process reports its own
                context less that constant: 384 MB for an inference lane, the post-processing lane or the
                utilities lane, and safety's weights, any restore transient and any check growth for safety. The
                lowest-id inference lane on the card, or the lowest-id process where the card has none, also
                includes the rest of the card's charge, which is the first-context premium of 970 MB plus the
                context of any process the parent's ledger no longer counts. That lane carries it because the
                world charges the premium once per card for its inference pool. The sum then equals the
                card's context charge less the constant per counted process, and the parent's instantaneous
                foreign reading on each card equals that card's scripted foreign figure. A counted process
                with no context on the card (safety paused but not yet exited) reports zero, so the constant
                it is charged reads as foreign. Off, a process reports its tenants alone, and the parent's
                foreign reading runs above the scripted figure by the gap between the two context accounts.
            load_seconds_per_gb: Seconds a lane spends moving one gigabyte of weights from host RAM onto the
                card, so a row calibrated against a measured session can state its host's transfer rate. The
                default is the consumer PCIe figure every other row is written against.
            admission_noise_mb: The admission margin every pricing frame subtracts from device-free room, in
                place of the conservative WDDM buffer the world pins by default. A replay of a session recorded
                on a platform with a device-wide free reading passes that platform's figure
                (``admission_margin_mb(total, platform="linux")``), since the margin sits inside every hold the
                replay is compared against. None keeps the pinned buffer.
            large_model_switch_min_seconds: The popper's switch throttle (``large_model_switch_min_seconds``).
                Above zero, :meth:`advertised_models` runs a real :class:`LargeModelPopGovernor` on the world clock
                ahead of the whole-card claim, as the popper orders its stages, so a different very-large model
                leaves the offer while one is loaded or queued. Zero, with the re-entry cooldown also zero, skips
                the governor as the popper does.
            large_model_reentry_cooldown_seconds: The popper's re-entry cooldown, already resolved (production's
                ``-1`` inherits ``whole_card_residency_cooldown_seconds``, and a row states the figure it resolves
                to).
                Above zero, every very-large model leaves the offer for this long once the residency is up and no
                very-large model is loaded or queued.
            low_earning_return_seconds: The popper's ``whole_card_low_earning_return_seconds``. When set,
                :meth:`advertised_models` paces a model whose pop claim the scheduler withholds through the same
                governor, ahead of the switch throttle and the re-entry cooldown as the popper orders them. A row
                reports an empty answer from the horde with :meth:`report_pop_answered_empty`. None, the default,
                leaves pacing out, so every row written before it reads as it did.
        """
        self.card = card
        self.tick_seconds = tick_seconds
        self.safety_readiness_seconds = safety_readiness_seconds
        self.safety_load_transient_mb = safety_load_transient_mb
        if safety_check_growth_mb is not None and not service_contexts:
            raise ValueError("a modelled safety check needs the safety process on the card (service_contexts)")
        self.safety_check_growth_mb = safety_check_growth_mb
        self.safety_check_ticks = safety_check_ticks
        self.safety_check_allocation_lag_ticks = safety_check_allocation_lag_ticks
        self.safety_cpu_check_ticks = safety_cpu_check_ticks
        self.safety_checks: list[_SafetyCheck] = []
        """Every modelled safety check, in the order it started, kept after its verdict."""
        self.closed_loop = closed_loop
        self.clearance_lease = clearance_lease
        if clearance_lease and not closed_loop:
            raise ValueError("the clearance lease is a claim about time, so it needs the closed-loop fidelity")
        if two_phase and not clearance_lease:
            raise ValueError("two-phase clearance splits the lease's grant, so it needs the lease")
        self.two_phase = two_phase
        if (staged_lane_prefetch or tail_overlap) and not clearance_lease:
            raise ValueError("a staged prefetch and the tail overlap both act on staged lanes, so they need the lease")
        if idle_lane_warm and not clearance_lease:
            raise ValueError("an idle lane's warm is credited at its job's clearance, so it needs the lease")
        if post_process_chain_peak_mb is not None and not service_contexts:
            raise ValueError("a modelled post-processing chain runs on the post-processing lane, a service context")
        if post_process_chain_hold_ticks < 1:
            raise ValueError("a modelled post-processing chain holds the card for at least one tick")
        self.staged_lane_prefetch = staged_lane_prefetch
        self.staged_encode_mb_by_model: Mapping[str, float] = dict(staged_encode_mb_by_model or {})
        self.idle_lane_warm = idle_lane_warm
        self.unretained_components_pinned = unretained_components_pinned
        self.tail_overlap = tail_overlap
        self.child_free_view_lie_mb = child_free_view_lie_mb
        self.parent_device_reading = parent_device_reading
        self.child_report_platform = child_report_platform
        self.pricing_platform = pricing_platform
        self.footprint_undershoot = footprint_undershoot
        self.true_footprint_mb = true_footprint_mb
        self.sample_seconds_by_job: Mapping[str, float] = dict(sample_seconds_by_job or {})
        self.decode_seconds_by_job: Mapping[str, float] = dict(decode_seconds_by_job or {})
        self.child_reports_card_sized_peaks = child_reports_card_sized_peaks
        self.phase_resident_components = phase_resident_components
        self.learned_footprints = learned_footprints
        self.unload_release_delay_seconds = unload_release_delay_seconds
        self.child_evicts_granted_resident = child_evicts_granted_resident
        if job_end_vram_unload_cards and not closed_loop:
            raise ValueError("a job-end unload acts on finished job phases, so it needs closed_loop")
        self.job_end_vram_unload_cards = job_end_vram_unload_cards
        if partial_loads and not closed_loop:
            raise ValueError("a partial load carried across jobs is a claim about job phases, so it needs closed_loop")
        self.partial_loads = partial_loads
        release_supported = clearance_lease and partial_loads and phase_resident_components
        if text_encoder_released_before_wait and not release_supported:
            raise ValueError(
                "the encoder release runs in the sampling lease hook and frees the support tenant, so it needs the "
                "lease, partial_loads and phase_resident_components"
            )
        self.text_encoder_released_before_wait = (
            release_supported if text_encoder_released_before_wait is None else text_encoder_released_before_wait
        )
        if lane_start_seconds < 0.0:
            raise ValueError("a lane cannot start before it is launched")
        self.lane_start_seconds = lane_start_seconds
        self.lane_reports_carry_context = lane_reports_carry_context
        noise_mb = admission_noise_mb if admission_noise_mb is not None else admission_noise_buffer_mb(card.total_mb)
        self.load_seconds_per_gb = load_seconds_per_gb
        self.large_model_switch_min_seconds = large_model_switch_min_seconds
        self.large_model_reentry_cooldown_seconds = large_model_reentry_cooldown_seconds
        self._large_model_pop_governor = LargeModelPopGovernor()
        self.large_model_withholds: dict[int, LargeModelPopDecision] = {}
        """Per tick, the last offer the large-model governor narrowed, with the models it withheld and why."""
        self.low_earning_return_seconds = low_earning_return_seconds
        self.paced_withholds: dict[int, frozenset[str]] = {}
        """Per tick, the models the governor's pacing last kept out of the offer."""
        self._empty_pop_reported_tick: int | None = None
        """The tick whose refused offer last reported an empty pop under the claim, so a tick reports one."""
        self._first_step_noted: set[str] = set()
        """Jobs whose first step the performance model has been handed."""
        self.completed_job_ids: list[str] = []
        """Every job the world completed, in completion order, so a row can total a per-job figure over them."""
        self.child_unload_leaks_mb = child_unload_leaks_mb
        self.preload_report_latency_seconds = preload_report_latency_seconds
        self.host_ram = host_ram
        self.ram_hold_ticks: list[int] = []
        self.ram_two_way_ticks = 0
        self.ram_busy_ticks = 0
        self.ram_recycles: list[int] = []
        self.ram_min_headroom_mb = float("inf")
        self.ram_floor_breach_ticks: list[int] = []
        self.ram_report_interval_seconds = ram_report_interval_seconds
        self._ram_reported_at: float | None = None
        self.preload_latency_seconds = preload_latency_seconds
        self.disaggregated_encode_seconds = disaggregated_encode_seconds
        self.tick = 0
        self.now = 10_000.0
        """The world's clock, shared with the tracker and the scheduler so every window they gate on is
        measured on this timeline rather than on the seconds a test run actually spends."""
        self._resident_mb: dict[int, float] = {}
        """Per-lane weights committed to VRAM. A staged load is not here: it costs the card nothing until
        the job that needs it is dispatched, which is what the admitted-but-unmaterialised planned overlay
        exists to cover."""
        self._staged_mb: dict[int, float] = {}
        """Per-lane weights held in the child's RAM cache, awaiting the dispatch that commits them."""
        self._staged_model: dict[int, str] = {}
        """Which model each ``_staged_mb`` entry holds. Read only where the lane is in ``_staged_mb``: the lane's
        loaded-model name moves to a newly commanded model the moment the parent sends the preload, so it cannot
        say whose weights are still staged."""
        self._resident_model: dict[int, str] = {}
        """The model whose weights each lane most recently committed to the device."""
        self._loading: dict[int, _PendingPreload] = {}
        """Per-lane preloads the parent has commanded and the child has not finished, keyed by lane."""
        self.preloads_commanded: list[tuple[int, int, str]] = []
        self.preloads_onto_capped_cards: list[tuple[int, int, str]] = []
        """Preloads commanded onto a card already running as many jobs as its sampling cap while another card
        could start one. With every card busy a preload onto a capped card is staging ahead, not waste."""
        """Every preload the parent has sent over the run, as ``(tick, lane id, model)``.

        A weight upload the run paid for. A row that asserts a placement rule spreads copies rather than
        thrashing them reads its cost here."""
        self._preload_commands_standing: set[tuple[int, str]] = set()
        """The load commands the parent's map was carrying at the previous tick, as (lane, model).

        What separates one command from the same command still standing: an entry that was there last tick is
        the same send, while a lane newly named for a model is a send of its own however long the lane has
        been the target of some other load."""
        self.preload_idle_ticks: list[int] = []
        """Ticks where staging a model cost a lane that had work waiting for it.

        A tick lands here when the parent sent a preload, some pending job the dispatch gate was not holding
        already had a lane holding its model and free to take it on a card under its sampling cap, and nothing
        was dispatched. Moving weights for a future job and starting a job whose weights are already there are
        independent, so a cycle that does the first must not skip the second: every entry is a sampling window
        a card lost for no reason the workload required. A job under a dispatch hold is excluded because the
        gate declined it on its own terms, which is not a window a preload took."""
        self.dispatch_declines: dict[int, dict[str, str]] = {}
        """Per tick, the jobs this cycle's dispatch pass withheld and the gate that withheld each.

        The scheduler's own record, read after the pass, so a row that finds a lane idle can quote the gate
        that made it so rather than inferring one."""
        self._clearance_waiting_since: dict[str, float] = {}
        """Per staged job, the world-clock instant its child began waiting on its clearance permit.

        What the bounded lease-acquire timeout is measured from: a child held past it samples unpriced rather
        than waiting forever, so this is also the clock a starved lease's cost is read off."""
        self._encode_until: dict[int, float] = {}
        """Per-lane instant a pinned disaggregated sampler stops waiting on the encode lane and starts sampling.

        While one stands the lane owns its dispatched job and still reports itself idle, which is the state a
        victim selector reading child state alone cannot tell apart from a free slot."""
        self.committed_slot_retirements: list[str] = []
        """Every retirement of a lane the parent had already committed to, as the structural oracle read it."""
        self._transient_mb: dict[int, float] = {}
        """Per-lane sampling activation charged to the card for the window a lane is sampling in."""
        self._encode_staging_mb: dict[int, float] = {}
        """Per-lane encode working set a staged, not-yet-cleared job holds on the card under the lease.

        The whole of what a dispatched job costs the device until the parent clears it: its diffusion weights
        are still in the child's RAM cache and land at clearance. Subsumed by the job's full peak the moment
        the weights are committed, so it comes off the card in the same step that charges them."""
        self._pipe_messages_read: dict[int, int] = {}
        self._unloads_awaiting_release: dict[int, int] = {}
        """VRAM unloads each lane's child has read and will report served when the flagged release lands."""
        """Per process, how many of the messages sent down its pipe the world's child has already received."""
        self.pipe_unload_releases: list[tuple[int, int, str | None, float]] = []
        """Every device release an unload carried only on the pipe caused, as (tick, lane, model, MB freed).

        Such an unload sets no control flag on the slot, so it reaches the child, and the card, only through
        the message itself."""
        self._offloaded_mb: dict[int, float] = {}
        """Per-lane weights the child kept in host RAM rather than commit, to relieve its own shortfall."""
        self._support_resident_mb: dict[int, float] = {}
        """Per-lane text-encoder and VAE weights a monolithic job holds on the card beside its diffusion weights.

        Charged at the job's commit under ``partial_loads`` with ``phase_resident_components`` (never under
        ``text_encoder_released_before_wait``), kept while retention keeps the lane's model, as hordelib's component
        cache keeps them, released with the model, and partly or wholly released to fund a forced load, an
        activation or a decode spike."""
        self._granted_sampling_reserve_mb: dict[str, float] = {}
        """Per job, the activation reserve its latest stage or sample grant carried, until the job completes."""
        self._lane_starts_until: dict[int, float] = {}
        """Per regrown lane still in ``PROCESS_STARTING``, the world instant its start completes."""
        self._lane_copy_mb: dict[int, float] = {}
        """Per lane under ``partial_loads``, the whole weight copy its latest commit settled, until its occupancy."""
        self._pending_load_mb: dict[str, float] = {}
        """Per job under ``partial_loads``, the weights its commit put on the card, until its load phase is timed."""
        self._ram_held_checkpoint_lanes: set[int] = set()
        """Lanes that report their seated checkpoint as a held component while it sits in host RAM.

        A pooled monolithic lane's report: the component is named with its RAM size and holds no device memory,
        so the card ledger charges these lanes nothing for it."""
        self._cleared_load_until: dict[int, float] = {}
        """Per cleared lane under the lease, the instant its device load ends and its first step is taken.

        Until then the lane reads ``INFERENCE_PRIMED``, as a production child does through its load."""
        self._staged_weights: dict[int, _StagedWeights] = {}
        """Per lane under two-phase clearance, the weights its job committed at a stage grant, until its sample grant.

        The lane holds them on the card and reports them from the stage grant, and stays ``INFERENCE_PRIMED``
        through their load and the wait for the sample permit that follows."""
        self._staged_prefetch: dict[str, _StagedPrefetch] = {}
        """Per staged job, the checkpoint read its lane began at dispatch, until the clearance that commits it."""
        self._idle_lane_warms: dict[int, _StagedPrefetch] = {}
        """Per idle lane, the warm read of its checkpoint begun ahead of a pending job, until a dispatch adopts it.

        Keyed by lane rather than sharing ``_staged_prefetch``: no job is staged on the lane yet, and the read is
        handed to whichever job of its model the lane is dispatched next."""
        self._warm_messages_read: dict[int, int] = {}
        """Per lane, how many of the messages sent down its pipe the warm handling has already read."""
        self.job_windows: dict[str, _JobWindow] = {}
        """Every dispatched job's instants, by job id, kept after the job completes."""
        self.popped_at: dict[str, float] = {}
        """When each job entered the tracker, by job id, so a row can tell whether work was pending."""
        self._held_component_mb: dict[int, float] = {}
        """Per-lane component weights the child holds device-warm between jobs.

        A tenant of the card that no job owns: it survives every job boundary, is not part of any dispatch's
        footprint, and the only thing that returns it is an unload the parent actuates on that lane. A card
        packed with these is therefore squeezed by lanes that are idle and hold no running work, which is the
        regime a fit computed from live contexts and dispatched jobs alone cannot see."""
        self._unretained_component_mb: dict[int, float] = {}
        """Per-lane device share of split text-encoder and VAE entries left on the card after the model went to RAM.

        hordelib caches them across jobs, retained or not, and their host copies are not modelled here. A
        component weight the VRAM unload did not detach stays on the device beside the unloaded model, and the
        lane reports it as live allocation, so an allocator-cache release frees nothing of it. Only the
        device-weight release the child runs on ``RELEASE_ALLOCATOR_CACHE`` while it idles with its model in RAM
        returns it, and the entries stay cached."""
        self._granted_resident_evicted: set[int] = set()
        """Lanes whose committed weights the child freed mid-job while the parent still records them.

        Cleared as each job settles, which is where the divergence either reaches the parent's record or
        becomes the phantom the rest of the session is priced against."""
        self.child_granted_resident_evictions: list[str] = []
        """Every time the child freed a lane's granted weights to fund a charge it could not otherwise make."""
        self.unload_leaks: list[str] = []
        """Every unload the child could not complete, with what the card kept."""
        self._unload_leaked: set[int] = set()
        """Lanes whose standing unload command has already been served and refused.

        One command is served once. The parent's record of it stands until something retires it, and reading
        that standing record as a fresh command every tick would manufacture a re-issue the parent never
        made, which is exactly the behaviour a scenario here has to be able to tell apart from the real one."""
        self._unload_served: set[int] = set()
        """Lanes seeded as having served their standing VRAM unload: the model went to RAM and the flag stands.

        Production retires the flag only when the slot materialises VRAM again, so a converged idle lane keeps
        it and stays out of the eviction mirror. The world otherwise retires the flag as the release lands."""
        self.retained_resident_divergences: list[tuple[int, int, str]] = []
        """Every tick an idle slot's retained-resident record named weights the card was not holding.

        As (tick, lane, model). Sampled on idle slots only: a slot mid-job can lose its weights to the child
        at any moment and the parent cannot know until the job reports, so the record is only a claim about
        the card between jobs. That is also where it is acted on, by the retention fit, the dispatch
        admission gate and same-model routing alike."""
        self._occupancy: dict[str, _SlotOccupancy] = {}
        """Closed-loop only: the jobs currently holding a lane, keyed by job id."""
        self._dispatch_device_truth_mb: dict[str, float | None] = {}
        """Per dispatched job, the device-free figure its own control message carried, or None when it carried
        none. Read off the message the scheduler actually sent, so a run with that field neutered is a faithful
        reinjection of a worker whose children are never told the truth. Replaced by the figure a clearance grant
        carries when the child acquires its lease, as hordelib rebases its clamp there."""
        self._lane_charge_at_dispatch: dict[str, float] = {}
        """Per dispatched job, what its lane already held when the device figure was taken (the dispatch, or the
        clearance grant that rebased it), so the figure can be aged by the lane's own growth since rather than
        read as still current."""
        self.child_shortfall_frees: list[str] = []
        """Every time a child's own shortfall freeing returned weights to make room for a charge."""
        self.child_overcommits: list[str] = []
        """Every charge a child made that its believed free did not cover and its own freeing could not
        relieve: the moment the card is committed beyond what it has, which is what a crater is made of."""
        self.reclaim_commands = 0
        self._unload_due_at: dict[int, float] = {}
        """Per lane, the world-clock instant an issued unload's memory comes back to the card."""
        self.unload_releases: list[tuple[int, int]] = []
        """Every unload the world booked as complete, as (tick, lane): the tick the lane's charge came off the
        card ledger, which is when a release the parent ordered stops being in flight. What the parent's own
        readings then show still trails it by the reporting path, so this is the world's bookkeeping instant
        rather than an observed device-free figure."""
        self.safety_pause_events: list[tuple[int, float, PauseOwner]] = []
        """Every time the safety context left the card, as (tick, world clock, the owner that asked)."""
        self.safety_restore_events: list[tuple[int, float]] = []
        """Every time the safety context came back onto the card, as (tick, world clock)."""
        self._safety_transition_until: float | None = None
        """World-clock instant the safety placement rebuild in flight reaches readiness, or None when none is.

        While one stands the lifecycle reports a placement transition pending, exactly as it does across a real
        respawn, so a policy that gathers evidence through the rebuild window is visible here."""
        self.safety_readiness_events: list[tuple[int, float]] = []
        """Every time a safety placement rebuild reached readiness, as (tick, world clock)."""
        self.snapshot: MeasuredVramSnapshot | None = None
        """The most recent cycle-frozen device measurement, the surface a row reads obligations back from."""
        self.decision_records: list[_DecisionRecord] = []
        """Every verdict the scheduler disclosed through its decision sink, stamped with its tick.

        The worker's own disclosure surface, wired here rather than re-derived: a hold the scheduler does not
        record is a hold an operator cannot see either, so an oracle that reads this is held to the same
        evidence a post-mortem has."""
        self.resource_state_records: list[_ResourceStateRecord] = []
        """Every device or hold state transition the scheduler disclosed, stamped with its tick.

        The edge-triggered half of the same disclosure surface as :attr:`decision_records`: a dispatch hold
        opening, standing and resolving is reported here and nowhere else, so a per-tick oracle over holds
        reads this rather than re-deriving the hold from the card."""
        self.tick_observations: list[_TickObservation] = []
        """What each tick looked like to the verdicts that judge whether the card was earning."""

        self._service_contexts = service_contexts
        self.service_lane_exit_seconds = service_lane_exit_seconds
        """How long a paused service lane's process takes to exit, or None when lanes are not modelled exiting."""
        self._service_lane_exits_at: dict[int, float] = {}
        """When each paused service lane's process exits, by process id, while its exit is still to come."""
        self.service_lane_exits: list[tuple[int, float, int]] = []
        """Every service lane process exit, as (tick, world clock, process id)."""
        self.service_lane_pauses: list[tuple[int, float, int, PauseOwner]] = []
        """Every post-processing or utilities lane pause, as (tick, world clock, process id, owner)."""
        self._retired_service_lanes: dict[int, HordeProcessInfo] = {}
        """Paused lanes' process records while they are out of the map, so a restore brings the same lane back."""
        self.post_processing_chain_ticks = post_processing_chain_ticks
        """How long a finished job's chain sits pending before the hand-driven lane takes it."""
        self.preload_ends_dispatch = preload_ends_dispatch
        """Whether a sent preload ends the tick, the cycle shape from before the two stages were separated."""
        self._chain_ready_at: dict[str, int] = {}
        """The tick each pending chain becomes drainable, so a backlog persists across ticks."""
        self.post_process_chain_peak_mb = post_process_chain_peak_mb
        self.post_process_chain_estimate_mb = post_process_chain_estimate_mb
        """What a modelled chain allocates on the lane's card, or None when the lane is hand-driven and free."""
        self.post_process_chain_allocation_lag_ticks = post_process_chain_allocation_lag_ticks
        self.post_process_chain_hold_ticks = post_process_chain_hold_ticks
        self._post_process_chain_mb: dict[int, float] = {}
        """Per lane, a modelled chain's peak while it is on the card. Only the post-processing lane holds one."""
        self.post_process_chains: list[_PostProcessChain] = []
        """Every chain the modelled lane took, in order, kept after it completes."""
        self.post_process_lane_absent_ticks: list[int] = []
        """Ticks a modelled chain, running or queued, waited because the post-processing lane was paused or gone."""
        self.card_overcommits: list[tuple[int, int, float]] = []
        """Every observation of a card whose tenants exceeded its total, as (tick, card, MB over).

        The truthful reading clamps at zero, so a card committed past its total reads exactly as a full one; this
        is where the difference, which a driver pays for by paging, is kept."""
        card_indices = sorted(card_max_pixels) if card_max_pixels else [0]
        if card_total_mb is not None and not set(card_total_mb) <= set(card_indices):
            raise ValueError("card_total_mb lists a card that card_max_pixels does not list")
        self._card_totals: dict[int, float] = {
            index: (card_total_mb or {}).get(index, card.total_mb) for index in card_indices
        }
        """The conserved ledger, one entry per card: what that card's total is, and therefore what its free
        reading is once the tenants charged to it are taken off. Cards are independent memory domains, so
        every figure derived from the ledger is derived per index; a single-card row holds one entry and every
        such derivation collapses to the whole-pool figure it was before."""
        foreign_scripts = {index: dict(script) for index, script in (foreign_vram_mb_by_card or {}).items()}
        if not set(foreign_scripts) <= set(card_indices):
            raise ValueError("foreign_vram_mb_by_card lists a card that card_max_pixels does not list")
        if foreign_vram_mb_by_tick is not None:
            if card_indices[0] in foreign_scripts:
                raise ValueError("foreign_vram_mb_by_tick and foreign_vram_mb_by_card both script the first card")
            foreign_scripts[card_indices[0]] = dict(foreign_vram_mb_by_tick)
        self._foreign_vram_mb_by_card_tick = foreign_scripts
        """Each card's foreign VRAM script, keyed by device index and then by the tick each figure lands on."""
        self._foreign_vram_mb: dict[int, float] = {}
        """Each card's device memory that no lane holds, as last scripted."""
        self._safety_card_index = safety_card_index if safety_card_index in self._card_totals else card_indices[0]
        """The card safety's charge lands on, and the card its placement policy is told it occupies."""
        settings_by_card = dict(card_settings or {})
        if not set(settings_by_card) <= set(card_indices):
            raise ValueError("card_settings lists a card that card_max_pixels does not list")
        stated_lanes = {index: settings.lanes for index, settings in settings_by_card.items() if settings.lanes}
        if stated_lanes:
            if set(stated_lanes) != set(card_indices) or sum(stated_lanes.values()) != lane_count:
                raise ValueError("card_settings must state lanes for every card, and they must sum to lane_count")
            lane_owners = [index for index in card_indices for _ in range(stated_lanes[index])]
            self._lane_cards = dict(enumerate(lane_owners))
        else:
            self._lane_cards = {lane_id: card_indices[lane_id % len(card_indices)] for lane_id in range(lane_count)}
        processes: dict[int, HordeProcessInfo] = {}
        for lane_id in range(lane_count):
            lane = make_mock_process_info(
                lane_id,
                model_name=None,
                state=HordeProcessState.WAITING_FOR_JOB,
                device_index=self._lane_cards[lane_id],
            )
            processes[lane_id] = lane
        if service_contexts:
            processes[_SAFETY_PROCESS_ID] = make_mock_process_info(
                _SAFETY_PROCESS_ID,
                model_name=None,
                process_type=HordeProcessType.SAFETY,
                state=HordeProcessState.WAITING_FOR_JOB,
                device_index=self._safety_card_index,
            )
            processes[_POST_PROCESS_LANE_ID] = make_mock_process_info(
                _POST_PROCESS_LANE_ID,
                model_name=None,
                process_type=HordeProcessType.POST_PROCESS,
                state=HordeProcessState.WAITING_FOR_JOB,
                device_index=(
                    post_process_card_index if post_process_card_index in self._card_totals else card_indices[0]
                ),
            )
            if service_lane_exit_seconds is not None:
                processes[_UTILITIES_LANE_ID] = make_mock_process_info(
                    _UTILITIES_LANE_ID,
                    model_name=None,
                    process_type=HordeProcessType.UTILITIES,
                    state=HordeProcessState.WAITING_FOR_JOB,
                    device_index=processes[_POST_PROCESS_LANE_ID].device_index,
                )
        self._process_map = ProcessMap(processes)
        self._model_map = HordeModelMap(root={})
        self._job_tracker = JobTracker(clock=lambda: self.now)
        self._reserve_ledger = CommittedReserveLedger()
        # The lifecycle's victim selection over this world's pool, and nothing else of the lifecycle: the
        # selector reads only the process map and the tracker, while a constructed manager would want a
        # multiprocessing context, live queues and real child pipes, and would answer the scheduler's
        # placement and lane predicates from a config these rows do not set. Wiring the two collaborators the
        # selection actually reads is what puts the shrink's choice in production's hands without standing a
        # whole manager up around it.
        self._scale_down_selector = ProcessLifecycleManager.__new__(ProcessLifecycleManager)
        self._scale_down_selector._process_map = self._process_map
        self._scale_down_selector._job_tracker = self._job_tracker

        self._model_classes = (*_MODEL_CLASSES, *extra_model_classes)
        """The classes this row serves: what it advertises, and what every card's config is built from."""
        reference: dict[str, ImageGenerationModelRecord] = {
            model.name: make_mock_model_reference_record(model.name, baseline=model.baseline)
            for model in self._model_classes
        }
        self._reference = reference
        """The image model reference the scheduler prices from, kept so the world can hand it to the
        production decisions that take it as an argument (the keep-single dispatch bound)."""
        bridge_data = make_mock_bridge_data(
            max_threads=max_threads,
            queue_size=queue_depth,
            enable_vram_budget=enable_vram_budget,
            whole_card_exclusive_residency=whole_card_enabled,
            whole_card_residency_safety_off_gpu=safety_off_gpu_allowed,
            safety_on_gpu=service_contexts,
            vram_reserve_mb=0,
            # These are virtual-card scenarios, not host-platform scenarios. Pin the WDDM/conservative
            # physics the world was authored against so its holds and golden traces are identical on Linux,
            # unless a row replaying a recorded session states the margin that session ran under.
            vram_admission_noise_mb=noise_mb,
            ram_reserve_mb=ram_reserve_mb,
            ram_pressure_pause_percent=ram_pause_percent if host_ram is not None else 85.0,
            ram_per_process_max_mb=18432,
            vram_per_process_overhead_mb=_FIRST_CONTEXT_MB,
            whole_card_residency_cooldown_seconds=cooldown_seconds,
            whole_card_residency_max_hold_seconds=max_hold_seconds,
            high_performance_mode=high_performance_mode,
            moderate_performance_mode=moderate_performance_mode,
            unload_models_from_vram_often=unload_models_from_vram_often,
            legacy_comfy_vram_unload=legacy_comfy_vram_unload,
            gpu_sampling_lease_enabled=clearance_lease,
            gpu_sampling_lease_two_phase=two_phase,
            image_models_to_load=[model.name for model in self._model_classes],
        )
        self.offers: dict[int, frozenset[str]] = {}
        """What the worker would have advertised at the end of each tick, through the real claim seam."""
        self.claim_ticks: list[int] = []
        """The ticks a whole-card residency was claiming the offer, so a row can order events against it."""
        self.claim_expires_at = 0.0
        """When the standing claim's maximum hold runs out, as the claim itself reported it."""
        self.claim_released_at = 0.0
        """The world's clock when the claim first stopped standing; 0.0 while one has never ended."""
        card_runtimes: dict[int, CardRuntime] = {}
        if card_max_pixels:
            for device_index, max_pixels in sorted(card_max_pixels.items()):
                card_total = self._card_totals[device_index]
                own = settings_by_card.get(device_index, CardSettings())
                card_max_threads = own.max_threads if own.max_threads is not None else max_threads
                own_overrides: dict[str, object] = {}
                if own.max_power is not None:
                    own_overrides["max_power"] = own.max_power
                card_config = make_mock_bridge_data(
                    max_threads=card_max_threads,
                    queue_size=own.queue_size if own.queue_size is not None else queue_depth,
                    image_models_to_load=[
                        model.name
                        for model in self._model_classes
                        if own.served_models is None or model.name in own.served_models
                    ],
                    high_performance_mode=(
                        own.high_performance_mode if own.high_performance_mode is not None else high_performance_mode
                    ),
                    moderate_performance_mode=(
                        own.moderate_performance_mode
                        if own.moderate_performance_mode is not None
                        else moderate_performance_mode
                    ),
                    **own_overrides,
                    max_pixels=max_pixels,
                    # Keep a routed card on the same explicit virtual-card physics as the global config. A card with
                    # a different total includes the margin that production sizes from that total.
                    vram_admission_noise_mb=(
                        noise_mb
                        if admission_noise_mb is not None or card_total == card.total_mb
                        else admission_noise_buffer_mb(card_total)
                    ),
                    # safety_on_gpu is a per-card permission read off the effective card config, so a card
                    # here includes the same answer the global config gives (no per-card delta in this world).
                    safety_on_gpu=service_contexts,
                    # Resolution is the only per-card eligibility axis these worlds vary; batch size is
                    # scaffolding some rows use to size a peak, so every card accepts the protocol maximum.
                    max_batch=_WORLD_MAX_BATCH,
                )
                lanes_on_card = sum(1 for card in self._lane_cards.values() if card == device_index)
                card_runtimes.update(
                    make_test_card_runtimes(
                        device_indices=(device_index,),
                        config=card_config,
                        total_vram_mb=card_total,
                        target_process_count=max(1, lanes_on_card),
                        max_concurrent_inference=card_max_threads,
                    ),
                )
        self._card_runtimes: dict[int, CardRuntime] | None = card_runtimes or None
        self._lane_ceiling = lane_count
        self._lifecycle = _make_mock_lifecycle(self)
        if service_lane_exit_seconds is not None:
            self._lifecycle.is_utilities_gpu_paused = False
            self._lifecycle.pause_post_process_off_gpu = self._pause_post_process_lane
            self._lifecycle.restore_post_process_off_gpu = self._restore_post_process_lane
            self._lifecycle.pause_utilities_off_gpu = self._pause_utilities_lane
            self._lifecycle.restore_utilities_off_gpu = self._restore_utilities_lane
        worker_state = WorkerState()
        runtime_config = make_test_runtime_config(bridge_data=bridge_data)
        model_metadata = make_test_model_metadata(reference)
        self._worker_state = worker_state
        self._runtime_config = runtime_config
        self._model_metadata = model_metadata
        self._max_threads = max_threads
        self._has_safety_process = service_contexts
        self.popper: JobPopper | None = None
        """The production popper, once a row attaches one with :meth:`attach_popper`."""
        self._pop_round_trip_seconds = 0.0
        self._pop_source: CannedJobSource | None = None
        self._pop_task: asyncio.Task[None] | None = None
        self._pop_request: tuple[object, asyncio.Future[ImageGenerateJobPopResponse]] | None = None
        self._pop_response_at = 0.0
        self.pop_gates: dict[int, str | None] = {}
        """Per tick, the gate that ended the popper's last cycle of that tick, or None when a request went out."""

        def resolve_baseline(model_name: str) -> str | None:
            baseline = model_metadata.get_baseline(model_name)
            return str(baseline) if baseline is not None else None

        self.performance_model: PerformanceModel | None = (
            PerformanceModel(baseline_resolver=resolve_baseline) if performance_model else None
        )
        """The scheduler's expected-sampling-time model, in memory with no benchmark seed, as under test."""
        if self.performance_model is not None:
            self._job_tracker.set_finalize_observer(self.performance_model.on_job_finalized)
        self._scheduler = InferenceScheduler(
            state=worker_state,
            process_map=self._process_map,
            horde_model_map=self._model_map,
            job_tracker=self._job_tracker,
            process_lifecycle=self._lifecycle,
            runtime_config=runtime_config,
            model_metadata=model_metadata,
            card_runtimes=self._card_runtimes,
            max_concurrent_inference_processes=max_threads,
            max_inference_processes=lane_count,
            lru=LRUCache(max(2, lane_count)),
            platform=pricing_platform,
            reserve_ledger=self._reserve_ledger,
            decision_sink=self._record_decision,
            resource_state_sink=self._record_resource_state,
            clock=lambda: self.now,
            performance_model=self.performance_model,
            card_earning=card_earning,
        )
        if disaggregated:
            # Class-eligibility is the scheduler's own seam for "this job will run as a UNet-only sampler".
            # Pinning it is what makes a row's jobs priced, admitted, and dispatched on the disaggregated
            # path without standing up the orchestrator's lanes, which these rows do not vary.
            self._scheduler._is_disaggregation_class_eligible = lambda _job: True  # type: ignore[method-assign]
        self._scheduler.set_device_reading_provider(self.parent_reading)
        # The rows vary VRAM, never host RAM: pinning an ample reading keeps the RAM admission gates out of
        # the variation and stops a row's outcome depending on how much memory the machine running it has.
        self._scheduler.set_available_ram_mb_provider(lambda: _AMPLE_RAM_MB)
        self._scheduler.set_available_commit_mb_provider(lambda: None)
        if host_ram is not None:
            self._scheduler.set_available_ram_mb_provider(lambda: host_ram.available_mb)
            self._scheduler.set_available_commit_mb_provider(lambda: host_ram.available_commit_mb)
            self._scheduler._measured_total_ram_mb = lambda: host_ram.total_mb
            self._scheduler._resolve_checkpoint_path = self._host_checkpoint_path
            self._scheduler._read_component_sidecar = lambda _model: None
            self._lifecycle._replace_inference_process = self._host_recycle
        # The learned-footprint feed, through the production observers: the children's per-tick memory reports
        # go through the real dispatcher into a store the scheduler prices from, so a row can say what the
        # parent learns from what its children report, and what that learning does to admission. A row may
        # hand in the store the parent starts from, which is what a restarted worker loads from its file.
        self._footprint_store = footprint_store if footprint_store is not None else LearnedFootprintStore()
        self._dispatcher = MessageDispatcher(
            process_map=self._process_map,
            horde_model_map=self._model_map,
            job_tracker=self._job_tracker,
            process_message_queue=Mock(spec=queue.Queue),
            runtime_config=runtime_config,
            model_metadata=model_metadata,
            action_ledger=ActionLedger(),
            reserve_ledger=self._reserve_ledger,
            on_unload_vram=Mock(),
            state=worker_state,
        )
        self._dispatcher.set_footprint_store(self._footprint_store)
        self._scheduler.set_footprint_store(self._footprint_store)
        if self.safety_check_growth_mb is not None:
            # A live safety child's memory reports carry each check's allocator peak, which is how the parent
            # comes to know what a check needs.
            self._footprint_store.observe_peak(
                FootprintKey(
                    model_baseline=SAFETY_PROCESS_BASELINE,
                    resolution_bucket=None,
                    platform=sys.platform,
                    card_total_gb=self._card_gb(self._safety_card_index),
                    stage=FootprintStage.SAFETY_CHECK,
                ),
                SAFETY_GPU_LOAD_CHARGE_MB + self.safety_check_growth_mb,
            )
        self._lane_peak_mb: dict[int, float] = {}
        """Per lane, the allocator high-water since its last memory report: what a child's peak counter holds."""
        self._lane_model_state_seen: dict[int, tuple[str | None, ModelLoadState | None]] = {}
        """Per lane, the (model, load state) its last report carried, so a change anchors the dispatcher's
        residency settle window the way a child's model-state message does."""
        self._sync_reported_vram()

        self._clearance_controllers: dict[int, ClearanceController] = {}
        """One real clearance controller per card, when the lease is on; empty otherwise (the tick is a no-op).

        The parent's own object, stepped over the scheduler's own snapshot with the scheduler's own admission
        as its ``admit_fn``, so what decides a staged child's VRAM moment here is production's decision."""
        self._clearance_semaphores: dict[int, synchronize.Semaphore] = {}
        """Per lane, the clearance permit the parent grants and the world's child model consumes.

        Held empty (its single permit taken at creation), exactly as the parent holds a child's."""
        self._clearance_proxies: dict[int, ClearanceLeaseProxy] = {}
        """Per lane, the lease object the world's child acquires through, the one the controller grants through.

        Built with a shared device-free figure as the spawn site builds it, so a grant includes the device free
        the parent admitted the child against and the child rebases its free-VRAM view on it."""
        self.clearance_timeouts: list[tuple[int, int, str]] = []
        """Every lane that sampled unpriced because its clearance never came, as (tick, lane, job).

        A child blocked on its lease for the acquire timeout samples anyway: liveness over pricing. Each entry
        is one job that paid the whole timeout in dead card time, which is the cost a clearance that holds a
        waiter for room the card already had imposes on every job."""
        self.clearance_grants: list[tuple[int, int, str]] = []
        """Every lane the controller cleared into its load-and-sample window, as (tick, lane, job)."""
        self._clearance_waiters_seen: set[str] = set()
        """The jobs the tick's clearance pass found staged, so the pass after dispatch prices only those it seated."""
        self._clearance_stage_semaphores: dict[int, synchronize.Semaphore] = {}
        """Per lane under two-phase clearance, the stage permit the parent grants, held empty as the clearance is."""
        self.stage_grants: list[tuple[int, int, str]] = []
        """Every lane that took a stage permit alone and uploaded its weights ahead of its sample grant, as
        (tick, lane, job). A single clear that releases both permits at once is recorded in ``clearance_grants``
        only."""
        if clearance_lease:
            for device_index in self._card_totals:
                self._clearance_controllers[device_index] = ClearanceController(
                    device_index=device_index,
                    slot_cap=max_threads if gpu_sampling_lease_slots is None else gpu_sampling_lease_slots,
                    tail_overlap=tail_overlap,
                    clock=lambda: self.now,
                )
            for lane_id in range(lane_count):
                self._register_clearance_lane(lane_id)

        self.first_dispatch: dict[str, int] = {}
        self._dispatched_at: dict[str, int] = {}
        self._lane_of: dict[str, int] = {}

        self._governor = DeviceFreeGovernor()
        self._reclaim_ladder = VerifiedReclaimLadder(clock=lambda: self.now)
        self._actuator = _RecordingActuator(self)
        self._chain_admission: post_process_orchestrator.PostProcessOrchestrator | None = None
        """Production's chain admission and reclaim, wired as the manager wires it, when the row opts in."""
        if post_process_chain_measured_admission:
            scheduler = self._scheduler
            self._chain_admission = post_process_orchestrator.PostProcessOrchestrator(
                process_map=self._process_map,
                job_tracker=self._job_tracker,
                process_lifecycle=self._lifecycle,
                runtime_config=runtime_config,
                state=worker_state,
                model_metadata=model_metadata,
                reserve_ledger=self._reserve_ledger,
                request_vram_reclaim=lambda process_info, device_index: scheduler.unload_models_from_vram(
                    process_info,
                    under_pressure=True,
                    device_index=device_index,
                ),
                reclaim_ladder=self._reclaim_ladder,
                vram_actuator=scheduler,
            )
            self._chain_admission._clock = lambda: self.now
            self._chain_admission.set_idle_resident_probe(scheduler.has_evictable_idle_resident)
        self.structural_queue_wedges: list[int] = []
        """The tick on which each queue deadlock reached the structural-wedge horizon, once per episode.

        Production's detector latches the deadlock, and the horizon is measured on the world's clock because the
        detector stamps wall time. A recorded tick is the state that drives the save-our-ship remedy."""
        self._queue_deadlock_since: float | None = None
        self._queue_deadlock_recorded = False
        self._healthy_since: dict[int, float] = {}
        self.governor_states_by_card: dict[int, list[GovernorState]] = {index: [] for index in self._card_totals}
        """Each card's committed governor state at every tick of a closed-loop run, in order."""
        self.ladder_actuations: list[_LadderActuation] = []
        """Every reclaim rung the ladder actually performed, in the order it performed them."""
        self.min_card_free_mb: dict[int, float] = {index: self.card_free_mb(index) for index in self._card_totals}
        """Per card, the lowest device-free reading it ever showed, sampled once per tick after the card moves."""
        self.sampling_slot_seconds = 0.0
        """Slot-seconds spent sampling: the numerator of the run's duty figure."""
        self.sampling_slot_seconds_by_card: dict[int, float] = dict.fromkeys(self._card_totals, 0.0)
        """Per card, the slot-seconds its own lanes spent sampling, so duty is a claim about each card.

        A pool where one card earns for both would hold any worker-wide duty floor while a card sits idle."""
        self.started_at = self.now
        self.completed_jobs = 0
        self.submitted_jobs = 0
        self.weight_uploads = 0
        """Dispatches that had to bring their model's weights onto the card, the cost retention removes.

        A streak served on retained weights uploads once; one that re-seats each successor beside or in place
        of the retained copy uploads once per job, and the difference is entirely GPU time not spent sampling."""
        self.dispatch_lanes: list[tuple[str, int]] = []
        """Every dispatch as (model, lane), so a scenario can say where a streak's successors were seated."""
        # The engine is the single owner of every reclaim restore obligation, including the live-context
        # reductions the scheduler's own admission path books, and of the safety rung's cooldown that the
        # admission executor reads. Sharing one instance is what makes a reduction unwound on the same
        # debounced-HEALTHY signal the ladder's lane pauses are; an open-loop world books obligations it never
        # unwinds, exactly as a worker whose governor never samples HEALTHY would.
        self._scheduler.set_reclaim_ladder(self._reclaim_ladder)
        self._scheduler.set_sampling_slot_provider(self._lane_holds_clearance)

    # -- card model ---------------------------------------------------------------------------------------

    @staticmethod
    def _host_model_ram(model: _ModelClass) -> tuple[float, float]:
        """Checkpoint mmap bytes and private working set for the model's host-RAM profile."""
        if model.baseline == KNOWN_IMAGE_GENERATION_BASELINE.flux_1:
            return 18000.0, 8000.0
        if model.baseline == KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_xl:
            return 6500.0, 8500.0
        return 2000.0, 2500.0

    def _host_checkpoint_path(self, model_name: str) -> Path | None:
        """Supply virtual file metadata while production computes the static and learned RAM price."""
        model = self._model_class(model_name)
        if model is None:
            return None
        checkpoint, _private = self._host_model_ram(model)
        path = Mock(spec=Path)
        path.stat.return_value.st_size = int(checkpoint * 1024 * 1024)
        return path

    def _host_recycle(self, process_info: HordeProcessInfo, **_kwargs: object) -> None:
        """Record a real governance recycle and return its host pages to the ledger."""
        process_id = process_info.process_id
        self._scheduler.ram_reclaim.void_credit(process_id)
        self.ram_recycles.append(process_id)
        if self.host_ram is not None:
            self.host_ram.evict(process_id)
        lane = self._process_map.get(process_id)
        if lane is not None:
            self._release_unloaded_lane(lane)

    def _inference_lanes(self) -> list[HordeProcessInfo]:
        """The pool's inference lanes, which is what the row's residency and teardown bookkeeping is about."""
        return [lane for lane in self._process_map.values() if lane.process_type == HordeProcessType.INFERENCE]

    def _card_of(self, process_id: int) -> int:
        """The card a process's charges land on, whether or not the process is still in the pool.

        A lane the pool has retired keeps no map entry, so its pinning is read from the row's own round-robin
        rather than from the map; nothing a retired lane held may quietly move to another card's ledger.
        """
        process = self._process_map.get(process_id)
        if process is not None:
            return process.device_index
        return self._lane_cards.get(process_id, self._safety_card_index)

    def _card_gb(self, device_index: int | None) -> int:
        """The card-size class learned figures on ``device_index`` are keyed under, as the card's lanes report it."""
        total_mb = self._card_totals.get(device_index if device_index is not None else self._safety_card_index)
        card_gb = card_total_gb(total_mb if total_mb is not None else self.card.total_mb)
        assert card_gb is not None
        return card_gb

    def _context_charge_mb(self, device_index: int) -> float:
        """One card's total context cost: the one-time runtime, each further context, and safety's weights.

        Every card pays its own one-time runtime allocation: a context on one device buys nothing on another.
        The safety process carries resident classifier weights on top of its context, so it is charged its
        whole-process figure (the one the scheduler also prices it at) rather than a bare context, and only to
        the card it is pinned to; the post-processing lane holds a context and no at-rest model, so it costs
        the marginal on its own card. Safety paused off the card costs it nothing, which is the whole of what
        the reclaim rung that moves it buys. A regrown lane still starting has no context yet.
        """
        lanes = max(
            1,
            sum(
                1
                for lane in self._inference_lanes()
                if lane.device_index == device_index and lane.process_id not in self._lane_starts_until
            ),
        )
        charge = _FIRST_CONTEXT_MB + _MARGINAL_CONTEXT_MB * (lanes - 1)
        if self._service_contexts:
            if self._card_of(_POST_PROCESS_LANE_ID) == device_index and self._service_lane_on_card(
                _POST_PROCESS_LANE_ID
            ):
                charge += _MARGINAL_CONTEXT_MB
            if _UTILITIES_LANE_ID in self._process_map and self._card_of(_UTILITIES_LANE_ID) == device_index:
                charge += _MARGINAL_CONTEXT_MB
            if self._safety_card_index == device_index and self._safety_context_on_card():
                charge += SAFETY_GPU_LOAD_CHARGE_MB
                if self._safety_transition_until is not None:
                    # A restore is still materialising: the classifier weights are being read and copied, so the
                    # card is charged for the load peak rather than the at-rest footprint until the process settles.
                    charge += self.safety_load_transient_mb
                charge += self._safety_check_growth_on_card_mb()
        return charge

    def _safety_check_running(self) -> _SafetyCheck | None:
        """The modelled safety check in flight, or None when the safety process is free."""
        if self.safety_checks and self.safety_checks[-1].finished_tick is None:
            return self.safety_checks[-1]
        return None

    def _safety_check_growth_on_card_mb(self) -> float:
        """What a device check in flight adds to safety's charge on its card."""
        running = self._safety_check_running()
        if running is None or running.on_cpu or running.charged_tick is None or self.safety_check_growth_mb is None:
            return 0.0
        return self.safety_check_growth_mb

    def safety_is_off_gpu(self) -> bool:
        """Whether the safety context is currently paused off the card."""
        return bool(self._lifecycle.is_safety_gpu_paused)

    def _safety_context_on_card(self) -> bool:
        """Whether safety's context still holds the card: on it, or paused with its process yet to exit."""
        if self.service_lane_exit_seconds is None:
            return not self.safety_is_off_gpu()
        return not self.safety_is_off_gpu() or _SAFETY_PROCESS_ID in self._service_lane_exits_at

    def _service_lane_on_card(self, process_id: int) -> bool:
        """Whether a pausable service lane's process still holds its context on the card."""
        return self.service_lane_exit_seconds is None or process_id in self._process_map

    def _schedule_service_lane_exit(self, process_id: int) -> None:
        """Start a paused lane's process exit, which lands ``service_lane_exit_seconds`` from now."""
        assert self.service_lane_exit_seconds is not None
        self._service_lane_exits_at[process_id] = self.now + self.service_lane_exit_seconds

    def _advance_service_lane_exits(self) -> None:
        """Land every paused lane's process exit that is due, returning its context to the card.

        The post-processing and utilities lanes leave the process map. Safety is replaced under a new launch,
        the CPU process the lifecycle brings up in its place.
        """
        due = [pid for pid, exits_at in self._service_lane_exits_at.items() if exits_at <= self.now]
        for process_id in sorted(due):
            del self._service_lane_exits_at[process_id]
            process_info = self._process_map.get(process_id)
            if process_info is None:
                continue
            if process_id == _SAFETY_PROCESS_ID:
                process_info.process_launch_identifier += 1
            else:
                self._retired_service_lanes[process_id] = process_info
                del self._process_map[process_id]
            self.service_lane_exits.append((self.tick, self.now, process_id))
        if due:
            self._sync_reported_vram()

    def _advance_lane_starts(self) -> None:
        """Move every regrown lane whose start is due to ``WAITING_FOR_JOB``, charging the card its context."""
        due = [lane_id for lane_id, starts_at in self._lane_starts_until.items() if starts_at <= self.now]
        for lane_id in sorted(due):
            del self._lane_starts_until[lane_id]
            lane = self._process_map.get(lane_id)
            if lane is not None and lane.last_process_state == HordeProcessState.PROCESS_STARTING:
                lane.last_process_state = HordeProcessState.WAITING_FOR_JOB
        if due:
            self._sync_reported_vram()

    def _begin_service_lane_pause(self, process_id: int, owner: PauseOwner) -> None:
        """Record a lane pause the lifecycle just took and start its process exit."""
        self.service_lane_pauses.append((self.tick, self.now, process_id, owner))
        self._schedule_service_lane_exit(process_id)

    def _bring_service_lane_back(self, process_id: int) -> None:
        """Return a restored lane's process to the map under a new launch, as the lifecycle's restart does."""
        self._service_lane_exits_at.pop(process_id, None)
        retired = self._retired_service_lanes.pop(process_id, None)
        if retired is not None:
            retired.process_launch_identifier += 1
            self._process_map[process_id] = retired
        self._sync_reported_vram()

    def _pause_post_process_lane(self, *, owner: PauseOwner) -> bool:
        """The lifecycle's post-processing pause over this world's lane."""
        if self._lifecycle.is_post_process_gpu_paused is True or _POST_PROCESS_LANE_ID not in self._process_map:
            return False
        self._lifecycle.is_post_process_gpu_paused = True
        self._begin_service_lane_pause(_POST_PROCESS_LANE_ID, owner)
        return True

    def _restore_post_process_lane(self, *, owner: PauseOwner) -> bool:
        """The lifecycle's post-processing restore over this world's lane."""
        if self._lifecycle.is_post_process_gpu_paused is not True:
            return False
        self._lifecycle.is_post_process_gpu_paused = False
        self._bring_service_lane_back(_POST_PROCESS_LANE_ID)
        return True

    def _pause_utilities_lane(self, *, owner: PauseOwner) -> bool:
        """The lifecycle's image-utilities pause over this world's lane."""
        if self._lifecycle.is_utilities_gpu_paused is True or _UTILITIES_LANE_ID not in self._process_map:
            return False
        self._lifecycle.is_utilities_gpu_paused = True
        self._begin_service_lane_pause(_UTILITIES_LANE_ID, owner)
        return True

    def _restore_utilities_lane(self, *, owner: PauseOwner) -> bool:
        """The lifecycle's image-utilities restore over this world's lane."""
        if self._lifecycle.is_utilities_gpu_paused is not True:
            return False
        self._lifecycle.is_utilities_gpu_paused = False
        self._bring_service_lane_back(_UTILITIES_LANE_ID)
        return True

    def pause_safety_on_gpu(self, *, owner: PauseOwner) -> bool:
        """Take the safety context off the card for ``owner``, returning whether this call did it.

        Mirrors the lifecycle's single-owner pause: a context already off the card is not paused twice, and the
        owner is recorded so only that owner's restore can bring it back.
        """
        if self.safety_is_off_gpu() or self._safety_transition_until is not None:
            return False
        self._lifecycle.is_safety_gpu_paused = True
        self._lifecycle.safety_pause_owner = owner
        self.safety_pause_events.append((self.tick, self.now, owner))
        if self.service_lane_exit_seconds is not None:
            self._schedule_service_lane_exit(_SAFETY_PROCESS_ID)
        self._begin_safety_placement_transition()
        self._sync_reported_vram()
        return True

    def restore_safety_on_gpu(self, *, owner: PauseOwner) -> bool:
        """Put the safety context back on the card for ``owner``, returning whether this call did it."""
        if not self.safety_is_off_gpu() or self._lifecycle.safety_pause_owner is not owner:
            return False
        if self._safety_transition_until is not None:
            return False
        self._lifecycle.is_safety_gpu_paused = False
        self._lifecycle.safety_pause_owner = None
        self.safety_restore_events.append((self.tick, self.now))
        self._service_lane_exits_at.pop(_SAFETY_PROCESS_ID, None)
        self._begin_safety_placement_transition()
        self._sync_reported_vram()
        return True

    def _begin_safety_placement_transition(self) -> None:
        """Open the rebuild window one placement flip costs, if the row models one at all."""
        if self.safety_readiness_seconds <= 0:
            return
        self._safety_transition_until = self.now + self.safety_readiness_seconds
        self._lifecycle.safety_placement_transition_pending = True

    def _advance_safety_placement_transition(self) -> None:
        """Close the rebuild window once the replacement safety process has had time to reach readiness."""
        until = self._safety_transition_until
        if until is None or self.now < until:
            return
        self._safety_transition_until = None
        self._lifecycle.safety_placement_transition_pending = False
        self.safety_readiness_events.append((self.tick, self.now))
        self._sync_reported_vram()

    def safety_readiness_latency_seconds(self) -> float:
        """What the lifecycle reports one placement flip costs, floored the way the real manager floors it."""
        return max(self.safety_readiness_seconds, SAFETY_READINESS_LATENCY_FLOOR_SECONDS)

    def card_committed_mb(self, device_index: int) -> float:
        """Everything charged to one card: its contexts, weights, activation and any post-processing chain.

        Unclamped, so a card committed past its total reports by how much.
        """
        held = sum(
            charge_mb
            for charges in (
                self._resident_mb,
                self._transient_mb,
                self._held_component_mb,
                self._unretained_component_mb,
                self._encode_staging_mb,
                self._post_process_chain_mb,
                self._support_resident_mb,
            )
            for lane_id, charge_mb in charges.items()
            if self._card_of(lane_id) == device_index
        )
        foreign_mb = self._foreign_vram_mb.get(device_index, 0.0)
        return self._context_charge_mb(device_index) + held + foreign_mb

    def card_free_mb(self, device_index: int) -> float:
        """The truthful device-free reading for one card: its total less its contexts, weights and activation.

        The sampling activation term is what makes a crater representable: weights are a persistent tenant a
        static fit can price ahead of time, while a sampling window adds gigabytes for its own duration only,
        and it is the sum of the two across concurrent slots that reaches a paging cliff. Only the tenants
        charged to this card count, so work on a sibling card neither consumes this card's room nor excuses it.
        """
        return max(0.0, self._card_totals[device_index] - self.card_committed_mb(device_index))

    def _sample_card_overcommit(self) -> None:
        """Record every card whose tenants exceed its total at this instant."""
        for device_index, total_mb in self._card_totals.items():
            over_mb = self.card_committed_mb(device_index) - total_mb
            if over_mb > 0.0:
                self.card_overcommits.append((self.tick, device_index, over_mb))

    def device_free_mb(self, device_index: int | None = None) -> float:
        """The truthful device-free reading for ``device_index``, or the tightest card's when none is named.

        The scheduler is handed this as its per-card measured reading. An unkeyed read answers with the
        lowest card, which is the figure a floor is about; on a single-card row it is that one card, so every
        such read is the whole-pool reading it was before the ledger was keyed.
        """
        if device_index is None:
            return min(self.card_free_mb(index) for index in self._card_totals)
        return self.card_free_mb(device_index)

    def parent_device_free_mb(self, device_index: int | None = None) -> float | None:
        """The parent's reading of a card's free VRAM, or None where it has none.

        With a device reading this is the truthful figure. Without one it is what the manager's reader forms
        from the lanes' published reports for a card its device read never answers for, so a row with no
        device reading prices against the same figure a worker on such a card does.
        """
        if device_index is None:
            readings = [self.parent_reading(index) for index in self._card_totals]
            known = [reading.free_mb for reading in readings if reading is not None]
            return min(known) if known else None
        reading = self.parent_reading(device_index)
        return None if reading is None else reading.free_mb

    def parent_reading(self, device_index: int) -> DeviceMemoryReading | None:
        """The parent's memory reading of one card, with the provenance a worker on such a card records."""
        if self.parent_device_reading:
            return nvml_reading(free_mb=self.card_free_mb(device_index), total_mb=self._card_totals[device_index])
        if self.child_report_platform is None:
            return None
        return child_reported_reading(
            reported_free_mb=self._process_map.get_free_vram_mb(device_index=device_index),
            reported_total_mb=self._process_map.get_reported_total_vram_mb(device_index=device_index),
            committed_mb=self._process_map.committed_vram_mb(
                context_constant_mb=self._scheduler.resolved_context_constant_mb(),
                device_index=device_index,
            ),
            platform=self.child_report_platform,
        )

    def _actual_charge_mb(self, predicted_mb: float) -> float:
        """What a charge the scheduler priced at ``predicted_mb`` really costs the card.

        The undershoot factor is the whole of the difference, so a world left at its default charges exactly
        what the forecast said and every existing row's arithmetic is unchanged.
        """
        return predicted_mb * self.footprint_undershoot

    def _model_class(self, name: str) -> _ModelClass | None:
        """Resolve a model class from its reference name, the classes this row serves before every known one.

        A class passed in ``extra_model_classes`` is served like the pool's own, so it resolves, and is charged
        its weights, without being listed among the module's known classes.
        """
        for model in self._model_classes:
            if model.name == name:
                return model
        return _model_by_name(name)

    def _job_weights_mb(self, job: ImageGenerateJobPopResponse) -> float:
        """The resident weights (MB) ``job`` costs the card before any undershoot, from the truth hook or its class."""
        if self.true_footprint_mb is not None:
            return self.true_footprint_mb(job)[0]
        model_class = self._model_class(job.model or "")
        return model_class.weights_mb if model_class is not None else 0.0

    @staticmethod
    def _dispatched_device_truth_mb(lane: HordeProcessInfo) -> float | None:
        """The device-free figure the last inference dispatch to ``lane`` carried, or None when it carried none.

        Taken from the control message the scheduler handed the lane's pipe, which is the same object a real
        child unpickles, so the world's clamp is driven by the field production populates.
        """
        pipe: object = lane.pipe_connection
        assert isinstance(pipe, Mock), "the world's lanes send through a recording pipe"
        for call in reversed(pipe.send.call_args_list):
            message = call.args[0] if call.args else None
            if isinstance(message, HordeInferenceControlMessage):
                return message.device_free_mb
        return None

    def _lane_charge_mb(self, lane_id: int) -> float:
        """What one lane holds on the card: weights, live activation, components, any staged encode or chain."""
        return (
            self._resident_mb.get(lane_id, 0.0)
            + self._transient_mb.get(lane_id, 0.0)
            + self._held_component_mb.get(lane_id, 0.0)
            + self._unretained_component_mb.get(lane_id, 0.0)
            + self._encode_staging_mb.get(lane_id, 0.0)
            + self._post_process_chain_mb.get(lane_id, 0.0)
            + self._support_resident_mb.get(lane_id, 0.0)
        )

    def _lane_weight_set_mb(self, lane_id: int) -> float:
        """Return the model weights one lane holds on the card, without its activation, decode spike or chain.

        The figure hordelib's job profiler reads as the resident weights: every model ComfyUI holds loaded, which
        includes the support components, a held component and an encoder still staged beside the checkpoint.
        """
        return (
            self._resident_mb.get(lane_id, 0.0)
            + self._held_component_mb.get(lane_id, 0.0)
            + self._unretained_component_mb.get(lane_id, 0.0)
            + self._encode_staging_mb.get(lane_id, 0.0)
            + self._support_resident_mb.get(lane_id, 0.0)
        )

    def _child_believed_free_mb(self, lane_id: int, job_id: str) -> float:
        """How much free VRAM the child on ``lane_id`` believes the card has while serving ``job_id``.

        Its own view is the truth plus whatever the process-local reading overstates. When its dispatch
        included the parent's device reading, that reading caps the view: the child ages it by its own growth
        since the dispatch (the only allocations it can account for) and takes the lower of the two, which is
        what keeps a shortfall computed against the device rather than against the process. Under the lease a
        grant's figure replaces the dispatch reading and the growth is counted from the grant.
        """
        believed = self.card_free_mb(self._card_of(lane_id)) + self.child_free_view_lie_mb
        dispatch_truth = self._dispatch_device_truth_mb.get(job_id)
        if dispatch_truth is not None:
            own_growth = self._lane_charge_mb(lane_id) - self._lane_charge_at_dispatch.get(job_id, 0.0)
            believed = min(believed, dispatch_truth - own_growth)
        return max(0.0, believed)

    def _child_admit_charge(
        self,
        *,
        lane_id: int,
        job_id: str,
        model: str,
        charge_mb: float,
        weight_load: bool,
        activation: bool = False,
    ) -> float:
        """Let the child on ``lane_id`` relieve a charge its believed free does not cover, and say what it commits.

        The child's executor allocates by shortfall: before a load or a sampling window it compares what the
        allocation needs (plus a device margin, so a load that only just fits does not leave the card at zero)
        against what it believes is free, and gives back as much of what *it* holds as the comparison asks for.
        What it can give is a checkpoint it is still carrying for an earlier job, part of the running job's own
        weights, which it can leave in host RAM and stream at a sampling cost, and under ``partial_loads`` the
        lane's support components. A child whose believed free runs ahead of the card computes no shortfall at
        all. It gives nothing back and allocates anyway, which commits the card past what it has.

        ``activation`` marks the job's sampling activation, which ComfyUI's sampling load funds by freeing the
        process's other models before it partially unloads the diffusion model it is about to sample with.

        Returns:
            The megabytes the child actually commits for this charge, which is short of ``charge_mb`` by
            whatever of a weight load it decided to leave in host RAM.
        """
        if not self.closed_loop:
            return charge_mb
        committed_mb = self._child_relieve_charge(
            lane_id=lane_id,
            job_id=job_id,
            model=model,
            charge_mb=charge_mb,
            weight_load=weight_load,
            activation=activation,
        )
        card_free_mb = self.card_free_mb(self._card_of(lane_id))
        if committed_mb > card_free_mb:
            self.child_overcommits.append(
                f"tick {self.tick}: lane {lane_id} committed {committed_mb:.0f}MB to a card with "
                f"{card_free_mb:.0f}MB really free, believing it had "
                f"{self._child_believed_free_mb(lane_id, job_id):.0f}MB",
            )
        return committed_mb

    def _child_relieve_charge(
        self,
        *,
        lane_id: int,
        job_id: str,
        model: str,
        charge_mb: float,
        weight_load: bool,
        activation: bool = False,
    ) -> float:
        """Run the child's shortfall relief for one charge and return what it commits after relieving."""
        believed_free_mb = self._child_believed_free_mb(lane_id, job_id)
        margin_mb = self._load_margin_mb(job_id) if weight_load else _CHILD_FREE_MARGIN_MB
        load_window = self.job_windows.get(job_id) if weight_load else None
        if load_window is not None:
            load_window.load_charge_mb = charge_mb
            load_window.load_believed_free_mb = believed_free_mb
            load_window.load_card_free_mb = self.card_free_mb(self._card_of(lane_id))
            load_window.load_margin_mb = margin_mb
        shortfall_mb = (charge_mb + margin_mb) - believed_free_mb
        if shortfall_mb <= 0.0:
            return charge_mb

        # A load the worker does not force is sized by ComfyUI's partial load, which evicts nothing else the
        # process holds, so it goes only into what the child believes is free less the margin.
        keeps_process_residents = weight_load and self.partial_loads and self._skips_force_load(model)
        stale_model = self._resident_model.get(lane_id)
        if not keeps_process_residents and stale_model is not None and stale_model != model:
            freed_mb = self._resident_mb.pop(lane_id, 0.0)
            self._resident_model.pop(lane_id, None)
            entry = self._model_map.root.get(stale_model)
            if entry is not None and entry.process_id == lane_id:
                self._model_map.root.pop(stale_model, None)
            self._sync_reported_vram()
            self.child_shortfall_frees.append(
                f"tick {self.tick}: lane {lane_id} returned {freed_mb:.0f}MB of {stale_model} toward a "
                f"{shortfall_mb:.0f}MB shortfall",
            )
            shortfall_mb = (charge_mb + margin_mb) - self._child_believed_free_mb(lane_id, job_id)
            if shortfall_mb <= 0.0:
                return charge_mb

        frees_support_first = self.partial_loads and (
            (weight_load and not keeps_process_residents) or (activation and not weight_load)
        )
        if frees_support_first:
            # A forced full load, and the sampling load that funds an activation, free the process's other
            # models first, the encode's support components among them, before giving up any diffusion weights.
            support_freed_mb = min(shortfall_mb, self._support_resident_mb.get(lane_id, 0.0))
            if support_freed_mb > 0.0:
                self._release_support_components(lane_id, support_freed_mb)
                if activation:
                    activation_window = self.job_windows.get(job_id)
                    if activation_window is not None:
                        activation_window.activation_support_released_mb += support_freed_mb
                self.child_shortfall_frees.append(
                    f"tick {self.tick}: lane {lane_id} returned {support_freed_mb:.0f}MB of support components "
                    f"toward a {shortfall_mb:.0f}MB shortfall {'sampling' if activation else 'loading'} {model}",
                )
                shortfall_mb = (charge_mb + margin_mb) - self._child_believed_free_mb(lane_id, job_id)
                if shortfall_mb <= 0.0:
                    return charge_mb

        # Nothing else on this lane belongs to another job, so what is left to give is part of the running
        # job's own weights: a weight load brings less of the checkpoint onto the card, and an activation
        # (which cannot be streamed) is funded by returning weights the load already committed.
        if weight_load:
            offloaded_mb = min(shortfall_mb, charge_mb)
            self._offloaded_mb[lane_id] = self._offloaded_mb.get(lane_id, 0.0) + offloaded_mb
            if load_window is not None:
                load_window.load_offloaded_mb = offloaded_mb
            self.child_shortfall_frees.append(
                f"tick {self.tick}: lane {lane_id} left {offloaded_mb:.0f}MB of {model} in host RAM rather than "
                f"charge a {shortfall_mb:.0f}MB shortfall to the card",
            )
            return charge_mb - offloaded_mb
        if self._evict_granted_resident(lane_id, shortfall_mb, model=model):
            return charge_mb
        offloaded_mb = min(shortfall_mb, self._resident_mb.get(lane_id, 0.0))
        if offloaded_mb > 0.0:
            self._resident_mb[lane_id] = self._resident_mb.get(lane_id, 0.0) - offloaded_mb
            self._offloaded_mb[lane_id] = self._offloaded_mb.get(lane_id, 0.0) + offloaded_mb
            self._sync_reported_vram()
            self.child_shortfall_frees.append(
                f"tick {self.tick}: lane {lane_id} returned {offloaded_mb:.0f}MB of {model}'s own weights to "
                f"fund a {charge_mb:.0f}MB activation",
            )
        return charge_mb

    def _skips_force_load(self, model: str) -> bool:
        """Return whether the worker tells hordelib not to force-load ``model``'s diffusion weights.

        ComfyUI sizes a partial load for such a model from free VRAM and evicts nothing else the process holds.
        The set is the worker's own outside low-memory mode, which the world does not model.
        """
        model_class = self._model_class(model)
        return model_class is not None and model_class.baseline in FORCE_LOAD_SKIP_BASELINES

    def _load_margin_mb(self, job_id: str) -> float:
        """Return the free VRAM (MB) the child's weight load for ``job_id`` keeps clear.

        Under ``partial_loads`` a grant that had an activation reserve raises ComfyUI's memory estimate to it,
        so the partial load leaves the reserve standing, and hordelib's overflow check charges it beside a forced
        load. The child's margin is the floor either way.
        """
        if not self.partial_loads:
            return _CHILD_FREE_MARGIN_MB
        return max(_CHILD_FREE_MARGIN_MB, self._granted_sampling_reserve_mb.get(job_id, 0.0))

    def _release_support_components(self, lane_id: int, release_mb: float) -> None:
        """Take ``release_mb`` of ``lane_id``'s support components off the card."""
        remaining = self._support_resident_mb.get(lane_id, 0.0) - release_mb
        if remaining > 1.0:
            self._support_resident_mb[lane_id] = remaining
        else:
            self._support_resident_mb.pop(lane_id, None)
        self._sync_reported_vram()

    def _evict_granted_resident(self, lane_id: int, shortfall_mb: float, *, model: str) -> bool:
        """Free the whole of ``lane_id``'s device copy when nothing but its own weights can cover a shortfall.

        The point the lane has nothing left to give but the checkpoint it is running on, which is where the
        grant stops meaning anything: the grant suppresses the worker's own end-of-job evictor and nothing
        else, and the requirement ComfyUI frees against here is unbounded, so what comes back is the whole
        copy rather than the shortfall's worth of it. The parent's record is deliberately left exactly as it
        was, which is the whole subject: nothing the parent measures separates a slot whose weights are still
        there from one whose are not, so the record stands until the child says otherwise.

        Returns:
            True when the copy was freed, so the caller skips the partial offload it would otherwise do.
        """
        if not self.child_evicts_granted_resident or shortfall_mb <= 0.0:
            return False
        freed_mb = self._resident_mb.pop(lane_id, 0.0)
        if freed_mb <= 0.0:
            return False
        self._resident_model.pop(lane_id, None)
        self._offloaded_mb[lane_id] = self._offloaded_mb.get(lane_id, 0.0) + freed_mb
        self._granted_resident_evicted.add(lane_id)
        self.child_granted_resident_evictions.append(
            f"tick {self.tick}: lane {lane_id} freed its whole {freed_mb:.0f}MB copy of {model} against a "
            f"{shortfall_mb:.0f}MB shortfall, keeping nothing the grant covered",
        )
        self._sync_reported_vram()
        return True

    def _sync_reported_vram(self) -> None:
        """Publish the derived card state through the children's VRAM reports, as a live worker would.

        Each lane's allocator reservation is everything the world charges it, a staged job's encode working
        set included. A child keeps its text encoder on the device through the wait for clearance, unless
        ``text_encoder_released_before_wait`` releases it, and reports that reservation like any other.
        Clearance nets it from the staged job's price on that premise.
        The world reports every tick, where a child reports every ``MEMORY_REPORT_INTERVAL_SECONDS``, so a
        lane staged for less than one interval is read here at a reservation production would still show
        at its pre-staging figure.
        """
        publish_ram = self.host_ram is not None and (
            self._ram_reported_at is None or self.now - self._ram_reported_at >= self.ram_report_interval_seconds
        )
        context_shares = self._context_report_shares() if self.lane_reports_carry_context else {}
        context_constant_mb = self._scheduler.resolved_context_constant_mb() if context_shares else 0.0
        for lane in self._process_map.values():
            if self.host_ram is not None:
                ledger = self.host_ram
                ledger.private_mb.setdefault(lane.process_id, 1100.0)
                ledger.transients_mb[lane.process_id] = 600.0 if lane.is_process_busy() else 0.0
                ledger.trim_cache()
            if self.host_ram is not None and publish_ram:
                ledger = self.host_ram
                lane.ram_usage_bytes = int(ledger.rss_mb(lane.process_id) * 1024 * 1024)
                lane.ram_private_bytes = int(ledger.private_mb[lane.process_id] * 1024 * 1024)
                lane.report_sampled_at = self.now
                occupancy = next((row for row in self._occupancy.values() if row.lane_id == lane.process_id), None)
                if occupancy is not None:
                    duration = occupancy.sample_until - occupancy.sample_from
                    progress = (self.now - occupancy.sample_from) / max(0.001, duration)
                    lane.last_heartbeat_percent_complete = max(0.0, min(100.0, 100.0 * progress))
            if lane.process_id in self._ram_held_checkpoint_lanes:
                lane.held_components = self._ram_held_checkpoint_report(lane)
            total_mb = self._card_totals[lane.device_index]
            lane.total_vram_mb = int(total_mb)
            reported_free_mb = self.card_free_mb(lane.device_index)
            if not self.parent_device_reading and self.child_report_platform == "win32":
                # A process-local view still counts memory the card no longer has as free.
                reported_free_mb = min(total_mb, reported_free_mb + self.child_free_view_lie_mb)
            lane.vram_usage_mb = int(total_mb - reported_free_mb)
            reported_mb = self._lane_charge_mb(lane.process_id)
            if (
                lane.process_id == _SAFETY_PROCESS_ID
                and self.service_lane_exit_seconds is not None
                and self._safety_context_on_card()
            ):
                # Safety's classifier weights sit beside its context, and a live safety child reports them.
                reported_mb += SAFETY_GPU_LOAD_CHARGE_MB - _MARGINAL_CONTEXT_MB
            elif (
                lane.process_id == _SAFETY_PROCESS_ID
                and self.safety_check_growth_mb is not None
                and self._safety_context_on_card()
            ):
                # The same report, taken against the context figure the parent subtracts when it prices a
                # check, plus the growth of a check in flight.
                reported_mb += SAFETY_GPU_LOAD_CHARGE_MB - self._scheduler.resolved_context_constant_mb()
                reported_mb += self._safety_check_growth_on_card_mb()
            if lane.process_id in context_shares:
                # Safety's weights are inside its context share, so its tenant-only report is rebuilt here.
                reported_mb = (
                    self._lane_charge_mb(lane.process_id) + context_shares[lane.process_id] - context_constant_mb
                )
            lane.process_reserved_mb = int(max(0.0, reported_mb))
            # An inference lane's high-water is its job's sampling peak, as in the child's footprint report. The
            # allocator never holds the CUDA context, so the context share a per-process reservation carries stays
            # out. So does the decode tail's spike, which the parent would otherwise learn as a sampling figure
            # under the job's key.
            peak_mb = (
                self._lane_charge_mb(lane.process_id) - self._lane_decode_charged_mb(lane.process_id)
                if lane.process_type is HordeProcessType.INFERENCE
                else reported_mb
            )
            self._lane_peak_mb[lane.process_id] = max(self._lane_peak_mb.get(lane.process_id, 0.0), peak_mb)
        if self.host_ram is not None and publish_ram:
            self._ram_reported_at = self.now

    def _lane_decode_charged_mb(self, lane_id: int) -> float:
        """Return the decode spike (MB) the card currently charges ``lane_id`` for its job's decode tail."""
        return sum(
            occupancy.decode_charged_mb for occupancy in self._occupancy.values() if occupancy.lane_id == lane_id
        )

    def _context_report_shares(self) -> dict[int, float]:
        """Return, per process the parent's committed ledger counts, its share of its card's context charge.

        Each process's own context as :meth:`_context_charge_mb` charges it, and the remainder of the card's
        charge on the lowest-id inference lane (the lowest-id process where the card has no inference lane), so
        the shares on a card sum to its context charge exactly.
        """
        shares: dict[int, float] = {}
        for device_index in self._card_totals:
            counted = [
                process
                for process in self._process_map.values()
                if process.device_index == device_index
                and process.last_process_state
                not in (HordeProcessState.PROCESS_ENDING, HordeProcessState.PROCESS_ENDED)
                and process.process_id not in self._lane_starts_until
            ]
            if not counted:
                continue
            card_shares: dict[int, float] = {}
            for process in counted:
                process_id = process.process_id
                if process_id == _SAFETY_PROCESS_ID:
                    on_card = (
                        self._service_contexts
                        and self._safety_card_index == device_index
                        and self._safety_context_on_card()
                    )
                    own_mb = 0.0
                    if on_card:
                        own_mb = SAFETY_GPU_LOAD_CHARGE_MB + self._safety_check_growth_on_card_mb()
                        if self._safety_transition_until is not None:
                            own_mb += self.safety_load_transient_mb
                elif process_id == _POST_PROCESS_LANE_ID:
                    on_card = self._service_contexts and self._service_lane_on_card(_POST_PROCESS_LANE_ID)
                    own_mb = _MARGINAL_CONTEXT_MB if on_card else 0.0
                elif process_id == _UTILITIES_LANE_ID:
                    own_mb = _MARGINAL_CONTEXT_MB if self._service_contexts else 0.0
                else:
                    own_mb = _MARGINAL_CONTEXT_MB
                card_shares[process_id] = own_mb
            inference_ids = [
                process.process_id for process in counted if process.process_type == HordeProcessType.INFERENCE
            ]
            carrier = min(inference_ids) if inference_ids else min(card_shares)
            card_shares[carrier] += self._context_charge_mb(device_index) - sum(card_shares.values())
            shares.update(card_shares)
        return shares

    def _report_load_completion(self, lane: HordeProcessInfo) -> None:
        """Send the memory report a child sends as a preload completes, carrying the load's private peak."""
        if self.host_ram is None:
            return
        private_mb = self.host_ram.private_mb.get(lane.process_id, 1100.0)
        self._process_map.on_memory_report(
            process_id=lane.process_id,
            ram_usage_bytes=int(self.host_ram.rss_mb(lane.process_id) * 1024 * 1024),
            ram_private_bytes=int(private_mb * 1024 * 1024),
            ram_private_peak_bytes=int((private_mb + _SIM_LOAD_PEAK_OVER_SETTLED_MB) * 1024 * 1024),
            vram_usage_mb=lane.vram_usage_mb,
            total_vram_mb=lane.total_vram_mb,
            process_reserved_mb=lane.process_reserved_mb,
            process_allocated_mb=lane.process_allocated_mb,
            process_peak_reserved_mb=lane.process_peak_reserved_mb,
            process_aimdo_mb=lane.process_aimdo_mb,
            report_sampled_at=self.now,
            held_components=lane.held_components,
        )

    def _publish_memory_reports(self) -> None:
        """Send each inference lane's memory report through the dispatcher, once per tick.

        The report carries what a child's reporter thread sends: its allocator reservation and live allocation
        (equal here, the world has no cache), its high-water since the previous report, and the card's
        figures. A lane whose model or load state changed since its last report first anchors the dispatcher's
        residency settle window, as the child's model-state message would have. With
        ``child_reports_card_sized_peaks`` a sampling lane's high-water is the card's total. A row that did not
        opt into ``learned_footprints`` publishes nothing, and its scheduler prices from the seeds alone.
        """
        if not self.learned_footprints:
            return
        for lane in self._process_map.values():
            reports_chain = (
                lane.process_type is HordeProcessType.POST_PROCESS and self.post_process_chain_estimate_mb is not None
            )
            if lane.process_type is not HordeProcessType.INFERENCE and not reports_chain:
                continue
            model_info = self._model_map.root.get(lane.loaded_horde_model_name or "")
            model_state = (lane.loaded_horde_model_name, model_info.horde_model_load_state if model_info else None)
            if self._lane_model_state_seen.get(lane.process_id) != model_state:
                self._lane_model_state_seen[lane.process_id] = model_state
                self._dispatcher._last_model_load_change_at[lane.process_id] = self.now
            reserved_mb = lane.process_reserved_mb or 0
            # A lane holding its checkpoint in host RAM still has a context and a text encoder on the device,
            # which is what its allocator reports; the world's ledger does not charge that small tenancy.
            allocated_mb = reserved_mb or (_STAGED_LANE_ALLOCATED_MB if lane.process_id in self._staged_mb else 0)
            peak_mb = self._lane_peak_mb.pop(lane.process_id, float(reserved_mb))
            if self.child_reports_card_sized_peaks and lane.is_process_busy():
                peak_mb = self._card_totals[lane.device_index]
            self._dispatcher._handle_memory_report(
                HordeProcessMemoryMessage(
                    process_id=lane.process_id,
                    process_launch_identifier=lane.process_launch_identifier,
                    info="Memory report",
                    ram_usage_bytes=lane.ram_usage_bytes,
                    ram_private_bytes=lane.ram_private_bytes,
                    vram_usage_mb=lane.vram_usage_mb,
                    vram_total_mb=lane.total_vram_mb,
                    process_reserved_mb=reserved_mb,
                    process_allocated_mb=int(allocated_mb),
                    process_peak_reserved_mb=int(peak_mb),
                    sampled_at=self.now,
                    held_components=lane.held_components,
                ),
            )

    # -- seeding ------------------------------------------------------------------------------------------

    def seed_resident(self, lane_id: int, model: _ModelClass, *, in_vram: bool) -> None:
        """Place ``model`` on ``lane_id`` as a resident (VRAM) or staged (RAM) copy."""
        lane = self._process_map[lane_id]
        if self.host_ram is not None:
            checkpoint, private = self._host_model_ram(model)
            self.host_ram.stage(lane_id, model.name, checkpoint, private)
        lane.loaded_horde_model_name = model.name
        lane.last_process_state = HordeProcessState.PRELOADED_MODEL
        self._model_map.update_entry(
            model.name,
            load_state=ModelLoadState.LOADED_IN_VRAM if in_vram else ModelLoadState.LOADED_IN_RAM,
            process_id=lane_id,
        )
        if in_vram:
            self._resident_mb[lane_id] = self._actual_charge_mb(model.weights_mb)
            self._resident_model[lane_id] = model.name
        else:
            self._staged_mb[lane_id] = self._actual_charge_mb(model.weights_mb)
            self._staged_model[lane_id] = model.name
        self._sync_reported_vram()

    def seed_held_components(self, lane_id: int, held_component_mb: float) -> None:
        """Give ``lane_id`` device-warm component weights it holds between jobs.

        The tenancy an idle lane carries when the component cache keeps its entries on the device rather than
        paging them to host RAM. It belongs to no job, so no dispatch's footprint includes it and no job
        boundary returns it; only an unload the parent actuates on this lane does. The lane also reports it,
        which is the parent's only view of what a slot holds beyond its checkpoint.
        """
        self._held_component_mb[lane_id] = held_component_mb
        lane = self._process_map[lane_id]
        lane.held_components = [
            HeldComponentSnapshot(
                kind="unet",
                identity=f"held-component-lane-{lane_id}",
                approx_ram_mb=held_component_mb,
            ),
        ]
        self._sync_reported_vram()

    def seed_ram_held_checkpoint(self, lane_id: int) -> None:
        """Have ``lane_id`` report its seated checkpoint as a held component that lives in host RAM.

        What a pooled monolithic lane reports between jobs: the checkpoint entry, sized by its RAM pages, with
        nothing of it on the device. The report follows whichever model the lane holds, and no VRAM is charged
        for it, so a fit that reads the report as device memory is pricing room the card still has.
        """
        self._ram_held_checkpoint_lanes.add(lane_id)
        self._sync_reported_vram()

    def seed_served_vram_unload(self, lane_id: int) -> None:
        """Have ``lane_id`` idle with its model in RAM after a VRAM unload whose flag the parent still holds.

        The lane must already hold its model in RAM (``seed_resident(..., in_vram=False)``). It waits for a job,
        and its ``UNLOAD_MODELS_FROM_VRAM`` flag stands, as production keeps it until the slot materialises VRAM
        again.
        """
        lane = self._process_map[lane_id]
        lane.last_process_state = HordeProcessState.WAITING_FOR_JOB
        lane.last_control_flag = HordeControlFlag.UNLOAD_MODELS_FROM_VRAM
        self._unload_served.add(lane_id)

    def seed_unretained_components(self, lane_id: int, component_mb: float) -> None:
        """Leave ``component_mb`` of split text-encoder and VAE entries on ``lane_id``'s device.

        The tenancy of a lane whose retained model the parent has since unloaded to RAM (see
        ``_unretained_component_mb``). The lane reports it as live allocation and not as held components, so
        the parent sees a reservation with no cache in it and a model that is not on the device.
        """
        self._unretained_component_mb[lane_id] = component_mb
        self._sync_reported_vram()

    def _ram_held_checkpoint_report(self, lane: HordeProcessInfo) -> list[HeldComponentSnapshot] | None:
        """The held-component report of a lane whose seated checkpoint sits in host RAM, or None when empty."""
        model = self._model_class(lane.loaded_horde_model_name or "")
        if model is None:
            return None
        checkpoint_mb, _private_mb = self._host_model_ram(model)
        return [HeldComponentSnapshot(kind=CHECKPOINT_KIND, identity=model.name, approx_ram_mb=checkpoint_mb)]

    async def pop(self, job: ImageGenerateJobPopResponse) -> None:
        """Record a popped job, exactly as the pop path hands one to the tracker."""
        if job.id_ is not None:
            self.popped_at[str(job.id_)] = self.now
        await track_popped_job_async(self._job_tracker, job, time_popped=self.now)
        if job.id_ is not None:
            for lora in job.payload.loras or []:
                self._job_tracker.record_aux_present(job.id_, lora.name, is_version=bool(lora.is_version), is_ti=False)
            for ti in job.payload.tis or []:
                self._job_tracker.record_aux_present(job.id_, ti.name, is_version=False, is_ti=True)
            self._job_tracker.mark_job_aux_prepared_if_ready(job.id_)

    # -- intake -------------------------------------------------------------------------------------------

    def advertised_models(self) -> frozenset[str]:
        """The models the worker would ask the horde for right now.

        Two of the popper's stages are modelled here, in its order: the large-model governor (only when a row
        sets its durations) and then the residency's claim over the offer, each through the pure stage the
        popper runs over the accessors it reads. The other narrowings are the pop suite's subject. An empty
        result is a pop the popper would skip.
        """
        offered = self._apply_large_model_pop_limits(frozenset(model.name for model in self._model_classes))
        if not offered:
            return offered
        return offer_under_pop_claim(offered, claim=self._scheduler.whole_card_pop_claim())

    def _is_large_model(self, model_name: str | None) -> bool:
        """Return whether a model is in the very-large tier the popper's limiters govern, by its class's baseline."""
        if model_name is None:
            return False
        model = self._model_class(model_name)
        return is_extra_large_model(model_name, str(model.baseline) if model is not None else None)

    def _large_models_loaded_or_queued(self) -> frozenset[str]:
        """Return the very-large models a lane holds or the tracker has pending, as the popper reads them."""
        in_play = {
            lane.loaded_horde_model_name
            for lane in self._process_map.values()
            if self._is_large_model(lane.loaded_horde_model_name)
        }
        in_play.update(
            job.model for job in self._job_tracker.jobs_pending_inference if self._is_large_model(job.model)
        )
        return frozenset(model for model in in_play if model is not None)

    def _apply_large_model_pop_limits(self, models: frozenset[str]) -> frozenset[str]:
        """Return ``models`` less the very-large ones the popper's switch throttle and re-entry cooldown withhold.

        The governor is evaluated on the world clock, so its windows mean simulated seconds. A run that sets
        neither duration never evaluates the two limits, as the popper skips them at zero durations. The paced
        return runs first when the row sets ``low_earning_return_seconds``, as the popper runs it first.
        """
        models = self._apply_low_earning_pacing(models)
        if self.large_model_switch_min_seconds <= 0 and self.large_model_reentry_cooldown_seconds <= 0:
            return models
        released_copies = self._scheduler.released_teardown_copies()
        decision = self._large_model_pop_governor.evaluate(
            candidate_large_models=frozenset(model for model in models if self._is_large_model(model)),
            incumbent_large_models=self._large_models_loaded_or_queued(),
            released_teardown_incumbents=released_teardown_incumbents(
                released_copies,
                loaded_model_by_process_id={
                    lane.process_id: lane.loaded_horde_model_name for lane in self._process_map.values()
                },
                queued_models=(job.model for job in self._job_tracker.jobs_pending_inference),
                is_large_model=self._is_large_model,
            ),
            teardown_releases=large_teardown_releases(released_copies, is_large_model=self._is_large_model),
            residency_active=self._scheduler.is_whole_card_residency_active(),
            now=self.now,
            switch_min_seconds=self.large_model_switch_min_seconds,
            reentry_cooldown_seconds=self.large_model_reentry_cooldown_seconds,
            idle_escape=self._job_tracker.num_jobs_total == 0,
        )
        if not decision.withheld:
            return models
        self.large_model_withholds[self.tick] = decision
        return models.difference(decision.withheld)

    def _apply_low_earning_pacing(self, models: frozenset[str]) -> frozenset[str]:
        """Return ``models`` less the ones the governor's paced return keeps out, over the popper's two inputs.

        The withheld model and the exemption come from the scheduler, as the popper's providers read them, and the
        models with work from the tracker. Without ``low_earning_return_seconds`` nothing is evaluated.
        """
        if self.low_earning_return_seconds is None:
            return models
        governor = self._large_model_pop_governor
        decision = governor.evaluate_pacing(
            withheld_claim_model=self._scheduler.withheld_pop_claim_model(),
            models_with_work=frozenset(
                job.model for job in self._job_tracker.jobs_pending_inference if job.model is not None
            ),
            exempt_models=frozenset(
                model for model in governor.paced_models if self._scheduler.pop_claim_pacing_exempt(model)
            ),
            now=self.now,
            return_seconds=self.low_earning_return_seconds,
            idle_escape=self._job_tracker.num_jobs_total == 0,
        )
        if not decision.withheld:
            return models
        self.paced_withholds[self.tick] = decision.withheld
        return models.difference(decision.withheld)

    def pops_held_for_host_ram(self) -> bool:
        """Return whether host-RAM pressure holds every pop, so no job of any model would be taken."""
        return self.host_ram is not None and self._scheduler._state.ram_pressure_pop_hold

    async def offer_job(self, job: ImageGenerateJobPopResponse) -> bool:
        """Take a job only when its model is one the worker is currently asking for.

        Stands in for the horde answering a pop with a job: work the worker did not advertise never arrives,
        so a job for an unadvertised model is refused and the queue never sees it. Under a standing pop claim the
        outcome is reported as the popper reports it: a refusal is the horde answering the narrowed pop with
        nothing, counted once per tick since the tick is the world's pop cadence, and a taken job is the claimed
        model's demand.
        """
        if self.pops_held_for_host_ram():
            return False
        claim = self._scheduler.whole_card_pop_claim()
        if job.model not in self.advertised_models():
            if claim is not None and self._empty_pop_reported_tick != self.tick:
                self._empty_pop_reported_tick = self.tick
                self.report_empty_pop()
            return False
        await self.pop(job)
        if claim is not None:
            self._scheduler.note_whole_card_pop_outcome(served=True)
        if self.low_earning_return_seconds is not None:
            self._large_model_pop_governor.note_pop_outcome(popped_model=job.model)
        return True

    def attach_popper(self, source: CannedJobSource, *, round_trip_seconds: float = 0.0) -> JobPopper:
        """Give the world the production popper, with ``source`` returning jobs in place of the horde.

        With ``round_trip_seconds`` above zero the popper sends each request through its horde session, and
        the response arrives that many world seconds later. The popper's cycle stays suspended on the request
        for that time, as it does on a real horde, so no other request goes out meanwhile.

        The popper is built over the world's worker state, tracker, process map, card runtimes and clock, and
        wired to the scheduler's claim and pacing accessors as the process manager wires them. The megapixelstep
        budget is set from each card's config as ``enable_performance_mode`` sets it. A row that attaches a
        popper takes its jobs through :meth:`pop_cycle`, so every intake gate and offer stage is production's.

        Raises:
            ValueError: The row does not have a safety process. The popper withholds every pop without one.
        """
        if not self._has_safety_process:
            raise ValueError("a row that runs the popper needs service_contexts=True for its safety process")
        scheduler = self._scheduler
        self._pop_round_trip_seconds = round_trip_seconds
        self._pop_source = source
        held_requests = round_trip_seconds > 0.0
        self.popper = JobPopper(
            state=self._worker_state,
            process_map=self._process_map,
            job_tracker=self._job_tracker,
            shutdown_manager=Mock(),
            runtime_config=self._runtime_config,
            api_sessions=make_test_api_sessions(
                horde_client_session=_HeldHordeSession(self) if held_requests else Mock(),
                aiohttp_session=Mock(),
            ),
            max_inference_processes=self._lane_ceiling,
            max_concurrent_inference_processes=self._max_threads,
            dry_run_skip_api=not held_requests,
            canned_job_source=source,
            card_runtimes=self._card_runtimes,
            model_metadata=self._model_metadata,
            whole_card_residency_active=scheduler.is_whole_card_residency_active,
            released_teardown_copies=scheduler.released_teardown_copies,
            whole_card_pop_claim=scheduler.whole_card_pop_claim,
            whole_card_pop_outcome=scheduler.note_whole_card_pop_outcome,
            withheld_pop_claim_model=scheduler.withheld_pop_claim_model,
            pop_claim_pacing_exempt=scheduler.pop_claim_pacing_exempt,
            admission_baseline_provider=scheduler.serviceability_baseline_mb,
            whole_card_seat_provider=scheduler.whole_card_seat,
            fixed_reserved_vram_provider=scheduler.fixed_reserved_vram_mb_by_card,
            lane_free_estimate=scheduler.soonest_lane_free_seconds,
            on_job_popped=self._note_job_popped,
            clock=lambda: self.now,
        )
        bridge_data = self._runtime_config.bridge_data
        card_budgets = {
            index: _performance_mode_megapixelsteps(card.config) for index, card in (self._card_runtimes or {}).items()
        }
        budget = sum(card_budgets.values()) if card_budgets else _performance_mode_megapixelsteps(bridge_data)
        self._job_tracker.set_performance_mode_thresholds(budget, card_budgets)
        return self.popper

    @property
    def _reports_step_progress(self) -> bool:
        """Whether sampling lanes report their step position. Tail overlap and the popper's standby timing use it."""
        return self.tail_overlap or self.popper is not None

    def _note_job_popped(self, job: ImageGenerateJobPopResponse) -> None:
        """Record when the popper took a job, and mark its auxiliary files present as :meth:`pop` does."""
        if job.id_ is None:
            return
        self.popped_at[str(job.id_)] = self.now
        for lora in job.payload.loras or []:
            self._job_tracker.record_aux_present(job.id_, lora.name, is_version=bool(lora.is_version), is_ti=False)
        for ti in job.payload.tis or []:
            self._job_tracker.record_aux_present(job.id_, ti.name, is_version=False, is_ti=True)
        self._job_tracker.mark_job_aux_prepared_if_ready(job.id_)

    async def pop_cycle(self) -> str | None:
        """Run one cycle of the attached popper and return the gate that ended it, or None when it sent a request.

        The cycle is urgent when the popper's ``_is_hungry`` check returns True, the same check that the
        popper's loop uses.
        """
        if self.popper is None:
            raise RuntimeError("pop_cycle needs a popper. Call attach_popper first.")
        if self._pop_task is not None:
            if self.now < self._pop_response_at or self._pop_request is None or self._pop_source is None:
                self.pop_gates[self.tick] = POP_IN_FLIGHT
                return POP_IN_FLIGHT
            request, response = self._pop_request
            self._pop_request = None
            response.set_result(self._pop_source.next_pop_response(request))  # type: ignore[arg-type]
            await self._pop_task
            self._pop_task = None
            self.pop_gates[self.tick] = None
            return None
        urgent = self.popper._is_hungry(self._runtime_config.bridge_data)
        if self._pop_round_trip_seconds <= 0.0:
            await self.popper.api_job_pop(urgent=urgent)
            gate = self._worker_state.last_pop_gate
            self.pop_gates[self.tick] = gate
            return gate
        self._worker_state.last_pop_gate = None
        task = asyncio.ensure_future(self.popper.api_job_pop(urgent=urgent))
        while not task.done() and self._pop_request is None:
            await asyncio.sleep(0)
        if task.done():
            await task
            gate = self._worker_state.last_pop_gate
            self.pop_gates[self.tick] = gate
            return gate
        self._pop_task = task
        self._pop_response_at = self.now + self._pop_round_trip_seconds
        self.pop_gates[self.tick] = POP_IN_FLIGHT
        return POP_IN_FLIGHT

    def hold_pop_request(self, request: object) -> asyncio.Future[ImageGenerateJobPopResponse]:
        """Record the request the popper has just sent and return the future its response will resolve."""
        response: asyncio.Future[ImageGenerateJobPopResponse] = asyncio.get_running_loop().create_future()
        self._pop_request = (request, response)
        return response

    def report_empty_pop(self) -> None:
        """Report that a pop taken under the standing claim came back with no work."""
        self._scheduler.note_whole_card_pop_outcome(served=False)

    def report_pop_answered_empty(self) -> None:
        """Report that the horde answered the worker's pop with no job, as the popper reports an empty answer."""
        if self._scheduler.whole_card_pop_claim() is not None:
            self.report_empty_pop()
        if self.low_earning_return_seconds is not None:
            self._large_model_pop_governor.note_pop_outcome(popped_model=None)

    # -- child-side effects -------------------------------------------------------------------------------

    def _apply_control_flags(self) -> None:
        """Honour the commands the scheduler sent last tick: an unload gives the card back its VRAM.

        The give-back is not instantaneous where the row asks for a delay: the command is booked against the
        world clock when it is first seen and the memory returns once that instant passes, which is the shape a
        real release has (an IPC the child services between allocations, then a driver-side release of the
        block). A lane keeps its outstanding-unload flag until the memory is actually back, exactly as the
        parent's own record of the command stands until the child reports the model's new state.
        """
        for lane in self._process_map.values():
            self._receive_pipe_only_unloads(lane)
            if lane.process_id in self._unload_served:
                if lane.last_control_flag == HordeControlFlag.UNLOAD_MODELS_FROM_VRAM:
                    continue
                self._unload_served.discard(lane.process_id)
            if self.host_ram is not None and lane.last_control_flag == HordeControlFlag.UNLOAD_MODELS_FROM_RAM:
                self.host_ram.evict(lane.process_id)
                # The child's unload report re-stamps the unload on the host clock the readings share. The world
                # stands in for that report, so the stamp is on the world clock the lane's readings carry.
                lane.last_ram_unload_requested_at = self.now
                self._release_unloaded_lane(lane)
                continue
            if lane.last_control_flag != HordeControlFlag.UNLOAD_MODELS_FROM_VRAM:
                self._unload_leaked.discard(lane.process_id)
            if (
                lane.last_control_flag == HordeControlFlag.UNLOAD_MODELS_FROM_VRAM
                and lane.process_id not in self._unload_due_at
                and lane.process_id not in self._unload_leaked
            ):
                self.reclaim_commands += 1
                self._unload_due_at[lane.process_id] = self.now + self.unload_release_delay_seconds
            due_at = self._unload_due_at.get(lane.process_id)
            # A booked release lands whatever the parent's flag says by then: the command is with the child, so
            # a later flag the parent stamps on the slot does not recall the memory the driver is returning.
            if due_at is not None and self.now >= due_at:
                self._release_unloaded_lane(lane, keeps_host_copy=self.host_ram is not None)
        self._sync_reported_vram()

    def _receive_pipe_only_unloads(self, lane: HordeProcessInfo) -> None:
        """Deliver to ``lane``'s child every VRAM unload sent down its pipe since it last read, unless flagged.

        Some unloads go out on the pipe alone, ahead of START_INFERENCE, and set no control flag. The child acts
        on the message whatever the slot's flag says, so the card gives back the device weights before the next
        message is read. While the slot's flag has an unload, the flag's path releases the whole lane and
        owns the release. An allocator-cache release is sent on the pipe alone too, and is delivered the same way.
        """
        pipe: object = lane.pipe_connection
        assert isinstance(pipe, Mock), "the world's lanes send through a recording pipe"
        sends = pipe.send.call_args_list
        first_unread = self._pipe_messages_read.get(lane.process_id, 0)
        self._pipe_messages_read[lane.process_id] = len(sends)
        unload_flagged = lane.last_control_flag == HordeControlFlag.UNLOAD_MODELS_FROM_VRAM
        for call in sends[first_unread:]:
            message = call.args[0] if call.args else None
            if not isinstance(message, HordeControlMessage):
                continue
            if message.control_flag == HordeControlFlag.RELEASE_ALLOCATOR_CACHE:
                self._release_component_device_weights(lane)
            elif message.control_flag == HordeControlFlag.UNLOAD_MODELS_FROM_VRAM:
                self._serve_or_queue_unload(lane, unload_flagged=unload_flagged)
            elif message.control_flag == HordeControlFlag.UNLOAD_MODELS_FROM_RAM:
                # The child reports a RAM unload served too. The world models its release only with a host-RAM
                # ledger, on the pass that reads the flag, so without one the report is immediate.
                if self.host_ram is not None and lane.last_control_flag == HordeControlFlag.UNLOAD_MODELS_FROM_RAM:
                    self._unloads_awaiting_release[lane.process_id] = (
                        self._unloads_awaiting_release.get(lane.process_id, 0) + 1
                    )
                else:
                    lane.note_vram_unload_served()

    def _serve_or_queue_unload(self, lane: HordeProcessInfo, *, unload_flagged: bool) -> None:
        """Report one read VRAM unload served, now or when the flagged release lands.

        The child reports every unload command served, whatever the unload freed. A pipe-only unload frees and
        reports at once. A flagged unload reports with the release the flag's path books. A flagged lane with no
        release to come (its unload already served, or its release leaked) reports at once, as a child with
        nothing more to free does.
        """
        lane_id = lane.process_id
        if not unload_flagged:
            self._free_device_weights(lane)
            lane.note_vram_unload_served()
        elif lane_id in self._unload_served or lane_id in self._unload_leaked:
            lane.note_vram_unload_served()
        else:
            self._unloads_awaiting_release[lane_id] = self._unloads_awaiting_release.get(lane_id, 0) + 1

    def _release_component_device_weights(self, lane: HordeProcessInfo) -> None:
        """Return the device share of ``lane``'s cached components to the card, as the child's cache release does.

        The child moves them to host RAM only while it waits for a job with its model off the device, so a lane
        serving a job or holding its weights on the card keeps them there. The entries stay cached, so only the
        device share is returned. With ``unretained_components_pinned`` nothing is returned.
        """
        if self.unretained_components_pinned:
            return
        if lane.last_process_state is not HordeProcessState.WAITING_FOR_JOB or lane.process_id in self._resident_mb:
            return
        if self._unretained_component_mb.pop(lane.process_id, 0.0) > 0.0:
            self._sync_reported_vram()

    def _free_device_weights(self, lane: HordeProcessInfo) -> None:
        """Return every weight ``lane`` holds on the card, as the child's whole-device free does, keeping its job.

        The child frees whatever it has on the device, named model or not, and keeps its host copies. A freed
        copy of the model the slot is seated with stays in the RAM cache for the next load, and a freed copy
        of any other model leaves the parent's map, since the slot no longer holds it on the device.
        """
        lane_id = lane.process_id
        freed_model = self._resident_model.pop(lane_id, None)
        freed_mb = self._resident_mb.pop(lane_id, 0.0) + self._held_component_mb.pop(lane_id, 0.0)
        if self.partial_loads:
            # The whole-device free takes the support components with the weights, and the host part of the
            # copy goes back to being the RAM cache a fresh load reads from.
            freed_mb += self._support_resident_mb.pop(lane_id, 0.0)
            self._offloaded_mb.pop(lane_id, None)
        lane.held_components = None
        self._granted_resident_evicted.discard(lane_id)
        if freed_mb <= 0.0:
            return
        seated_model = self._model_class(freed_model or "")
        if freed_model == lane.loaded_horde_model_name and lane_id not in self._staged_mb and seated_model is not None:
            self._staged_mb[lane_id] = self._actual_charge_mb(seated_model.weights_mb)
            self._staged_model[lane_id] = seated_model.name
            entry = self._model_map.root.get(seated_model.name)
            if (
                entry is not None
                and entry.process_id == lane_id
                and entry.horde_model_load_state == ModelLoadState.LOADED_IN_VRAM
            ):
                self._model_map.update_entry(
                    seated_model.name, load_state=ModelLoadState.LOADED_IN_RAM, process_id=lane_id
                )
        elif freed_model is not None:
            entry = self._model_map.root.get(freed_model)
            if entry is not None and entry.process_id == lane_id:
                self._model_map.root.pop(freed_model, None)
        self.pipe_unload_releases.append((self.tick, lane_id, freed_model, freed_mb))
        self._sync_reported_vram()

    def _release_unloaded_lane(self, lane: HordeProcessInfo, *, keeps_host_copy: bool = False) -> None:
        """Give the card back what an unloading lane was holding, less whatever the child could not free.

        With ``keeps_host_copy`` the unload only left the device: the child still holds the model in RAM and
        reports it ``LOADED_IN_RAM``, so the lane keeps it staged. Rows that conserve host RAM need this,
        because the ledger keeps the model's pages after a device unload, and a lane that forgot its model
        would strand those pages where no reclaim can name them.
        """
        self._unload_due_at.pop(lane.process_id, None)
        self.unload_releases.append((self.tick, lane.process_id))
        # One release lands every unload the child has read, and the child reports each of them served.
        for _ in range(self._unloads_awaiting_release.pop(lane.process_id, 0)):
            lane.note_vram_unload_served()
        name = lane.loaded_horde_model_name
        if self._leak_unloaded_lane(lane):
            return
        held_model = self._resident_model.get(lane.process_id)
        if lane.process_id in self._staged_mb:
            held_model = self._staged_model.get(lane.process_id)
        if keeps_host_copy and name is not None and held_model == name:
            self._keep_unloaded_lane_in_ram(lane, name)
            return
        self._resident_mb.pop(lane.process_id, None)
        self._resident_model.pop(lane.process_id, None)
        self._staged_mb.pop(lane.process_id, None)
        self._loading.pop(lane.process_id, None)
        self._transient_mb.pop(lane.process_id, None)
        self._encode_staging_mb.pop(lane.process_id, None)
        self._offloaded_mb.pop(lane.process_id, None)
        self._support_resident_mb.pop(lane.process_id, None)
        # Device-warm components are returned by the same actuation and by nothing else: they outlive every
        # job boundary, so an unload the parent ordered is the only thing that gives the card them back.
        self._held_component_mb.pop(lane.process_id, None)
        lane.held_components = None
        self._granted_resident_evicted.discard(lane.process_id)
        lane.loaded_horde_model_name = None
        if lane.process_type == HordeProcessType.INFERENCE:
            lane.last_control_flag = None
        else:
            # The parent retires an outstanding unload only when the slot materialises VRAM again, and a service
            # lane holding no model never does, so its flag keeps it out of the eviction mirror and the parent
            # sends the unload once. Clearing it here would have the lane read reclaimable again on the next pass,
            # so the card would never read converged-empty to a head waiting on it. The lane has served the
            # unload, so the standing flag is not a fresh command to act on.
            lane.last_control_flag = HordeControlFlag.UNLOAD_MODELS_FROM_VRAM
            self._unload_served.add(lane.process_id)
        lane.last_process_state = HordeProcessState.WAITING_FOR_JOB
        # A model gone from the device can no longer be a retained resident, exactly as the process
        # map's own eviction bookkeeping records it.
        lane.clear_retained_resident()
        if name is not None:
            entry = self._model_map.root.get(name)
            if entry is not None and entry.process_id == lane.process_id:
                self._model_map.root.pop(name, None)

    def _keep_unloaded_lane_in_ram(self, lane: HordeProcessInfo, name: str) -> None:
        """Return ``lane``'s device weights to the card while its child keeps ``name`` staged in RAM.

        The child's own report after a device unload, ``LOADED_IN_RAM``, is applied through the same
        production reconciliation a job-end eviction uses, so the parent can still price a swap against the
        model's pages and ask for them back with a RAM unload. The unload's flag stays on the slot, as production
        keeps it until the slot materialises VRAM again.
        """
        lane_id = lane.process_id
        model = self._model_class(name)
        self._resident_mb.pop(lane_id, None)
        self._resident_model.pop(lane_id, None)
        self._loading.pop(lane_id, None)
        self._transient_mb.pop(lane_id, None)
        self._encode_staging_mb.pop(lane_id, None)
        self._offloaded_mb.pop(lane_id, None)
        self._support_resident_mb.pop(lane_id, None)
        self._held_component_mb.pop(lane_id, None)
        lane.held_components = None
        self._granted_resident_evicted.discard(lane_id)
        if model is not None:
            self._staged_mb[lane_id] = self._actual_charge_mb(model.weights_mb)
            self._staged_model[lane_id] = name
        # The parent retires an outstanding unload only when the slot materialises VRAM again, so the flag stands
        # while the model sits in RAM, which keeps the lane out of the idle-eviction mirror. The lane has served
        # the unload, so the flag is not a fresh command to act on.
        lane.last_control_flag = HordeControlFlag.UNLOAD_MODELS_FROM_VRAM
        self._unload_served.add(lane_id)
        lane.last_process_state = HordeProcessState.WAITING_FOR_JOB
        self._process_map.on_model_vram_clear(lane_id)
        entry = self._model_map.root.get(name)
        if entry is None or entry.process_id == lane_id:
            self._model_map.update_entry(name, load_state=ModelLoadState.LOADED_IN_RAM, process_id=lane_id)

    def _leak_unloaded_lane(self, lane: HordeProcessInfo) -> bool:
        """Keep the part of ``lane``'s copy the child could not free on the card, and say whether any stayed.

        A full free is a request: the backend drops what it can and skips a model a live reference still pins,
        and the command reports nothing about the difference. The lane goes on holding those weights and goes
        on reporting them as used, so the card is short by exactly as much as the parent believes it gained.
        The child is what closes it, by judging the unload on what the device still holds and naming the
        refusal; the parent's own refusal bookkeeping then keeps the slot recorded as VRAM-resident and out of
        a reclaim that would ask the same question again next tick.
        """
        leaked_mb = min(self.child_unload_leaks_mb, self._resident_mb.get(lane.process_id, 0.0))
        if leaked_mb <= 0.0:
            return False
        self._resident_mb[lane.process_id] = leaked_mb
        self._staged_mb.pop(lane.process_id, None)
        self._loading.pop(lane.process_id, None)
        self._transient_mb.pop(lane.process_id, None)
        self._encode_staging_mb.pop(lane.process_id, None)
        self._offloaded_mb.pop(lane.process_id, None)
        self._support_resident_mb.pop(lane.process_id, None)
        self._held_component_mb.pop(lane.process_id, None)
        lane.held_components = None
        self._granted_resident_evicted.discard(lane.process_id)
        lane.last_process_state = HordeProcessState.WAITING_FOR_JOB
        self._unload_leaked.add(lane.process_id)
        self.unload_leaks.append(
            f"tick {self.tick}: lane {lane.process_id} kept {leaked_mb:.0f}MB of "
            f"{lane.loaded_horde_model_name} on the card through an unload",
        )
        self._process_map.on_vram_unload_refused(lane.process_id)
        name = lane.loaded_horde_model_name
        if name is not None and not lane.vram_unload_refused:
            # A parent that does not record the refusal has nothing to hold the slot VRAM-resident with, so
            # its map follows the command it issued rather than the device it issued it to.
            self._model_map.update_entry(
                name,
                load_state=ModelLoadState.LOADED_IN_RAM,
                process_id=lane.process_id,
            )
        self._sync_reported_vram()
        return True

    def _begin_started_preloads(self) -> None:
        """Book the load of any model the scheduler has just told a lane to bring in.

        The command is booked against the world clock rather than applied to the lane: a lane reports the load
        only once its report latency has passed, so the parent's optimistic map entry and the slot's own state
        can disagree for as long as a real child's wake takes.

        Counting a command and materialising it are separate questions. Every command the parent sent is counted,
        since the weights it names are a cost the run committed to; the guard below decides only what the
        world's card then does about it. A lane already loading, or already holding the commanded model staged,
        is given no second load. A lane holding a different model's staged copy swaps it out for the commanded
        one, as the child's checkpoint cache does: keeping the old copy would let the next dispatch commit the
        previous model's weights under the new model's name.
        """
        commanded: set[tuple[int, str]] = set()
        for name, info in list(self._model_map.root.items()):
            if info.horde_model_load_state != ModelLoadState.LOADING or info.process_id is None:
                continue
            model = self._model_class(name)
            if model is None:
                continue
            command = (info.process_id, name)
            commanded.add(command)
            if command not in self._preload_commands_standing:
                self.preloads_commanded.append((self.tick, info.process_id, name))
                if self._card_at_sampling_cap(info.process_id) and self._another_card_could_start(info.process_id):
                    self.preloads_onto_capped_cards.append((self.tick, info.process_id, name))
            if info.process_id in self._loading:
                continue
            if info.process_id in self._staged_mb:
                if self._staged_model.get(info.process_id) == name:
                    continue
                self._staged_mb.pop(info.process_id, None)
            cache_delay = 0.0
            if self.host_ram is not None:
                checkpoint, _private = self._host_model_ram(model)
                cache_delay = self.host_ram.load_delay(name, checkpoint)
            report_at = self.now + self.preload_report_latency_seconds
            self._loading[info.process_id] = _PendingPreload(
                model=name,
                weights_mb=self._actual_charge_mb(model.weights_mb),
                report_at=report_at,
                ready_at=report_at + self.preload_latency_seconds + cache_delay,
            )
        self._preload_commands_standing = commanded
        self._advance_preloads()

    def _card_running_jobs(self, device_index: int) -> int:
        """How many jobs the card's lanes are running."""
        return sum(
            1
            for occupancy in self._occupancy.values()
            if (holder := self._process_map.get(occupancy.lane_id)) is not None and holder.device_index == device_index
        )

    def _card_at_cap(self, device_index: int) -> bool:
        card = self._scheduler._card_runtimes.get(device_index)
        return card is not None and self._card_running_jobs(device_index) >= card.max_concurrent_inference

    def _card_at_sampling_cap(self, lane_id: int) -> bool:
        """Whether the lane's card already runs as many jobs as it may sample at once."""
        lane = self._process_map.get(lane_id)
        return lane is not None and self._card_at_cap(lane.device_index)

    def _another_card_could_start(self, lane_id: int) -> bool:
        """Whether some other card is under its sampling cap with an inference lane free to take work."""
        lane = self._process_map.get(lane_id)
        if lane is None:
            return False
        return any(
            other.process_type is HordeProcessType.INFERENCE
            and other.device_index != lane.device_index
            and other.can_accept_job()
            and not self._card_at_cap(other.device_index)
            for other in self._process_map.values()
        )

    def _advance_preloads(self) -> None:
        """Move each booked preload through its report and its materialisation as the clock passes them."""
        completed: list[HordeProcessInfo] = []
        for lane_id, pending in list(self._loading.items()):
            lane = self._process_map.get(lane_id)
            if lane is None:
                self._loading.pop(lane_id, None)
                continue
            if self.now < pending.report_at - _CLOCK_EPSILON:
                continue
            # A load booked this tick is staged on a later one: the boundary instant still belongs to the
            # loading state, so a zero-latency load reports now and stages on the next advance, which is the
            # one-tick load every row without a latency of its own is written against.
            if self.now <= pending.ready_at + _CLOCK_EPSILON:
                if lane.last_process_state != HordeProcessState.PRELOADING_MODEL:
                    lane.last_process_state = HordeProcessState.PRELOADING_MODEL
                continue
            self._loading.pop(lane_id, None)
            self._staged_mb[lane_id] = pending.weights_mb
            self._staged_model[lane_id] = pending.model
            lane.loaded_horde_model_name = pending.model
            lane.last_process_state = HordeProcessState.PRELOADED_MODEL
            lane.last_control_flag = None
            self._model_map.update_entry(pending.model, load_state=ModelLoadState.LOADED_IN_RAM, process_id=lane_id)
            loaded = self._model_class(pending.model)
            if self.host_ram is not None and loaded is not None:
                # A load allocates as it reads the checkpoint, so its pages appear when it completes; the
                # admission that preceded it is what has to hold that room in the meantime.
                checkpoint, private = self._host_model_ram(loaded)
                self.host_ram.stage(lane_id, pending.model, checkpoint, private)
            completed.append(lane)
        self._sync_reported_vram()
        for lane in completed:
            self._report_load_completion(lane)

    def _materialise_preloads(self) -> None:
        """Complete the loads whose latency has run out, staging their weights on the lane."""
        self._advance_preloads()

    def _advance_encode_windows(self) -> None:
        """Start the sample stage on every pinned sampler whose encode wait has run out.

        The point the child finally has work of its own to report, which is where the slot stops looking idle
        and starts reading busy to everything that judges it on child state.
        """
        for lane_id, until in list(self._encode_until.items()):
            if self.now < until - _CLOCK_EPSILON:
                continue
            self._encode_until.pop(lane_id, None)
            lane = self._process_map.get(lane_id)
            if lane is None:
                continue
            lane.last_process_state = HordeProcessState.INFERENCE_STARTING

    def _advance_cleared_loads(self) -> None:
        """Report the first step of every cleared lane whose device load has finished.

        A cleared child stays ``INFERENCE_PRIMED`` through its load and the parent advances it to
        ``INFERENCE_STARTING`` on its first step, so the load is visible to the parent as a primed lane.
        """
        for lane_id, sample_from in list(self._cleared_load_until.items()):
            if self.now < sample_from - _CLOCK_EPSILON:
                continue
            self._cleared_load_until.pop(lane_id, None)
            self._report_first_step(lane_id)

    def _report_first_step(self, lane_id: int) -> None:
        """Move a primed lane to ``INFERENCE_STARTING`` through the parent's own state-change path."""
        lane = self._process_map.get(lane_id)
        if lane is None or lane.last_process_state != HordeProcessState.INFERENCE_PRIMED:
            return
        self._process_map.on_process_state_change(process_id=lane_id, new_state=HordeProcessState.INFERENCE_STARTING)

    def _release_sampler_pin(self, lane_id: int) -> None:
        """Give a pinned sampler's lane back to the available pool once its job is off it."""
        self._encode_until.pop(lane_id, None)
        self._process_map.release_disaggregation_reservation(lane_id)

    async def _complete_finished_samplers(self) -> None:
        """Return each lane that sampled on an earlier tick to an idle, still-resident state."""
        for job in list(self._job_tracker.jobs_in_progress):
            job_id = job.id_
            if job_id is None or self._dispatched_at.get(str(job_id), self.tick) >= self.tick:
                continue
            job_info = HordeJobInfo(
                sdk_api_job_info=job,
                job_image_results=[HordeImageResult(image_bytes=b"raw")],
                state=GENERATION_STATE.ok,
                censored=False,
                time_popped=self.now,
            )
            if job.payload.post_processing:
                await self._job_tracker.queue_for_post_processing(job_info)
            else:
                await self._job_tracker.queue_for_safety(job_info)
            self._dispatched_at.pop(str(job_id), None)
            lane_id = self._lane_of.pop(str(job_id), None)
            lane = self._process_map.get(lane_id) if lane_id is not None else None
            if lane_id is not None:
                self._release_sampler_pin(lane_id)
            if lane is not None:
                # A slot that kept its execution ownership would go on reading as the executor of a finished
                # job for the rest of the run, which every selector that spares an owning slot then honours.
                # The closed-loop completion path retires it in the same place, so both fidelities agree
                # about when a lane stops owning what it was dispatched.
                lane.retire_inference_ownership(job)
            if lane is not None and lane.loaded_horde_model_name is not None:
                lane.last_process_state = HordeProcessState.PRELOADED_MODEL
                # The weights stay resident on the freed lane, so the next same-model job needs no reload.
                self._model_map.update_entry(
                    lane.loaded_horde_model_name,
                    load_state=ModelLoadState.LOADED_IN_VRAM,
                    process_id=lane.process_id,
                )

    async def _drain_safety(self) -> None:
        """Walk each finished job through safety and submit so it leaves the tracker as a completed job.

        Draining is what keeps a finished job from reading as a safety backlog, which the residency
        convergence treats as work not to disturb; leaving it queued would make the queue's own completions
        look like a reason to hold the card. With ``safety_check_growth_mb`` set the stage is modelled instead
        (:meth:`_advance_safety_check`).
        """
        if self.safety_check_growth_mb is not None:
            await self._advance_safety_check(self.safety_check_growth_mb)
            return
        for job_info in list(self._job_tracker.jobs_pending_safety_check):
            await self._job_tracker.begin_safety_check(job_info)
            await self._job_tracker.queue_for_submit(job_info)
            await self._job_tracker.finalize_submitted(job_info)
            self.submitted_jobs += 1

    async def _advance_safety_check(self, growth_mb: float) -> None:
        """Land the running check's verdict, then start the next one the parent's window lets through.

        One check runs at a time, as on the one safety process. The parent's window is asked exactly as
        ``SafetyOrchestrator`` asks it, over a freshly frozen measurement. A check it holds stays queued. A device
        check charges the card its growth until its verdict, when the booking is released as the result handler
        releases it. A check sent to the CPU charges nothing and takes longer. The growth lands
        ``safety_check_allocation_lag_ticks`` after the send, and whether the card had room for it is read at
        that moment.
        """
        running = self._safety_check_running()
        if running is not None:
            if not running.on_cpu and running.charged_tick is None and self.tick >= running.charge_at_tick:
                running.free_before_mb = self.card_free_mb(self._safety_card_index)
                running.starved = running.free_before_mb < growth_mb
                running.charged_tick = self.tick
                self._sync_reported_vram()
                self._sample_card_overcommit()
            if self.tick < running.finish_at_tick:
                return
            running.finished_tick = self.tick
            self._reserve_ledger.release(SAFETY_CHECK_FLOW, running.job_id)
            await self._job_tracker.queue_for_submit(running.job_info)
            await self._job_tracker.finalize_submitted(running.job_info)
            self.submitted_jobs += 1
            self._sync_reported_vram()
        pending = self._job_tracker.jobs_pending_safety_check
        if not pending:
            return
        job_info = pending[0]
        job_id = str(job_info.sdk_api_job_info.id_)
        self._begin_arbiter_cycle()
        window = self._scheduler.safety_check_window(job_id)
        if window is SafetyCheckWindow.WAIT:
            return
        on_cpu = window is SafetyCheckWindow.CPU or self.safety_is_off_gpu()
        await self._job_tracker.begin_safety_check(job_info)
        charge_at_tick = self.tick + self.safety_check_allocation_lag_ticks
        self.safety_checks.append(
            _SafetyCheck(
                job_id=job_id,
                job_info=job_info,
                started_tick=self.tick,
                charge_at_tick=charge_at_tick,
                finish_at_tick=(
                    self.tick + self.safety_cpu_check_ticks if on_cpu else charge_at_tick + self.safety_check_ticks
                ),
                on_cpu=on_cpu,
            ),
        )

    async def _drain_post_processing(self) -> None:
        """Complete pending post-processing on the hand-driven lane and pass its result to safety.

        A chain waits ``post_processing_chain_ticks`` before the lane takes it, so a row can hold a real
        backlog against the lane's card. At the default of zero every chain drains on the tick it arrives.
        With ``post_process_chain_peak_mb`` set the lane's chain is modelled instead
        (:meth:`_advance_post_process_chain`).
        """
        if self.post_process_chain_peak_mb is not None:
            await self._advance_post_process_chain(self.post_process_chain_peak_mb)
            return
        for job_info in list(self._job_tracker.jobs_pending_post_processing):
            job_id = str(job_info.sdk_api_job_info.id_)
            ready_at = self._chain_ready_at.setdefault(job_id, self.tick + self.post_processing_chain_ticks)
            if self.tick < ready_at:
                continue
            self._chain_ready_at.pop(job_id, None)
            await self._job_tracker.begin_post_processing(job_info, process_id=-1, process_launch_identifier=1)
            await self._job_tracker.queue_for_safety_post_processed(job_info)

    async def _advance_post_process_chain(self, peak_mb: float) -> None:
        """Release the lane's finished chain, take the next pending one, and land a chain's charge when due.

        The lane takes one chain at a time and books it through production's ``book_post_process_chain``, so
        until the chain's peak lands ``post_process_chain_allocation_lag_ticks`` later the parent sees it only
        through that booking, as a real chain's allocations reach the device-free reading seconds after its
        dispatch. The landed peak raises the lane's reported reservation, which decays the booking's planned
        share. After ``post_process_chain_hold_ticks`` the peak comes off the card, the reserve is released as
        the parent's result path releases it, and the job moves on to safety.
        """
        lane = self._process_map.get(_POST_PROCESS_LANE_ID)
        chain = self._post_process_chain_running()
        if lane is None or self._lifecycle.is_post_process_gpu_paused is True:
            self._hold_post_process_chain(chain)
            return
        chain_finished = (
            chain is not None
            and chain.charged_tick is not None
            and self.tick >= chain.charged_tick + self.post_process_chain_hold_ticks
        )
        if chain is not None and chain_finished:
            self._post_process_chain_mb.pop(lane.process_id, None)
            self._reserve_ledger.release(POST_PROCESS_RESERVE_FLOW, chain.job_id)
            self._dispatcher._note_chain_finished(chain.job_info.sdk_api_job_info.id_)
            chain.released_tick = self.tick
            lane.last_process_state = HordeProcessState.WAITING_FOR_JOB
            await self._job_tracker.queue_for_safety_post_processed(chain.job_info)
            self._sync_reported_vram()
            chain = None
        if chain is None:
            chain = await self._take_post_process_chain(lane, peak_mb)
        if chain is not None and chain.charged_tick is None and self.tick >= chain.charge_at_tick:
            self._post_process_chain_mb[lane.process_id] = peak_mb
            chain.charged_tick = self.tick
            self._sync_reported_vram()
            self._sample_card_overcommit()

    def _hold_post_process_chain(self, chain: _PostProcessChain | None) -> None:
        """Hold the lane's work while the lane is paused or gone, as a queued chain waits for the lane's restore.

        Pending chains stay queued. A running chain makes no progress. Once the lane's process has exited, its
        allocations are gone, so its charge comes off the card and lands again an allocation lag after the lane is
        back, and its hold restarts then. While the lane is only paused, its process keeps the charge and the hold
        clock stands still. Each held tick is recorded in ``post_process_lane_absent_ticks``.
        """
        if chain is None and not self._job_tracker.jobs_pending_post_processing:
            return
        self.post_process_lane_absent_ticks.append(self.tick)
        if chain is None:
            return
        chain.lane_absent_ticks += 1
        if chain.charged_tick is None:
            chain.charge_at_tick = self.tick + 1 + self.post_process_chain_allocation_lag_ticks
        elif _POST_PROCESS_LANE_ID in self._process_map:
            # A paused lane's process still holds the chain's allocations, so its hold clock stands still.
            chain.charged_tick += 1
        else:
            self._post_process_chain_mb.pop(_POST_PROCESS_LANE_ID, None)
            chain.charged_tick = None
            chain.charge_at_tick = self.tick + 1 + self.post_process_chain_allocation_lag_ticks
            self._sync_reported_vram()

    def _chain_admitted_on_measurement(
        self, lane: HordeProcessInfo, job_info: HordeJobInfo, reserve_mb: float
    ) -> bool:
        """Whether production's measured admission lets the lane take this chain now, True when not modelled.

        A refusal goes through the orchestrator's deferral path, which runs the verdict's next reclaim rung.
        The cycle is frozen first so the chain is priced on the card as this tick's child reports left it.
        """
        orchestrator = self._chain_admission
        if orchestrator is None:
            return True
        self._begin_arbiter_cycle()
        arbiter = self._scheduler._vram_arbiter
        assert arbiter is not None
        orchestrator.set_vram_arbiter(arbiter)
        verdict = orchestrator._arbiter_admits_post_processing(
            completed_job_info=job_info,
            post_process_process=lane,
            reserve_vram_mb=reserve_mb,
        )
        job_id = job_info.sdk_api_job_info.id_
        if verdict is None or verdict.admits:
            orchestrator._deferrals.pop(str(job_id), None)
            return True
        orchestrator._note_deferral(
            job_id=job_id,
            post_process_process=lane,
            reserve_vram_mb=reserve_mb,
            verdict=verdict,
            now=self.now,
        )
        return False

    def _record_structural_queue_wedge(self) -> None:
        """Run production's deadlock detector and record a queue deadlock that outlasts the structural horizon."""
        self._dispatcher.detect_deadlock()
        if not self._dispatcher.get_deadlock_snapshot().in_queue_deadlock:
            self._queue_deadlock_since = None
            self._queue_deadlock_recorded = False
            return
        if self._queue_deadlock_since is None:
            self._queue_deadlock_since = self.now
        held_seconds = self.now - self._queue_deadlock_since
        if held_seconds >= _MIN_STRUCTURAL_QUEUE_WEDGE_SECONDS and not self._queue_deadlock_recorded:
            self._queue_deadlock_recorded = True
            self.structural_queue_wedges.append(self.tick)

    def _post_process_chain_running(self) -> _PostProcessChain | None:
        """The chain the modelled lane holds, or None when it is free."""
        if self.post_process_chains and self.post_process_chains[-1].released_tick is None:
            return self.post_process_chains[-1]
        return None

    def _lane_holds_clearance(self, process_info: HordeProcessInfo) -> bool:
        """The parent's clearance predicate for the chain admission, read from the card's controller."""
        controller = self._clearance_controllers.get(process_info.device_index)
        if controller is None:
            return True
        return controller.holds_sampling_slot(process_info.process_id)

    async def _take_post_process_chain(self, lane: HordeProcessInfo, peak_mb: float) -> _PostProcessChain | None:
        """Dispatch the oldest drainable pending chain to the modelled lane and book it, or return None.

        A chain the card cannot hold beside the sampling in progress is skipped, as the orchestrator defers it.
        The lane takes none while the scheduler says it owes the card's next turn to a held job, which the
        parent wires into the orchestrator as its turn question.
        """
        if self._scheduler.post_processing_lane_yields_turn(device_index=lane.device_index):
            return None
        for job_info in self._job_tracker.jobs_pending_post_processing:
            job_id = str(job_info.sdk_api_job_info.id_)
            ready_at = self._chain_ready_at.setdefault(job_id, self.tick + self.post_processing_chain_ticks)
            if self.tick < ready_at:
                continue
            booked_mb = peak_mb
            if self.post_process_chain_estimate_mb is not None:
                booked_mb = (
                    learned_post_process_vram_mb(
                        self.footprint_store,
                        job_info.sdk_api_job_info,
                        self.post_process_chain_estimate_mb,
                        card_total_gb=self._card_gb(lane.device_index),
                    )
                    or 0.0
                )
            # The parent wires this same query and predicate into the orchestrator's sampling co-residency check.
            if self._process_map.num_busy_with_inference(
                device_index=lane.device_index
            ) > 0 and not self._scheduler.pp_sampling_coresidency_affordable(
                sampling_peak_mb=self._scheduler.max_in_progress_sampling_peak_mb(
                    lane_holds_clearance=self._lane_holds_clearance,
                ),
                pp_reserve_mb=booked_mb,
            ):
                continue
            if not self._chain_admitted_on_measurement(lane, job_info, booked_mb):
                continue
            self._chain_ready_at.pop(job_id, None)
            post_process_orchestrator.book_post_process_chain(
                self._reserve_ledger,
                job_id=job_id,
                reserve_vram_mb=booked_mb,
                ram_mb=0.0,
                lane=lane,
            )
            lane.last_process_state = HordeProcessState.POST_PROCESSING
            lane.last_job_referenced = job_info.sdk_api_job_info
            # The orchestrator records its dispatch on the lane as the inference dispatch does. That clears an
            # unload the lane served before this chain, so a later sweep's unload is a fresh command.
            lane.last_control_flag = HordeControlFlag.START_POST_PROCESS
            self._unload_served.discard(lane.process_id)
            await self._job_tracker.begin_post_processing(
                job_info,
                process_id=lane.process_id,
                process_launch_identifier=lane.process_launch_identifier,
            )
            chain = _PostProcessChain(
                job_id=job_id,
                job_info=job_info,
                dispatched_tick=self.tick,
                dispatched_at=self.now,
                charge_at_tick=self.tick + self.post_process_chain_allocation_lag_ticks,
            )
            self.post_process_chains.append(chain)
            return chain
        return None

    def _pending_jobs_that_could_be_seated(self) -> set[str]:
        """The pending jobs that have a lane they could start on right now, by job id.

        A lane qualifies when it already holds the job's model, is free to take work, and sits on a card
        running fewer jobs than that card's own sampling cap. No weights need to move for such a job to
        start, so a cycle that ends without dispatching one of these leaves a lane idle that had work
        waiting for it.

        Job ids rather than a single verdict, because seatability is only half the question: a job the
        dispatch gate is holding is not seatable however free its lane is, and the gate records that hold
        while its own pass runs, after this is read.

        The tracker's pending-inference view deliberately keeps a job in it while that job is sampling, so a
        job already in progress is excluded here as the scheduler's own placement walk excludes it: a running
        job is not work some other lane could have been given.
        """
        cap = max(1, int(self._scheduler._runtime_config.bridge_data.max_threads))
        in_progress = {str(job.id_) for job in self._job_tracker.jobs_in_progress}
        seatable: set[str] = set()
        for job in self._job_tracker.jobs_pending_inference:
            if job.model is None or job.id_ is None or str(job.id_) in in_progress:
                continue
            for lane in self._process_map.values():
                if lane.process_type is not HordeProcessType.INFERENCE:
                    continue
                if lane.loaded_horde_model_name != job.model or not lane.can_accept_job():
                    continue
                if lane.device_index is None:
                    continue
                if self._process_map.card_inference_load(lane.device_index) < cap:
                    seatable.add(str(job.id_))
                    break
        return seatable

    def _dispatch_held_job_ids(self) -> set[str]:
        """The pending jobs the dispatch gate is currently holding, as the gate's own ledger records them.

        A residency-reconciliation hold parks a job whose materialisation would leave less than the head's
        demand, and a post-processing defer hold parks one whose peak would collide with a waiting chain.
        Both are the gate declining to seat a job for a reason of its own, so neither is a lane a preload
        took. The clearance holds in the same ledger are about jobs already staged, so they say nothing
        about a pending one.
        """
        holds = self._scheduler._dispatch_holds
        return set(holds.hold_since) | set(holds.pp_defer_holds)

    async def _dispatch_until_full(self) -> int:
        """Dispatch onto free lanes, recording the tick each job first reached sampling.

        Returns:
            How many jobs reached sampling this cycle.
        """
        dispatched = 0
        for _attempt in range(max(1, int(self._scheduler._runtime_config.bridge_data.max_threads))):
            before = {str(job.id_) for job in self._job_tracker.jobs_in_progress}
            started = await self._scheduler.start_inference()
            newly = [job for job in self._job_tracker.jobs_in_progress if str(job.id_) not in before]
            if not started:
                assert newly == [], "start_inference declined yet a job entered progress"
                break
            assert len(newly) == 1, "a successful dispatch must admit exactly one job"
            admitted = newly[0]
            dispatched += 1
            job_id = str(admitted.id_)
            # The lane is identified by the job it now owns, not by the model it holds: once a model has more
            # than one copy, "a lane holding this model that was last told to start inference" names several
            # lanes and the first of them is routinely not the one the parent dispatched to. Ownership is
            # recorded at dispatch and is unique to the job.
            lanes = [
                lane.process_id
                for lane in self._process_map.values()
                if (owned := lane.current_inference_job()) is not None and str(owned.id_) == job_id
            ]
            assert lanes, "an admitted job must have been dispatched onto a lane that owns it"
            assert len(lanes) == 1, f"job {job_id} was dispatched onto lanes {lanes}"
            assert self._process_map[lanes[0]].loaded_horde_model_name == admitted.model, (
                "an admitted job's lane must hold its model"
            )
            assert self._process_map[lanes[0]].last_control_flag == HordeControlFlag.START_INFERENCE, (
                "an admitted job's lane must have been told to start inference"
            )
            self._lane_of[job_id] = lanes[0]
            # An unload the dispatch sent ahead of START_INFERENCE reaches the child first, so the card gives the
            # slot's previous weights back before this job stages or loads anything.
            self._receive_pipe_only_unloads(self._process_map[lanes[0]])
            booked = self._model_map.root.get(admitted.model or "")
            self.job_windows[job_id] = _JobWindow(
                job_id=job_id,
                lane_id=lanes[0],
                model=admitted.model or "",
                dispatched_at=self.now,
                booked_holding=booked is not None
                and booked.process_id == lanes[0]
                and booked.horde_model_load_state in (ModelLoadState.LOADED_IN_RAM, ModelLoadState.LOADED_IN_VRAM),
                cleared_at=None if self.clearance_lease else self.now,
            )
            if not self.clearance_lease:
                # Sampling starts here only when dispatch is the VRAM moment; under the lease the job is
                # merely staged, and the tick it reaches sampling is the tick the parent clears it.
                self._dispatched_at[job_id] = self.tick
                self.first_dispatch.setdefault(job_id, self.tick)
            # The child reports the model IN_USE and its slot busy the moment it starts sampling: the first
            # takes the load out of the in-flight-admitted set (releasing its planned charge), the second
            # keeps the sampling lane out of the idle pool a shrink or a second dispatch could take.
            # The encode wait belongs to a disaggregation-class job, judged through the scheduler's own class
            # seam, so a queue that mixes classes gives it only to the jobs that run as UNet-only samplers.
            encode_seconds = (
                self.disaggregated_encode_seconds
                if self._scheduler._is_disaggregation_class_eligible(admitted)
                else 0.0
            )
            if encode_seconds > 0.0:
                # A disaggregation-class dispatch pins its sampler and grants it execution ownership before
                # the sample stage exists: the UNet waits on the encode lane, and its child reports nothing
                # in the meantime, so the slot goes on reading WAITING_FOR_JOB while owning a dispatched job.
                # The reservation is what keeps a second dispatch off it; nothing but the ownership record
                # separates it from a free slot for anything else that reads child state.
                assert self._process_map[lanes[0]].current_inference_job() is not None, (
                    "a dispatched job must leave its lane owning it"
                )
                self._process_map.reserve_for_disaggregation(lanes[0])
                self._encode_until[lanes[0]] = self.now + encode_seconds
                self._process_map[lanes[0]].last_process_state = HordeProcessState.WAITING_FOR_JOB
            elif not self.clearance_lease:
                self._process_map[lanes[0]].last_process_state = HordeProcessState.INFERENCE_STARTING
            if admitted.model is not None:
                self._model_map.update_entry(admitted.model, load_state=ModelLoadState.IN_USE, process_id=lanes[0])
            # The dispatch the scheduler just sent is the world's only source for what the child was told about
            # the device, so the message itself is read back off the lane's pipe. A run that neuters the field
            # is then indistinguishable from a worker that never populated it.
            self._dispatch_device_truth_mb[job_id] = self._dispatched_device_truth_mb(self._process_map[lanes[0]])
            self._lane_charge_at_dispatch[job_id] = self._lane_charge_mb(lanes[0])
            if self.clearance_lease:
                # Under the lease a dispatch only stages the job: the lane holds its encode working set and
                # nothing else, and the weights land when the parent clears it. The slot stays in the primed
                # state production stamped on it at dispatch, which is what makes it a clearance waiter.
                admitted_record = self._reference.get(admitted.model) if admitted.model is not None else None
                admitted_baseline = admitted_record.baseline if admitted_record is not None else None
                encode_mb = self.staged_encode_mb_by_model.get(
                    admitted.model or "", staging_charge_mb(admitted_baseline)
                )
                # The encode working set is the text encoder a retained support tenant already holds, and
                # ComfyUI's component cache allocates nothing for a resident encoder, so the child commits only
                # the part the tenant does not cover. The parent's price is left as it is.
                encode_mb = max(0.0, encode_mb - self._support_resident_mb.get(lanes[0], 0.0))
                if self.partial_loads and encode_mb > 0.0 and admitted.model is not None:
                    # ComfyUI's free-memory pass makes room for the encoder as for any other allocation, by
                    # unloading the process's own diffusion weights, which the next load of the model returns.
                    encode_mb = self._child_admit_charge(
                        lane_id=lanes[0],
                        job_id=job_id,
                        model=admitted.model,
                        charge_mb=encode_mb,
                        weight_load=False,
                    )
                if self.text_encoder_released_before_wait:
                    self._release_text_encoder_before_wait(lanes[0], job_id=job_id, encode_mb=encode_mb)
                else:
                    self._encode_staging_mb[lanes[0]] = encode_mb
                self._clearance_waiting_since[job_id] = self.now
                # The world's encode lands with the dispatch, so the child begins its clearance wait at once and
                # its wait-entry report reaches the parent's record as the production dispatcher stamps it, on
                # the wall clock the ownership stamp uses.
                self._process_map[lanes[0]].note_clearance_wait_entered(time.time())
                proxy = self._clearance_proxies.get(lanes[0])
                if proxy is not None:
                    proxy.begin_job()
                self._begin_staged_prefetch(admitted, lane_id=lanes[0])
                self._sync_reported_vram()
                # The same report is the job's encode boundary, sent with the lane's reservation once
                # the encoder is released, as the production dispatcher records it.
                lane_info = self._process_map[lanes[0]]
                lane_info.note_clearance_boundary(
                    ClearanceBoundaryReport(
                        job_id=job_id,
                        process_launch_identifier=lane_info.process_launch_identifier,
                        reserved_mb=(
                            float(lane_info.process_reserved_mb) if lane_info.process_reserved_mb is not None else None
                        ),
                        sampled_at=time.time(),
                    ),
                )
                continue
            # Dispatch is the moment staged weights commit to VRAM, so this is where the card is charged.
            self._commit_staged_weights(admitted, lane_id=lanes[0], encode_seconds=encode_seconds)
        return dispatched

    def _commit_staged_weights(
        self,
        admitted: ImageGenerateJobPopResponse,
        *,
        lane_id: int,
        encode_seconds: float,
    ) -> None:
        """Commit a lane's staged weights to the card and open the job's occupancy.

        The VRAM moment: without the clearance lease it is the dispatch, and under the lease it is the
        clearance. Both charge the card the same way, which is why it is one step here rather than two
        descriptions of one. A two-phase stage grant commits the weights alone through :meth:`_commit_weights`
        and opens the occupancy at its sample grant.
        """
        loaded_now = self._commit_weights(admitted, lane_id=lane_id)
        if self.closed_loop:
            self._begin_occupancy(
                admitted,
                lane_id=lane_id,
                loaded_now=loaded_now,
                encode_seconds=encode_seconds,
            )

    def _commit_weights(self, admitted: ImageGenerateJobPopResponse, *, lane_id: int) -> bool:
        """Charge the card a lane's staged weights for ``admitted`` and report them; return whether any loaded.

        A lane already holding the job's weights on the device commits nothing and loads nothing.
        """
        job_id = str(admitted.id_)
        staged_mb = self._staged_mb.pop(lane_id, None)
        loaded_now = staged_mb is not None
        assert staged_mb is None or self._staged_model.get(lane_id) == admitted.model, (
            f"lane {lane_id} would commit {self._staged_model.get(lane_id)}'s staged weights for {admitted.model}"
        )
        if staged_mb is not None:
            if self.true_footprint_mb is not None:
                # The staged figure was booked from the class before any job named its footprint, and the
                # load this job pays is the weights the hook states for it.
                staged_mb = self._actual_charge_mb(self.true_footprint_mb(admitted)[0])
            copy_mb = staged_mb
            if self.partial_loads:
                # The lane loads its model afresh from the RAM cache, so whatever an earlier copy left in host
                # RAM is not this load's to return.
                self._offloaded_mb.pop(lane_id, None)
                self._charge_support_components(admitted, lane_id=lane_id)
            if admitted.model is not None:
                # The load is the child's first allocation for this job, so it passes the child's own
                # shortfall arithmetic and commits only what that arithmetic let it bring onto the card.
                staged_mb = self._child_admit_charge(
                    lane_id=lane_id,
                    job_id=job_id,
                    model=admitted.model,
                    charge_mb=staged_mb,
                    weight_load=True,
                )
            if self.closed_loop and self._resident_model.get(lane_id) not in (None, admitted.model):
                # Weights the slot is still holding for a previous model are not displaced by a new load:
                # the card holds both until something explicitly returns the old ones. Modelling the
                # load as a replacement would make the eviction that runs ahead of a cross-model dispatch
                # unfalsifiable, since the double residency it exists to prevent could never occur.
                self._resident_mb[lane_id] = self._resident_mb.get(lane_id, 0.0) + staged_mb
            else:
                self._resident_mb[lane_id] = staged_mb
            if admitted.model is not None:
                self._resident_model[lane_id] = admitted.model
            if self.partial_loads:
                self._lane_copy_mb[lane_id] = copy_mb
                self._record_moved_weights(admitted, moved_mb=staged_mb, returned_mb=0.0)
            self._sync_reported_vram()
        elif self.partial_loads and admitted.model is not None and self._resident_model.get(lane_id) == admitted.model:
            self._charge_support_components(admitted, lane_id=lane_id)
            self._return_offloaded_weights(admitted, lane_id=lane_id)
        return loaded_now

    def _charge_support_components(self, job: ImageGenerateJobPopResponse, *, lane_id: int) -> None:
        """Hold ``job``'s text encoder and VAE on its lane from its commit, as the encode left them there.

        A tenant partly freed since its last commit loads its missing part through the child's shortfall relief.
        Only a monolithic job under ``phase_resident_components`` carries them as a tenant of their own. The
        whole-job sampling figure already includes them, and a disaggregated sampler never loads them. Under
        ``text_encoder_released_before_wait`` the encode leaves nothing, since its encoder goes back to its CPU
        origins before the wait and the VAE loads with the decode.
        """
        if not self.phase_resident_components or self._scheduler._is_disaggregation_class_eligible(job):
            return
        if self.text_encoder_released_before_wait:
            return
        model_class = self._model_class(job.model or "")
        if model_class is None or job.model is None:
            return
        held_mb = self._support_resident_mb.get(lane_id, 0.0)
        # Only the part the lane no longer holds is loaded again. Like any other allocation it passes the child's
        # shortfall relief, which unloads the lane's own diffusion weights to make room.
        reload_mb = max(0.0, _support_component_mb(model_class) - held_mb)
        if reload_mb > 0.0:
            reload_mb = self._child_admit_charge(
                lane_id=lane_id,
                job_id=str(job.id_),
                model=job.model,
                charge_mb=reload_mb,
                weight_load=False,
            )
        self._support_resident_mb[lane_id] = held_mb + reload_mb
        self._sync_reported_vram()

    def _release_text_encoder_before_wait(self, lane_id: int, *, job_id: str, encode_mb: float) -> None:
        """Take a staged lane's encoder off the card whole once its encode is done, before its clearance wait.

        hordelib's sampling lease hook unloads every loaded text encoder to its CPU origins before the first
        acquire, since no later node of the prompt takes it, so the lane waits holding neither the encode's
        allocation nor a support tenant an earlier retained job left. The release costs no time, and the next
        encode loads the encoder again from host RAM.
        """
        tenant_mb = self._support_resident_mb.pop(lane_id, 0.0)
        self._encode_staging_mb.pop(lane_id, None)
        released_mb = encode_mb + tenant_mb
        window = self.job_windows.get(job_id)
        if window is not None:
            window.support_released_before_wait_mb = released_mb
        if released_mb > 0.0:
            self.child_shortfall_frees.append(
                f"tick {self.tick}: lane {lane_id} released {released_mb:.0f}MB of text encoder before its "
                "clearance wait",
            )
        self._sync_reported_vram()

    def _return_offloaded_weights(self, job: ImageGenerateJobPopResponse, *, lane_id: int) -> None:
        """Bring back what an earlier job of the same model left in host RAM, as far as the child's arithmetic lets.

        ComfyUI's sampling load of a model it holds partially loads the offloaded part again when the room
        exists. The return passes the same shortfall relief a fresh load does, charged only the bytes it moves,
        and what still does not fit stays offloaded and keeps its sampling penalty.
        """
        offloaded_mb = self._offloaded_mb.pop(lane_id, 0.0)
        resident_mb = self._resident_mb.get(lane_id, 0.0)
        self._lane_copy_mb[lane_id] = resident_mb + offloaded_mb
        if offloaded_mb <= 0.0 or job.model is None:
            return
        returned_mb = self._child_admit_charge(
            lane_id=lane_id,
            job_id=str(job.id_),
            model=job.model,
            charge_mb=offloaded_mb,
            weight_load=True,
        )
        self._resident_mb[lane_id] = self._resident_mb.get(lane_id, 0.0) + returned_mb
        self._record_moved_weights(job, moved_mb=returned_mb, returned_mb=returned_mb)
        self._sync_reported_vram()

    def _record_moved_weights(self, job: ImageGenerateJobPopResponse, *, moved_mb: float, returned_mb: float) -> None:
        """Note the weights ``job``'s commit put on the card, for its load phase and on its window."""
        job_id = str(job.id_)
        self._pending_load_mb[job_id] = moved_mb
        window = self.job_windows.get(job_id)
        if window is not None:
            window.load_moved_mb = moved_mb
            window.load_returned_mb = returned_mb

    def _stage_weights(self, job: ImageGenerateJobPopResponse, *, lane_id: int) -> None:
        """Commit a two-phase job's weights at its stage grant and start their load, leaving the activation unpaid.

        The weight phase of the commit: the card is charged the weights and the lane reports them from this
        tick, so the parent's outstanding reservation for the job decays by the growth and its sample admission
        credits the resident weights. The load counts as the job's upload, and its seconds run from here.
        """
        job_id = str(job.id_)
        model = job.model
        assert model is not None
        loaded_now = self._commit_weights(job, lane_id=lane_id)
        if loaded_now:
            self.weight_uploads += 1
        weights_mb = self._actual_charge_mb(self._job_weights_mb(job))
        load = self._load_phase(job, lane_id=lane_id, loaded_now=loaded_now, weights_mb=weights_mb)
        self._staged_weights[lane_id] = _StagedWeights(
            job_id=job_id,
            model=model,
            loaded_now=loaded_now,
            load=load,
            loaded_until=self.now + load.load_seconds,
        )
        window = self.job_windows.get(job_id)
        if window is not None:
            self._record_load_on_window(window, loaded_now=loaded_now, load=load)

    def _begin_staged_prefetch(self, admitted: ImageGenerateJobPopResponse, *, lane_id: int) -> None:
        """Start a staged lane's read of whatever of its checkpoint the host has reclaimed.

        Only a lane whose weights wait in its RAM cache reads anything; a lane still holding them on the device
        commits without a load. A warm the idle lane began for the job's model is carried on rather than restarted,
        so the time it has already run counts toward the read.
        """
        warm = self._idle_lane_warms.pop(lane_id, None)
        if warm is not None and lane_id in self._staged_mb and warm.model == admitted.model:
            warm.staged_at = self.now
            self._staged_prefetch[str(admitted.id_)] = warm
            return
        if not self.staged_lane_prefetch or self.host_ram is None or lane_id not in self._staged_mb:
            return
        model_class = self._model_class(admitted.model or "")
        if model_class is None:
            return
        checkpoint_mb, _private_mb = self._host_model_ram(model_class)
        self._staged_prefetch[str(admitted.id_)] = _StagedPrefetch(
            model=model_class.name,
            checkpoint_mb=checkpoint_mb,
            started_at=self.now,
            read_seconds=self.host_ram.read_into_cache(model_class.name, checkpoint_mb),
            staged_at=self.now,
        )

    def _lane_idles_holding(self, lane_id: int, *, model: str) -> bool:
        """Whether a lane holds ``model`` in its RAM cache, owns no job, and has no load of another model coming."""
        lane = self._process_map.get(lane_id)
        if lane is None or lane_id not in self._staged_mb or self._staged_model.get(lane_id) != model:
            return False
        if lane.current_inference_job() is not None:
            return False
        pending = self._loading.get(lane_id)
        return pending is None or pending.model == model

    def _begin_sent_warms(self) -> None:
        """Start the read each warm message the scheduler sent this tick asks of an idle lane.

        The child honours a warm only while it idles holding the named model; one sent to a lane that has since
        taken a job, or that already runs a warm, starts nothing. A warm on a fully cached checkpoint is a
        zero-length read that still runs, so its pages are touched while the lane idles, as the child's prefetch
        touches them whether or not the host kept them.
        Protected models are touched before each warm (earliest pending most recent): a lane that loads next
        holds its pages in its working set, which the standby trim takes last. The world's LRU trim ignores
        protection, so the touch is what keeps the warm's reclaim off those pages. With ``idle_lane_warm`` off
        the message is ignored.
        """
        if not self.idle_lane_warm or self.host_ram is None:
            return
        for lane in self._process_map.values():
            pipe: object = lane.pipe_connection
            if not isinstance(pipe, Mock):
                continue
            sends = pipe.send.call_args_list
            first_unread = self._warm_messages_read.get(lane.process_id, 0)
            self._warm_messages_read[lane.process_id] = len(sends)
            for call in sends[first_unread:]:
                message = call.args[0] if call.args else None
                if isinstance(message, HordeWarmInferenceModelMessage):
                    self._begin_lane_warm(lane.process_id, model=message.horde_model_name)

    def _begin_lane_warm(self, lane_id: int, *, model: str) -> None:
        """Start one idle lane's re-read of ``model``'s reclaimed checkpoint pages, keyed by the lane."""
        assert self.host_ram is not None
        if lane_id in self._idle_lane_warms or not self._lane_idles_holding(lane_id, model=model):
            return
        model_class = self._model_class(model)
        if model_class is None:
            return
        checkpoint_mb, _private_mb = self._host_model_ram(model_class)
        for protected_model in self._warm_protected_models(model):
            self.host_ram.touch(protected_model)
        self._idle_lane_warms[lane_id] = _StagedPrefetch(
            model=model,
            checkpoint_mb=checkpoint_mb,
            started_at=self.now,
            read_seconds=self.host_ram.read_into_cache(model, checkpoint_mb),
            staged_at=None,
        )

    def _warm_protected_models(self, model: str) -> tuple[str, ...]:
        """The models a warm of ``model`` must not evict, in touch order: staged lanes', then pending, latest first.

        The pending models run up to and including the first undispatched job of ``model``, the job the parent's
        queue-order walk sent the warm for.
        """
        in_progress = {str(job.id_) for job in self._job_tracker.jobs_in_progress}
        staged_models = [
            owned.model
            for owned in (lane.current_inference_job() for lane in self._process_map.values())
            if owned is not None and owned.model is not None and str(owned.id_) not in self._occupancy
        ]
        earlier_pending_models: list[str] = []
        for job in self._job_tracker.jobs_pending_inference:
            if job.model is None or job.id_ is None:
                continue
            job_id = str(job.id_)
            if job_id in in_progress or job_id in self.job_windows:
                continue
            earlier_pending_models.append(job.model)
            if job.model == model:
                break
        return (*staged_models, *reversed(earlier_pending_models))

    def _touch_staged_prefetches(self) -> None:
        """Keep every staged lane's prefetched pages most recently used, and forget prefetches whose job left.

        hordelib touches the weights it prefetched, so a pressure eviction takes them after anything idle. An idle
        lane's warm is touched the same way while the lane idles holding its model, and forgotten once it does not.
        """
        assert self.host_ram is not None
        for job_id, prefetch in list(self._staged_prefetch.items()):
            window = self.job_windows.get(job_id)
            lane = self._process_map.get(window.lane_id) if window is not None else None
            owned = lane.current_inference_job() if lane is not None else None
            if owned is None or str(owned.id_) != job_id:
                del self._staged_prefetch[job_id]
                continue
            self.host_ram.touch(prefetch.model)
        for lane_id, warm in list(self._idle_lane_warms.items()):
            if not self._lane_idles_holding(lane_id, model=warm.model):
                del self._idle_lane_warms[lane_id]
                continue
            self.host_ram.touch(warm.model)

    def _checkpoint_read_seconds(
        self,
        job_id: str,
        *,
        model: str,
        checkpoint_mb: float,
    ) -> tuple[float, float, float]:
        """Return the disk read a committing job paid as an idle lane's warm, while staged, and after clearance.

        Without a prefetch the whole read follows clearance. With one, the time elapsed since the read began
        covers it up to its length, split at the dispatch that staged the job, and pages evicted in the meantime
        are read again after clearance; the after-clearance part never exceeds a read of the whole checkpoint.
        """
        assert self.host_ram is not None
        prefetch = self._staged_prefetch.pop(job_id, None)
        if prefetch is None:
            return 0.0, 0.0, self.host_ram.read_into_cache(model, checkpoint_mb)
        covered_seconds = min(prefetch.read_seconds, max(0.0, self.now - prefetch.started_at))
        staged_at = prefetch.started_at if prefetch.staged_at is None else prefetch.staged_at
        warm_seconds = min(covered_seconds, max(0.0, staged_at - prefetch.started_at))
        unfinished_seconds = prefetch.read_seconds - covered_seconds
        reread_seconds = self.host_ram.read_into_cache(model, checkpoint_mb)
        whole_read_seconds = checkpoint_mb / self.host_ram.read_mb_per_second
        return (
            warm_seconds,
            covered_seconds - warm_seconds,
            min(whole_read_seconds, unfinished_seconds + reread_seconds),
        )

    # -- clearance lease ----------------------------------------------------------------------------------

    def _advance_clearance(self) -> None:
        """Step every card's clearance controller, then move the lanes it cleared into their windows.

        The parent's own advance: the scheduler builds the snapshot, the controller decides, and the
        scheduler's full-price admission is what each chosen waiter is put through. A no-op when the lease is
        off, exactly as the manager's is when no card has a controller. Under two-phase clearance the scheduler's
        stage admission is passed as the step's ``stage_admit_fn``, as the manager passes it.
        """
        stage_admit_fn = self._scheduler.clearance_stage_admit_process if self.two_phase else None
        self._clearance_waiters_seen.clear()
        for device_index, controller in self._clearance_controllers.items():
            inputs = self._scheduler.build_clearance_inputs(device_index=device_index)
            self._clearance_waiters_seen.update(
                waiter.job_id for waiter in inputs.staged_waiters if waiter.job_id is not None
            )
            controller.step(
                inputs,
                admit_fn=self._scheduler.clearance_admit_process,
                stage_admit_fn=stage_admit_fn,
            )
        self._open_cleared_windows()

    def _clear_waiters_dispatched_this_tick(self) -> None:
        """Give each job the tick's dispatch pass staged its first clearance pass, in the tick that staged it.

        The manager's loop clears before it dispatches, as :meth:`step` does, but it loops every
        ``_loop_interval`` (0.1 s), so a job dispatched in one iteration is priced by the next one's clearance a
        fraction of a second later. A world tick spans several of those iterations, so pricing the job only at the
        next tick's pass would hold every dispatched job a whole tick before its first clearance pass. This pass
        stands for the next iteration's.

        It does only what the next iteration would do that the tick's first pass has not. A card with no newly
        staged job is not stepped. A waiter the first pass already saw is refused without being priced again, so
        it keeps its place in the slot order and its clocks and records are left as the first pass set them.
        Under two-phase clearance a card whose stage head the first pass already asked is not stepped either,
        because the stage pass would ask that head again, and the head always precedes a job dispatched after it.
        The step's grant retirement finds nothing new, since a dispatch seats a job only on a lane holding no
        grant. Its tail-overlap clause is evaluated again, now with the new waiter staged, so a denial in that
        clause is tallied once more for the tick.
        """
        stage_admit_fn = self._scheduler.clearance_stage_admit_process if self.two_phase else None
        stepped = False
        for device_index, controller in self._clearance_controllers.items():
            newly_staged = {
                lane.process_id
                for lane in self._process_map.values()
                if lane.device_index == device_index
                and lane.is_staged_short_of_sampling()
                and (job := lane.current_inference_job()) is not None
                and job.id_ is not None
                and str(job.id_) not in self._clearance_waiters_seen
            }
            if not newly_staged:
                continue
            inputs = self._scheduler.build_clearance_inputs(device_index=device_index)
            stage_head_already_asked = stage_admit_fn is not None and any(
                waiter.process_id not in newly_staged and controller.grant_state(waiter.process_id) is GrantState.IDLE
                for waiter in inputs.staged_waiters
            )
            if stage_head_already_asked:
                continue

            def admit_newly_staged(process_id: int, newly_staged: set[int] = newly_staged) -> bool:
                return process_id in newly_staged and self._scheduler.clearance_admit_process(process_id)

            controller.step(inputs, admit_fn=admit_newly_staged, stage_admit_fn=stage_admit_fn)
            stepped = True
        if stepped:
            self._open_cleared_windows()

    def _open_cleared_windows(self) -> None:
        """Start the load-and-sample window of every staged lane whose permit arrived, or whose wait ran out.

        The child's side of the handshake. It takes the permit the parent released and its weights then land
        on the card; if none has come by the time its bounded lease-acquire timeout is up, it samples anyway
        (hordelib's degraded path) and the window is unpriced. The world records that, because a lease that
        holds a waiter for room the card already had costs every such job the whole timeout in dead card time,
        and nothing else in a run distinguishes that from a merely slow schedule.

        The acquire goes through the lane's real lease proxy. A granted child rebases its free-VRAM view on the
        device free the grant carries and counts its own growth from that instant, as hordelib's clamp does at
        lease acquire; a child that waited out the timeout keeps its dispatch figure.

        Under two-phase clearance the child takes the stage permit first, as hordelib's lease hook does. A lane
        whose stage permit arrived alone commits its weights and waits on for its sample permit, still
        ``INFERENCE_PRIMED``; the sample grant then opens the window on weights already loading or loaded. A lane
        whose two permits arrived together takes both and runs as a single clear. The stage and the sample share
        the job's one acquire deadline.
        """
        for lane in list(self._process_map.values()):
            if lane.last_process_state != HordeProcessState.INFERENCE_PRIMED:
                continue
            job = lane.current_inference_job()
            if job is None or job.id_ is None:
                continue
            job_id = str(job.id_)
            if job_id in self._occupancy:
                # Cleared and still loading its weights: the window is already open.
                continue
            semaphore = self._clearance_semaphores.get(lane.process_id)
            proxy = self._clearance_proxies.get(lane.process_id)
            if semaphore is None or proxy is None:
                continue
            staged = self._staged_weights.get(lane.process_id)
            if staged is not None and staged.job_id != job_id:
                self._staged_weights.pop(lane.process_id, None)
                staged = None
            waiting_since = self._clearance_waiting_since.get(job_id, self.now)
            # The child's acquire blocks until the permit arrives or its timeout ends, and the proxy counts
            # any completed acquire as the job's one wait. A tick is not the end of that wait, so the permit is
            # looked for without being taken, and the proxy acquires only once the wait is over.
            sample_permit_available = _permit_available(semaphore)
            stage_semaphore = self._clearance_stage_semaphores.get(lane.process_id)
            stage_lease = proxy.stage_lease
            stage_permit_available = (
                staged is None
                and stage_semaphore is not None
                and stage_lease is not None
                and _permit_available(stage_semaphore)
            )
            if stage_permit_available and stage_lease is not None:
                # Taken whether or not the sample permit came with it: hordelib acquires the stage first either
                # way, so a single clear leaves no stage permit behind for the controller to reclaim.
                stage_lease.acquire(False)
                if not sample_permit_available:
                    self._stage_lane(job, lane_id=lane.process_id, stage_lease=stage_lease)
                    continue
                stage_lease.take_cleared_device_free_mb()
                stage_lease.take_cleared_sampling_reserve_mb()
            if (
                not sample_permit_available
                and (self.now - waiting_since) < CLEARANCE_LEASE_ACQUIRE_TIMEOUT_SECONDS - _CLOCK_EPSILON
            ):
                continue
            if proxy.acquire(False):
                self.clearance_grants.append((self.tick, lane.process_id, job_id))
                cleared_free_mb = proxy.take_cleared_device_free_mb()
                # A dispatch that carried no reading entered no clamp, so there is nothing to rebase.
                if cleared_free_mb is not None and self._dispatch_device_truth_mb.get(job_id) is not None:
                    self._dispatch_device_truth_mb[job_id] = cleared_free_mb
                    self._lane_charge_at_dispatch[job_id] = self._lane_charge_mb(lane.process_id)
                self._note_granted_sampling_reserve(job_id, proxy.take_cleared_sampling_reserve_mb())
            else:
                self.clearance_timeouts.append((self.tick, lane.process_id, job_id))
            self._clearance_waiting_since.pop(job_id, None)
            self._encode_staging_mb.pop(lane.process_id, None)
            self._dispatched_at[job_id] = self.tick
            self.first_dispatch.setdefault(job_id, self.tick)
            window = self.job_windows.get(job_id)
            if window is not None:
                window.cleared_at = self.now
            self._staged_weights.pop(lane.process_id, None)
            if staged is None:
                self._commit_staged_weights(job, lane_id=lane.process_id, encode_seconds=0.0)
            else:
                self._begin_occupancy(job, lane_id=lane.process_id, loaded_now=staged.loaded_now, staged=staged)
            occupancy = self._occupancy.get(job_id)
            if occupancy is not None and occupancy.sample_from > self.now + _CLOCK_EPSILON:
                self._cleared_load_until[lane.process_id] = occupancy.sample_from
            else:
                self._report_first_step(lane.process_id)

    def _stage_lane(self, job: ImageGenerateJobPopResponse, *, lane_id: int, stage_lease: ClearanceStageLease) -> None:
        """Take a stage grant on ``lane_id``: rebase the child's view on its figure and commit the weights alone.

        The child's clamp is rebased on the stage grant's device free before the upload, as hordelib rebases it
        before its early ``load_models_gpu``, so the weight load is judged against what the parent admitted it
        against. The encode working set stays on the card until the sample grant, which is where the full
        commit takes it off, unless ``text_encoder_released_before_wait`` took it off before the wait.
        """
        job_id = str(job.id_)
        self.stage_grants.append((self.tick, lane_id, job_id))
        staged_free_mb = stage_lease.take_cleared_device_free_mb()
        if staged_free_mb is not None and self._dispatch_device_truth_mb.get(job_id) is not None:
            self._dispatch_device_truth_mb[job_id] = staged_free_mb
            self._lane_charge_at_dispatch[job_id] = self._lane_charge_mb(lane_id)
        self._note_granted_sampling_reserve(job_id, stage_lease.take_cleared_sampling_reserve_mb())
        self._stage_weights(job, lane_id=lane_id)

    def _note_granted_sampling_reserve(self, job_id: str, reserve_mb: float | None) -> None:
        """Keep the activation reserve a grant carried for ``job_id``, which bounds the job's weight load."""
        if reserve_mb is not None:
            self._granted_sampling_reserve_mb[job_id] = reserve_mb

    # -- closed-loop occupancy ----------------------------------------------------------------------------

    def _begin_occupancy(
        self,
        job: ImageGenerateJobPopResponse,
        *,
        lane_id: int,
        loaded_now: bool,
        encode_seconds: float = 0.0,
        staged: _StagedWeights | None = None,
    ) -> None:
        """Give a dispatched job its load, sample and decode phases and charge its sampling transient.

        A job that landed on weights already committed to the device pays no load phase, which is the whole of
        what retention and same-model routing buy. The transient is charged from dispatch rather than from the
        first tick that observes the sampling window, because a window shorter than one tick would otherwise
        never be seen on the card at all; it is released when sampling ends, so the decode tail carries only
        the weights, plus the VAE's decode spike where the row models per-phase residency.

        ``staged`` is the onset phase of a two-phase clearance: the weights were committed, counted and timed at
        the stage grant, so this charges the activation alone and starts sampling once the staged load is done.
        """
        job_id = str(job.id_)
        model = job.model
        assert model is not None
        self.dispatch_lanes.append((model, lane_id))
        if loaded_now and staged is None:
            self.weight_uploads += 1
        predicted_weights_mb = self._job_weights_mb(job)
        weights_mb = self._actual_charge_mb(predicted_weights_mb)
        baseline = self._scheduler._model_metadata.get_baseline(model)
        # Both halves of the footprint are priced off what the scheduler's own forecast predicted, or off the
        # row's stated truth where it gives one, so an undershoot is the single factor between that figure and
        # what the card is really asked to hold.
        phased = self.phase_resident_components and not self._scheduler._is_disaggregation_class_eligible(job)
        if self.true_footprint_mb is not None:
            transient_mb = self._actual_charge_mb(max(0.0, self.true_footprint_mb(job)[1]))
        else:
            predicted_peak_mb = (
                predict_job_sampler_only_vram_mb(job, baseline)
                if phased
                else predict_job_sampling_vram_mb(job, baseline)
            ) or predicted_weights_mb
            transient_mb = self._actual_charge_mb(max(0.0, predicted_peak_mb - predicted_weights_mb))
        decode_spike_mb = self._actual_charge_mb(predict_job_decode_spike_mb(job, baseline) or 0.0) if phased else 0.0
        megapixels = float(job.payload.width * job.payload.height * (job.payload.n_iter or 1)) / (1024.0 * 1024.0)
        if staged is None:
            load = self._load_phase(job, lane_id=lane_id, loaded_now=loaded_now, weights_mb=weights_mb)
            loaded_at = self.now + load.load_seconds
        else:
            loaded_at = max(self.now, staged.loaded_until)
        per_step = _SAMPLE_SECONDS_PER_STEP_PER_MEGAPIXEL.get(
            str(baseline),
            _DEFAULT_SAMPLE_SECONDS_PER_STEP_PER_MEGAPIXEL,
        )
        sample_seconds = self.sample_seconds_by_job.get(job_id)
        if sample_seconds is None:
            sample_seconds = max(0.0, float(job.payload.ddim_steps or 0)) * per_step * megapixels
        decode_seconds = self.decode_seconds_by_job.get(job_id)
        if decode_seconds is None:
            decode_seconds = (
                _DECODE_SECONDS_PER_MEGAPIXEL.get(str(baseline), _DEFAULT_DECODE_SECONDS_PER_MEGAPIXEL) * megapixels
            )
        # The activation is the child's second allocation for this job, so it passes the same shortfall
        # arithmetic the load did, against a believed free the load has already eaten into. It cannot be
        # streamed, so what relief it gets comes out of the lane's support components under partial_loads and
        # then out of weights, and every megabyte of weights left off the card is fetched across the bus on each
        # step that needs it.
        transient_mb = self._child_admit_charge(
            lane_id=lane_id,
            job_id=job_id,
            model=model,
            charge_mb=transient_mb,
            weight_load=False,
            activation=True,
        )
        offloaded_mb = self._offloaded_mb.get(lane_id, 0.0)
        if offloaded_mb > 0.0 and weights_mb > 0.0:
            sample_seconds *= 1.0 + _OFFLOAD_SAMPLING_PENALTY * min(1.0, offloaded_mb / weights_mb)
        # A disaggregated sampler's window opens only once the encode lane hands it the conditioning, so the
        # encode wait sits between the dispatch and the first step rather than inside the sampling figure.
        sample_from = loaded_at + encode_seconds
        sample_until = sample_from + sample_seconds
        total_steps = max(0, int(job.payload.ddim_steps or 0))
        copy_mb = 0.0
        if self.partial_loads:
            settled_copy_mb = self._lane_copy_mb.pop(lane_id, None)
            copy_mb = (
                settled_copy_mb
                if settled_copy_mb is not None
                else self._resident_mb.get(lane_id, weights_mb) + self._offloaded_mb.get(lane_id, 0.0)
            )
        occupancy = _SlotOccupancy(
            job_id=job_id,
            lane_id=lane_id,
            model=model,
            weights_mb=self._resident_mb.get(lane_id, weights_mb),
            transient_mb=transient_mb,
            sample_from=sample_from,
            sample_until=sample_until,
            decode_until=sample_until + decode_seconds,
            transient_charged=True,
            decode_spike_mb=decode_spike_mb,
            step_seconds=sample_seconds / total_steps if total_steps > 0 else 0.0,
            total_steps=total_steps,
            copy_mb=copy_mb,
        )
        self._occupancy[job_id] = occupancy
        self._transient_mb[lane_id] = self._transient_mb.get(lane_id, 0.0) + occupancy.transient_mb
        window = self.job_windows.get(job_id)
        if window is not None:
            window.sample_from = sample_from
            window.sample_until = sample_until
            if staged is None:
                self._record_load_on_window(window, loaded_now=loaded_now, load=load)
        self._sync_reported_vram()

    def _load_phase(
        self,
        job: ImageGenerateJobPopResponse,
        *,
        lane_id: int,
        loaded_now: bool,
        weights_mb: float,
    ) -> _LoadPhase:
        """Return how long committing ``job``'s weights on ``lane_id`` takes, and the disk reads inside it.

        A job whose weights were already on the device pays nothing, and forgets any prefetch its lane began.
        Under ``partial_loads`` the weights term is what the commit put on the card, so a partial load pays for
        its loaded part and a job on weights already there pays for any offload it returned.
        """
        job_id = str(job.id_)
        moved_mb = self._pending_load_mb.pop(job_id, None)
        if moved_mb is not None:
            weights_mb = moved_mb
            if not loaded_now:
                self._staged_prefetch.pop(job_id, None)
                return _LoadPhase(load_seconds=(moved_mb / 1024.0) * self.load_seconds_per_gb)
        model_class = self._model_class(job.model or "")
        if not loaded_now or self.host_ram is None or model_class is None:
            self._staged_prefetch.pop(job_id, None)
            return _LoadPhase(load_seconds=0.0 if not loaded_now else (weights_mb / 1024.0) * self.load_seconds_per_gb)
        # The weights come from the lane's mapped checkpoint, so pages the host reclaimed while the lane idled
        # are read from disk first, less whatever a warm or a staged prefetch already read; a monolithic job
        # also brings its text encoder and VAE across.
        checkpoint_mb, _private_mb = self._host_model_ram(model_class)
        warm_read_seconds, staged_read_seconds, cleared_read_seconds = self._checkpoint_read_seconds(
            job_id,
            model=model_class.name,
            checkpoint_mb=checkpoint_mb,
        )
        support_mb = (
            0.0 if self._scheduler._is_disaggregation_class_eligible(job) else _support_component_mb(model_class)
        )
        return _LoadPhase(
            load_seconds=(weights_mb / 1024.0) * self.load_seconds_per_gb
            + (cleared_read_seconds + (support_mb / 1024.0) * self.load_seconds_per_gb),
            warm_read_seconds=warm_read_seconds,
            staged_read_seconds=staged_read_seconds,
            cleared_read_seconds=cleared_read_seconds,
        )

    def _record_load_on_window(self, window: _JobWindow, *, loaded_now: bool, load: _LoadPhase) -> None:
        """Mutate ``window`` to record the load its job's weights began at this instant."""
        window.load_from = self.now
        window.loaded_now = loaded_now
        window.load_seconds = load.load_seconds
        window.disk_read_seconds = load.warm_read_seconds + load.staged_read_seconds + load.cleared_read_seconds
        window.warm_read_seconds = load.warm_read_seconds
        window.staged_read_seconds = load.staged_read_seconds
        window.cleared_read_seconds = load.cleared_read_seconds

    async def _advance_occupancy(self) -> None:
        """Advance each held lane through its phases, crediting duty and completing the jobs that finished."""
        window_start = self.now - self.tick_seconds
        for occupancy in list(self._occupancy.values()):
            sampled_until = min(self.now, occupancy.sample_until)
            sampled_seconds = max(0.0, sampled_until - max(window_start, occupancy.sample_from))
            self.sampling_slot_seconds += sampled_seconds
            card = self._card_of(occupancy.lane_id)
            self.sampling_slot_seconds_by_card[card] = self.sampling_slot_seconds_by_card[card] + sampled_seconds
            if self.host_ram is not None and sampled_seconds > 0.0:
                # A sampling job reads its mapped weights, so its pages are the last a pressure eviction takes.
                self.host_ram.touch(occupancy.model)
            if occupancy.sampled_weight_set_mb is None and self.now >= occupancy.sample_until:
                # Read before the decode tail can unload any of them, so it is the set the job sampled beside.
                occupancy.sampled_weight_set_mb = self._lane_weight_set_mb(occupancy.lane_id)
            if occupancy.transient_charged and self.now >= occupancy.sample_until:
                self._release_transient(occupancy)
                if self.now < occupancy.decode_until:
                    self._charge_decode_spike(occupancy)
            if self.now >= occupancy.decode_until:
                await self._complete_occupancy(occupancy)
        self._sync_reported_vram()

    def _report_step_progress(self) -> None:
        """Report each sampling lane's newest completed step through the parent's heartbeat path.

        The clearance controller's tail overlap extrapolates the outgoing sampler's remaining seconds from its
        step position and the instant of its first step. ``ProcessMap`` stamps that instant on the wall clock
        while the scheduler reads it against its injected clock, so the first step is restamped on the world's
        clock at the instant it completed.
        """
        for occupancy in self._occupancy.values():
            if occupancy.total_steps <= 0 or occupancy.step_seconds <= 0.0:
                continue
            lane = self._process_map.get(occupancy.lane_id)
            if lane is None or lane.last_process_state != HordeProcessState.INFERENCE_STARTING:
                continue
            sampled_seconds = min(self.now, occupancy.sample_until) - occupancy.sample_from
            completed_steps = min(
                occupancy.total_steps,
                int((sampled_seconds + _CLOCK_EPSILON) / occupancy.step_seconds),
            )
            if completed_steps < 1 or completed_steps == lane.last_current_step:
                continue
            first_report = lane.current_first_step_at is None
            self._process_map.on_heartbeat(
                occupancy.lane_id,
                heartbeat_type=HordeHeartbeatType.INFERENCE_STEP,
                percent_complete=int(100 * completed_steps / occupancy.total_steps),
                current_step=completed_steps,
                total_steps=occupancy.total_steps,
            )
            if first_report:
                lane.current_first_step_at = occupancy.sample_from + occupancy.step_seconds

    def _note_first_steps(self) -> None:
        """Hand the performance model each sampling job's seconds from dispatch to its first step, once per job.

        The manager does this on a job's first step heartbeat, and the model files the figure under the job's
        signature at finalization, so a dispatch rule reading learned overheads sees them in a run. Both instants
        are the world's, since the scheduler stamps the lane's dispatch on the wall clock, which a run outpaces.
        """
        if self.performance_model is None:
            return
        for occupancy in self._occupancy.values():
            if occupancy.job_id in self._first_step_noted:
                continue
            lane = self._process_map.get(occupancy.lane_id)
            if lane is None or lane.last_process_state != HordeProcessState.INFERENCE_STARTING:
                continue
            first_step_at = occupancy.sample_from + occupancy.step_seconds
            window = self.job_windows.get(occupancy.job_id)
            if window is None or self.now < first_step_at:
                continue
            self._first_step_noted.add(occupancy.job_id)
            self.performance_model.note_first_step(
                occupancy.job_id,
                overhead_seconds=first_step_at - window.dispatched_at,
            )

    def _report_device_load(self, lane_id: int, window: _JobWindow) -> None:
        """Report a finished job's device load as the ``ram_to_vram`` phase its job metrics carry.

        One event covers the whole load the cleared window paid (unfinished read, weights and support
        components), so the card's learned load figure is the time a handoff has to hide.
        """
        moved_weights = window.loaded_now or window.load_returned_mb > 0.0
        if not moved_weights or window.load_seconds <= 0.0:
            return
        self._process_map.on_job_metrics(
            lane_id,
            JobPhaseMetrics(
                model_loads=[
                    ModelLoadEvent(
                        model_name=window.model,
                        phase="ram_to_vram",
                        duration_seconds=window.load_seconds,
                        timestamp=self.now,
                    ),
                ],
            ),
        )

    def _report_sampling_rate(self, lane: HordeProcessInfo, occupancy: _SlotOccupancy) -> None:
        """Hand the performance model a finished job's sampling rate, as the job metrics sent with its result do.

        The rate is the steps over the window the job actually sampled for, so an offloaded job teaches the
        model its slower rate, as hordelib's collector reports it.
        """
        if self.performance_model is None or occupancy.total_steps <= 0:
            return
        duration_seconds = occupancy.sample_until - occupancy.sample_from
        if duration_seconds <= 0.0:
            return
        self.performance_model.on_job_metrics(
            HordeJobMetricsMessage(
                process_id=lane.process_id,
                process_launch_identifier=lane.process_launch_identifier,
                info="Job metrics",
                job_id=occupancy.job_id,
                phase_metrics=JobPhaseMetrics(
                    sampling=SamplingStats(
                        steps_completed=occupancy.total_steps,
                        total_steps=occupancy.total_steps,
                        duration_seconds=duration_seconds,
                        iterations_per_second=occupancy.total_steps / duration_seconds,
                    ),
                ),
            ),
        )

    def _report_sampled_weight_set(self, job: ImageGenerateJobPopResponse, occupancy: _SlotOccupancy) -> None:
        """Give the dispatcher a finished job's resident weights, as the measured footprint in its job metrics does.

        The metrics reach the parent ahead of the job's result, and the job's sampling peak commits on the next
        memory report. The dispatcher's own commit then decides whether the job sampled with its weights whole and,
        if it did, learns its peak less those weights under the ``SAMPLE_ACTIVATION`` key, bounded by the job's
        sampler-only seed. That key is what clearance prices a grant's activation reserve from, per job class.
        """
        if occupancy.sampled_weight_set_mb is None:
            return
        running = self._dispatcher._job_sampling_peaks.get(job.id_)
        if running is not None:
            running.peak_resident_weights_mb = occupancy.sampled_weight_set_mb

    def _release_transient(self, occupancy: _SlotOccupancy) -> None:
        """Give the card back the activation a finished sampling window was holding."""
        if not occupancy.transient_charged:
            return
        occupancy.transient_charged = False
        remaining = self._transient_mb.get(occupancy.lane_id, 0.0) - occupancy.transient_mb
        if remaining > 1.0:
            self._transient_mb[occupancy.lane_id] = remaining
        else:
            self._transient_mb.pop(occupancy.lane_id, None)

    def _charge_decode_spike(self, occupancy: _SlotOccupancy) -> None:
        """Charge the VAE decode activation for the decode tail, through the child's shortfall arithmetic."""
        if occupancy.decode_spike_mb <= 0.0 or occupancy.decode_charged_mb > 0.0:
            return
        if self.partial_loads:
            self._unload_own_weights_for_decode(occupancy)
        committed_mb = self._child_admit_charge(
            lane_id=occupancy.lane_id,
            job_id=occupancy.job_id,
            model=occupancy.model,
            charge_mb=occupancy.decode_spike_mb,
            weight_load=False,
        )
        occupancy.decode_charged_mb = committed_mb
        self._transient_mb[occupancy.lane_id] = self._transient_mb.get(occupancy.lane_id, 0.0) + committed_mb

    def _unload_own_weights_for_decode(self, occupancy: _SlotOccupancy) -> None:
        """Fund a decode spike from the lane's own diffusion weights, then its support components, and count both.

        The VAE load asks ComfyUI for the decode working set, and ComfyUI's free-memory pass frees it from the
        other models its process holds, which are the diffusion model, partially, and a text encoder still on the
        card.
        hordelib's CPU-origin retention makes either unload a release, so it costs no time. The weights join the
        lane's host-RAM remainder, and the next job of the model pays to return them. A lane whose partial load
        left little or nothing of its weights on the card funds the rest of its spike from the encoder instead
        of allocating past the card.
        """
        lane_id = occupancy.lane_id
        window = self.job_windows.get(occupancy.job_id)
        believed_free_mb = self._child_believed_free_mb(lane_id, occupancy.job_id)
        shortfall_mb = (occupancy.decode_spike_mb + _CHILD_FREE_MARGIN_MB) - believed_free_mb
        unloaded_mb = min(shortfall_mb, self._resident_mb.get(lane_id, 0.0))
        if unloaded_mb > 0.0:
            self._resident_mb[lane_id] = self._resident_mb.get(lane_id, 0.0) - unloaded_mb
            self._offloaded_mb[lane_id] = self._offloaded_mb.get(lane_id, 0.0) + unloaded_mb
            if window is not None:
                window.decode_unloads += 1
                window.decode_unloaded_mb += unloaded_mb
            self.child_shortfall_frees.append(
                f"tick {self.tick}: lane {lane_id} unloaded {unloaded_mb:.0f}MB of {occupancy.model} to fund a "
                f"{occupancy.decode_spike_mb:.0f}MB decode",
            )
            self._sync_reported_vram()
        support_released_mb = min(shortfall_mb - max(0.0, unloaded_mb), self._support_resident_mb.get(lane_id, 0.0))
        if support_released_mb <= 0.0:
            return
        self._release_support_components(lane_id, support_released_mb)
        if window is not None:
            window.decode_support_released_mb += support_released_mb
        self.child_shortfall_frees.append(
            f"tick {self.tick}: lane {lane_id} released {support_released_mb:.0f}MB of support components to fund "
            f"a {occupancy.decode_spike_mb:.0f}MB decode",
        )

    def _release_decode_spike(self, occupancy: _SlotOccupancy) -> None:
        """Give the card back the decode activation a finished job was holding."""
        if occupancy.decode_charged_mb <= 0.0:
            return
        remaining = self._transient_mb.get(occupancy.lane_id, 0.0) - occupancy.decode_charged_mb
        occupancy.decode_charged_mb = 0.0
        if remaining > 1.0:
            self._transient_mb[occupancy.lane_id] = remaining
        else:
            self._transient_mb.pop(occupancy.lane_id, None)

    def _retained_weights_mb(self, occupancy: _SlotOccupancy) -> float:
        """Return what a retained job leaves of its model's weights on the card.

        Off ``partial_loads`` the device copy the job began sampling with. Under it, the copy less whatever stays
        in host RAM, so an offload and a decode unload survive into the next job on the lane.
        """
        if not self.partial_loads:
            return occupancy.weights_mb
        return max(0.0, occupancy.copy_mb - self._offloaded_mb.get(occupancy.lane_id, 0.0))

    def _copy_to_ram_mb(self, occupancy: _SlotOccupancy) -> float:
        """Return the staged figure for a model that leaves the card at its job's end.

        Under ``partial_loads`` the whole copy goes back to the RAM cache, its offloaded part included, and the
        support components leave with the model.
        """
        if not self.partial_loads:
            return occupancy.weights_mb
        self._offloaded_mb.pop(occupancy.lane_id, None)
        self._support_resident_mb.pop(occupancy.lane_id, None)
        return occupancy.copy_mb

    async def _complete_occupancy(self, occupancy: _SlotOccupancy) -> None:
        """Finish one job: hand it onward, settle its retention grant, and apply the grant to the card.

        The settle mirrors the parent's own result path, which resolves the grant the dispatch stamped on the
        slot into its retained-resident record. What the card then does follows from that record: a granted
        model's weights stay committed to the device for the next job to reuse, and an ungranted one is
        returned by the child's explicit end-of-job evictor, leaving the checkpoint in the child's RAM cache
        for a reload. Under the legacy unload regime the child returns the card regardless of what was asked,
        so the device loses the weights whatever the record says. On a card in ``job_end_vram_unload_cards`` the
        weights of a granted job also leave the card. The child then reports the model out of VRAM, as it does
        when it frees a granted copy without a command from the parent.
        """
        job_id = occupancy.job_id
        self._occupancy.pop(job_id, None)
        self._dispatch_device_truth_mb.pop(job_id, None)
        self._lane_charge_at_dispatch.pop(job_id, None)
        self._granted_sampling_reserve_mb.pop(job_id, None)
        if not self.partial_loads:
            # A streaming decision belongs to the job that made it: the next job on this lane runs the shortfall
            # arithmetic afresh against whatever the card then holds.
            self._offloaded_mb.pop(occupancy.lane_id, None)
        self._release_transient(occupancy)
        self._release_decode_spike(occupancy)
        job = next((tracked for tracked in self._job_tracker.jobs_in_progress if str(tracked.id_) == job_id), None)
        if job is None:
            return
        if self.learned_footprints:
            self._report_sampled_weight_set(job, occupancy)
        job_info = HordeJobInfo(
            sdk_api_job_info=job,
            job_image_results=[HordeImageResult(image_bytes=b"raw")],
            state=GENERATION_STATE.ok,
            censored=False,
            time_popped=self.now,
        )
        if job.payload.post_processing:
            await self._job_tracker.queue_for_post_processing(job_info)
        else:
            await self._job_tracker.queue_for_safety(job_info)
        # The result handler counts every inference result, and the popper's warm-up rule reads that count.
        await self._job_tracker.increment_jobs_completed()
        self.completed_jobs += 1
        self.completed_job_ids.append(job_id)
        self._dispatched_at.pop(job_id, None)
        self._lane_of.pop(job_id, None)
        self._release_sampler_pin(occupancy.lane_id)
        lane = self._process_map.get(occupancy.lane_id)
        if lane is None:
            return
        # The parent's own result path, in its order: a result for a job the slot still owns resolves that
        # job's grant, the slot's in-flight sampling stamps retire, and the slot gives up its execution
        # ownership. A slot that kept the ownership record would keep reading as the executor of a job that
        # has finished, and dispatch selection would pass it over for the rest of the run.
        owned = lane.current_inference_job()
        window = self.job_windows.get(job_id)
        if window is not None:
            window.retention_granted = lane.retention_granted_model == occupancy.model
        if owned is None or str(owned.id_) == job_id:
            lane.settle_retention_after_job()
        lane.current_inference_started_at = None
        lane.current_first_step_at = None
        lane.current_job_expected_sampling_seconds = None
        lane.retire_inference_ownership(job)
        self._report_sampling_rate(lane, occupancy)
        if self.tail_overlap and window is not None:
            # The child's job metrics arrive with its result.
            self._report_device_load(occupancy.lane_id, window)
        if self._reports_step_progress:
            # The child's return to WAITING_FOR_JOB clears the job-scoped step position, so a stale final step
            # is not taken for the next job's progress.
            self._process_map.reset_heartbeat_state(occupancy.lane_id)
        # A finished child returns to WAITING_FOR_JOB whether or not its model stayed resident. That is not
        # cosmetic: PRELOADED_MODEL reads as busy, and a busy slot is refused by every eviction actuator, so a
        # retaining slot parked in it would hold weights nothing could ever ask back.
        lane.last_process_state = HordeProcessState.WAITING_FOR_JOB
        lane.last_control_flag = None
        retained = lane.retained_resident_model == occupancy.model and not self._legacy_unload_regime()
        child_evicted = (
            occupancy.lane_id in self._granted_resident_evicted
            or self._card_of(occupancy.lane_id) in self.job_end_vram_unload_cards
        )
        self._granted_resident_evicted.discard(occupancy.lane_id)
        if retained and child_evicted:
            # The grant was settled onto the slot for weights that the child already freed or frees at the end of
            # this job. The child closes that gap. The device is empty at the end of a run that was meant to stay
            # resident, so the child reports the model out of VRAM. A parent-commanded unload sends the same state
            # change, and the same production reconciliation handles it. Without that report the record lists
            # weights that are not on the device, and the rest of the session is priced and routed against it.
            self._resident_mb.pop(occupancy.lane_id, None)
            self._resident_model.pop(occupancy.lane_id, None)
            self._staged_mb[occupancy.lane_id] = self._copy_to_ram_mb(occupancy)
            self._staged_model[occupancy.lane_id] = occupancy.model
            self._process_map.on_model_vram_clear(occupancy.lane_id)
            if lane.retained_resident_model is None:
                self._model_map.update_entry(
                    occupancy.model,
                    load_state=ModelLoadState.LOADED_IN_RAM,
                    process_id=occupancy.lane_id,
                )
            else:
                self._model_map.update_entry(
                    occupancy.model,
                    load_state=ModelLoadState.LOADED_IN_VRAM,
                    process_id=occupancy.lane_id,
                )
            return
        if retained:
            # The explicit end-of-job evictor returns everything the grant does not cover, so a slot that
            # loaded beside stale weights is back to carrying exactly the model it retains.
            self._resident_mb[occupancy.lane_id] = self._retained_weights_mb(occupancy)
            self._resident_model[occupancy.lane_id] = occupancy.model
            self._model_map.update_entry(
                occupancy.model,
                load_state=ModelLoadState.LOADED_IN_VRAM,
                process_id=occupancy.lane_id,
            )
            return
        self._resident_mb.pop(occupancy.lane_id, None)
        self._resident_model.pop(occupancy.lane_id, None)
        self._staged_mb[occupancy.lane_id] = self._copy_to_ram_mb(occupancy)
        self._staged_model[occupancy.lane_id] = occupancy.model
        self._model_map.update_entry(
            occupancy.model,
            load_state=ModelLoadState.LOADED_IN_RAM,
            process_id=occupancy.lane_id,
        )

    def _legacy_unload_regime(self) -> bool:
        """Whether the escape hatch has the child returning the card at the end of every prompt."""
        return self._scheduler._runtime_config.bridge_data.legacy_comfy_vram_unload is True

    def _register_clearance_lane(self, lane_id: int) -> None:
        """Give ``lane_id`` a fresh clearance proxy and register it with its card's controller.

        The spawn site builds every inference child its own proxy, whether the lane is part of the first pool or
        a lane a residency's teardown later regrows, so a lane the world adds is clearable like any other.
        """
        mp_context = multiprocessing.get_context()
        clearance = mp_context.BoundedSemaphore(1)
        clearance.acquire()
        self._clearance_semaphores[lane_id] = clearance
        stage = None
        staged_device_free = None
        staged_sampling_reserve = None
        if self.two_phase:
            stage = mp_context.BoundedSemaphore(1)
            stage.acquire()
            staged_device_free = mp_context.Value("d", math.nan)
            staged_sampling_reserve = mp_context.Value("d", math.nan)
            self._clearance_stage_semaphores[lane_id] = stage
        proxy = ClearanceLeaseProxy(
            clearance=clearance,
            done=mp_context.Semaphore(0),
            cleared_device_free=mp_context.Value("d", math.nan),
            stage=stage,
            staged_device_free=staged_device_free,
            cleared_sampling_reserve=mp_context.Value("d", math.nan),
            staged_sampling_reserve=staged_sampling_reserve,
        )
        self._clearance_proxies[lane_id] = proxy
        self._clearance_controllers[self._card_of(lane_id)].register(lane_id, proxy)

    def _forget_clearance_lane(self, lane_id: int) -> None:
        """Drop a retired lane's proxy and permits, and its grant state, as the parent does for a replaced child."""
        controller = self._clearance_controllers.get(self._card_of(lane_id))
        if controller is not None:
            controller.note_child_replaced(lane_id)
        self._clearance_proxies.pop(lane_id, None)
        self._clearance_semaphores.pop(lane_id, None)
        self._clearance_stage_semaphores.pop(lane_id, None)

    def scale_inference_processes(
        self,
        target_count: int,
        *,
        device_index: int | None = None,
        protected_model: str | None = None,
        pressure_shortfall_mb: float | None = None,
        spared_process_id: int | None = None,
    ) -> int:
        """Grow or shrink the lane pool toward ``target_count``, returning the count after scaling.

        Which lane a shrink takes is production's answer, not this world's: the disallowed set is built the
        way the lifecycle builds it (a residency's shrink protects its holder by model name through
        ``protected_model``, plus the slot the caller already committed to through ``spared_process_id``) and
        the victim itself comes from
        :meth:`~horde_worker_regen.process_management.lifecycle.process_lifecycle.ProcessLifecycleManager
        ._select_inference_process_to_scale_down`. A world-local idleness predicate would carry whatever the
        production selector's did, so it could never disagree with it, and the two defects that reached
        production are both selectors calling a committed slot idle. What stays local is the pool bookkeeping
        a chosen victim causes: retiring the lane returns its VRAM, its map entry and its context to the card.

        Growth restores empty lanes up to the pool's provisioned ceiling. Under ``lane_start_seconds`` a restored
        lane is ``PROCESS_STARTING``, with no context on the card, until its start completes.
        """
        selector = self._scale_down_selector
        while len(self._inference_lanes()) > target_count:
            if protected_model is not None:
                disallowed = selector._whole_card_protected_processes(protected_model, device_index)
            else:
                # The stand-in lifecycle answers the queued-model protection with an empty list, which is the
                # pool contract these rows are written against: a lane holding a queued model is stoppable.
                disallowed = []
            if spared_process_id is not None and spared_process_id not in disallowed:
                disallowed = [*disallowed, spared_process_id]
            victim = selector._select_inference_process_to_scale_down(
                disallowed_processes=disallowed,
                pressure_shortfall_mb=pressure_shortfall_mb,
                preloaded_siblings_stoppable=protected_model is not None,
            )
            if victim is None:
                break
            self._retire_lane(victim.process_id)
        while len(self._inference_lanes()) < min(target_count, self._lane_ceiling):
            lane_id = max((lane.process_id for lane in self._inference_lanes()), default=-1) + 1
            starting = self.lane_start_seconds > 0.0
            self._process_map[lane_id] = make_mock_process_info(
                lane_id,
                model_name=None,
                state=HordeProcessState.PROCESS_STARTING if starting else HordeProcessState.WAITING_FOR_JOB,
                device_index=self._lane_cards.get(lane_id, self._safety_card_index),
            )
            if starting:
                self._lane_starts_until[lane_id] = self.now + self.lane_start_seconds
            if self.clearance_lease:
                self._register_clearance_lane(lane_id)
        self._sync_reported_vram()
        return len(self._inference_lanes())

    def _retire_lane(self, lane_id: int) -> None:
        """Remove a lane from the pool, releasing its context, its resident weights, and its map entry."""
        if self.host_ram is not None:
            self.host_ram.evict(lane_id)
            self.host_ram.private_mb.pop(lane_id, None)
        lane = self._process_map.get(lane_id)
        if lane is not None:
            self._record_committed_slot_retirement(lane)
            self._process_map.retire_process(lane, reason="whole-card residency teardown")
        self._resident_mb.pop(lane_id, None)
        self._resident_model.pop(lane_id, None)
        self._staged_mb.pop(lane_id, None)
        self._loading.pop(lane_id, None)
        self._transient_mb.pop(lane_id, None)
        self._encode_staging_mb.pop(lane_id, None)
        self._offloaded_mb.pop(lane_id, None)
        self._support_resident_mb.pop(lane_id, None)
        self._lane_starts_until.pop(lane_id, None)
        self._held_component_mb.pop(lane_id, None)
        self._unretained_component_mb.pop(lane_id, None)
        self._granted_resident_evicted.discard(lane_id)
        self._unload_due_at.pop(lane_id, None)
        self._unload_leaked.discard(lane_id)
        self._drop_occupancy_on(lane_id)
        if self.clearance_lease:
            self._forget_clearance_lane(lane_id)
        if lane is None:
            return
        name = lane.loaded_horde_model_name
        if name is not None:
            entry = self._model_map.root.get(name)
            if entry is not None and entry.process_id == lane_id:
                self._model_map.root.pop(name, None)

    def _record_committed_slot_retirement(self, lane: HordeProcessInfo) -> None:
        """Note a retirement of a slot the parent had already committed to, at the retirement itself.

        Three commitments outlive whatever the lane's child is currently reporting, and each one makes the
        slot something other than spare capacity: an owned dispatched job (a pinned sampler waiting on the
        encode lane owns its job while reporting itself idle), a load in flight, and the slot a whole-card
        pre-stage is loading its head into (recorded on the residency before any lane includes its model
        name). Reading them here rather than judging the run by its outcome is what makes the verdict name
        the seam: the alternative, a job that never finished or a residency that never converged, is several
        ticks downstream of the decision and reachable by unrelated causes.
        """
        owned = lane.current_inference_job()
        if owned is not None:
            self.committed_slot_retirements.append(
                f"tick {self.tick}: lane {lane.process_id} was retired while owning dispatched job "
                f"{str(owned.id_)[:8]} ({owned.model}), reporting {lane.last_process_state.name}",
            )
        if lane.last_process_state in (HordeProcessState.PRELOADING_MODEL, HordeProcessState.DOWNLOADING_MODEL):
            self.committed_slot_retirements.append(
                f"tick {self.tick}: lane {lane.process_id} was retired mid-load, reporting "
                f"{lane.last_process_state.name}",
            )
        for device_index, state in self._scheduler._whole_card_ledger.held():
            if state.prestage_process_id == lane.process_id:
                self.committed_slot_retirements.append(
                    f"tick {self.tick}: lane {lane.process_id} was retired while it was the pre-stage target "
                    f"for whole-card head {state.model} on device {device_index}",
                )

    def _drop_occupancy_on(self, lane_id: int) -> None:
        """Forget the hold a lane that has gone away was carrying, so no later tick completes its job."""
        self._granted_resident_evicted.discard(lane_id)
        self._release_sampler_pin(lane_id)
        self._cleared_load_until.pop(lane_id, None)
        self._staged_weights.pop(lane_id, None)
        for job_id, occupancy in list(self._occupancy.items()):
            if occupancy.lane_id == lane_id:
                self._occupancy.pop(job_id, None)
                self._dispatch_device_truth_mb.pop(job_id, None)
                self._lane_charge_at_dispatch.pop(job_id, None)

    # -- disturbances -------------------------------------------------------------------------------------

    def kill_lane_holding(self, model: _ModelClass) -> bool:
        """Kill the lane holding (or loading) ``model`` and replace it with a fresh empty lane.

        Mirrors the lifecycle's replacement of a dead inference process: the dead lane leaves the map (taking
        its model-map entry and its VRAM with it) and a new, empty lane of the same id takes its place.

        Returns:
            True when a matching lane was replaced; False when the requested disturbance had no target.
        """
        victim: int | None = None
        for lane in self._process_map.values():
            if lane.loaded_horde_model_name == model.name:
                victim = lane.process_id
                break
        if victim is None:
            for lane_id, pending in self._loading.items():
                if pending.model == model.name:
                    victim = lane_id
                    break
        if victim is None:
            return False
        self._resident_mb.pop(victim, None)
        self._resident_model.pop(victim, None)
        self._staged_mb.pop(victim, None)
        self._loading.pop(victim, None)
        self._transient_mb.pop(victim, None)
        self._encode_staging_mb.pop(victim, None)
        self._offloaded_mb.pop(victim, None)
        self._support_resident_mb.pop(victim, None)
        self._held_component_mb.pop(victim, None)
        self._unretained_component_mb.pop(victim, None)
        self._granted_resident_evicted.discard(victim)
        self._unload_due_at.pop(victim, None)
        self._unload_leaked.discard(victim)
        self._drop_occupancy_on(victim)
        entry = self._model_map.root.get(model.name)
        if entry is not None and entry.process_id == victim:
            self._model_map.root.pop(model.name, None)
        replacement = make_mock_process_info(
            victim,
            model_name=None,
            state=HordeProcessState.WAITING_FOR_JOB,
            device_index=self._card_of(victim),
        )
        self._process_map[victim] = replacement
        self._sync_reported_vram()
        return True

    def evict_idle_resident_sibling(self, *, except_model: _ModelClass) -> bool:
        """Evict an idle sibling and report whether the requested disturbance changed card state."""
        for lane in self._process_map.values():
            name = lane.loaded_horde_model_name
            if (
                name is None
                or name == except_model.name
                or lane.last_process_state == HordeProcessState.INFERENCE_STARTING
            ):
                continue
            self._resident_mb.pop(lane.process_id, None)
            self._resident_model.pop(lane.process_id, None)
            self._staged_mb.pop(lane.process_id, None)
            lane.loaded_horde_model_name = None
            lane.last_process_state = HordeProcessState.WAITING_FOR_JOB
            lane.clear_retained_resident()
            entry = self._model_map.root.get(name)
            if entry is not None and entry.process_id == lane.process_id:
                self._model_map.root.pop(name, None)
            self._sync_reported_vram()
            return True
        return False

    # -- the loop -----------------------------------------------------------------------------------------

    def _begin_arbiter_cycle(self) -> None:
        """Freeze this tick's device measurement, exactly as the control loop does before governance.

        Building the snapshot is also what reconciles the admission-reservation flows by omission, so a
        planned charge whose load has materialised (or whose target has gone) is released here rather than
        only when the next admission happens to ask. Driving it every tick is what makes the end-of-row
        obligation readback a statement about the running worker instead of about this harness.

        The snapshot is frozen into the scheduler's arbiter as the control loop freezes it into the shared one.
        Without that, the gates that read the arbiter's cycle directly (the overlap memory verdict, the safety
        load verdict, the scheduling snapshot's card state) price against whatever measurement the last
        preload or dispatch admission happened to prime, which can be many ticks old.
        """
        self.snapshot = self._scheduler.build_vram_arbiter_snapshot(
            device_readings={
                index: reading for index in self._card_totals if (reading := self.parent_reading(index)) is not None
            },
        )
        self._scheduler._ensure_preload_arbiter().begin_cycle(self.snapshot)

    def _evaluate_device_free_governor(self) -> None:
        """Sample the card, debounce the governor, and drive the verified reclaim ladder for one tick.

        Mirrors ``HordeWorkerProcessManager._evaluate_device_free_governor``, which is where the parent folds
        the truthful device-free figure through the per-device state machine, pushes the resulting growth hold
        and committed state into the scheduler, and advances the card's reclaim episode. Kept in the same drive
        order (debounce, state commit, ladder tick) so a change to the manager's sequence is findable from
        here; the manager's own metrics recording is the part left out, since this world reads its verdicts
        from state rather than from records. Every card in the ledger is folded in on its own reading, its own
        total and its own reclaim episode, because a card is an independent memory domain and a state committed
        from a sibling's reading would govern work that cannot move between them.

        The per-step floor latch the manager can force the ladder with is absent: it is set from a sampling
        slot's crawling heartbeats, which this world does not model, so the ladder here is SATURATED-driven
        only. The stranded-lane and stranded-reduction backstops are likewise the manager's, not the
        governor's, and are left to the suites that drive a manager.
        """
        for device_index in sorted(self._card_totals):
            self._evaluate_one_card_governor(device_index)

    def _evaluate_one_card_governor(self, device_index: int) -> None:
        """Fold one card's reading through its governor and advance that card's reclaim episode.

        A card the parent has no reading for is left ungoverned, as the manager leaves it.
        """
        device_free_mb = self.parent_device_free_mb(device_index)
        if device_free_mb is None:
            return
        sample = self._governor.observe(
            device_index,
            device_free_mb=device_free_mb,
            total_vram_mb=self._card_totals[device_index],
        )
        self.governor_states_by_card[device_index].append(sample.state)
        self._scheduler.set_vram_growth_hold(
            device_index,
            sample.state in (GovernorState.PRESSURE, GovernorState.SATURATED),
        )
        self._scheduler.set_governor_state(device_index, sample.state)
        if sample.state is GovernorState.HEALTHY:
            self._healthy_since.setdefault(device_index, self.now)
        else:
            self._healthy_since.pop(device_index, None)
        self._reclaim_ladder.on_tick(
            device_index,
            saturated=sample.state is GovernorState.SATURATED,
            healthy=sample.state is GovernorState.HEALTHY,
            device_free_mb=device_free_mb,
            actuator=self._actuator,
            ladder_builder=lambda: build_reclaim_ladder(
                self._scheduler.build_reclaim_ladder_candidates(device_index),
            ),
            context_restore_ready=self._context_restore_ready(device_index),
            lane_restore_ready=not self._scheduler.head_of_queue_is_parked(),
            beneficiary_waiting=lambda job_id, _kind: self._scheduler.job_awaits_admission(job_id),
            now=self.now,
        )

    def _context_restore_ready(self, device_index: int) -> bool:
        """Whether a reclaim episode may regrow the pool a context reduction shrank on this card.

        The manager's ``_context_restore_ready`` on this world's clock: a card continuously HEALTHY for the
        dwell, and no head of queue still parked on the demand the reduction was made for.
        """
        healthy_since = self._healthy_since.get(device_index)
        if healthy_since is None:
            return False
        if (self.now - healthy_since) < HordeWorkerProcessManager._CONTEXT_RESTORE_DWELL_SECONDS:
            return False
        return not self._scheduler.head_of_queue_is_parked()

    async def step(self) -> None:
        """Advance one scheduling tick, in the control loop's order.

        The manager's iteration (``HordeWorkerProcessManager._control_loop_tick``) steps the clearance
        controllers, then runs the scheduling cycle that preloads and dispatches, then records slot duty, and the
        next iteration's clearance pass follows ``_loop_interval`` later. The tick keeps that order and closes
        with the next iteration's pass for the jobs its dispatch staged (:meth:`_clear_waiters_dispatched_this_tick`),
        since a tick spans several of the manager's iterations and a job dispatched in one is priced within the
        next.
        """
        self.tick += 1
        self.now += self.tick_seconds
        for device_index, script in self._foreign_vram_mb_by_card_tick.items():
            if self.tick in script:
                self._foreign_vram_mb[device_index] = script[self.tick]
        if self.host_ram is not None:
            # Host pressure moves on its own clock, and the reclaim it forces lands before any child acts.
            self.host_ram.apply_foreign_script(self.tick)
            self.host_ram.trim_cache()
            self._touch_staged_prefetches()
        self._advance_safety_placement_transition()
        self._advance_service_lane_exits()
        self._advance_lane_starts()
        self._apply_control_flags()
        self._materialise_preloads()
        self._advance_encode_windows()
        self._advance_cleared_loads()
        if self.closed_loop:
            await self._advance_occupancy()
            if self._reports_step_progress:
                self._report_step_progress()
            self._note_first_steps()
        else:
            await self._complete_finished_samplers()
        await self._drain_post_processing()
        await self._drain_safety()
        self._publish_memory_reports()
        self._begin_arbiter_cycle()
        if self.closed_loop:
            # The parent samples the governor on its resource-monitor cadence; driven here between the frozen
            # measurement and governance, which is the single-threaded equivalent of the hold being in place
            # before the pass that would grow the card acts on it.
            self._evaluate_device_free_governor()
        self._scheduler.run_governance_tick()
        if self.host_ram is not None:
            ledger = self.host_ram
            self.ram_min_headroom_mb = min(
                self.ram_min_headroom_mb,
                ledger.total_mb
                - ledger.foreign_mb
                - sum(ledger.private_mb.values())
                - sum(ledger.transients_mb.values()),
            )
            if ledger.available_mb < self._scheduler._ram_danger_floor_mb():
                self.ram_floor_breach_ticks.append(self.tick)
            if self._scheduler._state.ram_pressure_pop_hold:
                self.ram_hold_ticks.append(self.tick)
            busy = len(self._job_tracker.jobs_in_progress)
            self.ram_busy_ticks += int(busy > 0)
            self.ram_two_way_ticks += int(busy >= 2)
        # The parent drives the clearance controllers every control-loop iteration, independent of queue
        # depth, so a staged child is cleared as a slot frees whether or not new work is pending.
        self._advance_clearance()
        # The tick drives the cycle's stages directly rather than through run_scheduling_cycle, so the cycle
        # boundary is opened here: selection state scoped to one cycle must not survive the child reports this
        # tick applied, or the world presents the scheduler a staleness its own control loop never can.
        self._scheduler.begin_scheduling_cycle()
        # Read before the preload is commanded, not after: staging can take the very lane that was ready to
        # be dispatched to, and once it has, the lane the cycle owed a job to is indistinguishable from one
        # that never had work waiting for it.
        could_have_seated = self._pending_jobs_that_could_be_seated()
        preloaded = self._scheduler.preload_models()
        self._begin_started_preloads()
        if preloaded and self.preload_ends_dispatch:
            dispatched = 0
        else:
            dispatched = await self._dispatch_until_full()
        # The control loop prices the tick's slot time after the dispatch pass, so a head the pass dispatched
        # counts as in progress and each decline it recorded includes its gate.
        self._scheduler.record_slot_duty(self._reference)
        # After the dispatch pass, which is the only point that knows which pending jobs this tick left unseated,
        # as the parent's control loop orders it.
        self._scheduler.warm_idle_lanes()
        self._begin_sent_warms()
        # A job the dispatch gate held is one it refused for a reason of its own, so its idle lane is not a
        # window the preload cost. The holds are read after the pass, which is where the gate records them.
        could_have_seated -= self._dispatch_held_job_ids()
        if preloaded and could_have_seated and dispatched == 0:
            self.preload_idle_ticks.append(self.tick)
        declines = self._scheduler.dispatch_holds.cycle_declines
        if declines:
            self.dispatch_declines[self.tick] = {
                job_id: f"{decline.bucket.value} on card {decline.device_index}: {decline.detail}"
                for job_id, decline in declines.items()
            }
        self._clear_waiters_dispatched_this_tick()
        for device_index in self._card_totals:
            self.min_card_free_mb[device_index] = min(
                self.min_card_free_mb[device_index],
                self.card_free_mb(device_index),
            )
        self._sample_card_overcommit()
        self._sample_retained_resident_divergence()
        self.offers[self.tick] = self.advertised_models()
        claim = self._scheduler.whole_card_pop_claim()
        if claim is not None:
            self.claim_ticks.append(self.tick)
            self.claim_expires_at = claim.expires_at
        elif self.claim_ticks and self.claim_released_at == 0.0:
            self.claim_released_at = self.now
        self._observe_dispatch_tick()
        self._record_structural_queue_wedge()

    # -- dispatch observation ------------------------------------------------------------------------------

    def _record_decision(
        self,
        *,
        decision_kind: DecisionKind,
        subject: str,
        verdict: DecisionVerdict,
        reason: str = "",
        inputs: FlatScalarMap | None = None,
        timestamp: float | None = None,
    ) -> DecisionEvent | None:
        """Take the scheduler's disclosure of one verdict, stamped with the tick it landed on.

        The manager injects a recorder that coalesces repeats for the stats export; nothing here coalesces,
        because a verdict repeated on every tick of a hold is precisely what a per-tick oracle reads. Returns
        None: the scheduler ignores the return, and a run has no export to append to.
        """
        self.decision_records.append(
            _DecisionRecord(
                tick=self.tick,
                decision_kind=decision_kind,
                subject=subject,
                verdict=verdict,
                reason=reason,
                inputs=dict(inputs or {}),
            ),
        )
        return None

    def _record_resource_state(
        self,
        *,
        state_kind: ResourceStateKind,
        state: str,
        device_index: int | None = None,
        reason: str = "",
        inputs: FlatScalarMap | None = None,
        timestamp: float | None = None,
    ) -> ResourceStateEvent | None:
        """Take the scheduler's disclosure of one device or hold state transition, stamped with its tick.

        The counterpart of :meth:`_record_decision` for the edge-triggered surface. Returns None on the same
        terms: the scheduler ignores the return and a run has no export to append to.
        """
        self.resource_state_records.append(
            _ResourceStateRecord(
                tick=self.tick,
                state_kind=state_kind,
                state=state,
                device_index=device_index,
                reason=reason,
                inputs=dict(inputs or {}),
            ),
        )
        return None

    def _pending_jobs_that_fit(self) -> tuple[_FittingJob, ...]:
        """Pending jobs whose priced demand the card's free VRAM covers right now.

        Priced through the scheduler's own measured-admission candidate arithmetic, with no target process,
        so the figure is the one admission would charge the job with no resident-weight credit taken: the
        conservative end, since a job that fits at full price fits at any credit. Jobs the card has already
        disclosed it cannot ever seat (the ceiling hold) and jobs still waiting on their pop-time preparation
        are not offers the card is refusing, so neither counts as work being passed over.

        A job whose model is the one the establish-rate limiter is currently deferring is left out too, and
        only that model. The deferral is a bounded brake on how fast this card may be rotated, and it is aimed
        at that head. While the limiter's window holds, the head is deliberately not being served, and it takes
        the card once the window admits it. The deferral does not say anything about the rest of the queue,
        which is exactly why the work behind such a head stays counted here.
        """
        # Priced against the roomiest card, since a job the pool can seat anywhere is work the pool is
        # passing over; on a single-card row that is the one card's headroom.
        headroom_mb = max(
            self.card_free_mb(index) - admission_noise_buffer_mb(total_mb)
            for index, total_mb in self._card_totals.items()
        )
        deferred_model = self._scheduler._whole_card_ledger.governor_deferred_head(None, now=self.now)
        fitting: list[_FittingJob] = []
        for job in self._job_tracker.jobs_pending_inference:
            if job.id_ is None or job.model is None:
                continue
            if job.model == deferred_model:
                continue
            if self._job_tracker.is_model_held_by_ceiling(job.model):
                continue
            if self._scheduler._job_tracker.job_requires_aux_preparation(job):
                continue
            priced_mb = self._scheduler._measured_admission_candidate_delta_mb(
                job,
                self._scheduler._model_metadata.get_baseline(job.model),
                process_id=None,
                disaggregated=self._scheduler._is_disaggregation_class_eligible(job),
            )
            if priced_mb is None or priced_mb > headroom_mb:
                continue
            fitting.append(_FittingJob(job_id=str(job.id_), model=job.model, priced_mb=priced_mb))
        return tuple(fitting)

    def _tick_grace_reasons(self) -> tuple[str, ...]:
        """The named, bounded reasons a tick may legitimately pass with nothing dispatched.

        Each is a window some part of the worker opened deliberately and closes on its own clock: a residency
        being established or restored, a heavy head's load, a preload in flight, a lane on its way into or out
        of the pool. A governor deferral is deliberately absent: the head it defers has stood down from asking
        for the card and normal scheduling is meant to continue around it, so a deferral excuses nothing about
        the work queued behind that head.
        """
        reasons: list[str] = []
        if self._scheduler.whole_card_residency_grace_active():
            reasons.append("whole-card establish/restore grace")
        if self._scheduler.heavy_head_load_grace_active():
            reasons.append("heavy head load grace")
        if self._loading:
            loading = ", ".join(sorted(pending.model for pending in self._loading.values()))
            reasons.append(f"preload in flight ({loading})")
        cycling = [
            lane.process_id for lane in self._inference_lanes() if lane.last_process_state in _CYCLING_LANE_STATES
        ]
        if cycling:
            reasons.append(f"lane(s) cycling ({', '.join(str(lane_id) for lane_id in cycling)})")
        if self._encode_until:
            reasons.append("disaggregated encode window open")
        return tuple(reasons)

    def _head_is_progressing(self, head: ImageGenerateJobPopResponse) -> tuple[bool, str]:
        """Whether the head of queue is itself moving toward being served, and what the world saw.

        Moving means the card is doing something on this head's behalf: its weights are loading, they are
        staged on a lane awaiting the dispatch that commits them, or a lane already holds them. A head with
        none of those is cold, and reserving card room for it holds the card against a demand nothing is
        working on.
        """
        model = head.model
        if model is None:
            return False, "the head carries no model"
        if self._model_map.is_model_loading(model):
            return True, f"{model} is loading"
        staged = [lane_id for lane_id, lane in self._process_map.items() if lane.loaded_horde_model_name == model]
        if any(lane_id in self._staged_mb for lane_id in staged):
            return True, f"{model} is staged in RAM awaiting dispatch"
        if model in self._resident_model.values():
            return True, f"{model} is resident on the card"
        deferred = self._scheduler._whole_card_ledger.governor_deferred_head(None, now=self.now)
        cold = f"{model} is cold: not loading, not staged, not resident"
        if deferred == model:
            return False, f"{cold}, and its whole-card establishment is governor-deferred"
        return False, cold

    def _protected_dispatch_holds(
        self,
        head: ImageGenerateJobPopResponse | None,
        bucket: SlotDutyBucket | None,
    ) -> tuple[_ProtectedDispatchHold, ...]:
        """Every dispatch declined this tick on behalf of some other entity, with that entity's own state.

        Read from the scheduler's own disclosures. The two gate holds come from the dispatch decision the
        gate records as it holds, which exists only on a tick the gate really ran: the hold ledger it also
        keeps outlives the pass that wrote it, so a bucket derived from that ledger would report a hold on
        ticks where nothing was asked. The two residency holds come from the duty bucket the stall classifier
        names, which is derived per tick from live state. Nothing about a fit is re-derived here; what is
        added is whether the protected entity is itself progressing and which bounded grace, if any, it sits
        inside.
        """
        holds: list[_ProtectedDispatchHold] = []
        for record in self.decision_records:
            if record.tick != self.tick or record.decision_kind is not DecisionKind.INFERENCE_DISPATCH:
                continue
            if record.verdict is not DecisionVerdict.DEFER:
                continue
            if _HEAD_PROTECTION_REASON_MARKER in record.reason:
                if head is None:
                    continue
                progressing, detail = self._head_is_progressing(head)
                holds.append(
                    _ProtectedDispatchHold(
                        kind="head_protection",
                        held_subject=record.subject,
                        protected=f"head {str(head.id_)[:8]} ({head.model})",
                        progressing=progressing,
                        grace=self._whole_card_grace_label(head.model),
                        detail=detail,
                    ),
                )
            elif record.inputs.get("is_head_of_queue") is True:
                reconciliation = self._residency_reconciliation_hold(record)
                if reconciliation is not None:
                    holds.append(reconciliation)
        if head is None or bucket is None:
            return tuple(holds)
        held_subject = str(head.id_)
        if bucket is SlotDutyBucket.WHOLE_CARD_RESERVED:
            holds.append(self._whole_card_reserved_hold(held_subject))
        elif bucket is SlotDutyBucket.EXCLUSIVE_ISOLATION:
            holds.append(self._exclusive_isolation_hold(held_subject))
        return tuple(holds)

    def _whole_card_grace_label(self, model: str | None) -> str | None:
        """The bounded whole-card window a model sits inside right now, or None when it sits inside none."""
        if self._scheduler.whole_card_residency_grace_active():
            return "whole-card establish/restore grace"
        if model is not None and self._scheduler.heavy_head_load_grace_active():
            return "heavy head load grace"
        return None

    def _whole_card_reserved_hold(self, held_subject: str) -> _ProtectedDispatchHold:
        """The hold a whole-card residency held for a non-head model places on the head behind it."""
        state = self._scheduler._whole_card_ledger.get(None)
        residency_model = state.model if state is not None else None
        serving = any(job.model == residency_model for job in self._job_tracker.jobs_in_progress)
        loading = residency_model is not None and self._model_map.is_model_loading(residency_model)
        grace = self._whole_card_grace_label(residency_model)
        if grace is None and self._scheduler._whole_card_ledger.min_hold_active(None, now=self.now):
            grace = "whole-card minimum hold"
        detail = (
            f"residency holds {residency_model}: serving={serving} loading={loading}"
            if residency_model is not None
            else "a residency reserved the card with no model recorded against it"
        )
        return _ProtectedDispatchHold(
            kind="whole_card_reserved",
            held_subject=held_subject,
            protected=f"residency model {residency_model}",
            progressing=serving or loading,
            grace=grace,
            detail=detail,
        )

    def _exclusive_isolation_hold(self, held_subject: str) -> _ProtectedDispatchHold:
        """The hold an exclusively-admitted over-budget job places on everything else on the card."""
        running = self._job_tracker.has_exclusive_job_running(None)
        residency_live = self._scheduler._exclusive_residency_live(None)
        return _ProtectedDispatchHold(
            kind="exclusive_isolation",
            held_subject=held_subject,
            protected="the exclusively-admitted over-budget job",
            progressing=running,
            grace="exclusive whole-card residency live" if residency_live else None,
            detail=f"exclusive job running={running}, its residency live={residency_live}",
        )

    def _residency_reconciliation_hold(self, record: _DecisionRecord) -> _ProtectedDispatchHold | None:
        """The hold the dispatch reconciliation gate places while it asks the card's tenants for room back.

        None when the card carries no tenancy this job's dispatch could displace. The gate holds for two
        different reasons under one name: a job whose materialisation cannot fit beside somebody else's
        weights, and a job that does not fit the card at all with nothing on it. Only the first is a hold
        kept for another entity; the second is the head against the card's own ceiling, which the arbiter
        resolves on its own measured-attempt path and which has no protected entity to ask about.

        What this waits on is room another tenant holds, so it progresses on any of the ways that room comes
        back: an eviction the gate itself requested or applied (both carried on the gate's own record of the
        hold), an unload already in flight, or a job actually running whose completion returns what it took.
        What is left is a head held against tenancy that nothing is running, nothing is unloading and nothing
        has asked for, which is a wait for a fit nothing is producing.

        The gate's opening pass is exempt, through the gate's own standing predicate. A hold is stamped
        before it may escalate to asking idle lanes for tenancy the arbiter cannot name, so the first pass
        necessarily asks for nothing; the escalation runs on the next one. That is a bounded, disclosed
        single pass rather than a wait on nothing, and the bound is the gate's own.
        """
        held_model = record.inputs.get("model")
        displaceable = sorted(
            lane_id
            for lane_id in set(self._resident_mb) | set(self._held_component_mb)
            if self._resident_mb.get(lane_id, 0.0) > 0.0
            and self._resident_model.get(lane_id) != held_model
            or self._held_component_mb.get(lane_id, 0.0) > 0.0
        )
        if not displaceable:
            return None
        unloads_in_flight = sorted(self._unload_due_at)
        requested = bool(record.inputs.get("reclaim_requested")) or bool(record.inputs.get("reclaim_applied"))
        running = len(self._job_tracker.jobs_in_progress)
        held_job = next(
            (job for job in self._job_tracker.jobs_pending_inference if str(job.id_) == record.subject),
            None,
        )
        opening_pass = held_job is not None and not self._scheduler._dispatch_hold_is_standing(held_job)
        return _ProtectedDispatchHold(
            kind="residency_reconciliation",
            held_subject=record.subject,
            protected=f"the room lane(s) {displaceable} hold",
            progressing=requested or bool(unloads_in_flight) or running > 0,
            grace="the gate's opening pass, before its hold stands" if opening_pass else None,
            detail=(
                f"reclaim requested={requested}, unloads in flight on lane(s) {unloads_in_flight}, "
                f"jobs running={running}"
            ),
        )

    def _observe_dispatch_tick(self) -> None:
        """Record what this tick looked like to the verdicts that judge whether the card was earning."""
        head = self._scheduler._job_tracker.undispatched_head()
        bucket: SlotDutyBucket | None = None
        reason: str | None = None
        if head is not None:
            bucket, reason = self._scheduler._classify_dispatch_stall(
                head,
                self._scheduler._model_metadata.require_reference(),
            )
        sampling_lanes = {
            occupancy.lane_id
            for occupancy in self._occupancy.values()
            if occupancy.sample_from <= self.now + _CLOCK_EPSILON and self.now < occupancy.sample_until
        }
        self.tick_observations.append(
            _TickObservation(
                tick=self.tick,
                now=self.now,
                device_free_mb=self.device_free_mb(),
                jobs_in_progress=len(self._job_tracker.jobs_in_progress),
                fitting_pending=self._pending_jobs_that_fit(),
                grace_reasons=self._tick_grace_reasons(),
                head_job_id=None if head is None or head.id_ is None else str(head.id_),
                head_model=None if head is None else head.model,
                head_stall_bucket=None if bucket is None else bucket.value,
                head_stall_reason=reason,
                protected_holds=self._protected_dispatch_holds(head, bucket),
                lane_states=tuple(
                    _LaneObservation(
                        lane_id=lane.process_id,
                        state=lane.last_process_state,
                        sampling=lane.process_id in sampling_lanes,
                    )
                    for lane in self._inference_lanes()
                ),
            ),
        )

    def _sample_retained_resident_divergence(self) -> None:
        """Record any idle slot whose retained-resident record does not match what the card holds."""
        busy_lanes = {occupancy.lane_id for occupancy in self._occupancy.values()}
        for lane in self._process_map.values():
            model = lane.retained_resident_model
            if model is None or lane.process_id in busy_lanes:
                continue
            if self._resident_model.get(lane.process_id) != model:
                self.retained_resident_divergences.append((self.tick, lane.process_id, model))

    async def run(self, ticks: int) -> None:
        """Advance ``ticks`` scheduling ticks."""
        for _ in range(ticks):
            await self.step()

    # -- readback -----------------------------------------------------------------------------------------

    @property
    def scheduler(self) -> InferenceScheduler:
        """The scheduler under test."""
        return self._scheduler

    @property
    def reclaim_ladder(self) -> VerifiedReclaimLadder:
        """The verified reclaim engine a closed-loop tick drives, so a row can read its counters back."""
        return self._reclaim_ladder

    @property
    def job_tracker(self) -> JobTracker:
        """The tracker the scheduler shares."""
        return self._job_tracker

    @property
    def footprint_store(self) -> LearnedFootprintStore:
        """The learned-footprint store the children's reports feed and the scheduler prices from."""
        return self._footprint_store

    @property
    def governor_states(self) -> list[GovernorState]:
        """Per tick, the least healthy state any card was committed to, in order.

        A pool is only as healthy as its worst card, so this is what a run-wide governor verdict is about; on a
        single-card row it is that card's own series. A verdict about one card of several reads
        :attr:`governor_states_by_card`.
        """
        series = [self.governor_states_by_card[index] for index in sorted(self._card_totals)]
        return [max(states, key=_GOVERNOR_SEVERITY.__getitem__) for states in zip(*series, strict=True) if states]

    @property
    def min_device_free_mb(self) -> float:
        """The lowest device-free reading any card ever showed, which is the figure a free floor is about."""
        return min(self.min_card_free_mb.values())

    def card_indices(self) -> list[int]:
        """The cards the ledger holds, in index order (``[0]`` on every single-card row)."""
        return sorted(self._card_totals)

    def card_resident_mb(self, device_index: int) -> dict[int, float]:
        """What each lane on one card holds committed to that card's VRAM, keyed by lane.

        The card's resident set: contexts, activation and device-warm components are not in it, so this is the
        weights the card is carrying and nothing else.
        """
        return {
            lane_id: charge_mb
            for lane_id, charge_mb in sorted(self._resident_mb.items())
            if charge_mb > 0.0 and self._card_of(lane_id) == device_index
        }

    def card_resident_models(self, device_index: int) -> dict[int, str]:
        """The model each lane on one card most recently committed to that card, keyed by lane."""
        return {
            lane_id: model
            for lane_id, model in sorted(self._resident_model.items())
            if self._card_of(lane_id) == device_index
        }

    def safety_card_index(self) -> int:
        """The card the on-GPU safety process is pinned to, and whose ledger includes its charge."""
        return self._safety_card_index

    @property
    def reserve_ledger(self) -> CommittedReserveLedger:
        """The shared committed/planned reserve ledger the scheduler books admissions against."""
        return self._reserve_ledger

    @property
    def lifecycle(self) -> Mock:
        """The stand-in lifecycle manager, so a row can read back the pauses a residency took out."""
        return self._lifecycle

    def planned_overlay_mb(self) -> float:
        """The planned (admitted but unmaterialised) VRAM the last frozen measurement still carries.

        Read from the cycle snapshot rather than the raw ledger so the figure is the one admission actually
        prices against: the ledger's anchors are consumed against each target's live allocator reservation
        during the snapshot build, which is exactly the release path an outlived charge would defeat.
        """
        if self.snapshot is None:
            return 0.0
        return sum(state.planned_unmaterialized_mb for state in self.snapshot.devices.values())

    def dispatch_tick(self, job: ImageGenerateJobPopResponse) -> int | None:
        """The tick ``job`` first reached sampling, or None if it never did."""
        return self.first_dispatch.get(str(job.id_))

    def stage(self, job: ImageGenerateJobPopResponse) -> JobStage | None:
        """The tracker's current stage for ``job``."""
        assert job.id_ is not None
        return self._job_tracker.get_stage(job.id_)

    def lane_serving(self, job: ImageGenerateJobPopResponse) -> int | None:
        """The lane holding ``job``, or None once it is off every lane."""
        return self._lane_of.get(str(job.id_))

    def card_of_lane(self, lane_id: int) -> int:
        """The device index the pool pinned ``lane_id`` to (0 on every single-card row)."""
        return self._process_map[lane_id].device_index

    def inference_lane_ids(self) -> list[int]:
        """The inference lanes the pool currently holds, in map order."""
        return [lane.process_id for lane in self._inference_lanes()]

    def retained_residents(self) -> dict[int, str]:
        """The parent's authoritative record of which slot holds which model's weights between jobs."""
        return {
            lane.process_id: lane.retained_resident_model
            for lane in self._process_map.values()
            if lane.retained_resident_model is not None
        }

    def phantom_model_records(self) -> list[str]:
        """Models the parent's model map records on a lane that has since been loaded over.

        A lane holds one model, so a record naming a lane whose loaded model is a different one describes
        weights nothing holds. The preload pass reads that map as part of its already-loaded set, so such a
        record is what makes a displaced model's pending job look served.
        """
        return [
            f"{name} recorded on lane {info.process_id}, which holds {lane.loaded_horde_model_name}"
            for name, info in self._model_map.root.items()
            if (lane := self._process_map.get(info.process_id)) is not None
            and lane.loaded_horde_model_name is not None
            and lane.loaded_horde_model_name != name
        ]

    def unload_refused_lanes(self) -> list[int]:
        """Lanes the parent has recorded as having refused an unload, so reclaim passes them over."""
        return [lane.process_id for lane in self._process_map.values() if lane.vram_unload_refused]

    def ram_recorded_over_resident_weights(self) -> list[str]:
        """Models the parent records in host RAM while the card is still holding weights charged to their lane.

        The ledger error a refused unload produces: the parent counts the freed room, admits against it, and
        the card pages. Every entry here is room the worker believes it has and does not.
        """
        return [
            f"{name} recorded in RAM on lane {info.process_id}, which still holds "
            f"{self._resident_mb.get(info.process_id, 0.0):.0f}MB on the card"
            for name, info in self._model_map.root.items()
            if info.horde_model_load_state is ModelLoadState.LOADED_IN_RAM
            and info.process_id is not None
            and self._resident_mb.get(info.process_id, 0.0) > 0.0
        ]

    def vram_resident_lanes(self, model: str) -> list[int]:
        """The lanes currently carrying a committed VRAM copy of ``model``'s weights."""
        return [lane_id for lane_id, name in self._resident_model.items() if name == model]

    def ram_staged_lanes(self, model: str) -> list[int]:
        """The lanes holding ``model`` staged in the child's RAM cache, awaiting a dispatch to commit it."""
        return [
            lane_id
            for lane_id in self._staged_mb
            if (lane := self._process_map.get(lane_id)) is not None and lane.loaded_horde_model_name == model
        ]

    def state_dump(self) -> str:
        """A one-line description of the card, the pool, and the queue, for a failing row's message."""
        lanes = ", ".join(
            f"{lane.process_id}:{lane.loaded_horde_model_name or '-'}/{lane.last_process_state.name}"
            for lane in self._process_map.values()
        )
        pending = ", ".join(str(job.model) for job in self._job_tracker.jobs_pending_inference)
        cards = ", ".join(
            f"{index}:{self.card_free_mb(index):.0f}/{total_mb:.0f}MB"
            for index, total_mb in sorted(self._card_totals.items())
        )
        staged = ", ".join(f"{lane_id}:{weights.model}" for lane_id, weights in sorted(self._staged_weights.items()))
        return (
            f"tick={self.tick} free=[{cards}] "
            f"lanes=[{lanes}] staged=[{staged}] pending=[{pending}] "
            f"in_progress={len(self._job_tracker.jobs_in_progress)} "
            f"residency_active={self._scheduler.is_whole_card_residency_active()} "
            f"planned={self.planned_overlay_mb():.0f}MB "
            f"reclaims={self.reclaim_commands} defer_reason={self._scheduler._last_budget_defer_reason!r}"
        )


def _make_mock_lifecycle(world: _DispatchWorld) -> Mock:
    """A lifecycle stand-in whose every predicate the scheduler reads answers concretely.

    A bare Mock hands back truthy Mocks for unset predicates, which silently arms gates a row never intended;
    each flag the scheduler consults is therefore pinned to its inert value here. ``scale_inference_processes``
    is wired to the world's pool so a whole-card residency's teardown genuinely reduces the live contexts and
    the residency can converge, which is the difference between exercising the residency path and watching it
    spin against a lifecycle that never acts.
    """
    lifecycle = Mock()
    lifecycle.scale_inference_processes = world.scale_inference_processes
    lifecycle.get_processes_with_model_for_queued_job = Mock(return_value=[])
    lifecycle.is_model_load_quarantined = Mock(return_value=False)
    # The safety placement is stateful rather than pinned: a pause that never takes effect makes the ladder's
    # deepest rung a one-shot no-op, which would hide what repeatedly reaching it costs.
    lifecycle.is_safety_gpu_paused = False
    lifecycle.safety_pause_owner = None
    lifecycle.safety_placement_transition_pending = False
    lifecycle.pause_safety_on_gpu = world.pause_safety_on_gpu
    lifecycle.restore_safety_on_gpu = world.restore_safety_on_gpu
    # Truthful "which card is safety on", the manager's own contract: the card it was pinned to at its last
    # bring-up, and None while it is off the card. The placement policy reads it to pick the card whose
    # evidence decides the flip, so a pool of several cards judged by a stand-in that never says which one
    # would be judging safety's placement against a card it does not sit on.
    lifecycle.safety_gpu_card_index = lambda: None if world.safety_is_off_gpu() else world.safety_card_index()
    # Production's rule over the world's cards, read on every access as the manager's property is. A row may
    # still pin a value by assignment. Mock gives each instance its own class, so the property stays on this one.
    pinned_residency_fixed: list[bool] = []

    def read_safety_residency_fixed(_mock: Mock) -> bool:
        if pinned_residency_fixed:
            return pinned_residency_fixed[-1]
        return safety_residency_is_fixed(world._card_runtimes or {}, lifecycle.safety_gpu_card_index())

    def pin_safety_residency_fixed(_mock: Mock, value: bool) -> None:
        pinned_residency_fixed.append(value)

    type(lifecycle).safety_residency_fixed = property(read_safety_residency_fixed, pin_safety_residency_fixed)
    lifecycle.safety_readiness_latency_seconds = world.safety_readiness_latency_seconds
    lifecycle.is_post_process_gpu_paused = False
    lifecycle.post_process_processes_should_be_replaced = False
    lifecycle.post_process_lane_enabled = Mock(return_value=False)
    lifecycle.component_lane_enabled = Mock(return_value=False)
    lifecycle.vae_lane_enabled = Mock(return_value=False)
    lifecycle.has_pending_inference_starts = Mock(return_value=False)
    lifecycle.pending_gpu_starts_backing_off = Mock(return_value=False)
    lifecycle.has_pending_safety_starts = Mock(return_value=False)
    lifecycle.quarantined_inference_slots = frozenset()
    lifecycle.num_inference_slots_retired = 0
    lifecycle.safety_pool_failing = False
    lifecycle.safety_pool_start_failing = False
    return lifecycle


def _model_by_name(name: str) -> _ModelClass | None:
    """Resolve a model class from its reference name."""
    for model in _KNOWN_MODEL_CLASSES:
        if model.name == name:
            return model
    return None


def _permit_available(semaphore: synchronize.Semaphore) -> bool:
    """Return whether the parent has released ``semaphore``'s permit, leaving it for the child to take."""
    if not semaphore.acquire(False):
        return False
    semaphore.release()
    return True
