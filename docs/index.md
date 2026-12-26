# Horde Worker reGen documentation

The AI Horde worker pulls image-generation jobs from the
[AI Horde](https://aihorde.net/) API, runs the inference in child processes,
checks the results for safety, and submits them back. It can also serve
**alchemy** jobs (post-processing, interrogation, captioning) on the same
processes.

These docs are organised by what you are trying to do.

## Using the worker

New here? Start with the tutorial, then dip into the how-to guides and reference
as needed.

- **[Getting started](tutorials/getting-started.md)**: a guided walkthrough from
  install to your first kudos. No command line required.
- **How-to guides** (task-focused recipes):
    - [install](how-to/install.md)
    - [configure for your GPU](how-to/configure-for-your-gpu.md)
    - [use the dashboard](how-to/use-the-dashboard.md)
    - [find the same task in the terminal dashboard](reference/dashboard-parity.md)
    - [edit settings in the browser dashboard and recover drafts](how-to/native-settings.md)
    - [schedule quiet hours and limit image jobs](how-to/use-the-dashboard.md#schedule-a-break-or-limit-image-jobs)
    - [use the browser dashboard's advanced tools](how-to/native-operations.md)
    - [compare, restore or transfer settings](how-to/native-history.md)
    - [run headless](how-to/run-headless.md)
    - [run as a system service](how-to/run-as-a-system-service.md)
    - [run on AMD ROCm](how-to/run-on-amd-rocm.md)
    - [run an alchemist-only worker](how-to/run-an-alchemist-only-worker.md)
    - [run a text worker](how-to/run-a-text-worker.md)
    - [run multiple GPUs](how-to/run-multiple-gpus.md)
    - [add custom models](how-to/add-custom-models.md)
    - [run in Docker](how-to/run-in-docker.md)
    - [update](how-to/update-the-worker.md)
    - [troubleshoot](how-to/troubleshoot.md)
- **Reference** (look something up): [command line](reference/cli.md),
  [update bootstrap](reference/update_bootstrap.md), [logs](reference/logs.md),
  [log findings](reference/log_findings.md),
  [codebase map](reference/codebase-map.md), and the responsibility maps that state each scheduling decision's
  owner and rule: [runs and residency](reference/responsibility-map-runs-and-residency.md),
  [clearance and child loads](reference/responsibility-map-clearance-and-child-loads.md),
  [footprints and pricing](reference/responsibility-map-footprints-and-pricing.md),
  [recovery and safety](reference/responsibility-map-recovery-and-safety.md),
  [host RAM](reference/responsibility-map-host-ram.md).

## Understanding the worker

Want to know how it works under the hood, or contribute a change? The
**explanation** pages describe the design. Read them in this order:

1. **[Architecture](explanation/architecture.md)**: the shared-state pattern,
   the process model, and the asyncio loop. Start here.
2. **[Job lifecycle](explanation/job_lifecycle.md)**: traces a job from pop to
   submit through every subsystem.
3. **[Job state machine](explanation/job_state_machine.md)**: how the unified
   `JobTracker` enforces stage transitions and invariants.
4. **[Bridge configuration](explanation/bridge_config.md)**: what every
   `bridgeData.yaml` field controls and how config flows at runtime.
5. **[IPC and messaging](explanation/ipc_and_messaging.md)**: the pipe/queue
   model, message types, and the optimistic-send pattern.
6. **[Process lifecycle](explanation/process_lifecycle.md)**: starting,
   monitoring, replacing, and killing child processes.
7. **[Performance and backpressure](explanation/performance_and_backpressure.md)**:
   pop throttling, model stickiness, megapixelstep backpressure, and the LRU
   eviction policy.
8. **[Resource governance](explanation/resource_governance.md)**: the
   decide/act separation behind the memory protections, the per-cycle governor
   tick, and how to add a new resource protection.
9. **[Compute backends](explanation/compute_backends.md)**: the backend-agnostic
   device/VRAM abstraction, optional feature extras, and what limits non-NVIDIA
   support.
10. **[Shutdown and faults](explanation/shutdown_and_faults.md)**: graceful
    versus abort shutdown, signal handling, and fault propagation.
11. **[Resilience and recovery](explanation/resilience_and_recovery.md)**:
    bounded/degraded job retry, crash-loop quarantine, the save-our-ship
    escalation, and orphan cleanup.
12. **[Model downloads and availability](explanation/model_downloads.md)**: the
    background download process, on-disk availability tracking, and how popping
    stays aligned with it.
13. **[Frontend and durable state](explanation/frontend_and_state.md)**: the
    dashboard/TUI, the supervisor channel, and the state that persists between
    runs.
14. **[Telemetry](explanation/telemetry.md)**: the Logfire/OpenTelemetry layer
    and in-process run metrics.
15. **[GPU duty cycle](explanation/duty-cycle.md)**: how duty cycle is measured
    and attributed (per-job phase gaps and reload churn), the
    `horde-duty-report` log analyzer, the tuning levers, and the structural
    ceiling on VRAM-constrained cards.
16. **[Log diagnostics contract](explanation/log_diagnostics_contract.md)**: how
    the worker's log lines, the `horde-log` detectors that read them, and the
    dashboard's Diagnostics tab are kept in sync with one shared facade and a
    contract test, so a new detector needs the fewest manual touches.
17. **[Image utilities lane](explanation/image_utilities_lane.md)**: the
    out-of-venv capability service, the parent-side adapter that bridges it into
    the ordinary child contract, its control verbs, and how it is supervised.
18. **[Updates and bootstrap](explanation/updates_and_bootstrap.md)**: how source,
    dependencies, and operator data converge safely across managed, git, and
    legacy installations.
19. **[Admission pipeline](explanation/admission_pipeline.md)**: how preload,
    dispatch and clearance decide over a frozen per-cycle snapshot and return
    plans the executor runs; where each decision lives and how to change one.
20. **[Text generation](explanation/text_generation.md)**: the scribe role, the
    external text backend the worker attaches to by URL, what it advertises and
    how it derives that, and what each backend failure does to a job.

The **[codebase map](reference/codebase-map.md)** is a file-to-responsibility
quick reference, and the auto-generated API reference for every module lives
under **[Code reference](horde_worker_regen/)**.

## For contributors

- **[Contributing](https://github.com/Haidra-Org/horde-worker-reGen/blob/main/CONTRIBUTING.md)**:
  development setup and guidelines.
- **[Enable winget publishing](how-to/enable-winget-publishing.md)**: maintainer runbook for the
  currently-paused winget distribution channel.
- **[Run a pricing corpus on your machine](how-to/run-a-pricing-corpus-on-another-machine.md)**:
  producing kudos cost-model training data on a card that is not your own.
