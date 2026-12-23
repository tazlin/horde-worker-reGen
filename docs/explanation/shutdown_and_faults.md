# Shutdown, Faults, and Error Recovery

- [Shutdown, Faults, and Error Recovery](#shutdown-faults-and-error-recovery)
    - [Shutdown vs. abort](#shutdown-vs-abort)
        - [Graceful shutdown sequence](#graceful-shutdown-sequence)
        - [Abort sequence](#abort-sequence)
    - [Signal handling](#signal-handling)
    - [Fault propagation](#fault-propagation)
    - [Consecutive failure backoff](#consecutive-failure-backoff)
    - [Deadlock detection](#deadlock-detection)
    - [Worker-wide recovery](#worker-wide-recovery)
    - [The `.abort` file](#the-abort-file)
    - [See also](#see-also)

The worker must never lose a job, even during a crash, a SIGINT, or a hung
process. This page explains how shutdown coordination, fault propagation, and
error recovery work together.

## Shutdown vs. abort

There are two termination paths:

| Path                  | Trigger                                                                                  | Behavior                                                       |
| --------------------- | ---------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| **Graceful shutdown** | SIGINT, SIGTERM, or `shutdown()` call                                                    | Finish in-progress jobs, submit all pending results, then exit |
| **Abort**             | Three SIGINTs, `.abort` file created (`.abort_benchmark` for a benchmark), or `abort()` call | Purge all jobs, hard-kill all processes, exit immediately      |

### Graceful shutdown sequence

1. [`WorkerState`][horde_worker_regen.process_management.config.worker_state.WorkerState]'s
   `initiate_shutdown()` sets `shutting_down = True`.
2. [`JobPopper`][horde_worker_regen.process_management.jobs.job_popper.JobPopper] sees the flag and stops
   popping new jobs.
3. [`InferenceScheduler`][horde_worker_regen.process_management.scheduling.inference_scheduler.InferenceScheduler]
   stops dispatching new inference jobs.
4. The control loop keeps draining accepted image work after inference: it continues to dispatch pending
   post-processing and safety checks, submit completed results, replace failed downstream lane processes, and
   reconcile orphaned downstream jobs until no post-inference image work remains or the timed backstop forces
   a terminal fault.
5. [`AlchemyCoordinator`][horde_worker_regen.process_management.jobs.alchemy_popper.AlchemyCoordinator]
   stops its pop/dispatch/submit loop (it checks the shutdown manager each iteration).
6. [`JobSubmitter`][horde_worker_regen.process_management.jobs.job_submitter.JobSubmitter] continues
   submitting pending results.
7. Once downstream work has drained, every child lane is explicitly moved into
   `PROCESS_ENDING`: inference, safety, post-processing, component, VAE, and
   image utilities. Shutdown readiness covers every non-inference lane rather
   than treating inference and safety as a complete proxy for the process tree.
   A recent-recovery cooldown never vetoes an otherwise-ready operator-requested
   shutdown; that cooldown only suppresses premature hang recovery.
8. Immediately before the control loop returns, it publishes a final
   `shutting_down` supervisor snapshot. When all jobs are finalized (all stage
   collections empty), the control loop cancels the remaining background tasks and the main loop exits. Every
   background loop (popper, submitter, user-info, alchemy, and the periodic update check) normally polls the
   shutdown flag on a short cadence; cancellation is the final bound for a task already blocked in network I/O.
   No sibling can therefore hold the gathered task group (and thus the process) open after the control loop has
   proved the drain and child reap complete. This matters for the
   dashboard: once the control loop stops it no longer stamps liveness, so a
   process that lingered would age into a false `UNRESPONSIVE`; the supervisor
   also reads a `shutting_down` snapshot as "Shutting down" rather than
   "not responding" while the teardown completes. That covers shutdowns the
   worker decides on its own. A shutdown the operator asked for is already
   carried by the supervisor's own `STOPPING` status, so it presents calmly even
   if this final snapshot never reaches the frontend.
9. Final teardown takes a snapshot of the complete process map plus the separate
   download process, sends `END_PROCESS` to all of them, and joins them against
   one short shared deadline. Any straggler is killed and joined again. Only
   after every known child is confirmed dead are its durable ownership record
   and the process/model maps cleared and `shut_down` set. This avoids Python's
   unbounded interpreter-exit wait for a live non-daemon multiprocessing child.
   Parent-owned queue feeders are detached after the children are reaped so a
   buffered IPC put cannot pin interpreter finalization either.
10. A timed backstop bounds the drain. An empty pipeline gets ten seconds. Image and alchemy pop
    attempts can still deliver work after a pause, including during source downloads. Those attempts,
    alchemy forms and text jobs qualify for the longer base grace. Each queued image job adds time
    up to the hard cap, including annotation, decode, post-processing, background strip, safety and
    submission. The transient `DETACHED` hand-off adds no time. When grace expires the backstop
    tries to fault image jobs that have yet to reach submit, so the submitter can report them for
    reissue. It preserves existing submit outcomes. The backstop can still force termination if a
    request or a fault report never completes.

The dashboard has a separate 150-second outer graceful-stop deadline, longer
than the worker's 120-second maximum drain plus its fault-report tail. It is only
an orphan-proof last resort: normal shutdown completes at step 9, before that
deadline. If final child reaping cannot prove the tree dead, the worker leaves
`shut_down` false so its shorter timed backstop remains armed instead of falsely
reporting a clean exit.

### Backstop lifetime

The backstop is a named daemon thread (`shutdown-backstop`) scoped to the manager
that armed it. It waits out its grace on a cancellable event, so it wakes promptly
when the **gathered asyncio main loop has returned** or an embedder explicitly
cancels it, and it force-exits only when neither has happened. The distinction is
intentional: `WorkerState.shut_down` proves child teardown, but a sibling coroutine
blocked in I/O can still keep the worker process alive. `cancel_timed_shutdown()`
sets the embedder event and joins the thread, guaranteeing that once it returns no
thread the manager created can terminate the process.

This matters for embedders that run several worker lifecycles in one interpreter
(the end-to-end harness and the warm benchmark session). `run_harness` cancels and
joins any armed backstop as its final teardown step once the main loop has returned,
so a backstop armed by one run can never terminate the process during a later one:
after `run_harness` returns it leaves no process-terminating threads behind. A
standalone worker (`start()`) never cancels, so its production contract is unchanged:
a graceful shutdown that wedges past the grace is still force-killed.

### Abort sequence

1. [`JobTracker`][horde_worker_regen.process_management.jobs.job_tracker.JobTracker]'s `_purge_jobs()`
   clears all job collections (jobs are lost).
2. [`ProcessLifecycleManager`][horde_worker_regen.process_management.lifecycle.process_lifecycle.ProcessLifecycleManager]'s
   `_hard_kill_processes()` kills all children immediately, joins them briefly,
   and clears the in-memory process/model maps and owned-PID registry.
3. `start_timed_shutdown()` launches a background backstop. After a grace period,
   it kills any remaining children and force-exits the worker process with a non-zero
   status so an external supervisor can observe the death and restart it.

An irreparably corrupt shared child-message channel always uses this typed terminal
restart path. It records `RecoveryDisposition.RESTART_PROCESS` before aborting, so
the outer entry point exits non-zero and a TUI/service supervisor sees an unexpected
exit to relaunch. Unlike an ordinary SOS terminal rung, this condition cannot be
withheld in headless mode: no in-process remedy can make an inherited corrupt queue
usable again, so it exits loudly rather than remaining alive but unable to receive
child results.

## Signal handling

[`ShutdownManager`][horde_worker_regen.process_management.lifecycle.shutdown_manager.ShutdownManager]'s
`signal_handler` is registered for `SIGINT` and `SIGTERM`. The first two signals (counted together,
either signal) initiate graceful shutdown. The third triggers an immediate `sys.exit(1)`. This gives
the operator a way to escalate: Ctrl+C once for graceful, three times for "I mean it."

## Fault propagation

Jobs can fault at any stage. The fault-propagation chain is:

1. **Source image download failure** →
   [`SourceImageDownloader`][horde_worker_regen.process_management.jobs.source_image_downloader.SourceImageDownloader]
   records a `GenMetadataEntry` fault keyed by `GenerationID`. The job still proceeds to inference
   (with a placeholder/missing image).
2. **Inference failure** (child crash, OOM, model error) → `JobTracker.handle_job_fault` resolves it
   into an [`InferenceFailureResolution`][horde_worker_regen.process_management.jobs.job_tracker.InferenceFailureResolution]:
   the job is **requeued for another attempt** if it has any of its `max_inference_attempts` budget left
   (a resource/OOM fault gets one degraded, isolated retry), and only reported faulted to the API once
   attempts are exhausted. See
   [Resilience and Recovery → bounded and degraded job retry](resilience_and_recovery.md#layer-1-bounded-and-degraded-job-retry)
   and the [fault stage moves](job_state_machine.md#job-faults).
3. **Safety evaluation failure** (classifier crash, missing fields) →
   `SafetyOrchestrator` faults the job terminally and queues it for submit
   (re-running inference cannot help a post-inference failure).
4. **Submission failure** (R2 upload timeout, API error) → `JobSubmitter`
   retries with exponential backoff per image.

At every stage, faults are recorded as `GenMetadataEntry` objects in
`JobTracker.job_faults`. The submitter includes all accumulated faults in the
API submission so the horde can track why a job failed.

### The diagnostic on a faulted submission

A terminally faulted job carries no image, so there is no per-image fault list
for the submission to report and no other channel that tells the horde why the
worker gave the job back. `JobTracker._record_fault_diagnostics` fills that gap:
on every terminal fault it appends one entry to `job_faults[job_id]` naming the
attempt count and the reason, and `JobSubmitter.submit_single_generation` reads
that list back through `get_faults_for_job` for any submission whose state is
`faulted`, passing it as the request's `gen_metadata`.
`JobTracker.finalize_submitted` drops the entries once the job is submitted.

Entries must be schema-legal or the server rejects the whole submission, so the
diagnostic uses `METADATA_TYPE.information` with `METADATA_VALUE.see_ref` and
puts its free text in `ref`, truncated to the 255-character column width. A
caller that wants specific wording on the submission passes it as
`fault_reason`, which the diagnostic embeds; a second, parallel entry is neither
needed nor wanted. The stuck-step watchdog's overtime reap does exactly that
(see [Resilience and Recovery](resilience_and_recovery.md#the-stuck-step-watchdog-and-its-final-step-allowance)).

## Consecutive failure backoff

`WorkerState` tracks `consecutive_failed_jobs`. After 3 consecutive failures,
`JobPopper`'s `_handle_consecutive_failures` gate pauses popping for
`CONSECUTIVE_FAILED_JOBS_WAIT_SECONDS` (180 s; the constant is defined in
`pop_throttler.py`). This prevents a broken worker from rapidly consuming and
failing jobs. (With `exit_on_unhandled_faults` enabled, the worker shuts down
instead of pausing.)

Successful submissions reset the counter.

## Deadlock detection

Two independent mechanisms guard against the worker getting stuck:

1. **Hung-process recovery**: heartbeat- and timeout-based detection in
   `ProcessLifecycleManager` that actually _replaces_ stuck processes (see
   [Process Lifecycle](process_lifecycle.md#hung-process-detection)).
2. **Deadlock diagnostics**:
   [`MessageDispatcher`][horde_worker_regen.process_management.ipc.message_dispatcher.MessageDispatcher]'s
   `detect_deadlock` inspects job/process state and logs when all inference processes are idle while
   jobs are still pending inference, or when jobs are tracked but no process is busy.
   Jobs that are idle by design are excluded from both conditions: one waiting on its auxiliary
   (LoRA/TI) prefetch, and one the disaggregation orchestrator holds between pipeline stages, whose
   remaining work runs on a service lane rather than an inference slot.
   These checks are purely informational: they emit diagnostics after a short
   grace period and do **not** kill or replace anything.
   The diagnostics are held back until a condition has held continuously for
   `_DEADLOCK_PRINT_SUSTAIN_SECONDS`, because the same condition is momentarily true during ordinary
   gaps between jobs (pending work the dispatch arbiter is holding for a better-fitting candidate, for
   instance). A sustained condition logs one compact summary line at `DEBUG`, with the full
   job/process/model dump at `TRACE`. Detection state itself is unaffected: the flags and onset timestamps the
   save-our-ship supervisor reads still track the instantaneous conditions.

## Worker-wide recovery

The mechanisms above handle *individual* faults and stuck processes. A separate
escalation layer handles the case where the worker **as a whole** has stopped
making progress: a "save-our-ship" supervisor first soft-resets the process pools
in place (rebuild every child, preserving the configured concurrency), and
only if that clearly is not helping does it give up cleanly on jobs it cannot
serve (faulting them so the horde reissues them). If the process pools are
structurally broken, that give-up escalates through abort so the supervised
worker exits non-zero and is relaunched instead of staying half-alive. Two
durable records (the action ledger and the owned-PID registry) support diagnosis
and orphan cleanup across crashes. These are covered in full in
[Resilience and Recovery](resilience_and_recovery.md).

## The `.abort` file

Writing any content to `.abort` in the worker's run root triggers an
immediate abort on the next control-loop tick. This is a convenience for
external process managers (systemd, Docker, etc.) that can't send signals
easily.

The run root is the working directory unless `HORDE_WORKER_RUN_ROOT` names
another directory. The sentinel, the `logs/` directory and the
`.horde_worker_regen/` state directory all live under it, and spawned children
inherit the variable, so a parent and its children always agree on where to
look. The worker logs the resolved root once per process at startup (at INFO
when the variable is set, with a warning if the directory is missing or not
writable), so a file that landed in an unexpected place is traceable from the
top of the log. Two runs that share a working directory used to couple through
these paths (one run's abort stopped the other); giving each run its own root
is what lets the test suite run its worker fleets side by side.

A `horde-benchmark` run, and any other harness run, watches `.abort_benchmark`
in the same run root instead (`run_root.AbortSentinelKind`). A live worker and
a benchmark launched in one checkout stop independently: `.abort` stops the
worker, `.abort_benchmark` stops the benchmark, and the benchmark's startup
cleanup removes only its own stale file. The abort log line names the file the
run found (`Found .abort_benchmark file; aborting immediately`).

## See also

- [Resilience and Recovery](resilience_and_recovery.md): bounded/degraded retry,
  crash-loop quarantine, the SOS escalation, and the durable diagnostic records
- [Architecture](architecture.md): the five asyncio tasks this machinery halts
- [Job State Machine](job_state_machine.md): how faults interact with job
  stages
- [Process Lifecycle](process_lifecycle.md): process killing and replacement
- [`ShutdownManager`][horde_worker_regen.process_management.lifecycle.shutdown_manager.ShutdownManager]
- [`WorkerState`][horde_worker_regen.process_management.config.worker_state.WorkerState]
