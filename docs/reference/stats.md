# Stats export

Besides the human-readable [logs](logs.md), the worker can write a machine-readable **stats stream** for
offline analysis of a run: a structured record of what it did, decided, and observed. The
[`horde-duty-report`](cli.md#horde-duty-report) command and the dashboard's history views read this stream,
and it is the data source a timeline of a session's notable events is built from.

The export is **opt-in**. Toggle it per session from the dashboard, or set
[`stats_export_enabled`](../explanation/bridge_config.md#stats-export-and-retention) to export it on every
start. It is off by default.

## Location and filenames

Files are written under `.horde_worker_regen/stats/` in the worker's working directory:

```
stats-v{worker_version}-{stamp}-{index:03d}.jsonl
```

A session opens `-000` and rolls to `-001`, `-002`, ... once the active file passes the size cap
(5 MiB). Each line is one JSON object discriminated by its `event` field; a reader that does not
recognize an `event` value should skip that line, so the schema can grow without breaking older tools.

## Rotation, retention, and autozip

Within a session the exporter rotates by size (a new `-NNN` file). Across sessions, the
[startup lifecycle](../explanation/bridge_config.md#stats-export-and-retention) manages the directory:
with `stats_autozip_enabled` it compresses inactive prior-session files to `.jsonl.gz`, then a
fail-closed purge ages out (`stats_purge_max_age_days`) and size-caps (`stats_purge_max_total_gb`) the
directory. Only files the exporter itself writes (`stats-v*.jsonl`/`.jsonl.gz`) are ever eligible for
deletion; a foreign file, a leftover `.tmp`, or a nested folder is never touched. The
[`horde-stats`](cli.md#horde-stats) command runs the same compress/downsample operations by hand.

## Event schema

| `event`          | Emitted | Carries |
| ---------------- | ------- | ------- |
| `session_start`  | Once, when export begins | `worker_version`, `hordelib_version` (the installed version and, for an editable checkout, its commit and whether the tree is modified), `timestamp`, and a flat `config` snapshot of the throughput-relevant resolved bridge_data (max_power, max_threads, queue_size, residency and post-processing flags, disaggregation, model count, ...). The anchor for attributing a behavioural change to the configuration it ran under. |
| `session_end`    | Once, as the last line of the session | Terminal `reason`, `duration_seconds`, `jobs_submitted`, `jobs_faulted`, `process_recoveries`. |
| `job_completed`  | Per finished job or alchemy form | The full [`JobMetricsRecord`][horde_worker_regen.process_management.resources.run_metrics.JobMetricsRecord] (stage timings, queue-wait/e2e/sampling seconds, model, resolution, sampler/scheduler/cfg_scale, post-processing, VRAM high-water) and its resolved `baseline`. |
| `stats_sample`   | At most once per second | A periodic [`StatsSample`][horde_worker_regen.process_management.ipc.supervisor_channel.StatsSample] (throughput, kudos/hr, VRAM/RAM, duty cycle). Written whether or not a dashboard is attached: a headless worker is the one whose stream gets read afterwards, and every duty figure is a difference between adjacent samples. |
| `decision`       | On an admission/dispatch/reclaim verdict (coalesced) | `decision_kind`, `subject`, `verdict`, `reason`, and a flat `inputs` map of the quantities the arbiter decided from. |
| `resource_state` | On a device/overflow transition (edge-triggered) | `state_kind` (governor / WDDM paging / saturation-unresolved / dispatch hold), `state`, `device_index`, and flat `inputs`. A `dispatch_hold` record is written when a head's dispatch is first held by the residency gate (`standing`), when it is admitted (`released`, with `reason` `measured_attempt`, `reclaim` or `natural_free`), or when the job leaves the queue unadmitted (`abandoned`). Its inputs include the measured room breakdown described below plus `hold_seconds`. A `wddm_paging` record's inputs are `elevated_streak`, `elevated_pids`, and the figures of the worker process with the most shared GPU usage in the sample: `pid`, `shared_mb`, `local_mb`, `adapter_dedicated_used_mb`, `device_index`, `device_free_mb` and `device_total_mb` (see [logs.md](logs.md#wddm-paging-figures)). |

The `kudos_per_hour` on a `stats_sample` is the session's kudos over its productive seconds,
`eligible_seconds_total`, times 3600. The productive clock (`WorkerState.tick_eligible_seconds`) starts at the
first submit and runs only while the pipeline holds a job anywhere, clamped per control tick. It is worker-wide
and does not split by card or model. A window's rate is the difference of two samples' `kudos_this_session` over
the difference of their `eligible_seconds_total`. The per-card, per-model figure is in
[Per-model rollups](#per-model-rollups).

A `stats_sample` carries card 0's free memory from the reading admission prices against (`device_free_mb`,
with `device_free_provenance`) and three figures recorded for comparison that nothing acts on:
`device_free_child_reported_mb` (what the card's processes report), `device_free_ledger_capped_mb` (that
figure capped at the card's total less the committed ledger) and `device_free_adapter_counter_mb` (the total
less the dedicated memory Windows counts on the card's adapter, absent off Windows). On a card NVML answers
for, each one's difference from `device_free_mb` is the error a card without NVML would carry under the same
traffic. The adapter figure comes from a counter sampled every two seconds, so it lags a fast change.

A `job_completed` record pairs the priced request with what it cost to serve: alongside resolution, steps
and batch count it carries `sampler_name` (as the horde advertised it, uncanonicalized), `scheduler`
(the schedule sampled on, `karras`/`normal` when the request only included the legacy karras bool) and
`cfg_scale`, against measured `sampling_seconds` and the horde's `kudos_reward`. `dispatch_hold_seconds` is
the share of `queue_wait_seconds` the residency gate held the job for (None when it was never held), so a
wait the card's tenancy caused can be told apart from scheduling and auxiliary fetching. The `session_end`
record totals the session's holds: `dispatch_holds`, `dispatch_hold_seconds`, and the releases by cause
(`dispatch_holds_released_by_reclaim`, `_by_natural_free`, `_by_measured_attempt`). Records written before
these fields existed simply omit them.

### Slot-duty fields on `stats_sample`

| Field | Meaning |
| ----- | ------- |
| `slot_duty_totals` | Cumulative slot-seconds per `SlotDutyBucket` value at sample time: `sampling`, and the bucket each empty inference slot was attributed to. The totals only grow, so a window's breakdown is the difference of two samples. The buckets are defined in [GPU duty cycle](../explanation/duty-cycle.md#slot-duty-attribution-what-the-configured-capacity-was-doing). |
| `slot_duty_capacity` | The configured concurrent-inference slot count the totals are spread over. |
| `dispatch_hold_bucket` | The bucket the latest tick gave the empty slots, or `null` when no slot was empty with work waiting. |
| `process_state_summary` | One `label#process_id=STATE` entry per lane (`inference#1=INFERENCE_PRIMED post_process#2=WAITING_FOR_JOB`), with an optional lower-case segment before the state. The offline duty report reads each lane's state from it. |

Under the clearance lease an empty slot beside a primed lane books `clearance_hold` while the clearance gate
holds its job, and `child_preparing` while the child loads, encodes or uploads its weights. Sessions recorded
before `child_preparing` existed book both to `clearance_hold`. The keys have no fixed list, and the duty report
prints each key it finds, so an old file and a new file both read without a version check.

### Standing pop claim on `stats_sample`

`standing_pop_claims` lists the whole-card pop claim standing on each card at sample time. It is empty when no
claim stands. The claim is skipped on a host with more than one card runtime, so the list holds at most one
entry. Each entry is a
[`StandingPopClaimSample`][horde_worker_regen.process_management.ipc.supervisor_channel.StandingPopClaimSample]:

| Field | Meaning |
| ----- | ------- |
| `device_index` | The claim's card, by the lane's device index (0 on a single-card host). |
| `model` | The model the claim narrows the offer to. |
| `verdict` | `unmeasured`, `pays` or `below_the_rest`, read from the card earning figures as the engage line reads them (see [Logs](logs.md#lines-that-say-a-mechanism-acted)). |

The entries come from the residency status (`WholeCardResidencyStatus.pop_claim_card_index` and
`pop_claim_verdict`), so the stream and the dashboard read the same claim. A claim withheld because its model
earns below the rest does not stand, so it is not listed. The residency status names it in
`pop_claim_withheld_model`, with `pop_claim_hold_reason` and `pop_claim_exemption` saying whether a claim stands
and why. The residency status also names the model the worker does not ask the horde for while it is paced, in
`paced_model`, with `paced_model_left_seconds_ago` and `paced_model_returns_in_seconds`. The last is None while a
job for the model is pending or in progress. The paced model stays named after the grant ends, until the worker
asks for it again. These three fields are not on `stats_sample`. A standing entry's verdict is `below_the_rest` only when the policy or an exemption kept the claim. A
span inside a claim can be split from the rest of a session with this field instead of the engage and release
lines. Samples written before the field existed omit it.

### Per-card intake on `stats_sample`

`image_jobs_undispatched` counts popped image jobs waiting for inference, including jobs waiting for
auxiliary files and jobs returned to the queue for a retry. Older samples omit it.
`jobs_pending_inference` also includes running images. `jobs_in_progress` includes other workloads such
as text, so subtracting the two counters can hide waiting images.

`card_intake` lists each card's intake state at sample time, ordered by card. It is empty unless the worker
counts intake per card, which it does on a host whose cards have different profiles (see
[Run multiple GPUs](../how-to/run-multiple-gpus.md)). A single-card worker and a host of equal cards write an
empty list, because their intake gates are worker-wide. Each entry is a
[`CardIntakeSample`][horde_worker_regen.process_management.ipc.supervisor_channel.CardIntakeSample]:

| Field | Meaning |
| ----- | ------- |
| `device_index` | The card. |
| `gate` | The per-card pop gate that holds the card's intake: `queue_full`, `no_inference_process` or `megapixelstep_wait`. `null` when a per-card gate does not hold it. A worker-wide gate can still hold every pop. |
| `standby_due` | True when the card can request a timed standby job, even at normal capacity. Older samples omit this field. |
| `jobs`, `job_budget` | The held jobs charged to the card, running jobs included, against its `queue_size` plus its `max_threads`. |
| `megapixelsteps`, `megapixelstep_budget` | The megapixelsteps of the held work charged to the card against the budget from its performance mode. |

The entries come from `JobPopper.card_intake_status`. The dashboard's card rows take their intake fields from the
same call, so the stream and the GPUs tab show the same state. Samples written before the field existed omit it.

### Sampling window on `job_completed`

A record for a job that reached its denoise loop has `sampling_window`, stamped by the child on the host's
monotonic clock. `first_step` and `last_step` bound the steps the child reported, and exclude loading and
decode. `lease_wait_seconds` is how long the child blocked on its stage and clearance permits, timed by the
child, so a slow load before the first acquire does not count. It is the job's measure of the clearance gate.
`lease_timed_out` is true when an acquire returned without a permit and the job loaded or sampled unpriced.

The monotonic clock is shared by every process on the host, so one offset maps every lane's step times to the
epoch timeline of the other fields. The record does not have an epoch step time, so estimate the offset from the file:
take a low percentile of `stage_timestamps["DETACHED"] - sampling_window.last_step` across its jobs. The
difference also includes the job's decode and hand-off, so the low percentile is the closest estimate, and
steps placed with it land slightly early.

### Stage timestamps on `job_completed`

`stage_timestamps` maps each `JobStage` name the job entered to the epoch time of its first entry, plus
`FINALIZED`. `PENDING_INFERENCE` is the pop. `INFERENCE_IN_PROGRESS` is the dispatch to an inference process.
`DETACHED` is the hand-off when the inference result arrives, before post-processing or safety.
`PENDING_SAFETY_CHECK`, `SAFETY_CHECKING` and `PENDING_SUBMIT` follow, and `FINALIZED` is the end of submit. A stage that the job did not enter is absent, and a re-dispatched job keeps the time of its first dispatch.

### Worker-condition fields on `job_completed`

Two jobs of identical shape can cost very different amounts depending on what the worker was doing around
them, so a record also includes the conditions it was served under. All of these are optional: a record
that could not measure one omits it (or writes `null`), which is distinct from a measured zero.

| Field | Meaning |
| ----- | ------- |
| `model_load_seconds` | Seconds spent loading *this job's own* checkpoint inside its metrics window, summed over the disk-to-RAM and RAM-to-VRAM phases the child reported for that model. `0.0` when the model was already resident, so the field separates the jobs that paid a model switch from those that did not. A load performed under a preceding job's window (a preload staged ahead of dispatch) is attributed to that window. |
| `lora_wait_seconds` | Seconds the job spent blocked on its LoRA/TI files being placed on disk, measured from the pop to the moment its auxiliary set was marked prepared and clamped into `queue_wait_seconds`. A residual wait, not a download duration: a fetch that overlapped other waiting contributes only the part the job actually waited on. Absent for a job carrying no LoRAs and for one whose auxiliary readiness was never stamped (no prefetch pipeline ran). Without it, a cache-miss LoRA appears only as an inflated `queue_wait_seconds`. |
| `queue_depth_at_dispatch` | How many *other* jobs were queued for or running inference at the moment this job was dispatched. |
| `post_processing_depth_at_dispatch` | How many *other* jobs were queued for or running post-processing at that same moment. A job that requests post-processing behind a busy lane pays a tail its own generation did not cause. |
| `post_processing_chain_seconds` | Seconds the post-processing lane spent inside the hordelib chain for this job, summed over its images. Absent when the job had no post-processing or the lane faulted. |
| `post_processing_encode_seconds` | Seconds the lane spent encoding the post-processed images for upload. |
| `post_processing_output_width`, `post_processing_output_height` | Size of the job's first post-processed image. |
| `whole_card` | Whether a [whole-card grant](responsibility-map-runs-and-residency.md) of either rung for this job's model was held on its card at dispatch. Under a teardown (rung 2) the job ran with the card to itself. Under a dominant-model run (rung 1) the other lanes stayed up. A run is granted at its first job's first step, so that first job reads `false`. |
| `process_age_seconds` | How long the inference process serving the job had been alive at dispatch. A young process has cold component and RAM caches, so its first jobs pay loads a long-lived process does not; a mid-session respawn contaminates the jobs around it. |

A re-dispatched job (one whose first attempt failed and was retried) reports the dispatch conditions of the
attempt that actually ran, not of its first.

`whole_card` is the stream's only whole-card field. The stream does not record the pop claim, a residency's
establishment or its release, so a stats-only analysis has to reconstruct the claim windows. The parent log's
`Whole-card pop claim engaged for` and `Whole-card pop claim released for` lines are the record of them.

The `baseline` on a `job_completed` record is the model's baseline as the loaded model reference states it
(`stable_diffusion_1`, `stable_diffusion_xl`, `flux_1`, ...), or `null` when no record for the model was
available. A real-mode benchmark resolves it from the production model reference. A fake harness session
uses an explicit local mapping for its named synthetic checkpoints, so it preserves the modeled baseline
class without live reference access.

### Reconciling `session_end` with the stream

`session_end` closes the session's file: the worker writes it only once every loop that can still finalize
a job (the submitter and the control loop's post-inference drain) has returned, so no `job_completed`
record can follow it. Its two job counters partition exactly those records: `jobs_submitted` counts the
`job_completed` records for work that did not fault and `jobs_faulted` those that did, both covering image
jobs and alchemy forms, so the pair sums to the number of `job_completed` lines above the marker. Records
finalized while the export was switched off are absent from both, because they are absent from the file.
A session that ends without a `session_end` line was killed rather than shut down.

### Scenario provenance on `session_start`

A session driven by the harness or the benchmark (rather than by live horde traffic) additionally carries
`scenario_id` and `scenario_revision` in its `config` snapshot, naming the workload definition it ran and
that definition's revision. They identify which workload produced the session's records, so streams
gathered on different machines can be paired by workload rather than only by configuration, and a workload
edit does not silently blend two different job mixes under one name. A production worker runs no scenario
and its snapshot omits both keys.

The driver publishes them through the `HORDE_WORKER_SCENARIO_ID` and `HORDE_WORKER_SCENARIO_REVISION`
environment variables rather than through `bridgeData.yaml`: the workload belongs to whatever is driving
the worker, not to the operator's configuration, so it stays off the user-facing config surfaces.

### The `decision` record and its coalescing contract

A `decision` captures an arbitration and the already-computed quantities it decided from, so a post-mortem
reads the decision arithmetic directly instead of reconstructing it from prose. `inputs` is a flat map that,
depending on `decision_kind`, includes figures such as `device_free_mb`, `available_mb`,
`outstanding_reservations_mb`, `noise_buffer_mb`, `candidate_delta_mb`, and the governor state.

Decision points are re-evaluated every scheduling tick, so a naive per-evaluation emission would repeat the
same line many times per second. The exporter therefore **coalesces** a decision that holds steady, keyed by
`(decision_kind, subject)`:

- The first evaluation, or any change of `(verdict, reason)`, emits one record.
- While the same verdict holds, a further record is emitted only once every ~30 seconds, carrying
  `repeat_count` (how many evaluations it stands in for) rather than one record per tick.
- When the condition clears (the subject is admitted or its memory freed), a final record is emitted with
  `resolved` set to `true`.

So a sustained hold reads as one opening record, occasional heartbeats, and one resolution, not a flood.
`first_seen_ts` marks when the current unresolved condition first appeared.

`decision_kind` is one of `vram_admission`, `inference_dispatch`, `pp_deferral`, `reclaim_rung`,
`image_utilities_routing`, or `clearance`; `verdict` is one of `admit`, `defer`, `deny`, `withhold`, `freed`, or `no_op` (the
last three of which are *resolving*). Preload admission records under `vram_admission`, carrying the gate's
decision and its reason, so a head that never loads can be attributed offline without a log.

A `clearance` record is one staged job's pass at the clearance lease, the moment its weights would load. A hold
(`defer`, or `deny` past its deadline on evidence of a native crash) includes the price and the reading it was
judged on (`candidate_delta_mb`, `candidate_held_mb`, `partial_seat_mb`, `device_free_mb`, `available_mb`,
`outstanding_reservations_mb`, `noise_buffer_mb`), both clocks against their limits (`starved_seconds` against
`probe_after_seconds`, `lease_wait_seconds` against `attempt_deadline_seconds`), `sole_residency_holder` (whether
the job skips `probe_after_seconds` because its model holds the card alone), whether the card still reads as
having something to reclaim (`reclaimable_idle_model`, `reclaimable_idle_tenancy`, `idle_contexts_teardownable`),
`measured_attempt_spent`, `waiting_can_help` (other work on the card can still free room), any
`reclaim_applied_kinds`, and the same `room_*`, `tenancy_*` and `rung_*` fields as a dispatch deferral. The
resolving `admit` names how the job was granted: by price, at its partial-load seat, as a measured load
attempt, unpriced, or with the budget inactive.

Each `clearance` record includes the available observations used to price the job. The scheduler subtracts
the slot's last reported device reservation (`slot_reserved_mb`) from the job's memory requirement and compares
the remainder with free memory on the card. `slot_report_age_seconds` and `device_reading_age_seconds` give the
ages of the report and the free-memory reading, respectively.
If the slot loads or releases memory between readings, that change can affect both sides of the comparison
or neither. A large age difference makes the verdict unreliable.

An `inference_dispatch` deferral (and every `dispatch_hold` record) includes the measured room the hold was
judged against: `room_candidate_mb`, `room_available_mb`, `room_deficit_mb`, `room_reclaimable_mb`,
`room_unpausable_mb` and `room_closable` (whether the permitted reclaim rungs together cover the deficit);
`tenancy_<lane>_mb` for each class of holder on the card (`inference_target`, `inference_idle`,
`inference_busy`, `safety`, `post_process`, `utilities`, `vae_lane`, `component`, `foreign`);
`rung_<kind>_mb` and `rung_<kind>_permitted` for each reclaim rung (`idle_sibling_context`,
`post_process_lane`, `safety_off_gpu`, `utilities_lane`); and the hold's standing with its escape hatches:
`hold_seconds`, `starved_seconds`, `probe_state` (`waiting_<n>s`, `eligible`, `in_progress`, `spent`),
`whole_card_wants`, `whole_card_retired_by_measurement`, `whole_card_measured_mb`,
`whole_card_observations`. The hold WARNING in the log renders the same figures on one line.

The record that resolves a dispatch hold as `dispatch_admitted` has the figures of the admitting pass:
`candidate_delta_mb`, `device_free_mb`, `available_mb`, `outstanding_reservations_mb` and `noise_buffer_mb`,
the standing fields above, `admit_reason` (the arbiter's reason for the admitting verdict) and
`measured_attempt`. A dispatch that was never held writes no decision record.

For a safety process with fixed multi-GPU residency, `tenancy_safety_mb` is never lower than the learned-or-seed
safety footprint and `safety_off_gpu` is omitted from the room's rung fields entirely: it is capacity the card
cannot offer, not a currently forbidden action an operator setting could unlock. A job held because the safety
backlog temporarily excludes its only eligible card is classified under the `safety_backlog_exclusion`
dispatch-stall bucket until the backlog drains.

## Per-model rollups

The worker folds every finished job into session rollups, which reach the dashboard on the supervisor snapshot
(`WorkerStateSnapshot.stats_model_rollups`, `stats_baseline_rollups` and `stats_form_rollups`). The JSONL export
does not write them. A row is a
[`StatsRollupRow`][horde_worker_regen.process_management.ipc.supervisor_channel.StatsRollupRow]:

| Rollup | Key | Folded from |
| ------ | --- | ----------- |
| By model | `model` and `baseline` | Each finished image job. |
| By baseline | `baseline` | Each finished image job. |
| By form | `model`, which holds the alchemy form's name | Each finished alchemy form. |

| Field | Meaning |
| ----- | ------- |
| `jobs`, `faulted_jobs` | Jobs (or forms) folded, and how many of them faulted. |
| `megapixelsteps` | `width x height / 1,000,000 x steps x batch`, summed. |
| `sampling_seconds` | The children's sampling seconds, summed. Two lanes sampling at once each add theirs. |
| `e2e_seconds` | Pop to the end of submit, summed. |
| `batch_gt_one_jobs` | Jobs with a batch above one. |
| `vram_high_water_mb` | The highest VRAM high-water a child reported for a folded job. |
| `kudos` | The horde's paid kudos, summed. A faulted job or one without a figure adds 0. |
| `attributed_card_seconds` | The card seconds attributed to the model this session, summed over cards, by the rules in [Card-time attribution](../explanation/duty-cycle.md#card-time-attribution-which-model-each-card-second-went-to). A baseline row sums its models' rows. A form row reads 0. |

`kudos` over `attributed_card_seconds` is the model's kudos per card second. Unlike `sampling_seconds`, a card's
attributed seconds never exceed its wall, so the figure is a rate of the card. The attributed seconds include the
time of jobs that have not finalized yet. A benchmark level's reset restarts the rollups, and with them the
attributed seconds.

### Persisted card earning

The same figures, kept per card and per model in trailing 15-minute buckets, persist to
`.horde_worker_regen/card_earning.json` beside `perf_model.json`. The file is written after every tenth finished
job and at shutdown, by an atomic replace. A bucket counts for 24 hours after it closes. Load discards a file of
another schema version or bucket width, and drops each entry that is malformed, non-finite, negative or
older than the retention. Under test the figures stay in memory.

The file records the fingerprint of the capacity and workload settings that the figures were measured under.
The settings are the dashboard's list in
[Capacity and workload settings](../how-to/use-the-dashboard.md#capacity-and-workload-settings), reduced to one
value by `capacity_workload_fingerprint`. Load discards the buckets of a file written under another fingerprint,
and a file without one counts as another. The first launch after upgrading from a version without
standby and per-card settings in the fingerprint therefore starts a fresh window. Model comparisons
and claim decisions need fresh observations before they can use those rates. The control loop compares
the fingerprint once per tick. A reload or supervisor command restarts the window only when it changes
the measured settings. A restart drops the
retained buckets and adopts the new fingerprint. It does not touch the session totals behind the per-model
rollups. One INFO line reports each restart that drops figures. LoRA work suspended by a download or a full
disk does not restart the window. The read is
`CardEarningAccumulator.rate`: the model's kudos per attributed second, the card's other kudos per remaining wall
second, the model's job count, both denominators and each rate's standard error. A rate is `None` when its
denominator is zero.

A standard error treats its rate R as a ratio over the retained buckets. It is
`sqrt(n / (n - 1) x sum((kudos_i - R x seconds_i)^2)) / sum(seconds_i)`, summed over the n buckets with seconds in
the rate's denominator. Each bucket's deviation from the rate is therefore weighted by its seconds. A standard
error is `None` when its rate is `None` or fewer than two buckets count. The read also returns how many buckets each rate was read from. The pop claim's value verdict reads both
rates and both standard errors (see [Logs](logs.md#lines-that-say-a-mechanism-acted)).

Each bucket also holds a claim tally per card and model: the seconds during which a whole-card pop claim for the
model stood on the card. It is fed by the same tick as the attributed seconds and does not change them. A grant
can outlast its claim, and a multi-card host holds grants without a claim, so the claim seconds can be fewer than
the seconds under a grant. A file written before the tally existed loads under the same schema version, with
each tally's claim seconds at 0.

### Card earning on the supervisor snapshot

`WorkerStateSnapshot.card_earning` is a
[`CardEarningSnapshot`][horde_worker_regen.process_management.ipc.supervisor_channel.CardEarningSnapshot], built
by `HordeWorkerProcessManager._card_earning_snapshot` from one `CardEarningAccumulator.read_window` call. The
worker computes every figure, so the dashboard does not redo the statistics or the verdict. The read walks every
retained bucket and takes milliseconds to tens of milliseconds, so the worker reuses the figures for ten seconds
(`_CARD_EARNING_SNAPSHOT_REFRESH_SECONDS`). A window restart is shown at the next snapshot.

| Field | Meaning |
| ----- | ------- |
| `rows` | One [`CardEarningRow`][horde_worker_regen.process_management.ipc.supervisor_channel.CardEarningRow] per card and model with attributed seconds, counted jobs or claim seconds in the window, the most attributed seconds first. At most `EARNING_ROWS_IN_SNAPSHOT` (30). |
| `rows_omitted` | How many pairs the bound left out. A row left out holds at most a thirty-first of the window's attributed seconds. |
| `cards` | Per card: `wall_seconds`, `attributed_seconds` (to any model) and `unattributed_seconds` (the rest of the wall). |
| `window_started_at` | The start of the oldest retained bucket, or `None` when the window is empty. |
| `last_restart` | The last restart during this run or at load: `at` and `changed_settings`. `None` when there was none. |
| `verdict_min_jobs` | How many of a model's jobs must be counted on a card before its verdict can be other than `unmeasured` (`whole_card.POP_CLAIM_VALUE_MIN_JOBS`). The dashboard reads it for "(6 of 20 jobs)". `None` from a worker that does not report it. |

A row has the card, the model, `model_kudos_per_second` and `rest_kudos_per_second`, each with `_band_low` and
`_band_high`, then `jobs`, `model_buckets`, `rest_buckets`, `attributed_card_seconds`, `claim_seconds` and
`verdict`. A band end is the rate plus or minus `two_sided_95_band_width(buckets)` standard errors, from
`whole_card.rate_95_band`, which the verdict reads too. A band end is `None` when the rate or its standard error
is `None`. The verdict is `pop_claim_value_verdict` over the row's figures, as its string value.
`kudos_gap_to_rest` is the rest's rate less the model's rate, times the model's attributed card seconds. It
estimates the kudos given up by serving the model, and it is `None` when either rate is `None`. The estimate
holds only while the horde has other work for the card. The Insights earning findings state it and order by it.

The dashboard shows the figures on the Stats tab (see
[Card earning](../how-to/use-the-dashboard.md#card-earning)). Its words for a verdict come from
`tui/widgets/earning.py` `verdict_phrase`, which the Overview's residency panel and the Insights earning findings read too. A `pays` verdict reads
"earning well" when the model rate is at or above the rest rate and "about the same as the rest" when it is
under. An unknown verdict string is shown as it arrives.

A restart during a run names the changed settings by their `CapacityWorkloadSettings` field names, in declaration
order. The accumulator keeps the settings it last compared and names the fields with
`changed_capacity_workload_settings`. A restart is recorded at every settings change, even when the window held
no figures. A restart found at load has `changed_settings` set to `None`, because the file holds only the
previous fingerprint. The restart record is not persisted.

### Startup context readings on the supervisor snapshot

`WorkerStateSnapshot.startup_context_readings` holds one
[`StartupContextReading`][horde_worker_regen.process_management.ipc.supervisor_channel.StartupContextReading] per
card the worker drives, by device index. It is the startup probe's measurement of what a GPU process's context costs,
the memory a process uses before it loads a model (see [Logs](logs.md#startup-context-cost)).
`probe_session_accelerators` returns the selection as a `SessionAcceleratorProbe`, `SystemResources.context_readings`
holds it, and `process_manager.startup_context_readings` turns it into these rows. The measurement is fixed for the
session, so the worker builds the list once and reuses it. It builds the list again only when
`vram_per_process_overhead_mb` changes in a reload. Resources supplied without a probe, as in tests and the
dry-run harness, give an empty list.

| Field | Meaning |
| ----- | ------- |
| `device_index` | The card. |
| `chosen` | The run whose figures the worker uses: `first_context_mb`, `marginal_mb`, and the three device-wide readings `baseline_mb`, `after_context_mb` and `after_holder_mb`. A reading the probe did not take is `None`. |
| `verdict` | `consistent`, `inconsistent` or `unchecked`, the string value of `ContextReadingVerdict`. |
| `probe_runs` | How many probe runs read this card. A card that agreed on the first run reads above 1 when another card needed more runs. |
| `chosen_run` | The position of `chosen` among this card's runs, from 1. |
| `first_context_override_mb` | The `vram_per_process_overhead_mb` value when it is above 0, which replaces the measured first-context figure on every card. `None` when the setting is 0. |
| `runs` | Every run's figures in run order, for an `inconsistent` card. Empty for any other verdict. |

The dashboard shows the rows on the Stats tab (see
[Startup memory measurement](../how-to/use-the-dashboard.md#startup-memory-measurement)). Its words for a verdict
come from `tui/widgets/startup_measurement.py` `verdict_sentence` and `figure_in_use_sentence`, which the Insights
finding `startup_memory_figures_disagree` reads too. The startup log line keeps its own wording in
`utils/accelerator_probe.py`. An unknown verdict string is shown as it arrives.

## Stats tab: the Model pool section

When the [fixed model pool](../explanation/model_pool.md) is enabled, the dashboard's **Stats** tab grows a
**Model pool** section (it is absent entirely when the pool is off, so a worker that does not run the pool
sees an unchanged tab). It reports pool readiness and pop outcomes split by lane:

- **Seats** and **Bench**: how many seats are currently resident, logically seated, and configured in total,
  plus how many models are cooling down on the bench.
- **Last routed lane**: the advertising lane the most recent pool-routed pop used (`FIXED` for the seated-model
  offer, `FREE` for the wider offer).
- **Fixed lane** and **Free lane**: each lane's session-cumulative `matched / pops`, the match rate, and the
  number of matches whose model was already resident at acceptance time. A lane with no pops yet shows `-`.
  These are pop outcomes rather than completed-job throughput. A low fixed-lane match rate
  points to seated models the horde is not feeding; a low free-lane rate points to a thin wider offer.

In the same tab, the **By model totals** table marks any model that currently holds a pool seat with a `◆`
suffix (the panel subtitle includes the legend), so a seated model's jobs, megapixelsteps, and latency read in
place rather than in a duplicate per-seat table.

## See also

- [Logs](logs.md): the human-readable side of the same run.
- [Bridge configuration](../explanation/bridge_config.md#stats-export-and-retention): the export and
  retention config fields.
- [Command-line reference](cli.md#horde-stats): the `horde-stats` and `horde-duty-report` commands.
