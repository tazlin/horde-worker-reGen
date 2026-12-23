# Footprint and pricing responsibility map

The learned footprint store records what a model costs a card, so admission can price work from what the hardware
did rather than from static seeds alone. Children report allocator peaks and per-job footprints, and feeders in
the parent attribute each reading to a job and a key. The store bounds the readings and keeps a raise-only watermark
and a recent window per key. From them it gives two prices per key, the seed raised by the watermark and the
margined measured figure once a key has enough jobs. Four readers price one job from the store, each for a different
decision (dispatch and preload, clearance, the residency head need and the dominance verdict). The foreign floor and
the reconciler's baseline sit beside the store and are measured from the card, as are the two context figures,
which are measured once at startup. The reasoning behind the
rules is in [VRAM arbiter](../explanation/vram_arbiter.md) and
[Resource governance](../explanation/resource_governance.md).

Paths are relative to `horde_worker_regen/process_management/`. `pricing` is `scheduling/admission/pricing.py`, the
store is `LearnedFootprintStore` in `resources/vram_footprints.py`, the dispatcher is `MessageDispatcher` in
`ipc/message_dispatcher.py`, and the scheduler is `InferenceScheduler` in `scheduling/inference_scheduler.py`.

```mermaid
flowchart LR
    report["child memory report<br/>process_peak_reserved_mb"] --> fold["dispatcher<br/>_observe_footprint_peak<br/>(one peak per job)"]
    report --> idle["dispatcher<br/>_observe_resident_footprint"]
    metrics["child job metrics<br/>vram_footprint"] --> jobfp["dispatcher<br/>_observe_job_footprint"]
    metrics -. resident weights .-> fold
    sample["disaggregated sample<br/>completion"] --> iso["scheduler<br/>observe_disaggregated_sampling_peak"]
    fold -->|"SAMPLE, SAMPLE_ACTIVATION"| store[("LearnedFootprintStore")]
    iso -->|SAMPLE_ISOLATED| store
    idle -->|RESIDENT| store
    jobfp -->|RESIDENT| store
    store --> dispatch["dispatch and preload<br/>pricing.candidate_delta_mb"]
    store --> clearance["clearance<br/>clearance.staged_sampling_peak_mb"]
    store --> head["residency head need<br/>_residency_head_need_mb"]
    store --> verdict["dominance verdict<br/>pricing.model_sampling_peak"]
```

## Feeding the store

A sampling key is a baseline, a resolution band, a platform and a stage, optionally narrowed to a job class (batch
size, hires fix). An at-rest key is a checkpoint. Every feeder files a reading under the job's own model, because a
lane still swapping reports the previous model's allocator high-water.

| Decision | Owner | Rule |
| --- | --- | --- |
| Which key a monolithic sampling reading is filed under | dispatcher `_observe_footprint_peak` | The key's baseline comes from `job.model`. A reading is dropped while the lane holds another model, while the lane is `INFERENCE_PRIMED` (its encode working set alone would lower the price), or when the job is not in progress, since the first attributed reading fixes the job's key. |
| How many observations one job makes | `_JobSamplingPeak`, `_commit_job_sampling_peak`, `_commit_ended_job_sampling_peaks` | A child sends several reports per job, so the readings fold into one running maximum that commits once when the job ends, and the 20-entry window counts jobs. A job that leaves progress without a result commits on the next report. |
| What counts as activation | `_commit_job_sampling_peak` through `_JobSamplingPeak.sampled_with_weights_whole` | A job whose measured resident weights show the checkpoint was on the card whole also commits its peak less those weights under `SAMPLE_ACTIVATION`, bounded by its sampler-only seed. A partial load does not commit an activation figure, because its peak carries streamed weights that would read as activation and push later seats deeper into partial loads. |
| Which key a disaggregated sampler reading is filed under | scheduler `observe_disaggregated_sampling_peak` | The job's `SAMPLE_ISOLATED` key, kept apart from `SAMPLE` so a monolithic peak cannot raise the isolated sampler's price. |
| Which key an at-rest reading is filed under | dispatcher `_observe_resident_footprint` (idle, settled slot with the weights resident); store `observe_job_footprint` (job metrics) | The checkpoint's `RESIDENT` key, in whole-device terms with the context included. |
| Whether a sampling reading is plausible | `resources/vram_footprints.py` `plausible_sampling_peak_mb`, checked per reading in the feeder and again at commit | A reading above the band's heaviest seed x 1.25 plus the context charge, capped at the card, is dropped. A `SAMPLE_ACTIVATION` key is bounded by the band's heaviest sampler-only seed. A child that overflows the card or caches another checkpoint reports card-sized figures, and the watermark only rises. |
| Which card a figure belongs to | `FootprintKey.card_total_gb` and `card_total_gb`. Feeders read the reporting process's total. Readers read the card they price through `view_card_total_gb` (`pricing.footprint_card_gb`, the scheduler's `_footprint_card_gb`) and safety's card through `_safety_card_gb` | A figure is filed under the reporting card's total rounded to the nearest GiB and prices only a card of that size. A card with no figure prices from the seed. A worker-wide view on a multi-card worker, or a card whose total is unreported, does not read a learned figure. Safety's figures are read for the safety process's card. `LearnedFootprintStore.has_measurement` reports whether a card-local key holds the measured minimum. |
| Which stored readings survive a load | `FOOTPRINT_STORE_SCHEMA_VERSION` (6), `_CARD_BLIND_SCHEMA_VERSIONS`, `_MISKEYED_SAMPLING_SCHEMA_VERSIONS`, the `driven_card_totals_gb` the process manager passes; `LearnedFootprintStore.sanitize_sampling_observations`, called by the scheduler with `max_batch` | A file of schemas 2 to 5 carries no card. It is re-keyed to the worker's card when the worker drives exactly one card of known size, and dropped with one log line otherwise. A file of schemas 2 to 4 also loads without its `SAMPLE` and `SAMPLE_ACTIVATION` entries, since older feeders filed them under the lane's model and a clamp cannot remove a misfiled figure below the bound. `SAMPLE_ISOLATED` and the at-rest stages load as written. The sanitiser then clamps every sampling window and watermark to its bound, taken on the key's own card. |

## Reading a key

| Decision | Owner | Rule |
| --- | --- | --- |
| The raise-only price | `LearnedFootprintStore.estimate_mb` | The static seed raised by the key's watermark, and the seed alone for a cold key. |
| The measured price | `measured_estimate_mb`, `measured_estimate_net_of_context_mb` | `None` until the 20-entry window holds 5 entries. A per-job stage prices at the window's second-highest entry, so one outlier job cannot set the price while two can. An at-rest stage prices at the window's maximum. Either is multiplied by 1.10 and has the platform context charge added. |
| The measured price of a job class | `measured_job_estimate_net_of_context_mb` | The class key's figure once it has 5 jobs, else the pooled band key's. |

## Pricing a job

| Decision | Owner | Rule |
| --- | --- | --- |
| What a dispatch or preload prices a job at | `pricing.candidate_delta_mb` through `pricing.learned_sampling_peak_mb`; the scheduler's copy `_learned_sampling_peak_mb` | The seed raised by the watermark, lowered by the class-else-pooled measured figure plus the LoRA delta, never below the job's core weights. A disaggregation-class job, or one beside an extra-large co-tenant, prices its `SAMPLE_ISOLATED` key. Weights already resident on the target are credited. |
| What a staged job is priced at clearance | `scheduling/admission/clearance.py` `staged_sampling_peak_mb` with `pricing.sampling_reserve_mb` | A monolithic job is its diffusion weights plus its activation raised to ComfyUI's inference reserve, since hordelib releases the text encoder before the clearance wait and the VAE loads with the decode. A disaggregation-class job, or one whose weights or reserve cannot be predicted, falls back to `candidate_delta_mb`. |
| What a residency head needs | scheduler `_residency_head_need_mb` through `_sampling_peak_mb` | The heaviest queued or running job of the model at its whole-job `SAMPLE` price, or at its partial seat when the price exceeds the room and the seat fits it. |
| A rung-2 model's seat | `pricing.partial_seat_mb` with `partial_seat_activation_mb` | A share of the weights plus the class-else-pooled `SAMPLE_ACTIVATION` figure raised to ComfyUI's reserve, the static seed until the key is measured. The watermark is not read, because under a grant the child must leave this figure free. A LoRA job does not qualify for a seat. At dispatch, a job on a card under WDDM paging does not qualify either. The seat used by the offer and the preload gate (`partial_seat_on_card_mb`, through the dominance verdict) is priced without the paging verdict. |
| A staged job's dispatch booking | `pricing.staging_charge_mb`, `dispatch_staging_charge_mb` | Under the clearance lease a dispatch books the family's support weights plus 348 MB, at least SDXL's figure, because a family with lighter support weights still allocates the encode working set. |
| Who nets a staged sibling's booking | `clearance.sibling_staging_relief_mb` | A sibling in its clearance wait has finished its encode and is netted whole. One still encoding stays charged the staging charge less what it holds. A cleared sibling keeps its whole charge, since it is about to load its weights. |
| Whether a lane keeps its weights | scheduler `_retention_fit` through `VramBudget.check_job`. For a rung-2 holder, `_holder_seat_retention` through `pricing.partial_seat_mb` | The static sampling seed (sampler-only for a disaggregation-class job) against the reported card total less the static tenants, the retained residents, the committed reserve and the foreign floor. It does not read a learned figure or measured free, since the driver's free figure cannot be trusted under WDDM paging. A model that holds the card's rung-2 residency and whose next job is its own (`_rung_two_holder_has_next_job`) is priced again at its partial-load seat, at the fallback weight share, when the static fit denies it. The seat is set against the same room and noise. A job without a seat (a LoRA job, or any job on a card under WDDM paging) keeps the static verdict. The verdict's log line starts with `seat:` or `static:` for the figure that decided. |
| Whether the driver is paging the worker's VRAM | `horde_worker_regen/utils/wddm_paging_monitor.py` `assess_worker_paging`, applied by `HordeWorkerProcessManager._evaluate_wddm_paging` (`_WDDM_PAGING_SHARED_THRESHOLD_MB`, 256 MB, and `_WDDM_PAGING_CONSECUTIVE_SAMPLES`, 2). The margin is the scheduler's `card_admission_margin_mb` | A worker process's shared GPU usage at or above 256 MB counts while the card's last device-wide free reading is at or under the card's admission margin. Where the card does not have a device-wide reading, or the process's card is unknown, the shared usage counts alone. Shared usage while dedicated memory is free is host memory registered with the driver by the process, and it does not count. Two consecutive counted samples set the verdict and the next sample without a counted process clears it. The scheduler holds it as `RetentionLedger.wddm_paging_active` through `note_wddm_paging`, and every reader reads that flag: `_should_keep_model_resident` (denies retention), the rising-edge reclaim in `note_wddm_paging`, `pricing.partial_seat_mb` and `VramArbiter._partial_seat_eligible` (refuse a partial seat), `VramArbiter._ceiling_attempt_candidate_eligible`, the scheduler's `build_clearance_inputs`, `_terminal_refusal_evidence`, `_pp_overlap_measured_admits` and `admission/materialization.py` `build_materialization_request`. The lifecycle's `_replace_if_paged_and_slow` reads the counted processes through `wddm_paging_victim_shared_mb_by_pid`. |
| Whether a card could ever seat a preload of the job | `resources/vram_arbiter.py` `card_can_seat`; `scheduling/admission/preload.py` `preload_slot_can_seat`, `slots_unable_to_seat` | The job's whole need against the card's achievable ceiling. The preload price on each slot is `preload_candidate_delta_mb`, the figure `price_preload` hands the arbiter, so a card the seat check refuses is a card where the arbiter would return a structural DENY, including where the store is thin for that card size and the seed prices it. `card_can_seat` is the only ceiling comparison, read by the structural DENY, `any_other_device_can_seat` and the preload target. A slot is skipped only when its card cannot seat the job at that price and another eligible card can seat it at its price once free, `candidate_delta_mb` with `co_tenant_discount=False`. A card running a job prices an extra-large job sampler-only (`prices_sampler_only_on_card`), and the discount ends with that job, which is when its lane becomes free to take the head. A card that seats the job only while busy is therefore not an alternative. |
| A checkpoint's at-rest figure | `pricing.learned_resident_footprint_mb`, `measured_resident_footprint_mb`; scheduler copies `_learned_resident_footprint_mb`, `_measured_resident_footprint_mb` | The learned figure is the `RESIDENT` watermark less the context constant. The measured figure is offered only for a model that has produced a result on this worker, so a model is not declared small before it has run. |

`SchedulingSnapshot.models_with_results` is `JobTracker.has_model_produced_result` restricted to the models a slot
holds or a job names, so the pricing copy and the scheduler copy of the at-rest gate agree for every model either
prices. The scheduler copies re-implement the `pricing` helpers, and a change to one rule has to land in both.

## The dominance verdict

| Decision | Owner | Rule |
| --- | --- | --- |
| The figure the verdict prices a model at | `pricing.model_sampling_peak` | The measured figure of the baseline's pooled `SAMPLE` key at its most-observed band, else the static seed of a plain batch-1 job at that band (or at `DOMINANCE_SEED_BAND`). The watermark is never read, since it carries card-sized child peaks and would price a model off the card on one reading. |
| The verdict's rung and its hysteresis | `pricing.dominance_rung`, `decide_card_dominance`, `DOMINANCE_HYSTERESIS_MB` (256 MB); scheduler `card_dominance` | Rung 2 when the peak, both contexts, the foreign floor and the margin exceed the card. Rung 1 when no offered partner, the model itself included, fits beside it. A held rung moves only when the slack crosses zero by more than 256 MB, so a peak drifting about a threshold does not flip the teardown. |
| Whether a model requires the whole card | `pricing.forecast_streaming` (`wants_whole_card`) | True for an operator pin or a rung-2 verdict. |

The verdict reads the pooled key, which holds batched and hires-fix jobs, while its seed branch prices a plain
batch-1 job. One batched job can therefore move every model of a baseline to a higher rung, while
`candidate_delta_mb` prices the job's own class.

## What a context costs

| Decision | Owner | Rule |
| --- | --- | --- |
| The first-context and marginal figures | `horde_worker_regen/utils/accelerator_probe.py` `probe_session_accelerators`, `select_context_readings`; held by `scheduling/context_overhead_model.py` `ContextOverheadModel` | Measured once, in a subprocess at construction before any child starts, from three device-wide NVML readings per card: before any context, after the probe's own context, and after a pinned holder process's context. The first-context figure is the second reading less the first, and the marginal is the third less the second. A card whose two figures differ by more than a quarter of the smaller (at least 64 MB) is measured again, up to three runs, and takes the first run that agrees, else the run with the median first-context figure, passing over a figure clamped to 0 while another reading exists. Work that does not fit is admitted when the figure is too low, so an even count resolves to the larger figure. Fixed for the session. `vram_per_process_overhead_mb` above 0 replaces the first-context figure. The selection (each card's verdict and every run's readings) is returned as `SessionAcceleratorProbe`, kept on `SystemResources.context_readings`, and published per driven card as `WorkerStateSnapshot.startup_context_readings` (`process_manager.startup_context_readings`, built once and rebuilt only when the override changes). The Stats tab shows it (`tui/widgets/startup_measurement.py`) and an `inconsistent` card raises the Insights finding `startup_memory_figures_disagree`. The idle-residency observation (`capture_idle_context_residency`, `invalidate_idle_context_floor`) can only raise the marginal, and it reads the first-context figure as a fixed input. |
| Which consumer reads which figure | scheduler `_per_process_overhead_mb`, `_marginal_or_seed_mb`, `resolved_context_constant_mb` | The dominance verdict (`_dominance_inputs`), the stream forecast (`forecast_weight_streaming`), the resident-process count (`max_coresident_for_peak`), the post-processing lane fit under a whole-card residency and the arbiter's sampling headroom (`DeviceVramState`) charge the first-context figure once and the marginal per extra context. The committed ledger charges every process the marginal, else the platform seed (`resolved_context_constant_mb`). The learned footprint store adds the platform seed (`platform_context_constant_mb()` with no argument), and it does not read either measured figure. |
| Whether the foreign floor reads a context figure | scheduler `_foreign_reading_worker_footprint` | Where the driver reports per-process usage for the worker's pids, the worker footprint is that usage, and it does not read either figure. Otherwise it is the committed ledger, which reads the marginal. Neither branch reads the first-context figure, so an over-read first context is not offset by a lower floor. |

## VRAM the worker does not hold

| Decision | Owner | Rule |
| --- | --- | --- |
| The foreign floor | `resources/foreign_vram_floor.py` `ForeignVramFloorTracker`, `floor_with_known_tenant_mb`; scheduler `_sustained_foreign_floor_mb`, `current_foreign_floor_mb` | The minimum of positive `total - free - worker footprint` readings over a trailing 120 s, withheld until the window has filled and raised to a managed tenant's footprint. A spike does not lower the ceiling, and a reading at or below zero is the worker's own over-charged footprint, so it is not a sample. Read by the arbiter ceiling, `achievable_ceiling_mb`, the verdict, retention, `unpausable_tenancy_mb`, the whole-card claim and safety placement. The worker footprint is the driver's per-process usage over the worker's pids when the driver lists them, and the committed ledger otherwise (`_foreign_reading_worker_footprint`). The ledger charges each process the marginal context figure (`resolved_context_constant_mb`), so the first-context figure is not read by either branch, and an over-read first context is not offset by a lower floor. Each move of the floor is logged with the footprint and its source (`_log_foreign_floor_move`), since the ledger branch can miss memory held by the worker's processes between jobs, which the floor then learns as foreign. |
| Conditional ceiling hold | `JobTracker.hold_model_by_ceiling`, `release_recovered_ceiling_holds` | Records demand per model and card. Reads project fit against the current ceiling. Each manager control tick forgets holds that fit with the 256 MB margin, even while intake pauses. Missing readings retain the hold. |
| A card's achievable ceiling | `resources/vram_arbiter.py` `DeviceVramState.achievable_ceiling_mb`; scheduler `achievable_ceiling_mb` | The card's total less the admission noise buffer and the foreign floor, the most one load could ever get on that card. The arbiter reads it from the cycle's frozen device state for the structural DENY, the ceiling attempt, `any_other_device_can_seat` and the preload seat check. The scheduler reads the same terms live, so a ceiling hold can lift as soon as the floor recedes, and `whole_card_seat` builds a `WholeCardSeat` from it, with or without the floor (`include_foreign_floor`). |
| Unattributed VRAM for serviceability | scheduler `serviceability_baseline_mb` | The reconciler's shared-device baseline (`HordeWorkerProcessManager.latest_baseline_estimate_mb`) raised to a managed tenant's footprint. Read by `model_serviceability_verdicts` for the pop offer and the preload gate's unserviceable-job fault. |
| Unattributed VRAM for the arbiter | scheduler `_admission_baseline_mb` | The same reconciler baseline without the tenant raise, 0 before one is captured, as the arbiter's `baseline_mb`. |

The foreign floor and the reconciler baseline are separate measurements of the same memory, and each decision reads
the one named above.

## What a model earns

| Decision | Owner | Rule |
| --- | --- | --- |
| What a model earns per card second | `scheduling/card_earning.py` `CardEarningAccumulator`, owned by the process manager and saved at its shutdown; time fed by the scheduler's `_observe_card_earning` from `record_slot_duty`, kudos by `WorkerRunMetrics._fold_rollup` | Each tick's elapsed time, clamped at `_ELIGIBLE_MAX_TICK_DT_SECONDS`, goes per card to the lanes with a job in flight, split equally by job model. With no job in flight it goes to the model of the card's whole-card grant of either rung, read from `WholeCardResidencyLedger.get` under the `None` key on a single-card host. Otherwise it counts in the card's wall only. The same tick tallies the claimed model's claim seconds while a whole-card pop claim stands on the card, read with `_standing_pop_claim` under the grant's ledger key. The tally does not change the split, and a file without it loads with it at 0. A folded image record credits its `kudos_reward` and one job to its `device_index` and model, and a faulted record credits the job and no kudos. The model rate is kudos over attributed seconds, and the rest rate is the card's other kudos over its wall less the model's seconds, over 15-minute buckets kept for 24 hours in `card_earning.json`. The file records the capacity and workload fingerprint from `HordeWorkerProcessManager._capacity_workload_fingerprint` (`ipc/supervisor_channel.py` `capacity_workload_fingerprint`, the dashboard's trend-notice list). Load discards a file of another fingerprint, and the control loop's `restart_window_if_changed` call drops the buckets when the fingerprint changes, keeping the session totals. The accumulator owns the restart record. It keeps the settings it last compared and names the changed fields with `supervisor_channel.changed_capacity_workload_settings`. A restart found at load does not name them. `read_window` returns every pair's figures, each card's time and the window status in one pass, and `HordeWorkerProcessManager._card_earning_snapshot` turns it into the snapshot's `card_earning`, with each band from `whole_card.rate_95_band` and the verdict from `pop_claim_value_verdict`. The pop claim reads it through `InferenceScheduler._pop_claim_value`, and a verdict of below the rest can withhold the claim (see "Whether a claim is withheld" in [the runs and residency map](responsibility-map-runs-and-residency.md#pop-intake)). No other scheduling decision reads it. A withheld claim does not accrue claim seconds. |

## Limits of what can be read from a log

- The monolithic feeder's drop of a reading taken while the lane holds another model logs at TRACE, and the
  counter `MessageDispatcher.footprint_readings_on_other_model` is not logged or reported, so a default log does
  not show how many readings were dropped.
- A key's window and watermark are visible only in the persisted store (`vram_footprints.json`).

## Where to read next

- [VRAM arbiter](../explanation/vram_arbiter.md): the learned-footprint feeder and schema passages and the
  dominance verdict under "The four layers", then
  [The partial-load seat](../explanation/vram_arbiter.md#the-partial-load-seat) and
  [Cross-job retention](../explanation/vram_arbiter.md#cross-job-retention).
- [Resource governance](../explanation/resource_governance.md#whole-card-residency-state): what the verdict's
  rungs open.
- [Runs and residency responsibility map](responsibility-map-runs-and-residency.md): the readers of the rung.
- [Logs](logs.md#vram-admission-diagnostics) for the hold lines that carry each price, and the
  `whole_card_residency_churn`, `residency_reconciliation_holds` and `vram_pressure` findings in
  [Log findings](log_findings.md).
