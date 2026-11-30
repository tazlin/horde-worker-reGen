# Compute backends (NVIDIA, ROCm, XPU, MPS, CPU)

The worker runs on `hordelib`, which wraps ComfyUI, and **ComfyUI's `model_management` is already
backend-agnostic**: it detects and drives NVIDIA (CUDA), AMD (ROCm), Intel (XPU), Apple Silicon
(MPS), Ascend/NPU, Cambricon/MLU, DirectML and CPU, and exposes safe wrappers (`get_torch_device`,
`get_total_memory`, `get_free_memory`, `soft_empty_cache`, `get_all_torch_devices`). The worker's job
is to **not bypass that layer** with NVIDIA-only calls.

## The single source of accelerator truth

All device discovery, VRAM accounting and device-cache management route through
`hordelib.utils.torch_memory` (re-exported from `hordelib.api`):

- `enumerate_accelerators() -> list[AcceleratorInfo]` - every device on the machine, each tagged with
  an `AcceleratorKind` (`cuda`/`rocm`/`xpu`/`npu`/`mlu`/`mps`/`directml`/`cpu`).
- `get_torch_total_vram_mb()` / `get_torch_free_vram_mb()` - device VRAM, falling back to system RAM
  for CPU/MPS where there is no separate device memory.
- `clear_accelerator_cache()` - the backend-aware cache release (never a bare
  `from torch.cuda import empty_cache`).

Each helper has two paths:

1. **ComfyUI loaded** (the inference process): it delegates to `comfy.model_management`, detected via
   `sys.modules` so the call never *triggers* a ComfyUI import. This matters because the safety
   process must never import ComfyUI.
2. **ComfyUI not loaded** (the parent, the TUI setup page, the safety process): a plain-torch fallback
   that checks each backend in turn (`torch.cuda` for CUDA/ROCm, `torch.xpu`, `torch.backends.mps`,
   else CPU) instead of assuming `torch.cuda`. `enumerate_accelerators()` always returns at least one
   device (a CPU pseudo-device), so callers never get the empty inventory a bare
   `torch.cuda.device_count()` loop produces on a non-CUDA backend.

## Why this matters

`torch.cuda.device_count()` returns `0` and `torch.cuda.is_available()` is `False` on MPS/XPU/
DirectML, so any code that enumerates devices or reads VRAM directly through `torch.cuda` would see
*no hardware at all* on those backends. The worker's hardware probe (`SystemResources.detect`), the
inference process's cache clearing, the TUI setup page's VRAM sizing, and the benchmark's machine
info all consume the abstraction above instead.

## NVML is optional enrichment, not a requirement

`pynvml`/NVML provides GPU **utilization, temperature and power** telemetry (the benchmark duty-cycle
sampler in `utils/gpu_monitor.py` and the rich stats in `hordelib.utils.gpuinfo`). There is no
portable cross-backend torch equivalent, so this stays **NVIDIA-only and strictly optional**: when
NVML is absent the sampler collects nothing and reports `None`, and VRAM totals still come from the
backend-agnostic path. A missing `nvidia-smi`/NVML never breaks startup.

## A device that refuses work

A host driver fault can leave torch able to enumerate the device and read its memory while every tensor moved
onto it raises. NVIDIA user-space libraries that no longer match the loaded kernel module do this, usually
after a driver package update with no reboot. NVML then fails with a version mismatch and torch raises
`NVML_SUCCESS == DriverAPI::get()->nvmlInit_v2_() INTERNAL ASSERT FAILED` on the first weight load.

Each inference process checks for this at start, before it reports ready. It moves one element to the
execution device (`HordeInferenceProcess._verify_accelerator_accepts_work`). If the device raises, the process
reports `ACCELERATOR_UNUSABLE` with the error and exits. The parent latches `WorkerState.accelerator_unusable`,
logs one CRITICAL line, and the image and alchemy poppers stop popping (pop gate `accelerator_fault`). The
dashboard shows the reason.

The hold is sticky for the session. No restart of the worker repairs a host driver, and each job popped
meanwhile would fault and count against the worker on the horde. Reboot the host or reload its GPU driver
modules, then restart the worker.

An NVML failure alone does not hold intake. A card whose NVML cannot initialise and whose device still accepts
work is served from process reports, as the next section describes.

## Device memory readings without NVML

VRAM admission, the device-free governor, the reclaim ladder and the attribution drift check all work from
one per-card reading of free, total and used memory, taken once per governor tick. A ROCm, XPU or MPS card,
and an NVIDIA card whose NVML cannot initialise, never answer the NVML read, so the reading has three sources.
[`select_device_reading`][horde_worker_regen.process_management.resources.device_memory_source.select_device_reading]
is the one place that orders them:

1. **NVML.** Used for cards with a successful NVML reading. These cards do not use other sources, so a missed
   sample leaves the card without a reading until the next one.
2. **The Windows adapter counter** (`\GPU Adapter Memory(*)\Dedicated Usage`), for cards without a successful
   NVML reading. It counts dedicated memory across every process on the adapter and is vendor-neutral. The
   card's adapter is found from the worker processes holding memory on it. The counters are sampled on the
   paging monitor's thread, every half second once a card depends on them, and a sample more than four
   intervals old is not used.
3. **Process reports**, the figures a card's inference processes report through the backend-agnostic
   accelerator calls. Off Windows a process reads the whole device, so the reported figure stands. On Windows
   each process reads a process-local view of the card, so the figure is capped at the card's total less
   what the worker's processes have committed.

The worker logs one WARNING per card for each source other than NVML that it reads from.

On an RTX 4070 Ti SUPER under SD 1.5 and SDXL load, the adapter counter read in the same instant as NVML
was a constant 8 MB above NVML's used figure. NVML also holds back about 313 MB on that card that is neither
used nor free, so the adapter reading's free figure sits that much above NVML's. The Windows admission margin
covers it. The Windows process-report figure over-read free memory by a median 1500 MB in the same run.

Every reading is a
[`DeviceMemoryReading`][horde_worker_regen.process_management.resources.device_memory_source.DeviceMemoryReading]
that includes its source and its provenance with the figure, so a consumer cannot take the number without
knowing what it describes.

| Provenance | Where it comes from | What it describes |
| ---------- | ------------------- | ----------------- |
| `device_wide` | NVML, the Windows adapter counter, or process reports off Windows | Every tenant of the card |
| `process_local` | Process reports on Windows | The reporting process's view, capped by the committed ledger |
| `host_memory` | Process reports on an MPS or CPU device | System RAM the device shares with the host |

Most consumers price against the figure whatever its provenance: VRAM admission, the reclaim ladder, the GPU
start gate and the clamp sent to a cleared process. Four act only on a `device_wide` reading, because each
spends measured room on the strength of the figure alone or reads other programs' usage out of it:

- the sustained foreign-VRAM floor, which is total less free less the worker's share
- the measured post-processing overlap path (`_pp_overlap_measured_admits`)
- the clearance lease's tail-overlap handoff
- the managed text backend's launch footprint, which is a free-figure delta across another process's load

A `host_memory` card is recorded for admission and left out of the device-free governor. Its figure is system
RAM, which the RAM governor already governs.

The process-report figure has limits. On a Windows card it does not see memory another program holds, which
is why the adapter counter is taken first there. It measures no device-wide usage, so the attribution drift
check runs only on an NVML or adapter-counter reading. A card with no reporting process has no reading from
it. Treating process reports off Windows as device-wide is an assumption for ROCm and XPU that no hardware
run has checked. The adapter counter's agreement with NVML was measured on one NVIDIA card and one driver,
and AMD and Intel drivers are unmeasured.

Admission defers on a card with no reading, because at a cold start the first reading is at most one report
interval away. A card still unread after three report intervals has no source that will answer. From then on
the arbiter admits its loads on the predictive path, the scheduler logs one WARNING for the card, and the
device-free governor does not run on it. The first reading to arrive returns the card to measured admission.

## What still limits non-NVIDIA backends

The remaining constraints are **packaging, not worker code** (see the README's "Why fewer GPU types
than ComfyUI?"): DirectML and *locked* ROCm/XPU builds are blocked upstream in PyTorch (the
`pytorch-triton-rocm` / `pytorch-triton-xpu` sidecars are not published for the torch line the worker
pins), so those torch builds are installed ad-hoc rather than from the lockfile. AMD Windows uses the
same rule: the installer detects supported Radeon/Ryzen AI devices as `rocm-windows` and overlays AMD's
official ROCm Windows torch stack after syncing the universal base.
Because the overlay comes from outside the lockfile, the installer reads `torch.__version__` in the venv after
the overlay. If the local version tag shows the CPU build or a CUDA build, the sync fails and does not write
the sync stamp. A locked CUDA sync runs the same comparison and only prints a warning, because the lockfile
already fixes its build.
The runtime itself no longer hard-codes NVIDIA, and the heavy optional features are no longer in the base
install (see below), so a base worker installs and runs on the accelerators ComfyUI supports.

## Optional features and their dependencies

Two features depend on native packages that have no wheels for some accelerators, so they are **not in
the base install**. They live in worker install-time extras that re-export the corresponding
`horde-engine` extras:

| Worker extra | Enables | Native dependency | Wheels missing on |
| ------------ | ------- | ----------------- | ----------------- |
| `post-processing` | Upscale, face-fix, **and background removal** (one atomic bucket) | `rembg` (CPU); `lpips` rides along for the bundled face-fix node | `rembg` typically present on x86; absent on some accelerators |
| `controlnet` | ControlNet preprocessing / annotators | `onnxruntime` (DWPose) | Intel XPU, Apple MPS, Ascend |

Only `rembg` is the accelerator-gating dependency; `lpips` is a pure-Python package shipped in the same
extra only because horde-engine's vendored `facerestore_cf` node imports it but declares it nowhere.

Everything else (core image generation, the NSFW/CSAM safety classifier, ESRGAN upscalers, the
CodeFormer/GFPGAN face-fixers, LoRA, img2img) is pure PyTorch and runs on every backend. The extra
upscaler architectures (`spandrel-extra-arches`, horde-engine's `upscale-extra`) also ship in **base**
on every backend: it is a pure-Python universal wheel with no accelerator-specific blocker, so it is not
a per-backend feature extra; it only widens which upscaler models load.

### Install profiles ("NVIDIA/CPU full, others lean")

The bootstrap (`bootstrap.py sync`, used by every installer) chooses extras from the resolved torch
build:

- **NVIDIA (`cu126`/`cu130`/`cu132`) and CPU**: install `post-processing` and `controlnet` by default,
  so existing installs are unchanged.
- **ROCm / AMD Windows ROCm / XPU / MPS and other ad-hoc backends**: install **lean** (base only).

Override per install with `HORDE_WORKER_FEATURES` (comma or space separated):

```bash
# Opt a ROCm box into both features (their CPU wheels do exist on x86 Linux):
HORDE_WORKER_FEATURES="post-processing,controlnet" ./update-runtime.sh
# Force a lean NVIDIA install (skip the optional features):
HORDE_WORKER_FEATURES=none ./update-runtime.sh
```

For Intel XPU, install the torch build ad-hoc first (no locked build exists):

```bash
uv pip install torch torchvision --extra-index-url https://download.pytorch.org/whl/xpu
```

### Image-utilities capability venv (the second environment)

Some capabilities are served by the `horde-image-utilities` service, which runs from its **own virtual
environment** separate from the worker's `.venv`. Keeping it separate means its native, accelerator-gated
dependencies never share a dependency resolution with the worker's, so neither environment forces a
compromise on the other's pins.

**Where it lives.** In the peered data directory alongside the managed CPython and uv cache
(`<worker>-data/utilities-venv/`), so recreating or reinstalling the worker folder does not discard it.

**How it is provisioned.** After a successful worker sync, the bootstrap (`bootstrap.py sync`) provisions
the utilities venv when:

1. the resolved feature set is non-empty (the same `HORDE_WORKER_FEATURES` resolution used for the
   worker's own extras: NVIDIA/CPU want it by default, lean backends only when opted in, and `none` opts
   out), **and**
2. the checked-in utilities lock (`requirements/utilities/uv.lock`) is present.

It syncs the venv from that lock against the same pinned managed CPython, then records a stamp (the backend
token plus the utilities-lock SHA256) so a subsequent launch re-provisions only when the lock or backend
actually changes. A provisioning failure is non-fatal: the worker still runs, the failure is warned, and the
next sync retries it.

**The lockfile mechanism.** `requirements/utilities/` is a self-contained uv project (a `pyproject.toml`
plus a committed `uv.lock`, one lock with a build extra per locked torch build: `cu126`, `cu130`, `cu132`,
`cpu`). The bootstrap provisions with `uv sync --locked --extra <backend_token>` (pointing
`UV_PROJECT_ENVIRONMENT` at the peered utilities venv), so it installs strictly from the lock's recorded
sources: deterministic across machines, reusing the main `.venv`'s cached torch/CUDA wheels, and immune to a
box's ambient extra-index. The lock pins `torch`/`torchvision` to the same build the root `uv.lock` resolves
(a guard test enforces this) so the shared cache actually hits. A backend not covered by the lock has nothing
to provision (the step stays a no-op). See `requirements/README.md` for the layout and regeneration details.

**Controls.** `HORDE_WORKER_FEATURES` decides whether it is wanted (as above). To skip it for an emergency
worker-only install, pass `--skip-utilities` to `sync`/`install` or set `HORDE_WORKER_SKIP_UTILITIES=1`.
The same ensure step runs on a normal launch whose main `.venv` already matches `uv.lock`, so a developer
who initially used `uv sync` directly is repaired at the next managed launch.

### Config coercion (advertised == runnable)

Whatever is installed, the worker reads hordelib's capability registry
(`hordelib.api.available_features`) at startup and on every config reload, and coerces the bridge data
so it never advertises a feature it cannot run (`horde_worker_regen/capabilities.py`):

- If `rembg` is absent, `allow_post_processing` is coerced **off** with a warning. Post-processing is
  one atomic bucket because the AI Horde API cannot accept upscale/face-fix while refusing
  background-removal per job, so the whole option is disabled even though the upscalers/face-fixers
  themselves would run. (Alchemy forms are enumerated per-form, so alchemy still offers the pure-torch
  upscalers/face-fixers and drops only `strip_background`.)
- If `onnxruntime` is absent, `allow_controlnet` and `allow_sdxl_controlnet` are coerced **off**.

This means an operator can leave their existing config untouched when moving to a lean backend: the
worker self-limits to what it can serve rather than popping jobs it would fault.

> Verification note: the backend-agnostic paths are tested on **NVIDIA and CPU** directly, and on the
> other backends by code-path inspection plus mocked-backend unit tests
> (`tests/test_torch_memory.py` in hordelib, `tests/process_management/resources/test_system_resources.py` in
> the worker). They are expected to work on ROCm/XPU/MPS but are not yet hardware-verified there.

## CPU / alchemist-only mode (running without a usable GPU)

A worker can run with **no accelerator at all**, on the CPU torch build. CPU image generation is
impractically slow (~100x), so a CPU install runs in **alchemist-only mode**: image generation (the
"dreamer" role) is disabled, while the CPU-friendly alchemy forms (upscale, face-fix, interrogation,
captioning) stay on offer. This is the onboarding ramp for users without a viable GPU.

Alchemist-only is not only a CPU fallback: a GPU owner can choose it deliberately by setting
`dreamer: false` (with `alchemist: true`) to leave the card free for other work while still serving
alchemy. Both routes (a CPU install, or `dreamer: false`) are unified through one predicate,
[`capabilities.enabled_workloads`][horde_worker_regen.capabilities.enabled_workloads], which turns the
operator-facing role flags into the internal `WorkloadKind` set the rest of the worker reasons in (see
[Architecture](architecture.md#workloads-flows)). "Alchemist-only" simply means that set is `{alchemy}`.

### Why ComfyUI needs to be told to use CPU

ComfyUI's device state (`comfy.model_management.cpu_state`) defaults to *GPU* and only switches to CPU
on its `--cpu` CLI flag (or an Apple MPS auto-detect): it is **not** driven by `torch.cuda.is_available()`
being `False`. So on a CPU-only torch build it would still take the CUDA branch in `get_torch_device()`
and die with `RuntimeError: No CUDA GPUs are available` during hordelib's startup VRAM probe. hordelib
therefore detects a CPU-only build (`hordelib.utils.torch_memory.torch_build_is_cpu_only`, which checks
the *build* has no CUDA/HIP/XPU/MPS backend, not merely that a device is missing at runtime) and injects
`--cpu` itself in `do_comfy_import`. This is build-based on purpose: a CUDA build whose GPU is merely
masked or has a broken driver is **not** forced onto CPU, so a misconfigured GPU surfaces rather than
silently running 100x slower.

### The intended-backend sentinel

The installer records the chosen torch build in `bin/backend` (`cu132`/`rocm`/`cpu`/...). A `cpu` token
is the worker's signal for CPU / alchemist-only mode. `horde_worker_regen/compute_mode.py` is the
torch-free reader of that intent (the orchestrator and TUI must not load torch just to learn the mode),
and `HORDE_WORKER_BACKEND` overrides it for a one-off run. The runtime ground truth is the separate
`accelerator_probe`; `compute_mode.reconcile_with_probe` warns when the two disagree (a GPU install with
a broken driver, or a CPU install on a box that does have a GPU).

#### Runtime backstop for a CPU torch build with no sentinel

The sentinel is intent, set by the managed installer. A *manually* installed CPU torch (bypassing the
installer) leaves no sentinel, so `is_cpu_only_install()` reports a GPU build and the startup-time
behavior above (model coercion, one-process sizing) does not engage. To prevent the worker serving image
jobs it cannot run there, a torch-bearing inference child reports the CPU-only torch *build* to the parent
at startup (the `TORCH_BUILD_CPU_ONLY` signal, analogous to `TORCH_GPU_INCOMPATIBLE`). The parent latches
`WorkerState.torch_build_cpu_only`, which stops the **image** popper (alchemy keeps running) and drops
image generation from the snapshot's served workloads, so the dashboard still reshapes to alchemist-only.
This is build-based (it would not fire for a merely masked or broken GPU on a GPU build), making it the
runtime counterpart of the sentinel. Setting `HORDE_WORKER_BACKEND=cpu` (or running the installer's
`--cpu`) is still preferred, since only the sentinel is known early enough to also right-size the process
fleet and clear the model list at startup.

### What CPU mode changes

- **Capability coercion** (`capabilities.coerce_bridge_data_to_capabilities`): whenever image generation
  is not an enabled workload (a CPU install, or `dreamer: false`), the image model list and
  `dynamic_models` are coerced off so the worker never advertises or pops an image job. Alchemy is left
  untouched. (This sits alongside the `rembg`/`onnxruntime` coercions above.)
- **One inference process**: an alchemist-only worker forces each card's inference-process count to one
  ([`resolve_card_concurrency`][horde_worker_regen.process_management.process_manager.resolve_card_concurrency]
  with `serves_image_generation=False`) rather than spawning the image-generation fleet. Graph alchemy
  forms run on the dedicated post-processing lane; CLIP/text forms run on the safety process. The
  inference process also no longer treats an empty image-model database as fatal, and the download
  coordinator starts inference without waiting for an image model that will never arrive.
- **Fresh-install config**: a CPU install seeds `bridgeData.yaml` with `alchemist: true` and
  `dreamer: false` so the role is explicit out of the box.
- **TUI**: the overview reshapes around alchemy when alchemist-only (an "ALCHEMIST-ONLY WORKER" hero
  identity, alchemy-centric headline and pipeline, and a longer recent-jobs view); a CPU install still
  shows the `Compute: CPU (alchemist-only)` row. A GPU dreamer/mixed worker is unchanged.

### Switching CPU ⇄ GPU

Switching compute backend means swapping the torch build, so it is a re-run of the installer/updater with
a different backend, which rewrites `bin/backend` and re-syncs torch:

```bash
# Switch an install to CPU / alchemist-only:
./update-runtime.sh --cpu      # (update-runtime.cmd --cpu on Windows)
# Switch back to a GPU build:
./update-runtime.sh --cu132    # or the build the detector picks for your driver/GPU
```

The first install (`install.sh` / the `.exe`) also **offers** CPU/alchemist-only interactively when it
auto-detects a GPU, and selects CPU automatically when no GPU is found.

## Release coupling

The accelerator abstraction lives in `hordelib` (`horde-engine`). The worker depends on a **published
`horde-engine`** release, so these helpers reach the worker only once a `horde-engine` version that
includes them is published and the worker's pin is bumped. The CPU-mode `--cpu` injection
(`torch_build_is_cpu_only` + `do_comfy_import`) is part of that coupling: it ships to the worker only
with a `horde-engine` release that includes it.
