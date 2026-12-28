# Use the dashboard (`horde-worker`)

`horde-worker` launches the worker and shows you what it is doing, either in a browser tab or in your
terminal, from the same command. It is optional: on a server, in a container, or anywhere unattended,
[run headless](run-headless.md) instead.

In brief:

- `horde-worker.cmd` (Windows) or `./horde-worker.sh` opens a dashboard in a browser and leaves the
  worker running when you close the tab. `--terminal` draws the terminal dashboard in the terminal
  instead, and `--headless` runs the worker without a UI.
- There are two dashboards for the same worker. The **browser dashboard** is made of ordinary pages
  with buttons and plain wording, and a new install opens it. The **terminal dashboard** is denser
  and driven from the keyboard. [Choose between them](#two-dashboards-one-worker) at any time.
- A worker whose `bridgeData.yaml` is not filled in gets guided setup on first launch, so you do not
  have to hand-edit YAML to start.
- In the terminal dashboard, `F3` starts and stops the worker, `?` lists every key, and `Ctrl+P`
  searches every tab and command. It opens in its **Simple** level, and Advanced and Developer add
  detail to the same tabs.
- Using `--host` to bind outside loopback hands full control of your worker to anyone
  who can reach the port. Read [what a network-bound dashboard exposes](#what-a-network-bound-dashboard-exposes)
  before you do it.

## Two dashboards, one worker

Both dashboards attach to the same background worker, so switching does not restart the worker or
reset session statistics.

| | Browser dashboard | Terminal dashboard |
|---|---|---|
| Address | `http://127.0.0.1:8000/native` | `http://127.0.0.1:8000/`, or `--terminal` |
| Suits | A first worker, a phone, anyone who prefers buttons and plain pages | Operators who want everything on one dense screen and work from the keyboard |
| First run | Guided setup in three steps | The Getting started page |
| Covered in | [The browser dashboard](#the-browser-dashboard) | Every section from [Set up a new worker](#set-up-a-new-worker) down |

To switch for one visit, choose **Terminal dashboard** in the browser dashboard's side panel, or the
**Switch to the browser dashboard** bar above the terminal dashboard. To change which one opens when
you launch the worker, open **Which dashboard opens at launch** at the foot of any browser dashboard
page. `--dashboard native` or `--dashboard textual` on the launcher command overrides the choice for
one launch.

A new install opens the browser dashboard. An install made before that choice existed keeps opening
the terminal dashboard until you change it.

## The browser dashboard

### Guided setup

A new worker opens straight into guided setup. It has three steps:

1. **Choose how to help.** Generate images, process images, generate text, or a combination. Starting
   with one is the safer choice. An installation without graphics card support can process images or
   run a text model. Generating images and text on the same card is experimental.
2. **Choose what to offer.** For images, pick a preset. Each one shows the estimated download size and
   free space when known. A preset that clearly exceeds free space cannot be chosen. For image
   processing, tick the kinds of request to accept. For text, pick a model from the list or clear
   **Let the worker download and run the text model** to use an existing service. A new worker
   declines generation requests marked as adult (NSFW) unless you opt in.
3. **Connect your account.** Paste your [AI Horde API key](https://aihorde.net/register) and give
   each kind of work a separate public name.

**Review** shows the result in plain sentences. **Save and start contributing** starts the worker and
its downloads. **Save, start later** only writes the settings.

Guided setup can run again later from **Settings**, while the worker is stopped. Leave **Keep current
image settings** selected to keep a saved model list and its features. Choosing a preset replaces them.

### Day to day

| Page | What it is for |
|------|----------------|
| **Home** | Start or stop contributing, pause new requests, or take a **Timed break** for 15 minutes, 1 hour or 4 hours. Follow the current work and see your contributions this session. **Show performance** adds kudos per hour and GPU duty. |
| **Activity** | Follow requests and recent events. **Show technical details** adds process, performance and maintenance controls. **Compact view** fits a dense monitor on a small screen. |
| **Settings** | Every option, starting with the few that matter most. See [Edit settings in the browser](#edit-settings-in-the-browser). |
| **Controls** | Start, pause, resume and stop, plus restart, starting the worker automatically at launch, holding requests while models download, and maintenance mode on the horde. |
| **Schedule** | A timed break, daily quiet hours, and a limit on simultaneous image jobs. See [below](#schedule-a-break-or-limit-image-jobs). |
| **Downloads** | The files being fetched, with pause, a speed limit and the download order. |
| **Help** | Plain answers to common questions, a glossary, and a button that makes a [support bundle](#ask-for-help). |

The pages under **Advanced tools** are for looking deeper: Statistics, Graphics cards, Processes,
Insights, Logs, Diagnostics, Benchmark and Settings history. [The advanced tools guide](native-operations.md)
covers them. The section starts closed and stays as you leave it.

**Find** (Ctrl+K, or Cmd+K on a Mac) jumps to any page or setting by name or by what it does. On a
narrow screen, **More** opens the side panel. Search for “timed break”, “quiet hours” or “limit
simultaneous image requests” to jump to the matching controls. Opening a result makes no changes.

Home and Activity remember their detail settings in this browser. To start on Activity, choose
**Open Activity first in this browser** under **Which dashboard opens at launch**. Guided setup still
comes first on a new worker. Choosing **Home** always opens Home.

The dot beside **Connected** turns red when the dashboard loses the worker. The page then
shows a notice, and the figures on screen are the last ones received. Closing the tab does not stop the worker.

### Schedule a break or limit image jobs

Open **Schedule** in the browser or **Control** in the terminal. A timed break pauses new work for
1 to 1,440 minutes while accepted requests finish. Quiet hours repeat every day on the worker computer's
clock and may cross midnight. For example, a one-hour break at 9:30 pm and quiet hours from 10 pm
to 7 am leave the worker paused until 7 am.

- **End timed break** keeps quiet hours in place. Removing quiet hours keeps the timer.
- **Pause** takes over until you resume. **Resume** cancels the timer and skips the current quiet
  period. Tomorrow's quiet hours stay scheduled.
- Closing a browser tab leaves both in effect. A break expires when the worker host or standalone
  terminal exits. Real dashboard launches remember quiet hours. Simulations keep them in memory.
- Scheduling only resumes a worker it paused and never starts a stopped worker. An automatic resume
  leaves Horde maintenance alone.

Under **Automatic pauses** you can pause while on battery power or while selected applications
run. Enter up to 12 executable names such as `game.exe`, separated by commas. Windows can also
wait until your login session has been idle for the number of minutes you choose. Enter 0 to disable
the idle rule. The controls refer to the computer running the worker, even from a phone.

These checks are off initially. The dashboard host or standalone terminal checks enabled rules
about every five seconds while the worker runs. Existing requests finish. New requests resume
when every pause condition clears. If a check fails the worker pauses. A computer without a battery
can keep working on mains power. **Resume** skips current conditions until
they clear. Future occurrences still pause the worker. Other dashboard operators can see the
configured names and pause reasons. The dashboard does not send a list of running applications.
These rules apply to dashboard launches, including the terminal dashboard. A headless launch
does not run the dashboard scheduler.

For a running image worker, set the number of simultaneous image jobs between one and the displayed
maximum. The browser also offers half the available slots rounded up, or all slots. This temporary
limit lasts until the worker restarts or re-reads its settings. One job can still use a whole graphics
card. This setting does not limit power use.

### Edit settings in the browser

**Settings** opens on **Essentials**. Choose a category on the left, or with the **Category** selector
on a phone. The categories match the terminal dashboard's Config tabs. **Find a setting** searches
every category by label, description and YAML key. If a match is hidden, raise **Detail level**.
**Show configuration keys** puts the YAML key under each label. Nested keys use dotted paths such as
`model_pool.seats`, and a path can be searched even while keys are hidden. Open **Models** to choose
image models or add a custom model.

Edits stay in the form as you move between categories. **Show changes** gathers the pending edits
from every category. **Undo** restores one setting, and **Discard changes** restores them all.
**Hardware presets** puts its selections into the same draft for review.

For a per-card change, choose the **Advanced** detail level, open **Multi-GPU** and choose **Edit
per-card settings**. Pick a card and a setting, then **Set override** or **Use global value**.

**Review changes** lists what will be saved and which settings need a restart. Restart from
**Controls**. If the file changed while you were editing, the page shows the conflicting changes
before it lets you save. **Reload from disk** is offered when you do not have pending edits.

[The settings guide](native-settings.md) covers favorites, live values and draft recovery.
[Settings history](native-history.md) compares earlier versions, restores selected settings and moves
a profile between workers.

### Ask for help

**Help** has a **Make a support bundle** button. It writes one zip file beside the worker with the
recent logs and a summary of the computer, with your API key and tokens removed, and offers it as a
download. Attach it when you ask for help in
[#local-workers on the AI Horde Discord](https://discord.com/channels/781145214752129095/1076124012305993768).

### Which pages open where

Home, Activity, Controls, Schedule, Downloads, Statistics, Graphics cards, Processes and Help work
from the worker's live readings, so they open for any worker the dashboard is attached to.

Settings, guided setup, Insights, Logs, Diagnostics, Benchmark and Settings history read or write
files beside the worker. They open only when the worker's launcher confirms it uses the same
`bridgeData.yaml` as the dashboard. A worker configured through environment variables does not
have such a file, so those pages show a message that they are unavailable. Their links are hidden.

On a network bind, open `http://<worker-machine>:<dashboard-port>/native` yourself. To require a
sign-in, use the [HTTPS administration server](../reference/cli.md#authenticated-native-administration).

### Try it without a worker

Simulation mode runs sample jobs without a GPU, model downloads or an API key.
The kudos shown are simulated. Use a separate pair of free ports so the launcher starts a fresh synthetic host:

```bash
horde-worker-web --process-mode fake --dashboard native --host 127.0.0.1 --port 8100 --host-port 18100
```

Open [Home](http://127.0.0.1:8100/native) and choose **Start simulation** to see sample jobs.
**Guided setup** uses a sample account, names and models. From there, **Save and start simulation**
starts the same jobs. All tabs share the temporary settings until the dashboard server closes.
Changing the settings does not change the simulated workload. Logs, Diagnostics, Benchmark and
Settings history need a real worker.

For the terminal dashboard, run `horde-worker --process-mode fake`. **Getting started** and
**Config** share temporary sample settings until the TUI closes. Applying or restoring benchmark
settings is disabled. Your real worker configuration stays untouched.

The rest of this page describes the terminal dashboard.

## Before you start

You need the worker installed ([install](install.md)) and, to earn kudos, an
[AI Horde](https://aihorde.net/) API key. You do not need to download models first, because
setup selects and downloads them for you.

## Launch it

The launcher scripts offer three peer interfaces:

```bash
# Windows
horde-worker.cmd            # web dashboard in your browser (default)
horde-worker.cmd --terminal # the dashboard in this terminal (no browser)
horde-worker.cmd --headless # no UI: the worker runs in the foreground, printing to this console

# Linux / macOS
./horde-worker.sh
./horde-worker.sh --terminal
./horde-worker.sh --headless
```

| Mode | Where the UI is | What closing it does |
|------|-----------------|----------------------|
| default | A browser tab, served from `127.0.0.1:8000` | The worker keeps running in a background host. Reopen to reconnect. |
| `--terminal` | The terminal you launched from | Stops the worker. |
| `--headless` | No UI. The worker prints to the console | Stops the worker. |

`--headless` is the same path as `run_worker`: it verifies your models, then runs the worker directly,
so a service or a log collector sees the worker's own output. See [Run headless](run-headless.md).

On a machine with no graphical display, the default mode notices that no browser can be opened and
falls back to the in-terminal dashboard. With no terminal either, it tells you to use `--headless`, or
`--host` to serve the dashboard to another machine.

You should see the status bar name your worker and show a lifecycle badge within a few seconds. If the
worker is not started yet, press `F3`.

## Set up a new worker

The first launch of a worker whose `bridgeData.yaml` is not yet filled in opens the **Getting started**
page. Choose one or more roles with **Space** and enter a distinct public name for each. Use your
AI Horde API key to credit your account. Leave saved credentials blank to keep them.

- **Process images** works on a CPU installation. Use the arrow keys and **Space** to choose
  processing tasks. Captioning downloads an extra model. Checking for adult content is separate from
  accepting generation requests marked as adult.
- **Generate text** lets you choose a downloadable model or enter a local path. The picker shows
  download size and measured memory when known. Review context and response limits in tokens.
  If you already run a text service, clear the option to run the model here and check its address in Config.
- **Generate images** requires graphics card support. Sharing one card with text generation is experimental.

For image generation, both dashboards offer the following presets.

| Preset | Models | Accepts |
|--------|--------|---------|
| **Essentials** | One popular model. | Post-processing (upscaling, face fixing). No LoRA, no ControlNet. |
| **Recommended** | One, three or five popular models based on the first device's memory. Three when unknown. | Post-processing and, with a Civitai token, LoRA work. LoRA files download as jobs ask for them. |
| **Showcase** | Adds larger SDXL models. | Post-processing, ControlNet and, with a Civitai token, LoRA. |

The suggested count cannot guarantee that a specific model will run. Each preset shows its estimated
download and available disk space when known. A preset that
does not fit stays visible but cannot be chosen, and says how much more space it needs. **Choose my own
models instead** opens the same model picker the Config tab uses.

The LoRA presets also ask for an optional **Civitai token**. Without it, setup leaves LoRA off.
Add a token and enable LoRA in Config when you want to take these jobs. Leaving the field empty does not remove a token you
already have.

Choose **Review setup** to check your choices without writing anything. **Save and start** starts a
stopped worker. **Save, start later** leaves it stopped until you press `F3` or **Start contributing**.
If you edit an existing worker while it is running, restart it to use the new settings. Saving preserves
unrelated settings in `bridgeData.yaml` and records the before and after versions in settings history.

Verify it worked: the **Downloads** tab lists your selected models with live progress. A first run of
30 to 60 minutes is normal, depending on the preset and your connection. The worker serves each model
as it finishes, so leave the window open. Once one is done, the Overview shows a job in flight.

To change any of this later, the **Getting started** action stays on the Simple home screen. Existing
installs with complete config are never sent to the page. In simulation mode, Getting started
and Config share a temporary file with a sample account. Closing the TUI removes it.
Setup is unavailable when the worker uses environment settings (`-e`), the host cannot confirm the
local file, or the TUI is shared over an exposed network connection.

## Choose how much detail you see

| Level | What it is for |
|-------|----------------|
| **Simple** (default) | Contributing without needing to understand the worker: plain wording, live per-request progress, and the settings most contributors change. |
| **Advanced** | The full dashboard: queues, per-process state, scheduler behaviour, download detail, and the whole configuration. |
| **Developer** | Advanced plus the worker's internal safety levers: hung-process timeouts, the VRAM and RAM budgets, and the fault breakers. Entering it asks you to confirm once. |

Change level on the Config tab's **Dashboard** page, or press `Ctrl+P` and search for the level. The
choice is remembered between runs.

Every tab exists at every level. The level changes how much each tab shows, never which tabs you have,
so anything you learn to find in Simple is in the same place in Developer.

Simple holds back three things:

- The Config tab's tuning pages, whose settings only mean something beside the measurements that would
  justify changing them. Simple keeps Dashboard, Essentials, Models, Content, Features, Alchemy, Text,
  and LoRA & Downloads. Text is there for the same reason Alchemy is: a scribe is a worker role, and
  its role switch, name and model are the same kind of decision the dreamer settings are. The backend
  tuning on that page is held back per field, not by withholding the page.
- The GPU table's tuning columns.
- The three shortcuts that act on the Advanced Overview (`C`, `H`, `F6`), since Simple shows a
  different view.

Developer adds the settings the worker uses to police itself: the timeouts that decide when a process
counts as hung, the VRAM and RAM budgets the arbiter enforces, whole-card residency, and the breakers
for post-processing faults, unservable models, and self-maintenance. Set carelessly, these remove a
protection without saying so, or trip on healthy work. That is why they sit behind a level you choose
on purpose.

Settings you cannot see are still preserved. Saving from any level writes back everything already in
`bridgeData.yaml`, so moving between levels never rewrites a tuned config.

### The Simple home screen

Simple's Overview opens with a line naming what the worker is doing, then a posture line, then which
worker this is: its name and version, the horde account it contributes for, how long this session has
run, what it offers requesters, how many models it serves, and how many requests it takes at once. Under
that sit the session totals, requests completed and kudos earned, with the hourly rate the worker
measures while it works. The rate reads as unknown rather than zero until there is enough to measure.

The posture line is always there, on a healthy worker as much as a struggling one: whether the dashboard
is still in contact with the worker, how long ago the worker last asked the horde for work ("never asked
yet" before its first pop), how many of the models it serves are loaded, and, for a scribe, what state
its text backend is in. Those are the three facts that separate a worker with nothing to do from one
that has stopped asking and one with nothing loaded to serve with.

The small chart under each total is a rate rather than the total drawn again: it shows how much
finished in each slice of the last fifteen minutes, so a worker that stops earning flattens to the
baseline within a couple of minutes. Below it are the requests in flight with their progress, and the
**Recent** card.

With nothing in flight, the card that would show progress says what each workload the worker serves is
waiting for, one sentence each: no image requests in progress, a text backend starting (with
roughly how long that took last time, once one start has been measured), the download it is waiting for
named, or, once, that maintenance is holding requests back.

**Recent** is the worker's own account of what it did, newest last: requests finished and what each
earned, a model starting to load and becoming ready to serve, the text backend coming up or restarting,
a process the worker recovered, a download finishing, the horde holding requests back and releasing them,
and the worker backing off after trouble reaching the horde. Accepted requests are not listed there: one
line per request would push everything else off the card. The browser page's own **Recent** section
includes the same lines with how long ago each happened.

A scribe worker's text requests sit in the same two places. The offers line names text generation and
the model loaded by the backend. Requests in flight show a text generation's progress, as a
percentage where the backend counts tokens and as the count of stream records where it does not; and a
finished text request names the model, the tokens it produced when they were counted, how long it took
and what it earned.

One card appears only when something is off: a health finding, maintenance holding new requests back,
the worker waiting after repeated trouble reaching the horde, processes it restarted on its own this
session, a text backend that has not reported a loaded model, or a text request that has stopped
producing words. A healthy worker shows no such card, so seeing one is itself the signal.

### Appearance

The Config tab's **Dashboard** page also chooses a theme (**Horde Dark**, **Horde Light**, or
**Terminal colours**, which follows your terminal's own 16-colour palette and suits low-colour or
high-contrast setups) and a spacing density for the Advanced and Developer surfaces.

**First terminal tab** opens the terminal dashboard on Overview or Live activity. **Browser opens**
chooses the browser or terminal dashboard on the next local browser launch. The latter choice
is available for real workers in local sessions. Neither preference needs a worker restart.

## The tabs

| Tab | What it answers |
|-----|-----------------|
| [**Overview**](#overview) | What is the worker doing right now, and is anything wrong? |
| [**Stats**](#stats) | What has this session produced, by model and by baseline? |
| **GPUs** | How is each card doing: VRAM headroom, contexts, throughput, and duty? |
| [**Live**](#live) | What is each worker process doing, and where is the RAM going? |
| **Downloads** | How far along are the model downloads? Pause, resume, or cap the bandwidth here. |
| **Control** | Start, stop, pause, restart, auto-start on launch, and horde-side maintenance. |
| **Logs** | What did the worker write? Tail any log with level and substring filters. |
| **Diagnostics** | What problems do the worker logs reveal, and what can I do about them? |
| [**Config**](#config) | Everything in `bridgeData.yaml`, as a form. |
| [**Insights**](#insights) | What should I change, given what this worker has measured? |
| [**Benchmark**](#benchmark) | What can this machine actually sustain? |

**GPUs** shows one collapsed card on a single-GPU host, and flags a card under near-OOM pressure.
Details density (`F6`) adds the whole-card residency each card holds and any models gone locally
unservable on it. On a worker that counts intake per card, an **Intake** column states whether pops can
feed each card. It appears at every level, Simple included, when the tab is wide enough. **Logs** reads the same `logs/bridge.log` and `logs/bridge_n.log` files the worker
already writes; see [Logs](../reference/logs.md) for what is in them.

The descriptions below are the Advanced presentation. Simple shows plain-language equivalents on
Overview, Live, and Downloads, and puts a one-line explanation above the other tabs' widgets.

On Stats, Control, Logs, and Insights, a **What these numbers say right now** panel appears whenever
the live figures are worth a comment: a share of requests faulting, restarts the worker made on its
own, failures in a row, a session spent mostly waiting for work. Each sentence quotes your worker's own
numbers and says what to do, if anything. It is absent when there is nothing to say, so its presence is
the signal. Fold it away with its ▼ once you have read it.

### Overview

The Overview includes the headline metrics (jobs submitted and faulted, queue depth, GPU duty cycle,
kudos/hr), the **Health** checklist, and a **Now / Next / Why** strip stating what the scheduler is
doing and what it is waiting on. Panel titles show counts (`Health · 2 models`,
`Processes · 3/4 alive · 2 hot`, `Queue · 5 pending · 1,234 MP`, `GPUs · 2 cards · 41% duty`), so the
scale of things reads without expanding a row.

Two tables split the same worker along different axes. The **Work ledger** is job-owned: one row per
job, listed in the order the worker will serve them. The process table is process-owned: slot state,
resident model, GPU, memory, heartbeat, and completed count.

A scribe worker's text backend is the last row of the process table, typed **Text Backend**. It is an
external program rather than one of the worker's own processes, so its cells read a little differently:
the id column shows its OS pid, the state column shows what the worker's supervisor is doing with it
(`provisioning` while the program is still being obtained, then `launching`, `ready`,
`relaunching in 8 s`, or `not obtained` when the program could not be fetched at all) plus its token
rate while it generates, the GPU column is a dash when it runs on no card, and the baseline column gives
the context size it was loaded with. The Live tab's Backend line reads "program not yet obtained" until
the command line has been rendered, and includes the reason on the row when obtaining failed. The
headline above says which of those the worker is in: warming up while the backend is being obtained or
started, a warning once that has run past the readiness patience, and an error past twice it naming where
to look (this row and `logs/text_backend.log` for a backend the worker launches, `kai_url` for one you
run). Its VRAM
figure is marked **measured**: it is how much the card's free memory dropped while the backend loaded, not
an allocator reading like the inference slots', so the two are not comparable. The heartbeat column is how
long ago the backend last responded to a readiness probe, which runs only during startup, so
that figure grows while it serves and is not a sign of trouble.

The worker panel's first line is the worker's identity: every enabled role's horde name, joined with
"and". A role you switched off is never named there, whatever name its field still holds.

A scribe worker also gets a **Text** panel beside the alchemy one. It states whether the backend has
reported a loaded model (and how long it has not, when it has not), the model it loaded, the context and
generation limits the worker advertises, the session's in-flight, completed and faulted counts with the
kudos text earned, and the most recent token rate. A backend that counts no tokens says so in place of
the rate rather than showing a dash, because the absence holds for that backend's whole life rather than
for this moment. On a worker whose only role is scribe, the worker panel names it **Scribe** with the
scribe identity, as an alchemist-only worker is named for its alchemist.

Simple's "Offers" line claims image work only when the dreamer role is on: the flags behind image-to-image,
LoRA, ControlNet and post-processing default on, so a scribe-only or alchemist-only worker would otherwise
advertise work it never pops.

A **Governance** panel consolidates the pop governors and the scheduler's RAM and preload diagnostics;
its title says how many governors are actively holding work back. Multi-GPU workers also get a
per-card strip (one row per GPU: VRAM bar, contexts, active jobs). On a worker that
[counts intake per card](run-multiple-gpus.md#concurrency-and-intake-are-per-card), details density
(`F6`) adds each card's intake state to its row, in the same words as the GPUs tab's **Intake** column.
On the GPUs tab, **Max jobs** shows the live dispatch limit followed by the provisioned limit when
they differ. For example, `1/2` allows one concurrent job on a card provisioned for two. A single
number means the limits agree or an older worker reported only provisioned capacity. Sampling grants
can be lower when the operator configured fewer lease slots.

#### The claim rows of the residency panel

The **Whole-card residency** panel shows a whole-card pop claim whether or not a residency is held. While a
claim stands, the worker asks the horde only for one model, so the card stays with it.

| Row | Meaning |
|-----|---------|
| **Offering only** | The model the worker asks the horde for while the claim stands. |
| **Ends in** | Time left before the claim's maximum hold ends it. |
| **Claim value** | Whether that model earns as much per card second as the rest of the card's work, in the words of the Stats tab's [Card earning](#card-earning) section. It reads "not below the rest" until the Stats figures for the model reach the dashboard. |
| **Held because** | Shown when the model earns below the rest and the worker still asks only for it: `whole_card_claim_policy` is always, the model is in `whole_card_claim_always_models`, it is pinned to a model pool seat, or the card fits it only at a reduced size. |
| **Not holding the card for** and **Because** | A model holds the card, but it earns below the rest of the card's work, so the worker asks the horde for the other models. To change this, set **Hold the card for low-earning models** to Always, or add the model to **Always hold the card for these models**, on the Config tab's Models page. |
| **Not asking for** and **Asked for again** | The worker does not ask the horde for this low-earning model now. Its jobs already taken finish first. **Asked for again** gives the time left once they have finished, and reads "after its jobs finish" until then. It can come back sooner, when the horde has no other work or the worker has none. The row stays after the card is given back, until the model is asked for again. The wait is **Seconds a low-earning model stays out after its jobs finish** on the Config tab (Advanced). |
| **Offering only: no longer** and **Because** | Shown for a while after a claim ends: the maximum hold elapsed, the horde had no further work for the model, or the residency ended. |

#### Reading a work-ledger row

Each row names the job's pop order, age, stage, model, the process and GPU it is dispatched to, and its
progress. `J` collapses finished rows into a one-line count while keeping in-progress work visible.

The **Size** cell states everything that decides how much work a job is, and a legend under the table
names its parts:

| Part | Example | Meaning |
|------|---------|---------|
| resolution | `832×1216` | The image size the request asks for. |
| steps | `28s` | Denoising steps. |
| batch | `n4` | Images per job. Absent when the job asks for one. |
| sampler | `dpmpp_sde` | The sampler the request names. |
| order | `²` | Model evaluations one step costs. Absent for a first-order sampler. |
| cost | `2.22×` | Measured per-step cost against `k_euler`, published by `horde_sdk`. |

An adaptive sampler shows neither an order nor a cost, since it chooses its own iteration count from
the requested steps.

Alchemy forms appear in the ledger and the Queue as their own rows, with the form where a model name
goes (prefixed `⚗`) and the source image's resolution as the size. In pipeline-disaggregation mode the
ledger also has a per-job stage line (prefixed `Disagg:`) showing where each in-flight job sits in
its pipeline and which process holds its current stage.

Text generations are ledger rows too: queued until the backend takes one, then `inference` while it
produces output, with no process or GPU, since they run in a separate program the worker reaches over
HTTP. What the Progress cell counts depends on what the backend can report, and the cell names its unit:

| Cell | Meaning |
|------|---------|
| `40/160 tokens` | The backend counts its own tokens, measured against the length the request asked for. |
| `???????? 12 chunks` | The backend counts none, so the row shows the stream records that have arrived. Twelve records is not twelve tokens, and there is no total to divide by, so the bar is indeterminate rather than showing a percentage. |
| `16.0 tok/s` in the `it/s` column | Generated tokens per second, shown only where the backend counts them. |

Only a backend built with the per-request statistics route counts tokens; a stock one reports the text
arriving and nothing a token count can honestly be derived from.

#### Trends

`T` cycles the trend window across 5m, 15m, 30m, 60m, 120m, and All; `R` resets the buffers without
touching session totals. Changing the window filters retained history rather than resetting it, and
each finite window draws fixed buckets from `now - window` to `now`, so a warming-up worker shows empty
early buckets instead of a graph that only covers the samples it has. Explicit resets mark the trends as
stabilizing, and so do the changes listed under
[Capacity and workload settings](#capacity-and-workload-settings).

**Kudos/hr** is an active rate: kudos earned in the window divided by the time the pipeline actually
held work. It is not kudos per wall hour, so the dashboard writes "while working" beside it on the Trends
row, in the hero line and on the Stats tab. It therefore reads steadily instead of sawtoothing on each submit, and it charges neither
the cold start before your first job nor an idle or maintenance stretch. A pause still counts while it
drains queued work, since kudos keep landing. The session figure in the hero line and the status bar is
the same measure over the whole session. The held-work clock is worker-wide (`WorkerState.tick_eligible_seconds`),
so the rate does not split by card or model. The per-model figure is described in
[Stats export](../reference/stats.md#per-model-rollups). An alchemist worker gets a **Forms/hr** row beside Jobs/hr.

If the GPU is near-idle while a job is in flight, the Trends border and its GPU-duty row turn orange
with a `(!)`. On a multi-GPU worker the row states each card's own duty and the alert names the card it
means, because the headline figure is a mean across the driven cards.

##### Capacity and workload settings

A change to any of these settings marks the trends as stabilizing:

- `max_threads`, read as the live concurrent-inference cap. A config reload moves it, and so do the
  supervisor's concurrency and capacity commands.
- `standby_job_when_busy`, `max_power`, `queue_size` and `max_batch`.
- Each driven card's index, configured and provisioned threads, queue size, power and batch limits,
  safety permission, image feature permissions (including painting, excluding NSFW), and effective image model names
  after literal skips. Moving a model to another card or swapping models at the same count restarts
  the window. Reordering or repeating names and temporary offer narrowing leave the comparison unchanged.
- `safety_on_gpu`, `allow_img2img`, `allow_lora`, `allow_controlnet`, `allow_sdxl_controlnet` and
  `allow_post_processing`.
- `high_performance_mode`, `moderate_performance_mode` and `extra_slow_worker`.
- `alchemist`, `alchemy_allow_concurrent`, `alchemy_max_concurrency`, `alchemy_vram_headroom_mb` and the
  configured alchemy forms, in their configured order.
- `whole_card_claim_policy`, since it decides whether a low-earning model is measured with the card held for
  it. `whole_card_claim_always_models` is not in the list, so listing a model does not restart the figures.

The worker reduces these settings to one fingerprint (`WorkerConfigSummary.config_fingerprint`, built by
`capacity_workload_fingerprint`). The same fingerprint restarts the
[persisted card earning](../reference/stats.md#persisted-card-earning) window, so figures measured under one
set of settings are not read under another.

The trends are also marked as stabilizing when LoRA work is suspended or resumed without a settings change.
A background model download or a full LoRA disk suspends it. This suspension is not part of the fingerprint,
and it does not restart the earning window.

#### Layout and customization

The Overview is built from individually hideable panels. `C` opens the customize overlay (`A` hides
all, `N` shows all, `Esc` saves), and the choice persists across restarts. `H` temporarily reveals
everything you have hidden, so you can glance at a demoted panel without editing the layout again.
Nothing is lost by hiding: the per-role RAM breakdown lives on the **Live** tab, and health and overall
RAM are always in the status bar.

The layout follows the width in every density. Below about 100 columns everything stacks in one column,
and tables shed their least-important columns rather than truncating (an 80-column terminal is
first-class). At about 100 columns Health sits beside GPUs and the job pipeline. At about 165 columns
the worker, alchemy, text, and residency panels spread three-up.

### Stats

Session statistics the worker owns: submitted and faulted jobs, kudos/hr while working, GPU duty (each
card's own figure beside it on a multi-GPU worker), recoveries, slowdowns, no-work time, pipeline depth,
and alchemy totals when alchemy is on.

Choose **Earlier sessions** to read saved statistics while the worker is running or stopped.
On the worker computer, choose one recorded session and optionally a second, then **Show results**.
The difference is the first session minus the second. Only records still on disk count.
Enable JSONL export to keep future sessions. Open **Trend values** and choose **Show latest values**
to inspect the numbers behind the charts in your selected window.

#### Card earning

Under the session stats, the card earning section shows what each model earns per second of card time,
where each card's time went, and how long the worker offered one model only. The figures cover the last
day of work and survive a restart of the worker. The worker computes every figure and verdict, so the
dashboard and the logs agree. A host with more than one card shows one block per card. A worker that does
not serve image jobs shows the section only once it has figures.

At Simple, each card's block has three parts.

- **What each model earns on this card.** One line per model: a bar and a verdict in words. The best
  earner on the card fills the bar, and every other bar is its rate as a share of the best earner's. A dot
  in place of a bar is a model not measured yet. The bars are block characters (`#` on a terminal without
  them), so they read without colour.
- **Where the card's time went.** Each model's share of the card's wall clock, then the idle share, when
  no job ran on the card and no model held it. A full bar is the whole wall. An **other models** line
  appears when the section lists only the models with the most card time.
- **Time spent offering one model only.** One sentence per model for which the worker held a whole-card
  pop claim, with the claim's share of the card's wall and the model's verdict. Absent when no claim stood.

The verdicts read as follows.

| Phrase | Meaning |
|--------|---------|
| earning well | The model earns at least as much per card second as the rest of the card's work. |
| about the same as the rest | The model reads lower than the rest, but by less than the readings vary, so the two are not shown to differ. |
| below the rest | The model earns less per card second than the rest of the card's work, by more than the readings vary. |
| not measured yet (6 of 20 jobs) | The worker has counted too few of the model's jobs on the card to judge. The worker sets the number of jobs it needs. Without the count, the jobs are there but a rate does not have readings over enough time yet. |

The line under the blocks states how long the figures cover ("Measured over the last 9 hours"). The figures
restart when a [capacity or workload setting](#capacity-and-workload-settings) changes, and the line names
the settings that changed at the last restart. A restart found at startup says only that the settings
differed from the last run's. "And 3 more models with less card time" counts the models the section left
out. With nothing measured yet, the section says so and that it waits for finished jobs.

The [Insights](#insights) tab turns a below-the-rest verdict and a restart of the figures into findings, with
what an operator can do about each.

At Advanced and above, the same three parts are tables with the figures behind them.

| Column | Meaning |
|--------|---------|
| Kudos/s | The model's kudos per second of card time. |
| 95% band | The range the model's true rate lies in with 95% confidence, judged from how much the readings vary. |
| Rest kudos/s, Rest band | The same for the card's other work, over the card's time not spent on this model. |
| Jobs | The model's finished jobs counted on the card, faulted jobs included. |
| Readings | How many time slices each rate was read from, the model's then the rest's. |
| Verdict | The phrase from the table above. |

The time table adds each share's card time and the card's wall, and the claim table adds each claim's
time. [Card earning on the supervisor snapshot](../reference/stats.md#card-earning-on-the-supervisor-snapshot)
lists the fields, and [Card-time attribution](../explanation/duty-cycle.md#card-time-attribution-which-model-each-card-second-went-to)
describes which model each card second goes to.

The tables roll finalized image jobs up by model and by baseline, carrying jobs, MPxsteps
(`width x height / 1,000,000 x steps x batch`), sampling time, end-to-end time, and how many jobs ran a
batch above one. An alchemist worker also gets a per-form table: kind (graph or CLIP), forms completed,
faults, average and total pop-to-submit time, and peak VRAM.

A worker that served any workload other than image generation also gets a **By workload totals** table:
completed, faulted and kudos for each of image generation, alchemy and text generation, plus the mean
tokens per text job where the backend counted them. The headline counters above are one pair for the whole
worker and cannot say which flow earned what, nor state anything a text job is measured in, so a
scribe-only worker's single row is where its token mean appears. An image-only worker sees no such table,
because its headline figures already are the split.

**JSONL export** toggles session-scoped stats export under `.horde_worker_regen/stats/`. It is off by
default, rotates at 5 MiB per file, and warns once retained files exceed 50 MiB. Compress or downsample
them with `horde-stats` or the importable `stats_operations` helpers.

#### Startup memory measurement

Below the card earning section, the startup memory measurement section shows what the worker measured when it
started. Each GPU process uses some of the card's memory before it loads a model. The worker measures this once per
card, for a first process and for a second process, and the two figures should agree. It subtracts the figure from
the card's capacity whenever it checks what work fits, and it keeps the figure until the worker restarts. A host
without a card does not show the section.

At Simple, a line explains the measurement, then one line per card states whether the two figures agreed and which
figure the worker uses. A host with more than one card names each card.

| Line | Meaning |
|------|---------|
| The two figures agreed. The worker uses 487 MB. | A clean measurement. Nothing to do. |
| The two figures did not agree on any of the 3 tries. The worker uses 1000 MB, the middle figure of the tries. | Another program probably used or freed card memory while the worker started. The worker measured up to three times and kept the try with the middle first-process figure, or the larger of two. The [Insights](#insights) tab has a finding with what to do. |
| The worker could not compare the two figures, so the reading was not checked. The worker uses 1161 MB. | A reading needed for the comparison was not taken. This happens on a card whose driver does not report its memory use, or when the second process did not start. The first figure stands unchecked. |
| The worker uses 600 MB, set in vram_per_process_overhead_mb. | `vram_per_process_overhead_mb` is above 0. Its value replaces the measured first-process figure on every card, whatever the check said. Set it back to 0 to use the measurement. |

At Advanced and above, the section is a table with one row per card.

| Column | Meaning |
|--------|---------|
| First MB | The memory used by the first GPU process: after first less before. |
| Further MB | The memory used by each further process: after second less after first. "not measured" when the second figure was not taken. |
| Before MB, After first MB, After second MB | The card's used memory before any process, after the worker's first process and after a second process started. "not read" marks a reading the worker could not take. |
| Check | agreed, did not agree, or not checked. |
| Try used | Which try the figures come from, of how many tries read the card. A card that agreed on its first try reads "1 of 3" when another card needed more tries. |

A card whose figures did not agree also gets an **Every try** table with each try's figures and readings, and marks
the try in use. When `vram_per_process_overhead_mb` is above 0, a line under the tables states the value in use.
The startup log has the same result (see [Logs](../reference/logs.md#startup-context-cost)), and
[Startup context readings on the supervisor snapshot](../reference/stats.md#startup-context-readings-on-the-supervisor-snapshot)
lists the fields.

### Live

A **Scheduling** strip, a **Worker RAM by role** panel, then one panel per inference process.

The strip shows RAM-governor status and the latest preload-admission decision. Details density (`F6`)
adds the active pop hold or pause, the reclaim target, and the gate reason.

**Worker RAM by role** breaks the worker's resident RAM into inference, the component, VAE,
post-processing, and utilities lanes, safety, orchestrator, and download, with the machine-wide figure
in its title and everything else left as a genuine *Other (OS + apps)* remainder.

Each process panel shows its state and temperature phrase (*sampling*, *primed*, *loading*), current
model and job, a sampling progress bar, iterations per second, VRAM and RAM (current and peak), and
heartbeat freshness. The text backend's panel shows its own details instead: the loaded model, the
backend kind and port, its OS pid, its context and generation caps, its token rate, the VRAM measured at
launch, how long it has been ready, how many times it has been launched, and the model, KV and compute
buffer sizes its loader printed. A GPU-bearing process holding model components in RAM also lists them under
**Resident** (name, kind, approximate MB) with a **Retained** line for the remainder its component
cache does not account for. In pipeline-disaggregation mode the pinned sampler shows the same per-step
bar, and the VAE lane shows one during a tiled decode.

### Config

A form over `bridgeData.yaml`, grouped by operator workflow, with inline help, enforced bounds, masked
secrets, and checkboxes for the alchemy forms. Comments and keys you never touch are preserved.

#### Which settings will change?

In **Find / history**, compare the form with **Saved** on disk and **Active** on the running worker.
Some settings require a restart after editing. The worker reports only a subset of its settings.
An unavailable or unreported value means there is no active value to compare. If a temporary limit
changes how many images can run at once, see **Control** before changing the saved limit.

With environment settings (`-e`) or an attached host that cannot confirm this computer and file,
Config cannot save to disk. If the connection drops, reconnect to the same host to continue editing.
During simulation, saves affect only this terminal session's temporary settings. Sample jobs stay
the same, credentials are locked, and history and drafts are unavailable.

Save or discard unsaved edits and review any earlier draft before opening **Getting started** or
applying or restoring benchmark settings. Those benchmark actions require a confirmed real settings
file. If the file changed elsewhere, review the latest version in Config first.

#### Find and review settings

Choose **Find / history** to search labels, help, familiar terms or YAML keys across categories.
**Open field** jumps to the control. **Open Advanced** or **Open Developer** changes detail level
to reveal a hidden setting. The first entry into Developer still requires confirmation.
Use **Favorite** to keep a shortcut. Filter by favorites, edits, non-default values, settings
requiring restart, or differences from the live worker. **Use default** and **Undo edit** only
change the form. Per-card edits are made on the Per-GPU tab.

Choose **Review** to compare edits with the file. If another editor changed it, conflicts start
unchecked. **Reload and keep checked edits** brings the selected edits into the latest settings.
It leaves them unsaved. Resolve per-card or credential edits separately before merging.

**History** and **Transfer** use [the same versions and profiles](native-history.md) as the browser.
A connected real worker using a settings file also gets automatic local draft recovery. Under
**History**, choose **Recover draft**, select edits with Space and choose **Use checked edits in form**.
The file changes only when you save. Re-enter omitted edits such as credentials, paths and model lists.

The tab also offers *Reload*, *Apply preset*, *Save*, and *Save + restart*. A plain *Save*
is enough for most changes: the running worker watches `bridgeData.yaml` and hot-reloads it. Only
fields marked ⟳ need a restart.

Saving writes only the fields you changed. Values you never touched, including settings the form shows
at their default, are left exactly as they are on disk, so a no-op Save changes nothing at all. An
out-of-range value blocks the save, lists every problem at once, and jumps to the first offending
field. A value that was already invalid on disk and that you did not touch never blocks an unrelated
change. The same holds for conflicting settings: a conflict already in the saved file (LoRA on without a
Civitai token, say) is listed beside the warnings, and only a conflict your edit introduces blocks the
save.

The **Models** page also holds **Hold the card for low-earning models** (Always or Only when it pays, the
default) and **Always hold the card for these models**, at every experience level. They decide whether the
worker asks the horde only for a very large model while it holds the card when that model earns less than your
other models. At Advanced the page also holds **Seconds a low-earning model stays out after its jobs finish**
(180 by default): how long the worker waits, after such a model's jobs finish, before it asks the horde for it
again. See [Bridge Configuration](../explanation/bridge_config.md) for what each choice costs.

The tab also holds a models editor and a searchable model picker: search across name, description,
tags, and triggers, filter by baseline, by SFW/NSFW/inpainting, and by on-disk status, sort by any
column, mark models for the load or skip lists, and inspect a model's full record. Clear actions
confirm before dropping staged work.

#### The Text sub-tab

The **Text** sub-tab configures the scribe role: whether to serve text jobs, the name it registers
under, which model it loads, and how the text backend is obtained and run. Text generation happens in
a separate program, so nothing here spawns an inference process; the worker downloads, starts and
supervises that program for you unless you turn **Worker runs the backend** off and point the worker
at one you run yourself.

**Text model** has a *Choose...* button beside it that opens the text model catalogue: one row per
model with its quantisation, file size, measured VRAM footprint, the context that footprint was
measured at, and whether the file is already in your text models folder. Models without download files
appear below a divider and cannot be selected. Selecting a model fills the field. You can also enter a
local model file path, which is read directly without copying the file.

A model nobody has measured shows no footprint. That is "unknown", not "free": the picker will not
guess what a model costs on your card.

The remaining fields are tiered. The backend's port, program, compute path, GPU layers, device index
and thread count are advanced; the two text timeouts are on the Developer tier with the worker's other
fuses. Fields that only apply in one backend mode say so in their help text.

#### Deciding whether to turn the model pool on

The **Model pool** sub-tab controls a trade-off worth deciding on purpose. Left off (the default), the
worker advertises its normal eligible model set. Turned on, it commits to a small set of logical seats
and shapes its pops toward them. That can cut swap time when model churn is the bottleneck, at the cost
of serving a narrower mix. Demand still decides which jobs arrive, so the gain is not guaranteed.

Turn it on when the worker either sits idle waiting for rare-model demand or records model-swap churn.
The Insights tab reads the measured swap counter rather than inferring churn from model variety.

**Demand-following pool preset (50 GB admission)** is the one-switch aggressive version; the individual
knobs give tighter control. The form shows the effective values inherited from the switch. Editing one
makes it an explicit override, while saving the switch alone leaves them inherited.

- `seats` at or below your inference-process count gives every seat the possibility of a resident home
  process.
- The demand `ranker` fills the seats you do not pin.
- The rotation and dwell windows decide how fast the seat set re-contests.
- Pins are a validated `{name, affinity}` YAML list, edited in the same tab. Affinity biases seating
  and rotation. A pin excluded by your load or skip rules is refused.

Verify the result on the Insights **Model pool** panel: a recent resident match proves that pop avoided
a cold load, while rising empty pops mean the horde has little demand for that model on this card. To
undo, switch the pool off. The worker returns to advertising its normal eligible set on the next
config reload.

### Insights

Live findings drawn from what this worker measured: low GPU duty cycle, VRAM pressure, fault rate,
idle time, configuration mismatches, and model-pool guidance, plus a recent-activity rollup. Each finding
is the same card the Diagnostics tab uses: a badge saying what to do with it, a one-line headline, a
"Do this" line, and a collapsed "Details" section. The catalogue in
[Findings](../reference/log_findings.md#live-dashboard) lists them. When nothing is worth saying the
panel shows that the worker looks healthy. The earning findings come from the [Card earning](#card-earning)
figures: a model that earns below the rest of its card while the worker asked the horde only for it, a model
that earns below the rest without such a claim, and a note that the figures started
again after a settings change. Under the default **Hold the card for low-earning models** the first appears only
when a setting kept the hold for that model: the policy is Always, or the model is listed, pinned to a pool seat
or fits the card only at a reduced size. Its "Do this" line says how to stop the hold. A card's details update in place when only its figures move, so an open
"Details" section stays open. A card whose [startup memory figures](#startup-memory-measurement) did not agree on
any try gets a finding that lists each try. It recommends a restart of the worker while no other program is using the card,
or setting `vram_per_process_overhead_mb` to a figure you know.

The **Model pool** panel is always present. With the pool off it reads `Model pool: off` and notes the
throughput-versus-variety trade, and a finding appears only after measured `model_swap` churn.
With the pool on it lists each seat, its measured readiness (`resident`, `cold`, or `empty`), dwell,
last pop-match age and whether that match was resident, empty pops, rescue countdown, the most recent
routed lane, the demand-snapshot age, and the benched models. It flags stale demand and seats that keep
taking empty pops.

### Benchmark

A plan-first flow: **Preview plan** shows what each level needs and what will run on this machine (no
GPU required), **Run benchmark** measures it, and **Apply suggested config** writes the recommendation.

Model tiers are individual toggles, with sd15 and sdxl on by default and flux and qwen opt-in. Advanced
options are collapsed with inline explanations, and each capability is separately selectable: queue
depth, thread count, and batch size; hires-fix, post-processing, controlnet, and QR-code; and the
alchemy CLIP, graph, and concurrent lanes. Measure exactly the features you run.

The suggested config shows per-setting provenance (proven, untested, failed, or capped), and
**History** browses and compares past runs. For the command-line equivalent, see
[`horde-benchmark`](../reference/cli.md#horde-benchmark).

## The status bar

A one-line status bar sits above the tabs and stays visible everywhere. It leads with the worker's
lifecycle phase as a coloured badge and a health summary (the worst outstanding check, or an `N/N ok`
tally), then the live vitals: the job pipeline (`q▸inf▸post▸saf▸sub` when post-processing is enabled),
GPU duty, system RAM, kudos/hr, jobs done and faulted, and the worker name. Jobs done and faulted are the
whole worker's, across image, alchemy and text. On a narrow terminal the lowest-priority segments drop from
the right rather than wrap, so the phase and health are never pushed off the line.

Each enabled role registers as its own separately-named worker on the horde, so the worker name is the
first enabled role's name with `+1` (or `+2`) after it when there is more than one; the Overview's and
Simple's identity lines and the browser page spell all of them out, joined with "and". A role you switched
off is never named, whatever name its field still holds.

## Keyboard shortcuts

The bar at the bottom shows as many shortcuts as the terminal is wide enough to hold. The full list is
always two keys away: `?` for help, or `Ctrl+P` for the command palette, which lists every tab and
shortcut by name with its key beside it. Both stay visible at 80 columns.

If your terminal intercepts a shortcut, open `Ctrl+P` and search for its action instead.
For example, use **Refresh readings now** on a frozen tab or **Support bundle** from any tab.
Changing the level or view mode keeps the same frozen readings on screen.

| Key | Action |
|-----|--------|
| `F3` | Start or stop the worker without quitting |
| `F2` | Pause or resume requests locally. Already accepted work finishes. |
| `?` | Scroll through shortcuts and answers to common questions. Press Escape to close. |
| `Ctrl+B` | Create a redacted support bundle on this computer. Review it before sharing. |
| `Ctrl+P` | Command palette: jump to any tab, run any shortcut, or change level |
| `F6` | Cycle dashboard density: normal, details, thin |
| `C` | Open the customize-layout overlay for the Overview panels |
| `H` | Reveal all hidden Overview panels (press again to re-hide) |
| `J` | Collapse or show finished rows in the Work ledger |
| `F7` | Pause or resume model downloads |
| `F8` | Freeze or resume the readings on Live, Stats, GPUs, Insights or Logs |
| `Shift+F8` | Refresh the readings once, even while frozen |
| `F9` | Resume updates and cycle this tab's interval through 3, 10, 30, 60 seconds and live |
| `F11` | Restart the worker process |
| `M` | Toggle horde-side maintenance; with more than one role on, choose which worker (or all) |
| `T` | Cycle the Overview trend window: 5m, 15m, 30m, 60m, 120m, All |
| `R` | Reset the Overview trend buffers (view-only; session totals keep running) |
| `Ctrl+Q` / `Ctrl+C` | Stop the worker and quit |

## Keep the worker running when you close the dashboard

Browser mode splits the dashboard from the worker: a persistent **host** process owns the worker, and
each browser tab is a viewer attached to it over a loopback socket. That is why a closed tab does not
stop the worker, and it is also why "is it still running?" is a fair question.

| You close | In this mode | The worker |
|-----------|--------------|------------|
| The browser tab | browser (default) | Keeps running on the host. Reopen to reconnect. |
| The Windows shortcut's setup progress window | browser | Setup continues in the background. |
| The launcher window, cleanly | browser (default) | Stops. The launcher tells the host to drain and exit. |
| The launcher window, hard-killed | browser (default) | Keeps running, now orphaned. Use the tray icon or `--stop`. |
| The terminal, or `Ctrl+C` | `--terminal` / `--headless` | Stops. |

### Reattach to a running worker

- **Browser:** run `horde-worker` again. It finds the running host and opens a fresh tab attached to
  it, rather than starting a second worker.
- **Terminal:** `horde-worker --terminal --attach` attaches an in-terminal dashboard to the running
  host, defaulting to `127.0.0.1:7717`. Pass `--attach HOST:PORT` for another. Closing it detaches
  without stopping the worker.
- **No UI at all:**

  ```bash
  horde-worker-web --status   # is a worker host running here, and is its worker working?
  horde-worker-web --stop     # drain in-flight jobs and exit cleanly
  ```

  `--status` exits non-zero when nothing is running, so scripts can branch on it.

### The tray icon (Windows)

The Windows installer shortcut opens a local dashboard without a terminal. Right-click the worker
icon beside the clock to see the worker status. Windows may put the icon under **Show hidden icons**.
The menu offers these actions when they apply:

- **Open dashboard**: reopen the browser dashboard attached to this worker, reusing a running web
  server if there is one.
- **Pause for 1 hour** finishes accepted requests and takes a timed break. **Resume** ends the pause.
- **Stop worker** finishes accepted requests and releases worker resources. The host stays available.
  **Start worker** becomes available after the worker has run at least once on this host.
- **Stop worker & exit**: drain in-flight jobs, then stop the worker and host cleanly. A still-running
  launcher notices the host going away and closes its own dashboard sessions. Your browser and its
  other tabs are left alone.

The icon is the simplest way to find and stop an orphaned worker after a hard-closed launcher window.
`horde-worker-web --stop` does the same from a terminal. Linux and macOS have no tray icon yet; use
`--status` and `--stop`.

## Serve the dashboard to another machine

The default mode binds `127.0.0.1:8000`, so only this machine can reach it. To reach the dashboard from
elsewhere, bind an address other than loopback:

```bash
./horde-worker.sh --host 0.0.0.0 --port 8000
```

Run this on the machine the worker runs on: it serves that machine's worker.

The address and port come from the first of these that is set:

| Source | Example |
|--------|---------|
| The launcher flags | `--host 0.0.0.0 --port 8080` |
| Environment variables | `HORDE_WORKER_WEB_HOST=0.0.0.0`, `HORDE_WORKER_WEB_PORT=8080` |
| `bridgeData.yaml` | `dashboard_web_host: 0.0.0.0`, `dashboard_web_port: 8080` |

The `bridgeData.yaml` keys are on the Config tab's **Dashboard** page at the Advanced level or above,
so the binding survives between launches without a flag. The dashboard launcher reads them, not the
worker, and they take effect the next time you start the dashboard. To go back to loopback, clear them
and launch without `--host`.

### What a network-bound dashboard exposes

**The standard HTTP listener does not use authentication or encryption.** Anyone who can reach the port can start and stop your
worker, change every setting, and read your logs. Bind the network only on a network you trust, and
never expose the port to the internet.

Both dashboards are served on a network bind: the terminal dashboard at `/` and the browser dashboard
at `/native`. They do not show a saved API key or token. The browser dashboard's Settings page and guided
setup still accept a new one, and so does the terminal dashboard's Getting started page, and a key
typed into either travels over HTTP in plain text. The terminal dashboard's Config tab withholds the
credential fields altogether. Logs can contain other sensitive details.

The launcher prints this same summary whenever it binds a non-loopback address, so the exposure is
never silent.

### Activity and the compact view

**Activity**, at `/native?view=overview`, starts with current requests and recent events.
Choose **Show technical details** for maintenance state, pipeline depth, session job and
kudos totals, GPU duty, active models, recent horde messages, each active job's stage and progress,
and each process's liveness, model, VRAM and heartbeat. Alchemy totals appear when alchemy is enabled.
Its **At a glance** sentence leads with whatever best explains what the worker is doing now. A scribe
worker adds a **Text generation** section (backend readiness, model, in flight, completed and faulted,
token rate). Its generations appear in **Active work** with the unit they are counted in, and the
text backend's row shows how many requests are being generated and how many are waiting.

The browser remembers your choice of detail level.
Start, stop and pause are available in either view. Use Home or Schedule for a timed break. **Pause** stops this worker taking new
work and applies only on this computer. **Maintenance** changes the worker's advertised state on the
horde. They are independent. Each enabled role is a separate worker on the horde, so with more than
one role on there is one maintenance button per worker plus an all-workers pair, and the Session card
lists the held workers when only some are held.

**Compact view** keeps the controls, four headline metrics, the pipeline, active jobs and all process
states together on one screen. On a phone the metrics form a 2×2 grid, the pipeline stays on one row,
and jobs and processes use compact cards that become a two-column matrix as the inventory grows. The
choice is remembered in that browser, and `/native?view=glance` opens it directly, which suits a
home-screen shortcut. **Full view** returns to your previous detail setting.

Refreshing or closing the page does not restart the worker or reset session statistics. On an
ordinary network bind its controls are unauthenticated, and the terminal dashboard is still at `/`
on the same port. The trusted-network rule above applies to both.

### On a phone

Bind the network as above, then open `http://<worker-machine>:<dashboard-port>` on the device (port
8000 unless you configured another). The [browser dashboard](#the-browser-dashboard) at `/native` is built for a phone screen, and its
[compact view](#activity-and-the-compact-view) fits live work on one screen. The terminal dashboard
also adapts to a phone, as described below.

Three things adapt on their own:

- **Text size.** The page sizes the terminal's text to give the dashboard enough columns to lay itself
  out, targeting about 52 columns and never shrinking below 12px. Append `?fontsize=N` to override it:
  `?fontsize=14` for larger text and fewer columns, `?fontsize=8` only if you would rather have columns
  than readability.
- **Typing.** The dashboard is painted into a terminal canvas, so the browser cannot tell a tab from a
  text field. Touch keyboard input is therefore off by default, and tapping around does not summon the
  software keyboard. Tap the keyboard button in the bottom dock when you mean to type into the selected
  field, and again to return to navigation-only taps.
- **Layout.** Below the 80-column terminal floor, cards lose their side padding and borders, action
  bars become two-column touch grids, form rows stack, buttons and tabs gain taller touch targets, tab
  labels shorten, dialogs clamp to the viewport, Logs wrap, and tables shed down to the columns that
  identify a row. The terminal follows the browser's visual viewport, so the bottom stays reachable as
  the address bar moves and while the keyboard is open.

Gestures and the dock:

- Swipe vertically anywhere in the terminal to scroll; you do not need to catch the narrow scrollbar.
- Swipe sideways over the main or Config tab strip to move to the adjacent tab. The gesture locks to
  its dominant axis after a short movement, so a mostly vertical drag still scrolls. Two-finger pinch
  zoom stays available.
- The 52-pixel dock below the terminal holds three controls: `☰` opens the command palette, the
  up/down triangle hides or restores the tab strip without changing page, and the keyboard button
  enables typing.

Two rough edges worth knowing:

- Benchmark **History** scrolls sideways rather than shedding columns.
- Modifier shortcuts, including `Ctrl+P`, stay awkward with a software keyboard.

## Command-line options

These are options for the `horde-worker` program. The wrapper-script flags above (`--terminal`,
`--host`) are handled before it runs.

| Flag | Meaning |
|------|---------|
| `--process-mode {real,fake}` | `real` runs the GPU worker (default); `fake` runs a synthetic worker. |
| `-e`, `--load-config-from-env-vars` | Configure the worker from `AIWORKER_*` env vars instead of `bridgeData.yaml`. |
| `-n`, `--worker-name NAME` | Override the worker name. |
| `--amd`, `--amd-gpu` | Enable AMD GPU optimisations. |
| `--config PATH` | The `bridgeData.yaml` the config editor reads and writes (default `bridgeData.yaml`). |
| `--no-auto-restart` | Do not relaunch the worker if it crashes. |
| `--attach [HOST:PORT]` | Attach to a running worker host instead of owning the worker, so the worker survives this session closing. Defaults to `127.0.0.1:7717`. |
| `--remote-exposed` | Treat this session as reachable from other machines, withholding the credential fields from the config editor. The web launcher sets it for you when it binds a non-loopback address. |
| `--directml N` | Select a DirectML device index. DirectML has no working backend at present (see [Run on AMD ROCm](run-on-amd-rocm.md)). |

When it owns the worker, the dashboard relaunches it after a crash, bounded by a restart budget that
`--no-auto-restart` disables, and stops it cleanly on exit.

Stop, Restart, Save + restart, and dashboard exit are non-blocking: the UI stays responsive while
accepted work drains. Restart stays labelled **Restarting** and launches the replacement only after the
previous worker's PID has exited, so two worker trees never overlap on the GPU. Pressing quit again
during a graceful exit escalates to an immediate process-tree kill.

## How it works

When the dashboard owns the worker, it spawns the worker as a child process and talks to it over a
duplex pipe, with no on-disk state file. The worker pushes compact state snapshots and accepts control
commands. Publishing never blocks the worker's control loop, so a slow or closed UI cannot stall job
processing.

In browser mode a separate host process owns the worker and the served dashboard attaches to it over a
socket. Uptime, cumulative totals, and the trend-history backfill therefore continue across browser
sessions; only a real worker restart begins a new session.

See also: [Frontend and durable state](../explanation/frontend_and_state.md) for the supervisor
channel, served and attached modes, and persisted state; [Architecture](../explanation/architecture.md);
and [IPC and messaging](../explanation/ipc_and_messaging.md).
