# Getting started

This guide takes you from nothing to a running worker that is earning kudos. It assumes no command-line
experience and makes the setup choices for you. Set aside about an hour, most of which is the computer
downloading things while you do something else.

## What you need

- A supported machine. The short version: an **NVIDIA GPU** on **Windows** or **Linux**, or an AMD GPU
  on Linux. If you are not sure, check the support table on the
  [README](https://github.com/Haidra-Org/horde-worker-reGen#readme) first.
- A free **AI Horde API key**. Get one at [aihorde.net/register](https://aihorde.net/register) and keep
  it somewhere handy. Treat it like a password.
- Some free disk space. The program itself needs around 10 to 15 GB, and the AI models you choose are
  extra (a useful set is tens of GB). An SSD is strongly preferred.

You do **not** need to install Python first: the installer brings its own. It does need `git`; it uses one
you already have, fetches a small portable copy on Windows if you have none, and on Linux/macOS asks you to
install it first (one line: `sudo apt install git`, `sudo dnf install git`, or `brew install git`). Before
it downloads anything it shows a notice of what it will install and from where, and asks you to confirm.

## Step 1: Install

**Windows:** download
**[HordeWorker-Setup.exe](https://github.com/tazlin/horde-worker-reGen/releases/latest/download/HordeWorker-Setup.exe)**,
double-click it, and click through the wizard. It shows what it will install (and the third-party
licenses) and asks you to accept. A **Start Menu** shortcut is created by default (untick it if you would
rather not); the **desktop** shortcut is offered unticked. If Windows shows "Windows protected your PC",
click **More info**, then **Run anyway**; the installer simply is not code-signed yet.

**Linux:** paste this into a terminal and press Enter:

```bash
curl -LsSf https://raw.githubusercontent.com/tazlin/horde-worker-reGen/main/install.sh | HORDE_WORKER_REPO=tazlin/horde-worker-reGen sh
```

It prints what it will install and asks you to confirm (answer `y`). If you run it somewhere with no
terminal to answer (a script or pipe with no console), re-run it as
`curl -LsSf .../install.sh | HORDE_WORKER_REPO=tazlin/horde-worker-reGen HORDE_WORKER_ASSUME_YES=1 sh` to accept up front.

Other ways to install (a scripted PowerShell command, a manual clone) are in the
[install guide](../how-to/install.md), but the two above are the easiest.

## Step 2: Let it set itself up

The first run builds its environment: it downloads Python and PyTorch, which takes a few minutes. When
that finishes it opens a **dashboard in your web browser**. This is where you will control the worker.

If a window asks about your network or firewall, allowing local access is enough; the dashboard runs on
your own machine.

## Step 3: Work through Getting started

A new install opens the browser dashboard, which starts with guided setup. Choose how to help, check
what each choice downloads, then paste your key and give each kind of work a public name. Choose
**Review**, then **Save and start contributing**, and follow the downloads on **Home**.
[The browser dashboard guide](../how-to/use-the-dashboard.md#the-browser-dashboard) covers every
step.

The steps below describe the terminal dashboard, which an older install opens and which you can
[switch to](../how-to/use-the-dashboard.md#two-dashboards-one-worker) at any time.

The dashboard greets you with the **Getting started** page. It explains what the horde is and what a
worker needs, and asks for:

1. **What this computer will offer.** Three presets are shown: Essentials (one model, smallest
   download), Recommended (the models your card can hold, and optional LoRA work with a Civitai token), and Showcase (SDXL models and
   ControlNet requests as well). Each says what it will download and how much room you have; a preset
   that will not fit says so and cannot be chosen. Recommended is a good first answer, and you can come
   back and change it.
2. **A worker name.** This is how your contribution shows up on the horde, so pick something
   recognisable. If the name is already taken you will be told, just choose another.
3. **Your API key.** Paste the key from registration. This is what makes the kudos you earn land on
   your account.
4. **Whether to accept adult requests.** Leave it off if you would rather only be asked for
   safe-for-work images.

Choose **Save and close**, then press `F3` (or **Start contributing**) to begin.

## Step 4: Wait for the models to download

After you start, the worker downloads the models you picked. The dashboard switches to the
**Downloads** tab so you can watch the progress bars. On a first run this can take 30 to 60 minutes
depending on what you chose and how fast your connection is.

You do not have to watch. The worker begins serving each model the moment it finishes downloading, so it
starts earning before everything is done. Just leave the window open.

## Step 5: Watch it work

Switch to the **Overview** tab. Once a model is ready and a request comes in, you will see jobs being
submitted and your **kudos per hour** tick up. That is it: you are contributing to the AI Horde.

New workers earn at a reduced rate for about a week (some kudos are held in escrow) until the horde
trusts them, so do not worry if early numbers look modest.

## Keeping it running

- The window you launched from **is** the worker. Closing it (or pressing `Ctrl+C` in it) stops the
  worker. Closing just the browser tab is fine; the worker keeps running and you can reopen the
  dashboard to reconnect.
- To start it again later: on Windows, use the **AI Horde Worker** Start Menu shortcut, otherwise
  run `horde-worker.cmd` in the install folder; on Linux, run `./horde-worker.sh` in the install folder.
  The slow one-time setup only happens once, so reopening is quick, and your settings are remembered.
- If you open the install folder and the many scripts there look daunting, double-click **`_Start_Here.html`**.
  It opens in your browser and explains the one thing to run, where your settings live, and what every other
  file is for.

## Where to go next

- [Configure the worker for your GPU](../how-to/configure-for-your-gpu.md): squeeze out more performance.
- [Use the dashboard](../how-to/use-the-dashboard.md): a tour of every tab and shortcut.
- [Update the worker](../how-to/update-the-worker.md): stay current.
- [Troubleshooting](../how-to/troubleshoot.md): if something looks wrong.
- Questions? Join [#local-workers on Discord](https://discord.com/channels/781145214752129095/1076124012305993768).
