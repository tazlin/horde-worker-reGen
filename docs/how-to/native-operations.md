# Use the browser dashboard's advanced tools

The [browser dashboard](use-the-dashboard.md#the-browser-dashboard) keeps its everyday pages in view
and its deeper ones under **Advanced tools** in the side panel. On a narrow screen, **More** opens
that panel. This page covers the advanced tools, along with Controls and Downloads.

Statistics, Graphics cards and Processes work from the worker's live readings and open for any
worker. Insights, Logs, Diagnostics, Benchmark and Settings history read files beside the worker, so
they open only when the dashboard runs from the worker's folder on the worker's computer. See
[which pages open where](use-the-dashboard.md#which-pages-open-where).

## Check what the worker is doing

**Home** shows whether the worker is starting, serving, waiting or paused, and links to the page that
helps when something needs attention. The status card lists downloads and requests in progress.
**Your contributions** breaks this session's work down by kind.

Home and the terminal's **Simple** view explain why a worker might be quiet.

- **Waiting for requests** is normal. If AI Horde found no matching image requests on its last
  check, leave the worker running. **No recent check for work** means the worker has not asked
  recently. Open **Insights** to look for a cause.
- **Waiting for memory** means the worker is holding off on asking for images. It checks again
  automatically. Closing unused applications can help.
- Large downloads can take time. Open **Downloads** to resume a paused transfer or inspect an error.
- For a manual pause, choose **Resume** or press **F2** in the terminal. If a rule paused the
  worker, check all the reasons shown. A break can end while quiet hours are still in effect.
  Resuming locally does not clear an automatic cooldown or an AI Horde maintenance hold.
- While reconnecting or cooling down, the worker retries on its own. If failures repeat, check
  **Diagnostics**.

When you send a command from Home or Activity, the dashboard waits for confirmation.
If the worker reports a stable state for which the command is still unconfirmed after
20 seconds, the controls become available again. Read the latest status before trying
again. A delayed command can still take effect. The dashboard never retries it for you.
During a disconnect or an ongoing start, restart or shutdown, wait for the next update.

For a closer look, open one of these tools.

- **Statistics** shows completed requests and kudos by kind of work, model, model family and
  processing task. Choose a time window to chart requests, kudos and graphics card use. Each chart
  splits the window into 48 equal slices, and **The numbers** lists their values. The kudos rate
  counts only time spent working, so a long idle stretch does not lower it. The earnings table
  compares each model with the other work served by that card. **Keep statistics on disk** starts the
  worker's [JSONL export](../reference/stats.md).
- **Graphics cards** shows each card's memory, its activity, its request slots when the worker counts
  them per card, and the memory measurement taken at startup. A card without a reading has not
  reported yet.
- **Processes** shows installed and available system memory, the worker's memory by role, and each
  worker process with what it is doing.
- **Insights** lists suggestions drawn from the worker's latest readings. Expand **The evidence** to
  see the readings behind a suggestion. The model pool section lists the models loaded now and the ones
  waiting to come back.

A page marked **Keep up to date** fetches new readings every three seconds while it is visible.
Choose a slower interval to refresh less often. The browser remembers the choice for each page.
Updates wait while a control in the readings has focus, a section there is expanded, or text is
selected. **Refresh** reloads the page.

## Compare sessions

Choose **Statistics**, then **Earlier sessions**, or **Compare sessions** on Home. The
page reads the statistics kept on disk when you ask, including rotated files. If the list is
empty, turn on **Keep statistics on disk** to record future ones.

Select one session, and optionally a second to compare. The difference is the first minus the second.
Only records still on disk count. Completed requests leave out failures. Graphics card figures come
from samples, and a missing measurement is a dash. Compare sessions of similar length and similar
work, because demand and the models offered both change the result. See
[Statistics](../reference/stats.md).

## Run the worker and its downloads

Use [Schedule](use-the-dashboard.md#schedule-a-break-or-limit-image-jobs) for timed breaks, recurring
quiet hours and temporary image limits. Ending a break keeps quiet hours in place. **Resume** skips
the current quiet period and ends the timer. The terminal dashboard offers these actions on **Control**.

**Controls** has the same **Start contributing**, **Pause** and **Stop worker** as Home, and adds:

- **Restart**, which also applies settings marked **Restart on change**.
- **Start by itself**, which starts the worker automatically each time you launch it.
- **Re-read settings now**, which applies saved settings that do not need a restart.
- **Only download models** and **Take requests again**, which hold and release requests while models
  download.
- **Maintenance mode on the horde**, for every worker name at once. Pause is separate and
  applies only on this computer.

**Downloads** shows the files being fetched, the ones waiting, any that failed, and the models
already here. Pause or resume downloads there. **Speed limit and download order** caps the speed in
KB/s, where zero removes the cap, and sets the order. Editing those controls stops automatic
updates so your input is not replaced.

To fetch models before they are first requested, open **Download models before they are requested**
on a running worker. Choose **Find models I offer but do not have**, tick the ones you want, and
confirm. The worker holds new requests while it downloads. Choose **Take requests again** in Controls
to release the hold. See [Model downloads](../explanation/model_downloads.md).

## Find out what went wrong

**Diagnostics** runs the same detectors as `horde-log diagnose` and lists each problem with what to
do about it. **Every session** includes older runs, which can take a while on large logs. See the
[findings catalogue](../reference/log_findings.md).

**Logs** lists the worker's log files and their rotations. Choose a file, a level and optional text
to search for. It shows the newest 400 matching lines from the last 256 KiB. Configured secrets are
removed, but a log can still contain personal details, so read a line before you share it.

To hand logs to someone else, use **Make a support bundle** on **Help** instead. It is the
[redacted bundle](../reference/cli.md#horde-log) that `horde-log` builds, offered as a download.

## Measure the computer

1. In **Benchmark**, tick the model families to measure. Open **Choose individual checks** to leave
   out single checks, add a download check, find separate limits per card, or set a time limit.
   Leave **Run the suggested settings together before offering them** ticked. Choose **Preview the
   plan** and read which checks will run and what they need to download.
2. Stop the worker and wait for its requests to finish. Leave it stopped in every dashboard, and do
   not start a second benchmark while the first is using the graphics card.
3. Choose **Run the benchmark**. Leave the worker application open. The benchmark belongs to the web
   server, so you can close the tab and come back. **Cancel the benchmark** ends it.
4. Read the result. **Save these settings** applies the settings that passed, while the worker is
   still stopped. **Go back to the last settings that worked** restores the limits saved by an
   earlier benchmark. If the configuration changed since the page opened, refresh and try again.
5. Start the worker when you are ready. Choose an earlier benchmark to read its report beside the
   one before it, or use **Compare** to pick another pair.

The browser dashboard cannot force a benchmark past its checks. See also the
[terminal dashboard's benchmark guide](use-the-dashboard.md#benchmark).
