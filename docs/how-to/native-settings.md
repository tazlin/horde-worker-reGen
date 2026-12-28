# Edit settings in the browser dashboard

Open **Settings** in the browser. On the first visit you see **Essentials**. Choose a
category in the sidebar or use **Category** on a narrow screen. The browser remembers
your category, detail level, favorites and whether to show configuration keys. These
preferences leave the terminal dashboard unchanged.

The list of text model suggestions loads when you focus the text model field. You can
type a name directly if the catalogue is unavailable.

## Find a setting

Search by name, purpose, a familiar term such as “concurrency”, or the key from
`bridgeData.yaml`. Nested names such as `model_pool.seats` work even with configuration
keys hidden. Search spans categories. If a result is hidden at your current level,
choose **Advanced** or **Developer**. The first switch to Developer asks for confirmation
because those settings change recovery and memory limits.

A direct link can open a category, for example
[`/native/settings?category=Models`](http://127.0.0.1:8000/native/settings?category=Models),
or focus a specific control, for example
[`/native/settings?key=max_threads`](http://127.0.0.1:8000/native/settings?key=max_threads).
Both examples use the default local address. A direct link can raise the detail level
needed for the setting. Developer controls still require confirmation.

Use the star beside a setting to add it to **Favorites**. The **Show** menu searches
across categories within your current detail level.

| Filter | What appears |
| --- | --- |
| Favorites | Your starred settings |
| Non-default | Values in the form that differ from the field defaults |
| Restart on change | Fields whose changes need a worker restart |
| Differs from live | Saved values that differ from the running worker's reported values |

## Compare and change values

Turn on **Show defaults** beside the category heading to see the default beneath each
control whose value differs from it. The **Non-default** filter also shows these comparisons.
Choose **Use default** to put that value in the draft. **Undo** puts the saved value back.

**Show changes** shows the value loaded from disk beneath each edit. The dashboard refreshes
worker readings while you type and leaves your draft in place.

| Label | Meaning |
| --- | --- |
| Active | The running worker reports the same value as the saved setting. |
| Unsaved | You changed the form. Review and save to write the change. |
| Restart on change | Changing this setting requires a restart. This label alone does not mean a restart is pending. |
| Saved · restart pending | The dashboard recorded a change that needs a restart for this session. |
| Temporary limit | The live image limit differs from the limit the loaded configuration would apply. Check **Schedule** or terminal **Control**. |
| Saved · differs from worker | **Worker is using** shows the reported value. Check for pending changes before restarting. |
| No live reading | The worker is unavailable or does not report this setting. This also applies to private credentials. |

**Reload from disk** reads the file again when there are no pending edits.

Credentials show only whether a value is configured. Leave a credential blank to keep
its existing value, or enter a replacement. Simulation mode disables credential fields.

**Depends on** takes you to a prerequisite, such as the Civitai token for LoRA.
The dashboard checks edits after a short pause. Choose a validation message to jump
to the setting. Review repeats these checks against the saved file. Existing conflicts
appear as warnings so unrelated changes can still be made.

## Review, save or recover

**Show changes** gathers unsaved edits from every category. **Review changes** lists
what will be written and which settings require a restart. **Save changes**
writes the file. A running worker normally reloads supported changes automatically.
When available, **Save and reload** requests an immediate reload. **Save and restart**
requests a restart for settings that need one. If the request fails after saving, the
file is already updated. Check **Controls** before retrying.

If another editor changes the file, choose **Compare edits**. The comparison shows
the latest saved value and your edit side by side. Conflicting edits start unchecked.
Choose what to keep, re-enter credentials if needed, then review and save.

With browser storage enabled the same tab can offer to recover edits after a refresh.
This draft holds public worker names, numbers, switches and fixed choices. Credentials,
file paths, arbitrary text, model lists and YAML are excluded. Re-enter excluded fields
after recovery. Escape and **Review later** keep the earlier draft. Use **Review draft**
to return to it. While it is pending, the tab preserves that draft and cannot also recover
new edits. Choose **Discard draft** to remove it. Closing the tab can remove it too.
For earlier saved configurations, choose **Earlier settings** on a real worker.
