# Compare, restore or transfer worker settings

Open **Settings history** under **Advanced tools** in the [browser dashboard](use-the-dashboard.md#the-browser-dashboard), or use
**Earlier settings** on the Settings page. This requires a connected worker host
with a file-backed config. Practice mode does not keep version history.

## Save a comparison point

The browser dashboard records the settings before and after each successful guided setup or settings
change. It keeps the newest 20 versions in `.horde_worker_regen/settings-history.json` beside
`bridgeData.yaml`. Identical consecutive profiles share a single entry.

Choose **Save a version** to capture settings you edited in the terminal dashboard or directly in the file.
Save any pending form edits first. The history page reads the saved file, and does not include
unsaved drafts. A problem with the history file does not undo a successful configuration save.

## Restore selected settings

1. Choose a saved version by date and number of differences. Versions matching the current
   settings are marked with zero differences.
2. Choose **Compare with current**. Review the current and proposed values and when they take
   effect. Settings with the same values are omitted.
3. Select the settings you want. To restore Developer settings, acknowledge the warning.
4. Choose **Check changes**. The dashboard applies the same checks as the editor. This
   step does not write any changes.
5. Choose **Apply checked changes**. If the page reports a required restart, open **Controls**
   and restart the worker when ready.

If another editor changed the file, reload the page and compare again. Changes you did not
select, YAML comments and unrecognized settings remain in place. Restoring a value that once
came from a default writes that value explicitly if it differs from the current setting.

## Transfer settings between workers

Choose **Download profile** on the source worker. On the destination worker, choose **Import
profile** and open that JSON file. Check the proposed differences, then follow steps 3–5 above.
Review memory and concurrency limits for the destination computer before applying changes.

Profiles include switches, numeric limits and fixed-choice fields. Credentials, worker names,
model lists, directory paths, URLs, free text, custom YAML and per-card overrides are excluded.
The dashboard also omits listener ports, backend ownership, the dedicated text card, purge and
dry-run switches and the unsafe-IP setting. Use the destination's setup and settings pages
to configure its identity, models and hardware. Keep a separate protected copy of
`bridgeData.yaml` if you need a complete backup.

Only import profiles from a trusted source. The dashboard accepts its versioned JSON format
and rejects profiles containing unsupported fields or invalid values. Importing a profile opens
a comparison and leaves your settings untouched until you apply the changes.
