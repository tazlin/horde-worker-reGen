"""Bounded local history and portable profiles for a safe subset of dashboard settings."""

from __future__ import annotations

import json
import re
import secrets
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from filelock import FileLock
from loguru import logger

from horde_worker_regen.app_state import APP_STATE_DIR_NAME, _atomic_write_text
from horde_worker_regen.dashboard import configuration
from horde_worker_regen.tui import config_form as form
from horde_worker_regen.tui.config_form import ConfigField, FieldKind

PROFILE_FORMAT = "horde-worker-settings-v1"
HISTORY_LIMIT = 20

# Only portable, constrained settings. In particular, a path, URL, YAML block, name or other
# free-form value can contain credentials even when its field is not itself marked secret.
_KINDS = {FieldKind.INT, FieldKind.FLOAT, FieldKind.BOOL, FieldKind.SELECT, FieldKind.SELECT_MULTI}
_LOCAL_ONLY = {
    "dashboard_web_port",
    "text_backend_port",
    "text_backend_managed",
    "text_gpu_device_index",
    "purge_loras_on_download",
    "allow_unsafe_ip",
    "dry_run_skip_inference",
    "dry_run_skip_safety",
    "dry_run_skip_api",
}


def _fields() -> dict[str, ConfigField]:
    return {
        key: field
        for key, field in configuration.editable_fields().items()
        if not field.secret and field.kind in _KINDS and key not in _LOCAL_ONLY
    }


def _value(field: ConfigField, raw: object) -> object:
    if field.kind == FieldKind.BOOL:
        valid = isinstance(raw, bool)
    elif field.kind in (FieldKind.INT, FieldKind.FLOAT):
        valid = (field.optional and raw is None) or (isinstance(raw, int | float) and not isinstance(raw, bool))
    elif field.kind == FieldKind.SELECT:
        valid = isinstance(raw, str) and raw in field.choices
    else:
        valid = (
            isinstance(raw, list)
            and all(isinstance(item, str) and item in field.choices for item in raw)
            and len(set(raw)) == len(raw)
        )
    if not valid:
        raise ValueError(f"Unsupported value for {field.label}.")
    return form.coerce_value(field, raw)


def _snapshot(data: Mapping[str, Any]) -> dict[str, object]:
    result = {}
    for key, field in _fields().items():
        try:
            result[key] = _value(field, form.current_value(field, data))
        except (TypeError, ValueError):
            # Never copy invalid or unconstrained data, even into the on-disk version.
            logger.debug("Leaving invalid setting {} out of the dashboard profile.", key)
    return result


def _validated(settings: object) -> dict[str, object]:
    fields = _fields()
    if not isinstance(settings, dict) or not settings or settings.keys() - fields.keys():
        raise ValueError("This profile contains unsupported fields or does not have any portable settings.")
    return {key: _value(fields[key], raw) for key, raw in settings.items()}


def recoverable_edits(changes: Mapping[str, object]) -> dict[str, object]:
    """Permit constrained fields and public names in local drafts only. Portable profiles stay stricter."""
    result: dict[str, object] = {}
    for key, field in configuration.editable_fields().items():
        if field.secret or key not in changes:
            continue
        if key in ("dreamer_name", "scribe_name", "alchemist_name"):
            value = changes[key]
            if isinstance(value, str) and value.isprintable():
                result[key] = value
        elif field.kind in _KINDS:
            try:
                result[key] = _value(field, changes[key])
            except (TypeError, ValueError):
                logger.debug("Omitting an invalid draft value for {}.", key)
    return result


def _file(path: Path) -> Path:
    return path.parent / APP_STATE_DIR_NAME / "settings-history.json"


def _read(path: Path) -> list[dict[str, Any]]:
    try:
        records = json.loads(_file(path).read_text(encoding="utf-8"))
        if not isinstance(records, list) or any(
            not isinstance(item, dict) or not re.fullmatch(r"[a-f0-9]{16}", item["id"])
            for item in records[:HISTORY_LIMIT]
        ):
            raise ValueError
        return [
            {
                "id": item["id"],
                "date": datetime.fromisoformat(item["date"]).isoformat(),
                "settings": _validated(item["settings"]),
            }
            for item in records[:HISTORY_LIMIT]
        ]
    except FileNotFoundError:
        return []
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError("Settings history is unreadable. Check settings-history.json on the worker.") from exc


def _save(path: Path, data: Mapping[str, Any]) -> None:
    file = _file(path)
    settings = _snapshot(data)
    file.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(file) + ".lock", timeout=2):
        records = _read(path)
        if records and records[0]["settings"] == settings:
            return
        entry = {"id": secrets.token_hex(8), "date": datetime.now(UTC).isoformat(), "settings": settings}
        _atomic_write_text(file, json.dumps([entry, *records[: HISTORY_LIMIT - 1]], allow_nan=False))


def record(path: Path, *, data: Mapping[str, Any]) -> bool:
    """Record a profile of the settings before or after a save.

    A failure is logged and returned as False, so it does not fail a settings save that succeeded.
    """
    try:
        _save(path, data)
    except Exception as error:
        logger.warning("Could not record dashboard settings history ({}).", type(error).__name__)
        return False
    return True


def view(path: Path) -> dict[str, Any]:
    """Return profile metadata and the current revision, keeping actual values behind explicit actions."""
    data, revision = form.load_revision(path)
    current = _snapshot(data)
    warning = ""
    try:
        entries = _read(path)
    except (OSError, ValueError) as error:
        logger.warning("Dashboard history unavailable ({}).", type(error).__name__)
        entries = []
        warning = "Cannot open saved versions. Check settings-history.json on the worker."
    return {
        "revision": revision,
        "count": len(current),
        "limit": HISTORY_LIMIT,
        "warning": warning,
        "entries": [
            {
                "id": item["id"],
                "date": item["date"],
                "changes": sum(current.get(k) != v or k not in current for k, v in item["settings"].items()),
            }
            for item in entries
        ],
    }


def _source(path: Path, payload: dict[str, Any]) -> dict[str, object]:
    if "profile" in payload and "id" not in payload:
        profile = payload["profile"]
        if (
            not isinstance(profile, dict)
            or set(profile) != {"format", "settings"}
            or profile["format"] != PROFILE_FORMAT
        ):
            raise ValueError("Choose a JSON settings profile exported by this dashboard.")
        return _validated(profile["settings"])
    if "id" in payload and "profile" not in payload:
        for record in _read(path):
            if record["id"] == payload["id"]:
                return record["settings"]
    raise ValueError("Choose a saved version or import a profile. Reload to refresh the list.")


def perform(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Export, capture, compare, validate or selectively restore a profile against the live revision."""
    if payload.keys() - {"action", "revision", "id", "profile", "selected", "developer"}:
        raise ValueError("Unknown history option.")
    data, revision = form.load_revision(path)
    if payload.get("revision") != revision:
        raise FileExistsError("The worker settings changed. Reload the page.")
    action = payload.get("action")
    if action == "capture":
        _save(path, data)
        return {"message": "Current settings recorded."}
    current = _snapshot(data)
    if action == "export":
        return {"format": PROFILE_FORMAT, "settings": current}
    candidate = _source(path, payload)
    fields = _fields()
    changes = {key: raw for key, raw in candidate.items() if key not in current or current[key] != raw}
    if action == "compare":
        return {
            "rows": [
                {
                    "key": key,
                    "label": fields[key].label,
                    "section": fields[key].section,
                    "current": current.get(key, "Invalid value"),
                    "value": raw,
                    "developer": fields[key].risk_level == "dangerous",
                    "restart": fields[key].requires_restart,
                }
                for key, raw in changes.items()
            ]
        }
    selected = payload.get("selected")
    if (
        action not in ("preview", "restore")
        or not isinstance(selected, list)
        or not selected
        or not all(isinstance(key, str) and key in changes for key in selected)
    ):
        raise ValueError("Select one or more changed settings to restore.")
    return configuration.apply(
        path,
        {
            "revision": revision,
            "changes": {key: changes[key] for key in selected},
            "developer": payload.get("developer") is True,
        },
        setup=False,
        preview=action == "preview",
    )
