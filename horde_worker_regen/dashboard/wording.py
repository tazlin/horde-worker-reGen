"""Plain wording for identifiers reported by the worker, for the native dashboard's templates.

Sizes, durations and process states use the terminal dashboard's formatters, so the wording is the same in
both dashboards. This module covers the remaining identifiers, which do not have a table.
"""

from __future__ import annotations

import enum

_ACRONYMS = frozenset({"gpu", "cpu", "vram", "ram", "sdxl", "lora", "vae", "api", "nsfw", "id"})


def humanize(value: object) -> str:
    """Turn an identifier such as ``oldest_first`` or ``image_generation`` into words.

    Args:
        value: A string, an enum member or None.

    Returns:
        The words in sentence case, with common acronyms kept in capitals. None and an empty value become
        a dash.
    """
    if value is None:
        return "—"
    text = str(value.value) if isinstance(value, enum.Enum) else str(value)
    words = text.replace("_", " ").replace("-", " ").split()
    if not words:
        return "—"
    shaped = [word.upper() if word.lower() in _ACRONYMS else word.lower() for word in words]
    if shaped[0].islower():
        shaped[0] = shaped[0].capitalize()
    return " ".join(shaped)
