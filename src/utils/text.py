"""Client JSON, and text that UTF-8 can't carry."""

from __future__ import annotations

import json
from typing import Any


class InvalidJSONError(ValueError):
    """Text the json module can't read; the message is safe to show the client."""


def parse_json(text: str | bytes, **kwargs: Any) -> Any:
    """``json.loads``, raising InvalidJSONError for every way client text can fail: malformed JSON, bytes that aren't
    UTF-8, a number of more than 4,300 digits (Python's int conversion limit) and nesting too deep to read."""
    try:
        return json.loads(text, **kwargs)
    except RecursionError:
        raise InvalidJSONError("JSON is nested too deeply") from None
    except ValueError:
        raise InvalidJSONError("Invalid JSON") from None


def has_lone_surrogate(text: str) -> bool:
    """Whether ``text`` holds a UTF-16 surrogate code point: half of a pair, such as half an emoji (the JSON escape
    ``"\\ud83d"``, which a JavaScript ``slice`` can leave). UTF-8 can't encode one (RFC 3629, section 3), so such text
    can be neither stored nor sent on."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return True
    return False


def repair_surrogates(text: str) -> str:
    """``text`` with each pair of surrogate halves joined into its character and each lone half replaced by U+FFFD,
    so that it encodes as UTF-8."""
    if not has_lone_surrogate(text):
        return text
    return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")


def is_high_surrogate(char: str) -> bool:
    """Whether ``char`` is the first half of a UTF-16 pair, whose second half may still be on its way."""
    return "\ud800" <= char <= "\udbff"


def repair_surrogates_in(value: Any) -> Any:
    """``value`` with repair_surrogates applied to every string in it, dict keys included."""
    if isinstance(value, str):
        return repair_surrogates(value)
    if isinstance(value, dict):
        return {repair_surrogates_in(key): repair_surrogates_in(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [repair_surrogates_in(item) for item in value]
    return value
