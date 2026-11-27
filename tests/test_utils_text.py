"""The shared client-JSON parser and the repair of text UTF-8 can't carry."""

from __future__ import annotations

import pytest

from src.utils.text import (
    InvalidJSONError,
    has_lone_surrogate,
    is_high_surrogate,
    parse_json,
    repair_surrogates,
    repair_surrogates_in,
)


@pytest.mark.parametrize(("text", "message"), [
    ('{"a": 1', "Invalid JSON"),
    ("1" * 5000, "Invalid JSON"),  # past Python's 4,300-digit int conversion limit
    (b"\xff\xfe\x00", "Invalid JSON"),  # bytes that aren't UTF-8 text
    ("[" * 100_000 + "]" * 100_000, "JSON is nested too deeply"),
], ids=["malformed", "huge-number", "not-utf8", "deep-nesting"])
def test_every_way_client_json_fails_is_one_error(text, message):
    with pytest.raises(InvalidJSONError, match=message):
        parse_json(text)


def test_good_json_and_json_options_pass_through():
    assert parse_json('{"a": [1, 2.5]}', parse_float=str) == {"a": [1, "2.5"]}


def test_a_split_pair_is_joined_and_a_lone_half_replaced():
    text = "a\ud83d\ude00b\ud83d c\udc00"
    assert has_lone_surrogate(text)
    assert repair_surrogates(text) == "a\U0001f600b\ufffd c\ufffd"
    assert not has_lone_surrogate(repair_surrogates(text))
    assert repair_surrogates("plain \U0001f600") == "plain \U0001f600"


def test_every_string_in_an_event_is_repaired_keys_included():
    event = {"type": "error", "event_id": "\ud83d", "\udc00": ["x\ud83d", 1, None], "n": 2}
    assert repair_surrogates_in(event) == {"type": "error", "event_id": "\ufffd", "\ufffd": ["x\ufffd", 1, None], "n": 2}


@pytest.mark.parametrize(("char", "high"), [("\ud83d", True), ("\ude00", False), ("a", False)])
def test_only_the_first_half_of_a_pair_is_high(char, high):
    assert is_high_surrogate(char) is high
