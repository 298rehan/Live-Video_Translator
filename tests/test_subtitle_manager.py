"""Subtitle revision, de-duplication, wrapping and expiry."""

from __future__ import annotations

import time

import pytest

from app.config import SubtitleSettings
from app.subtitle.subtitle_manager import SubtitleManager


def _manager(**overrides) -> SubtitleManager:
    settings = SubtitleSettings(
        max_lines=2,
        max_chars_per_line=40,
        min_display_ms=200,
        hold_ms=500,
        ms_per_char=0,
    )
    for key, value in overrides.items():
        setattr(settings, key, value)
    return SubtitleManager(settings)


def test_first_subtitle_becomes_visible():
    manager = _manager()
    state = manager.update("Where are you going?", utterance_id=1)
    assert state is not None and state.visible
    assert state.text == "Where are you going?"


def test_progressive_revision_replaces_instead_of_stacking():
    """The classic Whisper case: one sentence arriving three times."""
    manager = _manager()
    manager.update("Where are", utterance_id=1, is_final=False)
    manager.update("Where are you", utterance_id=1, is_final=False)
    final = manager.update("Where are you going?", utterance_id=1, is_final=True)

    assert final is not None
    assert final.text == "Where are you going?"
    assert final.utterance_id == 1
    assert manager.history == []  # nothing was pushed aside: it is one line


def test_identical_repeat_is_dropped():
    manager = _manager()
    manager.update("Hello there.", utterance_id=1)
    assert manager.update("Hello there.", utterance_id=1) is None


def test_repeat_differing_only_in_punctuation_is_dropped():
    manager = _manager()
    manager.update("Hello there", utterance_id=1)
    assert manager.update("Hello, there!", utterance_id=1) is None


def test_final_repeat_of_an_earlier_line_is_dropped():
    """Whisper re-emitting a committed sentence must not re-show it."""
    manager = _manager()
    manager.update("Good morning.", utterance_id=1)
    manager.update("Something else.", utterance_id=2)
    assert manager.update("Good morning.", utterance_id=3) is None


def test_new_utterance_pushes_the_previous_line_to_history():
    manager = _manager()
    manager.update("First line.", utterance_id=1)
    manager.update("Second line.", utterance_id=2)
    assert [item.text for item in manager.history] == ["First line."]
    assert manager.current is not None and manager.current.text == "Second line."


def test_promoting_a_partial_to_final_extends_display_time():
    manager = _manager()
    manager.update("Wait for me.", utterance_id=1, is_final=False)
    first_hide = manager.current.hide_at
    assert manager.update("Wait for me.", utterance_id=1, is_final=True) is None
    assert manager.current.is_final
    assert manager.current.hide_at >= first_hide


def test_empty_and_whitespace_updates_are_ignored():
    manager = _manager()
    assert manager.update("", utterance_id=1) is None
    assert manager.update("   ", utterance_id=1) is None
    assert manager.current is None


def test_subtitle_expires_after_its_display_time():
    manager = _manager(min_display_ms=200, hold_ms=0, ms_per_char=0)
    manager.update("Brief.", utterance_id=1)
    assert manager.tick() is None  # still within the minimum display time
    time.sleep(0.25)
    expired = manager.tick()
    assert expired is not None and not expired.visible
    assert manager.current is None
    assert manager.tick() is None  # expiring twice reports nothing


def test_longer_lines_stay_on_screen_longer():
    manager = _manager(ms_per_char=50)
    assert manager._display_seconds("short") < manager._display_seconds("a much longer line here")


def test_wrapping_respects_line_width():
    manager = _manager(max_chars_per_line=20, max_lines=3)
    wrapped = manager.wrap("This is a fairly long subtitle line that needs wrapping")
    assert all(len(line) <= 20 for line in wrapped.split("\n"))


def test_overflow_keeps_the_end_and_marks_the_cut():
    manager = _manager(max_chars_per_line=15, max_lines=2)
    wrapped = manager.wrap("one two three four five six seven eight nine ten")
    lines = wrapped.split("\n")
    assert len(lines) == 2
    assert lines[0].startswith("…")
    assert "ten" in lines[-1]  # newest words survive


def test_clear_resets_everything_including_duplicate_memory():
    manager = _manager()
    manager.update("Hello there.", utterance_id=1)
    state = manager.clear()
    assert not state.visible
    assert manager.current is None and manager.history == []
    # The duplicate memory is cleared too, so the same line can be shown again.
    assert manager.update("Hello there.", utterance_id=2) is not None


def test_state_reports_current_without_mutating():
    manager = _manager()
    manager.update("Steady.", utterance_id=1)
    first = manager.state()
    second = manager.state()
    assert first.visible and second.visible
    assert first.text == second.text == "Steady."


def test_source_text_is_retained_for_the_line():
    manager = _manager()
    manager.update("Hello.", utterance_id=1, source_text="こんにちは。")
    assert manager.current.source_text == "こんにちは。"


@pytest.mark.parametrize("text", ["…", "。", "!!!"])
def test_punctuation_only_updates_are_ignored(text):
    manager = _manager()
    assert manager.update(text, utterance_id=1) is None
