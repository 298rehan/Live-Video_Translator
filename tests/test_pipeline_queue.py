"""Back-pressure policy: partials are droppable, finals are not."""

from __future__ import annotations

import numpy as np

from app.audio.vad import SpeechSegment
from app.pipeline import SAMPLE_SENTENCES, _SegmentQueue


def _drain(queue: _SegmentQueue):
    items = []
    while True:
        item = queue.get(timeout=0.01)
        if item is None:
            return items
        items.append(item)


def test_items_come_back_in_order():
    queue = _SegmentQueue(max_items=8)
    for index in range(4):
        queue.put(f"final-{index}", True)
    assert _drain(queue) == ["final-0", "final-1", "final-2", "final-3"]


def test_empty_queue_returns_none():
    assert _SegmentQueue(max_items=4).get(timeout=0.01) is None


def test_only_the_newest_partial_is_kept():
    """Stale in-progress guesses are worthless - work on the latest one."""
    queue = _SegmentQueue(max_items=8, max_partials=1)
    for index in range(5):
        queue.put(f"partial-{index}", False)

    assert _drain(queue) == ["partial-4"]
    assert queue.dropped == 4


def test_finals_survive_a_flood_of_partials():
    queue = _SegmentQueue(max_items=4, max_partials=1)
    queue.put("final-a", True)
    for index in range(10):
        queue.put(f"partial-{index}", False)
    queue.put("final-b", True)

    remaining = _drain(queue)
    assert "final-a" in remaining
    assert "final-b" in remaining


def test_partial_is_sacrificed_before_a_final_when_full():
    queue = _SegmentQueue(max_items=2, max_partials=1)
    queue.put("final-a", True)
    queue.put("partial", False)
    queue.put("final-b", True)  # queue was full: the partial must go

    assert _drain(queue) == ["final-a", "final-b"]


def test_oldest_final_is_dropped_only_when_nothing_else_can_be():
    queue = _SegmentQueue(max_items=2, max_partials=1)
    queue.put("final-a", True)
    queue.put("final-b", True)
    queue.put("final-c", True)

    assert _drain(queue) == ["final-b", "final-c"]
    assert queue.dropped == 1


def test_partials_can_be_disabled_entirely():
    queue = _SegmentQueue(max_items=4, max_partials=0)
    queue.put("partial", False)
    queue.put("final", True)
    assert _drain(queue) == ["final"]


def test_clear_empties_the_queue():
    queue = _SegmentQueue(max_items=4)
    queue.put("final", True)
    queue.clear()
    assert len(queue) == 0
    assert queue.get(timeout=0.01) is None


def test_length_reflects_pending_items():
    queue = _SegmentQueue(max_items=4)
    assert len(queue) == 0
    queue.put("final", True)
    assert len(queue) == 1


def _segment(samples: int, is_final: bool) -> SpeechSegment:
    return SpeechSegment(
        audio=np.zeros(samples, dtype=np.float32),
        utterance_id=1,
        is_final=is_final,
        captured_at=0.0,
        duration_s=samples / 16000,
    )


def test_dropping_segments_of_different_lengths_does_not_raise():
    """Regression: removal used `==`, which on NumPy payloads raises.

    Two queued partials whose audio arrays differ in length made
    `deque.remove()` evaluate an element-wise comparison and blow up, killing
    the segmenter thread and silently ending all captions.
    """
    queue = _SegmentQueue(max_items=8, max_partials=1)
    queue.put(_segment(24000, False), False)
    queue.put(_segment(11200, False), False)  # used to raise ValueError here

    remaining = _drain(queue)
    assert len(remaining) == 1
    assert remaining[0].audio.size == 11200  # the newest partial survived


def test_identical_looking_segments_are_removed_by_identity():
    queue = _SegmentQueue(max_items=2, max_partials=1)
    first, second = _segment(1600, True), _segment(1600, True)
    queue.put(first, True)
    queue.put(second, True)
    queue.put(_segment(1600, True), True)

    remaining = _drain(queue)
    assert remaining[0] is second  # the oldest went, not an equal-looking twin


def test_speech_segments_use_identity_equality():
    left, right = _segment(100, True), _segment(100, True)
    assert left != right
    assert left == left


def test_sample_sentences_are_usable_test_data():
    assert len(SAMPLE_SENTENCES) >= 3
    for japanese, english in SAMPLE_SENTENCES:
        assert japanese.strip() and english.strip()
        # The sample must actually be Japanese, not English already.
        assert any(ord(character) > 0x3000 for character in japanese)
