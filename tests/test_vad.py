"""Utterance segmentation: onset, end-of-speech, partials and length capping."""

from __future__ import annotations

import numpy as np
import pytest

from app.config import TARGET_SAMPLE_RATE, VADSettings
from app.audio.vad import UtteranceSegmenter

CHUNK_MS = 100
CHUNK = int(TARGET_SAMPLE_RATE * CHUNK_MS / 1000)


def _speech(chunks: int = 1, amplitude: float = 0.3) -> np.ndarray:
    t = np.arange(CHUNK * chunks, dtype=np.float32) / TARGET_SAMPLE_RATE
    return (amplitude * np.sin(2 * np.pi * 300 * t)).astype(np.float32)


def _background(chunks: int = 1) -> np.ndarray:
    rng = np.random.default_rng(7)
    return (rng.standard_normal(CHUNK * chunks) * 0.002).astype(np.float32)


def _feed(segmenter, audio, start_time=0.0):
    """Push audio through in 100 ms chunks, returning everything emitted."""
    produced = []
    for index in range(0, len(audio) - CHUNK + 1, CHUNK):
        timestamp = start_time + (index + CHUNK) / TARGET_SAMPLE_RATE
        produced.extend(segmenter.process(audio[index:index + CHUNK], timestamp))
    return produced


def _settings(**overrides) -> VADSettings:
    base = VADSettings(
        min_speech_ms=200,
        end_silence_ms=400,
        partial_interval_ms=700,
        pre_roll_ms=200,
        max_utterance_s=12.0,
    )
    for key, value in overrides.items():
        setattr(base, key, value)
    return base


def test_silence_alone_produces_nothing():
    segmenter = UtteranceSegmenter(_settings())
    assert _feed(segmenter, _background(20)) == []
    assert not segmenter.speaking


def test_speech_followed_by_silence_yields_one_final():
    segmenter = UtteranceSegmenter(_settings())
    audio = np.concatenate([_background(3), _speech(8), _background(8)])
    segments = _feed(segmenter, audio)

    finals = [segment for segment in segments if segment.is_final]
    assert len(finals) == 1
    assert finals[0].duration_s > 0.6
    assert not segmenter.speaking  # utterance closed


def test_partials_are_emitted_while_speech_continues():
    segmenter = UtteranceSegmenter(_settings())
    segments = _feed(segmenter, np.concatenate([_background(2), _speech(30)]))
    partials = [segment for segment in segments if not segment.is_final]
    assert len(partials) >= 2
    # Each partial covers more audio than the last: it is the same growing utterance.
    durations = [segment.duration_s for segment in partials]
    assert durations == sorted(durations)
    assert len({segment.utterance_id for segment in partials}) == 1


def test_pre_roll_keeps_the_start_of_speech():
    """The segment must begin before the gate opened, or onsets get clipped."""
    with_pre_roll = UtteranceSegmenter(_settings(pre_roll_ms=300))
    without = UtteranceSegmenter(_settings(pre_roll_ms=0))
    audio = np.concatenate([_background(5), _speech(8), _background(8)])

    long_segment = [s for s in _feed(with_pre_roll, audio) if s.is_final][0]
    short_segment = [s for s in _feed(without, audio) if s.is_final][0]
    assert long_segment.duration_s > short_segment.duration_s


def test_long_speech_is_force_flushed():
    segmenter = UtteranceSegmenter(_settings(max_utterance_s=1.0))
    segments = _feed(segmenter, np.concatenate([_background(2), _speech(40)]))
    forced = [segment for segment in segments if segment.is_final and segment.forced]
    assert len(forced) >= 2
    # A forced flush starts a new utterance rather than dropping the audio.
    assert len({segment.utterance_id for segment in forced}) >= 2


def test_two_utterances_get_distinct_ids():
    segmenter = UtteranceSegmenter(_settings())
    audio = np.concatenate(
        [_background(2), _speech(6), _background(8), _speech(6), _background(8)]
    )
    finals = [segment for segment in _feed(segmenter, audio) if segment.is_final]
    assert len(finals) == 2
    assert finals[0].utterance_id != finals[1].utterance_id


def test_flush_closes_an_open_utterance():
    segmenter = UtteranceSegmenter(_settings())
    _feed(segmenter, np.concatenate([_background(2), _speech(8)]))
    assert segmenter.speaking
    flushed = segmenter.flush()
    assert len(flushed) == 1 and flushed[0].is_final
    assert not segmenter.speaking


def test_adaptive_gate_rises_above_loud_background():
    """Loud film music must not be mistaken for dialogue."""
    segmenter = UtteranceSegmenter(_settings(adaptive=True))
    rng = np.random.default_rng(3)
    loud_background = (rng.standard_normal(CHUNK * 200) * 0.08).astype(np.float32)
    _feed(segmenter, loud_background)
    assert segmenter.threshold_db > segmenter.settings.threshold_db


def test_empty_chunk_is_ignored():
    segmenter = UtteranceSegmenter(_settings())
    assert segmenter.process(np.zeros(0, dtype=np.float32), 0.0) == []


def test_reset_clears_in_progress_state():
    segmenter = UtteranceSegmenter(_settings())
    _feed(segmenter, np.concatenate([_background(2), _speech(8)]))
    segmenter.reset()
    assert not segmenter.speaking
    assert segmenter.flush() == []


@pytest.mark.parametrize("amplitude", [0.05, 0.3, 0.9])
def test_speech_detected_across_volumes(amplitude):
    segmenter = UtteranceSegmenter(_settings())
    audio = np.concatenate([_background(3), _speech(8, amplitude), _background(8)])
    assert any(segment.is_final for segment in _feed(segmenter, audio))
