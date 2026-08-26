"""Voice activity detection and utterance segmentation.

Turns a continuous stream of 16 kHz chunks into utterances worth transcribing.
Two kinds of segment come out:

* **partial** - the utterance so far, emitted every few hundred milliseconds
  while someone is still speaking. This is what makes captions appear before
  the sentence ends.
* **final**  - the complete utterance, emitted once speech stops (or the length
  cap is hit). Transcribed with a wider beam, and it is what gets committed.

Detection is an adaptive energy gate rather than a neural VAD. Movie audio has
music and effects under the dialogue, so a fixed threshold fails; tracking the
noise floor and requiring speech to rise above it works well and costs
essentially nothing. Whisper's own Silero VAD runs afterwards on final
segments, which cleans up whatever slips through.

This module is pure logic with no I/O, so the behaviour is unit-testable.
"""

from __future__ import annotations

import itertools
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional

import numpy as np

from app.config import TARGET_SAMPLE_RATE, VADSettings
from app.audio.resampler import rms_dbfs
from app.utils.logger import get_logger

log = get_logger(__name__)

# Hysteresis around the gate, in dB, so a wavering level does not chatter.
_ENTER_MARGIN_DB = 2.0
_EXIT_MARGIN_DB = 4.0
# How far above the tracked noise floor speech has to sit.
_NOISE_MARGIN_DB = 9.0
# Never bother the recogniser with less audio than this.
_MIN_PARTIAL_S = 0.6
_MIN_FINAL_S = 0.35


@dataclass(eq=False)  # identity equality: the payload is a NumPy array
class SpeechSegment:
    """A slice of audio to transcribe."""

    audio: np.ndarray
    utterance_id: int
    is_final: bool
    captured_at: float  # monotonic time of the last sample - used for latency
    duration_s: float
    forced: bool = False  # closed by the length cap rather than by silence


@dataclass
class _Utterance:
    utterance_id: int
    chunks: List[np.ndarray] = field(default_factory=list)
    samples: int = 0
    last_captured_at: float = 0.0
    trailing_silence_s: float = 0.0
    samples_at_last_partial: int = 0


class UtteranceSegmenter:
    """Adaptive-gate speech segmenter.

    Feed it chunks with `process()`; it returns the segments (possibly none)
    that became ready as a result of that chunk.
    """

    def __init__(self, settings: VADSettings | None = None, sample_rate: int = TARGET_SAMPLE_RATE) -> None:
        self.settings = settings or VADSettings()
        self.sample_rate = sample_rate
        self._ids = itertools.count(1)

        pre_roll_chunks = max(1, int(self.settings.pre_roll_ms / 50)) + 2
        self._pre_roll: Deque[np.ndarray] = deque(maxlen=pre_roll_chunks)
        self._pre_roll_samples = 0

        self._current: Optional[_Utterance] = None
        self._in_speech = False
        self._speech_run_s = 0.0
        self._noise_db = -60.0
        self._last_level_db = -120.0

    # ------------------------------------------------------------ properties --
    @property
    def noise_floor_db(self) -> float:
        return self._noise_db

    @property
    def last_level_db(self) -> float:
        return self._last_level_db

    @property
    def speaking(self) -> bool:
        return self._current is not None

    @property
    def threshold_db(self) -> float:
        """Effective gate: the configured floor, raised to clear ambient noise."""
        if not self.settings.adaptive:
            return self.settings.threshold_db
        return max(self.settings.threshold_db, self._noise_db + _NOISE_MARGIN_DB)

    # --------------------------------------------------------------- control --
    def reset(self) -> None:
        self._pre_roll.clear()
        self._pre_roll_samples = 0
        self._current = None
        self._in_speech = False
        self._speech_run_s = 0.0
        self._noise_db = -60.0

    def flush(self) -> List[SpeechSegment]:
        """Close any in-progress utterance, e.g. when the user presses Stop."""
        if self._current is None:
            return []
        segment = self._emit(self._current, is_final=True, forced=True)
        self._current = None
        self._in_speech = False
        self._speech_run_s = 0.0
        return [segment] if segment else []

    # --------------------------------------------------------------- process --
    def process(self, samples: np.ndarray, captured_at: float) -> List[SpeechSegment]:
        """Consume one chunk of mono audio; return any segments it completed."""
        if samples.size == 0:
            return []

        chunk_s = samples.size / float(self.sample_rate)
        level_db = rms_dbfs(samples)
        self._last_level_db = level_db
        self._update_noise_floor(level_db)

        threshold = self.threshold_db
        if self._in_speech:
            is_speech = level_db > (threshold - _EXIT_MARGIN_DB)
        else:
            is_speech = level_db > (threshold + _ENTER_MARGIN_DB)

        segments: List[SpeechSegment] = []

        if self._current is None:
            self._pre_roll.append(samples)
            self._pre_roll_samples = sum(c.size for c in self._pre_roll)
            if is_speech:
                self._speech_run_s += chunk_s
                if self._speech_run_s * 1000.0 >= self.settings.min_speech_ms:
                    self._current = self._start_utterance(captured_at)
                    self._in_speech = True
                    log.debug("Speech onset at %.1f dBFS (gate %.1f dBFS)", level_db, threshold)
            else:
                self._speech_run_s = 0.0
            return segments

        # --- inside an utterance -------------------------------------------
        utterance = self._current
        utterance.chunks.append(samples)
        utterance.samples += samples.size
        utterance.last_captured_at = captured_at

        if is_speech:
            self._in_speech = True
            utterance.trailing_silence_s = 0.0
        else:
            self._in_speech = False
            utterance.trailing_silence_s += chunk_s

        duration_s = utterance.samples / float(self.sample_rate)

        if utterance.trailing_silence_s * 1000.0 >= self.settings.end_silence_ms:
            segment = self._emit(utterance, is_final=True, forced=False)
            if segment:
                segments.append(segment)
            self._current = None
            self._speech_run_s = 0.0
            self._pre_roll.clear()
            self._pre_roll_samples = 0
            return segments

        if duration_s >= self.settings.max_utterance_s:
            # Someone is talking without pausing. Commit what we have and keep
            # going in a fresh utterance so nothing is lost mid-sentence.
            segment = self._emit(utterance, is_final=True, forced=True)
            if segment:
                segments.append(segment)
            tail = self._tail_samples(utterance, self.settings.pre_roll_ms)
            self._current = _Utterance(
                utterance_id=next(self._ids),
                chunks=[tail] if tail.size else [],
                samples=int(tail.size),
                last_captured_at=captured_at,
            )
            return segments

        interval_samples = int(self.sample_rate * self.settings.partial_interval_ms / 1000.0)
        if (
            utterance.samples - utterance.samples_at_last_partial >= interval_samples
            and duration_s >= _MIN_PARTIAL_S
        ):
            utterance.samples_at_last_partial = utterance.samples
            segment = self._emit(utterance, is_final=False, forced=False)
            if segment:
                segments.append(segment)

        return segments

    # --------------------------------------------------------------- helpers --
    def _start_utterance(self, captured_at: float) -> _Utterance:
        """Begin an utterance seeded with the pre-roll so the onset is not clipped."""
        pre_roll_limit = int(self.sample_rate * self.settings.pre_roll_ms / 1000.0)
        chunks: List[np.ndarray] = []
        total = 0
        for chunk in reversed(self._pre_roll):
            chunks.append(chunk)
            total += chunk.size
            if total >= pre_roll_limit:
                break
        chunks.reverse()
        self._pre_roll.clear()
        self._pre_roll_samples = 0
        return _Utterance(
            utterance_id=next(self._ids),
            chunks=chunks,
            samples=total,
            last_captured_at=captured_at,
        )

    def _tail_samples(self, utterance: _Utterance, milliseconds: int) -> np.ndarray:
        wanted = int(self.sample_rate * milliseconds / 1000.0)
        if wanted <= 0 or not utterance.chunks:
            return np.zeros(0, dtype=np.float32)
        collected: List[np.ndarray] = []
        total = 0
        for chunk in reversed(utterance.chunks):
            collected.append(chunk)
            total += chunk.size
            if total >= wanted:
                break
        collected.reverse()
        audio = np.concatenate(collected)
        return audio[-wanted:] if audio.size > wanted else audio

    def _emit(self, utterance: _Utterance, is_final: bool, forced: bool) -> Optional[SpeechSegment]:
        if not utterance.chunks:
            return None
        audio = np.concatenate(utterance.chunks)
        duration_s = audio.size / float(self.sample_rate)
        minimum = _MIN_FINAL_S if is_final else _MIN_PARTIAL_S
        if duration_s < minimum:
            if is_final:
                log.debug("Discarding %.2fs segment - too short to be speech", duration_s)
            return None
        return SpeechSegment(
            audio=audio,
            utterance_id=utterance.utterance_id,
            is_final=is_final,
            captured_at=utterance.last_captured_at,
            duration_s=duration_s,
            forced=forced,
        )

    def _update_noise_floor(self, level_db: float) -> None:
        """Track the background level: fall quickly, rise slowly."""
        if level_db <= -119.0:
            return
        if level_db < self._noise_db:
            self._noise_db += 0.25 * (level_db - self._noise_db)
        else:
            self._noise_db += 0.004 * (level_db - self._noise_db)
        self._noise_db = max(-75.0, min(-15.0, self._noise_db))
