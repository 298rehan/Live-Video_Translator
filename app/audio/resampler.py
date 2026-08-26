"""Streaming sample-rate conversion, NumPy only.

Windows mixes system audio at 44.1 or 48 kHz; Whisper wants 16 kHz mono. We
convert in the capture thread with a windowed-sinc low-pass followed by linear
interpolation. Both stages keep state between calls, so consecutive chunks
splice together without clicks or drift - which matters because a click at a
chunk boundary reads as a consonant to the recogniser.

Deliberately dependency-free: pulling in SciPy for one filter would add ~30 MB
to the install for no audible gain at speech bandwidths.
"""

from __future__ import annotations

import numpy as np


def design_lowpass(num_taps: int, cutoff_cycles_per_sample: float) -> np.ndarray:
    """Hamming-windowed sinc low-pass, normalised to unity DC gain.

    `cutoff_cycles_per_sample` is in the 0..0.5 range (0.5 == Nyquist).
    """
    if num_taps % 2 == 0:  # odd length -> exact linear phase, integer group delay
        num_taps += 1
    n = np.arange(num_taps, dtype=np.float64) - (num_taps - 1) / 2.0
    h = 2.0 * cutoff_cycles_per_sample * np.sinc(2.0 * cutoff_cycles_per_sample * n)
    h *= np.hamming(num_taps)
    total = h.sum()
    if total != 0:
        h /= total
    return h.astype(np.float32)


class Resampler:
    """Convert a stream from `src_rate` to `dst_rate`, chunk by chunk."""

    def __init__(self, src_rate: int, dst_rate: int, num_taps: int = 65) -> None:
        if src_rate <= 0 or dst_rate <= 0:
            raise ValueError("Sample rates must be positive")
        self.src_rate = int(src_rate)
        self.dst_rate = int(dst_rate)
        self.passthrough = self.src_rate == self.dst_rate
        self._step = self.src_rate / self.dst_rate

        if not self.passthrough:
            # Guard the lower of the two Nyquist limits, with a little margin.
            cutoff = 0.45 * min(1.0, self.dst_rate / self.src_rate)
            self._taps = design_lowpass(num_taps, cutoff)
            self._filter_state = np.zeros(len(self._taps) - 1, dtype=np.float32)
            self._prev_sample = np.zeros(1, dtype=np.float32)
            self._phase = 0.0

    def reset(self) -> None:
        """Forget stream state - call when capture restarts."""
        if self.passthrough:
            return
        self._filter_state[:] = 0.0
        self._prev_sample[:] = 0.0
        self._phase = 0.0

    def process(self, samples: np.ndarray) -> np.ndarray:
        """Resample one chunk of mono float32 audio."""
        if samples.size == 0:
            return np.zeros(0, dtype=np.float32)
        data = np.asarray(samples, dtype=np.float32).ravel()
        if self.passthrough:
            return data.copy()

        # --- anti-alias filter, carrying tail state across chunks -----------
        padded = np.concatenate((self._filter_state, data))
        filtered = np.convolve(padded, self._taps, mode="valid").astype(np.float32)
        self._filter_state = padded[-(len(self._taps) - 1):].copy()

        # --- fractional-delay linear interpolation --------------------------
        buffer = np.concatenate((self._prev_sample, filtered))
        span = len(buffer) - 1  # last interpolable index
        if span < 1:
            return np.zeros(0, dtype=np.float32)

        # Strictly fewer than (span - phase)/step samples, so the right-hand
        # interpolation neighbour (left + 1) is always inside the buffer. Using
        # floor(...) + 1 here lets an exact ratio land a position on `span`
        # itself and index one past the end.
        count = int(np.ceil((span - self._phase) / self._step))
        if count <= 0:
            self._phase -= span
            self._prev_sample = buffer[-1:].copy()
            return np.zeros(0, dtype=np.float32)

        positions = self._phase + self._step * np.arange(count, dtype=np.float64)
        left = np.minimum(positions.astype(np.int64), span - 1)
        frac = (positions - left).astype(np.float32)
        out = buffer[left] * (1.0 - frac) + buffer[left + 1] * frac

        self._phase = float(positions[-1] + self._step - span)
        self._prev_sample = buffer[-1:].copy()
        return out.astype(np.float32)


def downmix_to_mono(samples: np.ndarray, channels: int) -> np.ndarray:
    """Average interleaved channels down to mono float32."""
    data = np.asarray(samples, dtype=np.float32)
    if channels <= 1:
        return data.ravel()
    usable = (data.size // channels) * channels
    if usable == 0:
        return np.zeros(0, dtype=np.float32)
    return data[:usable].reshape(-1, channels).mean(axis=1)


def rms_dbfs(samples: np.ndarray) -> float:
    """RMS level in dBFS; -120.0 for digital silence."""
    if samples.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    if rms <= 1e-6:
        return -120.0
    return float(20.0 * np.log10(rms))
