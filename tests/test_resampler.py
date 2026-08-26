"""Resampler correctness: rate, continuity and anti-aliasing."""

from __future__ import annotations

import numpy as np
import pytest

from app.audio.resampler import Resampler, design_lowpass, downmix_to_mono, rms_dbfs


def _sine(frequency: float, seconds: float, rate: int, amplitude: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * rate), dtype=np.float32) / rate
    return (amplitude * np.sin(2 * np.pi * frequency * t)).astype(np.float32)


def _dominant_frequency(samples: np.ndarray, rate: int) -> float:
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
    return float(np.fft.rfftfreq(len(samples), 1.0 / rate)[int(np.argmax(spectrum))])


def test_passthrough_when_rates_match():
    resampler = Resampler(16000, 16000)
    assert resampler.passthrough
    data = _sine(440, 0.1, 16000)
    np.testing.assert_allclose(resampler.process(data), data)


@pytest.mark.parametrize("source_rate", [48000, 44100, 32000, 22050])
def test_output_length_tracks_the_ratio(source_rate):
    resampler = Resampler(source_rate, 16000)
    seconds = 1.0
    out = resampler.process(_sine(440, seconds, source_rate))
    expected = seconds * 16000
    # Filter/interpolator startup costs a few samples; 1% is plenty of slack.
    assert abs(len(out) - expected) < expected * 0.01


@pytest.mark.parametrize("source_rate", [48000, 44100])
def test_speech_band_tone_survives_resampling(source_rate):
    resampler = Resampler(source_rate, 16000)
    out = resampler.process(_sine(1000.0, 1.0, source_rate))
    assert abs(_dominant_frequency(out, 16000) - 1000.0) < 15.0


def test_chunked_processing_matches_one_shot():
    """Chunk boundaries must not introduce clicks or drift."""
    signal = _sine(700.0, 0.5, 48000)

    single = Resampler(48000, 16000).process(signal)

    chunked_resampler = Resampler(48000, 16000)
    pieces = [chunked_resampler.process(signal[i:i + 4800]) for i in range(0, len(signal), 4800)]
    chunked = np.concatenate(pieces)

    assert abs(len(single) - len(chunked)) <= 2
    length = min(len(single), len(chunked))
    assert np.max(np.abs(single[:length] - chunked[:length])) < 1e-4


def test_aliasing_is_suppressed():
    """A tone above the 8 kHz output Nyquist must not fold back loudly."""
    resampler = Resampler(48000, 16000)
    out = resampler.process(_sine(11000.0, 0.5, 48000, amplitude=0.9))
    assert rms_dbfs(out) < -25.0


def test_empty_input_returns_empty():
    resampler = Resampler(48000, 16000)
    assert resampler.process(np.zeros(0, dtype=np.float32)).size == 0


def test_reset_clears_state():
    resampler = Resampler(48000, 16000)
    resampler.process(_sine(440, 0.1, 48000))
    resampler.reset()
    assert resampler._phase == 0.0
    assert not resampler._filter_state.any()


def test_invalid_rates_rejected():
    with pytest.raises(ValueError):
        Resampler(0, 16000)


def test_lowpass_kernel_has_unity_dc_gain():
    kernel = design_lowpass(65, 0.25)
    assert kernel.sum() == pytest.approx(1.0, abs=1e-5)
    assert len(kernel) % 2 == 1  # odd length keeps linear phase


def test_downmix_averages_channels():
    interleaved = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
    np.testing.assert_allclose(downmix_to_mono(interleaved, 2), [0.5, 0.5])


def test_downmix_handles_ragged_tail():
    """A partial frame at the end must be dropped, not crash."""
    interleaved = np.array([1.0, 0.0, 1.0], dtype=np.float32)
    assert len(downmix_to_mono(interleaved, 2)) == 1


def test_rms_reports_silence_as_floor():
    assert rms_dbfs(np.zeros(100, dtype=np.float32)) == -120.0
    assert rms_dbfs(np.zeros(0, dtype=np.float32)) == -120.0
    assert rms_dbfs(np.ones(100, dtype=np.float32)) == pytest.approx(0.0, abs=0.1)
