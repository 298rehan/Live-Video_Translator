"""Engine behaviour that does not need a real model loaded."""

from __future__ import annotations

import numpy as np
import pytest

from app.audio.vad import SpeechSegment
from app.config import ASRSettings
from app.speech.whisper_engine import (
    WhisperEngine,
    WhisperEngineError,
    expected_download_mb,
    model_is_cached,
)
from app.utils.device import DeviceInfo


def _segment(amplitude: float = 0.3, seconds: float = 1.0) -> SpeechSegment:
    count = int(16000 * seconds)
    t = np.arange(count, dtype=np.float32) / 16000
    return SpeechSegment(
        audio=(amplitude * np.sin(2 * np.pi * 300 * t)).astype(np.float32),
        utterance_id=1,
        is_final=True,
        captured_at=0.0,
        duration_s=seconds,
    )


class _FakeSegment:
    def __init__(self, text: str) -> None:
        self.text = text
        self.avg_logprob = -0.2
        self.no_speech_prob = 0.05


class _FakeInfo:
    language = "ja"


class _FakeModel:
    """Stands in for faster_whisper.WhisperModel."""

    def __init__(self, text="今日はいい天気ですね", raises=None) -> None:
        self.text = text
        self.raises = raises
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        if self.raises is not None:
            raise self.raises
        return iter([_FakeSegment(self.text)]), _FakeInfo()


def _engine(model, device="cuda") -> WhisperEngine:
    engine = WhisperEngine(ASRSettings())
    engine._model = model
    engine._device_info = DeviceInfo(device, "float16", device == "cuda", "test")
    return engine


def test_transcribe_without_a_model_raises():
    with pytest.raises(WhisperEngineError):
        WhisperEngine(ASRSettings()).transcribe(_segment())


def test_silent_audio_is_skipped_without_calling_the_model():
    model = _FakeModel()
    engine = _engine(model)
    silent = _segment(amplitude=0.0)
    assert engine.transcribe(silent) is None
    assert model.calls == []


def test_empty_audio_returns_none():
    segment = _segment()
    segment.audio = segment.audio[:0]
    assert _engine(_FakeModel()).transcribe(segment) is None


def test_successful_transcription_is_reported():
    engine = _engine(_FakeModel("今日はいい天気ですね"))
    result = engine.transcribe(_segment())
    assert result is not None
    assert result.text == "今日はいい天気ですね"
    assert result.is_final is True
    assert result.is_english is False
    assert result.audio_duration_s == pytest.approx(1.0)


def test_translate_task_marks_the_result_as_english():
    engine = _engine(_FakeModel("It's nice weather today."))
    result = engine.transcribe(_segment(), task="translate")
    assert result is not None and result.is_english is True


def test_language_is_pinned_to_japanese():
    model = _FakeModel()
    _engine(model).transcribe(_segment())
    assert model.calls[0]["language"] == "ja"
    assert model.calls[0]["condition_on_previous_text"] is False


def test_final_pass_uses_a_wider_beam_than_a_partial():
    model = _FakeModel()
    engine = _engine(model)
    engine.transcribe(_segment())
    partial = _segment()
    partial.is_final = False
    engine.transcribe(partial)
    assert model.calls[0]["beam_size"] > model.calls[1]["beam_size"]


def test_hallucinated_output_is_discarded():
    engine = _engine(_FakeModel("ご視聴ありがとうございました"))
    assert engine.transcribe(_segment()) is None


def test_non_gpu_errors_are_swallowed_not_raised():
    engine = _engine(_FakeModel(raises=RuntimeError("some decoding problem")), device="cpu")
    assert engine.transcribe(_segment()) is None


def test_gpu_runtime_failure_is_recognised():
    assert WhisperEngine._is_gpu_runtime_failure(
        RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")
    )
    assert WhisperEngine._is_gpu_runtime_failure(RuntimeError("CUDA out of memory"))
    assert not WhisperEngine._is_gpu_runtime_failure(ValueError("bad audio shape"))


def test_gpu_inference_failure_falls_back_to_cpu(monkeypatch):
    """Regression: a GPU that loads but cannot infer produced zero captions.

    cuBLAS missing at inference time is a real configuration on machines with a
    driver but no CUDA runtime wheels installed.
    """
    broken = _FakeModel(raises=RuntimeError("Library cublas64_12.dll is not found or cannot be loaded"))
    working = _FakeModel("今日はいい天気ですね")
    engine = _engine(broken, device="cuda")

    def fake_load(force=False):
        engine._model = working
        engine._device_info = DeviceInfo("cpu", "int8", True, "fallback")
        return engine._device_info

    monkeypatch.setattr(engine, "load", fake_load)

    result = engine.transcribe(_segment())
    assert result is not None and result.text == "今日はいい天気ですね"
    assert engine.settings.device == "cpu"
    assert engine.device_info.device == "cpu"


def _make_cache(root, model_size: str, complete: bool) -> None:
    folder = root / "hub" / f"models--Systran--faster-whisper-{model_size}" / "blobs"
    folder.mkdir(parents=True)
    name = "model.bin" if complete else "model.bin.incomplete"
    (folder / name).write_bytes(b"x")


def test_cached_model_is_detected(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    _make_cache(tmp_path, "small", complete=True)
    assert model_is_cached("small") is True


def test_missing_model_is_reported_as_uncached(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    assert model_is_cached("medium") is False


def test_partial_download_does_not_count_as_cached(tmp_path, monkeypatch):
    """An interrupted download leaves a folder behind; that is not a model."""
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    _make_cache(tmp_path, "small", complete=False)
    assert model_is_cached("small") is False


def test_custom_model_directory_is_searched(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty"))
    custom = tmp_path / "custom"
    (custom / "models--Systran--faster-whisper-base").mkdir(parents=True)
    (custom / "models--Systran--faster-whisper-base" / "model.bin").write_bytes(b"x")
    assert model_is_cached("base", str(custom)) is True


def test_download_sizes_are_reported_for_every_model():
    for model in ("tiny", "base", "small", "medium"):
        assert expected_download_mb(model) > 0
    assert expected_download_mb("unknown-model") > 0  # a sane fallback, not a crash


def test_cpu_fallback_is_attempted_only_once(monkeypatch):
    broken = _FakeModel(raises=RuntimeError("cublas64_12.dll is not found or cannot be loaded"))
    engine = _engine(broken, device="cuda")
    monkeypatch.setattr(engine, "load", lambda force=False: engine._device_info)

    assert engine.transcribe(_segment()) is None
    assert engine._gpu_abandoned is True
    assert engine.transcribe(_segment()) is None  # no infinite recursion
