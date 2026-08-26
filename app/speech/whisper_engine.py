"""Japanese speech recognition with faster-whisper.

Runs entirely locally: the model is downloaded once from HuggingFace and after
that no audio or text leaves the machine. Audio is passed in as a NumPy array,
so FFmpeg is not required.

Two things here matter more than they look:

* **Task selection.** Whisper can emit Japanese text (`transcribe`) or English
  text directly (`translate`). When the translation provider is the built-in
  offline one we use `translate` and get English out of a single pass - the
  lowest-latency route by a wide margin. For the other providers we transcribe
  Japanese and hand the text on.
* **Hallucination filtering.** On silence, music or applause Whisper reliably
  invents stock phrases ("ご視聴ありがとうございました", "Thanks for watching!").
  In a live caption app those appear as ghost subtitles over quiet scenes, so
  they are filtered out explicitly.
"""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, List, Optional

import numpy as np

from app.config import ASRSettings
from app.audio.vad import SpeechSegment
from app.utils.device import DeviceInfo, cpu_thread_default, detect_device, register_cuda_dll_directories
from app.utils.logger import get_logger

log = get_logger(__name__)


class WhisperEngineError(RuntimeError):
    """Model could not be loaded or transcription failed unrecoverably."""


# Phrases Whisper produces from silence, music or applause rather than speech.
_HALLUCINATIONS = {
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございました。",
    "ご視聴ありがとうございます",
    "ご視聴ありがとうございます。",
    "最後までご視聴いただきありがとうございます",
    "チャンネル登録お願いします",
    "チャンネル登録よろしくお願いします",
    "字幕視聴ありがとうございました",
    "おわり",
    "終わり",
    "thank you for watching",
    "thanks for watching",
    "thank you for watching!",
    "thanks for watching!",
    "thank you very much for watching",
    "please subscribe to my channel",
    "subtitles by the amara.org community",
    "subtitles by amara.org community",
    "amara.org",
    "you",
    "bye",
    "bye.",
    ".",
    "..",
    "...",
    "。",
}

# Bracketed non-speech annotations, e.g. [Music] (拍手) 【笑い】
_BRACKETED = re.compile(r"[\[\(（【][^\]\)）】]{0,40}[\]\)）】]")
_MUSIC_ONLY = re.compile(r"^[\s♪♫~〜\-—_.。、]*$")


_MODEL_SIZES_MB = {"tiny": 75, "base": 145, "small": 480, "medium": 1500}


def model_is_cached(model_size: str, model_dir: str = "") -> bool:
    """True when the model is already on disk, so loading will be quick.

    Used to warn the user before a first run silently spends several minutes
    downloading. Best-effort: a False negative only costs an extra notice.
    """
    from pathlib import Path

    roots = []
    if model_dir:
        roots.append(Path(model_dir))
    hf_home = os.environ.get("HF_HOME")
    roots.append(Path(hf_home) / "hub" if hf_home else Path.home() / ".cache" / "huggingface" / "hub")

    for root in roots:
        candidate = root / f"models--Systran--faster-whisper-{model_size}"
        if not candidate.is_dir():
            continue
        # A partial download leaves the blob as *.incomplete, so look for the
        # finished file rather than just the folder.
        if any(path.name == "model.bin" for path in candidate.rglob("model.bin")):
            return True
    return False


def expected_download_mb(model_size: str) -> int:
    return _MODEL_SIZES_MB.get(model_size, 500)


@dataclass
class TranscriptionResult:
    """One recognition pass over a speech segment."""

    text: str
    utterance_id: int
    is_final: bool
    language: str
    captured_at: float  # monotonic time of the audio's last sample
    audio_duration_s: float
    processing_s: float
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    is_english: bool = False  # True when Whisper's translate task produced this
    forced: bool = False

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()

    @property
    def realtime_factor(self) -> float:
        if self.audio_duration_s <= 0:
            return 0.0
        return self.processing_s / self.audio_duration_s


class WhisperEngine:
    """Thin, defensive wrapper around `faster_whisper.WhisperModel`."""

    def __init__(self, settings: ASRSettings | None = None) -> None:
        self.settings = settings or ASRSettings()
        self._model: Any = None
        self._device_info: Optional[DeviceInfo] = None
        self._lock = threading.Lock()
        self._loaded_key: tuple = ()
        self._gpu_abandoned = False

    # ------------------------------------------------------------ properties --
    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def device_info(self) -> Optional[DeviceInfo]:
        return self._device_info

    @property
    def device_label(self) -> str:
        return self._device_info.label if self._device_info else "not loaded"

    # ---------------------------------------------------------------- loading --
    def load(self, force: bool = False) -> DeviceInfo:
        """Load (or reload) the model. Raises WhisperEngineError with user-facing text.

        Falls back from CUDA to CPU automatically if GPU initialisation fails -
        a driver mismatch should degrade performance, not break the app.
        """
        with self._lock:
            key = (
                self.settings.model_size,
                self.settings.device,
                self.settings.compute_type,
                self.settings.model_dir,
            )
            if self._model is not None and key == self._loaded_key and not force:
                assert self._device_info is not None
                return self._device_info

            register_cuda_dll_directories()
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise WhisperEngineError(
                    "faster-whisper is not installed.\n"
                    "Install it with:  pip install -r requirements.txt"
                ) from exc

            device_info = detect_device(self.settings.device, self.settings.compute_type)
            threads = self.settings.cpu_threads or cpu_thread_default()

            self._release_locked()
            log.info(
                "Loading Whisper model '%s' on %s (%s)...",
                self.settings.model_size,
                device_info.device,
                device_info.compute_type,
            )
            started = time.monotonic()

            try:
                self._model = self._build_model(WhisperModel, device_info, threads)
            except Exception as exc:
                if device_info.device == "cuda":
                    log.warning("GPU model load failed (%s); retrying on CPU", exc)
                    device_info = detect_device("cpu", "auto")
                    try:
                        self._model = self._build_model(WhisperModel, device_info, threads)
                    except Exception as cpu_exc:
                        raise self._load_error(cpu_exc) from cpu_exc
                else:
                    raise self._load_error(exc) from exc

            self._device_info = device_info
            self._loaded_key = key
            log.info(
                "Whisper model loaded in %.1fs - device: %s",
                time.monotonic() - started,
                device_info.label,
            )
            return device_info

    def _build_model(self, whisper_model_cls: Any, device_info: DeviceInfo, threads: int) -> Any:
        kwargs = {
            "device": device_info.device,
            "compute_type": device_info.compute_type,
            "cpu_threads": threads,
            "num_workers": 1,
        }
        if self.settings.model_dir:
            kwargs["download_root"] = self.settings.model_dir
        return whisper_model_cls(self.settings.model_size, **kwargs)

    @staticmethod
    def _load_error(exc: Exception) -> WhisperEngineError:
        text = str(exc)
        lowered = text.lower()
        if any(word in lowered for word in ("connection", "network", "resolve", "timed out", "ssl", "proxy")):
            hint = (
                "The Whisper model could not be downloaded.\n\n"
                "The first run needs internet access to fetch the model from HuggingFace.\n"
                "Check your connection (or any proxy/firewall) and try again. Once the\n"
                "model is cached the application works fully offline."
            )
        elif "out of memory" in lowered or "cuda" in lowered:
            hint = (
                "The model could not be loaded on the GPU.\n\n"
                "Try a smaller model (small or base), or set Device to CPU in Settings."
            )
        elif "no such file" in lowered or "not found" in lowered:
            hint = (
                "The Whisper model files could not be found.\n\n"
                "Check the model directory in Settings, or clear it to use the default cache."
            )
        else:
            hint = "The Whisper model could not be loaded."
        return WhisperEngineError(f"{hint}\n\nDetails: {text}")

    @staticmethod
    def _is_gpu_runtime_failure(exc: Exception) -> bool:
        text = str(exc).lower()
        return any(
            marker in text
            for marker in ("cublas", "cudnn", "cuda", "gpu", "is not found or cannot be loaded")
        )

    def _recover_on_cpu(self, exc: Exception) -> bool:
        """Reload the model on CPU after a GPU inference failure. Once only."""
        if self._gpu_abandoned or (self._device_info and self._device_info.device != "cuda"):
            log.error("Transcription failed: %s", exc)
            return False
        self._gpu_abandoned = True
        log.error(
            "GPU inference failed (%s). Falling back to CPU - install "
            "requirements-cuda.txt to restore GPU acceleration.",
            exc,
        )
        self.settings.device = "cpu"
        try:
            self.load(force=True)
        except WhisperEngineError as load_exc:
            log.error("CPU fallback also failed: %s", load_exc)
            return False
        return True

    def unload(self) -> None:
        with self._lock:
            self._release_locked()

    def _release_locked(self) -> None:
        if self._model is not None:
            log.debug("Releasing Whisper model")
        self._model = None
        self._loaded_key = ()

    # ----------------------------------------------------------- recognition --
    def transcribe(self, segment: SpeechSegment, task: str = "transcribe") -> Optional[TranscriptionResult]:
        """Recognise one segment. Returns None when there is nothing usable.

        Never raises for ordinary conditions (empty audio, no speech, a short
        chunk of music) - those return None so the pipeline just keeps going.
        """
        if self._model is None:
            raise WhisperEngineError("Whisper model is not loaded")
        if segment.audio.size == 0:
            return None

        audio = np.asarray(segment.audio, dtype=np.float32)
        if not np.isfinite(audio).all():
            audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak < 1e-4:
            log.debug("Skipping silent %.2fs segment", segment.duration_s)
            return None

        beam_size = self.settings.beam_size_final if segment.is_final else self.settings.beam_size_partial
        started = time.monotonic()

        try:
            with self._lock:
                model = self._model
                if model is None:
                    return None
                segments, info = model.transcribe(
                    audio,
                    language=self.settings.language or None,
                    task=task,
                    beam_size=max(1, beam_size),
                    temperature=0.0,
                    condition_on_previous_text=False,  # avoids runaway repetition
                    without_timestamps=True,
                    word_timestamps=False,
                    no_speech_threshold=0.6,
                    log_prob_threshold=-1.0,
                    compression_ratio_threshold=2.4,
                    vad_filter=bool(self.settings.vad_filter and segment.is_final),
                    vad_parameters={"min_silence_duration_ms": 300} if segment.is_final else None,
                )
                pieces: List[str] = []
                logprobs: List[float] = []
                no_speech: List[float] = []
                for item in segments:  # generator: consumed inside the lock
                    pieces.append(item.text)
                    logprobs.append(float(getattr(item, "avg_logprob", 0.0) or 0.0))
                    no_speech.append(float(getattr(item, "no_speech_prob", 0.0) or 0.0))
        except Exception as exc:
            # A GPU can load a model and still fail at inference - typically a
            # missing cuBLAS/cuDNN DLL. Recognising nothing for the rest of the
            # film would be the worst outcome, so drop to CPU and carry on.
            if self._is_gpu_runtime_failure(exc):
                if self._recover_on_cpu(exc):
                    return self.transcribe(segment, task=task)
                return None
            log.error("Transcription failed: %s", exc)
            return None

        elapsed = time.monotonic() - started
        text = clean_transcript("".join(pieces))
        if not text:
            log.debug("No speech recognised in %.2fs of audio", segment.duration_s)
            return None

        avg_logprob = float(np.mean(logprobs)) if logprobs else 0.0
        avg_no_speech = float(np.mean(no_speech)) if no_speech else 0.0

        if avg_no_speech > 0.85 and avg_logprob < -0.9:
            log.debug("Discarding low-confidence result (no_speech=%.2f)", avg_no_speech)
            return None
        if is_hallucination(text):
            log.debug("Discarding known Whisper hallucination")
            return None

        return TranscriptionResult(
            text=text,
            utterance_id=segment.utterance_id,
            is_final=segment.is_final,
            language=str(getattr(info, "language", self.settings.language) or self.settings.language),
            captured_at=segment.captured_at,
            audio_duration_s=segment.duration_s,
            processing_s=elapsed,
            avg_logprob=avg_logprob,
            no_speech_prob=avg_no_speech,
            is_english=(task == "translate"),
            forced=segment.forced,
        )


# --------------------------------------------------------------------------- #
# Text hygiene (module level so tests can exercise it without a model)
# --------------------------------------------------------------------------- #
def clean_transcript(text: str) -> str:
    """Strip non-speech annotations and collapse runaway repetition."""
    cleaned = _BRACKETED.sub("", text or "").strip()
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned or _MUSIC_ONLY.match(cleaned):
        return ""
    return collapse_repetition(cleaned)


def collapse_repetition(text: str, max_repeats: int = 2) -> str:
    """Whisper sometimes loops a phrase; keep at most `max_repeats` copies.

    Handles both space-separated words (English output) and immediately
    repeated substrings (Japanese, which has no spaces).
    """
    words = text.split()
    if len(words) > 3:
        collapsed: List[str] = []
        run = 0
        for word in words:
            if collapsed and word == collapsed[-1]:
                run += 1
                if run >= max_repeats:
                    continue
            else:
                run = 0
            collapsed.append(word)
        text = " ".join(collapsed)

    # Immediately repeated substring, e.g. "はいはいはいはい" -> "はいはい"
    for size in range(1, 13):
        if len(text) < size * 3:
            break
        unit = text[:size]
        repeats = 1
        while text[repeats * size:(repeats + 1) * size] == unit:
            repeats += 1
        if repeats >= 3 and unit.strip():
            remainder = text[repeats * size:]
            text = unit * max_repeats + remainder
            break
    return text.strip()


def is_hallucination(text: str) -> bool:
    """True for stock phrases Whisper emits when there is no real speech."""
    stripped = (text or "").strip()
    if not stripped:
        return True
    normalised = stripped.lower().strip(" 　.。!！?？\"'“”「」")
    if normalised in _HALLUCINATIONS:
        return True
    if stripped in _HALLUCINATIONS:
        return True
    if _MUSIC_ONLY.match(stripped):
        return True
    # A single character of Latin text is never a real subtitle line.
    if len(normalised) <= 1 and normalised.isascii():
        return True
    return False
