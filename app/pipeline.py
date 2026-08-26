"""The live captioning pipeline.

    system audio -> capture -> VAD/segmenter -> Whisper -> translation -> subtitles

Each stage runs on its own thread and hands work on through a bounded queue, so
a slow recogniser can never block audio capture and the UI thread does no work
beyond drawing. Nothing is written to disk and processed audio is dropped as
soon as a stage is done with it.

Back-pressure policy is deliberate: **partial results are droppable, final
results are not.** If recognition falls behind, stale in-progress guesses are
discarded rather than queued, which keeps the visible caption close to what is
being said instead of drifting further behind.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Deque, List, Optional

from app.audio.system_capture import (
    AudioCaptureError,
    LoopbackDevice,
    SystemAudioCapture,
)
from app.audio.vad import SpeechSegment, UtteranceSegmenter
from app.config import Settings
from app.speech.whisper_engine import (
    TranscriptionResult,
    WhisperEngine,
    WhisperEngineError,
    expected_download_mb,
    model_is_cached,
)
from app.subtitle.subtitle_manager import SubtitleManager, SubtitleState
from app.translation.translator import Translator
from app.utils.logger import get_logger

log = get_logger(__name__)

# Japanese samples for the Test Translation button, with reference English used
# only when the active provider cannot translate text (the offline provider
# translates audio, not text).
SAMPLE_SENTENCES: List[tuple] = [
    ("こんにちは。元気ですか？", "Hello. How are you?"),
    ("今日はどこに行くの？", "Where are we going today?"),
    ("昨日、映画を見に行った。", "I went to see a movie yesterday."),
    ("ちょっと待ってください。", "Hold on a moment, please."),
    ("これは本当に美味しいですね。", "This is really delicious, isn't it?"),
]


class PipelineState(Enum):
    IDLE = "Ready"
    STARTING = "Starting"
    LISTENING = "Listening"
    TRANSCRIBING = "Transcribing"
    TRANSLATING = "Translating"
    PAUSED = "Paused"
    ERROR = "Error"

    @property
    def label(self) -> str:
        return self.value


@dataclass
class SubtitleEvent:
    """A subtitle ready for the overlay."""

    state: SubtitleState
    latency_s: float
    source_text: str = ""
    is_test: bool = False


@dataclass
class PipelineMetrics:
    latency_s: float = 0.0
    realtime_factor: float = 0.0
    audio_level_db: float = -120.0
    dropped_audio_chunks: int = 0
    finals: int = 0
    partials: int = 0


class _SegmentQueue:
    """Bounded work queue where partials are droppable and finals are not."""

    def __init__(self, max_items: int, max_partials: int = 1) -> None:
        self._items: Deque = deque()
        self._max_items = max(1, max_items)
        self._max_partials = max(0, max_partials)
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self.dropped = 0

    def _discard(self, entry) -> None:
        """Remove `entry` by identity.

        `deque.remove()` compares with `==`, and these entries hold NumPy
        arrays - equality on those returns an array, which raises rather than
        yielding a bool. Identity is what we mean anyway.
        """
        for index, candidate in enumerate(self._items):
            if candidate is entry:
                del self._items[index]
                self.dropped += 1
                return

    def put(self, item, is_final: bool) -> None:
        with self._not_empty:
            if not is_final:
                if self._max_partials == 0:
                    return
                # Only the newest in-progress guess is worth working on.
                partials = [entry for entry in self._items if not entry[1]]
                while len(partials) >= self._max_partials:
                    self._discard(partials.pop(0))
            while len(self._items) >= self._max_items:
                # Prefer to sacrifice a partial; only then the oldest final.
                victim = next((entry for entry in self._items if not entry[1]), None)
                if victim is None:
                    victim = self._items[0]
                self._discard(victim)
            self._items.append((item, is_final))
            self._not_empty.notify()

    def get(self, timeout: float = 0.2):
        with self._not_empty:
            if not self._items:
                self._not_empty.wait(timeout)
            if not self._items:
                return None
            item, _ = self._items.popleft()
            return item

    def clear(self) -> None:
        with self._not_empty:
            self._items.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


class TranslationPipeline:
    """Owns every worker thread and the shared state between them."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

        self.capture = SystemAudioCapture(settings.audio, settings.performance)
        self.segmenter = UtteranceSegmenter(settings.vad)
        self.engine = WhisperEngine(settings.asr)
        self.translator = Translator(settings.translation)
        self.subtitles = SubtitleManager(settings.subtitle)

        self._asr_queue = _SegmentQueue(
            settings.performance.asr_queue_size, settings.performance.max_partials_in_flight
        )
        self._translate_queue = _SegmentQueue(settings.performance.translate_queue_size, 1)

        self._threads: List[threading.Thread] = []
        self._running = threading.Event()
        self._starting = threading.Event()
        self._paused = threading.Event()
        self._state = PipelineState.IDLE
        self._state_lock = threading.Lock()
        self._metrics = PipelineMetrics()
        self._latency_samples: Deque[float] = deque(maxlen=20)
        self._test_utterance_id = -1

        # Callbacks - assigned by the UI; all are invoked from worker threads.
        self.on_state: Optional[Callable[[PipelineState, str], None]] = None
        self.on_subtitle: Optional[Callable[[SubtitleEvent], None]] = None
        self.on_error: Optional[Callable[[str, str], None]] = None
        self.on_metrics: Optional[Callable[[PipelineMetrics], None]] = None

    # ------------------------------------------------------------ properties --
    @property
    def state(self) -> PipelineState:
        return self._state

    @property
    def is_running(self) -> bool:
        return self._running.is_set()

    @property
    def is_paused(self) -> bool:
        return self._paused.is_set()

    @property
    def is_starting(self) -> bool:
        """True while `start()` is loading the model / opening the device."""
        return self._starting.is_set()

    @property
    def metrics(self) -> PipelineMetrics:
        return self._metrics

    @property
    def device(self) -> Optional[LoopbackDevice]:
        return self.capture.device

    # --------------------------------------------------------------- control --
    def preload_model(self) -> str:
        """Load the Whisper model up front so Start is instant. Blocking."""
        info = self.engine.load()
        return info.label

    def start(self) -> None:
        """Start capture and all workers. Raises with a user-facing message."""
        # Model loading takes seconds, so Start stays clickable unless we latch
        # here - two concurrent starts would open the device twice.
        if self._running.is_set() or self._starting.is_set():
            return
        self._starting.set()
        try:
            self._start_locked()
        finally:
            self._starting.clear()

    def _start_locked(self) -> None:
        model = self.settings.asr.model_size
        if model_is_cached(model, self.settings.asr.model_dir):
            self._set_state(PipelineState.STARTING, f"Loading the '{model}' Whisper model…")
        else:
            # First use of a model. This can take minutes on a slow connection,
            # and without saying so the UI just looks frozen.
            self._set_state(
                PipelineState.STARTING,
                f"Downloading the '{model}' model (~{expected_download_mb(model)} MB). "
                "This happens once — later starts are quick.",
            )
            log.info("Whisper model '%s' is not cached yet; downloading it now", model)
        try:
            device_info = self.engine.load()
        except WhisperEngineError as exc:
            self._set_state(PipelineState.ERROR, "Whisper model could not be loaded")
            self._report_error("Speech recognition", str(exc))
            raise

        ready, reason = self.translator.check_ready()
        if not ready:
            self._set_state(PipelineState.ERROR, "Translation provider unavailable")
            self._report_error("Translation", reason)
            raise RuntimeError(reason)

        self._set_state(PipelineState.STARTING, "Opening system audio...")
        try:
            device = self.capture.start()
        except AudioCaptureError as exc:
            self._set_state(PipelineState.ERROR, "Audio capture failed")
            self._report_error("Audio capture", str(exc))
            raise

        self.segmenter.reset()
        self.translator.reset_context()
        self._asr_queue.clear()
        self._translate_queue.clear()
        self._latency_samples.clear()
        self._metrics = PipelineMetrics()

        self._running.set()
        self._paused.clear()
        self._threads = [
            threading.Thread(target=self._segment_loop, name="lt-segmenter", daemon=True),
            threading.Thread(target=self._asr_loop, name="lt-asr", daemon=True),
            threading.Thread(target=self._translate_loop, name="lt-translate", daemon=True),
        ]
        for thread in self._threads:
            thread.start()

        log.info(
            "Pipeline started - device: %s, model: %s on %s, translation: %s",
            device.name,
            self.settings.asr.model_size,
            device_info.label,
            self.translator.provider_name,
        )
        self._set_state(PipelineState.LISTENING, "Listening to system audio")

    def stop(self) -> None:
        if not self._running.is_set() and not self._threads:
            return
        log.info("Stopping pipeline")
        self._running.clear()
        self._paused.clear()
        self.capture.stop()
        for thread in self._threads:
            thread.join(timeout=3.0)
        self._threads = []
        self._asr_queue.clear()
        self._translate_queue.clear()
        self.segmenter.reset()
        self._set_state(PipelineState.IDLE, "Stopped")

    def pause(self) -> None:
        """Stop processing but keep the stream and the loaded model."""
        if not self._running.is_set() or self._paused.is_set():
            return
        self._paused.set()
        self._asr_queue.clear()
        self._translate_queue.clear()
        self.segmenter.reset()
        self._set_state(PipelineState.PAUSED, "Paused")
        log.info("Pipeline paused")

    def resume(self) -> None:
        if not self._running.is_set() or not self._paused.is_set():
            return
        self._paused.clear()
        self.segmenter.reset()
        self._set_state(PipelineState.LISTENING, "Listening to system audio")
        log.info("Pipeline resumed")

    def shutdown(self) -> None:
        self.stop()
        self.translator.close()
        self.engine.unload()

    def clear_subtitles(self) -> None:
        state = self.subtitles.clear()
        self._emit_subtitle(SubtitleEvent(state=state, latency_s=0.0))

    def tick(self) -> None:
        """Called by the UI timer: expire subtitles and refresh metrics."""
        state = self.subtitles.tick()
        if state is not None:
            self._emit_subtitle(SubtitleEvent(state=state, latency_s=0.0))
        if self._running.is_set():
            self._metrics.audio_level_db = self.capture.level_db
            self._metrics.dropped_audio_chunks = self.capture.dropped_chunks
            if self.on_metrics:
                try:
                    self.on_metrics(self._metrics)
                except Exception:
                    pass

    # ------------------------------------------------------------- test mode --
    def run_test_translation(self, index: int = 0) -> None:
        """Push a sample Japanese sentence through translation and the overlay.

        Exercises translation, subtitle timing and the overlay without needing
        a video playing. Runs on a worker thread so the UI stays responsive.
        """
        japanese, reference = SAMPLE_SENTENCES[index % len(SAMPLE_SENTENCES)]

        def worker() -> None:
            self._set_state(PipelineState.TRANSLATING, "Translating sample text")
            started = time.monotonic()
            english = reference
            if not self.translator.wants_whisper_translation:
                result = self.translator.translate(japanese)
                if result is not None:
                    english = result.text
                else:
                    log.warning("Sample translation failed; showing the reference translation")
            else:
                log.info(
                    "Offline provider translates audio rather than text - "
                    "showing the reference translation for the sample"
                )
            self._test_utterance_id -= 1
            state = self.subtitles.update(
                english, utterance_id=self._test_utterance_id, is_final=True, source_text=japanese
            )
            if state is not None:
                self._emit_subtitle(
                    SubtitleEvent(
                        state=state,
                        latency_s=time.monotonic() - started,
                        source_text=japanese,
                        is_test=True,
                    )
                )
            self._set_state(
                PipelineState.LISTENING if self._running.is_set() else PipelineState.IDLE,
                "Test translation complete",
            )

        threading.Thread(target=worker, name="lt-test", daemon=True).start()

    # ------------------------------------------------------------- internals --
    def _segment_loop(self) -> None:
        """Pull captured audio, gate it, and queue utterances for recognition."""
        log.debug("Segmenter thread started")
        while self._running.is_set():
            chunk = self.capture.read(timeout=0.2)
            if chunk is None:
                continue
            if self._paused.is_set():
                continue
            try:
                segments = self.segmenter.process(chunk.samples, chunk.captured_at)
                for segment in segments:
                    self._asr_queue.put(segment, segment.is_final)
            except Exception as exc:
                # If this thread dies, captions stop for the rest of the film -
                # log and keep going rather than taking the pipeline with us.
                log.error("Segmentation failed: %s", exc)
                continue
        # Flush whatever was mid-sentence when the user pressed Stop.
        for segment in self.segmenter.flush():
            self._asr_queue.put(segment, True)
        log.debug("Segmenter thread stopped")

    def _asr_loop(self) -> None:
        log.debug("Recognition thread started")
        while self._running.is_set():
            segment: Optional[SpeechSegment] = self._asr_queue.get(timeout=0.2)
            if segment is None:
                continue
            if self._paused.is_set():
                continue
            # Re-read the task every pass. If an online provider dies and the
            # translator falls back to the offline one, Whisper has to switch
            # to its `translate` task - otherwise it keeps emitting Japanese
            # and the pass-through provider would show it as the "translation".
            task = "translate" if self.translator.wants_whisper_translation else "transcribe"
            if segment.is_final:
                self._set_state(PipelineState.TRANSCRIBING, "")
            try:
                result = self.engine.transcribe(segment, task=task)
            except WhisperEngineError as exc:
                log.error("Recognition error: %s", exc)
                self._report_error("Speech recognition", str(exc))
                continue
            except Exception as exc:
                log.error("Unexpected recognition failure: %s", exc)
                continue
            finally:
                # Release the audio as soon as it has been recognised.
                segment.audio = segment.audio[:0]

            if result is None:
                if segment.is_final:
                    self._back_to_listening()
                continue

            if result.audio_duration_s > 0:
                self._metrics.realtime_factor = result.realtime_factor
            self._translate_queue.put(result, result.is_final)
        log.debug("Recognition thread stopped")

    def _translate_loop(self) -> None:
        log.debug("Translation thread started")
        while self._running.is_set():
            result: Optional[TranscriptionResult] = self._translate_queue.get(timeout=0.2)
            if result is None:
                continue
            if self._paused.is_set():
                continue

            # `is_english` records what Whisper actually produced for *this*
            # result, which is what matters if the provider changed mid-flight.
            if result.is_english:
                english = result.text
                source = ""
            elif self.translator.wants_whisper_translation:
                # Japanese text recognised just before an offline fallback took
                # effect. There is now nothing that can translate text, and
                # showing the Japanese would be worse than showing nothing; the
                # next recognition pass emits English directly.
                log.debug("Discarding a Japanese line stranded by the provider fallback")
                self._back_to_listening()
                continue
            else:
                if result.is_final:
                    self._set_state(PipelineState.TRANSLATING, "")
                translation = self.translator.translate(result.text)
                if translation is None:
                    if self.translator.last_error:
                        self._report_error("Translation", self.translator.last_error)
                    self._back_to_listening()
                    continue
                english = translation.text
                source = result.text

            state = self.subtitles.update(
                english,
                utterance_id=result.utterance_id,
                is_final=result.is_final,
                source_text=source,
            )
            latency = max(0.0, time.monotonic() - result.captured_at)
            if result.is_final:
                self._latency_samples.append(latency)
                self._metrics.finals += 1
                self._metrics.latency_s = sum(self._latency_samples) / len(self._latency_samples)
            else:
                self._metrics.partials += 1

            if state is not None:
                log.debug("Subtitle updated (%s, %.2fs latency)",
                          "final" if result.is_final else "partial", latency)
                self._emit_subtitle(
                    SubtitleEvent(state=state, latency_s=latency, source_text=source)
                )
            self._back_to_listening()
        log.debug("Translation thread stopped")

    # --------------------------------------------------------------- signals --
    def _back_to_listening(self) -> None:
        """Return to Listening, unless the user paused while we were working."""
        if self._running.is_set() and not self._paused.is_set():
            self._set_state(PipelineState.LISTENING, "")

    def _set_state(self, state: PipelineState, detail: str) -> None:
        with self._state_lock:
            if state == self._state and not detail:
                return
            self._state = state
        if self.on_state:
            try:
                self.on_state(state, detail)
            except Exception:
                pass

    def _emit_subtitle(self, event: SubtitleEvent) -> None:
        if self.on_subtitle:
            try:
                self.on_subtitle(event)
            except Exception as exc:
                log.error("Subtitle callback failed: %s", exc)

    def _report_error(self, source: str, message: str) -> None:
        # A failing provider fails on every line; report each distinct problem
        # once so the user gets one dialog, not one per sentence.
        signature = (source, message)
        if signature == getattr(self, "_last_reported_error", None):
            return
        self._last_reported_error = signature
        if self.on_error:
            try:
                self.on_error(source, message)
            except Exception:
                pass
