"""Windows system-audio (WASAPI loopback) capture.

This records what Windows is *playing* - Chrome, Edge, Firefox, VLC, Windows
Media Player, anything routed to the default playback device - not a
microphone. No video file is ever opened, and nothing is written to disk.

Implementation notes
--------------------
PyAudioWPatch is a PyAudio fork whose PortAudio build exposes WASAPI loopback
devices as ordinary input devices, which is the most dependable way to do this
on Windows without shipping a native component.

Audio arrives on PortAudio's callback thread. That thread must never block, so
it only downmixes, resamples and hands a chunk to a bounded queue; when the
queue is full the oldest chunk is dropped. A dropped chunk costs a few words;
a blocked callback would glitch the user's actual movie playback.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, List, Optional

import numpy as np

from app.config import TARGET_SAMPLE_RATE, AudioSettings, PerformanceSettings
from app.audio.resampler import Resampler, downmix_to_mono, rms_dbfs
from app.utils.logger import get_logger

log = get_logger(__name__)


class AudioCaptureError(RuntimeError):
    """Raised when loopback capture cannot be initialised or has failed."""


@dataclass(frozen=True)
class LoopbackDevice:
    index: int
    name: str
    channels: int
    sample_rate: int
    is_default: bool

    @property
    def display_name(self) -> str:
        suffix = "  (default)" if self.is_default else ""
        return f"{self.name}{suffix}"


@dataclass
class AudioChunk:
    """Mono 16 kHz float32 audio plus the wall-clock time its last sample arrived."""

    samples: np.ndarray
    captured_at: float

    @property
    def duration_s(self) -> float:
        return len(self.samples) / float(TARGET_SAMPLE_RATE)


def _import_pyaudio() -> Any:
    try:
        import pyaudiowpatch as pyaudio  # type: ignore
    except ImportError as exc:
        raise AudioCaptureError(
            "PyAudioWPatch is not installed, so Windows system audio cannot be captured.\n"
            "Install it with:  pip install PyAudioWPatch"
        ) from exc
    return pyaudio


def list_loopback_devices() -> List[LoopbackDevice]:
    """Enumerate WASAPI loopback devices. Returns [] if WASAPI is unavailable."""
    pyaudio = _import_pyaudio()
    devices: List[LoopbackDevice] = []
    audio = None
    try:
        audio = pyaudio.PyAudio()
        try:
            wasapi = audio.get_host_api_info_by_type(pyaudio.paWASAPI)
        except OSError:
            log.error("WASAPI host API not available on this system")
            return []
        default_output_index = wasapi.get("defaultOutputDevice", -1)
        default_name = ""
        if default_output_index is not None and default_output_index >= 0:
            try:
                default_name = audio.get_device_info_by_index(default_output_index)["name"]
            except OSError:
                default_name = ""

        for info in audio.get_loopback_device_info_generator():
            name = str(info["name"])
            # Loopback device names are the playback device name with a suffix.
            is_default = bool(default_name) and default_name in name
            devices.append(
                LoopbackDevice(
                    index=int(info["index"]),
                    name=name,
                    channels=max(1, int(info["maxInputChannels"])),
                    sample_rate=int(info["defaultSampleRate"]),
                    is_default=is_default,
                )
            )
    except Exception as exc:  # pragma: no cover - hardware dependent
        log.error("Could not enumerate loopback devices: %s", exc)
    finally:
        if audio is not None:
            audio.terminate()

    if devices and not any(d.is_default for d in devices):
        devices[0] = LoopbackDevice(**{**devices[0].__dict__, "is_default": True})
    return devices


def default_loopback_device() -> Optional[LoopbackDevice]:
    devices = list_loopback_devices()
    if not devices:
        return None
    for device in devices:
        if device.is_default:
            return device
    return devices[0]


def resolve_device(settings: AudioSettings) -> LoopbackDevice:
    """Pick the configured device, falling back to the Windows default."""
    devices = list_loopback_devices()
    if not devices:
        raise AudioCaptureError(
            "No Windows audio loopback device was found.\n\n"
            "Things to check:\n"
            "  - A playback device (speakers or headphones) must be enabled and set as default.\n"
            "  - Open Settings > System > Sound and confirm an output device is active.\n"
            "  - If you use exclusive-mode audio software (ASIO, some DAWs), close it and retry."
        )
    if settings.device_index is not None:
        for device in devices:
            if device.index == settings.device_index:
                return device
        log.warning(
            "Configured audio device #%s is gone; falling back to the default playback device",
            settings.device_index,
        )
    if settings.device_name:
        for device in devices:
            if device.name == settings.device_name:
                return device
    for device in devices:
        if device.is_default:
            return device
    return devices[0]


class SystemAudioCapture:
    """Captures system playback audio as mono 16 kHz float32 chunks.

    Use `start()` / `stop()` and pull with `read()`. All conversion happens on
    the audio callback thread; consumers only ever see 16 kHz mono.
    """

    def __init__(
        self,
        audio_settings: AudioSettings | None = None,
        performance: PerformanceSettings | None = None,
    ) -> None:
        self.settings = audio_settings or AudioSettings()
        self.performance = performance or PerformanceSettings()
        self.queue: "queue.Queue[AudioChunk]" = queue.Queue(
            maxsize=self.performance.audio_queue_chunks
        )

        self._pyaudio: Any = None
        self._stream: Any = None
        self._resampler: Optional[Resampler] = None
        self._device: Optional[LoopbackDevice] = None
        self._channels = 2
        self._dtype = np.float32
        self._scale = 1.0
        self._running = threading.Event()
        self._lock = threading.Lock()

        self._level_db = -120.0
        self._dropped_chunks = 0
        self._total_chunks = 0
        self._last_error: Optional[str] = None

    # ------------------------------------------------------------- lifecycle --
    @property
    def is_running(self) -> bool:
        return self._running.is_set()

    @property
    def device(self) -> Optional[LoopbackDevice]:
        return self._device

    @property
    def level_db(self) -> float:
        """Most recent chunk level in dBFS - drives the audio meter in the UI."""
        return self._level_db

    @property
    def dropped_chunks(self) -> int:
        return self._dropped_chunks

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def start(self) -> LoopbackDevice:
        """Open the loopback stream. Raises AudioCaptureError with user-facing text."""
        with self._lock:
            if self._running.is_set():
                assert self._device is not None
                return self._device

            pyaudio = _import_pyaudio()
            device = resolve_device(self.settings)

            try:
                self._pyaudio = pyaudio.PyAudio()
            except Exception as exc:
                raise AudioCaptureError(f"Could not initialise the Windows audio system: {exc}") from exc

            self._device = device
            self._channels = device.channels
            self._resampler = Resampler(device.sample_rate, TARGET_SAMPLE_RATE)
            frames_per_buffer = max(
                64, int(device.sample_rate * self.settings.chunk_ms / 1000.0)
            )

            # WASAPI shared mode normally mixes in float32; int16 is the fallback
            # for drivers that refuse it.
            attempts = (
                (pyaudio.paFloat32, np.float32, 1.0),
                (pyaudio.paInt16, np.int16, 1.0 / 32768.0),
            )
            last_exc: Optional[Exception] = None
            for pa_format, dtype, scale in attempts:
                try:
                    self._dtype = dtype
                    self._scale = scale
                    self._stream = self._pyaudio.open(
                        format=pa_format,
                        channels=device.channels,
                        rate=device.sample_rate,
                        frames_per_buffer=frames_per_buffer,
                        input=True,
                        input_device_index=device.index,
                        stream_callback=self._callback,
                    )
                    break
                except Exception as exc:  # try the next sample format
                    last_exc = exc
                    self._stream = None
                    log.debug("Loopback open failed with format %s: %s", pa_format, exc)

            if self._stream is None:
                self._cleanup_locked()
                raise AudioCaptureError(
                    f"Could not open loopback capture on '{device.name}'.\n\n"
                    f"Reason: {last_exc}\n\n"
                    "Things to check:\n"
                    "  - Another application may be holding the device in exclusive mode.\n"
                    "  - Try selecting a different output device in Windows sound settings.\n"
                    "  - Disable 'Allow applications to take exclusive control' for the device."
                )

            self._drain()
            self._dropped_chunks = 0
            self._total_chunks = 0
            self._last_error = None
            self._running.set()
            try:
                self._stream.start_stream()
            except Exception as exc:
                self._running.clear()
                self._cleanup_locked()
                raise AudioCaptureError(f"Could not start the loopback stream: {exc}") from exc

            log.info(
                "Audio capture started on '%s' (%d Hz, %d ch -> %d Hz mono)",
                device.name,
                device.sample_rate,
                device.channels,
                TARGET_SAMPLE_RATE,
            )
            return device

    def stop(self) -> None:
        with self._lock:
            if not self._running.is_set() and self._stream is None:
                return
            self._running.clear()
            self._cleanup_locked()
            self._drain()
            log.info(
                "Audio capture stopped (%d chunks captured, %d dropped)",
                self._total_chunks,
                self._dropped_chunks,
            )

    def _cleanup_locked(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop_stream()
            except Exception:
                pass
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._pyaudio is not None:
            try:
                self._pyaudio.terminate()
            except Exception:
                pass
            self._pyaudio = None
        self._level_db = -120.0

    # ---------------------------------------------------------------- stream --
    def _callback(self, in_data, frame_count, time_info, status):  # noqa: ANN001
        """PortAudio callback. Must stay non-blocking and allocation-light."""
        try:
            import pyaudiowpatch as pyaudio  # already imported; cheap lookup

            if not self._running.is_set() or not in_data:
                return (None, pyaudio.paContinue)

            raw = np.frombuffer(in_data, dtype=self._dtype)
            if self._scale != 1.0:
                mono = downmix_to_mono(raw.astype(np.float32) * self._scale, self._channels)
            else:
                mono = downmix_to_mono(raw, self._channels)

            if self.settings.input_gain != 1.0:
                mono = mono * float(self.settings.input_gain)

            assert self._resampler is not None
            resampled = self._resampler.process(mono)
            if resampled.size == 0:
                return (None, pyaudio.paContinue)

            self._level_db = rms_dbfs(resampled)
            self._total_chunks += 1
            chunk = AudioChunk(samples=resampled, captured_at=time.monotonic())

            try:
                self.queue.put_nowait(chunk)
            except queue.Full:
                # Consumer is behind: drop the oldest chunk to bound latency.
                try:
                    self.queue.get_nowait()
                    self.queue.put_nowait(chunk)
                except queue.Empty:
                    pass
                except queue.Full:
                    pass
                self._dropped_chunks += 1
                if self._dropped_chunks % 50 == 1:
                    log.warning(
                        "Audio buffer overflow - recognition is behind real time "
                        "(%d chunks dropped). Try a smaller Whisper model.",
                        self._dropped_chunks,
                    )
            return (None, pyaudio.paContinue)
        except Exception as exc:  # never let an exception escape into PortAudio
            self._last_error = str(exc)
            log.error("Audio capture callback failed: %s", exc)
            return (None, 1)  # paComplete

    # ------------------------------------------------------------- consuming --
    def read(self, timeout: float = 0.2) -> Optional[AudioChunk]:
        """Pop the next chunk, or None if none arrived within `timeout`."""
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def _drain(self) -> None:
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                return

    def __enter__(self) -> "SystemAudioCapture":
        self.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()


@dataclass
class AudioTestResult:
    ok: bool
    message: str
    peak_db: float = -120.0
    rms_db: float = -120.0
    device_name: str = ""


def test_system_audio(seconds: float = 3.0, audio_settings: AudioSettings | None = None) -> AudioTestResult:
    """Record briefly and report whether any sound is actually coming through.

    Backs the 'Test Audio' button so the user can confirm loopback works before
    starting a movie. Captured audio is discarded immediately.
    """
    capture = SystemAudioCapture(audio_settings)
    try:
        device = capture.start()
    except AudioCaptureError as exc:
        return AudioTestResult(ok=False, message=str(exc))

    peak = 0.0
    collected: List[np.ndarray] = []
    deadline = time.monotonic() + max(0.5, seconds)
    try:
        while time.monotonic() < deadline:
            chunk = capture.read(timeout=0.3)
            if chunk is None or chunk.samples.size == 0:
                continue
            collected.append(chunk.samples)
            peak = max(peak, float(np.max(np.abs(chunk.samples))))
    finally:
        capture.stop()

    if not collected:
        return AudioTestResult(
            ok=False,
            message=(
                "The loopback device opened but delivered no audio at all.\n"
                "Make sure sound is actually playing on the default output device."
            ),
            device_name=device.name,
        )

    audio = np.concatenate(collected)
    rms_db = rms_dbfs(audio)
    peak_db = 20.0 * float(np.log10(peak)) if peak > 1e-6 else -120.0

    if peak_db < -55.0:
        return AudioTestResult(
            ok=False,
            message=(
                f"Captured {len(audio) / TARGET_SAMPLE_RATE:.1f}s from '{device.name}', "
                f"but it was essentially silent (peak {peak_db:.1f} dBFS).\n\n"
                "Play a video or some music and run the test again. Also check that the\n"
                "audio is going to the default Windows playback device."
            ),
            peak_db=peak_db,
            rms_db=rms_db,
            device_name=device.name,
        )

    return AudioTestResult(
        ok=True,
        message=(
            f"System audio is being captured from '{device.name}'.\n"
            f"Peak {peak_db:.1f} dBFS, average {rms_db:.1f} dBFS over "
            f"{len(audio) / TARGET_SAMPLE_RATE:.1f}s."
        ),
        peak_db=peak_db,
        rms_db=rms_db,
        device_name=device.name,
    )
