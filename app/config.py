"""Typed application configuration with JSON persistence.

Settings live in `%APPDATA%\\LiveTranslateOverlay\\config.json`. The file is
written by the settings dialog and the control panel; anything missing or
invalid falls back to the defaults below rather than raising, so a corrupt or
hand-edited config can never stop the app from starting.

Secrets (API keys) are NOT stored here - they are read from the environment /
`.env` only. See `Settings.api_key_for()`.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from app.utils.logger import get_logger

log = get_logger(__name__)

APP_NAME = "LiveTranslate Overlay"
APP_ID = "LiveTranslateOverlay"

WHISPER_MODELS = ("tiny", "base", "small", "medium")
TRANSLATION_PROVIDERS = ("whisper", "google", "claude")
OVERLAY_POSITIONS = ("bottom", "center", "top", "custom")

# Whisper always resamples to 16 kHz internally; feeding it 16 kHz mono directly
# avoids a redundant conversion.
TARGET_SAMPLE_RATE = 16000


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #
@dataclass
class AudioSettings:
    """Windows system-audio (WASAPI loopback) capture."""

    device_index: Optional[int] = None  # None -> default playback device's loopback
    device_name: str = ""
    chunk_ms: int = 100  # capture callback granularity
    input_gain: float = 1.0  # linear gain applied before VAD/ASR


@dataclass
class VADSettings:
    """Energy-based voice activity detection and utterance segmentation."""

    threshold_db: float = -42.0  # speech floor, dBFS
    adaptive: bool = True  # track the noise floor of the movie's background
    min_speech_ms: int = 250  # ignore blips shorter than this
    end_silence_ms: int = 420  # silence that closes an utterance
    max_utterance_s: float = 12.0  # hard cap so long speech still gets flushed
    pre_roll_ms: int = 300  # audio kept before speech onset (avoids clipped starts)
    partial_interval_ms: int = 700  # how often to emit an in-progress transcription


@dataclass
class ASRSettings:
    """faster-whisper speech recognition."""

    model_size: str = "small"
    device: str = "auto"  # auto | cuda | cpu
    compute_type: str = "auto"  # auto | float16 | int8_float16 | int8 | float32
    language: str = "ja"
    beam_size_partial: int = 1  # greedy for in-progress text -> lowest latency
    beam_size_final: int = 3  # a little search for the committed line
    cpu_threads: int = 0  # 0 -> auto
    model_dir: str = ""  # "" -> default HuggingFace cache
    vad_filter: bool = True  # Whisper's own Silero VAD, applied to final passes


@dataclass
class TranslationSettings:
    """Japanese -> English translation."""

    provider: str = "whisper"  # whisper (offline) | google (online) | claude (online)
    source: str = "ja"
    target: str = "en"
    context_lines: int = 3  # previous lines given to the provider for continuity
    timeout_s: float = 8.0
    claude_model: str = "claude-opus-5"
    online_consent: bool = False  # set once the user accepts the privacy notice


@dataclass
class SubtitleSettings:
    """How long text stays on screen and how it is wrapped."""

    max_lines: int = 2
    max_chars_per_line: int = 46
    min_display_ms: int = 1000  # a line never flashes by faster than this
    hold_ms: int = 2200  # extra time a finished line stays after its last update
    ms_per_char: int = 42  # reading-time allowance
    show_japanese: bool = False  # off by default: English only


@dataclass
class OverlaySettings:
    """Appearance and placement of the always-on-top subtitle window."""

    font_size: int = 30
    background_opacity: float = 0.72  # the dark box behind the text
    window_opacity: float = 1.0  # the whole overlay
    width: int = 1100
    height: int = 170
    position: str = "bottom"  # bottom | center | top | custom
    custom_x: int = -1
    custom_y: int = -1
    bottom_margin: int = 70
    click_through: bool = True  # mouse events pass to the video underneath
    visible: bool = True


@dataclass
class PerformanceSettings:
    """Queue sizing and pacing. Bounded everywhere - see README performance notes."""

    audio_queue_chunks: int = 100  # ~10 s of 100 ms chunks
    asr_queue_size: int = 3
    translate_queue_size: int = 8
    max_partials_in_flight: int = 1  # stale partials are dropped, never queued up


@dataclass
class AppSettings:
    first_run_done: bool = False
    log_level: str = "INFO"
    start_minimised: bool = False
    show_overlay_on_start: bool = True


@dataclass
class Settings:
    audio: AudioSettings = field(default_factory=AudioSettings)
    vad: VADSettings = field(default_factory=VADSettings)
    asr: ASRSettings = field(default_factory=ASRSettings)
    translation: TranslationSettings = field(default_factory=TranslationSettings)
    subtitle: SubtitleSettings = field(default_factory=SubtitleSettings)
    overlay: OverlaySettings = field(default_factory=OverlaySettings)
    performance: PerformanceSettings = field(default_factory=PerformanceSettings)
    app: AppSettings = field(default_factory=AppSettings)

    # ---------------------------------------------------------------- paths --
    @staticmethod
    def config_dir() -> Path:
        base = os.environ.get("APPDATA")
        if base:
            return Path(base) / APP_ID
        return Path.home() / f".{APP_ID.lower()}"

    @staticmethod
    def config_path() -> Path:
        return Settings.config_dir() / "config.json"

    # ----------------------------------------------------------- persistence --
    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        target = path or cls.config_path()
        settings = cls()
        if not target.exists():
            log.info("No config file yet; using defaults (%s)", target)
            return settings
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.error("Config file unreadable (%s); using defaults", exc)
            return settings
        if not isinstance(raw, dict):
            log.error("Config file is not a JSON object; using defaults")
            return settings
        settings._apply(raw)
        settings.validate()
        log.info("Configuration loaded from %s", target)
        return settings

    def save(self, path: Path | None = None) -> bool:
        target = path or self.config_path()
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
            tmp.replace(target)  # atomic on Windows for same-volume replace
            log.debug("Configuration saved to %s", target)
            return True
        except OSError as exc:
            log.error("Could not save configuration: %s", exc)
            return False

    def _apply(self, raw: Dict[str, Any]) -> None:
        """Merge a loaded dict over the dataclass tree, ignoring unknown keys."""
        for section_field in fields(self):
            section = getattr(self, section_field.name)
            if not is_dataclass(section):
                continue
            values = raw.get(section_field.name)
            if not isinstance(values, dict):
                continue
            for value_field in fields(section):
                if value_field.name not in values:
                    continue
                value = values[value_field.name]
                try:
                    setattr(section, value_field.name, _coerce(value, value_field.type))
                except (TypeError, ValueError):
                    log.warning(
                        "Ignoring invalid config value %s.%s=%r",
                        section_field.name,
                        value_field.name,
                        value,
                    )

    # ----------------------------------------------------------- validation --
    def validate(self) -> None:
        """Clamp everything into a workable range. Never raises."""
        if self.asr.model_size not in WHISPER_MODELS:
            log.warning("Unknown model %r; using 'small'", self.asr.model_size)
            self.asr.model_size = "small"
        if self.asr.device not in ("auto", "cuda", "cpu"):
            self.asr.device = "auto"
        if self.translation.provider not in TRANSLATION_PROVIDERS:
            log.warning("Unknown translation provider %r; using 'whisper'", self.translation.provider)
            self.translation.provider = "whisper"
        if self.overlay.position not in OVERLAY_POSITIONS:
            self.overlay.position = "bottom"

        self.audio.chunk_ms = _clamp(self.audio.chunk_ms, 20, 500)
        self.audio.input_gain = _clamp(self.audio.input_gain, 0.1, 10.0)

        self.vad.threshold_db = _clamp(self.vad.threshold_db, -80.0, -10.0)
        self.vad.min_speech_ms = _clamp(self.vad.min_speech_ms, 60, 2000)
        self.vad.end_silence_ms = _clamp(self.vad.end_silence_ms, 150, 3000)
        self.vad.max_utterance_s = _clamp(self.vad.max_utterance_s, 2.0, 30.0)
        self.vad.pre_roll_ms = _clamp(self.vad.pre_roll_ms, 0, 1500)
        self.vad.partial_interval_ms = _clamp(self.vad.partial_interval_ms, 250, 3000)

        self.subtitle.max_lines = _clamp(self.subtitle.max_lines, 1, 4)
        self.subtitle.max_chars_per_line = _clamp(self.subtitle.max_chars_per_line, 20, 120)
        self.subtitle.min_display_ms = _clamp(self.subtitle.min_display_ms, 200, 6000)
        self.subtitle.hold_ms = _clamp(self.subtitle.hold_ms, 500, 15000)
        self.subtitle.ms_per_char = _clamp(self.subtitle.ms_per_char, 0, 200)

        self.overlay.font_size = _clamp(self.overlay.font_size, 12, 96)
        self.overlay.background_opacity = _clamp(self.overlay.background_opacity, 0.0, 1.0)
        self.overlay.window_opacity = _clamp(self.overlay.window_opacity, 0.2, 1.0)
        self.overlay.width = _clamp(self.overlay.width, 320, 7680)
        self.overlay.height = _clamp(self.overlay.height, 80, 1000)
        self.overlay.bottom_margin = _clamp(self.overlay.bottom_margin, 0, 2000)

        self.performance.audio_queue_chunks = _clamp(self.performance.audio_queue_chunks, 10, 1000)
        self.performance.asr_queue_size = _clamp(self.performance.asr_queue_size, 1, 32)
        self.performance.translate_queue_size = _clamp(self.performance.translate_queue_size, 1, 64)

        self.translation.context_lines = _clamp(self.translation.context_lines, 0, 10)
        self.translation.timeout_s = _clamp(self.translation.timeout_s, 1.0, 60.0)

    # ---------------------------------------------------------------- misc --
    @staticmethod
    def api_key_for(provider: str) -> str:
        """API keys come from the environment / .env only - never from config.json."""
        env_var = {"claude": "ANTHROPIC_API_KEY"}.get(provider, "")
        return os.environ.get(env_var, "").strip() if env_var else ""

    def clone(self) -> "Settings":
        """Deep copy, used by the settings dialog so Cancel really cancels."""
        copy = Settings()
        copy._apply(json.loads(json.dumps(asdict(self))))
        return copy


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _clamp(value, low, high):
    try:
        numeric = type(low)(value)
    except (TypeError, ValueError):
        return low
    return max(low, min(high, numeric))


def _coerce(value: Any, annotation: Any) -> Any:
    """Coerce a JSON value to the annotated dataclass field type.

    Annotations arrive as strings because of `from __future__ import annotations`,
    so this matches on the text rather than the type object.
    """
    text = annotation if isinstance(annotation, str) else getattr(annotation, "__name__", str(annotation))
    if "Optional[int]" in text:
        return None if value is None else int(value)
    if text == "bool":
        return bool(value)
    if text == "int":
        return int(value)
    if text == "float":
        return float(value)
    if text == "str":
        return "" if value is None else str(value)
    return value


def load_env_file(path: Path | None = None) -> None:
    """Load `.env` from the project root if python-dotenv is installed.

    Missing file or missing package are both fine - the only thing `.env`
    currently carries is an optional API key for the online providers.
    """
    try:
        from dotenv import load_dotenv
    except ImportError:
        log.debug("python-dotenv not installed; skipping .env")
        return
    env_path = path or (Path(__file__).resolve().parent.parent / ".env")
    if env_path.exists():
        load_dotenv(env_path, override=False)
        log.info("Loaded environment from %s", env_path.name)
