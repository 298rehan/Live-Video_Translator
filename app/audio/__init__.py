"""Windows system-audio capture, resampling and voice activity detection."""

from app.audio.system_capture import (
    AudioCaptureError,
    AudioChunk,
    AudioTestResult,
    LoopbackDevice,
    SystemAudioCapture,
    default_loopback_device,
    list_loopback_devices,
    test_system_audio,
)
from app.audio.vad import SpeechSegment, UtteranceSegmenter

__all__ = [
    "AudioCaptureError",
    "AudioChunk",
    "AudioTestResult",
    "LoopbackDevice",
    "SystemAudioCapture",
    "SpeechSegment",
    "UtteranceSegmenter",
    "default_loopback_device",
    "list_loopback_devices",
    "test_system_audio",
]
