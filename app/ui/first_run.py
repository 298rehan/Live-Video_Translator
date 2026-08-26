"""First-run setup.

Shown once, the first time the app starts. Picks a Whisper model, confirms the
Windows playback device that will be captured, and states plainly what does and
does not leave the machine - before anything is recorded.
"""

from __future__ import annotations

import threading
from typing import Optional

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.audio.system_capture import AudioTestResult, default_loopback_device, test_system_audio
from app.config import WHISPER_MODELS, Settings
from app.speech.whisper_engine import expected_download_mb, model_is_cached
from app.ui.icons import make_app_icon
from app.utils.logger import get_logger

log = get_logger(__name__)

_MODEL_NOTES = {
    "tiny": "Fastest, roughly 75 MB. Usable, but it will miss words.",
    "base": "Fast, roughly 145 MB. Better than tiny, still rough on Japanese.",
    "small": "Recommended. Roughly 480 MB. Good Japanese accuracy at real-time speed.",
    "medium": "Most accurate, roughly 1.5 GB. Best with an NVIDIA GPU.",
}


class FirstRunDialog(QDialog):
    """Welcome + minimal setup."""

    _audio_test_done = pyqtSignal(object)

    def __init__(self, settings: Settings, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle("Welcome to LiveTranslate Overlay")
        self.setWindowIcon(make_app_icon())
        self.setMinimumWidth(480)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        title = QLabel("LiveTranslate Overlay")
        title.setStyleSheet("font-size: 18px; font-weight: bold;")
        layout.addWidget(title)

        subtitle = QLabel("Japanese → English")
        subtitle.setStyleSheet("font-size: 14px; color: #6f9fd8;")
        layout.addWidget(subtitle)

        intro = QLabel(
            "Play a Japanese film in any player. This app listens to what Windows is "
            "playing, recognises the Japanese speech, translates it, and shows English "
            "subtitles in a floating overlay. Your video is never uploaded and no audio "
            "is saved."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        form = QFormLayout()

        self.model_combo = QComboBox()
        self.model_combo.addItems(WHISPER_MODELS)
        self.model_combo.setCurrentText(settings.asr.model_size or "small")
        self.model_combo.currentTextChanged.connect(self._on_model_changed)
        form.addRow("Whisper model:", self.model_combo)

        self.model_note = QLabel(_MODEL_NOTES.get(self.model_combo.currentText(), ""))
        self.model_note.setWordWrap(True)
        self.model_note.setStyleSheet("color: #8a8f98; font-size: 11px;")
        form.addRow("", self.model_note)
        self._on_model_changed(self.model_combo.currentText())  # add the download notice

        self.device_label = QLabel("Looking for a playback device…")
        self.device_label.setWordWrap(True)
        form.addRow("System audio:", self.device_label)
        layout.addLayout(form)

        test_row = QHBoxLayout()
        self.test_button = QPushButton("Test Audio")
        self.test_button.clicked.connect(self._run_audio_test)
        self.test_result = QLabel("")
        self.test_result.setWordWrap(True)
        self.test_result.setStyleSheet("color: #8a8f98; font-size: 11px;")
        test_row.addWidget(self.test_button)
        test_row.addWidget(self.test_result, 1)
        layout.addLayout(test_row)

        hint = QLabel(
            "Tip: start something playing (a video, some music) before pressing Test Audio, "
            "so there is sound to capture."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #8a8f98; font-size: 11px;")
        layout.addWidget(hint)

        privacy = QLabel(
            "Privacy: recognition runs locally with faster-whisper. With the default "
            "translation provider nothing leaves this computer at all. If you switch to an "
            "online provider in Settings, only the recognised text is sent - never audio "
            "or video."
        )
        privacy.setWordWrap(True)
        privacy.setStyleSheet("color: #8a8f98; font-size: 11px;")
        layout.addWidget(privacy)

        buttons = QDialogButtonBox()
        buttons.addButton("Get started", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.accepted.connect(self._on_accept)
        layout.addWidget(buttons)

        self._audio_test_done.connect(self._on_audio_test_done)
        self._detect_device()

    # -------------------------------------------------------------- actions --
    def _detect_device(self) -> None:
        try:
            device = default_loopback_device()
        except Exception as exc:
            log.error("Device detection failed: %s", exc)
            device = None
        if device is None:
            self.device_label.setText(
                "No loopback device found. Check that a speaker or headphone output is "
                "enabled in Windows sound settings."
            )
            self.device_label.setStyleSheet("color: #e05252;")
            return
        self.device_label.setText(f"{device.name}\n(Windows default playback device)")
        self.settings.audio.device_index = None  # follow the Windows default

    def _on_model_changed(self, model: str) -> None:
        note = _MODEL_NOTES.get(model, "")
        if not model_is_cached(model, self.settings.asr.model_dir):
            note += (
                f"  Not downloaded yet — the first Start fetches about "
                f"{expected_download_mb(model)} MB."
            )
        self.model_note.setText(note)

    def _run_audio_test(self) -> None:
        self.test_button.setEnabled(False)
        self.test_button.setText("Listening…")
        self.test_result.setText("Capturing 3 seconds of system audio…")

        def worker() -> None:
            self._audio_test_done.emit(test_system_audio(3.0, self.settings.audio))

        threading.Thread(target=worker, name="lt-firstrun-audio", daemon=True).start()

    def _on_audio_test_done(self, result: AudioTestResult) -> None:
        self.test_button.setEnabled(True)
        self.test_button.setText("Test Audio")
        first_line = result.message.splitlines()[0]
        if result.ok:
            self.test_result.setText(first_line)
            self.test_result.setStyleSheet("color: #3ec46d; font-size: 11px;")
        else:
            self.test_result.setText(first_line)
            self.test_result.setStyleSheet("color: #e0a83c; font-size: 11px;")
            QMessageBox.warning(self, "Test Audio", result.message)

    def _on_accept(self) -> None:
        self.settings.asr.model_size = self.model_combo.currentText()
        self.settings.app.first_run_done = True
        self.settings.save()
        self.accept()
