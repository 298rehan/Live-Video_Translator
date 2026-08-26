"""Settings dialog.

Edits a *copy* of the settings and only hands it back on OK, so Cancel really
cancels. The caller (`MainWindow.open_settings`) rebuilds the pipeline with the
returned object.
"""

from __future__ import annotations

import os
from typing import Optional

from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.audio.system_capture import list_loopback_devices
from app.config import (
    OVERLAY_POSITIONS,
    TRANSLATION_PROVIDERS,
    WHISPER_MODELS,
    Settings,
)
from app.utils.device import detect_device
from app.utils.logger import get_logger

log = get_logger(__name__)

_COMPUTE_TYPES = ("auto", "float16", "int8_float16", "int8", "float32")
_DEVICES = ("auto", "cuda", "cpu")

_PROVIDER_BLURB = {
    "whisper": (
        "Offline. Whisper translates the Japanese audio straight to English in a single "
        "pass - the fastest option, and nothing leaves this computer."
    ),
    "google": (
        "Online, no API key. Recognised Japanese TEXT is sent to Google Translate. "
        "Audio and video are never uploaded."
    ),
    "claude": (
        "Online, needs ANTHROPIC_API_KEY in .env. Recognised Japanese TEXT is sent to the "
        "Anthropic API. The most natural output, and the only provider that sees the "
        "previous lines for context. Audio and video are never uploaded."
    ),
}


class SettingsDialog(QDialog):
    """Tabbed editor for every configurable value."""

    def __init__(self, settings: Settings, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.result_settings = settings.clone()
        self.setWindowTitle("Settings")
        self.setMinimumWidth(520)

        layout = QVBoxLayout(self)
        tabs = QTabWidget(self)
        tabs.addTab(self._build_recognition_tab(), "Speech recognition")
        tabs.addTab(self._build_translation_tab(), "Translation")
        tabs.addTab(self._build_subtitle_tab(), "Subtitles")
        tabs.addTab(self._build_audio_tab(), "Audio")
        tabs.addTab(self._build_performance_tab(), "Performance")
        layout.addWidget(tabs)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
            | QDialogButtonBox.StandardButton.RestoreDefaults
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(
            self._restore_defaults
        )
        layout.addWidget(buttons)

    # ------------------------------------------------------------------ tabs --
    def _build_recognition_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        asr = self.result_settings.asr

        self.model_combo = QComboBox()
        self.model_combo.addItems(WHISPER_MODELS)
        self.model_combo.setCurrentText(asr.model_size)
        form.addRow("Model:", self.model_combo)
        form.addRow("", _hint(
            "tiny/base are fastest, medium is the most accurate. 'small' is a good "
            "balance for Japanese on most machines. Models download once on first use."
        ))

        self.language_combo = QComboBox()
        self.language_combo.addItem("Japanese (ja)", "ja")
        self.language_combo.setEnabled(False)  # this build is Japanese-specific
        form.addRow("Language:", self.language_combo)

        self.device_combo = QComboBox()
        self.device_combo.addItems(_DEVICES)
        self.device_combo.setCurrentText(asr.device)
        form.addRow("Device:", self.device_combo)

        self.compute_combo = QComboBox()
        self.compute_combo.addItems(_COMPUTE_TYPES)
        self.compute_combo.setCurrentText(asr.compute_type)
        form.addRow("Compute type:", self.compute_combo)

        detect_row = QHBoxLayout()
        self.detected_label = QLabel("Detected device: press Detect")
        detect_button = QPushButton("Detect")
        detect_button.clicked.connect(self._detect_device)
        detect_row.addWidget(self.detected_label, 1)
        detect_row.addWidget(detect_button)
        form.addRow("", _wrap(detect_row))

        self.threads_spin = QSpinBox()
        self.threads_spin.setRange(0, 32)
        self.threads_spin.setValue(asr.cpu_threads)
        self.threads_spin.setSpecialValueText("auto")
        form.addRow("CPU threads:", self.threads_spin)

        self.vad_checkbox = QCheckBox("Apply Whisper's own VAD to completed utterances")
        self.vad_checkbox.setChecked(asr.vad_filter)
        form.addRow("", self.vad_checkbox)

        dir_row = QHBoxLayout()
        self.model_dir_edit = QLineEdit(asr.model_dir)
        self.model_dir_edit.setPlaceholderText("default HuggingFace cache")
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse_model_dir)
        dir_row.addWidget(self.model_dir_edit, 1)
        dir_row.addWidget(browse)
        form.addRow("Model folder:", _wrap(dir_row))

        self.partial_beam_spin = QSpinBox()
        self.partial_beam_spin.setRange(1, 5)
        self.partial_beam_spin.setValue(asr.beam_size_partial)
        form.addRow("Beam size (in-progress):", self.partial_beam_spin)

        self.final_beam_spin = QSpinBox()
        self.final_beam_spin.setRange(1, 10)
        self.final_beam_spin.setValue(asr.beam_size_final)
        form.addRow("Beam size (final):", self.final_beam_spin)
        return page

    def _build_translation_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        translation = self.result_settings.translation

        self.provider_combo = QComboBox()
        self.provider_combo.addItems(TRANSLATION_PROVIDERS)
        self.provider_combo.setCurrentText(translation.provider)
        self.provider_combo.currentTextChanged.connect(self._on_provider_changed)
        form.addRow("Provider:", self.provider_combo)

        self.provider_blurb = _hint(_PROVIDER_BLURB.get(translation.provider, ""))
        form.addRow("", self.provider_blurb)

        source = QComboBox()
        source.addItem("Japanese (ja)")
        source.setEnabled(False)
        form.addRow("Source:", source)

        target = QComboBox()
        target.addItem("English (en)")
        target.setEnabled(False)
        form.addRow("Target:", target)

        self.context_spin = QSpinBox()
        self.context_spin.setRange(0, 10)
        self.context_spin.setValue(translation.context_lines)
        form.addRow("Context lines:", self.context_spin)

        self.timeout_spin = QDoubleSpinBox()
        self.timeout_spin.setRange(1.0, 60.0)
        self.timeout_spin.setSingleStep(0.5)
        self.timeout_spin.setSuffix(" s")
        self.timeout_spin.setValue(translation.timeout_s)
        form.addRow("Request timeout:", self.timeout_spin)

        self.claude_model_edit = QLineEdit(translation.claude_model)
        form.addRow("Claude model:", self.claude_model_edit)

        self.key_status = _hint("")
        self._refresh_key_status()
        form.addRow("API key:", self.key_status)
        return page

    def _build_subtitle_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        subtitle = self.result_settings.subtitle
        overlay = self.result_settings.overlay

        self.max_lines_spin = QSpinBox()
        self.max_lines_spin.setRange(1, 4)
        self.max_lines_spin.setValue(subtitle.max_lines)
        form.addRow("Maximum lines:", self.max_lines_spin)

        self.max_chars_spin = QSpinBox()
        self.max_chars_spin.setRange(20, 120)
        self.max_chars_spin.setValue(subtitle.max_chars_per_line)
        form.addRow("Characters per line:", self.max_chars_spin)

        self.min_display_spin = QSpinBox()
        self.min_display_spin.setRange(200, 6000)
        self.min_display_spin.setSingleStep(100)
        self.min_display_spin.setSuffix(" ms")
        self.min_display_spin.setValue(subtitle.min_display_ms)
        form.addRow("Minimum display:", self.min_display_spin)

        self.hold_spin = QSpinBox()
        self.hold_spin.setRange(500, 15000)
        self.hold_spin.setSingleStep(100)
        self.hold_spin.setSuffix(" ms")
        self.hold_spin.setValue(subtitle.hold_ms)
        form.addRow("Hold after last update:", self.hold_spin)

        self.per_char_spin = QSpinBox()
        self.per_char_spin.setRange(0, 200)
        self.per_char_spin.setSuffix(" ms")
        self.per_char_spin.setValue(subtitle.ms_per_char)
        form.addRow("Reading time per character:", self.per_char_spin)

        self.font_spin = QSpinBox()
        self.font_spin.setRange(12, 96)
        self.font_spin.setValue(overlay.font_size)
        form.addRow("Font size:", self.font_spin)

        self.bg_spin = QSpinBox()
        self.bg_spin.setRange(0, 100)
        self.bg_spin.setSuffix(" %")
        self.bg_spin.setValue(int(overlay.background_opacity * 100))
        form.addRow("Background opacity:", self.bg_spin)

        self.window_opacity_spin = QSpinBox()
        self.window_opacity_spin.setRange(20, 100)
        self.window_opacity_spin.setSuffix(" %")
        self.window_opacity_spin.setValue(int(overlay.window_opacity * 100))
        form.addRow("Overlay opacity:", self.window_opacity_spin)

        self.overlay_width_spin = QSpinBox()
        self.overlay_width_spin.setRange(320, 7680)
        self.overlay_width_spin.setSingleStep(20)
        self.overlay_width_spin.setSuffix(" px")
        self.overlay_width_spin.setValue(overlay.width)
        form.addRow("Overlay width:", self.overlay_width_spin)

        self.overlay_height_spin = QSpinBox()
        self.overlay_height_spin.setRange(80, 1000)
        self.overlay_height_spin.setSingleStep(10)
        self.overlay_height_spin.setSuffix(" px")
        self.overlay_height_spin.setValue(overlay.height)
        form.addRow("Overlay height:", self.overlay_height_spin)

        self.position_combo = QComboBox()
        self.position_combo.addItems(OVERLAY_POSITIONS)
        self.position_combo.setCurrentText(overlay.position)
        form.addRow("Position:", self.position_combo)

        self.margin_spin = QSpinBox()
        self.margin_spin.setRange(0, 2000)
        self.margin_spin.setSuffix(" px")
        self.margin_spin.setValue(overlay.bottom_margin)
        form.addRow("Edge margin:", self.margin_spin)

        self.click_through_checkbox = QCheckBox("Let clicks pass through to the video underneath")
        self.click_through_checkbox.setChecked(overlay.click_through)
        form.addRow("", self.click_through_checkbox)

        self.show_japanese_checkbox = QCheckBox("Also keep the recognised Japanese (logs only)")
        self.show_japanese_checkbox.setChecked(subtitle.show_japanese)
        form.addRow("", self.show_japanese_checkbox)
        return page

    def _build_audio_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        audio = self.result_settings.audio

        self.device_list = QComboBox()
        self.device_list.addItem("Windows default playback device", None)
        try:
            for device in list_loopback_devices():
                self.device_list.addItem(device.display_name, device.index)
        except Exception as exc:
            log.error("Could not list audio devices: %s", exc)
        if audio.device_index is not None:
            index = self.device_list.findData(audio.device_index)
            if index >= 0:
                self.device_list.setCurrentIndex(index)
        form.addRow("Capture device:", self.device_list)
        form.addRow("", _hint(
            "These are WASAPI loopback devices - they record what Windows plays, "
            "not a microphone."
        ))

        self.chunk_spin = QSpinBox()
        self.chunk_spin.setRange(20, 500)
        self.chunk_spin.setSingleStep(10)
        self.chunk_spin.setSuffix(" ms")
        self.chunk_spin.setValue(audio.chunk_ms)
        form.addRow("Audio chunk size:", self.chunk_spin)

        self.gain_spin = QDoubleSpinBox()
        self.gain_spin.setRange(0.1, 10.0)
        self.gain_spin.setSingleStep(0.1)
        self.gain_spin.setValue(audio.input_gain)
        form.addRow("Input gain:", self.gain_spin)
        form.addRow("", _hint("Raise this only if the movie itself is very quiet."))
        return page

    def _build_performance_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        vad = self.result_settings.vad
        performance = self.result_settings.performance

        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(-80.0, -10.0)
        self.threshold_spin.setSingleStep(1.0)
        self.threshold_spin.setSuffix(" dBFS")
        self.threshold_spin.setValue(vad.threshold_db)
        form.addRow("Speech threshold:", self.threshold_spin)

        self.adaptive_checkbox = QCheckBox("Adapt to the background noise of the film")
        self.adaptive_checkbox.setChecked(vad.adaptive)
        form.addRow("", self.adaptive_checkbox)

        self.min_speech_spin = QSpinBox()
        self.min_speech_spin.setRange(60, 2000)
        self.min_speech_spin.setSingleStep(10)
        self.min_speech_spin.setSuffix(" ms")
        self.min_speech_spin.setValue(vad.min_speech_ms)
        form.addRow("Minimum speech:", self.min_speech_spin)

        self.end_silence_spin = QSpinBox()
        self.end_silence_spin.setRange(150, 3000)
        self.end_silence_spin.setSingleStep(10)
        self.end_silence_spin.setSuffix(" ms")
        self.end_silence_spin.setValue(vad.end_silence_ms)
        form.addRow("Silence ends a line after:", self.end_silence_spin)

        self.partial_spin = QSpinBox()
        self.partial_spin.setRange(250, 3000)
        self.partial_spin.setSingleStep(50)
        self.partial_spin.setSuffix(" ms")
        self.partial_spin.setValue(vad.partial_interval_ms)
        form.addRow("Processing interval:", self.partial_spin)
        form.addRow("", _hint(
            "How often an in-progress sentence is re-recognised. Lower means captions "
            "appear sooner but the CPU works harder."
        ))

        self.max_utterance_spin = QDoubleSpinBox()
        self.max_utterance_spin.setRange(2.0, 30.0)
        self.max_utterance_spin.setSingleStep(0.5)
        self.max_utterance_spin.setSuffix(" s")
        self.max_utterance_spin.setValue(vad.max_utterance_s)
        form.addRow("Maximum utterance:", self.max_utterance_spin)

        self.pre_roll_spin = QSpinBox()
        self.pre_roll_spin.setRange(0, 1500)
        self.pre_roll_spin.setSingleStep(50)
        self.pre_roll_spin.setSuffix(" ms")
        self.pre_roll_spin.setValue(vad.pre_roll_ms)
        form.addRow("Pre-roll:", self.pre_roll_spin)

        self.asr_queue_spin = QSpinBox()
        self.asr_queue_spin.setRange(1, 32)
        self.asr_queue_spin.setValue(performance.asr_queue_size)
        form.addRow("Recognition queue:", self.asr_queue_spin)

        self.translate_queue_spin = QSpinBox()
        self.translate_queue_spin.setRange(1, 64)
        self.translate_queue_spin.setValue(performance.translate_queue_size)
        form.addRow("Translation queue:", self.translate_queue_spin)

        self.log_level_combo = QComboBox()
        self.log_level_combo.addItems(["INFO", "DEBUG", "WARNING", "ERROR"])
        self.log_level_combo.setCurrentText(self.result_settings.app.log_level)
        form.addRow("Log level:", self.log_level_combo)
        form.addRow("", _hint(
            "DEBUG also logs recognised and translated text. Leave it on INFO unless you "
            "are troubleshooting."
        ))
        return page

    # -------------------------------------------------------------- actions --
    def _on_provider_changed(self, provider: str) -> None:
        self.provider_blurb.setText(_PROVIDER_BLURB.get(provider, ""))
        self._refresh_key_status()

    def _refresh_key_status(self) -> None:
        provider = self.provider_combo.currentText()
        if provider != "claude":
            self.key_status.setText("Not required for this provider.")
            return
        if os.environ.get("ANTHROPIC_API_KEY", "").strip():
            self.key_status.setText("ANTHROPIC_API_KEY found in the environment / .env.")
        else:
            self.key_status.setText(
                "ANTHROPIC_API_KEY is NOT set. Copy .env.example to .env, add the key, "
                "and restart the application."
            )

    def _detect_device(self) -> None:
        self.detected_label.setText("Detecting…")
        info = detect_device(self.device_combo.currentText(), self.compute_combo.currentText())
        self.detected_label.setText(f"Device: {info.label} — {info.detail}")

    def _browse_model_dir(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "Whisper model folder", self.model_dir_edit.text())
        if directory:
            self.model_dir_edit.setText(directory)

    def _restore_defaults(self) -> None:
        if (
            QMessageBox.question(
                self,
                "Restore defaults",
                "Reset every setting to its default value?",
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        self.result_settings = Settings()
        self.result_settings.app.first_run_done = True
        self.accept()

    def _on_accept(self) -> None:
        self._collect()
        self.result_settings.validate()
        self.accept()

    def _collect(self) -> None:
        settings = self.result_settings

        asr = settings.asr
        asr.model_size = self.model_combo.currentText()
        asr.device = self.device_combo.currentText()
        asr.compute_type = self.compute_combo.currentText()
        asr.cpu_threads = self.threads_spin.value()
        asr.vad_filter = self.vad_checkbox.isChecked()
        asr.model_dir = self.model_dir_edit.text().strip()
        asr.beam_size_partial = self.partial_beam_spin.value()
        asr.beam_size_final = self.final_beam_spin.value()

        translation = settings.translation
        translation.provider = self.provider_combo.currentText()
        translation.context_lines = self.context_spin.value()
        translation.timeout_s = self.timeout_spin.value()
        translation.claude_model = self.claude_model_edit.text().strip() or "claude-opus-5"

        subtitle = settings.subtitle
        subtitle.max_lines = self.max_lines_spin.value()
        subtitle.max_chars_per_line = self.max_chars_spin.value()
        subtitle.min_display_ms = self.min_display_spin.value()
        subtitle.hold_ms = self.hold_spin.value()
        subtitle.ms_per_char = self.per_char_spin.value()
        subtitle.show_japanese = self.show_japanese_checkbox.isChecked()

        overlay = settings.overlay
        overlay.font_size = self.font_spin.value()
        overlay.background_opacity = self.bg_spin.value() / 100.0
        overlay.window_opacity = self.window_opacity_spin.value() / 100.0
        overlay.width = self.overlay_width_spin.value()
        overlay.height = self.overlay_height_spin.value()
        overlay.position = self.position_combo.currentText()
        overlay.bottom_margin = self.margin_spin.value()
        overlay.click_through = self.click_through_checkbox.isChecked()

        audio = settings.audio
        audio.device_index = self.device_list.currentData()
        audio.device_name = self.device_list.currentText() if audio.device_index is not None else ""
        audio.chunk_ms = self.chunk_spin.value()
        audio.input_gain = self.gain_spin.value()

        vad = settings.vad
        vad.threshold_db = self.threshold_spin.value()
        vad.adaptive = self.adaptive_checkbox.isChecked()
        vad.min_speech_ms = self.min_speech_spin.value()
        vad.end_silence_ms = self.end_silence_spin.value()
        vad.partial_interval_ms = self.partial_spin.value()
        vad.max_utterance_s = self.max_utterance_spin.value()
        vad.pre_roll_ms = self.pre_roll_spin.value()

        performance = settings.performance
        performance.asr_queue_size = self.asr_queue_spin.value()
        performance.translate_queue_size = self.translate_queue_spin.value()

        settings.app.log_level = self.log_level_combo.currentText()


def _hint(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet("color: #8a8f98; font-size: 11px;")
    return label


def _wrap(layout) -> QWidget:
    container = QWidget()
    container.setLayout(layout)
    layout.setContentsMargins(0, 0, 0, 0)
    return container
