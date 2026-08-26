"""The control panel window.

Small by design - it is meant to sit out of the way while a movie plays. It
owns the pipeline, the overlay and the tray icon, and marshals everything the
worker threads produce onto the GUI thread via Qt signals (touching widgets
from a worker thread is the classic way to make Qt crash).
"""

from __future__ import annotations

import threading
from typing import Optional

from PyQt6.QtCore import QObject, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QCloseEvent, QFont
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from app.audio.system_capture import AudioTestResult, test_system_audio
from app.config import OVERLAY_POSITIONS, WHISPER_MODELS, Settings
from app.pipeline import PipelineMetrics, PipelineState, SubtitleEvent, TranslationPipeline
from app.speech.whisper_engine import expected_download_mb, model_is_cached
from app.ui.icons import make_app_icon
from app.ui.overlay import SubtitleOverlay
from app.ui.settings import SettingsDialog
from app.ui.tray import TrayIcon
from app.utils.logger import get_logger, memory_handler, setup_logging

log = get_logger(__name__)

_STATE_COLOURS = {
    PipelineState.IDLE: "#8a8f98",
    PipelineState.STARTING: "#e0a83c",
    PipelineState.LISTENING: "#3ec46d",
    PipelineState.TRANSCRIBING: "#3ea0c4",
    PipelineState.TRANSLATING: "#8f6fe0",
    PipelineState.PAUSED: "#e0a83c",
    PipelineState.ERROR: "#e05252",
}


class SignalBridge(QObject):
    """Carries worker-thread events onto the GUI thread."""

    state_changed = pyqtSignal(object, str)
    subtitle_ready = pyqtSignal(object)
    error_raised = pyqtSignal(str, str)
    metrics_updated = pyqtSignal(object)
    log_line = pyqtSignal(str)
    audio_test_done = pyqtSignal(object)


class MainWindow(QMainWindow):
    """LiveTranslate Overlay control panel."""

    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self.settings = settings
        self.bridge = SignalBridge()

        self.pipeline = TranslationPipeline(settings)
        self.overlay = SubtitleOverlay(settings.overlay)

        self.setWindowTitle("LiveTranslate Overlay")
        self.setWindowIcon(make_app_icon())
        self.setMinimumWidth(430)

        self._build_ui()
        self._connect_signals()

        self.tray = TrayIcon(self)
        self.tray.show()

        self._tick_timer = QTimer(self)
        self._tick_timer.setInterval(200)
        self._tick_timer.timeout.connect(self._on_tick)
        self._tick_timer.start()

        if settings.app.show_overlay_on_start and settings.overlay.visible:
            self.overlay.show()

        self._set_state(PipelineState.IDLE, "Ready")
        self._update_controls()
        self._refresh_device_label()

    # -------------------------------------------------------------------- UI --
    def _build_ui(self) -> None:
        central = QWidget(self)
        root = QVBoxLayout(central)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        root.addWidget(self._build_header())
        root.addWidget(self._build_status_box())
        root.addWidget(self._build_controls_box())
        root.addWidget(self._build_appearance_box())
        root.addWidget(self._build_log_box(), 1)

        self.setCentralWidget(central)

    def _build_header(self) -> QWidget:
        header = QWidget(self)
        layout = QVBoxLayout(header)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        title = QLabel("LiveTranslate Overlay")
        title_font = QFont()
        title_font.setPointSize(13)
        title_font.setBold(True)
        title.setFont(title_font)
        layout.addWidget(title)

        subtitle = QLabel("Japanese → English   •   live captions from system audio")
        subtitle.setStyleSheet("color: #8a8f98;")
        layout.addWidget(subtitle)
        return header

    def _build_status_box(self) -> QGroupBox:
        box = QGroupBox("Status")
        layout = QVBoxLayout(box)

        status_row = QHBoxLayout()
        self.status_dot = QLabel("●")
        self.status_dot.setStyleSheet("color: #8a8f98; font-size: 16px;")
        self.status_label = QLabel("Ready")
        status_font = QFont()
        status_font.setBold(True)
        self.status_label.setFont(status_font)
        status_row.addWidget(self.status_dot)
        status_row.addWidget(self.status_label)
        status_row.addStretch(1)
        self.latency_label = QLabel("Latency: —")
        self.latency_label.setStyleSheet("color: #8a8f98;")
        status_row.addWidget(self.latency_label)
        layout.addLayout(status_row)

        self.detail_label = QLabel("")
        self.detail_label.setStyleSheet("color: #8a8f98;")
        self.detail_label.setWordWrap(True)
        layout.addWidget(self.detail_label)

        meter_row = QHBoxLayout()
        meter_row.addWidget(QLabel("Audio"))
        self.level_meter = QProgressBar()
        self.level_meter.setRange(0, 100)
        self.level_meter.setValue(0)
        self.level_meter.setTextVisible(False)
        self.level_meter.setFixedHeight(10)
        meter_row.addWidget(self.level_meter, 1)
        layout.addLayout(meter_row)

        self.device_label = QLabel("Device: —")
        self.device_label.setStyleSheet("color: #8a8f98;")
        self.device_label.setWordWrap(True)
        layout.addWidget(self.device_label)
        return box

    def _build_controls_box(self) -> QGroupBox:
        box = QGroupBox("Controls")
        layout = QVBoxLayout(box)

        buttons = QHBoxLayout()
        self.start_button = QPushButton("Start Translation")
        self.start_button.clicked.connect(self.start_translation)
        self.pause_button = QPushButton("Pause")
        self.pause_button.clicked.connect(self.toggle_pause)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop_translation)
        buttons.addWidget(self.start_button, 2)
        buttons.addWidget(self.pause_button, 1)
        buttons.addWidget(self.stop_button, 1)
        layout.addLayout(buttons)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self.language_label = QLabel("Japanese  →  English")
        form.addRow("Language:", self.language_label)

        self.model_combo = QComboBox()
        self.model_combo.addItems(WHISPER_MODELS)
        self.model_combo.setCurrentText(self.settings.asr.model_size)
        self.model_combo.currentTextChanged.connect(self._on_model_changed)
        form.addRow("Whisper model:", self.model_combo)

        self.provider_label = QLabel(self.pipeline.translator.provider_name)
        form.addRow("Translation:", self.provider_label)
        layout.addLayout(form)

        secondary = QHBoxLayout()
        self.test_audio_button = QPushButton("Test Audio")
        self.test_audio_button.clicked.connect(self.test_audio)
        self.test_translation_button = QPushButton("Test Translation")
        self.test_translation_button.clicked.connect(self.test_translation)
        self.clear_button = QPushButton("Clear subtitles")
        self.clear_button.clicked.connect(self.clear_subtitles)
        secondary.addWidget(self.test_audio_button)
        secondary.addWidget(self.test_translation_button)
        secondary.addWidget(self.clear_button)
        layout.addLayout(secondary)

        tertiary = QHBoxLayout()
        self.settings_button = QPushButton("Settings…")
        self.settings_button.clicked.connect(self.open_settings)
        self.overlay_button = QPushButton("Hide overlay")
        self.overlay_button.clicked.connect(self.toggle_overlay)
        tertiary.addWidget(self.settings_button)
        tertiary.addWidget(self.overlay_button)
        layout.addLayout(tertiary)
        return box

    def _build_appearance_box(self) -> QGroupBox:
        box = QGroupBox("Subtitle appearance")
        form = QFormLayout(box)

        self.font_slider = QSlider(Qt.Orientation.Horizontal)
        self.font_slider.setRange(14, 72)
        self.font_slider.setValue(self.settings.overlay.font_size)
        self.font_slider.valueChanged.connect(self._on_font_size)
        self.font_value = QLabel(f"{self.settings.overlay.font_size} pt")
        form.addRow("Font size:", _with_value(self.font_slider, self.font_value))

        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(int(self.settings.overlay.background_opacity * 100))
        self.opacity_slider.valueChanged.connect(self._on_opacity)
        self.opacity_value = QLabel(f"{int(self.settings.overlay.background_opacity * 100)}%")
        form.addRow("Background:", _with_value(self.opacity_slider, self.opacity_value))

        self.width_slider = QSlider(Qt.Orientation.Horizontal)
        self.width_slider.setRange(400, 3840)
        self.width_slider.setValue(self.settings.overlay.width)
        self.width_slider.valueChanged.connect(self._on_width)
        self.width_value = QLabel(f"{self.settings.overlay.width} px")
        form.addRow("Overlay width:", _with_value(self.width_slider, self.width_value))

        self.position_combo = QComboBox()
        self.position_combo.addItems(OVERLAY_POSITIONS)
        self.position_combo.setCurrentText(self.settings.overlay.position)
        self.position_combo.currentTextChanged.connect(self._on_position)
        form.addRow("Position:", self.position_combo)

        self.move_checkbox = QCheckBox("Unlock overlay (drag to move, corner to resize)")
        self.move_checkbox.toggled.connect(self.overlay.set_edit_mode)
        form.addRow("", self.move_checkbox)
        return box

    def _build_log_box(self) -> QGroupBox:
        box = QGroupBox("Activity")
        layout = QVBoxLayout(box)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(400)
        self.log_view.setStyleSheet("font-family: Consolas, monospace; font-size: 11px;")
        self.log_view.setPlainText("\n".join(memory_handler.snapshot()[-40:]))
        layout.addWidget(self.log_view)
        return box

    # -------------------------------------------------------------- wiring --
    def _connect_signals(self) -> None:
        self.bridge.state_changed.connect(self._set_state)
        self.bridge.subtitle_ready.connect(self._on_subtitle)
        self.bridge.error_raised.connect(self._on_error)
        self.bridge.metrics_updated.connect(self._on_metrics)
        self.bridge.log_line.connect(self._append_log)
        self.bridge.audio_test_done.connect(self._on_audio_test_done)

        self.pipeline.on_state = lambda state, detail: self.bridge.state_changed.emit(state, detail)
        self.pipeline.on_subtitle = self.bridge.subtitle_ready.emit
        self.pipeline.on_error = lambda source, message: self.bridge.error_raised.emit(source, message)
        self.pipeline.on_metrics = self.bridge.metrics_updated.emit

        # Keep the exact callable so it can be unsubscribed again on exit.
        self._log_subscriber = self.bridge.log_line.emit
        memory_handler.subscribe(self._log_subscriber)

    # ------------------------------------------------------------- actions --
    def start_translation(self) -> None:
        if self.pipeline.is_running:
            return
        self.start_button.setEnabled(False)
        self.start_button.setText("Starting…")

        def worker() -> None:
            try:
                self.pipeline.start()
            except Exception as exc:
                log.error("Could not start: %s", exc)
                self.bridge.error_raised.emit("Start", str(exc))
            finally:
                self.bridge.metrics_updated.emit(self.pipeline.metrics)

        threading.Thread(target=worker, name="lt-start", daemon=True).start()
        QTimer.singleShot(300, self._update_controls)

    def stop_translation(self) -> None:
        if not self.pipeline.is_running:
            return
        self.stop_button.setEnabled(False)

        def worker() -> None:
            self.pipeline.stop()
            self.bridge.metrics_updated.emit(self.pipeline.metrics)

        threading.Thread(target=worker, name="lt-stop", daemon=True).start()
        QTimer.singleShot(400, self._update_controls)

    def toggle_pause(self) -> None:
        if not self.pipeline.is_running:
            return
        if self.pipeline.is_paused:
            self.pipeline.resume()
        else:
            self.pipeline.pause()
        self._update_controls()

    def clear_subtitles(self) -> None:
        self.pipeline.clear_subtitles()
        self.overlay.clear()

    def toggle_overlay(self) -> None:
        visible = self.overlay.toggle_visible()
        self.overlay_button.setText("Hide overlay" if visible else "Show overlay")

    def test_audio(self) -> None:
        if self.pipeline.is_running:
            QMessageBox.information(
                self,
                "Test Audio",
                "Stop translation first - the audio device is already in use by the pipeline.",
            )
            return
        self.test_audio_button.setEnabled(False)
        self.test_audio_button.setText("Listening…")

        def worker() -> None:
            result = test_system_audio(3.0, self.settings.audio)
            self.bridge.audio_test_done.emit(result)

        threading.Thread(target=worker, name="lt-audiotest", daemon=True).start()

    def test_translation(self) -> None:
        self.overlay.show()
        self.pipeline.run_test_translation(self._next_sample_index())

    def open_settings(self) -> None:
        dialog = SettingsDialog(self.settings, self)
        if dialog.exec():
            self.settings = dialog.result_settings
            self.settings.save()
            self._apply_settings_changes()

    # ------------------------------------------------------------- handlers --
    def _on_tick(self) -> None:
        self.pipeline.tick()

    def _set_state(self, state: PipelineState, detail: str) -> None:
        colour = _STATE_COLOURS.get(state, "#8a8f98")
        self.status_dot.setStyleSheet(f"color: {colour}; font-size: 16px;")
        self.status_label.setText(state.label)
        if detail:
            self.detail_label.setText(detail)
        self.tray.update_state(state.label)
        self._update_controls()

    def _on_subtitle(self, event: SubtitleEvent) -> None:
        self.overlay.set_text(event.state.text if event.state.visible else "")
        if event.state.visible and event.latency_s > 0:
            self.latency_label.setText(f"Latency: {event.latency_s:.1f}s")

    def _on_error(self, source: str, message: str) -> None:
        self.detail_label.setText(f"{source}: {message.splitlines()[0]}")
        self._update_controls()
        QMessageBox.warning(self, f"{source} problem", message)

    def _on_metrics(self, metrics: PipelineMetrics) -> None:
        # -60 dBFS .. 0 dBFS mapped onto the meter.
        level = int(max(0.0, min(1.0, (metrics.audio_level_db + 60.0) / 60.0)) * 100)
        self.level_meter.setValue(level)
        if metrics.latency_s > 0:
            self.latency_label.setText(f"Latency: {metrics.latency_s:.1f}s")
        self._update_controls()

    def _on_audio_test_done(self, result: AudioTestResult) -> None:
        self.test_audio_button.setEnabled(True)
        self.test_audio_button.setText("Test Audio")
        if result.ok:
            QMessageBox.information(self, "Test Audio", result.message)
        else:
            QMessageBox.warning(self, "Test Audio", result.message)

    def _append_log(self, line: str) -> None:
        self.log_view.appendPlainText(line)

    def _on_model_changed(self, model: str) -> None:
        if model == self.settings.asr.model_size:
            return
        was_running = self.pipeline.is_running
        if was_running:
            self.stop_translation()
        self.settings.asr.model_size = model
        self.settings.save()
        if model_is_cached(model, self.settings.asr.model_dir):
            self.detail_label.setText(f"Model set to '{model}'. It loads on the next start.")
        else:
            self.detail_label.setText(
                f"Model set to '{model}'. It is not downloaded yet, so the next start "
                f"fetches about {expected_download_mb(model)} MB — once only."
            )

    def _on_font_size(self, value: int) -> None:
        self.font_value.setText(f"{value} pt")
        self.overlay.set_font_size(value)

    def _on_opacity(self, value: int) -> None:
        self.opacity_value.setText(f"{value}%")
        self.overlay.set_background_opacity(value / 100.0)

    def _on_width(self, value: int) -> None:
        self.width_value.setText(f"{value} px")
        self.overlay.set_overlay_width(value)

    def _on_position(self, position: str) -> None:
        self.overlay.set_position(position)

    # -------------------------------------------------------------- helpers --
    def _next_sample_index(self) -> int:
        value = getattr(self, "_sample_index", -1) + 1
        self._sample_index = value
        return value

    def _update_controls(self) -> None:
        running = self.pipeline.is_running
        paused = self.pipeline.is_paused
        starting = self.pipeline.is_starting
        self.start_button.setEnabled(not running and not starting)
        self.start_button.setText("Starting…" if starting else "Start Translation")
        self.stop_button.setEnabled(running)
        self.pause_button.setEnabled(running)
        self.pause_button.setText("Resume" if paused else "Pause")
        self.model_combo.setEnabled(not running)
        self.test_audio_button.setEnabled(not running and self.test_audio_button.text() == "Test Audio")
        self.overlay_button.setText("Hide overlay" if self.overlay.isVisible() else "Show overlay")
        self.tray.update_running(running, paused)

    def _refresh_device_label(self) -> None:
        info = self.pipeline.engine.device_info
        device = info.label if info else f"{self.settings.asr.device} (loads on start)"
        provider = self.pipeline.translator.provider_name
        network = "online" if self.pipeline.translator.uses_network else "offline"
        self.device_label.setText(f"Device: {device}   •   Translation: {provider} ({network})")

    def _apply_settings_changes(self) -> None:
        """Re-create the pieces affected by a settings change."""
        was_running = self.pipeline.is_running
        if was_running:
            self.pipeline.stop()

        setup_logging(self.settings.app.log_level)  # the level may have changed
        self.pipeline.shutdown()
        self.pipeline = TranslationPipeline(self.settings)
        self._connect_pipeline_callbacks()

        self.overlay.settings = self.settings.overlay
        self.overlay.apply_settings()

        self.model_combo.setCurrentText(self.settings.asr.model_size)
        self.font_slider.setValue(self.settings.overlay.font_size)
        self.opacity_slider.setValue(int(self.settings.overlay.background_opacity * 100))
        self.width_slider.setValue(self.settings.overlay.width)
        self.position_combo.setCurrentText(self.settings.overlay.position)
        self.provider_label.setText(self.pipeline.translator.provider_name)
        self._refresh_device_label()
        self._update_controls()

        if was_running:
            self.start_translation()

    def _connect_pipeline_callbacks(self) -> None:
        self.pipeline.on_state = lambda state, detail: self.bridge.state_changed.emit(state, detail)
        self.pipeline.on_subtitle = self.bridge.subtitle_ready.emit
        self.pipeline.on_error = lambda source, message: self.bridge.error_raised.emit(source, message)
        self.pipeline.on_metrics = self.bridge.metrics_updated.emit

    # ---------------------------------------------------------- app control --
    def quit_application(self) -> None:
        log.info("Shutting down")
        self._tick_timer.stop()
        memory_handler.unsubscribe(self._log_subscriber)
        try:
            self.pipeline.shutdown()
        except Exception as exc:
            log.error("Error during shutdown: %s", exc)
        self.settings.save()
        self.tray.hide()
        self.overlay.close()
        QApplication.quit()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        """Closing the window hides it to the tray; Exit really quits."""
        if self.tray.isVisible():
            event.ignore()
            self.hide()
            self.tray.notify(
                "Still running",
                "LiveTranslate Overlay is in the system tray. Use Exit there to quit.",
            )
        else:
            self.quit_application()
            event.accept()


def _with_value(slider: QSlider, value_label: QLabel) -> QWidget:
    """A slider with its numeric value to the right."""
    container = QWidget()
    layout = QHBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(slider, 1)
    value_label.setMinimumWidth(52)
    value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    layout.addWidget(value_label)
    return container
