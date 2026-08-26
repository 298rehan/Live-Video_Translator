"""System-tray icon and menu.

Lets the app run in the background while a movie plays: close the control
panel, keep the captions coming, and drive everything from the tray.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QMenu, QSystemTrayIcon

from app.ui.icons import make_app_icon
from app.utils.logger import get_logger

if TYPE_CHECKING:  # avoids a circular import at runtime
    from app.ui.main_window import MainWindow

log = get_logger(__name__)


class TrayIcon(QSystemTrayIcon):
    """Tray icon whose menu mirrors the control panel's main actions."""

    def __init__(self, window: "MainWindow") -> None:
        super().__init__(make_app_icon(), window)
        self.window = window
        self.setToolTip("LiveTranslate Overlay - Ready")

        menu = QMenu()
        self.start_action = QAction("Start Translation", menu)
        self.start_action.triggered.connect(window.start_translation)
        menu.addAction(self.start_action)

        self.pause_action = QAction("Pause", menu)
        self.pause_action.triggered.connect(window.toggle_pause)
        self.pause_action.setEnabled(False)
        menu.addAction(self.pause_action)

        self.stop_action = QAction("Stop", menu)
        self.stop_action.triggered.connect(window.stop_translation)
        self.stop_action.setEnabled(False)
        menu.addAction(self.stop_action)

        menu.addSeparator()

        self.overlay_action = QAction("Show/Hide Overlay", menu)
        self.overlay_action.triggered.connect(window.toggle_overlay)
        menu.addAction(self.overlay_action)

        self.panel_action = QAction("Show Control Panel", menu)
        self.panel_action.triggered.connect(self._show_window)
        menu.addAction(self.panel_action)

        self.settings_action = QAction("Settings…", menu)
        self.settings_action.triggered.connect(self._open_settings)
        menu.addAction(self.settings_action)

        menu.addSeparator()

        self.exit_action = QAction("Exit", menu)
        self.exit_action.triggered.connect(window.quit_application)
        menu.addAction(self.exit_action)

        self._menu = menu  # keep a reference: a garbage-collected menu vanishes
        self.setContextMenu(menu)
        self.activated.connect(self._on_activated)

    # ------------------------------------------------------------- updates --
    def update_state(self, state_label: str) -> None:
        self.setToolTip(f"LiveTranslate Overlay - {state_label}")

    def update_running(self, running: bool, paused: bool) -> None:
        self.start_action.setEnabled(not running)
        self.pause_action.setEnabled(running)
        self.pause_action.setText("Resume" if paused else "Pause")
        self.stop_action.setEnabled(running)

    def notify(self, title: str, message: str) -> None:
        if self.supportsMessages():
            self.showMessage(title, message, make_app_icon(), 4000)

    # ------------------------------------------------------------ handlers --
    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.DoubleClick,
            QSystemTrayIcon.ActivationReason.Trigger,
        ):
            self._show_window()

    def _show_window(self) -> None:
        self.window.showNormal()
        self.window.raise_()
        self.window.activateWindow()

    def _open_settings(self) -> None:
        self._show_window()
        self.window.open_settings()
