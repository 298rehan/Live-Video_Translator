"""The always-on-top subtitle overlay.

A frameless, translucent window that floats over whatever is playing - a
browser, VLC, Windows Media Player, anything. Only the English text is shown,
centred on a rounded dark panel that sizes itself to the text, so quiet moments
leave the picture completely clear.

Two Windows details worth knowing:

* `Qt.Tool` keeps the overlay out of the taskbar and off Alt-Tab, and
  `WA_ShowWithoutActivating` stops it stealing focus from the video player.
* Click-through needs the Win32 `WS_EX_TRANSPARENT` extended style. Qt's
  `WA_TransparentForMouseEvents` alone only stops *Qt* from reacting; the
  window would still swallow clicks meant for the player underneath.
"""

from __future__ import annotations

import sys
from typing import Optional

from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QColor, QFont, QGuiApplication, QMouseEvent
from PyQt6.QtWidgets import (
    QApplication,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QSizeGrip,
    QVBoxLayout,
    QWidget,
)

from app.config import OverlaySettings
from app.utils.logger import get_logger

log = get_logger(__name__)

_EDIT_BORDER = "2px dashed rgba(120, 190, 255, 200)"


class SubtitleOverlay(QWidget):
    """Frameless, always-on-top caption window."""

    def __init__(self, settings: OverlaySettings, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.settings = settings
        self._drag_origin: Optional[QPoint] = None
        self._edit_mode = False
        self._text = ""

        self.setWindowTitle("LiveTranslate Subtitles")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self._build_ui()
        self.apply_settings()

    # ------------------------------------------------------------------- UI --
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addStretch(1)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addStretch(1)

        # The panel hugs the text rather than filling the window, so an empty
        # subtitle leaves nothing on screen at all.
        self.panel = QWidget(self)
        self.panel.setObjectName("subtitlePanel")
        panel_layout = QVBoxLayout(self.panel)
        panel_layout.setContentsMargins(28, 16, 28, 16)

        self.label = QLabel("", self.panel)
        self.label.setObjectName("subtitleText")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.setWordWrap(True)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        panel_layout.addWidget(self.label)

        shadow = QGraphicsDropShadowEffect(self.label)
        shadow.setBlurRadius(10)
        shadow.setOffset(0, 2)
        shadow.setColor(QColor(0, 0, 0, 220))
        self.label.setGraphicsEffect(shadow)

        row.addWidget(self.panel)
        row.addStretch(1)
        outer.addLayout(row)

        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 4, 4, 4)
        grip_row.addStretch(1)
        self.size_grip = QSizeGrip(self)
        self.size_grip.setFixedSize(16, 16)
        self.size_grip.setVisible(False)
        grip_row.addWidget(self.size_grip)
        outer.addLayout(grip_row)

        self.panel.setVisible(False)

    # -------------------------------------------------------------- content --
    def set_text(self, text: str) -> None:
        """Show `text`, or hide the panel entirely when it is empty."""
        self._text = text or ""
        self.label.setText(self._text)
        has_text = bool(self._text.strip())
        self.panel.setVisible(has_text or self._edit_mode)
        if has_text and not self.isVisible() and self.settings.visible:
            self.show()

    def clear(self) -> None:
        self.set_text("")

    # ------------------------------------------------------------- settings --
    def apply_settings(self) -> None:
        """Re-apply font, colours, geometry and click-through from settings."""
        self._apply_style()
        self._apply_geometry()
        self.setWindowOpacity(self.settings.window_opacity)
        self.set_click_through(self.settings.click_through and not self._edit_mode)

    def _apply_style(self) -> None:
        alpha = int(max(0.0, min(1.0, self.settings.background_opacity)) * 255)
        border = _EDIT_BORDER if self._edit_mode else "none"
        self.panel.setStyleSheet(
            f"""
            QWidget#subtitlePanel {{
                background-color: rgba(0, 0, 0, {alpha});
                border-radius: 14px;
                border: {border};
            }}
            """
        )
        font = QFont()
        font.setPointSize(max(8, int(self.settings.font_size)))
        font.setBold(True)
        self.label.setFont(font)
        self.label.setStyleSheet("QLabel#subtitleText { color: #FFFFFF; background: transparent; }")
        self.panel.setMaximumWidth(max(200, self.settings.width - 24))

    def _apply_geometry(self) -> None:
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is None:
            return
        area = screen.availableGeometry()
        width = min(self.settings.width, area.width())
        height = min(self.settings.height, area.height())
        position = self.settings.position

        if position == "custom" and self.settings.custom_x >= 0 and self.settings.custom_y >= 0:
            x, y = self.settings.custom_x, self.settings.custom_y
        else:
            x = area.x() + (area.width() - width) // 2
            if position == "top":
                y = area.y() + self.settings.bottom_margin
            elif position == "center":
                y = area.y() + (area.height() - height) // 2
            else:  # bottom
                y = area.y() + area.height() - height - self.settings.bottom_margin

        # Never let a stale saved position park the overlay off-screen.
        x = max(area.x() - width // 2, min(x, area.x() + area.width() - 60))
        y = max(area.y(), min(y, area.y() + area.height() - 60))
        self.setGeometry(int(x), int(y), int(width), int(height))

    def set_font_size(self, size: int) -> None:
        self.settings.font_size = int(size)
        self._apply_style()

    def set_background_opacity(self, opacity: float) -> None:
        self.settings.background_opacity = float(opacity)
        self._apply_style()

    def set_overlay_width(self, width: int) -> None:
        self.settings.width = int(width)
        self._apply_geometry()
        self._apply_style()

    def set_position(self, position: str) -> None:
        self.settings.position = position
        self._apply_geometry()

    # --------------------------------------------------------- interaction --
    def set_edit_mode(self, enabled: bool) -> None:
        """Edit mode makes the overlay grabbable, resizable and visible."""
        self._edit_mode = enabled
        self.size_grip.setVisible(enabled)
        self.panel.setVisible(enabled or bool(self._text.strip()))
        if enabled and not self._text.strip():
            self.label.setText("Drag to move   •   corner to resize")
        elif not enabled:
            self.label.setText(self._text)
        self._apply_style()
        self.set_click_through(self.settings.click_through and not enabled)
        if enabled:
            self.show()
            self.raise_()

    def set_click_through(self, enabled: bool) -> None:
        """Let mouse events fall through to the video player underneath."""
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, enabled)
        if not sys.platform.startswith("win"):
            return
        try:
            import ctypes

            hwnd = int(self.winId())
            GWL_EXSTYLE = -20
            WS_EX_TRANSPARENT = 0x00000020
            WS_EX_LAYERED = 0x00080000
            user32 = ctypes.windll.user32
            user32.GetWindowLongW.restype = ctypes.c_long
            style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            if enabled:
                style |= WS_EX_TRANSPARENT | WS_EX_LAYERED
            else:
                style &= ~WS_EX_TRANSPARENT
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
        except Exception as exc:  # non-fatal: the overlay just stays clickable
            log.debug("Could not set click-through style: %s", exc)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt naming)
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_origin = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drag_origin is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_origin)
            event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drag_origin is not None:
            self._drag_origin = None
            self.settings.position = "custom"
            self.settings.custom_x = self.x()
            self.settings.custom_y = self.y()
            event.accept()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.settings.width = self.width()
        self.settings.height = self.height()
        self.panel.setMaximumWidth(max(200, self.width() - 24))

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        # winId() only exists once the window is created, so (re)apply here.
        self.set_click_through(self.settings.click_through and not self._edit_mode)

    # ------------------------------------------------------------ visibility --
    def toggle_visible(self) -> bool:
        if self.isVisible():
            self.hide()
            self.settings.visible = False
        else:
            self.show()
            self.raise_()
            self.settings.visible = True
        return self.settings.visible


def _demo() -> None:  # pragma: no cover - manual visual check
    app = QApplication(sys.argv)
    overlay = SubtitleOverlay(OverlaySettings())
    overlay.set_edit_mode(True)
    overlay.set_text("Where are we going today?")
    overlay.show()
    sys.exit(app.exec())


if __name__ == "__main__":  # pragma: no cover
    _demo()
