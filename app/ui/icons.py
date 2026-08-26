"""Icons drawn at runtime.

Keeping the icon in code means the app has no binary assets to lose, and
PyInstaller has nothing extra to bundle.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QIcon, QPainter, QPixmap


def make_app_icon(size: int = 64) -> QIcon:
    """Rounded dark tile with three subtitle bars - the app / tray icon."""
    pixmap = QPixmap(size, size)
    pixmap.fill(QColor(0, 0, 0, 0))
    painter = QPainter(pixmap)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(28, 30, 38))
        painter.drawRoundedRect(2, 2, size - 4, size - 4, size // 5, size // 5)

        bar_height = max(3, size // 12)
        painter.setBrush(QColor(120, 190, 255))
        painter.drawRoundedRect(int(size * 0.18), int(size * 0.26), int(size * 0.46), bar_height, 2, 2)
        painter.setBrush(QColor(255, 255, 255))
        painter.drawRoundedRect(int(size * 0.18), int(size * 0.50), int(size * 0.64), bar_height, 2, 2)
        painter.drawRoundedRect(int(size * 0.30), int(size * 0.70), int(size * 0.40), bar_height, 2, 2)
    finally:
        painter.end()
    return QIcon(pixmap)
