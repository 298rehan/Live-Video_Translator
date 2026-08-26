"""Application logging.

Writes to both a rotating log file and the console, and keeps the most recent
records in memory so the control panel can display them.

Privacy note: recognised speech and translated text are *never* written at INFO
level. They are only emitted at DEBUG level, which is off by default, so a
normal log file contains no content from whatever the user is watching.
"""

from __future__ import annotations

import logging
import logging.handlers
import os
import sys
from collections import deque
from pathlib import Path
from typing import Callable, Deque, List

LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
DATE_FORMAT = "%H:%M:%S"

_configured = False


class MemoryLogHandler(logging.Handler):
    """Keeps the last N formatted records and notifies subscribers.

    The control panel subscribes to this so log lines show up in the UI. The
    callbacks are invoked from whatever thread logged the record, so UI
    subscribers must marshal to the GUI thread themselves (a Qt signal does
    this automatically).
    """

    def __init__(self, capacity: int = 500) -> None:
        super().__init__()
        self.records: Deque[str] = deque(maxlen=capacity)
        self._subscribers: List[Callable[[str], None]] = []

    def subscribe(self, callback: Callable[[str], None]) -> None:
        self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[str], None]) -> None:
        if callback in self._subscribers:
            self._subscribers.remove(callback)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            line = self.format(record)
        except Exception:  # pragma: no cover - formatting should not kill the app
            return
        self.records.append(line)
        for callback in list(self._subscribers):
            try:
                callback(line)
            except Exception:  # pragma: no cover - a bad subscriber must not break logging
                pass

    def snapshot(self) -> List[str]:
        return list(self.records)


memory_handler = MemoryLogHandler()


def default_log_dir() -> Path:
    """`%LOCALAPPDATA%\\LiveTranslateOverlay\\logs` on Windows, `~/.livetranslate/logs` elsewhere."""
    base = os.environ.get("LOCALAPPDATA")
    if base:
        return Path(base) / "LiveTranslateOverlay" / "logs"
    return Path.home() / ".livetranslate" / "logs"


def setup_logging(level: str = "INFO", log_dir: Path | None = None) -> Path | None:
    """Configure root logging. Safe to call more than once.

    Returns the path of the log file, or None if no file could be opened.
    """
    global _configured

    root = logging.getLogger()
    numeric_level = getattr(logging, str(level).upper(), logging.INFO)
    root.setLevel(numeric_level)

    if _configured:
        for handler in root.handlers:
            handler.setLevel(numeric_level)
        return getattr(root, "_livetranslate_log_path", None)

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(formatter)
    console.setLevel(numeric_level)
    root.addHandler(console)

    memory_handler.setFormatter(formatter)
    memory_handler.setLevel(numeric_level)
    root.addHandler(memory_handler)

    log_path: Path | None = None
    try:
        directory = log_dir or default_log_dir()
        directory.mkdir(parents=True, exist_ok=True)
        log_path = directory / "livetranslate.log"
        file_handler = logging.handlers.RotatingFileHandler(
            log_path, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        file_handler.setLevel(numeric_level)
        root.addHandler(file_handler)
    except OSError as exc:  # read-only dir, permissions, ...
        log_path = None
        root.warning("Could not open log file: %s (logging to console only)", exc)

    # Third-party libraries are chatty at INFO; keep them at WARNING.
    for noisy in ("faster_whisper", "urllib3", "httpx", "httpcore", "anthropic", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    root._livetranslate_log_path = log_path  # type: ignore[attr-defined]
    _configured = True
    return log_path


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
