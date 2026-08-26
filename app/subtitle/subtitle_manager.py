"""Subtitle timing, de-duplication and line wrapping.

Whisper re-transcribes a growing utterance, so the same sentence arrives
several times, each a little longer:

    "Where are"  ->  "Where are you"  ->  "Where are you going?"

Those are revisions of one line, not three subtitles. The manager keys
everything on the utterance id: a result carrying the current id *replaces*
the visible text, and only a new id starts a new subtitle. That is what stops
the overlay from flickering through half-sentences.

It also enforces a minimum on-screen time plus a reading allowance, so a short
line never flashes past, and drops duplicates that add nothing.

Pure logic - no Qt, no threads - so it is straightforward to unit-test.
"""

from __future__ import annotations

import re
import textwrap
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional

from app.config import SubtitleSettings
from app.utils.logger import get_logger

log = get_logger(__name__)

_NORMALISE = re.compile(r"[^\w]+", re.UNICODE)
_RECENT_FINALS = 12


@dataclass
class Subtitle:
    """One subtitle line, possibly still being revised."""

    text: str
    utterance_id: int
    is_final: bool
    created_at: float
    updated_at: float
    hide_at: float
    source_text: str = ""

    @property
    def age_s(self) -> float:
        return time.monotonic() - self.created_at


@dataclass
class SubtitleState:
    """What the overlay should be showing right now."""

    text: str  # already wrapped, may contain newlines
    visible: bool
    utterance_id: int = 0
    is_final: bool = False
    changed: bool = True


@dataclass
class SubtitleManager:
    """Owns the currently displayed subtitle and the recent history."""

    settings: SubtitleSettings = field(default_factory=SubtitleSettings)

    def __post_init__(self) -> None:
        self._current: Optional[Subtitle] = None
        self._history: Deque[Subtitle] = deque(maxlen=50)
        self._recent_finals: Deque[str] = deque(maxlen=_RECENT_FINALS)
        self._last_rendered: str = ""

    # ------------------------------------------------------------ properties --
    @property
    def current(self) -> Optional[Subtitle]:
        return self._current

    @property
    def history(self) -> List[Subtitle]:
        return list(self._history)

    # ---------------------------------------------------------------- update --
    def update(
        self,
        text: str,
        utterance_id: int,
        is_final: bool = True,
        source_text: str = "",
    ) -> Optional[SubtitleState]:
        """Show a new or revised subtitle.

        Returns the state the overlay should render, or None when nothing
        changed (a duplicate, or an empty translation).
        """
        cleaned = " ".join((text or "").split())
        if not cleaned:
            return None

        now = time.monotonic()
        normalised = _normalise(cleaned)
        if not normalised:
            return None

        current = self._current

        # --- revision of the line already on screen -------------------------
        if current is not None and current.utterance_id == utterance_id:
            if _normalise(current.text) == normalised:
                if is_final and not current.is_final:
                    # Same words, now committed: just extend the display time.
                    current.is_final = True
                    current.hide_at = now + self._display_seconds(cleaned)
                return None
            current.text = cleaned
            current.source_text = source_text or current.source_text
            current.is_final = is_final
            current.updated_at = now
            current.hide_at = now + self._display_seconds(cleaned)
            if is_final:
                self._remember_final(normalised)
            return self._state(changed=True)

        # --- a genuinely new line -------------------------------------------
        if is_final and normalised in self._recent_finals:
            log.debug("Skipping duplicate subtitle")
            return None

        if current is not None:
            self._history.append(current)

        self._current = Subtitle(
            text=cleaned,
            utterance_id=utterance_id,
            is_final=is_final,
            created_at=now,
            updated_at=now,
            hide_at=now + self._display_seconds(cleaned),
            source_text=source_text,
        )
        if is_final:
            self._remember_final(normalised)
        return self._state(changed=True)

    # ------------------------------------------------------------------ tick --
    def tick(self) -> Optional[SubtitleState]:
        """Expire the current subtitle when its display time is up.

        Returns a state only when something changed, so the UI timer can call
        this a few times a second for free.
        """
        current = self._current
        if current is None:
            return None
        if time.monotonic() < current.hide_at:
            return None
        self._history.append(current)
        self._current = None
        self._last_rendered = ""
        return SubtitleState(text="", visible=False, changed=True)

    def clear(self) -> SubtitleState:
        """Wipe the overlay and the duplicate memory (the 'Clear' button)."""
        self._current = None
        self._history.clear()
        self._recent_finals.clear()
        self._last_rendered = ""
        return SubtitleState(text="", visible=False, changed=True)

    def state(self) -> SubtitleState:
        """Current state without changing anything."""
        return self._state(changed=False)

    # --------------------------------------------------------------- private --
    def _state(self, changed: bool) -> SubtitleState:
        current = self._current
        if current is None:
            return SubtitleState(text="", visible=False, changed=changed)
        rendered = self.wrap(current.text)
        changed = changed or rendered != self._last_rendered
        self._last_rendered = rendered
        return SubtitleState(
            text=rendered,
            visible=True,
            utterance_id=current.utterance_id,
            is_final=current.is_final,
            changed=changed,
        )

    def _display_seconds(self, text: str) -> float:
        """Minimum display time plus a reading allowance for the line length."""
        base_ms = self.settings.min_display_ms + len(text) * self.settings.ms_per_char
        return (base_ms + self.settings.hold_ms) / 1000.0

    def _remember_final(self, normalised: str) -> None:
        if normalised not in self._recent_finals:
            self._recent_finals.append(normalised)

    def wrap(self, text: str) -> str:
        """Wrap to the configured width, keeping at most `max_lines` lines.

        When a line overflows, the *end* is kept: during a progressive revision
        the newest words are the ones the viewer has not read yet.
        """
        width = max(10, self.settings.max_chars_per_line)
        lines = textwrap.wrap(text, width=width, break_long_words=True, break_on_hyphens=False)
        if not lines:
            return ""
        max_lines = max(1, self.settings.max_lines)
        if len(lines) <= max_lines:
            return "\n".join(lines)
        kept = lines[-max_lines:]
        kept[0] = "… " + kept[0]
        return "\n".join(kept)


def _normalise(text: str) -> str:
    """Lowercase, punctuation-free form used for duplicate detection."""
    return _NORMALISE.sub("", (text or "").lower())
