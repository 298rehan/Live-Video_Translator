"""Japanese -> English translation with swappable providers.

Three providers ship with the app:

* **whisper** (default, offline) - Whisper's own `translate` task already
  produced English, so this provider is a pass-through. One model pass instead
  of two: the lowest-latency option and the only fully offline one.
* **google** (online, no API key) - the public translate endpoint. Free to test
  with, decent quality, but recognised text leaves the machine.
* **claude** (online, API key) - the most natural output, and the only provider
  that gets the previous lines as context, which matters for Japanese where
  subjects are routinely dropped and have to be inferred.

Adding another provider means subclassing `TranslationProvider` and adding it
to `_PROVIDERS`; nothing else in the pipeline changes.

Privacy: the offline provider sends nothing anywhere. The online providers send
recognised *text* only - never audio, never video. `Translator.privacy_notice`
returns the exact wording the UI shows before an online provider is enabled.
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Sequence, Tuple

from app.config import Settings, TranslationSettings
from app.utils.logger import get_logger

log = get_logger(__name__)

_CACHE_SIZE = 256
_MAX_INPUT_CHARS = 400


class TranslationError(RuntimeError):
    """Translation could not be performed (network, auth, provider failure)."""


@dataclass
class TranslationResult:
    text: str
    provider: str
    cached: bool
    latency_s: float


# --------------------------------------------------------------------------- #
# Provider interface
# --------------------------------------------------------------------------- #
class TranslationProvider(ABC):
    """Translate Japanese text into English."""

    name: str = "base"
    requires_network: bool = False
    #: True when Whisper must run its `translate` task instead of `transcribe`.
    wants_whisper_translation: bool = False

    def __init__(self, settings: TranslationSettings) -> None:
        self.settings = settings

    @abstractmethod
    def translate(self, text: str, context: Sequence[Tuple[str, str]]) -> str:
        """Return the English translation of `text`.

        `context` holds recent (source, translation) pairs, oldest first, for
        providers that can use conversational continuity.
        """

    def check_ready(self) -> Tuple[bool, str]:
        """(usable, human-readable reason). Called before the pipeline starts."""
        return True, ""

    def close(self) -> None:
        """Release any resources. Safe to call more than once."""


class WhisperPassthroughProvider(TranslationProvider):
    """No-op: Whisper's `translate` task already produced English."""

    name = "whisper"
    requires_network = False
    wants_whisper_translation = True

    def translate(self, text: str, context: Sequence[Tuple[str, str]]) -> str:
        return text

    def check_ready(self) -> Tuple[bool, str]:
        return True, "Offline - Whisper translates directly to English"


class GoogleWebProvider(TranslationProvider):
    """Public Google translate endpoint. No API key, no extra dependency."""

    name = "google"
    requires_network = True
    ENDPOINT = "https://translate.googleapis.com/translate_a/single"

    def translate(self, text: str, context: Sequence[Tuple[str, str]]) -> str:
        params = urllib.parse.urlencode(
            {
                "client": "gtx",
                "sl": self.settings.source or "ja",
                "tl": self.settings.target or "en",
                "dt": "t",
                "q": text,
            }
        )
        request = urllib.request.Request(
            f"{self.ENDPOINT}?{params}",
            headers={"User-Agent": "Mozilla/5.0 (LiveTranslateOverlay)"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.settings.timeout_s) as response:
                payload = json.loads(response.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            raise TranslationError(f"Translation service returned HTTP {exc.code}") from exc
        except urllib.error.URLError as exc:
            raise TranslationError(f"Could not reach the translation service: {exc.reason}") from exc
        except (TimeoutError, OSError) as exc:
            raise TranslationError(f"Translation request failed: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise TranslationError("Translation service returned an unreadable response") from exc

        try:
            chunks = [segment[0] for segment in payload[0] if segment and segment[0]]
        except (IndexError, TypeError) as exc:
            raise TranslationError("Unexpected response shape from the translation service") from exc
        return "".join(chunks).strip()

    def check_ready(self) -> Tuple[bool, str]:
        return True, "Online - recognised Japanese text is sent to Google Translate"


class ClaudeProvider(TranslationProvider):
    """Anthropic Claude. Natural, context-aware subtitle translation."""

    name = "claude"
    requires_network = True

    SYSTEM_PROMPT = (
        "You translate Japanese movie and video dialogue into natural English subtitles.\n"
        "\n"
        "Return only the English subtitle line - no quotes, no notes, no romaji, and no "
        "Japanese text. Write what an English speaker would actually say in that moment "
        "rather than a word-by-word rendering, and keep it short enough to read on screen "
        "in a couple of seconds. Japanese frequently omits the subject; infer it from the "
        "preceding lines when they are supplied. Keep the register of the original: casual "
        "speech stays casual, formal speech stays formal. If a line is only a filler sound "
        "or is too fragmentary to translate, return it as the closest natural English "
        "equivalent rather than explaining the problem.\n"
        "Do not include internal or system XML tags in your response."
    )

    def __init__(self, settings: TranslationSettings) -> None:
        super().__init__(settings)
        self._client = None
        self._client_lock = threading.Lock()

    def _ensure_client(self):
        if self._client is not None:
            return self._client
        with self._client_lock:
            if self._client is not None:
                return self._client
            try:
                import anthropic
            except ImportError as exc:
                raise TranslationError(
                    "The 'anthropic' package is not installed.\n"
                    "Install it with:  pip install anthropic"
                ) from exc
            api_key = Settings.api_key_for("claude")
            if not api_key:
                raise TranslationError(
                    "No Anthropic API key found.\n\n"
                    "Copy .env.example to .env and set ANTHROPIC_API_KEY, then restart "
                    "the application. Alternatively choose a different translation "
                    "provider in Settings."
                )
            self._client = anthropic.Anthropic(api_key=api_key, timeout=self.settings.timeout_s)
            return self._client

    def translate(self, text: str, context: Sequence[Tuple[str, str]]) -> str:
        client = self._ensure_client()
        import anthropic

        prompt_parts: List[str] = []
        if context:
            previous = "\n".join(f"{src}  ->  {dst}" for src, dst in context)
            prompt_parts.append(f"Previous lines, for context only:\n{previous}\n")
        prompt_parts.append(f"Translate this line:\n{text}")

        try:
            response = client.messages.create(
                model=self.settings.claude_model,
                max_tokens=1024,
                output_config={"effort": "low"},  # a subtitle line needs no deliberation
                system=self.SYSTEM_PROMPT,
                messages=[{"role": "user", "content": "\n".join(prompt_parts)}],
            )
        except anthropic.AuthenticationError as exc:
            raise TranslationError("The Anthropic API key was rejected. Check ANTHROPIC_API_KEY in .env.") from exc
        except anthropic.RateLimitError as exc:
            raise TranslationError("Anthropic rate limit reached - slow down or switch provider.") from exc
        except anthropic.APIConnectionError as exc:
            raise TranslationError(f"Could not reach the Anthropic API: {exc}") from exc
        except anthropic.APIStatusError as exc:
            raise TranslationError(f"Anthropic API error ({exc.status_code}): {exc.message}") from exc
        except Exception as exc:  # provider must never crash the pipeline
            raise TranslationError(f"Translation failed: {exc}") from exc

        if getattr(response, "stop_reason", None) == "refusal":
            raise TranslationError("The translation request was declined by the model.")

        pieces = [block.text for block in response.content if getattr(block, "type", "") == "text"]
        return _strip_stray_tags("".join(pieces).strip())

    def check_ready(self) -> Tuple[bool, str]:
        if not Settings.api_key_for("claude"):
            return False, "ANTHROPIC_API_KEY is not set (see .env.example)"
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return False, "The 'anthropic' package is not installed"
        return True, "Online - recognised Japanese text is sent to the Anthropic API"


_PROVIDERS = {
    WhisperPassthroughProvider.name: WhisperPassthroughProvider,
    GoogleWebProvider.name: GoogleWebProvider,
    ClaudeProvider.name: ClaudeProvider,
}


def build_provider(settings: TranslationSettings) -> TranslationProvider:
    """Instantiate the configured provider, falling back to the offline one."""
    provider_cls = _PROVIDERS.get(settings.provider)
    if provider_cls is None:
        log.warning("Unknown translation provider %r; using the offline Whisper translator", settings.provider)
        provider_cls = WhisperPassthroughProvider
    return provider_cls(settings)


# --------------------------------------------------------------------------- #
# Facade: caching, de-duplication, context, fallback
# --------------------------------------------------------------------------- #
class Translator:
    """Wraps a provider with the behaviour the subtitle pipeline needs.

    * an LRU cache, so Whisper's repeated partial results are translated once
    * rolling context for providers that can use it
    * automatic fallback to the offline provider when an online one fails
      repeatedly, so a dropped connection degrades captions instead of
      stopping them
    """

    _FALLBACK_AFTER_FAILURES = 3

    def __init__(self, settings: TranslationSettings | None = None) -> None:
        self.settings = settings or TranslationSettings()
        self.provider = build_provider(self.settings)
        self._cache: "OrderedDict[str, str]" = OrderedDict()
        self._context: Deque[Tuple[str, str]] = deque(maxlen=max(1, self.settings.context_lines))
        self._lock = threading.Lock()
        self._consecutive_failures = 0
        self._fell_back = False
        self.last_error: Optional[str] = None

    # ------------------------------------------------------------ properties --
    @property
    def provider_name(self) -> str:
        return self.provider.name

    @property
    def uses_network(self) -> bool:
        return self.provider.requires_network

    @property
    def wants_whisper_translation(self) -> bool:
        return self.provider.wants_whisper_translation

    @property
    def privacy_notice(self) -> str:
        if not self.provider.requires_network:
            return (
                "Everything runs on this computer. No audio, video or text leaves the machine."
            )
        target = "Google Translate" if self.provider.name == "google" else "the Anthropic API"
        return (
            f"Recognised Japanese text is sent to {target} for translation.\n"
            "Audio and video are never uploaded, and nothing is stored on disk by this app."
        )

    def check_ready(self) -> Tuple[bool, str]:
        return self.provider.check_ready()

    # ------------------------------------------------------------- translate --
    def translate(self, text: str) -> Optional[TranslationResult]:
        """Translate one line. Returns None for empty input."""
        source = (text or "").strip()
        if not source:
            return None
        if len(source) > _MAX_INPUT_CHARS:
            source = source[:_MAX_INPUT_CHARS]

        key = _cache_key(source)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return TranslationResult(cached, self.provider.name, True, 0.0)
            context = list(self._context)

        started = time.monotonic()
        try:
            translated = self.provider.translate(source, context)
            self._note_success()
        except TranslationError as exc:
            self.last_error = str(exc)
            translated = self._handle_failure(source, context, exc)
            if translated is None:
                return None
        except Exception as exc:  # a provider bug must not stop the captions
            self.last_error = str(exc)
            log.error("Unexpected translation error: %s", exc)
            translated = self._handle_failure(source, context, TranslationError(str(exc)))
            if translated is None:
                return None

        translated = (translated or "").strip()
        if not translated:
            return None

        with self._lock:
            self._cache[key] = translated
            self._cache.move_to_end(key)
            while len(self._cache) > _CACHE_SIZE:
                self._cache.popitem(last=False)
            self._context.append((source, translated))

        return TranslationResult(
            translated, self.provider.name, False, time.monotonic() - started
        )

    # --------------------------------------------------------------- control --
    def reset_context(self) -> None:
        """Forget conversational context, e.g. when a new video starts."""
        with self._lock:
            self._context.clear()

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def close(self) -> None:
        try:
            self.provider.close()
        except Exception:
            pass

    # --------------------------------------------------------------- private --
    def _note_success(self) -> None:
        if self._consecutive_failures:
            self._consecutive_failures = 0
        self.last_error = None

    def _handle_failure(
        self, source: str, context: Sequence[Tuple[str, str]], exc: TranslationError
    ) -> Optional[str]:
        """Log, count, and fall back to the offline provider if this keeps up."""
        self._consecutive_failures += 1
        log.error("Translation failed (%d in a row): %s", self._consecutive_failures, exc)

        if (
            not self._fell_back
            and self.provider.requires_network
            and self._consecutive_failures >= self._FALLBACK_AFTER_FAILURES
        ):
            log.warning(
                "Falling back to the offline Whisper translator after %d failures",
                self._consecutive_failures,
            )
            try:
                self.provider.close()
            except Exception:
                pass
            self.provider = WhisperPassthroughProvider(self.settings)
            self._fell_back = True
            self._consecutive_failures = 0
            # The pending line is Japanese, so it cannot be passed through.
            return None
        return None


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
_PUNCT = re.compile(r"[\s。、．，.,!?！？「」『』\"'()（）]+")
_TAGS = re.compile(r"</?[A-Za-z_][\w.\-]*\s*/?>")


def _cache_key(text: str) -> str:
    """Normalised key so trivial punctuation differences share a translation."""
    return _PUNCT.sub("", text).lower()


def _strip_stray_tags(text: str) -> str:
    """Remove any XML-ish tags a model may have leaked into the output."""
    return _TAGS.sub("", text).strip()
