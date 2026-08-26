"""Translation facade: caching, context, fallback and provider wiring."""

from __future__ import annotations

import json
from typing import List, Sequence, Tuple

import pytest

from app.config import TranslationSettings
from app.translation.translator import (
    GoogleWebProvider,
    TranslationError,
    TranslationProvider,
    Translator,
    WhisperPassthroughProvider,
    build_provider,
)


class RecordingProvider(TranslationProvider):
    """Counts calls and records the context it was handed."""

    name = "recording"
    requires_network = False

    def __init__(self, settings: TranslationSettings) -> None:
        super().__init__(settings)
        self.calls: List[str] = []
        self.contexts: List[Sequence[Tuple[str, str]]] = []

    def translate(self, text: str, context: Sequence[Tuple[str, str]]) -> str:
        self.calls.append(text)
        self.contexts.append(list(context))
        return f"EN[{text}]"


class FailingProvider(TranslationProvider):
    name = "failing"
    requires_network = True

    def translate(self, text: str, context: Sequence[Tuple[str, str]]) -> str:
        raise TranslationError("network down")


def _translator(provider_cls, **overrides) -> Translator:
    settings = TranslationSettings(**overrides)
    translator = Translator(settings)
    translator.provider = provider_cls(settings)
    return translator


def test_passthrough_returns_input_unchanged():
    provider = WhisperPassthroughProvider(TranslationSettings())
    assert provider.translate("Already English.", []) == "Already English."
    assert provider.wants_whisper_translation is True
    assert provider.requires_network is False


def test_build_provider_falls_back_on_unknown_name():
    provider = build_provider(TranslationSettings(provider="does-not-exist"))
    assert isinstance(provider, WhisperPassthroughProvider)


@pytest.mark.parametrize(
    "name,expected_network",
    [("whisper", False), ("google", True), ("claude", True)],
)
def test_known_providers_report_their_network_use(name, expected_network):
    provider = build_provider(TranslationSettings(provider=name))
    assert provider.name == name
    assert provider.requires_network is expected_network


def test_translation_is_cached():
    translator = _translator(RecordingProvider)
    first = translator.translate("こんにちは")
    second = translator.translate("こんにちは")

    assert first.text == second.text == "EN[こんにちは]"
    assert first.cached is False and second.cached is True
    assert translator.provider.calls == ["こんにちは"]  # provider hit once


def test_cache_ignores_trailing_punctuation():
    translator = _translator(RecordingProvider)
    translator.translate("これは本です")
    result = translator.translate("これは本です。")
    assert result.cached is True
    assert len(translator.provider.calls) == 1


def test_context_accumulates_and_is_bounded():
    translator = _translator(RecordingProvider, context_lines=2)
    for text in ("一", "二", "三", "四"):
        translator.translate(text)

    assert translator.provider.contexts[0] == []
    assert translator.provider.contexts[1] == [("一", "EN[一]")]
    assert translator.provider.contexts[3] == [("二", "EN[二]"), ("三", "EN[三]")]


def test_reset_context_clears_history_but_keeps_cache():
    translator = _translator(RecordingProvider, context_lines=3)
    translator.translate("一")
    translator.reset_context()
    translator.translate("二")
    assert translator.provider.contexts[-1] == []
    assert translator.translate("一").cached is True


def test_clear_cache_forces_retranslation():
    translator = _translator(RecordingProvider)
    translator.translate("一")
    translator.clear_cache()
    translator.translate("一")
    assert len(translator.provider.calls) == 2


def test_empty_input_returns_none():
    translator = _translator(RecordingProvider)
    assert translator.translate("") is None
    assert translator.translate("   ") is None


def test_overlong_input_is_truncated_not_rejected():
    translator = _translator(RecordingProvider)
    assert translator.translate("あ" * 5000) is not None
    assert len(translator.provider.calls[0]) <= 400


def test_repeated_failures_fall_back_to_the_offline_provider():
    """A dropped connection must degrade captions, not stop them."""
    translator = _translator(FailingProvider)
    for index in range(3):
        assert translator.translate(f"文{index}") is None

    assert isinstance(translator.provider, WhisperPassthroughProvider)
    assert translator.uses_network is False
    assert translator.last_error


def test_failure_is_reported_without_raising():
    translator = _translator(FailingProvider)
    assert translator.translate("失敗") is None
    assert "network down" in translator.last_error


def test_privacy_notice_distinguishes_offline_and_online():
    offline = _translator(WhisperPassthroughProvider)
    assert "leaves the machine" in offline.privacy_notice

    online = Translator(TranslationSettings(provider="google"))
    assert "Google Translate" in online.privacy_notice
    assert "never uploaded" in online.privacy_notice


def test_google_provider_parses_the_response(monkeypatch):
    payload = [[["Where are we going today?", "今日はどこに行くの？", None, None]], None, "ja"]

    class FakeResponse:
        def read(self):
            return json.dumps(payload).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        "app.translation.translator.urllib.request.urlopen", lambda *a, **k: FakeResponse()
    )
    provider = GoogleWebProvider(TranslationSettings(provider="google"))
    assert provider.translate("今日はどこに行くの？", []) == "Where are we going today?"


def test_google_provider_reports_network_failure(monkeypatch):
    import urllib.error

    def explode(*args, **kwargs):
        raise urllib.error.URLError("no route to host")

    monkeypatch.setattr("app.translation.translator.urllib.request.urlopen", explode)
    provider = GoogleWebProvider(TranslationSettings(provider="google"))
    with pytest.raises(TranslationError, match="Could not reach"):
        provider.translate("テスト", [])


def test_claude_provider_reports_missing_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    provider = build_provider(TranslationSettings(provider="claude"))
    ready, reason = provider.check_ready()
    assert ready is False
    assert "ANTHROPIC_API_KEY" in reason
