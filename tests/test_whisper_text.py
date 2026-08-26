"""Transcript hygiene: hallucination filtering and repetition collapsing.

These run without loading a model, which is the point - the text rules are
where most of the caption quality lives.
"""

from __future__ import annotations

import pytest

from app.speech.whisper_engine import clean_transcript, collapse_repetition, is_hallucination


@pytest.mark.parametrize(
    "text",
    [
        "ご視聴ありがとうございました",
        "ご視聴ありがとうございました。",
        "チャンネル登録お願いします",
        "Thanks for watching!",
        "Thank you for watching",
        "Subtitles by the Amara.org community",
        "",
        "   ",
        "♪",
        "♪♪♪",
        "...",
        "。",
    ],
)
def test_known_hallucinations_are_rejected(text):
    assert is_hallucination(text)


@pytest.mark.parametrize(
    "text",
    [
        "今日はどこに行くの？",
        "Where are we going today?",
        "ありがとう、助かったよ",
        "I went to see a movie yesterday.",
    ],
)
def test_real_speech_is_kept(text):
    assert not is_hallucination(text)


def test_bracketed_annotations_are_stripped():
    assert clean_transcript("[Music] 今日はいい天気ですね") == "今日はいい天気ですね"
    assert clean_transcript("(拍手) ありがとうございます、皆さん") == "ありがとうございます、皆さん"


def test_music_only_lines_become_empty():
    assert clean_transcript("♪ ♪ ♪") == ""
    assert clean_transcript("[Music]") == ""


def test_whitespace_is_normalised():
    assert clean_transcript("  Where   are \n you  going?  ") == "Where are you going?"


def test_repeated_words_are_collapsed():
    collapsed = collapse_repetition("no no no no no no way")
    assert collapsed.split().count("no") <= 2
    assert collapsed.endswith("way")


def test_repeated_japanese_substring_is_collapsed():
    collapsed = collapse_repetition("はいはいはいはいはい")
    assert collapsed == "はいはい"


def test_repetition_collapse_preserves_the_remainder():
    assert collapse_repetition("ああああ、そうですね").endswith("、そうですね")


def test_short_legitimate_repetition_is_untouched():
    assert collapse_repetition("そうそう") == "そうそう"
    assert collapse_repetition("It is what it is") == "It is what it is"


def test_clean_transcript_applies_repetition_collapsing():
    assert len(clean_transcript("行く行く行く行く行く")) < len("行く行く行く行く行く")


def test_single_latin_character_is_treated_as_noise():
    assert is_hallucination("a")
    assert not is_hallucination("は")  # a real Japanese particle line
