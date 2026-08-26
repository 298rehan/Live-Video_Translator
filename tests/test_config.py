"""Configuration persistence, validation and clamping."""

from __future__ import annotations

import json

from app.config import Settings


def test_defaults_match_the_documented_behaviour():
    settings = Settings()
    assert settings.asr.model_size == "small"
    assert settings.asr.language == "ja"
    assert settings.translation.source == "ja"
    assert settings.translation.target == "en"
    assert settings.translation.provider == "whisper"
    assert settings.overlay.position == "bottom"
    assert settings.app.first_run_done is False


def test_save_and_load_round_trip(tmp_path):
    path = tmp_path / "config.json"
    settings = Settings()
    settings.asr.model_size = "medium"
    settings.overlay.font_size = 44
    settings.translation.provider = "google"
    settings.audio.device_index = 7
    assert settings.save(path)

    loaded = Settings.load(path)
    assert loaded.asr.model_size == "medium"
    assert loaded.overlay.font_size == 44
    assert loaded.translation.provider == "google"
    assert loaded.audio.device_index == 7


def test_missing_file_yields_defaults(tmp_path):
    loaded = Settings.load(tmp_path / "absent.json")
    assert loaded.asr.model_size == "small"


def test_corrupt_file_yields_defaults_instead_of_raising(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("{not json at all", encoding="utf-8")
    assert Settings.load(path).asr.model_size == "small"


def test_non_object_json_yields_defaults(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")
    assert Settings.load(path).asr.model_size == "small"


def test_unknown_keys_are_ignored(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps({"asr": {"model_size": "base", "invented": 1}, "nonsense": {}}),
        encoding="utf-8",
    )
    assert Settings.load(path).asr.model_size == "base"


def test_invalid_values_are_replaced_or_clamped():
    settings = Settings()
    settings.asr.model_size = "enormous"
    settings.asr.device = "quantum"
    settings.translation.provider = "carrier-pigeon"
    settings.overlay.position = "diagonal"
    settings.overlay.font_size = 900
    settings.overlay.background_opacity = 4.5
    settings.vad.end_silence_ms = 1
    settings.validate()

    assert settings.asr.model_size == "small"
    assert settings.asr.device == "auto"
    assert settings.translation.provider == "whisper"
    assert settings.overlay.position == "bottom"
    assert settings.overlay.font_size == 96
    assert settings.overlay.background_opacity == 1.0
    assert settings.vad.end_silence_ms == 150


def test_wrong_types_in_file_do_not_break_loading(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps({"overlay": {"font_size": "not a number", "width": 1200}}),
        encoding="utf-8",
    )
    loaded = Settings.load(path)
    assert loaded.overlay.font_size == 30  # kept the default
    assert loaded.overlay.width == 1200  # the valid neighbour still applied


def test_optional_device_index_accepts_null(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"audio": {"device_index": None}}), encoding="utf-8")
    assert Settings.load(path).audio.device_index is None


def test_clone_is_independent():
    original = Settings()
    copy = original.clone()
    copy.overlay.font_size = 60
    copy.asr.model_size = "tiny"
    assert original.overlay.font_size == 30
    assert original.asr.model_size == "small"


def test_api_keys_come_from_the_environment_only(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-value")
    assert Settings.api_key_for("claude") == "sk-test-value"
    assert Settings.api_key_for("google") == ""

    # The key must never be persisted to disk.
    assert "sk-test-value" not in json.dumps(Settings().__dict__, default=str)


def test_saved_file_contains_no_key_fields(tmp_path):
    path = tmp_path / "config.json"
    Settings().save(path)
    contents = path.read_text(encoding="utf-8")
    assert "api_key" not in contents.lower()
