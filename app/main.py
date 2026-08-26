"""Application entry point.

    python run.py                 start normally
    python run.py --check         non-GUI environment report (no window opens)
    python run.py --selftest      boot the GUI, exercise the pipeline, exit
    python run.py --reset-config  start from default settings
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

from app.config import APP_ID, Settings, load_env_file
from app.utils.logger import get_logger, setup_logging

log = get_logger(__name__)


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="LiveTranslate Overlay",
        description="Live Japanese → English subtitles from Windows system audio.",
    )
    parser.add_argument("--check", action="store_true", help="print an environment report and exit")
    parser.add_argument("--selftest", action="store_true", help="start the UI, run a self-test, exit")
    parser.add_argument("--reset-config", action="store_true", help="ignore the saved configuration")
    parser.add_argument("--log-level", default=None, help="DEBUG, INFO, WARNING or ERROR")
    parser.add_argument(
        "--no-overlay", action="store_true", help="start with the overlay hidden"
    )
    return parser.parse_args(argv)


def _set_windows_app_id() -> None:
    """Give Windows a stable AppUserModelID so the taskbar icon is ours."""
    if not sys.platform.startswith("win"):
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
    except Exception:
        pass


def run_check() -> int:
    """Report on the environment without creating a window."""
    from app.audio.system_capture import list_loopback_devices
    from app.utils.device import detect_device

    print("LiveTranslate Overlay - environment check")
    print("-" * 58)
    print(f"Python           : {sys.version.split()[0]} ({sys.executable})")

    ok = True
    for module, label in (
        ("PyQt6.QtWidgets", "PyQt6"),
        ("numpy", "NumPy"),
        ("faster_whisper", "faster-whisper"),
        ("ctranslate2", "CTranslate2"),
        ("pyaudiowpatch", "PyAudioWPatch"),
    ):
        try:
            __import__(module)
            print(f"{label:<17}: OK")
        except Exception as exc:
            ok = False
            print(f"{label:<17}: MISSING ({exc})")

    info = detect_device("auto", "auto")
    print(f"Compute device   : {info.label} - {info.detail}")

    try:
        devices = list_loopback_devices()
    except Exception as exc:
        devices = []
        print(f"Loopback devices : ERROR ({exc})")
    if devices:
        print(f"Loopback devices : {len(devices)} found")
        for device in devices:
            marker = "*" if device.is_default else " "
            print(f"  {marker} [{device.index}] {device.name} "
                  f"({device.sample_rate} Hz, {device.channels} ch)")
    else:
        ok = False
        print("Loopback devices : none - system audio capture will not work")

    settings = Settings.load()
    print(f"Config file      : {Settings.config_path()}")
    print(f"Whisper model    : {settings.asr.model_size}")
    print(f"Translation      : {settings.translation.provider}")
    print("-" * 58)
    print("READY" if ok else "PROBLEMS FOUND - see above")
    return 0 if ok else 1


def run_selftest(settings: Settings) -> int:
    """Start the real UI, push a sample through it, and exit.

    Verifies that every window constructs, the overlay renders text, and the
    subtitle/translation path works - without needing audio or a video.
    """
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QApplication

    from app.pipeline import SAMPLE_SENTENCES
    from app.ui.main_window import MainWindow

    failures = []

    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow(settings)
    window.show()
    window.overlay.show()

    def stage_one() -> None:
        print("[selftest] control panel + overlay constructed")
        japanese, english = SAMPLE_SENTENCES[0]
        state = window.pipeline.subtitles.update(english, utterance_id=1, is_final=True)
        if state is None or not state.visible:
            failures.append("subtitle manager did not produce a visible state")
        else:
            window.overlay.set_text(state.text)
            print(f"[selftest] overlay text  : {state.text!r}")

        # A revision of the same utterance must replace, not duplicate.
        revised = window.pipeline.subtitles.update(
            "Hello. How are you doing?", utterance_id=1, is_final=True
        )
        if revised is None:
            failures.append("revision of an in-flight subtitle was dropped")
        duplicate = window.pipeline.subtitles.update(
            "Hello. How are you doing?", utterance_id=1, is_final=True
        )
        if duplicate is not None:
            failures.append("identical repeat was not de-duplicated")
        print(f"[selftest] sample source : {japanese!r}")

    def stage_two() -> None:
        # Start from a clean slate so the sample cannot be suppressed as a
        # duplicate of what stage one put on screen.
        window.clear_subtitles()
        if window.overlay.label.text().strip():
            failures.append("clear_subtitles left text on the overlay")
        if not window.overlay.isVisible():
            failures.append("overlay is not visible")
        if window.overlay.width() < 200 or window.overlay.height() < 40:
            failures.append(f"overlay geometry looks wrong: {window.overlay.geometry()}")
        if not window.tray.isVisible():
            print("[selftest] note: no system tray available in this session")
        window.test_translation()

    def finish() -> None:
        text = window.overlay.label.text()
        print(f"[selftest] final overlay : {text!r}")
        expected = SAMPLE_SENTENCES[0][1]
        if not text.strip():
            failures.append("Test Translation produced no subtitle")
        elif text.strip() != expected:
            print(f"[selftest] note: provider output differs from the reference {expected!r}")
        print(f"[selftest] pipeline state: {window.pipeline.state.label}")
        window.pipeline.shutdown()
        app.quit()

    QTimer.singleShot(400, stage_one)
    QTimer.singleShot(900, stage_two)
    QTimer.singleShot(3500, finish)
    app.exec()

    if failures:
        print("[selftest] FAILED")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("[selftest] PASSED")
    return 0


def main(argv=None) -> int:
    args = _parse_args(argv)

    load_env_file(Path(__file__).resolve().parent.parent / ".env")
    settings = Settings() if args.reset_config else Settings.load()
    if args.log_level:
        settings.app.log_level = args.log_level.upper()
    log_path = setup_logging(settings.app.log_level)
    log.info("LiveTranslate Overlay starting (log: %s)", log_path or "console only")

    if args.check:
        return run_check()

    _set_windows_app_id()

    if args.no_overlay:
        settings.overlay.visible = False

    from PyQt6.QtWidgets import QApplication, QMessageBox

    app = QApplication(sys.argv)
    app.setApplicationName("LiveTranslate Overlay")
    app.setOrganizationName("LiveTranslate")
    app.setQuitOnLastWindowClosed(False)  # the tray keeps the app alive

    if args.selftest:
        return run_selftest(settings)

    try:
        if not settings.app.first_run_done:
            from app.ui.first_run import FirstRunDialog

            dialog = FirstRunDialog(settings)
            if not dialog.exec():
                log.info("First-run setup cancelled; exiting")
                return 0

        from app.ui.main_window import MainWindow

        window = MainWindow(settings)
        window.show()
        return app.exec()
    except Exception as exc:  # a crash should say something useful
        log.critical("Fatal error: %s\n%s", exc, traceback.format_exc())
        QMessageBox.critical(
            None,
            "LiveTranslate Overlay",
            f"The application could not start.\n\n{exc}\n\n"
            "See the log file for details:\n"
            f"{log_path or 'console output'}",
        )
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
