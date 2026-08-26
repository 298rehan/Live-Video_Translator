#!/usr/bin/env python3
"""End-to-end check: Japanese audio out of the speakers, English captions back.

Plays generated Japanese speech through the normal Windows playback device and
runs the real pipeline against the loopback capture - the same path a movie
takes. Nothing here is mocked: real WASAPI capture, real Whisper, real
translation provider.

    python tools/e2e_check.py                    # default: small model, offline provider
    python tools/e2e_check.py --model tiny       # quicker, less accurate
    python tools/e2e_check.py --provider google  # exercise an online provider

Exits 0 when at least one English caption was produced.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings  # noqa: E402
from app.pipeline import SubtitleEvent, TranslationPipeline  # noqa: E402
from app.utils.logger import setup_logging  # noqa: E402

from tools.speak_japanese import DEFAULT_LINES, play_wav, synthesize_wav  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Full pipeline check over real system audio.")
    parser.add_argument("--model", default="small", help="tiny | base | small | medium")
    parser.add_argument("--provider", default="whisper", help="whisper | google | claude")
    parser.add_argument("--device", default="auto", help="auto | cuda | cpu")
    parser.add_argument("--wav", default="sample_ja.wav", help="reuse or create this WAV")
    parser.add_argument("--timeout", type=float, default=90.0, help="seconds to wait")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(args.log_level)

    wav_path = Path(args.wav)
    if not wav_path.exists():
        print("Generating Japanese test speech…")
        synthesize_wav(DEFAULT_LINES, wav_path)
    else:
        print(f"Using existing {wav_path}")

    settings = Settings()
    settings.asr.model_size = args.model
    settings.asr.device = args.device
    settings.translation.provider = args.provider

    pipeline = TranslationPipeline(settings)
    captions: list[str] = []
    finished = threading.Event()

    def on_subtitle(event: SubtitleEvent) -> None:
        if not event.state.visible:
            return
        text = event.state.text.replace("\n", " ")
        marker = "FINAL " if event.state.is_final else "partial"
        print(f"  [{marker}] {text}   ({event.latency_s:.2f}s)")
        if event.state.is_final and text not in captions:
            captions.append(text)

    def on_error(source: str, message: str) -> None:
        print(f"  !! {source}: {message.splitlines()[0]}")

    pipeline.on_subtitle = on_subtitle
    pipeline.on_error = on_error

    print(f"Loading Whisper '{args.model}' (first run downloads the model)…")
    started = time.monotonic()
    try:
        device_label = pipeline.preload_model()
    except Exception as exc:
        print(f"FAILED: could not load the model: {exc}")
        return 1
    print(f"Model ready on {device_label} in {time.monotonic() - started:.1f}s")

    try:
        pipeline.start()
    except Exception as exc:
        print(f"FAILED: could not start the pipeline: {exc}")
        return 1

    device = pipeline.device
    print(f"Capturing from: {device.name if device else 'unknown'}")
    print("Playing Japanese audio…\n")

    def play() -> None:
        try:
            play_wav(wav_path, blocking=True)
        finally:
            finished.set()

    threading.Thread(target=play, name="e2e-play", daemon=True).start()

    deadline = time.monotonic() + args.timeout
    # Keep going a few seconds past the end of playback so trailing speech is flushed.
    tail_until = None
    while time.monotonic() < deadline:
        pipeline.tick()
        time.sleep(0.1)
        if finished.is_set():
            if tail_until is None:
                tail_until = time.monotonic() + 6.0
            elif time.monotonic() > tail_until:
                break

    metrics = pipeline.metrics
    pipeline.stop()
    time.sleep(0.5)
    for _ in range(20):  # drain whatever the flush produced
        pipeline.tick()
        time.sleep(0.05)
    pipeline.shutdown()

    print("\n" + "-" * 58)
    print(f"Captions produced   : {len(captions)}")
    for caption in captions:
        print(f"  • {caption}")
    print(f"Average latency     : {metrics.latency_s:.2f}s")
    print(f"Realtime factor     : {metrics.realtime_factor:.2f}x")
    print(f"Dropped audio chunks: {metrics.dropped_audio_chunks}")
    print("-" * 58)

    if not captions:
        print("FAILED: no captions were produced.")
        print("Check that the WAV actually played to the default output device")
        print("(run: python tools/speak_japanese.py --play) and that Test Audio passes.")
        return 1
    print("PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
