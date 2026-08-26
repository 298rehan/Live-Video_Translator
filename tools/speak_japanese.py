#!/usr/bin/env python3
"""Generate Japanese speech for testing, and optionally play it.

Used to exercise the whole pipeline without hunting down a Japanese film:
the generated audio is played through the normal Windows playback device, so
LiveTranslate captures it via loopback exactly as it would capture a movie.

    python tools/speak_japanese.py                    # write sample_ja.wav
    python tools/speak_japanese.py --play             # write it and play it
    python tools/speak_japanese.py --text "こんにちは"  # your own line

Needs `edge-tts` (in requirements-dev.txt) and an internet connection - it is a
development helper, not part of the application.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DEFAULT_LINES = [
    "こんにちは。元気ですか？",
    "今日はどこに行くの？",
    "昨日、映画を見に行った。",
    "ちょっと待ってください。",
]
DEFAULT_VOICE = "ja-JP-NanamiNeural"
SAMPLE_RATE = 16000


async def _synthesize(text: str, voice: str, destination: Path) -> None:
    import edge_tts

    communicate = edge_tts.Communicate(text, voice, rate="-10%")
    await communicate.save(str(destination))


def synthesize_wav(
    lines: list[str],
    output: Path,
    voice: str = DEFAULT_VOICE,
    gap_seconds: float = 0.9,
) -> Path:
    """Render `lines` to a 16 kHz mono PCM WAV with pauses between them."""
    from faster_whisper.audio import decode_audio  # bundled decoder, no ffmpeg needed

    pieces: list[np.ndarray] = []
    silence = np.zeros(int(SAMPLE_RATE * gap_seconds), dtype=np.float32)

    with tempfile.TemporaryDirectory() as work_dir:
        for index, line in enumerate(lines):
            mp3_path = Path(work_dir) / f"line-{index}.mp3"
            print(f"  synthesising: {line}")
            asyncio.run(_synthesize(line, voice, mp3_path))
            audio = decode_audio(str(mp3_path), sampling_rate=SAMPLE_RATE)
            pieces.append(np.asarray(audio, dtype=np.float32))
            pieces.append(silence)

    combined = np.concatenate([silence] + pieces) if pieces else silence
    peak = float(np.max(np.abs(combined))) or 1.0
    combined = (combined / peak) * 0.85  # loud enough to clear the VAD gate

    output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes((combined * 32767).astype("<i2").tobytes())

    duration = len(combined) / SAMPLE_RATE
    print(f"Wrote {output} ({duration:.1f}s)")
    return output


def play_wav(path: Path, blocking: bool = True) -> None:
    """Play a WAV through the default Windows playback device."""
    import winsound

    flags = winsound.SND_FILENAME
    if not blocking:
        flags |= winsound.SND_ASYNC
    winsound.PlaySound(str(path), flags)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Japanese test speech.")
    parser.add_argument("--out", default="sample_ja.wav", help="output WAV path")
    parser.add_argument("--text", action="append", help="line to speak (repeatable)")
    parser.add_argument("--voice", default=DEFAULT_VOICE)
    parser.add_argument("--play", action="store_true", help="play the file afterwards")
    args = parser.parse_args()

    lines = args.text or DEFAULT_LINES
    try:
        output = synthesize_wav(lines, Path(args.out), args.voice)
    except ImportError:
        print("edge-tts is not installed. Run: pip install -r requirements-dev.txt")
        return 1
    except Exception as exc:
        print(f"Speech synthesis failed: {exc}")
        return 1

    if args.play:
        print("Playing…")
        play_wav(output, blocking=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
