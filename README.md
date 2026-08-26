# LiveTranslate Overlay

**Live Japanese → English subtitles for anything playing on your Windows PC.**

Play a Japanese film in Chrome, VLC, Windows Media Player — anything at all.
LiveTranslate listens to your computer's audio output, recognises the Japanese
speech, translates it, and floats the English on top of the picture. The film
keeps its original Japanese audio; no dubbing, no voice, no upload.

```
Japanese audio:  「今日はどこに行くの？」

  ┌──────────────────────────────────────────┐
  │          Where are we going today?       │
  └──────────────────────────────────────────┘
```

---

## Table of contents

- [Features](#features)
- [Architecture](#architecture)
- [Requirements](#requirements)
- [Installation](#installation)
  - [CPU setup](#cpu-setup-default)
  - [NVIDIA GPU setup](#nvidia-gpu-setup-optional)
- [Running](#running)
- [How system audio capture works](#how-system-audio-capture-works)
- [Using it with a movie](#using-it-with-a-movie)
- [Configuration](#configuration)
- [Translation providers and privacy](#translation-providers-and-privacy)
- [Troubleshooting](#troubleshooting)
- [Performance tips](#performance-tips)
- [Testing](#testing)
- [Building a Windows executable](#building-a-windows-executable)
- [Project structure](#project-structure)
- [Future improvements](#future-improvements)

---

## Features

- **Captures Windows system audio** via WASAPI loopback — not a microphone. Works
  with Chrome, Edge, Firefox, VLC, Windows Media Player, and anything else that
  plays through your default output device.
- **Local Japanese speech recognition** with [faster-whisper]. Models `tiny`,
  `base`, `small` (default) and `medium`; `language="ja"` is set explicitly, so
  no time is wasted re-detecting the language.
- **Streaming, low-latency processing.** Speech is transcribed while it is still
  being spoken and the caption is revised in place, typically landing in the
  **0.5–2.0 s** range depending on model size and hardware. (Zero latency is not
  possible — the recogniser needs to hear the words first.)
- **Swappable translation.** Offline by default; Google Translate or Claude
  available if you want a different quality/latency trade-off.
- **Proper subtitle behaviour.** Revisions replace the line instead of stacking,
  duplicates are filtered, and a line stays up long enough to actually read.
- **Clean overlay.** Frameless, transparent, always on top, draggable, resizable,
  adjustable font/opacity/position, click-through so it never blocks the film.
- **System tray.** Run it in the background while you watch.
- **GPU when you have one, CPU when you don't.** CUDA is detected automatically
  and never required.
- **Nothing is recorded.** No video is uploaded, no audio is written to disk.

---

## Architecture

```
                    ┌───────────────────────────────┐
                    │  Windows playback (any app)   │
                    │  Chrome · VLC · WMP · Firefox │
                    └───────────────┬───────────────┘
                                    │  what you hear
                                    ▼
                    ┌───────────────────────────────┐
                    │  WASAPI loopback capture      │  app/audio/system_capture.py
                    │  48 kHz stereo → 16 kHz mono  │  app/audio/resampler.py
                    └───────────────┬───────────────┘
                                    │  bounded queue (oldest dropped)
                                    ▼
                    ┌───────────────────────────────┐
                    │  Voice activity detection     │  app/audio/vad.py
                    │  adaptive gate + segmentation │
                    └───────────────┬───────────────┘
                        partial ┌───┴───┐ final
                                ▼       ▼
                    ┌───────────────────────────────┐
                    │  faster-whisper (language=ja) │  app/speech/whisper_engine.py
                    │  CUDA if present, else CPU    │
                    └───────────────┬───────────────┘
                                    │  Japanese text  (or English directly)
                                    ▼
                    ┌───────────────────────────────┐
                    │  Translation provider         │  app/translation/translator.py
                    │  whisper · google · claude    │
                    └───────────────┬───────────────┘
                                    │  English text
                                    ▼
                    ┌───────────────────────────────┐
                    │  Subtitle manager             │  app/subtitle/subtitle_manager.py
                    │  revise · de-duplicate · time │
                    └───────────────┬───────────────┘
                                    ▼
                    ┌───────────────────────────────┐
                    │  Transparent always-on-top    │  app/ui/overlay.py
                    │  overlay (English only)       │
                    └───────────────────────────────┘
```

Each stage runs on its own thread with a bounded queue between them, so audio
capture never blocks and the UI never freezes. Under load, **in-progress
guesses are dropped and completed sentences are kept** — the caption stays close
to real time instead of drifting further behind.

### The two-pass vs one-pass choice

Whisper can output Japanese text (`transcribe`) *or* English text directly
(`translate`). With the default offline provider the app uses `translate` and
gets English from a single model pass — the fastest route by a wide margin. Pick
Google or Claude instead and it switches to `transcribe`, then sends the
Japanese text on to that provider.

---

## Requirements

| | |
|---|---|
| OS | Windows 10 or 11 |
| Python | 3.11 or newer (developed and tested on **3.14**) |
| RAM | 4 GB free for `small`, 8 GB for `medium` |
| Disk | ~1 GB for the `small` model, ~3 GB for `medium` |
| GPU | Optional. Any CUDA 12 capable NVIDIA GPU |
| Network | Only for the one-time model download (and online translation providers) |

**FFmpeg is not required.** Audio is handed to Whisper as in-memory NumPy
arrays, so there is nothing to decode from disk. If you have FFmpeg installed
for other reasons it does no harm; you can confirm it with:

```powershell
ffmpeg -version
```

**PyTorch is not required either.** Recognition runs on
[CTranslate2](https://github.com/OpenNMT/CTranslate2), which ships as a normal
wheel — no multi-gigabyte torch install, no CUDA Toolkit.

---

## Installation

```powershell
git clone <repository-url>
cd live-translator

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
```

Then verify the environment before doing anything else:

```powershell
python run.py --check
```

You should see something like:

```
Python           : 3.14.0
PyQt6            : OK
NumPy            : OK
faster-whisper   : OK
CTranslate2      : OK
PyAudioWPatch    : OK
Compute device   : CUDA (float16) - NVIDIA GPU detected (NVIDIA GeForce RTX 4050 Laptop GPU)
Loopback devices : 3 found
  * [22] Headphone (2- Realtek(R) Audio) [Loopback] (48000 Hz, 2 ch)
READY
```

### CPU setup (default)

Nothing extra to do — `pip install -r requirements.txt` is a complete CPU
install. `--check` will report `Compute device : CPU (int8)` and the app will
work. Use the `small` or `base` model on CPU.

### NVIDIA GPU setup (optional)

If `--check` reports `CPU` but you have an NVIDIA card, install the CUDA runtime
libraries. These are ordinary pip wheels — **you do not need the CUDA Toolkit or
a manual cuDNN install**:

```powershell
pip install -r requirements-cuda.txt
```

That installs `nvidia-cublas-cu12` and `nvidia-cudnn-cu12`. The app locates the
DLLs inside those packages automatically at startup
(`app/utils/device.py` registers them with `os.add_dll_directory`), so no `PATH`
editing is needed either.

Requirements: an NVIDIA GPU and a driver new enough for CUDA 12 (525 or later).
Check with `nvidia-smi`. Re-run `python run.py --check` afterwards; it should now
say `CUDA (float16)`.

If CUDA initialisation fails at runtime for any reason, the app logs a warning
and falls back to CPU rather than refusing to start.

---

## Running

```powershell
python run.py
```

On first launch a short setup screen appears: pick a Whisper model (`small` is
the default and the right choice for most people) and confirm the playback
device that will be captured. Press **Test Audio** with something playing to
check that loopback works before you start a film.

Command-line options:

| Command | What it does |
|---|---|
| `python run.py` | Normal start |
| `python run.py --check` | Environment report, no window |
| `python run.py --selftest` | Boots the UI, exercises the caption path, exits |
| `python run.py --reset-config` | Start from default settings |
| `python run.py --log-level DEBUG` | Verbose logging (**also logs recognised text**) |
| `python run.py --no-overlay` | Start with the overlay hidden |

---

## How system audio capture works

Windows exposes a **loopback** capture stream for every playback device: a
recording of exactly what is being sent to that device. LiveTranslate opens the
loopback stream of your default playback device using
[PyAudioWPatch] — a PyAudio fork whose PortAudio build exposes WASAPI loopback
devices as ordinary input devices.

What this means in practice:

- It records **what you hear**, whichever app produced it.
- It does **not** use your microphone, and never asks for microphone permission.
- The video file is never opened, uploaded, or even looked at.
- Audio is converted to 16 kHz mono in the capture callback and discarded as
  soon as it has been recognised. Nothing is written to disk.
- If you mute your speakers in Windows, the loopback stream goes silent too —
  turn the volume down instead of muting, or use headphones.

---

## Using it with a movie

1. Start the app: `python run.py`
2. Click **Start Translation**. The first start loads the Whisper model, which
   takes a few seconds (and downloads it the very first time).
3. Play your Japanese film — browser, VLC, whatever you like.
4. English subtitles appear at the bottom of the screen.
5. Drag the overlay where you want it: tick **Unlock overlay**, move it, resize
   from the corner, then untick. The position is remembered.
6. Close the control panel — the app keeps running in the system tray.

The original Japanese audio is untouched, and no English speech is ever
generated.

---

## Configuration

Settings live in `%APPDATA%\LiveTranslateOverlay\config.json` and are edited
through **Settings…** in the app. Everything below is adjustable:

**Speech recognition** — model (`tiny`/`base`/`small`/`medium`), device
(`auto`/`cuda`/`cpu`), compute type, CPU threads, beam sizes, model folder,
Whisper's own VAD filter.

**Translation** — provider, context lines, request timeout, Claude model.
Source is Japanese and target is English; this build is purpose-built for that
pair.

**Subtitles** — maximum lines, characters per line, minimum display time, hold
time, reading time per character, font size, background opacity, overlay
opacity, width, height, position, edge margin, click-through.

**Audio** — capture device, chunk size, input gain.

**Performance** — speech threshold, adaptive gate, minimum speech length,
end-of-speech silence, processing interval, maximum utterance length, pre-roll,
queue sizes, log level.

Logs are written to `%LOCALAPPDATA%\LiveTranslateOverlay\logs\livetranslate.log`
(rotating, 1 MB × 4). **Recognised and translated text is only logged at DEBUG
level**, which is off by default — a normal log file contains no content from
whatever you were watching.

---

## Translation providers and privacy

| Provider | Network | API key | Notes |
|---|---|---|---|
| `whisper` *(default)* | **No** | No | Whisper translates the audio straight to English in one pass. Fastest, fully offline. |
| `google` | Yes | No | Public Google Translate endpoint. Recognised Japanese **text** is sent to Google. |
| `claude` | Yes | Yes | Most natural output and the only provider that sees previous lines for context. Recognised Japanese **text** is sent to the Anthropic API. |

For `claude`, copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY`. Keys are
read from the environment only — they are never written to `config.json`.

**In every configuration:** your video is never uploaded, captured audio is never
saved, and no usage data is collected. With the default provider nothing leaves
your computer at all. The online providers receive recognised *text* only, and
the app tells you so in Settings before you switch.

If an online provider fails repeatedly (connection dropped, key rejected), the
app falls back to the offline translator and keeps captioning rather than
stopping.

Adding your own provider is a small subclass of `TranslationProvider` in
`app/translation/translator.py` plus one entry in the `_PROVIDERS` map — nothing
else in the pipeline changes.

---

## Troubleshooting

**"No Windows audio loopback device was found."**
A playback device must be enabled and set as default. Open *Settings → System →
Sound* and confirm an output device is active. If you use exclusive-mode audio
software (ASIO, some DAWs), close it first.

**Test Audio says it captured silence.**
Something must actually be playing while the test runs. Also check the audio is
going to the **default** Windows output — if the film is playing through a
different device, select that device's loopback in *Settings → Audio*.

**No subtitles appear, but Test Audio passes.**
- Some films have very quiet dialogue under loud music. Lower *Speech threshold*
  in *Settings → Performance* (e.g. −48 dBFS) or raise *Input gain* in
  *Settings → Audio*.
- Check the Activity log in the control panel for `No speech detected`.
- Try the **Test Translation** button — if that shows text, the overlay and the
  translation path are fine and the problem is audio or recognition.

**The model download fails, or Start sits on "Downloading…" forever.**
The first run needs internet access to fetch the model from HuggingFace. Check
any proxy or firewall. Once cached the app works fully offline.

If the download stalls at zero bytes and never recovers, HuggingFace's Xet
transfer backend is struggling with your connection. Force the plain HTTP
download instead — add this to `.env` (or set it in your shell before starting):

```
HF_HUB_DISABLE_XET=1
```

On a connection that drops large transfers, fetching the model once outside the
app is more reliable than doing it on first Start, because it resumes:

```powershell
$env:HF_HUB_DISABLE_XET = "1"
python -c "from huggingface_hub import snapshot_download; snapshot_download('Systran/faster-whisper-small')"
```

Re-run that command if it fails; it picks up where it left off. Substitute
`-tiny`, `-base` or `-medium` for other models. To relocate the cache, set
`HF_HOME` in `.env`.

**Subtitles lag further and further behind.**
Recognition is not keeping up. Use a smaller model, enable GPU (see above), or
raise *Processing interval* in *Settings → Performance*. The log warns with
`Audio buffer overflow` when this happens.

**"CUDA requested but unavailable."**
Install `requirements-cuda.txt` and check `nvidia-smi` reports a driver ≥ 525.
The app runs on CPU in the meantime.

**Recognition invents lines during quiet scenes.**
Whisper does this; the app already filters the usual stock phrases
(`ご視聴ありがとうございました`, "Thanks for watching!", …). If new ones appear,
raise the speech threshold so silence never reaches the recogniser.

**The overlay blocks clicks.**
Turn on *Let clicks pass through* in *Settings → Subtitles* (it is on by
default), and make sure *Unlock overlay* is not ticked.

**The overlay is off-screen after changing monitors.**
*Settings → Subtitles → Position* → `bottom`, which re-centres it on the current
screen.

---

## Performance tips

| Situation | Do this |
|---|---|
| Captions too slow | Smaller model (`base`), or enable GPU |
| Captions too inaccurate | Larger model (`small` → `medium`), ideally on GPU |
| Words clipped at the start of sentences | Raise *Pre-roll* (300 → 500 ms) |
| Sentences split too early | Raise *Silence ends a line after* (420 → 700 ms) |
| Captions flicker/change too fast | Raise *Minimum display* and *Hold after last update* |
| CPU pinned at 100 % | Raise *Processing interval*, lower *Beam size (final)* to 1 |
| Quiet film, no detection | Lower *Speech threshold*, raise *Input gain* |

Rough guide on this class of hardware (RTX 4050 laptop / i5-13420H):

| Model | GPU | CPU |
|---|---|---|
| `tiny` | very fast, rough Japanese | fast |
| `base` | fast | usable |
| `small` | **recommended** | usable, warm laptop |
| `medium` | good, needs ~5 GB VRAM | too slow for live use |

Memory is bounded by design: every queue has a maximum size, audio buffers are
released as soon as a stage is done with them, and the subtitle history is
capped. Nothing accumulates over a three-hour film.

---

## Testing

```powershell
pip install -r requirements-dev.txt

# Unit tests - resampler, VAD, subtitles, translation, config, text hygiene
python -m pytest tests -q

# Boot the real UI, exercise the caption path, exit
python run.py --selftest

# Full end-to-end check: synthesises Japanese speech, plays it through Windows,
# captures it back through loopback, and prints the English captions
python tools/e2e_check.py --model small
```

`tools/speak_japanese.py` generates the Japanese test audio on its own if you
want to play it manually:

```powershell
python tools/speak_japanese.py --play
```

---

## Building a Windows executable

```powershell
pip install pyinstaller
pyinstaller --noconfirm LiveTranslateOverlay.spec
```

The bundled app lands in `dist\LiveTranslateOverlay\` (about 325 MB, of which
`ctranslate2.dll` is 57 MB and Qt most of the rest). Launch it with:

```powershell
.\dist\LiveTranslateOverlay\LiveTranslateOverlay.exe
```

To check a build without clicking through the UI, the executable accepts the
same flags as `run.py` — `--selftest` exits 0 when the control panel, overlay
and caption path all work:

```powershell
.\dist\LiveTranslateOverlay\LiveTranslateOverlay.exe --selftest
echo $LASTEXITCODE
```

The provided spec file already handles the parts PyInstaller cannot work out on
its own: the `pyaudiowpatch` extension, CTranslate2's native DLLs, the
`faster_whisper` data files (its bundled Silero VAD model), and the `av` and
`onnxruntime` binaries.

A one-liner equivalent, if you prefer not to use the spec:

```powershell
pyinstaller --noconfirm --windowed --name LiveTranslateOverlay `
  --collect-all faster_whisper --collect-all ctranslate2 `
  --collect-all av --collect-all onnxruntime `
  --hidden-import pyaudiowpatch run.py
```

Notes:

- Whisper models are **not** bundled — the executable downloads the chosen model
  on first use, exactly like the source version.
- **GPU support follows your build environment.** If `requirements-cuda.txt` is
  installed in the venv you build from, the spec bundles the NVIDIA DLLs and the
  frozen app keeps GPU acceleration; if not, you get a smaller CPU-only bundle.
  The spec prints which one it made.
- Keep `.env` next to the executable if you use the Claude provider.
- Windows SmartScreen will warn about an unsigned executable the first time.

---

## Project structure

```
live-translator/
├── app/
│   ├── main.py                 entry point, CLI, self-test
│   ├── config.py               typed settings + JSON persistence
│   ├── pipeline.py             threads, queues, back-pressure policy
│   │
│   ├── audio/
│   │   ├── system_capture.py   WASAPI loopback capture
│   │   ├── resampler.py        streaming 48/44.1 kHz → 16 kHz mono
│   │   └── vad.py              adaptive gate + utterance segmentation
│   │
│   ├── speech/
│   │   └── whisper_engine.py   faster-whisper + hallucination filtering
│   │
│   ├── translation/
│   │   └── translator.py       provider interface, cache, fallback
│   │
│   ├── subtitle/
│   │   └── subtitle_manager.py revision, de-duplication, timing, wrapping
│   │
│   ├── ui/
│   │   ├── main_window.py      control panel
│   │   ├── overlay.py          transparent always-on-top subtitles
│   │   ├── settings.py         settings dialog
│   │   ├── first_run.py        first-run setup
│   │   ├── tray.py             system tray icon and menu
│   │   └── icons.py            runtime-drawn icon
│   │
│   └── utils/
│       ├── logger.py           rotating file + in-app log
│       └── device.py           CUDA detection and DLL discovery
│
├── tests/                      pytest suite (no audio hardware needed)
├── tools/
│   ├── speak_japanese.py       generate Japanese test speech
│   └── e2e_check.py            full loopback → caption check
│
├── requirements.txt            CPU install
├── requirements-cuda.txt       optional GPU runtime
├── requirements-dev.txt        tests and dev tools
├── LiveTranslateOverlay.spec   PyInstaller build
├── .env.example
└── run.py
```

---

## Future improvements

- Other source languages (Korean, Chinese) — the pipeline is language-agnostic;
  only the prompts and the `language="ja"` default are Japanese-specific.
- Optional bilingual display (Japanese above English).
- Export the session's subtitles to `.srt`.
- Per-application audio capture, so only the film is captured and not
  notification sounds.
- A local neural MT provider (CTranslate2 + Opus-MT) for offline translation
  that is better than Whisper's own.
- Speaker-aware colouring for multi-character dialogue.

---

## Licence and credits

Built on [faster-whisper], [CTranslate2](https://github.com/OpenNMT/CTranslate2),
[PyAudioWPatch], and [PyQt6](https://www.riverbankcomputing.com/software/pyqt/).
Whisper models are © OpenAI, released under MIT.

[faster-whisper]: https://github.com/SYSTRAN/faster-whisper
[PyAudioWPatch]: https://github.com/s0d3s/PyAudioWPatch
