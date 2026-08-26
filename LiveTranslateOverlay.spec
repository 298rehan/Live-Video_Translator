# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller build for LiveTranslate Overlay.

    pyinstaller --noconfirm LiveTranslateOverlay.spec
    .\\dist\\LiveTranslateOverlay\\LiveTranslateOverlay.exe

The packages collected below all carry things PyInstaller's static analysis
cannot see on its own:

* faster_whisper  - bundled Silero VAD model and other data files
* ctranslate2     - native inference DLLs
* av              - the bundled FFmpeg libraries
* onnxruntime     - native runtime DLLs (used by the VAD)
* pyaudiowpatch   - the patched PortAudio extension
* tokenizers      - the Rust extension module
* huggingface_hub - needed for the first-run model download

Whisper models are deliberately NOT bundled; the executable downloads the
selected model on first use, exactly like running from source.
"""

from PyInstaller.utils.hooks import collect_all

datas = []
binaries = []
hiddenimports = ["pyaudiowpatch"]

for package in (
    "faster_whisper",
    "ctranslate2",
    "av",
    "onnxruntime",
    "pyaudiowpatch",
    "tokenizers",
    "huggingface_hub",
):
    package_datas, package_binaries, package_hidden = collect_all(package)
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_hidden

# Optional: if the CUDA runtime wheels are installed, bundle their DLLs so the
# frozen app keeps GPU acceleration. Without them the build still works, on CPU.
try:
    import nvidia
    from pathlib import Path

    for root in nvidia.__path__:
        for dll in Path(root).glob("*/bin/*.dll"):
            binaries.append((str(dll), f"nvidia/{dll.parent.parent.name}/bin"))
    print(f"[spec] bundling {len([b for b in binaries if 'nvidia' in b[1]])} NVIDIA DLLs")
except ImportError:
    print("[spec] NVIDIA runtime not installed - building a CPU-only bundle")

datas += [("README.md", "."), (".env.example", ".")]

a = Analysis(
    ["run.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # Nothing here is used; excluding them keeps the bundle a lot smaller.
    excludes=[
        "torch",
        "tensorflow",
        "matplotlib",
        "scipy",
        "pandas",
        "PyQt6.QtWebEngineCore",
        "PyQt6.QtWebEngineWidgets",
        "PyQt6.Qt3DCore",
        "PyQt6.QtBluetooth",
        "PyQt6.QtQuick3D",
        "tkinter",
        "pytest",
        "edge_tts",
    ],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="LiveTranslateOverlay",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,          # no console window: this is a desktop app
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="LiveTranslateOverlay",
)
