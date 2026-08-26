"""Compute-device detection for CTranslate2 / faster-whisper.

CUDA is strictly optional. The whole application runs on CPU; if an NVIDIA GPU
with a usable CUDA 12 runtime is present we use it because it makes the
`small` and `medium` models several times faster.

On Windows, CTranslate2 needs cuBLAS and cuDNN DLLs on the DLL search path.
Rather than asking the user to install the CUDA Toolkit, we support the pip
packages `nvidia-cublas-cu12` and `nvidia-cudnn-cu12` and register their `bin`
directories with `os.add_dll_directory()` before CTranslate2 is imported.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List

from app.utils.logger import get_logger

log = get_logger(__name__)

_dll_dirs_registered = False
_dll_dir_handles: List[object] = []  # keep the handles alive for process lifetime


@dataclass(frozen=True)
class DeviceInfo:
    """Result of probing for a usable compute device."""

    device: str  # "cuda" or "cpu"
    compute_type: str  # e.g. "float16" or "int8"
    cuda_available: bool
    detail: str  # human-readable, shown in the UI

    @property
    def label(self) -> str:
        return f"{self.device.upper()} ({self.compute_type})"


def register_cuda_dll_directories() -> List[Path]:
    """Add pip-installed NVIDIA library folders to the Windows DLL search path.

    Must run before `ctranslate2` is imported to have any effect. Returns the
    directories that were registered (empty list on non-Windows or if the
    NVIDIA packages are not installed).
    """
    global _dll_dirs_registered
    if _dll_dirs_registered or not sys.platform.startswith("win"):
        return []
    _dll_dirs_registered = True

    registered: List[Path] = []
    try:
        import nvidia  # type: ignore
    except ImportError:
        return registered

    for package_root in getattr(nvidia, "__path__", []):
        root = Path(package_root)
        if not root.is_dir():
            continue
        # Layout is  nvidia/<component>/bin/*.dll  on Windows.
        for candidate in sorted(root.glob("*/bin")):
            if not candidate.is_dir():
                continue
            try:
                _dll_dir_handles.append(os.add_dll_directory(str(candidate)))
                registered.append(candidate)
            except OSError as exc:  # pragma: no cover - depends on local install
                log.debug("Could not add DLL directory %s: %s", candidate, exc)

    if registered:
        # Some CTranslate2 builds resolve via PATH rather than the DLL directory API.
        os.environ["PATH"] = os.pathsep.join(
            [str(p) for p in registered] + [os.environ.get("PATH", "")]
        )
        log.info("Registered %d NVIDIA library folder(s) for CUDA", len(registered))
    return registered


def _cuda_device_count() -> int:
    """Number of CUDA devices CTranslate2 can actually see (0 on any failure)."""
    register_cuda_dll_directories()
    try:
        import ctranslate2  # imported lazily: pulls in native libs
    except Exception as exc:  # pragma: no cover - only when install is broken
        log.warning("CTranslate2 is not importable: %s", exc)
        return 0
    try:
        return int(ctranslate2.get_cuda_device_count())
    except Exception as exc:
        log.debug("CUDA device probe failed: %s", exc)
        return 0


def detect_device(preferred: str = "auto", compute_type: str = "auto") -> DeviceInfo:
    """Pick the compute device, honouring an explicit preference when possible.

    `preferred` is one of "auto", "cuda", "cpu". A request for "cuda" on a
    machine without CUDA falls back to CPU with a warning rather than failing:
    the application must always be able to run.
    """
    preferred = (preferred or "auto").lower()

    if preferred == "cpu":
        resolved_compute = compute_type if compute_type != "auto" else "int8"
        return DeviceInfo("cpu", resolved_compute, _cuda_device_count() > 0, "CPU (selected in settings)")

    count = _cuda_device_count()
    if count > 0:
        resolved_compute = compute_type if compute_type != "auto" else "float16"
        name = _cuda_device_name()
        detail = f"NVIDIA GPU detected ({name})" if name else f"{count} CUDA device(s) detected"
        return DeviceInfo("cuda", resolved_compute, True, detail)

    resolved_compute = compute_type if compute_type != "auto" else "int8"
    if preferred == "cuda":
        detail = "CUDA requested but unavailable - falling back to CPU"
        log.warning(
            "CUDA was requested but no usable CUDA device was found. "
            "Install requirements-cuda.txt and check your NVIDIA driver. Using CPU."
        )
    else:
        detail = "No CUDA device found - using CPU"
    return DeviceInfo("cpu", resolved_compute, False, detail)


def _cuda_device_name() -> str:
    """Best-effort GPU model name via nvidia-smi; empty string if unavailable."""
    import subprocess

    try:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=creationflags,
        )
        if out.returncode == 0:
            return out.stdout.strip().splitlines()[0].strip()
    except Exception:  # nvidia-smi missing, or not on PATH
        pass
    return ""


def cpu_thread_default() -> int:
    """A sensible CTranslate2 thread count: physical-ish cores, capped."""
    cores = os.cpu_count() or 4
    return max(1, min(8, cores // 2))
