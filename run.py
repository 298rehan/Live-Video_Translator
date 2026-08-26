#!/usr/bin/env python3
"""LiveTranslate Overlay launcher.

    python run.py

Kept as a thin wrapper so the project runs from a source checkout without being
installed, and so PyInstaller has a single obvious entry point.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `python run.py` from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.main import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
