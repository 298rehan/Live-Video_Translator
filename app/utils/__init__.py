"""Shared helpers: logging and compute-device detection."""

from app.utils.device import DeviceInfo, detect_device
from app.utils.logger import get_logger, setup_logging

__all__ = ["DeviceInfo", "detect_device", "get_logger", "setup_logging"]
