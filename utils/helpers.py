"""Small general-purpose helpers."""
import re
from datetime import datetime
from pathlib import Path


def now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def now_readable() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def safe_stem(filename: str) -> str:
    stem = Path(filename).stem or "image"
    return re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_") or "image"


def export_filename(original_name: str, kind: str, ext: str) -> str:
    """e.g. street_1_annotated_20261210_101500.png"""
    return f"{safe_stem(original_name)}_{kind}_{now_stamp()}.{ext.lstrip('.')}"


def describe_device() -> str:
    """Report CPU/GPU without importing torch at start-up when it is not installed."""
    try:
        import torch
        if torch.cuda.is_available():
            return f"GPU (CUDA): {torch.cuda.get_device_name(0)}"
    except Exception:
        pass
    return "CPU"
