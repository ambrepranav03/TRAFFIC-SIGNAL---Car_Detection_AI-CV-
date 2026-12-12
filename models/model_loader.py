"""First-run download and local reuse of the pretrained YOLO weights."""
import logging
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Optional

from config import settings as cfg
from core.errors import ModelLoadError

log = logging.getLogger(__name__)

MANUAL_HELP = (
    "Download '{name}' manually from https://github.com/ultralytics/assets/releases "
    "and place it in the folder:\n{folder}\nThen restart the application."
)


def weights_path(name: str = cfg.MODEL_NAME) -> Path:
    return cfg.WEIGHTS_DIR / name


def weights_available(name: str = cfg.MODEL_NAME) -> bool:
    p = weights_path(name)
    return p.exists() and p.stat().st_size >= cfg.MODEL_MIN_BYTES


def ensure_weights(
    name: str = cfg.MODEL_NAME,
    url: str = cfg.MODEL_URL,
    progress: Optional[Callable[[float], None]] = None,
) -> Path:
    """Return the local weight file, downloading it once if it is missing."""
    path = weights_path(name)
    if weights_available(name):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():                      # truncated / broken file from an old attempt
        path.unlink()
    tmp = path.with_suffix(path.suffix + ".part")
    log.info("Downloading model weights from %s", url)
    try:
        with urllib.request.urlopen(url, timeout=cfg.DOWNLOAD_TIMEOUT_S) as resp, open(tmp, "wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if progress and total:
                    progress(done / total)
        if tmp.stat().st_size < cfg.MODEL_MIN_BYTES:
            raise OSError("downloaded file is too small")
        tmp.replace(path)
    except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
        log.error("Model download failed: %s", exc)
        if tmp.exists():
            tmp.unlink()
        raise ModelLoadError(
            "The AI model file could not be downloaded (check your internet connection).\n"
            + MANUAL_HELP.format(name=name, folder=cfg.WEIGHTS_DIR)
        ) from exc
    return path
