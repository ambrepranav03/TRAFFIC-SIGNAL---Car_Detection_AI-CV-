"""Safe image loading and encoding helpers."""
import io
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from config import settings as cfg
from core.errors import ImageLoadError


def load_image_bytes(data: bytes, filename: str = "image") -> np.ndarray:
    """Validate and decode an uploaded image into an OpenCV BGR array."""
    ext = Path(filename).suffix.lower()
    if ext not in cfg.SUPPORTED_EXTENSIONS:
        raise ImageLoadError(
            f"Unsupported file type '{ext or 'unknown'}'. Please upload a JPG, JPEG or PNG image."
        )
    if not data:
        raise ImageLoadError("The uploaded file is empty.")
    if len(data) > cfg.MAX_FILE_MB * 1024 * 1024:
        raise ImageLoadError(f"The file is larger than {cfg.MAX_FILE_MB} MB. Please upload a smaller image.")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()                               # cheap corruption check
        img = Image.open(io.BytesIO(data))
        width, height = img.size                         # read before decoding pixels
        if width * height > cfg.MAX_PIXELS:
            raise ImageLoadError(
                f"The image is too large ({width}x{height} px). Maximum is about "
                f"{cfg.MAX_PIXELS // 1_000_000} megapixels."
            )
        img = ImageOps.exif_transpose(img)               # respect phone-camera rotation
        rgb = np.asarray(img.convert("RGB"))
    except ImageLoadError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise ImageLoadError("This file is not a valid or readable image (it may be corrupted).") from None
    except MemoryError:
        raise ImageLoadError("The image is too large for the memory available on this computer.") from None
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def load_image_path(path) -> np.ndarray:
    p = Path(path)
    try:
        return load_image_bytes(p.read_bytes(), p.name)
    except OSError:
        raise ImageLoadError("The image file could not be opened.") from None


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def encode_image(img_bgr: np.ndarray, fmt: str = "png") -> bytes:
    fmt = fmt.lower().lstrip(".")
    if fmt in ("jpg", "jpeg"):
        ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    else:
        ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise ImageLoadError("The image could not be encoded for download.")
    return buf.tobytes()


def image_size(img: np.ndarray) -> Tuple[int, int]:
    """(width, height)"""
    return img.shape[1], img.shape[0]
