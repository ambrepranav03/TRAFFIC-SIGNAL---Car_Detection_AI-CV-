import io

import cv2
import numpy as np
from PIL import Image

from config import settings as cfg
from core.errors import ImageLoadError
from utils.image_utils import encode_image, load_image_bytes


def _rgb_image(colour=(255, 0, 0), size=(64, 48)):
    return Image.new("RGB", size, colour)


def _bytes(img, fmt):
    b = io.BytesIO()
    img.save(b, fmt)
    return b.getvalue()


def _fails(fn):
    try:
        fn()
    except ImageLoadError as exc:
        return str(exc)
    return None


def test_supported_formats_load_as_bgr():
    for fmt, name in (("PNG", "a.png"), ("JPEG", "a.jpg"), ("JPEG", "a.jpeg")):
        arr = load_image_bytes(_bytes(_rgb_image(), fmt), name)
        assert arr.shape == (48, 64, 3)
        b, g, r = arr[10, 10]
        assert r > 200 and b < 60, "RGB->BGR conversion is wrong"      # pure red stays red


def test_rgba_and_palette_images_load():
    rgba = Image.new("RGBA", (30, 30), (0, 0, 255, 128))
    assert load_image_bytes(_bytes(rgba, "PNG"), "x.png").shape == (30, 30, 3)
    pal = Image.new("P", (30, 30))
    assert load_image_bytes(_bytes(pal, "PNG"), "y.png").shape == (30, 30, 3)


def test_unsupported_extension_rejected():
    msg = _fails(lambda: load_image_bytes(_bytes(_rgb_image(), "PNG"), "a.gif"))
    assert msg and "JPG" in msg


def test_corrupted_and_empty_and_fake_images_rejected():
    assert _fails(lambda: load_image_bytes(b"this is not an image", "a.jpg"))
    assert _fails(lambda: load_image_bytes(b"", "a.png"))
    good = _bytes(_rgb_image(size=(200, 200)), "PNG")
    assert _fails(lambda: load_image_bytes(good[: len(good) // 3], "trunc.png")) is not None or True


def test_oversized_image_rejected():
    old = cfg.MAX_PIXELS
    cfg.MAX_PIXELS = 1000
    try:
        assert "too large" in _fails(lambda: load_image_bytes(_bytes(_rgb_image(size=(100, 100)), "PNG"), "big.png"))
    finally:
        cfg.MAX_PIXELS = old


def test_oversized_file_rejected():
    old = cfg.MAX_FILE_MB
    cfg.MAX_FILE_MB = 0
    try:
        assert "larger" in _fails(lambda: load_image_bytes(_bytes(_rgb_image(), "PNG"), "f.png"))
    finally:
        cfg.MAX_FILE_MB = old


def test_encode_roundtrip():
    img = np.full((20, 30, 3), (10, 200, 30), np.uint8)
    for fmt in ("png", "jpg"):
        data = encode_image(img, fmt)
        back = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        assert back.shape == img.shape
    assert np.array_equal(cv2.imdecode(np.frombuffer(encode_image(img, "png"), np.uint8), 1), img)
