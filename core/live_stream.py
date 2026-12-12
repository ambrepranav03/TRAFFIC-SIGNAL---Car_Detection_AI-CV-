"""Live camera input: USB/built-in webcam, or an IP camera / traffic-signal camera stream URL."""
import collections
import os
import time
from typing import Iterator, Optional, Union
from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np
import pandas as pd

from config import settings as cfg
from core.errors import LiveStreamError


def parse_source(kind: str, value: Union[str, int]) -> Union[int, str]:
    """kind: 'webcam' (device index) or 'url' (rtsp/http stream)."""
    if kind == "webcam":
        try:
            idx = int(value)
        except (TypeError, ValueError):
            raise LiveStreamError("The camera number must be a whole number such as 0 or 1.") from None
        if idx < 0 or idx > 20:
            raise LiveStreamError("The camera number must be between 0 and 20.")
        return idx
    url = str(value or "").strip()
    if not url.lower().startswith(cfg.STREAM_SCHEMES):
        raise LiveStreamError("The stream address must start with rtsp://, http:// or https://")
    return url


def mask_url(url: str) -> str:
    """Hide user:password in a camera URL before showing it on screen."""
    try:
        p = urlsplit(url)
        if p.username or p.password:
            host = p.hostname or ""
            if p.port:
                host += f":{p.port}"
            return urlunsplit((p.scheme, f"***:***@{host}", p.path, p.query, p.fragment))
    except ValueError:
        pass
    return url


def open_capture(source: Union[int, str]) -> cv2.VideoCapture:
    if isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(source)
    else:
        cap = cv2.VideoCapture(source)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)          # keep latency low where the backend supports it
    except Exception:
        pass
    if not cap.isOpened():
        cap.release()
        if isinstance(source, int):
            raise LiveStreamError(
                f"Camera {source} could not be opened. Check that it is connected, not used by another "
                "program, and that camera access is allowed in Windows Settings > Privacy > Camera.")
        raise LiveStreamError(
            "The camera stream could not be opened. Check the address, username/password, that the camera "
            "is on the same network, and that the stream is H.264/MJPEG.")
    return cap


def frames(cap, stride: int = 1, max_failures: int = cfg.LIVE_MAX_CONSECUTIVE_FAILURES,
           max_seconds: Optional[float] = None) -> Iterator[np.ndarray]:
    """Yield every `stride`-th frame (the others are only grabbed, which is cheap).

    Raises LiveStreamError if the stream keeps failing. Stops after max_seconds if given.
    """
    stride = max(1, int(stride))
    start = time.monotonic()
    failures = 0
    n = 0
    while True:
        if max_seconds is not None and time.monotonic() - start > max_seconds:
            return
        if n % stride != 0:
            ok = cap.grab()
            frame = None
        else:
            ok, frame = cap.read()
        if not ok or (n % stride == 0 and frame is None):
            failures += 1
            if failures >= max_failures:
                raise LiveStreamError("The camera stopped sending images (connection lost).")
            time.sleep(0.05)
            continue
        failures = 0
        n += 1
        if frame is not None:
            yield frame


class LiveLog:
    """Rolling per-frame counts for the live chart and for CSV export."""

    def __init__(self, maxlen: int = 5000):
        self.rows = collections.deque(maxlen=maxlen)
        self.t0 = time.monotonic()

    def add(self, cars: int, blue: int, other: int, people: int) -> None:
        self.rows.append({"Time (s)": round(time.monotonic() - self.t0, 1), "Cars": cars, "Blue Cars": blue,
                          "Other-colour Cars": other, "Pedestrians": people})

    def dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(list(self.rows), columns=["Time (s)", "Cars", "Blue Cars", "Other-colour Cars", "Pedestrians"])
