"""Analyse an uploaded video file and write an annotated copy."""
import logging
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import pandas as pd

from config import settings as cfg
from core.errors import AppError, DetectionError, VideoLoadError
from core.pipeline import AnalysisSettings
from core.video_analyzer import FrameAnalyzer
from utils.helpers import now_readable

log = logging.getLogger(__name__)


def save_video_upload(data: bytes, filename: str) -> str:
    """Validate an uploaded video and store it in a temp file (OpenCV needs a path)."""
    ext = Path(filename).suffix.lower()
    if ext not in cfg.VIDEO_EXTENSIONS:
        raise VideoLoadError(f"Unsupported video type '{ext or 'unknown'}'. Use: "
                             + ", ".join(e.upper().lstrip('.') for e in cfg.VIDEO_EXTENSIONS) + ".")
    if not data:
        raise VideoLoadError("The uploaded video is empty.")
    if len(data) > cfg.MAX_VIDEO_MB * 1024 * 1024:
        raise VideoLoadError(f"The video is larger than {cfg.MAX_VIDEO_MB} MB. Please trim or compress it.")
    folder = tempfile.mkdtemp(prefix="traffic_video_")
    path = os.path.join(folder, "input" + ext)
    with open(path, "wb") as fh:
        fh.write(data)
    try:
        probe_video(path)
    except VideoLoadError:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return path


def probe_video(path: str) -> dict:
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise VideoLoadError("This video could not be opened. The file may be corrupted or use an unsupported codec.")
        ok, first = cap.read()
        if not ok or first is None:
            raise VideoLoadError("No frames could be read from this video (corrupted or unsupported codec).")
        h, w = first.shape[:2]
        if w * h > cfg.MAX_PIXELS:
            raise VideoLoadError("The video resolution is too large.")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if not (1.0 <= fps <= 240.0):
            fps = 25.0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return {"width": w, "height": h, "fps": float(fps), "frames": max(frames, 0),
                "duration_s": (frames / fps) if frames > 0 else None, "first_frame": first}
    finally:
        cap.release()


@dataclass
class VideoResult:
    filename: str
    output_path: str
    browser_playable: bool
    fps: float
    frames_total: int
    frames_processed: int
    truncated: bool
    per_frame: pd.DataFrame
    tracks: pd.DataFrame
    summary: dict
    settings: AnalysisSettings
    stride: int
    model_name: str
    device: str
    processing_time: float
    video_size: tuple
    timestamp: str = field(default_factory=now_readable)


def _reencode_h264(src: str, dst: str) -> bool:
    """Best effort: OpenCV usually writes MPEG-4 Part 2, which most browsers cannot play."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    try:
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", src, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", dst], check=True, timeout=600)
        return os.path.exists(dst) and os.path.getsize(dst) > 0
    except (subprocess.SubprocessError, OSError):
        return False


def process_video(path: str, settings: AnalysisSettings, detector, filename: str = "video.mp4",
                  stride: int = cfg.DEFAULT_FRAME_STRIDE,
                  progress: Optional[Callable[[float, str], None]] = None) -> VideoResult:
    t0 = time.perf_counter()
    stride = max(1, int(stride))
    info = probe_video(path)
    total = info["frames"]
    if progress:
        progress(0.0, "Initializing AI model")
    detector.ensure_loaded()

    analyzer = FrameAnalyzer(detector, settings, max_side=cfg.VIDEO_MAX_SIDE)
    out_dir = tempfile.mkdtemp(prefix="traffic_out_")
    raw_out = os.path.join(out_dir, "annotated_raw.mp4")
    writer = None
    rows = []
    cap = cv2.VideoCapture(path)
    processed = 0
    idx = 0
    truncated = False
    out_size = None
    try:
        while True:
            if processed >= cfg.MAX_VIDEO_PROCESSED_FRAMES:
                truncated = True
                break
            if idx % stride != 0:
                if not cap.grab():
                    break
                idx += 1
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            res = analyzer.process(frame, source_frame_index=idx)
            if writer is None:
                h, w = res.annotated.shape[:2]
                out_size = (w, h)
                writer = cv2.VideoWriter(raw_out, cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, info["fps"] / stride), out_size)
                if not writer.isOpened():
                    raise DetectionError("The annotated video could not be created on this computer.")
            writer.write(res.annotated)
            rows.append({"Frame": idx, "Time (s)": round(idx / info["fps"], 2), "Cars": res.cars,
                         "Blue Cars": res.blue_cars, "Other-colour Cars": res.other_cars,
                         "Pedestrians": res.pedestrians, "Other Vehicles": res.other_vehicles})
            processed += 1
            idx += 1
            if progress:
                frac = min(1.0, idx / total) if total else 0.0
                progress(frac, f"Analysing frame {idx}" + (f" of {total}" if total else ""))
    except AppError:
        raise
    except MemoryError as exc:
        raise DetectionError("The computer ran out of memory while processing the video. Use a larger frame step.") from exc
    except Exception as exc:
        log.exception("Video processing failed")
        raise DetectionError("An unexpected error occurred while processing the video.") from exc
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if processed == 0:
        raise VideoLoadError("No frames could be analysed from this video.")
    if progress:
        progress(1.0, "Finalising output video")
    final = os.path.join(out_dir, "annotated.mp4")
    playable = _reencode_h264(raw_out, final)
    if not playable:
        final = raw_out
    cs = analyzer.unique_summary()
    per_frame = pd.DataFrame(rows)
    summary = {
        **cs,
        "peak_cars_in_one_frame": int(per_frame["Cars"].max()),
        "mean_cars_per_frame": round(float(per_frame["Cars"].mean()), 2),
        "peak_pedestrians_in_one_frame": int(per_frame["Pedestrians"].max()),
    }
    return VideoResult(
        filename=filename, output_path=final, browser_playable=playable, fps=info["fps"], frames_total=total,
        frames_processed=processed, truncated=truncated, per_frame=per_frame, tracks=analyzer.tracks_dataframe(),
        summary=summary, settings=settings, stride=stride, model_name=getattr(detector, "model_name", "unknown"),
        device=getattr(detector, "device_label", "CPU"), processing_time=time.perf_counter() - t0,
        video_size=(info["width"], info["height"]),
    )
