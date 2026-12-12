"""Logic tests for video analysis, tracking and live-stream helpers (synthetic data, no real YOLO)."""
import os
import tempfile

import cv2

from config import settings as cfg
from core.errors import LiveStreamError, VideoLoadError
from core.live_stream import LiveLog, frames, mask_url, open_capture, parse_source
from core.pipeline import AnalysisSettings
from core.tracker import IoUTracker
from core.types import Detection
from core.video_processor import process_video, save_video_upload
from tests.helpers import BlobDetector, write_traffic_video


def test_tracker_keeps_identity_and_counts_unique():
    tr = IoUTracker(min_hits=2)
    ids = []
    for i in range(5):
        out = tr.update([Detection("car", .9, (10 + 5 * i, 10, 70 + 5 * i, 50))], i)
        ids.append([t.display_id for _, t in out])
    assert ids[0] == [] and ids[1] == ["CAR-01"] and ids[4] == ["CAR-01"]
    assert len(tr.confirmed_tracks()) == 1


def test_tracker_ignores_one_frame_flicker_and_separates_types():
    tr = IoUTracker(min_hits=2)
    tr.update([Detection("car", .9, (0, 0, 50, 50))], 0)
    tr.update([Detection("car", .9, (300, 300, 350, 350))], 1)     # different place -> different track
    for i in range(2, 14):
        tr.update([], i)                                          # both tracks expire unconfirmed
    assert tr.confirmed_tracks() == []
    tr2 = IoUTracker(min_hits=1)
    out = tr2.update([Detection("car", .9, (0, 0, 50, 50)), Detection("person", .9, (0, 0, 50, 50))], 0)
    assert sorted(t.display_id for _, t in out) == ["CAR-01", "PED-01"]


def test_track_colour_is_majority_vote():
    tr = IoUTracker(min_hits=1)
    (d, t), = tr.update([Detection("car", .9, (0, 0, 50, 50))], 0)
    for c in ["Blue", "Blue", cfg.UNKNOWN_COLOUR, "Grey", "Blue"]:
        t.votes[c] += 1
    assert t.colour == "Blue"


def test_video_end_to_end_unique_counts_and_output():
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "in.mp4")
        write_traffic_video(src)
        calls = []
        res = process_video(src, AnalysisSettings(), BlobDetector(), "in.mp4", stride=2,
                            progress=lambda f, m: calls.append((f, m)))
        s = res.summary
        assert res.frames_processed == 15 and res.fps == 10.0
        assert s["unique_cars"] == 2 and s["unique_blue_cars"] == 1 and s["unique_other_colour_cars"] == 1
        assert s["unique_cars"] == s["unique_blue_cars"] + s["unique_other_colour_cars"]
        assert s["colour_counts"] == {"Blue": 1, "White": 1}
        assert s["peak_cars_in_one_frame"] == 2
        assert list(res.tracks["Rectangle Colour"].sort_values()) == ["BLUE", "RED"]
        assert calls[0][1].startswith("Initializing") and calls[-1][0] == 1.0
        cap = cv2.VideoCapture(res.output_path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, frame = cap.read()
        cap.release()
        assert ok and frame.shape == (240, 320, 3) and n == res.frames_processed


def test_video_rectangles_follow_mandatory_colours():
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "in.mp4")
        write_traffic_video(src)
        res = process_video(src, AnalysisSettings(show_colour_labels=False, show_conf_labels=False), BlobDetector(), "in.mp4", stride=1)
        cap = cv2.VideoCapture(res.output_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, res.frames_processed - 1)
        ok, f = cap.read()
        cap.release()
        reds = ((abs(f.astype(int) - (0, 0, 255)).sum(axis=2)) < 90).sum()      # lossy codec tolerance
        blues = ((abs(f.astype(int) - (255, 0, 0)).sum(axis=2)) < 90).sum()
        assert reds > 100 and blues > 100


def test_invalid_videos_rejected_with_friendly_messages():
    for name, data in (("a.txt", b"hello"), ("a.mp4", b""), ("a.mp4", b"not a video at all" * 50)):
        try:
            save_video_upload(data, name)
        except VideoLoadError as exc:
            assert "Traceback" not in str(exc)
        else:
            raise AssertionError(f"{name} should have been rejected")


def test_live_source_parsing_and_masking():
    assert parse_source("webcam", "0") == 0
    assert parse_source("url", " rtsp://10.0.0.5:554/stream ") == "rtsp://10.0.0.5:554/stream"
    for kind, val in (("webcam", "abc"), ("webcam", "-1"), ("url", "ftp://x"), ("url", ""), ("url", "C:\\video.mp4")):
        try:
            parse_source(kind, val)
        except LiveStreamError:
            continue
        raise AssertionError((kind, val))
    assert "admin" not in mask_url("rtsp://admin:secret@10.0.0.5:554/s") and "10.0.0.5:554" in mask_url("rtsp://admin:secret@10.0.0.5:554/s")


def test_open_capture_failure_is_friendly():
    for src in (95, "rtsp://127.0.0.1:1/none"):
        try:
            open_capture(src)
        except LiveStreamError as exc:
            assert "could not be opened" in str(exc)
        else:
            raise AssertionError("expected failure")


class _FakeCap:
    def __init__(self, n, fail_after=None):
        self.i, self.n, self.fail_after = 0, n, fail_after

    def _ok(self):
        self.i += 1
        return not (self.fail_after is not None and self.i > self.fail_after)

    def read(self):
        ok = self._ok()
        return ok, (cv2.UMat(1, 1, cv2.CV_8UC3).get() if ok else None)

    def grab(self):
        return self._ok()


def test_live_frame_generator_stride_and_connection_loss():
    cap = _FakeCap(100)
    gen = frames(cap, stride=3, max_failures=5)
    assert len([next(gen) for _ in range(4)]) == 4 and cap.i == 10          # 1 read + 2 grabs per yield
    try:
        list(frames(_FakeCap(100, fail_after=4), stride=1, max_failures=3))
    except LiveStreamError as exc:
        assert "connection lost" in str(exc)
    else:
        raise AssertionError("expected LiveStreamError")


def test_live_frame_generator_time_limit_and_log():
    assert list(frames(_FakeCap(10 ** 6), stride=1, max_seconds=0.0)) == []
    lg = LiveLog(maxlen=3)
    for i in range(5):
        lg.add(i, 1, i - 1, 0)
    df = lg.dataframe()
    assert len(df) == 3 and list(df["Cars"]) == [2, 3, 4]
