"""Shared synthetic-image helpers. These are LOGIC tests, not AI accuracy evaluation."""
import numpy as np

from core.types import Detection

BODY = {  # BGR paint colours
    "Blue": (200, 60, 20), "Red": (30, 30, 200), "White": (235, 235, 235), "Black": (20, 20, 20),
    "Silver": (170, 170, 170), "Grey": (100, 100, 100), "Green": (40, 160, 50),
    "Yellow": (30, 220, 230), "Orange": (20, 140, 240), "Brown": (30, 60, 110),
}


def fake_car_crop(bgr, h=120, w=200, glass=True, seed=0):
    """Car-like crop: dark glass band on top, paint below, light noise."""
    rng = np.random.default_rng(seed)
    img = np.empty((h, w, 3), np.uint8)
    img[:] = bgr
    if glass:
        img[: int(h * 0.35)] = (60, 50, 40)
    noise = rng.integers(-6, 7, img.shape)
    return np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)


def make_scene():
    """400x600 grey 'road' with 3 solid-colour 'cars' and a 'person'."""
    img = np.full((400, 600, 3), 110, np.uint8)
    img[50:150, 40:200] = (200, 60, 20)      # blue
    img[50:150, 250:410] = (235, 235, 235)   # white
    img[220:330, 40:200] = (20, 20, 20)      # black
    img[220:330, 450:470] = (60, 90, 200)    # person-like blob
    return img


def scene_detections():
    return [
        Detection("car", 0.96, (40, 50, 200, 150)),
        Detection("car", 0.88, (250, 50, 410, 150)),
        Detection("car", 0.81, (40, 220, 200, 330)),
        Detection("person", 0.70, (450, 220, 470, 330)),
        Detection("truck", 0.66, (300, 250, 400, 380)),
    ]


class FakeDetector:
    """Stands in for YOLO so the pipeline can be tested without model weights."""
    model_name = "FakeDetector (tests only)"
    device_label = "CPU"

    def __init__(self, dets=None):
        self.dets = dets if dets is not None else scene_detections()
        self.loaded = False

    def ensure_loaded(self):
        self.loaded = True

    def detect(self, image, conf, imgsz, detect_people=True):
        return [Detection(d.object_type, d.confidence, d.box) for d in self.dets
                if detect_people or d.object_type != "person"]


class BlobDetector:
    """Finds solid coloured rectangles on a grey background (synthetic videos only)."""
    model_name = "BlobDetector (tests only)"
    device_label = "CPU"

    def ensure_loaded(self):
        pass

    def detect(self, image, conf, imgsz, detect_people=True):
        import cv2
        mask = (np.abs(image.astype(int) - 110).max(axis=2) > 30).astype(np.uint8)
        n, _, st, _ = cv2.connectedComponentsWithStats(mask)
        out = []
        for i in range(1, n):
            x, y, w, h, area = st[i]
            if area > 200:
                out.append(Detection("car", 0.9, (int(x), int(y), int(x + w - 1), int(y + h - 1))))
        return out


def write_traffic_video(path, frames=30, fps=10):
    """Blue car drifts right the whole time; a white car is visible from frame 10 on."""
    import cv2
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    for i in range(frames):
        f = np.full((240, 320, 3), 110, np.uint8)
        x = 10 + 5 * i
        f[100:140, x:x + 60] = (200, 60, 20)
        if i >= 10:
            f[170:210, 200:260] = (235, 235, 235)
        w.write(f)
    w.release()
