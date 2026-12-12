"""YOLO11 object detector wrapper (cars, other vehicles, people)."""
import logging
from typing import List

import numpy as np

from config import settings as cfg
from core.errors import DetectionError, ModelLoadError
from core.types import Detection
from models.model_loader import ensure_weights

log = logging.getLogger(__name__)


class TrafficDetector:
    """Lazy-loading wrapper around an Ultralytics YOLO model.

    Any object offering ensure_loaded() / detect() / model_name / device_label can be used by
    the pipeline, which is how the automated tests run without the real model.
    """

    def __init__(self, weights_name: str = cfg.MODEL_NAME):
        self.weights_name = weights_name
        self.model_name = cfg.MODEL_DISPLAY_NAME
        self.device = "cpu"
        self.device_label = "CPU"
        self._model = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        path = ensure_weights(self.weights_name)
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ModelLoadError(
                "The 'ultralytics' package is not installed. Run:  pip install -r requirements.txt"
            ) from exc
        try:
            import torch
            if torch.cuda.is_available():
                self.device = 0
                self.device_label = f"GPU (CUDA): {torch.cuda.get_device_name(0)}"
            else:
                self.device, self.device_label = "cpu", "CPU"
            self._model = YOLO(str(path))
        except Exception as exc:  # corrupted weights, incompatible torch, ...
            log.exception("Model initialisation failed")
            raise ModelLoadError(
                "The AI model could not be initialised. The weight file may be corrupted - delete "
                f"'{path}' and restart so it is downloaded again."
            ) from exc

    def detect(self, image_bgr: np.ndarray, conf: float, imgsz: int, detect_people: bool = True) -> List[Detection]:
        self.ensure_loaded()
        classes = [cfg.CLASS_CAR, cfg.CLASS_MOTORCYCLE, cfg.CLASS_BUS, cfg.CLASS_TRUCK]
        if detect_people:
            classes.append(cfg.CLASS_PERSON)
        try:
            # Ultralytics treats numpy arrays as BGR (OpenCV convention) - no conversion needed.
            results = self._model.predict(
                source=image_bgr, conf=conf, iou=cfg.NMS_IOU, imgsz=imgsz,
                classes=classes, device=self.device, verbose=False,
            )
        except MemoryError as exc:
            raise DetectionError("The computer ran out of memory. Try the 'Fast' quality setting or a smaller image.") from exc
        except RuntimeError as exc:
            log.exception("Inference failed")
            if "out of memory" in str(exc).lower():
                raise DetectionError("Not enough memory for this image. Try the 'Fast' quality setting.") from exc
            raise DetectionError("The AI model failed while analysing this image.") from exc
        except Exception as exc:
            log.exception("Inference failed")
            raise DetectionError("The AI model failed while analysing this image.") from exc

        h, w = image_bgr.shape[:2]
        out: List[Detection] = []
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return out
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), c, k in zip(xyxy, confs, cls):
            if k == cfg.CLASS_PERSON:
                name = "person"
            elif k in cfg.VEHICLE_CLASS_NAMES:
                name = cfg.VEHICLE_CLASS_NAMES[k]
            else:
                continue
            box = (max(0, int(round(x1))), max(0, int(round(y1))), min(w - 1, int(round(x2))), min(h - 1, int(round(y2))))
            out.append(Detection(object_type=name, confidence=float(c), box=box))
        return out
