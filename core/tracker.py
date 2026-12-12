"""Tiny IoU tracker so video/live counts can report UNIQUE vehicles, not just per-frame counts.

Greedy IoU matching between consecutive *processed* frames. It is deliberately simple (no
appearance model, no motion model), so identity switches can happen in dense or fast scenes.
"""
from collections import Counter
from typing import Dict, List, Optional, Tuple

from config import settings as cfg
from core.types import Detection
from core.vehicle_counter import iou


class Track:
    def __init__(self, track_id: int, det: Detection, frame_idx: int):
        self.track_id = track_id
        self.object_type = det.object_type
        self.box = det.box
        self.hits = 1
        self.missed = 0
        self.first_frame = frame_idx
        self.last_frame = frame_idx
        self.conf_sum = det.confidence
        self.conf_max = det.confidence
        self.votes: Counter = Counter()
        self.display_id: Optional[str] = None

    @property
    def mean_conf(self) -> float:
        return self.conf_sum / self.hits

    @property
    def colour(self) -> Optional[str]:
        """Majority vote over frames; 'Other / Unknown' only if nothing else was ever seen."""
        if self.object_type != "car" or not self.votes:
            return None
        known = {c: n for c, n in self.votes.items() if c != cfg.UNKNOWN_COLOUR}
        pool = known or self.votes
        return max(pool.items(), key=lambda kv: kv[1])[0]


class IoUTracker:
    def __init__(self, iou_thr: float = cfg.TRACK_IOU, max_missed: int = cfg.TRACK_MAX_MISSED,
                 min_hits: int = cfg.TRACK_MIN_HITS):
        self.iou_thr, self.max_missed, self.min_hits = iou_thr, max_missed, min_hits
        self.active: List[Track] = []
        self.finished: List[Track] = []
        self._next = 1
        self._type_counter: Dict[str, int] = {}

    def update(self, dets: List[Detection], frame_idx: int) -> List[Tuple[Detection, Track]]:
        pairs = []
        for di, d in enumerate(dets):
            for ti, t in enumerate(self.active):
                if t.object_type == d.object_type:
                    ov = iou(d.box, t.box)
                    if ov >= self.iou_thr:
                        pairs.append((ov, di, ti))
        pairs.sort(reverse=True)
        det_used, trk_used = set(), set()
        matches: List[Tuple[Detection, Track]] = []
        for ov, di, ti in pairs:
            if di in det_used or ti in trk_used:
                continue
            det_used.add(di)
            trk_used.add(ti)
            t = self.active[ti]
            self._touch(t, dets[di], frame_idx)
            matches.append((dets[di], t))
        for di, d in enumerate(dets):
            if di not in det_used:
                t = Track(self._next, d, frame_idx)
                self._next += 1
                self.active.append(t)
                trk_used.add(len(self.active) - 1)
                matches.append((d, t))
        still = []
        for ti, t in enumerate(self.active):
            if ti not in trk_used:
                t.missed += 1
            if t.missed > self.max_missed:
                self.finished.append(t)
            else:
                still.append(t)
        self.active = still
        confirmed = []
        for d, t in matches:
            if t.hits >= self.min_hits:
                if t.display_id is None:
                    n = self._type_counter.get(t.object_type, 0) + 1
                    self._type_counter[t.object_type] = n
                    t.display_id = f"{cfg.ID_PREFIX.get(t.object_type, 'OBJ')}-{n:02d}"
                confirmed.append((d, t))
        return confirmed

    @staticmethod
    def _touch(t: Track, d: Detection, frame_idx: int) -> None:
        t.box, t.hits, t.missed, t.last_frame = d.box, t.hits + 1, 0, frame_idx
        t.conf_sum += d.confidence
        t.conf_max = max(t.conf_max, d.confidence)

    def confirmed_tracks(self) -> List[Track]:
        return [t for t in self.finished + self.active if t.hits >= self.min_hits and t.display_id]
