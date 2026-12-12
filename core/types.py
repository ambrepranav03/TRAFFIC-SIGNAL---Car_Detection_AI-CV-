"""Shared data structures."""
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class Detection:
    object_type: str                       # car / person / motorcycle / bus / truck
    confidence: float                      # real model confidence, 0..1
    box: Tuple[int, int, int, int]         # x1, y1, x2, y2 (pixels)
    det_id: str = ""
    colour: Optional[str] = None           # cars only
    colour_agreement: Optional[float] = None   # share of body pixels voting for colour (NOT a probability)
    rectangle_colour: Optional[str] = None     # RED / BLUE / GREEN / GREY

    @property
    def width(self) -> int:
        return max(0, self.box[2] - self.box[0])

    @property
    def height(self) -> int:
        return max(0, self.box[3] - self.box[1])

    def as_record(self) -> dict:
        return {
            "Detection ID": self.det_id,
            "Object Type": self.object_type.capitalize(),
            "Predicted Colour": self.colour if self.colour else "",
            "Detection Confidence (%)": round(self.confidence * 100, 1),
            "Colour Pixel Agreement (%)": (
                round(self.colour_agreement * 100, 1) if self.colour_agreement is not None else None
            ),
            "Bounding Box (x1, y1, x2, y2)": "({}, {}, {}, {})".format(*self.box),
            "Rectangle Colour": self.rectangle_colour or "",
        }
