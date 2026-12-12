"""MANDATORY rectangle-colour rules. The rectangle depends on the *predicted* car colour.

    Blue car            -> RED rectangle
    any other car       -> BLUE rectangle   (including Unknown)
    person              -> GREEN rectangle
    bus/truck/motorcycle-> GREY rectangle   (extra categories, shown separately)
"""
from core.types import Detection


def rectangle_colour_for_car(predicted_colour: str) -> str:
    return "RED" if predicted_colour == "Blue" else "BLUE"


def assign_rectangle_colour(det: Detection) -> str:
    if det.object_type == "car":
        return rectangle_colour_for_car(det.colour or "")
    if det.object_type == "person":
        return "GREEN"
    return "GREY"
