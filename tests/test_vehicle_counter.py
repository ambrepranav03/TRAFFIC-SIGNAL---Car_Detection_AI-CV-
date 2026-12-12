import numpy as np

from core.pedestrian_detector import count_pedestrians, select_pedestrians
from core.types import Detection
from core.vehicle_counter import assign_ids, count_cars, drop_tiny, iou, non_max_suppression, suppress_duplicates


def _car(colour, box=(0, 0, 50, 50), conf=0.9):
    return Detection("car", conf, box, colour=colour)


def test_counts_add_up_and_exclude_other_classes():
    dets = [_car("Blue"), _car("Blue"), _car("White"), _car("Black"), _car(None),
            Detection("person", 0.9, (0, 0, 20, 40)), Detection("truck", 0.9, (0, 0, 90, 90)),
            Detection("bus", 0.9, (0, 0, 90, 90)), Detection("motorcycle", 0.9, (0, 0, 30, 30))]
    c = count_cars(dets)
    assert c["total"] == 5 and c["blue"] == 2 and c["other"] == 3
    assert c["total"] == c["blue"] + c["other"] == sum(c["by_colour"].values())
    assert c["by_colour"]["Other / Unknown"] == 1


def test_empty_scene():
    c = count_cars([])
    assert c == {"total": 0, "blue": 0, "other": 0, "by_colour": {}}


def test_iou_and_nms():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    boxes = np.array([[0, 0, 100, 100], [5, 5, 100, 100], [200, 200, 300, 300]])
    assert non_max_suppression(boxes, np.array([0.9, 0.8, 0.7]), 0.5) == [0, 2]


def test_duplicate_suppression_each_object_counted_once():
    a = Detection("car", 0.9, (0, 0, 100, 100))
    dup = Detection("car", 0.6, (3, 3, 101, 101))
    truck_dup = Detection("truck", 0.5, (1, 1, 100, 100))
    far = Detection("car", 0.8, (300, 300, 400, 400))
    rider = Detection("person", 0.7, (20, 20, 60, 100))      # overlaps a vehicle legitimately
    kept = suppress_duplicates([a, dup, truck_dup, far, rider])
    assert sorted(d.object_type for d in kept) == ["car", "car", "person"]
    assert a in kept and far in kept and rider in kept


def test_ids_are_unique_and_prefixed():
    dets = assign_ids([Detection("car", .9, (200, 0, 260, 50)), Detection("car", .9, (0, 0, 60, 50)),
                       Detection("person", .9, (10, 10, 30, 60))])
    ids = [d.det_id for d in dets]
    assert len(set(ids)) == 3 and {"CAR-01", "CAR-02", "PED-01"} == set(ids)
    assert next(d for d in dets if d.det_id == "CAR-01").box[0] == 0


def test_tiny_boxes_dropped():
    assert drop_tiny([Detection("car", .9, (0, 0, 4, 4)), Detection("car", .9, (0, 0, 40, 40))])[0].width == 40


def test_pedestrians_counted_separately():
    dets = [Detection("person", 0.8, (0, 0, 20, 50)), Detection("person", 0.2, (0, 0, 20, 50)),
            Detection("person", 0.9, (0, 0, 2, 3)), Detection("car", 0.9, (0, 0, 50, 50), colour="Red")]
    ped = select_pedestrians(dets, 0.35)
    assert len(ped) == 1 and count_pedestrians(dets) == 3
    assert count_cars(dets)["total"] == 1
