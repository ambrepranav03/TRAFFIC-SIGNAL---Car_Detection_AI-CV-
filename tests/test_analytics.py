from core.analytics import compute_analytics, detections_to_dataframe
from core.types import Detection


def _dets():
    cars = [("Blue", .96), ("Blue", .90), ("White", .88), ("White", .80), ("White", .70), ("Black", .60)]
    out = [Detection("car", c, (i * 60, 0, i * 60 + 50, 50), colour=col, det_id=f"CAR-{i+1:02d}")
           for i, (col, c) in enumerate(cars)]
    out += [Detection("person", .75, (0, 100, 20, 160), det_id="PED-01"),
            Detection("person", .65, (30, 100, 50, 160), det_id="PED-02"),
            Detection("bus", .8, (0, 200, 100, 300), det_id="BUS-01")]
    return out


def test_totals_and_consistency():
    a = compute_analytics(_dets(), (640, 480))
    assert a["total_cars"] == 6 and a["blue_cars"] == 2 and a["other_colour_cars"] == 4
    assert a["total_cars"] == a["blue_cars"] + a["other_colour_cars"]
    assert a["pedestrians"] == 2 and a["total_vehicles"] == 7
    assert a["colour_counts"] == {"Blue": 2, "White": 3, "Black": 1}
    assert abs(sum(a["colour_percentages"].values()) - 100) < 0.2
    assert a["vehicle_categories"] == {"car": 6, "bus": 1}


def test_confidence_stats_from_real_values():
    a = compute_analytics(_dets(), (640, 480))
    assert a["confidence"]["cars"]["mean"] == round((96 + 90 + 88 + 80 + 70 + 60) / 6, 1)
    assert a["confidence"]["pedestrians"]["mean"] == 70.0
    assert a["confidence"]["cars"]["min"] == 60.0 and a["confidence"]["cars"]["max"] == 96.0


def test_insights_are_factual():
    ins = compute_analytics(_dets(), (640, 480))["insights"]
    assert "6 cars were detected." in ins
    assert "2 blue cars were identified." in ins
    assert any(s.startswith("White is the most frequently") for s in ins)
    assert "2 pedestrians were detected." in ins
    text = " ".join(ins).lower()
    assert "congestion" not in text and "traffic density" not in text


def test_empty_scene_and_disabled_people():
    a = compute_analytics([], (100, 100), people_enabled=False)
    assert a["total_cars"] == 0 and a["colour_counts"] == {}
    assert "No cars were detected." in a["insights"]
    assert "Pedestrian detection was turned off for this analysis." in a["insights"]
    assert a["confidence"]["cars"]["mean"] is None


def test_singular_grammar_and_ties():
    one = [Detection("car", .9, (0, 0, 50, 50), colour="Blue")]
    assert "1 car was detected." in compute_analytics(one, (10, 10))["insights"]
    tie = [Detection("car", .9, (0, 0, 50, 50), colour="Red"), Detection("car", .9, (60, 0, 110, 50), colour="Grey")]
    assert any("tied" in s for s in compute_analytics(tie, (10, 10))["insights"])


def test_dataframe_matches_detections():
    df = detections_to_dataframe(_dets())
    assert len(df) == 9
    assert list(df["Object Type"]).count("Car") == 6
    assert df.iloc[0]["Detection Confidence (%)"] == 96.0
    assert detections_to_dataframe([]).shape[0] == 0
