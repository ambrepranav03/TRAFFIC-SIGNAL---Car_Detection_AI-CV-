import io
import json

import pandas as pd

from core.pipeline import AnalysisSettings, analyse_image
from tests.helpers import FakeDetector, make_scene
from utils.export_utils import to_csv_bytes, to_json_bytes, to_pdf_bytes
from utils.helpers import export_filename, safe_stem


def _result():
    return analyse_image(make_scene(), AnalysisSettings(confidence=0.35), FakeDetector(), "my street (1).jpg")


def test_csv_export_matches_analysis():
    r = _result()
    df = pd.read_csv(io.BytesIO(to_csv_bytes(r)))
    assert len(df) == len(r.detections)
    assert (df["Object Type"] == "Car").sum() == r.analytics["total_cars"]
    assert set(df.loc[df["Object Type"] == "Person", "Rectangle Colour"]) == {"GREEN"}


def test_json_export_matches_analysis():
    r = _result()
    data = json.loads(to_json_bytes(r))
    assert data["summary"]["total_cars"] == r.analytics["total_cars"]
    assert data["summary"]["blue_cars"] + data["summary"]["other_colour_cars"] == data["summary"]["total_cars"]
    assert data["image"]["filename"] == "my street (1).jpg"
    assert len(data["detections"]) == len(r.detections)


def test_pdf_export_is_valid_pdf_with_content():
    r = _result()
    pdf = to_pdf_bytes(r)
    assert pdf.startswith(b"%PDF") and pdf.rstrip().endswith(b"%%EOF") and len(pdf) > 5000
    try:
        from pypdf import PdfReader
    except ImportError:
        return
    text = " ".join(p.extract_text() for p in PdfReader(io.BytesIO(pdf)).pages)
    assert "Traffic Analysis Report" in text and "my street" in text
    assert str(r.analytics["total_cars"]) in text


def test_pdf_with_no_detections():
    r = analyse_image(make_scene(), AnalysisSettings(), FakeDetector(dets=[]), "empty.png")
    assert to_pdf_bytes(r).startswith(b"%PDF")
    assert len(pd.read_csv(io.BytesIO(to_csv_bytes(r)))) == 0


def test_filenames_are_safe():
    assert safe_stem("my street (1).jpg") == "my_street_1"
    name = export_filename("a b.png", "annotated", "png")
    assert name.startswith("a_b_annotated_") and name.endswith(".png")
