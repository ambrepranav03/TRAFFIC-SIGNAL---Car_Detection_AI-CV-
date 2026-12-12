"""CSV, JSON and PDF export. Everything is derived from the same AnalysisResult."""
import io
import json
from dataclasses import asdict

import cv2
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from xml.sax.saxutils import escape

from config import settings as cfg
from core.analytics import detections_to_dataframe


def to_csv_bytes(result) -> bytes:
    df = detections_to_dataframe(result.detections)
    return df.to_csv(index=False).encode("utf-8-sig")      # BOM so Excel opens it cleanly


def summary_dict(result) -> dict:
    a = result.analytics
    return {
        "project": cfg.PROJECT_NAME,
        "analysis_time": result.timestamp,
        "image": {"filename": result.filename, "width": a["image_width"], "height": a["image_height"]},
        "model": {"name": result.model_name, "device": result.device,
                  "processing_time_seconds": round(result.processing_time, 3),
                  "inference_time_seconds": round(result.inference_time, 3)},
        "settings": asdict(result.settings),
        "summary": {k: a[k] for k in (
            "total_vehicles", "total_cars", "blue_cars", "other_colour_cars", "pedestrians",
            "colour_counts", "colour_percentages", "vehicle_categories", "confidence")},
        "insights": a["insights"],
        "detections": [d.as_record() for d in result.detections],
        "notes": "Colour pixel agreement is the share of body pixels voting for the colour; it is not a probability.",
    }


def to_json_bytes(result) -> bytes:
    return json.dumps(summary_dict(result), indent=2, ensure_ascii=False).encode("utf-8")


def to_pdf_bytes(result, max_rows: int = 60) -> bytes:
    """Full report. Uses ReportLab's default sans-serif Helvetica."""
    a = result.analytics
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm, title="Traffic Analysis Report")
    ss = getSampleStyleSheet()
    navy = colors.HexColor("#0B1F3A")
    h1 = ParagraphStyle("h1", parent=ss["Title"], fontName="Helvetica-Bold", textColor=navy, fontSize=20)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", textColor=navy, fontSize=13)
    body = ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica", fontSize=9.5, leading=13)
    small = ParagraphStyle("s", parent=body, fontSize=8, textColor=colors.HexColor("#555555"))

    def table(data, widths=None, header=True):
        t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
        style = [("FONTNAME", (0, 0), (-1, -1), "Helvetica"), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                 ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8C4D6")),
                 ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
        if header:
            style += [("BACKGROUND", (0, 0), (-1, 0), navy), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                      ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
        t.setStyle(TableStyle(style))
        return t

    s = [Paragraph("Intelligent Traffic Monitoring System", h1),
         Paragraph("Traffic Analysis Report", ss["Heading3"]), Spacer(1, 4 * mm)]
    s.append(table([
        ["Analysis date and time", result.timestamp],
        ["Original image filename", escape(result.filename)],
        ["Image dimensions", f"{a['image_width']} x {a['image_height']} px"],
        ["AI model", result.model_name],
        ["Execution device", result.device],
        ["Processing time", f"{result.processing_time:.2f} s"],
    ], [55 * mm, 115 * mm], header=False))
    s += [Spacer(1, 5 * mm), Paragraph("Count summary", h2)]
    s.append(table([
        ["Total cars", "Blue cars", "Other-colour cars", "Pedestrians"],
        [a["total_cars"], a["blue_cars"], a["other_colour_cars"], a["pedestrians"]],
    ], [42.5 * mm] * 4))
    s += [Spacer(1, 5 * mm), Paragraph("Colour distribution", h2)]
    if a["colour_counts"]:
        rows = [["Colour", "Cars", "Share"]] + [[c, n, f"{a['colour_percentages'][c]}%"] for c, n in a["colour_counts"].items()]
        s.append(table(rows, [60 * mm, 30 * mm, 30 * mm]))
    else:
        s.append(Paragraph("No cars were detected.", body))
    s += [Spacer(1, 5 * mm), Paragraph("Detection summary", h2)]
    for line in a["insights"]:
        s.append(Paragraph("- " + escape(line), body))
    cs = a["confidence"]["cars"]
    if cs["count"]:
        s.append(Paragraph(f"Average car detection confidence: {cs['mean']}% (min {cs['min']}%, max {cs['max']}%).", body))
    s += [Spacer(1, 5 * mm), Paragraph("Processed image", h2)]
    ok, enc = cv2.imencode(".jpg", result.annotated_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if ok:
        ih, iw = result.annotated_bgr.shape[:2]
        max_w, max_h = 174 * mm, 120 * mm
        sc = min(max_w / iw, max_h / ih)
        s.append(RLImage(io.BytesIO(enc.tobytes()), width=iw * sc, height=ih * sc))
    s.append(Paragraph("Rectangle colours: RED = blue car, BLUE = other-colour car, GREEN = person.", small))
    s += [Spacer(1, 5 * mm), Paragraph("Detection records", h2)]
    df = detections_to_dataframe(result.detections)
    if len(df):
        rows = [["ID", "Type", "Colour", "Det. conf.", "Bounding box", "Rect."]]
        for _, r in df.head(max_rows).iterrows():
            rows.append([r["Detection ID"], r["Object Type"], r["Predicted Colour"] or "-",
                         f"{r['Detection Confidence (%)']}%", r["Bounding Box (x1, y1, x2, y2)"], r["Rectangle Colour"]])
        s.append(table(rows, [22 * mm, 22 * mm, 30 * mm, 22 * mm, 56 * mm, 18 * mm]))
        if len(df) > max_rows:
            s.append(Paragraph(f"Showing the first {max_rows} of {len(df)} records. The CSV export contains all records.", small))
    else:
        s.append(Paragraph("No objects were detected.", body))
    s += [Spacer(1, 4 * mm), Paragraph(
        "Note: colours are estimated from image pixels and can be wrong under unusual lighting. "
        "Detections come from a pretrained COCO model (not trained on a custom dataset).", small)]
    doc.build(s)
    return buf.getvalue()
