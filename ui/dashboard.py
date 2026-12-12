"""Navigation, sidebar settings and the image-related pages."""
import html
from pathlib import Path

import pandas as pd
import streamlit as st

from config import settings as cfg
from core.analytics import detections_to_dataframe
from core.detector import TrafficDetector
from core.errors import AppError
from core.pipeline import STAGES, AnalysisSettings, analyse_image
from core.video_processor import save_video_upload
from models.model_loader import weights_available
from ui import components as ui
from ui import video_pages
from utils.export_utils import to_csv_bytes, to_json_bytes, to_pdf_bytes
from utils.helpers import describe_device, export_filename
from utils.image_utils import bgr_to_rgb, encode_image, load_image_bytes, load_image_path

PAGES = ["Home", "Image Analysis", "Video Analysis", "Live Camera", "Vehicle Details",
         "Traffic Analytics", "Reports & Exports", "About Project"]
DEFAULTS = {"s_conf": cfg.DEFAULT_CONFIDENCE, "s_quality": cfg.DEFAULT_QUALITY, "s_people": True,
            "s_colour": True, "s_conf_lbl": True, "s_other": True, "s_stride": cfg.DEFAULT_FRAME_STRIDE}
ALL_UPLOAD_TYPES = [e.lstrip(".") for e in cfg.SUPPORTED_EXTENSIONS + cfg.VIDEO_EXTENSIONS]


@st.cache_resource(show_spinner=False)
def get_detector() -> TrafficDetector:
    """One shared detector: the model is loaded once and reused for every analysis."""
    return TrafficDetector()


def current_settings() -> AnalysisSettings:
    s = st.session_state
    return AnalysisSettings(confidence=float(s["s_conf"]), imgsz=cfg.QUALITY_PRESETS[s["s_quality"]],
                            detect_people=bool(s["s_people"]), show_colour_labels=bool(s["s_colour"]),
                            show_conf_labels=bool(s["s_conf_lbl"]), show_other_vehicles=bool(s["s_other"]))


def _reset_settings() -> None:
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


def _init_state() -> None:
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)
    st.session_state.setdefault("page", "Home")
    st.session_state.setdefault("uploader_n", 0)
    st.session_state.setdefault("src", None)          # {"kind","name","bytes","image"|"video_path"}
    st.session_state.setdefault("src_sig", None)
    st.session_state.setdefault("result", None)       # image AnalysisResult
    st.session_state.setdefault("video_result", None)
    st.session_state.setdefault("live_running", False)
    if "nav_target" in st.session_state:               # must happen before the nav widget is created
        st.session_state["page"] = st.session_state.pop("nav_target")


def goto(page: str) -> None:
    st.session_state["nav_target"] = page
    st.rerun()


def _sidebar() -> None:
    with st.sidebar:
        if cfg.LOGO_PATH.exists():
            st.image(str(cfg.LOGO_PATH), width=72)
        st.markdown("### Traffic Monitor")
        st.radio("Navigation", PAGES, key="page", label_visibility="collapsed")
        st.divider()
        st.markdown("**Detection settings**")
        st.slider("Confidence threshold", cfg.MIN_CONFIDENCE, cfg.MAX_CONFIDENCE, step=0.05, key="s_conf",
                  help="Lower finds more objects but allows more false detections.")
        st.selectbox("Processing quality", list(cfg.QUALITY_PRESETS), key="s_quality",
                     help="Higher quality is slower on CPU but finds smaller / distant cars.")
        st.checkbox("Detect pedestrians", key="s_people")
        st.checkbox("Show car colour labels", key="s_colour")
        st.checkbox("Show confidence labels", key="s_conf_lbl")
        st.checkbox("Show buses / trucks / motorcycles (grey)", key="s_other")
        st.select_slider("Video / live: analyse every Nth frame", options=list(cfg.STRIDE_OPTIONS), key="s_stride",
                         help="Higher = faster. 5 is a good start on a CPU.")
        st.button("Reset settings", on_click=_reset_settings)
        st.divider()
        st.caption(f"Device: {describe_device()}")
        st.caption("Model weights: " + ("ready" if weights_available() else "will download on first use"))


# ------------------------------------------------------------------ source handling
def _clear_source() -> None:
    st.session_state.update(src=None, src_sig=None, result=None, video_result=None)
    st.session_state["uploader_n"] += 1


def _set_source(name: str, data: bytes) -> None:
    ext = Path(name).suffix.lower()
    try:
        if ext in cfg.VIDEO_EXTENSIONS:
            path = save_video_upload(data, name)
            src = {"kind": "video", "name": name, "bytes": data, "video_path": path}
        else:
            src = {"kind": "image", "name": name, "bytes": data, "image": load_image_bytes(data, name)}
    except AppError as exc:
        st.error(str(exc))
        st.session_state.update(src=None, result=None, video_result=None)
        return
    st.session_state.update(src=src, result=None, video_result=None)


def _show_original_image(src: dict) -> None:
    ui.tag("ORIGINAL IMAGE")
    h, w = src["image"].shape[:2]
    st.image(bgr_to_rgb(src["image"]), caption=f"{src['name']}  -  {w} x {h} px", use_column_width=True)


def run_image_analysis() -> bool:
    src = st.session_state["src"]
    detector = get_detector()
    with st.status("Analysing image...", expanded=True) as status:
        def cb(i, n, label):
            status.write(f"Step {i}/{n}: {label}")
        try:
            res = analyse_image(src["image"], current_settings(), detector, src["name"], cb)
        except AppError as exc:
            status.update(label="Analysis failed", state="error")
            st.error(str(exc))
            return False
        status.update(label=f"Analysis complete in {res.processing_time:.2f} s", state="complete")
    st.session_state["result"] = res
    return True


# ------------------------------------------------------------------ pages
def page_home() -> None:
    ui.hero()
    st.markdown("This tool finds **cars** and **people** in traffic **images, videos and live camera feeds**, "
                "identifies each car's colour, and draws colour-coded rectangles.")
    ui.legend()
    c = st.columns(4)
    steps = [("1. Upload", "Add a JPG / PNG image or an MP4 / AVI / MOV / MKV video below (or use a sample)."),
             ("2. Adjust", "Optional: change the confidence and quality in the sidebar."),
             ("3. Analyse", "Press <b>Start analysis</b>. Progress shows each real processing step."),
             ("4. Explore", "Open Analytics, Vehicle Details and Reports. Use <b>Live Camera</b> for a signal camera.")]
    for col, (t, d) in zip(c, steps):
        col.markdown(f"<div class='step'><b>{t}</b><br>{d}</div>", unsafe_allow_html=True)

    st.markdown("### Upload")
    st.caption("Images: JPG, JPEG, PNG (max %d MB). Videos: MP4, AVI, MOV, MKV, WEBM (max %d MB)." %
               (cfg.MAX_FILE_MB, cfg.MAX_VIDEO_MB))
    up = st.file_uploader("Upload an image or video", type=ALL_UPLOAD_TYPES,
                          key=f"uploader_{st.session_state['uploader_n']}")
    if up is not None:
        sig = ("upload", up.name, up.size)
        if st.session_state["src_sig"] != sig:
            st.session_state["src_sig"] = sig
            _set_source(up.name, up.getvalue())

    samples = sorted(p for p in cfg.SAMPLE_DIR.glob("*") if p.suffix.lower() in cfg.SUPPORTED_EXTENSIONS + cfg.VIDEO_EXTENSIONS)
    if samples:
        c1, c2 = st.columns([3, 1])
        choice = c1.selectbox("...or choose a sample", [p.name for p in samples])
        if c2.button("Load sample", use_container_width=True):
            p = cfg.SAMPLE_DIR / choice
            st.session_state["src_sig"] = ("sample", choice)
            _set_source(p.name, p.read_bytes())
    else:
        st.info("No sample files are bundled. Put your own JPG / PNG / MP4 files into "
                "`assets/sample_images/` and they will appear here, or simply upload a file above.")

    src = st.session_state["src"]
    if src:
        left, right = st.columns([3, 1])
        with left:
            if src["kind"] == "image":
                _show_original_image(src)
            else:
                ui.tag("ORIGINAL VIDEO")
                st.video(src["bytes"])
                st.caption(src["name"])
        with right:
            st.button("Remove file", on_click=_clear_source, use_container_width=True)
            st.caption("To replace it, just upload another file.")
        label = "Start image analysis" if src["kind"] == "image" else "Start video analysis"
        if st.button(label, type="primary", use_container_width=True):
            if src["kind"] == "image":
                if run_image_analysis():
                    goto("Image Analysis")
            else:
                if video_pages.run_video_analysis(get_detector(), current_settings()):
                    goto("Video Analysis")


def _need_result() -> bool:
    if st.session_state["result"] is None:
        st.info("No image has been analysed yet. Go to **Home**, upload an image and press **Start image analysis**.")
        return False
    return True


def page_image_analysis() -> None:
    st.header("Image Analysis")
    if not _need_result():
        return
    r = st.session_state["result"]
    a = r.analytics
    view = st.radio("View", ["Side by side", "Original only", "Processed only"], horizontal=True)
    if view == "Side by side":
        l, rt = st.columns(2)
        with l:
            ui.tag("ORIGINAL IMAGE")
            st.image(bgr_to_rgb(r.image_bgr), use_column_width=True)
        with rt:
            ui.tag("AI DETECTION RESULT")
            st.image(bgr_to_rgb(r.annotated_bgr), use_column_width=True)
    elif view == "Original only":
        ui.tag("ORIGINAL IMAGE")
        st.image(bgr_to_rgb(r.image_bgr), use_column_width=True)
    else:
        ui.tag("AI DETECTION RESULT")
        st.image(bgr_to_rgb(r.annotated_bgr), use_column_width=True)
    st.caption("Hover over an image and use the full-screen icon for a full-size view.")
    ui.legend()
    ui.cards_row([("Total cars", a["total_cars"]), ("Blue cars", a["blue_cars"], "red rectangle"),
                  ("Other-colour cars", a["other_colour_cars"], "blue rectangle"),
                  ("Pedestrians", a["pedestrians"] if a["pedestrian_detection_enabled"] else "off", "green rectangle")])
    ui.cards_row([("Processing time", f"{r.processing_time:.2f} s", f"inference {r.inference_time:.2f} s"),
                  ("Objects detected", a["total_objects"]),
                  ("Image size", f"{a['image_width']}x{a['image_height']}"),
                  ("Device", "GPU" if r.device.startswith("GPU") else "CPU", r.model_name)])
    if a["colour_counts"]:
        st.markdown("**Colour distribution**")
        st.dataframe(pd.DataFrame({"Colour": list(a["colour_counts"]), "Cars": list(a["colour_counts"].values()),
                                   "Share (%)": [a["colour_percentages"][c] for c in a["colour_counts"]]}),
                     use_container_width=True, hide_index=True)
    elif a["total_cars"] == 0:
        st.warning("No cars were detected. Try lowering the confidence threshold or using a higher quality setting.")
    d1, d2 = st.columns(2)
    d1.download_button("Download processed image (PNG)", encode_image(r.annotated_bgr, "png"),
                       file_name=export_filename(r.filename, "annotated", "png"), mime="image/png", use_container_width=True)
    d2.download_button("Download original image", st.session_state["src"]["bytes"] if st.session_state["src"] else b"",
                       file_name=r.filename, use_container_width=True, disabled=not st.session_state["src"])


def page_vehicle_details() -> None:
    st.header("Vehicle Details")
    if not _need_result():
        return
    r = st.session_state["result"]
    df = detections_to_dataframe(r.detections)
    if df.empty:
        st.info("Nothing was detected in this image.")
        return
    c1, c2, c3 = st.columns([2, 2, 2])
    group = c1.selectbox("Show", ["All objects", "Blue cars", "Other-colour cars", "Pedestrians"])
    colours = c2.multiselect("Car colour", [c for c in cfg.COLOUR_NAMES if c in set(df["Predicted Colour"])])
    q = c3.text_input("Search ID (e.g. CAR-02)")
    view = df
    if group == "Blue cars":
        view = view[(view["Object Type"] == "Car") & (view["Predicted Colour"] == "Blue")]
    elif group == "Other-colour cars":
        view = view[(view["Object Type"] == "Car") & (view["Predicted Colour"] != "Blue")]
    elif group == "Pedestrians":
        view = view[view["Object Type"] == "Person"]
    if colours:
        view = view[view["Predicted Colour"].isin(colours)]
    if q.strip():
        view = view[view["Detection ID"].str.contains(q.strip(), case=False, regex=False)]
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.caption("Detection Confidence is the model's own score. 'Colour Pixel Agreement' is the share of car-body "
               "pixels that voted for the colour - it is NOT a probability. Blank = colour unreliable.")
    st.markdown("**Vehicle cards**")
    for d in [d for d in r.detections if d.object_type == "car"][:40]:
        if view["Detection ID"].isin([d.det_id]).any():
            with st.expander(f"{d.det_id} - {d.colour}"):
                st.write(f"**Vehicle ID:** {d.det_id}")
                st.write(f"**Predicted colour:** {d.colour}")
                st.write(f"**Detection confidence:** {d.confidence * 100:.1f}%")
                if d.colour_agreement is not None:
                    st.write(f"**Colour pixel agreement:** {d.colour_agreement * 100:.0f}% (not a probability)")
                st.write(f"**Bounding box:** {d.box}")
                st.write(f"**Rectangle colour:** {d.rectangle_colour}")


def page_analytics() -> None:
    st.header("Traffic Analytics")
    if not _need_result():
        return
    r = st.session_state["result"]
    a = r.analytics
    ui.cards_row([("Vehicles detected", a["total_vehicles"]), ("Cars", a["total_cars"]),
                  ("Blue cars", a["blue_cars"]), ("Other-colour cars", a["other_colour_cars"]),
                  ("Pedestrians", a["pedestrians"])])
    c1, c2 = st.columns(2)
    if a["colour_counts"]:
        c1.plotly_chart(ui.colour_pie(a["colour_counts"]), use_container_width=True)
    else:
        c1.info("No cars - no colour chart.")
    c2.plotly_chart(ui.blue_vs_other_bar(a["blue_cars"], a["other_colour_cars"]), use_container_width=True)
    c3, c4 = st.columns(2)
    if a["vehicle_categories"]:
        c3.plotly_chart(ui.category_bar(a["vehicle_categories"]), use_container_width=True)
    c4.plotly_chart(ui.pedestrian_indicator(a["pedestrians"]), use_container_width=True)

    st.subheader("Detection confidence monitoring")
    st.caption("Model confidence comes straight from YOLO. It is different from colour classification.")
    cs, ps = a["confidence"]["cars"], a["confidence"]["pedestrians"]
    ui.cards_row([("Detections", a["total_objects"]),
                  ("Avg car confidence", f"{cs['mean']}%" if cs["mean"] is not None else "-"),
                  ("Avg pedestrian confidence", f"{ps['mean']}%" if ps["mean"] is not None else "-"),
                  ("Car conf. range", f"{cs['min']}-{cs['max']}%" if cs["mean"] is not None else "-")])
    df = detections_to_dataframe(r.detections)
    if not df.empty:
        st.plotly_chart(ui.confidence_bar(df), use_container_width=True)
    st.subheader("Insights")
    for line in a["insights"]:
        st.markdown(f"- {line}")
    st.caption("Insights only restate what was detected. A single image cannot show congestion or traffic density.")


def page_reports() -> None:
    st.header("Reports & Exports")
    r = st.session_state["result"]
    if r is None:
        st.info("Analyse an image first. (Video and live results have their own download buttons on their pages.)")
        return
    fmt = st.radio("Processed image format", ["PNG", "JPG"], horizontal=True)
    cache = st.session_state.setdefault("export_cache", {})
    if cache.get("run") != r.run_id:
        cache.clear()
        cache["run"] = r.run_id
        cache["csv"], cache["json"] = to_csv_bytes(r), to_json_bytes(r)
        cache["pdf"] = to_pdf_bytes(r)
    c = st.columns(2)
    c[0].download_button("Processed image", encode_image(r.annotated_bgr, fmt), mime=f"image/{fmt.lower()}",
                         file_name=export_filename(r.filename, "annotated", fmt.lower()), use_container_width=True)
    c[1].download_button("Detection records (CSV)", cache["csv"], file_name=export_filename(r.filename, "detections", "csv"),
                         mime="text/csv", use_container_width=True)
    c = st.columns(2)
    c[0].download_button("Analysis summary (JSON)", cache["json"], file_name=export_filename(r.filename, "summary", "json"),
                         mime="application/json", use_container_width=True)
    c[1].download_button("Full report (PDF)", cache["pdf"], file_name=export_filename(r.filename, "report", "pdf"),
                         mime="application/pdf", use_container_width=True)


def page_about() -> None:
    st.header("About this project")
    st.markdown(f"""
**Problem.** Count cars at a traffic signal, recognise their colour, mark blue cars with a RED rectangle and all other
cars with a BLUE rectangle, and show how many people are present.

**Model.** {html.escape(cfg.MODEL_DISPLAY_NAME)}. A pretrained object detector that finds cars, buses, trucks,
motorcycles and people. It was trained by Ultralytics on the public COCO dataset - **not** on custom data for this project.

**Colour method.** For each detected car the body area is cropped (windows, road edge and shadow trimmed), converted to HSV,
every pixel is assigned a colour by fixed rules, and the most common colour wins. If no colour has enough support the car is
labelled *Other / Unknown*.

**Video & live.** Frames are analysed one after another. A small IoU tracker gives every vehicle a persistent ID so the
**unique** number of cars can be reported, and each car's colour is decided by a vote across frames.

**Rectangle rules.** Blue car -> RED. Any other car -> BLUE. Person -> GREEN. (Grey is used only for buses / trucks / motorcycles.)

**Limitations.** Colour depends on lighting, reflections and camera white balance; white / silver / grey are easily confused;
night images are hard; very small or heavily hidden cars may be missed; the tracker can swap IDs in dense traffic;
one image cannot prove congestion. See `docs/methodology.md`.

**Future scope.** Train a small colour CNN on a labelled dataset, add signal-phase detection, lane-based counting, and database logging.
""")
    ui.legend()


PAGE_FUNCS = {
    "Home": page_home, "Image Analysis": page_image_analysis,
    "Video Analysis": lambda: video_pages.page_video(get_detector, current_settings),
    "Live Camera": lambda: video_pages.page_live(get_detector, current_settings),
    "Vehicle Details": page_vehicle_details, "Traffic Analytics": page_analytics,
    "Reports & Exports": page_reports, "About Project": page_about,
}


def run() -> None:
    _init_state()
    _sidebar()
    PAGE_FUNCS[st.session_state["page"]]()
