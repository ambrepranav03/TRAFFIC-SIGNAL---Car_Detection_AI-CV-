"""Video-file analysis page and live-camera page."""
import json
from typing import Callable

import streamlit as st

from config import settings as cfg
from core.errors import AppError
from core.live_stream import LiveLog, frames, mask_url, open_capture, parse_source
from core.pipeline import AnalysisSettings, analyse_image
from core.video_analyzer import FrameAnalyzer
from core.video_processor import VideoResult, process_video
from ui import components as ui
from utils.helpers import export_filename, now_readable
from utils.image_utils import bgr_to_rgb, encode_image, load_image_bytes


# ===================================================================== video file
def run_video_analysis(detector, settings: AnalysisSettings) -> bool:
    src = st.session_state["src"]
    stride = int(st.session_state.get("s_stride", cfg.DEFAULT_FRAME_STRIDE))
    with st.status("Analysing video...", expanded=True) as status:
        bar = st.progress(0.0, text="Starting")

        def cb(frac: float, msg: str) -> None:
            bar.progress(min(1.0, max(0.0, frac)), text=msg)

        try:
            res = process_video(src["video_path"], settings, detector, src["name"], stride, cb)
        except AppError as exc:
            status.update(label="Video analysis failed", state="error")
            st.error(str(exc))
            return False
        status.update(label=f"Video analysed in {res.processing_time:.1f} s", state="complete")
    st.session_state["video_result"] = res
    return True


def _video_json(r: VideoResult) -> bytes:
    data = {
        "project": cfg.PROJECT_NAME, "analysis_time": r.timestamp, "video": {"filename": r.filename, "fps": r.fps,
                "frames_total": r.frames_total, "frames_analysed": r.frames_processed, "analyse_every_nth_frame": r.stride,
                "analysed_size": list(r.video_size), "truncated": r.truncated},
        "model": {"name": r.model_name, "device": r.device, "processing_time_seconds": round(r.processing_time, 2)},
        "summary": r.summary, "tracks": r.tracks.to_dict(orient="records"),
        "notes": "Unique counts come from a simple IoU tracker and can over- or under-count in dense traffic.",
    }
    return json.dumps(data, indent=2).encode("utf-8")


def page_video(get_detector: Callable, current_settings: Callable) -> None:
    st.header("Video Analysis")
    src = st.session_state.get("src")
    r = st.session_state.get("video_result")
    if r is None:
        if src and src["kind"] == "video":
            st.video(src["bytes"])
            st.caption(f"Will analyse every {st.session_state['s_stride']}th frame (change it in the sidebar).")
            if st.button("Start video analysis", type="primary"):
                if run_video_analysis(get_detector(), current_settings()):
                    st.rerun()
        else:
            st.info("No video has been analysed yet. Go to **Home** and upload an MP4 / AVI / MOV / MKV file.")
        return

    s = r.summary
    l, rt = st.columns(2)
    with l:
        ui.tag("ORIGINAL VIDEO")
        if src and src["kind"] == "video":
            st.video(src["bytes"])
    with rt:
        ui.tag("AI DETECTION RESULT")
        with open(r.output_path, "rb") as fh:
            video_bytes = fh.read()
        st.video(video_bytes)
        if not r.browser_playable:
            st.caption("If this preview stays blank, your browser cannot play this codec - download the file below "
                       "and open it with VLC or Windows Media Player.")
    ui.legend()
    if r.truncated:
        st.warning(f"Stopped after {cfg.MAX_VIDEO_PROCESSED_FRAMES} analysed frames to keep processing time reasonable. "
                   "Increase 'analyse every Nth frame' in the sidebar to cover a longer video.")
    ui.cards_row([("Unique cars", s["unique_cars"], "tracked across frames"),
                  ("Blue cars", s["unique_blue_cars"], "red rectangle"),
                  ("Other-colour cars", s["unique_other_colour_cars"], "blue rectangle"),
                  ("Unique pedestrians", s["unique_pedestrians"], "green rectangle")])
    ui.cards_row([("Peak cars in one frame", s["peak_cars_in_one_frame"]),
                  ("Average cars per frame", s["mean_cars_per_frame"]),
                  ("Frames analysed", f"{r.frames_processed}", f"of {r.frames_total or '?'} (every {r.stride}th)"),
                  ("Processing time", f"{r.processing_time:.1f} s", r.device)])
    st.caption("Unique counts use a simple tracker: the same car keeps one ID while it stays in view. "
               "In crowded scenes IDs can switch, so treat unique counts as estimates.")
    c1, c2 = st.columns(2)
    st.plotly_chart(ui.timeline_chart(r.per_frame, "Time (s)", ["Cars", "Blue Cars", "Other-colour Cars", "Pedestrians"],
                                      "Objects in each analysed frame"), use_container_width=True)
    if s["colour_counts"]:
        c1.plotly_chart(ui.colour_pie(s["colour_counts"]), use_container_width=True)
    c2.plotly_chart(ui.blue_vs_other_bar(s["unique_blue_cars"], s["unique_other_colour_cars"],
                                         "Unique blue vs other-colour cars"), use_container_width=True)
    st.subheader("Tracked objects")
    st.dataframe(r.tracks, use_container_width=True, hide_index=True)
    d = st.columns(4)
    d[0].download_button("Annotated video", video_bytes, file_name=export_filename(r.filename, "annotated", "mp4"),
                         mime="video/mp4", use_container_width=True)
    d[1].download_button("Per-frame counts (CSV)", r.per_frame.to_csv(index=False).encode("utf-8-sig"),
                         file_name=export_filename(r.filename, "frames", "csv"), mime="text/csv", use_container_width=True)
    d[2].download_button("Tracked objects (CSV)", r.tracks.to_csv(index=False).encode("utf-8-sig"),
                         file_name=export_filename(r.filename, "tracks", "csv"), mime="text/csv", use_container_width=True)
    d[3].download_button("Summary (JSON)", _video_json(r), file_name=export_filename(r.filename, "summary", "json"),
                         mime="application/json", use_container_width=True)


# ===================================================================== live camera
def _start_live() -> None:
    st.session_state["live_running"] = True


def _stop_live() -> None:
    st.session_state["live_running"] = False


def _live_cards(res, analyzer: FrameAnalyzer) -> None:
    u = analyzer.unique_summary()
    ui.cards_row([("Cars in view now", res.cars), ("Blue cars now", res.blue_cars),
                  ("Other-colour cars now", res.other_cars), ("Pedestrians now", res.pedestrians),
                  ("Unique cars since start", u["unique_cars"])])


def _live_summary() -> None:
    analyzer: FrameAnalyzer = st.session_state.get("live_analyzer")
    log: LiveLog = st.session_state.get("live_log")
    if analyzer is None or log is None or not len(log.rows):
        return
    st.subheader("Last live session")
    u = analyzer.unique_summary()
    ui.cards_row([("Unique cars", u["unique_cars"]), ("Blue cars", u["unique_blue_cars"]),
                  ("Other-colour cars", u["unique_other_colour_cars"]), ("Unique pedestrians", u["unique_pedestrians"])])
    df = log.dataframe()
    st.plotly_chart(ui.timeline_chart(df, "Time (s)", ["Cars", "Blue Cars", "Other-colour Cars", "Pedestrians"],
                                      "Objects in view over time"), use_container_width=True, key="live_summary_chart")
    tracks = analyzer.tracks_dataframe()
    st.dataframe(tracks, use_container_width=True, hide_index=True)
    c = st.columns(2)
    c[0].download_button("Live log (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                         file_name=f"live_log_{now_readable().replace(':', '').replace(' ', '_')}.csv", mime="text/csv",
                         use_container_width=True)
    c[1].download_button("Tracked objects (CSV)", tracks.to_csv(index=False).encode("utf-8-sig"),
                         file_name=f"live_tracks_{now_readable().replace(':', '').replace(' ', '_')}.csv", mime="text/csv",
                         use_container_width=True)


def _run_live(kind: str, value, minutes: int, detector, settings: AnalysisSettings, stride: int) -> None:
    video_ph, stats_ph, chart_ph = st.empty(), st.empty(), st.empty()
    cap = None
    try:
        source = parse_source(kind, value)
        with st.spinner("Loading AI model and connecting to the camera..."):
            detector.ensure_loaded()
            cap = open_capture(source)
        analyzer = FrameAnalyzer(detector, settings, max_side=cfg.LIVE_MAX_SIDE)
        llog = LiveLog()
        st.session_state["live_analyzer"], st.session_state["live_log"] = analyzer, llog
        label = mask_url(source) if isinstance(source, str) else f"camera {source}"
        st.caption(f"Live: {label}. Press Stop to end. Auto-stops after {minutes} minute(s).")
        n = 0
        for frame in frames(cap, stride=stride, max_seconds=minutes * 60):
            res = analyzer.process(frame)
            n += 1
            llog.add(res.cars, res.blue_cars, res.other_cars, res.pedestrians)
            video_ph.image(bgr_to_rgb(res.annotated), use_column_width=True)
            with stats_ph.container():
                _live_cards(res, analyzer)
            if n % 5 == 0:
                chart_ph.plotly_chart(ui.timeline_chart(llog.dataframe().tail(300), "Time (s)", ["Cars", "Blue Cars", "Pedestrians"],
                                                        "Objects in view (last 300 samples)"),
                                      use_container_width=True, key=f"live_chart_{n}")
        st.session_state["live_msg"] = ("info", "The time limit was reached and the live view stopped.")
    except AppError as exc:
        st.session_state["live_msg"] = ("error", str(exc))
    finally:
        if cap is not None:
            cap.release()
        st.session_state["live_running"] = False
    st.rerun()        # refresh the buttons and show the session summary


def page_live(get_detector: Callable, current_settings: Callable) -> None:
    st.header("Live Camera")
    msg = st.session_state.pop("live_msg", None)
    if msg:
        (st.error if msg[0] == "error" else st.info)(msg[1])
    st.markdown("Analyse a **webcam**, an **IP / traffic-signal camera stream**, or take a **browser snapshot**.")
    ui.legend()
    mode = st.radio("Camera source", ["Webcam / USB camera", "IP camera / traffic-signal stream (RTSP / HTTP)",
                                      "Browser camera snapshot"], disabled=st.session_state["live_running"])
    if mode == "Browser camera snapshot":
        st.caption("Takes one photo with your device camera (works on phones too) and analyses it like an uploaded image.")
        shot = st.camera_input("Take a picture of the traffic")
        if shot is not None:
            try:
                img = load_image_bytes(shot.getvalue(), "camera_snapshot.png")
                with st.spinner("Analysing snapshot..."):
                    res = analyse_image(img, current_settings(), get_detector(), "camera_snapshot.png")
            except AppError as exc:
                st.error(str(exc))
                return
            ui.tag("AI DETECTION RESULT")
            st.image(bgr_to_rgb(res.annotated_bgr), use_column_width=True)
            a = res.analytics
            ui.cards_row([("Total cars", a["total_cars"]), ("Blue cars", a["blue_cars"]),
                          ("Other-colour cars", a["other_colour_cars"]), ("Pedestrians", a["pedestrians"])])
            st.download_button("Download processed snapshot", encode_image(res.annotated_bgr, "png"),
                               file_name=export_filename("camera_snapshot", "annotated", "png"), mime="image/png")
        return

    if mode.startswith("Webcam"):
        kind = "webcam"
        value = st.number_input("Camera number (0 = first camera)", 0, 20, 0, 1, disabled=st.session_state["live_running"])
    else:
        kind = "url"
        value = st.text_input("Stream address", placeholder="rtsp://username:password@192.168.1.20:554/stream1",
                              disabled=st.session_state["live_running"],
                              help="Find this in the camera's manual or web page. Use only cameras you are authorised to access.")
        with st.expander("Where do I get a traffic-signal camera address?"):
            st.markdown(
                "- **Your own / organisation's IP camera:** the camera manual lists an *RTSP URL*, usually like "
                "`rtsp://user:password@camera-ip:554/stream1`. The computer must be on the same network (or VPN).\n"
                "- **Phone as camera:** apps such as *IP Webcam* (Android) provide an `http://phone-ip:8080/video` address.\n"
                "- **Public city traffic cameras** are often web pages or HLS (`.m3u8`) feeds. Some work here, many do not, "
                "and many are not licensed for analysis - check the terms first.\n"
                "- Streams must be H.264 or MJPEG. Passwords are hidden on screen but are not encrypted by RTSP.")
    minutes = st.number_input("Auto-stop after (minutes)", 1, 120, cfg.LIVE_MAX_MINUTES_DEFAULT, 1,
                              disabled=st.session_state["live_running"])
    b1, b2 = st.columns(2)
    b1.button("Start live analysis", type="primary", on_click=_start_live, use_container_width=True,
              disabled=st.session_state["live_running"])
    b2.button("Stop", on_click=_stop_live, use_container_width=True, disabled=not st.session_state["live_running"])
    st.caption("'Cars in view now' counts what the camera sees at this moment. It is not a validated queue length or "
               "traffic-density measure, and the signal's red/green phase is not detected.")

    if st.session_state["live_running"]:
        _run_live(kind, value, int(minutes), get_detector(), current_settings(),
                  int(st.session_state.get("s_stride", cfg.DEFAULT_FRAME_STRIDE)))
    _live_summary()
