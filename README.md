# Car Colour Detection AI - Intelligent Traffic Monitoring System

AI-powered vehicle colour recognition and pedestrian analytics for **images, videos and live cameras**
(webcam, IP / traffic-signal camera stream, browser snapshot).

## 1. Project overview
The app finds cars and people in traffic footage, identifies each car's body colour, and draws coloured rectangles:

| Rectangle | Meaning |
|---|---|
| **RED** | the car's predicted colour is **blue** |
| **BLUE** | any **other** colour car (or Unknown) |
| **GREEN** | a **person** |

(Buses, trucks and motorcycles, if shown, use grey and are never counted as cars.)

## 2. Problem statement
Develop a model that predicts the colour of cars in traffic, counts the cars at a traffic signal, marks blue cars with a red
rectangle and other cars with blue rectangles, shows the number of people present, and provides a GUI with input-image preview.

## 3. Objectives
Detect cars and people with a real pretrained model; classify car colour with OpenCV/HSV; count cars (total = blue + other);
count pedestrians separately; provide a beginner-friendly GUI, analytics, exports, tests and documentation.

## 4. Features
* Image upload (JPG / JPEG / PNG) with preview, remove / replace, sample selector
* **Video upload** (MP4 / AVI / MOV / MKV / WEBM) -> annotated video, per-frame counts, **unique** car counts (tracking)
* **Live camera**: USB / built-in webcam, **IP or traffic-signal camera stream (RTSP / HTTP)**, or browser snapshot
* Settings: confidence slider, quality, pedestrian on/off, colour labels on/off, confidence labels on/off, reset
* Real step-by-step progress (no fake progress bars), side-by-side original vs result, legend
* Detection table with filters, vehicle cards, interactive Plotly analytics, confidence monitoring, factual insights
* Exports: processed image (PNG/JPG), CSV, JSON, PDF report; for video: annotated video + CSV + JSON

## 5. Technology stack
Python 3.11, YOLO11 (Ultralytics), PyTorch, OpenCV, NumPy, Pillow, Streamlit, Plotly, Pandas, ReportLab, Pytest.

## 6. Architecture
```
app.py                  Streamlit entry point
config/settings.py      constants, class IDs, colour rules, limits
models/model_loader.py  first-run weight download + local reuse
core/detector.py        YOLO11 wrapper (CPU / GPU auto-select)
core/colour_classifier.py   HSV car-body colour classification
core/box_rules.py       MANDATORY rectangle-colour rules
core/vehicle_counter.py duplicate suppression, IDs, car counting
core/pedestrian_detector.py  pedestrian selection / counting
core/image_processor.py drawing boxes + labels
core/analytics.py       statistics, confidence stats, insights
core/pipeline.py        image pipeline (7 genuine stages)
core/tracker.py, video_analyzer.py, video_processor.py, live_stream.py   video + live
ui/                     styles, components, pages
utils/                  image loading, exports (CSV/JSON/PDF), helpers
tests/                  automated tests
docs/                   report, methodology, user guide
```

## 7. AI detection methodology
YOLO11s pretrained on COCO detects `car`, `motorcycle`, `bus`, `truck` and `person`. Only `car` is counted as a car.
Model NMS runs first; a second pass removes duplicate boxes (same class IoU >= 0.6, or the same object labelled as two vehicle
types IoU >= 0.85). The model is **not** trained on a custom dataset.

## 8. Colour classification methodology
Crop each car -> keep the body region (trim windows, shadow, edges) -> median blur -> HSV -> each pixel gets a colour by fixed
rules -> the most common colour wins. If the winner has < 30 % of pixels, or too few pixels exist, the result is
**Other / Unknown**. The "Colour Pixel Agreement" shown is a pixel share, **not a probability**.

## 9. Rectangle colour rules
Blue car -> RED. Every other colour or Unknown -> BLUE. Person -> GREEN. The rectangle depends on the *predicted* colour.

## 10-12. Installation (Windows 11)
1. Install Python 3.11 from python.org (tick **Add Python to PATH**).
2. Open **Command Prompt** in the project folder (type `cmd` in the folder's address bar).
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
(First install downloads PyTorch, about 200 MB on CPU. An NVIDIA GPU is optional.)

## 13. Model weights
Nothing to do: on first analysis the app downloads `yolo11s.pt` (about 19 MB) into `models/weights/` and reuses it later.
Offline? Download it manually - see `models/README.md`.

## 14. Run
```
streamlit run app.py
```
The browser opens at http://localhost:8501.

## 15. Using the GUI
**Home** -> upload an image or video (or load a sample) -> **Start analysis**. Then use *Image Analysis*, *Video Analysis*,
*Vehicle Details*, *Traffic Analytics*, *Reports & Exports*. For cameras open **Live Camera**:
* **Webcam**: choose camera number (0 = first), Start.
* **IP / traffic-signal camera**: paste its RTSP/HTTP address, e.g. `rtsp://user:password@192.168.1.20:554/stream1`, Start.
* **Browser snapshot**: take a photo with your device camera.
Use only cameras you are authorised to access.

## 16. Exports
Image: *Image Analysis* / *Reports & Exports* pages (PNG, JPG, CSV, JSON, PDF). Video and live sessions: download buttons on their pages.

## 17. Testing
```
pytest
```
The tests use synthetic images/videos and a stand-in detector, so they check the **logic** (colour rules, counting, tracking,
exports, error handling) and run without model weights. They do **not** measure real YOLO accuracy.

## 18. Limitations
* Colour is estimated from pixels: night scenes, strong reflections, tinted lights and camera white balance cause errors;
  white / silver / grey are the most easily confused.
* Road, background or occluding objects inside a car's box can bias its colour.
* Small, distant or heavily hidden cars can be missed; use the *High accuracy* setting.
* Video / live **unique** counts come from a simple IoU tracker and can over- or under-count in dense traffic or after long occlusion.
* "Cars in view" is not a validated queue-length or traffic-density measure; the signal's red/green phase is not detected.
* CPU processing of video is slow; use "analyse every Nth frame". Annotated video may need VLC if the browser cannot play it
  (if `ffmpeg` is installed the app re-encodes to H.264 for browser playback).
* Public city traffic camera pages are often not directly readable and may have usage restrictions.

## 19. Future improvements
Train a small colour CNN on a labelled dataset; ByteTrack/BoT-SORT tracking; signal-phase detection; lane-wise counting; database logging; alerts.

## 20. Troubleshooting
| Problem | Fix |
|---|---|
| `python` not recognised | Reinstall Python with *Add to PATH* ticked |
| `pip install` fails on torch | Upgrade pip: `python -m pip install --upgrade pip`, retry; use Python 3.11 |
| Model download fails | Check internet / proxy; download `yolo11s.pt` manually into `models/weights/` |
| Webcam not opening | Close Teams/Zoom, allow camera access in Windows Privacy settings, try camera number 1 |
| RTSP stream not opening | Check URL, user/password, same network, port 554 open; try the camera's MJPEG/HTTP address |
| Video result blank | Download it and open in VLC (browser can't play that codec) |
| Everything is slow | Choose *Fast* quality, raise "analyse every Nth frame", close other programs |
| No cars found | Lower the confidence threshold or use *High accuracy* |

## Licence note
MIT for this project's code. Ultralytics YOLO11 is AGPL-3.0 - check its terms before commercial use.
