"""Central configuration: constants, class IDs, colour rules and limits."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = BASE_DIR / "models" / "weights"
SAMPLE_DIR = BASE_DIR / "assets" / "sample_images"
LOGO_PATH = BASE_DIR / "assets" / "logo.png"
OUTPUT_DIR = BASE_DIR / "outputs"

APP_TITLE = "INTELLIGENT TRAFFIC MONITORING SYSTEM"
APP_SUBTITLE = "AI-Powered Vehicle Colour Recognition and Pedestrian Analytics"
PROJECT_NAME = "Car Colour Detection AI"

# ---- Model (pretrained on COCO; NOT trained on a custom dataset) ----
MODEL_NAME = "yolo11s.pt"
MODEL_DISPLAY_NAME = "YOLO11s (Ultralytics, COCO-pretrained)"
MODEL_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt"
MODEL_MIN_BYTES = 1_000_000          # anything smaller is a broken download
DOWNLOAD_TIMEOUT_S = 30

# COCO class IDs used by the pretrained model
CLASS_PERSON = 0
CLASS_CAR = 2
CLASS_MOTORCYCLE = 3
CLASS_BUS = 5
CLASS_TRUCK = 7
VEHICLE_CLASS_NAMES = {
    CLASS_CAR: "car",
    CLASS_MOTORCYCLE: "motorcycle",
    CLASS_BUS: "bus",
    CLASS_TRUCK: "truck",
}
OTHER_VEHICLE_TYPES = ("motorcycle", "bus", "truck")
ID_PREFIX = {"car": "CAR", "person": "PED", "motorcycle": "MC", "bus": "BUS", "truck": "TRK"}

# ---- Input limits ----
SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png")
MAX_FILE_MB = 20
MAX_PIXELS = 40_000_000              # ~ 8000 x 5000

# ---- Detection settings ----
DEFAULT_CONFIDENCE = 0.35
MIN_CONFIDENCE, MAX_CONFIDENCE = 0.10, 0.90
NMS_IOU = 0.5                        # model-side NMS
DUP_IOU_SAME_CLASS = 0.6             # second duplicate-suppression pass
DUP_IOU_CROSS_VEHICLE = 0.85         # same object labelled as two vehicle types
MIN_BOX_SIDE_PX = 8
QUALITY_PRESETS = {
    "Fast (640 px)": 640,
    "Balanced (960 px)": 960,
    "High accuracy (1280 px)": 1280,
}
DEFAULT_QUALITY = "Balanced (960 px)"

# ---- Colour classification ----
COLOUR_NAMES = [
    "Blue", "Red", "White", "Black", "Silver", "Grey",
    "Green", "Yellow", "Orange", "Brown", "Other / Unknown",
]
UNKNOWN_COLOUR = "Other / Unknown"
MIN_COLOUR_PIXELS = 150              # fewer valid body pixels -> Unknown
MIN_WINNER_SHARE = 0.30              # winner must own >= 30 % of body pixels
COLOUR_HEX = {                       # only used to colour charts
    "Blue": "#2563EB", "Red": "#DC2626", "White": "#F8FAFC", "Black": "#111827",
    "Silver": "#CBD5E1", "Grey": "#6B7280", "Green": "#16A34A", "Yellow": "#FACC15",
    "Orange": "#F97316", "Brown": "#92400E", "Other / Unknown": "#A78BFA",
}

# ---- Mandatory rectangle colours (OpenCV BGR order!) ----
RECT_BGR = {
    "RED": (0, 0, 255),
    "BLUE": (255, 0, 0),
    "GREEN": (0, 200, 0),
    "GREY": (170, 170, 170),         # extra vehicle types only (bus / truck / motorcycle)
}
RECT_HEX = {"RED": "#FF0000", "BLUE": "#0000FF", "GREEN": "#00C800", "GREY": "#AAAAAA"}

# ---- Video and live camera ----
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")
MAX_VIDEO_MB = 200
MAX_VIDEO_PROCESSED_FRAMES = 1500     # safety cap on how many frames one run analyses
VIDEO_MAX_SIDE = 1280                 # larger frames are scaled down (keeps aspect ratio)
LIVE_MAX_SIDE = 960
DEFAULT_FRAME_STRIDE = 5              # analyse every 5th frame
STRIDE_OPTIONS = (1, 2, 3, 5, 10, 15)
TRACK_IOU = 0.30
TRACK_MAX_MISSED = 8                  # processed frames a track may disappear before it is closed
TRACK_MIN_HITS = 2                    # detections needed before a track is confirmed and counted
STREAM_SCHEMES = ("rtsp://", "rtsps://", "http://", "https://")
LIVE_MAX_MINUTES_DEFAULT = 10
LIVE_MAX_CONSECUTIVE_FAILURES = 30
