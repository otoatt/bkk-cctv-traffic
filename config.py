"""
Project settings shared by every step.

Change DATASET_DIR to wherever the "100_cameras" folder lives.
In Google Colab: open the shared Drive link, click "Add shortcut to Drive",
then mount Drive. The folder will be at /content/drive/MyDrive/100_cameras
"""

import os

# ---------------------------------------------------------------
# Paths
# ---------------------------------------------------------------
# All outputs (CSV files, sample images) are written here.
# The Streamlit app reads from the same folder.
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# Use the local "cctv_images" folder next to this file if it exists,
# otherwise the Colab Drive path.
LOCAL_DATASET_DIR = os.path.join(PROJECT_DIR, "cctv_images")
if os.path.isdir(LOCAL_DATASET_DIR):
    DEFAULT_DATASET_DIR = LOCAL_DATASET_DIR
else:
    DEFAULT_DATASET_DIR = "/content/drive/MyDrive/100_cameras"
DATASET_DIR = os.environ.get("BKK_DATASET_DIR", DEFAULT_DATASET_DIR)
REAL_DATA_DIR = os.path.join(PROJECT_DIR, "data")
DEMO_DATA_DIR = os.path.join(PROJECT_DIR, "data_demo")

# You can point every step at another folder by setting the BKK_DATA_DIR
# environment variable (make_demo_data.py uses this for the demo folder).
DATA_DIR = os.environ.get("BKK_DATA_DIR", REAL_DATA_DIR)
SAMPLE_IMAGE_DIR = os.path.join(DATA_DIR, "samples")

# ---------------------------------------------------------------
# Dashboard settings
# ---------------------------------------------------------------
# To undo the changes of 8 December 2026, use:
#   CONFIDENCE = 0.50
#   SHOW_CONFIDENCE_SLIDER = True
#   HIDDEN_TABS = []
CONFIDENCE = 0.25                  # 0.25 or 0.50 (for another value, run analyse_by_type.py afterwards)
SHOW_CONFIDENCE_SLIDER = False     # True = the sidebar has a slider again
HIDDEN_TABS = ["Our data", "Camera groups", "Anomalies"]
NEW_LOOK = True                    # False = the plain look with the sidebar again (look.py)
SHORT_SUMMARY = True               # True = the short Summary page (summary_tab.py), False = the long one (answer_tab.py)

# ---------------------------------------------------------------
# Time settings
# ---------------------------------------------------------------
TIMEZONE = "Asia/Bangkok"

# ---------------------------------------------------------------
# Image quality thresholds (used in Step 1)
# ---------------------------------------------------------------
# An image whose pixel standard deviation is below this is basically one
# flat colour, e.g. a black "no signal" frame.
BLANK_STD_THRESHOLD = 8.0

# The same picture showing up in this many different cameras is almost
# certainly a placeholder ("camera offline" logo) rather than a real view.
PLACEHOLDER_MIN_CAMERAS = 3

# Average grayscale brightness (0-255) below this counts as a dark image.
DARK_BRIGHTNESS_THRESHOLD = 60

# ---------------------------------------------------------------
# YOLO settings (used in Step 1)
# ---------------------------------------------------------------
YOLO_MODEL = "yolov8s.pt"     # "yolov8n.pt" is faster, "yolov8m.pt" is more accurate
YOLO_IMAGE_SIZE = 640
YOLO_CONFIDENCE = 0.25
YOLO_BATCH_SIZE = 32


def pick_yolo_device():
    """CUDA GPU in Colab, Apple GPU (MPS) on a Mac, otherwise CPU.
    Set BKK_YOLO_DEVICE (e.g. "cpu", "mps", "0") to choose by hand."""
    if os.environ.get("BKK_YOLO_DEVICE"):
        return os.environ["BKK_YOLO_DEVICE"]
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return 0
    # Recent torch versions crash on MPS before macOS 15, so use the CPU there
    import platform
    mac_version = platform.mac_ver()[0]
    if mac_version and int(mac_version.split(".")[0]) >= 15 and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

# COCO class id -> the column name we use in our tables
YOLO_CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    9: "traffic_light",
}
VEHICLE_COLUMNS = ["car", "motorcycle", "bus", "truck", "bicycle"]

# ---------------------------------------------------------------
# Web scraping settings (used in Step 2)
# ---------------------------------------------------------------
# Cameras closer than this grid size share one weather / air-quality request.
# 0.05 degrees is roughly 5.5 km, close to the resolution of the weather model.
WEATHER_GRID_DEGREES = 0.05

# Radius used when counting places (schools, malls, stations...) near a camera
OSM_RADIUS_METERS = 500

# Bangkok city centre, used only if a camera has no coordinates
BANGKOK_CENTER = (13.7563, 100.5018)

REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/119.0 Safari/537.36"
}


def make_output_folders():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(SAMPLE_IMAGE_DIR, exist_ok=True)
