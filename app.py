"""
Bangkok CCTV Traffic Dashboard
Run:  streamlit run app.py

Reads the files made by step1, step2 and step3 from data/.
If data/ has not been filled yet, it falls back to data_demo/ (fake data from
make_demo_data.py) and shows a warning at the top.
"""

import os
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans

import config

st.set_page_config(page_title="Bangkok CCTV Traffic", layout="wide")

# ------------------------------------------------------------------
# Which data folder to use
# ------------------------------------------------------------------
if os.path.exists(os.path.join(config.REAL_DATA_DIR, "analysis_hourly.csv")):
    DATA_DIR = config.REAL_DATA_DIR
    IS_DEMO = False
else:
    DATA_DIR = config.DEMO_DATA_DIR
    IS_DEMO = True

VEHICLE_TYPES = ["car", "motorcycle", "bus", "truck", "bicycle"]
METRIC_LABELS = {
    "vehicles": "Vehicles per image",
    "occupancy": "Road occupancy (share of image covered by vehicles)",
    "car": "Cars per image",
    "motorcycle": "Motorcycles per image",
    "bus": "Buses per image",
    "truck": "Trucks per image",
    "person": "People per image",
    "motorcycle_share": "Motorcycle share of vehicles",
}
RAIN_COLOURS = {"dry": "#bdbdbd", "light": "#9ecae1", "moderate": "#4292c6", "heavy": "#08306b"}
WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
BANGKOK_MAP_CENTER = {"lat": 13.77, "lon": 100.56}


def path(file_name, folder=None):
    return os.path.join(folder or DATA_DIR, file_name)


# ------------------------------------------------------------------
# Load data (cached so the app stays fast)
# ------------------------------------------------------------------
@st.cache_data
def load_csv(file_name, date_columns=None, folder=None):
    file_path = path(file_name, folder)
    if not os.path.exists(file_path):
        return None
    try:
        table = pd.read_csv(file_path, dtype={"camera_id": str})
    except pd.errors.EmptyDataError:
        return None   # e.g. no camera had enough rainy hours
    if date_columns is not None:
        for column in date_columns:
            if column in table.columns:
                table[column] = pd.to_datetime(table[column])
    return table


@st.cache_data
def load_summary(folder=None):
    file_path = path("analysis_summary.json", folder)
    if not os.path.exists(file_path):
        return {}
    with open(file_path, encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------
# Detector and confidence threshold. Chosen first, because they decide which files are loaded:
# YOLOv8s at 0.25 is data/ itself (Steps 1-3); every other choice has its own Step 3 run in
# data/variants/<yolo|rfdetr>_<threshold>/ (make_detector_variants.py).
# ------------------------------------------------------------------
COMPARE_DIR = os.path.join(DATA_DIR, "detector_comparison")
VARIANTS_DIR = os.path.join(DATA_DIR, "variants")
DETECTOR_COUNT_FILES = {"YOLOv8s": "yolo_all_counts.parquet", "RF-DETR 2XLarge": "rfdetr_all_counts.parquet"}
DETECTOR_KEYS = {"YOLOv8s": "yolo", "RF-DETR 2XLarge": "rfdetr"}


def count_file_stamp(detector_name):
    path_ = os.path.join(COMPARE_DIR, DETECTOR_COUNT_FILES[detector_name])
    return os.path.getmtime(path_) if os.path.exists(path_) else None


st.sidebar.header("Filters")
detector = "YOLOv8s"
detector_threshold = 0.25
available_detectors = [name for name in DETECTOR_COUNT_FILES if count_file_stamp(name) is not None]
if len(available_detectors) > 0:
    detector = st.sidebar.radio("Detector", list(DETECTOR_COUNT_FILES),
                                help="Which object detector's vehicle counts the dashboard uses.")
    detector_threshold = st.sidebar.slider(
        "Confidence threshold", 0.10, 0.90, 0.25, 0.05,
        help="Only objects the detector is at least this sure about are counted. 0.25 is what Step 1 used.")
is_original_counts = detector == "YOLOv8s" and abs(detector_threshold - 0.25) < 1e-9
variant_folder = None
if not is_original_counts:
    candidate = os.path.join(VARIANTS_DIR, f"{DETECTOR_KEYS[detector]}_{detector_threshold:.2f}")
    if os.path.exists(os.path.join(candidate, "analysis_hourly.csv")) and \
            os.path.exists(os.path.join(candidate, "analysis_summary.json")):
        variant_folder = candidate
ANALYSIS_DIR = variant_folder   # None = data/

# Step 3's tables (and the per-picture table) come from the chosen variant; the rest from data/
hourly_all = load_csv("analysis_hourly.csv", ["timestamp_hour"], ANALYSIS_DIR)
images_all = load_csv("traffic_clean.csv", ["timestamp", "timestamp_hour"], ANALYSIS_DIR)
inventory = load_csv("image_inventory.csv", ["timestamp"])
cameras = load_csv("camera_grid.csv")
if cameras is None:
    cameras = load_csv("cameras.csv")
clusters_saved = load_csv("camera_clusters.csv", folder=ANALYSIS_DIR)
cluster_scores = load_csv("cluster_scores.csv", folder=ANALYSIS_DIR)
model_results = load_csv("model_results.csv", folder=ANALYSIS_DIR)
importance = load_csv("feature_importance.csv", folder=ANALYSIS_DIR)
predictions = load_csv("model_predictions.csv", ["timestamp_hour"], ANALYSIS_DIR)
anomalies_all = load_csv("anomalies.csv", ["timestamp_hour"], ANALYSIS_DIR)
lag_table = load_csv("pm25_lag_correlation.csv", folder=ANALYSIS_DIR)
city_hourly = load_csv("city_hourly.csv", ["timestamp_hour"], ANALYSIS_DIR)
rain_by_camera = load_csv("rain_effect_by_camera.csv", folder=ANALYSIS_DIR)
holidays = load_csv("holidays.csv")
osm = load_csv("osm_features.csv")
camera_signals = load_csv("camera_signals.csv")      # Step 2.6: nearest mapped traffic light per camera
traffic_signals = load_csv("traffic_signals.csv")    # Step 2.6: OpenStreetMap traffic lights
summary = load_summary(ANALYSIS_DIR)

# ------------------------------------------------------------------
# Fallback when Step 3 has not been run for a choice yet: swap only the counts
# (compare_detectors.py --all-yolo and --all make the count files)
# ------------------------------------------------------------------
PER_IMAGE_COUNT_COLUMNS = ["person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic_light",
                           "vehicles", "occupancy", "mean_confidence"]
HOURLY_COUNT_COLUMNS = ["vehicles", "car", "motorcycle", "bus", "truck", "bicycle", "person",
                        "occupancy", "mean_confidence", "motorcycle_share"]


@st.cache_data(show_spinner=False)
def per_picture_counts(detector_name, threshold, file_stamp):
    """One row per picture: object counts, occupancy and mean vehicle confidence at this threshold."""
    table = pd.read_parquet(os.path.join(COMPARE_DIR, DETECTOR_COUNT_FILES[detector_name]))
    table = table[np.isclose(table["threshold"], round(threshold, 2))].drop(columns="threshold")
    table["file_name"] = table["file_name"].astype(str)
    return table.reset_index(drop=True)


@st.cache_data(show_spinner="Switching detector...")
def counts_for_dashboard(detector_name, threshold, file_stamp):
    """Replacement count columns for traffic_clean (per picture) and analysis_hourly (per camera-hour)."""
    base = load_csv("traffic_clean.csv", ["timestamp", "timestamp_hour"])[["file_name", "camera_id", "timestamp_hour"]]
    per_image = base.merge(per_picture_counts(detector_name, threshold, file_stamp), on="file_name", how="left")
    whole_counts = [c for c in PER_IMAGE_COUNT_COLUMNS if c not in ("occupancy", "mean_confidence")]
    per_image[whole_counts] = per_image[whole_counts].fillna(0)
    per_image["occupancy"] = per_image["occupancy"].fillna(0)
    per_image["motorcycle_share"] = np.where(per_image["vehicles"] > 0,
                                             per_image["motorcycle"] / per_image["vehicles"], np.nan)
    per_hour = per_image.groupby(["camera_id", "timestamp_hour"]).agg(
        vehicles=("vehicles", "mean"), car=("car", "mean"), motorcycle=("motorcycle", "mean"),
        bus=("bus", "mean"), truck=("truck", "mean"), bicycle=("bicycle", "mean"), person=("person", "mean"),
        occupancy=("occupancy", "mean"), mean_confidence=("mean_confidence", "mean"),
        motorcycle_total=("motorcycle", "sum"), vehicles_total=("vehicles", "sum"),
    ).reset_index()
    per_hour["motorcycle_share"] = np.where(per_hour["vehicles_total"] > 0,
                                            per_hour["motorcycle_total"] / per_hour["vehicles_total"], np.nan)
    per_hour = per_hour.drop(columns=["motorcycle_total", "vehicles_total"])
    return per_image.drop(columns=["camera_id", "timestamp_hour"]), per_hour


if hourly_all is None:
    st.error("No analysis data found. Run step1, step2 and step3 first (or make_demo_data.py).")
    st.stop()

# camera_name may be missing if the dataset had no location file
if "camera_name" not in hourly_all.columns:
    hourly_all["camera_name"] = hourly_all["camera_id"]
camera_names = dict(zip(hourly_all["camera_id"], hourly_all["camera_name"]))

# Intersection or normal road (made by camera_location_type.py)
location_types = load_csv("camera_location_type.csv")
location_by_camera = {}
if location_types is not None:
    location_by_camera = dict(zip(location_types["camera_id"], location_types["location_type"]))
    hourly_all["location_type"] = hourly_all["camera_id"].map(location_by_camera).fillna("Unknown")

# ------------------------------------------------------------------
# Sidebar filters
# ------------------------------------------------------------------
# Counts for the chosen detector and threshold
counts_source = "YOLOv8s, confidence ≥ 0.25 (Step 1)"
step3_follows_choice = True
if variant_folder is not None:
    counts_source = f"{detector}, confidence ≥ {detector_threshold:.2f}"
elif not is_original_counts and images_all is not None:
    # Step 3 has not been re-run for this choice yet: swap the counts here (Step 3 results stay YOLOv8s 0.25)
    if detector in available_detectors:
        step3_follows_choice = False
        image_counts, hour_counts = counts_for_dashboard(detector, detector_threshold, count_file_stamp(detector))
        images_all = images_all.drop(
            columns=[c for c in PER_IMAGE_COUNT_COLUMNS + ["motorcycle_share"] if c in images_all.columns]
        ).merge(image_counts, on="file_name", how="left")
        hourly_all = hourly_all.drop(
            columns=[c for c in HOURLY_COUNT_COLUMNS if c in hourly_all.columns]
        ).merge(hour_counts, on=["camera_id", "timestamp_hour"], how="left")
        # Same "normal level" as Step 3: median for the camera, hour and weekday/weekend
        for column in ["vehicles", "occupancy"]:
            normal = hourly_all.groupby(["camera_id", "hour", "is_weekend"])[column].transform("median")
            hourly_all[f"{column}_normal"] = normal
            hourly_all[f"{column}_relative"] = np.where(normal > 0, hourly_all[column] / normal, np.nan)
        counts_source = f"{detector}, confidence ≥ {detector_threshold:.2f}"
    else:
        st.sidebar.warning(f"{detector} has not been run on every picture yet; showing Step 1's YOLOv8s counts.")
        detector, detector_threshold = "YOLOv8s", 0.25
if len(available_detectors) > 0:
    st.sidebar.caption(f"Counting with: **{counts_source}**")
    st.sidebar.divider()

min_date = hourly_all["timestamp_hour"].min().date()
max_date = hourly_all["timestamp_hour"].max().date()
date_range = st.sidebar.date_input("Date range", value=(min_date, max_date),
                                   min_value=min_date, max_value=max_date)
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date

day_types = sorted(hourly_all["day_type"].dropna().unique())
selected_day_types = st.sidebar.multiselect("Day type", day_types, default=day_types)

cluster_options = []
if "cluster_name" in hourly_all.columns:
    cluster_options = sorted(hourly_all["cluster_name"].dropna().unique())
selected_clusters = st.sidebar.multiselect("Camera group (from clustering)", cluster_options, default=cluster_options)

location_options = []
if "location_type" in hourly_all.columns:
    location_options = sorted(hourly_all["location_type"].dropna().unique())
selected_locations = st.sidebar.multiselect("Location type", location_options, default=location_options)

all_camera_ids = sorted(hourly_all["camera_id"].unique())
selected_cameras = st.sidebar.multiselect(
    "Cameras (empty = all)", all_camera_ids,
    format_func=lambda camera_id: f"{camera_id} - {camera_names.get(camera_id, '')}",
)

main_metric = st.sidebar.selectbox("Main measure", list(METRIC_LABELS.keys()),
                                   format_func=lambda key: METRIC_LABELS[key])

st.sidebar.caption(f"Data folder: `{os.path.basename(DATA_DIR)}`")


def apply_filters(table, time_column="timestamp_hour"):
    if table is None:
        return None
    keep = (table[time_column].dt.date >= start_date) & (table[time_column].dt.date <= end_date)
    if "day_type" in table.columns:
        keep = keep & table["day_type"].isin(selected_day_types)
    if "cluster_name" in table.columns and len(cluster_options) > 0:
        keep = keep & table["cluster_name"].isin(selected_clusters)
    if "location_type" in table.columns and len(location_options) > 0:
        keep = keep & table["location_type"].isin(selected_locations)
    if len(selected_cameras) > 0:
        keep = keep & table["camera_id"].isin(selected_cameras)
    return table[keep].copy()


hourly = apply_filters(hourly_all)

# Add day type and cluster to the per-image table so the same filters work
images = None
if images_all is not None:
    day_type_by_date = hourly_all.drop_duplicates("date").set_index("date")["day_type"]
    images = images_all.copy()
    images["day_type"] = images["date"].map(day_type_by_date)
    if "cluster_name" in hourly_all.columns:
        cluster_by_camera = hourly_all.drop_duplicates("camera_id").set_index("camera_id")["cluster_name"]
        images["cluster_name"] = images["camera_id"].map(cluster_by_camera)
    if len(location_by_camera) > 0:
        images["location_type"] = images["camera_id"].map(location_by_camera).fillna("Unknown")
    images = apply_filters(images, time_column="timestamp")

if len(hourly) == 0:
    st.warning("No data matches the filters.")
    st.stop()


def scatter_map(table, **kwargs):
    """px.scatter_map is new in plotly 5.24; older versions use scatter_mapbox."""
    if hasattr(px, "scatter_map"):
        figure = px.scatter_map(table, map_style="carto-positron", center=BANGKOK_MAP_CENTER, zoom=10, **kwargs)
    else:
        figure = px.scatter_mapbox(table, mapbox_style="carto-positron", center=BANGKOK_MAP_CENTER, zoom=10, **kwargs)
    figure.update_layout(margin={"l": 0, "r": 0, "t": 30, "b": 0}, height=560)
    return figure


def camera_summary(table):
    """One row per camera: averages + location."""
    per_camera = table.groupby("camera_id").agg(
        camera_name=("camera_name", "first"),
        lat=("lat", "first"),
        lon=("lon", "first"),
        vehicles=("vehicles", "mean"),
        occupancy=("occupancy", "mean"),
        car=("car", "mean"),
        motorcycle=("motorcycle", "mean"),
        bus=("bus", "mean"),
        truck=("truck", "mean"),
        person=("person", "mean"),
        hours=("timestamp_hour", "count"),
    ).reset_index()
    per_camera["motorcycle_share"] = per_camera["motorcycle"] / per_camera["vehicles"].replace(0, np.nan)
    return per_camera


# ------------------------------------------------------------------
# Page header
# ------------------------------------------------------------------
st.title("Bangkok CCTV Traffic Analysis")
st.caption(f"2190513 Data Science (ICE) project · 100 BMA traffic cameras · {detector} object detection "
           f"(confidence ≥ {detector_threshold:.2f}) + weather, air quality, holidays and OpenStreetMap")

if IS_DEMO:
    st.warning(
        "**DEMO DATA.** These numbers come from `make_demo_data.py`, not from the real images. "
        "Run step1 → step2 → step3 to replace them with real results.",
        icon="⚠️",
    )

if not (detector == "YOLOv8s" and abs(detector_threshold - 0.25) < 1e-9):
    if step3_follows_choice:
        st.info(
            f"Counting with **{detector}, confidence ≥ {detector_threshold:.2f}**. Every tab follows this choice, "
            "including the Step 3 analysis (key insights, rain effect, PM2.5 lag, Camera groups, Prediction and "
            "Anomalies), which was re-run on these counts."
        )
    else:
        st.info(
            f"Counting with **{detector}, confidence ≥ {detector_threshold:.2f}**. Every chart built from the counts "
            "follows this choice. Step 3 has not been re-run for this choice yet (`python make_detector_variants.py`), "
            "so the key-insight text, rain effect, PM2.5 lag, Camera groups, Prediction and Anomalies are still "
            "from YOLOv8s at 0.25."
        )

tabs = st.tabs([
    "Overview", "Data quality", "Time patterns", "Map", "Vehicle mix",
    "Weather & air", "Places", "Camera groups", "Prediction", "Anomalies", "Camera explorer",
    "Intersections vs roads", "YOLO vs RF-DETR",
])

# ==================================================================
# 1. Overview
# ==================================================================
with tabs[0]:
    column_1, column_2, column_3, column_4, column_5 = st.columns(5)
    if inventory is not None:
        column_1.metric("Raw images", f"{len(inventory):,}")
        column_2.metric("Usable after cleaning", f"{inventory['is_usable'].mean():.1%}")
    column_3.metric("Cameras", hourly["camera_id"].nunique())
    if images is not None:
        column_4.metric("Vehicles detected", f"{int(images['vehicles'].sum()):,}")
    column_5.metric("Camera-hours analysed", f"{len(hourly):,}")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Key insights")
        for line in summary.get("insights", []):
            st.markdown(f"- {line}")

    with right:
        st.subheader("How the pieces connect")
        st.graphviz_chart("""
        digraph {
            rankdir=TB; node [shape=box, style="rounded,filled", fillcolor="#eef3fb", fontname="Helvetica", fontsize=10];
            raw [label="GIVEN: 61k CCTV images\\n(100 BMA cameras, 25-31 Aug)", fillcolor="#fde8d8"];
            de [label="1. Data engineering\\ncleaning flags · timestamps · camera locations\\nYOLOv8s + RF-DETR 2XLarge detection\\nintersection / normal road"];
            ws [label="EXTERNAL: web scraping / APIs\\nOpen-Meteo weather + air quality\\nOpenStreetMap places, roads, traffic lights\\nBMA camera list · Nominatim", fillcolor="#fde8d8"];
            ds [label="2. Data science\\nhourly table · rain effect · PM2.5 lag · jams\\nKMeans · Random Forest · anomalies\\ndetector comparison"];
            viz [label="3. Streamlit dashboard\\n(detector + threshold filter)", fillcolor="#e3f4e6"];
            ins [label="4. Insights", fillcolor="#e3f4e6"];
            raw -> de -> ds; ws -> de; ws -> ds; ds -> viz -> ins;
        }
        """)

    st.subheader("Data sources")
    st.caption("**Given** = provided by the course. **External** = collected by our own scripts (the required "
               "web-scraping task: 6 working sources). **Produced by us** = made from the given and external data. "
               "**Tool** = pretrained models we used.")
    signal_status = "✅"
    if camera_signals is not None and traffic_signals is not None:
        signal_status = (f"✅ {len(traffic_signals)} lights; incomplete map "
                         f"({int(camera_signals['has_signal_nearby'].sum())} of 100 cameras have one within 100 m)")
    sources = pd.DataFrame([
        {"Data": "BMA traffic CCTV images", "Type": "Given",
         "Method": "Course Google Drive (scraped from BMA Traffic by the course)",
         "Status": f"✅ {len(inventory):,} pictures, 100 cameras, 25-31 Aug 2026" if inventory is not None else "✅",
         "Used for": "Everything: vehicle and people counts, road occupancy, image quality"},
        {"Data": "Open-Meteo Weather API", "Type": "External", "Method": "REST API",
         "Status": "✅ hourly, 11 weather grid cells",
         "Used for": "Rain effect, day/night from sunrise and sunset, prediction features"},
        {"Data": "Open-Meteo Air Quality API", "Type": "External", "Method": "REST API",
         "Status": "✅ hourly, modelled (Copernicus CAMS)", "Used for": "Traffic vs PM2.5 lag"},
        {"Data": "OpenStreetMap Overpass API: places, roads, train stations", "Type": "External",
         "Method": "REST API (Overpass QL)", "Status": "✅ 100 cameras",
         "Used for": "Places tab, prediction features"},
        {"Data": "OpenStreetMap Overpass API: traffic lights", "Type": "External", "Method": "REST API (Overpass QL)",
         "Status": signal_status, "Used for": "Traffic lights: queues or jams (Intersections tab)"},
        {"Data": "BMA Traffic camera list (bmatraffic.com)", "Type": "External",
         "Method": "Web scraping (camera list in the map page's JavaScript)", "Status": "✅ 477 cameras",
         "Used for": "Camera coordinates and English names"},
        {"Data": "OpenStreetMap Nominatim", "Type": "External", "Method": "Geocoding API",
         "Status": "✅ cameras missing from the BMA list", "Used for": "Camera coordinates"},
        {"Data": "Air4Thai (Pollution Control Dept.)", "Type": "External", "Method": "REST API",
         "Status": "⚠️ station list only (89 stations); the hourly PM2.5 history returned no data",
         "Used for": "Not used (modelled PM2.5 used instead)"},
        {"Data": "timeanddate.com holidays", "Type": "External", "Method": "HTML scraping (BeautifulSoup)",
         "Status": "⚠️ page no longer has the holiday table; Python `holidays` package used instead",
         "Used for": "Holiday flag (no public holiday in 25-31 Aug)"},
        {"Data": "Vehicle and people counts per picture", "Type": "Produced by us",
         "Method": "YOLOv8s and RF-DETR 2XLarge on the given pictures", "Status": "✅ 60,232 usable pictures",
         "Used for": "All traffic charts (sidebar chooses the detector)"},
        {"Data": "Cleaning flags and image quality", "Type": "Produced by us", "Method": "Step 1",
         "Status": "✅ blank / frozen / placeholder / dark", "Used for": "Data quality tab"},
        {"Data": "Intersection / normal road labels", "Type": "Produced by us",
         "Method": "Camera names, checked against OpenStreetMap", "Status": "✅ 51 / 49 cameras",
         "Used for": "Intersections tab, sidebar filter"},
        {"Data": "Hourly table, clusters, models, anomalies, insights", "Type": "Produced by us", "Method": "Step 3",
         "Status": "✅", "Used for": "Most tabs"},
        {"Data": "YOLOv8s (Ultralytics, COCO)", "Type": "Tool", "Method": "Pretrained object detector",
         "Status": "✅", "Used for": "Counting objects"},
        {"Data": "RF-DETR 2XLarge (Roboflow)", "Type": "Tool",
         "Method": "Pretrained object detector (Platform Model License)", "Status": "✅",
         "Used for": "Counting objects, detector comparison"},
    ])
    st.dataframe(sources, hide_index=True, width="stretch")

    if st.checkbox("Show raw hourly data"):
        st.write(hourly.head(500))

# ==================================================================
# 2. Data quality
# ==================================================================
with tabs[1]:
    if inventory is None:
        st.info("image_inventory.csv not found.")
    else:
        st.markdown("Every raw image is checked before detection. Bad images are removed so they do not "
                    "count as empty roads. Dark images are kept but marked, because night detection is weaker.")

        flag_columns = ["is_corrupt", "is_blank", "is_frozen", "is_placeholder", "is_duplicate_time", "is_dark"]
        flag_labels = {
            "is_corrupt": "Corrupt file", "is_blank": "Blank / no signal", "is_frozen": "Frozen feed (repeat)",
            "is_placeholder": "Offline placeholder", "is_duplicate_time": "Duplicate timestamp",
            "is_dark": "Dark (kept, marked)",
        }
        flag_counts = []
        for column in flag_columns:
            flag_counts.append({"problem": flag_labels[column], "images": int(inventory[column].sum())})
        flag_counts = pd.DataFrame(flag_counts)

        left, right = st.columns(2)
        with left:
            figure = px.bar(flag_counts, x="images", y="problem", orientation="h", text="images",
                            title="Images flagged by each quality check")
            figure.update_layout(yaxis_title="")
            st.plotly_chart(figure, width="stretch")
        with right:
            usable_by_camera = inventory.groupby("camera_id")["is_usable"].mean().reset_index()
            usable_by_camera = usable_by_camera.sort_values("is_usable")
            figure = px.bar(usable_by_camera.head(20), x="is_usable", y="camera_id", orientation="h",
                            title="20 cameras with the lowest share of usable images",
                            labels={"is_usable": "Usable share", "camera_id": ""})
            figure.update_xaxes(tickformat=".0%")
            st.plotly_chart(figure, width="stretch")

        inventory_copy = inventory.copy()
        inventory_copy["date"] = inventory_copy["timestamp"].dt.date.astype(str)
        coverage = inventory_copy.pivot_table(index="camera_id", columns="date", values="is_usable", aggfunc="sum").fillna(0)
        figure = px.imshow(coverage, aspect="auto", color_continuous_scale="Blues",
                           labels={"color": "Usable images"},
                           title="Coverage: usable images per camera per day (gaps = camera down)")
        figure.update_layout(height=650)
        st.plotly_chart(figure, width="stretch")

        left, right = st.columns(2)
        with left:
            inventory_copy["hour"] = inventory_copy["timestamp"].dt.hour
            figure = px.box(inventory_copy[inventory_copy["is_usable"]], x="hour", y="brightness",
                            points=False, title="Image brightness by hour of day")
            figure.add_hline(y=config.DARK_BRIGHTNESS_THRESHOLD, line_dash="dash",
                             annotation_text="dark threshold")
            st.plotly_chart(figure, width="stretch")
        with right:
            if "is_night" in hourly.columns:
                confidence = hourly.groupby(["hour"]).agg(
                    mean_confidence=("mean_confidence", "mean")).reset_index()
                figure = px.line(confidence, x="hour", y="mean_confidence", markers=True,
                                 title="Average YOLO confidence by hour (lower at night)")
                st.plotly_chart(figure, width="stretch")

        per_camera_count = inventory.groupby("camera_id").size().reset_index(name="images")
        figure = px.histogram(per_camera_count, x="images", nbins=30, title="Raw images per camera")
        st.plotly_chart(figure, width="stretch")

# ==================================================================
# 3. Time patterns
# ==================================================================
with tabs[2]:
    metric_label = METRIC_LABELS[main_metric]

    by_hour = hourly.groupby(["day_type", "hour"])[main_metric].mean().reset_index()
    figure = px.line(by_hour, x="hour", y=main_metric, color="day_type", markers=True,
                     title=f"{metric_label} by hour of day", labels={main_metric: metric_label})
    figure.update_xaxes(dtick=2)
    st.plotly_chart(figure, width="stretch")

    left, right = st.columns(2)
    with left:
        heat = hourly.pivot_table(index="weekday", columns="hour", values=main_metric, aggfunc="mean")
        heat = heat.reindex([day for day in WEEKDAY_ORDER if day in heat.index])
        figure = px.imshow(heat, aspect="auto", color_continuous_scale="YlOrRd",
                           title=f"{metric_label}: weekday x hour", labels={"color": ""})
        st.plotly_chart(figure, width="stretch")
    with right:
        mix_by_hour = hourly.groupby("hour")[VEHICLE_TYPES].mean().reset_index()
        mix_long = mix_by_hour.melt(id_vars="hour", var_name="type", value_name="per_image")
        figure = px.area(mix_long, x="hour", y="per_image", color="type",
                         title="Vehicle types by hour (average per image)")
        st.plotly_chart(figure, width="stretch")

    timeline = hourly.groupby("timestamp_hour")[main_metric].mean().reset_index()
    figure = px.line(timeline, x="timestamp_hour", y=main_metric,
                     title=f"City-wide {metric_label.lower()} over time", labels={main_metric: metric_label})
    if holidays is not None:
        for index, holiday in holidays.iterrows():
            holiday_start = pd.Timestamp(holiday["date"])
            if start_date <= holiday_start.date() <= end_date:
                figure.add_vrect(x0=holiday_start, x1=holiday_start + pd.Timedelta(days=1),
                                 fillcolor="green", opacity=0.12, line_width=0,
                                 annotation_text=holiday["holiday_name"], annotation_position="top left")
    st.plotly_chart(figure, width="stretch")

    day_summary = hourly.groupby("day_type")[["vehicles", "occupancy", "motorcycle_share"]].mean().reset_index()
    st.dataframe(day_summary.style.format({"vehicles": "{:.2f}", "occupancy": "{:.3f}", "motorcycle_share": "{:.1%}"}),
                 hide_index=True)

# ==================================================================
# 4. Map
# ==================================================================
with tabs[3]:
    st.markdown("Bubble colour and size show the average for each camera. Use the slider to see one hour of the day.")
    use_hour = st.checkbox("Filter by hour of day", value=False)
    map_table = hourly
    title_suffix = "all hours"
    if use_hour:
        hour_to_filter = st.slider("Hour", 0, 23, 8)
        map_table = hourly[hourly["hour"] == hour_to_filter]
        title_suffix = f"{hour_to_filter:02d}:00 - {hour_to_filter:02d}:59"

    per_camera = camera_summary(map_table).dropna(subset=["lat", "lon"])
    per_camera["size"] = per_camera[main_metric].fillna(0).clip(lower=0) + 1e-6
    figure = scatter_map(
        per_camera, lat="lat", lon="lon", color=main_metric, size="size", size_max=22,
        hover_name="camera_name", hover_data={"camera_id": True, "vehicles": ":.1f", "occupancy": ":.3f",
                                              "motorcycle_share": ":.0%", "size": False, "lat": False, "lon": False},
        color_continuous_scale="Turbo", title=f"{METRIC_LABELS[main_metric]} ({title_suffix})",
    )
    st.plotly_chart(figure, width="stretch")

    left, right = st.columns(2)
    ranked = per_camera.sort_values(main_metric, ascending=False)
    with left:
        st.markdown("**Top 10 cameras**")
        st.dataframe(ranked[["camera_id", "camera_name", main_metric]].head(10), hide_index=True)
    with right:
        st.markdown("**Bottom 10 cameras**")
        st.dataframe(ranked[["camera_id", "camera_name", main_metric]].tail(10), hide_index=True)

# ==================================================================
# 5. Vehicle mix
# ==================================================================
with tabs[4]:
    per_camera = camera_summary(hourly)

    left, right = st.columns(2)
    with left:
        totals = hourly[VEHICLE_TYPES].sum().reset_index()
        totals.columns = ["type", "total"]
        figure = px.pie(totals, names="type", values="total", hole=0.45, title="Share of all detected vehicles")
        st.plotly_chart(figure, width="stretch")
    with right:
        share_by_hour = hourly.groupby("hour")[VEHICLE_TYPES].sum()
        share_by_hour = share_by_hour.div(share_by_hour.sum(axis=1), axis=0).reset_index()
        share_long = share_by_hour.melt(id_vars="hour", var_name="type", value_name="share")
        figure = px.bar(share_long, x="hour", y="share", color="type",
                        title="Vehicle mix by hour (motorcycles take over at night?)")
        figure.update_yaxes(tickformat=".0%")
        st.plotly_chart(figure, width="stretch")

    sorted_share = per_camera.dropna(subset=["motorcycle_share"]).sort_values("motorcycle_share")
    figure = px.bar(sorted_share, x="camera_id", y="motorcycle_share", hover_name="camera_name",
                    title="Motorcycle share at each camera", labels={"motorcycle_share": "Motorcycle share"})
    figure.update_yaxes(tickformat=".0%")
    figure.update_xaxes(showticklabels=False)
    st.plotly_chart(figure, width="stretch")

    if osm is not None and "rail_station_km" in osm.columns:
        with_osm = pd.merge(per_camera, osm, on="camera_id", how="left")
        figure = px.scatter(with_osm, x="rail_station_km", y="motorcycle_share", hover_name="camera_name",
                            title="Motorcycle share vs distance to nearest BTS/MRT/rail station",
                            labels={"rail_station_km": "Distance to station (km)",
                                    "motorcycle_share": "Motorcycle share"})
        figure.update_yaxes(tickformat=".0%")
        st.plotly_chart(figure, width="stretch")

    if images is not None and images["traffic_light"].sum() > 0:
        st.subheader("Traffic lights")
        with_light = images[(images["red_light"] + images["green_light"]) > 0].copy()
        with_light["light_state"] = np.where(with_light["red_light"] > with_light["green_light"], "red", "green")
        cameras_with_lights = with_light["camera_id"].nunique()
        st.caption(f"{cameras_with_lights} cameras show a readable traffic light. Light colour is read with a simple HSV colour rule.")
        figure = px.box(with_light, x="light_state", y="vehicles", color="light_state", points=False,
                        color_discrete_map={"red": "#d62728", "green": "#2ca02c"},
                        title="Vehicles in view when the visible light is red vs green")
        st.plotly_chart(figure, width="stretch")

# ==================================================================
# 6. Weather & air
# ==================================================================
with tabs[5]:
    if "precipitation" not in hourly.columns:
        st.info("Weather data not found. Run step2.")
    else:
        st.markdown(
            "**Relative traffic** = traffic this hour ÷ normal traffic for the same camera, hour and weekday/weekend. "
            "1.0 = normal. This removes the time-of-day effect, because Bangkok rain mostly falls in the afternoon rush."
        )
        daytime = hourly[hourly["is_night"] == False]
        level_order = ["dry", "light", "moderate", "heavy"]

        left, right = st.columns(2)
        with left:
            figure = px.box(daytime, x="rain_level", y="occupancy_relative", points=False,
                            category_orders={"rain_level": level_order}, color="rain_level",
                            color_discrete_map=RAIN_COLOURS,
                            title="Road occupancy vs rain (daytime, relative to normal)")
            figure.add_hline(y=1, line_dash="dash")
            figure.update_yaxes(range=[0, 3])
            st.plotly_chart(figure, width="stretch")
        with right:
            figure = px.box(daytime, x="rain_level", y="vehicles_relative", points=False,
                            category_orders={"rain_level": level_order}, color="rain_level",
                            color_discrete_map=RAIN_COLOURS,
                            title="Vehicle count vs rain (daytime, relative to normal)")
            figure.add_hline(y=1, line_dash="dash")
            figure.update_yaxes(range=[0, 3])
            st.plotly_chart(figure, width="stretch")

        rain_summary = summary.get("rain_summary") or {}
        if "occupancy_relative" in rain_summary:
            column_1, column_2, column_3 = st.columns(3)
            column_1.metric("Occupancy change in rain", f"{rain_summary['occupancy_relative']['change_percent']:+.1f}%")
            column_2.metric("Vehicle count change in rain", f"{rain_summary['vehicles_relative']['change_percent']:+.1f}%")
            column_3.metric("Rainy daytime hours", rain_summary["occupancy_relative"]["rainy_hours"])

        if rain_by_camera is not None and len(rain_by_camera) > 0:
            rain_cameras = rain_by_camera.copy()
            rain_cameras["camera_name"] = rain_cameras["camera_id"].map(camera_names)
            rain_cameras = rain_cameras.sort_values("occupancy_change_percent")
            figure = px.bar(rain_cameras, x="camera_id", y="occupancy_change_percent", hover_name="camera_name",
                            color="occupancy_change_percent", color_continuous_scale="RdBu_r",
                            color_continuous_midpoint=0,
                            title="How much fuller each camera's road gets when it rains (%)")
            figure.update_xaxes(showticklabels=False)
            st.plotly_chart(figure, width="stretch")

        left, right = st.columns(2)
        with left:
            figure = px.box(hourly[hourly["is_night"] == False], x="rain_level", y="sharpness", points=False,
                            category_orders={"rain_level": level_order},
                            title="Image sharpness drops in rain (water on the lens)")
            st.plotly_chart(figure, width="stretch")
        with right:
            temperature_bins = hourly.copy()
            temperature_bins["temperature"] = temperature_bins["temperature_2m"].round()
            by_temperature = temperature_bins.groupby("temperature")["person"].mean().reset_index()
            figure = px.line(by_temperature, x="temperature", y="person", markers=True,
                             title="People visible vs temperature")
            st.plotly_chart(figure, width="stretch")

        st.subheader("Traffic and PM2.5")
        if lag_table is not None:
            lag_long = lag_table.melt(id_vars=["lag_hours", "pm25_source"],
                                      value_vars=["correlation", "correlation_without_daily_cycle"],
                                      var_name="method", value_name="r")
            figure = px.bar(lag_long, x="lag_hours", y="r", color="method", barmode="group",
                            title=f"Correlation of traffic now with PM2.5 later ({lag_table['pm25_source'].iloc[0]})",
                            labels={"lag_hours": "PM2.5 measured this many hours later", "r": "Correlation r"})
            st.plotly_chart(figure, width="stretch")
            st.caption("Raw correlation is confused by the daily cycle (both rise and fall every day). "
                       "The second bar removes the usual value for each hour of day first, so it shows whether "
                       "*unusually* heavy traffic is followed by *unusually* high PM2.5.")

        if city_hourly is not None:
            city = city_hourly[(city_hourly["timestamp_hour"].dt.date >= start_date)
                               & (city_hourly["timestamp_hour"].dt.date <= end_date)]
            figure = go.Figure()
            figure.add_trace(go.Scatter(x=city["timestamp_hour"], y=city["vehicles"], name="Vehicles per image"))
            figure.add_trace(go.Scatter(x=city["timestamp_hour"], y=city["pm25"], name="PM2.5 (µg/m³)", yaxis="y2"))
            figure.update_layout(title="City-wide traffic and PM2.5 over time",
                                 yaxis=dict(title="Vehicles per image"),
                                 yaxis2=dict(title="PM2.5", overlaying="y", side="right"),
                                 legend=dict(orientation="h"))
            st.plotly_chart(figure, width="stretch")

# ==================================================================
# 7. Places (OpenStreetMap)
# ==================================================================
with tabs[6]:
    if osm is None:
        st.info("OpenStreetMap features not found. Run step2.")
    else:
        per_camera = camera_summary(hourly)
        with_osm = pd.merge(per_camera, osm, on="camera_id", how="left")

        place_columns = [column for column in with_osm.columns if column.startswith("n_")]
        place_columns = place_columns + [column for column in ["road_rank", "road_lanes", "rail_station_km"]
                                         if column in with_osm.columns]
        correlation_rows = []
        for column in place_columns:
            correlation_rows.append({
                "feature": column,
                "with vehicles": with_osm[column].corr(with_osm["vehicles"]),
                "with motorcycle share": with_osm[column].corr(with_osm["motorcycle_share"]),
                "with people": with_osm[column].corr(with_osm["person"]),
            })
        correlations = pd.DataFrame(correlation_rows).set_index("feature")
        figure = px.imshow(correlations, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                           aspect="auto", title="What is around a camera vs what it sees (correlation across cameras)")
        st.plotly_chart(figure, width="stretch")

        left, right = st.columns(2)
        with left:
            if "road_type" in with_osm.columns:
                figure = px.box(with_osm, x="road_type", y="vehicles", points="all", hover_name="camera_name",
                                title="Vehicles per image by road type")
                st.plotly_chart(figure, width="stretch")
        with right:
            figure = px.scatter(with_osm, x="n_restaurant", y="person", hover_name="camera_name",
                                size="vehicles", title="Restaurants & cafes within 500 m vs people visible",
                                labels={"n_restaurant": "Restaurants/cafes within 500 m", "person": "People per image"})
            st.plotly_chart(figure, width="stretch")

# ==================================================================
# 8. Camera groups (KMeans)
# ==================================================================
with tabs[7]:
    st.markdown("Each camera becomes a 24-number vector (traffic at each hour ÷ its own average), so cameras "
                "are grouped by the **shape** of their day, not by how big the road is.")

    profile = hourly_all.pivot_table(index="camera_id", columns="hour", values="vehicles", aggfunc="mean")
    profile = profile.reindex(columns=range(24)).interpolate(axis=1, limit_direction="both").dropna()
    shape = profile.div(profile.mean(axis=1).replace(0, np.nan), axis=0).dropna()

    default_k = int(summary.get("best_k", 4))
    k = st.slider("Number of clusters (k)", 2, 8, default_k)
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(shape)
    live_clusters = pd.DataFrame({"camera_id": shape.index, "cluster": labels.astype(str)})

    # When k matches Step 3, use the readable names Step 3 gave each cluster
    label_names = {}
    if clusters_saved is not None and k == default_k:
        saved = pd.merge(live_clusters, clusters_saved[["camera_id", "cluster_name"]], on="camera_id", how="left")
        for cluster_label, group in saved.groupby("cluster"):
            label_names[cluster_label] = group["cluster_name"].mode().iloc[0]
    for cluster_label in live_clusters["cluster"].unique():
        if cluster_label not in label_names:
            label_names[cluster_label] = f"Cluster {cluster_label}"
    live_clusters["group"] = live_clusters["cluster"].map(label_names)

    left, right = st.columns([3, 2])
    with left:
        shape_long = shape.copy()
        shape_long["cluster"] = labels.astype(str)
        mean_shape = shape_long.groupby("cluster").mean().reset_index()
        mean_long = mean_shape.melt(id_vars="cluster", var_name="hour", value_name="relative_traffic")
        counts = live_clusters["cluster"].value_counts()
        mean_long["cluster"] = mean_long["cluster"].apply(lambda c: f"{label_names[c]} ({counts[c]} cameras)")
        figure = px.line(mean_long, x="hour", y="relative_traffic", color="cluster", markers=True,
                         color_discrete_sequence=px.colors.qualitative.Set1,
                         title="Average daily shape of each cluster (1.0 = camera's average)")
        figure.update_xaxes(dtick=2)
        st.plotly_chart(figure, width="stretch")
    with right:
        if cluster_scores is not None:
            figure = px.line(cluster_scores, x="k", y="silhouette", markers=True,
                             title="Choosing k: silhouette score (higher = clearer groups)")
            st.plotly_chart(figure, width="stretch")

    if cameras is not None:
        cluster_map = pd.merge(live_clusters, cameras[["camera_id", "lat", "lon"]], on="camera_id", how="left")
        cluster_map["camera_name"] = cluster_map["camera_id"].map(camera_names)
        figure = scatter_map(cluster_map.dropna(subset=["lat", "lon"]), lat="lat", lon="lon", color="group",
                             color_discrete_sequence=px.colors.qualitative.Set1,
                             hover_name="camera_name", title="Where each type of road is")
        figure.update_traces(marker={"size": 12})
        st.plotly_chart(figure, width="stretch")

# ==================================================================
# 9. Prediction
# ==================================================================
with tabs[8]:
    if model_results is None:
        st.info("Model results not found. Run step3.")
    else:
        split = summary.get("model_split", {})
        st.markdown(
            f"Target: average vehicles per image in a camera-hour. Trained on hours before "
            f"**{split.get('split_time', '?')}** ({split.get('train_rows', '?')} rows), tested on the hours after "
            f"({split.get('test_rows', '?')} rows). A time split avoids testing on hours the model has almost seen."
        )
        left, right = st.columns(2)
        with left:
            st.dataframe(model_results.style.format({"MAE": "{:.3f}", "RMSE": "{:.3f}", "R2": "{:.3f}"}),
                         hide_index=True, width="stretch")
            figure = px.bar(model_results, x="MAE", y="model", orientation="h", text_auto=".2f",
                            title="Mean absolute error on the test hours (lower is better)")
            figure.update_layout(yaxis_title="")
            st.plotly_chart(figure, width="stretch")
        with right:
            if importance is not None:
                figure = px.bar(importance.sort_values("importance").tail(15), x="importance", y="feature",
                                color="family", orientation="h", title="Random Forest feature importance (top 15)")
                st.plotly_chart(figure, width="stretch")
                family = importance.groupby("family")["importance"].sum().reset_index()
                figure = px.pie(family, names="family", values="importance", hole=0.45,
                                title="Importance by feature group")
                st.plotly_chart(figure, width="stretch")

        if predictions is not None:
            model_columns = [column for column in predictions.columns
                             if column not in ["camera_id", "timestamp_hour", "vehicles"]]
            chosen_model = st.selectbox("Model to inspect", model_columns,
                                        index=model_columns.index("Random Forest") if "Random Forest" in model_columns else 0)
            left, right = st.columns(2)
            with left:
                sample = predictions.sample(min(3000, len(predictions)), random_state=1)
                figure = px.scatter(sample, x="vehicles", y=chosen_model, opacity=0.3,
                                    title=f"Actual vs predicted ({chosen_model})",
                                    labels={"vehicles": "Actual", chosen_model: "Predicted"})
                max_value = float(sample["vehicles"].max())
                figure.add_shape(type="line", x0=0, y0=0, x1=max_value, y1=max_value, line=dict(dash="dash"))
                st.plotly_chart(figure, width="stretch")
            with right:
                camera_for_plot = st.selectbox("Camera", sorted(predictions["camera_id"].unique()),
                                               format_func=lambda c: f"{c} - {camera_names.get(c, '')}")
                one_camera = predictions[predictions["camera_id"] == camera_for_plot].sort_values("timestamp_hour")
                figure = go.Figure()
                figure.add_trace(go.Scatter(x=one_camera["timestamp_hour"], y=one_camera["vehicles"], name="Actual"))
                figure.add_trace(go.Scatter(x=one_camera["timestamp_hour"], y=one_camera[chosen_model],
                                            name=chosen_model, line=dict(dash="dot")))
                figure.update_layout(title="Test period: actual vs predicted", legend=dict(orientation="h"))
                st.plotly_chart(figure, width="stretch")

# ==================================================================
# 10. Anomalies
# ==================================================================
with tabs[9]:
    if anomalies_all is None or len(anomalies_all) == 0:
        st.info("No anomalies found.")
    else:
        st.markdown("Camera-hours whose road occupancy was far from normal for that camera, hour and weekday/weekend "
                    "(robust z-score ≥ 4, using the median and MAD so outliers do not hide themselves).")
        anomalies = anomalies_all[(anomalies_all["timestamp_hour"].dt.date >= start_date)
                                  & (anomalies_all["timestamp_hour"].dt.date <= end_date)]
        if len(selected_cameras) > 0:
            anomalies = anomalies[anomalies["camera_id"].isin(selected_cameras)]
        hide_holidays = st.checkbox("Hide public holidays (they are expected to be quiet)", value=True)
        if hide_holidays and "is_holiday" in anomalies.columns:
            anomalies = anomalies[anomalies["is_holiday"] == False]

        column_1, column_2 = st.columns(2)
        column_1.metric("Much busier than normal", int((anomalies["robust_z"] > 0).sum()))
        column_2.metric("Much quieter than normal", int((anomalies["robust_z"] < 0).sum()))

        figure = px.scatter(anomalies, x="timestamp_hour", y="camera_id", color="robust_z",
                            color_continuous_scale="RdBu_r", color_continuous_midpoint=0,
                            hover_name="camera_name" if "camera_name" in anomalies.columns else None,
                            hover_data=["occupancy", "expected_occupancy", "precipitation"]
                            if "precipitation" in anomalies.columns else None,
                            title="When and where unusual traffic happened")
        figure.update_layout(height=600)
        st.plotly_chart(figure, width="stretch")
        st.dataframe(anomalies.head(100), hide_index=True, width="stretch")

# ==================================================================
# 11. Camera explorer
# ==================================================================
def find_image_file(row):
    """The path saved in Step 1, or the same file inside this project's cctv_images folder."""
    if os.path.exists(row["file_path"]):
        return row["file_path"]
    local_path = os.path.join(config.DATASET_DIR, str(row["camera_id"]), row["file_name"])
    if os.path.exists(local_path):
        return local_path
    return None


BOXES_BY_CAMERA_DIR = os.path.join(COMPARE_DIR, "boxes_by_camera")
BOX_FOLDERS = {"YOLOv8s": "yolo", "RF-DETR 2XLarge": "rfdetr"}
BOX_CLASS_COLOURS = {"car": "#4fc3f7", "motorcycle": "#ffb300", "bus": "#ab47bc", "truck": "#ef5350",
                     "bicycle": "#9ccc65", "person": "#ffffff", "traffic_light": "#26a69a"}


@st.cache_data(show_spinner=False, max_entries=20)
def camera_boxes(detector_name, camera_id):
    """Every box one detector found in one camera's pictures (compare_detectors.py --box-index)."""
    folder = os.path.join(BOXES_BY_CAMERA_DIR, BOX_FOLDERS[detector_name], f"camera_id={camera_id}")
    if not os.path.isdir(folder):
        return None
    return pd.read_parquet(folder)


def draw_saved_boxes(image_file, image_boxes, scale=2):
    """Draw saved boxes on a picture (enlarged 2x so the labels are readable)."""
    from PIL import Image, ImageDraw
    picture = Image.open(image_file).convert("RGB")
    picture = picture.resize((picture.width * scale, picture.height * scale), Image.BILINEAR)
    draw = ImageDraw.Draw(picture)
    for box in image_boxes.itertuples():
        colour = BOX_CLASS_COLOURS.get(box.class_name, "#ffffff")
        corners = [box.x0 * scale, box.y0 * scale, box.x1 * scale, box.y1 * scale]
        draw.rectangle(corners, outline=colour, width=2)
        draw.text((corners[0] + 3, corners[1] + 2), f"{box.class_name} {box.score:.2f}", fill=colour)
    return picture


@st.cache_resource(show_spinner=False)
def load_yolo_model():
    from ultralytics import YOLO
    return YOLO(os.path.join(config.PROJECT_DIR, config.YOLO_MODEL))


@st.cache_data(show_spinner=False, max_entries=300)
def image_with_yolo_boxes(image_path, confidence=config.YOLO_CONFIDENCE):
    """Run the same YOLO model as Step 1 on one image and draw its boxes."""
    from PIL import Image
    model = load_yolo_model()
    picture = Image.open(image_path).convert("RGB")   # PIL handles the Thai file names on Windows
    result = model.predict(source=picture, imgsz=config.YOLO_IMAGE_SIZE, conf=confidence,
                           classes=list(config.YOLO_CLASSES.keys()), device=config.pick_yolo_device(),
                           verbose=False)[0]
    return result.plot()[:, :, ::-1]   # YOLO draws in BGR, Streamlit wants RGB


with tabs[10]:
    camera_id = st.selectbox("Choose a camera", all_camera_ids,
                             format_func=lambda c: f"{c} - {camera_names.get(c, '')}", key="explorer_camera")
    one = hourly_all[hourly_all["camera_id"] == camera_id]
    one = one[(one["timestamp_hour"].dt.date >= start_date) & (one["timestamp_hour"].dt.date <= end_date)]

    left, right = st.columns([2, 3])
    with left:
        sample_shown = False
        if not is_original_counts and images_all is not None:
            # A daytime picture from the middle of the week with the chosen detector's boxes
            saved = camera_boxes(detector, camera_id)
            daytime = images_all[(images_all["camera_id"] == camera_id) & (images_all["is_dark"] == False)]
            if saved is not None and len(daytime) > 0:
                sample_row = daytime.sort_values("timestamp").iloc[len(daytime) // 2]
                sample_file = find_image_file(sample_row)
                if sample_file is not None:
                    sample_boxes = saved[(saved["file_name"] == sample_row["file_name"])
                                         & (saved["score"] >= round(detector_threshold, 2))]
                    st.image(draw_saved_boxes(sample_file, sample_boxes), width="stretch",
                             caption=f"Sample picture with {detector} detections "
                                     f"(≥ {detector_threshold:.2f}) · {sample_row['timestamp']:%a %d %b %H:%M}")
                    sample_shown = True
        if not sample_shown:
            sample_path = os.path.join(DATA_DIR, "samples", f"{camera_id}.jpg")
            if os.path.exists(sample_path):
                st.image(sample_path, caption="Sample image with YOLO detections", width="stretch")
            else:
                st.info("No sample image saved for this camera.")
        city_average = hourly_all[main_metric].mean()
        camera_average = one[main_metric].mean()
        st.metric(METRIC_LABELS[main_metric], f"{camera_average:.2f}",
                  delta=f"{(camera_average / city_average - 1) * 100:+.0f}% vs all cameras")
        if "cluster_name" in one.columns and len(one) > 0:
            st.write("Group:", one["cluster_name"].iloc[0])
        if location_types is not None:
            camera_location = location_types[location_types["camera_id"] == camera_id]
            if len(camera_location) > 0:
                st.write("Location:", f"**{camera_location['location_type'].iloc[0]}**",
                         f"({camera_location['reason'].iloc[0]})")
        if osm is not None:
            camera_osm = osm[osm["camera_id"] == camera_id]
            if len(camera_osm) > 0:
                # One row per feature; values are a mix of text and numbers, so show them as text
                osm_rows = []
                for column in camera_osm.columns:
                    if column == "camera_id":
                        continue
                    osm_rows.append({"what is around": column, "value": str(camera_osm[column].iloc[0])})
                if camera_signals is not None:
                    camera_light = camera_signals[camera_signals["camera_id"] == camera_id]
                    if len(camera_light) > 0:
                        osm_rows.append({"what is around": "nearest mapped traffic light (m)",
                                         "value": f"{camera_light['nearest_signal_m'].iloc[0]:.0f}"})
                        osm_rows.append({"what is around": "traffic lights within 100 m",
                                         "value": str(camera_light['signals_within_100m'].iloc[0])})
                st.dataframe(pd.DataFrame(osm_rows), hide_index=True, width="stretch")
    with right:
        camera_profile = one.groupby("hour")[main_metric].mean().reset_index()
        camera_profile["series"] = "This camera"
        city_profile = hourly.groupby("hour")[main_metric].mean().reset_index()
        city_profile["series"] = "All selected cameras"
        both = pd.concat([camera_profile, city_profile])
        figure = px.line(both, x="hour", y=main_metric, color="series", markers=True,
                         title="Daily profile vs city", labels={main_metric: METRIC_LABELS[main_metric]})
        st.plotly_chart(figure, width="stretch")

        figure = go.Figure()
        figure.add_trace(go.Scatter(x=one["timestamp_hour"], y=one[main_metric], name=METRIC_LABELS[main_metric]))
        if "precipitation" in one.columns:
            figure.add_trace(go.Bar(x=one["timestamp_hour"], y=one["precipitation"], name="Rain (mm)",
                                    yaxis="y2", opacity=0.4, marker_color="#1f77b4"))
        figure.update_layout(title="Timeline with rain", legend=dict(orientation="h"),
                             yaxis2=dict(title="Rain (mm)", overlaying="y", side="right"))
        st.plotly_chart(figure, width="stretch")

    # --------------------------------------------------------------
    # Pictures at a chosen time: pick a day, slide through the hours
    # --------------------------------------------------------------
    st.divider()
    st.subheader("Camera pictures at a chosen time")
    camera_images = None
    if images_all is not None:
        camera_images = images_all[images_all["camera_id"] == camera_id]
        camera_images = camera_images[(camera_images["timestamp"].dt.date >= start_date)
                                      & (camera_images["timestamp"].dt.date <= end_date)]

    if camera_images is None or len(camera_images) == 0:
        st.info("No usable images for this camera in the selected dates.")
    else:
        day_options = sorted(camera_images["timestamp"].dt.date.unique())
        pick_day, pick_hour, pick_boxes = st.columns([2, 4, 3])
        with pick_day:
            chosen_day = st.selectbox("Day", day_options, format_func=lambda d: d.strftime("%a %d %b"),
                                      key=f"picture_day_{camera_id}")
        day_images = camera_images[camera_images["timestamp"].dt.date == chosen_day]
        hours_available = sorted(int(h) for h in day_images["timestamp"].dt.hour.unique())
        with pick_hour:
            if len(hours_available) > 1:
                # Start at the evening rush hour if this day has it
                default_hour = min(hours_available, key=lambda h: abs(h - 17))
                chosen_hour = st.select_slider(
                    "Hour", options=hours_available, value=default_hour,
                    format_func=lambda h: f"{h:02d}:00",
                    key=f"picture_hour_{camera_id}_{chosen_day}",
                )
            else:
                chosen_hour = hours_available[0]
                st.write(f"Only one hour with images on this day: {chosen_hour:02d}:00")
        with pick_boxes:
            show_boxes = st.toggle(f"Draw {detector} boxes", value=True, key="picture_boxes",
                                   help=f"The boxes {detector} found, at the sidebar's confidence threshold "
                                        f"({detector_threshold:.2f}). Change the detector in the sidebar.")
        saved_boxes = camera_boxes(detector, camera_id) if show_boxes else None

        hour_images = day_images[day_images["timestamp"].dt.hour == chosen_hour].sort_values("timestamp")

        # How busy was this hour compared with the same hour on the other days?
        usual = camera_images[camera_images["timestamp"].dt.hour == chosen_hour]["vehicles"].mean()
        this_hour = hour_images["vehicles"].mean()
        delta = None
        if usual > 0:
            delta = f"{(this_hour / usual - 1) * 100:+.0f}% vs this camera's usual {chosen_hour:02d}:00"
        st.metric(f"Vehicles per image, {chosen_day:%a %d %b} {chosen_hour:02d}:00-{chosen_hour:02d}:59",
                  f"{this_hour:.1f}", delta=delta)

        pictures_per_row = 3
        rows = [hour_images.iloc[i:i + pictures_per_row] for i in range(0, len(hour_images), pictures_per_row)]
        boxes_failed = False
        for row_images in rows:
            picture_columns = st.columns(pictures_per_row)
            for column, (_, image_row) in zip(picture_columns, row_images.iterrows()):
                image_file = find_image_file(image_row)
                caption = (f"{image_row['timestamp']:%H:%M} · {detector}: {int(image_row['vehicles'])} vehicles "
                           f"({int(image_row['car'])} cars, {int(image_row['motorcycle'])} motorcycles, "
                           f"{int(image_row['bus'])} buses, {int(image_row['truck'])} trucks)")
                with column:
                    if image_file is None:
                        st.warning(f"{image_row['timestamp']:%H:%M}: image file not found")
                        continue
                    picture = image_file
                    if show_boxes and saved_boxes is not None:
                        # Same rule as the counts: score >= threshold (rounded like the slider steps)
                        these_boxes = saved_boxes[(saved_boxes["file_name"] == image_row["file_name"])
                                                  & (saved_boxes["score"] >= round(detector_threshold, 2))]
                        picture = draw_saved_boxes(image_file, these_boxes)
                    elif show_boxes and detector == "YOLOv8s" and not boxes_failed:
                        # No saved boxes yet: run YOLO live instead
                        try:
                            with st.spinner("Running YOLO..."):
                                picture = image_with_yolo_boxes(image_file, detector_threshold)
                        except Exception as error:
                            boxes_failed = True
                            st.caption(f"Could not draw YOLO boxes ({error}); showing the plain image.")
                    elif show_boxes and not boxes_failed:
                        boxes_failed = True
                        st.caption(f"No saved {detector} boxes for this camera; showing the plain image.")
                    st.image(picture, caption=caption, width="stretch")


# ==================================================================
# 12. Intersections vs normal roads
# ==================================================================
@st.cache_data(show_spinner=False)
def long_crowded_spells_per_camera(images_table):
    """
    Jam rule from the analysis: a snapshot is 'crowded' when its occupancy is in that
    camera's top 10%; 3+ crowded snapshots in a row (30+ minutes) count as one jam spell.
    A single crowded snapshot is more likely a red-light queue.
    """
    table = images_table.sort_values(["camera_id", "timestamp"]).reset_index(drop=True)
    top_10_percent = table.groupby("camera_id")["occupancy"].transform(lambda s: s.quantile(0.9))
    crowded = table["occupancy"] >= top_10_percent
    gap_minutes = table.groupby("camera_id")["timestamp"].diff().dt.total_seconds() / 60
    new_spell = (crowded != crowded.groupby(table["camera_id"]).shift()) | (gap_minutes > 15) | gap_minutes.isna()
    spell_id = new_spell.cumsum()
    spells = table[crowded].assign(spell_id=spell_id[crowded]).groupby("spell_id").agg(
        camera_id=("camera_id", "first"), snapshots=("timestamp", "size"))
    long_spells = spells[spells["snapshots"] >= 3].groupby("camera_id").size()
    return long_spells.reindex(table["camera_id"].unique(), fill_value=0)


@st.cache_data(show_spinner=False)
def crowded_spells_per_camera(images_table):
    """Per camera: all crowded spells, single-picture ones (likely a red-light queue) and 30+ minute ones (jams)."""
    table = images_table.sort_values(["camera_id", "timestamp"]).reset_index(drop=True)
    top_10_percent = table.groupby("camera_id")["occupancy"].transform(lambda s: s.quantile(0.9))
    crowded = table["occupancy"] >= top_10_percent
    gap_minutes = table.groupby("camera_id")["timestamp"].diff().dt.total_seconds() / 60
    new_spell = (crowded != crowded.groupby(table["camera_id"]).shift()) | (gap_minutes > 15) | gap_minutes.isna()
    spell_id = new_spell.cumsum()
    spells = table[crowded].assign(spell_id=spell_id[crowded]).groupby("spell_id").agg(
        camera_id=("camera_id", "first"), snapshots=("timestamp", "size"))
    per_camera = spells.groupby("camera_id")["snapshots"].agg(
        spells="size", short=lambda v: int((v == 1).sum()), long=lambda v: int((v >= 3).sum()))
    per_camera["long_share"] = per_camera["long"] / per_camera["spells"]
    return per_camera.reset_index()


with tabs[11]:
    st.subheader("Cameras at intersections vs on normal roads")
    if "location_type" not in hourly.columns:
        st.info("Run `python camera_location_type.py` to split the cameras into intersections and normal roads.")
    else:
        st.caption(
            "**Intersection**: the camera name says แยก / ทางแยก / จุดตัด / วงเวียน / Intersection "
            "(plus 3 cameras checked by hand). **Normal road**: footbridges, in front of buildings, along a road "
            "or at a side-street entrance. Made by `camera_location_type.py`; the sidebar filters apply."
        )
        type_order = [t for t in ["Intersection", "Normal road"] if t in hourly["location_type"].unique()]
        type_colours = {"Intersection": "#d62728", "Normal road": "#1f77b4", "Unknown": "#999999"}

        per_type = hourly.groupby("location_type").agg(
            cameras=("camera_id", "nunique"), vehicles=("vehicles", "mean"), occupancy=("occupancy", "mean"),
            person=("person", "mean"), motorcycle=("motorcycle", "mean"),
        )
        metric_columns = st.columns(max(len(type_order), 1))
        for column, location_type in zip(metric_columns, type_order):
            row = per_type.loc[location_type]
            with column:
                st.markdown(f"#### {location_type} · {int(row['cameras'])} cameras")
                a, b, c = st.columns(3)
                a.metric("Vehicles / image", f"{row['vehicles']:.1f}")
                b.metric("Road occupancy", f"{row['occupancy']:.1%}")
                c.metric("People / image", f"{row['person']:.2f}")

        left, right = st.columns(2)
        with left:
            profile = hourly.groupby(["location_type", "hour"])[main_metric].mean().reset_index()
            figure = px.line(profile, x="hour", y=main_metric, color="location_type", markers=True,
                             color_discrete_map=type_colours, category_orders={"location_type": type_order},
                             title="Daily profile", labels={main_metric: METRIC_LABELS[main_metric], "location_type": ""})
            st.plotly_chart(figure, width="stretch")

            day_kind = hourly.assign(day=np.where(hourly["is_weekend"], "Weekend", "Weekday"))
            by_day = day_kind.groupby(["location_type", "day"])[main_metric].mean().reset_index()
            figure = px.bar(by_day, x="day", y=main_metric, color="location_type", barmode="group",
                            color_discrete_map=type_colours, category_orders={"location_type": type_order},
                            title="Weekday vs weekend", labels={main_metric: METRIC_LABELS[main_metric], "location_type": "", "day": ""})
            st.plotly_chart(figure, width="stretch")
        with right:
            mix = hourly.groupby("location_type")[VEHICLE_TYPES].mean()
            mix = mix.div(mix.sum(axis=1), axis=0).reset_index().melt(
                id_vars="location_type", var_name="vehicle type", value_name="share")
            figure = px.bar(mix, x="location_type", y="share", color="vehicle type", title="Vehicle mix",
                            category_orders={"location_type": type_order}, labels={"location_type": ""})
            figure.update_yaxes(tickformat=".0%")
            st.plotly_chart(figure, width="stretch")

            if images_all is not None:
                spells = long_crowded_spells_per_camera(images_all[["camera_id", "timestamp", "occupancy"]])
                spells = spells.rename("jam_spells").reset_index().rename(columns={"index": "camera_id"})
                spells = spells[spells["camera_id"].isin(hourly["camera_id"].unique())]
                spells["location_type"] = spells["camera_id"].map(location_by_camera).fillna("Unknown")
                spells["camera"] = spells["camera_id"] + " - " + spells["camera_id"].map(camera_names).fillna("")
                figure = px.box(spells, x="location_type", y="jam_spells", points="all", color="location_type",
                                color_discrete_map=type_colours, category_orders={"location_type": type_order},
                                hover_name="camera",
                                title="Jams per camera over the week (crowded for 30+ minutes)",
                                labels={"jam_spells": "Jam spells", "location_type": ""})
                figure.update_layout(showlegend=False)
                st.plotly_chart(figure, width="stretch")
                average_spells = spells.groupby("location_type")["jam_spells"].mean()
                st.caption("Average jam spells per camera: " + ", ".join(
                    f"{name} {value:.1f}" for name, value in average_spells.reindex(type_order).items()))

        per_camera = camera_summary(hourly)
        per_camera["location_type"] = per_camera["camera_id"].map(location_by_camera).fillna("Unknown")
        per_camera = per_camera.dropna(subset=["lat", "lon"])
        figure = scatter_map(per_camera, lat="lat", lon="lon", color="location_type", size="vehicles",
                             hover_name="camera_name", hover_data={"camera_id": True, "vehicles": ":.1f"},
                             color_discrete_map=type_colours, title="Where they are (size = vehicles per image)")
        st.plotly_chart(figure, width="stretch")

        # ---------------- Traffic lights: queues or jams? ----------------
        if camera_signals is not None and images_all is not None:
            from scipy import stats as scipy_stats

            st.divider()
            st.subheader("Traffic lights: queues or jams?")
            st.caption(
                "A red light makes a queue that clears within minutes; a jam stays. Pictures are 10 minutes apart, so "
                "a crowded spell of one picture is probably a queue and one of 3+ pictures (30+ minutes) a jam "
                "(crowded = this camera's top 10% road occupancy). Traffic lights come from OpenStreetMap (Step 2.6), "
                f"which is incomplete in Bangkok: {int(camera_signals['has_signal_nearby'].sum())} of 100 cameras have "
                "a mapped light within 100 m, so 'no light mapped' does not prove there is no light."
            )
            spells_table = crowded_spells_per_camera(images_all[["camera_id", "timestamp", "occupancy"]])
            spells_table = spells_table.merge(camera_signals, on="camera_id", how="left")
            spells_table["location_type"] = spells_table["camera_id"].map(location_by_camera).fillna("Unknown")
            spells_table = spells_table[spells_table["camera_id"].isin(hourly["camera_id"].unique())]
            spells_table["group"] = np.where(
                spells_table["location_type"] != "Intersection", "Normal road",
                np.where(spells_table["has_signal_nearby"] == True, "Intersection, light mapped",
                         "Intersection, no light mapped"))
            group_order = ["Intersection, light mapped", "Intersection, no light mapped", "Normal road"]

            left, right = st.columns(2)
            with left:
                by_group = spells_table.groupby("group").agg(
                    cameras=("camera_id", "size"), long_share=("long_share", "mean"), short=("short", "mean")
                ).reindex(group_order).dropna(how="all").reset_index()
                figure = px.bar(by_group, x="group", y="long_share", text="cameras",
                                title="Share of crowded spells that last 30+ minutes",
                                labels={"long_share": "Share of crowded spells", "group": ""},
                                color="group", color_discrete_sequence=["#26a69a", "#d62728", "#1f77b4"])
                figure.update_traces(texttemplate="%{text} cameras", textposition="outside")
                figure.update_yaxes(tickformat=".0%")
                figure.update_layout(showlegend=False)
                st.plotly_chart(figure, width="stretch")

                tests = []
                with_light = spells_table[spells_table["has_signal_nearby"] == True]["long_share"].dropna()
                without_light = spells_table[spells_table["has_signal_nearby"] != True]["long_share"].dropna()
                junctions = spells_table[spells_table["location_type"] == "Intersection"]
                junction_light = junctions[junctions["has_signal_nearby"] == True]["long_share"].dropna()
                junction_none = junctions[junctions["has_signal_nearby"] != True]["long_share"].dropna()
                for name, a, b in [("All cameras: light mapped vs not", with_light, without_light),
                                   ("Intersections only: light mapped vs not", junction_light, junction_none)]:
                    if len(a) >= 3 and len(b) >= 3:
                        p_value = scipy_stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
                        tests.append(f"{name}: {a.mean():.1%} vs {b.mean():.1%} of spells last 30+ min "
                                     f"(Mann-Whitney p = {p_value:.3f}{', significant' if p_value < 0.05 else ', not significant'})")
                for line in tests:
                    st.markdown(f"- {line}")
            with right:
                if traffic_signals is not None:
                    lights = traffic_signals.assign(kind="Traffic light (OpenStreetMap)", size=1.0, label="traffic light")
                    camera_points = cameras.copy() if cameras is not None else None
                    if camera_points is not None:
                        camera_points["camera_id"] = camera_points["camera_id"].astype(str)
                        camera_points = camera_points.merge(camera_signals, on="camera_id", how="left")
                        camera_points["kind"] = np.where(camera_points["has_signal_nearby"] == True,
                                                         "Camera with a light within 100 m", "Camera, no light mapped")
                        camera_points["size"] = 6.0
                        camera_points["label"] = camera_points["camera_id"] + " - " + \
                            camera_points["camera_id"].map(camera_names).fillna("")
                        points = pd.concat([lights[["lat", "lon", "kind", "size", "label"]],
                                            camera_points[["lat", "lon", "kind", "size", "label"]]], ignore_index=True)
                        figure = scatter_map(points.dropna(subset=["lat", "lon"]), lat="lat", lon="lon", color="kind",
                                             size="size", size_max=9, hover_name="label",
                                             color_discrete_map={"Traffic light (OpenStreetMap)": "#9e9e9e",
                                                                 "Camera with a light within 100 m": "#26a69a",
                                                                 "Camera, no light mapped": "#d62728"},
                                             title=f"{len(traffic_signals)} mapped traffic lights and the 100 cameras")
                        st.plotly_chart(figure, width="stretch")

        with st.expander("Which camera is which, and why"):
            table = location_types.copy()
            table["camera_name"] = table["camera_id"].map(camera_names)
            st.dataframe(table[["camera_id", "camera_name", "location_type", "reason", "osm_main_road_names"]],
                         hide_index=True, width="stretch")


# ==================================================================
# 13. YOLO vs RF-DETR (made by compare_detectors.py)
# ==================================================================
DETECTOR_NAMES = ["YOLOv8s", "RF-DETR 2XLarge"]
DETECTOR_COLOURS = {"YOLOv8s": "#1f77b4", "RF-DETR 2XLarge": "#d62728"}
CLASS_COLOURS = {"car": "#4fc3f7", "motorcycle": "#ffb300", "bus": "#ab47bc", "truck": "#ef5350",
                 "bicycle": "#9ccc65", "person": "#ffffff", "traffic_light": "#26a69a"}
COMPARE_CLASSES = ["car", "motorcycle", "bus", "truck", "bicycle", "person", "traffic_light"]


@st.cache_data(show_spinner=False)
def load_detector_comparison(file_stamp):
    sample = pd.read_csv(os.path.join(COMPARE_DIR, "sample_images.csv"), dtype={"camera_id": str},
                         parse_dates=["timestamp"])
    boxes = pd.read_csv(os.path.join(COMPARE_DIR, "boxes.csv"))
    done = pd.read_csv(os.path.join(COMPARE_DIR, "images_done.csv"))
    speed = None
    speed_path = os.path.join(COMPARE_DIR, "speed_benchmark.csv")
    if os.path.exists(speed_path):
        speed = pd.read_csv(speed_path)
    return sample, boxes, done, speed


def box_iou(a, b):
    """IoU between every box in a (N x 4) and every box in b (M x 4)."""
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


@st.cache_data(show_spinner=False)
def box_agreement(kept_boxes, iou_min=0.5):
    """Per class: boxes both models found (same class, IoU >= 0.5), found only by YOLO, only by RF-DETR."""
    rows = []
    for (file_name, class_name), group in kept_boxes.groupby(["file_name", "class_name"]):
        a = group[group["model"] == "YOLOv8s"][["x0", "y0", "x1", "y1"]].to_numpy(float)
        b = group[group["model"] == "RF-DETR 2XLarge"][["x0", "y0", "x1", "y1"]].to_numpy(float)
        both = 0
        if len(a) > 0 and len(b) > 0:
            iou = box_iou(a, b)
            pairs = sorted(((iou[i, j], i, j) for i, j in zip(*np.where(iou >= iou_min))), reverse=True)
            used_a, used_b = set(), set()
            for _, i, j in pairs:
                if i not in used_a and j not in used_b:
                    used_a.add(i)
                    used_b.add(j)
                    both += 1
        rows.append({"class_name": class_name, "both": both, "only YOLOv8s": len(a) - both,
                     "only RF-DETR 2XLarge": len(b) - both})
    if not rows:
        return pd.DataFrame(columns=["class_name", "both", "only YOLOv8s", "only RF-DETR 2XLarge"])
    return pd.DataFrame(rows).groupby("class_name").sum().reset_index()


def draw_detections(image_file, image_boxes, scale=2):
    return draw_saved_boxes(image_file, image_boxes, scale)


def headline_insights(table):
    """The dashboard's main findings, recomputed from one detector's counts."""
    by_hour = table.groupby("hour")["vehicles"].mean()
    by_day_kind = table.groupby("is_weekend")["vehicles"].mean()
    by_place = table.groupby("location_type")["vehicles"].mean()
    totals = table[VEHICLE_TYPES].sum()
    result = {
        "Vehicles per picture": f"{table['vehicles'].mean():.2f}",
        "Road occupancy": f"{table['occupancy'].mean():.1%}",
        "Busiest hour": f"{int(by_hour.idxmax()):02d}:00",
        "Quietest hour": f"{int(by_hour.idxmin()):02d}:00",
        "Weekend vs weekday": (f"{by_day_kind[True] / by_day_kind[False] - 1:+.0%}"
                               if True in by_day_kind.index and False in by_day_kind.index else "–"),
        "Car share of vehicles": f"{totals['car'] / totals.sum():.0%}",
        "Motorcycle share of vehicles": f"{totals['motorcycle'] / totals.sum():.0%}",
        "Bus + truck share of vehicles": f"{(totals['bus'] + totals['truck']) / totals.sum():.0%}",
        "People per picture": f"{table['person'].mean():.2f}",
        "Intersection ÷ normal road (vehicles)": (f"{by_place['Intersection'] / by_place['Normal road']:.2f}×"
                                                   if {"Intersection", "Normal road"} <= set(by_place.index) else "–"),
    }
    return result


with tabs[12]:
    st.subheader("YOLOv8s vs RF-DETR 2XLarge on the same pictures")
    needed = [os.path.join(COMPARE_DIR, name) for name in ["sample_images.csv", "boxes.csv", "images_done.csv"]]
    if not all(os.path.exists(p) for p in needed):
        st.info("Run `python compare_detectors.py` to detect objects in the comparison sample with both models.")
    else:
        stamp = tuple(os.path.getmtime(p) for p in needed if os.path.exists(p))
        sample, all_boxes, done, speed = load_detector_comparison(stamp)
        done_by_model = done.groupby("model")["file_name"].apply(set)
        both_done = set.intersection(*[done_by_model.get(m, set()) for m in DETECTOR_NAMES])

        st.caption(
            f"Sample: the picture closest to half past each hour, for every camera, on Wed 26 Aug and Sun 30 Aug "
            f"({len(sample):,} pictures). Both models are pretrained on COCO, so the same 7 object types are compared. "
            f"RF-DETR 2XLarge is Roboflow's Platform-Model-License model. "
            f"Done so far: YOLOv8s {len(done_by_model.get('YOLOv8s', set())):,}, "
            f"RF-DETR 2XLarge {len(done_by_model.get('RF-DETR 2XLarge', set())):,} pictures; "
            f"compared below: **{len(both_done):,}** pictures that both models have processed."
        )

        threshold_left, threshold_right = st.columns(2)
        yolo_threshold = threshold_left.slider("YOLOv8s confidence threshold", 0.10, 0.90, 0.25, 0.05,
                                               help="0.25 is what Step 1 used for the whole dashboard.")
        rfdetr_threshold = threshold_right.slider("RF-DETR 2XLarge confidence threshold", 0.10, 0.90, 0.50, 0.05,
                                                  help="0.5 is RF-DETR's usual default.")

        # ---------------- The whole week: every usable picture ----------------
        yolo_stamp, rfdetr_stamp = count_file_stamp("YOLOv8s"), count_file_stamp("RF-DETR 2XLarge")
        if images is not None and yolo_stamp is not None and rfdetr_stamp is not None:
            st.markdown("#### The whole week: all pictures")
            picture_info = images[["file_name", "camera_id", "timestamp", "hour", "is_weekend", "location_type"]]
            yolo_week = picture_info.merge(per_picture_counts("YOLOv8s", yolo_threshold, yolo_stamp),
                                           on="file_name").assign(model="YOLOv8s")
            rf_week = picture_info.merge(per_picture_counts("RF-DETR 2XLarge", rfdetr_threshold, rfdetr_stamp),
                                         on="file_name").assign(model="RF-DETR 2XLarge")
            st.caption(
                f"Both detectors ran on all {len(images_all):,} usable pictures ({len(yolo_week):,} match the sidebar "
                f"filters), each using the threshold slider above. This section ignores the sidebar's detector choice. "
                f"RF-DETR ran on the RX 9070 XT, mostly in float16 (checked against float32: same counts in 90 of 96 "
                f"pictures, at most 1 object different)."
            )
            if len(yolo_week) > 0 and len(rf_week) > 0:
                both_week = pd.concat([yolo_week, rf_week], ignore_index=True)

                insight_rows = pd.DataFrame({
                    f"YOLOv8s (≥ {yolo_threshold:.2f})": headline_insights(yolo_week),
                    f"RF-DETR 2XLarge (≥ {rfdetr_threshold:.2f})": headline_insights(rf_week),
                })
                insight_rows.index.name = "Finding"
                st.markdown("**Do the dashboard's findings change with a different detector?**")
                st.dataframe(insight_rows.reset_index(), hide_index=True, width="stretch")

                left, right = st.columns(2)
                with left:
                    profile = both_week.groupby(["model", "hour"])["vehicles"].mean().reset_index()
                    figure = px.line(profile, x="hour", y="vehicles", color="model", markers=True,
                                     color_discrete_map=DETECTOR_COLOURS, title="Daily profile (all pictures)",
                                     labels={"vehicles": "Vehicles per picture"})
                    st.plotly_chart(figure, width="stretch")

                    mix = both_week.groupby("model")[VEHICLE_TYPES].sum()
                    mix = mix.div(mix.sum(axis=1), axis=0).reset_index().melt(
                        id_vars="model", var_name="vehicle type", value_name="share")
                    figure = px.bar(mix, x="model", y="share", color="vehicle type", title="Vehicle mix",
                                    category_orders={"model": DETECTOR_NAMES}, labels={"model": ""})
                    figure.update_yaxes(tickformat=".0%")
                    st.plotly_chart(figure, width="stretch")
                with right:
                    timeline = both_week.assign(hour_start=both_week["timestamp"].dt.floor("h")).groupby(
                        ["model", "hour_start"])["vehicles"].mean().reset_index()
                    figure = px.line(timeline, x="hour_start", y="vehicles", color="model",
                                     color_discrete_map=DETECTOR_COLOURS, title="Across the week (all cameras)",
                                     labels={"vehicles": "Vehicles per picture", "hour_start": ""})
                    st.plotly_chart(figure, width="stretch")

                    per_camera_models = both_week.groupby(["camera_id", "model"])["vehicles"].mean().unstack()
                    per_camera_models = per_camera_models.reset_index()
                    per_camera_models["location_type"] = per_camera_models["camera_id"].map(location_by_camera).fillna("Unknown")
                    per_camera_models["camera"] = (per_camera_models["camera_id"] + " - "
                                                   + per_camera_models["camera_id"].map(camera_names).fillna(""))
                    rank_agreement = per_camera_models["YOLOv8s"].corr(per_camera_models["RF-DETR 2XLarge"],
                                                                       method="spearman")
                    figure = px.scatter(per_camera_models, x="YOLOv8s", y="RF-DETR 2XLarge", color="location_type",
                                        hover_name="camera",
                                        title=f"Each camera's average (rank agreement {rank_agreement:.2f})",
                                        labels={"YOLOv8s": "YOLOv8s vehicles per picture",
                                                "RF-DETR 2XLarge": "RF-DETR vehicles per picture"})
                    top = per_camera_models[["YOLOv8s", "RF-DETR 2XLarge"]].max().max()
                    figure.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", name="same count",
                                                line=dict(dash="dash", color="grey")))
                    st.plotly_chart(figure, width="stretch")
            st.divider()

        st.markdown("#### Box by box: the 3,084-picture sample")
        compared = sample[sample["file_name"].isin(both_done)].copy()
        compared["location_type"] = compared["camera_id"].map(location_by_camera).fillna("Unknown")
        if len(selected_cameras) > 0:
            compared = compared[compared["camera_id"].isin(selected_cameras)]
        if len(location_options) > 0:
            compared = compared[compared["location_type"].isin(selected_locations)]

        if len(compared) == 0:
            st.warning("No pictures processed by both models yet (or none match the sidebar filters).")
        else:
            thresholds = {"YOLOv8s": yolo_threshold, "RF-DETR 2XLarge": rfdetr_threshold}
            kept = all_boxes[all_boxes["file_name"].isin(compared["file_name"])]
            kept = kept[kept["score"] >= kept["model"].map(thresholds)]

            counts = kept.groupby(["file_name", "model", "class_name"]).size().unstack("class_name", fill_value=0)
            counts = counts.reindex(columns=COMPARE_CLASSES, fill_value=0)
            index = pd.MultiIndex.from_product([compared["file_name"], DETECTOR_NAMES], names=["file_name", "model"])
            counts = counts.reindex(index, fill_value=0).reset_index()
            counts["vehicles"] = counts[VEHICLE_TYPES].sum(axis=1)
            counts = counts.merge(compared[["file_name", "camera_id", "hour", "date", "is_dark", "location_type"]],
                                  on="file_name")

            # Headline numbers
            per_model = counts.groupby("model")[["vehicles"] + COMPARE_CLASSES].mean().reindex(DETECTOR_NAMES)
            metric_columns = st.columns(5)
            yolo_row, rf_row = per_model.loc["YOLOv8s"], per_model.loc["RF-DETR 2XLarge"]
            for column, (label, key) in zip(metric_columns, [("Vehicles / picture", "vehicles"), ("Cars", "car"),
                                                             ("Motorcycles", "motorcycle"), ("Buses + trucks", None),
                                                             ("People", "person")]):
                if key is None:
                    yolo_value = yolo_row["bus"] + yolo_row["truck"]
                    rf_value = rf_row["bus"] + rf_row["truck"]
                else:
                    yolo_value, rf_value = yolo_row[key], rf_row[key]
                change = f"{(rf_value / yolo_value - 1) * 100:+.0f}% RF-DETR vs YOLO" if yolo_value > 0 else None
                column.metric(label, f"YOLO {yolo_value:.2f} · RF {rf_value:.2f}", delta=change, delta_color="off")

            left, right = st.columns(2)
            with left:
                per_class = per_model[COMPARE_CLASSES].T.reset_index().melt(
                    id_vars="index", var_name="model", value_name="per picture")
                figure = px.bar(per_class, x="index", y="per picture", color="model", barmode="group",
                                color_discrete_map=DETECTOR_COLOURS, title="Objects found per picture, by type",
                                labels={"index": ""})
                st.plotly_chart(figure, width="stretch")

                by_hour = counts.groupby(["model", "hour"])["vehicles"].mean().reset_index()
                figure = px.line(by_hour, x="hour", y="vehicles", color="model", markers=True,
                                 color_discrete_map=DETECTOR_COLOURS, title="Vehicles per picture through the day",
                                 labels={"vehicles": "Vehicles per picture"})
                st.plotly_chart(figure, width="stretch")
            with right:
                wide = counts.pivot_table(index="file_name", columns="model", values="vehicles").reset_index()
                wide = wide.merge(compared[["file_name", "camera_id", "location_type"]], on="file_name")
                correlation = wide["YOLOv8s"].corr(wide["RF-DETR 2XLarge"])
                figure = px.scatter(wide, x="YOLOv8s", y="RF-DETR 2XLarge", color="location_type", opacity=0.5,
                                    hover_data=["camera_id"],
                                    title=f"Vehicles in each picture (correlation {correlation:.2f})")
                top = max(wide["YOLOv8s"].max(), wide["RF-DETR 2XLarge"].max())
                figure.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", name="same count",
                                            line=dict(dash="dash", color="grey")))
                st.plotly_chart(figure, width="stretch")

                by_place = counts.groupby(["model", "location_type"])["vehicles"].mean().reset_index()
                figure = px.bar(by_place, x="location_type", y="vehicles", color="model", barmode="group",
                                color_discrete_map=DETECTOR_COLOURS, title="Intersections vs normal roads",
                                labels={"vehicles": "Vehicles per picture", "location_type": ""})
                st.plotly_chart(figure, width="stretch")

            st.markdown("##### Do the two models find the same objects?")
            agreement = box_agreement(kept)
            agreement = agreement.set_index("class_name").reindex(COMPARE_CLASSES).dropna().reset_index()
            if len(agreement) > 0:
                agreement["agreement"] = agreement["both"] / agreement[
                    ["both", "only YOLOv8s", "only RF-DETR 2XLarge"]].sum(axis=1).replace(0, np.nan)
                long = agreement.melt(id_vars="class_name", value_vars=["both", "only YOLOv8s", "only RF-DETR 2XLarge"],
                                      var_name="found by", value_name="boxes")
                figure = px.bar(long, x="class_name", y="boxes", color="found by",
                                color_discrete_map={"both": "#7f7f7f", "only YOLOv8s": DETECTOR_COLOURS["YOLOv8s"],
                                                    "only RF-DETR 2XLarge": DETECTOR_COLOURS["RF-DETR 2XLarge"]},
                                title="Matched boxes (same type, overlap IoU ≥ 0.5)", labels={"class_name": ""})
                st.plotly_chart(figure, width="stretch")
                st.caption("Agreement = matched / all boxes: " + ", ".join(
                    f"{row.class_name} {row.agreement:.0%}" for row in agreement.itertuples() if pd.notna(row.agreement)))

            # Side-by-side pictures
            st.markdown("##### Compare the boxes on one picture")
            pick_camera, pick_day, pick_hour = st.columns([3, 2, 4])
            camera_choices = sorted(compared["camera_id"].unique())
            chosen_camera = pick_camera.selectbox("Camera", camera_choices, key="compare_camera",
                                                  format_func=lambda c: f"{c} - {camera_names.get(c, '')}")
            camera_rows = compared[compared["camera_id"] == chosen_camera]
            chosen_date = pick_day.selectbox("Day", sorted(camera_rows["date"].unique()), key="compare_day")
            day_rows = camera_rows[camera_rows["date"] == chosen_date].sort_values("timestamp")
            hours = sorted(int(h) for h in day_rows["hour"].unique())
            if len(hours) > 1:
                chosen_hour = pick_hour.select_slider("Hour", options=hours, value=min(hours, key=lambda h: abs(h - 17)),
                                                      format_func=lambda h: f"{h:02d}:00",
                                                      key=f"compare_hour_{chosen_camera}_{chosen_date}")
            else:
                chosen_hour = hours[0]
            picture_row = day_rows[day_rows["hour"] == chosen_hour].iloc[0]
            picture_columns = st.columns(2)
            for column, model_name in zip(picture_columns, DETECTOR_NAMES):
                image_boxes = kept[(kept["file_name"] == picture_row["file_name"]) & (kept["model"] == model_name)]
                vehicle_count = int(image_boxes["class_name"].isin(VEHICLE_TYPES).sum())
                with column:
                    if os.path.exists(picture_row["image_file"]):
                        st.image(draw_detections(picture_row["image_file"], image_boxes), width="stretch",
                                 caption=f"{model_name} (threshold {thresholds[model_name]:.2f}): "
                                         f"{vehicle_count} vehicles, {len(image_boxes)} objects · "
                                         f"{picture_row['timestamp']:%a %d %b %H:%M}")
                    else:
                        st.warning("Image file not found on this computer.")
