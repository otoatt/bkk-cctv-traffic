"""
Bangkok CCTV Traffic Dashboard
Run:  streamlit run app.py

Reads the files made by step1, step2 and step3 from data/.
If data/ has not been filled yet, it falls back to data_demo/ (fake data from
make_demo_data.py) and shows a warning at the top.
"""

import importlib
import os
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import answer_tab
import config
import look
import pattern_tab
import summary_tab

# A running dashboard keeps these files in memory, so read them again on every refresh
importlib.reload(config)
importlib.reload(look)
importlib.reload(pattern_tab)
importlib.reload(answer_tab)
importlib.reload(summary_tab)

st.set_page_config(page_title="Bangkok CCTV Traffic", layout="wide", initial_sidebar_state="collapsed")
if config.NEW_LOOK:
    look.apply()

# ------------------------------------------------------------------
# Which data folder to use
# ------------------------------------------------------------------
if os.path.exists(os.path.join(config.REAL_DATA_DIR, "camera_grid.csv")):      # made by Step 2
    DATA_DIR = config.REAL_DATA_DIR
    IS_DEMO = False
else:
    DATA_DIR = config.DEMO_DATA_DIR
    IS_DEMO = True

VEHICLE_TYPES = ["car", "motorcycle", "bus", "truck", "bicycle"]
METRIC_LABELS = {
    "vehicles": "Vehicles in one picture",
    "occupancy": "Share of the picture covered by vehicles",
    "car": "Cars in one picture",
    "motorcycle": "Motorcycles in one picture",
    "bus": "Buses in one picture",
    "truck": "Trucks in one picture",
    "person": "People in one picture",
    "motorcycle_share": "Motorcycles, as a share of vehicles",
}
RAIN_NAMES = {"dry": "No rain", "light": "Light rain", "moderate": "Moderate rain", "heavy": "Heavy rain"}
# Blue = normal roads, orange = intersections, teal = all cameras, grey = Google or the usual level
ORANGE, BLUE, TEAL, PURPLE, GREY = "#f47230", "#257de0", "#12a594", "#8e6bd1", "#8c8c8c"
WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
BANGKOK_MAP_CENTER = {"lat": 13.762, "lon": 100.53}


def path(file_name, folder=None):
    return os.path.join(folder or DATA_DIR, file_name)


# ------------------------------------------------------------------
# Load data (cached so the app stays fast)
# ------------------------------------------------------------------
def load_csv(file_name, date_columns=None, folder=None):
    file_path = path(file_name, folder)
    if not os.path.exists(file_path):
        return None
    return read_csv_file(file_path, date_columns, os.path.getmtime(file_path))      # read again when the file changes


@st.cache_data
def read_csv_file(file_path, date_columns, changed):
    try:
        table = pd.read_csv(file_path, dtype={"camera_id": str})
    except pd.errors.EmptyDataError:
        return None   # e.g. no camera had enough rainy hours
    if date_columns is not None:
        for column in date_columns:
            if column in table.columns:
                table[column] = pd.to_datetime(table[column])
    return table


def load_summary(folder=None):
    file_path = path("analysis_summary.json", folder)
    if not os.path.exists(file_path):
        return {}
    with open(file_path, encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------
# RF-DETR's confidence threshold. Chosen first, because it decides which files are loaded:
# every threshold has its own Step 3 run in data/variants/rfdetr_<threshold>/ (make_detector_variants.py).
# ------------------------------------------------------------------
COMPARE_DIR = os.path.join(DATA_DIR, "detector_comparison")
VARIANTS_DIR = os.path.join(DATA_DIR, "variants")
COUNTS_FILE = os.path.join(COMPARE_DIR, "rfdetr_all_counts.parquet")
detector = "RF-DETR 2XLarge"

if config.NEW_LOOK:
    chips_area, filters_area = st.columns([5, 1], vertical_alignment="center")
    filters = filters_area.popover("Filters", icon=":material/tune:", width="stretch")
else:
    filters = st.sidebar
    filters.header("Filters")
filters.caption("These change the Traffic, Weather & air and Roads & places tabs.")
detector_threshold = config.CONFIDENCE
if config.SHOW_CONFIDENCE_SLIDER:
    detector_threshold = filters.slider(
        "Confidence threshold", 0.10, 0.90, config.CONFIDENCE, 0.05,
        help="Only objects RF-DETR is at least this sure about are counted.")
variant_folder = os.path.join(VARIANTS_DIR, f"rfdetr_{detector_threshold:.2f}")
if not all(os.path.exists(os.path.join(variant_folder, name)) for name in ["analysis_hourly.csv", "analysis_summary.json"]):
    variant_folder = None
ANALYSIS_DIR = variant_folder   # None = data/
pattern_folder = os.path.join(DATA_DIR, f"pattern_{config.CONFIDENCE:.2f}")      # made by analyse_by_type.py

# Step 3's tables (and the per-picture table) come from the chosen variant; the rest from data/
hourly_all = load_csv("analysis_hourly.csv", ["timestamp_hour"], ANALYSIS_DIR)
images_all = load_csv("traffic_clean.csv", ["timestamp", "timestamp_hour"], ANALYSIS_DIR)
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
osm = load_csv("osm_features.csv")
camera_signals = load_csv("camera_signals.csv")      # Step 2.6: nearest mapped traffic light per camera
traffic_signals = load_csv("traffic_signals.csv")    # Step 2.6: OpenStreetMap traffic lights
summary = load_summary(ANALYSIS_DIR)

# ------------------------------------------------------------------
# Fallback when Step 3 has not been run for a choice yet: swap only the counts
# (compare_detectors.py --all makes the count file)
# ------------------------------------------------------------------
PER_IMAGE_COUNT_COLUMNS = ["person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic_light",
                           "vehicles", "occupancy", "mean_confidence"]
HOURLY_COUNT_COLUMNS = ["vehicles", "car", "motorcycle", "bus", "truck", "bicycle", "person",
                        "occupancy", "mean_confidence", "motorcycle_share"]


@st.cache_data(show_spinner=False)
def per_picture_counts(threshold, file_stamp):
    """One row per picture: object counts, occupancy and mean vehicle confidence at this threshold."""
    table = pd.read_parquet(COUNTS_FILE)
    table = table[np.isclose(table["threshold"], round(threshold, 2))].drop(columns="threshold")
    table["file_name"] = table["file_name"].astype(str)
    return table.reset_index(drop=True)


@st.cache_data(show_spinner="Changing the confidence threshold...")
def counts_for_dashboard(threshold, file_stamp):
    """Replacement count columns for traffic_clean (per picture) and analysis_hourly (per camera-hour)."""
    base = load_csv("traffic_clean.csv", ["timestamp", "timestamp_hour"])[["file_name", "camera_id", "timestamp_hour"]]
    per_image = base.merge(per_picture_counts(threshold, file_stamp), on="file_name", how="left")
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
# Filters
# ------------------------------------------------------------------
# RF-DETR counts at the chosen threshold
step3_follows_choice = True
if variant_folder is None and not IS_DEMO:
    if os.path.exists(COUNTS_FILE) and images_all is not None:
        # Step 3 has not been re-run for this threshold yet: swap the counts here
        step3_follows_choice = False
        image_counts, hour_counts = counts_for_dashboard(detector_threshold, os.path.getmtime(COUNTS_FILE))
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
    else:
        st.error("RF-DETR results not found. Run `python compare_detectors.py --all` and then `python make_detector_variants.py`.")
        st.stop()
filters.divider()

min_date = hourly_all["timestamp_hour"].min().date()
max_date = hourly_all["timestamp_hour"].max().date()
date_range = filters.date_input("Date range", value=(min_date, max_date),
                                   min_value=min_date, max_value=max_date)
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date

day_types = sorted(hourly_all["day_type"].dropna().unique())
selected_day_types = filters.multiselect("Day type", day_types, default=day_types)

cluster_options = []
if "cluster_name" in hourly_all.columns:
    cluster_options = sorted(hourly_all["cluster_name"].dropna().unique())
selected_clusters = cluster_options
if "Camera groups" not in config.HIDDEN_TABS:
    selected_clusters = filters.multiselect("Camera group (from clustering)", cluster_options, default=cluster_options)

location_options = []
if "location_type" in hourly_all.columns:
    location_options = sorted(hourly_all["location_type"].dropna().unique())
selected_locations = filters.multiselect("Location type", location_options, default=location_options)

all_camera_ids = sorted(hourly_all["camera_id"].unique())
selected_cameras = filters.multiselect(
    "Cameras (empty = all)", all_camera_ids,
    format_func=lambda camera_id: f"{camera_id} - {camera_names.get(camera_id, '')}",
)

main_metric = "occupancy"      # what the Traffic tab and the Roads & places time-of-day chart show (fixed)
filters.selectbox("What to show", [main_metric], format_func=lambda key: METRIC_LABELS[key], disabled=True,
                  help="Always the share of the picture covered by vehicles: it matches Google best.")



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

if config.NEW_LOOK:
    with chips_area:
        look.chips({
            "Dates": f"{start_date:%d %b} – {end_date:%d %b}",
            "Days": "All" if len(selected_day_types) == len(day_types) else ", ".join(selected_day_types) or "None",
            "Roads": "All" if len(selected_locations) == len(location_options) else ", ".join(selected_locations) or "None",
            "Cameras": f"{len(selected_cameras)} chosen" if selected_cameras else "All",
        })

if len(hourly) == 0:
    st.warning("No data matches the filters.")
    st.stop()


def scatter_map(table, **kwargs):
    """px.scatter_map is new in plotly 5.24; older versions use scatter_mapbox."""
    if hasattr(px, "scatter_map"):
        figure = px.scatter_map(table, map_style="carto-positron", center=BANGKOK_MAP_CENTER, zoom=10.8, **kwargs)
    else:
        figure = px.scatter_mapbox(table, mapbox_style="carto-positron", center=BANGKOK_MAP_CENTER, zoom=10.8, **kwargs)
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
st.html("<style>[data-testid=stSkillsNudge] {display: none}</style>")      # hide a Streamlit pop-up that covers the title
st.title(pattern_tab.TOPIC)
st.caption(f"2190513 Data Science (ICE) · 100 BMA traffic cameras · 25–31 August 2026 · "
           f"vehicles found by {detector} (confidence {detector_threshold:.2f} or more)")

if IS_DEMO:
    st.warning(
        "**DEMO DATA.** These numbers come from `make_demo_data.py`, not from the real images. "
        "Run step1 → step2 → step3 to replace them with real results.",
        icon="⚠️",
    )

if not step3_follows_choice:
    st.info(
        f"Step 3 has not been re-run for RF-DETR at confidence {detector_threshold:.2f} yet "
        "(`python make_detector_variants.py`), so some results do not follow it."
    )


# ------------------------------------------------------------------
# Helpers used by several tabs
# ------------------------------------------------------------------
in_short_boxes = [0]      # each box needs its own key


def in_short(text):
    """The main message of a tab, in a plain box at the top (the same style as the other cards)."""
    in_short_boxes[0] += 1
    with st.container(key=f"card_short_{in_short_boxes[0]}", border=not config.NEW_LOOK):
        st.markdown(f"**In short:** {text}")


def more_or_fewer(change):
    return f"{abs(change):.0%} {'more' if change > 0 else 'fewer'}"


def hour_axis(figure):
    figure.update_xaxes(tickvals=list(range(6, 22, 3)), ticktext=[f"{hour:02d}:00" for hour in range(6, 22, 3)], title="")


def simple_layout(figure, height=380):
    figure.update_layout(height=height, legend={"orientation": "h", "y": 1.12, "x": 0, "title": ""},
                         margin={"l": 10, "r": 10, "t": 50, "b": 10})


@st.cache_data(show_spinner=False)
def crowded_spells_per_camera(images_table):
    """
    Per camera: all crowded times, and the ones that last 30+ minutes.
    A picture is 'crowded' when its occupancy is in that camera's top 10%. Pictures are 10 minutes apart, so
    3+ crowded pictures in a row are a jam, and a single one is more likely a red-light queue.
    """
    table = images_table.sort_values(["camera_id", "timestamp"]).reset_index(drop=True)
    top_10_percent = table.groupby("camera_id")["occupancy"].transform(lambda s: s.quantile(0.9))
    crowded = table["occupancy"] >= top_10_percent
    gap_minutes = table.groupby("camera_id")["timestamp"].diff().dt.total_seconds() / 60
    new_spell = (crowded != crowded.groupby(table["camera_id"]).shift()) | (gap_minutes > 15) | gap_minutes.isna()
    spell_id = new_spell.cumsum()
    spells = table[crowded].assign(spell_id=spell_id[crowded]).groupby("spell_id").agg(
        camera_id=("camera_id", "first"), snapshots=("timestamp", "size"))
    per_camera = spells.groupby("camera_id")["snapshots"].agg(spells="size", long=lambda v: int((v >= 3).sum()))
    per_camera["long_share"] = per_camera["long"] / per_camera["spells"]
    return per_camera.reset_index()


def spells_with_places():
    table = crowded_spells_per_camera(images_all[["camera_id", "timestamp", "occupancy"]])
    table["location_type"] = table["camera_id"].map(location_by_camera).fillna("Unknown")
    if camera_signals is not None:
        table = table.merge(camera_signals, on="camera_id", how="left")
    return table


def stacked_lines(table, panels):
    """Line charts above each other, so every line keeps its own real numbers. One row of the table = one hour."""
    table = table.asfreq("h")       # hours without pictures become gaps in the line
    figure = make_subplots(rows=len(panels), cols=1, shared_xaxes=True, vertical_spacing=0.2,
                           subplot_titles=[f"<b>{title}</b>" for _, title, _ in panels])
    for row, (column, _, colour) in enumerate(panels, start=1):
        figure.add_trace(go.Scatter(x=table.index, y=table[column], mode="lines", line={"color": colour, "width": 2},
                                    hovertemplate="%{x|%a %d %b, %H:%M}<br><b>%{y:.1f}</b><extra></extra>"), row=row, col=1)
    figure.update_yaxes(rangemode="tozero", nticks=5)
    noons = pd.date_range(table.index.min().normalize(), table.index.max().normalize()) + pd.Timedelta(hours=12)
    figure.update_xaxes(tickvals=noons, ticktext=[f"{noon:%a %d}" for noon in noons], showgrid=False, showticklabels=True)
    figure.update_annotations(x=0, xanchor="left", font_size=14)
    figure.update_layout(height=200 * len(panels) + 40, showlegend=False, margin={"l": 10, "r": 10, "t": 30, "b": 10})
    return figure


# ==================================================================
# 1. Summary (summary_tab.py) and External data (answer_tab.py)
# ==================================================================
COVERED_CAMERA, COVERED_TIMES = "239", ["2026-08-31 15:16", "2026-08-31 07:11"]      # same number of vehicles, clear and busy


def covered_examples():
    """The example pictures in the Summary: (picture with the covered part in orange, time, share covered, vehicles)."""
    boxes = camera_boxes(COVERED_CAMERA)
    if images_all is None or boxes is None:
        return []
    examples = []
    of_camera = images_all[images_all["camera_id"] == COVERED_CAMERA]
    for time in COVERED_TIMES:
        rows = of_camera[of_camera["timestamp"].dt.floor("min") == pd.Timestamp(time)]
        image_file = find_image_file(rows.iloc[0]) if len(rows) > 0 else None
        if image_file is None:
            return []
        row = rows.iloc[0]
        these_boxes = boxes[(boxes["file_name"] == row["file_name"]) & (boxes["score"] >= round(detector_threshold, 2))]
        examples.append((draw_saved_boxes(image_file, these_boxes, outlines=False, shade=True), row["timestamp"],
                         row["occupancy"], int(row["vehicles"])))
    return examples


def summary_facts():
    facts = {}
    rain_summary = summary.get("rain_summary") or {}
    if "occupancy_relative" in rain_summary:
        facts["rain"] = rain_summary["occupancy_relative"]["change_percent"]
    if lag_table is not None:
        facts["pm25"] = lag_table["correlation_without_daily_cycle"].max()
        if city_hourly is not None:
            by_day = city_hourly.dropna(subset=["occupancy", "pm25"]).assign(full=lambda table: table["occupancy"] * 100)
            facts["pm25_days"] = by_day.groupby(by_day["timestamp_hour"].dt.normalize())[["full", "pm25"]].mean()
            facts["pm25_days"].index = facts["pm25_days"].index.strftime("%a %d")
    if importance is not None:
        families = importance.groupby("family")["importance"].sum()
        facts |= {"weather_share": families["Weather"], "place": families["Place"], "history": families["Camera history"],
                  "time": families["Time"]}
    if images_all is not None:
        facts["pictures"] = len(images_all)
        facts["pictures_by_day"] = images_all.groupby(images_all["timestamp"].dt.date).size().tolist()
    return facts


def show_answer():
    facts = summary_facts() | {"covered_examples": covered_examples()}
    if config.SHORT_SUMMARY:
        summary_tab.show(pattern_folder, facts, tab_names)
    else:
        answer_tab.show(pattern_folder, config.CONFIDENCE, facts, tab_names)


def show_external_data():
    answer_tab.show_external(pattern_folder, summary_facts(), tab_names, numbers=False)
    st.subheader("Data sources")
    st.markdown("**Table 2. Data used in this project**")
    st.table(answer_tab.source_table())
    st.caption(f"Vehicles were found by RF-DETR 2XLarge at confidence {config.CONFIDENCE:.2f}.")


# ==================================================================
# 2. Cameras vs Google (pattern_tab.py)
# ==================================================================
def show_cameras_vs_google():
    in_short("on weekdays, the cameras and Google are both busiest around 17:00–18:00. "
             "But the rush hour stands out much more on Google than on the cameras.")
    st.markdown("**How to read it:** grey lines are Google and coloured lines are our cameras. "
                "The more they go up and down together, the better the cameras show normal traffic.")
    matches = pattern_tab.read(pattern_folder, "pattern_matches.csv")
    if matches is not None:
        st.subheader("How well the cameras match Google")
        st.plotly_chart(answer_tab.draw_scores(matches.set_index(["location_type", "measure"])["match"]), width="stretch",
                        key="pattern_scores")
        st.caption("How full the picture is = how much of the picture is covered by vehicles. "
                   "Number of vehicles = how many vehicles RF-DETR counts in the picture.")
        st.divider()
    pattern_tab.show(pattern_folder, config.CONFIDENCE, header=False)


# ==================================================================
# 3. Traffic
# ==================================================================
def show_traffic():
    label = METRIC_LABELS[main_metric]
    fullest = int(hourly.groupby("hour")["occupancy"].mean().idxmax())
    share = hourly[VEHICLE_TYPES].sum() / hourly[VEHICLE_TYPES].sum().sum()
    by_weekend = hourly.groupby("is_weekend")["vehicles"].mean()
    weekend = (f" Weekends have {more_or_fewer(by_weekend[True] / by_weekend[False] - 1)} vehicles than weekdays."
               if len(by_weekend) == 2 else "")
    in_short(f"roads are fullest at **{fullest:02d}:00**.{weekend} "
             f"Cars are {share['car']:.0%} of the vehicles and motorcycles {share['motorcycle']:.0%}.")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("When is it busy?")
        by_hour = hourly.groupby(["day_type", "hour"])[main_metric].mean().reset_index()
        by_hour["day_type"] = by_hour["day_type"].str.capitalize()
        figure = px.line(by_hour, x="hour", y=main_metric, color="day_type", markers=True, hover_data={main_metric: ":.1%"},
                         color_discrete_map={"Weekday": TEAL, "Weekend": PURPLE}, labels={main_metric: label, "day_type": ""})
        figure.update_yaxes(rangemode="tozero", title=label, tickformat=".0%")
        hour_axis(figure)
        simple_layout(figure)
        st.plotly_chart(figure, width="stretch", key="traffic_hours")
    with right:
        st.subheader("What kinds of vehicles?")
        kinds = share.sort_values().rename(index=str.capitalize)
        figure = go.Figure(go.Bar(x=kinds, y=kinds.index, orientation="h", marker_color=TEAL, textposition="outside",
                                  text=[f"{value:.0%}" if value >= 0.01 else f"{value:.1%}" for value in kinds],
                                  hovertemplate="%{y}: <b>%{x:.1%}</b><extra></extra>"))
        figure.update_xaxes(tickformat=".0%", range=[0, kinds.max() * 1.15])
        simple_layout(figure)
        st.plotly_chart(figure, width="stretch", key="traffic_kinds")

    st.subheader("Where is it busy?")
    time = st.selectbox("Time of day", ["All day"] + sorted(hourly["hour"].unique()), key="map_time", width=220,
                        format_func=lambda value: value if value == "All day" else f"{value:02d}:00–{value:02d}:59")
    per_camera = camera_summary(hourly if time == "All day" else hourly[hourly["hour"] == time]).dropna(subset=["lat", "lon"])
    per_camera["size"] = per_camera[main_metric].fillna(0).clip(lower=0) + 1e-6
    figure = scatter_map(per_camera, lat="lat", lon="lon", color=main_metric, size="size", size_max=20,
                         hover_name="camera_name", hover_data={main_metric: ":.1%", "vehicles": ":.1f", "size": False,
                                                               "lat": False, "lon": False},
                         color_continuous_scale="YlOrRd", labels=METRIC_LABELS)
    figure.update_layout(coloraxis_colorbar_title="", coloraxis_colorbar_tickformat=".0%")
    st.plotly_chart(figure, width="stretch", key="traffic_map")
    st.caption(f"Each circle is a camera. Bigger and redder = higher: {label[0].lower()}{label[1:]}.")

    with st.expander("More: every day of the week, and the busiest cameras"):
        heat = hourly.pivot_table(index="weekday", columns="hour", values=main_metric, aggfunc="mean")
        heat = heat.reindex([day for day in WEEKDAY_ORDER if day in heat.index])
        figure = px.imshow(heat, aspect="auto", color_continuous_scale="YlOrRd", labels={"color": label, "x": "Hour", "y": ""},
                           title=f"{label}, by day and hour")
        figure.update_coloraxes(colorbar_title="", colorbar_tickformat=".0%")
        figure.update_traces(hovertemplate="%{y}, %{x}:00<br><b>%{z:.1%}</b><extra></extra>")
        st.plotly_chart(figure, width="stretch", key="traffic_heat")
        ranked = per_camera.sort_values(main_metric, ascending=False)[["camera_name", main_metric]]
        ranked = ranked.assign(**{main_metric: ranked[main_metric] * 100}).rename(columns={"camera_name": "Camera", main_metric: label})
        percent = {label: st.column_config.NumberColumn("Picture covered", format="%.1f%%", width="small")}
        left, right = st.columns(2)
        left.markdown("**10 highest cameras**")
        left.dataframe(ranked.head(10), hide_index=True, width="stretch", column_config=percent)
        right.markdown("**10 lowest cameras**")
        right.dataframe(ranked.tail(10).iloc[::-1], hide_index=True, width="stretch", column_config=percent)


# ==================================================================
# 4. Weather & air
# ==================================================================
MIN_RAIN_HOURS = 10      # a kind of rain with fewer hours than this gets a pale bar


def rain_change_bars(daytime):
    """
    One bar per kind of rain: how much fuller the pictures are than in dry hours, in %.
    Each hour is first divided by what is usual for that camera at that time (occupancy_relative),
    so rain that happens to fall in the rush hour does not look like a rain effect.
    """
    by_level = daytime.groupby("rain_level").agg(relative=("occupancy_relative", "mean"), hours=("timestamp_hour", "nunique"))
    levels = [level for level in RAIN_NAMES if level in by_level.index and level != "dry"]
    if "dry" not in by_level.index or len(levels) == 0:
        return None
    change = (by_level.loc[levels, "relative"] / by_level.loc["dry", "relative"] - 1) * 100
    hours = by_level.loc[levels, "hours"]
    figure = go.Figure(go.Bar(
        x=[f"{RAIN_NAMES[level]}<br>({hours[level]} hours)" for level in levels], y=change, marker_color=TEAL,
        marker_opacity=[1 if hours[level] >= MIN_RAIN_HOURS else 0.4 for level in levels],
        texttemplate="<b>%{y:+.1f}%</b>", textposition="outside", cliponaxis=False,
        customdata=[RAIN_NAMES[level] for level in levels],
        hovertemplate="%{customdata}: pictures <b>%{y:+.1f}%</b> compared with a dry hour<extra></extra>"))
    limit = max(10, change.abs().max() * 1.3)      # at least ±10%, so small changes look small
    figure.update_yaxes(range=[-limit, limit], ticksuffix="%", zeroline=True, zerolinewidth=2, zerolinecolor=GREY,
                        title="Fuller (+) or emptier (−) than a dry hour")
    figure.add_annotation(x=1, xref="paper", xanchor="right", y=0, yanchor="top" if change.min() >= 0 else "bottom", showarrow=False,
                          text="0 = same as a dry hour", font={"color": GREY})
    figure.update_layout(height=360, bargap=0.55, showlegend=False, margin={"l": 10, "r": 10, "t": 20, "b": 10})
    return figure


def show_weather():
    if "precipitation" not in hourly.columns:
        st.info("Weather data not found. Run step2.")
        return
    rain_summary = summary.get("rain_summary") or {}
    if "occupancy_relative" in rain_summary and lag_table is not None:
        change = rain_summary["occupancy_relative"]["change_percent"]
        in_short(f"rain hardly changes traffic: in rainy hours the pictures were only {abs(change):.0f}% "
                 f"{'fuller' if change >= 0 else 'emptier'} than usual. "
                 f"The link between heavy traffic and PM2.5 is weak ({lag_table['correlation_without_daily_cycle'].max():.2f} "
                 "at most, where 1 is a perfect link).")

    st.subheader("Does rain change traffic?")
    st.markdown("**How much fuller are the pictures when it rains, compared with a dry hour?**")
    daytime = hourly[hourly["is_night"] == False]
    figure = rain_change_bars(daytime)
    if figure is not None:
        st.plotly_chart(figure, width="stretch", key="rain_full")
    st.caption("Each bar compares rainy hours with dry hours at the same cameras and the same times of day (daytime only). "
               "All bars are close to 0, so rain hardly changes traffic. "
               f"A pale bar has fewer than {MIN_RAIN_HOURS} hours of that rain in our week, so do not rely on it.")
    by_rain = daytime.groupby("rain_level")[["sharpness"]].mean()
    by_rain = by_rain.reindex([level for level in RAIN_NAMES if level in by_rain.index]).rename(index=RAIN_NAMES)

    st.subheader("Traffic, rain and PM2.5 during the week")
    by_hour = hourly.groupby("timestamp_hour").agg(covered=("occupancy", "mean"), rain=("precipitation", "mean"),
                                                   cameras=("camera_id", "nunique"))
    by_hour = by_hour[by_hour["cameras"] >= by_hour["cameras"].max() / 2]     # skip hours when most cameras were off
    by_hour["covered"] *= 100
    panels = [("covered", "Picture covered by vehicles (%)", TEAL), ("rain", "Rain in one hour (mm)", BLUE)]
    if city_hourly is not None:
        by_hour["pm25"] = city_hourly.set_index("timestamp_hour")["pm25"]
        panels.append(("pm25", "PM2.5 (µg/m³)", GREY))
    st.plotly_chart(stacked_lines(by_hour, panels), width="stretch", key="weather_week")

    with st.expander("More weather and air graphs"):
        left, right = st.columns(2)
        with left:
            figure = px.bar(by_rain, y="sharpness", text_auto=".0f", color_discrete_sequence=[TEAL],
                            labels={"rain_level": "", "sharpness": "Sharpness (higher = clearer)"},
                            title="How sharp the pictures are in rain")
            figure.update_traces(textposition="outside", cliponaxis=False)
            figure.update_layout(bargap=0.5)
            st.plotly_chart(figure, width="stretch", key="rain_sharpness")
        with right:
            by_temperature = hourly.assign(temperature=hourly["temperature_2m"].round()).groupby("temperature")["person"].mean().reset_index()
            figure = px.line(by_temperature, x="temperature", y="person", markers=True, color_discrete_sequence=[TEAL],
                             labels={"temperature": "Temperature (°C)", "person": "People in one picture"},
                             title="People and temperature")
            figure.update_yaxes(rangemode="tozero")
            st.plotly_chart(figure, width="stretch", key="people_temperature")
        if rain_by_camera is not None and len(rain_by_camera) > 0:
            rain_cameras = rain_by_camera.assign(camera_name=rain_by_camera["camera_id"].map(camera_names))
            figure = px.bar(rain_cameras.sort_values("occupancy_change_percent"), x="camera_id", y="occupancy_change_percent",
                            hover_name="camera_name", color_discrete_sequence=[TEAL],
                            labels={"camera_id": "Each bar is one camera", "occupancy_change_percent": "Change (%)"},
                            title="How much fuller each camera's road gets when it rains (%)")
            figure.update_xaxes(showticklabels=False, type="category")
            st.plotly_chart(figure, width="stretch", key="rain_cameras")
        if lag_table is not None:
            figure = px.bar(lag_table, x="lag_hours", y="correlation_without_daily_cycle", color_discrete_sequence=[TEAL],
                            title="When traffic is unusually heavy, is PM2.5 unusually high some hours later?",
                            labels={"lag_hours": "Hours later", "correlation_without_daily_cycle": "Link (1 = perfect)"})
            st.plotly_chart(figure, width="stretch", key="pm25_lag")


# ==================================================================
# 5. Roads & places
# ==================================================================
PLACE_NAMES = {"n_school": "Schools", "n_hospital": "Hospitals", "n_mall": "Malls", "n_market": "Markets",
               "n_restaurant": "Restaurants and cafes", "n_temple": "Temples", "n_bus_stop": "Bus stops",
               "n_fuel": "Petrol stations", "n_office": "Offices"}


MIN_CAMERAS_PER_BAR = 10
BUSY_AREA_KINDS = 7      # near 7 or more of the 9 kinds of place = a busy, built-up area


def covered_near_places():
    """Average % of the picture covered by vehicles, for cameras with and without each kind of place within 500 m
    (biggest difference first). Picture covered is our main measure: it matches Google better than the number of vehicles."""
    table = camera_summary(hourly).merge(osm, on="camera_id")
    rows, left_out = {}, []
    for column, name in PLACE_NAMES.items():
        if column not in table.columns:
            continue
        near = table.loc[table[column] > 0, "occupancy"] * 100
        far = table.loc[table[column] == 0, "occupancy"] * 100
        if min(len(near), len(far)) < MIN_CAMERAS_PER_BAR:
            left_out.append(name)
        else:
            rows[name] = {"near": near.mean(), "far": far.mean(), "near_cameras": len(near), "far_cameras": len(far)}
    places = pd.DataFrame.from_dict(rows, orient="index")
    if len(places) > 0:
        places = places.loc[(places["near"] - places["far"]).abs().sort_values(ascending=False).index]
    # Cameras near many kinds of place are in busy, built-up areas: compare them with the rest
    kinds = (table[[column for column in PLACE_NAMES if column in table.columns]] > 0).sum(axis=1)
    busy = kinds >= BUSY_AREA_KINDS
    places.attrs["busy"] = (int(busy.sum()), table.loc[busy, "occupancy"].mean() * 100,
                            int((~busy).sum()), table.loc[~busy, "occupancy"].mean() * 100)
    return places, left_out


def show_roads():
    if "location_type" not in hourly.columns:
        st.info("Run `python camera_location_type.py` to split the cameras into intersections and normal roads.")
        return
    kinds = [kind for kind in ["Normal road", "Intersection"] if kind in hourly["location_type"].unique()]
    colours = {"Normal road": BLUE, "Intersection": ORANGE, "Unknown": GREY}
    averages = hourly.groupby("location_type").agg(cameras=("camera_id", "nunique"), vehicles=("vehicles", "mean"),
                                                   occupancy=("occupancy", "mean"))
    spells = None
    if images_all is not None:
        spells = spells_with_places()
        spells = spells[spells["camera_id"].isin(hourly["camera_id"].unique())]
    if len(kinds) == 2:
        road, junction = averages.loc["Normal road"], averages.loc["Intersection"]
        text = (f"an intersection picture has {junction['vehicles']:.1f} vehicles on average, and a normal-road picture "
                f"{road['vehicles']:.1f}.")
        in_short(text)

    st.subheader("Normal roads and intersections")
    st.markdown(f"**{METRIC_LABELS[main_metric]}, by time of day**")
    profile = hourly.groupby(["location_type", "hour"])[main_metric].mean().reset_index()
    figure = px.line(profile, x="hour", y=main_metric, color="location_type", markers=True, color_discrete_map=colours,
                     category_orders={"location_type": kinds}, hover_data={main_metric: ":.1%"},
                     labels={main_metric: METRIC_LABELS[main_metric], "location_type": ""})
    figure.update_yaxes(rangemode="tozero", title="", tickformat=".0%")
    hour_axis(figure)
    simple_layout(figure)
    st.plotly_chart(figure, width="stretch", key="roads_hours")

    left, right = st.columns(2, gap="large")
    with left:
        if spells is not None and camera_signals is not None:
            st.subheader("Does a traffic light matter?")
            st.markdown("**When a camera gets crowded, how often does it stay crowded for 30 minutes or more?**")
            group = np.where(spells["location_type"] != "Intersection", "Normal road",
                             np.where(spells["has_signal_nearby"] == True, "Intersection, light on map",
                                      "Intersection, no light on map"))
            by_group = spells.groupby(group)["long_share"].agg(["mean", "size"])
            out_of_100 = by_group["mean"] * 100
            figure = go.Figure(go.Bar(x=out_of_100, y=[f"{name.replace(', ', ',<br>')}<br>({size} cameras)" for name, size in by_group["size"].items()],
                                      orientation="h", cliponaxis=False, marker_color=[BLUE if name == "Normal road" else ORANGE for name in by_group.index],
                                      texttemplate="%{x:.0f} in 100", textposition="outside",
                                      hovertemplate="%{y}: <b>%{x:.1f}</b> of every 100 crowded times<extra></extra>"))
            figure.update_xaxes(range=[0, out_of_100.max() * 1.45], title="Out of every 100 crowded times")
            simple_layout(figure, 300)
            figure.update_layout(margin_t=10)
            st.plotly_chart(figure, width="stretch", key="roads_lights")
            how_to_read = ""
            if {"Normal road", "Intersection, light on map", "Intersection, no light on map"} <= set(out_of_100.index):
                road, light, no_light = (out_of_100[name] for name in
                                         ["Normal road", "Intersection, light on map", "Intersection, no light on map"])
                how_to_read = (f"On normal roads, {road:.0f} of every 100 crowded times lasted 30 minutes or more (a jam). "
                               f"At intersections it is only {no_light:.0f} without a light on the map and {light:.0f} with one, "
                               "so the crowd there usually clears quickly, like a red-light queue. A light on the map makes "
                               f"{'little' if abs(light - no_light) < 2 else 'some'} difference. ")
            st.caption(how_to_read + "Crowded = one of that camera's 10% fullest pictures. The pictures are about 10 minutes "
                       "apart, so 30 minutes = 3 crowded pictures in a row. OpenStreetMap's list of lights is not complete, "
                       "so “no light on map” does not prove there is no light.")
    with right:
        if osm is not None:
            st.subheader("Do nearby places matter?")
            places, left_out = covered_near_places()
            if len(places) == 0:
                st.info("Choose more cameras in Filters to see this graph.")
            else:
                st.markdown("**How much of the picture is covered by vehicles, for cameras near each place and cameras that are not**")
                figure = go.Figure([
                    go.Bar(x=places[column], y=places.index, orientation="h", name=label, marker_color=colour, texttemplate="%{x:.1f}%",
                           textposition="outside", customdata=places[f"{column}_cameras"],
                           hovertemplate=f"%{{y}}, {label.lower()}: <b>%{{x:.1f}}%</b> of the picture covered (%{{customdata}} cameras)<extra></extra>")
                    for column, label, colour in [("near", "Near one (within 500 m)", TEAL), ("far", "Not near one", GREY)]])
                figure.update_xaxes(range=[0, places[["near", "far"]].max().max() * 1.18], ticksuffix="%",
                                    title="Picture covered by vehicles (average)")
                figure.update_yaxes(autorange="reversed")
                simple_layout(figure, 60 * len(places) + 60)
                figure.update_layout(barmode="group", bargap=0.3, bargroupgap=0.05)
                st.plotly_chart(figure, width="stretch", key="roads_places")
                top = places.iloc[0]
                note = (f"If the two bars are almost the same, the place hardly matters. The biggest difference is {top.name.lower()}: "
                        f"{top['near']:.1f}% of the picture covered near one and {top['far']:.1f}% elsewhere. ")
                busy_cameras, busy_covered, other_cameras, other_covered = places.attrs["busy"]
                if min(busy_cameras, other_cameras) >= MIN_CAMERAS_PER_BAR:
                    note += (f"But it is mostly the same cameras near all these places: the {busy_cameras} cameras near "
                             f"{BUSY_AREA_KINDS} or more kinds of place (busy, built-up areas) have {busy_covered:.1f}% covered, "
                             f"the other {other_cameras} cameras {other_covered:.1f}%. So this mostly shows that busy areas have "
                             "fuller roads, not the effect of one kind of place. ")
                if left_out:
                    note += f"Not shown, because almost all or almost none of the cameras are near one: {', '.join(left_out).lower()}."
                st.caption(note)

    with st.expander("More: where the cameras are, and which type each one is"):
        per_camera = camera_summary(hourly)
        per_camera["location_type"] = per_camera["camera_id"].map(location_by_camera).fillna("Unknown")
        figure = scatter_map(per_camera.dropna(subset=["lat", "lon"]), lat="lat", lon="lon", color="location_type", size="vehicles",
                             size_max=16, hover_name="camera_name", hover_data={"vehicles": ":.1f", "lat": False, "lon": False},
                             color_discrete_map=colours, labels={"location_type": "", "vehicles": "Vehicles in one picture"})
        st.plotly_chart(figure, width="stretch", key="roads_map")
        table = location_types.assign(camera_name=location_types["camera_id"].map(camera_names))
        st.dataframe(table[["camera_id", "camera_name", "location_type", "reason", "osm_main_road_names"]],
                     hide_index=True, width="stretch")


# ==================================================================
# 6. Prediction
# ==================================================================
def show_prediction():
    if model_results is None:
        st.info("Model results not found. Run step3.")
        return
    best = model_results.loc[model_results["MAE"].idxmin()]
    baseline = model_results.loc[model_results["model"].str.startswith("Baseline"), "MAE"].iloc[0]
    families = importance.groupby("family")["importance"].sum().sort_values() if importance is not None else None
    text = (f"our best model ({best['model']}) predicts the number of vehicles in a picture with an average error of "
            f"**{best['MAE']:.1f} vehicles**. Just using each camera's usual number gives an error of {baseline:.1f}.")
    if families is not None and "Camera history" in families:
        text += f" What helps most is **each camera's past traffic** ({families['Camera history']:.0%})."
    in_short(text)

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Which model is best?")
        models = model_results.sort_values("MAE", ascending=False)
        names = models["model"].where(~models["model"].str.startswith("Baseline"), "Usual number (no model)")
        figure = go.Figure(go.Bar(x=models["MAE"], y=names, orientation="h", texttemplate="%{x:.1f}", textposition="outside",
                                  marker_color=[TEAL if name == best["model"] else GREY for name in models["model"]],
                                  hovertemplate="%{y}: <b>%{x:.2f}</b> vehicles<extra></extra>"))
        figure.update_xaxes(range=[0, models["MAE"].max() * 1.15], title="Average error in vehicles (shorter is better)")
        simple_layout(figure, 340)
        figure.update_layout(margin_t=10)
        st.plotly_chart(figure, width="stretch", key="model_error")
    with right:
        if families is not None:
            st.subheader("What helps the prediction?")
            names = families.rename({"Camera history": "The camera's past traffic", "Time": "Time and day",
                                     "Place": "Nearby places and roads"})
            figure = go.Figure(go.Bar(x=names, y=names.index, orientation="h", marker_color=TEAL, texttemplate="%{x:.0%}",
                                      textposition="outside", hovertemplate="%{y}: <b>%{x:.0%}</b><extra></extra>"))
            figure.update_xaxes(range=[0, names.max() * 1.15], tickformat=".0%")
            simple_layout(figure, 340)
            figure.update_layout(margin_t=10)
            st.plotly_chart(figure, width="stretch", key="model_families")

    if predictions is not None:
        st.subheader("See the prediction for one camera")
        camera = st.selectbox("Camera", sorted(predictions["camera_id"].unique()), key="prediction_camera",
                              format_func=lambda c: f"{c} - {camera_names.get(c, '')}")
        one_camera = predictions[predictions["camera_id"] == camera].set_index("timestamp_hour").sort_index().asfreq("h")
        figure = go.Figure([
            go.Scatter(x=one_camera.index, y=one_camera["vehicles"], name="What the camera saw", line={"color": TEAL, "width": 2.5}),
            go.Scatter(x=one_camera.index, y=one_camera[best["model"]], name="Our prediction",
                       line={"color": GREY, "width": 2.5, "dash": "dot"})])
        figure.update_yaxes(rangemode="tozero", title="Vehicles in one picture")
        simple_layout(figure)
        st.plotly_chart(figure, width="stretch", key="prediction_line")

    with st.expander("More: how we tested the models"):
        split = summary.get("model_split", {})
        st.markdown(f"The models learned from the hours before **{split.get('split_time', '?')}** ({split.get('train_rows', '?')} rows) "
                    f"and were tested on the hours after ({split.get('test_rows', '?')} rows).")
        st.dataframe(model_results.round(2), hide_index=True, width="stretch")
        if importance is not None:
            figure = px.bar(importance.sort_values("importance").tail(15), x="importance", y="feature", orientation="h",
                            color_discrete_sequence=[TEAL], title="The 15 most useful columns (Random Forest)",
                            labels={"importance": "", "feature": ""})
            figure.update_xaxes(tickformat=".0%")
            st.plotly_chart(figure, width="stretch", key="model_features")


# ==================================================================
# 7. Our data
# ==================================================================
EXAMPLE_CAMERA, EXAMPLE_TIME = "1815", pd.Timestamp("2026-08-26 17:55:44")      # the picture we follow in "Transforming the data"
MIN_CAMERAS = 80      # the same as in analyse_google_match.py


def transform_steps():
    """What we did to the data, and what it did to one real picture."""
    steps = [
        ("1. Read the date and time", "Every picture's file name has its date and time. We split it into day, hour, and weekday or weekend."),
        ("2. Count the vehicles", "RF-DETR finds the vehicles in each picture."),
        ("3. Measure how full it is", "Area of all the vehicle boxes ÷ area of the picture."),
        ("4. Make cameras comparable", "Some cameras see more road than others, so we divide each camera by its own average."),
        ("5. Sort the cameras", "Intersection or normal road, from the camera's name. We checked a few by hand."),
        ("6. Turn Google's colours into numbers", "Green = 1, yellow = 2, red = 3, dark red = 4. We average the colours of the road at the camera."),
        ("7. Match with Google", "Same camera, same day of the week, nearest 5 minutes. Then we average every hour."),
        ("8. Add the other data", f"We average the pictures into {len(hourly_all):,} rows (one per camera per hour), then add the weather, "
                                  "air and nearby places."),
    ]
    table = pd.DataFrame(steps, columns=["Step", "What we did"])

    # The example: one picture
    if images_all is None:
        return table
    google = load_csv("google_traffic_by_type.csv")
    of_camera = images_all[images_all["camera_id"] == EXAMPLE_CAMERA]
    picture = of_camera[of_camera["timestamp"] == EXAMPLE_TIME]
    hour = hourly_all[(hourly_all["camera_id"] == EXAMPLE_CAMERA) & (hourly_all["timestamp_hour"] == EXAMPLE_TIME.floor("h"))]
    if google is None or len(picture) == 0 or len(hour) == 0:
        return table
    picture, hour = picture.iloc[0], hour.iloc[0]
    cameras_per_hour = images_all.groupby("timestamp_hour")["camera_id"].nunique()
    usual = of_camera.loc[of_camera["timestamp_hour"].map(cameras_per_hour) >= MIN_CAMERAS, "vehicles"].mean()
    nearest = EXAMPLE_TIME.round("5min")
    colour = google.loc[(google["camera_id"] == EXAMPLE_CAMERA) & (google["day"] == nearest.day_name())
                        & (google["time"] == f"{nearest:%H:%M}"), "congestion"].iloc[0]
    table["Example: one picture"] = [
        f"…{EXAMPLE_TIME:%Y%m%d_%H%M%S}.jpg → {EXAMPLE_TIME:%A %d %B, %H:%M}",
        f"{picture['vehicles']:.0f} vehicles",
        f"{picture['occupancy']:.1%} of the picture is vehicles",
        f"{picture['vehicles']:.0f} ÷ {usual:.1f} = {picture['vehicles'] / usual:.2f} times its average",
        f"{camera_names.get(EXAMPLE_CAMERA, '')} → intersection (แยก = intersection)",
        f"{colour:.2f} (between green and dark red)" if not 1 < colour < 2 else f"{colour:.2f} (between green and yellow)",
        f"Our {EXAMPLE_TIME:%A %H:%M} picture ↔ Google's typical {nearest:%A %H:%M}",
        f"{hour['timestamp_hour']:%H}:00–{hour['timestamp_hour']:%H}:59 → {hour['vehicles']:.1f} vehicles, "
        f"{hour['temperature_2m']:.0f} °C, {hour['precipitation']:.1f} mm rain",
    ]
    return table


def show_cleaning(inventory):
    st.subheader("Clean: removing broken pictures")
    st.markdown("We check every picture first. Broken ones are removed, so they do not count as empty roads.")
    blank, frozen = inventory["is_blank"], inventory["is_frozen"] & ~inventory["is_blank"]      # blank counts once
    checks = pd.Series({"Blank (removed)": int(blank.sum()), "Frozen: same as the last picture (removed)": int(frozen.sum()),
                        "Dark (kept)": int(inventory["is_dark"].sum()), "Cannot be opened": int(inventory["is_corrupt"].sum()),
                        "Two pictures at the same time": int(inventory["is_duplicate_time"].sum())}).iloc[::-1]
    figure = go.Figure(go.Bar(x=checks, y=checks.index, orientation="h", marker_color=TEAL, texttemplate="%{x:,}", textposition="outside",
                              hovertemplate="%{y}: <b>%{x:,}</b> pictures<extra></extra>"))
    figure.update_xaxes(range=[0, checks.max() * 1.15], title="Pictures")
    simple_layout(figure, 300)
    figure.update_layout(margin_t=10)
    st.plotly_chart(figure, width="stretch", key="data_checks")
    if images_all is not None:
        cameras_per_hour = images_all.groupby("timestamp_hour")["camera_id"].nunique()
        st.caption(f"To compare with Google, we only use the {(cameras_per_hour >= MIN_CAMERAS).sum()} hours (of {len(cameras_per_hour)}) "
                   f"when at least {MIN_CAMERAS} cameras had pictures.")


def show_data():
    inventory = load_csv("image_inventory.csv", ["timestamp"])
    if inventory is not None:
        removed = int((~inventory["is_usable"]).sum())
        in_short(f"we started with **{len(inventory):,} pictures** from 100 cameras, removed {removed:,} broken ones "
                 f"({removed / len(inventory):.1%}), turned the rest into numbers, and matched them with Google.")

    st.subheader("How it all fits together")
    st.graphviz_chart("""
    digraph {
        rankdir=LR; bgcolor="transparent"; edge [color="#8c8c8c"];
        node [shape=box, style="rounded,filled", fillcolor="#eef3fb", color="#8c8c8c", fontname="Helvetica", fontsize=12];
        raw [label="Camera pictures\\n100 cameras, 25-31 Aug", fillcolor="#fde8d8"];
        check [label="Remove broken\\npictures"];
        count [label="RF-DETR finds\\nthe vehicles"];
        outside [label="Outside data\\nweather, air, roads,\\nplaces, camera locations", fillcolor="#fde8d8"];
        google [label="Google Maps\\ntypical traffic", fillcolor="#fde8d8"];
        table_ [label="One table:\\nevery camera, every hour"];
        compare [label="Compare cameras\\nwith Google"];
        answer [label="Answer", fillcolor="#e3f4e6"];
        extra [label="Extra analysis:\\nweather, roads, prediction", fillcolor="#e3f4e6"];
        raw -> check -> count -> compare -> answer; google -> compare; count -> table_ -> extra; outside -> table_; outside -> compare;
    }
    """)

    st.subheader("Get: where our data comes from")
    lights = ("Traffic lights in Bangkok" if camera_signals is None or traffic_signals is None else
              f"{len(traffic_signals)} traffic lights; {int(camera_signals['has_signal_nearby'].sum())} of our cameras have one nearby")
    sources = pd.DataFrame([
        ("Camera pictures", "Given by the course", "61,319 pictures, 100 cameras", "Everything"),
        ("Camera locations (cctv_info.csv)", "Given by the course", "Names and locations of the 100 cameras", "Maps, and finding each camera on Google"),
        ("Google Maps typical traffic", "Web scraping (Selenium)", "A typical week, every 5 minutes", "Summary, Cameras vs Google"),
        ("OpenStreetMap roads and places", "API", "Roads, places within 500 m, train stations", "Cameras vs Google, Roads & places, Prediction"),
        ("OpenStreetMap traffic lights", "API", lights, "Roads & places"),
        ("Open-Meteo weather", "API", "Every hour: rain, temperature, wind, sunrise and sunset", "Weather & air, Prediction"),
        ("Open-Meteo air quality", "API", "Every hour: PM2.5 and PM10 (from a model)", "Weather & air"),
        ("Python holidays package", "Package", "Thai public holidays: none in our week", "Checking that our week is normal"),
        ("Air4Thai", "API", "Not used: no hourly history", "–"),
        ("timeanddate.com", "Web scraping", "Not used: its holiday table is gone", "–"),
    ], columns=["Source", "How we got it", "What we got", "Where we use it"])
    st.table(sources.set_index("Source"))

    if inventory is not None:
        show_cleaning(inventory)

    st.subheader("Transform: turning pictures into numbers")
    st.markdown("We cannot compare a picture with a map, so we turn both into numbers. "
                "The last column follows **one real picture** through every step.")
    st.table(transform_steps().set_index("Step"))

    if inventory is None:
        return
    with st.expander("More: good pictures per camera and day"):
        coverage = inventory.assign(date=inventory["timestamp"].dt.strftime("%d %b")).pivot_table(
            index="camera_id", columns="date", values="is_usable", aggfunc="sum").fillna(0)
        figure = px.imshow(coverage, aspect="auto", color_continuous_scale="Blues", labels={"color": "Good pictures", "x": "", "y": "Camera"})
        figure.update_yaxes(type="category")
        figure.update_layout(height=650)
        st.plotly_chart(figure, width="stretch", key="data_coverage")
        confidence = hourly.groupby("hour")["mean_confidence"].mean().reset_index()
        figure = px.line(confidence, x="hour", y="mean_confidence", markers=True, color_discrete_sequence=[TEAL],
                         title="How sure RF-DETR is, by time of day", labels={"mean_confidence": "Average confidence"})
        hour_axis(figure)
        st.plotly_chart(figure, width="stretch", key="data_confidence")


# ==================================================================
# Hidden in config.py: Camera groups (KMeans)
# ==================================================================
def show_camera_groups():
    from sklearn.cluster import KMeans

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
# Hidden in config.py: Anomalies
# ==================================================================
def show_anomalies():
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
# Camera explorer
# ==================================================================
def find_image_file(row):
    """The path saved in Step 1, or the same file inside this project's cctv_images folder."""
    if os.path.exists(row["file_path"]):
        return row["file_path"]
    local_path = os.path.join(config.DATASET_DIR, str(row["camera_id"]), row["file_name"])
    if os.path.exists(local_path):
        return local_path
    return None


BOXES_DIR = os.path.join(COMPARE_DIR, "boxes_by_camera", "rfdetr")
BOX_CLASS_COLOURS = {"car": "#4fc3f7", "motorcycle": "#ffb300", "bus": "#ab47bc", "truck": "#ef5350",
                     "bicycle": "#9ccc65", "person": "#ffffff", "traffic_light": "#26a69a"}


@st.cache_data(show_spinner=False, max_entries=20)
def read_boxes(folder, changed):
    return pd.read_parquet(folder)


def camera_boxes(camera_id):
    """Every box RF-DETR found in one camera's pictures (compare_detectors.py --box-index)."""
    folder = os.path.join(BOXES_DIR, f"camera_id={camera_id}")
    if not os.path.isdir(folder):
        return None
    return read_boxes(folder, os.path.getmtime(folder))      # read again when the files change


def draw_saved_boxes(image_file, image_boxes, outlines, shade, scale=2):
    """Draw saved boxes on a picture (enlarged 2x so the labels are readable). shade=True fills the part covered by vehicles."""
    from PIL import Image, ImageDraw
    picture = Image.open(image_file).convert("RGB")
    picture = picture.resize((picture.width * scale, picture.height * scale), Image.BILINEAR)
    if shade:
        covered = Image.new("L", picture.size, 0)
        fill = ImageDraw.Draw(covered)
        for box in image_boxes[image_boxes["class_name"].isin(config.VEHICLE_COLUMNS)].itertuples():
            fill.rectangle([box.x0 * scale, box.y0 * scale, box.x1 * scale, box.y1 * scale], fill=130)
        picture.paste(Image.new("RGB", picture.size, ORANGE), mask=covered)
    if not outlines:
        return picture
    draw = ImageDraw.Draw(picture)
    for box in image_boxes.itertuples():
        colour = BOX_CLASS_COLOURS.get(box.class_name, "#ffffff")
        corners = [box.x0 * scale, box.y0 * scale, box.x1 * scale, box.y1 * scale]
        draw.rectangle(corners, outline=colour, width=2)
        draw.text((corners[0] + 3, corners[1] + 2), f"{box.class_name} {box.score:.2f}", fill=colour)
    return picture


EXAMPLES_DIR = os.path.join(DATA_DIR, "example_pictures")      # made by make_example_pictures.py


def show_example_picture(camera_id, saved_boxes, show_boxes, show_covered):
    """One weekday 17:00 picture per camera, for the online dashboard, with RF-DETR's boxes and covered part."""
    examples = load_csv("examples.csv", ["timestamp"], EXAMPLES_DIR)
    picture_file = os.path.join(EXAMPLES_DIR, f"{camera_id}.jpg")
    if examples is None or not os.path.exists(picture_file) or (examples["camera_id"] == camera_id).sum() == 0:
        return
    row = examples[examples["camera_id"] == camera_id].iloc[0]
    picture = picture_file
    if saved_boxes is not None:
        these_boxes = saved_boxes[(saved_boxes["file_name"] == row["file_name"])
                                  & (saved_boxes["score"] >= round(detector_threshold, 2))]
        picture = draw_saved_boxes(picture_file, these_boxes, outlines=show_boxes, shade=show_covered)
    st.image(picture, width=560,
             caption=(f"Example: {row['timestamp']:%a %d %b %H:%M} · **{row['occupancy']:.1%} of the picture covered** · "
                      f"{detector}: {int(row['vehicles'])} vehicles ({int(row['car'])} cars, "
                      f"{int(row['motorcycle'])} motorcycles, {int(row['bus'])} buses, {int(row['truck'])} trucks)"))


# Our data sets: name -> what the columns mean
EXPLORER_DATA = {
    "Google Maps: typical traffic": "One row per picture: Google's typical traffic on the same day of the week, at the nearest 5 minutes. "
                                    "congestion goes from 1 (all green) to 4 (all dark red). pct_ columns are the % of the road with "
                                    "each colour.",
    "RF-DETR: % of the picture covered": "One row per picture. picture covered = the area of all the vehicle boxes ÷ the area of the "
                                         "picture. The other columns show how much of that is cars, motorcycles and so on.",
    "RF-DETR: vehicles in the pictures": "One row per picture. occupancy is how much of the picture is covered by vehicles (0.1 = 10%).",
    "Open-Meteo: weather": "One row per hour, so it is the same for all these pictures. Temperature in °C, rain in mm, wind in km/h.",
    "Open-Meteo: air quality": "One row per hour, so it is the same for all these pictures. All values except us_aqi are in µg/m³.",
    "OpenStreetMap: roads and places": "The same at any time. n_ columns are the number of places within 500 m.",
    "OpenStreetMap: traffic lights": "The same at any time. nearest_signal_m is the distance to the nearest light on the map, in metres.",
    "Camera location": "The same at any time.",
}


@st.cache_resource(show_spinner="Loading the Google data...")
def google_table(file_name, changed):
    return pd.read_csv(path(file_name), dtype={"camera_id": str}, encoding="utf-8-sig")


def google_of_camera(camera_id):
    """Google's rows for one camera, the file they are in, and whether our comparison uses them."""
    for file_name, compared in [("google_traffic_by_type.csv", True), ("google_typical_traffic.csv", False)]:
        if os.path.exists(path(file_name)):
            table = google_table(file_name, os.path.getmtime(path(file_name)))
            rows = table[table["camera_id"] == camera_id]
            if len(rows) > 0:
                return rows, file_name, compared
    return None, None, False


def covered_rows(camera_id, pictures):
    """How much of each picture is covered by vehicles, in %, and by each kind of vehicle."""
    table = pd.DataFrame({"picture": pictures["timestamp"].dt.strftime("%H:%M"), "picture covered (%)": pictures["occupancy"] * 100})
    boxes = camera_boxes(camera_id)
    if boxes is not None:
        boxes = boxes[boxes["file_name"].isin(pictures["file_name"]) & (boxes["score"] >= round(detector_threshold, 2))
                      & boxes["class_name"].isin(config.VEHICLE_COLUMNS)]
        area = (boxes["x1"] - boxes["x0"]) * (boxes["y1"] - boxes["y0"])
        by_kind = area.groupby([boxes["file_name"], boxes["class_name"].astype(str)]).sum().unstack(fill_value=0)
        by_kind = by_kind.reindex(index=pictures["file_name"], columns=config.VEHICLE_COLUMNS, fill_value=0)
        shares = by_kind.div(by_kind.sum(axis=1).replace(0, 1), axis=0)      # 0 boxes: 0% for every kind
        for kind, words in [("car", "cars"), ("motorcycle", "motorcycles"), ("bus", "buses"), ("truck", "trucks"),
                            ("bicycle", "bicycles")]:
            table[f"{words} (%)"] = shares[kind].values * table["picture covered (%)"].values
    return table.astype({column: float for column in table.columns[1:]}).round(1)


def explorer_rows(data_name, camera_id, pictures):
    """The CSV rows that belong to this camera and these pictures: (table, file name, extra note)."""
    times = pictures["timestamp"]
    picture_times = times.dt.strftime("%H:%M").rename("picture")
    if data_name.startswith("Google"):
        google, file_name, compared = google_of_camera(camera_id)
        if google is None:
            return None, "", ""
        nearest = times.dt.round("5min")
        keys = pd.DataFrame({"picture": picture_times, "day": nearest.dt.day_name(), "time": nearest.dt.strftime("%H:%M")})
        columns = ["day", "time", "traffic", "congestion", "pct_fast", "pct_medium", "pct_slow", "pct_very_slow"]
        note = "" if compared else " This camera is not in our comparison with Google."
        return keys.merge(google[columns], on=["day", "time"], how="left"), file_name, note
    if data_name == "RF-DETR: % of the picture covered":
        return covered_rows(camera_id, pictures), "traffic_clean.csv", ""
    if data_name.startswith("RF-DETR"):
        columns = ["vehicles", "car", "motorcycle", "bus", "truck", "bicycle", "person", "occupancy", "is_dark"]
        return pd.concat([picture_times, pictures[columns]], axis=1).round(3), "traffic_clean.csv", ""
    if data_name.startswith("Open-Meteo"):
        file_name = "weather_hourly.csv" if data_name.endswith("weather") else "air_quality_hourly.csv"
        table = load_csv(file_name, ["timestamp_hour"])
        area = cameras.loc[cameras["camera_id"] == camera_id, "grid_id"] if "grid_id" in cameras.columns else []
        if table is None or len(area) == 0:
            return None, "", ""
        rows = table[(table["grid_id"] == area.iloc[0]) & (table["timestamp_hour"] == times.iloc[0].floor("h"))]
        return rows.drop(columns="grid_id"), file_name, ""
    file_name, table = {"OpenStreetMap: roads and places": ("osm_features.csv", osm),
                        "OpenStreetMap: traffic lights": ("camera_signals.csv", camera_signals),
                        "Camera location": ("cctv_info.csv", load_csv("cctv_info.csv"))}[data_name]
    if table is None or (table["camera_id"] == camera_id).sum() == 0:
        return None, "", ""
    # One wide row, so turn it on its side
    row = table[table["camera_id"] == camera_id].iloc[0]
    return pd.DataFrame({"column": row.index, "value": ["" if pd.isna(value) else str(value) for value in row]}), file_name, ""


def show_explorer_data(camera_id, pictures):
    st.markdown("**Data for these pictures**")
    data_name = st.selectbox("Choose the data", list(EXPLORER_DATA), key="explorer_data")
    table, file_name, note = explorer_rows(data_name, camera_id, pictures)
    if table is None or len(table) == 0:
        st.info("No data for this camera and time.")
        return
    percent = {column: st.column_config.NumberColumn(format="%.1f%%") for column in table.columns if column.endswith("(%)")}
    st.dataframe(table, hide_index=True, width="stretch", column_config=percent)
    st.caption(f"From {file_name}. {EXPLORER_DATA[data_name]}{note}")
    st.download_button("Download CSV", table.to_csv(index=False).encode("utf-8-sig"), icon=":material/download:",
                       file_name=f"camera_{camera_id}_{pictures['timestamp'].iloc[0]:%Y-%m-%d_%H}h_{file_name}", mime="text/csv")


def show_camera_map(camera_id):
    st.markdown("**Where this camera is**")
    place = cameras[cameras["camera_id"] == camera_id].dropna(subset=["lat", "lon"])
    if len(place) == 0:
        st.info("No location for this camera.")
        return
    place = place.iloc[0]
    others = cameras[cameras["camera_id"] != camera_id].dropna(subset=["lat", "lon"])
    figure = go.Figure([
        go.Scattermap(lat=others["lat"], lon=others["lon"], mode="markers", marker={"size": 9, "color": GREY},
                      text=others["camera_name"], hovertemplate="%{text}<extra></extra>"),
        go.Scattermap(lat=[place["lat"]], lon=[place["lon"]], mode="markers", marker={"size": 20, "color": "#e5484d"},
                      text=[place["camera_name"]], hovertemplate="<b>%{text}</b><extra></extra>")])
    figure.update_layout(map={"style": "carto-voyager", "center": {"lat": place["lat"], "lon": place["lon"]}, "zoom": 14.5},
                         height=320, showlegend=False, margin={"l": 0, "r": 0, "t": 0, "b": 0})
    st.plotly_chart(figure, width="stretch", key=f"explorer_map_{camera_id}")
    st.caption(f"Red = this camera, grey = our other cameras. Location: {place['lat']:.5f}, {place['lon']:.5f} (given in cctv_info.csv). "
               f"[Open in Google Maps](https://www.google.com/maps?q={place['lat']},{place['lon']})")


def show_camera_explorer():
    st.subheader("Camera pictures at a chosen time")
    camera_id = st.selectbox("Choose a camera", all_camera_ids,
                             format_func=lambda c: f"{c} - {camera_names.get(c, '')}", key="explorer_camera")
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
                                   help=f"The boxes {detector} found, at the confidence threshold "
                                        f"({detector_threshold:.2f}).")
            show_covered = st.toggle("Shade the covered part", value=True, key="picture_covered",
                                     help="Picture covered = the area of all the vehicle boxes ÷ the area of the picture. "
                                          "Where boxes overlap, that part counts twice.")
        saved_boxes = camera_boxes(camera_id) if show_boxes or show_covered else None

        hour_images = day_images[day_images["timestamp"].dt.hour == chosen_hour].sort_values("timestamp")

        # How busy was this hour compared with the same hour on the other days?
        usual_images = camera_images[camera_images["timestamp"].dt.hour == chosen_hour]
        when = f"{chosen_day:%a %d %b} {chosen_hour:02d}:00-{chosen_hour:02d}:59"
        for tile, (measure, words, number_format) in zip(st.columns(2), [
                ("occupancy", "Picture covered by vehicles", ".1%"), ("vehicles", "Vehicles per image", ".1f")]):
            usual, this_hour = usual_images[measure].mean(), hour_images[measure].mean()
            delta = None
            if usual > 0:
                delta = f"{(this_hour / usual - 1) * 100:+.0f}% vs this camera's usual {chosen_hour:02d}:00"
            tile.metric(f"{words}, {when}", f"{this_hour:{number_format}}", delta=delta)

        left, right = st.columns([2, 3], gap="large")
        with left:
            show_camera_map(camera_id)
        with right:
            show_explorer_data(camera_id, hour_images)

        st.markdown("**Pictures**")
        if find_image_file(hour_images.iloc[0]) is None:
            # The online copy has no cctv_images folder: show this camera's example picture instead
            st.info("The 61,319 camera pictures are not online, only on our own computer. Here is one example "
                    "picture from this camera; the numbers above are for the hour you chose.")
            show_example_picture(camera_id, saved_boxes, show_boxes, show_covered)
            return
        pictures_per_row = 3
        rows = [hour_images.iloc[i:i + pictures_per_row] for i in range(0, len(hour_images), pictures_per_row)]
        boxes_failed = False
        for row_images in rows:
            picture_columns = st.columns(pictures_per_row)
            for column, (_, image_row) in zip(picture_columns, row_images.iterrows()):
                image_file = find_image_file(image_row)
                caption = (f"{image_row['timestamp']:%H:%M} · **{image_row['occupancy']:.1%} of the picture covered** · "
                           f"{detector}: {int(image_row['vehicles'])} vehicles "
                           f"({int(image_row['car'])} cars, {int(image_row['motorcycle'])} motorcycles, "
                           f"{int(image_row['bus'])} buses, {int(image_row['truck'])} trucks)")
                with column:
                    if image_file is None:
                        st.warning(f"{image_row['timestamp']:%H:%M}: image file not found")
                        continue
                    picture = image_file
                    if saved_boxes is not None:
                        # Same rule as the counts: score >= threshold (rounded like the slider steps)
                        these_boxes = saved_boxes[(saved_boxes["file_name"] == image_row["file_name"])
                                                  & (saved_boxes["score"] >= round(detector_threshold, 2))]
                        picture = draw_saved_boxes(image_file, these_boxes, outlines=show_boxes, shade=show_covered)
                    elif (show_boxes or show_covered) and not boxes_failed:
                        boxes_failed = True
                        st.caption(f"No saved {detector} boxes for this camera; showing the plain image.")
                    st.image(picture, caption=caption, width="stretch")


# ==================================================================
# Show the tabs. Only the open tab is drawn, so the dashboard stays fast.
# ==================================================================
TABS = {
    "Summary": show_answer, "Cameras vs Google": show_cameras_vs_google, "External data": show_external_data, "Traffic": show_traffic,
    "Weather & air": show_weather, "Roads & places": show_roads, "Prediction": show_prediction, "Our data": show_data,
    "Camera groups": show_camera_groups, "Anomalies": show_anomalies, "Camera explorer": show_camera_explorer,
}
if not config.SHORT_SUMMARY:
    del TABS["External data"]      # the long Summary already has it
# The Summary is the main page. These tabs support one of its sections.
SUPPORTS = {} if config.SHORT_SUMMARY else {
    "Cameras vs Google": "2. Main Result", "Traffic": "2. Main Result", "Weather & air": "3.1 Rain and 3.6 Air quality",
    "Roads & places": "3.4 Traffic lights and 3.5 Nearby places", "Prediction": "3.7 All factors together",
}
tab_names = [name for name in TABS if name not in config.HIDDEN_TABS]
for name, tab in zip(tab_names, st.tabs(tab_names, key="tab", on_change="rerun")):
    if tab.open:
        with tab:
            if name in SUPPORTS:
                st.caption(f"Supporting detail for the Summary: {SUPPORTS[name]}")
            TABS[name]()
