"""
Creates a realistic FAKE dataset in data_demo/ with exactly the same files and
columns that Steps 1 and 2 produce from the real images.

Why: so you can open the dashboard and test Step 3 before the real YOLO run
finishes (which takes about an hour on a Colab GPU). The dashboard shows a
clear "DEMO DATA" warning whenever it is reading this folder.

Run:  python make_demo_data.py
"""

import os
import subprocess
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

import config

OUT = config.DEMO_DATA_DIR
os.makedirs(os.path.join(OUT, "samples"), exist_ok=True)
rng = np.random.default_rng(7)

N_CAMERAS = 100
START = pd.Timestamp("2026-10-08 00:00")
END = pd.Timestamp("2026-10-14 23:59")
INTERVAL_MINUTES = 16

# ------------------------------------------------------------------
# Cameras: 4 kinds of daily rhythm
# ------------------------------------------------------------------
ROAD_NAMES = ["Sukhumvit", "Rama IV", "Phahonyothin", "Ratchadaphisek", "Phetchaburi", "Silom",
              "Sathorn", "Ladprao", "Rama IX", "Vibhavadi", "Charoen Krung", "Ramkhamhaeng",
              "Pattanakarn", "Srinakarin", "Bangna-Trad", "Rama II", "Petchkasem", "Charansanitwong",
              "Ngamwongwan", "Chaeng Watthana"]
KINDS = ["morning", "evening", "commercial", "arterial"]

camera_rows = []
for i in range(N_CAMERAS):
    kind = KINDS[i % 4]
    road = ROAD_NAMES[i % len(ROAD_NAMES)]
    camera_rows.append({
        "camera_id": f"cam{i + 1:03d}",
        "camera_name": f"{road} {['Intersection', 'Junction', 'Rd.', 'Bridge', 'Soi'][i % 5]} {i + 1}",
        "lat": round(rng.uniform(13.66, 13.90), 6),
        "lon": round(rng.uniform(100.42, 100.72), 6),
        "kind": kind,
        "base": rng.uniform(4, 22),
        "moto_share": float(np.clip(rng.normal(0.42, 0.12), 0.12, 0.8)),
        "has_light": rng.random() < 0.3,
    })
cameras = pd.DataFrame(camera_rows)


def rhythm(kind, hour, is_weekend):
    """Relative traffic level 0..1.3 for a kind of road at a given hour."""
    h = hour
    night = 0.15 + 0.05 * np.cos((h - 3) / 24 * 2 * np.pi)
    morning = np.exp(-((h - 8) ** 2) / 3.0)
    evening = np.exp(-((h - 18) ** 2) / 4.0)
    midday = np.exp(-((h - 13) ** 2) / 10.0)
    late = np.exp(-((h - 21) ** 2) / 6.0)
    if kind == "morning":
        level = night + 1.1 * morning + 0.5 * evening + 0.35 * midday
    elif kind == "evening":
        level = night + 0.45 * morning + 1.1 * evening + 0.35 * midday
    elif kind == "commercial":
        level = night + 0.3 * morning + 0.6 * midday + 0.6 * evening + 0.7 * late
    else:
        level = 0.45 + 0.5 * morning + 0.5 * evening + 0.4 * midday
    if is_weekend:
        level = 0.75 * level + 0.15 * midday
    return level


# ------------------------------------------------------------------
# Weather: afternoon storms, different in each grid cell
# ------------------------------------------------------------------
sys.path.insert(0, config.PROJECT_DIR)
from step2_web_scraping import assign_grid_cells  # noqa: E402

cameras = assign_grid_cells(cameras)
hours = pd.date_range(START.floor("h"), END.floor("h"), freq="h")

storm_days = {}
for day in pd.date_range(START.normalize(), END.normalize(), freq="D"):
    if rng.random() < 0.65:
        storm_days[day.strftime("%Y-%m-%d")] = (rng.integers(14, 20), rng.uniform(3, 18))

weather_rows = []
sun_rows = []
for grid_id in cameras["grid_id"].unique():
    cell_offset = rng.integers(-1, 2)
    for hour in hours:
        day = hour.strftime("%Y-%m-%d")
        rain = 0.0
        if day in storm_days:
            start_hour, peak = storm_days[day]
            distance = hour.hour - (start_hour + cell_offset)
            if 0 <= distance <= 3 and rng.random() < 0.85:
                rain = peak * np.exp(-distance) * rng.uniform(0.4, 1.2)
        if rain == 0 and rng.random() < 0.03:
            rain = rng.uniform(0.2, 1.5)
        temperature = 27 + 5 * np.sin((hour.hour - 9) / 24 * 2 * np.pi) - min(rain, 6) * 0.5
        weather_rows.append({
            "timestamp_hour": hour,
            "temperature_2m": round(temperature + rng.normal(0, 0.4), 1),
            "relative_humidity_2m": int(np.clip(75 - (temperature - 27) * 4 + rain * 2 + rng.normal(0, 3), 40, 100)),
            "precipitation": round(rain, 1),
            "rain": round(rain, 1),
            "cloud_cover": int(np.clip(55 + rain * 8 + rng.normal(0, 15), 0, 100)),
            "wind_speed_10m": round(abs(rng.normal(8, 3)), 1),
            "is_day": int(6 <= hour.hour < 18),
            "grid_id": grid_id,
        })
    for day in pd.date_range(START.normalize(), END.normalize(), freq="D"):
        sun_rows.append({
            "date": day.strftime("%Y-%m-%d"),
            "sunrise": (day + pd.Timedelta(hours=6, minutes=12)).strftime("%Y-%m-%dT%H:%M"),
            "sunset": (day + pd.Timedelta(hours=18, minutes=2)).strftime("%Y-%m-%dT%H:%M"),
            "grid_id": grid_id,
        })
weather = pd.DataFrame(weather_rows)
sun = pd.DataFrame(sun_rows)
rain_lookup = weather.set_index(["grid_id", "timestamp_hour"])["precipitation"]

holidays = pd.DataFrame([
    {"date": "2026-10-13", "holiday_name": "King Bhumibol Adulyadej Memorial Day",
     "holiday_type": "Public Holiday", "source": "demo", "is_public_holiday": True},
    {"date": "2026-10-23", "holiday_name": "King Chulalongkorn Day",
     "holiday_type": "Public Holiday", "source": "demo", "is_public_holiday": True},
])
holiday_dates = set(holidays["date"])

# ------------------------------------------------------------------
# Images: one row per picture, with detections
# ------------------------------------------------------------------
image_rows = []
clean_rows = []
times = pd.date_range(START, END, freq=f"{INTERVAL_MINUTES}min")
anomaly_events = [(rng.integers(0, N_CAMERAS), START + pd.Timedelta(hours=int(rng.integers(30, 150)))) for _ in range(6)]

for c_index, camera in cameras.iterrows():
    offline_start = None
    if rng.random() < 0.08:
        offline_start = START + pd.Timedelta(hours=int(rng.integers(10, 140)))
    frozen_left = 0
    for t in times:
        if rng.random() < 0.02:
            continue  # image not downloaded
        t = t + pd.Timedelta(seconds=int(rng.integers(0, 50)))
        hour = t.hour
        day = t.strftime("%Y-%m-%d")
        is_weekend = t.weekday() >= 5 or day in holiday_dates
        is_night = hour < 6 or hour >= 18
        rain = rain_lookup.get((camera["grid_id"], t.floor("h")), 0.0)

        level = rhythm(camera["kind"], hour + t.minute / 60, is_weekend)
        if day in holiday_dates:
            level = level * 0.7
        for event_camera, event_time in anomaly_events:
            if event_camera == c_index and abs((t - event_time).total_seconds()) < 5400:
                level = level * 2.3
        expected = camera["base"] * level * (1 - 0.06 * min(rain, 10) / 5)
        detect_rate = 0.65 if is_night else 1.0
        vehicles_true = rng.poisson(max(expected, 0.1))
        moto = rng.binomial(vehicles_true, camera["moto_share"] * (0.75 if rain > 1 else 1.0))
        rest = vehicles_true - moto
        car = rng.binomial(rest, 0.82)
        bus = rng.binomial(rest - car, 0.4)
        truck = rest - car - bus
        moto = rng.binomial(moto, detect_rate * 0.9)
        car = rng.binomial(car, detect_rate)
        vehicles = moto + car + bus + truck
        occupancy = min(0.9, vehicles * 0.012 * (1 + 0.25 * min(rain, 8) / 4) * rng.uniform(0.8, 1.2))

        brightness = (rng.normal(45, 10) if is_night else rng.normal(135, 15)) - rain * 2
        sharpness = max(20, rng.normal(900, 150) - rain * 45 - (250 if is_night else 0))
        contrast = max(1, rng.normal(30 if is_night else 55, 6))

        is_blank = offline_start is not None and offline_start <= t < offline_start + pd.Timedelta(hours=5)
        if is_blank:
            brightness, contrast = 2.0, 1.0
        is_frozen = False
        if frozen_left > 0:
            is_frozen = True
            frozen_left -= 1
        elif rng.random() < 0.004:
            frozen_left = int(rng.integers(2, 8))
        is_placeholder = rng.random() < 0.004
        is_corrupt = rng.random() < 0.002
        file_name = f"{camera['camera_id']}_{t:%Y%m%d_%H%M%S}.jpg"
        usable = not (is_blank or is_frozen or is_placeholder or is_corrupt)

        image_rows.append({
            "camera_id": camera["camera_id"], "file_name": file_name,
            "file_path": f"/content/drive/MyDrive/100_cameras/{camera['camera_id']}/{file_name}",
            "file_size_kb": round(rng.normal(48, 8) if usable else 6.0, 1),
            "timestamp": t, "timestamp_source": "file_name",
            "is_corrupt": is_corrupt, "width": 640, "height": 360,
            "brightness": round(brightness, 1), "contrast": round(contrast, 1),
            "sharpness": round(sharpness, 1), "colorfulness": round(max(2, rng.normal(14 if is_night else 32, 5)), 1),
            "dhash": f"{rng.integers(0, 2**63):016x}",
            "is_blank": is_blank, "hash_distance_to_previous": 0 if is_frozen else int(rng.integers(10, 40)),
            "is_frozen": is_frozen, "is_placeholder": is_placeholder, "is_duplicate_time": False,
            "is_dark": brightness < config.DARK_BRIGHTNESS_THRESHOLD, "is_usable": usable,
        })
        if not usable:
            continue

        lights = int(camera["has_light"]) * int(rng.integers(1, 3))
        red = rng.binomial(lights, 0.5)
        clean_rows.append({
            "camera_id": camera["camera_id"], "timestamp": t, "file_name": file_name,
            "file_path": image_rows[-1]["file_path"],
            "brightness": round(brightness, 1), "contrast": round(contrast, 1),
            "sharpness": round(sharpness, 1), "colorfulness": image_rows[-1]["colorfulness"],
            "is_dark": brightness < config.DARK_BRIGHTNESS_THRESHOLD,
            "car": car, "motorcycle": moto, "bus": bus, "truck": truck,
            "bicycle": rng.binomial(2, 0.05), "person": rng.poisson(1.5 if not is_night else 0.5),
            "traffic_light": lights, "red_light": red, "green_light": lights - red,
            "vehicles": vehicles, "occupancy": round(occupancy, 4),
            "mean_confidence": round(rng.normal(0.47 if is_night else 0.63, 0.04), 3) if vehicles > 0 else np.nan,
        })

inventory = pd.DataFrame(image_rows)
clean = pd.DataFrame(clean_rows)

sys.path.insert(0, config.PROJECT_DIR)
from step1_data_engineering import add_time_features  # noqa: E402

clean = add_time_features(clean)
clean["motorcycle_share"] = np.where(clean["vehicles"] > 0, clean["motorcycle"] / clean["vehicles"], np.nan)

# ------------------------------------------------------------------
# Air quality: modelled + "measured"
# ------------------------------------------------------------------
city_traffic = clean.groupby("timestamp_hour")["vehicles"].mean()
city_traffic = city_traffic.reindex(hours).interpolate().bfill()
city_rain = weather.groupby("timestamp_hour")["precipitation"].mean().reindex(hours).fillna(0)
pm_base = 16 + 0.9 * city_traffic.shift(3).bfill() - 1.5 * city_rain.rolling(4, min_periods=1).sum()
pm_base = pm_base.clip(lower=5)

air_rows = []
for grid_id in cameras["grid_id"].unique():
    offset = rng.normal(0, 2)
    for hour in hours:
        pm = pm_base[hour] + offset + rng.normal(0, 2)
        air_rows.append({
            "timestamp_hour": hour, "pm2_5": round(max(pm, 3), 1), "pm10": round(max(pm * 1.6, 5), 1),
            "nitrogen_dioxide": round(max(10 + city_traffic[hour] * 1.5 + rng.normal(0, 3), 2), 1),
            "carbon_monoxide": round(max(250 + city_traffic[hour] * 12 + rng.normal(0, 20), 100), 1),
            "us_aqi": int(max(pm * 3.2, 10)), "grid_id": grid_id,
        })
air_model = pd.DataFrame(air_rows)

stations = pd.DataFrame({
    "station_id": [f"bkp{100 + i}t" for i in range(12)],
    "station_name": [f"Demo station {i + 1}" for i in range(12)],
    "area": "Bangkok",
    "station_lat": rng.uniform(13.68, 13.88, 12),
    "station_lon": rng.uniform(100.45, 100.70, 12),
})
pm_rows = []
for station_id in stations["station_id"]:
    offset = rng.normal(0, 3)
    for hour in hours:
        pm_rows.append({"station_id": station_id, "timestamp_hour": hour,
                        "pm25_measured": round(max(pm_base[hour] * 1.1 + offset + rng.normal(0, 3), 2), 1)})
pm25 = pd.DataFrame(pm_rows)

from step2_web_scraping import link_cameras_to_stations  # noqa: E402

cameras = link_cameras_to_stations(cameras, stations)

# ------------------------------------------------------------------
# OpenStreetMap features
# ------------------------------------------------------------------
osm_rows = []
for index, camera in cameras.iterrows():
    busy = camera["kind"] == "commercial"
    road_type = ["primary", "trunk", "secondary", "primary", "tertiary"][index % 5]
    osm_rows.append({
        "n_school": int(rng.poisson(2)), "n_hospital": int(rng.poisson(0.7)),
        "n_mall": int(rng.poisson(3 if busy else 1)), "n_market": int(rng.poisson(1)),
        "n_restaurant": int(rng.poisson(25 if busy else 8)), "n_temple": int(rng.poisson(1)),
        "n_bus_stop": int(rng.poisson(5)), "n_fuel": int(rng.poisson(1)),
        "n_office": int(rng.poisson(12 if busy else 4)),
        "road_type": road_type, "road_rank": {"trunk": 6, "primary": 5, "secondary": 4, "tertiary": 3}[road_type],
        "road_lanes": int(rng.choice([2, 4, 6, 8])), "camera_id": camera["camera_id"],
        "nearest_rail_station": f"Demo station {index % 30}", "rail_station_km": round(rng.gamma(2, 0.8), 2),
    })
osm = pd.DataFrame(osm_rows)

# ------------------------------------------------------------------
# Sample images (simple drawings, clearly marked as demo)
# ------------------------------------------------------------------
for index, camera in cameras.head(100).iterrows():
    image = Image.new("RGB", (640, 360), (120, 150, 185))
    draw = ImageDraw.Draw(image)
    draw.polygon([(0, 360), (640, 360), (400, 140), (240, 140)], fill=(70, 70, 75))
    for lane in range(1, 4):
        x_bottom = lane * 160
        x_top = 240 + lane * 40
        draw.line([(x_bottom, 360), (x_top, 140)], fill=(230, 230, 230), width=2)
    for k in range(int(rng.integers(4, 12))):
        y = int(rng.integers(160, 330))
        size = int(10 + (y - 140) * 0.2)
        x = int(rng.integers(260 - (y - 140), 380 + (y - 140)))
        draw.rectangle([x, y, x + size * 2, y + size], fill=tuple(int(v) for v in rng.integers(30, 230, 3)))
        draw.rectangle([x - 2, y - 2, x + size * 2 + 2, y + size + 2], outline=(0, 255, 0), width=2)
    draw.rectangle([0, 0, 640, 28], fill=(0, 0, 0))
    draw.text((10, 8), f"DEMO IMAGE - {camera['camera_id']} {camera['camera_name']}", fill=(255, 255, 0))
    image.save(os.path.join(OUT, "samples", f"{camera['camera_id']}.jpg"), quality=80)

# ------------------------------------------------------------------
# Save
# ------------------------------------------------------------------
cameras_out = cameras[["camera_id", "camera_name", "lat", "lon"]]
cameras_out.to_csv(os.path.join(OUT, "cameras.csv"), index=False)
cameras.drop(columns=["kind", "base", "moto_share", "has_light"]).to_csv(os.path.join(OUT, "camera_grid.csv"), index=False)
inventory.to_csv(os.path.join(OUT, "image_inventory.csv"), index=False)
clean.to_csv(os.path.join(OUT, "traffic_clean.csv"), index=False)
weather.to_csv(os.path.join(OUT, "weather_hourly.csv"), index=False)
sun.to_csv(os.path.join(OUT, "sun_daily.csv"), index=False)
air_model.to_csv(os.path.join(OUT, "air_quality_hourly.csv"), index=False)
stations.to_csv(os.path.join(OUT, "air4thai_stations.csv"), index=False)
pm25.to_csv(os.path.join(OUT, "air4thai_pm25_hourly.csv"), index=False)
holidays.to_csv(os.path.join(OUT, "holidays.csv"), index=False)
osm.to_csv(os.path.join(OUT, "osm_features.csv"), index=False)
with open(os.path.join(OUT, "DEMO_DATA.txt"), "w") as f:
    f.write("This folder contains synthetic data generated by make_demo_data.py. It is NOT real.\n")

print(f"Demo images: {len(inventory)}, usable: {len(clean)}")
print("Running Step 3 on the demo data...")
environment = dict(os.environ, BKK_DATA_DIR=OUT)
subprocess.run([sys.executable, os.path.join(config.PROJECT_DIR, "step3_data_science.py")], env=environment, check=True)
