# %% [markdown]
# # Step 2: Additional Data Collection (Web Scraping / APIs)
# The project requires at least 3 extra data sources. We collect 5:
#
# | # | Source | Method | What we get |
# |---|--------|--------|-------------|
# | 1 | Open-Meteo Weather API | REST API (JSON) | hourly rain, temperature, humidity, cloud, wind, sunrise/sunset |
# | 2 | Open-Meteo Air Quality API | REST API (JSON) | hourly PM2.5, PM10, NO2, CO (CAMS model) |
# | 3 | Air4Thai (Pollution Control Dept.) | REST API (JSON) | measured PM2.5 at real Bangkok stations |
# | 4 | timeanddate.com | HTML scraping (BeautifulSoup) | Thai public holidays |
# | 5 | OpenStreetMap Overpass API | REST API (query language) | schools, malls, markets, stations near each camera, road type |
#
# Run Step 1 first: this step needs `data/cameras.csv` (camera locations)
# and `data/traffic_clean.csv` (to know which dates to download).

# %%
import os
import time
import json
import math
import hashlib

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

import config

config.make_output_folders()

CAMERAS_CSV = os.path.join(config.DATA_DIR, "cameras.csv")
CLEAN_CSV = os.path.join(config.DATA_DIR, "traffic_clean.csv")
CAMERA_GRID_CSV = os.path.join(config.DATA_DIR, "camera_grid.csv")
WEATHER_CSV = os.path.join(config.DATA_DIR, "weather_hourly.csv")
SUN_CSV = os.path.join(config.DATA_DIR, "sun_daily.csv")
AIR_MODEL_CSV = os.path.join(config.DATA_DIR, "air_quality_hourly.csv")
AIR4THAI_STATIONS_CSV = os.path.join(config.DATA_DIR, "air4thai_stations.csv")
AIR4THAI_PM25_CSV = os.path.join(config.DATA_DIR, "air4thai_pm25_hourly.csv")
HOLIDAYS_CSV = os.path.join(config.DATA_DIR, "holidays.csv")
OSM_CSV = os.path.join(config.DATA_DIR, "osm_features.csv")


# %% [markdown]
# ## Helpers

# %%
def air4thai_ca_bundle():
    """
    Air4Thai's server does not send the Let's Encrypt intermediate certificate
    its own certificate was signed with, so HTTPS verification fails. We
    download that intermediate from the address written in Air4Thai's
    certificate and add it to the normal list of trusted roots. The whole
    chain is still checked; we only supply the missing link.
    """
    import ssl
    import certifi

    bundle_path = os.path.join(config.DATA_DIR, "air4thai_ca_bundle.pem")
    if os.path.exists(bundle_path):
        return bundle_path

    intermediate = requests.get("http://yr1.i.lencr.org/", timeout=60).content
    # YR1 is signed by Let's Encrypt's newer "Root YR", which certifi does not
    # include yet. Its cross-signed copy (signed by ISRG Root X1, which certifi
    # does include) completes the chain.
    root_yr_cross = requests.get("http://yr.i.lencr.org/", timeout=60).content
    with open(certifi.where(), encoding="utf-8") as f:
        trusted_roots = f.read()
    with open(bundle_path, "w", encoding="utf-8") as f:
        f.write(trusted_roots)
        f.write("\n")
        f.write(ssl.DER_cert_to_PEM_cert(intermediate))
        f.write("\n")
        f.write(ssl.DER_cert_to_PEM_cert(root_yr_cross))
    return bundle_path


def get_json(url, params=None, retries=3, wait_seconds=5):
    """GET a URL and return the JSON, trying again a few times if it fails."""
    verify = True
    if "air4thai" in url:
        verify = air4thai_ca_bundle()

    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, params=params, headers=config.REQUEST_HEADERS,
                                    timeout=60, verify=verify)
            if response.status_code == 200:
                return response.json()
            print(f"  HTTP {response.status_code} from {url} (attempt {attempt})")
        except Exception as error:
            print(f"  Error from {url}: {error} (attempt {attempt})")
        time.sleep(wait_seconds * attempt)
    return None


def haversine_km(lat1, lon1, lat2, lon2):
    """Distance in km between two points on Earth."""
    earth_radius_km = 6371.0
    lat1 = np.radians(lat1)
    lat2 = np.radians(lat2)
    delta_lat = lat2 - lat1
    delta_lon = np.radians(lon2) - np.radians(lon1)
    a = np.sin(delta_lat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2) ** 2
    return 2 * earth_radius_km * np.arcsin(np.sqrt(a))


def load_cameras():
    cameras = pd.read_csv(CAMERAS_CSV, dtype={"camera_id": str})
    missing = cameras["lat"].isna() | cameras["lon"].isna()
    if missing.sum() > 0:
        print(f"Warning: {missing.sum()} cameras have no location; using Bangkok centre for them")
        cameras.loc[missing, "lat"] = config.BANGKOK_CENTER[0]
        cameras.loc[missing, "lon"] = config.BANGKOK_CENTER[1]
    return cameras


def get_date_range():
    # The inventory has the same timestamps and is ready before YOLO finishes
    source_csv = CLEAN_CSV
    if not os.path.exists(source_csv):
        source_csv = os.path.join(config.DATA_DIR, "image_inventory.csv")
    clean = pd.read_csv(source_csv, usecols=["timestamp"], parse_dates=["timestamp"])
    start_date = clean["timestamp"].min().strftime("%Y-%m-%d")
    end_date = clean["timestamp"].max().strftime("%Y-%m-%d")
    return start_date, end_date


def assign_grid_cells(cameras):
    """
    Weather does not change much over a few km, so cameras that are close
    together share one API request. This cuts 100 requests down to ~20.
    """
    step = config.WEATHER_GRID_DEGREES
    cameras["grid_lat"] = (cameras["lat"] / step).round() * step
    cameras["grid_lon"] = (cameras["lon"] / step).round() * step
    cameras["grid_lat"] = cameras["grid_lat"].round(3)
    cameras["grid_lon"] = cameras["grid_lon"].round(3)
    cameras["grid_id"] = cameras["grid_lat"].astype(str) + "_" + cameras["grid_lon"].astype(str)
    return cameras


# %% [markdown]
# ## 2.1 Open-Meteo weather (REST API)
# Free, no API key. The archive endpoint has past data with a few days'
# delay; if it has nothing yet we fall back to the forecast endpoint, which
# also returns recent past days.

# %%
WEATHER_VARIABLES = [
    "temperature_2m", "relative_humidity_2m", "precipitation", "rain",
    "cloud_cover", "wind_speed_10m", "is_day",
]


def hourly_json_to_table(content):
    hourly = content["hourly"]
    table = pd.DataFrame(hourly)
    table = table.rename(columns={"time": "timestamp_hour"})
    table["timestamp_hour"] = pd.to_datetime(table["timestamp_hour"])
    return table


def fetch_weather_for_point(lat, lon, start_date, end_date):
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(WEATHER_VARIABLES),
        "daily": "sunrise,sunset",
        "timezone": config.TIMEZONE,
    }
    urls = [
        "https://archive-api.open-meteo.com/v1/archive",
        "https://api.open-meteo.com/v1/forecast",
    ]
    for url in urls:
        content = get_json(url, params=params)
        if content is None or "hourly" not in content:
            continue

        hourly = hourly_json_to_table(content)
        if hourly["precipitation"].notna().sum() == 0:
            # archive not filled yet for these dates
            continue

        daily = pd.DataFrame(content["daily"])
        daily = daily.rename(columns={"time": "date"})
        print(f"  got {len(hourly)} hours from {url.split('/')[2]}")
        return hourly, daily

    return None, None


def collect_weather(cameras, start_date, end_date):
    grid_cells = cameras.drop_duplicates(subset="grid_id")
    print(f"Downloading weather for {len(grid_cells)} grid cells, {start_date} to {end_date}")

    hourly_tables = []
    daily_tables = []
    for index, cell in grid_cells.iterrows():
        hourly, daily = fetch_weather_for_point(cell["grid_lat"], cell["grid_lon"], start_date, end_date)
        if hourly is None:
            print("  no weather data for", cell["grid_id"])
            continue
        hourly["grid_id"] = cell["grid_id"]
        daily["grid_id"] = cell["grid_id"]
        hourly_tables.append(hourly)
        daily_tables.append(daily)
        time.sleep(0.5)  # be polite to the free API

    weather = pd.concat(hourly_tables, ignore_index=True)
    sun = pd.concat(daily_tables, ignore_index=True)
    return weather, sun


# %% [markdown]
# ## 2.2 Open-Meteo air quality (REST API)
# Modelled PM2.5 / PM10 / NO2 / CO from the Copernicus CAMS model. It covers
# every camera location, but it is a model, not a measurement, so we also
# collect measured values from Air4Thai in 2.3.

# %%
AIR_VARIABLES = ["pm2_5", "pm10", "nitrogen_dioxide", "carbon_monoxide", "us_aqi"]


def collect_air_quality_model(cameras, start_date, end_date):
    grid_cells = cameras.drop_duplicates(subset="grid_id")
    print(f"Downloading modelled air quality for {len(grid_cells)} grid cells")

    tables = []
    for index, cell in grid_cells.iterrows():
        params = {
            "latitude": cell["grid_lat"],
            "longitude": cell["grid_lon"],
            "start_date": start_date,
            "end_date": end_date,
            "hourly": ",".join(AIR_VARIABLES),
            "timezone": config.TIMEZONE,
        }
        content = get_json("https://air-quality-api.open-meteo.com/v1/air-quality", params=params)
        if content is None or "hourly" not in content:
            print("  no air quality data for", cell["grid_id"])
            continue
        table = hourly_json_to_table(content)
        table["grid_id"] = cell["grid_id"]
        tables.append(table)
        time.sleep(0.5)

    return pd.concat(tables, ignore_index=True)


# %% [markdown]
# ## 2.3 Air4Thai measured PM2.5 (REST API)
# Air4Thai is the Pollution Control Department's official network.
# Step A: get the list of stations (with coordinates).
# Step B: download hourly PM2.5 history for the Bangkok stations.
# Step C: link every camera to its nearest station.
#
# Air4Thai's API is not officially documented and has changed before, so if
# it fails we print a message and the project continues with source 2.2.

# %%
AIR4THAI_STATIONS_URL = "http://air4thai.pcd.go.th/services/getNewAQI_JSON.php"
AIR4THAI_HISTORY_URLS = [
    "http://air4thai.pcd.go.th/webV2/history/api/data.php",
    "http://air4thai.com/forweb/getHistoryData.php",
]


def collect_air4thai_stations():
    content = get_json(AIR4THAI_STATIONS_URL)
    if content is None or "stations" not in content:
        print("  could not read the Air4Thai station list")
        return None

    rows = []
    for station in content["stations"]:
        rows.append({
            "station_id": station.get("stationID"),
            "station_name": station.get("nameEN"),
            "area": station.get("areaEN"),
            "station_lat": pd.to_numeric(station.get("lat"), errors="coerce"),
            "station_lon": pd.to_numeric(station.get("long"), errors="coerce"),
        })
    stations = pd.DataFrame(rows)

    # Keep stations in and around Bangkok
    in_box = (
        stations["station_lat"].between(13.45, 14.10)
        & stations["station_lon"].between(100.25, 100.95)
    )
    stations = stations[in_box].reset_index(drop=True)
    print(f"  {len(stations)} Air4Thai stations in the Bangkok area")
    return stations


def fetch_air4thai_history(station_ids, start_date, end_date):
    params = {
        "stationID": ",".join(station_ids),
        "param": "PM25",
        "type": "hr",
        "sdate": start_date,
        "edate": end_date,
        "stime": "00",
        "etime": "24",
    }
    for url in AIR4THAI_HISTORY_URLS:
        content = get_json(url, params=params, retries=2)
        if content is None or "stations" not in content:
            continue

        rows = []
        for station in content["stations"]:
            station_id = station.get("stationID")
            for record in station.get("data", []):
                rows.append({
                    "station_id": station_id,
                    "timestamp_hour": record.get("DATETIMEDATA"),
                    "pm25_measured": record.get("PM25"),
                })
        if len(rows) > 0:
            return pd.DataFrame(rows)
    return None


def collect_air4thai(cameras, start_date, end_date):
    stations = collect_air4thai_stations()
    if stations is None or len(stations) == 0:
        return None, None

    # Ask for a few stations per request so each URL stays short
    tables = []
    station_ids = list(stations["station_id"])
    for start in range(0, len(station_ids), 5):
        group = station_ids[start:start + 5]
        table = fetch_air4thai_history(group, start_date, end_date)
        if table is not None:
            tables.append(table)
        time.sleep(1)

    if len(tables) == 0:
        print("  Air4Thai history API did not return data; skipping this source")
        return stations, None

    pm25 = pd.concat(tables, ignore_index=True)
    pm25["timestamp_hour"] = pd.to_datetime(pm25["timestamp_hour"], errors="coerce")
    # Air4Thai uses "-" or negative numbers for missing values
    pm25["pm25_measured"] = pd.to_numeric(pm25["pm25_measured"], errors="coerce")
    pm25.loc[pm25["pm25_measured"] < 0, "pm25_measured"] = np.nan
    pm25 = pm25.dropna(subset=["timestamp_hour"])
    print(f"  {len(pm25)} hourly PM2.5 measurements")
    return stations, pm25


def link_cameras_to_stations(cameras, stations):
    nearest_ids = []
    nearest_distances = []
    for index, camera in cameras.iterrows():
        distances = haversine_km(camera["lat"], camera["lon"], stations["station_lat"], stations["station_lon"])
        best = int(np.argmin(distances.values))
        nearest_ids.append(stations.loc[best, "station_id"])
        nearest_distances.append(float(distances.iloc[best]))
    cameras["air4thai_station_id"] = nearest_ids
    cameras["air4thai_distance_km"] = nearest_distances
    return cameras


# %% [markdown]
# ## 2.4 Thai public holidays (HTML scraping with BeautifulSoup)
# Holidays change traffic a lot (empty roads, people travelling out of town).
# We scrape the holiday table from timeanddate.com, the same way as the
# Week 12 Wikipedia scraping example. If the site blocks us, we fall back to
# the `holidays` Python package so the pipeline still works.

# %%
def scrape_holidays_timeanddate(year):
    url = f"https://www.timeanddate.com/holidays/thailand/{year}"
    response = requests.get(url, headers=config.REQUEST_HEADERS, timeout=60)
    if response.status_code != 200:
        print(f"  timeanddate returned HTTP {response.status_code}")
        return None

    soup = BeautifulSoup(response.text, "lxml")
    table = soup.find("table", {"id": "holidays-table"})
    if table is None:
        print("  could not find the holiday table on the page")
        return None

    rows = []
    for row in table.select("tbody tr"):
        date_cell = row.find("th")
        cells = row.find_all("td")
        if date_cell is None or len(cells) < 3:
            continue   # separator rows have no data

        date_text = date_cell.get_text(strip=True)          # e.g. "13 Oct"
        name = cells[1].get_text(strip=True)
        holiday_type = cells[2].get_text(strip=True)

        date = pd.to_datetime(f"{date_text} {year}", format="%d %b %Y", errors="coerce")
        if pd.isna(date):
            continue
        rows.append({"date": date, "holiday_name": name, "holiday_type": holiday_type})

    return pd.DataFrame(rows)


def holidays_from_package(year):
    import holidays as holidays_package
    thai_holidays = holidays_package.Thailand(years=year)
    rows = []
    for date, name in sorted(thai_holidays.items()):
        rows.append({"date": pd.Timestamp(date), "holiday_name": name, "holiday_type": "Public Holiday"})
    return pd.DataFrame(rows)


def collect_holidays(start_date, end_date):
    years = range(pd.Timestamp(start_date).year, pd.Timestamp(end_date).year + 1)
    tables = []
    for year in years:
        table = None
        try:
            table = scrape_holidays_timeanddate(year)
        except Exception as error:
            print("  scraping failed:", error)

        if table is None or len(table) == 0:
            print("  using the `holidays` package instead")
            table = holidays_from_package(year)
            table["source"] = "holidays package"
        else:
            table["source"] = "timeanddate.com"
        tables.append(table)

    holidays_table = pd.concat(tables, ignore_index=True)
    holidays_table["is_public_holiday"] = holidays_table["holiday_type"].str.contains("Public|Bank|National", case=False)
    holidays_table["date"] = holidays_table["date"].dt.strftime("%Y-%m-%d")
    return holidays_table


# %% [markdown]
# ## 2.5 OpenStreetMap: what is around each camera (Overpass API)
# For every camera we count places within 500 m (schools, malls, markets,
# hospitals, offices, restaurants, temples, bus stops) and read the type of
# road the camera is on. We also find the distance to the nearest BTS / MRT /
# train station. These help explain *why* some places are busier.
#
# The public Overpass servers are often overloaded, so instead of one heavy
# "around" query per camera (100 queries) we send a few cheap ones:
# - one bounding-box query per place type for the area that covers all
#   cameras, then count the places within 500 m of each camera ourselves
#   (ways / areas are measured from their centre point);
# - roads near the cameras in batches of 10 cameras, with their geometry,
#   then check which roads pass within 40 m of each camera.
# Every answer is cached in data/osm_cache, so re-running sends no repeats.

# %%
OSM_CACHE_DIR = os.path.join(config.DATA_DIR, "osm_cache")
ROAD_RADIUS_METERS = 40
ROAD_BATCH_SIZE = 10
METERS_PER_DEGREE = 111195.0   # same Earth radius as haversine_km

OVERPASS_URLS = [
    # overpass-api.de and kumi.systems were unreachable / overloaded when we
    # ran this, so the mail.ru public mirror is tried first.
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

# category name -> list of (OSM key, OSM value)
POI_CATEGORIES = {
    "school": [("amenity", "school"), ("amenity", "university"), ("amenity", "college"), ("amenity", "kindergarten")],
    "hospital": [("amenity", "hospital"), ("amenity", "clinic")],
    "mall": [("shop", "mall"), ("shop", "department_store"), ("shop", "supermarket")],
    "market": [("amenity", "marketplace")],
    "restaurant": [("amenity", "restaurant"), ("amenity", "cafe"), ("amenity", "fast_food")],
    "temple": [("amenity", "place_of_worship")],
    "bus_stop": [("highway", "bus_stop")],
    "fuel": [("amenity", "fuel")],
}

# Bigger number = bigger road
ROAD_RANK = {
    "motorway": 7, "trunk": 6, "primary": 5, "secondary": 4,
    "tertiary": 3, "unclassified": 2, "residential": 1, "service": 0,
}


def run_overpass(query, label="Overpass", attempts_per_server=8):
    """
    Send one Overpass query and return the JSON, or None.
    A busy server answers 429 / 504 (or 200 with a "timed out" remark), so we
    wait and try the same server again. A server we cannot reach at all is
    skipped straight away.
    """
    cache_name = hashlib.md5(query.encode("utf-8")).hexdigest() + ".json"
    cache_path = os.path.join(OSM_CACHE_DIR, cache_name)
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            return json.load(f)

    for url in OVERPASS_URLS:
        host = url.split("/")[2]
        for attempt in range(1, attempts_per_server + 1):
            try:
                response = requests.post(url, data={"data": query}, headers=config.REQUEST_HEADERS,
                                         timeout=(20, 200))
            except requests.exceptions.RequestException as error:
                print(f"  {label}: {host} unreachable ({type(error).__name__}), trying the next server")
                break

            if response.status_code == 200:
                try:
                    content = response.json()
                except ValueError:
                    content = None
                remark = "" if content is None else str(content.get("remark", ""))
                if content is not None and "error" not in remark.lower():
                    os.makedirs(OSM_CACHE_DIR, exist_ok=True)
                    with open(cache_path, "w", encoding="utf-8") as f:
                        json.dump(content, f)
                    return content
                print(f"  {label}: {host} answered with an error {remark[:80]!r} (attempt {attempt})")
            else:
                print(f"  {label}: {host} HTTP {response.status_code} (attempt {attempt})")
            time.sleep(min(5 * attempt, 30))
    return None


def area_around_cameras(cameras, margin_meters):
    """Bounding box (south, west, north, east) that covers every camera plus a margin."""
    margin_lat = margin_meters / METERS_PER_DEGREE
    mean_lat = math.radians(cameras["lat"].mean())
    margin_lon = margin_meters / (METERS_PER_DEGREE * math.cos(mean_lat))
    south = round(cameras["lat"].min() - margin_lat, 5)
    west = round(cameras["lon"].min() - margin_lon, 5)
    north = round(cameras["lat"].max() + margin_lat, 5)
    east = round(cameras["lon"].max() + margin_lon, 5)
    return f"{south},{west},{north},{east}"


def element_point(element):
    """Nodes have lat/lon, ways and relations have a centre point."""
    if "lat" in element and "lon" in element:
        return element["lat"], element["lon"]
    center = element.get("center")
    if center is not None:
        return center["lat"], center["lon"]
    return None


def count_places_near_cameras(cameras):
    """n_<category> = number of places within OSM_RADIUS_METERS of each camera."""
    bbox = area_around_cameras(cameras, config.OSM_RADIUS_METERS + 100)
    categories = dict(POI_CATEGORIES)
    categories["office"] = [("office", None)]

    counts = pd.DataFrame({"camera_id": cameras["camera_id"].values})
    for category, tag_list in categories.items():
        lines = ["[out:json][timeout:180];", "("]
        for key, value in tag_list:
            if value is None:
                lines.append(f'  nwr["{key}"]({bbox});')
            else:
                lines.append(f'  nwr["{key}"="{value}"]({bbox});')
        lines.append(");")
        lines.append("out center;")
        content = run_overpass("\n".join(lines), label=f"OSM {category}")
        time.sleep(1)

        if content is None:
            print(f"  no OSM data for {category}; leaving n_{category} empty")
            counts[f"n_{category}"] = np.nan
            continue

        points = [element_point(element) for element in content["elements"]]
        points = np.array([p for p in points if p is not None], dtype=float).reshape(-1, 2)
        column = []
        for index, camera in cameras.iterrows():
            if len(points) == 0:
                column.append(0)
                continue
            distances_km = haversine_km(camera["lat"], camera["lon"], points[:, 0], points[:, 1])
            column.append(int((distances_km * 1000 <= config.OSM_RADIUS_METERS).sum()))
        counts[f"n_{category}"] = column
        print(f"  {category}: {len(points)} places in the camera area")
    return counts


def distance_to_line_meters(lat, lon, line_lats, line_lons):
    """Shortest distance from a point to a polyline, on a flat local map (fine below 1 km)."""
    x = (np.asarray(line_lons) - lon) * METERS_PER_DEGREE * math.cos(math.radians(lat))
    y = (np.asarray(line_lats) - lat) * METERS_PER_DEGREE
    if len(x) == 1:
        return float(np.hypot(x[0], y[0]))
    x0, y0 = x[:-1], y[:-1]
    dx, dy = x[1:] - x0, y[1:] - y0
    length_squared = dx * dx + dy * dy
    safe_length = np.where(length_squared > 0, length_squared, 1.0)
    t = np.clip(-(x0 * dx + y0 * dy) / safe_length, 0, 1)
    t = np.where(length_squared > 0, t, 0)
    return float(np.min(np.hypot(x0 + t * dx, y0 + t * dy)))


def road_types_at_cameras(cameras):
    """The biggest road within ROAD_RADIUS_METERS of each camera, and its lane count."""
    rows = []
    for start in range(0, len(cameras), ROAD_BATCH_SIZE):
        batch = cameras.iloc[start:start + ROAD_BATCH_SIZE]
        lines = ["[out:json][timeout:180];", "("]
        for index, camera in batch.iterrows():
            lines.append(f'  way(around:{ROAD_RADIUS_METERS},{camera["lat"]},{camera["lon"]})["highway"];')
        lines.append(");")
        lines.append("out tags geom;")
        content = run_overpass("\n".join(lines), label=f"OSM roads {start + 1}-{start + len(batch)}")
        time.sleep(1)

        ways = [] if content is None else [e for e in content["elements"] if e.get("geometry")]
        if content is None:
            print(f"  no road data for cameras {start + 1}-{start + len(batch)}")

        for index, camera in batch.iterrows():
            best_road_type = None
            best_road_rank = -1
            road_lanes = np.nan
            for way in ways:
                tags = way.get("tags", {})
                if "highway" not in tags:
                    continue
                line_lats = [node["lat"] for node in way["geometry"] if node]
                line_lons = [node["lon"] for node in way["geometry"] if node]
                if len(line_lats) == 0:
                    continue
                # +1 m so roads exactly at the 40 m edge still count, like Overpass "around"
                if distance_to_line_meters(camera["lat"], camera["lon"], line_lats, line_lons) > ROAD_RADIUS_METERS + 1:
                    continue
                road_type = tags["highway"].replace("_link", "")
                rank = ROAD_RANK.get(road_type, -1)
                if rank > best_road_rank:
                    best_road_rank = rank
                    best_road_type = road_type
                    road_lanes = pd.to_numeric(tags.get("lanes"), errors="coerce")
            rows.append({
                "camera_id": camera["camera_id"],
                "road_type": best_road_type if best_road_type is not None else "unknown",
                "road_rank": best_road_rank,
                "road_lanes": road_lanes,
            })
        print(f"  OSM roads: {min(start + ROAD_BATCH_SIZE, len(cameras))}/{len(cameras)} cameras")
    return pd.DataFrame(rows)


def collect_rail_stations():
    """All BTS / MRT / ARL / train stations in the Bangkok area (one query)."""
    query = """
    [out:json][timeout:90];
    (
      node["railway"="station"](13.45,100.25,14.10,100.95);
      node["railway"="halt"](13.45,100.25,14.10,100.95);
      node["public_transport"="station"]["subway"="yes"](13.45,100.25,14.10,100.95);
    );
    out;
    """
    content = run_overpass(query, label="OSM rail stations")
    if content is None:
        return None
    rows = []
    for element in content["elements"]:
        rows.append({
            "station_name": element.get("tags", {}).get("name:en", element.get("tags", {}).get("name")),
            "lat": element["lat"],
            "lon": element["lon"],
        })
    stations = pd.DataFrame(rows).drop_duplicates(subset=["lat", "lon"])
    print(f"  {len(stations)} rail stations found")
    return stations


def collect_osm_features(cameras):
    places = count_places_near_cameras(cameras)
    roads = road_types_at_cameras(cameras)
    osm = pd.merge(places, roads, on="camera_id", how="left")

    stations = collect_rail_stations()
    if stations is not None and len(stations) > 0:
        nearest_km = []
        nearest_name = []
        for index, camera in cameras.iterrows():
            distances = haversine_km(camera["lat"], camera["lon"], stations["lat"], stations["lon"])
            best = int(np.argmin(distances.values))
            nearest_km.append(float(distances.iloc[best]))
            nearest_name.append(stations.iloc[best]["station_name"])
        distance_table = pd.DataFrame({
            "camera_id": cameras["camera_id"],
            "nearest_rail_station": nearest_name,
            "rail_station_km": nearest_km,
        })
        osm = pd.merge(osm, distance_table, on="camera_id", how="left")
    return osm


# %% [markdown]
# ## 2.6 Traffic lights (OpenStreetMap Overpass API)
# Bangkok does not publish a list of its traffic lights, so we take every node tagged
# highway=traffic_signals in OpenStreetMap around the cameras. For each camera we save the
# distance to the nearest mapped traffic light and how many are within 100 m.
#
# OpenStreetMap is volunteer-mapped and incomplete here: only about 20 of the 51
# intersection cameras have a mapped light within 100 m, so "no light mapped" does not
# prove there is no light.

# %%
TRAFFIC_SIGNALS_CSV = os.path.join(config.DATA_DIR, "traffic_signals.csv")
CAMERA_SIGNALS_CSV = os.path.join(config.DATA_DIR, "camera_signals.csv")
SIGNAL_RADIUS_METERS = 100


def collect_traffic_signals(cameras):
    bbox = area_around_cameras(cameras, 1000)
    query = f'[out:json][timeout:120];node["highway"="traffic_signals"]({bbox});out;'
    content = run_overpass(query, label="OSM traffic signals")
    if content is None:
        print("  no traffic-signal data")
        return None, None

    signals = pd.DataFrame([{
        "osm_id": element["id"],
        "lat": element["lat"],
        "lon": element["lon"],
        "name": element.get("tags", {}).get("name", ""),
    } for element in content["elements"]])
    print(f"  {len(signals)} traffic lights in the camera area")

    rows = []
    for _, camera in cameras.iterrows():
        distances_m = haversine_km(camera["lat"], camera["lon"], signals["lat"], signals["lon"]) * 1000
        rows.append({
            "camera_id": camera["camera_id"],
            "nearest_signal_m": round(float(distances_m.min()), 1),
            f"signals_within_{SIGNAL_RADIUS_METERS}m": int((distances_m <= SIGNAL_RADIUS_METERS).sum()),
        })
    per_camera = pd.DataFrame(rows)
    per_camera["has_signal_nearby"] = per_camera[f"signals_within_{SIGNAL_RADIUS_METERS}m"] > 0
    print(f"  cameras with a mapped traffic light within {SIGNAL_RADIUS_METERS} m: "
          f"{int(per_camera['has_signal_nearby'].sum())} of {len(per_camera)}")
    return signals, per_camera


def save_traffic_signals(cameras):
    signals, per_camera = collect_traffic_signals(cameras)
    if signals is not None:
        signals.to_csv(TRAFFIC_SIGNALS_CSV, index=False, encoding="utf-8")
        per_camera.to_csv(CAMERA_SIGNALS_CSV, index=False)


# %% [markdown]
# ## Run everything

# %%
def main():
    cameras = load_cameras()
    cameras = assign_grid_cells(cameras)
    start_date, end_date = get_date_range()
    print(f"{len(cameras)} cameras, dates {start_date} to {end_date}")

    print("2.1 Weather...")
    weather, sun = collect_weather(cameras, start_date, end_date)
    weather.to_csv(WEATHER_CSV, index=False)
    sun.to_csv(SUN_CSV, index=False)

    print("2.2 Modelled air quality...")
    air_model = collect_air_quality_model(cameras, start_date, end_date)
    air_model.to_csv(AIR_MODEL_CSV, index=False)

    print("2.3 Air4Thai measured PM2.5...")
    stations, pm25 = collect_air4thai(cameras, start_date, end_date)
    if stations is not None and len(stations) > 0:
        stations.to_csv(AIR4THAI_STATIONS_CSV, index=False)
        cameras = link_cameras_to_stations(cameras, stations)
    if pm25 is not None:
        pm25.to_csv(AIR4THAI_PM25_CSV, index=False)

    print("2.4 Holidays...")
    holidays_table = collect_holidays(start_date, end_date)
    holidays_table.to_csv(HOLIDAYS_CSV, index=False)
    print(holidays_table)

    print("2.5 OpenStreetMap features...")
    osm = collect_osm_features(cameras)
    osm.to_csv(OSM_CSV, index=False)

    print("2.6 Traffic lights (OpenStreetMap)...")
    save_traffic_signals(cameras)

    cameras.to_csv(CAMERA_GRID_CSV, index=False)
    print("Done. Files saved in", config.DATA_DIR)


if __name__ == "__main__":
    import sys
    if "--signals-only" in sys.argv:
        # Only part 2.6, keeping everything else Step 2 already downloaded
        print("2.6 Traffic lights (OpenStreetMap)...")
        save_traffic_signals(load_cameras())
    else:
        main()
