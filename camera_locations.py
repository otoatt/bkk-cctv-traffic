# %% [markdown]
# # Camera locations
# The image dataset has no location file, so we build `data/cameras.csv` ourselves.
#
# 1. **BMA Traffic camera list**: the map page of bmatraffic.com has a JavaScript
#    array with id, name, latitude and longitude of every live camera. Our folder
#    names are BMA camera ids, so most cameras match directly.
# 2. **Same junction**: some cameras have been removed from the live list, but
#    another camera at the same junction is still listed. We matched these by
#    the Thai name in the file name and checked each pair by hand.
# 3. **Geocoding**: the rest are looked up with OpenStreetMap Nominatim using the
#    place in the file name (a hospital, school, soi or junction), or with the
#    Overpass API for the point where two named roads cross.
#
# The `location_source` column records which method gave each location.
#
# Run this after Step 1 and before Step 2: `python camera_locations.py`

# %%
import os
import re
import time

import pandas as pd
import requests

import config

config.make_output_folders()

CAMERAS_CSV = os.path.join(config.DATA_DIR, "cameras.csv")
BMA_CAMERAS_CSV = os.path.join(config.DATA_DIR, "bma_camera_list.csv")

BMA_MAP_URL = "http://www.bmatraffic.com/index.aspx"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"

# Nominatim asks for a clear User-Agent and at most 1 request per second
OSM_HEADERS = {"User-Agent": "bkk-cctv-student-project/1.0 (2190513 Data Science course)"}
BANGKOK_VIEWBOX = "100.3,14.0,100.95,13.5"   # lon_min, lat_max, lon_max, lat_min

# Cameras missing from the live BMA list -> a listed camera at the same place.
# Checked by reading both names (and the direction of traffic in the file name).
SAME_PLACE_AS_BMA_CAMERA = {
    "18": "20",       # แยกสะพานแดง ด้านถนนทหาร
    "194": "195",     # สะพานลอยใกล้ปากซอยคอนแวนต์
    "206": "207",     # สะพานลอยใกล้ซอยนราธิวาสราชนครินทร์
    "212": "1793",    # สะพานลอยใกล้บิ๊กซีรัชดา
    "230": "229",     # ปากซอยระนอง 2 ถนนพระรามที่ 5
    "569": "1423",    # แยก จ.ป.ร.
    "619": "1581",    # ทางแยกอังรีดูนังค์
    "1063": "233",    # ตรงข้ามพระตำหนักจิตรลดารโหฐาน
    "1071": "1107",   # แยกกำแพงเพชร ถนนพหลโยธิน
    "1361": "70",     # หน้าธนาคารแห่งประเทศไทย ถนนสามเสน
}

# Search text for the other cameras, written from the place in the file name.
# Where the file name was ambiguous we used the direction of traffic, e.g.
# 178/179 film traffic between Saphan Khwai and Victory Monument, which is
# Phahonyothin Road in front of Phyathai 2 Hospital.
GEOCODE_QUERIES = {
    "32": "ถนนเทอดไท บางยี่เรือ",
    "68": "แยกวรจักร",
    "82": "ซอยราชปรารภ 3",
    "150": "โรงเรียนสามเสนวิทยาลัย",
    "178": "โรงพยาบาลพญาไท 2",
    "179": "โรงพยาบาลพญาไท 2",
    "196": "แม็คโคร สาทร",
    "228": "โรงพยาบาลกลาง",
    "250": "ซอยเพชรบุรี 38",
    "251": "วัดดิสหงษาราม",
    "256": "ซอยเพชรบุรี 27",
    "370": "แยกเทเวศร์",
    "371": "แยกเทเวศร์",
    "411": "ถนนพระอาทิตย์",
    "412": "ถนนพระอาทิตย์",
    "413": "ถนนตะนาว",
    "414": "สะพานพระพุทธยอดฟ้า",
    "432": "แยกสามย่าน",
    "500": "แยกมิตรสัมพันธ์",
    "542": "แยกหลังสวน",
    "556": "Vajira Hospital",
    "576": "แยกบางลำพู",
    "938": "แยกรามคำแหง",
    "1060": "โรงเรียนสายปัญญา",
    "1362": "แยกสามเสน",
    "1589": "แยกแม้นศรี",
    "1804": "ซอยอ่อนนุช 33",
}

# Junctions that Nominatim does not know by name: the point where two roads cross
ROAD_INTERSECTIONS = {
    "75": ("นราธิวาสราชนครินทร์", "รัชดาภิเษก"),   # แยกรัชดา-นราธิวาส
}


# %% [markdown]
# ## Names from the file names
# Files look like `11_<place>_<direction>_20260825_061508.jpg`, with spaces
# replaced by dashes. We keep the place and direction as the camera name.

# %%
def names_from_files(dataset_dir):
    rows = []
    for camera_id in sorted(os.listdir(dataset_dir)):
        folder = os.path.join(dataset_dir, camera_id)
        if not os.path.isdir(folder):
            continue
        files = sorted(f for f in os.listdir(folder) if f.lower().endswith(".jpg"))
        if len(files) == 0:
            continue

        parts = files[0].split("_")
        place = parts[1].replace("-", " ") if len(parts) > 1 else camera_id
        direction = parts[2].replace("-", " ") if len(parts) > 4 else ""
        rows.append({"camera_id": camera_id, "camera_name": place, "direction": direction})
    return pd.DataFrame(rows)


# %% [markdown]
# ## 1. BMA Traffic camera list

# %%
def scrape_bma_cameras():
    response = requests.get(BMA_MAP_URL, headers=config.REQUEST_HEADERS, timeout=60)
    response.raise_for_status()
    html = response.content.decode("utf-8", errors="ignore")

    # Each camera is one JavaScript array:
    # ['603','BR-05-01 แยกสีลม-นราธิวาส','Silom-Naradhiwas Intersection','แยกสีลม-นราธิวาส','From Surasak Intersection',13.7262,100.52797,'10.104.101.29','pin-right.png'],
    pattern = r"\['(\d+)','([^']*)','([^']*)','([^']*)','([^']*)',(\d+\.\d+),(\d+\.\d+)"
    rows = []
    for match in re.findall(pattern, html):
        rows.append({
            "bma_id": match[0],
            "bma_name_th": match[1],
            "bma_name_en": match[2],
            "lat": float(match[5]),
            "lon": float(match[6]),
        })
    cameras = pd.DataFrame(rows).drop_duplicates(subset="bma_id")
    print(f"BMA camera list: {len(cameras)} cameras")
    return cameras


# %% [markdown]
# ## 3. Geocoding with OpenStreetMap

# %%
def geocode(query):
    params = {
        "q": query, "format": "json", "limit": 1,
        "viewbox": BANGKOK_VIEWBOX, "bounded": 1,
    }
    response = requests.get(NOMINATIM_URL, params=params, headers=OSM_HEADERS, timeout=60)
    time.sleep(1.1)
    results = response.json()
    if len(results) == 0:
        return None
    return float(results[0]["lat"]), float(results[0]["lon"])


def road_intersection(road_a, road_b):
    query = f"""[out:json][timeout:60];
area["name:en"="Bangkok"]["admin_level"="4"]->.bkk;
way(area.bkk)["highway"]["name"~"{road_a}"]->.a;
way(area.bkk)["highway"]["name"~"{road_b}"]->.b;
node(w.a)->.na;
node(w.b)->.nb;
node.na.nb;
out;"""
    response = requests.post(OVERPASS_URL, data={"data": query}, headers=OSM_HEADERS, timeout=120)
    nodes = response.json()["elements"]
    if len(nodes) == 0:
        return None
    # A big junction has several shared nodes, use their centre
    lat = sum(node["lat"] for node in nodes) / len(nodes)
    lon = sum(node["lon"] for node in nodes) / len(nodes)
    return lat, lon


# %% [markdown]
# ## Put it together

# %%
def build_camera_locations():
    cameras = names_from_files(config.DATASET_DIR)
    bma = scrape_bma_cameras()
    bma.to_csv(BMA_CAMERAS_CSV, index=False)
    bma_by_id = bma.set_index("bma_id")

    rows = []
    for _, camera in cameras.iterrows():
        camera_id = camera["camera_id"]
        row = camera.to_dict()
        row["name_en"] = ""
        row["lat"] = None
        row["lon"] = None
        row["location_source"] = "missing"

        if camera_id in bma_by_id.index:
            match = bma_by_id.loc[camera_id]
            row["lat"], row["lon"] = match["lat"], match["lon"]
            row["name_en"] = match["bma_name_en"] if match["bma_name_en"] != "-" else ""
            row["location_source"] = "bma_id"

        elif SAME_PLACE_AS_BMA_CAMERA.get(camera_id) in bma_by_id.index:
            match = bma_by_id.loc[SAME_PLACE_AS_BMA_CAMERA[camera_id]]
            row["lat"], row["lon"] = match["lat"], match["lon"]
            row["name_en"] = match["bma_name_en"] if match["bma_name_en"] != "-" else ""
            row["location_source"] = "bma_same_place"

        elif camera_id in ROAD_INTERSECTIONS:
            point = road_intersection(*ROAD_INTERSECTIONS[camera_id])
            if point is not None:
                row["lat"], row["lon"] = point
                row["location_source"] = "osm_intersection"

        elif camera_id in GEOCODE_QUERIES:
            point = geocode(GEOCODE_QUERIES[camera_id])
            if point is not None:
                row["lat"], row["lon"] = point
                row["location_source"] = "osm_geocode"

        rows.append(row)

    table = pd.DataFrame(rows)
    table["lat"] = pd.to_numeric(table["lat"]).round(6)
    table["lon"] = pd.to_numeric(table["lon"]).round(6)
    return table


def main():
    cameras = build_camera_locations()
    print(cameras["location_source"].value_counts())
    missing = cameras[cameras["lat"].isna()]
    if len(missing) > 0:
        print("No location for:", list(missing["camera_id"]), "- fill in lat/lon by hand")
    cameras.to_csv(CAMERAS_CSV, index=False)
    print("Saved", CAMERAS_CSV)


if __name__ == "__main__":
    main()
