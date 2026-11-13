# %% [markdown]
# # Camera location type: intersection or normal road
# Splits the 100 cameras into cameras that film an **intersection** and cameras
# that film a **normal road stretch** (footbridges, in front of buildings,
# along a road, side-street entrances).
#
# 1. **Camera name** (main rule). The names come from the image file names.
#    Thai "แยก" / "ทางแยก" / "จุดตัด" (intersection), "วงเวียน" (roundabout) or
#    English "Intersection" / "Junction" mean the camera is at an intersection.
# 2. **Checked by hand**: a few names that do not use those words (see
#    MANUAL_DECISIONS).
# 3. **OpenStreetMap cross-check**: how many differently named main roads
#    (motorway ... tertiary) pass within 40 m of the camera, from the road data
#    Step 2 saved in data/osm_cache. Two or more usually means a junction, but an
#    expressway passing overhead also counts, so this is shown for checking only.
#
# Writes data/camera_location_type.csv (a new file; nothing else is changed).
# Run after Step 2:  python camera_location_type.py

# %%
import glob
import json
import os

import pandas as pd

import config
from step2_web_scraping import distance_to_line_meters

CAMERAS_CSV = os.path.join(config.DATA_DIR, "cameras.csv")
OSM_CACHE_DIR = os.path.join(config.DATA_DIR, "osm_cache")
OUTPUT_CSV = os.path.join(config.DATA_DIR, "camera_location_type.csv")

INTERSECTION_WORDS_TH = ["แยก", "จุดตัด", "วงเวียน"]
INTERSECTION_WORDS_EN = ["intersection", "junction", "juncion"]   # "Juncion" is a typo in the BMA list

# camera_id -> (location type, why)
MANUAL_DECISIONS = {
    "938": ("Intersection", "name lists two crossing roads: Ramkhamhaeng x Rama 9"),
    "915": ("Intersection", "Wongwian Yai roundabout"),
    "68": ("Intersection", "located at Worachak intersection (camera_locations.py); Luang and Worachak roads meet here"),
}

MAIN_ROADS = {"motorway", "trunk", "primary", "secondary", "tertiary"}
JUNCTION_RADIUS_METERS = 40


def location_from_name(camera):
    if camera["camera_id"] in MANUAL_DECISIONS:
        location_type, reason = MANUAL_DECISIONS[camera["camera_id"]]
        return location_type, "checked by hand: " + reason
    thai_name = str(camera.get("camera_name") or "")
    english_name = str(camera.get("name_en") or "").lower()
    for word in INTERSECTION_WORDS_TH:
        if word in thai_name:
            return "Intersection", f"name contains '{word}'"
    for word in INTERSECTION_WORDS_EN:
        if word in english_name:
            return "Intersection", f"English name contains '{word}'"
    if "สะพานลอย" in thai_name or "footbridge" in english_name:
        return "Normal road", "footbridge over the road"
    if "ปากซอย" in thai_name:
        return "Normal road", "side-street (soi) entrance on a main road"
    return "Normal road", "no intersection word in the name"


def load_cached_roads():
    """All road ways with geometry from the Overpass answers Step 2 cached."""
    ways = {}
    for path in glob.glob(os.path.join(OSM_CACHE_DIR, "*.json")):
        with open(path, encoding="utf-8") as f:
            content = json.load(f)
        for element in content.get("elements", []):
            if element.get("type") == "way" and element.get("geometry") and "highway" in element.get("tags", {}):
                ways[element["id"]] = element
    return list(ways.values())


def main_roads_near(camera, ways):
    names = set()
    for way in ways:
        tags = way["tags"]
        if tags["highway"].replace("_link", "") not in MAIN_ROADS:
            continue
        name = tags.get("name:en") or tags.get("name") or tags.get("ref")
        if not name:
            continue
        lats = [node["lat"] for node in way["geometry"] if node]
        lons = [node["lon"] for node in way["geometry"] if node]
        if distance_to_line_meters(camera["lat"], camera["lon"], lats, lons) <= JUNCTION_RADIUS_METERS:
            names.add(name)
    return sorted(names)


def main():
    cameras = pd.read_csv(CAMERAS_CSV, dtype={"camera_id": str})
    ways = load_cached_roads()
    print(f"{len(cameras)} cameras, {len(ways)} cached OSM roads")

    rows = []
    for _, camera in cameras.iterrows():
        location_type, reason = location_from_name(camera)
        roads = main_roads_near(camera, ways) if len(ways) > 0 else []
        rows.append({
            "camera_id": camera["camera_id"],
            "location_type": location_type,
            "reason": reason,
            "osm_main_roads_within_40m": len(roads),
            "osm_main_road_names": "; ".join(roads),
            "osm_says_junction": len(roads) >= 2,
        })
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    print(table["location_type"].value_counts().to_string())
    agree = (table["location_type"] == "Intersection") == table["osm_says_junction"]
    print(f"OpenStreetMap agrees for {agree.sum()} of {len(table)} cameras")
    print("Saved", OUTPUT_CSV)


if __name__ == "__main__":
    main()
