# %% [markdown]
# # Google colours of the camera's own road only (main-road cameras)
# data/google_typical_traffic.csv uses every coloured road within 75 m of a camera, so side streets
# are mixed in. Here we keep only the colours along the road the camera is on.
#
# - The colours come from the map pictures saved by scrape_google_traffic.py (no new scraping).
# - The shape of the road comes from OpenStreetMap (data/osm_cache). A map pixel belongs to the camera's
#   road when it is at most 35 m from the middle of that road and no other main road is closer.
# - Both directions of the road are kept.
# - Intersections are left out, because several roads meet there.
#
# Run: `python -X utf8 google_own_road.py`

# %%
import glob
import os

import numpy as np
import pandas as pd

import analyse_google_match
import config
import scrape_google_traffic as google_maps
from camera_location_type import MAIN_ROADS, load_cached_roads

OUTPUT_CSV = os.path.join(config.DATA_DIR, "google_typical_own_road.csv")
ROAD_WIDTH_METERS = 35        # Google draws the two directions about 25 m beside the middle of the road
MAX_METERS_TO_ROAD = 40       # further away than this, the saved camera location is not on its road

# The closest road on the map is not always the right one (expressways above, parallel roads).
# These come from the camera names.
ROAD_OF_CAMERA = {
    "11": ["Ratchawithi Road"], "141": ["Vibhavadi Rangsit Road"], "186": ["Ratchadaphisek Road"],
    "176": ["Phahon Yothin Road"], "177": ["Phahon Yothin Road"], "1070": ["Phahon Yothin Road"],
    "194": ["Sathon Nuea Road", "Sathon Tai Road"],      # two sides of the same road
}
ROAD_UNKNOWN = {"414"}        # "under Memorial Bridge": Google shows the bridge above it


# %% [markdown]
# ## Which map pixels are the camera's own road?

# %%
def load_saved_maps():
    maps, times = {}, None
    for path in sorted(glob.glob(os.path.join(google_maps.CACHE_DIR, "view_?.npz"))):
        with np.load(path) as saved:
            times = [str(time) for time in saved["times"]]
            assert len(saved["patches"]) == len(times), f"{path} is not finished"
            for index, camera_id in enumerate(saved["ids"]):
                maps[str(camera_id)] = saved["patches"][:, index]
    return maps, times


def load_main_roads():
    roads = []
    for way in load_cached_roads():
        if way["tags"]["highway"].replace("_link", "") in MAIN_ROADS:
            line = np.array([google_maps.world_pixel(node["lat"], node["lon"]) for node in way["geometry"] if node])
            roads.append((way["tags"].get("name:en") or way["tags"].get("name"), line))
    return roads


def meters_to_line(points, line):
    best = np.full(len(points), np.inf)
    for start, end in zip(line[:-1], line[1:]):
        step = end - start
        along = np.clip((points - start) @ step / max((step ** 2).sum(), 1e-9), 0, 1)
        best = np.minimum(best, np.hypot(*(points - start - along[:, None] * step).T))
    return best * google_maps.meters_per_pixel()


def own_road_pixels(camera, roads, radius, width=ROAD_WIDTH_METERS):
    """Returns (road names, which pixels are on them), or (None, None) if we do not know the road."""
    centre = np.array(google_maps.world_pixel(camera.lat, camera.lon))
    distance, closest = min((meters_to_line(centre[None], line)[0], name) for name, line in roads if name)
    if distance > MAX_METERS_TO_ROAD or camera.camera_id in ROAD_UNKNOWN:
        return None, None
    names = ROAD_OF_CAMERA.get(camera.camera_id, [closest])
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    points = centre + np.column_stack([xx.ravel(), yy.ravel()])
    own = np.min([meters_to_line(points, line) for name, line in roads if name in names], axis=0)
    other = np.min([meters_to_line(points, line) for name, line in roads if name not in names], axis=0)
    near_camera = np.hypot(xx, yy) * google_maps.meters_per_pixel() <= google_maps.RADIUS_METERS
    return names, near_camera & ((own <= width) & (own <= other)).reshape(near_camera.shape)


# %% [markdown]
# ## Count the colours

# %%
def build_table(width=ROAD_WIDTH_METERS, show=True):
    maps, times = load_saved_maps()
    roads = load_main_roads()
    cameras = pd.read_csv(os.path.join(config.DATA_DIR, "cameras.csv"), dtype={"camera_id": str})
    locations = pd.read_csv(os.path.join(config.DATA_DIR, "camera_location_type.csv"), dtype={"camera_id": str})
    main_road_ids = locations.loc[locations["location_type"] == "Normal road", "camera_id"]
    key = pd.DataFrame([time.rsplit(" ", 1) for time in times], columns=["day", "minutes"])

    tables, left_out, shares = [], [], []
    for camera in cameras[cameras["camera_id"].isin(main_road_ids)].itertuples():
        colours = maps[camera.camera_id]
        names, pixels = own_road_pixels(camera, roads, colours.shape[1] // 2, width)
        if pixels is not None:
            pixels &= ~(colours >= 3).all(axis=0)       # always red: an icon, not traffic
        if pixels is None or (colours[:, pixels] > 0).sum(axis=1).min() == 0:
            left_out.append(camera.camera_id)
            continue
        near = google_maps.RADIUS_METERS / google_maps.meters_per_pixel()
        yy, xx = np.mgrid[:colours.shape[1], :colours.shape[2]] - colours.shape[1] // 2
        before = (np.hypot(xx, yy) <= near) & ~(colours >= 3).all(axis=0)
        shares.append((colours[:, pixels] > 0).sum() / (colours[:, before] > 0).sum())

        counts = np.stack([(colours[:, pixels] == level).sum(axis=1) for level in (1, 2, 3, 4)], axis=1)
        total = counts.sum(axis=1)
        table = pd.DataFrame({
            "day": key["day"], "time": [google_maps.clock(int(m)) for m in key["minutes"]],
            "camera_id": camera.camera_id, "camera_name": camera.camera_name, "road": " / ".join(names),
            "traffic": np.array(google_maps.LEVELS)[counts.argmax(axis=1)],
            "congestion": (counts @ [1, 2, 3, 4] / total).round(2)})
        for index, level in enumerate(google_maps.LEVELS):
            table["pct_" + level.lower().replace(" ", "_")] = (100 * counts[:, index] / total).round(1)
        tables.append(table)
    if show:
        print(f"{len(tables)} cameras kept, {len(left_out)} left out: {', '.join(left_out)}")
        print(f"Cameras where 95% or more of the old colours were already the own road: "
              f"{sum(share >= 0.95 for share in shares)} of {len(shares)}")
    return pd.concat(tables, ignore_index=True)


# %% [markdown]
# ## Does it match the cameras better?

# %%
def compare(matched, table, rng):
    both = matched.merge(table[["day", "time", "camera_id", "congestion"]], on=["day", "time", "camera_id"],
                         suffixes=("_all_roads", "_own_road"))
    rows = []
    for hours_used, part in [("whole day", both), ("daylight", both[both["hour"].dt.hour < 18])]:
        hourly = part.groupby(["hour", "camera_id"])[["vehicles_level", "occupancy_level", "congestion_all_roads",
                                                      "congestion_own_road"]].mean().unstack()
        old, new = hourly["congestion_all_roads"], hourly["congestion_own_road"]
        for measure in ["vehicles", "occupancy"]:
            level = hourly[f"{measure}_level"]
            match = lambda google, pick: np.corrcoef(np.nanmean(level.values[:, pick], axis=1),
                                                     np.nanmean(google.values[:, pick], axis=1))[0, 1]
            everyone = np.arange(level.shape[1])
            change = [match(new, pick) - match(old, pick)
                      for pick in (rng.choice(everyone, len(everyone)) for _ in range(2000))]
            rows.append({"hours": hours_used, "measure": measure, "cameras": len(everyone),
                         "all_roads_75m": match(old, everyone), "own_road": match(new, everyone),
                         "change_low": np.percentile(change, 2.5), "change_high": np.percentile(change, 97.5),
                         "one_camera_all_roads": level.corrwith(old).mean(), "one_camera_own_road": level.corrwith(new).mean()})
    return pd.DataFrame(rows).round(2)


def main():
    table = build_table()
    table.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"Saved {len(table):,} rows to {OUTPUT_CSV}")
    print(table["traffic"].value_counts().to_string(), "\n")

    matched = analyse_google_match.load_matched()
    rng = np.random.default_rng(0)
    print(compare(matched, table, rng).to_string(index=False))
    print("\nSame test with a narrower and a wider road:")
    for width in (25, 50):
        print(width, "m\n", compare(matched, build_table(width, show=False), rng).to_string(index=False))


if __name__ == "__main__":
    main()
