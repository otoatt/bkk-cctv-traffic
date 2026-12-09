# %% [markdown]
# # Does our outside data change how well the cameras match Google?
# The main result is the match between the cameras and Google's typical traffic (analyse_by_type.py).
# Here we measure the same match again for different conditions, using the data we collected ourselves:
# - **Rain** (Open-Meteo): dry hours and rainy hours
# - **Daylight** (Open-Meteo sunset times): the whole day and only before dark
# - **Road type** (OpenStreetMap): primary roads and secondary roads
# - **Traffic lights** (OpenStreetMap): intersections with and without a light on the map
# - **Nearby places** (OpenStreetMap): cameras near a place (within 500 m) and cameras that are not
#
# Run after analyse_by_type.py: `python -X utf8 analyse_external.py`

# %%
import os

import numpy as np
import pandas as pd

import analyse_by_type
import config
from analyse_own_road import correlation

MATCHES_CSV = os.path.join(analyse_by_type.RESULTS_DIR, "external_matches.csv")
GAPS_CSV = os.path.join(analyse_by_type.RESULTS_DIR, "external_gaps.csv")
COLOURS_CSV = os.path.join(analyse_by_type.RESULTS_DIR, "google_colours.csv")
PLACES_CSV = os.path.join(analyse_by_type.RESULTS_DIR, "external_places.csv")
HOURLY_CSV = os.path.join(config.DATA_DIR, "variants", f"rfdetr_{config.CONFIDENCE:.2f}", "analysis_hourly.csv")

RAINY_MM = 0.1            # an hour is rainy when the cameras get at least this much rain on average
DARK_FROM_HOUR = 18       # the sun sets at about 18:30, so 06:00-17:59 is daylight
LEVEL = {"full": "occupancy_level", "vehicles": "vehicles_level"}
PLACES = {"n_school": "Schools", "n_hospital": "Hospitals", "n_mall": "Malls", "n_market": "Markets",
          "n_restaurant": "Restaurants and cafes", "n_temple": "Temples", "n_bus_stop": "Bus stops",
          "n_fuel": "Petrol stations", "n_office": "Offices"}
MIN_PICTURES = 20         # a camera needs this many pictures with each Google colour
MIN_CAMERAS = 10          # both groups need this many cameras
BOOTSTRAP_ROUNDS = 2000


# %%
def load():
    google = pd.read_csv(analyse_by_type.GOOGLE_CSV, dtype={"camera_id": str}, encoding="utf-8-sig")
    matched = analyse_by_type.load(google)
    rain = pd.read_csv(HOURLY_CSV, dtype={"camera_id": str}, parse_dates=["timestamp_hour"],
                       usecols=["camera_id", "timestamp_hour", "precipitation"]).rename(columns={"timestamp_hour": "hour"})
    osm = pd.read_csv(os.path.join(config.DATA_DIR, "osm_features.csv"), dtype={"camera_id": str})
    lights = pd.read_csv(os.path.join(config.DATA_DIR, "camera_signals.csv"), dtype={"camera_id": str})
    matched = matched.merge(rain, on=["camera_id", "hour"], how="left", validate="many_to_one")
    matched = matched.merge(osm[["camera_id", "road_type"]], on="camera_id", how="left", validate="many_to_one")
    matched = matched.merge(lights[["camera_id", "has_signal_nearby"]], on="camera_id", how="left", validate="many_to_one")
    matched["rainy"] = matched["hour"].map(matched.groupby("hour")["precipitation"].mean()) >= RAINY_MM
    matched["daylight"] = matched["hour"].dt.hour < DARK_FROM_HOUR
    return matched, osm


def tables(part, measure):
    """One row per hour and one column per camera: the cameras' level and Google's congestion."""
    hourly = part.groupby(["hour", "camera_id"])[[LEVEL[measure], "congestion"]].mean().unstack()
    return hourly[LEVEL[measure]], hourly["congestion"]


# %% [markdown]
# ## Measure the match in two groups
# The 95% range comes from picking the cameras again at random 2,000 times.
# When both groups have the same cameras, each round picks the same cameras for both.

# %%
def compare(factor, kind, measure, groups, same_cameras, rng):
    rows, rounds = [], {}
    picks = None
    for name, part in groups.items():
        level, google = (table.values for table in tables(part, measure))
        if picks is None or not same_cameras:
            picks = rng.integers(0, level.shape[1], (BOOTSTRAP_ROUNDS, level.shape[1]))
        rounds[name] = np.array([correlation(level[:, pick], google[:, pick]) for pick in picks])
        low, high = np.nanpercentile(rounds[name], [2.5, 97.5])
        rows.append({"factor": factor, "location_type": kind, "measure": measure, "group": name, "match": correlation(level, google),
                     "low": low, "high": high, "cameras": level.shape[1], "hours": level.shape[0]})
    first, second = groups
    low, high = np.nanpercentile(rounds[second] - rounds[first], [2.5, 97.5])
    gap = {"factor": factor, "location_type": kind, "measure": measure, "comparison": f"{second} minus {first}",
           "gap": rows[1]["match"] - rows[0]["match"], "low": low, "high": high, "clear": bool(low > 0 or high < 0)}
    return rows, gap


# %% [markdown]
# ## Are the pictures fuller when Google's road is yellow or red?
# The same cameras in both groups: the ones with enough pictures of each.

# %%
def google_colours(matched, rng):
    rows = []
    for kind in analyse_by_type.TYPES:
        part = matched[matched["location_type"] == kind]
        slow = (part["not_green"] > 0).rename("slow")
        counts = part.groupby(["camera_id", slow]).size().unstack(fill_value=0)
        cameras = counts[counts.min(axis=1) >= MIN_PICTURES].index
        means = part[part["camera_id"].isin(cameras)].groupby(["camera_id", slow])["full"].mean().unstack()
        gap = (means[True] - means[False]).values
        low, high = np.percentile([rng.choice(gap, len(gap)).mean() for _ in range(BOOTSTRAP_ROUNDS)], [2.5, 97.5])
        rows.append({"location_type": kind, "cameras": len(cameras), "green": means[False].mean(), "slow": means[True].mean(),
                     "gap": gap.mean(), "low": low, "high": high, "cameras_fuller": int((gap > 0).sum())})
    return pd.DataFrame(rows).round(2)


def main():
    rng = np.random.default_rng(0)
    matched, osm = load()
    rows, gaps = [], []

    def add(*arguments):
        new_rows, gap = compare(*arguments, rng)
        rows.extend(new_rows)
        gaps.append(gap)

    for kind in analyse_by_type.TYPES:
        part = matched[matched["location_type"] == kind]
        add("rain", kind, "full", {"Dry hours": part[~part["rainy"]], "Rainy hours": part[part["rainy"]]}, True)
        for measure in LEVEL:
            add("daylight", kind, measure, {"Whole day": part, "Daylight only": part[part["daylight"]]}, True)
        add("road", kind, "full", {"Secondary roads": part[part["road_type"] == "secondary"],
                                   "Primary roads": part[part["road_type"] == "primary"]}, False)
    part = matched[matched["location_type"] == "Intersection"]
    near_light = part["has_signal_nearby"] == True
    add("light", "Intersection", "full", {"No light on the map": part[~near_light], "Light on the map": part[near_light]}, False)
    add("type", "All", "full", {"Intersection": matched[matched["location_type"] == "Intersection"],
                                "Main road": matched[matched["location_type"] == "Main road"]}, False)

    places = []
    number_nearby = osm.set_index("camera_id")
    for column, name in PLACES.items():
        near = matched["camera_id"].map(number_nearby[column]) > 0
        groups = {"Not near": matched[~near], "Near": matched[near]}
        far_cameras, near_cameras = (group["camera_id"].nunique() for group in groups.values())
        if min(far_cameras, near_cameras) < MIN_CAMERAS:
            continue
        (far, close), gap = compare("place", name, "full", groups, False, rng)
        places.append({"place": name, "near": close["match"], "far": far["match"], "near_cameras": near_cameras,
                       "far_cameras": far_cameras, "low": gap["low"], "high": gap["high"], "clear": gap["clear"]})
    places = pd.DataFrame(places)

    colours = google_colours(matched, rng)
    colours.to_csv(COLOURS_CSV, index=False, encoding="utf-8-sig")
    print(colours.to_string(), "\n")

    rows, gaps = pd.DataFrame(rows).round(3), pd.DataFrame(gaps).round(3)
    rows.to_csv(MATCHES_CSV, index=False, encoding="utf-8-sig")
    gaps.to_csv(GAPS_CSV, index=False, encoding="utf-8-sig")
    places.round(3).to_csv(PLACES_CSV, index=False, encoding="utf-8-sig")
    print(rows.to_string(), gaps.to_string(), places.to_string(), sep="\n\n")


if __name__ == "__main__":
    main()
