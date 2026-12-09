# %% [markdown]
# # How well do traffic cameras show Bangkok's normal traffic pattern?
# We compare the cameras with Google's typical traffic, for main roads and intersections separately.
# - **Main roads** (48 cameras): Google's colours of the road the camera is on (made by google_own_road.py)
# - **Intersections** (50 cameras): Google's colours of all roads within 75 m, because several roads meet there
#
# Camera pictures: 25-31 August 2026, RF-DETR 2XLarge at config.CONFIDENCE.
# Google's data is a typical week, not those dates, so this tests the normal weekly pattern.
#
# Run: `python -X utf8 analyse_by_type.py`

# %%
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analyse_google_match
import analyse_own_road
import config
from analyse_reliability import COLOURS, GREY, GRID, INK, LONGDO_COLOUR as GOOGLE_COLOUR

GOOGLE_CSV = os.path.join(config.DATA_DIR, "google_traffic_by_type.csv")
# Results for the dashboard, in one folder per confidence
RESULTS_DIR = os.path.join(config.DATA_DIR, f"pattern_{config.CONFIDENCE:.2f}")
CAMERAS_CSV = os.path.join(RESULTS_DIR, "camera_match_by_type.csv")
PROFILES_CSV = os.path.join(RESULTS_DIR, "pattern_profiles.csv")
MATCHES_CSV = os.path.join(RESULTS_DIR, "pattern_matches.csv")
HOURS_CSV = os.path.join(RESULTS_DIR, "match_hours.csv")
PICTURE = os.path.join(config.PROJECT_DIR, "exports", "main_roads_and_intersections_vs_google.png")
TYPES = ["Main road", "Intersection"]
AREA = {"Main road": "own road", "Intersection": "all roads within 75 m"}
BOOTSTRAP_ROUNDS = 2000


# %% [markdown]
# ## One Google table for both types

# %%
def build_google():
    own_road = pd.read_csv(analyse_own_road.OWN_ROAD_CSV, dtype={"camera_id": str}).assign(location_type="Main road")
    everything = pd.read_csv(analyse_google_match.GOOGLE_CSV, dtype={"camera_id": str})
    intersections = everything[everything["location_type"] == "Intersection"]
    google = pd.concat([own_road, intersections], ignore_index=True)
    google["google_area"] = google["location_type"].map(AREA)
    columns = ["location_type", "google_area", "day", "time", "camera_id", "camera_name", "traffic", "congestion",
               "pct_fast", "pct_medium", "pct_slow", "pct_very_slow"]
    google = google[columns]
    google.to_csv(GOOGLE_CSV, index=False, encoding="utf-8-sig")
    print(f"Saved {len(google):,} rows to {GOOGLE_CSV}")
    return google


def load(google):
    google = google.assign(not_green=100 - google["pct_fast"])     # % of the road that is yellow or red
    matched = analyse_google_match.load_matched().drop(columns=["congestion", "traffic", "location_type"])
    matched = matched.merge(google.drop(columns=["google_area"]), on=["day", "time", "camera_id"])
    matched["full"] = matched["occupancy"] * 100                    # % of the picture covered by vehicles
    return matched


# %% [markdown]
# ## Is one type better than the other?

# %%
def print_gap(matched, rng):
    print("\nMain road minus intersection, 95% range (0 inside the range = no clear difference):")
    for name, part in [("whole day", matched), ("daylight", matched[matched["hour"].dt.hour < 18])]:
        for measure in ["vehicles", "occupancy"]:
            random_matches = {}
            for kind in TYPES:
                hourly = (part[part["location_type"] == kind].groupby(["hour", "camera_id"])
                          [[f"{measure}_level", "congestion"]].mean().unstack())
                level, google = hourly[f"{measure}_level"].values, hourly["congestion"].values
                picks = [rng.integers(0, level.shape[1], level.shape[1]) for _ in range(BOOTSTRAP_ROUNDS)]
                random_matches[kind] = np.array([analyse_own_road.correlation(level[:, p], google[:, p]) for p in picks])
            low, high = np.percentile(random_matches["Main road"] - random_matches["Intersection"], [2.5, 97.5])
            print(f"  {name}, {measure}: {low:.2f} to {high:.2f}")


def by_camera(matched):
    keys = ["location_type", "camera_id", "camera_name"]
    hourly = matched.groupby(keys + ["hour"])[["vehicles", "full", "congestion", "not_green"]].mean().reset_index()
    rows = []
    for key, part in hourly.groupby(keys):
        changes = part["congestion"].std() > 0
        rows.append(dict(zip(keys, key)) | {
            "vehicles_per_picture": part["vehicles"].mean(), "google_slowest_hour_pct_slow": part["not_green"].max(),
            "match_vehicles": part["vehicles"].corr(part["congestion"]) if changes else np.nan,
            "match_full": part["full"].corr(part["congestion"]) if changes else np.nan})
    table = pd.DataFrame(rows).sort_values(["location_type", "match_vehicles"], ascending=[False, False]).round(2)
    table.to_csv(CAMERAS_CSV, index=False, encoding="utf-8-sig")
    return table


# %% [markdown]
# ## Tables for the dashboard (pattern_tab.py)

# %%
def save_dashboard_tables(matched):
    """Average day per half hour, for all cameras of a type together ("all") and for each camera."""
    clock_time = (matched["timestamp"].dt.hour + matched["timestamp"].dt.minute // 30 / 2).rename("clock")
    days = pd.Series(np.where(matched["timestamp"].dt.dayofweek < 5, "Weekdays", "Weekend"), matched.index, name="days")
    per_camera = (matched.groupby(["location_type", "camera_id", "camera_name", days, clock_time])
                  [["not_green", "vehicles", "full"]].mean().reset_index())
    together = (per_camera.groupby(["location_type", "days", "clock"])[["not_green", "vehicles", "full"]].mean()
                .reset_index().assign(camera_id="all", camera_name="All cameras"))
    pd.concat([together, per_camera]).round(2).to_csv(PROFILES_CSV, index=False, encoding="utf-8-sig")

    cameras = matched.groupby("location_type")["camera_id"].nunique()
    rows = [{"location_type": kind, "measure": measure, "match": match, "cameras": cameras[kind]}
            for (kind, measure), match in whole_day_matches(matched).items()]
    pd.DataFrame(rows).round(2).to_csv(MATCHES_CSV, index=False, encoding="utf-8-sig")
    print("Saved", PROFILES_CSV, "and", MATCHES_CSV)
    save_hours(matched)


def save_hours(matched):
    """The two numbers of every hour that the match (picture covered) is calculated from."""
    per_camera = matched.groupby(["location_type", "hour", "camera_id"])[["congestion", "occupancy_level"]].mean()
    hours = per_camera.groupby(["location_type", "hour"]).mean().rename(columns={"congestion": "google", "occupancy_level": "cameras"})
    hours.round(4).reset_index().to_csv(HOURS_CSV, index=False, encoding="utf-8-sig")
    print("Saved", HOURS_CSV)


# %% [markdown]
# ## Picture: an average weekday, in real numbers

# %%
def clock(hour):
    return f"{int(hour):02d}:{int(hour % 1 * 60):02d}"


def whole_day_matches(matched):
    matches = {}
    for kind in TYPES:
        hourly = (matched[matched["location_type"] == kind].groupby(["hour", "camera_id"])
                  [["vehicles_level", "occupancy_level", "congestion"]].mean().unstack())
        for measure, column in [("vehicles", "vehicles_level"), ("full", "occupancy_level")]:
            matches[kind, measure] = analyse_own_road.correlation(hourly[column].values, hourly["congestion"].values)
    return matches


def draw(profiles, cameras, matches, title):
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK,
                         "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY})
    figure, axes = plt.subplots(3, 2, figsize=(14, 10.8), sharex=True, sharey="row")
    figure.subplots_adjust(top=0.80, bottom=0.095, left=0.06, right=0.975, hspace=0.4, wspace=0.08)
    panels = [("not_green", "Google: how much of the road is slow (yellow or red)", "%", 5),
              ("vehicles", "Cameras: vehicles in one picture", "", 5),
              ("full", "Cameras: how much of the picture is covered by vehicles", "%", 5)]
    for column, kind in enumerate(TYPES):
        for row, (measure, heading, unit, step) in enumerate(panels):
            axis, values = axes[row, column], profiles[kind][measure]
            top = max(profiles[other][measure].max() for other in TYPES)
            colour = GOOGLE_COLOUR if row == 0 else COLOURS[kind]
            axis.axvspan(18.5, 21, color="#f2f2f2", linewidth=0)
            axis.plot(values.index + 0.25, values, color=colour, linewidth=2.2, solid_capstyle="round",
                      solid_joinstyle="round")
            peak = values.idxmax()
            axis.plot(peak + 0.25, values[peak], "o", color=colour, markersize=8, markeredgecolor="white", markeredgewidth=2)
            axis.annotate(f"Highest: {clock(peak)}–{clock(peak + 0.5)}", (peak + 0.25, values[peak]), xytext=(-9, 6),
                          textcoords="offset points", ha="right", fontsize=10.5,
                          bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
            axis.text(18.6, top * 1.14, "dark", fontsize=10, color=GREY, va="center")
            axis.set_title(heading, loc="left", fontsize=12, fontweight="bold", color=INK, pad=9)
            if (kind, measure) in matches:
                axis.set_title(f"match {matches[kind, measure]:.2f}", loc="right", fontsize=12, color=INK, pad=9)
            axis.set_xlim(6, 21)
            axis.set_ylim(0, top * 1.22)
            axis.yaxis.set_major_locator(plt.MultipleLocator(step))
            axis.yaxis.set_major_formatter(lambda value, _, unit=unit: f"{value:.0f}{unit}")
            axis.grid(axis="y", color=GRID, linewidth=1)
            axis.set_axisbelow(True)
            axis.tick_params(length=0, labelbottom=True)
            axis.tick_params(axis="x", pad=8)
            for side in ["top", "right", "left"]:
                axis.spines[side].set_visible(False)
            axis.spines["bottom"].set_color(GRID)
        left = axes[0, column].get_position().x0
        figure.text(left, 0.862, f"{kind}s", fontsize=16, fontweight="bold")
        figure.text(left, 0.84, f"{cameras[kind]} cameras, Google: {AREA[kind]}", fontsize=11, color=GREY)
    axes[0, 0].set_xticks(range(6, 22, 2), [f"{hour:02d}:00" for hour in range(6, 22, 2)])
    figure.text(0.06, 0.95, title, fontsize=18, fontweight="bold")
    figure.text(0.06, 0.922, "Cameras compared with Google's typical traffic on an average weekday", fontsize=12, color=GREY)
    figure.text(0.06, 0.025, f"Camera pictures: 25–31 August 2026, RF-DETR at confidence {config.CONFIDENCE:.2f}. "
                             "Google shows a typical week, not those dates.\n"
                             "Match = correlation with Google over all 7 days, 06:00–21:00 (1 = perfect).", fontsize=9.5, color=GREY)
    os.makedirs(os.path.dirname(PICTURE), exist_ok=True)
    figure.savefig(PICTURE, dpi=150, facecolor="white")
    print("\nSaved", PICTURE)


# %% [markdown]
# ## Run

# %%
def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    matched = load(build_google())
    rng = np.random.default_rng(0)
    profiles, cameras = {}, {}
    for kind in TYPES:
        part = matched[matched["location_type"] == kind]
        cameras[kind] = part["camera_id"].nunique()
        print(f"\n===== {kind}: {len(part):,} pictures, {cameras[kind]} cameras =====")
        analyse_own_road.print_matches(part, rng)
        analyse_own_road.print_slow_roads(part, rng)
        analyse_own_road.print_sunset(part)
        profiles[kind] = analyse_own_road.weekday_profile(part)
        print(profiles[kind].round(1).T.to_string())
    print_gap(matched, rng)

    save_dashboard_tables(matched)
    table = by_camera(matched)
    print("\nOne camera alone:")
    print(table.groupby("location_type")[["match_vehicles", "match_full"]].agg(["count", "mean", "max"]).round(2).to_string())
    print(table.groupby("location_type").head(2).to_string(index=False))
    draw(profiles, cameras, whole_day_matches(matched), "How well do traffic cameras show Bangkok's normal traffic pattern?")


if __name__ == "__main__":
    main()
