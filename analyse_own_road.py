# %% [markdown]
# # Main-road cameras compared with Google's typical traffic on their own road
# - Cameras: 38 main-road cameras, 25-31 August 2026, RF-DETR 2XLarge at config.CONFIDENCE
# - Google: data/google_typical_own_road.csv (only the road the camera is on, made by google_own_road.py)
#
# Google's data is a typical week, not 25-31 August, so this tests the normal weekly pattern.
#
# Run: `python -X utf8 analyse_own_road.py`

# %%
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analyse_google_match
import config
from analyse_reliability import COLOURS, GREY, GRID, INK, LONGDO_COLOUR as GOOGLE_COLOUR

OWN_ROAD_CSV = os.path.join(config.DATA_DIR, "google_typical_own_road.csv")
HOURLY_CSV = os.path.join(config.DATA_DIR, "own_road_hourly.csv")
CAMERAS_CSV = os.path.join(config.DATA_DIR, "own_road_by_camera.csv")
PICTURE = os.path.join(config.PROJECT_DIR, "exports", "main_road_cameras_vs_google.png")

DARK_FROM_HOUR = 18           # the sun sets at about 18:30
MIN_SLOW_PICTURES = 20
BOOTSTRAP_ROUNDS = 2000


# %% [markdown]
# ## Load

# %%
def load():
    own = pd.read_csv(OWN_ROAD_CSV, dtype={"camera_id": str})
    own["not_green"] = 100 - own["pct_fast"]          # % of the road that is yellow, red or dark red
    matched = analyse_google_match.load_matched().drop(columns=["congestion", "traffic", "location_type"])
    matched = matched.merge(own[["day", "time", "camera_id", "camera_name", "road", "traffic", "congestion", "not_green"]],
                            on=["day", "time", "camera_id"])
    matched["full"] = matched["occupancy"] * 100       # % of the picture covered by vehicles
    return matched


# %% [markdown]
# ## Measure

# %%
def correlation(x, y):
    return np.corrcoef(np.nanmean(x, axis=1), np.nanmean(y, axis=1))[0, 1]


def print_matches(matched, rng):
    print("Match with Google (1 = perfect), all cameras averaged:")
    for name, part in [("whole day", matched), ("daylight", matched[matched["hour"].dt.hour < DARK_FROM_HOUR]),
                       ("weekdays", matched[matched["hour"].dt.dayofweek < 5]),
                       ("weekend", matched[matched["hour"].dt.dayofweek >= 5])]:
        hourly = part.groupby(["hour", "camera_id"])[["vehicles_level", "occupancy_level", "congestion",
                                                      "not_green"]].mean().unstack()
        google = hourly["congestion"].values
        for measure in ["vehicles", "occupancy"]:
            level = hourly[f"{measure}_level"].values
            picks = [rng.integers(0, level.shape[1], level.shape[1]) for _ in range(BOOTSTRAP_ROUNDS)]
            low, high = np.percentile([correlation(level[:, p], google[:, p]) for p in picks], [2.5, 97.5])
            slowest = set(np.argsort(-np.nanmean(google, axis=1))[:round(len(google) * 0.2)])
            fullest = set(np.argsort(-np.nanmean(level, axis=1))[:len(slowest)])
            print(f"  {name:10} {measure:10} {correlation(level, google):.2f} ({low:.2f} to {high:.2f}), "
                  f"with %not green {correlation(level, hourly['not_green'].values):.2f}, "
                  f"slowest hours caught {len(slowest & fullest)} of {len(slowest)}, {len(google)} hours")


def print_slow_roads(matched, rng):
    slow = matched["traffic"] != "Fast"
    enough = matched[slow].groupby("camera_id").size()
    enough = enough[enough >= MIN_SLOW_PICTURES].index
    print(f"\nSame camera, road mostly yellow/red compared with mostly green ({len(enough)} cameras):")
    for measure in ["vehicles", "full"]:
        means = matched[matched["camera_id"].isin(enough)].groupby(["camera_id", slow.rename("slow")])[measure].mean().unstack()
        ratio = (means[True] / means[False]).values
        low, high = np.percentile([rng.choice(ratio, len(ratio)).mean() for _ in range(BOOTSTRAP_ROUNDS)], [2.5, 97.5])
        print(f"  {measure}: {ratio.mean() - 1:+.0%} ({low - 1:+.0%} to {high - 1:+.0%}), "
              f"more on the slow road for {(ratio > 1).sum()} cameras; "
              f"average {means[False].mean():.1f} -> {means[True].mean():.1f}")


def print_sunset(matched):
    minutes = matched["timestamp"].dt.hour * 60 + matched["timestamp"].dt.minute
    before = matched[(minutes >= 18 * 60) & (minutes < 18 * 60 + 20)]
    after = matched[(minutes >= 18 * 60 + 40) & (minutes < 19 * 60)]
    print("\n18:00-18:20 -> 18:40-19:00 (sunset 18:30):")
    for column in ["vehicles", "vehicles_level", "full", "occupancy_level", "not_green", "congestion"]:
        print(f"  {column}: {before[column].mean():.2f} -> {after[column].mean():.2f}")


def by_camera(matched):
    hourly = matched.groupby(["camera_id", "camera_name", "road", "hour"])[["vehicles", "full", "congestion", "not_green"]].mean()
    hourly = hourly.reset_index()
    rows = []
    for (camera_id, name, road), part in hourly.groupby(["camera_id", "camera_name", "road"]):
        changes = part["congestion"].std() > 0
        rows.append({"camera_id": camera_id, "camera_name": name, "road": road,
                     "vehicles_per_picture": part["vehicles"].mean(), "google_slowest_hour_not_green": part["not_green"].max(),
                     "match_vehicles": part["vehicles"].corr(part["congestion"]) if changes else np.nan,
                     "match_full": part["full"].corr(part["congestion"]) if changes else np.nan})
    hourly.round(2).to_csv(HOURLY_CSV, index=False, encoding="utf-8-sig")
    table = pd.DataFrame(rows).sort_values("match_vehicles", ascending=False).round(2)
    table.to_csv(CAMERAS_CSV, index=False, encoding="utf-8-sig")
    return table


# %% [markdown]
# ## Picture: an average weekday, in real numbers

# %%
def weekday_profile(matched):
    part = matched[matched["timestamp"].dt.dayofweek < 5]
    half_hour = part["timestamp"].dt.floor("30min")
    clock = half_hour.dt.hour + half_hour.dt.minute / 60
    per_camera = part.groupby([clock.rename("clock"), "camera_id"])[["not_green", "vehicles", "full"]].mean()
    return per_camera.groupby("clock").mean()


def draw(profile, title):
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK,
                         "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY})
    figure, axes = plt.subplots(3, 1, figsize=(10.5, 10.5), sharex=True)
    figure.subplots_adjust(top=0.84, bottom=0.1, left=0.08, right=0.95, hspace=0.38)
    panels = [("not_green", "Google: how much of the road is slow (yellow or red)", "%", GOOGLE_COLOUR),
              ("vehicles", "Cameras: vehicles in one picture", "", COLOURS["Main road"]),
              ("full", "Cameras: how much of the picture is covered by vehicles", "%", COLOURS["Main road"])]
    for axis, (column, heading, unit, colour) in zip(axes, panels):
        values = profile[column]
        x = values.index + 0.25
        axis.axvspan(18.5, 21, color="#f2f2f2", linewidth=0)
        axis.plot(x, values, color=colour, linewidth=2.2, solid_capstyle="round", solid_joinstyle="round")
        peak = values.idxmax()
        axis.plot(peak + 0.25, values[peak], "o", color=colour, markersize=8, markeredgecolor="white", markeredgewidth=2)
        clock = lambda hour: f"{int(hour):02d}:{int(hour % 1 * 60):02d}"
        axis.annotate(f"Highest: {clock(peak)}–{clock(peak + 0.5)}", (peak + 0.25, values[peak]), xytext=(-9, 5),
                      textcoords="offset points", ha="right", fontsize=10.5,
                      bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
        axis.set_title(heading, loc="left", fontsize=12.5, fontweight="bold", color=INK, pad=10)
        axis.set_ylim(0, values.max() * 1.2)
        axis.yaxis.set_major_locator(plt.MultipleLocator(5))
        axis.yaxis.set_major_formatter(lambda value, _, unit=unit: f"{value:.0f}{unit}")
        axis.set_xlim(6, 21)
        axis.grid(axis="y", color=GRID, linewidth=1)
        axis.set_axisbelow(True)
        axis.tick_params(length=0, labelbottom=True)
        axis.tick_params(axis="x", pad=9)
        for side in ["top", "right", "left"]:
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
        axis.text(18.6, values.max() * 1.11, "dark", fontsize=10, color=GREY, va="center")
    axes[-1].set_xticks(range(6, 22, 2), [f"{hour:02d}:00" for hour in range(6, 22, 2)])
    figure.text(0.08, 0.945, title, fontsize=17, fontweight="bold")
    figure.text(0.08, 0.915, "Average weekday on main roads, 06:00–21:00", fontsize=12, color=GREY)
    figure.text(0.08, 0.025, f"38 main-road cameras, 25–31 August 2026, RF-DETR at confidence {config.CONFIDENCE:.2f}. Google colours are from each "
                             "camera's own road\nand show a typical week, not those dates.", fontsize=9.5, color=GREY)
    os.makedirs(os.path.dirname(PICTURE), exist_ok=True)
    figure.savefig(PICTURE, dpi=160, facecolor="white")
    print("\nSaved", PICTURE)


# %% [markdown]
# ## Run

# %%
def main():
    matched = load()
    print(f"{len(matched):,} pictures, {matched['camera_id'].nunique()} cameras\n")
    rng = np.random.default_rng(0)
    print_matches(matched, rng)
    print_slow_roads(matched, rng)
    print_sunset(matched)

    cameras = by_camera(matched)
    print("\nOne camera alone:", cameras["match_vehicles"].describe().round(2).to_dict())
    print("Google never changes for", cameras["match_vehicles"].isna().sum(), "cameras")
    print(cameras.head(6).to_string(index=False))
    print(cameras.dropna().tail(4).to_string(index=False))

    profile = weekday_profile(matched)
    print(profile.round(1).T.to_string())
    draw(profile, "The cameras see the evening rush, but count fewer cars after dark")


if __name__ == "__main__":
    main()
