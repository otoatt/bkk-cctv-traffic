# %% [markdown]
# # Do the car counts from the cameras match Google's typical traffic?
# Every camera picture (25-31 August 2026, RF-DETR 2XLarge at config.CONFIDENCE) is matched with the
# Google row for the **same camera, same day of the week and same 5 minutes**.
#
# - **vehicles**: how many vehicles RF-DETR counts in the picture. Each camera is divided by its own
#   average (1 = normal for that camera), because every camera sees a different amount of road.
# - **congestion**: Google's typical traffic near the camera, 1 (fast) to 4 (very slow)
# - **occupancy**: how full of vehicles the picture is, for comparison
#
# Google's data is a *typical* week, not 25-31 August. So this tests the normal weekly pattern.
# It cannot tell if a camera saw a jam that happened on one special day.
#
# Run: `python -X utf8 analyse_google_match.py`

# %%
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from analyse_reliability import COLOURS, GREY, GRID, INK, LONGDO_COLOUR as GOOGLE_COLOUR

GOOGLE_CSV = os.path.join(config.DATA_DIR, "google_typical_traffic.csv")
PICTURES_CSV = os.path.join(config.DATA_DIR, "variants", f"rfdetr_{config.CONFIDENCE:.2f}", "traffic_clean.csv")
HOURLY_CSV = os.path.join(config.DATA_DIR, "camera_vs_google_hourly.csv")
SUMMARY_CSV = os.path.join(config.DATA_DIR, "camera_vs_google_summary.csv")
PICTURE = os.path.join(config.PROJECT_DIR, "exports", "camera_vs_google.png")

GROUPS = ["Main road", "Intersection"]
MEASURES = ["vehicles", "car", "occupancy"]
MIN_CAMERAS = 80          # skip hours where most cameras have no pictures
DARK_FROM_HOUR = 18       # the sun sets at about 18:30, so 06:00-17:59 is daylight
MIN_SLOW_PICTURES = 20    # a camera needs this many pictures on a slow road for the slow/fast comparison
BOOTSTRAP_ROUNDS = 2000


# %% [markdown]
# ## Match every picture with Google

# %%
def load_matched():
    google = pd.read_csv(GOOGLE_CSV, dtype={"camera_id": str})
    pictures = pd.read_csv(PICTURES_CSV, dtype={"camera_id": str}, parse_dates=["timestamp"],
                           usecols=["camera_id", "timestamp", *MEASURES])
    nearest = pictures["timestamp"].dt.round("5min")
    pictures["day"], pictures["time"] = nearest.dt.day_name(), nearest.dt.strftime("%H:%M")
    matched = pictures.merge(google[["day", "time", "camera_id", "location_type", "traffic", "congestion"]],
                             on=["day", "time", "camera_id"], validate="many_to_one")
    assert len(matched) == len(pictures), "some pictures have no Google row"

    matched["hour"] = matched["timestamp"].dt.floor("h")
    cameras = matched.groupby("hour")["camera_id"].nunique()
    matched = matched[matched["hour"].isin(cameras[cameras >= MIN_CAMERAS].index)].copy()
    for measure in MEASURES:
        matched[f"{measure}_level"] = matched[measure] / matched.groupby("camera_id")[measure].transform("mean")
    return matched


# %% [markdown]
# ## Measure the match
# - **match**: correlation over the hours of the week, all cameras of the group averaged
#   (1 = moves exactly together, 0 = no relation). The range comes from picking the cameras
#   again at random 2,000 times.
# - **one camera**: the same correlation for each camera alone, then averaged

# %%
def hour_tables(hourly, group, measure):
    part = hourly[hourly["location_type"] == group]
    pivot = {"index": "hour", "columns": "camera_id"}
    return part.pivot(**pivot, values=f"{measure}_level"), part.pivot(**pivot, values="congestion")


def match_row(hourly, group, measure, rng):
    counts, google = hour_tables(hourly, group, measure)
    random_matches = []
    for _ in range(BOOTSTRAP_ROUNDS):
        pick = rng.integers(0, counts.shape[1], counts.shape[1])
        random_matches.append(np.corrcoef(np.nanmean(counts.values[:, pick], axis=1),
                                          np.nanmean(google.values[:, pick], axis=1))[0, 1])
    random_matches = np.array(random_matches)
    changing = google.columns[google.std() > 0]      # Google never changes for the other cameras
    one_camera = pd.Series({camera: counts[camera].corr(google[camera]) for camera in changing})
    low, high = np.percentile(random_matches, [2.5, 97.5])
    return {"measure": measure, "group": group, "cameras": counts.shape[1], "hours": len(counts),
            "match": counts.mean(axis=1).corr(google.mean(axis=1)), "match_low": low, "match_high": high,
            "match_one_camera": one_camera.mean(), "cameras_where_google_changes": len(changing)}, random_matches


def slow_road_effect(matched, group, rng):
    """Same camera: vehicles when Google is orange or red / vehicles when Google is green."""
    part = matched[matched["location_type"] == group]
    slow = part["traffic"] != "Fast"
    enough = part[slow].groupby("camera_id").size()
    enough = enough[enough >= MIN_SLOW_PICTURES].index
    ratios = np.array([part[slow & (part["camera_id"] == camera)]["vehicles"].mean()
                       / part[~slow & (part["camera_id"] == camera)]["vehicles"].mean() for camera in enough])
    low, high = np.percentile([rng.choice(ratios, len(ratios)).mean() for _ in range(BOOTSTRAP_ROUNDS)], [2.5, 97.5])
    return ratios.mean(), low, high, len(ratios)


# %% [markdown]
# ## Picture
# Weekdays, every half hour. The two lines have different units, so both are drawn from
# 0 (their lowest half hour) to 100 (their highest half hour).

# %%
def weekday_profile(matched, group):
    part = matched[(matched["location_type"] == group) & (matched["timestamp"].dt.dayofweek < 5)]
    half_hour = part["timestamp"].dt.floor("30min")
    by_date = part.groupby(half_hour)[["vehicles_level", "congestion"]].mean()
    return by_date.groupby(by_date.index.hour + by_date.index.minute / 60).mean()


def draw(profiles, summary):
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK,
                         "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY})
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 6.9), sharex=True, sharey=True)
    figure.subplots_adjust(top=0.67, bottom=0.17, left=0.075, right=0.975, wspace=0.07)
    matches = summary[summary["measure"] == "vehicles"].set_index(["group", "hours_used"])["match"]

    for axis, group in zip(axes, GROUPS):
        profile = profiles[group]
        scaled = (profile - profile.min()) / (profile.max() - profile.min()) * 100
        axis.axvspan(18.5, 21, color="#f2f2f2", linewidth=0)
        axis.text(18.6, 109, "dark", fontsize=10, color=GREY, va="center")
        for column, colour, label in [("congestion", GOOGLE_COLOUR, "Google: how slow the road is"),
                                      ("vehicles_level", COLOURS[group], "Cameras: vehicles counted")]:
            axis.plot(scaled.index + 0.25, scaled[column], color=colour, linewidth=2.2, label=label,
                      solid_capstyle="round", solid_joinstyle="round")
        axis.set_xlim(6, 21)
        axis.set_ylim(-4, 116)
        axis.set_xticks(range(6, 21, 2), [f"{hour:02d}:00" for hour in range(6, 21, 2)])
        axis.set_yticks([0, 50, 100])
        axis.grid(axis="y", color=GRID, linewidth=1)
        axis.set_axisbelow(True)
        axis.tick_params(length=0)
        for side in ["top", "right", "left"]:
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
        axis.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), frameon=False, fontsize=10.5, ncols=2,
                    borderaxespad=0.1, columnspacing=1.5)
        left = axis.get_position().x0
        figure.text(left, 0.795, group + "s", fontsize=15, fontweight="bold")
        figure.text(left, 0.75, f"Match in daylight: {matches[group, 'daylight']:.2f}   ·   "
                                f"whole day: {matches[group, 'whole day']:.2f}   (1 = perfect)", fontsize=11.5)

    figure.supylabel("0 = lowest half hour, 100 = highest", fontsize=11, color=GREY, x=0.015, y=0.42)
    figure.text(0.075, 0.92, "Car counts partly follow Google's traffic, but fall too early when it gets dark",
                fontsize=18, fontweight="bold")
    figure.text(0.075, 0.872, "Average weekday: vehicles in the camera pictures and Google's typical traffic "
                              "on the same roads", fontsize=12, color=GREY)
    figure.text(0.075, 0.035, f"49 main-road and 51 intersection cameras, 25–31 August 2026, RF-DETR at confidence {config.CONFIDENCE:.2f}. "
                              "Google shows a typical week, not those dates.\nMatch = correlation over all 7 days. "
                              "Daylight = 06:00–18:00, whole day = 06:00–21:00.", fontsize=9.5, color=GREY)
    os.makedirs(os.path.dirname(PICTURE), exist_ok=True)
    figure.savefig(PICTURE, dpi=160, facecolor="white")
    print("Saved", PICTURE)


# %% [markdown]
# ## Run

# %%
def main():
    matched = load_matched()
    print(f"{len(matched):,} pictures matched with Google")
    levels = [f"{measure}_level" for measure in MEASURES]
    hourly = (matched.groupby(["location_type", "camera_id", "hour"])[MEASURES + levels + ["congestion"]]
              .mean().reset_index())
    hourly.round(3).to_csv(HOURLY_CSV, index=False)

    rng = np.random.default_rng(0)
    rows = []
    for hours_used, part in [("whole day", hourly), ("daylight", hourly[hourly["hour"].dt.hour < DARK_FROM_HOUR])]:
        for measure in MEASURES:
            random_matches = {}
            for group in GROUPS:
                row, random_matches[group] = match_row(part, group, measure, rng)
                rows.append({"hours_used": hours_used} | row)
            gap = np.percentile(random_matches["Main road"] - random_matches["Intersection"], [2.5, 97.5])
            print(f"{hours_used}, {measure}: main road minus intersection = {gap[0]:.2f} to {gap[1]:.2f} (95%)")
    summary = pd.DataFrame(rows).round(3)
    summary.to_csv(SUMMARY_CSV, index=False)
    print(summary.to_string(index=False))

    print("\nSame camera, vehicles when Google is orange or red compared with green:")
    for group in GROUPS:
        ratio, low, high, cameras = slow_road_effect(matched, group, rng)
        print(f"  {group}: {ratio - 1:+.0%} ({low - 1:+.0%} to {high - 1:+.0%}), {cameras} cameras")

    print("\nJust before and just after sunset (18:30), all cameras:")
    minutes = matched["timestamp"].dt.hour * 60 + matched["timestamp"].dt.minute
    before = matched[(minutes >= 18 * 60) & (minutes < 18 * 60 + 20)]
    after = matched[(minutes >= 18 * 60 + 40) & (minutes < 19 * 60)]
    for column in levels + ["congestion"]:
        print(f"  {column}: {before[column].mean():.2f} -> {after[column].mean():.2f}")

    profiles = {group: weekday_profile(matched, group) for group in GROUPS}
    for group in GROUPS:
        print(f"\n{group}, weekdays: highest half hour", profiles[group].idxmax().to_dict())
    draw(profiles, summary)


if __name__ == "__main__":
    main()
