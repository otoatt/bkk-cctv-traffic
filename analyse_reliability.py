# %% [markdown]
# # How reliable are the cameras? Main roads and intersections compared
# We compare what RF-DETR sees in the pictures with the Longdo Traffic Index, at the
# **same hours** of 25-31 August 2026 (about 06:00-21:00, when the cameras have pictures).
#
# - **Main road**: the 49 cameras labelled "Normal road" in data/camera_location_type.csv
# - **Intersection**: the other 51 cameras
#
# Two camera measures, both from RF-DETR 2XLarge at confidence 0.25:
# - **occupancy**: how full of vehicles the picture is (vehicle box area / picture area)
# - **vehicles**: how many vehicles are in the picture
#
# Every camera sees a different amount of road, so each camera is first divided by its own
# average over the week (1 = normal for that camera). Then we average the cameras.
#
# data/longdo_index_camera_week.csv is the 25-31 August part of Longdo's history file
# (https://traffic.longdo.com/download). Credit: Longdo Traffic (https://traffic.longdo.com).
#
# Run: `python -X utf8 analyse_reliability.py`

# %%
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

LONGDO_CSV = os.path.join(config.DATA_DIR, "longdo_index_camera_week.csv")
LOCATION_CSV = os.path.join(config.DATA_DIR, "camera_location_type.csv")
VARIANTS_DIR = os.path.join(config.DATA_DIR, "variants")
SUMMARY_CSV = os.path.join(config.DATA_DIR, "reliability_summary.csv")
HOURLY_CSV = os.path.join(config.DATA_DIR, "reliability_hourly.csv")
PICTURE = os.path.join(config.PROJECT_DIR, "exports", "reliability_main_road_vs_intersection.png")

CONFIDENCE = 0.25
MIN_CAMERAS = 80        # skip hours where most cameras have no pictures
JAM_SHARE = 0.20        # the worst 20% of hours in Longdo count as jams
BOOTSTRAP_ROUNDS = 2000

GROUPS = {"Main road": "Normal road", "Intersection": "Intersection"}   # our name -> name in the file


# %% [markdown]
# ## Load

# %%
def load_longdo():
    longdo = pd.read_csv(LONGDO_CSV, parse_dates=["timestamp"])
    return longdo.groupby(longdo["timestamp"].dt.floor("h"))["traffic_index"].mean()


def load_cameras(measure, confidence=CONFIDENCE):
    """Table with one row per hour and one column per camera, 1 = that camera's normal level."""
    path = os.path.join(VARIANTS_DIR, f"rfdetr_{confidence:.2f}", "analysis_hourly.csv")
    hourly = pd.read_csv(path, dtype={"camera_id": str}, parse_dates=["timestamp_hour"],
                         usecols=["camera_id", "timestamp_hour", measure])
    table = hourly.pivot(index="timestamp_hour", columns="camera_id", values=measure)
    table = table[table.notna().sum(axis=1) >= MIN_CAMERAS]
    return table / table.mean()


def cameras_in(group, table):
    locations = pd.read_csv(LOCATION_CSV, dtype={"camera_id": str})
    ids = locations.loc[locations["location_type"] == GROUPS[group], "camera_id"]
    return [camera_id for camera_id in ids if camera_id in table.columns]


# %% [markdown]
# ## Measure the match
# - **match**: correlation with Longdo (1 = moves exactly together, 0 = no relation)
# - **jam hours caught**: take Longdo's worst hours and the cameras' busiest hours (same number
#   of each). How many hours are in both?
# - **unusual hours**: weekdays only. When Longdo is worse than usual for that hour of the day,
#   are the cameras busier than usual too? This takes out the normal daily rhythm.

# %%
def jam_hours(values):
    return set(values.nlargest(round(len(values) * JAM_SHARE)).index)


def minus_usual(values):
    """Weekday values minus the average of the OTHER weekdays at the same hour."""
    weekdays = values[values.index.dayofweek < 5]
    groups = weekdays.groupby(weekdays.index.hour)
    others = (groups.transform("sum") - weekdays) / (groups.transform("count") - 1)
    return weekdays - others


def clock_guess(longdo):
    """Guess Longdo from the clock only: the average of the other days at this hour
    (weekdays and weekends apart). The cameras should be compared with this."""
    groups = longdo.groupby([longdo.index.dayofweek >= 5, longdo.index.hour])
    return (groups.transform("sum") - longdo) / (groups.transform("count") - 1)


def bootstrap(table, longdo, groups, rng):
    """Pick the cameras again at random many times, to see how much luck is in the result."""
    results = {}
    for group, cameras in groups.items():
        results[group] = np.array([
            table[rng.choice(cameras, len(cameras))].mean(axis=1).corr(longdo)
            for _ in range(BOOTSTRAP_ROUNDS)])
    return results


def analyse(measure, longdo_all):
    table = load_cameras(measure)
    longdo = longdo_all.reindex(table.index)
    groups = {group: cameras_in(group, table) for group in GROUPS}
    random_matches = bootstrap(table, longdo, groups, np.random.default_rng(0))
    is_weekend = table.index.dayofweek >= 5
    jams = jam_hours(longdo)

    rows, levels = [], {}
    for group, cameras in groups.items():
        level = table[cameras].mean(axis=1)
        levels[group] = level
        low, high = np.percentile(random_matches[group], [2.5, 97.5])
        rows.append({
            "measure": measure, "group": group, "cameras": len(cameras), "hours": len(level),
            "match": level.corr(longdo), "match_low": low, "match_high": high,
            "match_weekday": level[~is_weekend].corr(longdo[~is_weekend]),
            "match_weekend": level[is_weekend].corr(longdo[is_weekend]),
            "jam_hours": len(jams), "jam_hours_caught": len(jams & jam_hours(level)),
            "match_unusual_hours": minus_usual(level).corr(minus_usual(longdo)),
            "match_one_camera": table[cameras].corrwith(longdo).mean(),
        })
    gap = np.percentile(random_matches["Main road"] - random_matches["Intersection"], [2.5, 97.5])
    print(f"{measure}: main road minus intersection = {gap[0]:.2f} to {gap[1]:.2f} (95%)")
    return pd.DataFrame(rows), levels, longdo


# %% [markdown]
# ## Picture

# %%
COLOURS = {"Main road": "#257de0", "Intersection": "#f47230"}
INK, GREY, GRID, LONGDO_COLOUR = "#191919", "#666666", "#e6e6e6", "#4d4d4d"


def draw(levels, longdo, summary):
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK,
                         "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY})
    figure, axes = plt.subplots(2, 2, figsize=(12.5, 9.2), sharex=True, sharey=True)
    figure.subplots_adjust(top=0.76, bottom=0.11, left=0.085, right=0.975, hspace=0.2, wspace=0.07)
    longdo_level = longdo / longdo.mean()
    is_weekend = longdo.index.dayofweek >= 5

    for column, group in enumerate(GROUPS):
        result = summary[(summary["group"] == group) & (summary["measure"] == "occupancy")].iloc[0]
        for row, (day_name, keep) in enumerate([("Weekdays", ~is_weekend), ("Weekend", is_weekend)]):
            axis = axes[row, column]
            for values, colour, label in [(longdo_level, LONGDO_COLOUR, "Longdo traffic index"),
                                          (levels[group], COLOURS[group], f"{group} cameras")]:
                profile = values[keep].groupby(values.index[keep].hour).mean()
                axis.plot(profile.index, profile, color=colour, linewidth=2.2, label=label,
                          solid_capstyle="round", solid_joinstyle="round",
                          marker="o", markersize=5.5, markeredgecolor="white", markeredgewidth=1)
            axis.set_title(day_name, loc="left", fontsize=11.5, color=GREY)
            axis.grid(axis="y", color=GRID, linewidth=1)
            axis.set_axisbelow(True)
            axis.tick_params(length=0)
            for side in ["top", "right", "left"]:
                axis.spines[side].set_visible(False)
            axis.spines["bottom"].set_color(GRID)
            if row == 0:
                axis.legend(loc="lower right", frameon=False, fontsize=10.5)
        left = axes[0, column].get_position().x0
        figure.text(left, 0.852, group + "s", fontsize=15, fontweight="bold")
        figure.text(left, 0.822, f"Match with Longdo: {result['match']:.2f} (1 = perfect)   ·   "
                                 f"jam hours caught: {result['jam_hours_caught']} of {result['jam_hours']}",
                    fontsize=11.5)

    axes[0, 0].set_xticks(range(6, 21, 2), [f"{hour:02d}:00" for hour in range(6, 21, 2)])
    figure.supylabel("Traffic level (1 = average)", fontsize=11, color=GREY, x=0.02, y=0.44)
    figure.text(0.085, 0.94, "Main-road cameras follow Bangkok's traffic better than intersection cameras",
                fontsize=18, fontweight="bold")
    figure.text(0.085, 0.907, "How full of vehicles the pictures are, next to the city's traffic index at the "
                              "same hours, 25–31 August 2026", fontsize=12, color=GREY)
    figure.text(0.085, 0.03, "49 main-road and 51 intersection cameras, RF-DETR at confidence 0.25. Match = correlation over "
                             f"{len(longdo)} hours. Jam hours = the worst 20% in Longdo.\n"
                             "Traffic index: Longdo Traffic (https://traffic.longdo.com), one value for all of "
                             "Greater Bangkok.", fontsize=9.5, color=GREY)
    os.makedirs(os.path.dirname(PICTURE), exist_ok=True)
    figure.savefig(PICTURE, dpi=160, facecolor="white")
    print("Saved", PICTURE)


# %% [markdown]
# ## Run

# %%
def main():
    longdo_all = load_longdo()
    summaries = []
    for measure in ["occupancy", "vehicles"]:
        summary, levels, longdo = analyse(measure, longdo_all)
        summaries.append(summary)
        if measure == "occupancy":
            fullness, longdo_used = levels, longdo

    summary = pd.concat(summaries, ignore_index=True).round(3)
    summary.to_csv(SUMMARY_CSV, index=False)
    print(summary.T.to_string(header=False))

    clock = clock_guess(longdo_used)
    caught = len(jam_hours(longdo_used) & jam_hours(clock))
    print(f"\nGuessing from the clock only: match {clock.corr(longdo_used):.2f}, jam hours caught {caught}")
    print(f"Jam = Longdo hourly average of {min(longdo_used[list(jam_hours(longdo_used))]):.1f} or more")

    print("\nDoes the confidence threshold change the answer? (match, occupancy)")
    for confidence in [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.75]:
        table = load_cameras("occupancy", confidence)
        matches = [table[cameras_in(group, table)].mean(axis=1).corr(longdo_all.reindex(table.index))
                   for group in GROUPS]
        print(f"  {confidence:.2f}: main road {matches[0]:.2f}, intersection {matches[1]:.2f}")

    hourly = pd.DataFrame({"longdo_index": longdo_used,
                           "main_road_level": fullness["Main road"],
                           "intersection_level": fullness["Intersection"]}).round(3)
    hourly.to_csv(HOURLY_CSV, index_label="timestamp_hour")
    draw(fullness, longdo_used, summary)


if __name__ == "__main__":
    main()
