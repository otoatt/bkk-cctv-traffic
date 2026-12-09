# %% [markdown]
# # Step 3: Data Science
# Combine the image table (Step 1) with the scraped data (Step 2), then:
#
# 1. Build one hourly table: one row per camera per hour
# 2. Rain effect: how much does rain change traffic at each camera?
# 3. Traffic vs PM2.5: does heavy traffic come before higher PM2.5?
# 4. Clustering: group cameras by the shape of their daily traffic curve (KMeans)
# 5. Prediction: predict traffic from time, weather and location
#    (baseline vs Linear Regression vs Decision Tree vs Random Forest vs Gradient Boosting)
# 6. Anomaly detection: hours that were much busier / quieter than normal
# 7. Write a list of key insights for the dashboard
#
# Everything is saved as CSV / JSON in the data folder for the Streamlit app.

# %%
import os
import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

import config

DATA_DIR = config.DATA_DIR


def data_path(file_name):
    return os.path.join(DATA_DIR, file_name)


def read_if_exists(file_name, **kwargs):
    path = data_path(file_name)
    if os.path.exists(path):
        return pd.read_csv(path, **kwargs)
    print(f"  (missing {file_name}, skipping)")
    return None


# %% [markdown]
# ## 3.1 Build the hourly table
# Cameras take several pictures per hour. We average them into one row per
# camera per hour, so every camera has the same weight and the rows line up
# with the hourly weather and air-quality data.

# %%
def build_hourly_table():
    clean = pd.read_csv(data_path("traffic_clean.csv"), dtype={"camera_id": str},
                        parse_dates=["timestamp", "timestamp_hour"])

    hourly = clean.groupby(["camera_id", "timestamp_hour"]).agg(
        n_images=("file_name", "count"),
        vehicles=("vehicles", "mean"),
        car=("car", "mean"),
        motorcycle=("motorcycle", "mean"),
        bus=("bus", "mean"),
        truck=("truck", "mean"),
        bicycle=("bicycle", "mean"),
        person=("person", "mean"),
        occupancy=("occupancy", "mean"),
        brightness=("brightness", "mean"),
        sharpness=("sharpness", "mean"),
        contrast=("contrast", "mean"),
        colorfulness=("colorfulness", "mean"),
        mean_confidence=("mean_confidence", "mean"),
        motorcycle_total=("motorcycle", "sum"),
        vehicles_total=("vehicles", "sum"),
    ).reset_index()

    hourly["motorcycle_share"] = np.where(
        hourly["vehicles_total"] > 0,
        hourly["motorcycle_total"] / hourly["vehicles_total"],
        np.nan,
    )
    hourly = hourly.drop(columns=["motorcycle_total", "vehicles_total"])

    hourly["date"] = hourly["timestamp_hour"].dt.strftime("%Y-%m-%d")
    hourly["hour"] = hourly["timestamp_hour"].dt.hour
    hourly["weekday"] = hourly["timestamp_hour"].dt.day_name()
    hourly["weekday_number"] = hourly["timestamp_hour"].dt.weekday
    hourly["is_weekend"] = hourly["weekday_number"] >= 5
    return hourly


def merge_external_data(hourly):
    # Camera locations + weather grid + nearest Air4Thai station
    cameras = read_if_exists("camera_grid.csv", dtype={"camera_id": str})
    if cameras is None:
        cameras = read_if_exists("cameras.csv", dtype={"camera_id": str})
    hourly = pd.merge(hourly, cameras, on="camera_id", how="left")

    # Weather (joined by grid cell and hour)
    weather = read_if_exists("weather_hourly.csv", parse_dates=["timestamp_hour"])
    if weather is not None:
        hourly = pd.merge(hourly, weather, on=["grid_id", "timestamp_hour"], how="left")
        hourly["is_raining"] = hourly["precipitation"] >= 0.2
        hourly["rain_level"] = pd.cut(
            hourly["precipitation"],
            bins=[-0.01, 0.19, 2.5, 7.6, 1000],
            labels=["dry", "light", "moderate", "heavy"],
        ).astype(str)

    # Night / day from real sunrise and sunset times
    sun = read_if_exists("sun_daily.csv", parse_dates=["sunrise", "sunset"])
    if sun is not None:
        hourly = pd.merge(hourly, sun, on=["grid_id", "date"], how="left")
        middle_of_hour = hourly["timestamp_hour"] + pd.Timedelta(minutes=30)
        hourly["is_night"] = (middle_of_hour < hourly["sunrise"]) | (middle_of_hour > hourly["sunset"])
        hourly = hourly.drop(columns=["sunrise", "sunset"])
    else:
        hourly["is_night"] = (hourly["hour"] < 6) | (hourly["hour"] >= 19)

    # Modelled air quality
    air_model = read_if_exists("air_quality_hourly.csv", parse_dates=["timestamp_hour"])
    if air_model is not None:
        hourly = pd.merge(hourly, air_model, on=["grid_id", "timestamp_hour"], how="left")

    # Measured PM2.5 from Air4Thai
    pm25 = read_if_exists("air4thai_pm25_hourly.csv", parse_dates=["timestamp_hour"])
    if pm25 is not None and "air4thai_station_id" in hourly.columns:
        pm25 = pm25.rename(columns={"station_id": "air4thai_station_id"})
        hourly = pd.merge(hourly, pm25, on=["air4thai_station_id", "timestamp_hour"], how="left")

    # Holidays
    holidays_table = read_if_exists("holidays.csv")
    hourly["is_holiday"] = False
    hourly["holiday_name"] = ""
    if holidays_table is not None:
        public = holidays_table[holidays_table["is_public_holiday"] == True]
        public = public.drop_duplicates(subset="date")
        holiday_names = dict(zip(public["date"], public["holiday_name"]))
        hourly["is_holiday"] = hourly["date"].isin(holiday_names.keys())
        hourly["holiday_name"] = hourly["date"].map(holiday_names).fillna("")

    hourly["day_type"] = np.where(
        hourly["is_holiday"], "holiday", np.where(hourly["is_weekend"], "weekend", "weekday")
    )

    # What is around each camera (OpenStreetMap)
    osm = read_if_exists("osm_features.csv", dtype={"camera_id": str})
    if osm is not None:
        hourly = pd.merge(hourly, osm, on="camera_id", how="left")

    return hourly


# %% [markdown]
# ## 3.2 Rain effect
# Traffic changes with the time of day, so comparing all rainy hours with all
# dry hours is unfair (Bangkok rain often falls in the late afternoon, which
# is already rush hour). Instead we compare each hour with the **normal level
# for that camera, at that hour, on that type of day**:
#
# `relative traffic = traffic this hour / median traffic for (camera, hour, weekday or weekend)`
#
# A value of 0.9 means 10% lower than normal. We then compare relative
# traffic in rainy vs dry hours, and use a Mann-Whitney U test to check the
# difference is not just chance.

# %%
def add_relative_traffic(hourly):
    group_columns = ["camera_id", "hour", "is_weekend"]
    for column in ["vehicles", "occupancy"]:
        normal = hourly.groupby(group_columns)[column].transform("median")
        hourly[f"{column}_normal"] = normal
        hourly[f"{column}_relative"] = np.where(normal > 0, hourly[column] / normal, np.nan)
    return hourly


def rain_effect(hourly):
    if "is_raining" not in hourly.columns:
        return None, None

    # Daytime only: night detections are less reliable and rain at 3 am
    # tells us little about traffic behaviour
    daytime = hourly[(hourly["is_night"] == False)].dropna(subset=["vehicles_relative"])
    rainy = daytime[daytime["is_raining"] == True]
    dry = daytime[daytime["is_raining"] == False]

    summary = {}
    for column in ["vehicles_relative", "occupancy_relative"]:
        rainy_values = rainy[column].dropna()
        dry_values = dry[column].dropna()
        if len(rainy_values) < 5 or len(dry_values) < 5:
            continue
        test = stats.mannwhitneyu(rainy_values, dry_values, alternative="two-sided")
        summary[column] = {
            "rainy_mean": float(rainy_values.mean()),
            "dry_mean": float(dry_values.mean()),
            "change_percent": float((rainy_values.mean() / dry_values.mean() - 1) * 100),
            "p_value": float(test.pvalue),
            "rainy_hours": int(len(rainy_values)),
            "dry_hours": int(len(dry_values)),
        }

    by_camera_rows = []
    for camera_id, group in daytime.groupby("camera_id"):
        rainy_group = group[group["is_raining"] == True]
        dry_group = group[group["is_raining"] == False]
        if len(rainy_group) < 3 or len(dry_group) < 3:
            continue
        by_camera_rows.append({
            "camera_id": camera_id,
            "rainy_hours": len(rainy_group),
            "vehicles_change_percent": (rainy_group["vehicles_relative"].mean() / dry_group["vehicles_relative"].mean() - 1) * 100,
            "occupancy_change_percent": (rainy_group["occupancy_relative"].mean() / dry_group["occupancy_relative"].mean() - 1) * 100,
        })
    by_camera = pd.DataFrame(by_camera_rows)

    # By rain level (light / moderate / heavy)
    by_level = daytime.groupby("rain_level").agg(
        hours=("vehicles_relative", "count"),
        vehicles_relative=("vehicles_relative", "mean"),
        occupancy_relative=("occupancy_relative", "mean"),
        sharpness=("sharpness", "mean"),
    ).reset_index()
    summary["by_level"] = by_level.to_dict(orient="records")

    return summary, by_camera


# %% [markdown]
# ## 3.3 Traffic vs PM2.5 (lag correlation)
# Exhaust from traffic takes time to build up, so we check the correlation
# between city-wide traffic at hour *t* and PM2.5 at hour *t + lag*, for lags
# of 0 to 12 hours. Traffic = how much of the picture is covered by vehicles
# (our main measure). We use measured Air4Thai PM2.5 if we have it, otherwise
# the modelled value.

# %%
def pm25_lag_correlation(hourly):
    pm_column = None
    if "pm25_measured" in hourly.columns and hourly["pm25_measured"].notna().sum() > 50:
        pm_column = "pm25_measured"
    elif "pm2_5" in hourly.columns:
        pm_column = "pm2_5"
    if pm_column is None:
        return None, None

    city = hourly.groupby("timestamp_hour").agg(
        vehicles=("vehicles", "mean"),
        occupancy=("occupancy", "mean"),
        pm25=(pm_column, "mean"),
    ).sort_index()
    # Fill every hour so that shifting by 1 row means shifting by 1 hour
    full_index = pd.date_range(city.index.min(), city.index.max(), freq="h")
    city = city.reindex(full_index)

    # Both traffic and PM2.5 follow a daily cycle, so even unrelated series
    # would correlate at some lag. To remove that, we also correlate the
    # "surprise" part: the value minus the usual value for that hour of day.
    city["hour"] = city.index.hour
    for column in ["occupancy", "pm25"]:
        usual = city.groupby("hour")[column].transform("mean")
        city[f"{column}_surprise"] = city[column] - usual

    rows = []
    for lag in range(0, 13):
        raw = city["occupancy"].corr(city["pm25"].shift(-lag))
        surprise = city["occupancy_surprise"].corr(city["pm25_surprise"].shift(-lag))
        rows.append({"lag_hours": lag, "correlation": raw, "correlation_without_daily_cycle": surprise})

    lag_table = pd.DataFrame(rows)
    city = city.drop(columns=["hour"])
    lag_table["pm25_source"] = pm_column
    city = city.reset_index().rename(columns={"index": "timestamp_hour"})
    return lag_table, city


# %% [markdown]
# ## 3.4 Clustering cameras by daily rhythm (KMeans)
# For each camera we make a 24-number vector: average vehicles at each hour.
# We divide by the camera's own average, so we cluster the **shape** of the
# day (when it is busy), not the size of the road. Then KMeans groups
# cameras with similar shapes. We pick k with the silhouette score.

# %%
def camera_hour_profiles(hourly, value_column="vehicles"):
    profile = hourly.pivot_table(index="camera_id", columns="hour", values=value_column, aggfunc="mean")
    profile = profile.reindex(columns=range(24))
    # Fill missing hours from the neighbouring hours
    profile = profile.interpolate(axis=1, limit_direction="both")
    profile = profile.dropna()
    camera_means = profile.mean(axis=1)
    camera_means = camera_means.replace(0, np.nan)
    shape = profile.div(camera_means, axis=0).dropna()
    return profile, shape


def name_cluster(mean_shape):
    """
    Give a cluster a readable name from its average daily shape.
    The shape is already divided by its mean, so 1.0 = an average hour.
    """
    peak_hour = int(np.argmax(mean_shape))
    peakiness = float(np.max(mean_shape))            # how sharp the busiest hour is
    night_level = float(np.mean(mean_shape[0:5]))    # 00:00 - 04:59
    morning_level = float(np.mean(mean_shape[6:10]))
    evening_level = float(np.mean(mean_shape[16:20]))
    late_level = float(np.mean(mean_shape[20:24]))

    if night_level > 0.45 and peakiness < 1.7:
        return "Steady all day (arterial)"
    if late_level > 0.9 and late_level >= 0.65 * evening_level:
        return "Evening & nightlife"
    if morning_level > 1.15 * evening_level:
        return "Morning rush"
    if evening_level > 1.15 * morning_level:
        return "Evening rush"
    if 11 <= peak_hour <= 15:
        return "Midday busy"
    return "Two rush hours"


def cluster_cameras(hourly, k=None):
    profile, shape = camera_hour_profiles(hourly)

    scores = []
    for test_k in range(2, 8):
        if test_k >= len(shape):
            break
        model = KMeans(n_clusters=test_k, random_state=42, n_init=10)
        labels = model.fit_predict(shape)
        if len(set(labels)) < 2:
            continue   # all cameras landed in one group, silhouette is undefined
        scores.append({"k": test_k, "silhouette": silhouette_score(shape, labels), "inertia": model.inertia_})
    scores = pd.DataFrame(scores, columns=["k", "silhouette", "inertia"])

    if k is None:
        if len(scores) > 0:
            k = int(scores.loc[scores["silhouette"].idxmax(), "k"])
        else:
            k = 1
    k = min(k, len(shape))

    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(shape)

    clusters = pd.DataFrame({"camera_id": shape.index, "cluster": labels})
    names = {}
    for cluster_id in range(k):
        members = shape[labels == cluster_id]
        mean_shape = members.mean(axis=0).values
        name = name_cluster(mean_shape)
        # Two clusters can get the same name, so add their peak hour
        if name in names.values():
            name = f"{name}, peak {int(np.argmax(mean_shape)):02d}:00"
        names[cluster_id] = name
    clusters["cluster_name"] = clusters["cluster"].map(names)
    return clusters, scores, k


# %% [markdown]
# ## 3.5 Predicting traffic
# Question: how well can we predict a camera's traffic from the time, the
# weather and what is around it?
#
# - **Target**: average vehicles per image in that hour
# - **Split by time**: train on the earlier 80% of hours, test on the last 20%.
#   A random split would leak information because neighbouring hours are
#   almost the same.
# - **Baseline**: the camera's average for that hour from the training data.
#   A model has to beat this to be useful.

# %%
TIME_FEATURES = ["hour", "weekday_number", "is_weekend", "is_holiday", "is_night"]
WEATHER_FEATURES = ["temperature_2m", "relative_humidity_2m", "precipitation", "cloud_cover", "wind_speed_10m"]
PLACE_FEATURES = [
    "lat", "lon", "road_rank", "road_lanes", "rail_station_km",
    "n_school", "n_hospital", "n_mall", "n_market", "n_restaurant",
    "n_temple", "n_bus_stop", "n_fuel", "n_office",
]


def feature_family(feature):
    if feature in TIME_FEATURES:
        return "Time"
    if feature in WEATHER_FEATURES:
        return "Weather"
    if feature == "camera_average":
        return "Camera history"
    return "Place"


def train_models(hourly):
    data = hourly.dropna(subset=["vehicles"]).copy()
    data = data.sort_values("timestamp_hour")

    feature_columns = []
    for column in TIME_FEATURES + WEATHER_FEATURES + PLACE_FEATURES:
        if column in data.columns and data[column].notna().mean() > 0.5:
            feature_columns.append(column)

    # Time-based split
    unique_hours = np.sort(data["timestamp_hour"].unique())
    split_hour = unique_hours[int(len(unique_hours) * 0.8)]
    train = data[data["timestamp_hour"] < split_hour].copy()
    test = data[data["timestamp_hour"] >= split_hour].copy()

    # Camera average from the training data only (no peeking at the test set)
    camera_average = train.groupby("camera_id")["vehicles"].mean()
    train["camera_average"] = train["camera_id"].map(camera_average)
    test["camera_average"] = test["camera_id"].map(camera_average)
    feature_columns = feature_columns + ["camera_average"]

    # Fill missing feature values with the training median
    for column in feature_columns:
        train[column] = train[column].astype(float)
        test[column] = test[column].astype(float)
        median = train[column].median()
        train[column] = train[column].fillna(median)
        test[column] = test[column].fillna(median)

    x_train = train[feature_columns]
    y_train = train["vehicles"]
    x_test = test[feature_columns]
    y_test = test["vehicles"]

    # Baseline: average of the same camera at the same hour in training data
    baseline_table = train.groupby(["camera_id", "hour"])["vehicles"].mean()
    baseline_prediction = []
    for index, row in test.iterrows():
        key = (row["camera_id"], row["hour"])
        if key in baseline_table.index:
            baseline_prediction.append(baseline_table[key])
        else:
            baseline_prediction.append(row["camera_average"])
    baseline_prediction = np.array(baseline_prediction)

    models = {
        "Linear Regression": Pipeline([("scale", StandardScaler()), ("model", LinearRegression())]),
        "Decision Tree": DecisionTreeRegressor(max_depth=10, min_samples_leaf=20, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=300, max_depth=16, min_samples_leaf=5,
                                               n_jobs=-1, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, max_depth=4,
                                                       learning_rate=0.05, random_state=42),
    }

    results = []

    def score(name, prediction):
        results.append({
            "model": name,
            "MAE": mean_absolute_error(y_test, prediction),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, prediction))),
            "R2": r2_score(y_test, prediction),
        })

    score("Baseline (camera x hour average)", baseline_prediction)
    predictions = test[["camera_id", "timestamp_hour", "vehicles"]].copy()
    predictions["Baseline"] = baseline_prediction

    for name, model in models.items():
        print("  training", name)
        model.fit(x_train, y_train)
        prediction = model.predict(x_test)
        score(name, prediction)
        predictions[name] = prediction

    results = pd.DataFrame(results)

    forest = models["Random Forest"]
    importance = pd.DataFrame({
        "feature": feature_columns,
        "importance": forest.feature_importances_,
    }).sort_values("importance", ascending=False)
    importance["family"] = importance["feature"].apply(feature_family)

    split_info = {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "split_time": str(pd.Timestamp(split_hour)),
        "features": feature_columns,
    }
    return results, importance, predictions, split_info


# %% [markdown]
# ## 3.6 Anomaly detection
# For every camera-hour we compare traffic with its normal level (same
# camera, same hour, weekday or weekend) using a robust z-score based on the
# median and MAD (median absolute deviation), which is not pulled around by
# the outliers we are trying to find.

# %%
def find_anomalies(hourly, threshold=4.0, min_difference=0.03):
    group_columns = ["camera_id", "hour", "is_weekend"]
    data = hourly.copy()

    median = data.groupby(group_columns)["occupancy"].transform("median")
    absolute_deviation = (data["occupancy"] - median).abs()
    mad = absolute_deviation.groupby([data[c] for c in group_columns]).transform("median")
    # Avoid dividing by zero when a camera is almost constant
    mad = mad.clip(lower=0.005)

    data["expected_occupancy"] = median
    data["robust_z"] = (data["occupancy"] - median) / (1.4826 * mad)
    data["anomaly_type"] = np.where(data["robust_z"] > 0, "much busier than normal", "much quieter than normal")

    # Must be unusual in relative terms AND by a meaningful amount of road space
    is_unusual = data["robust_z"].abs() >= threshold
    is_big = (data["occupancy"] - median).abs() >= min_difference
    has_enough_images = data["n_images"] >= 2
    anomalies = data[is_unusual & is_big & has_enough_images]

    keep = ["camera_id", "camera_name", "timestamp_hour", "occupancy", "expected_occupancy",
            "vehicles", "robust_z", "anomaly_type", "precipitation", "is_holiday", "lat", "lon"]
    keep = [column for column in keep if column in anomalies.columns]
    anomalies = anomalies[keep].sort_values("robust_z", key=abs, ascending=False)
    return anomalies


# %% [markdown]
# ## 3.7 Key insights
# Turn the numbers into short sentences for the dashboard and the video.

# %%
def write_insights(hourly, rain_summary, lag_table, clusters, results, importance, anomalies):
    insights = []

    # Rush hour
    city_by_hour = hourly.groupby("hour")["occupancy"].mean()
    peak_hour = int(city_by_hour.idxmax())
    quiet_hour = int(city_by_hour.idxmin())
    insights.append(
        f"Across all cameras the road is fullest at {peak_hour:02d}:00 and emptiest at {quiet_hour:02d}:00; "
        f"peak occupancy is {city_by_hour.max() / city_by_hour.min():.1f}x the quietest hour."
    )

    # Weekday vs weekend
    by_day_type = hourly.groupby("day_type")["vehicles"].mean()
    if "weekday" in by_day_type and "weekend" in by_day_type:
        change = (by_day_type["weekend"] / by_day_type["weekday"] - 1) * 100
        insights.append(f"Weekends have {abs(change):.0f}% {'fewer' if change < 0 else 'more'} vehicles per image than weekdays.")
    if "holiday" in by_day_type and "weekday" in by_day_type:
        change = (by_day_type["holiday"] / by_day_type["weekday"] - 1) * 100
        insights.append(f"Public holidays have {abs(change):.0f}% {'fewer' if change < 0 else 'more'} vehicles than normal weekdays.")

    # Motorcycles
    share = hourly.groupby("camera_id")["motorcycle_share"].mean().dropna()
    if len(share) > 0:
        city_share = hourly["motorcycle"].sum() / hourly["vehicles"].sum()
        insights.append(
            f"Motorcycles are {city_share:.0%} of all detected vehicles, ranging from "
            f"{share.min():.0%} to {share.max():.0%} between cameras."
        )

    # Rain
    if rain_summary is not None and "vehicles_relative" in rain_summary:
        parts = []
        for column, label in [("vehicles_relative", "vehicle count"), ("occupancy_relative", "road occupancy")]:
            if column not in rain_summary:
                continue
            change = rain_summary[column]["change_percent"]
            p_value = rain_summary[column]["p_value"]
            verdict = "significant" if p_value < 0.05 else "not significant"
            parts.append(f"{label} {change:+.1f}% ({verdict}, p = {p_value:.2g})")
        insights.append(
            "Compared with the normal level for the same camera and hour, daytime rain changes "
            + " and ".join(parts) + "."
        )
        vehicles_change = rain_summary["vehicles_relative"]["change_percent"]
        occupancy_change = rain_summary.get("occupancy_relative", {}).get("change_percent", 0)
        if occupancy_change > 5 and vehicles_change < occupancy_change / 2:
            insights.append(
                "Rain fills the road more than it adds vehicles: cars slow down and bunch up, "
                "so each vehicle takes up road space for longer (congestion, not more demand)."
            )

    # PM2.5
    if lag_table is not None and lag_table["correlation_without_daily_cycle"].notna().sum() > 0:
        best = lag_table.loc[lag_table["correlation_without_daily_cycle"].idxmax()]
        insights.append(
            f"After removing the daily cycle, unusually heavy traffic is followed by unusually high PM2.5 "
            f"{int(best['lag_hours'])} hours later (r = {best['correlation_without_daily_cycle']:.2f}, "
            f"source: {best['pm25_source']})."
        )

    # Clusters
    if clusters is not None:
        counts = clusters["cluster_name"].value_counts()
        parts = [f"{count} {name.lower()}" for name, count in counts.items()]
        insights.append("KMeans grouped the cameras by daily rhythm into: " + ", ".join(parts) + ".")

    # Model
    if results is not None:
        best_model = results.loc[results["MAE"].idxmin()]
        baseline = results[results["model"].str.startswith("Baseline")].iloc[0]
        improvement = (1 - best_model["MAE"] / baseline["MAE"]) * 100
        insights.append(
            f"{best_model['model']} predicts hourly vehicle counts with R2 = {best_model['R2']:.2f} "
            f"(MAE {best_model['MAE']:.2f}), {improvement:.0f}% lower error than the camera x hour baseline."
        )
        family = importance.groupby("family")["importance"].sum().sort_values(ascending=False)
        insights.append(
            "Feature importance by group: " + ", ".join(f"{name} {value:.0%}" for name, value in family.items()) + "."
        )

    # Anomalies
    if anomalies is not None and len(anomalies) > 0:
        busiest = anomalies.iloc[0]
        name = busiest.get("camera_name", busiest["camera_id"])
        holiday_note = ""
        if "is_holiday" in anomalies.columns:
            holiday_count = int(anomalies["is_holiday"].sum())
            if holiday_count > 0:
                holiday_note = f" {holiday_count} of them fall on a public holiday, which explains the quiet roads."
        insights.append(
            f"{len(anomalies)} unusual camera-hours were found; the strongest was at {name} on "
            f"{pd.Timestamp(busiest['timestamp_hour']):%a %d %b %H:00} ({busiest['anomaly_type']})." + holiday_note
        )

    # Night detection reliability
    if "is_night" in hourly.columns:
        day_conf = hourly.loc[hourly["is_night"] == False, "mean_confidence"].mean()
        night_conf = hourly.loc[hourly["is_night"] == True, "mean_confidence"].mean()
        if not np.isnan(day_conf) and not np.isnan(night_conf) and night_conf < day_conf - 0.03:
            # make_detector_variants.py sets BKK_DETECTOR_NAME when the counts come from another detector
            detector_name = os.environ.get("BKK_DETECTOR_NAME", "YOLO")
            insights.append(
                f"{detector_name} confidence drops from {day_conf:.2f} in daylight to {night_conf:.2f} at night, "
                f"so night counts are likely under-estimates."
            )

    return insights


# %% [markdown]
# ## Run everything

# %%
def main():
    print("3.1 Building hourly table...")
    hourly = build_hourly_table()
    hourly = merge_external_data(hourly)
    hourly = add_relative_traffic(hourly)
    print(f"  {len(hourly)} camera-hours, {hourly['camera_id'].nunique()} cameras")

    print("3.2 Rain effect...")
    rain_summary, rain_by_camera = rain_effect(hourly)
    if rain_by_camera is not None:
        rain_by_camera.to_csv(data_path("rain_effect_by_camera.csv"), index=False)

    print("3.3 Traffic vs PM2.5...")
    lag_table, city_hourly = pm25_lag_correlation(hourly)
    if lag_table is not None:
        lag_table.to_csv(data_path("pm25_lag_correlation.csv"), index=False)
        city_hourly.to_csv(data_path("city_hourly.csv"), index=False)

    print("3.4 Clustering cameras...")
    clusters, cluster_scores, best_k = cluster_cameras(hourly)
    clusters.to_csv(data_path("camera_clusters.csv"), index=False)
    cluster_scores.to_csv(data_path("cluster_scores.csv"), index=False)
    print(f"  best k = {best_k}")
    hourly = pd.merge(hourly, clusters, on="camera_id", how="left")

    print("3.5 Training prediction models...")
    results, importance, predictions, split_info = train_models(hourly)
    results.to_csv(data_path("model_results.csv"), index=False)
    importance.to_csv(data_path("feature_importance.csv"), index=False)
    predictions.to_csv(data_path("model_predictions.csv"), index=False)
    print(results)

    print("3.6 Anomalies...")
    anomalies = find_anomalies(hourly)
    anomalies.to_csv(data_path("anomalies.csv"), index=False)
    print(f"  {len(anomalies)} anomalies")

    print("3.7 Insights...")
    insights = write_insights(hourly, rain_summary, lag_table, clusters, results, importance, anomalies)
    for line in insights:
        print("  -", line)

    summary = {
        "insights": insights,
        "rain_summary": rain_summary,
        "model_split": split_info,
        "best_k": best_k,
    }
    with open(data_path("analysis_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    hourly.to_csv(data_path("analysis_hourly.csv"), index=False)
    print("Done. Saved analysis_hourly.csv and results in", DATA_DIR)


if __name__ == "__main__":
    main()
