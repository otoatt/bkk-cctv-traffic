# %% [markdown]
# # Step 3 for every detector and confidence threshold
# The dashboard lets you choose the detector (YOLOv8s or RF-DETR 2XLarge) and a confidence threshold.
# So that *everything* follows that choice, including Step 3's results (insight text, rain effect,
# PM2.5 lag, camera groups, prediction models, anomalies), Step 3 is re-run once per combination.
#
# Each combination gets its own folder, data/variants/<yolo|rfdetr>_<threshold>/, holding:
# - traffic_clean.csv: Step 1's table with the object counts taken from that detector at that threshold
#   (from compare_detectors.py: yolo_all_counts.parquet / rfdetr_all_counts.parquet)
# - copies of Step 2's small tables (weather, air quality, sunrise/sunset, holidays, OpenStreetMap, camera grid)
# - all of Step 3's outputs
# The data/ folder itself is not changed. YOLOv8s at 0.25 is the original data/ folder (Step 1's own counts).
#
# Run after compare_detectors.py --all-yolo and --all:
#   python make_detector_variants.py              (skips variants that are already complete)
#   python make_detector_variants.py --workers 3

# %%
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import config

DETECTORS = {
    "yolo": ("YOLOv8s", "yolo_all_counts.parquet"),
    "rfdetr": ("RF-DETR 2XLarge", "rfdetr_all_counts.parquet"),
}
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(17)]   # the dashboard slider: 0.10 ... 0.90
VARIANTS_DIR = os.path.join(config.DATA_DIR, "variants")
COMPARE_DIR = os.path.join(config.DATA_DIR, "detector_comparison")
STEP2_FILES = ["camera_grid.csv", "cameras.csv", "weather_hourly.csv", "sun_daily.csv", "air_quality_hourly.csv",
               "air4thai_pm25_hourly.csv", "holidays.csv", "osm_features.csv"]
COUNT_COLUMNS = ["person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic_light",
                 "vehicles", "occupancy", "mean_confidence"]


def variant_dir(key, threshold):
    return os.path.join(VARIANTS_DIR, f"{key}_{threshold:.2f}")


def is_complete(folder):
    return os.path.exists(os.path.join(folder, "analysis_hourly.csv")) and \
        os.path.exists(os.path.join(folder, "analysis_summary.json"))


def build_inputs(clean, counts, key, threshold):
    """traffic_clean.csv with this detector's counts + copies of Step 2's tables."""
    folder = variant_dir(key, threshold)
    os.makedirs(folder, exist_ok=True)
    at_threshold = counts[np.isclose(counts["threshold"], threshold)].drop(columns="threshold")
    table = clean.drop(columns=[c for c in COUNT_COLUMNS + ["motorcycle_share"] if c in clean.columns])
    table = table.merge(at_threshold, on="file_name", how="left")
    whole_counts = [c for c in COUNT_COLUMNS if c not in ("occupancy", "mean_confidence")]
    table[whole_counts] = table[whole_counts].fillna(0).astype(int)
    table["occupancy"] = table["occupancy"].fillna(0)
    table["motorcycle_share"] = np.where(table["vehicles"] > 0, table["motorcycle"] / table["vehicles"], np.nan)
    table = table[clean.columns]   # same columns, same order as Step 1
    table.to_csv(os.path.join(folder, "traffic_clean.csv"), index=False, encoding="utf-8")
    for name in STEP2_FILES:
        source = os.path.join(config.DATA_DIR, name)
        if os.path.exists(source):
            shutil.copy2(source, os.path.join(folder, name))
    return folder


def run_step3(folder, detector_name):
    env = dict(os.environ, BKK_DATA_DIR=folder, BKK_DETECTOR_NAME=detector_name, PYTHONUTF8="1")
    with open(os.path.join(folder, "step3_log.txt"), "w", encoding="utf-8") as log:
        result = subprocess.run([sys.executable, "-X", "utf8", os.path.join(config.PROJECT_DIR, "step3_data_science.py")],
                                cwd=config.PROJECT_DIR, env=env, stdout=log, stderr=subprocess.STDOUT)
    return result.returncode


def main():
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
    clean = pd.read_csv(os.path.join(config.DATA_DIR, "traffic_clean.csv"), dtype={"camera_id": str})

    jobs = []
    for key, (detector_name, count_file) in DETECTORS.items():
        count_path = os.path.join(COMPARE_DIR, count_file)
        if not os.path.exists(count_path):
            print(f"Skipping {detector_name}: {count_file} not found")
            continue
        counts = pd.read_parquet(count_path)
        counts["file_name"] = counts["file_name"].astype(str)
        for threshold in THRESHOLDS:
            if key == "yolo" and threshold == 0.25:
                continue   # that is the original data/ folder
            folder = variant_dir(key, threshold)
            if is_complete(folder):
                continue
            build_inputs(clean, counts, key, threshold)
            jobs.append((folder, detector_name))
    print(f"{len(jobs)} variants to analyse with {workers} at a time", flush=True)

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_step3, folder, name): folder for folder, name in jobs}
        for done_count, future in enumerate(futures, start=1):
            code = future.result()
            folder = futures[future]
            status = "ok" if code == 0 and is_complete(folder) else f"FAILED (exit {code}, see step3_log.txt)"
            print(f"  {done_count}/{len(jobs)} {os.path.basename(folder)}: {status} "
                  f"({(time.perf_counter() - started) / 60:.1f} min)", flush=True)
    print("Done. Variants in", VARIANTS_DIR)


if __name__ == "__main__":
    main()
