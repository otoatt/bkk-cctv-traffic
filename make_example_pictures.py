"""
One example picture per camera, for the online dashboard (the 61,319 pictures are not uploaded).

For every camera we take a weekday picture at 17:00 (the evening rush hour) with the middle amount of
traffic of that hour, so it is a normal picture, not the busiest one. The Camera explorer draws
RF-DETR's boxes and the covered part on it, like on our own computer.

Makes data/example_pictures/<camera_id>.jpg and data/example_pictures/examples.csv.
Run: python -X utf8 make_example_pictures.py
"""

import os
import shutil

import pandas as pd

import config

TABLE = os.path.join(config.DATA_DIR, "variants", f"rfdetr_{config.CONFIDENCE:.2f}", "traffic_clean.csv")
OUT_DIR = os.path.join(config.DATA_DIR, "example_pictures")
RUSH_HOUR = 17


def picture_file(row):
    if os.path.exists(row["file_path"]):
        return row["file_path"]
    return os.path.join(config.DATASET_DIR, str(row["camera_id"]), row["file_name"])


def main():
    pictures = pd.read_csv(TABLE, dtype={"camera_id": str}, parse_dates=["timestamp"])
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for camera_id, camera in pictures.groupby("camera_id"):
        weekday = camera[camera["timestamp"].dt.dayofweek < 5]
        if len(weekday) == 0:
            weekday = camera
        # The hour closest to 17:00 that has pictures, then the picture with the middle occupancy
        hour = min(weekday["timestamp"].dt.hour.unique(), key=lambda h: abs(h - RUSH_HOUR))
        in_hour = weekday[weekday["timestamp"].dt.hour == hour].sort_values("occupancy")
        row = in_hour.iloc[len(in_hour) // 2]
        source = picture_file(row)
        if not os.path.exists(source):
            print(f"camera {camera_id}: picture not found")
            continue
        shutil.copyfile(source, os.path.join(OUT_DIR, f"{camera_id}.jpg"))
        rows.append(row[["camera_id", "file_name", "timestamp", "occupancy", "vehicles",
                         "car", "motorcycle", "bus", "truck"]])
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT_DIR, "examples.csv"), index=False, encoding="utf-8")
    print(f"{len(table)} example pictures in {OUT_DIR}")


if __name__ == "__main__":
    main()
