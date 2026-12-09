# %% [markdown]
# # Camera locations
# The camera locations were given with the pictures, in `cctv_info.csv` (names, latitude and longitude of all 100 cameras).
# `data/cctv_info.csv` is that file without the cameras' network addresses.
#
# This script saves them as `data/cameras.csv`, the file that all the other steps read.
#
# Run this after Step 1 and before Step 2: `python -X utf8 camera_locations.py`

# %%
import os

import pandas as pd

import config

CAMERAS_CSV = os.path.join(config.DATA_DIR, "cameras.csv")
GIVEN_CSV = os.path.join(config.DATA_DIR, "cctv_info.csv")


# %%
def main():
    given = pd.read_csv(GIVEN_CSV, dtype={"camera_id": str}, encoding="utf-8-sig").sort_values("camera_id")
    cameras = pd.DataFrame({
        "camera_id": given["camera_id"],
        "camera_name": given["location"].fillna("").str.replace("-", " ").str.strip(),
        "direction": given["location_detail"].fillna("").str.replace("-", " ").str.strip(),
        "name_en": given["location_en"], "lat": given["latitude"], "lon": given["longitude"], "location_source": "given"})
    assert cameras[["lat", "lon"]].notna().all().all(), "A camera has no location"
    cameras.to_csv(CAMERAS_CSV, index=False)
    print(f"Saved {len(cameras)} cameras to {CAMERAS_CSV}")


if __name__ == "__main__":
    main()
