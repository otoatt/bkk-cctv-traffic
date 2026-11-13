# %% [markdown]
# # Step 1: Data Engineering
# Turn ~62,000 raw Bangkok CCTV images into one clean table.
#
# What this step does:
# 1. Build an inventory of every image file (camera id, file path, size)
# 2. Read the capture time of each image (from the file name, EXIF, or file date)
# 3. Find the camera location file (if the dataset has one)
# 4. Measure image quality (brightness, contrast, sharpness, colourfulness, hash)
# 5. Flag bad images: corrupt, blank, frozen feed, "offline" placeholder, too dark
# 6. Run YOLO object detection to count cars, motorcycles, buses, trucks, people
# 7. Join everything into one clean table with time features
#
# Run this in Google Colab with a GPU (Runtime > Change runtime type > T4 GPU).
# The detection part saves progress every few hundred images, so if Colab
# disconnects you can just run it again and it continues where it stopped.

# %%
# In Colab, run these first:
# %pip install ultralytics
# from google.colab import drive
# drive.mount('/content/drive')

# %%
import os
import re
import json
import hashlib
from datetime import datetime

import numpy as np
import pandas as pd
from PIL import Image, ExifTags

import config

config.make_output_folders()

INVENTORY_CSV = os.path.join(config.DATA_DIR, "image_inventory.csv")
QUALITY_CSV = os.path.join(config.DATA_DIR, "image_quality.csv")
DETECTIONS_CSV = os.path.join(config.DATA_DIR, "detections.csv")
CAMERAS_CSV = os.path.join(config.DATA_DIR, "cameras.csv")
CLEAN_CSV = os.path.join(config.DATA_DIR, "traffic_clean.csv")

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

# %% [markdown]
# ## 1.1 Image inventory
# We assume each camera has its own sub-folder (folder name = camera id).
# If the images are all in one folder instead, the camera id is taken from
# the part of the file name before the first underscore.

# %%
def find_camera_id(file_path, dataset_dir):
    relative_path = os.path.relpath(file_path, dataset_dir)
    parts = relative_path.split(os.sep)

    if len(parts) >= 2:
        # dataset_dir/<camera_id>/.../image.jpg
        return parts[0]

    # dataset_dir/image.jpg  ->  use the file name prefix
    file_name = os.path.splitext(parts[0])[0]
    return file_name.split("_")[0]


def build_inventory(dataset_dir):
    rows = []
    for folder, sub_folders, files in os.walk(dataset_dir):
        for file_name in files:
            extension = os.path.splitext(file_name)[1].lower()
            if extension not in IMAGE_EXTENSIONS:
                continue

            file_path = os.path.join(folder, file_name)
            rows.append({
                "camera_id": find_camera_id(file_path, dataset_dir),
                "file_name": file_name,
                "file_path": file_path,
                "file_size_kb": os.path.getsize(file_path) / 1024,
            })

    inventory = pd.DataFrame(rows)
    return inventory


# %% [markdown]
# ## 1.2 Capture time of each image
# We try three ways, in order of how much we trust them:
# 1. A date and time written inside the file name (most scrapers do this)
# 2. The EXIF "DateTime" tag stored inside the image
# 3. The file's modified date (least reliable, only used as a last resort)
#
# We also keep a `timestamp_source` column so we know which way was used.

# %%
# Each pattern captures year, month, day, hour, minute, and optionally second.
# Example names they match:
#   cam01_2026-10-08_14-30-00.jpg     2026-10-08 14:30:00.jpg
#   20261008_143000.jpg               20261008143000.jpg
#   2026-10-08T14_30.jpg
DATETIME_PATTERNS = [
    r"(\d{4})-(\d{2})-(\d{2})[ _T](\d{2})[-:._](\d{2})(?:[-:._](\d{2}))?",
    r"(\d{4})(\d{2})(\d{2})[ _\-T]?(\d{2})(\d{2})(\d{2})?",
    r"(\d{4})_(\d{2})_(\d{2})_(\d{2})_(\d{2})(?:_(\d{2}))?",
]

# A 10-digit Unix timestamp such as 1791531000 (seconds since 1970)
UNIX_PATTERN = r"(?<!\d)(1[6-9]\d{8})(?!\d)"


def timestamp_from_file_name(file_name):
    for pattern in DATETIME_PATTERNS:
        match = re.search(pattern, file_name)
        if match is None:
            continue

        year = int(match.group(1))
        month = int(match.group(2))
        day = int(match.group(3))
        hour = int(match.group(4))
        minute = int(match.group(5))
        second = 0
        if match.group(6) is not None:
            second = int(match.group(6))

        try:
            return datetime(year, month, day, hour, minute, second)
        except ValueError:
            # e.g. month 13, so this pattern matched the wrong digits
            continue

    match = re.search(UNIX_PATTERN, file_name)
    if match is not None:
        unix_seconds = int(match.group(1))
        utc_time = pd.Timestamp(unix_seconds, unit="s", tz="UTC")
        local_time = utc_time.tz_convert(config.TIMEZONE).tz_localize(None)
        return local_time.to_pydatetime()

    return None


def timestamp_from_exif(file_path):
    try:
        image = Image.open(file_path)
        exif = image.getexif()
    except Exception:
        return None

    for tag_id, value in exif.items():
        tag_name = ExifTags.TAGS.get(tag_id, "")
        if tag_name in ["DateTimeOriginal", "DateTime"]:
            try:
                return datetime.strptime(str(value), "%Y:%m:%d %H:%M:%S")
            except ValueError:
                return None
    return None


def timestamp_from_file_date(file_path):
    modified_seconds = os.path.getmtime(file_path)
    utc_time = pd.Timestamp(modified_seconds, unit="s", tz="UTC")
    local_time = utc_time.tz_convert(config.TIMEZONE).tz_localize(None)
    return local_time.to_pydatetime()


def add_timestamps(inventory):
    timestamps = []
    sources = []

    for index, row in inventory.iterrows():
        timestamp = timestamp_from_file_name(row["file_name"])
        source = "file_name"

        if timestamp is None:
            timestamp = timestamp_from_exif(row["file_path"])
            source = "exif"

        if timestamp is None:
            timestamp = timestamp_from_file_date(row["file_path"])
            source = "file_date"

        timestamps.append(timestamp)
        sources.append(source)

    inventory["timestamp"] = pd.to_datetime(timestamps)
    inventory["timestamp_source"] = sources
    return inventory


# %% [markdown]
# ## 1.3 Camera locations
# The slides show a map of the 100 cameras, so the dataset likely includes a
# table of camera locations. We search the dataset folder for any CSV, Excel
# or JSON file that has latitude and longitude columns, finding the columns
# by their header names (not by position).

# %%
ID_COLUMN_NAMES = ["camera_id", "cam_id", "cameraid", "id", "camera", "cctv_id", "code"]
NAME_COLUMN_NAMES = ["camera_name", "name", "location", "location_name", "description", "title"]
LAT_COLUMN_NAMES = ["lat", "latitude", "y"]
LON_COLUMN_NAMES = ["lon", "lng", "long", "longitude", "x"]


def find_column(table, candidate_names):
    """Return the real column name that matches one of the candidates, or None."""
    for column in table.columns:
        cleaned = str(column).strip().lower().replace(" ", "_")
        if cleaned in candidate_names:
            return column
    return None


def read_any_table(file_path):
    extension = os.path.splitext(file_path)[1].lower()
    if extension == ".csv":
        return pd.read_csv(file_path)
    if extension in [".xlsx", ".xls"]:
        return pd.read_excel(file_path)
    if extension == ".json":
        with open(file_path, encoding="utf-8") as f:
            content = json.load(f)
        if isinstance(content, dict):
            # e.g. {"cameras": [...]} -> use the first list inside
            for value in content.values():
                if isinstance(value, list):
                    content = value
                    break
        return pd.DataFrame(content)
    return None


def find_camera_table(dataset_dir):
    for folder, sub_folders, files in os.walk(dataset_dir):
        for file_name in files:
            if os.path.splitext(file_name)[1].lower() not in [".csv", ".xlsx", ".xls", ".json"]:
                continue

            file_path = os.path.join(folder, file_name)
            try:
                table = read_any_table(file_path)
            except Exception:
                continue
            if table is None:
                continue

            lat_column = find_column(table, LAT_COLUMN_NAMES)
            lon_column = find_column(table, LON_COLUMN_NAMES)
            if lat_column is not None and lon_column is not None:
                print("Found camera location table:", file_path)
                return table
    return None


def build_camera_table(inventory, dataset_dir):
    camera_ids = sorted(inventory["camera_id"].unique())
    cameras = pd.DataFrame({"camera_id": camera_ids})

    source_table = find_camera_table(dataset_dir)

    if source_table is None:
        print("No camera location table found in the dataset folder.")
        print("Fill in lat/lon in data/cameras.csv by hand, then run Step 2.")
        cameras["camera_name"] = cameras["camera_id"]
        cameras["lat"] = np.nan
        cameras["lon"] = np.nan
        return cameras

    id_column = find_column(source_table, ID_COLUMN_NAMES)
    name_column = find_column(source_table, NAME_COLUMN_NAMES)
    lat_column = find_column(source_table, LAT_COLUMN_NAMES)
    lon_column = find_column(source_table, LON_COLUMN_NAMES)

    locations = pd.DataFrame()
    locations["camera_id"] = source_table[id_column].astype(str).str.strip()
    if name_column is not None:
        locations["camera_name"] = source_table[name_column].astype(str)
    else:
        locations["camera_name"] = locations["camera_id"]
    locations["lat"] = pd.to_numeric(source_table[lat_column], errors="coerce")
    locations["lon"] = pd.to_numeric(source_table[lon_column], errors="coerce")
    locations = locations.drop_duplicates(subset="camera_id")

    cameras = pd.merge(cameras, locations, on="camera_id", how="left")
    missing = cameras["lat"].isna().sum()
    print(f"Matched locations for {len(cameras) - missing} of {len(cameras)} cameras")
    return cameras


# %% [markdown]
# ## 1.4 Image quality measurements
# For each image we compute a few simple numbers:
# - **brightness**: average gray level (0 = black, 255 = white)
# - **contrast**: standard deviation of gray levels (low = flat / foggy image)
# - **sharpness**: variance of the Laplacian (low = blurry, e.g. rain on the lens)
# - **colorfulness**: how saturated the colours are (low at night / in haze)
# - **dhash**: a 64-bit "fingerprint" of what the picture looks like. Similar
#   pictures get similar hashes (kept for information; too coarse to remove
#   pictures with, because different road scenes can share one dhash)
# - **pixel_md5**: an exact fingerprint of the pixels. Only a stuck feed or a
#   placeholder graphic gives exactly the same pixels twice; a live camera
#   always has a little noise
#
# Images are shrunk to 320 px wide first, which keeps this fast.

# %%
def difference_hash(gray_image):
    """
    dHash: shrink to 9x8, then for each row compare each pixel with its
    right-hand neighbour. 8 rows x 8 comparisons = 64 bits.
    Similar-looking images get similar hashes.
    """
    small = gray_image.resize((9, 8), Image.BILINEAR)
    pixels = np.array(small, dtype=np.int32)
    left = pixels[:, :-1]
    right = pixels[:, 1:]
    bits = (left > right).flatten()

    value = 0
    for bit in bits:
        value = value * 2 + int(bit)
    return f"{value:016x}"


def laplacian_variance(gray_array):
    """Edge strength: sum of the 4 neighbours minus 4 x the centre pixel."""
    center = gray_array[1:-1, 1:-1]
    up = gray_array[:-2, 1:-1]
    down = gray_array[2:, 1:-1]
    left = gray_array[1:-1, :-2]
    right = gray_array[1:-1, 2:]
    laplacian = up + down + left + right - 4 * center
    return float(laplacian.var())


def colorfulness(rgb_array):
    """Hasler and Suesstrunk (2003) colourfulness measure."""
    red = rgb_array[:, :, 0]
    green = rgb_array[:, :, 1]
    blue = rgb_array[:, :, 2]
    rg = red - green
    yb = 0.5 * (red + green) - blue
    std_part = np.sqrt(rg.std() ** 2 + yb.std() ** 2)
    mean_part = np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    return float(std_part + 0.3 * mean_part)


def measure_image(file_path):
    result = {
        "file_path": file_path,
        "is_corrupt": False,
        "width": np.nan,
        "height": np.nan,
        "brightness": np.nan,
        "contrast": np.nan,
        "sharpness": np.nan,
        "colorfulness": np.nan,
        "dhash": None,
        "pixel_md5": None,
    }

    try:
        image = Image.open(file_path)
        image.load()
        image = image.convert("RGB")
    except Exception:
        result["is_corrupt"] = True
        return result

    result["width"] = image.width
    result["height"] = image.height

    new_width = 320
    new_height = max(1, int(image.height * new_width / image.width))
    small = image.resize((new_width, new_height), Image.BILINEAR)

    rgb_array = np.array(small, dtype=np.float32)
    gray_image = small.convert("L")
    gray_array = np.array(gray_image, dtype=np.float32)

    result["brightness"] = float(gray_array.mean())
    result["contrast"] = float(gray_array.std())
    result["sharpness"] = laplacian_variance(gray_array)
    result["colorfulness"] = colorfulness(rgb_array)
    result["dhash"] = difference_hash(gray_image)
    result["pixel_md5"] = hashlib.md5(np.array(gray_image, dtype=np.uint8).tobytes()).hexdigest()
    return result


def measure_all_images(inventory, save_every=2000):
    """Measures every image. Saves progress so it can be resumed."""
    done_paths = set()
    if os.path.exists(QUALITY_CSV):
        done = pd.read_csv(QUALITY_CSV)
        done_paths = set(done["file_path"])
        print(f"Resuming: {len(done_paths)} images already measured")

    todo = inventory[~inventory["file_path"].isin(done_paths)]
    rows = []
    for count, file_path in enumerate(todo["file_path"], start=1):
        rows.append(measure_image(file_path))

        if count % save_every == 0 or count == len(todo):
            batch = pd.DataFrame(rows)
            write_header = not os.path.exists(QUALITY_CSV)
            batch.to_csv(QUALITY_CSV, mode="a", header=write_header, index=False)
            rows = []
            print(f"Measured {count}/{len(todo)} images")

    return pd.read_csv(QUALITY_CSV)


# %% [markdown]
# ## 1.5 Flag bad images
# - **is_blank**: almost one flat colour (camera offline: in this dataset all-white frames)
# - **is_frozen**: same picture as the previous image from the same camera
#   (the feed got stuck, so this is not a new observation)
# - **is_placeholder**: exactly the same pixels appear in several different cameras,
#   which means it is an "image not available" graphic, not a road
# - **is_dark**: very low brightness, so detection will under-count
#
# Dark images are kept (night traffic is interesting) but marked, so the
# analysis can treat them carefully. The other flags remove the image.

# %%
def hash_distance(hash_a, hash_b):
    """Number of bits that differ between two hex hashes."""
    if pd.isna(hash_a) or pd.isna(hash_b):
        return 64
    different_bits = int(hash_a, 16) ^ int(hash_b, 16)
    return bin(different_bits).count("1")


def add_quality_flags(images):
    images = images.sort_values(["camera_id", "timestamp"]).reset_index(drop=True)

    # Blank image
    images["is_blank"] = images["contrast"] < config.BLANK_STD_THRESHOLD

    # How different each image looks from the previous one of the same camera
    # (kept for information: 0-2 bits = looks the same)
    images["previous_hash"] = images.groupby("camera_id")["dhash"].shift(1)
    distances = []
    for index, row in images.iterrows():
        distances.append(hash_distance(row["dhash"], row["previous_hash"]))
    images["hash_distance_to_previous"] = distances

    # Frozen feed: EXACTLY the same pixels as the previous image.
    # We do not use the looser dhash here, because an empty road at 3 am
    # really does look almost the same every 15 minutes, and those images
    # are real observations (zero traffic), not a broken camera.
    images["previous_md5"] = images.groupby("camera_id")["pixel_md5"].shift(1)
    images["is_frozen"] = images["pixel_md5"].notna() & (images["pixel_md5"] == images["previous_md5"])

    # Placeholder: exactly the same picture (identical pixels) in several different cameras,
    # e.g. a "camera offline" graphic or an all-white frame.
    # We first matched the 9x8 dHash here, but ordinary road scenes (bright road in the middle,
    # trees on both sides) share the same dHash across cameras, so 552 real pictures were
    # removed by mistake. A real placeholder graphic is pixel-identical, so we match pixel_md5.
    cameras_per_picture = images.groupby("pixel_md5")["camera_id"].nunique()
    placeholder_pictures = cameras_per_picture[cameras_per_picture >= config.PLACEHOLDER_MIN_CAMERAS].index
    images["is_placeholder"] = images["pixel_md5"].isin(placeholder_pictures)

    # Same timestamp twice for one camera (downloaded twice)
    images["is_duplicate_time"] = images.duplicated(subset=["camera_id", "timestamp"], keep="first")

    # Dark image (kept, but marked)
    images["is_dark"] = images["brightness"] < config.DARK_BRIGHTNESS_THRESHOLD

    images["is_usable"] = (
        (images["is_corrupt"] == False)
        & (images["is_blank"] == False)
        & (images["is_frozen"] == False)
        & (images["is_placeholder"] == False)
        & (images["is_duplicate_time"] == False)
    )

    images = images.drop(columns=["previous_hash", "previous_md5"])
    return images


def print_quality_report(images):
    print("Total images:", len(images))
    for flag in ["is_corrupt", "is_blank", "is_frozen", "is_placeholder", "is_duplicate_time", "is_dark"]:
        count = int(images[flag].sum())
        print(f"  {flag:<20} {count:>7}  ({count / len(images):.1%})")
    usable = int(images["is_usable"].sum())
    print(f"  usable images        {usable:>7}  ({usable / len(images):.1%})")


# %% [markdown]
# ## 1.6 Object detection with YOLO
# We use a YOLOv8 model pre-trained on the COCO dataset (same as the Week 4
# object detection notebook). COCO already has the classes we need: car,
# motorcycle, bus, truck, bicycle, person and traffic light.
#
# From each image we keep:
# - the number of each object type
# - **occupancy**: total area of vehicle boxes / image area. This is a better
#   congestion measure than counts, because in a jam the cars overlap and
#   YOLO counts fewer of them, but they still cover a lot of the road.
# - the colour of any traffic light (red / yellow / green) using a simple
#   HSV colour check on the light's box

# %%
def traffic_light_colour(rgb_crop):
    """Very simple rule: which of red / yellow / green has the most bright pixels."""
    if rgb_crop.size == 0:
        return "unknown"

    hsv = np.array(Image.fromarray(rgb_crop).convert("HSV"), dtype=np.int32)
    hue = hsv[:, :, 0] * 360 / 255       # PIL hue is 0-255, convert to degrees
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    bright = (saturation > 100) & (value > 150)
    red_pixels = (bright & ((hue < 20) | (hue > 330))).sum()
    yellow_pixels = (bright & (hue >= 20) & (hue < 70)).sum()
    green_pixels = (bright & (hue >= 90) & (hue < 200)).sum()

    counts = {"red": red_pixels, "yellow": yellow_pixels, "green": green_pixels}
    best_colour = max(counts, key=counts.get)
    if counts[best_colour] < 5:
        return "unknown"
    return best_colour


def summarise_result(result, file_path):
    row = {"file_path": file_path}
    for class_name in config.YOLO_CLASSES.values():
        row[class_name] = 0
    row["red_light"] = 0
    row["green_light"] = 0

    image_height, image_width = result.orig_shape
    image_area = image_height * image_width
    vehicle_area = 0.0
    confidences = []

    rgb_image = result.orig_img[:, :, ::-1]  # YOLO gives BGR, flip to RGB

    boxes = result.boxes
    for i in range(len(boxes)):
        class_id = int(boxes.cls[i].item())
        if class_id not in config.YOLO_CLASSES:
            continue

        class_name = config.YOLO_CLASSES[class_id]
        row[class_name] = row[class_name] + 1

        x0, y0, x1, y1 = boxes.xyxy[i].cpu().numpy().astype(int)

        if class_name in config.VEHICLE_COLUMNS:
            vehicle_area = vehicle_area + (x1 - x0) * (y1 - y0)
            confidences.append(float(boxes.conf[i].item()))

        if class_name == "traffic_light":
            colour = traffic_light_colour(rgb_image[y0:y1, x0:x1])
            if colour == "red":
                row["red_light"] = row["red_light"] + 1
            if colour == "green":
                row["green_light"] = row["green_light"] + 1

    row["vehicles"] = sum(row[name] for name in config.VEHICLE_COLUMNS)
    # Overlapping boxes can make this above 1, so cap it
    row["occupancy"] = min(vehicle_area / image_area, 1.0)
    if len(confidences) > 0:
        row["mean_confidence"] = float(np.mean(confidences))
    else:
        row["mean_confidence"] = np.nan
    return row


def save_annotated_sample(result, camera_id):
    """Keep one image with boxes drawn per camera, for the dashboard."""
    out_path = os.path.join(config.SAMPLE_IMAGE_DIR, f"{camera_id}.jpg")
    if os.path.exists(out_path):
        return
    plotted = result.plot()                 # BGR numpy array with boxes
    image = Image.fromarray(plotted[:, :, ::-1])
    image.thumbnail((640, 640))
    image.save(out_path, quality=85)


def run_detection(images):
    from ultralytics import YOLO

    model = YOLO(config.YOLO_MODEL)
    device = config.pick_yolo_device()
    print("YOLO device:", device)

    done_paths = set()
    if os.path.exists(DETECTIONS_CSV):
        done = pd.read_csv(DETECTIONS_CSV)
        done_paths = set(done["file_path"])
        print(f"Resuming: {len(done_paths)} images already detected")

    todo = images[(images["is_usable"] == True) & (~images["file_path"].isin(done_paths))]
    todo = todo.reset_index(drop=True)
    print(f"Images left to detect: {len(todo)}")

    # Pick one bright daytime image per camera to save as a dashboard sample
    sample_paths = {}
    bright = images[(images["is_usable"] == True) & (images["is_dark"] == False)]
    for camera_id, group in bright.groupby("camera_id"):
        middle = group.iloc[len(group) // 2]
        sample_paths[middle["file_path"]] = camera_id

    chunk_size = 512
    for start in range(0, len(todo), chunk_size):
        chunk = todo.iloc[start:start + chunk_size]
        rows = []

        results = model.predict(
            source=list(chunk["file_path"]),
            imgsz=config.YOLO_IMAGE_SIZE,
            conf=config.YOLO_CONFIDENCE,
            classes=list(config.YOLO_CLASSES.keys()),
            batch=config.YOLO_BATCH_SIZE,
            device=device,
            stream=True,
            verbose=False,
        )

        for result, file_path in zip(results, chunk["file_path"]):
            rows.append(summarise_result(result, file_path))
            if file_path in sample_paths:
                save_annotated_sample(result, sample_paths[file_path])

        batch = pd.DataFrame(rows)
        write_header = not os.path.exists(DETECTIONS_CSV)
        batch.to_csv(DETECTIONS_CSV, mode="a", header=write_header, index=False)
        print(f"Detected {min(start + chunk_size, len(todo))}/{len(todo)} images")

    return pd.read_csv(DETECTIONS_CSV)


# %% [markdown]
# ## 1.7 Build the clean table
# Join the image info, quality flags and detection counts, keep only usable
# images, and add time features for the analysis.

# %%
def add_time_features(table):
    table["date"] = table["timestamp"].dt.date.astype(str)
    table["hour"] = table["timestamp"].dt.hour
    table["minute"] = table["timestamp"].dt.minute
    table["weekday"] = table["timestamp"].dt.day_name()
    table["weekday_number"] = table["timestamp"].dt.weekday   # Monday = 0
    table["is_weekend"] = table["weekday_number"] >= 5
    # Used to join with hourly weather data
    table["timestamp_hour"] = table["timestamp"].dt.floor("h")
    return table


def build_clean_table(images, detections):
    usable = images[images["is_usable"] == True]
    clean = pd.merge(usable, detections, on="file_path", how="inner")

    keep_columns = [
        "camera_id", "timestamp", "file_name", "file_path",
        "brightness", "contrast", "sharpness", "colorfulness", "is_dark",
        "car", "motorcycle", "bus", "truck", "bicycle", "person",
        "traffic_light", "red_light", "green_light",
        "vehicles", "occupancy", "mean_confidence",
    ]
    clean = clean[keep_columns].copy()
    clean = add_time_features(clean)

    # Motorcycle share = motorcycles / all vehicles (empty roads -> NaN)
    clean["motorcycle_share"] = np.where(
        clean["vehicles"] > 0, clean["motorcycle"] / clean["vehicles"], np.nan
    )
    clean = clean.sort_values(["camera_id", "timestamp"]).reset_index(drop=True)
    return clean


# %% [markdown]
# ## Run everything

# %%
def main():
    print("1.1 Building image inventory...")
    inventory = build_inventory(config.DATASET_DIR)
    print(f"Found {len(inventory)} images from {inventory['camera_id'].nunique()} cameras")

    print("1.2 Reading timestamps...")
    inventory = add_timestamps(inventory)
    print(inventory["timestamp_source"].value_counts())
    print("Time range:", inventory["timestamp"].min(), "to", inventory["timestamp"].max())

    print("1.3 Camera locations...")
    cameras = build_camera_table(inventory, config.DATASET_DIR)
    if os.path.exists(CAMERAS_CSV):
        print("data/cameras.csv already exists, keeping your version")
    else:
        cameras.to_csv(CAMERAS_CSV, index=False)

    print("1.4 Measuring image quality...")
    quality = measure_all_images(inventory)
    images = pd.merge(inventory, quality, on="file_path", how="left")

    print("1.5 Flagging bad images...")
    images = add_quality_flags(images)
    images.to_csv(INVENTORY_CSV, index=False)
    print_quality_report(images)

    print("1.6 Running YOLO detection...")
    detections = run_detection(images)

    print("1.7 Building clean table...")
    clean = build_clean_table(images, detections)
    clean.to_csv(CLEAN_CSV, index=False)
    print(f"Saved {len(clean)} rows to {CLEAN_CSV}")


if __name__ == "__main__":
    main()
