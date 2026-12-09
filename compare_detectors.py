# %% [markdown]
# # YOLOv8s vs RF-DETR 2XLarge on the same CCTV images
# Runs both detectors on a balanced sample of the real images and saves every box
# (with its confidence), so the dashboard can compare them at any threshold.
#
# - Sample: for every camera, the image closest to HH:30 in every hour, on one
#   weekday and one weekend day (~3,000 images). RF-DETR 2XLarge needs ~0.9 s per
#   image on this CPU, so all 60k images would take ~15 hours.
# - YOLO: the same yolov8s.pt and image size as Step 1.
# - RF-DETR 2XLarge: Roboflow's detection model from `rfdetr[plus]`, licensed under
#   the Platform Model License 1.0, which the project owner accepted. Weights are
#   kept in models/rf-detr-xxlarge.pth.
# - Both are COCO models, so the same 7 classes are kept as in Step 1.
#
# Writes only to data/detector_comparison/ (nothing from Steps 1-3 is changed).
# Resumable: re-running skips images already done.
#   python compare_detectors.py               (detect the sample)
#   python compare_detectors.py --benchmark   (time both models on 100 pictures)
#   python compare_detectors.py --all         (RF-DETR 2XLarge on all usable pictures: ~10 min on the RX 9070 XT
#                                              in float16, then --summarise)
#   python compare_detectors.py --summarise   (per-picture counts at each threshold -> rfdetr_all_counts.parquet)
#   python compare_detectors.py --all-yolo    (YOLOv8s on all pictures keeping scores -> yolo_all_counts.parquet)
#   python compare_detectors.py --box-index   (both detectors' boxes split by camera, for the Camera explorer)
# Runs on the GPU when PyTorch can see one (AMD Radeon: use the ROCm build in .venv-gpu).

# %%
import os
import time

# AMD ROCm: hipBLASLt rejects some of RF-DETR's matrix shapes and PyTorch then retries every time;
# using hipBLAS directly is faster (45 vs 54 ms per picture in float32) and removes the warnings.
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")

import numpy as np
import pandas as pd
from PIL import Image

import config

OUT_DIR = os.path.join(config.DATA_DIR, "detector_comparison")
SAMPLE_CSV = os.path.join(OUT_DIR, "sample_images.csv")
BOXES_CSV = os.path.join(OUT_DIR, "boxes.csv")
DONE_CSV = os.path.join(OUT_DIR, "images_done.csv")
RFDETR_WEIGHTS = os.path.join(config.PROJECT_DIR, "models", "rf-detr-xxlarge.pth")

SAMPLE_DAYS = ["2026-08-26", "2026-08-30"]   # Wednesday and Sunday
SAVE_THRESHOLD = 0.10                        # keep low-confidence boxes; the dashboard filters
CHUNK = 50

# Same classes as Step 1 (config.YOLO_CLASSES uses YOLO's 0-based COCO ids)
KEEP_CLASSES = set(config.YOLO_CLASSES.values())
# RF-DETR returns the original COCO category ids (1-based, with gaps)
RFDETR_COCO_IDS = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus", 8: "truck", 10: "traffic_light"}

MODELS = ["YOLOv8s", "RF-DETR 2XLarge"]


def find_image_file(row):
    if os.path.exists(row["file_path"]):
        return row["file_path"]
    return os.path.join(config.DATASET_DIR, str(row["camera_id"]), row["file_name"])


def build_sample():
    clean = pd.read_csv(os.path.join(config.DATA_DIR, "traffic_clean.csv"), dtype={"camera_id": str},
                        parse_dates=["timestamp"])
    clean = clean[clean["date"].isin(SAMPLE_DAYS)].copy()
    # Closest image to half past each hour, per camera
    clean["minutes_from_half"] = (clean["timestamp"].dt.minute * 60 + clean["timestamp"].dt.second - 1800).abs()
    sample = clean.sort_values("minutes_from_half").groupby(["camera_id", "date", "hour"]).head(1)
    sample = sample.sort_values(["camera_id", "timestamp"])
    sample["image_file"] = sample.apply(find_image_file, axis=1)
    columns = ["camera_id", "timestamp", "date", "hour", "file_name", "image_file", "is_dark", "brightness"]
    return sample[columns].reset_index(drop=True)


def load_yolo():
    from ultralytics import YOLO
    model = YOLO(os.path.join(config.PROJECT_DIR, config.YOLO_MODEL))

    def detect(picture):
        result = model.predict(source=picture, imgsz=config.YOLO_IMAGE_SIZE, conf=SAVE_THRESHOLD,
                               classes=list(config.YOLO_CLASSES.keys()), device=config.pick_yolo_device(),
                               verbose=False)[0]
        boxes = []
        for i in range(len(result.boxes)):
            class_name = config.YOLO_CLASSES.get(int(result.boxes.cls[i].item()))
            if class_name in KEEP_CLASSES:
                x0, y0, x1, y1 = result.boxes.xyxy[i].tolist()
                boxes.append((class_name, float(result.boxes.conf[i].item()), x0, y0, x1, y1))
        return boxes
    return detect


def load_rfdetr():
    from rfdetr import RFDETR2XLarge
    # The project owner accepted Roboflow's Platform Model License 1.0 for this model.
    model = RFDETR2XLarge(accept_platform_model_license=True, pretrain_weights=RFDETR_WEIGHTS)

    def detect(picture):
        detections = model.predict(picture, threshold=SAVE_THRESHOLD)
        boxes = []
        for xyxy, confidence, class_id in zip(detections.xyxy, detections.confidence, detections.class_id):
            class_name = RFDETR_COCO_IDS.get(int(class_id))
            if class_name in KEEP_CLASSES:
                x0, y0, x1, y1 = [float(v) for v in xyxy]
                boxes.append((class_name, float(confidence), x0, y0, x1, y1))
        return boxes
    return detect


def run_model(model_name, detect, sample):
    done = set()
    if os.path.exists(DONE_CSV):
        log = pd.read_csv(DONE_CSV)
        done = set(log.loc[log["model"] == model_name, "file_name"])
    todo = sample[~sample["file_name"].isin(done)]
    print(f"{model_name}: {len(todo)} of {len(sample)} images left")

    for start in range(0, len(todo), CHUNK):
        chunk = todo.iloc[start:start + CHUNK]
        box_rows, done_rows = [], []
        for _, row in chunk.iterrows():
            picture = Image.open(row["image_file"]).convert("RGB")   # PIL handles the Thai file names
            started = time.perf_counter()
            boxes = detect(picture)
            seconds = time.perf_counter() - started
            done_rows.append({"model": model_name, "file_name": row["file_name"], "seconds": seconds,
                              "n_boxes": len(boxes), "width": picture.width, "height": picture.height})
            for class_name, score, x0, y0, x1, y1 in boxes:
                box_rows.append({"model": model_name, "file_name": row["file_name"], "class_name": class_name,
                                 "score": round(score, 4), "x0": round(x0, 1), "y0": round(y0, 1),
                                 "x1": round(x1, 1), "y1": round(y1, 1)})
        if box_rows:
            pd.DataFrame(box_rows).to_csv(BOXES_CSV, mode="a", header=not os.path.exists(BOXES_CSV), index=False)
        pd.DataFrame(done_rows).to_csv(DONE_CSV, mode="a", header=not os.path.exists(DONE_CSV), index=False)
        finished = min(start + CHUNK, len(todo))
        mean_seconds = np.mean([r["seconds"] for r in done_rows])
        print(f"  {model_name}: {finished}/{len(todo)} images ({mean_seconds:.2f} s per image)", flush=True)


def device_name():
    import platform
    import torch
    if torch.cuda.is_available():
        return f"GPU: {torch.cuda.get_device_name(0)}"
    cpu = platform.processor() or "CPU"
    try:   # Windows keeps the marketing name (e.g. "AMD Ryzen 7 9700X 8-Core Processor") in the registry
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except Exception:
        pass
    return f"CPU: {cpu}"


def benchmark(sample, n_images=100):
    """Time both models on the same pictures on this computer's device; appends to speed_benchmark.csv."""
    pictures = [Image.open(f).convert("RGB") for f in sample["image_file"].iloc[::max(1, len(sample) // n_images)][:n_images]]
    rows = []
    for model_name, loader in [("YOLOv8s", load_yolo), ("RF-DETR 2XLarge", load_rfdetr)]:
        detect = loader()
        for picture in pictures[:3]:
            detect(picture)                      # warm-up
        started = time.perf_counter()
        for picture in pictures:
            detect(picture)
        seconds = (time.perf_counter() - started) / len(pictures)
        rows.append({"model": model_name, "device": device_name(), "ms per picture": round(seconds * 1000, 1),
                     "pictures per second": round(1 / seconds, 1),
                     "hours for all 59,680 pictures": round(59680 * seconds / 3600, 2)})
        print(rows[-1], flush=True)
    path = os.path.join(OUT_DIR, "speed_benchmark.csv")
    pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


ALL_BOXES_CSV = os.path.join(OUT_DIR, "rfdetr_all_boxes.csv")
ALL_DONE_CSV = os.path.join(OUT_DIR, "rfdetr_all_done.csv")
ALL_RUNS_CSV = os.path.join(OUT_DIR, "rfdetr_all_runs.csv")
# Measured on the RX 9070 XT (float16): batch 8 -> 117/s, 32 -> 124/s (3 GB VRAM), 64 -> 27/s, 128 -> 12/s
ALL_BATCH = 32         # pictures per GPU call
ALL_SAVE_EVERY = 1600  # pictures between saves


def run_rfdetr_all():
    """RF-DETR 2XLarge on every usable picture from Step 1 (traffic_clean.csv). Resumable."""
    from rfdetr import RFDETR2XLarge
    clean = pd.read_csv(os.path.join(config.DATA_DIR, "traffic_clean.csv"), dtype={"camera_id": str},
                        usecols=["camera_id", "file_name", "file_path"])
    done = set()
    if os.path.exists(ALL_DONE_CSV):
        done = set(pd.read_csv(ALL_DONE_CSV, usecols=["file_name"])["file_name"])
    todo = clean[~clean["file_name"].isin(done)].reset_index(drop=True)
    todo["image_file"] = todo.apply(find_image_file, axis=1)
    print(f"RF-DETR 2XLarge, all pictures: {len(todo):,} of {len(clean):,} left", flush=True)
    if len(todo) == 0:
        return

    import torch
    from concurrent.futures import ThreadPoolExecutor

    # The project owner accepted Roboflow's Platform Model License 1.0 for this model.
    model = RFDETR2XLarge(accept_platform_model_license=True, pretrain_weights=RFDETR_WEIGHTS)
    if torch.cuda.is_available():
        # Half precision is ~6x faster on the GPU. Checked against float32 on 96 sample pictures:
        # same object count (score >= 0.5) in 90, and at most 1 object different in the other 6.
        predictor = model.inference(compile=False, dtype=torch.float16)
        precision = "float16"
    else:
        predictor = model
        precision = "float32"
    print(f"precision {precision}, batch {ALL_BATCH}", flush=True)
    pd.DataFrame([{"started": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), "device": device_name(),
                   "precision": precision, "batch": ALL_BATCH, "pictures_to_do": len(todo),
                   "already_done": len(done)}]).to_csv(ALL_RUNS_CSV, mode="a", header=not os.path.exists(ALL_RUNS_CSV),
                                                       index=False)

    def load_pictures(paths):
        return [Image.open(f).convert("RGB") for f in paths]

    pool = ThreadPoolExecutor(max_workers=2)   # reads the next batch from disk while the GPU works
    started = time.perf_counter()
    for start in range(0, len(todo), ALL_SAVE_EVERY):
        chunk = todo.iloc[start:start + ALL_SAVE_EVERY]
        box_rows, done_rows = [], []
        batches = [chunk.iloc[i:i + ALL_BATCH] for i in range(0, len(chunk), ALL_BATCH)]
        next_pictures = pool.submit(load_pictures, list(batches[0]["image_file"]))
        for batch_number, part in enumerate(batches):
            pictures = next_pictures.result()
            if batch_number + 1 < len(batches):
                next_pictures = pool.submit(load_pictures, list(batches[batch_number + 1]["image_file"]))
            results = predictor.predict(pictures, threshold=SAVE_THRESHOLD)
            if not isinstance(results, list):
                results = [results]
            for file_name, picture, detections in zip(part["file_name"], pictures, results):
                n_kept = 0
                for xyxy, confidence, class_id in zip(detections.xyxy, detections.confidence, detections.class_id):
                    class_name = RFDETR_COCO_IDS.get(int(class_id))
                    if class_name in KEEP_CLASSES:
                        n_kept += 1
                        box_rows.append({"file_name": file_name, "class_name": class_name,
                                         "score": round(float(confidence), 4),
                                         "x0": round(float(xyxy[0]), 1), "y0": round(float(xyxy[1]), 1),
                                         "x1": round(float(xyxy[2]), 1), "y1": round(float(xyxy[3]), 1)})
                done_rows.append({"file_name": file_name, "n_boxes": n_kept,
                                  "width": picture.width, "height": picture.height})
        if box_rows:
            pd.DataFrame(box_rows).to_csv(ALL_BOXES_CSV, mode="a", header=not os.path.exists(ALL_BOXES_CSV),
                                          index=False)
        pd.DataFrame(done_rows).to_csv(ALL_DONE_CSV, mode="a", header=not os.path.exists(ALL_DONE_CSV), index=False)
        finished = start + len(chunk)
        rate = finished / (time.perf_counter() - started)
        minutes_left = (len(todo) - finished) / rate / 60
        print(f"  all pictures: {finished:,}/{len(todo):,} ({rate:.1f} pictures/s, ~{minutes_left:.0f} min left)",
              flush=True)


ALL_COUNTS_PARQUET = os.path.join(OUT_DIR, "rfdetr_all_counts.parquet")
SUMMARY_THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(17)]   # 0.10, 0.15, ... 0.90 (the dashboard slider)
VEHICLE_CLASSES = ["car", "motorcycle", "bus", "truck", "bicycle"]
DOUBLE_OVERLAP = 0.8     # two vehicle boxes that overlap this much (shared area / total area) are the same vehicle


def is_double(boxes):
    """
    RF-DETR sometimes puts two boxes on one vehicle, e.g. "car" 0.87 and "truck" 0.32. Marks the less sure one.
    The box that stays always has the higher score, so this gives the same answer at every confidence threshold.
    """
    double = np.zeros(len(boxes), dtype=bool)
    vehicle_rows = np.flatnonzero(boxes["class_name"].isin(VEHICLE_CLASSES))
    vehicles = boxes.iloc[vehicle_rows]
    pictures = pd.factorize(vehicles["file_name"])[0]
    order = np.lexsort((-vehicles["score"].values, pictures))     # picture by picture, the surest box first
    corners = vehicles[["x0", "y0", "x1", "y1"]].values[order]
    starts = np.flatnonzero(np.diff(pictures[order], prepend=-1))
    for start, end in zip(starts, np.append(starts[1:], len(order))):
        x0, y0, x1, y1 = corners[start:end].T
        area = (x1 - x0) * (y1 - y0)
        shared = (np.clip(np.minimum.outer(x1, x1) - np.maximum.outer(x0, x0), 0, None)
                  * np.clip(np.minimum.outer(y1, y1) - np.maximum.outer(y0, y0), 0, None))
        same = shared >= DOUBLE_OVERLAP * (np.add.outer(area, area) - shared)
        keep = np.ones(end - start, dtype=bool)
        for i in range(1, end - start):
            keep[i] = not (same[i, :i] & keep[:i]).any()
        double[vehicle_rows[order[start:end]]] = ~keep
    return double


def read_rfdetr_boxes(**options):
    """rfdetr_all_boxes.csv in chunks of whole pictures, without the double boxes."""
    rest = None
    for chunk in pd.read_csv(ALL_BOXES_CSV, chunksize=2_000_000, **options):
        if rest is not None:
            chunk = pd.concat([rest, chunk], ignore_index=True)
        unfinished = chunk["file_name"] == chunk["file_name"].iloc[-1]     # this picture can go on in the next chunk
        rest, chunk = chunk[unfinished], chunk[~unfinished]
        yield chunk[~is_double(chunk)]
    if rest is not None:
        yield rest[~is_double(rest)]


def partial_counts(boxes):
    """Per picture and threshold: object counts, vehicle box area and summed vehicle confidence."""
    boxes = boxes.copy()
    is_vehicle = boxes["class_name"].isin(VEHICLE_CLASSES)
    boxes["vehicle_area"] = ((boxes["x1"] - boxes["x0"]) * (boxes["y1"] - boxes["y0"])).where(is_vehicle, 0)
    boxes["vehicle_score"] = boxes["score"].where(is_vehicle, 0)
    parts = []
    for threshold in SUMMARY_THRESHOLDS:
        kept = boxes[boxes["score"] >= threshold]
        counts = kept.groupby(["file_name", "class_name"], observed=True).size().unstack(fill_value=0)
        sums = kept.groupby("file_name", observed=True)[["vehicle_area", "vehicle_score"]].sum()
        part = counts.join(sums, how="outer").fillna(0)
        part["threshold"] = threshold
        parts.append(part.reset_index())
    return parts


def finish_counts(parts, done, out_path):
    """Combine partial sums, add pictures with no boxes, and save the per-picture counts as Parquet."""
    table = pd.concat(parts, ignore_index=True).fillna(0)
    table["file_name"] = table["file_name"].astype(str)
    table = table.groupby(["file_name", "threshold"]).sum()   # a picture's boxes can span two chunks
    every = pd.MultiIndex.from_product([done.index, SUMMARY_THRESHOLDS], names=["file_name", "threshold"])
    table = table.reindex(every, fill_value=0).reset_index()  # pictures with no boxes get zeros
    for class_name in config.YOLO_CLASSES.values():
        if class_name not in table.columns:
            table[class_name] = 0
    table = table.join(done, on="file_name")
    table["vehicles"] = table[VEHICLE_CLASSES].sum(axis=1)
    table["occupancy"] = (table["vehicle_area"] / (table["width"] * table["height"])).clip(upper=1)
    table["mean_confidence"] = np.where(table["vehicles"] > 0, table["vehicle_score"] / table["vehicles"].clip(lower=1),
                                        np.nan)
    columns = (["file_name", "threshold"] + list(config.YOLO_CLASSES.values())
               + ["vehicles", "occupancy", "mean_confidence"])
    table = table[columns]
    count_columns = list(config.YOLO_CLASSES.values()) + ["vehicles"]
    table[count_columns] = table[count_columns].astype("int16")
    table[["occupancy", "mean_confidence"]] = table[["occupancy", "mean_confidence"]].astype("float32")
    table["file_name"] = table["file_name"].astype("category")
    table.to_parquet(out_path, index=False)
    print(f"Saved {out_path} ({len(table):,} rows, {os.path.getsize(out_path) / 1e6:.1f} MB)", flush=True)


def summarise_all():
    """
    rfdetr_all_boxes.csv keeps every box down to 0.10 confidence (~1.5 GB), too big for the dashboard.
    This counts objects per picture at every slider threshold and saves a small Parquet file.
    Vehicles with two boxes are counted once (is_double).
    """
    done = pd.read_csv(ALL_DONE_CSV).drop_duplicates("file_name").set_index("file_name")[["width", "height"]]
    parts = []
    for chunk_number, chunk in enumerate(read_rfdetr_boxes(dtype={"score": "float32"}), start=1):
        parts.extend(partial_counts(chunk))
        print(f"  summarised {chunk_number * 2_000_000:,} box rows", flush=True)
    finish_counts(parts, done, ALL_COUNTS_PARQUET)


YOLO_ALL_BOXES_PARQUET = os.path.join(OUT_DIR, "yolo_all_boxes.parquet")
YOLO_ALL_COUNTS_PARQUET = os.path.join(OUT_DIR, "yolo_all_counts.parquet")
YOLO_ALL_BATCH = 64


def run_yolo_all():
    """
    YOLOv8s (same weights and image size as Step 1) on every usable picture, keeping every box down to
    0.10 confidence so the dashboard can filter by threshold. Step 1 only kept the counts at 0.25.
    Writes yolo_all_boxes.parquet and yolo_all_counts.parquet.
    """
    from concurrent.futures import ThreadPoolExecutor
    from ultralytics import YOLO

    clean = pd.read_csv(os.path.join(config.DATA_DIR, "traffic_clean.csv"), dtype={"camera_id": str},
                        usecols=["camera_id", "file_name", "file_path"])
    clean["image_file"] = clean.apply(find_image_file, axis=1)

    # Only detect pictures that are not in the saved results yet (e.g. after Step 1 keeps more pictures)
    existing_boxes = None
    todo = clean
    if os.path.exists(YOLO_ALL_BOXES_PARQUET) and os.path.exists(YOLO_ALL_COUNTS_PARQUET):
        already = set(pd.read_parquet(YOLO_ALL_COUNTS_PARQUET, columns=["file_name"])["file_name"].astype(str))
        todo = clean[~clean["file_name"].isin(already)]
        existing_boxes = pd.read_parquet(YOLO_ALL_BOXES_PARQUET)
        existing_boxes["file_name"] = existing_boxes["file_name"].astype(str)
        existing_boxes["class_name"] = existing_boxes["class_name"].astype(str)
    print(f"YOLOv8s, all pictures: {len(todo):,} of {len(clean):,} to detect on {device_name()}", flush=True)

    model = YOLO(os.path.join(config.PROJECT_DIR, config.YOLO_MODEL))
    device = config.pick_yolo_device()

    def load_pictures(paths):
        return [Image.open(f).convert("RGB") for f in paths]

    batches = [todo.iloc[i:i + YOLO_ALL_BATCH] for i in range(0, len(todo), YOLO_ALL_BATCH)]
    pool = ThreadPoolExecutor(max_workers=2)
    if batches:
        next_pictures = pool.submit(load_pictures, list(batches[0]["image_file"]))
    box_rows, done_rows = [], []
    started = time.perf_counter()
    for batch_number, part in enumerate(batches):
        pictures = next_pictures.result()
        if batch_number + 1 < len(batches):
            next_pictures = pool.submit(load_pictures, list(batches[batch_number + 1]["image_file"]))
        results = model.predict(source=pictures, imgsz=config.YOLO_IMAGE_SIZE, conf=SAVE_THRESHOLD,
                                classes=list(config.YOLO_CLASSES.keys()), device=device,
                                batch=len(pictures), verbose=False)
        for file_name, picture, result in zip(part["file_name"], pictures, results):
            for i in range(len(result.boxes)):
                class_name = config.YOLO_CLASSES.get(int(result.boxes.cls[i].item()))
                x0, y0, x1, y1 = result.boxes.xyxy[i].tolist()
                box_rows.append((file_name, class_name, float(result.boxes.conf[i].item()), x0, y0, x1, y1))
            done_rows.append((file_name, picture.width, picture.height))
        if (batch_number + 1) % 100 == 0 or batch_number + 1 == len(batches):
            finished = min((batch_number + 1) * YOLO_ALL_BATCH, len(todo))
            rate = finished / (time.perf_counter() - started)
            print(f"  YOLO all pictures: {finished:,}/{len(todo):,} ({rate:.0f} pictures/s)", flush=True)

    boxes = pd.DataFrame(box_rows, columns=["file_name", "class_name", "score", "x0", "y0", "x1", "y1"])
    if existing_boxes is not None:
        boxes = pd.concat([existing_boxes, boxes], ignore_index=True)
    boxes = boxes[boxes["file_name"].isin(set(clean["file_name"]))]   # only pictures Step 1 keeps
    boxes[["score", "x0", "y0", "x1", "y1"]] = boxes[["score", "x0", "y0", "x1", "y1"]].astype("float32")
    boxes["file_name"] = boxes["file_name"].astype("category")
    boxes["class_name"] = boxes["class_name"].astype("category")
    boxes.to_parquet(YOLO_ALL_BOXES_PARQUET, index=False)
    print(f"Saved {YOLO_ALL_BOXES_PARQUET} ({len(boxes):,} boxes)", flush=True)
    # Picture sizes for every kept picture (Step 1 measured them)
    sizes = pd.read_csv(os.path.join(config.DATA_DIR, "image_inventory.csv"), usecols=["file_name", "width", "height"])
    sizes = sizes[sizes["file_name"].isin(set(clean["file_name"]))].drop_duplicates("file_name")
    finish_counts(partial_counts(boxes), sizes.set_index("file_name"), YOLO_ALL_COUNTS_PARQUET)


BOXES_BY_CAMERA_DIR = os.path.join(OUT_DIR, "boxes_by_camera")


def build_box_index():
    """
    Re-save every box of both detectors as Parquet split into one folder per camera
    (boxes_by_camera/<yolo|rfdetr>/camera_id=<id>/), so the dashboard can load one camera's boxes quickly.
    """
    import pyarrow as pa
    import pyarrow.dataset as ds

    clean = pd.read_csv(os.path.join(config.DATA_DIR, "traffic_clean.csv"), dtype={"camera_id": str},
                        usecols=["camera_id", "file_name"])
    camera_of = dict(zip(clean["file_name"], clean["camera_id"]))

    def write(chunk, model_key, part_number):
        chunk = chunk[["file_name", "class_name", "score", "x0", "y0", "x1", "y1"]].copy()
        chunk["file_name"] = chunk["file_name"].astype(str)
        chunk["class_name"] = chunk["class_name"].astype(str)
        chunk[["score", "x0", "y0", "x1", "y1"]] = chunk[["score", "x0", "y0", "x1", "y1"]].astype("float32")
        chunk["camera_id"] = chunk["file_name"].map(camera_of)
        chunk = chunk.dropna(subset=["camera_id"])
        ds.write_dataset(pa.Table.from_pandas(chunk, preserve_index=False),
                         os.path.join(BOXES_BY_CAMERA_DIR, model_key), format="parquet",
                         partitioning=ds.partitioning(pa.schema([("camera_id", pa.string())]), flavor="hive"),
                         basename_template=f"part-{part_number}-{{i}}.parquet",
                         existing_data_behavior="overwrite_or_ignore")

    if os.path.exists(YOLO_ALL_BOXES_PARQUET):
        write(pd.read_parquet(YOLO_ALL_BOXES_PARQUET), "yolo", 0)
        print("YOLOv8s boxes saved by camera", flush=True)
    if os.path.exists(ALL_BOXES_CSV):
        for part_number, chunk in enumerate(read_rfdetr_boxes()):
            write(chunk, "rfdetr", part_number)
            print(f"  RF-DETR boxes: {(part_number + 1) * 2_000_000:,} rows saved by camera", flush=True)
    print("Saved", BOXES_BY_CAMERA_DIR)


def main():
    import sys
    os.makedirs(OUT_DIR, exist_ok=True)
    if "--box-index" in sys.argv:
        build_box_index()
        return
    if "--summarise" in sys.argv:
        summarise_all()
        return
    print("Device:", device_name())
    if "--all-yolo" in sys.argv:
        run_yolo_all()
        return
    if "--all" in sys.argv:
        run_rfdetr_all()
        summarise_all()
        print("Done. Results in", OUT_DIR)
        return
    if os.path.exists(SAMPLE_CSV):
        sample = pd.read_csv(SAMPLE_CSV, dtype={"camera_id": str}, parse_dates=["timestamp"])
    else:
        sample = build_sample()
        sample.to_csv(SAMPLE_CSV, index=False, encoding="utf-8")
    print(f"Sample: {len(sample)} images, {sample['camera_id'].nunique()} cameras, days {SAMPLE_DAYS}")

    if "--benchmark" in sys.argv:
        benchmark(sample)
        return

    run_model("YOLOv8s", load_yolo(), sample)
    run_model("RF-DETR 2XLarge", load_rfdetr(), sample)
    print("Done. Results in", OUT_DIR)


if __name__ == "__main__":
    main()
