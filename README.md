# Bangkok CCTV Traffic Analysis
2190513 Data Science (ICE) · 2026/1 project

We turn about 62,000 raw images from 100 BMA traffic cameras into structured data with RF-DETR,
join them with weather, air quality, holidays and OpenStreetMap data we collected ourselves,
analyse when, where and why Bangkok roads get busy, and show the results in a Streamlit dashboard.

## Topic

**How well do traffic cameras show Bangkok's normal traffic pattern?**

We compare RF-DETR's results (confidence 0.25) from the pictures (25-31 August 2026) with Google Maps' typical traffic, for main
roads (the camera's own road) and intersections (all roads within 75 m) separately. `analyse_by_type.py` does the
comparison. The match is a correlation over the hours of the week (1 = perfect):

| | Main roads (48 cameras) | Intersections (50 cameras) |
|---|---|---|
| How full the picture is | 0.75 | 0.60 |
| Number of vehicles | 0.38 | 0.42 |

Google shows a typical week, so this does not test whether the cameras spot a jam on a certain day.

## Project components

| Required component | Where | What it does |
|---|---|---|
| 1. Data engineering | `step1_data_engineering` | Image inventory, timestamp parsing (file name → EXIF → file date), camera location lookup, quality measures (brightness, contrast, sharpness, colourfulness, perceptual hash), flags for corrupt / blank / frozen / offline-placeholder / duplicate / dark images, YOLOv8 detection with resume, traffic-light colour, clean table with time features |
| Web scraping (required) | `step2_web_scraping`, `scrape_google_traffic.py` | Google Maps typical traffic with Selenium (`scrape_google_traffic.py`; `google_own_road.py` keeps the camera's own road), plus 5 sources in Step 2: Open-Meteo weather API, Open-Meteo air-quality API, Air4Thai measured PM2.5 API, timeanddate.com holidays (BeautifulSoup HTML scraping), OpenStreetMap Overpass API |
| 2. Data science | `step3_data_science` | Hourly camera table, rain effect vs a camera×hour baseline (Mann-Whitney test), traffic→PM2.5 lag correlation with the daily cycle removed, KMeans on daily traffic shape (k by silhouette), Baseline vs Linear Regression vs Decision Tree vs Random Forest vs Gradient Boosting with a time-based split, robust-z anomaly detection, auto-written insights |
| 3. Visualization | `app.py` | 8-tab Streamlit dashboard with a Filters button; the Summary tab is the main page (`summary_tab.py`, with the results of `analyse_by_type.py` and `analyse_external.py`) and the other tabs support it |
| 4. Insights | Dashboard "Summary" tab, the "In short" box of every other tab, and `data/variants/rfdetr_0.25/analysis_summary.json` | Generated from the real numbers each time Step 3 runs |

## Files

```
bkk_cctv_project/
├── run_in_colab.ipynb            ← start here: runs every step in Colab, then opens the dashboard
├── step1_data_engineering.py/.ipynb
├── step2_web_scraping.py/.ipynb
├── step3_data_science.py/.ipynb
├── app.py                        ← streamlit run app.py
├── config.py                     ← paths, thresholds and dashboard settings
├── make_demo_data.py             ← fake data with the same columns, for testing the dashboard
├── requirements.txt              ← only what the dashboard needs (Streamlit Community Cloud uses it)
├── requirements-pipeline.txt     ← everything for re-running the steps
├── data/                         ← real outputs appear here
└── data_demo/                    ← demo outputs (dashboard uses these until data/ is filled)
```

The `.py` and `.ipynb` versions of each step contain the same code. Use whichever you prefer.

## How to run

1. Open the dataset link and click **Add shortcut to Drive**, so `100_cameras` is in *My Drive*.
2. Upload this folder to *My Drive* as `bkk_cctv_project`.
3. Open `run_in_colab.ipynb` in Colab, choose a **T4 GPU** runtime, and run the cells in order.
   - Step 1 takes about an hour for 62k images. It saves progress, so if Colab disconnects, just run it again.
   - The camera locations were given with the pictures (`data/cctv_info.csv`); `camera_locations.py` turns them into `data/cameras.csv` before Step 2.
4. The last cell opens the dashboard through ngrok, the same way as the course's `streamlit_runner.ipynb`.

To view the dashboard on your own computer: `pip install -r requirements.txt` then `streamlit run app.py`.
To re-run the steps: `pip install -r requirements-pipeline.txt`.

## This repository: what is included

The repository holds the code and only the data files the dashboard reads (the list is in `.gitignore`), so
`streamlit run app.py` opens with the real numbers, also on Streamlit Community Cloud. Left out:

| Left out | Why | How to get it back |
|---|---|---|
| `cctv_images/` (61,319 pictures) | course dataset; shows real people and number plates | put the dataset folder here; without it the Camera explorer shows one example picture per camera (`data/example_pictures/`, made by `make_example_pictures.py`) |
| `models/rf-detr-xxlarge.pth` | Roboflow Platform Model License, no re-distribution | downloads on the first `python compare_detectors.py` run |
| `data/variants/` except `rfdetr_0.25/` (2 GB) | Step 3 re-run for the other detectors and thresholds; the dashboard uses 0.25 | `python make_detector_variants.py` (~3 min) |
| the other files in `data/` | Step 1-3 outputs the dashboard does not read (e.g. YOLO counts, old runs) | re-run the steps |
| raw box files, step caches, `.venv*` | large and rebuildable | re-run the steps |

## Added after the first run (Windows, AMD Radeon RX 9070 XT)

- **Placeholder fix (Step 1):** "camera offline" placeholders are now pictures with *exactly* the same pixels in
  3+ cameras. The first rule matched a 9×8 dHash, which removed 552 real road pictures; 60,232 pictures are now
  usable (98.2%). `removed_image_examples.py` draws an example of every cleaning rule.
- **Intersection vs normal road:** `camera_location_type.py` (camera names + OpenStreetMap check), with a dashboard
  filter.
- **RF-DETR 2XLarge vs YOLOv8s:** `compare_detectors.py` runs both detectors on every usable picture and keeps every
  box's confidence. `config.py` sets RF-DETR's confidence threshold (0.25) and the hidden tabs for the whole
  dashboard; `make_detector_variants.py` re-runs Step 3 for every choice. RF-DETR finds ~4x more motorcycles
  (21-26% of vehicles vs 6%), while the timing findings (17:00 peak, weekend drop) stay the same.
- **GPU on Windows with an AMD card:** a second environment, `.venv-gpu`, uses AMD's ROCm PyTorch
  (`pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1201]==2.13.0+rocm10.1.0"
  "torchvision[device-gfx1201]==0.28.0+rocm10.1.0"`, then `ultralytics rfdetr[plus] pandas pyarrow`). RF-DETR runs
  in float16, batch 32: ~114 pictures/s (all pictures in ~9 min).
- Run every script with `python -X utf8 ...` on Windows (the camera names are Thai).

## Assumptions to check on the real data

- **Camera id** comes from the sub-folder name (or, if all images are in one folder, the part of the file name before the first `_`).
- **Timestamps** are read from the file name. Supported: `2026-10-08_14-30-00`, `20261008_143000`, `2026_10_08_14_30`, and 10-digit Unix time. The Colab notebook prints `timestamp_source`; if most say `file_date`, add the real pattern to `DATETIME_PATTERNS` in Step 1.
- Times are treated as Bangkok local time.

## Method notes

- **Occupancy** (vehicle box area ÷ image area) is used next to vehicle counts, because in a jam cars overlap and YOLO counts fewer of them even though the road is full.
- **Frozen feeds** are detected by exact pixel match with the previous image. A looser "looks similar" test would wrongly delete real empty-road images at night.
- **Rain effect** compares each hour with the normal level for the same camera, hour and weekday/weekend, because Bangkok rain mostly falls during the evening rush.
- **PM2.5 lag** also correlates the "surprise" part of each series (value minus usual value for that hour), because two unrelated daily cycles would correlate anyway.
- **Model split** is by time (last 20% of hours for testing). A random split would let the model see the neighbouring hours of each test hour.
- Night detections are less reliable (lower YOLO confidence); dark images are kept but flagged, and the rain analysis uses daytime only.

## Use of generative AI

As allowed by the project FAQ, we used Claude (Anthropic) to help write the pipeline code, the dashboard
and this README, and to check the API formats of the data sources. We reviewed, ran and tested all code,
chose the analysis questions, and interpreted the results ourselves. The demo data in `data_demo/` is
synthetic and is used only for testing the dashboard. All results shown in the presentation come from `data/`.

## Data sources and credits

The pictures and the camera locations (`cctv_info.csv`) were given for the course.
Weather and air quality data by [Open-Meteo.com](https://open-meteo.com) (CC BY 4.0; air quality from Copernicus CAMS).
Measured PM2.5 from Air4Thai, Pollution Control Department. Holidays from timeanddate.com.
Map data © OpenStreetMap contributors (ODbL). Typical traffic from Google Maps.
Object detection with RF-DETR 2XLarge (Roboflow, COCO pre-trained); Ultralytics YOLOv8 was used in the first run.
