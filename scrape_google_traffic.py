# %% [markdown]
# # Google Maps typical traffic at every camera (Selenium)
# Google Maps has a "Typical traffic" view: how fast each road usually is, for each
# weekday and time. Selenium picks the day and time, takes a screenshot, and we read the
# traffic colours on the roads within 75 m of each camera.
#
# **Typical, not real**: this is a usual Tuesday at 17:00, not Tuesday 25 August 2026.
#
# Output: `data/google_typical_traffic.csv`, one row per camera, day and 5 minutes (06:00-22:00).
#
# Google's typical map changes only about every 15 minutes, so neighbouring 5-minute rows are often
# the same. Do not count them as separate evidence.
#
# | Column | Meaning |
# |---|---|
# | `google_time` | the time Google's slider really showed (it cannot stop everywhere, at most 5 min off) |
# | `traffic` | Fast / Medium / Slow / Very slow: the colour with the most road around the camera |
# | `congestion` | average colour, from 1 (all fast) to 4 (all very slow) |
# | `pct_fast` ... `pct_very_slow` | how much of the road has each colour, in % |
#
# Run: `python -X utf8 scrape_google_traffic.py`  (if it stops, run it again: it continues)
# `--test` scrapes only a few times, as a quick check. `--show` shows Chrome.

# %%
import base64
import io
import math
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from selenium.webdriver.common.action_chains import ActionChains
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support.ui import WebDriverWait

import config
from scrape_traffic_selenium import open_browser

OUTPUT_CSV = os.path.join(config.DATA_DIR, "google_typical_traffic.csv")
CACHE_DIR = os.path.join(config.PROJECT_DIR, "run_logs", "google_typical")   # to continue after a stop

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
SLIDER_START, SLIDER_END = 6 * 60, 22 * 60     # Google's slider goes from 06:00 to 22:00
STEP_MINUTES = 5
LEVELS = ["Fast", "Medium", "Slow", "Very slow"]
COLOURS = np.array([(22, 223, 152), (255, 206, 66), (241, 77, 64), (168, 38, 38)])
COLOUR_TOLERANCE = 14                   # small, so red hospital icons do not count as "Slow"

ZOOM = 15
BIG_WINDOW = (3816, 2551)               # a big window shows most cameras at once (even bigger
SMALL_WINDOW = (2816, 1751)             # windows do not work: Google stops drawing the traffic)
BROWSER_FRAME = (16, 151)               # window size minus page size
BROWSERS = 5                            # map views scraped at the same time
MARGIN = {"left": 90, "right": 70, "top": 85, "bottom": 135}   # Google's buttons cover the edges
RADIUS_METERS = 75
WIDE_RADIUS_METERS = 150                # only for cameras whose location is just off the road
WAIT_SECONDS = 40
MIN_TRAFFIC_SHARE = 0.005               # normally 1-4% of the map has traffic colours

TEST = "--test" in sys.argv
blocked = threading.Event()
closest_possible = {}                   # times the slider cannot show -> the closest one it can


# %% [markdown]
# ## Where is a camera in the screenshot?
# Google Maps uses the Web Mercator projection; the link's lat/lon is the centre of the window.

# %%
def world_pixel(lat, lon):
    size = 256 * 2 ** ZOOM
    x = (lon + 180) / 360 * size
    sin_lat = math.sin(math.radians(lat))
    y = (0.5 - math.log((1 + sin_lat) / (1 - sin_lat)) / (4 * math.pi)) * size
    return x, y


def to_lat_lon(x, y):
    size = 256 * 2 ** ZOOM
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / size))))
    return lat, x / size * 360 - 180


def meters_per_pixel():
    return 156543.034 * math.cos(math.radians(config.BANGKOK_CENTER[0])) / 2 ** ZOOM


def plan_views(cameras, width, height):
    """Choose a few map positions that together show every camera."""
    half_w = min(width / 2 - MARGIN["left"], width / 2 - MARGIN["right"]) - 35
    half_h = min(height / 2 - MARGIN["top"], height / 2 - MARGIN["bottom"]) - 35
    left = {row.camera_id: world_pixel(row.lat, row.lon) for row in cameras.itertuples()}
    views = []
    while left:
        best = None
        for x0, _ in left.values():             # try putting cameras at the left / top edge
            for _, y0 in left.values():
                centre = (x0 + half_w, y0 + half_h)
                inside = [c for c, (x, y) in left.items()
                          if abs(x - centre[0]) <= half_w and abs(y - centre[1]) <= half_h]
                if best is None or len(inside) > len(best[1]):
                    best = (centre, inside)
        views.append(best)
        for camera_id in best[1]:
            del left[camera_id]
    return views


def plan_all_views(cameras):
    """Big windows for the city centre, small (faster) ones for the few cameras outside it."""
    def page(window):
        return window[0] - BROWSER_FRAME[0], window[1] - BROWSER_FRAME[1]
    views = [(BIG_WINDOW, page(BIG_WINDOW), centre, ids)
             for centre, ids in plan_views(cameras, *page(BIG_WINDOW)) if len(ids) > 20]
    done = {camera_id for view in views for camera_id in view[3]}
    rest = cameras[~cameras["camera_id"].isin(done)]
    return views + [(SMALL_WINDOW, page(SMALL_WINDOW), centre, ids)
                    for centre, ids in plan_views(rest, *page(SMALL_WINDOW))]


def clock(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


# %% [markdown]
# ## Control Google Maps

# %%
def stop_if_blocked(driver):
    if "/sorry/" in driver.current_url or "unusual traffic" in driver.page_source[:20000]:
        blocked.set()
    if blocked.is_set():
        raise RuntimeError("Google is asking if we are a robot. Stopping. Try again another day.")


def open_map(driver, lat, lon):
    driver.get(f"https://www.google.com/maps/@{lat:.6f},{lon:.6f},{ZOOM}z/data=!5m1!1e1?hl=en")
    stop_if_blocked(driver)

    def click(css, text):
        def try_click(d):
            for element in d.find_elements(By.CSS_SELECTOR, css):
                if element.is_displayed() and text in element.text:
                    element.click()
                    return True
            return False
        WebDriverWait(driver, WAIT_SECONDS, ignored_exceptions=(Exception,)).until(try_click)

    click("button", "Live traffic")
    time.sleep(1)
    click("[role=menuitemradio]", "Typical traffic")
    WebDriverWait(driver, WAIT_SECONDS).until(lambda d: slider_time(d) is not None)
    time.sleep(6)


def slider_time(driver):
    """The slider says e.g. 'Monday, 9:00 AM' -> ('Monday', 540)"""
    elements = driver.find_elements(By.CSS_SELECTOR, "[role=slider][aria-label=Time]")
    if not elements:
        return None
    match = re.match(r"(\w+),\s*(\d+):(\d+)\s*([AP])M", elements[0].get_attribute("aria-valuetext") or "")
    if match is None:
        return None
    hour = int(match[2]) % 12 + (12 if match[4] == "P" else 0)
    return match[1], hour * 60 + int(match[3])


def choose_time(driver, day, wanted):
    """Set the day and time. Returns the time the slider really shows."""
    if slider_time(driver)[0] != day:
        driver.find_element(By.CSS_SELECTOR, f"[role=radio][aria-label={day}]").click()
        time.sleep(0.3)

    thumb = driver.find_element(By.CSS_SELECTOR, "[role=slider][aria-label=Time]")
    line = thumb.find_element(By.XPATH, "..")
    width = line.rect["width"]

    def click_line(minutes, nudge=0):
        share = (minutes - SLIDER_START) / (SLIDER_END - SLIDER_START)
        x = min(max(round((share - 0.5) * width) + nudge, -width // 2 + 1), width // 2 - 1)
        ActionChains(driver, duration=0).move_to_element_with_offset(line, x, 0).click().perform()
        time.sleep(0.2)
        return slider_time(driver)[1]

    def exact():
        return slider_time(driver)[1] == closest_possible.get(wanted, wanted)

    # One screen pixel of the slider is a little more than 5 minutes, so clicking misses some times.
    # The arrow keys move about 10 minutes and reach those.
    moved = not exact()
    if moved:
        closest_nudge, closest = 0, None
        for nudge in [0, -1, 1]:
            reached = click_line(wanted, nudge)
            if closest is None or abs(reached - wanted) < abs(closest - wanted):
                closest_nudge, closest = nudge, reached
            if exact():
                break
        if not exact():
            for start, key in [(wanted - 10, Keys.ARROW_RIGHT), (wanted + 10, Keys.ARROW_LEFT)]:
                click_line(start)
                driver.find_element(By.CSS_SELECTOR, "[role=slider][aria-label=Time]").send_keys(key)
                time.sleep(0.2)
                if exact():
                    break
        if not exact():
            closest_possible[wanted] = click_line(wanted, closest_nudge)

    if moved:
        time.sleep(1.5)
    now_day, minutes = slider_time(driver)
    if now_day != day or abs(minutes - wanted) > 5:
        raise RuntimeError(f"Could not set {day} {clock(wanted)}, the slider says {now_day} {clock(minutes)}")
    return minutes


# %% [markdown]
# ## Read the colours

# %%
def screenshot(driver):
    answer = driver.execute_cdp_cmd("Page.captureScreenshot", {"format": "png", "optimizeForSpeed": True})
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(answer["data"]))).convert("RGB"))


def colour_levels(image):
    """0 = no traffic colour, 1 = fast, 2 = medium, 3 = slow, 4 = very slow"""
    levels = np.zeros(image.shape[:-1], dtype=np.uint8)
    for number, colour in enumerate(COLOURS, start=1):
        levels[(np.abs(image.astype(int) - colour).max(axis=-1) <= COLOUR_TOLERANCE)] = number
    return levels


def cut_patches(image, positions, radius):
    patches = []
    for x, y in positions:
        x, y = int(round(x)), int(round(y))
        patches.append(image[y - radius:y + radius + 1, x - radius:x + radius + 1])
    return colour_levels(np.array(patches))


def read_map(driver, previous_map):
    """Wait until the whole map has changed to the new time and stopped changing.
    (We change the day every time, so the map should look different from the one before.)"""
    time.sleep(1.2)
    last_map = None
    for attempt in range(12):
        image = screenshot(driver)
        small_map = colour_levels(image[::4, ::4])
        settled = last_map is not None and (small_map != last_map).sum() < 20
        still_old = previous_map is not None and (small_map != previous_map).sum() < 20 and attempt < 4
        # Traffic is drawn when at least a little of the map has traffic colours
        drawn = (small_map > 0).mean() > MIN_TRAFFIC_SHARE
        if settled and drawn and not still_old:
            return image, small_map
        last_map = small_map
        time.sleep(0.5 if drawn else 2)
    raise RuntimeError("Google did not draw the traffic colours")


# %% [markdown]
# ## Scrape one map view
# Progress is saved after every hour of the day, so a stopped run can continue.

# %%
def time_names(times):
    return [f"{day} {minutes}" for day, minutes in times]


def load_progress(path, ids, times):
    if os.path.exists(path):
        with np.load(path, allow_pickle=False) as saved:
            if list(saved["ids"]) == ids and list(saved["times"]) == time_names(times):
                return list(saved["patches"]), list(saved["shown"])
    return [], []


def save_progress(path, ids, times, patches, shown):
    np.savez_compressed(path, patches=np.array(patches), shown=np.array(shown), ids=np.array(ids),
                        times=np.array(time_names(times)))


def scrape_view(number, view, cameras, times):
    window, size, (centre_x, centre_y), ids = view
    path = os.path.join(CACHE_DIR, f"view_{number}{'_test' if TEST else ''}.npz")
    patches, shown = load_progress(path, ids, times)
    if len(patches) == len(times):
        print(f"View {number}: already done", flush=True)
        return np.array(patches), shown

    places = cameras.set_index("camera_id").loc[ids]
    positions = []
    for place in places.itertuples():
        x, y = world_pixel(place.lat, place.lon)
        positions.append((size[0] / 2 + x - centre_x, size[1] / 2 + y - centre_y))
    radius = round(WIDE_RADIUS_METERS / meters_per_pixel())

    driver = open_browser(show="--show" in sys.argv)
    try:
        driver.set_window_size(*window)
        open_map(driver, *to_lat_lon(centre_x, centre_y))
        page = driver.execute_script("return [innerWidth, innerHeight, devicePixelRatio]")
        if page != [*size, 1]:
            raise RuntimeError(f"The page is {page}, expected {[*size, 1]}")

        started, first, current_map = time.time(), len(patches), None
        for day, minutes in times[len(patches):]:
            shown.append(choose_time(driver, day, minutes))
            image, current_map = read_map(driver, current_map)
            patches.append(cut_patches(image, positions, radius))
            if len(patches) % (12 * len(DAYS)) == 0:          # one hour of the day, all 7 days
                stop_if_blocked(driver)
                save_progress(path, ids, times, patches, shown)
                speed = (time.time() - started) / (len(patches) - first)
                print(f"  view {number}: {len(patches)} of {len(times)} "
                      f"(about {speed * (len(times) - len(patches)) / 60:.0f} min left)", flush=True)
    finally:
        driver.quit()
    save_progress(path, ids, times, patches, shown)
    print(f"View {number}: done, {len(ids)} cameras, {(time.time() - started) / 60:.1f} min", flush=True)
    return np.array(patches), shown


def scrape_view_with_retry(number, view, cameras, times):
    for attempt in range(1, 4):
        try:
            return scrape_view(number, view, cameras, times)
        except Exception as error:
            if blocked.is_set() or attempt == 3:
                raise
            print(f"  view {number}: {str(error).splitlines()[0][:120]} - trying again", flush=True)
            time.sleep(15)


# %% [markdown]
# ## Make the table
# Icons and railway lines can have the same colour as slow traffic, but they never change.
# A pixel that is slow or very slow at *every* day and time is taken out.

# %%
def make_rows(patches, shown, ids, cameras, times):
    radius = patches.shape[2] // 2
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    distance = np.sqrt(xx ** 2 + yy ** 2) * meters_per_pixel()
    places = cameras.set_index("camera_id")

    rows = []
    for c, camera_id in enumerate(ids):
        place = places.loc[camera_id]
        series = patches[:, c]
        real = ~(series >= 3).all(axis=0) if len(times) > 20 else np.ones(distance.shape, dtype=bool)
        use = real & (distance <= RADIUS_METERS)
        if (series[:, use] > 0).sum() == 0:
            use = real & (distance <= WIDE_RADIUS_METERS)
        for t, (day, minutes) in enumerate(times):
            counts = np.bincount(series[t][use], minlength=5)[1:]
            total = counts.sum()
            row = {"day": day, "time": clock(minutes), "google_time": clock(int(shown[t])),
                   "camera_id": camera_id, "camera_name": place["camera_name"],
                   "location_type": place["location_type"], "lat": place["lat"], "lon": place["lon"],
                   "traffic": LEVELS[counts.argmax()] if total > 0 else "No data",
                   "congestion": round((counts * [1, 2, 3, 4]).sum() / total, 2) if total > 0 else None}
            for level, count in zip(LEVELS, counts):
                name = "pct_" + level.lower().replace(" ", "_")
                row[name] = round(100 * count / total, 1) if total > 0 else None
            rows.append(row)
    return rows


# %% [markdown]
# ## Run

# %%
def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    cameras = pd.read_csv(os.path.join(config.DATA_DIR, "cameras.csv"), dtype={"camera_id": str})
    locations = pd.read_csv(os.path.join(config.DATA_DIR, "camera_location_type.csv"), dtype={"camera_id": str})
    cameras = cameras.merge(locations[["camera_id", "location_type"]], on="camera_id", how="left")
    cameras["location_type"] = cameras["location_type"].replace({"Normal road": "Main road"})

    # All 7 days at 06:00, then all 7 days at 06:05, ... (changing the day is quick)
    times = [(day, minutes) for minutes in range(SLIDER_START, SLIDER_END + 1, STEP_MINUTES) for day in DAYS]
    if TEST:
        times = [("Monday", 360), ("Monday", 1005), ("Sunday", 1020), ("Friday", 1085), ("Tuesday", 1320)]

    views = plan_all_views(cameras)
    print(f"{len(cameras)} cameras in {len(views)} map views ({[len(view[3]) for view in views]}), "
          f"{len(times)} times each", flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=BROWSERS) as pool:
        jobs = [pool.submit(scrape_view_with_retry, number, view, cameras, times)
                for number, view in enumerate(views, start=1)]
        for view, job in zip(views, jobs):
            patches, shown = job.result()
            rows += make_rows(patches, shown, view[3], cameras, times)

    table = pd.DataFrame(rows)
    table["day"] = pd.Categorical(table["day"], DAYS, ordered=True)
    table = table.sort_values(["day", "time", "camera_id"], key=lambda s: s.astype(int) if s.name == "camera_id" else s)
    path = os.path.join(CACHE_DIR, "test.csv") if TEST else OUTPUT_CSV
    table.to_csv(path, index=False, encoding="utf-8-sig")      # utf-8-sig: Excel shows the Thai names
    print(f"Saved {len(table)} rows to {path}")
    print(table["traffic"].value_counts().to_string())


if __name__ == "__main__":
    main()
