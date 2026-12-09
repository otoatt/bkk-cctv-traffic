# %% [markdown]
# # Traffic data with Selenium (Longdo Traffic Index)
# The cameras tell us how many vehicles are in a picture. To check how reliable
# that is, we need a traffic measure that does not come from our cameras.
#
# The **Longdo Traffic Index** (https://traffic.longdo.com/trafficindex) says how
# congested Greater Bangkok is, from 0 (no traffic) to 10 (every road jammed),
# updated every 5 minutes. It is one number for the whole city, not per road.
#
# Why Selenium: the chart is drawn by JavaScript and the daily table is put in a
# frame by JavaScript, so `requests` + BeautifulSoup only sees an empty page.
#
# | Output | What it has |
# |---|---|
# | `data/longdo_index_5min.csv` | index every 5 minutes, last 7 days |
# | `data/longdo_index_daily.csv` | highest and average index of each day this year |
#
# The 5-minute chart only goes back 7 days. Each run adds the new rows to the CSV,
# so run it at least once a week to keep the series without gaps.
#
# Longdo allows reuse if we credit them: "Longdo Traffic (https://traffic.longdo.com)".
#
# Run: `python -X utf8 scrape_traffic_selenium.py`  (add `--show` to watch Chrome work)

# %%
import os
import sys
import time

import pandas as pd
from selenium import webdriver
from selenium.common.exceptions import TimeoutException
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

import config

config.make_output_folders()

INDEX_URL = "https://traffic.longdo.com/trafficindex"
DAILY_URL = "https://traffic.longdo.com/trafficdaily"
INDEX_CSV = os.path.join(config.DATA_DIR, "longdo_index_5min.csv")
DAILY_CSV = os.path.join(config.DATA_DIR, "longdo_index_daily.csv")

WAIT_SECONDS = 40
CRAWL_DELAY_SECONDS = 10   # asked for in https://traffic.longdo.com/robots.txt

THAI_MONTHS = ["มกราคม", "กุมภาพันธ์", "มีนาคม", "เมษายน", "พฤษภาคม", "มิถุนายน",
               "กรกฎาคม", "สิงหาคม", "กันยายน", "ตุลาคม", "พฤศจิกายน", "ธันวาคม"]


# %% [markdown]
# ## Browser

# %%
def open_browser(show=False):
    options = webdriver.ChromeOptions()
    if not show:
        options.add_argument("--headless=new")
    options.add_argument("--window-size=1280,1000")
    driver = webdriver.Chrome(options=options)   # Selenium finds the right chromedriver itself
    driver.set_page_load_timeout(90)
    return driver


def open_frame(driver, url, frame_css):
    """Open a page and go inside one of its frames."""
    driver.get(url)
    WebDriverWait(driver, WAIT_SECONDS).until(
        EC.frame_to_be_available_and_switch_to_it((By.CSS_SELECTOR, frame_css)))


# %% [markdown]
# ## 1. Index every 5 minutes
# The points are in a Google Charts table, a JavaScript variable called `data`
# inside the chart frame. We wait until it is filled, then read it.

# %%
def scrape_index(driver):
    open_frame(driver, INDEX_URL, "iframe[src*='chart.jsp']")

    WebDriverWait(driver, WAIT_SECONDS).until(lambda d: d.execute_script(
        "return !!(window.data && data.getNumberOfRows && data.getNumberOfRows() > 0)"))
    points = driver.execute_script("""
        var points = [];
        for (var i = 0; i < data.getNumberOfRows(); i++) {
            points.push([data.getValue(i, 0).getTime(), data.getValue(i, 1)]);
        }
        return points;
    """)

    table = pd.DataFrame(points, columns=["timestamp", "traffic_index"])
    # JavaScript times are UTC milliseconds. The project uses plain Bangkok time.
    times = pd.to_datetime(table["timestamp"], unit="ms", utc=True)
    table["timestamp"] = times.dt.tz_convert(config.TIMEZONE).dt.tz_localize(None).dt.as_unit("s")
    return table.dropna()


def add_to_csv(new_rows):
    """Add new rows to the CSV. If a time is in both, keep the newest scrape."""
    if os.path.exists(INDEX_CSV):
        old_rows = pd.read_csv(INDEX_CSV, parse_dates=["timestamp"])
        new_rows = pd.concat([old_rows, new_rows])
    table = new_rows.drop_duplicates(subset="timestamp", keep="last").sort_values("timestamp")
    table.to_csv(INDEX_CSV, index=False)
    return table


# %% [markdown]
# ## 2. Highest and average index of each day
# The table shows the day and Thai month; the (Buddhist) year is in the heading.

# %%
def scrape_daily(driver):
    open_frame(driver, DAILY_URL, "iframe#frame")
    WebDriverWait(driver, WAIT_SECONDS).until(
        EC.presence_of_element_located((By.CSS_SELECTOR, "td.peak")))

    heading = driver.find_element(By.TAG_NAME, "h2").text        # "สถิติรายวัน ปี 2569"
    year = int(heading.split()[-1]) - 543

    # One script call is much faster than asking Selenium for every cell
    cells = driver.execute_script("""
        return Array.from(document.querySelectorAll('tbody tr'))
            .filter(row => row.querySelector('td.peak'))
            .map(row => [row.className, row.querySelector('.date').textContent,
                         row.cells[1].textContent, row.querySelector('td.peak').textContent,
                         row.querySelector('td.avg').textContent]);
    """)

    rows = []
    for row_class, day, day_and_month, peak, average in cells:
        month = THAI_MONTHS.index(day_and_month.replace(day, "", 1).strip()) + 1
        date = pd.Timestamp(year, month, int(day))
        # The page marks each row with its weekday (row0 = Sunday), so check our date with it
        if row_class.split()[0] != f"row{date.isoweekday() % 7}":
            raise ValueError(f"Wrong weekday for {date.date()}: did the page change?")
        rows.append({"date": date, "index_peak": float(peak), "index_average": float(average)})

    table = pd.DataFrame(rows).sort_values("date")
    today = pd.Timestamp.now(tz=config.TIMEZONE).tz_localize(None).normalize()
    return table[table["date"] < today]      # today is not finished yet


# %% [markdown]
# ## Run

# %%
def main():
    driver = open_browser(show="--show" in sys.argv)
    try:
        new_rows = scrape_index(driver)
        table = add_to_csv(new_rows)
        print(f"5-minute index: {len(new_rows)} rows scraped, {len(table)} in {INDEX_CSV}")
        print(f"  {table['timestamp'].min()} to {table['timestamp'].max()}")

        time.sleep(CRAWL_DELAY_SECONDS)

        daily = scrape_daily(driver)
        daily.to_csv(DAILY_CSV, index=False)
        print(f"Daily index: {len(daily)} days in {DAILY_CSV}")
        print(f"  {daily['date'].min().date()} to {daily['date'].max().date()}")
    except TimeoutException:
        sys.exit(f"The page did not load in time: {driver.current_url} (title: {driver.title}). "
                 "Try again later, or run with --show to see what Chrome sees.")
    finally:
        driver.quit()


if __name__ == "__main__":
    main()
