"""
Summary tab, short version: the answer, how we checked, two graphs, one small table, and what it is useful for.

The long version is show() in answer_tab.py. To use it again: SHORT_SUMMARY = False in config.py.
The details (Figures 3 to 8) are in the External data tab, which is show_external() in answer_tab.py.
"""

import pandas as pd
import streamlit as st

import answer_tab
import config
import look
import pattern_tab

KINDS = answer_tab.KINDS
NAMES = pattern_tab.NAMES


# ------------------------------------------------------------------
# Words that follow the numbers
# ------------------------------------------------------------------
def effect_table(gaps, places, facts):
    """What we checked and whether it clearly changes how well the cameras match Google. The "yes" rows come first."""
    rows = []
    for name, factor, measure, when in [("Daylight", "daylight", "vehicles", "Vehicle counts are {} in daylight"),
                                        ("Road size", "road", "full", "Cameras are {} on bigger roads"),
                                        ("Rain", "rain", "full", "Cameras are {} in rain"),
                                        ("Traffic lights", "light", "full", "Cameras are {} near a traffic light")]:
        part = gaps[(gaps["factor"] == factor) & (gaps["measure"] == measure)]
        clear = part[part["clear"]]
        if len(clear) == 0:
            rows.append((name, "No clear effect"))
            continue
        words = when.format("better" if clear["gap"].mean() > 0 else "worse")
        only = f" ({' and '.join(NAMES[kind].lower() for kind in clear['location_type'])} only)" if len(clear) < len(part) else ""
        rows.append((name, f"**Yes.** {words}{only}"))

    clear = places[places["clear"]]
    rows.append(("Nearby places", f"**Yes.** {', '.join(clear['place'])}" if len(clear) else "No clear effect"))
    if "pm25" in facts:
        rows.append(("Air quality (PM2.5)", "No clear link with traffic" if facts["pm25"] < 0.3 else "**Some link** with traffic"))
    rows.sort(key=lambda row: "**" not in row[1])
    return pd.DataFrame(rows, columns=["What we checked", "Does it matter?"]).set_index("What we checked")


def busiest_times(weekdays):
    """When Google is slowest and when the pictures are fullest, in words."""
    parts = []
    for kind in KINDS:
        part = weekdays[weekdays["location_type"] == kind].set_index("clock")
        google, camera = pattern_tab.clock(part["not_green"].idxmax()), pattern_tab.clock(part["full"].idxmax())
        parts.append(f"{NAMES[kind].lower()}: **both at {google}**" if google == camera
                     else f"{NAMES[kind].lower()}: **Google at {google}, cameras at {camera}**")
    return f"Busiest time on {parts[0]}. At {parts[1]}."


# ------------------------------------------------------------------
# Page
# ------------------------------------------------------------------
ANSWER = ("### Answer: fairly well, if we use many cameras together\n\n"
          "When Google Maps says a road is usually slow, our camera pictures are usually fuller of vehicles too.")


def section(label, heading):
    if config.NEW_LOOK:
        look.pill(label)
    st.header(heading)


def show_score(match, gaps):
    """What the match score means. How it is calculated is explained in the slides."""
    with st.container(key="card_score", border=not config.NEW_LOOK):
        st.markdown("### What is the match score?")
        st.markdown("It is a **correlation**. It shows if Google and our cameras get busy **at the same hours**.\n\n"
                    "- **1** = they always go up and down together\n"
                    "- **0** = no link\n\n"
                    f"So {match['Main road', 'full']:.2f} means they move together quite strongly. "
                    f"It does not mean {match['Main road', 'full']:.0%} correct.")
        difference = gaps[gaps["factor"] == "type"]
        if len(difference) and not difference["clear"].any():
            st.caption("The scores for normal roads and intersections are not clearly different.")


def show_top(match, cameras, gaps, weekdays, facts):
    """New look: the answer, four number cards, what the score means, and the day strip."""
    with st.container(key="card_answer"):
        st.markdown(ANSWER)

    by_hour = weekdays.assign(hour=weekdays["clock"].astype(int)).groupby(["location_type", "hour"])[["not_green", "full"]].mean()
    busiest = {kind: f"{by_hour.loc[kind, 'full'].idxmax():02d}:00" for kind in KINDS}
    items = [(f"Match: {NAMES[kind].lower()}", f"{match[kind, 'full']:.2f}", "/ 1", f"{cameras[kind]} cameras compared with Google",
              look.ring(match[kind, "full"], pattern_tab.COLOURS[kind])) for kind in KINDS]
    if "pictures" in facts:
        items.append(("Pictures", f"{facts['pictures']:,}", "", "100 cameras, 7 days (line = per day)",
                      look.line(facts["pictures_by_day"], answer_tab.TEAL, from_zero=True)))
    items.append(("Busiest hour", busiest["Main road"], "", f"Normal roads on weekdays (intersections {busiest['Intersection']})",
                  look.line(by_hour.loc["Main road", "full"], pattern_tab.COLOURS["Main road"])))
    look.cards(items)
    show_score(match, gaps)

    groups = []
    for kind in KINDS:
        part = by_hour.loc[kind]
        groups.append((NAMES[kind], part.index.tolist(), [
            ("Google", part["not_green"].tolist(), "#b4b4b4", "of the road is usually slow"),
            ("Our cameras", part["full"].tolist(), pattern_tab.COLOURS[kind], "of the picture is covered")]))
    look.day_strip("Are Google and our cameras busy at the same time?",
                   "An average weekday. Stronger colour = busier than the rest of that row. The outlined box is the busiest hour.", groups)


def show_answer_box(match):
    with st.container(border=True):
        st.markdown(ANSWER)
        for tile, kind in zip(st.columns(2), KINDS):
            tile.metric(f"Match with Google: {NAMES[kind].lower()}", f"{match[kind, 'full']:.2f}")


def show_method(facts):
    section("How", "How did we check?")
    examples = facts.get("covered_examples", [])
    words, pictures = st.columns([1, 1], gap="large") if examples else (st.container(), None)
    with words:
        number = f"{facts['pictures']:,} pictures" if "pictures" in facts else "Pictures"
        st.markdown(f"1. **Collect:** {number} from 100 traffic cameras, 25–31 August 2026.\n"
                    "2. **Measure:** RF-DETR (an AI model) finds the vehicles. We measure **how much of the picture they cover**.\n"
                    "3. **Compare:** Google Maps shows how slow each road usually is at that time.")
        st.caption("Picture covered = area of all the vehicle boxes ÷ area of the whole picture")
    if examples:
        with pictures:
            for area, (picture, _, covered, vehicles) in zip(st.columns(len(examples)), examples):
                area.image(picture, width="stretch")
                area.markdown(f"**{covered:.0%} covered**")
            if len(examples) > 1 and len({vehicles for *_, vehicles in examples}) == 1:
                st.caption(f"Both pictures have {examples[0][3]} vehicles, but one road is much fuller. Orange = covered by vehicles.")


def show_results(colours, weekdays):
    section("Result", "What did we find?")
    if colours is not None:
        left, right = st.columns([3, 2], gap="large", vertical_alignment="center")
        with left:
            st.markdown("**Figure 1. Pictures are fuller when Google says the road is slow**")
            st.plotly_chart(answer_tab.draw_colours(colours), width="stretch", config=answer_tab.NO_TOOLBAR, key="short_colours")
        with right:
            rows = colours.set_index("location_type")
            for kind in KINDS:
                st.markdown(f"**{NAMES[kind]}:** vehicles cover {rows.loc[kind, 'green']:.0f}% of the picture in fast traffic, and "
                            f"**{rows.loc[kind, 'slow']:.0f}%** in slow traffic.")

    st.markdown("**Figure 2. The cameras and Google on an average weekday**")
    st.markdown(busiest_times(weekdays))
    st.markdown("- **Grey line (Google):** how much of the road is usually slow (yellow or red). 20% means 20 m of every 100 m.\n"
                "- **Blue or orange line (cameras):** how much of the picture is covered by vehicles.\n"
                "- Look at **when** the lines go up, not how high they are.")
    charts = [chart for chart in pattern_tab.CHARTS if chart[0] in ("not_green", "full")]
    tops = weekdays[[column for column, *_ in charts]].max()
    for area, kind in zip(st.columns(2, gap="large"), KINDS):
        with area:
            st.markdown(f"**{NAMES[kind]}**")
            figure = pattern_tab.draw(weekdays[weekdays["location_type"] == kind], pattern_tab.COLOURS[kind], tops, charts, peaks=True)
            figure.update_yaxes(title_text="% of road that is slow", row=1, col=1)
            figure.update_yaxes(title_text="% of picture covered", row=2, col=1)
            figure.update_xaxes(title_text="Time of day", row=2, col=1)
            st.plotly_chart(figure, width="stretch", config=answer_tab.NO_TOOLBAR, key=f"short_{kind}")


def show(data_dir, facts, tab_names=()):
    files = ["pattern_profiles.csv", "pattern_matches.csv", "camera_match_by_type.csv", "external_gaps.csv", "external_places.csv"]
    profiles, matches, by_camera, gaps, places = (pattern_tab.read(data_dir, name) for name in files)
    if any(table is None for table in (profiles, matches, by_camera, gaps, places)):
        st.info("No results yet. Run `python -X utf8 analyse_by_type.py` and `python -X utf8 analyse_external.py` first.")
        return
    match = matches.set_index(["location_type", "measure"])["match"]
    cameras = matches.drop_duplicates("location_type").set_index("location_type")["cameras"]
    weekdays = profiles[(profiles["camera_id"] == "all") & (profiles["days"] == "Weekdays")]
    one_camera = by_camera.groupby("location_type")["match_full"].mean()["Main road"]

    if config.NEW_LOOK:
        show_top(match, cameras, gaps, weekdays, facts)
    else:
        show_answer_box(match)
        show_score(match, gaps)
    show_method(facts)
    show_results(pattern_tab.read(data_dir, "google_colours.csv"), weekdays)

    section("Why", "What changes the result?")
    st.markdown("We collected other data to see what makes the cameras match Google better or worse.")
    st.table(effect_table(gaps, places, facts))
    answer_tab.support("External data", tab_names)

    section("Use", "What can we use this for?")
    st.markdown(
        "The city can use the cameras it already has to see **when roads are usually busy**. To do it well:\n"
        f"- **Use many cameras together.** One normal-road camera alone scores {one_camera:.2f} on average. "
        f"All {cameras['Main road']} together score {match['Main road', 'full']:.2f}.\n"
        f"- **Measure how full the picture is.** Only counting vehicles scores {match['Main road', 'vehicles']:.2f} on normal roads.\n"
        "- **Be careful at night.** RF-DETR probably misses vehicles in the dark.")
