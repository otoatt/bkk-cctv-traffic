"""
Summary tab: the main page of the dashboard. The other tabs hold the supporting detail.

Reads the files made by analyse_by_type.py and analyse_external.py. Called from app.py.
(answer_tab_old.py is the page before it became the main page.)
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import pattern_tab

MEASURES = [("full", "How full the picture is"), ("vehicles", "Number of vehicles")]
KINDS = ["Main road", "Intersection"]
SUNSET_BEFORE, SUNSET_AFTER = 18.0, 18.5      # the half hours before and after sunset (about 18:30)
TEAL, GREY = "#12a594", "#8c8c8c"
NO_TOOLBAR = {"displayModeBar": False}        # on a phone, the toolbar covers the legend


# ------------------------------------------------------------------
# Charts
# ------------------------------------------------------------------
def draw_scores(match):
    """One bar per score, from 0 (no match) to 1 (perfect match)."""
    figure = go.Figure()
    for kind in KINDS:
        figure.add_trace(go.Bar(
            y=[label for _, label in MEASURES], x=[match[kind, measure] for measure, _ in MEASURES], orientation="h",
            name=pattern_tab.NAMES[kind], marker_color=pattern_tab.COLOURS[kind], texttemplate="<b>%{x:.2f}</b>",
            textposition="outside", hovertemplate=pattern_tab.NAMES[kind] + ", %{y}: <b>%{x:.2f}</b><extra></extra>"))
    figure.update_xaxes(range=[0, 1.05], tickvals=[0, 0.25, 0.5, 0.75, 1], title="0 = no match, 1 = perfect match")
    figure.update_yaxes(autorange="reversed")
    figure.update_layout(height=300, barmode="group", bargap=0.35, bargroupgap=0.1,
                         legend={"orientation": "h", "y": 1.15, "x": 0}, margin={"l": 10, "r": 10, "t": 40, "b": 10})
    return figure


def draw_colours(colours):
    """How full the pictures are when Google's road is green, and when it is yellow or red."""
    figure = go.Figure([
        go.Bar(x=[pattern_tab.NAMES[kind] for kind in colours["location_type"]], y=colours[column], name=label, marker_color=colour,
               texttemplate="<b>%{y:.0f}%</b>", textposition="outside", cliponaxis=False,
               hovertemplate=f"%{{x}}, {label}: <b>%{{y:.1f}}%</b> of the picture<extra></extra>")
        for column, label, colour in [("green", "Google says fast (green)", "#3fa66b"), ("slow", "Google says slow (yellow or red)", "#e5484d")]])
    figure.update_yaxes(range=[0, colours[["green", "slow"]].max().max() * 1.2], ticksuffix="%", nticks=5,
                        title="Picture covered by vehicles")
    figure.update_layout(height=320, barmode="group", bargap=0.45, bargroupgap=0.1,
                         legend={"orientation": "h", "y": 1.18, "x": 0}, margin={"l": 10, "r": 10, "t": 30, "b": 10})
    return figure


def draw_groups(table, groups, kinds):
    """Match with Google in two conditions, side by side for each type of road."""
    figure = go.Figure()
    for group, colour in zip(groups, [GREY, TEAL]):
        values = [table[kind, group] for kind in kinds]
        figure.add_trace(go.Bar(x=[pattern_tab.NAMES[kind] for kind in kinds], y=values, name=group, marker_color=colour,
                                texttemplate="%{y:.2f}", textposition="outside", cliponaxis=False,
                                hovertemplate="%{x}, " + group.lower() + ": <b>%{y:.2f}</b><extra></extra>"))
    figure.update_yaxes(range=[0, 1.05], tickvals=[0, 0.25, 0.5, 0.75, 1], title="Match with Google")
    figure.update_layout(height=300, barmode="group", bargap=0.45 if len(kinds) > 1 else 0.7, bargroupgap=0.1,
                         legend={"orientation": "h", "y": 1.18, "x": 0}, margin={"l": 10, "r": 10, "t": 30, "b": 10})
    return figure


def draw_places(places):
    """Match with Google for cameras near each kind of place and cameras that are not."""
    figure = go.Figure([
        go.Bar(x=places[column], y=places["place"], orientation="h", name=label, marker_color=colour, texttemplate="%{x:.2f}",
               textposition="outside", customdata=places[f"{column}_cameras"],
               hovertemplate=f"%{{y}}, {label.lower()}: <b>%{{x:.2f}}</b> (%{{customdata}} cameras)<extra></extra>")
        for column, label, colour in [("near", "Near one (within 500 m)", TEAL), ("far", "Not near one", GREY)]])
    figure.update_xaxes(range=[0, 1.05], tickvals=[0, 0.25, 0.5, 0.75, 1], title="Match with Google")
    figure.update_yaxes(autorange="reversed")
    figure.update_layout(height=60 * len(places) + 60, barmode="group", bargap=0.3, bargroupgap=0.05,
                         legend={"orientation": "h", "y": 1.12, "x": 0}, margin={"l": 10, "r": 10, "t": 30, "b": 10})
    return figure


def draw_pm25(days):
    """Traffic and PM2.5 on each day, above each other. The highest day is in the strong colour."""
    panels = [("full", "Traffic: picture covered by vehicles", "%", TEAL), ("pm25", "Air quality: PM2.5 (µg/m³)", "", GREY)]
    figure = make_subplots(rows=2, cols=1, vertical_spacing=0.25, subplot_titles=[f"<b>{title}</b>" for _, title, _, _ in panels])
    for row, (column, _, unit, colour) in enumerate(panels, start=1):
        figure.add_trace(go.Bar(x=days.index, y=days[column], marker={"color": colour, "opacity": [1 if value == days[column].max()
                                                                                                  else 0.45 for value in days[column]]},
                                texttemplate=f"%{{y:.1f}}{unit}", textposition="outside", cliponaxis=False,
                                hovertemplate=f"%{{x}}: <b>%{{y:.1f}}{unit or ' µg/m³'}</b><extra></extra>"), row=row, col=1)
        figure.update_yaxes(range=[0, days[column].max() * 1.25], visible=False, row=row, col=1)
    figure.update_annotations(x=0, xanchor="left", font_size=14)
    figure.update_xaxes(type="category")
    figure.update_layout(height=400, showlegend=False, bargap=0.4, margin={"l": 10, "r": 10, "t": 30, "b": 10})
    return figure


def pm25_finding(days):
    """What the graph shows, in words."""
    most, least = days.idxmax(), days.idxmin()
    parts = []
    if most["full"] != most["pm25"]:
        parts.append(f"Traffic was heaviest on {most['full']}, but PM2.5 was highest on {most['pm25']}.")
    if least["full"] != least["pm25"]:
        parts.append(f"Traffic was lightest on {least['full']}, but PM2.5 was lowest on {least['pm25']}.")
    return " ".join(parts)


# ------------------------------------------------------------------
# Tables
# ------------------------------------------------------------------
def factor_table(score, places, facts):
    """Table 1: every external factor and whether it changes the match."""
    def both(factor, measure, first, second):
        return "; ".join(f"{pattern_tab.NAMES[kind].lower()} {score[factor, measure, kind, first]:.2f} → "
                         f"{score[factor, measure, kind, second]:.2f}" for kind in KINDS).capitalize()

    top = places.iloc[0]
    rows = [
        ("Rain", "Dry → rainy hours", both("rain", "full", "Dry hours", "Rainy hours"), "No clear effect"),
        ("Darkness", "Whole day → daylight only", both("daylight", "full", "Whole day", "Daylight only"), "No clear effect"),
        ("Road size", "Secondary → primary roads", both("road", "full", "Secondary roads", "Primary roads"),
         "No clear effect"),
        ("Traffic lights", "Intersections without → with a light on the map",
         f"{score['light', 'full', 'Intersection', 'No light on the map']:.2f} → "
         f"{score['light', 'full', 'Intersection', 'Light on the map']:.2f}", "No clear effect"),
        ("Nearby places", "Cameras not near → near each kind of place (within 500 m)",
         f"Biggest change: {top['place'].lower()} {top['far']:.2f} → {top['near']:.2f}", "No clear effect"),
    ]
    if "pm25" in facts:
        rows.append(("Air quality", "Link between heavy traffic and PM2.5 in the next 12 hours", f"{facts['pm25']:.2f} at most",
                     "Weak link, so PM2.5 cannot confirm traffic"))
    return pd.DataFrame(rows, columns=["Factor", "What we compared", "Result", "Conclusion"]).set_index("Factor")


def source_table():
    """Table 2: where all the data comes from."""
    rows = [
        ("BMA camera pictures and locations", "Given for the project", "Vehicles, how full each road is, and where each camera is"),
        ("Google Maps typical traffic", "Web scraping (Selenium)", "The normal traffic pattern we compare the cameras with"),
        ("OpenStreetMap roads and places", "API", "Type of road, and places near each camera"),
        ("OpenStreetMap traffic lights", "API", "Which cameras are near a traffic light"),
        ("Open-Meteo weather", "API", "Rain in every hour, and sunset times"),
        ("Open-Meteo air quality", "API", "PM2.5 in every hour"),
    ]
    return pd.DataFrame(rows, columns=["Source", "How we collected it", "What we use it for"]).set_index("Source")


# ------------------------------------------------------------------
# Page
# ------------------------------------------------------------------
def open_tab(name):
    st.session_state["tab"] = name


def support(name, tab_names):
    """A button that opens the tab with the supporting detail."""
    if name in tab_names:
        st.button(f"Supporting detail: {name}", icon=":material/arrow_forward:", key=f"open_{name}", type="tertiary",
                  on_click=open_tab, args=(name,))


def show_external(data_dir, facts, tab_names, numbers=True):
    """numbers=False: headings without the section numbers of the long Summary."""
    def heading(number, name):
        st.subheader(f"{number} {name}" if numbers else name)

    matches = pattern_tab.read(data_dir, "external_matches.csv")
    places = pattern_tab.read(data_dir, "external_places.csv")
    if matches is None or places is None:
        st.info("No results for this section yet. Run `python -X utf8 analyse_external.py` first.")
        return
    places = places.loc[(places["near"] - places["far"]).abs().sort_values(ascending=False).index]      # biggest difference first
    score = matches.set_index(["factor", "measure", "location_type", "group"])["match"]
    cameras = matches.set_index(["factor", "measure", "location_type", "group"])["cameras"]

    st.markdown("We collected external data to test whether other conditions change how well the cameras match Google. "
                "**Rain, darkness, road size, traffic lights and nearby places do not change it clearly.**")
    st.markdown("**Table 1. Effect of each external factor**")
    st.table(factor_table(score, places, facts))
    st.caption("Every result in this table uses how much of the picture is covered by vehicles. A difference is clear when its 95% range "
               "does not include 0 (cameras picked again at random 2,000 times).")

    left, right = st.columns(2, gap="large")
    with left:
        heading("3.1", "Rain")
        st.markdown("**Figure 3. Match in dry and rainy hours**")
        st.plotly_chart(draw_groups(score["rain", "full"], ["Dry hours", "Rainy hours"], KINDS), width="stretch", config=NO_TOOLBAR, key="summary_rain")
        rain = (f" In rainy hours the pictures are also only {abs(facts['rain']):.0f}% {'fuller' if facts['rain'] >= 0 else 'emptier'} "
                "than usual." if "rain" in facts else "")
        st.markdown(f"**Finding:** The match is similar in dry and rainy hours.{rain}")
    with right:
        heading("3.2", "Darkness")
        st.markdown("**Figure 4. Match for the whole day and for daylight only**")
        st.plotly_chart(draw_groups(score["daylight", "full"], ["Whole day", "Daylight only"], KINDS), width="stretch", config=NO_TOOLBAR,
                        key="summary_daylight")
        st.markdown("**Finding:** The match is about the same with or without the dark hours, so darkness does not clearly change it.")
    support("Weather & air", tab_names)

    left, right = st.columns(2, gap="large")
    with left:
        heading("3.3", "Road size")
        st.markdown("**Figure 5. Match on secondary and primary roads**")
        st.plotly_chart(draw_groups(score["road", "full"], ["Secondary roads", "Primary roads"], KINDS), width="stretch", config=NO_TOOLBAR,
                        key="summary_road")
        st.markdown(f"**Finding:** Cameras on primary (bigger) roads score higher, but the difference is not clear. Only "
                    f"{cameras['road', 'full', 'Main road', 'Secondary roads']} normal-road cameras are on secondary roads, so it "
                    "could be chance.")
    with right:
        heading("3.4", "Traffic lights")
        st.markdown("**Figure 6. Match at intersections, by traffic light**")
        st.plotly_chart(draw_groups(score["light", "full"], ["No light on the map", "Light on the map"], ["Intersection"]),
                        width="stretch", config=NO_TOOLBAR, key="summary_light")
        st.markdown("**Finding:** The match is almost the same, so traffic lights do not explain why intersections score lower.")

    left, right = st.columns(2, gap="large")
    with left:
        heading("3.5", "Nearby places")
        st.markdown("**Figure 7. Match for cameras near each place and cameras that are not**")
        st.plotly_chart(draw_places(places), width="stretch", config=NO_TOOLBAR, key="summary_places")
        st.markdown("**Finding:** Being near a place sometimes raises the match and sometimes lowers it, and no difference is clear. "
                    "Nearby places do not explain how well the cameras match Google.")
        st.caption("Bus stops and restaurants are not shown, because almost all the cameras are near one.")
        support("Roads & places", tab_names)
    with right:
        if "pm25_days" in facts:
            heading("3.6", "Air quality")
            st.markdown("**Figure 8. Traffic and PM2.5 on each day.** If they were linked, both would be highest on the same days. "
                        "The strong colour shows the highest day.")
            st.plotly_chart(draw_pm25(facts["pm25_days"]), width="stretch", config=NO_TOOLBAR, key="summary_pm25")
            st.markdown(f"**Finding:** {pm25_finding(facts['pm25_days'])} The link is weak, so PM2.5 cannot be used to confirm traffic.")
            st.caption("Average of all cameras, 06:00–22:00. PM2.5 is Open-Meteo's estimate. Hour by hour, the link between heavy traffic "
                       f"and PM2.5 in the next 12 hours is {facts['pm25']:.2f} at most (1 = perfect link).")

    if "weather_share" in facts:
        heading("3.7", "All factors together")
        st.markdown(f"We also built a model that predicts the number of vehicles. Weather is only **{facts['weather_share']:.0%}** of what "
                    f"the model uses, and location and nearby places **{facts['place']:.0%}**. Each camera's past traffic "
                    f"({facts['history']:.0%}) and the time ({facts['time']:.0%}) matter far more.")
        support("Prediction", tab_names)


def explain_covered(examples):
    """What 'picture covered' means, with example pictures: [(picture, time, share covered, vehicles), ...]"""
    with st.container(border=True):
        words, pictures = st.columns([2, 3], gap="large") if examples else (st.container(), None)
        with words:
            st.markdown("**What does “picture covered” mean?**")
            st.markdown("It is **how much of the picture is covered by vehicles**. We also call it **how full the picture is**. "
                        "A higher % usually means a busier road.\n\n"
                        "RF-DETR draws a box around each vehicle. Then:\n\n"
                        "**Picture covered = area of all the vehicle boxes ÷ area of the whole picture**")
            if len({vehicles for *_, vehicles in examples}) == 1 and len(examples) > 1:
                st.markdown(f"Both pictures have **{examples[0][3]} vehicles**, but the traffic is very different. "
                            "Picture covered shows the difference, but the count does not.")
        if examples:
            with pictures:
                for area, (picture, time, covered, vehicles) in zip(st.columns(len(examples)), examples):
                    area.image(picture, width="stretch")
                    area.markdown(f"**{covered:.1%} covered**, {vehicles} vehicles")
                st.caption(f"Orange = covered by vehicles. Same camera on {examples[0][1]:%d %B %Y}, at "
                           + " and ".join(f"{time:%H:%M}" for _, time, *_ in examples) + ".")


def show(data_dir, confidence, facts, tab_names=()):
    profiles = pattern_tab.read(data_dir, "pattern_profiles.csv")
    matches = pattern_tab.read(data_dir, "pattern_matches.csv")
    by_camera = pattern_tab.read(data_dir, "camera_match_by_type.csv")
    if profiles is None or matches is None or by_camera is None:
        st.info("No results yet. Run `python -X utf8 analyse_by_type.py` first.")
        return
    match = matches.set_index(["location_type", "measure"])["match"]
    compared = matches.drop_duplicates("location_type")["cameras"].sum()
    weekdays = profiles[(profiles["camera_id"] == "all") & (profiles["days"] == "Weekdays")]
    one_camera = by_camera.groupby("location_type")["match_full"].mean()
    road, junction = match["Main road", "full"], match["Intersection", "full"]

    # ---------------- executive summary ----------------
    st.header("Executive Summary")
    with st.container(border=True):
        pictures = f"{facts['pictures']:,} pictures" if "pictures" in facts else "Pictures"
        st.markdown(
            f"This project studies whether Bangkok's traffic cameras show the city's normal traffic pattern. {pictures} from "
            f"100 cameras were analysed with RF-DETR, a vehicle detection model, and compared with Google Maps' typical traffic.\n\n"
            f"**The cameras show the normal pattern fairly well on normal roads ({road:.2f}) and less clearly at intersections "
            f"({junction:.2f}).** Our hypothesis is therefore partly supported. The external data shows that vehicle "
            "counts match better in daylight. Rain, road size, traffic lights and nearby places have no clear effect.")
        tiles = st.columns(4)
        tiles[0].metric("Match on normal roads", f"{road:.2f}")
        tiles[1].metric("Match at intersections", f"{junction:.2f}")
        tiles[2].metric("Cameras compared with Google", f"{compared}")
        tiles[3].metric("External data sources", f"{len(source_table()) - 1}")
        st.caption("Match = correlation with Google over 7 days, 06:00–21:00, for how full the picture is. "
                   "1 is a perfect match and 0 is no match.")
    explain_covered(facts.get("covered_examples", []))

    # ---------------- 1. hypothesis ----------------
    st.header("1. Hypothesis and Method", divider="gray")
    boxes = [
        ("Hypothesis", "If the cameras show Bangkok's normal traffic, their pictures should be **fullest when Google says the roads "
                       "are usually slow**."),
        ("Method", "RF-DETR measured the vehicles in each picture (25–31 August 2026). Each picture was compared with **Google Maps' "
                   "typical traffic** at the same place, day of the week and time."),
        ("Result: partly supported", f"The cameras and Google rise and fall together, but not perfectly: **{road:.2f} on normal "
                                     f"roads** and **{junction:.2f} at intersections**."),
    ]
    for area, (title, text) in zip(st.columns(3), boxes):
        with area.container(border=True, height="stretch"):
            st.markdown(f"**{title}**")
            st.markdown(text)

    # ---------------- 2. main result ----------------
    st.header("2. Main Result: Cameras and Google Maps", divider="gray")
    left, right = st.columns(2, gap="large")
    with left:
        colours = pattern_tab.read(data_dir, "google_colours.csv")
        if colours is None:
            st.markdown("**Figure 1. Match between the cameras and Google**")
            st.plotly_chart(draw_scores(match), width="stretch", config=NO_TOOLBAR, key="answer_scores")
        else:
            used = colours.set_index("location_type")["cameras"]
            st.markdown("**Figure 1. Are the pictures fuller when Google says the road is slow?**")
            st.plotly_chart(draw_colours(colours), width="stretch", config=NO_TOOLBAR, key="answer_colours")
            st.caption(f"Both bars use the same cameras: {used['Main road']} on normal roads and {used['Intersection']} at intersections "
                       "where Google shows both fast and slow traffic.")
    with right:
        finding = ""
        if colours is not None:
            fuller = colours.set_index("location_type")
            finding = (f"- **Pictures are fuller when Google says the road is slow.** On normal roads, vehicles cover "
                       f"{fuller.loc['Main road', 'green']:.0f}% of the picture in fast traffic and {fuller.loc['Main road', 'slow']:.0f}% in "
                       f"slow traffic. At intersections the change is smaller ({fuller.loc['Intersection', 'green']:.0f}% to "
                       f"{fuller.loc['Intersection', 'slow']:.0f}%).\n")
        normal_road = weekdays[weekdays["location_type"] == "Main road"].set_index("clock")
        before, after = normal_road.loc[SUNSET_BEFORE], normal_road.loc[SUNSET_AFTER]
        st.markdown("**Key findings**")
        st.markdown(
            f"{finding}- **How full the picture is works better than counting vehicles.** On normal roads it matches Google "
            f"{road:.2f}, and the number of vehicles only {match['Main road', 'vehicles']:.2f}.\n"
            f"- **Cameras are weaker after dark.** Around sunset the vehicle count drops {1 - after['vehicles'] / before['vehicles']:.0%} "
            f"in half an hour, but the slow part of the road on Google only goes from {before['not_green']:.0f}% to "
            f"{after['not_green']:.0f}%.\n"
            f"- **Many cameras together work better than one.** One normal-road camera alone matches only "
            f"{one_camera['Main road']:.2f} on average.")

    st.markdown("**Figure 2. An average weekday.** If the hypothesis is true, both lines should rise and fall at the same times. "
                "The dots show the busiest time.")
    meanings = [
        ("Grey line: % of the road that is slow (Google)", "How much of the road near the cameras Google usually shows as slow (yellow or "
                                                           "red). For example, if 20 m of a 100 m road is yellow or red, **20% of the "
                                                           "road** is slow. **Higher = slower traffic.**"),
        ("Blue or orange line: % of the picture covered (cameras)", "How much of the picture is covered by vehicles. 10% means vehicles cover "
                                                           "one tenth of it. **Higher = fuller road.**"),
        ("How to compare them", "Look at when the lines go up and down, not how high they are, because the two % measure different "
                                "things. The shaded part is after sunset."),
    ]
    with st.container(border=True):
        for area, (title, text) in zip(st.columns(3, gap="medium"), meanings):
            area.markdown(f"**{title}**")
            area.markdown(text)
    charts = [chart for chart in pattern_tab.CHARTS if chart[0] in ("not_green", "full")]
    tops = weekdays[[column for column, *_ in charts]].max()
    for area, kind in zip(st.columns(2, gap="large"), KINDS):
        with area:
            st.markdown(f"**{pattern_tab.NAMES[kind]}**")
            part = weekdays[weekdays["location_type"] == kind]
            figure = pattern_tab.draw(part, pattern_tab.COLOURS[kind], tops, charts, peaks=True)
            figure.update_yaxes(title_text="% of road that is slow", row=1, col=1)
            figure.update_yaxes(title_text="% of picture covered", row=2, col=1)
            figure.update_xaxes(title_text="Time of day", row=2, col=1)
            st.plotly_chart(figure, width="stretch", config=NO_TOOLBAR, key=f"answer_{kind}")
    with st.container(horizontal=True):
        support("Cameras vs Google", tab_names)
        support("Traffic", tab_names)

    # ---------------- 3. external data ----------------
    st.header("3. Analysis of External Data", divider="gray")
    show_external(data_dir, facts, tab_names)

    # ---------------- 4. conclusion ----------------
    st.header("4. Conclusion", divider="gray")
    st.markdown(
        f"1. **The hypothesis is partly supported.** The cameras show the normal traffic pattern fairly well on normal roads "
        f"({road:.2f}) and less clearly at intersections ({junction:.2f}).\n"
        "2. **Measuring how full the picture is** works better than counting vehicles.\n"
        "3. **The cameras work best** when many cameras are averaged. Counting vehicles works best in daylight.\n"
        "4. **Rain, road size, traffic lights and nearby places** have no clear effect on the match, and **PM2.5** cannot confirm traffic.")

    # ---------------- data sources ----------------
    st.header("Data Sources", divider="gray")
    st.markdown("**Table 2. Data used in this project**")
    st.table(source_table())
    st.caption(f"Vehicles were found by RF-DETR 2XLarge at confidence {confidence:.2f}.")
