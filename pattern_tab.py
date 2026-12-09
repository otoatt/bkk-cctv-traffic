"""
Dashboard tab for the project's topic:
How well do traffic cameras show Bangkok's normal traffic pattern?

Reads the files made by analyse_by_type.py. Called from app.py.
"""

import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

TOPIC = "How well do traffic cameras show Bangkok's normal traffic pattern?"
COLOURS = {"Main road": "#257de0", "Intersection": "#f47230"}
NAMES = {"Main road": "Normal roads", "Intersection": "Intersections"}      # the words used in the slides
GOOGLE_COLOUR = "#8c8c8c"
GOOGLE_AREA = {"Main road": "the road the camera is on", "Intersection": "all roads within 75 m"}
# column, chart title, unit, what the hover text says
CHARTS = [
    ("not_green", "Google: road that is slow (yellow or red)", "%", "of the road is slow"),
    ("vehicles", "Cameras: vehicles in one picture", "", " vehicles per picture"),
    ("full", "Cameras: picture covered by vehicles", "%", "of the picture is covered"),
]
SUNSET, LAST_HOUR = 18.5, 21


@st.cache_data
def load(data_dir, file_name, changed):
    return pd.read_csv(os.path.join(data_dir, file_name), dtype={"camera_id": str})


def read(data_dir, file_name):
    file_path = os.path.join(data_dir, file_name)
    return load(data_dir, file_name, os.path.getmtime(file_path)) if os.path.exists(file_path) else None


def clock(hour):
    return f"{int(hour):02d}:{int(hour % 1 * 60):02d}"


def draw(profile, colour, tops, charts=CHARTS, peaks=False):
    """Charts above each other, so every chart keeps its own real numbers. peaks=True marks the highest point."""
    figure = make_subplots(rows=len(charts), cols=1, shared_xaxes=True, vertical_spacing=0.42 / len(charts),
                           subplot_titles=[f"<b>{title}</b>" for _, title, _, _ in charts])
    times = [f"{clock(hour)}–{clock(hour + 0.5)}" for hour in profile["clock"]]
    for row, (column, _, unit, words) in enumerate(charts, start=1):
        figure.add_trace(go.Scatter(
            x=profile["clock"] + 0.25, y=profile[column], mode="lines", customdata=times,
            line={"color": GOOGLE_COLOUR if row == 1 else colour, "width": 2.5},
            hovertemplate=f"%{{customdata}}<br><b>%{{y:.1f}}{unit}</b> {words.strip()}<extra></extra>"), row=row, col=1)
        if peaks:
            top = profile.loc[profile[column].idxmax()]
            figure.add_trace(go.Scatter(
                x=[top["clock"] + 0.25], y=[top[column]], mode="markers+text", text=[f"{clock(top['clock'])} "],
                textposition="top left", textfont_size=13, hoverinfo="skip",
                marker={"size": 10, "color": GOOGLE_COLOUR if row == 1 else colour}), row=row, col=1)
        figure.add_vrect(x0=SUNSET, x1=LAST_HOUR, fillcolor="#808080", opacity=0.12, line_width=0, row=row, col=1,
                         annotation_text="dark", annotation_position="top left", annotation_font_size=12)
        figure.update_yaxes(range=[0, tops[column] * (1.3 if peaks else 1.15)], ticksuffix=unit, nticks=5, row=row, col=1)
    figure.update_xaxes(range=[6, LAST_HOUR], tickvals=list(range(6, 22, 3)),
                        ticktext=[clock(hour) for hour in range(6, 22, 3)], showgrid=False, showticklabels=True, ticklabelstandoff=8)
    figure.update_annotations(selector={"xanchor": "center"}, x=0, xanchor="left", font_size=14)
    figure.update_layout(height=240 * len(charts), showlegend=False, margin={"l": 10, "r": 10, "t": 30, "b": 10})
    return figure


def together_table(main_roads):
    """Four times of a weekday on normal roads that show what the two data sets say together."""
    moments = [(6.0, "Quiet: few vehicles, moving fast"),
               (7.5, "Busy but moving: many vehicles, still fast"),
               (18.0, "Rush hour: many vehicles, slow"),
               (19.0, "Still slow, but fewer vehicles counted: RF-DETR probably misses some in the dark")]
    rows = []
    for hour, meaning in moments:
        values = main_roads.set_index("clock").loc[hour]
        rows.append({"Time": f"{clock(hour)}–{clock(hour + 0.5)}", "Vehicles per picture": f"{values['vehicles']:.1f}",
                     "Picture covered": f"{values['full']:.0f}%", "Google: road that is slow": f"{values['not_green']:.0f}%",
                     "What it tells us": meaning})
    return pd.DataFrame(rows)


def show(data_dir, confidence, header=True):
    profiles = read(data_dir, "pattern_profiles.csv")
    matches = read(data_dir, "pattern_matches.csv")
    by_camera = read(data_dir, "camera_match_by_type.csv")
    if profiles is None or matches is None or by_camera is None:
        st.info("No results for this tab yet. Run `python -X utf8 analyse_by_type.py` first.")
        return

    match = matches.set_index(["location_type", "measure"])["match"]
    cameras = matches.drop_duplicates("location_type").set_index("location_type")["cameras"]
    if header:
        st.subheader("Fairly well on normal roads, and less clearly at intersections")
        st.markdown("We compare the camera pictures with Google Maps' typical traffic, at the same place, day of the week and "
                    "time. **How full the picture is** follows Google better than **how many vehicles** are in it.")

        tiles = st.columns(4)
        for tile, (kind, measure, label) in zip(tiles, [
                ("Main road", "full", "Normal roads: how full"), ("Main road", "vehicles", "Normal roads: vehicles"),
                ("Intersection", "full", "Intersections: how full"), ("Intersection", "vehicles", "Intersections: vehicles")]):
            tile.metric(label, f"{match[kind, measure]:.2f}")
        st.caption("Match with Google: 1 = they go up and down exactly together, 0 = no relation (correlation over 7 days, "
                   f"06:00–21:00). This tab always uses RF-DETR at confidence {confidence:.2f}, and the sidebar filters do not change it.")
        st.divider()

    # ---------------- average day ----------------
    days = st.radio("Average day", ["Weekdays", "Weekend"], horizontal=True, key="pattern_days")
    average = profiles[(profiles["camera_id"] == "all") & (profiles["days"] == days)]
    tops = average[[column for column, *_ in CHARTS]].max()
    for area, kind in zip(st.columns(2, gap="large"), ["Main road", "Intersection"]):
        with area:
            st.subheader(NAMES[kind])
            st.caption(f"{cameras[kind]} cameras. Google: {GOOGLE_AREA[kind]}.")
            st.plotly_chart(draw(average[average["location_type"] == kind], COLOURS[kind], tops),
                            width="stretch", key=f"pattern_{kind}")

    # ---------------- what the two data sets say together ----------------
    st.divider()
    st.subheader("What the two data sets tell us together")
    st.markdown("The cameras show how **crowded** a road is. Google shows how **slow** it usually is. "
                "This is an average weekday on normal roads:")
    weekday_main = profiles[(profiles["camera_id"] == "all") & (profiles["days"] == "Weekdays")
                            & (profiles["location_type"] == "Main road")]
    st.dataframe(together_table(weekday_main), hide_index=True, width="stretch")
    st.markdown("07:30 and 18:00 have almost the same number of vehicles, but 18:00 is much slower. "
                "So counting vehicles alone cannot tell us if traffic is slow.")

    # ---------------- one camera ----------------
    st.divider()
    st.subheader("Look at one camera")
    left, right = st.columns([1, 2], gap="large")
    with left:
        kind = st.radio("Location type", ["Main road", "Intersection"], horizontal=True, key="pattern_kind",
                        format_func=NAMES.get)
        choices = by_camera[by_camera["location_type"] == kind].set_index("camera_id")
        camera = st.selectbox("Camera (best match first)", choices.index, key=f"pattern_camera_{kind}",
                              format_func=lambda camera_id: f"{camera_id} - {choices.loc[camera_id, 'camera_name']}")
        if pd.isna(choices.loc[camera, "match_vehicles"]):
            st.info("Google's colours never change here, so we cannot measure a match.")
        else:
            st.metric("Match: how full the picture is", f"{choices.loc[camera, 'match_full']:.2f}")
            st.metric("Match: number of vehicles", f"{choices.loc[camera, 'match_vehicles']:.2f}")
        average_match = by_camera.groupby("location_type")["match_vehicles"].mean()
        st.caption(f"One camera alone is not reliable: the number of vehicles matches only {average_match['Main road']:.2f} "
                   f"on average for a normal-road camera and {average_match['Intersection']:.2f} for an intersection camera. "
                   "Averaging many cameras works better.")
    with right:
        one = profiles[(profiles["camera_id"] == camera) & (profiles["days"] == days)]
        one_tops = one[[column for column, *_ in CHARTS]].max().clip(lower=1)
        st.caption(f"{days}, from the choice above")
        st.plotly_chart(draw(one, COLOURS[kind], one_tops), width="stretch", key="pattern_one")
