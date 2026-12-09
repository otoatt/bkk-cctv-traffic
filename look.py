"""
The look of the dashboard: cards, filter button, tab bar, number cards and the day strip.

The colours are mixed from the theme's own text colour, so they work on the dark theme (and on a light one).
To undo: NEW_LOOK = False in config.py, and delete the [theme] part of .streamlit/config.toml.
"""

import base64
import html

import streamlit as st

ACCENT = "#257de0"

CSS = """
<style>
/* page */
[data-testid=stMainBlockContainer] {max-width: 1180px; padding-top: 4.6rem}
[data-testid=stMain] h1 {font-size: 2rem; font-weight: 800; letter-spacing: -.01em; padding: .2rem 0}
[data-testid=stMain] h2 {font-size: 1.55rem; font-weight: 700; letter-spacing: -.01em; padding-top: .2rem}
[data-testid=stMain] h3 {font-size: 1.2rem; font-weight: 700}

/* cards */
[data-testid=stPlotlyChart], [class*="st-key-card_"], [data-testid=stExpander] details, .card {
    background: color-mix(in srgb, currentColor 5%, transparent);
    border: 1px solid color-mix(in srgb, currentColor 13%, transparent); border-radius: 16px}
[data-testid=stPlotlyChart] {overflow: hidden}
[data-testid=stPlotlyChart] .main-svg {background: transparent !important}
[data-testid=stPlotlyChart] .legend .bg {fill-opacity: 0 !important}
[class*="st-key-card_"] {padding: 20px 22px}
[data-testid=stMain] [data-testid=stImage] img {border-radius: 12px}

/* tab bar */
[data-testid=stTabs] [role=tablist] {
    background: color-mix(in srgb, currentColor 5%, transparent);
    border: 1px solid color-mix(in srgb, currentColor 13%, transparent); border-radius: 14px; padding: 5px; gap: 4px}
[data-testid=stTab] {padding: 8px 14px; border-radius: 10px; border: 0; height: auto}
[data-testid=stTab]:hover {background: color-mix(in srgb, currentColor 10%, transparent)}
[data-testid=stTab][aria-selected=true] {background: ACCENT}
[data-testid=stTab][aria-selected=true], [data-testid=stTab][aria-selected=true] * {color: #fff}
[data-testid=stTab] .react-aria-SelectionIndicator {display: none}
[data-testid=stTab] p {font-weight: 600; font-size: .92rem}

/* our own pieces */
.chips {display: flex; flex-wrap: wrap; gap: 8px}
.chip {border: 1px solid color-mix(in srgb, currentColor 18%, transparent); border-radius: 999px; padding: 5px 12px; font-size: 13px;
    color: color-mix(in srgb, currentColor 72%, transparent)}
.chip b {font-weight: 600; margin-left: 5px; color: color-mix(in srgb, currentColor 100%, white 40%)}
.pill {display: inline-block; background: color-mix(in srgb, ACCENT 24%, transparent); color: #7db4f5; border-radius: 999px;
    padding: 4px 11px; font-size: 12px; font-weight: 700; letter-spacing: .06em; margin-top: 18px}
.cards {display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px}
.card {padding: 18px 20px; position: relative}
.card .name {font-size: 12px; font-weight: 600; letter-spacing: .04em; text-transform: uppercase; opacity: .72}
.card .number {font-size: 31px; font-weight: 800; line-height: 1.35; letter-spacing: -.01em}
.card .number small {font-size: 15px; font-weight: 600; margin-left: 5px; opacity: .65}
.card .note {font-size: 13px; line-height: 1.4; opacity: .72}
.card:has(.ring) .note {padding-right: 66px}
.card .line {height: 44px; margin-top: 10px; background-size: 100% 100%}
.card .ring {position: absolute; right: 18px; top: 36px; width: 56px; height: 56px; background-size: 100% 100%}
.strip-row {display: grid; grid-template-columns: 104px 1fr 104px; gap: 12px; align-items: center; margin-top: 7px; font-size: 13px}
.strip-cells {display: grid; grid-auto-flow: column; grid-auto-columns: 1fr; gap: 4px}
.strip-cells div {height: 30px; border-radius: 6px}
.strip-cells div.top {outline: 2px solid currentColor; outline-offset: 1px}
.strip-cells span {font-size: 11px; text-align: center; opacity: .65}
.strip-kind {font-size: 14px; font-weight: 700; margin-top: 16px}
@media (max-width: 700px) {.strip-row {grid-template-columns: 62px 1fr; gap: 8px} .strip-row .peak {display: none}}
</style>
""".replace("ACCENT", ACCENT)


def apply():
    st.html(CSS)


def chips(values):
    """The filters in use: {"Dates": "25 Aug – 31 Aug", ...}"""
    st.html('<div class="chips">' + "".join(f'<span class="chip">{html.escape(name)}<b>{html.escape(value)}</b></span>'
                                            for name, value in values.items()) + "</div>")


def pill(text):
    """A small label above a heading."""
    st.html(f'<span class="pill">{html.escape(text.upper())}</span>')


# ------------------------------------------------------------------
# Number cards
# ------------------------------------------------------------------
def drawing(name, svg):
    """st.html removes <svg>, so the drawing goes in as a background picture."""
    code = base64.b64encode(svg.encode()).decode()
    return f'<div class="{name}" style="background-image:url(data:image/svg+xml;base64,{code})"></div>'


def line(values, colour, from_zero=False):
    """A small line without numbers, to show the shape."""
    values = list(values)
    low, high = 0 if from_zero else min(values), max(values)
    points = [(240 * index / (len(values) - 1), 40 - 34 * (value - low) / ((high - low) or 1)) for index, value in enumerate(values)]
    path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return drawing("line", '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 44" preserveAspectRatio="none">'
                           f'<polygon points="0,44 {path} 240,44" fill="{colour}" opacity="0.2"/>'
                           f'<polyline points="{path}" fill="none" stroke="{colour}" stroke-width="2" stroke-linejoin="round"/></svg>')


def ring(share, colour):
    """A circle that is filled from 0 to 1."""
    around = 2 * 3.14159 * 24
    filled = around * min(max(share, 0), 1)
    return drawing("ring", '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 60 60">'
                           '<circle cx="30" cy="30" r="24" fill="none" stroke="#808080" stroke-opacity="0.3" stroke-width="7"/>'
                           f'<circle cx="30" cy="30" r="24" fill="none" stroke="{colour}" stroke-width="7" stroke-linecap="round" '
                           f'stroke-dasharray="{filled:.1f} {around:.1f}" transform="rotate(-90 30 30)"/></svg>')


def cards(items):
    """Cards next to each other: [(name, number, small text after the number, note, drawing), ...]"""
    st.html('<div class="cards">' + "".join(
        f'<div class="card"><div class="name">{html.escape(name)}</div><div class="number">{html.escape(number)}'
        f'<small>{html.escape(after)}</small></div><div class="note">{html.escape(note)}</div>{picture}</div>'
        for name, number, after, note, picture in items) + "</div>")


# ------------------------------------------------------------------
# The day strip: one row of hours, stronger colour = busier
# ------------------------------------------------------------------
def strip_row(who, hours, values, colour, words):
    low, high = min(values), max(values)
    top = values.index(high)
    red, green, blue = (int(colour[place:place + 2], 16) for place in (1, 3, 5))
    cells = "".join(f'<div class="{"top" if index == top else ""}" title="{hour:02d}:00–{hour + 1:02d}:00: {value:.1f}% {words}" '
                    f'style="background:rgba({red},{green},{blue},{0.1 + 0.9 * (value - low) / ((high - low) or 1):.2f})"></div>'
                    for index, (hour, value) in enumerate(zip(hours, values)))
    return (f'<div class="strip-row"><div>{who}</div><div class="strip-cells">{cells}</div>'
            f'<div class="peak">busiest <b>{hours[top]:02d}:00</b></div></div>')


def strip_hours(hours):
    return ('<div class="strip-row"><div></div><div class="strip-cells">' + "".join(f"<span>{hour:02d}</span>" for hour in hours)
            + '</div><div class="peak"></div></div>')


def day_strip(title, note, groups):
    """groups: [(name, hours, [(who, values, colour, words), ...]), ...]"""
    body = "".join(f'<div class="strip-kind">{html.escape(name)}</div>'
                   + "".join(strip_row(who, hours, values, colour, words) for who, values, colour, words in rows) + strip_hours(hours)
                   for name, hours, rows in groups)
    st.html(f'<div class="card"><div style="font-size:16px;font-weight:700">{html.escape(title)}</div>'
            f'<div class="note" style="margin-top:2px">{html.escape(note)}</div>{body}</div>')
