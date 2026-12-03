"""Build the sample 40 x 30 in landscape poster (PowerPoint) from poster/figures/.

    uv run python poster/make_figures.py     # first, makes the PNGs
    uv run python poster/make_poster.py      # -> poster/Dillon_Pulse_poster_sample.pptx

Print rules followed (CEE Dept): 30 x 40 in, standard Office font (Arial), nothing within
0.25 in of an edge (we keep 0.75 in), no template. Everything is a normal text box, shape or
picture, so the team can edit it directly in PowerPoint.
"""
from __future__ import annotations

import json
import math
import textwrap
from pathlib import Path

import segno
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
OUT = HERE / "Dillon_Pulse_poster_sample.pptx"
REPO_URL = "https://github.com/divenire05/cee420-final"

ORANGE, INK, INK2, TINT = "E77500", "191919", "555555", "F4F4F4"
LEVEL = {"Quiet": ("0AAC23", "FFFFFF"), "Moderate": ("FBB315", "191919"),
         "Busy": ("F18A59", "191919"), "Packed": ("DC3C3D", "FFFFFF")}
FONT = "Arial"
W, H = 40.0, 30.0
M = 0.75                       # outer margin (print rule: >= 0.25 in)
GUT = 0.6
COLW = (W - 2 * M - 3 * GUT) / 4
COLX = [M + i * (COLW + GUT) for i in range(4)]
TOP = 4.9                      # first content row
BODY, SMALL, HEAD = 28, 22, 44

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
slide = prs.slides.add_slide(prs.slide_layouts[6])
FIGDATA = json.loads((FIG / "figure_data.json").read_text())


def rgb(h):
    return RGBColor.from_string(h)


# ------------------------------------------------------------------ text helpers
def runs_of(text: str):
    """'**bold** plain' -> [(text, bold)]"""
    out, bold = [], False
    for i, part in enumerate(text.split("**")):
        if part:
            out.append((part, bold))
        bold = not bold
    return out


def est_lines(text: str, width_in: float, size: int) -> int:
    chars = max(8, int(width_in / (size * 0.48 / 72)))
    return sum(max(1, len(textwrap.wrap(seg, chars))) for seg in text.replace("**", "").split("\n"))


def textbox(x, y, w, paras, size=BODY, color=INK, bullets=False, align=PP_ALIGN.LEFT, after=10,
            line=1.08, bold=False, h=None):
    """Add a text box; returns its estimated bottom y (inches)."""
    indent = 0.42 if bullets else 0.0
    est = sum(est_lines(p, w - indent, size) for p in paras) * size * 1.2 * line / 72 \
        + (len(paras) - 1) * after / 72
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h or est + 0.1))
    tf = box.text_frame
    tf.word_wrap, tf.auto_size = True, MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, ptxt in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment, p.line_spacing, p.space_after = align, line, Pt(after)
        for t, b in runs_of(ptxt):
            r = p.add_run()
            r.text = t
            f = r.font
            f.name, f.size, f.bold, f.color.rgb = FONT, Pt(size), b or bold, rgb(color)
        if bullets:
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(Emu(Inches(indent))))
            pPr.set("indent", str(-Emu(Inches(indent))))
            pPr.append(pPr.makeelement(qn("a:buClr"), {}))
            pPr[-1].append(pPr.makeelement(qn("a:srgbClr"), {"val": ORANGE}))
            pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": FONT}))
            pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))
    return y + est


def header(x, y, text, w=COLW):
    return textbox(x, y, w, [text], size=HEAD, color=ORANGE, bold=True, after=0) + 0.22


def picture(path, x, y, w, alt):
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w))
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    return y + pic.height / 914400


def rounded(x, y, w, h, fill, radius=0.08):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = radius
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    s.line.fill.background()
    s.shadow.inherit = False
    return s


def chip(x, y, w, h, level):
    fill, ink = LEVEL[level]
    s = rounded(x, y, w, h, fill, radius=0.5)
    tf = s.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = level
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = FONT, Pt(24), True, rgb(ink)


def stat(x, y, w, big, label):
    textbox(x, y, w, [big], size=72, color=ORANGE, bold=True, after=0, line=1.0)
    return textbox(x, y + 1.15, w, [label], size=SMALL, color=INK2, after=0)


# ------------------------------------------------------------------ title block
textbox(M, 0.7, 24, ["Dillon Pulse"], size=120, color=ORANGE, bold=True, after=0, line=1.0)
textbox(M, 2.45, 24, ["Counting gym crowds with heat, not cameras"], size=60, bold=True, after=0, line=1.0)
textbox(M, 3.55, 26, ["A small AI model counts people in thermal images and forecasts how busy each area of "
                      "Dillon Gym will be, without recording anyone's face."], size=30, color=INK2, after=0)
textbox(W - M - 12, 0.95, 12, ["Alex Clarke, Remzi Abaci, Vedant Badoni"], size=38, bold=True,
        align=PP_ALIGN.RIGHT, after=0)
textbox(W - M - 12, 1.75, 12, ["CEE 420 Urban AI, Prof. Jürgen Hackl", "Princeton University, Fall 2026"],
        size=28, color=INK2, align=PP_ALIGN.RIGHT, after=4)

# ------------------------------------------------------------------ column 1: context
x, y = COLX[0], TOP
y = header(x, y, "The problem")
y = textbox(x, y, COLW, ["You can't tell how crowded a gym, pool or study space is before you walk over. "
                         "Crowds keep away people who are short on time or uneasy in a crowd, and managers "
                         "have no hour-by-hour data for staffing."]) + 0.45
y = header(x, y, "Why it matters to Princeton")
y = textbox(x, y, COLW, [
    "**Dillon is the test site.** The same kit could show residents how busy the Community Park Pool, the "
    "public library or a recreation program is.",
    "**Data for the town.** Hourly use helps set staffing and opening hours.",
    "**Private by design.** Sensors see heat, not faces. Only a count leaves the device.",
], bullets=True) + 0.45
y = header(x, y, "What we collected")
y = textbox(x, y, COLW, [
    "Six areas of Dillon Gym, filmed with a thermal camera on Tuesday, Dec 1, 2026 at 9 PM (1,393 frames)",
    "Headcounts in each area at the same time",
    "Campus Rec swipe patterns (Daily Princetonian) and the academic calendar",
], bullets=True) + 0.35
y = picture(FIG / "thermal_raw.png", x, y, COLW,
            "Thermal image of the dumbbell area: people appear as warm yellow and orange shapes on a cool purple background.")
y = textbox(x, y + 0.15, COLW, ["What the sensor sees in the dumbbell area: warm shapes, no faces."],
            size=SMALL, color=INK2)

# ------------------------------------------------------------------ columns 2-3: pipeline
x0, span = COLX[1], 2 * COLW + GUT
y = header(x0, TOP, "How it works", w=span)
step_w, arrow_w = (span - 3 * 0.55) / 4, 0.55
img_h = step_w * 978 / 1608
steps = [("thermal_raw.png", "Thermal frame", "Heat only, no faces"),
         ("thermal_shapes.png", "Find warm shapes", "Regions warmer than their surroundings"),
         ("thermal_counted.png", "Count per shape", "XGBoost on 19 shape and heat numbers"),
         (None, "Forecast busyness", "Counts over time train the forecaster")]
for i, (img, title, sub) in enumerate(steps):
    sx = x0 + i * (step_w + arrow_w)
    if img:
        picture(FIG / img, sx, y, step_w, f"Pipeline step {i + 1}: {title}")
    else:
        card = rounded(sx, y, step_w, img_h, TINT, radius=0.06)
        rows = [("Squat racks", "Packed"), ("Pavilion", "Busy"), ("Bikes", "Moderate")]
        textbox(sx + 0.25, y + 0.18, step_w - 0.5, ["Thursday 5 PM"], size=22, bold=True, after=0)
        for j, (name, lvl) in enumerate(rows):
            ry = y + 0.78 + j * 0.62
            textbox(sx + 0.25, ry + 0.06, 2.0, [name], size=20, after=0)
            chip(sx + step_w - 1.95, ry, 1.7, 0.48, lvl)
    textbox(sx, y + img_h + 0.2, step_w, [f"{i + 1}. {title}"], size=26, bold=True, after=0)
    textbox(sx, y + img_h + 0.72, step_w, [sub], size=SMALL, color=INK2, after=0)
    if i < 3:
        a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(sx + step_w + 0.1), Inches(y + img_h / 2 - 0.22),
                                   Inches(arrow_w - 0.2), Inches(0.44))
        a.fill.solid()
        a.fill.fore_color.rgb = rgb("BDBDBD")
        a.line.fill.background()
        a.shadow.inherit = False
row2 = y + img_h + 1.75

# ------------------------------------------------------------------ column 2: model 1
x, y = COLX[1], row2
y = header(x, y, "Model 1: people counter")
y = textbox(x, y, COLW, ["We labeled 591 warm shapes in 47 frames. XGBoost learns how many people each shape "
                         "holds: 0 for a screen or light, 1 for a person, 2 or more for a group."]) + 0.3
y = picture(FIG / "thermal_counted.png", x, y, COLW,
            "The dumbbell-area thermal image with boxes around warm shapes, each tagged with the number of people the model assigns to it.")
th = FIGDATA["thermal"]
y = textbox(x, y + 0.15, COLW, [f"Counted by a model that never saw this room: {th['model_count']} people "
                                f"(hand count {th['hand_count']}). Tags show people per shape; small shapes "
                                f"add the rest."], size=SMALL, color=INK2) + 0.35
half = (COLW - 0.4) / 2
b1 = stat(x, y, half, "1.2", "people off per frame in rooms it never saw (1.9 without learning)")
b2 = stat(x + half + 0.4, y, half, "81%", "right on busy vs not busy (47% without learning)")
y = max(b1, b2) + 0.35
y = picture(FIG / "chart_counter_error.png", x, y, COLW,
            "Bar chart of average error per frame: counting warm shapes 1.87, warm area 2.15, XGBoost on the whole frame 1.44, XGBoost per shape 1.21.")

# ------------------------------------------------------------------ column 3: model 2
x, y = COLX[2], row2
y = header(x, y, "Model 2: busyness forecast")
y = textbox(x, y, COLW, ["Input: area, time, day, academic calendar and weather. Trained on a simulated year "
                         "of gym use built from Campus Rec swipe patterns and the calendar, scaled to our "
                         "9 PM headcounts."]) + 0.25
y = picture(FIG / "chart_forecast_day.png", x, y, COLW,
            "Line chart of forecast percent of capacity through Thursday Dec 3 for dumbbells, pavilion machines and bikes, peaking around 5:30 PM.")
y = textbox(x, y + 0.1, COLW, ["Forecast for Thursday, Dec 3: quietest at 7 AM and noon; free weights "
                               "packed around 5:30 PM."], size=SMALL, color=INK2) + 0.3
y = picture(FIG / "chart_thanksgiving.png", x, y, COLW,
            "Line chart around Thanksgiving: the weekly average stays high during the recess while our forecast drops with the actual counts.")
y = textbox(x, y + 0.1, COLW, ["Tested on a semester it never saw: a weekly average misses the Thanksgiving "
                               "drop; the forecast follows it."], size=SMALL, color=INK2) + 0.35
b1 = stat(x, y, half, "1.8", "people off per area per half hour (2.3 for a weekly average)")
b2 = stat(x + half + 0.4, y, half, "1.0", "over Thanksgiving (2.2 for a weekly average)")

# ------------------------------------------------------------------ column 4: app, findings, limits
x, y = COLX[3], TOP
y = header(x, y, "What the app would show")
card_h = 5.6
rounded(x, y, COLW, card_h, TINT, radius=0.05)
textbox(x + 0.4, y + 0.3, COLW - 0.8, ["Dillon, Thursday 5 PM"], size=30, bold=True, after=0)
rows = [("Bikes", "Moderate"), ("Rowers", "Busy"), ("Turf", "Busy"), ("Pavilion machines", "Busy"),
        ("Squat racks", "Packed"), ("Dumbbells", "Packed")]
for j, (name, lvl) in enumerate(rows):
    ry = y + 1.0 + j * 0.62
    textbox(x + 0.4, ry + 0.06, 5.5, [name], size=26, after=0)
    chip(x + COLW - 0.4 - 2.3, ry, 2.3, 0.54, lvl)
textbox(x + 0.4, y + card_h - 0.68, COLW - 0.8, ["Quietest today: 7 AM and noon"], size=24, color=INK2, after=0)
y += card_h + 0.5
y = header(x, y, "What we learned")
y = textbox(x, y, COLW, [
    "**Judge each warm shape, not the whole room.** A whole-room model was right only 36% of the time in new rooms.",
    "**Sensor placement matters most.** In the Wellness Pavilion, far-away people were tiny specks and ceiling "
    "lights were hotter than anyone.",
    "**Calendars matter.** The forecast beats a weekly average most around breaks.",
], bullets=True) + 0.4
y = header(x, y, "Limitations")
y = textbox(x, y, COLW, [
    "One evening of real data. The forecaster learned from simulated data, so it shows the method, not Dillon's "
    "real accuracy.",
    "Handheld side views; ceiling sensors will need new labels.",
    "Counts people in the sensor's view, not the whole room.",
], bullets=True) + 0.4
y = header(x, y, "Next steps")
y = textbox(x, y, COLW, ["Ceiling sensors for two weeks, then retrain",
                         "Pilot at a town facility such as a pool"], bullets=True) + 0.4

# QR + sources, pinned to the bottom of column 4
qr_path = FIG / "qr_repo.png"
segno.make(REPO_URL, error="m").save(str(qr_path), scale=20, border=1, dark="#191919")
qr = 2.3
qy = H - M - qr
picture(qr_path, x, qy, qr, f"QR code linking to {REPO_URL}")
textbox(x + qr + 0.35, qy + 0.05, COLW - qr - 0.35, ["Code, data and models", "github.com/divenire05/cee420-final"],
        size=24, after=2, bold=False)
textbox(x + qr + 0.35, qy + 1.05, COLW - qr - 0.35,
        ["Sources: Daily Princetonian, Dillon Gym peak hours (Apr 2023) and 2026-27 calendar (Sep 2025)."],
        size=16, color=INK2, after=0)
if y > qy - 0.2:
    print(f"WARNING: column 4 text ends at {y:.2f} in, overlapping the QR block at {qy:.2f} in")

prs.save(OUT)
print("saved", OUT)
