"""Poster v2: same content, redesigned. 40 x 30 in landscape PowerPoint.

    uv run python poster/make_figures.py      # figures (incl. the v2_ chart variants)
    uv run python poster/make_poster_v2.py    # -> poster/Dillon_Pulse_poster_v2.pptx

Design: a dark header band (blurred thermal image of the gym under a dark overlay) with the title
centered and the team underneath; three white column cards on a light gray page, each opened by
an orange title block. Calibri throughout (standard Office font). Nothing within 0.75 in of an edge
except the header's background image, which may bleed (CEE print rules allow background to the edge).
"""
from __future__ import annotations

import json
import os
import textwrap
from pathlib import Path

import cv2
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
OUT = HERE / ("Dillon_Pulse_poster_v2_compact.pptx" if os.environ.get("COMPACT") == "1" else "Dillon_Pulse_poster_v2.pptx")

# ------------------------------------------------------------------ design tokens
ORANGE, INK, BODY_INK, MUTED = "E77500", "1A1D23", "2A2E36", "5E6572"
PAGE, CARD, HEADER = "E6E9EE", "FFFFFF", "14161A"
ON_DARK, ON_DARK_2 = "FFFFFF", "B9BFC9"
LEVEL = {"Quiet": "0AAC23", "Moderate": "FBB315", "Busy": "F18A59", "Packed": "DC3C3D"}
FONT, HEAD_FONT = "Arial", "Georgia"   # both ship with Windows/Office and macOS
W, H = 40.0, 30.0
M, GUT = 0.75, 0.7
BAND_H = 5.0
COL_TOP, COL_BOTTOM = BAND_H + 0.6, H - M
COLW = (W - 2 * M - 2 * GUT) / 3
COLX = [M + i * (COLW + GUT) for i in range(3)]
PAD = 0.5
INW = COLW - 2 * PAD
TITLE_H = 1.25
BODY, SMALL, SUB = 26, 20, 34

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
slide = prs.slides.add_slide(prs.slide_layouts[6])
FIGDATA = json.loads((FIG / "figure_data.json").read_text())


def rgb(h):
    return RGBColor.from_string(h)


# ------------------------------------------------------------------ helpers
def runs_of(text):
    out, bold = [], False
    for part in text.split("**"):
        if part:
            out.append((part, bold))
        bold = not bold
    return out


def est_lines(text, width_in, size):
    chars = max(8, int(width_in / (size * 0.50 / 72)))
    return sum(max(1, len(textwrap.wrap(seg, chars))) for seg in text.replace("**", "").split("\n"))


def textbox(x, y, w, paras, size=BODY, color=BODY_INK, bullets=False, align=PP_ALIGN.LEFT, after=8,
            line=1.05, bold=False, font=None):
    indent = 0.4 if bullets else 0.0
    est = sum(est_lines(p, w - indent, size) for p in paras) * size * 1.2 * line / 72 \
        + (len(paras) - 1) * after / 72
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(est + 0.1))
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
            f.name, f.size, f.bold, f.color.rgb = font or FONT, Pt(size), b or bold, rgb(color)
        if bullets:
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(Emu(Inches(indent))))
            pPr.set("indent", str(-Emu(Inches(indent))))
            clr = pPr.makeelement(qn("a:buClr"), {})
            clr.append(pPr.makeelement(qn("a:srgbClr"), {"val": ORANGE}))
            pPr.append(clr)
            pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"}))
            pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "■"}))
    return y + est


def sub(x, y, text):
    return textbox(x, y, INW, [text], size=SUB, color=INK, bold=True, after=0, font=HEAD_FONT) + 0.12


COMPACT = os.environ.get("COMPACT") == "1"   # JPEG images for a small file (e.g. Google Slides upload)


def compact(path: Path) -> Path:
    if not COMPACT or path.name.startswith("qr_"):
        return path
    out = FIG / "compact" / (path.stem + ".jpg")
    out.parent.mkdir(exist_ok=True)
    img = cv2.imread(str(path))
    max_w = int(os.environ.get("COMPACT_W", "1600"))
    if img.shape[1] > max_w:
        img = cv2.resize(img, (max_w, int(max_w * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, int(os.environ.get("COMPACT_Q", "72"))])
    return out


def picture(path, x, y, w, alt):
    pic = slide.shapes.add_picture(str(compact(path)), Inches(x), Inches(y), width=Inches(w))
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    return y + pic.height / 914400


def shape(kind, x, y, w, h, fill, radius=None):
    s = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    if radius is not None:
        s.adjustments[0] = radius
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    s.line.fill.background()
    s.shadow.inherit = False
    style = s._element.find(qn("p:style"))      # drop the theme style (adds subtle effects in some viewers)
    if style is not None:
        s._element.remove(style)
    return s


def label_in(s, text, size, color, bold=True, align=PP_ALIGN.CENTER):
    tf = s.text_frame
    tf.margin_left = tf.margin_right = Inches(0.3)
    tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = FONT, Pt(size), bold, rgb(color)


def chip(x, y, w, h, level):
    s = shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h, LEVEL[level], radius=0.5)
    label_in(s, level, 22, INK)


def stat_pair(x, y, items):
    """Two big-number callouts side by side; returns bottom y."""
    half = (INW - 0.5) / 2
    bottoms = []
    for i, (big, text) in enumerate(items):
        sx = x + i * (half + 0.5)
        textbox(sx, y, half, [big], size=66, color=ORANGE, bold=True, after=0, line=1.0, font=HEAD_FONT)
        bottoms.append(textbox(sx, y + 1.05, half, [text], size=SMALL, color=MUTED, after=0))
    return max(bottoms)


def top_rounded_block(x, y, w, h, r, fill):
    """One freeform shape: rectangle with rounded top corners (no seams in any viewer)."""
    E = lambda v: int(Inches(v))                                    # noqa: E731
    pts = [(x, y + h), (x, y + r)]
    pts += [(x + r - r * np.cos(t), y + r - r * np.sin(t)) for t in np.linspace(0, np.pi / 2, 12)[1:]]
    pts += [(x + w - r, y)]
    pts += [(x + w - r + r * np.sin(t), y + r - r * np.cos(t)) for t in np.linspace(0, np.pi / 2, 12)[1:]]
    pts += [(x + w, y + h)]
    fb = slide.shapes.build_freeform(E(pts[0][0]), E(pts[0][1]), scale=1.0)
    fb.add_line_segments([(E(px), E(py)) for px, py in pts[1:]], close=True)
    s = fb.convert_to_shape()
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    s.line.fill.background()
    s.shadow.inherit = False
    style = s._element.find(qn("p:style"))
    if style is not None:
        s._element.remove(style)
    return s


def column(i, title):
    x = COLX[i]
    shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, COL_TOP, COLW, COL_BOTTOM - COL_TOP, CARD, radius=0.025)
    # orange title block: rounded top corners (rounded rect + a rectangle squaring off the bottom)
    top_rounded_block(x, COL_TOP, COLW, TITLE_H, 0.31, ORANGE)
    textbox(x, COL_TOP + 0.28, COLW, [title], size=46, color=ON_DARK, bold=True, align=PP_ALIGN.CENTER,
            after=0, line=1.0, font=HEAD_FONT)
    return x + PAD, COL_TOP + TITLE_H + 0.45


def check(col, y):
    if y > COL_BOTTOM - 0.3:
        print(f"WARNING: column {col} content ends at {y:.2f} in, past the card bottom {COL_BOTTOM - 0.3:.2f} in")
    else:
        print(f"column {col}: {COL_BOTTOM - 0.3 - y:.2f} in to spare")


# ------------------------------------------------------------------ page + header band
bg = slide.background.fill
bg.solid()
bg.fore_color.rgb = rgb(PAGE)

banner = FIG / "v2_header_band.png"
src = cv2.imread(str(FIG / "thermal_raw.png"))
px_w, px_h = 6000, int(6000 * BAND_H / W)
big = cv2.resize(src, (px_w, int(px_w * src.shape[0] / src.shape[1])), interpolation=cv2.INTER_CUBIC)
top = int(big.shape[0] * 0.22)
strip = cv2.GaussianBlur(big[top:top + px_h], (0, 0), 18)
dark = np.full_like(strip, (0x1A, 0x16, 0x14))           # HEADER colour in BGR
band = cv2.addWeighted(strip, 0.30, dark, 0.70, 0)
cv2.imwrite(str(banner), band)
if os.environ.get("COMPACT") == "1":
    banner = FIG / "compact" / "v2_header_band.jpg"
    banner.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(banner), cv2.resize(band, (2400, int(2400 * band.shape[0] / band.shape[1]))),
                [cv2.IMWRITE_JPEG_QUALITY, 75])
pic = slide.shapes.add_picture(str(banner), 0, 0, width=Inches(W), height=Inches(BAND_H))
pic._element.nvPicPr.cNvPr.set("descr", "Header background: a blurred, darkened thermal image of the gym.")

textbox(0, 0.45, W, ["Dillon Pulse"], size=110, color=ORANGE, bold=True, align=PP_ALIGN.CENTER, after=0, line=1.0,
        font=HEAD_FONT)
textbox(0, 2.05, W, ["Counting gym crowds with heat, not cameras"], size=54, color=ON_DARK, bold=True,
        align=PP_ALIGN.CENTER, after=0, line=1.0, font=HEAD_FONT)
textbox(0, 3.05, W, ["Alex Clarke   ·   Remzi Abaci   ·   Vedant Badoni"], size=36, color=ON_DARK,
        align=PP_ALIGN.CENTER, after=0, line=1.0)
textbox(0, 3.75, W, ["CEE 420 Urban AI   ·   Prof. Jürgen Hackl   ·   Princeton University   ·   Fall 2026"],
        size=26, color=ON_DARK_2, align=PP_ALIGN.CENTER, after=0, line=1.0)

# ------------------------------------------------------------------ column 1: background
x, y = column(0, "Background")
y = sub(x, y, "The problem")
y = textbox(x, y, INW, ["You can't tell how crowded a gym, pool or study space is before you walk over. "
                        "Crowds keep away people who are short on time or uneasy in a crowd, and managers "
                        "have no hour-by-hour data for staffing."]) + 0.35
y = sub(x, y, "Why it matters to Princeton")
y = textbox(x, y, INW, [
    "**Dillon is the test site.** The same kit could show residents how busy the Community Park Pool, the "
    "public library or a recreation program is.",
    "**Data for the town.** Hourly use helps set staffing and opening hours.",
    "**Private by design.** Sensors see heat, not faces. Only a count leaves the device.",
], bullets=True) + 0.35
y = sub(x, y, "What we collected")
y = textbox(x, y, INW, [
    "Thermal video of six areas of Dillon Gym on Tue, Dec 1, 2026 at 9 PM (1,393 frames), plus headcounts",
    "Campus Rec swipe patterns (Daily Princetonian) and the academic calendar",
], bullets=True) + 0.35
y = sub(x, y, "How it works")
aw = 0.42
iw = (INW - 2 * aw) / 3
ih = iw * 978 / 1608
steps = [("thermal_raw.png", "1. Thermal frame"), ("thermal_shapes.png", "2. Warm shapes"),
         ("thermal_counted.png", "3. People per shape")]
for j, (img, name) in enumerate(steps):
    sx = x + j * (iw + aw)
    picture(FIG / img, sx, y, iw, f"Pipeline step: {name}")
    textbox(sx, y + ih + 0.12, iw, [name], size=22, color=INK, bold=True, after=0)
    if j < 2:
        a = shape(MSO_SHAPE.RIGHT_ARROW, sx + iw + 0.07, y + ih / 2 - 0.18, aw - 0.14, 0.36, "C3C8D0")
y = y + ih + 0.65
y = textbox(x, y, INW, ["Then counts over time train a forecaster that predicts how busy each area will be."],
            size=SMALL, color=MUTED) + 0.35
y = sub(x, y, "What the app would show: Thursday, 5 PM")
rows = [("Bikes", "Moderate"), ("Squat racks", "Packed"), ("Rowers", "Busy"), ("Dumbbells", "Packed"),
        ("Turf", "Busy"), ("Pavilion", "Busy")]
cw = (INW - 0.5) / 2
for j, (name, lvl) in enumerate(rows):
    cx, cy = x + (j % 2) * (cw + 0.5), y + (j // 2) * 0.72
    textbox(cx, cy + 0.07, cw - 2.2, [name], size=25, color=INK, after=0)
    chip(cx + cw - 2.15, cy, 2.15, 0.56, lvl)
y += 3 * 0.72 + 0.1
y = textbox(x, y, INW, ["Quietest that day: 7 AM and around noon."], size=SMALL, color=MUTED)
check(1, y)
col1_end = y

qr = 1.9
qy = COL_BOTTOM - PAD - qr
tile = shape(MSO_SHAPE.ROUNDED_RECTANGLE, COLX[0] + PAD - 0.1, qy - 0.1, qr + 0.2, qr + 0.2, "FFFFFF", radius=0.08)
picture(FIG / "qr_repo.png", COLX[0] + PAD, qy, qr, "QR code linking to github.com/divenire05/cee420-final")
textbox(COLX[0] + PAD + qr + 0.4, qy + 0.25, INW - qr - 0.4, ["**Code, data and models**", "github.com/divenire05/cee420-final"],
        size=24, color=INK, after=2)
textbox(COLX[0] + PAD + qr + 0.4, qy + 1.15, INW - qr - 0.4,
        ["Sources: Daily Princetonian, Dillon Gym peak hours (Apr 2023); 2026-27 calendar (Sep 2025)."],
        size=16, color=MUTED, after=0)
if col1_end > qy - 0.25:
    print(f"WARNING: column 1 text ends at {col1_end:.2f} in, overlapping the QR block at {qy:.2f} in")


# ------------------------------------------------------------------ column 2: the models
x, y = column(1, "Our Models")
y = sub(x, y, "Model 1: people counter")
y = textbox(x, y, INW, ["We labeled 591 warm shapes in 47 frames. An XGBoost model learns how many people each "
                        "shape holds: 0 for a screen or light, 1 for a person, 2 or more for a group."]) + 0.25
y = picture(FIG / "thermal_counted.png", x, y, INW,
            "Thermal image of the dumbbell area with boxes around warm shapes, each tagged with the number of people the model assigns to it.")
th = FIGDATA["thermal"]
y = textbox(x, y + 0.12, INW, [f"Counted by a model that never saw this room: {th['model_count']} people (hand count "
                               f"{th['hand_count']}). Tags show people per shape; small shapes add the rest."],
            size=SMALL, color=MUTED) + 0.3
y = stat_pair(x, y, [("1.2", "people off per frame in rooms it never saw (1.9 without learning)"),
                     ("81%", "right on busy vs not busy (47% without learning)")]) + 0.45
y = sub(x, y, "Model 2: busyness forecast")
y = textbox(x, y, INW, ["Input: area, time, day, academic calendar and weather. Trained on a simulated year of "
                        "gym use built from Campus Rec swipe patterns and the calendar, scaled to our 9 PM "
                        "headcounts."]) + 0.2
y = picture(FIG / "v2_chart_forecast_day.png", x, y, INW,
            "Line chart of forecast percent of capacity through Thursday Dec 3 for dumbbells, pavilion machines and bikes, peaking around 5:30 PM.")
y = textbox(x, y + 0.08, INW, ["Forecast for Thursday, Dec 3: free weights packed around 5:30 PM, quiet at 7 AM "
                               "and noon."], size=SMALL, color=MUTED)
check(2, y)

# ------------------------------------------------------------------ column 3: results + takeaways
x, y = column(2, "Results & Takeaways")
y = sub(x, y, "How accurate is the counter?")
y = picture(FIG / "v2_chart_counter_error.png", x, y, INW,
            "Bar chart of average error per frame: counting warm shapes 1.87, warm area 2.15, XGBoost on the whole frame 1.44, XGBoost per shape 1.21.") + 0.3
y = sub(x, y, "Does the forecast handle breaks?")
y = picture(FIG / "v2_chart_thanksgiving.png", x, y, INW,
            "Line chart around Thanksgiving: the weekly average stays high during the recess while our forecast drops with the actual counts.")
y = textbox(x, y + 0.08, INW, ["On a semester it never saw, the forecast is off by 1.8 people per area per half "
                               "hour (2.3 for a weekly average), and by 1.0 over Thanksgiving (2.2)."],
            size=SMALL, color=MUTED) + 0.35
y = sub(x, y, "What we learned")
y = textbox(x, y, INW, [
    "**Judge each warm shape, not the whole room.** A whole-room model was right only 36% of the time in new rooms.",
    "**Sensor placement matters most.** In the Wellness Pavilion, far-away people were tiny specks and ceiling "
    "lights were hotter than anyone.",
    "**Calendars matter.** The forecast beats a weekly average most around breaks.",
], bullets=True) + 0.3
y = sub(x, y, "Limitations and next steps")
y = textbox(x, y, INW, [
    "One evening of real data; the forecaster learned from simulated data, so it shows the method, not Dillon's "
    "real accuracy.",
    "Next: ceiling sensors for two weeks, retrain on real counts, then pilot at a town facility.",
], bullets=True)
check(3, y)

prs.save(OUT)
print("saved", OUT)
