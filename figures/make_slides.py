"""Makes results/D_report/slides/twitch_slides.pptx (2 slides with speaker notes) from the figures of
results/D_report/slides/. Run after phases_vs_chance.py and twitch_rate_within_rest.py to update the numbers
(the numbers in the text are read from the .csv files).

    python figures/make_slides.py      (needs python-pptx)
"""
import sys
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

D = C.RESULTS / "D_report" / "slides"
OUT = D / "twitch_slides.pptx"
DARK, GREY, BLUE, PALE = RGBColor(0x14, 0x21, 0x3D), RGBColor(0x4A, 0x55, 0x68), RGBColor(0x1B, 0x6C, 0xA8), RGBColor(0xEE, 0xF1, 0xF5)

ph = pd.read_csv(D / "phases_vs_chance.csv")
ph["pct_still"] = 100 * ph.still_above_chance / ph.rest_bouts
ph["pct_rep"] = 100 * ph.repeat_above_chance / ph.bouts_tested_repeat
on = pd.read_csv(D / "twitch_rate_within_rest.csv")


def rate(a, m):
    return on[(on.animal == a) & (on.minute == m)]["mean"].iloc[0]


def span(s, f="{:.0f}"):
    return f"{f.format(s.min())}–{f.format(s.max())}"


def text(sl, x, y, w, h, lines):
    """lines = [(text, size, bold, colour), ...]; one line = one paragraph."""
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    for i, (t, size, bold, col) in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = p.add_run(); r.text = t
        r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), bold, col, "Arial"
        p.space_after = Pt(6)
    return tb


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
blank = prs.slide_layouts[6]
R = C.LEGS_PIPELINE / "results"
n_videos = {a: sum(1 for d in R.glob(f"{pre}_*_bottom") if (d / "mites.parquet").exists())
            for s in C.SOURCES if s["view"] == "bottom" for pre, a in s["prefixes"].items()}
footer = "Preliminary · bottom view, mites removed · " + ", ".join(f"{a}: {n} videos" for a, n in sorted(n_videos.items()))

# --- slide 1
s = prs.slides.add_slide(blank)
text(s, 0.6, 0.3, 12, 0.8, [("Twitches are clustered in time and in place", 30, True, DARK)])
blocks = [("STILL PERIODS VS CHANCE", "Some rest bouts hold longer twitch-free periods than chance",
           f"Longest silence above random placement in {span(ph.pct_still)} % of rest bouts (5 % expected by chance).",
           "still_periods_vs_chance.png"),
          ("SAME-PLACE SERIES VS CHANCE", "Successive twitches hit the same place more often than chance",
           f"Repeat rate {span(ph.repeat_rate, '{:.2f}')} vs {span(ph.repeat_rate_chance, '{:.2f}')} by chance; "
           f"above chance in {span(ph.pct_rep)} % of rest bouts.", "same_place_series_vs_chance.png")]
for i, (eyebrow, title, body, img) in enumerate(blocks):
    y = 1.1 + i * 3.0
    text(s, 0.6, y + 0.3, 4.3, 2.6, [(eyebrow, 12, True, BLUE), (title, 18, True, DARK), (body, 14, False, GREY)])
    s.shapes.add_picture(str(D / img), Inches(5.1), Inches(y), height=Inches(2.9))
text(s, 0.6, 7.0, 12, 0.4, [(footer, 11, False, GREY)])
r = ph.set_index("animal")
s.notes_slide.notes_text_frame.text = (
    "Two tests against chance, rest bout by rest bout.\n"
    "1) Silences: the same twitches are placed at random in the same rest bout (1000 draws). The longest observed "
    "silence is above chance in " + ", ".join(f"{r.pct_still[a]:.0f} % ({a}, {r.still_above_chance[a]}/{r.rest_bouts[a]})" for a in r.index)
    + " of the rest bouts, where 5 % would be expected.\n"
    "2) Same place: less than 60 px apart (a few segments), pairs less than 1 s apart excluded; the order of the "
    "twitches is shuffled 1000 times. Observed vs chance rate: " + ", ".join(f"{a} {r.repeat_rate[a]:.2f} vs {r.repeat_rate_chance[a]:.2f}" for a in r.index)
    + "; above chance in " + ", ".join(f"{r.pct_rep[a]:.0f} %" for a in r.index) + " of the rest bouts.\n"
    "Conclusion: twitches come in bursts, often at the same place on the body (same legs), separated by real "
    "periods of stillness.")

# --- slide 2
s = prs.slides.add_slide(blank)
text(s, 0.6, 0.3, 12, 0.8, [("Twitch rate is highest at rest onset, then declines", 30, True, DARK)])
s.shapes.add_picture(str(D / "twitch_rate_within_rest.png"), Inches(1.7), Inches(1.05), height=Inches(3.9))
cards = [(f"{rate('animal_1', 0):.0f} → {rate('animal_1', 10):.0f} /min",
          f"Twitch rate in the 1st minute of rest vs after 10 min (animal_1; animal_4: {rate('animal_4', 0):.0f} → {rate('animal_4', 10):.0f})"),
         ("25 %", "of twitch intervals are under 1 s: twitches come in bursts"),
         ("No day/night effect yet", "Only 1–1.5 days per animal under the bottom camera")]
for i, (big, small) in enumerate(cards):
    x = 0.6 + i * 4.1
    bg = s.shapes.add_shape(5, Inches(x), Inches(5.15), Inches(3.9), Inches(1.7))   # 5 = rounded rectangle
    bg.fill.solid(); bg.fill.fore_color.rgb = PALE; bg.line.fill.background()
    text(s, x + 0.15, 5.25, 3.6, 1.5, [(big, 22, True, BLUE), (small, 13, False, GREY)])
text(s, 0.6, 7.0, 12, 0.4, [("Preliminary · bottom view, mites removed · only twitches within rest bouts (≥ 1 min without movement)", 11, False, GREY)])
s.notes_slide.notes_text_frame.text = (
    "Only twitches during rest bouts (at least 1 min without movement) are counted: in short pauses, other movements "
    "risk being counted by mistake. The rate is highest just after the start of the rest bout, then levels off; long "
    "rest bouts have a lower rate. Rest bouts cut by the start or end of a video are excluded. "
    "Caution: part of the early excess may come from the animal settling down.\n"
    "Intervals between twitches: median 1.7–1.9 s, a quarter under 1 s, coefficient of variation 1.3–1.9 "
    "(> 1 = clustered).\nNo day/night difference, but it cannot be tested: 1 to 1.5 days per animal in bottom view. "
    "Activity (top view, 4 to 11 days): no common day/night effect, strong variability between individuals; only "
    "animal_2 has a clear rhythm (peak around 06:15–06:30, just before lights on).")

prs.save(OUT)
print("->", OUT)
