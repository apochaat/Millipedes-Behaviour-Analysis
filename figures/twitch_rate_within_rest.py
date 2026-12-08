"""Figure: twitch rate according to the time since the start of the rest bout (bottom view).
  A) twitches per minute, minute by minute from the start of each rest bout (bouts >= 5 min)
  B) median rate according to the duration of the rest bout
Only twitches during rest bouts (>= 60 s without movement): in short pauses, other movements risk being
counted as twitches by mistake.
Only the videos through step 1b (mites.parquet) with step 2 run again afterwards.
Rest bouts cut by the start or the end of the video: excluded (their real start is unknown).
Outputs in results/D_report/slides/.

    python figures/twitch_rate_within_rest.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

RES = C.LEGS_PIPELINE / "results"
OUT = C.RESULTS / "D_report" / "slides"
PREFIXES = {pre: a for s in C.SOURCES if s["view"] == "bottom" for pre, a in s["prefixes"].items()}
COLOURS = {"animal_1": "#1b6ca8", "animal_2": "#e67e22", "animal_4": "#27ae60"}
MIN_REST_S = 300      # rest bouts of at least 5 min for panel A
MAX_MINUTES = 30      # panel A up to 30 min
N_MIN = 5             # point shown only if at least 5 rest bouts contribute

OUT.mkdir(parents=True, exist_ok=True)
bouts, rows, videos = [], [], []
for d in sorted(RES.glob("*_bottom")):
    mi, rb = d / "mites.parquet", d / "rest_bouts.csv"
    pre = d.name.split("_")[0]
    if pre not in PREFIXES or not mi.exists() or rb.stat().st_mtime < mi.stat().st_mtime:
        continue
    a = PREFIXES[pre]
    videos.append(d.name)
    b = pd.read_csv(rb)
    e = pd.read_csv(d / "events.csv")
    t_tw = e.loc[e.type == "twitch", "start_s"].values
    video_end = b.start_s.add(b.duration_s).max()
    b = b[(b.start_s > 1) & (b.start_s + b.duration_s < video_end - 1)].copy()   # complete rest bouts only
    b["animal"] = a
    bouts.append(b)
    for _, r in b[b.duration_s >= MIN_REST_S].iterrows():
        t = t_tw[(t_tw >= r.start_s) & (t_tw < r.start_s + r.duration_s)] - r.start_s
        n = int(r.duration_s // 60)                                   # complete minutes of the bout
        c = np.bincount((t // 60).astype(int), minlength=n + 1)[:n]
        rows += [(a, m, x) for m, x in enumerate(c)]
B = pd.concat(bouts)
L = pd.DataFrame(rows, columns=["animal", "minute", "twitches"])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1.4, 1]))
tabA = []
for a, g in L.groupby("animal"):
    s = g[g.minute < MAX_MINUTES].groupby("minute").twitches.agg(["mean", "sem", "size"])
    s = s[s["size"] >= N_MIN]
    if s.empty:      # too few long rest bouts (animal_2): no curve
        continue
    nb = int((B[B.animal == a].duration_s >= MIN_REST_S).sum())
    ax1.plot(s.index + 0.5, s["mean"], "-o", ms=3, color=COLOURS[a], label=f"{a} ({nb} rest bouts)")
    ax1.fill_between(s.index + 0.5, s["mean"] - s["sem"], s["mean"] + s["sem"], color=COLOURS[a], alpha=0.2, lw=0)
    tabA.append(s.assign(animal=a).reset_index())
ax1.set_xlabel("time since start of rest bout (min)")
ax1.set_ylabel("twitches per minute (mean ± SEM)")
ax1.set_title(f"A  Twitch rate within rest bouts (bouts ≥ {MIN_REST_S // 60} min)", loc="left", fontsize=10)
ax1.set_xlim(0, MAX_MINUTES); ax1.set_ylim(bottom=0)
ax1.legend(frameon=False, fontsize=8)

cats = [60, 180, 600, 1800, 1e9]   # under 1 min: almost no rest bout
names = ["1–3", "3–10", "10–30", ">30"]
B["length"] = pd.cut(B.duration_s, cats, labels=names)
tabB = B.groupby(["animal", "length"]).twitches_per_min.agg(["median", "size"]).reset_index()
x = np.arange(len(names))
for a, g in tabB.groupby("animal"):
    g = g[g["size"] >= N_MIN]
    xi = [names.index(c) for c in g.length]
    ax2.plot(xi, g["median"], "-o", color=COLOURS[a], label=a)
    for xx, yy, nn in zip(xi, g["median"], g["size"]):
        dy = {"animal_1": -11, "animal_2": 6, "animal_4": -11}.get(a, 5) if xx == 1 else 5
        ax2.annotate(f"n={nn}", (xx, yy), textcoords="offset points", xytext=(6, dy), fontsize=7, color=COLOURS[a])
ax2.set_xticks(x); ax2.set_xticklabels(names)
ax2.set_xlabel("rest bout duration (min)")
ax2.set_ylabel("twitches per minute (median)")
ax2.set_title("B  Twitch rate by rest bout duration", loc="left", fontsize=10)
ax2.set_ylim(bottom=0)
for ax in (ax1, ax2):
    ax.spines[["top", "right"]].set_visible(False)
fig.text(0.01, -0.04, "Bottom view, mites removed (step 1b). Only twitches within rest bouts (≥ 1 min without movement). "
         "Rest bouts cut by the start or end of a video are excluded. "
         f"Points shown only when ≥ {N_MIN} bouts contribute.", fontsize=7.5, color="#555555")
fig.tight_layout()
fig.savefig(OUT / "twitch_rate_within_rest.png", dpi=200, bbox_inches="tight")
pd.concat(tabA).to_csv(OUT / "twitch_rate_within_rest.csv", index=False)
tabB.to_csv(OUT / "twitch_rate_by_bout_length.csv", index=False)
print("videos:", *videos, sep="\n  ")
print(tabB.pivot(index="animal", columns="length", values="median").round(1))
