"""Figures "vs chance" of step 5 of the leg-twitch pipeline (step5_phases.py), made again for the slides:
  still_periods_vs_chance.png       longest complete silence of each rest bout, observed vs chance
  same_place_series_vs_chance.png   successive twitches at the same place on the body, observed vs chance
Only the videos through step 1b (mites.parquet) with step 2 run again afterwards, as in the report.
Same computation as step 5 (its functions are imported); animal_N names. Outputs in results/D_report/slides/.

    python figures/phases_vs_chance.py      (needs pyarrow)
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

OUT = C.RESULTS / "D_report" / "slides"
# the pipeline has its own config.py: forget ours before importing it
del sys.modules["config"]
sys.path.insert(0, str(C.LEGS_PIPELINE))
os.chdir(C.LEGS_PIPELINE)
import step5_phases as E5  # noqa: E402

NAMES = {pre: a for s in C.SOURCES if s["view"] == "bottom" for pre, a in s["prefixes"].items()}
COLOURS = {"animal_1": "#1b6ca8", "animal_2": "#e67e22", "animal_4": "#27ae60"}


def corrected(d):
    mi, rb = d / "mites.parquet", d / "rest_bouts.csv"
    return mi.exists() and rb.exists() and rb.stat().st_mtime >= mi.stat().st_mtime


OUT.mkdir(parents=True, exist_ok=True)
vids = [v for v in E5.load() if corrected(v["folder"])]
for v in vids:
    v["animal"] = NAMES[v["animal"]]
res = [E5.analyse(v) for v in vids]
bouts = pd.concat([r[0] for r in res], ignore_index=True)
runs = pd.concat([r[1] for r in res], ignore_index=True)
animals = sorted(bouts.animal.unique())


def bars(ax, col, title):
    """% of significant rest bouts (p < 0.05) per animal; 5 % expected by chance."""
    for i, a in enumerate(animals):
        g = bouts[bouts.animal == a].dropna(subset=[col])
        k, n = int((g[col] < 0.05).sum()), len(g)
        ax.bar(i, 100 * k / n, color=COLOURS[a], width=0.6)
        ax.text(i, 100 * k / n + 1.5, f"{k}/{n}", ha="center", fontsize=9)
    ax.axhline(5, color="k", ls="--", lw=1)
    ax.text(len(animals) - 0.5, 6, "5 % expected by chance", ha="right", fontsize=8)
    ax.set_xticks(range(len(animals))); ax.set_xticklabels(animals)
    ax.set_ylabel("% of rest bouts with p < 0.05")
    ax.set_ylim(0, 70); ax.set_title(title, loc="left", fontsize=10)


def scatter(ax, x, y, col_n="duration_min"):
    for a in animals:
        g = bouts[bouts.animal == a].dropna(subset=[x, y])
        ax.scatter(g[x], g[y], s=6 + 2 * g[col_n], alpha=0.55, color=COLOURS[a], label=a, lw=0)
    ax.legend(frameon=False, fontsize=8, markerscale=1.5)


# --- 1) complete silences
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw=dict(width_ratios=[1.3, 1]))
bouts["obs_min"], bouts["exp_min"] = bouts.longest_still_s / 60, bouts.expected_longest_still_s / 60
scatter(a1, "exp_min", "obs_min")
lim = bouts[["obs_min", "exp_min"]].max().max() * 1.05
a1.plot([0, lim], [0, lim], "k--", lw=1)
a1.set_xlim(0, lim); a1.set_ylim(0, lim)
a1.set_xlabel("longest still period expected by chance (min)")
a1.set_ylabel("longest still period observed (min)")
a1.set_title("A  Longest twitch-free period in each rest bout\n(dot = one rest bout, size = bout duration)", loc="left", fontsize=10)
bars(a2, "p_still_longer_than_chance", "B  Rest bouts with a still period\n longer than chance")
fig.text(0.01, -0.05, "Chance: the same number of twitches placed at random within the same rest bout (1000 draws). "
         "Above the diagonal = longer silence than chance.\nBottom view, mites removed (step 1b).", fontsize=7.5, color="#555555")
for ax in (a1, a2):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "still_periods_vs_chance.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# --- 2) series at the same place
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw=dict(width_ratios=[1.3, 1]))
scatter(a1, "repeat_rate_chance", "repeat_rate")
a1.plot([0, 1], [0, 1], "k--", lw=1)
a1.set_xlim(0, 1); a1.set_ylim(0, 1)
a1.set_xlabel("same-place repeat rate if twitch order were random")
a1.set_ylabel("observed same-place repeat rate")
a1.set_title("A  Share of twitches at the same place as the previous one\n(dot = one rest bout, ≥ 5 twitches)", loc="left", fontsize=10)
bars(a2, "p_repeat", "B  Rest bouts with more same-place\n repeats than chance")
fig.text(0.01, -0.05, f"Same place = less than {E5.SAME_SITE_PX} px apart (a few segments); pairs less than "
         f"{E5.MIN_GAP_S:.0f} s apart are not counted. Chance: same twitches, order shuffled (1000 times).\n"
         "Bottom view, mites removed (step 1b).", fontsize=7.5, color="#555555")
for ax in (a1, a2):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "same_place_series_vs_chance.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# --- summary table
rows = []
for a in animals:
    g = bouts[bouts.animal == a]; gr = g.dropna(subset=["p_repeat"])
    rows.append(dict(animal=a, rest_bouts=len(g), rest_h=round(g.duration_min.sum() / 60, 1),
                     still_above_chance=int((g.p_still_longer_than_chance < 0.05).sum()),
                     median_longest_still_s=round(g.longest_still_s.median(), 1),
                     median_expected_still_s=round(g.expected_longest_still_s.median(), 1),
                     repeat_rate=round(gr.repeat_rate.mean(), 3), repeat_rate_chance=round(gr.repeat_rate_chance.mean(), 3),
                     repeat_above_chance=int((gr.p_repeat < 0.05).sum()), bouts_tested_repeat=len(gr),
                     same_place_runs=int((runs.animal == a).sum()) if len(runs) else 0))
t = pd.DataFrame(rows)
t.to_csv(OUT / "phases_vs_chance.csv", index=False)
print("videos:", *[v["video"] for v in vids], sep="\n  ")
print(t.to_string(index=False))
