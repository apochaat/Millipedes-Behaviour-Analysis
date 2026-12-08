"""Part D: analyses and final report (figures, tables, HTML report), in results/D_report/.

Everything is in real time; day = config.DAY (07:00-19:00). One actogram row = one calendar day (00-24 h).

1. Activity (top view, part B1)
   A second is "moving" if more than MOVING_THRESHOLD_PX pixels changed in the box. The threshold is scaled
   to the area of the box: the December boxes are ~4.5 times larger (closer camera), the same movement changes
   ~4.5 times more pixels there. Activity = fraction of seconds moving, per BIN_MIN-minute bin.
   Removed: arousal stimuli (STIMULUS_MARGIN_S), escape (EXCLUSIONS), disturbances (DISTURBANCES), and the
   bins where the classifier mostly sees no animal ("No millipede").
2. Posture (B2): share of time Curling / Intermediate / Non-curling, day / night, hourly profile.
3. Coil direction (B3, scored by hand): clockwise / counterclockwise per animal, day / night, binomial test
   (50 / 50), persistence from one point to the next (10 min later).
   The points of one coil are not independent (the direction persists): also tested per episode
   (episode = run of points with the same direction, cut by a change of direction or a gap > EPISODE_GAP_MIN).
4. Twitches and rest (part C, bottom view): twitches per minute of rest, day / night, hourly profile,
   actogram of the twitches, duration of the rest bouts.

Each block is skipped (with a message) if its data are not there yet.
"""
import html
import json
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binomtest, mannwhitneyu  # noqa: E402

from common import C, all_videos  # noqa: E402

OUT = C.RESULTS / "D_report"
BIN_MIN = 10
MOVING_THRESHOLD_PX = 100      # changed pixels (960 x 540 image) for a box the size of the baseline ones
REF_SOURCE = "top_baseline_nov"
H0, H1 = (int(h[:2]) + int(h[3:]) / 60 for h in C.DAY)
COLOURS = dict(Curling="#1b6ca8", Intermediate="#7fb3d5", **{"Non-curling": "#e67e22"})
DIR_COL = dict(clockwise="#c0392b", counterclockwise="#2471a3")
EPISODE_GAP_MIN = 30           # gap (min) that cuts a coil episode
FIGS, TEXT = [], []            # for the report


# ---------------------------------------------------------------- tools
def hour_of_day(t):
    t = pd.DatetimeIndex(t)
    return t.hour + t.minute / 60 + t.second / 3600


def period_of(t):
    h = hour_of_day(t)
    return np.where((h >= H0) & (h < H1), "day", "night")


def note(txt):
    print(txt, flush=True)
    TEXT.append(txt)


def save(fig, name, caption):
    fig.savefig(OUT / name, dpi=110, bbox_inches="tight")
    plt.close(fig)
    FIGS.append((name, caption))


def excluded_mask(source, animal, t):
    """True where the data are removed (escape, disturbance, stimulus)."""
    t = pd.DatetimeIndex(t)
    m = np.zeros(len(t), bool)
    f = lambda s: pd.Timestamp(datetime.strptime(s, "%Y-%m-%d_%H-%M-%S"))
    for e in C.EXCLUSIONS:
        if e["animal"] == animal:
            m |= (t >= f(e["start"])) & (t < f(e["end"]))
    for p in C.DISTURBANCES:
        if p["source"] == source:
            m |= (t >= f(p["start"])) & (t < f(p["end"]))
    for on in STIMULI.get(source, []):
        m |= (t >= on + pd.Timedelta(seconds=C.STIMULUS_MARGIN_S[0])) & (t < on + pd.Timedelta(seconds=C.STIMULUS_MARGIN_S[1]))
    return m


def load_stimuli():
    s = {}
    for src in C.SOURCES:
        if src.get("stimuli"):
            on = pd.read_csv(src["stimuli"], parse_dates=["onset_time"]).onset_time
            on = on - pd.Timedelta(hours=src.get("ahead_h", 0) if not isinstance(src.get("ahead_h"), dict) else 0)
            s[src["name"]] = list(on.sort_values())
    return s


STIMULI = load_stimuli()


def actogram(series, title, name, caption, ylabel, vmax=None, colour="#333333"):
    """series: Series indexed by time (BIN_MIN-min bins) for ONE animal; one row per day."""
    s = series.dropna()
    if s.empty:
        return
    days = pd.date_range(s.index.min().normalize(), s.index.max().normalize(), freq="D")
    vmax = vmax or max(s.quantile(0.99), 1e-9)
    fig, axs = plt.subplots(len(days), 1, figsize=(11, 0.55 * len(days) + 1.2), sharex=True, squeeze=False)
    for ax, j in zip(axs[:, 0], days):
        g = s[(s.index >= j) & (s.index < j + pd.Timedelta(days=1))]
        ax.axvspan(H0, H1, color="#fff3b0", zorder=0)
        ax.bar(hour_of_day(g.index) + BIN_MIN / 120, np.minimum(g.values, vmax), width=BIN_MIN / 60, color=colour, zorder=2)
        ax.set_ylim(0, vmax)
        ax.set_yticks([])
        ax.set_ylabel(f"{j:%d/%m}", rotation=0, ha="right", va="center", fontsize=8)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
    axs[-1, 0].set_xlim(0, 24)
    axs[-1, 0].set_xticks(range(0, 25, 3))
    axs[-1, 0].set_xlabel("time of day (real time); yellow = lights on 07:00-19:00")
    axs[0, 0].set_title(f"{title}  (bar height: {ylabel}, max {vmax:.2g})", fontsize=10, loc="left")
    fig.subplots_adjust(hspace=0.08)
    save(fig, name, caption)


def hourly_profile(df, col, title, name, caption, ylabel):
    """df: columns animal, time, <col> (one value per bin). Mean per hour of day, +- SEM between days."""
    df = df.dropna(subset=[col]).copy()
    if df.empty:
        return
    df["h"] = np.floor(hour_of_day(df.time)).astype(int)
    df["date"] = pd.DatetimeIndex(df.time).normalize()
    par_jour = df.groupby(["animal", "date", "h"])[col].mean().reset_index()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.axvspan(H0, H1, color="#fff3b0", zorder=0)
    for a, g in par_jour.groupby("animal"):
        m = g.groupby("h")[col].agg(["mean", "sem"]).reindex(range(24))
        ax.errorbar(m.index + 0.5, m["mean"], yerr=m["sem"], marker="o", ms=3, capsize=2, label=a)
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3))
    ax.set_xlabel("hour of day (real time)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10, loc="left")
    ax.legend(fontsize=8)
    save(fig, name, caption)


def day_night(df, col, csv_name):
    """Day / night mean per animal: first per (date, period), then mean and SEM between days;
    Mann-Whitney test day vs night on the per-day values."""
    df = df.dropna(subset=[col]).copy()
    if df.empty:
        return pd.DataFrame()
    df["period"] = period_of(df.time)
    # the night from 19:00 to 07:00 counts for the day it starts
    df["date"] = (pd.DatetimeIndex(df.time) - pd.Timedelta(hours=H0)).normalize()
    pj = df.groupby(["animal", "date", "period"])[col].mean().reset_index()
    rows = []
    for a, g in pj.groupby("animal"):
        d, n = g[g.period == "day"][col], g[g.period == "night"][col]
        p = mannwhitneyu(d, n).pvalue if len(d) >= 2 and len(n) >= 2 else np.nan
        rows.append(dict(animal=a, day_mean=d.mean(), day_sem=d.sem(), n_days=len(d), night_mean=n.mean(),
                           night_sem=n.sem(), n_nights=len(n), night_over_day=n.mean() / d.mean() if d.mean() else np.nan,
                           p_mannwhitney=p))
    t = pd.DataFrame(rows)
    t.round(4).to_csv(OUT / csv_name, index=False)
    return t


def day_night_bars(t, title, name, caption, ylabel):
    if t.empty:
        return
    fig, ax = plt.subplots(figsize=(1.6 * len(t) + 2, 3.6))
    x = np.arange(len(t))
    ax.bar(x - 0.2, t.day_mean, 0.4, yerr=t.day_sem, color="#f4d03f", capsize=3, label="day (07-19)")
    ax.bar(x + 0.2, t.night_mean, 0.4, yerr=t.night_sem, color="#34495e", capsize=3, label="night (19-07)")
    for i, p in enumerate(t.p_mannwhitney):
        if p == p:
            top = max(t.day_mean.iloc[i] + (t.day_sem.iloc[i] or 0), t.night_mean.iloc[i] + (t.night_sem.iloc[i] or 0))
            ax.text(i, top * 1.05, f"p={p:.2g}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(t.animal)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10, loc="left")
    ax.legend(fontsize=8)
    save(fig, name, caption)


# ---------------------------------------------------------------- 1. activity
def activity():
    note("== 1. Activity (top view)")
    vids = pd.read_csv(C.RESULTS / "A_inventory" / "videos.csv")
    vids = vids[vids.view == "top"]
    bx = pd.read_csv(C.RESULTS / "A_inventory" / "boxes.csv")
    bx["area"] = bx.w * bx.h
    ref = bx[bx.source == REF_SOURCE].area.median()
    area = bx.groupby(["source", "animal"]).area.median()
    parts = []
    for v in vids.itertuples():
        f = C.RESULTS / "B_top" / "activity" / (v.video.rsplit(".", 1)[0] + ".csv")
        if not f.exists():
            note(f"   missing activity: {v.video}")
            continue
        d = pd.read_csv(f, parse_dates=["time"])
        for a in d.columns[1:]:
            x = d[["time", a]].rename(columns={a: "px"})
            x = x[x.px.notna()]
            if x.empty:
                continue
            threshold = MOVING_THRESHOLD_PX * area[(v.source, a)] / ref
            x["moving"] = (x.px > threshold).astype(float)
            x.loc[excluded_mask(v.source, a, x.time), "moving"] = np.nan
            x["animal"], x["source"], x["threshold_px"] = a, v.source, threshold
            parts.append(x)
    if not parts:
        note("   no activity yet")
        return None
    s = pd.concat(parts)
    thresholds = s.groupby(["source", "animal"]).threshold_px.first().round(0)
    note("   moving threshold (changed px) per source and animal: " +
         "; ".join(f"{k[0]} {k[1]} {v:.0f}" for k, v in thresholds.items()))
    s["bin"] = s.time.dt.floor(f"{BIN_MIN}min")
    b = s.groupby(["animal", "source", "bin"]).agg(activity=("moving", "mean"), n=("moving", "count"),
                                                   n_tot=("px", "size")).reset_index()
    b.loc[b.n < 0.5 * b.n_tot, "activity"] = np.nan        # less than half of the seconds usable
    b = b.rename(columns={"bin": "time"})
    # bins without a visible animal (mostly "No millipede" posture)
    post = load_postures()
    if post is not None:
        p = post.assign(bin=post.time.dt.floor(f"{BIN_MIN}min"))
        absent = p.groupby(["animal", "bin"]).label.apply(lambda l: (l == "No millipede").mean() > 0.5)
        absent = set(absent[absent].index)
        k = [(a, t) in absent for a, t in zip(b.animal, b.time)]
        note(f"   {sum(k)} bins of {BIN_MIN} min removed: no millipede seen")
        b.loc[k, "activity"] = np.nan
    b = b.groupby(["animal", "time"]).activity.mean().reset_index()   # overlapping videos
    b.to_csv(OUT / f"activity_{BIN_MIN}min.csv", index=False)
    for a, g in b.groupby("animal"):
        actogram(g.set_index("time").activity, f"{a}: activity (fraction of seconds moving per {BIN_MIN} min)",
                   f"actogram_activity_{a}.png", f"{a}: 24-h actogram of activity, one row per day (top view).",
                   "fraction moving", vmax=1)
    hourly_profile(b, "activity", "Activity per hour of day (mean of days +- SEM)", "activity_hourly.png",
                   "Hourly activity profile, all days pooled.", "fraction of seconds moving")
    t = day_night(b, "activity", "activity_day_night.csv")
    day_night_bars(t, "Activity: day vs night (mean of days +- SEM, Mann-Whitney)", "activity_day_night.png",
                     "Activity day vs night per animal.", "fraction of seconds moving")
    note(t.round(3).to_string(index=False))
    return b


# ---------------------------------------------------------------- 2. posture
_POST = None


def load_postures():
    global _POST
    if _POST is None:
        vids = pd.read_csv(C.RESULTS / "A_inventory" / "videos.csv")
        vids = vids[vids.view == "top"]
        parts = []
        for v in vids.itertuples():
            f = C.RESULTS / "B_top" / "posture" / (v.video.rsplit(".", 1)[0] + ".csv")
            if f.exists():
                d = pd.read_csv(f, parse_dates=["time"])
                d["source"] = v.source
                parts.append(d)
        if not parts:
            return None
        p = pd.concat(parts).reset_index(drop=True)
        m = np.zeros(len(p), bool)
        for (src, a), g in p.groupby(["source", "animal"]):
            m[g.index] = excluded_mask(src, a, g.time)
        _POST = p[~m].reset_index(drop=True)
    return _POST


def posture():
    note("\n== 2. Posture (top view, classifier)")
    p = load_postures()
    if p is None:
        note("   no posture yet")
        return
    n_vid = p.groupby("source").size()
    note("   points per source: " + ", ".join(f"{k} {v}" for k, v in n_vid.items()))
    ok = p[p.label.isin(COLOURS)]
    tab = (100 * pd.crosstab([p.source, p.animal], p.label, normalize="index")).round(1)
    tab.to_csv(OUT / "posture_by_source.csv")
    note(tab.to_string())
    ok = ok.assign(bin=ok.time.dt.floor("1h"))
    for c in COLOURS:
        ok[c] = (ok.label == c).astype(float)
    hb = ok.groupby(["animal", "bin"])[list(COLOURS)].mean().reset_index().rename(columns={"bin": "time"})
    hb.to_csv(OUT / "posture_hourly.csv", index=False)
    rows = []
    for c in COLOURS:
        t = day_night(hb, c, f"posture_{c.lower()}_day_night.csv")
        if not t.empty:
            rows.append(t.assign(posture=c))
    if rows:
        t = pd.concat(rows)
        t.round(4).to_csv(OUT / "posture_day_night.csv", index=False)
        fig, axs = plt.subplots(1, len(COLOURS), figsize=(13, 3.6), sharey=True)
        for ax, c in zip(axs, COLOURS):
            g = t[t.posture == c]
            x = np.arange(len(g))
            ax.bar(x - 0.2, 100 * g.day_mean, 0.4, yerr=100 * g.day_sem, color="#f4d03f", capsize=3, label="day")
            ax.bar(x + 0.2, 100 * g.night_mean, 0.4, yerr=100 * g.night_sem, color="#34495e", capsize=3, label="night")
            ax.set_xticks(x)
            ax.set_xticklabels(g.animal, fontsize=8)
            ax.set_title(c, fontsize=10)
        axs[0].set_ylabel("% of time")
        axs[0].legend(fontsize=8)
        save(fig, "posture_day_night.png", "Posture: % of time in each posture, day vs night (mean of days +- SEM).")
        note(t[["posture", "animal", "day_mean", "night_mean", "p_mannwhitney"]].round(3).to_string(index=False))
    hb["curled"] = hb.Curling + hb.Intermediate
    hourly_profile(hb, "curled", "Curled (Curling + Intermediate) per hour of day", "posture_curled_hourly.png",
                   "Fraction of time curled (Curling + Intermediate) per hour of day.", "fraction curled")
    for a, g in hb.groupby("animal"):
        actogram(g.set_index("time").curled, f"{a}: fraction of time curled (Curling + Intermediate), per hour",
                   f"actogram_curled_{a}.png", f"{a}: 24-h actogram of curling (1-h bins).", "fraction curled",
                   vmax=1, colour=COLOURS["Curling"])


# ---------------------------------------------------------------- 3. coil direction
def coil():
    note("\n== 3. Coil direction (scored by hand)")
    d = C.RESULTS / "B_top" / "coil"
    if not (d / "points.csv").exists() or not (d / "scores.csv").exists():
        note("   no coil points / scores yet")
        return
    pts = pd.read_csv(d / "points.csv", parse_dates=["time"])
    sc = pd.read_csv(d / "scores.csv")
    s = pts.merge(sc, on="point_id")
    note(f"   {len(s)} points scored, of {int((pts.to_score & ~pts.point_id.isin(sc.point_id)).sum()) + len(s)} coiled points; "
         + ", ".join(f"{k} {v}" for k, v in s.direction.value_counts().items()))
    s = s[s.direction.isin(DIR_COL)].sort_values(["animal", "time"])
    if s.empty:
        return
    s["period"] = period_of(s.time)
    rows = []
    for (a, per), g in list(s.groupby(["animal", "period"])) + [((a, "all"), g) for a, g in s.groupby("animal")]:
        cw = int((g.direction == "clockwise").sum())
        n = len(g)
        rows.append(dict(animal=a, period=per, n=n, clockwise=cw, counterclockwise=n - cw,
                           pct_clockwise=100 * cw / n, p_binomial=binomtest(cw, n).pvalue))
    t = pd.DataFrame(rows).sort_values(["animal", "period"])
    # persistence: same direction as the previous point when both are 10 min apart
    persist = []
    for a, g in s.groupby("animal"):
        dt = g.time.diff() == pd.Timedelta(minutes=C.COIL_STEP_MIN)
        same = (g.direction == g.direction.shift())[dt]
        persist.append(dict(animal=a, consecutive_pairs=int(dt.sum()), pct_same_direction=100 * same.mean() if len(same) else np.nan))
    persist = pd.DataFrame(persist)
    t = t.merge(persist, on="animal", how="left")
    t.round(4).to_csv(OUT / "coil_direction.csv", index=False)
    note(t.round(3).to_string(index=False))
    fig, ax = plt.subplots(figsize=(1.8 * s.animal.nunique() + 2, 3.8))
    tt = t[t.period != "all"].reset_index(drop=True)
    x = np.arange(len(tt))
    ax.bar(x, tt.pct_clockwise, color=DIR_COL["clockwise"], label="clockwise")
    ax.bar(x, 100 - tt.pct_clockwise, bottom=tt.pct_clockwise, color=DIR_COL["counterclockwise"], label="counterclockwise")
    ax.axhline(50, color="k", lw=0.8, ls=":")
    for i, r in tt.iterrows():
        ax.text(i, 102, f"n={r.n}\np={r.p_binomial:.2g}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r.animal}\n{r.period}" for r in tt.itertuples()], fontsize=8)
    ax.set_ylim(0, 118)
    ax.set_ylabel("% of scored coils")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Coil direction (seen from above, head to tail); binomial test vs 50 %", fontsize=10, loc="left")
    save(fig, "coil_direction.png", "Coil direction per animal, day and night, counting every scored point. "
           "Consecutive points mostly belong to the same coil, so these p-values overstate the evidence: "
           "see the per-episode test below.")
    # timeline
    fig, ax = plt.subplots(figsize=(12, 0.6 * s.animal.nunique() + 1.2))
    for i, (a, g) in enumerate(s.groupby("animal")):
        ax.scatter(g.time, np.full(len(g), i), c=g.direction.map(DIR_COL), s=9, marker="|")
    ax.set_yticks(range(s.animal.nunique()))
    ax.set_yticklabels(sorted(s.animal.unique()))
    ax.set_title("Coil direction over time (red clockwise, blue counterclockwise)", fontsize=10, loc="left")
    save(fig, "coil_direction_timeline.png", "Each scored coil point in time: does the direction stay the same?")
    # actogram of the episodes: one column per animal, one row per day, one bar per episode
    step = pd.Timedelta(minutes=C.COIL_STEP_MIN)
    eps = []
    for a, g in s.groupby("animal"):
        k = ((g.direction != g.direction.shift()) | (g.time.diff() > pd.Timedelta(minutes=EPISODE_GAP_MIN))).cumsum()
        for _, e in g.groupby(k):     # a scored point covers one grid step
            eps.append(dict(animal=a, direction=e.direction.iloc[0], start=e.time.iloc[0], end=e.time.iloc[-1] + step))
    eps = pd.DataFrame(eps)
    animals = sorted(eps.animal.unique())
    fig, axs = plt.subplots(1, len(animals), figsize=(3.2 * len(animals), 5), squeeze=False)
    for ax, a in zip(axs[0], animals):
        e = eps[eps.animal == a]
        days = sorted(set(pd.concat([e.start, e.end - pd.Timedelta("1s")]).dt.normalize()))
        ax.axvspan(0, H0, color="0.92")
        ax.axvspan(H1, 24, color="0.92")
        for r in e.itertuples():
            t = r.start
            while t < r.end:          # an episode that crosses midnight is cut over two rows
                j = t.normalize()
                f = min(r.end, j + pd.Timedelta("1D"))
                h0, h1 = (t - j).total_seconds() / 3600, (f - j).total_seconds() / 3600
                ax.barh(days.index(j), h1 - h0, left=h0, height=0.8, color=DIR_COL[r.direction])
                t = f
        ax.set_yticks(range(len(days)))
        ax.set_yticklabels([d.strftime("%d/%m") for d in days], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlim(0, 24)
        ax.set_xticks([0, H0, 12, H1, 24])
        ax.set_xlabel("hour (real time)", fontsize=8)
        ax.set_title(a, fontsize=10)
    fig.suptitle("Coiling episodes over 24 h, by direction\n"
                 "one row = one day; grey = night; red clockwise, blue counterclockwise", fontsize=10, y=1.04)
    save(fig, "coil_direction_actogram.png", "Each coil episode as a bar (a change of direction or a gap > "
           f"{EPISODE_GAP_MIN} min starts a new episode): when the animal is coiled, for how long, and in which "
           "direction.")
    # per-episode test: an episode = consecutive points with the same direction, no gap > EPISODE_GAP_MIN
    ep = []
    for a, g in s.groupby("animal"):
        starts = (g.direction != g.direction.shift()) | (g.time.diff() > pd.Timedelta(minutes=EPISODE_GAP_MIN))
        ep.append(g[starts])           # direction and period of the episode = those of its first point
    ep = pd.concat(ep)
    rows = []
    for (a, per), g in list(ep.groupby(["animal", "period"])) + [((a, "all"), g) for a, g in ep.groupby("animal")]:
        cw, n = int((g.direction == "clockwise").sum()), len(g)
        rows.append(dict(animal=a, period=per, episodes=n, clockwise=cw, counterclockwise=n - cw,
                           pct_clockwise=100 * cw / n, p_binomial=binomtest(cw, n).pvalue))
    te = pd.DataFrame(rows).sort_values(["animal", "period"])
    te.round(4).to_csv(OUT / "coil_direction_episodes.csv", index=False)
    note(f"\n   Per coil episode (a change of direction or a gap > {EPISODE_GAP_MIN} min starts a new episode):")
    note(te.round(3).to_string(index=False))
    fig, ax = plt.subplots(figsize=(1.8 * s.animal.nunique() + 2, 3.8))
    tt = te[te.period != "all"].reset_index(drop=True)
    x = np.arange(len(tt))
    ax.bar(x, tt.pct_clockwise, color=DIR_COL["clockwise"], label="clockwise")
    ax.bar(x, 100 - tt.pct_clockwise, bottom=tt.pct_clockwise, color=DIR_COL["counterclockwise"], label="counterclockwise")
    ax.axhline(50, color="k", lw=0.8, ls=":")
    for i, r in tt.iterrows():
        ax.text(i, 102, f"n={r.episodes}\np={r.p_binomial:.2g}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r.animal}\n{r.period}" for r in tt.itertuples()], fontsize=8)
    ax.set_ylim(0, 118)
    ax.set_ylabel("% of coil episodes")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title(f"Coil direction per episode (gap > {EPISODE_GAP_MIN} min or change of direction = new episode); "
                 "binomial test vs 50 %", fontsize=10, loc="left")
    save(fig, "coil_direction_episodes.png", "Coil direction per coil episode rather than per point: each "
           "episode counts once, which removes the dependence between consecutive points of the same coil.")


# ---------------------------------------------------------------- 4. twitches and rest
def twitches():
    note("\n== 4. Leg twitches and rest (bottom view)")
    d = C.RESULTS / "C_bottom"
    if not (d / "events.csv").exists():
        note("   part C not done yet")
        return
    ev = pd.read_csv(d / "events.csv", parse_dates=["start"])
    rb = pd.read_csv(d / "rest_bouts.csv", parse_dates=["start", "end"])
    note("   events: " + ", ".join(f"{a} {t}: {n}" for (a, t), n in ev.groupby(["animal", "type"]).size().items()))
    tw = ev[ev.type == "twitch"]
    if "mite_shape" in tw:       # part C2: mite-shaped twitches removed
        note(f"   mite-shaped twitches removed (C2): {int(tw.mite_shape.sum())} of {len(tw)} "
             f"({100 * tw.mite_shape.mean():.0f} %)")
        tw = tw[~tw.mite_shape.astype(bool)]
    else:
        note("   (shape filter C2 not run: all twitches kept)")
    # rest: each rest bout cut into BIN_MIN-min bins -> seconds of rest and twitches in them
    rows = []
    for r in rb.itertuples():
        edges = pd.date_range(r.start.floor(f"{BIN_MIN}min"), r.end, freq=f"{BIN_MIN}min")
        for b in edges:
            beg, end_ = max(b, r.start), min(b + pd.Timedelta(minutes=BIN_MIN), r.end)
            if end_ <= beg:
                continue
            k = tw[(tw.animal == r.animal) & (tw.start >= beg) & (tw.start < end_)]
            rows.append(dict(animal=r.animal, time=b, rest_s=(end_ - beg).total_seconds(), twitches=len(k)))
    if not rows:
        note("   no rest bouts")
        return
    rbin = pd.DataFrame(rows).groupby(["animal", "time"]).sum().reset_index()
    # video coverage: filmed bins (even without rest) -> fraction of rest
    vids = pd.read_csv(C.RESULTS / "A_inventory" / "videos.csv", parse_dates=["start", "end"])
    vids = vids[vids.view == "bottom"]
    vids = vids[vids.video.isin({v.name for s, v in all_videos() if s["view"] == "bottom"})]   # videos kept
    src = {s["name"]: s for s in C.SOURCES}
    cov = []
    for v in vids.itertuples():
        a = next(an for pre, an in src[v.source]["prefixes"].items() if v.video.startswith(pre))
        for b in pd.date_range(v.start.ceil(f"{BIN_MIN}min"), v.end - pd.Timedelta(minutes=BIN_MIN), freq=f"{BIN_MIN}min"):
            cov.append(dict(animal=a, time=b))
    cov = pd.DataFrame(cov).drop_duplicates()
    rbin = cov.merge(rbin, on=["animal", "time"], how="left").fillna({"rest_s": 0, "twitches": 0})
    rbin["rest_frac"] = rbin.rest_s / (BIN_MIN * 60)
    rbin["twitch_per_min_rest"] = np.where(rbin.rest_s >= 60, rbin.twitches / (rbin.rest_s / 60), np.nan)
    rbin.to_csv(OUT / f"rest_twitches_{BIN_MIN}min.csv", index=False)
    for a, g in rbin.groupby("animal"):
        g = g.set_index("time")
        actogram(g.rest_frac, f"{a}: fraction of time at rest (>= 60 s without moving), per {BIN_MIN} min",
                   f"actogram_rest_{a}.png", f"{a}: 24-h actogram of rest (bottom view).", "fraction at rest",
                   vmax=1, colour="#5d6d7e")
        actogram(g.twitches, f"{a}: leg twitches during rest, per {BIN_MIN} min", f"actogram_twitches_{a}.png",
                   f"{a}: 24-h actogram of leg twitches during rest.", "twitches", colour="#922b21")
    hourly_profile(rbin, "rest_frac", "Rest per hour of day (bottom view)", "rest_hourly.png",
                   "Fraction of time at rest per hour of day.", "fraction at rest")
    hourly_profile(rbin, "twitch_per_min_rest", "Twitch rate during rest per hour of day", "twitch_rate_hourly.png",
                   "Leg twitches per minute of rest, per hour of day.", "twitches / min of rest")
    t1 = day_night(rbin, "rest_frac", "rest_day_night.csv")
    day_night_bars(t1, "Rest: day vs night", "rest_day_night.png", "Fraction of time at rest, day vs night.",
                     "fraction at rest")
    # weighted rate: total twitches / total minutes of rest, per (date, period)
    r = rbin.copy()
    r["period"] = period_of(r.time)
    r["date"] = (pd.DatetimeIndex(r.time) - pd.Timedelta(hours=H0)).normalize()
    pj = r.groupby(["animal", "date", "period"]).agg(tw=("twitches", "sum"), rest=("rest_s", "sum")).reset_index()
    pj = pj[pj.rest >= 600]                      # at least 10 min of rest in the half-day
    pj["rate"] = pj.tw / (pj.rest / 60)
    pj["time"] = pj.date + pd.to_timedelta(np.where(pj.period == "day", 12, 23), unit="h")
    t2 = day_night(pj[["animal", "time", "rate"]], "rate", "twitch_rate_day_night.csv")
    day_night_bars(t2, "Twitch rate during rest: day vs night", "twitch_rate_day_night.png",
                     "Twitches per minute of rest, day vs night (one value per half-day with >= 10 min of rest).",
                     "twitches / min of rest")
    note("   rest (fraction of time):\n" + t1.round(3).to_string(index=False))
    note("   twitch rate (per min of rest):\n" + t2.round(3).to_string(index=False))
    # duration of the rest bouts
    rb["period"] = period_of(rb.start)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bins = np.logspace(np.log10(60), np.log10(max(rb.duration_s.max(), 61)), 30)
    for (a, per), g in rb.groupby(["animal", "period"]):
        ax.hist(g.duration_s, bins=bins, histtype="step", lw=1.5, label=f"{a} {per} (n={len(g)})")
    ax.set_xscale("log")
    ax.set_xlabel("rest bout duration (s)")
    ax.set_ylabel("number of bouts")
    ax.legend(fontsize=7)
    save(fig, "rest_bout_durations.png", "Duration of rest bouts (>= 60 s without moving), day and night.")
    s = rb.groupby(["animal", "period"]).agg(bouts=("duration_s", "size"), median_s=("duration_s", "median"),
                                             longest_s=("duration_s", "max"), total_h=("duration_s", lambda x: x.sum() / 3600))
    s.round(1).to_csv(OUT / "rest_bouts_summary.csv")
    note(s.round(1).to_string())


# ---------------------------------------------------------------- report
def report():
    body = [f"<h1>Millipedes: activity, posture, coil direction, leg twitches</h1>",
             f"<p>Generated {datetime.now():%Y-%m-%d %H:%M}. Real time everywhere; lights on {C.DAY[0]}-{C.DAY[1]}. "
             f"Sources: {', '.join(s['name'] for s in C.SOURCES)}.</p>",
             "<h2>Numbers</h2><pre>" + html.escape("\n".join(TEXT)) + "</pre><h2>Figures</h2>"]
    for name, leg in FIGS:
        body.append(f"<figure><img src='{name}' style='max-width:100%'><figcaption>{html.escape(leg)}</figcaption></figure>")
    (OUT / "report.html").write_text("<!DOCTYPE html><html><head><meta charset='utf-8'><title>Millipede report</title>"
                                     "<style>body{font-family:sans-serif;max-width:1100px;margin:auto}"
                                     "figure{margin:24px 0}figcaption{color:#555}pre{font-size:12px;background:#f6f6f6;padding:8px}"
                                     "</style></head><body>" + "\n".join(body) + "</body></html>", encoding="utf-8")
    print(f"\nReport: {OUT / 'report.html'}  ({len(FIGS)} figures)")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*.png"):
        f.unlink()
    activity()
    posture()
    coil()
    twitches()
    (OUT / "settings.json").write_text(json.dumps(dict(bin_min=BIN_MIN, moving_threshold_px=MOVING_THRESHOLD_PX,
                                                       reference_source=REF_SOURCE, day=C.DAY,
                                                       stimulus_margin_s=C.STIMULUS_MARGIN_S), indent=1))
    report()


if __name__ == "__main__":
    main()
