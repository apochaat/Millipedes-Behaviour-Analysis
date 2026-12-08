"""Part A: inventory of the videos, animals and boxes, and check of the day / night clock.

Outputs in results/A_inventory/:
  videos.csv          one video per row: source, view, start, end, duration, frames, frames/s, size
  boxes.csv           one box per row: source, video, animal, x, y, w, h (and sequence if the set-up was moved)
  boxes_<source>.jpg  CHECK: one image per video with the boxes and the name of the animal
  light_<source>.png  CHECK: change in grey level (next hour - previous hour), in real time, with the day
                      07:00-19:00 in yellow: light on / off must fall on its edges

All times are real time (camera clock - ahead_h of config.py).
"""
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import C, ahead_h, all_videos, boxes, real_start, video_start

OUT = C.RESULTS / "A_inventory"
LIGHT_STEP_MIN = 10


def read_video(arg):
    src, v = arg
    cap = cv2.VideoCapture(str(v))
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    t0 = real_start(src, v)
    # thumbnail (at 30 % of the video) and brightness every 10 min
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * 0.3))
    ok, img = cap.read()
    lum = []
    step = int(LIGHT_STEP_MIN * 60 * fps)
    for i in range(0, n, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok_, f = cap.read()
        if ok_:
            lum.append((t0 + timedelta(seconds=i / fps), float(cv2.cvtColor(f[::8, ::8], cv2.COLOR_BGR2GRAY).mean())))
    cap.release()
    return dict(source=src["name"], view=src["view"], video=v.name, path=str(v), start=t0,
                camera_clock_ahead_h=ahead_h(src, v), start_camera_clock=video_start(v.name),
                end=t0 + timedelta(seconds=n / fps) if fps else t0, duration_h=n / fps / 3600 if fps else 0,
                frames=n, fps=fps, width=w, height=h,
                clock=src["clock"] + (" (Timers.txt found)" if (v.parent / (v.stem + "_Timers.txt")).exists() else "")), img, lum


def contact_sheet(src, res):
    thumbs = []
    for info, img, _ in res:
        if img is None:
            continue
        img = img.copy()
        for animal, (x, y, w, h), fr, un in boxes(src, info["path"]):
            col = (0, 255, 255) if fr is None and un is None else (255, 0, 255)
            cv2.rectangle(img, (x, y), (x + w, y + h), col, 6)
            txt = animal + (f" (from {fr:%H:%M})" if fr else "") + (f" (until {un:%H:%M})" if un else "")
            cv2.putText(img, txt, (x + 12, y + 60 if un is None else y + 120), 0, 1.8, (0, 0, 0), 9, cv2.LINE_AA)
            cv2.putText(img, txt, (x + 12, y + 60 if un is None else y + 120), 0, 1.8, col, 3, cv2.LINE_AA)
        cv2.putText(img, info["video"][-40:], (20, 1060), 0, 1.4, (0, 0, 0), 8, cv2.LINE_AA)
        cv2.putText(img, info["video"][-40:], (20, 1060), 0, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
        thumbs.append(cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA))
    if not thumbs:
        return
    while len(thumbs) % 3:
        thumbs.append(np.zeros_like(thumbs[0]))
    cv2.imwrite(str(OUT / f"boxes_{src['name']}.jpg"),
                np.vstack([np.hstack(thumbs[i:i + 3]) for i in range(0, len(thumbs), 3)]),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


def camera(src, video):
    """Camera = source, or source + prefix when a source gathers several cameras (one per animal)."""
    for pre in src.get("prefixes", {}):
        if video.startswith(pre):
            return pre
    return src["name"]


def jumps(pts):
    """Light on / off: step between the median of the next hour and that of the previous hour, at least
    40 % of the day / night difference of this camera; a single jump per 3-h window."""
    g = pts.set_index("time").grey
    before = g.rolling("60min", closed="left").median()
    t = g.index
    after = pd.Series([g[(t >= x) & (t < x + pd.Timedelta("60min"))].median() for x in t], index=t)
    step = (after - before).fillna(0)
    threshold = max(3.0, 0.4 * (g.quantile(0.95) - g.quantile(0.05)))
    jumps.step, jumps.threshold = step, threshold      # kept for the figure
    cand = step[step.abs() >= threshold]
    out = []
    for x, v in cand.sort_values(key=abs, ascending=False).items():
        if all(abs((x - y).total_seconds()) > 3 * 3600 for y, _ in out):
            out.append((x, v))
    return sorted((x, "on" if v > 0 else "off") for x, v in out)


def refine(t, infos, half_min=12, step_s=30):
    """Precise time of a jump: reads the video again every 30 s around t."""
    for info in infos:
        if info["start"] <= t - timedelta(minutes=half_min) and t + timedelta(minutes=half_min) <= info["end"]:
            cap = cv2.VideoCapture(info["path"]); vals = []
            for k in range(-half_min * 60, half_min * 60 + 1, step_s):
                ti = t + timedelta(seconds=k)
                cap.set(cv2.CAP_PROP_POS_FRAMES, int((ti - info["start"]).total_seconds() * info["fps"]))
                ok, f = cap.read()
                if ok:
                    vals.append((ti, float(cv2.cvtColor(f[::8, ::8], cv2.COLOR_BGR2GRAY).mean())))
            cap.release()
            if len(vals) > 6:
                v = pd.Series([b for _, b in vals]); ts = [a for a, _ in vals]
                m = v.rolling(3, center=True).median()
                d = (m.shift(-2) - m).abs()
                return ts[int(d.idxmax()) + 1]
    return t


def light(src, res):
    cams = sorted({camera(src, info["video"]) for info, _, _ in res})
    fig, axs = plt.subplots(len(cams), 1, figsize=(14, 3.2 * len(cams)), squeeze=False)
    print()
    print(f"Light jumps ({src['name']}, real time; expected ON {C.DAY[0]}, OFF {C.DAY[1]}):")
    for ax, cam in zip(axs[:, 0], cams):
        pts = pd.DataFrame([p for info, _, lum in res if camera(src, info["video"]) == cam for p in lum],
                           columns=["time", "grey"]).sort_values("time")
        if not len(pts):
            continue
        infos = [info for info, _, _ in res if camera(src, info["video"]) == cam]
        sj = [(refine(t, infos), k) for t, k in jumps(pts)]
        m = jumps.step
        ax.bar(m.index, m.values, width=LIGHT_STEP_MIN / 1440, color=np.where(m.values > 0, "tab:green", "k"))
        ax.axhline(jumps.threshold, color="grey", ls="--", lw=0.8); ax.axhline(-jumps.threshold, color="grey", ls="--", lw=0.8)
        ax.axhline(0, color="k", lw=0.5)
        for t, k in sj:
            ax.axvline(t, color="g" if k == "on" else "k", ls=":", lw=1)
        on = [f"{t:%d/%m %H:%M}" for t, k in sj if k == "on"]; off = [f"{t:%d/%m %H:%M}" for t, k in sj if k == "off"]
        a = ahead_h(src, infos[0]["video"])
        print(f"  {cam} (camera clock {a:+g} h): ON  {', '.join(on) or '-'}")
        print(f"  {' ' * len(cam)}                      OFF {', '.join(off) or '-'}  (±1 min)")
        _background(ax, src, pts, cam, a)
    fig.tight_layout()
    fig.savefig(OUT / f"light_{src['name']}.png", dpi=110)
    plt.close(fig)


def _background(ax, src, pts, cam, a):
    d0, d1 = C.DAY
    for d in pd.date_range(pts.time.min().normalize(), pts.time.max().normalize()):
        ax.axvspan(pd.Timestamp(f"{d:%Y-%m-%d} {d0}"), pd.Timestamp(f"{d:%Y-%m-%d} {d1}"), color="gold", alpha=0.25, lw=0)
    ax.set_xlim(pts.time.min() - pd.Timedelta("2h"), pts.time.max() + pd.Timedelta("2h"))
    ax.set_title(f"{src['name']} / {cam} (real time = camera clock {-a:+g} h). Bars = change in grey level "
                 f"(next hour - previous hour); yellow = day {d0}-{d1}; dotted = light on (green) / off (black)",
                 fontsize=9)
    ax.set_ylabel("grey level change")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    everything = all_videos()
    with ProcessPoolExecutor(C.WORKERS) as ex:
        res = list(ex.map(read_video, everything))
    infos = pd.DataFrame([r[0] for r in res])
    infos.to_csv(OUT / "videos.csv", index=False)
    rows = []
    for src in C.SOURCES:
        r = [x for (s, _), x in zip(everything, res) if s is src]
        contact_sheet(src, r)
        light(src, r)
        for info, _, _ in r:
            for animal, b, fr, un in boxes(src, info["path"]):
                rows.append(dict(source=src["name"], video=info["video"], animal=animal, x=b[0], y=b[1], w=b[2], h=b[3],
                                 valid_from=fr, valid_until=un))
    pd.DataFrame(rows).to_csv(OUT / "boxes.csv", index=False)
    # summary on screen
    print(infos.groupby(["source", "view"]).agg(videos=("video", "size"), hours=("duration_h", "sum"),
                                                first=("start", "min"), last=("end", "max")).round(1).to_string())
    b = pd.DataFrame(rows)
    print("\nAnimals per source:")
    print(b.groupby(["source"]).animal.unique().apply(lambda a: ", ".join(sorted(a))).to_string())
    pb = infos[(infos.width != 1920) | (infos.height != 1080) | (infos.frames == 0)]
    if len(pb):
        print("\nWARNING: unusual videos:\n" + pb[["video", "width", "height", "frames"]].to_string())
    without = set(infos.video) - set(b.video)
    if without:
        print("\nWARNING: videos without any box:", sorted(without))
    print(f"\nCheck the images in {OUT}")


if __name__ == "__main__":
    main()
