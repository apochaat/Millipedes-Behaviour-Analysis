"""Part C2: shape of the movement of each twitch, to remove the remaining mites.

For each twitch (events.csv of the leg-twitch pipeline), the image in the middle of the twitch is compared with
the one 0.2 s before, in a 120 x 120 px square around the twitch: pixels that change by more than 12 levels,
spots of >= 3 px. A leg or an antenna gives several elongated trails; a mite one or two small round spots.
Rule (config.MITE_SHAPE, chosen on the 155 twitches labelled by hand on 05/12):
    at most max_blobs spots AND the most elongated one has an elongation < max_elongation  ->  "mite_shape"
On the labels (measure made again on the video): removes 63 % of mites, 59 % of "others" (body, debris,
noise) and 9 % of legs.

Outputs: results/C_bottom/twitch_shape/<video>.csv (one row per twitch), then columns n_blobs, max_elong,
mite_shape added to results/C_bottom/events.csv. Part D keeps only mite_shape == False.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

from common import C, all_videos

R = C.LEGS_PIPELINE / "results"
OUT = C.RESULTS / "C_bottom"
HALF = 60          # half side of the square (px)
LAG_S = 0.2
THRESHOLD = 12
MIN_AREA = 3


def shape(im0, im1, X, Y):
    """n_blobs, max_elong, area of the moving pixels in the square around (X, Y)."""
    H, W = im0.shape[:2]
    x0, x1, y0, y1 = max(0, X - HALF), min(W, X + HALF), max(0, Y - HALF), min(H, Y + HALF)
    if x1 <= x0 or y1 <= y0:
        return 0, 0.0, 0
    g = [cv2.GaussianBlur(cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.int16)
         for im in (im0, im1)]
    m = (np.abs(g[1] - g[0]) > THRESHOLD).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    nb, el, area = 0, 0.0, 0
    for k in range(1, n):
        if st[k, 4] < MIN_AREA:
            continue
        ys, xs = np.nonzero(lab == k)
        c = np.cov(np.vstack([xs, ys]).astype(float)) if len(xs) > 2 else np.eye(2)
        ev = np.sort(np.linalg.eigvalsh(c))
        nb += 1
        area += int(st[k, 4])
        el = max(el, float(np.sqrt(ev[1] / max(ev[0], 0.25 / 12))))   # 0.25/12: variance of a single pixel
    return nb, el, area


def one(arg):
    src, v = arg
    out = OUT / "twitch_shape" / (v.stem + ".csv")
    ev_f = R / v.stem / "events.csv"
    if out.exists() and out.stat().st_mtime > ev_f.stat().st_mtime:
        return f"{v.name}: already done"
    cv2.setNumThreads(1)
    ev = pd.read_csv(ev_f)
    tw = ev[ev.type == "twitch"].copy()
    roi = next(b for pre, b in src["boxes_by_prefix"].items() if v.name.startswith(pre))
    cap = cv2.VideoCapture(str(v))
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    if not n:
        raise RuntimeError(f"cannot read {v}")
    lag = max(1, int(round(LAG_S * fps)))
    tw["frame_mid"] = (tw.frame_start + tw.frame_end) // 2
    needed = {}
    for r in tw.itertuples():
        needed.setdefault(max(0, r.frame_mid - lag), []).append(("before", r.Index))
        needed.setdefault(r.frame_mid, []).append(("middle", r.Index))
    targets = sorted(needed)
    images, res = {}, {}
    f, i = 0, 0
    # read in one go (fast grab, decode only the useful frames)
    while i < len(targets) and cap.grab():
        if f == targets[i]:
            ok, img = cap.retrieve()
            for what, k in needed[f]:
                if what == "before":
                    images[k] = img
                elif k in images and ok:
                    r = tw.loc[k]
                    res[k] = shape(images.pop(k), img, int(roi[0] + r.x), int(roi[1] + r.y))
            i += 1
        f += 1
    cap.release()
    tw["n_blobs"] = [res.get(k, (np.nan,) * 3)[0] for k in tw.index]
    tw["max_elong"] = [res.get(k, (np.nan,) * 3)[1] for k in tw.index]
    tw["moving_area_px"] = [res.get(k, (np.nan,) * 3)[2] for k in tw.index]
    rule = C.MITE_SHAPE
    tw["mite_shape"] = (tw.n_blobs <= rule["max_blobs"]) & (tw.max_elong < rule["max_elongation"])
    out.parent.mkdir(parents=True, exist_ok=True)
    tw[["frame_start", "frame_end", "frame_mid", "n_blobs", "max_elong", "moving_area_px", "mite_shape"]] \
        .to_csv(out.with_suffix(".tmp"), index=False)
    out.with_suffix(".tmp").replace(out)
    return f"{v.name}: {len(tw)} twitches, {100 * tw.mite_shape.mean():.0f} % mite-shaped"


def main():
    vids = [(s, v) for s, v in all_videos() if s["view"] == "bottom" and (R / v.stem / "events.csv").exists()]
    with ProcessPoolExecutor(C.WORKERS) as ex:
        for i, msg in enumerate(ex.map(one, vids), 1):
            print(f"  [{i}/{len(vids)}] {msg}", flush=True)
    # columns added to the events of part C
    f = OUT / "events.csv"
    if not f.exists():
        sys.exit("results/C_bottom/events.csv missing: run c1_legs first")
    ev = pd.read_csv(f)
    for c in ("n_blobs", "max_elong", "moving_area_px", "mite_shape"):
        if c in ev:
            ev = ev.drop(columns=c)
    shapes = pd.concat([pd.read_csv(OUT / "twitch_shape" / (v.stem + ".csv")).assign(video=v.name) for _, v in vids])
    ev = ev.merge(shapes[["video", "frame_start", "n_blobs", "max_elong", "moving_area_px", "mite_shape"]],
                  on=["video", "frame_start"], how="left")
    ev["mite_shape"] = ev.mite_shape.fillna(False).astype(bool)
    ev.to_csv(f, index=False)
    tw = ev[ev.type == "twitch"]
    print("\nTwitches removed as mite-shaped, per animal:")
    print(tw.groupby("animal").mite_shape.agg(twitches="size", mite_shaped="sum", percent=lambda x: round(100 * x.mean(), 1)).to_string())


if __name__ == "__main__":
    main()
