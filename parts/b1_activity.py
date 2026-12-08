"""Part B1: activity of each animal, top view, one value per second.

Method (the one of the arousal and baseline analyses, unchanged): image reduced to 960 x 540, grey, 5 x 5 blur;
one image per second, compared with the one taken 2 s before; the median of the difference in the box is
removed (lighting changes); changed_px = number of pixels of the box that changed by more than 12 levels.
The time stamp written by the camera (config.TIMESTAMP_BOX) is masked.

Output: results/B_top/activity/<video>.csv (time = real time, then one changed_px column per animal;
empty when the box of the animal is not valid at that time). A video already done is skipped.
"""
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

from common import C, active_boxes, all_videos, boxes, clock, video_start

OUT = C.RESULTS / "B_top" / "activity"
STEP_S, LAG_S, THRESHOLD = 1, 2, 12


def one(arg):
    src, v = arg
    out = OUT / (v.stem + ".csv")
    if out.exists():
        return f"{v.name}: already done"
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(v))
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    if not n:                                       # disk unplugged: write nothing
        raise RuntimeError(f"cannot read {v}")
    times = clock(src, v, n, fps)
    t0cam = video_start(v.name)
    lst = boxes(src, v)
    animals = sorted({a for a, *_ in lst})
    x, y, w, h = C.TIMESTAMP_BOX
    step, lag = int(round(STEP_S * fps)), int(round(LAG_S / STEP_S))
    hist, rows, f = [], [], 0
    while cap.grab():
        if f % step == 0:
            ok, img = cap.retrieve()
            if not ok:
                break
            img[y:y + h, x:x + w] = 0
            g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA),
                                              cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.int16)
            hist.append(g)
            row = dict(time=times[min(f, n - 1)])
            if len(hist) > lag:
                before = hist.pop(0)
                tcam = t0cam + pd.Timedelta(seconds=f / fps)
                for a, (bx, by, bw, bh) in active_boxes(lst, tcam):
                    sl = np.s_[by // 2:(by + bh) // 2, bx // 2:(bx + bw) // 2]
                    d = g[sl] - before[sl]
                    row[a] = int((np.abs(d - np.median(d)) > THRESHOLD).sum())
            rows.append(row)
        f += 1
    cap.release()
    df = pd.DataFrame(rows).reindex(columns=["time"] + animals)
    tmp = out.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(out)
    return f"{v.name}: {f} frames, {len(df)} seconds"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    everything = [(s, v) for s, v in all_videos() if s["view"] == "top"]
    done = sum((OUT / (v.stem + ".csv")).exists() for _, v in everything)
    print(f"{len(everything)} top-view videos, {done} already done; one worker per video ({C.WORKERS} at a time)", flush=True)
    with ProcessPoolExecutor(C.WORKERS) as ex:
        for i, msg in enumerate(ex.map(one, everything), 1):
            print(f"  [{i}/{len(everything)}] {msg}", flush=True)


if __name__ == "__main__":
    main()
