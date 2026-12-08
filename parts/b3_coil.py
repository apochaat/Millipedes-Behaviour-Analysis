"""Part B3: points to score for the coil direction (clockwise / counterclockwise), top view.

1. A grid of points every config.COIL_STEP_MIN minutes, in real time (:00, :10 ...), for each animal of each
   top-view video. At the point, the posture is the one of the classifier (B2, image less than 6 s away).
2. A point is to be scored if the animal is Curling or Intermediate there.
3. The scores already made on the baseline (coil_baseline, 04/12) are taken over (same animal, less than 1 min).
4. A photo of the box (full resolution) is extracted for each point still to be scored.

Then:  python run.py score   (scoring window, resumes where you stopped)

Outputs in results/B_top/coil/: points.csv (every point of the grid with the posture of the model),
scores.csv (the scores: taken over + yours), photos/<point>.jpg
"""
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta

import cv2
import numpy as np
import pandas as pd

from common import C, active_boxes, all_videos, boxes, clock, video_start

OUT = C.RESULTS / "B_top" / "coil"
COILED = ("Curling", "Intermediate")


def grid(src, v):
    """Grid points for one video: animal, real time, posture of the model, frame."""
    post = pd.read_csv(C.RESULTS / "B_top" / "posture" / (v.stem + ".csv"), parse_dates=["time"])
    cap = cv2.VideoCapture(str(v))
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    times = clock(src, v, n, fps)
    t0, t1 = pd.Timestamp(times[0]), pd.Timestamp(times[-1])
    pts = pd.date_range(t0.ceil(f"{C.COIL_STEP_MIN}min"), t1, freq=f"{C.COIL_STEP_MIN}min")
    rows = []
    for a, g in post.groupby("animal"):
        g = g.sort_values("time")
        i = np.searchsorted(g.time.values, pts.values)
        for t, k in zip(pts, i):
            near = [j for j in (k - 1, k) if 0 <= j < len(g)]
            if not near:
                continue
            j = min(near, key=lambda j: abs(g.time.iloc[j] - t))
            if abs(g.time.iloc[j] - t) > pd.Timedelta(seconds=6):
                continue
            f = int(np.clip(np.searchsorted(times, np.datetime64(t)), 0, n - 1))
            rows.append(dict(point_id=f"{a}_{t:%Y%m%d-%H%M}", animal=a, source=src["name"], time=t,
                             posture_model=g.label.iloc[j], video=v.name, frame=f))
    return rows


def old_scores():
    """Scores of coil_baseline -> animal_N and real time."""
    A = C.OLD_SCORES
    p = pd.read_csv(A["folder"] / "points.csv", parse_dates=["datetime"])
    s = pd.read_csv(A["folder"] / "scores.csv")
    src = next(x for x in C.SOURCES if x["name"] == A["source"])
    d = s.merge(p[["point_id", "id", "datetime"]], on="point_id")
    d["animal"] = d.id.map(A["roi_animal"])
    d["time"] = d.datetime - pd.Timedelta(hours=src.get("ahead_h", 0))
    return d[["animal", "time", "direction", "posture", "scored_at"]]


def photos(arg):
    src, v, pts = arg
    cap = cv2.VideoCapture(str(v))
    fps = cap.get(cv2.CAP_PROP_FPS)
    lst, t0cam = boxes(src, v), video_start(v.name)
    for f, rows in pts.groupby("frame"):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, img = cap.read()
        if not ok:
            continue
        active = dict(active_boxes(lst, t0cam + timedelta(seconds=f / fps)))
        for _, r in rows.iterrows():
            if r.animal in active:
                x, y, w, h = active[r.animal]
                cv2.imwrite(str(OUT / "photos" / f"{r.point_id}.jpg"), img[y:y + h, x:x + w], [cv2.IMWRITE_JPEG_QUALITY, 90])
    cap.release()
    return len(pts)


def main():
    (OUT / "photos").mkdir(parents=True, exist_ok=True)
    everything = [(s, v) for s, v in all_videos() if s["view"] == "top" and s.get("coil_direction", True)]
    pts = pd.DataFrame([r for s, v in everything for r in grid(s, v)])
    pts = pts.sort_values(["point_id", "frame"]).drop_duplicates("point_id")     # overlapping videos
    # scores taken over
    sc = pd.read_csv(OUT / "scores.csv") if (OUT / "scores.csv").exists() else \
        pd.DataFrame(columns=["point_id", "direction", "posture", "scored_at"])
    old = old_scores()
    taken = 0
    for _, o in old.iterrows():
        c = pts[(pts.animal == o.animal) & ((pts.time - o.time).abs() < pd.Timedelta("1min"))]
        if len(c) and c.point_id.iloc[0] not in set(sc.point_id):
            sc.loc[len(sc)] = [c.point_id.iloc[0], o.direction, o.posture, f"{o.scored_at} (coil_baseline)"]
            taken += 1
    sc.to_csv(OUT / "scores.csv", index=False)
    pts["to_score"] = pts.posture_model.isin(COILED) & ~pts.point_id.isin(sc.point_id)
    pts.to_csv(OUT / "points.csv", index=False)
    # photos of the points to score
    todo = pts[pts.to_score & ~pts.point_id.apply(lambda p: (OUT / "photos" / f"{p}.jpg").exists())]
    work = [(s, v, todo[todo.video == v.name]) for s, v in everything if (todo.video == v.name).any()]
    with ProcessPoolExecutor(C.WORKERS) as ex:
        list(ex.map(photos, work))
    # summary
    pts["coiled_model"] = pts.posture_model.isin(COILED)
    pts["scored"] = pts.point_id.isin(sc.point_id)
    print(f"Grid every {C.COIL_STEP_MIN} min: {len(pts)} points; {taken} scores taken over from coil_baseline\n")
    print(pts.groupby(["source", "animal"]).agg(points=("point_id", "size"), coiled_by_model=("coiled_model", "sum"),
                                                scored=("scored", "sum"), to_score=("to_score", "sum")).to_string())
    print(f"\nTo score: {int(pts.to_score.sum())} points  ->  python run.py score")


if __name__ == "__main__":
    main()
