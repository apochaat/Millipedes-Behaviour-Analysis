"""Scoring the coil direction by hand (run by: python run.py score).

Shows, in random order (animals, days and nights mixed), the photo of each point to score.
Direction seen from above: follow the body from the HEAD (centre) to the TAIL (outside).
Keys: 1 or R = clockwise, 2 or L = counterclockwise, 3 = unclear, 4 = not coiled (posture error / no
animal); C = curled posture, I = intermediate (before the direction key, otherwise the model's one);
SPACE = skip, B = back, ESC = stop. Saved after each answer: run again to continue.
"""
import random
from datetime import datetime

import cv2
import numpy as np
import pandas as pd

from common import C

OUT = C.RESULTS / "B_top" / "coil"
DIRECTION = {ord("1"): "clockwise", ord("r"): "clockwise", ord("R"): "clockwise",
             ord("2"): "counterclockwise", ord("l"): "counterclockwise", ord("L"): "counterclockwise",
             ord("3"): "unclear", ord("4"): "not coiled"}


def screen(img, lines):
    s = min(640 / img.shape[0], 900 / img.shape[1], 3.0)
    img = cv2.resize(img, None, fx=s, fy=s)
    W = max(900, img.shape[1] + 20)
    c = np.full((img.shape[0] + 134, W, 3), 25, np.uint8)
    x0 = (W - img.shape[1]) // 2
    c[134:, x0:x0 + img.shape[1]] = img
    for k, (t, col) in enumerate(lines):
        cv2.putText(c, t, (12, 24 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
    return c


def main():
    pts = pd.read_csv(OUT / "points.csv")
    sc = pd.read_csv(OUT / "scores.csv")
    scores = {r.point_id: r._asdict() for r in sc.itertuples(index=False)}
    todo = [r for r in pts[pts.to_score].itertuples(index=False)
            if r.point_id not in scores and (OUT / "photos" / f"{r.point_id}.jpg").exists()]
    random.Random(1).shuffle(todo)
    total = int(pts.to_score.sum())

    def save():
        pd.DataFrame(list(scores.values()), columns=["point_id", "direction", "posture", "scored_at"]) \
            .to_csv(OUT / "scores.csv", index=False)

    print(f"{len(todo)} points to score. ESC to stop; run 'python run.py score' again to continue.")
    win, hist, i, posture = "COIL DIRECTION", [], 0, None
    if todo:
        cv2.namedWindow(win)
    while i < len(todo):
        r = todo[i]
        posture = posture or r.posture_model
        corr = "" if posture == r.posture_model else "  (corrected)"
        lines = [(f"{r.animal} | {r.time[:16]} (real time) | {i + 1}/{len(todo)} | TOP camera ({r.source})",
                  (235, 235, 235)),
                 (f"posture: {posture.upper()}{corr}      C = curled   I = intermediate", (90, 220, 255)),
                 ("follow the body from the HEAD (centre) to the TAIL (outside): it turns ...", (235, 235, 235)),
                 ("1/R clockwise   2/L counterclockwise   3 unclear   4 not coiled   SPACE skip   B back   ESC quit",
                  (235, 235, 235))]
        cv2.imshow(win, screen(cv2.imread(str(OUT / "photos" / f"{r.point_id}.jpg")), lines))
        k = cv2.waitKeyEx(0)
        if k < 0 or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        c = k & 0xFF
        if c in (27, ord("q"), ord("Q")):
            break
        if c in (ord("c"), ord("C")):
            posture = "Curling"; continue
        if c in (ord("i"), ord("I")):
            posture = "Intermediate"; continue
        if c in (ord("b"), ord("B")):
            if hist:
                i = hist.pop(); scores.pop(todo[i].point_id, None); save(); posture = None
            continue
        if c == 32:
            i, posture = i + 1, None; continue
        s = DIRECTION.get(c)
        if s is None:
            continue
        scores[r.point_id] = dict(point_id=r.point_id, direction=s, posture="" if s == "not coiled" else posture,
                                  scored_at=f"{datetime.now():%Y-%m-%d %H:%M:%S}")
        save()
        hist.append(i)
        i, posture = i + 1, None
    cv2.destroyAllWindows()
    left = sum(p not in scores for p in pts[pts.to_score].point_id)
    print(f"Scored: {total - left} / {total} points to score ({left} left).")


if __name__ == "__main__":
    main()
