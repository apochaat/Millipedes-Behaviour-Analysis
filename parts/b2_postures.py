"""Part B2: posture of each animal every 10 s, top view (classifier, version 2).

Each box is cropped, reduced like the training photos (256 px, JPEG 80), described by MobileNetV3-Small
(mean of 4 rotations) and classified: Curling / Non-curling / Intermediate / No millipede, or Unknown if the
most likely class is below config.POSTURE_THRESHOLD.

Outputs in results/B_top/:
  posture/<video>.csv          time (real time), animal, label, top_prob, p_<class>
  posture_samples/<video>/     a few images per animal and per predicted class
  check_posture_<source>.jpg   CHECK: one row per predicted class, images drawn at random
A video already done is skipped. Run with the Python that has torch (config.PY_TORCH).
The classifier module (curl_classifier_claude.py) comes from the arousal-threshold project (config.CLASSIFIER).
"""
import random
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

from common import C, active_boxes, all_videos, boxes, clock, video_start

sys.path.insert(0, str(C.CLASSIFIER))
OUT = C.RESULTS / "B_top"
PER_CLASS = 4          # images kept per video, animal and predicted class
WORKERS, THREADS = 3, 3


def one(arg):
    src, v = arg
    out = OUT / "posture" / (v.stem + ".csv")
    if out.exists():
        return f"{v.name}: already done"
    import joblib
    import torch
    import curl_classifier_claude as CC
    torch.set_num_threads(THREADS)
    cv2.setNumThreads(1)
    m = joblib.load(C.DATA / src["posture_model"] if "posture_model" in src else C.POSTURE_MODEL)
    enc = CC.Encoder("cuda" if torch.cuda.is_available() else "cpu")   # graphics card if possible
    assert enc.id == m["encoder_id"]
    cap = cv2.VideoCapture(str(v))
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    if not n:                                       # disk unplugged: write nothing
        raise RuntimeError(f"cannot read {v}")
    cap.release()
    times = clock(src, v, n, fps)
    t0cam = video_start(v.name)
    lst = boxes(src, v)
    step = int(round(C.POSTURE_STEP_S * fps))
    targets = list(range(step // 2, n, step))
    rng = random.Random(v.name)
    seen, kept = {}, {}
    rows, buffer = [], []

    def flush():
        if not buffer:
            return
        P = m["classifier"].predict_proba(enc([c for *_, c in buffer]))
        for (f, a, crop), p in zip(buffer, P):
            b = int(np.argmax(p))
            lab = str(m["classes"][b]) if p[b] >= C.POSTURE_THRESHOLD else "Unknown"
            rows.append(dict(time=times[f], animal=a, label=lab, top_prob=round(float(p[b]), 3),
                             **{"p_" + str(c): round(float(x), 3) for c, x in zip(m["classes"], p)}))
            k = (a, lab)                                   # random sample (reservoir)
            seen[k] = seen.get(k, 0) + 1
            g = kept.setdefault(k, [])
            if len(g) < PER_CLASS:
                g.append((times[f], crop))
            elif rng.random() < PER_CLASS / seen[k]:
                g[rng.randrange(PER_CLASS)] = (times[f], crop)
        buffer.clear()

    for f, img in CC.read_frames(str(v), targets, every_pct=101):
        if img is None:
            continue
        for a, (x, y, w, h) in active_boxes(lst, t0cam + pd.Timedelta(seconds=f / fps)):
            buffer.append((f, a, CC.reduce_crop(img[y:y + h, x:x + w], m["image_max_side"], m["jpeg_quality"])))
        if len(buffer) >= 48:
            flush()
    flush()
    d = OUT / "posture_samples" / v.stem
    d.mkdir(parents=True, exist_ok=True)
    for (a, lab), g in kept.items():
        for t, crop in g:
            cv2.imwrite(str(d / f"{lab}__{a}__{pd.Timestamp(t):%Y%m%d-%H%M%S}.jpg"), crop)
    df = pd.DataFrame(rows)
    tmp = out.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(out)
    return f"{v.name}: {len(df)} postures; " + ", ".join(f"{k} {100 * c:.0f}%" for k, c in
                                                         df.label.value_counts(normalize=True).items())


def contact_sheet(src, vids):
    """One row per predicted class, 10 images drawn at random among all the videos of the source."""
    rng = random.Random(1)
    rows = []
    for lab in ["Non-curling", "Curling", "Intermediate", "No millipede", "Unknown"]:
        fs = [p for v in vids for p in (OUT / "posture_samples" / v.stem).glob(f"{lab}__*.jpg")]
        fs = rng.sample(fs, min(10, len(fs)))
        cells = []
        for p in fs:
            im = cv2.imread(str(p))
            s = 170 / max(im.shape[:2])
            im = cv2.resize(im, (round(im.shape[1] * s), round(im.shape[0] * s)))
            cell = np.full((200, 180, 3), 255, np.uint8)
            cell[:im.shape[0], :im.shape[1]] = im
            _, a, t = p.stem.split("__")
            cv2.putText(cell, f"{a} {t[4:6]}/{t[6:8]} {t[9:11]}:{t[11:13]}", (2, 192), 0, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
            cells.append(cell)
        cells += [np.full((200, 180, 3), 255, np.uint8)] * (10 - len(cells))
        title = np.full((200, 150, 3), 255, np.uint8)
        cv2.putText(title, lab, (4, 100), 0, 0.55, (0, 0, 200), 2, cv2.LINE_AA)
        rows.append(np.hstack([title] + cells))
    head = np.full((40, rows[0].shape[1], 3), 255, np.uint8)
    cv2.putText(head, f"{src['name']}: predicted posture (one row per class, random examples). Is each row right?",
                (6, 28), 0, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(str(OUT / f"check_posture_{src['name']}.jpg"), np.vstack([head] + rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    (OUT / "posture").mkdir(parents=True, exist_ok=True)
    everything = [(s, v) for s, v in all_videos() if s["view"] == "top"]
    print(f"{len(everything)} top-view videos; {WORKERS} at a time", flush=True)
    with ProcessPoolExecutor(WORKERS) as ex:
        for i, msg in enumerate(ex.map(one, everything), 1):
            print(f"  [{i}/{len(everything)}] {msg}", flush=True)
    for src in C.SOURCES:
        vids = [v for s, v in everything if s is src]
        if vids:
            contact_sheet(src, vids)
    tab = []
    for s, v in everything:
        d = pd.read_csv(OUT / "posture" / (v.stem + ".csv"))
        d["source"] = s["name"]
        tab.append(d[["source", "animal", "label"]])
    tab = pd.concat(tab)
    print("\n% of 10-s points per predicted posture:")
    print((100 * pd.crosstab([tab.source, tab.animal], tab.label, normalize="index")).round(1).to_string())
    print(f"\nCheck the images {OUT}/check_posture_<source>.jpg")


if __name__ == "__main__":
    main()
