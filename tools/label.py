"""Images to label by hand, to train / check the classifiers.

    python tools\\label.py posture      postures of the December top-view videos (new framing)
    python tools\\label.py posture2     200 more December postures (another draw)
    python tools\\label.py recheck      postures to re-check blind (disagreements with the model)
    python tools\\label.py legs         zooms on detected twitches: leg / mite / other
    python tools\\label.py mites        bottom-view photos: draw a box around each mite with the mouse

The first time, the images are drawn at random and extracted from the videos (a few minutes). Then a window
shows them one by one. Each answer is saved at once: ESC to stop, run the same command again to continue.
B = back, SPACE = skip.

Images and labels: data/labelling/<task>/ (labels.csv; boxes.csv for the mites)
"""
import random
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "parts"))
from common import C, active_boxes, all_videos, boxes, clock, video_start  # noqa: E402

N_POSTURE = 200          # posture images (half per December camera)
N_LEGS = 150             # twitches to look at

POSTURE_KEYS = {"1": "Curling", "2": "Non-curling", "3": "Intermediate", "4": "No millipede", "5": "Unsure"}
TASKS = {
    "posture": dict(keys=POSTURE_KEYS,
                    help="1 Curled   2 Non-curled   3 Intermediate   4 No millipede   5 Unsure   SPACE skip   B back   ESC quit"),
    "posture2": dict(keys=POSTURE_KEYS,
                     help="1 Curled   2 Non-curled   3 Intermediate   4 No millipede   5 Unsure   SPACE skip   B back   ESC quit"),
    "recheck": dict(keys=POSTURE_KEYS,
                    help="Re-check (blind): 1 Curled  2 Non-curled  3 Intermediate  4 No millipede  5 Unsure  B back  ESC quit"),
    "legs": dict(keys={"1": "leg or antenna", "2": "mite", "3": "other (body, debris, noise)", "4": "unclear"},
                 help="1 leg / antenna   2 MITE   3 other (body, debris, noise)   4 unclear   SPACE skip   B back   ESC quit"),
}


def prepare_posture(d, seed=5, already=()):
    """already: names of images already drawn (previous series), not to be taken again."""
    rng = random.Random(seed)
    src = next(s for s in C.SOURCES if s["name"] == "top_dec")
    vids = [v for s, v in all_videos() if s is src]
    rows = []
    for pre in src["prefixes"]:
        vs = [v for v in vids if v.name.startswith(pre)]
        infos = []
        for v in vs:
            cap = cv2.VideoCapture(str(v))
            infos.append((v, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)))
            cap.release()
        tot = sum(n for _, n, _ in infos)
        # draw stratified in time: one image at random in each equal slice
        k = N_POSTURE // len(src["prefixes"])
        targets = sorted(int((j + rng.random()) * tot / k) for j in range(k))
        print(f"  {pre}: extracting {k} images from {len(vs)} videos ...", flush=True)
        base = 0
        for v, n, fps in infos:
            fs = [c - base for c in targets if base <= c < base + n]
            base += n
            if not fs:
                continue
            cap = cv2.VideoCapture(str(v))
            times = clock(src, v, n, fps)
            for f in fs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                ok, img = cap.read()
                if not ok:
                    continue
                for a, (x, y, w, h) in active_boxes(boxes(src, v), video_start(v.name)):
                    name = f"{a}_{pd.Timestamp(times[f]):%Y%m%d-%H%M%S}.jpg"
                    if name in already:
                        continue
                    cv2.imwrite(str(d / name), img[y:y + h, x:x + w], [cv2.IMWRITE_JPEG_QUALITY, 92])
                    rows.append(dict(image=name, animal=a, video=v.name, frame=f, time=pd.Timestamp(times[f])))
            cap.release()
    rng.shuffle(rows)
    return pd.DataFrame(rows)


def prepare_legs(d):
    rng = random.Random(6)
    R = C.LEGS_PIPELINE / "results"
    src = next(s for s in C.SOURCES if s["name"] == "bottom_nov")
    vids = [v for s, v in all_videos() if s is src]
    rows = []
    per_video = N_LEGS // len(vids) + 1
    for v in vids:
        r = R / v.stem
        ev = pd.read_csv(r / "events.csv")
        tw = ev[ev.type == "twitch"]
        tw = tw.sample(min(per_video, len(tw)), random_state=rng.randrange(10 ** 6))
        roi = next(b for pre, b in src["boxes_by_prefix"].items() if v.name.startswith(pre))
        a = src["prefixes"][next(p for p in src["prefixes"] if v.name.startswith(p))]
        print(f"  {v.name}: {len(tw)} twitches", flush=True)
        cap = cv2.VideoCapture(str(v))
        fps = cap.get(cv2.CAP_PROP_FPS)
        lag = max(1, int(round(0.2 * fps)))
        for e in tw.sort_values("frame_start").itertuples():
            f = int((e.frame_start + e.frame_end) // 2)
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, f - lag))
            ok0, im0 = cap.read()
            for _ in range(lag - 1):
                cap.grab()
            ok1, im1 = cap.read()
            if not (ok0 and ok1):
                continue
            X, Y = int(roi[0] + e.x), int(roi[1] + e.y)        # x, y of the events: inside the ROI
            g0 = cv2.GaussianBlur(cv2.cvtColor(im0, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.int16)
            g1 = cv2.GaussianBlur(cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.int16)
            moving = np.abs(g1 - g0) > 12
            name = f"{a}_{v.stem[:5]}_{f}.jpg"
            cv2.imwrite(str(d / name), panel(im1, moving, X, Y), [cv2.IMWRITE_JPEG_QUALITY, 92])
            rows.append(dict(image=name, animal=a, video=v.name, frame=f, x=X, y=Y, peak_px=e.peak_px,
                             duration_s=e.duration_s))
        cap.release()
    rng.shuffle(rows)
    return pd.DataFrame(rows)


def zoom(img, X, Y, half, size):
    pad = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_CONSTANT, value=0)
    z = pad[Y:Y + 2 * half, X:X + 2 * half]
    return cv2.resize(z, (size, size), interpolation=cv2.INTER_NEAREST if half < 100 else cv2.INTER_AREA)


def panel(img, moving, X, Y):
    """context (400 px around) | raw x3 zoom | same zoom with the moving pixels in red"""
    ctx = zoom(img, X, Y, 200, 360)
    cv2.rectangle(ctx, (180 - 54, 180 - 54), (180 + 54, 180 + 54), (0, 165, 255), 2)
    raw = zoom(img, X, Y, 60, 360)
    red = img.copy()
    red[moving] = (0, 0, 255)
    red = zoom(red, X, Y, 60, 360)
    t = [ctx, raw, red]
    for im, txt in zip(t, ["context (orange = zoom)", "zoom x3", "moving pixels in red"]):
        cv2.putText(im, txt, (6, 20), 0, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(im, txt, (6, 20), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.hstack(t)


N_MITES = 30          # bottom-view images (each cut into 4 quarters) where the mites are boxed


def prepare_mites(d):
    """Random images of the bottom videos; the chamber is cut into 4 quarters shown enlarged."""
    rng = random.Random(7)
    src = next(s for s in C.SOURCES if s["name"] == "bottom_nov")
    vids = [v for s, v in all_videos() if s is src]
    rows = []
    for j in range(N_MITES):
        v = vids[j % len(vids)]
        roi = next(b for pre, b in src["boxes_by_prefix"].items() if v.name.startswith(pre))
        a = src["prefixes"][next(p for p in src["prefixes"] if v.name.startswith(p))]
        cap = cv2.VideoCapture(str(v))
        f = rng.randrange(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        cap.release()
        if not ok:
            continue
        x0, y0, w, h = roi
        for qy in range(2):
            for qx in range(2):
                ox, oy = x0 + qx * w // 2, y0 + qy * h // 2
                name = f"{a}_{v.stem[:5]}_{f}_q{qy}{qx}.jpg"
                cv2.imwrite(str(d / name), img[oy:oy + h // 2, ox:ox + w // 2], [cv2.IMWRITE_JPEG_QUALITY, 95])
                rows.append(dict(image=name, animal=a, video=v.name, frame=f, offset_x=ox, offset_y=oy))
        print(f"  image {j + 1}/{N_MITES}", flush=True)
    return pd.DataFrame(rows)


def box_mites():
    """Drag a rectangle around each mite with the mouse; ENTER = next image."""
    d = C.DATA / "labelling" / "mites"
    d.mkdir(parents=True, exist_ok=True)
    lst = d / "images.csv"
    if not lst.exists():
        print("Preparing the images (first time only) ...", flush=True)
        prepare_mites(d).to_csv(lst, index=False)
    imgs = pd.read_csv(lst)
    fl = d / "boxes.csv"
    cols = ["image", "x", "y", "w", "h", "labelled_at"]
    bx = pd.read_csv(fl) if fl.exists() else pd.DataFrame(columns=cols)
    done = set(bx.image)
    todo = [r for r in imgs.itertuples(index=False) if r.image not in done]
    print(f"{len(imgs)} images, {len(done)} done, {len(todo)} to do. ESC to stop.")
    ZOOM = 1.7
    win = "BOX THE MITES"
    state = dict(boxes=[], start=None, cur=None)

    def mouse(ev, x, y, *_):
        y -= 60                                   # text band at the top of the canvas
        if ev == cv2.EVENT_LBUTTONDOWN:
            state["start"], state["cur"] = (x, y), (x, y)
        elif ev == cv2.EVENT_MOUSEMOVE and state["start"]:
            state["cur"] = (x, y)
        elif ev == cv2.EVENT_LBUTTONUP and state["start"]:
            (a, b), (c, e) = state["start"], (x, y)
            if abs(c - a) > 3 and abs(e - b) > 3:
                state["boxes"].append((min(a, c), min(b, e), abs(c - a), abs(e - b)))
            state["start"] = None

    if todo:
        cv2.namedWindow(win)
        cv2.setMouseCallback(win, mouse)
    i, hist = 0, []
    while i < len(todo):
        r = todo[i]
        img = cv2.resize(cv2.imread(str(d / r.image)), None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)
        state.update(boxes=[], start=None)
        while True:
            c = np.full((img.shape[0] + 60, max(img.shape[1], 1000), 3), 25, np.uint8)
            c[60:, :img.shape[1]] = img
            for (x, y, w, h) in state["boxes"]:
                cv2.rectangle(c, (x, y + 60), (x + w, y + h + 60), (255, 255, 0), 2)
            if state["start"]:
                (a, b), (x, y) = state["start"], state["cur"]
                cv2.rectangle(c, (a, b + 60), (x, y + 60), (0, 255, 255), 1)
            cv2.putText(c, f"{r.animal} | {i + 1}/{len(todo)} | drag a box around EACH mite ({len(state['boxes'])} boxed)",
                        (10, 22), 0, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
            cv2.putText(c, "ENTER = next image (also when there is no mite)   U undo box   B back   ESC quit",
                        (10, 48), 0, 0.55, (90, 220, 255), 1, cv2.LINE_AA)
            cv2.imshow(win, c)
            k = cv2.waitKeyEx(30)
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                k = 27
            if k == -1:
                continue
            k &= 0xFF
            if k == 27:
                break
            if k in (ord("u"), ord("U")) and state["boxes"]:
                state["boxes"].pop()
            elif k in (13, 10, ord("n"), ord("N")):
                t = f"{datetime.now():%Y-%m-%d %H:%M:%S}"
                new = [dict(image=r.image, x=round(x / ZOOM) + r.offset_x, y=round(y / ZOOM) + r.offset_y,
                            w=round(w / ZOOM), h=round(h / ZOOM), labelled_at=t) for x, y, w, h in state["boxes"]] \
                    or [dict(image=r.image, x="", y="", w="", h="", labelled_at=t)]       # none: image seen
                bx = pd.concat([bx, pd.DataFrame(new)], ignore_index=True)
                bx.to_csv(fl, index=False)
                hist.append(i); i += 1
                break
            elif k in (ord("b"), ord("B")) and hist:
                i = hist.pop()
                bx = bx[bx.image != todo[i].image]
                bx.to_csv(fl, index=False)
                break
        if k == 27:
            break
    cv2.destroyAllWindows()
    n = bx[pd.to_numeric(bx.x, errors="coerce").notna()] if len(bx) else bx   # empty rows = image without mite
    print(f"{bx.image.nunique()} images done, {len(n)} mites boxed")


def label(task):
    if task == "mites":
        return box_mites()
    d = C.DATA / "labelling" / task
    d.mkdir(parents=True, exist_ok=True)
    lst = d / "images.csv"
    if not lst.exists():
        print(f"Preparing the {task} images (first time only) ...", flush=True)
        if task == "recheck":
            sys.exit("Nothing to re-check yet (the list is made after training the posture model).")
        if task == "posture2":   # second series: another draw, without the images of the first one
            already = set(pd.read_csv(d.parent / "posture" / "images.csv").image)
            prepare_posture(d, seed=7, already=already).to_csv(lst, index=False)
        else:
            (prepare_posture if task == "posture" else prepare_legs)(d).to_csv(lst, index=False)
    imgs = pd.read_csv(lst)
    fl = d / "labels.csv"
    lab = pd.read_csv(fl) if fl.exists() else pd.DataFrame(columns=["image", "label", "labelled_at"])
    labels = {r.image: r._asdict() for r in lab.itertuples(index=False)}
    todo = [r for r in imgs.itertuples(index=False) if r.image not in labels]
    T = TASKS[task]
    print(f"{len(imgs)} images, {len(labels)} labelled, {len(todo)} to do. ESC to stop.")

    def save():
        pd.DataFrame(list(labels.values()), columns=["image", "label", "labelled_at"]).to_csv(fl, index=False)

    win, hist, i = f"LABEL {task.upper()}", [], 0
    if todo:
        cv2.namedWindow(win)
    while i < len(todo):
        r = todo[i]
        img = cv2.imread(str(d / r.image))
        s = min(700 / img.shape[0], 1100 / img.shape[1], 3.0)
        img = cv2.resize(img, None, fx=s, fy=s)
        W = max(1000, img.shape[1])
        c = np.full((img.shape[0] + 70, W, 3), 25, np.uint8)
        c[70:, :img.shape[1]] = img
        cv2.putText(c, f"{r.animal}  |  {i + 1} / {len(todo)}  ({len(labels)} labelled)", (10, 24), 0, 0.6,
                    (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(c, T["help"], (10, 54), 0, 0.55, (90, 220, 255), 1, cv2.LINE_AA)
        cv2.imshow(win, c)
        k = cv2.waitKeyEx(0)
        if k < 0 or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        ch = chr(k & 0xFF) if (k & 0xFF) < 128 else ""
        if (k & 0xFF) == 27 or ch in "qQ" and ch:
            break
        if ch in ("b", "B"):
            if hist:
                i = hist.pop(); labels.pop(todo[i].image, None); save()
            continue
        if ch == " ":
            i += 1; continue
        if ch in T["keys"]:
            labels[r.image] = dict(image=r.image, label=T["keys"][ch], labelled_at=f"{datetime.now():%Y-%m-%d %H:%M:%S}")
            save(); hist.append(i); i += 1
    cv2.destroyAllWindows()
    print(pd.read_csv(fl).label.value_counts().to_string() if fl.exists() else "no label yet")   # read back from the file


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in list(TASKS) + ["mites"]:
        sys.exit(__doc__)
    label(sys.argv[1])
