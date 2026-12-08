"""Shared tools: list of the videos of every source, animals and boxes of each video."""
import json
import os
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

DATE = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})-(\d{3})")


def video_start(name):
    """Start time written in the file name."""
    m = DATE.search(name)
    if not m:
        return None
    d, h, mi, s, ms = m.groups()
    return datetime.strptime(f"{d} {h}:{mi}:{s}.{ms}", "%Y-%m-%d %H:%M:%S.%f")


def ahead_h(source, video):
    """How far the camera clock is ahead of real time (hours), see config.DAY."""
    a = source.get("ahead_h", 0)
    if isinstance(a, dict):
        name = Path(video).name
        return next((v for pre, v in a.items() if name.startswith(pre)), 0)
    return a


def real_start(source, video):
    """Real time of the start of the video (time of the file name minus the camera advance)."""
    return video_start(Path(video).name) - timedelta(hours=ahead_h(source, video))


def clock(source, video, n, fps):
    """REAL time (datetime64[ms]) of each of the n frames: _Timers.txt file if it exists (baseline),
    otherwise time of the file name + frame / fps; then the camera advance is removed."""
    import numpy as np
    import pandas as pd
    video = Path(video)
    tf = video.with_name(video.stem + "_Timers.txt")
    t = None
    if tf.exists():
        ts = [m.group(1) for m in (re.search(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}\.\d+)", l)
                                   for l in tf.open(encoding="utf-8", errors="ignore")) if m]
        if ts:
            t = pd.to_datetime(pd.Series(ts), format="%Y-%m-%d_%H-%M-%S.%f").to_numpy("datetime64[ms]")
            if len(t) >= n:
                t = t[:n]
            else:
                t = np.concatenate([t, t[-1] + (np.arange(1, n - len(t) + 1) * 1000 / fps).astype("timedelta64[ms]")])
    if t is None:
        t0 = np.datetime64(video_start(video.name), "ms")
        t = t0 + (np.arange(n) * 1000 / fps).astype("timedelta64[ms]")
    return t - np.timedelta64(int(round(ahead_h(source, video) * 3600)), "s")


def active_boxes(lst, t_camera):
    """Boxes [(animal, b)] valid at camera time t_camera (datetime), among boxes(...)."""
    return [(a, b) for a, b, fr, un in lst if (fr is None or t_camera >= fr) and (un is None or t_camera < un)]


def videos(source):
    """Videos of a source, sorted by start time."""
    vs = [p for p in Path(source["folder"]).glob(source["pattern"])]
    return sorted(vs, key=lambda p: video_start(p.name) or datetime.min)


def boxes(source, video):
    """[(animal, [x, y, w, h], from, until)] for this video. from / until = limits of the sequence (None = all)."""
    name = Path(video).name
    if "boxes" in source:
        return [(a, b, None, None) for a, b in source["boxes"].items()]
    if "boxes_by_prefix" in source:
        for pre, b in source["boxes_by_prefix"].items():
            if name.startswith(pre):
                return [(source["prefixes"][pre], b, None, None)]
        return []
    if "boxes_json" in source:
        # keys "video_YYYY-MM-DD_HHhMM", possibly "_until_HHhMM" / "_from_HHhMM"
        d = json.loads((C.DATA / source["boxes_json"]).read_text())
        t0 = video_start(name)
        key = f"video_{t0:%Y-%m-%d}_{t0:%H}h{t0:%M}"
        out = []
        for k, rois in d.items():
            if not k.startswith(key):
                continue
            fr = un = None
            m = re.search(r"_(until|from)_(\d{2})h(\d{2})", k)
            if m:
                t = t0.replace(hour=int(m.group(2)), minute=int(m.group(3)), second=0, microsecond=0)
                if t < t0:
                    t += timedelta(days=1)
                fr, un = (None, t) if m.group(1) == "until" else (t, None)
            for roi, b in rois.items():
                out.append((source["roi_animal"][roi], b, fr, un))
        return out
    return []


def all_videos():
    """[(source, path)] for every source of config.SOURCES."""
    # SKIP_SOURCES=source1,source2 : sources left aside (e.g. partial report while a computation is running)
    skip = [x for x in os.environ.get("SKIP_SOURCES", "").split(",") if x]
    out = [(s, v) for s in C.SOURCES if s["name"] not in skip for v in videos(s)]
    # ONLY_STEP1B=1 : intermediate report, only the bottom videos already through step 1b (walking mites),
    # to keep the same method for every animal
    if os.environ.get("ONLY_STEP1B"):
        out = [(s, v) for s, v in out
               if s["view"] != "bottom" or (C.LEGS_PIPELINE / "results" / v.stem / "mites.parquet").exists()]
    return out
