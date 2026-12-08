"""Part C: leg twitches, bottom view, mites removed.

Runs the leg-twitch pipeline (config.LEGS_PIPELINE) only where something is missing:
  step 1  (frame-by-frame measures)              if measures.parquet is missing
  step 2  (thresholds, states, events)           if thresholds.json is missing
  step 1b (mites: tracks removed)                if mites.parquet is missing, then step 2 again
  steps 4 and 5 (analyses of the pipeline)       always (fast)
  step 3  (control videos)                       if events.csv is newer than the montage
The mites that do not walk are removed here by part C2 (not by step 2b of the pipeline).
Then takes the results over with animal_N and real time, in results/C_bottom/:
  events.csv       one leg event per row (twitch / movement), x, y in the image
  rest_bouts.csv   rest bouts (>= 60 s without moving), number of twitches, longest silence
  check_videos.txt CHECK: the list of the montage videos to watch
"""
import os
import subprocess
import sys

import pandas as pd

from common import C, ahead_h, all_videos

P = C.LEGS_PIPELINE
R = P / "results"
OUT = C.RESULTS / "C_bottom"


def step(script, *args):
    print(f"--- {script} {' '.join(args)}", flush=True)
    r = subprocess.run([str(C.PY), "-u", script, *args], cwd=str(P), env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    if r.returncode:
        sys.exit(f"ERROR in {script} {' '.join(args)}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    vids = [(s, v) for s, v in all_videos() if s["view"] == "bottom"]
    missing = lambda f: [v.stem for s, v in vids if not (R / v.stem / f).exists()]
    if missing("measures.parquet"):
        step("step1_measure.py", "--videos", *missing("measures.parquet"))
    if missing("thresholds.json"):
        step("step2_states.py", "--videos", *missing("thresholds.json"))
    # NO_STEP1B=1 : do not run step 1b (walking mites); the videos without mites.parquet keep their states
    # without this correction (the shape filter still applies) and have no control videos
    no_1b = bool(os.environ.get("NO_STEP1B"))
    m = [] if no_1b else missing("mites.parquet")
    if m:
        step("step1b_mites.py", "--videos", *m)
        step("step2_states.py", "--videos", *m)
    step("step4_analysis.py")
    step("step5_phases.py")
    check = []
    for s, v in vids:
        d = R / v.stem
        if no_1b and not (d / "mites.parquet").exists():
            print(f"{v.stem}: no step 1b (NO_STEP1B), no check videos", flush=True)
            continue
        for opt, name in (("--montage", "montage_*_twitches.mp4"), ("--mites", "montage_*_removed_mites.mp4")):
            ex = sorted((d / "videos").glob(name))
            # NO_CHECK_VIDEOS=1 : no new control videos (saves time; to be made later)
            if os.environ.get("NO_CHECK_VIDEOS"):
                check += [f"{f}  (may be out of date)" for f in ex] or [f"{v.stem}: {name} not made yet"]
                continue
            if not ex or ex[0].stat().st_mtime < (d / "events.csv").stat().st_mtime:
                for f in ex:
                    f.unlink()
                step("step3_video.py", "--video", v.stem, opt, "20", "--speed", "0.5")
            check += [str(f) for f in sorted((d / "videos").glob(name))]
    # taken over: animal_N, real time
    ev, rb = [], []
    for s, v in vids:
        d = R / v.stem
        a = next(an for pre, an in s["prefixes"].items() if v.name.startswith(pre))
        shift = pd.Timedelta(hours=ahead_h(s, v))
        e = pd.read_csv(d / "events.csv", parse_dates=["start"])
        e.insert(0, "animal", a); e.insert(1, "source", s["name"]); e.insert(2, "video", v.name)
        e["start"] = e.start - shift
        ev.append(e[["animal", "source", "video", "start", "duration_s", "type", "peak_px", "x", "y", "frame_start", "frame_end"]])
        b = pd.read_csv(d / "rest_bouts.csv", parse_dates=["start", "end"])
        b.insert(0, "animal", a); b.insert(1, "source", s["name"]); b.insert(2, "video", v.name)
        b["start"], b["end"] = b.start - shift, b.end - shift
        rb.append(b.drop(columns=[c for c in ("day", "day_fraction") if c in b]))   # day recomputed in part D
    ev, rb = pd.concat(ev), pd.concat(rb)
    ev.to_csv(OUT / "events.csv", index=False)
    rb.to_csv(OUT / "rest_bouts.csv", index=False)
    (OUT / "check_videos.txt").write_text(
        "Montage videos to check (half speed). Twitches: the orange box must be on a leg or an antenna that moves.\n"
        "Removed mites: each clip must show a mite (small round light spot), not a leg.\n\n" + "\n".join(check),
        encoding="utf-8")
    print("\nPer animal:")
    print(ev.groupby(["animal", "type"]).size().unstack(fill_value=0).to_string())
    print(rb.groupby("animal").agg(rest_bouts=("rest_bout", "size"), rest_h=("duration_s", lambda x: x.sum() / 3600),
                                   twitches_in_rest=("n_twitches", "sum")).round(1).to_string())
    print(f"\nCheck the videos listed in {OUT / 'check_videos.txt'}")


if __name__ == "__main__":
    main()
