"""Millipede analysis: ONE program, in parts, with check points to validate.

    python run.py                  where we are, and what is waiting for your check
    python run.py A                runs part A (then B, C, D)
    python run.py validate A       validates the check of part A (unlocks the next one)
    python run.py cancel A         removes the validation of A (and of what follows)
    python run.py score            score the coil direction by hand (after part B; resumes where you stopped)

A part only starts if the check of the part before is validated. Each part ends by saying what to look at.
All the settings are in config.py.
"""
import json
import os
import subprocess
import sys
from datetime import datetime

import config as C

STATE = C.RESULTS / "validations.json"

# part -> (title, [(script, interpreter)] run in order, what to check)
PARTS = {
    "A": ("Inventory: videos, animals, boxes, day hours",
          [("parts/a_inventory.py", C.PY)],
          "Open results/A_inventory/:\n"
          "  - boxes_<source>.jpg : each box frames ONE whole chamber, with the right animal_N\n"
          "  - light_<source>.png : the big bars (light on / off) fall on the edges of the yellow day bands (07:00-19:00, real time)\n"
          "  - the table printed above: number of videos and hours per source\n"
          "If something is wrong, change config.py and run A again."),
    "B": ("Top view: activity, posture, coil direction",
          [("parts/b1_activity.py", C.PY), ("parts/b2_postures.py", C.PY_TORCH),
           ("parts/b3_coil.py", C.PY)],
          "Open results/B_top/:\n"
          "  - check_posture_<source>.jpg : one row per predicted posture; are the rows right? (December videos\n"
          "    have another framing: if many are wrong there, the classifier needs a few December labels)\n"
          "  - the posture table printed above: no animal should be mostly 'Unknown' or 'No millipede'\n"
          "  - the number of coil points to score: score them with  python run.py score  (can be done in\n"
          "    several sessions; part D uses what is scored)\n"
          "(activity is checked in part D, on the 24-h actograms)"),
    "C": ("Bottom view: leg twitches, mites removed",
          [("parts/c1_legs.py", C.PY), ("parts/c2_shape.py", C.PY)],
          "Open results/C_bottom/check_videos.txt and watch the montage videos it lists (half speed):\n"
          "  - twitches: the orange box is on a leg or an antenna that moves (not a mite, not noise)\n"
          "  - removed mites: each clip shows a mite (small round light spot), not a leg\n"
          "  - the table printed above: number of twitches and rest bouts per animal"),
    "D": ("Analyses and final report",
          [("parts/d1_analyses.py", C.PY)],
          "Open results/D_report/report.html (all figures and numbers); tables are the .csv files next to it.\n"
          "Run D again after scoring more coil points (python run.py score): it only takes a few minutes."),
}
ORDER = list(PARTS)


def read():
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def write(e):
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(e, indent=1), encoding="utf-8")


def status():
    e = read()
    print(__doc__)
    for p in ORDER:
        title = PARTS[p][0]
        if p in e.get("validated", {}):
            s = f"VALIDATED {e['validated'][p]}"
        elif p in e.get("done", {}):
            s = f"done {e['done'][p]}, WAITING FOR YOUR CHECK  ->  python run.py validate {p}"
        else:
            s = "not run"
        print(f"  {p}. {title:48s} {s}")


def run(p):
    e = read()
    i = ORDER.index(p)
    if i and ORDER[i - 1] not in e.get("validated", {}):
        sys.exit(f"Part {ORDER[i - 1]} must be checked and validated first: python run.py validate {ORDER[i - 1]}")
    title, scripts, check = PARTS[p]
    print(f"=== Part {p}: {title}", flush=True)
    for s, py in scripts:
        r = subprocess.run([str(py), "-u", str(C.HERE / s)], cwd=str(C.HERE / "parts"),
                           env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        if r.returncode:
            sys.exit(f"ERROR in {s}: part {p} stopped.")
    e.setdefault("done", {})[p] = f"{datetime.now():%Y-%m-%d %H:%M}"
    for q in ORDER[i:]:                       # running a part again cancels its validation and the next ones
        e.get("validated", {}).pop(q, None)
    write(e)
    print(f"\n=== CHECK {p}\n{check}\n\nWhen it is good: python run.py validate {p}")


def validate(p, yes=True):
    e = read()
    if yes:
        if p not in e.get("done", {}):
            sys.exit(f"Part {p} has not been run.")
        e.setdefault("validated", {})[p] = f"{datetime.now():%Y-%m-%d %H:%M}"
    else:
        for q in ORDER[ORDER.index(p):]:
            e.get("validated", {}).pop(q, None)
    write(e)
    status()


if __name__ == "__main__":
    a = [x.upper() if len(x) == 1 else x for x in sys.argv[1:]]
    if not a:
        status()
    elif a[0] == "score":
        if "B" not in read().get("done", {}):
            sys.exit("Run part B first: python run.py B")
        subprocess.run([str(C.PY), str(C.HERE / "parts" / "b3_score.py")], cwd=str(C.HERE / "parts"))
    elif a[0] in PARTS:
        run(a[0])
    elif a[0] in ("validate", "cancel") and len(a) == 2 and a[1] in PARTS:
        validate(a[1], a[0] == "validate")
    else:
        sys.exit(__doc__)
