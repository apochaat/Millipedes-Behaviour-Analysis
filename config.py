"""Settings of the whole millipede analysis. This is the ONLY file to edit.

All results (file names, columns, figures, video overlay text) are in English.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DATA = HERE / "data"

# Pythons: one with opencv, pandas, scipy, pyarrow; one with torch for the posture classifier (part B2).
# By default the Python that runs run.py is used for both.
PY = Path(sys.executable)
PY_TORCH = Path(sys.executable)
WORKERS = 6

# ------------------------------------------------------------------ animals
# Numbers confirmed on 05/12/2026. Animals 2 and 3 have died since.
ANIMALS = ["animal_1", "animal_2", "animal_3", "animal_4", "animal_5"]

# ------------------------------------------------------------------ videos
# Each source = a folder, a file-name pattern, a view (top / bottom) and boxes [x, y, w, h] in pixels of the
# whole image (1920 x 1080), one per animal.
#   boxes            : same boxes for every video of the source
#   boxes_json       : boxes per sequence (the set-up was moved), file in data/ + roi -> animal mapping
#   prefixes         : animal given by the start of the file name (one video = one animal)
SOURCES = [
    dict(name="top_baseline_nov", view="top",
         folder=r"D:\Cajal course\Milleped baseline", pattern="Iule Baseline_*_Top.avi",
         # top left, top right, bottom left, bottom right
         boxes={"animal_3": [520, 60, 460, 500], "animal_4": [1000, 60, 465, 500],
                "animal_2": [505, 620, 470, 460], "animal_1": [1000, 620, 475, 460]},
         clock="Timers.txt", ahead_h=1),   # light at 08:01 / 20:00 camera clock
    dict(name="top_arousal_nov", view="top",
         folder=r"C:\Users\i-enb\Documents\Cajal_Anais", pattern="Iule arousal threshold_*_Top.avi",
         boxes_json="boxes_arousal.json", roi_animal={"roi1": "animal_1", "roi2": "animal_4", "roi3": "animal_5"},
         clock="file name + true frame rate", ahead_h=0,   # light at ~07:00 / ~19:03
         # arousal stimuli: excluded from activity and postures (they cause responses)
         stimuli=r"C:\Users\i-enb\Documents\Cajal_Anais\ArousalThreshold-Millipedes\millipede-arousal\results\2_onsets\onsets.csv"),
    dict(name="bottom_nov", view="bottom",
         folder=r"C:\Users\i-enb\Documents\Cajal_Anais\TwitchPattes-Millipedes\videos", pattern="*_bottom.avi",
         prefixes={"Iule1": "animal_4", "IuleX": "animal_2"},
         boxes_by_prefix={"Iule1": [480, 0, 1160, 1080], "IuleX": [370, 0, 1200, 1080]},
         clock="file name", ahead_h={"Iule1": 1, "IuleX": 0}),   # Iule1: 08:03 / 20:01; IuleX: no clear jump, light assumed at 07:00
    dict(name="top_dec", view="top",
         folder=r"D:\compressed_CAJAL", pattern="Iule[13]_*_[Tt]op.avi",
         prefixes={"Iule1": "animal_4", "Iule3": "animal_5"},
         boxes_by_prefix={"Iule1": [450, 80, 1050, 1000], "Iule3": [800, 40, 1030, 1040]},
         # Iule1: no video during the day of 03/12 and 04/12 (~06:30-18:30): real gaps
         posture_model="posture_model_v4.joblib",   # December framing: model v4
         # despite the name "Top", the camera films from the side / from below (legs visible): no coil direction
         coil_direction=False,
         clock="file name", ahead_h=0),   # Iule3: ~07:12 / ~19:11
    dict(name="bottom_dec", view="bottom",
         folder=r"D:\compressed_CAJAL", pattern="Iule2_*_bottom.avi",
         prefixes={"Iule2": "animal_1"},
         boxes_by_prefix={"Iule2": [400, 0, 1150, 1060]},
         clock="file name", ahead_h=0),   # Iule2: 07:11-07:35 / 19:02-19:11
]
# Animal x time periods removed from everything (YYYY-MM-DD_HH-MM-SS)
EXCLUSIONS = [
    dict(animal="animal_1", start="2026-11-25_22-00-00", end="2026-11-26_09-30-00", reason="escaped (arousal roi1)"),
]
# Disturbed periods (someone in the room: brightness jump outside light on / off), REAL TIME, removed for all
# the animals of the source
DISTURBANCES = [
    dict(source="top_baseline_nov", start="2026-11-13_12-05-00", end="2026-11-13_12-25-00"),
    dict(source="top_baseline_nov", start="2026-11-16_10-00-00", end="2026-11-16_10-10-00"),
    dict(source="top_baseline_nov", start="2026-11-17_13-55-00", end="2026-11-17_15-00-00"),
]
STIMULUS_MARGIN_S = (-60, 600)   # around each arousal stimulus: excluded (1 min before, 10 min after)

# ------------------------------------------------------------------ day / night
# The room light is on from 07:00 to 19:00 (real time) for all the videos.
# Some cameras are one hour ahead: their image lights up at 08:00 camera clock. ahead_h (in SOURCES, in hours,
# one value or one per prefix) = camera clock - real time. All the times in the results are real time
# (camera clock - ahead_h). Check: part A, light_<source>.png.
# The small shifts (10-30 min in December) come from the light timer: not corrected.
DAY = ("07:00", "19:00")

# Time stamp written by the camera on the image, masked in every movement measure
TIMESTAMP_BOX = (790, 0, 340, 70)

# ------------------------------------------------------------------ posture (top view)
# Classifier Curling / Non-curling / Intermediate / No millipede, version 2 (labels reviewed on 04/12,
# cross-validated accuracy 0.865). One image every 10 s per animal; "Unknown" if the most likely class
# is below 0.6.
CLASSIFIER = Path(r"C:\Users\i-enb\Documents\Cajal_Anais\ArousalThreshold-Millipedes\millipede-arousal\src")
POSTURE_MODEL = Path(r"C:\Users\i-enb\Documents\Cajal_Anais\ArousalThreshold-Millipedes\coil_baseline\model\classifier.joblib")
# v2 by default (trained on November); a source can give its own posture_model (file in data/)
# on December (never-seen videos): v2 55 %, v3 66 %, v4 73 %
POSTURE_STEP_S = 10
POSTURE_THRESHOLD = 0.6

# ------------------------------------------------------------------ coil direction (scored by hand)
# One point every COIL_STEP_MIN minutes (real time :00, :10 ...); shown only if the animal is Curling or
# Intermediate according to the classifier. Direction seen from above, from the head (centre) to the tail.
COIL_STEP_MIN = 10
# Scores already made (baseline, 04/12/2026), taken over without redoing them: roi -> animal, camera clock (+1 h)
OLD_SCORES = dict(
    folder=Path(r"C:\Users\i-enb\Documents\Cajal_Anais\ArousalThreshold-Millipedes\coil_baseline\coil"),
    source="top_baseline_nov",
    roi_animal={"roi1": "animal_3", "roi2": "animal_4", "roi3": "animal_2", "roi4": "animal_1"})

# ------------------------------------------------------------------ leg twitches (bottom view)
# The leg-twitch pipeline (https://github.com/apochaat/Millipedes-Leg-Twitches, its settings: its config.py)
# is run by part C; its results are taken over here with the animal_N names and real time.
# Remaining mites (part C2): twitch removed if the movement makes at most max_blobs spots, all of them not
# elongated (elongation = ratio of the axes < max_elongation). Chosen on 155 twitches labelled on 05/12.
MITE_SHAPE = dict(max_blobs=2, max_elongation=2.0)   # removes 63 % of mites, 59 % of "others", 9 % of legs
LEGS_PIPELINE = HERE.parent / "Millipedes-Leg-Twitches"
