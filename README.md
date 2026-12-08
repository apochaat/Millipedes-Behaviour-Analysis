# Millipede behaviour: activity, posture, coil direction and leg twitches

One analysis that brings together several video sets of millipedes (top view and bottom view, November and
December 2026, day and night) to ask whether millipedes have sleep-like rest states and daily rhythms:

- **activity** (top view): fraction of seconds moving, per 10 min;
- **posture** (top view): Curling / Intermediate / Non-curling, from an image classifier, every 10 s;
- **coil direction** (top view): clockwise / counterclockwise, scored by hand every 10 min;
- **leg twitches and rest** (bottom view): from the leg-twitch pipeline
  [Millipedes-Leg-Twitches](https://github.com/apochaat/Millipedes-Leg-Twitches), with the mites removed.

Everything is in **real time** (some cameras were one hour ahead) and the room light is on from 07:00 to 19:00.

## Run

Python 3.8+ with `requirements.txt`. All the settings are in **`config.py`** (video folders, boxes, animals,
excluded periods, thresholds); the scripts do not need to be edited.

The program runs in four parts. Each part ends with a check to look at, and the next part only starts once the
check is validated:

```
python run.py              # where we are
python run.py A            # inventory: videos, animals, boxes, light on / off
python run.py validate A
python run.py B            # top view: activity, posture, coil points to score
python run.py score        # score the coil direction by hand (can be done in several sessions)
python run.py validate B
python run.py C            # bottom view: leg twitches (runs the leg-twitch pipeline), mites removed
python run.py validate C
python run.py D            # analyses and final report: results/D_report/report.html
```

Extra figures and slides (after part D):

```
python figures/phases_vs_chance.py          # still periods and same-place twitch series vs chance
python figures/twitch_rate_within_rest.py   # twitch rate since the start of the rest bout
python figures/make_slides.py               # 2 slides (python-pptx) from these figures
```

## Parts

| part | script | what it does | output |
|---|---|---|---|
| A | `parts/a_inventory.py` | list of the videos, boxes of each animal, light on / off check | `results/A_inventory/` |
| B1 | `parts/b1_activity.py` | changed pixels per second in each box (960 x 540 image, 2-s lag, > 12 grey levels) | `results/B_top/activity/` |
| B2 | `parts/b2_postures.py` | posture every 10 s (MobileNetV3 features + classifier; "Unknown" below 0.6) | `results/B_top/posture/` |
| B3 | `parts/b3_coil.py`, `parts/b3_score.py` | grid of coil points every 10 min, scoring window | `results/B_top/coil/` |
| C1 | `parts/c1_legs.py` | runs the leg-twitch pipeline where needed, takes its events and rest bouts over | `results/C_bottom/` |
| C2 | `parts/c2_shape.py` | removes twitches with the shape of a mite (≤ 2 spots, elongation < 2) | columns in `results/C_bottom/events.csv` |
| D | `parts/d1_analyses.py` | actograms, hourly profiles, day vs night, coil direction tests, report | `results/D_report/` |
| – | `tools/label.py` | labelling windows used to train / check the classifiers | `data/labelling/` |

## Main settings and tests

- **Moving second** (activity): more than 100 changed pixels for a box the size of the November baseline boxes;
  the threshold is scaled to the area of the box (December boxes are ~4.5 times larger).
- **Removed periods**: 1 min before to 10 min after each arousal stimulus, an escape, disturbances (someone in
  the room), and 10-min bins where the classifier mostly sees no animal.
- **Day vs night**: mean per day, then Mann-Whitney test between days and nights, per animal.
- **Coil direction**: binomial test against 50 / 50, per point and per coil episode (an episode ends at a change
  of direction or a gap > 30 min); persistence from one point to the next.
- **Twitches**: counted only within rest bouts (≥ 60 s without body movement); twitch rate per minute of rest.
  The leg-twitch pipeline defines twitches, rest bouts and the tests against chance (its README).

## External pieces

- the leg-twitch pipeline, expected next to this folder (`config.LEGS_PIPELINE`);
- the posture classifier module `curl_classifier_claude.py` and the November model, from the arousal-threshold
  project (`config.CLASSIFIER`, `config.POSTURE_MODEL`); the December model is in `data/`;
- the videos themselves (not in the repository), and the arousal stimulus times (`stimuli` in `config.SOURCES`).
