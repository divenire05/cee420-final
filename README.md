# Dillon Pulse: counting gym crowds with heat, not cameras

Final project for CEE 420 (Urban AI), Princeton, Fall 2026. Team: Alex Clarke, Remzi Abaci, Vedant Badoni.

**Website: [divenire05.github.io/cee420-final](https://divenire05.github.io/cee420-final/)**. It has the results, interactive charts and a forecast explorer.

Dillon Pulse estimates how busy each area of Princeton's Dillon Gym is, using thermal sensors instead of cameras. Thermal images show warm shapes, not faces, so no one can be identified. This repository holds the two machine-learning models behind it, the code that builds them, the data they were trained on and the results.

| | Model 1: thermal people counter | Model 2: busyness forecaster |
|---|---|---|
| Question | How many people does the sensor see right now? | How busy will each area be at a given date and time? |
| Input | One frame from a thermal camera | Area, date and time, academic-calendar phase, weather |
| Output | People in view, busy or not, people per warm shape | Expected people per area, 80% range, % of capacity, level (quiet to packed), machines in use |
| Algorithm | Warm-shape detection + XGBoost (Poisson) per shape | XGBoost (Poisson) for the expected count + XGBoost (quantile) for the range |
| Trained on | 591 warm shapes from 47 hand-labeled thermal frames | 91,008 simulated half-hour counts (Sep 2025 – Dec 2026) |
| Tested by | Leave-one-area-out: train on 4 areas, test on the 5th | A semester the model never saw (Sep 1 – Dec 1, 2026) |
| Result | Off by 1.2 people per frame (baseline 1.9); busy/not busy right 81% (baseline 47%) | Off by 1.8 people per area per half hour (weekly average 2.3) |

In a full deployment the two connect. Model 1 turns sensor frames into counts, and months of those counts would train Model 2. We collected one evening of data, so Model 2 is trained on a simulator calibrated to that evening and to published Campus Rec swipe patterns. See [Model 2](#model-2-busyness-forecaster) for what that does and doesn't show.

## Quick start

You need Python 3.12+ and [uv](https://docs.astral.sh/uv/). On a Mac, uv installs with Homebrew:

```bash
brew install uv
```

Then, from this folder:

```bash
uv sync
```

Forecast every area for a given time:

```bash
uv run python src/predict_busyness.py "2026-12-03 17:00"
```

```text
Dillon forecast for Thu 03 Dec 2026, 17:00  (calendar phase: term)
area         people  80% range  capacity  level     machines
bikes           4.7        2-9       47%  moderate  5/10
rowers          3.4        1-6       84%  busy      3/4
turf            9.7       4-14       81%  busy
pavilion       24.9      14-28       83%  busy
squat_racks    15.2       8-18      127%  packed
dumbbells      24.9      15-28      125%  packed
```

Find the quietest times on a day:

```bash
uv run python src/predict_busyness.py --best-time 2026-12-03 --area squat_racks
```

Count people through a thermal clip and save an annotated frame:

```bash
uv run python src/count_people.py data/raw/thermal/AF1_20261201_213411_152.mov --annotate results/example.png
```

## Rebuild everything

Each step takes under 30 seconds on a laptop CPU. No GPU is needed.

```bash
uv run python src/train_counter.py
```

```bash
uv run python src/make_synthetic.py
```

```bash
uv run python src/train_forecaster.py
```

To rebuild the poster figures, the posters and the website data (needs the steps above first):

```bash
uv run python poster/make_figures.py && uv run python poster/make_poster_v2.py && uv run python src/build_site_data.py
```

`train_counter.py` builds the labeled datasets, runs the leave-one-area-out test and saves Model 1. `make_synthetic.py` generates the simulated history. `train_forecaster.py` tests Model 2 on the held-out semester and saves it.

## Repository layout

```text
src/
  thermal.py            read the camera recordings; colors -> heat; the six areas
  blobs.py              warm-shape detection
  counter.py            Model 1: shape features, XGBoost model, ThermalCounter class
  labels.py             hand labels -> person locations
  make_label_sheets.py  draws the labeling sheets
  train_counter.py      Model 1 datasets, evaluation, final training
  count_people.py       run Model 1 on a clip
  make_synthetic.py     the simulator that generates Model 2's training data
  forecaster.py         Model 2: features, models, Forecaster class
  train_forecaster.py   Model 2 evaluation and final training
  predict_busyness.py   ask Model 2 for a forecast or the best time to go
  build_site_data.py    forecasts and images for the website (writes docs/)
poster/
  make_figures.py       poster figures (300 dpi PNGs) -> poster/figures/
  make_poster.py        sample poster v1 (40 x 30 in PowerPoint)
  make_poster_v2.py     poster v2: centered header, three columns (COMPACT=1 for a small Google Slides copy)
docs/                   the website, served by GitHub Pages (index.html, forecast.json, images)
data/
  area_config.csv       the six areas: zone, 9 PM headcount, capacity, machines
  raw/thermal/          the six thermal clips (402x536, 25 fps, 5-18 s each)
  labels/               labeling sheets, hand labels, person locations
  processed/            Model 1 training tables (one row per warm shape / frame)
  synthetic/            Model 2 training data: half-hourly counts, swipes, calendar, weather
models/                 trained models (XGBoost JSON) and their settings
results/                metrics, predictions, feature importance and figures
```

## Data

We filmed six areas of Dillon with a handheld thermal camera between about 9:05 and 9:35 PM on Tuesday, December 1, 2026, and photographed each area at the same time. Each photo was matched to the thermal clip taken within about 40 seconds of it.

| Area | Zone | People in photo | Labeled thermal frames | People in view |
|---|---|---|---|---|
| bikes | Fitness Center | 3 | 9 | 4 to 5 |
| rowers | Stephens Annex | 2 | 8 | 2 |
| turf | Stephens Annex | 5 | 7 | 2 to 3 |
| pavilion | Wellness Pavilion | 12 | 0 (not labelable) | n/a |
| squat_racks | Fitness Center | 9 | 14 | 2 to 4 |
| dumbbells | Fitness Center | 15 | 9 | 7 (0 in one frame of a wall) |

The photos aren't in this repository because they show identifiable students. The code doesn't need them; their headcounts are in `data/area_config.csv`.

## Model 1: thermal people counter

**How it works** (`src/thermal.py`, `src/blobs.py`, `src/counter.py`):

1. **Colors back to heat.** The camera app re-scales its colors every frame. Each pixel's color is matched to the on-screen color bar, giving a heat score from 0 (coldest in the frame) to 1 (hottest). The app's color bar, crosshair and labels are masked out.
2. **Warm shapes.** Pixels above 0.55 count as warm. After removing specks and closing small gaps, each connected warm region of 30+ pixels is a candidate.
3. **Shape features.** 19 numbers per shape: size, width and height, elongation, solidity, compactness, average, maximum and spread of heat, how much of it is very hot, contrast with its surroundings, and whether it touches the frame edge.
4. **People per shape.** XGBoost (Poisson objective, 150 trees, depth 2) predicts how many people each shape holds: 0 for a bike screen or light, 1 for a person, 2+ for people standing together.
5. **Sum.** The total is people in view. Four or more people in view counts as busy.

**Labels.** 47 keyframes, about one per second of each clip, were labeled from the sheets in `data/labels/sheets/`: which warm shapes are people, and how many each one holds. That gives 172 people across 591 shapes. Claude, the AI coding assistant we used, drew up these labels, so they should be spot-checked; crowded frames may be off by about one person. The labels are stored as person locations (`data/labels/person_points.csv`), so they survive changes to the shape-detection settings. To correct them, edit `data/labels/thermal_labels.csv` and rerun `train_counter.py`.

The Wellness Pavilion clip is not labeled. People near its far windows are 10–20 pixel specks that look like warm machine parts, and the ceiling LED strips are hotter than anyone in the room.

**Evaluation: leave-one-area-out.** Frames from one clip are near copies of each other, so a random split would leak test frames into training.

| Method | Avg error (people/frame) | Within ±1 | Busy / not busy right |
|---|---|---|---|
| Count warm shapes ≥ A px (no learning, A tuned) | 1.87 | 55% | 47% |
| People ∝ warm area (linear) | 2.15 | 32% | 36% |
| XGBoost on whole-frame features | 1.44 | 62% | 62% |
| SVM busy / not busy on whole-frame features | n/a | n/a | 36% |
| **XGBoost per shape (final)** | **1.21** | 62% | **81%** |

- **Per-shape reasoning transfers to new rooms; whole-frame features don't.** The SVM learned what each room looks like and failed on rooms it hadn't seen.
- **Errors are easy to explain.** Two people merged into one shape are undercounted (rowers). One body split into arm, torso and leg shapes is overcounted (squat racks). Bike screens score about 0.7 people each.
- **The settings were chosen with this same test.** The tree depth and the removal of whole-frame features were picked using this leave-one-area-out loop, so expect error on new rooms to be a little above 1.21.

**Limits.** All clips come from one evening and one handheld camera filming from the side. Ceiling-mounted sensors would see people from above and need new labels. The model counts people in the camera's view, not in the whole area.

## Model 2: busyness forecaster

**The training data is simulated** (`src/make_synthetic.py`). Every assumption is a named constant at the top of that file. The simulator works in half-hour steps:

1. **Arrivals.** Swipes per half hour follow the [Daily Princetonian's graph of Campus Rec TigerCard swipes](https://dailyprincetonian.com/article/2023/04/princeton-dillon-gym-peak-hours-busy-times-schedules):
   - about 1,275 visitors a day;
   - a small rise around 8:30 AM;
   - quiet from 10 AM to 2 PM;
   - a peak of about 90 swipes per half hour right after classes, then a slow evening decline;
   - Monday and Tuesday nights the busiest.

   Weekend patterns are assumed.
2. **Calendar.** Each phase scales the day: midterms, breaks, Thanksgiving, reading period, finals, winter break, summer, plus a start-of-term rush that fades. Fall 2026 dates are from the [Prince](https://www.dailyprincetonian.com/article/2025/09/princeton-news-adpol-2the-202627-academic-year-feature-changes-due-to-later-labor-day); 2025–26 dates are approximate.
3. **Weather.** Simulated by season; rain adds visitors, warm dry days remove some.
4. **People inside.** Arrivals times visit length (log-normal, median 65 minutes).
5. **Areas.** Occupancy is split across the six areas by time of day: cardio heavier in the morning, free weights in the evening.
6. **Calibration.** Each area is scaled so its expected count at 9 PM on December 1 equals our photo headcount.
7. **Noise.** Random busy or quiet days and per-area variation, plus count noise.

As a check, an early-fall weekday averages about 1,260 simulated swipes, close to the article's 1,275.

**Evaluation: time split.** Train on Sep 2025 – Aug 2026, test on Sep 1 – Dec 1, 2026.

| Method | Avg error (people per area per half hour) | Level right | Best-time regret* |
|---|---|---|---|
| Same time last week | 2.92 | 52% | 1.76 |
| Typical week (average by weekday × time) | 2.29 | 57% | 1.02 |
| **XGBoost forecaster** | **1.80** | **64%** | 1.04 |
| Best possible (simulator's hidden expected value) | 1.61 | 66% | 0.95 |

\* Extra people you would meet at the half hour a method calls quietest (7 AM–10 PM), compared with the actual quietest one.

- **Gains come mostly around breaks.** Over Thanksgiving the error is 1.0 vs 2.2 for the weekly average; over fall break 1.2 vs 2.0; in normal term weeks 2.0 vs 2.5.
- **The 80% range** contains the actual count 88% of the time.

**What this shows and doesn't show.** It shows the pipeline works end to end, and that calendar and weather inputs beat a weekly average *if real usage behaves like the simulator*. It says nothing about the real Dillon's accuracy, because the model can only rediscover patterns put into the simulator. The forecast at 9 PM on December 1 matches our photos by construction, so it is not a validation.

**Using real data.** Replace `data/synthetic/occupancy_30min.csv` with real half-hourly counts in the same columns (`date, hour, area, people, phase, term_week, temp_mean_c, rain, precip_mm`) and rerun `train_forecaster.py`; no code changes are needed. The counts could come from Model 1 or from Campus Rec swipe logs. Capacities and level cut-offs (quiet < 30%, moderate < 60%, busy < 90%, packed above) are in `data/area_config.csv` and `src/forecaster.py`.

## Results and figures

All in `results/`:

| File | Shows |
|---|---|
| `counter_loco.png` | Model 1 error by method, and predicted vs hand-counted people per area |
| `example_bikes.png`, `example_dumbbells.png` | Thermal frames with each warm shape labeled by the model's estimate |
| `forecaster_error.png` | Model 2 error by method, with the noise floor |
| `forecaster_thanksgiving.png` | Forecast vs simulated actuals around Thanksgiving |
| `forecast_example_day.png` | Forecast % of capacity through Thursday, December 3 |
| `*_metrics.csv`, `*_predictions.csv`, `*_feature_importance.csv` | The numbers behind every table above |

## Before relying on this

- **Headcounts and capacities.** The capacities and machine counts in `data/area_config.csv` are estimates from photos.
- **Opening hours.** The simulator uses Dillon's 2023 hours: Mon–Thu 6 AM to midnight, Fri 6 AM–10 PM, Sat 8 AM–10 PM, Sun 8 AM to midnight.
- **Next step.** Mount ceiling sensors for two weeks, label a sample of overhead frames, retrain Model 1, and replace the simulated history with real counts.

## Sources

- Daily Princetonian, [Dillon Gym peak hours](https://dailyprincetonian.com/article/2023/04/princeton-dillon-gym-peak-hours-busy-times-schedules) (28 Apr 2023): swipe-data shape, visitors per day, opening hours.
- Daily Princetonian, [2026-27 academic year changes](https://www.dailyprincetonian.com/article/2025/09/princeton-news-adpol-2the-202627-academic-year-feature-changes-due-to-later-labor-day) (Sep 2025): Fall 2026 calendar.
