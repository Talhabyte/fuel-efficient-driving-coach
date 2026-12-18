# ⛽ Fuel-Efficient Driving Coach

**A neuro-fuzzy system that scores driving and suggests ways to save fuel.**
CSC-449 Neural Networks and Fuzzy Logic · Assignment 4 (Mini Course Project) · Bahria University Islamabad · Fall 2026

A trip's OBD-II log goes in. Out come an eco-score from 0 to 100, the fuel used, and plain-language tips with
an estimated saving. A real tip from one of the demo trips: *"The engine idled for 13 min (60% of engine time),
including 5 stops longer than 1 minute (9 min in total). Switch the engine off at long stops. That could save up
to about 22.0% fuel on this trip."*

Everything below was measured on **real data**: 22.4 million OBD-II rows from the University of Michigan
Vehicle Energy Dataset. Every number is reported on **20 test cars that no model saw during training**.

---

## Headline results

| | Result |
|---|---|
| Eco-score vs real fuel use (test cars) | **Spearman ρ = −0.54** (goal ρ ≤ −0.5) ✅ |
| In the same cars, trips scored *Excellent* vs *Poor* | **20% less fuel per km** (median 0.87 vs 1.09 of the car's normal) |
| Fuel neural network, MAF removed (virtual fuel sensor) | **R² = 0.846** vs linear regression 0.728 (goal 0.85: missed by 0.004, reported honestly) |
| ANFIS vs hand-made Mamdani, trip efficiency | **RMSE 0.170 vs 0.205**: ANFIS more accurate; Mamdani far more readable (25 rules vs 81) |
| Our Mamdani engine vs scikit-fuzzy | identical to within **0.04 points** on 200 trips; scores 1,000 trips in ~11 ms |
| Coaching, 1,472 test trips | median potential saving **13.9%**; Poor trips 17.8% → Excellent trips 3.4% |
| Engine size recovered from OBD physics alone | median error **0.04 L**, r = 0.979 over 94 cars |

Full tables: [reports/RESULTS.md](reports/RESULTS.md) · goal-by-goal status: [reports/results_summary.json](reports/results_summary.json)

---

## Findings worth presenting

**1 · We found a data-leakage trap in our own proposal.** VED petrol cars almost never log *Fuel Rate*
(0.01% of rows, 1 car out of 264), so fuel has to come from the proposal's MAF formula. But MAF is also one of
the six proposed network inputs, so the target is a constant times an input. **Plain linear regression then
scores R² = 1.0000** and the NN-vs-linear comparison means nothing. We kept that model (it is what we proposed)
and added a **virtual fuel sensor**: same 6-64-32-1 network, MAF swapped for engine size. Fuel then depends on
load × RPM × engine size, a *product* that a straight line cannot represent (R² 0.73) but the MLP learns
(R² 0.85). This model drives the what-if savings, and it also works for cheap OBD readers that report no MAF.

**2 · Engine size can be read from the data.** OBD "absolute load" is the air mass per intake stroke as a
fraction of what the cylinders hold, so `D = 120·MAF / (load/100 · ρ_air · RPM)`. Across 94 cars this recovers the
displacement in the VED spec sheet to within 0.04 L (median). The dashboard uses it when the user does not know
their engine size.

**3 · Data first, then the rules, as the proposal planned.**
* *Average acceleration* is defined as mean |a| while moving (speeding up **and** braking, both named in our
  problem statement). This raised its link to fuel efficiency from ρ = 0.34 to 0.44.
* Idling turned out to be the strongest habit: trips with more than 50% idle use 50% more fuel per km than the
  car's normal. Proposal rule 3 ("IF idle is High THEN Average") was therefore strengthened to **Poor**, which
  raised the score's correlation from −0.46 to −0.54.
* High-RPM time barely matters for these mostly automatic US cars (0.8% of seconds are above 3,000 rpm). Its
  rules fire on fewer than 2% of trips but are kept, because they complete the rule grid and matter for manual
  gearboxes, which are common in Pakistan.

**4 · A unit test caught a real fuzzy-logic bug.** A monotonicity test (a worse habit must never raise the
score) found places where it did, by up to 2.6 points. There were two causes: gaps between neighbouring
membership functions, and an incomplete rule grid ("Variable speed AND Medium idle → Average" had no *Erratic*
counterpart, so driving *more* erratically removed a penalty). Fix: **Ruspini partitions** and three
**complete 3×3 rule grids**. The largest wobble fell to 0.66 points, and correlation improved slightly.

**5 · What-if savings are grounded in the car's own behaviour.** For each blamed habit, the trip is rebuilt
with that habit fixed:
- long idle stops turned engine-off;
- the same trip smoothed until average acceleration reaches the *Gentle* level (every stop and the total
  distance kept);
- RPM held below 3,000.

Engine states for the new speed profile come from a k-nearest-neighbour model of **that car's own** RPM and
load, and the fuel network is re-run on both versions.

---

## Run it

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Get the data: put `VED_DynamicData_Part1.7z`, `VED_DynamicData_Part2.7z` and `VED_Static_Data_ICE&HEV.xlsx`
from [github.com/gsoh/VED](https://github.com/gsoh/VED/tree/master/Data) into `data/raw/`.

```bash
scripts/run_all.sh                 # whole pipeline + tests, about 10 minutes on an M1 laptop
.venv/bin/streamlit run app.py     # the dashboard, at http://localhost:8501
```

The archives are streamed: no 3.2 GB of CSVs ever touches the disk.

### The dashboard

| Tab | What it shows |
|---|---|
| 🚗 Trip report | eco-score gauge, fuel and cost in PKR, ANFIS verdict, tips with % and PKR saved, monthly projection, second-by-second chart with harsh acceleration, braking, idle and the smoother what-if |
| 🧠 Why this score? | the Mamdani system step by step: fuzzification, fired rules with strength and blame, clipped output sets and centroid, waterfall of points lost per habit |
| 🎛️ What-if lab | sliders that re-score live, plus the 3D fuzzy control surface |
| 📊 Model lab | goals vs results, the leakage finding, parity plots, hand-made vs ANFIS membership functions, model comparison |
| ℹ️ How it works | architecture, data, limitations |

Six demo trips from unseen test cars are built in (`sample_trips/`). Any CSV with speed, RPM and engine load can be
uploaded, in VED column names or simple ones (`time_s, speed_kmh, rpm, load_pct, maf_gps, oat_c`).

---

## Project layout

```
ecocoach/                 the library
  config.py               every constant and threshold, in one place
  ved.py                  stream VED from 7z, petrol filter, 1 Hz resampling
  features.py             per-second + per-trip features, engine size from physics
  fuel_nn.py              MLP 6-64-32-1 (PyTorch), training with early stopping
  fuzzy.py                Mamdani engine from scratch: MFs, 25 rules, centroid, explanations
  anfis.py                first-order Sugeno ANFIS, hybrid learning (least squares + backprop)
  tips.py                 rule blame → tips, what-if trips → NN savings
  pipeline.py             Coach: trip file → score, fuel, tips
scripts/01…05_*.py        the pipeline, one step per proposal phase
app.py                    Streamlit dashboard
tests/                    13 unit tests (formula, MFs, monotonicity, ANFIS, features)
reports/                  metrics JSON, RESULTS.md, figures, tip audit sheet
models/                   trained weights
sample_trips/             demo trips + 20 audit trips (all from test cars)
```

| Proposal work package | Where it lives |
|---|---|
| Member 1: data cleaning, features, fuel formula | `ved.py`, `features.py`, scripts 01–02, `reports/cleaning_log.json` |
| Member 2: neural network and linear regression | `fuel_nn.py`, script 03, `reports/fuel_nn_metrics.json` |
| Member 3: fuzzy system and ANFIS | `fuzzy.py`, `anfis.py`, script 04, `reports/fuzzy_report.json` |
| Member 4: tips, dashboard, integration | `tips.py`, `pipeline.py`, `app.py`, script 05 |

## Changes from the proposal, and why

| Proposal | What we did | Why |
|---|---|---|
| MLP inputs include MAF | kept it, **plus** a MAF-free "virtual sensor" model | the target is computed from MAF (leakage, see finding 1) |
| TensorFlow/Keras + scikit-fuzzy | PyTorch for both MLP and ANFIS; own Mamdani engine, checked against scikit-fuzzy | one framework; rule-level explanations need the firing strengths |
| Rule 3: idle High → Average | idle High → **Poor** | data: high idle costs 23–50% fuel/km |
| "about 20–30 rules" | 25 rules in three complete grids | monotone score (finding 4) |
| Hand-set ranges | percentile-based Ruspini partitions, then adjusted by hand | as planned in §5.2 |
| Outside temperature as input | missing for 58% of rows → filled with that day's median from the cars that logged it | keeps the input usable |

## Honest limitations

* The fuel network reached R² 0.846 on unseen cars, just under the 0.85 goal. A small search over learning rate
  and batch size, chosen on the validation cars, did not move it: the limit is car-to-car variation, not
  training.
* The score correlates with fuel/km **relative to the car's own normal** (ρ −0.54) more than with raw L/100km
  (ρ −0.41), which mostly reflects car size and road type.
* Fuel comes from MAF, so deceleration fuel cut-off is not visible. What-if savings are model estimates
  ("up to"), not measured savings.
* Ann Arbor traffic is not Islamabad traffic. A few local trips recorded with an ELM327 reader can be uploaded
  directly (simple column names are supported).
* **Tip accuracy (goal: ≥ 80%) still needs the group's manual check.** Twenty random test trips, with the
  evidence for each tip, are in [reports/tip_audit_sheet.md](reports/tip_audit_sheet.md) and the matching files
  are in `sample_trips/audit/`.

## References
1. G. S. Oh, D. J. LeBlanc, H. Peng, "Vehicle Energy Dataset (VED)," *IEEE T-ITS*, 2020. arXiv:1905.02081
2. VED repository, github.com/gsoh/VED
3. J.-S. R. Jang, "ANFIS: Adaptive-Network-Based Fuzzy Inference System," *IEEE T-SMC* 23(3), 1993.
4. E. H. Mamdani, S. Assilian, "An experiment in linguistic synthesis with a fuzzy logic controller," *IJMMS* 7(1), 1975.
5. E. H. Ruspini, "A new approach to clustering," *Information and Control* 15(1), 1969.
