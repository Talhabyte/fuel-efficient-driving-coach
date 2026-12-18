"""Unit tests: run with  .venv/bin/pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecocoach import config as C  # noqa: E402
from ecocoach.anfis import ANFIS  # noqa: E402
from ecocoach.features import add_second_features, estimate_displacement, trip_features  # noqa: E402
from ecocoach.fuzzy import INPUTS, RULES, MamdaniFIS, trapmf, trimf  # noqa: E402
from ecocoach.pipeline import read_trip  # noqa: E402


# --- fuel formula ----------------------------------------------------------
def test_fuel_formula_matches_proposal():
    # (MAF g/s * 3600) / (14.7 * 740): 10 g/s -> 3.309 L/h
    assert C.fuel_lph_from_maf(10.0) == pytest.approx(36000 / (14.7 * 740))


# --- membership functions --------------------------------------------------
def test_trapezoid_and_triangle_shapes():
    x = np.array([0, 1, 2, 3, 4, 5])
    assert trapmf(x, 1, 2, 3, 4).tolist() == [0, 0, 1, 1, 0, 0]
    assert trimf(np.array([1, 1.5, 2, 2.5, 3]), 1, 2, 3).tolist() == [0, 0.5, 1, 0.5, 0]
    # shoulders at the edge of the universe
    assert trapmf(np.array([0.0]), 0, 0, 1, 2)[0] == 1.0
    assert trapmf(np.array([100.0]), 50, 60, 100, 100)[0] == 1.0


def test_every_input_value_belongs_to_some_set():
    for v in INPUTS:
        x = np.linspace(*v.universe, 2001)
        total = np.max([s(x) for s in v.sets], axis=0)
        assert total.min() > 0, f"gap in the membership functions of {v.key}"


# --- Mamdani engine ---------------------------------------------------------
@pytest.fixture(scope="module")
def fis():
    return MamdaniFIS()


def test_rule_count_in_proposal_range():
    assert 20 <= len(RULES) <= 30


def test_scores_stay_in_range(fis):
    rng = np.random.default_rng(0)
    X = {v.key: rng.uniform(*v.universe, 500) for v in INPUTS}
    s = fis.score(X)
    assert np.all((s >= 0) & (s <= 100))


def test_ideal_driver_beats_bad_driver(fis):
    good = {"avg_accel": [0.25], "high_rpm_pct": [0], "idle_pct": [3], "speed_var": [5]}
    bad = {"avg_accel": [0.8], "high_rpm_pct": [10], "idle_pct": [50], "speed_var": [15]}
    assert fis.score(good)[0] > 80
    assert fis.score(bad)[0] < 30


def test_ruspini_partitions():
    """Neighbouring sets cross at 0.5 and always add up to 1 (no dead zones)."""
    for v in INPUTS:
        x = np.linspace(*v.universe, 3001)
        assert np.allclose(np.sum([s(x) for s in v.sets], axis=0), 1.0), v.key


def test_worse_habit_never_raises_score_noticeably(fis):
    """Sweep each habit from good to bad for 200 random driving styles.

    Max-aggregation + centroid can wobble by a fraction of a point (a known
    Mamdani property), but a worse habit must never raise the score by a
    full point.
    """
    rng = np.random.default_rng(0)
    ranges = {"avg_accel": (0.1, 1.0), "high_rpm_pct": (0, 20), "idle_pct": (0, 80), "speed_var": (2, 25)}
    worst = 0.0
    for _ in range(200):
        base = {k: rng.uniform(*r) for k, r in ranges.items()}
        for k, (lo, hi) in ranges.items():
            X = {kk: np.full(120, v) for kk, v in base.items()}
            X[k] = np.linspace(lo, hi, 120)
            worst = max(worst, float(np.diff(fis.score(X)).max()))
    assert worst < 1.0, f"score rose by {worst:.2f} points when a habit got worse"


def test_explanation_points_add_up(fis):
    e = fis.explain({"avg_accel": 0.6, "high_rpm_pct": 3, "idle_pct": 30, "speed_var": 12})
    assert sum(e["points_lost"].values()) == pytest.approx(fis.best_score - e["score"], abs=1e-6)


# --- ANFIS ------------------------------------------------------------------
def test_anfis_forward_and_lse():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (300, 4)).astype(np.float32)
    y = (1 + X[:, 0] - 0.5 * X[:, 2]).astype(np.float32)
    m = ANFIS(["a", "b", "c", "d"], [0] * 4, [1] * 4)
    assert m.n_rules == 81
    m.lse_step(torch.from_numpy(X), torch.from_numpy(y))
    pred = m.predict(X)
    # a linear target is inside the model class: least squares fits it
    assert np.sqrt(np.mean((pred - y) ** 2)) < 0.01


# --- features ---------------------------------------------------------------
def _toy_trip():
    t = np.arange(300)
    speed = np.concatenate([np.zeros(60), np.linspace(0, 50, 30), np.full(150, 50), np.linspace(50, 0, 30), np.zeros(30)])
    rpm = np.where(speed > 0, 1500 + 20 * speed, 750)
    return pd.DataFrame({"veh": 1, "trip": 1, "t": t, "speed": speed, "rpm": rpm,
                         "load": np.where(speed > 0, 40.0, 20.0), "maf": np.where(speed > 0, 12.0, 2.5),
                         "oat": 20.0})


def test_trip_features_on_toy_trip():
    sec = add_second_features(_toy_trip())
    f = trip_features(sec)
    assert f["idle_pct"] == pytest.approx(100 * 90 / 300, abs=1)       # 60 + 30 s stopped
    assert f["n_starts"] == 1
    assert f["distance_km"] == pytest.approx(sec["speed"].sum() / 3600)
    assert f["high_rpm_pct"] == 0


def test_engine_size_from_physics():
    # build data that follows MAF = load/100 * D * rho * RPM / 120 for D = 2.0 L
    rpm = np.linspace(1000, 3000, 200)
    load = np.linspace(20, 80, 200)
    maf = load / 100 * 2.0 * C.AIR_DENSITY_G_PER_L * rpm / 120
    d = estimate_displacement(pd.DataFrame({"maf": maf, "load": load, "rpm": rpm}))
    assert d == pytest.approx(2.0, rel=1e-6)


def test_read_trip_accepts_simple_columns():
    raw = pd.DataFrame({"time_s": np.arange(0, 200, 0.5), "speed_kmh": 30.0, "rpm": 1800, "load_pct": 35})
    sec = read_trip(raw)
    assert len(sec) == 200 and sec["speed"].iloc[5] == 30.0
