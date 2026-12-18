"""Coaching tips (proposal section 5.4).

1. WHICH habits to talk about comes from the fuzzy system: every rule that
   pulls the score below "Excellent" passes its blame to the bad habits in its
   IF-part; habits are ranked by total blame.
2. HOW MUCH fuel a habit cost comes from the neural network: we build a
   what-if version of the trip with that habit fixed and run the fuel MLP on
   both versions.

What-if engine states are taken from the SAME trip: e.g. a harsh-acceleration
second at 40 km/h is replaced by the median RPM/load this driver's car shows
when accelerating gently at 40 km/h. That keeps every what-if physically
plausible for that particular engine and gearbox.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

RESTART_IDLE_EQUIV_S = 10      # one restart ~ 10 s of idling (common estimate)
# what-if targets = the top of the "good" fuzzy set of each input
TARGET = {"avg_accel": 0.30, "speed_var": 6.0}

HABIT_LABEL = {
    "avg_accel": "Acceleration",
    "high_rpm_pct": "High RPM",
    "idle_pct": "Idling",
    "speed_var": "Speed changes",
}


def _nn_lph(model, df: pd.DataFrame) -> np.ndarray:
    X = df[model.features].to_numpy(np.float32)
    out = np.full(len(df), np.nan, np.float32)
    ok = ~np.isnan(X).any(axis=1)
    if ok.any():
        out[ok] = model.predict(X[ok])
    return out


class EngineStateModel:
    """k-nearest-neighbour model of THIS car's engine: (speed, accel) -> (rpm, load).

    Fitted on the trip's own seconds, so a what-if speed profile gets the RPM and
    load this engine and gearbox really show at that speed and acceleration.
    """

    def __init__(self, sec: pd.DataFrame, mask=None, k: int = 15):
        from sklearn.neighbors import KNeighborsRegressor
        d = sec if mask is None else sec[mask]
        d = d[d["engine_on"] & d[["speed", "accel", "rpm", "load"]].notna().all(axis=1) & (d["speed"] > 1)]
        self.ok = len(d) >= k
        if self.ok:
            self.knn = KNeighborsRegressor(n_neighbors=k, weights="distance")
            self.knn.fit(self._x(d["speed"], d["accel"]), d[["rpm", "load"]].to_numpy())

    @staticmethod
    def _x(speed, accel):
        # 10 km/h of speed counts as much as 0.3 m/s^2 of acceleration
        return np.column_stack([np.asarray(speed, float) / 10.0, np.asarray(accel, float) / 0.3])

    def predict(self, speed, accel):
        return self.knn.predict(self._x(speed, accel))


def _profile_fuel_per_km(model, sec, esm, speed, accel):
    """Fuel per km for a speed profile, with engine states from the kNN model."""
    moving = np.asarray(speed) > 1
    d = sec.loc[moving, ["oat", "displacement"]].copy()
    d["speed"], d["accel"] = np.asarray(speed)[moving], np.asarray(accel)[moving]
    st = esm.predict(d["speed"], d["accel"])
    d["rpm"], d["load"] = st[:, 0], st[:, 1]
    litres = np.nansum(_nn_lph(model, d)) / 3600.0
    km = np.sum(np.asarray(speed)[moving]) / 3600.0
    return litres / km if km > 0 else np.nan


def _steady_profile(v_kmh, window):
    """Smooth the speed between stops; stops stay where they are and the
    distance of every stop-to-stop segment is unchanged (centred mean)."""
    v = pd.Series(np.nan_to_num(np.asarray(v_kmh, float)))
    if window <= 1:
        return v.to_numpy()
    stopped = v < C.IDLE_SPEED_KMH
    seg = (stopped != stopped.shift()).cumsum()
    sm = v.groupby(seg).transform(lambda s: s.rolling(window, center=True, min_periods=1).mean())
    return np.where(stopped, v, sm)


def _avg_accel_of(v):
    """Same definition as the fuzzy input: mean |a| while moving."""
    vs = pd.Series(v).rolling(3, center=True, min_periods=1).mean().to_numpy()
    a = np.gradient(vs) / 3.6
    m = v >= C.IDLE_SPEED_KMH
    return float(np.abs(a[m]).mean()) if m.any() else 0.0


def _speed_var_of(v):
    sv = pd.Series(v).rolling(C.SPEED_VAR_WINDOW_S, min_periods=10).std().to_numpy()
    return float(np.nanmean(sv)) if np.isfinite(sv).any() else 0.0


WINDOWS = [3, 5, 7, 9, 11, 15, 21, 31]   # look-ahead up to ~30 s: realistic anticipation


def _profile_reaching(v, metric, target):
    """Gentlest smoothing that brings `metric` down to `target`."""
    if metric(v) <= target:
        return v, 0
    for w in WINDOWS:
        vs = _steady_profile(v, w)
        if metric(vs) <= target:
            return vs, w
    return vs, WINDOWS[-1]


def _accel_of(v_kmh):
    return np.gradient(np.asarray(v_kmh, float)) / 3.6


def what_if_savings(sec: pd.DataFrame, model) -> dict:
    """Fuel the trip would have used with each habit fixed (litres + %)."""
    sec = sec.reset_index(drop=True).copy()
    base_lph = _nn_lph(model, sec)
    base_lph = np.where(sec["engine_on"].to_numpy(), base_lph, 0.0)
    base_l = float(np.nansum(base_lph) / 3600.0)
    out = {"model_trip_litres": base_l}
    if base_l <= 0:
        return out
    acc = sec["accel"].to_numpy(float)
    spd = sec["speed"].to_numpy(float)
    rpm = sec["rpm"].to_numpy(float)
    on = sec["engine_on"].to_numpy(bool)
    moving_l = float(np.nansum(base_lph[np.nan_to_num(spd) > 1]) / 3600.0)

    def result(saved_l, n_seconds):
        saved_l = max(0.0, float(saved_l))
        return {"saved_l": saved_l, "saved_pct": 100.0 * saved_l / base_l, "seconds_changed": int(n_seconds)}

    esm = EngineStateModel(sec)
    v_actual = np.nan_to_num(spd)
    a_actual = np.nan_to_num(acc)

    def profile_saving(v_cf):
        if not esm.ok:
            return 0.0
        f0 = _profile_fuel_per_km(model, sec, esm, v_actual, a_actual)
        f1 = _profile_fuel_per_km(model, sec, esm, v_cf, _accel_of(v_cf))
        if not (np.isfinite(f0) and np.isfinite(f1)) or f0 <= 0:
            return 0.0
        # relative change per km, applied to the fuel used while moving
        return (1.0 - f1 / f0) * moving_l

    # --- 1. acceleration & braking: what if avg |a| were at the Gentle level -
    v_g, w_g = _profile_reaching(v_actual, _avg_accel_of, TARGET["avg_accel"])
    out["avg_accel"] = {**result(profile_saving(v_g) if w_g else 0.0,
                                 int((np.abs(v_g - v_actual) > 0.5).sum())), "window_s": w_g}

    # --- 2. high RPM: same speed and accel, engine states from < 2,500 rpm ----
    hi = on & (rpm > C.HIGH_RPM) & (spd > 5)
    saved = 0.0
    low = EngineStateModel(sec, sec["rpm"] <= C.HIGH_RPM - 500)
    if hi.any() and low.ok:
        idx = np.flatnonzero(hi)
        st = low.predict(spd[idx], a_actual[idx])
        cf = sec.loc[idx].copy()
        cf["rpm"], cf["load"] = st[:, 0], st[:, 1]
        saved = np.nansum(base_lph[idx] - _nn_lph(model, cf)) / 3600.0
    out["high_rpm_pct"] = result(saved, hi.sum())

    # --- 3. idling: engine off during stops longer than 60 s ------------------
    idle = sec["idle"].to_numpy(bool)
    runs, start = [], None
    for i, x in enumerate(np.append(idle, False)):
        if x and start is None:
            start = i
        elif not x and start is not None:
            runs.append((start, i))
            start = None
    saved, n = 0.0, 0
    for s0, e in runs:
        if e - s0 > C.LONG_IDLE_S:
            f = base_lph[s0:e]
            saved += (np.nansum(f) - RESTART_IDLE_EQUIV_S * np.nanmedian(f)) / 3600.0
            n += e - s0
    out["idle_pct"] = result(saved, n)

    # --- 4. speed changes: what if speed variation were at the Steady level --
    v_s, w_s = _profile_reaching(v_actual, _speed_var_of, TARGET["speed_var"])
    out["speed_var"] = {**result(profile_saving(v_s) if w_s else 0.0,
                                 int((np.abs(v_s - v_actual) > 0.5).sum())), "window_s": w_s}

    # The two smoothing what-ifs overlap (both remove speed-up/slow-down
    # cycles), so only the larger one counts towards the combined figure.
    smooth = max(out["avg_accel"]["saved_pct"], out["speed_var"]["saved_pct"])
    keep = (1 - smooth / 100) * (1 - out["high_rpm_pct"]["saved_pct"] / 100) * (1 - out["idle_pct"]["saved_pct"] / 100)
    out["combined_pct"] = 100.0 * (1 - keep)
    out["profiles"] = {"gentle": v_g, "steady": v_s}
    return out


def _saving(pct, x, subject):
    if pct >= 0.5:
        return f"{subject} could save up to about {x} fuel on this trip."
    return "On this trip the fuel model sees little direct saving, but this habit lowered your score."


def _fmt_min(s):
    return f"{s / 60:.0f} min" if s >= 90 else f"{s:.0f} s"


def write_tips(f: dict, expl: dict, sav: dict, min_points: float = 2.0) -> list:
    """Turn the fuzzy blame + NN savings into plain-language tips, worst first."""
    tips = []
    order = sorted(HABIT_LABEL, key=lambda k: -expl["habit_blame"][k])
    for k in order:
        blame = expl["habit_blame"][k]
        pts = expl["points_lost"][k]
        s = sav.get(k, {"saved_pct": 0.0, "saved_l": 0.0})
        pct = s["saved_pct"]
        if pts < min_points:          # the fuzzy rules did not blame this habit
            continue
        x = f"{pct:.1f}%"
        if k == "avg_accel":
            if f["n_harsh_starts"] > 0:
                msg = (f"You accelerated harshly in {f['n_harsh_starts']} out of {f['n_starts']} starts "
                       f"(above {C.HARSH_ACCEL:.0f} m/s²), and your average acceleration was "
                       f"{f['avg_accel']:.2f} m/s². Press the accelerator more gently and brake earlier. "
                       f"{_saving(pct, x, 'Smoother driving')}")
            elif f["n_starts"] > 0:
                msg = (f"None of your {f['n_starts']} starts was harsh, but you sped up and slowed down a lot: "
                       f"average acceleration {f['avg_accel']:.2f} m/s² (gentle driving is below 0.30). "
                       f"Look further ahead and ease off earlier instead of braking. "
                       f"{_saving(pct, x, 'Smoother driving')}")
            else:
                msg = (f"Your average acceleration was {f['avg_accel']:.2f} m/s². Accelerate and brake more "
                       f"gently. {_saving(pct, x, 'Smoother driving')}")
            title = "Smoother acceleration"
        elif k == "idle_pct":
            msg = (f"The engine idled for {_fmt_min(f['idle_s'])} ({f['idle_pct']:.0f}% of engine time)")
            if f["n_long_idles"]:
                msg += (f", including {f['n_long_idles']} stop{'s' if f['n_long_idles'] > 1 else ''} longer "
                        f"than 1 minute ({_fmt_min(f['long_idle_s'])} in total). Switch the engine off at "
                        f"long stops. {_saving(pct, x, 'That')}")
            else:
                msg += ". No single stop was longer than a minute, so this is mostly traffic; leaving a little earlier or avoiding peak hours would help."
            title = "Less idling"
        elif k == "high_rpm_pct":
            msg = (f"The engine ran above 3,000 rpm for {_fmt_min(f['high_rpm_s'])} "
                   f"({f['high_rpm_pct']:.1f}% of engine time). Shift up earlier or ease off the "
                   f"accelerator. {_saving(pct, x, 'That')}")
            title = "Lower RPM"
        else:
            msg = (f"Your speed kept changing: on average it varied by {f['speed_var']:.1f} km/h within "
                   f"each 30 seconds. Keep a steady speed and a longer gap to the car ahead. "
                   f"{_saving(pct, x, 'A steadier speed')}")
            title = "Steadier speed"
        tips.append({"habit": k, "label": HABIT_LABEL[k], "title": title, "message": msg,
                     "saved_pct": pct, "saved_l": s["saved_l"], "points_lost": pts, "blame": blame})
    return tips


def praise(f: dict, expl: dict) -> list:
    """What the driver did well (habits with no blame)."""
    good = []
    if expl["points_lost"]["high_rpm_pct"] < 0.5 and f["high_rpm_pct"] < 0.5:
        good.append("Almost no high-RPM driving.")
    if f["idle_pct"] < 8:
        good.append(f"Very little idling ({f['idle_pct']:.0f}% of engine time).")
    if f["avg_accel"] < 0.35:
        good.append(f"Gentle acceleration and braking ({f['avg_accel']:.2f} m/s² on average).")
    if f["speed_var"] < 7:
        good.append("Steady speed.")
    return good
