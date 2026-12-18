"""Per-second and per-trip features (proposal section 4, "Data cleaning steps").

Works on any table with columns  veh, trip, t, speed, rpm, load, maf, oat
(t in seconds, 1 Hz). The same code path is used for VED and for a trip file
uploaded to the dashboard, so the dashboard sees exactly what the models saw.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

ENGINE_ON_RPM = 300.0


# ----------------------------------------------------------------------------
# per-second
# ----------------------------------------------------------------------------
def clean_seconds(df: pd.DataFrame) -> pd.DataFrame:
    """Blank out physically impossible readings (they become NaN, not zero)."""
    df = df.copy()
    for col in ("speed", "rpm", "load", "maf", "oat"):
        if col in df:
            lo, hi = C.VALID_RANGES[col]
            bad = (df[col] < lo) | (df[col] > hi)
            df.loc[bad, col] = np.nan
    return df


def add_second_features(df: pd.DataFrame) -> pd.DataFrame:
    """Acceleration, engine-on/idle flags, fuel rate and distance per second."""
    df = df.sort_values(["veh", "trip", "t"]).reset_index(drop=True)
    key = [df["veh"], df["trip"]]
    # VED speed has 1 km/h resolution and jitter: smooth over 3 s, then take a
    # centred difference. Only use neighbours that are exactly 1 s away.
    v = df.groupby(["veh", "trip"])["speed"].transform(
        lambda s: s.rolling(3, center=True, min_periods=1).mean())
    v_next = v.groupby(key).shift(-1)
    v_prev = v.groupby(key).shift(1)
    t_next = df.groupby(["veh", "trip"])["t"].shift(-1)
    t_prev = df.groupby(["veh", "trip"])["t"].shift(1)
    ok = ((t_next - df["t"]) == 1) & ((df["t"] - t_prev) == 1)
    accel = ((v_next - v_prev) / 2.0) / 3.6
    lo, hi = C.VALID_RANGES["accel"]
    df["accel"] = accel.where(ok & accel.between(lo, hi)).astype("float32")

    df["engine_on"] = df["rpm"] > ENGINE_ON_RPM
    df["idle"] = df["engine_on"] & (df["speed"] < C.IDLE_SPEED_KMH)
    if "fuel_rate" in df and df["fuel_rate"].notna().any():
        fuel = df["fuel_rate"].where(df["fuel_rate"].notna(), C.fuel_lph_from_maf(df["maf"]))
    else:
        fuel = C.fuel_lph_from_maf(df["maf"])
    df["fuel_lph"] = fuel.astype("float32")
    df["dist_km"] = (df["speed"].fillna(0) / 3600.0).astype("float32")
    return df


# ----------------------------------------------------------------------------
# per-trip
# ----------------------------------------------------------------------------
def _starts(speed: np.ndarray, accel: np.ndarray):
    """Pull-aways from a stop and the peak acceleration in each one."""
    moving = speed >= C.IDLE_SPEED_KMH
    idx = np.flatnonzero(moving[1:] & ~moving[:-1]) + 1
    peaks = []
    for i in idx:
        a = accel[i:i + C.START_WINDOW_S]
        a = a[~np.isnan(a)]
        peaks.append(a.max() if len(a) else np.nan)
    return idx, np.array(peaks, float)


def _idle_runs(idle: np.ndarray):
    """Lengths of consecutive idle stretches (seconds)."""
    runs, n = [], 0
    for x in idle:
        if x:
            n += 1
        elif n:
            runs.append(n)
            n = 0
    if n:
        runs.append(n)
    return np.array(runs, int)


def trip_features(tr: pd.DataFrame) -> dict:
    """Everything we need to score one trip and write its tips."""
    tr = tr.sort_values("t")
    on = tr["engine_on"].to_numpy()
    n_on = max(int(on.sum()), 1)
    speed = tr["speed"].to_numpy(float)
    accel = tr["accel"].to_numpy(float)
    rpm = tr["rpm"].to_numpy(float)
    idle = tr["idle"].to_numpy(bool)

    # average acceleration magnitude while moving: speeding up AND braking
    # (proposal intro: harsh acceleration and late braking both waste fuel)
    mov = (np.nan_to_num(speed) >= C.IDLE_SPEED_KMH) & ~np.isnan(accel)
    acc_mag = np.abs(accel[mov])
    # speed variability: std of speed inside a 30 s rolling window, averaged
    sv = (tr["speed"].rolling(C.SPEED_VAR_WINDOW_S, min_periods=10).std()).to_numpy(float)
    starts, peaks = _starts(np.nan_to_num(speed), accel)
    runs = _idle_runs(idle)
    fuel_ok = tr["fuel_lph"].notna().to_numpy()
    cov = fuel_ok.mean() if len(fuel_ok) else 0.0
    # fuel litres: integrate the seconds we have, scale up for short gaps
    fuel_l = float(np.nansum(tr["fuel_lph"].to_numpy(float)) / 3600.0 / max(cov, 1e-9)) if cov > 0 else np.nan
    dist = float(tr["dist_km"].sum())
    dur = float(len(tr))

    f = {
        "veh": int(tr["veh"].iloc[0]),
        "trip": int(tr["trip"].iloc[0]),
        "duration_s": dur,
        "distance_km": dist,
        "fuel_l": fuel_l,
        "l_per_100km": 100.0 * fuel_l / dist if dist > 0 else np.nan,
        "mean_speed": float(np.nanmean(speed)) if np.isfinite(speed).any() else np.nan,
        "max_speed": float(np.nanmax(speed)) if np.isfinite(speed).any() else np.nan,
        "oat": float(np.nanmedian(tr["oat"])) if "oat" in tr and tr["oat"].notna().any() else np.nan,
        "fuel_coverage": float(cov),
        "core_coverage": float(tr[["speed", "rpm", "load"]].notna().all(axis=1).mean()),
        # ---- the four fuzzy inputs ------------------------------------------
        "avg_accel": float(acc_mag.mean()) if len(acc_mag) else 0.0,
        "high_rpm_pct": 100.0 * float(((rpm > C.HIGH_RPM) & on).sum()) / n_on,
        "idle_pct": 100.0 * float(idle.sum()) / n_on,
        "speed_var": float(np.nanmean(sv)) if np.isfinite(sv).any() else 0.0,
        # ---- extra facts for the tip generator -------------------------------
        "harsh_accel_s": int(np.nansum(accel > C.HARSH_ACCEL)),
        "hard_brake_s": int(np.nansum(accel < -C.HARD_BRAKE)),
        "n_starts": int(len(starts)),
        "n_harsh_starts": int(np.nansum(peaks > C.HARSH_ACCEL)),
        "idle_s": int(idle.sum()),
        "n_long_idles": int((runs > C.LONG_IDLE_S).sum()),
        "long_idle_s": int(runs[runs > C.LONG_IDLE_S].sum()) if len(runs) else 0,
        "high_rpm_s": int(((rpm > C.HIGH_RPM) & on).sum()),
    }
    return f


def all_trip_features(df: pd.DataFrame) -> pd.DataFrame:
    rows = [trip_features(tr) for _, tr in df.groupby(["veh", "trip"], sort=False)]
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# engine size from physics (used when a dashboard upload has no car info)
# ----------------------------------------------------------------------------
def estimate_displacement(df: pd.DataFrame) -> float:
    """Estimate engine size (L) from MAF, absolute load and RPM.

    OBD absolute load = air mass per intake stroke as a % of the mass that would
    fill the cylinders at standard air density. A 4-stroke engine takes in its
    displacement every 2 revolutions, so
        MAF [g/s] = load/100 * D [L] * rho_air [g/L] * RPM / 120
    and therefore  D = 120 * MAF / (load/100 * rho_air * RPM).
    """
    m = df[["maf", "load", "rpm"]].dropna()
    m = m[(m["rpm"] > 800) & (m["load"] > 15) & (m["maf"] > 1)]
    if len(m) < 30:
        return np.nan
    d = 120.0 * m["maf"] / (m["load"] / 100.0 * C.AIR_DENSITY_G_PER_L * m["rpm"])
    return float(np.median(d))
