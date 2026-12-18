"""One call from a trip file to score, fuel estimate and tips.

    coach = Coach()
    report = coach.analyse(pd.read_csv("trip.csv"))

Accepts VED column names (as in the dataset) or simple ones
(time_s, speed_kmh, rpm, load_pct, maf_gps, oat_c); see TRIP_COLUMNS.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .anfis import ANFIS
from .features import add_second_features, clean_seconds, estimate_displacement, trip_features
from .fuel_nn import FuelModel
from .fuzzy import MamdaniFIS, score_label
from .tips import praise, what_if_savings, write_tips
from .ved import SIGNALS, resample_1hz

TRIP_COLUMNS = {
    "ts_ms": ["Timestamp(ms)", "timestamp_ms", "time_ms"],
    "t_s": ["time_s", "t", "seconds", "time"],
    "speed": ["Vehicle Speed[km/h]", "speed_kmh", "speed"],
    "rpm": ["Engine RPM[RPM]", "rpm", "engine_rpm"],
    "load": ["Absolute Load[%]", "load_pct", "load", "engine_load"],
    "maf": ["MAF[g/sec]", "maf_gps", "maf"],
    "oat": ["OAT[DegC]", "oat_c", "oat", "ambient_temp"],
    "fuel_rate": ["Fuel Rate[L/hr]", "fuel_rate_lph", "fuel_rate"],
}
REQUIRED = ["speed", "rpm", "load"]


def read_trip(raw: pd.DataFrame) -> pd.DataFrame:
    """Map any supported column names onto ours and resample to 1 Hz."""
    cols = {}
    lower = {c.lower().strip(): c for c in raw.columns}
    for ours, names in TRIP_COLUMNS.items():
        for n in names:
            if n in raw.columns or n.lower() in lower:
                cols[ours] = raw[n if n in raw.columns else lower[n.lower()]]
                break
    missing = [c for c in REQUIRED if c not in cols]
    if missing:
        raise ValueError("The trip file needs speed, RPM and engine load columns. Missing: "
                         + ", ".join(missing) + f". Found columns: {list(raw.columns)[:12]}")
    if "ts_ms" in cols:
        ts = pd.to_numeric(cols.pop("ts_ms"), errors="coerce")
    elif "t_s" in cols:
        ts = pd.to_numeric(cols.pop("t_s"), errors="coerce") * 1000.0
    else:
        ts = pd.Series(np.arange(len(raw)) * 1000.0)
    df = pd.DataFrame({k: pd.to_numeric(v, errors="coerce") for k, v in cols.items()})
    df["ts_ms"] = ts.to_numpy() - np.nanmin(ts)
    for s in SIGNALS:
        if s not in df:
            df[s] = np.nan
    df["veh"], df["trip"], df["day"] = 0, 0, 0.0
    return resample_1hz(df.dropna(subset=["ts_ms"]))


class Coach:
    def __init__(self, model_dir=C.MODEL_DIR):
        self.fis = MamdaniFIS()
        self.fuel = FuelModel.load(model_dir / "fuel_mlp_virtual")
        self.anfis = ANFIS.load(model_dir / "anfis")
        tm = joblib.load(model_dir / "trip_models.joblib")
        self.trip_mlp, self.calibration = tm["mlp"], tm["calibration"]

    def analyse(self, raw: pd.DataFrame, displacement: float | None = None,
                oat: float | None = None, already_1hz: bool = False) -> dict:
        sec = raw.copy() if already_1hz else read_trip(raw)
        sec = clean_seconds(sec)
        if oat is not None:
            sec["oat"] = sec["oat"].fillna(oat)
        sec["oat"] = sec["oat"].fillna(sec["oat"].median()).fillna(20.0)
        sec = add_second_features(sec)

        disp_source = "given"
        if displacement is None or not np.isfinite(displacement):
            est = estimate_displacement(sec)
            displacement, disp_source = (est, "estimated from MAF/load/RPM") if np.isfinite(est) else (1.8, "default")
        sec["displacement"] = float(displacement)

        f = trip_features(sec)
        # no MAF in the file: measured fuel is unknown, use the network instead
        nn_lph = self.fuel.predict(sec[self.fuel.features].fillna(0).to_numpy(np.float32))
        nn_lph = np.where(sec["engine_on"], nn_lph, 0.0)
        sec["fuel_nn_lph"] = nn_lph
        has_maf = sec["maf"].notna().mean() > 0.5
        nn_l = float(nn_lph.sum() / 3600.0)
        fuel_l = f["fuel_l"] if has_maf and np.isfinite(f["fuel_l"]) else nn_l
        dist = f["distance_km"]

        x = {k: f[k] for k in C.FUZZY_INPUTS}
        expl = self.fis.explain(x)
        X = np.array([[f[k] for k in C.FUZZY_INPUTS]], np.float32)
        sav = what_if_savings(sec, self.fuel)
        tips = write_tips(f, expl, sav)
        models = {
            "Mamdani (score → ratio)": float(self.calibration.predict(
                pd.DataFrame({"score": [expl["score"]]}))[0]),
            "ANFIS": float(self.anfis.predict(X)[0]),
            "MLP": float(self.trip_mlp.predict(X)[0]),
        }
        return {
            "seconds": sec,
            "features": f,
            "score": expl["score"],
            "label": score_label(expl["score"]),
            "explanation": expl,
            "fuel": {
                "litres": fuel_l, "nn_litres": nn_l, "measured_from_maf": bool(has_maf),
                "l_per_100km": 100 * fuel_l / dist if dist > 0 else float("nan"),
                "nn_error_pct": 100 * (nn_l - fuel_l) / fuel_l if has_maf and fuel_l > 0 else None,
            },
            "displacement": float(displacement),
            "displacement_source": disp_source,
            "savings": sav,
            "tips": tips,
            "praise": praise(f, expl),
            "efficiency_models": models,
        }
