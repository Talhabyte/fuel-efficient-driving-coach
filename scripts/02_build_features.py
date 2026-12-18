"""Step 2 - clean, derive features, build trip table, split 70/15/15 BY CAR.

Output
  data/processed/seconds.parquet   per-second model table (with split label)
  data/processed/trips.parquet     one row per clean trip (fuzzy inputs, fuel/km,
                                   efficiency ratio, split label)
  reports/cleaning_log.json        how many trips each cleaning rule removed
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecocoach import config as C  # noqa: E402
from ecocoach.features import (add_second_features, all_trip_features,  # noqa: E402
                               clean_seconds, estimate_displacement)


def main():
    t0 = time.time()
    df = pd.read_parquet(C.PROC_DIR / "ved_ice_1hz.parquet")
    veh = pd.read_csv(C.PROC_DIR / "vehicles.csv")
    daily = pd.read_csv(C.PROC_DIR / "daily_oat.csv").set_index("day")["oat_day"]
    log = {"trips_raw": int(df.groupby(["veh", "trip"]).ngroups)}

    df = clean_seconds(df)
    # Outside temperature: own sensor if present, else that day's median
    # across all VED cars that logged it.
    has = df["oat"].notna()
    log["oat_rows_from_own_sensor_pct"] = round(100 * has.mean(), 1)
    df.loc[~has, "oat"] = df.loc[~has, "day"].astype(int).map(daily).astype("float32")
    df["oat"] = df["oat"].fillna(daily.median())

    df = add_second_features(df)
    df = df.merge(veh[["veh", "displacement", "turbo", "cylinders", "weight_lb", "vclass"]],
                  on="veh", how="left")
    print(f"per-second features: {len(df):,} rows ({time.time()-t0:.0f}s)", flush=True)

    trips = all_trip_features(df)
    print(f"trip features: {len(trips):,} trips ({time.time()-t0:.0f}s)", flush=True)

    # ---- trip-level cleaning ------------------------------------------------
    rules = [
        ("shorter than 2 minutes", trips["duration_s"] < C.MIN_TRIP_SECONDS),
        ("less than 0.5 km driven", trips["distance_km"] < 0.5),
        ("speed/RPM/load missing in >20% of seconds", trips["core_coverage"] < 0.8),
        ("MAF (fuel) missing in >30% of seconds", trips["fuel_coverage"] < 0.7),
        ("implausible fuel use (<2 or >60 L/100km)", ~trips["l_per_100km"].between(2, 60)),
    ]
    keep = pd.Series(True, index=trips.index)
    log["removed"] = {}
    for name, bad in rules:
        n = int((keep & bad).sum())
        log["removed"][name] = n
        keep &= ~bad
    trips = trips[keep].copy()

    # ---- efficiency label for ANFIS (proposal 5.3) ---------------------------
    # trip fuel/km divided by that car's median fuel/km over trips >= 1 km
    ref = trips[trips["distance_km"] >= 1].groupby("veh")["l_per_100km"].agg(["median", "count"])
    ref = ref[ref["count"] >= 5]["median"].rename("car_median_l100")
    trips = trips.merge(ref, on="veh", how="inner")
    log["removed"]["car has fewer than 5 trips (no baseline)"] = int(keep.sum() - len(trips))
    trips["eff_ratio"] = (trips["l_per_100km"] / trips["car_median_l100"]).clip(0.3, 3.0)
    trips = trips.merge(veh[["veh", "displacement", "turbo", "vclass"]], on="veh", how="left")

    # ---- split by car ------------------------------------------------------
    rng = np.random.default_rng(C.SEED)
    cars = np.array(sorted(trips["veh"].unique()))
    rng.shuffle(cars)
    n_tr = int(round(C.SPLIT[0] * len(cars)))
    n_va = int(round(C.SPLIT[1] * len(cars)))
    split = {**{c: "train" for c in cars[:n_tr]},
             **{c: "val" for c in cars[n_tr:n_tr + n_va]},
             **{c: "test" for c in cars[n_tr + n_va:]}}
    trips["split"] = trips["veh"].map(split)

    # ---- per-second table for the NN (only clean trips) ----------------------
    key = trips[["veh", "trip", "split"]]
    sec = df.merge(key, on=["veh", "trip"], how="inner")
    cols = ["veh", "trip", "t", "split", "speed", "accel", "rpm", "load", "maf", "oat",
            "displacement", "turbo", "fuel_lph", "engine_on", "idle", "dist_km"]
    sec = sec[cols]
    sec.to_parquet(C.PROC_DIR / "seconds.parquet", index=False)
    trips.to_parquet(C.PROC_DIR / "trips.parquet", index=False)

    # physics check: can we recover engine size from MAF/load/RPM?
    est = (sec[sec["split"] == "train"].groupby("veh")
           .apply(estimate_displacement, include_groups=False).rename("est"))
    chk = est.to_frame().join(veh.set_index("veh")["displacement"]).dropna()
    err = (chk["est"] - chk["displacement"]).abs()
    log["engine_size_from_physics"] = {
        "cars": int(len(chk)),
        "median_abs_error_L": round(float(err.median()), 2),
        "within_0.5L_pct": round(float(100 * (err <= 0.5).mean()), 1),
        "corr": round(float(chk.corr().iloc[0, 1]), 3),
    }

    log.update({
        "trips_clean": int(len(trips)),
        "cars_clean": int(trips["veh"].nunique()),
        "cars_per_split": trips.groupby("split")["veh"].nunique().to_dict(),
        "trips_per_split": trips["split"].value_counts().to_dict(),
        "seconds_per_split": sec["split"].value_counts().to_dict(),
        "total_km": round(float(trips["distance_km"].sum()), 0),
        "total_hours": round(float(trips["duration_s"].sum() / 3600), 0),
    })
    (C.REPORT_DIR / "cleaning_log.json").write_text(json.dumps(log, indent=2, default=int))
    print(json.dumps(log, indent=2, default=int))
    print(trips[C.FUZZY_INPUTS + ["l_per_100km", "eff_ratio"]].describe(
        percentiles=[.05, .25, .5, .75, .95]).round(2).to_string())
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
