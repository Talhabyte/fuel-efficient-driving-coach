"""Step 1 - stream VED, keep petrol cars, resample to 1 Hz.

Output
  data/processed/ved_ice_1hz.parquet   one row per second per trip
  data/processed/daily_oat.csv         median outside temperature per day
                                       (from every car that reports it)
  data/processed/vehicles.csv          static table + parsed engine size
  reports/data_audit.json              what the raw data actually contains
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecocoach.config import PROC_DIR, REPORT_DIR  # noqa: E402
from ecocoach.ved import load_vehicles, read_week, resample_1hz, stream_weekly_csvs  # noqa: E402


def main():
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    parts_dir = PROC_DIR / "parts"
    parts_dir.mkdir(exist_ok=True)

    veh = load_vehicles()
    veh.to_csv(PROC_DIR / "vehicles.csv", index=False)
    ice_ids = set(veh.loc[veh["type"] == "ICE", "veh"])
    print(f"static table: {len(veh)} vehicles, {len(ice_ids)} petrol (ICE)")

    audit = {"weeks": 0, "raw_rows_all": 0, "raw_rows_ice": 0,
             "ice_nonnull": {}, "ice_vehicles_with_fuel_rate": set(),
             "ice_vehicles_with_oat": set()}
    oat_days = []
    t0 = time.time()

    def on_file(name, data):
        df = read_week(data)
        audit["weeks"] += 1
        audit["raw_rows_all"] += len(df)
        # outside temperature from ANY car that logs it (HEVs often do)
        d = df.dropna(subset=["oat"])
        if len(d):
            oat_days.append(d.assign(dayi=d["day"].astype(int))
                             .groupby("dayi")["oat"].agg(["sum", "count"]))
        ice = df[df["veh"].isin(ice_ids)]
        audit["raw_rows_ice"] += len(ice)
        for c in ["speed", "rpm", "load", "maf", "oat", "fuel_rate", "stft1"]:
            audit["ice_nonnull"][c] = audit["ice_nonnull"].get(c, 0) + int(ice[c].notna().sum())
        audit["ice_vehicles_with_fuel_rate"] |= set(ice.loc[ice["fuel_rate"].notna(), "veh"].unique())
        audit["ice_vehicles_with_oat"] |= set(ice.loc[ice["oat"].notna(), "veh"].unique())
        r = resample_1hz(ice)
        r.to_parquet(parts_dir / name.replace(".csv", ".parquet"), index=False)
        print(f"  {name}: {len(df):>7} raw rows -> {len(r):>7} ICE seconds "
              f"({time.time() - t0:5.0f}s)", flush=True)

    stream_weekly_csvs(on_file)

    # daily outside temperature table
    od = pd.concat(oat_days).groupby(level=0).sum()
    od = (od["sum"] / od["count"]).rename("oat_day").reset_index().rename(columns={"dayi": "day"})
    od.to_csv(PROC_DIR / "daily_oat.csv", index=False)

    df = pd.concat([pd.read_parquet(p) for p in sorted(parts_dir.glob("*.parquet"))],
                   ignore_index=True)
    # a trip that crosses a weekly-file boundary appears twice: keep first
    df = df.drop_duplicates(subset=["veh", "trip", "t"]).sort_values(["veh", "trip", "t"])
    df.to_parquet(PROC_DIR / "ved_ice_1hz.parquet", index=False)
    for p in parts_dir.glob("*.parquet"):
        p.unlink()
    parts_dir.rmdir()

    n = audit["raw_rows_ice"]
    audit_out = {
        "weekly_files": audit["weeks"],
        "raw_rows_all_vehicles": audit["raw_rows_all"],
        "raw_rows_petrol": n,
        "petrol_signal_coverage_pct": {k: round(100 * v / n, 2) for k, v in audit["ice_nonnull"].items()},
        "petrol_vehicles_in_data": int(df["veh"].nunique()),
        "petrol_vehicles_with_fuel_rate": len(audit["ice_vehicles_with_fuel_rate"]),
        "petrol_vehicles_with_oat": len(audit["ice_vehicles_with_oat"]),
        "days_with_oat_from_any_car": int(len(od)),
        "seconds_after_resampling": int(len(df)),
        "trips_after_resampling": int(df.groupby(["veh", "trip"]).ngroups),
    }
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "data_audit.json").write_text(json.dumps(audit_out, indent=2))
    print(json.dumps(audit_out, indent=2))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
