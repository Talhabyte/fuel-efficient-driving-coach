"""Reading the Vehicle Energy Dataset (VED) without unpacking it to disk.

The two VED archives are *solid* 7z files holding 54 weekly CSVs (3.2 GB
uncompressed). We stream them: py7zr hands us one CSV at a time in memory, we
keep only petrol (ICE) cars and the columns we need, resample to 1 Hz and
write a small parquet part. Peak disk use stays at a few hundred MB.
"""
from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd
import py7zr
import py7zr.io as p7io

from .config import MAX_INTERP_GAP_S, RAW_DIR

VED_COLS = {
    "VehId": "veh",
    "Trip": "trip",
    "DayNum": "day",
    "Timestamp(ms)": "ts_ms",
    "Vehicle Speed[km/h]": "speed",
    "Engine RPM[RPM]": "rpm",
    "Absolute Load[%]": "load",
    "MAF[g/sec]": "maf",
    "OAT[DegC]": "oat",
    "Fuel Rate[L/hr]": "fuel_rate",
    "Short Term Fuel Trim Bank 1[%]": "stft1",
    "Long Term Fuel Trim Bank 1[%]": "ltft1",
}
SIGNALS = ["speed", "rpm", "load", "maf", "oat", "fuel_rate", "stft1", "ltft1"]


# ----------------------------------------------------------------------------
# static vehicle table
# ----------------------------------------------------------------------------
def load_vehicles() -> pd.DataFrame:
    """ICE/HEV static table with engine size, cylinders and turbo parsed out."""
    st = pd.read_excel(RAW_DIR / "VED_Static_Data_ICE&HEV.xlsx")
    st = st.rename(columns={
        "VehId": "veh", "Vehicle Type": "type", "Vehicle Class": "vclass",
        "Engine Configuration & Displacement": "engine",
        "Transmission": "transmission", "Drive Wheels": "drive",
        "Generalized_Weight": "weight_lb",
    })

    def parse(engine: str):
        engine = str(engine)
        m = re.search(r"(\d+(?:\.\d+)?)\s*L", engine)
        disp = float(m.group(1)) if m else np.nan
        c = re.match(r"\s*(\d+)", engine)
        cyl = int(c.group(1)) if c else np.nan
        turbo = int(bool(re.search(r"T/C|TURBO|S/C", engine.upper())))
        return disp, cyl, turbo

    parsed = st["engine"].apply(parse)
    st["displacement"] = [p[0] for p in parsed]
    st["cylinders"] = [p[1] for p in parsed]
    st["turbo"] = [p[2] for p in parsed]
    st["weight_lb"] = pd.to_numeric(st["weight_lb"], errors="coerce")
    return st


# ----------------------------------------------------------------------------
# streaming the archives
# ----------------------------------------------------------------------------
class _StreamingFactory(p7io.WriterFactory):
    """py7zr writer factory that processes each CSV as soon as it is complete.

    In a solid archive files come out one after another, so when the archive
    asks for the next writer we know the previous file is finished.
    """

    def __init__(self, on_file):
        self.on_file = on_file
        self.current = None

    def create(self, filename: str):
        self.flush()
        self.current = p7io.Py7zBytesIO(filename, 1 << 31)
        return self.current

    def flush(self):
        if self.current is not None:
            self.current.seek(0)
            self.on_file(self.current.filename, self.current.read())
            self.current = None


def stream_weekly_csvs(on_file):
    """Call on_file(name, csv_bytes) for every weekly CSV in both archives."""
    for part in sorted(RAW_DIR.glob("VED_DynamicData_Part*.7z")):
        fac = _StreamingFactory(on_file)
        with py7zr.SevenZipFile(part) as z:
            z.extract(factory=fac)
        fac.flush()


def read_week(csv_bytes: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(csv_bytes), usecols=list(VED_COLS))
    return df.rename(columns=VED_COLS)


# ----------------------------------------------------------------------------
# 1 Hz resampling
# ----------------------------------------------------------------------------
def resample_1hz(df: pd.DataFrame) -> pd.DataFrame:
    """Turn irregular VED samples into one row per second per trip.

    Signals are logged at different moments, so a single raw row often has
    only some of them. We average inside each second, then fill gaps of up to
    MAX_INTERP_GAP_S seconds by linear interpolation. Longer gaps stay NaN.
    """
    df = df.copy()
    df["t"] = (df["ts_ms"] // 1000).astype(np.int32)
    g = (df.groupby(["veh", "trip", "t"], sort=True)[SIGNALS + ["day"]]
           .mean().reset_index())

    out = []
    for (veh, trip), tr in g.groupby(["veh", "trip"], sort=False):
        t = tr["t"].to_numpy()
        full = np.arange(t[0], t[-1] + 1, dtype=np.int32)
        res = {"veh": np.full(len(full), veh, np.int16),
               "trip": np.full(len(full), trip, np.int32),
               "t": full - t[0]}
        day0 = tr["day"].iloc[0]
        res["day"] = (day0 + (full - t[0]) / 86400.0).astype(np.float32)
        for col in SIGNALS:
            v = tr[col].to_numpy(dtype=float)
            ok = ~np.isnan(v)
            if ok.sum() == 0:
                res[col] = np.full(len(full), np.nan, np.float32)
                continue
            tt, vv = t[ok], v[ok]
            y = np.interp(full, tt, vv)
            # distance from each grid second to the nearest real sample
            idx = np.searchsorted(tt, full)
            left = np.abs(full - tt[np.clip(idx - 1, 0, len(tt) - 1)])
            right = np.abs(tt[np.clip(idx, 0, len(tt) - 1)] - full)
            # a grid point is trustworthy only if it lies inside a gap no
            # wider than MAX_INTERP_GAP_S
            gap = left + right
            inside = (full >= tt[0]) & (full <= tt[-1])
            good = inside & ((np.minimum(left, right) == 0) | (gap <= MAX_INTERP_GAP_S))
            if col in ("stft1", "ltft1", "oat"):
                # slow signals: carry the nearest reading across the whole trip
                good = np.ones(len(full), bool)
                y = pd.Series(np.where(np.isin(full, tt), np.interp(full, tt, vv), np.nan)).ffill().bfill().to_numpy()
            res[col] = np.where(good, y, np.nan).astype(np.float32)
        out.append(pd.DataFrame(res))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
