"""Project-wide constants and paths.

Everything that a reader of the report might want to check (thresholds, formula
constants, split ratios) lives here so it is defined exactly once.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
SAMPLE_DIR = ROOT / "sample_trips"

SEED = 42

# --- Fuel formula (proposal section 5.1) -------------------------------------
AFR_STOICH = 14.7          # air-to-fuel ratio for petrol
PETROL_DENSITY_G_PER_L = 740.0
AIR_DENSITY_G_PER_L = 1.184  # at 25 degC, 1 atm (used to estimate engine size)


def fuel_lph_from_maf(maf_gps):
    """Fuel (L/hr) = (MAF g/s x 3600) / (14.7 x 740)."""
    return maf_gps * 3600.0 / (AFR_STOICH * PETROL_DENSITY_G_PER_L)


# --- Data cleaning (proposal section 4) --------------------------------------
MIN_TRIP_SECONDS = 120        # drop trips shorter than 2 minutes
MAX_INTERP_GAP_S = 3          # fill sensor gaps up to 3 s by linear interpolation
SPLIT = (0.70, 0.15, 0.15)    # train / val / test, BY CAR

# physically plausible ranges; anything outside is treated as a bad reading
VALID_RANGES = {
    "speed": (0.0, 200.0),     # km/h
    "rpm": (0.0, 8000.0),
    "load": (0.0, 150.0),      # absolute load can exceed 100 % on turbo engines
    "maf": (0.0, 400.0),       # g/s
    "oat": (-40.0, 50.0),      # degC
    "accel": (-8.0, 6.0),      # m/s^2
}

# --- Habit thresholds used by features and tips -------------------------------
HIGH_RPM = 3000               # proposal: "time the RPM is above 3,000"
IDLE_SPEED_KMH = 1.0          # speed below this with engine on = idling
LONG_IDLE_S = 60              # idle stops longer than this: engine-off advice
HARSH_ACCEL = 2.0             # m/s^2 (~0.2 g); top 0.3 % of VED seconds
GENTLE_ACCEL = 1.0            # m/s^2, the target for a "smooth" start
HARD_BRAKE = 2.5              # m/s^2 deceleration counted as hard braking
START_WINDOW_S = 10           # a "start" = first 10 s after pulling away from a stop
SPEED_VAR_WINDOW_S = 30       # rolling window for the speed-variability feature

# --- Neural network (proposal section 5.1) ------------------------------------
NN_HIDDEN = (64, 32)
NN_DROPOUT = 0.20
NN_LR = 1e-3
NN_BATCH = 4096
NN_MAX_EPOCHS = 60
NN_PATIENCE = 6
NN_MAX_TRAIN_ROWS = 3_000_000   # subsample for laptop-friendly training

# The six inputs named in the proposal (MAF included).
NN_FEATURES_PROPOSED = ["speed", "accel", "rpm", "load", "maf", "oat"]
# "Virtual fuel sensor": MAF removed (it is what the target is computed from),
# replaced by engine displacement from the VED static table.
NN_FEATURES_VIRTUAL = ["speed", "accel", "rpm", "load", "oat", "displacement"]

# --- Fuzzy system (proposal section 5.2) --------------------------------------
FUZZY_INPUTS = ["avg_accel", "high_rpm_pct", "idle_pct", "speed_var"]
FUZZY_RANGES = {
    "avg_accel": (0.0, 3.0),     # m/s^2
    "high_rpm_pct": (0.0, 100.0),
    "idle_pct": (0.0, 100.0),
    "speed_var": (0.0, 30.0),    # km/h
}

# Petrol price shown in the dashboard; the user can change it in the sidebar.
DEFAULT_PETROL_PKR_PER_L = 265.0
