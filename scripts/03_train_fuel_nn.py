"""Step 3 - fuel neural network vs linear regression, tested on unseen cars.

Two input sets are trained, because VED petrol cars have no fuel-rate sensor
(0.01 % of rows) and the fuel target therefore has to be computed from MAF:

  A. "proposed"  speed, accel, RPM, load, MAF, OAT      (exactly as proposed)
  B. "virtual"   speed, accel, RPM, load, OAT, engine size  (MAF removed)

With MAF as an input, the target is a fixed multiple of one of the inputs,
so A mostly measures how well a model can copy the formula. B is the honest
test of whether a network can learn fuel use from engine behaviour, and it is
the model the tip generator uses for its what-if fuel estimates.

Output: models/fuel_mlp_{proposed,virtual}.{pt,json},
        reports/fuel_nn_metrics.json, reports/figures/fuel_*.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecocoach import config as C  # noqa: E402
from ecocoach.fuel_nn import regression_metrics, train_fuel_mlp  # noqa: E402

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9})


SWEEP = [
    {"lr": 1e-3, "batch": 4096, "patience": 6},   # the proposal defaults
    {"lr": 1e-3, "batch": 1024, "patience": 8},
    {"lr": 3e-4, "batch": 1024, "patience": 8},
    {"lr": 3e-3, "batch": 4096, "patience": 8},
]


def trip_level(df, pred):
    """Total litres per trip: predicted vs measured (what a driver sees)."""
    d = df[["veh", "trip", "fuel_lph"]].assign(p=pred)
    g = d.groupby(["veh", "trip"]).sum() / 3600.0
    ape = (g["p"] - g["fuel_lph"]).abs() / g["fuel_lph"]
    m = regression_metrics(g["fuel_lph"], g["p"])
    return {"trip_litres_R2": m["R2"], "trip_litres_median_abs_pct_err": float(100 * ape.median()),
            "trip_litres_mean_abs_pct_err": float(100 * ape.mean()), "n_trips": int(len(g))}


def main():
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    C.MODEL_DIR.mkdir(exist_ok=True)
    cols = ["veh", "trip", "split", "speed", "accel", "rpm", "load", "maf", "oat",
            "displacement", "fuel_lph", "engine_on"]
    df = pd.read_parquet(C.PROC_DIR / "seconds.parquet", columns=cols)
    df = df[df["engine_on"]]
    results = {}
    curves = {}
    for name, feats in [("proposed", C.NN_FEATURES_PROPOSED), ("virtual", C.NN_FEATURES_VIRTUAL)]:
        d = df.dropna(subset=feats + ["fuel_lph"])
        parts = {s: d[d["split"] == s] for s in ("train", "val", "test")}
        tr = parts["train"]
        if len(tr) > C.NN_MAX_TRAIN_ROWS:
            tr = tr.sample(C.NN_MAX_TRAIN_ROWS, random_state=C.SEED)
        print(f"\n[{name}] inputs={feats}  train={len(tr):,} val={len(parts['val']):,} "
              f"test={len(parts['test']):,} seconds", flush=True)
        Xtr, ytr = tr[feats].to_numpy(np.float32), tr["fuel_lph"].to_numpy(np.float32)
        Xva, yva = parts["val"][feats].to_numpy(np.float32), parts["val"]["fuel_lph"].to_numpy(np.float32)
        te = parts["test"]
        Xte, yte = te[feats].to_numpy(np.float32), te["fuel_lph"].to_numpy(np.float32)

        lr = LinearRegression().fit(Xtr, ytr)
        p_lr = np.clip(lr.predict(Xte), 0, None)
        # Small hyper-parameter search, chosen on the VALIDATION cars only.
        # The test cars are touched once, after the choice is made.
        sweep = []
        best = None
        for cfg in SWEEP:
            print(f"  config {cfg}", flush=True)
            m, h, v = train_fuel_mlp(Xtr, ytr, Xva, yva, feats, log=lambda *_: None, **cfg)
            sweep.append({**cfg, "val_mse": v, "epochs": len(h)})
            print(f"    -> val MSE {v:.4f} after {len(h)} epochs", flush=True)
            if best is None or v < best[2]:
                best = (m, h, v, cfg)
        model, hist, _, best_cfg = best
        p_nn = model.predict(Xte)
        model.save(C.MODEL_DIR / f"fuel_mlp_{name}")
        curves[name] = hist

        results[name] = {
            "inputs": feats,
            "n_train_seconds": int(len(tr)), "n_test_seconds": int(len(te)),
            "n_test_cars": int(te["veh"].nunique()),
            "linear_regression": {**regression_metrics(yte, p_lr), **trip_level(te, p_lr),
                                  "coefficients": dict(zip(feats, map(float, lr.coef_))),
                                  "intercept": float(lr.intercept_)},
            "mlp": {**regression_metrics(yte, p_nn), **trip_level(te, p_nn),
                    "epochs": len(hist), "chosen_config": best_cfg},
            "val_sweep": sweep,
        }
        r = results[name]
        print(f"  linear: R2={r['linear_regression']['R2']:.4f} MAE={r['linear_regression']['MAE']:.3f}"
              f"   MLP: R2={r['mlp']['R2']:.4f} MAE={r['mlp']['MAE']:.3f}  "
              f"trip litres err (median) LR {r['linear_regression']['trip_litres_median_abs_pct_err']:.1f}%"
              f" vs MLP {r['mlp']['trip_litres_median_abs_pct_err']:.1f}%", flush=True)

        # parity plot on a sample of test seconds
        rng = np.random.default_rng(0)
        i = rng.choice(len(yte), min(40_000, len(yte)), replace=False)
        fig, ax = plt.subplots(1, 2, figsize=(8, 3.6), sharex=True, sharey=True)
        for a, p, lab in [(ax[0], p_lr, "Linear regression"), (ax[1], p_nn, "MLP 6-64-32-1")]:
            m = regression_metrics(yte, p)
            a.scatter(yte[i], p[i], s=1, alpha=0.15, color="#2a6fdb" if "MLP" in lab else "#888")
            lim = np.percentile(yte, 99.5)
            a.plot([0, lim], [0, lim], color="k", lw=0.8)
            a.set_xlim(0, lim); a.set_ylim(0, lim)
            a.set_title(f"{lab}\nR² = {m['R2']:.3f}, MAE = {m['MAE']:.2f} L/h")
            a.set_xlabel("measured fuel (L/h)")
        ax[0].set_ylabel("predicted fuel (L/h)")
        fig.suptitle(f"Fuel model on {te['veh'].nunique()} unseen test cars - inputs: {', '.join(feats)}", fontsize=9)
        fig.tight_layout()
        fig.savefig(C.FIG_DIR / f"fuel_parity_{name}.png")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    for name, h in curves.items():
        e = [x["epoch"] for x in h]
        ax.plot(e, [x["train_mse"] for x in h], "--", label=f"{name} train")
        ax.plot(e, [x["val_mse"] for x in h], label=f"{name} val (unseen cars)")
    ax.set_xlabel("epoch"); ax.set_ylabel("MSE (L/h)²"); ax.set_yscale("log"); ax.legend(fontsize=7)
    ax.set_title("MLP training with early stopping")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "fuel_training_curves.png"); plt.close(fig)

    (C.REPORT_DIR / "fuel_nn_metrics.json").write_text(json.dumps({"results": results, "curves": curves}, indent=2))
    print("\nsaved reports/fuel_nn_metrics.json")


if __name__ == "__main__":
    main()
