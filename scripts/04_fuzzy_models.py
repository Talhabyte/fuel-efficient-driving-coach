"""Step 4 - Mamdani eco-score, ANFIS, and the 3-way model comparison.

Everything is trained on the training cars, tuned on the validation cars and
reported on the 20 test cars nobody looked at.

Output
  models/anfis.{pt,json}, models/trip_models.joblib
  reports/fuzzy_report.json, reports/model_comparison.json
  reports/figures/{mf_hand_vs_anfis,score_vs_efficiency,rule_usage,model_comparison}.png
"""
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.neural_network import MLPRegressor  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecocoach import config as C  # noqa: E402
from ecocoach.anfis import train_anfis  # noqa: E402
from ecocoach.fuel_nn import regression_metrics  # noqa: E402
from ecocoach.fuzzy import INPUTS, OUTPUT, RULES, MamdaniFIS  # noqa: E402

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9})
BLUE, GREY, ORANGE, GREEN = "#2a6fdb", "#9aa0a6", "#e8710a", "#188038"


def skfuzzy_crosscheck(fis: MamdaniFIS, trips: pd.DataFrame, n=200):
    """Build the same system in scikit-fuzzy and compare scores."""
    import skfuzzy.control as ctrl
    ants = {}
    for v in INPUTS:
        u = np.linspace(*v.universe, 30001)
        a = ctrl.Antecedent(u, v.key)
        for s in v.sets:
            a[s.name] = s(u)
        ants[v.key] = a
    out = ctrl.Consequent(fis.y, "score", defuzzify_method="centroid")
    for s in OUTPUT.sets:
        out[s.name] = s(fis.y)
    rules = []
    for r in RULES:
        term = None
        for k, s in r.antecedents:
            term = ants[k][s] if term is None else (term & ants[k][s])
        rules.append(ctrl.Rule(term, out[r.consequent]))
    sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))
    sample = trips.sample(n, random_state=C.SEED)
    sk = []
    for _, row in sample.iterrows():
        for v in INPUTS:
            sim.input[v.key] = float(np.clip(row[v.key], *v.universe))
        sim.compute()
        sk.append(sim.output["score"])
    ours = fis.score({k: sample[k].values for k in fis.vars})
    diff = np.abs(np.array(sk) - ours)
    return {"trips_compared": n, "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean())}


def main():
    t0 = time.time()
    trips = pd.read_parquet(C.PROC_DIR / "trips.parquet")
    feats = C.FUZZY_INPUTS
    sp = {s: trips[trips["split"] == s].copy() for s in ("train", "val", "test")}
    report = {}

    # ------------------------------------------------------------------ Mamdani
    fis = MamdaniFIS()
    t1 = time.time()
    trips["score"] = fis.score({k: trips[k].values for k in feats})
    report["mamdani_ms_per_1000_trips"] = round(1000 * (time.time() - t1) / len(trips) * 1000, 2)
    for s in sp:
        sp[s]["score"] = trips.loc[sp[s].index, "score"]
    print("scikit-fuzzy cross-check ...", flush=True)
    try:
        report["skfuzzy_crosscheck"] = skfuzzy_crosscheck(fis, sp["test"])
    except Exception as e:  # keep the pipeline running if skfuzzy changes API
        report["skfuzzy_crosscheck"] = {"error": repr(e)}
    print("  ", report["skfuzzy_crosscheck"], flush=True)

    report["input_percentiles_train"] = sp["train"][feats].quantile(
        [.05, .25, .5, .75, .95]).round(3).to_dict()
    report["rules"] = []
    W = fis.strengths(fis.memberships({k: sp["train"][k].values for k in feats}))
    for j, r in enumerate(fis.rules):
        report["rules"].append({
            "id": j + 1, "text": r.text(fis.vars), "source": r.source,
            "fires_on_pct_trips": round(float(100 * (W[:, j] > 0.1).mean()), 1),
            "mean_strength": round(float(W[:, j].mean()), 3)})
    report["spearman"] = {
        s: {"score_vs_efficiency_ratio": float(spearmanr(d["score"], d["eff_ratio"])[0]),
            "score_vs_l_per_100km": float(spearmanr(d["score"], d["l_per_100km"])[0]),
            "n_trips": int(len(d))} for s, d in sp.items()}
    # what the score means in fuel: median efficiency ratio by score band
    bands = pd.cut(sp["test"]["score"], [0, 45, 60, 75, 100], labels=["Poor", "Average", "Good", "Excellent"])
    report["test_efficiency_by_band"] = sp["test"].groupby(bands, observed=False)["eff_ratio"].agg(
        ["median", "count"]).round(3).to_dict()
    print("Mamdani spearman:", {s: round(v["score_vs_efficiency_ratio"], 3) for s, v in report["spearman"].items()})

    # ------------------------------------------------------------------- ANFIS
    print("training ANFIS ...", flush=True)
    Xtr, ytr = sp["train"][feats].values, sp["train"]["eff_ratio"].values
    Xva, yva = sp["val"][feats].values, sp["val"]["eff_ratio"].values
    Xte, yte = sp["test"][feats].values, sp["test"]["eff_ratio"].values
    anfis, ahist = train_anfis(Xtr, ytr, Xva, yva, feats)
    anfis.save(C.MODEL_DIR / "anfis")
    usage = anfis.rule_usage(np.asarray(Xtr, np.float32))
    order = np.argsort(usage)[::-1]
    cum = np.cumsum(usage[order])
    n95 = int(np.searchsorted(cum, 0.95) + 1)
    report["anfis"] = {
        "rules": int(anfis.n_rules), "rules_covering_95pct_firing": n95,
        "parameters": int(anfis.centers.numel() * 2 + anfis.theta.numel()),
        "epochs": len(ahist), "learned_mfs": anfis.mf_params(),
        "top_rules": [{"text": anfis.rule_text(int(r)), "usage": float(usage[r])} for r in order[:8]],
    }

    # ---------------------------------------------------- comparison (test cars)
    # Mamdani outputs a score, not a ratio: map it with a straight line fitted
    # on the training trips so all models are judged in the same units.
    cal = LinearRegression().fit(sp["train"][["score"]], ytr)
    preds = {
        "Mamdani FIS (hand-made)": cal.predict(sp["test"][["score"]]),
        "ANFIS (learned)": anfis.predict(Xte),
    }
    mlp = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True,
                                                       max_iter=500, random_state=C.SEED))
    mlp.fit(Xtr, ytr)
    lin = LinearRegression().fit(Xtr, ytr)
    preds["MLP 4-64-32-1"] = mlp.predict(Xte)
    preds["Linear regression"] = lin.predict(Xte)
    preds["No model (always 1.0)"] = np.full(len(yte), float(np.median(ytr)))
    explain = {
        "Mamdani FIS (hand-made)": (len(RULES), sum(len(s.params) for v in INPUTS for s in v.sets) + 2,
                                    f"{len(RULES)} plain-language rules; every score can be traced to fired rules"),
        "ANFIS (learned)": (report["anfis"]["rules"], report["anfis"]["parameters"],
                            f"81 rules with learned MFs; {n95} rules carry 95% of firing; consequents are equations"),
        "MLP 4-64-32-1": (0, int(sum(c.size for c in mlp[-1].coefs_) + sum(b.size for b in mlp[-1].intercepts_)),
                          "black box; no rules"),
        "Linear regression": (0, 5, "4 weights; readable but cannot express interactions"),
        "No model (always 1.0)": (0, 1, "reference only"),
    }
    comp = []
    for name, p in preds.items():
        m = regression_metrics(yte, p)
        comp.append({"model": name, **m,
                     "spearman": float(spearmanr(p, yte)[0]) if np.ptp(p) > 1e-9 else None,
                     "rules": explain[name][0], "parameters": explain[name][1],
                     "interpretability": explain[name][2]})
    report["calibration"] = {"intercept": float(cal.intercept_), "slope_per_point": float(cal.coef_[0])}
    joblib.dump({"mlp": mlp, "linear": lin, "calibration": cal, "features": feats},
                C.MODEL_DIR / "trip_models.joblib")
    (C.REPORT_DIR / "model_comparison.json").write_text(json.dumps(comp, indent=2))
    (C.REPORT_DIR / "fuzzy_report.json").write_text(json.dumps(report, indent=2, default=float))
    trips[["veh", "trip", "split", "score"]].to_parquet(C.PROC_DIR / "trip_scores.parquet", index=False)
    print(pd.DataFrame(comp)[["model", "RMSE", "MAE", "R2", "spearman", "rules", "parameters"]].round(4).to_string())

    # ------------------------------------------------------------------ figures
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.8))
    lm = report["anfis"]["learned_mfs"]
    for ax, v in zip(axes, INPUTS):
        lo, hi = np.percentile(trips[v.key], [0.5, 99.5])
        x = np.linspace(0, max(hi * 1.1, 1e-3), 400)
        for s, col in zip(v.sets, [GREEN, ORANGE, "#d93025"]):
            ax.plot(x, s(x), color=col, lw=1.8, label=f"{s.name} (hand)")
        for g, col in zip(lm[v.key], [GREEN, ORANGE, "#d93025"]):
            ax.plot(x, np.exp(-0.5 * ((x - g["center"]) / g["sigma"]) ** 2), "--", color=col, lw=1.2)
        ax2 = ax.twinx()
        ax2.hist(sp["train"][v.key].clip(upper=x[-1]), bins=40, color=GREY, alpha=0.25)
        ax2.set_yticks([])
        ax.set_title(f"{v.label} ({v.unit})", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=6, loc="center right")
    fig.suptitle("Membership functions: hand-made (solid) vs learned by ANFIS (dashed); grey = training trips", fontsize=9)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "mf_hand_vs_anfis.png")
    plt.close(fig)

    te = sp["test"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].scatter(te["score"], te["eff_ratio"], s=4, alpha=0.3, color=BLUE)
    ax[0].axhline(1, color="k", lw=0.6)
    ax[0].set_xlabel("Mamdani eco-score"); ax[0].set_ylabel("fuel/km ÷ car's normal fuel/km")
    ax[0].set_title(f"Test cars: Spearman ρ = {report['spearman']['test']['score_vs_efficiency_ratio']:.2f}")
    groups = [te.loc[bands == b, "eff_ratio"].values for b in ["Poor", "Average", "Good", "Excellent"]]
    ax[1].boxplot(groups, tick_labels=["Poor", "Average", "Good", "Excellent"], showfliers=False)
    ax[1].axhline(1, color="k", lw=0.6)
    ax[1].set_title("Fuel use relative to the car's normal, by score band")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "score_vs_efficiency.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    rr = report["rules"][::-1]
    ax.barh([f"R{r['id']}" for r in rr], [r["fires_on_pct_trips"] for r in rr],
            color=[ORANGE if "proposal" in r["source"] else BLUE for r in rr])
    ax.set_xlabel("% of training trips where the rule fires (strength > 0.1)")
    ax.set_title("Rule usage (orange = example rules from the proposal)")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "rule_usage.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3))
    cdf = pd.DataFrame(comp)
    ax.barh(cdf["model"][::-1], cdf["RMSE"][::-1], color=[GREY, GREY, BLUE, ORANGE, GREEN][::-1])
    for i, v in enumerate(cdf["RMSE"][::-1]):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=8)
    ax.set_xlabel("RMSE on test cars (efficiency ratio)")
    ax.set_title("Predicting how efficient a trip was")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "model_comparison.png"); plt.close(fig)
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
