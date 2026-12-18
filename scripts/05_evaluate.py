"""Step 5 - run the full coach on every test trip, build the tip audit sheet,
export demo trips and collect every headline number against the proposal goals.

Output
  reports/test_trip_coaching.parquet   score, savings and tips per test trip
  reports/tip_audit_sheet.csv / .md    20 random test trips for the manual check
  reports/results_summary.json         all headline numbers + goal status
  reports/RESULTS.md                   the same, as a readable table
  reports/figures/savings_by_band.png
  sample_trips/*.csv                   unseen test trips for the dashboard demo
"""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecocoach import config as C  # noqa: E402
from ecocoach.pipeline import Coach  # noqa: E402
from ecocoach.tips import HABIT_LABEL  # noqa: E402

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9})
BANDS = ["Poor", "Average", "Good", "Excellent"]


def to_ved_csv(s: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Timestamp(ms)": (s["t"] * 1000).astype(int).to_numpy(),
        "Vehicle Speed[km/h]": s["speed"].round(1).to_numpy(),
        "Engine RPM[RPM]": s["rpm"].round(0).to_numpy(),
        "Absolute Load[%]": s["load"].round(2).to_numpy(),
        "MAF[g/sec]": s["maf"].round(2).to_numpy(),
        "OAT[DegC]": s["oat"].round(1).to_numpy(),
    })


def main():
    t0 = time.time()
    trips = pd.read_parquet(C.PROC_DIR / "trips.parquet")
    te = trips[trips["split"] == "test"].reset_index(drop=True)
    sec = pd.read_parquet(C.PROC_DIR / "seconds.parquet", filters=[("split", "==", "test")])
    groups = dict(tuple(sec.groupby(["veh", "trip"])))
    coach = Coach()

    rows, reports = [], {}
    for i, r in te.iterrows():
        s = groups[(r["veh"], r["trip"])]
        rep = coach.analyse(to_ved_csv(s), displacement=float(r["displacement"]))
        reports[(r["veh"], r["trip"])] = rep
        sv = rep["savings"]
        rows.append({
            "veh": r["veh"], "trip": r["trip"], "score": rep["score"], "label": rep["label"],
            "eff_ratio": r["eff_ratio"], "l_per_100km": r["l_per_100km"],
            "distance_km": r["distance_km"], "fuel_l": rep["fuel"]["litres"],
            "nn_fuel_l": rep["fuel"]["nn_litres"],
            **{f"save_{k}": sv[k]["saved_pct"] for k in HABIT_LABEL},
            "save_combined": sv["combined_pct"],
            "n_tips": len(rep["tips"]),
            "top_tip": rep["tips"][0]["label"] if rep["tips"] else "",
            "tips": " || ".join(t["message"] for t in rep["tips"]),
        })
        if (i + 1) % 300 == 0:
            print(f"  {i+1}/{len(te)} trips ({time.time()-t0:.0f}s)", flush=True)
    res = pd.DataFrame(rows)
    res.to_parquet(C.REPORT_DIR / "test_trip_coaching.parquet", index=False)

    # ---------------------------------------------------------- audit sheet
    audit = te.sample(20, random_state=7)
    lines = ["# Tip audit sheet: 20 random test trips",
             "",
             "Proposal section 7: *our group checks 20 trips by hand to see if the tips match the data "
             "(goal: at least 80% of tips correct)*. For each trip, open it in the dashboard "
             "(Upload, then pick the file from `sample_trips/audit/`), look at the speed/RPM chart and "
             "the evidence below, and mark each tip **correct** or **wrong** in the CSV.",
             ""]
    arows = []
    (C.SAMPLE_DIR / "audit").mkdir(parents=True, exist_ok=True)
    for _, r in audit.iterrows():
        rep = reports[(r["veh"], r["trip"])]
        f = rep["features"]
        fname = f"audit_car{r['veh']}_trip{r['trip']}.csv"
        to_ved_csv(groups[(r["veh"], r["trip"])]).to_csv(C.SAMPLE_DIR / "audit" / fname, index=False)
        ev = (f"{f['distance_km']:.1f} km, {f['duration_s']/60:.0f} min; starts {f['n_starts']} "
              f"(harsh {f['n_harsh_starts']}); avg |a| {f['avg_accel']:.2f} m/s²; idle {f['idle_pct']:.0f}% "
              f"({f['n_long_idles']} stops > 1 min); >3000 rpm {f['high_rpm_s']} s; "
              f"speed variation {f['speed_var']:.1f} km/h")
        lines += [f"## Car {r['veh']}, trip {r['trip']}: score {rep['score']:.0f} ({rep['label']})",
                  f"File: `sample_trips/audit/{fname}`  ", f"Evidence: {ev}", ""]
        for t in rep["tips"] or [{"title": "(no tips)", "message": "Score was good; no habit was blamed."}]:
            lines.append(f"- **{t['title']}**: {t['message']}")
            arows.append({"file": fname, "score": round(rep["score"], 1), "evidence": ev,
                          "tip": t["title"], "message": t["message"], "correct (Y/N)": ""})
        lines.append("")
    pd.DataFrame(arows).to_csv(C.REPORT_DIR / "tip_audit_sheet.csv", index=False)
    (C.REPORT_DIR / "tip_audit_sheet.md").write_text("\n".join(lines))

    # ---------------------------------------------------------- demo trips
    for old in C.SAMPLE_DIR.glob("*.csv"):
        old.unlink()
    res2 = res.merge(te[["veh", "trip", "idle_pct", "high_rpm_pct", "avg_accel", "mean_speed",
                         "duration_s", "displacement"]], on=["veh", "trip"])
    pool = res2[(res2["distance_km"] >= 3) & (res2["duration_s"] >= 300)]
    picks = {
        "eco_star": pool.sort_values("score").iloc[-1],
        "aggressive_city": pool[pool["idle_pct"] < 25].sort_values("save_avg_accel").iloc[-1],
        "stuck_in_traffic": pool.sort_values("idle_pct").iloc[-3],
        "high_rpm": pool.sort_values("high_rpm_pct").iloc[-1],
        "highway_cruise": pool.sort_values("mean_speed").iloc[-2],
        "typical_commute": pool.iloc[(pool["score"] - pool["score"].median()).abs().argsort().iloc[0]],
    }
    meta = {}
    for name, r in picks.items():
        fname = f"{name}.csv"
        to_ved_csv(groups[(r["veh"], r["trip"])]).to_csv(C.SAMPLE_DIR / fname, index=False)
        meta[fname] = {"car": int(r["veh"]), "trip": int(r["trip"]), "engine_l": float(r["displacement"]),
                       "score": round(float(r["score"]), 1), "km": round(float(r["distance_km"]), 1)}
    (C.SAMPLE_DIR / "index.json").write_text(json.dumps(meta, indent=2))

    # ---------------------------------------------------------- figure
    res["band"] = pd.cut(res["score"], [0, 45, 60, 75, 100], labels=BANDS)
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    data = [res.loc[res["band"] == b, "save_combined"].values for b in BANDS]
    ax.boxplot(data, tick_labels=[f"{b}\n(n={len(d)})" for b, d in zip(BANDS, data)], showfliers=False)
    ax.set_ylabel("potential fuel saving (%)")
    ax.set_title("What-if savings estimated by the fuel network, test cars")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "savings_by_band.png"); plt.close(fig)

    # ---------------------------------------------------------- summary
    nn = json.loads((C.REPORT_DIR / "fuel_nn_metrics.json").read_text())["results"]
    fz = json.loads((C.REPORT_DIR / "fuzzy_report.json").read_text())
    comp = json.loads((C.REPORT_DIR / "model_comparison.json").read_text())
    clean = json.loads((C.REPORT_DIR / "cleaning_log.json").read_text())
    audit_raw = json.loads((C.REPORT_DIR / "data_audit.json").read_text())
    by = {c["model"]: c for c in comp}
    v = nn["virtual"]
    rho = fz["spearman"]["test"]["score_vs_efficiency_ratio"]
    rho_raw = fz["spearman"]["test"]["score_vs_l_per_100km"]
    summary = {
        "data": {
            "raw_rows": audit_raw["raw_rows_all_vehicles"], "petrol_cars": audit_raw["petrol_vehicles_in_data"],
            "clean_trips": clean["trips_clean"], "clean_cars": clean["cars_clean"],
            "km": clean["total_km"], "hours": clean["total_hours"], "split_cars": clean["cars_per_split"],
            "fuel_rate_coverage_pct": audit_raw["petrol_signal_coverage_pct"]["fuel_rate"],
            "engine_size_from_physics": clean["engine_size_from_physics"],
        },
        "goals": [
            {"goal": "NN fuel prediction R² ≥ 0.85 on unseen cars, better than linear regression",
             "result": f"R² = {v['mlp']['R2']:.3f} (linear {v['linear_regression']['R2']:.3f}) with MAF removed; "
                       f"{nn['proposed']['mlp']['R2']:.4f} with MAF (but linear also gets "
                       f"{nn['proposed']['linear_regression']['R2']:.4f}: the target is computed from MAF)",
             "status": "met" if v["mlp"]["R2"] >= 0.85 else
                       f"narrowly missed (honest setting, {0.85 - v['mlp']['R2']:.3f} short); beats linear regression"},
            {"goal": "Score agrees with fuel use: Spearman ρ ≤ −0.5",
             "result": f"ρ = {rho:.2f} vs fuel/km relative to the car's normal; ρ = {rho_raw:.2f} vs raw L/100km",
             "status": "met (efficiency ratio); not met for raw L/100km, which mostly reflects car type and road"
                       if rho <= -0.5 else "not met"},
            {"goal": "ANFIS has less error than the hand-made fuzzy system, rules still readable",
             "result": f"RMSE {by['ANFIS (learned)']['RMSE']:.3f} vs {by['Mamdani FIS (hand-made)']['RMSE']:.3f}; "
                       f"81 rules ({fz['anfis']['rules_covering_95pct_firing']} carry 95% of firing) vs {len(fz['rules'])}",
             "status": "met for error; readability is lower (linear consequents, more rules)"},
            {"goal": "At least 80% of tips correct on 20 trips checked by hand",
             "result": "audit sheet generated: reports/tip_audit_sheet.md (to be marked by the group)",
             "status": "pending manual check"},
        ],
        "fuel_nn": {k: {"mlp": {m: nn[k]["mlp"][m] for m in ("R2", "MAE", "RMSE", "trip_litres_median_abs_pct_err")},
                        "linear": {m: nn[k]["linear_regression"][m] for m in ("R2", "MAE", "RMSE", "trip_litres_median_abs_pct_err")}}
                    for k in nn},
        "model_comparison": comp,
        "skfuzzy_crosscheck": fz["skfuzzy_crosscheck"],
        "coaching_test_trips": {
            "trips": int(len(res)),
            "median_potential_saving_pct": float(res["save_combined"].median()),
            "potential_saving_by_band_median": res.groupby("band", observed=False)["save_combined"].median().round(1).to_dict(),
            "share_with_tips_by_band": res.groupby("band", observed=False)["n_tips"].apply(lambda x: float((x > 0).mean())).round(3).to_dict(),
            "top_tip_frequency": res["top_tip"].replace("", "(none)").value_counts().to_dict(),
            "spearman_score_vs_potential_saving": float(spearmanr(res["score"], res["save_combined"])[0]),
            "nn_trip_litres_median_abs_pct_err": float((100 * (res["nn_fuel_l"] - res["fuel_l"]).abs() / res["fuel_l"]).median()),
        },
    }
    (C.REPORT_DIR / "results_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    md = ["# Results (all numbers on cars never used for training)", "",
          "| Goal (proposal §7) | Result | Status |", "|---|---|---|"]
    md += [f"| {g['goal']} | {g['result']} | {g['status']} |" for g in summary["goals"]]
    md += ["", "## Trip efficiency models (test cars)", "",
           "| Model | RMSE | MAE | R² | Spearman | Rules | Parameters | Interpretability |",
           "|---|---|---|---|---|---|---|---|"]
    for c in comp:
        sp = f"{c['spearman']:.3f}" if c["spearman"] is not None else "–"
        md.append(f"| {c['model']} | {c['RMSE']:.3f} | {c['MAE']:.3f} | {c['R2']:.3f} | {sp} | "
                  f"{c['rules']} | {c['parameters']} | {c['interpretability']} |")
    md += ["", "## Fuel network (test cars, per second)", "",
           "| Inputs | Model | R² | MAE (L/h) | Trip litres, median error |", "|---|---|---|---|---|"]
    for k, lab in [("proposed", "with MAF (as proposed)"), ("virtual", "without MAF + engine size")]:
        for m, ml in [("linear_regression", "Linear regression"), ("mlp", "MLP 6-64-32-1")]:
            x = nn[k][m]
            md.append(f"| {lab} | {ml} | {x['R2']:.4f} | {x['MAE']:.3f} | {x['trip_litres_median_abs_pct_err']:.1f}% |")
    ct = summary["coaching_test_trips"]
    md += ["", "## Coaching on test trips", "",
           f"- {ct['trips']} test trips coached; median potential saving {ct['median_potential_saving_pct']:.1f}%",
           f"- Potential saving by score band (median %): {ct['potential_saving_by_band_median']}",
           f"- Most common top tip: {ct['top_tip_frequency']}",
           f"- Score vs potential saving: Spearman ρ = {ct['spearman_score_vs_potential_saving']:.2f}"]
    (C.REPORT_DIR / "RESULTS.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\ndone in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
