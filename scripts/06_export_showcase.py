"""Step 6 - export the headline results as small JSON files for the online
results page. Every number is read from the reports written by steps 1-5.

Output: reports/showcase/{headline,models,fuel_nn,bands,goals}.json
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecocoach import config as C  # noqa: E402

CODE = Path(__file__).read_text()


def dump(name, rows, inputs):
    out = C.REPORT_DIR / "showcase"
    out.mkdir(exist_ok=True)
    meta = [{"label": Path(__file__).name, "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": ", ".join(inputs)}]
    (out / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, indent=1))


def main():
    rd = C.REPORT_DIR
    s = json.loads((rd / "results_summary.json").read_text())
    fz = json.loads((rd / "fuzzy_report.json").read_text())
    comp = json.loads((rd / "model_comparison.json").read_text())
    nn = s["fuel_nn"]
    by = {c["model"]: c for c in comp}
    band = fz["test_efficiency_by_band"]
    res = pd.read_parquet(rd / "test_trip_coaching.parquet")
    d = s["data"]

    head = [
        {"metric": "raw_rows_m", "value": round(d["raw_rows"] / 1e6, 1)},
        {"metric": "clean_trips", "value": d["clean_trips"]},
        {"metric": "clean_cars", "value": d["clean_cars"]},
        {"metric": "km", "value": d["km"]},
        {"metric": "test_cars", "value": d["split_cars"]["test"]},
        {"metric": "test_trips", "value": s["coaching_test_trips"]["trips"]},
        {"metric": "score_rho", "value": round(fz["spearman"]["test"]["score_vs_efficiency_ratio"], 2)},
        {"metric": "excellent_vs_poor_pct", "value": round(100 * (1 - band["median"]["Excellent"] / band["median"]["Poor"]))},
        {"metric": "nn_r2", "value": round(nn["virtual"]["mlp"]["R2"], 3)},
        {"metric": "lr_r2", "value": round(nn["virtual"]["linear"]["R2"], 3)},
        {"metric": "leak_lr_r2", "value": round(nn["proposed"]["linear"]["R2"], 4)},
        {"metric": "anfis_rmse", "value": round(by["ANFIS (learned)"]["RMSE"], 3)},
        {"metric": "mamdani_rmse", "value": round(by["Mamdani FIS (hand-made)"]["RMSE"], 3)},
        {"metric": "median_saving_pct", "value": round(s["coaching_test_trips"]["median_potential_saving_pct"], 1)},
        {"metric": "engine_err_l", "value": d["engine_size_from_physics"]["median_abs_error_L"]},
        {"metric": "skfuzzy_diff", "value": round(s["skfuzzy_crosscheck"]["max_abs_diff"], 3)},
    ]
    dump("headline", head, ["reports/results_summary.json", "reports/fuzzy_report.json",
                            "reports/model_comparison.json"])

    dump("models", [{"model": c["model"], "rmse": round(c["RMSE"], 3), "r2": round(c["R2"], 3),
                     "rules": c["rules"], "parameters": c["parameters"]} for c in comp],
         ["reports/model_comparison.json"])

    rows = []
    for k, lab in [("proposed", "With MAF (as proposed)"), ("virtual", "Virtual sensor (no MAF)")]:
        for m, ml in [("linear", "Linear regression"), ("mlp", "MLP 6-64-32-1")]:
            rows.append({"setting": lab, "model": ml, "r2": round(nn[k][m]["R2"], 4),
                         "trip_error_pct": round(nn[k][m]["trip_litres_median_abs_pct_err"], 1)})
    dump("fuel_nn", rows, ["reports/fuel_nn_metrics.json"])

    res["band"] = pd.cut(res["score"], [0, 45, 60, 75, 100], labels=["Poor", "Average", "Good", "Excellent"])
    g = res.groupby("band", observed=False).agg(trips=("score", "size"), saving=("save_combined", "median"),
                                                ratio=("eff_ratio", "median")).reset_index()
    dump("bands", [{"band": str(r.band), "trips": int(r.trips), "median_saving_pct": round(float(r.saving), 1),
                    "fuel_vs_normal": round(float(r.ratio), 3)} for r in g.itertuples()],
         ["reports/test_trip_coaching.parquet"])

    dump("goals", [{"goal": x["goal"], "result": x["result"], "status": x["status"]} for x in s["goals"]],
         ["reports/results_summary.json"])
    print("wrote reports/showcase/*.json")


if __name__ == "__main__":
    main()
