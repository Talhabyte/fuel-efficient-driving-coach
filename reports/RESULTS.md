# Results (all numbers on cars never used for training)

| Goal (proposal §7) | Result | Status |
|---|---|---|
| NN fuel prediction R² ≥ 0.85 on unseen cars, better than linear regression | R² = 0.846 (linear 0.728) with MAF removed; 0.9998 with MAF (but linear also gets 1.0000: the target is computed from MAF) | narrowly missed (honest setting, 0.004 short); beats linear regression |
| Score agrees with fuel use: Spearman ρ ≤ −0.5 | ρ = -0.54 vs fuel/km relative to the car's normal; ρ = -0.41 vs raw L/100km | met (efficiency ratio); not met for raw L/100km, which mostly reflects car type and road |
| ANFIS has less error than the hand-made fuzzy system, rules still readable | RMSE 0.170 vs 0.205; 81 rules (36 carry 95% of firing) vs 25 | met for error; readability is lower (linear consequents, more rules) |
| At least 80% of tips correct on 20 trips checked by hand | audit sheet generated: reports/tip_audit_sheet.md (to be marked by the group) | pending manual check |

## Trip efficiency models (test cars)

| Model | RMSE | MAE | R² | Spearman | Rules | Parameters | Interpretability |
|---|---|---|---|---|---|---|---|
| Mamdani FIS (hand-made) | 0.205 | 0.140 | 0.210 | 0.541 | 25 | 46 | 25 plain-language rules; every score can be traced to fired rules |
| ANFIS (learned) | 0.170 | 0.122 | 0.454 | 0.579 | 81 | 429 | 81 rules with learned MFs; 36 rules carry 95% of firing; consequents are equations |
| MLP 4-64-32-1 | 0.171 | 0.124 | 0.448 | 0.577 | 0 | 2433 | black box; no rules |
| Linear regression | 0.177 | 0.125 | 0.412 | 0.570 | 0 | 5 | 4 weights; readable but cannot express interactions |
| No model (always 1.0) | 0.234 | 0.152 | -0.030 | – | 0 | 1 | reference only |

## Fuel network (test cars, per second)

| Inputs | Model | R² | MAE (L/h) | Trip litres, median error |
|---|---|---|---|---|
| with MAF (as proposed) | Linear regression | 1.0000 | 0.000 | 0.0% |
| with MAF (as proposed) | MLP 6-64-32-1 | 0.9998 | 0.042 | 0.5% |
| without MAF + engine size | Linear regression | 0.7284 | 1.253 | 7.2% |
| without MAF + engine size | MLP 6-64-32-1 | 0.8464 | 0.832 | 6.3% |

## Coaching on test trips

- 1472 test trips coached; median potential saving 13.9%
- Potential saving by score band (median %): {'Poor': 17.8, 'Average': 13.9, 'Good': 9.4, 'Excellent': 3.4}
- Most common top tip: {'Acceleration': 1043, 'Idling': 318, 'Speed changes': 52, '(none)': 31, 'High RPM': 28}
- Score vs potential saving: Spearman ρ = -0.56
