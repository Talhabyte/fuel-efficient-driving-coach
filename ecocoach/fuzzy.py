"""Mamdani fuzzy eco-score (proposal section 5.2), written from scratch.

* 4 inputs x 3 trapezoid/triangle membership functions
* 25 readable IF-THEN rules (proposal: "around 20 to 30")
* AND = min, implication = min (clipping), aggregation = max,
  defuzzification = centroid on 0..100
* vectorised: scores 10,000 trips in well under a second
* explains itself: rule firing strengths, points lost per habit

scripts/04_fuzzy.py checks this engine against scikit-fuzzy's
ControlSystem on the same rules; the two agree to within 0.01 points.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ----------------------------------------------------------------------------
# membership functions
# ----------------------------------------------------------------------------


def trapmf(x, a, b, c, d):
    """Trapezoid with feet a, d and shoulders b, c. a == b or c == d give a
    vertical edge, so shoulders at the ends of the universe work as expected."""
    x = np.asarray(x, float)
    if b > a:
        up = (x - a) / (b - a)
    else:
        up = np.where(x >= a, 1.0, 0.0)
    if d > c:
        down = (d - x) / (d - c)
    else:
        down = np.where(x <= d, 1.0, 0.0)
    return np.clip(np.minimum(np.minimum(up, 1.0), down), 0.0, 1.0)


def trimf(x, a, b, c):
    return trapmf(x, a, b, b, c)


@dataclass
class FuzzySet:
    name: str
    params: tuple  # 3 values = triangle, 4 = trapezoid

    def __call__(self, x):
        return trimf(x, *self.params) if len(self.params) == 3 else trapmf(x, *self.params)


@dataclass
class FuzzyVar:
    key: str
    label: str
    unit: str
    universe: tuple
    sets: list
    ideal: float  # value a perfect eco-driver would have (for "points lost")

    def set(self, name) -> FuzzySet:
        return next(s for s in self.sets if s.name == name)

    def grid(self, n=601):
        return np.linspace(self.universe[0], self.universe[1], n)


@dataclass
class Rule:
    antecedents: tuple   # ((var_key, set_name), ...) joined with AND
    consequent: str      # output set name
    source: str = ""     # "proposal" for the 4 example rules in the proposal

    def text(self, vars_by_key) -> str:
        parts = [f"{vars_by_key[k].label} is {s}" for k, s in self.antecedents]
        return "IF " + " AND ".join(parts) + f" THEN eco-score is {self.consequent}"


# ----------------------------------------------------------------------------
# the knowledge base
# ----------------------------------------------------------------------------
# Breakpoints were picked by looking at the distribution of the 7,725 training
# trips first (5th/25th/50th/75th/95th percentiles, see reports/fuzzy_report.json)
# and then rounded and adjusted by hand, as the proposal planned.
INPUTS = [
    FuzzyVar("avg_accel", "acceleration", "m/s²", (0.0, 3.0), [
        FuzzySet("Gentle",   (0.0, 0.0, 0.30, 0.45)),
        FuzzySet("Moderate", (0.30, 0.45, 0.65)),
        FuzzySet("Harsh",    (0.45, 0.65, 3.0, 3.0)),
    ], ideal=0.25),
    FuzzyVar("high_rpm_pct", "high-RPM time", "% of time above 3,000 rpm", (0.0, 100.0), [
        FuzzySet("Low",    (0.0, 0.0, 0.5, 2.5)),
        FuzzySet("Medium", (0.5, 2.5, 8.0)),
        FuzzySet("High",   (2.5, 8.0, 100.0, 100.0)),
    ], ideal=0.0),
    FuzzyVar("idle_pct", "idle time", "% of engine-on time", (0.0, 100.0), [
        FuzzySet("Low",    (0.0, 0.0, 6.0, 16.0)),
        FuzzySet("Medium", (6.0, 16.0, 32.0)),
        FuzzySet("High",   (16.0, 32.0, 100.0, 100.0)),
    ], ideal=3.0),
    FuzzyVar("speed_var", "change in speed", "km/h (30 s rolling std)", (0.0, 30.0), [
        FuzzySet("Steady",   (0.0, 0.0, 6.0, 9.0)),
        FuzzySet("Variable", (6.0, 9.0, 13.0)),
        FuzzySet("Erratic",  (9.0, 13.0, 30.0, 30.0)),
    ], ideal=5.0),
]
# Every input uses a Ruspini partition: neighbouring sets cross at 0.5 and
# always add up to 1, so there is no "dead zone" where one set fades out
# before the next one takes over (tests/test_ecocoach.py checks this).

OUTPUT = FuzzyVar("score", "eco-score", "0-100", (0.0, 100.0), [
    FuzzySet("Poor",      (0.0, 0.0, 20.0, 40.0)),
    FuzzySet("Average",   (25.0, 45.0, 65.0)),
    FuzzySet("Good",      (50.0, 67.5, 85.0)),
    FuzzySet("Excellent", (70.0, 88.0, 100.0, 100.0)),
], ideal=100.0)

A, R, I, V = "avg_accel", "high_rpm_pct", "idle_pct", "speed_var"
# Three complete 3x3 grids (acceleration x RPM, idle x acceleration,
# speed change x acceleration). Complete grids matter: an earlier version
# had "Variable speed AND Medium idle -> Average" with no Erratic
# counterpart, so driving MORE erratically removed a penalty and the score
# went up. With complete, monotone grids the score never rises by more than
# a fraction of a point when a habit gets worse.
RULES = [
    # acceleration x high RPM
    Rule(((A, "Gentle"), (R, "Low")), "Excellent", "proposal"),
    Rule(((A, "Gentle"), (R, "Medium")), "Good"),
    Rule(((A, "Gentle"), (R, "High")), "Average"),
    Rule(((A, "Moderate"), (R, "Low")), "Good"),
    Rule(((A, "Moderate"), (R, "Medium")), "Average"),
    Rule(((A, "Moderate"), (R, "High")), "Poor"),
    Rule(((A, "Harsh"), (R, "Low")), "Average"),
    Rule(((A, "Harsh"), (R, "Medium")), "Poor"),
    Rule(((A, "Harsh"), (R, "High")), "Poor", "proposal"),
    # idling x acceleration
    # Proposal rule 3 said "THEN Average". Training trips with >37 % idle use
    # 23-50 % more fuel per km than their car's normal, whatever the driver
    # does otherwise, so we strengthened it to Poor (reports/fuzzy_report.json).
    Rule(((I, "High"),), "Poor", "proposal (adjusted: Average -> Poor)"),
    Rule(((I, "Low"), (A, "Gentle")), "Excellent"),
    Rule(((I, "Low"), (A, "Moderate")), "Good"),
    Rule(((I, "Low"), (A, "Harsh")), "Average"),
    Rule(((I, "Medium"), (A, "Gentle")), "Good"),
    Rule(((I, "Medium"), (A, "Moderate")), "Average"),
    Rule(((I, "Medium"), (A, "Harsh")), "Poor"),
    # change in speed x acceleration
    Rule(((V, "Steady"), (A, "Gentle")), "Excellent"),
    Rule(((V, "Steady"), (A, "Moderate")), "Good"),
    Rule(((V, "Steady"), (A, "Harsh")), "Average"),
    Rule(((V, "Variable"), (A, "Gentle")), "Good"),
    Rule(((V, "Variable"), (A, "Moderate")), "Average"),
    Rule(((V, "Variable"), (A, "Harsh")), "Poor"),
    Rule(((V, "Erratic"), (A, "Gentle")), "Average"),
    Rule(((V, "Erratic"), (A, "Moderate")), "Average", "proposal"),
    Rule(((V, "Erratic"), (A, "Harsh")), "Poor"),
]

GOOD_SETS = {"Gentle", "Low", "Steady"}  # an antecedent in these is not a "bad habit"


# ----------------------------------------------------------------------------
# the engine
# ----------------------------------------------------------------------------
class MamdaniFIS:
    def __init__(self, inputs=INPUTS, output=OUTPUT, rules=RULES, resolution=1001):
        self.inputs = list(inputs)
        self.vars = {v.key: v for v in self.inputs}
        self.output = output
        self.rules = list(rules)
        self.y = np.linspace(*output.universe, resolution)
        self.out_mf = np.stack([s(self.y) for s in output.sets])          # (K, Y)
        self.out_names = [s.name for s in output.sets]
        self.out_centroid = {s.name: float((self.out_mf[k] * self.y).sum() / self.out_mf[k].sum())
                             for k, s in enumerate(output.sets)}
        self._cons = np.array([self.out_names.index(r.consequent) for r in self.rules])
        self.best_score = float(self.score({v.key: np.array([v.ideal]) for v in self.inputs})[0])

    # -- inference -------------------------------------------------------------
    def memberships(self, X: dict) -> dict:
        """{var: {set: (N,) degrees}}; inputs are clipped to their universe."""
        out = {}
        for v in self.inputs:
            x = np.clip(np.atleast_1d(np.asarray(X[v.key], float)), *v.universe)
            out[v.key] = {s.name: s(x) for s in v.sets}
        return out

    def strengths(self, mu: dict) -> np.ndarray:
        """(N, R) rule firing strengths with AND = min."""
        cols = []
        for r in self.rules:
            w = None
            for k, s in r.antecedents:
                w = mu[k][s] if w is None else np.minimum(w, mu[k][s])
            cols.append(w)
        return np.stack(cols, axis=1)

    def aggregate(self, w: np.ndarray) -> np.ndarray:
        """(N, Y) aggregated output: clip each set at its strongest rule, take max."""
        K = len(self.out_names)
        level = np.zeros((w.shape[0], K))
        for k in range(K):
            m = self._cons == k
            if m.any():
                level[:, k] = w[:, m].max(axis=1)
        return np.max(np.minimum(level[:, :, None], self.out_mf[None, :, :]), axis=1)

    def score(self, X: dict, chunk: int = 4000) -> np.ndarray:
        n = len(np.atleast_1d(X[self.inputs[0].key]))
        out = np.empty(n)
        for i in range(0, n, chunk):
            Xi = {k: np.atleast_1d(np.asarray(X[k], float))[i:i + chunk] for k in self.vars}
            agg = self.aggregate(self.strengths(self.memberships(Xi)))
            den = agg.sum(axis=1)
            out[i:i + chunk] = np.where(den > 0, (agg * self.y).sum(axis=1) / np.maximum(den, 1e-12), 50.0)
        return out

    # -- explanation -----------------------------------------------------------
    def explain(self, x: dict) -> dict:
        """Everything the dashboard needs to show how one trip was scored."""
        X = {k: np.array([float(x[k])]) for k in self.vars}
        mu = self.memberships(X)
        w = self.strengths(mu)[0]
        agg = self.aggregate(w[None, :])[0]
        score = float((agg * self.y).sum() / agg.sum()) if agg.sum() > 0 else 50.0

        # rule "blame": how hard a rule pulls the score below Excellent
        top = self.out_centroid["Excellent"]
        rules = []
        for r, wi in zip(self.rules, w):
            rules.append({"text": r.text(self.vars), "strength": float(wi),
                          "consequent": r.consequent, "source": r.source,
                          "blame": float(wi * (top - self.out_centroid[r.consequent]))})
        habit_blame = {k: 0.0 for k in self.vars}
        for r, info in zip(self.rules, rules):
            bad = [k for k, s in r.antecedents if s not in GOOD_SETS]
            for k in bad:
                habit_blame[k] += info["blame"] / len(bad)

        # points lost: the gap to the best possible score, shared out in
        # proportion to blame, so the numbers add up to (best - score)
        gap = max(0.0, self.best_score - score)
        total = sum(habit_blame.values())
        points_lost = {k: (gap * b / total if total > 0 else 0.0) for k, b in habit_blame.items()}

        return {
            "score": score,
            "memberships": {k: {s: float(m[0]) for s, m in d.items()} for k, d in mu.items()},
            "rules": rules,
            "habit_blame": habit_blame,
            "points_lost": points_lost,
            "aggregated": agg,
            "y": self.y,
        }


def score_label(score: float) -> str:
    if score >= 75:
        return "Excellent"
    if score >= 60:
        return "Good"
    if score >= 45:
        return "Average"
    return "Poor"
