"""Fuel-Efficient Driving Coach - Streamlit dashboard.

    streamlit run app.py
"""
from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ecocoach import config as C
from ecocoach.fuzzy import INPUTS, OUTPUT
from ecocoach.pipeline import Coach

st.set_page_config(page_title="Fuel-Efficient Driving Coach", page_icon="⛽", layout="wide")

BLUE, RED, AMBER, GREEN, GREY = "#2a6fdb", "#d93025", "#f9ab00", "#1e8e3e", "#9aa0a6"
BAND_COLOR = {"Poor": RED, "Average": AMBER, "Good": "#7cb342", "Excellent": GREEN}
SET_COLORS = [GREEN, AMBER, RED]
HABIT_ICON = {"avg_accel": "🚀", "idle_pct": "⏸️", "high_rpm_pct": "🔴", "speed_var": "〰️"}

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1350px}
h1, h2, h3 {letter-spacing: -0.01em}
.hero {background: linear-gradient(120deg,#eef4ff 0%,#f7fbf3 100%); border:1px solid #e3e8f0;
       border-radius:16px; padding:18px 22px; margin-bottom:10px}
.hero h1 {margin:0; font-size:1.9rem}
.hero p {margin:4px 0 0 0; color:#5f6368}
.pill {display:inline-block; padding:2px 10px; border-radius:999px; font-size:0.78rem;
       background:#e8f0fe; color:#1a56c4; margin-right:6px; font-weight:600}
.card {border:1px solid #e6e8eb; border-radius:14px; padding:14px 16px; background:#fff;
       margin-bottom:10px; box-shadow:0 1px 2px rgba(0,0,0,.03)}
.tip {border-left:5px solid #e8710a}
.tip h4 {margin:0 0 4px 0; font-size:1.05rem}
.tip .meta {color:#5f6368; font-size:.85rem; margin-top:6px}
.save {float:right; font-weight:700; color:#1e8e3e; font-size:1.05rem}
.good {border-left:5px solid #1e8e3e}
.kpi {font-size:1.6rem; font-weight:700; line-height:1.1}
.kpi-l {color:#5f6368; font-size:.8rem; text-transform:uppercase; letter-spacing:.04em}
.kpi-s {color:#5f6368; font-size:.82rem}
.verdict {font-size:1.05rem}
.small {color:#5f6368; font-size:.85rem}
</style>
""", unsafe_allow_html=True)


# =============================================================================
# cached resources
# =============================================================================
@st.cache_resource(show_spinner="Loading models ...")
def get_coach():
    return Coach()


@st.cache_data(show_spinner=False)
def load_reports():
    rd = C.REPORT_DIR
    out = {}
    for name in ["results_summary", "model_comparison", "fuzzy_report", "fuel_nn_metrics",
                 "cleaning_log", "data_audit"]:
        p = rd / f"{name}.json"
        out[name] = json.loads(p.read_text()) if p.exists() else None
    p = rd / "test_trip_coaching.parquet"
    out["fleet"] = pd.read_parquet(p) if p.exists() else None
    return out


@st.cache_data(show_spinner="Scoring the trip ...")
def analyse_bytes(data: bytes, displacement: float | None):
    raw = pd.read_csv(io.BytesIO(data))
    r = get_coach().analyse(raw, displacement=displacement)
    return r


def sample_files():
    idx = C.SAMPLE_DIR / "index.json"
    meta = json.loads(idx.read_text()) if idx.exists() else {}
    files = {f.stem.replace("_", " ").capitalize(): f for f in sorted(C.SAMPLE_DIR.glob("*.csv"))}
    audit = {f"Audit · {f.stem.replace('audit_', '')}": f for f in sorted((C.SAMPLE_DIR / "audit").glob("*.csv"))}
    return files, audit, meta


# =============================================================================
# charts
# =============================================================================
def gauge(score: float, label: str):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score,
        number={"font": {"size": 54, "color": BAND_COLOR[label]}, "valueformat": ".0f"},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#bbb", "tickvals": [0, 45, 60, 75, 100]},
            "bar": {"color": "#202124", "thickness": 0.18},
            "steps": [{"range": [0, 45], "color": "#f6c7c3"}, {"range": [45, 60], "color": "#fde7b0"},
                      {"range": [60, 75], "color": "#d6ecc0"}, {"range": [75, 100], "color": "#b7e1c1"}],
            "borderwidth": 0,
        },
        title={"text": f"<b>{label}</b><br><span style='font-size:0.8em;color:#5f6368'>eco-score</span>",
               "font": {"size": 18}},
    ))
    fig.update_layout(height=255, margin=dict(l=25, r=25, t=60, b=5))
    return fig


def timeline(r: dict):
    sec = r["seconds"].reset_index(drop=True)
    tmin = sec["t"] / 60.0
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        row_heights=[0.45, 0.25, 0.30],
                        subplot_titles=("Speed (km/h): what you drove vs a smoother version of the same trip",
                                        "Engine RPM", "Fuel use (L/h): from the MAF sensor vs predicted by the neural network"))
    gentle = r["savings"].get("profiles", {}).get("gentle")
    fig.add_trace(go.Scatter(x=tmin, y=sec["speed"], name="your speed", line=dict(color=BLUE, width=1.6)), 1, 1)
    if gentle is not None:
        fig.add_trace(go.Scatter(x=tmin, y=gentle, name="smoother what-if", line=dict(color=GREEN, width=1.3, dash="dot")), 1, 1)
    harsh = sec["accel"] > C.HARSH_ACCEL
    fig.add_trace(go.Scatter(x=tmin[harsh], y=sec.loc[harsh, "speed"], mode="markers", name=f"harsh acceleration (> {C.HARSH_ACCEL:.0f} m/s²)",
                             marker=dict(color=RED, size=7, symbol="triangle-up")), 1, 1)
    brake = sec["accel"] < -C.HARD_BRAKE
    fig.add_trace(go.Scatter(x=tmin[brake], y=sec.loc[brake, "speed"], mode="markers", name=f"hard braking (< −{C.HARD_BRAKE} m/s²)",
                             marker=dict(color="#a142f4", size=7, symbol="triangle-down")), 1, 1)
    # idle bands
    idle = sec["idle"].to_numpy()
    start = None
    for i, x in enumerate(np.append(idle, False)):
        if x and start is None:
            start = i
        elif not x and start is not None:
            if i - start >= 5:
                fig.add_vrect(x0=tmin.iloc[start], x1=tmin.iloc[i - 1], fillcolor=AMBER, opacity=0.18,
                              line_width=0, row=1, col=1)
            start = None
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="idling",
                             marker=dict(color=AMBER, size=10, symbol="square", opacity=0.5)), 1, 1)
    fig.add_trace(go.Scatter(x=tmin, y=sec["rpm"], name="RPM", line=dict(color="#5f6368", width=1.1),
                             showlegend=False), 2, 1)
    fig.add_hline(y=C.HIGH_RPM, line=dict(color=RED, dash="dash", width=1), row=2, col=1)
    if r["fuel"]["measured_from_maf"]:
        fig.add_trace(go.Scatter(x=tmin, y=sec["fuel_lph"], name="fuel (MAF formula)",
                                 line=dict(color="#202124", width=1.1)), 3, 1)
    fig.add_trace(go.Scatter(x=tmin, y=sec["fuel_nn_lph"], name="fuel (neural network)",
                             line=dict(color=BLUE, width=1.1, dash="dot")), 3, 1)
    fig.update_layout(height=640, margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=-0.08, x=0), plot_bgcolor="white")
    fig.update_xaxes(showgrid=True, gridcolor="#f1f3f4")
    fig.update_yaxes(showgrid=True, gridcolor="#f1f3f4")
    fig.update_xaxes(title_text="minutes into the trip", row=3, col=1)
    for a in fig.layout.annotations:
        a.font.size = 12
    return fig


def mf_figure(var, value, mu):
    lo, hi = var.universe
    view_hi = {"avg_accel": 1.2, "high_rpm_pct": 15, "idle_pct": 80, "speed_var": 25}[var.key]
    x = np.linspace(lo, view_hi, 500)
    fig = go.Figure()
    for s, col in zip(var.sets, SET_COLORS):
        fig.add_trace(go.Scatter(x=x, y=s(x), name=f"{s.name} ({mu[s.name]:.2f})", fill="tozeroy",
                                 line=dict(color=col, width=2), opacity=0.55))
    fig.add_vline(x=min(value, view_hi), line=dict(color="#202124", width=2.5))
    fig.add_annotation(x=min(value, view_hi), y=1.08, text=f"this trip: {value:.2f}", showarrow=False,
                       font=dict(size=11))
    fig.update_layout(height=210, margin=dict(l=10, r=10, t=35, b=10), plot_bgcolor="white",
                      title=dict(text=f"{var.label[0].upper() + var.label[1:]} ({SHORT_UNIT[var.key]})", font=dict(size=13)),
                      legend=dict(orientation="h", y=-0.25, font=dict(size=10)), yaxis=dict(range=[0, 1.15]))
    return fig


def output_figure(expl):
    y = expl["y"]
    fig = go.Figure()
    for s, col in zip(OUTPUT.sets, [RED, AMBER, "#7cb342", GREEN]):
        fig.add_trace(go.Scatter(x=y, y=s(y), name=s.name, line=dict(color=col, width=1.2, dash="dot")))
    fig.add_trace(go.Scatter(x=y, y=expl["aggregated"], name="aggregated (clipped & combined)",
                             fill="tozeroy", line=dict(color=BLUE, width=2), fillcolor="rgba(42,111,219,0.25)"))
    fig.add_vline(x=expl["score"], line=dict(color="#202124", width=2.5))
    fig.add_annotation(x=expl["score"], y=1.08, text=f"centroid = {expl['score']:.1f}", showarrow=False)
    fig.update_layout(height=270, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white",
                      title=dict(text="Output: rules clip the score sets, the centroid is the eco-score", font=dict(size=13)),
                      legend=dict(orientation="h", y=-0.2, font=dict(size=10)), yaxis=dict(range=[0, 1.15]))
    return fig


def waterfall(expl, best):
    pl = expl["points_lost"]
    items = sorted(pl.items(), key=lambda kv: -kv[1])
    names = ["Best possible"] + [INPUT_LABEL[k] for k, _ in items] + ["Your score"]
    vals = [best] + [-v for _, v in items] + [expl["score"]]
    fig = go.Figure(go.Waterfall(
        x=names, y=vals, measure=["absolute"] + ["relative"] * len(items) + ["total"],
        text=[f"{v:+.1f}" if i not in (0, len(vals) - 1) else f"{v:.0f}" for i, v in enumerate(vals)],
        textposition="outside", decreasing=dict(marker=dict(color=RED)), totals=dict(marker=dict(color=BLUE)),
        increasing=dict(marker=dict(color=GREEN)), connector=dict(line=dict(color="#ccc"))))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white",
                      title=dict(text="Where the points went (rule blame shared out per habit)", font=dict(size=13)),
                      yaxis=dict(range=[0, 105]))
    return fig


SHORT_UNIT = {"avg_accel": "m/s²", "high_rpm_pct": "% > 3,000 rpm", "idle_pct": "%", "speed_var": "km/h"}
INPUT_LABEL = {"avg_accel": "Acceleration", "high_rpm_pct": "High RPM", "idle_pct": "Idling",
               "speed_var": "Speed changes"}


def kpi(col, label, value, sub=""):
    col.markdown(f"<div class='card'><div class='kpi-l'>{label}</div><div class='kpi'>{value}</div>"
                 f"<div class='kpi-s'>{sub}</div></div>", unsafe_allow_html=True)


# =============================================================================
# sidebar
# =============================================================================
reports = load_reports()
samples, audit_samples, sample_meta = sample_files()

with st.sidebar:
    st.markdown("### ⛽ Driving Coach")
    st.caption("CSC-449 Neural Networks & Fuzzy Logic · Bahria University Islamabad")
    src = st.radio("Trip", ["Demo trips", "Upload a trip file"], horizontal=True, label_visibility="collapsed")
    data, trip_name, known_engine = None, None, None
    if src == "Demo trips":
        options = list(samples) + list(audit_samples)
        pick = st.selectbox("Demo trip (from 20 cars the models never saw)", options,
                            index=options.index("Aggressive city") if "Aggressive city" in options else 0)
        f = samples.get(pick) or audit_samples.get(pick)
        data, trip_name = f.read_bytes(), pick
        m = sample_meta.get(f.name)
        if m:
            known_engine = m["engine_l"]
            st.caption(f"VED car {m['car']}, trip {m['trip']} · {m['km']} km · {m['engine_l']} L engine")
    else:
        up = st.file_uploader("OBD-II trip log (CSV)", type=["csv"])
        with st.expander("Accepted columns"):
            st.markdown("VED names (`Timestamp(ms)`, `Vehicle Speed[km/h]`, `Engine RPM[RPM]`, "
                        "`Absolute Load[%]`, `MAF[g/sec]`, `OAT[DegC]`) or simple ones: `time_s`, `speed_kmh`, "
                        "`rpm`, `load_pct`, `maf_gps`, `oat_c`. Speed, RPM and load are required; with MAF the "
                        "fuel is measured, without it the neural network estimates it.")
            tmpl = next(iter(samples.values()), None)
            if tmpl:
                st.download_button("Example file", tmpl.read_bytes(), "example_trip.csv", "text/csv")
        if up:
            data, trip_name = up.getvalue(), up.name

    st.divider()
    eng_mode = st.radio("Engine size", ["Detect from data", "Enter it"], horizontal=True,
                        index=1 if known_engine else 0)
    disp = None
    if eng_mode == "Enter it":
        disp = st.number_input("Engine size (L)", 0.6, 8.0, float(known_engine or 1.3), 0.1)
    price = st.number_input("Petrol price (PKR per litre)", 50.0, 1000.0, C.DEFAULT_PETROL_PKR_PER_L, 1.0,
                            help="Set today's price; the default is only an example.")
    monthly_km = st.number_input("Your driving per month (km)", 50, 20000, 1500, 50,
                                 help="Used to project monthly savings. A Careem/InDrive driver may do 4,000+ km.")


# =============================================================================
# header
# =============================================================================
st.markdown("""
<div class='hero'>
  <h1>Fuel-Efficient Driving Coach</h1>
  <p>A neuro-fuzzy system that scores a trip from its OBD-II log and explains which habits cost fuel.
  <br><span class='pill'>MLP fuel network</span><span class='pill'>Mamdani fuzzy score</span>
  <span class='pill'>ANFIS</span><span class='pill'>264 petrol cars · 22.4 M rows of real data</span></p>
</div>
""", unsafe_allow_html=True)

tabs = st.tabs(["🚗 Trip report", "🧠 Why this score?", "🎛️ What-if lab", "📊 Model lab", "ℹ️ How it works"])

if data is None:
    with tabs[0]:
        st.info("Pick a demo trip or upload an OBD-II trip log in the sidebar.")
    r = None
else:
    try:
        r = analyse_bytes(data, disp)
    except Exception as e:  # show a readable error for a bad upload
        r = None
        with tabs[0]:
            st.error(f"Could not read this trip: {e}")

# =============================================================================
# 1. trip report
# =============================================================================
if r is not None:
    f, fuel, expl = r["features"], r["fuel"], r["explanation"]
    with tabs[0]:
        c1, c2 = st.columns([1.05, 2.2], gap="large")
        with c1:
            st.plotly_chart(gauge(r["score"], r["label"]), config={"displayModeBar": False})
            fleet = reports["fleet"]
            if fleet is not None:
                pct = 100 * (fleet["score"] < r["score"]).mean()
                rank = (f"Better than <b>{pct:.0f}%</b> of" if pct >= 1 else "Among the <b>lowest 1%</b> of")
                st.markdown(f"<div class='small' style='text-align:center'>{rank} "
                            f"{len(fleet):,} test trips by 20 unseen cars</div>", unsafe_allow_html=True)
        with c2:
            k = st.columns(4)
            kpi(k[0], "Distance", f"{f['distance_km']:.1f} km", f"{f['duration_s']/60:.0f} min · avg {f['mean_speed']:.0f} km/h")
            kpi(k[1], "Fuel used", f"{fuel['litres']:.2f} L",
                "measured via MAF" if fuel["measured_from_maf"] else "estimated by the neural network")
            kpi(k[2], "Consumption", f"{fuel['l_per_100km']:.1f}", "L/100 km")
            kpi(k[3], "Trip cost", f"PKR {fuel['litres'] * price:,.0f}", f"at PKR {price:.0f}/L")
            sav = r["savings"]["combined_pct"]
            l100 = fuel["l_per_100km"]
            month_l = monthly_km * l100 / 100 * sav / 100 if np.isfinite(l100) else 0
            ratio = r["efficiency_models"]["ANFIS"]
            word = "more" if ratio >= 1 else "less"
            st.markdown(
                f"<div class='card verdict'>🧮 <b>ANFIS verdict:</b> this trip used about "
                f"<b>{abs(ratio - 1) * 100:.0f}% {word}</b> fuel per km than this car normally does. "
                f"&nbsp;·&nbsp; 💰 <b>Potential saving: up to {sav:.0f}%</b>: if you drive {monthly_km:,} km a month "
                f"like this, fixing these habits could save about <b>{month_l:.0f} L (PKR {month_l * price:,.0f}) "
                f"per month</b>.</div>", unsafe_allow_html=True)
            eng = f"{r['displacement']:.1f} L engine ({r['displacement_source']})"
            nn_err = fuel["nn_error_pct"]
            st.markdown(f"<div class='small'>🔧 {eng}"
                        + (f" · neural-network fuel estimate is {nn_err:+.1f}% off the MAF figure for this trip"
                           if nn_err is not None else "") + "</div>", unsafe_allow_html=True)

        if r["displacement_source"] == "default":
            st.warning("This file has no MAF column, so the engine size could not be detected and 1.8 L was "
                       "assumed. Choose **Enter it** in the sidebar for an accurate fuel estimate.")
        st.markdown("### Your coaching tips")
        if not r["tips"]:
            st.markdown("<div class='card good'><h4>🏆 Nothing to fix: this was eco-driving.</h4></div>",
                        unsafe_allow_html=True)
        for t in r["tips"]:
            money = t["saved_l"] * price
            save = (f"<span class='save'>−{t['saved_pct']:.1f}% · PKR {money:,.0f}</span>"
                    if t["saved_pct"] >= 0.5 else "")
            st.markdown(
                f"<div class='card tip'>{save}<h4>{HABIT_ICON[t['habit']]} {t['title']}</h4>{t['message']}"
                f"<div class='meta'>Cost you <b>{t['points_lost']:.0f} points</b> of eco-score · "
                f"saving estimated by re-running the fuel network on a fixed version of this trip</div></div>",
                unsafe_allow_html=True)
        for p in r["praise"]:
            st.markdown(f"<div class='card good'>✅ {p}</div>", unsafe_allow_html=True)

        st.markdown("### The trip, second by second")
        st.plotly_chart(timeline(r), config={"displayModeBar": False})

# =============================================================================
# 2. why this score (fuzzy glass box)
# =============================================================================
    with tabs[1]:
        st.markdown("#### Step 1: fuzzify the four trip features")
        st.caption("Each input belongs to several fuzzy sets at once, with a degree between 0 and 1.")
        cols = st.columns(4)
        for col, v in zip(cols, INPUTS):
            col.plotly_chart(mf_figure(v, f[v.key], expl["memberships"][v.key]),
                             config={"displayModeBar": False}, key=f"mf_{v.key}")
        st.markdown("#### Step 2: fire the rules")
        rules = pd.DataFrame(expl["rules"])
        rules.insert(0, "#", np.arange(1, len(rules) + 1))
        fired = rules[rules["strength"] > 0.001].sort_values("strength", ascending=False)
        st.caption(f"{len(fired)} of {len(rules)} rules fired for this trip (AND = min). "
                   "Blame = strength × how far the rule's verdict is below Excellent.")
        st.dataframe(fired[["#", "text", "strength", "consequent", "blame", "source"]], hide_index=True,
                     column_config={
                         "text": st.column_config.TextColumn("Rule", width="large"),
                         "strength": st.column_config.ProgressColumn("Strength", min_value=0, max_value=1, format="%.2f"),
                         "blame": st.column_config.NumberColumn("Blame", format="%.1f"),
                         "consequent": "Then",
                         "source": "From"})
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Step 3: aggregate & defuzzify")
            st.plotly_chart(output_figure(expl), config={"displayModeBar": False})
        with c2:
            st.markdown("#### Step 4: turn blame into tips")
            st.plotly_chart(waterfall(expl, get_coach().fis.best_score), config={"displayModeBar": False})

# =============================================================================
# 3. what-if lab
# =============================================================================
    with tabs[2]:
        st.markdown("#### Move the sliders and watch the fuzzy system re-score the trip")
        fis = get_coach().fis
        c = st.columns(4)
        a = c[0].slider("Acceleration (m/s²)", 0.10, 1.20, float(np.clip(f["avg_accel"], 0.1, 1.2)), 0.01)
        h = c[1].slider("High-RPM time (%)", 0.0, 15.0, float(np.clip(f["high_rpm_pct"], 0, 15)), 0.1)
        i_ = c[2].slider("Idle time (%)", 0.0, 80.0, float(np.clip(f["idle_pct"], 0, 80)), 0.5)
        s_ = c[3].slider("Change in speed (km/h)", 2.0, 25.0, float(np.clip(f["speed_var"], 2, 25)), 0.1)
        new = float(fis.score({"avg_accel": [a], "high_rpm_pct": [h], "idle_pct": [i_], "speed_var": [s_]})[0])
        m = st.columns([1, 1, 2])
        m[0].metric("New eco-score", f"{new:.1f}", f"{new - r['score']:+.1f} vs this trip")
        cal = reports["fuzzy_report"]["calibration"] if reports["fuzzy_report"] else None
        if cal:
            ratio_new = cal["intercept"] + cal["slope_per_point"] * new
            ratio_old = cal["intercept"] + cal["slope_per_point"] * r["score"]
            m[1].metric("Expected fuel per km vs this trip", f"{(ratio_new / ratio_old - 1) * 100:+.1f}%",
                        help="From the straight-line calibration of eco-score to fuel/km, fitted on training trips.")
        # control surface: acceleration x idle
        ax = np.linspace(0.1, 1.0, 61)
        iy = np.linspace(0, 70, 61)
        AA, II = np.meshgrid(ax, iy)
        Z = fis.score({"avg_accel": AA.ravel(), "high_rpm_pct": np.full(AA.size, h),
                       "idle_pct": II.ravel(), "speed_var": np.full(AA.size, s_)}).reshape(AA.shape)
        fig = go.Figure(go.Surface(x=AA, y=II, z=Z, colorscale=[[0, RED], [0.45, AMBER], [0.7, "#7cb342"], [1, GREEN]],
                                   cmin=10, cmax=90, colorbar=dict(title="score")))
        fig.add_trace(go.Scatter3d(x=[a], y=[i_], z=[new + 1.5], mode="markers",
                                   marker=dict(size=7, color="#202124"), name="your setting"))
        fig.update_layout(height=520, margin=dict(l=0, r=0, t=30, b=0),
                          title=dict(text="Fuzzy control surface: acceleration × idling (other inputs at slider values)", font=dict(size=13)),
                          scene=dict(xaxis_title="acceleration (m/s²)", yaxis_title="idle (%)", zaxis_title="eco-score",
                                     camera=dict(eye=dict(x=1.6, y=-1.6, z=0.9))))
        st.plotly_chart(fig, config={"displayModeBar": False})

# =============================================================================
# 4. model lab
# =============================================================================
with tabs[3]:
    rs = reports["results_summary"]
    if rs is None:
        st.warning("Run the training scripts first (see README).")
    else:
        d = rs["data"]
        k = st.columns(5)
        kpi(k[0], "Raw OBD-II rows", f"{d['raw_rows'] / 1e6:.1f} M", "VED, Nov 2017 – Nov 2018")
        kpi(k[1], "Clean trips", f"{d['clean_trips']:,}", f"{d['clean_cars']} petrol cars")
        kpi(k[2], "Driving", f"{d['km']:,.0f} km", f"{d['hours']:,.0f} hours")
        kpi(k[3], "Test cars", f"{d['split_cars']['test']}", "never seen in training")
        kpi(k[4], "Engine size from physics", f"±{d['engine_size_from_physics']['median_abs_error_L']} L",
            f"median error, r = {d['engine_size_from_physics']['corr']}")

        st.markdown("#### Goals from the proposal (§7), reported honestly")
        st.dataframe(pd.DataFrame(rs["goals"]), hide_index=True,
                     column_config={"goal": st.column_config.TextColumn("Goal", width="medium"),
                                    "result": st.column_config.TextColumn("Result", width="large"),
                                    "status": st.column_config.TextColumn("Status", width="medium")})

        st.markdown("#### 1 · Fuel neural network: and the leakage trap we found")
        st.markdown(
            f"VED petrol cars almost never log *Fuel Rate* ({d['fuel_rate_coverage_pct']}% of rows), so fuel must be "
            "computed from MAF with the proposal's formula. But MAF is also one of the six proposed inputs, which means "
            "the target is a constant times an input: **linear regression scores R² = 1.000** and the comparison means "
            "nothing. We therefore also trained a **virtual fuel sensor**: MAF removed, engine size added "
            "(still 6 inputs, same 6-64-32-1 network). Fuel ∝ load × RPM × engine size is a product, which a straight "
            "line cannot represent but the MLP can learn.")
        fn = rs["fuel_nn"]
        tbl = pd.DataFrame([
            {"inputs": "with MAF (as proposed)", "model": "Linear regression", **fn["proposed"]["linear"]},
            {"inputs": "with MAF (as proposed)", "model": "MLP 6-64-32-1", **fn["proposed"]["mlp"]},
            {"inputs": "virtual sensor (no MAF)", "model": "Linear regression", **fn["virtual"]["linear"]},
            {"inputs": "virtual sensor (no MAF)", "model": "MLP 6-64-32-1", **fn["virtual"]["mlp"]},
        ]).rename(columns={"trip_litres_median_abs_pct_err": "trip litres error %"})
        st.dataframe(tbl.round(4), hide_index=True)
        c1, c2 = st.columns(2)
        for col, name in [(c1, "fuel_parity_virtual.png"), (c2, "fuel_training_curves.png")]:
            p = C.FIG_DIR / name
            if p.exists():
                col.image(str(p), width="stretch")

        st.markdown("#### 2 · Hand-made fuzzy system vs ANFIS vs MLP (same task, test cars)")
        st.caption("Task: predict how efficient a trip was = trip fuel/km ÷ that car's median fuel/km. "
                   "The Mamdani score is mapped to this ratio with a straight line fitted on training trips.")
        comp = pd.DataFrame(reports["model_comparison"])
        c1, c2 = st.columns([1.3, 1])
        with c1:
            st.dataframe(comp[["model", "RMSE", "MAE", "R2", "spearman", "rules", "parameters", "interpretability"]].round(3),
                         hide_index=True, column_config={"interpretability": st.column_config.TextColumn(width="large")})
        with c2:
            fig = go.Figure(go.Bar(x=comp["RMSE"], y=comp["model"], orientation="h",
                                   marker_color=[GREEN, BLUE, AMBER, GREY, "#dadce0"],
                                   text=[f"{v:.3f}" for v in comp["RMSE"]], textposition="outside"))
            fig.update_layout(height=260, margin=dict(l=10, r=40, t=10, b=10), xaxis_title="RMSE (lower is better)",
                              yaxis=dict(autorange="reversed"), plot_bgcolor="white")
            st.plotly_chart(fig, config={"displayModeBar": False})
        p = C.FIG_DIR / "mf_hand_vs_anfis.png"
        if p.exists():
            st.image(str(p), width="stretch")
        fz = reports["fuzzy_report"]
        c1, c2 = st.columns(2)
        with c1:
            p = C.FIG_DIR / "score_vs_efficiency.png"
            if p.exists():
                st.image(str(p), width="stretch")
            ck = fz["skfuzzy_crosscheck"]
            if "max_abs_diff" in ck:
                st.success(f"Our from-scratch Mamdani engine matches scikit-fuzzy on {ck['trips_compared']} test trips "
                           f"(largest difference {ck['max_abs_diff']:.3f} points) and scores 1,000 trips in "
                           f"{fz['mamdani_ms_per_1000_trips']:.0f} ms.")
        with c2:
            p = C.FIG_DIR / "savings_by_band.png"
            if p.exists():
                st.image(str(p), width="stretch")
        with st.expander(f"All {len(fz['rules'])} Mamdani rules and how often they fire"):
            st.dataframe(pd.DataFrame(fz["rules"]), hide_index=True,
                         column_config={"text": st.column_config.TextColumn("Rule", width="large")})
        with st.expander("Most-used ANFIS rules (learned)"):
            st.dataframe(pd.DataFrame(fz["anfis"]["top_rules"]), hide_index=True,
                         column_config={"text": st.column_config.TextColumn("Rule", width="large")})

# =============================================================================
# 5. how it works
# =============================================================================
with tabs[4]:
    st.markdown("""
#### Pipeline
```
OBD-II trip log ──► pre-processing (1 Hz resample, clean, features)
                     │                                   │
              per-second signals                   trip features
                     ▼                                   ▼
        MLP fuel network 6-64-32-1           Mamdani FIS (25 rules) + ANFIS
                     │   what-if fuel                    │   fired rules / blame
                     └──────────────► tip generator ◄────┘
                                          ▼
                                 this dashboard
```
**Data.** Vehicle Energy Dataset (Oh, LeBlanc & Peng, 2020): 383 cars in Ann Arbor, Nov 2017–Nov 2018. We keep the
264 petrol cars, resample every trip to 1 Hz, drop impossible readings, and remove trips shorter than 2 minutes or with
missing sensors. Missing outside temperature is filled with that day's median from the cars that logged it.
Train / validation / test = 70 / 15 / 15 % **by car**.

**Fuzzy inputs.** average |acceleration| while moving (speeding up and braking) · % of engine time above 3,000 rpm ·
% idle (stopped, engine on) · change in speed (std of speed in a 30 s window). Membership functions were placed at
percentiles of the training trips and adjusted by hand.

**Tips.** Rules that pull the score below *Excellent* pass their blame to the habits in their IF-part. For each blamed
habit we build a what-if trip (idle stops > 1 min engine-off; the same trip with acceleration at the Gentle level; RPM
below 3,000 using this car's own engine states) and re-run the fuel network to get the saving.

**Limitations.** Ann Arbor traffic is not Islamabad traffic; fuel comes from MAF (no injector data), so fuel cut-off on
deceleration is not seen; what-if savings are model estimates, not measurements.
""")
    if reports["cleaning_log"]:
        with st.expander("Data cleaning log"):
            st.json(reports["cleaning_log"])
