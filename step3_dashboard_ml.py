import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from scipy import stats
from scipy.fft import fft, fftfreq
import joblib
import json
import time
from collections import Counter

st.set_page_config(layout="wide", page_title="Machine Health Monitor")

FILE   = "sensor_log.csv"
WINDOW = 50
FS     = 10.0

LABEL_NAMES = {0:"Motor OFF", 1:"Healthy", 2:"Minor Fault", 3:"Major Fault", 4:"Full Fault"}

@st.cache_resource
def load_model():
    model  = joblib.load("rf_model_fft.pkl")
    scaler = joblib.load("scaler_fft.pkl")
    with open("feature_names.json") as f:
        feat_names = json.load(f)
    return model, scaler, feat_names

try:
    ml_model, ml_scaler, feat_names = load_model()
    ML_READY = True
except:
    ML_READY = False

try:
    from step2_fuzzy import run_fuzzy
    FUZZY_READY = True
except:
    FUZZY_READY = False

# ── STYLE ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Inter:wght@300;400;500;600&display=swap');
#MainMenu{visibility:hidden;}
header[data-testid="stHeader"]{display:none !important;}
footer{visibility:hidden;}
.stDeployButton{display:none !important;}
.main{padding-top:0 !important;}
.block-container{padding-top:0 !important;padding-bottom:1rem !important;max-width:100% !important;}
[data-testid="stAppViewContainer"]{padding-top:0 !important;}
html{background:#060810 !important;}
body{background:#060810 !important;}
[data-testid="stAppViewContainer"],[data-testid="stMain"],.main,.block-container,[class*="css"]{
    background:#060810 !important;color:#cdd6f4;font-family:'Inter',sans-serif;}
.dash-title{font-family:'Orbitron',monospace;font-size:1.4rem;font-weight:900;
    letter-spacing:.2em;color:#e2e8f8;display:flex;align-items:center;gap:12px;
    padding:14px 20px;background:linear-gradient(90deg,#0d1120,#060810);
    border-bottom:1px solid #1a2540;margin-bottom:18px;width:100%;box-sizing:border-box;}
.live-dot{width:10px;height:10px;border-radius:50%;background:#3ddc84;
    box-shadow:0 0 10px #3ddc84;animation:blink 2s infinite;flex-shrink:0;}
@keyframes blink{0%,100%{opacity:1}50%{opacity:0.3}}
.panel-title{font-family:'Orbitron',monospace;font-size:.58rem;letter-spacing:.3em;
    color:#2a4060;text-transform:uppercase;margin-bottom:12px;
    padding-bottom:8px;border-bottom:1px solid #101828;}
.status-banner{border-radius:10px;padding:13px 20px;text-align:center;
    font-family:'Orbitron',monospace;font-size:.85rem;font-weight:700;
    letter-spacing:.3em;border:1px solid;margin-top:12px;}
.banner-healthy{background:rgba(30,180,90,.10);border-color:#1db954;color:#3ddc84;}
.banner-warning{background:rgba(240,180,0,.08);border-color:#c49a00;color:#f0b429;}
.banner-fault{background:rgba(220,50,50,.10);border-color:#992020;color:#f05050;}
.ml-box{border-radius:10px;padding:12px 16px;border:1px solid;margin-top:10px;font-family:'Orbitron',monospace;}
.ml-box-off{background:rgba(50,50,80,.15);border-color:#2a4060;color:#6080a0;}
.ml-box-healthy{background:rgba(30,180,90,.08);border-color:#1db954;color:#3ddc84;}
.ml-box-minor{background:rgba(240,180,0,.08);border-color:#c49a00;color:#f0b429;}
.ml-box-major{background:rgba(220,100,0,.10);border-color:#aa5500;color:#ff8844;}
.ml-box-critical{background:rgba(220,50,50,.10);border-color:#992020;color:#f05050;}
.rec-box{border-radius:8px;padding:10px 14px;margin-top:8px;font-size:.78rem;
    line-height:1.5;border-left:3px solid;font-family:'Inter',sans-serif;}
.rec-none{background:rgba(30,180,90,.06);border-color:#1db954;color:#8ecfa8;}
.rec-low{background:rgba(240,180,0,.06);border-color:#c49a00;color:#c8a84a;}
.rec-medium{background:rgba(240,140,0,.08);border-color:#cc7700;color:#d4924a;}
.rec-high{background:rgba(220,80,0,.10);border-color:#aa4400;color:#e07040;}
.rec-critical{background:rgba(220,50,50,.10);border-color:#992020;color:#e06060;}
.cards-grid{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin-bottom:14px;}
.mcard{border-radius:12px;padding:16px 10px 12px;text-align:center;border:1px solid;position:relative;overflow:hidden;}
.mcard::after{content:'';position:absolute;top:0;left:0;right:0;height:3px;border-radius:12px 12px 0 0;}
.mcard-healthy{background:linear-gradient(160deg,#071a10,#0a2016);border-color:#1a5c35;}
.mcard-healthy::after{background:linear-gradient(90deg,#1db954,#3ddc84);}
.mcard-warning{background:linear-gradient(160deg,#1a1200,#201800);border-color:#7a5a00;}
.mcard-warning::after{background:linear-gradient(90deg,#c49a00,#f0b429);}
.mcard-fault{background:linear-gradient(160deg,#1a0808,#200d0d);border-color:#7a1a1a;}
.mcard-fault::after{background:linear-gradient(90deg,#992020,#f05050);}
.mcard-icon{font-size:1.0rem;margin-bottom:5px;opacity:.65;}
.mcard-label{font-size:.55rem;letter-spacing:.2em;text-transform:uppercase;color:#2a4060;
    font-family:'Orbitron',monospace;margin-bottom:7px;}
.mcard-value{font-size:1.6rem;font-weight:700;font-family:'Orbitron',monospace;line-height:1;}
.mcard-unit{font-size:.58rem;letter-spacing:.12em;margin-top:5px;opacity:.4;text-transform:uppercase;}
.mcard-healthy .mcard-value{color:#3ddc84;}
.mcard-warning .mcard-value{color:#f0b429;}
.mcard-fault .mcard-value{color:#f05050;}
</style>
<script>
document.documentElement.style.background='#060810';
document.body&&(document.body.style.background='#060810');
</script>
""", unsafe_allow_html=True)


# ── SENSOR CARD HELPERS ───────────────────────────────────────────────────────
def vibration_level(v):
    if v < 300:   return "healthy"
    elif v < 400: return "warning"
    else:         return "fault"

def noise_level(n):
    if n < 1850:   return "healthy"
    elif n < 2000: return "warning"
    else:          return "fault"

def temperature_level(t):
    if t < 45:   return "healthy"
    elif t < 65: return "warning"
    else:        return "fault"

def current_level(c):
    a = abs(c)
    if a < 580:   return "healthy"
    elif a < 800: return "warning"
    else:         return "fault"

def voltage_level(v):
    if v < 1.0:     return "healthy"
    elif v >= 11.5: return "healthy"
    elif v >= 8.0:  return "warning"
    else:           return "fault"

def lv_class(lv):
    return {"healthy":"mcard-healthy","warning":"mcard-warning","fault":"mcard-fault"}[lv]

def banner_cls(lv):
    return {"healthy":"banner-healthy","warning":"banner-warning","fault":"banner-fault"}[lv]

def mcard_html(icon, label, val, unit, lv):
    return f"""<div class="mcard {lv_class(lv)}">
        <div class="mcard-icon">{icon}</div>
        <div class="mcard-label">{label}</div>
        <div class="mcard-value">{val}</div>
        <div class="mcard-unit">{unit}</div>
    </div>"""

def ml_box_class(label):
    return {0:"ml-box-off",1:"ml-box-healthy",2:"ml-box-minor",
            3:"ml-box-major",4:"ml-box-critical"}.get(label,"ml-box-off")

def rec_class(level):
    return {"NONE":"rec-none","LOW":"rec-low","MEDIUM":"rec-medium",
            "HIGH":"rec-high","CRITICAL":"rec-critical"}.get(level,"rec-none")


# ── FEATURE EXTRACTION ────────────────────────────────────────────────────────
def time_features(signal, name):
    s = signal + np.random.normal(0, 1e-6, len(signal))
    return {
        f"{name}_rms":      np.sqrt(np.mean(s**2)),
        f"{name}_mean":     np.mean(s),
        f"{name}_std":      np.std(s),
        f"{name}_kurtosis": stats.kurtosis(s),
        f"{name}_skewness": stats.skew(s),
        f"{name}_p2p":      np.ptp(s),
    }

def fft_features(signal, fs, name):
    N  = len(signal)
    yf = np.abs(fft(signal - np.mean(signal)))[:N//2]
    xf = fftfreq(N, 1/fs)[:N//2]
    if yf.sum() == 0:
        return {k: 0 for k in [f"{name}_dom_freq",f"{name}_spec_energy",
                                f"{name}_spec_entropy",f"{name}_fft_peak1",
                                f"{name}_fft_peak2",f"{name}_fft_peak3"]}
    psd = yf / (yf.sum() + 1e-10)
    sp  = np.sort(yf)[::-1]
    return {
        f"{name}_dom_freq":     xf[np.argmax(yf)],
        f"{name}_spec_energy":  np.sum(yf**2),
        f"{name}_spec_entropy": -np.sum(psd * np.log(psd + 1e-10)),
        f"{name}_fft_peak1":    sp[0] if len(sp)>0 else 0,
        f"{name}_fft_peak2":    sp[1] if len(sp)>1 else 0,
        f"{name}_fft_peak3":    sp[2] if len(sp)>2 else 0,
    }

def extract_features(window_df):
    feats = {}
    for col in ["vibration","noise","current","voltage","temp"]:
        feats.update(time_features(window_df[col].values, col))
    feats.update(fft_features(window_df["vibration"].values, FS, "vib"))
    feats.update(fft_features(window_df["noise"].values, FS, "noise"))
    feats["avg_noise"]   = window_df["noise"].mean()
    feats["avg_current"] = abs(window_df["current"]).mean()
    feats["avg_voltage"] = window_df["voltage"].mean()
    feats["avg_vib"]     = window_df["vibration"].mean()
    return feats


# ── SPEEDOMETER ───────────────────────────────────────────────────────────────
def make_speedometer(health):
    needle_angle = np.radians(210 - (health / 100.0) * 240.0)
    nx = 0.5 + 0.38 * np.cos(needle_angle)
    ny = 0.5 + 0.38 * np.sin(needle_angle)
    fig = go.Figure()
    for s_deg, e_deg, fc, lc in [
        (210,114,"rgba(22,170,75,0.90)","rgba(35,205,90,0.3)"),
        (114, 66,"rgba(210,160,0,0.90)","rgba(230,175,0,0.3)"),
        ( 66,-30,"rgba(210,45,45,0.90)","rgba(230,60,60,0.3)"),
    ]:
        th = np.linspace(np.radians(s_deg), np.radians(e_deg), 90)
        ro, ri = 0.43, 0.29
        xs = [0.5+ro*np.cos(t) for t in th]+[0.5+ri*np.cos(t) for t in reversed(th)]
        ys = [0.5+ro*np.sin(t) for t in th]+[0.5+ri*np.sin(t) for t in reversed(th)]
        fig.add_trace(go.Scatter(x=xs,y=ys,fill="toself",fillcolor=fc,
            line=dict(color=lc,width=0.8),mode="lines",hoverinfo="skip",showlegend=False))
    th_all = np.linspace(np.radians(210),np.radians(-30),150)
    fig.add_trace(go.Scatter(
        x=[0.5+0.44*np.cos(t) for t in th_all],
        y=[0.5+0.44*np.sin(t) for t in th_all],
        mode="lines",line=dict(color="rgba(255,255,255,0.05)",width=1),
        hoverinfo="skip",showlegend=False))
    for v in range(0,110,10):
        a = np.radians(210-(v/100.0)*240.0)
        fig.add_trace(go.Scatter(
            x=[0.5+0.44*np.cos(a),0.5+0.48*np.cos(a)],
            y=[0.5+0.44*np.sin(a),0.5+0.48*np.sin(a)],
            mode="lines",line=dict(color="#2a3c54",width=1.5),
            hoverinfo="skip",showlegend=False))
        fig.add_annotation(x=0.5+0.535*np.cos(a),y=0.5+0.535*np.sin(a),
            text=str(v),showarrow=False,
            font=dict(size=9,color="#3a5070",family="Orbitron"),
            xanchor="center",yanchor="middle")
    fig.add_trace(go.Scatter(
        x=[0.5,0.5+0.38*np.cos(needle_angle-0.05)],
        y=[0.5,0.5+0.38*np.sin(needle_angle-0.05)],
        mode="lines",line=dict(color="rgba(0,0,0,0.5)",width=6),
        hoverinfo="skip",showlegend=False))
    fig.add_trace(go.Scatter(x=[0.5,nx],y=[0.5,ny],
        mode="lines",line=dict(color="#ffffff",width=3),
        hoverinfo="skip",showlegend=False))
    fig.add_trace(go.Scatter(
        x=[0.5,0.5-0.07*np.cos(needle_angle)],
        y=[0.5,0.5-0.07*np.sin(needle_angle)],
        mode="lines",line=dict(color="#aabbcc",width=2),
        hoverinfo="skip",showlegend=False))
    fig.add_trace(go.Scatter(x=[0.5],y=[0.5],mode="markers",
        marker=dict(size=18,color="#0c1020",line=dict(color="#e0e8ff",width=2)),
        hoverinfo="skip",showlegend=False))
    fig.add_annotation(x=0.5,y=0.20,text=f"<b>{health:.1f}</b>",
        showarrow=False,font=dict(size=36,color="white",family="Orbitron"),xanchor="center")
    fig.add_annotation(x=0.5,y=0.09,text="FAULT INDEX",
        showarrow=False,font=dict(size=8,color="#2a4060",family="Orbitron"),xanchor="center")
    for x,y,txt,col in [
        (0.09,0.28,"GOOD","rgba(22,170,75,0.6)"),
        (0.50,0.74,"WARN","rgba(210,160,0,0.6)"),
        (0.91,0.28,"FAULT","rgba(210,45,45,0.6)"),
    ]:
        fig.add_annotation(x=x,y=y,text=txt,showarrow=False,
            font=dict(size=8,color=col,family="Orbitron"),xanchor="center")
    fig.update_layout(
        xaxis=dict(range=[0,1],visible=False,fixedrange=True),
        yaxis=dict(range=[0,1],visible=False,fixedrange=True,scaleanchor="x"),
        paper_bgcolor="#0c1020",plot_bgcolor="#0c1020",
        margin=dict(l=10,r=10,t=10,b=10),height=300)
    return fig


# ── CHART CONFIG ──────────────────────────────────────────────────────────────
CHART_CFG = {"displayModeBar": False, "staticPlot": True}

def chart_layout(title, yrange=None, yrange2=None):
    layout = dict(
        title=dict(text=title,font=dict(size=9,family="Orbitron",color="#2a4060")),
        paper_bgcolor="#0c1020",plot_bgcolor="#080c18",
        font=dict(color="#3a5070",family="Inter",size=10),
        margin=dict(l=44,r=12,t=36,b=28),
        legend=dict(orientation="h",yanchor="bottom",y=1.02,
                    xanchor="right",x=1,font=dict(size=10),bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor="#0d1522",showgrid=True,zeroline=False,tickfont=dict(size=9)),
        yaxis=dict(gridcolor="#0d1522",showgrid=True,zeroline=False,tickfont=dict(size=9)),
    )
    if yrange:
        layout["yaxis"]["range"] = yrange
    if yrange2:
        layout["yaxis2"] = dict(range=yrange2,overlaying="y",side="right",
            showgrid=False,tickfont=dict(size=9,color="#f87171"),
            linecolor="#121c2e",zeroline=False)
    return layout


# ── TITLE ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="dash-title">
    <div class="live-dot"></div>
    ROTATING MACHINERY HEALTH MONITOR
    <span style="margin-left:auto;font-size:.5rem;color:#1a3050;letter-spacing:.2em;">● LIVE</span>
</div>
""", unsafe_allow_html=True)


# ── MAIN ──────────────────────────────────────────────────────────────────────
try:
    df = pd.read_csv(FILE, header=None, low_memory=False)
    df.columns = ["time","ax","ay","az","noise","temp","current","voltage"]
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    df["vibration"] = np.sqrt(df["ax"]**2 + df["ay"]**2 + df["az"]**2)

    df_plot = df.tail(200)
    L = df_plot.iloc[-1]

    # Single reading for display cards
    vibration = round(float(L["vibration"]), 1)
    noise     = round(float(L["noise"]),     1)
    voltage   = round(float(L["voltage"]),   2)
    current   = round(float(L["current"]),   1)
    temp      = round(float(L["temp"]),      2)

    # 50-row average for stable decisions
    last50        = df_plot.tail(50)
    avg_noise     = float(last50["noise"].mean())
    avg_vibration = float(last50["vibration"].mean())
    avg_current   = float(last50["current"].mean())

    # ── ML prediction with majority-vote smoother ─────────────────────────────
    if "pred_history" not in st.session_state:
        st.session_state.pred_history = []
    if "stable_label" not in st.session_state:
        st.session_state.stable_label = 0
    if "stable_proba" not in st.session_state:
        st.session_state.stable_proba = {}

    ml_label = st.session_state.stable_label
    ml_proba = st.session_state.stable_proba
    fuzzy_result = None

    if ML_READY and len(df) >= WINDOW:
        window    = df.tail(WINDOW)
        feats     = extract_features(window)
        X         = np.array([[feats.get(f, 0) for f in feat_names]])
        X_sc      = ml_scaler.transform(X)
        raw_label = int(ml_model.predict(X_sc)[0])
        proba     = ml_model.predict_proba(X_sc)[0]
        raw_proba = {int(c): round(float(p)*100, 1)
                     for c, p in zip(ml_model.classes_, proba)}

        st.session_state.pred_history.append(raw_label)
        if len(st.session_state.pred_history) > 5:
            st.session_state.pred_history.pop(0)

        # Majority vote of last 5 predictions
        if len(st.session_state.pred_history) >= 3:
            majority = Counter(st.session_state.pred_history).most_common(1)[0][0]
            if majority != st.session_state.stable_label:
                st.session_state.stable_label = majority
                st.session_state.stable_proba = raw_proba

        ml_label = st.session_state.stable_label
        ml_proba = st.session_state.stable_proba

    # ── Fuzzy logic ───────────────────────────────────────────────────────────
    if FUZZY_READY:
        fuzzy_result = run_fuzzy(avg_noise, avg_vibration, avg_current, ml_label)
        health = fuzzy_result["severity"]
    else:
        health = 0.0 if abs(avg_current) <= 10 else round(
            max(0.0, min(100.0, (avg_noise-1577.0)/(2243.0-1577.0)*100.0)), 1)

    # ── Status banner ─────────────────────────────────────────────────────────
    motor_on = abs(avg_current) > 10
    if not motor_on:
        overall = "healthy"; stxt = "✦  HEALTHY"
    elif ml_label in [0, 1]:
        overall = "healthy"; stxt = "✦  HEALTHY"
    elif ml_label == 2:
        overall = "warning"; stxt = "⚠  WARNING"
    else:
        overall = "fault";   stxt = "✖  FAULT"

    # ── LAYOUT ────────────────────────────────────────────────────────────────
    col_g, col_r = st.columns([1, 2])

    with col_g:
        st.markdown('<div class="panel-title">Fault Index (Fuzzy Logic)</div>',
                    unsafe_allow_html=True)
        st.plotly_chart(make_speedometer(health), width='stretch', config=CHART_CFG)
        st.markdown(f'<div class="status-banner {banner_cls(overall)}">{stxt}</div>',
                    unsafe_allow_html=True)

        if ML_READY:
            ml_name = LABEL_NAMES.get(ml_label, "Unknown")
            ml_conf = ml_proba.get(ml_label, 0)
            ml_cls  = ml_box_class(ml_label)
            st.markdown(f"""
            <div class="ml-box {ml_cls}" style="margin-top:10px;">
                <div style="font-size:.55rem;letter-spacing:.2em;opacity:.6;margin-bottom:4px;">
                    ML PREDICTION — RANDOM FOREST</div>
                <div style="font-size:1.0rem;font-weight:700;">{ml_name}</div>
                <div style="font-size:.7rem;opacity:.7;margin-top:3px;">
                    Confidence: {ml_conf:.1f}%</div>
            </div>""", unsafe_allow_html=True)

            top3 = sorted(ml_proba.items(), key=lambda x: -x[1])[:3]
            for lbl, pct in top3:
                color = "#3ddc84" if lbl<=1 else ("#f0b429" if lbl==2 else "#f05050")
                st.markdown(f"""
                <div style="display:flex;align-items:center;gap:8px;margin-top:4px;font-size:.7rem;">
                    <span style="width:90px;color:#4a6080;font-family:Orbitron,monospace;">
                        {LABEL_NAMES[lbl][:10]}</span>
                    <div style="flex:1;height:5px;background:#101828;border-radius:3px;">
                        <div style="width:{int(pct)}%;height:5px;background:{color};border-radius:3px;"></div>
                    </div>
                    <span style="color:{color};width:36px;text-align:right;">{pct:.0f}%</span>
                </div>""", unsafe_allow_html=True)

        if fuzzy_result:
            rec = fuzzy_result["recommendation"]
            rc  = rec_class(rec["level"])
            st.markdown(f"""
            <div class="rec-box {rc}" style="margin-top:10px;">
                <div style="font-size:.58rem;letter-spacing:.15em;font-family:Orbitron,monospace;
                            opacity:.7;margin-bottom:4px;">FUZZY RECOMMENDATION</div>
                <div style="font-weight:500;">{rec['action']}</div>
                <div style="margin-top:4px;opacity:.8;">⏱ {rec['urgency']}</div>
            </div>""", unsafe_allow_html=True)

    with col_r:
        st.markdown('<div class="panel-title">Live Sensor Readings</div>',
                    unsafe_allow_html=True)

        grid = '<div class="cards-grid">'
        grid += mcard_html("〰",  "Vibration", vibration, "RMS", vibration_level(vibration))
        grid += mcard_html("🔊", "Noise",     noise,     "ADC", noise_level(noise))
        grid += mcard_html("🌡", "Temp",      temp,      "°C",  temperature_level(temp))
        grid += mcard_html("⚡", "Current",   current,   "mA",  current_level(current))
        grid += mcard_html("🔋", "Voltage",   voltage,   "V",   voltage_level(voltage))
        grid += '</div>'
        st.markdown(grid, unsafe_allow_html=True)

        st.markdown('<div class="panel-title" style="margin-top:4px;">Trend — Last 200 Samples</div>',
                    unsafe_allow_html=True)

        c1, c2 = st.columns(2)

        with c1:
            fv = go.Figure()
            fv.add_trace(go.Scatter(y=df_plot["voltage"], mode="lines", name="Voltage",
                line=dict(color="#4da6ff", width=1.8),
                fill="tozeroy", fillcolor="rgba(77,166,255,0.06)"))
            fv.update_layout(**chart_layout("VOLTAGE  (V)", yrange=[0, 14]))
            st.plotly_chart(fv, width='stretch', config=CHART_CFG)

        with c2:
            fc_fig = go.Figure()
            fc_fig.add_trace(go.Scatter(y=df_plot["current"], mode="lines", name="Current",
                line=dict(color="#f0b429", width=1.8),
                fill="tozeroy", fillcolor="rgba(240,180,41,0.06)"))
            fc_fig.update_layout(**chart_layout("CURRENT  (mA)", yrange=[-50, 1300]))
            st.plotly_chart(fc_fig, width='stretch', config=CHART_CFG)

        c3, c4 = st.columns(2)

        with c3:
            # ── FFT SPECTRUM — clean line chart ──────────────────────────────
            _sig      = df_plot["vibration"].values
            _N        = len(_sig)
            _yf       = np.abs(fft(_sig - np.mean(_sig)))[:_N//2]
            _xf       = fftfreq(_N, 1.0 / FS)[:_N//2]
            # skip DC (index 0)
            _xf_p     = np.round(_xf[1:], 3)
            _yf_p     = np.round(_yf[1:], 1)
            _peak_idx = int(np.argmax(_yf_p))
            _dom_freq = float(_xf_p[_peak_idx])
            _dom_mag  = float(_yf_p[_peak_idx])
            _ymax     = max(_dom_mag * 1.25, 50.0)

            ffig = go.Figure()
            # filled area under the spectrum line
            ffig.add_trace(go.Scatter(
                x=_xf_p, y=_yf_p,
                mode="lines",
                name="Spectrum",
                line=dict(color="#3ddc84", width=1.5),
                fill="tozeroy",
                fillcolor="rgba(61,220,132,0.08)"
            ))
            # dominant peak marker
            ffig.add_trace(go.Scatter(
                x=[_dom_freq], y=[_dom_mag],
                mode="markers+text",
                name="Peak",
                marker=dict(color="#f05050", size=8, symbol="circle"),
                text=[f"{_dom_freq:.2f} Hz"],
                textposition="top center",
                textfont=dict(size=9, color="#f05050", family="Orbitron"),
                showlegend=False
            ))
            ffig.update_layout(
                **chart_layout(
                    f"VIBRATION  FFT  SPECTRUM  —  Peak: {_dom_freq:.2f} Hz",
                    yrange=[0, _ymax]))
            st.plotly_chart(ffig, width='stretch', config=CHART_CFG)

        with c4:
            fnt = go.Figure()
            fnt.add_trace(go.Scatter(y=df_plot["noise"], mode="lines", name="Noise",
                line=dict(color="#a78bfa", width=1.8)))
            fnt.add_trace(go.Scatter(y=df_plot["temp"], mode="lines", name="Temp (°C)",
                line=dict(color="#f87171", width=1.8), yaxis="y2"))
            fnt.update_layout(**chart_layout("NOISE  &  TEMPERATURE",
                yrange=[1400, 2350], yrange2=[23, 32]))
            st.plotly_chart(fnt, width='stretch', config=CHART_CFG)

except Exception as e:
    st.markdown("""
    <div style="text-align:center;padding:80px;color:#1a3050;
                font-family:'Orbitron',monospace;font-size:.8rem;letter-spacing:.25em;">
        ◈ AWAITING SENSOR DATA ◈
    </div>""", unsafe_allow_html=True)
    st.write(e)

time.sleep(1)
st.rerun()
