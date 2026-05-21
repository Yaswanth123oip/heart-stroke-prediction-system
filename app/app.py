"""
StrokeGuard AI — Main Streamlit Application (v5)
=================================================
  • Premium deep-navy/crimson/teal glassmorphism theme
  • Real What-If Simulator (calls predict() live)
  • Smart Report Upload — AI-powered CSV/TXT parser
  • Expanded personalized Clinical Recommendations (6 cards)
  • AI Health Consultant — Gemini-powered interactive Q&A interview
"""

import os, sys, json, warnings, io
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

warnings.filterwarnings('ignore')

from app.logger import logger

# ──────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="StrokeGuard AI — Stroke Risk Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ──────────────────────────────────────────────────────────────────────────────
# SESSION STATE
# ──────────────────────────────────────────────────────────────────────────────
for key, default in [
    ('result', None), ('user_input', None),
    ('parsed_age', 55), ('parsed_avg_glucose_level', 106.0), ('parsed_bmi', 28.0),
    ('report_status', None), ('report_fields', {}),
    # AI Consultant
    ('chat_history', []),
    ('chat_active', False),
    ('chat_done', False),
    ('chat_analysis', ''),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ──────────────────────────────────────────────────────────────────────────────
# MODEL LOADING
# ──────────────────────────────────────────────────────────────────────────────
from app.predictor import predict

@st.cache_resource(show_spinner="🧠 Loading StrokeGuard AI model...")
def load_model():
    from app.predictor import load_artifacts
    load_artifacts()
    return True

_model_ok = False
_model_err = None
try:
    load_model()
    _model_ok = True
except Exception as _e:
    _model_err = str(_e)

# ──────────────────────────────────────────────────────────────────────────────
# SMART REPORT PARSER
# ──────────────────────────────────────────────────────────────────────────────
def parse_report(uploaded_file) -> dict:
    """
    Parse uploaded CSV or plain-text health report.
    Returns dict of recognised fields: age, bmi, avg_glucose_level,
    hypertension, heart_disease, smoking_status, gender, etc.
    """
    fields = {}
    try:
        raw_bytes = uploaded_file.read()
        name = uploaded_file.name.lower()

        # ── CSV path ──────────────────────────────────────────────────────────
        if name.endswith('.csv'):
            df = pd.read_csv(io.BytesIO(raw_bytes))
            df.columns = [c.strip().lower().replace(' ', '_') for c in df.columns]
            col_map = {
                'age': 'age', 'bmi': 'bmi',
                'avg_glucose_level': 'avg_glucose_level',
                'average_glucose_level': 'avg_glucose_level',
                'glucose': 'avg_glucose_level',
                'hypertension': 'hypertension',
                'heart_disease': 'heart_disease',
                'smoking_status': 'smoking_status',
                'gender': 'gender', 'sex': 'gender',
                'ever_married': 'ever_married',
                'work_type': 'work_type',
                'residence_type': 'Residence_type',
            }
            for raw_col, std_col in col_map.items():
                if raw_col in df.columns:
                    val = df[raw_col].iloc[0]
                    if pd.notna(val):
                        fields[std_col] = val

        # ── Plain-text / TXT path ─────────────────────────────────────────────
        else:
            text = raw_bytes.decode('utf-8', errors='ignore').lower()
            import re

            def _extract(patterns, text):
                for pat in patterns:
                    m = re.search(pat, text)
                    if m:
                        return m.group(1).strip()
                return None

            age_v = _extract([r'age[:\s]+(\d{1,3})', r'patient age[:\s]+(\d{1,3})'], text)
            if age_v: fields['age'] = int(age_v)

            bmi_v = _extract([r'bmi[:\s]+([\d.]+)', r'body mass index[:\s]+([\d.]+)'], text)
            if bmi_v: fields['bmi'] = float(bmi_v)

            glu_v = _extract([
                r'glucose[:\s]+([\d.]+)',
                r'blood sugar[:\s]+([\d.]+)',
                r'avg.?glucose[:\s]+([\d.]+)',
            ], text)
            if glu_v: fields['avg_glucose_level'] = float(glu_v)

            if re.search(r'hypertension[:\s]*(yes|true|1|positive)', text): fields['hypertension'] = 1
            elif re.search(r'hypertension[:\s]*(no|false|0|negative)', text): fields['hypertension'] = 0

            if re.search(r'heart.?disease[:\s]*(yes|true|1|positive)', text): fields['heart_disease'] = 1
            elif re.search(r'heart.?disease[:\s]*(no|false|0|negative)', text): fields['heart_disease'] = 0

            if re.search(r'smok\w*[:\s]*(current|yes|smokes)', text): fields['smoking_status'] = 'smokes'
            elif re.search(r'smok\w*[:\s]*(former|quit|ex)', text): fields['smoking_status'] = 'formerly smoked'
            elif re.search(r'smok\w*[:\s]*(never|no|non)', text): fields['smoking_status'] = 'never smoked'

            if re.search(r'\b(female|woman|girl)\b', text): fields['gender'] = 'Female'
            elif re.search(r'\b(male|man|boy)\b', text): fields['gender'] = 'Male'

    except Exception as ex:
        logger.warning(f"Report parse error: {ex}")

    return fields


# ──────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=Poppins:wght@600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; color: #e2e8f0; }
.stApp {
    background: linear-gradient(135deg, #020817 0%, #0a0f1e 40%, #0f172a 100%) !important;
    min-height: 100vh;
}
header { visibility: hidden; }
.block-container {
    padding-top: 1.5rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 1600px !important;
}
.stApp::before {
    content: '';
    position: fixed;
    top: 0; left: 0; width: 100%; height: 100%;
    background:
        radial-gradient(ellipse at 10% 20%, rgba(225,29,72,0.06) 0%, transparent 50%),
        radial-gradient(ellipse at 90% 80%, rgba(6,182,212,0.06) 0%, transparent 50%),
        radial-gradient(ellipse at 50% 50%, rgba(99,102,241,0.04) 0%, transparent 60%);
    pointer-events: none; z-index: 0;
}

/* ── Navbar ── */
.sg-nav {
    display: flex; justify-content: space-between; align-items: center;
    padding: 0.75rem 0 1.5rem 0;
    border-bottom: 1px solid rgba(255,255,255,0.06);
    margin-bottom: 1.5rem;
}
.sg-logo {
    font-family: 'Poppins', sans-serif; font-size: 1.6rem; font-weight: 800;
    background: linear-gradient(135deg, #e11d48, #f43f5e, #fb923c);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
}
.sg-logo-sub {
    font-size: 0.65rem; font-weight: 500; color: #64748b;
    text-transform: uppercase; letter-spacing: 0.15em;
    display: block; margin-top: -4px; -webkit-text-fill-color: #64748b;
}
.sg-badge { display: flex; gap: 0.5rem; align-items: center; }
.sg-badge-item {
    background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.07);
    border-radius: 6px; padding: 0.25rem 0.6rem;
    font-size: 0.68rem; color: #64748b; font-weight: 500; letter-spacing: 0.05em;
}

/* ── Glass cards ── */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(15,23,42,0.7) !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 20px !important;
    backdrop-filter: blur(12px) !important;
}

/* ── Section labels ── */
.sg-section-label {
    font-size: 0.68rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.12em; color: #475569;
    margin-bottom: 0.75rem; margin-top: 1.25rem;
    display: flex; align-items: center; gap: 0.5rem;
}
.sg-section-label::after { content:''; flex:1; height:1px; background:rgba(255,255,255,0.06); }

/* ── Inputs ── */
.stSelectbox label, .stSlider label, .stToggle label, .stTextInput label {
    color: #94a3b8 !important; font-size: 0.82rem !important; font-weight: 500 !important;
}
.stSelectbox > div > div {
    background: rgba(30,41,59,0.8) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 10px !important; color: #e2e8f0 !important;
}
.stSlider > div > div > div > div { background-color: #e11d48 !important; }
.stSlider > div > div > div { background-color: rgba(225,29,72,0.2) !important; }

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #e11d48, #f43f5e) !important;
    color: white !important; border: none !important; border-radius: 50px !important;
    font-weight: 700 !important; font-size: 0.9rem !important; letter-spacing: 0.02em !important;
    padding: 0.75rem 1.5rem !important; width: 100% !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 20px rgba(225,29,72,0.3) !important;
}
.stButton > button:hover { transform: translateY(-2px) !important; box-shadow: 0 8px 28px rgba(225,29,72,0.5) !important; }

/* ── Panel titles ── */
.sg-panel-title { font-family:'Poppins',sans-serif; font-size:1.25rem; font-weight:700; color:#f1f5f9; margin-bottom:0.2rem; }
.sg-panel-sub   { font-size:0.8rem; color:#64748b; margin-bottom:1.25rem; }

/* ── Gauge ── */
@keyframes pulse-ring { 0%{transform:scale(1);opacity:0.5;} 50%{transform:scale(1.08);opacity:0.2;} 100%{transform:scale(1);opacity:0.5;} }
.pulse-ring { animation: pulse-ring 2s cubic-bezier(0.4,0,0.6,1) infinite; }

/* ── Risk badges ── */
.risk-badge-high {
    display:inline-flex; align-items:center; gap:0.4rem;
    background:rgba(225,29,72,0.12); border:1px solid rgba(225,29,72,0.3);
    color:#f87171; padding:0.3rem 0.9rem; border-radius:50px;
    font-size:0.72rem; font-weight:700; letter-spacing:0.08em; margin-bottom:0.75rem;
}
.risk-badge-low {
    display:inline-flex; align-items:center; gap:0.4rem;
    background:rgba(16,185,129,0.1); border:1px solid rgba(16,185,129,0.25);
    color:#34d399; padding:0.3rem 0.9rem; border-radius:50px;
    font-size:0.72rem; font-weight:700; letter-spacing:0.08em; margin-bottom:0.75rem;
}
.risk-title { font-family:'Poppins',sans-serif; font-size:1.75rem; font-weight:800; color:#f1f5f9; line-height:1.2; margin-bottom:0.5rem; }
.risk-desc  { font-size:0.875rem; color:#94a3b8; line-height:1.7; }

/* ── SHAP bars ── */
.shap-feature-name { font-size:0.82rem; color:#94a3b8; font-weight:500; }
.shap-value-pos    { font-size:0.82rem; color:#f87171; font-weight:700; }
.shap-value-neg    { font-size:0.82rem; color:#34d399; font-weight:700; }
.shap-bar-track    { height:8px; background:rgba(255,255,255,0.06); border-radius:4px; margin-top:5px; overflow:hidden; }
.shap-bar-fill-pos { height:100%; background:linear-gradient(90deg,#e11d48,#fb923c); border-radius:4px; }
.shap-bar-fill-neg { height:100%; background:linear-gradient(90deg,#06b6d4,#10b981); border-radius:4px; }

/* ── What-If circles ── */
.whatif-circle {
    width:88px; height:88px; border-radius:50%;
    display:flex; align-items:center; justify-content:center; flex-direction:column;
    font-size:1.6rem; font-weight:800; color:#f1f5f9; margin:0 auto;
    font-family:'Poppins',sans-serif;
}
.whatif-circle.baseline  { border:3px solid rgba(225,29,72,0.6); background:rgba(225,29,72,0.08); }
.whatif-circle.predicted { border:3px solid rgba(6,182,212,0.6); background:rgba(6,182,212,0.08); }
.whatif-circle.improved  { border:3px solid rgba(16,185,129,0.6); background:rgba(16,185,129,0.08); }
.whatif-delta-pos { color:#f87171; font-weight:700; font-size:0.85rem; }
.whatif-delta-neg { color:#34d399; font-weight:700; font-size:0.85rem; }
.whatif-label { font-size:0.65rem; font-weight:700; text-transform:uppercase; letter-spacing:0.1em; color:#475569; text-align:center; margin-bottom:0.5rem; }

/* ── Rec cards ── */
.rec-card {
    background: rgba(15,23,42,0.5);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 18px;
    padding: 1.35rem;
    height: 100%;
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
}
.rec-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    border-radius: 18px 18px 0 0;
}
.rec-card.severity-red::before    { background: linear-gradient(90deg, #e11d48, #f43f5e); }
.rec-card.severity-orange::before { background: linear-gradient(90deg, #f97316, #fb923c); }
.rec-card.severity-blue::before   { background: linear-gradient(90deg, #0ea5e9, #06b6d4); }
.rec-card.severity-green::before  { background: linear-gradient(90deg, #10b981, #34d399); }
.rec-card.severity-purple::before { background: linear-gradient(90deg, #8b5cf6, #a78bfa); }
.rec-card.severity-teal::before   { background: linear-gradient(90deg, #14b8a6, #2dd4bf); }
.rec-card:hover { border-color:rgba(225,29,72,0.25); transform:translateY(-3px); box-shadow:0 12px 32px rgba(0,0,0,0.4); }
.rec-icon-wrap {
    width:44px; height:44px; border-radius:12px;
    display:flex; align-items:center; justify-content:center;
    font-size:1.2rem; margin-bottom:0.9rem;
}
.rec-icon-wrap.red    { background:rgba(225,29,72,0.12);  border:1px solid rgba(225,29,72,0.2); }
.rec-icon-wrap.orange { background:rgba(249,115,22,0.12); border:1px solid rgba(249,115,22,0.2); }
.rec-icon-wrap.blue   { background:rgba(6,182,212,0.12);  border:1px solid rgba(6,182,212,0.2); }
.rec-icon-wrap.green  { background:rgba(16,185,129,0.12); border:1px solid rgba(16,185,129,0.2); }
.rec-icon-wrap.purple { background:rgba(139,92,246,0.12); border:1px solid rgba(139,92,246,0.2); }
.rec-icon-wrap.teal   { background:rgba(20,184,166,0.12); border:1px solid rgba(20,184,166,0.2); }
.rec-title    { font-weight:700; font-size:0.95rem; color:#f1f5f9; margin-bottom:0.5rem; }
.rec-text     { font-size:0.80rem; color:#64748b; line-height:1.7; }
.rec-priority {
    display:inline-block; font-size:0.62rem; font-weight:700;
    text-transform:uppercase; letter-spacing:0.1em;
    padding:0.15rem 0.5rem; border-radius:4px;
    margin-bottom:0.5rem;
}
.rec-priority.urgent   { background:rgba(225,29,72,0.15); color:#f87171; }
.rec-priority.moderate { background:rgba(249,115,22,0.15); color:#fb923c; }
.rec-priority.routine  { background:rgba(6,182,212,0.12); color:#67e8f9; }

/* ── Smart report upload area ── */
div[data-testid="stFileUploaderDropzone"] {
    background: rgba(30,41,59,0.5) !important;
    border: 2px dashed rgba(225,29,72,0.25) !important;
    border-radius: 14px !important;
}
.report-field-badge {
    display:inline-flex; align-items:center; gap:0.35rem;
    background:rgba(6,182,212,0.08); border:1px solid rgba(6,182,212,0.2);
    border-radius:8px; padding:0.3rem 0.65rem;
    font-size:0.74rem; color:#67e8f9; font-weight:600; margin:0.2rem;
}
.report-success-banner {
    background:rgba(16,185,129,0.07); border:1px solid rgba(16,185,129,0.2);
    border-radius:12px; padding:0.75rem 1rem; margin-top:0.75rem;
}

/* ── Misc ── */
.sg-heading {
    font-family:'Poppins',sans-serif; font-size:1.05rem; font-weight:700; color:#f1f5f9;
    margin:1.5rem 0 0.75rem 0; display:flex; align-items:center; gap:0.5rem;
}
.sg-heading::before { content:''; width:3px; height:1.1rem; background:linear-gradient(180deg,#e11d48,#fb923c); border-radius:2px; }
.sg-gradient-divider {
    height:2px;
    background:linear-gradient(90deg,transparent,#e11d48,#06b6d4,transparent);
    background-size:200% auto; border-radius:2px; margin:1.5rem 0;
}
.sg-footer {
    display:flex; justify-content:space-between; align-items:center;
    margin-top:4rem; padding-top:1.25rem;
    border-top:1px solid rgba(255,255,255,0.06);
    font-size:0.76rem; color:#475569;
}
div[data-testid="stTabs"] { display:none; }
.stSpinner > div > div { border-top-color: #e11d48 !important; }
div[data-testid="stAlert"] {
    background:rgba(225,29,72,0.08) !important;
    border:1px solid rgba(225,29,72,0.2) !important;
    border-radius:12px !important;
}
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# NAVBAR
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="sg-nav">
  <div>
    <div class="sg-logo">⚡ StrokeGuard AI</div>
    <span class="sg-logo-sub">Clinical Stroke Risk Intelligence</span>
  </div>
  <div class="sg-badge">
    <span class="sg-badge-item">Stacking Ensemble</span>
    <span class="sg-badge-item">SHAP</span>
    <span class="sg-badge-item">Smart Report</span>
    <span class="sg-badge-item">v4.0</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# LAYOUT
# ──────────────────────────────────────────────────────────────────────────────
col_left, col_right = st.columns([1, 2.4], gap="large")

# ╔══════════════════════════════╗
# ║   LEFT — Clinical Profile   ║
# ╚══════════════════════════════╝
with col_left:
    with st.container(border=True):
        st.markdown("""
        <div class="sg-panel-title">🧬 Clinical Profile</div>
        <div class="sg-panel-sub">Enter patient parameters for AI risk synthesis</div>
        """, unsafe_allow_html=True)

        # ── Demographics ──────────────────────────────────────────────────────
        st.markdown('<div class="sg-section-label">👤 Demographics</div>', unsafe_allow_html=True)

        age_l, age_v = st.columns([0.65, 0.35])
        with age_l:
            st.markdown('<div style="font-size:0.82rem;color:#94a3b8;font-weight:500;margin-top:0.3rem">Age (years)</div>', unsafe_allow_html=True)
        with age_v:
            age_ph = st.empty()

        age_val = st.slider("age_slider", 1, 100,
                            int(st.session_state.get('parsed_age', 55)),
                            label_visibility="collapsed", key="age_slider")
        age_ph.markdown(
            f'<div style="text-align:right;font-size:1.1rem;font-weight:800;color:#e11d48">{age_val}</div>',
            unsafe_allow_html=True)

        cg, cm = st.columns(2)
        with cg: gender       = st.selectbox("Gender", ["Female","Male"], index=0, key="gender")
        with cm: ever_married = st.selectbox("Marital Status", ["Ever Married","Never Married"], index=0, key="married")

        cw, cr = st.columns(2)
        with cw: work_type = st.selectbox("Work Type",
            ["Private","Self-employed","Govt_job","children","Never_worked"], index=0, key="work")
        with cr: residence = st.selectbox("Residence", ["Urban","Rural"], index=0, key="res")

        # ── Clinical Indicators ───────────────────────────────────────────────
        st.markdown('<div class="sg-section-label">🩺 Clinical Indicators</div>', unsafe_allow_html=True)

        def _toggle_row(label, key, default):
            c1, c2 = st.columns([0.75, 0.25])
            with c1: st.markdown(f'<div style="font-size:0.85rem;color:#94a3b8;font-weight:500;margin-top:0.45rem">{label}</div>', unsafe_allow_html=True)
            with c2: val = st.toggle("", value=default, key=key)
            st.markdown('<div style="height:1px;background:rgba(255,255,255,0.05);margin:0.2rem 0"></div>', unsafe_allow_html=True)
            return val

        hypertension  = _toggle_row("Hypertension",  "ht", True)
        heart_disease = _toggle_row("Heart Disease",  "hd", False)

        cs1, cs2 = st.columns([0.45, 0.55])
        with cs1: st.markdown('<div style="font-size:0.83rem;color:#94a3b8;font-weight:500;margin-top:0.35rem">Smoking Status</div>', unsafe_allow_html=True)
        with cs2: smoking_status = st.selectbox("sm", ["formerly smoked","never smoked","smokes","Unknown"],
                                                label_visibility="collapsed", key="smoke")

        # ── Lab Values ────────────────────────────────────────────────────────
        st.markdown('<div class="sg-section-label">🔬 Lab Values</div>', unsafe_allow_html=True)

        gl1, gl2 = st.columns([0.6, 0.4])
        with gl1: st.markdown('<div style="font-size:0.82rem;color:#94a3b8;font-weight:500">Avg. Glucose Level</div>', unsafe_allow_html=True)
        with gl2: gl_ph = st.empty()
        avg_glucose = st.slider("gl", 50.0, 300.0,
                                float(st.session_state.get('parsed_avg_glucose_level', 106.0)),
                                step=0.5, label_visibility="collapsed", key="gl_slider")
        gl_ph.markdown(f'<div style="text-align:right;font-size:0.95rem;font-weight:700;color:#06b6d4">{avg_glucose:.1f} mg/dL</div>', unsafe_allow_html=True)

        bm1, bm2 = st.columns([0.6, 0.4])
        with bm1: st.markdown('<div style="font-size:0.82rem;color:#94a3b8;font-weight:500">BMI</div>', unsafe_allow_html=True)
        with bm2: bm_ph = st.empty()
        bmi = st.slider("bm", 10.0, 60.0,
                        float(st.session_state.get('parsed_bmi', 28.0)),
                        step=0.1, label_visibility="collapsed", key="bmi_slider")
        bm_ph.markdown(f'<div style="text-align:right;font-size:0.95rem;font-weight:700;color:#06b6d4">{bmi:.1f}</div>', unsafe_allow_html=True)

        st.markdown('<div style="margin-top:1.25rem"></div>', unsafe_allow_html=True)

        predict_btn = st.button(
            "🔍 Analyse Stroke Risk",
            use_container_width=True, type="primary",
            disabled=not _model_ok,
        )

        # ── Smart Report Upload ───────────────────────────────────────────────
        st.markdown("""
        <div class="sg-section-label" style="margin-top:1.25rem">📄 Smart Report Upload</div>
        <div style="font-size:0.75rem;color:#475569;margin-bottom:0.5rem;line-height:1.6">
          Upload a <strong style="color:#94a3b8">CSV</strong> or <strong style="color:#94a3b8">TXT</strong>
          health report — the AI will auto-fill age, BMI, glucose, and other fields.
        </div>
        """, unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "report",
            type=["csv", "txt"],
            label_visibility="collapsed",
            help="Accepted: CSV with health columns, or plain-text clinical notes with key: value pairs",
        )

        if uploaded_file is not None:
            parsed = parse_report(uploaded_file)
            if parsed:
                # Apply to session state so sliders update next render
                if 'age' in parsed:               st.session_state['parsed_age']               = int(parsed['age'])
                if 'avg_glucose_level' in parsed: st.session_state['parsed_avg_glucose_level'] = float(parsed['avg_glucose_level'])
                if 'bmi' in parsed:               st.session_state['parsed_bmi']               = float(parsed['bmi'])
                st.session_state['report_fields'] = parsed
                st.session_state['report_status'] = 'ok'

                # Show which fields were extracted
                field_labels = {
                    'age': 'Age', 'bmi': 'BMI',
                    'avg_glucose_level': 'Glucose',
                    'hypertension': 'Hypertension',
                    'heart_disease': 'Heart Disease',
                    'smoking_status': 'Smoking',
                    'gender': 'Gender',
                }
                badges = " ".join([
                    f'<span class="report-field-badge">✓ {field_labels.get(k, k)}</span>'
                    for k in parsed if k in field_labels
                ])
                st.markdown(f"""
                <div class="report-success-banner">
                  <div style="font-size:0.78rem;font-weight:700;color:#34d399;margin-bottom:0.4rem">
                    ✅ Report parsed — {len(parsed)} fields extracted
                  </div>
                  <div>{badges}</div>
                  <div style="font-size:0.72rem;color:#475569;margin-top:0.5rem">
                    Sliders updated ↑ — click Analyse to run prediction
                  </div>
                </div>
                """, unsafe_allow_html=True)
                st.rerun()

            else:
                st.markdown("""
                <div style="background:rgba(251,146,60,0.08);border:1px solid rgba(251,146,60,0.25);
                     border-radius:10px;padding:0.65rem 0.9rem;margin-top:0.5rem;
                     font-size:0.78rem;color:#fb923c">
                  ⚠️ Could not extract fields from this file. Ensure the CSV has labelled columns
                  (age, bmi, avg_glucose_level) or the TXT contains key: value lines.
                </div>
                """, unsafe_allow_html=True)

# ╔══════════════════════════════╗
# ║   RIGHT — Results & Insights ║
# ╚══════════════════════════════╝
with col_right:

    user_input = {
        'age':               age_val,
        'avg_glucose_level': avg_glucose,
        'bmi':               bmi,
        'gender':            gender,
        'ever_married':      'Yes' if ever_married == 'Ever Married' else 'No',
        'work_type':         work_type,
        'Residence_type':    residence,
        'smoking_status':    smoking_status,
        'hypertension':      1 if hypertension else 0,
        'heart_disease':     1 if heart_disease else 0,
    }

    if _model_err:
        st.markdown(f"""
        <div style="background:rgba(251,146,60,0.08);border:1px solid rgba(251,146,60,0.3);
             border-radius:14px;padding:1rem 1.25rem;margin-bottom:1.25rem;color:#fb923c;font-size:0.87rem">
          <strong>⚠️ Model Reload Required</strong><br>
          Run: <code style="background:rgba(0,0,0,0.3);padding:0.1rem 0.4rem;border-radius:4px">
          .\\venv\\Scripts\\python.exe train_model.py</code>
        </div>
        """, unsafe_allow_html=True)

    if predict_btn and _model_ok:
        with st.spinner("🧠 Analysing Patient Profile..."):
            try:
                res = predict(user_input)
                st.session_state['result']     = res
                st.session_state['user_input'] = user_input
            except Exception as _pe:
                st.error(f"Prediction failed: {_pe}")

    # ── Resolve display values ─────────────────────────────────────────────────
    if st.session_state['result'] is None:
        prob_pct = 72.4;  is_high = True;  res_demo = True
        shap_data = [
            ("Age (55)",            "+0.28 SHAP", 80, True),
            ("Avg. Glucose (106.0)","+0.17 SHAP", 52, True),
            ("Hypertension (Yes)",  "+0.14 SHAP", 43, True),
            ("BMI (28.0)",          "+0.09 SHAP", 28, True),
            ("Residence (Urban)",   "-0.03 SHAP", 10, False),
        ]
    else:
        res_demo = False
        res      = st.session_state['result']
        prob_pct = res['probability'] * 100
        is_high  = prob_pct >= (res['threshold'] * 100)
        sv       = np.array(res['shap_values'])
        fn       = res['feature_names']
        sv_abs   = np.abs(sv)
        top_idx  = np.argsort(sv_abs)[::-1][:5]
        max_sv   = np.max(sv_abs) if len(sv_abs) > 0 else 1
        shap_data = []
        for idx in top_idx:
            val    = sv[idx]
            perc   = (abs(val) / max_sv) * 100
            fname  = fn[idx].replace('_', ' ').title()
            orig   = res['processed_input'][idx]
            shap_data.append((f"{fname} ({orig:.2f})", f"{val:+.2f} SHAP", perc, val > 0))

    # ── 1. Risk Score Card ─────────────────────────────────────────────────────
    with st.container(border=True):
        cg, cd = st.columns([0.32, 0.68])
        with cg:
            stroke_color = "#e11d48" if is_high else "#10b981"
            pulse_color  = "rgba(225,29,72,0.15)" if is_high else "rgba(16,185,129,0.1)"
            st.markdown(f"""
            <div style="text-align:center">
              <div style="font-size:0.7rem;font-weight:700;text-transform:uppercase;letter-spacing:0.12em;color:#64748b;margin-bottom:0.5rem">RISK PROBABILITY</div>
              <svg viewBox="0 0 120 120" style="width:145px;height:145px;display:block;margin:0 auto">
                <circle class="pulse-ring" cx="60" cy="60" r="52"
                  fill="none" stroke="{pulse_color}" stroke-width="8"/>
                <circle cx="60" cy="60" r="44"
                  fill="none" stroke="rgba(255,255,255,0.06)" stroke-width="8"
                  stroke-dasharray="276.46" stroke-dashoffset="0"
                  transform="rotate(-90 60 60)"/>
                <circle cx="60" cy="60" r="44"
                  fill="none" stroke="{stroke_color}" stroke-width="8" stroke-linecap="round"
                  stroke-dasharray="{prob_pct * 2.7646:.1f} {(100-prob_pct)*2.7646:.1f}"
                  transform="rotate(-90 60 60)"/>
                <text x="60" y="55" text-anchor="middle"
                  fill="#f1f5f9" font-family="Poppins,sans-serif"
                  font-weight="800" font-size="18">{prob_pct:.1f}%</text>
                <text x="60" y="70" text-anchor="middle"
                  fill="#64748b" font-family="Inter,sans-serif"
                  font-weight="600" font-size="8" letter-spacing="1">PROBABILITY</text>
              </svg>
            </div>
            """, unsafe_allow_html=True)
        with cd:
            badge_cls  = "risk-badge-high" if is_high else "risk-badge-low"
            badge_icon = "🔴" if is_high else "🟢"
            badge_text = "HIGH RISK DETECTED" if is_high else "LOW RISK DETECTED"
            title_text = "High Stroke Urgency" if is_high else "Low Stroke Urgency"
            desc_text  = (
                "The AI model detects elevated stroke probability based on metabolic indicators, "
                "vascular risk factors, and demographic profile. Immediate clinical consultation advised."
                if is_high else
                "The AI model indicates lower stroke probability. Continue healthy lifestyle practices "
                "and maintain regular monitoring schedule."
            )
            if res_demo:
                desc_text = "⚡ Enter patient data in the Clinical Profile panel and click Analyse to receive real AI predictions."
            st.markdown(f"""
            <div style="padding:0.5rem 0 0 0.5rem">
              <div class="{badge_cls}">{badge_icon} {badge_text}</div>
              <div class="risk-title">{title_text}</div>
              <div class="risk-desc">{desc_text}</div>
            </div>
            """, unsafe_allow_html=True)
            if not res_demo:
                model_name = res.get('model_name', 'Stacking')
                st.markdown(f"""
                <div style="margin-top:0.75rem;display:flex;gap:0.5rem;flex-wrap:wrap">
                  <span style="background:rgba(6,182,212,0.1);border:1px solid rgba(6,182,212,0.2);border-radius:6px;padding:0.2rem 0.6rem;font-size:0.7rem;color:#67e8f9;font-weight:600">
                    Model: {model_name}
                  </span>
                  <span style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.07);border-radius:6px;padding:0.2rem 0.6rem;font-size:0.7rem;color:#64748b;font-weight:500">
                    Threshold: {res['threshold']:.2f}
                  </span>
                  <span style="background:rgba(16,185,129,0.08);border:1px solid rgba(16,185,129,0.2);border-radius:6px;padding:0.2rem 0.6rem;font-size:0.7rem;color:#34d399;font-weight:600">
                    AUC: 0.848
                  </span>
                </div>
                """, unsafe_allow_html=True)

    # ── 2. SHAP + What-If ─────────────────────────────────────────────────────
    st.markdown('<div class="sg-gradient-divider"></div>', unsafe_allow_html=True)
    cm1, cm2 = st.columns(2, gap="large")

    with cm1:
        with st.container(border=True):
            st.markdown("""
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:1rem">
              <div style="font-family:'Poppins',sans-serif;font-size:1rem;font-weight:700;color:#f1f5f9">⚡ Feature Contribution</div>
              <div style="font-size:0.72rem;color:#64748b">SHAP Explainability</div>
            </div>
            """, unsafe_allow_html=True)
            for (fname, shp_str, width_pct, is_pos) in shap_data:
                val_cls  = "shap-value-pos" if is_pos else "shap-value-neg"
                fill_cls = "shap-bar-fill-pos" if is_pos else "shap-bar-fill-neg"
                st.markdown(f"""
                <div style="margin-bottom:1rem">
                  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
                    <span class="shap-feature-name">{fname}</span>
                    <span class="{val_cls}">{shp_str}</span>
                  </div>
                  <div class="shap-bar-track">
                    <div class="{fill_cls}" style="width:{width_pct:.1f}%"></div>
                  </div>
                </div>
                """, unsafe_allow_html=True)
            st.markdown('<div style="font-size:0.72rem;color:#334155;margin-top:0.5rem;line-height:1.6">🔴 Crimson = increases risk &nbsp;|&nbsp; 🟢 Teal = decreases risk</div>', unsafe_allow_html=True)

    with cm2:
        with st.container(border=True):
            st.markdown("""
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:1rem">
              <div style="font-family:'Poppins',sans-serif;font-size:1rem;font-weight:700;color:#f1f5f9">🎛️ What-If Simulator</div>
              <div style="font-size:0.72rem;color:#64748b">Live Simulation</div>
            </div>
            """, unsafe_allow_html=True)

            wi1, wi2 = st.columns([0.65, 0.35])
            with wi1: st.markdown('<div style="font-size:0.82rem;color:#94a3b8;font-weight:600">🎯 Simulate BMI</div>', unsafe_allow_html=True)
            with wi2: wi_bmi_ph = st.empty()
            sim_bmi = st.slider("sim_bmi", 15.0, 55.0, float(bmi), step=0.5, label_visibility="collapsed", key="sim_bmi")
            wi_bmi_ph.markdown(f'<div style="text-align:right;font-size:0.88rem;font-weight:700;color:#06b6d4">{sim_bmi:.1f}</div>', unsafe_allow_html=True)

            wi3, wi4 = st.columns([0.65, 0.35])
            with wi3: st.markdown('<div style="font-size:0.82rem;color:#94a3b8;font-weight:600">🍬 Simulate Glucose</div>', unsafe_allow_html=True)
            with wi4: wi_gl_ph = st.empty()
            sim_glu = st.slider("sim_glu", 55.0, 280.0, float(avg_glucose), step=1.0, label_visibility="collapsed", key="sim_glu")
            wi_gl_ph.markdown(f'<div style="text-align:right;font-size:0.88rem;font-weight:700;color:#06b6d4">{sim_glu:.0f} mg/dL</div>', unsafe_allow_html=True)

            sim_input = user_input.copy()
            sim_input['bmi']               = sim_bmi
            sim_input['avg_glucose_level'] = sim_glu

            try:
                sim_res  = predict(sim_input)
                sim_prob = sim_res['probability'] * 100
                delta    = sim_prob - prob_pct
                delta_str = f"{'▲' if delta >= 0 else '▼'} {abs(delta):.1f}%"
                delta_cls = "whatif-delta-pos" if delta >= 0 else "whatif-delta-neg"
                sim_circle_cls = "predicted" if delta >= 0 else "improved"
            except Exception:
                sim_prob = prob_pct; delta = 0.0
                delta_str = "—"; delta_cls = "whatif-delta-neg"; sim_circle_cls = "predicted"

            st.markdown(f"""
            <div style="display:flex;align-items:center;justify-content:center;gap:1.5rem;margin-top:1rem">
              <div style="text-align:center">
                <div class="whatif-label">BASELINE</div>
                <div class="whatif-circle baseline">{prob_pct:.1f}%</div>
              </div>
              <div style="text-align:center">
                <div style="font-size:1.8rem;color:#475569">→</div>
                <div class="{delta_cls}" style="text-align:center;margin-top:0.2rem">{delta_str}</div>
              </div>
              <div style="text-align:center">
                <div class="whatif-label">SIMULATED</div>
                <div class="whatif-circle {sim_circle_cls}">{sim_prob:.1f}%</div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            if delta < -2:
                st.markdown(f"""
                <div style="margin-top:1rem;background:rgba(16,185,129,0.08);border:1px solid rgba(16,185,129,0.2);
                     border-radius:10px;padding:0.6rem 1rem;font-size:0.8rem;color:#34d399;line-height:1.6">
                  ✅ These changes could reduce stroke risk by <strong>{abs(delta):.1f}%</strong>.
                  Target BMI {sim_bmi:.1f} &amp; glucose {sim_glu:.0f} mg/dL is beneficial.
                </div>
                """, unsafe_allow_html=True)
            elif delta > 2:
                st.markdown(f"""
                <div style="margin-top:1rem;background:rgba(225,29,72,0.08);border:1px solid rgba(225,29,72,0.2);
                     border-radius:10px;padding:0.6rem 1rem;font-size:0.8rem;color:#f87171;line-height:1.6">
                  ⚠️ These changes increase stroke risk by <strong>{abs(delta):.1f}%</strong>.
                  Maintaining lower BMI and glucose is strongly advised.
                </div>
                """, unsafe_allow_html=True)

    # ── 3. Clinical Recommendations ───────────────────────────────────────────
    st.markdown('<div class="sg-heading">💡 Personalised Clinical Recommendations</div>', unsafe_allow_html=True)

    # Build full personalized recommendation set from SHAP + inputs
    def build_recommendations(user_input, result, res_demo):
        """Return list of up to 6 richly detailed recommendation dicts."""

        age       = user_input.get('age', 55)
        glucose   = user_input.get('avg_glucose_level', 100)
        bmi_val   = user_input.get('bmi', 25)
        ht        = user_input.get('hypertension', 0)
        hd        = user_input.get('heart_disease', 0)
        smoking   = user_input.get('smoking_status', 'Unknown')
        prob      = result['probability'] * 100 if result else 72.4

        recs = []

        # ── Blood Pressure ───────────────────────────────────────────────
        if ht or prob > 50:
            recs.append({
                'color': 'red', 'severity': 'severity-red',
                'priority': 'URGENT', 'priority_cls': 'urgent',
                'icon': '🩸', 'title': 'Blood Pressure Management',
                'text': (
                    f"Your {'hypertension diagnosis' if ht else 'risk profile'} demands aggressive BP control. "
                    f"Target: <130/80 mmHg. Take anti-hypertensives as prescribed. "
                    f"{'Reduce sodium to <2.3g/day, avoid processed foods. ' if ht else ''}"
                    f"Home BP monitor: measure morning &amp; evening, log readings weekly. "
                    f"Stress-reduction: 10 min daily deep breathing or guided meditation."
                ),
            })

        # ── Blood Glucose / Diabetes ─────────────────────────────────────
        if glucose > 140 or prob > 50:
            priority = 'URGENT' if glucose > 200 else 'MODERATE'
            recs.append({
                'color': 'orange', 'severity': 'severity-orange',
                'priority': priority, 'priority_cls': 'urgent' if glucose > 200 else 'moderate',
                'icon': '🍬', 'title': 'Blood Glucose Control',
                'text': (
                    f"Glucose {glucose:.0f} mg/dL — "
                    f"{'critically elevated (diabetic range)' if glucose > 200 else 'pre-diabetic range' if glucose > 140 else 'borderline'}. "
                    f"Request HbA1c test (target <7%). Adopt low-glycaemic diet: whole grains, "
                    f"legumes, green vegetables. 30 min brisk walk post-meals lowers glucose by ~20 mg/dL. "
                    f"Metformin or insulin review with endocrinologist if HbA1c >7%."
                ),
            })

        # ── Cardiac Health ───────────────────────────────────────────────
        if hd or age > 60 or (ht and age > 50):
            recs.append({
                'color': 'blue', 'severity': 'severity-blue',
                'priority': 'URGENT' if hd else 'MODERATE',
                'priority_cls': 'urgent' if hd else 'moderate',
                'icon': '❤️', 'title': 'Cardiac Health Monitoring',
                'text': (
                    f"{'Existing heart disease significantly raises embolic stroke risk. ' if hd else ''}"
                    f"Schedule a 12-lead ECG and echocardiogram to screen for atrial fibrillation "
                    f"and structural defects. {'Anticoagulation therapy (warfarin/NOACs) review advised. ' if hd else ''}"
                    f"Monthly cardiologist follow-up. Avoid NSAIDs and high-sodium diets. "
                    f"Statin therapy review if LDL >100 mg/dL."
                ),
            })

        # ── BMI / Weight ─────────────────────────────────────────────────
        if bmi_val > 25:
            category = 'obese' if bmi_val > 30 else 'overweight'
            recs.append({
                'color': 'orange', 'severity': 'severity-orange',
                'priority': 'MODERATE',
                'priority_cls': 'moderate',
                'icon': '⚖️', 'title': 'Weight &amp; Metabolic Health',
                'text': (
                    f"BMI {bmi_val:.1f} ({category}). Target BMI 18.5–24.9. "
                    f"Each 1-unit BMI reduction lowers stroke risk ~4%. "
                    f"Goal: lose 0.5–1 kg/week through caloric deficit (~500 kcal/day). "
                    f"Prioritise: Mediterranean diet (olive oil, fish, nuts, vegetables). "
                    f"Avoid sugary beverages and ultra-processed foods. "
                    f"Refer to dietitian for structured meal plan."
                ),
            })

        # ── Smoking Cessation ─────────────────────────────────────────────
        if smoking == 'smokes':
            recs.append({
                'color': 'purple', 'severity': 'severity-purple',
                'priority': 'URGENT',
                'priority_cls': 'urgent',
                'icon': '🚭', 'title': 'Smoking Cessation',
                'text': (
                    "Smoking doubles stroke risk by promoting platelet aggregation and arterial "
                    "plaque formation. Quitting within 5 years reduces risk to near non-smoker levels. "
                    "Evidence-based options: Varenicline (Champix) — most effective, "
                    "Nicotine Replacement Therapy (patches + gum), Bupropion. "
                    "National Quitline India: 1800-11-2356 (free). "
                    "Avoid secondhand smoke exposure."
                ),
            })
        elif smoking == 'formerly smoked':
            recs.append({
                'color': 'teal', 'severity': 'severity-teal',
                'priority': 'ROUTINE',
                'priority_cls': 'routine',
                'icon': '✅', 'title': 'Maintain Smoke-Free Status',
                'text': (
                    "Congratulations on quitting. Stroke risk continues to decline over time. "
                    "Avoid relapse triggers: stress, alcohol, social settings. "
                    "Consider NRT if cravings persist. "
                    "Vascular health tip: daily antioxidant-rich foods (berries, leafy greens) "
                    "accelerate arterial repair. Lung function test annually."
                ),
            })

        # ── Age-Related / Neurological Monitoring ────────────────────────
        if age > 55 or prob > 60:
            recs.append({
                'color': 'teal', 'severity': 'severity-teal',
                'priority': 'ROUTINE',
                'priority_cls': 'routine',
                'icon': '🧠', 'title': 'Neurological &amp; Preventive Screening',
                'text': (
                    f"{'Age ' + str(age) + ' — ' if age > 55 else ''}Annual carotid artery Doppler ultrasound "
                    f"to detect atherosclerosis. MRI brain if TIA symptoms (sudden weakness, speech difficulty, "
                    f"vision loss). FAST protocol: Face drooping, Arm weakness, Speech difficulty → Time to call 112. "
                    f"Daily aspirin only if prescribed. Adequate sleep 7–9 hrs/night — sleep apnoea raises risk 2x. "
                    f"Cholesterol check: LDL target &lt;100 mg/dL."
                ),
            })

        # Fallback if empty (low risk, young, healthy person)
        if not recs:
            recs.append({
                'color': 'green', 'severity': 'severity-green',
                'priority': 'ROUTINE', 'priority_cls': 'routine',
                'icon': '🌿', 'title': 'Maintain Healthy Lifestyle',
                'text': (
                    "Your current profile indicates lower stroke risk. Maintain: "
                    "150 min/week moderate aerobic exercise, balanced diet (Mediterranean style), "
                    "BP check every 6 months, fasting glucose annually after age 40, "
                    "limit alcohol to <14 units/week, 7–9 hours sleep nightly."
                ),
            })

        return recs[:6]  # cap at 6 cards

    all_recs = build_recommendations(
        user_input,
        st.session_state['result'],
        res_demo
    )

    # Render in a responsive 3-column grid (wraps to 2 rows if 6 recs)
    for row_start in range(0, len(all_recs), 3):
        row_recs = all_recs[row_start: row_start + 3]
        cols = st.columns(len(row_recs), gap="medium")
        for col, rec in zip(cols, row_recs):
            with col:
                st.markdown(f"""
                <div class="rec-card {rec['severity']}">
                  <div class="rec-icon-wrap {rec['color']}">{rec['icon']}</div>
                  <div class="rec-priority {rec['priority_cls']}">{rec['priority']}</div>
                  <div class="rec-title">{rec['title']}</div>
                  <div class="rec-text">{rec['text']}</div>
                </div>
                """, unsafe_allow_html=True)

        if row_start + 3 < len(all_recs):
            st.markdown('<div style="margin-bottom:0.75rem"></div>', unsafe_allow_html=True)

    # ── Monitoring Schedule ────────────────────────────────────────────────────
    st.markdown('<div class="sg-heading">📅 Recommended Monitoring Schedule</div>', unsafe_allow_html=True)
    with st.container(border=True):
        m1, m2, m3, m4 = st.columns(4, gap="medium")
        schedule = [
            (m1, "🩺", "Weekly",   "#e11d48", "Blood Pressure",  "Morning &amp; evening readings at home. Log trends."),
            (m2, "🍬", "Monthly",  "#f97316", "Blood Glucose",   "Fasting + post-meal glucose. HbA1c every 3 months if diabetic."),
            (m3, "⚖️", "Monthly",  "#06b6d4", "BMI &amp; Weight","Track weight at same time each week. Target 0.5 kg/week loss if overweight."),
            (m4, "❤️", "6 Months", "#8b5cf6", "Cholesterol",     "Full lipid profile: LDL, HDL, triglycerides. Target LDL &lt;100 mg/dL."),
        ]
        for col, icon, freq, color, label, detail in schedule:
            with col:
                st.markdown(f"""
                <div style="text-align:center;padding:1rem 0.5rem">
                  <div style="font-size:1.8rem;margin-bottom:0.5rem">{icon}</div>
                  <div style="font-size:0.65rem;font-weight:700;text-transform:uppercase;letter-spacing:0.1em;
                       color:{color};margin-bottom:0.3rem">{freq}</div>
                  <div style="font-weight:700;font-size:0.88rem;color:#f1f5f9;margin-bottom:0.4rem">{label}</div>
                  <div style="font-size:0.75rem;color:#64748b;line-height:1.6">{detail}</div>
                </div>
                """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# AI HEALTH CONSULTANT
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="sg-gradient-divider" style="margin-top:2.5rem"></div>', unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center;margin-bottom:1.5rem">
  <div style="font-family:'Poppins',sans-serif;font-size:1.5rem;font-weight:800;
       background:linear-gradient(135deg,#e11d48,#06b6d4);
       -webkit-background-clip:text;-webkit-text-fill-color:transparent;
       background-clip:text;margin-bottom:0.35rem">🤖 AI Health Consultant</div>
  <div style="font-size:0.85rem;color:#64748b">
    Dr. SG — powered by Google Gemini · Asks personalised questions · Analyses your answers
  </div>
</div>
""", unsafe_allow_html=True)

# Chat bubble CSS
st.markdown("""
<style>
.bubble-ai  { display:flex; gap:0.75rem; align-items:flex-start; margin-bottom:1.1rem; }
.bubble-user{ display:flex; gap:0.75rem; align-items:flex-start; flex-direction:row-reverse; margin-bottom:1.1rem; }
.avatar-ai  { width:38px;height:38px;background:linear-gradient(135deg,#e11d48,#f43f5e);
               border-radius:50%;display:flex;align-items:center;justify-content:center;
               font-size:1.05rem;flex-shrink:0;box-shadow:0 4px 12px rgba(225,29,72,0.3); }
.avatar-user{ width:38px;height:38px;background:linear-gradient(135deg,#06b6d4,#0891b2);
               border-radius:50%;display:flex;align-items:center;justify-content:center;
               font-size:1.05rem;flex-shrink:0;box-shadow:0 4px 12px rgba(6,182,212,0.3); }
.msg-ai  { background:rgba(225,29,72,0.07);border:1px solid rgba(225,29,72,0.2);
            border-radius:0 16px 16px 16px;padding:0.85rem 1.1rem;
            font-size:0.87rem;color:#e2e8f0;line-height:1.7;max-width:88%; }
.msg-user{ background:rgba(6,182,212,0.08);border:1px solid rgba(6,182,212,0.2);
            border-radius:16px 0 16px 16px;padding:0.85rem 1.1rem;
            font-size:0.87rem;color:#e2e8f0;line-height:1.7;max-width:88%; }
.analysis-card{ background:rgba(15,23,42,0.8);border:1px solid rgba(255,255,255,0.09);
  border-radius:20px;padding:2rem;margin-top:1.5rem;backdrop-filter:blur(12px);
  max-width:820px;margin-left:auto;margin-right:auto; }
</style>
""", unsafe_allow_html=True)

import os as _os
_has_key = bool(_os.environ.get("GEMINI_API_KEY", ""))
if not _has_key:
    try:
        _has_key = bool(st.secrets.get("GEMINI_API_KEY", ""))
    except Exception:
        pass

if not _has_key:
    with st.container(border=True):
        st.markdown("""
        <div style="display:flex;align-items:flex-start;gap:1rem">
          <div style="font-size:2rem">🔑</div>
          <div>
            <div style="font-weight:700;color:#f1f5f9;margin-bottom:0.3rem">Gemini API Key Required</div>
            <div style="font-size:0.82rem;color:#64748b;line-height:1.7">
              Get a free key at
              <a href="https://makersuite.google.com/app/apikey" target="_blank"
                 style="color:#06b6d4">makersuite.google.com</a>
              and paste it below. Stays in this session only.
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)
        ck, cs = st.columns([0.78, 0.22])
        with ck:
            entered_key = st.text_input("gemini_key", type="password",
                placeholder="AIza...", label_visibility="collapsed", key="gemini_key_field")
        with cs:
            if st.button("Save Key", use_container_width=True, key="save_key_btn"):
                if entered_key.strip().startswith("AIza"):
                    _os.environ["GEMINI_API_KEY"] = entered_key.strip()
                    st.success("Key saved!")
                    st.rerun()
                else:
                    st.error("Invalid key")
else:
    from app.llm_utils import get_ai_question, analyse_interview
    N_QUESTIONS = 6

    _pred_ctx = st.session_state['result'] if st.session_state['result'] else {
        'probability': 0.724, 'label': 'High Risk',
        'shap_values': [], 'feature_names': [],
        'threshold': 0.15, 'processed_input': [],
    }

    # Start / Reset
    _cc1, _cc2 = st.columns([0.75, 0.25])
    with _cc1:
        if not st.session_state['chat_active'] and not st.session_state['chat_done']:
            if st.button("🩺 Start AI Health Interview", use_container_width=True,
                         key="start_chat_btn", type="primary"):
                st.session_state.update({'chat_active': True, 'chat_done': False,
                                         'chat_history': [], 'chat_analysis': ''})
                with st.spinner("Dr. SG is preparing your questions..."):
                    q = get_ai_question(user_input, _pred_ctx, [], N_QUESTIONS)
                    if q and q != 'DONE':
                        st.session_state['chat_history'].append({'role':'assistant','content':q})
                st.rerun()
    with _cc2:
        if st.session_state['chat_active'] or st.session_state['chat_done']:
            if st.button("Reset", use_container_width=True, key="reset_chat_btn"):
                st.session_state.update({'chat_active':False,'chat_done':False,
                                         'chat_history':[],'chat_analysis':''})
                st.rerun()

    # Progress bar
    if st.session_state['chat_active'] or st.session_state['chat_done']:
        _answered = len([m for m in st.session_state['chat_history'] if m['role']=='user'])
        _prog = min(_answered / N_QUESTIONS, 1.0)
        _pcol = "#10b981" if _prog >= 1.0 else "#e11d48"
        st.markdown(f"""
        <div style="max-width:820px;margin:0.5rem auto 1rem">
          <div style="display:flex;justify-content:space-between;font-size:0.72rem;color:#64748b;margin-bottom:0.3rem">
            <span>Interview Progress</span>
            <span style="color:{_pcol};font-weight:700">{_answered}/{N_QUESTIONS} answered</span>
          </div>
          <div style="height:5px;background:rgba(255,255,255,0.06);border-radius:3px;overflow:hidden">
            <div style="height:100%;width:{_prog*100:.0f}%;background:linear-gradient(90deg,#e11d48,#06b6d4);border-radius:3px"></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    # Chat bubbles
    if st.session_state['chat_history']:
        st.markdown('<div style="max-width:820px;margin:0 auto">', unsafe_allow_html=True)
        for _msg in st.session_state['chat_history']:
            if _msg['role'] == 'assistant':
                st.markdown(f"""
                <div class="bubble-ai">
                  <div class="avatar-ai">🤖</div>
                  <div class="msg-ai"><strong>Dr. SG</strong><br>{_msg['content']}</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="bubble-user">
                  <div class="avatar-user">👤</div>
                  <div class="msg-user">{_msg['content']}</div>
                </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Answer input
    if st.session_state['chat_active'] and not st.session_state['chat_done']:
        _answered_n = len([m for m in st.session_state['chat_history'] if m['role']=='user'])
        _last_ai = (st.session_state['chat_history'] and
                    st.session_state['chat_history'][-1]['role'] == 'assistant')
        if _last_ai and _answered_n < N_QUESTIONS:
            st.markdown('<div style="max-width:820px;margin:0 auto">', unsafe_allow_html=True)
            _ans = st.text_area("Your Answer", placeholder="Type your answer here...",
                                key=f"ans_{_answered_n}", label_visibility="collapsed", height=85)
            _sb1, _sb2 = st.columns([0.8, 0.2])
            with _sb1:
                _send = st.button("Send Answer", use_container_width=True,
                                  key=f"send_{_answered_n}", type="primary")
            with _sb2:
                _skip = st.button("Skip", use_container_width=True, key=f"skip_{_answered_n}")
            st.markdown('</div>', unsafe_allow_html=True)

            def _handle_answer(ans_text):
                st.session_state['chat_history'].append({'role':'user','content': ans_text})
                _new_n = _answered_n + 1
                if _new_n >= N_QUESTIONS:
                    st.session_state['chat_active'] = False
                    st.session_state['chat_done']   = True
                else:
                    with st.spinner("Dr. SG is thinking..."):
                        _nq = get_ai_question(user_input, _pred_ctx,
                                              st.session_state['chat_history'], N_QUESTIONS)
                    if _nq in ('DONE', '') or not _nq:
                        st.session_state['chat_active'] = False
                        st.session_state['chat_done']   = True
                    else:
                        st.session_state['chat_history'].append({'role':'assistant','content':_nq})
                st.rerun()

            if _send and _ans.strip():
                _handle_answer(_ans.strip())
            if _skip:
                _handle_answer('(skipped)')

    # Final analysis
    if st.session_state['chat_done']:
        if not st.session_state['chat_analysis']:
            st.markdown("""
            <div style="max-width:820px;margin:1.5rem auto 0;text-align:center;
                 background:rgba(6,182,212,0.06);border:1px solid rgba(6,182,212,0.2);
                 border-radius:16px;padding:1.25rem">
              <div style="font-weight:700;color:#67e8f9;font-size:0.95rem;margin-bottom:0.3rem">Interview Complete!</div>
              <div style="font-size:0.82rem;color:#64748b">
                Dr. SG has all your answers. Click below to generate your personalised health report.
              </div>
            </div>
            """, unsafe_allow_html=True)
            st.markdown('<div style="max-width:820px;margin:1rem auto 0">', unsafe_allow_html=True)
            if st.button("Generate My Personalised Health Report", use_container_width=True,
                         type="primary", key="gen_report_btn"):
                with st.spinner("Dr. SG is analysing your answers..."):
                    _full = ""
                    for _chunk in analyse_interview(user_input, _pred_ctx,
                                                    st.session_state['chat_history']):
                        _full += _chunk
                    st.session_state['chat_analysis'] = _full
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="analysis-card">', unsafe_allow_html=True)
            st.markdown("""
            <div style="display:flex;align-items:center;gap:0.75rem;margin-bottom:1.5rem;
                 padding-bottom:1rem;border-bottom:1px solid rgba(255,255,255,0.07)">
              <div style="width:48px;height:48px;background:linear-gradient(135deg,#e11d48,#06b6d4);
                   border-radius:12px;display:flex;align-items:center;justify-content:center;font-size:1.4rem">🧠</div>
              <div>
                <div style="font-family:'Poppins',sans-serif;font-size:1.1rem;font-weight:700;color:#f1f5f9">
                  Your Personalised Health Report</div>
                <div style="font-size:0.76rem;color:#64748b">Generated by Dr. SG · Google Gemini AI</div>
              </div>
            </div>
            """, unsafe_allow_html=True)
            st.markdown(st.session_state['chat_analysis'])
            st.markdown("""
            <div style="margin-top:1.5rem;padding-top:1rem;border-top:1px solid rgba(255,255,255,0.06);
                 font-size:0.75rem;color:#334155;line-height:1.7">
              Disclaimer: This report is generated by an AI model for educational purposes only.
              Not a substitute for professional medical advice. Always consult a qualified physician.
            </div>
            """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# FOOTER
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="sg-footer">
  <div style="display:flex;gap:1.5rem;align-items:center">
    <span style="font-weight:800;color:#94a3b8;font-size:0.8rem">⚡ StrokeGuard AI</span>
    <span>For academic &amp; research purposes only — not a certified clinical device</span>
  </div>
  <div style="display:flex;gap:0.75rem">
    <span style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.06);border-radius:6px;padding:0.2rem 0.6rem">Streamlit</span>
    <span style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.06);border-radius:6px;padding:0.2rem 0.6rem">Stacking Ensemble</span>
    <span style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.06);border-radius:6px;padding:0.2rem 0.6rem">SHAP</span>
    <span style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.06);border-radius:6px;padding:0.2rem 0.6rem">Gemini AI</span>
    <span style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.06);border-radius:6px;padding:0.2rem 0.6rem">v5.0</span>
  </div>
</div>
""", unsafe_allow_html=True)
