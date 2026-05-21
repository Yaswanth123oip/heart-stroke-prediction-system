"""Helper: write the new teal/white app.py"""
import os

NEW_CODE = r'''"""
Stroke Risk Prediction System — Streamlit Web Application (v3 — Teal/White Medical Theme)
===========================================================================================
Run from project root: streamlit run app/app.py
"""

import os, sys, json, warnings
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

st.set_page_config(
    page_title="StrokeGuard AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; }

.stApp { background: #f0f4f8; color: #1a202c; }

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d9488 0%, #0f766e 60%, #134e4a 100%);
}
section[data-testid="stSidebar"] * { color: #f0fdfa !important; }
section[data-testid="stSidebar"] .stSelectbox > div > div {
    background: rgba(255,255,255,0.12) !important;
    border: 1px solid rgba(255,255,255,0.25) !important;
    border-radius: 10px;
}
section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.2) !important; }

.navbar {
    background: linear-gradient(135deg, #0d9488, #0f766e);
    border-radius: 18px; padding: 1.4rem 2rem;
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 1.8rem; box-shadow: 0 8px 32px rgba(13,148,136,0.25);
}
.navbar-brand { font-size: 1.7rem; font-weight: 800; color: #ffffff; letter-spacing: -0.5px; }
.navbar-brand span { color: #99f6e4; }
.navbar-sub { font-size: 0.8rem; color: rgba(255,255,255,0.75); margin-top: 0.2rem; }
.nav-badge {
    background: rgba(255,255,255,0.15); border: 1px solid rgba(255,255,255,0.3);
    color: #ffffff; padding: 0.35rem 1rem; border-radius: 50px;
    font-size: 0.75rem; font-weight: 600;
}

.stat-card {
    background: #ffffff; border-radius: 16px; padding: 1.1rem 1.2rem;
    box-shadow: 0 2px 12px rgba(0,0,0,0.06); border-top: 4px solid #0d9488; text-align: center;
}
.stat-card.a1 { border-top-color: #6366f1; }
.stat-card.a2 { border-top-color: #f59e0b; }
.stat-card.a3 { border-top-color: #ec4899; }
.stat-card.a4 { border-top-color: #10b981; }
.stat-val { font-size: 1.25rem; font-weight: 800; color: #0f172a; word-break: break-word; }
.stat-lbl { font-size: 0.72rem; font-weight: 600; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; margin-top: 0.3rem; }

.risk-card { border-radius: 20px; padding: 2rem; text-align: center; margin-bottom: 1.2rem; }
.risk-card-high { background: linear-gradient(135deg,#fff1f2,#ffe4e6); border: 2px solid #fda4af; box-shadow: 0 8px 30px rgba(244,63,94,.15); }
.risk-card-low  { background: linear-gradient(135deg,#f0fdf4,#dcfce7); border: 2px solid #86efac; box-shadow: 0 8px 30px rgba(34,197,94,.12); }
.risk-pct { font-size: 4rem; font-weight: 800; line-height: 1; letter-spacing: -2px; }
.risk-pct-high { color: #e11d48; }
.risk-pct-low  { color: #16a34a; }
.risk-sub { font-size: 0.85rem; color: #64748b; margin-top: 0.4rem; }
.risk-tag { display: inline-block; margin-top: 0.8rem; padding: 0.45rem 1.5rem; border-radius: 50px; font-size: 1rem; font-weight: 800; }
.risk-tag-high { background: #e11d48; color: #fff; }
.risk-tag-low  { background: #16a34a; color: #fff; }
.model-meta { font-size: 0.73rem; color: #94a3b8; margin-top: 0.6rem; }

.chip {
    display: inline-flex; align-items: center; gap: 0.4rem;
    background: #0d9488; color: #ffffff; padding: 0.3rem 1rem; border-radius: 50px;
    font-size: 0.78rem; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; margin-bottom: 0.8rem;
}

.advisory-high { background: #fff1f2; border: 1.5px solid #fda4af; border-left: 5px solid #e11d48; border-radius: 12px; padding: 1rem 1.2rem; margin: 1rem 0; }
.advisory-low  { background: #f0fdf4; border: 1.5px solid #86efac; border-left: 5px solid #16a34a; border-radius: 12px; padding: 1rem 1.2rem; margin: 1rem 0; }
.advisory-title { font-weight: 800; font-size: 0.95rem; }
.advisory-text  { font-size: 0.84rem; color: #475569; margin-top: 0.4rem; line-height: 1.6; }

.hosp-card { background: #ffffff; border-radius: 14px; padding: 1rem 1.3rem; margin: 0.6rem 0; border: 1px solid #e2e8f0; border-left: 5px solid #0d9488; box-shadow: 0 2px 10px rgba(0,0,0,.05); }
.hosp-name { font-weight: 700; font-size: 1rem; color: #0f172a; }
.hosp-meta { font-size: 0.82rem; color: #64748b; margin-top: 0.4rem; line-height: 1.8; }
.hosp-badge { display: inline-block; background: #f0fdf4; border: 1px solid #86efac; color: #16a34a; padding: 0.15rem 0.6rem; border-radius: 50px; font-size: 0.72rem; font-weight: 600; margin-right: 0.4rem; }

.guide-card { background: #ffffff; border-radius: 14px; padding: 1rem 1.3rem; margin: 0.6rem 0; border: 1px solid #e2e8f0; border-left: 5px solid; box-shadow: 0 2px 8px rgba(0,0,0,.04); }
.gc-red    { border-left-color: #e11d48; }
.gc-orange { border-left-color: #f59e0b; }
.gc-green  { border-left-color: #16a34a; }
.gc-blue   { border-left-color: #6366f1; }
.gc-title  { font-weight: 700; font-size: 0.95rem; color: #0f172a; }
.gc-text   { font-size: 0.84rem; color: #475569; margin-top: 0.4rem; line-height: 1.6; white-space: pre-line; }

div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #0d9488, #0f766e); color: #ffffff; border: none;
    padding: 0.8rem 2rem; border-radius: 50px; font-size: 1rem; font-weight: 700; width: 100%;
    box-shadow: 0 4px 20px rgba(13,148,136,.35);
}

.empty-state { text-align: center; padding: 5rem 2rem; color: #94a3b8; }
.empty-icon  { font-size: 5rem; margin-bottom: 1.2rem; }
.empty-title { font-size: 1.3rem; font-weight: 700; color: #64748b; }
</style>
""", unsafe_allow_html=True)


def _render_hospitals(hosp_data):
    if hosp_data.get('error'):
        st.warning(hosp_data['error'])
    hospitals = hosp_data.get('hospitals', [])
    if hospitals:
        st.success(f"✅ Found **{len(hospitals)}** healthcare facilities within 10 km")
        for h in hospitals:
            phone_str = f"<br>📞 <b>{h['phone']}</b>" if h['phone'] != 'N/A' else ""
            st.markdown(f"""
            <div class="hosp-card">
              <div class="hosp-name">🏥 {h['name']}</div>
              <div class="hosp-meta">
                <span class="hosp-badge">📍 {h['distance_km']} km</span>
                <span class="hosp-badge">🏷️ {h['type']}</span>
                {phone_str}<br>📌 {h['address']}
              </div>
            </div>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="⚙️ Loading AI engine…")
def load_model():
    from app.predictor import load_artifacts
    load_artifacts()
    return True

@st.cache_data(show_spinner=False)
def load_metrics():
    base   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_f  = os.path.join(base, 'outputs', 'metrics.json')
    meta_f = os.path.join(base, 'models',  'metadata.json')
    metrics, meta = {}, {}
    if os.path.exists(out_f):
        with open(out_f)  as f: metrics = json.load(f)
    if os.path.exists(meta_f):
        with open(meta_f) as f: meta    = json.load(f)
    return metrics, meta

try:
    load_model()
except Exception as e:
    st.error(f"⚠️ Model not found. Run `python train_model.py` first.\n\n`{e}`")
    st.stop()

from app.predictor import predict, get_waterfall_fig, get_personalized_guidance
from app.hospital_finder import get_hospitals_for_city, get_hospitals_for_coords

metrics, meta = load_metrics()

# ── SIDEBAR ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:1.2rem 0 0.5rem;">
      <div style="font-size:2.2rem;">🧠</div>
      <div style="font-size:1.1rem;font-weight:800;color:#ffffff;">StrokeGuard AI</div>
      <div style="font-size:0.72rem;color:rgba(255,255,255,0.6);margin-top:0.2rem;">Patient Risk Assessment</div>
    </div><hr>
    """, unsafe_allow_html=True)

    st.markdown('<p style="font-size:0.7rem;font-weight:800;text-transform:uppercase;letter-spacing:0.1em;color:#99f6e4;">👤 Demographics</p>', unsafe_allow_html=True)
    age          = st.slider("Age", 1, 100, 45)
    gender       = st.selectbox("Gender", ["Male", "Female"])
    ever_married = st.selectbox("Marital Status", ["Yes", "No"],
                                format_func=lambda x: "Married" if x=="Yes" else "Single/Other")
    residence    = st.selectbox("Residence Type", ["Urban", "Rural"])
    work_type    = st.selectbox("Work Type",
                    ["Private","Self-employed","Govt_job","children","Never_worked"],
                    format_func=lambda x: {"children":"Child/Student","Never_worked":"Never Worked"}.get(x,x))

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown('<p style="font-size:0.7rem;font-weight:800;text-transform:uppercase;letter-spacing:0.1em;color:#99f6e4;">🩺 Clinical Indicators</p>', unsafe_allow_html=True)
    hypertension   = st.toggle("Hypertension",  value=False)
    heart_disease  = st.toggle("Heart Disease",  value=False)
    smoking_status = st.selectbox("Smoking Status",
                        ["never smoked","formerly smoked","smokes","Unknown"])

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown('<p style="font-size:0.7rem;font-weight:800;text-transform:uppercase;letter-spacing:0.1em;color:#99f6e4;">🔬 Lab Values</p>', unsafe_allow_html=True)
    avg_glucose = st.slider("Avg Glucose (mg/dL)", 50.0, 300.0, 100.0, 0.5)
    bmi         = st.slider("BMI (kg/m²)", 10.0, 60.0, 25.0, 0.1)

    st.markdown("<br>", unsafe_allow_html=True)
    predict_clicked = st.button("🔮  Predict Stroke Risk", use_container_width=True)
    st.markdown("""<hr>
    <div style="font-size:0.68rem;color:rgba(255,255,255,0.45);text-align:center;">
    ⚠️ Educational & research use only.<br>Not a clinical diagnostic tool.
    </div>""", unsafe_allow_html=True)

# ── NAVBAR ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="navbar">
  <div>
    <div class="navbar-brand">🧠 Stroke<span>Guard</span> AI</div>
    <div class="navbar-sub">Explainable Machine Learning · Stroke Risk Prediction</div>
  </div>
  <span class="nav-badge">⚕️ Research & Education Only</span>
</div>
""", unsafe_allow_html=True)

# ── STAT CARDS ──────────────────────────────────────────────────────────────────
if meta:
    best_name = meta.get('best_model_name', 'N/A')
    bm = metrics.get(best_name, {})
    stats  = [
        ("Best Model", best_name, ""),
        ("ROC-AUC",    f"{bm.get('ROC-AUC',0):.4f}", "a1"),
        ("Recall",     f"{bm.get('Recall',0):.4f}",  "a2"),
        ("F1-Score",   f"{bm.get('F1',0):.4f}",      "a3"),
        ("Threshold",  f"{meta.get('threshold',0.5):.4f}", "a4"),
    ]
    cols = st.columns(5)
    for col, (lbl, val, cls) in zip(cols, stats):
        with col:
            st.markdown(f"""<div class="stat-card {cls}">
              <div class="stat-val">{val}</div>
              <div class="stat-lbl">{lbl}</div>
            </div>""", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

# ── TABS ────────────────────────────────────────────────────────────────────────
tab_pred, tab_model, tab_about = st.tabs(["🔬  Predict & Explain", "📊  Model Performance", "📖  About"])

with tab_pred:
    if predict_clicked:
        user_input = {
            'age': age, 'avg_glucose_level': avg_glucose, 'bmi': bmi,
            'gender': gender, 'ever_married': ever_married,
            'work_type': work_type, 'Residence_type': residence,
            'smoking_status': smoking_status,
            'hypertension': int(hypertension), 'heart_disease': int(heart_disease),
        }
        with st.spinner("Running AI inference & computing SHAP explanation…"):
            result = predict(user_input)

        prob_pct = result['probability'] * 100
        is_high  = result['label'] == 'High Risk'

        rc1, rc2 = st.columns([0.38, 0.62], gap="large")

        with rc1:
            pct_cls  = "risk-pct-high" if is_high else "risk-pct-low"
            card_cls = "risk-card-high" if is_high else "risk-card-low"
            tag_cls  = "risk-tag-high"  if is_high else "risk-tag-low"
            emoji    = "🚨" if is_high else "✅"
            st.markdown(f"""<div class="risk-card {card_cls}">
              <div class="risk-pct {pct_cls}">{prob_pct:.1f}%</div>
              <div class="risk-sub">Stroke Risk Probability</div>
              <div class="risk-tag {tag_cls}">{emoji} {result['label']}</div>
              <div class="model-meta">{result['model_name']} · threshold {result['threshold']:.4f}</div>
            </div>""", unsafe_allow_html=True)

            if is_high:
                st.markdown("""<div class="advisory-high">
                  <div class="advisory-title" style="color:#b91c1c;">⚕️ Medical Advisory</div>
                  <div class="advisory-text">Elevated stroke risk detected. Please <b>consult a healthcare professional promptly</b>. This tool does not constitute a medical diagnosis.</div>
                </div>""", unsafe_allow_html=True)
                st.markdown('<div class="chip">🏥 Nearby Emergency Hospitals</div>', unsafe_allow_html=True)
                loc_mode = st.radio("Location:", ["City name", "GPS coordinates"], horizontal=True, key="loc", label_visibility="collapsed")
                if loc_mode == "City name":
                    city_input = st.text_input("City", placeholder="e.g. Chennai, Pune", key="city", label_visibility="collapsed")
                    if st.button("🔍 Search Hospitals", key="srch_city"):
                        if city_input.strip():
                            with st.spinner(f"Searching near {city_input}…"):
                                _render_hospitals(get_hospitals_for_city(city_input.strip()))
                        else:
                            st.warning("Please enter a city name.")
                else:
                    hc1, hc2 = st.columns(2)
                    with hc1: lat_in = st.number_input("Latitude",  value=13.0827, format="%.4f")
                    with hc2: lon_in = st.number_input("Longitude", value=80.2707, format="%.4f")
                    if st.button("🔍 Search Hospitals", key="srch_gps"):
                        with st.spinner("Searching near your location…"):
                            _render_hospitals(get_hospitals_for_coords(lat_in, lon_in))
            else:
                st.markdown("""<div class="advisory-low">
                  <div class="advisory-title" style="color:#15803d;">✅ Low Risk Detected</div>
                  <div class="advisory-text">Your current health profile indicates lower stroke risk. Follow the personalized recommendations below.</div>
                </div>""", unsafe_allow_html=True)
                st.markdown('<div class="chip">💡 Personalized Guidance</div>', unsafe_allow_html=True)
                guidance = get_personalized_guidance(result, user_input)
                sev_cls = {'red':'gc-red','orange':'gc-orange','green':'gc-green','blue':'gc-blue'}
                for g in guidance:
                    cls = sev_cls.get(g['severity'], 'gc-blue')
                    st.markdown(f"""<div class="guide-card {cls}">
                      <div class="gc-title">{g['title']}</div>
                      <div class="gc-text">{g['text']}</div>
                    </div>""", unsafe_allow_html=True)

        with rc2:
            st.markdown('<div class="chip">🔍 SHAP Feature Contributions</div>', unsafe_allow_html=True)
            with st.spinner("Generating SHAP waterfall plot…"):
                fig = get_waterfall_fig(result, max_display=10)
                fig.patch.set_facecolor('#f8fafc')
                for ax in fig.get_axes():
                    ax.set_facecolor('#f8fafc')
                st.pyplot(fig, use_container_width=True)
                plt.close()
    else:
        model_name = meta.get('best_model_name', 'XGBoost') if meta else 'XGBoost'
        ec1, ec2, ec3 = st.columns([1, 2, 1])
        with ec2:
            st.markdown(f"""<div class="empty-state">
              <div class="empty-icon">🧠</div>
              <div class="empty-title">Ready to Assess Stroke Risk</div>
              <div style="font-size:0.88rem;margin-top:0.6rem;">
                Fill in the patient profile in the <b>sidebar</b> and click<br>
                <b style="color:#0d9488;">🔮 Predict Stroke Risk</b>
              </div>
              <div style="margin-top:1.5rem;font-size:0.78rem;color:#cbd5e1;">
                Powered by <b style="color:#0d9488;">{model_name}</b> with SHAP explainability
              </div>
            </div>""", unsafe_allow_html=True)

with tab_model:
    import pandas as pd
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir  = os.path.join(base_dir, 'outputs')
    st.markdown('<div class="chip">📊 Model Comparison</div>', unsafe_allow_html=True)
    if metrics:
        df_m = pd.DataFrame(metrics).T[['ROC-AUC','Recall','F1']].astype(float)
        df_m = df_m.sort_values('ROC-AUC', ascending=False)
        df_m.index.name = 'Model'
        st.dataframe(
            df_m.style
                .background_gradient(cmap='Greens', subset=['ROC-AUC'])
                .background_gradient(cmap='Blues',  subset=['Recall'])
                .background_gradient(cmap='Purples',subset=['F1'])
                .format("{:.4f}"),
            use_container_width=True)
    else:
        st.info("Run `python train_model.py` to generate model metrics.")
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="chip">📈 Evaluation Plots</div>', unsafe_allow_html=True)
    plots = [
        ('roc_curves.png','📈 ROC Curve Comparison'),
        ('confusion_matrices.png','🔢 Confusion Matrices'),
        ('feature_importance.png','📊 Feature Importance (RF)'),
        ('shap_summary.png','🔍 SHAP Global Importance'),
    ]
    r1, r2 = st.columns(2)
    for i, (fname, title) in enumerate(plots):
        fpath = os.path.join(out_dir, fname)
        with (r1 if i % 2 == 0 else r2):
            st.markdown(f"**{title}**")
            if os.path.exists(fpath):
                st.image(fpath, use_container_width=True)
            else:
                st.info("Run `python train_model.py` to generate.")

with tab_about:
    a1, a2 = st.columns([0.55, 0.45], gap="large")
    with a1:
        st.markdown("""
## 🧠 About StrokeGuard AI
**StrokeGuard AI** is a research-grade Explainable ML system for stroke risk prediction.

---

### 🔬 ML Pipeline
| Step | Detail |
|---|---|
| **Dataset** | Kaggle Healthcare Stroke Prediction (5,110 samples) |
| **Imbalance** | SMOTE upsampling |
| **Preprocessing** | Median imputation · OrdinalEncoder · StandardScaler |
| **Models** | Logistic Regression · Random Forest · SVM · XGBoost |
| **Tuning** | GridSearchCV, 5-fold Stratified CV |
| **Selection** | Highest ROC-AUC on held-out test set |
| **Threshold** | Youden's J statistic |
| **XAI** | SHAP TreeExplainer / KernelExplainer |

---

### 🏥 Hospital Finder
Uses **OpenStreetMap Nominatim** + **Overpass API** — free, open-source, no API key required.
""")
    with a2:
        st.markdown("""
### 🔍 Explainable AI (SHAP)
Each prediction includes a **SHAP waterfall chart** showing:
- Features that **increased** risk (positive SHAP)
- Features that **decreased** risk (negative SHAP)
- The **magnitude** of each feature's contribution

---
### 🛠️ Tech Stack
""")
        techs = [
            ("🐍 Python 3.11","Core language"),
            ("⚡ XGBoost","Gradient boosting"),
            ("🌲 scikit-learn","ML pipeline"),
            ("🔍 SHAP","Explainability"),
            ("🌐 Streamlit","Web framework"),
            ("🗺️ OpenStreetMap","Geocoding & POI"),
        ]
        for name, desc in techs:
            st.markdown(f"""<div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;
                padding:.6rem 1rem;margin:.4rem 0;display:flex;align-items:center;gap:.8rem;">
              <span style="font-weight:700;font-size:.88rem;color:#0f172a;">{name}</span>
              <span style="font-size:.78rem;color:#64748b;margin-left:auto;">{desc}</span>
            </div>""", unsafe_allow_html=True)
        st.markdown("> ⚠️ **Disclaimer**: Educational & research purposes only. Not a substitute for professional medical advice.")
'''

target = os.path.join(os.path.dirname(__file__), 'app', 'app.py')
with open(target, 'w', encoding='utf-8') as f:
    f.write(NEW_CODE)
print(f"Written {len(NEW_CODE)} chars to {target}")
lines = NEW_CODE.count('\n')
print(f"Lines: {lines}")
