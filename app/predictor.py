"""
Prediction engine — loads trained model artifacts and runs inference + SHAP.
"""

import os, json, warnings
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from app.logger import logger

warnings.filterwarnings('ignore')

# Patch for older shap versions with scikit-learn >= 1.5
try:
    import sklearn.linear_model
    if not hasattr(sklearn.linear_model.LogisticRegression, 'multi_class'):
        sklearn.linear_model.LogisticRegression.multi_class = property(lambda self: 'ovr')
except Exception:
    pass

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR  = os.path.join(BASE_DIR, 'models')

_ARTIFACT_FILES = [
    'best_model.pkl',
    'preprocessor.pkl',
    'metadata.json',
]

def _artifacts_mtime() -> tuple:
    """
    Return the modification timestamps of all model artifact files.
    Used by app.py as a @st.cache_resource key so the cache is
    automatically invalidated whenever train_model.py regenerates them.
    """
    mtimes = []
    for fname in _ARTIFACT_FILES:
        path = os.path.join(MODEL_DIR, fname)
        mtimes.append(os.path.getmtime(path) if os.path.exists(path) else 0.0)
    return tuple(mtimes)

_model = None
_preproc = None
_meta = None


def load_artifacts() -> None:
    """
    Load model artifacts from disk into module-level globals.
    Idempotent: no-op if artifacts are already loaded.
    Calling this multiple times in the same process is safe and free.
    """
    global _model, _preproc, _meta
    if _model is not None:          # Already loaded — skip expensive disk reads
        return
    
    logger.info("Loading model artifacts from disk...")
    try:
        _model     = joblib.load(os.path.join(MODEL_DIR, 'best_model.pkl'))
        _preproc   = joblib.load(os.path.join(MODEL_DIR, 'preprocessor.pkl'))
        with open(os.path.join(MODEL_DIR, 'metadata.json')) as f:
            _meta = json.load(f)
        logger.info(f"Model artifacts loaded successfully. Best model: {_meta.get('best_model_name')}")
    except Exception as e:
        logger.error(f"Failed to load model artifacts: {e}", exc_info=True)
        raise

def _build_df(user_dict: dict) -> pd.DataFrame:
    """Convert user form dict to a DataFrame with EXACT training base columns."""
    ordered_base = _meta['base_features']
    row = {k: [user_dict[k]] for k in ordered_base}
    df = pd.DataFrame(row)
    
    # Cast only the base numerical formats
    base_num = ['age', 'avg_glucose_level', 'bmi']
    bini = ['hypertension', 'heart_disease']
    for c in base_num:
        df[c] = df[c].astype(float)
    for c in bini:
        df[c] = df[c].astype(int)
        
    # We do NOT run manual feature engineering here.
    # The saved preprocessor.pkl Pipeline intercepts this and generates
    # ['age_glucose', 'age_bmi', etc.] for us under the hood exactly
    # the way it was done in train_model.py.
    return df

def predict(user_dict: dict) -> dict:
    """
    Returns dict with keys:
      label, probability, threshold, shap_values, base_value,
      feature_names, processed_input
    """
    df = _build_df(user_dict)
    X  = _preproc.transform(df)

    proba     = float(_model.predict_proba(X)[0, 1])
    threshold = _meta['threshold']
    label     = 'High Risk' if proba >= threshold else 'Low Risk'

    logger.info(f"Prediction generated: {proba:.4f} probability ({label})")

    n_features = len(_meta['feature_names'])

    # Dynamically create SHAP explainer at runtime safely
    try:
        explainer = shap.Explainer(_model)
        
        # Support across SHAP versions: Try traditional method first, fallback to __call__
        try:
            sv_raw = explainer.shap_values(X)
            ev_raw = getattr(explainer, "expected_value", 0.5)
        except Exception:
            shap_obj = explainer(X)
            sv_raw = shap_obj.values
            ev_raw = shap_obj.base_values

        # Handle classification output list/3D arrays -> select positive class (index 1)
        if isinstance(sv_raw, list):
            sv = sv_raw[1] if len(sv_raw) > 1 else sv_raw[0]
        else:
            sv = np.array(sv_raw)
            if sv.ndim == 3:  # (samples, features, classes)
                sv = sv[:, :, 1]

        # Ensure shap_values is 1D for single prediction
        sv_row = np.array(sv).flatten()[:n_features]

        # Handle base_values
        if isinstance(ev_raw, list):
            ev = ev_raw[1] if len(ev_raw) > 1 else ev_raw[0]
        else:
            ev_arr = np.array(ev_raw).flatten()
            ev = ev_arr[1] if len(ev_arr) > 1 else ev_arr[0]
        base = float(ev)

    except Exception as e:
        logger.warning(f"SHAP Explainer runtime fallback triggered: {e}")
        # Build simple feature importance chart fallback
        if hasattr(_model, 'feature_importances_'):
            fi = np.array(_model.feature_importances_)
            # Scale feature importances artificially to mimic directional magnitude
            sv_row = (fi / (fi.sum() + 1e-9)) * (proba - 0.5)
        elif hasattr(_model, 'coef_'):
            # Linear models
            sv_row = np.array(_model.coef_).flatten()[:n_features] * np.array(X).flatten()[:n_features]
        else:
            sv_row = np.zeros(n_features)

        sv_row = np.array(sv_row).flatten()[:n_features]
        base = 0.5

    return {
        'label':          label,
        'probability':    proba,
        'threshold':      threshold,
        'shap_values':    sv_row.tolist(),
        'base_value':     base,
        'feature_names':  _meta['feature_names'],
        'processed_input': X[0].tolist(),
        'model_name':     _meta['best_model_name'],
    }

def _make_shap_explanation(result: dict) -> shap.Explanation:
    """
    Build a shap.Explanation from the pre-computed values stored in result.
    Handles list outputs (binary classifiers) and ensures 1-D arrays.
    """
    sv = result['shap_values']

    # `predict()` guarantees `sv` is a 1D array of floats.
    sv = np.array(sv, dtype=float).flatten()

    base     = float(result['base_value'])
    data     = np.array(result['processed_input'], dtype=float).flatten()
    fnames   = result['feature_names']

    # Guard: truncate to shortest common length
    n = min(len(sv), len(data), len(fnames))
    sv, data, fnames = sv[:n], data[:n], fnames[:n]

    return shap.Explanation(
        values        = sv,
        base_values   = base,
        data          = data,
        feature_names = list(fnames),
    )


def _fallback_bar_chart(result: dict, max_display: int = 10) -> plt.Figure:
    """
    Horizontal bar chart of top-N absolute SHAP values.
    Used when shap.plots.waterfall() is unavailable or fails.
    """
    sv     = np.array(result['shap_values'], dtype=float).flatten()
    fnames = list(result['feature_names'])
    n_feat = min(len(sv), len(fnames))
    sv, fnames = sv[:n_feat], fnames[:n_feat]

    order  = np.argsort(np.abs(sv))[::-1][:max_display]
    sv_top = sv[order][::-1]
    fn_top = [fnames[i].replace('_', ' ').title() for i in order[::-1]]
    n      = len(sv_top)

    BG, PANEL, GRID_C = '#070918', '#0f1228', '#1a1f3a'
    LABEL_C, DIM_C    = '#c8d0e7', '#5a6080'

    fig, ax = plt.subplots(figsize=(11, max(5, n * 0.65 + 2.0)), facecolor=BG)
    ax.set_facecolor(PANEL)

    colors = ['#f87171' if v > 0 else '#2dd4bf' for v in sv_top]
    bars   = ax.barh(range(n), sv_top, color=colors, edgecolor='none',
                     height=0.52, alpha=0.92, zorder=3)

    for bar, val in zip(bars, sv_top):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_y() + bar.get_height() / 2,
                f'{val:+.3f}', ha='center', va='center',
                fontsize=8.5, color='white', fontweight='bold', zorder=5)

    ax.axvline(0, color='#6c63ff', linestyle='--', linewidth=1.5, alpha=0.6, zorder=4)
    ax.set_yticks(range(n))
    ax.set_yticklabels(fn_top, fontsize=10.5, color=LABEL_C, fontweight='500')
    ax.set_xlabel('SHAP value  (contribution to stroke risk score)', color=DIM_C, fontsize=10)
    ax.set_title(
        f"Feature Impact  ·  {result['label']}  ·  {result['probability']*100:.1f}% Risk",
        color='#ffffff', fontsize=12.5, pad=14, fontweight='bold',
    )
    ax.invert_yaxis()
    ax.grid(axis='x', color=GRID_C, alpha=1.0, linewidth=0.8, zorder=0)
    ax.tick_params(colors=DIM_C, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=1.8)
    return fig


def get_waterfall_fig(result: dict, max_display: int = 10) -> plt.Figure:
    """
    Returns a SHAP waterfall matplotlib Figure.

    Primary path  : shap.plots.waterfall() via the official SHAP API.
    Fallback path : a styled horizontal bar chart if SHAP fails for any reason
                    (version mismatch, unexpected array shape, etc.).
    """
    try:
        exp = _make_shap_explanation(result)

        plt.figure(
            figsize=(11, max(5, min(max_display, len(exp.values)) * 0.65 + 2.0)),
            facecolor='#070918',
        )
        shap.plots.waterfall(exp, max_display=max_display, show=False)

        fig = plt.gcf()
        # Apply dark-theme overrides so it matches the rest of the app
        fig.patch.set_facecolor('#070918')
        for ax in fig.axes:
            ax.set_facecolor('#0f1228')
            ax.tick_params(colors='#c8d0e7')
            ax.xaxis.label.set_color('#5a6080')
            ax.title.set_color('#ffffff')
            for spine in ax.spines.values():
                spine.set_visible(False)
        fig.tight_layout(pad=1.8)
        return fig

    except Exception:
        # SHAP API unavailable or failed — graceful fallback
        plt.close('all')
        return _fallback_bar_chart(result, max_display)

def get_personalized_guidance(result: dict, user_dict: dict) -> list[dict]:
    """
    Returns a list of guidance cards based on user's top risk factors.
    Each card: {title, icon, text, severity}
    """
    sv       = np.array(result['shap_values'])
    fnames   = result['feature_names']
    guidance = []

    # Map feature → risk factor guidance
    factor_map = {
        'age': (
            '🎂 Age-Related Risk',
            'Age is a strong non-modifiable risk factor for stroke. '
            'Regular check-ups (at least annually) are critical after 50. '
            'Monitor blood pressure and cholesterol closely.',
             'orange'
        ),
        'avg_glucose_level': (
            '🍬 Blood Glucose Management',
            'Your glucose level is elevated. High blood sugar damages blood vessels over time. '
            'Reduce refined carbohydrates, increase fiber intake, and exercise 30 min/day. '
            'Consider HbA1c testing every 3 months.',
            'red'
        ),
        'bmi': (
            '⚖️ Weight Management',
            'Excess body weight is linked to hypertension, diabetes, and stroke. '
            'Target a BMI of 18.5–24.9. Aim for 150 min/week of moderate aerobic exercise. '
            'Consult a dietitian for a structured meal plan.',
            'orange'
        ),
        'hypertension': (
            '💉 Blood Pressure Control',
            'Hypertension is the #1 modifiable stroke risk factor. '
            'Target BP < 130/80 mmHg. Take medications as prescribed, reduce sodium intake, '
            'practice stress management (yoga, meditation). Monitor at home weekly.',
            'red'
        ),
        'heart_disease': (
            '❤️ Cardiac Health',
            'Existing heart disease significantly increases stroke risk (especially Afib). '
            'Ensure anticoagulation therapy if prescribed. Avoid smoking and alcohol. '
            'Cardiologist follow-up every 6 months.',
            'red'
        ),
        'smoking_status': (
            '🚭 Smoking Cessation',
            'Smoking doubles stroke risk by thickening blood and narrowing arteries. '
            'Nicotine replacement therapy (patches, gums) or varenicline (Champix) are effective. '
            'National Quitline: 1800-11-2356 (India)',
            'orange'
        ),
        'ever_married': (
            '🏠 Lifestyle & Stress',
            'Work-life balance and social support networks are protective. '
            'Practice mindfulness, ensure 7–8 hrs sleep, and build a support system.',
            'green'
        ),
        'work_type': (
            '💼 Occupational Stress',
            'High-stress or sedentary work environments increase cardiovascular risk. '
            'Take hourly movement breaks, practice desk stretches, and set screen-time limits.',
            'green'
        ),
        'Residence_type': (
            '🏙️ Environmental Factors',
            'Urban residents face higher pollution and stress exposure. '
            'Air quality monitoring, green space access, and noise reduction all affect vascular health.',
            'green'
        ),
    }

    # Pick top 5 features by absolute SHAP value that are positive (increasing risk)
    order = np.argsort(np.abs(sv))[::-1]
    added = 0
    for idx in order:
        fname = fnames[idx]
        if sv[idx] > 0 and fname in factor_map:
            title, text, severity = factor_map[fname]
            guidance.append({'title': title, 'text': text, 'severity': severity})
            added += 1
        if added >= 5:
            break

    # Always add monitoring schedule
    guidance.append({
        'title': '📅 Recommended Monitoring Schedule',
        'text': (
            '• Blood pressure: Weekly at home, monthly at clinic\n'
            '• Fasting glucose: Every 3 months\n'
            '• BMI check: Monthly\n'
            '• Cholesterol (LDL/HDL): Every 6 months\n'
            '• ECG: Annually (more frequent if cardiac history)\n'
            '• Full physical exam: Annually'
        ),
        'severity': 'blue'
    })

    return guidance
