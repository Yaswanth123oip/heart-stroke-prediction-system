"""
Stroke Risk Prediction System - Model Training Script
======================================================
Trains 4 ML models + ensemble + stacking, selects the best by composite
score (ROC-AUC + Recall + Balanced-Accuracy), calibrates probabilities,
and saves artifacts.
Run: python train_model.py
"""

import os
import sys
import json
import warnings
import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import shap

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.ensemble import (RandomForestClassifier, HistGradientBoostingClassifier,
                               VotingClassifier, StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (roc_auc_score, recall_score, f1_score, accuracy_score,
                             balanced_accuracy_score, confusion_matrix, roc_curve,
                             precision_score, average_precision_score)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings('ignore')

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'healthcare-dataset-stroke-data.csv')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
OUT_DIR   = os.path.join(BASE_DIR, 'outputs')
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUT_DIR,   exist_ok=True)

# ─── Style ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#0f1117',
    'axes.facecolor':   '#1a1d2e',
    'axes.edgecolor':   '#3d4166',
    'text.color':       '#e0e0e0',
    'axes.labelcolor':  '#e0e0e0',
    'xtick.color':      '#b0b0b0',
    'ytick.color':      '#b0b0b0',
    'grid.color':       '#2d3148',
    'grid.alpha':       0.5,
})

# 6 colors for 6 models
PALETTE = ['#6c63ff', '#ff6584', '#43c6ac', '#f7971e', '#a855f7', '#eb4f27']

# ─── 1. Load Data ─────────────────────────────────────────────────────────────
print("=" * 60)
print("  STROKE RISK PREDICTION - MODEL TRAINING (v2)")
print("=" * 60)

df = pd.read_csv(DATA_PATH)
print(f"\n[1] Dataset loaded: {df.shape[0]} rows × {df.shape[1]} cols")
print(f"    Class distribution:\n{df['stroke'].value_counts(normalize=True).round(4)}")

# ─── 2. Preprocessing ─────────────────────────────────────────────────────────
df = df.drop(columns=['id'])
df = df[df['gender'] != 'Other']   # Remove 1 ambiguous entry

NUMERICAL   = ['age', 'avg_glucose_level', 'bmi']
CATEGORICAL = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']
BINARY      = ['hypertension', 'heart_disease']

FEATURE_COLS = NUMERICAL + CATEGORICAL + BINARY
TARGET_COL   = 'stroke'

X = df[FEATURE_COLS].copy()
y = df[TARGET_COL].copy()

# ─── 2b. Feature Engineering (Pipeline Integration) ─────────────────────────
NEW_NUMERICAL = ['age_glucose', 'age_bmi', 'age_hypertension', 'glucose_bmi', 'risk_count']
ALL_NUMERICAL = NUMERICAL + NEW_NUMERICAL

print(f"\n[2] Base features: {FEATURE_COLS}")
print(f"    Missing values:\n{X.isnull().sum()[X.isnull().sum() > 0]}")

# ─── 3. Build Preprocessor ────────────────────────────────────────────────────
# Must import after setting up BASE_DIR so relative imports work
sys.path.insert(0, BASE_DIR)
from app.ml_pipeline import StrokeFeatureEngineer

num_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler',  StandardScaler())
])

cat_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
])

col_trans = ColumnTransformer(transformers=[
    ('num', num_transformer, ALL_NUMERICAL),
    ('cat', cat_transformer, CATEGORICAL),
    ('bin', 'passthrough',   BINARY)
])

preprocessor = Pipeline([
    ('engineer', StrokeFeatureEngineer()),
    ('transform', col_trans)
])

X_processed = preprocessor.fit_transform(X)
print(f"\n[3] Preprocessor fitted. Processed shape: {X_processed.shape}")

# ─── 4. Train / Test Split + SMOTE ────────────────────────────────────────────
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_processed, y, test_size=0.2, stratify=y, random_state=42
)

sm = SMOTE(random_state=42, k_neighbors=7)
X_train, y_train_sm = sm.fit_resample(X_train_raw, y_train)
print(f"\n[4] After SMOTE: {np.bincount(y_train_sm)} (0=no stroke, 1=stroke)")

feature_names_out = ALL_NUMERICAL + CATEGORICAL + BINARY

# ── Composite scoring ─────────────────────────────────────────────────────────
def composite_score(y_true, y_proba, y_pred):
    """
    Weighted composite: 40% ROC-AUC + 40% Recall + 20% Balanced-Accuracy.
    Prioritises catching actual stroke cases while staying globally calibrated.
    """
    auc = roc_auc_score(y_true, y_proba)
    rec = recall_score(y_true, y_pred)
    bal = balanced_accuracy_score(y_true, y_pred)
    return 0.40 * auc + 0.40 * rec + 0.20 * bal

# ─── 5. Model Definitions ─────────────────────────────────────────────────────
models = {
    'Random Forest': (
        RandomForestClassifier(random_state=42, n_jobs=2, class_weight='balanced'),
        {
            'n_estimators':      [200, 400, 600, 800],
            'max_depth':         [5, 10, 15, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf':  [1, 2, 4],
            'max_features':      ['sqrt', 'log2']
        }
    ),
    'HistGradientBoosting': (
        HistGradientBoostingClassifier(
            random_state=42, max_iter=600,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=20
        ),
        {
            'learning_rate':    [0.01, 0.03, 0.05, 0.1, 0.2],
            'max_depth':        [3, 5, 7, 10, None],
            'min_samples_leaf': [10, 20, 30, 50],
            'l2_regularization':[0.0, 0.1, 0.5, 1.0, 5.0],
            'max_leaf_nodes':   [15, 31, 63, None],
        }
    ),
    'XGBoost': (
        XGBClassifier(eval_metric='logloss', random_state=42, n_jobs=2,
                      tree_method='hist'),
        {
            'n_estimators':     [200, 400, 600, 800],
            'max_depth':        [3, 4, 5, 6, 7],
            'learning_rate':    [0.01, 0.03, 0.05, 0.1],
            'scale_pos_weight': [3, 5, 7, 10, 15],
            'subsample':        [0.6, 0.7, 0.8, 0.9, 1.0],
            'colsample_bytree': [0.6, 0.7, 0.8, 1.0],
            'gamma':            [0, 0.1, 0.3, 0.5, 1.0],
            'min_child_weight': [1, 3, 5],
            'reg_alpha':        [0, 0.01, 0.1],
            'reg_lambda':       [1, 1.5, 2.0],
        }
    ),
    'LightGBM': (
        LGBMClassifier(random_state=42, n_jobs=2, class_weight='balanced',
                       verbose=-1),
        {
            'n_estimators':       [200, 400, 600, 800],
            'max_depth':          [3, 5, 7, 10, -1],
            'learning_rate':      [0.01, 0.03, 0.05, 0.1],
            'num_leaves':         [15, 31, 63, 127],
            'min_child_samples':  [10, 20, 30, 50],
            'subsample':          [0.6, 0.8, 1.0],
            'colsample_bytree':   [0.6, 0.8, 1.0],
            'reg_alpha':          [0, 0.01, 0.1],
            'reg_lambda':         [0, 0.1, 1.0],
        }
    ),
}

# ─── 6. Train & Tune ──────────────────────────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results       = {}
trained_models = {}

print("\n[5] Training models with RandomizedSearchCV (5-fold CV, n_iter=80)...")
for name, (model, params) in models.items():
    print(f"\n    -> Tuning {name} ...", flush=True)
    rs = RandomizedSearchCV(
        model, params, cv=cv, scoring='roc_auc',
        n_jobs=2, n_iter=80, random_state=42, verbose=0
    )
    rs.fit(X_train, y_train_sm)
    best_raw = rs.best_estimator_

    # Calibrate probabilities using isotonic regression (improves probability quality)
    calibrated = CalibratedClassifierCV(best_raw, cv=5, method='isotonic')
    calibrated.fit(X_train, y_train_sm)
    trained_models[name] = calibrated

    cv_score    = rs.best_score_
    y_pred_cal  = calibrated.predict(X_test_raw)
    y_proba_cal = calibrated.predict_proba(X_test_raw)[:, 1]

    acc     = accuracy_score(y_test, y_pred_cal)
    f1      = f1_score(y_test, y_pred_cal)
    rec     = recall_score(y_test, y_pred_cal)
    prec    = precision_score(y_test, y_pred_cal, zero_division=0)
    bal_acc = balanced_accuracy_score(y_test, y_pred_cal)
    auc     = roc_auc_score(y_test, y_proba_cal)
    ap      = average_precision_score(y_test, y_proba_cal)
    comp    = composite_score(y_test, y_proba_cal, y_pred_cal)

    results[name] = {
        'CV_ROC_AUC':            round(cv_score, 4),
        'Test_Balanced_Accuracy': round(bal_acc, 4),
        'ROC-AUC':               round(auc, 4),
        'Average_Precision':     round(ap, 4),
        'Recall':                round(rec, 4),
        'Precision':             round(prec, 4),
        'F1':                    round(f1, 4),
        'Accuracy':              round(acc, 4),
        'Composite_Score':       round(comp, 4),
        'Best Params':           rs.best_params_
    }
    print(f"      CV AUC={cv_score:.4f} | Test AUC={auc:.4f} | Recall={rec:.4f} | BAcc={bal_acc:.4f} | Composite={comp:.4f}")

# ─── 6b. Voting Ensemble ──────────────────────────────────────────────────────
print("\n[5b] Building Voting Ensemble (Soft Voting)...")
ensemble = VotingClassifier(
    estimators=[(n, m) for n, m in trained_models.items()],
    voting='soft', n_jobs=2
)
ensemble.fit(X_train, y_train_sm)
trained_models['Ensemble'] = ensemble

y_pred_ens  = ensemble.predict(X_test_raw)
y_proba_ens = ensemble.predict_proba(X_test_raw)[:, 1]

ens_auc     = roc_auc_score(y_test, y_proba_ens)
ens_rec     = recall_score(y_test, y_pred_ens)
ens_bal_acc = balanced_accuracy_score(y_test, y_pred_ens)
ens_comp    = composite_score(y_test, y_proba_ens, y_pred_ens)
results['Ensemble'] = {
    'CV_ROC_AUC':            0.0,
    'Test_Balanced_Accuracy': round(ens_bal_acc, 4),
    'ROC-AUC':               round(ens_auc, 4),
    'Average_Precision':     round(average_precision_score(y_test, y_proba_ens), 4),
    'Recall':                round(ens_rec, 4),
    'Precision':             round(precision_score(y_test, y_pred_ens, zero_division=0), 4),
    'F1':                    round(f1_score(y_test, y_pred_ens), 4),
    'Accuracy':              round(accuracy_score(y_test, y_pred_ens), 4),
    'Composite_Score':       round(ens_comp, 4),
    'Best Params':           'N/A'
}
print(f"      Ensemble AUC={ens_auc:.4f} | Recall={ens_rec:.4f} | BAcc={ens_bal_acc:.4f} | Composite={ens_comp:.4f}")

# ─── 6c. Stacking Classifier ──────────────────────────────────────────────────
print("\n[5c] Building Stacking Ensemble...")
# Use raw (uncalibrated) best estimators as base learners to avoid double-calibration issues
raw_models = {
    'Random Forest': RandomForestClassifier(random_state=42, n_jobs=2, class_weight='balanced',
                                             n_estimators=400, max_depth=10),
    'XGBoost':       XGBClassifier(eval_metric='logloss', random_state=42, n_jobs=2,
                                   n_estimators=400, max_depth=5, scale_pos_weight=7),
    'LightGBM':      LGBMClassifier(random_state=42, n_jobs=2, class_weight='balanced',
                                    n_estimators=400, num_leaves=63, verbose=-1),
}
stacking_clf = StackingClassifier(
    estimators=list(raw_models.items()),
    final_estimator=LogisticRegression(class_weight='balanced', C=1.0, max_iter=1000),
    cv=5, n_jobs=2
)
stacking_clf.fit(X_train, y_train_sm)
trained_models['Stacking'] = stacking_clf

y_pred_stack  = stacking_clf.predict(X_test_raw)
y_proba_stack = stacking_clf.predict_proba(X_test_raw)[:, 1]

stack_auc     = roc_auc_score(y_test, y_proba_stack)
stack_rec     = recall_score(y_test, y_pred_stack)
stack_bal_acc = balanced_accuracy_score(y_test, y_pred_stack)
stack_comp    = composite_score(y_test, y_proba_stack, y_pred_stack)
results['Stacking'] = {
    'CV_ROC_AUC':            0.0,
    'Test_Balanced_Accuracy': round(stack_bal_acc, 4),
    'ROC-AUC':               round(stack_auc, 4),
    'Average_Precision':     round(average_precision_score(y_test, y_proba_stack), 4),
    'Recall':                round(stack_rec, 4),
    'Precision':             round(precision_score(y_test, y_pred_stack, zero_division=0), 4),
    'F1':                    round(f1_score(y_test, y_pred_stack), 4),
    'Accuracy':              round(accuracy_score(y_test, y_pred_stack), 4),
    'Composite_Score':       round(stack_comp, 4),
    'Best Params':           'N/A'
}
print(f"      Stacking AUC={stack_auc:.4f} | Recall={stack_rec:.4f} | BAcc={stack_bal_acc:.4f} | Composite={stack_comp:.4f}")

# ─── 7. Select Best Model (Composite Score) ────────────────────────────────────
best_name  = max(results, key=lambda n: results[n]['Composite_Score'])
best_model = trained_models[best_name]
print(f"\n[6] Best model by Composite Score: {best_name}")
print(f"    Composite={results[best_name]['Composite_Score']} | AUC={results[best_name]['ROC-AUC']} | Recall={results[best_name]['Recall']}")

# ─── 8. Optimised threshold (Youden's J, clamped to [0.15, 0.50]) ─────────────
y_proba_best = best_model.predict_proba(X_test_raw)[:, 1]
fpr_arr, tpr_arr, thresh_arr = roc_curve(y_test, y_proba_best)

youden_j        = tpr_arr - fpr_arr
best_thresh_idx = int(np.argmax(youden_j))
best_thresh     = float(thresh_arr[best_thresh_idx])
# Clamp [0.15, 0.50] – clinically meaningful range, avoids extreme over-sensitivity
best_thresh = float(np.clip(best_thresh, 0.15, 0.50))
print(f"\n[7] Optimised threshold (Youden's J, clamped [0.15, 0.50]): {best_thresh:.4f}")

y_pred_opt = (y_proba_best >= best_thresh).astype(int)
results[best_name]['Test_Balanced_Accuracy'] = round(balanced_accuracy_score(y_test, y_pred_opt), 4)
results[best_name]['Recall']    = round(recall_score(y_test, y_pred_opt), 4)
results[best_name]['F1']        = round(f1_score(y_test, y_pred_opt), 4)
results[best_name]['Accuracy']  = round(accuracy_score(y_test, y_pred_opt), 4)
results[best_name]['Precision'] = round(precision_score(y_test, y_pred_opt, zero_division=0), 4)
print(f"    Final @ threshold: Recall={results[best_name]['Recall']} | Precision={results[best_name]['Precision']} | F1={results[best_name]['F1']}")

# ─── 9. Save Artifacts ────────────────────────────────────────────────────────
joblib.dump(best_model,   os.path.join(MODEL_DIR, 'best_model.pkl'))
joblib.dump(preprocessor, os.path.join(MODEL_DIR, 'preprocessor.pkl'))

meta = {
    'best_model_name':      best_name,
    'threshold':            best_thresh,
    'feature_names':        feature_names_out,
    'base_features':        FEATURE_COLS,
    'numerical_features':   NUMERICAL,
    'categorical_features': CATEGORICAL,
    'binary_features':      BINARY,
    'metrics':              results,
    'model_type':           best_name,
    'training_date':        datetime.datetime.now().isoformat(),
    'preprocessing_steps':  "StrokeFeatureEngineer + ColumnTransformer + CalibratedClassifierCV(isotonic)",
    'smote_k_neighbors':    7,
    'cv_folds':             5,
    'search_n_iter':        80,
}
with open(os.path.join(MODEL_DIR, 'metadata.json'), 'w') as f:
    json.dump(meta, f, indent=2)

print(f"\n[8] Saved: models/best_model.pkl, models/preprocessor.pkl, models/metadata.json")

# ─── 10. ROC Curve Comparison ─────────────────────────────────────────────────
print("\n[9] Generating ROC curve comparison...")
fig_roc, ax = plt.subplots(figsize=(9, 6))
for idx, (name, model) in enumerate(trained_models.items()):
    yp  = model.predict_proba(X_test_raw)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, yp)
    auc = roc_auc_score(y_test, yp)
    lw  = 3 if name == best_name else 1.5
    ax.plot(fpr, tpr, color=PALETTE[idx % len(PALETTE)], lw=lw,
            label=f"{name} (AUC={auc:.3f}){' ★' if name==best_name else ''}")

ax.plot([0,1],[0,1], 'w--', lw=1, alpha=0.5, label='Random')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curve Comparison — All Models', fontsize=14, pad=15)
ax.legend(framealpha=0.3, fontsize=9)
ax.grid(True, alpha=0.3)
fig_roc.tight_layout()
fig_roc.savefig(os.path.join(OUT_DIR, 'roc_curves.png'), dpi=150, bbox_inches='tight')
plt.close()

# ─── 11. Confusion Matrices ───────────────────────────────────────────────────
print("[10] Generating confusion matrices...")
fig_cm, axes = plt.subplots(2, 3, figsize=(18, 11))
axes = axes.flatten()
for idx, (name, model) in enumerate(trained_models.items()):
    if idx >= len(axes):
        break
    yp = model.predict(X_test_raw)
    cm = confusion_matrix(y_test, yp)
    sns.heatmap(cm, annot=True, fmt='d', ax=axes[idx],
                cmap='RdPu', linewidths=0.5,
                xticklabels=['No Stroke', 'Stroke'],
                yticklabels=['No Stroke', 'Stroke'])
    axes[idx].set_title(f'{name}', fontsize=11)
    axes[idx].set_xlabel('Predicted')
    axes[idx].set_ylabel('Actual')
# Hide any unused subplot
for j in range(len(trained_models), len(axes)):
    axes[j].set_visible(False)
fig_cm.suptitle('Confusion Matrices — All Models', fontsize=14, y=1.01)
fig_cm.tight_layout()
fig_cm.savefig(os.path.join(OUT_DIR, 'confusion_matrices.png'), dpi=150, bbox_inches='tight')
plt.close()

# ─── 12. Feature Importance ────────────────────────────────────────────────────
print("[11] Generating feature importance (SHAP summary)...")
try:
    # For the best model, try to get a SHAP summary
    # For calibrated models we need to access the base estimator
    base_est = best_model
    if hasattr(best_model, 'calibrated_classifiers_'):
        base_est = best_model.calibrated_classifiers_[0].estimator

    if hasattr(base_est, 'feature_importances_'):
        importances = base_est.feature_importances_
        feat_df = pd.DataFrame({'Feature': feature_names_out[:len(importances)], 'Importance': importances})
        feat_df = feat_df.sort_values('Importance', ascending=True)
        fig_fi, ax = plt.subplots(figsize=(9, 7))
        bars = ax.barh(feat_df['Feature'], feat_df['Importance'],
                       color=PALETTE[0], edgecolor='none', alpha=0.85)
        ax.set_xlabel('Importance Score', fontsize=12)
        ax.set_title(f'Feature Importance — {best_name}', fontsize=14, pad=15)
        ax.grid(axis='x', alpha=0.3)
        fig_fi.tight_layout()
        fig_fi.savefig(os.path.join(OUT_DIR, 'feature_importance.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print("    Saved feature_importance.png")
    else:
        print("    Model type doesn't expose feature_importances_, skipping bar chart.")
except Exception as e:
    print(f"    Feature importance unavailable: {e}")

# ─── 13. SHAP Summary ─────────────────────────────────────────────────────────
print("[12] Generating SHAP summary plot (XGBoost base w/ 200 samples)...")
try:
    xgb_model = None
    # Prefer the tuned XGBoost if available
    for nm, mdl in trained_models.items():
        if 'XGBoost' in nm:
            xgb_model = mdl
            break
    if xgb_model is None:
        xgb_model = best_model

    # Get the underlying estimator for SHAP
    shap_est = xgb_model
    if hasattr(xgb_model, 'calibrated_classifiers_'):
        shap_est = xgb_model.calibrated_classifiers_[0].estimator

    explainer   = shap.Explainer(shap_est)
    shap_sample = X_test_raw[:200]
    shap_vals   = explainer.shap_values(shap_sample)
    if isinstance(shap_vals, list):
        shap_vals_pos = shap_vals[1]
    else:
        shap_vals_pos = shap_vals

    fig_shap, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(shap_vals_pos, shap_sample,
                      feature_names=feature_names_out,
                      plot_type='bar', show=False,
                      color=PALETTE[0])
    plt.title('SHAP Feature Importance (Global)', pad=15, fontsize=14, color='#e0e0e0')
    plt.tight_layout()
    fig_shap.savefig(os.path.join(OUT_DIR, 'shap_summary.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("    Saved shap_summary.png")
except Exception as e:
    print(f"    SHAP plot unavailable: {e}")

# ─── 14. Metrics JSON + Accuracy Table ────────────────────────────────────────
metrics_out = {k: {m: v for m, v in v2.items() if m != 'Best Params'}
               for k, v2 in results.items()}
with open(os.path.join(OUT_DIR, 'metrics.json'), 'w') as f:
    json.dump(metrics_out, f, indent=2)

print("[13] Generating accuracy comparison table...")
cols_show   = ['Accuracy', 'Test_Balanced_Accuracy', 'ROC-AUC', 'Recall', 'Precision', 'F1', 'Composite_Score']
metrics_df  = pd.DataFrame.from_dict(metrics_out, orient='index')
# Keep only available columns
cols_show   = [c for c in cols_show if c in metrics_df.columns]
metrics_df  = metrics_df[cols_show].sort_values('Composite_Score', ascending=False).round(4)

fig_tab, ax_tab = plt.subplots(figsize=(13, max(3, len(metrics_df)*0.7)), facecolor='#070918')
ax_tab.axis('off')
table = ax_tab.table(
    cellText  = metrics_df.values,
    rowLabels = metrics_df.index,
    colLabels = metrics_df.columns,
    loc='center', cellLoc='center'
)
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 1.9)
for (row, col), cell in table.get_celld().items():
    if row == 0 or col == -1:
        cell.set_text_props(weight='bold', color='white')
        cell.set_facecolor('#1a1f3a')
    else:
        cell.set_text_props(color='#c8d0e7')
        cell.set_facecolor('#0f1228')
    cell.set_edgecolor('#2a2d42')
plt.title('Final Model Metrics (by Composite Score)', color='white', fontsize=13, pad=20, weight='bold')
fig_tab.tight_layout()
fig_tab.savefig(os.path.join(OUT_DIR, 'accuracy_comparison.png'), dpi=200, bbox_inches='tight')
plt.close()

# ─── 15. Done ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  TRAINING COMPLETE")
print("=" * 60)
print(f"\n  Best Model : {best_name}")
print(f"  ROC-AUC    : {results[best_name]['ROC-AUC']}")
print(f"  Recall     : {results[best_name]['Recall']}")
print(f"  Precision  : {results[best_name]['Precision']}")
print(f"  F1-Score   : {results[best_name]['F1']}")
print(f"  Composite  : {results[best_name]['Composite_Score']}")
print(f"  Threshold  : {best_thresh:.4f}")
print(f"\n  Outputs saved to:")
print(f"    models/ -> best_model.pkl, preprocessor.pkl, metadata.json")
print(f"    outputs/ -> roc_curves.png, confusion_matrices.png, feature_importance.png, shap_summary.png")
print("\n  Run the web app: streamlit run app/app.py")
print("=" * 60)
