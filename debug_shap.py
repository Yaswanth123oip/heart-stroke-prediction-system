"""Debug SHAP output shapes from the loaded explainer."""
import sys, os
sys.path.insert(0, '.')
import numpy as np
import joblib, json

MODEL_DIR = 'models'
model    = joblib.load(os.path.join(MODEL_DIR, 'best_model.pkl'))
preproc  = joblib.load(os.path.join(MODEL_DIR, 'preprocessor.pkl'))
explainer= joblib.load(os.path.join(MODEL_DIR, 'shap_explainer.pkl'))
meta     = json.load(open(os.path.join(MODEL_DIR, 'metadata.json')))

low_risk = {
    'age': 25.0, 'avg_glucose_level': 88.0, 'bmi': 22.0,
    'gender': 'Female', 'ever_married': 'No', 'work_type': 'Private',
    'Residence_type': 'Rural', 'smoking_status': 'never smoked',
    'hypertension': 0, 'heart_disease': 0
}

ordered = meta['numerical_features'] + meta['categorical_features'] + meta['binary_features']
import pandas as pd
row = {k: [low_risk[k]] for k in ordered}
df  = pd.DataFrame(row)
X   = preproc.transform(df)

print("X shape:", X.shape)
print("Model:", meta['best_model_name'])
print("Expected value:", explainer.expected_value)
print("Expected value type:", type(explainer.expected_value))
try:
    ev_arr = np.array(explainer.expected_value)
    print("EV as np.array:", ev_arr, "shape:", ev_arr.shape)
except Exception as e:
    print("EV error:", e)

print("\nComputing SHAP values...")
sv = explainer.shap_values(X)
print("sv type:", type(sv))
if isinstance(sv, list):
    print("sv is list of", len(sv), "elements")
    for i, s in enumerate(sv):
        print(f"  sv[{i}] shape:", np.array(s).shape)
else:
    print("sv shape:", np.array(sv).shape)
print("\nExpected value / n_features:", len(meta['feature_names']))
