import sys
sys.path.insert(0, '.')

from app.predictor import load_artifacts, predict
load_artifacts()
print("Predictor loaded OK")

res = predict({
    'age': 67,
    'avg_glucose_level': 228.0,
    'bmi': 36.0,
    'gender': 'Male',
    'ever_married': 'Yes',
    'work_type': 'Private',
    'Residence_type': 'Urban',
    'smoking_status': 'smokes',
    'hypertension': 1,
    'heart_disease': 0,
})
print(f"Prediction: {res['label']} ({res['probability']*100:.1f}%)")
print(f"Threshold: {res['threshold']:.2f}")
print(f"SHAP values count: {len(res['shap_values'])}")
print(f"Model name: {res.get('model_name', 'N/A')}")
print("All OK!")
