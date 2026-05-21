import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.predictor import load_artifacts, predict

load_artifacts()

user_input_ss = {
    'age': 45.0,
    'gender': 'Male',
    'hypertension': 0,
    'heart_disease': 0,
    'ever_married': 'Yes',
    'work_type': 'Private',
    'Residence_type': 'Urban',
    'avg_glucose_level': 100.0,
    'bmi': 25.0,
    'smoking_status': 'never smoked'
}

try:
    print("Calling predict...")
    res = predict(user_input_ss)
    print("SUCCESS on Predict!")
    
    from app.predictor import get_waterfall_fig
    print("Calling SHAP get_waterfall_fig...")
    fig = get_waterfall_fig(res, max_display=10)
    print("SUCCESS on SHAP Waterfall!")

except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"FAILED: {e}")
