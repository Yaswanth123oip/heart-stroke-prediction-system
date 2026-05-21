"""Quick prediction sanity check script and extended test coverage."""
import sys
import pytest
import matplotlib.pyplot as plt
from unittest.mock import patch, MagicMock

sys.path.insert(0, '.')
from app import predictor
from app.predictor import load_artifacts, predict, get_waterfall_fig

@pytest.fixture(scope="module", autouse=True)
def setup_artifacts():
    load_artifacts()

def test_high_risk_prediction():
    high_risk = {
        'age': 67, 'gender': 'Male',
        'hypertension': 1, 'heart_disease': 1,
        'ever_married': 'Yes', 'work_type': 'Private',
        'Residence_type': 'Urban', 'avg_glucose_level': 228.69,
        'bmi': 36.6, 'smoking_status': 'formerly smoked'
    }
    r = predict(high_risk)
    assert r['label'] == 'High Risk' or r['probability'] > 0.3, f"Expected high risk, got {r}"

def test_low_risk_prediction():
    low_risk = {
        'age': 25, 'gender': 'Female',
        'hypertension': 0, 'heart_disease': 0,
        'ever_married': 'No', 'work_type': 'Private',
        'Residence_type': 'Rural', 'avg_glucose_level': 88.0,
        'bmi': 22.0, 'smoking_status': 'never smoked'
    }
    r2 = predict(low_risk)
    assert r2['label'] == 'Low Risk' or r2['probability'] < 0.5, f"Expected low risk, got {r2}"

def test_extreme_invalid_inputs():
    """Ensure prediction module doesn't crash on wild input ranges (model scaling handles it safely)."""
    extreme_risk = {
        'age': 150, 'gender': 'Male',
        'hypertension': 1, 'heart_disease': 1,
        'ever_married': 'Yes', 'work_type': 'Private',
        'Residence_type': 'Urban', 'avg_glucose_level': 900.0,
        'bmi': 120.0, 'smoking_status': 'smokes'
    }
    r3 = predict(extreme_risk)
    assert 'probability' in r3
    assert 0.0 <= r3['probability'] <= 1.0
    assert 'shap_values' in r3

def test_missing_model_files():
    """Simulate missing file and ensure load_artifacts bubbles the exception correctly."""
    predictor._model = None  # Reset state so it tries to load
    with patch('joblib.load', side_effect=FileNotFoundError("Simulated missing file")):
        with pytest.raises(FileNotFoundError):
            predictor.load_artifacts()
    # Restore model for other tests directly
    predictor.load_artifacts()

def test_shap_fallback_scenario():
    """Simulate SHAP crashing during waterfall generation and ensure the fallback bar chart runs."""
    low_risk = {
        'age': 25, 'gender': 'Female',
        'hypertension': 0, 'heart_disease': 0,
        'ever_married': 'No', 'work_type': 'Private',
        'Residence_type': 'Rural', 'avg_glucose_level': 88.0,
        'bmi': 22.0, 'smoking_status': 'never smoked'
    }
    r2 = predict(low_risk)
    with patch('shap.plots.waterfall', side_effect=Exception("Simulated SHAP crash")):
        fig = get_waterfall_fig(r2)
        assert fig is not None
        assert isinstance(fig, plt.Figure)
