import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class StrokeFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Custom scikit-learn transformer to generate domain-specific medical features.
    
    This ensures that train_model.py and app/predictor.py apply exactly the same
    feature engineering logic during both training and inference, without 
    duplicated code. It is embedded directly in the preprocessing Pipeline.
    """
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        # We must use .copy() to avoid SettingWithCopyWarning
        X_out = X.copy()
        
        # Clinical reasoning: interaction effects of base metrics
        X_out['age_glucose'] = X_out['age'] * X_out['avg_glucose_level']
        X_out['age_bmi'] = X_out['age'] * X_out['bmi']
        X_out['age_hypertension'] = X_out['age'] * X_out['hypertension']
        X_out['glucose_bmi'] = X_out['avg_glucose_level'] * X_out['bmi']
        X_out['risk_count'] = X_out['hypertension'] + X_out['heart_disease']
        
        return X_out
    
    def get_feature_names_out(self, input_features=None):
        """Standard scikit-learn method to track feature names through the pipeline."""
        if input_features is None:
            return None
        return list(input_features) + [
            'age_glucose', 'age_bmi', 'age_hypertension', 
            'glucose_bmi', 'risk_count'
        ]
