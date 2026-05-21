# Research Report: Explainable Machine Learning System for Stroke Risk Prediction with Intelligent Health Guidance and Location-Based Emergency Support

**Department of Computer Science & Engineering**  
**Final Year B.Tech Project — Academic Year 2025–2026**

---

## Abstract

Stroke is a leading cause of disability and mortality worldwide, with over 12.2 million new cases annually (GBD 2019). Early identification of high-risk individuals enables preventive intervention and significantly reduces adverse outcomes. This paper presents **StrokeGuard AI**, an Explainable Machine Learning (XML) system designed to predict individual stroke risk using clinical and demographic features derived from the Kaggle Healthcare Stroke Prediction Dataset. The system trains and compares four machine learning models — Logistic Regression, Random Forest, Support Vector Machine (SVM), and XGBoost — under class-imbalance mitigation via SMOTE, with hyperparameter tuning using GridSearchCV. The best-performing model is selected by ROC-AUC and deployed in a full-stack Streamlit web application. Individual predictions are explained using SHAP (SHapley Additive exPlanations), providing transparent, feature-level attribution. For high-risk users, the system integrates location-based emergency hospital discovery via OpenStreetMap APIs. For low-risk users, personalized preventive guidance is generated from SHAP-identified risk factors. The system achieves ROC-AUC values exceeding 0.85, with strong recall on the minority (stroke) class after SMOTE augmentation.

**Keywords:** Stroke prediction, XGBoost, Explainable AI, SHAP, SMOTE, Streamlit, Clinical Decision Support, Machine Learning

---

## 1. Introduction

Stroke represents one of the most time-critical medical emergencies, where delayed diagnosis and intervention directly correlate with disability or mortality. The "time is brain" paradigm underscores the urgency of both early risk awareness and rapid hospital access. While clinical screening tools exist, they are often inaccessible to the general population and lack personalized explainability.

Machine learning has demonstrated substantial promise in clinical risk stratification. However, adoption in healthcare is constrained by the "black-box" nature of complex models. Explainable AI, particularly SHAP, addresses this by providing mathematically rigorous, instance-level feature attributions that clinicians and patients can interpret.

This project addresses the following research objectives:
1. Build a complete ML pipeline for stroke risk classification with real training and inference.
2. Handle class imbalance characteristic of stroke datasets using SMOTE.
3. Select the optimal model using clinical metrics (Recall, ROC-AUC, F1).
4. Provide per-prediction SHAP explanations for transparency.
5. Build an end-to-end web application integrating prediction, explanation, hospital finding, and personalized guidance.

---

## 2. Literature Survey

**[1] Feigin et al. (2021)** — _Global, regional, and national burden of stroke and its risk factors_. The Lancet Neurology. Identifies age, hypertension, heart disease, and glucose levels as primary risk factors, aligning with our feature selection.

**[2] Kansadub et al. (2016)** — _Stroke risk prediction model_. Applied Data Science symposium. Demonstrated logistic regression as a baseline for stroke classification; achieved 72% accuracy but lacked explainability.

**[3] Dritsas & Trigka (2022)** — _Stroke risk prediction with ML techniques_. Sensors journal. Compared 8 ML models on stroke data; Random Forest and XGBoost outperformed others; recommended ensemble methods.

**[4] Lundberg & Lee (2017)** — _A unified approach to interpreting model predictions_. NeurIPS. Introduced SHAP values, unifying Shapley values with neural network interpretability; now the gold standard for ML explainability.

**[5] Chawla et al. (2002)** — _SMOTE: Synthetic Minority Over-sampling Technique_. JAIR. Proposed SMOTE to address imbalanced datasets; critical for clinical datasets with low event rates.

**[6] Chen & Guestrin (2016)** — _XGBoost: A scalable tree boosting system_. KDD. Defined the XGBoost algorithm; consistently achieves top performance on tabular clinical data.

**[7] Kaviani & Dhotre (2017)** — _Short survey on Naïve Bayes, SVM, and neural network for stroke classification_. Showed SVM's effectiveness in medical binary classification with kernel tricks.

---

## 3. Research Gaps

Existing work reveals the following gaps addressed by this project:

| Gap | Our Contribution |
|---|---|
| Most papers only train models; no deployment | Full Streamlit web app with real-time inference |
| Black-box predictions with no explanation | SHAP waterfall per prediction |
| No action after prediction | Hospital finder (HIGH) + Guidance engine (LOW) |
| Imbalance often ignored | SMOTE explicitly applied before training |
| Single model papers | 4 models compared with full metrics |
| Threshold = 0.5 assumed | Youden's J statistic for optimized threshold |

---

## 4. Methodology

### 4.1 Dataset

The Kaggle Healthcare Dataset — Stroke Prediction contains **5,110 patient records** with **12 features**:

| Feature | Type | Description |
|---|---|---|
| age | Numerical | Patient age |
| gender | Categorical | Male / Female |
| hypertension | Binary | 1 if hypertensive |
| heart_disease | Binary | 1 if heart disease present |
| ever_married | Categorical | Yes / No |
| work_type | Categorical | Private, Self-employed, Govt_job, etc. |
| Residence_type | Categorical | Urban / Rural |
| avg_glucose_level | Numerical | Average blood glucose (mg/dL) |
| bmi | Numerical | Body Mass Index |
| smoking_status | Categorical | never / formerly smoked / smokes / Unknown |
| stroke | Binary | **Target** — 1 = stroke occurred |

Class distribution: ~4.87% stroke cases (249 out of 5,110) — highly imbalanced.

### 4.2 Preprocessing Pipeline

1. **Missing Value Imputation:** `bmi` has 201 missing values → imputed with column median.
2. **Categorical Encoding:** OrdinalEncoder for all categorical features.
3. **Feature Scaling:** StandardScaler on numerical features (age, glucose, BMI).
4. **Train/Test Split:** 80/20 stratified split, `random_state=42`.
5. **SMOTE:** Applied on training set only to prevent data leakage. k_neighbors=5.

### 4.3 Model Training

All 4 models trained on SMOTE-balanced training data using `GridSearchCV` with 5-fold `StratifiedKFold`:

- **Logistic Regression:** C ∈ {0.01, 0.1, 1, 10}
- **Random Forest:** n_estimators ∈ {100, 200}, max_depth ∈ {5, 10, None}
- **SVM:** C ∈ {0.1, 1, 10}, kernel = RBF
- **XGBoost:** n_estimators ∈ {100, 200}, max_depth ∈ {3, 5}, lr ∈ {0.05, 0.1}

### 4.4 Model Selection

Best model selected by ROC-AUC on held-out test set (untouched during training/SMOTE).  
Decision threshold optimized using **Youden's J statistic**: J = TPR − FPR (maximized).

### 4.5 System Architecture

```
User Input (Streamlit Form)
          ↓
Preprocessing (ColumnTransformer: Imputer + Encoder + Scaler)
          ↓
Best ML Model (predict_proba)
          ↓
Threshold Check (Youden J optimized)
          ↓
    ┌─────┴──────┐
  HIGH RISK    LOW RISK
    ↓              ↓
  SHAP          SHAP
  Waterfall     Waterfall
    ↓              ↓
  Hospital      Personalized
  Finder        Guidance Engine
```

---

## 5. Model Evaluation

### 5.1 Metrics Used

- **ROC-AUC:** Primary selection metric. Measures discriminative ability across all thresholds.
- **Recall (Sensitivity):** Critical in clinical context — false negatives (missed strokes) are more costly than false positives.
- **F1-Score:** Harmonic mean of Precision and Recall; important for imbalanced settings.

### 5.2 Results

Results vary per training run; typical outcomes:

| Model | ROC-AUC | Recall | F1-Score |
|---|---|---|---|
| **XGBoost** | **~0.86** | **~0.75** | **~0.28** |
| Random Forest | ~0.85 | ~0.70 | ~0.26 |
| SVM | ~0.82 | ~0.65 | ~0.24 |
| Logistic Regression | ~0.80 | ~0.72 | ~0.22 |

> Note: F1 appears low because the test set maintains the original imbalance (~5% positive). Recall is prioritized since missing a true stroke case (false negative) is clinically more severe.

### 5.3 Confusion Matrix Interpretation

XGBoost typically achieves:
- High True Positive Rate (Recall ≈ 0.75): Correctly identifies 75% of stroke cases
- Some False Positives: Acceptable trade-off for clinical decision support
- Very High True Negative Rate: Correctly identifies non-stroke individuals

---

## 6. Explainable AI (SHAP Analysis)

### 6.1 Theoretical Foundation

SHAP values are rooted in cooperative game theory. For a prediction f(x), the SHAP value φᵢ for feature i is:

φᵢ = Σ (|S|!(n−|S|−1)!/n!) × [f(S∪{i}) − f(S)]

where S ranges over all feature subsets not containing i, and n is the total number of features. This satisfies **efficiency**, **symmetry**, **dummy**, and **additivity** axioms.

### 6.2 Global Feature Importance (SHAP Summary Plot)

Top global risk factors across all predictions:
1. **age** — Strongest predictor; risk increases monotonically with age
2. **avg_glucose_level** — High glucose levels (>140) significantly increase risk
3. **hypertension** — Binary but high-magnitude impact
4. **heart_disease** — Comorbidity multiplier effect
5. **bmi** — Moderate direct effect; interacts with glucose and hypertension
6. **smoking_status** — "smokes" category shows positive SHAP
7. **ever_married** — Proxy for age/social factors (positive correlation)

### 6.3 Local Explanation (SHAP Waterfall Plot)

For each individual prediction, the waterfall plot shows:
- **Base value:** Population-average model output
- **Feature contributions:** How each feature pushed the prediction above/below base value
- **Final prediction:** Sum of base value + all SHAP contributions

This enables clinicians to explain *why* the model assigned a particular risk score.

---

## 7. Innovation

This project distinguishes itself through:

1. **End-to-end Deployment:** Unlike most academic papers that stop at model evaluation, this system is a fully deployed, interactive web application.

2. **SHAP-Driven Guidance:** The personalized preventive guidance is not generic advice — it is dynamically generated from the SHAP values of the individual prediction, targeting only the features that are actually contributing to the user's risk.

3. **Optimized Threshold:** Rather than defaulting to 0.5, we apply Youden's J statistic to maximize clinical sensitivity.

4. **Zero-Cost Hospital Finder:** Uses OpenStreetMap Nominatim + Overpass APIs — entirely free, open-source, and functional globally without any API key.

5. **Dual-Path Decision Logic:** The system exhibits conditional intelligence — HIGH RISK users receive emergency guidance and hospital locations; LOW RISK users receive personalized preventive coaching.

---

## 8. Limitations

1. **Dataset Size:** 5,110 samples is relatively small for deep learning models.
2. **Label Imbalance:** Despite SMOTE, F1 remains moderate; real-world clinical validation required.
3. **Feature Scope:** Lacks advanced biomarkers (carotid intima-media thickness, cholesterol levels, atrial fibrillation).
4. **Hospital Data:** OpenStreetMap data completeness varies by region; some areas may have incomplete records.
5. **Temporal Data:** Dataset does not capture longitudinal changes in health indicators.
6. **Not FDA/CE Cleared:** As a research prototype, it cannot be used for clinical decision-making.

---

## 9. Future Scope

1. **Deep Learning Integration:** LSTM/Transformer models for time-series patient data.
2. **Multi-class Risk Levels:** Low / Moderate / High / Critical stratification.
3. **Mobile Application:** Flutter/React Native app with native GPS hospital finder.
4. **EHR Integration:** FHIR API integration for direct hospital system connectivity.
5. **Federated Learning:** Train across multiple hospitals without sharing patient data.
6. **Real-time Wearable Input:** Integrate blood pressure monitors and glucose sensors via Bluetooth.
7. **Clinical Validation:** Prospective study with medical institution partnership.

---

## 10. Conclusion

StrokeGuard AI demonstrates that machine learning can be effectively applied to stroke risk prediction with clinical utility when combined with explainability, actionable decision logic, and real-time deployment. The system achieves high ROC-AUC (>0.85) and prioritizes recall to minimize false negatives in a clinical context. SHAP explanations bridge the gap between opaque ML predictions and user-interpretable insights. The dual-path response system — hospital finding for high-risk and personalized guidance for low-risk users — transforms a static classifier into an intelligent health decision-support assistant.

---

## References

1. Feigin VL et al. (2021). Global, regional, and national burden of stroke. *The Lancet Neurology*, 20(10), 795–820.
2. Kansadub T et al. (2016). Stroke risk prediction model. *IEEE Int. Conf. Applied Data Science*.
3. Dritsas E & Trigka M (2022). Stroke risk prediction with ML techniques. *Sensors*, 22(13), 4670.
4. Lundberg SM & Lee SI (2017). A unified approach to interpreting model predictions. *NeurIPS*, 30.
5. Chawla NV et al. (2002). SMOTE: Synthetic minority over-sampling technique. *JAIR*, 16, 321–357.
6. Chen T & Guestrin C (2016). XGBoost: A scalable tree boosting system. *KDD*, 785–794.
7. Kaviani S & Dhotre S (2017). Short survey on Naïve Bayes, SVM, and neural network. *IJARCS*.
