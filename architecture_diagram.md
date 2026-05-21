# Stroke Risk Predictor Pipeline Architecture

This document outlines the data pipeline, the features extracted from the original dataset, and the machine learning architecture. It is designed to clearly showcase how raw patient data is transformed into a stroke prediction.

## Application Architecture Diagram

The flowchart below visualizes the end-to-end process from raw dataset ingestion, through custom feature engineering, to the final ensemble model prediction.

```mermaid
graph TD
    classDef data fill:#2d3148,stroke:#6c63ff,stroke-width:2px,color:#e0e0e0;
    classDef process fill:#1a1d2e,stroke:#43c6ac,stroke-width:2px,color:#e0e0e0;
    classDef model fill:#1a1d2e,stroke:#f7971e,stroke-width:2px,color:#e0e0e0;
    classDef output fill:#2d3148,stroke:#ff6584,stroke-width:2px,color:#e0e0e0;

    %% Data Input
    RawData[("Healthcare Stroke Dataset (CSV)")]:::data
    
    %% Base Features
    subgraph Base Features from Dataset
        Num[Numerical: age, avg_glucose_level, bmi]:::process
        Cat[Categorical: gender, ever_married, work_type, Residence_type, smoking_status]:::process
        Bin[Binary: hypertension, heart_disease]:::process
    end

    RawData --> Num
    RawData --> Cat
    RawData --> Bin

    %% Feature Engineering Pipeline
    subgraph Data Preprocessing & Engineering
        FE["Custom Feature Engineering
        - age_glucose
        - age_bmi
        - age_hypertension
        - glucose_bmi
        - risk_count"]:::process

        NumTransform["Numerical Imputer & StandardScaler"]:::process
        CatTransform["Categorical Imputer & OrdinalEncoder"]:::process
    end

    Num --> FE
    Bin --> FE
    
    FE --> NumTransform
    Num --> NumTransform
    Cat --> CatTransform
    Bin --> Pass[Passthrough]:::process
    
    NumTransform --> Processed[(Processed Feature Matrix)]:::data
    CatTransform --> Processed
    Pass --> Processed
    
    Processed --> SMOTE["SMOTE (Oversampling Minority Class)"]:::process
    SMOTE --> TrainSet[(Balanced Training Data)]:::data

    %% Models
    subgraph Model Ensemble Architecture
        RF[Random Forest Classifier]:::model
        HGB[HistGradientBoosting Classifier]:::model
        XGB[XGBoost Classifier]:::model
        LGBM[LightGBM Classifier]:::model
        Meta[Voting Classifier / Stacking Ensemble]:::model
    end

    TrainSet --> RF
    TrainSet --> HGB
    TrainSet --> XGB
    TrainSet --> LGBM
    
    RF --> Meta
    HGB --> Meta
    XGB --> Meta
    LGBM --> Meta

    Meta --> Pred(("Stroke Risk Probability (0-100%)")):::output
```

---

## Details: Features Extracted from Dataset

The pipeline requires **10 distinct base features** extracted from the dataset or user input, which are categorized to undergo specific preprocessing.

### 1. Numerical Features
These features represent continuous clinical indicators.
*   **`age`**: Patient age in years.
*   **`avg_glucose_level`**: Average blood glucose level after a meal.
*   **`bmi`**: Body Mass Index (weight in kg / height in m²).

### 2. Binary / Boolean Features
These feature represent the presence (1) or absence (0) of severe clinical conditions.
*   **`hypertension`**: Does the patient have hypertension? 
*   **`heart_disease`**: Does the patient have any heart diseases?

### 3. Categorical (Demographic) Features
These features describe lifestyle, work, and personal history characteristics.
*   **`gender`**: Male, Female.
*   **`ever_married`**: Yes, No.
*   **`work_type`**: Private, Self-employed, Govt_job, children, Never_worked.
*   **`Residence_type`**: Urban, Rural.
*   **`smoking_status`**: formerly smoked, never smoked, smokes, Unknown.

---

## The Feature Engineering Pipeline

To enhance the model's ability to detect high-risk patterns, the system uses a custom `StrokeFeatureEngineer` pipeline step that mathematically combines the raw inputs into **5 new clinical interaction features**:

1.  **`age_glucose`** = `age` × `avg_glucose_level` *(Addresses how glucose impact worsens with age)*.
2.  **`age_bmi`** = `age` × `bmi` *(Addresses how weight complications multiply with age)*.
3.  **`age_hypertension`** = `age` × `hypertension` *(Flags an extremely high clinical risk vector)*.
4.  **`glucose_bmi`** = `avg_glucose_level` × `bmi` *(Represents deep metabolic syndrome risks)*.
5.  **`risk_count`** = `hypertension` + `heart_disease` *(A cumulative sum of existing critical conditions)*.

These engineered features, combined with the original dataset metrics, form the robust numerical array the machine learning algorithm uses to render a final Stroke Risk Probability.
