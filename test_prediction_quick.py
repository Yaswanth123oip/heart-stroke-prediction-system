from app.predictor import load_artifacts, predict
load_artifacts()

r1 = predict({'age':30,'avg_glucose_level':85,'bmi':22,'gender':'Female','ever_married':'No','work_type':'Private','Residence_type':'Urban','smoking_status':'never smoked','hypertension':0,'heart_disease':0})
print(f'Low risk case:      {r1["probability"]*100:.1f}% -> {r1["label"]}')

r2 = predict({'age':75,'avg_glucose_level':220,'bmi':34,'gender':'Male','ever_married':'Yes','work_type':'Self-employed','Residence_type':'Urban','smoking_status':'smokes','hypertension':1,'heart_disease':1})
print(f'High risk case:     {r2["probability"]*100:.1f}% -> {r2["label"]}')

r3 = predict({'age':55,'avg_glucose_level':130,'bmi':28,'gender':'Male','ever_married':'Yes','work_type':'Private','Residence_type':'Urban','smoking_status':'formerly smoked','hypertension':1,'heart_disease':0})
print(f'Moderate risk case: {r3["probability"]*100:.1f}% -> {r3["label"]}')

print(f'Threshold used: {r1["threshold"]:.4f}')
print('SHAP values length:', len(r1['shap_values']), '== feature names:', len(r1['feature_names']))
print('All OK!')
