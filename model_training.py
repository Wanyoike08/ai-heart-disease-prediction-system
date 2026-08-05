import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

df = pd.read_csv('healthcare_data.xls')

df['Gender'] = df['Gender'].map({'Female': 0, 'Male': 1})
df['Diabetes'] = df['Diabetes'].map({'No': 0, 'Yes': 1})
df['DiseaseOutcome'] = df['DiseaseOutcome'].map({'Negative': 0, 'Positive': 1})

X = df.drop(columns=['DiseaseOutcome'])
y = df['DiseaseOutcome']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestClassifier(
    n_estimators=50,
    max_depth=5,
    min_samples_split=5,
    class_weight='balanced_subsample',
    random_state=42
)
model.fit(X_train_scaled, y_train)

print(classification_report(y_test, model.predict(X_test_scaled),
      target_names=['Negative', 'Positive']))
print(f"ROC-AUC: {roc_auc_score(y_test, model.predict_proba(X_test_scaled)[:, 1]):.4f}")

os.makedirs('models', exist_ok=True)
joblib.dump(model, 'models/best_rf_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
print("DONE! Now run: py -m streamlit run app.py")