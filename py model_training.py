{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 5,
   "id": "2771ab30-0566-43e2-9a43-592c9646381b",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Best Parameters: {'class_weight': 'balanced_subsample', 'max_depth': 5, 'min_samples_split': 5, 'n_estimators': 50}\n",
      "\n",
      "--- Classification Report ---\n",
      "              precision    recall  f1-score   support\n",
      "\n",
      "    Negative       0.98      1.00      0.99        44\n",
      "    Positive       1.00      0.94      0.97        16\n",
      "\n",
      "    accuracy                           0.98        60\n",
      "   macro avg       0.99      0.97      0.98        60\n",
      "weighted avg       0.98      0.98      0.98        60\n",
      "\n",
      "ROC-AUC Score: 0.9787\n",
      "\n",
      "✅ Model, Scaler, and Feature Names saved successfully!\n"
     ]
    }
   ],
   "source": [
    "import pandas as pd\n",
    "import joblib\n",
    "import os\n",
    "from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold\n",
    "from sklearn.preprocessing import StandardScaler\n",
    "from sklearn.ensemble import RandomForestClassifier\n",
    "from sklearn.metrics import classification_report, roc_auc_score\n",
    "\n",
    "# 1. Load & Preprocess\n",
    "df = pd.read_csv('healthcare_data.xls')\n",
    "df_ml = df.copy()\n",
    "\n",
    "df_ml['Gender'] = df_ml['Gender'].map({'Female': 0, 'Male': 1})\n",
    "df_ml['Diabetes'] = df_ml['Diabetes'].map({'No': 0, 'Yes': 1})\n",
    "df_ml['DiseaseOutcome'] = df_ml['DiseaseOutcome'].map({'Negative': 0, 'Positive': 1})\n",
    "\n",
    "X = df_ml.drop(columns=['DiseaseOutcome'])\n",
    "y = df_ml['DiseaseOutcome']\n",
    "\n",
    "X_train, X_test, y_train, y_test = train_test_split(\n",
    "    X, y, test_size=0.20, random_state=42, stratify=y\n",
    ")\n",
    "\n",
    "scaler = StandardScaler()\n",
    "X_train_scaled = scaler.fit_transform(X_train)\n",
    "X_test_scaled = scaler.transform(X_test)\n",
    "\n",
    "# 2. Hyperparameter Tuning\n",
    "param_grid = {\n",
    "    'n_estimators': [50, 100, 150],\n",
    "    'max_depth': [None, 5, 10],\n",
    "    'min_samples_split': [2, 5],\n",
    "    'class_weight': ['balanced', 'balanced_subsample', None]\n",
    "}\n",
    "\n",
    "cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)\n",
    "\n",
    "grid_search = GridSearchCV(\n",
    "    estimator=RandomForestClassifier(random_state=42),\n",
    "    param_grid=param_grid,\n",
    "    cv=cv,\n",
    "    scoring='f1',\n",
    "    n_jobs=-1\n",
    ")\n",
    "grid_search.fit(X_train_scaled, y_train)\n",
    "\n",
    "print(f\"Best Parameters: {grid_search.best_params_}\")\n",
    "\n",
    "best_rf = grid_search.best_estimator_\n",
    "\n",
    "# 3. Evaluate\n",
    "y_pred = best_rf.predict(X_test_scaled)\n",
    "y_probs = best_rf.predict_proba(X_test_scaled)[:, 1]\n",
    "\n",
    "print(\"\\n--- Classification Report ---\")\n",
    "print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))\n",
    "print(f\"ROC-AUC Score: {roc_auc_score(y_test, y_probs):.4f}\")\n",
    "\n",
    "# 4. Save Artifacts\n",
    "os.makedirs('models', exist_ok=True)\n",
    "joblib.dump(best_rf, 'models/best_rf_model.pkl')\n",
    "joblib.dump(scaler, 'models/scaler.pkl')\n",
    "joblib.dump(list(X.columns), 'models/feature_names.pkl')\n",
    "\n",
    "print(\"\\n✅ Model, Scaler, and Feature Names saved successfully!\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "c108724e-c477-43aa-95ae-76bfece4e7b9",
   "metadata": {},
   "outputs": [],
   "source": []
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3 (ipykernel)",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.13.9"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
