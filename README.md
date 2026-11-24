# Employee Attrition Risk Scoring & Prioritisation

A complete Python machine-learning project for predicting employee attrition, converting predicted probability into a 0-100 risk score, prioritising employees, and producing dashboard-ready outputs.

## Dataset
IBM HR Analytics Employee Attrition dataset (`WA_Fn-UseC_-HR-Employee-Attrition.csv`). The included dataset contains 1,470 rows and 35 columns, with `Attrition` as the target.

## Pipeline
1. Load and validate data
2. Data quality checks
3. Statistical/target analysis
4. Remove identifier/constant columns
5. Train/test split with stratification
6. Numerical scaling + categorical one-hot encoding
7. Compare Logistic Regression, Decision Tree and Random Forest
8. Evaluate Accuracy, Precision, Recall, F1 and ROC-AUC
9. Select the best model by F1 score
10. Generate attrition probability
11. Convert probability to Risk Score (0-100)
12. Categorise risk: Low, Medium, High, Critical
13. Prioritise employees
14. Export dashboard-ready CSV and model artifacts
15. Optional Streamlit dashboard

## Run in Jupyter
Open `employee_attrition_risk_pipeline.ipynb` and run all cells.

## Run as Python script
```bash
pip install -r requirements.txt
python src/train_pipeline.py
```

## Run dashboard
```bash
streamlit run app.py
```

The dashboard reads `outputs/employee_attrition_risk_dashboard.csv` and the saved model from `models/best_attrition_model.joblib`.

## Risk thresholds
- 0-24.99: Low
- 25-49.99: Medium
- 50-74.99: High
- 75-100: Critical

These thresholds are project-defined prioritisation bands, not clinical or legal thresholds. They should be validated with HR/business stakeholders before operational use.

## Important modelling note
The dataset is imbalanced (`Attrition=Yes` is the minority class), so accuracy alone is not sufficient. The project therefore reports recall, F1 and ROC-AUC and uses F1 as the default model-selection criterion.
