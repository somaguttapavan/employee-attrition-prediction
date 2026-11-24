from pathlib import Path
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

DROP_COLUMNS = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]
RISK_ORDER = ["Low", "Medium", "High", "Critical"]

def risk_category(score: float) -> str:
    if score < 25:
        return "Low"
    if score < 50:
        return "Medium"
    if score < 75:
        return "High"
    return "Critical"

def evaluate(model, X_test, y_test):
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    y_binary = (y_test == "Yes").astype(int)
    return {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, pos_label="Yes", zero_division=0),
        "Recall": recall_score(y_test, pred, pos_label="Yes", zero_division=0),
        "F1 Score": f1_score(y_test, pred, pos_label="Yes", zero_division=0),
        "ROC-AUC": roc_auc_score(y_binary, prob),
    }, pred, prob

def main():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    print(f"Shape: {df.shape}")
    print(f"Missing values: {int(df.isna().sum().sum())}")
    print(f"Duplicate rows: {int(df.duplicated().sum())}")

    target = "Attrition"
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found.")

    print("\nTarget distribution:")
    print(df[target].value_counts())
    print("\nTarget percentage:")
    print((df[target].value_counts(normalize=True) * 100).round(2))

    X = df.drop(columns=[target]).copy()
    y = df[target].copy()
    X = X.drop(columns=DROP_COLUMNS, errors="ignore")

    categorical = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numerical = X.select_dtypes(include=[np.number]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numerical),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])

    models = {
        "Logistic Regression": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
        ]),
        "Decision Tree": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1)),
        ]),
        "Gradient Boosting": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", GradientBoostingClassifier(random_state=42)),
        ]),
    }

    results = []
    trained = {}
    predictions = {}
    probabilities = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        metrics, pred, prob = evaluate(model, X_test, y_test)
        results.append({"Model": name, **metrics})
        trained[name] = model
        predictions[name] = pred
        probabilities[name] = prob
        print("  " + " | ".join(f"{k}: {v:.4f}" for k, v in metrics.items()))

    comparison = pd.DataFrame(results).sort_values("F1 Score", ascending=False).reset_index(drop=True)
    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    best_name = comparison.loc[0, "Model"]
    best_model = trained[best_name]
    best_pred = predictions[best_name]
    best_prob = probabilities[best_name]

    print(f"\nBest model by F1 Score: {best_name}")

    cm = confusion_matrix(y_test, best_pred, labels=["No", "Yes"])
    cm_df = pd.DataFrame(cm, index=["Actual No", "Actual Yes"], columns=["Predicted No", "Predicted Yes"])
    cm_df.to_csv(OUTPUT_DIR / "confusion_matrix.csv")

    with open(OUTPUT_DIR / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(classification_report(y_test, best_pred, zero_division=0))

    # Test-set risk table. EmployeeNumber is retained only as an identifier for traceability.
    test_output = X_test.copy()
    if "EmployeeNumber" in df.columns:
        test_output["EmployeeNumber"] = df.loc[X_test.index, "EmployeeNumber"].values
    test_output["Actual_Attrition"] = y_test.values
    test_output["Predicted_Attrition"] = best_pred
    test_output["Attrition_Probability"] = best_prob
    test_output["Risk_Score"] = np.round(best_prob * 100, 2)
    test_output["Risk_Category"] = [risk_category(s) for s in test_output["Risk_Score"]]
    test_output["Priority_Level"] = test_output["Risk_Category"].map({"Critical": 1, "High": 2, "Medium": 3, "Low": 4})
    test_output = test_output.sort_values(["Priority_Level", "Risk_Score"], ascending=[True, False])
    test_output.to_csv(OUTPUT_DIR / "employee_attrition_risk_dashboard.csv", index=False)
    test_output.head(20).to_csv(OUTPUT_DIR / "top_20_highest_risk_employees.csv", index=False)

    risk_dist = test_output["Risk_Category"].value_counts().reindex(RISK_ORDER, fill_value=0)
    risk_dist.rename_axis("Risk_Category").reset_index(name="Employees").to_csv(OUTPUT_DIR / "risk_distribution.csv", index=False)

    # Feature importance / coefficient output
    classifier = best_model.named_steps["classifier"]
    feature_names = best_model.named_steps["preprocessor"].get_feature_names_out()
    if hasattr(classifier, "feature_importances_"):
        fi = pd.DataFrame({"Feature": feature_names, "Importance": classifier.feature_importances_})
        fi = fi.sort_values("Importance", ascending=False)
    elif hasattr(classifier, "coef_"):
        coef = classifier.coef_[0]
        fi = pd.DataFrame({"Feature": feature_names, "Coefficient": coef, "Absolute_Importance": np.abs(coef)})
        fi = fi.sort_values("Absolute_Importance", ascending=False)
    else:
        fi = pd.DataFrame()
    fi.head(50).to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

    # Plots
    plt.figure(figsize=(7, 5))
    df["Attrition"].value_counts().reindex(["No", "Yes"]).plot(kind="bar")
    plt.title("Employee Attrition Distribution")
    plt.xlabel("Attrition")
    plt.ylabel("Employees")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "attrition_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.imshow(cm, interpolation="nearest")
    plt.colorbar()
    plt.xticks([0, 1], ["No", "Yes"])
    plt.yticks([0, 1], ["No", "Yes"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    risk_dist.plot(kind="bar")
    plt.title("Employee Attrition Risk Distribution")
    plt.xlabel("Risk Category")
    plt.ylabel("Employees")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "risk_distribution.png", dpi=150)
    plt.close()

    joblib.dump(best_model, MODEL_DIR / "best_attrition_model.joblib")
    metadata = {
        "best_model": best_name,
        "target": target,
        "drop_columns": DROP_COLUMNS,
        "risk_thresholds": {"Low": "0-24.99", "Medium": "25-49.99", "High": "50-74.99", "Critical": "75-100"},
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nSaved outputs:")
    print(f"- {OUTPUT_DIR / 'model_comparison.csv'}")
    print(f"- {OUTPUT_DIR / 'employee_attrition_risk_dashboard.csv'}")
    print(f"- {MODEL_DIR / 'best_attrition_model.joblib'}")

if __name__ == "__main__":
    main()
