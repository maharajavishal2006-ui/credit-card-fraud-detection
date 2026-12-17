import os
import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from xgboost import XGBClassifier

from preprocess import load_and_preprocess


def evaluate_model(name, y_true, y_pred, y_scores):
    cm = confusion_matrix(y_true, y_pred)
    return {
        "Model": name,
        "Precision": round(precision_score(y_true, y_pred), 4),
        "Recall": round(recall_score(y_true, y_pred), 4),
        "F1-Score": round(f1_score(y_true, y_pred), 4),
        "PR-AUC": round(average_precision_score(y_true, y_scores), 4),
        "Confusion Matrix (TN, FP, FN, TP)": cm.ravel().tolist(),
    }


def main():
    print("Loading and preprocessing data...")
    X_train, X_test, y_train, y_test = load_and_preprocess()

    # Supervised models with SMOTE strictly inside the training pipeline
    supervised_models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, n_jobs=-1, random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=42,
        ),
    }

    results = []
    best_pr_auc = -1
    best_model = None
    best_model_name = ""

    for name, clf in supervised_models.items():
        print(f"Training {name} with SMOTE...")
        pipe = Pipeline([
            ("smote", SMOTE(sampling_strategy=0.2, random_state=42)),
            ("model", clf),
        ])
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_scores = pipe.predict_proba(X_test)[:, 1]
        metrics = evaluate_model(name, y_test, y_pred, y_scores)
        results.append(metrics)

        if metrics["PR-AUC"] > best_pr_auc:
            best_pr_auc = metrics["PR-AUC"]
            best_model = pipe.named_steps["model"]  # Save fitted classifier for SHAP
            best_model_name = name

    # Unsupervised baseline: Isolation Forest (NO SMOTE)
    print("Training Isolation Forest (unsupervised, no SMOTE)...")
    iso = IsolationForest(
        n_estimators=100,
        contamination=float(y_train.mean()),
        n_jobs=-1,
        random_state=42,
    )
    iso.fit(X_train)
    iso_pred = [1 if p == -1 else 0 for p in iso.predict(X_test)]
    iso_scores = -iso.decision_function(X_test)  # Higher = more anomalous
    results.append(evaluate_model("Isolation Forest", y_test, iso_pred, iso_scores))

    # Print comparison table
    results_df = pd.DataFrame(results).sort_values(by="PR-AUC", ascending=False)
    print("\n=== MODEL COMPARISON (TEST SET) ===")
    print(results_df.to_string(index=False))

    # Save best model & comparison CSV
    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, "models/best_model.joblib")
    results_df.to_csv("models/model_comparison.csv", index=False)
    print(f"\nSaved best model ({best_model_name}, PR-AUC={best_pr_auc}) to models/best_model.joblib")


if __name__ == "__main__":
    main()