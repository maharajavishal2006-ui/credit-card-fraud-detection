import os
import joblib
import matplotlib
matplotlib.use("Agg")  # Saves plots cleanly without freezing Terminal
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import shap
from sklearn.metrics import confusion_matrix

from preprocess import load_and_preprocess


def main():
    os.makedirs("assets", exist_ok=True)

    print("Loading model and test set...")
    model = joblib.load("models/best_model.joblib")
    _, X_test, _, y_test = load_and_preprocess(save_scaler=False)

    # 1. Save Confusion Matrix plot
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Legit (0)", "Fraud (1)"],
        yticklabels=["Legit (0)", "Fraud (1)"],
    )
    plt.title("Best Model Confusion Matrix (Test Set)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("assets/confusion_matrix.png", dpi=150)
    plt.close()
    print("Saved assets/confusion_matrix.png")

    # 2. Sample test rows (all frauds + 150 legit) so SHAP runs fast on Random Forest
    fraud_idx = y_test[y_test == 1].index
    legit_idx = y_test[y_test == 0].sample(n=150, random_state=42).index
    X_sample = X_test.loc[fraud_idx.union(legit_idx)]

    print(f"Computing SHAP values for {len(X_sample)} sample transactions...")
    explainer = shap.TreeExplainer(model)
    explanation = explainer(X_sample)

    # Random Forest outputs 3D SHAP values (samples, features, classes); select Fraud class (1)
    fraud_exp = explanation[:, :, 1] if explanation.values.ndim == 3 else explanation

    # 3. Global SHAP summary (beeswarm) plot
    plt.figure(figsize=(8, 6))
    shap.plots.beeswarm(fraud_exp, max_display=10, show=False)
    plt.title("Top 10 Features Driving Fraud Risk (SHAP)")
    plt.tight_layout()
    plt.savefig("assets/shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved assets/shap_summary.png")

    # 4. Local explanation for ONE true-positive flagged fraud transaction
    probs = model.predict_proba(X_test)[:, 1]
    flagged_frauds = X_test[(y_test == 1) & (y_pred == 1)]
    sample_tx = flagged_frauds.iloc[[0]]
    tx_prob = model.predict_proba(sample_tx)[0, 1]

    single_exp = explainer(sample_tx)
    single_fraud_exp = single_exp[0, :, 1] if single_exp.values.ndim == 3 else single_exp[0]

    plt.figure(figsize=(8, 5))
    shap.plots.waterfall(single_fraud_exp, max_display=10, show=False)
    plt.title(f"Why This Transaction Was Flagged (Fraud Risk: {tx_prob:.2%})")
    plt.tight_layout()
    plt.savefig("assets/shap_waterfall_fraud.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved assets/shap_waterfall_fraud.png")

    # Print top 5 reasons in Terminal
    top_idx = np.argsort(np.abs(single_fraud_exp.values))[::-1][:5]
    print(f"\n=== EXPLANATION FOR FLAGGED TRANSACTION (Risk: {tx_prob:.2%}) ===")
    for i in top_idx:
        feat = sample_tx.columns[i]
        val = sample_tx.iloc[0, i]
        impact = single_fraud_exp.values[i]
        direction = "increased" if impact > 0 else "decreased"
        print(f"  {feat:<7} (value = {val:>7.2f}) -> {direction} fraud risk by {abs(impact):.4f}")


if __name__ == "__main__":
    main()