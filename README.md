# Credit Card Fraud Detection & Explainability

An end-to-end machine learning system that detects fraudulent credit card transactions on a highly imbalanced dataset (0.17% fraud), compares four supervised and unsupervised algorithms, and explains every flagged transaction in real time using SHAP.

**Live Demo:** [Credit Card Fraud Detection App](https://maharajavishal2006-ui-credit-card-fraud-detection-app-tseu6i.streamlit.app)

---

## Model Comparison (Unseen Test Set: 56,962 Transactions)

| Model | Precision | Recall | F1-Score | PR-AUC | Confusion Matrix (TN, FP, FN, TP) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (SMOTE)** | **0.8660** | 0.8571 | **0.8615** | **0.8798** | `[56851, 13, 14, 84]` |
| XGBoost (SMOTE) | 0.5120 | 0.8673 | 0.6439 | 0.8527 | `[56783, 81, 13, 85]` |
| Logistic Regression (SMOTE) | 0.2047 | **0.8878** | 0.3327 | 0.7432 | `[56526, 338, 11, 87]` |
| Isolation Forest (Unsupervised) | 0.3084 | 0.3367 | 0.3220 | 0.2180 | `[56790, 74, 65, 33]` |

**Key Takeaway:** Random Forest achieved the highest **PR-AUC (0.8798)** and **F1-Score (0.8615)**, catching **84 of 98** frauds with only **13 false alarms** out of 56,864 legitimate transactions.

---

## Preventing Data Leakage & Handling Imbalance
* **Stratified Split First:** Data is split 80/20 with `stratify=y` *before* any scaling or resampling to preserve the 0.17% fraud ratio.
* **Leakage-Free Scaling:** `RobustScaler` is fit strictly on `X_train` for `Time` and `Amount` (handling extreme outliers) and applied to `X_test`.
* **SMOTE Inside Pipeline:** Synthetic oversampling (`sampling_strategy=0.2`) is applied exclusively inside `imblearn.pipeline.Pipeline` during training so zero synthetic samples leak into evaluation.
* **Imbalance-Aware Metrics:** Evaluated on **PR-AUC**, **Precision**, **Recall**, and **F1-Score** instead of Accuracy.

---

## Visuals & SHAP Explainability

### Confusion Matrix & Global Feature Importance
<p align="center">
  <img src="assets/confusion_matrix.png" width="45%" />
  <img src="assets/shap_summary.png" width="50%" />
</p>

### Local Explanation: Why a Transaction Was Flagged
<p align="center">
  <img src="assets/shap_waterfall_fraud.png" width="75%" />
</p>

---

## Run Locally
    git clone https://github.com/<your-username>/credit-card-fraud-detection.git
    cd credit-card-fraud-detection
    python3 -m venv venv && source venv/bin/activate
    pip install -r requirements.txt
    streamlit run app.py
