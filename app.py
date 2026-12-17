import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

st.set_page_config(page_title="Credit Card Fraud Detector", layout="wide")

FEATURE_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
TOP_V_FEATURES = ["V14", "V17", "V10", "V12", "V16", "V4"]


@st.cache_resource
def load_artifacts():
    model = joblib.load("models/best_model.joblib")
    scaler = joblib.load("models/scaler.joblib")
    explainer = shap.TreeExplainer(model)
    return model, scaler, explainer


@st.cache_data
def load_samples():
    return pd.read_csv("models/sample_transactions.csv")


@st.cache_data
def load_benchmarks():
    return pd.read_csv("models/model_comparison.csv")


model, scaler, explainer = load_artifacts()
samples_df = load_samples()

st.title("Credit Card Fraud Detection & Explainability")
st.caption("SMOTE-trained Random Forest (PR-AUC: 0.8798) with real-time SHAP explanations")

tab_predict, tab_bench = st.tabs(["Live Fraud Predictor", "Model Benchmarks & Visuals"])

with tab_predict:
    col_in, col_out = st.columns([1, 1.4], gap="large")

    with col_in:
        st.subheader("1. Transaction Input")
        preset_options = {
            "Real Test Fraud #1": samples_df[samples_df["Class"] == 1].iloc[0],
            "Real Test Fraud #2": samples_df[samples_df["Class"] == 1].iloc[1],
            "Real Test Legit #1": samples_df[samples_df["Class"] == 0].iloc[0],
            "Real Test Legit #2": samples_df[samples_df["Class"] == 0].iloc[1],
            "Custom (Neutral Baseline)": pd.Series({c: 0.0 for c in FEATURE_COLS}),
        }

        preset_name = st.selectbox("Load a sample transaction (or customize below):", list(preset_options.keys()))
        base_row = preset_options[preset_name].copy()

        # Editable controls for Amount, Time, and the top 6 SHAP drivers
        amount = st.number_input(
            "Amount ($)",
            min_value=0.0,
            max_value=30000.0,
            value=float(np.clip(base_row["Amount"], 0.0, 30000.0)),
            step=10.0,
            key=f"{preset_name}_Amount",
        )
        time_sec = st.number_input(
            "Time (seconds since first transaction)",
            min_value=0.0,
            max_value=200000.0,
            value=float(np.clip(base_row["Time"], 0.0, 200000.0)),
            step=100.0,
            key=f"{preset_name}_Time",
        )

        st.markdown("**Top Influential PCA Features (adjust to test sensitivity):**")
        v_inputs = {}
        for feat in TOP_V_FEATURES:
            default_val = float(np.clip(base_row[feat], -30.0, 30.0))
            v_inputs[feat] = st.slider(
                feat,
                min_value=-30.0,
                max_value=30.0,
                value=default_val,
                step=0.1,
                key=f"{preset_name}_{feat}",
            )

        threshold = st.slider("Alert Threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)

    # Assemble full 30-feature row in exact training column order
    tx_dict = {c: float(base_row.get(c, 0.0)) for c in FEATURE_COLS}
    tx_dict["Amount"] = amount
    tx_dict["Time"] = time_sec
    for feat, val in v_inputs.items():
        tx_dict[feat] = val

    tx_df = pd.DataFrame([tx_dict])[FEATURE_COLS]
    tx_scaled = tx_df.copy()
    tx_scaled[["Time", "Amount"]] = scaler.transform(tx_scaled[["Time", "Amount"]])

    # Predict & explain
    fraud_prob = float(model.predict_proba(tx_scaled)[0, 1])
    is_fraud = fraud_prob >= threshold

    single_exp = explainer(tx_scaled)
    fraud_exp = single_exp[0, :, 1] if single_exp.values.ndim == 3 else single_exp[0]

    with col_out:
        st.subheader("2. Fraud Risk Assessment")
        m1, m2 = st.columns(2)
        m1.metric("Fraud Probability", f"{fraud_prob:.2%}")
        if fraud_prob >= threshold:
            risk_label = "HIGH RISK — FLAGGED"
            m2.metric("Decision", risk_label)
            st.error(f"Transaction flagged as **FRAUD** (score {fraud_prob:.2%} ≥ threshold {threshold:.0%}).")
        elif fraud_prob >= threshold * 0.5:
            m2.metric("Decision", "MEDIUM RISK — REVIEW")
            st.warning(f"Elevated risk ({fraud_prob:.2%}). Recommend manual verification.")
        else:
            m2.metric("Decision", "LOW RISK — APPROVED")
            st.success(f"Transaction appears **LEGITIMATE** (fraud risk {fraud_prob:.2%}).")

        st.subheader("3. Why This Decision Was Made (SHAP)")
        top_idx = np.argsort(np.abs(fraud_exp.values))[::-1][:5]
        reasons = []
        for i in top_idx:
            feat_name = FEATURE_COLS[i]
            impact = float(fraud_exp.values[i])
            direction = "↑ Increased risk" if impact > 0 else "↓ Decreased risk"
            reasons.append({
                "Feature": feat_name,
                "Scaled Value": round(float(tx_scaled.iloc[0, i]), 3),
                "SHAP Impact": round(impact, 4),
                "Effect": direction,
            })
        st.dataframe(pd.DataFrame(reasons), use_container_width=True, hide_index=True)

        fig = plt.figure(figsize=(8, 4.5))
        shap.plots.waterfall(fraud_exp, max_display=8, show=False)
        plt.tight_layout()
        st.pyplot(plt.gcf(), clear_figure=True)
        plt.close(fig)

with tab_bench:
    st.subheader("4-Model Evaluation on Unseen Test Set (56,962 Transactions)")
    st.dataframe(load_benchmarks(), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.image("assets/confusion_matrix.png", caption="Winning Model Confusion Matrix")
    with c2:
        st.image("assets/shap_summary.png", caption="Global Feature Importance (SHAP)")