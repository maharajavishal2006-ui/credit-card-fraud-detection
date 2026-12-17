import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

def load_and_preprocess(data_path="data/creditcard.csv", save_scaler=True):
    df = pd.read_csv(data_path)

    X = df.drop("Class", axis=1)
    y = df["Class"]

    # 1. Stratified split FIRST to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # 2. Fit RobustScaler ONLY on training data for Time & Amount
    scaler = RobustScaler()
    cols_to_scale = ["Time", "Amount"]

    X_train = X_train.copy()
    X_test = X_test.copy()

    X_train[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
    X_test[cols_to_scale] = scaler.transform(X_test[cols_to_scale])

    # 3. Save scaler for the Streamlit app later
    if save_scaler:
        os.makedirs("models", exist_ok=True)
        joblib.dump(scaler, "models/scaler.joblib")

    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_preprocess()
    print(f"Train shape: {X_train.shape} | Frauds in train: {y_train.sum()}")
    print(f"Test shape:  {X_test.shape}  | Frauds in test:  {y_test.sum()}")
    print("Scaler saved to models/scaler.joblib")
