"""
Step 4 — Machine Learning
Trains a RandomForestRegressor to predict next-day closing price.
Features: Close, ma_7, ma_14, daily_return, volatility_7, Volume
Target: next-day Close (shifted by -1)
Outputs model metrics and prediction saved to Parquet.
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error
from sklearn.preprocessing import StandardScaler
import pickle

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


FEATURE_COLS = ["Close", "ma_7", "ma_14", "daily_return", "volatility_7", "Volume"]
TARGET_COL   = "next_close"


def train_and_predict(ticker: str = "AAPL") -> dict:
    """
    Trains RF model, saves model + metrics, returns dict with results.
    """
    feat_path = os.path.join(DATA_DIR, f"{ticker}_features.parquet")
    df = pd.read_parquet(feat_path)

    # ── Target: next day's close ──────────────────────────────────────────────
    df[TARGET_COL] = df["Close"].shift(-1)
    df = df.dropna(subset=FEATURE_COLS + [TARGET_COL])

    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values
    dates = df["Date"].values

    # ── Chronological train/test split (80/20, no shuffle) ───────────────────
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    dates_test       = dates[split:]

    # ── Scale features ────────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # ── Train ─────────────────────────────────────────────────────────────────
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train_s, y_train)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    y_pred = model.predict(X_test_s)
    rmse   = float(root_mean_squared_error(y_test, y_pred))
    mae    = float(np.mean(np.abs(y_test - y_pred)))
    r2     = float(model.score(X_test_s, y_test))

    print(f"RMSE: ${rmse:.2f} | MAE: ${mae:.2f} | R²: {r2:.4f}")

    # ── Save predictions Parquet ──────────────────────────────────────────────
    pred_df = pd.DataFrame({
        "Date":      pd.to_datetime(dates_test),
        "actual":    y_test,
        "predicted": y_pred,
    })
    pred_path = os.path.join(DATA_DIR, "ml_predictions.parquet")
    pred_df.to_parquet(pred_path, index=False)

    # ── Feature importance ────────────────────────────────────────────────────
    importance = dict(zip(FEATURE_COLS, model.feature_importances_.tolist()))

    # ── Save model & scaler ───────────────────────────────────────────────────
    with open(os.path.join(MODEL_DIR, "model.pkl"), "wb") as f:
        pickle.dump({"model": model, "scaler": scaler}, f)

    # ── Save metrics JSON ─────────────────────────────────────────────────────
    metrics = {
        "rmse": rmse,
        "mae":  mae,
        "r2":   r2,
        "train_size": int(split),
        "test_size":  int(len(X_test)),
        "feature_importance": importance,
    }
    metrics_path = os.path.join(DATA_DIR, "ml_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Model saved. Predictions → {pred_path}")
    return metrics


if __name__ == "__main__":
    train_and_predict()
