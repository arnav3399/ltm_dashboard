"""
run_pipeline.py — Execute all steps in order.
Run this once before launching the Streamlit dashboard.

Usage:
    python run_pipeline.py [--ticker AAPL]
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

# ── Windows: auto-download winutils BEFORE any PySpark import ────────────────
from setup_winutils import setup_hadoop_windows
if not setup_hadoop_windows():
    print("ERROR: winutils setup failed. Check internet connection.")
    sys.exit(1)

from src.data_ingestion import download_stock_data
from src.spark_features import build_features
from src.sql_analytics import run_sql_analytics
from src.ml_model import train_and_predict


def main(ticker: str = "AAPL"):
    print("=" * 60)
    print(f"  Stock Analytics Pipeline  —  {ticker}")
    print("=" * 60)

    print("\n[1/4] Downloading stock data...")
    download_stock_data(ticker)

    print("\n[2/4] Building features with PySpark...")
    build_features(ticker)

    print("\n[3/4] Running Spark SQL analytics...")
    run_sql_analytics(ticker)

    print("\n[4/4] Training ML model...")
    metrics = train_and_predict(ticker)

    print("\n" + "=" * 60)
    print("Pipeline complete!")
    print(f"  RMSE : ${metrics['rmse']:.2f}")
    print(f"  MAE  : ${metrics['mae']:.2f}")
    print(f"  R²   : {metrics['r2']:.4f}")
    print("=" * 60)
    print("\nNow run:  streamlit run dashboard.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", default="AAPL")
    args = parser.parse_args()
    main(args.ticker)
