"""
Step 1 — Data Ingestion
Downloads historical stock data via yfinance and saves to CSV.
CSV is used (not Parquet) to avoid PySpark's TIMESTAMP(NANOS) incompatibility.
"""

import yfinance as yf
import pandas as pd
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def download_stock_data(ticker: str = "AAPL", period: str = "5y") -> str:
    """Download stock data and save to CSV. Returns the file path."""
    os.makedirs(DATA_DIR, exist_ok=True)
    output_path = os.path.join(DATA_DIR, f"{ticker}_raw.csv")

    print(f"Downloading {ticker} data ({period})...")
    df = yf.download(ticker, period=period, auto_adjust=True, progress=False)

    # Flatten MultiIndex columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]

    df.reset_index(inplace=True)
    df.columns = [str(c).strip() for c in df.columns]

    # Convert Date to plain string — prevents TIMESTAMP(NANOS) issue in PySpark
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")

    # Cast numerics to float64
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col in df.columns:
            df[col] = df[col].astype(float)

    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} rows → {output_path}")
    return output_path


if __name__ == "__main__":
    download_stock_data()
