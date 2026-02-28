"""
Step 2 — PySpark Feature Engineering
WINDOWS FIX: Uses .toPandas() to collect results instead of .write.parquet()
This bypasses Spark's FileOutputCommitter which requires hadoop.dll on Windows.
"""
import os
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

def get_spark():
    return (SparkSession.builder.appName("StockAnalytics")
            .config("spark.driver.memory", "2g")
            .config("spark.sql.shuffle.partitions", "4")
            .config("spark.ui.enabled", "false")
            .config("spark.hadoop.io.native.lib.available", "false")
            .getOrCreate())

def build_features(ticker="AAPL"):
    spark = get_spark()
    spark.sparkContext.setLogLevel("ERROR")

    raw_path  = os.path.join(DATA_DIR, f"{ticker}_raw.csv")
    out_path  = os.path.join(DATA_DIR, f"{ticker}_features.parquet")

    sdf = (spark.read.option("header","true").option("inferSchema","true").csv(raw_path))
    sdf = sdf.withColumn("Date", F.to_date(F.col("Date"), "yyyy-MM-dd"))
    sdf = sdf.dropna(subset=["Close","Volume"])

    w_all = Window.orderBy("Date")
    w7    = Window.orderBy("Date").rowsBetween(-6, 0)
    w14   = Window.orderBy("Date").rowsBetween(-13, 0)

    sdf = (sdf
           .withColumn("ma_7",  F.avg("Close").over(w7))
           .withColumn("ma_14", F.avg("Close").over(w14))
           .withColumn("daily_return",
               (F.col("Close") - F.lag("Close",1).over(w_all))
               / F.lag("Close",1).over(w_all) * 100)
           .withColumn("volatility_7", F.stddev("daily_return").over(w7)))
    sdf = sdf.dropna(subset=["ma_14","daily_return","volatility_7"])

    # Collect to pandas → save with pandas (no hadoop.dll needed)
    df = sdf.toPandas()
    df["Date"] = pd.to_datetime(df["Date"])
    df.to_parquet(out_path, index=False)
    print(f"Features saved → {out_path} ({len(df)} rows)")

    spark.stop()
    return out_path

if __name__ == "__main__":
    build_features()
