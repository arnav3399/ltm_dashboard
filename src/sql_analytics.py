"""
Step 3 — Spark SQL Analytics (10 Queries)
Demonstrates: GROUP BY, Window Functions (RANK/DENSE_RANK/NTILE/LAG/FIRST_VALUE/LAST_VALUE),
CTEs, subqueries, date functions (DATE_TRUNC/YEAR/MONTH/QUARTER/DAYOFWEEK), drawdown, RSI, Bollinger Bands.
"""
import os
import pandas as pd
from pyspark.sql import SparkSession

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

def get_spark():
    return (SparkSession.builder.appName("LTIMStockSQL")
            .config("spark.driver.memory", "2g")
            .config("spark.sql.shuffle.partitions", "4")
            .config("spark.ui.enabled", "false")
            .config("spark.hadoop.io.native.lib.available", "false")
            .getOrCreate())

def run_sql_analytics(ticker="LTIM_NS"):
    spark = get_spark()
    spark.sparkContext.setLogLevel("ERROR")

    feat_path = os.path.join(DATA_DIR, f"{ticker}_features.parquet")
    df_pd = pd.read_parquet(feat_path)
    sdf = spark.createDataFrame(df_pd)
    sdf.createOrReplaceTempView("stocks")

    def collect(q):
        return spark.sql(q).toPandas()

    paths = {}

    # Q1 — Monthly activity summary
    df1 = collect("""
        SELECT YEAR(Date) AS year, MONTH(Date) AS month,
               ROUND(AVG(daily_return), 4)  AS avg_monthly_return,
               ROUND(MAX(daily_return), 4)  AS best_day_return,
               ROUND(MIN(daily_return), 4)  AS worst_day_return,
               ROUND(SUM(Volume)/1e6, 2)    AS total_volume_M,
               COUNT(*)                      AS trading_days
        FROM stocks GROUP BY YEAR(Date), MONTH(Date) ORDER BY year, month
    """)
    p1 = os.path.join(DATA_DIR, "sql_monthly_avg.parquet")
    df1.to_parquet(p1, index=False); paths["monthly_avg"] = p1

    # Q2 — Ranked months with RANK/DENSE_RANK/NTILE
    df2 = collect("""
        WITH monthly AS (
            SELECT YEAR(Date) AS year, MONTH(Date) AS month,
                   ROUND(AVG(daily_return), 4) AS avg_return,
                   ROUND(SUM(CASE WHEN daily_return > 0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) AS win_rate_pct
            FROM stocks GROUP BY YEAR(Date), MONTH(Date)
        )
        SELECT year, month, avg_return, win_rate_pct,
               RANK()       OVER (ORDER BY avg_return DESC) AS return_rank,
               DENSE_RANK() OVER (ORDER BY avg_return DESC) AS dense_rank,
               NTILE(4)     OVER (ORDER BY avg_return DESC) AS quartile
        FROM monthly ORDER BY return_rank
    """)
    p2 = os.path.join(DATA_DIR, "sql_ranked_months.parquet")
    df2.to_parquet(p2, index=False); paths["ranked_months"] = p2

    # Q3 — High-volatility weeks
    df3 = collect("""
        SELECT DATE_TRUNC('week', Date) AS week_start,
               ROUND(AVG(volatility_7), 4) AS avg_volatility,
               ROUND(MAX(volatility_7), 4) AS max_volatility,
               ROUND(AVG(Close), 2)         AS avg_close,
               ROUND(MAX(Close) - MIN(Close), 2) AS price_range,
               ROUND(SUM(Volume)/1e6, 2)    AS total_volume_M
        FROM stocks GROUP BY DATE_TRUNC('week', Date)
        ORDER BY avg_volatility DESC LIMIT 20
    """)
    p3 = os.path.join(DATA_DIR, "sql_high_volatility.parquet")
    df3.to_parquet(p3, index=False); paths["high_volatility"] = p3

    # Q4 — Yearly summary with FIRST_VALUE / LAST_VALUE / PARTITION BY year
    df4 = collect("""
        WITH yearly AS (
            SELECT YEAR(Date) AS year,
                   FIRST_VALUE(Close) OVER (PARTITION BY YEAR(Date) ORDER BY Date) AS open_price,
                   LAST_VALUE(Close)  OVER (PARTITION BY YEAR(Date) ORDER BY Date
                       ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)   AS close_price,
                   MAX(High)  OVER (PARTITION BY YEAR(Date)) AS year_high,
                   MIN(Low)   OVER (PARTITION BY YEAR(Date)) AS year_low,
                   SUM(Volume) OVER (PARTITION BY YEAR(Date)) AS total_volume,
                   AVG(volatility_7) OVER (PARTITION BY YEAR(Date)) AS avg_volatility,
                   COUNT(*) OVER (PARTITION BY YEAR(Date)) AS trading_days
            FROM stocks
        )
        SELECT DISTINCT year,
               ROUND(open_price, 2)  AS open_price,
               ROUND(close_price, 2) AS close_price,
               ROUND((close_price - open_price)/open_price*100, 2) AS annual_return_pct,
               ROUND(year_high, 2) AS year_high, ROUND(year_low, 2) AS year_low,
               ROUND(year_high - year_low, 2) AS annual_range,
               ROUND(total_volume/1e7, 2) AS total_volume_Cr,
               ROUND(avg_volatility, 4) AS avg_volatility, trading_days
        FROM yearly ORDER BY year
    """)
    p4 = os.path.join(DATA_DIR, "sql_yearly_summary.parquet")
    df4.to_parquet(p4, index=False); paths["yearly_summary"] = p4

    # Q5 — Running cumulative return + rolling 52W high/low/avg
    df5 = collect("""
        SELECT Date, Close,
               ROUND(daily_return, 4) AS daily_return,
               ROUND(SUM(daily_return) OVER (ORDER BY Date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 4)
                   AS cumulative_return_pct,
               ROUND(AVG(Close) OVER (ORDER BY Date ROWS BETWEEN 251 PRECEDING AND CURRENT ROW), 2) AS rolling_52w_avg,
               ROUND(MAX(Close) OVER (ORDER BY Date ROWS BETWEEN 251 PRECEDING AND CURRENT ROW), 2) AS rolling_52w_high,
               ROUND(MIN(Close) OVER (ORDER BY Date ROWS BETWEEN 251 PRECEDING AND CURRENT ROW), 2) AS rolling_52w_low
        FROM stocks ORDER BY Date
    """)
    p5 = os.path.join(DATA_DIR, "sql_cumulative_return.parquet")
    df5.to_parquet(p5, index=False); paths["cumulative_return"] = p5

    # Q6 — Drawdown analysis
    df6 = collect("""
        WITH running_max AS (
            SELECT Date, Close,
                   MAX(Close) OVER (ORDER BY Date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS peak_price
            FROM stocks
        )
        SELECT Date, Close,
               ROUND(peak_price, 2) AS peak_price,
               ROUND((Close - peak_price)/peak_price*100, 4) AS drawdown_pct,
               ROUND(peak_price - Close, 2) AS drawdown_abs
        FROM running_max ORDER BY Date
    """)
    p6 = os.path.join(DATA_DIR, "sql_drawdown.parquet")
    df6.to_parquet(p6, index=False); paths["drawdown"] = p6

    # Q7 — Day-of-week seasonality
    df7 = collect("""
        SELECT DAYOFWEEK(Date) AS day_num,
               CASE DAYOFWEEK(Date)
                   WHEN 2 THEN 'Monday' WHEN 3 THEN 'Tuesday'
                   WHEN 4 THEN 'Wednesday' WHEN 5 THEN 'Thursday'
                   WHEN 6 THEN 'Friday' ELSE 'Other' END AS day_name,
               COUNT(*) AS trading_sessions,
               ROUND(AVG(daily_return), 4)  AS avg_return,
               ROUND(STDDEV(daily_return), 4) AS std_return,
               ROUND(SUM(CASE WHEN daily_return > 0 THEN 1 ELSE 0 END)*100.0/COUNT(*), 1) AS win_rate_pct,
               ROUND(AVG(Volume)/1e6, 2)    AS avg_volume_M,
               ROUND(AVG(high_low_range), 2) AS avg_price_range
        FROM stocks WHERE DAYOFWEEK(Date) BETWEEN 2 AND 6
        GROUP BY DAYOFWEEK(Date), day_name ORDER BY day_num
    """)
    p7 = os.path.join(DATA_DIR, "sql_dow_seasonality.parquet")
    df7.to_parquet(p7, index=False); paths["dow_seasonality"] = p7

    # Q8 — Volume bucket analysis (subquery + CASE WHEN + rolling window)
    df8 = collect("""
        WITH vol_stats AS (SELECT AVG(Volume) AS mean_vol, STDDEV(Volume) AS std_vol FROM stocks)
        SELECT Date, Close, Volume,
               ROUND(daily_return, 4) AS daily_return,
               ROUND(Volume/(SELECT mean_vol FROM vol_stats), 2) AS volume_ratio,
               CASE
                   WHEN Volume > (SELECT mean_vol + 2*std_vol FROM vol_stats) THEN 'Extreme'
                   WHEN Volume > (SELECT mean_vol + std_vol FROM vol_stats)   THEN 'High'
                   WHEN Volume < (SELECT mean_vol - std_vol FROM vol_stats)   THEN 'Low'
                   ELSE 'Normal'
               END AS volume_bucket,
               ROUND(AVG(Volume) OVER (ORDER BY Date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW)/1e6, 2)
                   AS rolling_20d_avg_vol_M
        FROM stocks ORDER BY Date
    """)
    p8 = os.path.join(DATA_DIR, "sql_volume_analysis.parquet")
    df8.to_parquet(p8, index=False); paths["volume_analysis"] = p8

    # Q9 — Quarterly performance
    df9 = collect("""
        WITH quarterly AS (
            SELECT YEAR(Date) AS year, QUARTER(Date) AS quarter,
                   FIRST_VALUE(Close) OVER (PARTITION BY YEAR(Date),QUARTER(Date) ORDER BY Date) AS q_open,
                   LAST_VALUE(Close)  OVER (PARTITION BY YEAR(Date),QUARTER(Date) ORDER BY Date
                       ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)                  AS q_close,
                   MAX(High)  OVER (PARTITION BY YEAR(Date),QUARTER(Date)) AS q_high,
                   MIN(Low)   OVER (PARTITION BY YEAR(Date),QUARTER(Date)) AS q_low,
                   ROUND(AVG(daily_return) OVER (PARTITION BY YEAR(Date),QUARTER(Date)),4) AS avg_daily_ret,
                   ROUND(AVG(volatility_7) OVER (PARTITION BY YEAR(Date),QUARTER(Date)),4) AS avg_vol,
                   SUM(Volume) OVER (PARTITION BY YEAR(Date),QUARTER(Date)) AS q_volume
            FROM stocks
        )
        SELECT DISTINCT year, quarter,
               CONCAT('Q', quarter, ' ', year) AS label,
               ROUND(q_open,2) AS q_open, ROUND(q_close,2) AS q_close,
               ROUND((q_close-q_open)/q_open*100,2) AS q_return_pct,
               ROUND(q_high,2) AS q_high, ROUND(q_low,2) AS q_low,
               avg_daily_ret, avg_vol,
               ROUND(q_volume/1e7,2) AS q_volume_Cr,
               RANK() OVER (ORDER BY (q_close-q_open)/q_open DESC) AS performance_rank
        FROM quarterly ORDER BY year, quarter
    """)
    p9 = os.path.join(DATA_DIR, "sql_quarterly.parquet")
    df9.to_parquet(p9, index=False); paths["quarterly"] = p9

    # Q10 — RSI (14-day) + Bollinger Bands (20-day, 2 std)
    df10 = collect("""
        WITH gains_losses AS (
            SELECT Date, Close, daily_return,
                   CASE WHEN daily_return > 0 THEN daily_return ELSE 0 END AS gain,
                   CASE WHEN daily_return < 0 THEN ABS(daily_return) ELSE 0 END AS loss
            FROM stocks
        )
        SELECT Date, Close,
               ROUND(daily_return, 4) AS daily_return,
               ROUND(AVG(gain) OVER (ORDER BY Date ROWS BETWEEN 13 PRECEDING AND CURRENT ROW), 4) AS avg_gain_14d,
               ROUND(AVG(loss) OVER (ORDER BY Date ROWS BETWEEN 13 PRECEDING AND CURRENT ROW), 4) AS avg_loss_14d,
               ROUND(CASE
                   WHEN AVG(loss) OVER (ORDER BY Date ROWS BETWEEN 13 PRECEDING AND CURRENT ROW) = 0 THEN 100
                   ELSE 100 - 100/(1 +
                       AVG(gain) OVER (ORDER BY Date ROWS BETWEEN 13 PRECEDING AND CURRENT ROW) /
                       AVG(loss) OVER (ORDER BY Date ROWS BETWEEN 13 PRECEDING AND CURRENT ROW))
               END, 2) AS rsi_14,
               ROUND(AVG(Close)    OVER (ORDER BY Date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW), 2) AS sma_20,
               ROUND(STDDEV(Close) OVER (ORDER BY Date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW), 2) AS std_20,
               ROUND(AVG(Close) OVER (ORDER BY Date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW)
                     + 2*STDDEV(Close) OVER (ORDER BY Date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW), 2) AS bb_upper,
               ROUND(AVG(Close) OVER (ORDER BY Date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW)
                     - 2*STDDEV(Close) OVER (ORDER BY Date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW), 2) AS bb_lower
        FROM gains_losses ORDER BY Date
    """)
    p10 = os.path.join(DATA_DIR, "sql_momentum_rsi.parquet")
    df10.to_parquet(p10, index=False); paths["momentum_rsi"] = p10

    spark.stop()
    print(f"✅ All 10 SQL queries complete. Files: {list(paths.keys())}")
    return paths

if __name__ == "__main__":
    run_sql_analytics()
