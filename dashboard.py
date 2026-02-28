"""
dashboard.py — LTM Stock Analytics Dashboard
Features: PySpark, Spark SQL, Gradient Boosting, 30-Day Future Prediction
"""

import os, sys, json
import streamlit as st

st.set_page_config(
    page_title="LTM Stock Analytics",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

import pandas as pd
import numpy as np

try:
    import plotly.graph_objects as go
except ImportError:
    st.error("Plotly missing. Run: pip install plotly")
    st.stop()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
TICKER   = "LTIM.NS"
DISPLAY  = "LTM"
CURRENCY = "₹"

PLOTLY_THEME = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="'Fira Code', monospace", color="#a8b2c8", size=11),
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@300;400;500;600&family=Syne:wght@400;600;700;800&display=swap');

:root {
  --bg: #060a12; --bg2: #0c1220; --bg3: #111827;
  --border: #1a2540; --accent: #7c6af7; --accent2: #3de8b0;
  --warn: #f59e0b; --bull: #22c55e; --bear: #ef4444;
  --text: #e0e7f0; --muted: #4b5a72; --subtle: #1e2d48;
}

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"],
.main, .block-container {
  background-color: var(--bg) !important;
  color: var(--text) !important;
  font-family: 'Syne', sans-serif !important;
}
[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stDecoration"] {
  background: transparent !important;
}
section[data-testid="stSidebar"] { background-color: var(--bg2) !important; }
h1,h2,h3 { font-family: 'Syne', sans-serif !important; color: var(--text) !important; }

.hero-banner {
  background: linear-gradient(135deg, #0c1628 0%, #0e1a30 50%, #0a1525 100%);
  border: 1px solid var(--border);
  border-left: 4px solid var(--accent);
  border-radius: 14px;
  padding: 30px 36px;
  margin-bottom: 28px;
  position: relative;
  overflow: hidden;
}
.hero-banner::before {
  content: '';
  position: absolute;
  top: -50px; right: -50px;
  width: 250px; height: 250px;
  background: radial-gradient(circle, rgba(124,106,247,0.1) 0%, transparent 70%);
  border-radius: 50%;
}
.hero-badge {
  display: inline-block;
  background: rgba(124,106,247,0.12);
  border: 1px solid rgba(124,106,247,0.35);
  color: var(--accent);
  font-family: 'Fira Code', monospace;
  font-size: 10px;
  padding: 4px 14px;
  border-radius: 20px;
  letter-spacing: 0.1em;
  margin-bottom: 12px;
}
.hero-title {
  font-family: 'Syne', sans-serif;
  font-size: 38px;
  font-weight: 800;
  color: var(--text);
  letter-spacing: -0.03em;
  margin: 0 0 6px 0;
}
.hero-subtitle {
  font-family: 'Fira Code', monospace;
  font-size: 10px;
  color: var(--muted);
  letter-spacing: 0.15em;
  text-transform: uppercase;
  margin: 0;
}

.kpi-card {
  background: var(--bg3);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 18px 20px;
  position: relative;
  overflow: hidden;
  height: 100%;
}
.kpi-card::before {
  content: ''; position: absolute;
  top: 0; left: 0; right: 0; height: 2px;
}
.kpi-accent::before { background: linear-gradient(90deg, var(--accent), transparent); }
.kpi-green::before  { background: linear-gradient(90deg, var(--accent2), transparent); }
.kpi-warn::before   { background: linear-gradient(90deg, var(--warn), transparent); }
.kpi-bull::before   { background: linear-gradient(90deg, var(--bull), transparent); }
.kpi-bear::before   { background: linear-gradient(90deg, var(--bear), transparent); }
.kpi-blue::before   { background: linear-gradient(90deg, #3b82f6, transparent); }

.kpi-label {
  font-family: 'Fira Code', monospace;
  font-size: 9px; letter-spacing: 0.2em;
  text-transform: uppercase; color: var(--muted); margin-bottom: 10px;
}
.kpi-value {
  font-family: 'Fira Code', monospace;
  font-size: 22px; font-weight: 600; line-height: 1; margin-bottom: 6px;
}
.kpi-sub { font-family: 'Fira Code', monospace; font-size: 10px; color: var(--muted); }

.section-header {
  display: flex; align-items: center; gap: 12px;
  margin: 26px 0 16px 0;
}
.section-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--accent); }
.section-label {
  font-family: 'Fira Code', monospace; font-size: 10px;
  letter-spacing: 0.2em; text-transform: uppercase; color: var(--muted);
}
.section-line { flex: 1; height: 1px; background: var(--subtle); }

.pred-panel {
  background: linear-gradient(135deg, #0e1628, #0c1a2e);
  border: 1px solid rgba(124,106,247,0.25);
  border-radius: 12px;
  padding: 26px 28px;
  margin: 16px 0;
}
.pred-title {
  font-family: 'Syne', sans-serif; font-size: 17px; font-weight: 700;
  color: var(--text); margin-bottom: 20px;
}
.pred-days { display: flex; gap: 8px; flex-wrap: wrap; }
.pred-day-card {
  flex: 1; min-width: 90px;
  background: rgba(124,106,247,0.07);
  border: 1px solid rgba(124,106,247,0.18);
  border-radius: 8px; padding: 12px 8px; text-align: center;
}
.pred-day-label {
  font-family: 'Fira Code', monospace; font-size: 9px;
  color: var(--muted); letter-spacing: 0.08em;
  text-transform: uppercase; margin-bottom: 6px;
}
.pred-day-val {
  font-family: 'Fira Code', monospace; font-size: 13px;
  font-weight: 600; color: var(--accent2);
}
.pred-day-chg { font-family: 'Fira Code', monospace; font-size: 9px; margin-top: 4px; }

.metrics-box {
  background: var(--bg3); border: 1px solid var(--border);
  border-radius: 10px; padding: 22px; height: 100%;
}

.stButton>button {
  background: linear-gradient(135deg, var(--accent), #5b4fd6) !important;
  color: white !important;
  font-family: 'Fira Code', monospace !important;
  font-weight: 500 !important;
  border: none !important; border-radius: 8px !important;
  font-size: 14px !important; padding: 12px 24px !important;
}
.stButton>button:hover {
  background: linear-gradient(135deg, #8b7cf8, var(--accent)) !important;
}

.stTabs [data-baseweb="tab"] {
  color: var(--muted) !important;
  font-family: 'Fira Code', monospace !important; font-size: 11px !important;
}
.stTabs [aria-selected="true"] { color: var(--accent) !important; }
[data-testid="stDataFrame"] { border: 1px solid var(--border) !important; border-radius: 8px; }

.info-box {
  background: var(--bg3); border: 1px solid var(--border);
  border-left: 3px solid var(--warn); border-radius: 8px;
  padding: 18px 22px; margin-bottom: 20px;
  font-family: 'Fira Code', monospace; font-size: 13px; color: #94a3b8;
}

.footer {
  margin-top: 50px; border-top: 1px solid var(--border); padding-top: 20px;
  font-family: 'Fira Code', monospace; font-size: 10px;
  color: var(--muted); text-align: center; letter-spacing: 0.08em;
}

/* Manager-friendly analysis cards */
.analysis-card {
  background: linear-gradient(135deg, #0e1628 0%, #101c30 100%);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 22px 26px;
  margin: 12px 0 20px 0;
}
.analysis-title {
  font-family: 'Syne', sans-serif;
  font-size: 13px; font-weight: 700;
  color: var(--text); margin-bottom: 14px;
  display: flex; align-items: center; gap: 8px;
}
.analysis-body {
  font-family: 'Syne', sans-serif;
  font-size: 14px; color: #94a3b8; line-height: 1.75;
}
.analysis-body strong { color: var(--text); }

.signal-pill {
  display: inline-block;
  font-family: 'Fira Code', monospace;
  font-size: 11px; font-weight: 600;
  padding: 3px 12px; border-radius: 20px;
  margin: 2px 4px 2px 0;
  letter-spacing: 0.05em;
}
.pill-bull { background: rgba(34,197,94,0.15); color: #22c55e; border: 1px solid rgba(34,197,94,0.3); }
.pill-bear { background: rgba(239,68,68,0.15); color: #ef4444; border: 1px solid rgba(239,68,68,0.3); }
.pill-neutral { background: rgba(245,158,11,0.15); color: #f59e0b; border: 1px solid rgba(245,158,11,0.3); }
.pill-info { background: rgba(124,106,247,0.15); color: #7c6af7; border: 1px solid rgba(124,106,247,0.3); }

.exec-summary {
  background: linear-gradient(135deg, #0c1628, #0e1a2e);
  border: 1px solid rgba(124,106,247,0.3);
  border-top: 3px solid var(--accent);
  border-radius: 12px;
  padding: 28px 32px;
  margin-bottom: 30px;
}
.exec-summary-title {
  font-family: 'Syne', sans-serif;
  font-size: 11px; font-weight: 700;
  letter-spacing: 0.18em; text-transform: uppercase;
  color: var(--accent); margin-bottom: 16px;
}
.exec-summary-body {
  font-family: 'Syne', sans-serif;
  font-size: 15px; line-height: 1.8; color: #b0bdd0;
}
.exec-summary-body strong { color: var(--text); }

.insight-row {
  display: flex; gap: 14px; margin-top: 16px; flex-wrap: wrap;
}
.insight-chip {
  display: flex; align-items: center; gap: 8px;
  background: var(--bg3); border: 1px solid var(--border);
  border-radius: 8px; padding: 10px 16px;
  font-family: 'Fira Code', monospace; font-size: 11px; color: #94a3b8;
}
.insight-chip-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
</style>
""", unsafe_allow_html=True)


def section(label):
    st.markdown(f"""
    <div class="section-header">
      <div class="section-dot"></div>
      <div class="section-label">{label}</div>
      <div class="section-line"></div>
    </div>""", unsafe_allow_html=True)


def data_ready():
    fname = TICKER.replace(".", "_")
    required = [
        f"{fname}_features.parquet", "ml_predictions.parquet",
        "ml_metrics.json", "sql_monthly_avg.parquet",
        "sql_ranked_months.parquet", "sql_high_volatility.parquet",
        "future_predictions.parquet",
        "sql_yearly_summary.parquet", "sql_cumulative_return.parquet",
        "sql_drawdown.parquet", "sql_dow_seasonality.parquet",
        "sql_volume_analysis.parquet", "sql_quarterly.parquet",
        "sql_momentum_rsi.parquet"
    ]
    return all(os.path.exists(os.path.join(DATA_DIR, f)) for f in required)


def run_pipeline():
    os.makedirs(DATA_DIR, exist_ok=True)
    bar    = st.progress(0, text="Pipeline starting…")
    status = st.empty()
    fname  = TICKER.replace(".", "_")

    # Step 1
    status.info("**Step 1/4** — Downloading LTM (LTIM.NS) data via yfinance…")
    try:
        import yfinance as yf
        raw = yf.download(TICKER, period="5y", auto_adjust=True, progress=False)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = [c[0] for c in raw.columns]
        raw.reset_index(inplace=True)
        raw.columns = [str(c).strip() for c in raw.columns]
        raw["Date"] = pd.to_datetime(raw["Date"]).dt.strftime("%Y-%m-%d")
        for col in ["Open","High","Low","Close","Volume"]:
            if col in raw.columns:
                raw[col] = raw[col].astype(float)
        raw_path = os.path.join(DATA_DIR, f"{fname}_raw.csv")
        raw.to_csv(raw_path, index=False)
        bar.progress(25, text="✅ Data downloaded")
    except Exception as e:
        st.error(f"Step 1 failed: {e}")
        return False

    # Step 2: PySpark
    status.info("**Step 2/4** — Building features with PySpark…")
    try:
        from pyspark.sql import SparkSession
        from pyspark.sql import functions as F
        from pyspark.sql.window import Window

        spark = (SparkSession.builder
                 .appName("LTIMDash")
                 .config("spark.driver.memory", "2g")
                 .config("spark.sql.shuffle.partitions", "4")
                 .config("spark.ui.enabled", "false")
                 .config("spark.hadoop.io.native.lib.available", "false")
                 .getOrCreate())
        spark.sparkContext.setLogLevel("ERROR")

        sdf = (spark.read.option("header","true").option("inferSchema","true").csv(raw_path))
        sdf = sdf.withColumn("Date", F.to_date(F.col("Date"), "yyyy-MM-dd"))
        sdf = sdf.dropna(subset=["Close","Volume"])

        w_all = Window.orderBy("Date")
        w7  = Window.orderBy("Date").rowsBetween(-6, 0)
        w14 = Window.orderBy("Date").rowsBetween(-13, 0)
        w30 = Window.orderBy("Date").rowsBetween(-29, 0)

        sdf = (sdf
               .withColumn("ma_7",  F.avg("Close").over(w7))
               .withColumn("ma_14", F.avg("Close").over(w14))
               .withColumn("ma_30", F.avg("Close").over(w30))
               .withColumn("daily_return",
                   (F.col("Close") - F.lag("Close",1).over(w_all))
                   / F.lag("Close",1).over(w_all) * 100)
               .withColumn("volatility_7", F.stddev("daily_return").over(w7))
               .withColumn("high_low_range", F.col("High") - F.col("Low")))
        sdf = sdf.dropna(subset=["ma_14","daily_return","volatility_7"])

        feat_df = sdf.toPandas()
        feat_df["Date"] = pd.to_datetime(feat_df["Date"])
        feat_path = os.path.join(DATA_DIR, f"{fname}_features.parquet")
        feat_df.to_parquet(feat_path, index=False)
        bar.progress(50, text="✅ Features built")

        # Step 3: SQL — 10 rich queries
        status.info("**Step 3/4** — Running Spark SQL analytics (10 queries)…")
        sdf.createOrReplaceTempView("stocks")

        def collect(q):
            return spark.sql(q).toPandas()

        # ── Q1: Monthly avg return & trading activity ──────────────────────
        collect("""
            SELECT YEAR(Date) AS year, MONTH(Date) AS month,
                   ROUND(AVG(daily_return), 4)  AS avg_monthly_return,
                   ROUND(MAX(daily_return), 4)  AS best_day_return,
                   ROUND(MIN(daily_return), 4)  AS worst_day_return,
                   ROUND(SUM(Volume)/1e6, 2)    AS total_volume_M,
                   COUNT(*)                      AS trading_days
            FROM stocks
            GROUP BY YEAR(Date), MONTH(Date)
            ORDER BY year, month
        """).to_parquet(os.path.join(DATA_DIR,"sql_monthly_avg.parquet"), index=False)

        # ── Q2: Best/worst months ranked with RANK() window function ──────
        collect("""
            WITH monthly AS (
                SELECT YEAR(Date) AS year, MONTH(Date) AS month,
                       ROUND(AVG(daily_return), 4) AS avg_return,
                       ROUND(SUM(CASE WHEN daily_return > 0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) AS win_rate_pct
                FROM stocks
                GROUP BY YEAR(Date), MONTH(Date)
            )
            SELECT year, month, avg_return, win_rate_pct,
                   RANK()       OVER (ORDER BY avg_return DESC) AS return_rank,
                   DENSE_RANK() OVER (ORDER BY avg_return DESC) AS dense_rank,
                   NTILE(4)     OVER (ORDER BY avg_return DESC) AS quartile
            FROM monthly
            ORDER BY return_rank
        """).to_parquet(os.path.join(DATA_DIR,"sql_ranked_months.parquet"), index=False)

        # ── Q3: High-volatility weeks ──────────────────────────────────────
        collect("""
            SELECT DATE_TRUNC('week', Date) AS week_start,
                   ROUND(AVG(volatility_7), 4) AS avg_volatility,
                   ROUND(MAX(volatility_7), 4) AS max_volatility,
                   ROUND(AVG(Close), 2)         AS avg_close,
                   ROUND(MAX(Close) - MIN(Close), 2) AS price_range,
                   ROUND(SUM(Volume)/1e6, 2)    AS total_volume_M
            FROM stocks
            GROUP BY DATE_TRUNC('week', Date)
            ORDER BY avg_volatility DESC
            LIMIT 20
        """).to_parquet(os.path.join(DATA_DIR,"sql_high_volatility.parquet"), index=False)

        # ── Q4: Yearly performance summary ────────────────────────────────
        collect("""
            WITH yearly AS (
                SELECT YEAR(Date) AS year,
                       FIRST_VALUE(Close) OVER (PARTITION BY YEAR(Date) ORDER BY Date)       AS open_price,
                       LAST_VALUE(Close)  OVER (PARTITION BY YEAR(Date) ORDER BY Date
                           ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)          AS close_price,
                       MAX(High)  OVER (PARTITION BY YEAR(Date))  AS year_high,
                       MIN(Low)   OVER (PARTITION BY YEAR(Date))  AS year_low,
                       SUM(Volume) OVER (PARTITION BY YEAR(Date)) AS total_volume,
                       AVG(volatility_7) OVER (PARTITION BY YEAR(Date)) AS avg_volatility,
                       COUNT(*) OVER (PARTITION BY YEAR(Date))    AS trading_days
                FROM stocks
            )
            SELECT DISTINCT year,
                   ROUND(open_price, 2)   AS open_price,
                   ROUND(close_price, 2)  AS close_price,
                   ROUND((close_price - open_price) / open_price * 100, 2) AS annual_return_pct,
                   ROUND(year_high, 2)    AS year_high,
                   ROUND(year_low, 2)     AS year_low,
                   ROUND(year_high - year_low, 2) AS annual_range,
                   ROUND(total_volume / 1e7, 2)   AS total_volume_Cr,
                   ROUND(avg_volatility, 4)        AS avg_volatility,
                   trading_days
            FROM yearly
            ORDER BY year
        """).to_parquet(os.path.join(DATA_DIR,"sql_yearly_summary.parquet"), index=False)

        # ── Q5: Running cumulative return (compounded) ────────────────────
        collect("""
            SELECT Date,
                   Close,
                   ROUND(daily_return, 4) AS daily_return,
                   ROUND(SUM(daily_return) OVER (ORDER BY Date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 4)
                       AS cumulative_return_pct,
                   ROUND(AVG(Close) OVER (ORDER BY Date ROWS BETWEEN 251 PRECEDING AND CURRENT ROW), 2)
                       AS rolling_52w_avg,
                   ROUND(MAX(Close) OVER (ORDER BY Date ROWS BETWEEN 251 PRECEDING AND CURRENT ROW), 2)
                       AS rolling_52w_high,
                   ROUND(MIN(Close)  OVER (ORDER BY Date ROWS BETWEEN 251 PRECEDING AND CURRENT ROW), 2)
                       AS rolling_52w_low
            FROM stocks
            ORDER BY Date
        """).to_parquet(os.path.join(DATA_DIR,"sql_cumulative_return.parquet"), index=False)

        # ── Q6: Drawdown analysis — peak-to-trough drops ──────────────────
        collect("""
            WITH running_max AS (
                SELECT Date, Close,
                       MAX(Close) OVER (ORDER BY Date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS peak_price
                FROM stocks
            )
            SELECT Date, Close,
                   ROUND(peak_price, 2) AS peak_price,
                   ROUND((Close - peak_price) / peak_price * 100, 4) AS drawdown_pct,
                   ROUND(peak_price - Close, 2) AS drawdown_abs
            FROM running_max
            ORDER BY Date
        """).to_parquet(os.path.join(DATA_DIR,"sql_drawdown.parquet"), index=False)

        # ── Q7: Day-of-week seasonality ────────────────────────────────────
        collect("""
            SELECT DAYOFWEEK(Date) AS day_num,
                   CASE DAYOFWEEK(Date)
                       WHEN 2 THEN 'Monday'   WHEN 3 THEN 'Tuesday'
                       WHEN 4 THEN 'Wednesday' WHEN 5 THEN 'Thursday'
                       WHEN 6 THEN 'Friday'
                   ELSE 'Other' END AS day_name,
                   COUNT(*) AS trading_sessions,
                   ROUND(AVG(daily_return), 4)  AS avg_return,
                   ROUND(STDDEV(daily_return), 4) AS std_return,
                   ROUND(SUM(CASE WHEN daily_return > 0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) AS win_rate_pct,
                   ROUND(AVG(Volume)/1e6, 2)    AS avg_volume_M,
                   ROUND(AVG(high_low_range), 2) AS avg_price_range
            FROM stocks
            WHERE DAYOFWEEK(Date) BETWEEN 2 AND 6
            GROUP BY DAYOFWEEK(Date), day_name
            ORDER BY day_num
        """).to_parquet(os.path.join(DATA_DIR,"sql_dow_seasonality.parquet"), index=False)

        # ── Q8: Volume analysis — high vs low volume days ─────────────────
        collect("""
            WITH vol_stats AS (
                SELECT AVG(Volume) AS mean_vol, STDDEV(Volume) AS std_vol FROM stocks
            )
            SELECT Date, Close, Volume,
                   ROUND(daily_return, 4) AS daily_return,
                   ROUND(Volume / (SELECT mean_vol FROM vol_stats), 2) AS volume_ratio,
                   CASE
                       WHEN Volume > (SELECT mean_vol + 2*std_vol FROM vol_stats) THEN 'Extreme'
                       WHEN Volume > (SELECT mean_vol + std_vol FROM vol_stats)   THEN 'High'
                       WHEN Volume < (SELECT mean_vol - std_vol FROM vol_stats)   THEN 'Low'
                       ELSE 'Normal'
                   END AS volume_bucket,
                   ROUND(AVG(Volume) OVER (ORDER BY Date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW)/1e6, 2)
                       AS rolling_20d_avg_vol_M
            FROM stocks
            ORDER BY Date
        """).to_parquet(os.path.join(DATA_DIR,"sql_volume_analysis.parquet"), index=False)

        # ── Q9: Quarter-over-quarter performance ──────────────────────────
        collect("""
            WITH quarterly AS (
                SELECT YEAR(Date) AS year,
                       QUARTER(Date) AS quarter,
                       FIRST_VALUE(Close) OVER (
                           PARTITION BY YEAR(Date), QUARTER(Date) ORDER BY Date) AS q_open,
                       LAST_VALUE(Close)  OVER (
                           PARTITION BY YEAR(Date), QUARTER(Date) ORDER BY Date
                           ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS q_close,
                       MAX(High) OVER (PARTITION BY YEAR(Date), QUARTER(Date)) AS q_high,
                       MIN(Low)  OVER (PARTITION BY YEAR(Date), QUARTER(Date)) AS q_low,
                       ROUND(AVG(daily_return) OVER (PARTITION BY YEAR(Date), QUARTER(Date)), 4) AS avg_daily_ret,
                       ROUND(AVG(volatility_7) OVER (PARTITION BY YEAR(Date), QUARTER(Date)), 4) AS avg_vol,
                       SUM(Volume) OVER (PARTITION BY YEAR(Date), QUARTER(Date)) AS q_volume
                FROM stocks
            )
            SELECT DISTINCT year, quarter,
                   CONCAT('Q', quarter, ' ', year) AS label,
                   ROUND(q_open, 2)   AS q_open,
                   ROUND(q_close, 2)  AS q_close,
                   ROUND((q_close - q_open)/q_open*100, 2) AS q_return_pct,
                   ROUND(q_high, 2)   AS q_high,
                   ROUND(q_low, 2)    AS q_low,
                   avg_daily_ret, avg_vol,
                   ROUND(q_volume/1e7, 2) AS q_volume_Cr,
                   RANK() OVER (ORDER BY (q_close - q_open)/q_open DESC) AS performance_rank
            FROM quarterly
            ORDER BY year, quarter
        """).to_parquet(os.path.join(DATA_DIR,"sql_quarterly.parquet"), index=False)

        # ── Q10: Price momentum & RSI-proxy using window functions ────────
        collect("""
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
                   ROUND(
                       CASE WHEN AVG(loss) OVER (ORDER BY Date ROWS BETWEEN 13 PRECEDING AND CURRENT ROW) = 0
                            THEN 100
                            ELSE 100 - 100/(1 + AVG(gain) OVER (ORDER BY Date ROWS BETWEEN 13 PRECEDING AND CURRENT ROW)
                                             / AVG(loss) OVER (ORDER BY Date ROWS BETWEEN 13 PRECEDING AND CURRENT ROW))
                       END, 2) AS rsi_14,
                   ROUND(AVG(Close) OVER (ORDER BY Date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW), 2) AS sma_20,
                   ROUND(STDDEV(Close) OVER (ORDER BY Date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW), 2) AS std_20,
                   ROUND(AVG(Close) OVER (ORDER BY Date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW)
                         + 2 * STDDEV(Close) OVER (ORDER BY Date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW), 2) AS bb_upper,
                   ROUND(AVG(Close) OVER (ORDER BY Date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW)
                         - 2 * STDDEV(Close) OVER (ORDER BY Date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW), 2) AS bb_lower
            FROM gains_losses
            ORDER BY Date
        """).to_parquet(os.path.join(DATA_DIR,"sql_momentum_rsi.parquet"), index=False)

        spark.stop()
        bar.progress(75, text="✅ SQL analytics done (10 queries)")

    except Exception as e:
        import traceback
        st.error(f"Step 2/3 (PySpark) failed: {e}")
        st.code(traceback.format_exc())
        return False

    # Step 4: ML + Future
    status.info("**Step 4/4** — Training Gradient Boosting model & generating 30-day forecast…")
    try:
        from sklearn.ensemble import GradientBoostingRegressor
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import mean_squared_error, mean_absolute_error

        FCOLS = ["Close","ma_7","ma_14","ma_30","daily_return","volatility_7","Volume","high_low_range"]
        df_f  = pd.read_parquet(feat_path)
        df_f["next_close"] = df_f["Close"].shift(-1)
        df_f = df_f.dropna(subset=FCOLS+["next_close"])

        X, y  = df_f[FCOLS].values, df_f["next_close"].values
        dates = df_f["Date"].values
        sp    = int(len(X)*0.8)
        Xtr, Xte = X[:sp], X[sp:]
        ytr, yte = y[:sp], y[sp:]

        sc = StandardScaler()
        Xtr_s = sc.fit_transform(Xtr)
        Xte_s = sc.transform(Xte)

        model = GradientBoostingRegressor(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            min_samples_leaf=5, random_state=42
        )
        model.fit(Xtr_s, ytr)
        ypred = model.predict(Xte_s)

        rmse = float(np.sqrt(mean_squared_error(yte, ypred)))
        mae  = float(mean_absolute_error(yte, ypred))
        r2   = float(model.score(Xte_s, yte))

        pd.DataFrame({
            "Date": pd.to_datetime(dates[sp:]),
            "actual": yte, "predicted": ypred,
        }).to_parquet(os.path.join(DATA_DIR,"ml_predictions.parquet"), index=False)

        # Future 30-day iterative prediction
        last_row  = df_f.iloc[-1].copy()
        last_date = pd.to_datetime(df_f["Date"].iloc[-1])
        prices    = list(df_f["Close"].values)
        future_preds = []

        for i in range(30):
            feat_vec = np.array([[
                last_row["Close"], last_row["ma_7"], last_row["ma_14"], last_row["ma_30"],
                last_row["daily_return"], last_row["volatility_7"],
                last_row["Volume"], last_row["high_low_range"]
            ]])
            pred_price = float(model.predict(sc.transform(feat_vec))[0])
            next_date  = last_date + pd.tseries.offsets.BDay(1)

            prices.append(pred_price)
            daily_ret = (pred_price - float(last_row["Close"])) / float(last_row["Close"]) * 100
            new_ma7  = float(np.mean(prices[-7:]))
            new_ma14 = float(np.mean(prices[-14:]))
            new_ma30 = float(np.mean(prices[-30:]))
            recent_rets = [
                (prices[j]-prices[j-1])/prices[j-1]*100
                for j in range(max(1, len(prices)-7), len(prices))
            ]
            new_vol7 = float(np.std(recent_rets)) if len(recent_rets) > 1 else float(last_row["volatility_7"])

            future_preds.append({
                "Date": next_date.strftime("%Y-%m-%d"),
                "predicted_close": round(pred_price, 2),
                "lower_bound": round(pred_price * (1 - new_vol7*0.02), 2),
                "upper_bound": round(pred_price * (1 + new_vol7*0.02), 2),
                "day": i+1
            })

            last_row = {
                "Close": pred_price, "ma_7": new_ma7, "ma_14": new_ma14, "ma_30": new_ma30,
                "daily_return": daily_ret, "volatility_7": new_vol7,
                "Volume": float(last_row["Volume"]), "high_low_range": float(last_row["high_low_range"])
            }
            last_date = next_date

        pd.DataFrame(future_preds).to_parquet(
            os.path.join(DATA_DIR,"future_predictions.parquet"), index=False)

        with open(os.path.join(DATA_DIR,"ml_metrics.json"),"w") as f:
            json.dump({
                "rmse": rmse, "mae": mae, "r2": r2,
                "train_size": int(sp), "test_size": int(len(Xte)),
                "model": "GradientBoosting",
                "feature_importance": dict(zip(FCOLS, model.feature_importances_.tolist()))
            }, f)

        bar.progress(100, text="✅ Pipeline complete!")
        status.success(f"Done! RMSE={CURRENCY}{rmse:.2f}  MAE={CURRENCY}{mae:.2f}  R²={r2:.4f}")
        return True

    except Exception as e:
        import traceback
        st.error(f"Step 4 (ML) failed: {e}")
        st.code(traceback.format_exc())
        return False


# ─────── HEADER ───────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="hero-banner">
  <div class="hero-badge">NSE: LTIM · 5Y Analysis</div>
  <h1 class="hero-title">{DISPLAY}</h1>
  <p class="hero-subtitle">PySpark · Spark SQL · Gradient Boosting · 30-Day Forecast</p>
</div>
""", unsafe_allow_html=True)

# ─────── GATE ─────────────────────────────────────────────────────────────────
if not data_ready():
    import shutil
    st.markdown("""
    <div class="info-box">
      <div style="font-size:10px;letter-spacing:.15em;text-transform:uppercase;color:#f59e0b;margin-bottom:8px">⚠ No data found</div>
      Click the button below to run the full data pipeline for LTM.<br>
      <em style="font-size:11px;color:#4b5a72">Downloads 5Y NSE data, computes features with PySpark, trains a Gradient Boosting model, generates 30-day forecasts.</em>
    </div>
    """, unsafe_allow_html=True)
    if st.button("🚀  Run Full Pipeline (~2 min)"):
        if os.path.exists(DATA_DIR): shutil.rmtree(DATA_DIR)
        os.makedirs(DATA_DIR, exist_ok=True)
        ok = run_pipeline()
        if ok:
            st.cache_data.clear()
            st.rerun()
    st.stop()


# ─────── LOAD DATA ────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading data…")
def load_all():
    fname   = TICKER.replace(".", "_")
    df      = pd.read_parquet(os.path.join(DATA_DIR, f"{fname}_features.parquet"))
    pred    = pd.read_parquet(os.path.join(DATA_DIR, "ml_predictions.parquet"))
    monthly = pd.read_parquet(os.path.join(DATA_DIR, "sql_monthly_avg.parquet"))
    ranked  = pd.read_parquet(os.path.join(DATA_DIR, "sql_ranked_months.parquet"))
    volat   = pd.read_parquet(os.path.join(DATA_DIR, "sql_high_volatility.parquet"))
    future  = pd.read_parquet(os.path.join(DATA_DIR, "future_predictions.parquet"))
    yearly  = pd.read_parquet(os.path.join(DATA_DIR, "sql_yearly_summary.parquet"))
    cumret  = pd.read_parquet(os.path.join(DATA_DIR, "sql_cumulative_return.parquet"))
    drawdown= pd.read_parquet(os.path.join(DATA_DIR, "sql_drawdown.parquet"))
    dow     = pd.read_parquet(os.path.join(DATA_DIR, "sql_dow_seasonality.parquet"))
    vol_ana = pd.read_parquet(os.path.join(DATA_DIR, "sql_volume_analysis.parquet"))
    quarterly= pd.read_parquet(os.path.join(DATA_DIR, "sql_quarterly.parquet"))
    rsi_df  = pd.read_parquet(os.path.join(DATA_DIR, "sql_momentum_rsi.parquet"))
    with open(os.path.join(DATA_DIR,"ml_metrics.json")) as f:
        metrics = json.load(f)
    df["Date"]       = pd.to_datetime(df["Date"])
    pred["Date"]     = pd.to_datetime(pred["Date"])
    future["Date"]   = pd.to_datetime(future["Date"])
    cumret["Date"]   = pd.to_datetime(cumret["Date"])
    drawdown["Date"] = pd.to_datetime(drawdown["Date"])
    vol_ana["Date"]  = pd.to_datetime(vol_ana["Date"])
    rsi_df["Date"]   = pd.to_datetime(rsi_df["Date"])
    return df, pred, monthly, ranked, volat, metrics, future, yearly, cumret, drawdown, dow, vol_ana, quarterly, rsi_df

df, pred_df, monthly, ranked, volat, metrics, future_df, yearly, cumret, drawdown_df, dow_df, vol_ana, quarterly, rsi_df = load_all()

latest    = df.iloc[-1]
prev      = df.iloc[-2]
price_chg = float(latest["Close"]) - float(prev["Close"])
pct_chg   = price_chg / float(prev["Close"]) * 100
chg_color = "#22c55e" if price_chg >= 0 else "#ef4444"
chg_arrow = "▲" if price_chg >= 0 else "▼"
next_pred = float(future_df["predicted_close"].iloc[0])


# ─────── KPI CARDS ────────────────────────────────────────────────────────────
cc = "kpi-bull" if price_chg >= 0 else "kpi-bear"
c1,c2,c3,c4,c5 = st.columns(5)
c1.markdown(f"""<div class="kpi-card {cc}">
  <div class="kpi-label">Last Close</div>
  <div class="kpi-value" style="color:{chg_color}">{CURRENCY}{float(latest['Close']):,.2f}</div>
  <div class="kpi-sub" style="color:{chg_color}">{chg_arrow} {CURRENCY}{abs(price_chg):.2f} ({pct_chg:+.2f}%)</div>
</div>""", unsafe_allow_html=True)
c2.markdown(f"""<div class="kpi-card kpi-accent">
  <div class="kpi-label">7-Day MA</div>
  <div class="kpi-value" style="color:#7c6af7">{CURRENCY}{float(latest['ma_7']):,.2f}</div>
  <div class="kpi-sub">Short-term trend</div>
</div>""", unsafe_allow_html=True)
c3.markdown(f"""<div class="kpi-card kpi-green">
  <div class="kpi-label">30-Day MA</div>
  <div class="kpi-value" style="color:#3de8b0">{CURRENCY}{float(latest.get('ma_30', latest['ma_14'])):,.2f}</div>
  <div class="kpi-sub">Medium-term trend</div>
</div>""", unsafe_allow_html=True)
c4.markdown(f"""<div class="kpi-card kpi-warn">
  <div class="kpi-label">Model R²</div>
  <div class="kpi-value" style="color:#f59e0b">{metrics['r2']:.4f}</div>
  <div class="kpi-sub">RMSE = {CURRENCY}{metrics['rmse']:.2f}</div>
</div>""", unsafe_allow_html=True)
c5.markdown(f"""<div class="kpi-card kpi-blue">
  <div class="kpi-label">Next-Day Forecast</div>
  <div class="kpi-value" style="color:#3b82f6">{CURRENCY}{next_pred:,.2f}</div>
  <div class="kpi-sub">Gradient Boosting model</div>
</div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────── ANALYSIS HELPERS ─────────────────────────────────────────────────────
def get_trend_signal(price, ma7, ma14, ma30):
    """Return a plain-English trend signal."""
    signals = []
    if price > ma7: signals.append("short")
    if price > ma14: signals.append("medium")
    if price > ma30: signals.append("long")
    n = len(signals)
    if n == 3: return "bullish", "Strong Uptrend — price is above all moving averages"
    if n == 2: return "bullish", "Moderate Uptrend — price above 2 of 3 trend lines"
    if n == 1: return "neutral", "Weak / Mixed — price only above short-term average"
    return "bearish", "Downtrend — price is below all moving averages"

def get_volatility_label(vol):
    if vol < 1.0: return "low", "Low Volatility", "The stock is moving calmly — stable period."
    if vol < 2.0: return "neutral", "Moderate Volatility", "Normal market activity — typical fluctuations."
    if vol < 3.5: return "warn", "Elevated Volatility", "Above-average swings — some caution warranted."
    return "bear", "High Volatility", "Large daily swings — market is uncertain or reacting to news."

def get_momentum_label(ret_1m):
    if ret_1m > 5:   return "bull", f"Strong positive momentum (+{ret_1m:.1f}% last 30 days)"
    if ret_1m > 1:   return "bull", f"Mild positive momentum (+{ret_1m:.1f}% last 30 days)"
    if ret_1m > -1:  return "neutral", f"Flat momentum ({ret_1m:+.1f}% last 30 days)"
    if ret_1m > -5:  return "bear", f"Mild negative momentum ({ret_1m:+.1f}% last 30 days)"
    return "bear", f"Strong negative momentum ({ret_1m:+.1f}% last 30 days)"

# Compute analysis data
_close  = float(latest["Close"])
_ma7    = float(latest["ma_7"])
_ma14   = float(latest["ma_14"])
_ma30   = float(latest.get("ma_30", latest["ma_14"]))
_vol    = float(latest["volatility_7"])
_52w_hi = float(df.tail(252)["High"].max()) if "High" in df.columns else _close * 1.2
_52w_lo = float(df.tail(252)["Low"].min()) if "Low" in df.columns else _close * 0.8
_ret_1m = float(df.tail(21)["daily_return"].mean() * 21) if "daily_return" in df.columns else 0.0
_ret_3m = float(df.tail(63)["Close"].iloc[-1] - df.tail(63)["Close"].iloc[0]) / float(df.tail(63)["Close"].iloc[0]) * 100
_ret_6m = float(df.tail(126)["Close"].iloc[-1] - df.tail(126)["Close"].iloc[0]) / float(df.tail(126)["Close"].iloc[0]) * 100
_ret_1y = float(df.tail(252)["Close"].iloc[-1] - df.tail(252)["Close"].iloc[0]) / float(df.tail(252)["Close"].iloc[0]) * 100
_dist_from_hi = (_52w_hi - _close) / _52w_hi * 100
_dist_from_lo = (_close - _52w_lo) / _52w_lo * 100

trend_type, trend_msg = get_trend_signal(_close, _ma7, _ma14, _ma30)
vol_type, vol_label, vol_desc = get_volatility_label(_vol)
mom_type, mom_msg = get_momentum_label(_ret_1m)

# Forecast outlook
_forecast_1w  = float(future_df["predicted_close"].iloc[4])
_forecast_1m  = float(future_df["predicted_close"].iloc[-1])
_fcast_change = (_forecast_1m - _close) / _close * 100
fcast_word    = "rise" if _fcast_change > 0 else "fall"
fcast_color   = "#22c55e" if _fcast_change > 0 else "#ef4444"

# ─────── EXECUTIVE SUMMARY ────────────────────────────────────────────────────
trend_pill = f'<span class="signal-pill pill-bull">▲ Uptrend</span>' if trend_type == "bullish" else (
             f'<span class="signal-pill pill-bear">▼ Downtrend</span>' if trend_type == "bearish" else
             f'<span class="signal-pill pill-neutral">~ Mixed</span>')
mom_pill   = f'<span class="signal-pill pill-bull">▲ Positive</span>' if mom_type == "bull" else (
             f'<span class="signal-pill pill-bear">▼ Negative</span>' if mom_type == "bear" else
             f'<span class="signal-pill pill-neutral">~ Flat</span>')
vol_pill   = f'<span class="signal-pill pill-neutral">{vol_label}</span>' if vol_type in ("neutral","low") else f'<span class="signal-pill pill-bear">{vol_label}</span>'

fcast_summary = (
    f"Our AI model forecasts the stock could <strong style='color:{fcast_color}'>{fcast_word} by {abs(_fcast_change):.1f}%</strong> "
    f"over the next 30 trading days, reaching approximately <strong style='color:{fcast_color}'>{CURRENCY}{_forecast_1m:,.0f}</strong>. "
    f"The 1-week target is <strong>{CURRENCY}{_forecast_1w:,.0f}</strong>."
)

st.markdown(f"""
<div class="exec-summary">
  <div class="exec-summary-title">📋 Executive Summary — LTM</div>
  <div class="exec-summary-body">
    LTM (NSE: LTIM) is currently trading at <strong>{CURRENCY}{_close:,.2f}</strong>,
    {'up' if price_chg >= 0 else 'down'} <strong style="color:{chg_color}">{abs(pct_chg):.2f}%</strong> from the previous close.
    The stock is <strong>{abs(_dist_from_hi):.1f}%</strong> below its 52-week high of <strong>{CURRENCY}{_52w_hi:,.0f}</strong>
    and <strong>{abs(_dist_from_lo):.1f}%</strong> above its 52-week low of <strong>{CURRENCY}{_52w_lo:,.0f}</strong>.
    Over the past year, the stock has {'gained' if _ret_1y >= 0 else 'lost'} <strong style="color:{'#22c55e' if _ret_1y>=0 else '#ef4444'}">{abs(_ret_1y):.1f}%</strong>.
    {fcast_summary}
  </div>
  <div class="insight-row">
    <div class="insight-chip"><div class="insight-chip-dot" style="background:{'#22c55e' if trend_type=='bullish' else ('#ef4444' if trend_type=='bearish' else '#f59e0b')}"></div>Trend: {trend_msg.split('—')[0].strip()}</div>
    <div class="insight-chip"><div class="insight-chip-dot" style="background:#f59e0b"></div>Volatility: {vol_label}</div>
    <div class="insight-chip"><div class="insight-chip-dot" style="background:{'#22c55e' if mom_type=='bull' else ('#ef4444' if mom_type=='bear' else '#f59e0b')}"></div>30d Return: {_ret_1m:+.1f}%</div>
    <div class="insight-chip"><div class="insight-chip-dot" style="background:#7c6af7"></div>1Y Return: {_ret_1y:+.1f}%</div>
    <div class="insight-chip"><div class="insight-chip-dot" style="background:#3de8b0"></div>6M Return: {_ret_6m:+.1f}%</div>
    <div class="insight-chip"><div class="insight-chip-dot" style="background:#3b82f6"></div>3M Return: {_ret_3m:+.1f}%</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─────── CHART 1: Price ───────────────────────────────────────────────────────
section("Price & Moving Averages — Last 12 Months")
dp = df.tail(252).copy()
chart_mode = st.radio("Chart type", ["Line", "Candlestick"], horizontal=True, label_visibility="collapsed")

fig1 = go.Figure()
if chart_mode == "Candlestick":
    fig1.add_trace(go.Candlestick(
        x=dp["Date"], open=dp["Open"].astype(float), high=dp["High"].astype(float),
        low=dp["Low"].astype(float), close=dp["Close"].astype(float), name="OHLC",
        increasing=dict(line=dict(color="#22c55e"), fillcolor="rgba(34,197,94,0.3)"),
        decreasing=dict(line=dict(color="#ef4444"), fillcolor="rgba(239,68,68,0.3)"),
    ))
else:
    fig1.add_trace(go.Scatter(x=dp["Date"], y=dp["Close"].astype(float), name="Close",
        line=dict(color="#e0e7f0", width=1.5), fill="tozeroy",
        fillcolor="rgba(124,106,247,0.04)"))

fig1.add_trace(go.Scatter(x=dp["Date"], y=dp["ma_7"].astype(float), name="MA 7",
    line=dict(color="#7c6af7", width=2)))
fig1.add_trace(go.Scatter(x=dp["Date"], y=dp["ma_14"].astype(float), name="MA 14",
    line=dict(color="#3de8b0", width=2, dash="dot")))
if "ma_30" in dp.columns:
    fig1.add_trace(go.Scatter(x=dp["Date"], y=dp["ma_30"].astype(float), name="MA 30",
        line=dict(color="#f59e0b", width=1.5, dash="dash")))

fig1.update_layout(**PLOTLY_THEME, height=400, margin=dict(l=0,r=0,t=10,b=0),
    xaxis=dict(showgrid=False, color="#4b5a72", rangeslider=dict(visible=False)),
    yaxis=dict(showgrid=True, gridcolor="#131f35", color="#4b5a72", tickprefix=CURRENCY),
    legend=dict(orientation="h", y=1.06, x=1, xanchor="right", bgcolor="rgba(0,0,0,0)"),
    hovermode="x unified")
st.plotly_chart(fig1, use_container_width=True)

# ─── Plain-English Price Analysis ────────────────────────────────────────────
ma_vs_price = "above" if _close > _ma7 else "below"
ma14_vs     = "above" if _close > _ma14 else "below"
ma30_vs     = "above" if _close > _ma30 else "below"
golden_cross = _ma7 > _ma30
cross_label  = "Golden Cross (bullish signal)" if golden_cross else "Death Cross (bearish signal)"
cross_desc   = ("The short-term 7-day average is above the 30-day average — "
                "this is called a <strong>Golden Cross</strong>, generally considered a positive momentum signal.") if golden_cross else \
               ("The short-term 7-day average has dipped below the 30-day average — "
                "this is called a <strong>Death Cross</strong>, often a sign of weakening momentum.")

st.markdown(f"""
<div class="analysis-card">
  <div class="analysis-title">📊 Price Trend — What Does This Chart Tell Us?</div>
  <div class="analysis-body">
    The stock is currently trading <strong>{ma_vs_price} its 7-day average</strong> (₹{_ma7:,.0f}),
    <strong>{ma14_vs} its 14-day average</strong> (₹{_ma14:,.0f}),
    and <strong>{ma30_vs} its 30-day average</strong> (₹{_ma30:,.0f}).
    When a stock price is above its moving averages, it generally indicates <strong>positive short-term momentum</strong>.
    <br><br>
    📌 <strong>Signal: {cross_label}.</strong> {cross_desc}
    <br><br>
    <strong>What this means for management:</strong> {'The stock appears to be in a constructive trend. Positive momentum across timeframes suggests sustained investor interest.' if trend_type == 'bullish' else 'Caution is warranted — the stock is trading below key trend levels, which may reflect broader IT sector concerns or company-specific headwinds.'}
    Use the <em>Candlestick</em> view to see individual daily price ranges (open, high, low, close).
  </div>
</div>
""", unsafe_allow_html=True)

# ─────── CHART 2 & 3 ─────────────────────────────────────────────────────────
cv, cr = st.columns(2)
with cv:
    section("Rolling 7-Day Volatility")
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=dp["Date"], y=dp["volatility_7"].astype(float),
        fill="tozeroy", line=dict(color="#f59e0b", width=1.5),
        fillcolor="rgba(245,158,11,0.06)"))
    fig2.update_layout(**PLOTLY_THEME, height=260, margin=dict(l=0,r=0,t=10,b=0),
        xaxis=dict(showgrid=False, color="#4b5a72"),
        yaxis=dict(showgrid=True, gridcolor="#131f35", color="#4b5a72", ticksuffix="%"),
        showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)

with cr:
    section("Daily Return Distribution")
    fig3 = go.Figure()
    fig3.add_trace(go.Histogram(x=df["daily_return"].dropna().astype(float),
        nbinsx=60, marker=dict(color="#7c6af7", opacity=0.75)))
    fig3.update_layout(**PLOTLY_THEME, height=260, margin=dict(l=0,r=0,t=10,b=0),
        xaxis=dict(showgrid=False, color="#4b5a72", ticksuffix="%"),
        yaxis=dict(showgrid=True, gridcolor="#131f35", color="#4b5a72"),
        showlegend=False, bargap=0.04)
    st.plotly_chart(fig3, use_container_width=True)

# ─── Volatility & Returns Analysis ───────────────────────────────────────────
_avg_daily_ret = float(df["daily_return"].dropna().mean())
_pos_days = int((df["daily_return"].dropna() > 0).sum())
_neg_days = int((df["daily_return"].dropna() < 0).sum())
_total_days = _pos_days + _neg_days
_win_rate = _pos_days / _total_days * 100 if _total_days > 0 else 50

vol_interpretation = (
    f"At a current 7-day volatility of <strong>{_vol:.2f}%</strong>, the stock is in a <strong>{vol_label}</strong> phase. "
    + vol_desc
)

st.markdown(f"""
<div class="analysis-card">
  <div class="analysis-title">🌊 Risk & Return — Plain Language Breakdown</div>
  <div class="analysis-body">
    <strong>Volatility:</strong> {vol_interpretation}
    <br><br>
    <strong>Daily Returns:</strong> Over the full 5-year period, LTIM had a positive day <strong>{_win_rate:.0f}%</strong> of the time
    ({_pos_days:,} up days vs {_neg_days:,} down days). The average daily return was <strong>{_avg_daily_ret:+.3f}%</strong>.
    The bell-shaped curve on the right shows that most daily moves are small (within ±2%),
    but occasional large spikes occur during earnings or market events.
    <br><br>
    <strong>What this means for management:</strong>
    {'A win rate above 50% and positive average daily return suggest the stock has historically rewarded long-term holders.' if _win_rate >= 50 else 'A win rate below 50% signals more down days than up days — reflecting a challenging period for the stock.'}
    High volatility periods typically coincide with <strong>quarterly earnings, management changes, or macro IT sector events</strong>.
  </div>
</div>
""", unsafe_allow_html=True)

# ─────── ML TEST SET ─────────────────────────────────────────────────────────
section("ML Model — Actual vs Predicted (Test Set)")
fig4 = go.Figure()
fig4.add_trace(go.Scatter(x=pred_df["Date"], y=pred_df["actual"].astype(float),
    name="Actual", line=dict(color="#e0e7f0", width=1.5)))
fig4.add_trace(go.Scatter(x=pred_df["Date"], y=pred_df["predicted"].astype(float),
    name="Predicted", line=dict(color="#3de8b0", width=1.5, dash="dot")))
fig4.update_layout(**PLOTLY_THEME, height=320, margin=dict(l=0,r=0,t=10,b=0),
    xaxis=dict(showgrid=False, color="#4b5a72"),
    yaxis=dict(showgrid=True, gridcolor="#131f35", color="#4b5a72", tickprefix=CURRENCY),
    legend=dict(orientation="h", y=1.08, x=1, xanchor="right", bgcolor="rgba(0,0,0,0)"),
    hovermode="x unified")
st.plotly_chart(fig4, use_container_width=True)

# ─── ML Model Plain-English Explanation ──────────────────────────────────────
r2_pct = metrics['r2'] * 100
r2_desc = (
    f"The model explains <strong>{r2_pct:.1f}%</strong> of the variation in LTIM's stock price — "
    + ("an excellent result, meaning predictions are closely aligned with actual movements." if r2_pct > 85 else
       "a good result for stock price prediction, where markets are inherently noisy." if r2_pct > 70 else
       "a moderate result — useful for directional signals, but exact prices may vary.")
)
mae_desc = f"On average, the model's daily price prediction is off by just <strong>{CURRENCY}{metrics['mae']:.2f}</strong>."

st.markdown(f"""
<div class="analysis-card">
  <div class="analysis-title">🤖 AI Price Model — What Are We Looking At?</div>
  <div class="analysis-body">
    This chart compares what the stock <strong>actually did</strong> (white line) vs what our
    <strong>AI model predicted</strong> (teal dashed line) on the test period (the most recent 20% of data
    that the model never trained on). A close match between the two lines means the model generalises well.
    <br><br>
    {r2_desc} {mae_desc}
    <br><br>
    <strong>What this means for management:</strong>
    The model uses price trends, trading volume, and momentum signals — not news or sentiment —
    to generate forecasts. It should be treated as a <strong>quantitative signal</strong>, not a guarantee.
    Use it alongside business judgment and market news for investment decisions.
  </div>
</div>
""", unsafe_allow_html=True)

# ─────── FUTURE PREDICTION ────────────────────────────────────────────────────
section("30-Day Future Price Prediction")
horizon = st.slider("Forecast horizon (trading days)", min_value=5, max_value=30, value=20, step=5)
fdf = future_df.head(horizon).copy()
hist_60 = df.tail(60).copy()

fig_pred = go.Figure()
# Confidence band
fig_pred.add_trace(go.Scatter(
    x=list(fdf["Date"]) + list(fdf["Date"].iloc[::-1]),
    y=list(fdf["upper_bound"]) + list(fdf["lower_bound"].iloc[::-1]),
    fill="toself", fillcolor="rgba(124,106,247,0.1)",
    line=dict(color="rgba(0,0,0,0)"), name="Confidence Band", hoverinfo="skip"
))
# Historical
fig_pred.add_trace(go.Scatter(x=hist_60["Date"], y=hist_60["Close"].astype(float),
    name="Historical (60d)", line=dict(color="#e0e7f0", width=2)))
# Bridge
fig_pred.add_trace(go.Scatter(
    x=[hist_60["Date"].iloc[-1], fdf["Date"].iloc[0]],
    y=[float(hist_60["Close"].iloc[-1]), float(fdf["predicted_close"].iloc[0])],
    line=dict(color="#7c6af7", width=2, dash="dot"), showlegend=False, hoverinfo="skip"
))
# Forecast
fig_pred.add_trace(go.Scatter(
    x=fdf["Date"], y=fdf["predicted_close"], name="Forecast",
    line=dict(color="#7c6af7", width=2.5), mode="lines+markers",
    marker=dict(size=5, color="#7c6af7"),
    customdata=np.column_stack([fdf["lower_bound"], fdf["upper_bound"]]),
    hovertemplate="<b>%{x}</b><br>Forecast: ₹%{y:,.2f}<br>Low: ₹%{customdata[0]:,.2f}<br>High: ₹%{customdata[1]:,.2f}<extra></extra>"
))

fig_pred.add_vline(x=hist_60["Date"].iloc[-1],
    line=dict(color="#4b5a72", dash="dash", width=1))
fig_pred.add_annotation(
    x=hist_60["Date"].iloc[-1],
    y=float(hist_60["Close"].iloc[-1]) * 1.015,
    text="Today", font=dict(family="Fira Code", size=9, color="#4b5a72"), showarrow=False)

fig_pred.update_layout(**PLOTLY_THEME, height=420, margin=dict(l=0,r=0,t=10,b=0),
    xaxis=dict(showgrid=False, color="#4b5a72"),
    yaxis=dict(showgrid=True, gridcolor="#131f35", color="#4b5a72", tickprefix=CURRENCY),
    legend=dict(orientation="h", y=1.06, x=1, xanchor="right", bgcolor="rgba(0,0,0,0)"),
    hovermode="x unified")
st.plotly_chart(fig_pred, use_container_width=True)

# Day-by-day cards
st.markdown(f"""<div class="pred-panel">
  <div class="pred-title">📅 Next 7 Trading Days
    <span style="font-family:'Fira Code',monospace;font-size:11px;font-weight:400;color:#4b5a72;margin-left:10px">
      Gradient Boosting · Iterative rollout
    </span>
  </div>
  <div class="pred-days">""", unsafe_allow_html=True)

base_price = float(latest["Close"])
for _, row in future_df.head(7).iterrows():
    delta = row["predicted_close"] - base_price
    delta_pct = delta / base_price * 100
    col = "#22c55e" if delta >= 0 else "#ef4444"
    arrow = "▲" if delta >= 0 else "▼"
    day_label = pd.to_datetime(row["Date"]).strftime("%a %d %b")
    st.markdown(f"""<div class="pred-day-card">
      <div class="pred-day-label">{day_label}</div>
      <div class="pred-day-val">{CURRENCY}{row['predicted_close']:,.0f}</div>
      <div class="pred-day-chg" style="color:{col}">{arrow} {delta_pct:+.2f}%</div>
    </div>""", unsafe_allow_html=True)

st.markdown("</div></div>", unsafe_allow_html=True)

# Summary metrics
week_pred  = float(future_df["predicted_close"].iloc[4])
month_pred = float(future_df["predicted_close"].iloc[-1])
peak  = float(future_df["upper_bound"].max())
floor = float(future_df["lower_bound"].min())
m1, m2, m3, m4 = st.columns(4)
m1.metric("1-Week Target", f"{CURRENCY}{week_pred:,.2f}",
          f"{(week_pred - base_price)/base_price*100:+.2f}%")
m2.metric("30-Day Target", f"{CURRENCY}{month_pred:,.2f}",
          f"{(month_pred - base_price)/base_price*100:+.2f}%")
m3.metric("Peak Upside", f"{CURRENCY}{peak:,.2f}",
          f"{(peak - base_price)/base_price*100:+.2f}%")
m4.metric("Floor Downside", f"{CURRENCY}{floor:,.2f}",
          f"{(floor - base_price)/base_price*100:+.2f}%")

# ─── Forecast Plain-English Interpretation ───────────────────────────────────
upside_pct   = (peak - base_price) / base_price * 100
downside_pct = (floor - base_price) / base_price * 100
risk_reward  = abs(upside_pct / downside_pct) if downside_pct != 0 else 999

rr_desc = (
    f"The risk/reward ratio is approximately <strong>{risk_reward:.1f}x</strong> — "
    + ("meaning for every rupee of downside risk, there is over 2x upside potential. Favorable." if risk_reward >= 2 else
       "a balanced risk/reward profile — upside and downside are roughly comparable." if risk_reward >= 1 else
       "the model sees more downside risk than upside at current levels.")
)

st.markdown(f"""
<div class="analysis-card">
  <div class="analysis-title">🔮 Forecast Interpretation — Reading the Prediction Chart</div>
  <div class="analysis-body">
    The <strong>purple line</strong> shows our 30-day AI forecast, and the <strong>shaded band</strong> represents the
    confidence range (best case / worst case based on recent volatility).
    A wider band means <em>higher uncertainty</em>; a narrower band means the model is more confident.
    <br><br>
    Based on current data, the model projects the stock will <strong style="color:{fcast_color}">{fcast_word} by approximately {abs(_fcast_change):.1f}%</strong>
    over the next 30 trading days.
    Peak upside scenario: <strong style="color:#22c55e">{CURRENCY}{peak:,.0f} (+{upside_pct:.1f}%)</strong>.
    Downside scenario: <strong style="color:#ef4444">{CURRENCY}{floor:,.0f} ({downside_pct:.1f}%)</strong>.
    <br><br>
    {rr_desc}
    <br><br>
    <strong>Important caveat for management:</strong> This is a <em>data-driven estimate</em>, not a financial guarantee.
    Major events like earnings announcements, RBI policy changes, or global IT sector headwinds
    can shift the stock significantly outside this range. Always combine AI forecasts with
    fundamental analysis and industry context.
  </div>
</div>
""", unsafe_allow_html=True)

# ─────── MODEL INSIGHTS ───────────────────────────────────────────────────────
section("Model Insights")
cfi, cmt = st.columns([3, 2])

with cfi:
    fi    = metrics["feature_importance"]
    fi_df = pd.DataFrame({"Feature": list(fi.keys()), "Importance": list(fi.values())}).sort_values("Importance")
    colors = ["#3b82f6"]*(len(fi_df)-1) + ["#7c6af7"]
    fig5 = go.Figure(go.Bar(x=fi_df["Importance"], y=fi_df["Feature"],
        orientation="h", marker_color=colors,
        hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
    fig5.update_layout(**PLOTLY_THEME, height=300, margin=dict(l=0,r=0,t=10,b=0),
        xaxis=dict(showgrid=True, gridcolor="#131f35", color="#4b5a72"),
        yaxis=dict(showgrid=False, color="#e0e7f0"), showlegend=False)
    st.plotly_chart(fig5, use_container_width=True)

    # Feature importance plain-English note
    top_feature = fi_df.iloc[-1]["Feature"]
    feature_plain = {
        "Close": "the current stock price",
        "ma_7": "the 7-day price average (short-term trend)",
        "ma_14": "the 14-day price average (medium trend)",
        "ma_30": "the 30-day price average (longer trend)",
        "daily_return": "recent daily % change",
        "volatility_7": "recent market volatility",
        "Volume": "how many shares were traded",
        "high_low_range": "the daily price swing (high minus low)"
    }
    top_plain = feature_plain.get(top_feature, top_feature)
    st.markdown(f"""
    <div style="margin-top:4px;padding:14px 16px;background:rgba(124,106,247,0.07);border:1px solid rgba(124,106,247,0.18);
         border-radius:8px;font-family:'Syne',sans-serif;font-size:13px;color:#94a3b8;line-height:1.7">
      📌 <strong style="color:#e0e7f0">Most influential factor:</strong> {top_plain.capitalize()}.
      Longer bars = stronger influence on the AI's prediction.
      This bar chart shows which data signals the model relies on most to forecast tomorrow's price.
    </div>""", unsafe_allow_html=True)

with cmt:
    st.markdown(f"""<div class="metrics-box">
    <table style="width:100%;font-family:'Fira Code',monospace;font-size:12px;color:#94a3b8;border-collapse:collapse">
      <tr style="border-bottom:1px solid #1a2540">
        <td style="padding:10px 0;color:#4b5a72;font-size:9px;letter-spacing:.15em;text-transform:uppercase">METRIC</td>
        <td style="padding:10px 0;color:#4b5a72;font-size:9px;letter-spacing:.15em;text-transform:uppercase;text-align:right">VALUE</td>
      </tr>
      <tr style="border-bottom:1px solid #1a2540">
        <td style="padding:9px 0">Algorithm</td>
        <td style="padding:9px 0;color:#7c6af7;font-weight:600;text-align:right">{metrics.get('model','GradientBoosting')}</td>
      </tr>
      <tr style="border-bottom:1px solid #1a2540">
        <td style="padding:9px 0">RMSE</td>
        <td style="padding:9px 0;color:#3de8b0;font-weight:600;text-align:right">{CURRENCY}{metrics['rmse']:.2f}</td>
      </tr>
      <tr style="border-bottom:1px solid #1a2540">
        <td style="padding:9px 0">MAE</td>
        <td style="padding:9px 0;color:#3de8b0;font-weight:600;text-align:right">{CURRENCY}{metrics['mae']:.2f}</td>
      </tr>
      <tr style="border-bottom:1px solid #1a2540">
        <td style="padding:9px 0">R²</td>
        <td style="padding:9px 0;color:#7c6af7;font-weight:600;text-align:right">{metrics['r2']:.4f}</td>
      </tr>
      <tr style="border-bottom:1px solid #1a2540">
        <td style="padding:9px 0">Train samples</td>
        <td style="padding:9px 0;text-align:right">{metrics['train_size']:,}</td>
      </tr>
      <tr>
        <td style="padding:9px 0">Test samples</td>
        <td style="padding:9px 0;text-align:right">{metrics['test_size']:,}</td>
      </tr>
    </table>
    <div style="margin-top:16px;padding:12px;background:rgba(124,106,247,0.07);border-radius:6px;
         font-family:'Fira Code',monospace;font-size:9px;color:#4b5a72;letter-spacing:.04em;line-height:1.7">
      ⚠ Predictions are for educational purposes only. Not financial advice.
    </div>
    </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# SPARK SQL ANALYTICS — 10 QUERIES SHOWCASE
# ═══════════════════════════════════════════════════════════════════════════════

MONTHS     = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
              7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
MONTHS_FULL= {1:"January",2:"February",3:"March",4:"April",5:"May",6:"June",
              7:"July",8:"August",9:"September",10:"October",11:"November",12:"December"}

section("Spark SQL Analytics — 10 Queries Deep Dive")

st.markdown("""
<div class="analysis-card" style="margin-bottom:8px">
  <div class="analysis-title">🗄️ What Is Spark SQL & Why Use It Here?</div>
  <div class="analysis-body">
    <strong>Apache Spark SQL</strong> is a distributed query engine that lets us write standard SQL
    against large datasets — running queries in parallel across memory and CPU cores, far faster
    than a traditional database for big data workloads.
    In this project, all 5 years of LTIM's tick-by-tick market data is loaded into a Spark
    <em>DataFrame</em> (called a "view"), and we run <strong>10 purpose-built SQL queries</strong>
    that use advanced features like <strong>Window Functions</strong> (RANK, DENSE_RANK, NTILE, LAG,
    running SUM/AVG), <strong>Common Table Expressions (CTEs)</strong>, subqueries, CASE WHEN logic,
    date partitioning, and aggregate analytics — giving us a complete multi-angle view of the stock.
  </div>
</div>
""", unsafe_allow_html=True)

sql_tabs = st.tabs([
    "Q1 · Monthly Activity",
    "Q2 · Rankings",
    "Q3 · Volatility Weeks",
    "Q4 · Yearly Summary",
    "Q5 · Cumulative Return",
    "Q6 · Drawdown",
    "Q7 · Day-of-Week",
    "Q8 · Volume Buckets",
    "Q9 · Quarterly Perf",
    "Q10 · RSI & Bollinger",
])

# ── Q1: Monthly Activity ──────────────────────────────────────────────────────
with sql_tabs[0]:
    st.markdown("""
    <div style="background:rgba(124,106,247,0.07);border:1px solid rgba(124,106,247,0.2);
         border-radius:8px;padding:14px 18px;margin-bottom:14px">
      <strong style="color:#7c6af7;font-family:'Fira Code',monospace;font-size:11px">
        SQL TECHNIQUE: GROUP BY · AVG · MAX · MIN · SUM · COUNT
      </strong><br>
      <code style="font-size:11px;color:#94a3b8">
        SELECT YEAR(Date), MONTH(Date), AVG(daily_return), MAX(daily_return),
        MIN(daily_return), SUM(Volume)/1e6, COUNT(*) FROM stocks
        GROUP BY YEAR(Date), MONTH(Date) ORDER BY year, month
      </code>
    </div>
    """, unsafe_allow_html=True)

    m = monthly.copy()
    m["Month"] = m["month"].map(MONTHS) + " " + m["year"].astype(str)
    ret_col = "avg_monthly_return"
    m["Signal"] = m[ret_col].apply(lambda x: "🟢 Positive" if x > 0 else "🔴 Negative")
    display_m = m[["Month","avg_monthly_return","best_day_return","worst_day_return","total_volume_M","trading_days","Signal"]].tail(36)
    display_m.columns = ["Month","Avg Daily Return (%)","Best Day (%)","Worst Day (%)","Total Volume (M shares)","Trading Days","Signal"]
    st.dataframe(display_m, use_container_width=True, hide_index=True)

    # Monthly return bar chart
    fig_m = go.Figure()
    m_recent = m.tail(36)
    colors_m = ["#22c55e" if x >= 0 else "#ef4444" for x in m_recent["avg_monthly_return"]]
    fig_m.add_trace(go.Bar(x=m_recent["Month"], y=m_recent["avg_monthly_return"],
        marker_color=colors_m, name="Avg Daily Return",
        hovertemplate="<b>%{x}</b><br>Avg Return: %{y:.4f}%<extra></extra>"))
    fig_m.update_layout(**PLOTLY_THEME, height=300, margin=dict(l=0,r=0,t=10,b=60),
        xaxis=dict(showgrid=False, color="#4b5a72", tickangle=-45),
        yaxis=dict(showgrid=True, gridcolor="#131f35", color="#4b5a72", ticksuffix="%"),
        showlegend=False)
    st.plotly_chart(fig_m, use_container_width=True)

    best_month_r = m.loc[m["avg_monthly_return"].idxmax()]
    worst_month_r = m.loc[m["avg_monthly_return"].idxmin()]
    st.markdown(f"""
    <div class="analysis-body" style="padding:0 4px">
      📌 <strong>Best month:</strong> {best_month_r["Month"]} with avg daily return of
      <strong style="color:#22c55e">+{best_month_r["avg_monthly_return"]:.4f}%</strong>.
      &nbsp;&nbsp;📌 <strong>Worst month:</strong> {worst_month_r["Month"]} at
      <strong style="color:#ef4444">{worst_month_r["avg_monthly_return"]:.4f}%</strong>.
      The green/red bars make it easy to spot which months consistently delivered gains vs losses for LTIM.
    </div>""", unsafe_allow_html=True)

# ── Q2: Rankings with RANK / DENSE_RANK / NTILE ──────────────────────────────
with sql_tabs[1]:
    st.markdown("""
    <div style="background:rgba(124,106,247,0.07);border:1px solid rgba(124,106,247,0.2);
         border-radius:8px;padding:14px 18px;margin-bottom:14px">
      <strong style="color:#7c6af7;font-family:'Fira Code',monospace;font-size:11px">
        SQL TECHNIQUE: RANK() · DENSE_RANK() · NTILE(4) · CTE · WINDOW FUNCTIONS
      </strong><br>
      <code style="font-size:11px;color:#94a3b8">
        WITH monthly AS (...) SELECT year, month, avg_return, win_rate_pct,
        RANK() OVER (ORDER BY avg_return DESC),
        DENSE_RANK() OVER (ORDER BY avg_return DESC),
        NTILE(4) OVER (ORDER BY avg_return DESC) FROM monthly
      </code>
    </div>
    """, unsafe_allow_html=True)

    r = ranked.copy()
    r["Month"] = r["month"].map(MONTHS) + " " + r["year"].astype(str)
    r["Quartile"] = r["quartile"].map({1:"🥇 Top 25%", 2:"🥈 Upper Mid", 3:"🥉 Lower Mid", 4:"📉 Bottom 25%"})
    display_r = r[["return_rank","dense_rank","Month","avg_return","win_rate_pct","Quartile"]].head(30)
    display_r.columns = ["RANK()","DENSE_RANK()","Month","Avg Return (%)","Win Rate (%)","NTILE Quartile"]
    st.dataframe(display_r, use_container_width=True, hide_index=True)

    # Quartile donut
    qtile_counts = r["quartile"].value_counts().sort_index()
    fig_q = go.Figure(go.Pie(
        labels=["Top 25%","Upper Mid","Lower Mid","Bottom 25%"],
        values=qtile_counts.values,
        hole=0.55,
        marker=dict(colors=["#22c55e","#3de8b0","#f59e0b","#ef4444"]),
        textfont=dict(family="Fira Code", size=11),
    ))
    fig_q.update_layout(**PLOTLY_THEME, height=280, margin=dict(l=0,r=0,t=10,b=0),
        showlegend=True,
        legend=dict(orientation="v", x=1.05, y=0.5, font=dict(family="Fira Code", size=11)))
    st.plotly_chart(fig_q, use_container_width=True)

    st.markdown("""
    <div class="analysis-body" style="padding:0 4px">
      📌 <strong>RANK()</strong> assigns position with gaps (1, 2, 2, 4…) while
      <strong>DENSE_RANK()</strong> has no gaps (1, 2, 2, 3…).
      <strong>NTILE(4)</strong> splits all months into 4 equal buckets (quartiles) — a powerful
      way to identify which months fall in the top 25% vs bottom 25% of performance, regardless of year.
      Win Rate = % of days that closed positive that month.
    </div>""", unsafe_allow_html=True)

# ── Q3: High Volatility Weeks ─────────────────────────────────────────────────
with sql_tabs[2]:
    st.markdown("""
    <div style="background:rgba(124,106,247,0.07);border:1px solid rgba(124,106,247,0.2);
         border-radius:8px;padding:14px 18px;margin-bottom:14px">
      <strong style="color:#7c6af7;font-family:'Fira Code',monospace;font-size:11px">
        SQL TECHNIQUE: DATE_TRUNC · AVG · MAX · SUM · GROUP BY week · ORDER BY · LIMIT
      </strong><br>
      <code style="font-size:11px;color:#94a3b8">
        SELECT DATE_TRUNC('week', Date), AVG(volatility_7), MAX(volatility_7),
        AVG(Close), MAX(Close)-MIN(Close) AS price_range
        FROM stocks GROUP BY DATE_TRUNC('week', Date)
        ORDER BY avg_volatility DESC LIMIT 20
      </code>
    </div>
    """, unsafe_allow_html=True)

    v = volat.copy()
    v["week_start"] = pd.to_datetime(v["week_start"]).dt.strftime("%Y-%m-%d")
    v["Risk Level"] = v["avg_volatility"].apply(
        lambda x: "🔴 Extreme" if x > 3 else ("🟠 High" if x > 2 else "🟡 Elevated"))
    display_v = v.copy()
    display_v.columns = ["Week Start","Avg Volatility (%)","Max Volatility (%)","Avg Close (₹)","Price Range (₹)","Volume (M)","Risk Level"]
    st.dataframe(display_v, use_container_width=True, hide_index=True)

    fig_vv = go.Figure()
    fig_vv.add_trace(go.Bar(x=v["week_start"], y=v["avg_volatility"],
        marker=dict(color=v["avg_volatility"], colorscale="OrRd"),
        hovertemplate="<b>%{x}</b><br>Avg Vol: %{y:.3f}%<extra></extra>"))
    fig_vv.update_layout(**PLOTLY_THEME, height=280, margin=dict(l=0,r=0,t=10,b=60),
        xaxis=dict(showgrid=False, color="#4b5a72", tickangle=-45),
        yaxis=dict(showgrid=True, gridcolor="#131f35", color="#4b5a72", ticksuffix="%"),
        showlegend=False)
    st.plotly_chart(fig_vv, use_container_width=True)
    st.markdown("""
    <div class="analysis-body" style="padding:0 4px">
      📌 These are the <strong>20 most volatile weeks</strong> in LTIM's 5-year history.
      High volatility weeks = large price swings = uncertainty in the market.
      They often coincide with earnings season (Q1 results in April, Q2 in July, etc.)
      or macro events like Fed rate hikes, RBI decisions, or geopolitical shocks.
    </div>""", unsafe_allow_html=True)

# ── Q4: Yearly Summary with Window Partitioning ───────────────────────────────
with sql_tabs[3]:
    st.markdown("""
    <div style="background:rgba(124,106,247,0.07);border:1px solid rgba(124,106,247,0.2);
         border-radius:8px;padding:14px 18px;margin-bottom:14px">
      <strong style="color:#7c6af7;font-family:'Fira Code',monospace;font-size:11px">
        SQL TECHNIQUE: FIRST_VALUE · LAST_VALUE · PARTITION BY year · UNBOUNDED FOLLOWING · DISTINCT
      </strong><br>
      <code style="font-size:11px;color:#94a3b8">
        FIRST_VALUE(Close) OVER (PARTITION BY YEAR(Date) ORDER BY Date) AS open_price,
        LAST_VALUE(Close) OVER (PARTITION BY YEAR(Date) ORDER BY Date
          ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS close_price
      </code>
    </div>
    """, unsafe_allow_html=True)

    yr = yearly.copy()
    yr["Direction"] = yr["annual_return_pct"].apply(lambda x: "🟢 Bull Year" if x > 0 else "🔴 Bear Year")
    display_yr = yr[["year","open_price","close_price","annual_return_pct","year_high","year_low","annual_range","total_volume_Cr","avg_volatility","trading_days","Direction"]]
    display_yr.columns = ["Year","Open (₹)","Close (₹)","Annual Return (%)","52W High (₹)","52W Low (₹)","Annual Range (₹)","Total Volume (Cr)","Avg Volatility (%)","Trading Days","Signal"]
    st.dataframe(display_yr, use_container_width=True, hide_index=True)

    # Annual return waterfall
    fig_yr = go.Figure()
    yr_colors = ["#22c55e" if x >= 0 else "#ef4444" for x in yr["annual_return_pct"]]
    fig_yr.add_trace(go.Bar(x=yr["year"].astype(str), y=yr["annual_return_pct"],
        marker_color=yr_colors, text=yr["annual_return_pct"].apply(lambda x: f"{x:+.1f}%"),
        textposition="outside", textfont=dict(family="Fira Code", size=11),
        hovertemplate="<b>%{x}</b><br>Return: %{y:.2f}%<extra></extra>"))
    fig_yr.update_layout(**PLOTLY_THEME, height=300, margin=dict(l=0,r=0,t=30,b=0),
        xaxis=dict(showgrid=False, color="#4b5a72"),
        yaxis=dict(showgrid=True, gridcolor="#131f35", color="#4b5a72", ticksuffix="%"),
        showlegend=False)
    st.plotly_chart(fig_yr, use_container_width=True)

    best_yr = yr.loc[yr["annual_return_pct"].idxmax()]
    worst_yr = yr.loc[yr["annual_return_pct"].idxmin()]
    st.markdown(f"""
    <div class="analysis-body" style="padding:0 4px">
      📌 <strong>PARTITION BY YEAR</strong> splits the data into yearly groups, and
      FIRST_VALUE / LAST_VALUE grab the opening and closing price for each year.
      Best year: <strong style="color:#22c55e">{int(best_yr['year'])} (+{best_yr['annual_return_pct']:.1f}%)</strong>.
      Worst year: <strong style="color:#ef4444">{int(worst_yr['year'])} ({worst_yr['annual_return_pct']:.1f}%)</strong>.
    </div>""", unsafe_allow_html=True)

# ── Q5: Cumulative Return (Running SUM window) ────────────────────────────────
with sql_tabs[4]:
    st.markdown("""
    <div style="background:rgba(124,106,247,0.07);border:1px solid rgba(124,106,247,0.2);
         border-radius:8px;padding:14px 18px;margin-bottom:14px">
      <strong style="color:#7c6af7;font-family:'Fira Code',monospace;font-size:11px">
        SQL TECHNIQUE: SUM() OVER (ORDER BY Date ROWS UNBOUNDED PRECEDING) · Rolling AVG/MAX/MIN
      </strong><br>
      <code style="font-size:11px;color:#94a3b8">
        SUM(daily_return) OVER (ORDER BY Date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
        AS cumulative_return_pct,
        MAX(Close) OVER (ORDER BY Date ROWS BETWEEN 251 PRECEDING AND CURRENT ROW) AS rolling_52w_high
      </code>
    </div>
    """, unsafe_allow_html=True)

    cr_plot = cumret.copy()
    fig_cr = go.Figure()
    fig_cr.add_trace(go.Scatter(x=cr_plot["Date"], y=cr_plot["rolling_52w_high"],
        name="52W Rolling High", line=dict(color="#22c55e", width=1, dash="dot"), fill=None))
    fig_cr.add_trace(go.Scatter(x=cr_plot["Date"], y=cr_plot["rolling_52w_low"],
        name="52W Rolling Low", line=dict(color="#ef4444", width=1, dash="dot"),
        fill="tonexty", fillcolor="rgba(124,106,247,0.05)"))
    fig_cr.add_trace(go.Scatter(x=cr_plot["Date"], y=cr_plot["Close"],
        name="Close Price", line=dict(color="#e0e7f0", width=1.5)))
    fig_cr.add_trace(go.Scatter(x=cr_plot["Date"], y=cr_plot["rolling_52w_avg"],
        name="52W Avg", line=dict(color="#f59e0b", width=1.5, dash="dash")))
    fig_cr.update_layout(**PLOTLY_THEME, height=340, margin=dict(l=0,r=0,t=10,b=0),
        xaxis=dict(showgrid=False, color="#4b5a72"),
        yaxis=dict(showgrid=True, gridcolor="#131f35", color="#4b5a72", tickprefix="₹"),
        legend=dict(orientation="h", y=1.08, x=1, xanchor="right", bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified")
    st.plotly_chart(fig_cr, use_container_width=True)

    # Cumulative return line
    fig_cum = go.Figure()
    pos_mask = cr_plot["cumulative_return_pct"] >= 0
    fig_cum.add_trace(go.Scatter(x=cr_plot["Date"], y=cr_plot["cumulative_return_pct"],
        fill="tozeroy",
        line=dict(color="#3de8b0", width=2),
        fillcolor="rgba(61,232,176,0.06)",
        name="Cumulative Return %",
        hovertemplate="<b>%{x}</b><br>Cumulative: %{y:.2f}%<extra></extra>"))
    fig_cum.add_hline(y=0, line=dict(color="#4b5a72", dash="dash", width=1))
    fig_cum.update_layout(**PLOTLY_THEME, height=220, margin=dict(l=0,r=0,t=10,b=0),
        xaxis=dict(showgrid=False, color="#4b5a72"),
        yaxis=dict(showgrid=True, gridcolor="#131f35", color="#4b5a72", ticksuffix="%"),
        showlegend=False, hovermode="x unified")
    st.plotly_chart(fig_cum, use_container_width=True)

    total_ret = float(cr_plot["cumulative_return_pct"].iloc[-1])
    st.markdown(f"""
    <div class="analysis-body" style="padding:0 4px">
      📌 The <strong>running SUM window function</strong> adds up every day's return from day 1 to today.
      Total cumulative return over the 5-year period: <strong style="color:{'#22c55e' if total_ret>0 else '#ef4444'}">{total_ret:+.1f}%</strong>.
      The band between 52W High and Low shows how wide the stock's annual trading range has been each day.
    </div>""", unsafe_allow_html=True)

# ── Q6: Drawdown Analysis ─────────────────────────────────────────────────────
with sql_tabs[5]:
    st.markdown("""
    <div style="background:rgba(124,106,247,0.07);border:1px solid rgba(124,106,247,0.2);
         border-radius:8px;padding:14px 18px;margin-bottom:14px">
      <strong style="color:#7c6af7;font-family:'Fira Code',monospace;font-size:11px">
        SQL TECHNIQUE: Running MAX() OVER (UNBOUNDED PRECEDING) · CTE for peak tracking · Derived column math
      </strong><br>
      <code style="font-size:11px;color:#94a3b8">
        WITH running_max AS (
          SELECT Date, Close,
          MAX(Close) OVER (ORDER BY Date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS peak_price
          FROM stocks)
        SELECT Date, (Close - peak_price) / peak_price * 100 AS drawdown_pct FROM running_max
      </code>
    </div>
    """, unsafe_allow_html=True)

    dd = drawdown_df.copy()
    fig_dd = go.Figure()
    fig_dd.add_trace(go.Scatter(x=dd["Date"], y=dd["drawdown_pct"],
        fill="tozeroy", line=dict(color="#ef4444", width=1.5),
        fillcolor="rgba(239,68,68,0.1)", name="Drawdown %",
        hovertemplate="<b>%{x}</b><br>Drawdown: %{y:.2f}%<extra></extra>"))
    fig_dd.add_hline(y=-10, line=dict(color="#f59e0b", dash="dot", width=1),
        annotation_text="-10% threshold", annotation_font=dict(color="#f59e0b", size=10))
    fig_dd.add_hline(y=-20, line=dict(color="#ef4444", dash="dot", width=1),
        annotation_text="-20% bear territory", annotation_font=dict(color="#ef4444", size=10))
    fig_dd.update_layout(**PLOTLY_THEME, height=320, margin=dict(l=0,r=0,t=20,b=0),
        xaxis=dict(showgrid=False, color="#4b5a72"),
        yaxis=dict(showgrid=True, gridcolor="#131f35", color="#4b5a72", ticksuffix="%"),
        showlegend=False, hovermode="x unified")
    st.plotly_chart(fig_dd, use_container_width=True)

    max_dd    = float(dd["drawdown_pct"].min())
    max_dd_dt = dd.loc[dd["drawdown_pct"].idxmin(), "Date"].strftime("%d %b %Y")
    curr_dd   = float(dd["drawdown_pct"].iloc[-1])
    st.markdown(f"""
    <div class="analysis-body" style="padding:0 4px">
      📌 <strong>Drawdown</strong> measures how far the stock has fallen from its all-time peak price at any given point.
      A drawdown of 0% means the stock is at a new all-time high. The deeper the red, the further from peak.
      <strong>Maximum drawdown: {max_dd:.1f}%</strong> (reached on {max_dd_dt}).
      Current drawdown from all-time high: <strong style="color:{'#ef4444' if curr_dd < -5 else '#22c55e'}">{curr_dd:.1f}%</strong>.
      For management: drawdowns above 20% typically indicate a "bear market" phase for the stock.
    </div>""", unsafe_allow_html=True)

    # Worst drawdown periods table
    dd_thresh = dd[dd["drawdown_pct"] < -15].copy()
    if len(dd_thresh) > 0:
        dd_thresh["Date_str"] = dd_thresh["Date"].dt.strftime("%Y-%m-%d")
        display_dd = dd_thresh[["Date_str","Close","peak_price","drawdown_pct","drawdown_abs"]].head(20)
        display_dd.columns = ["Date","Close (₹)","Peak Price (₹)","Drawdown (%)","Drawdown Abs (₹)"]
        st.markdown("**Days with >15% drawdown from peak:**")
        st.dataframe(display_dd, use_container_width=True, hide_index=True)

# ── Q7: Day-of-Week Seasonality ───────────────────────────────────────────────
with sql_tabs[6]:
    st.markdown("""
    <div style="background:rgba(124,106,247,0.07);border:1px solid rgba(124,106,247,0.2);
         border-radius:8px;padding:14px 18px;margin-bottom:14px">
      <strong style="color:#7c6af7;font-family:'Fira Code',monospace;font-size:11px">
        SQL TECHNIQUE: DAYOFWEEK() · CASE WHEN · Conditional COUNT (Win Rate) · STDDEV aggregate
      </strong><br>
      <code style="font-size:11px;color:#94a3b8">
        SELECT DAYOFWEEK(Date), CASE DAYOFWEEK(Date) WHEN 2 THEN 'Monday' ... END,
        SUM(CASE WHEN daily_return > 0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*) AS win_rate_pct,
        AVG(daily_return), STDDEV(daily_return)
        FROM stocks GROUP BY DAYOFWEEK(Date)
      </code>
    </div>
    """, unsafe_allow_html=True)

    dow = dow_df[dow_df["day_name"] != "Other"].copy()
    day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday"]
    dow = dow.set_index("day_name").reindex(day_order).reset_index()

    col_dow1, col_dow2 = st.columns(2)
    with col_dow1:
        fig_dow_ret = go.Figure()
        colors_dow = ["#22c55e" if x >= 0 else "#ef4444" for x in dow["avg_return"]]
        fig_dow_ret.add_trace(go.Bar(x=dow["day_name"], y=dow["avg_return"],
            marker_color=colors_dow, name="Avg Return",
            text=dow["avg_return"].apply(lambda x: f"{x:+.4f}%"),
            textposition="outside", textfont=dict(family="Fira Code", size=10),
            hovertemplate="<b>%{x}</b><br>Avg Return: %{y:.4f}%<extra></extra>"))
        fig_dow_ret.update_layout(**PLOTLY_THEME, height=280, margin=dict(l=0,r=0,t=20,b=0),
            title=dict(text="Avg Return by Day", font=dict(size=12, color="#94a3b8")),
            xaxis=dict(showgrid=False, color="#4b5a72"),
            yaxis=dict(showgrid=True, gridcolor="#131f35", color="#4b5a72", ticksuffix="%"),
            showlegend=False)
        st.plotly_chart(fig_dow_ret, use_container_width=True)

    with col_dow2:
        fig_dow_wr = go.Figure()
        fig_dow_wr.add_trace(go.Bar(x=dow["day_name"], y=dow["win_rate_pct"],
            marker_color="#7c6af7", name="Win Rate %",
            text=dow["win_rate_pct"].apply(lambda x: f"{x:.1f}%"),
            textposition="outside", textfont=dict(family="Fira Code", size=10)))
        fig_dow_wr.add_hline(y=50, line=dict(color="#4b5a72", dash="dash", width=1),
            annotation_text="50% line", annotation_font=dict(color="#4b5a72", size=9))
        fig_dow_wr.update_layout(**PLOTLY_THEME, height=280, margin=dict(l=0,r=0,t=20,b=0),
            title=dict(text="Win Rate % by Day", font=dict(size=12, color="#94a3b8")),
            xaxis=dict(showgrid=False, color="#4b5a72"),
            yaxis=dict(showgrid=True, gridcolor="#131f35", color="#4b5a72", ticksuffix="%", range=[40,65]),
            showlegend=False)
        st.plotly_chart(fig_dow_wr, use_container_width=True)

    display_dow = dow[["day_name","avg_return","std_return","win_rate_pct","avg_volume_M","avg_price_range","trading_sessions"]]
    display_dow.columns = ["Day","Avg Return (%)","Std Dev (%)","Win Rate (%)","Avg Volume (M)","Avg Price Range (₹)","Sessions"]
    st.dataframe(display_dow, use_container_width=True, hide_index=True)

    best_day = dow.loc[dow["avg_return"].idxmax(), "day_name"]
    worst_day = dow.loc[dow["avg_return"].idxmin(), "day_name"]
    best_wr_day = dow.loc[dow["win_rate_pct"].idxmax(), "day_name"]
    st.markdown(f"""
    <div class="analysis-body" style="padding:4px 4px 0">
      📌 <strong>Best average return day: {best_day}</strong>.
      <strong>Worst: {worst_day}</strong>.
      <strong>Highest win rate: {best_wr_day}</strong>.
      This is called <em>day-of-week seasonality</em> — stocks often show subtle patterns
      tied to when institutional investors rebalance or when earnings-related news drops.
      DAYOFWEEK() + CASE WHEN is classic SQL date manipulation.
    </div>""", unsafe_allow_html=True)

# ── Q8: Volume Bucket Analysis ────────────────────────────────────────────────
with sql_tabs[7]:
    st.markdown("""
    <div style="background:rgba(124,106,247,0.07);border:1px solid rgba(124,106,247,0.2);
         border-radius:8px;padding:14px 18px;margin-bottom:14px">
      <strong style="color:#7c6af7;font-family:'Fira Code',monospace;font-size:11px">
        SQL TECHNIQUE: Subquery in CASE WHEN · Volume Z-score buckets · Rolling 20-day avg window
      </strong><br>
      <code style="font-size:11px;color:#94a3b8">
        WITH vol_stats AS (SELECT AVG(Volume) AS mean_vol, STDDEV(Volume) AS std_vol FROM stocks)
        SELECT CASE WHEN Volume > mean_vol + 2*std_vol THEN 'Extreme'
                    WHEN Volume > mean_vol + std_vol   THEN 'High' ... END AS volume_bucket,
        AVG(Volume) OVER (ORDER BY Date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS rolling_20d_avg
      </code>
    </div>
    """, unsafe_allow_html=True)

    va = vol_ana.copy()
    va["Date_str"] = va["Date"].dt.strftime("%Y-%m-%d")

    # Volume with buckets coloured
    bucket_colors = {"Extreme":"#ef4444","High":"#f59e0b","Normal":"#7c6af7","Low":"#4b5a72"}
    fig_vol = go.Figure()
    for bucket, grp in va.groupby("volume_bucket"):
        fig_vol.add_trace(go.Scatter(x=grp["Date"], y=grp["Volume"]/1e6,
            mode="markers", name=bucket,
            marker=dict(color=bucket_colors.get(bucket,"#7c6af7"), size=3, opacity=0.6)))
    fig_vol.add_trace(go.Scatter(x=va["Date"], y=va["rolling_20d_avg_vol_M"],
        name="20D Rolling Avg", line=dict(color="#3de8b0", width=2)))
    fig_vol.update_layout(**PLOTLY_THEME, height=320, margin=dict(l=0,r=0,t=10,b=0),
        xaxis=dict(showgrid=False, color="#4b5a72"),
        yaxis=dict(showgrid=True, gridcolor="#131f35", color="#4b5a72", title="Volume (M shares)"),
        legend=dict(orientation="h", y=1.08, x=1, xanchor="right", bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified")
    st.plotly_chart(fig_vol, use_container_width=True)

    # Avg return by bucket
    bucket_stats = va.groupby("volume_bucket").agg(
        avg_return=("daily_return","mean"),
        count=("daily_return","count"),
        avg_vol_ratio=("volume_ratio","mean")
    ).reset_index()
    display_bs = bucket_stats.copy()
    display_bs.columns = ["Volume Bucket","Avg Daily Return (%)","# Days","Avg Vol Ratio (vs mean)"]
    display_bs["Avg Daily Return (%)"] = display_bs["Avg Daily Return (%)"].round(4)
    display_bs["Avg Vol Ratio (vs mean)"] = display_bs["Avg Vol Ratio (vs mean)"].round(2)
    st.dataframe(display_bs, use_container_width=True, hide_index=True)

    extreme_ret = float(bucket_stats[bucket_stats["volume_bucket"]=="Extreme"]["avg_return"].values[0]) if "Extreme" in bucket_stats["volume_bucket"].values else 0
    st.markdown(f"""
    <div class="analysis-body" style="padding:4px 4px 0">
      📌 <strong>Volume tells a story.</strong> Days classified as "Extreme" volume
      (>2 standard deviations above the mean) averaged a return of
      <strong style="color:{'#22c55e' if extreme_ret>0 else '#ef4444'}">{extreme_ret:+.4f}%</strong> —
      high volume breakouts can signal either big buying or panic selling.
      The 20-day rolling average (green line) smooths out daily noise to show the underlying volume trend.
    </div>""", unsafe_allow_html=True)

# ── Q9: Quarterly Performance ─────────────────────────────────────────────────
with sql_tabs[8]:
    st.markdown("""
    <div style="background:rgba(124,106,247,0.07);border:1px solid rgba(124,106,247,0.2);
         border-radius:8px;padding:14px 18px;margin-bottom:14px">
      <strong style="color:#7c6af7;font-family:'Fira Code',monospace;font-size:11px">
        SQL TECHNIQUE: QUARTER() · PARTITION BY year, quarter · RANK() across quarters · CONCAT labels
      </strong><br>
      <code style="font-size:11px;color:#94a3b8">
        QUARTER(Date),
        FIRST_VALUE(Close) OVER (PARTITION BY YEAR(Date), QUARTER(Date) ORDER BY Date),
        LAST_VALUE(Close)  OVER (PARTITION BY YEAR(Date), QUARTER(Date) ORDER BY Date
          ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING),
        RANK() OVER (ORDER BY q_return DESC) AS performance_rank
      </code>
    </div>
    """, unsafe_allow_html=True)

    qt = quarterly.copy()
    qt["Direction"] = qt["q_return_pct"].apply(lambda x: "🟢" if x >= 0 else "🔴")

    fig_qt = go.Figure()
    qt_colors = ["#22c55e" if x >= 0 else "#ef4444" for x in qt["q_return_pct"]]
    fig_qt.add_trace(go.Bar(x=qt["label"], y=qt["q_return_pct"],
        marker_color=qt_colors,
        text=qt["q_return_pct"].apply(lambda x: f"{x:+.1f}%"),
        textposition="outside", textfont=dict(family="Fira Code", size=9),
        hovertemplate="<b>%{x}</b><br>Return: %{y:.2f}%<extra></extra>"))
    fig_qt.add_hline(y=0, line=dict(color="#4b5a72", width=1))
    fig_qt.update_layout(**PLOTLY_THEME, height=320, margin=dict(l=0,r=0,t=20,b=80),
        xaxis=dict(showgrid=False, color="#4b5a72", tickangle=-60),
        yaxis=dict(showgrid=True, gridcolor="#131f35", color="#4b5a72", ticksuffix="%"),
        showlegend=False)
    st.plotly_chart(fig_qt, use_container_width=True)

    display_qt = qt[["label","q_open","q_close","q_return_pct","q_high","q_low","avg_vol","q_volume_Cr","performance_rank","Direction"]]
    display_qt.columns = ["Quarter","Open (₹)","Close (₹)","QoQ Return (%)","Q High (₹)","Q Low (₹)","Avg Volatility","Volume (Cr)","Perf Rank","Dir"]
    st.dataframe(display_qt, use_container_width=True, hide_index=True)

    best_qt = qt.loc[qt["q_return_pct"].idxmax()]
    worst_qt = qt.loc[qt["q_return_pct"].idxmin()]
    st.markdown(f"""
    <div class="analysis-body" style="padding:4px 4px 0">
      📌 Quarterly performance is aligned with LTIM's earnings release calendar.
      Best quarter: <strong style="color:#22c55e">{best_qt['label']} (+{best_qt['q_return_pct']:.1f}%)</strong>.
      Worst quarter: <strong style="color:#ef4444">{worst_qt['label']} ({worst_qt['q_return_pct']:.1f}%)</strong>.
      PARTITION BY year, quarter is a core SQL window function technique for segmenting time-series data.
    </div>""", unsafe_allow_html=True)

# ── Q10: RSI + Bollinger Bands ────────────────────────────────────────────────
with sql_tabs[9]:
    st.markdown("""
    <div style="background:rgba(124,106,247,0.07);border:1px solid rgba(124,106,247,0.2);
         border-radius:8px;padding:14px 18px;margin-bottom:14px">
      <strong style="color:#7c6af7;font-family:'Fira Code',monospace;font-size:11px">
        SQL TECHNIQUE: Nested window AVG for RSI · STDDEV window for Bollinger Bands · CASE WHEN for conditional gain/loss
      </strong><br>
      <code style="font-size:11px;color:#94a3b8">
        RSI = 100 - 100/(1 + AVG(gain) OVER 14d / AVG(loss) OVER 14d)
        BB Upper = SMA_20 + 2 × STDDEV(Close) OVER 20d
        BB Lower = SMA_20 - 2 × STDDEV(Close) OVER 20d
      </code>
    </div>
    """, unsafe_allow_html=True)

    rsi = rsi_df.dropna().copy()
    rsi_recent = rsi.tail(252)

    # Bollinger Bands chart
    fig_bb = go.Figure()
    fig_bb.add_trace(go.Scatter(
        x=list(rsi_recent["Date"]) + list(rsi_recent["Date"].iloc[::-1]),
        y=list(rsi_recent["bb_upper"]) + list(rsi_recent["bb_lower"].iloc[::-1]),
        fill="toself", fillcolor="rgba(124,106,247,0.08)",
        line=dict(color="rgba(0,0,0,0)"), name="Bollinger Band", hoverinfo="skip"))
    fig_bb.add_trace(go.Scatter(x=rsi_recent["Date"], y=rsi_recent["bb_upper"],
        line=dict(color="#7c6af7", width=1, dash="dot"), name="BB Upper"))
    fig_bb.add_trace(go.Scatter(x=rsi_recent["Date"], y=rsi_recent["bb_lower"],
        line=dict(color="#7c6af7", width=1, dash="dot"), name="BB Lower"))
    fig_bb.add_trace(go.Scatter(x=rsi_recent["Date"], y=rsi_recent["sma_20"],
        line=dict(color="#f59e0b", width=1.5), name="SMA 20"))
    fig_bb.add_trace(go.Scatter(x=rsi_recent["Date"], y=rsi_recent["Close"],
        line=dict(color="#e0e7f0", width=1.5), name="Close"))
    fig_bb.update_layout(**PLOTLY_THEME, height=340, margin=dict(l=0,r=0,t=10,b=0),
        xaxis=dict(showgrid=False, color="#4b5a72"),
        yaxis=dict(showgrid=True, gridcolor="#131f35", color="#4b5a72", tickprefix="₹"),
        legend=dict(orientation="h", y=1.08, x=1, xanchor="right", bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified")
    st.plotly_chart(fig_bb, use_container_width=True)

    # RSI chart
    fig_rsi = go.Figure()
    fig_rsi.add_trace(go.Scatter(x=rsi_recent["Date"], y=rsi_recent["rsi_14"],
        line=dict(color="#3de8b0", width=2), name="RSI (14)",
        fill="tozeroy", fillcolor="rgba(61,232,176,0.05)"))
    fig_rsi.add_hline(y=70, line=dict(color="#ef4444", dash="dash", width=1),
        annotation_text="Overbought (70)", annotation_font=dict(color="#ef4444", size=10))
    fig_rsi.add_hline(y=30, line=dict(color="#22c55e", dash="dash", width=1),
        annotation_text="Oversold (30)", annotation_font=dict(color="#22c55e", size=10))
    fig_rsi.add_hline(y=50, line=dict(color="#4b5a72", dash="dot", width=1))
    fig_rsi.update_layout(**PLOTLY_THEME, height=220, margin=dict(l=0,r=0,t=20,b=0),
        xaxis=dict(showgrid=False, color="#4b5a72"),
        yaxis=dict(showgrid=True, gridcolor="#131f35", color="#4b5a72", range=[0,100]),
        showlegend=False, hovermode="x unified",
        title=dict(text="RSI (14-day) — Relative Strength Index", font=dict(size=12, color="#94a3b8")))
    st.plotly_chart(fig_rsi, use_container_width=True)

    curr_rsi = float(rsi_recent["rsi_14"].iloc[-1])
    curr_bb_upper = float(rsi_recent["bb_upper"].iloc[-1])
    curr_bb_lower = float(rsi_recent["bb_lower"].iloc[-1])
    curr_close    = float(rsi_recent["Close"].iloc[-1])
    rsi_signal = ("🔴 Overbought — stock may be due for a pullback" if curr_rsi > 70 else
                  ("🟢 Oversold — stock may be due for a bounce" if curr_rsi < 30 else
                   "🟡 Neutral zone — no extreme reading"))
    bb_signal  = ("📈 Trading near upper band — strong momentum but watch for reversal" if curr_close > curr_bb_upper * 0.98 else
                  ("📉 Trading near lower band — potential support or further downside" if curr_close < curr_bb_lower * 1.02 else
                   "📊 Trading inside the bands — normal range"))

    st.markdown(f"""
    <div class="analysis-body" style="padding:4px 4px 0">
      📌 <strong>RSI (Relative Strength Index)</strong> measures momentum: above 70 = overbought (too many buyers),
      below 30 = oversold (too many sellers). Current RSI: <strong style="color:#3de8b0">{curr_rsi:.1f}</strong> → {rsi_signal}.
      <br><br>
      📌 <strong>Bollinger Bands</strong> are 2 standard deviations above/below the 20-day average price.
      They expand when volatility rises and contract when calm. Current price vs bands: {bb_signal}.
      <strong>This entire indicator was computed purely in Spark SQL</strong> — no Python libraries needed, just window functions.
    </div>""", unsafe_allow_html=True)

# ─── SQL Summary Card ──────────────────────────────────────────────────────────
# st.markdown(f"""
# <div class="exec-summary" style="margin-top:28px">
#   <div class="exec-summary-title">🗄️ SQL Techniques Used — Summary for Presentation</div>
#   <div class="exec-summary-body">
#     All 10 queries run against a single Spark SQL view called <code style="color:#7c6af7">stocks</code>
#     — demonstrating a wide range of SQL concepts:
#   </div>
#   <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:18px">
#     <div style="background:var(--bg3);border:1px solid var(--border);border-radius:8px;padding:14px 16px">
#       <div style="font-family:'Fira Code',monospace;font-size:10px;color:#7c6af7;letter-spacing:.1em;margin-bottom:8px">AGGREGATION & GROUPING</div>
#       <div style="font-family:'Syne',sans-serif;font-size:13px;color:#94a3b8;line-height:1.7">
#         GROUP BY month/year/quarter/day-of-week · AVG, SUM, MAX, MIN, COUNT · STDDEV
#       </div>
#     </div>
#     <div style="background:var(--bg3);border:1px solid var(--border);border-radius:8px;padding:14px 16px">
#       <div style="font-family:'Fira Code',monospace;font-size:10px;color:#3de8b0;letter-spacing:.1em;margin-bottom:8px">WINDOW FUNCTIONS</div>
#       <div style="font-family:'Syne',sans-serif;font-size:13px;color:#94a3b8;line-height:1.7">
#         RANK · DENSE_RANK · NTILE(4) · FIRST_VALUE · LAST_VALUE · LAG · Running SUM/AVG/MAX
#       </div>
#     </div>
#     <div style="background:var(--bg3);border:1px solid var(--border);border-radius:8px;padding:14px 16px">
#       <div style="font-family:'Fira Code',monospace;font-size:10px;color:#f59e0b;letter-spacing:.1em;margin-bottom:8px">CTEs & SUBQUERIES</div>
#       <div style="font-family:'Syne',sans-serif;font-size:13px;color:#94a3b8;line-height:1.7">
#         WITH ... AS (CTE) · Scalar subqueries in CASE WHEN · Nested aggregates
#       </div>
#     </div>
#     <div style="background:var(--bg3);border:1px solid var(--border);border-radius:8px;padding:14px 16px">
#       <div style="font-family:'Fira Code',monospace;font-size:10px;color:#ef4444;letter-spacing:.1em;margin-bottom:8px">DATE & PARTITION</div>
#       <div style="font-family:'Syne',sans-serif;font-size:13px;color:#94a3b8;line-height:1.7">
#         DATE_TRUNC · YEAR() · MONTH() · QUARTER() · DAYOFWEEK() · PARTITION BY year/quarter
#       </div>
#     </div>
#   </div>
# </div>
# """, unsafe_allow_html=True)

st.markdown("""
<div class="footer">
  PySpark · Spark SQL · Gradient Boosting · Streamlit · Plotly &nbsp;|&nbsp;
  Data: yfinance (NSE: LTIM) &nbsp;|&nbsp; For educational purposes only — not financial advice
</div>""", unsafe_allow_html=True)
