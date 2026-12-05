import json
import os
import time
import urllib.request
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

# ==============================================================================
# إعداد الصفحة والتصميم الداكن المتوافق مع الجوال
# ==============================================================================
st.set_page_config(
    page_title="منصة العملات الرقمية والذهب والمؤشرات | Live Binance + MTF",
    page_icon="🪙",
    layout="wide",
    initial_sidebar_state="collapsed",
)

TRADES_FILE = "crypto_gold_trades.csv"
TRADE_COLUMNS = [
    "id",
    "symbol",
    "open_time",
    "close_time",
    "ob_zone",
    "score",
    "entry",
    "stop_loss",
    "target_1",
    "target_2",
    "exit_price",
    "status",
    "pnl_pct",
    "notes",
]

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b1120 !important;
        color: #f1f5f9 !important;
    }
    .block-container {
        direction: rtl;
        text-align: right;
        padding-top: 1.5rem !important;
    }
    h1 {
        font-size: 1.45rem !important;
        color: #f8fafc !important;
        line-height: 1.4 !important;
    }
    h2, h3, p, span, label, small, div {
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] {
        background-color: #0f172a !important;
        direction: rtl;
        text-align: right;
    }
    div[data-testid="stMetric"] {
        background-color: #111a2e !important;
        border: 1px solid #1e293b !important;
        padding: 12px 16px;
        border-radius: 12px;
    }
    div[data-testid="stMetricValue"], div[data-testid="stMetricLabel"] {
        color: #ffffff !important;
    }
    button[kind="secondary"], button[data-testid="baseButton-secondary"] {
        background-color: #1e293b !important;
        color: #f8fafc !important;
        border: 1px solid #334155 !important;
    }
    [data-baseweb="tab"] {
        color: #cbd5e1 !important;
        font-weight: 600;
    }
    .pill-green {
        background-color: #059669;
        color: #ffffff !important;
        padding: 3px 9px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 12px;
        display: inline-block;
        margin: 1px;
    }
    .pill-red {
        background-color: #dc2626;
        color: #ffffff !important;
        padding: 3px 9px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 12px;
        display: inline-block;
        margin: 1px;
    }
    .pill-gold {
        background-color: #d97706;
        color: #ffffff !important;
        padding: 3px 9px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 12px;
        display: inline-block;
        margin: 1px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🪙 منصة العملات الرقمية (مباشر Binance) والذهب والمؤشرات")


def load_trades() -> pd.DataFrame:
    if os.path.exists(TRADES_FILE):
        try:
            df = pd.read_csv(TRADES_FILE)
            for col in TRADE_COLUMNS:
                if col not in df.columns:
                    df[col] = ""
            return df[TRADE_COLUMNS]
        except Exception:
            pass
    return pd.DataFrame(columns=TRADE_COLUMNS)


def save_trades(df: pd.DataFrame) -> None:
    df.to_csv(TRADES_FILE, index=False)


def add_trade(symbol: str, ob_zone: str, score: int, entry: float, stop_loss: float, t1: float, t2: float) -> None:
    df = load_trades()
    active_same = df[(df["symbol"] == symbol) & (df["status"] == "نشطة")]
    if not active_same.empty:
        return
    new_row = {
        "id": int(time.time() * 1000),
        "symbol": symbol,
        "open_time": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "close_time": "",
        "ob_zone": ob_zone,
        "score": score,
        "entry": entry,
        "stop_loss": stop_loss,
        "target_1": t1,
        "target_2": t2,
        "exit_price": np.nan,
        "status": "نشطة",
        "pnl_pct": 0.0,
        "notes": "",
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    save_trades(df)


with st.sidebar:
    st.header("⚙️ إعدادات العملات والذهب والمؤشرات")

    default_tickers = "BTC-USD, ETH-USD, SOL-USD, XRP-USD, GC=F, SI=F, NQ=F, ES=F, YM=F"
    tickers_input = st.text_area(
        "الرموز (العملات: BTC-USD | الذهب: GC=F | ناسداك: NQ=F | S&P: ES=F)",
        value=default_tickers,
        height=110,
    )
    tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]

    ob_timeframe = st.selectbox("1️⃣ فريم تحديد الـ Order Block", options=["1h", "4h"], index=0)
    sweep_lookback = st.slider("شموع فحص سحب السيولة", min_value=3, max_value=30, value=10)
    require_htf_filter = st.checkbox("2️⃣ اشتراط إيجابية 1H أو 30m كفلتر", value=False)
    min_score = st.slider("الحد الأدنى لقوة الصفقة (%)", min_value=40, max_value=95, value=65, step=5)

    sl_buffer_pct = st.number_input("3️⃣ هامش أمان الوقف أسفل OB (%)", min_value=0.0, max_value=2.0, value=0.2, step=0.1)
    rr1 = st.number_input("الهدف الأول (قياس النجاح)", min_value=1.0, max_value=5.0, value=2.0, step=0.5)
    rr2 = st.number_input("الهدف الثاني (المرجعي)", min_value=1.5, max_value=10.0, value=3.0, step=0.5)

    auto_open_trades = st.checkbox("تسجيل الصفقات المطابقة تلقائياً", value=True)
    auto_refresh = st.checkbox("تحديث تلقائي كل 60 ثانية", value=True)
    run_scan = st.button("🔍 تحديث وفحص الآن", type="primary", use_container_width=True)


FRIENDLY_NAMES = {
    "BTC-USD": "بيتكوين (BTC)",
    "ETH-USD": "إيثيريوم (ETH)",
    "SOL-USD": "سولانا (SOL)",
    "XRP-USD": "ريبل (XRP)",
    "BNB-USD": "بينانس كوين (BNB)",
    "GC=F": "الذهب (Gold)",
    "SI=F": "الفضة (Silver)",
    "CL=F": "النفط (Oil)",
    "NQ=F": "مؤشر ناسداك (NQ)",
    "ES=F": "مؤشر S&P 500 (ES)",
    "YM=F": "مؤشر داو جونز (YM)",
}


def to_binance_symbol(symbol: str) -> str | None:
    if symbol.endswith("-USD"):
        return symbol.replace("-USD", "USDT")
    if symbol.endswith("USDT"):
        return symbol
    return None


def fetch_binance_klines(binance_sym: str, interval: str, limit: int = 120) -> pd.DataFrame:
    endpoints = [
        f"https://data-api.binance.vision/api/v3/klines?symbol={binance_sym}&interval={interval}&limit={limit}",
        f"https://api.binance.com/api/v3/klines?symbol={binance_sym}&interval={interval}&limit={limit}",
    ]
    for url in endpoints:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=6) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            if not raw:
                continue
            df = pd.DataFrame(
                raw,
                columns=[
                    "open_time", "Open", "High", "Low", "Close", "Volume",
                    "close_time", "qav", "num_trades", "tbbav", "tbqav", "ignore",
                ],
            )
            for col in ("Open", "High", "Low", "Close", "Volume"):
                df[col] = df[col].astype(float)
            df.index = pd.to_datetime(df["open_time"], unit="ms")
            return df[["Open", "High", "Low", "Close", "Volume"]]
        except Exception:
            continue
    return pd.DataFrame()


def fetch_binance_live_price(binance_sym: str) -> float | None:
    endpoints = [
        f"https://data-api.binance.vision/api/v3/ticker/price?symbol={binance_sym}",
        f"https://api.binance.com/api/v3/ticker/price?symbol={binance_sym}",
    ]
    for url in endpoints:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if "price" in data:
                val = float(data["price"])
                return round(val, 4 if val < 10 else 2)
        except Exception:
            continue
    return None


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    if df.empty:
        return df
    return df.resample(rule).agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna()


def fetch_multi_timeframe_data(symbol: str) -> tuple[dict[str, pd.DataFrame], str]:
    bsym = to_binance_symbol(symbol)
    if bsym:
        tf_list = ["4h", "1h", "30m", "15m", "5m", "3m", "1m"]
        tf_data = {tf: fetch_binance_klines(bsym, tf, limit=120) for tf in tf_list}
        if not tf_data["1m"].empty:
            return tf_data, "Binance مباشر ⚡"

    tk = yf.Ticker(symbol)
    df_1m = tk.history(period="5d", interval="1m")
    df_5m = tk.history(period="15d", interval="5m")
    df_15m = tk.history(period="30d", interval="15m")
    df_30m = tk.history(period="60d", interval="30m")
    df_1h = tk.history(period="90d", interval="1h")

    for d in (df_1m, df_5m, df_15m, df_30m, df_1h):
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)

    return {
        "4h": resample_ohlcv(df_1h, "4h"),
        "1h": df_1h,
        "30m": df_30m,
        "15m": df_15m,
        "5m": df_5m,
        "3m": resample_ohlcv(df_1m, "3min"),
        "1m": df_1m,
    }, "Yahoo Finance"


def get_live_price(symbol: str) -> float | None:
    bsym = to_binance_symbol(symbol)
    if bsym:
        p = fetch_binance_live_price(bsym)
        if p is not None:
            return p
    try:
        df = yf.Ticker(symbol).history(period="1d", interval="1m")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if not df.empty:
            val = float(df["Close"].iloc[-1])
            return round(val, 4 if val < 10 else 2)
    except Exception:
        pass
    return None


def is_candle_positive(df: pd.DataFrame) -> bool:
    if df is None or len(df) < 2:
        return False
    return float(df["Close"].iloc[-1]) > float(df["Close"].iloc[-2])


def detect_order_block_with_details(
    df: pd.DataFrame, lookback_bars: int = 80, liquidity_lookback: int = 10
) -> dict:
    empty_res = {
        "in_ob": False,
        "near_ob_alert": False,
        "ob_low": None,
        "ob_high": None,
        "fvg_pct": 0.0,
        "vol_ratio": 1.0,
        "fresh_touch": False,
    }
    if df is None or len(df) < liquidity_lookback + 5:
        return empty_res

    recent = df.tail(lookback_bars).copy()
    current_price = float(recent["Close"].iloc[-1])
    avg_vol = float(recent["Volume"].mean()) if "Volume" in recent and recent["Volume"].mean() > 0 else 1.0

    for i in range(len(recent) - 4, liquidity_lookback - 1, -1):
        c1_low = float(recent["Low"].iloc[i])
        c1_high = float(recent["High"].iloc[i])
        c1_vol = float(recent["Volume"].iloc[i]) if "Volume" in recent and recent["Volume"].iloc[i] > 0 else avg_vol
