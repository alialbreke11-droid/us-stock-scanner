import base64
import io
import json
import math
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

# ==============================================================================
# إعداد الصفحة والتصميم الداكن المتوافق مع الجوال (RTL آمن)
# ==============================================================================
st.set_page_config(
    page_title="CARLOS TERMINAL",
    page_icon="🫆",
    layout="wide",
    initial_sidebar_state="collapsed",
)

TRADES_FILE = "unicorn_trades.csv"
GITHUB_REPO_DEFAULT = "alialbreke11-droid/us-stock-scanner"

TRADE_COLUMNS = [
    "id",
    "symbol",
    "direction",
    "timeframe",
    "market_type",
    "market_align",
    "open_time",
    "close_time",
    "overlap_zone",
    "htf_confluence",
    "score",
    "entry",
    "stop_loss",
    "target_1",
    "target_2",
    "rr_ratio",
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
        font-size: 1.4rem !important;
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
    .pill-purple {
        background-color: #7c3aed;
        color: #ffffff !important;
        padding: 3px 9px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 12px;
        display: inline-block;
        margin: 1px;
    }
    .pill-neutral {
        background-color: #475569;
        color: #e2e8f0 !important;
        padding: 3px 9px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 12px;
        display: inline-block;
        margin: 1px;
    }
    .unicorn-card {
        background-color: #111a2e;
        border: 1px solid #1e293b;
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🫆 CARLOS TERMINAL")


# ==============================================================================
# التخزين الدائم في GitHub (عبر GITHUB_TOKEN في Streamlit Secrets)
# ==============================================================================
def _get_gh_config():
    try:
        token = st.secrets.get("GITHUB_TOKEN", "")
        repo = st.secrets.get("GITHUB_REPO", GITHUB_REPO_DEFAULT)
        return str(token).strip(), str(repo).strip()
    except Exception:
        return "", GITHUB_REPO_DEFAULT


def _gh_read_csv(filename: str) -> tuple[pd.DataFrame | None, str | None]:
    token, repo = _get_gh_config()
    if not token:
        return None, None
    url = f"https://api.github.com/repos/{repo}/contents/{filename}"
    try:
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "User-Agent": "Streamlit-Unicorn-Scanner",
            },
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = base64.b64decode(data["content"]).decode("utf-8-sig")
        return pd.read_csv(io.StringIO(content)), data.get("sha")
    except Exception:
        return None, None


def _gh_write_csv(df: pd.DataFrame, filename: str) -> None:
    token, repo = _get_gh_config()
    if not token:
        return
    url = f"https://api.github.com/repos/{repo}/contents/{filename}"
    sha = None
    try:
        req_get = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "User-Agent": "Streamlit-Unicorn-Scanner",
            },
        )
        with urllib.request.urlopen(req_get, timeout=6) as resp:
            sha = json.loads(resp.read().decode("utf-8")).get("sha")
    except Exception:
        pass

    csv_b64 = base64.b64encode(df.to_csv(index=False).encode("utf-8-sig")).decode("ascii")
    payload = {"message": f"Update {filename}", "content": csv_b64, "branch": "main"}
    if sha:
        payload["sha"] = sha
    try:
        req_put = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            method="PUT",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
                "User-Agent": "Streamlit-Unicorn-Scanner",
            },
        )
        urllib.request.urlopen(req_put, timeout=8).close()
    except Exception:
        pass


def classify_market_type(symbol: str) -> str:
    s = str(symbol).upper().strip()
    if s.endswith("-USD") and "=" not in s:
        return "عملات"
    if "=" in s or s.endswith("!"):
        return "فيوتشر"
    return "أسهم"


def classify_market_alignment(direction: str, regime: dict | None) -> str:
    if not regime:
        return "محايد 🟡"
    pct = int(regime.get("buy_pct", 50))
    if 46 <= pct <= 54:
        return "محايد 🟡"
    if (direction == "شراء" and pct >= 55) or (direction == "بيع" and pct <= 45):
        return "مع الاتجاه 🟢"
    return "عكس الاتجاه 🔴"


def load_trades() -> pd.DataFrame:
    df, _ = _gh_read_csv(TRADES_FILE)
    if df is None and os.path.exists(TRADES_FILE):
        try:
            df = pd.read_csv(TRADES_FILE)
        except Exception:
            df = None
    if df is None:
        return pd.DataFrame(columns=TRADE_COLUMNS)

    for col in TRADE_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    str_cols = ("symbol", "direction", "timeframe", "market_type", "market_align", "open_time", "close_time", "overlap_zone", "htf_confluence", "status", "notes")
    for col in str_cols:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)

    num_cols = ("entry", "stop_loss", "target_1", "target_2", "rr_ratio", "exit_price", "pnl_pct")
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    if "score" in df.columns:
        df["score"] = pd.to_numeric(df["score"], errors="coerce").fillna(0).astype(int)

    df["market_type"] = df.apply(
        lambda r: r["market_type"] if str(r["market_type"]).strip() else classify_market_type(str(r["symbol"])),
        axis=1,
    )
    df["market_align"] = df["market_align"].replace("", "غير مصنف")
    return df[TRADE_COLUMNS]


def save_trades(df: pd.DataFrame) -> None:
    df.to_csv(TRADES_FILE, index=False)
    _gh_write_csv(df, TRADES_FILE)


def add_trade(
    symbol: str,
    direction: str,
    timeframe: str,
    overlap_zone: str,
    htf_confluence: str,
    score: int,
    entry: float,
    sl: float,
    t1: float,
    t2: float,
    rr: float,
    market_align: str = "غير مصنف",
    initial_status: str = "نشطة",
) -> None:
    if direction == "شراء" and not (sl < entry < t1):
        return
    if direction == "بيع" and not (t1 < entry < sl):
        return

    df = load_trades()
    # 1) منع تسجيل نفس الصفقة النشطة/المعلقة
    active_same = df[
        (df["symbol"] == symbol)
        & (df["direction"] == direction)
        & (df["status"].isin(["نشطة", "بانتظار الدخول ⏳"]))
    ]
    if not active_same.empty:
        return
    # 2) منع تكرار نفس منطقة التداخل نهائياً (حتى لو أُغلقت بوقف أو هدف)
    same_zone = df[
        (df["symbol"] == symbol)
        & (df["direction"] == direction)
        & (df["overlap_zone"].astype(str).str.strip() == str(overlap_zone).strip())
    ]
    if not same_zone.empty:
        return
    # 3) فترة تهدئة 12 ساعة بعد ضرب الوقف لنفس الرمز والاتجاه
    sl_recent = df[
        (df["symbol"] == symbol)
        & (df["direction"] == direction)
        & (df["status"].astype(str).str.contains("وقف", na=False))
    ]
    if not sl_recent.empty:
        sl_dts = pd.to_datetime(sl_recent["close_time"], errors="coerce").dropna()
        if not sl_dts.empty and (datetime.now() - sl_dts.max()) < timedelta(hours=12):
            return

    new_row = {
        "id": int(time.time() * 1000),
        "symbol": symbol,
        "direction": direction,
        "timeframe": timeframe,
        "market_type": classify_market_type(symbol),
        "market_align": market_align,
        "open_time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "close_time": "",
        "overlap_zone": overlap_zone,
        "htf_confluence": htf_confluence,
        "score": int(score),
        "entry": float(entry),
        "stop_loss": float(sl),
        "target_1": float(t1),
        "target_2": float(t2),
        "rr_ratio": float(rr),
        "exit_price": np.nan,
        "status": initial_status,
        "pnl_pct": 0.0,
        "notes": "",
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    save_trades(df)


# ==============================================================================
# جلب البيانات (Binance مباشر للعملات الرقمية + yfinance للأسهم والذهب والمؤشرات)
# ==============================================================================
TV_SYMBOL_MAP = {
    "ES1!": "ES=F",
    "MES1!": "ES=F",
    "NQ1!": "NQ=F",
    "MNQ1!": "NQ=F",
    "CL1!": "CL=F",
    "MCL1!": "CL=F",
    "YM1!": "YM=F",
    "GC1!": "GC=F",
    "MGC1!": "GC=F",
    "SI1!": "SI=F",
    "MBT1!": "BTC-USD",
    "MET1!": "ETH-USD",
}


def normalize_symbol(symbol: str) -> str:
    s = symbol.upper().strip()
    return TV_SYMBOL_MAP.get(s, s)


def _get_telegram_config() -> tuple[str, str]:
    try:
        bot_token = str(st.secrets.get("TELEGRAM_BOT_TOKEN", "")).strip()
        chat_id = str(st.secrets.get("TELEGRAM_CHAT_ID", "")).strip()
        return bot_token, chat_id
    except Exception:
        return "", ""


def send_telegram_message_detail(text: str) -> tuple[bool, str]:
    bot_token, chat_id = _get_telegram_config()
    if not bot_token or not chat_id:
        return False, "TELEGRAM_BOT_TOKEN أو TELEGRAM_CHAT_ID فارغ في Secrets"
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {"chat_id": chat_id, "text": text, "parse_mode": "HTML"}
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json", "User-Agent": "Streamlit-Unicorn-Scanner"},
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            return (resp.status == 200), f"HTTP {resp.status}"
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8")
        except Exception:
            body = str(e)
        return False, f"HTTP {e.code}: {body}"
    except Exception as e:
        return False, str(e)


def send_telegram_message(text: str) -> bool:
    ok, _ = send_telegram_message_detail(text)
    return ok


def format_unicorn_telegram_alert(item: dict, regime: dict | None = None) -> str:
    fmt = ".4f" if item["entry"] < 10 else ".2f"
    cur_p = item.get("current_price", item["entry"])
    dir_icon = "🟢 شراء (Bullish Unicorn)" if item["direction"] == "شراء" else "🔴 بيع (Bearish Unicorn)"
    grade = "A+" if item["score"] >= 80 else ("B" if item["score"] >= 65 else "C")
    regime_line = ""
    if regime:
        regime_line = f"\n🧭 حالة السوق: {regime['verdict']} ({regime['buy_pct']}%) | GEX: {regime['gex']['label']}"
    return (
        f"🫆 <b>CARLOS TERMINAL</b>\n"
        f"📌 <b>{item['symbol']}</b> ({item['timeframe']}) — {dir_icon}\n"
        f"💵 السعر الآن: <code>{cur_p:{fmt}}</code>\n"
        f"⭐ التقييم: <b>{item['score']}% ({grade})</b> | {item['entry_state']}\n"
        f"📥 الدخول (Entry): <code>{item['entry']:{fmt}}</code>\n"
        f"🛑 الوقف (SL): <code>{item['stop_loss']:{fmt}}</code>\n"
        f"✅ هدف 1: <code>{item['target_1']:{fmt}}</code> | هدف 2: <code>{item['target_2']:{fmt}}</code>\n"
        f"⚖️ العائد/المخاطرة: <b>1:{item['rr_ratio']}</b>"
        f"{regime_line}"
    )


def _get_alpaca_config() -> tuple[str, str]:
    try:
        key = str(st.secrets.get("ALPACA_API_KEY", "")).strip()
        sec = str(st.secrets.get("ALPACA_SECRET_KEY", "")).strip()
        return key, sec
    except Exception:
        return "", ""


def is_us_equity_symbol(symbol: str) -> bool:
    s = symbol.upper().strip()
    return not (s.endswith("-USD") or "=" in s or s.startswith("^") or s in ("SPX", "NDX"))


def _fetch_alpaca_bars(symbol: str, interval: str, days_back: int = 20, limit: int = 300) -> pd.DataFrame:
    key, sec = _get_alpaca_config()
    if not key or not sec:
        return pd.DataFrame()
    tf_map = {"1m": "1Min", "5m": "5Min", "15m": "15Min", "1h": "1Hour", "4h": "4Hour", "1d": "1Day"}
    a_tf = tf_map.get(interval)
    if not a_tf:
        return pd.DataFrame()
    start_iso = (datetime.utcnow() - timedelta(days=days_back)).strftime("%Y-%m-%dT%H:%M:%SZ")
    url = (
        f"https://data.alpaca.markets/v2/stocks/{symbol.upper().strip()}/bars"
        f"?timeframe={a_tf}&start={start_iso}&limit={limit}&feed=iex&adjustment=raw&sort=desc"
    )
    try:
        req = urllib.request.Request(
            url,
            headers={
                "APCA-API-KEY-ID": key,
                "APCA-API-SECRET-KEY": sec,
                "User-Agent": "Streamlit-Unicorn-Scanner",
            },
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        bars = data.get("bars") or []
        if not bars:
            return pd.DataFrame()
        df = pd.DataFrame(bars)
        df.index = pd.to_datetime(df["t"], utc=True)
        df = df.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
        for col in ("Open", "High", "Low", "Close", "Volume"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df[["Open", "High", "Low", "Close", "Volume"]].dropna().iloc[::-1]
    except Exception:
        return pd.DataFrame()


def is_crypto_symbol(symbol: str) -> bool:
    s = symbol.upper().strip()
    return s.endswith("-USD") and "=" not in s


def _fetch_binance_klines(symbol: str, interval: str, limit: int = 250) -> pd.DataFrame:
    pair = symbol.upper().replace("-USD", "USDT")
    interval_map = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1h", "4h": "4h", "1d": "1d"}
    b_int = interval_map.get(interval, interval)
    endpoints = [
        f"https://data-api.binance.vision/api/v3/klines?symbol={pair}&interval={b_int}&limit={limit}",
        f"https://api.binance.com/api/v3/klines?symbol={pair}&interval={b_int}&limit={limit}",
    ]
    for url in endpoints:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=4) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            if not raw:
                continue
            df = pd.DataFrame(
                raw,
                columns=[
                    "open_time", "Open", "High", "Low", "Close", "Volume",
                    "close_time", "qav", "trades", "tbbav", "tbqav", "ignore",
                ],
            )
            df.index = pd.to_datetime(df["open_time"], unit="ms", utc=True)
            for col in ("Open", "High", "Low", "Close", "Volume"):
                df[col] = pd.to_numeric(df[col], errors="coerce")
            return df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        except Exception:
            continue
    return pd.DataFrame()


def fetch_ohlcv(symbol: str, interval: str, period: str = "10d") -> pd.DataFrame:
    if is_crypto_symbol(symbol):
        limit = 300 if interval in ("5m", "15m", "1m") else 200
        df = _fetch_binance_klines(symbol, interval, limit=limit)
        if not df.empty:
            return df

    if is_us_equity_symbol(symbol):
        days_back = 5 if interval == "1m" else (25 if interval in ("5m", "15m") else (90 if interval in ("1h", "4h") else 240))
        df = _fetch_alpaca_bars(symbol, interval, days_back=days_back, limit=350)
        if not df.empty:
            return df

    try:
        yf_interval = interval
        yf_period = period
        if interval == "4h":
            yf_interval = "1h"
            yf_period = "60d"
        s_up = symbol.upper().strip()
        yf_sym = "^GSPC" if s_up in ("SPX", "^SPX") else ("^NDX" if s_up in ("NDX", "^NDX") else symbol)
        df = yf.download(yf_sym, period=yf_period, interval=yf_interval, progress=False, auto_adjust=False, threads=False, timeout=8)
        if df is None or df.empty:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        if interval == "4h" and not df.empty:
            df = (
                df.resample("4h")
                .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
                .dropna()
            )
        return df
    except Exception:
        return pd.DataFrame()


def fetch_top_5_us_stock_gainers() -> list[tuple[str, float]]:
    # 1. Alpaca Movers Screener (باستخدام مفاتيح Alpaca المفعلة)
    key, sec = _get_alpaca_config()
    if key and sec:
        try:
            url = "https://data.alpaca.markets/v1beta1/screener/stocks/movers?top=15"
            req = urllib.request.Request(
                url,
                headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec, "User-Agent": "Carlos-Terminal"},
            )
            with urllib.request.urlopen(req, timeout=6) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            out = []
            for item in data.get("gainers", []):
                sym = str(item.get("symbol", "")).strip().upper()
                price = float(item.get("price", 0) or 0)
                pct = float(item.get("percent_change", 0) or 0)
                if sym and sym.isalpha() and price >= 5.0 and pct > 0:
                    out.append((sym, round(pct, 2)))
                if len(out) >= 5:
                    break
            if out:
                return out
        except Exception:
            pass

    # 2. Yahoo Finance Day Gainers Fallback
    try:
        url = "https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved?scrIds=day_gainers&count=15"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        quotes = data.get("finance", {}).get("result", [{}])[0].get("quotes", [])
        out = []
        for q in quotes:
            sym = str(q.get("symbol", "")).strip().upper()
            price = float(q.get("regularMarketPrice", 0) or 0)
            pct = float(q.get("regularMarketChangePercent", 0) or 0)
            if sym and sym.isalpha() and price >= 5.0 and pct > 0:
                out.append((sym, round(pct, 2)))
            if len(out) >= 5:
                break
        return out
    except Exception:
        return []


# ==============================================================================
# منطق نموذج اليونيكورن (Sweep + MSS + Breaker + FVG Overlap)
# ==============================================================================
def _find_swing_lows(df: pd.DataFrame, wing: int = 3) -> list[int]:
    lows = df["Low"].values
    res = []
    for i in range(wing, len(df) - wing):
        if lows[i] == min(lows[i - wing : i + wing + 1]):
            res.append(i)
    return res


def _find_swing_highs(df: pd.DataFrame, wing: int = 3) -> list[int]:
    highs = df["High"].values
    res = []
    for i in range(wing, len(df) - wing):
        if highs[i] == max(highs[i - wing : i + wing + 1]):
            res.append(i)
    return res


def check_htf_confluence(htf_df: pd.DataFrame, price: float, direction: str) -> tuple[bool, str]:
    """التحقق من وجود منطقة طلب/عرض أو سحب سيولة على الفريم الأعلى (4h أو 1D)."""
    if htf_df is None or len(htf_df) < 15:
        return False, "غير متاح"

    recent = htf_df.iloc[-30:]
    # البحث عن FVG أو Order Block قريب على الفريم الأعلى في نفس اتجاه الصفقة
    for i in range(len(recent) - 1, 2, -1):
        if direction == "شراء":
            # FVG شرائي أو منطقة طلب قريبة
            if recent["Low"].iloc[i] > recent["High"].iloc[i - 2]:
                zone_low = float(recent["High"].iloc[i - 2])
                zone_high = float(recent["Low"].iloc[i])
                if zone_low * 0.985 <= price <= zone_high * 1.02:
                    return True, "منطقة طلب/فجوة FVG على الفريم الأعلى"
            # أو سحب قاع حديث على الفريم الأعلى والارتداد منه
            prev_low = float(recent["Low"].iloc[max(0, i - 6) : i].min())
            if recent["Low"].iloc[i] < prev_low and recent["Close"].iloc[i] > prev_low:
                if abs(price - prev_low) / max(price, 1e-9) <= 0.03:
                    return True, "سحب سيولة قاع على الفريم الأعلى"
        else:
            if recent["High"].iloc[i] < recent["Low"].iloc[i - 2]:
                zone_low = float(recent["High"].iloc[i])
                zone_high = float(recent["Low"].iloc[i - 2])
                if zone_low * 0.98 <= price <= zone_high * 1.015:
                    return True, "منطقة عرض/فجوة FVG على الفريم الأعلى"
            prev_high = float(recent["High"].iloc[max(0, i - 6) : i].max())
            if recent["High"].iloc[i] > prev_high and recent["Close"].iloc[i] < prev_high:
                if abs(price - prev_high) / max(price, 1e-9) <= 0.03:
                    return True, "سحب سيولة قمة على الفريم الأعلى"

    return False, "خارج منطقة الفريم الأعلى"


def _htf_opposing_liquidity(htf_df: pd.DataFrame, price: float, direction: str) -> float | None:
    if htf_df is None or len(htf_df) < 10:
        return None
    recent = htf_df.iloc[-40:]
    if direction == "شراء":
        highs = [float(h) for h in recent["High"].values if h > price * 1.003]
        return min(highs) if highs else float(recent["High"].max())
    else:
        lows = [float(l) for l in recent["Low"].values if l < price * 0.997]
        return max(lows) if lows else float(recent["Low"].min())


def detect_unicorn_setup(
    df: pd.DataFrame,
    htf_df: pd.DataFrame,
    direction: str,
    use_midpoint_entry: bool = False,
    strict_first_test: bool = True,
) -> dict | None:
    """
    يكتشف نموذج اليونيكورن (Sweep + MSS + Breaker + FVG Overlap) في الاتجاه المطلوب.
    """
    if df is None or len(df) < 40:
        return None

    work = df.iloc[-120:].copy()
    opens = work["Open"].values
    highs = work["High"].values
    lows = work["Low"].values
    closes = work["Close"].values
    n = len(work)
    current_price = float(closes[-1])

    swing_lows = _find_swing_lows(work, wing=3)
    swing_highs = _find_swing_highs(work, wing=3)

    best_setup = None

    if direction == "شراء":
        # نفحص القيعان المكسورة حديثاً (آخر 50 شمعة)
        for sw_idx in reversed(swing_lows):
            if sw_idx < 6 or sw_idx > n - 8:
                continue
            prev_low = float(lows[sw_idx])

            # 1. البحث عن سحب السيولة بعد القاع السابق
            sweep_idx = None
            sweep_low = prev_low
            for j in range(sw_idx + 2, min(n - 4, sw_idx + 30)):
                if lows[j] < prev_low:
                    # تحديث أعمق نقطة في السحب قبل الارتداد
                    local_end = min(n - 3, j + 5)
                    sub_min_rel = int(np.argmin(lows[j:local_end]))
                    sweep_idx = j + sub_min_rel
                    sweep_low = float(lows[sweep_idx])
                    break

            if sweep_idx is None:
                continue

            # 2. القمة المفصلية (آخر قمة واضحة قبل كسر القاع)
            pivot_slice = highs[sw_idx : sweep_idx]
            if len(pivot_slice) < 2:
                continue
            pivot_rel = int(np.argmax(pivot_slice))
            pivot_idx = sw_idx + pivot_rel
            pivot_high = float(highs[pivot_idx])
            if sweep_idx - pivot_idx < 2:
                continue

            # 3. MSS + Displacement: كسر القمة المفصلية بإغلاق قوي بعد القاع المسحوب
            mss_idx = None
            for k in range(sweep_idx + 1, min(n - 1, sweep_idx + 20)):
                if closes[k] > pivot_high:
                    mss_idx = k
                    break
            if mss_idx is None:
                continue

            # قياس قوة الانزياح (Displacement)
            leg_o = opens[sweep_idx + 1 : mss_idx + 1]
            leg_c = closes[sweep_idx + 1 : mss_idx + 1]
            leg_h = highs[sweep_idx + 1 : mss_idx + 1]
            leg_l = lows[sweep_idx + 1 : mss_idx + 1]
            ranges = np.maximum(leg_h - leg_l, 1e-9)
            body_ratios = np.abs(leg_c - leg_o) / ranges
            bull_candles = int(np.sum(leg_c > leg_o))
            avg_body_ratio = float(np.mean(body_ratios)) if len(body_ratios) > 0 else 0.0
            if avg_body_ratio < 0.42 or bull_candles == 0:
                continue

            # 4a. Bullish Breaker Block: آخر شمعة صاعدة في الساق الهابطة (بين pivot_idx و sweep_idx)
            breaker_idx = None
            for b in range(sweep_idx - 1, pivot_idx - 1, -1):
                if closes[b] > opens[b]:
                    breaker_idx = b
                    break
            if breaker_idx is None:
                continue
            breaker_low = float(lows[breaker_idx])
            breaker_high = float(highs[breaker_idx])

            # 4b. Bullish FVG في موجة الصعود (MSS)
            fvg_found = None
            search_end = min(n, mss_idx + 3)
            for f in range(max(2, sweep_idx + 2), search_end):
                if lows[f] > highs[f - 2]:
                    f_low = float(highs[f - 2])
                    f_high = float(lows[f])
                    o_low = max(f_low, breaker_low)
                    o_high = min(f_high, breaker_high)
                    if o_low <= o_high:
                        fvg_found = (f, f_low, f_high, o_low, o_high)
                        break

            if fvg_found is None:
                continue

            fvg_idx, fvg_low, fvg_high, overlap_low, overlap_high = fvg_found

            # التأكد أن السعر الحالي لم يكسر منطقة البريكر أو القاع المسحوب هبوطاً
            if np.min(closes[fvg_idx + 1 :]) < breaker_low * 0.997 if fvg_idx + 1 < n else False:
                continue
            if current_price < breaker_low * 0.998:
                continue

            # 5. شرط الاختبار الأول فقط (First Retest)
            # نحسب عدد المرات التي دخل فيها السعر منطقة التداخل ثم غادرها صعوداً بعد تشكيل الفجوة
            touch_bounces = 0
            in_zone = False
            for t in range(fvg_idx + 1, n - 1):
                if lows[t] <= overlap_high and highs[t] >= overlap_low:
                    in_zone = True
                elif in_zone and closes[t] > overlap_high * 1.001:
                    touch_bounces += 1
                    in_zone = False

            if strict_first_test and touch_bounces >= 1:
                continue

            # حساب الدخول، الوقف، والأهداف
            entry_price = (overlap_low + overlap_high) / 2.0 if use_midpoint_entry else overlap_high
            # لا معنى لصفقة شراء سعرها الحالي أقل بكثير من الوقف أو تجاوز الهدف بالفعل
            stop_loss = min(breaker_low, sweep_low) if (entry_price - sweep_low) <= (entry_price - breaker_low) * 1.35 else breaker_low
            stop_loss = stop_loss * 0.9985
            if stop_loss >= entry_price:
                continue

            # الهدف الأول: أقرب سيولة مقابلة واضحة (قمة سابقة واضحة أو 1:2 كحد أدنى)
            opposing_highs = [float(highs[h]) for h in swing_highs if h < pivot_idx and highs[h] > entry_price * 1.004]
            nearest_liq = min(opposing_highs) if opposing_highs else float(max(highs[mss_idx], pivot_high * 1.005))
            risk = entry_price - stop_loss
            min_t1 = entry_price + 2.0 * risk
            target_1 = max(nearest_liq, min_t1)

            htf_liq = _htf_opposing_liquidity(htf_df, entry_price, "شراء")
            target_2 = max(target_1 * 1.01, htf_liq) if htf_liq and htf_liq > target_1 else max(target_1 * 1.015, entry_price + 3.0 * risk)
            if fvg_idx + 1 < n and float(np.max(highs[fvg_idx + 1 :])) >= target_1:
                continue
            if abs((current_price - overlap_high) / entry_price) * 100 > 5.0:
                continue
            rr_ratio = round((target_1 - entry_price) / risk, 2)

            # التحقق من حالة السعر مقارنة بمنطقة الدخول
            dist_pct = ((current_price - overlap_high) / entry_price) * 100
            if overlap_low <= current_price <= overlap_high * 1.003:
                entry_state = "🎯 داخل منطقة التداخل الآن"
            elif current_price > overlap_high and dist_pct <= 2.2:
                entry_state = f"⏳ بانتظار العودة للاختبار (+{dist_pct:.2f}%)"
            elif current_price > overlap_high:
                entry_state = f"🚀 بعيد عن المنطقة (+{dist_pct:.2f}%)"
            else:
                entry_state = "⚠️ عند الحد السفلي للمنطقة"

            htf_ok, htf_note = check_htf_confluence(htf_df, overlap_low, "شراء")

            # التقييم 0 - 100%
            score = 45  # اكتمال Sweep + MSS + Breaker + FVG
            disp_pts = 20 if avg_body_ratio >= 0.62 else (14 if avg_body_ratio >= 0.50 else 8)
            htf_pts = 20 if htf_ok else 0
            first_test_pts = 15 if touch_bounces == 0 else 5
            score += disp_pts + htf_pts + first_test_pts

            best_setup = {
                "direction": "شراء",
                "current_price": current_price,
                "sweep_level": prev_low,
                "pivot_level": pivot_high,
                "breaker_zone": (breaker_low, breaker_high),
                "fvg_zone": (fvg_low, fvg_high),
                "overlap_zone": (overlap_low, overlap_high),
                "entry": entry_price,
                "stop_loss": stop_loss,
                "target_1": target_1,
                "target_2": target_2,
                "rr_ratio": rr_ratio,
                "displacement_pct": round(avg_body_ratio * 100, 1),
                "htf_ok": htf_ok,
                "htf_note": htf_note,
                "first_test": touch_bounces == 0,
                "entry_state": entry_state,
                "dist_pct": round(abs(dist_pct), 2),
                "score": min(100, score),
            }
            break

    else:
        # حالة البيع (Bearish Unicorn)
        for sw_idx in reversed(swing_highs):
            if sw_idx < 6 or sw_idx > n - 8:
                continue
            prev_high = float(highs[sw_idx])

            sweep_idx = None
            sweep_high = prev_high
            for j in range(sw_idx + 2, min(n - 4, sw_idx + 30)):
                if highs[j] > prev_high:
                    local_end = min(n - 3, j + 5)
                    sub_max_rel = int(np.argmax(highs[j:local_end]))
                    sweep_idx = j + sub_max_rel
                    sweep_high = float(highs[sweep_idx])
                    break

            if sweep_idx is None:
                continue

            pivot_slice = lows[sw_idx : sweep_idx]
            if len(pivot_slice) < 2:
                continue
            pivot_rel = int(np.argmin(pivot_slice))
            pivot_idx = sw_idx + pivot_rel
            pivot_low = float(lows[pivot_idx])
            if sweep_idx - pivot_idx < 2:
                continue

            mss_idx = None
            for k in range(sweep_idx + 1, min(n - 1, sweep_idx + 20)):
                if closes[k] < pivot_low:
                    mss_idx = k
                    break
            if mss_idx is None:
                continue

            leg_o = opens[sweep_idx + 1 : mss_idx + 1]
            leg_c = closes[sweep_idx + 1 : mss_idx + 1]
            leg_h = highs[sweep_idx + 1 : mss_idx + 1]
            leg_l = lows[sweep_idx + 1 : mss_idx + 1]
            ranges = np.maximum(leg_h - leg_l, 1e-9)
            body_ratios = np.abs(leg_c - leg_o) / ranges
            bear_candles = int(np.sum(leg_c < leg_o))
            avg_body_ratio = float(np.mean(body_ratios)) if len(body_ratios) > 0 else 0.0
            if avg_body_ratio < 0.42 or bear_candles == 0:
                continue

            # Bearish Breaker Block: آخر شمعة هابطة في الساق الصاعدة قبل السحب
            breaker_idx = None
            for b in range(sweep_idx - 1, pivot_idx - 1, -1):
                if closes[b] < opens[b]:
                    breaker_idx = b
                    break
            if breaker_idx is None:
                continue
            breaker_low = float(lows[breaker_idx])
            breaker_high = float(highs[breaker_idx])

            # Bearish FVG في موجة الهبوط (MSS)
            fvg_found = None
            search_end = min(n, mss_idx + 3)
            for f in range(max(2, sweep_idx + 2), search_end):
                if highs[f] < lows[f - 2]:
                    f_low = float(highs[f])
                    f_high = float(lows[f - 2])
                    o_low = max(f_low, breaker_low)
                    o_high = min(f_high, breaker_high)
                    if o_low <= o_high:
                        fvg_found = (f, f_low, f_high, o_low, o_high)
                        break

            if fvg_found is None:
                continue

            fvg_idx, fvg_low, fvg_high, overlap_low, overlap_high = fvg_found

            if np.max(closes[fvg_idx + 1 :]) > breaker_high * 1.003 if fvg_idx + 1 < n else False:
                continue
            if current_price > breaker_high * 1.002:
                continue

            touch_bounces = 0
            in_zone = False
            for t in range(fvg_idx + 1, n - 1):
                if lows[t] <= overlap_high and highs[t] >= overlap_low:
                    in_zone = True
                elif in_zone and closes[t] < overlap_low * 0.999:
                    touch_bounces += 1
                    in_zone = False

            if strict_first_test and touch_bounces >= 1:
                continue

            entry_price = (overlap_low + overlap_high) / 2.0 if use_midpoint_entry else overlap_low
            stop_loss = max(breaker_high, sweep_high) if (sweep_high - entry_price) <= (breaker_high - entry_price) * 1.35 else breaker_high
            stop_loss = stop_loss * 1.0015
            if stop_loss <= entry_price:
                continue

            opposing_lows = [float(lows[l]) for l in swing_lows if l < pivot_idx and lows[l] < entry_price * 0.996]
            nearest_liq = max(opposing_lows) if opposing_lows else float(min(lows[mss_idx], pivot_low * 0.995))
            risk = stop_loss - entry_price
            min_t1 = entry_price - 2.0 * risk
            target_1 = min(nearest_liq, min_t1)

            htf_liq = _htf_opposing_liquidity(htf_df, entry_price, "بيع")
            target_2 = min(target_1 * 0.99, htf_liq) if htf_liq and htf_liq < target_1 else min(target_1 * 0.985, entry_price - 3.0 * risk)
            if fvg_idx + 1 < n and float(np.min(lows[fvg_idx + 1 :])) <= target_1:
                continue
            if abs((overlap_low - current_price) / entry_price) * 100 > 5.0:
                continue
            rr_ratio = round((entry_price - target_1) / risk, 2)

            dist_pct = ((overlap_low - current_price) / entry_price) * 100
            if overlap_low * 0.997 <= current_price <= overlap_high:
                entry_state = "🎯 داخل منطقة التداخل الآن"
            elif current_price < overlap_low and dist_pct <= 2.2:
                entry_state = f"⏳ بانتظار الارتداد للاختبار (-{dist_pct:.2f}%)"
            elif current_price < overlap_low:
                entry_state = f"📉 بعيد عن المنطقة (-{dist_pct:.2f}%)"
            else:
                entry_state = "⚠️ عند الحد العلوي للمنطقة"

            htf_ok, htf_note = check_htf_confluence(htf_df, overlap_high, "بيع")

            score = 45
            disp_pts = 20 if avg_body_ratio >= 0.62 else (14 if avg_body_ratio >= 0.50 else 8)
            htf_pts = 20 if htf_ok else 0
            first_test_pts = 15 if touch_bounces == 0 else 5
            score += disp_pts + htf_pts + first_test_pts

            best_setup = {
                "direction": "بيع",
                "current_price": current_price,
                "sweep_level": prev_high,
                "pivot_level": pivot_low,
                "breaker_zone": (breaker_low, breaker_high),
                "fvg_zone": (fvg_low, fvg_high),
                "overlap_zone": (overlap_low, overlap_high),
                "entry": entry_price,
                "stop_loss": stop_loss,
                "target_1": target_1,
                "target_2": target_2,
                "rr_ratio": rr_ratio,
                "displacement_pct": round(avg_body_ratio * 100, 1),
                "htf_ok": htf_ok,
                "htf_note": htf_note,
                "first_test": touch_bounces == 0,
                "entry_state": entry_state,
                "dist_pct": round(abs(dist_pct), 2),
                "score": min(100, score),
            }
            break

    return best_setup


def scan_symbol(
    symbol: str,
    exec_tf: str,
    htf_tf: str,
    direction_mode: str,
    use_midpoint_entry: bool,
    strict_first_test: bool,
) -> list[dict]:
    orig_symbol = symbol.upper().strip()
    symbol = normalize_symbol(orig_symbol)
    # نفس بيانات الاختبار التاريخي: شموع مغلقة والجلسة الرسمية فقط
    df = fetch_history(symbol, exec_tf, 59, feeds=("iex",))
    if df.empty or len(df) < 40:
        return []
    htf_df = closed_htf(make_htf(df, htf_tf), htf_tf, df.index[-1] + pd.Timedelta(minutes=TF_MINUTES[exec_tf]))

    directions = ["شراء", "بيع"] if direction_mode == "شراء + بيع" else (["شراء"] if direction_mode == "شراء فقط" else ["بيع"])
    found = []
    for d in directions:
        res = detect_unicorn_setup(
            df=df,
            htf_df=htf_df,
            direction=d,
            use_midpoint_entry=use_midpoint_entry,
            strict_first_test=strict_first_test,
        )
        if res:
            res["symbol"] = orig_symbol if orig_symbol == symbol else f"{orig_symbol} ({symbol})"
            res["timeframe"] = exec_tf
            found.append(res)
    return found


# ==============================================================================
# بيانات تاريخية + شموع مغلقة + منطق تنفيذ موحد (للمتابعة والاختبار التاريخي)
# ==============================================================================
TF_MINUTES = {"5m": 5, "15m": 15}
HTF_RULE = {"4h": "4h", "1d": "1D"}


def is_us_market(symbol: str) -> bool:
    s = symbol.upper().strip()
    return s in ("SPX", "NDX", "^SPX", "^NDX") or is_us_equity_symbol(s)


def clean_bars(df: pd.DataFrame, symbol: str, interval: str) -> pd.DataFrame:
    """توقيت UTC، الجلسة الرسمية فقط للأسهم، وبدون الشمعة التي لم تغلق."""
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    idx = pd.DatetimeIndex(df.index)
    idx = idx.tz_localize("America/New_York") if idx.tz is None else idx
    df.index = idx.tz_convert("UTC")
    df = df[~df.index.duplicated()].sort_index()
    if is_us_market(symbol):
        ny = df.index.tz_convert("America/New_York")
        minutes = ny.hour * 60 + ny.minute
        df = df[(minutes >= 570) & (minutes < 960)]
    now = pd.Timestamp.now(tz="UTC")
    return df[df.index + pd.Timedelta(minutes=TF_MINUTES[interval]) <= now]


def _alpaca_history(symbol: str, interval: str, start: datetime, feed: str) -> pd.DataFrame:
    key, sec = _get_alpaca_config()
    if not key or not sec:
        return pd.DataFrame()
    tf = {"5m": "5Min", "15m": "15Min"}[interval]
    base = (
        f"https://data.alpaca.markets/v2/stocks/{symbol}/bars?timeframe={tf}"
        f"&start={start.strftime('%Y-%m-%dT%H:%M:%SZ')}&limit=10000&feed={feed}&adjustment=split&sort=asc"
    )
    if feed == "sip":
        # البيانات الشاملة متاحة مجاناً بتأخير، لذلك نطلب ما قبل 16 دقيقة
        end = datetime.now(timezone.utc) - timedelta(minutes=16)
        base += f"&end={end.strftime('%Y-%m-%dT%H:%M:%SZ')}"
    bars, token = [], None
    try:
        for _ in range(60):
            url = base + (f"&page_token={token}" if token else "")
            req = urllib.request.Request(url, headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec})
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            bars += data.get("bars") or []
            token = data.get("next_page_token")
            if not token:
                break
        else:
            return pd.DataFrame()
    except Exception:
        return pd.DataFrame()
    if not bars:
        return pd.DataFrame()
    df = pd.DataFrame(bars)
    df.index = pd.to_datetime(df["t"], utc=True)
    df = df.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
    return df[["Open", "High", "Low", "Close", "Volume"]].astype(float)


def fetch_history(symbol: str, interval: str, days: int, feeds: tuple = ("sip", "iex")) -> pd.DataFrame:
    """شموع مغلقة لعدد أيام. Alpaca إن وجد، وإلا yfinance (بحد أقصى 59 يوماً)."""
    s = symbol.upper().strip()
    start = datetime.now(timezone.utc) - timedelta(days=days)
    if is_us_equity_symbol(s) and not s.startswith("^"):
        for feed in feeds:
            df = _alpaca_history(s, interval, start, feed)
            if not df.empty:
                return clean_bars(df, s, interval)
    try:
        yf_sym = "^GSPC" if s in ("SPX", "^SPX") else ("^NDX" if s in ("NDX", "^NDX") else s)
        df = yf.download(yf_sym, period=f"{min(days, 59)}d", interval=interval, progress=False,
                         auto_adjust=False, threads=False, timeout=15)
        if df is None or df.empty:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return clean_bars(df[["Open", "High", "Low", "Close", "Volume"]].dropna(), s, interval)
    except Exception:
        return pd.DataFrame()


def make_htf(df: pd.DataFrame, htf_tf: str) -> pd.DataFrame:
    return (
        df.resample(HTF_RULE[htf_tf])
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
        .dropna()
    )


def closed_htf(htf: pd.DataFrame, htf_tf: str, now_ts) -> pd.DataFrame:
    """شموع الفريم الأعلى التي اكتملت حتى اللحظة المحددة فقط."""
    return htf[htf.index + pd.Timedelta(HTF_RULE[htf_tf]) <= now_ts]


def step_trade(o, h, l, entry, stop, target, fill):
    """
    شمعة واحدة على صفقة شراء. fill = سعر التنفيذ أو None إذا لم تنفذ بعد.
    ترجع (fill, result, exit_price) و result: None / win / loss / missed
    """
    if fill is None:
        if h >= target and o > entry:
            return None, "missed", None
        if l > entry:
            return None, None, None
        fill = min(o, entry)
        if fill <= stop:  # فجوة تحت الوقف: يلغى الأمر
            return None, "missed", None
        if l <= stop:
            return fill, "loss", stop
        return fill, None, None  # لا نحتسب الهدف في شمعة التنفيذ
    if o <= stop:
        return fill, "loss", o
    if o >= target:
        return fill, "win", o
    if l <= stop:  # إذا لمس الاثنين في نفس الشمعة نحسبها خسارة
        return fill, "loss", stop
    if h >= target:
        return fill, "win", target
    return fill, None, None


def backtest_symbol(symbol, df, exec_tf, htf_tf, use_mid, strict, cost_pct, expiry_days):
    """يمشي شمعة شمعة: النموذج يرى فقط ما أغلق حتى تلك اللحظة. شراء فقط."""
    trades, seen = [], set()
    missed = expired = 0
    order = None
    cooldown = None
    if df.empty or len(df) < 60:
        return trades, missed, expired, 0
    htf = make_htf(df, htf_tf)
    idx = df.index
    opens, highs, lows = df["Open"].values, df["High"].values, df["Low"].values
    bar = pd.Timedelta(minutes=TF_MINUTES[exec_tf])
    for i in range(40, len(df)):
        now_ts = idx[i] + bar
        if order is not None:
            if order["fill"] is None and idx[i] - order["signal"] > pd.Timedelta(days=expiry_days):
                expired += 1
                order = None
            else:
                fill, result, exit_p = step_trade(
                    float(opens[i]), float(highs[i]), float(lows[i]),
                    order["entry"], order["stop"], order["target"], order["fill"],
                )
                order["fill"] = fill
                if result == "missed":
                    missed += 1
                    order = None
                elif result:
                    risk = fill - order["stop"]
                    cost = (fill + exit_p) * cost_pct / 100.0
                    trades.append({
                        "symbol": symbol,
                        "signal": order["signal"],
                        "exit_time": idx[i],
                        "entry": fill,
                        "stop": order["stop"],
                        "target": order["target"],
                        "exit": exit_p,
                        "stop_pct": risk / fill * 100.0,
                        "r": (exit_p - fill - cost) / risk,
                        "r_gross": (exit_p - fill) / risk,
                        "score": order["score"],
                        "htf": order["htf"],
                    })
                    if result == "loss":
                        cooldown = now_ts + pd.Timedelta(hours=12)
                    order = None
        if order is not None or (cooldown is not None and now_ts < cooldown):
            continue
        window = df.iloc[max(0, i - 119) : i + 1]
        setup = detect_unicorn_setup(window, None, "شراء", use_mid, strict)
        if not setup:
            continue
        zone = f"{setup['overlap_zone'][0]:.4f} - {setup['overlap_zone'][1]:.4f}"
        if zone in seen or not (setup["stop_loss"] < setup["entry"] < setup["target_1"]):
            continue
        setup = detect_unicorn_setup(window, closed_htf(htf, htf_tf, now_ts), "شراء", use_mid, strict)
        if setup["score"] < 65:
            continue
        seen.add(zone)
        order = {
            "signal": now_ts, "entry": setup["entry"], "stop": setup["stop_loss"],
            "target": setup["target_1"], "score": setup["score"], "htf": setup["htf_ok"], "fill": None,
        }
    still_open = 1 if order is not None and order["fill"] is not None else 0
    return trades, missed, expired, still_open


def summarize(t: pd.DataFrame) -> dict:
    r = t.sort_values("exit_time")["r"].to_numpy()
    if len(r) == 0:
        return {"الصفقات": 0, "نسبة النجاح": "-", "متوسط R": "-", "مجموع R": "-", "معامل الربح": "-", "أقصى تراجع R": "-"}
    equity = np.concatenate([[0.0], np.cumsum(r)])
    drawdown = float(np.max(np.maximum.accumulate(equity) - equity))
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    return {
        "الصفقات": int(len(r)),
        "نسبة النجاح": f"{(r > 0).mean() * 100:.1f}%",
        "متوسط R": f"{r.mean():+.2f}",
        "مجموع R": f"{r.sum():+.1f}",
        "معامل الربح": f"{gains / losses:.2f}" if losses > 0 else "-",
        "أقصى تراجع R": f"{drawdown:.1f}",
    }


# ==============================================================================
# حالة السوق العامة (SPY + QQQ + VIX + القاما التقديري GEX)
# ==============================================================================
def _bs_gamma(spot: float, strike: float, t_years: float, iv: float) -> float:
    if spot <= 0 or strike <= 0 or t_years <= 0 or iv <= 0:
        return 0.0
    try:
        sqrt_t = math.sqrt(t_years)
        d1 = (math.log(spot / strike) + 0.5 * (iv ** 2) * t_years) / (iv * sqrt_t)
        nd1 = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
        return nd1 / (spot * iv * sqrt_t)
    except Exception:
        return 0.0


def _compute_spy_gex(spot: float) -> dict:
    res = {"available": False, "net_gex_m": 0.0, "label": "غير متاح", "call_wall": None, "put_wall": None}
    if spot <= 0:
        return res
    try:
        tk = yf.Ticker("SPY")
        exps = tk.options
        if not exps:
            return res
        now_dt = datetime.utcnow()
        net_gex = 0.0
        call_scores = {}
        put_scores = {}

        for exp_str in exps[:2]:
            exp_dt = datetime.strptime(exp_str, "%Y-%m-%d")
            dte = max((exp_dt - now_dt).total_seconds() / 86400.0, 0.5)
            t_years = dte / 365.0
            chain = tk.option_chain(exp_str)

            for _, row in chain.calls.iterrows():
                k = float(row.get("strike", 0) or 0)
                oi = float(row.get("openInterest", 0) or 0)
                iv = float(row.get("impliedVolatility", 0) or 0)
                if oi <= 0 or iv <= 0 or abs(k - spot) / spot > 0.08:
                    continue
                g = _bs_gamma(spot, k, t_years, iv)
                gex_val = oi * g * 100.0 * (spot ** 2) * 0.01
                net_gex += gex_val
                call_scores[k] = call_scores.get(k, 0.0) + gex_val

            for _, row in chain.puts.iterrows():
                k = float(row.get("strike", 0) or 0)
                oi = float(row.get("openInterest", 0) or 0)
                iv = float(row.get("impliedVolatility", 0) or 0)
                if oi <= 0 or iv <= 0 or abs(k - spot) / spot > 0.08:
                    continue
                g = _bs_gamma(spot, k, t_years, iv)
                gex_val = oi * g * 100.0 * (spot ** 2) * 0.01
                net_gex -= gex_val
                put_scores[k] = put_scores.get(k, 0.0) + gex_val

        net_m = net_gex / 1_000_000.0
        call_wall = max(call_scores, key=call_scores.get) if call_scores else None
        put_wall = max(put_scores, key=put_scores.get) if put_scores else None
        res["available"] = bool(call_scores or put_scores)
        res["net_gex_m"] = round(net_m, 1)
        res["call_wall"] = call_wall
        res["put_wall"] = put_wall
        res["label"] = f"موجب ({net_m:+.1f}M)" if net_m >= 0 else f"سالب ({net_m:+.1f}M)"
        return res
    except Exception:
        return res


def _index_trend_score(df: pd.DataFrame) -> tuple[float, float, str]:
    if df is None or len(df) < 55:
        return 0.0, 15.0, "غير متاح"
    close = df["Close"]
    price = float(close.iloc[-1])
    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
    pts = 0.0
    if price > ema20:
        pts += 15.0
    if ema20 > ema50:
        pts += 15.0
    if pts == 30.0:
        lbl = "صاعد"
    elif pts == 15.0:
        lbl = "متذبذب"
    else:
        lbl = "هابط"
    return price, pts, lbl


def compute_market_regime() -> dict:
    with ThreadPoolExecutor(max_workers=4) as ex:
        f_spy = ex.submit(fetch_ohlcv, "SPY", "1h", "30d")
        f_qqq = ex.submit(fetch_ohlcv, "QQQ", "1h", "30d")
        f_vix = ex.submit(fetch_ohlcv, "^VIX", "1d", "10d")
        spy_df = f_spy.result()
        qqq_df = f_qqq.result()
        vix_df = f_vix.result()

    spy_price, spy_pts, spy_lbl = _index_trend_score(spy_df)
    qqq_price, qqq_pts, qqq_lbl = _index_trend_score(qqq_df)

    vix_val = 0.0
    vix_chg = 0.0
    vix_pts = 12.5
    vix_lbl = "غير متاح"
    if vix_df is not None and len(vix_df) >= 2:
        vix_val = float(vix_df["Close"].iloc[-1])
        prev_vix = float(vix_df["Close"].iloc[-2])
        vix_chg = ((vix_val - prev_vix) / max(prev_vix, 1e-9)) * 100.0
        if vix_val < 16:
            vix_pts = 25.0
        elif vix_val < 20:
            vix_pts = 18.0
        elif vix_val < 25:
            vix_pts = 10.0
        else:
            vix_pts = 3.0
        if vix_chg >= 3.0:
            vix_pts = max(0.0, vix_pts - 5.0)
        elif vix_chg <= -2.0:
            vix_pts = min(25.0, vix_pts + 3.0)
        vix_lbl = f"{vix_val:.2f} ({vix_chg:+.1f}%)"

    gex_info = _compute_spy_gex(spy_price)
    if gex_info["available"]:
        gex_pts = 15.0 if gex_info["net_gex_m"] >= 0 else 4.0
        buy_pct = int(round(spy_pts + qqq_pts + vix_pts + gex_pts))
    else:
        raw = spy_pts + qqq_pts + vix_pts
        buy_pct = int(round((raw / 85.0) * 100.0))

    buy_pct = max(0, min(100, buy_pct))
    if buy_pct >= 65:
        verdict = "شراء (Risk-On)"
        verdict_cls = "pill-green"
    elif buy_pct >= 40:
        verdict = "محايد (حذر)"
        verdict_cls = "pill-gold"
    else:
        verdict = "بيع (Risk-Off)"
        verdict_cls = "pill-red"

    return {
        "verdict": verdict,
        "verdict_cls": verdict_cls,
        "buy_pct": buy_pct,
        "spy_price": spy_price,
        "spy_lbl": spy_lbl,
        "qqq_price": qqq_price,
        "qqq_lbl": qqq_lbl,
        "vix_lbl": vix_lbl,
        "gex": gex_info,
    }


def update_active_trades_status(cost_pct: float = 0.05, expiry_days: int = 7) -> None:
    df = load_trades()
    open_states = ["نشطة", "بانتظار الدخول ⏳"]
    if df.empty or not df["status"].isin(open_states).any():
        return

    changed = False
    for idx in df[df["status"].isin(open_states)].index.tolist():
        sym = str(df.loc[idx, "symbol"])
        if str(df.loc[idx, "direction"]) != "شراء":
            continue  # هذه النسخة تتابع الشراء فقط
        entry = float(df.loc[idx, "entry"])
        sl = float(df.loc[idx, "stop_loss"])
        t1 = float(df.loc[idx, "target_1"])
        open_dt = pd.to_datetime(str(df.loc[idx, "open_time"]), errors="coerce")
        if pd.isna(open_dt):
            continue
        open_dt = open_dt.tz_localize("UTC")

        days = (pd.Timestamp.now(tz="UTC") - open_dt).days + 3
        bars = fetch_history(normalize_symbol(sym.split(" (")[0]), "5m", days)
        # إذا لم تصل البيانات إلى وقت فتح الصفقة لا نحكم عليها
        if bars.empty or bars.index[0] > open_dt:
            continue
        bars = bars[bars.index >= open_dt]

        fill = None
        for ts, row in bars.iterrows():
            if fill is None and ts - open_dt > pd.Timedelta(days=expiry_days):
                df.loc[idx, "status"] = "منتهية الصلاحية ⚪"
                df.loc[idx, "close_time"] = ts.strftime("%Y-%m-%d %H:%M")
                changed = True
                break
            was_waiting = fill is None
            fill, result, exit_p = step_trade(
                float(row["Open"]), float(row["High"]), float(row["Low"]), entry, sl, t1, fill
            )
            if was_waiting and fill is not None and df.loc[idx, "status"] != "نشطة":
                df.loc[idx, "status"] = "نشطة"
                changed = True
            if result == "missed":
                df.loc[idx, "status"] = "ملغاة (فاتت) ⚪"
                df.loc[idx, "close_time"] = ts.strftime("%Y-%m-%d %H:%M")
                changed = True
                break
            if result:
                label = "هدف 1 ✅" if result == "win" else "وقف خسارة ❌"
                pnl = (exit_p - fill - (fill + exit_p) * cost_pct / 100.0) / fill * 100.0
                df.loc[idx, "status"] = label
                df.loc[idx, "exit_price"] = exit_p
                df.loc[idx, "pnl_pct"] = round(pnl, 2)
                df.loc[idx, "close_time"] = ts.strftime("%Y-%m-%d %H:%M")
                changed = True
                fmt = ".4f" if exit_p < 10 else ".2f"
                send_telegram_message(
                    f"🫆 <b>CARLOS TERMINAL</b>\n"
                    f"🔔 تحديث صفقة <b>{sym}</b> (شراء)\n"
                    f"الحالة: <b>{label}</b> عند <code>{exit_p:{fmt}}</code> | العائد: <b>{pnl:+.2f}%</b>"
                )
                break

    if changed:
        save_trades(df)


# ==============================================================================
# الشريط الجانبي (إعدادات نموذج اليونيكورن)
# ==============================================================================
US_STOCKS_DEFAULT = "SPX, NDX, SPY, QQQ, NVDA, AAPL, TSLA, MSFT, AMZN, META, GOOGL, CRWD, RDDT, XOM, ARM, FSLR, ANET, AVGO, LOW, SBUX, DLTR, CVX, SPCX, ADBE, SNDX, MRVL, KLAC, AEM, ZM, NUE, APD, QCOM, SHOP, ABNB, LYFT, SNOW, DOCU, CSCO, INTC"
FUTURES_DEFAULT = "ES=F, NQ=F, CL=F, YM=F, GC=F, BTC-USD, ETH-USD"
CRYPTO_GOLD_DEFAULT = "BTC-USD, ETH-USD, SOL-USD, XRP-USD, GC=F, SI=F, NQ=F, ES=F"

if "unicorn_market" not in st.session_state:
    st.session_state["unicorn_market"] = "الأسهم الأمريكية"
if "unicorn_tickers" not in st.session_state:
    st.session_state["unicorn_tickers"] = US_STOCKS_DEFAULT

with st.sidebar:
    st.header("🫆 إعدادات CARLOS TERMINAL")
    _ak, _as = _get_alpaca_config()
    if _ak and _as:
        st.success("⚡ تغذية الأسهم الأمريكية: Alpaca (لحظي)")
    else:
        st.caption("📡 تغذية الأسهم: yfinance (أضف ALPACA_API_KEY في Secrets للأسعار اللحظية)")

    market_options = ["الأسهم الأمريكية", "قائمة الفيوتشر (Futures)", "العملات الرقمية والذهب والمؤشرات"]
    curr_idx = market_options.index(st.session_state["unicorn_market"]) if st.session_state["unicorn_market"] in market_options else 0
    market_choice = st.radio(
        "اختر السوق:",
        market_options,
        index=curr_idx,
    )
    if market_choice != st.session_state["unicorn_market"]:
        st.session_state["unicorn_market"] = market_choice
        if market_choice == "الأسهم الأمريكية":
            st.session_state["unicorn_tickers"] = US_STOCKS_DEFAULT
        elif market_choice == "قائمة الفيوتشر (Futures)":
            st.session_state["unicorn_tickers"] = FUTURES_DEFAULT
        else:
            st.session_state["unicorn_tickers"] = CRYPTO_GOLD_DEFAULT
        st.session_state.pop("unicorn_results", None)
        st.rerun()

    if market_choice == "الأسهم الأمريكية":
        if st.button("🔥 جلب أعلى 5 أسهم أمريكية صعوداً", use_container_width=True):
            top5 = fetch_top_5_us_stock_gainers()
            if top5:
                curr = [t.strip().upper() for t in st.session_state["unicorn_tickers"].split(",") if t.strip()]
                labels = []
                for sym, pct in top5:
                    if sym not in curr:
                        curr.append(sym)
                    labels.append(f"{sym} (+{pct}%)")
                st.session_state["unicorn_tickers"] = ", ".join(curr)
                st.session_state["unicorn_top5_msg"] = "تمت إضافة: " + " | ".join(labels)
                st.session_state.pop("unicorn_results", None)
                st.rerun()
            else:
                st.warning("تعذر جلب الأسهم الصاعدة حالياً، حاول أثناء ساعات التداول.")
        if "unicorn_top5_msg" in st.session_state:
            st.success(st.session_state["unicorn_top5_msg"])

    tickers_input = st.text_area(
        "الرموز المستهدفة (مفصولة بفاصلة):",
        key="unicorn_tickers",
        height=95,
    )

    exec_tf = st.selectbox("فريم الدخول (التنفيذ):", ["15m", "5m"], index=0)
    htf_tf = st.selectbox("فريم التوافق الأعلى (HTF):", ["4h", "1d"], index=0)
    direction_mode = st.selectbox("اتجاه الصفقات:", ["شراء + بيع", "شراء فقط", "بيع فقط"], index=1)

    use_midpoint = st.checkbox("دخول 50% منتصف التداخل (بدلاً من بدايته)", value=False)
    strict_first = st.checkbox("شرط الاختبار الأول فقط (استبعاد المناطق المختبرة)", value=True)
    min_score = st.slider("الحد الأدنى لقوة النموذج (%):", 45, 95, 60, step=5)
    auto_log = st.checkbox("تسجيل الصفقات الجديدة تلقائياً (A+ / B)", value=True)
    tg_alerts = st.checkbox("🔔 إرسال تنبيه تلغرام للإشارات الجديدة", value=True)

    _tg_tok, _tg_cid = _get_telegram_config()
    if _tg_tok and _tg_cid:
        st.success("✈️ بوت التلغرام متصل")
        if st.button("🔔 إرسال تنبيه تجريبي للتلغرام", use_container_width=True):
            ok, detail = send_telegram_message_detail("🫆 <b>اختبار ناجح!</b>\nتم ربط شاشة نموذج اليونيكورن ببوت التلغرام بنجاح.")
            if ok:
                st.success("تم إرسال الرسالة التجريبية بنجاح!")
            else:
                st.error(f"تعذر الإرسال: {detail}")
    else:
        st.caption("✈️ لتفعيل التلغرام أضف TELEGRAM_BOT_TOKEN و TELEGRAM_CHAT_ID في Secrets")

    run_scan_btn = st.button("🔍 فحص نموذج اليونيكورن الآن", type="primary", use_container_width=True)


# ==============================================================================
# التبويبات الرئيسية
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs(["🫆 نتائج الفحص المباشر", "📓 سجل الصفقات والتتبع", "📊 الإحصائيات الأسبوعية (7 أيام)", "🧪 الاختبار التاريخي"])

symbols = [s.strip().upper() for s in tickers_input.split(",") if s.strip()]

with tab1:
    top_btn = st.button("🔄 تحديث وفحص نموذج اليونيكورن الآن", use_container_width=True)

if run_scan_btn or top_btn or "unicorn_results" not in st.session_state:
    with tab1:
        with st.spinner("⏳ جاري فحص سحب السيولة + MSS + تداخل البريكر والفجوة..."):
            results = []
            with ThreadPoolExecutor(max_workers=8) as ex:
                futures = [
                    ex.submit(scan_symbol, sym, exec_tf, htf_tf, direction_mode, use_midpoint, strict_first)
                    for sym in symbols
                ]
                for fut in futures:
                    try:
                        results.extend(fut.result())
                    except Exception:
                        pass
            results.sort(key=lambda x: x["score"], reverse=True)
            st.session_state["unicorn_results"] = results

            regime_now = compute_market_regime()
            if auto_log:
                for item in results:
                    if item["score"] >= 65 and item["direction"] == "شراء":
                        oz = f"{item['overlap_zone'][0]:.4f} - {item['overlap_zone'][1]:.4f}"
                        init_st = "بانتظار الدخول ⏳"
                        add_trade(
                            symbol=item["symbol"],
                            direction=item["direction"],
                            timeframe=item["timeframe"],
                            overlap_zone=oz,
                            htf_confluence=item["htf_note"],
                            score=item["score"],
                            entry=item["entry"],
                            sl=item["stop_loss"],
                            t1=item["target_1"],
                            t2=item["target_2"],
                            rr=item["rr_ratio"],
                            market_align=classify_market_alignment(item["direction"], regime_now),
                            initial_status=init_st,
                        )
        st.session_state["unicorn_market_regime"] = regime_now
        if tg_alerts and _get_telegram_config()[0]:
            sent_keys = st.session_state.setdefault("unicorn_tg_sent", set())
            for item in results:
                if item["score"] >= min_score:
                    oz = f"{item['overlap_zone'][0]:.4f}-{item['overlap_zone'][1]:.4f}"
                    akey = f"{item['symbol']}|{item['direction']}|{item['timeframe']}|{oz}"
                    if akey not in sent_keys:
                        if send_telegram_message(format_unicorn_telegram_alert(item, regime_now)):
                            sent_keys.add(akey)
        update_active_trades_status()


results = st.session_state.get("unicorn_results", [])
filtered_results = [r for r in results if r["score"] >= min_score]

with tab1:
    regime = st.session_state.get("unicorn_market_regime")
    if regime:
        gex = regime["gex"]
        walls_txt = ""
        if gex.get("call_wall") and gex.get("put_wall"):
            walls_txt = f" | Put Wall: {gex['put_wall']:.0f} / Call Wall: {gex['call_wall']:.0f}"
        st.markdown(
            f"""
            <div class="unicorn-card" style="border-color:#334155;">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:6px;">
                    <strong style="font-size:1.05rem; color:#ffffff;">🧭 حالة السوق العامة (توقّع الاتجاه): <span class="{regime['verdict_cls']}">{regime['verdict']}</span></strong>
                    <span class="pill-purple">نسبة الترجيح الشرائي: {regime['buy_pct']}%</span>
                </div>
                <div style="font-size:0.9rem; color:#cbd5e1; line-height:1.7;">
                    <b>SPY:</b> {regime['spy_price']:.2f} ({regime['spy_lbl']}) &nbsp;|&nbsp;
                    <b>QQQ:</b> {regime['qqq_price']:.2f} ({regime['qqq_lbl']}) &nbsp;|&nbsp;
                    <b>VIX:</b> {regime['vix_lbl']} &nbsp;|&nbsp;
                    <b>القاما التقديري (SPY GEX):</b> {gex['label']}{walls_txt}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("الرموز المفحوصة", len(symbols))
    c2.metric("نماذج اليونيكورن المكتملة", len(filtered_results))
    buy_cnt = sum(1 for r in filtered_results if r["direction"] == "شراء")
    sell_cnt = sum(1 for r in filtered_results if r["direction"] == "بيع")
    c3.metric("فرص الشراء / البيع", f"{buy_cnt} 🟢 / {sell_cnt} 🔴")
    best_sc = max([r["score"] for r in filtered_results], default=0)
    c4.metric("أعلى تقييم", f"{best_sc}%")

    if not filtered_results:
        st.info("لم يتم رصد نموذج يونيكورن مكتمل (Sweep + MSS + تداخل Breaker و FVG) ضمن الإعدادات الحالية.")
    else:
        for r in filtered_results:
            dir_pill = (
                '<span class="pill-green">شراء (Bullish Unicorn)</span>'
                if r["direction"] == "شراء"
                else '<span class="pill-red">بيع (Bearish Unicorn)</span>'
            )
            grade = "A+" if r["score"] >= 80 else ("B" if r["score"] >= 65 else "C")
            grade_pill = (
                f'<span class="pill-purple">تقييم {r["score"]}% ({grade})</span>'
                if r["score"] >= 80
                else f'<span class="pill-gold">تقييم {r["score"]}% ({grade})</span>'
            )
            htf_pill = (
                f'<span class="pill-green">✅ {htf_tf}: متوافق</span>'
                if r["htf_ok"]
                else f'<span class="pill-neutral">{htf_tf}: مستقل</span>'
            )
            first_pill = '<span class="pill-green">🔥 الاختبار الأول</span>' if r["first_test"] else '<span class="pill-neutral">مختبر</span>'

            ideal_pill = ""
            card_border = "#1e293b"
            if regime and regime["gex"].get("available"):
                gex_val = regime["gex"].get("net_gex_m", 0)
                if gex_val >= 0:
                    dir_aligned = (
                        (r["direction"] == "شراء" and regime["buy_pct"] >= 55)
                        or (r["direction"] == "بيع" and regime["buy_pct"] <= 45)
                    )
                    if dir_aligned and r["score"] >= 70:
                        ideal_pill = '<span class="pill-green" style="border: 1px solid #34d399;">✨ دخول مثالي (GEX+ متوافق)</span>'
                        card_border = "#10b981"
                    else:
                        ideal_pill = '<span class="pill-green">🛡️ GEX+ مستقر</span>'
                else:
                    if r["direction"] == "بيع" and regime["buy_pct"] <= 45 and r["score"] >= 70:
                        ideal_pill = '<span class="pill-red" style="border: 1px solid #f87171;">🔥 بيع مثالي (GEX- متسارع)</span>'
                        card_border = "#ef4444"
                    else:
                        ideal_pill = '<span class="pill-gold">⚡ GEX- تقلب عالٍ</span>'

            fmt = ".4f" if r["entry"] < 10 else ".2f"
            o_lo, o_hi = r["overlap_zone"]
            b_lo, b_hi = r["breaker_zone"]
            f_lo, f_hi = r["fvg_zone"]

            st.markdown(
                f"""
                <div class="unicorn-card" style="border-color:{card_border};">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; margin-bottom:8px;">
                        <strong style="font-size:1.1rem; color:#ffffff;">{r["symbol"]} ({r["timeframe"]}) — آخر إغلاق: {r["current_price"]:{fmt}}</strong>
                        <div>{dir_pill} {grade_pill} {htf_pill} {first_pill} {ideal_pill}</div>
                    </div>
                    <div style="font-size:0.92rem; color:#cbd5e1; line-height:1.8;">
                        <b>حالة الدخول:</b> {r["entry_state"]}<br>
                        <b>منطقة التداخل الذهبية (Breaker ∩ FVG):</b> <code>{o_lo:{fmt}} – {o_hi:{fmt}}</code>
                        (البريكر: {b_lo:{fmt}}–{b_hi:{fmt}} | الفجوة: {f_lo:{fmt}}–{f_hi:{fmt}})<br>
                        <b>سحب السيولة:</b> {r["sweep_level"]:{fmt}} | <b>كسر الهيكل (MSS):</b> {r["pivot_level"]:{fmt}} (قوة الانزياح: {r["displacement_pct"]}%)<br>
                        <b>الأمر المعلق (Entry):</b> <code>{r["entry"]:{fmt}}</code> |
                        <b>وقف الخسارة (SL):</b> <code>{r["stop_loss"]:{fmt}}</code> |
                        <b>الهدف 1 (سيولة أو 1:2):</b> <code>{r["target_1"]:{fmt}}</code> |
                        <b>الهدف 2 (HTF):</b> <code>{r["target_2"]:{fmt}}</code> |
                        <b>العائد/المخاطرة:</b> <b>1:{r["rr_ratio"]}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

with tab2:
    col_a, col_b = st.columns([3, 1])
    with col_b:
        if st.button("🔄 تحديث حالة الصفقات الآن", use_container_width=True):
            update_active_trades_status()
            st.rerun()

    trades_df = load_trades()
    if trades_df.empty:
        st.info("لا توجد صفقات مسجلة في سجل اليونيكورن بعد.")
    else:
        st.dataframe(trades_df.sort_values(by="id", ascending=False), use_container_width=True, hide_index=True)

def _build_breakdown_table(df_closed: pd.DataFrame, group_col: str, col_title: str) -> pd.DataFrame:
    if df_closed.empty:
        return pd.DataFrame(columns=[col_title, "المغلقة", "الرابحة", "نسبة النجاح", "صافي العائد"])
    rows = []
    for key, grp in df_closed.groupby(group_col, dropna=False):
        label = str(key).strip() or "غير مصنف"
        total = len(grp)
        wins = int(grp["status"].str.contains("✅", na=False).sum())
        wr = (wins / total * 100.0) if total > 0 else 0.0
        pnl = float(grp["pnl_pct"].sum())
        rows.append({
            col_title: label,
            "المغلقة": total,
            "الرابحة": wins,
            "نسبة النجاح": f"{wr:.1f}%",
            "صافي العائد": f"{pnl:+.2f}%",
        })
    return pd.DataFrame(rows).sort_values(by="المغلقة", ascending=False)


with tab3:
    trades_df = load_trades()
    if trades_df.empty:
        st.info("لا توجد بيانات كافية للإحصائيات الأسبوعية بعد.")
    else:
        market_filter = st.radio(
            "تصفية حسب السوق",
            options=["الكل", "أسهم", "فيوتشر", "عملات"],
            horizontal=True,
            key="tab3_market_filter",
        )
        trades_df["open_dt"] = pd.to_datetime(trades_df["open_time"], errors="coerce")
        cutoff = datetime.now() - timedelta(days=7)
        week_df = trades_df[trades_df["open_dt"] >= cutoff].copy()
        if market_filter != "الكل":
            week_df = week_df[week_df["market_type"] == market_filter].copy()

        non_closed = {"نشطة", "بانتظار الدخول ⏳", "ملغاة (فاتت) ⚪", "منتهية الصلاحية ⚪"}
        closed_w = week_df[~week_df["status"].isin(non_closed)].copy()
        pending_cnt = int((week_df["status"] == "بانتظار الدخول ⏳").sum())
        active_cnt = int((week_df["status"] == "نشطة").sum())
        missed_cnt = int((week_df["status"] == "ملغاة (فاتت) ⚪").sum())

        wins_w = closed_w[closed_w["status"].str.contains("✅", na=False)]
        win_rate = (len(wins_w) / len(closed_w) * 100.0) if len(closed_w) > 0 else 0.0
        total_pnl = float(closed_w["pnl_pct"].sum()) if len(closed_w) > 0 else 0.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("صفقات الأسبوع", len(week_df))
        m2.metric("الصفقات المغلقة (الفعلية)", len(closed_w))
        m3.metric("نسبة النجاح (Win Rate)", f"{win_rate:.1f}%")
        m4.metric("صافي العائد (%)", f"{total_pnl:+.2f}%")

        st.caption(
            f"⏳ بانتظار الدخول: {pending_cnt}  |  🟢 نشطة حالياً: {active_cnt}  |  ⚪ ملغاة (فاتت): {missed_cnt}"
        )

        if closed_w.empty:
            st.info("لا توجد صفقات مغلقة ضمن هذا الفلتر حتى الآن.")
        else:
            st.subheader("🧭 مقارنة الأداء: مع اتجاه السوق vs عكس الاتجاه")
            st.dataframe(
                _build_breakdown_table(closed_w, "market_align", "التوافق مع السوق"),
                use_container_width=True,
                hide_index=True,
            )

            c_left, c_right = st.columns(2)
            with c_left:
                st.subheader("⭐ مقارنة التقييم (A+ مقابل B)")
                closed_w["grade_bucket"] = closed_w["score"].apply(
                    lambda s: "A+ (80%+)" if int(s) >= 80 else ("B (65-79%)" if int(s) >= 65 else "C (<65%)")
                )
                st.dataframe(
                    _build_breakdown_table(closed_w, "grade_bucket", "التقييم"),
                    use_container_width=True,
                    hide_index=True,
                )
            with c_right:
                st.subheader("⏱️ مقارنة الفريم الأكبر (4h)")
                closed_w["htf_bucket"] = closed_w["htf_confluence"].apply(
                    lambda txt: "4h متوافق ✅" if any(k in str(txt) for k in ("متوافق", "منطقة طلب", "منطقة عرض", "سحب سيولة")) else "مستقل (بدون دعم 4h)"
                )
                st.dataframe(
                    _build_breakdown_table(closed_w, "htf_bucket", "حالة الفريم الأكبر"),
                    use_container_width=True,
                    hide_index=True,
                )


# ==============================================================================
# تبويب الاختبار التاريخي (شراء فقط)
# ==============================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def cached_history(symbol: str, interval: str, days: int) -> pd.DataFrame:
    return fetch_history(symbol, interval, days)


with tab4:
    st.caption("يختبر الشراء فقط على شموع مغلقة، بنفس فريم الدخول والفريم الأعلى وخيارات الدخول المختارة في الإعدادات.")
    bt_text = st.text_area("رموز الاختبار:", ", ".join(symbols), height=90)
    bt_days = st.selectbox("الفترة (أيام):", [59, 180, 365], index=1)
    bt_cost = st.number_input("العمولة + الانزلاق لكل طرف (%)", 0.0, 1.0, 0.05, 0.01)
    bt_expiry = st.slider("صلاحية الأمر المعلق (أيام):", 1, 10, 7)
    if not all(_get_alpaca_config()):
        st.warning("بدون مفاتيح Alpaca تقتصر البيانات على 59 يوماً من yfinance، حتى لو اخترت فترة أطول.")

    if st.button("🧪 شغل الاختبار التاريخي", type="primary", use_container_width=True):
        bt_symbols = list(dict.fromkeys(s.strip().upper() for s in bt_text.split(",") if s.strip()))
        all_trades, rows = [], []
        missed = expired = still_open = 0
        bar = st.progress(0.0, text="جاري الاختبار...")
        for n, sym in enumerate(bt_symbols):
            bar.progress(n / len(bt_symbols), text=f"جاري اختبار {sym} ({n + 1}/{len(bt_symbols)})")
            try:
                data = cached_history(normalize_symbol(sym), exec_tf, bt_days)
                if len(data) < 60:
                    rows.append({"الرمز": sym, "من": "لا توجد بيانات", "إلى": "", "الشموع": len(data)})
                    continue
                t, m, e, o = backtest_symbol(sym, data, exec_tf, htf_tf, use_midpoint, strict_first, bt_cost, bt_expiry)
                all_trades += t
                missed, expired, still_open = missed + m, expired + e, still_open + o
                rows.append({"الرمز": sym, "من": str(data.index[0].date()), "إلى": str(data.index[-1].date()), "الشموع": len(data)})
            except Exception as ex_err:
                rows.append({"الرمز": sym, "من": f"خطأ: {ex_err}", "إلى": "", "الشموع": 0})
        bar.empty()
        st.session_state["bt"] = {
            "trades": pd.DataFrame(all_trades), "coverage": pd.DataFrame(rows),
            "missed": missed, "expired": expired, "open": still_open,
            "label": f"{exec_tf} / {htf_tf} / {bt_days} يوم / تكلفة {bt_cost}% لكل طرف",
        }

    bt = st.session_state.get("bt")
    if bt:
        t = bt["trades"]
        st.markdown(f"**النتيجة:** {bt['label']}")
        if t.empty:
            st.info("لا توجد صفقات مغلقة في هذه الفترة.")
        else:
            s = summarize(t)
            a, b, c = st.columns(3)
            a.metric("الصفقات", s["الصفقات"])
            b.metric("نسبة النجاح", s["نسبة النجاح"])
            c.metric("متوسط R بعد التكلفة", s["متوسط R"])
            d, e, f = st.columns(3)
            d.metric("مجموع R", s["مجموع R"])
            e.metric("معامل الربح", s["معامل الربح"])
            f.metric("أقصى تراجع R", s["أقصى تراجع R"])
            st.caption(
                f"متوسط بعد الوقف: {t['stop_pct'].mean():.2f}% | متوسط R قبل التكلفة: {t['r_gross'].mean():+.2f} | فاتت: {bt['missed']} | "
                f"انتهت صلاحيتها: {bt['expired']} | لا تزال مفتوحة: {bt['open']}"
            )
            if len(t) < 50:
                st.warning("أقل من 50 صفقة: العينة صغيرة ولا يمكن الحكم منها.")

            ordered = t.sort_values("signal").reset_index(drop=True)
            half = len(ordered) // 2
            groups = [
                ("النصف الأول", ordered.iloc[:half]), ("النصف الثاني", ordered.iloc[half:]),
                ("تقييم 80 فأعلى", t[t["score"] >= 80]), ("تقييم أقل من 80", t[t["score"] < 80]),
                ("متوافق مع الفريم الأعلى", t[t["htf"]]), ("غير متوافق", t[~t["htf"]]),
                ("وقف أقل من 0.5%", t[t["stop_pct"] < 0.5]), ("وقف 0.5% فأكثر", t[t["stop_pct"] >= 0.5]),
            ]
            st.subheader("مقارنات")
            st.dataframe(pd.DataFrame([{"المجموعة": k, **summarize(v)} for k, v in groups]),
                         use_container_width=True, hide_index=True)
            st.subheader("حسب الرمز")
            st.dataframe(pd.DataFrame([{"الرمز": k, **summarize(v)} for k, v in t.groupby("symbol")]),
                         use_container_width=True, hide_index=True)
            st.download_button("⬇️ تنزيل كل الصفقات CSV", t.to_csv(index=False).encode("utf-8-sig"),
                               "unicorn_backtest.csv", "text/csv", use_container_width=True)
        with st.expander("البيانات المستخدمة لكل رمز"):
            st.dataframe(bt["coverage"], use_container_width=True, hide_index=True)
import base64
import io
import json
import math
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

# ==============================================================================
# إعداد الصفحة والتصميم الداكن المتوافق مع الجوال (RTL آمن)
# ==============================================================================
st.set_page_config(
    page_title="CARLOS TERMINAL",
    page_icon="🫆",
    layout="wide",
    initial_sidebar_state="collapsed",
)

TRADES_FILE = "unicorn_trades.csv"
GITHUB_REPO_DEFAULT = "alialbreke11-droid/us-stock-scanner"

TRADE_COLUMNS = [
    "id",
    "symbol",
    "direction",
    "timeframe",
    "market_type",
    "market_align",
    "open_time",
    "close_time",
    "overlap_zone",
    "htf_confluence",
    "score",
    "entry",
    "stop_loss",
    "target_1",
    "target_2",
    "rr_ratio",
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
        font-size: 1.4rem !important;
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
    .pill-purple {
        background-color: #7c3aed;
        color: #ffffff !important;
        padding: 3px 9px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 12px;
        display: inline-block;
        margin: 1px;
    }
    .pill-neutral {
        background-color: #475569;
        color: #e2e8f0 !important;
        padding: 3px 9px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 12px;
        display: inline-block;
        margin: 1px;
    }
    .unicorn-card {
        background-color: #111a2e;
        border: 1px solid #1e293b;
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🫆 CARLOS TERMINAL")


# ==============================================================================
# التخزين الدائم في GitHub (عبر GITHUB_TOKEN في Streamlit Secrets)
# ==============================================================================
def _get_gh_config():
    try:
        token = st.secrets.get("GITHUB_TOKEN", "")
        repo = st.secrets.get("GITHUB_REPO", GITHUB_REPO_DEFAULT)
        return str(token).strip(), str(repo).strip()
    except Exception:
        return "", GITHUB_REPO_DEFAULT


def _gh_read_csv(filename: str) -> tuple[pd.DataFrame | None, str | None]:
    token, repo = _get_gh_config()
    if not token:
        return None, None
    url = f"https://api.github.com/repos/{repo}/contents/{filename}"
    try:
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "User-Agent": "Streamlit-Unicorn-Scanner",
            },
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = base64.b64decode(data["content"]).decode("utf-8-sig")
        return pd.read_csv(io.StringIO(content)), data.get("sha")
    except Exception:
        return None, None


def _gh_write_csv(df: pd.DataFrame, filename: str) -> None:
    token, repo = _get_gh_config()
    if not token:
        return
    url = f"https://api.github.com/repos/{repo}/contents/{filename}"
    sha = None
    try:
        req_get = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "User-Agent": "Streamlit-Unicorn-Scanner",
            },
        )
        with urllib.request.urlopen(req_get, timeout=6) as resp:
            sha = json.loads(resp.read().decode("utf-8")).get("sha")
    except Exception:
        pass

    csv_b64 = base64.b64encode(df.to_csv(index=False).encode("utf-8-sig")).decode("ascii")
    payload = {"message": f"Update {filename}", "content": csv_b64, "branch": "main"}
    if sha:
        payload["sha"] = sha
    try:
        req_put = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            method="PUT",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
                "User-Agent": "Streamlit-Unicorn-Scanner",
            },
        )
        urllib.request.urlopen(req_put, timeout=8).close()
    except Exception:
        pass


def classify_market_type(symbol: str) -> str:
    s = str(symbol).upper().strip()
    if s.endswith("-USD") and "=" not in s:
        return "عملات"
    if "=" in s or s.endswith("!"):
        return "فيوتشر"
    return "أسهم"


def classify_market_alignment(direction: str, regime: dict | None) -> str:
    if not regime:
        return "محايد 🟡"
    pct = int(regime.get("buy_pct", 50))
    if 46 <= pct <= 54:
        return "محايد 🟡"
    if (direction == "شراء" and pct >= 55) or (direction == "بيع" and pct <= 45):
        return "مع الاتجاه 🟢"
    return "عكس الاتجاه 🔴"


def load_trades() -> pd.DataFrame:
    df, _ = _gh_read_csv(TRADES_FILE)
    if df is None and os.path.exists(TRADES_FILE):
        try:
            df = pd.read_csv(TRADES_FILE)
        except Exception:
            df = None
    if df is None:
        return pd.DataFrame(columns=TRADE_COLUMNS)

    for col in TRADE_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    str_cols = ("symbol", "direction", "timeframe", "market_type", "market_align", "open_time", "close_time", "overlap_zone", "htf_confluence", "status", "notes")
    for col in str_cols:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)

    num_cols = ("entry", "stop_loss", "target_1", "target_2", "rr_ratio", "exit_price", "pnl_pct")
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    if "score" in df.columns:
        df["score"] = pd.to_numeric(df["score"], errors="coerce").fillna(0).astype(int)

    df["market_type"] = df.apply(
        lambda r: r["market_type"] if str(r["market_type"]).strip() else classify_market_type(str(r["symbol"])),
        axis=1,
    )
    df["market_align"] = df["market_align"].replace("", "غير مصنف")
    return df[TRADE_COLUMNS]


def save_trades(df: pd.DataFrame) -> None:
    df.to_csv(TRADES_FILE, index=False)
    _gh_write_csv(df, TRADES_FILE)


def add_trade(
    symbol: str,
    direction: str,
    timeframe: str,
    overlap_zone: str,
    htf_confluence: str,
    score: int,
    entry: float,
    sl: float,
    t1: float,
    t2: float,
    rr: float,
    market_align: str = "غير مصنف",
    initial_status: str = "نشطة",
) -> None:
    if direction == "شراء" and not (sl < entry < t1):
        return
    if direction == "بيع" and not (t1 < entry < sl):
        return

    df = load_trades()
    # 1) منع تسجيل نفس الصفقة النشطة/المعلقة
    active_same = df[
        (df["symbol"] == symbol)
        & (df["direction"] == direction)
        & (df["status"].isin(["نشطة", "بانتظار الدخول ⏳"]))
    ]
    if not active_same.empty:
        return
    # 2) منع تكرار نفس منطقة التداخل نهائياً (حتى لو أُغلقت بوقف أو هدف)
    same_zone = df[
        (df["symbol"] == symbol)
        & (df["direction"] == direction)
        & (df["overlap_zone"].astype(str).str.strip() == str(overlap_zone).strip())
    ]
    if not same_zone.empty:
        return
    # 3) فترة تهدئة 12 ساعة بعد ضرب الوقف لنفس الرمز والاتجاه
    sl_recent = df[
        (df["symbol"] == symbol)
        & (df["direction"] == direction)
        & (df["status"].astype(str).str.contains("وقف", na=False))
    ]
    if not sl_recent.empty:
        sl_dts = pd.to_datetime(sl_recent["close_time"], errors="coerce").dropna()
        if not sl_dts.empty and (datetime.now() - sl_dts.max()) < timedelta(hours=12):
            return

    new_row = {
        "id": int(time.time() * 1000),
        "symbol": symbol,
        "direction": direction,
        "timeframe": timeframe,
        "market_type": classify_market_type(symbol),
        "market_align": market_align,
        "open_time": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "close_time": "",
        "overlap_zone": overlap_zone,
        "htf_confluence": htf_confluence,
        "score": int(score),
        "entry": float(entry),
        "stop_loss": float(sl),
        "target_1": float(t1),
        "target_2": float(t2),
        "rr_ratio": float(rr),
        "exit_price": np.nan,
        "status": initial_status,
        "pnl_pct": 0.0,
        "notes": "",
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    save_trades(df)


# ==============================================================================
# جلب البيانات (Binance مباشر للعملات الرقمية + yfinance للأسهم والذهب والمؤشرات)
# ==============================================================================
TV_SYMBOL_MAP = {
    "ES1!": "ES=F",
    "MES1!": "ES=F",
    "NQ1!": "NQ=F",
    "MNQ1!": "NQ=F",
    "CL1!": "CL=F",
    "MCL1!": "CL=F",
    "YM1!": "YM=F",
    "GC1!": "GC=F",
    "MGC1!": "GC=F",
    "SI1!": "SI=F",
    "MBT1!": "BTC-USD",
    "MET1!": "ETH-USD",
}


def normalize_symbol(symbol: str) -> str:
    s = symbol.upper().strip()
    return TV_SYMBOL_MAP.get(s, s)


def _get_telegram_config() -> tuple[str, str]:
    try:
        bot_token = str(st.secrets.get("TELEGRAM_BOT_TOKEN", "")).strip()
        chat_id = str(st.secrets.get("TELEGRAM_CHAT_ID", "")).strip()
        return bot_token, chat_id
    except Exception:
        return "", ""


def send_telegram_message_detail(text: str) -> tuple[bool, str]:
    bot_token, chat_id = _get_telegram_config()
    if not bot_token or not chat_id:
        return False, "TELEGRAM_BOT_TOKEN أو TELEGRAM_CHAT_ID فارغ في Secrets"
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {"chat_id": chat_id, "text": text, "parse_mode": "HTML"}
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json", "User-Agent": "Streamlit-Unicorn-Scanner"},
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            return (resp.status == 200), f"HTTP {resp.status}"
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8")
        except Exception:
            body = str(e)
        return False, f"HTTP {e.code}: {body}"
    except Exception as e:
        return False, str(e)


def send_telegram_message(text: str) -> bool:
    ok, _ = send_telegram_message_detail(text)
    return ok


def format_unicorn_telegram_alert(item: dict, regime: dict | None = None) -> str:
    fmt = ".4f" if item["entry"] < 10 else ".2f"
    cur_p = item.get("current_price", item["entry"])
    dir_icon = "🟢 شراء (Bullish Unicorn)" if item["direction"] == "شراء" else "🔴 بيع (Bearish Unicorn)"
    grade = "A+" if item["score"] >= 80 else ("B" if item["score"] >= 65 else "C")
    regime_line = ""
    if regime:
        regime_line = f"\n🧭 حالة السوق: {regime['verdict']} ({regime['buy_pct']}%) | GEX: {regime['gex']['label']}"
    return (
        f"🫆 <b>CARLOS TERMINAL</b>\n"
        f"📌 <b>{item['symbol']}</b> ({item['timeframe']}) — {dir_icon}\n"
        f"💵 السعر الآن: <code>{cur_p:{fmt}}</code>\n"
        f"⭐ التقييم: <b>{item['score']}% ({grade})</b> | {item['entry_state']}\n"
        f"📥 الدخول (Entry): <code>{item['entry']:{fmt}}</code>\n"
        f"🛑 الوقف (SL): <code>{item['stop_loss']:{fmt}}</code>\n"
        f"✅ هدف 1: <code>{item['target_1']:{fmt}}</code> | هدف 2: <code>{item['target_2']:{fmt}}</code>\n"
        f"⚖️ العائد/المخاطرة: <b>1:{item['rr_ratio']}</b>"
        f"{regime_line}"
    )


def _get_alpaca_config() -> tuple[str, str]:
    try:
        key = str(st.secrets.get("ALPACA_API_KEY", "")).strip()
        sec = str(st.secrets.get("ALPACA_SECRET_KEY", "")).strip()
        return key, sec
    except Exception:
        return "", ""


def is_us_equity_symbol(symbol: str) -> bool:
    s = symbol.upper().strip()
    return not (s.endswith("-USD") or "=" in s or s.startswith("^") or s in ("SPX", "NDX"))


def _fetch_alpaca_bars(symbol: str, interval: str, days_back: int = 20, limit: int = 300) -> pd.DataFrame:
    key, sec = _get_alpaca_config()
    if not key or not sec:
        return pd.DataFrame()
    tf_map = {"1m": "1Min", "5m": "5Min", "15m": "15Min", "1h": "1Hour", "4h": "4Hour", "1d": "1Day"}
    a_tf = tf_map.get(interval)
    if not a_tf:
        return pd.DataFrame()
    start_iso = (datetime.utcnow() - timedelta(days=days_back)).strftime("%Y-%m-%dT%H:%M:%SZ")
    url = (
        f"https://data.alpaca.markets/v2/stocks/{symbol.upper().strip()}/bars"
        f"?timeframe={a_tf}&start={start_iso}&limit={limit}&feed=iex&adjustment=raw&sort=desc"
    )
    try:
        req = urllib.request.Request(
            url,
            headers={
                "APCA-API-KEY-ID": key,
                "APCA-API-SECRET-KEY": sec,
                "User-Agent": "Streamlit-Unicorn-Scanner",
            },
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        bars = data.get("bars") or []
        if not bars:
            return pd.DataFrame()
        df = pd.DataFrame(bars)
        df.index = pd.to_datetime(df["t"], utc=True)
        df = df.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
        for col in ("Open", "High", "Low", "Close", "Volume"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df[["Open", "High", "Low", "Close", "Volume"]].dropna().iloc[::-1]
    except Exception:
        return pd.DataFrame()


def is_crypto_symbol(symbol: str) -> bool:
    s = symbol.upper().strip()
    return s.endswith("-USD") and "=" not in s


def _fetch_binance_klines(symbol: str, interval: str, limit: int = 250) -> pd.DataFrame:
    pair = symbol.upper().replace("-USD", "USDT")
    interval_map = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1h", "4h": "4h", "1d": "1d"}
    b_int = interval_map.get(interval, interval)
    endpoints = [
        f"https://data-api.binance.vision/api/v3/klines?symbol={pair}&interval={b_int}&limit={limit}",
        f"https://api.binance.com/api/v3/klines?symbol={pair}&interval={b_int}&limit={limit}",
    ]
    for url in endpoints:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=4) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            if not raw:
                continue
            df = pd.DataFrame(
                raw,
                columns=[
                    "open_time", "Open", "High", "Low", "Close", "Volume",
                    "close_time", "qav", "trades", "tbbav", "tbqav", "ignore",
                ],
            )
            df.index = pd.to_datetime(df["open_time"], unit="ms", utc=True)
            for col in ("Open", "High", "Low", "Close", "Volume"):
                df[col] = pd.to_numeric(df[col], errors="coerce")
            return df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        except Exception:
            continue
    return pd.DataFrame()


def fetch_ohlcv(symbol: str, interval: str, period: str = "10d") -> pd.DataFrame:
    if is_crypto_symbol(symbol):
        limit = 300 if interval in ("5m", "15m", "1m") else 200
        df = _fetch_binance_klines(symbol, interval, limit=limit)
        if not df.empty:
            return df

    if is_us_equity_symbol(symbol):
        days_back = 5 if interval == "1m" else (25 if interval in ("5m", "15m") else (90 if interval in ("1h", "4h") else 240))
        df = _fetch_alpaca_bars(symbol, interval, days_back=days_back, limit=350)
        if not df.empty:
            return df

    try:
        yf_interval = interval
        yf_period = period
        if interval == "4h":
            yf_interval = "1h"
            yf_period = "60d"
        s_up = symbol.upper().strip()
        yf_sym = "^GSPC" if s_up in ("SPX", "^SPX") else ("^NDX" if s_up in ("NDX", "^NDX") else symbol)
        df = yf.download(yf_sym, period=yf_period, interval=yf_interval, progress=False, auto_adjust=False, threads=False, timeout=8)
        if df is None or df.empty:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        if interval == "4h" and not df.empty:
            df = (
                df.resample("4h")
                .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
                .dropna()
            )
        return df
    except Exception:
        return pd.DataFrame()


def fetch_top_5_us_stock_gainers() -> list[tuple[str, float]]:
    # 1. Alpaca Movers Screener (باستخدام مفاتيح Alpaca المفعلة)
    key, sec = _get_alpaca_config()
    if key and sec:
        try:
            url = "https://data.alpaca.markets/v1beta1/screener/stocks/movers?top=15"
            req = urllib.request.Request(
                url,
                headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec, "User-Agent": "Carlos-Terminal"},
            )
            with urllib.request.urlopen(req, timeout=6) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            out = []
            for item in data.get("gainers", []):
                sym = str(item.get("symbol", "")).strip().upper()
                price = float(item.get("price", 0) or 0)
                pct = float(item.get("percent_change", 0) or 0)
                if sym and sym.isalpha() and price >= 5.0 and pct > 0:
                    out.append((sym, round(pct, 2)))
                if len(out) >= 5:
                    break
            if out:
                return out
        except Exception:
            pass

    # 2. Yahoo Finance Day Gainers Fallback
    try:
        url = "https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved?scrIds=day_gainers&count=15"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        quotes = data.get("finance", {}).get("result", [{}])[0].get("quotes", [])
        out = []
        for q in quotes:
            sym = str(q.get("symbol", "")).strip().upper()
            price = float(q.get("regularMarketPrice", 0) or 0)
            pct = float(q.get("regularMarketChangePercent", 0) or 0)
            if sym and sym.isalpha() and price >= 5.0 and pct > 0:
                out.append((sym, round(pct, 2)))
            if len(out) >= 5:
                break
        return out
    except Exception:
        return []


# ==============================================================================
# منطق نموذج اليونيكورن (Sweep + MSS + Breaker + FVG Overlap)
# ==============================================================================
def _find_swing_lows(df: pd.DataFrame, wing: int = 3) -> list[int]:
    lows = df["Low"].values
    res = []
    for i in range(wing, len(df) - wing):
        if lows[i] == min(lows[i - wing : i + wing + 1]):
            res.append(i)
    return res


def _find_swing_highs(df: pd.DataFrame, wing: int = 3) -> list[int]:
    highs = df["High"].values
    res = []
    for i in range(wing, len(df) - wing):
        if highs[i] == max(highs[i - wing : i + wing + 1]):
            res.append(i)
    return res


def check_htf_confluence(htf_df: pd.DataFrame, price: float, direction: str) -> tuple[bool, str]:
    """التحقق من وجود منطقة طلب/عرض أو سحب سيولة على الفريم الأعلى (4h أو 1D)."""
    if htf_df is None or len(htf_df) < 15:
        return False, "غير متاح"

    recent = htf_df.iloc[-30:]
    # البحث عن FVG أو Order Block قريب على الفريم الأعلى في نفس اتجاه الصفقة
    for i in range(len(recent) - 1, 2, -1):
        if direction == "شراء":
            # FVG شرائي أو منطقة طلب قريبة
            if recent["Low"].iloc[i] > recent["High"].iloc[i - 2]:
                zone_low = float(recent["High"].iloc[i - 2])
                zone_high = float(recent["Low"].iloc[i])
                if zone_low * 0.985 <= price <= zone_high * 1.02:
                    return True, "منطقة طلب/فجوة FVG على الفريم الأعلى"
            # أو سحب قاع حديث على الفريم الأعلى والارتداد منه
            prev_low = float(recent["Low"].iloc[max(0, i - 6) : i].min())
            if recent["Low"].iloc[i] < prev_low and recent["Close"].iloc[i] > prev_low:
                if abs(price - prev_low) / max(price, 1e-9) <= 0.03:
                    return True, "سحب سيولة قاع على الفريم الأعلى"
        else:
            if recent["High"].iloc[i] < recent["Low"].iloc[i - 2]:
                zone_low = float(recent["High"].iloc[i])
                zone_high = float(recent["Low"].iloc[i - 2])
                if zone_low * 0.98 <= price <= zone_high * 1.015:
                    return True, "منطقة عرض/فجوة FVG على الفريم الأعلى"
            prev_high = float(recent["High"].iloc[max(0, i - 6) : i].max())
            if recent["High"].iloc[i] > prev_high and recent["Close"].iloc[i] < prev_high:
                if abs(price - prev_high) / max(price, 1e-9) <= 0.03:
                    return True, "سحب سيولة قمة على الفريم الأعلى"

    return False, "خارج منطقة الفريم الأعلى"


def _htf_opposing_liquidity(htf_df: pd.DataFrame, price: float, direction: str) -> float | None:
    if htf_df is None or len(htf_df) < 10:
        return None
    recent = htf_df.iloc[-40:]
    if direction == "شراء":
        highs = [float(h) for h in recent["High"].values if h > price * 1.003]
        return min(highs) if highs else float(recent["High"].max())
    else:
        lows = [float(l) for l in recent["Low"].values if l < price * 0.997]
        return max(lows) if lows else float(recent["Low"].min())


def detect_unicorn_setup(
    df: pd.DataFrame,
    htf_df: pd.DataFrame,
    direction: str,
    use_midpoint_entry: bool = False,
    strict_first_test: bool = True,
) -> dict | None:
    """
    يكتشف نموذج اليونيكورن (Sweep + MSS + Breaker + FVG Overlap) في الاتجاه المطلوب.
    """
    if df is None or len(df) < 40:
        return None

    work = df.iloc[-120:].copy()
    opens = work["Open"].values
    highs = work["High"].values
    lows = work["Low"].values
    closes = work["Close"].values
    n = len(work)
    current_price = float(closes[-1])

    swing_lows = _find_swing_lows(work, wing=3)
    swing_highs = _find_swing_highs(work, wing=3)

    best_setup = None

    if direction == "شراء":
        # نفحص القيعان المكسورة حديثاً (آخر 50 شمعة)
        for sw_idx in reversed(swing_lows):
            if sw_idx < 6 or sw_idx > n - 8:
                continue
            prev_low = float(lows[sw_idx])

            # 1. البحث عن سحب السيولة بعد القاع السابق
            sweep_idx = None
            sweep_low = prev_low
            for j in range(sw_idx + 2, min(n - 4, sw_idx + 30)):
                if lows[j] < prev_low:
                    # تحديث أعمق نقطة في السحب قبل الارتداد
                    local_end = min(n - 3, j + 5)
                    sub_min_rel = int(np.argmin(lows[j:local_end]))
                    sweep_idx = j + sub_min_rel
                    sweep_low = float(lows[sweep_idx])
                    break

            if sweep_idx is None:
                continue

            # 2. القمة المفصلية (آخر قمة واضحة قبل كسر القاع)
            pivot_slice = highs[sw_idx : sweep_idx]
            if len(pivot_slice) < 2:
                continue
            pivot_rel = int(np.argmax(pivot_slice))
            pivot_idx = sw_idx + pivot_rel
            pivot_high = float(highs[pivot_idx])
            if sweep_idx - pivot_idx < 2:
                continue

            # 3. MSS + Displacement: كسر القمة المفصلية بإغلاق قوي بعد القاع المسحوب
            mss_idx = None
            for k in range(sweep_idx + 1, min(n - 1, sweep_idx + 20)):
                if closes[k] > pivot_high:
                    mss_idx = k
                    break
            if mss_idx is None:
                continue

            # قياس قوة الانزياح (Displacement)
            leg_o = opens[sweep_idx + 1 : mss_idx + 1]
            leg_c = closes[sweep_idx + 1 : mss_idx + 1]
            leg_h = highs[sweep_idx + 1 : mss_idx + 1]
            leg_l = lows[sweep_idx + 1 : mss_idx + 1]
            ranges = np.maximum(leg_h - leg_l, 1e-9)
            body_ratios = np.abs(leg_c - leg_o) / ranges
            bull_candles = int(np.sum(leg_c > leg_o))
            avg_body_ratio = float(np.mean(body_ratios)) if len(body_ratios) > 0 else 0.0
            if avg_body_ratio < 0.42 or bull_candles == 0:
                continue

            # 4a. Bullish Breaker Block: آخر شمعة صاعدة في الساق الهابطة (بين pivot_idx و sweep_idx)
            breaker_idx = None
            for b in range(sweep_idx - 1, pivot_idx - 1, -1):
                if closes[b] > opens[b]:
                    breaker_idx = b
                    break
            if breaker_idx is None:
                continue
            breaker_low = float(lows[breaker_idx])
            breaker_high = float(highs[breaker_idx])

            # 4b. Bullish FVG في موجة الصعود (MSS)
            fvg_found = None
            search_end = min(n, mss_idx + 3)
            for f in range(max(2, sweep_idx + 2), search_end):
                if lows[f] > highs[f - 2]:
                    f_low = float(highs[f - 2])
                    f_high = float(lows[f])
                    o_low = max(f_low, breaker_low)
                    o_high = min(f_high, breaker_high)
                    if o_low <= o_high:
                        fvg_found = (f, f_low, f_high, o_low, o_high)
                        break

            if fvg_found is None:
                continue

            fvg_idx, fvg_low, fvg_high, overlap_low, overlap_high = fvg_found

            # التأكد أن السعر الحالي لم يكسر منطقة البريكر أو القاع المسحوب هبوطاً
            if np.min(closes[fvg_idx + 1 :]) < breaker_low * 0.997 if fvg_idx + 1 < n else False:
                continue
            if current_price < breaker_low * 0.998:
                continue

            # 5. شرط الاختبار الأول فقط (First Retest)
            # نحسب عدد المرات التي دخل فيها السعر منطقة التداخل ثم غادرها صعوداً بعد تشكيل الفجوة
            touch_bounces = 0
            in_zone = False
            for t in range(fvg_idx + 1, n - 1):
                if lows[t] <= overlap_high and highs[t] >= overlap_low:
                    in_zone = True
                elif in_zone and closes[t] > overlap_high * 1.001:
                    touch_bounces += 1
                    in_zone = False

            if strict_first_test and touch_bounces >= 1:
                continue

            # حساب الدخول، الوقف، والأهداف
            entry_price = (overlap_low + overlap_high) / 2.0 if use_midpoint_entry else overlap_high
            # لا معنى لصفقة شراء سعرها الحالي أقل بكثير من الوقف أو تجاوز الهدف بالفعل
            stop_loss = min(breaker_low, sweep_low) if (entry_price - sweep_low) <= (entry_price - breaker_low) * 1.35 else breaker_low
            stop_loss = stop_loss * 0.9985
            if stop_loss >= entry_price:
                continue

            # الهدف الأول: أقرب سيولة مقابلة واضحة (قمة سابقة واضحة أو 1:2 كحد أدنى)
            opposing_highs = [float(highs[h]) for h in swing_highs if h < pivot_idx and highs[h] > entry_price * 1.004]
            nearest_liq = min(opposing_highs) if opposing_highs else float(max(highs[mss_idx], pivot_high * 1.005))
            risk = entry_price - stop_loss
            min_t1 = entry_price + 2.0 * risk
            target_1 = max(nearest_liq, min_t1)

            htf_liq = _htf_opposing_liquidity(htf_df, entry_price, "شراء")
            target_2 = max(target_1 * 1.01, htf_liq) if htf_liq and htf_liq > target_1 else max(target_1 * 1.015, entry_price + 3.0 * risk)
            if fvg_idx + 1 < n and float(np.max(highs[fvg_idx + 1 :])) >= target_1:
                continue
            if abs((current_price - overlap_high) / entry_price) * 100 > 5.0:
                continue
            rr_ratio = round((target_1 - entry_price) / risk, 2)

            # التحقق من حالة السعر مقارنة بمنطقة الدخول
            dist_pct = ((current_price - overlap_high) / entry_price) * 100
            if overlap_low <= current_price <= overlap_high * 1.003:
                entry_state = "🎯 داخل منطقة التداخل الآن"
            elif current_price > overlap_high and dist_pct <= 2.2:
                entry_state = f"⏳ بانتظار العودة للاختبار (+{dist_pct:.2f}%)"
            elif current_price > overlap_high:
                entry_state = f"🚀 بعيد عن المنطقة (+{dist_pct:.2f}%)"
            else:
                entry_state = "⚠️ عند الحد السفلي للمنطقة"

            htf_ok, htf_note = check_htf_confluence(htf_df, overlap_low, "شراء")

            # التقييم 0 - 100%
            score = 45  # اكتمال Sweep + MSS + Breaker + FVG
            disp_pts = 20 if avg_body_ratio >= 0.62 else (14 if avg_body_ratio >= 0.50 else 8)
            htf_pts = 20 if htf_ok else 0
            first_test_pts = 15 if touch_bounces == 0 else 5
            score += disp_pts + htf_pts + first_test_pts

            best_setup = {
                "direction": "شراء",
                "current_price": current_price,
                "sweep_level": prev_low,
                "pivot_level": pivot_high,
                "breaker_zone": (breaker_low, breaker_high),
                "fvg_zone": (fvg_low, fvg_high),
                "overlap_zone": (overlap_low, overlap_high),
                "entry": entry_price,
                "stop_loss": stop_loss,
                "target_1": target_1,
                "target_2": target_2,
                "rr_ratio": rr_ratio,
                "displacement_pct": round(avg_body_ratio * 100, 1),
                "htf_ok": htf_ok,
                "htf_note": htf_note,
                "first_test": touch_bounces == 0,
                "entry_state": entry_state,
                "dist_pct": round(abs(dist_pct), 2),
                "score": min(100, score),
            }
            break

    else:
        # حالة البيع (Bearish Unicorn)
        for sw_idx in reversed(swing_highs):
            if sw_idx < 6 or sw_idx > n - 8:
                continue
            prev_high = float(highs[sw_idx])

            sweep_idx = None
            sweep_high = prev_high
            for j in range(sw_idx + 2, min(n - 4, sw_idx + 30)):
                if highs[j] > prev_high:
                    local_end = min(n - 3, j + 5)
                    sub_max_rel = int(np.argmax(highs[j:local_end]))
                    sweep_idx = j + sub_max_rel
                    sweep_high = float(highs[sweep_idx])
                    break

            if sweep_idx is None:
                continue

            pivot_slice = lows[sw_idx : sweep_idx]
            if len(pivot_slice) < 2:
                continue
            pivot_rel = int(np.argmin(pivot_slice))
            pivot_idx = sw_idx + pivot_rel
            pivot_low = float(lows[pivot_idx])
            if sweep_idx - pivot_idx < 2:
                continue

            mss_idx = None
            for k in range(sweep_idx + 1, min(n - 1, sweep_idx + 20)):
                if closes[k] < pivot_low:
                    mss_idx = k
                    break
            if mss_idx is None:
                continue

            leg_o = opens[sweep_idx + 1 : mss_idx + 1]
            leg_c = closes[sweep_idx + 1 : mss_idx + 1]
            leg_h = highs[sweep_idx + 1 : mss_idx + 1]
            leg_l = lows[sweep_idx + 1 : mss_idx + 1]
            ranges = np.maximum(leg_h - leg_l, 1e-9)
            body_ratios = np.abs(leg_c - leg_o) / ranges
            bear_candles = int(np.sum(leg_c < leg_o))
            avg_body_ratio = float(np.mean(body_ratios)) if len(body_ratios) > 0 else 0.0
            if avg_body_ratio < 0.42 or bear_candles == 0:
                continue

            # Bearish Breaker Block: آخر شمعة هابطة في الساق الصاعدة قبل السحب
            breaker_idx = None
            for b in range(sweep_idx - 1, pivot_idx - 1, -1):
                if closes[b] < opens[b]:
                    breaker_idx = b
                    break
            if breaker_idx is None:
                continue
            breaker_low = float(lows[breaker_idx])
            breaker_high = float(highs[breaker_idx])

            # Bearish FVG في موجة الهبوط (MSS)
            fvg_found = None
            search_end = min(n, mss_idx + 3)
            for f in range(max(2, sweep_idx + 2), search_end):
                if highs[f] < lows[f - 2]:
                    f_low = float(highs[f])
                    f_high = float(lows[f - 2])
                    o_low = max(f_low, breaker_low)
                    o_high = min(f_high, breaker_high)
                    if o_low <= o_high:
                        fvg_found = (f, f_low, f_high, o_low, o_high)
                        break

            if fvg_found is None:
                continue

            fvg_idx, fvg_low, fvg_high, overlap_low, overlap_high = fvg_found

            if np.max(closes[fvg_idx + 1 :]) > breaker_high * 1.003 if fvg_idx + 1 < n else False:
                continue
            if current_price > breaker_high * 1.002:
                continue

            touch_bounces = 0
            in_zone = False
            for t in range(fvg_idx + 1, n - 1):
                if lows[t] <= overlap_high and highs[t] >= overlap_low:
                    in_zone = True
                elif in_zone and closes[t] < overlap_low * 0.999:
                    touch_bounces += 1
                    in_zone = False

            if strict_first_test and touch_bounces >= 1:
                continue

            entry_price = (overlap_low + overlap_high) / 2.0 if use_midpoint_entry else overlap_low
            stop_loss = max(breaker_high, sweep_high) if (sweep_high - entry_price) <= (breaker_high - entry_price) * 1.35 else breaker_high
            stop_loss = stop_loss * 1.0015
            if stop_loss <= entry_price:
                continue

            opposing_lows = [float(lows[l]) for l in swing_lows if l < pivot_idx and lows[l] < entry_price * 0.996]
            nearest_liq = max(opposing_lows) if opposing_lows else float(min(lows[mss_idx], pivot_low * 0.995))
            risk = stop_loss - entry_price
            min_t1 = entry_price - 2.0 * risk
            target_1 = min(nearest_liq, min_t1)

            htf_liq = _htf_opposing_liquidity(htf_df, entry_price, "بيع")
            target_2 = min(target_1 * 0.99, htf_liq) if htf_liq and htf_liq < target_1 else min(target_1 * 0.985, entry_price - 3.0 * risk)
            if fvg_idx + 1 < n and float(np.min(lows[fvg_idx + 1 :])) <= target_1:
                continue
            if abs((overlap_low - current_price) / entry_price) * 100 > 5.0:
                continue
            rr_ratio = round((entry_price - target_1) / risk, 2)

            dist_pct = ((overlap_low - current_price) / entry_price) * 100
            if overlap_low * 0.997 <= current_price <= overlap_high:
                entry_state = "🎯 داخل منطقة التداخل الآن"
            elif current_price < overlap_low and dist_pct <= 2.2:
                entry_state = f"⏳ بانتظار الارتداد للاختبار (-{dist_pct:.2f}%)"
            elif current_price < overlap_low:
                entry_state = f"📉 بعيد عن المنطقة (-{dist_pct:.2f}%)"
            else:
                entry_state = "⚠️ عند الحد العلوي للمنطقة"

            htf_ok, htf_note = check_htf_confluence(htf_df, overlap_high, "بيع")

            score = 45
            disp_pts = 20 if avg_body_ratio >= 0.62 else (14 if avg_body_ratio >= 0.50 else 8)
            htf_pts = 20 if htf_ok else 0
            first_test_pts = 15 if touch_bounces == 0 else 5
            score += disp_pts + htf_pts + first_test_pts

            best_setup = {
                "direction": "بيع",
                "current_price": current_price,
                "sweep_level": prev_high,
                "pivot_level": pivot_low,
                "breaker_zone": (breaker_low, breaker_high),
                "fvg_zone": (fvg_low, fvg_high),
                "overlap_zone": (overlap_low, overlap_high),
                "entry": entry_price,
                "stop_loss": stop_loss,
                "target_1": target_1,
                "target_2": target_2,
                "rr_ratio": rr_ratio,
                "displacement_pct": round(avg_body_ratio * 100, 1),
                "htf_ok": htf_ok,
                "htf_note": htf_note,
                "first_test": touch_bounces == 0,
                "entry_state": entry_state,
                "dist_pct": round(abs(dist_pct), 2),
                "score": min(100, score),
            }
            break

    return best_setup


def scan_symbol(
    symbol: str,
    exec_tf: str,
    htf_tf: str,
    direction_mode: str,
    use_midpoint_entry: bool,
    strict_first_test: bool,
) -> list[dict]:
    orig_symbol = symbol.upper().strip()
    symbol = normalize_symbol(orig_symbol)
    df = fetch_ohlcv(symbol, exec_tf, period="15d" if exec_tf == "15m" else "7d")
    if df.empty or len(df) < 40:
        return []
    htf_df = fetch_ohlcv(symbol, htf_tf, period="60d" if htf_tf == "4h" else "180d")

    directions = ["شراء", "بيع"] if direction_mode == "شراء + بيع" else (["شراء"] if direction_mode == "شراء فقط" else ["بيع"])
    found = []
    for d in directions:
        res = detect_unicorn_setup(
            df=df,
            htf_df=htf_df,
            direction=d,
            use_midpoint_entry=use_midpoint_entry,
            strict_first_test=strict_first_test,
        )
        if res:
            res["symbol"] = orig_symbol if orig_symbol == symbol else f"{orig_symbol} ({symbol})"
            res["timeframe"] = exec_tf
            found.append(res)
    return found


# ==============================================================================
# حالة السوق العامة (SPY + QQQ + VIX + القاما التقديري GEX)
# ==============================================================================
def _bs_gamma(spot: float, strike: float, t_years: float, iv: float) -> float:
    if spot <= 0 or strike <= 0 or t_years <= 0 or iv <= 0:
        return 0.0
    try:
        sqrt_t = math.sqrt(t_years)
        d1 = (math.log(spot / strike) + 0.5 * (iv ** 2) * t_years) / (iv * sqrt_t)
        nd1 = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
        return nd1 / (spot * iv * sqrt_t)
    except Exception:
        return 0.0


def _compute_spy_gex(spot: float) -> dict:
    res = {"available": False, "net_gex_m": 0.0, "label": "غير متاح", "call_wall": None, "put_wall": None}
    if spot <= 0:
        return res
    try:
        tk = yf.Ticker("SPY")
        exps = tk.options
        if not exps:
            return res
        now_dt = datetime.utcnow()
        net_gex = 0.0
        call_scores = {}
        put_scores = {}

        for exp_str in exps[:2]:
            exp_dt = datetime.strptime(exp_str, "%Y-%m-%d")
            dte = max((exp_dt - now_dt).total_seconds() / 86400.0, 0.5)
            t_years = dte / 365.0
            chain = tk.option_chain(exp_str)

            for _, row in chain.calls.iterrows():
                k = float(row.get("strike", 0) or 0)
                oi = float(row.get("openInterest", 0) or 0)
                iv = float(row.get("impliedVolatility", 0) or 0)
                if oi <= 0 or iv <= 0 or abs(k - spot) / spot > 0.08:
                    continue
                g = _bs_gamma(spot, k, t_years, iv)
                gex_val = oi * g * 100.0 * (spot ** 2) * 0.01
                net_gex += gex_val
                call_scores[k] = call_scores.get(k, 0.0) + gex_val

            for _, row in chain.puts.iterrows():
                k = float(row.get("strike", 0) or 0)
                oi = float(row.get("openInterest", 0) or 0)
                iv = float(row.get("impliedVolatility", 0) or 0)
                if oi <= 0 or iv <= 0 or abs(k - spot) / spot > 0.08:
                    continue
                g = _bs_gamma(spot, k, t_years, iv)
                gex_val = oi * g * 100.0 * (spot ** 2) * 0.01
                net_gex -= gex_val
                put_scores[k] = put_scores.get(k, 0.0) + gex_val

        net_m = net_gex / 1_000_000.0
        call_wall = max(call_scores, key=call_scores.get) if call_scores else None
        put_wall = max(put_scores, key=put_scores.get) if put_scores else None
        res["available"] = bool(call_scores or put_scores)
        res["net_gex_m"] = round(net_m, 1)
        res["call_wall"] = call_wall
        res["put_wall"] = put_wall
        res["label"] = f"موجب ({net_m:+.1f}M)" if net_m >= 0 else f"سالب ({net_m:+.1f}M)"
        return res
    except Exception:
        return res


def _index_trend_score(df: pd.DataFrame) -> tuple[float, float, str]:
    if df is None or len(df) < 55:
        return 0.0, 15.0, "غير متاح"
    close = df["Close"]
    price = float(close.iloc[-1])
    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
    pts = 0.0
    if price > ema20:
        pts += 15.0
    if ema20 > ema50:
        pts += 15.0
    if pts == 30.0:
        lbl = "صاعد"
    elif pts == 15.0:
        lbl = "متذبذب"
    else:
        lbl = "هابط"
    return price, pts, lbl


def compute_market_regime() -> dict:
    with ThreadPoolExecutor(max_workers=4) as ex:
        f_spy = ex.submit(fetch_ohlcv, "SPY", "1h", "30d")
        f_qqq = ex.submit(fetch_ohlcv, "QQQ", "1h", "30d")
        f_vix = ex.submit(fetch_ohlcv, "^VIX", "1d", "10d")
        spy_df = f_spy.result()
        qqq_df = f_qqq.result()
        vix_df = f_vix.result()

    spy_price, spy_pts, spy_lbl = _index_trend_score(spy_df)
    qqq_price, qqq_pts, qqq_lbl = _index_trend_score(qqq_df)

    vix_val = 0.0
    vix_chg = 0.0
    vix_pts = 12.5
    vix_lbl = "غير متاح"
    if vix_df is not None and len(vix_df) >= 2:
        vix_val = float(vix_df["Close"].iloc[-1])
        prev_vix = float(vix_df["Close"].iloc[-2])
        vix_chg = ((vix_val - prev_vix) / max(prev_vix, 1e-9)) * 100.0
        if vix_val < 16:
            vix_pts = 25.0
        elif vix_val < 20:
            vix_pts = 18.0
        elif vix_val < 25:
            vix_pts = 10.0
        else:
            vix_pts = 3.0
        if vix_chg >= 3.0:
            vix_pts = max(0.0, vix_pts - 5.0)
        elif vix_chg <= -2.0:
            vix_pts = min(25.0, vix_pts + 3.0)
        vix_lbl = f"{vix_val:.2f} ({vix_chg:+.1f}%)"

    gex_info = _compute_spy_gex(spy_price)
    if gex_info["available"]:
        gex_pts = 15.0 if gex_info["net_gex_m"] >= 0 else 4.0
        buy_pct = int(round(spy_pts + qqq_pts + vix_pts + gex_pts))
    else:
        raw = spy_pts + qqq_pts + vix_pts
        buy_pct = int(round((raw / 85.0) * 100.0))

    buy_pct = max(0, min(100, buy_pct))
    if buy_pct >= 65:
        verdict = "شراء (Risk-On)"
        verdict_cls = "pill-green"
    elif buy_pct >= 40:
        verdict = "محايد (حذر)"
        verdict_cls = "pill-gold"
    else:
        verdict = "بيع (Risk-Off)"
        verdict_cls = "pill-red"

    return {
        "verdict": verdict,
        "verdict_cls": verdict_cls,
        "buy_pct": buy_pct,
        "spy_price": spy_price,
        "spy_lbl": spy_lbl,
        "qqq_price": qqq_price,
        "qqq_lbl": qqq_lbl,
        "vix_lbl": vix_lbl,
        "gex": gex_info,
    }


def update_active_trades_status() -> None:
    df = load_trades()
    if df.empty or not df["status"].isin(["نشطة", "بانتظار الدخول ⏳"]).any():
        return

    changed = False
    active_idxs = df[df["status"].isin(["نشطة", "بانتظار الدخول ⏳"])].index.tolist()
    for idx in active_idxs:
        sym = str(df.loc[idx, "symbol"])
        direction = str(df.loc[idx, "direction"])
        entry = float(df.loc[idx, "entry"])
        sl = float(df.loc[idx, "stop_loss"])
        t1 = float(df.loc[idx, "target_1"])
        open_str = str(df.loc[idx, "open_time"])

        bars = fetch_ohlcv(normalize_symbol(sym.split(" (")[0]), "1m", period="5d")
        if bars.empty:
            continue

        try:
            open_dt = pd.to_datetime(open_str)
            if bars.index.tz is not None:
                open_dt = open_dt.tz_localize(bars.index.tz)
            bars = bars[bars.index >= open_dt]
        except Exception:
            pass

        if bars.empty:
            continue

        curr_status = str(df.loc[idx, "status"])
        for _, row in bars.iterrows():
            hi = float(row["High"])
            lo = float(row["Low"])
            if curr_status == "بانتظار الدخول ⏳":
                if direction == "بيع":
                    if lo <= t1:
                        df.loc[idx, "status"] = "ملغاة (فاتت) ⚪"
                        df.loc[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                        df.loc[idx, "pnl_pct"] = 0.0
                        changed = True
                        break
                    if hi >= entry:
                        curr_status = "نشطة"
                        df.loc[idx, "status"] = "نشطة"
                        changed = True
                else:
                    if hi >= t1:
                        df.loc[idx, "status"] = "ملغاة (فاتت) ⚪"
                        df.loc[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                        df.loc[idx, "pnl_pct"] = 0.0
                        changed = True
                        break
                    if lo <= entry:
                        curr_status = "نشطة"
                        df.loc[idx, "status"] = "نشطة"
                        changed = True
            if curr_status == "نشطة":
                hit = None
                if direction == "بيع":
                    if hi >= sl:
                        hit = ("وقف خسارة ❌", sl, ((entry - sl) / entry) * 100.0)
                    elif lo <= t1:
                        hit = ("هدف 1 ✅", t1, ((entry - t1) / entry) * 100.0)
                else:
                    if lo <= sl:
                        hit = ("وقف خسارة ❌", sl, ((sl - entry) / entry) * 100.0)
                    elif hi >= t1:
                        hit = ("هدف 1 ✅", t1, ((t1 - entry) / entry) * 100.0)
                if hit:
                    st_lbl, ex_p, pnl = hit
                    df.loc[idx, "status"] = st_lbl
                    df.loc[idx, "exit_price"] = ex_p
                    df.loc[idx, "pnl_pct"] = round(pnl, 2)
                    df.loc[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                    changed = True
                    fmt = ".4f" if ex_p < 10 else ".2f"
                    send_telegram_message(
                        f"🫆 <b>CARLOS TERMINAL</b>\n"
                        f"🔔 تحديث صفقة <b>{sym}</b> ({direction})\n"
                        f"الحالة: <b>{st_lbl}</b> عند <code>{ex_p:{fmt}}</code> | العائد: <b>{pnl:+.2f}%</b>"
                    )
                    break

    if changed:
        save_trades(df)


# ==============================================================================
# الشريط الجانبي (إعدادات نموذج اليونيكورن)
# ==============================================================================
US_STOCKS_DEFAULT = "SPX, NDX, SPY, QQQ, NVDA, AAPL, TSLA, MSFT, AMZN, META, GOOGL, CRWD, RDDT, XOM, ARM, FSLR, ANET, AVGO, LOW, SBUX, DLTR, CVX, SPCX, ADBE, SNDX, MRVL, KLAC, AEM, ZM, NUE, APD, QCOM, SHOP, ABNB, LYFT, SNOW, DOCU, CSCO, INTC"
FUTURES_DEFAULT = "ES=F, NQ=F, CL=F, YM=F, GC=F, BTC-USD, ETH-USD"
CRYPTO_GOLD_DEFAULT = "BTC-USD, ETH-USD, SOL-USD, XRP-USD, GC=F, SI=F, NQ=F, ES=F"

if "unicorn_market" not in st.session_state:
    st.session_state["unicorn_market"] = "الأسهم الأمريكية"
if "unicorn_tickers" not in st.session_state:
    st.session_state["unicorn_tickers"] = US_STOCKS_DEFAULT

with st.sidebar:
    st.header("🫆 إعدادات CARLOS TERMINAL")
    _ak, _as = _get_alpaca_config()
    if _ak and _as:
        st.success("⚡ تغذية الأسهم الأمريكية: Alpaca (لحظي)")
    else:
        st.caption("📡 تغذية الأسهم: yfinance (أضف ALPACA_API_KEY في Secrets للأسعار اللحظية)")

    market_options = ["الأسهم الأمريكية", "قائمة الفيوتشر (Futures)", "العملات الرقمية والذهب والمؤشرات"]
    curr_idx = market_options.index(st.session_state["unicorn_market"]) if st.session_state["unicorn_market"] in market_options else 0
    market_choice = st.radio(
        "اختر السوق:",
        market_options,
        index=curr_idx,
    )
    if market_choice != st.session_state["unicorn_market"]:
        st.session_state["unicorn_market"] = market_choice
        if market_choice == "الأسهم الأمريكية":
            st.session_state["unicorn_tickers"] = US_STOCKS_DEFAULT
        elif market_choice == "قائمة الفيوتشر (Futures)":
            st.session_state["unicorn_tickers"] = FUTURES_DEFAULT
        else:
            st.session_state["unicorn_tickers"] = CRYPTO_GOLD_DEFAULT
        st.session_state.pop("unicorn_results", None)
        st.rerun()

    if market_choice == "الأسهم الأمريكية":
        if st.button("🔥 جلب أعلى 5 أسهم أمريكية صعوداً", use_container_width=True):
            top5 = fetch_top_5_us_stock_gainers()
            if top5:
                curr = [t.strip().upper() for t in st.session_state["unicorn_tickers"].split(",") if t.strip()]
                labels = []
                for sym, pct in top5:
                    if sym not in curr:
                        curr.append(sym)
                    labels.append(f"{sym} (+{pct}%)")
                st.session_state["unicorn_tickers"] = ", ".join(curr)
                st.session_state["unicorn_top5_msg"] = "تمت إضافة: " + " | ".join(labels)
                st.session_state.pop("unicorn_results", None)
                st.rerun()
            else:
                st.warning("تعذر جلب الأسهم الصاعدة حالياً، حاول أثناء ساعات التداول.")
        if "unicorn_top5_msg" in st.session_state:
            st.success(st.session_state["unicorn_top5_msg"])

    tickers_input = st.text_area(
        "الرموز المستهدفة (مفصولة بفاصلة):",
        key="unicorn_tickers",
        height=95,
    )

    exec_tf = st.selectbox("فريم الدخول (التنفيذ):", ["15m", "5m"], index=0)
    htf_tf = st.selectbox("فريم التوافق الأعلى (HTF):", ["4h", "1d"], index=0)
    direction_mode = st.selectbox("اتجاه الصفقات:", ["شراء + بيع", "شراء فقط", "بيع فقط"], index=0)

    use_midpoint = st.checkbox("دخول 50% منتصف التداخل (بدلاً من بدايته)", value=False)
    strict_first = st.checkbox("شرط الاختبار الأول فقط (استبعاد المناطق المختبرة)", value=True)
    min_score = st.slider("الحد الأدنى لقوة النموذج (%):", 45, 95, 60, step=5)
    auto_log = st.checkbox("تسجيل الصفقات الجديدة تلقائياً (A+ / B)", value=True)
    tg_alerts = st.checkbox("🔔 إرسال تنبيه تلغرام للإشارات الجديدة", value=True)

    _tg_tok, _tg_cid = _get_telegram_config()
    if _tg_tok and _tg_cid:
        st.success("✈️ بوت التلغرام متصل")
        if st.button("🔔 إرسال تنبيه تجريبي للتلغرام", use_container_width=True):
            ok, detail = send_telegram_message_detail("🫆 <b>اختبار ناجح!</b>\nتم ربط شاشة نموذج اليونيكورن ببوت التلغرام بنجاح.")
            if ok:
                st.success("تم إرسال الرسالة التجريبية بنجاح!")
            else:
                st.error(f"تعذر الإرسال: {detail}")
    else:
        st.caption("✈️ لتفعيل التلغرام أضف TELEGRAM_BOT_TOKEN و TELEGRAM_CHAT_ID في Secrets")

    run_scan_btn = st.button("🔍 فحص نموذج اليونيكورن الآن", type="primary", use_container_width=True)


# ==============================================================================
# التبويبات الرئيسية
# ==============================================================================
tab1, tab2, tab3 = st.tabs(["🫆 نتائج الفحص المباشر", "📓 سجل الصفقات والتتبع", "📊 الإحصائيات الأسبوعية (7 أيام)"])

symbols = [s.strip().upper() for s in tickers_input.split(",") if s.strip()]

with tab1:
    top_btn = st.button("🔄 تحديث وفحص نموذج اليونيكورن الآن", use_container_width=True)

if run_scan_btn or top_btn or "unicorn_results" not in st.session_state:
    with tab1:
        with st.spinner("⏳ جاري فحص سحب السيولة + MSS + تداخل البريكر والفجوة..."):
            results = []
            with ThreadPoolExecutor(max_workers=8) as ex:
                futures = [
                    ex.submit(scan_symbol, sym, exec_tf, htf_tf, direction_mode, use_midpoint, strict_first)
                    for sym in symbols
                ]
                for fut in futures:
                    try:
                        results.extend(fut.result())
                    except Exception:
                        pass
            results.sort(key=lambda x: x["score"], reverse=True)
            st.session_state["unicorn_results"] = results

            regime_now = compute_market_regime()
            if auto_log:
                for item in results:
                    if item["score"] >= 65:
                        oz = f"{item['overlap_zone'][0]:.4f} - {item['overlap_zone'][1]:.4f}"
                        init_st = "نشطة" if "داخل منطقة التداخل" in item.get("entry_state", "") else "بانتظار الدخول ⏳"
                        add_trade(
                            symbol=item["symbol"],
                            direction=item["direction"],
                            timeframe=item["timeframe"],
                            overlap_zone=oz,
                            htf_confluence=item["htf_note"],
                            score=item["score"],
                            entry=item["entry"],
                            sl=item["stop_loss"],
                            t1=item["target_1"],
                            t2=item["target_2"],
                            rr=item["rr_ratio"],
                            market_align=classify_market_alignment(item["direction"], regime_now),
                            initial_status=init_st,
                        )
        st.session_state["unicorn_market_regime"] = regime_now
        if tg_alerts and _get_telegram_config()[0]:
            sent_keys = st.session_state.setdefault("unicorn_tg_sent", set())
            for item in results:
                if item["score"] >= min_score:
                    oz = f"{item['overlap_zone'][0]:.4f}-{item['overlap_zone'][1]:.4f}"
                    akey = f"{item['symbol']}|{item['direction']}|{item['timeframe']}|{oz}"
                    if akey not in sent_keys:
                        if send_telegram_message(format_unicorn_telegram_alert(item, regime_now)):
                            sent_keys.add(akey)
        update_active_trades_status()


results = st.session_state.get("unicorn_results", [])
filtered_results = [r for r in results if r["score"] >= min_score]

with tab1:
    regime = st.session_state.get("unicorn_market_regime")
    if regime:
        gex = regime["gex"]
        walls_txt = ""
        if gex.get("call_wall") and gex.get("put_wall"):
            walls_txt = f" | Put Wall: {gex['put_wall']:.0f} / Call Wall: {gex['call_wall']:.0f}"
        st.markdown(
            f"""
            <div class="unicorn-card" style="border-color:#334155;">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:6px;">
                    <strong style="font-size:1.05rem; color:#ffffff;">🧭 حالة السوق العامة (توقّع الاتجاه): <span class="{regime['verdict_cls']}">{regime['verdict']}</span></strong>
                    <span class="pill-purple">نسبة الترجيح الشرائي: {regime['buy_pct']}%</span>
                </div>
                <div style="font-size:0.9rem; color:#cbd5e1; line-height:1.7;">
                    <b>SPY:</b> {regime['spy_price']:.2f} ({regime['spy_lbl']}) &nbsp;|&nbsp;
                    <b>QQQ:</b> {regime['qqq_price']:.2f} ({regime['qqq_lbl']}) &nbsp;|&nbsp;
                    <b>VIX:</b> {regime['vix_lbl']} &nbsp;|&nbsp;
                    <b>القاما التقديري (SPY GEX):</b> {gex['label']}{walls_txt}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("الرموز المفحوصة", len(symbols))
    c2.metric("نماذج اليونيكورن المكتملة", len(filtered_results))
    buy_cnt = sum(1 for r in filtered_results if r["direction"] == "شراء")
    sell_cnt = sum(1 for r in filtered_results if r["direction"] == "بيع")
    c3.metric("فرص الشراء / البيع", f"{buy_cnt} 🟢 / {sell_cnt} 🔴")
    best_sc = max([r["score"] for r in filtered_results], default=0)
    c4.metric("أعلى تقييم", f"{best_sc}%")

    if not filtered_results:
        st.info("لم يتم رصد نموذج يونيكورن مكتمل (Sweep + MSS + تداخل Breaker و FVG) ضمن الإعدادات الحالية.")
    else:
        for r in filtered_results:
            dir_pill = (
                '<span class="pill-green">شراء (Bullish Unicorn)</span>'
                if r["direction"] == "شراء"
                else '<span class="pill-red">بيع (Bearish Unicorn)</span>'
            )
            grade = "A+" if r["score"] >= 80 else ("B" if r["score"] >= 65 else "C")
            grade_pill = (
                f'<span class="pill-purple">تقييم {r["score"]}% ({grade})</span>'
                if r["score"] >= 80
                else f'<span class="pill-gold">تقييم {r["score"]}% ({grade})</span>'
            )
            htf_pill = (
                f'<span class="pill-green">✅ {htf_tf}: متوافق</span>'
                if r["htf_ok"]
                else f'<span class="pill-neutral">{htf_tf}: مستقل</span>'
            )
            first_pill = '<span class="pill-green">🔥 الاختبار الأول</span>' if r["first_test"] else '<span class="pill-neutral">مختبر</span>'

            ideal_pill = ""
            card_border = "#1e293b"
            if regime and regime["gex"].get("available"):
                gex_val = regime["gex"].get("net_gex_m", 0)
                if gex_val >= 0:
                    dir_aligned = (
                        (r["direction"] == "شراء" and regime["buy_pct"] >= 55)
                        or (r["direction"] == "بيع" and regime["buy_pct"] <= 45)
                    )
                    if dir_aligned and r["score"] >= 70:
                        ideal_pill = '<span class="pill-green" style="border: 1px solid #34d399;">✨ دخول مثالي (GEX+ متوافق)</span>'
                        card_border = "#10b981"
                    else:
                        ideal_pill = '<span class="pill-green">🛡️ GEX+ مستقر</span>'
                else:
                    if r["direction"] == "بيع" and regime["buy_pct"] <= 45 and r["score"] >= 70:
                        ideal_pill = '<span class="pill-red" style="border: 1px solid #f87171;">🔥 بيع مثالي (GEX- متسارع)</span>'
                        card_border = "#ef4444"
                    else:
                        ideal_pill = '<span class="pill-gold">⚡ GEX- تقلب عالٍ</span>'

            fmt = ".4f" if r["entry"] < 10 else ".2f"
            o_lo, o_hi = r["overlap_zone"]
            b_lo, b_hi = r["breaker_zone"]
            f_lo, f_hi = r["fvg_zone"]

            st.markdown(
                f"""
                <div class="unicorn-card" style="border-color:{card_border};">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; margin-bottom:8px;">
                        <strong style="font-size:1.1rem; color:#ffffff;">{r["symbol"]} ({r["timeframe"]}) — السعر: {r["current_price"]:{fmt}}</strong>
                        <div>{dir_pill} {grade_pill} {htf_pill} {first_pill} {ideal_pill}</div>
                    </div>
                    <div style="font-size:0.92rem; color:#cbd5e1; line-height:1.8;">
                        <b>حالة الدخول:</b> {r["entry_state"]}<br>
                        <b>منطقة التداخل الذهبية (Breaker ∩ FVG):</b> <code>{o_lo:{fmt}} – {o_hi:{fmt}}</code>
                        (البريكر: {b_lo:{fmt}}–{b_hi:{fmt}} | الفجوة: {f_lo:{fmt}}–{f_hi:{fmt}})<br>
                        <b>سحب السيولة:</b> {r["sweep_level"]:{fmt}} | <b>كسر الهيكل (MSS):</b> {r["pivot_level"]:{fmt}} (قوة الانزياح: {r["displacement_pct"]}%)<br>
                        <b>الأمر المعلق (Entry):</b> <code>{r["entry"]:{fmt}}</code> |
                        <b>وقف الخسارة (SL):</b> <code>{r["stop_loss"]:{fmt}}</code> |
                        <b>الهدف 1 (أقرب سيولة):</b> <code>{r["target_1"]:{fmt}}</code> |
                        <b>الهدف 2 (HTF):</b> <code>{r["target_2"]:{fmt}}</code> |
                        <b>العائد/المخاطرة:</b> <b>1:{r["rr_ratio"]}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

with tab2:
    col_a, col_b = st.columns([3, 1])
    with col_b:
        if st.button("🔄 تحديث حالة الصفقات الآن", use_container_width=True):
            update_active_trades_status()
            st.rerun()

    trades_df = load_trades()
    if trades_df.empty:
        st.info("لا توجد صفقات مسجلة في سجل اليونيكورن بعد.")
    else:
        st.dataframe(trades_df.sort_values(by="id", ascending=False), use_container_width=True, hide_index=True)

def _build_breakdown_table(df_closed: pd.DataFrame, group_col: str, col_title: str) -> pd.DataFrame:
    if df_closed.empty:
        return pd.DataFrame(columns=[col_title, "المغلقة", "الرابحة", "نسبة النجاح", "صافي العائد"])
    rows = []
    for key, grp in df_closed.groupby(group_col, dropna=False):
        label = str(key).strip() or "غير مصنف"
        total = len(grp)
        wins = int(grp["status"].str.contains("✅", na=False).sum())
        wr = (wins / total * 100.0) if total > 0 else 0.0
        pnl = float(grp["pnl_pct"].sum())
        rows.append({
            col_title: label,
            "المغلقة": total,
            "الرابحة": wins,
            "نسبة النجاح": f"{wr:.1f}%",
            "صافي العائد": f"{pnl:+.2f}%",
        })
    return pd.DataFrame(rows).sort_values(by="المغلقة", ascending=False)


with tab3:
    trades_df = load_trades()
    if trades_df.empty:
        st.info("لا توجد بيانات كافية للإحصائيات الأسبوعية بعد.")
    else:
        market_filter = st.radio(
            "تصفية حسب السوق",
            options=["الكل", "أسهم", "فيوتشر", "عملات"],
            horizontal=True,
            key="tab3_market_filter",
        )
        trades_df["open_dt"] = pd.to_datetime(trades_df["open_time"], errors="coerce")
        cutoff = datetime.now() - timedelta(days=7)
        week_df = trades_df[trades_df["open_dt"] >= cutoff].copy()
        if market_filter != "الكل":
            week_df = week_df[week_df["market_type"] == market_filter].copy()

        non_closed = {"نشطة", "بانتظار الدخول ⏳", "ملغاة (فاتت) ⚪"}
        closed_w = week_df[~week_df["status"].isin(non_closed)].copy()
        pending_cnt = int((week_df["status"] == "بانتظار الدخول ⏳").sum())
        active_cnt = int((week_df["status"] == "نشطة").sum())
        missed_cnt = int((week_df["status"] == "ملغاة (فاتت) ⚪").sum())

        wins_w = closed_w[closed_w["status"].str.contains("✅", na=False)]
        win_rate = (len(wins_w) / len(closed_w) * 100.0) if len(closed_w) > 0 else 0.0
        total_pnl = float(closed_w["pnl_pct"].sum()) if len(closed_w) > 0 else 0.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("صفقات الأسبوع", len(week_df))
        m2.metric("الصفقات المغلقة (الفعلية)", len(closed_w))
        m3.metric("نسبة النجاح (Win Rate)", f"{win_rate:.1f}%")
        m4.metric("صافي العائد (%)", f"{total_pnl:+.2f}%")

        st.caption(
            f"⏳ بانتظار الدخول: {pending_cnt}  |  🟢 نشطة حالياً: {active_cnt}  |  ⚪ ملغاة (فاتت): {missed_cnt}"
        )

        if closed_w.empty:
            st.info("لا توجد صفقات مغلقة ضمن هذا الفلتر حتى الآن.")
        else:
            st.subheader("🧭 مقارنة الأداء: مع اتجاه السوق vs عكس الاتجاه")
            st.dataframe(
                _build_breakdown_table(closed_w, "market_align", "التوافق مع السوق"),
                use_container_width=True,
                hide_index=True,
            )

            c_left, c_right = st.columns(2)
            with c_left:
                st.subheader("⭐ مقارنة التقييم (A+ مقابل B)")
                closed_w["grade_bucket"] = closed_w["score"].apply(
                    lambda s: "A+ (80%+)" if int(s) >= 80 else ("B (65-79%)" if int(s) >= 65 else "C (<65%)")
                )
                st.dataframe(
                    _build_breakdown_table(closed_w, "grade_bucket", "التقييم"),
                    use_container_width=True,
                    hide_index=True,
                )
            with c_right:
                st.subheader("⏱️ مقارنة الفريم الأكبر (4h)")
                closed_w["htf_bucket"] = closed_w["htf_confluence"].apply(
                    lambda txt: "4h متوافق ✅" if any(k in str(txt) for k in ("متوافق", "منطقة طلب", "منطقة عرض", "سحب سيولة")) else "مستقل (بدون دعم 4h)"
                )
                st.dataframe(
                    _build_breakdown_table(closed_w, "htf_bucket", "حالة الفريم الأكبر"),
                    use_container_width=True,
                    hide_index=True,
                )
