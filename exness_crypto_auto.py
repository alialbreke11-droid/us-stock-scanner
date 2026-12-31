import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

# ==============================================================================
# CARLOS EXNESS 13 — UNICORN 15m/4h LIVE BOT (Binance Free + Gold + Gemini AI)
# نتائج الاختبار التاريخي (180 يوم): 1455 صفقة | +258.67R | PF 1.26 | DD -39.06R
# ملاحظة: يحتفظ بنفس أعمدة exness_crypto_trades.csv لتعمل شاشة Streamlit بلا تعديل
# ==============================================================================
TRADES_FILE = "exness_crypto_trades.csv"
ALERTS_LOG_FILE = "exness_crypto_alerts_log.csv"

# مطابقة رموز حساب Exness Standard (لاحقة m) مع رموز Binance / Yahoo (13 رمزاً كاملاً)
SYMBOLS_MAP = {
    "BTCUSDm": {"binance": "BTCUSDT", "is_gold": False, "spread_buf_pct": 0.05},
    "ETHUSDm": {"binance": "ETHUSDT", "is_gold": False, "spread_buf_pct": 0.08},
    "SOLUSDm": {"binance": "SOLUSDT", "is_gold": False, "spread_buf_pct": 0.15},
    "BNBUSDm": {"binance": "BNBUSDT", "is_gold": False, "spread_buf_pct": 0.12},
    "XRPUSDm": {"binance": "XRPUSDT", "is_gold": False, "spread_buf_pct": 0.15},
    "DOGEUSDm": {"binance": "DOGEUSDT", "is_gold": False, "spread_buf_pct": 0.18},
    "ADAUSDm": {"binance": "ADAUSDT", "is_gold": False, "spread_buf_pct": 0.18},
    "LINKUSDm": {"binance": "LINKUSDT", "is_gold": False, "spread_buf_pct": 0.15},
    "DOTUSDm": {"binance": "DOTUSDT", "is_gold": False, "spread_buf_pct": 0.18},
    "UNIUSDm": {"binance": "UNIUSDT", "is_gold": False, "spread_buf_pct": 0.18},
    "FILUSDm": {"binance": "FILUSDT", "is_gold": False, "spread_buf_pct": 0.18},
    "HBARUSDm": {"binance": "HBARUSDT", "is_gold": False, "spread_buf_pct": 0.20},
    "XAUUSDm": {"binance": "PAXGUSDT", "yf": "GC=F", "is_gold": True, "spread_buf_pct": 0.04},
    # أسهم أمريكية متاحة رسمياً في Exness (تُفحص أثناء الجلسة الأمريكية عبر Yahoo Finance)
    "AAPL": {"binance": "", "yf": "AAPL", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "ADBE": {"binance": "", "yf": "ADBE", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "ADP": {"binance": "", "yf": "ADP", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "AMD": {"binance": "", "yf": "AMD", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "AVGO": {"binance": "", "yf": "AVGO", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "FTNT": {"binance": "", "yf": "FTNT", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "GOOGL": {"binance": "", "yf": "GOOGL", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "IBM": {"binance": "", "yf": "IBM", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "INTC": {"binance": "", "yf": "INTC", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "INTU": {"binance": "", "yf": "INTU", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "META": {"binance": "", "yf": "META", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "MSFT": {"binance": "", "yf": "MSFT", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "NVDA": {"binance": "", "yf": "NVDA", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "CSCO": {"binance": "", "yf": "CSCO", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "AMZN": {"binance": "", "yf": "AMZN", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "TSLA": {"binance": "", "yf": "TSLA", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "SBUX": {"binance": "", "yf": "SBUX", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "NKE": {"binance": "", "yf": "NKE", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "MCD": {"binance": "", "yf": "MCD", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "NFLX": {"binance": "", "yf": "NFLX", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "PYPL": {"binance": "", "yf": "PYPL", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "MA": {"binance": "", "yf": "MA", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "V": {"binance": "", "yf": "V", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "KO": {"binance": "", "yf": "KO", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "PEP": {"binance": "", "yf": "PEP", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "PG": {"binance": "", "yf": "PG", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "MDLZ": {"binance": "", "yf": "MDLZ", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "CVS": {"binance": "", "yf": "CVS", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "ABT": {"binance": "", "yf": "ABT", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "AMGN": {"binance": "", "yf": "AMGN", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "BIIB": {"binance": "", "yf": "BIIB", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "BMY": {"binance": "", "yf": "BMY", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "GILD": {"binance": "", "yf": "GILD", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "ISRG": {"binance": "", "yf": "ISRG", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "JNJ": {"binance": "", "yf": "JNJ", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "LLY": {"binance": "", "yf": "LLY", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "MRK": {"binance": "", "yf": "MRK", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "PFE": {"binance": "", "yf": "PFE", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "BA": {"binance": "", "yf": "BA", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "CSX": {"binance": "", "yf": "CSX", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "LIN": {"binance": "", "yf": "LIN", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "LMT": {"binance": "", "yf": "LMT", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "MMM": {"binance": "", "yf": "MMM", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "SPCX": {"binance": "", "yf": "SPCX", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "TMO": {"binance": "", "yf": "TMO", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "UPS": {"binance": "", "yf": "UPS", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "XOM": {"binance": "", "yf": "XOM", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "CHTR": {"binance": "", "yf": "CHTR", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "CMCSA": {"binance": "", "yf": "CMCSA", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "T": {"binance": "", "yf": "T", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "TMUS": {"binance": "", "yf": "TMUS", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "VZ": {"binance": "", "yf": "VZ", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "BAC": {"binance": "", "yf": "BAC", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "C": {"binance": "", "yf": "C", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "CME": {"binance": "", "yf": "CME", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "JPM": {"binance": "", "yf": "JPM", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "MS": {"binance": "", "yf": "MS", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
    "WFC": {"binance": "", "yf": "WFC", "is_gold": False, "is_stock": True, "spread_buf_pct": 0.08},
}

EXEC_TF = "15m"
HTF_TF = "4h"
MIN_UNICORN_SCORE = 65        # يطابق الباك تست (65+ للتسجيل، 80+ للتنبيه A+)
MIN_SCORE_TO_ALERT = 80
SL_COOLDOWN_HOURS = 12        # فترة تهدئة بعد الوقف
PENDING_EXPIRE_HOURS = 36     # إلغاء الأمر المعلق بعد 36 ساعة بدون دخول
DAILY_LOSS_CAP_R = -3.0       # حماية يومية للمحفظة

TRADE_COLUMNS = [
    "id",
    "exness_symbol",
    "binance_symbol",
    "direction",
    "zone_key",
    "open_time",
    "close_time",
    "entry",
    "stop_loss",
    "target_1",
    "target_2",
    "rr_ratio",
    "score_10",
    "btc_gate",
    "funding_pct",
    "oi_change_pct",
    "taker_ratio",
    "ai_verdict",
    "ai_reason",
    "tp1_hit",
    "exit_price",
    "status",
    "r_multiple",
    "pnl_pct",
    "notes",
    "fill_time",
]

BINANCE_SPOT_BASES = [
    "https://data-api.binance.vision",
    "https://api.binance.com",
]
BINANCE_FAPI_BASE = "https://fapi.binance.com"


# ==============================================================================
# Telegram & Persistence Helpers
# ==============================================================================
def _http_get_json(url: str, timeout: int = 8):
    req = urllib.request.Request(url, headers={"User-Agent": "CARLOS-EXNESS-UNICORN/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def send_telegram(text: str) -> bool:
    tok = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    cid = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not tok or not cid:
        return False
    url = f"https://api.telegram.org/bot{tok}/sendMessage"
    payload = json.dumps({"chat_id": cid, "text": "📺 <b>شاشة: كارلوس إكسنيس</b>\n" + text, "parse_mode": "HTML"}).encode("utf-8")
    try:
        req = urllib.request.Request(
            url,
            data=payload,
            method="POST",
            headers={"Content-Type": "application/json", "User-Agent": "CARLOS-EXNESS-UNICORN"},
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            return resp.status == 200
    except Exception:
        return False


def load_trades() -> pd.DataFrame:
    if not os.path.exists(TRADES_FILE):
        return pd.DataFrame(columns=TRADE_COLUMNS)
    try:
        df = pd.read_csv(TRADES_FILE)
    except Exception:
        return pd.DataFrame(columns=TRADE_COLUMNS)
    for col in TRADE_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    str_cols = ("exness_symbol", "binance_symbol", "direction", "zone_key", "open_time", "close_time", "btc_gate", "ai_verdict", "ai_reason", "status", "notes", "fill_time")
    for col in str_cols:
        df[col] = df[col].fillna("").astype(str)
    num_cols = ("entry", "stop_loss", "target_1", "target_2", "rr_ratio", "funding_pct", "oi_change_pct", "taker_ratio", "exit_price", "r_multiple", "pnl_pct")
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    df["score_10"] = pd.to_numeric(df["score_10"], errors="coerce").fillna(0).astype(int)
    df["tp1_hit"] = df["tp1_hit"].astype(str).str.lower().isin(["true", "1", "yes"])
    return df[TRADE_COLUMNS]


def save_trades(df: pd.DataFrame) -> None:
    df.to_csv(TRADES_FILE, index=False, encoding="utf-8-sig")


def load_alerts_log() -> set[str]:
    if not os.path.exists(ALERTS_LOG_FILE):
        return set()
    try:
        df = pd.read_csv(ALERTS_LOG_FILE)
        return set(df["alert_key"].dropna().astype(str).tolist()) if "alert_key" in df.columns else set()
    except Exception:
        return set()


def save_alerts_log(keys: set[str]) -> None:
    pd.DataFrame({"alert_key": sorted(keys)[-500:]}).to_csv(ALERTS_LOG_FILE, index=False)


def _fmt_price(p: float) -> str:
    if p >= 1000:
        return f"{p:.2f}"
    if p >= 10:
        return f"{p:.3f}"
    if p >= 1:
        return f"{p:.4f}"
    return f"{p:.5f}"


def is_us_market_open() -> bool:
    now = datetime.now(timezone.utc)
    if now.weekday() >= 5:
        return False
    mins = now.hour * 60 + now.minute
    return (14 * 60 + 25) <= mins <= (21 * 60 + 15)


def is_gold_market_open() -> bool:
    now_utc = datetime.now(timezone.utc)
    wd = now_utc.weekday()  # Mon=0 ... Sun=6
    hr = now_utc.hour
    if wd == 5:
        return False
    if wd == 6 and hr < 23:
        return False
    if wd == 4 and hr >= 22:
        return False
    return True


# ==============================================================================
# Data Fetchers: Binance Spot OHLCV (15m/4h) + Optional Futures Metrics
# ==============================================================================
def fetch_binance_ohlcv(binance_sym: str, interval: str, limit: int = 220) -> pd.DataFrame:
    for base in BINANCE_SPOT_BASES:
        url = f"{base}/api/v3/klines?symbol={binance_sym}&interval={interval}&limit={limit}"
        try:
            raw = _http_get_json(url, timeout=8)
            if not raw or not isinstance(raw, list):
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
            return df[["Open", "High", "Low", "Close", "Volume"]].dropna().sort_index(ascending=True)
        except Exception:
            continue
    return pd.DataFrame()


_YF_CACHE: dict[tuple[str, str], pd.DataFrame] = {}


def _clean_yf_df(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if not all(c in df.columns for c in ("Open", "High", "Low", "Close", "Volume")):
        return pd.DataFrame()
    out = df[["Open", "High", "Low", "Close", "Volume"]].dropna().sort_index(ascending=True)
    if out.empty:
        return pd.DataFrame()
    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
    else:
        out.index = out.index.tz_convert("UTC")
    if interval == "4h":
        out = out.resample("4h").agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }).dropna()
    return out


def preload_stock_frames(stock_syms: list[str]) -> int:
    """Download all US stock frames in 2 clean batch calls (avoids Yahoo thread crashes/rate-limits)."""
    _YF_CACHE.clear()
    if not stock_syms:
        return 0
    try:
        import yfinance as yf
    except Exception as exc:
        print(f"[YF ERR] yfinance import failed: {exc}")
        return 0

    for interval, yf_int, yf_per in (("15m", "15m", "15d"), ("4h", "1h", "60d")):
        try:
            raw = yf.download(
                stock_syms,
                period=yf_per,
                interval=yf_int,
                group_by="ticker",
                progress=False,
                auto_adjust=False,
                threads=False,
            )
            if raw is None or raw.empty:
                print(f"[YF WARN] empty batch for {interval}")
                continue
            is_multi = isinstance(raw.columns, pd.MultiIndex)
            for sym in stock_syms:
                try:
                    sub = raw[sym] if is_multi else (raw if len(stock_syms) == 1 else None)
                    if sub is None:
                        continue
                    cleaned = _clean_yf_df(sub, interval)
                    if not cleaned.empty:
                        _YF_CACHE[(sym, interval)] = cleaned
                except Exception:
                    continue
        except Exception as exc:
            print(f"[YF ERR] batch {interval}: {exc}")
    return sum(1 for sym in stock_syms if len(_YF_CACHE.get((sym, "15m"), pd.DataFrame())) >= 40)


def fetch_yf_ohlcv(yf_symbol: str, interval: str) -> pd.DataFrame:
    if (yf_symbol, interval) in _YF_CACHE:
        return _YF_CACHE[(yf_symbol, interval)]
    try:
        import yfinance as yf
        yf_int = "15m" if interval == "15m" else "1h"
        yf_per = "15d" if interval == "15m" else "60d"
        df = yf.download(yf_symbol, period=yf_per, interval=yf_int, progress=False, auto_adjust=False, threads=False, timeout=8)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return _clean_yf_df(df, interval)
    except Exception:
        return pd.DataFrame()


def fetch_gold_ohlcv(interval: str) -> pd.DataFrame:
    return fetch_yf_ohlcv("GC=F", interval)


def fetch_ohlcv(exness_sym: str, interval: str, limit: int = 220) -> pd.DataFrame:
    cfg = SYMBOLS_MAP[exness_sym]
    if cfg.get("is_stock"):
        return fetch_yf_ohlcv(cfg["yf"], interval)
    # في الباك تست نجح PAXGUSDT للذهب، ونستخدم GC=F كخيار أول مع رجوع تلقائي لـ PAXGUSDT
    if cfg.get("is_gold"):
        df_g = fetch_gold_ohlcv(interval)
        if not df_g.empty and len(df_g) >= 60:
            return df_g
    return fetch_binance_ohlcv(cfg["binance"], interval, limit=limit)


def fetch_futures_metrics(binance_sym: str, is_gold: bool = False) -> dict:
    out = {"funding_pct": np.nan, "oi_change_pct": np.nan, "taker_ratio": np.nan}
    if is_gold:
        return out
    try:
        prem = _http_get_json(f"{BINANCE_FAPI_BASE}/fapi/v1/premiumIndex?symbol={binance_sym}", timeout=5)
        if isinstance(prem, dict) and prem.get("lastFundingRate") is not None:
            out["funding_pct"] = round(float(prem["lastFundingRate"]) * 100.0, 4)
    except Exception:
        pass
    try:
        oi_hist = _http_get_json(f"{BINANCE_FAPI_BASE}/futures/data/openInterestHist?symbol={binance_sym}&period=1h&limit=5", timeout=5)
        if isinstance(oi_hist, list) and len(oi_hist) >= 2:
            oi_old = float(oi_hist[0].get("sumOpenInterestValue") or oi_hist[0].get("sumOpenInterest") or 0)
            oi_new = float(oi_hist[-1].get("sumOpenInterestValue") or oi_hist[-1].get("sumOpenInterest") or 0)
            if oi_old > 0:
                out["oi_change_pct"] = round(((oi_new - oi_old) / oi_old) * 100.0, 2)
    except Exception:
        pass
    try:
        tk = _http_get_json(f"{BINANCE_FAPI_BASE}/futures/data/takerlongshortRatio?symbol={binance_sym}&period=1h&limit=3", timeout=5)
        if isinstance(tk, list) and tk:
            out["taker_ratio"] = round(float(tk[-1].get("buySellRatio") or 1.0), 2)
    except Exception:
        pass
    return out


# ==============================================================================
# Indicators & BTC Context
# ==============================================================================
def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def get_btc_gate() -> dict:
    df_4h = fetch_binance_ohlcv("BTCUSDT", "4h", limit=120)
    df_1h = fetch_binance_ohlcv("BTCUSDT", "1h", limit=120)
    if df_4h.empty or df_1h.empty or len(df_4h) < 55 or len(df_1h) < 55:
        return {"state": "محايد 🟡", "btc_price": 0.0}
    c4 = float(df_4h["Close"].iloc[-1])
    e4_20 = float(ema(df_4h["Close"], 20).iloc[-1])
    e4_50 = float(ema(df_4h["Close"], 50).iloc[-1])
    c1 = float(df_1h["Close"].iloc[-1])
    e1_50 = float(ema(df_1h["Close"], 50).iloc[-1])

    if c4 > e4_20 and e4_20 > e4_50 and c1 >= e1_50:
        return {"state": "صاعد 🟢", "btc_price": round(c1, 2)}
    if c4 < e4_20 and e4_20 < e4_50 and c1 <= e1_50:
        return {"state": "هابط 🔴", "btc_price": round(c1, 2)}
    return {"state": "عرضي/محايد 🟡", "btc_price": round(c1, 2)}


# ==============================================================================
# Optional AI Filter (Gemini REST API — Dynamic Model Discovery + Rate Lock)
# ==============================================================================
_DISCOVERED_MODELS: list[str] | None = None
_AI_LOCK = threading.Lock()


def _discover_gemini_models(api_key: str) -> list[str]:
    global _DISCOVERED_MODELS
    if _DISCOVERED_MODELS is not None:
        return _DISCOVERED_MODELS
    env_model = os.environ.get("GEMINI_MODEL", "").strip()
    found: list[str] = []
    try:
        req = urllib.request.Request(
            "https://generativelanguage.googleapis.com/v1beta/models?pageSize=100",
            headers={"x-goog-api-key": api_key},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        flash_cands, other_cands = [], []
        skip_words = ("embed", "imagen", "veo", "tts", "audio", "live", "robotics", "computer-use", "image")
        for m in data.get("models", []):
            if "generateContent" not in (m.get("supportedGenerationMethods") or []):
                continue
            name = str(m.get("name", "")).replace("models/", "").strip()
            if not name or any(sw in name.lower() for sw in skip_words):
                continue
            if "flash" in name.lower():
                flash_cands.append(name)
            else:
                other_cands.append(name)
        flash_cands.sort(reverse=True)
        other_cands.sort(reverse=True)
        found = flash_cands[:4] + other_cands[:2]
        print("[AI MODELS]", found)
    except Exception as e:
        print(f"[AI LIST ERR] {type(e).__name__}: {e}")

    ordered = []
    for m in ([env_model] if env_model else []) + found + ["gemini-flash-latest"]:
        if m and m not in ordered:
            ordered.append(m)
    _DISCOVERED_MODELS = ordered
    return _DISCOVERED_MODELS


def run_ai_review(setup: dict) -> tuple[str, str]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return "رقمي فقط", "مفتاح GEMINI_API_KEY غير مضاف — تم الاعتماد على نموذج Unicorn الرقمي"
    with _AI_LOCK:
        time.sleep(4.0)
        return _run_ai_review_locked(setup, api_key)


def _run_ai_review_locked(setup: dict, api_key: str) -> tuple[str, str]:
    models = _discover_gemini_models(api_key)
    prompt = (
        "أنت محلل مخاطر كمّي لصفقات ICT Unicorn (15m/4h) للكريبتو والذهب. "
        "راجع الصفقة التالية وأجب بصيغة JSON فقط بدون أي نص خارجي:\n"
        '{"verdict": "تأكيد" أو "انتظار" أو "تجاهل", "reason": "سبب مختصر جداً بالعربي لا يتجاوز 16 كلمة"}\n'
        f"البيانات:\n{json.dumps(setup, ensure_ascii=False)}"
    )
    body_std = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": 300,
            "responseMimeType": "application/json",
        },
    }).encode("utf-8")

    errs = []
    for model in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        try:
            req = urllib.request.Request(
                url,
                data=body_std,
                method="POST",
                headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            parts = data["candidates"][0]["content"]["parts"]
            txt = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
            txt = txt.replace("```json", "").replace("```", "").strip()
            if "{" in txt and "}" in txt:
                txt = txt[txt.index("{"):txt.rindex("}") + 1]
            parsed = json.loads(txt)
            v = str(parsed.get("verdict", "انتظار")).strip()
            r = str(parsed.get("reason", "")).strip()
            if v not in ("تأكيد", "انتظار", "تجاهل"):
                v = "انتظار"
            print(f"[AI OK] {model} -> {v}: {r}")
            return v, r
        except urllib.error.HTTPError as e:
            errs.append(f"{model}:{e.code}")
            continue
        except Exception as e:
            errs.append(f"{model}:{type(e).__name__}")
            continue
    return "رقمي فقط", "تعذر AI: " + " | ".join(errs[:3])


# ==============================================================================
# Core Unicorn 15m/4h Detection Engine (Matches Proven Backtest + Spread Buffer)
# ==============================================================================
def _sw_lows(lows: np.ndarray, wing: int = 3) -> list[int]:
    return [i for i in range(wing, len(lows) - wing) if lows[i] == np.min(lows[i - wing:i + wing + 1])]


def _sw_highs(highs: np.ndarray, wing: int = 3) -> list[int]:
    return [i for i in range(wing, len(highs) - wing) if highs[i] == np.max(highs[i - wing:i + wing + 1])]


def _htf_ok(htf_df: pd.DataFrame, price: float, direction: str) -> tuple[bool, str]:
    if htf_df is None or len(htf_df) < 15:
        return False, "4H غير متاح"
    recent = htf_df.iloc[-30:]
    highs, lows = recent["High"].to_numpy(), recent["Low"].to_numpy()
    for i in range(len(recent) - 1, 2, -1):
        if direction == "شراء" and lows[i] > highs[i - 2]:
            if float(highs[i - 2]) * 0.985 <= price <= float(lows[i]) * 1.02:
                return True, "متوافق مع FVG على 4H"
        elif direction == "بيع" and highs[i] < lows[i - 2]:
            if float(highs[i]) * 0.98 <= price <= float(lows[i - 2]) * 1.015:
                return True, "متوافق مع FVG على 4H"
    return False, "خارج FVG 4H"


def detect_unicorn(df_15m: pd.DataFrame, htf_4h: pd.DataFrame, direction: str, spread_buf_pct: float) -> dict | None:
    if df_15m is None or len(df_15m) < 40:
        return None
    work = df_15m.iloc[-120:].copy()
    opens, highs, lows, closes = work["Open"].to_numpy(), work["High"].to_numpy(), work["Low"].to_numpy(), work["Close"].to_numpy()
    n = len(work)
    cur = float(closes[-1])
    spread_buf = cur * (spread_buf_pct / 100.0)
    sw_l, sw_h = _sw_lows(lows, 3), _sw_highs(highs, 3)

    if direction == "شراء":
        for sw_idx in reversed(sw_l):
            if sw_idx < 6 or sw_idx > n - 8:
                continue
            prev_low = float(lows[sw_idx])
            sweep_idx, sweep_low = None, prev_low
            for j in range(sw_idx + 2, min(n - 4, sw_idx + 30)):
                if lows[j] < prev_low:
                    sweep_idx = j + int(np.argmin(lows[j:min(n - 3, j + 5)]))
                    sweep_low = float(lows[sweep_idx])
                    break
            if sweep_idx is None or sweep_idx - sw_idx < 3:
                continue
            piv_idx = sw_idx + int(np.argmax(highs[sw_idx:sweep_idx]))
            piv_high = float(highs[piv_idx])
            if sweep_idx - piv_idx < 2:
                continue
            mss_idx = next((k for k in range(sweep_idx + 1, min(n - 1, sweep_idx + 20)) if closes[k] > piv_high), None)
            if mss_idx is None:
                continue
            rng = np.maximum(highs[sweep_idx + 1:mss_idx + 1] - lows[sweep_idx + 1:mss_idx + 1], 1e-9)
            body_r = float(np.mean(np.abs(closes[sweep_idx + 1:mss_idx + 1] - opens[sweep_idx + 1:mss_idx + 1]) / rng))
            if body_r < 0.42:
                continue
            brk_idx = next((b for b in range(sweep_idx - 1, piv_idx - 1, -1) if closes[b] > opens[b]), None)
            if brk_idx is None:
                continue
            b_lo, b_hi = float(lows[brk_idx]), float(highs[brk_idx])
            fvg = None
            for f in range(max(2, sweep_idx + 2), min(n, mss_idx + 3)):
                if lows[f] > highs[f - 2]:
                    o_lo, o_hi = max(float(highs[f - 2]), b_lo), min(float(lows[f]), b_hi)
                    if o_lo <= o_hi:
                        fvg = (f, o_lo, o_hi)
                        break
            if fvg is None:
                continue
            f_idx, o_lo, o_hi = fvg
            if (f_idx + 1 < n and np.min(closes[f_idx + 1:]) < b_lo * 0.997) or cur < b_lo * 0.998:
                continue
            bounces, in_z = 0, False
            for t in range(f_idx + 1, n - 1):
                if lows[t] <= o_hi and highs[t] >= o_lo:
                    in_z = True
                elif in_z and closes[t] > o_hi * 1.001:
                    bounces += 1
                    in_z = False
            if bounces >= 1:
                continue
            entry = o_hi
            raw_sl = (min(b_lo, sweep_low) if (entry - sweep_low) <= (entry - b_lo) * 1.35 else b_lo) * 0.9985
            stop_loss = raw_sl - spread_buf
            if stop_loss >= entry:
                continue
            risk = entry - stop_loss
            opp = [float(highs[h]) for h in sw_h if h < piv_idx and highs[h] > entry * 1.004]
            t1 = max(min(opp) if opp else float(max(highs[mss_idx], piv_high * 1.005)), entry + 2.0 * risk)
            t2 = max(t1 * 1.015, entry + 3.0 * risk)
            if (f_idx + 1 < n and float(np.max(highs[f_idx + 1:])) >= t1) or abs((cur - o_hi) / entry) * 100 > 5.0:
                continue
            htf_yes, htf_note = _htf_ok(htf_4h, o_lo, "شراء")
            score_100 = min(100, 45 + (20 if body_r >= 0.62 else (14 if body_r >= 0.50 else 8)) + (20 if htf_yes else 0) + 15)
            in_zone = cur <= entry  # نشطة فقط إذا وصل السعر فعلاً لنقطة الدخول
            return {
                "direction": "شراء", "current_price": cur, "oz": f"{_fmt_price(o_lo)}-{_fmt_price(o_hi)}",
                "entry": entry, "stop_loss": stop_loss, "target_1": t1, "target_2": t2,
                "rr_ratio": round((t1 - entry) / risk, 2), "score_100": score_100,
                "in_zone": in_zone, "htf_note": htf_note, "body_ratio": round(body_r, 2),
            }
    else:
        for sw_idx in reversed(sw_h):
            if sw_idx < 6 or sw_idx > n - 8:
                continue
            prev_high = float(highs[sw_idx])
            sweep_idx, sweep_high = None, prev_high
            for j in range(sw_idx + 2, min(n - 4, sw_idx + 30)):
                if highs[j] > prev_high:
                    sweep_idx = j + int(np.argmax(highs[j:min(n - 3, j + 5)]))
                    sweep_high = float(highs[sweep_idx])
                    break
            if sweep_idx is None or sweep_idx - sw_idx < 3:
                continue
            piv_idx = sw_idx + int(np.argmin(lows[sw_idx:sweep_idx]))
            piv_low = float(lows[piv_idx])
            if sweep_idx - piv_idx < 2:
                continue
            mss_idx = next((k for k in range(sweep_idx + 1, min(n - 1, sweep_idx + 20)) if closes[k] < piv_low), None)
            if mss_idx is None:
                continue
            rng = np.maximum(highs[sweep_idx + 1:mss_idx + 1] - lows[sweep_idx + 1:mss_idx + 1], 1e-9)
            body_r = float(np.mean(np.abs(closes[sweep_idx + 1:mss_idx + 1] - opens[sweep_idx + 1:mss_idx + 1]) / rng))
            if body_r < 0.42:
                continue
            brk_idx = next((b for b in range(sweep_idx - 1, piv_idx - 1, -1) if closes[b] < opens[b]), None)
            if brk_idx is None:
                continue
            b_lo, b_hi = float(lows[brk_idx]), float(highs[brk_idx])
            fvg = None
            for f in range(max(2, sweep_idx + 2), min(n, mss_idx + 3)):
                if highs[f] < lows[f - 2]:
                    o_lo, o_hi = max(float(highs[f]), b_lo), min(float(lows[f - 2]), b_hi)
                    if o_lo <= o_hi:
                        fvg = (f, o_lo, o_hi)
                        break
            if fvg is None:
                continue
            f_idx, o_lo, o_hi = fvg
            if (f_idx + 1 < n and np.max(closes[f_idx + 1:]) > b_hi * 1.003) or cur > b_hi * 1.002:
                continue
            bounces, in_z = 0, False
            for t in range(f_idx + 1, n - 1):
                if lows[t] <= o_hi and highs[t] >= o_lo:
                    in_z = True
                elif in_z and closes[t] < o_lo * 0.999:
                    bounces += 1
                    in_z = False
            if bounces >= 1:
                continue
            entry = o_lo
            raw_sl = (max(b_hi, sweep_high) if (sweep_high - entry) <= (b_hi - entry) * 1.35 else b_hi) * 1.0015
            stop_loss = raw_sl + spread_buf
            if stop_loss <= entry:
                continue
            risk = stop_loss - entry
            opp = [float(lows[l]) for l in sw_l if l < piv_idx and lows[l] < entry * 0.996]
            t1 = min(max(opp) if opp else float(min(lows[mss_idx], piv_low * 0.995)), entry - 2.0 * risk)
            t2 = min(t1 * 0.985, entry - 3.0 * risk)
            if (f_idx + 1 < n and float(np.min(lows[f_idx + 1:])) <= t1) or abs((o_lo - cur) / entry) * 100 > 5.0:
                continue
            htf_yes, htf_note = _htf_ok(htf_4h, o_hi, "بيع")
            score_100 = min(100, 45 + (20 if body_r >= 0.62 else (14 if body_r >= 0.50 else 8)) + (20 if htf_yes else 0) + 15)
            in_zone = cur >= entry  # نشطة فقط إذا وصل السعر فعلاً لنقطة الدخول
            return {
                "direction": "بيع", "current_price": cur, "oz": f"{_fmt_price(o_lo)}-{_fmt_price(o_hi)}",
                "entry": entry, "stop_loss": stop_loss, "target_1": t1, "target_2": t2,
                "rr_ratio": round((entry - t1) / risk, 2), "score_100": score_100,
                "in_zone": in_zone, "htf_note": htf_note, "body_ratio": round(body_r, 2),
            }
    return None


def analyze_symbol(exness_sym: str, btc_gate: dict) -> list[dict]:
    cfg = SYMBOLS_MAP[exness_sym]
    is_gold = bool(cfg.get("is_gold"))
    is_stock = bool(cfg.get("is_stock"))
    if is_gold and not is_gold_market_open():
        return []
    if is_stock and not is_us_market_open():
        return []

    df_15m = fetch_ohlcv(exness_sym, EXEC_TF, limit=180)
    df_4h = fetch_ohlcv(exness_sym, HTF_TF, limit=100)
    if df_15m.empty or len(df_15m) < 40:
        return []

    out = []
    for direction in ("شراء", "بيع"):
        r = detect_unicorn(df_15m, df_4h, direction, float(cfg["spread_buf_pct"]))
        if not r or r["score_100"] < MIN_UNICORN_SCORE:
            continue

        fut = fetch_futures_metrics(cfg["binance"], is_gold=(is_gold or is_stock))
        fp, oi_chg, tr = fut["funding_pct"], fut["oi_change_pct"], fut["taker_ratio"]
        score_10 = max(1, min(10, int(round(r["score_100"] / 10.0))))
        zone_key = f"{exness_sym}|{direction}|UNI|{r['oz']}"
        notes = f"Unicorn 15m/4h ({r['score_100']}%) | {r['htf_note']} | Body {r['body_ratio']}"

        ai_verdict, ai_reason = run_ai_review({
            "model": "ICT Unicorn 15m/4h",
            "symbol": exness_sym,
            "direction": direction,
            "score_pct": r["score_100"],
            "rr_tp1": r["rr_ratio"],
            "htf_note": r["htf_note"],
            "btc_gate": "سهم أمريكي (Exness)" if is_stock else btc_gate["state"],
            "in_zone_now": r["in_zone"],
            "funding_pct": None if not np.isfinite(fp) else fp,
            "oi_change_pct": None if not np.isfinite(oi_chg) else oi_chg,
            "taker_ratio": None if not np.isfinite(tr) else tr,
        })

        out.append({
            "exness_symbol": exness_sym,
            "binance_symbol": cfg["binance"],
            "direction": direction,
            "zone_key": zone_key,
            "current_price": r["current_price"],
            "entry": r["entry"],
            "stop_loss": r["stop_loss"],
            "target_1": r["target_1"],
            "target_2": r["target_2"],
            "rr_ratio": r["rr_ratio"],
            "score_10": score_10,
            "score_100": r["score_100"],
            "in_zone": r["in_zone"],
            "btc_gate": btc_gate["state"],
            "funding_pct": fp,
            "oi_change_pct": oi_chg,
            "taker_ratio": tr,
            "ai_verdict": ai_verdict,
            "ai_reason": ai_reason,
            "notes": notes,
        })
    return out


# ==============================================================================
# Trade Lifecycle Updater & Weekly Stats Helper
# ==============================================================================
def trade_cost_r(row) -> float:
    """تكلفة السبريد التقديرية بوحدة R (نسبة السبريد ÷ نسبة المخاطرة)."""
    entry, sl = float(row["entry"]), float(row["stop_loss"])
    risk_pct = abs(entry - sl) / entry * 100.0 if entry > 0 else 0.0
    spread = float(SYMBOLS_MAP.get(str(row["exness_symbol"]), {}).get("spread_buf_pct", 0.15))
    return spread / risk_pct if risk_pct > 0 else 0.0


def weekly_stats_line(df: pd.DataFrame) -> str:
    if df.empty:
        return "📊 إحصائيات الأسبوع: لا توجد صفقات مغلقة بعد"
    closed_mask = ~df["status"].isin(["نشطة", "بانتظار الدخول ⏳", "ملغاة (انتهت الصلاحية) ⚪"])
    cdf = df[closed_mask].copy()
    cdf["close_dt"] = pd.to_datetime(cdf["close_time"], errors="coerce")
    week_c = cdf[cdf["close_dt"] >= (datetime.now() - timedelta(days=7))]
    if week_c.empty:
        return "📊 إحصائيات الأسبوع: لا توجد صفقات مغلقة بعد"
    wins = int((week_c["r_multiple"] > 0).sum())
    tot = len(week_c)
    wr = wins / tot * 100.0
    total_r = float(week_c["r_multiple"].sum())
    net_r = total_r - float(week_c.apply(trade_cost_r, axis=1).sum())
    return f"📊 الأسبوع: {tot} مغلقة | نجاح <b>{wr:.1f}%</b> | قبل التكلفة <b>{total_r:+.2f}R</b> | بعد التكلفة التقديرية <b>{net_r:+.2f}R</b>"


def is_daily_loss_cap_hit(df: pd.DataFrame) -> bool:
    if df.empty:
        return False
    closed_mask = ~df["status"].isin(["نشطة", "بانتظار الدخول ⏳", "ملغاة (انتهت الصلاحية) ⚪"])
    cdf = df[closed_mask].copy()
    cdf["close_dt"] = pd.to_datetime(cdf["close_time"], errors="coerce")
    today_c = cdf[cdf["close_dt"].dt.date == datetime.now().date()]
    if today_c.empty:
        return False
    return float(today_c["r_multiple"].sum()) <= DAILY_LOSS_CAP_R


BAR = pd.Timedelta(minutes=15)


def _to_utc(v):
    ts = pd.to_datetime(str(v), errors="coerce", utc=True)
    return None if pd.isna(ts) else ts


def replay_trade(bars: pd.DataFrame, direction: str, entry: float, sl: float, tp1: float,
                 opened, filled, pending: bool, legacy: bool = False) -> dict:
    """يفحص كل شموع 15 دقيقة منذ الرصد بالترتيب، فلا يضيع شيء إذا تأخر تشغيل GitHub.

    شمعة الرصد نفسها يُنظر لإغلاقها فقط، لأن قمتها وقاعها قد يسبقان الرصد.
    إذا لُمس الوقف والهدف في نفس الشمعة تُحسب وقفاً (الأكثر تحفظاً).
    """
    buy = direction == "شراء"
    open_bar = opened.floor("15min")
    rows = [(ts, float(h), float(l), float(c)) for ts, h, l, c in
            zip(bars.index, bars["High"], bars["Low"], bars["Close"]) if ts >= open_bar]

    def touched(ts, h, l, c):
        if ts == open_bar:
            h = l = c
        return l <= entry if buy else h >= entry

    if pending or legacy:
        limit = opened + timedelta(hours=PENDING_EXPIRE_HOURS)
        filled = next((max(ts, opened) for ts, h, l, c in rows
                       if (legacy or ts < limit) and touched(ts, h, l, c)), None)
        if filled is None:
            return {"filled": None, "result": None, "at": None}

    fill_bar = filled.floor("15min")
    for ts, h, l, c in rows:
        if ts < fill_bar:
            continue
        sl_h, sl_l, tp_h, tp_l = h, l, h, l
        if ts == open_bar:
            sl_h = sl_l = tp_h = tp_l = c
        elif ts == fill_bar:
            tp_h = tp_l = c
        if (sl_l <= sl) if buy else (sl_h >= sl):
            return {"filled": filled, "result": "SL", "at": ts + BAR}
        if (tp_h >= tp1) if buy else (tp_l <= tp1):
            return {"filled": filled, "result": "TP1", "at": ts + BAR}
    return {"filled": filled, "result": None, "at": None}


def update_open_trades(df: pd.DataFrame, sent_keys: set[str]) -> tuple[bool, bool]:
    changed, log_changed = False, False
    active_mask = df["status"].isin(["نشطة", "بانتظار الدخول ⏳"])
    for idx in df[active_mask].index.tolist():
        sym = str(df.at[idx, "exness_symbol"])
        if sym not in SYMBOLS_MAP:
            continue
        direction = str(df.at[idx, "direction"])
        entry = float(df.at[idx, "entry"])
        sl = float(df.at[idx, "stop_loss"])
        tp1 = float(df.at[idx, "target_1"])
        curr_st = str(df.at[idx, "status"])
        risk = max(abs(entry - sl), 1e-8)

        now_utc = pd.Timestamp.now(tz="UTC")
        opened = _to_utc(df.at[idx, "open_time"])
        if opened is None:
            continue
        # نجلب كل الشموع منذ الرصد (حد Binance: 1000 شمعة ≈ 10 أيام)
        need = int((now_utc - opened) / BAR) + 8
        bars = fetch_ohlcv(sym, EXEC_TF, limit=max(8, min(1000, need)))
        if bars.empty:
            continue

        pending = curr_st == "بانتظار الدخول ⏳"
        fill_ts = _to_utc(df.at[idx, "fill_time"])
        res = replay_trade(bars, direction, entry, sl, tp1, opened, fill_ts, pending,
                           legacy=(not pending and fill_ts is None))

        if res["filled"] is None:
            if not pending:  # صفقة قديمة سُجلت نشطة ولم يلمس السعر دخولها
                df.at[idx, "status"] = "بانتظار الدخول ⏳"
                changed = True
            if now_utc - opened >= timedelta(hours=PENDING_EXPIRE_HOURS):
                df.at[idx, "status"] = "ملغاة (انتهت الصلاحية) ⚪"
                df.at[idx, "close_time"] = now_utc.strftime("%Y-%m-%d %H:%M")
                changed = True
            continue
        if fill_ts is None:
            df.at[idx, "fill_time"] = res["filled"].strftime("%Y-%m-%d %H:%M")
            changed = True
        if pending:
            curr_st = "نشطة"
            df.at[idx, "status"] = "نشطة"

        if curr_st == "نشطة":
            hit_sl = res["result"] == "SL"
            hit_tp1 = res["result"] == "TP1"
            close_txt = min(res["at"], now_utc).strftime("%Y-%m-%d %H:%M") if res["at"] is not None else ""

            if hit_sl:
                df.at[idx, "status"] = "وقف خسارة ❌"
                df.at[idx, "exit_price"] = sl
                df.at[idx, "r_multiple"] = -1.0
                df.at[idx, "pnl_pct"] = round(((sl - entry) / entry * 100.0) * (1 if direction == "شراء" else -1), 2)
                df.at[idx, "close_time"] = close_txt
                changed = True
                ckey = f"CLOSE|{df.at[idx, 'id']}|SL"
                if ckey not in sent_keys:
                    msg = (
                        f"🛑 <b>وقف خسارة — {sym} ({direction})</b>\n"
                        f"النتيجة: <b>-1.00R</b> عند <code>{_fmt_price(sl)}</code>\n"
                        f"{weekly_stats_line(df)}"
                    )
                    if send_telegram(msg):
                        sent_keys.add(ckey)
                        log_changed = True
            elif hit_tp1:
                r_mult = round(abs(tp1 - entry) / risk, 2)
                df.at[idx, "tp1_hit"] = True
                df.at[idx, "status"] = "هدف 1 ✅"
                df.at[idx, "exit_price"] = tp1
                df.at[idx, "r_multiple"] = r_mult
                df.at[idx, "pnl_pct"] = round(abs((tp1 - entry) / entry * 100.0), 2)
                df.at[idx, "close_time"] = close_txt
                changed = True
                t1k = f"CLOSE|{df.at[idx, 'id']}|TP1"
                if t1k not in sent_keys:
                    msg = (
                        f"🎯 <b>هدف 1 تحقق — {sym} ({direction})</b>\n"
                        f"العائد: <b>+{r_mult:.2f}R</b> عند <code>{_fmt_price(tp1)}</code>\n"
                        f"{weekly_stats_line(df)}"
                    )
                    if send_telegram(msg):
                        sent_keys.add(t1k)
                        log_changed = True

    return changed, log_changed


def main() -> None:
    df = load_trades()
    sent_keys = load_alerts_log()

    changed, log_changed = update_open_trades(df, sent_keys)
    daily_halted = is_daily_loss_cap_hit(df)
    btc_gate = get_btc_gate()

    new_added = 0
    skipped_ai = 0
    skipped_dedup = 0
    candidates = 0
    stock_ok = 0
    us_open = is_us_market_open()
    stock_syms = [s for s, c in SYMBOLS_MAP.items() if c.get("is_stock")]

    if not daily_halted:
        if us_open and stock_syms:
            stock_ok = preload_stock_frames(stock_syms)
            print(f"[US STOCKS] market_open=True loaded={stock_ok}/{len(stock_syms)}")
        else:
            print(f"[US STOCKS] market_open={us_open} (skipped outside 14:25-21:15 UTC)")

        with ThreadPoolExecutor(max_workers=5) as ex:
            results = list(ex.map(lambda s: analyze_symbol(s, btc_gate), list(SYMBOLS_MAP.keys())))

        for res_list in results:
            for it in res_list:
                candidates += 1
                sym = it["exness_symbol"]
                direction = it["direction"]

                active_same = df[
                    (df["exness_symbol"] == sym)
                    & (df["direction"] == direction)
                    & (df["status"].isin(["نشطة", "بانتظار الدخول ⏳"]))
                ]
                same_zone = df[df["zone_key"] == it["zone_key"]]
                in_cooldown = False
                sl_recent = df[
                    (df["exness_symbol"] == sym)
                    & (df["direction"] == direction)
                    & (df["status"].astype(str).str.contains("وقف", na=False))
                ]
                if not sl_recent.empty:
                    sl_dts = pd.to_datetime(sl_recent["close_time"], errors="coerce").dropna()
                    if not sl_dts.empty and (datetime.now() - sl_dts.max()) < timedelta(hours=SL_COOLDOWN_HOURS):
                        in_cooldown = True

                if not (active_same.empty and same_zone.empty and not in_cooldown):
                    skipped_dedup += 1
                    continue
                if it["ai_verdict"] == "تجاهل":
                    skipped_ai += 1
                    continue

                init_st = "نشطة" if it["in_zone"] else "بانتظار الدخول ⏳"
                now_txt = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
                new_row = {
                    "id": int(time.time() * 1000),
                    "exness_symbol": sym,
                    "binance_symbol": it["binance_symbol"],
                    "direction": direction,
                    "zone_key": it["zone_key"],
                    "open_time": now_txt,
                    "close_time": "",
                    "entry": round(it["entry"], 5),
                    "stop_loss": round(it["stop_loss"], 5),
                    "target_1": round(it["target_1"], 5),
                    "target_2": round(it["target_2"], 5),
                    "rr_ratio": it["rr_ratio"],
                    "score_10": it["score_10"],
                    "btc_gate": it["btc_gate"],
                    "funding_pct": it["funding_pct"],
                    "oi_change_pct": it["oi_change_pct"],
                    "taker_ratio": it["taker_ratio"],
                    "ai_verdict": it["ai_verdict"],
                    "ai_reason": it["ai_reason"],
                    "tp1_hit": False,
                    "exit_price": np.nan,
                    "status": init_st,
                    "r_multiple": 0.0,
                    "pnl_pct": 0.0,
                    "notes": it["notes"],
                    "fill_time": now_txt if it["in_zone"] else "",
                }
                df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
                changed = True
                new_added += 1
                time.sleep(0.01)

                akey = f"OPEN|{it['zone_key']}"
                if it["score_100"] >= MIN_SCORE_TO_ALERT and akey not in sent_keys:
                    dir_icon = "🟢 شراء (Bullish Unicorn)" if direction == "شراء" else "🔴 بيع (Bearish Unicorn)"
                    fut_parts = []
                    if np.isfinite(it["funding_pct"]):
                        fut_parts.append(f"Funding: {it['funding_pct']:+.4f}%")
                    if np.isfinite(it["oi_change_pct"]):
                        fut_parts.append(f"OI: {it['oi_change_pct']:+.2f}%")
                    if np.isfinite(it["taker_ratio"]):
                        fut_parts.append(f"Taker: {it['taker_ratio']:.2f}")
                    fut_line = f"\n📊 فيوتشر: {' | '.join(fut_parts)}" if fut_parts else ""
                    ai_line = f"\n🤖 AI ({it['ai_verdict']}): {it['ai_reason']}" if it["ai_reason"] else ""
                    msg = (
                        f"🦄 <b>EXNESS UNICORN (15m/4h) — {sym}</b> | {dir_icon}\n"
                        f"⭐ التقييم: <b>{it['score_100']}% ({it['score_10']}/10)</b> | {init_st} | BTC: {it['btc_gate']}\n"
                        f"📥 الدخول: <code>{_fmt_price(it['entry'])}</code>\n"
                        f"🛑 الوقف (مع السبريد): <code>{_fmt_price(it['stop_loss'])}</code>\n"
                        f"🎯 هدف 1: <code>{_fmt_price(it['target_1'])}</code> (<b>1:{it['rr_ratio']}</b>)\n"
                        f"🏁 هدف 2: <code>{_fmt_price(it['target_2'])}</code>"
                        f"{fut_line}{ai_line}\n"
                        f"🧩 {it['notes']}"
                    )
                    if send_telegram(msg):
                        sent_keys.add(akey)
                        log_changed = True

    if changed or not os.path.exists(TRADES_FILE):
        save_trades(df)
    if log_changed or not os.path.exists(ALERTS_LOG_FILE):
        save_alerts_log(sent_keys)
    print(f"Done [UNICORN]: total={len(df)} | new_added={new_added} | candidates={candidates} | "f"skip_dedup={skipped_dedup} | skip_ai={skipped_ai} | stocks_ok={stock_ok}/{len(stock_syms)} | "f"us_open={us_open} | BTC={btc_gate['state']} | halt={daily_halted}")


if __name__ == "__main__":
    main()
