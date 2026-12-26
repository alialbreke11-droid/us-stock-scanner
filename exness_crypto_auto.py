import json
import os
import threading
import time
import urllib.parse
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

# ==============================================================================
# CARLOS EXNESS CRYPTO + GOLD HOURLY BOT (Binance Free + Futures + BTC Gate + AI)
# ==============================================================================
TRADES_FILE = "exness_crypto_trades.csv"
ALERTS_LOG_FILE = "exness_crypto_alerts_log.csv"

# مطابقة رموز حساب Exness Standard (لاحقة m) مع رموز Binance / Yahoo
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
}

MIN_SCORE_TO_LOG = 6
MIN_SCORE_TO_ALERT = 7
MIN_RR_TP2 = 1.8
SL_COOLDOWN_HOURS = 6
PENDING_EXPIRE_HOURS = 18
DAILY_LOSS_CAP_R = -2.0
RISK_PCT_PER_TRADE = 1.0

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
    req = urllib.request.Request(url, headers={"User-Agent": "CARLOS-EXNESS-BOT/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def send_telegram(text: str) -> bool:
    tok = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    cid = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not tok or not cid:
        return False
    url = f"https://api.telegram.org/bot{tok}/sendMessage"
    payload = json.dumps({"chat_id": cid, "text": text, "parse_mode": "HTML"}).encode("utf-8")
    try:
        req = urllib.request.Request(
            url,
            data=payload,
            method="POST",
            headers={"Content-Type": "application/json", "User-Agent": "CARLOS-EXNESS-BOT"},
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
    str_cols = ("exness_symbol", "binance_symbol", "direction", "zone_key", "open_time", "close_time", "btc_gate", "ai_verdict", "ai_reason", "status", "notes")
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


def is_gold_market_open() -> bool:
    now_utc = datetime.now(timezone.utc)
    wd = now_utc.weekday()  # Mon=0 ... Sun=6
    hr = now_utc.hour
    if wd == 5:  # Saturday closed
        return False
    if wd == 6 and hr < 23:  # Sunday before 23:00 UTC closed
        return False
    if wd == 4 and hr >= 22:  # Friday after 22:00 UTC closed
        return False
    return True


# ==============================================================================
# Data Fetchers: Binance Spot OHLCV + Binance Futures Metrics + Gold Fallback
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


def fetch_gold_ohlcv(interval: str, period: str = "60d") -> pd.DataFrame:
    try:
        import yfinance as yf
        yf_int = "1h" if interval in ("1h", "4h") else "1d"
        yf_per = "60d" if interval in ("1h", "4h") else "1y"
        df = yf.download("GC=F", period=yf_per, interval=yf_int, progress=False, auto_adjust=False, threads=False, timeout=8)
        if df is None or df.empty:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().sort_index(ascending=True)
        if interval == "4h" and not df.empty:
            df = df.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
        return df
    except Exception:
        return pd.DataFrame()


def fetch_ohlcv(exness_sym: str, interval: str, limit: int = 220) -> pd.DataFrame:
    cfg = SYMBOLS_MAP[exness_sym]
    if cfg.get("is_gold"):
        df_g = fetch_gold_ohlcv(interval)
        if not df_g.empty:
            return df_g
    return fetch_binance_ohlcv(cfg["binance"], interval, limit=limit)


def fetch_futures_metrics(binance_sym: str, is_gold: bool = False) -> dict:
    out = {"funding_pct": np.nan, "oi_change_pct": np.nan, "taker_ratio": np.nan}
    if is_gold:
        return out
    try:
        prem = _http_get_json(f"{BINANCE_FAPI_BASE}/fapi/v1/premiumIndex?symbol={binance_sym}", timeout=6)
        if isinstance(prem, dict) and prem.get("lastFundingRate") is not None:
            out["funding_pct"] = round(float(prem["lastFundingRate"]) * 100.0, 4)
    except Exception:
        pass
    try:
        oi_hist = _http_get_json(f"{BINANCE_FAPI_BASE}/futures/data/openInterestHist?symbol={binance_sym}&period=1h&limit=5", timeout=6)
        if isinstance(oi_hist, list) and len(oi_hist) >= 2:
            oi_old = float(oi_hist[0].get("sumOpenInterestValue") or oi_hist[0].get("sumOpenInterest") or 0)
            oi_new = float(oi_hist[-1].get("sumOpenInterestValue") or oi_hist[-1].get("sumOpenInterest") or 0)
            if oi_old > 0:
                out["oi_change_pct"] = round(((oi_new - oi_old) / oi_old) * 100.0, 2)
    except Exception:
        pass
    try:
        tk = _http_get_json(f"{BINANCE_FAPI_BASE}/futures/data/takerlongshortRatio?symbol={binance_sym}&period=1h&limit=3", timeout=6)
        if isinstance(tk, list) and tk:
            out["taker_ratio"] = round(float(tk[-1].get("buySellRatio") or 1.0), 2)
    except Exception:
        pass
    return out


# ==============================================================================
# Indicators & Market Structure (Quantitative Layer)
# ==============================================================================
def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift(1)).abs()
    lc = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    delta = s.diff()
    gain = delta.clip(lower=0).rolling(n).mean()
    loss = (-delta.clip(upper=0)).rolling(n).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def get_btc_gate() -> dict:
    df_4h = fetch_binance_ohlcv("BTCUSDT", "4h", limit=120)
    df_1h = fetch_binance_ohlcv("BTCUSDT", "1h", limit=120)
    if df_4h.empty or df_1h.empty or len(df_4h) < 55 or len(df_1h) < 55:
        return {"state": "محايد", "allow_buy": True, "allow_sell": True, "btc_price": 0.0}
    c4 = float(df_4h["Close"].iloc[-1])
    e4_20 = float(ema(df_4h["Close"], 20).iloc[-1])
    e4_50 = float(ema(df_4h["Close"], 50).iloc[-1])
    c1 = float(df_1h["Close"].iloc[-1])
    e1_50 = float(ema(df_1h["Close"], 50).iloc[-1])

    if c4 > e4_20 and e4_20 > e4_50 and c1 >= e1_50:
        return {"state": "صاعد 🟢", "allow_buy": True, "allow_sell": False, "btc_price": round(c1, 2)}
    if c4 < e4_20 and e4_20 < e4_50 and c1 <= e1_50:
        return {"state": "هابط 🔴", "allow_buy": False, "allow_sell": True, "btc_price": round(c1, 2)}
    return {"state": "عرضي/محايد 🟡", "allow_buy": True, "allow_sell": True, "btc_price": round(c1, 2)}


def _detect_fvg(df: pd.DataFrame, direction: str, lookback: int = 18) -> tuple[float, float] | None:
    sub = df.iloc[-lookback:]
    if len(sub) < 5:
        return None
    for i in range(len(sub) - 2, 1, -1):
        c_prev = sub.iloc[i - 2]
        c_next = sub.iloc[i]
        if direction == "شراء" and float(c_next["Low"]) > float(c_prev["High"]):
            return float(c_prev["High"]), float(c_next["Low"])
        if direction == "بيع" and float(c_next["High"]) < float(c_prev["Low"]):
            return float(c_next["High"]), float(c_prev["Low"])
    return None


def _detect_sweep(df: pd.DataFrame, direction: str) -> bool:
    if len(df) < 25:
        return False
    prev = df.iloc[-22:-4]
    recent = df.iloc[-4:]
    if direction == "شراء":
        swing_low = float(prev["Low"].min())
        return bool((recent["Low"] < swing_low).any() and float(df["Close"].iloc[-1]) > swing_low)
    swing_high = float(prev["High"].max())
    return bool((recent["High"] > swing_high).any() and float(df["Close"].iloc[-1]) < swing_high)


# ==============================================================================
# Optional AI Filter (Gemini REST API — Graceful fallback if no GEMINI_API_KEY)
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
        flash_cands = []
        other_cands = []
        skip_words = ("embed", "imagen", "veo", "tts", "audio", "live", "robotics", "computer-use", "image")
        for m in data.get("models", []):
            methods = m.get("supportedGenerationMethods") or []
            if "generateContent" not in methods:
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
        return "رقمي فقط", "مفتاح GEMINI_API_KEY غير مضاف — تم الاعتماد على التقييم الرقمي الكامل"

    with _AI_LOCK:
        time.sleep(4.0)
        return _run_ai_review_locked(setup, api_key)


def _run_ai_review_locked(setup: dict, api_key: str) -> tuple[str, str]:
    models = _discover_gemini_models(api_key)
    prompt = (
        "أنت محلل مخاطر كمّي لصفقات الكريبتو على فريم الساعة (1h). "
        "راجع الصفقة الرقمية التالية وأجب بصيغة JSON فقط بدون أي نص خارجي:\n"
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
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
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
# Core Setup Scanner
# ==============================================================================
def analyze_symbol(exness_sym: str, btc_gate: dict) -> dict | None:
    cfg = SYMBOLS_MAP[exness_sym]
    is_gold = bool(cfg.get("is_gold"))
    if is_gold and not is_gold_market_open():
        return None

    df_1h = fetch_ohlcv(exness_sym, "1h", limit=180)
    df_4h = fetch_ohlcv(exness_sym, "4h", limit=120)
    df_1d = fetch_ohlcv(exness_sym, "1d", limit=80)
    if df_1h.empty or df_4h.empty or len(df_1h) < 60 or len(df_4h) < 55:
        return None

    # 1) تحديد الاتجاه من 4h + 1d
    c4 = float(df_4h["Close"].iloc[-1])
    e4_20 = float(ema(df_4h["Close"], 20).iloc[-1])
    e4_50 = float(ema(df_4h["Close"], 50).iloc[-1])
    if c4 > e4_20 and e4_20 > e4_50:
        direction = "شراء"
    elif c4 < e4_20 and e4_20 < e4_50:
        direction = "بيع"
    else:
        return None

    # 2) بوابة BTC للعملات البديلة
    if not is_gold and exness_sym != "BTCUSDm":
        if direction == "شراء" and not btc_gate["allow_buy"]:
            return None
        if direction == "بيع" and not btc_gate["allow_sell"]:
            return None

    # 3) فلتر الزخم والسيولة على فريم 1h
    c1 = float(df_1h["Close"].iloc[-1])
    e1_20 = float(ema(df_1h["Close"], 20).iloc[-1])
    e1_50 = float(ema(df_1h["Close"], 50).iloc[-1])
    atr_1h = float(atr(df_1h, 14).iloc[-1])
    if not np.isfinite(atr_1h) or atr_1h <= 0:
        return None
    rsi_1h = float(rsi(df_1h["Close"], 14).iloc[-1])

    # رفض التذبذب الميت
    if (atr_1h / c1) * 100.0 < (0.12 if is_gold else 0.35):
        return None

    # التحقق من توافق 1h مع اتجاه 4h (مع هامش لإعادة الاختبار)
    if direction == "شراء" and c1 < e1_50 * 0.992:
        return None
    if direction == "بيع" and c1 > e1_50 * 1.008:
        return None

    # 4) تحديد منطقة الدخول (FVG أو ارتداد EMA20)، الوقف (مع هامش سبريد Exness)، والأهداف
    fvg = _detect_fvg(df_1h, direction, lookback=16)
    has_sweep = _detect_sweep(df_1h, direction)
    spread_buf = c1 * (cfg["spread_buf_pct"] / 100.0)

    if direction == "شراء":
        entry = (fvg[0] + fvg[1]) / 2.0 if fvg and fvg[1] <= c1 * 1.006 else min(c1, e1_20)
        swing_low = float(df_1h["Low"].iloc[-14:].min())
        raw_sl = min(swing_low, entry - 0.8 * atr_1h)
        stop_loss = raw_sl - (0.25 * atr_1h) - spread_buf
        risk = entry - stop_loss
        if risk <= 0 or (risk / entry) * 100.0 > (1.8 if is_gold else 4.5):
            return None
        target_1 = entry + 1.5 * risk
        next_liq = float(df_4h["High"].iloc[-40:].max())
        target_2 = max(entry + 2.2 * risk, min(next_liq, entry + 3.5 * risk))
        if (target_2 - entry) / risk < MIN_RR_TP2:
            return None
    else:
        entry = (fvg[0] + fvg[1]) / 2.0 if fvg and fvg[0] >= c1 * 0.994 else max(c1, e1_20)
        swing_high = float(df_1h["High"].iloc[-14:].max())
        raw_sl = max(swing_high, entry + 0.8 * atr_1h)
        stop_loss = raw_sl + (0.25 * atr_1h) + spread_buf
        risk = stop_loss - entry
        if risk <= 0 or (risk / entry) * 100.0 > (1.8 if is_gold else 4.5):
            return None
        target_1 = entry - 1.5 * risk
        next_liq = float(df_4h["Low"].iloc[-40:].min())
        target_2 = min(entry - 2.2 * risk, max(next_liq, entry - 3.5 * risk))
        if (entry - target_2) / risk < MIN_RR_TP2:
            return None

    rr_ratio = round(abs(target_2 - entry) / risk, 2)

    # 5) بيانات Binance Futures الإضافية
    fut = fetch_futures_metrics(cfg["binance"], is_gold=is_gold)
    fp = fut["funding_pct"]
    oi_chg = fut["oi_change_pct"]
    tr = fut["taker_ratio"]

    # 6) نظام التقييم من 10 نقاط
    score = 0
    notes = []
    # توافق 1D (2 نقاط)
    if not df_1d.empty and len(df_1d) >= 35:
        c1d = float(df_1d["Close"].iloc[-1])
        e1d = float(ema(df_1d["Close"], 20).iloc[-1])
        if (direction == "شراء" and c1d > e1d) or (direction == "بيع" and c1d < e1d):
            score += 2
            notes.append("1D متوافق")
        else:
            score += 1
    else:
        score += 1

    # هيكل 4h (2 نقاط)
    score += 2
    notes.append("4H متوافق")

    # سحب سيولة أو FVG (2 نقاط)
    if has_sweep:
        score += 1
        notes.append("Sweep")
    if fvg:
        score += 1
        notes.append("FVG")

    # RSI صحي (غير متشبع بشدة) (1 نقطة)
    if (direction == "شراء" and 38 <= rsi_1h <= 66) or (direction == "بيع" and 34 <= rsi_1h <= 62):
        score += 1

    # Funding غير متكدّس عكس الصفقة (1 نقطة)
    if np.isfinite(fp):
        if (direction == "شراء" and fp <= 0.03) or (direction == "بيع" and fp >= -0.02):
            score += 1
        elif (direction == "شراء" and fp >= 0.08) or (direction == "بيع" and fp <= -0.06):
            score -= 1
            notes.append("Funding متكدس")

    # Open Interest + Taker Flow (2 نقاط)
    if np.isfinite(oi_chg) and oi_chg >= 1.5:
        score += 1
        notes.append(f"OI +{oi_chg}%")
    if np.isfinite(tr):
        if (direction == "شراء" and tr >= 1.05) or (direction == "بيع" and tr <= 0.95):
            score += 1

    score = max(1, min(10, int(score)))
    if score < MIN_SCORE_TO_LOG:
        return None

    # مفتاح فريد للمنطقة يمنع التكرار نهائياً
    zone_bucket = round(entry / max(atr_1h * 0.6, 1e-6))
    zone_key = f"{exness_sym}|{direction}|Z{zone_bucket}"

    setup = {
        "exness_symbol": exness_sym,
        "binance_symbol": cfg["binance"],
        "direction": direction,
        "zone_key": zone_key,
        "current_price": c1,
        "entry": entry,
        "stop_loss": stop_loss,
        "target_1": target_1,
        "target_2": target_2,
        "rr_ratio": rr_ratio,
        "score_10": score,
        "btc_gate": btc_gate["state"],
        "funding_pct": fp,
        "oi_change_pct": oi_chg,
        "taker_ratio": tr,
        "rsi_1h": round(rsi_1h, 1),
        "notes": " | ".join(notes),
    }

    ai_verdict, ai_reason = run_ai_review({
        "symbol": exness_sym,
        "direction": direction,
        "score_10": score,
        "rr": rr_ratio,
        "rsi_1h": round(rsi_1h, 1),
        "btc_gate": btc_gate["state"],
        "funding_pct": None if not np.isfinite(fp) else fp,
        "oi_change_pct": None if not np.isfinite(oi_chg) else oi_chg,
        "taker_ratio": None if not np.isfinite(tr) else tr,
        "signals": notes,
    })
    setup["ai_verdict"] = ai_verdict
    setup["ai_reason"] = ai_reason
    return setup


# ==============================================================================
# Trade Lifecycle Updater & Weekly Stats Helper
# ==============================================================================
def weekly_stats_line(df: pd.DataFrame) -> str:
    if df.empty:
        return "📊 إحصائيات الأسبوع: لا توجد صفقات مغلقة بعد"
    closed_mask = ~df["status"].isin(["نشطة", "بانتظار الدخول ⏳", "ملغاة (انتهت الصلاحية) ⚪", "هدف 1 (نصف + BE) 🎯"])
    cdf = df[closed_mask].copy()
    cdf["close_dt"] = pd.to_datetime(cdf["close_time"], errors="coerce")
    week_c = cdf[cdf["close_dt"] >= (datetime.now() - timedelta(days=7))]
    if week_c.empty:
        return "📊 إحصائيات الأسبوع: لا توجد صفقات مغلقة بعد"
    wins = int((week_c["r_multiple"] > 0).sum())
    tot = len(week_c)
    wr = wins / tot * 100.0
    total_r = float(week_c["r_multiple"].sum())
    return f"📊 الأسبوع: {tot} مغلقة | نجاح <b>{wr:.1f}%</b> | صافي <b>{total_r:+.2f}R</b>"


def is_daily_loss_cap_hit(df: pd.DataFrame) -> bool:
    if df.empty:
        return False
    closed_mask = ~df["status"].isin(["نشطة", "بانتظار الدخول ⏳", "ملغاة (انتهت الصلاحية) ⚪", "هدف 1 (نصف + BE) 🎯"])
    cdf = df[closed_mask].copy()
    cdf["close_dt"] = pd.to_datetime(cdf["close_time"], errors="coerce")
    today_c = cdf[cdf["close_dt"].dt.date == datetime.now().date()]
    if today_c.empty:
        return False
    return float(today_c["r_multiple"].sum()) <= DAILY_LOSS_CAP_R


def update_open_trades(df: pd.DataFrame, sent_keys: set[str]) -> tuple[bool, bool]:
    changed, log_changed = False, False
    active_mask = df["status"].isin(["نشطة", "بانتظار الدخول ⏳", "هدف 1 (نصف + BE) 🎯"])
    for idx in df[active_mask].index.tolist():
        sym = str(df.at[idx, "exness_symbol"])
        if sym not in SYMBOLS_MAP:
            continue
        direction = str(df.at[idx, "direction"])
        entry = float(df.at[idx, "entry"])
        sl = float(df.at[idx, "stop_loss"])
        tp1 = float(df.at[idx, "target_1"])
        tp2 = float(df.at[idx, "target_2"])
        tp1_done = bool(df.at[idx, "tp1_hit"])
        curr_st = str(df.at[idx, "status"])
        risk = max(abs(entry - sl), 1e-8)

        bars = fetch_ohlcv(sym, "1h", limit=10)
        if bars.empty:
            continue
        last_high = float(bars["High"].iloc[-1])
        last_low = float(bars["Low"].iloc[-1])
        last_close = float(bars["Close"].iloc[-1])

        if curr_st == "بانتظار الدخول ⏳":
            try:
                odt = pd.to_datetime(str(df.at[idx, "open_time"]))
                if (datetime.now() - odt) >= timedelta(hours=PENDING_EXPIRE_HOURS):
                    df.at[idx, "status"] = "ملغاة (انتهت الصلاحية) ⚪"
                    df.at[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                    changed = True
                    continue
            except Exception:
                pass
            if (direction == "شراء" and last_low <= entry) or (direction == "بيع" and last_high >= entry):
                curr_st = "نشطة"
                df.at[idx, "status"] = "نشطة"
                changed = True

        if curr_st in ("نشطة", "هدف 1 (نصف + BE) 🎯"):
            eff_sl = entry if tp1_done else sl
            hit_sl = (direction == "شراء" and last_low <= eff_sl) or (direction == "بيع" and last_high >= eff_sl)
            hit_tp1 = (direction == "شراء" and last_high >= tp1) or (direction == "بيع" and last_low <= tp1)
            hit_tp2 = (direction == "شراء" and last_high >= tp2) or (direction == "بيع" and last_low <= tp2)

            if hit_sl:
                r_mult = 0.75 if tp1_done else -1.0
                new_st = "إغلاق على الدخول 🟡" if tp1_done else "وقف خسارة ❌"
                pnl_pct = round(((eff_sl - entry) / entry * 100.0) * (1 if direction == "شراء" else -1), 2)
                df.at[idx, "status"] = new_st
                df.at[idx, "exit_price"] = eff_sl
                df.at[idx, "r_multiple"] = r_mult
                df.at[idx, "pnl_pct"] = 0.75 * abs((tp1 - entry) / entry * 100.0) if tp1_done else pnl_pct
                df.at[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                changed = True
                ckey = f"CLOSE|{df.at[idx, 'id']}|{new_st}"
                if ckey not in sent_keys:
                    msg = (
                        f"🔔 <b>إغلاق صفقة — {sym} ({direction})</b>\n"
                        f"الحالة: <b>{new_st}</b> | النتيجة: <b>{r_mult:+.2f}R</b>\n"
                        f"{weekly_stats_line(df)}"
                    )
                    if send_telegram(msg):
                        sent_keys.add(ckey)
                        log_changed = True
                continue

            if not tp1_done and hit_tp1:
                df.at[idx, "tp1_hit"] = True
                df.at[idx, "status"] = "هدف 1 (نصف + BE) 🎯"
                df.at[idx, "r_multiple"] = 0.75
                changed = True
                t1k = f"TP1|{df.at[idx, 'id']}"
                if t1k not in sent_keys:
                    msg = (
                        f"🎯 <b>هدف 1 تحقق — {sym} ({direction})</b>\n"
                        f"تم حجز 50% عند <code>{_fmt_price(tp1)}</code> ونقل الوقف للدخول <code>{_fmt_price(entry)}</code>."
                    )
                    if send_telegram(msg):
                        sent_keys.add(t1k)
                        log_changed = True

            if hit_tp2:
                tp2_r = abs(tp2 - entry) / risk
                total_r = round(0.5 * 1.5 + 0.5 * tp2_r, 2)
                df.at[idx, "status"] = "هدف 2 ✅"
                df.at[idx, "exit_price"] = tp2
                df.at[idx, "r_multiple"] = total_r
                df.at[idx, "pnl_pct"] = round(abs((tp2 - entry) / entry * 100.0) * 0.8, 2)
                df.at[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                changed = True
                t2k = f"TP2|{df.at[idx, 'id']}"
                if t2k not in sent_keys:
                    msg = (
                        f"✅ <b>هدف 2 كامل — {sym} ({direction})</b>\n"
                        f"العائد: <b>+{total_r:.2f}R</b> عند <code>{_fmt_price(tp2)}</code>\n"
                        f"{weekly_stats_line(df)}"
                    )
                    if send_telegram(msg):
                        sent_keys.add(t2k)
                        log_changed = True

    return changed, log_changed


def main() -> None:
    df = load_trades()
    sent_keys = load_alerts_log()

    changed, log_changed = update_open_trades(df, sent_keys)
    daily_halted = is_daily_loss_cap_hit(df)
    btc_gate = get_btc_gate()

    if not daily_halted:
        with ThreadPoolExecutor(max_workers=5) as ex:
            results = list(ex.map(lambda s: analyze_symbol(s, btc_gate), list(SYMBOLS_MAP.keys())))

        for it in results:
            if not it:
                continue
            sym = it["exness_symbol"]
            direction = it["direction"]

            # 1) منع صفقة مفتوحة مكررة
            active_same = df[
                (df["exness_symbol"] == sym)
                & (df["direction"] == direction)
                & (df["status"].isin(["نشطة", "بانتظار الدخول ⏳", "هدف 1 (نصف + BE) 🎯"]))
            ]
            # 2) منع تكرار نفس المنطقة نهائياً حتى بعد الإغلاق
            same_zone = df[df["zone_key"] == it["zone_key"]]
            # 3) فترة تهدئة بعد ضرب الوقف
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
                continue

            if it["ai_verdict"] == "تجاهل":
                continue

            init_st = "نشطة" if abs(it["current_price"] - it["entry"]) / it["entry"] * 100.0 <= 0.35 else "بانتظار الدخول ⏳"
            new_row = {
                "id": int(time.time() * 1000),
                "exness_symbol": sym,
                "binance_symbol": it["binance_symbol"],
                "direction": direction,
                "zone_key": it["zone_key"],
                "open_time": datetime.now().strftime("%Y-%m-%d %H:%M"),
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
            }
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
            changed = True
            time.sleep(0.01)

            akey = f"OPEN|{it['zone_key']}"
            if it["score_10"] >= MIN_SCORE_TO_ALERT and akey not in sent_keys:
                dir_icon = "🟢 شراء (BUY)" if direction == "شراء" else "🔴 بيع (SELL)"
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
                    f"🚀 <b>EXNESS 1H — {sym}</b> | {dir_icon}\n"
                    f"⭐ التقييم: <b>{it['score_10']}/10</b> | {init_st} | BTC: {it['btc_gate']}\n"
                    f"📥 الدخول: <code>{_fmt_price(it['entry'])}</code>\n"
                    f"🛑 الوقف: <code>{_fmt_price(it['stop_loss'])}</code>\n"
                    f"✅ هدف 1: <code>{_fmt_price(it['target_1'])}</code> (1.5R)\n"
                    f"🎯 هدف 2: <code>{_fmt_price(it['target_2'])}</code> (<b>1:{it['rr_ratio']}</b>)"
                    f"{fut_line}{ai_line}\n"
                    f"🧩 الإشارات: {it['notes']}"
                )
                if send_telegram(msg):
                    sent_keys.add(akey)
                    log_changed = True

    if changed or not os.path.exists(TRADES_FILE):
        save_trades(df)
    if log_changed or not os.path.exists(ALERTS_LOG_FILE):
        save_alerts_log(sent_keys)
    print(f"Done: {len(df)} total trades | BTC gate: {btc_gate['state']} | Daily halt: {daily_halted}")


if __name__ == "__main__":
    main()
