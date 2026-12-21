import json
import math
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import yfinance as yf

TRADES_FILE = "unicorn_trades.csv"
ALERTS_LOG_FILE = "unicorn_alerts_log.csv"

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

WATCHLIST = [
    "SPX", "NDX", "SPY", "QQQ", "NVDA", "AAPL", "TSLA", "MSFT", "AMZN", "META", "GOOGL", "CRWD", "RDDT", "XOM", "ARM", "FSLR", "ANET", "AVGO", "LOW", "SBUX", "DLTR", "CVX", "SPCX", "ADBE", "SNDX", "MRVL", "KLAC", "AEM", "ZM", "NUE", "APD", "QCOM", "SHOP", "ABNB", "LYFT", "SNOW", "DOCU", "CSCO", "INTC", "AMD", "ES=F", "NQ=F", "CL=F", "YM=F", "GC=F", "BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD",
]

EXEC_TF = "15m"
HTF_TF = "4h"
MIN_LOG_SCORE = 65
MIN_ALERT_SCORE = 80


# ==============================================================================
# Telegram
# ==============================================================================
def send_telegram(text: str) -> bool:
    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not bot_token or not chat_id:
        return False
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {"chat_id": chat_id, "text": text, "parse_mode": "HTML"}
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json", "User-Agent": "Unicorn-Auto-Alerts"},
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            return resp.status == 200
    except Exception:
        return False


def format_alert(item: dict, regime: dict | None) -> str:
    fmt = ".4f" if item["entry"] < 10 else ".2f"
    cur_p = item.get("current_price", item["entry"])
    dir_icon = "🟢 شراء (Bullish Unicorn)" if item["direction"] == "شراء" else "🔴 بيع (Bearish Unicorn)"
    grade = "A+" if item["score"] >= 80 else "B"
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


# ==============================================================================
# Data Fetchers (Binance + Alpaca + yfinance)
# ==============================================================================
def is_crypto(symbol: str) -> bool:
    s = symbol.upper().strip()
    return s.endswith("-USD") and "=" not in s


def is_us_equity(symbol: str) -> bool:
    s = symbol.upper().strip()
    return not (s.endswith("-USD") or "=" in s or s.startswith("^") or s in ("SPX", "NDX"))


def _fetch_binance(symbol: str, interval: str, limit: int = 250) -> pd.DataFrame:
    pair = symbol.upper().replace("-USD", "USDT")
    endpoints = [
        f"https://data-api.binance.vision/api/v3/klines?symbol={pair}&interval={interval}&limit={limit}",
        f"https://api.binance.com/api/v3/klines?symbol={pair}&interval={interval}&limit={limit}",
    ]
    for url in endpoints:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=5) as resp:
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
            return df[["Open", "High", "Low", "Close", "Volume"]].dropna().sort_index(ascending=True)
        except Exception:
            continue
    return pd.DataFrame()


def _fetch_alpaca(symbol: str, interval: str, days_back: int = 25, limit: int = 350) -> pd.DataFrame:
    key = os.environ.get("ALPACA_API_KEY", "").strip()
    sec = os.environ.get("ALPACA_SECRET_KEY", "").strip()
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
            headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec, "User-Agent": "Unicorn-Auto-Alerts"},
        )
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        bars = data.get("bars") or []
        if not bars:
            return pd.DataFrame()
        df = pd.DataFrame(bars)
        df.index = pd.to_datetime(df["t"], utc=True)
        df = df.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
        for col in ("Open", "High", "Low", "Close", "Volume"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df[["Open", "High", "Low", "Close", "Volume"]].dropna().iloc[::-1].sort_index(ascending=True)
    except Exception:
        return pd.DataFrame()


def fetch_ohlcv(symbol: str, interval: str, period: str = "15d") -> pd.DataFrame:
    if is_crypto(symbol):
        df = _fetch_binance(symbol, interval, limit=250)
        if not df.empty:
            return df
    if is_us_equity(symbol):
        days_back = 5 if interval == "1m" else (25 if interval in ("5m", "15m") else 90)
        df = _fetch_alpaca(symbol, interval, days_back=days_back, limit=350)
        if not df.empty:
            return df
    try:
        yf_int = "1h" if interval == "4h" else interval
        yf_per = "60d" if interval == "4h" else period
        s_up = symbol.upper().strip()
        yf_sym = "^GSPC" if s_up in ("SPX", "^SPX") else ("^NDX" if s_up in ("NDX", "^NDX") else symbol)
        df = yf.download(yf_sym, period=yf_per, interval=yf_int, progress=False, auto_adjust=False, threads=False, timeout=8)
        if df is None or df.empty:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        if interval == "4h" and not df.empty:
            df = df.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
        return df
    except Exception:
        return pd.DataFrame()


# ==============================================================================
# Market Regime (SPY + QQQ + VIX + GEX)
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
    res = {"available": False, "net_gex_m": 0.0, "label": "غير متاح"}
    if spot <= 0:
        return res
    try:
        tk = yf.Ticker("SPY")
        exps = tk.options
        if not exps:
            return res
        now_dt = datetime.utcnow()
        net_gex = 0.0
        has_data = False
        for exp_str in exps[:2]:
            exp_dt = datetime.strptime(exp_str, "%Y-%m-%d")
            t_years = max((exp_dt - now_dt).total_seconds() / 86400.0, 0.5) / 365.0
            chain = tk.option_chain(exp_str)
            for _, row in chain.calls.iterrows():
                k, oi, iv = float(row.get("strike", 0) or 0), float(row.get("openInterest", 0) or 0), float(row.get("impliedVolatility", 0) or 0)
                if oi > 0 and iv > 0 and abs(k - spot) / spot <= 0.08:
                    net_gex += oi * _bs_gamma(spot, k, t_years, iv) * 100.0 * (spot ** 2) * 0.01
                    has_data = True
            for _, row in chain.puts.iterrows():
                k, oi, iv = float(row.get("strike", 0) or 0), float(row.get("openInterest", 0) or 0), float(row.get("impliedVolatility", 0) or 0)
                if oi > 0 and iv > 0 and abs(k - spot) / spot <= 0.08:
                    net_gex -= oi * _bs_gamma(spot, k, t_years, iv) * 100.0 * (spot ** 2) * 0.01
                    has_data = True
        net_m = net_gex / 1_000_000.0
        res["available"] = has_data
        res["net_gex_m"] = round(net_m, 1)
        res["label"] = f"موجب ({net_m:+.1f}M)" if net_m >= 0 else f"سالب ({net_m:+.1f}M)"
        return res
    except Exception:
        return res


def compute_market_regime() -> dict:
    spy_df = fetch_ohlcv("SPY", "1h", "30d")
    qqq_df = fetch_ohlcv("QQQ", "1h", "30d")
    vix_df = fetch_ohlcv("^VIX", "1d", "10d")

    def _pts(df):
        if df is None or len(df) < 55:
            return 0.0, 15.0
        c = df["Close"]
        p = float(c.iloc[-1])
        e20 = float(c.ewm(span=20, adjust=False).mean().iloc[-1])
        e50 = float(c.ewm(span=50, adjust=False).mean().iloc[-1])
        return p, (15.0 if p > e20 else 0.0) + (15.0 if e20 > e50 else 0.0)

    spy_p, spy_pts = _pts(spy_df)
    _, qqq_pts = _pts(qqq_df)
    vix_pts = 12.5
    if vix_df is not None and len(vix_df) >= 2:
        v = float(vix_df["Close"].iloc[-1])
        pv = float(vix_df["Close"].iloc[-2])
        chg = ((v - pv) / max(pv, 1e-9)) * 100.0
        vix_pts = 25.0 if v < 16 else (18.0 if v < 20 else (10.0 if v < 25 else 3.0))
        if chg >= 3.0:
            vix_pts = max(0.0, vix_pts - 5.0)
        elif chg <= -2.0:
            vix_pts = min(25.0, vix_pts + 3.0)

    gex = _compute_spy_gex(spy_p)
    if gex["available"]:
        buy_pct = int(round(spy_pts + qqq_pts + vix_pts + (15.0 if gex["net_gex_m"] >= 0 else 4.0)))
    else:
        buy_pct = int(round(((spy_pts + qqq_pts + vix_pts) / 85.0) * 100.0))
    buy_pct = max(0, min(100, buy_pct))
    verdict = "شراء 🟢" if buy_pct >= 65 else ("محايد 🟡" if buy_pct >= 40 else "بيع 🔴")
    return {"verdict": verdict, "buy_pct": buy_pct, "gex": gex}


# ==============================================================================
# Unicorn Detection Logic
# ==============================================================================
def _swing_lows(df: pd.DataFrame, wing: int = 3) -> list[int]:
    lows = df["Low"].values
    return [i for i in range(wing, len(df) - wing) if lows[i] == min(lows[i - wing : i + wing + 1])]


def _swing_highs(df: pd.DataFrame, wing: int = 3) -> list[int]:
    highs = df["High"].values
    return [i for i in range(wing, len(df) - wing) if highs[i] == max(highs[i - wing : i + wing + 1])]


def _htf_ok(htf_df: pd.DataFrame, price: float, direction: str) -> tuple[bool, str]:
    if htf_df is None or len(htf_df) < 15:
        return False, "غير متاح"
    recent = htf_df.iloc[-30:]
    for i in range(len(recent) - 1, 2, -1):
        if direction == "شراء" and recent["Low"].iloc[i] > recent["High"].iloc[i - 2]:
            if float(recent["High"].iloc[i - 2]) * 0.985 <= price <= float(recent["Low"].iloc[i]) * 1.02:
                return True, "منطقة طلب/فجوة FVG على 4h"
        elif direction == "بيع" and recent["High"].iloc[i] < recent["Low"].iloc[i - 2]:
            if float(recent["High"].iloc[i]) * 0.98 <= price <= float(recent["Low"].iloc[i - 2]) * 1.015:
                return True, "منطقة عرض/فجوة FVG على 4h"
    return False, "خارج منطقة 4h"


def detect_unicorn(df: pd.DataFrame, htf_df: pd.DataFrame, direction: str) -> dict | None:
    if df is None or len(df) < 40:
        return None
    work = df.iloc[-120:].copy()
    opens, highs, lows, closes = work["Open"].values, work["High"].values, work["Low"].values, work["Close"].values
    n = len(work)
    cur = float(closes[-1])
    sw_l = _swing_lows(work, 3)
    sw_h = _swing_highs(work, 3)

    if direction == "شراء":
        for sw_idx in reversed(sw_l):
            if sw_idx < 6 or sw_idx > n - 8:
                continue
            prev_low = float(lows[sw_idx])
            sweep_idx = None
            sweep_low = prev_low
            for j in range(sw_idx + 2, min(n - 4, sw_idx + 30)):
                if lows[j] < prev_low:
                    sub = int(np.argmin(lows[j : min(n - 3, j + 5)]))
                    sweep_idx = j + sub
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
            rng = np.maximum(highs[sweep_idx + 1 : mss_idx + 1] - lows[sweep_idx + 1 : mss_idx + 1], 1e-9)
            body_r = float(np.mean(np.abs(closes[sweep_idx + 1 : mss_idx + 1] - opens[sweep_idx + 1 : mss_idx + 1]) / rng))
            if body_r < 0.42:
                continue
            brk_idx = next((b for b in range(sweep_idx - 1, piv_idx - 1, -1) if closes[b] > opens[b]), None)
            if brk_idx is None:
                continue
            b_lo, b_hi = float(lows[brk_idx]), float(highs[brk_idx])
            fvg = None
            for f in range(max(2, sweep_idx + 2), min(n, mss_idx + 3)):
                if lows[f] > highs[f - 2]:
                    f_lo, f_hi = float(highs[f - 2]), float(lows[f])
                    o_lo, o_hi = max(f_lo, b_lo), min(f_hi, b_hi)
                    if o_lo <= o_hi:
                        fvg = (f, o_lo, o_hi)
                        break
            if fvg is None:
                continue
            f_idx, o_lo, o_hi = fvg
            if (f_idx + 1 < n and np.min(closes[f_idx + 1 :]) < b_lo * 0.997) or cur < b_lo * 0.998:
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
            sl = (min(b_lo, sweep_low) if (entry - sweep_low) <= (entry - b_lo) * 1.35 else b_lo) * 0.9985
            if sl >= entry:
                continue
            risk = entry - sl
            opp = [float(highs[h]) for h in sw_h if h < piv_idx and highs[h] > entry * 1.004]
            t1 = max(min(opp) if opp else float(max(highs[mss_idx], piv_high * 1.005)), entry + 2.0 * risk)
            t2 = max(t1 * 1.015, entry + 3.0 * risk)
            if (f_idx + 1 < n and float(np.max(highs[f_idx + 1 :])) >= t1) or abs((cur - o_hi) / entry) * 100 > 5.0:
                continue
            htf_yes, htf_note = _htf_ok(htf_df, o_lo, "شراء")
            score = min(100, 45 + (20 if body_r >= 0.62 else (14 if body_r >= 0.50 else 8)) + (20 if htf_yes else 0) + 15)
            state = "🎯 داخل منطقة التداخل الآن" if o_lo <= cur <= o_hi * 1.003 else "⏳ بانتظار العودة للاختبار"
            return {
                "direction": "شراء", "current_price": cur, "overlap_zone": (o_lo, o_hi), "entry": entry, "stop_loss": sl,
                "target_1": t1, "target_2": t2, "rr_ratio": round((t1 - entry) / risk, 2),
                "htf_note": htf_note, "entry_state": state, "score": score,
            }
    else:
        for sw_idx in reversed(sw_h):
            if sw_idx < 6 or sw_idx > n - 8:
                continue
            prev_high = float(highs[sw_idx])
            sweep_idx = None
            sweep_high = prev_high
            for j in range(sw_idx + 2, min(n - 4, sw_idx + 30)):
                if highs[j] > prev_high:
                    sub = int(np.argmax(highs[j : min(n - 3, j + 5)]))
                    sweep_idx = j + sub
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
            rng = np.maximum(highs[sweep_idx + 1 : mss_idx + 1] - lows[sweep_idx + 1 : mss_idx + 1], 1e-9)
            body_r = float(np.mean(np.abs(closes[sweep_idx + 1 : mss_idx + 1] - opens[sweep_idx + 1 : mss_idx + 1]) / rng))
            if body_r < 0.42:
                continue
            brk_idx = next((b for b in range(sweep_idx - 1, piv_idx - 1, -1) if closes[b] < opens[b]), None)
            if brk_idx is None:
                continue
            b_lo, b_hi = float(lows[brk_idx]), float(highs[brk_idx])
            fvg = None
            for f in range(max(2, sweep_idx + 2), min(n, mss_idx + 3)):
                if highs[f] < lows[f - 2]:
                    f_lo, f_hi = float(highs[f]), float(lows[f - 2])
                    o_lo, o_hi = max(f_lo, b_lo), min(f_hi, b_hi)
                    if o_lo <= o_hi:
                        fvg = (f, o_lo, o_hi)
                        break
            if fvg is None:
                continue
            f_idx, o_lo, o_hi = fvg
            if (f_idx + 1 < n and np.max(closes[f_idx + 1 :]) > b_hi * 1.003) or cur > b_hi * 1.002:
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
            sl = (max(b_hi, sweep_high) if (sweep_high - entry) <= (b_hi - entry) * 1.35 else b_hi) * 1.0015
            if sl <= entry:
                continue
            risk = sl - entry
            opp = [float(lows[l]) for l in sw_l if l < piv_idx and lows[l] < entry * 0.996]
            t1 = min(max(opp) if opp else float(min(lows[mss_idx], piv_low * 0.995)), entry - 2.0 * risk)
            t2 = min(t1 * 0.985, entry - 3.0 * risk)
            if (f_idx + 1 < n and float(np.min(lows[f_idx + 1 :])) <= t1) or abs((o_lo - cur) / entry) * 100 > 5.0:
                continue
            htf_yes, htf_note = _htf_ok(htf_df, o_hi, "بيع")
            score = min(100, 45 + (20 if body_r >= 0.62 else (14 if body_r >= 0.50 else 8)) + (20 if htf_yes else 0) + 15)
            state = "🎯 داخل منطقة التداخل الآن" if o_lo * 0.997 <= cur <= o_hi else "⏳ بانتظار الارتداد للاختبار"
            return {
                "direction": "بيع", "current_price": cur, "overlap_zone": (o_lo, o_hi), "entry": entry, "stop_loss": sl,
                "target_1": t1, "target_2": t2, "rr_ratio": round((entry - t1) / risk, 2),
                "htf_note": htf_note, "entry_state": state, "score": score,
            }
    return None


def classify_market_type(symbol: str) -> str:
    s = symbol.upper().strip()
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
    if not os.path.exists(TRADES_FILE):
        return pd.DataFrame(columns=TRADE_COLUMNS)
    df = pd.read_csv(TRADES_FILE)
    for col in TRADE_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    for col in ("symbol", "direction", "timeframe", "market_type", "market_align", "open_time", "close_time", "overlap_zone", "htf_confluence", "status", "notes"):
        df[col] = df[col].fillna("").astype(str)
    for col in ("entry", "stop_loss", "target_1", "target_2", "rr_ratio", "exit_price", "pnl_pct"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    df["score"] = pd.to_numeric(df["score"], errors="coerce").fillna(0).astype(int)
    df["market_type"] = df.apply(
        lambda r: r["market_type"] if str(r["market_type"]).strip() else classify_market_type(str(r["symbol"])),
        axis=1,
    )
    df["market_align"] = df["market_align"].replace("", "غير مصنف")
    return df[TRADE_COLUMNS]


def load_sent_keys() -> set[str]:
    if not os.path.exists(ALERTS_LOG_FILE):
        return set()
    try:
        df = pd.read_csv(ALERTS_LOG_FILE)
        return set(df["alert_key"].dropna().astype(str).tolist())
    except Exception:
        return set()


def save_sent_keys(keys: list[str]) -> None:
    pd.DataFrame({"alert_key": keys[-300:]}).to_csv(ALERTS_LOG_FILE, index=False)


def main() -> None:
    regime = compute_market_regime()
    sent_keys = load_sent_keys()
    trades_df = load_trades()
    trades_changed = False
    keys_changed = False

    def _scan_one(sym: str) -> list[dict]:
        df = fetch_ohlcv(sym, EXEC_TF, "15d")
        if df.empty or len(df) < 40:
            return []
        htf = fetch_ohlcv(sym, HTF_TF, "60d")
        out = []
        for d in ("شراء", "بيع"):
            r = detect_unicorn(df, htf, d)
            if r and r["score"] >= MIN_LOG_SCORE:
                r["symbol"] = sym
                r["timeframe"] = EXEC_TF
                out.append(r)
        return out

    with ThreadPoolExecutor(max_workers=8) as ex:
        for res_list in ex.map(_scan_one, WATCHLIST):
            for item in res_list:
                oz = f"{item['overlap_zone'][0]:.4f} - {item['overlap_zone'][1]:.4f}"
                akey = f"{item['symbol']}|{item['direction']}|{item['timeframe']}|{oz}"
                if item["score"] >= MIN_ALERT_SCORE and akey not in sent_keys:
                    if send_telegram(format_alert(item, regime)):
                        sent_keys.add(akey)
                        keys_changed = True
                active_same = trades_df[
                    (trades_df["symbol"] == item["symbol"])
                    & (trades_df["direction"] == item["direction"])
                    & (trades_df["status"].isin(["نشطة", "بانتظار الدخول ⏳"]))
                ]
                same_zone = trades_df[
                    (trades_df["symbol"] == item["symbol"])
                    & (trades_df["direction"] == item["direction"])
                    & (trades_df["overlap_zone"].astype(str).str.strip() == str(oz).strip())
                ]
                in_cooldown = False
                sl_recent = trades_df[
                    (trades_df["symbol"] == item["symbol"])
                    & (trades_df["direction"] == item["direction"])
                    & (trades_df["status"].astype(str).str.contains("وقف", na=False))
                ]
                if not sl_recent.empty:
                    sl_dts = pd.to_datetime(sl_recent["close_time"], errors="coerce").dropna()
                    if not sl_dts.empty and (datetime.now() - sl_dts.max()) < timedelta(hours=12):
                        in_cooldown = True
                if active_same.empty and same_zone.empty and not in_cooldown:
                    init_st = "نشطة" if "داخل منطقة التداخل" in item["entry_state"] else "بانتظار الدخول ⏳"
                    new_row = {
                        "id": int(time.time() * 1000),
                        "symbol": item["symbol"],
                        "direction": item["direction"],
                        "timeframe": item["timeframe"],
                        "market_type": classify_market_type(item["symbol"]),
                        "market_align": classify_market_alignment(item["direction"], regime),
                        "open_time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        "close_time": "",
                        "overlap_zone": oz,
                        "htf_confluence": item["htf_note"],
                        "score": int(item["score"]),
                        "entry": float(item["entry"]),
                        "stop_loss": float(item["stop_loss"]),
                        "target_1": float(item["target_1"]),
                        "target_2": float(item["target_2"]),
                        "rr_ratio": float(item["rr_ratio"]),
                        "exit_price": np.nan,
                        "status": init_st,
                        "pnl_pct": 0.0,
                        "notes": "",
                    }
                    trades_df = pd.concat([trades_df, pd.DataFrame([new_row])], ignore_index=True)
                    trades_changed = True

    # Update active trades & alert on TP/SL
    for idx in trades_df[trades_df["status"].isin(["نشطة", "بانتظار الدخول ⏳"])].index.tolist():
        sym = str(trades_df.loc[idx, "symbol"])
        direction = str(trades_df.loc[idx, "direction"])
        entry = float(trades_df.loc[idx, "entry"])
        sl = float(trades_df.loc[idx, "stop_loss"])
        t1 = float(trades_df.loc[idx, "target_1"])
        bars = fetch_ohlcv(sym, "1m", "5d")
        if bars.empty:
            continue
        try:
            odt = pd.to_datetime(str(trades_df.loc[idx, "open_time"]))
            if bars.index.tz is not None:
                odt = odt.tz_localize(bars.index.tz)
            bars = bars[bars.index >= odt]
        except Exception:
            pass
        curr_status = str(trades_df.loc[idx, "status"])
        for _, row in bars.iterrows():
            hi, lo = float(row["High"]), float(row["Low"])
            if curr_status == "بانتظار الدخول ⏳":
                if direction == "بيع":
                    if lo <= t1:
                        trades_df.loc[idx, "status"] = "ملغاة (فاتت) ⚪"
                        trades_df.loc[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                        trades_df.loc[idx, "pnl_pct"] = 0.0
                        trades_changed = True
                        break
                    if hi >= entry:
                        curr_status = "نشطة"
                        trades_df.loc[idx, "status"] = "نشطة"
                        trades_changed = True
                else:
                    if hi >= t1:
                        trades_df.loc[idx, "status"] = "ملغاة (فاتت) ⚪"
                        trades_df.loc[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                        trades_df.loc[idx, "pnl_pct"] = 0.0
                        trades_changed = True
                        break
                    if lo <= entry:
                        curr_status = "نشطة"
                        trades_df.loc[idx, "status"] = "نشطة"
                        trades_changed = True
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
                    trades_df.loc[idx, "status"] = st_lbl
                    trades_df.loc[idx, "exit_price"] = ex_p
                    trades_df.loc[idx, "pnl_pct"] = round(pnl, 2)
                    trades_df.loc[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                    trades_changed = True
                    fmt = ".4f" if ex_p < 10 else ".2f"
                    send_telegram(
                        f"🫆 <b>CARLOS TERMINAL</b>\n"
                        f"🔔 تحديث صفقة <b>{sym}</b> ({direction})\n"
                        f"الحالة: <b>{st_lbl}</b> عند <code>{ex_p:{fmt}}</code> | العائد: <b>{pnl:+.2f}%</b>"
                    )
                    break

    if trades_changed:
        trades_df.to_csv(TRADES_FILE, index=False)
    if keys_changed:
        save_sent_keys(list(sent_keys))


if __name__ == "__main__":
    main()
