import base64
import io
import json
import math
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

# ==============================================================================
# CARLOS SWING 💰 — إعداد الصفحة والتصميم الداكن المتوافق مع الجوال
# ==============================================================================
st.set_page_config(
    page_title="CARLOS SWING 💰 | منصة السوينغ الذكية SMC + GEX",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="collapsed",
)

TRADES_FILE = "carlos_swing_trades.csv"
GITHUB_REPO_DEFAULT = "alialbreke11-droid/us-stock-scanner"

TRADE_COLUMNS = [
    "id",
    "symbol",
    "direction",
    "market_align",
    "open_time",
    "close_time",
    "ob_zone",
    "fvg_zone",
    "score_10",
    "size_label",
    "shares",
    "risk_usd",
    "entry",
    "stop_loss",
    "target_1",
    "target_2",
    "rr_ratio",
    "tp1_hit",
    "exit_price",
    "status",
    "pnl_pct",
    "notes",
]

st.markdown(
    """
    <style>
    .stApp { background-color: #0b1120 !important; color: #f1f5f9 !important; }
    .block-container { direction: rtl; text-align: right; padding-top: 1.3rem !important; }
    h1 { font-size: 1.5rem !important; color: #f8fafc !important; }
    h2, h3, p, span, label, small, div { color: #e2e8f0; }
    section[data-testid="stSidebar"] { background-color: #0f172a !important; direction: rtl; text-align: right; }
    div[data-testid="stMetric"] {
        background-color: #111a2e !important;
        border: 1px solid #1e293b !important;
        padding: 12px 16px;
        border-radius: 12px;
    }
    div[data-testid="stMetricValue"], div[data-testid="stMetricLabel"] { color: #ffffff !important; }
    button[kind="secondary"], button[data-testid="baseButton-secondary"] {
        background-color: #1e293b !important; color: #f8fafc !important; border: 1px solid #334155 !important;
    }
    [data-baseweb="tab"] { color: #cbd5e1 !important; font-weight: 600; }
    .swing-card {
        background: #111a2e;
        border: 1px solid #1e293b;
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    .pill-green { background:#059669; color:#fff !important; padding:3px 9px; border-radius:8px; font-weight:700; font-size:12px; display:inline-block; margin:1px; }
    .pill-red { background:#dc2626; color:#fff !important; padding:3px 9px; border-radius:8px; font-weight:700; font-size:12px; display:inline-block; margin:1px; }
    .pill-gold { background:#d97706; color:#fff !important; padding:3px 9px; border-radius:8px; font-weight:700; font-size:12px; display:inline-block; margin:1px; }
    .pill-purple { background:#6d28d9; color:#fff !important; padding:3px 9px; border-radius:8px; font-weight:700; font-size:12px; display:inline-block; margin:1px; }
    .pill-neutral { background:#475569; color:#e2e8f0 !important; padding:3px 9px; border-radius:8px; font-weight:700; font-size:12px; display:inline-block; margin:1px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("💰 CARLOS SWING — منصة صفقات السوينغ (SMC + VIX + GEX)")


# ==============================================================================
# Secrets (GitHub / Alpaca / Telegram)
# ==============================================================================
def _get_gh_config() -> tuple[str, str]:
    try:
        return str(st.secrets.get("GITHUB_TOKEN", "")).strip(), str(st.secrets.get("GITHUB_REPO", GITHUB_REPO_DEFAULT)).strip()
    except Exception:
        return "", GITHUB_REPO_DEFAULT


def _get_alpaca_config() -> tuple[str, str]:
    try:
        return str(st.secrets.get("ALPACA_API_KEY", "")).strip(), str(st.secrets.get("ALPACA_SECRET_KEY", "")).strip()
    except Exception:
        return "", ""


def _get_telegram_config() -> tuple[str, str]:
    try:
        return str(st.secrets.get("TELEGRAM_BOT_TOKEN", "")).strip(), str(st.secrets.get("TELEGRAM_CHAT_ID", "")).strip()
    except Exception:
        return "", ""


def send_telegram_detail(text: str) -> tuple[bool, str]:
    tok, cid = _get_telegram_config()
    if not tok or not cid:
        return False, "مفاتيح TELEGRAM_BOT_TOKEN أو TELEGRAM_CHAT_ID غير موجودة في Secrets."
    url = f"https://api.telegram.org/bot{tok}/sendMessage"
    payload = json.dumps({"chat_id": cid, "text": text, "parse_mode": "HTML"}).encode("utf-8")
    try:
        req = urllib.request.Request(url, data=payload, method="POST", headers={"Content-Type": "application/json", "User-Agent": "CARLOS-SWING"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            if resp.status == 200:
                return True, "تم إرسال الإشعار التجريبي بنجاح (HTTP 200)!"
            return False, f"HTTP {resp.status}"
    except Exception as e:
        return False, str(e)


def send_telegram_message(text: str) -> bool:
    ok, _ = send_telegram_detail(text)
    return ok


def _gh_read_csv(filename: str) -> tuple[pd.DataFrame | None, str | None]:
    token, repo = _get_gh_config()
    if not token:
        return None, None
    url = f"https://api.github.com/repos/{repo}/contents/{filename}"
    try:
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "User-Agent": "CARLOS-SWING"})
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
        req_get = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "User-Agent": "CARLOS-SWING"})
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
            url, data=json.dumps(payload).encode("utf-8"), method="PUT",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "Content-Type": "application/json", "User-Agent": "CARLOS-SWING"},
        )
        urllib.request.urlopen(req_put, timeout=8).close()
    except Exception:
        pass


# ==============================================================================
# سجل الصفقات وإدارة المخاطرة
# ==============================================================================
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
    str_cols = ("symbol", "direction", "market_align", "open_time", "close_time", "ob_zone", "fvg_zone", "size_label", "status", "notes")
    for col in str_cols:
        df[col] = df[col].fillna("").astype(str)
    num_cols = ("risk_usd", "entry", "stop_loss", "target_1", "target_2", "rr_ratio", "exit_price", "pnl_pct")
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    for col in ("score_10", "shares"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    df["tp1_hit"] = df["tp1_hit"].astype(str).str.lower().isin(["true", "1", "yes"])
    df["market_align"] = df["market_align"].replace("", "غير مصنف")
    return df[TRADE_COLUMNS]


def save_trades(df: pd.DataFrame) -> None:
    df.to_csv(TRADES_FILE, index=False)
    _gh_write_csv(df, TRADES_FILE)


def get_risk_state(df: pd.DataFrame, account_size: float) -> dict:
    open_df = df[df["status"].isin(["نشطة", "هدف 1 (SL على الدخول) 🎯"])]
    open_cnt = len(open_df)
    open_risk_pct = (float(open_df["risk_usd"].sum()) / max(account_size, 1.0)) * 100.0 if not open_df.empty else 0.0

    closed = df[~df["status"].isin(["نشطة", "بانتظار الدخول ⏳", "ملغاة ⚪", "هدف 1 (SL على الدخول) 🎯"])].copy()
    closed["close_dt"] = pd.to_datetime(closed["close_time"], errors="coerce")
    now = datetime.now()
    today_closed = closed[closed["close_dt"].dt.date == now.date()]
    week_closed = closed[closed["close_dt"] >= (now - timedelta(days=7))]

    daily_pnl_pct = float(today_closed["pnl_pct"].sum()) if not today_closed.empty else 0.0
    weekly_pnl_pct = float(week_closed["pnl_pct"].sum()) if not week_closed.empty else 0.0

    # حساب الخسائر المتتالية (تخفيض الحجم 50% بعد 3 خسائر حتى ربحين)
    consec_losses = 0
    reduce_after_streak = False
    if not closed.empty:
        ordered = closed.sort_values(by="id", ascending=True)
        streak_l = 0
        wins_since_reduce = 0
        for _, r in ordered.iterrows():
            if float(r["pnl_pct"]) < 0:
                streak_l += 1
                wins_since_reduce = 0
                if streak_l >= 3:
                    reduce_after_streak = True
            elif float(r["pnl_pct"]) > 0:
                streak_l = 0
                if reduce_after_streak:
                    wins_since_reduce += 1
                    if wins_since_reduce >= 2:
                        reduce_after_streak = False
        consec_losses = streak_l

    halted_reason = ""
    if open_cnt >= 3:
        halted_reason = "الحد الأقصى 3 صفقات مفتوحة"
    elif open_risk_pct >= 3.0:
        halted_reason = "مجموع المخاطرة المفتوحة وصل 3%"
    elif daily_pnl_pct <= -2.0:
        halted_reason = "إيقاف يومي (خسارة ≥ 2%)"
    elif weekly_pnl_pct <= -4.0:
        halted_reason = "إيقاف أسبوعي (خسارة ≥ 4%)"

    return {
        "open_cnt": open_cnt,
        "open_risk_pct": round(open_risk_pct, 2),
        "daily_pnl_pct": round(daily_pnl_pct, 2),
        "weekly_pnl_pct": round(weekly_pnl_pct, 2),
        "consec_losses": consec_losses,
        "reduce_after_streak": reduce_after_streak,
        "halted_reason": halted_reason,
    }


def add_trade(item: dict, market_align: str, init_status: str) -> None:
    df = load_trades()
    active_same = df[
        (df["symbol"] == item["symbol"])
        & (df["direction"] == item["direction"])
        & (df["status"].isin(["نشطة", "بانتظار الدخول ⏳", "هدف 1 (SL على الدخول) 🎯"]))
    ]
    if not active_same.empty:
        return
    same_ob = df[
        (df["symbol"] == item["symbol"])
        & (df["direction"] == item["direction"])
        & (df["ob_zone"].astype(str).str.strip() == str(item["ob_zone_str"]).strip())
    ]
    if not same_ob.empty:
        return
    sl_recent = df[
        (df["symbol"] == item["symbol"])
        & (df["direction"] == item["direction"])
        & (df["status"].astype(str).str.contains("وقف", na=False))
    ]
    if not sl_recent.empty:
        sl_dts = pd.to_datetime(sl_recent["close_time"], errors="coerce").dropna()
        if not sl_dts.empty and (datetime.now() - sl_dts.max()) < timedelta(hours=48):
            return
    new_row = {
        "id": int(time.time() * 1000),
        "symbol": item["symbol"],
        "direction": item["direction"],
        "market_align": market_align,
        "open_time": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "close_time": "",
        "ob_zone": item["ob_zone_str"],
        "fvg_zone": item["fvg_zone_str"],
        "score_10": int(item["score_10"]),
        "size_label": item["size_label"],
        "shares": int(item["shares"]),
        "risk_usd": float(item["risk_usd"]),
        "entry": float(item["entry"]),
        "stop_loss": float(item["stop_loss"]),
        "target_1": float(item["target_1"]),
        "target_2": float(item["target_2"]),
        "rr_ratio": float(item["rr_ratio"]),
        "tp1_hit": False,
        "exit_price": np.nan,
        "status": init_status,
        "pnl_pct": 0.0,
        "notes": "",
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    save_trades(df)


# ==============================================================================
# جلب البيانات (Alpaca اللحظي + yfinance)
# ==============================================================================
def _fetch_alpaca_bars(symbol: str, interval: str, days_back: int = 30, limit: int = 500) -> pd.DataFrame:
    key, sec = _get_alpaca_config()
    if not key or not sec:
        return pd.DataFrame()
    tf_map = {"1m": "1Min", "15m": "15Min", "30m": "30Min", "1h": "1Hour", "4h": "4Hour", "1d": "1Day"}
    a_tf = tf_map.get(interval)
    if not a_tf:
        return pd.DataFrame()
    start_iso = (datetime.utcnow() - timedelta(days=days_back)).strftime("%Y-%m-%dT%H:%M:%SZ")
    url = (
        f"https://data.alpaca.markets/v2/stocks/{symbol.upper().strip()}/bars"
        f"?timeframe={a_tf}&start={start_iso}&limit={limit}&feed=iex&adjustment=raw&sort=desc"
    )
    try:
        req = urllib.request.Request(url, headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec, "User-Agent": "CARLOS-SWING"})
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


@st.cache_data(ttl=60)
def fetch_ohlcv(symbol: str, interval: str, period: str = "60d") -> pd.DataFrame:
    s = symbol.upper().strip()
    is_idx = s.startswith("^") or s in ("SPX", "NDX")
    if not is_idx and interval in ("1m", "15m", "30m", "1h"):
        days_back = 5 if interval == "1m" else (25 if interval in ("15m", "30m") else 65)
        df_a = _fetch_alpaca_bars(s, interval, days_back=days_back, limit=500)
        if not df_a.empty:
            return df_a
    try:
        yf_int = "1h" if interval == "4h" else interval
        yf_per = "60d" if interval == "4h" else period
        yf_sym = "^GSPC" if s in ("SPX", "^SPX") else ("^NDX" if s in ("NDX", "^NDX") else s)
        df = yf.download(yf_sym, period=yf_per, interval=yf_int, progress=False, auto_adjust=False, threads=False, timeout=8)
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


@st.cache_data(ttl=120)
def fetch_top_us_gainers(limit: int = 5) -> list[str]:
    key, sec = _get_alpaca_config()
    if key and sec:
        try:
            url = "https://data.alpaca.markets/v1beta1/screener/stocks/movers?top=20"
            req = urllib.request.Request(url, headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec, "User-Agent": "CARLOS-SWING"})
            with urllib.request.urlopen(req, timeout=6) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            picks = []
            for m in data.get("gainers", []):
                sym = str(m.get("symbol", "")).upper().strip()
                price = float(m.get("price", 0) or 0)
                if sym and sym.isalpha() and len(sym) <= 5 and price >= 5.0:
                    picks.append(sym)
                if len(picks) >= limit:
                    return picks
        except Exception:
            pass
    try:
        url = "https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved?scrIds=day_gainers&count=20"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        picks = []
        for q in data["finance"]["result"][0]["quotes"]:
            sym = str(q.get("symbol", "")).upper().strip()
            price = float(q.get("regularMarketPrice", 0) or 0)
            if sym and sym.isalpha() and len(sym) <= 5 and price >= 5.0:
                picks.append(sym)
            if len(picks) >= limit:
                return picks
    except Exception:
        pass
    return []


@st.cache_data(ttl=3600)
def has_earnings_within_24h(symbol: str) -> tuple[bool, str]:
    s_chk = symbol.upper().strip()
    if s_chk.startswith("^") or s_chk in ("SPX", "NDX", "SPY", "QQQ", "IWM", "SMH"):
        return False, ""
    try:
        cal = yf.Ticker(s_chk).calendar
        if not cal:
            return False, ""
        ed = None
        if isinstance(cal, dict) and "Earnings Date" in cal and cal["Earnings Date"]:
            ed = cal["Earnings Date"][0]
        elif isinstance(cal, pd.DataFrame) and not cal.empty:
            ed = cal.iloc[0, 0]
        if ed is None:
            return False, ""
        ed_dt = pd.to_datetime(ed).tz_localize(None)
        diff_h = (ed_dt - datetime.utcnow()).total_seconds() / 3600.0
        if -6.0 <= diff_h <= 24.0:
            return True, ed_dt.strftime("%Y-%m-%d")
    except Exception:
        pass
    return False, ""


# ==============================================================================
# GEX (Gamma Flip + Call Wall + Put Wall) لكل من SPY و QQQ والسهم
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


@st.cache_data(ttl=180)
def compute_symbol_gex(symbol: str, spot: float) -> dict:
    res = {
        "available": False, "net_gex_m": 0.0, "call_wall": None,
        "put_wall": None, "gamma_flip": None, "label": "غير متاح",
    }
    if spot <= 0:
        return res
    try:
        tk = yf.Ticker(symbol)
        exps = tk.options
        if not exps:
            return res
        now_dt = datetime.utcnow()
        net_gex = 0.0
        call_gex: dict[float, float] = {}
        put_gex: dict[float, float] = {}
        net_by_strike: dict[float, float] = {}
        has_data = False

        for exp_str in exps[:3]:
            try:
                exp_dt = datetime.strptime(exp_str, "%Y-%m-%d") + timedelta(hours=21)
                t_years = max((exp_dt - now_dt).total_seconds() / (365.0 * 86400.0), 1.0 / 365.0)
                chain = tk.option_chain(exp_str)
                for is_call, df_opt in ((True, chain.calls), (False, chain.puts)):
                    if df_opt is None or df_opt.empty:
                        continue
                    sub = df_opt[(df_opt["strike"] >= spot * 0.88) & (df_opt["strike"] <= spot * 1.12)]
                    for _, r in sub.iterrows():
                        oi = float(r.get("openInterest") or 0)
                        iv = float(r.get("impliedVolatility") or 0)
                        k = float(r.get("strike") or 0)
                        if oi <= 0 or iv <= 0.01 or k <= 0:
                            continue
                        g = _bs_gamma(spot, k, t_years, iv)
                        g_dollar = g * oi * 100.0 * (spot ** 2) * 0.01
                        has_data = True
                        if is_call:
                            net_gex += g_dollar
                            call_gex[k] = call_gex.get(k, 0.0) + g_dollar
                            net_by_strike[k] = net_by_strike.get(k, 0.0) + g_dollar
                        else:
                            net_gex -= g_dollar
                            put_gex[k] = put_gex.get(k, 0.0) + g_dollar
                            net_by_strike[k] = net_by_strike.get(k, 0.0) - g_dollar
            except Exception:
                continue

        if not has_data:
            return res

        # Gamma Flip: أول تقاطع للصافي التراكمي حول الصفر
        gamma_flip = None
        strikes_sorted = sorted(net_by_strike.keys())
        cum = 0.0
        prev_cum = None
        prev_k = None
        for k in strikes_sorted:
            cum += net_by_strike[k]
            if prev_cum is not None and ((prev_cum < 0 <= cum) or (prev_cum > 0 >= cum)):
                gamma_flip = round((prev_k + k) / 2.0, 2)
                break
            prev_cum, prev_k = cum, k

        net_m = round(net_gex / 1_000_000.0, 2)
        res["available"] = True
        res["net_gex_m"] = net_m
        res["call_wall"] = round(max(call_gex, key=call_gex.get), 2) if call_gex else None
        res["put_wall"] = round(max(put_gex, key=put_gex.get), 2) if put_gex else None
        res["gamma_flip"] = gamma_flip
        res["label"] = f"موجبة (+${abs(net_m):.1f}M)" if net_m >= 0 else f"سالبة (-${abs(net_m):.1f}M)"
        return res
    except Exception:
        return res


# ==============================================================================
# محرك تعريفات SMC (Swing 5/5 + BOS + CHoCH + OB + FVG + Premium/Discount)
# ==============================================================================
def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    hi, lo, cl = df["High"], df["Low"], df["Close"]
    tr = pd.concat([(hi - lo), (hi - cl.shift(1)).abs(), (lo - cl.shift(1)).abs()], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=1).mean()


def find_swings(df: pd.DataFrame, lr: int = 5) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    highs = df["High"].values
    lows = df["Low"].values
    n = len(df)
    sw_h, sw_l = [], []
    for i in range(lr, n - lr):
        if highs[i] == np.max(highs[i - lr : i + lr + 1]):
            sw_h.append((i, float(highs[i])))
        if lows[i] == np.min(lows[i - lr : i + lr + 1]):
            sw_l.append((i, float(lows[i])))
    return sw_h, sw_l


def detect_structure_and_zones(df: pd.DataFrame, lr: int = 5) -> dict:
    if df is None or len(df) < max(20, lr * 2 + 5):
        return {"trend": "محايد", "sw_h": [], "sw_l": [], "events": [], "bull_obs": [], "bear_obs": [], "bull_fvgs": [], "bear_fvgs": [], "prem_disc": None}

    sw_h, sw_l = find_swings(df, lr=lr)
    atr = compute_atr(df, 14)
    opens = df["Open"].values
    highs = df["High"].values
    lows = df["Low"].values
    closes = df["Close"].values
    n = len(df)

    # تحديد الهيكل HH/HL أو LH/LL
    hh_hl = len(sw_h) >= 2 and len(sw_l) >= 2 and sw_h[-1][1] > sw_h[-2][1] and sw_l[-1][1] > sw_l[-2][1]
    lh_ll = len(sw_h) >= 2 and len(sw_l) >= 2 and sw_h[-1][1] < sw_h[-2][1] and sw_l[-1][1] < sw_l[-2][1]
    trend = "صاعد" if hh_hl else ("هابط" if lh_ll else "محايد")

    # BOS / CHoCH عبر إغلاق الجسم فقط
    events = []
    bull_obs, bear_obs = [], []
    last_h_idx, last_h_val = (sw_h[-1] if sw_h else (0, float(highs[0])))
    last_l_idx, last_l_val = (sw_l[-1] if sw_l else (0, float(lows[0])))

    # مسح أحداث BOS و CHoCH الحديثة وتكوين OB
    for j in range(1, len(sw_h)):
        sh_i, sh_v = sw_h[j]
        for k in range(sh_i + 1, min(n, sh_i + 25)):
            if closes[k] > sh_v:
                ev_type = "CHoCH صاعد" if (j >= 2 and sw_h[j][1] < sw_h[j - 1][1]) else "BOS صاعد"
                events.append({"idx": k, "time": df.index[k], "type": ev_type, "level": sh_v, "dir": "شراء"})
                # OB شراء: آخر شمعة هابطة قبل الكسر الصاعد
                for b in range(k - 1, max(0, sh_i - 5) - 1, -1):
                    if closes[b] < opens[b]:
                        ob_low = float(lows[b])
                        ob_high = float(max(opens[b], closes[b]))
                        bull_obs.append({"idx": b, "low": ob_low, "high": ob_high, "ev_idx": k, "ev_type": ev_type})
                        break
                break

    for j in range(1, len(sw_l)):
        sl_i, sl_v = sw_l[j]
        for k in range(sl_i + 1, min(n, sl_i + 25)):
            if closes[k] < sl_v:
                ev_type = "CHoCH هابط" if (j >= 2 and sw_l[j][1] > sw_l[j - 1][1]) else "BOS هابط"
                events.append({"idx": k, "time": df.index[k], "type": ev_type, "level": sl_v, "dir": "بيع"})
                # OB بيع: آخر شمعة صاعدة قبل الكسر الهابط
                for b in range(k - 1, max(0, sl_i - 5) - 1, -1):
                    if closes[b] > opens[b]:
                        ob_low = float(min(opens[b], closes[b]))
                        ob_high = float(highs[b])
                        bear_obs.append({"idx": b, "low": ob_low, "high": ob_high, "ev_idx": k, "ev_type": ev_type})
                        break
                break

    # FVG بحجم >= 0.3 ATR
    bull_fvgs, bear_fvgs = [], []
    for i in range(2, n):
        atr_val = float(atr.iloc[i])
        if highs[i - 2] < lows[i] and (lows[i] - highs[i - 2]) >= 0.3 * atr_val:
            bull_fvgs.append({"idx": i, "low": float(highs[i - 2]), "high": float(lows[i])})
        if lows[i - 2] > highs[i] and (lows[i - 2] - highs[i]) >= 0.3 * atr_val:
            bear_fvgs.append({"idx": i, "low": float(highs[i]), "high": float(lows[i - 2])})

    # Premium / Discount من آخر Swing Low و Swing High
    prem_disc = None
    if sw_h and sw_l:
        s_hi = float(sw_h[-1][1])
        s_lo = float(sw_l[-1][1])
        if s_hi > s_lo:
            mid = (s_hi + s_lo) / 2.0
            cur = float(closes[-1])
            prem_disc = {
                "low": s_lo, "high": s_hi, "mid": mid,
                "zone": "Discount 🟢" if cur <= mid else "Premium 🔴",
                "pos_pct": round(((cur - s_lo) / (s_hi - s_lo)) * 100.0, 1),
            }

    recent_bull_choch = any(e["type"] == "CHoCH صاعد" and e["idx"] >= n - 12 for e in events)
    recent_bear_choch = any(e["type"] == "CHoCH هابط" and e["idx"] >= n - 12 for e in events)
    if trend == "محايد" and recent_bull_choch:
        trend = "صاعد"
    elif trend == "محايد" and recent_bear_choch:
        trend = "هابط"

    return {
        "trend": trend,
        "sw_h": sw_h,
        "sw_l": sw_l,
        "events": events,
        "bull_obs": bull_obs,
        "bear_obs": bear_obs,
        "bull_fvgs": bull_fvgs,
        "bear_fvgs": bear_fvgs,
        "prem_disc": prem_disc,
        "atr_last": float(atr.iloc[-1]),
    }


# ==============================================================================
# فلتر السوق الكلي (SPY + QQQ + VIX + GEX)
# ==============================================================================
@st.cache_data(ttl=120)
def compute_swing_macro_regime() -> dict:
    def _idx_daily(sym: str) -> dict:
        df = fetch_ohlcv(sym, "1d", period="2y")
        if df.empty or len(df) < 50:
            return {"symbol": sym, "price": 0.0, "trend": "محايد", "gex": compute_symbol_gex(sym, 0.0)}
        c = df["Close"]
        cur = float(c.iloc[-1])
        ema50 = float(c.ewm(span=50, adjust=False).mean().iloc[-1])
        ema200 = float(c.ewm(span=min(200, len(c)), adjust=False).mean().iloc[-1])
        smc = detect_structure_and_zones(df.tail(120), lr=5)
        if cur > ema50 and ema50 > ema200 and smc["trend"] == "صاعد":
            tr = "صاعد"
        elif cur < ema50 and ema50 < ema200 and smc["trend"] == "هابط":
            tr = "هابط"
        else:
            tr = "محايد"
        return {"symbol": sym, "price": round(cur, 2), "ema50": round(ema50, 2), "ema200": round(ema200, 2), "trend": tr, "gex": compute_symbol_gex(sym, cur)}

    with ThreadPoolExecutor(max_workers=3) as ex:
        f_spy = ex.submit(_idx_daily, "SPY")
        f_qqq = ex.submit(_idx_daily, "QQQ")
        f_vix = ex.submit(fetch_ohlcv, "^VIX", "1d", "15d")
        spy = f_spy.result()
        qqq = f_qqq.result()
        df_vix = f_vix.result()

    vix_p = float(df_vix["Close"].iloc[-1]) if not df_vix.empty else 0.0
    vix_prev = float(df_vix["Close"].iloc[-2]) if len(df_vix) >= 2 else vix_p
    vix_chg_pct = ((vix_p - vix_prev) / max(vix_prev, 1e-9)) * 100.0 if vix_prev > 0 else 0.0

    # قواعد VIX (قسم 4)
    if vix_p <= 0:
        vix_mult, vix_aplus_only, vix_halt, vix_lbl = 1.0, False, False, "غير متاح"
    elif vix_p > 30.0 or vix_chg_pct > 15.0:
        vix_mult, vix_aplus_only, vix_halt, vix_lbl = 0.0, True, True, f"{vix_p:.2f} ({vix_chg_pct:+.1f}%) — إيقاف 🛑"
    elif vix_p >= 25.0:
        vix_mult, vix_aplus_only, vix_halt, vix_lbl = 0.50, True, False, f"{vix_p:.2f} — نصف حجم + A+ فقط 🟠"
    elif vix_p >= 18.0:
        vix_mult, vix_aplus_only, vix_halt, vix_lbl = 0.75, False, False, f"{vix_p:.2f} — تخفيض 25% 🟡"
    else:
        vix_mult, vix_aplus_only, vix_halt, vix_lbl = 1.0, False, False, f"{vix_p:.2f} — عادي 100% 🟢"

    # قواعد SPY & QQQ (قسم 3)
    s_t, q_t = spy["trend"], qqq["trend"]
    allow_buy = (s_t == "صاعد" and q_t == "صاعد") or ((s_t == "صاعد" and q_t == "محايد") or (q_t == "صاعد" and s_t == "محايد"))
    buy_idx_mult = 1.0 if (s_t == "صاعد" and q_t == "صاعد") else (0.75 if allow_buy else 0.0)
    allow_sell = (s_t == "هابط" and q_t == "هابط") or ((s_t == "هابط" and q_t == "محايد") or (q_t == "هابط" and s_t == "محايد"))
    sell_idx_mult = 1.0 if (s_t == "هابط" and q_t == "هابط") else (0.75 if allow_sell else 0.0)

    return {
        "spy": spy,
        "qqq": qqq,
        "vix_val": round(vix_p, 2),
        "vix_chg_pct": round(vix_chg_pct, 2),
        "vix_mult": vix_mult,
        "vix_aplus_only": vix_aplus_only,
        "vix_halt": vix_halt,
        "vix_lbl": vix_lbl,
        "allow_buy": allow_buy and not vix_halt,
        "allow_sell": allow_sell and not vix_halt,
        "buy_idx_mult": buy_idx_mult,
        "sell_idx_mult": sell_idx_mult,
    }


def classify_market_alignment(direction: str, macro: dict | None) -> str:
    if not macro:
        return "محايد 🟡"
    if direction == "شراء":
        if macro["spy"]["trend"] == "صاعد" and macro["qqq"]["trend"] == "صاعد":
            return "مع الاتجاه 🟢"
        if macro["spy"]["trend"] == "هابط" or macro["qqq"]["trend"] == "هابط":
            return "عكس الاتجاه 🔴"
        return "محايد 🟡"
    else:
        if macro["spy"]["trend"] == "هابط" and macro["qqq"]["trend"] == "هابط":
            return "مع الاتجاه 🟢"
        if macro["spy"]["trend"] == "صاعد" or macro["qqq"]["trend"] == "صاعد":
            return "عكس الاتجاه 🔴"
        return "محايد 🟡"


# ==============================================================================
# تحليل سهم واحد وفق قواعد CARLOS SWING + تعديلات الإلغاء والـ Sweep
# ==============================================================================
def analyze_carlos_swing(
    symbol: str,
    confirm_tf: str,
    macro: dict,
    account_size: float,
    risk_pct: float,
    reduce_after_streak: bool,
    sl_atr_mult: float,
    has_macro_event_24h: bool,
    max_sl_pct: float = 2.5,
) -> tuple[list[dict], list[dict]]:
    try:
        df_wk = fetch_ohlcv(symbol, "1wk", period="3y")
        df_1d = fetch_ohlcv(symbol, "1d", period="3y")
        df_4h = fetch_ohlcv(symbol, "4h", period="60d")
        df_en = fetch_ohlcv(symbol, confirm_tf, period="20d")

        if len(df_1d) < 30 or len(df_4h) < 30 or len(df_en) < 25:
            return [], []

        smc_wk = detect_structure_and_zones(df_wk, lr=3) if len(df_wk) >= 15 else {"trend": "محايد"}
        smc_1d = detect_structure_and_zones(df_1d.tail(160), lr=5)
        smc_4h = detect_structure_and_zones(df_4h, lr=5)
        smc_en = detect_structure_and_zones(df_en.tail(80), lr=3)

        cur_price = float(df_en["Close"].iloc[-1])
        atr_4h = max(smc_4h["atr_last"], cur_price * 0.005)
        gex_stock = compute_symbol_gex(symbol, cur_price)
        earn_24h, earn_date = has_earnings_within_24h(symbol)
        event_blocked = earn_24h or has_macro_event_24h

        results, radar = [], []
        for direction in ("شراء", "بيع"):
            # 1. السياق اليومي
            if direction == "شراء" and smc_1d["trend"] != "صاعد":
                continue
            if direction == "بيع" and smc_1d["trend"] != "هابط":
                continue

            # 2. فلتر SPY/QQQ و VIX
            idx_allowed = macro["allow_buy"] if direction == "شراء" else macro["allow_sell"]
            idx_mult = macro["buy_idx_mult"] if direction == "شراء" else macro["sell_idx_mult"]

            # 3. منطقة Discount / Premium على 4h + رادار OB غير المكسور
            obs = smc_4h["bull_obs"] if direction == "شراء" else smc_4h["bear_obs"]
            fvgs = smc_4h["bull_fvgs"] if direction == "شراء" else smc_4h["bear_fvgs"]
            unbroken_ob = None
            for ob in reversed(obs):
                post = df_4h.iloc[ob["ev_idx"] + 1 :]
                broken = (not post.empty and (post["Close"] < ob["low"]).any()) if direction == "شراء" else (not post.empty and (post["Close"] > ob["high"]).any())
                if not broken:
                    unbroken_ob = ob
                    break

            pd_4h = smc_4h["prem_disc"]
            if pd_4h is None or unbroken_ob is None:
                continue

            in_pd = (cur_price <= pd_4h["mid"] * 1.01) if direction == "شراء" else (cur_price >= pd_4h["mid"] * 0.99)
            near_zone = (unbroken_ob["low"] <= cur_price <= unbroken_ob["high"] * 1.03) if direction == "شراء" else (unbroken_ob["low"] * 0.97 <= cur_price <= unbroken_ob["high"])
            if not (in_pd and near_zone):
                mid_ob = round((unbroken_ob["low"] + unbroken_ob["high"]) / 2.0, 2)
                dist_ob = abs(cur_price - mid_ob) / max(cur_price, 1e-9) * 100.0
                if idx_mult > 0 and dist_ob <= 8.0:
                    radar.append({
                        "السهم": symbol,
                        "الاتجاه": direction,
                        "السعر": round(cur_price, 2),
                        "منطقة OB (4h)": f"{unbroken_ob['low']:.2f} - {unbroken_ob['high']:.2f}",
                        "المسافة للـ OB": f"{dist_ob:.2f}%",
                        "السبب": "بانتظار التراجع لـ Discount/Premium" if not in_pd else "بانتظار الاقتراب من OB",
                    })
                continue
            valid_ob = unbroken_ob

            ob_lo, ob_hi = valid_ob["low"], valid_ob["high"]
            # تداخل OB + FVG
            overlap_fvg = None
            for f in reversed(fvgs):
                if max(ob_lo, f["low"]) <= min(ob_hi, f["high"]) or (
                    direction == "شراء" and abs(f["low"] - ob_hi) <= 0.5 * atr_4h
                ) or (
                    direction == "بيع" and abs(ob_lo - f["high"]) <= 0.5 * atr_4h
                ):
                    overlap_fvg = f
                    break

            # 5. Sweep لسيولة صغيرة داخل المنطقة أو فوقها (دون كسر قاع/قمة OB!)
            sweep_ok = False
            post_ob = df_4h.iloc[valid_ob["ev_idx"] :]
            if len(post_ob) >= 3:
                if direction == "شراء":
                    minor_lo = float(post_ob["Low"].iloc[:-1].min())
                    if ob_lo <= float(post_ob["Low"].iloc[-1]) <= ob_hi and float(post_ob["Low"].iloc[-1]) < minor_lo and float(post_ob["Close"].iloc[-1]) > minor_lo:
                        sweep_ok = True
                else:
                    minor_hi = float(post_ob["High"].iloc[:-1].max())
                    if ob_lo <= float(post_ob["High"].iloc[-1]) <= ob_hi and float(post_ob["High"].iloc[-1]) > minor_hi and float(post_ob["Close"].iloc[-1]) < minor_hi:
                        sweep_ok = True

            # 6. تأكيد CHoCH أو BOS على فريم الدخول (15m–1h)
            en_confirm = any(
                e["dir"] == direction and e["idx"] >= len(df_en.tail(80)) - 15
                for e in smc_en["events"]
            )
            in_ob_now = ob_lo <= cur_price <= ob_hi

            # 7. الدخول والستوب (خلف الـ OB بهامش 0.1–0.25 ATR، بحد أقصى 2.5%)
            entry = round(cur_price if (in_ob_now and en_confirm) else (ob_lo + ob_hi) / 2.0, 2)
            eff_atr_mult = max(sl_atr_mult, 0.25) if (gex_stock["available"] and gex_stock["net_gex_m"] < 0) else sl_atr_mult
            if direction == "شراء":
                sl = round(ob_lo - eff_atr_mult * atr_4h, 2)
                risk_dist = entry - sl
            else:
                sl = round(ob_hi + eff_atr_mult * atr_4h, 2)
                risk_dist = sl - entry

            sl_pct = (risk_dist / max(entry, 1e-9)) * 100.0
            if risk_dist <= 0 or sl_pct > max_sl_pct:
                if idx_mult > 0 and risk_dist > 0:
                    radar.append({
                        "السهم": symbol,
                        "الاتجاه": direction,
                        "السعر": round(cur_price, 2),
                        "منطقة OB (4h)": f"{ob_lo:.2f} - {ob_hi:.2f}",
                        "المسافة للـ OB": f"{abs(cur_price - entry)/max(cur_price,1e-9)*100:.2f}%",
                        "السبب": f"الستوب ({sl_pct:.2f}%) > الحد ({max_sl_pct:.1f}%)",
                    })
                continue

            # 8. الأهداف (TP1 = أقرب قمة/قاع 4h، TP2 = قمة/قاع اليومي أو Call/Put Wall)
            if direction == "شراء":
                cands_4h = [v for _, v in smc_4h["sw_h"] if v > entry * 1.01]
                tp1 = round(min(cands_4h) if cands_4h else entry + 2.0 * risk_dist, 2)
                cands_1d = [v for _, v in smc_1d["sw_h"] if v > tp1]
                daily_tgt = min(cands_1d) if cands_1d else entry * 1.045
                if gex_stock["available"] and gex_stock["call_wall"] and gex_stock["call_wall"] > entry:
                    tp2 = round(min(daily_tgt, gex_stock["call_wall"]), 2)
                    # قاعدة المنع: Call Wall أقرب من 1.5%
                    if ((gex_stock["call_wall"] - entry) / entry) * 100.0 < 1.5:
                        continue
                else:
                    tp2 = round(daily_tgt, 2)
                tp2_pct = ((tp2 - entry) / entry) * 100.0
            else:
                cands_4h = [v for _, v in smc_4h["sw_l"] if v < entry * 0.99]
                tp1 = round(max(cands_4h) if cands_4h else entry - 2.0 * risk_dist, 2)
                cands_1d = [v for _, v in smc_1d["sw_l"] if v < tp1]
                daily_tgt = max(cands_1d) if cands_1d else entry * 0.955
                if gex_stock["available"] and gex_stock["put_wall"] and gex_stock["put_wall"] < entry:
                    tp2 = round(max(daily_tgt, gex_stock["put_wall"]), 2)
                    if ((entry - gex_stock["put_wall"]) / entry) * 100.0 < 1.5:
                        continue
                else:
                    tp2 = round(daily_tgt, 2)
                tp2_pct = ((entry - tp2) / entry) * 100.0

            rr_ratio = round((abs(tp2 - entry)) / risk_dist, 2)
            if rr_ratio < 2.0 or tp2_pct < 3.0:
                continue

            # 9. نظام النقاط (من 10)
            pts_htf = 2 if (smc_wk["trend"] == smc_1d["trend"]) else 1
            pts_idx = 2 if idx_mult == 1.0 else (1 if idx_allowed else 0)
            pts_vix = 1 if (not macro["vix_halt"] and macro["vix_val"] < 25) else 0
            pts_swp = 1 if sweep_ok else 0
            pts_ovl = 1 if overlap_fvg is not None else 0
            gex_ok = (not gex_stock["available"]) or (gex_stock["net_gex_m"] >= 0) or (idx_mult == 1.0)
            pts_gex = 2 if (gex_stock["available"] and gex_stock["net_gex_m"] >= 0) else (1 if gex_ok else 0)
            pts_en = 1 if en_confirm else 0
            score_10 = pts_htf + pts_idx + pts_vix + pts_swp + pts_ovl + pts_gex + pts_en

            if macro["vix_aplus_only"] and score_10 < 8:
                continue
            if gex_stock["available"] and gex_stock["net_gex_m"] < 0 and idx_mult < 1.0:
                continue  # لا دخول معاكس للاتجاه عند جاما سالبة

            if score_10 >= 8:
                size_mult_score, size_lbl = 1.0, "حجم كامل (8–10)"
            elif score_10 >= 6:
                size_mult_score, size_lbl = 0.5, "نصف حجم (6–7)"
            else:
                size_mult_score, size_lbl = 0.0, "مرفوض (<6)"

            total_mult = size_mult_score * idx_mult * macro["vix_mult"] * (0.70 if (gex_stock["available"] and gex_stock["net_gex_m"] < 0) else 1.0) * (0.50 if reduce_after_streak else 1.0)
            if event_blocked or not idx_allowed:
                total_mult = 0.0

            risk_usd = round(account_size * (risk_pct / 100.0) * total_mult, 2)
            shares = int(math.floor(risk_usd / risk_dist)) if risk_usd > 0 else 0

            results.append({
                "symbol": symbol,
                "direction": direction,
                "price": round(cur_price, 2),
                "score_10": score_10,
                "size_label": size_lbl,
                "shares": shares,
                "risk_usd": risk_usd,
                "entry": entry,
                "stop_loss": sl,
                "sl_pct": round(sl_pct, 2),
                "target_1": tp1,
                "target_2": tp2,
                "tp2_pct": round(tp2_pct, 2),
                "rr_ratio": rr_ratio,
                "ob_zone": (round(ob_lo, 2), round(ob_hi, 2)),
                "ob_zone_str": f"{ob_lo:.2f} - {ob_hi:.2f}",
                "fvg_zone_str": f"{overlap_fvg['low']:.2f} - {overlap_fvg['high']:.2f}" if overlap_fvg else "-",
                "in_ob_now": in_ob_now,
                "en_confirm": en_confirm,
                "sweep_ok": sweep_ok,
                "gex": gex_stock,
                "earn_24h": earn_24h,
                "earn_date": earn_date,
                "event_blocked": event_blocked,
                "idx_allowed": idx_allowed,
                "block_reason": (
                    f"أرباح قريبة ({earn_date})" if earn_24h else (
                    "حظر FOMC/CPI مفعّل" if has_macro_event_24h else (
                    "إيقاف VIX اليومي (تقلّب حاد)" if macro["vix_halt"] else (
                    "اتجاه SPY/QQQ يمنع" if not idx_allowed else (
                    "التقييم أقل من 6/10" if score_10 < 6 else (
                    "الستوب أكبر من المخاطرة" if shares <= 0 else "")))))
                ),
                "eligible": (score_10 >= 6 and total_mult > 0 and shares > 0),
                "pts_detail": f"أسبوعي/يومي:{pts_htf} | SPY/QQQ:{pts_idx} | VIX:{pts_vix} | Sweep:{pts_swp} | OB+FVG:{pts_ovl} | GEX:{pts_gex} | تأكيد:{pts_en}",
            })
        return results, radar
    except Exception:
        return [], []


# ==============================================================================
# تتبع الصفقات الحي (كسر OB قبل الدخول -> ملغاة ⚪ | TP1 -> 50% + BE | TP2/SL)
# ==============================================================================
def update_swing_trades(account_size: float) -> pd.DataFrame:
    df = load_trades()
    if df.empty:
        return df
    active_mask = df["status"].isin(["نشطة", "بانتظار الدخول ⏳", "هدف 1 (SL على الدخول) 🎯"])
    if not active_mask.any():
        return df

    changed = False
    for idx in df[active_mask].index.tolist():
        sym = str(df.at[idx, "symbol"])
        direction = str(df.at[idx, "direction"])
        entry = float(df.at[idx, "entry"])
        sl = float(df.at[idx, "stop_loss"])
        tp1 = float(df.at[idx, "target_1"])
        tp2 = float(df.at[idx, "target_2"])
        open_str = str(df.at[idx, "open_time"])
        try:
            ob_parts = [float(x.strip()) for x in str(df.at[idx, "ob_zone"]).split("-")]
            ob_lo, ob_hi = ob_parts[0], ob_parts[1]
        except Exception:
            ob_lo, ob_hi = entry * 0.98, entry * 1.02

        bars = fetch_ohlcv(sym, "1h", period="10d")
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

        curr_st = str(df.at[idx, "status"])
        tp1_done = bool(df.at[idx, "tp1_hit"])
        for _, row in bars.iterrows():
            hi, lo, cl = float(row["High"]), float(row["Low"]), float(row["Close"])
            if curr_st == "بانتظار الدخول ⏳":
                # قاعدة الإلغاء الجديدة: كسر OB بإغلاق خلفه قبل الدخول
                if (direction == "شراء" and cl < ob_lo) or (direction == "بيع" and cl > ob_hi):
                    df.at[idx, "status"] = "ملغاة (كسر OB) ⚪"
                    df.at[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                    df.at[idx, "pnl_pct"] = 0.0
                    changed = True
                    break
                if (direction == "شراء" and lo <= entry) or (direction == "بيع" and hi >= entry):
                    curr_st = "نشطة"
                    df.at[idx, "status"] = "نشطة"
                    changed = True

            if curr_st in ("نشطة", "هدف 1 (SL على الدخول) 🎯"):
                eff_sl = entry if tp1_done else sl
                if direction == "شراء":
                    if lo <= eff_sl:
                        pnl_2nd = ((eff_sl - entry) / entry) * 100.0
                        pnl_tot = (0.5 * ((tp1 - entry) / entry) * 100.0 + 0.5 * pnl_2nd) if tp1_done else pnl_2nd
                        df.at[idx, "status"] = "إغلاق على الدخول (BE) 🟡" if tp1_done else "وقف خسارة ❌"
                        df.at[idx, "exit_price"] = eff_sl
                        df.at[idx, "pnl_pct"] = round(pnl_tot, 2)
                        df.at[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                        changed = True
                        break
                    if not tp1_done and hi >= tp1:
                        tp1_done = True
                        curr_st = "هدف 1 (SL على الدخول) 🎯"
                        df.at[idx, "tp1_hit"] = True
                        df.at[idx, "status"] = curr_st
                        df.at[idx, "pnl_pct"] = round(0.5 * ((tp1 - entry) / entry) * 100.0, 2)
                        changed = True
                    if hi >= tp2:
                        pnl_tot = 0.5 * ((tp1 - entry) / entry) * 100.0 + 0.5 * ((tp2 - entry) / entry) * 100.0
                        df.at[idx, "status"] = "هدف 2 ✅"
                        df.at[idx, "exit_price"] = tp2
                        df.at[idx, "pnl_pct"] = round(pnl_tot, 2)
                        df.at[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                        changed = True
                        break
                else:
                    if hi >= eff_sl:
                        pnl_2nd = ((entry - eff_sl) / entry) * 100.0
                        pnl_tot = (0.5 * ((entry - tp1) / entry) * 100.0 + 0.5 * pnl_2nd) if tp1_done else pnl_2nd
                        df.at[idx, "status"] = "إغلاق على الدخول (BE) 🟡" if tp1_done else "وقف خسارة ❌"
                        df.at[idx, "exit_price"] = eff_sl
                        df.at[idx, "pnl_pct"] = round(pnl_tot, 2)
                        df.at[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                        changed = True
                        break
                    if not tp1_done and lo <= tp1:
                        tp1_done = True
                        curr_st = "هدف 1 (SL على الدخول) 🎯"
                        df.at[idx, "tp1_hit"] = True
                        df.at[idx, "status"] = curr_st
                        df.at[idx, "pnl_pct"] = round(0.5 * ((entry - tp1) / entry) * 100.0, 2)
                        changed = True
                    if lo <= tp2:
                        pnl_tot = 0.5 * ((entry - tp1) / entry) * 100.0 + 0.5 * ((entry - tp2) / entry) * 100.0
                        df.at[idx, "status"] = "هدف 2 ✅"
                        df.at[idx, "exit_price"] = tp2
                        df.at[idx, "pnl_pct"] = round(pnl_tot, 2)
                        df.at[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                        changed = True
                        break
    if changed:
        save_trades(df)
    return df


# ==============================================================================
# الاختبار التاريخي (Backtest 3+ سنوات)
# ==============================================================================
def run_3y_backtest(symbols_bt: list[str], sl_atr_mult: float) -> tuple[dict, pd.DataFrame]:
    spy_1d = fetch_ohlcv("SPY", "1d", period="4y")
    vix_1d = fetch_ohlcv("^VIX", "1d", period="4y")
    if spy_1d.empty:
        return {}, pd.DataFrame()
    spy_ema50 = spy_1d["Close"].ewm(span=50, adjust=False).mean()
    spy_ema200 = spy_1d["Close"].ewm(span=200, adjust=False).mean()

    bt_trades = []
    for sym in symbols_bt:
        df = fetch_ohlcv(sym, "1d", period="4y")
        if len(df) < 220:
            continue
        atr = compute_atr(df, 14)
        sw_h, sw_l = find_swings(df, lr=5)
        sw_h_dict = dict(sw_h)
        sw_l_dict = dict(sw_l)
        closes = df["Close"].values
        opens = df["Open"].values
        highs = df["High"].values
        lows = df["Low"].values

        last_trade_idx = -10
        for i in range(60, len(df) - 15):
            if i - last_trade_idx < 5:
                continue
            dt = df.index[i]
            # فلتر SPY + VIX التاريخي
            if dt in spy_1d.index:
                s_c = float(spy_1d.loc[dt, "Close"])
                s_50 = float(spy_ema50.loc[dt])
                s_200 = float(spy_ema200.loc[dt])
                spy_bull = s_c > s_50 > s_200
                spy_bear = s_c < s_50 < s_200
            else:
                spy_bull = spy_bear = False
            vix_ok = True
            if dt in vix_1d.index and float(vix_1d.loc[dt, "Close"]) > 30.0:
                vix_ok = False
            if not vix_ok:
                continue

            # آخر قمة وقاع للـ Discount/Premium
            prev_hs = [v for k, v in sw_h_dict.items() if k < i - 5]
            prev_ls = [v for k, v in sw_l_dict.items() if k < i - 5]
            if not prev_hs or not prev_ls:
                continue
            last_h, last_l = prev_hs[-1], prev_ls[-1]
            if last_h <= last_l:
                continue
            mid = (last_h + last_l) / 2.0

            # نموذج شراء سوينغ: BOS صاعد + تراجع داخل Discount عند آخر شمعة هابطة (OB)
            direction = None
            if spy_bull and closes[i] <= mid and closes[i] > opens[i]:
                # ابحث عن OB هابط قريب
                for b in range(i - 1, max(0, i - 15), -1):
                    if closes[b] < opens[b]:
                        ob_lo, ob_hi = float(lows[b]), float(max(opens[b], closes[b]))
                        if ob_lo <= lows[i] <= ob_hi and closes[i] >= ob_lo:
                            entry = float(closes[i])
                            sl = ob_lo - sl_atr_mult * float(atr.iloc[i])
                            if 0 < (entry - sl) / entry <= 0.025:
                                tp1 = entry + 2.0 * (entry - sl)
                                tp2 = max(last_h, entry * 1.035)
                                if (tp2 - entry) / (entry - sl) >= 2.0 and ((tp2 - entry) / entry) >= 0.03:
                                    direction = "شراء"
                                    break
            elif spy_bear and closes[i] >= mid and closes[i] < opens[i]:
                for b in range(i - 1, max(0, i - 15), -1):
                    if closes[b] > opens[b]:
                        ob_lo, ob_hi = float(min(opens[b], closes[b])), float(highs[b])
                        if ob_lo <= highs[i] <= ob_hi and closes[i] <= ob_hi:
                            entry = float(closes[i])
                            sl = ob_hi + sl_atr_mult * float(atr.iloc[i])
                            if 0 < (sl - entry) / entry <= 0.025:
                                tp1 = entry - 2.0 * (sl - entry)
                                tp2 = min(last_l, entry * 0.965)
                                if (entry - tp2) / (sl - entry) >= 2.0 and ((entry - tp2) / entry) >= 0.03:
                                    direction = "بيع"
                                    break
            if not direction:
                continue

            last_trade_idx = i
            tp1_hit = False
            eff_sl = sl
            r_mult = 0.0
            pnl_pct = 0.0
            risk_d = abs(entry - sl)
            for f in range(i + 1, min(len(df), i + 25)):
                fh, fl = float(highs[f]), float(lows[f])
                if direction == "شراء":
                    if fl <= eff_sl:
                        r2 = (eff_sl - entry) / risk_d
                        r_mult = (0.5 * ((tp1 - entry) / risk_d) + 0.5 * r2) if tp1_hit else -1.0
                        pnl_pct = r_mult * ((risk_d / entry) * 100.0)
                        break
                    if not tp1_hit and fh >= tp1:
                        tp1_hit = True
                        eff_sl = entry
                    if fh >= tp2:
                        r_mult = 0.5 * ((tp1 - entry) / risk_d) + 0.5 * ((tp2 - entry) / risk_d)
                        pnl_pct = r_mult * ((risk_d / entry) * 100.0)
                        break
                else:
                    if fh >= eff_sl:
                        r2 = (entry - eff_sl) / risk_d
                        r_mult = (0.5 * ((entry - tp1) / risk_d) + 0.5 * r2) if tp1_hit else -1.0
                        pnl_pct = r_mult * ((risk_d / entry) * 100.0)
                        break
                    if not tp1_hit and fl <= tp1:
                        tp1_hit = True
                        eff_sl = entry
                    if fl <= tp2:
                        r_mult = 0.5 * ((entry - tp1) / risk_d) + 0.5 * ((entry - tp2) / risk_d)
                        pnl_pct = r_mult * ((risk_d / entry) * 100.0)
                        break
            else:
                ex_p = float(closes[min(len(df) - 1, i + 24)])
                r_mult = ((ex_p - entry) / risk_d) if direction == "شراء" else ((entry - ex_p) / risk_d)
                pnl_pct = r_mult * ((risk_d / entry) * 100.0)

            bt_trades.append({
                "التاريخ": dt.strftime("%Y-%m-%d"),
                "السهم": sym,
                "الاتجاه": direction,
                "الدخول": round(entry, 2),
                "الستوب": round(sl, 2),
                "الهدف 2": round(tp2, 2),
                "العائد (R)": round(r_mult, 2),
                "العائد (%)": round(pnl_pct, 2),
            })

    if not bt_trades:
        return {"total": 0, "win_rate": 0.0, "avg_r": 0.0, "net_pct": 0.0, "max_dd": 0.0}, pd.DataFrame()

    bt_df = pd.DataFrame(bt_trades).sort_values("التاريخ").reset_index(drop=True)
    bt_df["رأس المال التراكمي (%)"] = bt_df["العائد (%)"].cumsum()
    peak = bt_df["رأس المال التراكمي (%)"].cummax()
    dd = bt_df["رأس المال التراكمي (%)"] - peak
    summary = {
        "total": len(bt_df),
        "win_rate": round((bt_df["العائد (%)"] > 0).mean() * 100.0, 1),
        "avg_r": round(float(bt_df["العائد (R)"].mean()), 2),
        "net_pct": round(float(bt_df["العائد (%)"].sum()), 2),
        "max_dd": round(float(dd.min()), 2),
    }
    return summary, bt_df


# ==============================================================================
# الشريط الجانبي
# ==============================================================================
US_STOCKS_DEFAULT = "SPX, NDX, SPY, QQQ, NVDA, AAPL, TSLA, MSFT, AMZN, META, GOOGL, CRWD, RDDT, XOM, ARM, FSLR, ANET, AVGO, LOW, SBUX, DLTR, CVX, SPCX, ADBE, SNDX, MRVL, KLAC, AEM, ZM, NUE, APD, QCOM, SHOP, ABNB, LYFT, SNOW, DOCU, CSCO, INTC"

with st.sidebar:
    st.header("⚙️ إعدادات CARLOS SWING 💰")
    if "cs_tickers" not in st.session_state:
        st.session_state["cs_tickers"] = US_STOCKS_DEFAULT

    if st.button("🔥 جلب أعلى 5 أسهم أمريكية صعوداً", use_container_width=True):
        top5 = fetch_top_us_gainers(5)
        if top5:
            st.session_state["cs_tickers"] = ", ".join(top5)
            st.success(f"تم جلب: {', '.join(top5)}")

    tickers_input = st.text_area("قائمة الأسهم الأمريكية", key="cs_tickers", height=105)
    tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]

    confirm_tf = st.selectbox("فريم تأكيد الدخول (CHoCH/BOS)", options=["15m", "30m", "1h"], index=0)
    sl_atr_mult = st.slider("هامش الستوب خلف OB (× ATR 4h)", 0.10, 0.25, 0.15, step=0.05)
    max_sl_pct = st.slider("الحد الأقصى للستوب (%)", 2.0, 4.5, 2.5, step=0.5)
    account_size = st.number_input("رأس المال ($)", min_value=500.0, value=10000.0, step=500.0)
    risk_pct = st.slider("نسبة المخاطرة للصفقة (%)", 0.5, 1.0, 1.0, step=0.25)
    has_macro_event = st.checkbox("يوجد FOMC أو CPI خلال 24 ساعة (منع الدخول)", value=False)
    auto_log = st.checkbox("تسجيل الصفقات المؤهلة تلقائياً", value=True)
    tg_alerts = st.checkbox("إشعارات تيليجرام للفرص المؤهلة", value=True)
    if st.button("📩 اختبار إشعار تيليجرام", use_container_width=True):
        ok, detail = send_telegram_detail("💰 <b>CARLOS SWING — اختبار ناجح!</b>\nتم ربط شاشة السوينغ ببوت التلغرام بنجاح.")
        if ok:
            st.success(detail)
        else:
            st.error(detail)

    _tok, _ = _get_gh_config()
    _ak, _ = _get_alpaca_config()
    st.caption(f"{'🟢 GitHub مفعّل' if _tok else '🟡 GitHub مؤقت'} | {'🟢 Alpaca لحظي' if _ak else '🟡 yfinance احتياطي'}")
    run_scan = st.button("🔍 فحص صفقات السوينغ الآن", type="primary", use_container_width=True)


# ==============================================================================
# التشغيل وتحديث الصفقات
# ==============================================================================
trades_df = update_swing_trades(account_size)
risk_state = get_risk_state(trades_df, account_size)

if run_scan or "cs_scan_results" not in st.session_state:
    with st.spinner("⚡ جاري تحليل السياق الأسبوعي/اليومي و OB/FVG و GEX و VIX..."):
        macro_now = compute_swing_macro_regime()
        with ThreadPoolExecutor(max_workers=6) as ex:
            nested = list(
                ex.map(
                    lambda s: analyze_carlos_swing(
                        s, confirm_tf, macro_now, account_size, risk_pct,
                        risk_state["reduce_after_streak"], sl_atr_mult, has_macro_event, max_sl_pct,
                    ),
                    tickers,
                )
            )
        scan_list = [item for sub, _ in nested for item in sub]
        radar_list = [rad for _, rads in nested for rad in rads]
        scan_list.sort(key=lambda x: (x["eligible"], x["score_10"], x["rr_ratio"]), reverse=True)

        if auto_log and not risk_state["halted_reason"]:
            for it in scan_list:
                if it["eligible"]:
                    init_st = "نشطة" if (it["in_ob_now"] and it["en_confirm"]) else "بانتظار الدخول ⏳"
                    add_trade(it, classify_market_alignment(it["direction"], macro_now), init_st)

        if tg_alerts and _get_telegram_config()[0]:
            sent = st.session_state.setdefault("cs_tg_sent", set())
            for it in scan_list:
                if it["eligible"] and it["score_10"] >= 8:
                    k = f"{it['symbol']}|{it['direction']}|{it['ob_zone_str']}"
                    if k not in sent:
                        msg = (
                            f"💰 <b>CARLOS SWING — {it['symbol']} ({it['direction']})</b>\n"
                            f"⭐ التقييم: <b>{it['score_10']}/10</b> ({it['size_label']})\n"
                            f"📥 الدخول: <code>{it['entry']}</code> | 🛑 الوقف: <code>{it['stop_loss']}</code> ({it['sl_pct']}%)\n"
                            f"✅ هدف 1: <code>{it['target_1']}</code> | هدف 2: <code>{it['target_2']}</code> (+{it['tp2_pct']}%)\n"
                            f"📦 الحجم: <b>{it['shares']} سهم</b> (مخاطرة ${it['risk_usd']})"
                        )
                        if send_telegram_message(msg):
                            sent.add(k)

        st.session_state["cs_scan_results"] = scan_list
        st.session_state["cs_radar_results"] = radar_list
        st.session_state["cs_macro"] = macro_now
        st.session_state["cs_last_update"] = datetime.now().strftime("%H:%M:%S")

scan_results = st.session_state.get("cs_scan_results", [])
radar_results = st.session_state.get("cs_radar_results", [])
macro = st.session_state.get("cs_macro")

tab1, tab2, tab3, tab4 = st.tabs([
    "1️⃣ الفحص المباشر ولوحة السوق",
    "2️⃣ سجل الصفقات والتتبع",
    "3️⃣ الإحصائيات (بنمط CARLOS TERMINAL)",
    "4️⃣ الاختبار التاريخي (3+ سنوات)",
])

with tab1:
    if st.button("🔄 تحديث وفحص صفقات السوينغ الآن", key="top_refresh_swing", use_container_width=True):
        st.cache_data.clear()
        st.session_state.pop("cs_scan_results", None)
        st.rerun()

    if macro:
        spy, qqq = macro["spy"], macro["qqq"]
        sg, qg = spy["gex"], qqq["gex"]
        def _gex_summary(g: dict) -> str:
            if not g.get("available"):
                return "غير متاح"
            return f"{g['label']} (Flip: {g['gamma_flip']} / PW: {g['put_wall']} / CW: {g['call_wall']})"

        risk_badge = f"🛑 {risk_state['halted_reason']}" if risk_state["halted_reason"] else "✅ إدارة المخاطرة تسمح بالدخول"
        streak_txt = " | ⚠️ تخفيض 50% (3 خسائر متتالية)" if risk_state["reduce_after_streak"] else ""
        macro_html = (
            "<div class='swing-card' style='border-color:#334155;'>"
            "<div style='display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; margin-bottom:6px;'>"
            f"<strong>🧭 لوحة السوق الكلية (يومي + GEX)</strong><span>{risk_badge}</span></div>"
            "<div style='font-size:0.9rem; color:#cbd5e1; line-height:1.8;'>"
            f"<b>SPY ({spy['price']}):</b> {spy['trend']} | GEX: {_gex_summary(sg)}<br>"
            f"<b>QQQ ({qqq['price']}):</b> {qqq['trend']} | GEX: {_gex_summary(qg)}<br>"
            f"<b>VIX:</b> {macro['vix_lbl']} &nbsp;|&nbsp; "
            f"<b>مفتوحة:</b> {risk_state['open_cnt']}/3 ({risk_state['open_risk_pct']}%) &nbsp;|&nbsp; "
            f"<b>عائد اليوم/الأسبوع:</b> {risk_state['daily_pnl_pct']:+.2f}% / {risk_state['weekly_pnl_pct']:+.2f}%{streak_txt}"
            "</div></div>"
        )
        st.markdown(macro_html, unsafe_allow_html=True)

    eligible_list = [r for r in scan_results if r["eligible"]]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("الأسهم المفحوصة", len(tickers))
    m2.metric("فرص سوينغ مؤهلة", len(eligible_list))
    m3.metric("فرص A+ (8–10/10)", sum(1 for r in eligible_list if r["score_10"] >= 8))
    m4.metric("آخر تحديث", st.session_state.get("cs_last_update", "-"))

    show_only_elig = st.checkbox("إظهار الفرص المؤهلة فقط (6+/10 ومستوفية للشروط)", value=False)
    rows_show = eligible_list if show_only_elig else scan_results

    if not rows_show:
        st.info("لا توجد فرص سوينغ مطابقة لشروط Discount/Premium و OB+FVG حالياً.")
    else:
        for r in rows_show:
            dir_pill = "<span class='pill-green'>شراء سوينغ</span>" if r["direction"] == "شراء" else "<span class='pill-red'>بيع سوينغ</span>"
            sc_pill = f"<span class='{'pill-purple' if r['score_10']>=8 else ('pill-gold' if r['score_10']>=6 else 'pill-red')}'>{r['score_10']}/10 — {r['size_label']}</span>"
            align_lbl = classify_market_alignment(r["direction"], macro)
            gx = r["gex"]
            gex_txt = f"{gx['label']} | Flip:{gx['gamma_flip']} | PW:{gx['put_wall']} | CW:{gx['call_wall']}" if gx["available"] else "غير متاح"
            warn_txt = f"⚠️ {r['block_reason']}" if (not r["eligible"] and r.get("block_reason")) else ("⚠️ غير مؤهلة" if not r["eligible"] else "✅ جاهزة للتنفيذ")

            st.markdown(
                f"""
                <div class="swing-card" style="border-color:{'#10b981' if r['eligible'] else '#334155'};">
                    <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:6px; margin-bottom:6px;">
                        <strong style="font-size:1.08rem;">{r['symbol']} — السعر: ${r['price']}</strong>
                        <div>{dir_pill} {sc_pill} <span class="pill-neutral">{align_lbl}</span></div>
                    </div>
                    <div style="font-size:0.9rem; color:#cbd5e1; line-height:1.8;">
                        <b>النقاط:</b> {r['pts_detail']}<br>
                        <b>منطقة OB (4h):</b> <code>{r['ob_zone_str']}</code> | <b>FVG:</b> <code>{r['fvg_zone_str']}</code> | <b>GEX السهم:</b> {gex_txt}<br>
                        <b>الدخول (50% OB):</b> <code>${r['entry']}</code> | <b>الستوب:</b> <code>${r['stop_loss']}</code> ({r['sl_pct']}%) |
                        <b>هدف 1 (50%+BE):</b> <code>${r['target_1']}</code> | <b>هدف 2:</b> <code>${r['target_2']}</code> (+{r['tp2_pct']}%) |
                        <b>R:R:</b> <b>1:{r['rr_ratio']}</b><br>
                        <b>الحجم المقترح:</b> <b>{r['shares']} سهم</b> (مخاطرة ${r['risk_usd']}) &nbsp;|&nbsp; <b>الحالة:</b> {warn_txt}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


    if radar_results:
        st.subheader("🔭 تحت الرادار (تنتظر التراجع إلى OB أو توسيع حد الستوب)")
        st.dataframe(pd.DataFrame(radar_results), use_container_width=True, hide_index=True)

with tab2:
    if trades_df.empty:
        st.info("لا توجد صفقات مسجلة في سجل CARLOS SWING بعد.")
    else:
        st.dataframe(trades_df.sort_values(by="id", ascending=False), use_container_width=True, hide_index=True)

def _build_breakdown(df_closed: pd.DataFrame, col: str, title: str) -> pd.DataFrame:
    if df_closed.empty:
        return pd.DataFrame(columns=[title, "المغلقة", "الرابحة", "نسبة النجاح", "صافي العائد"])
    rows = []
    for k, grp in df_closed.groupby(col, dropna=False):
        lbl = str(k).strip() or "غير مصنف"
        tot = len(grp)
        wins = int((grp["pnl_pct"] > 0).sum())
        wr = (wins / tot * 100.0) if tot > 0 else 0.0
        pnl = float(grp["pnl_pct"].sum())
        rows.append({title: lbl, "المغلقة": tot, "الرابحة": wins, "نسبة النجاح": f"{wr:.1f}%", "صافي العائد": f"{pnl:+.2f}%"})
    return pd.DataFrame(rows).sort_values(by="المغلقة", ascending=False)

with tab3:
    if trades_df.empty:
        st.info("لا توجد بيانات كافية للإحصائيات الأسبوعية بعد.")
    else:
        trades_df["open_dt"] = pd.to_datetime(trades_df["open_time"], errors="coerce")
        week_df = trades_df[trades_df["open_dt"] >= (datetime.now() - timedelta(days=7))].copy()
        non_closed = {"نشطة", "بانتظار الدخول ⏳", "ملغاة (كسر OB) ⚪", "هدف 1 (SL على الدخول) 🎯"}
        closed_w = week_df[~week_df["status"].isin(non_closed)].copy()

        wins_w = closed_w[closed_w["pnl_pct"] > 0]
        win_rate = (len(wins_w) / len(closed_w) * 100.0) if len(closed_w) > 0 else 0.0
        total_pnl = float(closed_w["pnl_pct"].sum()) if len(closed_w) > 0 else 0.0

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("صفقات الأسبوع", len(week_df))
        s2.metric("الصفقات المغلقة الفعلية", len(closed_w))
        s3.metric("نسبة النجاح (Win Rate)", f"{win_rate:.1f}%")
        s4.metric("صافي العائد (%)", f"{total_pnl:+.2f}%")

        st.caption(
            f"⏳ بانتظار الدخول: {int((week_df['status']=='بانتظار الدخول ⏳').sum())}  |  "
            f"🟢 نشطة: {int(week_df['status'].isin(['نشطة','هدف 1 (SL على الدخول) 🎯']).sum())}  |  "
            f"⚪ ملغاة (كسر OB): {int((week_df['status']=='ملغاة (كسر OB) ⚪').sum())}"
        )

        if not closed_w.empty:
            st.subheader("🧭 مقارنة الأداء: مع اتجاه السوق vs عكس الاتجاه")
            st.dataframe(_build_breakdown(closed_w, "market_align", "التوافق مع السوق"), use_container_width=True, hide_index=True)

            c_l, c_r = st.columns(2)
            with c_l:
                st.subheader("⭐ مقارنة التقييم (8–10 مقابل 6–7)")
                closed_w["grade_bucket"] = closed_w["score_10"].apply(
                    lambda s: "كامل (8-10)" if int(s) >= 8 else ("نصف حجم (6-7)" if int(s) >= 6 else "أقل من 6")
                )
                st.dataframe(_build_breakdown(closed_w, "grade_bucket", "التقييم"), use_container_width=True, hide_index=True)
            with c_r:
                st.subheader("📈 مقارنة الاتجاه (شراء vs بيع)")
                st.dataframe(_build_breakdown(closed_w, "direction", "الاتجاه"), use_container_width=True, hide_index=True)

with tab4:
    st.subheader("🧪 الاختبار التاريخي لـ CARLOS SWING (3+ سنوات)")
    bt_syms = st.multiselect("اختر الأسهم للاختبار التاريخي:", options=tickers, default=tickers[:8])
    if st.button("▶️ تشغيل الاختبار التاريخي (3+ سنوات)", type="primary"):
        with st.spinner("⏳ جاري محاكاة 3+ سنوات من البيانات اليومية وفلتر SPY + VIX..."):
            bt_summary, bt_df = run_3y_backtest(bt_syms, sl_atr_mult)
        if not bt_summary or bt_summary["total"] == 0:
            st.warning("لم تتولد صفقات مطابقة للشروط في الفترة المختارة.")
        else:
            b1, b2, b3, b4, b5 = st.columns(5)
            b1.metric("إجمالي الصفقات", bt_summary["total"])
            b2.metric("نسبة النجاح", f"{bt_summary['win_rate']}%")
            b3.metric("متوسط العائد/المخاطرة", f"1:{bt_summary['avg_r']}")
            b4.metric("صافي العائد (%)", f"{bt_summary['net_pct']:+.2f}%")
            b5.metric("أقصى تراجع (Max DD)", f"{bt_summary['max_dd']:.2f}%")
            st.line_chart(bt_df.set_index("التاريخ")["رأس المال التراكمي (%)"])
            st.dataframe(bt_df, use_container_width=True, hide_index=True)
