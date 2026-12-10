import base64
import io
import json
import math
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

# ==============================================================================
# إعداد الصفحة والتصميم الداكن المتوافق مع الجوال
# ==============================================================================
st.set_page_config(
    page_title="ماسح سيولة الأمس (PDL/PDH + MSS + FVG) | الأسهم الأمريكية",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)

TRADES_FILE = "pdl_mss_fvg_trades.csv"
GITHUB_REPO_DEFAULT = "alialbreke11-droid/us-stock-scanner"

TRADE_COLUMNS = [
    "id",
    "symbol",
    "direction",
    "market_align",
    "killzone_ok",
    "htf_aligned",
    "open_time",
    "close_time",
    "pdl",
    "pdh",
    "fvg_zone",
    "score",
    "entry",
    "stop_loss",
    "target",
    "target_pdh",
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
        padding-top: 1.4rem !important;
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
    .regime-card {
        background: #111a2e;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 12px 16px;
        margin-bottom: 12px;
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
        background-color: #6d28d9;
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
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🎯 ماسح سيولة الأمس (PDL/PDH + MSS + FVG) — الأسهم الأمريكية")


# ==============================================================================
# GitHub & Telegram & Alpaca Secrets
# ==============================================================================
def _get_gh_config() -> tuple[str, str]:
    try:
        token = st.secrets.get("GITHUB_TOKEN", "")
        repo = st.secrets.get("GITHUB_REPO", GITHUB_REPO_DEFAULT)
        return str(token).strip(), str(repo).strip()
    except Exception:
        return "", GITHUB_REPO_DEFAULT


def _get_alpaca_config() -> tuple[str, str]:
    try:
        key = str(st.secrets.get("ALPACA_API_KEY", "")).strip()
        sec = str(st.secrets.get("ALPACA_SECRET_KEY", "")).strip()
        return key, sec
    except Exception:
        return "", ""


def _get_telegram_config() -> tuple[str, str]:
    try:
        tok = str(st.secrets.get("TELEGRAM_BOT_TOKEN", "")).strip()
        cid = str(st.secrets.get("TELEGRAM_CHAT_ID", "")).strip()
        return tok, cid
    except Exception:
        return "", ""


def send_telegram_detail(text: str) -> tuple[bool, str]:
    tok, cid = _get_telegram_config()
    if not tok or not cid:
        return False, "مفاتيح TELEGRAM_BOT_TOKEN أو TELEGRAM_CHAT_ID غير موجودة في Secrets."
    url = f"https://api.telegram.org/bot{tok}/sendMessage"
    payload = json.dumps({"chat_id": cid, "text": text, "parse_mode": "HTML"}).encode("utf-8")
    try:
        req = urllib.request.Request(
            url, data=payload, method="POST",
            headers={"Content-Type": "application/json", "User-Agent": "PDL-Scanner"},
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            if resp.status == 200:
                return True, "تم الإرسال بنجاح (HTTP 200)."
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
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "User-Agent": "Streamlit-Scanner",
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
                "User-Agent": "Streamlit-Scanner",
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
                "User-Agent": "Streamlit-Scanner",
            },
        )
        urllib.request.urlopen(req_put, timeout=8).close()
    except Exception:
        pass


# ==============================================================================
# إدارة سجل الصفقات وتصنيفها
# ==============================================================================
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

    str_cols = (
        "symbol", "direction", "market_align", "killzone_ok", "htf_aligned",
        "open_time", "close_time", "fvg_zone", "status", "notes",
    )
    for col in str_cols:
        df[col] = df[col].fillna("").astype(str)

    num_cols = ("pdl", "pdh", "entry", "stop_loss", "target", "target_pdh", "rr_ratio", "exit_price", "pnl_pct")
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    df["score"] = pd.to_numeric(df["score"], errors="coerce").fillna(0).astype(int)

    # توافق كامل مع الصفقات القديمة قبل التحديث
    df["direction"] = df["direction"].replace("", "شراء")
    df["target"] = df.apply(
        lambda r: r["target"] if pd.notna(r["target"]) and r["target"] > 0 else r["target_pdh"],
        axis=1,
    )
    df["market_align"] = df["market_align"].replace("", "غير مصنف")
    df["killzone_ok"] = df["killzone_ok"].replace("", "غير مصنف")
    df["htf_aligned"] = df["htf_aligned"].replace("", "غير مصنف")

    return df[TRADE_COLUMNS]


def save_trades(df: pd.DataFrame) -> None:
    df.to_csv(TRADES_FILE, index=False)
    _gh_write_csv(df, TRADES_FILE)


def add_trade(
    symbol: str,
    direction: str,
    market_align: str,
    killzone_ok: str,
    htf_aligned: str,
    pdl: float,
    pdh: float,
    fvg_zone: str,
    score: int,
    entry: float,
    sl: float,
    target: float,
    rr: float,
    initial_status: str = "نشطة",
) -> None:
    if direction == "شراء" and (sl is None or not (sl < entry < target)):
        return
    if direction == "بيع" and (sl is None or not (target < entry < sl)):
        return

    df = load_trades()
    active_same = df[
        (df["symbol"] == symbol)
        & (df["direction"] == direction)
        & (df["status"].isin(["نشطة", "بانتظار الدخول ⏳"]))
    ]
    if not active_same.empty:
        return

    new_row = {
        "id": int(time.time() * 1000),
        "symbol": symbol,
        "direction": direction,
        "market_align": market_align,
        "killzone_ok": killzone_ok,
        "htf_aligned": htf_aligned,
        "open_time": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "close_time": "",
        "pdl": float(pdl),
        "pdh": float(pdh),
        "fvg_zone": fvg_zone,
        "score": int(score),
        "entry": float(entry),
        "stop_loss": float(sl),
        "target": float(target),
        "target_pdh": float(pdh),
        "rr_ratio": float(rr),
        "exit_price": np.nan,
        "status": initial_status,
        "pnl_pct": 0.0,
        "notes": "",
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    save_trades(df)


# ==============================================================================
# جلب البيانات اللحظية (Alpaca + yfinance fallback)
# ==============================================================================
def _fetch_alpaca_bars(symbol: str, interval: str, days_back: int = 20, limit: int = 350) -> pd.DataFrame:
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
                "User-Agent": "PDL-Scanner",
            },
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


@st.cache_data(ttl=45)
def fetch_ohlcv(symbol: str, interval: str, period: str = "10d") -> pd.DataFrame:
    s = symbol.upper().strip()
    if not s.startswith("^"):
        days_back = 5 if interval == "1m" else (15 if interval in ("5m", "15m") else (45 if interval in ("1h", "4h") else 25))
        df_a = _fetch_alpaca_bars(s, interval, days_back=days_back, limit=350)
        if not df_a.empty:
            return df_a
    try:
        yf_int = "1h" if interval == "4h" else interval
        yf_per = "60d" if interval == "4h" else period
        df = yf.download(s, period=yf_per, interval=yf_int, progress=False, auto_adjust=False, threads=False, timeout=8)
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


def get_live_price(symbol: str) -> float | None:
    df = fetch_ohlcv(symbol, "1m", period="1d")
    if not df.empty:
        return round(float(df["Close"].iloc[-1]), 2)
    return None


@st.cache_data(ttl=120)
def fetch_top_us_gainers(limit: int = 5) -> list[str]:
    key, sec = _get_alpaca_config()
    if key and sec:
        try:
            url = "https://data.alpaca.markets/v1beta1/screener/stocks/movers?top=20"
            req = urllib.request.Request(
                url,
                headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec, "User-Agent": "PDL-Scanner"},
            )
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
        quotes = data["finance"]["result"][0]["quotes"]
        picks = []
        for q in quotes:
            sym = str(q.get("symbol", "")).upper().strip()
            price = float(q.get("regularMarketPrice", 0) or 0)
            if sym and sym.isalpha() and len(sym) <= 5 and price >= 5.0:
                picks.append(sym)
            if len(picks) >= limit:
                return picks
    except Exception:
        pass
    return []


# ==============================================================================
# حالة السوق العامة (SPY + QQQ + VIX + SPY GEX)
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


@st.cache_data(ttl=120)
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
        call_gex_by_k: dict[float, float] = {}
        put_gex_by_k: dict[float, float] = {}
        has_data = False
        for exp_str in exps[:2]:
            try:
                exp_dt = datetime.strptime(exp_str, "%Y-%m-%d") + timedelta(hours=21)
                t_years = max((exp_dt - now_dt).total_seconds() / (365.0 * 86400.0), 1.0 / 365.0)
                chain = tk.option_chain(exp_str)
                for is_call, df_opt in ((True, chain.calls), (False, chain.puts)):
                    if df_opt is None or df_opt.empty:
                        continue
                    sub = df_opt[(df_opt["strike"] >= spot * 0.92) & (df_opt["strike"] <= spot * 1.08)]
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
                            call_gex_by_k[k] = call_gex_by_k.get(k, 0.0) + g_dollar
                        else:
                            net_gex -= g_dollar
                            put_gex_by_k[k] = put_gex_by_k.get(k, 0.0) + g_dollar
            except Exception:
                continue
        if not has_data:
            return res
        net_m = round(net_gex / 1_000_000.0, 1)
        res["available"] = True
        res["net_gex_m"] = net_m
        res["call_wall"] = max(call_gex_by_k, key=call_gex_by_k.get) if call_gex_by_k else None
        res["put_wall"] = max(put_gex_by_k, key=put_gex_by_k.get) if put_gex_by_k else None
        res["label"] = f"موجب (+${abs(net_m):.1f}M) — مستقر" if net_m >= 0 else f"سالب (-${abs(net_m):.1f}M) — تقلب عالٍ"
        return res
    except Exception:
        return res


@st.cache_data(ttl=90)
def compute_market_regime() -> dict:
    def _idx_sig(sym: str) -> tuple[int, float, float, str]:
        df = fetch_ohlcv(sym, "15m", period="5d")
        if df.empty or len(df) < 22:
            return 0, 0.0, 0.0, "غير متاح"
        c = df["Close"]
        cur = float(c.iloc[-1])
        ema20 = float(c.ewm(span=20, adjust=False).mean().iloc[-1])
        prev = float(c.iloc[-2])
        chg = ((cur - float(c.iloc[0])) / max(float(c.iloc[0]), 1e-9)) * 100.0
        if cur > ema20 and cur >= prev:
            return 2, cur, chg, "صاعد 🟢"
        if cur > ema20:
            return 1, cur, chg, "إيجابي 🟢"
        if cur < ema20 and cur <= prev:
            return -2, cur, chg, "هابط 🔴"
        return -1, cur, chg, "سلبي 🔴"

    with ThreadPoolExecutor(max_workers=3) as ex:
        f_spy = ex.submit(_idx_sig, "SPY")
        f_qqq = ex.submit(_idx_sig, "QQQ")
        f_vix = ex.submit(fetch_ohlcv, "^VIX", "15m", "5d")
        s_spy, spy_p, _, spy_lbl = f_spy.result()
        s_qqq, qqq_p, _, qqq_lbl = f_qqq.result()
        df_vix = f_vix.result()

    vix_p = float(df_vix["Close"].iloc[-1]) if not df_vix.empty else 0.0
    vix_prev = float(df_vix["Close"].iloc[-2]) if len(df_vix) >= 2 else vix_p
    if vix_p <= 0:
        vix_score, vix_lbl = 0, "غير متاح"
    elif vix_p < 18 and vix_p <= vix_prev:
        vix_score, vix_lbl = 2, f"{vix_p:.2f} (هادئ 🟢)"
    elif vix_p < 22:
        vix_score, vix_lbl = 1, f"{vix_p:.2f} (طبيعي 🟡)"
    elif vix_p < 27:
        vix_score, vix_lbl = -1, f"{vix_p:.2f} (حذر 🟠)"
    else:
        vix_score, vix_lbl = -2, f"{vix_p:.2f} (خوف 🔴)"

    gex = _compute_spy_gex(spy_p)
    gex_score = (1 if gex["net_gex_m"] >= 0 else -1) if gex["available"] else 0
    total = s_spy + s_qqq + vix_score + gex_score
    buy_pct = int(max(10, min(90, round(50 + total * 5.7))))

    if total >= 2:
        verdict, cls_name = "شراء (Risk-On 🟢)", "pill-green"
    elif total <= -2:
        verdict, cls_name = "بيع (Risk-Off 🔴)", "pill-red"
    else:
        verdict, cls_name = "محايد حذر 🟡", "pill-gold"

    return {
        "verdict": verdict,
        "verdict_cls": cls_name,
        "buy_pct": buy_pct,
        "spy_price": spy_p,
        "spy_lbl": spy_lbl,
        "qqq_price": qqq_p,
        "qqq_lbl": qqq_lbl,
        "vix_lbl": vix_lbl,
        "gex": gex,
    }


# ==============================================================================
# محرك نموذج سيولة الأمس (PDL شراء + PDH بيع + MSS + FVG + NY Killzone)
# ==============================================================================
def _is_ny_open_killzone(ts) -> bool:
    try:
        t = pd.Timestamp(ts)
        if t.tzinfo is None:
            t = t.tz_localize("UTC")
        ny = t.tz_convert(ZoneInfo("America/New_York"))
        mins = ny.hour * 60 + ny.minute
        return (9 * 60 + 30) <= mins <= (11 * 60 + 30)
    except Exception:
        return False


def calculate_mss_score(
    swept_liq: bool,
    sweep_vol_ratio: float,
    mss_confirmed: bool,
    fvg_pct: float,
    in_fvg: bool,
    rr_ratio: float | None,
    htf_1h_ok: bool,
    htf_4h_ok: bool,
    in_killzone: bool,
    direction: str,
) -> tuple[int, str, list[str]]:
    score = 0
    reasons = []
    liq_name = "PDL" if direction == "شراء" else "PDH"

    # 1. قوة سحب سيولة الأمس (25 نقطة)
    if swept_liq:
        if sweep_vol_ratio >= 1.3:
            score += 25
            reasons.append(f"✅ سحب {liq_name} بفوليوم قوي ({sweep_vol_ratio}x)")
        else:
            score += 15
            reasons.append(f"• سحب {liq_name} ({sweep_vol_ratio}x)")

    # 2. كسر MSS واتساع FVG (30 نقطة)
    if mss_confirmed:
        score += 13
        reasons.append("✅ كسر MSS مؤكد")
    if fvg_pct >= 0.25:
        score += 10
        reasons.append(f"✅ FVG واضح ({fvg_pct}%)")
    elif fvg_pct > 0:
        score += 5
        reasons.append(f"• FVG ضيق ({fvg_pct}%)")
    if in_fvg:
        score += 7
        reasons.append("✅ السعر داخل FVG")

    # 3. العائد للمخاطرة (20 نقطة)
    if rr_ratio is not None:
        if rr_ratio >= 2.5:
            score += 20
            reasons.append(f"✅ عائد ممتاز 1:{rr_ratio}")
        elif rr_ratio >= 1.5:
            score += 12
            reasons.append(f"• عائد جيد 1:{rr_ratio}")
        else:
            score += 4
            reasons.append(f"⚠️ عائد منخفض 1:{rr_ratio}")

    # 4. دعم الفريمات الأكبر 1H و 4H (15 نقطة)
    if htf_1h_ok and htf_4h_ok:
        score += 15
        reasons.append("✅ دعم 1H و 4H")
    elif htf_1h_ok or htf_4h_ok:
        score += 8
        reasons.append("• دعم جزئي للفريم الأكبر")
    else:
        reasons.append("⚠️ الفريمات الكبيرة معاكسة")

    # 5. توقيت الافتتاح الأمريكي NY Open Killzone (10 نقاط)
    if in_killzone:
        score += 10
        reasons.append("🔥 NY Open Killzone (9:30–11:30)")

    score = min(score, 100)
    grade = "A+" if score >= 80 else ("B" if score >= 65 else "C")
    return score, grade, reasons


def analyze_pdl_pdh_mss_fvg(
    symbol: str,
    entry_tf: str,
    sl_buffer_pct: float,
    min_rr: float,
    min_score: int,
) -> list[dict]:
    try:
        df_1d = fetch_ohlcv(symbol, "1d", period="10d")
        df_tf = fetch_ohlcv(symbol, entry_tf, period="5d")
        df_1h = fetch_ohlcv(symbol, "1h", period="30d")

        if len(df_1d) < 2 or len(df_tf) < 25:
            return []

        yesterday = df_1d.iloc[-2]
        pdh = round(float(yesterday["High"]), 2)
        pdl = round(float(yesterday["Low"]), 2)

        recent = df_tf.tail(35).copy()
        current_price = round(float(recent["Close"].iloc[-1]), 2)
        avg_vol = float(recent["Volume"].mean()) if "Volume" in recent and recent["Volume"].mean() > 0 else 1.0

        htf_1h_up = len(df_1h) >= 2 and float(df_1h["Close"].iloc[-1]) > float(df_1h["Close"].iloc[-2])
        df_4h = df_1h.resample("4h").agg({"Close": "last"}).dropna() if not df_1h.empty else pd.DataFrame()
        htf_4h_up = len(df_4h) >= 2 and float(df_4h["Close"].iloc[-1]) > float(df_4h["Close"].iloc[-2])

        out = []
        for direction in ("شراء", "بيع"):
            if direction == "شراء":
                sweep_indices = [i for i in range(3, len(recent) - 3) if float(recent["Low"].iloc[i]) < pdl]
                htf_1h_ok = htf_1h_up
                htf_4h_ok = htf_4h_up
                target = pdh
            else:
                sweep_indices = [i for i in range(3, len(recent) - 3) if float(recent["High"].iloc[i]) > pdh]
                htf_1h_ok = not htf_1h_up
                htf_4h_ok = not htf_4h_up
                target = pdl

            swept_liq = len(sweep_indices) > 0
            mss_confirmed = False
            fvg_low, fvg_high = None, None
            fvg_pct = 0.0
            sweep_vol_ratio = 1.0
            in_fvg = False
            near_fvg = False
            in_killzone = False

            if swept_liq:
                sweep_idx = sweep_indices[-1]
                in_killzone = _is_ny_open_killzone(recent.index[sweep_idx])
                sweep_vol = float(recent["Volume"].iloc[sweep_idx]) if "Volume" in recent else avg_vol
                sweep_vol_ratio = round(sweep_vol / avg_vol, 2)
                lookback_start = max(0, sweep_idx - 8)

                if direction == "شراء":
                    swing_high = float(recent["High"].iloc[lookback_start:sweep_idx].max())
                    post_sweep = recent.iloc[sweep_idx + 1 :]
                    if not post_sweep[post_sweep["Close"] > swing_high].empty:
                        mss_confirmed = True
                    for k in range(len(recent) - 3, sweep_idx - 1, -1):
                        c1_high = float(recent["High"].iloc[k])
                        c2_bull = float(recent["Close"].iloc[k + 1]) > float(recent["Open"].iloc[k + 1])
                        c3_low = float(recent["Low"].iloc[k + 2])
                        if c2_bull and c3_low > c1_high:
                            fvg_low = round(c1_high, 2)
                            fvg_high = round(c3_low, 2)
                            fvg_pct = round(((c3_low - c1_high) / c1_high) * 100, 2)
                            break
                else:
                    swing_low = float(recent["Low"].iloc[lookback_start:sweep_idx].min())
                    post_sweep = recent.iloc[sweep_idx + 1 :]
                    if not post_sweep[post_sweep["Close"] < swing_low].empty:
                        mss_confirmed = True
                    for k in range(len(recent) - 3, sweep_idx - 1, -1):
                        c1_low = float(recent["Low"].iloc[k])
                        c2_bear = float(recent["Close"].iloc[k + 1]) < float(recent["Open"].iloc[k + 1])
                        c3_high = float(recent["High"].iloc[k + 2])
                        if c2_bear and c3_high < c1_low:
                            fvg_low = round(c3_high, 2)
                            fvg_high = round(c1_low, 2)
                            fvg_pct = round(((c1_low - c3_high) / c1_low) * 100, 2)
                            break

            entry_price = current_price
            stop_loss = None
            rr_ratio = None

            if fvg_low is not None and fvg_high is not None:
                in_fvg = (fvg_low * 0.998) <= current_price <= (fvg_high * 1.003)
                if direction == "شراء":
                    near_fvg = (not in_fvg) and (fvg_high < current_price <= fvg_high * 1.015)
                    entry_price = current_price if in_fvg else fvg_high
                    cand_sl = round(fvg_low * (1 - sl_buffer_pct / 100.0), 2)
                    if cand_sl < entry_price < target:
                        stop_loss = cand_sl
                        rr_ratio = round((target - entry_price) / (entry_price - stop_loss), 2)
                else:
                    near_fvg = (not in_fvg) and (fvg_low * 0.985 <= current_price < fvg_low)
                    entry_price = current_price if in_fvg else fvg_low
                    cand_sl = round(fvg_high * (1 + sl_buffer_pct / 100.0), 2)
                    if target < entry_price < cand_sl:
                        stop_loss = cand_sl
                        rr_ratio = round((entry_price - target) / (stop_loss - entry_price), 2)

            score, grade, reasons = calculate_mss_score(
                swept_liq, sweep_vol_ratio, mss_confirmed, fvg_pct, in_fvg,
                rr_ratio, htf_1h_ok, htf_4h_ok, in_killzone, direction,
            )

            setup_valid = (
                swept_liq
                and mss_confirmed
                and (fvg_low is not None)
                and (stop_loss is not None)
                and (rr_ratio is not None)
                and (rr_ratio >= min_rr)
                and (score >= min_score)
            )
            signal_active = setup_valid and in_fvg
            fvg_str = f"{fvg_low:.2f} - {fvg_high:.2f}" if fvg_low and fvg_high else "-"
            htf_lbl = "متوافق ✅" if htf_4h_ok else "مستقل"

            if swept_liq:
                out.append({
                    "symbol": symbol,
                    "direction": direction,
                    "price": current_price,
                    "pdl": pdl,
                    "pdh": pdh,
                    "swept_liq": swept_liq,
                    "mss_confirmed": mss_confirmed,
                    "fvg_zone": fvg_str,
                    "in_fvg": in_fvg,
                    "near_fvg": near_fvg,
                    "in_killzone": in_killzone,
                    "killzone_lbl": "نعم 🔥" if in_killzone else "لا",
                    "htf_aligned": htf_lbl,
                    "score": score,
                    "grade": grade,
                    "reasons": reasons,
                    "entry": entry_price,
                    "stop_loss": stop_loss,
                    "target": target,
                    "rr_ratio": rr_ratio,
                    "setup_valid": setup_valid,
                    "signal_active": signal_active,
                })
        return out
    except Exception:
        return []


# ==============================================================================
# تتبع الصفقات الواقعي (بانتظار الدخول ⏳ -> نشطة -> هدف/ستوب أو ملغاة ⚪)
# ==============================================================================
def update_active_trades_status() -> pd.DataFrame:
    df = load_trades()
    if df.empty or not df["status"].isin(["نشطة", "بانتظار الدخول ⏳"]).any():
        return df

    changed = False
    for idx in df[df["status"].isin(["نشطة", "بانتظار الدخول ⏳"])].index.tolist():
        sym = str(df.at[idx, "symbol"])
        direction = str(df.at[idx, "direction"]) or "شراء"
        entry = float(df.at[idx, "entry"])
        sl = float(df.at[idx, "stop_loss"])
        target = float(df.at[idx, "target"])
        open_str = str(df.at[idx, "open_time"])

        bars = fetch_ohlcv(sym, "1m", period="5d")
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

        curr_status = str(df.at[idx, "status"])
        for _, row in bars.iterrows():
            hi, lo = float(row["High"]), float(row["Low"])
            if curr_status == "بانتظار الدخول ⏳":
                if direction == "بيع":
                    if lo <= target:
                        df.at[idx, "status"] = "ملغاة (فاتت) ⚪"
                        df.at[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                        df.at[idx, "pnl_pct"] = 0.0
                        changed = True
                        break
                    if hi >= entry:
                        curr_status = "نشطة"
                        df.at[idx, "status"] = "نشطة"
                        changed = True
                else:
                    if hi >= target:
                        df.at[idx, "status"] = "ملغاة (فاتت) ⚪"
                        df.at[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                        df.at[idx, "pnl_pct"] = 0.0
                        changed = True
                        break
                    if lo <= entry:
                        curr_status = "نشطة"
                        df.at[idx, "status"] = "نشطة"
                        changed = True

            if curr_status == "نشطة":
                hit = None
                if direction == "بيع":
                    if hi >= sl:
                        hit = ("ضرب الستوب ❌", sl, ((entry - sl) / entry) * 100.0)
                    elif lo <= target:
                        hit = ("تحقق الهدف ✅", target, ((entry - target) / entry) * 100.0)
                else:
                    if lo <= sl:
                        hit = ("ضرب الستوب ❌", sl, ((sl - entry) / entry) * 100.0)
                    elif hi >= target:
                        hit = ("تحقق الهدف ✅", target, ((target - entry) / entry) * 100.0)
                if hit:
                    st_lbl, ex_p, pnl = hit
                    df.at[idx, "status"] = st_lbl
                    df.at[idx, "exit_price"] = ex_p
                    df.at[idx, "pnl_pct"] = round(pnl, 2)
                    df.at[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                    changed = True
                    send_telegram_message(
                        f"🎯 <b>[PDL/PDH] تحديث صفقة {sym}</b> ({direction})\n"
                        f"الحالة: <b>{st_lbl}</b> عند <code>{ex_p:.2f}</code> | العائد: <b>{pnl:+.2f}%</b>"
                    )
                    break

    if changed:
        save_trades(df)
    return df


def format_pdl_telegram_alert(r: dict, regime: dict | None) -> str:
    icon = "🟢" if r["direction"] == "شراء" else "🔴"
    liq_tag = "PDL" if r["direction"] == "شراء" else "PDH"
    align = classify_market_alignment(r["direction"], regime)
    kz = " | 🔥 NY Killzone" if r["in_killzone"] else ""
    return (
        f"🎯 <b>[PDL/PDH] فرصة {r['grade']} — {r['symbol']}</b>\n"
        f"{icon} الاتجاه: <b>{r['direction']}</b> (سحب {liq_tag}{kz})\n"
        f"💵 السعر الآن: <code>{r['price']:.2f}</code>\n"
        f"⭐ التقييم: <b>{r['score']}% ({r['grade']})</b> | {align}\n"
        f"📥 الدخول: <code>{r['entry']:.2f}</code> | 🛑 الوقف: <code>{r['stop_loss']:.2f}</code>\n"
        f"✅ الهدف ({'PDH' if r['direction']=='شراء' else 'PDL'}): <code>{r['target']:.2f}</code> | ⚖️ <b>1:{r['rr_ratio']}</b>"
    )


# ==============================================================================
# الشريط الجانبي
# ==============================================================================
US_STOCKS_DEFAULT = "NVDA, AAPL, TSLA, MSFT, AMZN, META, GOOGL, CRWD, RDDT, XOM, ARM, FSLR, ANET, AVGO, LOW, SBUX, DLTR, CVX, SPCX, ADBE, SNDX, MRVL, KLAC, AEM, ZM, NUE, APD, QCOM, SHOP, ABNB, LYFT, SNOW, DOCU, CSCO, INTC"

with st.sidebar:
    st.header("⚙️ إعدادات ماسح سيولة الأمس")
    if "pdl_tickers_box" not in st.session_state:
        st.session_state["pdl_tickers_box"] = US_STOCKS_DEFAULT

    if st.button("🔥 جلب أعلى 5 أسهم أمريكية صعوداً", use_container_width=True):
        top5 = fetch_top_us_gainers(5)
        if top5:
            st.session_state["pdl_tickers_box"] = ", ".join(top5)
            st.success(f"تم جلب: {', '.join(top5)}")
        else:
            st.warning("تعذّر الجلب الآن، حاول مرة أخرى.")

    tickers_input = st.text_area("قائمة الأسهم الأمريكية", key="pdl_tickers_box", height=110)
    tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]

    entry_tf = st.selectbox("فريم التنفيذ (MSS + FVG)", options=["15m", "5m"], index=0)
    sl_buffer_pct = st.number_input("هامش أمان الستوب (%)", min_value=0.0, max_value=1.5, value=0.15, step=0.05)
    min_rr = st.number_input("الحد الأدنى للعائد/المخاطرة (R:R)", min_value=1.0, max_value=5.0, value=1.5, step=0.5)
    min_score = st.slider("الحد الأدنى لقوة الفرصة (%)", min_value=45, max_value=95, value=65, step=5)

    auto_open_trades = st.checkbox("تسجيل الفرص المكتملة تلقائياً", value=True)
    tg_alerts = st.checkbox("تنبيهات تيليجرام (A+ 80%+ فقط)", value=True)
    auto_refresh = st.checkbox("تحديث تلقائي كل 60 ثانية", value=False)

    if st.button("📩 اختبار إشعار تيليجرام", use_container_width=True):
        ok, detail = send_telegram_detail("🎯 <b>[PDL/PDH] اختبار ناجح!</b>\nتم ربط شاشة سيولة الأمس ببوت التلغرام.")
        if ok:
            st.success(detail)
        else:
            st.error(detail)

    _tok, _ = _get_gh_config()
    _ak, _ = _get_alpaca_config()
    st.caption(
        f"{'🟢 GitHub مفعّل' if _tok else '🟡 GitHub مؤقت'} | "
        f"{'🟢 Alpaca لحظي' if _ak else '🟡 yfinance احتياطي'}"
    )
    run_scan = st.button("🔍 فحص الفرص الآن", type="primary", use_container_width=True)


# ==============================================================================
# تشغيل الفحص وتحديث الصفقات
# ==============================================================================
if run_scan or auto_refresh or "mss_scan_results" not in st.session_state:
    with st.spinner("⚡ جاري فحص سحب PDL/PDH ونموذج MSS + FVG وحالة السوق..."):
        regime_now = compute_market_regime()
        with ThreadPoolExecutor(max_workers=6) as ex:
            nested = list(ex.map(lambda s: analyze_pdl_pdh_mss_fvg(s, entry_tf, sl_buffer_pct, min_rr, min_score), tickers))
        scan_list = [item for sub in nested for item in sub]
        scan_list.sort(key=lambda x: (x["signal_active"], x["setup_valid"], x["score"]), reverse=True)

        if auto_open_trades:
            for r in scan_list:
                if r["setup_valid"]:
                    init_st = "نشطة" if r["in_fvg"] else "بانتظار الدخول ⏳"
                    add_trade(
                        r["symbol"], r["direction"],
                        classify_market_alignment(r["direction"], regime_now),
                        r["killzone_lbl"], r["htf_aligned"],
                        r["pdl"], r["pdh"], r["fvg_zone"], r["score"],
                        r["entry"], r["stop_loss"], r["target"], r["rr_ratio"],
                        initial_status=init_st,
                    )

        if tg_alerts and _get_telegram_config()[0]:
            sent_keys = st.session_state.setdefault("pdl_tg_sent", set())
            for r in scan_list:
                if r["setup_valid"] and r["score"] >= 80:
                    akey = f"{r['symbol']}|{r['direction']}|{r['fvg_zone']}"
                    if akey not in sent_keys:
                        if send_telegram_message(format_pdl_telegram_alert(r, regime_now)):
                            sent_keys.add(akey)

        st.session_state["mss_scan_results"] = scan_list
        st.session_state["mss_market_regime"] = regime_now
        st.session_state["mss_last_update"] = datetime.now().strftime("%H:%M:%S")

trades_df = update_active_trades_status()
scan_results = st.session_state.get("mss_scan_results", [])
regime = st.session_state.get("mss_market_regime")

tab1, tab2, tab3 = st.tabs([
    "1️⃣ فرص سيولة الأمس (PDL/PDH)",
    "2️⃣ متابعة الصفقات النشطة والمعلّقة",
    "3️⃣ التقرير الأسبوعي والمقارنات",
])

with tab1:
    if regime:
        gex = regime["gex"]
        walls = f" | Put Wall: {gex['put_wall']:.0f} / Call Wall: {gex['call_wall']:.0f}" if gex.get("call_wall") and gex.get("put_wall") else ""
        st.markdown(
            f"""
            <div class="regime-card">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:6px;">
                    <strong>🧭 حالة السوق العامة: <span class="{regime['verdict_cls']}">{regime['verdict']}</span></strong>
                    <span class="pill-purple">ترجيح الشراء: {regime['buy_pct']}%</span>
                </div>
                <div style="font-size:0.9rem; color:#cbd5e1;">
                    <b>SPY:</b> {regime['spy_price']:.2f} ({regime['spy_lbl']}) &nbsp;|&nbsp;
                    <b>QQQ:</b> {regime['qqq_price']:.2f} ({regime['qqq_lbl']}) &nbsp;|&nbsp;
                    <b>VIX:</b> {regime['vix_lbl']} &nbsp;|&nbsp;
                    <b>SPY GEX:</b> {gex['label']}{walls}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    valid_list = [r for r in scan_results if r["setup_valid"]]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("الأسهم المفحوصة", len(tickers))
    c2.metric("فرص مكتملة الشروط", len(valid_list))
    c3.metric("شراء (PDL) / بيع (PDH)", f"{sum(1 for r in valid_list if r['direction']=='شراء')} 🟢 / {sum(1 for r in valid_list if r['direction']=='بيع')} 🔴")
    c4.metric("آخر تحديث", st.session_state.get("mss_last_update", "-"))

    show_only_valid = st.checkbox("إظهار الفرص المكتملة الشروط فقط", value=False)
    rows_to_show = valid_list if show_only_valid else scan_results

    if not rows_to_show:
        st.info("لا توجد فرص سحب PDL أو PDH مرصودة حالياً ضمن الإعدادات.")
    else:
        for r in rows_to_show:
            with st.container(border=True):
                cols = st.columns(5)
                with cols[0]:
                    dir_pill = "<span class='pill-green'>شراء (PDL)</span>" if r["direction"] == "شراء" else "<span class='pill-red'>بيع (PDH)</span>"
                    st.markdown(f"### {r['symbol']} {dir_pill}", unsafe_allow_html=True)
                    st.caption(f"السعر: **${r['price']}**")
                    if r["signal_active"]:
                        st.markdown("<span class='pill-green'>🚀 داخل FVG الآن</span>", unsafe_allow_html=True)
                    elif r["near_fvg"]:
                        st.markdown("<span class='pill-gold'>🔔 قرب FVG</span>", unsafe_allow_html=True)
                    if r["in_killzone"]:
                        st.markdown("<span class='pill-purple'>🔥 NY Open Killzone</span>", unsafe_allow_html=True)
                with cols[1]:
                    pill_cls = "pill-green" if r["score"] >= 80 else ("pill-gold" if r["score"] >= 65 else "pill-red")
                    align_lbl = classify_market_alignment(r["direction"], regime)
                    st.markdown(
                        f"<span class='{pill_cls}'>قوة الصفقة: {r['score']}% ({r['grade']})</span><br>"
                        f"<small>{align_lbl} | PDL: ${r['pdl']} | PDH: ${r['pdh']}</small>",
                        unsafe_allow_html=True,
                    )
                    st.progress(r["score"] / 100)
                    st.caption(" | ".join(r["reasons"]))
                with cols[2]:
                    liq_lbl = "سحب PDL" if r["direction"] == "شراء" else "سحب PDH"
                    b1 = f"<span class='{'pill-green' if r['swept_liq'] else 'pill-neutral'}'>{liq_lbl}</span>"
                    b2 = f"<span class='{'pill-green' if r['mss_confirmed'] else 'pill-neutral'}'>كسر MSS</span>"
                    b3 = f"<span class='{'pill-green' if r['in_fvg'] else 'pill-neutral'}'>ملامسة FVG</span>"
                    st.markdown(f"**مراحل النموذج ({entry_tf}):**<br>{b1} {b2} {b3}", unsafe_allow_html=True)
                    st.caption(f"FVG: {r['fvg_zone']}")
                with cols[3]:
                    if r["stop_loss"] is not None:
                        tgt_name = "PDH" if r["direction"] == "شراء" else "PDL"
                        st.markdown(
                            f"دخول: **${r['entry']}** | ستوب: **${r['stop_loss']}**<br>"
                            f"الهدف ({tgt_name}): **${r['target']}**<br>"
                            f"العائد/المخاطرة: **1:{r['rr_ratio']}**",
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f"الهدف: **${r['target']}**<br>"
                            f"<small>⏳ بانتظار اكتمال MSS و FVG</small>",
                            unsafe_allow_html=True,
                        )
                with cols[4]:
                    if r["stop_loss"] is not None:
                        if st.button("➕ متابعة الصفقة", key=f"open_{r['symbol']}_{r['direction']}", use_container_width=True):
                            add_trade(
                                r["symbol"], r["direction"],
                                classify_market_alignment(r["direction"], regime),
                                r["killzone_lbl"], r["htf_aligned"],
                                r["pdl"], r["pdh"], r["fvg_zone"], r["score"],
                                r["entry"], r["stop_loss"], r["target"], r["rr_ratio"],
                                initial_status=("نشطة" if r["in_fvg"] else "بانتظار الدخول ⏳"),
                            )
                            st.success(f"تمت إضافة {r['symbol']} ({r['direction']})")
                            st.rerun()

with tab2:
    live_df = trades_df[trades_df["status"].isin(["نشطة", "بانتظار الدخول ⏳"])]
    if live_df.empty:
        st.info("لا توجد صفقات نشطة أو بانتظار الدخول حالياً.")
    else:
        for _, row in live_df.iterrows():
            live_p = get_live_price(row["symbol"]) or float(row["entry"])
            entry = float(row["entry"])
            sl = float(row["stop_loss"])
            target = float(row["target"])
            direction = str(row["direction"]) or "شراء"
            pnl = round((((live_p - entry) / entry) if direction == "شراء" else ((entry - live_p) / entry)) * 100, 2)

            with st.container(border=True):
                c_a, c_b, c_c, c_d = st.columns(4)
                with c_a:
                    st.markdown(f"### {row['symbol']} ({direction})")
                    st.caption(f"الحالة: **{row['status']}** | قوة: **{row['score']}%** | {row['market_align']}")
                    st.caption(f"الفتح: {row['open_time']}")
                with c_b:
                    st.markdown(
                        f"السعر الآن: **${live_p}** ({pnl:+.2f}%)<br>"
                        f"الدخول: **${entry}** | الستوب: **${sl}**",
                        unsafe_allow_html=True,
                    )
                with c_c:
                    denom = max(abs(target - sl), 0.01)
                    prog = (live_p - sl) / denom if direction == "شراء" else (sl - live_p) / denom
                    st.markdown(f"الهدف: **${target}**")
                    st.progress(min(max(prog, 0.0), 1.0), text="التقدم نحو الهدف")
                with c_d:
                    if st.button("إغلاق يدوي 🔒", key=f"close_{row['id']}", use_container_width=True):
                        all_df = load_trades()
                        all_df.loc[all_df["id"] == row["id"], ["status", "exit_price", "close_time", "pnl_pct"]] = [
                            "إغلاق يدوي", live_p, datetime.now().strftime("%Y-%m-%d %H:%M"), pnl,
                        ]
                        save_trades(all_df)
                        st.rerun()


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
        rows.append({
            title: lbl, "المغلقة": tot, "الرابحة": wins,
            "نسبة النجاح": f"{wr:.1f}%", "صافي العائد": f"{pnl:+.2f}%",
        })
    return pd.DataFrame(rows).sort_values(by="المغلقة", ascending=False)


with tab3:
    if trades_df.empty:
        st.info("سجل الصفقات فارغ حالياً.")
    else:
        trades_df["open_dt"] = pd.to_datetime(trades_df["open_time"], errors="coerce")
        week_df = trades_df[trades_df["open_dt"] >= (datetime.now() - timedelta(days=7))].copy()
        non_closed = {"نشطة", "بانتظار الدخول ⏳", "ملغاة (فاتت) ⚪"}
        closed_w = week_df[~week_df["status"].isin(non_closed)].copy()

        pending_cnt = int((week_df["status"] == "بانتظار الدخول ⏳").sum())
        active_cnt = int((week_df["status"] == "نشطة").sum())
        missed_cnt = int((week_df["status"] == "ملغاة (فاتت) ⚪").sum())

        wins_w = closed_w[closed_w["pnl_pct"] > 0]
        win_rate_w = (len(wins_w) / len(closed_w) * 100.0) if len(closed_w) > 0 else 0.0
        pnl_w = float(closed_w["pnl_pct"].sum()) if len(closed_w) > 0 else 0.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("صفقات آخر 7 أيام", len(week_df))
        m2.metric("المغلقة الفعلية", len(closed_w))
        m3.metric("نسبة النجاح الأسبوعية", f"{win_rate_w:.1f}%")
        m4.metric("صافي عائد الأسبوع (%)", f"{pnl_w:+.2f}%")
        st.caption(f"⏳ بانتظار الدخول: {pending_cnt}  |  🟢 نشطة حالياً: {active_cnt}  |  ⚪ ملغاة (فاتت): {missed_cnt}")

        if not closed_w.empty:
            c_t1, c_t2 = st.columns(2)
            with c_t1:
                st.subheader("🧭 مع الاتجاه vs عكس الاتجاه")
                st.dataframe(_build_breakdown(closed_w, "market_align", "التوافق مع السوق"), use_container_width=True, hide_index=True)
            with c_t2:
                st.subheader("⭐ مقارنة التقييم (A+ مقابل B)")
                closed_w["grade_bucket"] = closed_w["score"].apply(
                    lambda s: "A+ (80%+)" if int(s) >= 80 else ("B (65-79%)" if int(s) >= 65 else "C (<65%)")
                )
                st.dataframe(_build_breakdown(closed_w, "grade_bucket", "التقييم"), use_container_width=True, hide_index=True)

            c_t3, c_t4 = st.columns(2)
            with c_t3:
                st.subheader("🎯 شراء (PDL) مقابل بيع (PDH)")
                st.dataframe(_build_breakdown(closed_w, "direction", "الاتجاه"), use_container_width=True, hide_index=True)
            with c_t4:
                st.subheader("🔥 تأثير توقيت NY Open Killzone")
                st.dataframe(_build_breakdown(closed_w, "killzone_ok", "NY Killzone"), use_container_width=True, hide_index=True)

        st.subheader("📋 سجل صفقات نموذج (PDL/PDH + MSS + FVG)")
        edited_df = st.data_editor(
            trades_df.drop(columns=["open_dt"], errors="ignore").sort_values(by="id", ascending=False),
            use_container_width=True,
            hide_index=True,
            disabled=[c for c in TRADE_COLUMNS if c != "notes"],
            key="mss_journal_editor",
        )
        if st.button("💾 حفظ الملاحظات"):
            save_trades(edited_df)
            st.success("تم حفظ ملاحظاتك في السجل.")

if auto_refresh:
    time.sleep(60)
    st.rerun()
