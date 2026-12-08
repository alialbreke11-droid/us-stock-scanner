import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

# ==============================================================================
# إعداد الصفحة والتصميم الداكن المتوافق مع الجوال
# ==============================================================================
st.set_page_config(
    page_title="منصة الأسهم الأمريكية | Order Block & MTF + MSS",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

TRADES_FILE = "trades_history.csv"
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

st.title("📈 منصة الأسهم الأمريكية (قياس النجاح الأسبوعي + MSS)")


import base64
import io
import json
import urllib.request

GITHUB_REPO_DEFAULT = "alialbreke11-droid/us-stock-scanner"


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
    for col in ("symbol", "open_time", "close_time", "ob_zone", "status", "notes"):
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)
    for col in ("entry", "stop_loss", "target_1", "target_2", "exit_price", "pnl_pct"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    return df[TRADE_COLUMNS]


def save_trades(df: pd.DataFrame) -> None:
    df.to_csv(TRADES_FILE, index=False)
    _gh_write_csv(df, TRADES_FILE)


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
    st.header("⚙️ إعدادات الأسهم الأمريكية")

    default_tickers = "NVDA, AAPL, TSLA, MSFT, AMZN, META, GOOGL, AMD, RDDT, XOM, SPY, QQQ"
    tickers_input = st.text_area(
        "قائمة الأسهم (افصل بينها بفاصلة)",
        value=default_tickers,
        height=100,
    )
    tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]

    ob_timeframe = st.selectbox("1️⃣ فريم تحديد الـ Order Block", options=["1h", "4h"], index=0)
    sweep_lookback = st.slider("شموع فحص سحب السيولة", min_value=3, max_value=30, value=10)
    require_htf_filter = st.checkbox("2️⃣ اشتراط إيجابية 1H أو 30m كفلتر", value=False)
    require_mss_5m = st.checkbox("اشتراط تغيير الهيكل اللحظي (MSS 5m)", value=True)
    min_score = st.slider("الحد الأدنى لقوة الصفقة (%)", min_value=40, max_value=95, value=65, step=5)

    sl_buffer_pct = st.number_input("3️⃣ هامش أمان الوقف أسفل OB (%)", min_value=0.0, max_value=2.0, value=0.2, step=0.1)
    rr1 = st.number_input("الهدف الأول (قياس النجاح)", min_value=1.0, max_value=5.0, value=2.0, step=0.5)
    rr2 = st.number_input("الهدف الثاني (المرجعي)", min_value=1.5, max_value=10.0, value=3.0, step=0.5)

    auto_open_trades = st.checkbox("تسجيل الصفقات المطابقة تلقائياً", value=True)
    auto_refresh = st.checkbox("تحديث تلقائي كل 60 ثانية", value=False)
    _tok, _ = _get_gh_config()
    if _tok:
        st.success("🟢 الحفظ الدائم في GitHub مفعّل")
    else:
        st.warning("🟡 الحفظ مؤقت — أضف GITHUB_TOKEN في Secrets")
    run_scan = st.button("🔍 تحديث وفحص الآن", type="primary", use_container_width=True)


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    if df.empty:
        return df
    return df.resample(rule).agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna()


def fetch_multi_timeframe_data(symbol: str) -> dict[str, pd.DataFrame]:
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
    }


def get_live_price(symbol: str) -> float | None:
    try:
        df = yf.Ticker(symbol).history(period="1d", interval="1m")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if not df.empty:
            return round(float(df["Close"].iloc[-1]), 2)
    except Exception:
        pass
    return None


def is_candle_positive(df: pd.DataFrame) -> bool:
    if df is None or len(df) < 2:
        return False
    return float(df["Close"].iloc[-1]) > float(df["Close"].iloc[-2])


def has_intraday_mss(df_5m: pd.DataFrame, lookback: int = 6) -> bool:
    """تأكيد تغيير الهيكل اللحظي (MSS): إغلاق شمعة 5m الحالية أعلى من قمة آخر 6 شموع."""
    if df_5m is None or len(df_5m) < lookback + 2:
        return False
    prior_high = float(df_5m["High"].iloc[-(lookback + 1) : -1].max())
    return float(df_5m["Close"].iloc[-1]) > prior_high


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
        prior_low = float(recent["Low"].iloc[i - liquidity_lookback : i].min())

        swept_liquidity = c1_low < prior_low
        c2_bullish = float(recent["Close"].iloc[i + 1]) > float(recent["Open"].iloc[i + 1])
        c3_low = float(recent["Low"].iloc[i + 2])
        c3_no_touch_fvg = c3_low > c1_high

        if swept_liquidity and c2_bullish and c3_no_touch_fvg:
            subsequent = recent.iloc[i + 3 :]
            if not subsequent.empty and (subsequent["Close"] < c1_low).any():
                continue

            prior_touches = 0
            if len(subsequent) > 1:
                prior_touches = int((subsequent.iloc[:-1]["Low"] <= c1_high).sum())

            fvg_pct = round(((c3_low - c1_high) / c1_high) * 100, 2)
            vol_ratio = round(c1_vol / avg_vol, 2)
            in_ob = (c1_low * 0.997) <= current_price <= (c1_high * 1.004)
            near_ob_alert = (not in_ob) and (c1_high < current_price <= c1_high * 1.015)

            return {
                "in_ob": in_ob,
                "near_ob_alert": near_ob_alert,
                "ob_low": c1_low,
                "ob_high": c1_high,
                "fvg_pct": fvg_pct,
                "vol_ratio": vol_ratio,
                "fresh_touch": prior_touches == 0,
            }

    return empty_res


def calculate_trade_strength(ob_info: dict, tf_status: dict, mss_5m: bool, risk_pct: float) -> tuple[int, str, list[str]]:
    score = 0
    reasons = []

    if ob_info["in_ob"]:
        score += 20
        reasons.append("✅ داخل منطقة OB")
    elif ob_info["near_ob_alert"]:
        score += 10
        reasons.append("🔔 قريب من الحد العلوي للـ OB (مراقبة)")

    if ob_info["fresh_touch"]:
        score += 15
        reasons.append("✅ أول اختبار للمنطقة (Fresh)")
    elif ob_info["ob_low"] is not None:
        score += 5
        reasons.append("⚠️ منطقة مُختبرة سابقاً")

    if ob_info["vol_ratio"] >= 1.3:
        score += 15
        reasons.append(f"✅ فوليوم سحب عالٍ ({ob_info['vol_ratio']}x)")
    elif ob_info["vol_ratio"] >= 0.9:
        score += 8
        reasons.append(f"• فوليوم متوسط ({ob_info['vol_ratio']}x)")

    if ob_info["fvg_pct"] >= 0.35:
        score += 15
        reasons.append(f"✅ FVG قوي ({ob_info['fvg_pct']}%)")
    elif ob_info["fvg_pct"] > 0:
        score += 8
        reasons.append(f"• FVG ضيق ({ob_info['fvg_pct']}%)")

    htf_hits = sum(tf_status[tf] for tf in ["4h", "1h", "30m"])
    score += htf_hits * 5
    if tf_status["1h"] or tf_status["30m"]:
        reasons.append(f"✅ فلتر 1H/30m إيجابي ({htf_hits}/3)")
    else:
        reasons.append("⚠️ الفلتر الأكبر محايد")

    if tf_status["5m"] and tf_status["3m"] and tf_status["1m"]:
        score += 10
        reasons.append("✅ زناد 5m+3m+1m مؤكد")
    elif tf_status["3m"] and tf_status["1m"]:
        score += 5
        reasons.append("• بداية ارتداد 3m+1m (بانتظار 5m)")

    if mss_5m:
        score += 10
        reasons.append("✅ كسر هيكل لحظي MSS 5m")

    if risk_pct > 2.5:
        score = max(score - 10, 0)
        reasons.append("⚠️ حجم الوقف كبير")

    score = min(score, 100)
    grade = "A+" if score >= 80 else ("B" if score >= 65 else "C")
    return score, grade, reasons


def scan_symbol(symbol: str) -> dict | None:
    try:
        tf_data = fetch_multi_timeframe_data(symbol)
        df_1m = tf_data["1m"]
        if df_1m.empty:
            return None

        entry_price = round(float(df_1m["Close"].iloc[-1]), 2)
        tf_order = ["4h", "1h", "30m", "15m", "5m", "3m", "1m"]
        tf_status = {tf: is_candle_positive(tf_data[tf]) for tf in tf_order}
        mss_5m = has_intraday_mss(tf_data["5m"], lookback=6)

        ob_info = detect_order_block_with_details(tf_data[ob_timeframe], liquidity_lookback=sweep_lookback)
        ob_low, ob_high = ob_info["ob_low"], ob_info["ob_high"]

        stop_loss = round(ob_low * (1 - sl_buffer_pct / 100.0), 2) if ob_low else round(entry_price * 0.985, 2)
        risk = max(entry_price - stop_loss, 0.01)
        risk_pct = round((risk / entry_price) * 100, 2)
        target_1 = round(entry_price + risk * rr1, 2)
        target_2 = round(entry_price + risk * rr2, 2)

        score, grade, reasons = calculate_trade_strength(ob_info, tf_status, mss_5m, risk_pct)

        htf_ok = (tf_status["1h"] or tf_status["30m"]) if require_htf_filter else True
        mss_ok = mss_5m if require_mss_5m else True
        trigger_ok = tf_status["5m"] and tf_status["3m"] and tf_status["1m"]
        signal_active = ob_info["in_ob"] and htf_ok and mss_ok and trigger_ok and (score >= min_score)

        ob_str = f"{ob_low:.2f} - {ob_high:.2f}" if ob_low and ob_high else "-"

        return {
            "symbol": symbol,
            "price": entry_price,
            "signal_active": signal_active,
            "in_ob": ob_info["in_ob"],
            "near_ob_alert": ob_info["near_ob_alert"],
            "mss_5m": mss_5m,
            "ob_zone": ob_str,
            "score": score,
            "grade": grade,
            "reasons": reasons,
            "tf_status": tf_status,
            "entry": entry_price,
            "stop_loss": stop_loss,
            "risk_pct": risk_pct,
            "target_1": target_1,
            "target_2": target_2,
        }
    except Exception:
        return None


def update_active_trades_status() -> pd.DataFrame:
    df = load_trades()
    if df.empty:
        return df

    active_mask = df["status"] == "نشطة"
    if not active_mask.any():
        return df

    changed = False
    for idx in df[active_mask].index:
        sym = df.at[idx, "symbol"]
        live_price = get_live_price(sym)
        if live_price is None:
            continue

        entry = float(df.at[idx, "entry"])
        sl = float(df.at[idx, "stop_loss"])
        target_1 = float(df.at[idx, "target_1"])

        df.at[idx, "pnl_pct"] = round(((live_price - entry) / entry) * 100, 2)

        if live_price <= sl:
            df.at[idx, "status"] = "ضرب الوقف ❌"
            df.at[idx, "exit_price"] = sl
            df.at[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            df.at[idx, "pnl_pct"] = round(((sl - entry) / entry) * 100, 2)
            changed = True
        elif live_price >= target_1:
            df.at[idx, "status"] = "تحقق الهدف 1 ✅"
            df.at[idx, "exit_price"] = target_1
            df.at[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            df.at[idx, "pnl_pct"] = round(((target_1 - entry) / entry) * 100, 2)
            changed = True

    if changed:
        save_trades(df)
    return df


if run_scan or auto_refresh or "scan_results" not in st.session_state:
    with st.spinner("⚡ جاري فحص الأسهم الأمريكية بالتوازي..."):
        with ThreadPoolExecutor(max_workers=6) as ex:
            raw_results = list(ex.map(scan_symbol, tickers))
        scan_list = [r for r in raw_results if r is not None]
        scan_list.sort(key=lambda x: x["score"], reverse=True)
        if auto_open_trades:
            for r in scan_list:
                if r["signal_active"]:
                    add_trade(
                        r["symbol"], r["ob_zone"], r["score"], r["entry"], r["stop_loss"], r["target_1"], r["target_2"]
                    )
        st.session_state["scan_results"] = scan_list
        st.session_state["last_update"] = datetime.now().strftime("%H:%M:%S")

trades_df = update_active_trades_status()
scan_results = st.session_state.get("scan_results", [])

tab1, tab2, tab3 = st.tabs([
    "1️⃣ شاشة الإشارات وقوة المنطقة",
    "2️⃣ متابعة الصفقات النشطة",
    "3️⃣ التقرير الأسبوعي والسجل",
])

with tab1:
    signals_list = [r for r in scan_results if r["signal_active"]]
    c1, c2, c3 = st.columns(3)
    c1.metric("الأسهم المفحوصة", len(scan_results))
    c2.metric("إشارات دخول جاهزة الآن", len(signals_list))
    c3.metric("آخر تحديث", st.session_state.get("last_update", "-"))

    show_only_signals = st.checkbox("إظهار الأسهم التي أعطت إشارة دخول فقط", value=False)
    rows_to_show = signals_list if show_only_signals else scan_results

    if not rows_to_show:
        st.info("لا توجد إشارات دخول مطابقة حالياً.")
    else:
        for r in rows_to_show:
            with st.container(border=True):
                cols = st.columns(5)
                with cols[0]:
                    st.markdown(f"### {r['symbol']}")
                    st.caption(f"السعر: **${r['price']}**")
                    if r["signal_active"]:
                        st.markdown("<span class='pill-green'>🚀 إشارة دخول</span>", unsafe_allow_html=True)
                    elif r["near_ob_alert"]:
                        st.markdown("<span class='pill-gold'>🔔 قرب OB</span>", unsafe_allow_html=True)
                with cols[1]:
                    pill_cls = "pill-green" if r["score"] >= 80 else ("pill-gold" if r["score"] >= 65 else "pill-red")
                    st.markdown(
                        f"<span class='{pill_cls}'>قوة الصفقة: {r['score']}% ({r['grade']})</span><br>"
                        f"<small>OB ({ob_timeframe}): {r['ob_zone']}</small>",
                        unsafe_allow_html=True,
                    )
                    st.progress(r["score"] / 100)
                    st.caption(" | ".join(r["reasons"]))
                with cols[2]:
                    tf_html = " ".join(
                        f"<span class='{'pill-green' if ok else 'pill-red'}'>{tf}</span>"
                        for tf, ok in r["tf_status"].items()
                    )
                    mss_badge = f"<span class='{'pill-green' if r['mss_5m'] else 'pill-neutral'}'>MSS 5m</span>"
                    st.markdown(f"**الفريمات + تغيير الهيكل:**<br>{tf_html} {mss_badge}", unsafe_allow_html=True)
                with cols[3]:
                    st.markdown(
                        f"دخول: **${r['entry']}** | وقف: **${r['stop_loss']}** ({r['risk_pct']}%)<br>"
                        f"هدف 1 (النجاح): **${r['target_1']}** | هدف 2: **${r['target_2']}**",
                        unsafe_allow_html=True,
                    )
                with cols[4]:
                    if st.button("➕ متابعة الصفقة", key=f"open_{r['symbol']}", use_container_width=True):
                        add_trade(
                            r["symbol"], r["ob_zone"], r["score"], r["entry"], r["stop_loss"], r["target_1"], r["target_2"]
                        )
                        st.success(f"تمت إضافة {r['symbol']} للمتابعة")
                        st.rerun()

with tab2:
    active_df = trades_df[trades_df["status"] == "نشطة"]
    if active_df.empty:
        st.info("لا توجد صفقات نشطة قيد المتابعة حالياً.")
    else:
        for _, row in active_df.iterrows():
            live_p = get_live_price(row["symbol"]) or float(row["entry"])
            entry = float(row["entry"])
            sl = float(row["stop_loss"])
            t1 = float(row["target_1"])
            pnl = round(((live_p - entry) / entry) * 100, 2)

            with st.container(border=True):
                c_a, c_b, c_c, c_d = st.columns(4)
                with c_a:
                    st.markdown(f"### {row['symbol']}")
                    st.caption(f"الحالة: **{row['status']}**")
                    st.caption(f"قوة: **{row['score']}%** | الفتح: {row['open_time']}")
                with c_b:
                    st.markdown(
                        f"السعر الحالي: **${live_p}** ({pnl:+.2f}%)<br>"
                        f"سعر الدخول: **${entry}** | الوقف: **${sl}**",
                        unsafe_allow_html=True,
                    )
                with c_c:
                    progress_val = min(max((live_p - sl) / max(t1 - sl, 0.01), 0.0), 1.0)
                    st.markdown(f"هدف القياس (الهدف 1): **${t1}**")
                    st.progress(progress_val, text="التقدم نحو الهدف الأول")
                with c_d:
                    if st.button("إغلاق يدوي 🔒", key=f"close_{row['id']}", use_container_width=True):
                        all_df = load_trades()
                        all_df.loc[all_df["id"] == row["id"], ["status", "exit_price", "close_time", "pnl_pct"]] = [
                            "إغلاق يدوي",
                            live_p,
                            datetime.now().strftime("%Y-%m-%d %H:%M"),
                            pnl,
                        ]
                        save_trades(all_df)
                        st.rerun()

with tab3:
    if trades_df.empty:
        st.info("سجل الصفقات فارغ حالياً.")
    else:
        closed_df = trades_df[trades_df["status"] != "نشطة"].copy()
        closed_df["open_dt"] = pd.to_datetime(closed_df["open_time"], errors="coerce")
        week_ago = datetime.now() - timedelta(days=7)
        weekly_closed = closed_df[closed_df["open_dt"] >= week_ago]

        wins_all = closed_df[closed_df["pnl_pct"] > 0]
        win_rate_all = round((len(wins_all) / len(closed_df)) * 100, 1) if len(closed_df) > 0 else 0.0

        wins_week = weekly_closed[weekly_closed["pnl_pct"] > 0]
        win_rate_week = round((len(wins_week) / len(weekly_closed)) * 100, 1) if len(weekly_closed) > 0 else 0.0
        pnl_week = round(weekly_closed["pnl_pct"].sum(), 2) if len(weekly_closed) > 0 else 0.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("صفقات آخر 7 أيام", len(weekly_closed))
        m2.metric("نسبة النجاح الأسبوعية", f"{win_rate_week}%")
        m3.metric("عائد الأسبوع (%)", f"{pnl_week:+.2f}%")
        m4.metric("نسبة النجاح الإجمالية", f"{win_rate_all}%")

        st.subheader("📋 سجل الصفقات الكامل (للمراجعة والتطوير)")
        edited_df = st.data_editor(
            trades_df,
            use_container_width=True,
            hide_index=True,
            disabled=[
                "id", "symbol", "open_time", "close_time", "score", "entry", "stop_loss", "target_1", "target_2", "exit_price", "status", "pnl_pct"
            ],
            key="journal_editor",
        )
        if st.button("💾 حفظ الملاحظات"):
            save_trades(edited_df)
            st.success("تم حفظ ملاحظاتك في السجل.")

        csv_bytes = edited_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "⬇️ تحميل السجل الأسبوعي (CSV)",
            data=csv_bytes,
            file_name="trades_history.csv",
            mime="text/csv",
        )

if auto_refresh:
    time.sleep(60)
    st.rerun()
