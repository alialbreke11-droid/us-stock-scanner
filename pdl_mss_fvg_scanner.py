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
    page_title="ماسح سيولة الأمس (PDL + MSS + FVG) | الأسهم الأمريكية",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)

TRADES_FILE = "pdl_mss_fvg_trades.csv"
TRADE_COLUMNS = [
    "id",
    "symbol",
    "open_time",
    "close_time",
    "pdl",
    "pdh",
    "fvg_zone",
    "entry",
    "stop_loss",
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

st.title("🎯 ماسح سيولة الأمس (PDL + MSS + FVG) — الأسهم الأمريكية")


# ==============================================================================
# إدارة حفظ الصفقات في ملف CSV للمراجعة الأسبوعية
# ==============================================================================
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


def add_trade(
    symbol: str, pdl: float, pdh: float, fvg_zone: str, entry: float, sl: float, target_pdh: float, rr: float
) -> None:
    df = load_trades()
    active_same = df[(df["symbol"] == symbol) & (df["status"] == "نشطة")]
    if not active_same.empty:
        return
    new_row = {
        "id": int(time.time() * 1000),
        "symbol": symbol,
        "open_time": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "close_time": "",
        "pdl": pdl,
        "pdh": pdh,
        "fvg_zone": fvg_zone,
        "entry": entry,
        "stop_loss": sl,
        "target_pdh": target_pdh,
        "rr_ratio": rr,
        "exit_price": np.nan,
        "status": "نشطة",
        "pnl_pct": 0.0,
        "notes": "",
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    save_trades(df)


# ==============================================================================
# الشريط الجانبي للإعدادات
# ==============================================================================
with st.sidebar:
    st.header("⚙️ إعدادات نموذج سيولة الأمس")

    default_tickers = "NVDA, AAPL, TSLA, MSFT, AMZN, META, GOOGL, AMD, RDDT, XOM, SPY, QQQ"
    tickers_input = st.text_area(
        "قائمة الأسهم الأمريكية",
        value=default_tickers,
        height=100,
    )
    tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]

    entry_tf = st.selectbox("فريم التنفيذ (MSS + FVG)", options=["15m", "5m"], index=0)
    sl_buffer_pct = st.number_input("هامش أمان الستوب أسفل FVG (%)", min_value=0.0, max_value=1.5, value=0.15, step=0.05)
    min_rr = st.number_input("الحد الأدنى لنسبة العائد للمخاطرة (R:R)", min_value=1.0, max_value=5.0, value=1.5, step=0.5)

    auto_open_trades = st.checkbox("تسجيل الصفقات المطابقة تلقائياً", value=True)
    auto_refresh = st.checkbox("تحديث تلقائي كل 60 ثانية", value=False)
    run_scan = st.button("🔍 فحص الفرص الآن", type="primary", use_container_width=True)


# ==============================================================================
# دوال التحليل: قمة/قاع الأمس + سحب السيولة + MSS + FVG
# ==============================================================================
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


def analyze_pdl_mss_fvg(symbol: str) -> dict | None:
    try:
        tk = yf.Ticker(symbol)
        df_1d = tk.history(period="10d", interval="1d")
        df_tf = tk.history(period="5d", interval=entry_tf)

        for d in (df_1d, df_tf):
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)

        if len(df_1d) < 2 or len(df_tf) < 25:
            return None

        # قمة وقاع الأمس من الفريم اليومي
        yesterday = df_1d.iloc[-2]
        pdh = round(float(yesterday["High"]), 2)
        pdl = round(float(yesterday["Low"]), 2)

        recent = df_tf.tail(32).copy()
        current_price = round(float(recent["Close"].iloc[-1]), 2)

        # 1. التحقق من سحب السيولة أسفل قاع الأمس (PDL)
        sweep_indices = [i for i in range(3, len(recent) - 3) if float(recent["Low"].iloc[i]) < pdl]
        swept_pdl = len(sweep_indices) > 0

        mss_confirmed = False
        fvg_low, fvg_high = None, None
        in_fvg = False
        near_fvg = False

        if swept_pdl:
            sweep_idx = sweep_indices[-1]
            # أعلى قمة فرعية قبل السحب مباشرة (مرجع MSS)
            lookback_start = max(0, sweep_idx - 8)
            swing_high = float(recent["High"].iloc[lookback_start:sweep_idx].max())

            # 2. التحقق من كسر القمة الفرعية (MSS) بعد السحب
            post_sweep = recent.iloc[sweep_idx + 1 :]
            mss_bars = post_sweep[post_sweep["Close"] > swing_high]
            if not mss_bars.empty:
                mss_confirmed = True

            # 3. البحث عن آخر فجوة قيمة عادلة صعودية (FVG) في موجة الصعود بعد السحب
            for k in range(len(recent) - 3, sweep_idx - 1, -1):
                c1_high = float(recent["High"].iloc[k])
                c2_bullish = float(recent["Close"].iloc[k + 1]) > float(recent["Open"].iloc[k + 1])
                c3_low = float(recent["Low"].iloc[k + 2])
                if c2_bullish and c3_low > c1_high:
                    fvg_low = round(c1_high, 2)
                    fvg_high = round(c3_low, 2)
                    break

        if fvg_low is not None and fvg_high is not None:
            in_fvg = (fvg_low * 0.998) <= current_price <= (fvg_high * 1.003)
            near_fvg = (not in_fvg) and (fvg_high < current_price <= fvg_high * 1.01)
            stop_loss = round(fvg_low * (1 - sl_buffer_pct / 100.0), 2)
        else:
            stop_loss = round(pdl * (1 - sl_buffer_pct / 100.0), 2)

        entry_price = current_price
        risk = max(entry_price - stop_loss, 0.01)
        reward = max(pdh - entry_price, 0.0)
        rr_ratio = round(reward / risk, 2)

        signal_active = swept_pdl and mss_confirmed and (fvg_low is not None) and in_fvg and (rr_ratio >= min_rr)
        fvg_str = f"{fvg_low:.2f} - {fvg_high:.2f}" if fvg_low and fvg_high else "-"

        return {
            "symbol": symbol,
            "price": current_price,
            "pdl": pdl,
            "pdh": pdh,
            "swept_pdl": swept_pdl,
            "mss_confirmed": mss_confirmed,
            "fvg_zone": fvg_str,
            "in_fvg": in_fvg,
            "near_fvg": near_fvg,
            "entry": entry_price,
            "stop_loss": stop_loss,
            "target_pdh": pdh,
            "rr_ratio": rr_ratio,
            "signal_active": signal_active,
        }
    except Exception:
        return None


def update_active_trades_status() -> pd.DataFrame:
    """متابعة الصفقة حتى تحقق قمة الأمس (PDH ✅) أو تضرب الستوب (❌)."""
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
        target_pdh = float(df.at[idx, "target_pdh"])

        df.at[idx, "pnl_pct"] = round(((live_price - entry) / entry) * 100, 2)

        if live_price <= sl:
            df.at[idx, "status"] = "ضرب الستوب ❌"
            df.at[idx, "exit_price"] = sl
            df.at[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            df.at[idx, "pnl_pct"] = round(((sl - entry) / entry) * 100, 2)
            changed = True
        elif live_price >= target_pdh:
            df.at[idx, "status"] = "تحقق الهدف (قمة الأمس) ✅"
            df.at[idx, "exit_price"] = target_pdh
            df.at[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            df.at[idx, "pnl_pct"] = round(((target_pdh - entry) / entry) * 100, 2)
            changed = True

    if changed:
        save_trades(df)
    return df


# ==============================================================================
# تشغيل الفحص بالتوازي
# ==============================================================================
if run_scan or auto_refresh or "mss_scan_results" not in st.session_state:
    with st.spinner("⚡ جاري فحص سحب قاع الأمس ونموذج MSS + FVG..."):
        with ThreadPoolExecutor(max_workers=6) as ex:
            raw_results = list(ex.map(analyze_pdl_mss_fvg, tickers))
        scan_list = [r for r in raw_results if r is not None]
        scan_list.sort(key=lambda x: (x["signal_active"], x["mss_confirmed"], x["swept_pdl"]), reverse=True)
        if auto_open_trades:
            for r in scan_list:
                if r["signal_active"]:
                    add_trade(
                        r["symbol"], r["pdl"], r["pdh"], r["fvg_zone"],
                        r["entry"], r["stop_loss"], r["target_pdh"], r["rr_ratio"]
                    )
        st.session_state["mss_scan_results"] = scan_list
        st.session_state["mss_last_update"] = datetime.now().strftime("%H:%M:%S")

trades_df = update_active_trades_status()
scan_results = st.session_state.get("mss_scan_results", [])

# ==============================================================================
# الشاشات الثلاث
# ==============================================================================
tab1, tab2, tab3 = st.tabs([
    "1️⃣ فرص سيولة الأمس (MSS + FVG)",
    "2️⃣ متابعة الصفقات النشطة",
    "3️⃣ التقرير الأسبوعي والسجل",
])

with tab1:
    signals_list = [r for r in scan_results if r["signal_active"]]
    c1, c2, c3 = st.columns(3)
    c1.metric("الأسهم المفحوصة", len(scan_results))
    c2.metric("فرص مكتملة الشروط الآن", len(signals_list))
    c3.metric("آخر تحديث", st.session_state.get("mss_last_update", "-"))

    show_only_signals = st.checkbox("إظهار الأسهم المكتملة الشروط فقط", value=False)
    rows_to_show = signals_list if show_only_signals else scan_results

    if not rows_to_show:
        st.info("لا توجد فرص مكتملة لنموذج (PDL + MSS + FVG) حالياً.")
    else:
        for r in rows_to_show:
            with st.container(border=True):
                cols = st.columns(5)
                with cols[0]:
                    st.markdown(f"### {r['symbol']}")
                    st.caption(f"السعر: **${r['price']}**")
                    if r["signal_active"]:
                        st.markdown("<span class='pill-green'>🚀 دخول داخل FVG</span>", unsafe_allow_html=True)
                    elif r["near_fvg"]:
                        st.markdown("<span class='pill-gold'>🔔 قرب FVG</span>", unsafe_allow_html=True)
                with cols[1]:
                    st.markdown(
                        f"قاع الأمس (PDL): **${r['pdl']}**<br>"
                        f"قمة الأمس (PDH): **${r['pdh']}**<br>"
                        f"<small>منطقة FVG: {r['fvg_zone']}</small>",
                        unsafe_allow_html=True,
                    )
                with cols[2]:
                    b1 = f"<span class='{'pill-green' if r['swept_pdl'] else 'pill-neutral'}'>سحب PDL</span>"
                    b2 = f"<span class='{'pill-green' if r['mss_confirmed'] else 'pill-neutral'}'>كسر MSS</span>"
                    b3 = f"<span class='{'pill-green' if r['in_fvg'] else 'pill-neutral'}'>ملامسة FVG</span>"
                    st.markdown(f"**مراحل النموذج ({entry_tf}):**<br>{b1} {b2} {b3}", unsafe_allow_html=True)
                with cols[3]:
                    st.markdown(
                        f"دخول: **${r['entry']}** | ستوب: **${r['stop_loss']}**<br>"
                        f"الهدف (قمة الأمس): **${r['target_pdh']}**<br>"
                        f"العائد للمخاطرة: **1:{r['rr_ratio']}**",
                        unsafe_allow_html=True,
                    )
                with cols[4]:
                    if st.button("➕ متابعة الصفقة", key=f"open_{r['symbol']}", use_container_width=True):
                        add_trade(
                            r["symbol"], r["pdl"], r["pdh"], r["fvg_zone"],
                            r["entry"], r["stop_loss"], r["target_pdh"], r["rr_ratio"]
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
            target_pdh = float(row["target_pdh"])
            pnl = round(((live_p - entry) / entry) * 100, 2)

            with st.container(border=True):
                c_a, c_b, c_c, c_d = st.columns(4)
                with c_a:
                    st.markdown(f"### {row['symbol']}")
                    st.caption(f"الحالة: **{row['status']}** | R:R `1:{row['rr_ratio']}`")
                    st.caption(f"الفتح: {row['open_time']}")
                with c_b:
                    st.markdown(
                        f"السعر الحالي: **${live_p}** ({pnl:+.2f}%)<br>"
                        f"الدخول: **${entry}** | الستوب: **${sl}**",
                        unsafe_allow_html=True,
                    )
                with c_c:
                    progress_val = min(max((live_p - sl) / max(target_pdh - sl, 0.01), 0.0), 1.0)
                    st.markdown(f"الهدف (قمة الأمس): **${target_pdh}**")
                    st.progress(progress_val, text="التقدم نحو قمة الأمس")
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

        st.subheader("📋 سجل صفقات نموذج (PDL + MSS + FVG)")
        edited_df = st.data_editor(
            trades_df,
            use_container_width=True,
            hide_index=True,
            disabled=[
                "id", "symbol", "open_time", "close_time", "pdl", "pdh", "entry", "stop_loss", "target_pdh", "rr_ratio", "exit_price", "status", "pnl_pct"
            ],
            key="mss_journal_editor",
        )
        if st.button("💾 حفظ الملاحظات"):
            save_trades(edited_df)
            st.success("تم حفظ ملاحظاتك في السجل.")

        csv_bytes = edited_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "⬇️ تحميل السجل الأسبوعي (CSV)",
            data=csv_bytes,
            file_name="pdl_mss_fvg_trades.csv",
            mime="text/csv",
        )

if auto_refresh:
    time.sleep(60)
    st.rerun()
