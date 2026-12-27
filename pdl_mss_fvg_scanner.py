import base64
import io
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import streamlit as st

import carlos_swing_auto_alerts as sw

# ==============================================================================
# CARLOS SWING 💰 — شاشة متابعة وفحص نموذج Unicorn Swing (1H / 1D)
# متزامنة 100% مع بوت carlos_swing_auto_alerts.py (نفس المنطق ونفس ملف CSV)
# ==============================================================================
st.set_page_config(
    page_title="CARLOS SWING 💰 | Unicorn 1H/1D",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="collapsed",
)

TRADES_FILE = sw.TRADES_FILE
GITHUB_REPO_DEFAULT = "alialbreke11-droid/us-stock-scanner"

st.markdown(
    """
    <style>
    .stApp { background-color: #0b1120 !important; color: #f1f5f9 !important; }
    .block-container { direction: rtl; text-align: right; padding-top: 1.2rem !important; }
    h1 { font-size: 1.45rem !important; color: #f8fafc !important; }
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
    .sw-card {
        background: #111a2e;
        border: 1px solid #1e293b;
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    .sw-card code {
        background: #1e293b !important;
        color: #f8fafc !important;
        padding: 2px 6px !important;
        border-radius: 6px !important;
        font-size: 0.9em !important;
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

st.title("💰 CARLOS SWING — Unicorn Swing (1H/1D)")


def _get_gh_config() -> tuple[str, str]:
    try:
        return (
            str(st.secrets.get("GITHUB_TOKEN", "")).strip(),
            str(st.secrets.get("GITHUB_REPO", GITHUB_REPO_DEFAULT)).strip(),
        )
    except Exception:
        return "", GITHUB_REPO_DEFAULT


@st.cache_data(ttl=60)
def load_trades() -> tuple[pd.DataFrame, str]:
    token, repo = _get_gh_config()
    df = None
    src = "غير متاح"

    if token:
        url = f"https://api.github.com/repos/{repo}/contents/{TRADES_FILE}"
        try:
            req = urllib.request.Request(
                url,
                headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "User-Agent": "CARLOS-SWING-UI"},
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            raw_csv = base64.b64decode(payload["content"]).decode("utf-8-sig", errors="replace")
            df = pd.read_csv(io.StringIO(raw_csv))
            src = "GitHub API"
        except Exception:
            pass

    if df is None:
        raw_url = f"https://raw.githubusercontent.com/{repo}/main/{TRADES_FILE}"
        try:
            req = urllib.request.Request(raw_url, headers={"User-Agent": "CARLOS-SWING-UI"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                raw_csv = resp.read().decode("utf-8-sig", errors="replace")
            df = pd.read_csv(io.StringIO(raw_csv))
            src = "GitHub Raw"
        except Exception:
            pass

    if df is None:
        df = pd.DataFrame(columns=sw.TRADE_COLUMNS)

    for col in sw.TRADE_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[sw.TRADE_COLUMNS], src


def _render_live_card(it: dict) -> str:
    dir_cls = "pill-green" if it["direction"] == "شراء" else "pill-red"
    dir_txt = "🟢 BUY شراء" if it["direction"] == "شراء" else "🔴 SELL بيع"
    st_cls = "pill-purple" if "نشطة" in it["init_status"] else "pill-gold"
    return (
        f'<div class="sw-card">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;">'
        f'<span style="font-size:1.1rem;font-weight:700;">{it["symbol"]} — تقييم {it["score_100"]}% ({it["score_10"]}/10)</span>'
        f'<span><span class="{dir_cls}">{dir_txt}</span> <span class="{st_cls}">{it["init_status"]}</span> <span class="pill-neutral">{it["market_align"]}</span></span>'
        f'</div>'
        f'<div style="margin-top:8px;font-size:0.93rem;">'
        f'الدخول: <code>{it["entry"]}</code> | الوقف: <code>{it["stop_loss"]}</code> ({it["sl_pct"]}%) | '
        f'هدف 1: <code>{it["target_1"]}</code> (<b>1:{it["rr_ratio"]}</b>) | هدف 2: <code>{it["target_2"]}</code>'
        f'</div>'
        f'<div style="margin-top:6px;font-size:0.84rem;color:#94a3b8;">{it["notes"]} | {it["fvg_zone_str"]} | الحجم: {it["shares"]} سهم (${it["risk_usd"]})</div>'
        f'</div>'
    )


def _render_trade_card(r: pd.Series) -> str:
    d = str(r.get("direction", ""))
    dir_cls = "pill-green" if d == "شراء" else "pill-red"
    dir_txt = "🟢 BUY شراء" if d == "شراء" else "🔴 SELL بيع"
    st_s = str(r.get("status", ""))
    if "هدف" in st_s:
        st_cls = "pill-green"
    elif "وقف" in st_s:
        st_cls = "pill-red"
    elif "نشطة" in st_s:
        st_cls = "pill-purple"
    else:
        st_cls = "pill-gold"
    return (
        f'<div class="sw-card">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;">'
        f'<span style="font-size:1.05rem;font-weight:700;">{r.get("symbol","")} — تقييم {r.get("score_10",0)}/10</span>'
        f'<span><span class="{dir_cls}">{dir_txt}</span> <span class="{st_cls}">{st_s}</span></span>'
        f'</div>'
        f'<div style="margin-top:8px;font-size:0.92rem;">'
        f'الدخول: <code>{r.get("entry","")}</code> | الوقف: <code>{r.get("stop_loss","")}</code> | '
        f'هدف 1: <code>{r.get("target_1","")}</code> | هدف 2: <code>{r.get("target_2","")}</code> (1:{r.get("rr_ratio","")})'
        f'</div>'
        f'<div style="margin-top:6px;font-size:0.82rem;color:#94a3b8;">وقت الرصد: {r.get("open_time","")} | {r.get("notes","")}</div>'
        f'</div>'
    )


tab1, tab2, tab3 = st.tabs(["1️⃣ الفحص المباشر (Unicorn 1H/1D)", "2️⃣ سجل الصفقات والتتبع", "3️⃣ الإحصائيات"])

with tab1:
    st.caption(f"يفحص نفس قائمة البوت ({len(sw.WATCHLIST)} سهماً ومؤشراً) بنفس قواعد Unicorn Swing 1H/1D (سقف هدف 1 = {sw.MAX_TP1_R}R).")
    if st.button("🔄 تحديث وفحص Unicorn Swing (1H/1D) الآن", use_container_width=True):
        with st.spinner("جاري فحص السوق الكلي والأسهم الـ 39 بنموذج Unicorn 1H/1D..."):
            macro = sw.compute_macro_state()
            found = []
            with ThreadPoolExecutor(max_workers=6) as ex:
                for res_list in ex.map(lambda s: sw.analyze_symbol(s, macro), sw.WATCHLIST):
                    found.extend(res_list)
            st.session_state["sw_uni_macro"] = macro
            st.session_state["sw_uni_found"] = sorted(found, key=lambda x: x["score_100"], reverse=True)

    macro_cur = st.session_state.get("sw_uni_macro")
    found_cur = st.session_state.get("sw_uni_found", [])
    if macro_cur:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("الأسهم المفحوصة", len(sw.WATCHLIST))
        c2.metric("فرص Unicorn المؤهلة", len(found_cur))
        c3.metric("SPY (يومي)", macro_cur["spy"])
        c4.metric("QQQ (يومي)", macro_cur["qqq"])
        if not found_cur:
            st.info("لا توجد فرص Unicorn 1H/1D مكتملة حالياً — البوت يواصل الفحص تلقائياً كل 30 دقيقة.")
        for it in found_cur:
            st.markdown(_render_live_card(it), unsafe_allow_html=True)
    else:
        st.info("اضغط زر التحديث أعلاه لتشغيل فحص Unicorn Swing 1H/1D المباشر، أو افتح تبويب سجل الصفقات.")

with tab2:
    if st.button("🔄 تحديث السجل الآن", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    df, src = load_trades()
    st.caption(f"📡 المصدر: {src} | إجمالي الصفقات في السجل: {len(df)}")
    if df.empty:
        st.info("لا توجد صفقات مسجّلة بعد في carlos_swing_trades.csv.")
    else:
        active_mask = df["status"].astype(str).isin(["نشطة", "بانتظار الدخول ⏳"])
        closed_df = df[~active_mask & ~df["status"].astype(str).str.contains("ملغاة", na=False)].copy()
        closed_df["pnl_pct_n"] = pd.to_numeric(closed_df["pnl_pct"], errors="coerce").fillna(0.0)
        wr = (closed_df["pnl_pct_n"] > 0).mean() * 100.0 if not closed_df.empty else 0.0

        m1, m2, m3 = st.columns(3)
        m1.metric("النشطة / المعلّقة", int(active_mask.sum()))
        m2.metric("المغلقة", len(closed_df))
        m3.metric("نسبة النجاح", f"{wr:.1f}%")

        st.subheader("الصفقات النشطة والمعلّقة")
        act_df = df[active_mask].sort_values("open_time", ascending=False)
        if act_df.empty:
            st.caption("لا توجد صفقات نشطة أو معلّقة حالياً.")
        for _, row in act_df.iterrows():
            st.markdown(_render_trade_card(row), unsafe_allow_html=True)

        st.subheader("أحدث الصفقات المغلقة")
        for _, row in closed_df.sort_values("close_time", ascending=False).head(30).iterrows():
            st.markdown(_render_trade_card(row), unsafe_allow_html=True)

with tab3:
    df, _ = load_trades()
    if df.empty:
        st.info("ستظهر الإحصائيات تلقائياً بعد إغلاق أول صفقات.")
    else:
        closed_df = df[~df["status"].astype(str).isin(["نشطة", "بانتظار الدخول ⏳"]) & ~df["status"].astype(str).str.contains("ملغاة", na=False)].copy()
        closed_df["pnl_pct_n"] = pd.to_numeric(closed_df["pnl_pct"], errors="coerce").fillna(0.0)
        if closed_df.empty:
            st.info("لا توجد صفقات مغلقة بعد.")
        else:
            st.metric("مجموع العائد %", f"{closed_df['pnl_pct_n'].sum():+.2f}%")
            by_dir = closed_df.groupby("direction")["pnl_pct_n"].agg(["count", "sum", lambda s: (s > 0).mean() * 100.0])
            by_dir.columns = ["عدد الصفقات", "العائد %", "نسبة النجاح %"]
            st.dataframe(by_dir, use_container_width=True)
