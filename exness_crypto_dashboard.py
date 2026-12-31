import base64
import io
import json
import os
import time
import urllib.request
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st

try:
    from exness_crypto_auto import SYMBOLS_MAP
except Exception:
    SYMBOLS_MAP = {}

# ==============================================================================
# كارلوس إكسنيس ⚡️ — شاشة متابعة وإحصائيات الكريبتو والذهب والأسهم الأمريكية
# ==============================================================================
st.set_page_config(
    page_title="كارلوس إكسنيس ⚡️ | EXNESS UNICORN 15m/4h",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

TRADES_FILE = "exness_crypto_trades.csv"
GITHUB_REPO_DEFAULT = "alialbreke11-droid/us-stock-scanner"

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
    .ex-card {
        background: #111a2e;
        border: 1px solid #1e293b;
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    .ex-card code {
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

st.title("⚡ كارلوس إكسنيس — كريبتو وذهب وأسهم أمريكية (Unicorn 15m/4h)")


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
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/vnd.github+json",
                    "User-Agent": "CARLOS-EXNESS-UI",
                },
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = base64.b64decode(data["content"]).decode("utf-8-sig")
            df = pd.read_csv(io.StringIO(content))
            src = "GitHub API"
        except Exception:
            df = None

    if df is None:
        try:
            raw_url = f"https://raw.githubusercontent.com/{repo}/main/{TRADES_FILE}?t={int(time.time())}"
            req = urllib.request.Request(raw_url, headers={"User-Agent": "CARLOS-EXNESS-UI", "Cache-Control": "no-cache"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                raw_txt = resp.read().decode("utf-8-sig")
            df = pd.read_csv(io.StringIO(raw_txt))
            src = "GitHub Raw"
        except Exception:
            df = None

    if df is None and os.path.exists(TRADES_FILE):
        try:
            df = pd.read_csv(TRADES_FILE)
            src = "محلي"
        except Exception:
            df = None

    if df is None:
        return pd.DataFrame(columns=TRADE_COLUMNS), src

    for col in TRADE_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    str_cols = ("exness_symbol", "binance_symbol", "direction", "zone_key", "open_time", "close_time", "btc_gate", "ai_verdict", "ai_reason", "status", "notes")
    for col in str_cols:
        df[col] = df[col].fillna("").astype(str).str.strip()
    num_cols = ("entry", "stop_loss", "target_1", "target_2", "rr_ratio", "funding_pct", "oi_change_pct", "taker_ratio", "exit_price", "r_multiple", "pnl_pct")
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    df["score_10"] = pd.to_numeric(df["score_10"], errors="coerce").fillna(0).astype(int)
    df["tp1_hit"] = df["tp1_hit"].astype(str).str.lower().isin(["true", "1", "yes"])
    return df[TRADE_COLUMNS], src


def _fmt(v: float) -> str:
    if not np.isfinite(v):
        return "-"
    if v >= 1000:
        return f"{v:.2f}"
    if v >= 10:
        return f"{v:.3f}"
    if v >= 1:
        return f"{v:.4f}"
    return f"{v:.5f}"


def _ksa(v) -> str:
    """تحويل الوقت المسجل (UTC) إلى توقيت السعودية للعرض فقط."""
    ts = pd.to_datetime(str(v), errors="coerce", utc=True)
    return "" if pd.isna(ts) else ts.tz_convert("Asia/Riyadh").strftime("%Y-%m-%d %H:%M")


def _market(sym: str) -> str:
    cfg = SYMBOLS_MAP.get(sym, {})
    if cfg.get("is_gold") or sym.startswith("XAU"):
        return "ذهب"
    return "أسهم" if cfg.get("is_stock") or not sym.endswith("USDm") else "كريبتو"


def _add_net(df: pd.DataFrame, mult: float) -> pd.DataFrame:
    """صافي R بعد السبريد التقديري: نسبة السبريد ÷ نسبة المخاطرة."""
    df = df.copy()
    df["market"] = df["exness_symbol"].map(_market)
    spread = df["exness_symbol"].map(
        lambda x: float(SYMBOLS_MAP.get(x, {}).get("spread_buf_pct", 0.08 if _market(x) == "أسهم" else 0.15))
    ).astype(float)
    risk_pct = ((df["entry"] - df["stop_loss"]).abs() / df["entry"] * 100.0).replace(0, np.nan)
    df["net_r"] = df["r_multiple"] - (spread * mult / risk_pct).fillna(0.0)
    df.loc[df["exit_price"].isna(), "net_r"] = np.nan  # الصافي للصفقات المغلقة فقط
    return df


def _r(v: float) -> str:
    return f"\u200e{v:+.2f}R"


def _breakdown(df_closed: pd.DataFrame, col: str, title: str) -> pd.DataFrame:
    rows = []
    for k, grp in df_closed.groupby(col, dropna=False):
        tot = len(grp)
        wins = int((grp["net_r"] > 0).sum())
        rows.append({
            title: str(k).strip() or "غير مصنف", "المغلقة": tot, "الرابحة": wins,
            "نسبة النجاح": f"{wins / tot * 100.0:.1f}%",
            "قبل التكلفة": _r(float(grp["r_multiple"].sum())),
            "بعد التكلفة": _r(float(grp["net_r"].sum())),
        })
    return pd.DataFrame(rows).sort_values(by="المغلقة", ascending=False)


# الشريط الجانبي
with st.sidebar:
    st.header("⚙️ إعدادات العرض")
    stats_scope = st.radio("نطاق الإحصائيات", ["آخر 7 أيام", "كل السجل"], index=1)
    min_score_view = st.slider("الحد الأدنى للتقييم المعروض", 1, 10, 6, step=1)
    market_view = st.radio("السوق", ["الكل", "كريبتو", "أسهم", "ذهب"], index=0)
    cost_mult = st.slider(
        "مضاعف تكلفة السبريد", 0.0, 3.0, 1.0, step=0.25,
        help="1 = السبريد المسجل في البوت لكل رمز. ارفعه إذا كان السبريد الفعلي في Exness أعلى.",
    )
    tok, _ = _get_gh_config()
    st.caption("🟢 GitHub Token مفعّل" if tok else "🟡 يعمل بقراءة Raw العامة")

trades_df, data_src = load_trades()
if not trades_df.empty:
    trades_df = _add_net(trades_df, cost_mult)
all_markets_df = trades_df  # تبويب الإحصائيات يفصل الأسواق بنفسه
if not trades_df.empty:
    if market_view != "الكل":
        trades_df = trades_df[trades_df["market"] == market_view].copy()

ACTIVE_STATUSES = ["نشطة", "بانتظار الدخول ⏳", "هدف 1 (نصف + BE) 🎯"]
NON_CLOSED_STATUSES = set(ACTIVE_STATUSES + ["ملغاة (انتهت الصلاحية) ⚪"])

tab1, tab2, tab3 = st.tabs([
    "1️⃣ الصفقات النشطة والمعلقة",
    "2️⃣ سجل الصفقات الكامل",
    "3️⃣ الإحصائيات (بنمط كارلوس)",
])

with tab1:
    if st.button("🔄 تحديث البيانات الآن", key="ex_refresh", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.caption(f"📡 المصدر: **{data_src}** | إجمالي الصفقات في السجل: **{len(trades_df)}** | آخر عرض: **{pd.Timestamp.now(tz='Asia/Riyadh').strftime('%H:%M:%S')}** (السعودية)")

    if trades_df.empty:
        st.info("لا توجد صفقات لهذا الاختيار بعد — يعمل البوت تلقائياً كل ساعة عبر GitHub Actions ويسجّل الفرص المؤهلة هنا مباشرة.")
    else:
        act_df = trades_df[
            trades_df["status"].isin(ACTIVE_STATUSES) & (trades_df["score_10"] >= min_score_view)
        ].copy()
        closed_all = trades_df[~trades_df["status"].isin(NON_CLOSED_STATUSES)].copy()
        wr_all = (int((closed_all["net_r"] > 0).sum()) / len(closed_all) * 100.0) if not closed_all.empty else 0.0
        r_all = float(closed_all["net_r"].sum()) if not closed_all.empty else 0.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("النشطة / المعلقة", len(act_df))
        c2.metric("شراء / بيع", f"{int((act_df['direction'] == 'شراء').sum())} 🟢 / {int((act_df['direction'] == 'بيع').sum())} 🔴")
        c3.metric("نسبة النجاح الكلية", f"{wr_all:.1f}%")
        c4.metric("الصافي بعد التكلفة (R)", _r(r_all))

        if act_df.empty:
            st.info("لا توجد صفقات نشطة أو معلقة مطابقة للتقييم حالياً — راجع التبويب 2 و 3 لعرض السجل الكامل.")
        else:
            for _, r in act_df.sort_values(by="id", ascending=False).iterrows():
                is_buy = (r["direction"] == "شراء")
                dir_pill = "<span class='pill-green'>BUY شراء 🟢</span>" if is_buy else "<span class='pill-red'>SELL بيع 🔴</span>"
                st_lbl = r["status"]
                if st_lbl == "نشطة":
                    st_pill = "<span class='pill-purple'>🚀 نشطة الآن</span>"
                    bcol = "#10b981"
                elif "هدف 1" in st_lbl:
                    st_pill = "<span class='pill-green'>🎯 هدف 1 (BE)</span>"
                    bcol = "#059669"
                else:
                    st_pill = "<span class='pill-gold'>⏳ بانتظار الدخول</span>"
                    bcol = "#334155"

                if r["market"] == "أسهم":
                    gate_pill = "<span class='pill-neutral'>🇺🇸 أسهم أمريكية</span>"
                elif r["market"] == "ذهب":
                    gate_pill = "<span class='pill-neutral'>🥇 ذهب</span>"
                else:
                    gate_pill = f"<span class='pill-neutral'>BTC: {r['btc_gate']}</span>"

                fut_bits = []
                if np.isfinite(r["funding_pct"]):
                    fut_bits.append(f"Funding: {r['funding_pct']:+.4f}%")
                if np.isfinite(r["oi_change_pct"]):
                    fut_bits.append(f"OI: {r['oi_change_pct']:+.2f}%")
                if np.isfinite(r["taker_ratio"]):
                    fut_bits.append(f"Taker: {r['taker_ratio']:.2f}")
                fut_html = f"<br><b>بيانات الفيوتشر:</b> {' | '.join(fut_bits)}" if fut_bits else ""
                ai_html = f"<br><b>🤖 تقييم AI ({r['ai_verdict']}):</b> {r['ai_reason']}" if r["ai_verdict"] else ""
                notes_html = f"<br><span style='color:#94a3b8;'>{r['notes']}</span>" if r["notes"] else ""

                st.markdown(
                    f"<div class='ex-card' style='border-color:{bcol};'>"
                    f"<div style='display:flex; justify-content:space-between; flex-wrap:wrap; gap:6px; margin-bottom:6px;'>"
                    f"<strong style='font-size:1.1rem;'>{r['exness_symbol']} — تقييم {r['score_10']}/10</strong>"
                    f"<div>{dir_pill} {st_pill} {gate_pill}</div></div>"
                    f"<div style='font-size:0.9rem; color:#cbd5e1; line-height:1.85;'>"
                    f"<b>الدخول:</b> <code>{_fmt(r['entry'])}</code> | <b>الوقف:</b> <code>{_fmt(r['stop_loss'])}</code> | "
                    f"<b>هدف 1 (1.5R):</b> <code>{_fmt(r['target_1'])}</code> | <b>هدف 2:</b> <code>{_fmt(r['target_2'])}</code> "
                    f"(<b>1:{r['rr_ratio']:.2f}</b>)<br>"
                    f"<b>وقت الرصد:</b> {_ksa(r['open_time'])} (السعودية)"
                    f"{fut_html}{ai_html}{notes_html}</div></div>",
                    unsafe_allow_html=True,
                )

with tab2:
    if trades_df.empty:
        st.info("لا توجد صفقات مسجلة بعد.")
    else:
        fc1, fc2 = st.columns(2)
        sym_opts = ["الكل"] + sorted(trades_df["exness_symbol"].unique().tolist())
        st_opts = ["الكل"] + sorted(trades_df["status"].unique().tolist())
        f_sym = fc1.selectbox("تصفية حسب الرمز", sym_opts)
        f_st = fc2.selectbox("تصفية حسب الحالة", st_opts)
        view_df = trades_df.copy()
        view_df["open_time"] = view_df["open_time"].map(_ksa)
        view_df["close_time"] = view_df["close_time"].map(_ksa)
        if f_sym != "الكل":
            view_df = view_df[view_df["exness_symbol"] == f_sym]
        if f_st != "الكل":
            view_df = view_df[view_df["status"] == f_st]
        show_cols = [
            "open_time", "close_time", "exness_symbol", "direction", "score_10", "entry", "stop_loss",
            "target_1", "target_2", "rr_ratio", "status", "r_multiple", "net_r", "ai_verdict", "btc_gate",
        ]
        st.dataframe(
            view_df.sort_values(by="id", ascending=False)[show_cols].round({"net_r": 2}),
            use_container_width=True,
            hide_index=True,
        )

with tab3:
    if all_markets_df.empty:
        st.info("لا توجد بيانات كافية للإحصائيات بعد.")
    else:
        signals_view = st.radio("الإشارات", ["✅ التأكيد فقط", "كل الإشارات"], horizontal=True, key="ex_signals")
        sc_df = all_markets_df.copy()
        sc_df["open_dt"] = pd.to_datetime(sc_df["open_time"], errors="coerce", utc=True)
        if stats_scope == "آخر 7 أيام":
            sc_df = sc_df[sc_df["open_dt"] >= (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=7))].copy()
        if signals_view == "✅ التأكيد فقط":
            sc_df = sc_df[sc_df["ai_verdict"] == "تأكيد"].copy()

        for label, market in [("🪙 الكريبتو", "كريبتو"), ("🇺🇸 الأسهم الأمريكية", "أسهم"), ("🥇 الذهب", "ذهب")]:
            part = sc_df[sc_df["market"] == market]
            closed_df = part[~part["status"].isin(NON_CLOSED_STATUSES)].copy()
            st.divider()
            st.subheader(label)
            if part.empty:
                st.write("لا توجد صفقات بعد.")
                continue
            total = len(closed_df)
            wins = int((closed_df["net_r"] > 0).sum())
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("كل الصفقات", len(part))
            m2.metric("الرابحة من المغلقة", f"{wins} من {total}")
            m3.metric("نسبة النجاح", f"{wins / total * 100:.1f}%" if total else "-")
            m4.metric("الصافي بعد التكلفة", _r(float(closed_df["net_r"].sum())) if total else "-")
            if not total:
                st.caption("لم تغلق أي صفقة بعد.")
                continue
            st.caption(
                f"قبل التكلفة: {_r(float(closed_df['r_multiple'].sum()))} | "
                f"متوسط الصفقة بعد التكلفة: {_r(float(closed_df['net_r'].mean()))}"
            )
            if total < 30:
                st.caption(f"⚠️ العينة صغيرة ({total} صفقة مغلقة)، لا تحكم على النسبة قبل 30 على الأقل.")
            with st.expander("التفاصيل"):
                st.markdown("**شراء مقابل بيع**")
                st.dataframe(_breakdown(closed_df, "direction", "الاتجاه"), use_container_width=True, hide_index=True)
                if signals_view == "كل الإشارات":
                    st.markdown("**حسب حكم AI**")
                    st.dataframe(_breakdown(closed_df, "ai_verdict", "حكم AI"), use_container_width=True, hide_index=True)
                st.markdown("**حسب الرمز**")
                st.dataframe(_breakdown(closed_df, "exness_symbol", "الرمز"), use_container_width=True, hide_index=True)
                st.markdown("**حسب التقييم**")
                st.dataframe(_breakdown(closed_df, "score_10", "التقييم (من 10)"), use_container_width=True, hide_index=True)
