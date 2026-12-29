"""
اختبار تاريخي لاستراتيجية CARLOS SWING (Unicorn 1H/1D) - شراء فقط.
دالة الإشارة منسوخة من الكود الأصلي كما هي.
"""
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="اختبار السوينج", page_icon="🧪", layout="wide")
st.markdown("<style>.block-container{direction:rtl;text-align:right}</style>", unsafe_allow_html=True)

MIN_SCORE = 65
MAX_TP1_R = 5.0
SL_COOLDOWN_HOURS = 48
EXPIRE_DAYS = 7

WATCHLIST = [
    "SPX", "NDX", "SPY", "QQQ",
    "NVDA", "AAPL", "TSLA", "MSFT", "AMZN", "META", "GOOGL", "CRWD", "RDDT",
    "XOM", "ARM", "FSLR", "ANET", "AVGO", "LOW", "SBUX", "DLTR", "CVX",
    "SPCX", "ADBE", "SNDX", "MRVL", "KLAC", "AEM", "ZM", "NUE", "APD",
    "QCOM", "SHOP", "ABNB", "LYFT", "SNOW", "DOCU", "CSCO", "INTC",
]


def _sw_lows(lows: np.ndarray, wing: int = 3) -> list[int]:
    return [i for i in range(wing, len(lows) - wing) if lows[i] == np.min(lows[i - wing:i + wing + 1])]


def _sw_highs(highs: np.ndarray, wing: int = 3) -> list[int]:
    return [i for i in range(wing, len(highs) - wing) if highs[i] == np.max(highs[i - wing:i + wing + 1])]


def _htf_ok(htf_df: pd.DataFrame, price: float, direction: str) -> tuple[bool, str]:
    if htf_df is None or len(htf_df) < 15:
        return False, "1D غير متاح"
    recent = htf_df.iloc[-30:]
    highs, lows = recent["High"].to_numpy(), recent["Low"].to_numpy()
    for i in range(len(recent) - 1, 2, -1):
        if direction == "شراء" and lows[i] > highs[i - 2]:
            if float(highs[i - 2]) * 0.985 <= price <= float(lows[i]) * 1.02:
                return True, "متوافق مع FVG 1D"
        elif direction == "بيع" and highs[i] < lows[i - 2]:
            if float(highs[i]) * 0.98 <= price <= float(lows[i - 2]) * 1.015:
                return True, "متوافق مع FVG 1D"
    return False, "خارج FVG 1D"


def detect_unicorn_swing(df_1h: pd.DataFrame, htf_1d: pd.DataFrame, direction: str) -> dict | None:
    if df_1h is None or len(df_1h) < 40:
        return None
    work = df_1h.iloc[-120:].copy()
    opens, highs, lows, closes = work["Open"].to_numpy(), work["High"].to_numpy(), work["Low"].to_numpy(), work["Close"].to_numpy()
    n = len(work)
    cur = float(closes[-1])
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
            entry = round(o_hi, 2)
            sl = round((min(b_lo, sweep_low) if (entry - sweep_low) <= (entry - b_lo) * 1.35 else b_lo) * 0.9985, 2)
            if sl >= entry:
                continue
            risk = entry - sl
            opp = [float(highs[h]) for h in sw_h if h < piv_idx and highs[h] > entry * 1.004]
            raw_t1 = max(min(opp) if opp else float(max(highs[mss_idx], piv_high * 1.005)), entry + 2.0 * risk)
            t1 = round(min(raw_t1, entry + MAX_TP1_R * risk), 2)
            t2 = round(min(max(t1 * 1.015, entry + 3.0 * risk), entry + (MAX_TP1_R + 2.0) * risk), 2)
            if (f_idx + 1 < n and float(np.max(highs[f_idx + 1:])) >= t1) or abs((cur - o_hi) / entry) * 100 > 5.0:
                continue
            htf_yes, htf_note = _htf_ok(htf_1d, o_lo, "شراء")
            score_100 = min(100, 45 + (20 if body_r >= 0.62 else (14 if body_r >= 0.50 else 8)) + (20 if htf_yes else 0) + 15)
            return {
                "direction": "شراء", "oz_str": f"{o_lo:.2f} - {o_hi:.2f}", "fvg_str": htf_note,
                "entry": entry, "stop_loss": sl, "target_1": t1, "target_2": t2,
                "risk": risk, "rr_ratio": round((t1 - entry) / risk, 2),
                "score_100": score_100, "in_zone": o_lo <= cur <= o_hi * 1.003,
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
            entry = round(o_lo, 2)
            sl = round((max(b_hi, sweep_high) if (sweep_high - entry) <= (b_hi - entry) * 1.35 else b_hi) * 1.0015, 2)
            if sl <= entry:
                continue
            risk = sl - entry
            opp = [float(lows[l]) for l in sw_l if l < piv_idx and lows[l] < entry * 0.996]
            raw_t1 = min(max(opp) if opp else float(min(lows[mss_idx], piv_low * 0.995)), entry - 2.0 * risk)
            t1 = round(max(raw_t1, entry - MAX_TP1_R * risk), 2)
            t2 = round(max(min(t1 * 0.985, entry - 3.0 * risk), entry - (MAX_TP1_R + 2.0) * risk), 2)
            if (f_idx + 1 < n and float(np.min(lows[f_idx + 1:])) <= t1) or abs((o_lo - cur) / entry) * 100 > 5.0:
                continue
            htf_yes, htf_note = _htf_ok(htf_1d, o_hi, "بيع")
            score_100 = min(100, 45 + (20 if body_r >= 0.62 else (14 if body_r >= 0.50 else 8)) + (20 if htf_yes else 0) + 15)
            return {
                "direction": "بيع", "oz_str": f"{o_lo:.2f} - {o_hi:.2f}", "fvg_str": htf_note,
                "entry": entry, "stop_loss": sl, "target_1": t1, "target_2": t2,
                "risk": risk, "rr_ratio": round((entry - t1) / risk, 2),
                "score_100": score_100, "in_zone": o_lo * 0.997 <= cur <= o_hi,
            }
    return None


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


@st.cache_data(ttl=3600, show_spinner=False)
def load(symbol: str, interval: str) -> pd.DataFrame:
    sym = {"SPX": "^GSPC", "NDX": "^NDX"}.get(symbol, symbol)
    period = "730d" if interval == "1h" else "4y"
    df = yf.download(sym, period=period, interval=interval, progress=False,
                     auto_adjust=False, threads=False, timeout=20)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().sort_index()
    idx = pd.DatetimeIndex(df.index)
    if interval == "1h":
        idx = idx.tz_localize("America/New_York") if idx.tz is None else idx.tz_convert("America/New_York")
        df.index = idx
        # حذف الساعة التي لم تكتمل
        df = df[df.index + pd.Timedelta(hours=1) <= pd.Timestamp.now(tz="America/New_York")]
    else:
        df.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
    return df


def backtest(symbol, h1, d1, days, cost_pct):
    """شمعة بشمعة: الإشارة ترى فقط الساعات المغلقة والأيام السابقة المكتملة."""
    trades, seen = [], set()
    order, cooldown = None, None
    missed = expired = 0
    if len(h1) < 60:
        return trades, missed, expired, 0
    idx = h1.index
    opens, highs, lows = h1["Open"].values, h1["High"].values, h1["Low"].values
    day_of_bar = idx.tz_localize(None).normalize()
    htf_end = d1.index.searchsorted(day_of_bar, side="left")  # الأيام التي قبل يوم الشمعة
    start = max(40, idx.searchsorted(idx[-1] - pd.Timedelta(days=days)))
    for i in range(start, len(h1)):
        if order is not None:
            if order["fill"] is None and idx[i] - order["signal"] > pd.Timedelta(days=EXPIRE_DAYS):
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
                        "symbol": symbol, "signal": order["signal"], "exit_time": idx[i],
                        "entry": fill, "stop": order["stop"], "target": order["target"], "exit": exit_p,
                        "stop_pct": risk / fill * 100.0,
                        "r": (exit_p - fill - cost) / risk, "r_gross": (exit_p - fill) / risk,
                        "score": order["score"], "htf": order["htf"],
                    })
                    if result == "loss":
                        cooldown = idx[i] + pd.Timedelta(hours=SL_COOLDOWN_HOURS)
                    order = None
        if order is not None or (cooldown is not None and idx[i] < cooldown):
            continue
        setup = detect_unicorn_swing(h1.iloc[max(0, i - 119): i + 1], d1.iloc[max(0, htf_end[i] - 30): htf_end[i]], "شراء")
        if not setup or setup["score_100"] < MIN_SCORE or setup["oz_str"] in seen:
            continue
        if not setup["stop_loss"] < setup["entry"] < setup["target_1"]:
            continue
        seen.add(setup["oz_str"])
        order = {
            "signal": idx[i], "entry": setup["entry"], "stop": setup["stop_loss"], "target": setup["target_1"],
            "score": setup["score_100"], "htf": setup["fvg_str"] == "متوافق مع FVG 1D", "fill": None,
        }
    still_open = 1 if order is not None and order["fill"] is not None else 0
    return trades, missed, expired, still_open


st.title("🧪 اختبار CARLOS SWING (1H / 1D)")
st.caption("شراء فقط. النتيجة تاريخية وليست ضماناً. البيانات من yfinance للجلسة الرسمية.")
text = st.text_area("الرموز:", ", ".join(WATCHLIST), height=120)
days = st.selectbox("الفترة (أيام):", [365, 700], index=0)
cost = st.number_input("العمولة + الانزلاق لكل طرف (%)", 0.0, 1.0, 0.05, 0.01)

if st.button("🧪 شغل الاختبار", type="primary", use_container_width=True):
    symbols = list(dict.fromkeys(s.strip().upper() for s in text.split(",") if s.strip()))
    rows, failed = [], []
    missed = expired = still_open = 0
    bar = st.progress(0.0)
    for n, sym in enumerate(symbols):
        bar.progress(n / len(symbols), text=f"{sym} ({n + 1}/{len(symbols)})")
        try:
            h1, d1 = load(sym, "1h"), load(sym, "1d")
            if len(h1) < 60 or d1.empty:
                failed.append(sym)
                continue
            t, m, e, o = backtest(sym, h1, d1, days, cost)
            rows += t
            missed, expired, still_open = missed + m, expired + e, still_open + o
        except Exception as err:
            failed.append(f"{sym}: {err}")
    bar.empty()
    st.session_state["res"] = (pd.DataFrame(rows), missed, expired, still_open, failed, f"{days} يوم / تكلفة {cost}%")

if "res" in st.session_state:
    t, missed, expired, still_open, failed, label = st.session_state["res"]
    st.markdown(f"**النتيجة:** {label}")
    if failed:
        st.warning("رموز بلا بيانات: " + "، ".join(failed))
    if t.empty:
        st.info("لا توجد صفقات مغلقة.")
    else:
        t = t.sort_values("signal").reset_index(drop=True)
        half = len(t) // 2
        all_s, first, second = summarize(t), summarize(t.iloc[:half]), summarize(t.iloc[half:])
        equity = np.concatenate([[0.0], np.cumsum(t.sort_values("exit_time")["r"].to_numpy())])
        dd = float(np.max(np.maximum.accumulate(equity) - equity))

        st.subheader("الحكم حسب الشروط المتفق عليها")
        checks = [
            ("50 صفقة على الأقل", len(t) >= 50, str(len(t))),
            ("متوسط R بعد التكلفة +0.15", t["r"].mean() >= 0.15, f"{t['r'].mean():+.2f}"),
            ("النصفان موجبان", t["r"].iloc[:half].sum() > 0 and t["r"].iloc[half:].sum() > 0,
             f"{first['مجموع R']} ثم {second['مجموع R']}"),
            ("أقصى تراجع 20R أو أقل", dd <= 20, f"{dd:.1f}R"),
        ]
        for name, ok, value in checks:
            st.write(f"{'✅' if ok else '❌'} {name}: {value}")

        a, b, c = st.columns(3)
        a.metric("نسبة النجاح", all_s["نسبة النجاح"])
        b.metric("مجموع R", all_s["مجموع R"])
        c.metric("معامل الربح", all_s["معامل الربح"])
        st.caption(
            f"متوسط بعد الوقف: {t['stop_pct'].mean():.2f}% | متوسط R قبل التكلفة: {t['r_gross'].mean():+.2f} | "
            f"فاتت: {missed} | انتهت صلاحيتها: {expired} | مفتوحة: {still_open}"
        )

        ranked = t.sort_values("r", ascending=False)
        groups = [
            ("الكل", t), ("النصف الأول", t.iloc[:half]), ("النصف الثاني", t.iloc[half:]),
            ("بدون أفضل صفقة", ranked.iloc[1:]), ("بدون أفضل 5 صفقات", ranked.iloc[5:]),
            ("تقييم 80 فأعلى (التي تصلك تنبيهاً)", t[t["score"] >= 80]), ("تقييم أقل من 80", t[t["score"] < 80]),
        ]
        st.subheader("مقارنات")
        st.dataframe(pd.DataFrame([{"المجموعة": k, **summarize(v)} for k, v in groups]),
                     use_container_width=True, hide_index=True)
        st.subheader("حسب الرمز")
        st.dataframe(pd.DataFrame([{"الرمز": k, **summarize(v)} for k, v in t.groupby("symbol")]),
                     use_container_width=True, hide_index=True)
        st.download_button("⬇️ تنزيل كل الصفقات CSV", t.to_csv(index=False).encode("utf-8-sig"),
                           "swing_backtest.csv", "text/csv", use_container_width=True)
