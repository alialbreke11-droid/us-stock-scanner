"""
ماسح الأسبوع والأسبوعين - شراء فقط على الفريم اليومي.
القواعد ثابتة ومحددة قبل الاختبار، وتُقارن بالدخول العشوائي لنفس الأسهم.
"""
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf

import app  # قائمة الأسهم والشارت

HOLD_DAYS = 10      # أقصى مدة احتفاظ (أيام تداول)
STOP_ATR = 2.0
TARGET_ATR = 3.0
SLOTS = 5           # أقصى عدد صفقات مفتوحة
MAX_POSITION = 0.2  # أقصى حصة للسهم من الحساب
RULES = {"اختراق": "إغلاق فوق أعلى 20 يوماً مع حجم تداول قوي",
         "تصحيح": "هبوط قصير حاد داخل اتجاه صاعد (RSI يومين تحت 10)"}
RANDOM = "دخول عشوائي (للمقارنة)"


def symbol_list():
    both = app.DEFAULT_SYMBOLS.split(",") + app.STRONG_UNIVERSE.split(",")
    return [s for s in dict.fromkeys(both) if s not in ("SPX", "NDX")]


@st.cache_data(ttl=900, show_spinner=False)
def load(symbols: tuple) -> dict:
    raw = yf.download(list(symbols), period="6y", interval="1d", group_by="ticker",
                      auto_adjust=True, progress=False, threads=True)
    now = pd.Timestamp.now(tz="America/New_York")
    out = {}
    for s in symbols:
        try:
            df = raw[s][["Open", "High", "Low", "Close", "Volume"]].dropna()
        except KeyError:
            continue
        if df.empty:
            continue
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        # شمعة اليوم لا تحتسب قبل إغلاق السوق
        if df.index[-1].date() == now.date() and now.hour < 16:
            df = df.iloc[:-1]
        if len(df) > 260:
            out[s] = df
    return out


def signals(df: pd.DataFrame, market: pd.Series) -> dict:
    """إشارات كل يوم، وكل يوم يستخدم بياناته وما قبله فقط."""
    c, h, lo, v = df["Close"], df["High"], df["Low"], df["Volume"]
    prev = c.shift()
    tr = pd.concat([h - lo, (h - prev).abs(), (lo - prev).abs()], axis=1).max(axis=1)
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=0.5, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean()
    rsi2 = 100 * up / (up + down)
    s50, s200 = c.rolling(50).mean(), c.rolling(200).mean()
    base = (c > s200) & (s50 > s200) & market.reindex(df.index).ffill().fillna(0).astype(bool)
    return {
        "atr": tr.rolling(14).mean().to_numpy(),
        "rank": (c / c.shift(126) - 1).to_numpy(),
        "اختراق": (base & (c > h.shift().rolling(20).max()) & (v > 1.2 * v.shift().rolling(20).mean())).to_numpy(),
        "تصحيح": (base & (rsi2 < 10)).to_numpy(),
        RANDOM: base.to_numpy(),
    }


def trades_for(symbol, df, sig, rule, cost_pct):
    o, h, lo, c = (df[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    atr, flags, idx = sig["atr"], sig[rule], df.index
    out, i, n = [], 252, len(df)
    while i < n - 1:
        if not flags[i] or not atr[i] > 0:
            i += 1
            continue
        e = i + 1  # الدخول بافتتاح اليوم التالي
        entry = o[e]
        stop, target = entry - STOP_ATR * atr[i], entry + TARGET_ATR * atr[i]
        exit_p, x = None, e
        for x in range(e, min(n, e + HOLD_DAYS)):
            if x > e and o[x] <= stop:
                exit_p, why = o[x], "وقف بفجوة"
            elif x > e and o[x] >= target:
                exit_p, why = o[x], "هدف"
            elif lo[x] <= stop:  # لو لمس الاثنين نحسبها وقفاً
                exit_p, why = stop, "وقف"
            elif h[x] >= target:
                exit_p, why = target, "هدف"
            elif x == e + HOLD_DAYS - 1:
                exit_p, why = c[x], "انتهت المدة"
            if exit_p is not None:
                break
        if exit_p is None:  # لا تزال مفتوحة
            break
        cost = (entry + exit_p) * cost_pct / 100
        out.append({"symbol": symbol, "signal": idx[i], "entry_date": idx[e], "exit_date": idx[x],
                    "entry": entry, "stop": stop, "exit": exit_p, "why": why,
                    "r": (exit_p - entry - cost) / (entry - stop),
                    "pct": (exit_p - entry - cost) / entry * 100,
                    "rank": sig["rank"][i]})
        i = x
    return out


def portfolio(trades, data, calendar, risk_pct, cost_pct):
    """محفظة واحدة: حد أقصى للصفقات، وحجم محسوب من المخاطرة، وتقييم يومي."""
    by_entry = {}
    for t in trades:
        by_entry.setdefault(t["entry_date"], []).append(t)
    closes = pd.DataFrame({s: d["Close"] for s, d in data.items()}).reindex(calendar).ffill()
    cash, equity, open_pos, curve, taken = 1.0, 1.0, {}, [], 0
    for day in calendar:
        for t in sorted(by_entry.get(day, []), key=lambda t: -np.nan_to_num(t["rank"])):
            if len(open_pos) >= SLOTS or t["symbol"] in open_pos:
                continue
            shares = min(equity * risk_pct / 100 / (t["entry"] - t["stop"]),
                         equity * MAX_POSITION / t["entry"], cash / (t["entry"] * (1 + cost_pct / 100)))
            if shares <= 0:
                continue
            cash -= shares * t["entry"] * (1 + cost_pct / 100)
            open_pos[t["symbol"]] = (shares, t)
            taken += 1
        for s, (shares, t) in list(open_pos.items()):
            if t["exit_date"] <= day:
                cash += shares * t["exit"] * (1 - cost_pct / 100)
                del open_pos[s]
        equity = cash + sum(sh * closes.at[day, s] for s, (sh, _) in open_pos.items())
        curve.append(equity)
    return pd.Series(curve, index=calendar), taken


def curve_stats(curve):
    years = (curve.index[-1] - curve.index[0]).days / 365.25
    yearly = (curve.iloc[-1] / curve.iloc[0]) ** (1 / years) - 1
    drawdown = 1 - curve / curve.cummax()
    return yearly * 100, drawdown.max() * 100


def run_backtest(data, sigs, calendar, risk_pct, cost_pct):
    rows, results = [], {}
    for rule in [*RULES, RANDOM]:
        trades = [t for s, d in data.items() for t in trades_for(s, d, sigs[s], rule, cost_pct)]
        if not trades:
            continue
        t = pd.DataFrame(trades).sort_values("signal").reset_index(drop=True)
        middle = calendar[len(calendar) // 2]
        curve, taken = portfolio(trades, data, calendar, risk_pct, cost_pct)
        yearly, dd = curve_stats(curve)
        gains, losses = t.r[t.r > 0].sum(), -t.r[t.r < 0].sum()
        results[rule] = {"n": len(t), "avg": t.r.mean(), "first": t.r[t.signal < middle].mean(),
                         "second": t.r[t.signal >= middle].mean(), "dd": dd, "yearly": yearly}
        rows.append({"القاعدة": rule, "الصفقات": len(t), "نسبة النجاح": f"{(t.r > 0).mean() * 100:.0f}%",
                     "متوسط R": f"{t.r.mean():+.2f}", "متوسط % للصفقة": f"{t.pct.mean():+.2f}%",
                     "معامل الربح": f"{gains / losses:.2f}" if losses else "-",
                     "R النصف الأول": f"{results[rule]['first']:+.2f}",
                     "R النصف الثاني": f"{results[rule]['second']:+.2f}",
                     "عائد المحفظة سنوياً": f"{yearly:+.1f}%", "أقصى تراجع": f"{dd:.1f}%",
                     "صفقات المحفظة": taken})
    # مقارنة: الشراء والاحتفاظ
    closes = pd.DataFrame({s: d["Close"] for s, d in data.items()}).reindex(calendar)
    for name, curve in [("SPY شراء واحتفاظ", closes["SPY"].ffill() if "SPY" in closes else None),
                        ("كل أسهم القائمة احتفاظ", (1 + closes.pct_change(fill_method=None).mean(axis=1).fillna(0)).cumprod())]:
        if curve is not None:
            yearly, dd = curve_stats(curve.dropna())
            rows.append({"القاعدة": name, "عائد المحفظة سنوياً": f"{yearly:+.1f}%", "أقصى تراجع": f"{dd:.1f}%"})
    return pd.DataFrame(rows).fillna(""), results


def verdict(results, rule):
    r, base = results.get(rule), results.get(RANDOM)
    if not r or not base:
        return False, []
    checks = [
        ("50 صفقة على الأقل", r["n"] >= 50),
        ("متوسط R بعد التكلفة +0.15", r["avg"] >= 0.15),
        ("النصفان موجبان", r["first"] > 0 and r["second"] > 0),
        ("أفضل من الدخول العشوائي بـ 0.05R", r["avg"] - base["avg"] >= 0.05),
        ("تراجع المحفظة 10% أو أقل", r["dd"] <= 10),
    ]
    return all(ok for _, ok in checks), checks


def main():
    st.set_page_config(page_title="ماسح الأسبوعين", page_icon="📆", layout="wide")
    st.markdown("<style>.block-container{direction:rtl;text-align:right}</style>", unsafe_allow_html=True)
    st.title("📆 ماسح الأسبوع والأسبوعين")
    st.caption("شراء فقط على الفريم اليومي. الدخول بافتتاح اليوم التالي، والخروج بالهدف أو الوقف أو بعد 10 أيام تداول.")

    with st.sidebar:
        capital = st.number_input("رأس المال ($)", 500.0, 10_000_000.0, 10_000.0, 500.0)
        risk = st.number_input("المخاطرة لكل صفقة (%)", 0.1, 2.0, 0.5, 0.05)
        cost = st.number_input("العمولة + الانزلاق لكل طرف (%)", 0.0, 1.0, 0.05, 0.01)
        text = st.text_area("الرموز", ",".join(symbol_list()), height=200)

    symbols = tuple(dict.fromkeys([s.strip().upper() for s in text.split(",") if s.strip()] + ["SPY"]))
    with st.spinner("جاري تحميل البيانات..."):
        data = load(symbols)
    if "SPY" not in data:
        st.error("تعذر تحميل البيانات من yfinance، حاول بعد قليل.")
        return
    spy = data["SPY"]["Close"]
    market = (spy > spy.rolling(50).mean()).astype(int)
    sigs = {s: signals(d, market) for s, d in data.items()}
    calendar = data["SPY"].index[252:]

    tab_now, tab_test = st.tabs(["🟢 فرص اليوم", "🧪 الاختبار التاريخي (5 سنوات)"])

    with tab_test:
        if st.button("🧪 شغل الاختبار", type="primary", use_container_width=True):
            with st.spinner("جاري الاختبار..."):
                st.session_state["week_bt"] = run_backtest(data, sigs, calendar, risk, cost)
        if "week_bt" in st.session_state:
            table, results = st.session_state["week_bt"]
            st.dataframe(table, use_container_width=True, hide_index=True)
            for rule in RULES:
                ok, checks = verdict(results, rule)
                st.subheader(f"{'✅' if ok else '❌'} {rule}")
                for name, passed in checks:
                    st.write(f"{'✅' if passed else '❌'} {name}")
        st.caption("تنبيه: قائمة الأسهم اختيرت اليوم من شركات نجحت، لذلك النتائج التاريخية أعلى من الواقع. "
                   "المقارنة العادلة هي مع الدخول العشوائي واحتفاظ القائمة، لا مع الصفر.")

    with tab_now:
        st.write(f"آخر إغلاق: **{spy.index[-1]:%Y-%m-%d}** — "
                 f"السوق (SPY فوق متوسط 50): **{'صاعد ✅' if market.iloc[-1] else 'غير مناسب ⛔'}**")
        if not market.iloc[-1]:
            st.info("لا شراء الآن: السوق العام تحت متوسطه.")
        results = st.session_state.get("week_bt", (None, {}))[1]
        for rule, meaning in RULES.items():
            st.subheader(rule)
            st.caption(meaning)
            if not results:
                st.warning("لم تُختبر بعد. شغّل الاختبار التاريخي قبل الاعتماد عليها.")
            elif verdict(results, rule)[0]:
                st.success("اجتازت الشروط تاريخياً (وليس ضماناً). تابعها ورقياً أولاً.")
            else:
                st.error("لم تجتز الشروط: للمشاهدة فقط، لا تدخلها بمال.")
            found = [s for s in data if sigs[s][rule][-1]]
            found.sort(key=lambda s: -np.nan_to_num(sigs[s]["rank"][-1]))
            if not found:
                st.write("لا توجد فرص اليوم.")
            for s in found[:10]:
                card(s, rule, data[s], sigs[s]["atr"][-1], capital, risk)


def card(symbol, rule, df, atr, capital, risk):
    price = float(df["Close"].iloc[-1])
    stop, target = price - STOP_ATR * atr, price + TARGET_ATR * atr
    shares = int(min(capital * risk / 100 / (price - stop), capital * MAX_POSITION / price))
    with st.container(border=True):
        st.markdown(f"### {symbol}")
        st.markdown(f"الدخول قرب **{price:.2f}** | الوقف **{stop:.2f}** ({(stop / price - 1) * 100:.1f}%) | "
                    f"الهدف **{target:.2f}** (+{(target / price - 1) * 100:.1f}%)")
        st.markdown(f"الكمية: **{shares}** سهم (≈ {shares * price:,.0f}$) | الخسارة عند الوقف ≈ "
                    f"{shares * (price - stop):,.0f}$ | أقصى مدة: {HOLD_DAYS} أيام تداول")
        st.caption("يُحسب الوقف والهدف من سعر دخولك الفعلي بنفس المسافة. تأكد من موعد إعلان أرباح الشركة.")
        st.link_button("فتح في TradingView",
                       f"https://www.tradingview.com/chart/?symbol={app.TV_CODES.get(symbol, symbol)}&interval=D",
                       use_container_width=True)
        if st.toggle("عرض الشارت", key=f"{rule}-{symbol}"):
            components.html(app.lines_chart(df, {"used": [], "price": price, "stop": stop, "target": target}),
                            height=420)


if __name__ == "__main__":
    main()
