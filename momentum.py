"""
تبويبان: المناطق الأسبوعية المتداخلة، واختبار الزخم الشهري.

اختبار الزخم الشهري: شراء أقوى 5 أسهم وتبديلها أول كل شهر، وكاش إذا ضعف السوق.
القواعد ثابتة قبل رؤية النتائج. الترتيب من إغلاق الشهر السابق، والتنفيذ بافتتاح أول يوم.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

import app  # قائمة الأسهم
import swing_test as sw  # الهايكي وحساب المحفظة

TOP = 5
LOOKBACK = 126   # 6 أشهر
MARKET_MA = 200


def symbol_list():
    both = app.DEFAULT_SYMBOLS.split(",") + app.STRONG_UNIVERSE.split(",")
    return [s for s in dict.fromkeys(both) if s not in ("SPX", "NDX", "SPY", "QQQ")]


@st.cache_data(ttl=3600, show_spinner=False)
def load_bars(symbols: tuple) -> dict:
    """شموع يومية مغلقة لعشر سنوات."""
    out = {}
    now = pd.Timestamp.now(tz="America/New_York")
    for k in range(0, len(symbols), 20):
        chunk = list(symbols[k:k + 20])
        raw = yf.download(chunk, period="10y", interval="1d", group_by="ticker",
                          auto_adjust=True, progress=False, threads=True)
        for s in chunk:
            try:
                df = raw[s][["Open", "High", "Low", "Close", "Volume"]].dropna()
            except KeyError:
                continue
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            if len(df) and df.index[-1].date() == now.date() and now.hour < 16:
                df = df.iloc[:-1]
            if len(df) > LOOKBACK:
                out[s] = df
    return out


def load(symbols: tuple):
    """جدولا الافتتاح والإغلاق لاختبار الزخم."""
    bars = load_bars(symbols)
    return (pd.DataFrame({s: d["Open"] for s, d in bars.items()}).sort_index(),
            pd.DataFrame({s: d["Close"] for s, d in bars.items()}).sort_index())


def run(opens, closes, cost_pct):
    """يرجع منحنى الاستراتيجية، والصفقات، والمراكز الحالية، وعدد أشهر الكاش."""
    spy = closes["SPY"]
    ma = spy.rolling(MARKET_MA).mean()
    stocks = closes.drop(columns="SPY")
    strength = stocks / stocks.shift(LOOKBACK) - 1
    value = stocks.ffill()
    days = closes.index
    start = next((i for i in range(1, len(days))
                  if days[i].month != days[i - 1].month and not np.isnan(ma.iloc[i - 1])), None)
    if start is None:
        return None
    cost = cost_pct / 100
    cash, held, curve, trades = 1.0, {}, [], []
    months = cash_months = 0
    for i in range(start, len(days)):
        if days[i].month != days[i - 1].month:
            months += 1
            prev = i - 1  # كل القرار من بيانات اليوم السابق
            if spy.iloc[prev] > ma.iloc[prev]:
                wanted = list(strength.iloc[prev].dropna().nlargest(TOP).index)
            else:
                wanted = []
                cash_months += 1
            for s in list(held):
                if s in wanted:
                    continue
                price = opens[s].iloc[i]
                if np.isnan(price):
                    price = value[s].iloc[prev]
                pos = held.pop(s)
                cash += pos["shares"] * price * (1 - cost)
                trades.append({"symbol": s, "entry_date": pos["date"], "entry": pos["price"],
                               "exit_date": days[i], "exit": price,
                               "pct": (price * (1 - cost) / (pos["price"] * (1 + cost)) - 1) * 100})
            equity = cash + sum(p["shares"] * value[s].iloc[prev] for s, p in held.items())
            new = [s for s in wanted if s not in held and not np.isnan(opens[s].iloc[i])]
            for n, s in enumerate(new):
                money = min(equity / TOP, cash / (len(new) - n))
                price = opens[s].iloc[i]
                held[s] = {"shares": money / (price * (1 + cost)), "price": price, "date": days[i]}
                cash -= money
        curve.append(cash + sum(p["shares"] * value[s].iloc[i] for s, p in held.items()))
    now = [{"symbol": s, "entry_date": p["date"], "entry": p["price"], "now": value[s].iloc[-1]}
           for s, p in held.items()]
    return pd.Series(curve, index=days[start:]), trades, now, months, cash_months


def stats(curve):
    years = (curve.index[-1] - curve.index[0]).days / 365.25
    yearly = (curve.iloc[-1] / curve.iloc[0]) ** (1 / years) - 1
    drawdown = (1 - curve / curve.cummax()).max()
    monthly = curve.groupby(curve.index.to_period("M")).last().pct_change().dropna()
    return yearly * 100, drawdown * 100, monthly.min() * 100


def benchmarks(closes, index):
    stocks = closes.drop(columns="SPY")
    listed = (1 + stocks.pct_change(fill_method=None).mean(axis=1).fillna(0)).loc[index]
    listed.iloc[0] = 1
    return closes["SPY"].loc[index] / closes["SPY"].loc[index[0]], listed.cumprod()


# ───────────── العرض والطلب: منطقة أسبوعية متداخلة مع يومية ─────────────

ZONE_WEEKS = 156   # عمر المنطقة الأسبوعية
ZONE_DAYS = 60     # عمر المنطقة اليومية
NEAR = 0.03        # قائمة المراقبة: ضمن 3% فوق المنطقة
# (الاسم، هل تشترط تداخل منطقة يومية، الهدف كم ضعف ارتفاع المنطقة فوق سقفها)
# (الاسم، تداخل يومي، مضاعف الهدف، قوية SMC فقط: درجة A أو B ولمست مرة واحدة كحد أقصى)
VARIANTS = [("أسبوعية + يومية | قوية SMC", True, 2, True),
            ("أسبوعية + يومية | كل المناطق", True, 2, False),
            ("أسبوعية + يومية | هدف مرة واحدة", True, 1, False),
            ("أسبوعية بدون يومية | كل المناطق", False, 2, False)]
MAIN_ZONE = VARIANTS[0][0]
ALL_ZONE = VARIANTS[1][0]
GRADES = "ABCD"
FEATURES = ["سحب سيولة", "CHOCH", "كسر هيكل", "اندفاع قوي", "FVG", "خصم", "مع الترند", "قاعدة نظيفة"]


def weekly_bars(d):
    return d.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min",
                                    "Close": "last", "Volume": "sum"}).dropna()


def pivots(x, high, side=3):
    """قمم أو قيعان: أعلى/أدنى من 3 شموع قبلها وبعدها (تتأكد بعد 3 شموع)."""
    best = np.max if high else np.min
    return [m for m in range(side, len(x) - side) if x[m] == best(x[m - side:m + side + 1])]


def find_zones(bars):
    """منطقة طلب = آخر شمعة حمراء قبل إغلاق يكسر أعلى 10 شموع.
    الأعمدة: الشمعة، شمعة الكسر، شمعة الإلغاء، القاع، القمة، الدرجة، ثم خصائص SMC."""
    o, h, l, c = (bars[x].to_numpy(float) for x in ("Open", "High", "Low", "Close"))
    before = np.r_[c[0], c[:-1]]
    move = np.maximum(h - l, np.maximum(abs(h - before), abs(l - before)))
    atr = pd.Series(move).rolling(20, min_periods=10).mean().to_numpy()
    average = pd.Series(c).rolling(40, min_periods=20).mean().to_numpy()
    tops, bottoms = pivots(h, True), pivots(l, False)
    zones, used = [], set()
    for k in range(10, len(bars)):
        if not c[k] > h[k - 10:k].max():
            continue
        j = next((j for j in range(k - 1, max(k - 9, -1), -1) if c[j] < o[j]), None)
        if j is None or j in used or not h[j] > l[j] or np.isnan(atr[j]):
            continue
        used.add(j)
        below = np.nonzero(c[k + 1:] < l[j])[0]
        dead = k + 1 + below[0] if len(below) else len(bars)  # تموت بإغلاق تحتها
        high_before = [m for m in tops if m < j and m + 3 <= k]
        low_before = [m for m in bottoms if m < j - 3 and m + 3 <= j]
        bos = bool(high_before) and c[k] > h[high_before[-1]]
        choch = bos and len(high_before) > 1 and h[high_before[-1]] < h[high_before[-2]]
        sweep = bool(low_before) and l[max(j - 3, 0):j + 1].min() < l[low_before[-1]]
        impulse = bool(c[j + 1:k + 1].max() - h[j] >= atr[j])  # ابتعد عن القمة بحركة أسبوع معتاد
        fvg = any(l[m] > h[m - 2] for m in range(j + 2, k + 1))
        start = max(k - 52, 0)
        discount = (l[j] + h[j]) / 2 < (l[start:k + 1].min() + h[start:k + 1].max()) / 2
        trend = bool(c[k] > average[k])
        clean = bool(h[j] - l[j] <= 1.2 * atr[j])
        if sweep and choch and impulse and fvg:
            grade = 0
        elif bos and impulse and fvg:
            grade = 1
        elif impulse:
            grade = 2
        else:
            grade = 3
        zones.append((j, k, int(dead), l[j], h[j], grade, sweep, choch, bos, impulse, fvg, discount, trend, clean))
    return np.array(zones, float).reshape(-1, 6 + len(FEATURES))


def describe(z):
    return "، ".join(name for name, on in zip(FEATURES, z[6:]) if on) or "لا شيء"


def earlier_touches(p, z, i):
    """عدد مرات رجوع السعر للمنطقة الأسبوعية قبل اللمسة الحالية."""
    first = np.searchsorted(p["done"], int(z[1]), side="right")  # أول يوم بعد أسبوع الكسر
    inside = p["d"]["Low"].to_numpy()[first:i + 1] <= z[4]
    if not len(inside):
        return 0
    starts = int((inside & ~np.r_[False, inside[:-1]]).sum())
    return starts - 1 if inside[-1] else starts


def reversal_candles(d):
    """شمعة انعكاس: مطرقة، أو ابتلاع شرائي."""
    o, h, l, c = (d[x].to_numpy(float) for x in ("Open", "High", "Low", "Close"))
    body, size = np.abs(c - o), h - l
    lower = np.minimum(o, c) - l
    hammer = (size > 0) & (lower >= 2 * body) & (lower >= 0.5 * size) & (c >= h - size / 3)
    po, pc = np.r_[o[0], o[:-1]], np.r_[c[0], c[:-1]]
    engulf = (pc < po) & (c > o) & (o <= pc) & (c >= po)
    return hammer | engulf


def zone_prepare(d):
    w = weekly_bars(d)
    return {"d": d, "weekly": find_zones(w), "daily": find_zones(d), "turn": reversal_candles(d),
            "done": w.index.searchsorted(d.index)}  # عدد الأسابيع المغلقة قبل كل يوم


def alive_weekly(p, i):
    z, k = p["weekly"], p["done"][i] - 1  # آخر أسبوع مغلق
    return z[(z[:, 1] <= k) & (z[:, 2] > k) & (k - z[:, 0] <= ZONE_WEEKS)]


def alive_daily(p, i):
    """المناطق اليومية المعروفة قبل شمعة اليوم i ولم تكسر."""
    z = p["daily"]
    return z[(z[:, 1] < i) & (z[:, 2] > i) & (i - z[:, 0] <= ZONE_DAYS)]


def targets(low, high, mult):
    return high * (high / low) ** mult  # ارتفاع المنطقة كنسبة، مثل الشارت اللوغاريتمي


def setups(p, i, need_daily, strong):
    """المناطق التي لمستها شمعة انعكاس اليوم i."""
    d = p["d"]
    low, close = d["Low"].iat[i], d["Close"].iat[i]
    daily = alive_daily(p, i)
    found = []
    for z in alive_weekly(p, i):
        wl, wh = z[3], z[4]
        stop = wl * 0.995
        cross = daily[(daily[:, 3] <= wh) & (daily[:, 4] >= wl)]
        if need_daily:
            if not len(cross):
                continue
            touch = np.minimum(cross[:, 4], wh).max()  # سقف الجزء المشترك
        else:
            if len(cross):
                continue
            touch = wh
        if low <= touch and low > stop and close > wl:
            used = earlier_touches(p, z, i)
            if strong and (z[5] > 1 or used > 1):
                continue
            found.append({"low": wl, "high": wh, "stop": stop, "touch": touch, "grade": GRADES[int(z[5])],
                          "touches": used, "features": describe(z)})
    return sorted(found, key=lambda z: -z["high"])


def zone_walk(symbol, p, need_daily, mult, strong, cost_pct):
    d = p["d"]
    o, h, l, c = (d[x].to_numpy(float) for x in ("Open", "High", "Low", "Close"))
    dates = d.index
    trades, pos, signal = [], None, None
    for i in range(60, len(d)):
        if pos:
            exit_p, why = None, None
            if o[i] <= pos["stop"]:
                exit_p, why = o[i], "وقف بفجوة"
            elif o[i] >= pos["target"]:
                exit_p, why = o[i], "الهدف بفجوة"
            elif l[i] <= pos["stop"]:  # إذا تحقق الاثنان في يوم واحد نحسبه وقفاً
                exit_p, why = pos["stop"], "وقف"
            elif h[i] >= pos["target"]:
                exit_p, why = pos["target"], "الهدف"
            if exit_p is not None:
                trades.append(close_trade(pos, exit_p, dates[i], why, cost_pct))
                pos = None
            continue
        if not p["turn"][i]:
            continue
        found = setups(p, i, need_daily, strong)
        if not found:
            continue
        z = found[0]
        goal = targets(z["low"], z["high"], mult)
        base = {"symbol": symbol, "stop": z["stop"], "target": goal, "low": z["low"], "high": z["high"],
                "grade": z["grade"], "touches": z["touches"], "features": z["features"]}
        if i == len(d) - 1:
            if c[i] < goal:
                signal = {**base, "price": c[i], "date": dates[i]}
        elif pos is None and z["stop"] < o[i + 1] < targets(z["low"], z["high"], 1):
            # يدخل بافتتاح اليوم التالي، وتدار من ذلك اليوم
            pos = {**base, "signal": dates[i], "entry_date": dates[i + 1], "entry": o[i + 1],
                   "rank": c[i] / c[max(i - 126, 0)] - 1}
    if pos:
        trades.append(close_trade(pos, c[-1], dates[-1], "مفتوحة", cost_pct))
    return trades, signal


def close_trade(pos, exit_p, date, why, cost_pct):
    entry, stop = pos["entry"], pos["stop"]
    cost = (entry + exit_p) * cost_pct / 100
    return {"symbol": pos["symbol"], "grade": pos["grade"], "touches": pos["touches"],
            "features": pos["features"], "signal": pos["signal"], "entry_date": pos["entry_date"], "entry": entry,
            "stop": stop, "target": pos["target"], "exit_date": date, "exit": exit_p, "why": why,
            "rank": pos["rank"], "r": (exit_p - entry - cost) / (entry - stop),
            "pct": (exit_p - entry - cost) / entry * 100}


@st.cache_data(ttl=3600, show_spinner=False)
def zone_results(symbols: tuple, cost_pct: float):
    bars = load_bars(symbols)
    trades = {v[0]: [] for v in VARIANTS}
    signals, watch = [], []
    for s, d in bars.items():
        if s == "SPY" or len(d) < 300:
            continue
        p = zone_prepare(d)
        for name, need_daily, mult, strong in VARIANTS:
            t, signal = zone_walk(s, p, need_daily, mult, strong, cost_pct)
            trades[name] += t
            if signal and name == ALL_ZONE:
                signals.append(signal)
        # قائمة المراقبة: الجزء المشترك قريب تحت السعر الحالي
        price, i = d["Close"].iat[-1], len(d) - 1
        daily = alive_daily(p, i)
        for z in alive_weekly(p, i):
            wl, wh = z[3], z[4]
            cross = daily[(daily[:, 3] <= wh) & (daily[:, 4] >= wl)]
            if not len(cross):
                continue
            top = np.minimum(cross[:, 4], wh).max()
            bottom = max(wl, cross[:, 3].min())
            if wl < price <= top * (1 + NEAR):
                watch.append({"symbol": s, "grade": GRADES[int(z[5])], "touches": earlier_touches(p, z, i),
                              "features": describe(z), "price": price, "w_low": wl, "w_high": wh, "bottom": bottom, "top": top})
    return trades, signals, watch


def zone_chart(d, symbol, cost_pct):
    p = zone_prepare(d)
    part = d.iloc[-180:]
    fig = go.Figure(go.Candlestick(x=part.index, open=part.Open, high=part.High, low=part.Low,
                                   close=part.Close, name=symbol))
    i, price = len(d) - 1, d["Close"].iat[-1]
    weekly = sorted((z for z in alive_weekly(p, i) if z[3] < price), key=lambda z: -z[4])[:2]
    for n, z in enumerate(weekly):
        low, high = z[3], z[4]
        fig.add_annotation(x=part.index[-1], y=np.log10(high), text=GRADES[int(z[5])], showarrow=False)
        fig.add_shape(type="rect", x0=part.index[0], x1=part.index[-1], y0=low, y1=high,
                      fillcolor="green", opacity=0.15, line_width=0)
        for row in alive_daily(p, i):
            dl, dh = row[3], row[4]
            if dl <= high and dh >= low:
                fig.add_shape(type="rect", x0=part.index[0], x1=part.index[-1], y0=dl, y1=dh,
                              fillcolor="blue", opacity=0.2, line_width=0)
        if n == 0:
            for mult in (1, 2):
                goal = targets(low, high, mult)
                fig.add_shape(type="line", x0=part.index[0], x1=part.index[-1], y0=goal, y1=goal,
                              line=dict(color="teal", width=1))
    fig.update_layout(height=430, margin=dict(l=0, r=0, t=10, b=0), xaxis_rangeslider_visible=False,
                      showlegend=False, dragmode=False, yaxis_type="log")
    st.plotly_chart(fig, use_container_width=True)


def show_zones(symbols, capital, risk, cost):
    st.caption("منطقة طلب أسبوعية متداخلة مع يومية، ثم شمعة انعكاس (مطرقة أو ابتلاع) تلمسها. "
               "الدخول بافتتاح اليوم التالي، الوقف تحت المنطقة الأسبوعية، والهدف ضعف ارتفاعها فوق سقفها.")
    with st.spinner("جاري حساب المناطق على 10 سنوات (قد يأخذ دقيقتين)..."):
        trades, signals, watch = zone_results(symbols, cost)
        bars = load_bars(symbols)
    if not bars:
        st.error("تعذر تحميل البيانات، حاول بعد قليل.")
        return

    st.subheader("🆕 إشارات آخر إغلاق يومي")
    if not signals:
        st.write("لا توجد اليوم.")
    for s in signals:
        risk_share = s["price"] - s["stop"]
        shares = int(min(capital * risk / 100 / risk_share, capital * sw.MAX_POSITION / s["price"]))
        with st.container(border=True):
            st.markdown(f"### {s['symbol']} — درجة {s['grade']}"
                        + (" ⭐ قوية" if s["grade"] in "AB" and s["touches"] <= 1 else ""))
            st.caption(f"{s['features']} | لمسات سابقة: {s['touches']}")
            st.markdown(f"السعر **{s['price']:.2f}** | الوقف **{s['stop']:.2f}** | الهدف **{s['target']:.2f}** "
                        f"| العائد للمخاطرة **{(s['target'] - s['price']) / risk_share:.1f}** | الكمية **{shares}**")

    st.subheader("👀 قائمة المراقبة (ننتظر شمعة انعكاس)")
    if watch:
        watch = sorted(watch, key=lambda w: (w["grade"], w["price"] / w["top"]))
        st.dataframe(pd.DataFrame([{
            "الرمز": w["symbol"], "الدرجة": w["grade"], "لمسات": w["touches"], "السعر": f"{w['price']:.2f}",
            "المنطقة المشتركة": f"{w['bottom']:.2f} - {w['top']:.2f}",
            "الأسبوعية": f"{w['w_low']:.2f} - {w['w_high']:.2f}",
            "الهدف": f"{targets(w['w_low'], w['w_high'], 2):.2f}", "الخصائص": w["features"]} for w in watch]),
            use_container_width=True, hide_index=True)
    else:
        st.write("لا يوجد سهم قريب من منطقة متداخلة الآن.")

    st.subheader("📈 شارت المناطق")
    names = sorted(s for s in bars if s != "SPY" and len(bars[s]) >= 300)
    if names:
        first = watch[0]["symbol"] if watch else names[0]
        symbol = st.selectbox("السهم:", names, index=names.index(first))
        zone_chart(bars[symbol], symbol, cost)
        st.caption("الأخضر أسبوعية، الأزرق يومية، والخطان هدف مرة وضعف للمنطقة الأقرب.")

    st.subheader("🧪 الاختبار التاريخي")
    tables = {name: pd.DataFrame(t) for name, t in trades.items() if t}
    if not tables:
        st.write("لا توجد صفقات تاريخية.")
        return
    start = min(t.entry_date.min() for t in tables.values())
    days = pd.DatetimeIndex(sorted(set().union(*[set(d.index) for d in bars.values()])))
    days = days[days >= start]
    prices = pd.DataFrame({s: d["Close"] for s, d in bars.items()}).reindex(days).ffill()
    middle = days[len(days) // 2]
    rows, money, drawdown = [], [], {}
    for name, t in tables.items():
        closed = t[t.why != "مفتوحة"]
        rows.append({**group_row(name, t, middle),
                     "وصلت الهدف": f"{closed.why.str.startswith('الهدف').mean() * 100:.0f}%" if len(closed) else "-",
                     "أيام الاحتفاظ": f"{(t.exit_date - t.entry_date).dt.days.mean():.0f}"})
        curve, taken = sw.portfolio(t.to_dict("records"), prices, days, risk, cost)
        yearly, dd = sw.curve_stats(curve)
        drawdown[name] = dd
        money.append({"الطريقة": name, "العائد سنوياً": f"{yearly:+.1f}%", "أقصى تراجع": f"{dd:.1f}%",
                      "صفقات المحفظة": str(taken)})
    spy_hold, list_hold = benchmarks(prices, days)
    for name, curve in [("كل أسهم القائمة احتفاظ", list_hold), ("SPY احتفاظ", spy_hold)]:
        yearly, dd = sw.curve_stats(curve)
        money.append({"الطريقة": name, "العائد سنوياً": f"{yearly:+.1f}%", "أقصى تراجع": f"{dd:.1f}%",
                      "صفقات المحفظة": "-"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    if ALL_ZONE in tables:
        st.markdown("**حسب درجة المنطقة (كل المناطق)**")
        all_t = tables[ALL_ZONE]
        st.dataframe(pd.DataFrame([group_row(f"درجة {g}", all_t[all_t.grade == g], middle)
                                   for g in GRADES if (all_t.grade == g).any()]),
                     use_container_width=True, hide_index=True)
    st.markdown("**المحفظة (5 صفقات كحد أقصى) مقابل الاحتفاظ**")
    st.dataframe(pd.DataFrame(money), use_container_width=True, hide_index=True)

    t = tables.get(MAIN_ZONE)
    if t is None:
        st.write("لا توجد صفقات للمناطق القوية.")
        return
    checks = [("50 صفقة على الأقل", len(t) >= 50), ("متوسط R بعد التكلفة +0.15", t.r.mean() >= 0.15),
              ("النصفان موجبان", t.r[t.signal < middle].mean() > 0 and t.r[t.signal >= middle].mean() > 0),
              ("تراجع المحفظة 10% أو أقل", drawdown[MAIN_ZONE] <= 10)]
    st.markdown(f"### {'✅ اجتازت' if all(ok for _, ok in checks) else '❌ لم تجتز'} الشروط (القوية SMC)")
    for name, ok in checks:
        st.write(f"{'✅' if ok else '❌'} {name}")
    st.caption("قائمة الأسهم اختيرت من شركات نجحت، لذلك النتائج التاريخية أعلى من الواقع.")
    st.download_button("⬇️ تنزيل الصفقات", t.to_csv(index=False).encode("utf-8-sig"),
                       "zone_trades.csv", "text/csv", use_container_width=True)


def group_row(name, t, middle):
    return {"الطريقة": name, "الصفقات": len(t), "نسبة النجاح": f"{(t.r > 0).mean() * 100:.0f}%",
            "متوسط R": f"{t.r.mean():+.2f}",
            "بدون أفضل 5": f"{t.r.sort_values().iloc[:-5].mean():+.2f}" if len(t) > 5 else "-",
            "R النصف الأول": f"{t.r[t.signal < middle].mean():+.2f}",
            "R النصف الثاني": f"{t.r[t.signal >= middle].mean():+.2f}"}


def show_momentum(symbols, capital, cost):
    st.caption("أول يوم تداول بالشهر: نشتري أقوى 5 أسهم صعوداً في 6 أشهر بالتساوي. "
               "إذا كان SPY تحت متوسط 200 يوم نبقى كاش. لا يوجد وقف خسارة يومي.")
    with st.spinner("جاري تحميل 10 سنوات..."):
        opens, closes = load(symbols)
    result = run(opens, closes, cost) if "SPY" in closes else None
    if result is None:
        st.error("تعذر تحميل بيانات كافية، حاول بعد قليل.")
        return
    curve, trades, held, months, cash_months = result
    spy, listed = benchmarks(closes, curve.index)
    curves = {"الزخم الشهري": curve / curve.iloc[0], "كل أسهم القائمة": listed, "SPY": spy}

    st.write(f"الفترة: {curve.index[0]:%Y-%m-%d} إلى {curve.index[-1]:%Y-%m-%d} "
             f"({months} شهراً، منها {cash_months} كاش)")
    rows = []
    for name, c in curves.items():
        yearly, dd, worst = stats(c)
        rows.append({"الطريقة": name, "العائد سنوياً": f"{yearly:+.1f}%", "أقصى تراجع": f"{dd:.1f}%",
                     "أسوأ شهر": f"{worst:+.1f}%", "قيمة رأس المال آخر الفترة": f"{capital * c.iloc[-1]:,.0f}$"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    middle = len(curve) // 2
    halves = [(stats(curves["الزخم الشهري"].iloc[part])[0], stats(listed.iloc[part])[0])
              for part in (slice(None, middle), slice(middle, None))]
    mine, all_list = stats(curve), stats(listed)
    checks = [("العائد أعلى من الاحتفاظ بكل أسهم القائمة", mine[0] > all_list[0]),
              (f"النصف الأول: {halves[0][0]:+.1f}% مقابل {halves[0][1]:+.1f}%", halves[0][0] > halves[0][1]),
              (f"النصف الثاني: {halves[1][0]:+.1f}% مقابل {halves[1][1]:+.1f}%", halves[1][0] > halves[1][1]),
              ("أقصى تراجع لا يزيد عن تراجع SPY", mine[1] <= stats(spy)[1])]
    st.subheader(f"{'✅ اجتازت' if all(ok for _, ok in checks) else '❌ لم تجتز'} الشروط")
    for name, ok in checks:
        st.write(f"{'✅' if ok else '❌'} {name}")
    st.caption("قائمة الأسهم اختيرت اليوم من شركات نجحت، لذلك النتائج التاريخية أعلى من الواقع بكثير أحياناً.")

    st.subheader("العائد سنة بسنة")
    yearly_rows = {}
    for name, c in curves.items():
        ends = c.groupby(c.index.year).last()
        yearly_rows[name] = (ends / ends.shift().fillna(1) - 1) * 100
    table = pd.DataFrame(yearly_rows).apply(lambda col: col.map(lambda v: f"{v:+.1f}%"))
    table.insert(0, "السنة", table.index.astype(str))
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.caption("أول سنة وآخر سنة قد تكونان ناقصتين.")
    st.line_chart(pd.DataFrame(curves) * capital)

    st.subheader("📋 ما تمسكه الطريقة الآن")
    if held:
        st.dataframe(pd.DataFrame([{"الرمز": h["symbol"], "تاريخ الدخول": f"{h['entry_date']:%Y-%m-%d}",
                                    "الدخول": f"{h['entry']:.2f}", "الآن": f"{h['now']:.2f}",
                                    "الربح %": f"{(h['now'] / h['entry'] - 1) * 100:+.1f}%"} for h in held]),
                     use_container_width=True, hide_index=True)
    else:
        st.write("كاش (السوق تحت متوسط 200 يوم في آخر تبديل).")

    if trades:
        t = pd.DataFrame(trades)
        st.write(f"الصفقات المغلقة: {len(t)} | الرابحة {(t.pct > 0).mean() * 100:.0f}% | "
                 f"متوسط الصفقة {t.pct.mean():+.1f}% | أسوأ صفقة {t.pct.min():+.1f}%")
        st.download_button("⬇️ تنزيل الصفقات", t.to_csv(index=False).encode("utf-8-sig"),
                           "momentum_trades.csv", "text/csv", use_container_width=True)


def main():
    st.set_page_config(page_title="العرض والطلب", page_icon="🧱", layout="wide")
    st.markdown("<style>.block-container{direction:rtl;text-align:right}</style>", unsafe_allow_html=True)
    st.title("🧱 العرض والطلب والزخم")
    with st.sidebar:
        capital = st.number_input("رأس المال ($)", 500.0, 10_000_000.0, 10_000.0, 500.0)
        risk = st.number_input("المخاطرة لكل صفقة (%)", 0.1, 2.0, 0.5, 0.05)
        cost = st.number_input("العمولة + الانزلاق لكل طرف (%)", 0.0, 1.0, 0.05, 0.01)
        text = st.text_area("الرموز", ",".join(symbol_list()), height=200)
        if st.button("🔄 تحديث البيانات"):
            load_bars.clear()
            zone_results.clear()
    symbols = tuple(dict.fromkeys([s.strip().upper() for s in text.split(",") if s.strip()] + ["SPY"]))
    tab_zones, tab_momentum = st.tabs(["🧱 العرض والطلب", "📅 الزخم الشهري"])
    with tab_zones:
        show_zones(symbols, capital, risk, cost)
    with tab_momentum:
        show_momentum(symbols, capital, cost)


if __name__ == "__main__":
    main()
