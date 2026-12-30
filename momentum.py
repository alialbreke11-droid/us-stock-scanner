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


# ───────────── المناطق الأسبوعية المتداخلة ─────────────

ZONE_WEEKS = 156   # عمر المنطقة
TOUCH_DAYS = 10    # يجب لمس المنطقة خلال آخر 10 أيام
NEAR = 0.03        # قائمة المراقبة: ضمن 3% فوق المنطقة


def weekly_bars(d):
    return d.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min",
                                    "Close": "last", "Volume": "sum"}).dropna()


def find_zones(w):
    """منطقة = آخر أسبوع أحمر قبل إغلاق يكسر أعلى 10 أسابيع. تعرف بعد إغلاق أسبوع الكسر."""
    o, h, l, c, v = (w[x].to_numpy(float) for x in ("Open", "High", "Low", "Close", "Volume"))
    before = np.r_[c[0], c[:-1]]
    move = np.maximum(h - l, np.maximum(abs(h - before), abs(l - before)))
    atr = pd.Series(move).rolling(20, min_periods=10).mean().to_numpy()
    usual = pd.Series(v).shift().rolling(20, min_periods=10).mean().to_numpy()
    zones, used = [], set()
    for k in range(10, len(w)):
        if not c[k] > h[k - 10:k].max():
            continue
        j = next((j for j in range(k - 1, max(k - 9, -1), -1) if c[j] < o[j]), None)
        if j is None or j in used or np.isnan(atr[j]):
            continue
        used.add(j)
        dead = next((w.index[x] for x in range(k + 1, len(w)) if c[x] < l[j]), pd.Timestamp.max)
        zones.append({"start": w.index[j], "known": w.index[k], "dead": dead, "low": l[j], "high": h[j],
                      "strong": bool(c[k] - h[j] > 2 * atr[j]),
                      "volume": bool(v[j + 1:k + 1].max() >= 1.5 * usual[j + 1]) if not np.isnan(usual[j + 1]) else False})
    return zones


def overlaps(z, alive):
    return sum(o is not z and o["low"] <= z["high"] and o["high"] >= z["low"] for o in alive)


def zone_prepare(d):
    w = weekly_bars(d)
    w_up, w_low = sw.heikin_lines(w)
    d_up, _ = sw.heikin_lines(d)
    return {"d": d, "w": w, "zones": find_zones(w), "w_low": w_low,
            "trend": (w["Close"] > w["Close"].rolling(40).mean()).to_numpy(),
            "cross": sw.above_prev(d["Close"].to_numpy(), d_up)}


def zone_walk(symbol, p, cost_pct):
    """يمشي يوماً بيوم. يرجع الصفقات، وإشارة آخر يوم إن وجدت، والمناطق الحية الآن."""
    d, w = p["d"], p["w"]
    o, h, l, c = (d[x].to_numpy(float) for x in ("Open", "High", "Low", "Close"))
    dates, wdates = d.index, w.index
    done = wdates.searchsorted(dates)  # عدد الأسابيع المغلقة قبل كل يوم
    trades, pos, signal, state = [], None, None, {}
    alive = []
    for i in range(1, len(d)):
        k = done[i] - 1  # آخر أسبوع مغلق
        if k < 40:
            continue
        alive = [z for z in p["zones"] if z["known"] <= wdates[k] < z["dead"] and (k - wdates.get_loc(z["start"])) <= ZONE_WEEKS]
        # عدد مرات اللمس
        for z in alive:
            s = state.setdefault(id(z), {"inside": False, "touches": 0, "last": -999})
            inside = l[i] <= z["high"]
            if inside:
                if not s["inside"]:
                    s["touches"] += 1
                s["last"] = i
            s["inside"] = inside

        if pos:  # إدارة الصفقة
            exit_p, why = None, None
            if o[i] <= pos["stop"]:
                exit_p, why = o[i], "وقف بفجوة"
            elif done[i] != done[i - 1] and k >= 1:  # أول يوم بعد إغلاق الأسبوع
                line = p["w_low"][k - 1]
                pos["armed"] = pos["armed"] or line >= pos["entry"]
                if pos["armed"] and w["Close"].iloc[k] < line:
                    exit_p, why = o[i], "الخط الأسبوعي"
            if exit_p is None and l[i] <= pos["stop"]:
                exit_p, why = pos["stop"], "وقف"
            if exit_p is not None:
                trades.append(close_trade(pos, exit_p, dates[i], why, cost_pct))
                pos = None
            continue

        if not (p["cross"][i] and not p["cross"][i - 1]):
            continue
        best = None
        for z in alive:
            s = state[id(z)]
            stop = z["low"] * 0.995
            if i - s["last"] > TOUCH_DAYS or not c[i] > stop or l[i - TOUCH_DAYS:i + 1].min() <= stop:
                continue
            flags = {"overlap": overlaps(z, alive) > 0, "strong": z["strong"], "fresh": s["touches"] == 1,
                     "volume": z["volume"], "trend": bool(p["trend"][k])}
            score = sum(flags.values())
            if best is None or score > best["score"]:
                best = {"symbol": symbol, "score": score, "overlap": flags["overlap"], "stop": stop,
                        "low": z["low"], "high": z["high"]}
        if best is None:
            continue
        if i == len(d) - 1:
            signal = {**best, "price": c[i], "date": dates[i]}
        elif o[i + 1] > best["stop"]:
            # يدخل بافتتاح اليوم التالي، وتدار من ذلك اليوم
            pos = {**best, "signal": dates[i], "entry_date": dates[i + 1], "entry": o[i + 1], "armed": False,
                   "rank": c[i] / c[max(i - 126, 0)] - 1}
    if pos:
        trades.append(close_trade(pos, c[-1], dates[-1], "مفتوحة", cost_pct))
    now = [{**z, "score": sum([overlaps(z, alive) > 0, z["strong"], state.get(id(z), {}).get("touches", 0) == 0
                                or (state[id(z)]["touches"] == 1 and state[id(z)]["inside"]),
                                z["volume"], bool(p["trend"][done[-1] - 1])]),
            "overlap": overlaps(z, alive) > 0} for z in alive]
    return trades, signal, now


def close_trade(pos, exit_p, date, why, cost_pct):
    entry, stop = pos["entry"], pos["stop"]
    cost = (entry + exit_p) * cost_pct / 100
    return {"symbol": pos["symbol"], "score": pos["score"], "overlap": pos["overlap"], "signal": pos["signal"],
            "entry_date": pos["entry_date"], "entry": entry, "stop": stop, "exit_date": date, "exit": exit_p,
            "why": why, "rank": pos["rank"], "r": (exit_p - entry - cost) / (entry - stop),
            "pct": (exit_p - entry - cost) / entry * 100}


@st.cache_data(ttl=3600, show_spinner=False)
def zone_results(symbols: tuple, cost_pct: float):
    bars = load_bars(symbols)
    trades, signals, zones = [], [], {}
    for s, d in bars.items():
        if s == "SPY" or len(d) < 300:
            continue
        t, signal, now = zone_walk(s, zone_prepare(d), cost_pct)
        trades += t
        if signal:
            signals.append(signal)
        zones[s] = now
    return trades, signals, zones


def group_row(name, t, middle):
    if t.empty:
        return {"المجموعة": name, "الصفقات": 0}
    return {"المجموعة": name, "الصفقات": len(t), "نسبة النجاح": f"{(t.r > 0).mean() * 100:.0f}%",
            "متوسط R": f"{t.r.mean():+.2f}",
            "بدون أفضل 5": f"{t.r.sort_values().iloc[:-5].mean():+.2f}" if len(t) > 5 else "-",
            "R النصف الأول": f"{t.r[t.signal < middle].mean():+.2f}",
            "R النصف الثاني": f"{t.r[t.signal >= middle].mean():+.2f}",
            "متوسط % للصفقة": f"{t.pct.mean():+.2f}%"}


def zone_chart(d, zones, symbol):
    w = weekly_bars(d).iloc[-156:]
    fig = go.Figure(go.Candlestick(x=w.index, open=w.Open, high=w.High, low=w.Low, close=w.Close, name=symbol))
    for z in zones:
        color = "green" if z["score"] >= 4 else "orange" if z["score"] == 3 else "gray"
        fig.add_shape(type="rect", x0=max(z["start"], w.index[0]), x1=w.index[-1], y0=z["low"], y1=z["high"],
                      fillcolor=color, opacity=0.25, line_width=0)
        fig.add_annotation(x=w.index[-1], y=z["high"], text=f"{z['score']}/5", showarrow=False)
    fig.update_layout(height=430, margin=dict(l=0, r=0, t=10, b=0), xaxis_rangeslider_visible=False,
                      showlegend=False, dragmode=False)
    st.plotly_chart(fig, use_container_width=True)


def show_zones(symbols, capital, risk, cost):
    st.caption("النقاط: تداخل، انطلاقة قوية، لم تلمس من قبل، حجم عالٍ، اتجاه صاعد. "
               "دخول: لمس المنطقة ثم إغلاق يومي فوق خط الهايكي. وقف تحت المنطقة. "
               "خروج: إغلاق أسبوعي تحت خط الهايكي الأسبوعي بعد ارتفاعه فوق الدخول.")
    with st.spinner("جاري حساب المناطق على 10 سنوات (قد يأخذ دقيقتين)..."):
        trades, signals, zones = zone_results(symbols, cost)
        bars = load_bars(symbols)
    if not zones:
        st.error("تعذر تحميل البيانات، حاول بعد قليل.")
        return

    st.subheader("🆕 إشارات آخر إغلاق يومي")
    if not signals:
        st.write("لا توجد اليوم.")
    for s in sorted(signals, key=lambda s: -s["score"]):
        shares = int(min(capital * risk / 100 / (s["price"] - s["stop"]), capital * sw.MAX_POSITION / s["price"]))
        with st.container(border=True):
            st.markdown(f"### {s['symbol']} — القوة {s['score']}/5" + (" — متداخلة 🧱" if s["overlap"] else ""))
            st.markdown(f"السعر **{s['price']:.2f}** | الوقف **{s['stop']:.2f}** "
                        f"({(s['stop'] / s['price'] - 1) * 100:.1f}%) | الكمية **{shares}**")

    st.subheader("👀 قائمة المراقبة (مناطق متداخلة قريبة من السعر)")
    watch = []
    for s, items in zones.items():
        price = bars[s]["Close"].iloc[-1]
        for z in items:
            if z["overlap"] and z["low"] <= price <= z["high"] * (1 + NEAR):
                watch.append({"الرمز": s, "القوة": f"{z['score']}/5", "السعر": f"{price:.2f}",
                              "المنطقة": f"{z['low']:.2f} - {z['high']:.2f}",
                              "متداخلة": "نعم" if z["overlap"] else "لا"})
    if watch:
        st.dataframe(pd.DataFrame(watch), use_container_width=True, hide_index=True)
    else:
        st.write("لا يوجد سهم قريب من منطقة متداخلة الآن.")

    st.subheader("📈 شارت المناطق")
    with_zones = sorted(s for s, z in zones.items() if z)
    if with_zones:
        first = watch[0]["الرمز"] if watch else with_zones[0]
        symbol = st.selectbox("السهم:", with_zones, index=with_zones.index(first))
        zone_chart(bars[symbol], zones[symbol], symbol)

    st.subheader("🧪 هل نقاط القوة تفيد فعلاً؟")
    if not trades:
        st.write("لا توجد صفقات تاريخية.")
        return
    t = pd.DataFrame(trades)
    middle = t.signal.min() + (t.signal.max() - t.signal.min()) / 2
    weak, high = t[t.score <= 2], t[t.score >= 4]
    st.dataframe(pd.DataFrame([
        group_row("قوة 0-2", weak, middle), group_row("قوة 3", t[t.score == 3], middle),
        group_row("قوة 4-5", high, middle), group_row("متداخلة", t[t.overlap], middle),
        group_row("غير متداخلة", t[~t.overlap], middle), group_row("كل الصفقات", t, middle),
    ]), use_container_width=True, hide_index=True)

    st.markdown("**المحفظة (5 صفقات كحد أقصى) مقابل الاحتفاظ**")
    days_all = pd.DatetimeIndex(sorted(set().union(*[set(d.index) for d in bars.values()])))
    days_all = days_all[days_all >= t.entry_date.min()]
    prices = pd.DataFrame({s: d["Close"] for s, d in bars.items()}).reindex(days_all).ffill()
    spy_hold, list_hold = benchmarks(prices, days_all)
    rows = []
    for name, group in [("المتداخلة", t[t.overlap]), ("كل الصفقات", t)]:
        if group.empty:
            continue
        curve, taken = sw.portfolio(group.to_dict("records"), prices, days_all, risk, cost)
        yearly, dd = sw.curve_stats(curve)
        held = (group.exit_date - group.entry_date).dt.days.mean()
        rows.append({"الطريقة": name, "العائد سنوياً": f"{yearly:+.1f}%", "أقصى تراجع": f"{dd:.1f}%",
                     "صفقات المحفظة": str(taken), "أيام الاحتفاظ": f"{held:.0f}"})
    for name, curve in [("كل أسهم القائمة احتفاظ", list_hold), ("SPY احتفاظ", spy_hold)]:
        yearly, dd = sw.curve_stats(curve)
        rows.append({"الطريقة": name, "العائد سنوياً": f"{yearly:+.1f}%", "أقصى تراجع": f"{dd:.1f}%",
                     "صفقات المحفظة": "-", "أيام الاحتفاظ": "-"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    checks = [("50 صفقة على الأقل بقوة 4-5", len(high) >= 50)]
    if len(high):
        checks += [("متوسط R بعد التكلفة +0.15", high.r.mean() >= 0.15),
                   ("النصفان موجبان", high.r[high.signal < middle].mean() > 0 and high.r[high.signal >= middle].mean() > 0),
                   ("القوية أربح من الضعيفة (0-2)", len(weak) > 0 and high.r.mean() > weak.r.mean())]
        calendar = pd.DatetimeIndex(sorted(set().union(*[set(d.index) for d in bars.values()])))
        calendar = calendar[calendar >= t.entry_date.min()]
        closes = pd.DataFrame({s: d["Close"] for s, d in bars.items()}).reindex(calendar).ffill()
        curve, taken = sw.portfolio(high.to_dict("records"), closes, calendar, risk, cost)
        yearly, dd = sw.curve_stats(curve)
        checks.append(("تراجع المحفظة 10% أو أقل", dd <= 10))
        st.write(f"محفظة صفقات 4-5: العائد سنوياً **{yearly:+.1f}%**، أقصى تراجع **{dd:.1f}%**، صفقات {taken}")
    st.markdown(f"### {'✅ اجتازت' if all(ok for _, ok in checks) else '❌ لم تجتز'} الشروط")
    for name, ok in checks:
        st.write(f"{'✅' if ok else '❌'} {name}")
    st.caption("قائمة الأسهم اختيرت من شركات نجحت، لذلك النتائج التاريخية أعلى من الواقع.")
    st.download_button("⬇️ تنزيل صفقات المناطق", t.to_csv(index=False).encode("utf-8-sig"),
                       "zone_trades.csv", "text/csv", use_container_width=True)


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
    st.set_page_config(page_title="المناطق الأسبوعية", page_icon="🧱", layout="wide")
    st.markdown("<style>.block-container{direction:rtl;text-align:right}</style>", unsafe_allow_html=True)
    st.title("🧱 المناطق الأسبوعية والزخم")
    with st.sidebar:
        capital = st.number_input("رأس المال ($)", 500.0, 10_000_000.0, 10_000.0, 500.0)
        risk = st.number_input("المخاطرة لكل صفقة (%)", 0.1, 2.0, 0.5, 0.05)
        cost = st.number_input("العمولة + الانزلاق لكل طرف (%)", 0.0, 1.0, 0.05, 0.01)
        text = st.text_area("الرموز", ",".join(symbol_list()), height=200)
        if st.button("🔄 تحديث البيانات"):
            load_bars.clear()
            zone_results.clear()
    symbols = tuple(dict.fromkeys([s.strip().upper() for s in text.split(",") if s.strip()] + ["SPY"]))
    tab_zones, tab_momentum = st.tabs(["🧱 المناطق الأسبوعية", "📅 الزخم الشهري"])
    with tab_zones:
        show_zones(symbols, capital, risk, cost)
    with tab_momentum:
        show_momentum(symbols, capital, cost)


if __name__ == "__main__":
    main()
