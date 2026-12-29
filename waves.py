"""Wolfe-wave screener (buy only): 7 conditions across 1h / 15m / 5m / 2m.

Every rule uses only candles that were closed at that moment.
"""
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import app  # reuses the symbol list and the chart

STEPS = ["اتجاه السوق 1H", "موجة إليوت 3 (15M)", "موجة الذيب (15M)",
         "سحب السيولة 5M", "CHoCH / MSS 2M", "OB + FVG 2M", "تأكيد الدخول 2M"]
MINUTES = {"2m": 2, "5m": 5, "15m": 15, "1h": 60}


def fractals(df, k):
    """Raw swing points (index, price, 'H'|'L'); each is known k bars later."""
    h, l = df["High"].to_numpy(), df["Low"].to_numpy()
    for i in range(k, len(df) - k):
        if h[i] == h[i - k:i + k + 1].max():
            yield i, h[i], "H"
        if l[i] == l[i - k:i + k + 1].min():
            yield i, l[i], "L"


def add_pivot(out, point):
    """Keep swings alternating: a more extreme same-side point replaces the last."""
    if out and out[-1][2] == point[2]:
        better = point[1] >= out[-1][1] if point[2] == "H" else point[1] <= out[-1][1]
        if better:
            out[-1] = point
    else:
        out.append(point)


def pivots(df, k):
    out = []
    for point in fractals(df, k):
        add_pivot(out, point)
    return out


def line(a, b, x):
    return a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0])


def wolfe_candidates(m15, k=3):
    """Bullish points 1-4 (point 5 comes later), inside an Elliott wave 2."""
    low, high = m15["Low"].to_numpy(), m15["High"].to_numpy()
    out = []
    piv, seen = [], set()
    for point in fractals(m15, k):  # in time order, so nothing repaints
        add_pivot(piv, point)
        if len(piv) < 4 or piv[-1][2] != "H":
            continue
        p = piv[-4:]
        end = point[0] + k + 1  # bars known when this swing was confirmed
        p1, p2, p3, p4 = p
        if p[0][2] != "L" or p4[0] in seen:
            continue
        falling = p3[1] < p1[1] and p1[1] < p4[1] < p2[1]
        converging = (p4[1] - p2[1]) / (p4[0] - p2[0]) < (p3[1] - p1[1]) / (p3[0] - p1[0])
        if not (falling and converging):
            continue
        seen.add(p4[0])
        # Elliott: wave 0 -> wave 1 top, then this structure is wave 2
        a = max(0, p1[0] - 150)
        if p1[0] - a < 10:
            continue
        top = a + int(np.argmax(high[a:p2[0] + 1]))
        zero = a + int(np.argmin(low[a:top + 1]))
        wave0, wave1 = low[zero], high[top]
        if wave1 <= wave0 or top >= p3[0]:
            continue
        out.append({"p": p, "known": end - 1, "wave0": wave0, "wave1": wave1})
    return out


def bar_end(df, tf):
    return df.index + pd.Timedelta(minutes=MINUTES[tf])


def analyze(m15, m5, m2, market):
    """Return every setup found, with how far it progressed (stage 1-7)."""
    if min(len(m15), len(m5), len(m2)) < 100 or len(market) < 60:
        return []
    ema = market["Close"].ewm(span=50, adjust=False).mean()
    up = (market["Close"] > ema) & (ema > ema.shift(5))
    up_times = bar_end(market, "1h")
    end15, end5, end2 = bar_end(m15, "15m"), bar_end(m5, "5m"), bar_end(m2, "2m")
    low5, close5 = m5["Low"].to_numpy(), m5["Close"].to_numpy()
    o, h, l, c = (m2[x].to_numpy() for x in ["Open", "High", "Low", "Close"])
    swings5 = [x for x in pivots(m5, 3) if x[2] == "L"]
    swings2 = [x for x in pivots(m2, 3) if x[2] == "H"]
    results = []

    for w in wolfe_candidates(m15):
        p1, p2, p3, p4 = w["p"]
        t4 = end15[w["known"]]
        k = up_times.searchsorted(t4, side="right") - 1
        if k < 50 or not up.iloc[k]:
            continue
        s = {"time": t4, "stage": 2, "w": w}
        start5 = m5.index.searchsorted(t4)
        sweep = None
        for i in range(start5, min(start5 + 150, len(m5))):
            x = m15.index.searchsorted(m5.index[i], side="right") - 1
            if low5[i] <= w["wave0"]:
                break  # wave 2 broke the start of wave 1
            if low5[i] >= p3[1] or low5[i] > line(p1, p3, x):
                continue
            s["stage"], s["time"] = 3, end5[i]  # Wolfe point 5 reached
            earlier = [v for j, v, _ in swings5 if j + 3 < i and j > i - 60]
            if earlier and low5[i] < earlier[-1] < close5[i]:
                sweep = i
                break
        if sweep is None:
            results.append(s)
            continue
        if (w["wave1"] - low5[sweep]) / (w["wave1"] - w["wave0"]) < 0.382:
            continue  # too shallow to be wave 2
        s.update(stage=4, time=end5[sweep])

        a = m2.index.searchsorted(m5.index[sweep])
        b = m2.index.searchsorted(end5[sweep])
        if a >= b:
            continue
        bottom = a + int(np.argmin(l[a:b]))
        stop = l[bottom]
        before = [v for j, v, _ in swings2 if j < bottom]
        if not before:
            results.append(s)
            continue
        choch = None
        for i in range(bottom + 1, min(bottom + 60, len(m2))):
            if l[i] < stop:
                break
            if c[i] > before[-1]:
                choch = i
                break
        if choch is None:
            results.append(s)
            continue
        s.update(stage=5, time=end2[choch])

        block = next((j for j in range(choch - 1, max(bottom - 5, 0), -1)
                      if c[j] < o[j]), None)
        gap = next((j for j in range(choch, bottom + 1, -1) if l[j] > h[j - 2]), None)
        if block is None or gap is None:
            results.append(s)
            continue
        top = max(h[block], l[gap])
        s.update(stage=6, zone=(l[block], top))

        for i in range(max(choch, gap) + 1, min(choch + 60, len(m2))):
            if l[i] < stop:
                s["stage"] = 0  # failed
                break
            if l[i] <= top and c[i] > o[i] and c[i] > l[block]:
                x = m15.index.searchsorted(m2.index[i], side="right") - 1
                target = line(p1, p4, x)
                if target > c[i] > stop:
                    s.update(stage=7, time=end2[i], i=i, entry=c[i],
                             stop=stop, target=target)
                else:
                    s["stage"] = 0
                break
        if s["stage"]:
            results.append(s)
    return results


def backtest(m2, setups, cost_pct=0.05):
    o, h, l = (m2[x].to_numpy() for x in ["Open", "High", "Low"])
    trades, free_from = [], 0
    for s in sorted((x for x in setups if x["stage"] == 7), key=lambda x: x["i"]):
        k = s["i"] + 1
        if k >= len(m2) or k < free_from or not s["stop"] < o[k] < s["target"]:
            continue
        entry = o[k]
        for i in range(k, len(m2)):
            if l[i] <= s["stop"]:
                price = min(o[i], s["stop"])
            elif h[i] >= s["target"]:
                price = s["target"]
            else:
                continue
            gain = price - entry - (entry + price) * cost_pct / 100
            trades.append({"دخول": m2.index[k], "خروج": m2.index[i],
                           "R": round(gain / (entry - s["stop"]), 2)})
            free_from = i
            break
    return trades


@st.cache_data(ttl=120, show_spinner="جاري تحميل الأسعار...")
def load_all(symbols, interval):
    import yfinance as yf
    raw = yf.download(list(symbols), period="60d", interval=interval,
                      group_by="ticker", auto_adjust=True, progress=False)
    now = pd.Timestamp.now(tz="UTC")
    out = {}
    for s in symbols:
        try:
            df = raw[s].dropna()
        except KeyError:
            continue
        out[s] = df[bar_end(df, interval) <= now]  # closed candles only
    return out


def badge(text, color):
    return ("<span style='display:inline-block;padding:3px 10px;border-radius:8px;"
            f"color:white;margin-left:6px;font-size:14px;background:{color}'>{text}</span>")


def status(x, m2):
    """What to do with a completed setup right now."""
    after = m2.iloc[x["i"] + 1:]
    price = float(m2["Close"].iloc[-1])
    hit_stop = np.flatnonzero((after["Low"] <= x["stop"]).to_numpy())
    hit_target = np.flatnonzero((after["High"] >= x["target"]).to_numpy())
    if len(hit_stop) and (not len(hit_target) or hit_stop[0] <= hit_target[0]):
        return "ضرب الوقف", "#dc2626", False
    if len(hit_target):
        return "تحقق الهدف", "#059669", False
    if price - x["entry"] > 0.5 * (x["entry"] - x["stop"]):
        return "فات الدخول، لا تلاحقه", "#475569", False
    return "صالحة للمتابعة", "#059669", True


def card(s, x, m15, m2, capital, risk):
    price = float(m2["Close"].iloc[-1])
    done = x["stage"] == 7
    with st.container(border=True):
        if done:
            label, color, live = status(x, m2)
            tags = badge("شراء BUY 🟢", "#059669") + badge(label, color)
        else:
            tags = badge(f"قيد التكوين {x['stage']}/7", "#d97706")
            tags += badge("ليست إشارة دخول", "#475569")
        when = x["time"].tz_convert("Asia/Riyadh")
        lines = [f"<b>السعر الحالي:</b> {price:.2f}"]
        if done:
            dist = x["entry"] - x["stop"]
            qty = int(min(capital * risk / 100 / dist, capital / x["entry"]))
            lines += [
                f"<b>الدخول:</b> {x['entry']:.2f}",
                f"<b>وقف الخسارة:</b> {x['stop']:.2f} (يبعد {dist / x['entry']:.2%})",
                f"<b>الهدف:</b> {x['target']:.2f}",
                f"<b>العائد/المخاطرة:</b> {(x['target'] - x['entry']) / dist:.2f} | "
                f"<b>الكمية:</b> {qty} سهم"]
        lines.append(f"<small>آخر تقدم: {when:%m-%d %H:%M} بتوقيت الرياض</small>")
        st.markdown("<div dir='rtl' style='text-align:right;line-height:2'>"
                    f"<h3 style='margin:0'>{s}</h3>{tags}<br>" + "<br>".join(lines)
                    + "</div>", unsafe_allow_html=True)
        st.progress(x["stage"] / 7)
        with st.expander(f"الشروط: {x['stage']} من 7"):
            st.write("  \n".join(("✅ " if n < x["stage"] else "⬜ ") + name
                                  for n, name in enumerate(STEPS)))
        code = app.TV_CODES.get(s, s)
        st.link_button("📈 افتح في TradingView",
                       f"https://www.tradingview.com/chart/?symbol={code}&interval=15")
        if st.toggle("اعرض الشارت مع الوقف والهدف", key=f"c_{s}"):
            p = x["w"]["p"]
            # before completion only the price and the structure are shown
            levels = {"stop": x["stop"], "target": x["target"]} if done else {
                "stop": np.nan, "target": np.nan}
            components.html(app.lines_chart(
                m15, {"used": p, "price": price, **levels}), height=420)
            st.caption("الأرقام 0 إلى 3 هي نقاط الذيب 1 إلى 4.")


def main():
    st.set_page_config(page_title="ماسح موجات الذيب", layout="wide")
    st.title("🐺 ماسح موجات الذيب (شراء فقط)")
    both = app.DEFAULT_SYMBOLS.split(",") + app.STRONG_UNIVERSE.split(",")
    default = ",".join(s for s in dict.fromkeys(both)  # no duplicates
                       if s not in ("SPX", "NDX"))
    text = st.sidebar.text_area("الشركات", default)
    cost = st.sidebar.number_input("تكلفة كل تنفيذ %", 0.0, 1.0, 0.05, 0.01)
    capital = st.sidebar.number_input("رأس المال ($)", 100.0, value=10000.0, step=500.0)
    risk = st.sidebar.slider("المخاطرة لكل صفقة %", 0.25, 3.0, 0.25, 0.25)
    min_stage = st.sidebar.slider("اعرض من وصل على الأقل إلى شرط", 2, 7, 4)
    symbols = tuple(dict.fromkeys(x.strip().upper() for x in text.split(",") if x.strip()))
    if st.button("🔄 تحديث"):
        st.cache_data.clear()

    market = load_all(("SPY",), "1h").get("SPY")
    frames = {tf: load_all(symbols, tf) for tf in ("15m", "5m", "2m")}
    if market is None or market.empty:
        st.error("تعذر جلب بيانات السوق، حاول بعد دقيقة.")
        return
    ema = market["Close"].ewm(span=50, adjust=False).mean()
    if not (market["Close"].iloc[-1] > ema.iloc[-1] > ema.iloc[-6]):
        st.warning("اتجاه السوق (SPY على 1H) غير صاعد الآن: لا دخول جديد.")

    found, trades, loaded = [], [], 0
    for s in symbols:
        if any(s not in frames[tf] or frames[tf][s].empty for tf in frames):
            continue
        loaded += 1
        m15, m5, m2 = (frames[tf][s] for tf in ("15m", "5m", "2m"))
        setups = analyze(m15, m5, m2, market)
        trades += [{"الشركة": s, **t} for t in backtest(m2, setups, cost)]
        last_day = sorted(set(m2.index.date))[-2:]
        recent = [x for x in setups if x["time"].date() in last_day]
        if recent:
            found.append((s, max(recent, key=lambda x: (x["stage"], x["time"]))))

    ready = [x for x in found if x[1]["stage"] == 7]
    near = [x for x in found if 4 <= x[1]["stage"] < 7]
    a, b, c = st.columns(3)
    a.metric("تم فحصها", loaded)
    b.metric("مكتملة", len(ready))
    c.metric("قريبة", len(near))
    if not found:
        st.info("لا توجد نماذج في آخر يومي تداول. هذا طبيعي مع سبعة شروط.")

    for s, x in sorted(found, key=lambda v: (-v[1]["stage"], v[0])):
        if x["stage"] >= min_stage:
            card(s, x, frames["15m"][s], frames["2m"][s], capital, risk)

    st.subheader("الاختبار التاريخي (آخر 60 يوماً)")
    if not trades:
        st.write("لا توجد صفقات مغلقة.")
    else:
        t = pd.DataFrame(trades).sort_values("دخول")
        loss = -t.loc[t["R"] <= 0, "R"].sum()
        a, b, c, d = st.columns(4)
        a.metric("الصفقات", len(t))
        b.metric("نسبة النجاح", f"{(t['R'] > 0).mean():.0%}")
        c.metric("التوقع (R)", f"{t['R'].mean():.2f}")
        d.metric("عامل الربح", f"{t.loc[t['R'] > 0, 'R'].sum() / loss:.2f}" if loss else "—")
        st.dataframe(t, hide_index=True)
    st.caption("أقل من 30 صفقة لا يُحكم عليها. أسعار Yahoo قد تتأخر. ليست توصية.")


if __name__ == "__main__":
    main()
