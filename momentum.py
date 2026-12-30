"""
العرض والطلب: منطقة طلب أسبوعية + شمعة انعكاس، بطريقتين:
1) قوية SMC: متداخلة مع يومية، درجة A أو B، ولمست مرة واحدة كحد أقصى.
2) أسبوعية بدون يومية.
الأهداف: ارتفاع المنطقة فوق سقفها مرة ومرتين وثلاثاً، ويباع ثلث عند كل هدف.
"""
import json

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf

import app  # قائمة الأسهم
import swing_test as sw  # إحصاءات المحفظة

LOOKBACK = 126
ZONE_WEEKS = 156   # عمر المنطقة الأسبوعية
ZONE_DAYS = 60     # عمر المنطقة اليومية
NEAR = 0.03        # المراقبة: ضمن 3% فوق المنطقة
SMC, WEEKLY = "قوية SMC", "أسبوعية بدون يومية"
METHODS = {SMC: (True, True), WEEKLY: (False, False)}  # (تشترط يومية، قوية فقط)
THIRDS, FULL = "ثلث عند كل هدف", "الكل عند هدف 2"
RECORD_START = "2026-12-30"   # السجل الورقي يحسب من هذا التاريخ
EARNINGS_DAYS = 14   # تحذير إذا كان إعلان الأرباح خلالها
GRADES = "ABCD"
FEATURES = ["سحب سيولة", "CHOCH", "كسر هيكل", "اندفاع قوي", "FVG", "خصم", "مع الترند", "قاعدة نظيفة"]


def symbol_list():
    both = app.DEFAULT_SYMBOLS.split(",") + app.STRONG_UNIVERSE.split(",")
    return [s for s in dict.fromkeys(both) if s not in ("SPX", "NDX", "SPY", "QQQ")]


def riyadh_now():
    return pd.Timestamp.now(tz="Asia/Riyadh")


@st.cache_data(ttl=3600, show_spinner=False)
def load_bars(symbols: tuple):
    """شموع يومية مغلقة لعشر سنوات، مع وقت التحميل بتوقيت الرياض."""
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
            if len(df) >= 300:
                out[s] = df
    return out, f"{riyadh_now():%Y-%m-%d %H:%M}"


@st.cache_data(ttl=120, show_spinner=False)
def live_prices(symbols: tuple) -> dict:
    """آخر سعر متاح من Yahoo (قد يتأخر دقائق)."""
    out = {}
    if not symbols:
        return out
    try:
        raw = yf.download(list(symbols), period="1d", interval="5m", group_by="ticker",
                          auto_adjust=True, progress=False, threads=True)
    except Exception:
        return out
    for s in symbols:
        try:
            close = raw[s]["Close"].dropna()
        except KeyError:
            continue
        if len(close):
            out[s] = float(close.iloc[-1])
    return out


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


@st.cache_data(ttl=43200, show_spinner=False)
def earnings_date(symbol):
    """موعد إعلان الأرباح القادم من Yahoo، أو None إذا لم يتوفر."""
    try:
        found = (yf.Ticker(symbol).calendar or {}).get("Earnings Date") or []
        today = riyadh_now().tz_localize(None).normalize()
        coming = sorted(d for d in map(pd.Timestamp, found) if d >= today)
    except Exception:
        return None
    return coming[0] if coming else None


def earnings_note(symbol):
    """(قريب؟، النص) حسب موعد الأرباح."""
    date = earnings_date(symbol)
    if date is None:
        return False, "موعد إعلان الأرباح غير متوفر، تأكد منه بنفسك."
    left = (date - riyadh_now().tz_localize(None).normalize()).days
    text = f"إعلان الأرباح {date:%Y-%m-%d} (بعد {left} يوم)"
    if left <= EARNINGS_DAYS:
        return True, f"⚠️ {text}. قد يقفز السعر ويتخطى الوقف."
    return False, f"📅 {text}"


def levels(z):
    return [targets(z["low"], z["high"], m) for m in (1, 2, 3)]


def walk(symbol, p, method, exit_mode, cost_pct):
    """يرجع الصفقات وإشارة آخر يوم إن وجدت."""
    d = p["d"]
    o, h, l, c = (d[x].to_numpy(float) for x in ("Open", "High", "Low", "Close"))
    dates = d.index
    need_daily, strong = METHODS[method]
    trades, pos, signal = [], None, None
    for i in range(60, len(d)):
        if pos:
            manage(pos, o[i], h[i], l[i], dates[i])
            if pos["left"] < 1e-9:
                trades.append(finish(pos, c[-1], cost_pct))
                pos = None
            continue
        if not p["turn"][i]:
            continue
        found = setups(p, i, need_daily, strong)
        if not found:
            continue
        z = found[0]
        base = {"symbol": symbol, "method": method, "stop": z["stop"], "low": z["low"], "high": z["high"],
                "targets": levels(z), "grade": z["grade"], "touches": z["touches"], "features": z["features"]}
        if i == len(d) - 1:
            if z["stop"] < c[i] < base["targets"][0]:
                signal = {**base, "price": c[i], "date": dates[i]}
        elif z["stop"] < o[i + 1] < base["targets"][0]:
            # الدخول بافتتاح اليوم التالي. الأجزاء: (رقم الهدف، نسبة البيع)
            plan = [(0, 1 / 3), (1, 1 / 3), (2, 1 / 3)] if exit_mode == THIRDS else [(1, 1.0)]
            pos = {**base, "signal": dates[i], "entry_date": dates[i + 1], "entry": o[i + 1],
                   "plan": plan, "left": 1.0, "legs": [], "hit": 0, "stopped": False,
                   "rank": c[i] / c[max(i - 126, 0)] - 1}
    if pos:
        trades.append(finish(pos, c[-1], cost_pct))
    return trades, signal


def manage(pos, o, h, l, date):
    """يوم واحد من عمر الصفقة. إذا تحقق الوقف وهدف في نفس اليوم نحسب الوقف."""
    def sell(price, part):
        pos["legs"].append((date, price, part))
        pos["left"] -= part

    def take(price_of):
        while pos["plan"] and price_of(pos["targets"][pos["plan"][0][0]]) is not None:
            number, part = pos["plan"].pop(0)
            sell(price_of(pos["targets"][number]), part)
            pos["hit"] = number + 1

    if o <= pos["stop"]:
        pos["stopped"] = True
        sell(o, pos["left"])
        return
    take(lambda goal: o if o >= goal else None)
    if pos["left"] > 1e-9 and l <= pos["stop"]:
        pos["stopped"] = True
        sell(pos["stop"], pos["left"])
    elif pos["left"] > 1e-9:
        take(lambda goal: goal if h >= goal else None)


def finish(pos, last_close, cost_pct):
    entry, stop = pos["entry"], pos["stop"]
    opened = pos["left"] > 1e-9
    parts = [(price, part) for _, price, part in pos["legs"]]
    if opened:
        parts.append((last_close, pos["left"]))
    gain = sum(part * (price - entry - (entry + price) * cost_pct / 100) for price, part in parts)
    keys = ("symbol", "method", "signal", "entry_date", "entry", "stop", "low", "high", "targets",
            "grade", "touches", "features", "hit", "left", "legs", "rank", "stopped")
    return {**{k: pos[k] for k in keys}, "open": opened,
            "exit_date": pd.NaT if opened else pos["legs"][-1][0],
            "exit": sum(price * part for price, part in parts),
            "r": gain / (entry - stop), "pct": gain / entry * 100}


def portfolio(trades, prices, risk_pct, cost_pct):
    """حد أقصى 5 صفقات، والحجم من المخاطرة، مع البيع على أجزاء."""
    by_entry = {}
    for t in trades:
        by_entry.setdefault(t["entry_date"], []).append(t)
    cash, equity, held, curve, taken = 1.0, 1.0, {}, [], 0
    fee = cost_pct / 100
    for day in prices.index:
        for t in sorted(by_entry.get(day, []), key=lambda t: -np.nan_to_num(t["rank"])):
            if len(held) >= sw.SLOTS or t["symbol"] in held:
                continue
            shares = min(equity * risk_pct / 100 / (t["entry"] - t["stop"]),
                         equity * sw.MAX_POSITION / t["entry"], cash / (t["entry"] * (1 + fee)))
            if shares <= 0:
                continue
            cash -= shares * t["entry"] * (1 + fee)
            held[t["symbol"]] = [shares, t, 0, 1.0]  # الكمية، الصفقة، الجزء التالي، المتبقي
            taken += 1
        for s, item in list(held.items()):
            shares, t, k, left = item
            while k < len(t["legs"]) and t["legs"][k][0] <= day:
                _, price, part = t["legs"][k]
                cash += shares * part * price * (1 - fee)
                left -= part
                k += 1
            if left < 1e-9:
                del held[s]
            else:
                item[2], item[3] = k, left
        equity = cash + sum(sh * left * prices.at[day, s] for s, (sh, _, _, left) in held.items())
        curve.append(equity)
    return pd.Series(curve, index=prices.index), taken


def watch_zones(symbol, p, method):
    """أقرب منطقة تنتظر شمعة انعكاس لهذه الطريقة."""
    d = p["d"]
    price, i = d["Close"].iat[-1], len(d) - 1
    need_daily, strong = METHODS[method]
    daily = alive_daily(p, i)
    best = None
    for z in alive_weekly(p, i):
        wl, wh = z[3], z[4]
        cross = daily[(daily[:, 3] <= wh) & (daily[:, 4] >= wl)]
        if need_daily != bool(len(cross)):
            continue
        top = np.minimum(cross[:, 4], wh).max() if need_daily else wh
        if not wl < price <= top * (1 + NEAR):
            continue
        used = earlier_touches(p, z, i)
        if strong and (z[5] > 1 or used > 1):
            continue
        item = {"symbol": symbol, "method": method, "low": wl, "high": wh, "stop": wl * 0.995, "top": top,
                "grade": GRADES[int(z[5])], "touches": used, "features": describe(z)}
        item["targets"] = levels(item)
        if best is None or item["top"] > best["top"]:
            best = item
    return best


@st.cache_data(ttl=3600, show_spinner=False)
def results(symbols: tuple, cost_pct: float):
    bars, loaded = load_bars(symbols)
    trades = {(m, e): [] for m in METHODS for e in (THIRDS, FULL)}
    signals, watch = [], []
    for s, d in bars.items():
        if s == "SPY":
            continue
        p = zone_prepare(d)
        for method, exit_mode in trades:
            found, signal = walk(s, p, method, exit_mode, cost_pct)
            trades[method, exit_mode] += found
            if signal and exit_mode == THIRDS:
                signals.append(signal)
        for method in METHODS:
            item = watch_zones(s, p, method)
            if item:
                watch.append(item)
    return trades, signals, watch


def chart(df, item, marks=(), weekly=False):
    """نفس شارت البطاقات السابقة، مع الأهداف الثلاثة وحدود المنطقة."""
    if weekly:  # ثلاث سنوات، والعلامة على أسبوع الحدث
        view = weekly_bars(df).tail(156)
        marks = [(view.index[min(view.index.searchsorted(t), len(view) - 1)], text) for t, text in marks]
    else:
        view = df.tail(180)
    stamp = lambda t: int(t.timestamp())
    candles = [{"time": stamp(t), "open": float(o), "high": float(h), "low": float(lo), "close": float(c)}
               for t, o, h, lo, c in zip(view.index, view["Open"], view["High"], view["Low"], view["Close"])]
    lines = [{"price": float(price), "title": title, "color": color, "style": style} for price, title, color, style in
             [(item["entry_line"], item["entry_title"], "#94a3b8", 0), (item["stop"], "الوقف", "#ef4444", 0),
              (item["targets"][0], "هدف 1", "#22c55e", 0), (item["targets"][1], "هدف 2", "#16a34a", 0),
              (item["targets"][2], "هدف 3", "#15803d", 0), (item["high"], "سقف المنطقة", "#38bdf8", 2),
              (item["low"], "قاع المنطقة", "#38bdf8", 2)]]
    shown = [{"time": stamp(t), "text": text, "color": "#facc15", "shape": "arrowUp", "position": "belowBar"}
             for t, text in marks if t >= view.index[0]]
    data = json.dumps({"candles": candles, "lines": lines, "marks": shown})
    return """<div id="c" style="height:400px"></div>
<script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
<script>
const d = __DATA__;
const chart = LightweightCharts.createChart(document.getElementById("c"), {autoSize: true,
  layout: {background: {color: "#0f172a"}, textColor: "#e2e8f0"},
  grid: {vertLines: {color: "#1e293b"}, horzLines: {color: "#1e293b"}}});
const levels = d.lines.map(l => l.price);
const series = chart.addCandlestickSeries({autoscaleInfoProvider: original => {
  const info = original();
  if (info) {
    info.priceRange.minValue = Math.min(info.priceRange.minValue, ...levels);
    info.priceRange.maxValue = Math.max(info.priceRange.maxValue, ...levels);
  }
  return info;
}});
series.setData(d.candles);
series.setMarkers(d.marks);
d.lines.forEach(l => series.createPriceLine(
  {price: l.price, color: l.color, lineWidth: l.style ? 1 : 2, lineStyle: l.style, title: l.title}));
chart.timeScale().fitContent();
</script>""".replace("__DATA__", data)


def card(kind, item, df, price, is_live, capital, risk):
    """kind: signal / open / watch"""
    with st.container(border=True):
        badge = {"signal": "🆕 إشارة شراء", "open": "🟡 صفقة مستمرة", "watch": "👀 مراقبة"}[kind]
        st.markdown(f"### {item['symbol']}  |  {badge}")
        st.caption(f"{item['method']} | درجة {item['grade']} | {item['features']} | لمسات سابقة: {item['touches']}")
        st.markdown(f"{'السعر الآن' if is_live else 'آخر إغلاق'}: **{price:.2f}**")
        entry = item["entry"] if kind == "open" else price if kind == "signal" else item["top"]
        if kind == "open":
            pct = (price / entry - 1) * 100
            st.markdown(f"الدخول **{entry:.2f}** بتاريخ {item['entry_date']:%Y-%m-%d} | التغير **{pct:+.1f}%** "
                        f"| أهداف تحققت **{item['hit']}/3**")
            if item["entry_date"] < pd.Timestamp(RECORD_START):
                st.caption("دخلت قبل بدء السجل (محسوبة من الماضي).")
        if kind == "watch":
            st.markdown(f"المنطقة **{item['low']:.2f} - {item['high']:.2f}** | ننتظر شمعة انعكاس تلمس "
                        f"**{item['top']:.2f}**")
        t1, t2, t3 = item["targets"]
        st.markdown(f"الوقف **{item['stop']:.2f}** | هدف 1 **{t1:.2f}** | هدف 2 **{t2:.2f}** | هدف 3 **{t3:.2f}**")
        if price <= item["stop"]:
            st.error("السعر تحت الوقف.")
        soon, note = earnings_note(item["symbol"])
        if soon:
            st.warning(note)
        else:
            st.caption(note)
        if entry > item["stop"]:
            shares = int(min(capital * risk / 100 / (entry - item["stop"]), capital * sw.MAX_POSITION / entry))
            st.markdown(f"الكمية: **{shares}** سهم (≈ {shares * entry:,.0f}$)، تخاطر بنحو "
                        f"{shares * (entry - item['stop']):,.0f}$")
        key = f"{kind}-{item['method']}-{item['symbol']}"
        st.link_button("📈 فتح في TradingView",
                       f"https://www.tradingview.com/chart/?symbol={app.TV_CODES.get(item['symbol'], item['symbol'])}&interval=D",
                       use_container_width=True)
        if st.toggle("اعرض الشارت مع الوقف والأهداف", key=key):
            marks = [(item["entry_date"], "دخول")] if kind == "open" else []
            title = {"signal": "السعر", "open": "الدخول", "watch": "اللمس"}[kind]
            frame = st.radio("الفريم:", ["يومي", "أسبوعي"], horizontal=True, key=f"frame-{key}")
            components.html(chart(df, {**item, "entry_line": entry, "entry_title": title}, marks,
                                  weekly=frame == "أسبوعي"), height=420)


def show_cards(bars, trades, signals, watch, capital, risk):
    opened = sorted((t for m in METHODS for t in trades[m, THIRDS] if t["open"]),
                    key=lambda t: t["entry_date"], reverse=True)
    watch = sorted(watch, key=lambda w: (w["method"] != SMC, bars[w["symbol"]]["Close"].iat[-1] / w["top"]))
    prices = live_prices(tuple(sorted({x["symbol"] for x in [*signals, *opened, *watch]})))
    method = st.radio("الطريقة:", ["الكل", SMC, WEEKLY], horizontal=True)
    for title, kind, items, limit in [("🆕 إشارات جديدة (الدخول بافتتاح الجلسة القادمة)", "signal", signals, 30),
                                      ("🟡 الصفقات المستمرة", "open", opened, 25),
                                      ("👀 المراقبة", "watch", watch, 20)]:
        items = [x for x in items if method == "الكل" or x["method"] == method]
        st.subheader(f"{title} ({len(items)})")
        if not items:
            st.write("لا توجد الآن.")
        for item in items[:limit]:
            symbol = item["symbol"]
            price = prices.get(symbol, float(bars[symbol]["Close"].iat[-1]))
            card(kind, item, bars[symbol], price, symbol in prices, capital, risk)
        if len(items) > limit:
            st.caption(f"تظهر أول {limit} بطاقة فقط.")


def status(t):
    if t["open"]:
        return "🟡 مستمرة"
    return "✅ خرجت بربح" if t["r"] > 0 else "❌ خسارة"


def show_log(trades, risk):
    every = [t for m in METHODS for t in trades[m, THIRDS]]
    if not every:
        st.write("لا توجد صفقات.")
        return
    st.caption(f"السجل الورقي يبدأ من {RECORD_START}. يعاد حسابه من الأسعار، فلا يضيع إذا لم تفتح الشاشة. "
               "التواريخ بتقويم جلسات السوق الأمريكي.")
    for method in METHODS:
        mine = [t for t in every if t["method"] == method and t["entry_date"] >= pd.Timestamp(RECORD_START)]
        closed = [t for t in mine if not t["open"]]
        wins = sum(t["r"] > 0 for t in closed)
        done, running = sum(t["r"] for t in closed), sum(t["r"] for t in mine if t["open"])
        st.markdown(f"**{method}**")
        a, b, c = st.columns(3)
        a.metric("مستمرة / مغلقة", f"{len(mine) - len(closed)} / {len(closed)}")
        b.metric("نسبة النجاح", f"{wins / len(closed) * 100:.0f}%" if closed else "-")
        c.metric("الصافي المغلق", f"{done:+.1f}R", f"المستمرة {running:+.1f}R", delta_color="off")
    st.caption(f"كل 1R يساوي نحو {risk:g}% من المحفظة.")

    period = st.selectbox("اعرض صفقات آخر (يوم):", [30, 60, 90, 365], index=1)
    choice = st.radio("الحالة:", ["الكل", "🟡 مستمرة", "✅ خرجت بربح", "❌ خسارة"], horizontal=True, key="log-status")
    since = riyadh_now().tz_localize(None).normalize() - pd.Timedelta(days=period)
    rows = [{"الرمز": t["symbol"], "الطريقة": t["method"], "الحالة": status(t), "أهداف": f"{t['hit']}/3",
             "النتيجة R": f"{t['r']:+.2f}", "الربح %": f"{t['pct']:+.1f}%",
             "تاريخ الإشارة": f"{t['signal']:%Y-%m-%d}", "تاريخ الدخول": f"{t['entry_date']:%Y-%m-%d}",
             "الدخول": f"{t['entry']:.2f}", "الوقف": f"{t['stop']:.2f}",
             "هدف 1": f"{t['targets'][0]:.2f}", "هدف 2": f"{t['targets'][1]:.2f}", "هدف 3": f"{t['targets'][2]:.2f}",
             "تاريخ الخروج": "-" if t["open"] else f"{t['exit_date']:%Y-%m-%d}",
             "السجل": "جديدة" if t["entry_date"] >= pd.Timestamp(RECORD_START) else "محسوبة من الماضي"}
            for t in sorted(every, key=lambda t: t["entry_date"], reverse=True)
            if (t["open"] or t["entry_date"] >= since) and (choice == "الكل" or status(t) == choice)]
    if rows:
        table = pd.DataFrame(rows)
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.download_button("⬇️ تنزيل السجل", table.to_csv(index=False).encode("utf-8-sig"),
                           "zones_log.csv", "text/csv", use_container_width=True)
    else:
        st.write("لا توجد صفقات بهذه الحالة.")


def show_test(bars, trades, risk, cost):
    every = [t for v in trades.values() for t in v]
    if not every:
        st.write("لا توجد صفقات تاريخية.")
        return
    start = min(t["entry_date"] for t in every)
    days = pd.DatetimeIndex(sorted(set().union(*[set(d.index) for d in bars.values()])))
    days = days[days >= start]
    prices = pd.DataFrame({s: d["Close"] for s, d in bars.items()}).reindex(days).ffill()
    middle = days[len(days) // 2]
    rows, checks = [], {}
    for (method, exit_mode), found in trades.items():
        if not found:
            continue
        t = pd.DataFrame(found)
        curve, taken = portfolio(found, prices, risk, cost)
        yearly, dd = sw.curve_stats(curve)
        first, second = t.r[t.signal < middle].mean(), t.r[t.signal >= middle].mean()
        best_out = t.r.sort_values().iloc[:-5].mean() if len(t) > 5 else np.nan
        rows.append({"الطريقة": method, "الخروج": exit_mode, "الصفقات": len(t),
                     "نسبة النجاح": f"{(t.r > 0).mean() * 100:.0f}%", "متوسط R": f"{t.r.mean():+.2f}",
                     "بدون أفضل 5": f"{best_out:+.2f}", "النصف الأول": f"{first:+.2f}",
                     "النصف الثاني": f"{second:+.2f}", "العائد سنوياً": f"{yearly:+.1f}%",
                     "أقصى تراجع": f"{dd:.1f}%", "صفقات المحفظة": taken})
        if exit_mode == THIRDS:
            checks[method] = [("50 صفقة على الأقل", len(t) >= 50), ("متوسط R بعد التكلفة +0.15", t.r.mean() >= 0.15),
                              ("النصفان موجبان", first > 0 and second > 0), ("تراجع المحفظة 10% أو أقل", dd <= 10)]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    for method, items in checks.items():
        st.markdown(f"### {'✅' if all(ok for _, ok in items) else '❌'} {method}")
        for name, ok in items:
            st.write(f"{'✅' if ok else '❌'} {name}")
    st.caption("قائمة الأسهم اختيرت من شركات نجحت، لذلك النتائج التاريخية أعلى من الواقع.")


def main():
    st.set_page_config(page_title="العرض والطلب", page_icon="🧱", layout="wide")
    st.markdown("<style>.block-container{direction:rtl;text-align:right}</style>", unsafe_allow_html=True)
    st.title("🧱 العرض والطلب")
    with st.sidebar:
        capital = st.number_input("رأس المال ($)", 500.0, 10_000_000.0, 10_000.0, 500.0)
        risk = st.number_input("المخاطرة لكل صفقة (% من المحفظة)", 0.1, 2.0, 1.0, 0.1)
        cost = st.number_input("العمولة + الانزلاق لكل طرف (%)", 0.0, 1.0, 0.05, 0.01)
        text = st.text_area("الرموز", ",".join(symbol_list()), height=200)
    if st.button("🔄 تحديث البيانات", use_container_width=True):
        load_bars.clear()
        results.clear()
        live_prices.clear()
        st.rerun()
    symbols = tuple(dict.fromkeys([s.strip().upper() for s in text.split(",") if s.strip()] + ["SPY"]))
    with st.spinner("جاري التحميل والحساب (قد يأخذ دقيقتين)..."):
        bars, loaded = load_bars(symbols)
        trades, signals, watch = results(symbols, cost)
    if not bars:
        st.error("تعذر تحميل البيانات، اضغط تحديث بعد قليل.")
        return
    last = max(d.index[-1] for d in bars.values())
    st.caption(f"🕒 آخر تحديث: {loaded} بتوقيت الرياض | آخر جلسة مغلقة: {last:%Y-%m-%d}")

    tab_cards, tab_log, tab_test = st.tabs(["📌 البطاقات", "📒 السجل", "🧪 الاختبار"])
    with tab_cards:
        show_cards(bars, trades, signals, watch, capital, risk)
    with tab_log:
        show_log(trades, risk)
    with tab_test:
        show_test(bars, trades, risk, cost)


if __name__ == "__main__":
    main()
