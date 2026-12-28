"""Elliott-style wave screener (Streamlit). Simplified, rule-based counting."""
import json

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components


def zigzag(high, low, pct, confirmed=None):
    """Confirmed pivots [(index, price, 'H'|'L')]. A pivot needs a pct% reversal."""
    r = pct / 100
    pivots, trend = [], 0
    hi_i = lo_i = 0
    for i in range(1, len(high)):
        if trend >= 0 and high[i] > high[hi_i]:
            hi_i = i
        if trend <= 0 and low[i] < low[lo_i]:
            lo_i = i
        if trend >= 0 and i > hi_i and low[i] <= high[hi_i] * (1 - r):
            pivots.append((hi_i, high[hi_i], "H"))
            trend, lo_i = -1, i
            if confirmed is not None:
                confirmed.append(i)  # candle that revealed this pivot
        elif trend <= 0 and i > lo_i and high[i] >= low[lo_i] * (1 + r):
            pivots.append((lo_i, low[lo_i], "L"))
            trend, hi_i = 1, i
            if confirmed is not None:
                confirmed.append(i)
    return pivots


def count_wave(df, pct, price=None, pivots=None):
    high, low = df["High"].to_numpy(), df["Low"].to_numpy()
    if price is None:
        price = float(df["Close"].iloc[-1])
    piv = zigzag(high, low, pct) if pivots is None else pivots
    out = {"direction": "غير محدد", "wave": "لا يوجد عد واضح", "price": price,
           "stop": np.nan, "target": np.nan, "rr": np.nan, "note": "",
           "pivots": piv, "used": []}
    if not piv:
        return out

    d = 1 if piv[-1][2] == "L" else -1  # direction of the running leg
    out["direction"] = "صاعدة 🟢" if d == 1 else "هابطة 🔴"
    last = piv[-1][0]
    after_low, after_high = low[last:].min(), high[last:].max()
    best, worst = (after_high, after_low) if d == 1 else (after_low, after_high)
    # multiply by d so that the same rules work for both directions
    v = [d * p[1] for p in piv]

    found = None
    if len(piv) >= 5:
        p0, p1, p2, p3, p4 = v[-5:]
        w1, w3 = p1 - p0, p3 - p2
        if p2 > p0 and p3 > p1 and p4 > p1 and p4 < p3 and w3 >= w1:
            found = ("موجة 5", p1, p4 + w1, 5)
    if found is None and len(piv) >= 3:
        p0, p1, p2 = v[-3:]
        if p0 < p2 < p1:
            found = ("موجة 3", p0, p2 + 1.618 * (p1 - p0), 3)
    if found is None:
        return out

    name, stop_v, target_v, size = found
    stop, target = d * stop_v, d * target_v
    out["wave"] = name
    out["used"] = piv[-size:]
    if d * (worst - piv[-1][1]) < 0:
        out["note"] = "كسر بداية الموجة، العد ملغى"
    elif d * (best - target) >= 0 or d * (price - target) >= 0:
        out["note"] = "تحقق الهدف"
    elif d * (price - stop) <= 0 or target <= 0:
        out["note"] = "العد ملغى"
    else:
        out.update(stop=stop, target=target,
                   rr=d * (target - price) / (d * (price - stop)))
        broke = d * (price - piv[-2][1]) > 0
        out["note"] = "مؤكدة (اخترقت القمة/القاع السابق)" if broke else "مبكرة، لم تتأكد"
    return out


def passes(wave, price, stop, target, max_stop, min_rr, wave3_only):
    """Watchlist filter, used by both the table and the backtest."""
    dist = abs(price - stop)
    if dist == 0 or dist / price > max_stop / 100:
        return False
    if wave3_only and wave != "موجة 3":
        return False
    return abs(target - price) / dist >= min_rr


def macd_hist(df):
    """MACD(12,26,9) histogram; uses only past and current closes."""
    c = df["Close"]
    line = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    return (line - line.ewm(span=9, adjust=False).mean()).to_numpy()


def backtest(df, pct, cost_pct=0.05, allow_short=False, filters=None,
             use_macd=False, allow_long=True, allowed=None):
    """Replay history: each setup is judged only on candles known at that time."""
    o, high, low = (df[k].to_numpy() for k in ["Open", "High", "Low"])
    hist = macd_hist(df)
    confirmed = []
    all_pivots = zigzag(high, low, pct, confirmed)  # computed once
    trades, free_from, still_open = [], 0, 0
    for n, k in enumerate(confirmed, 1):
        if k < free_from or k + 1 >= len(df):
            continue
        r = count_wave(df.iloc[:k + 1], pct, pivots=all_pivots[:n])
        if pd.isna(r["stop"]):
            continue
        d = 1 if r["used"][-1][2] == "L" else -1
        if (d == -1 and not allow_short) or (d == 1 and not allow_long):
            continue
        if allowed is not None and not allowed[k]:
            continue
        if use_macd and d * hist[k] <= 0:
            continue
        stop, target, entry = r["stop"], r["target"], o[k + 1]
        if d * (entry - stop) <= 0 or d * (target - entry) <= 0:
            continue  # gapped beyond the stop or the target
        if filters and not passes(r["wave"], entry, stop, target, *filters):
            continue
        for i in range(k + 1, len(df)):
            # conservative: the stop wins if both are inside one candle
            if d * ((low[i] if d == 1 else high[i]) - stop) <= 0:
                exit_price = d * min(d * o[i], d * stop)
            elif d * ((high[i] if d == 1 else low[i]) - target) >= 0:
                exit_price = target
            else:
                continue
            gain = d * (exit_price - entry) - (entry + exit_price) * cost_pct / 100
            dist = abs(entry - stop)
            trades.append({"دخول": df.index[k + 1], "خروج": df.index[i],
                           "الموجة": r["wave"], "النوع": "شراء" if d == 1 else "بيع",
                           "سعر الدخول": round(entry, 2),
                           "سعر الخروج": round(exit_price, 2),
                           "المدة (شموع)": i - k,
                           "R": gain / dist, "stop_frac": dist / entry,
                           "rr": abs(target - entry) / dist})
            free_from = i
            break
        else:
            still_open += 1
            break
    return trades, still_open


def rr_bucket(rr):
    return "low" if rr < 1 else "mid" if rr < 2 else "high"


@st.cache_data(ttl=900)
def history_stats(data, pct, cost_pct=0.05):
    """Past hit rate and time to target, by wave, side and reward/risk."""
    rows = []
    for df in data.values():
        # each side on its own, so an open sell never blocks a buy
        rows += backtest(df, pct, cost_pct)[0]
        rows += backtest(df, pct, cost_pct, allow_short=True, allow_long=False)[0]
    out = {}
    if not rows:
        return out
    t = pd.DataFrame(rows)
    t["bucket"] = t["rr"].map(rr_bucket)
    for key, g in t.groupby(["الموجة", "النوع", "bucket"]):
        won = g.loc[g["R"] > 0, "المدة (شموع)"]
        if len(g) >= 30 and len(won) >= 10:  # too few trades mean nothing
            out[key] = (len(won) / len(g), int(round(won.quantile(0.25))),
                        int(round(won.quantile(0.75))), len(g))
    return out


def history_line(history, r, interval):
    side = "شراء" if "صاعدة" in r["direction"] else "بيع"
    found = history.get((r["wave"], side, rr_bucket(r["rr"])))
    if not found:
        return "<b>التاريخ:</b> صفقات مشابهة غير كافية"
    rate, fast, slow, count = found
    unit = "يوم تداول" if interval == "1d" else "شمعة ساعة"
    span = f"{fast}" if fast == slow else f"{fast} إلى {slow}"
    return (f"<b>الاحتمال التاريخي:</b> {rate:.0%} | <b>المدة إن نجحت:</b> "
            f"{span} {unit} <small>({count} صفقة مشابهة)</small>")


def stats(t, risk_pct):
    """Summary of trades. Return compounds closed trades in exit order, no leverage."""
    t = t.sort_values("خروج")
    r = t["R"]
    frac = np.minimum(risk_pct / 100, t["stop_frac"])
    equity = np.r_[1.0, np.cumprod(1 + r * frac)]
    loss = -r[r < 0].sum()
    return {
        "الصفقات": len(t),
        "نسبة النجاح": f"{(r > 0).mean():.0%}",
        "متوسط الربح (R)": f"{r[r > 0].mean():.2f}" if (r > 0).any() else "—",
        "متوسط الخسارة (R)": f"{r[r <= 0].mean():.2f}" if (r <= 0).any() else "—",
        "التوقع لكل صفقة (R)": f"{r.mean():.2f}",
        "عامل الربح": f"{r[r > 0].sum() / loss:.2f}" if loss else "—",
        "العائد": f"{equity[-1] - 1:.1%}",
        "أقصى تراجع": f"{(equity / np.maximum.accumulate(equity) - 1).min():.1%}",
    }


def show_backtest(data, pct, risk, filters, scanner=False):
    st.subheader("الاختبار التاريخي")
    cost = st.sidebar.number_input("تكلفة كل تنفيذ %", 0.0, 1.0, 0.05, 0.01)
    allow_short = st.sidebar.checkbox("اختبار البيع (الموجات الهابطة)", False)
    rows, plain, with_macd, open_count = [], [], [], 0
    for sym, df in data.items():
        plain += backtest(df, pct, cost, allow_short)[0]
        trades, still_open = backtest(df, pct, cost, allow_short, filters)
        rows += [{"الشركة": sym, **x} for x in trades]
        with_macd += backtest(df, pct, cost, allow_short, filters, use_macd=True)[0]
        open_count += still_open
    if not rows:
        st.write("لا توجد صفقات مغلقة بهذه الإعدادات.")
        return
    t = pd.DataFrame(rows).sort_values("دخول").reset_index(drop=True)

    def group(col):
        return pd.DataFrame([{col: name, **stats(g, risk)} for name, g in t.groupby(col)])

    if with_macd:
        m = pd.DataFrame(with_macd).sort_values("دخول")
        h = len(m) // 2
        compare = [{"الحالة": "بدون MACD", **stats(t, risk)},
                   {"الحالة": "مع MACD", **stats(m, risk)}]
        if h:
            compare += [{"الحالة": "مع MACD: الأقدم", **stats(m.iloc[:h], risk)},
                        {"الحالة": "مع MACD: الأحدث", **stats(m.iloc[h:], risk)}]
        st.write("**تأثير MACD** (بنفس الفلاتر)")
        st.dataframe(pd.DataFrame(compare), hide_index=True)
    if scanner:
        strong = []
        for df in data.values():
            strong += backtest(df, pct, cost, filters=filters, allowed=strength(df))[0]
        if strong:
            st.write("**أثر شرط القوة** (شراء فقط)")
            st.dataframe(pd.DataFrame([
                {"الحالة": "مع شرط القوة",
                 **stats(pd.DataFrame(strong), risk)}]), hide_index=True)
            st.caption("قارنه بسطر «شراء فقط» في الجدول التالي. "
                       "شرط الربحية غير مشمول في الاختبار.")
    sides = []
    for label, long_on in [("شراء فقط", True), ("بيع فقط", False)]:
        found = []
        for df in data.values():
            found += backtest(df, pct, cost, allow_short=not long_on,
                              filters=filters, allow_long=long_on)[0]
        if found:
            sides.append({"النوع": label, **stats(pd.DataFrame(found), risk)})
    if sides:
        st.write("**الشراء مقابل البيع** (كل واحد لوحده)")
        st.dataframe(pd.DataFrame(sides), hide_index=True)
    st.write("**مع الفلاتر مقابل بدونها**")
    st.dataframe(pd.DataFrame([
        {"الحالة": "مع الفلاتر", **stats(t, risk)},
        {"الحالة": "بدون فلاتر", **stats(pd.DataFrame(plain), risk)}]),
        hide_index=True)
    half = len(t) // 2
    if half:
        st.write("**النصف الأقدم مقابل الأحدث** (هل النتيجة ثابتة؟)")
        st.dataframe(pd.DataFrame([{"الفترة": "الأقدم", **stats(t.iloc[:half], risk)},
                                   {"الفترة": "الأحدث", **stats(t.iloc[half:], risk)}]),
                     hide_index=True)
    st.write("**حسب الموجة**")
    st.dataframe(group("الموجة"), hide_index=True)
    st.write("**حسب الشركة**")
    st.dataframe(group("الشركة"), hide_index=True)
    with st.expander("كل الصفقات"):
        st.dataframe(t.drop(columns=["stop_frac", "rr"]).round({"R": 2}), hide_index=True)
    st.caption(f"R = مقدار المخاطرة. صفقات لم تُغلق بعد وغير محسوبة: {open_count}. "
               "العائد والتراجع تقريبيان (من الصفقات المغلقة فقط، وتداخلها مبسط). "
               "الأداء السابق لا يضمن المستقبل.")


DEFAULT_SYMBOLS = ("SPX,NDX,SPY,QQQ,NVDA,AAPL,TSLA,MSFT,AMZN,META,GOOGL,CRWD,RDDT,XOM,ARM,"
                   "FSLR,ANET,AVGO,LOW,SBUX,DLTR,CVX,SPCX,ADBE,SNDX,MRVL,KLAC,AEM,ZM,NUE,APD,QCOM,SHOP,ABNB,LYFT,SNOW,DOCU,CSCO,INTC")
# Large US companies outside banking and insurance. NOT Sharia-screened.
STRONG_UNIVERSE = (
    "AAPL,MSFT,NVDA,AVGO,AMD,QCOM,TXN,AMAT,LRCX,KLAC,MU,ADI,MRVL,ANET,CSCO,"
    "ORCL,CRM,ADBE,NOW,INTU,PANW,CRWD,FTNT,SNPS,CDNS,APH,GLW,ACN,IBM,DELL,"
    "GOOGL,META,AMZN,SHOP,TSLA,"
    "LLY,JNJ,MRK,ABBV,TMO,ABT,DHR,ISRG,SYK,BSX,REGN,VRTX,AMGN,"
    "CAT,DE,HON,GE,ETN,EMR,PH,UNP,UPS,"
    "LIN,APD,SHW,ECL,NUE,FCX,XOM,CVX,COP,SLB,EOG,"
    "HD,LOW,TJX,NKE,PG,CL")


def strength(df):
    """True where the stock is in good shape, using only past candles."""
    c = df["Close"]
    return ((c > c.rolling(200).mean()) & (c > c.shift(126))
            & (c >= 0.75 * c.rolling(252, min_periods=200).max())).to_numpy()


@st.cache_data(ttl=86400)
def profit_margin(symbol):
    import yfinance as yf
    margin = yf.Ticker(symbol).info.get("profitMargins")
    if margin is None:
        raise ValueError("unknown")  # errors are not cached
    return margin


# Yahoo uses different codes for the indexes
YAHOO = {"SPX": "^GSPC", "NDX": "^NDX"}


TV_CODES = {"SPX": "SP:SPX", "NDX": "NASDAQ:NDX"}


def lines_chart(df, r):
    """HTML chart (TradingView Lightweight Charts) with entry, stop and target."""
    view = df.tail(150)
    start = len(df) - len(view)
    times = [int(t.timestamp()) for t in view.index]
    candles = [{"time": t, "open": float(o), "high": float(h),
                "low": float(lo), "close": float(c)}
               for t, o, h, lo, c in zip(times, view["Open"], view["High"],
                                         view["Low"], view["Close"])]
    marks = [{"time": times[p[0] - start], "text": str(n), "color": "#facc15",
              "shape": "circle",
              "position": "aboveBar" if p[2] == "H" else "belowBar"}
             for n, p in enumerate(r["used"]) if p[0] >= start]
    lines = [{"price": float(r[key]), "title": title, "color": color}
             for key, title, color in [("price", "السعر", "#94a3b8"),
                                       ("stop", "الوقف", "#ef4444"),
                                       ("target", "الهدف", "#22c55e")]
             if not pd.isna(r[key])]
    data = json.dumps({"candles": candles, "marks": marks, "lines": lines})
    return """<div id="c" style="height:400px"></div>
<script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
<script>
const d = __DATA__;
const el = document.getElementById("c");
const chart = LightweightCharts.createChart(el, {autoSize: true,
  layout: {background: {color: "#0f172a"}, textColor: "#e2e8f0"},
  grid: {vertLines: {color: "#1e293b"}, horzLines: {color: "#1e293b"}}});
// keep the stop and target visible even when far from the candles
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
  {price: l.price, color: l.color, lineWidth: 2, title: l.title}));
chart.timeScale().fitContent();
</script>""".replace("__DATA__", data)


def card(row, interval, df, r, history):
    """One opportunity in its own box, with a TradingView link."""
    name = row["الشركة"]
    up = "صاعدة" in row["الاتجاه"]
    side, color = ("شراء BUY 🟢", "#059669") if up else ("بيع SELL 🔴", "#dc2626")
    badge = ("display:inline-block;padding:3px 10px;border-radius:8px;"
             "color:white;margin-left:6px;font-size:14px;background:")
    with st.container(border=True):
        st.markdown(
            f"""<div dir="rtl" style="text-align:right;line-height:2">
<h3 style="margin:0">{name}</h3>
<span style="{badge}{color}">{side}</span>
<span style="{badge}#475569">{row["الموجة"]}</span>
<span style="{badge}#d97706">{row["الحالة"]}</span><br>
<b>السعر الحالي:</b> {row["السعر"]}<br>
<b>وقف الخسارة:</b> {row["وقف الخسارة (الإبطال)"]} (يبعد {row["بعد السعر عن الوقف %"]})<br>
<b>الهدف:</b> {row["الهدف"]}<br>
<b>العائد/المخاطرة:</b> {row["العائد/المخاطرة"]} | <b>الكمية:</b> {row["الكمية (سهم)"]} سهم<br>
{history_line(history, r, interval)}
</div>""",
            unsafe_allow_html=True)
        code = TV_CODES.get(name, name)
        tf = "D" if interval == "1d" else "60"
        st.link_button("📈 افتح في TradingView",
                       f"https://www.tradingview.com/chart/?symbol={code}&interval={tf}")
        if st.toggle("اعرض الشارت مع الوقف والهدف", key=f"tv_{name}"):
            components.html(lines_chart(df, r), height=420)


@st.cache_data(ttl=900, show_spinner="جاري تحميل الأسعار...")
def load(symbol, interval):
    import yfinance as yf
    period = {"1d": "10y", "1h": "730d"}[interval]
    df = yf.download(YAHOO.get(symbol, symbol), period=period, interval=interval,
                     auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


def show_journal():
    """Table of the paper trades written daily by journal.py."""
    st.subheader("سجل الصفقات التلقائي (على الورق)")
    try:
        t = pd.read_csv("paper_trades.csv")
    except (FileNotFoundError, pd.errors.EmptyDataError):
        t = pd.DataFrame()
    if t.empty:
        st.info("لا توجد صفقات مسجلة بعد.")
        return
    names = {"mylist": "قائمتي", "scanner": "الماسح"}
    summary = []
    for key, g in t.groupby("list"):
        done = g[g["status"].isin(["هدف", "وقف"])]
        summary.append({
            "القائمة": names.get(key, key),
            "مفتوحة": int((g["status"] == "مفتوحة").sum()),
            "مغلقة": len(done),
            "نسبة النجاح": f"{(done['R'] > 0).mean():.0%}" if len(done) else "—",
            "التوقع (R)": f"{done['R'].mean():.2f}" if len(done) else "—"})
    st.dataframe(pd.DataFrame(summary), hide_index=True)
    view = t.drop(columns="signal_close").replace({"list": names}).rename(columns={
        "list": "القائمة", "symbol": "الرمز", "wave": "الموجة",
        "signal_date": "تاريخ الإشارة", "stop": "الوقف", "target": "الهدف",
        "entry_date": "تاريخ الدخول", "entry": "الدخول",
        "exit_date": "تاريخ الخروج", "exit": "الخروج", "status": "الحالة"})
    st.dataframe(view.iloc[::-1], hide_index=True)
    st.download_button("تنزيل السجل", t.to_csv(index=False).encode("utf-8-sig"),
                       "paper_trades.csv", "text/csv")


def main():
    st.set_page_config(page_title="ماسح الموجات", layout="wide")
    st.title("ماسح الموجات")
    with st.expander("📒 سجل الصفقات"):
        show_journal()
    text = st.sidebar.text_area(
        "الشركات (افصل بفاصلة)",
        DEFAULT_SYMBOLS)
    scanner = st.sidebar.checkbox("ماسح الأسهم القوية", False)
    interval = st.sidebar.selectbox("الفريم", ["1d", "1h"])
    if scanner:
        interval = "1d"  # the strength rules are defined in days
        st.sidebar.caption("الماسح: يومي، شراء فقط، وقائمته الخاصة.")
    pct = st.sidebar.slider("حجم الموجة (نسبة الانعكاس %)", 1.0, 15.0,
                            5.0 if interval == "1d" else 2.5, 0.5)

    st.sidebar.markdown("**فلتر المتابعة**")
    max_stop = st.sidebar.slider("أقصى بعد عن الوقف %", 2.0, 30.0, 30.0, 0.5)
    min_rr = st.sidebar.slider("أقل عائد/مخاطرة", 0.0, 4.0, 0.0, 0.25)
    wave3_only = st.sidebar.checkbox("موجة 3 فقط", False)
    use_macd = st.sidebar.checkbox("تأكيد MACD للبطاقات", False)
    show_all = st.sidebar.checkbox("اعرض كل الشركات", False)
    capital = st.sidebar.number_input("رأس المال ($)", 100.0, value=10000.0, step=500.0)
    risk = st.sidebar.slider("المخاطرة لكل صفقة %", 0.25, 3.0, 0.25, 0.25)
    filters = (max_stop, min_rr, wave3_only)

    if scanner:
        text = STRONG_UNIVERSE
    symbols = list(dict.fromkeys(s.strip().upper() for s in text.split(",") if s.strip()))
    results, data, failed = {}, {}, []
    for sym in symbols:
        try:
            full = load(sym, interval)
            df = full.iloc[:-1]  # count on closed candles only
            if len(df) < 60:
                raise ValueError("no data")
            now = float(full["Close"].iloc[-1])  # latest available price
            data[sym], results[sym] = df, count_wave(df, pct, now)
        except Exception:
            failed.append(sym)
    if failed:
        st.warning("تعذر جلب: " + "، ".join(failed))
    if not results:
        return

    def fmt(x):
        return "—" if pd.isna(x) else f"{x:.2f}"

    rows = []
    for name, r in results.items():
        ok = not pd.isna(r["stop"]) and passes(
            r["wave"], r["price"], r["stop"], r["target"], *filters)
        if ok and use_macd:
            direction = 1 if "صاعدة" in r["direction"] else -1
            ok = direction * macd_hist(data[name])[-1] > 0
        warning = ""
        if scanner and ok:
            ok = "صاعدة" in r["direction"] and bool(strength(data[name])[-1])
            if ok:
                try:
                    ok = profit_margin(name) > 0
                except Exception:
                    warning = " | تأكد من ربحيتها بنفسك"
        if not (ok or show_all):
            continue
        dist = abs(r["price"] - r["stop"])
        qty = 0 if pd.isna(dist) or dist == 0 else int(
            min(capital * risk / 100 / dist, capital / r["price"]))
        rows.append({
            "الشركة": name, "مناسبة": "✅" if ok else "",
            "الاتجاه": r["direction"], "الموجة": r["wave"],
            "السعر": fmt(r["price"]), "وقف الخسارة (الإبطال)": fmt(r["stop"]),
            "بعد السعر عن الوقف %": "—" if pd.isna(dist) else f"{dist / r['price']:.2%}",
            "الهدف": fmt(r["target"]), "العائد/المخاطرة": fmt(r["rr"]),
            "الكمية (سهم)": qty if ok else "—",
            "الحالة": r["note"] + warning, "_dist": dist / r["price"]})
    rows.sort(key=lambda x: (x["مناسبة"] != "✅", x["_dist"] if x["_dist"] == x["_dist"] else 9))
    good = [x for x in rows if x["مناسبة"]]
    st.subheader(f"الفرص المناسبة الآن: {len(good)}")
    if not good:
        st.info("لا توجد شركة تطابق الفلاتر الآن.")
    history = history_stats(data, pct) if good else {}
    for row in good:
        name = row["الشركة"]
        card(row, interval, data[name], results[name], history)
    if show_all:
        table = pd.DataFrame(rows).drop(columns="_dist")
        st.dataframe(table.astype(str), hide_index=True)

    sym = st.selectbox("اعرض شارت", list(results))
    components.html(lines_chart(data[sym], results[sym]), height=420)
    st.caption("عد آلي مبسط لموجات إليوت، وليس توصية. راجع الاختبار التاريخي.")
    if st.checkbox("شغّل الاختبار التاريخي لكل الشركات"):
        show_backtest(data, pct, risk, filters, scanner)


if __name__ == "__main__":
    main()
