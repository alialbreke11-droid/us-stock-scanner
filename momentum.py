"""
اختبار الزخم الشهري: شراء أقوى 5 أسهم وتبديلها أول كل شهر، وكاش إذا ضعف السوق.
القواعد ثابتة قبل رؤية النتائج. الترتيب من إغلاق الشهر السابق، والتنفيذ بافتتاح أول يوم.
"""
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

import app  # قائمة الأسهم

TOP = 5
LOOKBACK = 126   # 6 أشهر
MARKET_MA = 200


def symbol_list():
    both = app.DEFAULT_SYMBOLS.split(",") + app.STRONG_UNIVERSE.split(",")
    return [s for s in dict.fromkeys(both) if s not in ("SPX", "NDX", "SPY", "QQQ")]


@st.cache_data(ttl=3600, show_spinner=False)
def load(symbols: tuple):
    """أسعار الافتتاح والإغلاق اليومية (الأيام المغلقة فقط)."""
    opens, closes = {}, {}
    for k in range(0, len(symbols), 20):
        chunk = list(symbols[k:k + 20])
        raw = yf.download(chunk, period="10y", interval="1d", group_by="ticker",
                          auto_adjust=True, progress=False, threads=True)
        for s in chunk:
            try:
                df = raw[s][["Open", "Close"]].dropna()
            except KeyError:
                continue
            if len(df) > LOOKBACK:
                opens[s], closes[s] = df["Open"], df["Close"]
    o, c = pd.DataFrame(opens).sort_index(), pd.DataFrame(closes).sort_index()
    if c.empty:
        return o, c
    if c.index.tz is not None:
        o.index, c.index = o.index.tz_localize(None), c.index.tz_localize(None)
    now = pd.Timestamp.now(tz="America/New_York")
    if c.index[-1].date() == now.date() and now.hour < 16:
        o, c = o.iloc[:-1], c.iloc[:-1]
    return o, c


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


def main():
    st.set_page_config(page_title="اختبار الزخم الشهري", page_icon="📅", layout="wide")
    st.markdown("<style>.block-container{direction:rtl;text-align:right}</style>", unsafe_allow_html=True)
    st.title("📅 أقوى 5 أسهم، تبديل شهري")
    st.caption("أول يوم تداول بالشهر: نشتري أقوى 5 أسهم صعوداً في 6 أشهر بالتساوي. "
               "إذا كان SPY تحت متوسط 200 يوم نبقى كاش. لا يوجد وقف خسارة يومي.")
    with st.sidebar:
        capital = st.number_input("رأس المال ($)", 500.0, 10_000_000.0, 10_000.0, 500.0)
        cost = st.number_input("العمولة + الانزلاق لكل طرف (%)", 0.0, 1.0, 0.05, 0.01)
        text = st.text_area("الرموز", ",".join(symbol_list()), height=200)
        if st.button("🔄 تحديث البيانات"):
            load.clear()

    symbols = tuple(dict.fromkeys([s.strip().upper() for s in text.split(",") if s.strip()] + ["SPY"]))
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


if __name__ == "__main__":
    main()
