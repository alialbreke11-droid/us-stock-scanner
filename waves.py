"""Elliott-style wave screener (Streamlit). Simplified, rule-based counting."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def zigzag(high, low, pct):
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
        elif trend <= 0 and i > lo_i and high[i] >= low[lo_i] * (1 + r):
            pivots.append((lo_i, low[lo_i], "L"))
            trend, hi_i = 1, i
    return pivots


def count_wave(df, pct, price=None):
    high, low = df["High"].to_numpy(), df["Low"].to_numpy()
    if price is None:
        price = float(df["Close"].iloc[-1])
    piv = zigzag(high, low, pct)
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


@st.cache_data(ttl=120)
def load(symbol, interval):
    import yfinance as yf
    period = {"1d": "2y", "1h": "730d"}[interval]
    df = yf.download(symbol, period=period, interval=interval,
                     auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


def main():
    st.set_page_config(page_title="ماسح الموجات", layout="wide")
    st.title("ماسح الموجات")
    text = st.sidebar.text_area(
        "الشركات (افصل بفاصلة)",
        "AAPL,MSFT,NVDA,AMZN,GOOGL,META,TSLA,AMD,NFLX,AVGO")
    interval = st.sidebar.selectbox("الفريم", ["1d", "1h"])
    pct = st.sidebar.slider("حجم الموجة (نسبة الانعكاس %)", 1.0, 15.0,
                            5.0 if interval == "1d" else 2.5, 0.5)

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

    table = pd.DataFrame([{
        "الشركة": s, "الاتجاه": r["direction"], "الموجة": r["wave"],
        "السعر": fmt(r["price"]), "وقف الخسارة (الإبطال)": fmt(r["stop"]),
        "بعد السعر عن الوقف %": "—" if pd.isna(r["stop"]) else
            f"{abs(r['price'] - r['stop']) / r['price']:.2%}",
        "الهدف": fmt(r["target"]), "العائد/المخاطرة": fmt(r["rr"]),
        "الحالة": r["note"]} for s, r in results.items()])
    st.dataframe(table, hide_index=True)

    sym = st.selectbox("اعرض شارت", list(results))
    r, df = results[sym], data[sym]
    fig = go.Figure(go.Candlestick(x=df.index, open=df["Open"], high=df["High"],
                                   low=df["Low"], close=df["Close"], name=sym))
    fig.add_scatter(x=[df.index[p[0]] for p in r["pivots"]],
                    y=[p[1] for p in r["pivots"]], mode="lines", name="الموجات")
    if r["used"]:
        fig.add_scatter(x=[df.index[p[0]] for p in r["used"]],
                        y=[p[1] for p in r["used"]], mode="markers+text",
                        text=[str(i) for i in range(len(r["used"]))],
                        textposition="top center", name="العد")
    if not pd.isna(r["stop"]):
        fig.add_hline(y=r["stop"], line_color="red", annotation_text="وقف / إبطال")
        fig.add_hline(y=r["target"], line_color="green", annotation_text="هدف")
    fig.update_layout(height=550, xaxis_rangeslider_visible=False)
    st.plotly_chart(fig)
    st.caption("عد آلي مبسط لموجات إليوت، وليس توصية. لم يُختبر أداؤه تاريخياً.")


if __name__ == "__main__":
    main()
