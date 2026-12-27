"""Order blocks + trend + swing waves + risk management (Streamlit).

Signals use closed candles only and entries are at the next candle's open.
Swing points are used only after they are confirmed, so nothing repaints.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# ---------------- strategy ----------------
def add_indicators(df, fast=50, slow=200):
    df = df.copy()
    df["ema_fast"] = df["Close"].ewm(span=fast, adjust=False).mean()
    df["ema_slow"] = df["Close"].ewm(span=slow, adjust=False).mean()
    prev = df["Close"].shift()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev).abs(),
                    (df["Low"] - prev).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    return df


def analyze(df, swing=5, warmup=200, use_waves=True):
    """Return (signals, active_blocks, swings). signal: 1 buy, -1 sell, 0 none."""
    o, h, l, c = (df[k].to_numpy() for k in ["Open", "High", "Low", "Close"])
    ef, es = df["ema_fast"].to_numpy(), df["ema_slow"].to_numpy()
    n = len(df)
    signals = np.zeros(n, dtype=int)
    highs, lows, blocks, swings = [], [], [], []
    broken_high = broken_low = None

    for i in range(n):
        # 1) waves: a pivot at p is known only after `swing` more candles
        p = i - swing
        if p >= swing:
            if h[p] == h[p - swing:i + 1].max():
                highs.append((p, h[p]))
                swings.append((p, h[p], "H"))
            if l[p] == l[p - swing:i + 1].min():
                lows.append((p, l[p]))
                swings.append((p, l[p], "L"))

        # 2) drop broken blocks
        blocks = [b for b in blocks
                  if not (b["side"] == 1 and c[i] < b["low"])
                  and not (b["side"] == -1 and c[i] > b["high"])]

        # 3) retest of an existing block -> signal
        up = ef[i] > es[i] and c[i] > es[i]
        down = ef[i] < es[i] and c[i] < es[i]
        wave_up = wave_down = True
        if use_waves:
            two = len(highs) > 1 and len(lows) > 1
            wave_up = two and highs[-1][1] > highs[-2][1] and lows[-1][1] > lows[-2][1]
            wave_down = two and highs[-1][1] < highs[-2][1] and lows[-1][1] < lows[-2][1]

        for b in list(blocks):
            if b["side"] == 1:
                hit = l[i] <= b["high"] and c[i] > b["high"] and c[i] > o[i]
                ok = up and wave_up
            else:
                hit = h[i] >= b["low"] and c[i] < b["low"] and c[i] < o[i]
                ok = down and wave_down
            if hit and ok and i >= warmup:
                signals[i] = b["side"]
                blocks.remove(b)  # each block is used once
                break

        # 4) new block: last opposite candle before a structure break
        if highs and highs[-1][0] != broken_high and c[i] > highs[-1][1]:
            broken_high = highs[-1][0]
            for j in range(i - 1, max(i - 20, -1), -1):
                if c[j] < o[j]:
                    blocks.append({"side": 1, "start": j, "low": l[j], "high": h[j]})
                    break
        if lows and lows[-1][0] != broken_low and c[i] < lows[-1][1]:
            broken_low = lows[-1][0]
            for j in range(i - 1, max(i - 20, -1), -1):
                if c[j] > o[j]:
                    blocks.append({"side": -1, "start": j, "low": l[j], "high": h[j]})
                    break

    return signals, blocks[-6:], swings


# ---------------- risk & backtest ----------------
def position_size(capital, risk_pct, entry, stop):
    dist = abs(entry - stop)
    if dist <= 0 or entry <= 0 or capital <= 0:
        return 0
    return int(min(capital * risk_pct / 100 / dist, capital / entry))


def backtest(df, signals, capital=10000, risk_pct=1.0, atr_mult=1.5, rr=2.0,
             cost_pct=0.05, allow_short=False):
    o, h, l, c, atr = (df[k].to_numpy() for k in ["Open", "High", "Low", "Close", "atr"])
    equity, pos, trades = capital, None, []
    curve = []
    for i in range(len(df)):
        if pos is None and i > 0 and signals[i - 1] != 0:
            side = signals[i - 1]
            if side == 1 or allow_short:
                entry = o[i]
                stop = entry - side * atr_mult * atr[i - 1]
                qty = position_size(equity, risk_pct, entry, stop)
                if qty > 0:
                    pos = dict(side=side, entry=entry, stop=stop, qty=qty, at=i,
                               target=entry + side * rr * abs(entry - stop))
        if pos:
            s, price = pos["side"], None
            # conservative: if stop and target are both inside a candle, stop wins
            if (s == 1 and l[i] <= pos["stop"]) or (s == -1 and h[i] >= pos["stop"]):
                price = min(o[i], pos["stop"]) if s == 1 else max(o[i], pos["stop"])
            elif (s == 1 and h[i] >= pos["target"]) or (s == -1 and l[i] <= pos["target"]):
                price = pos["target"]
            if price is not None:
                cost = (pos["entry"] + price) * pos["qty"] * cost_pct / 100
                pnl = (price - pos["entry"]) * s * pos["qty"] - cost
                equity += pnl
                trades.append({"دخول": df.index[pos["at"]], "خروج": df.index[i],
                               "النوع": "شراء" if s == 1 else "بيع",
                               "سعر الدخول": round(pos["entry"], 4),
                               "سعر الخروج": round(price, 4),
                               "الكمية": pos["qty"], "الربح/الخسارة": round(pnl, 2)})
                pos = None
        open_pnl = (c[i] - pos["entry"]) * pos["side"] * pos["qty"] if pos else 0
        curve.append(equity + open_pnl)
    return pd.DataFrame(trades), pd.Series(curve, index=df.index, name="رأس المال")


# ---------------- UI ----------------
@st.cache_data(ttl=300)
def load(symbol, interval):
    import yfinance as yf
    period = {"15m": "60d", "1h": "730d", "1d": "10y"}[interval]
    df = yf.download(symbol, period=period, interval=interval,
                     auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


def main():
    st.set_page_config(page_title="محلل البلوكات والترند", layout="wide")
    st.title("البلوكات + الترند + الموجات")
    s = st.sidebar
    symbol = s.text_input("الرمز", "AAPL").strip().upper()
    interval = s.selectbox("الفريم", ["1d", "1h", "15m"])
    capital = s.number_input("رأس المال ($)", 100.0, value=10000.0, step=500.0)
    risk = s.slider("المخاطرة لكل صفقة %", 0.25, 3.0, 1.0, 0.25)
    atr_mult = s.slider("الوقف (مضاعف ATR)", 0.5, 4.0, 1.5, 0.25)
    rr = s.slider("العائد مقابل المخاطرة", 1.0, 5.0, 2.0, 0.5)
    swing = s.slider("حساسية الموجة (شموع)", 2, 15, 5)
    cost = s.number_input("تكلفة كل تنفيذ %", 0.0, 1.0, 0.05, 0.01)
    use_waves = s.checkbox("فلتر الموجات", True)
    allow_short = s.checkbox("تفعيل البيع (شورت)", False)
    closed_only = s.checkbox("استبعاد آخر شمعة (قد تكون غير مغلقة)", True)

    try:
        df = load(symbol, interval)
    except Exception as e:
        st.error(f"تعذر جلب البيانات: {e}")
        return
    if closed_only:
        df = df.iloc[:-1]
    if len(df) < 260:
        st.warning("البيانات غير كافية أو الرمز غير صحيح.")
        return

    df = add_indicators(df)
    signals, blocks, swings = analyze(df, swing=swing, use_waves=use_waves)
    trades, curve = backtest(df, signals, capital, risk, atr_mult, rr, cost, allow_short)

    last = df.iloc[-1]
    sig = signals[-1]
    if sig == 1 or (sig == -1 and allow_short):
        entry = last["Close"]
        stop = entry - sig * atr_mult * last["atr"]
        target = entry + sig * rr * abs(entry - stop)
        st.success(f"إشارة {'شراء' if sig == 1 else 'بيع'} | دخول تقريبي {entry:.2f} | "
                   f"وقف {stop:.2f} | هدف {target:.2f} | "
                   f"الكمية {position_size(capital, risk, entry, stop)}")
    else:
        st.info("لا توجد إشارة على آخر شمعة.")

    view = df.iloc[-250:]
    offset = len(df) - len(view)
    x = view.index.astype(str)
    fig = go.Figure(go.Candlestick(x=x, open=view["Open"], high=view["High"],
                                   low=view["Low"], close=view["Close"], name=symbol))
    for col, name in [("ema_fast", "EMA 50"), ("ema_slow", "EMA 200")]:
        fig.add_scatter(x=x, y=view[col], name=name, mode="lines")
    for b in blocks:
        fig.add_shape(type="rect", x0=str(df.index[max(b["start"], offset)]), x1=x[-1],
                      y0=b["low"], y1=b["high"], line_width=0, opacity=0.2,
                      fillcolor="green" if b["side"] == 1 else "red")
    pts = [p for p in swings if p[0] >= offset]
    fig.add_scatter(x=[str(df.index[p[0]]) for p in pts], y=[p[1] for p in pts],
                    mode="markers", name="قمم وقيعان")
    for side, mark, color, name in [(1, "triangle-up", "green", "شراء"),
                                    (-1, "triangle-down", "red", "بيع")]:
        idx = [i for i in range(offset, len(df)) if signals[i] == side]
        fig.add_scatter(x=[str(df.index[i]) for i in idx],
                        y=[df["Low" if side == 1 else "High"].iloc[i] for i in idx],
                        mode="markers", name=name,
                        marker=dict(symbol=mark, size=14, color=color))
    fig.update_layout(height=600, xaxis_rangeslider_visible=False,
                      xaxis=dict(type="category", nticks=8))
    st.plotly_chart(fig)

    st.subheader("الاختبار التاريخي")
    if trades.empty:
        st.write("لا توجد صفقات بهذه الإعدادات.")
        return
    pnl = trades["الربح/الخسارة"]
    loss = -pnl[pnl < 0].sum()
    a, b, c_, d, e = st.columns(5)
    a.metric("الصفقات", len(trades))
    b.metric("نسبة النجاح", f"{(pnl > 0).mean():.0%}")
    c_.metric("صافي العائد", f"{curve.iloc[-1] / capital - 1:.1%}")
    d.metric("أقصى تراجع", f"{(curve / curve.cummax() - 1).min():.1%}")
    e.metric("عامل الربح", f"{pnl[pnl > 0].sum() / loss:.2f}" if loss else "—")
    st.caption(f"للمقارنة: الشراء والاحتفاظ لنفس الفترة "
               f"{df['Close'].iloc[-1] / df['Close'].iloc[200] - 1:.1%}")
    st.line_chart(curve.iloc[200:])
    st.dataframe(trades)
    st.caption("أداة تعليمية، والأداء السابق لا يضمن المستقبل.")


if __name__ == "__main__":
    main()
