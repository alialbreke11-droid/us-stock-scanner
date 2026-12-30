"""Wolfe-wave screener (buy only): 7 conditions across 1h / 15m / 5m / 2m.

Every rule uses only candles and swings that were closed and confirmed at that moment
(no lookahead, no repainting).
"""
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import json as _json

# Standalone dark-mode TradingView Lightweight Charts renderer (no dependency on app.py)
TV_CODES = {}


def lines_chart(df, info):
    """Render candlesticks + Wolfe points 1-4 + optional Stop/Target/Price dashed lines."""
    tail = df.tail(120)
    candles = [
        {
            "time": int(ts.timestamp()),
            "open": round(float(r["Open"]), 4),
            "high": round(float(r["High"]), 4),
            "low": round(float(r["Low"]), 4),
            "close": round(float(r["Close"]), 4),
        }
        for ts, r in tail.iterrows()
    ]
    markers = []
    for label_idx, pt in enumerate(info.get("used") or [], start=1):
        bar_i, px, side = pt
        if 0 <= bar_i < len(df):
            ts_pt = int(df.index[bar_i].timestamp())
            markers.append({
                "time": ts_pt,
                "position": "belowBar" if side == "L" else "aboveBar",
                "color": "#facc15",
                "shape": "circle",
                "text": str(label_idx),
            })
    lines_js = []
    for key, title, color in (
        ("price", "السعر", "#94a3b8"),
        ("stop", "الوقف", "#ef4444"),
        ("target", "الهدف", "#10b981"),
    ):
        val = info.get(key)
        if val is not None and not np.isnan(val):
            lines_js.append({"price": round(float(val), 4), "title": title, "color": color})
    return f"""
    <div id="wchart" style="width:100%;height:400px;background:#0d1117;border-radius:8px;"></div>
    <script src="https://unpkg.com/lightweight-charts@4.1.1/dist/lightweight-charts.standalone.production.js"></script>
    <script>
      const el = document.getElementById('wchart');
      const chart = LightweightCharts.createChart(el, {{
        layout: {{ background: {{ color: '#0d1117' }}, textColor: '#cbd5e1' }},
        grid: {{ vertLines: {{ color: '#1e293b' }}, horzLines: {{ color: '#1e293b' }} }},
        timeScale: {{ timeVisible: true, borderColor: '#334155' }},
        rightPriceScale: {{ borderColor: '#334155' }},
      }});
      const series = chart.addCandlestickSeries({{
        upColor: '#10b981', downColor: '#ef4444',
        borderVisible: false, wickUpColor: '#10b981', wickDownColor: '#ef4444',
      }});
      series.setData({_json.dumps(candles)});
      const markers = {_json.dumps(markers)}.sort((a,b) => a.time - b.time);
      if (markers.length) series.setMarkers(markers);
      for (const ln of {_json.dumps(lines_js, ensure_ascii=False)}) {{
        series.createPriceLine({{
          price: ln.price, color: ln.color, lineWidth: 2,
          lineStyle: 2, axisLabelVisible: true, title: ln.title,
        }});
      }}
      chart.timeScale().fitContent();
    </script>
    """

STEPS = [
    "اتجاه السوق 1H",
    "موجة إليوت 3 (15M)",
    "موجة الذيب (15M)",
    "سحب السيولة 5M",
    "CHoCH / MSS 2M",
    "OB + FVG 2M",
    "تأكيد الدخول 2M",
]
MINUTES = {"2m": 2, "5m": 5, "15m": 15, "1h": 60}

DEFAULT_SYMBOLS = (
    "SPX,NDX,SPY,QQQ,NVDA,AAPL,TSLA,MSFT,AMZN,META,GOOGL,CRWD,RDDT,XOM,ARM,"
    "FSLR,ANET,AVGO,LOW,SBUX,DLTR,CVX,SPCX,ADBE,SNDX,MRVL,KLAC,AEM,ZM,NUE,"
    "APD,QCOM,SHOP,ABNB,LYFT,SNOW,DOCU,CSCO,INTC"
)
# Large US companies outside banking and insurance. NOT Sharia-screened.
STRONG_UNIVERSE = (
    "AAPL,MSFT,NVDA,AVGO,AMD,QCOM,TXN,AMAT,LRCX,KLAC,MU,ADI,MRVL,ANET,CSCO,"
    "ORCL,CRM,ADBE,NOW,INTU,PANW,CRWD,FTNT,SNPS,CDNS,APH,GLW,ACN,IBM,DELL,"
    "GOOGL,META,AMZN,SHOP,TSLA,"
    "LLY,JNJ,MRK,ABBV,TMO,ABT,DHR,ISRG,SYK,BSX,REGN,VRTX,AMGN,"
    "CAT,DE,HON,GE,ETN,EMR,PH,UNP,UPS,"
    "LIN,APD,SHW,ECL,NUE,FCX,XOM,CVX,COP,SLB,EOG,"
    "HD,LOW,TJX,NKE,PG,CL"
)



def fractals(df, k):
    """Raw swing points (index, price, 'H'|'L'); each is confirmed k bars later."""
    h, l = df["High"].to_numpy(), df["Low"].to_numpy()
    for i in range(k, len(df) - k):
        if h[i] == h[i - k:i + k + 1].max():
            yield i, float(h[i]), "H"
        if l[i] == l[i - k:i + k + 1].min():
            yield i, float(l[i]), "L"


def add_pivot(out, point):
    """Keep swings alternating: a more extreme same-side point replaces the last."""
    if out and out[-1][2] == point[2]:
        better = point[1] >= out[-1][1] if point[2] == "H" else point[1] <= out[-1][1]
        if better:
            out[-1] = point
    else:
        out.append(point)


def causal_fractals(df, k, kind):
    """Confirmed raw swing points as (confirm_idx, swing_idx, price).

    Unlike alternating pivots built on the full future DataFrame, a confirmed
    raw fractal is never retroactively overwritten by a later bar.
    """
    out = []
    for idx, price, side in fractals(df, k):
        if side == kind:
            out.append((idx + k, idx, price))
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
        p = list(piv[-4:])
        end = point[0] + k + 1  # bars known when this swing was confirmed
        p1, p2, p3, p4 = p
        if p1[2] != "L" or p4[0] in seen:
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
        wave0, wave1 = float(low[zero]), float(high[top])
        if wave1 <= wave0 or top >= p3[0]:
            continue
        out.append({"p": p, "known": end - 1, "wave0": wave0, "wave1": wave1})
    return out


def bar_end(df, tf):
    return df.index + pd.Timedelta(minutes=MINUTES[tf])


def analyze(m15, m5, m2, market, min_rr=1.5, require_ob_fvg=True):
    """Return every setup found, with how far it progressed (stage 1-7)."""
    if min(len(m15), len(m5), len(m2)) < 100 or len(market) < 60:
        return []
    ema = market["Close"].ewm(span=50, adjust=False).mean()
    up = (market["Close"] > ema) & (ema > ema.shift(5))
    up_times = bar_end(market, "1h")
    end15, end5, end2 = bar_end(m15, "15m"), bar_end(m5, "5m"), bar_end(m2, "2m")
    low5, close5 = m5["Low"].to_numpy(), m5["Close"].to_numpy()
    o, h, l, c = (m2[x].to_numpy() for x in ["Open", "High", "Low", "Close"])

    # Strictly causal confirmed fractals (no retroactive replacement)
    swings5_low = causal_fractals(m5, 3, "L")
    swings2_high = causal_fractals(m2, 3, "H")
    results = []

    for w in wolfe_candidates(m15):
        p1, p2, p3, p4 = w["p"]
        t4 = end15[w["known"]]
        k = up_times.searchsorted(t4, side="right") - 1
        if k < 50 or not bool(up.iloc[k]):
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
            # Keep scanning if this sweep is shallower than 0.382 instead of aborting
            depth = (w["wave1"] - low5[i]) / (w["wave1"] - w["wave0"])
            if depth < 0.382:
                continue
            earlier = [v for conf, j, v in swings5_low if conf < i and j > i - 60]
            if earlier and low5[i] < earlier[-1] < close5[i]:
                sweep = i
                break

        if sweep is None:
            results.append(s)
            continue
        s.update(stage=4, time=end5[sweep])

        a = m2.index.searchsorted(m5.index[sweep])
        b = m2.index.searchsorted(end5[sweep])
        if a >= b:
            continue
        bottom = a + int(np.argmin(l[a:b]))
        stop = float(l[bottom])

        # Strictly causal: swing high formed before bottom AND confirmed before bar i
        choch = None
        for i in range(bottom + 1, min(bottom + 60, len(m2))):
            if l[i] < stop:
                break
            before = [v for conf, j, v in swings2_high if j < bottom and conf < i and j > bottom - 80]
            if before and c[i] > before[-1]:
                choch = i
                break
        if choch is None:
            results.append(s)
            continue
        s.update(stage=5, time=end2[choch])

        if require_ob_fvg:
            block = next(
                (j for j in range(choch - 1, max(bottom - 5, 0), -1) if c[j] < o[j]),
                None,
            )
            gap = next(
                (j for j in range(choch, bottom + 1, -1) if l[j] > h[j - 2]),
                None,
            )
            if block is None or gap is None:
                results.append(s)
                continue
            zone_low = float(l[block])
            zone_high = float(max(h[block], l[gap]))
            s.update(stage=6, zone=(zone_low, zone_high))

            for i in range(max(choch, gap) + 1, min(choch + 60, len(m2))):
                if l[i] < stop:
                    s["stage"] = 0  # failed
                    break
                if l[i] <= zone_high and c[i] > o[i] and c[i] > zone_low:
                    x = m15.index.searchsorted(m2.index[i], side="right") - 1
                    target = float(line(p1, p4, x))
                    entry = float(c[i])
                    if target > entry > stop and (target - entry) / (entry - stop) >= min_rr:
                        s.update(
                            stage=7,
                            time=end2[i],
                            i=i,
                            entry=entry,
                            stop=stop,
                            target=target,
                        )
                    else:
                        s["stage"] = 0
                    break
        else:
            # Relaxed 6/7 mode: enter immediately on CHoCH candle close
            x = m15.index.searchsorted(m2.index[choch], side="right") - 1
            target = float(line(p1, p4, x))
            entry = float(c[choch])
            if target > entry > stop and (target - entry) / (entry - stop) >= min_rr:
                s.update(
                    stage=7,
                    time=end2[choch],
                    i=choch,
                    entry=entry,
                    stop=stop,
                    target=target,
                )
            else:
                s["stage"] = 0

        if s["stage"]:
            results.append(s)
    return results


def backtest(m2, setups, cost_pct=0.05, min_rr=1.5):
    o, h, l = (m2[x].to_numpy() for x in ["Open", "High", "Low"])
    trades, free_from = [], 0
    for s in sorted((x for x in setups if x["stage"] == 7), key=lambda x: x["i"]):
        k = s["i"] + 1
        if k >= len(m2) or k < free_from:
            continue
        entry = float(o[k])
        if not (s["stop"] < entry < s["target"]):
            continue
        if (s["target"] - entry) / (entry - s["stop"]) < min_rr:
            continue
        for i in range(k, len(m2)):
            if l[i] <= s["stop"]:
                price = float(min(o[i], s["stop"]))
            elif h[i] >= s["target"]:
                price = float(s["target"])
            else:
                continue
            gain = price - entry - (entry + price) * cost_pct / 100
            r_val = round(gain / (entry - s["stop"]), 2)
            trades.append({
                "دخول": m2.index[k],
                "خروج": m2.index[i],
                "R": r_val,
                "النتيجة": "ربح" if r_val > 0 else "خسارة",
            })
            free_from = i + 1
            break
    return trades


def portfolio_filter(trades, max_open=5):
    """Apply a portfolio-wide max concurrent open positions cap."""
    if not trades or max_open <= 0:
        return trades
    ordered = sorted(trades, key=lambda t: t["دخول"])
    kept, active_exits = [], []
    for t in ordered:
        active_exits = [ex for ex in active_exits if ex > t["دخول"]]
        if len(active_exits) < max_open:
            kept.append(t)
            active_exits.append(t["خروج"])
    return kept


def _to_utc(df):
    if df.index.tz is None:
        df = df.copy()
        df.index = df.index.tz_localize("UTC")
    else:
        df = df.copy()
        df.index = df.index.tz_convert("UTC")
    return df


@st.cache_data(ttl=300, show_spinner="جاري تحميل الأسعار...")
def load_all(symbols, interval):
    import yfinance as yf

    if not symbols:
        return {}
    raw = yf.download(
        list(symbols),
        period="60d",
        interval=interval,
        group_by="ticker",
        auto_adjust=True,
        progress=False,
    )
    if raw is None or raw.empty:
        return {}
    now = pd.Timestamp.now(tz="UTC")
    out = {}
    is_multi = isinstance(raw.columns, pd.MultiIndex)
    for s in symbols:
        try:
            if is_multi:
                if s not in raw.columns.get_level_values(0):
                    continue
                df = raw[s].dropna()
            else:
                if len(symbols) != 1:
                    continue
                df = raw.dropna()
            if df.empty or not all(col in df.columns for col in ("Open", "High", "Low", "Close")):
                continue
            df = _to_utc(df)
            df = df[bar_end(df, interval) <= now]  # closed candles only
            if not df.empty:
                out[s] = df
        except Exception:
            continue
    return out


def badge(text, color):
    return (
        "<span style='display:inline-block;padding:3px 10px;border-radius:8px;"
        f"color:white;margin-left:6px;font-size:14px;background:{color}'>{text}</span>"
    )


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
            label, color, _ = status(x, m2)
            tags = badge("شراء BUY 🟢", "#059669") + badge(label, color)
        else:
            tags = badge(f"قيد التكوين {x['stage']}/7", "#d97706")
            tags += badge("ليست إشارة دخول", "#475569")
        when = x["time"].tz_convert("Asia/Riyadh")
        lines = [f"<b>السعر الحالي:</b> {price:.2f}"]
        if done:
            dist = x["entry"] - x["stop"]
            qty = int(min(capital * risk / 100 / dist, capital / x["entry"])) if dist > 0 else 0
            rr = (x["target"] - x["entry"]) / dist if dist > 0 else 0.0
            lines += [
                f"<b>إغلاق إشارة الدخول:</b> {x['entry']:.2f}",
                f"<b>وقف الخسارة:</b> {x['stop']:.2f} (يبعد {dist / x['entry']:.2%})",
                f"<b>الهدف (EPA 1-4):</b> {x['target']:.2f}",
                f"<b>العائد/المخاطرة:</b> {rr:.2f} | <b>الكمية:</b> {qty} سهم",
            ]
        lines.append(f"<small>آخر تقدم: {when:%m-%d %H:%M} بتوقيت الرياض</small>")
        st.markdown(
            "<div dir='rtl' style='text-align:right;line-height:2'>"
            f"<h3 style='margin:0'>{s}</h3>{tags}<br>"
            + "<br>".join(lines)
            + "</div>",
            unsafe_allow_html=True,
        )
        st.progress(x["stage"] / 7)
        with st.expander(f"الشروط: {x['stage']} من 7"):
            st.write(
                "  \n".join(
                    ("✅ " if n < x["stage"] else "⬜ ") + name
                    for n, name in enumerate(STEPS)
                )
            )
        code = TV_CODES.get(s, s)
        st.link_button(
            "📈 افتح في TradingView",
            f"https://www.tradingview.com/chart/?symbol={code}&interval=15",
        )
        if st.toggle("اعرض الشارت مع الوقف والهدف", key=f"c_{s}"):
            p = x["w"]["p"]
            levels = (
                {"stop": x["stop"], "target": x["target"]}
                if done
                else {"stop": np.nan, "target": np.nan}
            )
            components.html(
                lines_chart(m15, {"used": p, "price": price, **levels}),
                height=420,
            )
            st.caption("الأرقام 1 إلى 4 هي نقاط الذيب على الشارت.")


def main():
    st.set_page_config(page_title="ماسح موجات الذيب", layout="wide")
    st.title("🐺 ماسح موجات الذيب (شراء فقط)")
    def_list = [s.strip() for s in DEFAULT_SYMBOLS.split(",") if s.strip() and s.strip() not in ("SPX", "NDX")]
    str_list = [s.strip() for s in STRONG_UNIVERSE.split(",") if s.strip()]
    both_list = list(dict.fromkeys(def_list + str_list))
    choice = st.sidebar.radio(
        "قائمة الشركات",
        [
            f"قائمتي ({len(def_list)})",
            f"الشركات الكبرى ({len(str_list)})",
            f"الاثنتان معاً ({len(both_list)})",
        ],
        index=0,
    )
    if choice.startswith("قائمتي"):
        default = ",".join(def_list)
    elif choice.startswith("الشركات الكبرى"):
        default = ",".join(str_list)
    else:
        default = ",".join(both_list)
    text = st.sidebar.text_area("الشركات", default)
    cost = st.sidebar.number_input("تكلفة كل تنفيذ %", 0.0, 1.0, 0.05, 0.01)
    capital = st.sidebar.number_input("رأس المال ($)", 100.0, value=10000.0, step=500.0)
    risk = st.sidebar.slider("المخاطرة لكل صفقة %", 0.25, 3.0, 0.25, 0.25)
    min_rr = st.sidebar.slider("أقل عائد/مخاطرة (Min R:R)", 1.0, 4.0, 1.5, 0.25)
    max_open = st.sidebar.slider("أقصى صفقات مفتوحة معاً", 1, 20, 5, 1)
    require_ob_fvg = st.sidebar.toggle("تفعيل شرط OB + FVG (2M)", value=True)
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
        setups = analyze(
            m15, m5, m2, market, min_rr=min_rr, require_ob_fvg=require_ob_fvg
        )
        trades += [
            {"الشركة": s, **t}
            for t in backtest(m2, setups, cost_pct=cost, min_rr=min_rr)
        ]
        last_days = sorted(set(m2.index.date))[-2:]
        recent = [x for x in setups if x["time"].date() in last_days]
        if recent:
            found.append((s, max(recent, key=lambda x: (x["stage"], x["time"]))))

    trades = portfolio_filter(trades, max_open=max_open)
    ready = [x for x in found if x[1]["stage"] == 7]
    near = [x for x in found if 4 <= x[1]["stage"] < 7]
    a, b, c = st.columns(3)
    a.metric("تم فحصها", loaded)
    b.metric("مكتملة", len(ready))
    c.metric("قريبة", len(near))
    if not found:
        st.info("لا توجد نماذج في آخر يومي تداول. هذا طبيعي مع الشروط الصارمة.")

    for s, x in sorted(found, key=lambda v: (-v[1]["stage"], v[0])):
        if x["stage"] >= min_stage:
            card(s, x, frames["15m"][s], frames["2m"][s], capital, risk)

    st.subheader("📒 سجل الصفقات المكتملة (آخر 60 يوماً)")
    from pathlib import Path
    csv_path = Path("wolfe_trades.csv")
    if csv_path.exists():
        try:
            jdf = pd.read_csv(csv_path)
            if not jdf.empty:
                cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=60)
                jts = pd.to_datetime(jdf["signal_time"], utc=True, errors="coerce")
                jdf = jdf[(jts >= cutoff) & (jdf["status"].astype(str) != "WATCH")].copy()
            if jdf.empty:
                st.info("لا توجد صفقات مكتملة مسجّلة خلال آخر 60 يوماً حتى الآن.")
            else:
                jdf["وقت الإشارة"] = (
                    pd.to_datetime(jdf["signal_time"], utc=True, errors="coerce")
                    .dt.tz_convert("Asia/Riyadh")
                    .dt.strftime("%m-%d %H:%M")
                )
                status_map = {"OPEN": "مفتوحة ⏳", "WIN": "ربح ✅", "LOSS": "خسارة ❌"}
                jdf["الحالة"] = jdf["status"].astype(str).map(lambda v: status_map.get(v, v))
                show_cols = {
                    "symbol": "الشركة",
                    "وقت الإشارة": "وقت الإشارة",
                    "entry": "الدخول",
                    "stop": "الوقف",
                    "target": "الهدف",
                    "rr": "R:R",
                    "الحالة": "الحالة",
                    "R": "صافي R",
                }
                avail = [c for c in show_cols if c in jdf.columns]
                st.dataframe(jdf[avail].rename(columns=show_cols), hide_index=True, use_container_width=True)
        except Exception:
            st.warning("تعذر قراءة wolfe_trades.csv حالياً.")
    else:
        st.info("سيظهر الجدول هنا تلقائياً بعد أول تشغيل لبوت wolfe_auto_alerts.py.")

    st.subheader("الاختبار التاريخي (آخر 60 يوماً)")
    if not trades:
        st.write("لا توجد صفقات مغلقة.")
    else:
        t = pd.DataFrame(trades).sort_values("دخول")
        net_r = t["R"].sum()
        equity = t["R"].cumsum()
        max_dd = float((equity - equity.cummax()).min())
        loss = -t.loc[t["R"] <= 0, "R"].sum()
        pf = f"{t.loc[t['R'] > 0, 'R'].sum() / loss:.2f}" if loss else "—"
        a, b, c, d, e = st.columns(5)
        a.metric("الصفقات", len(t))
        b.metric("نسبة النجاح", f"{(t['R'] > 0).mean():.0%}")
        c.metric("صافي R", f"{net_r:+.2f}R")
        d.metric("عامل الربح", pf)
        e.metric("أقصى تراجع", f"{max_dd:.2f}R")
        st.dataframe(t, hide_index=True)
    st.caption(
        "أقل من 30 صفقة لا يُحكم عليها. الباكتيست يدخل بسعر افتتاح الشمعة التالية مع "
        "حساب العمولة وسقف الصفقات المفتوحة. أسعار Yahoo قد تتأخر. ليست توصية."
    )


if __name__ == "__main__":
    main()
