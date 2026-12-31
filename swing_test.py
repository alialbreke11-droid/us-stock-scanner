"""
اختبار طريقة خطي الهايكي آشي مع منطقة الطلب - شراء فقط.
الخطان = أعلى وأسفل آخر شمعة هايكي مغلقة. الشموع والتنفيذ بالأسعار الحقيقية.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf

import app  # قائمة الأسهم والشارت

BREAK_DAYS = 10     # كسر أعلى 10 أيام يثبت منطقة الطلب
ZONE_LIFE = 60      # عمر المنطقة بالأيام
TOUCH_DAYS = 5      # يجب لمس المنطقة خلال آخر 5 أيام
SLOTS = 5
MAX_POSITION = 0.2
MAIN = "4 ساعات + ساعة مع منطقة طلب"
DAILY = "يومي فقط مع منطقة طلب"
NOZONE = "4 ساعات + ساعة بدون منطقة"
# فلاتر إضافية فوق قاعدة «بدون منطقة»، حدودها ثابتة قبل رؤية النتائج
EXTRA = {"بدون منطقة + حجم قوي": "vol_ok",
         "بدون منطقة + السوق صاعد": "mkt_ok",
         "بدون منطقة + أقوى من SPY": "rs_ok"}
RULES = [MAIN, DAILY, NOZONE, *EXTRA]
WHALE_FILE = Path(__file__).with_name("whales.csv")
FOLLOW = NOZONE                 # القاعدة التي نتابعها ورقياً
RECORD_START = "2026-12-29"     # السجل الورقي يحسب من هذا التاريخ


def symbol_list():
    both = app.DEFAULT_SYMBOLS.split(",") + app.STRONG_UNIVERSE.split(",")
    return [s for s in dict.fromkeys(both) if s not in ("SPX", "NDX")]


def _download(symbols, interval, period):
    """تحميل على دفعات. يرجع قاموس رمز -> شموع."""
    out = {}
    for k in range(0, len(symbols), 20):
        chunk = list(symbols[k:k + 20])
        raw = yf.download(chunk, period=period, interval=interval, group_by="ticker",
                          auto_adjust=True, progress=False, threads=True)
        for s in chunk:
            try:
                df = raw[s][["Open", "High", "Low", "Close", "Volume"]].dropna()
            except KeyError:
                continue
            if not df.empty:
                out[s] = df
    return out


@st.cache_data(ttl=900, show_spinner=False)
def load(symbols: tuple) -> dict:
    daily, hourly = _download(symbols, "1d", "5y"), _download(symbols, "1h", "730d")
    now = pd.Timestamp.now(tz="America/New_York")
    out = {}
    for s in symbols:
        if s not in daily or s not in hourly:
            continue
        d, h = daily[s], hourly[s]
        if d.index.tz is not None:
            d.index = d.index.tz_localize(None)
        if h.index.tz is None:
            h.index = h.index.tz_localize("America/New_York")
        else:
            h.index = h.index.tz_convert("America/New_York")
        # الشموع المغلقة فقط (آخر شمعة ساعة تنتهي 4:00)
        close_time = h.index.normalize() + pd.Timedelta(hours=16)
        end = h.index + pd.Timedelta(hours=1)
        h = h[end.where(end < close_time, close_time) <= now]
        if len(d) and d.index[-1].date() == now.date() and now.hour < 16:
            d = d.iloc[:-1]
        if len(h) > 300 and len(d) > 200:
            out[s] = (d, h)
    return out


def heikin_lines(df):
    """أعلى وأسفل كل شمعة هايكي."""
    o, h, lo, c = (df[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    ha_close = (o + h + lo + c) / 4
    ha_open = np.empty(len(c))
    ha_open[0] = (o[0] + c[0]) / 2
    for i in range(1, len(c)):
        ha_open[i] = (ha_open[i - 1] + ha_close[i - 1]) / 2
    return np.maximum(h, np.maximum(ha_open, ha_close)), np.minimum(lo, np.minimum(ha_open, ha_close))


def above_prev(close, upper):
    """إيجابي: الإغلاق فوق أعلى شمعة الهايكي السابقة."""
    return np.r_[False, close[1:] > upper[:-1]]


def demand_zones(d):
    """آخر شمعة هابطة قبل كسر قمة. ترجع (يوم الكسر، أسفل، أعلى، يوم الإلغاء)."""
    o, h, lo, c = (d[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    zones, used = [], set()
    for b in range(BREAK_DAYS, len(c)):
        if not c[b] > h[b - BREAK_DAYS:b].max():
            continue
        for k in range(b - 1, max(b - 6, -1), -1):
            if c[k] < o[k]:
                if k not in used:
                    used.add(k)
                    broken = np.flatnonzero(c[b + 1:] < lo[k])
                    dead = b + 1 + broken[0] if len(broken) else len(c)
                    zones.append((b, lo[k], h[k], dead))
                break
    return zones


def in_zone(zones, day, price, lows, today_low):
    """هل لمس السعر منطقة طلب حية خلال آخر أيام وبقي فوق أسفلها؟ (lows: قيعان الأيام المغلقة قبل day)."""
    for b, z_low, z_high, dead in zones:
        if not (b < day and day - b <= ZONE_LIFE and dead >= day and price > z_low):
            continue
        recent = lows[max(b + 1, day - TOUCH_DAYS + 1):day]
        lowest = min(today_low, recent.min()) if len(recent) else today_low
        if lowest <= z_high:
            return True
    return False


def prepare(d, h):
    """كل الحسابات لسهم واحد. كل قيمة تعتمد على ما قبلها فقط."""
    dates = h.index.tz_localize(None).normalize()
    opens, highs, lows, closes = (h[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    # فريم 4 ساعات: كل 4 ساعات من بداية الجلسة
    number = pd.Series(1, index=dates).groupby(level=0).cumsum().to_numpy() - 1
    key = pd.MultiIndex.from_arrays([dates, number // 4])
    group = pd.factorize(key)[0]
    h4 = h.groupby(group).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
    up4, low4 = heikin_lines(h4)
    pos4 = above_prev(h4["Close"].to_numpy(), up4)
    # آخر شمعة 4 ساعات مغلقة عند إغلاق كل ساعة
    # آخر شمعة تعتبر نهاية اليوم فقط إذا كانت شمعة 3:30 (وإلا فاليوم لم ينته)
    day_last = np.r_[dates[1:] != dates[:-1], h.index[-1].hour == 15 and h.index[-1].minute == 30]
    closed = np.where((number % 4 == 3) | day_last, group, group - 1)
    up1, _ = heikin_lines(h)
    both = above_prev(closes, up1) & np.where(closed >= 0, pos4[closed.clip(0)], False)
    trigger = both & ~np.r_[False, both[:-1]]

    # حجم ساعة الإشارة مقابل متوسط نفس الساعة في آخر 20 جلسة
    volume = h["Volume"].astype(float)
    usual = volume.groupby(h.index.time).transform(lambda v: v.shift().rolling(20, min_periods=10).mean())
    d_up, d_low = heikin_lines(d)
    d_close, d_lows = d["Close"].to_numpy(), d["Low"].to_numpy()
    return {
        "dates": dates, "day": d.index.searchsorted(dates), "o": opens, "h": highs, "l": lows, "c": closes,
        "today_low": pd.Series(lows).groupby(dates).cummin().to_numpy(),
        "vol_ok": (volume >= 1.5 * usual).to_numpy(), "trigger": trigger, "closed4": closed, "low4": low4, "day_last": day_last,
        "d_dates": d.index, "d_up": d_up, "d_low": d_low, "d_close": d_close, "d_lows": d_lows,
        "d_pos": above_prev(d_close, d_up), "zones": demand_zones(d),
        "rank": (d["Close"] / d["Close"].shift(126) - 1).to_numpy(),
    }


def entry_signal(p, i, rule):
    """عند إغلاق الساعة i: هل توجد إشارة؟ ترجع سعر الوقف أو None."""
    day = p["day"][i]
    if day < 1 or day > len(p["d_dates"]):
        return None
    if rule == DAILY:
        if day == len(p["d_dates"]):
            return None
        # تقرأ بعد إغلاق اليوم
        if not (p["day_last"][i] and p["d_pos"][day] and not p["d_pos"][day - 1]):
            return None
        if not in_zone(p["zones"], day, p["c"][i], p["d_lows"], p["d_lows"][day]):
            return None
        return p["d_low"][day - 1]
    if not p["trigger"][i] or p["closed4"][i] < 1:
        return None
    if rule == MAIN and not in_zone(p["zones"], day, p["c"][i], p["d_lows"], p["today_low"][i]):
        return None
    if rule in EXTRA and not p[EXTRA[rule]][i]:
        return None
    return p["low4"][p["closed4"][i] - 1]  # الخط الأحمر لفريم 4 ساعات


def add_market(prep):
    """فلترا السوق والقوة النسبية، من إغلاق اليوم السابق فقط."""
    spy = prep.get("SPY")
    if spy is not None:
        close = pd.Series(spy["d_close"], index=spy["d_dates"])
        up = close > close.rolling(50).mean()
        strength = pd.Series(spy["rank"], index=spy["d_dates"])
    for p in prep.values():
        ok_mkt, ok_rs = np.zeros(len(p["c"]), bool), np.zeros(len(p["c"]), bool)
        if spy is not None:
            prev = p["day"] - 1
            have = prev >= 0
            days = p["d_dates"][prev[have]]
            ok_mkt[have] = up.reindex(days, method="ffill").fillna(False).to_numpy(bool)
            ok_rs[have] = p["rank"][prev[have]] > strength.reindex(days, method="ffill").to_numpy()
        p["mkt_ok"], p["rs_ok"] = ok_mkt, ok_rs


def options_activity(symbol):
    """حجم عقود Call و Put المنتهية خلال 45 يوماً (من Yahoo). None إذا لم تتوفر."""
    try:
        ticker = yf.Ticker(symbol)
        today = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
        calls = puts = 0.0
        for expiry in ticker.options:
            if 0 <= (pd.Timestamp(expiry) - today).days <= 45:
                chain = ticker.option_chain(expiry)
                calls += float(chain.calls["volume"].fillna(0).sum())
                puts += float(chain.puts["volume"].fillna(0).sum())
    except Exception:
        return None
    return int(calls), int(puts)


def verdict(calls, puts):
    if calls + puts < 500:
        return "⚪ لا يكفي"
    if calls >= 1.5 * puts:
        return "✅ يؤيد"
    if puts >= 1.5 * calls:
        return "❌ يعاكس"
    return "➖ غير واضح"


@st.cache_data(ttl=900, show_spinner=False)
def options_line(symbol):
    found = options_activity(symbol)
    if found is None:
        return "🐋 نشاط الأوبشن: غير متوفر الآن"
    calls, puts = found
    return f"🐋 نشاط الأوبشن الآن: Call {calls:,} مقابل Put {puts:,} ← **{verdict(calls, puts)}**"


def read_whales():
    if not WHALE_FILE.exists():
        return pd.DataFrame(columns=["symbol", "signal_date", "recorded_at", "calls", "puts", "verdict"])
    return pd.read_csv(WHALE_FILE, dtype={"signal_date": str})


def show_whales(trades):
    """مقارنة نتائج الصفقات حسب نشاط الأوبشن المسجل وقت الإشارة."""
    st.subheader("🐋 هل يفيد نشاط الأوبشن؟")
    saved = read_whales()
    if saved.empty:
        st.write("لا يوجد تسجيل بعد. يبدأ بعد تركيب whales.py و whales.yml في GitHub.")
        return
    found = dict(zip(zip(saved["symbol"], saved["signal_date"]), saved["verdict"]))
    groups = {}
    for t in trades:
        key = (t["symbol"], f"{t['signal']:%Y-%m-%d}")
        if key in found:
            groups.setdefault(found[key], []).append(t)
    rows = []
    for name, items in groups.items():
        closed = [t["r"] for t in items if t["why"] != "مفتوحة"]
        rows.append({"النشاط وقت الإشارة": name, "مستمرة": len(items) - len(closed), "مغلقة": len(closed),
                     "نسبة النجاح": f"{np.mean([r > 0 for r in closed]) * 100:.0f}%" if closed else "-",
                     "متوسط R": f"{np.mean(closed):+.2f}" if closed else "-"})
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption(f"الإشارات المسجلة: {len(saved)}. لا تحكم قبل 30 صفقة مغلقة على الأقل.")


def simulate(symbol, p, rule, cost_pct):
    out, i, n = [], 40, len(p["c"])
    o, lo, c = p["o"], p["l"], p["c"]
    while i < n - 1:
        stop = entry_signal(p, i, rule)
        e = i + 1  # الدخول بافتتاح الساعة التالية
        if stop is None or not o[e] > stop:
            i += 1
            continue
        entry, armed, exit_p, why = o[e], False, None, "مفتوحة"
        for x in range(e, n):
            if x > e and p["day_last"][x - 1]:
                # إغلاق يومي تحت الخط الأحمر اليومي، بعد ارتفاعه فوق الدخول
                day = p["day"][x - 1]
                if 0 < day < len(p["d_dates"]):
                    line = p["d_low"][day - 1]
                    armed = armed or line >= entry
                    if armed and p["d_close"][day] < line:
                        exit_p, why = o[x], "الخط اليومي"
                        break
            if x > e and o[x] <= stop:
                exit_p, why = o[x], "وقف بفجوة"
                break
            if lo[x] <= stop:
                exit_p, why = stop, "وقف"
                break
        if exit_p is None:  # صفقة مفتوحة تقيّم بآخر سعر
            exit_p, x = c[n - 1], n - 1
        cost = (entry + exit_p) * cost_pct / 100
        # خط الخروج اليومي للصفقة المفتوحة، إذا تفعل
        line = p["d_low"][-1] if why == "مفتوحة" and armed else np.nan
        day = min(p["day"][i], len(p["rank"]) - 1)
        out.append({"symbol": symbol, "signal": p["dates"][i], "entry_date": p["dates"][e],
                    "exit_date": p["dates"][x], "entry": entry, "stop": stop, "exit": exit_p, "why": why,
                    "days": int(p["day"][x] - p["day"][e]), "line": line, "now": c[n - 1], "stop_pct": (entry - stop) / entry * 100,
                    "r": (exit_p - entry - cost) / (entry - stop),
                    "pct": (exit_p - entry - cost) / entry * 100,
                    "rank": p["rank"][max(day - 1, 0)]})
        if why == "مفتوحة":
            break
        i = x
    return out


def portfolio(trades, closes, calendar, risk_pct, cost_pct):
    """محفظة واحدة: حد أقصى 5 صفقات وحجم محسوب من المخاطرة."""
    by_entry = {}
    for t in trades:
        by_entry.setdefault(t["entry_date"], []).append(t)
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
    return yearly * 100, (1 - curve / curve.cummax()).max() * 100


def run_backtest(data, prep, risk_pct, cost_pct):
    add_market(prep)
    calendar = pd.DatetimeIndex(sorted(set().union(*[set(p["dates"]) for p in prep.values()])))
    closes = pd.DataFrame({s: d["Close"] for s, (d, _) in data.items()}).reindex(calendar).ffill()
    rows, checks, all_trades = [], {}, {}
    for rule in RULES:
        trades = [t for s, p in prep.items() for t in simulate(s, p, rule, cost_pct)]
        if not trades:
            continue
        t = pd.DataFrame(trades).sort_values("signal").reset_index(drop=True)
        middle = calendar[len(calendar) // 2]
        first, second = t.r[t.signal < middle].mean(), t.r[t.signal >= middle].mean()
        curve, taken = portfolio(trades, closes, calendar, risk_pct, cost_pct)
        yearly, dd = curve_stats(curve)
        gains, losses = t.r[t.r > 0].sum(), -t.r[t.r < 0].sum()
        rows.append({"القاعدة": rule, "الصفقات": str(len(t)), "نسبة النجاح": f"{(t.r > 0).mean() * 100:.0f}%",
                     "متوسط R": f"{t.r.mean():+.2f}", "بدون أفضل 5": f"{t.r.sort_values().iloc[:-5].mean():+.2f}",
                     "R النصف الأول": f"{first:+.2f}", "R النصف الثاني": f"{second:+.2f}",
                     "متوسط % للصفقة": f"{t.pct.mean():+.2f}%", "بعد الوقف": f"{t.stop_pct.mean():.1f}%",
                     "أيام الاحتفاظ": f"{t.days.mean():.1f}", "معامل الربح": f"{gains / losses:.2f}" if losses else "-",
                     "عائد المحفظة سنوياً": f"{yearly:+.1f}%", "أقصى تراجع": f"{dd:.1f}%",
                     "مفتوحة": str((t.why == "مفتوحة").sum())})
        checks[rule] = [("50 صفقة على الأقل", len(t) >= 50), ("متوسط R بعد التكلفة +0.15", t.r.mean() >= 0.15),
                        ("النصفان موجبان", first > 0 and second > 0), ("تراجع المحفظة 10% أو أقل", dd <= 10)]
        all_trades[rule] = t
    for name, curve in [("SPY شراء واحتفاظ", closes["SPY"] if "SPY" in closes else None),
                        ("كل أسهم القائمة احتفاظ", (1 + closes.pct_change(fill_method=None).mean(axis=1).fillna(0)).cumprod())]:
        if curve is not None:
            yearly, dd = curve_stats(curve.dropna())
            rows.append({"القاعدة": name, "عائد المحفظة سنوياً": f"{yearly:+.1f}%", "أقصى تراجع": f"{dd:.1f}%"})
    return pd.DataFrame(rows).fillna(""), checks, all_trades, f"{calendar[0]:%Y-%m-%d} إلى {calendar[-1]:%Y-%m-%d}"


def follow(prep, cost_pct):
    """صفقات القاعدة المتابعة: كلها محسوبة من الأسعار، فلا تضيع إذا لم تفتح الشاشة."""
    trades, waiting = [], []
    last = max(p["dates"][-1] for p in prep.values())
    for s, p in prep.items():
        mine = simulate(s, p, FOLLOW, cost_pct)
        trades += mine
        n = len(p["c"])
        stop = entry_signal(p, n - 1, FOLLOW)  # إشارة على آخر ساعة مغلقة
        holding = any(t["why"] == "مفتوحة" for t in mine)
        if stop is not None and not holding and p["dates"][-1] == last and p["c"][-1] > stop:
            waiting.append((s, float(p["c"][-1]), float(stop)))
    return last, trades, waiting


def status(t):
    if t["why"] == "مفتوحة":
        return "🟡 مستمرة"
    return "✅ خرجت بربح" if t["r"] > 0 else "❌ خسارة"


def trade_table(trades):
    rows = []
    for t in sorted(trades, key=lambda t: (t["entry_date"], t["symbol"]), reverse=True):
        opened = t["why"] == "مفتوحة"
        price = t["now"] if opened else t["exit"]
        r = (price - t["entry"]) / (t["entry"] - t["stop"]) if opened else t["r"]
        pct = (price / t["entry"] - 1) * 100 if opened else t["pct"]
        rows.append({
            "الرمز": t["symbol"], "الحالة": status(t), "النتيجة R": f"{r:+.2f}", "الربح %": f"{pct:+.1f}%",
            "تاريخ الدخول": f"{t['entry_date']:%m-%d}", "الدخول": f"{t['entry']:.2f}",
            "الآن / الخروج": f"{price:.2f}", "الوقف": f"{t['stop']:.2f}",
            "خط الخروج": f"{t['line']:.2f}" if opened and not np.isnan(t["line"]) else "-",
            "تاريخ الخروج": "-" if opened else f"{t['exit_date']:%m-%d}",
            "سبب الخروج": "-" if opened else t["why"],
            "السجل": "جديدة" if t["entry_date"] >= pd.Timestamp(RECORD_START) else "محسوبة من الماضي",
        })
    return pd.DataFrame(rows)


def show_stats(title, trades):
    closed = [t for t in trades if t["why"] != "مفتوحة"]
    wins = sum(t["r"] > 0 for t in closed)
    st.markdown(f"**{title}**")
    a, b, c, d = st.columns(4)
    a.metric("مستمرة", len(trades) - len(closed))
    b.metric("مغلقة (ربح / خسارة)", f"{wins} / {len(closed) - wins}")
    c.metric("نسبة النجاح", f"{wins / len(closed) * 100:.0f}%" if closed else "-")
    d.metric("متوسط R للمغلقة", f"{np.mean([t['r'] for t in closed]):+.2f}" if closed else "-")
    # الصافي: المغلقة بعد التكلفة، والمستمرة ربح لم يتحقق بعد
    done = sum(t["r"] for t in closed)
    running = sum((t["now"] - t["entry"]) / (t["entry"] - t["stop"]) for t in trades if t["why"] == "مفتوحة")
    e, f, g = st.columns(3)
    e.metric("صافي المغلقة (R)", f"{done:+.1f}")
    f.metric("المستمرة الآن (R)", f"{running:+.1f}")
    g.metric("المجموع (R)", f"{done + running:+.1f}")


def card(symbol, price, stop, df, capital, risk):
    shares = int(min(capital * risk / 100 / (price - stop), capital * MAX_POSITION / price))
    with st.container(border=True):
        st.markdown(f"### {symbol}")
        st.markdown(f"سعر الإشارة **{price:.2f}** | الوقف **{stop:.2f}** ({(stop / price - 1) * 100:.1f}%)")
        st.markdown(f"الكمية: **{shares}** سهم (≈ {shares * price:,.0f}$)")
        st.markdown(options_line(symbol))
        st.link_button("فتح في TradingView",
                       f"https://www.tradingview.com/chart/?symbol={app.TV_CODES.get(symbol, symbol)}&interval=240",
                       use_container_width=True)
        if st.toggle("عرض الشارت اليومي", key=f"chart-{symbol}"):
            components.html(app.lines_chart(df, {"used": [], "price": price, "stop": stop, "target": np.nan}),
                            height=420)


def open_card(t, df):
    with st.container(border=True):
        pct = (t["now"] / t["entry"] - 1) * 100
        r = (t["now"] - t["entry"]) / (t["entry"] - t["stop"])
        st.markdown(f"### {t['symbol']} 🟡 مستمرة")
        st.markdown(f"الدخول **{t['entry']:.2f}** ({t['entry_date']:%m-%d}) | الآن **{t['now']:.2f}**")
        st.markdown(f"الربح **{pct:+.1f}%** ({r:+.2f}R) | الوقف **{t['stop']:.2f}**")
        if pd.notna(t["line"]):
            st.markdown(f"خط الخروج اليومي: **{t['line']:.2f}**")
        st.markdown(options_line(t["symbol"]))
        st.link_button("فتح في TradingView",
                       f"https://www.tradingview.com/chart/?symbol={app.TV_CODES.get(t['symbol'], t['symbol'])}&interval=D",
                       use_container_width=True)
        if st.toggle("عرض الشارت اليومي", key=f"open-{t['symbol']}"):
            components.html(app.lines_chart(df, {"used": [], "price": t["entry"], "stop": t["stop"], "target": np.nan}),
                            height=420)


def show_follow(data, prep, capital, risk, cost):
    if st.button("🔄 تحديث البيانات", use_container_width=True):
        load.clear()
        st.rerun()
    last, trades, waiting = follow(prep, cost)
    st.caption(f"متابعة ورقية لقاعدة «{FOLLOW}» (لم تجتز الشروط، لا تدخلها بمال). آخر بيانات: {last:%Y-%m-%d}")

    st.subheader("🆕 إشارات جديدة تنتظر الدخول")
    if not waiting:
        st.write("لا توجد الآن. حدّث الصفحة بعد إغلاق الساعة التالية.")
    for s, price, stop in waiting:
        card(s, price, stop, data[s][0], capital, risk)

    opened = sorted((t for t in trades if t["why"] == "مفتوحة" and t["entry_date"] >= pd.Timestamp(RECORD_START)),
                    key=lambda t: t["entry_date"], reverse=True)
    st.subheader(f"🟡 الصفقات المفتوحة في السجل الجديد ({len(opened)})")
    if not opened:
        st.write("لا توجد صفقات مفتوحة.")
    for t in opened[:10]:
        open_card(t, data[t["symbol"]][0])
    if len(opened) > 10:
        st.caption("البطاقات لأحدث 10 صفقات، والبقية في الجدول تحت.")

    st.subheader("📒 سجل الصفقات")
    days = st.selectbox("اعرض صفقات آخر (يوم):", [30, 60, 90], index=1)
    shown = [t for t in trades if t["entry_date"] >= last - pd.Timedelta(days=days)]
    new = [t for t in trades if t["entry_date"] >= pd.Timestamp(RECORD_START)]
    choice = st.radio("الحالة:", ["الكل", "🟡 مستمرة", "✅ خرجت بربح", "❌ خسارة"], horizontal=True)
    rows = [t for t in shown if choice == "الكل" or status(t) == choice]
    if rows:
        table = trade_table(rows)
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.download_button("⬇️ تنزيل الجدول", table.to_csv(index=False).encode("utf-8-sig"),
                           "paper_lines.csv", "text/csv", use_container_width=True)
    else:
        st.write("لا توجد صفقات.")

    show_stats(f"السجل الجديد (دخلت من {RECORD_START}) — هذا الذي نحكم به", new)
    show_stats(f"آخر {days} يوماً (فيها صفقات محسوبة من الماضي) — للاطلاع", shown)
    st.caption("النسبة من الصفقات المغلقة فقط. في أول الأيام تظهر الخسائر أسرع من الأرباح، لأن الرابحة تبقى مستمرة أطول.")

    show_whales(new)

    older = [t for t in trades if t["why"] == "مفتوحة" and t["entry_date"] < last - pd.Timedelta(days=days)]
    if older:
        with st.expander(f"صفقات أقدم ما زالت مستمرة ({len(older)})"):
            st.dataframe(trade_table(older), use_container_width=True, hide_index=True)


def main():
    st.set_page_config(page_title="SMC والهايكي", page_icon="🧠", layout="wide")
    st.markdown("<style>.block-container{direction:rtl;text-align:right}</style>", unsafe_allow_html=True)
    # المختارة فقط هي التي تحمل بياناتها
    if st.radio("الشاشة", ["🧠 SMC", "🧪 الهايكي"], horizontal=True, key="screen") == "🧠 SMC":
        import smc  # هنا لأن smc يستورد هذا الملف
        smc.body()
        return
    st.title("🧪 خطا الهايكي + منطقة الطلب")
    st.caption("شراء فقط. دخول بإغلاق فوق الخط الأعلى على 4 ساعات والساعة. وقف تحت خط 4 ساعات، "
               "وخروج بإغلاق يومي تحت الخط اليومي.")
    with st.sidebar:
        capital = st.number_input("رأس المال ($)", 500.0, 10_000_000.0, 10_000.0, 500.0)
        risk = st.number_input("المخاطرة لكل صفقة (%)", 0.1, 2.0, 0.5, 0.05)
        cost = st.number_input("العمولة + الانزلاق لكل طرف (%)", 0.0, 1.0, 0.05, 0.01)
        text = st.text_area("الرموز", ",".join(symbol_list()), height=200)

    symbols = tuple(dict.fromkeys([s.strip().upper() for s in text.split(",") if s.strip()] + ["SPY"]))
    with st.spinner("جاري تحميل بيانات الساعة واليومي (قد يأخذ دقيقة)..."):
        data = load(symbols)
        prep = {s: prepare(d, h) for s, (d, h) in data.items()}
    if not prep:
        st.error("تعذر تحميل البيانات من yfinance، حاول بعد قليل.")
        return
    missing = [s for s in symbols if s not in data]
    if missing:
        st.caption("رموز بلا بيانات كافية: " + "، ".join(missing))

    tab_now, tab_test = st.tabs(["📋 متابعة الصفقات", "🧪 الاختبار التاريخي"])
    with tab_test:
        if st.button("🧪 شغل الاختبار", type="primary", use_container_width=True):
            with st.spinner("جاري الاختبار..."):
                st.session_state["lines_bt"] = run_backtest(data, prep, risk, cost)
        if "lines_bt" in st.session_state:
            table, checks, trades, period = st.session_state["lines_bt"]
            st.write(f"الفترة: {period}")
            st.dataframe(table, use_container_width=True, hide_index=True)
            for rule, items in checks.items():
                st.subheader(f"{'✅' if all(ok for _, ok in items) else '❌'} {rule}")
                for name, ok in items:
                    st.write(f"{'✅' if ok else '❌'} {name}")
            if MAIN in trades:
                st.download_button("⬇️ تنزيل صفقات القاعدة الأساسية",
                                   trades[MAIN].to_csv(index=False).encode("utf-8-sig"),
                                   "heikin_lines_trades.csv", "text/csv", use_container_width=True)
        st.caption("قائمة الأسهم اختيرت اليوم من شركات نجحت، لذلك النتائج التاريخية أعلى من الواقع.")

    with tab_now:
        show_follow(data, prep, capital, risk, cost)


if __name__ == "__main__":
    main()
