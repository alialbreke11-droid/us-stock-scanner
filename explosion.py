"""
درجة الانفجار من 10 للأسهم الصغيرة والكبيرة (يومي، شراء فقط)، مع اختبار تاريخي.
تفتح من تبويب «💥 الانفجار» في swing_test.py.

كل درجة تحسب من الشموع المغلقة حتى ذلك اليوم فقط. الحدود ثابتة قبل رؤية النتائج.
"""
import numpy as np
import pandas as pd
import streamlit as st

import app
import momentum as m      # تحذير الأرباح
import swing_test as sw   # التحميل وإحصاءات المحفظة

LARGE, SMALL, MINE = "كبيرة", "صغيرة", "قائمتي"
# أسهم صغيرة ومتقلبة. القائمة يدوية: بعضها قد يكبر أو يُشطب، وعدلها من الشاشة.
SMALL_CAPS = (
    "SOUN,BBAI,RGTI,QBTS,QUBT,ACHR,JOBY,LUNR,RDW,SPIR,BKSY,PL,NNE,SMR,OKLO,UUUU,UEC,DNN,URG,"
    "PLUG,FCEL,BLNK,CHPT,EVGO,ENVX,QS,SLDP,AMPX,EOSE,NVTS,WOLF,AEHR,INDI,POET,LAES,ARQQ,SERV,"
    "RR,ONDS,RCAT,UMAC,MARA,RIOT,CLSK,HUT,CIFR,WULF,IREN,BTBT,TEM,RXRX,SDGR,BEAM,NTLA,"
    "DNA,PACB,HIMS,OPEN,LMND,ROOT,UPST,FUBO,GPRO,PTON,MVIS,OUST,AEVA,TMC,USAR,MP")

READY = 7                 # درجة الاستعداد
HOLD = 10                 # أقصى مدة بالجلسات
MOVE_ATR = 3.0            # الانفجار: حركة 3 أضعاف ATR (يساوي بين الصغيرة والكبيرة)
STOP_ATR = 1.5            # الوقف، فالهدف يساوي 2R
CHASE_ATR = 1.0           # لا دخول إذا افتتح أعلى من الإغلاق بأكثر من هذا
VOL_BREAK = 1.5           # حجم الاختراق مقابل المتوسط
MIN_DOLLARS = 2_000_000   # أقل سيولة يومية
COST = {LARGE: 0.05, SMALL: 0.25}  # عمولة + انزلاق لكل طرف %

PARTS = {  # الاسم: أقصى نقاط
    "انضغاط": 2, "قيعان صاعدة": 1, "قرب المقاومة": 1, "سحب سيولة": 1, "جفاف الحجم": 1,
    "حجم شرائي": 1, "اتجاه صاعد": 1, "أقوى من SPY": 1, "السوق صاعد": 1}
RULES = ["درجة 7+ ثم اختراق", "اختراق بدون شرط الدرجة", "دخول عشوائي"]  # الأولى ناجحة للكبيرة فلا تعدل
BASE = RULES[1:]          # للمقارنة فقط
EMA = 20                  # المتوسط الأسي للصغيرة
EARLY, CROSS_MA, CROSS_MACD = "وصول 7+ بدون انتظار", f"درجة 7+ ثم تجاوز متوسط {EMA}", "درجة 7+ ثم تقاطع الماكدي"
# سكويز الماكدي حسب شرح @BusinessEnroll (يوليو 2022): الماكدي إيجابي ويقترب من السلبي، ثم يكمل إيجابيته
# بدون تقاطع. الدخول بانفراج الخطين واختراق شمعة المقاومة. الأرقام من اختيارنا، لأنه لم يحددها.
TOUCH = "سكويز الماكدي ثم انفراج واختراق"
TOUCH_ATR = 0.10   # تقارب الخطين: المسافة بينهما 0.1 ATR أو أقل
TOUCH_DAYS = 3     # شموع الضغط التي يخترق السعر قمتها
CANDIDATES = {LARGE: [RULES[0], TOUCH], SMALL: [RULES[0], CROSS_MA, CROSS_MACD, EARLY, TOUCH]}
RECORD_START = "2026-12-31"  # السجلات الورقية: الدخول من هذا التاريخ


# ---------- الحسابات ----------
def macd_signals(h, c, atr):
    """(تقاطع صاعد، سكويز الآن، سكويز ثم انفراج واختراق) لأي فريم."""
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    line = macd.ewm(span=9, adjust=False).mean()
    cross = (macd > line) & (macd.shift() <= line.shift())
    gap = (macd - line) / atr
    positive = (gap.rolling(5).min() > 0) & (macd > 0)            # إيجابي بلا انقطاع وفوق الصفر
    was_wide = gap.rolling(10).max() >= 2 * TOUCH_ATR              # كان الانفراج واضحاً قبل الضغط
    tight = positive & was_wide & (gap <= TOUCH_ATR)
    pressed = tight.astype(int).shift().rolling(TOUCH_DAYS).max() == 1
    return cross, tight, pressed & positive & (gap > gap.shift()) & (c > h.shift().rolling(TOUCH_DAYS).max())


def true_range(h, lo, prev):
    return pd.concat([h - lo, (h - prev).abs(), (lo - prev).abs()], axis=1).max(axis=1)


def four_hours(d):
    """شموع 4 ساعات من الساعة: كل 4 ساعات من بداية الجلسة، أي شمعتان في اليوم."""
    day = d.index.normalize()
    slot = d.groupby(day).cumcount().to_numpy() // 4
    out = d.assign(time=d.index, day=day, slot=slot).groupby(["day", "slot"]).agg(
        time=("time", "first"), Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"),
        Close=("Close", "last"), Volume=("Volume", "sum")).reset_index()
    return out.set_index("time")


def features_4h(b):
    """ما تحتاجه قاعدة السكويز وقاعدتا المقارنة على 4 ساعات."""
    h, lo, c, v = (b[k].astype(float) for k in ("High", "Low", "Close", "Volume"))
    f = pd.DataFrame(index=b.index)
    f["atr"] = true_range(h, lo, c.shift()).rolling(20).mean()
    _, f["tight"], f["touch_x"] = macd_signals(h, c, f["atr"])
    # حجم الشمعة يقارن بنفس وقتها من الأيام السابقة، لأن أول الجلسة أعلى حجماً دائماً
    usual = v.groupby(b["slot"]).transform(lambda x: x.shift().rolling(25).mean())
    f["break"] = (c > h.shift().rolling(20).max()) & (v >= VOL_BREAK * usual)
    f["liquid"] = (c * v).rolling(40).sum() / 20 >= MIN_DOLLARS
    f["valid"] = f["atr"].gt(0) & usual.notna() & (np.arange(len(b)) >= 60)
    f["before"] = np.nan  # لا درجة على 4 ساعات
    return f


def features(d, spy_close):
    """جدول يومي بالنقاط والدرجة ومستويات السهم."""
    o, h, lo, c, v = (d[k].astype(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    prev = c.shift()
    atr = true_range(h, lo, prev).rolling(20).mean()
    sma50, vol50 = c.rolling(50).mean(), v.rolling(50).mean()

    width = 4 * c.rolling(20).std() / c.rolling(20).mean()
    rank = width.rolling(126).rank(pct=True)
    l1, l2, l3 = lo.rolling(5).min(), lo.shift(5).rolling(5).min(), lo.shift(10).rolling(5).min()
    top = h.rolling(20).max()

    # ذيل كسر قاع 20 يوماً السابق وأغلق فوقه، ولم يغلق السعر تحته بعدها
    old_low = lo.shift().rolling(20).min()
    swept = (lo < old_low) & (c > old_low)
    level = old_low.where(swept).ffill(limit=9)
    since = c.groupby(swept.cumsum()).cummin()

    up_vol = v.where(c > prev, 0.0).rolling(20).sum()
    down_vol = v.where(c < prev, 0.0).rolling(20).sum()
    spy = spy_close.reindex(d.index, method="ffill")
    spy_sma = spy_close.rolling(50).mean().reindex(d.index, method="ffill")

    f = pd.DataFrame(index=d.index)
    f["انضغاط"] = (rank <= 0.20).astype(int) + (rank <= 0.35).astype(int)
    f["قيعان صاعدة"] = ((l1 > l2) & (l2 > l3)).astype(int)
    f["قرب المقاومة"] = (top - c <= atr).astype(int)
    f["سحب سيولة"] = (level.notna() & (since > level)).astype(int)
    f["جفاف الحجم"] = (v.rolling(5).mean() < 0.8 * vol50).astype(int)
    f["حجم شرائي"] = (up_vol > 1.3 * down_vol).astype(int)
    f["اتجاه صاعد"] = ((c > sma50) & (sma50 > sma50.shift(10))).astype(int)
    f["أقوى من SPY"] = (c / c.shift(63) > spy / spy.shift(63)).astype(int)
    f["السوق صاعد"] = (spy > spy_sma).astype(int)
    f["score"] = f[list(PARTS)].sum(axis=1)
    f["atr"], f["top"] = atr, top
    f["liquid"] = (c * v).rolling(20).mean() >= MIN_DOLLARS
    f["valid"] = rank.notna() & atr.gt(0) & sma50.shift(10).notna() & spy_sma.notna()
    # الاختراق: إغلاق فوق قمة 20 يوماً السابقة بحجم قوي. الدرجة المعتبرة قبل يوم الاختراق.
    f["vol_x"] = v / vol50.shift()
    f["break"] = (c > top.shift()) & (f["vol_x"] >= VOL_BREAK)
    f["before"] = f["score"].where(f["valid"]).shift().rolling(3, min_periods=1).max()
    # إشارات الصغيرة: لحظة التجاوز فقط
    ema = c.ewm(span=EMA, adjust=False).mean()
    f["ma_x"] = (c > ema) & (prev <= ema.shift())
    f["macd_x"], f["tight"], f["touch_x"] = macd_signals(h, c, atr)
    f["early"] = (f["score"] >= READY) & (f["score"].shift() < READY)
    # نتيجة الأيام التالية، للاختبار فقط ولا تدخل في الدرجة
    entry = o.shift(-1)
    f["up"] = h[::-1].rolling(HOLD).max()[::-1].shift(-1) >= entry + MOVE_ATR * atr
    f["down"] = lo[::-1].rolling(HOLD).min()[::-1].shift(-1) <= entry - MOVE_ATR * atr
    f["known"] = c.shift(-HOLD).notna()
    return f


def signals(f, rule):
    ok = f["valid"] & f["liquid"]
    if rule == RULES[0]:
        return (ok & f["break"] & (f["before"] >= READY)).to_numpy()
    if rule in (CROSS_MA, CROSS_MACD):  # الدرجة وصلت 7 خلال آخر 3 أيام قبل التجاوز
        return (ok & f["ma_x" if rule == CROSS_MA else "macd_x"] & (f["before"] >= READY)).to_numpy()
    if rule == TOUCH:
        return (ok & f["touch_x"]).to_numpy()
    if rule == EARLY:
        return (ok & f["early"]).to_numpy()
    if rule == RULES[1]:
        return (ok & f["break"]).to_numpy()
    return (ok & (np.arange(len(f)) % HOLD == 0)).to_numpy()


def simulate(symbol, d, f, rule, cost_pct, keep_open=False):
    """دخول بافتتاح اليوم التالي. إذا لمس الوقف والهدف في يوم واحد يحسب الوقف."""
    o, h, lo, c = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    atr, sig, before = f["atr"].to_numpy(), rule if isinstance(rule, np.ndarray) else signals(f, rule), f["before"].to_numpy()
    out, i, n = [], 0, len(d)
    while i < n - 1:
        e = i + 1
        if not sig[i] or o[e] > c[i] + CHASE_ATR * atr[i]:
            i += 1
            continue
        entry = o[e]
        stop, target = entry - STOP_ATR * atr[i], entry + MOVE_ATR * atr[i]
        if stop <= 0:
            i += 1
            continue
        exit_p = None
        for x in range(e, min(e + HOLD, n)):
            if lo[x] <= stop:
                exit_p, why = min(o[x], stop), "وقف"
            elif h[x] >= target:
                exit_p, why = max(o[x], target), "هدف"
            elif x == e + HOLD - 1:
                exit_p, why = c[x], "انتهاء المدة"
            if exit_p is not None:
                break
        if exit_p is None:  # الصفقة لم تنته بعد: لا تدخل الاختبار، وتظهر في السجل بآخر سعر
            if not keep_open:
                break
            exit_p, why = c[-1], "مفتوحة"
        cost = (entry + exit_p) * cost_pct / 100
        out.append({"symbol": symbol, "signal": d.index[i], "entry_date": d.index[e], "exit_date": d.index[x],
                    "entry": entry, "stop": stop, "target": target, "days": x - e + 1, "exit": exit_p, "why": why, "score": before[i],
                    "rank": before[i], "r": (exit_p - entry - cost) / (entry - stop)})
        if why == "مفتوحة":
            break
        i = x
    return out


def paper(bars, feats, rule=RULES[0], cost_pct=COST[LARGE]):
    """السجل الورقي وإشارات آخر جلسة. يحسب من الأسعار فلا يضيع."""
    last = max(d.index[-1] for d in bars.values())
    trades, new = [], []
    for s, f in feats.items():
        found = simulate(s, bars[s], f, rule, cost_pct, keep_open=True)
        trades += [t for t in found if t["entry_date"] >= pd.Timestamp(RECORD_START)]
        busy = any(t["why"] == "مفتوحة" for t in found)
        if f.index[-1] == last and signals(f, rule)[-1] and not busy:
            price, atr = float(bars[s]["Close"].iat[-1]), float(f["atr"].iat[-1])
            new.append({"symbol": s, "date": last, "price": price, "score": int(f["before"].iat[-1]),
                        "stop": price - STOP_ATR * atr, "target": price + MOVE_ATR * atr,
                        "limit": price + CHASE_ATR * atr})
    return last, sorted(trades, key=lambda t: t["entry_date"], reverse=True), new


def large_symbols():
    return [s for s in sw.symbol_list() if s not in ("SPY", "QQQ")]


def paper_now():
    """للتنبيهات: تحميل الكبيرة وحساب السجل."""
    bars = load(tuple(large_symbols()) + ("SPY",))
    spy = bars.pop("SPY", None)
    if spy is None or not bars:
        raise SystemExit("الانفجار: تعذر تحميل البيانات")
    return paper(bars, {s: features(d, spy["Close"]) for s, d in bars.items()})


# ---------- الاختبار ----------
def score_table(feats):
    """هل الدرجة الأعلى يتبعها انفجار أكثر؟"""
    every = pd.concat([f[f["valid"] & f["liquid"] & f["known"]] for f in feats.values()])
    if every.empty:
        return pd.DataFrame(), pd.DataFrame()
    base = every["up"].mean()
    rows = []
    for name, low, high in [("0-3", 0, 3), ("4-5", 4, 5), ("6", 6, 6), ("7-10 (استعداد)", 7, 10), ("كل الأيام", 0, 10)]:
        g = every[every["score"].between(low, high)]
        if len(g):
            rows.append({"الدرجة": name, "أيام": len(g), "انفجار صاعد": f"{g['up'].mean() * 100:.1f}%",
                         "انفجار هابط": f"{g['down'].mean() * 100:.1f}%",
                         "مقارنة بالعادي": f"{g['up'].mean() / base:.2f}×" if base else "-"})
    parts = []
    for name in PARTS:
        on, off = every[every[name] > 0], every[every[name] == 0]
        if len(on) and len(off):
            gap = (on["up"].mean() - off["up"].mean()) * 100
            parts.append({"العلامة": name, "أيام ظهورها": len(on), "انفجار معها": f"{on['up'].mean() * 100:.1f}%",
                          "بدونها": f"{off['up'].mean() * 100:.1f}%", "الفرق": f"{gap:+.1f}", "_gap": gap})
    parts = pd.DataFrame(parts)
    if len(parts):
        parts = parts.sort_values("_gap", ascending=False).drop(columns="_gap")
    return pd.DataFrame(rows), parts


def rule_table(bars, feats, cost_pct, risk_pct, candidates):
    days = pd.DatetimeIndex(sorted(set().union(*[set(f.index[f["valid"]]) for f in feats.values()])))
    if len(days) < 2:
        return pd.DataFrame(), {}, pd.DataFrame()
    closes = pd.DataFrame({s: bars[s]["Close"] for s in feats}).reindex(days).ffill()
    middle, rows, means, checks, kept = days[len(days) // 2], [], {}, {}, []
    for rule in [*candidates, *BASE]:
        trades = [t for s, f in feats.items() for t in simulate(s, bars[s], f, rule, cost_pct)]
        if not trades:
            continue
        t = pd.DataFrame(trades).sort_values("signal").reset_index(drop=True)
        first, second = t.r[t.signal < middle].mean(), t.r[t.signal >= middle].mean()
        curve, _ = sw.portfolio(trades, closes, days, risk_pct, cost_pct)
        yearly, dd = sw.curve_stats(curve)
        gains, losses = t.r[t.r > 0].sum(), -t.r[t.r < 0].sum()
        means[rule] = t.r.mean()
        rows.append({"القاعدة": rule, "الصفقات": len(t), "نسبة النجاح": f"{(t.r > 0).mean() * 100:.0f}%",
                     "متوسط R": f"{t.r.mean():+.2f}",
                     "النصف الأول": f"{first:+.2f}", "النصف الثاني": f"{second:+.2f}",
                     "بدون أفضل 5": f"{t.r.sort_values().iloc[:-5].mean():+.2f}" if len(t) > 5 else "-",
                     "معامل الربح": f"{gains / losses:.2f}" if losses else "-",
                     "العائد سنوياً": f"{yearly:+.1f}%", "أقصى تراجع": f"{dd:.1f}%"})
        if rule in candidates:
            kept.append(t.assign(rule=rule))
            checks[rule] = [("50 صفقة على الأقل", len(t) >= 50), ("متوسط R بعد التكلفة +0.15", t.r.mean() >= 0.15),
                            ("النصفان موجبان", bool(first > 0 and second > 0)), ("تراجع المحفظة 10% أو أقل", dd <= 10)]
    others = [means[b] for b in BASE if b in means]
    for rule in checks:
        checks[rule].append(("أفضل من الاختراق العادي ومن العشوائي", bool(others) and means[rule] > max(others)))
    return pd.DataFrame(rows), checks, pd.concat(kept) if kept else pd.DataFrame()


# ---------- الشاشة ----------
def parse(text):
    return [s.strip().upper() for s in text.replace("،", ",").replace("\n", ",").split(",") if s.strip()]


@st.cache_data(ttl=1800, show_spinner=False)
def load_4h(symbols: tuple) -> dict:
    now = pd.Timestamp.now(tz="America/New_York")
    out = {}
    for s, d in sw._download(symbols, "1h", "730d").items():
        tz = "America/New_York"
        d.index = (d.index.tz_localize(tz) if d.index.tz is None else d.index.tz_convert(tz)).tz_localize(None)
        if now.hour < 16:  # الجلسات المكتملة فقط
            d = d[d.index.normalize() < now.tz_localize(None).normalize()]
        if len(d) >= 700:
            out[s] = four_hours(d)
    return out


@st.cache_data(ttl=1800, show_spinner=False)
def load(symbols: tuple) -> dict:
    now = pd.Timestamp.now(tz="America/New_York")
    out = {}
    for s, d in sw._download(symbols, "1d", "5y").items():
        if d.index.tz is not None:
            d.index = d.index.tz_localize(None)
        if len(d) and d.index[-1].date() == now.date() and now.hour < 16:
            d = d.iloc[:-1]  # الشموع المغلقة فقط
        if len(d) >= 200:
            out[s] = d
    return out


def state(row):
    if row["break"] and row["before"] >= READY:
        return "🚀 اختراق"
    return "🟡 استعداد" if row["score"] >= READY else "⚪ مراقبة"


def live_rows(bars, feats, groups):
    last = max(d.index[-1] for d in bars.values())
    rows = []
    for s, f in feats.items():
        row = f.iloc[-1]
        if f.index[-1] != last or not row["valid"]:
            continue
        price = float(bars[s]["Close"].iat[-1])
        rows.append({"symbol": s, "group": groups[s], "score": int(row["score"]), "state": state(row),
                     "price": price, "top": float(row["top"]), "atr": float(row["atr"]), "vol_x": float(row["vol_x"]),
                     "liquid": bool(row["liquid"]), "tight": bool(row["tight"]), "touch_x": bool(row["touch_x"]),
                     "yes": [k for k in PARTS if row[k] > 0], "no": [k for k in PARTS if row[k] == 0]})
    order = {"🚀 اختراق": 0, "🟡 استعداد": 1, "⚪ مراقبة": 2}
    return last, sorted(rows, key=lambda r: (order[r["state"]], -r["score"], r["symbol"]))


def card(r):
    with st.container(border=True):
        st.markdown(f"### {r['symbol']} {r['state']} — {r['score']}/10")
        st.markdown(f"السعر **{r['price']:.2f}** | المقاومة **{r['top']:.2f}** | الحجم {r['vol_x']:.1f}× المتوسط")
        st.markdown(f"مسافة الوقف في الاختبار: {STOP_ATR * r['atr']:.2f} ({STOP_ATR * r['atr'] / r['price'] * 100:.1f}%)")
        st.markdown("✅ " + ("، ".join(r["yes"]) or "لا شيء"))
        st.markdown("▫️ ناقص: " + ("، ".join(r["no"]) or "لا شيء"))
        if r["touch_x"]:
            st.markdown("🧲 سكويز ثم انفراج واختراق (تحت الاختبار)")
        elif r["tight"]:
            st.markdown("🧲 سكويز الآن، انتظر الانفراج والاختراق (تحت الاختبار)")
        if r["group"] != LARGE:
            st.markdown("🧪 للمراقبة فقط، قاعدة الصغيرة لم تنجح بعد")
        elif r["state"] == "🟡 استعداد":
            st.markdown("⏳ انتظر الاختراق. الاستعداد وحده لم يفد في الكبيرة")
        if not r["liquid"]:
            st.markdown("⚠️ سيولة ضعيفة، والاختبار يستبعده")
        st.markdown(m.earnings_note(r["symbol"])[1])
        st.link_button("فتح في TradingView",
                       f"https://www.tradingview.com/chart/?symbol={app.TV_CODES.get(r['symbol'], r['symbol'])}&interval=D",
                       use_container_width=True)


def show_paper(title, bars, feats, rule, cost_pct, note):
    st.subheader(title)
    last, trades, new = paper(bars, feats, rule, cost_pct)
    st.caption(f"قاعدة «{rule}» بلا أي تعديل، من {RECORD_START}. {note}")
    for s in new:
        st.markdown(f"🚀 **{s['symbol']}** دخول ورقي بالافتتاح القادم | الإغلاق {s['price']:.2f} | "
                    f"الوقف ≈ {s['stop']:.2f} | الهدف ≈ {s['target']:.2f} | تلغى إذا افتتح فوق {s['limit']:.2f}")
    closed = [t for t in trades if t["why"] != "مفتوحة"]
    a, b, c = st.columns(3)
    a.metric("مفتوحة / مغلقة", f"{len(trades) - len(closed)} / {len(closed)}")
    b.metric("نسبة النجاح", f"{np.mean([t['r'] > 0 for t in closed]) * 100:.0f}%" if closed else "-")
    c.metric("متوسط R", f"{np.mean([t['r'] for t in closed]):+.2f}" if closed else "-")
    if trades:
        st.dataframe(pd.DataFrame([{
            "الرمز": t["symbol"], "الحالة": t["why"], "R": f"{t['r']:+.2f}", "الدخول": f"{t['entry']:.2f}",
            "الوقف": f"{t['stop']:.2f}", "الهدف": f"{t['target']:.2f}", "الآن / الخروج": f"{t['exit']:.2f}",
            "جلسة": f"{t['days']}/{HOLD}", "تاريخ الدخول": f"{t['entry_date']:%Y-%m-%d}"} for t in trades]),
            use_container_width=True, hide_index=True)
    elif not new:
        st.write("لا توجد صفقات بعد.")


def show(risk_pct):
    st.caption("تجربة لم تثبت بعد، فلا تدخل بها بمال قبل نجاح الاختبار. الدرجة تقيس الاستعداد ولا تضمن الاتجاه.")
    st.session_state.setdefault("boom-mine", st.query_params.get("my", ""))
    mine_text = st.text_input("⭐ أسهم أتوقع انفجارها (بينها فاصلة)", key="boom-mine", placeholder="SOUN, ACHR")
    mine = parse(mine_text)
    if ",".join(mine) != st.query_params.get("my", ""):
        st.query_params["my"] = ",".join(mine)
    if mine:
        st.caption("قائمتك محفوظة في رابط الصفحة. احفظ الرابط في المفضلة حتى لا تضيع.")
    with st.expander("تعديل القوائم"):
        large = parse(st.text_area("الكبيرة", ",".join(large_symbols()), height=150))
        small = parse(st.text_area("الصغيرة", SMALL_CAPS, height=150))
    if st.button("💥 احسب الدرجات", type="primary", use_container_width=True):
        st.session_state["boom_on"] = True
    if not st.session_state.get("boom_on"):
        return

    groups = {**{s: LARGE for s in large}, **{s: SMALL for s in small}}
    for s in mine:
        groups.setdefault(s, MINE)
    import refine  # هنا لأن refine يستورد هذا الملف
    for s in refine.read_decisions()["symbol"]:  # لقياس قرارات أسهم خرجت من القوائم
        groups.setdefault(s, MINE)
    groups.pop("SPY", None)
    with st.spinner("جاري التحميل (قد يأخذ دقيقة أو دقيقتين)..."):
        bars = load(tuple(sorted(groups)) + ("SPY",))
    spy = bars.pop("SPY", None)
    if spy is None or not bars:
        st.error("تعذر تحميل البيانات من yfinance، حاول بعد قليل.")
        return
    feats = {s: features(d, spy["Close"]) for s, d in bars.items()}
    missing = [s for s in groups if s not in bars]
    if missing:
        st.caption("رموز بلا بيانات كافية: " + "، ".join(missing))

    last, rows = live_rows(bars, feats, groups)
    st.caption(f"آخر جلسة مغلقة: {last:%Y-%m-%d}")
    if mine:
        st.subheader("⭐ قائمتي")
        for r in [r for r in rows if r["symbol"] in mine]:
            card(r)
    st.subheader("🏆 الأعلى درجة")
    size = st.radio("الحجم:", ["الكل", SMALL, LARGE], horizontal=True, key="boom-size")
    shown = [r for r in rows if size == "الكل" or r["group"] == size]
    best = [r for r in shown if r["state"] != "⚪ مراقبة" and r["symbol"] not in mine]
    if not best:
        st.write("لا يوجد سهم جديد وصل 7 درجات اليوم.")
    for r in best[:8]:
        card(r)
    st.dataframe(pd.DataFrame([{"الرمز": r["symbol"], "الدرجة": r["score"], "الحالة": r["state"], "الحجم": r["group"],
                                "السعر": f"{r['price']:.2f}", "المقاومة": f"{r['top']:.2f}",
                                "الماكدي": "انفراج" if r["touch_x"] else "سكويز" if r["tight"] else "-"} for r in shown]),
                 use_container_width=True, hide_index=True)

    if st.toggle("🧠 التنقية اليدوية (SMC)", key="refine-on"):
        refine.show(bars, feats, rows, groups, mine, last, risk_pct)

    # القوائم الثابتة، حتى لا يغير تعديل القائمة من الشاشة ما في السجل
    for title, names, rule, cost_pct, note in [
            ("📒 السجل الورقي للكبيرة", large_symbols(), RULES[0], COST[LARGE],
             "لا مال حقيقي قبل 30 صفقة مغلقة على الأقل."),
            ("📒 السجل الصامت للصغيرة", parse(SMALL_CAPS), CROSS_MA, COST[SMALL],
             "فشلت في شرط النصفين، فهي للمراقبة فقط وبلا تنبيه. المراجعة بعد 30 صفقة مغلقة.")]:
        have = [s for s in names if s in feats]
        if have:
            show_paper(title, {s: bars[s] for s in have}, {s: feats[s] for s in have}, rule, cost_pct, note)

    st.subheader("🧪 هل تنجح الدرجة؟")
    if st.button("🧪 اختبر الدرجة على 5 سنوات", use_container_width=True):
        with st.spinner("جاري الاختبار..."):
            result = {}
            for g in (SMALL, LARGE):  # قائمتي لا تدخل: اختيرت بتوقعك وتحيز النتيجة
                part = {s: f for s, f in feats.items() if groups[s] == g}
                if part:
                    result[g] = (*score_table(part), *rule_table(bars, part, COST[g], risk_pct, CANDIDATES[g]))
            st.session_state["boom_bt2"] = result
    for g, (scores, parts, rules, checks, trades) in st.session_state.get("boom_bt2", {}).items():
        passed = any(all(ok for _, ok in items) for items in checks.values())
        st.markdown(f"### {'✅' if passed else '❌'} الأسهم ال{g}")
        st.caption(f"الانفجار = حركة {MOVE_ATR:g} أضعاف ATR خلال {HOLD} جلسات. التكلفة {COST[g]}% لكل طرف.")
        st.dataframe(scores, use_container_width=True, hide_index=True)
        st.dataframe(rules, use_container_width=True, hide_index=True)
        for rule, items in checks.items():
            st.markdown(f"**{'✅' if all(ok for _, ok in items) else '❌'} {rule}**")
            failed = [name for name, ok in items if not ok]
            st.write("اجتازت الشروط الخمسة" if not failed else "لم تجتز: " + "، ".join(failed))
        with st.expander(f"أي العلامات مفيد؟ ({g})"):
            st.dataframe(parts, use_container_width=True, hide_index=True)
        if len(trades):
            st.download_button(f"⬇️ صفقات {g}", trades.to_csv(index=False).encode("utf-8-sig"),
                               f"explosion_{'small' if g == SMALL else 'large'}.csv", "text/csv",
                               use_container_width=True, key=f"dl-{g}")
    if "boom_bt2" in st.session_state:
        st.caption("كيف تقرأ جدول الدرجات: ارتفاع الصاعد والهابط معاً يعني حركة قادمة بلا اتجاه. "
                   "الدرجة مفيدة للشراء فقط إذا زاد الصاعد بوضوح أكثر من الهابط.")
        st.caption("القوائم اختيرت اليوم وفيها أسهم مشهورة بانفجاراتها، والأسهم المشطوبة غائبة، "
                   "لذلك النتائج أعلى من الواقع، خصوصاً الصغيرة.")

    st.subheader("🧪 السكويز على 4 ساعات (الصغيرة)")
    if st.button("🧪 اختبر السكويز على 4 ساعات", use_container_width=True):
        with st.spinner("جاري تحميل نحو سنتين من بيانات الساعة..."):
            bars4 = load_4h(tuple(sorted(parse(SMALL_CAPS))))
            feats4 = {s: features_4h(b) for s, b in bars4.items()}
            feats4 = {s: f for s, f in feats4.items() if f["valid"].any()}
            if feats4:
                table, checks, trades = rule_table(bars4, feats4, COST[SMALL], risk_pct, [TOUCH])
                days = [d for b in bars4.values() for d in (b.index[0], b.index[-1])]
                st.session_state["squeeze_4h"] = (table, checks, trades, min(days), max(days), len(feats4))
            else:
                st.error("تعذر تحميل بيانات الساعة من yfinance، حاول بعد قليل.")
    if "squeeze_4h" in st.session_state:
        table, checks, trades, start, end, count = st.session_state["squeeze_4h"]
        st.caption(f"{count} سهماً من {start:%Y-%m-%d} إلى {end:%Y-%m-%d}. نفس الوقف والهدف بـATR، وأقصى مدة {HOLD} "
                   f"شموع (نحو {HOLD // 2} جلسات). التكلفة {COST[SMALL]}% لكل طرف.")
        st.dataframe(table, use_container_width=True, hide_index=True)
        if not checks:
            st.write("لا توجد صفقات سكويز.")
        for rule, items in checks.items():
            failed = [name for name, ok in items if not ok]
            st.markdown(f"**{'❌' if failed else '✅'} {rule}**")
            st.write("لم تجتز: " + "، ".join(failed) if failed else "اجتازت الشروط الخمسة")
        if len(trades):
            st.download_button("⬇️ صفقات 4 ساعات", trades.to_csv(index=False).encode("utf-8-sig"),
                               "squeeze_4h.csv", "text/csv", use_container_width=True, key="dl-4h")
