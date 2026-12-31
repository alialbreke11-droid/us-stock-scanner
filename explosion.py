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
RULES = ["درجة 7+ ثم اختراق", "اختراق بدون شرط الدرجة", "دخول عشوائي"]


# ---------- الحسابات ----------
def features(d, spy_close):
    """جدول يومي بالنقاط والدرجة ومستويات السهم."""
    o, h, lo, c, v = (d[k].astype(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    prev = c.shift()
    atr = pd.concat([h - lo, (h - prev).abs(), (lo - prev).abs()], axis=1).max(axis=1).rolling(20).mean()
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
    if rule == RULES[1]:
        return (ok & f["break"]).to_numpy()
    return (ok & (np.arange(len(f)) % HOLD == 0)).to_numpy()


def simulate(symbol, d, f, rule, cost_pct):
    """دخول بافتتاح اليوم التالي. إذا لمس الوقف والهدف في يوم واحد يحسب الوقف."""
    o, h, lo, c = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    atr, sig, before = f["atr"].to_numpy(), signals(f, rule), f["before"].to_numpy()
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
        if exit_p is None:  # الصفقة لم تنته بعد
            break
        cost = (entry + exit_p) * cost_pct / 100
        out.append({"symbol": symbol, "signal": d.index[i], "entry_date": d.index[e], "exit_date": d.index[x],
                    "entry": entry, "stop": stop, "exit": exit_p, "why": why, "score": before[i],
                    "rank": before[i], "r": (exit_p - entry - cost) / (entry - stop)})
        i = x
    return out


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


def rule_table(bars, feats, cost_pct, risk_pct):
    days = pd.DatetimeIndex(sorted(set().union(*[set(f.index[f["valid"]]) for f in feats.values()])))
    if len(days) < 2:
        return pd.DataFrame(), [], pd.DataFrame()
    closes = pd.DataFrame({s: bars[s]["Close"] for s in feats}).reindex(days).ffill()
    middle, rows, means, checks, kept = days[len(days) // 2], [], {}, [], pd.DataFrame()
    for rule in RULES:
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
                     "بدون أفضل 5": f"{t.r.sort_values().iloc[:-5].mean():+.2f}" if len(t) > 5 else "-",
                     "النصف الأول": f"{first:+.2f}", "النصف الثاني": f"{second:+.2f}",
                     "معامل الربح": f"{gains / losses:.2f}" if losses else "-",
                     "العائد سنوياً": f"{yearly:+.1f}%", "أقصى تراجع": f"{dd:.1f}%"})
        if rule == RULES[0]:
            kept = t
            checks = [("50 صفقة على الأقل", len(t) >= 50), ("متوسط R بعد التكلفة +0.15", t.r.mean() >= 0.15),
                      ("النصفان موجبان", bool(first > 0 and second > 0)), ("تراجع المحفظة 10% أو أقل", dd <= 10)]
    if checks:
        others = [means[r] for r in RULES[1:] if r in means]
        checks.append(("أفضل من الاختراق العادي ومن العشوائي", bool(others) and means[RULES[0]] > max(others)))
    return pd.DataFrame(rows), checks, kept


# ---------- الشاشة ----------
def parse(text):
    return [s.strip().upper() for s in text.replace("،", ",").replace("\n", ",").split(",") if s.strip()]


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
                     "liquid": bool(row["liquid"]),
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
        if not r["liquid"]:
            st.markdown("⚠️ سيولة ضعيفة، والاختبار يستبعده")
        st.markdown(m.earnings_note(r["symbol"])[1])
        st.link_button("فتح في TradingView",
                       f"https://www.tradingview.com/chart/?symbol={app.TV_CODES.get(r['symbol'], r['symbol'])}&interval=D",
                       use_container_width=True)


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
        large = parse(st.text_area("الكبيرة", ",".join(s for s in sw.symbol_list() if s not in ("SPY", "QQQ")), height=150))
        small = parse(st.text_area("الصغيرة", SMALL_CAPS, height=150))
    if st.button("💥 احسب الدرجات", type="primary", use_container_width=True):
        st.session_state["boom_on"] = True
    if not st.session_state.get("boom_on"):
        return

    groups = {**{s: LARGE for s in large}, **{s: SMALL for s in small}}
    for s in mine:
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
                                "السعر": f"{r['price']:.2f}", "المقاومة": f"{r['top']:.2f}"} for r in shown]),
                 use_container_width=True, hide_index=True)

    st.subheader("🧪 هل تنجح الدرجة؟")
    if st.button("🧪 اختبر الدرجة على 5 سنوات", use_container_width=True):
        with st.spinner("جاري الاختبار..."):
            result = {}
            for g in (SMALL, LARGE):  # قائمتي لا تدخل: اختيرت بتوقعك وتحيز النتيجة
                part = {s: f for s, f in feats.items() if groups[s] == g}
                if part:
                    result[g] = (*score_table(part), *rule_table(bars, part, COST[g], risk_pct))
            st.session_state["boom_bt"] = result
    for g, (scores, parts, rules, checks, trades) in st.session_state.get("boom_bt", {}).items():
        passed = bool(checks) and all(ok for _, ok in checks)
        st.markdown(f"### {'✅' if passed else '❌'} الأسهم ال{g}")
        st.caption(f"الانفجار = حركة {MOVE_ATR:g} أضعاف ATR خلال {HOLD} جلسات. التكلفة {COST[g]}% لكل طرف.")
        st.dataframe(scores, use_container_width=True, hide_index=True)
        st.dataframe(rules, use_container_width=True, hide_index=True)
        for name, ok in checks:
            st.write(f"{'✅' if ok else '❌'} {name}")
        with st.expander(f"أي العلامات مفيد؟ ({g})"):
            st.dataframe(parts, use_container_width=True, hide_index=True)
        if len(trades):
            st.download_button(f"⬇️ صفقات {g}", trades.to_csv(index=False).encode("utf-8-sig"),
                               f"explosion_{'small' if g == SMALL else 'large'}.csv", "text/csv",
                               use_container_width=True, key=f"dl-{g}")
    if "boom_bt" in st.session_state:
        st.caption("كيف تقرأ جدول الدرجات: ارتفاع الصاعد والهابط معاً يعني حركة قادمة بلا اتجاه. "
                   "الدرجة مفيدة للشراء فقط إذا زاد الصاعد بوضوح أكثر من الهابط.")
        st.caption("القوائم اختيرت اليوم وفيها أسهم مشهورة بانفجاراتها، والأسهم المشطوبة غائبة، "
                   "لذلك النتائج أعلى من الواقع، خصوصاً الصغيرة.")
