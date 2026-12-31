"""
التنقية اليدوية (SMC): الشاشة ترشح، وأنت تقرر. ثم تقاس قراراتك من الأسعار.
الـOB: الشمعة صاحبة أدنى قاع قبل الصعود الذي غيّر الهيكل (CHoCH)، من الذيل إلى الذيل.
الأزواج: OB يومي ← دخول ساعة، OB 4 ساعات ← دخول 15 دقيقة، OB ساعة ← دخول 5 دقائق.
"""
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import app
import explosion as x
import momentum as m
import smc_chart
import swing_test as sw

REPO = "alialbreke11-droid/us-stock-scanner"
FOLDER = Path(__file__).with_name("decisions")
COLUMNS = ["symbol", "date", "decision", "reason", "frame", "score", "price",
           "time", "entry", "stop", "target", "move", "style"]  # الأعمدة الأخيرة لقرار الدخول فقط
# رفع الوقف: (يتفعل بعد ربح كم R، مكان الوقف الجديد فوق الدخول بكم R)
MOVES = {"لا أرفعه": None, "للدخول عند ربح 1R": (1.0, 0.0), "فوق الدخول قليلاً عند ربح 1R": (1.0, 0.1),
         "للدخول عند ربح 1.5R": (1.5, 0.0), "فوق الدخول قليلاً عند ربح 1.5R": (1.5, 0.1)}
FILL_DAYS = 14    # يلغى أمر الدخول إذا لم يتنفذ خلال أسبوعين
# الفريم: (فريم الدخول، رمز TradingView للمنطقة، رمزه للدخول)
FRAMES = {"يومي": ("ساعة", "D", "60"), "4 ساعات": ("15 دقيقة", "240", "15"), "ساعة": ("5 دقائق", "60", "5")}
CHARTS = {"يومي": "D", "4 ساعات": "240", "ساعة": "60", "15 دقيقة": "15", "5 دقائق": "5"}
OURS, TRADING = "المنطقة جاهزة", "TradingView للرسم"
PIVOT = 2         # القمة أو القاع: أعلى أو أدنى من شمعتين قبلها وبعدها
LIFE = 150        # عمر المنطقة بالشموع
NEAR = 1.0        # قريب: أقل من 1 ATR فوق المنطقة
LIMIT = 12
INSIDE, CLOSED = "داخل المنطقة قبل الإغلاق (الوقف تحت الـOB)", "بعد إغلاق الشمعة العاكسة (الوقف تحتها)"
RECENT = 3        # الشمعة العاكسة ضمن آخر 3 شموع مغلقة على فريم الدخول
ENTER, WAIT, REJECT = "✅ دخول", "⏳ انتظار", "❌ رفض"
REASONS = ["المنطقة قوية", "الاتجاه مناسب", "تأكيد على فريم الدخول", "لا توجد منطقة واضحة", "السعر بعيد عن المنطقة",
           "الاتجاه ضعيف", "لا يوجد تأكيد بعد", "أرباح أو خبر قريب", "العائد أقل من المخاطرة"]


# ---------- المناطق ----------
def order_blocks(d):
    """(المناطق، ATR، الاتجاه). CHoCH: كسر قمة بعد هيكل هابط. BOS: كسر قمة داخل هيكل صاعد.
    الكسر يحسب ولو بالذيل. ترجع المناطق التي لم يغلق السعر تحتها فقط."""
    h, lo, c = (d[k].to_numpy(float) for k in ("High", "Low", "Close"))
    atr = x.true_range(d["High"], d["Low"], d["Close"].shift()).rolling(20).mean().to_numpy()
    size, n = 2 * PIVOT + 1, len(d)
    is_top = (d["High"] == d["High"].rolling(size, center=True).max()).to_numpy()
    is_low = (d["Low"] == d["Low"].rolling(size, center=True).min()).to_numpy()
    zones, top, bottom, trend = {}, None, None, 0
    for i in range(n):
        j = i - PIVOT - 1  # القمة أو القاع يعرف بعد إغلاق شمعتين
        if j >= 0:
            top, bottom = (j if is_top[j] else top), (j if is_low[j] else bottom)
        if bottom is not None and lo[i] < lo[bottom]:
            trend, bottom = -1, None
        if top is not None and h[i] > h[top]:
            k = top + int(np.argmin(lo[top:i + 1]))
            if trend and top < k < i and i >= n - LIFE and not (c[k + 1:] < lo[k]).any():
                gap = next(((h[g - 1], lo[g + 1]) for g in range(k + 1, min(i + 1, n - 1)) if lo[g + 1] > h[g - 1]), None)
                inside = lo[i + 1:] <= h[k]
                touches = int((inside & ~np.r_[False, inside[:-1]]).sum()) if len(inside) else 0
                zones[k] = {"low": lo[k], "high": h[k], "level": h[top], "gap": gap, "touches": touches,
                            "kind": "CHoCH" if trend == -1 else "BOS",
                            "date": d.index[k]}
            trend, top = 1, None
    return list(zones.values()), float(atr[-1]), trend


def reversal(d, z):
    """آخر شمعة عاكسة مغلقة لمست المنطقة: ذيل سفلي نصف الشمعة وإغلاق في ثلثها الأعلى، أو ابتلاع صاعد."""
    if d is None or len(d) < RECENT + 1:
        return None
    for i in range(len(d) - 1, len(d) - 1 - RECENT, -1):
        o, h, lo, c = (float(d[k].iat[i]) for k in ("Open", "High", "Low", "Close"))
        if not (lo <= z["high"] and c > z["low"] and h > lo):
            continue
        hammer = min(o, c) - lo >= 0.5 * (h - lo) and c >= h - (h - lo) / 3
        engulf = c > o and c > float(d["High"].iat[i - 1])
        if hammer or engulf:
            return {"low": lo, "close": c, "time": d.index[i], "name": "ذيل سفلي" if hammer else "ابتلاع صاعد"}
    return None


def nearest(d, price, bos=False):
    """أقرب منطقة تحت السعر أو حوله، مع حالتها. مناطق BOS تضاف للأسهم الصاعدة في تصحيح فقط."""
    if d is None or len(d) < 30:
        return None
    zones, atr, _ = order_blocks(d)
    zones = [z for z in zones if price >= z["low"] and (bos or z["kind"] == "CHoCH")]
    if not zones or not atr > 0:
        return None
    z = max(zones, key=lambda z: z["high"])
    away = max(price - z["high"], 0) / atr
    state = "🎯 داخل المنطقة" if away == 0 else "🟢 قريب" if away <= NEAR else "⚪ بعيد"
    return {**z, "away": away, "state": state, "atr": atr}


def next_high(d, above):
    """أقرب قمة سابقة فوق السعر (أعلى من 3 شموع قبلها وبعدها)."""
    if d is None or len(d) < 10:
        return None
    h = d["High"].astype(float)
    peaks = h[(h == h.rolling(7, center=True).max()) & (h > above)]
    return float(peaks.min()) if len(peaks) else None


def closed_hours(d, now):
    """شموع الساعة و4 ساعات المغلقة فقط. now بتوقيت نيويورك بلا منطقة زمنية."""
    end = d.index + pd.Timedelta(hours=1)
    close = d.index.normalize() + pd.Timedelta(hours=16)
    hour = d[end.where(end < close, close) <= now]
    four = x.four_hours(hour)
    if len(four) and four["day"].iat[-1] == now.normalize() and now.hour < 16:
        done = int((hour.index.normalize() == now.normalize()).sum())
        if done % 4:  # آخر شمعة 4 ساعات لم تكتمل
            four = four.iloc[:-1]
    return hour, four


@st.cache_data(ttl=300, show_spinner=False)
def load_hours(symbols: tuple, period: str = "120d") -> dict:
    tz = "America/New_York"
    now = pd.Timestamp.now(tz=tz).tz_localize(None)
    out = {}
    for s, d in sw._download(symbols, "1h", period).items():
        d.index = (d.index.tz_localize(tz) if d.index.tz is None else d.index.tz_convert(tz)).tz_localize(None)
        out[s] = closed_hours(d, now)
    return out


@st.cache_data(ttl=300, show_spinner=False)
def load_small(symbols: tuple, minutes: int) -> dict:
    """الشموع المغلقة على فريم 15 أو 5 دقائق (الجلسة الرسمية فقط)."""
    tz = "America/New_York"
    now = pd.Timestamp.now(tz=tz).tz_localize(None)
    out = {}
    for s, d in sw._download(symbols, f"{minutes}m", "1mo" if minutes == 15 else "5d").items():
        d.index = (d.index.tz_localize(tz) if d.index.tz is None else d.index.tz_convert(tz)).tz_localize(None)
        out[s] = d[d.index + pd.Timedelta(minutes=minutes) <= now]
    return out


# ---------- القرارات ----------
def read_decisions():
    found = []
    for path in sorted(FOLDER.glob("*.csv")):
        try:
            found.append(pd.read_csv(path, dtype=str).reindex(columns=COLUMNS))
        except Exception:  # ملف تالف لا يوقف الشاشة
            st.caption(f"⚠️ تعذرت قراءة {path.name}")
    if not found:
        return pd.DataFrame(columns=COLUMNS)
    found = [t.dropna(subset=["symbol", "date", "decision"]) for t in found]
    # أول قرار لكل سهم في اليوم هو المعتمد، حتى لا يتغير بعد معرفة النتيجة
    return pd.concat(found).drop_duplicates(["symbol", "date"], keep="first").reset_index(drop=True)


def github_link(rows):
    """يفتح GitHub بملف جاهز، ويبقى الضغط على Commit."""
    text = pd.DataFrame(rows, columns=COLUMNS).to_csv(index=False)
    name = f"decisions/{pd.Timestamp.now(tz='Asia/Riyadh'):%Y-%m-%d-%H%M%S}.csv"
    return f"https://github.com/{REPO}/new/main?" + urllib.parse.urlencode({"filename": name, "value": text})


def measure(decisions, bars, feats, groups):
    """نتيجة موحدة لكل قرار: دخول بافتتاح اليوم التالي، وقف 1.5 ATR، هدف 3 ATR، 10 جلسات."""
    out = []
    for r in decisions.itertuples():
        d, f = bars.get(r.symbol), feats.get(r.symbol)
        day = pd.Timestamp(r.date)
        if d is None or day not in d.index or not f["atr"].at[day] > 0:
            continue
        cost = x.COST[x.LARGE] if groups.get(r.symbol) == x.LARGE else x.COST[x.SMALL]
        trade = x.simulate(r.symbol, d, f, np.asarray(d.index == day), cost, keep_open=True)
        if trade:
            out.append({"symbol": r.symbol, "date": r.date, "decision": r.decision, "reason": r.reason,
                        "r": trade[0]["r"], "why": trade[0]["why"]})
    return pd.DataFrame(out, columns=["symbol", "date", "decision", "reason", "r", "why"])


def follow_plan(d, plan, cost_pct, move=True):
    """تنفيذ خطتك على شموع الساعة. إذا احتملت الشمعة وقفاً وهدفاً يحسب الوقف.
    الوقف المرفوع يعمل من الشمعة التالية لبلوغ الربح."""
    entry, stop, target, price = (float(plan[k]) for k in ("entry", "stop", "target", "price"))
    risk, start = entry - stop, pd.Timestamp(plan["time"])
    rule = MOVES.get(plan["move"]) if move else None
    after = d[d.index >= start]
    o, h, lo, c = (after[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    fill, moved = None, False
    for i, when in enumerate(after.index):
        fresh = fill is None
        if fresh:
            if when > start + pd.Timedelta(days=FILL_DAYS):
                return {"why": "لم تتنفذ", "r": np.nan}
            if entry <= price and lo[i] <= entry:
                fill = min(o[i], entry)      # أمر محدد تحت السعر
            elif entry > price and h[i] >= entry:
                fill = max(o[i], entry)      # دخول باختراق فوق السعر
            else:
                continue
        out = None
        if lo[i] <= stop:
            out, why = (stop if fresh else min(o[i], stop)), ("وقف مرفوع" if moved else "وقف")
        elif h[i] >= target and not fresh:   # ترتيب الحركة داخل شمعة الدخول مجهول
            out, why = max(o[i], target), "هدف"
        if out is not None:
            return {"why": why, "r": (out - fill - (fill + out) * cost_pct / 100) / risk}
        if rule and not moved and not fresh and h[i] >= entry + rule[0] * risk:
            stop, moved = entry + rule[1] * risk, True
    if fill is None:
        return {"why": "تنتظر التنفيذ", "r": np.nan}
    return {"why": "مفتوحة", "r": (c[-1] - fill - (fill + c[-1]) * cost_pct / 100) / risk}


def show_plans(decisions, groups):
    plans = decisions[(decisions["decision"] == ENTER) & decisions["entry"].notna()]
    st.markdown("#### 🎯 نتيجة تنفيذك (دخولك ووقفك وهدفك)")
    if plans.empty:
        st.write("لا توجد خطط دخول محفوظة بعد.")
        return
    hours = load_hours(tuple(sorted(set(plans["symbol"]))), "730d")
    rows = []
    for plan in plans.to_dict("records"):
        if plan["symbol"] not in hours:
            continue
        d = hours[plan["symbol"]][0]
        cost = x.COST[x.LARGE] if groups.get(plan["symbol"]) == x.LARGE else x.COST[x.SMALL]
        mine, still = follow_plan(d, plan, cost), follow_plan(d, plan, cost, move=False)
        rows.append({**plan, "why": mine["why"], "r": mine["r"], "still_why": still["why"], "still": still["r"]})
    if not rows:
        st.write("تعذر تحميل أسعار الخطط، حاول بعد قليل.")
        return
    t = pd.DataFrame(rows)
    live = ["مفتوحة", "تنتظر التنفيذ", "لم تتنفذ"]
    closed = t[~t["why"].isin(live)]
    a, b, c = st.columns(3)
    a.metric("مفتوحة / مغلقة", f"{(t['why'] == 'مفتوحة').sum()} / {len(closed)}")
    b.metric("نسبة النجاح", f"{(closed['r'] > 0).mean() * 100:.0f}%" if len(closed) else "-")
    c.metric("متوسط R", f"{closed['r'].mean():+.2f}" if len(closed) else "-")
    for style, name in ((INSIDE, "داخل المنطقة قبل الإغلاق"), (CLOSED, "بعد الشمعة العاكسة")):
        g = closed[closed["style"] == style]
        if len(g):
            st.markdown(f"• {name}: {len(g)} صفقة، نجاح {(g['r'] > 0).mean() * 100:.0f}%، متوسط **{g['r'].mean():+.2f}R**")
    both = closed[(closed["move"] != "لا أرفعه") & ~closed["still_why"].isin(live)]
    if len(both):
        st.markdown(f"🔼 رفع الوقف في {len(both)} صفقة: معه **{both['r'].mean():+.2f}R**، وبدونه كانت **{both['still'].mean():+.2f}R**")
    st.dataframe(pd.DataFrame([{
        "الرمز": q["symbol"], "الحالة": q["why"], "R": "-" if pd.isna(q["r"]) else f"{q['r']:+.2f}",
        "بدون رفع": "-" if pd.isna(q["still"]) else f"{q['still']:+.2f}", "الدخول": q["entry"], "الوقف": q["stop"],
        "الهدف": q["target"], "رفع الوقف": q["move"], "التاريخ": q["date"]} for q in rows]),
        use_container_width=True, hide_index=True)
    st.caption("التنفيذ محسوب على شموع الساعة، فالوقف الضيق جداً نتيجته تقريبية. ولا حكم قبل 30 صفقة مغلقة.")


def tail(d):
    """مسافة صغيرة تحت الذيل: عُشر ATR."""
    atr = x.true_range(d["High"], d["Low"], d["Close"].shift()).rolling(20).mean().iat[-1]
    return (0.1 * float(atr), float(atr)) if atr > 0 else (0.0, np.nan)


def plan_form(s, key, frame, z, small, d, price, atr, capital, risk_pct):
    """خانات الدخول والوقف والهدف. ترجع القيم، أو None إذا كانت غير منطقية."""
    style = st.radio("طريقة الدخول", [INSIDE, CLOSED], key=f"style-{key}-{frame}")
    entry_frame = FRAMES[frame][0]
    has_small = small is not None and len(small) >= 21
    note, tag = "لا توجد منطقة على هذا الفريم، فالأرقام المقترحة من ATR.", ""
    first, low = price, price - x.STOP_ATR * atr
    if z:
        atr = z["atr"]
        first, low = min(price, z["high"]), z["low"] - 0.02 * atr
        note = "الدخول المقترح: السعر الحالي إن كان داخل المنطقة، وإلا أعلاها. والوقف تحت ذيل الـOB."
        if style == CLOSED:
            candle = reversal(small, z) if has_small else None
            if candle:
                gap, atr = tail(small)
                first, low, tag = candle["close"], candle["low"] - gap, f"{candle['time']:%m%d%H%M}"
                note = (f"✅ شمعة عاكسة ({candle['name']}) على {entry_frame} أغلقت عند {candle['close']:.2f}، "
                        f"بدأت {candle['time']:%m-%d %H:%M} بتوقيت نيويورك.")
            else:
                note = (f"⏳ لا توجد شمعة عاكسة مغلقة على {entry_frame} ضمن آخر {RECENT} شموع. انتظرها، أو أدخل أرقامك من "
                        "شارتك إن رأيتها في التداول الممتد (الشاشة تقرأ الجلسة الرسمية فقط).")
    st.markdown(note)
    above = max(first + (first - low), price)
    goal = (next_high(small, above) if has_small else None) or next_high(d, above) or first + 2 * (first - low)
    digits = 4 if price < 1 else 2
    unit = 10.0 ** -digits
    box = lambda name, value, k: st.number_input(name, min_value=0.0, value=max(round(value, digits), 0.0), step=unit,
                                                 format=f"%.{digits}f", key=f"{k}-{key}-{frame}-{style == CLOSED}-{tag}")
    st.caption("الأرقام اقتراح، عدّلها كما تريد. الهدف أقرب قمة سابقة تعطي 1R أو أكثر.")
    entry, stop, target = box("الدخول", first, "in"), box("الوقف", low, "sl"), box("الهدف", goal, "tp")
    move = st.selectbox("رفع الوقف", list(MOVES), key=f"move-{key}")
    if not 0 < stop < entry < target:
        st.error("يجب أن يكون الوقف تحت الدخول، والهدف فوقه. لن يُحفظ القرار حتى تصححها.")
        return None
    risk, gain = entry - stop, target - entry
    ratio = gain / risk
    st.markdown(f"العائد مقابل المخاطرة **{ratio:.1f}** ← تحتاج نجاحاً أعلى من **{100 / (1 + ratio):.0f}%** لتتعادل، قبل التكلفة")
    shares = int(min(capital * risk_pct / 100 / risk, capital * sw.MAX_POSITION / entry))
    st.markdown(f"الكمية **{shares}** سهم (≈ {shares * entry:,.0f}$)، والخسارة عند الوقف ≈ {shares * risk:,.0f}$"
                if shares else "⚠️ رأس المال لا يكفي لسهم واحد ضمن حدود المخاطرة.")
    if risk < 0.5 * atr:
        st.markdown(f"⚠️ وقف ضيق: {risk / atr:.1f} ATR، وقد تضربه حركة عادية")
    rule = MOVES[move]
    if rule and ratio <= rule[0]:
        st.markdown("ℹ️ الهدف أقرب من نقطة رفع الوقف، فلن يُرفع الوقف قبل الهدف")
    return [entry, stop, target, move, style]


def show_results(decisions, bars, feats, groups):
    st.markdown("#### 📏 هل تنقيتك تضيف فائدة؟")
    if decisions.empty:
        st.write("لا توجد قرارات محفوظة بعد.")
        return
    t = measure(decisions, bars, feats, groups)
    closed = t[t["why"] != "مفتوحة"]
    rows = []
    for name in (ENTER, WAIT, REJECT):
        g = closed[closed["decision"] == name]
        rows.append({"القرار": name, "العدد": int((decisions["decision"] == name).sum()), "مغلقة": len(g),
                     "نسبة النجاح": f"{(g['r'] > 0).mean() * 100:.0f}%" if len(g) else "-",
                     "متوسط R": f"{g['r'].mean():+.2f}" if len(g) else "-"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("القياس موحد للجميع (افتتاح اليوم التالي، نفس الوقف والهدف). فهو يقيس اختيارك للسهم، لا سعر دخولك من الـOB. "
               f"القرارات المغلقة: {len(closed)}، ولا حكم قبل 30.")
    with st.expander("كل القرارات"):
        st.dataframe(decisions.merge(t[["symbol", "date", "r", "why"]], how="left", on=["symbol", "date"]),
                     use_container_width=True, hide_index=True)
        st.download_button("⬇️ نسخة احتياطية", decisions.to_csv(index=False).encode("utf-8-sig"),
                           "decisions.csv", "text/csv", use_container_width=True)


# ---------- الشاشة ----------
def pullback(d, f):
    """سهم صاعد دخل تصحيحاً نحو OB يومي؟ يرجع التفاصيل أو None. كل الشروط من شموع يومية مغلقة."""
    if len(d) < 220:
        return None
    c, h, lo, v = (d[k].astype(float) for k in ("Close", "High", "Low", "Volume"))
    price, atr = float(c.iat[-1]), float(f["atr"].iat[-1])
    sma50, sma200 = c.iloc[-50:].mean(), c.iloc[-200:].mean()
    if not (atr > 0 and f["liquid"].iat[-1] and price > sma200 and sma50 > sma200):
        return None
    peak = len(d) - 30 + int(np.argmax(h.iloc[-30:].to_numpy()))
    days = len(d) - 1 - peak
    leg = float(lo.iloc[max(peak - 60, 0):peak + 1].min())
    drop = float(h.iat[peak]) - price
    if days < 2 or drop < 1.5 * atr or not 0.2 <= drop / (float(h.iat[peak]) - leg) <= 0.8:
        return None
    recent = d.tail(400)
    if order_blocks(recent)[2] != 1:  # الهيكل اليومي انكسر للأسفل
        return None
    z = nearest(recent, price, bos=True)
    if z is None or z["away"] > 3:
        return None
    return {"zone": z, "off": drop / float(h.iat[peak]) * 100, "days": days, "depth": drop / (float(h.iat[peak]) - leg) * 100,
            "strong": bool(f["أقوى من SPY"].iat[-1]), "gain": (price / float(c.iat[-64]) - 1) * 100,
            "calm": bool(v.iloc[peak + 1:].mean() < v.iloc[-50:].mean())}


def pullback_list(bars, feats, rows):
    """مرتبة: الأقوى من السوق أولاً، ثم الأقرب للمنطقة."""
    out = []
    for r in rows:
        found = pullback(bars[r["symbol"]], feats[r["symbol"]])
        if found:
            out.append({**r, "pull": found})
    return sorted(out, key=lambda r: (not r["pull"]["strong"], r["pull"]["zone"]["away"], -r["pull"]["gain"]))


def show_pullbacks(found):
    st.markdown("#### 📉 أسهم صاعدة دخلت تصحيحاً نحو OB يومي")
    if not found:
        st.write("لا يوجد سهم يطابق الشروط اليوم.")
        return
    st.dataframe(pd.DataFrame([{
        "الرمز": r["symbol"], "المنطقة": r["pull"]["zone"]["state"], "OB": f"{r['pull']['zone']['low']:.2f} – {r['pull']['zone']['high']:.2f}",
        "النوع": r["pull"]["zone"]["kind"], "السعر": f"{r['price']:.2f}", "تحت القمة": f"{r['pull']['off']:.1f}%",
        "عمق التصحيح": f"{r['pull']['depth']:.0f}%", "أيام": r["pull"]["days"], "أقوى من السوق": "✅" if r["pull"]["strong"] else "▫️",
        "حجم التصحيح": "هادئ ✅" if r["pull"]["calm"] else "مرتفع ⚠️", "لمسات": r["pull"]["zone"]["touches"],
        "الحجم": r["group"]} for r in found]), use_container_width=True, hide_index=True)
    st.caption("صاعد: فوق متوسط 200، ومتوسط 50 فوق 200، والهيكل اليومي لم ينكسر. التصحيح: 20% إلى 80% من آخر موجة. "
               "قائمة للمراجعة لم تُختبر تاريخياً بعد، وليست إشارة شراء.")


def candidates(rows, mine):
    """قائمتك أولاً، ثم الصغيرة بدرجة 7+ أو اختراق، والكبيرة عند الاختراق فقط."""
    first = [r for r in rows if r["symbol"] in mine]
    rest = [r for r in rows if r["symbol"] not in mine and r["liquid"]
            and (r["state"].startswith("🚀") or (r["group"] == x.SMALL and r["score"] >= x.READY))]
    return first + rest[:max(LIMIT - len(first), 0)]


def zone_line(frame, z):
    entry = FRAMES[frame][0]
    if z is None:
        return f"▫️ **{frame}**: لا توجد منطقة صالحة"
    touched = "لم تُلمس" if not z["touches"] else "لُمست مرة" if z["touches"] == 1 else f"لُمست {z['touches']} مرات"
    away = "" if z["away"] == 0 else f" (يبعد {z['away']:.1f} ATR)"
    gap = f"FVG {z['gap'][0]:.2f} – {z['gap'][1]:.2f}" if z["gap"] else "بدون فجوة"
    return (f"{z['state']}{away} **{frame}** ← دخول {entry}\n\n"
            f"OB **{z['low']:.2f} – {z['high']:.2f}** ({z['date']:%m-%d}، المنتصف {(z['low'] + z['high']) / 2:.2f})\n\n"
            f"{z['kind']} فوق {z['level']:.2f} | {touched} | {gap}")


def show_chart(s, code, frame, z, get_bars, price, plan):
    """شارت المنطقة أو شارت الدخول، بأي فاصل. z منطقة الفريم المختار وترسم على كل الفواصل."""
    if not st.toggle("📈 الشارت", key=f"chart-{s}"):
        return
    kind = st.radio("نوع الشارت", [OURS, TRADING], horizontal=True, key=f"chart-kind-{s}")
    pair = [frame, FRAMES[frame][0]]
    span = st.radio("الفاصل", pair + [k for k in CHARTS if k not in pair], horizontal=True, key=f"chart-span-{s}-{frame}")
    if kind == TRADING:
        smc_chart.show(smc_chart.tradingview_html(code, CHARTS[span]), 620)
        st.caption("أدوات الرسم في الجهة الجانبية. الرسم لا يُحفظ بعد إغلاق الصفحة.")
        return
    d = get_bars(span)
    if d is None or len(d) < 5:
        st.write("لا توجد بيانات كافية لهذا الفاصل، جرب TradingView للرسم.")
        return
    lines = [(price, "السعر", "#64748b")]
    if plan and plan[0]:
        lines += [(plan[0], "الدخول", "#2563eb"), (plan[1], "الوقف", "#ef4444"), (plan[2], "الهدف", "#16a34a")]
    smc_chart.show(smc_chart.zone_html(d, z, lines), 480)
    st.caption(f"الأزرق: OB على فريم {frame}. لتحديد منطقتك اضغط ✏️ ثم المس أعلاها وأسفلها، واكتب الرقمين في خانات الخطة. "
               "الوقت بتوقيت نيويورك، والجلسة الرسمية فقط.")


def show(bars, feats, rows, groups, mine, last, risk_pct):
    st.subheader("🧠 التنقية اليدوية (SMC)")
    st.caption("الشاشة ترشح فقط. المناطق آلية: شمعة القاع قبل تغيير الهيكل (CHoCH)، من الذيل إلى الذيل. "
               "صححها بعينك على الشارت.")
    decisions = read_decisions()
    source = st.radio("المصدر", ["صاعدة في تصحيح", "مرشحو الانفجار"], horizontal=True, key="refine-source")
    if source == "صاعدة في تصحيح":
        found = pullback_list(bars, feats, rows)
        show_pullbacks(found)
        first = [r for r in rows if r["symbol"] in mine]
        chosen = first + [r for r in found if r["symbol"] not in mine][:max(LIMIT - len(first), 0)]
    else:
        chosen = candidates(rows, mine)
    if not chosen:
        st.write("لا يوجد مرشحون اليوم. أضف سهماً في «أسهم أتوقع انفجارها» لتظهر مناطقه.")
        show_results(decisions, bars, feats, groups)
        show_plans(decisions, groups)
        return
    capital = st.number_input("رأس المال ($)", min_value=100.0, value=10_000.0, step=500.0, key="refine-capital")
    st.caption(f"المخاطرة لكل صفقة {risk_pct:g}% (تغيرها من القائمة الجانبية)، وأقصى حجم {sw.MAX_POSITION * 100:.0f}% من رأس المال.")
    with st.spinner("جاري حساب المناطق..."):
        names = tuple(sorted(r["symbol"] for r in chosen))
        hours = load_hours(names)
    done = set(zip(decisions["symbol"], decisions["date"]))
    date, picked = f"{last:%Y-%m-%d}", []
    for r in chosen:
        s = r["symbol"]
        hour, four = hours.get(s, (None, None))
        price = float(hour["Close"].iat[-1]) if hour is not None and len(hour) else r["price"]
        bos = "pull" in r  # في الاتجاه الصاعد تكون أغلب المناطق من نوع BOS
        zones = {"يومي": nearest(bars[s], price, bos), "4 ساعات": nearest(four, price, bos),
                 "ساعة": nearest(hour, price, bos)}
        with st.container(border=True):
            st.markdown(f"### {s} — {r['score']}/10 {r['state']}")
            st.markdown(f"السعر **{price:.2f}** | {r['group']}")
            for frame, z in zones.items():
                st.markdown(zone_line(frame, z))
            st.markdown(m.earnings_note(s)[1])
            frame = st.selectbox("الفريم الذي ستعمل عليه", list(FRAMES), key=f"frame-{s}")
            code = app.TV_CODES.get(s, s)
            link = urllib.parse.quote(code)
            a, b = st.columns(2)
            a.link_button(f"المنطقة: {frame}", f"https://www.tradingview.com/chart/?symbol={link}&interval={FRAMES[frame][1]}",
                          use_container_width=True)
            b.link_button(f"الدخول: {FRAMES[frame][0]}",
                          f"https://www.tradingview.com/chart/?symbol={link}&interval={FRAMES[frame][2]}",
                          use_container_width=True)
            spot = st.container()  # الشارت يظهر هنا، ويرسم بعد معرفة خطتك
            get_bars = lambda span, s=s, hour=hour, four=four: (
                bars[s] if span == "يومي" else four if span == "4 ساعات" else hour if span == "ساعة"
                else load_small(names, 15 if span == "15 دقيقة" else 5).get(s))
            if (s, date) in done:
                with spot:
                    show_chart(s, code, frame, zones[frame], get_bars, price, None)
                st.write("تم حفظ قرارك لهذه الجلسة.")
                continue
            choice = st.radio("قرارك", ["لم أقرر", ENTER, WAIT, REJECT], horizontal=True, key=f"pick-{s}-{date}")
            plan = None
            if choice != "لم أقرر":
                reason = st.selectbox("السبب", REASONS, key=f"why-{s}-{date}")
                plan = [None] * 5
                if choice == ENTER:
                    entry_bars = hour if frame == "يومي" else (
                        load_small(names, 15) if frame == "4 ساعات" else load_small(names, 5)).get(s)
                    source = {"يومي": bars[s], "4 ساعات": four, "ساعة": hour}[frame]
                    plan = plan_form(s, f"{s}-{date}", frame, zones[frame], entry_bars, source, price, r["atr"], capital, risk_pct)
                if plan:
                    now = f"{pd.Timestamp.now(tz='America/New_York'):%Y-%m-%d %H:%M}"
                    picked.append([s, date, choice, reason, frame, r["score"], round(price, 4), now, *plan])
            with spot:
                show_chart(s, code, frame, zones[frame], get_bars, price, plan)
    if picked:
        st.markdown(f"**{len(picked)} قرار لم يُحفظ بعد**")
        st.link_button("💾 احفظ القرارات في GitHub", github_link(picked), type="primary", use_container_width=True)
        st.caption("يفتح GitHub بملف جاهز، فاضغط Commit changes. القرارات تضيع إذا أغلقت الصفحة قبل ذلك. "
                   "المستودع عام، فيمكن لأي شخص رؤية قراراتك.")
    show_results(decisions, bars, feats, groups)
    show_plans(decisions, groups)
