"""
حسابات الانفجار للأسهم (يومي، شراء فقط)، بلا شاشة. تستخدمها smc.py للترشيح و alerts.py للتنبيه الورقي.

كل درجة تحسب من الشموع المغلقة حتى ذلك اليوم فقط.
"""
import numpy as np
import pandas as pd
import streamlit as st

import swing_test as sw   # التحميل وقائمة الأسهم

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
COST = {LARGE: 0.05}  # عمولة + انزلاق لكل طرف %

PARTS = {  # الاسم: أقصى نقاط
    "انضغاط": 2, "قيعان صاعدة": 1, "قرب المقاومة": 1, "سحب سيولة": 1, "جفاف الحجم": 1,
    "حجم شرائي": 1, "اتجاه صاعد": 1, "أقوى من SPY": 1, "السوق صاعد": 1}
RECORD_START = "2026-12-31"  # السجل الورقي للكبيرة: الدخول من هذا التاريخ


# ---------- الحسابات ----------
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
    return f


def signals(f):
    """القاعدة الناجحة للكبيرة: درجة 7+ ثم اختراق. لا تعدل."""
    return (f["valid"] & f["liquid"] & f["break"] & (f["before"] >= READY)).to_numpy()


def simulate(symbol, d, f, cost_pct):
    """دخول بافتتاح اليوم التالي. إذا لمس الوقف والهدف في يوم واحد يحسب الوقف."""
    o, h, lo, c = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    atr, sig, before = f["atr"].to_numpy(), signals(f), f["before"].to_numpy()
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
        if exit_p is None:  # الصفقة لم تنته بعد: تظهر بآخر سعر
            exit_p, why = c[-1], "مفتوحة"
        cost = (entry + exit_p) * cost_pct / 100
        out.append({"symbol": symbol, "signal": d.index[i], "entry_date": d.index[e], "exit_date": d.index[x],
                    "entry": entry, "stop": stop, "target": target, "days": x - e + 1, "exit": exit_p, "why": why, "score": before[i],
                    "rank": before[i], "r": (exit_p - entry - cost) / (entry - stop)})
        if why == "مفتوحة":
            break
        i = x
    return out


def paper(bars, feats):
    """السجل الورقي وإشارات آخر جلسة. يحسب من الأسعار فلا يضيع."""
    last = max(d.index[-1] for d in bars.values())
    trades, new = [], []
    for s, f in feats.items():
        found = simulate(s, bars[s], f, COST[LARGE])
        trades += [t for t in found if t["entry_date"] >= pd.Timestamp(RECORD_START)]
        busy = any(t["why"] == "مفتوحة" for t in found)
        if f.index[-1] == last and signals(f)[-1] and not busy:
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


# ---------- القوائم ----------
def parse(text):
    return [s.strip().upper() for s in text.replace("،", ",").replace("\n", ",").split(",") if s.strip()]


@st.cache_data(ttl=1800, show_spinner=False)
def load(symbols: tuple, period: str = "5y") -> dict:
    now = pd.Timestamp.now(tz="America/New_York")
    out = {}
    for s, d in sw._download(symbols, "1d", period).items():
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
