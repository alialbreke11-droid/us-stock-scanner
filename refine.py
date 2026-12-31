"""
التنقية اليدوية (SMC): الشاشة ترشح، وأنت تقرر. ثم تقاس قراراتك من الأسعار.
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
import swing_test as sw

REPO = "alialbreke11-droid/us-stock-scanner"
FOLDER = Path(__file__).with_name("decisions")
COLUMNS = ["symbol", "date", "decision", "reason", "frame", "score", "price"]
# الفريم: (فريم الدخول، رمز TradingView للمنطقة، رمزه للدخول)
FRAMES = {"يومي": ("ساعة", "D", "60"), "4 ساعات": ("15 دقيقة", "240", "15"), "ساعة": ("5 دقائق", "60", "5")}
BACK = 3          # الـOB: آخر شمعة هابطة خلال 3 شموع قبل الاندفاع
IMPULSE = 1.0     # جسم شمعة الاندفاع 1 ATR أو أكثر
LIFE = 150        # عمر المنطقة بالشموع
NEAR = 1.0        # قريب: أقل من 1 ATR فوق المنطقة
LIMIT = 12
ENTER, WAIT, REJECT = "✅ دخول", "⏳ انتظار", "❌ رفض"
REASONS = ["المنطقة قوية", "الاتجاه مناسب", "تأكيد على فريم الدخول", "لا توجد منطقة واضحة", "السعر بعيد عن المنطقة",
           "الاتجاه ضعيف", "لا يوجد تأكيد بعد", "أرباح أو خبر قريب", "العائد أقل من المخاطرة"]


# ---------- المناطق ----------
def order_blocks(d):
    """آخر شمعة هابطة قبل اندفاع صاعد ترك فجوة (FVG). المناطق التي لم يغلق السعر تحتها."""
    o, h, lo, c = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    atr = x.true_range(d["High"], d["Low"], d["Close"].shift()).rolling(20).mean().to_numpy()
    zones, n = {}, len(d)
    for i in range(max(20, n - LIFE), n - 1):
        if not (lo[i + 1] > h[i - 1] and c[i] - o[i] >= IMPULSE * atr[i - 1]):
            continue
        k = next((k for k in range(i - 1, i - 1 - BACK, -1) if c[k] < o[k]), None)
        if k is None or k in zones or (c[k + 1:] < lo[k]).any():
            continue
        zones[k] = {"low": lo[k], "high": h[k], "gap": (h[i - 1], lo[i + 1]), "date": d.index[k],
                    "touched": bool((lo[i + 2:] <= h[k]).any())}
    return list(zones.values()), float(atr[-1])


def nearest(d, price):
    """أقرب منطقة تحت السعر أو حوله، مع حالتها."""
    if d is None or len(d) < 30:
        return None
    zones, atr = order_blocks(d)
    zones = [z for z in zones if price >= z["low"]]
    if not zones or not atr > 0:
        return None
    z = max(zones, key=lambda z: z["high"])
    away = max(price - z["high"], 0) / atr
    state = "🎯 داخل المنطقة" if away == 0 else "🟢 قريب" if away <= NEAR else "⚪ بعيد"
    return {**z, "away": away, "state": state}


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
def load_hours(symbols: tuple) -> dict:
    tz = "America/New_York"
    now = pd.Timestamp.now(tz=tz).tz_localize(None)
    out = {}
    for s, d in sw._download(symbols, "1h", "120d").items():
        d.index = (d.index.tz_localize(tz) if d.index.tz is None else d.index.tz_convert(tz)).tz_localize(None)
        out[s] = closed_hours(d, now)
    return out


# ---------- القرارات ----------
def read_decisions():
    found = []
    for path in sorted(FOLDER.glob("*.csv")):
        try:
            found.append(pd.read_csv(path, dtype=str)[COLUMNS])
        except Exception:  # ملف تالف لا يوقف الشاشة
            st.caption(f"⚠️ تعذرت قراءة {path.name}")
    if not found:
        return pd.DataFrame(columns=COLUMNS)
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
    touched = "سبق لمسها" if z["touched"] else "لم تُلمس"
    away = "" if z["away"] == 0 else f" (يبعد {z['away']:.1f} ATR)"
    return (f"{z['state']}{away} **{frame}** ← دخول {entry}\n\n"
            f"OB **{z['low']:.2f} – {z['high']:.2f}**، {touched} | FVG {z['gap'][0]:.2f} – {z['gap'][1]:.2f}")


def show(bars, feats, rows, groups, mine, last):
    st.subheader("🧠 التنقية اليدوية (SMC)")
    st.caption("الشاشة ترشح فقط. المناطق آلية: آخر شمعة هابطة قبل اندفاع ترك فجوة، من الذيل إلى الذيل. "
               "صححها بعينك على الشارت.")
    decisions = read_decisions()
    chosen = candidates(rows, mine)
    if not chosen:
        st.write("لا يوجد مرشحون اليوم. أضف سهماً في «أسهم أتوقع انفجارها» لتظهر مناطقه.")
        show_results(decisions, bars, feats, groups)
        return
    with st.spinner("جاري حساب المناطق..."):
        hours = load_hours(tuple(sorted(r["symbol"] for r in chosen)))
    done = set(zip(decisions["symbol"], decisions["date"]))
    date, picked = f"{last:%Y-%m-%d}", []
    for r in chosen:
        s = r["symbol"]
        hour, four = hours.get(s, (None, None))
        price = float(hour["Close"].iat[-1]) if hour is not None and len(hour) else r["price"]
        zones = {"يومي": nearest(bars[s], price), "4 ساعات": nearest(four, price), "ساعة": nearest(hour, price)}
        with st.container(border=True):
            st.markdown(f"### {s} — {r['score']}/10 {r['state']}")
            st.markdown(f"السعر **{price:.2f}** | {r['group']}")
            for frame, z in zones.items():
                st.markdown(zone_line(frame, z))
            st.markdown(m.earnings_note(s)[1])
            frame = st.selectbox("الفريم الذي ستعمل عليه", list(FRAMES), key=f"frame-{s}")
            code = urllib.parse.quote(app.TV_CODES.get(s, s))
            a, b = st.columns(2)
            a.link_button(f"المنطقة: {frame}", f"https://www.tradingview.com/chart/?symbol={code}&interval={FRAMES[frame][1]}",
                          use_container_width=True)
            b.link_button(f"الدخول: {FRAMES[frame][0]}",
                          f"https://www.tradingview.com/chart/?symbol={code}&interval={FRAMES[frame][2]}",
                          use_container_width=True)
            if (s, date) in done:
                st.write("تم حفظ قرارك لهذه الجلسة.")
                continue
            choice = st.radio("قرارك", ["لم أقرر", ENTER, WAIT, REJECT], horizontal=True, key=f"pick-{s}-{date}")
            if choice != "لم أقرر":
                reason = st.selectbox("السبب", REASONS, key=f"why-{s}-{date}")
                picked.append([s, date, choice, reason, frame, r["score"], round(price, 4)])
    if picked:
        st.markdown(f"**{len(picked)} قرار لم يُحفظ بعد**")
        st.link_button("💾 احفظ القرارات في GitHub", github_link(picked), type="primary", use_container_width=True)
        st.caption("يفتح GitHub بملف جاهز، فاضغط Commit changes. القرارات تضيع إذا أغلقت الصفحة قبل ذلك. "
                   "المستودع عام، فيمكن لأي شخص رؤية قراراتك.")
    show_results(decisions, bars, feats, groups)
