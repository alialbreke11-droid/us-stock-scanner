"""
شاشة SMC: الشاشة ترشح، وأنت تحدد الدخول والوقف والهدف على الشارت، وكل تعديل يسجل في سجل الصفقات.
الـOB: الشمعة صاحبة أدنى قاع قبل الصعود الذي كسر القمة، من الذيل إلى الذيل.
CHoCH: كسر القمة التي خرج منها آخر قاع. BOS: كسر قمة سابقة مع الاتجاه.
الأزواج: OB يومي ← دخول ساعة، OB 4 ساعات ← دخول 15 دقيقة، OB ساعة ← دخول 5 دقائق.
"""
import base64
import json
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import explosion as x
import momentum as m      # موعد الأرباح
import swing_test as sw   # التحميل

REPO = "alialbreke11-droid/us-stock-scanner"
FOLDER = Path(__file__).with_name("trades")
NY = "America/New_York"
FRAMES = {"يومي": "ساعة", "4 ساعات": "15 دقيقة", "ساعة": "5 دقائق"}  # فريم المنطقة: فريم الدخول
CHARTS = ["يومي", "4 ساعات", "ساعة", "15 دقيقة", "5 دقائق"]
TV = {"يومي": "D", "4 ساعات": "240", "ساعة": "60", "15 دقيقة": "15", "5 دقائق": "5"}
PIVOT = 2         # القمة أو القاع: أعلى أو أدنى من شمعتين قبلها وبعدها
SWING = 5         # الهيكل الكبير للأسهم الصاعدة: 5 شموع، حتى لا يلغي تراجع صغير الاتجاه
LIFE = 150        # عمر المنطقة بالشموع
NEAR = 1.0        # قريب: أقل من 1 ATR فوق المنطقة
RECENT = 3        # الشمعة العاكسة ضمن آخر 3 شموع مغلقة
SCAN, OPEN, LOG = "🔎 الفرص", "📂 صفقاتي", "📒 السجل"
COLUMNS = ["time", "id", "symbol", "action", "entry", "stop", "target", "price", "part", "frame", "note"]
# plan: خطة تنتظر، open: داخل الصفقة، update: تعديل، close: إغلاق كامل أو جزء، cancel: حذف
PLAN, LIVE, DONE, VOID = "⏳ تنتظر الدخول", "🟡 مفتوحة", "⚫ مغلقة", "🗑️ محذوفة"


# ---------- المناطق ----------
def order_blocks(d, pivot=PIVOT):
    """(المناطق، ATR، الاتجاه). الكسر يحسب ولو بالذيل. ترجع المناطق التي لم يغلق السعر تحتها فقط.
    CHoCH: في الهيكل الهابط، كسر القمة التي خرج منها آخر قاع. القمم الصغيرة بعد القاع لا تحسب.
    BOS: في الهيكل الصاعد، كسر أعلى قمة سابقة بعد تراجع. والقاع الذي خرجت منه أعلى قمة كسره يعيد الهيكل هابطاً."""
    h, lo, c = (d[k].to_numpy(float) for k in ("High", "Low", "Close"))
    atr = x.true_range(d["High"], d["Low"], d["Close"].shift()).rolling(20).mean().to_numpy()
    size, n = 2 * pivot + 1, len(d)
    is_top = (d["High"] == d["High"].rolling(size, center=True).max()).to_numpy()
    is_low = (d["Low"] == d["Low"].rolling(size, center=True).min()).to_numpy()
    zones, tops, lows, trend, edge = {}, [], [], 0, 0  # edge: أدنى قاع في الهابط، أو أعلى قمة في الصاعد

    def before(points):
        return next((p for p in reversed(points) if p < edge), None)

    def add(kind, top, k, i):
        if i < n - LIFE or not top < k < i or (c[k + 1:] < lo[k]).any():
            return
        gap = next(((h[g - 1], lo[g + 1]) for g in range(k + 1, min(i + 1, n - 1)) if lo[g + 1] > h[g - 1]), None)
        inside = lo[i + 1:] <= h[k]
        touches = int((inside & ~np.r_[False, inside[:-1]]).sum()) if len(inside) else 0
        zones[k] = {"low": lo[k], "high": h[k], "level": h[top], "gap": gap, "touches": touches, "kind": kind,
                    "date": d.index[k], "top": d.index[top], "broke": d.index[i]}

    for i in range(1, n):
        j = i - pivot - 1  # القمة أو القاع يعرف بعد إغلاق الشموع التالية له
        if j >= 0:
            if is_top[j]:
                tops.append(j)
            if is_low[j]:
                lows.append(j)
        if trend == 0:  # أول كسر يحدد الاتجاه، ولا يعطي منطقة
            if lows and lo[i] < lo[lows[-1]]:
                trend, edge = -1, i
            elif tops and h[i] > h[tops[-1]]:
                trend, edge = 1, i
        elif trend == -1:
            if lo[i] < lo[edge]:
                edge = i
                continue
            top = before(tops)
            if top is not None and h[i] > h[top]:
                add("CHoCH", top, edge, i)
                trend, edge = 1, i
        else:
            low = before(lows)
            if low is not None and lo[i] < lo[low]:
                trend, edge = -1, i
            elif h[i] > h[edge]:
                if edge in tops:  # تراجع بعد القمة ثم كسرها
                    add("BOS", edge, edge + 1 + int(np.argmin(lo[edge + 1:i + 1])), i)
                edge = i
    return list(zones.values()), float(atr[-1]), trend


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


def next_high(d, above):
    """أقرب قمة سابقة فوق السعر (أعلى من 3 شموع قبلها وبعدها)."""
    if d is None or len(d) < 10:
        return None
    h = d["High"].astype(float)
    peaks = h[(h == h.rolling(7, center=True).max()) & (h > above)]
    return float(peaks.min()) if len(peaks) else None


# ---------- البيانات ----------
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


def new_york(d):
    d.index = (d.index.tz_localize(NY) if d.index.tz is None else d.index.tz_convert(NY)).tz_localize(None)
    return d


@st.cache_data(ttl=120, show_spinner=False)
def load_hours(symbols: tuple) -> dict:
    """{الرمز: (شموع الساعة، شموع 4 ساعات، آخر سعر)}"""
    now = pd.Timestamp.now(tz=NY).tz_localize(None)
    out = {}
    for s, d in sw._download(symbols, "1h", "120d").items():
        d = new_york(d)
        out[s] = (*closed_hours(d, now), float(d["Close"].iat[-1]))
    return out


@st.cache_data(ttl=120, show_spinner=False)
def load_small(symbol: str, minutes: int):
    now = pd.Timestamp.now(tz=NY).tz_localize(None)
    d = sw._download((symbol,), f"{minutes}m", "1mo" if minutes == 15 else "5d").get(symbol)
    if d is None:
        return None
    d = new_york(d)
    return d[d.index + pd.Timedelta(minutes=minutes) <= now]


@st.cache_data(ttl=1800, show_spinner=False)
def scan(large: tuple, small: tuple):
    """كل المرشحين بعد الفلترة. أثقل خطوة في الشاشة، وتعمل عند الطلب فقط."""
    groups = {**{s: x.LARGE for s in large}, **{s: x.SMALL for s in small}}
    groups.pop("SPY", None)
    bars = x.load(tuple(sorted(groups)) + ("SPY",), "2y")
    spy = bars.pop("SPY", None)
    if spy is None or not bars:
        return None
    feats = {s: x.features(d, spy["Close"]) for s, d in bars.items()}
    last, rows = x.live_rows(bars, feats, groups)
    found = []
    for r in rows:
        pull = pullback(bars[r["symbol"]], feats[r["symbol"]])
        if pull:
            found.append({**r, "pull": pull})
    found.sort(key=lambda r: (not r["pull"]["strong"], r["pull"]["zone"]["away"], -r["pull"]["gain"]))
    # الصغيرة بدرجة 7+ أو اختراق، والكبيرة عند الاختراق فقط
    boom = [r for r in rows if r["liquid"] and (r["state"].startswith("🚀") or (
        r["group"] == x.SMALL and r["score"] >= x.READY))]
    return last, found, boom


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
    if order_blocks(recent, SWING)[2] != 1:  # الهيكل اليومي الكبير انكسر للأسفل
        return None
    z = nearest(recent, price, bos=True)
    if z is None or z["away"] > 3:
        return None
    return {"zone": z, "off": drop / float(h.iat[peak]) * 100, "days": days, "depth": drop / (float(h.iat[peak]) - leg) * 100,
            "strong": bool(f["أقوى من SPY"].iat[-1]), "gain": (price / float(c.iat[-64]) - 1) * 100,
            "calm": bool(v.iloc[peak + 1:].mean() < v.iloc[-50:].mean())}


# ---------- الشارت ----------
PAGE = r"""<!DOCTYPE html><html dir="rtl"><head><meta charset="utf-8"><style>
body{margin:0;font-family:sans-serif;font-size:14px;color:#334155;background:#fff}
.row{display:flex;gap:6px;margin-bottom:6px}
button{flex:1;padding:9px 4px;border-radius:8px;border:1px solid #cbd5e1;background:#fff;font-size:14px;color:#334155}
button.on{color:#fff}#ok{background:#0f172a;color:#fff}#ok:disabled{background:#cbd5e1}
#info{min-height:20px;margin-bottom:6px}#c{height:400px}</style></head><body>
<div class="row"><button id="entry"></button><button id="stop"></button><button id="target"></button></div>
<div class="row"><button id="down">➖ أنزل</button><button id="up">➕ ارفع</button><button id="ok">✔️ اعتمد الخطوط</button></div>
<div id="info"></div><div id="c" dir="ltr"></div>
<script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
<script>
const NAMES = {entry: ["الدخول", "#2563eb"], stop: ["الوقف", "#ef4444"], target: ["الهدف", "#16a34a"]};
const $ = id => document.getElementById(id);
const send = (type, data) => window.parent.postMessage(Object.assign({isStreamlitMessage: true, type: type}, data), "*");
let chart = null, series = null, lines = {}, levels = {}, sent = {}, active = null, args = null, last = "", owner = null, rev = null;
const fix = v => v.toFixed(args.digits);

function draw() {
  for (const k in NAMES) {
    if (lines[k]) series.removePriceLine(lines[k]);
    lines[k] = levels[k] ? series.createPriceLine({price: levels[k], color: NAMES[k][1], title: NAMES[k][0],
      lineWidth: active === k ? 3 : 2}) : null;
    const b = $(k);
    b.textContent = NAMES[k][0] + " " + (levels[k] ? fix(levels[k]) : "-");
    b.className = active === k ? "on" : "";
    b.style.background = active === k ? NAMES[k][1] : "#fff";
  }
  $("entry").disabled = args.live;
  const {entry: e, stop: s, target: t} = levels, base = args.base || s;
  const fine = args.live ? s < t : s < e && e < t;
  const changed = Object.keys(NAMES).some(k => levels[k] !== sent[k]);
  $("ok").disabled = !fine || !changed;
  $("ok").textContent = changed ? "✔️ اعتمد الخطوط" : "✔️ معتمدة";
  if (!fine) $("info").textContent = "⚠️ رتب الخطوط: الوقف تحت، ثم الدخول، ثم الهدف";
  else if (active) $("info").textContent = "المس الشارت لتحريك " + NAMES[active][0];
  else $("info").textContent = "الهدف " + ((t - e) / (e - base)).toFixed(1) + "R | الوقف الحالي " +
    ((s - e) / (e - base)).toFixed(1) + "R";
}
for (const k in NAMES) $(k).onclick = () => { active = active === k ? null : k; draw(); };
const nudge = way => { if (!active) { $("info").textContent = "اختر الخط أولاً"; return; }
  levels[active] = Math.max(+(levels[active] + way * args.step).toFixed(args.digits), args.step); draw(); };
$("up").onclick = () => nudge(1);
$("down").onclick = () => nudge(-1);
$("ok").onclick = () => { sent = Object.assign({}, levels); active = null; draw();
  send("streamlit:setComponentValue", {dataType: "json", value: Object.assign({owner: owner, rev: rev}, levels)}); };

function render(next) {
  const text = JSON.stringify(next);
  if (text === last) return;
  last = text; args = next;
  if (owner !== args.owner || rev !== args.rev) { owner = args.owner; rev = args.rev; levels = Object.assign({}, args.levels); sent = Object.assign({}, levels); active = null; }
  if (chart) chart.remove();
  lines = {};
  chart = LightweightCharts.createChart($("c"), {autoSize: true,
    layout: {background: {color: "#ffffff"}, textColor: "#334155"},
    grid: {vertLines: {color: "#f1f5f9"}, horzLines: {color: "#f1f5f9"}},
    timeScale: {timeVisible: true, secondsVisible: false}});
  const format = {type: "price", precision: args.digits, minMove: Math.pow(10, -args.digits)};
  if (args.box) {
    const zone = chart.addBaselineSeries({baseValue: {type: "price", price: args.box.low}, priceFormat: format,
      topFillColor1: "rgba(59,130,246,0.2)", topFillColor2: "rgba(59,130,246,0.2)", topLineColor: "#93c5fd",
      lineWidth: 1, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false});
    zone.setData(args.box.times.map(t => ({time: t, value: args.box.high})));
  }
  series = chart.addCandlestickSeries({priceFormat: format, upColor: "#86b98a", downColor: "#8b8d98",
    borderVisible: false, wickUpColor: "#86b98a", wickDownColor: "#8b8d98",
    autoscaleInfoProvider: original => { const i = original(); const v = Object.values(levels).filter(Boolean);
      if (i && i.priceRange && v.length) { i.priceRange.minValue = Math.min(i.priceRange.minValue, ...v);
        i.priceRange.maxValue = Math.max(i.priceRange.maxValue, ...v); } return i; }});
  series.setData(args.candles.map(c => ({time: c[0], open: c[1], high: c[2], low: c[3], close: c[4]})));
  if (args.box && args.box.path.length > 1) {
    chart.addLineSeries({color: "#a855f7", lineWidth: 2, title: args.box.kind, priceFormat: format, priceLineVisible: false,
      crosshairMarkerVisible: false}).setData(args.box.path.map(t => ({time: t, value: args.box.level})));
  } else if (args.box) series.createPriceLine({price: args.box.level, color: "#a855f7", lineWidth: 1, lineStyle: 2,
    title: args.box.kind, axisLabelVisible: true});
  chart.subscribeClick(e => { if (!active || !e.point) return;
    const p = series.coordinateToPrice(e.point.y);
    if (p !== null && p > 0) { levels[active] = +p.toFixed(args.digits); draw(); } });
  draw();
  const n = args.candles.length;
  chart.timeScale().setVisibleLogicalRange({from: Math.max(n - 80, 0), to: n + 4});
}
window.addEventListener("message", e => { if (e.data && e.data.type === "streamlit:render") render(e.data.args); });
send("streamlit:componentReady", {apiVersion: 1});
send("streamlit:setFrameHeight", {height: 545});
</script></body></html>"""


@st.cache_resource
def chart_component():
    """الشارت مكوّن يرجع الخطوط إلى الشاشة. الصفحة تكتب في مجلد مؤقت حتى يبقى كل شيء في ملف واحد."""
    folder = Path(tempfile.gettempdir()) / "smc_chart_component"
    folder.mkdir(exist_ok=True)
    (folder / "index.html").write_text(PAGE, encoding="utf-8")
    return components.declare_component("smc_chart", path=str(folder))


def digits_for(price):
    return 4 if price < 1 else 2


def draw_chart(owner, d, z, levels, live, base):
    """يرجع آخر خطوط معتمدة لهذا السهم، أو الخطوط المعطاة."""
    view = d.tail(300)
    times = [int(t.timestamp()) for t in view.index]  # بتوقيت نيويورك كما هو
    candles = [[t, *(round(float(v), 4) for v in row)]
               for t, row in zip(times, view[["Open", "High", "Low", "Close"]].to_numpy())]
    box = None
    if z:
        start = int(z["date"].timestamp())
        box = {"low": float(z["low"]), "high": float(z["high"]), "level": float(z["level"]), "kind": z["kind"],
               "times": [t for t in times if t >= start] or times[-1:],
               # الخط من القمة المكسورة إلى شمعة الكسر. يوم كامل للفواصل الأصغر من فريم المنطقة
               "path": [t for t in times if z["top"].timestamp() <= t <= z["broke"].timestamp() + 86400]}
    price = candles[-1][4]
    digits = digits_for(price)
    step = max(round(price * 0.0005, digits), 10.0 ** -digits)
    rev = st.session_state.get(f"rev-{owner}", 0)  # يزيد عند كتابة الأرقام، فيأخذها الشارت بدل خطوطه
    got = chart_component()(owner=owner, rev=rev, candles=candles, box=box, levels=levels, live=live, base=base,
                            digits=digits, step=step, key=f"chart-{owner}", default=None)
    if isinstance(got, dict) and got.get("owner") == owner and got.get("rev") == rev:
        try:
            return {k: float(got[k]) for k in ("entry", "stop", "target")}
        except (KeyError, TypeError, ValueError):
            pass
    return levels


def place(owner, levels, trade):
    """يضع أرقاماً مكتوبة على الشارت."""
    st.session_state[f"typed-{owner}" if trade else f"suggest-{owner}"] = levels
    st.session_state[f"rev-{owner}"] = st.session_state.get(f"rev-{owner}", 0) + 1
    st.rerun()


def type_levels(owner, levels, price, z, trade, live):
    digits = digits_for(price)
    with st.expander("⌨️ اكتب الأرقام بدل اللمس"):
        new = {}
        for k, name in (("entry", "الدخول"), ("stop", "الوقف"), ("target", "الهدف")):
            new[k] = float(st.number_input(name, min_value=0.0, value=float(levels[k]), step=10.0 ** -digits, format=f"%.{digits}f",
                                           disabled=live and k == "entry", key=f"type-{k}-{owner}-{levels[k]}"))
        fine = 0 < new["stop"] < new["target"] and (live or new["stop"] < new["entry"] < new["target"])
        if not fine:
            st.caption("⚠️ الترتيب الصحيح: الوقف، ثم الدخول، ثم الهدف.")
        if st.button("ضعها على الشارت", key=f"place-{owner}", disabled=not fine or new == levels, use_container_width=True):
            place(owner, new, trade)
    if z and z["level"] > max(levels["entry"], levels["stop"]) and abs(z["level"] - levels["target"]) > 10.0 ** -digits / 2:
        if st.button(f"🎯 ضع الهدف على {z['kind']} ({z['level']:.{digits}f})", key=f"line-{owner}", use_container_width=True):
            place(owner, {**levels, "target": round(float(z["level"]), digits)}, trade)


# ---------- السجل ----------
def riyadh():
    return pd.Timestamp.now(tz="Asia/Riyadh").tz_localize(None)


def token():
    try:
        return str(st.secrets.get("GITHUB_TOKEN", "")).strip()
    except Exception:  # لا يوجد ملف أسرار
        return ""


def to_csv(rows):
    return pd.DataFrame(rows, columns=COLUMNS).to_csv(index=False)


def push(rows):
    """حفظ مباشر في GitHub بملف جديد لكل تحديث. يرجع نص الخطأ أو فراغاً. لا يعرض المفتاح أبداً."""
    name = f"trades/{riyadh():%Y-%m-%d-%H%M%S-%f}.csv"
    body = json.dumps({"message": "Update trades log", "content": base64.b64encode(to_csv(rows).encode()).decode()})
    request = urllib.request.Request(f"https://api.github.com/repos/{REPO}/contents/{name}", data=body.encode(),
                                     method="PUT", headers={"Authorization": f"Bearer {token()}",
                                                            "Accept": "application/vnd.github+json",
                                                            "User-Agent": "smc-screen"})
    try:
        with urllib.request.urlopen(request, timeout=20):
            return ""
    except Exception as error:
        return f"{type(error).__name__} {getattr(error, 'code', '')}".strip()


def manual_link(rows):
    name = f"trades/{riyadh():%Y-%m-%d-%H%M%S}.csv"
    return f"https://github.com/{REPO}/new/main?" + urllib.parse.urlencode({"filename": name, "value": to_csv(rows)})


def record(symbol, trade_id, action, levels, price, part=100, frame="", note=""):
    row = {"time": f"{riyadh():%Y-%m-%d %H:%M:%S.%f}", "id": trade_id, "symbol": symbol, "action": action, **levels,
           "price": round(price, 4), "part": part, "frame": frame, "note": note}
    st.session_state.setdefault("events", []).append(row)
    st.session_state.pop(f"typed-{trade_id}", None)
    if token():
        error = push([row])
        if not error:
            st.session_state["notice"] = "✅ حُفظ في السجل"
            return
        st.session_state["notice"] = f"⚠️ تعذر الحفظ المباشر ({error}). استخدم زر الحفظ اليدوي."
    st.session_state.setdefault("pending", []).append(row)


def read_events():
    found = []
    for path in sorted(FOLDER.glob("*.csv")):
        try:
            found.append(pd.read_csv(path, dtype={"id": str, "symbol": str}).reindex(columns=COLUMNS))
        except Exception:  # ملف تالف لا يوقف الشاشة
            st.caption(f"⚠️ تعذرت قراءة {path.name}")
    saved = {(r.id, r.time) for t in found for r in t.itertuples()}
    st.session_state["pending"] = [r for r in st.session_state.get("pending", []) if (r["id"], r["time"]) not in saved]
    here = st.session_state.get("events", [])  # ما سجلته الآن قبل أن يصل إلى GitHub
    if here:
        found.append(pd.DataFrame(here, columns=COLUMNS))
    if not found:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat(found).drop_duplicates(["id", "time"]).sort_values("time", kind="stable").reset_index(drop=True)


def build_trades(events):
    """يحول الأحداث إلى صفقات. الـR دائماً على الوقف الأول، ولا يتغير برفع الوقف."""
    trades = {}
    for e in events.to_dict("records"):
        t = trades.get(e["id"])
        if t is None:
            if e["action"] not in ("plan", "open"):
                continue
            t = trades[e["id"]] = {"id": e["id"], "symbol": e["symbol"], "frame": e["frame"], "start": e["time"],
                                   "status": PLAN, "left": 100.0, "r": 0.0, "exits": [], "moves": 0, "last": e["time"]}
        if t["status"] in (DONE, VOID):
            continue
        t["last"] = e["time"]
        if e["action"] in ("plan", "open") or (e["action"] == "update" and t["status"] == PLAN):
            t.update(entry=float(e["entry"]), first=float(e["stop"]), stop=float(e["stop"]), target=float(e["target"]))
            if e["action"] == "open":
                t.update(status=LIVE, start=e["time"])
        elif e["action"] == "update":
            t.update(stop=float(e["stop"]), target=float(e["target"]), moves=t["moves"] + 1)
        elif e["action"] == "close" and t["status"] == LIVE:
            part = min(float(e["part"]), t["left"])
            t["r"] += part / 100 * (float(e["price"]) - t["entry"]) / (t["entry"] - t["first"])
            t["left"] -= part
            t["exits"].append((part, float(e["price"])))
            if t["left"] < 0.5:
                t["status"] = DONE
        elif e["action"] == "cancel":
            t["status"] = VOID
    return list(trades.values())


def in_r(t, price):
    return (price - t["entry"]) / (t["entry"] - t["first"])


def save_bar():
    notice = st.session_state.pop("notice", None)
    if notice:
        st.info(notice)
    pending = st.session_state.get("pending", [])
    if pending:
        st.warning(f"{len(pending)} تحديث لم يُحفظ بعد، ويضيع إذا أغلقت الصفحة.")
        st.link_button("💾 احفظ في GitHub", manual_link(pending), type="primary", use_container_width=True)
        st.caption("اضغط Commit changes في الصفحة التي تفتح. يختفي هذا التنبيه بعد وصول الملف. "
                   "وللحفظ بضغطة واحدة أضف GITHUB_TOKEN في أسرار التطبيق.")


# ---------- عرض السهم ----------
def zone_line(frame, z):
    if z is None:
        return f"▫️ **{frame}**: لا توجد منطقة صالحة"
    touched = "لم تُلمس" if not z["touches"] else "لُمست مرة" if z["touches"] == 1 else f"لُمست {z['touches']} مرات"
    away = "" if z["away"] == 0 else f" (يبعد {z['away']:.1f} ATR)"
    return (f"{z['state']}{away} **{frame}** ← دخول {FRAMES[frame]}\n\n"
            f"OB **{z['low']:.2f} – {z['high']:.2f}** | {z['kind']} فوق {z['level']:.2f} | {touched}"
            f"{' | معها فجوة' if z['gap'] else ''}")


def suggest(z, price, small, d, atr):
    """خطوط مبدئية على الشارت، تحركها كما تريد."""
    if z:
        entry, stop = min(price, z["high"]), z["low"] - 0.02 * z["atr"]
    else:
        entry, stop = price, price - x.STOP_ATR * atr
    above = max(2 * entry - stop, price)
    target = next_high(small, above) or next_high(d, above) or entry + 2 * (entry - stop)
    digits = digits_for(price)
    return {"entry": round(entry, digits), "stop": round(max(stop, 10.0 ** -digits), digits), "target": round(target, digits)}


def stock_view(symbol, capital, risk_pct, trade=None, bos=True):
    """الشارت والمناطق لسهم واحد. ترجع (الخطوط المعتمدة، السعر، الفريم، شموع الساعة) أو None."""
    with st.spinner(f"جاري تحميل {symbol}..."):
        daily = x.load((symbol,), "2y").get(symbol)
        hours = load_hours((symbol,)).get(symbol)
    if daily is None or hours is None or len(hours[0]) < 30:
        st.error(f"لا توجد بيانات كافية لـ {symbol}. تأكد من الرمز.")
        return None
    hour, four, price = hours
    source = {"يومي": daily, "4 ساعات": four, "ساعة": hour}
    owner = trade["id"] if trade else symbol
    zones = {f: nearest(d.tail(400), price, bos) for f, d in source.items()}
    names = list(FRAMES)
    start = names.index(trade["frame"]) if trade and trade["frame"] in names else 0
    frame = st.radio("منطقة الـOB من فريم", names, index=start, horizontal=True, key=f"frame-{owner}")
    st.markdown(zone_line(frame, zones[frame]))
    entry_frame = FRAMES[frame]
    pair = [entry_frame, frame]
    span = st.radio("فاصل الشارت", pair + [c for c in CHARTS if c not in pair], horizontal=True, key=f"span-{owner}-{frame}")

    def bars_for(name):
        return source[name] if name in source else load_small(symbol, 15 if name == "15 دقيقة" else 5)

    small = bars_for(entry_frame)
    if zones[frame]:
        candle = reversal(small, zones[frame])
        st.markdown(f"✅ شمعة عاكسة ({candle['name']}) على {entry_frame}: إغلاق **{candle['close']:.2f}**، ذيلها **{candle['low']:.2f}**"
                    if candle else f"⏳ لا توجد شمعة عاكسة مغلقة على {entry_frame} في آخر {RECENT} شموع")
    if trade:
        levels = st.session_state.get(f"typed-{owner}") or {k: float(trade[k]) for k in ("entry", "stop", "target")}
    else:  # الاقتراح يثبت لكل سهم حتى لا تتحرك خطوطك مع السعر أو الفاصل
        atr = float(x.true_range(daily["High"], daily["Low"], daily["Close"].shift()).tail(20).mean())
        levels = st.session_state.setdefault(f"suggest-{symbol}", suggest(zones[frame], price, small, daily, atr))
    d = bars_for(span)
    if d is None or len(d) < 5:
        st.write("لا توجد بيانات كافية لهذا الفاصل.")
        return levels, price, frame, hour
    live = bool(trade and trade["status"] == LIVE)
    levels = draw_chart(owner, d, zones[frame], levels, live, float(trade["first"]) if live else None)
    if live:
        levels = {**levels, "entry": float(trade["entry"])}  # الدخول المسجل لا يتغير
    st.caption("اختر الخط ثم المس الشارت أو استخدم ➕➖، وبعدها اضغط «اعتمد الخطوط». البنفسجي يبدأ من القمة المكسورة وينتهي عند كسرها. الوقت بتوقيت نيويورك، والجلسة الرسمية فقط.")
    type_levels(owner, levels, price, zones[frame], trade, live)
    st.link_button("فتح في TradingView", "https://www.tradingview.com/chart/?" + urllib.parse.urlencode(
        {"symbol": symbol, "interval": TV[span]}), use_container_width=True)
    if not trade:
        st.session_state[f"suggest-{symbol}"] = levels  # يبقى ما اعتمدته إذا تنقلت بين الصفحات
    if not live and levels["stop"] < levels["entry"] < levels["target"]:
        risk, gain = levels["entry"] - levels["stop"], levels["target"] - levels["entry"]
        shares = int(min(capital * risk_pct / 100 / risk, capital * sw.MAX_POSITION / levels["entry"]))
        st.markdown(f"العائد مقابل المخاطرة **{gain / risk:.1f}** (تتعادل بنجاح {100 / (1 + gain / risk):.0f}%) | "
                    + (f"الكمية **{shares}** سهم، والخسارة عند الوقف ≈ {shares * risk:,.0f}$" if shares
                       else "⚠️ رأس المال لا يكفي لسهم واحد"))
    return levels, price, frame, hour


def new_trade(symbol, capital, risk_pct, bos):
    with st.container(border=True):
        st.markdown(f"### {symbol}")
        st.markdown(m.earnings_note(symbol)[1])
        got = stock_view(symbol, capital, risk_pct, bos=bos)
        if got is None:
            return
        levels, price, frame, _ = got
        st.markdown(f"السعر **{price:.2f}** | الدخول **{levels['entry']:.2f}** | الوقف **{levels['stop']:.2f}** | الهدف **{levels['target']:.2f}**")
        fine = 0 < levels["stop"] < levels["entry"] < levels["target"]
        a, b = st.columns(2)
        for box, label, action in ((a, "⏳ سجلها خطة", "plan"), (b, "🟡 أنا داخل الصفقة", "open")):
            if box.button(label, key=f"{action}-{symbol}", disabled=not fine, use_container_width=True):
                record(symbol, f"{symbol}-{riyadh():%y%m%d%H%M%S}", action, levels, price, frame=frame)
                st.session_state.pop(f"suggest-{symbol}", None)
                st.session_state["go"] = OPEN
                st.rerun()
        st.caption("إذا كنت دخلت من قبل، ضع الخطوط على دخولك ووقفك **الأول**، ثم حدّث الوقف من «صفقاتي».")


def trade_card(t, capital, risk_pct):
    with st.container(border=True):
        st.markdown(f"### {t['symbol']} {t['status']}")
        got = stock_view(t["symbol"], capital, risk_pct, trade=t)
        if got is None:
            return
        levels, price, _, hour = got
        key = t["id"]
        if t["status"] == LIVE:
            a, b, c = st.columns(3)
            a.metric("الآن", f"{in_r(t, price):+.1f}R", f"{(price / t['entry'] - 1) * 100:+.1f}%")
            b.metric("يضمن الوقف", f"{in_r(t, t['stop']):+.1f}R")
            c.metric("الهدف", f"{in_r(t, t['target']):+.1f}R")
            if t["left"] < 100:
                st.markdown(f"بقي **{t['left']:.0f}%**، والمحقق من الأجزاء المغلقة {t['r']:+.2f}R")
            # شموع بدأت بعد آخر تحديث فقط، حتى لا يحسب لمس قديم
            since = pd.Timestamp(t["last"]).tz_localize("Asia/Riyadh").tz_convert(NY).tz_localize(None)
            after = hour[hour.index >= since]
            if price <= t["stop"] or (len(after) and after["Low"].min() <= t["stop"]):
                st.error("🔴 السعر لمس وقفك. إذا خرجت، سجل الإغلاق.")
            elif price >= t["target"] or (len(after) and after["High"].max() >= t["target"]):
                st.success("🎯 السعر وصل هدفك. سجل الإغلاق، أو ارفع الوقف والهدف إذا قررت الاستمرار.")
        changed = any(abs(levels[k] - t[k]) > 1e-9 for k in ("stop", "target") + (() if t["status"] == LIVE else ("entry",)))
        if t["status"] == LIVE:
            st.caption("سعر دخولك مثبت. إن كان خطأ، احذف الصفقة وسجلها من جديد.")
        note = st.text_input("ملاحظة (اختياري)", key=f"note-{key}-{t['last']}")
        if st.button("🔄 تحديث", key=f"update-{key}", type="primary", disabled=not changed, use_container_width=True):
            save = levels if t["status"] == PLAN else {**levels, "entry": t["entry"]}
            record(t["symbol"], key, "update", save, price, note=note)
            st.rerun()
        now = {k: t[k] for k in ("entry", "stop", "target")}
        if t["status"] == PLAN:
            if st.button("🟡 دخلت الصفقة", key=f"enter-{key}", use_container_width=True):
                record(t["symbol"], key, "open", levels, price, note=note)
                st.rerun()
        else:
            with st.expander("✅ إغلاق كامل أو جزء"):
                digits = digits_for(price)
                exit_price = st.number_input("سعر الخروج", min_value=0.0, value=round(price, digits), step=10.0 ** -digits,
                                             format=f"%.{digits}f", key=f"exit-{key}-{t['last']}")
                parts = [p for p in (25, 50, 75) if p < t["left"]] + [int(round(t["left"]))]
                part = st.selectbox("الكمية من الصفقة الأصلية", parts[::-1], format_func=lambda p: f"{p}%", key=f"part-{key}-{t['last']}")
                if st.button("سجل الإغلاق", key=f"close-{key}", disabled=exit_price <= 0, use_container_width=True):
                    record(t["symbol"], key, "close", now, exit_price, part=part, note=note)
                    st.rerun()
        with st.expander("🗑️ حذف (سُجلت بالخطأ)"):
            if st.button("احذفها من الحساب", key=f"cancel-{key}", use_container_width=True):
                record(t["symbol"], key, "cancel", now, price, note=note)
                st.rerun()


# ---------- الصفحات ----------
def show_scan(capital, risk_pct):
    st.session_state.setdefault("mine", st.query_params.get("my", ""))
    mine = x.parse(st.text_input("⭐ قائمتي (بينها فاصلة)", key="mine", placeholder="LOW, DNA"))
    if ",".join(mine) != st.query_params.get("my", ""):
        st.query_params["my"] = ",".join(mine)
    with st.expander("⚙️ قوائم البحث"):
        large = x.parse(st.text_area("الكبيرة", ",".join(x.large_symbols()), height=150))
        small = x.parse(st.text_area("الصغيرة", x.SMALL_CAPS, height=150))
    if st.button("🔎 ابحث عن الفرص", type="primary", use_container_width=True):
        st.session_state["scanned"] = True
    rows, bos = [], set()
    if st.session_state.get("scanned"):
        with st.spinner("جاري فحص الأسهم (نحو دقيقة أول مرة)..."):
            result = scan(tuple(large), tuple(small))
        if result is None:
            st.error("تعذر تحميل البيانات من yfinance، حاول بعد قليل.")
        else:
            last, found, boom = result
            kind = st.radio("الفلتر", ["صاعدة في تصحيح", "مرشحو الانفجار"], horizontal=True, key="filter")
            st.caption(f"آخر جلسة مغلقة: {last:%Y-%m-%d}. قائمة للمراجعة، وليست إشارة شراء.")
            if kind == "صاعدة في تصحيح":
                rows, bos = found, {r["symbol"] for r in found}
                table = [{"الرمز": r["symbol"], "المنطقة": r["pull"]["zone"]["state"],
                          "OB": f"{r['pull']['zone']['low']:.2f} – {r['pull']['zone']['high']:.2f}", "السعر": f"{r['price']:.2f}",
                          "تحت القمة": f"{r['pull']['off']:.1f}%", "عمق التصحيح": f"{r['pull']['depth']:.0f}%",
                          "أقوى من السوق": "✅" if r["pull"]["strong"] else "▫️",
                          "الحجم": "هادئ ✅" if r["pull"]["calm"] else "مرتفع ⚠️", "النوع": r["pull"]["zone"]["kind"],
                          "لمسات": r["pull"]["zone"]["touches"], "الفئة": r["group"]} for r in found]
            else:
                rows = boom
                table = [{"الرمز": r["symbol"], "الحالة": r["state"], "الدرجة": f"{r['score']}/10",
                          "السعر": f"{r['price']:.2f}", "المقاومة": f"{r['top']:.2f}", "الفئة": r["group"]} for r in boom]
            if table:
                st.dataframe(pd.DataFrame(table), use_container_width=True, hide_index=True)
            else:
                st.write("لا يوجد سهم يطابق الفلتر اليوم.")
    options = list(dict.fromkeys(mine + [r["symbol"] for r in rows]))
    if not options:
        st.write("اكتب رمزاً في قائمتك أو اضغط بحث، ثم اختر السهم لفتح شارته.")
        return
    symbol = st.selectbox("📈 افتح السهم", ["اختر"] + options, key="symbol")
    if symbol != "اختر":
        new_trade(symbol, capital, risk_pct, symbol in bos)


def show_open(trades, capital, risk_pct):
    active = [t for t in trades if t["status"] in (LIVE, PLAN)][::-1]
    if not active:
        st.write("لا توجد صفقات مفتوحة. سجل صفقة من «الفرص».")
        return
    if st.button("🔄 حدّث الأسعار", use_container_width=True):
        load_hours.clear()
        load_small.clear()
    labels = {t["id"]: f"{t['symbol']} {t['status']} — دخول {t['entry']:g}" for t in active}
    chosen = st.selectbox("الصفقة", list(labels), format_func=labels.get, key="trade")
    trade_card(next((t for t in active if t["id"] == chosen), active[0]), capital, risk_pct)


def log_table(trades):
    return pd.DataFrame([{
        "الرمز": t["symbol"], "الحالة": t["status"], "النتيجة R": f"{t['r']:+.2f}" if t["exits"] else "-",
        "الدخول": t["entry"], "الوقف الأول": t["first"], "الوقف الحالي": t["stop"], "الهدف": t["target"],
        "الخروج": " / ".join(f"{p:.0f}% عند {price:g}" for p, price in t["exits"]) or "-",
        "تعديلات": t["moves"], "الفريم": t["frame"], "البداية": t["start"][:16], "آخر تحديث": t["last"][:16]}
        for t in reversed(trades)])


def show_log(trades, events):
    kept = [t for t in trades if t["status"] != VOID]
    if not kept:
        st.write("السجل فارغ.")
        return
    closed = [t for t in kept if t["status"] == DONE]
    a, b = st.columns(2)
    a.metric("كل الصفقات", len(kept), f"مفتوحة {sum(t['status'] == LIVE for t in kept)}، تنتظر {sum(t['status'] == PLAN for t in kept)}", delta_color="off")
    b.metric("مغلقة", len(closed), f"رابحة {sum(t['r'] > 0 for t in closed)}", delta_color="off")
    if closed:
        c, d = st.columns(2)
        c.metric("نسبة النجاح", f"{np.mean([t['r'] > 0 for t in closed]) * 100:.0f}%")
        d.metric("متوسط R", f"{np.mean([t['r'] for t in closed]):+.2f}", f"المجموع {sum(t['r'] for t in closed):+.1f}R", delta_color="off")
    table = log_table(kept)
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.caption("النتيجة على وقفك الأول وقبل العمولة. لا حكم على الطريقة قبل 30 صفقة مغلقة.")
    st.download_button("⬇️ تنزيل الجدول", table.to_csv(index=False).encode("utf-8-sig"), "smc_trades.csv", "text/csv",
                       use_container_width=True)
    with st.expander("كل التحديثات"):
        st.dataframe(events, use_container_width=True, hide_index=True)


def body():
    """محتوى الشاشة. يستدعيه swing_test.py أيضاً حتى تعمل على الرابط نفسه."""
    st.title("🧠 SMC")
    with st.sidebar:
        capital = st.number_input("رأس المال ($)", min_value=100.0, value=10_000.0, step=500.0)
        risk_pct = st.number_input("المخاطرة لكل صفقة (%)", min_value=0.1, max_value=5.0, value=0.5, step=0.1)
        st.caption(f"أقصى حجم للصفقة {sw.MAX_POSITION * 100:.0f}% من رأس المال. رأس المال لا يُحفظ في السجل.")
    events = read_events()
    trades = build_trades(events)
    save_bar()
    if "go" in st.session_state:  # الانتقال بعد تسجيل صفقة
        st.session_state["page"] = st.session_state.pop("go")
    page = st.radio("الصفحة", [SCAN, OPEN, LOG], horizontal=True, key="page", label_visibility="collapsed")
    if page == SCAN:
        show_scan(capital, risk_pct)
    elif page == OPEN:
        show_open(trades, capital, risk_pct)
    else:
        show_log(trades, events)


def main():
    st.set_page_config(page_title="SMC", page_icon="🧠", layout="wide")
    st.markdown("<style>.block-container{direction:rtl;text-align:right}</style>", unsafe_allow_html=True)
    body()


if __name__ == "__main__":
    main()
