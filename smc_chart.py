"""شارت التنقية اليدوية: شموع مع منطقة الـOB ومستوى كسر الهيكل، وأداة تحديد منطقتك باللمس. وشارت TradingView للرسم."""
import json

import streamlit.components.v1 as components


def safe(data):
    return json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")


def zone_html(d, z, lines, bars=160):
    """d: شموع مرتبة. z: المنطقة أو None. lines: [(السعر، الاسم، اللون)]."""
    view = d.tail(bars)
    times = [int(t.timestamp()) for t in view.index]  # الوقت بتوقيت نيويورك كما هو
    candles = [{"time": t, "open": float(o), "high": float(h), "low": float(lo), "close": float(c)}
               for t, o, h, lo, c in zip(times, view["Open"], view["High"], view["Low"], view["Close"])]
    box = None
    if z:
        start = int(z["date"].timestamp())
        inside = [t for t in times if t >= start] or times[-1:]
        box = {"low": float(z["low"]), "high": float(z["high"]), "times": inside}
        lines = lines + [(float(z["level"]), z["kind"], "#dc2626")]
    data = {"candles": candles, "box": box, "digits": 4 if candles[-1]["close"] < 1 else 2,
            "lines": [{"price": float(p), "title": name, "color": color} for p, name, color in lines]}
    return TEMPLATE.replace("__DATA__", safe(data))


TEMPLATE = """<div dir="rtl" style="font-family:sans-serif;font-size:14px;margin-bottom:6px">
<button id="mark" style="padding:8px 14px;border-radius:8px;border:1px solid #94a3b8;background:#fff">✏️ حدد منطقتك</button>
<span id="out" style="margin-right:8px"></span></div>
<div id="c" style="height:420px"></div>
<script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
<script>
const d = __DATA__;
const step = Math.pow(10, -d.digits);
const chart = LightweightCharts.createChart(document.getElementById("c"), {autoSize: true,
  layout: {background: {color: "#ffffff"}, textColor: "#334155"},
  grid: {vertLines: {color: "#f1f5f9"}, horzLines: {color: "#f1f5f9"}},
  timeScale: {timeVisible: true, secondsVisible: false}});
const format = {type: "price", precision: d.digits, minMove: step};
if (d.box) {
  const zone = chart.addBaselineSeries({baseValue: {type: "price", price: d.box.low}, priceFormat: format,
    topFillColor1: "rgba(59,130,246,0.22)", topFillColor2: "rgba(59,130,246,0.22)", topLineColor: "#3b82f6",
    lineWidth: 1, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false});
  zone.setData(d.box.times.map(t => ({time: t, value: d.box.high})));
}
const series = chart.addCandlestickSeries({priceFormat: format, upColor: "#86b98a", downColor: "#8b8d98",
  borderVisible: false, wickUpColor: "#86b98a", wickDownColor: "#8b8d98"});
series.setData(d.candles);
if (d.box) {
  series.createPriceLine({price: d.box.high, color: "#3b82f6", lineWidth: 1, title: "أعلى OB"});
  series.createPriceLine({price: d.box.low, color: "#3b82f6", lineWidth: 1, title: "أسفل OB"});
}
d.lines.forEach(l => series.createPriceLine({price: l.price, color: l.color, lineWidth: 1, lineStyle: 2, title: l.title}));
chart.timeScale().fitContent();

// لمستان: أعلى المنطقة وأسفلها. اللمسة الثالثة تبدأ من جديد
const button = document.getElementById("mark"), out = document.getElementById("out");
let active = false, mine = [];
const clear = () => { mine.forEach(m => series.removePriceLine(m.line)); mine = []; out.textContent = ""; };
button.onclick = () => {
  active = !active;
  button.style.background = active ? "#fde68a" : "#fff";
  if (active) { clear(); out.textContent = "المس أعلى المنطقة ثم أسفلها"; }
};
chart.subscribeClick(e => {
  if (!active || !e.point) return;
  const price = series.coordinateToPrice(e.point.y);
  if (price === null || price <= 0) return;
  if (mine.length === 2) clear();
  mine.push({price: price, line: series.createPriceLine({price: price, color: "#d97706", lineWidth: 2, title: "منطقتي"})});
  if (mine.length === 2) {
    const a = Math.max(mine[0].price, mine[1].price), b = Math.min(mine[0].price, mine[1].price);
    out.textContent = "منطقتك: " + b.toFixed(d.digits) + " – " + a.toFixed(d.digits) +
      " (" + ((a - b) / b * 100).toFixed(1) + "%)";
  } else out.textContent = "الآن الحد الثاني";
});
</script>"""


def tradingview_html(symbol, interval):
    """شارت TradingView الرسمي مع أدوات الرسم."""
    config = {"autosize": True, "symbol": symbol, "interval": interval, "timezone": "America/New_York",
              "theme": "light", "style": "1", "locale": "ar_AE", "hide_side_toolbar": False,
              "allow_symbol_change": False, "withdateranges": True}
    return ('<div class="tradingview-widget-container" style="height:600px;width:100%">'
            '<div class="tradingview-widget-container__widget" style="height:100%;width:100%"></div>'
            '<script type="text/javascript" src="https://s3.tradingview.com/external-embedding/embed-widget-advanced-chart.js" async>'
            + safe(config) + "</script></div>")


def show(html, height):
    components.html(html, height=height)
