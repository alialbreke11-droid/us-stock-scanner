"""Automated 24/7 Wolfe-Wave Scanner (7-condition BUY setup) + Telegram Alerts + 60-day CSV Journal.

Features:
- Sends a clearly labeled EARLY WATCH Telegram alert at stage 4/7 (5m sweep) and 5/7 (2m CHoCH)
  for fresh setups in the last 12h (stored as status='WATCH' inside wolfe_trades.csv for dedup).
- Sends a full BUY Telegram alert at stage 7/7 (OB+FVG confirmation, R:R >= 1.5) for fresh setups
  in the last 48h and logs them in wolfe_trades.csv for 60 days (OPEN -> WIN / LOSS).
- Zero extra files needed; no Streamlit or app.py dependency; strictly causal (no lookahead).
"""
import html
import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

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

MINUTES = {"2m": 2, "5m": 5, "15m": 15, "1h": 60}
MIN_RR = 1.5
COST_PCT = 0.05
RETENTION_DAYS = 60
EARLY_WATCH_STAGES = (4, 5)
CSV_PATH = Path("wolfe_trades.csv")
CSV_COLS = [
    "id",
    "symbol",
    "signal_time",
    "stage",
    "entry",
    "stop",
    "target",
    "rr",
    "status",
    "exit_time",
    "exit_price",
    "R",
    "alerted",
]

TG_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TG_CHAT = os.getenv("TELEGRAM_CHAT_ID", "").strip()


def get_symbols():
    def_list = [
        s.strip().upper()
        for s in DEFAULT_SYMBOLS.split(",")
        if s.strip() and s.strip().upper() not in ("SPX", "NDX")
    ]
    str_list = [s.strip().upper() for s in STRONG_UNIVERSE.split(",") if s.strip()]
    return tuple(dict.fromkeys(def_list + str_list))


def send_telegram(text_html):
    if not TG_TOKEN or not TG_CHAT:
        print("[TG SKIP] TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID missing.")
        return False
    url = f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage"
    try:
        r = requests.post(
            url,
            json={
                "chat_id": TG_CHAT,
                "text": "📺 <b>شاشة: موجة الذيب</b>\n" + text_html,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=15,
        )
        if r.status_code != 200:
            print(f"[TG ERR] HTTP {r.status_code}: {r.text[:300]}")
            return False
        return True
    except Exception as exc:
        print(f"[TG ERR] {exc}")
        return False


def bar_end(df, tf):
    return df.index + pd.Timedelta(minutes=MINUTES[tf])


def _to_utc(df):
    out = df.copy()
    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
    else:
        out.index = out.index.tz_convert("UTC")
    return out


def fractals(df, k):
    h, l = df["High"].to_numpy(), df["Low"].to_numpy()
    for i in range(k, len(df) - k):
        if h[i] == h[i - k:i + k + 1].max():
            yield i, float(h[i]), "H"
        if l[i] == l[i - k:i + k + 1].min():
            yield i, float(l[i]), "L"


def add_pivot(out, point):
    if out and out[-1][2] == point[2]:
        better = point[1] >= out[-1][1] if point[2] == "H" else point[1] <= out[-1][1]
        if better:
            out[-1] = point
    else:
        out.append(point)


def causal_fractals(df, k, kind):
    return [(idx + k, idx, price) for idx, price, side in fractals(df, k) if side == kind]


def line(a, b, x):
    return a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0])


def wolfe_candidates(m15, k=3):
    low, high = m15["Low"].to_numpy(), m15["High"].to_numpy()
    out, piv, seen = [], [], set()
    for point in fractals(m15, k):
        add_pivot(piv, point)
        if len(piv) < 4 or piv[-1][2] != "H":
            continue
        p = list(piv[-4:])
        end = point[0] + k + 1
        p1, p2, p3, p4 = p
        if p1[2] != "L" or p4[0] in seen:
            continue
        falling = p3[1] < p1[1] and p1[1] < p4[1] < p2[1]
        converging = (p4[1] - p2[1]) / (p4[0] - p2[0]) < (p3[1] - p1[1]) / (p3[0] - p1[0])
        if not (falling and converging):
            continue
        seen.add(p4[0])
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


def find_setups(m15, m5, m2, market, min_rr=MIN_RR):
    """Return setups that reached stage 4, 5 (early watch) or stage 7 (completed)."""
    if min(len(m15), len(m5), len(m2)) < 100 or len(market) < 60:
        return []
    ema = market["Close"].ewm(span=50, adjust=False).mean()
    up = (market["Close"] > ema) & (ema > ema.shift(5))
    up_times = bar_end(market, "1h")
    end15, end5, end2 = bar_end(m15, "15m"), bar_end(m5, "5m"), bar_end(m2, "2m")
    low5, close5 = m5["Low"].to_numpy(), m5["Close"].to_numpy()
    o, h, l, c = (m2[x].to_numpy() for x in ["Open", "High", "Low", "Close"])
    swings5_low = causal_fractals(m5, 3, "L")
    swings2_high = causal_fractals(m2, 3, "H")
    found = []

    for w in wolfe_candidates(m15):
        p1, p2, p3, p4 = w["p"]
        t4 = end15[w["known"]]
        k = up_times.searchsorted(t4, side="right") - 1
        if k < 50 or not bool(up.iloc[k]):
            continue

        start5 = m5.index.searchsorted(t4)
        sweep = None
        for i in range(start5, min(start5 + 150, len(m5))):
            x = m15.index.searchsorted(m5.index[i], side="right") - 1
            if low5[i] <= w["wave0"]:
                break
            if low5[i] >= p3[1] or low5[i] > line(p1, p3, x):
                continue
            depth = (w["wave1"] - low5[i]) / (w["wave1"] - w["wave0"])
            if depth < 0.382:
                continue
            earlier = [v for conf, j, v in swings5_low if conf < i and j > i - 60]
            if earlier and low5[i] < earlier[-1] < close5[i]:
                sweep = i
                break
        if sweep is None:
            continue

        # Record stage 4 (5m liquidity sweep complete)
        a = m2.index.searchsorted(m5.index[sweep])
        b = m2.index.searchsorted(end5[sweep])
        stop_est = float(np.argmin(l[a:b]) * 0 + np.min(l[a:b])) if a < b else float(low5[sweep])
        found.append({
            "stage": 4,
            "signal_time": end5[sweep],
            "entry": round(float(close5[sweep]), 4),
            "stop": round(stop_est, 4),
            "target": "",
            "rr": "",
        })
        if a >= b:
            continue

        bottom = a + int(np.argmin(l[a:b]))
        stop = float(l[bottom])

        choch = None
        for i in range(bottom + 1, min(bottom + 60, len(m2))):
            if l[i] < stop:
                break
            before = [
                v for conf, j, v in swings2_high if j < bottom and conf < i and j > bottom - 80
            ]
            if before and c[i] > before[-1]:
                choch = i
                break
        if choch is None:
            continue

        # Record stage 5 (2m CHoCH / MSS complete)
        found.append({
            "stage": 5,
            "signal_time": end2[choch],
            "entry": round(float(c[choch]), 4),
            "stop": round(stop, 4),
            "target": "",
            "rr": "",
        })

        block = next(
            (j for j in range(choch - 1, max(bottom - 5, 0), -1) if c[j] < o[j]),
            None,
        )
        gap = next(
            (j for j in range(choch, bottom + 1, -1) if l[j] > h[j - 2]),
            None,
        )
        if block is None or gap is None:
            continue
        zone_low = float(l[block])
        zone_high = float(max(h[block], l[gap]))

        for i in range(max(choch, gap) + 1, min(choch + 60, len(m2))):
            if l[i] < stop:
                break
            if l[i] <= zone_high and c[i] > o[i] and c[i] > zone_low:
                x = m15.index.searchsorted(m2.index[i], side="right") - 1
                target = float(line(p1, p4, x))
                entry = float(c[i])
                if target > entry > stop:
                    rr = (target - entry) / (entry - stop)
                    if rr >= min_rr:
                        found.append({
                            "stage": 7,
                            "signal_time": end2[i],
                            "entry": round(entry, 4),
                            "stop": round(stop, 4),
                            "target": round(target, 4),
                            "rr": round(rr, 2),
                        })
                break
    return found


def load_journal(path=CSV_PATH):
    if not path.exists():
        return pd.DataFrame(columns=CSV_COLS)
    try:
        df = pd.read_csv(path)
        for col in CSV_COLS:
            if col not in df.columns:
                df[col] = 7 if col == "stage" else ""
        return df[CSV_COLS]
    except Exception:
        return pd.DataFrame(columns=CSV_COLS)


def prune_60d(df, now=None):
    if df.empty:
        return df
    now = now or pd.Timestamp.now(tz="UTC")
    cutoff = now - pd.Timedelta(days=RETENTION_DAYS)
    ts = pd.to_datetime(df["signal_time"], utc=True, errors="coerce")
    return df[ts >= cutoff].copy().reset_index(drop=True)


def resolve_open_trades(df, frames_m2, cost_pct=COST_PCT):
    if df.empty:
        return df, 0
    closed_count = 0
    for idx, row in df.iterrows():
        if str(row["status"]) != "OPEN":
            continue
        sym = str(row["symbol"])
        m2 = frames_m2.get(sym)
        if m2 is None or m2.empty:
            continue
        sig_ts = pd.to_datetime(row["signal_time"], utc=True, errors="coerce")
        if pd.isna(sig_ts):
            continue
        after = m2[m2.index >= sig_ts]
        if after.empty:
            continue
        entry = float(row["entry"])
        stop = float(row["stop"])
        target = float(row["target"])
        risk = entry - stop
        if risk <= 0:
            continue
        o, h, l = (after[col].to_numpy() for col in ("Open", "High", "Low"))
        for i in range(len(after)):
            if l[i] <= stop:
                exit_px = float(min(o[i], stop))
                status = "LOSS"
            elif h[i] >= target:
                exit_px = float(target)
                status = "WIN"
            else:
                continue
            gain = exit_px - entry - (entry + exit_px) * cost_pct / 100
            df.at[idx, "status"] = status
            df.at[idx, "exit_time"] = after.index[i].isoformat()
            df.at[idx, "exit_price"] = round(exit_px, 4)
            df.at[idx, "R"] = round(gain / risk, 2)
            closed_count += 1
            break
    return df, closed_count


def load_batch(symbols, interval, period="60d"):
    if not symbols:
        return {}
    raw = yf.download(
        list(symbols),
        period=period,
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
            df = df[bar_end(df, interval) <= now]
            if not df.empty:
                out[s] = df
        except Exception:
            continue
    return out


def format_alert_html(sym, rec):
    sig_ts = pd.to_datetime(rec["signal_time"], utc=True).tz_convert("Asia/Riyadh")
    tv_url = f"https://www.tradingview.com/chart/?symbol={html.escape(sym)}&amp;interval=15"
    stage = int(rec["stage"])
    if stage == 7:
        dist_pct = (rec["entry"] - rec["stop"]) / rec["entry"] * 100
        return (
            f"🐺 <b>موجة ذيب مكتملة (7/7) — شراء BUY</b>\n"
            f"السهم: <b>{html.escape(sym)}</b>\n"
            f"الدخول (إغلاق التأكيد): <b>{rec['entry']:.2f}</b>\n"
            f"وقف الخسارة: <b>{rec['stop']:.2f}</b> ({dist_pct:.2f}%)\n"
            f"الهدف (EPA 1-4): <b>{rec['target']:.2f}</b>\n"
            f"العائد/المخاطرة: <b>{rec['rr']:.2f}R</b>\n"
            f"الوقت: {sig_ts:%Y-%m-%d %H:%M} بتوقيت الرياض\n"
            f"<a href='{tv_url}'>فتح الشارت على TradingView</a>"
        )
    stage_label = "سحب سيولة 5M مكتمل" if stage == 4 else "CHoCH / MSS 2M مكتمل"
    return (
        f"👀 <b>متابعة مبكرة — موجة ذيب ({stage}/7)</b>\n"
        f"السهم: <b>{html.escape(sym)}</b>\n"
        f"المرحلة: <b>{stage_label}</b>\n"
        f"السعر الحالي: <b>{rec['entry']:.2f}</b> | قاع النقطة 5: <b>{rec['stop']:.2f}</b>\n"
        f"⚠️ ليست إشارة دخول بعد — انتظر تأكيد <b>OB + FVG (7/7)</b>\n"
        f"الوقت: {sig_ts:%Y-%m-%d %H:%M} بتوقيت الرياض\n"
        f"<a href='{tv_url}'>مراقبة الشارت على TradingView</a>"
    )


def main():
    symbols = get_symbols()
    now = pd.Timestamp.now(tz="UTC")
    df = prune_60d(load_journal(), now=now)
    existing_ids = set(df["id"].astype(str).tolist())

    market = load_batch(("SPY",), "1h").get("SPY")
    if market is None or market.empty:
        print("[ERR] Failed to load SPY 1h market data.")
        return

    frames = {tf: load_batch(symbols, tf) for tf in ("15m", "5m", "2m")}
    df, newly_closed = resolve_open_trades(df, frames["2m"])

    new_rows = []
    entry_cutoff = now - pd.Timedelta(hours=48)
    watch_cutoff = now - pd.Timedelta(hours=12)

    for sym in symbols:
        if any(sym not in frames[tf] or frames[tf][sym].empty for tf in frames):
            continue
        m15, m5, m2 = (frames[tf][sym] for tf in ("15m", "5m", "2m"))
        setups = find_setups(m15, m5, m2, market, min_rr=MIN_RR)
        for s in setups:
            stage = int(s["stage"])
            sig_iso = s["signal_time"].isoformat()
            # Keep backward compatibility with earlier stage-7 IDs
            uid = f"{sym}|{sig_iso}" if stage == 7 else f"{sym}|W{stage}|{sig_iso}"
            if uid in existing_ids:
                continue
            # Only log fresh early-watch alerts (avoid filling CSV with old 4/5 stages)
            if stage in EARLY_WATCH_STAGES and s["signal_time"] < watch_cutoff:
                continue
            existing_ids.add(uid)

            is_fresh = s["signal_time"] >= (entry_cutoff if stage == 7 else watch_cutoff)
            alerted = "no"
            if is_fresh:
                sent = send_telegram(format_alert_html(sym, s))
                alerted = "yes" if sent else "err"

            new_rows.append({
                "id": uid,
                "symbol": sym,
                "signal_time": sig_iso,
                "stage": stage,
                "entry": s["entry"],
                "stop": s["stop"],
                "target": s["target"],
                "rr": s["rr"],
                "status": "OPEN" if stage == 7 else "WATCH",
                "exit_time": "",
                "exit_price": "",
                "R": "",
                "alerted": alerted,
            })

    if new_rows:
        df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
        df, closed_new = resolve_open_trades(df, frames["2m"])
        newly_closed += closed_new

    df = prune_60d(df, now=now)
    df = df.sort_values("signal_time", ascending=False).reset_index(drop=True)
    df.to_csv(CSV_PATH, index=False)
    n_watch = sum(1 for r in new_rows if r["status"] == "WATCH")
    n_full = sum(1 for r in new_rows if r["status"] == "OPEN")
    print(
        f"[DONE] symbols={len(symbols)} new_7={n_full} new_watch={n_watch} "
        f"closed_now={newly_closed} total_rows={len(df)}"
    )


if __name__ == "__main__":
    main()
