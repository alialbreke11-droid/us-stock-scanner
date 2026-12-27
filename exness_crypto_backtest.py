import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

# ==============================================================================
# محرك الاختبار التاريخي الموحّد (Exness 1H | CARLOS TERMINAL | CARLOS SWING)
# يعمل عبر متغير البيئة BACKTEST_STRATEGY أو معامل سطر الأوامر:
#   exness  -> استراتيجية Exness 1H Crypto & Gold v2 (الافتراضي)
#   unicorn -> استراتيجية CARLOS TERMINAL (Unicorn 15m/4h)
#   exness_unicorn -> نموذج Unicorn (15m/4h) على عملات Exness الـ 13
#   swing   -> استراتيجية CARLOS SWING v2 المحسّنة (SMC 4H/1D)
#   all     -> تشغيل الاستراتيجيات الأربع وإرسال تقرير مقارن
# ==============================================================================
DAYS_BACK = int(os.environ.get("BACKTEST_DAYS", "365") or "365")
STRATEGY = (
    sys.argv[1].strip().lower()
    if len(sys.argv) > 1
    else os.environ.get("BACKTEST_STRATEGY", "exness").strip().lower()
)

# ---------- 1) إعدادات Exness 1H v2 ----------
EXNESS_SYMBOLS_MAP = {
    "BTCUSDm": {"binance": "BTCUSDT", "is_gold": False, "spread_buf_pct": 0.05},
    "ETHUSDm": {"binance": "ETHUSDT", "is_gold": False, "spread_buf_pct": 0.08},
    "SOLUSDm": {"binance": "SOLUSDT", "is_gold": False, "spread_buf_pct": 0.15},
    "BNBUSDm": {"binance": "BNBUSDT", "is_gold": False, "spread_buf_pct": 0.12},
    "XRPUSDm": {"binance": "XRPUSDT", "is_gold": False, "spread_buf_pct": 0.15},
    "DOGEUSDm": {"binance": "DOGEUSDT", "is_gold": False, "spread_buf_pct": 0.18},
    "ADAUSDm": {"binance": "ADAUSDT", "is_gold": False, "spread_buf_pct": 0.18},
    "LINKUSDm": {"binance": "LINKUSDT", "is_gold": False, "spread_buf_pct": 0.15},
    "DOTUSDm": {"binance": "DOTUSDT", "is_gold": False, "spread_buf_pct": 0.18},
    "UNIUSDm": {"binance": "UNIUSDT", "is_gold": False, "spread_buf_pct": 0.18},
    "FILUSDm": {"binance": "FILUSDT", "is_gold": False, "spread_buf_pct": 0.18},
    "HBARUSDm": {"binance": "HBARUSDT", "is_gold": False, "spread_buf_pct": 0.20},
    "XAUUSDm": {"binance": "PAXGUSDT", "is_gold": True, "spread_buf_pct": 0.04},
}
EXNESS_MIN_SCORE = 7
EXNESS_MIN_RR_TP2 = 1.8
EXNESS_SL_COOLDOWN_HOURS = 12
EXNESS_PENDING_EXPIRE_HOURS = 18
EXNESS_DAILY_LOSS_CAP_R = -2.0

# ---------- 2) قوائم CARLOS TERMINAL و CARLOS SWING ----------
UNICORN_WATCHLIST = [
    "SPX", "NDX", "SPY", "QQQ", "NVDA", "AAPL", "TSLA", "MSFT", "AMZN", "META",
    "GOOGL", "CRWD", "RDDT", "XOM", "ARM", "FSLR", "ANET", "AVGO", "LOW", "SBUX",
    "DLTR", "CVX", "SPCX", "ADBE", "SNDX", "MRVL", "KLAC", "AEM", "ZM", "NUE",
    "APD", "QCOM", "SHOP", "ABNB", "LYFT", "SNOW", "DOCU", "CSCO", "INTC", "AMD",
    "ES=F", "NQ=F", "CL=F", "YM=F", "GC=F", "BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD",
]
UNICORN_MIN_SCORE = 65
UNICORN_SL_COOLDOWN_HOURS = 12

SWING_WATCHLIST = [
    "SPX", "NDX", "SPY", "QQQ",
    "NVDA", "AAPL", "TSLA", "MSFT", "AMZN", "META", "GOOGL", "CRWD", "RDDT",
    "XOM", "ARM", "FSLR", "ANET", "AVGO", "LOW", "SBUX", "DLTR", "CVX",
    "SPCX", "ADBE", "SNDX", "MRVL", "KLAC", "AEM", "ZM", "NUE", "APD",
    "QCOM", "SHOP", "ABNB", "LYFT", "SNOW", "DOCU", "CSCO", "INTC",
]
SWING_SL_ATR_MULT = 0.60
SWING_SL_COOLDOWN_HOURS = 48

BINANCE_BASES = ["https://data-api.binance.vision", "https://api.binance.com"]


# ==============================================================================
# أدوات مشتركة: Telegram + جلب البيانات + التقارير
# ==============================================================================
def send_telegram(text: str) -> bool:
    tok = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    cid = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not tok or not cid:
        return False
    url = f"https://api.telegram.org/bot{tok}/sendMessage"
    payload = json.dumps({"chat_id": cid, "text": text, "parse_mode": "HTML"}).encode("utf-8")
    try:
        req = urllib.request.Request(
            url,
            data=payload,
            method="POST",
            headers={"Content-Type": "application/json", "User-Agent": "CARLOS-UNIFIED-BACKTEST"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status == 200
    except urllib.error.HTTPError as e:
        try:
            print(f"[TG ERR] {e.code}: {e.read().decode('utf-8', errors='ignore')}")
        except Exception:
            print(f"[TG ERR] {e.code}")
        return False
    except Exception as e:
        print(f"[TG ERR] {type(e).__name__}: {e}")
        return False


def _is_crypto(sym: str) -> bool:
    s = sym.upper().strip()
    return s.endswith("-USD") and "=" not in s


def _is_us_equity(sym: str) -> bool:
    s = sym.upper().strip()
    return not (s.endswith("-USD") or "=" in s or s.startswith("^") or s in ("SPX", "NDX"))


def _map_yf_symbol(sym: str) -> str:
    s = sym.upper().strip()
    if s in ("SPX", "^SPX"):
        return "^GSPC"
    if s in ("NDX", "^NDX"):
        return "^NDX"
    return sym


def fetch_binance_history(binance_sym: str, interval: str = "1h", days: int = 365) -> pd.DataFrame:
    step_ms = 900_000 if interval == "15m" else (14_400_000 if interval == "4h" else 3_600_000)
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = int((datetime.now(timezone.utc) - timedelta(days=days + 30)).timestamp() * 1000)
    all_rows = []
    cur_start = start_ms

    while cur_start < end_ms:
        chunk = None
        for base in BINANCE_BASES:
            url = (
                f"{base}/api/v3/klines?symbol={binance_sym}&interval={interval}"
                f"&startTime={cur_start}&endTime={end_ms}&limit=1000"
            )
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "CARLOS-BACKTEST/2.0"})
                with urllib.request.urlopen(req, timeout=12) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                if isinstance(data, list) and data:
                    chunk = data
                    break
            except Exception:
                continue
        if not chunk:
            break
        all_rows.extend(chunk)
        last_open = int(chunk[-1][0])
        if last_open <= cur_start:
            break
        cur_start = last_open + step_ms
        if len(chunk) < 1000:
            break
        time.sleep(0.06)

    if not all_rows:
        return pd.DataFrame()
    df = pd.DataFrame(
        all_rows,
        columns=[
            "open_time", "Open", "High", "Low", "Close", "Volume",
            "close_time", "qav", "trades", "tbbav", "tbqav", "ignore",
        ],
    )
    df.index = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for col in ("Open", "High", "Low", "Close", "Volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    return df[~df.index.duplicated(keep="last")].sort_index(ascending=True)


def fetch_alpaca_history(symbol: str, interval: str = "15m", days: int = 120) -> pd.DataFrame:
    key = os.environ.get("ALPACA_API_KEY", "").strip()
    sec = os.environ.get("ALPACA_SECRET_KEY", "").strip()
    if not key or not sec:
        return pd.DataFrame()
    tf_map = {"15m": "15Min", "1h": "1Hour", "4h": "4Hour", "1d": "1Day"}
    a_tf = tf_map.get(interval)
    if not a_tf:
        return pd.DataFrame()
    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=days + 15)
    start_iso = start_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    end_iso = end_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    all_bars = []
    page_token = None
    for _ in range(10):
        url = (
            f"https://data.alpaca.markets/v2/stocks/{symbol.upper().strip()}/bars"
            f"?timeframe={a_tf}&start={start_iso}&end={end_iso}&limit=10000&feed=iex&adjustment=raw"
        )
        if page_token:
            url += f"&page_token={page_token}"
        try:
            req = urllib.request.Request(
                url,
                headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec, "User-Agent": "CARLOS-BACKTEST/2.0"},
            )
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            bars = data.get("bars") or []
            all_bars.extend(bars)
            page_token = data.get("next_page_token")
            if not page_token or not bars:
                break
        except Exception:
            break
    if not all_bars:
        return pd.DataFrame()
    df = pd.DataFrame(all_bars)
    df.index = pd.to_datetime(df["t"], utc=True)
    df = df.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
    for col in ("Open", "High", "Low", "Close", "Volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    return df[~df.index.duplicated(keep="last")].sort_index(ascending=True)


def fetch_yf_history(symbol: str, interval: str = "1h", days: int = 365) -> pd.DataFrame:
    try:
        import yfinance as yf
    except Exception:
        return pd.DataFrame()
    yf_sym = _map_yf_symbol(symbol)
    if interval == "15m":
        yf_int = "15m"
        per = f"{min(max(days, 10), 59)}d"
    elif interval in ("1h", "4h"):
        yf_int = "1h"
        per = f"{min(max(days + 45, 60), 720)}d"
    else:
        yf_int = "1d"
        per = f"{min(max(days + 220, 260), 1800)}d"
    try:
        df = yf.download(yf_sym, period=per, interval=yf_int, progress=False, auto_adjust=False, threads=False, timeout=12)
        if df is None or df.empty:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().sort_index(ascending=True)
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        else:
            df.index = df.index.tz_convert("UTC")
        if interval == "4h" and not df.empty:
            df = df.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
        return df[~df.index.duplicated(keep="last")].sort_index(ascending=True)
    except Exception:
        return pd.DataFrame()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def atr_series(df: pd.DataFrame, n: int = 14) -> pd.Series:
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift(1)).abs()
    lc = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=1).mean()


def rsi_series(s: pd.Series, n: int = 14) -> pd.Series:
    delta = s.diff()
    gain = delta.clip(lower=0).rolling(n).mean()
    loss = (-delta.clip(upper=0)).rolling(n).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def summarize_and_report(
    title: str,
    subtitle: str,
    all_trades: list[dict],
    csv_path: str,
    json_path: str,
    days_label: int,
    send_tg: bool = True,
) -> dict | None:
    if not all_trades:
        msg = f"📊 <b>{title}</b>\nلم تتولّد أي صفقات مغلقة خلال الفترة المحددة ({days_label} يوم)."
        print(msg)
        if send_tg:
            send_telegram(msg)
        return None

    out_df = pd.DataFrame(all_trades)
    drop_cols = [c for c in ("open_ts", "risk") if c in out_df.columns]
    if drop_cols:
        out_df = out_df.drop(columns=drop_cols)
    out_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    tot = len(out_df)
    wins = int((out_df["r_multiple"] > 0).sum())
    losses = int((out_df["r_multiple"] < 0).sum())
    wr = wins / tot * 100.0
    net_r = float(out_df["r_multiple"].sum())
    avg_r = float(out_df["r_multiple"].mean())
    gross_win = float(out_df.loc[out_df["r_multiple"] > 0, "r_multiple"].sum())
    gross_loss = abs(float(out_df.loc[out_df["r_multiple"] < 0, "r_multiple"].sum()))
    pf = (gross_win / gross_loss) if gross_loss > 0 else 99.0
    eq = out_df.sort_values("close_time")["r_multiple"].cumsum()
    dd = float((eq - eq.cummax()).min())

    by_dir = out_df.groupby("direction")["r_multiple"].agg(["count", "sum", lambda s: (s > 0).mean() * 100.0]).reset_index()
    by_sym = out_df.groupby("symbol")["r_multiple"].agg(["count", "sum", lambda s: (s > 0).mean() * 100.0]).reset_index()
    by_sym.columns = ["symbol", "trades", "net_r", "wr"]
    by_sym = by_sym.sort_values("net_r", ascending=False)

    summary = {
        "strategy": title,
        "days": days_label,
        "total_trades": tot,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round(wr, 1),
        "net_r": round(net_r, 2),
        "avg_r": round(avg_r, 3),
        "profit_factor": round(pf, 2),
        "max_drawdown_r": round(dd, 2),
        "top_symbols": by_sym.head(5).to_dict(orient="records"),
        "worst_symbols": by_sym.tail(3).to_dict(orient="records"),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    lines = [
        f"📊 <b>نتائج الاختبار التاريخي (آخر {days_label} يوم)</b>",
        f"{title} — {subtitle}",
        "",
        f"• إجمالي الصفقات المغلقة: <b>{tot}</b> ({wins} رابحة / {losses} خاسرة)",
        f"• نسبة النجاح (Win Rate): <b>{wr:.1f}%</b>",
        f"• صافي العائد: <b>{net_r:+.2f}R</b> (متوسط <b>{avg_r:+.2f}R</b>/صفقة)",
        f"• معامل الربحية (Profit Factor): <b>{pf:.2f}</b>",
        f"• أقصى تراجع (Max Drawdown): <b>{dd:.2f}R</b>",
        "",
        "<b>📈 شراء مقابل بيع:</b>",
    ]
    for _, row in by_dir.iterrows():
        lines.append(f"• {row['direction']}: {int(row['count'])} صفقة | نجاح {row['<lambda_0>']:.1f}% | <b>{row['sum']:+.2f}R</b>")
    lines.append("")
    lines.append("<b>🏆 أفضل 5 رموز:</b>")
    for _, row in by_sym.head(5).iterrows():
        lines.append(f"• {row['symbol']}: {int(row['trades'])} صفقة | نجاح {row['wr']:.1f}% | <b>{row['net_r']:+.2f}R</b>")
    lines.append("")
    lines.append("<b>⚠️ أضعف 3 رموز:</b>")
    for _, row in by_sym.tail(3).iterrows():
        lines.append(f"• {row['symbol']}: {int(row['trades'])} صفقة | نجاح {row['wr']:.1f}% | <b>{row['net_r']:+.2f}R</b>")

    msg = "\n".join(lines)
    print(msg)
    if send_tg:
        send_telegram(msg)
    return summary


# ==============================================================================
# 1) Exness 1H Crypto & Gold v2 Backtest
# ==============================================================================
def _prepare_htf_exness(df_1h: pd.DataFrame) -> pd.DataFrame:
    df = df_1h.copy()
    df["e1_20"] = ema(df["Close"], 20)
    df["e1_50"] = ema(df["Close"], 50)
    df["atr14"] = atr_series(df, 14)
    df["rsi14"] = rsi_series(df["Close"], 14)

    df4 = df[["Open", "High", "Low", "Close", "Volume"]].resample("4h").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
    }).dropna()
    df4["e4_20"] = ema(df4["Close"], 20)
    df4["e4_50"] = ema(df4["Close"], 50)
    df4["h4_max40"] = df4["High"].rolling(40).max()
    df4["l4_min40"] = df4["Low"].rolling(40).min()
    df4_s = df4[["Close", "e4_20", "e4_50", "h4_max40", "l4_min40"]].shift(1)
    df4_s.columns = ["c4", "e4_20", "e4_50", "h4_max40", "l4_min40"]

    df1d = df[["Open", "High", "Low", "Close", "Volume"]].resample("1d").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
    }).dropna()
    df1d["e1d_20"] = ema(df1d["Close"], 20)
    df1d_s = df1d[["Close", "e1d_20"]].shift(1)
    df1d_s.columns = ["c1d", "e1d_20"]

    df = df.join(df4_s, how="left").join(df1d_s, how="left")
    df[["c4", "e4_20", "e4_50", "h4_max40", "l4_min40", "c1d", "e1d_20"]] = (
        df[["c4", "e4_20", "e4_50", "h4_max40", "l4_min40", "c1d", "e1d_20"]].ffill()
    )
    return df


def _bt_exness_symbol(exness_sym: str, df_1h_raw: pd.DataFrame, btc_gate_map: pd.Series, days: int) -> list[dict]:
    if df_1h_raw.empty or len(df_1h_raw) < 400:
        return []
    cfg = EXNESS_SYMBOLS_MAP[exness_sym]
    is_gold = bool(cfg["is_gold"])
    spread_buf_pct = float(cfg["spread_buf_pct"])

    df = _prepare_htf_exness(df_1h_raw)
    df["btc_state"] = btc_gate_map.reindex(df.index, method="ffill").fillna("neutral")

    highs, lows, closes = df["High"].to_numpy(), df["Low"].to_numpy(), df["Close"].to_numpy()
    e1_20, e1_50 = df["e1_20"].to_numpy(), df["e1_50"].to_numpy()
    atrs, rsis = df["atr14"].to_numpy(), df["rsi14"].to_numpy()
    c4s, e4_20, e4_50 = df["c4"].to_numpy(), df["e4_20"].to_numpy(), df["e4_50"].to_numpy()
    h4_max40, l4_min40 = df["h4_max40"].to_numpy(), df["l4_min40"].to_numpy()
    c1ds, e1d_20 = df["c1d"].to_numpy(), df["e1d_20"].to_numpy()
    btc_st, idxs = df["btc_state"].to_numpy(), df.index
    cutoff_dt = idxs[-1] - timedelta(days=days)

    trades, open_trade, seen_zones = [], None, set()
    last_sl_time = {"شراء": None, "بيع": None}
    daily_r = {}

    for i in range(250, len(df)):
        ts, hi, lo, cl = idxs[i], float(highs[i]), float(lows[i]), float(closes[i])
        if open_trade is not None:
            d, en, sl, tp1, tp2, risk = open_trade["direction"], open_trade["entry"], open_trade["stop_loss"], open_trade["target_1"], open_trade["target_2"], open_trade["risk"]
            if open_trade["status"] == "pending":
                if (ts - open_trade["open_ts"]).total_seconds() >= EXNESS_PENDING_EXPIRE_HOURS * 3600:
                    open_trade = None
                elif (d == "شراء" and lo <= en) or (d == "بيع" and hi >= en):
                    open_trade["status"] = "active"
            if open_trade is not None and open_trade["status"] == "active":
                tp1_done = open_trade["tp1_hit"]
                eff_sl = en if tp1_done else sl
                hit_sl = (d == "شراء" and lo <= eff_sl) or (d == "بيع" and hi >= eff_sl)
                hit_tp1 = (d == "شراء" and hi >= tp1) or (d == "بيع" and lo <= tp1)
                hit_tp2 = (d == "شراء" and hi >= tp2) or (d == "بيع" and lo <= tp2)
                if hit_sl:
                    r_mult = 0.75 if tp1_done else -1.0
                    open_trade.update({"close_time": ts.strftime("%Y-%m-%d %H:%M"), "status": "إغلاق على الدخول 🟡" if tp1_done else "وقف خسارة ❌", "r_multiple": round(r_mult, 2)})
                    trades.append(open_trade)
                    if not tp1_done:
                        last_sl_time[d] = ts
                    daily_r[ts.date()] = daily_r.get(ts.date(), 0.0) + r_mult
                    open_trade = None
                else:
                    if not tp1_done and hit_tp1:
                        open_trade["tp1_hit"] = True
                    if hit_tp2:
                        tp2_r = abs(tp2 - en) / risk
                        r_mult = round(0.5 * 1.5 + 0.5 * tp2_r, 2)
                        open_trade.update({"close_time": ts.strftime("%Y-%m-%d %H:%M"), "status": "هدف 2 ✅", "r_multiple": r_mult})
                        trades.append(open_trade)
                        daily_r[ts.date()] = daily_r.get(ts.date(), 0.0) + r_mult
                        open_trade = None
            continue

        if ts < cutoff_dt or daily_r.get(ts.date(), 0.0) <= EXNESS_DAILY_LOSS_CAP_R:
            continue
        c4 = float(c4s[i])
        if not np.isfinite(c4) or not np.isfinite(e4_20[i]) or not np.isfinite(e4_50[i]):
            continue
        if c4 > e4_20[i] and e4_20[i] > e4_50[i]:
            direction = "شراء"
        elif c4 < e4_20[i] and e4_20[i] < e4_50[i]:
            direction = "بيع"
        else:
            continue

        if not np.isfinite(c1ds[i]) or not np.isfinite(e1d_20[i]):
            continue
        if (direction == "شراء" and c1ds[i] <= e1d_20[i]) or (direction == "بيع" and c1ds[i] >= e1d_20[i]):
            continue

        if not is_gold and exness_sym != "BTCUSDm":
            if (direction == "شراء" and btc_st[i] == "bear") or (direction == "بيع" and btc_st[i] == "bull"):
                continue

        lsl = last_sl_time[direction]
        if lsl is not None and (ts - lsl).total_seconds() < EXNESS_SL_COOLDOWN_HOURS * 3600:
            continue

        atr_v = float(atrs[i])
        if not np.isfinite(atr_v) or atr_v <= 0 or (atr_v / cl) * 100.0 < (0.12 if is_gold else 0.35):
            continue
        if (direction == "شراء" and cl < e1_50[i] * 0.992) or (direction == "بيع" and cl > e1_50[i] * 1.008):
            continue

        fvg = None
        for k in range(i, max(2, i - 14), -1):
            if direction == "شراء" and lows[k] > highs[k - 2]:
                fvg = (float(highs[k - 2]), float(lows[k]))
                break
            if direction == "بيع" and highs[k] < lows[k - 2]:
                fvg = (float(highs[k]), float(lows[k - 2]))
                break

        prev_lo, prev_hi = float(lows[i - 22:i - 4].min()), float(highs[i - 22:i - 4].max())
        has_sweep = bool((lows[i - 4:i + 1] < prev_lo).any() and cl > prev_lo) if direction == "شراء" else bool((highs[i - 4:i + 1] > prev_hi).any() and cl < prev_hi)
        if not (fvg or has_sweep):
            continue

        spread_buf = cl * (spread_buf_pct / 100.0)
        if direction == "شراء":
            entry = (fvg[0] + fvg[1]) / 2.0 if fvg and fvg[1] <= cl * 1.006 else min(cl, float(e1_20[i]))
            sl = min(float(lows[i - 13:i + 1].min()), entry - 0.8 * atr_v) - 0.25 * atr_v - spread_buf
            risk = entry - sl
            if risk <= 0 or (risk / entry) * 100.0 > (1.8 if is_gold else 4.5):
                continue
            tp1 = entry + 1.5 * risk
            next_liq = float(h4_max40[i]) if np.isfinite(h4_max40[i]) else entry + 2.5 * risk
            tp2 = max(entry + 2.2 * risk, min(next_liq, entry + 3.5 * risk))
            if (tp2 - entry) / risk < EXNESS_MIN_RR_TP2:
                continue
        else:
            entry = (fvg[0] + fvg[1]) / 2.0 if fvg and fvg[0] >= cl * 0.994 else max(cl, float(e1_20[i]))
            sl = max(float(highs[i - 13:i + 1].max()), entry + 0.8 * atr_v) + 0.25 * atr_v + spread_buf
            risk = sl - entry
            if risk <= 0 or (risk / entry) * 100.0 > (1.8 if is_gold else 4.5):
                continue
            tp1 = entry - 1.5 * risk
            next_liq = float(l4_min40[i]) if np.isfinite(l4_min40[i]) else entry - 2.5 * risk
            tp2 = min(entry - 2.2 * risk, max(next_liq, entry - 3.5 * risk))
            if (entry - tp2) / risk < EXNESS_MIN_RR_TP2:
                continue

        score = 4 + (1 if has_sweep else 0) + (1 if fvg else 0)
        rsi_v = float(rsis[i])
        if (direction == "شراء" and 38 <= rsi_v <= 66) or (direction == "بيع" and 34 <= rsi_v <= 62):
            score += 1
        if score < EXNESS_MIN_SCORE:
            continue

        zkey = f"{exness_sym}|{direction}|Z{round(entry / max(atr_v * 0.6, 1e-6))}"
        if zkey in seen_zones:
            continue
        seen_zones.add(zkey)

        open_trade = {
            "symbol": exness_sym, "direction": direction, "open_time": ts.strftime("%Y-%m-%d %H:%M"),
            "open_ts": ts, "close_time": "", "entry": round(entry, 5), "stop_loss": round(sl, 5),
            "target_1": round(tp1, 5), "target_2": round(tp2, 5), "risk": risk,
            "rr_ratio": round(abs(tp2 - entry) / risk, 2), "score": score,
            "tp1_hit": False, "status": "active" if abs(cl - entry) / entry * 100.0 <= 0.35 else "pending",
            "r_multiple": 0.0,
        }
    return trades


def run_exness_backtest(days: int) -> dict | None:
    print(f"[EXNESS] Fetching BTC history ({days}d)...")
    btc_df = fetch_binance_history("BTCUSDT", interval="1h", days=days)
    if btc_df.empty:
        return None
    btc_prep = _prepare_htf_exness(btc_df)
    btc_state = pd.Series("neutral", index=btc_prep.index)
    btc_state[(btc_prep["c4"] > btc_prep["e4_20"]) & (btc_prep["e4_20"] > btc_prep["e4_50"]) & (btc_prep["Close"] >= btc_prep["e1_50"])] = "bull"
    btc_state[(btc_prep["c4"] < btc_prep["e4_20"]) & (btc_prep["e4_20"] < btc_prep["e4_50"]) & (btc_prep["Close"] <= btc_prep["e1_50"])] = "bear"

    all_trades = []
    for sym, cfg in EXNESS_SYMBOLS_MAP.items():
        print(f"  [EXNESS] {sym}...")
        df_h = btc_df if sym == "BTCUSDm" else fetch_binance_history(cfg["binance"], interval="1h", days=days)
        all_trades.extend(_bt_exness_symbol(sym, df_h, btc_state, days))

    return summarize_and_report(
        "Exness 1H v2 المحسّنة",
        "(1D إلزامي + FVG/Sweep + 7/10 + تهدئة 12س)",
        all_trades,
        "exness_backtest_results.csv",
        "exness_backtest_summary.json",
        days,
    )


# ==============================================================================
# 2) CARLOS TERMINAL — Unicorn 15m/4h Backtest
# ==============================================================================
def _sw_lows(lows: np.ndarray, wing: int = 3) -> list[int]:
    return [i for i in range(wing, len(lows) - wing) if lows[i] == np.min(lows[i - wing:i + wing + 1])]


def _sw_highs(highs: np.ndarray, wing: int = 3) -> list[int]:
    return [i for i in range(wing, len(highs) - wing) if highs[i] == np.max(highs[i - wing:i + wing + 1])]


def _unicorn_htf_ok(htf_sub: pd.DataFrame, price: float, direction: str) -> bool:
    if htf_sub is None or len(htf_sub) < 15:
        return False
    recent = htf_sub.iloc[-30:]
    highs, lows = recent["High"].to_numpy(), recent["Low"].to_numpy()
    for i in range(len(recent) - 1, 2, -1):
        if direction == "شراء" and lows[i] > highs[i - 2]:
            if float(highs[i - 2]) * 0.985 <= price <= float(lows[i]) * 1.02:
                return True
        elif direction == "بيع" and highs[i] < lows[i - 2]:
            if float(highs[i]) * 0.98 <= price <= float(lows[i - 2]) * 1.015:
                return True
    return False


def _detect_unicorn_window(work: pd.DataFrame, htf_sub: pd.DataFrame, direction: str) -> dict | None:
    if len(work) < 40:
        return None
    opens, highs, lows, closes = work["Open"].to_numpy(), work["High"].to_numpy(), work["Low"].to_numpy(), work["Close"].to_numpy()
    n = len(work)
    cur = float(closes[-1])
    sw_l, sw_h = _sw_lows(lows, 3), _sw_highs(highs, 3)

    if direction == "شراء":
        for sw_idx in reversed(sw_l):
            if sw_idx < 6 or sw_idx > n - 8:
                continue
            prev_low = float(lows[sw_idx])
            sweep_idx, sweep_low = None, prev_low
            for j in range(sw_idx + 2, min(n - 4, sw_idx + 30)):
                if lows[j] < prev_low:
                    sweep_idx = j + int(np.argmin(lows[j:min(n - 3, j + 5)]))
                    sweep_low = float(lows[sweep_idx])
                    break
            if sweep_idx is None or sweep_idx - sw_idx < 3:
                continue
            piv_idx = sw_idx + int(np.argmax(highs[sw_idx:sweep_idx]))
            piv_high = float(highs[piv_idx])
            if sweep_idx - piv_idx < 2:
                continue
            mss_idx = next((k for k in range(sweep_idx + 1, min(n - 1, sweep_idx + 20)) if closes[k] > piv_high), None)
            if mss_idx is None:
                continue
            rng = np.maximum(highs[sweep_idx + 1:mss_idx + 1] - lows[sweep_idx + 1:mss_idx + 1], 1e-9)
            body_r = float(np.mean(np.abs(closes[sweep_idx + 1:mss_idx + 1] - opens[sweep_idx + 1:mss_idx + 1]) / rng))
            if body_r < 0.42:
                continue
            brk_idx = next((b for b in range(sweep_idx - 1, piv_idx - 1, -1) if closes[b] > opens[b]), None)
            if brk_idx is None:
                continue
            b_lo, b_hi = float(lows[brk_idx]), float(highs[brk_idx])
            fvg = None
            for f in range(max(2, sweep_idx + 2), min(n, mss_idx + 3)):
                if lows[f] > highs[f - 2]:
                    o_lo, o_hi = max(float(highs[f - 2]), b_lo), min(float(lows[f]), b_hi)
                    if o_lo <= o_hi:
                        fvg = (f, o_lo, o_hi)
                        break
            if fvg is None:
                continue
            f_idx, o_lo, o_hi = fvg
            if (f_idx + 1 < n and np.min(closes[f_idx + 1:]) < b_lo * 0.997) or cur < b_lo * 0.998:
                continue
            bounces, in_z = 0, False
            for t in range(f_idx + 1, n - 1):
                if lows[t] <= o_hi and highs[t] >= o_lo:
                    in_z = True
                elif in_z and closes[t] > o_hi * 1.001:
                    bounces += 1
                    in_z = False
            if bounces >= 1:
                continue
            entry = o_hi
            sl = (min(b_lo, sweep_low) if (entry - sweep_low) <= (entry - b_lo) * 1.35 else b_lo) * 0.9985
            if sl >= entry:
                continue
            risk = entry - sl
            opp = [float(highs[h]) for h in sw_h if h < piv_idx and highs[h] > entry * 1.004]
            t1 = max(min(opp) if opp else float(max(highs[mss_idx], piv_high * 1.005)), entry + 2.0 * risk)
            t2 = max(t1 * 1.015, entry + 3.0 * risk)
            if (f_idx + 1 < n and float(np.max(highs[f_idx + 1:])) >= t1) or abs((cur - o_hi) / entry) * 100 > 5.0:
                continue
            htf_yes = _unicorn_htf_ok(htf_sub, o_lo, "شراء")
            score = min(100, 45 + (20 if body_r >= 0.62 else (14 if body_r >= 0.50 else 8)) + (20 if htf_yes else 0) + 15)
            return {"direction": "شراء", "oz": f"{o_lo:.4f}-{o_hi:.4f}", "entry": entry, "sl": sl, "t1": t1, "t2": t2, "risk": risk, "score": score, "in_zone": o_lo <= cur <= o_hi * 1.003}
    else:
        for sw_idx in reversed(sw_h):
            if sw_idx < 6 or sw_idx > n - 8:
                continue
            prev_high = float(highs[sw_idx])
            sweep_idx, sweep_high = None, prev_high
            for j in range(sw_idx + 2, min(n - 4, sw_idx + 30)):
                if highs[j] > prev_high:
                    sweep_idx = j + int(np.argmax(highs[j:min(n - 3, j + 5)]))
                    sweep_high = float(highs[sweep_idx])
                    break
            if sweep_idx is None or sweep_idx - sw_idx < 3:
                continue
            piv_idx = sw_idx + int(np.argmin(lows[sw_idx:sweep_idx]))
            piv_low = float(lows[piv_idx])
            if sweep_idx - piv_idx < 2:
                continue
            mss_idx = next((k for k in range(sweep_idx + 1, min(n - 1, sweep_idx + 20)) if closes[k] < piv_low), None)
            if mss_idx is None:
                continue
            rng = np.maximum(highs[sweep_idx + 1:mss_idx + 1] - lows[sweep_idx + 1:mss_idx + 1], 1e-9)
            body_r = float(np.mean(np.abs(closes[sweep_idx + 1:mss_idx + 1] - opens[sweep_idx + 1:mss_idx + 1]) / rng))
            if body_r < 0.42:
                continue
            brk_idx = next((b for b in range(sweep_idx - 1, piv_idx - 1, -1) if closes[b] < opens[b]), None)
            if brk_idx is None:
                continue
            b_lo, b_hi = float(lows[brk_idx]), float(highs[brk_idx])
            fvg = None
            for f in range(max(2, sweep_idx + 2), min(n, mss_idx + 3)):
                if highs[f] < lows[f - 2]:
                    o_lo, o_hi = max(float(highs[f]), b_lo), min(float(lows[f - 2]), b_hi)
                    if o_lo <= o_hi:
                        fvg = (f, o_lo, o_hi)
                        break
            if fvg is None:
                continue
            f_idx, o_lo, o_hi = fvg
            if (f_idx + 1 < n and np.max(closes[f_idx + 1:]) > b_hi * 1.003) or cur > b_hi * 1.002:
                continue
            bounces, in_z = 0, False
            for t in range(f_idx + 1, n - 1):
                if lows[t] <= o_hi and highs[t] >= o_lo:
                    in_z = True
                elif in_z and closes[t] < o_lo * 0.999:
                    bounces += 1
                    in_z = False
            if bounces >= 1:
                continue
            entry = o_lo
            sl = (max(b_hi, sweep_high) if (sweep_high - entry) <= (b_hi - entry) * 1.35 else b_hi) * 1.0015
            if sl <= entry:
                continue
            risk = sl - entry
            opp = [float(lows[l]) for l in sw_l if l < piv_idx and lows[l] < entry * 0.996]
            t1 = min(max(opp) if opp else float(min(lows[mss_idx], piv_low * 0.995)), entry - 2.0 * risk)
            t2 = min(t1 * 0.985, entry - 3.0 * risk)
            if (f_idx + 1 < n and float(np.min(lows[f_idx + 1:])) <= t1) or abs((o_lo - cur) / entry) * 100 > 5.0:
                continue
            htf_yes = _unicorn_htf_ok(htf_sub, o_hi, "بيع")
            score = min(100, 45 + (20 if body_r >= 0.62 else (14 if body_r >= 0.50 else 8)) + (20 if htf_yes else 0) + 15)
            return {"direction": "بيع", "oz": f"{o_lo:.4f}-{o_hi:.4f}", "entry": entry, "sl": sl, "t1": t1, "t2": t2, "risk": risk, "score": score, "in_zone": o_lo * 0.997 <= cur <= o_hi}
    return None


def _bt_unicorn_symbol(sym: str, df_15m: pd.DataFrame, days: int) -> list[dict]:
    if df_15m.empty or len(df_15m) < 160:
        return []
    htf_4h = df_15m.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    idxs = df_15m.index
    highs, lows = df_15m["High"].to_numpy(), df_15m["Low"].to_numpy()
    cutoff_dt = idxs[-1] - timedelta(days=days)

    trades, open_trade, seen_zones = [], None, set()
    last_sl_time = {"شراء": None, "بيع": None}

    for i in range(120, len(df_15m)):
        ts, hi, lo = idxs[i], float(highs[i]), float(lows[i])
        if open_trade is not None:
            d, en, sl, t1, risk = open_trade["direction"], open_trade["entry"], open_trade["stop_loss"], open_trade["target_1"], open_trade["risk"]
            if open_trade["status"] == "pending":
                if (ts - open_trade["open_ts"]).total_seconds() >= 36 * 3600:
                    open_trade = None
                elif (d == "شراء" and lo <= en) or (d == "بيع" and hi >= en):
                    open_trade["status"] = "active"
            if open_trade is not None and open_trade["status"] == "active":
                hit_sl = (d == "شراء" and lo <= sl) or (d == "بيع" and hi >= sl)
                hit_t1 = (d == "شراء" and hi >= t1) or (d == "بيع" and lo <= t1)
                if hit_sl:
                    open_trade.update({"close_time": ts.strftime("%Y-%m-%d %H:%M"), "status": "وقف خسارة ❌", "r_multiple": -1.0})
                    trades.append(open_trade)
                    last_sl_time[d] = ts
                    open_trade = None
                elif hit_t1:
                    r_mult = round(abs(t1 - en) / risk, 2)
                    open_trade.update({"close_time": ts.strftime("%Y-%m-%d %H:%M"), "status": "هدف 1 ✅", "r_multiple": r_mult})
                    trades.append(open_trade)
                    open_trade = None
            continue

        if ts < cutoff_dt or i % 2 != 0:
            continue
        htf_sub = htf_4h[htf_4h.index < ts]
        work = df_15m.iloc[i - 120:i + 1]
        for d in ("شراء", "بيع"):
            lsl = last_sl_time[d]
            if lsl is not None and (ts - lsl).total_seconds() < UNICORN_SL_COOLDOWN_HOURS * 3600:
                continue
            r = _detect_unicorn_window(work, htf_sub, d)
            if r and r["score"] >= UNICORN_MIN_SCORE:
                zkey = f"{sym}|{d}|{r['oz']}"
                if zkey in seen_zones:
                    continue
                seen_zones.add(zkey)
                open_trade = {
                    "symbol": sym, "direction": d, "open_time": ts.strftime("%Y-%m-%d %H:%M"),
                    "open_ts": ts, "close_time": "", "entry": round(r["entry"], 4), "stop_loss": round(r["sl"], 4),
                    "target_1": round(r["t1"], 4), "target_2": round(r["t2"], 4), "risk": r["risk"],
                    "rr_ratio": round(abs(r["t1"] - r["entry"]) / r["risk"], 2), "score": r["score"],
                    "status": "active" if r["in_zone"] else "pending", "r_multiple": 0.0,
                }
                break
    return trades


def run_unicorn_backtest(days: int) -> dict | None:
    eff_days = min(days, 180)
    print(f"[UNICORN] Backtesting {len(UNICORN_WATCHLIST)} symbols ({eff_days}d max on 15m)...")
    all_trades = []
    for sym in UNICORN_WATCHLIST:
        if _is_crypto(sym):
            df_15m = fetch_binance_history(sym.replace("-USD", "USDT"), interval="15m", days=min(eff_days, 90))
        elif _is_us_equity(sym):
            df_15m = fetch_alpaca_history(sym, interval="15m", days=eff_days)
            if df_15m.empty:
                df_15m = fetch_yf_history(sym, interval="15m", days=min(eff_days, 59))
        else:
            df_15m = fetch_yf_history(sym, interval="15m", days=min(eff_days, 59))
        if df_15m.empty:
            continue
        tr = _bt_unicorn_symbol(sym, df_15m, eff_days)
        print(f"  [UNICORN] {sym}: {len(tr)} trades ({len(df_15m)} bars)")
        all_trades.extend(tr)

    return summarize_and_report(
        "CARLOS TERMINAL (Unicorn)",
        "(15m/4h | تهدئة 12س | بدون GEX تاريخي)",
        all_trades,
        "unicorn_backtest_results.csv",
        "unicorn_backtest_summary.json",
        eff_days,
    )


# ==============================================================================
# 3) CARLOS SWING — SMC 4H/1D Backtest
# ==============================================================================
def _smc_detect_fast(df: pd.DataFrame, lr: int = 5) -> dict:
    if len(df) < max(20, lr * 2 + 5):
        return {"trend": "محايد", "sw_h": [], "sw_l": [], "bull_obs": [], "bear_obs": [], "bull_fvgs": [], "bear_fvgs": [], "mid": None, "atr_last": 1.0}
    opens, highs, lows, closes = df["Open"].to_numpy(), df["High"].to_numpy(), df["Low"].to_numpy(), df["Close"].to_numpy()
    n = len(df)
    sw_h = [(i, float(highs[i])) for i in range(lr, n - lr) if highs[i] == np.max(highs[i - lr:i + lr + 1])]
    sw_l = [(i, float(lows[i])) for i in range(lr, n - lr) if lows[i] == np.min(lows[i - lr:i + lr + 1])]
    atr = atr_series(df, 14).to_numpy()

    hh_hl = len(sw_h) >= 2 and len(sw_l) >= 2 and sw_h[-1][1] > sw_h[-2][1] and sw_l[-1][1] > sw_l[-2][1]
    lh_ll = len(sw_h) >= 2 and len(sw_l) >= 2 and sw_h[-1][1] < sw_h[-2][1] and sw_l[-1][1] < sw_l[-2][1]
    trend = "صاعد" if hh_hl else ("هابط" if lh_ll else "محايد")

    bull_obs, bear_obs, events = [], [], []
    for j in range(1, len(sw_h)):
        sh_i, sh_v = sw_h[j]
        for k in range(sh_i + 1, min(n, sh_i + 25)):
            if closes[k] > sh_v:
                ev_t = "CHoCH صاعد" if (j >= 2 and sw_h[j][1] < sw_h[j - 1][1]) else "BOS صاعد"
                events.append((k, ev_t))
                for b in range(k - 1, max(0, sh_i - 5) - 1, -1):
                    if closes[b] < opens[b]:
                        bull_obs.append({"low": float(lows[b]), "high": float(max(opens[b], closes[b])), "ev_idx": k})
                        break
                break
    for j in range(1, len(sw_l)):
        sl_i, sl_v = sw_l[j]
        for k in range(sl_i + 1, min(n, sl_i + 25)):
            if closes[k] < sl_v:
                ev_t = "CHoCH هابط" if (j >= 2 and sw_l[j][1] > sw_l[j - 1][1]) else "BOS هابط"
                events.append((k, ev_t))
                for b in range(k - 1, max(0, sl_i - 5) - 1, -1):
                    if closes[b] > opens[b]:
                        bear_obs.append({"low": float(min(opens[b], closes[b])), "high": float(highs[b]), "ev_idx": k})
                        break
                break
    bull_fvgs, bear_fvgs = [], []
    for i in range(2, n):
        av = float(atr[i])
        if highs[i - 2] < lows[i] and (lows[i] - highs[i - 2]) >= 0.3 * av:
            bull_fvgs.append({"low": float(highs[i - 2]), "high": float(lows[i])})
        if lows[i - 2] > highs[i] and (lows[i - 2] - highs[i]) >= 0.3 * av:
            bear_fvgs.append({"low": float(highs[i]), "high": float(lows[i - 2])})
    mid = ((float(sw_h[-1][1]) + float(sw_l[-1][1])) / 2.0) if (sw_h and sw_l and sw_h[-1][1] > sw_l[-1][1]) else None
    if trend == "محايد":
        if any(t == "CHoCH صاعد" and k >= n - 12 for k, t in events):
            trend = "صاعد"
        elif any(t == "CHoCH هابط" and k >= n - 12 for k, t in events):
            trend = "هابط"
    return {"trend": trend, "sw_h": sw_h, "sw_l": sw_l, "bull_obs": bull_obs, "bear_obs": bear_obs, "bull_fvgs": bull_fvgs, "bear_fvgs": bear_fvgs, "mid": mid, "atr_last": float(atr[-1])}


def _prepare_swing_macro(days: int) -> pd.DataFrame:
    spy = fetch_yf_history("SPY", interval="1d", days=days)
    qqq = fetch_yf_history("QQQ", interval="1d", days=days)
    vix = fetch_yf_history("^VIX", interval="1d", days=days)
    if spy.empty or qqq.empty:
        return pd.DataFrame()
    idx = spy.index
    out = pd.DataFrame(index=idx)
    for name, df in (("spy", spy), ("qqq", qqq)):
        c = df["Close"].reindex(idx).ffill()
        e50, e200 = ema(c, 50), ema(c, 200)
        out[f"{name}_bull"] = (c > e50) & (e50 > e200)
        out[f"{name}_bear"] = (c < e50) & (e50 < e200)
    if not vix.empty:
        vc = vix["Close"].reindex(idx).ffill()
        vchg = vc.pct_change() * 100.0
        out["vix_val"] = vc
        out["vix_halt"] = (vc > 30.0) | (vchg > 15.0)
    else:
        out["vix_val"] = 18.0
        out["vix_halt"] = False
    # shift(1) لمنع التسرب المستقبلي
    return out.shift(1).ffill()


def _bt_swing_symbol(sym: str, df_4h: pd.DataFrame, df_1d: pd.DataFrame, macro_df: pd.DataFrame, days: int) -> list[dict]:
    if df_4h.empty or len(df_4h) < 120 or df_1d.empty or len(df_1d) < 80:
        return []
    idxs = df_4h.index
    highs, lows, closes = df_4h["High"].to_numpy(), df_4h["Low"].to_numpy(), df_4h["Close"].to_numpy()
    cutoff_dt = idxs[-1] - timedelta(days=days)
    trades, open_trade, seen_obs = [], None, set()
    last_sl_time = {"شراء": None, "بيع": None}

    for i in range(90, len(df_4h)):
        ts, hi, lo, cl = idxs[i], float(highs[i]), float(lows[i]), float(closes[i])
        if open_trade is not None:
            d, en, sl, tp1, tp2, risk = open_trade["direction"], open_trade["entry"], open_trade["stop_loss"], open_trade["target_1"], open_trade["target_2"], open_trade["risk"]
            if open_trade["status"] == "pending":
                if (ts - open_trade["open_ts"]).total_seconds() >= 10 * 86400:
                    open_trade = None
                elif (d == "شراء" and lo <= en) or (d == "بيع" and hi >= en):
                    open_trade["status"] = "active"
            if open_trade is not None and open_trade["status"] == "active":
                tp1_done = open_trade["tp1_hit"]
                eff_sl = en if tp1_done else sl
                hit_sl = (d == "شراء" and lo <= eff_sl) or (d == "بيع" and hi >= eff_sl)
                hit_tp1 = (d == "شراء" and hi >= tp1) or (d == "بيع" and lo <= tp1)
                hit_tp2 = (d == "شراء" and hi >= tp2) or (d == "بيع" and lo <= tp2)
                if hit_sl:
                    r_mult = round(0.5 * abs(tp1 - en) / risk, 2) if tp1_done else -1.0
                    open_trade.update({"close_time": ts.strftime("%Y-%m-%d %H:%M"), "status": "إغلاق على الدخول 🟡" if tp1_done else "وقف خسارة ❌", "r_multiple": r_mult})
                    trades.append(open_trade)
                    if not tp1_done:
                        last_sl_time[d] = ts
                    open_trade = None
                else:
                    if not tp1_done and hit_tp1:
                        open_trade["tp1_hit"] = True
                    if hit_tp2:
                        r_mult = round(0.5 * (abs(tp1 - en) / risk) + 0.5 * (abs(tp2 - en) / risk), 2)
                        open_trade.update({"close_time": ts.strftime("%Y-%m-%d %H:%M"), "status": "هدف 2 ✅", "r_multiple": r_mult})
                        trades.append(open_trade)
                        open_trade = None
            continue

        if ts < cutoff_dt or i % 2 != 0:
            continue
        m_sub = macro_df[macro_df.index <= ts]
        if m_sub.empty:
            continue
        mr = m_sub.iloc[-1]
        if bool(mr["vix_halt"]):
            continue
        allow_buy = bool(mr["spy_bull"]) or bool(mr["qqq_bull"])
        allow_sell = bool(mr["spy_bear"]) or bool(mr["qqq_bear"])

        d1_sub = df_1d[df_1d.index < ts].tail(140)
        if len(d1_sub) < 60:
            continue
        smc_1d = _smc_detect_fast(d1_sub, lr=5)
        if smc_1d["trend"] == "محايد":
            continue
        direction = "شراء" if smc_1d["trend"] == "صاعد" else "بيع"
        if (direction == "شراء" and not allow_buy) or (direction == "بيع" and not allow_sell):
            continue
        lsl = last_sl_time[direction]
        if lsl is not None and (ts - lsl).total_seconds() < SWING_SL_COOLDOWN_HOURS * 3600:
            continue

        w4 = df_4h.iloc[max(0, i - 120):i + 1]
        smc_4h = _smc_detect_fast(w4, lr=5)
        if not smc_4h["mid"]:
            continue
        if (direction == "شراء" and cl > smc_4h["mid"] * 1.01) or (direction == "بيع" and cl < smc_4h["mid"] * 0.99):
            continue

        obs = smc_4h["bull_obs"] if direction == "شراء" else smc_4h["bear_obs"]
        fvgs = smc_4h["bull_fvgs"] if direction == "شراء" else smc_4h["bear_fvgs"]
        valid_ob = None
        for ob in reversed(obs):
            post = w4.iloc[ob["ev_idx"] + 1:]
            if direction == "شراء":
                broken = not post.empty and (post["Close"] < ob["low"]).any()
                near = ob["low"] <= cl <= ob["high"] * 1.03
            else:
                broken = not post.empty and (post["Close"] > ob["high"]).any()
                near = ob["low"] * 0.97 <= cl <= ob["high"]
            if not broken and near:
                valid_ob = ob
                break
        if valid_ob is None:
            continue

        ob_lo, ob_hi = valid_ob["low"], valid_ob["high"]
        ovl = next((f for f in reversed(fvgs) if max(ob_lo, f["low"]) <= min(ob_hi, f["high"])), None)
        # v2: إلزامية تداخل FVG مع OB لفلترة المناطق الضعيفة
        if ovl is None:
            continue
        entry = (ob_lo + ob_hi) / 2.0
        atr_4h = max(smc_4h["atr_last"], cl * 0.005)
        if direction == "شراء":
            sl = ob_lo - SWING_SL_ATR_MULT * atr_4h
            risk = entry - sl
            if risk <= 0 or (risk / entry) * 100.0 > 4.5:
                continue
            tp1 = min([v for _, v in smc_4h["sw_h"] if v > entry * 1.01] or [entry + 2.0 * risk])
            tp2 = min([v for _, v in smc_1d["sw_h"] if v > tp1] or [entry * 1.045])
            tp2_pct = ((tp2 - entry) / entry) * 100.0
        else:
            sl = ob_hi + SWING_SL_ATR_MULT * atr_4h
            risk = sl - entry
            if risk <= 0 or (risk / entry) * 100.0 > 4.5:
                continue
            tp1 = max([v for _, v in smc_4h["sw_l"] if v < entry * 0.99] or [entry - 2.0 * risk])
            tp2 = max([v for _, v in smc_1d["sw_l"] if v < tp1] or [entry * 0.955])
            tp2_pct = ((entry - tp2) / entry) * 100.0

        rr = abs(tp2 - entry) / risk
        if rr < 2.0 or tp2_pct < 3.0:
            continue

        zkey = f"{sym}|{direction}|{ob_lo:.2f}-{ob_hi:.2f}"
        if zkey in seen_obs:
            continue
        seen_obs.add(zkey)

        score_10 = 5 + (1 if ovl else 0) + (1 if float(mr["vix_val"]) < 25 else 0) + (1 if (mr["spy_bull"] and mr["qqq_bull"]) or (mr["spy_bear"] and mr["qqq_bear"]) else 0)
        if score_10 < 6:
            continue

        open_trade = {
            "symbol": sym, "direction": direction, "open_time": ts.strftime("%Y-%m-%d %H:%M"),
            "open_ts": ts, "close_time": "", "entry": round(entry, 2), "stop_loss": round(sl, 2),
            "target_1": round(tp1, 2), "target_2": round(tp2, 2), "risk": risk,
            "rr_ratio": round(rr, 2), "score": score_10, "tp1_hit": False,
            "status": "active" if ob_lo <= cl <= ob_hi else "pending", "r_multiple": 0.0,
        }
    return trades


def run_exness_unicorn_backtest(days: int) -> dict | None:
    eff_days = min(days, 180)
    print(f"[EXNESS-UNICORN] Backtesting 13 Exness symbols on 15m/4h ({eff_days}d)...")
    all_trades = []
    for sym, cfg in EXNESS_SYMBOLS_MAP.items():
        df_15m = fetch_binance_history(cfg["binance"], interval="15m", days=eff_days)
        if df_15m.empty:
            continue
        tr = _bt_unicorn_symbol(sym, df_15m, eff_days)
        print(f"  [EXNESS-UNICORN] {sym} ({cfg['binance']}): {len(tr)} trades ({len(df_15m)} bars)")
        all_trades.extend(tr)

    return summarize_and_report(
        "Exness 13 — Unicorn (15m/4h)",
        "(نموذج CARLOS TERMINAL مطبّق على عملات Exness الـ 13 + الذهب)",
        all_trades,
        "exness_unicorn_backtest_results.csv",
        "exness_unicorn_backtest_summary.json",
        eff_days,
    )


def run_swing_backtest(days: int) -> dict | None:
    print(f"[SWING] Fetching SPY/QQQ/VIX macro ({days}d)...")
    macro_df = _prepare_swing_macro(days)
    if macro_df.empty:
        return None
    all_trades = []
    for sym in SWING_WATCHLIST:
        df_4h = fetch_yf_history(sym, interval="4h", days=days)
        df_1d = fetch_yf_history(sym, interval="1d", days=days)
        if df_4h.empty or df_1d.empty:
            continue
        tr = _bt_swing_symbol(sym, df_4h, df_1d, macro_df, days)
        print(f"  [SWING] {sym}: {len(tr)} trades")
        all_trades.extend(tr)

    return summarize_and_report(
        "CARLOS SWING v2 (SMC 4H/1D)",
        "(OB+FVG إلزامي + وقف 0.6×ATR + حد SL 4.5% + تهدئة 48س)",
        all_trades,
        "swing_backtest_results.csv",
        "swing_backtest_summary.json",
        days,
    )


# ==============================================================================
# 4) S&P 500 Daily RSI(14)<40 Pullback (Long-Only, 0.1% Fees, No Lookahead)
# ==============================================================================

# --- Inline S&P 500 RSI تحت 40 Pullback Helpers (Zero extra files needed) ---
try:
    import yfinance as yf  # noqa: E402
except Exception:
    yf = None
# إعدادات الاستراتيجية والمحفظة (شراء فقط — فريم يومي — بدون تسرب مستقبلي)
# ==============================================================================
INITIAL_CAPITAL = 100_000.0
RISK_PCT_PER_TRADE = 0.01     # 1% مخاطرة لكل صفقة
MAX_OPEN_POSITIONS = 5        # بحد أقصى 5 صفقات مفتوحة
MAX_HOLD_DAYS = 15            # خروج زمني بعد 15 يوم تداول
TARGET_R = 2.0                # الهدف = 2R
FEE_PCT = 0.001               # 0.1% لكل عملية شراء أو بيع
RSI_SETUP_LEVEL = 40.0        # تهيئة: RSI(14) < 40
SMA_FAST = 50
SMA_SLOW = 200
SL_BUFFER_PCT = 0.001         # هامش بسيط جداً 0.1% تحت أدنى قاع في التراجع

# نجلب ~3.5 سنوات لضمان كفاية 200 يوم تداول لحساب SMA200 + تغطية آخر سنتين كاملتين
LOOKBACK_YEARS_DATA = 3.5
MAX_SETUP_WAIT_DAYS = 15      # إلغاء التهيئة إذا طال الانتظار بلا اختراق قمة اليوم السابق

# قائمة احتياطية لأكثر أسهم S&P 500 سيولة في حال تعذّر جلب الجدول من ويكيبيديا
FALLBACK_LIQUID_SP500 = [
    "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "BRK-B", "AVGO", "TSLA", "JPM",
    "LLY", "V", "UNH", "XOM", "MA", "COST", "HD", "PG", "JNJ", "NFLX",
    "ABBV", "WMT", "BAC", "CRM", "CVX", "MRK", "AMD", "ORCL", "KO", "PEP",
    "TMO", "ACN", "CSCO", "LIN", "ADBE", "MCD", "ABT", "WFC", "PM", "TXN",
    "QCOM", "DHR", "GE", "INTU", "CAT", "IBM", "AMGN", "NOW", "ISRG", "GS",
]


def get_liquid_sp500_tickers(top_n: int = 80) -> list[str]:
    """يحاول جلب مكونات S&P 500 من Wikipedia، ويعود لقائمة احتياطية عالية السيولة عند الفشل."""
    try:
        tables = pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
        syms = tables[0]["Symbol"].astype(str).str.replace(".", "-", regex=False).tolist()
        if len(syms) >= 100:
            # نأخذ عينة واسعة ثم نرتّبها لاحقاً حسب متوسط السيولة الدولارية
            return syms[:top_n]
    except Exception:
        pass
    return FALLBACK_LIQUID_SP500


def compute_rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    """حساب RSI(14) بطريقة Wilder بدون أي معلومة مستقبلية."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta.clip(upper=0.0))
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def download_adjusted_data(tickers: list[str], start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
    """تحميل بيانات يومية معدّلة للتجزئة والتوزيعات (auto_adjust=True)."""
    all_syms = sorted(set(tickers + ["SPY"]))
    raw = yf.download(
        all_syms,
        start=start_date,
        end=end_date,
        interval="1d",
        auto_adjust=True,
        progress=False,
        group_by="ticker",
        threads=True,
    )
    out: dict[str, pd.DataFrame] = {}
    if raw is None or raw.empty:
        return out

    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = set(raw.columns.get_level_values(0))
        for sym in all_syms:
            if sym not in lvl0:
                continue
            df = raw[sym][["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
            if len(df) >= 240:
                df["DollarVol"] = df["Close"] * df["Volume"]
                out[sym] = df
    else:
        sym = all_syms[0]
        df = raw[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
        if len(df) >= 240:
            df["DollarVol"] = df["Close"] * df["Volume"]
            out[sym] = df
    return out


def prepare_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    تحضير المؤشرات وإشارة الدخول على إغلاق اليوم t فقط (بدون أي lookahead).
    عمود `pending_signal` = True يعني أن التنفيذ يكون عند افتتاح اليوم t+1.
    """
    d = df.copy()
    d["SMA50"] = d["Close"].rolling(SMA_FAST).mean()
    d["SMA200"] = d["Close"].rolling(SMA_SLOW).mean()
    d["RSI14"] = compute_rsi_wilder(d["Close"], 14)
    d["PrevHigh"] = d["High"].shift(1)

    in_setup = False
    setup_age = 0
    pullback_low = np.nan

    closes = d["Close"].to_numpy()
    lows = d["Low"].to_numpy()
    prev_highs = d["PrevHigh"].to_numpy()
    sma50 = d["SMA50"].to_numpy()
    sma200 = d["SMA200"].to_numpy()
    rsi = d["RSI14"].to_numpy()

    sig = np.zeros(len(d), dtype=bool)
    sig_pb_low = np.full(len(d), np.nan)
    sig_score = np.full(len(d), np.nan)  # لترتيب الفرص عند تعدد الإشارات في نفس اليوم

    for i in range(SMA_SLOW + 1, len(d)):
        trend_ok = (
            np.isfinite(sma50[i])
            and np.isfinite(sma200[i])
            and closes[i] > sma200[i]
            and sma50[i] > sma200[i]
        )
        if not trend_ok:
            in_setup = False
            setup_age = 0
            pullback_low = np.nan
            continue

        # 1) إذا كانت التهيئة فعّالة مسبقاً، نتحقق أولاً من شرط الدخول (إغلاق فوق قمة اليوم السابق)
        if in_setup:
            pullback_low = min(pullback_low, float(lows[i]))
            setup_age += 1
            if np.isfinite(prev_highs[i]) and closes[i] > prev_highs[i]:
                sig[i] = True
                sig_pb_low[i] = pullback_low
                # أولوية للأضعف RSI سابقاً (أعمق تراجع) عند تساوي اليوم
                sig_score[i] = 100.0 - float(rsi[i]) if np.isfinite(rsi[i]) else 50.0
                in_setup = False
                setup_age = 0
                pullback_low = np.nan
                continue
            if setup_age >= MAX_SETUP_WAIT_DAYS:
                in_setup = False
                setup_age = 0
                pullback_low = np.nan

        # 2) تفعيل/تحديث التهيئة عند RSI(14) < 40 في اتجاه صاعد
        if np.isfinite(rsi[i]) and rsi[i] < RSI_SETUP_LEVEL:
            if not in_setup:
                in_setup = True
                setup_age = 0
                pullback_low = float(lows[i])
            else:
                pullback_low = min(pullback_low, float(lows[i]))

    d["signal"] = sig
    d["sig_pb_low"] = sig_pb_low
    d["sig_score"] = sig_score
    return d


def run_portfolio_backtest(
    data_map: dict[str, pd.DataFrame],
    eval_start: pd.Timestamp,
    eval_end: pd.Timestamp,
    initial_capital: float = INITIAL_CAPITAL,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    محاكاة المحفظة يوماً بيوم:
    - إشارة اليوم t تُنفّذ عند افتتاح اليوم t+1.
    - الوقف والهدف يُفحصان بدءاً من يوم الدخول نفسه (مع أولوية الوقف إذا تحققا معاً).
    - بدون رافعة مالية: لا يمكن تجاوز الكاش المتاح.
    """
    spy = data_map["SPY"]
    cal = spy.loc[(spy.index >= eval_start) & (spy.index <= eval_end)].index
    if len(cal) < 20:
        raise ValueError("فترة التقييم قصيرة جداً أو البيانات غير متاحة.")

    # تجهيز الإشارات لكل سهم ما عدا SPY
    prepared: dict[str, pd.DataFrame] = {}
    for sym, df in data_map.items():
        if sym == "SPY":
            continue
        prepared[sym] = prepare_signals(df)

    cash = initial_capital
    open_positions: list[dict] = []
    closed_trades: list[dict] = []
    equity_rows: list[dict] = []
    pending_orders: list[dict] = []  # أوامر صادرة من إغلاق الأمس لتنفيذها عند افتتاح اليوم

    for day_idx, dt in enumerate(cal):
        # ------------------------------------------------------------------
        # (A) تنفيذ أوامر الدخول الصادرة من إغلاق اليوم السابق عند افتتاح اليوم
        # ------------------------------------------------------------------
        if pending_orders:
            # نرتب الفرص حسب sig_score (الأولوية للأعمق تراجعاً)
            pending_orders.sort(key=lambda x: x["score"], reverse=True)
            open_syms = {p["symbol"] for p in open_positions}

            # حساب حقوق الملكية الحالية تقريبياً عند الافتتاح
            open_val_est = 0.0
            for p in open_positions:
                sdf = prepared[p["symbol"]]
                px = float(sdf.at[dt, "Open"]) if dt in sdf.index else p["last_close"]
                open_val_est += p["shares"] * px
            curr_equity = cash + open_val_est

            for order in pending_orders:
                if len(open_positions) >= MAX_OPEN_POSITIONS:
                    break
                sym = order["symbol"]
                if sym in open_syms:
                    continue
                sdf = prepared[sym]
                if dt not in sdf.index:
                    continue
                fill_open = float(sdf.at[dt, "Open"])
                sl = order["pb_low"] * (1.0 - SL_BUFFER_PCT)
                if fill_open <= sl or not np.isfinite(fill_open):
                    continue

                risk_per_share = fill_open - sl
                target = fill_open + TARGET_R * risk_per_share

                # حجم المركز: مخاطرة 1% من حقوق الملكية، ومقيد بالكاش المتاح (بدون رافعة)
                risk_budget = curr_equity * RISK_PCT_PER_TRADE
                shares_by_risk = int(risk_budget // risk_per_share)
                max_cash_for_trade = cash / (1.0 + FEE_PCT)
                shares_by_cash = int(max_cash_for_trade // fill_open)
                shares = min(shares_by_risk, shares_by_cash)
                if shares <= 0:
                    continue

                cost = shares * fill_open
                buy_fee = cost * FEE_PCT
                cash -= (cost + buy_fee)

                pos = {
                    "symbol": sym,
                    "entry_date": dt,
                    "entry_price": fill_open,
                    "buy_fee": buy_fee,
                    "shares": shares,
                    "sl": sl,
                    "target": target,
                    "risk_per_share": risk_per_share,
                    "hold_days": 0,
                    "last_close": fill_open,
                }
                open_positions.append(pos)
                open_syms.add(sym)

            pending_orders = []

        # ------------------------------------------------------------------
        # (B) فحص الخروج (الوقف أولاً ثم الهدف ثم انتهاء 15 يوم تداول)
        # ------------------------------------------------------------------
        still_open: list[dict] = []
        for p in open_positions:
            sym = p["symbol"]
            sdf = prepared[sym]
            if dt not in sdf.index:
                still_open.append(p)
                continue

            row = sdf.loc[dt]
            o_px, h_px, l_px, c_px = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
            p["hold_days"] += 1
            p["last_close"] = c_px

            hit_sl = l_px <= p["sl"]
            hit_tp = h_px >= p["target"]
            exit_price = None
            exit_reason = None

            # لو الوقف والهدف تحققا في نفس اليوم -> نحسب الوقف (الأحوط)
            if hit_sl:
                exit_price = min(o_px, p["sl"]) if o_px <= p["sl"] else p["sl"]
                exit_reason = "SL"
            elif hit_tp:
                exit_price = max(o_px, p["target"]) if o_px >= p["target"] else p["target"]
                exit_reason = "TP_2R"
            elif p["hold_days"] >= MAX_HOLD_DAYS:
                exit_price = c_px
                exit_reason = "TIME_15D"

            if exit_price is not None:
                gross_proceeds = p["shares"] * exit_price
                sell_fee = gross_proceeds * FEE_PCT
                cash += (gross_proceeds - sell_fee)

                net_pnl = (gross_proceeds - sell_fee) - (p["shares"] * p["entry_price"] + p["buy_fee"])
                r_mult = net_pnl / (p["shares"] * p["risk_per_share"])
                closed_trades.append({
                    "symbol": sym,
                    "entry_date": p["entry_date"],
                    "exit_date": dt,
                    "exit_year": dt.year,
                    "entry_price": round(p["entry_price"], 4),
                    "exit_price": round(exit_price, 4),
                    "shares": p["shares"],
                    "hold_days": p["hold_days"],
                    "reason": exit_reason,
                    "net_pnl": round(net_pnl, 2),
                    "r_multiple": round(r_mult, 4),
                })
            else:
                still_open.append(p)
        open_positions = still_open

        # ------------------------------------------------------------------
        # (C) تسجيل منحنى حقوق الملكية في نهاية اليوم
        # ------------------------------------------------------------------
        open_value = sum(p["shares"] * p["last_close"] for p in open_positions)
        equity = cash + open_value
        equity_rows.append({"date": dt, "equity": equity, "cash": cash, "open_count": len(open_positions)})

        # ------------------------------------------------------------------
        # (D) مسح إشارات نهاية اليوم t لتُنفّذ بافتتاح اليوم t+1
        # ------------------------------------------------------------------
        if day_idx < len(cal) - 1:
            next_orders = []
            for sym, sdf in prepared.items():
                if dt in sdf.index and bool(sdf.at[dt, "signal"]):
                    next_orders.append({
                        "symbol": sym,
                        "pb_low": float(sdf.at[dt, "sig_pb_low"]),
                        "score": float(sdf.at[dt, "sig_score"]),
                    })
            pending_orders = next_orders

    eq_df = pd.DataFrame(equity_rows).set_index("date")
    trades_df = pd.DataFrame(closed_trades)
    return eq_df, trades_df


def calc_metrics(eq_series: pd.Series, trades_df: pd.DataFrame) -> dict:
    total_ret = ((float(eq_series.iloc[-1]) / float(eq_series.iloc[0])) - 1.0) * 100.0
    roll_max = eq_series.cummax()
    max_dd = float(((eq_series / roll_max) - 1.0).min() * 100.0)
    n_trades = len(trades_df)
    if n_trades > 0:
        win_rate = float((trades_df["net_pnl"] > 0).mean() * 100.0)
        avg_r = float(trades_df["r_multiple"].mean())
    else:
        win_rate = 0.0
        avg_r = 0.0
    return {
        "return_pct": total_ret,
        "max_dd_pct": max_dd,
        "win_rate_pct": win_rate,
        "avg_r": avg_r,
        "trades": n_trades,
    }


def spy_bh_metrics(spy_df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    sub = spy_df.loc[(spy_df.index >= start) & (spy_df.index <= end)]
    # شراء بأول افتتاح مع رسوم 0.1%، وحساب قيمة الإغلاق اليومي مع رسوم بيع 0.1% عند النهاية
    entry_cost = float(sub["Open"].iloc[0]) * (1.0 + FEE_PCT)
    curve = (sub["Close"] * (1.0 - FEE_PCT)) / entry_cost
    ret_pct = (float(curve.iloc[-1]) - 1.0) * 100.0
    dd_pct = float(((curve / curve.cummax()) - 1.0).min() * 100.0)
    return {"return_pct": ret_pct, "max_dd_pct": dd_pct}


def print_block(label: str, strat_m: dict, spy_m: dict) -> None:
    print(f"\n--- {label} ---")
    print(f"الاستراتيجية | العائد: {strat_m['return_pct']:+.2f}% | أقصى تراجع: {strat_m['max_dd_pct']:.2f}% | "
          f"نسبة الفوز: {strat_m['win_rate_pct']:.1f}% | متوسط R: {strat_m['avg_r']:+.2f}R | "
          f"الصفقات: {strat_m['trades']}")
    print(f"SPY B&H      | العائد: {spy_m['return_pct']:+.2f}% | أقصى تراجع: {spy_m['max_dd_pct']:.2f}%")




def run_sp500_rsi_backtest() -> dict | None:
    end_dt = datetime.utcnow()
    start_dt = end_dt - timedelta(days=int(LOOKBACK_YEARS_DATA * 365))
    start_str, end_str = start_dt.strftime("%Y-%m-%d"), end_dt.strftime("%Y-%m-%d")

    print(f"[SP500-RSI] Downloading liquid S&P 500 data ({start_str} -> {end_str})...")
    tickers = get_liquid_sp500_tickers(top_n=80)
    data_map = download_adjusted_data(tickers, start_str, end_str)
    if "SPY" not in data_map or len(data_map) < 10:
        msg = "📊 <b>S&amp;P 500 Daily RSI تحت 40</b>\nتعذّر تحميل بيانات كافية من Yahoo Finance."
        print(msg)
        send_telegram(msg)
        return None

    vol_rank = sorted(
        [(s, float(d["DollarVol"].tail(252).mean())) for s, d in data_map.items() if s != "SPY"],
        key=lambda x: x[1],
        reverse=True,
    )
    selected = {"SPY": data_map["SPY"]}
    for s, _ in vol_rank[:50]:
        selected[s] = data_map[s]

    spy_idx = selected["SPY"].index
    eval_end = spy_idx[-1]
    eval_start = eval_end - pd.Timedelta(days=730)
    if eval_start < spy_idx[SMA_SLOW + 5]:
        eval_start = spy_idx[SMA_SLOW + 5]

    eq_df, trades_df = run_portfolio_backtest(selected, eval_start, eval_end)
    trades_df.to_csv("sp500_rsi_backtest_results.csv", index=False, encoding="utf-8-sig")

    tot_m = calc_metrics(eq_df["equity"], trades_df)
    tot_spy = spy_bh_metrics(selected["SPY"], eq_df.index[0], eq_df.index[-1])

    mid_idx = eq_df.index[max(1, len(eq_df) // 2)]
    y2_eq = eq_df.loc[eq_df.index <= mid_idx, "equity"]
    y1_eq = eq_df.loc[eq_df.index >= mid_idx, "equity"]
    y2_tr = trades_df.loc[trades_df["exit_date"] <= mid_idx] if not trades_df.empty else trades_df
    y1_tr = trades_df.loc[trades_df["exit_date"] >= mid_idx] if not trades_df.empty else trades_df

    y2_m, y2_spy = calc_metrics(y2_eq, y2_tr), spy_bh_metrics(selected["SPY"], y2_eq.index[0], y2_eq.index[-1])
    y1_m, y1_spy = calc_metrics(y1_eq, y1_tr), spy_bh_metrics(selected["SPY"], y1_eq.index[0], y1_eq.index[-1])

    summary = {
        "strategy": "S&P 500 Daily RSI تحت 40",
        "days": int((eq_df.index[-1] - eq_df.index[0]).days),
        "total_trades": tot_m["trades"],
        "win_rate_pct": round(tot_m["win_rate_pct"], 1),
        "return_pct": round(tot_m["return_pct"], 2),
        "max_dd_pct": round(tot_m["max_dd_pct"], 2),
        "avg_r": round(tot_m["avg_r"], 3),
        "spy_return_pct": round(tot_spy["return_pct"], 2),
        "spy_max_dd_pct": round(tot_spy["max_dd_pct"], 2),
        "y2": {**{k: round(v, 2) if isinstance(v, float) else v for k, v in y2_m.items()}, "spy_ret": round(y2_spy["return_pct"], 2)},
        "y1": {**{k: round(v, 2) if isinstance(v, float) else v for k, v in y1_m.items()}, "spy_ret": round(y1_spy["return_pct"], 2)},
    }
    with open("sp500_rsi_backtest_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    lines = [
        "📊 <b>اختبار S&amp;P 500 اليومي (RSI تحت 40 | شراء فقط | رسوم 0.1%)</b>",
        f"أعلى 50 سهماً سيولةً | الفترة: {eq_df.index[0].date()} ← {eq_df.index[-1].date()}",
        "",
        "<b>📈 الإجمالي (آخر سنتين):</b>",
        f"• الاستراتيجية: عائد <b>{tot_m['return_pct']:+.2f}%</b> | تراجع <b>{tot_m['max_dd_pct']:.2f}%</b> | نجاح <b>{tot_m['win_rate_pct']:.1f}%</b> | متوسط <b>{tot_m['avg_r']:+.2f}R</b> | صفقات: <b>{tot_m['trades']}</b>",
        f"• SPY B&H: عائد <b>{tot_spy['return_pct']:+.2f}%</b> | تراجع <b>{tot_spy['max_dd_pct']:.2f}%</b>",
        "",
        f"<b>🗓 السنة السابقة ({y2_eq.index[0].date()} ← {y2_eq.index[-1].date()}):</b>",
        f"• الاستراتيجية: <b>{y2_m['return_pct']:+.2f}%</b> | تراجع {y2_m['max_dd_pct']:.2f}% | نجاح {y2_m['win_rate_pct']:.1f}% | {y2_m['avg_r']:+.2f}R | {y2_m['trades']} صفقة",
        f"• SPY B&H: <b>{y2_spy['return_pct']:+.2f}%</b> | تراجع {y2_spy['max_dd_pct']:.2f}%",
        "",
        f"<b>🗓 السنة الأخيرة ({y1_eq.index[0].date()} ← {y1_eq.index[-1].date()}):</b>",
        f"• الاستراتيجية: <b>{y1_m['return_pct']:+.2f}%</b> | تراجع {y1_m['max_dd_pct']:.2f}% | نجاح {y1_m['win_rate_pct']:.1f}% | {y1_m['avg_r']:+.2f}R | {y1_m['trades']} صفقة",
        f"• SPY B&H: <b>{y1_spy['return_pct']:+.2f}%</b> | تراجع {y1_spy['max_dd_pct']:.2f}%",
    ]
    msg = "\n".join(lines)
    print(msg)
    send_telegram(msg)
    return summary


# ==============================================================================
# 5) Classic S&P 500 RSI(2) < 10 Mean Reversion (Long-Only, 0.1% Fees, No Lookahead)
# ==============================================================================
def run_rsi2_sp500_backtest() -> dict | None:
    end_dt = datetime.utcnow()
    start_dt = end_dt - timedelta(days=int(LOOKBACK_YEARS_DATA * 365))
    start_str, end_str = start_dt.strftime("%Y-%m-%d"), end_dt.strftime("%Y-%m-%d")

    print(f"[RSI2-SP500] Downloading liquid S&P 500 data ({start_str} -> {end_str})...")
    tickers = get_liquid_sp500_tickers(top_n=80)
    data_map = download_adjusted_data(tickers, start_str, end_str)
    if "SPY" not in data_map or len(data_map) < 10:
        msg = "📊 <b>S&amp;P 500 RSI(2) تحت 10</b>\nتعذّر تحميل بيانات كافية من Yahoo Finance."
        print(msg)
        send_telegram(msg)
        return None

    vol_rank = sorted(
        [(s, float(d["DollarVol"].tail(252).mean())) for s, d in data_map.items() if s != "SPY"],
        key=lambda x: x[1],
        reverse=True,
    )
    selected = {"SPY": data_map["SPY"]}
    for s, _ in vol_rank[:50]:
        selected[s] = data_map[s]

    spy_idx = selected["SPY"].index
    eval_end = spy_idx[-1]
    eval_start = eval_end - pd.Timedelta(days=730)
    if eval_start < spy_idx[SMA_SLOW + 5]:
        eval_start = spy_idx[SMA_SLOW + 5]
    cal = selected["SPY"].loc[(selected["SPY"].index >= eval_start) & (selected["SPY"].index <= eval_end)].index

    # تجهيز مؤشرات RSI(2), SMA5, SMA200 لكل سهم (بدون تسرب مستقبلي)
    prepared = {}
    for sym, df in selected.items():
        if sym == "SPY":
            continue
        d = df.copy()
        d["SMA5"] = d["Close"].rolling(5).mean()
        d["SMA200"] = d["Close"].rolling(200).mean()
        d["RSI2"] = compute_rsi_wilder(d["Close"], 2)
        d["buy_sig"] = (d["Close"] > d["SMA200"]) & (d["RSI2"] < 10.0)
        d["exit_sig"] = d["Close"] > d["SMA5"]
        prepared[sym] = d

    cash = INITIAL_CAPITAL
    open_pos = []
    closed_trades = []
    equity_rows = []
    pending_buys = []
    pending_exits = set()

    for day_idx, dt in enumerate(cal):
        # 1) تنفيذ أوامر البيع المعلّقة من إغلاق الأمس عند افتتاح اليوم
        still_open = []
        for p in open_pos:
            sym = p["symbol"]
            sdf = prepared[sym]
            if dt not in sdf.index:
                still_open.append(p)
                continue
            row = sdf.loc[dt]
            o_px, l_px, c_px = float(row["Open"]), float(row["Low"]), float(row["Close"])
            p["hold_days"] += 1
            p["last_close"] = c_px
            cat_sl = p["entry_price"] * 0.90  # وقف طوارئ -10%

            exit_px = None
            if sym in pending_exits:
                exit_px = o_px
            elif l_px <= cat_sl:
                exit_px = min(o_px, cat_sl)
            elif p["hold_days"] >= 10:
                exit_px = c_px

            if exit_px is not None:
                gross = p["shares"] * exit_px
                fee = gross * FEE_PCT
                cash += (gross - fee)
                net_pnl = (gross - fee) - (p["shares"] * p["entry_price"] + p["buy_fee"])
                r_mult = net_pnl / max(p["shares"] * p["entry_price"] * 0.05, 1e-9)
                closed_trades.append({
                    "symbol": sym, "entry_date": p["entry_date"], "exit_date": dt,
                    "net_pnl": round(net_pnl, 2), "r_multiple": round(r_mult, 4),
                    "hold_days": p["hold_days"],
                })
            else:
                still_open.append(p)
        open_pos = still_open
        pending_exits = set()

        # 2) تنفيذ أوامر الشراء المعلّقة من إغلاق الأمس عند افتتاح اليوم
        if pending_buys:
            pending_buys.sort(key=lambda x: x["rsi2"])  # أعمق تشبّع بيعي أولاً
            open_syms = {p["symbol"] for p in open_pos}
            open_val = sum(p["shares"] * (float(prepared[p["symbol"]].at[dt, "Open"]) if dt in prepared[p["symbol"]].index else p["last_close"]) for p in open_pos)
            eq_est = cash + open_val
            alloc_per_slot = eq_est / MAX_OPEN_POSITIONS

            for ob in pending_buys:
                if len(open_pos) >= MAX_OPEN_POSITIONS:
                    break
                sym = ob["symbol"]
                if sym in open_syms or dt not in prepared[sym].index:
                    continue
                fill_open = float(prepared[sym].at[dt, "Open"])
                if not np.isfinite(fill_open) or fill_open <= 0:
                    continue
                budget = min(alloc_per_slot, cash / (1.0 + FEE_PCT))
                shares = int(budget // fill_open)
                if shares <= 0:
                    continue
                cost = shares * fill_open
                buy_fee = cost * FEE_PCT
                cash -= (cost + buy_fee)
                open_pos.append({
                    "symbol": sym, "entry_date": dt, "entry_price": fill_open,
                    "buy_fee": buy_fee, "shares": shares, "hold_days": 0, "last_close": fill_open,
                })
                open_syms.add(sym)
            pending_buys = []

        # 3) منحنى حقوق الملكية في نهاية اليوم
        equity = cash + sum(p["shares"] * p["last_close"] for p in open_pos)
        equity_rows.append({"date": dt, "equity": equity})

        # 4) إشارات إغلاق اليوم t لتنفيذها عند افتتاح t+1
        if day_idx < len(cal) - 1:
            for p in open_pos:
                sdf = prepared[p["symbol"]]
                if dt in sdf.index and bool(sdf.at[dt, "exit_sig"]):
                    pending_exits.add(p["symbol"])
            next_b = []
            for sym, sdf in prepared.items():
                if dt in sdf.index and bool(sdf.at[dt, "buy_sig"]):
                    next_b.append({"symbol": sym, "rsi2": float(sdf.at[dt, "RSI2"])})
            pending_buys = next_b

    eq_df = pd.DataFrame(equity_rows).set_index("date")
    trades_df = pd.DataFrame(closed_trades)
    trades_df.to_csv("rsi2_sp500_backtest_results.csv", index=False, encoding="utf-8-sig")

    tot_m = calc_metrics(eq_df["equity"], trades_df)
    tot_spy = spy_bh_metrics(selected["SPY"], eq_df.index[0], eq_df.index[-1])
    mid_idx = eq_df.index[max(1, len(eq_df) // 2)]
    y2_eq, y1_eq = eq_df.loc[eq_df.index <= mid_idx, "equity"], eq_df.loc[eq_df.index >= mid_idx, "equity"]
    y2_tr = trades_df.loc[trades_df["exit_date"] <= mid_idx] if not trades_df.empty else trades_df
    y1_tr = trades_df.loc[trades_df["exit_date"] >= mid_idx] if not trades_df.empty else trades_df
    y2_m, y2_spy = calc_metrics(y2_eq, y2_tr), spy_bh_metrics(selected["SPY"], y2_eq.index[0], y2_eq.index[-1])
    y1_m, y1_spy = calc_metrics(y1_eq, y1_tr), spy_bh_metrics(selected["SPY"], y1_eq.index[0], y1_eq.index[-1])

    lines = [
        "📊 <b>اختبار S&amp;P 500 — RSI(2) تحت 10 (شراء فقط | رسوم 0.1%)</b>",
        f"دخول: فوق SMA200 + RSI(2) تحت 10 | خروج: فوق SMA5 أو 10 أيام | الفترة: {eq_df.index[0].date()} ← {eq_df.index[-1].date()}",
        "",
        "<b>📈 الإجمالي (آخر سنتين):</b>",
        f"• الاستراتيجية: عائد <b>{tot_m['return_pct']:+.2f}%</b> | تراجع <b>{tot_m['max_dd_pct']:.2f}%</b> | نجاح <b>{tot_m['win_rate_pct']:.1f}%</b> | صفقات: <b>{tot_m['trades']}</b>",
        f"• SPY B&amp;H: عائد <b>{tot_spy['return_pct']:+.2f}%</b> | تراجع <b>{tot_spy['max_dd_pct']:.2f}%</b>",
        "",
        f"<b>🗓 السنة السابقة:</b> استراتيجية <b>{y2_m['return_pct']:+.2f}%</b> (تراجع {y2_m['max_dd_pct']:.2f}% | نجاح {y2_m['win_rate_pct']:.1f}%) مقابل SPY <b>{y2_spy['return_pct']:+.2f}%</b>",
        f"<b>🗓 السنة الأخيرة:</b> استراتيجية <b>{y1_m['return_pct']:+.2f}%</b> (تراجع {y1_m['max_dd_pct']:.2f}% | نجاح {y1_m['win_rate_pct']:.1f}%) مقابل SPY <b>{y1_spy['return_pct']:+.2f}%</b>",
    ]
    msg = "\n".join(lines)
    print(msg)
    send_telegram(msg)
    return {"strategy": "S&P 500 RSI(2) تحت 10", "days": int((eq_df.index[-1] - eq_df.index[0]).days), **tot_m, "spy_ret": tot_spy["return_pct"]}


# ==============================================================================
# 6) Unicorn Swing (1H / 1D HTF) on US Equities (CARLOS SWING Watchlist)
# ==============================================================================
def _bt_unicorn_1h_symbol(sym: str, df_1h: pd.DataFrame, days: int) -> list[dict]:
    if df_1h.empty or len(df_1h) < 160:
        return []
    htf_1d = df_1h.resample("1d").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    idxs = df_1h.index
    highs, lows = df_1h["High"].to_numpy(), df_1h["Low"].to_numpy()
    cutoff_dt = idxs[-1] - timedelta(days=days)

    trades, open_trade, seen_zones = [], None, set()
    last_sl_time = {"شراء": None, "بيع": None}

    for i in range(120, len(df_1h)):
        ts, hi, lo = idxs[i], float(highs[i]), float(lows[i])
        if open_trade is not None:
            d, en, sl, t1, risk = open_trade["direction"], open_trade["entry"], open_trade["stop_loss"], open_trade["target_1"], open_trade["risk"]
            if open_trade["status"] == "pending":
                if (ts - open_trade["open_ts"]).total_seconds() >= 7 * 86400:
                    open_trade = None
                elif (d == "شراء" and lo <= en) or (d == "بيع" and hi >= en):
                    open_trade["status"] = "active"
            if open_trade is not None and open_trade["status"] == "active":
                hit_sl = (d == "شراء" and lo <= sl) or (d == "بيع" and hi >= sl)
                hit_t1 = (d == "شراء" and hi >= t1) or (d == "بيع" and lo <= t1)
                if hit_sl:
                    open_trade.update({"close_time": ts.strftime("%Y-%m-%d %H:%M"), "status": "وقف خسارة ❌", "r_multiple": -1.0})
                    trades.append(open_trade)
                    last_sl_time[d] = ts
                    open_trade = None
                elif hit_t1:
                    r_mult = round(abs(t1 - en) / risk, 2)
                    open_trade.update({"close_time": ts.strftime("%Y-%m-%d %H:%M"), "status": "هدف 1 ✅", "r_multiple": r_mult})
                    trades.append(open_trade)
                    open_trade = None
            continue

        if ts < cutoff_dt or i % 2 != 0:
            continue
        htf_sub = htf_1d[htf_1d.index < ts]
        work = df_1h.iloc[i - 120:i + 1]
        for d in ("شراء", "بيع"):
            lsl = last_sl_time[d]
            if lsl is not None and (ts - lsl).total_seconds() < 48 * 3600:
                continue
            r = _detect_unicorn_window(work, htf_sub, d)
            if r and r["score"] >= UNICORN_MIN_SCORE:
                zkey = f"{sym}|{d}|{r['oz']}"
                if zkey in seen_zones:
                    continue
                seen_zones.add(zkey)
                open_trade = {
                    "symbol": sym, "direction": d, "open_time": ts.strftime("%Y-%m-%d %H:%M"),
                    "open_ts": ts, "close_time": "", "entry": round(r["entry"], 4), "stop_loss": round(r["sl"], 4),
                    "target_1": round(r["t1"], 4), "target_2": round(r["t2"], 4), "risk": r["risk"],
                    "rr_ratio": round(abs(r["t1"] - r["entry"]) / r["risk"], 2), "score": r["score"],
                    "status": "active" if r["in_zone"] else "pending", "r_multiple": 0.0,
                }
                break
    return trades


def run_unicorn_1h_swing_backtest(days: int = 365) -> dict | None:
    print(f"[UNICORN-1H] Backtesting {len(SWING_WATCHLIST)} US equities on 1H/1D ({days}d)...")
    all_trades = []
    for sym in SWING_WATCHLIST:
        df_1h = fetch_yf_history(sym, interval="1h", days=days)
        if df_1h.empty:
            continue
        tr = _bt_unicorn_1h_symbol(sym, df_1h, days)
        print(f"  [UNICORN-1H] {sym}: {len(tr)} trades")
        all_trades.extend(tr)

    return summarize_and_report(
        "Unicorn Swing (1H/1D)",
        "(نفس نموذج Unicorn الفائز على فريم سوينج للأسهم | تهدئة 48س)",
        all_trades,
        "unicorn_1h_backtest_results.csv",
        "unicorn_1h_backtest_summary.json",
        days,
    )


def main() -> None:
    print(f"=== Unified Backtest Engine | strategy={STRATEGY} | days={DAYS_BACK} ===")
    summaries = []
    if STRATEGY in ("exness", "all"):
        s = run_exness_backtest(DAYS_BACK)
        if s:
            summaries.append(s)
    if STRATEGY in ("unicorn", "all"):
        s = run_unicorn_backtest(DAYS_BACK)
        if s:
            summaries.append(s)
    if STRATEGY in ("exness_unicorn", "all"):
        s = run_exness_unicorn_backtest(DAYS_BACK)
        if s:
            summaries.append(s)
    if STRATEGY in ("swing", "all"):
        s = run_swing_backtest(DAYS_BACK)
        if s:
            summaries.append(s)
    if STRATEGY == "sp500_rsi":
        run_sp500_rsi_backtest()
    if STRATEGY in ("rsi2_sp500", "swing_shootout"):
        run_rsi2_sp500_backtest()
    if STRATEGY in ("unicorn_1h", "swing_shootout"):
        run_unicorn_1h_swing_backtest(DAYS_BACK)

    if STRATEGY == "all" and len(summaries) >= 2:
        lines = ["🏁 <b>مقارنة شاملة للاستراتيجيات الأربع</b>", ""]
        for s in summaries:
            lines.append(
                f"• <b>{s['strategy']}</b> ({s['days']}ي): {s['total_trades']} صفقة | نجاح <b>{s['win_rate_pct']}%</b> | "
                f"صافي <b>{s['net_r']:+.2f}R</b> | PF <b>{s['profit_factor']}</b> | DD <b>{s['max_drawdown_r']}R</b>"
            )
        send_telegram("\n".join(lines))
        print("\n".join(lines))


if __name__ == "__main__":
    main()
