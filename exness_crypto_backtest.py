import json
import os
import time
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

# ==============================================================================
# اختبار تاريخي لمدة سنة (365 يوماً) لاستراتيجية Exness 1H Crypto & Gold
# يقرأ شموع Binance التاريخية المجانية ويطبّق نفس قواعد exness_crypto_auto.py
# ==============================================================================
DAYS_BACK = 365
RESULTS_CSV = "exness_backtest_results.csv"
SUMMARY_JSON = "exness_backtest_summary.json"

SYMBOLS_MAP = {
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

MIN_SCORE = 7
MIN_RR_TP2 = 1.8
SL_COOLDOWN_HOURS = 12
PENDING_EXPIRE_HOURS = 18
DAILY_LOSS_CAP_R = -2.0
BINANCE_BASES = ["https://data-api.binance.vision", "https://api.binance.com"]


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
            headers={"Content-Type": "application/json", "User-Agent": "CARLOS-BACKTEST"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status == 200
    except Exception:
        return False


def fetch_binance_1h_history(binance_sym: str, days: int = DAYS_BACK) -> pd.DataFrame:
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = int((datetime.now(timezone.utc) - timedelta(days=days + 30)).timestamp() * 1000)
    all_rows = []
    cur_start = start_ms

    while cur_start < end_ms:
        chunk = None
        for base in BINANCE_BASES:
            url = (
                f"{base}/api/v3/klines?symbol={binance_sym}&interval=1h"
                f"&startTime={cur_start}&endTime={end_ms}&limit=1000"
            )
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "CARLOS-BACKTEST/1.0"})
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
        cur_start = last_open + 3600 * 1000
        if len(chunk) < 1000:
            break
        time.sleep(0.08)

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
    df = df[~df.index.duplicated(keep="last")].sort_index(ascending=True)
    return df


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def atr_series(df: pd.DataFrame, n: int = 14) -> pd.Series:
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift(1)).abs()
    lc = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def rsi_series(s: pd.Series, n: int = 14) -> pd.Series:
    delta = s.diff()
    gain = delta.clip(lower=0).rolling(n).mean()
    loss = (-delta.clip(upper=0)).rolling(n).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def _prepare_htf(df_1h: pd.DataFrame) -> pd.DataFrame:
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
    # shift(1) يمنع أي تسرب مستقبلي (No Lookahead Bias)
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


def backtest_symbol(exness_sym: str, df_1h_raw: pd.DataFrame, btc_gate_map: pd.Series) -> list[dict]:
    if df_1h_raw.empty or len(df_1h_raw) < 400:
        return []
    cfg = SYMBOLS_MAP[exness_sym]
    is_gold = bool(cfg["is_gold"])
    spread_buf_pct = float(cfg["spread_buf_pct"])

    df = _prepare_htf(df_1h_raw)
    df["btc_state"] = btc_gate_map.reindex(df.index, method="ffill").fillna("neutral")

    highs = df["High"].to_numpy()
    lows = df["Low"].to_numpy()
    closes = df["Close"].to_numpy()
    e1_20 = df["e1_20"].to_numpy()
    e1_50 = df["e1_50"].to_numpy()
    atrs = df["atr14"].to_numpy()
    rsis = df["rsi14"].to_numpy()
    c4s = df["c4"].to_numpy()
    e4_20 = df["e4_20"].to_numpy()
    e4_50 = df["e4_50"].to_numpy()
    h4_max40 = df["h4_max40"].to_numpy()
    l4_min40 = df["l4_min40"].to_numpy()
    c1ds = df["c1d"].to_numpy()
    e1d_20 = df["e1d_20"].to_numpy()
    btc_st = df["btc_state"].to_numpy()
    idxs = df.index

    cutoff_dt = idxs[-1] - timedelta(days=DAYS_BACK)

    trades = []
    open_trade = None
    seen_zones: set[str] = set()
    last_sl_time = {"شراء": None, "بيع": None}
    daily_r: dict = {}

    for i in range(250, len(df)):
        ts = idxs[i]
        hi = float(highs[i])
        lo = float(lows[i])
        cl = float(closes[i])

        # 1) تحديث الصفقة المفتوحة أولاً
        if open_trade is not None:
            d = open_trade["direction"]
            en = open_trade["entry"]
            sl = open_trade["stop_loss"]
            tp1 = open_trade["target_1"]
            tp2 = open_trade["target_2"]
            risk = open_trade["risk"]

            if open_trade["status"] == "pending":
                if (ts - open_trade["open_ts"]).total_seconds() >= PENDING_EXPIRE_HOURS * 3600:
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
                    open_trade["close_time"] = ts.strftime("%Y-%m-%d %H:%M")
                    open_trade["status"] = "إغلاق على الدخول 🟡" if tp1_done else "وقف خسارة ❌"
                    open_trade["r_multiple"] = round(r_mult, 2)
                    trades.append(open_trade)
                    if not tp1_done:
                        last_sl_time[d] = ts
                    day_k = ts.date()
                    daily_r[day_k] = daily_r.get(day_k, 0.0) + r_mult
                    open_trade = None
                else:
                    if not tp1_done and hit_tp1:
                        open_trade["tp1_hit"] = True
                    if hit_tp2:
                        tp2_r = abs(tp2 - en) / risk
                        r_mult = round(0.5 * 1.5 + 0.5 * tp2_r, 2)
                        open_trade["close_time"] = ts.strftime("%Y-%m-%d %H:%M")
                        open_trade["status"] = "هدف 2 ✅"
                        open_trade["r_multiple"] = r_mult
                        trades.append(open_trade)
                        day_k = ts.date()
                        daily_r[day_k] = daily_r.get(day_k, 0.0) + r_mult
                        open_trade = None
            continue

        if ts < cutoff_dt:
            continue
        if daily_r.get(ts.date(), 0.0) <= DAILY_LOSS_CAP_R:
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

        # إلزامية توافق الاتجاه اليومي (1D) مع 4H
        if not np.isfinite(c1ds[i]) or not np.isfinite(e1d_20[i]):
            continue
        if direction == "شراء" and c1ds[i] <= e1d_20[i]:
            continue
        if direction == "بيع" and c1ds[i] >= e1d_20[i]:
            continue

        # بوابة BTC
        if not is_gold and exness_sym != "BTCUSDm":
            if direction == "شراء" and btc_st[i] == "bear":
                continue
            if direction == "بيع" and btc_st[i] == "bull":
                continue

        # فترة تهدئة بعد الوقف
        lsl = last_sl_time[direction]
        if lsl is not None and (ts - lsl).total_seconds() < SL_COOLDOWN_HOURS * 3600:
            continue

        atr_v = float(atrs[i])
        if not np.isfinite(atr_v) or atr_v <= 0:
            continue
        if (atr_v / cl) * 100.0 < (0.12 if is_gold else 0.35):
            continue
        if direction == "شراء" and cl < e1_50[i] * 0.992:
            continue
        if direction == "بيع" and cl > e1_50[i] * 1.008:
            continue

        # كشف FVG (آخر 16 شمعة)
        fvg = None
        for k in range(i, max(2, i - 14), -1):
            if direction == "شراء" and lows[k] > highs[k - 2]:
                fvg = (float(highs[k - 2]), float(lows[k]))
                break
            if direction == "بيع" and highs[k] < lows[k - 2]:
                fvg = (float(highs[k]), float(lows[k - 2]))
                break

        # كشف Sweep
        prev_lo = float(lows[i - 22:i - 4].min())
        prev_hi = float(highs[i - 22:i - 4].max())
        if direction == "شراء":
            has_sweep = bool((lows[i - 4:i + 1] < prev_lo).any() and cl > prev_lo)
        else:
            has_sweep = bool((highs[i - 4:i + 1] > prev_hi).any() and cl < prev_hi)

        # إلزامية وجود FVG أو Sweep على الأقل (لا دخول على EMA فقط)
        if not (fvg or has_sweep):
            continue

        spread_buf = cl * (spread_buf_pct / 100.0)
        if direction == "شراء":
            entry = (fvg[0] + fvg[1]) / 2.0 if fvg and fvg[1] <= cl * 1.006 else min(cl, float(e1_20[i]))
            swing_low = float(lows[i - 13:i + 1].min())
            raw_sl = min(swing_low, entry - 0.8 * atr_v)
            sl = raw_sl - 0.25 * atr_v - spread_buf
            risk = entry - sl
            if risk <= 0 or (risk / entry) * 100.0 > (1.8 if is_gold else 4.5):
                continue
            tp1 = entry + 1.5 * risk
            next_liq = float(h4_max40[i]) if np.isfinite(h4_max40[i]) else entry + 2.5 * risk
            tp2 = max(entry + 2.2 * risk, min(next_liq, entry + 3.5 * risk))
            if (tp2 - entry) / risk < MIN_RR_TP2:
                continue
        else:
            entry = (fvg[0] + fvg[1]) / 2.0 if fvg and fvg[0] >= cl * 0.994 else max(cl, float(e1_20[i]))
            swing_high = float(highs[i - 13:i + 1].max())
            raw_sl = max(swing_high, entry + 0.8 * atr_v)
            sl = raw_sl + 0.25 * atr_v + spread_buf
            risk = sl - entry
            if risk <= 0 or (risk / entry) * 100.0 > (1.8 if is_gold else 4.5):
                continue
            tp1 = entry - 1.5 * risk
            next_liq = float(l4_min40[i]) if np.isfinite(l4_min40[i]) else entry - 2.5 * risk
            tp2 = min(entry - 2.2 * risk, max(next_liq, entry - 3.5 * risk))
            if (entry - tp2) / risk < MIN_RR_TP2:
                continue

        # التقييم الرقمي (بدون Futures التاريخية — حد أقصى 7/10 في الباك تست)
        score = 2  # 4H متوافق
        if np.isfinite(c1ds[i]) and np.isfinite(e1d_20[i]):
            if (direction == "شراء" and c1ds[i] > e1d_20[i]) or (direction == "بيع" and c1ds[i] < e1d_20[i]):
                score += 2
            else:
                score += 1
        else:
            score += 1
        if has_sweep:
            score += 1
        if fvg:
            score += 1
        rsi_v = float(rsis[i])
        if (direction == "شراء" and 38 <= rsi_v <= 66) or (direction == "بيع" and 34 <= rsi_v <= 62):
            score += 1
        if score < MIN_SCORE:
            continue

        zone_bucket = round(entry / max(atr_v * 0.6, 1e-6))
        zkey = f"{exness_sym}|{direction}|Z{zone_bucket}"
        if zkey in seen_zones:
            continue
        seen_zones.add(zkey)

        init_st = "active" if abs(cl - entry) / entry * 100.0 <= 0.35 else "pending"
        open_trade = {
            "exness_symbol": exness_sym,
            "direction": direction,
            "open_time": ts.strftime("%Y-%m-%d %H:%M"),
            "open_ts": ts,
            "close_time": "",
            "entry": round(entry, 5),
            "stop_loss": round(sl, 5),
            "target_1": round(tp1, 5),
            "target_2": round(tp2, 5),
            "risk": risk,
            "rr_ratio": round(abs(tp2 - entry) / risk, 2),
            "score_10": score,
            "tp1_hit": False,
            "status": init_st,
            "r_multiple": 0.0,
        }

    return trades


def main() -> None:
    print("Fetching BTC 1y history for BTC gatekeeper...")
    btc_df = fetch_binance_1h_history("BTCUSDT", days=DAYS_BACK)
    if btc_df.empty:
        print("Failed to fetch BTC history.")
        return

    btc_prep = _prepare_htf(btc_df)
    btc_state = pd.Series("neutral", index=btc_prep.index)
    bull_m = (btc_prep["c4"] > btc_prep["e4_20"]) & (btc_prep["e4_20"] > btc_prep["e4_50"]) & (btc_prep["Close"] >= btc_prep["e1_50"])
    bear_m = (btc_prep["c4"] < btc_prep["e4_20"]) & (btc_prep["e4_20"] < btc_prep["e4_50"]) & (btc_prep["Close"] <= btc_prep["e1_50"])
    btc_state[bull_m] = "bull"
    btc_state[bear_m] = "bear"

    all_trades = []
    for sym, cfg in SYMBOLS_MAP.items():
        print(f"Backtesting {sym} ({cfg['binance']})...")
        df_h = btc_df if sym == "BTCUSDm" else fetch_binance_1h_history(cfg["binance"], days=DAYS_BACK)
        tr = backtest_symbol(sym, df_h, btc_state)
        print(f"  -> {len(tr)} closed trades")
        all_trades.extend(tr)

    if not all_trades:
        print("No trades generated.")
        return

    out_df = pd.DataFrame(all_trades)
    if "open_ts" in out_df.columns:
        out_df = out_df.drop(columns=["open_ts", "risk"])
    out_df.to_csv(RESULTS_CSV, index=False, encoding="utf-8-sig")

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
    by_sym = out_df.groupby("exness_symbol")["r_multiple"].agg(["count", "sum", lambda s: (s > 0).mean() * 100.0]).reset_index()
    by_sym.columns = ["symbol", "trades", "net_r", "wr"]
    by_sym = by_sym.sort_values("net_r", ascending=False)

    summary = {
        "days": DAYS_BACK,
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
    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    lines = [
        f"📊 <b>نتائج الاختبار التاريخي (آخر {DAYS_BACK} يوم)</b>",
        f"استراتيجية <b>Exness 1H v2 المحسّنة</b> (1D إلزامي + FVG/Sweep + 7/10 + تهدئة 12س)",
        f"",
        f"• إجمالي الصفقات المغلقة: <b>{tot}</b> ({wins} رابحة / {losses} خاسرة)",
        f"• نسبة النجاح (Win Rate): <b>{wr:.1f}%</b>",
        f"• صافي العائد: <b>{net_r:+.2f}R</b> (متوسط <b>{avg_r:+.2f}R</b>/صفقة)",
        f"• معامل الربحية (Profit Factor): <b>{pf:.2f}</b>",
        f"• أقصى تراجع (Max Drawdown): <b>{dd:.2f}R</b>",
        f"",
        f"<b>📈 شراء مقابل بيع:</b>",
    ]
    for _, row in by_dir.iterrows():
        lines.append(f"• {row['direction']}: {int(row['count'])} صفقة | نجاح {row['<lambda_0>']:.1f}% | <b>{row['sum']:+.2f}R</b>")
    lines.append("")
    lines.append("<b>🏆 أفضل 5 عملات:</b>")
    for _, row in by_sym.head(5).iterrows():
        lines.append(f"• {row['symbol']}: {int(row['trades'])} صفقة | نجاح {row['wr']:.1f}% | <b>{row['net_r']:+.2f}R</b>")
    lines.append("")
    lines.append("<b>⚠️ أضعف 3 عملات:</b>")
    for _, row in by_sym.tail(3).iterrows():
        lines.append(f"• {row['symbol']}: {int(row['trades'])} صفقة | نجاح {row['wr']:.1f}% | <b>{row['net_r']:+.2f}R</b>")

    msg = "\n".join(lines)
    print(msg)
    send_telegram(msg)


if __name__ == "__main__":
    main()
