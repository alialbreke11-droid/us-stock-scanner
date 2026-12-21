import json
import math
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

# ==============================================================================
# CARLOS SWING 💰 — التنبيهات التلقائية الدائمة (GitHub Actions)
# ==============================================================================
TRADES_FILE = "carlos_swing_trades.csv"
ALERTS_LOG_FILE = "carlos_swing_alerts_log.csv"

TRADE_COLUMNS = [
    "id", "symbol", "direction", "market_align", "open_time", "close_time",
    "ob_zone", "fvg_zone", "score_10", "size_label", "shares", "risk_usd",
    "entry", "stop_loss", "target_1", "target_2", "rr_ratio", "tp1_hit",
    "exit_price", "status", "pnl_pct", "notes",
]

WATCHLIST = [
    "SPX", "NDX", "SPY", "QQQ",
    "NVDA", "AAPL", "TSLA", "MSFT", "AMZN", "META", "GOOGL", "CRWD", "RDDT",
    "XOM", "ARM", "FSLR", "ANET", "AVGO", "LOW", "SBUX", "DLTR", "CVX",
    "SPCX", "ADBE", "SNDX", "MRVL", "KLAC", "AEM", "ZM", "NUE", "APD",
    "QCOM", "SHOP", "ABNB", "LYFT", "SNOW", "DOCU", "CSCO", "INTC",
]

CONFIRM_TF = "15m"
SL_ATR_MULT = 0.15
ACCOUNT_SIZE = 10000.0
RISK_PCT = 1.0
MIN_ALERT_SCORE = 8  # A+ (8-10/10) فقط للتنبيهات الدائمة


def send_telegram(text: str) -> bool:
    tok = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    cid = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not tok or not cid:
        return False
    url = f"https://api.telegram.org/bot{tok}/sendMessage"
    payload = json.dumps({"chat_id": cid, "text": text, "parse_mode": "HTML"}).encode("utf-8")
    try:
        req = urllib.request.Request(url, data=payload, method="POST", headers={"Content-Type": "application/json", "User-Agent": "CARLOS-SWING-AUTO"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            return resp.status == 200
    except Exception:
        return False


def _fetch_alpaca(symbol: str, interval: str, days_back: int = 30, limit: int = 500) -> pd.DataFrame:
    key = os.environ.get("ALPACA_API_KEY", "").strip()
    sec = os.environ.get("ALPACA_SECRET_KEY", "").strip()
    if not key or not sec:
        return pd.DataFrame()
    tf_map = {"1m": "1Min", "15m": "15Min", "30m": "30Min", "1h": "1Hour", "4h": "4Hour", "1d": "1Day"}
    a_tf = tf_map.get(interval)
    if not a_tf:
        return pd.DataFrame()
    start_iso = (datetime.utcnow() - timedelta(days=days_back)).strftime("%Y-%m-%dT%H:%M:%SZ")
    url = (
        f"https://data.alpaca.markets/v2/stocks/{symbol.upper().strip()}/bars"
        f"?timeframe={a_tf}&start={start_iso}&limit={limit}&feed=iex&adjustment=raw&sort=desc"
    )
    try:
        req = urllib.request.Request(url, headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec, "User-Agent": "CARLOS-SWING-AUTO"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        bars = data.get("bars") or []
        if not bars:
            return pd.DataFrame()
        df = pd.DataFrame(bars)
        df.index = pd.to_datetime(df["t"], utc=True)
        df = df.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
        for col in ("Open", "High", "Low", "Close", "Volume"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df[["Open", "High", "Low", "Close", "Volume"]].dropna().iloc[::-1].sort_index(ascending=True)
    except Exception:
        return pd.DataFrame()


def fetch_ohlcv(symbol: str, interval: str, period: str = "60d") -> pd.DataFrame:
    s = symbol.upper().strip()
    is_idx = s.startswith("^") or s in ("SPX", "NDX")
    if not is_idx and interval in ("1m", "15m", "30m", "1h"):
        days_back = 5 if interval == "1m" else (25 if interval in ("15m", "30m") else 65)
        df_a = _fetch_alpaca(s, interval, days_back=days_back, limit=500)
        if not df_a.empty:
            return df_a
    try:
        yf_int = "1h" if interval == "4h" else interval
        yf_per = "60d" if interval == "4h" else period
        yf_sym = "^GSPC" if s in ("SPX", "^SPX") else ("^NDX" if s in ("NDX", "^NDX") else s)
        df = yf.download(yf_sym, period=yf_per, interval=yf_int, progress=False, auto_adjust=False, threads=False, timeout=8)
        if df is None or df.empty:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().sort_index(ascending=True)
        if interval == "4h" and not df.empty:
            df = df.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
        return df
    except Exception:
        return pd.DataFrame()


def _bs_gamma(spot: float, strike: float, t_years: float, iv: float) -> float:
    if spot <= 0 or strike <= 0 or t_years <= 0 or iv <= 0:
        return 0.0
    try:
        sqrt_t = math.sqrt(t_years)
        d1 = (math.log(spot / strike) + 0.5 * (iv ** 2) * t_years) / (iv * sqrt_t)
        nd1 = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
        return nd1 / (spot * iv * sqrt_t)
    except Exception:
        return 0.0


def compute_symbol_gex(symbol: str, spot: float) -> dict:
    res = {"available": False, "net_gex_m": 0.0, "call_wall": None, "put_wall": None, "gamma_flip": None}
    if spot <= 0:
        return res
    try:
        tk = yf.Ticker(symbol)
        exps = tk.options
        if not exps:
            return res
        now_dt = datetime.utcnow()
        net_gex = 0.0
        call_gex, put_gex, net_by_k = {}, {}, {}
        has_data = False
        for exp_str in exps[:3]:
            try:
                exp_dt = datetime.strptime(exp_str, "%Y-%m-%d") + timedelta(hours=21)
                t_years = max((exp_dt - now_dt).total_seconds() / (365.0 * 86400.0), 1.0 / 365.0)
                chain = tk.option_chain(exp_str)
                for is_call, df_opt in ((True, chain.calls), (False, chain.puts)):
                    if df_opt is None or df_opt.empty:
                        continue
                    sub = df_opt[(df_opt["strike"] >= spot * 0.88) & (df_opt["strike"] <= spot * 1.12)]
                    for _, r in sub.iterrows():
                        oi = float(r.get("openInterest") or 0)
                        iv = float(r.get("impliedVolatility") or 0)
                        k = float(r.get("strike") or 0)
                        if oi <= 0 or iv <= 0.01 or k <= 0:
                            continue
                        g_dollar = _bs_gamma(spot, k, t_years, iv) * oi * 100.0 * (spot ** 2) * 0.01
                        has_data = True
                        if is_call:
                            net_gex += g_dollar
                            call_gex[k] = call_gex.get(k, 0.0) + g_dollar
                            net_by_k[k] = net_by_k.get(k, 0.0) + g_dollar
                        else:
                            net_gex -= g_dollar
                            put_gex[k] = put_gex.get(k, 0.0) + g_dollar
                            net_by_k[k] = net_by_k.get(k, 0.0) - g_dollar
            except Exception:
                continue
        if not has_data:
            return res
        res["available"] = True
        res["net_gex_m"] = round(net_gex / 1_000_000.0, 2)
        res["call_wall"] = round(max(call_gex, key=call_gex.get), 2) if call_gex else None
        res["put_wall"] = round(max(put_gex, key=put_gex.get), 2) if put_gex else None
        return res
    except Exception:
        return res


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    hi, lo, cl = df["High"], df["Low"], df["Close"]
    tr = pd.concat([(hi - lo), (hi - cl.shift(1)).abs(), (lo - cl.shift(1)).abs()], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=1).mean()


def find_swings(df: pd.DataFrame, lr: int = 5) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    highs, lows = df["High"].values, df["Low"].values
    n = len(df)
    sw_h = [(i, float(highs[i])) for i in range(lr, n - lr) if highs[i] == np.max(highs[i - lr : i + lr + 1])]
    sw_l = [(i, float(lows[i])) for i in range(lr, n - lr) if lows[i] == np.min(lows[i - lr : i + lr + 1])]
    return sw_h, sw_l


def detect_structure_and_zones(df: pd.DataFrame, lr: int = 5) -> dict:
    if df is None or len(df) < max(20, lr * 2 + 5):
        return {"trend": "محايد", "sw_h": [], "sw_l": [], "events": [], "bull_obs": [], "bear_obs": [], "bull_fvgs": [], "bear_fvgs": [], "prem_disc": None, "atr_last": 1.0}
    sw_h, sw_l = find_swings(df, lr=lr)
    atr = compute_atr(df, 14)
    opens, highs, lows, closes = df["Open"].values, df["High"].values, df["Low"].values, df["Close"].values
    n = len(df)
    hh_hl = len(sw_h) >= 2 and len(sw_l) >= 2 and sw_h[-1][1] > sw_h[-2][1] and sw_l[-1][1] > sw_l[-2][1]
    lh_ll = len(sw_h) >= 2 and len(sw_l) >= 2 and sw_h[-1][1] < sw_h[-2][1] and sw_l[-1][1] < sw_l[-2][1]
    trend = "صاعد" if hh_hl else ("هابط" if lh_ll else "محايد")
    events, bull_obs, bear_obs = [], [], []
    for j in range(1, len(sw_h)):
        sh_i, sh_v = sw_h[j]
        for k in range(sh_i + 1, min(n, sh_i + 25)):
            if closes[k] > sh_v:
                ev_t = "CHoCH صاعد" if (j >= 2 and sw_h[j][1] < sw_h[j - 1][1]) else "BOS صاعد"
                events.append({"idx": k, "type": ev_t, "dir": "شراء"})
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
                events.append({"idx": k, "type": ev_t, "dir": "بيع"})
                for b in range(k - 1, max(0, sl_i - 5) - 1, -1):
                    if closes[b] > opens[b]:
                        bear_obs.append({"low": float(min(opens[b], closes[b])), "high": float(highs[b]), "ev_idx": k})
                        break
                break
    bull_fvgs, bear_fvgs = [], []
    for i in range(2, n):
        av = float(atr.iloc[i])
        if highs[i - 2] < lows[i] and (lows[i] - highs[i - 2]) >= 0.3 * av:
            bull_fvgs.append({"low": float(highs[i - 2]), "high": float(lows[i])})
        if lows[i - 2] > highs[i] and (lows[i - 2] - highs[i]) >= 0.3 * av:
            bear_fvgs.append({"low": float(highs[i]), "high": float(lows[i - 2])})
    prem_disc = None
    if sw_h and sw_l and sw_h[-1][1] > sw_l[-1][1]:
        s_hi, s_lo = float(sw_h[-1][1]), float(sw_l[-1][1])
        prem_disc = {"mid": (s_hi + s_lo) / 2.0}
    if trend == "محايد" and any(e["type"] == "CHoCH صاعد" and e["idx"] >= n - 12 for e in events):
        trend = "صاعد"
    elif trend == "محايد" and any(e["type"] == "CHoCH هابط" and e["idx"] >= n - 12 for e in events):
        trend = "هابط"
    return {"trend": trend, "sw_h": sw_h, "sw_l": sw_l, "events": events, "bull_obs": bull_obs, "bear_obs": bear_obs, "bull_fvgs": bull_fvgs, "bear_fvgs": bear_fvgs, "prem_disc": prem_disc, "atr_last": float(atr.iloc[-1])}


def compute_macro() -> dict:
    def _idx(sym: str) -> str:
        df = fetch_ohlcv(sym, "1d", "2y")
        if df.empty or len(df) < 50:
            return "محايد"
        c = df["Close"]
        cur = float(c.iloc[-1])
        e50 = float(c.ewm(span=50, adjust=False).mean().iloc[-1])
        e200 = float(c.ewm(span=min(200, len(c)), adjust=False).mean().iloc[-1])
        smc = detect_structure_and_zones(df.tail(120), lr=5)
        if cur > e50 > e200 and smc["trend"] == "صاعد":
            return "صاعد"
        if cur < e50 < e200 and smc["trend"] == "هابط":
            return "هابط"
        return "محايد"

    s_t, q_t = _idx("SPY"), _idx("QQQ")
    vix_df = fetch_ohlcv("^VIX", "1d", "15d")
    vix_p = float(vix_df["Close"].iloc[-1]) if not vix_df.empty else 0.0
    vix_prev = float(vix_df["Close"].iloc[-2]) if len(vix_df) >= 2 else vix_p
    vix_chg = ((vix_p - vix_prev) / max(vix_prev, 1e-9)) * 100.0 if vix_prev > 0 else 0.0

    vix_halt = (vix_p > 30.0 or vix_chg > 15.0) if vix_p > 0 else False
    vix_mult = 0.0 if vix_halt else (0.5 if vix_p >= 25 else (0.75 if vix_p >= 18 else 1.0))
    allow_buy = not vix_halt and ((s_t == "صاعد" and q_t == "صاعد") or (s_t == "صاعد" and q_t == "محايد") or (q_t == "صاعد" and s_t == "محايد"))
    buy_mult = 1.0 if (s_t == "صاعد" and q_t == "صاعد") else (0.75 if allow_buy else 0.0)
    allow_sell = not vix_halt and ((s_t == "هابط" and q_t == "هابط") or (s_t == "هابط" and q_t == "محايد") or (q_t == "هابط" and s_t == "محايد"))
    sell_mult = 1.0 if (s_t == "هابط" and q_t == "هابط") else (0.75 if allow_sell else 0.0)
    return {"spy": s_t, "qqq": q_t, "vix_val": vix_p, "vix_halt": vix_halt, "vix_aplus": vix_p >= 25, "vix_mult": vix_mult, "allow_buy": allow_buy, "allow_sell": allow_sell, "buy_mult": buy_mult, "sell_mult": sell_mult}


def analyze_symbol(sym: str, macro: dict) -> list[dict]:
    df_wk = fetch_ohlcv(sym, "1wk", "3y")
    df_1d = fetch_ohlcv(sym, "1d", "3y")
    df_4h = fetch_ohlcv(sym, "4h", "60d")
    df_en = fetch_ohlcv(sym, CONFIRM_TF, "20d")
    if len(df_1d) < 30 or len(df_4h) < 30 or len(df_en) < 25:
        return []
    smc_wk = detect_structure_and_zones(df_wk, lr=3) if len(df_wk) >= 15 else {"trend": "محايد"}
    smc_1d = detect_structure_and_zones(df_1d.tail(160), lr=5)
    smc_4h = detect_structure_and_zones(df_4h, lr=5)
    smc_en = detect_structure_and_zones(df_en.tail(80), lr=3)
    cur = float(df_en["Close"].iloc[-1])
    atr_4h = max(smc_4h["atr_last"], cur * 0.005)
    gex = compute_symbol_gex(sym, cur)

    out = []
    for direction in ("شراء", "بيع"):
        if (direction == "شراء" and smc_1d["trend"] != "صاعد") or (direction == "بيع" and smc_1d["trend"] != "هابط"):
            continue
        idx_ok = macro["allow_buy"] if direction == "شراء" else macro["allow_sell"]
        idx_mult = macro["buy_mult"] if direction == "شراء" else macro["sell_mult"]
        if not idx_ok or not smc_4h["prem_disc"]:
            continue
        mid = smc_4h["prem_disc"]["mid"]
        if (direction == "شراء" and cur > mid * 1.01) or (direction == "بيع" and cur < mid * 0.99):
            continue

        obs = smc_4h["bull_obs"] if direction == "شراء" else smc_4h["bear_obs"]
        fvgs = smc_4h["bull_fvgs"] if direction == "شراء" else smc_4h["bear_fvgs"]
        valid_ob = None
        for ob in reversed(obs):
            post = df_4h.iloc[ob["ev_idx"] + 1 :]
            if direction == "شراء":
                broken = not post.empty and (post["Close"] < ob["low"]).any()
                near = ob["low"] <= cur <= ob["high"] * 1.03
            else:
                broken = not post.empty and (post["Close"] > ob["high"]).any()
                near = ob["low"] * 0.97 <= cur <= ob["high"]
            if not broken and near:
                valid_ob = ob
                break
        if valid_ob is None:
            continue

        ob_lo, ob_hi = valid_ob["low"], valid_ob["high"]
        ovl = next((f for f in reversed(fvgs) if max(ob_lo, f["low"]) <= min(ob_hi, f["high"])), None)
        en_ok = any(e["dir"] == direction and e["idx"] >= len(df_en.tail(80)) - 15 for e in smc_en["events"])
        in_ob = ob_lo <= cur <= ob_hi
        entry = round(cur if (in_ob and en_ok) else (ob_lo + ob_hi) / 2.0, 2)
        mult_atr = max(SL_ATR_MULT, 0.25) if (gex["available"] and gex["net_gex_m"] < 0) else SL_ATR_MULT

        if direction == "شراء":
            sl = round(ob_lo - mult_atr * atr_4h, 2)
            r_dist = entry - sl
            if r_dist <= 0 or (r_dist / entry) * 100.0 > 2.5:
                continue
            tp1 = round(min([v for _, v in smc_4h["sw_h"] if v > entry * 1.01] or [entry + 2.0 * r_dist]), 2)
            d_t = min([v for _, v in smc_1d["sw_h"] if v > tp1] or [entry * 1.045])
            if gex["available"] and gex["call_wall"] and gex["call_wall"] > entry:
                if ((gex["call_wall"] - entry) / entry) * 100.0 < 1.5:
                    continue
                tp2 = round(min(d_t, gex["call_wall"]), 2)
            else:
                tp2 = round(d_t, 2)
            tp2_pct = ((tp2 - entry) / entry) * 100.0
        else:
            sl = round(ob_hi + mult_atr * atr_4h, 2)
            r_dist = sl - entry
            if r_dist <= 0 or (r_dist / entry) * 100.0 > 2.5:
                continue
            tp1 = round(max([v for _, v in smc_4h["sw_l"] if v < entry * 0.99] or [entry - 2.0 * r_dist]), 2)
            d_t = max([v for _, v in smc_1d["sw_l"] if v < tp1] or [entry * 0.955])
            if gex["available"] and gex["put_wall"] and gex["put_wall"] < entry:
                if ((entry - gex["put_wall"]) / entry) * 100.0 < 1.5:
                    continue
                tp2 = round(max(d_t, gex["put_wall"]), 2)
            else:
                tp2 = round(d_t, 2)
            tp2_pct = ((entry - tp2) / entry) * 100.0

        rr = round(abs(tp2 - entry) / r_dist, 2)
        if rr < 2.0 or tp2_pct < 3.0:
            continue

        score_10 = (2 if smc_wk["trend"] == smc_1d["trend"] else 1) + (2 if idx_mult == 1.0 else 1) + (1 if macro["vix_val"] < 25 else 0) + (1 if ovl else 0) + (2 if (gex["available"] and gex["net_gex_m"] >= 0) else 1) + (1 if en_ok else 0)
        if score_10 < 6 or (macro["vix_aplus"] and score_10 < 8):
            continue
        if gex["available"] and gex["net_gex_m"] < 0 and idx_mult < 1.0:
            continue

        size_m = 1.0 if score_10 >= 8 else 0.5
        tot_m = size_m * idx_mult * macro["vix_mult"] * (0.7 if (gex["available"] and gex["net_gex_m"] < 0) else 1.0)
        risk_usd = round(ACCOUNT_SIZE * (RISK_PCT / 100.0) * tot_m, 2)
        shares = int(math.floor(risk_usd / r_dist))
        if shares <= 0:
            continue

        align = "مع الاتجاه 🟢" if idx_mult == 1.0 else "محايد 🟡"
        out.append({
            "symbol": sym, "direction": direction, "market_align": align,
            "ob_zone_str": f"{ob_lo:.2f} - {ob_hi:.2f}",
            "fvg_zone_str": f"{ovl['low']:.2f} - {ovl['high']:.2f}" if ovl else "-",
            "score_10": score_10, "size_label": ("حجم كامل (8–10)" if score_10 >= 8 else "نصف حجم (6–7)"),
            "shares": shares, "risk_usd": risk_usd, "entry": entry, "stop_loss": sl,
            "sl_pct": round((r_dist / entry) * 100.0, 2), "target_1": tp1, "target_2": tp2,
            "tp2_pct": round(tp2_pct, 2), "rr_ratio": rr,
            "init_status": ("نشطة" if (in_ob and en_ok) else "بانتظار الدخول ⏳"),
        })
    return out


def main() -> None:
    macro = compute_macro()
    df = pd.read_csv(TRADES_FILE) if os.path.exists(TRADES_FILE) else pd.DataFrame(columns=TRADE_COLUMNS)
    for c in TRADE_COLUMNS:
        if c not in df.columns:
            df[c] = ""
    sent = set(pd.read_csv(ALERTS_LOG_FILE)["alert_key"].dropna().astype(str).tolist()) if os.path.exists(ALERTS_LOG_FILE) else set()
    changed, keys_changed = False, False

    with ThreadPoolExecutor(max_workers=6) as ex:
        for res_list in ex.map(lambda s: analyze_symbol(s, macro), WATCHLIST):
            for it in res_list:
                akey = f"{it['symbol']}|{it['direction']}|{it['ob_zone_str']}"
                if it["score_10"] >= MIN_ALERT_SCORE and it["init_status"] == "نشطة" and akey not in sent:
                    msg = (
                        f"💰 <b>CARLOS SWING — {it['symbol']} ({it['direction']})</b>\n"
                        f"⭐ التقييم: <b>{it['score_10']}/10</b> ({it['size_label']}) | {it['market_align']}\n"
                        f"📥 الدخول: <code>{it['entry']}</code> | 🛑 الوقف: <code>{it['stop_loss']}</code> ({it['sl_pct']}%)\n"
                        f"✅ هدف 1: <code>{it['target_1']}</code> | هدف 2: <code>{it['target_2']}</code> (+{it['tp2_pct']}%)\n"
                        f"⚖️ R:R: <b>1:{it['rr_ratio']}</b> | 📦 الحجم: <b>{it['shares']} سهم</b> (${it['risk_usd']})"
                    )
                    if send_telegram(msg):
                        sent.add(akey)
                        keys_changed = True
                active_same = df[(df["symbol"] == it["symbol"]) & (df["direction"] == it["direction"]) & (df["status"].isin(["نشطة", "بانتظار الدخول ⏳", "هدف 1 (SL على الدخول) 🎯"]))]
                same_ob = df[(df["symbol"] == it["symbol"]) & (df["direction"] == it["direction"]) & (df["ob_zone"].astype(str).str.strip() == str(it["ob_zone_str"]).strip())]
                in_cooldown = False
                sl_recent = df[(df["symbol"] == it["symbol"]) & (df["direction"] == it["direction"]) & (df["status"].astype(str).str.contains("وقف", na=False))]
                if not sl_recent.empty:
                    sl_dts = pd.to_datetime(sl_recent["close_time"], errors="coerce").dropna()
                    if not sl_dts.empty and (datetime.now() - sl_dts.max()) < timedelta(hours=48):
                        in_cooldown = True
                if active_same.empty and same_ob.empty and not in_cooldown:
                    row = {
                        "id": int(time.time() * 1000), "symbol": it["symbol"], "direction": it["direction"],
                        "market_align": it["market_align"], "open_time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        "close_time": "", "ob_zone": it["ob_zone_str"], "fvg_zone": it["fvg_zone_str"],
                        "score_10": it["score_10"], "size_label": it["size_label"], "shares": it["shares"],
                        "risk_usd": it["risk_usd"], "entry": it["entry"], "stop_loss": it["stop_loss"],
                        "target_1": it["target_1"], "target_2": it["target_2"], "rr_ratio": it["rr_ratio"],
                        "tp1_hit": False, "exit_price": np.nan, "status": it["init_status"], "pnl_pct": 0.0, "notes": "",
                    }
                    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
                    changed = True

    if changed:
        df[TRADE_COLUMNS].to_csv(TRADES_FILE, index=False)
    if keys_changed:
        pd.DataFrame({"alert_key": list(sent)[-300:]}).to_csv(ALERTS_LOG_FILE, index=False)


if __name__ == "__main__":
    main()
