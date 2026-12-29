import json
import math
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import yfinance as yf

# ==============================================================================
# CARLOS SWING 💰 — ترقية Unicorn Swing (1H / 1D HTF)
# نتائج الاختبار التاريخي (365 يوم): 322 صفقة | +98.72R | PF 1.42 | DD -21.09R
# (+42.18R حتى بعد استبعاد صفقة AEM الشاذة) — سقف هدف منطقي 5R لمنع الانحياز
# يحتفظ بنفس أعمدة carlos_swing_trades.csv لتعمل شاشة السوينج والأوبشن بلا تعديل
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

EXEC_TF = "1h"
HTF_TF = "1d"
MIN_UNICORN_SCORE = 65        # 65%+ للتسجيل، 80%+ (A+) للتنبيه الفوري
MIN_ALERT_SCORE = 80
MAX_TP1_R = 5.0               # سقف منطقي للهدف الأول لمنع الاعتماد على صفقات شاذة
SL_COOLDOWN_HOURS = 48
PENDING_EXPIRE_DAYS = 7
ACCOUNT_SIZE = 10000.0
RISK_PCT = 1.0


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
            headers={"Content-Type": "application/json", "User-Agent": "CARLOS-SWING-UNICORN"},
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            return resp.status == 200
    except Exception:
        return False


def _fetch_alpaca(symbol: str, interval: str, days_back: int = 90, limit: int = 500) -> pd.DataFrame:
    key = os.environ.get("ALPACA_API_KEY", "").strip()
    sec = os.environ.get("ALPACA_SECRET_KEY", "").strip()
    if not key or not sec:
        return pd.DataFrame()
    tf_map = {"1h": "1Hour", "1d": "1Day"}
    a_tf = tf_map.get(interval)
    if not a_tf:
        return pd.DataFrame()
    start_iso = (datetime.now(timezone.utc) - timedelta(days=days_back)).strftime("%Y-%m-%dT%H:%M:%SZ")
    url = (
        f"https://data.alpaca.markets/v2/stocks/{symbol.upper().strip()}/bars"
        f"?timeframe={a_tf}&start={start_iso}&limit={limit}&feed=iex&adjustment=raw&sort=desc"
    )
    try:
        req = urllib.request.Request(
            url,
            headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec, "User-Agent": "CARLOS-SWING-UNICORN"},
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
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
    if not is_idx:
        days_back = 90 if interval == "1h" else 365
        df_a = _fetch_alpaca(s, interval, days_back=days_back, limit=500)
        if not df_a.empty and len(df_a) >= 40:
            return df_a
    try:
        yf_sym = "^GSPC" if s in ("SPX", "^SPX") else ("^NDX" if s in ("NDX", "^NDX") else s)
        yf_per = "60d" if interval == "1h" else "2y"
        df = yf.download(yf_sym, period=yf_per, interval=interval, progress=False, auto_adjust=False, threads=False, timeout=8)
        if df is None or df.empty:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().sort_index(ascending=True)
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        return df
    except Exception:
        return pd.DataFrame()


def compute_macro_state() -> dict:
    def _trend(sym: str) -> str:
        df = fetch_ohlcv(sym, "1d", "2y")
        if df.empty or len(df) < 60:
            return "محايد"
        c = df["Close"]
        cur = float(c.iloc[-1])
        e50 = float(c.ewm(span=50, adjust=False).mean().iloc[-1])
        e200 = float(c.ewm(span=min(200, len(c)), adjust=False).mean().iloc[-1])
        if cur > e50 > e200:
            return "صاعد"
        if cur < e50 < e200:
            return "هابط"
        return "محايد"

    s_t, q_t = _trend("SPY"), _trend("QQQ")
    return {"spy": s_t, "qqq": q_t}


def _align_label(direction: str, macro: dict) -> str:
    s_t, q_t = macro.get("spy", "محايد"), macro.get("qqq", "محايد")
    want = "صاعد" if direction == "شراء" else "هابط"
    if s_t == want and q_t == want:
        return "مع الاتجاه 🟢"
    if s_t == want or q_t == want:
        return "محايد 🟡"
    return "عكس الاتجاه 🔴"


# ==============================================================================
# Core Unicorn 1H/1D Detection (Matches Proven Backtest + 5R TP1 Cap)
# ==============================================================================
def _sw_lows(lows: np.ndarray, wing: int = 3) -> list[int]:
    return [i for i in range(wing, len(lows) - wing) if lows[i] == np.min(lows[i - wing:i + wing + 1])]


def _sw_highs(highs: np.ndarray, wing: int = 3) -> list[int]:
    return [i for i in range(wing, len(highs) - wing) if highs[i] == np.max(highs[i - wing:i + wing + 1])]


def _htf_ok(htf_df: pd.DataFrame, price: float, direction: str) -> tuple[bool, str]:
    if htf_df is None or len(htf_df) < 15:
        return False, "1D غير متاح"
    recent = htf_df.iloc[-30:]
    highs, lows = recent["High"].to_numpy(), recent["Low"].to_numpy()
    for i in range(len(recent) - 1, 2, -1):
        if direction == "شراء" and lows[i] > highs[i - 2]:
            if float(highs[i - 2]) * 0.985 <= price <= float(lows[i]) * 1.02:
                return True, "متوافق مع FVG 1D"
        elif direction == "بيع" and highs[i] < lows[i - 2]:
            if float(highs[i]) * 0.98 <= price <= float(lows[i - 2]) * 1.015:
                return True, "متوافق مع FVG 1D"
    return False, "خارج FVG 1D"


def detect_unicorn_swing(df_1h: pd.DataFrame, htf_1d: pd.DataFrame, direction: str) -> dict | None:
    if df_1h is None or len(df_1h) < 40:
        return None
    work = df_1h.iloc[-120:].copy()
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
            entry = round(o_hi, 2)
            sl = round((min(b_lo, sweep_low) if (entry - sweep_low) <= (entry - b_lo) * 1.35 else b_lo) * 0.9985, 2)
            if sl >= entry:
                continue
            risk = entry - sl
            opp = [float(highs[h]) for h in sw_h if h < piv_idx and highs[h] > entry * 1.004]
            raw_t1 = max(min(opp) if opp else float(max(highs[mss_idx], piv_high * 1.005)), entry + 2.0 * risk)
            t1 = round(min(raw_t1, entry + MAX_TP1_R * risk), 2)
            t2 = round(min(max(t1 * 1.015, entry + 3.0 * risk), entry + (MAX_TP1_R + 2.0) * risk), 2)
            if (f_idx + 1 < n and float(np.max(highs[f_idx + 1:])) >= t1) or abs((cur - o_hi) / entry) * 100 > 5.0:
                continue
            htf_yes, htf_note = _htf_ok(htf_1d, o_lo, "شراء")
            score_100 = min(100, 45 + (20 if body_r >= 0.62 else (14 if body_r >= 0.50 else 8)) + (20 if htf_yes else 0) + 15)
            return {
                "direction": "شراء", "oz_str": f"{o_lo:.2f} - {o_hi:.2f}", "fvg_str": htf_note,
                "entry": entry, "stop_loss": sl, "target_1": t1, "target_2": t2,
                "risk": risk, "rr_ratio": round((t1 - entry) / risk, 2),
                "score_100": score_100, "in_zone": o_lo <= cur <= o_hi * 1.003,
            }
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
            entry = round(o_lo, 2)
            sl = round((max(b_hi, sweep_high) if (sweep_high - entry) <= (b_hi - entry) * 1.35 else b_hi) * 1.0015, 2)
            if sl <= entry:
                continue
            risk = sl - entry
            opp = [float(lows[l]) for l in sw_l if l < piv_idx and lows[l] < entry * 0.996]
            raw_t1 = min(max(opp) if opp else float(min(lows[mss_idx], piv_low * 0.995)), entry - 2.0 * risk)
            t1 = round(max(raw_t1, entry - MAX_TP1_R * risk), 2)
            t2 = round(max(min(t1 * 0.985, entry - 3.0 * risk), entry - (MAX_TP1_R + 2.0) * risk), 2)
            if (f_idx + 1 < n and float(np.min(lows[f_idx + 1:])) <= t1) or abs((o_lo - cur) / entry) * 100 > 5.0:
                continue
            htf_yes, htf_note = _htf_ok(htf_1d, o_hi, "بيع")
            score_100 = min(100, 45 + (20 if body_r >= 0.62 else (14 if body_r >= 0.50 else 8)) + (20 if htf_yes else 0) + 15)
            return {
                "direction": "بيع", "oz_str": f"{o_lo:.2f} - {o_hi:.2f}", "fvg_str": htf_note,
                "entry": entry, "stop_loss": sl, "target_1": t1, "target_2": t2,
                "risk": risk, "rr_ratio": round((entry - t1) / risk, 2),
                "score_100": score_100, "in_zone": o_lo * 0.997 <= cur <= o_hi,
            }
    return None


def analyze_symbol(sym: str, macro: dict) -> list[dict]:
    df_1h = fetch_ohlcv(sym, EXEC_TF, "60d")
    df_1d = fetch_ohlcv(sym, HTF_TF, "2y")
    if df_1h.empty or len(df_1h) < 40:
        return []
    out = []
    for direction in ("شراء", "بيع"):
        r = detect_unicorn_swing(df_1h, df_1d, direction)
        if not r or r["score_100"] < MIN_UNICORN_SCORE:
            continue
        score_10 = max(1, min(10, int(round(r["score_100"] / 10.0))))
        size_m = 1.0 if r["score_100"] >= 80 else 0.5
        risk_usd = round(ACCOUNT_SIZE * (RISK_PCT / 100.0) * size_m, 2)
        shares = max(1, int(math.floor(risk_usd / max(r["risk"], 1e-6))))
        out.append({
            "symbol": sym,
            "direction": direction,
            "market_align": _align_label(direction, macro),
            "ob_zone_str": r["oz_str"],
            "fvg_zone_str": r["fvg_str"],
            "score_10": score_10,
            "score_100": r["score_100"],
            "size_label": "حجم كامل (A+)" if r["score_100"] >= 80 else "نصف حجم (B)",
            "shares": shares,
            "risk_usd": risk_usd,
            "entry": r["entry"],
            "stop_loss": r["stop_loss"],
            "sl_pct": round((r["risk"] / r["entry"]) * 100.0, 2),
            "target_1": r["target_1"],
            "target_2": r["target_2"],
            "tp1_pct": round(abs((r["target_1"] - r["entry"]) / r["entry"]) * 100.0, 2),
            "rr_ratio": r["rr_ratio"],
            "init_status": "نشطة" if r["in_zone"] else "بانتظار الدخول ⏳",
            "notes": f"Unicorn Swing 1H/1D ({r['score_100']}%)",
        })
    return out


def update_open_trades(df: pd.DataFrame, sent: set[str]) -> tuple[bool, bool]:
    changed, keys_changed = False, False
    active_mask = df["status"].isin(["نشطة", "بانتظار الدخول ⏳"])
    for idx in df[active_mask].index.tolist():
        sym = str(df.at[idx, "symbol"])
        direction = str(df.at[idx, "direction"])
        entry = float(df.at[idx, "entry"])
        sl = float(df.at[idx, "stop_loss"])
        t1 = float(df.at[idx, "target_1"])
        curr_st = str(df.at[idx, "status"])

        bars = fetch_ohlcv(sym, EXEC_TF, "15d")
        if bars.empty:
            continue
        last_high = float(bars["High"].iloc[-4:].max())
        last_low = float(bars["Low"].iloc[-4:].min())

        if curr_st == "بانتظار الدخول ⏳":
            try:
                odt = pd.to_datetime(str(df.at[idx, "open_time"]))
                if (datetime.now() - odt) >= timedelta(days=PENDING_EXPIRE_DAYS):
                    df.at[idx, "status"] = "ملغاة (انتهت الصلاحية) ⚪"
                    df.at[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                    changed = True
                    continue
            except Exception:
                pass
            if (direction == "شراء" and last_low <= entry) or (direction == "بيع" and last_high >= entry):
                curr_st = "نشطة"
                df.at[idx, "status"] = "نشطة"
                changed = True

        if curr_st == "نشطة":
            hit_sl = (direction == "شراء" and last_low <= sl) or (direction == "بيع" and last_high >= sl)
            hit_t1 = (direction == "شراء" and last_high >= t1) or (direction == "بيع" and last_low <= t1)
            if hit_sl:
                df.at[idx, "status"] = "وقف خسارة ❌"
                df.at[idx, "exit_price"] = sl
                df.at[idx, "pnl_pct"] = round(((sl - entry) / entry * 100.0) * (1 if direction == "شراء" else -1), 2)
                df.at[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                changed = True
                ckey = f"CLOSE|{df.at[idx, 'id']}|SL"
                if ckey not in sent:
                    if send_telegram(f"🛑 <b>وقف خسارة SWING — {sym} ({direction})</b> عند <code>{sl}</code>"):
                        sent.add(ckey)
                        keys_changed = True
            elif hit_t1:
                df.at[idx, "tp1_hit"] = True
                df.at[idx, "status"] = "هدف 1 ✅"
                df.at[idx, "exit_price"] = t1
                df.at[idx, "pnl_pct"] = round(abs((t1 - entry) / entry * 100.0), 2)
                df.at[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                changed = True
                t1k = f"CLOSE|{df.at[idx, 'id']}|TP1"
                if t1k not in sent:
                    if send_telegram(f"🎯 <b>هدف 1 SWING تحقق — {sym} ({direction})</b> عند <code>{t1}</code>"):
                        sent.add(t1k)
                        keys_changed = True
    return changed, keys_changed


def main() -> None:
    macro = compute_macro_state()
    df = pd.read_csv(TRADES_FILE) if os.path.exists(TRADES_FILE) else pd.DataFrame(columns=TRADE_COLUMNS)
    for c in TRADE_COLUMNS:
        if c not in df.columns:
            df[c] = ""
    # Force explicit dtypes so Pandas never crashes writing strings into all-NaN float64 columns
    str_cols = ("symbol", "direction", "market_align", "open_time", "close_time", "ob_zone", "fvg_zone", "size_label", "status", "notes")
    for c in str_cols:
        df[c] = df[c].fillna("").astype(str)
    num_cols = ("risk_usd", "entry", "stop_loss", "target_1", "target_2", "rr_ratio", "exit_price", "pnl_pct")
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    df["shares"] = pd.to_numeric(df["shares"], errors="coerce").fillna(0).astype(int)
    df["score_10"] = pd.to_numeric(df["score_10"], errors="coerce").fillna(0).astype(int)
    df["tp1_hit"] = df["tp1_hit"].astype(str).str.lower().isin(["true", "1", "yes"])
    sent = set(pd.read_csv(ALERTS_LOG_FILE)["alert_key"].dropna().astype(str).tolist()) if os.path.exists(ALERTS_LOG_FILE) else set()
    changed, keys_changed = update_open_trades(df, sent)

    with ThreadPoolExecutor(max_workers=6) as ex:
        for res_list in ex.map(lambda s: analyze_symbol(s, macro), WATCHLIST):
            for it in res_list:
                akey = f"UNI|{it['symbol']}|{it['direction']}|{it['ob_zone_str']}"
                if it["score_100"] >= MIN_ALERT_SCORE and akey not in sent:
                    msg = (
                        f"🦄 <b>CARLOS SWING (Unicorn 1H/1D) — {it['symbol']} ({it['direction']})</b>\n"
                        f"⭐ التقييم: <b>{it['score_100']}% ({it['score_10']}/10)</b> | {it['init_status']} | {it['market_align']}\n"
                        f"📥 الدخول: <code>{it['entry']}</code> | 🛑 الوقف: <code>{it['stop_loss']}</code> ({it['sl_pct']}%)\n"
                        f"🎯 هدف 1: <code>{it['target_1']}</code> (+{it['tp1_pct']}% | <b>1:{it['rr_ratio']}</b>)\n"
                        f"🏁 هدف 2: <code>{it['target_2']}</code> | 📦 الحجم: <b>{it['shares']} سهم</b> (${it['risk_usd']})"
                    )
                    if send_telegram(msg):
                        sent.add(akey)
                        keys_changed = True

                active_same = df[
                    (df["symbol"] == it["symbol"])
                    & (df["direction"] == it["direction"])
                    & (df["status"].isin(["نشطة", "بانتظار الدخول ⏳"]))
                ]
                same_ob = df[
                    (df["symbol"] == it["symbol"])
                    & (df["direction"] == it["direction"])
                    & (df["ob_zone"].astype(str).str.strip() == str(it["ob_zone_str"]).strip())
                ]
                in_cooldown = False
                sl_recent = df[
                    (df["symbol"] == it["symbol"])
                    & (df["direction"] == it["direction"])
                    & (df["status"].astype(str).str.contains("وقف", na=False))
                ]
                if not sl_recent.empty:
                    sl_dts = pd.to_datetime(sl_recent["close_time"], errors="coerce").dropna()
                    if not sl_dts.empty and (datetime.now() - sl_dts.max()) < timedelta(hours=SL_COOLDOWN_HOURS):
                        in_cooldown = True

                if active_same.empty and same_ob.empty and not in_cooldown:
                    row = {
                        "id": int(time.time() * 1000),
                        "symbol": it["symbol"],
                        "direction": it["direction"],
                        "market_align": it["market_align"],
                        "open_time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        "close_time": "",
                        "ob_zone": it["ob_zone_str"],
                        "fvg_zone": it["fvg_zone_str"],
                        "score_10": it["score_10"],
                        "size_label": it["size_label"],
                        "shares": it["shares"],
                        "risk_usd": it["risk_usd"],
                        "entry": it["entry"],
                        "stop_loss": it["stop_loss"],
                        "target_1": it["target_1"],
                        "target_2": it["target_2"],
                        "rr_ratio": it["rr_ratio"],
                        "tp1_hit": False,
                        "exit_price": np.nan,
                        "status": it["init_status"],
                        "pnl_pct": 0.0,
                        "notes": it["notes"],
                    }
                    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
                    changed = True

    if changed or not os.path.exists(TRADES_FILE):
        df[TRADE_COLUMNS].to_csv(TRADES_FILE, index=False)
    if keys_changed or not os.path.exists(ALERTS_LOG_FILE):
        pd.DataFrame({"alert_key": sorted(sent)[-300:]}).to_csv(ALERTS_LOG_FILE, index=False)
    print(f"Done [CARLOS SWING UNICORN 1H/1D]: {len(df)} total trades | SPY={macro['spy']} | QQQ={macro['qqq']}")


if __name__ == "__main__":
    main()
