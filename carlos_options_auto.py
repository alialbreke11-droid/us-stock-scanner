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
# اوبشن كارلوس ⚡️ — التشغيل التلقائي 24/7 (GitHub Actions)
# ==============================================================================
OPTIONS_TRADES_FILE = "carlos_options_trades.csv"
ALERTS_LOG_FILE = "carlos_options_alerts_log.csv"
UNICORN_TRADES_FILE = "unicorn_trades.csv"
SWING_TRADES_FILE = "carlos_swing_trades.csv"

MIN_TERMINAL_SCORE = 70
MIN_SWING_SCORE = 6
EXCLUDE_COUNTER_TREND = True
MAX_DTE = 8
ACCOUNT_SIZE = 10000.0
RISK_PCT = 1.0
HARD_SL_PCT = 35.0
TP1_PCT = 45.0
TP2_PCT = 90.0

TRADE_COLUMNS = [
    "id",
    "source",
    "symbol",
    "opt_type",
    "contract_symbol",
    "expiry",
    "dte",
    "strike",
    "delta",
    "iv_pct",
    "market_align",
    "open_time",
    "close_time",
    "stock_entry",
    "stock_sl",
    "opt_entry",
    "opt_sl",
    "opt_tp1",
    "opt_tp2",
    "contracts",
    "risk_usd",
    "tp1_hit",
    "exit_price",
    "status",
    "pnl_pct",
    "notes",
]

INDEX_YF_MAP = {
    "SPX": "^SPX",
    "^SPX": "^SPX",
    "NDX": "^NDX",
    "^NDX": "^NDX",
}


def _display_symbol(symbol: str) -> str:
    s = str(symbol or "").upper().strip()
    if s in ("^SPX", "SPX"):
        return "SPX"
    if s in ("^NDX", "NDX"):
        return "NDX"
    return s


def _yf_option_ticker(symbol: str) -> str:
    s = str(symbol or "").upper().strip()
    return INDEX_YF_MAP.get(s, s)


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
            headers={"Content-Type": "application/json", "User-Agent": "CARLOS-OPTIONS-AUTO"},
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            return resp.status == 200
    except Exception:
        return False


def load_alerts_log() -> set[str]:
    if not os.path.exists(ALERTS_LOG_FILE):
        return set()
    try:
        df = pd.read_csv(ALERTS_LOG_FILE)
        return set(df["alert_key"].astype(str).tolist()) if "alert_key" in df.columns else set()
    except Exception:
        return set()


def save_alerts_log(keys: set[str]) -> None:
    pd.DataFrame({"alert_key": sorted(keys)}).to_csv(ALERTS_LOG_FILE, index=False)


def load_option_trades() -> pd.DataFrame:
    if not os.path.exists(OPTIONS_TRADES_FILE):
        return pd.DataFrame(columns=TRADE_COLUMNS)
    try:
        df = pd.read_csv(OPTIONS_TRADES_FILE)
    except Exception:
        return pd.DataFrame(columns=TRADE_COLUMNS)
    for col in TRADE_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    str_cols = ("source", "symbol", "opt_type", "contract_symbol", "expiry", "market_align", "open_time", "close_time", "status", "notes")
    for col in str_cols:
        df[col] = df[col].fillna("").astype(str)
    num_cols = ("strike", "delta", "iv_pct", "stock_entry", "stock_sl", "opt_entry", "opt_sl", "opt_tp1", "opt_tp2", "risk_usd", "exit_price", "pnl_pct")
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    for col in ("dte", "contracts"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    df["tp1_hit"] = df["tp1_hit"].astype(str).str.lower().isin(["true", "1", "yes"])
    df["market_align"] = df["market_align"].replace("", "غير مصنف")
    return df[TRADE_COLUMNS]


def save_option_trades(df: pd.DataFrame) -> None:
    df.to_csv(OPTIONS_TRADES_FILE, index=False, encoding="utf-8-sig")


def get_live_stock_price(symbol: str) -> float | None:
    s = _display_symbol(symbol)
    is_idx = s in ("SPX", "NDX")
    key = os.environ.get("ALPACA_API_KEY", "").strip()
    sec = os.environ.get("ALPACA_SECRET_KEY", "").strip()
    if not is_idx and key and sec:
        try:
            start_iso = (datetime.utcnow() - timedelta(days=4)).strftime("%Y-%m-%dT%H:%M:%SZ")
            url = f"https://data.alpaca.markets/v2/stocks/{s}/bars?timeframe=1Min&start={start_iso}&limit=5&feed=iex&adjustment=raw&sort=desc"
            req = urllib.request.Request(url, headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec, "User-Agent": "CARLOS-OPTIONS-AUTO"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                bars = json.loads(resp.read().decode("utf-8")).get("bars") or []
            if bars:
                return round(float(bars[0]["c"]), 2)
        except Exception:
            pass
    yf_cands = ["^SPX", "^GSPC"] if s == "SPX" else (["^NDX"] if s == "NDX" else [s])
    for yf_sym in yf_cands:
        try:
            df = yf.download(yf_sym, period="5d", interval="15m", progress=False, auto_adjust=False, threads=False, timeout=8)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if not df.empty:
                return round(float(df["Close"].iloc[-1]), 2)
        except Exception:
            continue
    return None


def get_live_option_price(symbol: str, expiry: str, strike: float, opt_type: str, contract_symbol: str) -> float | None:
    try:
        ch = yf.Ticker(_yf_option_ticker(symbol)).option_chain(expiry)
        df = ch.calls if opt_type == "Call" else ch.puts
        if df is None or df.empty:
            return None
        row = df[df["contractSymbol"] == contract_symbol] if contract_symbol else pd.DataFrame()
        if row.empty:
            row = df[df["strike"] == strike]
        if row.empty:
            return None
        r = row.iloc[0]
        bid, ask, last_p = float(r.get("bid") or 0), float(r.get("ask") or 0), float(r.get("lastPrice") or 0)
        return round((bid + ask) / 2.0, 2) if (bid > 0 and ask > 0) else (round(last_p, 2) if last_p > 0 else None)
    except Exception:
        return None


def select_best_option_contract(sig: dict) -> dict | None:
    s = _display_symbol(sig["symbol"])
    yf_sym = _yf_option_ticker(s)
    if s.endswith("-USD") or "=" in s or (s.startswith("^") and yf_sym not in ("^SPX", "^NDX")):
        return None
    stock_entry = float(sig["stock_entry"])
    stock_sl = float(sig["stock_sl"])
    spot = get_live_stock_price(s) or stock_entry
    if not spot or spot <= 0:
        return None

    opt_type = "Call" if sig["direction"] == "شراء" else "Put"
    ref_price = stock_entry if stock_entry > 0 else spot

    try:
        tk = yf.Ticker(yf_sym)
        exps = tk.options
        if not exps:
            return None
        now_dt = datetime.utcnow()
        exp_cands = []
        for e in exps:
            d_dt = datetime.strptime(e, "%Y-%m-%d")
            dte = (d_dt.date() - now_dt.date()).days
            if 1 <= dte <= MAX_DTE:
                exp_cands.append((dte, e, dte))
        if not exp_cands:
            for e in exps:
                d_dt = datetime.strptime(e, "%Y-%m-%d")
                dte = (d_dt.date() - now_dt.date()).days
                if dte >= 1:
                    exp_cands.append((dte, e, dte))
        if not exp_cands:
            return None
        exp_cands.sort(key=lambda x: x[0])

        for _, exp_str, dte in exp_cands[:2]:
            chain = tk.option_chain(exp_str)
            df_c = chain.calls if opt_type == "Call" else chain.puts
            if df_c is None or df_c.empty:
                continue

            df_c = df_c.copy()
            df_c["strike"] = pd.to_numeric(df_c["strike"], errors="coerce")
            df_c = df_c.dropna(subset=["strike"])
            df_c = df_c[df_c["strike"] > 0]
            if df_c.empty:
                continue

            if opt_type == "Put":
                sub = df_c[df_c["strike"] <= ref_price]
                if sub.empty:
                    sub = df_c
                sub = sub.assign(_dist=(ref_price - sub["strike"]).abs()).sort_values(by=["_dist", "strike"], ascending=[True, False])
            else:
                sub = df_c[df_c["strike"] >= ref_price]
                if sub.empty:
                    sub = df_c
                sub = sub.assign(_dist=(sub["strike"] - ref_price).abs()).sort_values(by=["_dist", "strike"], ascending=[True, True])

            row = sub.iloc[0]
            strike = float(row["strike"])
            bid = float(row.get("bid") or 0)
            ask = float(row.get("ask") or 0)
            last_p = float(row.get("lastPrice") or 0)
            mid = round((bid + ask) / 2.0, 2) if (bid > 0 and ask > 0) else round(last_p, 2)
            if mid <= 0:
                mid = 0.05

            opt_sl = round(mid * (1.0 - HARD_SL_PCT / 100.0), 2)
            opt_tp1 = round(mid * (1.0 + TP1_PCT / 100.0), 2)
            opt_tp2 = round(mid * (1.0 + TP2_PCT / 100.0), 2)
            risk_per_contract = max((mid - opt_sl) * 100.0, 1.0)
            max_risk_usd = ACCOUNT_SIZE * (RISK_PCT / 100.0)
            contracts = max(1, int(math.floor(max_risk_usd / risk_per_contract)))
            actual_risk = round(contracts * risk_per_contract, 2)

            return {
                "source": sig["source"],
                "symbol": s,
                "spot": spot,
                "opt_type": opt_type,
                "contract_symbol": str(row.get("contractSymbol", "")),
                "expiry": exp_str,
                "dte": dte,
                "strike": strike,
                "delta": 0.0,
                "iv_pct": 0.0,
                "market_align": sig["market_align"],
                "stock_entry": stock_entry,
                "stock_sl": stock_sl,
                "opt_entry": mid,
                "opt_sl": opt_sl,
                "opt_tp1": opt_tp1,
                "opt_tp2": opt_tp2,
                "contracts": contracts,
                "risk_usd": actual_risk,
                "is_ready": sig["is_ready"],
                "score_lbl": sig["score_lbl"],
            }
        return None
    except Exception:
        return None


def load_upstream_signals() -> list[dict]:
    signals = []
    if os.path.exists(UNICORN_TRADES_FILE):
        try:
            df_u = pd.read_csv(UNICORN_TRADES_FILE)
            if not df_u.empty:
                df_u["status"] = df_u.get("status", "").astype(str).str.strip()
                df_u["score"] = pd.to_numeric(df_u.get("score", 0), errors="coerce").fillna(0).astype(int)
                sub_u = df_u[(df_u["status"].isin(["نشطة", "بانتظار الدخول ⏳"])) & (df_u["score"] >= MIN_TERMINAL_SCORE)]
                for _, r in sub_u.iterrows():
                    sym = _display_symbol(r.get("symbol", ""))
                    align = str(r.get("market_align", "غير مصنف")).strip() or "غير مصنف"
                    if not sym or sym.endswith("-USD") or "=" in sym:
                        continue
                    if EXCLUDE_COUNTER_TREND and "عكس الاتجاه" in align:
                        continue
                    signals.append({
                        "source": "CARLOS TERMINAL 🫆",
                        "symbol": sym,
                        "direction": str(r.get("direction", "شراء")).strip(),
                        "stock_entry": float(r.get("entry") or 0),
                        "stock_sl": float(r.get("stop_loss") or 0),
                        "market_align": align,
                        "is_ready": (str(r.get("status", "")).strip() == "نشطة"),
                        "score_lbl": f"{int(r['score'])}%",
                    })
        except Exception:
            pass

    if os.path.exists(SWING_TRADES_FILE):
        try:
            df_s = pd.read_csv(SWING_TRADES_FILE)
            if not df_s.empty:
                df_s["status"] = df_s.get("status", "").astype(str).str.strip()
                df_s["score_10"] = pd.to_numeric(df_s.get("score_10", 0), errors="coerce").fillna(0).astype(int)
                sub_s = df_s[(df_s["status"].isin(["نشطة", "بانتظار الدخول ⏳"])) & (df_s["score_10"] >= MIN_SWING_SCORE)]
                for _, r in sub_s.iterrows():
                    sym = _display_symbol(r.get("symbol", ""))
                    align = str(r.get("market_align", "غير مصنف")).strip() or "غير مصنف"
                    if not sym:
                        continue
                    if EXCLUDE_COUNTER_TREND and "عكس الاتجاه" in align:
                        continue
                    signals.append({
                        "source": "CARLOS SWING 💰",
                        "symbol": sym,
                        "direction": str(r.get("direction", "شراء")).strip(),
                        "stock_entry": float(r.get("entry") or 0),
                        "stock_sl": float(r.get("stop_loss") or 0),
                        "market_align": align,
                        "is_ready": (str(r.get("status", "")).strip() == "نشطة"),
                        "score_lbl": f"{int(r['score_10'])}/10",
                    })
        except Exception:
            pass
    return signals


def main() -> None:
    df = load_option_trades()
    sent_keys = load_alerts_log()
    changed = False
    log_changed = False

    # 1. تحديث العقود المفتوحة
    active_mask = df["status"].isin(["نشط", "بانتظار دخول السهم ⏳", "هدف 1 (نصف + BE) 🎯"])
    for idx in df[active_mask].index.tolist():
        sym = str(df.at[idx, "symbol"])
        opt_type = str(df.at[idx, "opt_type"])
        exp = str(df.at[idx, "expiry"])
        strike = float(df.at[idx, "strike"])
        csym = str(df.at[idx, "contract_symbol"])
        st_entry = float(df.at[idx, "stock_entry"])
        st_sl = float(df.at[idx, "stock_sl"])
        op_entry = float(df.at[idx, "opt_entry"])
        op_sl = float(df.at[idx, "opt_sl"])
        op_tp1 = float(df.at[idx, "opt_tp1"])
        op_tp2 = float(df.at[idx, "opt_tp2"])
        tp1_done = bool(df.at[idx, "tp1_hit"])
        curr_st = str(df.at[idx, "status"])

        spot = get_live_stock_price(sym)
        if curr_st == "بانتظار دخول السهم ⏳" and spot and st_entry > 0:
            if (opt_type == "Call" and spot <= st_entry) or (opt_type == "Put" and spot >= st_entry):
                curr_st = "نشط"
                df.at[idx, "status"] = "نشط"
                changed = True

        if curr_st in ("نشط", "هدف 1 (نصف + BE) 🎯"):
            stock_sl_hit = False
            if spot and st_sl > 0:
                if (opt_type == "Call" and spot <= st_sl) or (opt_type == "Put" and spot >= st_sl):
                    stock_sl_hit = True

            cur_opt_p = get_live_option_price(sym, exp, strike, opt_type, csym)
            if cur_opt_p is None:
                continue

            eff_sl = op_entry if tp1_done else op_sl
            if stock_sl_hit or cur_opt_p <= eff_sl:
                pnl = ((cur_opt_p - op_entry) / max(op_entry, 0.01)) * 100.0
                if tp1_done:
                    pnl = 0.5 * ((op_tp1 - op_entry) / op_entry) * 100.0 + 0.5 * pnl
                new_st = "إغلاق على الدخول 🟡" if tp1_done else "وقف خسارة ❌"
                df.at[idx, "status"] = new_st
                df.at[idx, "exit_price"] = cur_opt_p
                df.at[idx, "pnl_pct"] = round(pnl, 2)
                df.at[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                changed = True
                ckey = f"CLOSE|{df.at[idx, 'id']}|{new_st}"
                if ckey not in sent_keys:
                    if send_telegram(f"⚡ <b>إغلاق عقد — {sym} ({strike} {opt_type})</b>\nالحالة: <b>{new_st}</b> | العائد: <b>{round(pnl, 2):+.2f}%</b>"):
                        sent_keys.add(ckey)
                        log_changed = True
                continue

            if not tp1_done and cur_opt_p >= op_tp1:
                df.at[idx, "tp1_hit"] = True
                df.at[idx, "status"] = "هدف 1 (نصف + BE) 🎯"
                df.at[idx, "pnl_pct"] = round(0.5 * ((op_tp1 - op_entry) / op_entry) * 100.0, 2)
                changed = True
                tkey = f"TP1|{df.at[idx, 'id']}"
                if tkey not in sent_keys:
                    if send_telegram(f"🎯 <b>هدف 1 تحقق — {sym} ({strike} {opt_type})</b>\nتم جني نصف الكمية ونقل الوقف للدخول (<code>${op_entry}</code>)."):
                        sent_keys.add(tkey)
                        log_changed = True

            if cur_opt_p >= op_tp2:
                pnl = 0.5 * ((op_tp1 - op_entry) / op_entry) * 100.0 + 0.5 * ((op_tp2 - op_entry) / op_entry) * 100.0
                df.at[idx, "status"] = "هدف 2 ✅"
                df.at[idx, "exit_price"] = op_tp2
                df.at[idx, "pnl_pct"] = round(pnl, 2)
                df.at[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                changed = True
                t2key = f"TP2|{df.at[idx, 'id']}"
                if t2key not in sent_keys:
                    if send_telegram(f"✅ <b>هدف 2 كامل — {sym} ({strike} {opt_type})</b>\nالعائد الإجمالي: <b>{round(pnl, 2):+.2f}%</b>"):
                        sent_keys.add(t2key)
                        log_changed = True

    # 2. جلب وتسجيل العقود الجديدة من الشاشتين
    sigs = load_upstream_signals()
    if sigs:
        with ThreadPoolExecutor(max_workers=6) as ex:
            results = list(ex.map(select_best_option_contract, sigs))
        for c in results:
            if not c:
                continue
            active_same = df[
                (df["symbol"] == c["symbol"])
                & (df["opt_type"] == c["opt_type"])
                & (df["source"] == c["source"])
                & (df["status"].isin(["نشط", "بانتظار دخول السهم ⏳", "هدف 1 (نصف + BE) 🎯"]))
            ]
            same_setup = df[
                (df["symbol"] == c["symbol"])
                & (df["opt_type"] == c["opt_type"])
                & (df["source"] == c["source"])
                & (
                    (df["contract_symbol"].astype(str).str.strip() == str(c["contract_symbol"]).strip())
                    | ((df["stock_entry"] - float(c["stock_entry"])).abs() < 0.01)
                )
            ]
            in_cooldown = False
            cool_h = 48 if "SWING" in str(c["source"]) else 12
            sl_recent = df[
                (df["symbol"] == c["symbol"])
                & (df["opt_type"] == c["opt_type"])
                & (df["source"] == c["source"])
                & (df["status"].astype(str).str.contains("وقف", na=False))
            ]
            if not sl_recent.empty:
                sl_dts = pd.to_datetime(sl_recent["close_time"], errors="coerce").dropna()
                if not sl_dts.empty and (datetime.now() - sl_dts.max()) < timedelta(hours=cool_h):
                    in_cooldown = True
            if active_same.empty and same_setup.empty and not in_cooldown:
                init_st = "نشط" if c["is_ready"] else "بانتظار دخول السهم ⏳"
                new_row = {
                    "id": int(time.time() * 1000),
                    "source": c["source"],
                    "symbol": c["symbol"],
                    "opt_type": c["opt_type"],
                    "contract_symbol": c["contract_symbol"],
                    "expiry": c["expiry"],
                    "dte": int(c["dte"]),
                    "strike": float(c["strike"]),
                    "delta": 0.0,
                    "iv_pct": 0.0,
                    "market_align": c["market_align"],
                    "open_time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "close_time": "",
                    "stock_entry": float(c["stock_entry"]),
                    "stock_sl": float(c["stock_sl"]),
                    "opt_entry": float(c["opt_entry"]),
                    "opt_sl": float(c["opt_sl"]),
                    "opt_tp1": float(c["opt_tp1"]),
                    "opt_tp2": float(c["opt_tp2"]),
                    "contracts": int(c["contracts"]),
                    "risk_usd": float(c["risk_usd"]),
                    "tp1_hit": False,
                    "exit_price": np.nan,
                    "status": init_st,
                    "pnl_pct": 0.0,
                    "notes": "",
                }
                df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
                changed = True
                time.sleep(0.01)

                if c["is_ready"]:
                    akey = f"OPEN|{c['contract_symbol']}|{c['source']}|{datetime.utcnow().strftime('%Y-%m-%d')}"
                    if akey not in sent_keys:
                        msg = (
                            f"⚡ <b>اوبشن كارلوس — {c['symbol']} ({c['opt_type']})</b>\n"
                            f"🔗 المصدر: {c['source']} ({c['score_lbl']}) | {c['market_align']}\n"
                            f"📄 العقد: <code>{c['strike']} {c['opt_type']}</code> | انتهاء <b>{c['expiry']}</b> ({c['dte']} يوم)\n"
                            f"💵 سعر العقد: <code>${c['opt_entry']}</code>\n"
                            f"🛑 وقف العقد: <code>${c['opt_sl']}</code> (أو وقف السهم <code>${c['stock_sl']}</code>)\n"
                            f"✅ هدف 1: <code>${c['opt_tp1']}</code> | هدف 2: <code>${c['opt_tp2']}</code>\n"
                            f"📦 الحجم: <b>{c['contracts']} عقد</b> (مخاطرة ${c['risk_usd']})"
                        )
                        if send_telegram(msg):
                            sent_keys.add(akey)
                            log_changed = True

    if changed or not os.path.exists(OPTIONS_TRADES_FILE):
        save_option_trades(df)
    if log_changed or not os.path.exists(ALERTS_LOG_FILE):
        save_alerts_log(sent_keys)
    print(f"Done: {len(df)} total option trades, {len(sigs)} upstream signals checked.")


if __name__ == "__main__":
    main()
