import base64
import io
import json
import math
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

# ==============================================================================
# اوبشن كارلوس ⚡️ — منصة عقود الأوبشن الذكية (مرتبطة بـ TERMINAL و SWING)
# ==============================================================================
st.set_page_config(
    page_title="اوبشن كارلوس ⚡️ | CARLOS OPTIONS",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

OPTIONS_TRADES_FILE = "carlos_options_trades.csv"
UNICORN_TRADES_FILE = "unicorn_trades.csv"
SWING_TRADES_FILE = "carlos_swing_trades.csv"
GITHUB_REPO_DEFAULT = "alialbreke11-droid/us-stock-scanner"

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

st.markdown(
    """
    <style>
    .stApp { background-color: #0b1120 !important; color: #f1f5f9 !important; }
    .block-container { direction: rtl; text-align: right; padding-top: 1.3rem !important; }
    h1 { font-size: 1.5rem !important; color: #f8fafc !important; }
    h2, h3, p, span, label, small, div { color: #e2e8f0; }
    section[data-testid="stSidebar"] { background-color: #0f172a !important; direction: rtl; text-align: right; }
    div[data-testid="stMetric"] {
        background-color: #111a2e !important;
        border: 1px solid #1e293b !important;
        padding: 12px 16px;
        border-radius: 12px;
    }
    div[data-testid="stMetricValue"], div[data-testid="stMetricLabel"] { color: #ffffff !important; }
    button[kind="secondary"], button[data-testid="baseButton-secondary"] {
        background-color: #1e293b !important; color: #f8fafc !important; border: 1px solid #334155 !important;
    }
    [data-baseweb="tab"] { color: #cbd5e1 !important; font-weight: 600; }
    .opt-card {
        background: #111a2e;
        border: 1px solid #1e293b;
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    .pill-green { background:#059669; color:#fff !important; padding:3px 9px; border-radius:8px; font-weight:700; font-size:12px; display:inline-block; margin:1px; }
    .pill-red { background:#dc2626; color:#fff !important; padding:3px 9px; border-radius:8px; font-weight:700; font-size:12px; display:inline-block; margin:1px; }
    .pill-gold { background:#d97706; color:#fff !important; padding:3px 9px; border-radius:8px; font-weight:700; font-size:12px; display:inline-block; margin:1px; }
    .pill-purple { background:#6d28d9; color:#fff !important; padding:3px 9px; border-radius:8px; font-weight:700; font-size:12px; display:inline-block; margin:1px; }
    .pill-neutral { background:#475569; color:#e2e8f0 !important; padding:3px 9px; border-radius:8px; font-weight:700; font-size:12px; display:inline-block; margin:1px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("⚡ اوبشن كارلوس — CARLOS OPTIONS")


# ==============================================================================
# Secrets (GitHub / Alpaca / Telegram)
# ==============================================================================
def _get_gh_config() -> tuple[str, str]:
    try:
        return str(st.secrets.get("GITHUB_TOKEN", "")).strip(), str(st.secrets.get("GITHUB_REPO", GITHUB_REPO_DEFAULT)).strip()
    except Exception:
        return "", GITHUB_REPO_DEFAULT


def _get_alpaca_config() -> tuple[str, str]:
    try:
        return str(st.secrets.get("ALPACA_API_KEY", "")).strip(), str(st.secrets.get("ALPACA_SECRET_KEY", "")).strip()
    except Exception:
        return "", ""


def _get_telegram_config() -> tuple[str, str]:
    try:
        return str(st.secrets.get("TELEGRAM_BOT_TOKEN", "")).strip(), str(st.secrets.get("TELEGRAM_CHAT_ID", "")).strip()
    except Exception:
        return "", ""


def send_telegram_detail(text: str) -> tuple[bool, str]:
    tok, cid = _get_telegram_config()
    if not tok or not cid:
        return False, "مفاتيح TELEGRAM_BOT_TOKEN أو TELEGRAM_CHAT_ID غير موجودة في Secrets."
    url = f"https://api.telegram.org/bot{tok}/sendMessage"
    payload = json.dumps({"chat_id": cid, "text": text, "parse_mode": "HTML"}).encode("utf-8")
    try:
        req = urllib.request.Request(url, data=payload, method="POST", headers={"Content-Type": "application/json", "User-Agent": "CARLOS-OPTIONS"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            if resp.status == 200:
                return True, "تم إرسال الإشعار التجريبي بنجاح (HTTP 200)!"
            return False, f"HTTP {resp.status}"
    except Exception as e:
        return False, str(e)


def send_telegram_message(text: str) -> bool:
    ok, _ = send_telegram_detail(text)
    return ok


def _gh_read_csv(filename: str) -> tuple[pd.DataFrame | None, str | None]:
    token, repo = _get_gh_config()
    if not token:
        return None, None
    url = f"https://api.github.com/repos/{repo}/contents/{filename}"
    try:
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "User-Agent": "CARLOS-OPTIONS"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = base64.b64decode(data["content"]).decode("utf-8-sig")
        return pd.read_csv(io.StringIO(content)), data.get("sha")
    except Exception:
        return None, None


def _gh_write_csv(df: pd.DataFrame, filename: str) -> None:
    token, repo = _get_gh_config()
    if not token:
        return
    url = f"https://api.github.com/repos/{repo}/contents/{filename}"
    sha = None
    try:
        req_get = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "User-Agent": "CARLOS-OPTIONS"})
        with urllib.request.urlopen(req_get, timeout=6) as resp:
            sha = json.loads(resp.read().decode("utf-8")).get("sha")
    except Exception:
        pass
    csv_b64 = base64.b64encode(df.to_csv(index=False).encode("utf-8-sig")).decode("ascii")
    payload = {"message": f"Update {filename}", "content": csv_b64, "branch": "main"}
    if sha:
        payload["sha"] = sha
    try:
        req_put = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), method="PUT",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "Content-Type": "application/json", "User-Agent": "CARLOS-OPTIONS"},
        )
        urllib.request.urlopen(req_put, timeout=8).close()
    except Exception:
        pass


# ==============================================================================
# إدارة سجل عقود الأوبشن
# ==============================================================================
def load_option_trades() -> pd.DataFrame:
    df, _ = _gh_read_csv(OPTIONS_TRADES_FILE)
    if df is None and os.path.exists(OPTIONS_TRADES_FILE):
        try:
            df = pd.read_csv(OPTIONS_TRADES_FILE)
        except Exception:
            df = None
    if df is None:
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
    df.to_csv(OPTIONS_TRADES_FILE, index=False)
    _gh_write_csv(df, OPTIONS_TRADES_FILE)


def add_option_trade(item: dict, init_status: str) -> None:
    df = load_option_trades()
    active_same = df[
        (df["symbol"] == item["symbol"])
        & (df["opt_type"] == item["opt_type"])
        & (df["source"] == item["source"])
        & (df["status"].isin(["نشط", "بانتظار دخول السهم ⏳", "هدف 1 (نصف + BE) 🎯"]))
    ]
    if not active_same.empty:
        return
    new_row = {
        "id": int(time.time() * 1000),
        "source": item["source"],
        "symbol": item["symbol"],
        "opt_type": item["opt_type"],
        "contract_symbol": item["contract_symbol"],
        "expiry": item["expiry"],
        "dte": int(item["dte"]),
        "strike": float(item["strike"]),
        "delta": float(item["delta"]),
        "iv_pct": float(item["iv_pct"]),
        "market_align": item["market_align"],
        "open_time": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "close_time": "",
        "stock_entry": float(item["stock_entry"]),
        "stock_sl": float(item["stock_sl"]),
        "opt_entry": float(item["opt_entry"]),
        "opt_sl": float(item["opt_sl"]),
        "opt_tp1": float(item["opt_tp1"]),
        "opt_tp2": float(item["opt_tp2"]),
        "contracts": int(item["contracts"]),
        "risk_usd": float(item["risk_usd"]),
        "tp1_hit": False,
        "exit_price": np.nan,
        "status": init_status,
        "pnl_pct": 0.0,
        "notes": item.get("spread_note", ""),
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    save_option_trades(df)


# ==============================================================================
# بيانات الأسهم (Alpaca + yfinance) وحساب Black-Scholes Delta & GEX Walls
# ==============================================================================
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


def get_live_stock_price(symbol: str) -> float | None:
    s = _display_symbol(symbol)
    is_idx = s in ("SPX", "NDX")
    key, sec = _get_alpaca_config()
    if not is_idx and key and sec:
        try:
            start_iso = (datetime.utcnow() - timedelta(days=4)).strftime("%Y-%m-%dT%H:%M:%SZ")
            url = f"https://data.alpaca.markets/v2/stocks/{s}/bars?timeframe=1Min&start={start_iso}&limit=5&feed=iex&adjustment=raw&sort=desc"
            req = urllib.request.Request(url, headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec, "User-Agent": "CARLOS-OPTIONS"})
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


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _bs_delta(spot: float, strike: float, t_years: float, iv: float, opt_type: str) -> float:
    if spot <= 0 or strike <= 0 or t_years <= 0 or iv <= 0:
        return 0.5 if opt_type == "Call" else -0.5
    try:
        d1 = (math.log(spot / strike) + 0.5 * (iv ** 2) * t_years) / (iv * math.sqrt(t_years))
        return round(_norm_cdf(d1), 2) if opt_type == "Call" else round(_norm_cdf(d1) - 1.0, 2)
    except Exception:
        return 0.5 if opt_type == "Call" else -0.5


def _bs_gamma(spot: float, strike: float, t_years: float, iv: float) -> float:
    if spot <= 0 or strike <= 0 or t_years <= 0 or iv <= 0:
        return 0.0
    try:
        sqrt_t = math.sqrt(t_years)
        d1 = (math.log(spot / strike) + 0.5 * (iv ** 2) * t_years) / (iv * sqrt_t)
        return (math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)) / (spot * iv * sqrt_t)
    except Exception:
        return 0.0


@st.cache_data(ttl=120)
def select_best_option_contract(
    symbol: str,
    direction: str,
    source_name: str,
    stock_entry: float,
    stock_sl: float,
    market_align: str,
    account_size: float,
    risk_pct: float,
    hard_sl_pct: float,
    tp1_pct: float,
    tp2_pct: float,
    max_spread_pct: float,
    min_oi: int,
    max_dte: int = 8,
) -> dict | None:
    s = _display_symbol(symbol)
    yf_sym = _yf_option_ticker(s)
    if s.endswith("-USD") or "=" in s or (s.startswith("^") and yf_sym not in ("^SPX", "^NDX")):
        return None
    spot = get_live_stock_price(s) or stock_entry
    if not spot or spot <= 0:
        return None

    opt_type = "Call" if direction == "شراء" else "Put"
    ref_price = stock_entry if (stock_entry and stock_entry > 0) else spot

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
            if 1 <= dte <= max_dte:
                exp_cands.append((dte, e, dte))
        if not exp_cands:
            for e in exps:
                d_dt = datetime.strptime(e, "%Y-%m-%d")
                dte = (d_dt.date() - now_dt.date()).days
                if dte >= 1:
                    exp_cands.append((dte, e, dte))
        if not exp_cands:
            return None
        # الأقرب انتهاءً أولاً (يوم/يومين ثم الأسبوعي)
        exp_cands.sort(key=lambda x: x[0])

        # حساب Call Wall / Put Wall من أقرب تاريخين
        call_wall, put_wall = None, None
        call_gex, put_gex = {}, {}
        for _, e_w, d_w in exp_cands[:2]:
            try:
                ch_w = tk.option_chain(e_w)
                t_y = max(d_w / 365.0, 1.0 / 365.0)
                for is_c, df_o in ((True, ch_w.calls), (False, ch_w.puts)):
                    if df_o is None or df_o.empty:
                        continue
                    for _, rw in df_o.iterrows():
                        k = float(rw.get("strike") or 0)
                        oi = float(rw.get("openInterest") or 0)
                        iv = float(rw.get("impliedVolatility") or 0)
                        if oi > 0 and iv > 0.01 and spot * 0.85 <= k <= spot * 1.15:
                            gd = _bs_gamma(spot, k, t_y, iv) * oi * 100.0 * (spot ** 2) * 0.01
                            if is_c:
                                call_gex[k] = call_gex.get(k, 0.0) + gd
                            else:
                                put_gex[k] = put_gex.get(k, 0.0) + gd
            except Exception:
                continue
        if call_gex:
            call_wall = max(call_gex, key=call_gex.get)
        if put_gex:
            put_wall = max(put_gex, key=put_gex.get)

        best_strict = None
        best_flex = None

        # نختار من أقرب تاريخ انتهاء متاح (يوم/يومين أو الأسبوعي الأقرب)
        for _, exp_str, dte in exp_cands[:2]:
            chain = tk.option_chain(exp_str)
            df_c = chain.calls if opt_type == "Call" else chain.puts
            if df_c is None or df_c.empty:
                continue
            t_years = max(dte / 365.0, 1.0 / 365.0)
            has_any_oi = bool((pd.to_numeric(df_c.get("openInterest", 0), errors="coerce").fillna(0) >= min_oi).any())
            for _, row in df_c.iterrows():
                bid = float(row.get("bid") or 0)
                ask = float(row.get("ask") or 0)
                last_p = float(row.get("lastPrice") or 0)
                oi = int(row.get("openInterest") or 0)
                vol = int(row.get("volume") or 0)
                iv = float(row.get("impliedVolatility") or 0)
                strike = float(row.get("strike") or 0)

                mid = round((bid + ask) / 2.0, 2) if (bid > 0 and ask > 0) else round(last_p, 2)
                if mid <= 0.05 or strike <= 0:
                    continue

                # فلتر اتجاه السترايك:
                # Call: أقرب سترايك >= سعر الدخول (أو بهامش 0.5% تحته)
                # Put: أقرب سترايك <= سعر الدخول (أو بهامش 0.5% فوقه)
                if opt_type == "Call":
                    in_dir = strike >= ref_price * 0.995
                else:
                    in_dir = strike <= ref_price * 1.005

                dist_pct = abs(strike - ref_price) / max(ref_price, 0.01) * 100.0
                if dist_pct > 6.0:
                    continue

                spread_pct = ((ask - bid) / mid) * 100.0 if (bid > 0 and ask > 0) else 5.0
                eff_iv = iv if iv > 0.02 else 0.35
                delta = _bs_delta(spot, strike, t_years, eff_iv, opt_type)

                is_strict = (
                    in_dir
                    and (spread_pct <= max_spread_pct)
                    and (not has_any_oi or oi >= min_oi or vol >= 5)
                )
                is_flex = (
                    (spread_pct <= max(max_spread_pct * 2.0, 35.0))
                    and (oi + vol >= 1 or last_p >= 0.05)
                )
                if not is_strict and not is_flex:
                    continue

                wall_warn = ""
                if opt_type == "Call" and call_wall and strike > call_wall:
                    wall_warn = f"⚠️ السترايك أعلى من Call Wall ({call_wall})"
                elif opt_type == "Put" and put_wall and strike < put_wall:
                    wall_warn = f"⚠️ السترايك أدنى من Put Wall ({put_wall})"

                # الأولوية القصوى: أقرب سترايك للسعر + أقرب انتهاء + الاتجاه الصحيح (OTM/ATM)
                dir_bonus = 5000.0 if in_dir else 0.0
                rank_score = dir_bonus - (dist_pct * 1000.0) - (dte * 50.0) - (spread_pct * 5.0)

                def _build_cand(flex_flag: bool) -> dict:
                    opt_sl = round(mid * (1.0 - hard_sl_pct / 100.0), 2)
                    opt_tp1 = round(mid * (1.0 + tp1_pct / 100.0), 2)
                    opt_tp2 = round(mid * (1.0 + tp2_pct / 100.0), 2)
                    risk_per_contract = max((mid - opt_sl) * 100.0, 1.0)
                    max_risk_usd = account_size * (risk_pct / 100.0)
                    contracts = max(1, int(math.floor(max_risk_usd / risk_per_contract)))
                    actual_risk = round(contracts * risk_per_contract, 2)
                    iv_pct = round(iv * 100.0, 1.0)
                    spread_note = "ℹ️ اختيار مرن (سبريد/سيولة أوسع)" if flex_flag else ""
                    if iv_pct >= 60.0:
                        if opt_type == "Call" and call_wall and call_wall > strike:
                            iv_txt = f"💡 IV مرتفع ({iv_pct}%) — يُفضّل Call Debit Spread ({strike}/{call_wall})"
                        elif opt_type == "Put" and put_wall and put_wall < strike:
                            iv_txt = f"💡 IV مرتفع ({iv_pct}%) — يُفضّل Put Debit Spread ({strike}/{put_wall})"
                        else:
                            iv_txt = f"⚠️ IV مرتفع ({iv_pct}%) — انتبه لتآكل القيمة"
                        spread_note = f"{spread_note} | {iv_txt}".strip(" |")
                    return {
                        "rank_score": rank_score,
                        "source": source_name,
                        "symbol": s,
                        "spot": spot,
                        "opt_type": opt_type,
                        "contract_symbol": str(row.get("contractSymbol", "")),
                        "expiry": exp_str,
                        "dte": dte,
                        "strike": strike,
                        "delta": delta,
                        "iv_pct": iv_pct,
                        "oi": oi,
                        "volume": vol,
                        "spread_pct": round(spread_pct, 1),
                        "market_align": market_align,
                        "stock_entry": stock_entry,
                        "stock_sl": stock_sl,
                        "opt_entry": mid,
                        "opt_sl": opt_sl,
                        "opt_tp1": opt_tp1,
                        "opt_tp2": opt_tp2,
                        "contracts": contracts,
                        "risk_usd": actual_risk,
                        "call_wall": call_wall,
                        "put_wall": put_wall,
                        "wall_warn": wall_warn,
                        "spread_note": spread_note,
                    }

                if is_strict and (best_strict is None or rank_score > best_strict["rank_score"]):
                    best_strict = _build_cand(False)
                elif is_flex and (best_flex is None or rank_score > best_flex["rank_score"]):
                    best_flex = _build_cand(True)

            if best_strict is not None:
                return best_strict

        return best_strict if best_strict is not None else best_flex
    except Exception:
        return None


# ==============================================================================
# جلب الفرص تلقائياً من الشاشتين (TERMINAL + SWING)
# ==============================================================================
def load_upstream_signals(min_terminal_score: int, min_swing_score: int) -> list[dict]:
    signals = []
    # 1. CARLOS TERMINAL
    df_u, _ = _gh_read_csv(UNICORN_TRADES_FILE)
    if df_u is not None and not df_u.empty:
        df_u["score"] = pd.to_numeric(df_u.get("score", 0), errors="coerce").fillna(0).astype(int)
        sub_u = df_u[
            (df_u["status"].isin(["نشطة", "بانتظار الدخول ⏳"]))
            & (df_u["score"] >= min_terminal_score)
        ]
        for _, r in sub_u.iterrows():
            sym = _display_symbol(r.get("symbol", ""))
            if not sym or sym.endswith("-USD") or "=" in sym:
                continue
            signals.append({
                "source": "CARLOS TERMINAL 🫆",
                "symbol": sym,
                "direction": str(r.get("direction", "شراء")),
                "stock_entry": float(r.get("entry") or 0),
                "stock_sl": float(r.get("stop_loss") or 0),
                "market_align": str(r.get("market_align", "غير مصنف")) or "غير مصنف",
                "is_ready": (str(r.get("status", "")) == "نشطة"),
                "score_lbl": f"{int(r['score'])}%",
            })

    # 2. CARLOS SWING
    df_s, _ = _gh_read_csv(SWING_TRADES_FILE)
    if df_s is not None and not df_s.empty:
        df_s["score_10"] = pd.to_numeric(df_s.get("score_10", 0), errors="coerce").fillna(0).astype(int)
        sub_s = df_s[
            (df_s["status"].isin(["نشطة", "بانتظار الدخول ⏳"]))
            & (df_s["score_10"] >= min_swing_score)
        ]
        for _, r in sub_s.iterrows():
            sym = _display_symbol(r.get("symbol", ""))
            if not sym:
                continue
            signals.append({
                "source": "CARLOS SWING 💰",
                "symbol": sym,
                "direction": str(r.get("direction", "شراء")),
                "stock_entry": float(r.get("entry") or 0),
                "stock_sl": float(r.get("stop_loss") or 0),
                "market_align": str(r.get("market_align", "غير مصنف")) or "غير مصنف",
                "is_ready": (str(r.get("status", "")) == "نشطة"),
                "score_lbl": f"{int(r['score_10'])}/10",
            })
    return signals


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


def update_option_trades() -> pd.DataFrame:
    df = load_option_trades()
    if df.empty:
        return df
    active_mask = df["status"].isin(["نشط", "بانتظار دخول السهم ⏳", "هدف 1 (نصف + BE) 🎯"])
    if not active_mask.any():
        return df

    changed = False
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
            # فحص وقف السهم الأساسي أولاً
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
                df.at[idx, "status"] = "إغلاق على الدخول 🟡" if tp1_done else "وقف خسارة ❌"
                df.at[idx, "exit_price"] = cur_opt_p
                df.at[idx, "pnl_pct"] = round(pnl, 2)
                df.at[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                changed = True
                continue

            if not tp1_done and cur_opt_p >= op_tp1:
                df.at[idx, "tp1_hit"] = True
                df.at[idx, "status"] = "هدف 1 (نصف + BE) 🎯"
                df.at[idx, "pnl_pct"] = round(0.5 * ((op_tp1 - op_entry) / op_entry) * 100.0, 2)
                changed = True

            if cur_opt_p >= op_tp2:
                pnl = 0.5 * ((op_tp1 - op_entry) / op_entry) * 100.0 + 0.5 * ((op_tp2 - op_entry) / op_entry) * 100.0
                df.at[idx, "status"] = "هدف 2 ✅"
                df.at[idx, "exit_price"] = op_tp2
                df.at[idx, "pnl_pct"] = round(pnl, 2)
                df.at[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                changed = True
    if changed:
        save_option_trades(df)
    return df


# ==============================================================================
# الشريط الجانبي
# ==============================================================================
with st.sidebar:
    st.header("⚙️ إعدادات اوبشن كارلوس ⚡️")
    min_term_sc = st.slider("حد تقييم CARLOS TERMINAL (%)", 65, 95, 70, step=5)
    min_sw_sc = st.slider("حد تقييم CARLOS SWING (من 10)", 6, 10, 6, step=1)
    account_size = st.number_input("رأس المال ($)", min_value=500.0, value=10000.0, step=500.0)
    risk_pct = st.slider("نسبة المخاطرة للعقد (%)", 0.5, 2.0, 1.0, step=0.25)
    hard_sl_pct = st.slider("وقف حماية العقد (%)", 20, 50, 35, step=5)
    tp1_pct = st.slider("هدف 1 للعقد (+%)", 25, 80, 45, step=5)
    tp2_pct = st.slider("هدف 2 للعقد (+%)", 60, 150, 90, step=10)
    max_dte = st.slider("أقصى مدة انتهاء للعقد (أيام)", 1, 30, 8, step=1)
    exclude_counter_trend = st.checkbox("استبعاد الفرص عكس اتجاه السوق 🔴", value=True)
    max_spread_pct = st.slider("أقصى سبريد مسموح (%)", 5.0, 30.0, 15.0, step=1.0)
    min_oi = st.number_input("أدنى Open Interest", min_value=0, value=10, step=10)
    auto_log = st.checkbox("تسجيل العقود المقترحة تلقائياً", value=True)
    tg_alerts = st.checkbox("تنبيهات تيليجرام للفرص الجاهزة", value=True)
    if st.button("📩 اختبار إشعار تيليجرام", use_container_width=True):
        ok, detail = send_telegram_detail("⚡ <b>اوبشن كارلوس — اختبار ناجح!</b>\nتم ربط شاشة عقود الأوبشن ببوت التلغرام.")
        st.success(detail) if ok else st.error(detail)
    _tok, _ = _get_gh_config()
    st.caption("🟢 GitHub مفعّل" if _tok else "🟡 GitHub مؤقت")
    run_scan = st.button("🔍 تحديث وجلب عقود الأوبشن الآن", type="primary", use_container_width=True)


# ==============================================================================
# التشغيل والتبويبات الثلاثة
# ==============================================================================
trades_df = update_option_trades()

if run_scan or "co_contracts" not in st.session_state:
    with st.spinner("⚡ جاري قراءة فرص الشاشتين واختيار أفضل عقود الأوبشن بالسيولة والدلتا..."):
        raw_sigs = load_upstream_signals(min_term_sc, min_sw_sc)
        skipped_counter = 0
        up_sigs = []
        for s in raw_sigs:
            if exclude_counter_trend and "عكس الاتجاه" in str(s.get("market_align", "")):
                skipped_counter += 1
                continue
            up_sigs.append(s)
        contracts_out = []
        no_chain_syms = []
        if up_sigs:
            with ThreadPoolExecutor(max_workers=6) as ex:
                futs = [
                    ex.submit(
                        select_best_option_contract,
                        s["symbol"], s["direction"], s["source"], s["stock_entry"], s["stock_sl"],
                        s["market_align"], account_size, risk_pct, hard_sl_pct, tp1_pct, tp2_pct,
                        max_spread_pct, min_oi, max_dte,
                    )
                    for s in up_sigs
                ]
                for sig, fut in zip(up_sigs, futs):
                    res = fut.result()
                    if res:
                        res["is_ready"] = sig["is_ready"]
                        res["score_lbl"] = sig["score_lbl"]
                        contracts_out.append(res)
                    else:
                        no_chain_syms.append(sig["symbol"])

        if auto_log:
            for c in contracts_out:
                add_option_trade(c, "نشط" if c["is_ready"] else "بانتظار دخول السهم ⏳")

        if tg_alerts and _get_telegram_config()[0]:
            sent = st.session_state.setdefault("co_tg_sent", set())
            for c in contracts_out:
                if c["is_ready"]:
                    k = f"{c['contract_symbol']}|{c['source']}"
                    if k not in sent:
                        msg = (
                            f"⚡ <b>اوبشن كارلوس — {c['symbol']} ({c['opt_type']})</b>\n"
                            f"🔗 المصدر: {c['source']} ({c['score_lbl']}) | {c['market_align']}\n"
                            f"📄 العقد: <code>{c['strike']} {c['opt_type']}</code> | انتهاء <b>{c['expiry']}</b> ({c['dte']} يوم)\n"
                            f"💵 سعر العقد: <code>${c['opt_entry']}</code> | Delta: <b>{c['delta']}</b> | IV: <b>{c['iv_pct']}%</b>\n"
                            f"🛑 وقف العقد: <code>${c['opt_sl']}</code> (أو وقف السهم <code>${c['stock_sl']}</code>)\n"
                            f"✅ هدف 1: <code>${c['opt_tp1']}</code> | هدف 2: <code>${c['opt_tp2']}</code>\n"
                            f"📦 الحجم: <b>{c['contracts']} عقد</b> (مخاطرة ${c['risk_usd']})"
                        )
                        if send_telegram_message(msg):
                            sent.add(k)

        st.session_state["co_up_count"] = len(raw_sigs)
        st.session_state["co_skipped_counter"] = skipped_counter
        st.session_state["co_no_chain"] = no_chain_syms
        st.session_state["co_up_syms"] = [f"{s['symbol']} ({s['direction']})" for s in up_sigs]
        st.session_state["co_contracts"] = contracts_out
        st.session_state["co_last_update"] = datetime.now().strftime("%H:%M:%S")

contracts_list = st.session_state.get("co_contracts", [])

tab1, tab2, tab3 = st.tabs([
    "1️⃣ العقود المقترحة",
    "2️⃣ سجل العقود والتتبع",
    "3️⃣ الإحصائيات (بنمط كارلوس)",
])

with tab1:
    if st.button("🔄 تحديث وجلب عقود الأوبشن الآن", key="top_opt_refresh", use_container_width=True):
        st.cache_data.clear()
        st.session_state.pop("co_contracts", None)
        st.rerun()

    # فحص يدوي سريع لأي سهم أو مؤشر
    with st.expander("🔎 فحص عقد يدوي (سهم أو مؤشر SPX / NDX)"):
        mc1, mc2, mc3, mc4 = st.columns([2, 1, 1, 1])
        m_sym = _display_symbol(mc1.text_input("الرمز (مثل NVDA, SPX, NDX, SPY, QQQ)", value="NVDA"))
        m_dir = mc2.selectbox("الاتجاه", ["شراء", "بيع"])
        m_style = mc3.selectbox("الأسلوب", ["CARLOS TERMINAL 🫆", "CARLOS SWING 💰"])
        if mc4.button("جلب العقد", use_container_width=True):
            sp = get_live_stock_price(m_sym) or 100.0
            sl_est = round(sp * (0.98 if m_dir == "شراء" else 1.02), 2)
            man_res = select_best_option_contract(
                m_sym, m_dir, m_style, sp, sl_est, "يدوي",
                account_size, risk_pct, hard_sl_pct, tp1_pct, tp2_pct, max_spread_pct, min_oi, max_dte,
            )
            if man_res:
                man_res["is_ready"] = True
                man_res["score_lbl"] = "يدوي"
                st.session_state["co_manual_pick"] = man_res
            else:
                st.warning(f"لم يُعثر على عقد لـ {m_sym} يحقق شروط السيولة والسبريد والدلتا.")

    if "co_manual_pick" in st.session_state:
        contracts_display = [st.session_state["co_manual_pick"]] + contracts_list
    else:
        contracts_display = contracts_list

    up_cnt = st.session_state.get("co_up_count", 0)
    up_syms = st.session_state.get("co_up_syms", [])
    sk_cnt = st.session_state.get("co_skipped_counter", 0)
    nc_syms = st.session_state.get("co_no_chain", [])
    diag_parts = [f"📡 الفرص المسحوبة من الشاشتين: **{up_cnt}**"]
    if sk_cnt:
        diag_parts.append(f"مستبعدة عكس الاتجاه 🔴: **{sk_cnt}**")
    if up_syms:
        diag_parts.append(f"المؤهلة: {', '.join(up_syms[:10])}")
    if nc_syms:
        diag_parts.append(f"بدون سلسلة أوبشن: {', '.join(nc_syms[:6])}")
    st.caption(" | ".join(diag_parts))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("العقود المقترحة", len(contracts_display))
    c2.metric("Call / Put", f"{sum(1 for c in contracts_display if c['opt_type']=='Call')} 🟢 / {sum(1 for c in contracts_display if c['opt_type']=='Put')} 🔴")
    c3.metric("جاهزة للتنفيذ الآن", sum(1 for c in contracts_display if c.get("is_ready")))
    c4.metric("آخر تحديث", st.session_state.get("co_last_update", "-"))

    if not contracts_display:
        st.info("لا توجد فرص أسهم نشطة أو مطابقة لشروط السيولة في الشاشتين حالياً — يمكنك استخدام الفحص اليدوي أعلاه.")
    else:
        for idx_c, c in enumerate(contracts_display):
            type_pill = "<span class='pill-green'>CALL 🟢</span>" if c["opt_type"] == "Call" else "<span class='pill-red'>PUT 🔴</span>"
            ready_pill = "<span class='pill-purple'>🚀 السهم جاهز الآن</span>" if c.get("is_ready") else "<span class='pill-gold'>⏳ بانتظار دخول السهم</span>"
            notes_line = f"<br><span style='color:#fbbf24;'>{c['wall_warn']} {c['spread_note']}</span>" if (c.get("wall_warn") or c.get("spread_note")) else ""
            st.markdown(
                f"<div class='opt-card' style='border-color:{'#10b981' if c.get('is_ready') else '#334155'};'>"
                f"<div style='display:flex; justify-content:space-between; flex-wrap:wrap; gap:6px; margin-bottom:6px;'>"
                f"<strong style='font-size:1.08rem;'>{c['symbol']} (${c['spot']}) — سترايك {c['strike']} | {c['expiry']} ({c['dte']} يوم)</strong>"
                f"<div>{type_pill} {ready_pill} <span class='pill-neutral'>{c['source']} ({c['score_lbl']})</span></div></div>"
                f"<div style='font-size:0.9rem; color:#cbd5e1; line-height:1.8;'>"
                f"<b>العقد:</b> <code>{c['contract_symbol']}</code> | <b>Delta:</b> {c['delta']} | <b>IV:</b> {c['iv_pct']}% | <b>OI:</b> {c['oi']} | <b>السبريد:</b> {c['spread_pct']}%<br>"
                f"<b>دخول العقد:</b> <code>${c['opt_entry']}</code> | <b>وقف العقد:</b> <code>${c['opt_sl']}</code> (أو وقف السهم ${c['stock_sl']}) | "
                f"<b>هدف 1 (50%+BE):</b> <code>${c['opt_tp1']}</code> | <b>هدف 2:</b> <code>${c['opt_tp2']}</code><br>"
                f"<b>الحجم المقترح:</b> <b>{c['contracts']} عقد</b> (مخاطرة ${c['risk_usd']}) | <b>السوق:</b> {c['market_align']}"
                f"{notes_line}</div></div>",
                unsafe_allow_html=True,
            )

with tab2:
    if trades_df.empty:
        st.info("لا توجد عقود مسجلة في سجل اوبشن كارلوس بعد.")
    else:
        st.dataframe(trades_df.sort_values(by="id", ascending=False), use_container_width=True, hide_index=True)

def _build_opt_breakdown(df_closed: pd.DataFrame, col: str, title: str) -> pd.DataFrame:
    if df_closed.empty:
        return pd.DataFrame(columns=[title, "المغلقة", "الرابحة", "نسبة النجاح", "صافي العائد"])
    rows = []
    for k, grp in df_closed.groupby(col, dropna=False):
        lbl = str(k).strip() or "غير مصنف"
        tot = len(grp)
        wins = int((grp["pnl_pct"] > 0).sum())
        wr = (wins / tot * 100.0) if tot > 0 else 0.0
        pnl = float(grp["pnl_pct"].sum())
        rows.append({title: lbl, "المغلقة": tot, "الرابحة": wins, "نسبة النجاح": f"{wr:.1f}%", "صافي العائد": f"{pnl:+.2f}%"})
    return pd.DataFrame(rows).sort_values(by="المغلقة", ascending=False)

with tab3:
    if trades_df.empty:
        st.info("لا توجد بيانات كافية للإحصائيات بعد.")
    else:
        trades_df["open_dt"] = pd.to_datetime(trades_df["open_time"], errors="coerce")
        week_df = trades_df[trades_df["open_dt"] >= (datetime.now() - timedelta(days=7))].copy()
        non_closed = {"نشط", "بانتظار دخول السهم ⏳", "ملغاة ⚪", "هدف 1 (نصف + BE) 🎯"}
        closed_w = week_df[~week_df["status"].isin(non_closed)].copy()
        wins_w = closed_w[closed_w["pnl_pct"] > 0]
        win_rate = (len(wins_w) / len(closed_w) * 100.0) if len(closed_w) > 0 else 0.0
        total_pnl = float(closed_w["pnl_pct"].sum()) if len(closed_w) > 0 else 0.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("عقود الأسبوع", len(week_df))
        m2.metric("العقود المغلقة الفعلية", len(closed_w))
        m3.metric("نسبة النجاح (Win Rate)", f"{win_rate:.1f}%")
        m4.metric("صافي العائد (%)", f"{total_pnl:+.2f}%")

        if not closed_w.empty:
            c_a, c_b = st.columns(2)
            with c_a:
                st.subheader("📈 Call مقابل Put")
                st.dataframe(_build_opt_breakdown(closed_w, "opt_type", "نوع العقد"), use_container_width=True, hide_index=True)
            with c_b:
                st.subheader("🔗 TERMINAL مقابل SWING")
                st.dataframe(_build_opt_breakdown(closed_w, "source", "المصدر"), use_container_width=True, hide_index=True)
            st.subheader("🧭 مع اتجاه السوق vs عكس الاتجاه")
            st.dataframe(_build_opt_breakdown(closed_w, "market_align", "التوافق مع السوق"), use_container_width=True, hide_index=True)
