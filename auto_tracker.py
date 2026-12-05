import os
import time
from datetime import datetime
import numpy as np
import pandas as pd
import yfinance as yf

TRADES_FILE = "crypto_gold_trades.csv"
TRADE_COLUMNS = [
    "id",
    "symbol",
    "open_time",
    "close_time",
    "ob_zone",
    "score",
    "entry",
    "stop_loss",
    "target_1",
    "target_2",
    "exit_price",
    "status",
    "pnl_pct",
    "notes",
]

TICKERS = ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "GC=F", "SI=F", "NQ=F", "ES=F", "YM=F"]
OB_TIMEFRAME = "1h"
SWEEP_LOOKBACK = 10
MIN_SCORE = 65
SL_BUFFER_PCT = 0.2
RR1 = 2.0
RR2 = 3.0


def load_trades() -> pd.DataFrame:
    if os.path.exists(TRADES_FILE):
        try:
            df = pd.read_csv(TRADES_FILE)
            for col in TRADE_COLUMNS:
                if col not in df.columns:
                    df[col] = ""
            return df[TRADE_COLUMNS]
        except Exception:
            pass
    return pd.DataFrame(columns=TRADE_COLUMNS)


def save_trades(df: pd.DataFrame) -> None:
    df.to_csv(TRADES_FILE, index=False)


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    if df.empty:
        return df
    return df.resample(rule).agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna()


def fetch_multi_timeframe_data(symbol: str) -> dict[str, pd.DataFrame]:
    tk = yf.Ticker(symbol)
    df_1m = tk.history(period="5d", interval="1m")
    df_5m = tk.history(period="15d", interval="5m")
    df_15m = tk.history(period="30d", interval="15m")
    df_30m = tk.history(period="60d", interval="30m")
    df_1h = tk.history(period="90d", interval="1h")

    for d in (df_1m, df_5m, df_15m, df_30m, df_1h):
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)

    return {
        "4h": resample_ohlcv(df_1h, "4h"),
        "1h": df_1h,
        "30m": df_30m,
        "15m": df_15m,
        "5m": df_5m,
        "3m": resample_ohlcv(df_1m, "3min"),
        "1m": df_1m,
    }


def is_candle_positive(df: pd.DataFrame) -> bool:
    if df is None or len(df) < 2:
        return False
    return float(df["Close"].iloc[-1]) > float(df["Close"].iloc[-2])


def detect_order_block_with_details(
    df: pd.DataFrame, lookback_bars: int = 80, liquidity_lookback: int = 10
) -> dict:
    empty_res = {
        "in_ob": False,
        "ob_low": None,
        "ob_high": None,
        "fvg_pct": 0.0,
        "vol_ratio": 1.0,
        "fresh_touch": False,
    }
    if df is None or len(df) < liquidity_lookback + 5:
        return empty_res

    recent = df.tail(lookback_bars).copy()
    current_price = float(recent["Close"].iloc[-1])
    avg_vol = float(recent["Volume"].mean()) if "Volume" in recent and recent["Volume"].mean() > 0 else 1.0

    for i in range(len(recent) - 4, liquidity_lookback - 1, -1):
        c1_low = float(recent["Low"].iloc[i])
        c1_high = float(recent["High"].iloc[i])
        c1_vol = float(recent["Volume"].iloc[i]) if "Volume" in recent and recent["Volume"].iloc[i] > 0 else avg_vol
        prior_low = float(recent["Low"].iloc[i - liquidity_lookback : i].min())

        swept_liquidity = c1_low < prior_low
        c2_bullish = float(recent["Close"].iloc[i + 1]) > float(recent["Open"].iloc[i + 1])
        c3_low = float(recent["Low"].iloc[i + 2])
        c3_no_touch_fvg = c3_low > c1_high

        if swept_liquidity and c2_bullish and c3_no_touch_fvg:
            subsequent = recent.iloc[i + 3 :]
            if not subsequent.empty and (subsequent["Close"] < c1_low).any():
                continue

            prior_touches = 0
            if len(subsequent) > 1:
                prior_touches = int((subsequent.iloc[:-1]["Low"] <= c1_high).sum())

            fvg_pct = round(((c3_low - c1_high) / c1_high) * 100, 2)
            vol_ratio = round(c1_vol / avg_vol, 2)
            in_ob = (c1_low * 0.997) <= current_price <= (c1_high * 1.004)

            return {
                "in_ob": in_ob,
                "ob_low": c1_low,
                "ob_high": c1_high,
                "fvg_pct": fvg_pct,
                "vol_ratio": vol_ratio,
                "fresh_touch": prior_touches == 0,
            }

    return empty_res


def calculate_score(ob_info: dict, tf_status: dict, risk_pct: float) -> int:
    score = 0
    if ob_info["in_ob"]:
        score += 25
    if ob_info["fresh_touch"]:
        score += 15
    elif ob_info["ob_low"] is not None:
        score += 5
    if ob_info["vol_ratio"] >= 1.3:
        score += 15
    elif ob_info["vol_ratio"] >= 0.9:
        score += 8
    if ob_info["fvg_pct"] >= 0.35:
        score += 15
    elif ob_info["fvg_pct"] > 0:
        score += 8
    score += sum(tf_status[tf] for tf in ["4h", "1h", "30m"]) * 5
    if tf_status["5m"] and tf_status["3m"] and tf_status["1m"]:
        score += 15 if tf_status["15m"] else 12
    elif tf_status["3m"] and tf_status["1m"]:
        score += 6
    if risk_pct > 3.0:
        score = max(score - 10, 0)
    return min(score, 100)


def run_24_7_cycle() -> None:
    df = load_trades()

    active_mask = df["status"] == "نشطة"
    for idx in df[active_mask].index:
        sym = df.at[idx, "symbol"]
        try:
            bars = yf.Ticker(sym).history(period="1d", interval="1m")
            if isinstance(bars.columns, pd.MultiIndex):
                bars.columns = bars.columns.get_level_values(0)
            if bars.empty:
                continue

            recent_bars = bars.tail(25)
            entry = float(df.at[idx, "entry"])
            sl = float(df.at[idx, "stop_loss"])
            t1 = float(df.at[idx, "target_1"])
            last_close = float(recent_bars["Close"].iloc[-1])
            df.at[idx, "pnl_pct"] = round(((last_close - entry) / entry) * 100, 2)

            for _, bar in recent_bars.iterrows():
                if float(bar["Low"]) <= sl:
                    df.at[idx, "status"] = "ضرب الوقف ❌"
                    df.at[idx, "exit_price"] = sl
                    df.at[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                    df.at[idx, "pnl_pct"] = round(((sl - entry) / entry) * 100, 2)
                    break
                if float(bar["High"]) >= t1:
                    df.at[idx, "status"] = "تحقق الهدف 1 ✅"
                    df.at[idx, "exit_price"] = t1
                    df.at[idx, "close_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                    df.at[idx, "pnl_pct"] = round(((t1 - entry) / entry) * 100, 2)
                    break
        except Exception:
            continue

    for sym in TICKERS:
        if not df[(df["symbol"] == sym) & (df["status"] == "نشطة")].empty:
            continue
        try:
            tf_data = fetch_multi_timeframe_data(sym)
            df_1m = tf_data["1m"]
            if df_1m.empty:
                continue

            raw_price = float(df_1m["Close"].iloc[-1])
            decimals = 4 if raw_price < 10 else 2
            entry = round(raw_price, decimals)

            tf_order = ["4h", "1h", "30m", "15m", "5m", "3m", "1m"]
            tf_status = {tf: is_candle_positive(tf_data[tf]) for tf in tf_order}
            ob_info = detect_order_block_with_details(tf_data[OB_TIMEFRAME], liquidity_lookback=SWEEP_LOOKBACK)

            if not ob_info["in_ob"]:
                continue

            trigger_ok = tf_status["5m"] and tf_status["3m"] and tf_status["1m"]
            if not trigger_ok:
                continue

            ob_low, ob_high = ob_info["ob_low"], ob_info["ob_high"]
            sl = round(ob_low * (1 - SL_BUFFER_PCT / 100.0), decimals)
            risk = max(entry - sl, 0.0001)
            risk_pct = round((risk / entry) * 100, 2)
            t1 = round(entry + risk * RR1, decimals)
            t2 = round(entry + risk * RR2, decimals)

            score = calculate_score(ob_info, tf_status, risk_pct)
            if score < MIN_SCORE:
                continue

            new_row = {
                "id": int(time.time() * 1000),
                "symbol": sym,
                "open_time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "close_time": "",
                "ob_zone": f"{ob_low:.{decimals}f} - {ob_high:.{decimals}f}",
                "score": score,
                "entry": entry,
                "stop_loss": sl,
                "target_1": t1,
                "target_2": t2,
                "exit_price": np.nan,
                "status": "نشطة",
                "pnl_pct": 0.0,
                "notes": "تسجيل آلي 24/7",
            }
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        except Exception:
            continue

    save_trades(df)


if __name__ == "__main__":
    run_24_7_cycle()
