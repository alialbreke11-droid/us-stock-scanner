import json
import os
import time
import urllib.request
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


def to_binance_symbol(symbol: str) -> str | None:
    if symbol.endswith("-USD"):
        return symbol.replace("-USD", "USDT")
    if symbol.endswith("USDT"):
        return symbol
    return None


def fetch_binance_klines(binance_sym: str, interval: str, limit: int = 120) -> pd.DataFrame:
    endpoints = [
        f"https://data-api.binance.vision/api/v3/klines?symbol={binance_sym}&interval={interval}&limit={limit}",
        f"https
