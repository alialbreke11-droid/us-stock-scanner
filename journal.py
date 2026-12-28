"""Daily paper-trade journal (run by GitHub Actions after the US close).

Follows the backtest rules: buys only, a signal is a newly confirmed setup,
entry at the next candle's open, stop wins if both levels are hit in one day.
"""
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

import app

FILE = "paper_trades.csv"
PCT, COST_PCT = 5.0, 0.05
COLUMNS = ["list", "symbol", "wave", "signal_date", "signal_close", "stop",
           "target", "entry_date", "entry", "exit_date", "exit", "R", "status"]


def closed_candles(df):
    now = datetime.now(ZoneInfo("America/New_York"))
    if df.index[-1].date() == now.date() and (now.hour, now.minute) < (16, 15):
        return df.iloc[:-1]
    return df


def update(trade, df):
    """Fill the entry and close the trade if its stop or target was reached."""
    dates = df.index.strftime("%Y-%m-%d")
    if trade["signal_date"] not in set(dates):
        return
    k = list(dates).index(trade["signal_date"])
    # prices are re-adjusted after splits and dividends, so rescale the levels
    f = float(df["Close"].iloc[k]) / float(trade["signal_close"])
    stop, target = float(trade["stop"]) * f, float(trade["target"]) * f
    if k + 1 >= len(df):
        return
    entry = float(df["Open"].iloc[k + 1])
    trade["entry_date"], trade["entry"] = dates[k + 1], round(entry / f, 4)
    if not stop < entry < target:
        trade["status"] = "ملغاة (فجوة)"
        return
    trade["status"] = "مفتوحة"
    for i in range(k + 1, len(df)):
        if df["Low"].iloc[i] <= stop:
            price, result = min(float(df["Open"].iloc[i]), stop), "وقف"
        elif df["High"].iloc[i] >= target:
            price, result = target, "هدف"
        else:
            continue
        gain = price - entry - (entry + price) * COST_PCT / 100
        trade.update(exit_date=dates[i], exit=round(price / f, 4),
                     R=round(gain / (entry - stop), 2), status=result)
        return


def new_signal(name, symbol, df):
    """A buy setup confirmed within the last 3 candles, or None."""
    confirmed = []
    app.zigzag(df["High"].to_numpy(), df["Low"].to_numpy(), PCT, confirmed)
    if not confirmed or len(df) - 1 - confirmed[-1] > 2:
        return None
    k = confirmed[-1]
    known = df.iloc[:k + 1]
    r = app.count_wave(known, PCT)
    if pd.isna(r["stop"]) or r["used"][-1][2] != "L":
        return None
    if not app.passes(r["wave"], r["price"], r["stop"], r["target"], 30, 0, False):
        return None
    if name == "scanner":
        if not app.strength(known)[-1]:
            return None
        try:
            if app.profit_margin(symbol) <= 0:
                return None
        except Exception:
            pass  # unknown margin: keep the signal
    return dict(list=name, symbol=symbol, wave=r["wave"],
                signal_date=known.index[-1].strftime("%Y-%m-%d"),
                signal_close=round(float(known["Close"].iloc[-1]), 4),
                stop=round(float(r["stop"]), 4),
                target=round(float(r["target"]), 4), status="بانتظار الافتتاح")


def run(lists, load):
    trades = []
    if os.path.exists(FILE):
        trades = pd.read_csv(FILE, dtype=object).to_dict("records")
    data = {}

    def get(symbol):
        if symbol not in data:
            try:
                data[symbol] = closed_candles(load(symbol, "1d"))
            except Exception as e:
                print(symbol, "failed:", e)
                data[symbol] = None
        return data[symbol]

    active = ("مفتوحة", "بانتظار الافتتاح")
    for t in trades:
        if t["status"] in active and get(t["symbol"]) is not None:
            update(t, get(t["symbol"]))

    for name, symbols in lists.items():
        for symbol in symbols:
            df = get(symbol)
            if df is None or len(df) < 260:
                continue
            signal = new_signal(name, symbol, df)
            if not signal:
                continue
            same = [t for t in trades
                    if t["list"] == name and t["symbol"] == symbol]
            if any(t["status"] in active
                   or t["signal_date"] == signal["signal_date"]
                   or str(t.get("exit_date", "")) >= signal["signal_date"]
                   and t["status"] in ("وقف", "هدف") for t in same):
                continue  # one trade per symbol, never logged twice
            update(signal, df)
            trades.append(signal)

    pd.DataFrame(trades, columns=COLUMNS).to_csv(FILE, index=False)
    print("trades in journal:", len(trades))


if __name__ == "__main__":
    run({"mylist": app.DEFAULT_SYMBOLS.split(","),
         "scanner": app.STRONG_UNIVERSE.split(",")}, app.load)
