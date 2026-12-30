"""يسجل نشاط الأوبشن وقت ظهور الإشارة (يشغله GitHub Actions كل ساعة وقت السوق)."""
import pandas as pd

import swing_test as sw

COST_PCT = 0.05


def main():
    symbols = tuple(dict.fromkeys(sw.symbol_list() + ["SPY"]))
    data = sw.load(symbols)
    prep = {s: sw.prepare(d, h) for s, (d, h) in data.items()}
    if not prep:
        raise SystemExit("تعذر تحميل البيانات")
    last, trades, waiting = sw.follow(prep, COST_PCT)

    # إشارات تنتظر الدخول، وصفقات إشارتها في آخر يوم
    signals = {(s, f"{last:%Y-%m-%d}") for s, _, _ in waiting}
    signals |= {(t["symbol"], f"{t['signal']:%Y-%m-%d}") for t in trades if t["signal"] == last}

    saved = sw.read_whales()
    done = set(zip(saved["symbol"], saved["signal_date"]))
    now = pd.Timestamp.now(tz="America/New_York")
    rows = []
    for symbol, date in sorted(signals - done):
        # لا نسجل إشارة قديمة بنشاط يوم آخر
        if date != f"{now:%Y-%m-%d}":
            continue
        found = sw.options_activity(symbol)
        if found is None:
            continue
        rows.append({"symbol": symbol, "signal_date": date, "recorded_at": f"{now:%Y-%m-%d %H:%M}",
                     "calls": found[0], "puts": found[1], "verdict": sw.verdict(*found)})
    if rows:
        saved = pd.concat([saved, pd.DataFrame(rows)], ignore_index=True)
    saved.to_csv(sw.WHALE_FILE, index=False)
    print(f"سجلت {len(rows)} إشارة")


if __name__ == "__main__":
    main()
