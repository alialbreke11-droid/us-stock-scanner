"""تنبيهات تليجرام: إشارة جديدة، وصول هدف، ضرب وقف. يشغله GitHub Actions بعد إغلاق السوق."""
import json
import os
import urllib.parse
import urllib.request

import pandas as pd

import momentum as m

SENT_FILE = "alerts_sent.csv"
COST_PCT = 0.05


def send(text):
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        raise SystemExit("أضف TELEGRAM_BOT_TOKEN و TELEGRAM_CHAT_ID في أسرار GitHub")
    data = urllib.parse.urlencode({"chat_id": chat.strip(), "text": text}).encode()
    try:
        with urllib.request.urlopen(f"https://api.telegram.org/bot{token.strip()}/sendMessage",
                                    data=data, timeout=30) as reply:
            ok = json.load(reply).get("ok")
    except Exception as error:  # لا نطبع الرابط لأنه يحتوي المفتاح
        raise SystemExit(f"تعذر الإرسال: {type(error).__name__} {getattr(error, 'code', '')}")
    if not ok:
        raise SystemExit("رفض تليجرام الرسالة")


def events(trades, signals, recent):
    """(مفتاح فريد، نص الرسالة) لأحداث آخر الجلسات."""
    out = []
    for s in signals:
        t1, t2, t3 = s["targets"]
        out.append((f"signal|{s['method']}|{s['symbol']}|{s['date']:%Y-%m-%d}",
                    f"🆕 إشارة شراء: {s['symbol']} ({s['method']}، درجة {s['grade']})\n"
                    f"السعر {s['price']:.2f} | الوقف {s['stop']:.2f}\n"
                    f"الأهداف {t1:.2f} / {t2:.2f} / {t3:.2f}\n"
                    f"الدخول بافتتاح الجلسة القادمة\n{m.earnings_note(s['symbol'])[1]}"))
    for method in m.METHODS:
        for t in trades[method, m.THIRDS]:
            if t["entry_date"] < pd.Timestamp(m.RECORD_START):
                continue
            number = 0
            for date, price, _ in t["legs"]:
                stopped = price <= t["stop"]
                number += not stopped
                if date not in recent:
                    continue
                name = "وقف" if stopped else f"هدف {number}"
                icon = "🔴" if stopped else "🎯"
                out.append((f"{name}|{method}|{t['symbol']}|{t['entry_date']:%Y-%m-%d}",
                            f"{icon} {t['symbol']} وصل {name} ({method}) بتاريخ {date:%Y-%m-%d}\n"
                            f"الدخول {t['entry']:.2f} | سعر التنفيذ الورقي {price:.2f}"))
    return out


def main():
    symbols = tuple(dict.fromkeys(m.symbol_list() + ["SPY"]))
    bars, loaded = m.load_bars(symbols)
    if not bars:
        raise SystemExit("تعذر تحميل البيانات")
    trades, signals, _ = m.results(symbols, COST_PCT)
    days = sorted(set().union(*[set(d.index) for d in bars.values()]))

    sent = set(pd.read_csv(SENT_FILE)["key"]) if os.path.exists(SENT_FILE) else set()
    new = [(key, text) for key, text in events(trades, signals, set(days[-3:])) if key not in sent]
    if os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch":
        send(f"✅ الربط يعمل. آخر جلسة {days[-1]:%Y-%m-%d}، تنبيهات جديدة: {len(new)}")
    try:
        for key, text in new:
            send(text)
            sent.add(key)
    finally:
        pd.DataFrame({"key": sorted(sent)}).to_csv(SENT_FILE, index=False)
    print(f"أرسلت {len(new)} تنبيه")


if __name__ == "__main__":
    main()
