"""تنبيهات تليجرام: إشارة جديدة، وصول هدف، ضرب وقف (بعد الإغلاق) وملخص الصفقات المفتوحة (قبل الافتتاح)."""
import json
import os
import urllib.parse
import urllib.request

import pandas as pd

import explosion as boom
import momentum as m

SENT_FILE = "alerts_sent.csv"
COST_PCT = 0.05
RISK_PCT = 1.0
SCREEN = "📺 شاشة: العرض والطلب"
BOOM_SCREEN = "📺 شاشة: الانفجار (الكبيرة، تجربة ورقية)"
SUMMARY_CRON = "0 13 * * 1-5"  # نفس السطر في alerts.yml (4:00 عصراً بالرياض)


def send(text, screen=SCREEN):
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        raise SystemExit("أضف TELEGRAM_BOT_TOKEN و TELEGRAM_CHAT_ID في أسرار GitHub")
    data = urllib.parse.urlencode({"chat_id": chat.strip(), "text": f"{screen}\n{text}"}).encode()
    try:
        with urllib.request.urlopen(f"https://api.telegram.org/bot{token.strip()}/sendMessage",
                                    data=data, timeout=30) as reply:
            ok = json.load(reply).get("ok")
    except Exception as error:  # لا نطبع الرابط لأنه يحتوي المفتاح
        raise SystemExit(f"تعذر الإرسال: {type(error).__name__} {getattr(error, 'code', '')}")
    if not ok:
        raise SystemExit("رفض تليجرام الرسالة")


def size_line(entry, stop):
    """حجم الصفقة كنسبة من المحفظة على مخاطرة RISK_PCT."""
    if entry <= stop:
        return ""
    size = min(RISK_PCT / 100 * entry / (entry - stop), m.sw.MAX_POSITION) * 100
    return f"حجم الصفقة: {size:.0f}% من المحفظة (مخاطرة لا تتجاوز {RISK_PCT:g}% عند الوقف)"


def events(trades, signals, recent):
    """(مفتاح فريد، نص الرسالة) لأحداث آخر الجلسات."""
    out = []
    for s in signals:
        t1, t2, t3 = s["targets"]
        out.append((f"signal|{s['method']}|{s['symbol']}|{s['date']:%Y-%m-%d}",
                    f"🆕 إشارة شراء: {s['symbol']} ({s['method']}، درجة {s['grade']})\n"
                    f"الدخول: بافتتاح الجلسة القادمة (آخر إغلاق {s['price']:.2f})\n"
                    f"الوقف: {s['stop']:.2f}\n"
                    f"الأهداف: {t1:.2f} / {t2:.2f} / {t3:.2f}\n"
                    f"{size_line(s['price'], s['stop'])}\n"
                    f"{m.earnings_note(s['symbol'])[1]}"))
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
                            f"الدخول {t['entry']:.2f} | سعر التنفيذ الورقي {price:.2f}\n"
                            f"الوقف {t['stop']:.2f} | الأهداف "
                            + " / ".join(f"{x:.2f}" for x in t["targets"])))
    return out


def summary(trades, bars):
    """رسائل ملخص صفقات السجل المفتوحة، مع تحذير الأرباح."""
    opened = [t for method in m.METHODS for t in trades[method, m.THIRDS] if t["open"]]
    mine = sorted((t for t in opened if t["entry_date"] >= pd.Timestamp(m.RECORD_START)),
                  key=lambda t: t["symbol"])
    older = len(opened) - len(mine)
    note = f"\n(لا يشمل {older} صفقة محسوبة من قبل بدء السجل)" if older else ""
    if not mine:
        return [f"📋 ملخص قبل الافتتاح\nلا توجد صفقات مفتوحة في السجل.{note}"]
    blocks = []
    for t in mine:
        price = float(bars[t["symbol"]]["Close"].iat[-1])
        hit = min(t["hit"], 2)
        goal = t["targets"][hit]
        block = (f"• {t['symbol']} ({t['method']})\n"
                 f"الدخول {t['entry']:.2f} | الإغلاق {price:.2f} ({(price / t['entry'] - 1) * 100:+.1f}%)\n"
                 f"الوقف {t['stop']:.2f} (يبعد {(1 - t['stop'] / price) * 100:.1f}%)\n"
                 f"هدف {hit + 1}: {goal:.2f} (باقي {(goal / price - 1) * 100:.1f}%)")
        soon, warning = m.earnings_note(t["symbol"])
        if soon:
            block += f"\n{warning}"
        blocks.append(block)
    messages, text = [], f"📋 ملخص قبل الافتتاح: {len(mine)} صفقة مفتوحة{note}"
    for block in blocks:
        if len(text) + len(block) > 3500:  # حد رسالة تليجرام 4096
            messages.append(text)
            text = "📋 تكملة الملخص"
        text += "\n\n" + block
    return messages + [text]


def boom_events():
    """تنبيهات الانفجار للكبيرة: اختراق جديد، ثم هدف أو وقف أو انتهاء المدة."""
    last, trades, new = boom.paper_now()
    out = [(f"boom|signal|{s['symbol']}|{s['date']:%Y-%m-%d}",
            f"🚀 اختراق: {s['symbol']} (الدرجة قبله {s['score']}/10)\n"
            f"دخول ورقي بافتتاح الجلسة القادمة (آخر إغلاق {s['price']:.2f})\n"
            f"الوقف ≈ {s['stop']:.2f} | الهدف ≈ {s['target']:.2f}\n"
            f"تلغى إذا افتتح فوق {s['limit']:.2f}\n"
            f"أقصى مدة {boom.HOLD} جلسات\n{m.earnings_note(s['symbol'])[1]}") for s in new]
    icons = {"هدف": "🎯", "وقف": "🔴", "انتهاء المدة": "⏱️"}
    for t in trades:
        if t["why"] in icons and (last - t["exit_date"]).days <= 5:
            out.append((f"boom|exit|{t['symbol']}|{t['entry_date']:%Y-%m-%d}",
                        f"{icons[t['why']]} {t['symbol']}: {t['why']} ({t['r']:+.2f}R) بتاريخ {t['exit_date']:%Y-%m-%d}\n"
                        f"الدخول {t['entry']:.2f} | الخروج الورقي {t['exit']:.2f}"))
    return last, out


def main():
    symbols = tuple(dict.fromkeys(m.symbol_list() + ["SPY"]))
    bars, loaded = m.load_bars(symbols)
    if not bars:
        raise SystemExit("تعذر تحميل البيانات")
    trades, signals, _ = m.results(symbols, COST_PCT)
    days = sorted(set().union(*[set(d.index) for d in bars.values()]))

    if os.environ.get("SCHEDULE") == SUMMARY_CRON:
        for text in summary(trades, bars):
            send(text)
        print("أرسلت الملخص")
        return

    sent = set(pd.read_csv(SENT_FILE)["key"]) if os.path.exists(SENT_FILE) else set()
    new = [(key, text) for key, text in events(trades, signals, set(days[-3:])) if key not in sent]
    if os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch":
        send(f"✅ الربط يعمل. آخر جلسة {days[-1]:%Y-%m-%d}، تنبيهات جديدة: {len(new)}")
        for text in summary(trades, bars):
            send(text)
    try:
        for key, text in new:
            send(text)
            sent.add(key)
        # الانفجار بعد رسائل العرض والطلب، حتى لا يعطلها أي خطأ فيه
        last, found = boom_events()
        found = [(key, text) for key, text in found if key not in sent]
        if os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch":
            send(f"✅ الربط يعمل. آخر جلسة {last:%Y-%m-%d}، تنبيهات جديدة: {len(found)}", BOOM_SCREEN)
        for key, text in found:
            send(text, BOOM_SCREEN)
            sent.add(key)
        new += found
    finally:
        pd.DataFrame({"key": sorted(sent)}).to_csv(SENT_FILE, index=False)
    print(f"أرسلت {len(new)} تنبيه")


if __name__ == "__main__":
    main()
