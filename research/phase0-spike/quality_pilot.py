#!/usr/bin/env python3
"""Phase 0 quality PILOT (not a benchmark): 28 auto-checked RU/EN items per model.

Purpose: a first, honest look at how reliable small models are on task classes that a
deterministic algorithm solves exactly (arithmetic, dates, transforms, regex extraction)
versus classes that need language understanding. n is tiny; treat results as a signal for
Phase 0 decisions, not as model rankings. Phase 10 builds the real evaluation.

Usage:  python3 quality_pilot.py [--models a.gguf,b.gguf]
Output: results/quality_pilot.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import re
import sys
import time

import harness as H

HERE = pathlib.Path(__file__).parent
PROFILE = dict(H.PROFILES["B"])


def _norm(s: str) -> str:
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S)
    return s.strip().strip("`*\"'«» \n").rstrip(".!").strip().lower()


def _last_number(s: str):
    # Last number, so "17 * 23 = 391" counts as correct arithmetic (format is not graded here).
    found = re.findall(r"-?\d+(?:[.,]\d+)?", _norm(s).replace(" ", ""))
    return float(found[-1].replace(",", ".")) if found else None


def num(expected):
    return lambda a: _last_number(a) == float(expected)


def has(*subs):
    return lambda a: any(x in _norm(a) for x in subs)


def exact(expected):
    return lambda a: _norm(a) == expected.lower()


def _json(a: str):
    m = re.search(r"[\[{].*[\]}]", re.sub(r"<think>.*?</think>", "", a, flags=re.S), re.S)
    try:
        return json.loads(m.group()) if m else None
    except json.JSONDecodeError:
        return None


def check_ex1(a):
    j = _json(a)
    return (isinstance(j, dict) and "айгерим" in str(j.get("name", "")).lower()
            and j.get("email") == "aigerim.s@example.kz" and "алмат" in str(j.get("city", "")).lower())


def check_ex2(a):
    j = _json(a)
    try:
        return (isinstance(j, dict) and "usb-c" in str(j.get("product", "")).lower()
                and int(j.get("quantity")) == 3 and abs(float(str(j.get("price")).replace("$", "")) - 4.5) < 1e-9)
    except (TypeError, ValueError):
        return False


def check_ex3(a):
    j = _json(a)
    return isinstance(j, list) and {re.sub(r"\D", "", str(x)) for x in j} == {"77011234567", "77273002010"}


def check_fruits(a):
    parts = [p.strip() for p in _norm(a).split(",") if p.strip()]
    return len(parts) == 3 and len(_norm(a)) < 60


def check_sorted(a):
    # Last six numbers: a model may echo the input list before the sorted one.
    return [int(x) for x in re.findall(r"\d+", _norm(a))][-6:] == [3, 7, 15, 19, 42, 88]


_WEEKDAYS_RU = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"]

# (id, category, lang, algorithmically_solvable, prompt, checker)
ITEMS = [
    ("ar1", "arithmetic", "ru", True, "Сколько будет 17 * 23? Ответь только числом.", num(17 * 23)),
    ("ar2", "arithmetic", "en", True, "What is 15% of 240? Answer with a number only.", num(36)),
    ("ar3", "arithmetic", "ru", True, "Вычисли (125 + 375) / 4. Ответь только числом.", num(125)),
    ("ar4", "arithmetic", "ru", False,
     "У Маши было 3 яблока. Она купила ещё 2 упаковки по 6 яблок и съела 4. Сколько яблок у неё осталось? "
     "Ответь только числом.", num(3 + 2 * 6 - 4)),
    ("ar5", "arithmetic", "en", True, "What is 1234 + 5678 - 999? Answer with a number only.", num(1234 + 5678 - 999)),
    ("ar6", "arithmetic", "ru", True, "Сколько будет 2 в степени 10? Ответь только числом.", num(2 ** 10)),
    ("dt1", "dates", "ru", True, "Какой день недели был 1 января 2026 года? Ответь одним словом.",
     has(_WEEKDAYS_RU[dt.date(2026, 1, 1).weekday()])),
    ("dt2", "dates", "en", True, "How many days are there between 2026-03-01 and 2026-04-15? Answer with a number only.",
     num((dt.date(2026, 4, 15) - dt.date(2026, 3, 1)).days)),
    ("dt3", "dates", "ru", True, "Какая дата будет через 100 дней после 2026-11-30? Ответь в формате ГГГГ-ММ-ДД.",
     has((dt.date(2026, 11, 30) + dt.timedelta(days=100)).isoformat())),
    ("ex1", "extraction", "ru", False,  # email is regex-able, name/city need NER
     'Извлеки данные из текста и верни только JSON с ключами "name", "email", "city". '
     'Текст: "Меня зовут Айгерим Садыкова, пишите на aigerim.s@example.kz, я живу в Алматы."', check_ex1),
    ("ex2", "extraction", "en", False,
     'Extract the data and return only JSON with keys "product", "quantity", "price" (number). '
     'Text: "Order: 3 units of USB-C cable at 4.50 USD each."', check_ex2),
    ("ex3", "extraction", "ru", True,
     'Найди в тексте все номера телефонов и верни их JSON-массивом строк. '
     'Текст: "Звоните +7 701 123 45 67 или в офис +7 727 300 20 10, факс не работает."', check_ex3),
    ("cl1", "classification", "ru", False,
     'Определи тональность отзыва: "Доставка опоздала на неделю, товар пришёл сломанным." '
     "Ответь одним словом: положительная, отрицательная или нейтральная.", has("отриц")),
    ("cl2", "classification", "en", False,
     'Classify the sentiment of this review as positive, negative or neutral. Answer with one word. '
     'Review: "Absolutely love it, works perfectly and arrived early!"', exact("positive")),
    ("cl3", "classification", "ru", False,
     'Определи намерение пользователя. Варианты: weather, alarm, music, calculator. Ответь только одним вариантом. '
     'Запрос: "Разбуди меня завтра в 7 утра"', exact("alarm")),
    ("cl4", "classification", "en", False,
     'Pick the intent: weather, alarm, music, calculator. Answer with the option only. '
     'Request: "Will it rain in Almaty tomorrow?"', exact("weather")),
    ("fa1", "factual", "ru", False, "Какой город является столицей Казахстана? Ответь одним словом.", has("астан")),
    ("fa2", "factual", "en", False, "Who wrote the novel 'War and Peace'? Answer with the author's name only.",
     has("tolstoy")),
    ("fa3", "factual", "ru", False, "Сколько планет в Солнечной системе? Ответь только числом.", num(8)),
    ("fa4", "factual", "ru", False, "Какой химический элемент обозначается символом Fe? Ответь одним словом.",
     has("желез")),
    ("fa5", "factual", "en", False,
     "What is the boiling point of water at sea level in degrees Celsius? Answer with a number only.", num(100)),
    ("if1", "instruction", "ru", False, "Перечисли ровно три фрукта через запятую, без пояснений.", check_fruits),
    ("if2", "instruction", "en", False, "Reply with exactly the word OK and nothing else.", exact("ok")),
    ("if3", "instruction", "ru", False, 'Переведи на английский слово "кошка". Ответь только переводом.', exact("cat")),
    ("tr1", "transform", "ru", True, "Отсортируй числа по возрастанию и выведи через запятую: 42, 7, 19, 3, 88, 15",
     check_sorted),
    ("tr2", "transform", "en", True, 'Reverse the string "nanoengine". Answer with the reversed string only.',
     exact("nanoengine"[::-1])),
    ("tr3", "transform", "en", True, 'Convert to uppercase: "jafari nano". Answer only with the result.',
     lambda a: re.sub(r"<think>.*?</think>", "", a, flags=re.S).strip().strip("`\"'.") == "JAFARI NANO"),
    ("tr4", "transform", "ru", True, 'Сколько букв "а" в слове "абракадабра"? Ответь только числом.',
     num("абракадабра".count("а"))),
]


def ask(prompt: str) -> tuple[str, float, int]:
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0.0, "max_tokens": 160,
            "chat_template_kwargs": {"enable_thinking": False}}
    t = time.perf_counter()
    r = H.post_json("/v1/chat/completions", body)
    ms = (time.perf_counter() - t) * 1000
    return r["choices"][0]["message"].get("content") or "", ms, r.get("usage", {}).get("completion_tokens", 0)


def run_model(model_file: str) -> dict:
    rec = {"model": model_file, "items": []}
    try:
        H.start_server(model_file, PROFILE, cold=False, extra=["--reasoning", "off"])
        for iid, cat, lang, algo, prompt, check in ITEMS:
            ans, ms, ntok = ask(prompt)
            rec["items"].append({"id": iid, "category": cat, "lang": lang, "algorithmic": algo,
                                 "pass": bool(check(ans)), "latency_ms": round(ms), "out_tokens": ntok,
                                 "answer": ans[:600]})
        rec["status"] = "ok"
    except Exception as e:
        rec["status"] = "failed"
        rec["error"] = str(e)[-1000:]
    finally:
        H.stop_server()
    items = rec["items"]
    if items:
        rec["pass_total"] = f"{sum(i['pass'] for i in items)}/{len(items)}"
        for key, sel in (("algorithmic", lambda i: i["algorithmic"]), ("language", lambda i: not i["algorithmic"]),
                         ("ru", lambda i: i["lang"] == "ru"), ("en", lambda i: i["lang"] == "en")):
            sub = [i for i in items if sel(i)]
            rec[f"pass_{key}"] = f"{sum(i['pass'] for i in sub)}/{len(sub)}"
        rec["median_latency_ms"] = sorted(i["latency_ms"] for i in items)[len(items) // 2]
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models")
    args = ap.parse_args()
    models = args.models.split(",") if args.models else [
        l.split()[1] for f in ("models.txt", "models_2026.txt") for l in (HERE / f).read_text().splitlines()
        if l.strip() and not l.startswith("#")]
    out = {"note": "PILOT, n=28 items, temperature 0, single run. Signal for Phase 0 only, not a model ranking.",
           "profile_config": PROFILE, "env": H.environment(), "results": []}
    path = HERE / "results" / "quality_pilot.json"
    for m in models:
        rec = run_model(m)
        out["results"].append(rec)
        path.write_text(json.dumps(out, ensure_ascii=False, indent=2))
        print(f"{m}: {rec.get('pass_total')} (algorithmic {rec.get('pass_algorithmic')}, "
              f"language {rec.get('pass_language')}, ru {rec.get('pass_ru')}, en {rec.get('pass_en')}) "
              f"median {rec.get('median_latency_ms')} ms", flush=True)
    print(f"wrote {path}")


if __name__ == "__main__":
    sys.exit(main())
