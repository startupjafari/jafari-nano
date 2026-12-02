#!/usr/bin/env python3
"""Generate the Jafari Mix v0 starter quality sets (datasets/quality/jafari-mix/*.jsonl).

Deterministic (fixed seed), Python standard library only. Expected answers of the
templated classes are COMPUTED here (fractions/decimal for arithmetic, datetime for
dates, json for JSON ops); the hand-written classes (classify, chat_simple, translate)
were verified by hand. `nano-bench dataset validate datasets/quality` then checks
format and that every expected answer passes its own check.

Usage: python3 datasets/quality/tools/gen_jafari_mix.py [--out datasets/quality/jafari-mix]
Format: datasets/README.md.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import random
from decimal import Decimal
from fractions import Fraction

SEED = 20261202
SUITE = "jafari-mix"
N_PER_CLASS = 50

WEEKDAYS_RU = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"]
WEEKDAYS_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
YES_NO = {"ru": ["да", "нет"], "en": ["yes", "no"]}


# ---------------------------------------------------------------- helpers

def fmt(x) -> str:
    """Canonical number: integer without '.0', finite decimals without trailing zeros."""
    f = Fraction(x)
    if f.denominator == 1:
        return str(f.numerator)
    d = f.denominator
    while d % 2 == 0:
        d //= 2
    while d % 5 == 0:
        d //= 5
    assert d == 1, f"non-terminating decimal {f}"
    s = format(Decimal(f.numerator) / Decimal(f.denominator), "f")
    return s.rstrip("0").rstrip(".") if "." in s else s


def fmt_ru(x) -> str:
    return fmt(x).replace(".", ",")


def ru_plural(n: int, one: str, few: str, many: str) -> str:
    n = abs(int(n))
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def jdump(v) -> str:
    return json.dumps(v, ensure_ascii=False, separators=(",", ":"))


def num_check(tol=0):
    return {"type": "numeric", "tolerance": tol}


def task(cls, lang, inp, expected, check, *, context=None, trap=False, tags=()):
    return {"class": cls, "lang": lang, "input": inp, "context": context, "expected": str(expected),
            "check": check, "trap": trap, "tags": list(tags)}


def lang_of(j: int) -> str:
    return "ru" if j % 2 == 0 else "en"


# ---------------------------------------------------------------- arith

def gen_arith(rng, n=N_PER_CLASS):
    out = []
    kinds = ["mul", "addsub", "div", "percent", "power", "paren", "decimal", "precedence", "negative", "remainder"]
    for j in range(n):
        lang, kind = lang_of(j), kinds[(j // 2) % len(kinds)]
        q_ru, q_en = "Ответь только числом.", "Answer with a number only."
        trap = False
        if kind == "mul":
            a, b = rng.randint(12, 99), rng.randint(12, 99)
            expr, val = f"{a} * {b}", a * b
        elif kind == "addsub":
            a, b, c = rng.randint(100, 9999), rng.randint(100, 9999), rng.randint(100, 999)
            expr, val = f"{a} + {b} - {c}", a + b - c
        elif kind == "div":
            b, q = rng.randint(3, 29), rng.randint(11, 99)
            expr, val = f"{b * q} / {b}", q
        elif kind == "percent":
            p, n = rng.choice([5, 10, 12, 15, 20, 25, 30, 40, 75]), rng.randint(2, 50) * 20
            val = Fraction(p * n, 100)
            inp = (f"Сколько будет {p}% от {n}? {q_ru}" if lang == "ru" else f"What is {p}% of {n}? {q_en}")
            out.append(task("arith", lang, inp, fmt(val), num_check(), tags=["percent"]))
            continue
        elif kind == "power":
            base, e = rng.choice([(2, rng.randint(5, 16)), (3, rng.randint(3, 8)), (rng.randint(11, 40), 2)])
            val = base ** e
            inp = (f"Сколько будет {base} в степени {e}? {q_ru}" if lang == "ru"
                   else f"What is {base} to the power of {e}? {q_en}")
            out.append(task("arith", lang, inp, val, num_check(), tags=["power"]))
            continue
        elif kind == "paren":
            a, b, c, d = rng.randint(10, 99), rng.randint(10, 99), rng.randint(2, 12), rng.randint(1, 99)
            expr, val = f"({a} + {b}) * {c} - {d}", (a + b) * c - d
        elif kind == "decimal":
            a = Fraction(rng.randint(11, 199), 10)
            b = Fraction(rng.randint(2, 40), 4)
            val = a * b
            expr_ru, expr_en = f"{fmt_ru(a)} * {fmt_ru(b)}", f"{fmt(a)} * {fmt(b)}"
            inp = (f"Сколько будет {expr_ru}? {q_ru}" if lang == "ru" else f"What is {expr_en}? {q_en}")
            out.append(task("arith", lang, inp, fmt(val), num_check(), tags=["decimal"]))
            continue
        elif kind == "precedence":
            a, b, c = rng.randint(2, 20), rng.randint(2, 12), rng.randint(2, 12)
            expr, val, trap = f"{a} + {b} * {c}", a + b * c, True
        elif kind == "negative":
            a = rng.randint(10, 300)
            b = a + rng.randint(5, 500)
            expr, val = f"{a} - {b}", a - b
        else:  # remainder
            b = rng.randint(3, 19)
            a = rng.randint(50, 999)
            val = a % b
            inp = (f"Найди остаток от деления {a} на {b}. {q_ru}" if lang == "ru"
                   else f"What is the remainder when {a} is divided by {b}? {q_en}")
            out.append(task("arith", lang, inp, val, num_check(), tags=["remainder"]))
            continue
        inp = f"Сколько будет {expr}? {q_ru}" if lang == "ru" else f"What is {expr}? {q_en}"
        out.append(task("arith", lang, inp, fmt(val), num_check(), trap=trap, tags=[kind]))
    return out


# ---------------------------------------------------------------- date_time

def rand_date(rng, y0=2000, y1=2035):
    start = dt.date(y0, 1, 1).toordinal()
    end = dt.date(y1, 12, 31).toordinal()
    return dt.date.fromordinal(rng.randint(start, end))


def gen_date_time(rng, n=N_PER_CLASS):
    out = []
    kinds = ["weekday", "days_between", "add_days", "leap", "time_add", "month_days", "day_of_year"]
    months_ru_gen = ["январе", "феврале", "марте", "апреле", "мае", "июне", "июле", "августе", "сентябре",
                     "октябре", "ноябре", "декабре"]
    months_en = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
                 "October", "November", "December"]
    for j in range(n):
        lang, kind = lang_of(j), kinds[(j // 2) % len(kinds)]
        if kind == "weekday":
            d = rand_date(rng)
            opts = WEEKDAYS_RU if lang == "ru" else WEEKDAYS_EN
            inp = (f"Какой день недели приходится на {d.isoformat()}? Ответь одним словом." if lang == "ru"
                   else f"What day of the week is {d.isoformat()}? Answer with one word.")
            out.append(task("date_time", lang, inp, opts[d.weekday()], {"type": "choice", "options": opts},
                            tags=["weekday"]))
        elif kind == "days_between":
            d1 = rand_date(rng, 2020, 2030)
            d2 = d1 + dt.timedelta(days=rng.randint(5, 400))
            n = (d2 - d1).days
            inp = (f"Сколько дней проходит от {d1.isoformat()} до {d2.isoformat()}? Ответь только числом."
                   if lang == "ru" else
                   f"How many days are there from {d1.isoformat()} to {d2.isoformat()}? Answer with a number only.")
            out.append(task("date_time", lang, inp, n, num_check(), tags=["days_between"]))
        elif kind == "add_days":
            d = rand_date(rng, 2020, 2030)
            k = rng.randint(10, 300)
            r = d + dt.timedelta(days=k)
            inp = (f"Какая дата будет через {k} {ru_plural(k, 'день', 'дня', 'дней')} после {d.isoformat()}? "
                   f"Ответь в формате ГГГГ-ММ-ДД." if lang == "ru" else
                   f"What date is {k} days after {d.isoformat()}? Answer in the format YYYY-MM-DD.")
            out.append(task("date_time", lang, inp, r.isoformat(), {"type": "exact"}, tags=["add_days"]))
        elif kind == "leap":
            y = rng.choice([rng.randint(1890, 2100), rng.choice([1900, 2000, 2100, 2400, 2024, 2026, 2028])])
            leap = y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)
            opts = YES_NO[lang]
            inp = (f"Является ли {y} год високосным? Ответь «да» или «нет»." if lang == "ru"
                   else f"Is {y} a leap year? Answer yes or no.")
            out.append(task("date_time", lang, inp, opts[0] if leap else opts[1], {"type": "choice", "options": opts},
                            tags=["leap_year"]))
        elif kind == "time_add":
            h, m = rng.randint(0, 23), rng.randint(0, 59)
            dh, dm = rng.randint(0, 9), rng.randint(5, 59)
            tot = (h * 60 + m + dh * 60 + dm) % (24 * 60)
            res = f"{tot // 60:02d}:{tot % 60:02d}"
            inp = (f"Сейчас {h:02d}:{m:02d}. Сколько будет времени через {dh} ч {dm} мин? Ответь в формате ЧЧ:ММ."
                   if lang == "ru" else
                   f"It is {h:02d}:{m:02d} now. What time will it be in {dh} h {dm} min? Answer in the format HH:MM.")
            out.append(task("date_time", lang, inp, res, {"type": "exact"}, tags=["time_add"]))
        elif kind == "month_days":
            y, mo = rng.randint(1990, 2040), rng.randint(1, 12)
            nxt = dt.date(y + (mo == 12), mo % 12 + 1, 1)
            n = (nxt - dt.date(y, mo, 1)).days
            inp = (f"Сколько дней в {months_ru_gen[mo - 1]} {y} года? Ответь только числом." if lang == "ru"
                   else f"How many days are there in {months_en[mo - 1]} {y}? Answer with a number only.")
            out.append(task("date_time", lang, inp, n, num_check(), tags=["month_days"]))
        else:  # day_of_year
            d = rand_date(rng, 2020, 2030)
            n = d.timetuple().tm_yday
            inp = (f"Какой по счёту день года приходится на {d.isoformat()} (1 января — первый)? "
                   f"Ответь только числом." if lang == "ru" else
                   f"Which day of the year is {d.isoformat()} (January 1 is day 1)? Answer with a number only.")
            out.append(task("date_time", lang, inp, n, num_check(), tags=["day_of_year"]))
    return out


# ---------------------------------------------------------------- unit_convert

def gen_unit_convert(rng, n=N_PER_CLASS):
    out = []
    kinds = ["km_m", "kg_g", "h_min", "mi_km", "lb_kg", "c_f", "f_c", "in_cm", "binary", "kmh_ms", "hm_min", "ml_l"]
    for j in range(n):
        lang, kind = lang_of(j), kinds[(j // 2) % len(kinds)]
        num_only = "Ответь только числом." if lang == "ru" else "Answer with a number only."
        round2 = "Округли до сотых." if lang == "ru" else "Round to two decimal places."
        tol = 0
        if kind == "km_m":
            x = Fraction(rng.randint(3, 199), rng.choice([1, 2, 4, 10]))
            v = x * 1000
            q = f"Сколько метров в {fmt_ru(x)} км?" if lang == "ru" else f"How many meters are in {fmt(x)} km?"
        elif kind == "kg_g":
            x = Fraction(rng.randint(3, 99), rng.choice([1, 2, 4, 10]))
            v = x * 1000
            q = f"Сколько граммов в {fmt_ru(x)} кг?" if lang == "ru" else f"How many grams are in {fmt(x)} kg?"
        elif kind == "h_min":
            x = rng.randint(2, 48)
            v = x * 60
            q = f"Сколько минут в {x} ч?" if lang == "ru" else f"How many minutes are in {x} hours?"
        elif kind == "mi_km":
            x = rng.randint(5, 300)
            v = (Fraction(x) * Fraction("1.609344")).limit_denominator(10**9)
            v, tol = Fraction(round(v * 100), 100), Fraction(1, 100)
            q = (f"Переведи {x} {ru_plural(x, 'милю', 'мили', 'миль')} в километры (1 миля = 1,609344 км). {round2}"
                 if lang == "ru" else f"Convert {x} miles to kilometers (1 mile = 1.609344 km). {round2}")
        elif kind == "lb_kg":
            x = rng.randint(5, 400)
            v = Fraction(round(Fraction(x) * Fraction("0.45359237") * 100), 100)
            tol = Fraction(1, 100)
            q = (f"Переведи {x} {ru_plural(x, 'фунт', 'фунта', 'фунтов')} в килограммы (1 фунт = 0,45359237 кг). "
                 f"{round2}" if lang == "ru" else
                 f"Convert {x} pounds to kilograms (1 lb = 0.45359237 kg). {round2}")
        elif kind == "c_f":
            c = rng.randint(-8, 30) * 5
            v = Fraction(c * 9, 5) + 32
            q = (f"Переведи {c} °C в градусы Фаренгейта." if lang == "ru" else f"Convert {c} °C to degrees Fahrenheit.")
        elif kind == "f_c":
            k = rng.randint(-10, 25)
            f = 32 + 9 * k
            v = 5 * k
            q = (f"Переведи {f} °F в градусы Цельсия." if lang == "ru" else f"Convert {f} °F to degrees Celsius.")
        elif kind == "in_cm":
            x = rng.randint(2, 100)
            v = Fraction(x) * Fraction("2.54")
            q = (f"Сколько сантиметров в {x} {ru_plural(x, 'дюйме', 'дюймах', 'дюймах')} (1 дюйм = 2,54 см)?"
                 if lang == "ru" else f"How many centimeters are in {x} inches (1 inch = 2.54 cm)?")
        elif kind == "binary":
            x = rng.randint(2, 64)
            pair = rng.choice([("ГиБ", "МиБ", "GiB", "MiB"), ("МиБ", "КиБ", "MiB", "KiB"), ("ТиБ", "ГиБ", "TiB", "GiB")])
            v = x * 1024
            q = (f"Сколько {pair[1]} в {x} {pair[0]}?" if lang == "ru" else f"How many {pair[3]} are in {x} {pair[2]}?")
        elif kind == "kmh_ms":
            k = rng.randint(1, 12)
            kmh = 18 * k
            v = 5 * k
            q = (f"Переведи скорость {kmh} км/ч в м/с." if lang == "ru" else f"Convert a speed of {kmh} km/h to m/s.")
        elif kind == "hm_min":
            h, m = rng.randint(1, 9), rng.randint(1, 59)
            v = h * 60 + m
            q = f"Сколько минут в {h} ч {m} мин?" if lang == "ru" else f"How many minutes are in {h} h {m} min?"
        else:  # ml_l
            ml = rng.randint(1, 40) * 125
            v = Fraction(ml, 1000)
            q = f"Сколько литров в {ml} мл?" if lang == "ru" else f"How many liters are in {ml} ml?"
        inp = f"{q} {num_only}"
        out.append(task("unit_convert", lang, inp, fmt(v), num_check(float(tol)), tags=[kind]))
    return out


# ---------------------------------------------------------------- json_ops

NAMES_RU = ["Айгерим", "Олег", "Мария", "Тимур", "Анна", "Дмитрий", "Сауле", "Иван", "Елена", "Арман", "Ольга", "Руслан"]
NAMES_EN = ["Alice", "Bob", "Carol", "David", "Emma", "Frank", "Grace", "Henry", "Irene", "Jack", "Kate", "Leo"]
CITIES_RU = ["Алматы", "Астана", "Казань", "Тбилиси", "Баку", "Сочи", "Ереван", "Бишкек"]
CITIES_EN = ["Boston", "Denver", "Austin", "Seattle", "Dublin", "Oslo", "Toronto", "Madrid"]
PRODUCTS_RU = ["чайник", "лампа", "кружка", "блокнот", "рюкзак", "зонт", "наушники", "кабель"]
PRODUCTS_EN = ["kettle", "lamp", "mug", "notebook", "backpack", "umbrella", "headphones", "cable"]


def gen_json_ops(rng, n=N_PER_CLASS):
    out = []
    kinds = ["get", "count", "sum", "filter", "add", "remove", "rename", "nested", "argmax", "keys"]
    for j in range(n):
        lang, kind = lang_of(j), kinds[(j // 2) % len(kinds)]
        names = NAMES_RU if lang == "ru" else NAMES_EN
        cities = CITIES_RU if lang == "ru" else CITIES_EN
        products = PRODUCTS_RU if lang == "ru" else PRODUCTS_EN
        person = {"name": rng.choice(names), "age": rng.randint(18, 70), "city": rng.choice(cities)}
        strict = {"type": "json_equal"}
        if kind == "get":
            field = rng.choice(["name", "city", "age"])
            exp = person[field]
            q = (f"Дан JSON: {jdump(person)}. Какое значение у поля \"{field}\"? Ответь только значением."
                 if lang == "ru" else
                 f"Given the JSON {jdump(person)}, what is the value of the field \"{field}\"? Answer with the value only.")
            chk = num_check() if field == "age" else {"type": "exact"}
        elif kind == "count":
            items = [{"id": i + 1, "name": rng.choice(products)} for i in range(rng.randint(2, 9))]
            exp = len(items)
            q = (f"Сколько элементов в массиве \"items\"? JSON: {jdump({'items': items})}. Ответь только числом."
                 if lang == "ru" else
                 f"How many elements are in the array \"items\"? JSON: {jdump({'items': items})}. "
                 f"Answer with a number only.")
            chk = num_check()
        elif kind == "sum":
            items = [{"name": p, "price": rng.randint(1, 200)} for p in rng.sample(products, rng.randint(2, 5))]
            exp = sum(i["price"] for i in items)
            q = (f"Посчитай сумму полей \"price\" всех элементов: {jdump(items)}. Ответь только числом."
                 if lang == "ru" else
                 f"Compute the sum of the \"price\" fields of all elements: {jdump(items)}. Answer with a number only.")
            chk = num_check()
        elif kind == "filter":
            people = [{"name": n, "age": rng.randint(18, 60)} for n in rng.sample(names, 5)]
            thr = 30
            exp = [p["name"] for p in people if p["age"] > thr]
            q = (f"Дан массив: {jdump(people)}. Верни JSON-массив имён (name) всех, кому больше {thr} лет, "
                 f"в исходном порядке. Ответь только JSON." if lang == "ru" else
                 f"Given the array {jdump(people)}, return a JSON array of the names of everyone older than {thr}, "
                 f"in the original order. Answer with JSON only.")
            chk = strict
        elif kind == "add":
            exp = dict(person, active=True)
            q = (f"Добавь в объект {jdump(person)} поле \"active\" со значением true. Верни весь объект, только JSON."
                 if lang == "ru" else
                 f"Add the field \"active\" with value true to the object {jdump(person)}. "
                 f"Return the whole object as JSON only.")
            chk = strict
        elif kind == "remove":
            exp = {k: v for k, v in person.items() if k != "age"}
            q = (f"Удали поле \"age\" из объекта {jdump(person)}. Верни объект, только JSON." if lang == "ru" else
                 f"Remove the field \"age\" from the object {jdump(person)}. Return the object as JSON only.")
            chk = strict
        elif kind == "rename":
            exp = {("full_name" if k == "name" else k): v for k, v in person.items()}
            q = (f"Переименуй ключ \"name\" в \"full_name\" в объекте {jdump(person)}. Верни объект, только JSON."
                 if lang == "ru" else
                 f"Rename the key \"name\" to \"full_name\" in the object {jdump(person)}. "
                 f"Return the object as JSON only.")
            chk = strict
        elif kind == "nested":
            zip_code = str(rng.randint(10000, 99999))
            obj = {"user": {"name": person["name"], "address": {"city": person["city"], "zip": zip_code}}}
            exp = zip_code
            q = (f"Дан JSON: {jdump(obj)}. Какое значение у user.address.zip? Ответь только значением."
                 if lang == "ru" else
                 f"Given the JSON {jdump(obj)}, what is the value of user.address.zip? Answer with the value only.")
            chk = {"type": "exact"}
        elif kind == "argmax":
            prices = rng.sample(range(5, 500), 4)
            items = [{"name": p, "price": c} for p, c in zip(rng.sample(products, 4), prices)]
            exp = max(items, key=lambda i: i["price"])["name"]
            q = (f"У какого товара самая высокая цена? Данные: {jdump(items)}. Ответь только значением поля name."
                 if lang == "ru" else
                 f"Which item has the highest price? Data: {jdump(items)}. Answer with the value of its name field only.")
            chk = {"type": "exact"}
        else:  # keys
            obj = dict(person)
            obj["email"] = f"user{rng.randint(1, 99)}@example.com"
            exp = list(obj.keys())
            q = (f"Перечисли ключи объекта {jdump(obj)} JSON-массивом строк в исходном порядке. Ответь только JSON."
                 if lang == "ru" else
                 f"List the keys of the object {jdump(obj)} as a JSON array of strings in the original order. "
                 f"Answer with JSON only.")
            chk = strict
        expected = jdump(exp) if chk.get("type") == "json_equal" else exp
        out.append(task("json_ops", lang, q, expected, chk, tags=[kind]))
    return out


# ---------------------------------------------------------------- text_transform

WORDS_RU = ["кошка", "дорога", "солнце", "яблоко", "машина", "окно", "берег", "песня", "город", "книга", "лампа",
            "река", "гора", "звезда", "облако", "мост", "парк", "школа"]
WORDS_EN = ["river", "garden", "window", "planet", "silver", "orange", "bridge", "candle", "forest", "rocket",
            "pencil", "market", "island", "button", "ladder", "harbor", "violet", "summer"]


def gen_text_transform(rng, n=N_PER_CLASS):
    out = []
    kinds = ["upper", "lower", "reverse", "count_letter", "count_words", "sort_words", "remove_spaces", "title",
             "replace", "length", "acronym"]
    cs = {"type": "exact", "case_sensitive": True}
    for j in range(n):
        lang, kind = lang_of(j), kinds[(j // 2) % len(kinds)]
        words = WORDS_RU if lang == "ru" else WORDS_EN
        phrase = " ".join(rng.sample(words, rng.randint(2, 4)))
        only = "Ответь только результатом." if lang == "ru" else "Answer with the result only."
        num_only = "Ответь только числом." if lang == "ru" else "Answer with a number only."
        if kind == "upper":
            exp, chk = phrase.upper(), cs
            q = (f"Преобразуй в верхний регистр: «{phrase}». {only}" if lang == "ru"
                 else f"Convert to uppercase: \"{phrase}\". {only}")
        elif kind == "lower":
            src = " ".join(w.upper() if i % 2 == 0 else w.capitalize() for i, w in enumerate(phrase.split()))
            exp, chk = src.lower(), cs
            q = (f"Преобразуй в нижний регистр: «{src}». {only}" if lang == "ru"
                 else f"Convert to lowercase: \"{src}\". {only}")
        elif kind == "reverse":
            w = rng.choice(words)
            exp, chk = w[::-1], cs
            q = (f"Запиши слово «{w}» задом наперёд. {only}" if lang == "ru"
                 else f"Write the word \"{w}\" backwards. {only}")
        elif kind == "count_letter":
            w = rng.choice(words)
            letter = rng.choice(sorted(set(w)))
            exp, chk = w.count(letter), num_check()
            q = (f"Сколько раз буква «{letter}» встречается в слове «{w}»? {num_only}" if lang == "ru"
                 else f"How many times does the letter \"{letter}\" occur in the word \"{w}\"? {num_only}")
        elif kind == "count_words":
            sent = " ".join(rng.choice(words) for _ in range(rng.randint(3, 11)))
            exp, chk = len(sent.split()), num_check()
            q = (f"Сколько слов в строке «{sent}»? {num_only}" if lang == "ru"
                 else f"How many words are in the string \"{sent}\"? {num_only}")
        elif kind == "sort_words":
            ws = rng.sample(words, 4)
            exp, chk = " ".join(sorted(ws)), {"type": "exact"}
            q = (f"Отсортируй слова по алфавиту и выведи через пробел: {' '.join(ws)}. {only}" if lang == "ru"
                 else f"Sort these words alphabetically and output them separated by spaces: {' '.join(ws)}. {only}")
        elif kind == "remove_spaces":
            exp, chk = phrase.replace(" ", ""), cs
            q = (f"Удали все пробелы из строки «{phrase}». {only}" if lang == "ru"
                 else f"Remove all spaces from the string \"{phrase}\". {only}")
        elif kind == "title":
            exp, chk = " ".join(w.capitalize() for w in phrase.split()), cs
            q = (f"Сделай первую букву каждого слова заглавной: «{phrase}». {only}" if lang == "ru"
                 else f"Capitalize the first letter of every word: \"{phrase}\". {only}")
        elif kind == "replace":
            ws = rng.sample(words, 4)
            old, new = ws[1], rng.choice([w for w in words if w not in ws])
            sent = " ".join(ws)
            exp, chk = " ".join(new if w == old else w for w in ws), {"type": "exact"}
            q = (f"Замени слово «{old}» на «{new}» в строке «{sent}». {only}" if lang == "ru"
                 else f"Replace the word \"{old}\" with \"{new}\" in the string \"{sent}\". {only}")
        elif kind == "length":
            exp, chk = len(phrase), num_check()
            q = (f"Сколько символов (включая пробелы) в строке «{phrase}»? {num_only}" if lang == "ru"
                 else f"How many characters (including spaces) are in the string \"{phrase}\"? {num_only}")
        else:  # acronym
            ws = rng.sample(words, 3)
            exp, chk = "".join(w[0].upper() for w in ws), cs
            q = (f"Составь аббревиатуру из первых букв слов «{' '.join(ws)}» заглавными буквами. {only}" if lang == "ru"
                 else f"Make an acronym from the first letters of \"{' '.join(ws)}\" in capital letters. {only}")
        out.append(task("text_transform", lang, q, exp, chk, tags=[kind]))
    return out


# ---------------------------------------------------------------- regex_extract

DOMAINS = ["example.com", "mail.kz", "corp.io", "uni.edu", "shop.org"]


def rand_email(rng, names):
    n = rng.choice(names).lower()
    translit = {"а": "a", "й": "y", "г": "g", "е": "e", "р": "r", "и": "i", "м": "m", "о": "o", "л": "l", "т": "t",
                "у": "u", "н": "n", "д": "d", "ы": "y", "с": "s", "в": "v", "ь": "", "ч": "ch", "к": "k", "я": "ya",
                "ш": "sh", "з": "z", "б": "b", "п": "p", "ф": "f", "х": "h", "ц": "ts", "щ": "sch", "э": "e",
                "ю": "yu", "ж": "zh", "ё": "e"}
    n = "".join(translit.get(c, c) for c in n)
    return f"{n}{rng.choice(['', '.', '_'])}{rng.randint(1, 99)}@{rng.choice(DOMAINS)}"


def rand_phone(rng):
    digits = "7" + "".join(str(rng.randint(0, 9)) for _ in range(10))
    a, b, c, d, e = digits[1:4], digits[4:7], digits[7:9], digits[9:11], digits
    fmt_ = rng.choice([f"+7 {a} {b} {c} {d}", f"+7 ({a}) {b}-{c}-{d}", f"+7-{a}-{b}-{c}-{d}"])
    return fmt_, "+" + e


def gen_regex_extract(rng, n=N_PER_CLASS):
    out = []
    kinds = ["emails", "phones", "urls", "numbers", "dates", "hashtags", "first_email", "count_emails", "money"]
    unordered = {"type": "json_equal", "unordered_arrays": True}
    for j in range(n):
        lang, kind = lang_of(j), kinds[(j // 2) % len(kinds)]
        names = NAMES_RU if lang == "ru" else NAMES_EN
        if kind in ("emails", "first_email", "count_emails"):
            emails = [rand_email(rng, NAMES_EN) for _ in range(rng.randint(2, 4))]
            if lang == "ru":
                text = (f"Пишите {names[0]} на {emails[0]}, бухгалтерия: {emails[1]}"
                        + "".join(f", резерв — {e}" for e in emails[2:]) + ". Спасибо!")
            else:
                text = (f"Contact {names[0]} at {emails[0]}, billing is {emails[1]}"
                        + "".join(f", backup: {e}" for e in emails[2:]) + ". Thanks!")
            if kind == "emails":
                exp, chk = jdump(emails), unordered
                q = (f"Найди все адреса электронной почты и верни JSON-массив строк. Ответь только JSON. Текст: \"{text}\""
                     if lang == "ru" else
                     f"Find all email addresses and return them as a JSON array of strings. JSON only. Text: \"{text}\"")
            elif kind == "first_email":
                exp, chk = emails[0], {"type": "exact"}
                q = (f"Выпиши первый адрес электронной почты из текста. Ответь только адресом. Текст: \"{text}\""
                     if lang == "ru" else
                     f"Write out the first email address in the text. Answer with the address only. Text: \"{text}\"")
            else:
                exp, chk = len(emails), num_check()
                q = (f"Сколько адресов электронной почты в тексте? Ответь только числом. Текст: \"{text}\""
                     if lang == "ru" else
                     f"How many email addresses are in the text? Answer with a number only. Text: \"{text}\"")
        elif kind == "phones":
            ph = [rand_phone(rng) for _ in range(rng.randint(2, 3))]
            if lang == "ru":
                text = f"Звоните {ph[0][0]} или в офис {ph[1][0]}" + "".join(f", склад: {p[0]}" for p in ph[2:]) + "."
                q = ("Найди все номера телефонов и верни JSON-массив строк в формате +7XXXXXXXXXX (только цифры "
                     f"после плюса). Ответь только JSON. Текст: \"{text}\"")
            else:
                text = f"Call {ph[0][0]} or the office at {ph[1][0]}" + "".join(f", warehouse: {p[0]}" for p in ph[2:]) + "."
                q = ("Find all phone numbers and return a JSON array of strings in the format +7XXXXXXXXXX "
                     f"(digits only after the plus). JSON only. Text: \"{text}\"")
            exp, chk = jdump([p[1] for p in ph]), unordered
        elif kind == "urls":
            urls = [f"https://{rng.choice(['docs', 'www', 'api', 'blog'])}.{rng.choice(DOMAINS)}/{rng.choice(WORDS_EN)}"
                    for _ in range(rng.randint(2, 3))]
            text = (f"Документация: {urls[0]} , примеры: {urls[1]}" + "".join(f" , архив: {u}" for u in urls[2:])
                    if lang == "ru" else
                    f"Docs: {urls[0]} , examples: {urls[1]}" + "".join(f" , archive: {u}" for u in urls[2:]))
            exp, chk = jdump(urls), unordered
            q = (f"Найди все URL в тексте и верни JSON-массив строк. Ответь только JSON. Текст: \"{text}\""
                 if lang == "ru" else f"Find all URLs in the text and return a JSON array of strings. JSON only. "
                                      f"Text: \"{text}\"")
        elif kind == "numbers":
            nums = [rng.randint(2, 999) for _ in range(rng.randint(3, 5))]
            if lang == "ru":
                text = (f"На складе {nums[0]} {ru_plural(nums[0], 'коробка', 'коробки', 'коробок')}, "
                        f"отгружено {nums[1]}, в пути {nums[2]}") + "".join(
                    f", брак {n}" for n in nums[3:]) + "."
            else:
                text = f"The warehouse has {nums[0]} boxes, {nums[1]} shipped, {nums[2]} in transit" + "".join(
                    f", {n} damaged" for n in nums[3:]) + "."
            exp, chk = jdump(nums), {"type": "json_equal"}
            q = (f"Выпиши все числа из текста JSON-массивом чисел в порядке появления. Ответь только JSON. "
                 f"Текст: \"{text}\"" if lang == "ru" else
                 f"List all numbers in the text as a JSON array of numbers in order of appearance. JSON only. "
                 f"Text: \"{text}\"")
        elif kind == "dates":
            ds = sorted({rand_date(rng, 2024, 2028).isoformat() for _ in range(rng.randint(2, 3))})
            text = ("Этапы проекта: старт " + ds[0] + ", ревью " + ds[1] + "".join(f", релиз {d}" for d in ds[2:]) + "."
                    if lang == "ru" else
                    "Project milestones: kickoff " + ds[0] + ", review " + ds[1] + "".join(f", release {d}" for d in ds[2:]) + ".")
            exp, chk = jdump(ds), unordered
            q = (f"Найди все даты в формате ГГГГ-ММ-ДД и верни JSON-массив строк. Ответь только JSON. Текст: \"{text}\""
                 if lang == "ru" else
                 f"Find all dates in YYYY-MM-DD format and return a JSON array of strings. JSON only. Text: \"{text}\"")
        elif kind == "hashtags":
            tags = [f"#{w}" for w in rng.sample(WORDS_EN, rng.randint(2, 4))]
            text = ("Отличный день! " + " ".join(tags) + " до встречи" if lang == "ru"
                    else "Great day! " + " ".join(tags) + " see you")
            exp, chk = jdump(tags), unordered
            q = (f"Найди все хэштеги (вместе с символом #) и верни JSON-массив строк. Ответь только JSON. "
                 f"Текст: \"{text}\"" if lang == "ru" else
                 f"Find all hashtags (including the # sign) and return a JSON array of strings. JSON only. "
                 f"Text: \"{text}\"")
        else:  # money
            amount = Fraction(rng.randint(100, 99999), 100)
            money = f"{float(amount):.2f}"
            text = (f"Итого к оплате: ${money} до пятницы, код заказа {rng.randint(1000, 9999)}."
                    if lang == "ru" else
                    f"Total due: ${money} by Friday, order code {rng.randint(1000, 9999)}.")
            exp, chk = fmt(amount), num_check(0.001)
            q = (f"Какая сумма в долларах указана в тексте? Ответь только числом. Текст: \"{text}\"" if lang == "ru"
                 else f"What dollar amount is stated in the text? Answer with a number only. Text: \"{text}\"")
        out.append(task("regex_extract", lang, q, exp, chk, tags=[kind]))
    return out


# ---------------------------------------------------------------- classify (hand-written, verified)

SENTIMENT = [
    ("ru", "Доставка опоздала на неделю, а товар пришёл сломанным.", "негативный"),
    ("ru", "Отличный сервис, всё привезли вовремя, очень доволен!", "позитивный"),
    ("ru", "Посылка пришла во вторник, курьер оставил её у двери.", "нейтральный"),
    ("ru", "Ужасное качество, через день всё развалилось. Деньги на ветер.", "негативный"),
    ("ru", "Пицца горячая и вкусная, обязательно закажу ещё.", "позитивный"),
    ("ru", "Магазин работает с девяти до восьми без выходных.", "нейтральный"),
    ("ru", "Персонал грубый, ждали заказ два часа. Больше не придём.", "негативный"),
    ("ru", "Наушники звучат великолепно, батарея держит долго. Рекомендую!", "позитивный"),
    ("ru", "Книга содержит двенадцать глав и словарь терминов.", "нейтральный"),
    ("ru", "Отель грязный, кондиционер не работал, завтрак холодный.", "негативный"),
    ("en", "Absolutely love it, works perfectly and arrived early!", "positive"),
    ("en", "The screen cracked after two days and support never answered.", "negative"),
    ("en", "The package contains one charger and a USB cable.", "neutral"),
    ("en", "Best purchase I have made this year, highly recommended.", "positive"),
    ("en", "Terrible experience, the food was cold and the waiter was rude.", "negative"),
    ("en", "The store opens at 9 a.m. on weekdays.", "neutral"),
    ("en", "Fantastic battery life and the camera is superb.", "positive"),
    ("en", "Waste of money, it stopped working within a week.", "negative"),
    ("en", "The manual is available in English and Spanish.", "neutral"),
    ("en", "Friendly staff and a beautiful view from the room, we will be back!", "positive"),
]
INTENT_OPTS = ["weather", "alarm", "music", "timer", "navigation", "call"]
INTENT = [
    ("ru", "Разбуди меня завтра в семь утра.", "alarm"),
    ("ru", "Будет ли дождь в Алматы в субботу?", "weather"),
    ("ru", "Включи что-нибудь из джаза.", "music"),
    ("ru", "Поставь таймер на пятнадцать минут.", "timer"),
    ("ru", "Как доехать до аэропорта?", "navigation"),
    ("ru", "Позвони маме.", "call"),
    ("ru", "Какая температура будет завтра вечером?", "weather"),
    ("ru", "Построй маршрут до ближайшей аптеки.", "navigation"),
    ("en", "Wake me up at 6:30 tomorrow.", "alarm"),
    ("en", "Will it snow in Denver tonight?", "weather"),
    ("en", "Play my workout playlist.", "music"),
    ("en", "Set a timer for ten minutes.", "timer"),
    ("en", "Give me directions to the train station.", "navigation"),
    ("en", "Call Alice on her mobile.", "call"),
    ("en", "Put on some relaxing piano music.", "music"),
    ("en", "Start a countdown of three minutes.", "timer"),
]
TOPIC_RU = ["спорт", "политика", "экономика", "наука", "медицина", "культура"]
TOPIC_EN = ["sports", "politics", "economy", "science", "health", "culture"]
TOPIC = [
    ("ru", "Сборная выиграла финал чемпионата со счётом 3:1.", "спорт"),
    ("ru", "Парламент принял закон о местном самоуправлении.", "политика"),
    ("ru", "Центральный банк снизил базовую ставку до 9 процентов.", "экономика"),
    ("ru", "Астрономы обнаружили новую экзопланету у ближайшей звезды.", "наука"),
    ("ru", "Врачи рекомендуют делать прививку от гриппа осенью.", "медицина"),
    ("ru", "В театре прошла премьера новой оперы.", "культура"),
    ("ru", "Теннисистка вышла в полуфинал турнира.", "спорт"),
    ("en", "The striker scored twice as the club won the cup final.", "sports"),
    ("en", "The senate passed the budget bill after a long debate.", "politics"),
    ("en", "Inflation slowed to 3 percent as consumer prices stabilized.", "economy"),
    ("en", "Physicists measured the mass of the particle with record precision.", "science"),
    ("en", "A new study links regular exercise to lower blood pressure.", "health"),
    ("en", "The museum opened an exhibition of Impressionist paintings.", "culture"),
    ("en", "The election results will be announced by the commission on Monday.", "politics"),
]


def gen_classify(_rng):
    out = []
    sent_ru, sent_en = ["позитивный", "негативный", "нейтральный"], ["positive", "negative", "neutral"]
    for lang, text, label in SENTIMENT:
        if lang == "ru":
            q = f"Какой это отзыв: позитивный, негативный или нейтральный? Ответь одним словом. Отзыв: «{text}»"
            opts = sent_ru
        else:
            q = f"Is this review positive, negative or neutral? Answer with one word. Review: \"{text}\""
            opts = sent_en
        out.append(task("classify", lang, q, label, {"type": "choice", "options": opts}, tags=["sentiment"]))
    for lang, text, label in INTENT:
        opts_s = ", ".join(INTENT_OPTS)
        q = (f"Определи намерение пользователя. Варианты: {opts_s}. Ответь только одним вариантом. Запрос: «{text}»"
             if lang == "ru" else
             f"Pick the user's intent. Options: {opts_s}. Answer with the option only. Request: \"{text}\"")
        out.append(task("classify", lang, q, label, {"type": "choice", "options": INTENT_OPTS}, tags=["intent"]))
    for lang, text, label in TOPIC:
        opts = TOPIC_RU if lang == "ru" else TOPIC_EN
        q = (f"К какой теме относится новость? Варианты: {', '.join(opts)}. Ответь одним словом из списка. "
             f"Новость: «{text}»" if lang == "ru" else
             f"Which topic does this news belong to? Options: {', '.join(opts)}. Answer with one word from the list. "
             f"News: \"{text}\"")
        out.append(task("classify", lang, q, label, {"type": "choice", "options": opts}, tags=["topic"]))
    assert len(out) == N_PER_CLASS, len(out)
    return out


# ---------------------------------------------------------------- extract_structured

SURNAMES_RU_F = ["Садыкова", "Петрова", "Ахметова", "Смирнова", "Ким", "Иванова"]
SURNAMES_RU_M = ["Садыков", "Петров", "Ахметов", "Смирнов", "Ким", "Иванов"]
FIRST_RU_F = ["Айгерим", "Мария", "Анна", "Сауле", "Елена", "Ольга"]
FIRST_RU_M = ["Тимур", "Олег", "Дмитрий", "Иван", "Арман", "Руслан"]
SURNAMES_EN = ["Smith", "Johnson", "Brown", "Taylor", "Wilson", "Clark"]
COMPANIES = ["Acme Corp", "Northwind", "BlueRiver Labs", "Kaspian Soft", "Orbita Systems", "GreenLeaf Foods"]


def gen_extract_structured(rng, n=N_PER_CLASS):
    out = []
    kinds = ["person", "order", "meeting", "company"]
    chk = {"type": "json_equal", "normalize_strings": True}
    for j in range(n):
        lang, kind = lang_of(j), kinds[(j // 2) % len(kinds)]
        if kind == "person":
            age = rng.randint(19, 65)
            if lang == "ru":
                fem = rng.random() < 0.5
                name = f"{rng.choice(FIRST_RU_F if fem else FIRST_RU_M)} {rng.choice(SURNAMES_RU_F if fem else SURNAMES_RU_M)}"
                city = rng.choice(CITIES_RU)
                email = rand_email(rng, NAMES_EN)
                text = (f"Меня зовут {name}. Мне {age} {ru_plural(age, 'год', 'года', 'лет')}. Пишите на {email}. "
                        f"Город проживания — {city}.")
                q = ('Извлеки данные из текста и верни только JSON с ключами "name", "email", "city", "age" '
                     f'(age — число). Текст: "{text}"')
            else:
                name = f"{rng.choice(NAMES_EN)} {rng.choice(SURNAMES_EN)}"
                city = rng.choice(CITIES_EN)
                email = rand_email(rng, NAMES_EN)
                text = f"Hi, I'm {name}, {age} years old, based in {city}. Reach me at {email}."
                q = ('Extract the data and return only JSON with keys "name", "email", "city", "age" '
                     f'(age is a number). Text: "{text}"')
            exp = {"name": name, "email": email, "city": city, "age": age}
        elif kind == "order":
            qty = rng.randint(2, 40)
            price = Fraction(rng.randint(50, 99999), 100)
            if lang == "ru":
                prod = rng.choice(PRODUCTS_RU)
                text = f"Заказ: {prod}, {qty} шт. по цене {fmt_ru(price)} руб. за штуку."
                q = ('Извлеки данные заказа и верни только JSON с ключами "product", "quantity" (число), '
                     f'"price" (цена за штуку, число). Текст: "{text}"')
            else:
                prod = rng.choice(PRODUCTS_EN)
                text = f"Order: {qty} units of {prod} at {fmt(price)} USD each."
                q = ('Extract the order and return only JSON with keys "product", "quantity" (number), '
                     f'"price" (unit price, number). Text: "{text}"')
            exp = {"product": prod, "quantity": qty, "price": float(price)}
        elif kind == "meeting":
            d = rand_date(rng, 2026, 2028)
            hh, mm = rng.randint(8, 19), rng.choice([0, 15, 30, 45])
            room = rng.randint(1, 30)
            if lang == "ru":
                text = f"Встреча назначена на {d.isoformat()} в {hh:02d}:{mm:02d}, переговорная № {room}."
                q = ('Верни только JSON с ключами "date" (ГГГГ-ММ-ДД), "time" (ЧЧ:ММ), "room" (число). '
                     f'Текст: "{text}"')
            else:
                text = f"The meeting is scheduled for {d.isoformat()} at {hh:02d}:{mm:02d} in room {room}."
                q = ('Return only JSON with keys "date" (YYYY-MM-DD), "time" (HH:MM), "room" (number). '
                     f'Text: "{text}"')
            exp = {"date": d.isoformat(), "time": f"{hh:02d}:{mm:02d}", "room": room}
        else:  # company
            comp = rng.choice(COMPANIES)
            year = rng.randint(1950, 2022)
            emp = rng.randint(12, 950)
            if lang == "ru":
                ceo = f"{rng.choice(FIRST_RU_M)} {rng.choice(SURNAMES_RU_M)}"
                text = (f"Компания {comp} основана в {year} году. Сейчас в ней работает {emp} "
                        f"{ru_plural(emp, 'сотрудник', 'сотрудника', 'сотрудников')}. Генеральный директор — {ceo}.")
                q = ('Верни только JSON с ключами "company", "founded" (год, число), "employees" (число), "ceo". '
                     f'Текст: "{text}"')
            else:
                ceo = f"{rng.choice(NAMES_EN)} {rng.choice(SURNAMES_EN)}"
                text = f"{comp} was founded in {year} and now employs {emp} people. Its CEO is {ceo}."
                q = ('Return only JSON with keys "company", "founded" (year, number), "employees" (number), "ceo". '
                     f'Text: "{text}"')
            exp = {"company": comp, "founded": year, "employees": emp, "ceo": ceo}
        out.append(task("extract_structured", lang, q, jdump(exp), chk, tags=[kind]))
    return out


# ---------------------------------------------------------------- chat_simple (checkable subset, hand-written)

CHAT = [
    # (lang, input, expected, check, tags)
    ("ru", "Какой город является столицей Казахстана? Ответь одним словом.", "Астана",
     {"type": "contains_any", "values": ["Астана", "Astana"]}, ["fact"]),
    ("ru", "Кто написал роман «Война и мир»? Ответь только фамилией автора.", "Толстой",
     {"type": "contains_any", "values": ["Толстой", "Толстого"]}, ["fact"]),
    ("ru", "Сколько планет в Солнечной системе? Ответь только числом.", "8", num_check(), ["fact"]),
    ("ru", "Какой химический элемент обозначается символом Fe? Ответь одним словом.", "железо",
     {"type": "contains_any", "values": ["железо"]}, ["fact"]),
    ("ru", "Какая самая большая планета Солнечной системы? Ответь одним словом.", "Юпитер",
     {"type": "contains_any", "values": ["Юпитер"]}, ["fact"]),
    ("ru", "Столица Франции? Ответь одним словом.", "Париж", {"type": "contains_any", "values": ["Париж"]}, ["fact"]),
    ("ru", "Сколько дней в високосном году? Ответь только числом.", "366", num_check(), ["fact"]),
    ("ru", "На каком материке находится Египет? Ответь одним словом.", "Африка",
     {"type": "contains_any", "values": ["Африка", "Африке"]}, ["fact"]),
    ("ru", "При какой температуре по Цельсию замерзает вода при нормальном давлении? Ответь только числом.", "0",
     num_check(), ["fact"]),
    ("ru", "Какой газ растения поглощают из воздуха для фотосинтеза? Ответь коротко.", "углекислый газ",
     {"type": "contains_any", "values": ["углекислый", "CO2", "диоксид углерода", "CO₂"]}, ["fact"]),
    ("ru", "Кто был первым человеком в космосе? Ответь именем и фамилией.", "Юрий Гагарин",
     {"type": "contains_any", "values": ["Гагарин"]}, ["fact"]),
    ("ru", "Сколько минут в одном часе? Ответь только числом.", "60", num_check(), ["fact"]),
    ("ru", "Какой океан самый большой? Ответь одним словом.", "Тихий",
     {"type": "contains_any", "values": ["Тихий"]}, ["fact"]),
    ("ru", "Ответь ровно одним словом: OK", "OK", {"type": "exact"}, ["instruction"]),
    ("ru", "Перечисли ровно три цвета через запятую, без пояснений.", "красный, синий, зелёный",
     {"type": "regex", "pattern": r"^\s*[^,\n.]+,\s*[^,\n.]+,\s*[^,\n.]+\.?\s*$"}, ["instruction"]),
    ("ru", "Напиши число 7 словом.", "семь", {"type": "contains_any", "values": ["семь"]}, ["instruction"]),
    ("ru", "Вода мокрая? Ответь «да» или «нет».", "да", {"type": "choice", "options": ["да", "нет"]}, ["instruction"]),
    ("ru", "Солнце вращается вокруг Земли? Ответь «да» или «нет».", "нет",
     {"type": "choice", "options": ["да", "нет"]}, ["instruction"]),
    ("ru", "Напиши слово «привет» заглавными буквами и больше ничего.", "ПРИВЕТ",
     {"type": "exact", "case_sensitive": True}, ["instruction"]),
    ("ru", "Ответь только цифрой: сколько у человека рук?", "2", num_check(), ["instruction"]),
    ("ru", "Назови день недели, который идёт после понедельника. Ответь одним словом.", "вторник",
     {"type": "contains_any", "values": ["вторник"]}, ["fact"]),
    ("ru", "Какого цвета ясное небо днём? Ответь одним словом.", "голубое",
     {"type": "contains_any", "values": ["голубое", "голубой", "синее", "синий", "голубого", "синего"]}, ["fact"]),
    ("ru", "Сколько сантиметров в одном метре? Ответь только числом.", "100", num_check(), ["fact"]),
    ("ru", "Какой язык является официальным в Бразилии? Ответь одним словом.", "португальский",
     {"type": "contains_any", "values": ["португальский"]}, ["fact"]),
    ("ru", "Напиши английское слово «hello» в нижнем регистре, без кавычек и пояснений.", "hello",
     {"type": "exact", "case_sensitive": True}, ["instruction"]),
    ("en", "What is the capital of Japan? Answer with one word.", "Tokyo",
     {"type": "contains_any", "values": ["Tokyo"]}, ["fact"]),
    ("en", "Who wrote the novel 'War and Peace'? Answer with the author's last name only.", "Tolstoy",
     {"type": "contains_any", "values": ["Tolstoy"]}, ["fact"]),
    ("en", "What is the boiling point of water at sea level in degrees Celsius? Answer with a number only.", "100",
     num_check(), ["fact"]),
    ("en", "How many continents are there on Earth by the usual count? Answer with a number only.", "7", num_check(),
     ["fact"]),
    ("en", "What is the chemical symbol for gold? Answer with the symbol only.", "Au",
     {"type": "exact", "case_sensitive": True}, ["fact"]),
    ("en", "Which planet is known as the Red Planet? Answer with one word.", "Mars",
     {"type": "contains_any", "values": ["Mars"]}, ["fact"]),
    ("en", "How many legs does a spider have? Answer with a number only.", "8", num_check(), ["fact"]),
    ("en", "What is the largest ocean on Earth? Answer with one word.", "Pacific",
     {"type": "contains_any", "values": ["Pacific"]}, ["fact"]),
    ("en", "Who painted the Mona Lisa? Answer with the artist's name.", "Leonardo da Vinci",
     {"type": "contains_any", "values": ["Leonardo", "da Vinci"]}, ["fact"]),
    ("en", "What gas do humans need to breathe to survive? Answer with one word.", "oxygen",
     {"type": "contains_any", "values": ["oxygen"]}, ["fact"]),
    ("en", "How many hours are in a day? Answer with a number only.", "24", num_check(), ["fact"]),
    ("en", "What is the capital of Canada? Answer with one word.", "Ottawa",
     {"type": "contains_any", "values": ["Ottawa"]}, ["fact"]),
    ("en", "Reply with exactly the word OK and nothing else.", "OK", {"type": "exact"}, ["instruction"]),
    ("en", "Write the number twelve in digits only.", "12", num_check(), ["instruction"]),
    ("en", "Is ice colder than boiling water? Answer yes or no.", "yes",
     {"type": "choice", "options": ["yes", "no"]}, ["instruction"]),
    ("en", "Can fish breathe air like humans do? Answer yes or no.", "no",
     {"type": "choice", "options": ["yes", "no"]}, ["instruction"]),
    ("en", "List exactly three fruits separated by commas, with no explanation.", "apple, banana, cherry",
     {"type": "regex", "pattern": r"^\s*[^,\n.]+,\s*[^,\n.]+,\s*[^,\n.]+\.?\s*$"}, ["instruction"]),
    ("en", "Write the word 'banana' in uppercase and nothing else.", "BANANA",
     {"type": "exact", "case_sensitive": True}, ["instruction"]),
    ("en", "What is the opposite of 'hot'? Answer with one word.", "cold",
     {"type": "contains_any", "values": ["cold"]}, ["fact"]),
    ("en", "Which day comes after Friday? Answer with one word.", "Saturday",
     {"type": "contains_any", "values": ["Saturday"]}, ["fact"]),
    ("en", "Spell the number 5 as a word.", "five", {"type": "contains_any", "values": ["five"]}, ["instruction"]),
    ("en", "What is the freezing point of water in degrees Fahrenheit? Answer with a number only.", "32",
     num_check(), ["fact"]),
    ("en", "How many sides does a triangle have? Answer with a number only.", "3", num_check(), ["fact"]),
    ("en", "What language is primarily spoken in Mexico? Answer with one word.", "Spanish",
     {"type": "contains_any", "values": ["Spanish"]}, ["fact"]),
    ("en", "Answer with a single word: what animal says 'moo'?", "cow",
     {"type": "contains_any", "values": ["cow", "cows"]}, ["fact"]),
]


def gen_chat_simple(_rng):
    out = [task("chat_simple", lang, inp, exp, chk, tags=tags) for lang, inp, exp, chk, tags in CHAT]
    assert len(out) == N_PER_CLASS, len(out)
    return out


# ---------------------------------------------------------------- summarize (templated facts)

COMP_LAT = ["NovaTech", "Altyn Soft", "BrightPath", "Kepler Robotics", "Silk Data", "Orion Foods", "Arman Logistics",
            "Zenit Energy", "Tulpar Motors", "Aqua Systems"]
CITY_INDECL_RU = ["Алматы", "Тбилиси", "Баку", "Сочи", "Осло", "Хельсинки", "Торонто", "Токио", "Чикаго", "Мюнхен"]
# "Мюнхен" is declinable: the text says "в городе Мюнхен", a summary says "в Мюнхене".
CITY_LOC_RU = {"Мюнхен": "Мюнхене"}
CITY_FORMS_RU = {"Мюнхен": ["Мюнхен", "Мюнхене", "Мюнхена", "Мюнхеном", "Мюнхену"]}
CITY_EN2 = ["Almaty", "Tbilisi", "Baku", "Oslo", "Helsinki", "Toronto", "Tokyo", "Chicago", "Munich", "Lisbon"]
PRODUCT_LAT = ["Atlas X2", "Nimbus 7", "Vega Pro", "Sirius Mini", "Polaris S", "Lyra One"]

FILLER_RU = [
    "Эксперты отмечают, что рынок в регионе растёт уже несколько лет подряд.",
    "Представители отрасли считают такие шаги важными для развития города.",
    "Подробности сделки стороны пока не раскрывают.",
    "Аналитики ожидают, что спрос сохранится и в следующем году.",
    "Местные власти приветствовали это решение.",
]
FILLER_EN = [
    "Analysts note that the regional market has been growing for several years.",
    "Industry representatives call such steps important for the city.",
    "The parties have not disclosed further details of the deal.",
    "Experts expect demand to remain strong next year.",
    "Local authorities welcomed the decision.",
]


def gen_summarize(rng, n=N_PER_CLASS):
    out = []
    for j in range(n):
        lang = lang_of(j)
        kind = (j // 2) % 5
        comp = rng.choice(COMP_LAT)
        cnt = rng.randint(12, 480)
        fill = rng.sample(FILLER_RU if lang == "ru" else FILLER_EN, 2)
        if lang == "ru":
            city = rng.choice(CITY_INDECL_RU)
            city_loc = CITY_LOC_RU.get(city, city)
            prod = rng.choice(PRODUCT_LAT)
            year = rng.randint(2024, 2028)
            core = [
                (f"Компания {comp} открыла новый офис в городе {city}. В нём будут работать {cnt} "
                 f"{ru_plural(cnt, 'человек', 'человека', 'человек')}.",
                 f"{comp} открыла офис в {city_loc}, где будут работать {cnt} {ru_plural(cnt, 'человек', 'человека', 'человек')}.",
                 [comp, city, str(cnt)]),
                (f"Компания {comp} представила в городе {city} устройство {prod}. Первая партия составит {cnt} "
                 f"{ru_plural(cnt, 'штуку', 'штуки', 'штук')}.",
                 f"{comp} показала {prod} в {city_loc}, первая партия — {cnt} {ru_plural(cnt, 'штука', 'штуки', 'штук')}.",
                 [comp, prod, str(cnt)]),
                (f"В городе {city} компания {comp} построила склад. Проект планируют завершить в {year} году, "
                 f"на складе появится {cnt} рабочих мест.",
                 f"{comp} строит склад в {city_loc}: {cnt} рабочих мест, завершение в {year} году.", [comp, city, str(cnt)]),
                (f"Компания {comp} провела в городе {city} бесплатные курсы программирования. "
                 f"Обучение прошли {cnt} студентов.",
                 f"{comp} обучила {cnt} студентов программированию в {city_loc}.", [comp, city, str(cnt)]),
                (f"Стартап {comp} привлёк инвестиции на развитие сервиса {prod}. Сервисом уже пользуются {cnt} "
                 f"компаний в городе {city}.",
                 f"{comp} получила инвестиции для {prod}, которым пользуются {cnt} "
                 f"{ru_plural(cnt, 'компания', 'компании', 'компаний')} в {city_loc}.",
                 [comp, prod, str(cnt)]),
            ][kind]
            q = "Кратко перескажи текст в 1–2 предложениях, сохранив ключевые факты (кто, где, сколько)."
        else:
            city = rng.choice(CITY_EN2)
            prod = rng.choice(PRODUCT_LAT)
            year = rng.randint(2024, 2028)
            core = [
                (f"{comp} has opened a new office in {city}. The office will employ {cnt} people.",
                 f"{comp} opened an office in {city} for {cnt} employees.", [comp, city, str(cnt)]),
                (f"{comp} presented the {prod} device in {city}. The first batch will be {cnt} units.",
                 f"{comp} unveiled {prod} in {city} with a first batch of {cnt} units.", [comp, prod, str(cnt)]),
                (f"{comp} is building a warehouse in {city}. The project is due in {year} and will create {cnt} jobs.",
                 f"{comp}'s warehouse in {city} will create {cnt} jobs by {year}.", [comp, city, str(cnt)]),
                (f"{comp} ran free programming courses in {city}. A total of {cnt} students completed the training.",
                 f"{comp} trained {cnt} students in programming in {city}.", [comp, city, str(cnt)]),
                (f"The startup {comp} raised funding to develop its {prod} service. {cnt} companies in {city} "
                 f"already use it.",
                 f"{comp} raised money for {prod}, already used by {cnt} companies in {city}.", [comp, prod, str(cnt)]),
            ][kind]
            q = "Summarize the text in 1–2 sentences, keeping the key facts (who, where, how many)."
        text_, ref, facts = core
        parts = [fill[0], text_, fill[1]]
        tags = ["key_facts"]
        forbidden = []
        if j >= N_PER_CLASS:
            # v1 tasks (after the frozen v0 prefix, so v0 draws are unchanged): an
            # unconfirmed figure that a faithful summary must not repeat.
            m = cnt + rng.choice([100, 150, 200, 250, 300])
            parts.insert(2, f"Ранее в прессе называлась цифра {m}, но компания её не подтвердила." if lang == "ru"
                         else f"Earlier reports cited a figure of {m}, which the company has not confirmed.")
            forbidden = [str(m)]
            tags.append("distractor")
        context = " ".join(parts)
        out.append(task("summarize", lang, q, ref, summarize_check(facts, lang, forbidden), context=context,
                        tags=tags))
    return out


def summarize_check(facts, lang, forbidden=()):
    """v1 check: every key fact, 4–45 words, at most 3 sentences, the task language and no
    forbidden (unconfirmed) content."""
    plain = [f for f in facts if f not in CITY_FORMS_RU]
    checks = [{"type": "contains_all", "values": plain}]
    checks += [{"type": "contains_any", "values": CITY_FORMS_RU[f]} for f in facts if f in CITY_FORMS_RU]
    checks += [{"type": "length", "unit": "words", "min": 4, "max": 45},
               {"type": "length", "unit": "sentences", "max": 3},
               {"type": "lang", "lang": lang}]
    if forbidden:
        checks.append({"type": "not_contains", "values": list(forbidden)})
    return {"type": "all_of", "checks": checks}


# ---------------------------------------------------------------- translate (hand-written, verified)

RU_EN = [
    ("Сегодня идёт дождь.", ["rain", "raining", "rainy"], "It is raining today."),
    ("Где находится вокзал?", ["station"], "Where is the train station?"),
    ("У меня есть собака.", ["dog"], "I have a dog."),
    ("Это очень вкусный суп.", ["soup"], "This soup is very tasty."),
    ("Мой брат работает врачом.", ["doctor", "physician"], "My brother works as a doctor."),
    ("Закрой, пожалуйста, окно.", ["window"], "Please close the window."),
    ("Летом мы поедем на море.", ["sea", "seaside", "beach"], "We will go to the sea in summer."),
    ("Сколько стоит этот билет?", ["ticket"], "How much does this ticket cost?"),
    ("Моя сестра учится в университете.", ["university"], "My sister studies at university."),
    ("Я забыл ключи дома.", ["keys", "key"], "I forgot my keys at home."),
    ("Этот мост построили сто лет назад.", ["bridge"], "This bridge was built a hundred years ago."),
    ("Зимой здесь очень холодно.", ["cold"], "It is very cold here in winter."),
    ("Пожалуйста, говорите медленнее.", ["slower", "slowly"], "Please speak more slowly."),
    ("Поезд опаздывает на десять минут.", ["late", "delayed"], "The train is ten minutes late."),
    ("Я хочу купить новый телефон.", ["phone", "telephone", "smartphone"], "I want to buy a new phone."),
    ("В библиотеке тихо.", ["library"], "It is quiet in the library."),
    ("Мама печёт пирог.", ["pie", "cake"], "Mom is baking a pie."),
    ("Река замёрзла.", ["frozen", "froze"], "The river has frozen."),
    ("Он открыл дверь.", ["door"], "He opened the door."),
    ("Наш сад полон цветов.", ["flowers"], "Our garden is full of flowers."),
    ("Я пью кофе каждое утро.", ["coffee"], "I drink coffee every morning."),
    ("Птицы летят на юг.", ["birds"], "The birds are flying south."),
    ("Магазин закрыт в воскресенье.", ["sunday", "sundays"], "The shop is closed on Sunday."),
    ("Учитель объясняет урок.", ["teacher"], "The teacher is explaining the lesson."),
    ("Самолёт приземлился вовремя.", ["plane", "airplane", "aircraft", "aeroplane"], "The plane landed on time."),
]
EN_RU = [
    ("The cat is sleeping on the sofa.", ["кошка", "кот", "котик", "кошечка"], "Кошка спит на диване."),
    ("I am reading a book.", ["книгу", "книга", "книжку"], "Я читаю книгу."),
    ("The weather is nice today.", ["погода"], "Сегодня хорошая погода."),
    ("Where is the hospital?", ["больница", "больницу", "госпиталь"], "Где находится больница?"),
    ("My father is an engineer.", ["инженер", "инженером"], "Мой отец инженер."),
    ("Please open the door.", ["дверь"], "Пожалуйста, открой дверь."),
    ("We live in a big city.", ["городе", "город"], "Мы живём в большом городе."),
    ("The children are playing in the park.", ["парке", "парк"], "Дети играют в парке."),
    ("She bought fresh bread.", ["хлеб"], "Она купила свежий хлеб."),
    ("The meeting starts at noon.", ["полдень", "12"], "Встреча начинается в полдень."),
    ("I need a glass of water.", ["воды", "вода", "воду"], "Мне нужен стакан воды."),
    ("The museum is closed today.", ["музей"], "Музей сегодня закрыт."),
    ("He plays the guitar.", ["гитаре", "гитара", "гитару"], "Он играет на гитаре."),
    ("The snow is falling.", ["снег"], "Идёт снег."),
    ("This road leads to the village.", ["деревне", "деревню", "деревня", "село", "селу"],
     "Эта дорога ведёт в деревню."),
    ("Our teacher is very kind.", ["учитель", "учительница", "преподаватель"], "Наш учитель очень добрый."),
    ("The apples are green.", ["яблоки"], "Яблоки зелёные."),
    ("I lost my umbrella.", ["зонт", "зонтик"], "Я потерял зонт."),
    ("The sun rises in the east.", ["востоке", "восток"], "Солнце встаёт на востоке."),
    ("Turn left at the corner.", ["налево", "влево"], "На углу поверните налево."),
    ("My grandmother lives in the countryside.", ["бабушка"], "Моя бабушка живёт в деревне."),
    ("The milk is in the fridge.", ["молоко"], "Молоко в холодильнике."),
    ("The shop opens at nine.", ["девять", "9"], "Магазин открывается в девять."),
    ("The doctor said I am healthy.", ["врач", "доктор"], "Врач сказал, что я здоров."),
    ("We are waiting for the bus.", ["автобус"], "Мы ждём автобус."),
]


def gen_translate(_rng):
    out = []
    for ru, values, ref in RU_EN:
        q = f"Переведи на английский: «{ru}» Ответь только переводом."
        out.append(task("translate", "ru", q, ref, {"type": "contains_any", "values": values}, tags=["ru-en"]))
    for en, values, ref in EN_RU:
        q = f"Translate into Russian: \"{en}\" Answer with the translation only."
        out.append(task("translate", "en", q, ref, {"type": "contains_any", "values": values}, tags=["en-ru"]))
    assert len(out) == N_PER_CLASS
    return out


# ---------------------------------------------------------------- math_word

def gen_math_word(rng, n=N_PER_CLASS):
    out = []
    kinds = ["apples", "speed", "discount", "average", "age", "change", "area", "share", "growth", "perimeter"]
    for j in range(n):
        lang, kind = lang_of(j), kinds[(j // 2) % len(kinds)]
        num_only = "Ответь только числом." if lang == "ru" else "Answer with a number only."
        name = rng.choice(NAMES_RU if lang == "ru" else NAMES_EN)
        if kind == "apples":
            a, b, c = rng.randint(2, 15), rng.randint(2, 6), rng.randint(3, 12)
            d = rng.randint(1, a + b * c - 1)
            v = a + b * c - d
            q = (f"В корзине было {a} {ru_plural(a, 'яблоко', 'яблока', 'яблок')}. Потом купили ещё {b} "
                 f"{ru_plural(b, 'упаковку', 'упаковки', 'упаковок')} по {c} {ru_plural(c, 'яблоку', 'яблока', 'яблок')}, "
                 f"а {d} {ru_plural(d, 'яблоко', 'яблока', 'яблок')} съели. Сколько яблок осталось?"
                 if lang == "ru" else
                 f"{name} had {a} apples, then bought {b} packs of {c} apples each and ate {d}. "
                 f"How many apples are left?")
        elif kind == "speed":
            vel, t = rng.randint(4, 24) * 5, rng.randint(2, 9)
            v = vel * t
            q = (f"Поезд едет со скоростью {vel} км/ч. Какое расстояние в километрах он проедет за {t} ч?"
                 if lang == "ru" else
                 f"A train travels at {vel} km/h. How many kilometers does it cover in {t} hours?")
        elif kind == "discount":
            p, s = rng.randint(5, 250) * 20, rng.choice([5, 10, 15, 20, 25, 30, 40, 50])
            v = Fraction(p * (100 - s), 100)
            q = (f"Товар стоит {p} руб. Скидка {s}%. Сколько стоит товар со скидкой в рублях?" if lang == "ru"
                 else f"An item costs {p} dollars. The discount is {s}%. What is the price after the discount?")
        elif kind == "average":
            marks = [rng.randint(2, 5) for _ in range(4)] if lang == "ru" else [rng.randint(60, 100) for _ in range(4)]
            v = Fraction(sum(marks), 4)
            q = (f"Оценки ученика: {', '.join(map(str, marks))}. Какой средний балл?" if lang == "ru"
                 else f"A student's scores are {', '.join(map(str, marks))}. What is the average score?")
        elif kind == "age":
            s = rng.randint(3, 15)
            x = rng.randint(1, 20)
            f = 2 * s + x
            v = x
            q = (f"Отцу {f} {ru_plural(f, 'год', 'года', 'лет')}, сыну {s} {ru_plural(s, 'год', 'года', 'лет')}. "
                 f"Через сколько лет отец будет ровно вдвое старше сына?" if lang == "ru" else
                 f"A father is {f} years old and his son is {s}. In how many years will the father be exactly "
                 f"twice as old as the son?")
        elif kind == "change":
            k, c = rng.randint(2, 9), rng.randint(15, 120)
            m = k * c + rng.randint(1, 500)
            v = m - k * c
            q = (f"В кошельке было {m} руб. Купили {k} {ru_plural(k, 'тетрадь', 'тетради', 'тетрадей')} по {c} руб. "
                 f"Сколько рублей осталось?" if lang == "ru" else
                 f"{name} had {m} dollars and bought {k} notebooks at {c} dollars each. How many dollars are left?")
        elif kind == "area":
            a, b = rng.randint(3, 60), rng.randint(3, 60)
            v = a * b
            q = (f"Длина прямоугольника {a} см, ширина {b} см. Найди площадь в квадратных сантиметрах." if lang == "ru"
                 else f"A rectangle is {a} cm long and {b} cm wide. What is its area in square centimeters?")
        elif kind == "share":
            k, qn = rng.randint(2, 9), rng.randint(3, 25)
            n = k * qn
            v = qn
            q = (f"{n} {ru_plural(n, 'конфету', 'конфеты', 'конфет')} разделили поровну между {k} детьми. "
                 f"Сколько конфет получил каждый?" if lang == "ru" else
                 f"{n} candies were shared equally among {k} children. How many candies did each child get?")
        elif kind == "growth":
            a = rng.randint(2, 40) * 50
            pct = rng.choice([4, 5, 8, 10, 12, 15, 20, 25, 30, 50])
            while (a * pct) % 100:  # never taken for the v0 prefix (all v0 prices were whole)
                a = rng.randint(2, 40) * 50
            b = a * (100 + pct) // 100
            assert Fraction(b - a, a) * 100 == pct
            v = pct
            q = (f"Цена выросла с {a} до {b} руб. На сколько процентов выросла цена?" if lang == "ru"
                 else f"The price rose from {a} to {b} dollars. By what percentage did it increase?")
        else:  # perimeter
            a, b = rng.randint(3, 80), rng.randint(3, 80)
            v = 2 * (a + b)
            q = (f"Длина прямоугольного участка {a} м, ширина {b} м. Какой длины нужен забор вокруг участка в метрах?"
                 if lang == "ru" else
                 f"A rectangular plot is {a} m long and {b} m wide. How many meters of fence are needed around it?")
        out.append(task("math_word", lang, f"{q} {num_only}", fmt(v), num_check(), tags=[kind]))
    return out


# ---------------------------------------------------------------- reasoning

PEOPLE_RU = ["Анна", "Борис", "Вика", "Глеб", "Дина"]
PEOPLE_EN = ["Alice", "Ben", "Clara", "Dan", "Eva"]
DATIVE_RU = {"Анна": "Анне", "Борис": "Борису", "Вика": "Вике", "Глеб": "Глебу", "Дина": "Дине"}
SYLL_RU = [("кошки", "млекопитающие", "Мурка", "кошка", "млекопитающее"),
           ("розы", "цветы", "Белла", "роза", "цветок"),
           ("воробьи", "птицы", "Чирик", "воробей", "птица"),
           ("собаки", "животные", "Шарик", "собака", "животное")]
SYLL_EN = [("cats", "mammals", "Tom", "a cat", "a mammal"),
           ("roses", "flowers", "Bella", "a rose", "a flower"),
           ("sparrows", "birds", "Chip", "a sparrow", "a bird"),
           ("dogs", "animals", "Rex", "a dog", "an animal")]


def gen_reasoning(rng, n=N_PER_CLASS):
    out = []
    kinds = ["order", "syllogism", "sequence", "weekday_after", "legs", "queue", "cuts", "older"]
    for j in range(n):
        lang, kind = lang_of(j), kinds[(j // 2) % len(kinds)]
        num_only = "Ответь только числом." if lang == "ru" else "Answer with a number only."
        if kind == "order":
            people = rng.sample(PEOPLE_RU if lang == "ru" else PEOPLE_EN, rng.choice([3, 4]))
            # people[0] tallest ... people[-1] shortest; statements shuffled.
            stm = [(people[i], people[i + 1]) for i in range(len(people) - 1)]
            rng.shuffle(stm)
            ask_tallest = rng.random() < 0.5
            if lang == "ru":
                facts = " ".join(f"{a} выше, чем {b}." for a, b in stm)
                q = f"{facts} Кто самый {'высокий' if ask_tallest else 'низкий'}? Ответь только именем."
            else:
                facts = " ".join(f"{a} is taller than {b}." for a, b in stm)
                q = f"{facts} Who is the {'tallest' if ask_tallest else 'shortest'}? Answer with the name only."
            exp = people[0] if ask_tallest else people[-1]
            chk = {"type": "choice", "options": people}
        elif kind == "syllogism":
            pl, cat, inst, sing, sing_cat = rng.choice(SYLL_RU if lang == "ru" else SYLL_EN)
            valid = rng.random() < 0.5
            yn = YES_NO[lang]
            if lang == "ru":
                mid = inst[0].lower() + inst[1:] if inst.split()[0] in ("Эта", "Этот") else inst
                q = (f"Все {pl} — {cat}. {inst} — {sing}. Следует ли из этого, что {mid} — {sing_cat}? "
                     f"Ответь «да» или «нет»." if valid else
                     f"Все {pl} — {cat}. {inst} — {sing_cat}. Следует ли из этого, что {mid} — {sing}? "
                     f"Ответь «да» или «нет».")
            else:
                mid = inst[0].lower() + inst[1:] if inst.startswith("This ") else inst
                q = (f"All {pl} are {cat}. {inst} is {sing}. Does it follow that {mid} is {sing_cat}? "
                     f"Answer yes or no." if valid else
                     f"All {pl} are {cat}. {inst} is {sing_cat}. Does it follow that {mid} is {sing}? "
                     f"Answer yes or no.")
            exp = yn[0] if valid else yn[1]
            chk = {"type": "choice", "options": yn}
        elif kind == "sequence":
            if rng.random() < 0.5:
                a, d = rng.randint(1, 30), rng.randint(2, 15)
                seq = [a + i * d for i in range(5)]
                nxt = a + 5 * d
            else:
                a, r = rng.randint(1, 5), rng.choice([2, 3])
                seq = [a * r ** i for i in range(5)]
                nxt = a * r ** 5
            q = (f"Продолжи последовательность: {', '.join(map(str, seq))}, … Какое число следующее? {num_only}"
                 if lang == "ru" else
                 f"Continue the sequence: {', '.join(map(str, seq))}, … What number comes next? {num_only}")
            exp, chk = nxt, num_check()
        elif kind == "weekday_after":
            d0, k = rng.randint(0, 6), rng.randint(2, 40)
            days = WEEKDAYS_RU if lang == "ru" else WEEKDAYS_EN
            q = (f"Сегодня {days[d0]}. Какой день недели будет через {k} {ru_plural(k, 'день', 'дня', 'дней')}? "
                 f"Ответь одним словом." if lang == "ru" else
                 f"Today is {days[d0]}. What day of the week will it be in {k} days? Answer with one word.")
            exp, chk = days[(d0 + k) % 7], {"type": "choice", "options": days}
        elif kind == "legs":
            c, k = rng.randint(1, 30), rng.randint(1, 20)
            q = (f"На ферме {c} {ru_plural(c, 'курица', 'курицы', 'куриц')} и {k} {ru_plural(k, 'корова', 'коровы', 'коров')}. "
                 f"Сколько всего ног у этих животных? {num_only}" if lang == "ru" else
                 f"A farm has {c} chickens and {k} cows. How many legs do these animals have in total? {num_only}")
            exp, chk = 2 * c + 4 * k, num_check()
        elif kind == "queue":
            n = rng.randint(5, 40)
            p = rng.randint(1, n)
            q = (f"В очереди {n} человек. Катя стоит {p}-й от начала. Какая она по счёту от конца? {num_only}"
                 if lang == "ru" else
                 f"There are {n} people in a line. Kate is number {p} from the front. "
                 f"What is her position from the back? {num_only}")
            exp, chk = n - p + 1, num_check()
        elif kind == "cuts":
            n = rng.randint(2, 20)
            q = (f"Сколько распилов нужно сделать, чтобы разделить бревно на {n} частей? {num_only}" if lang == "ru"
                 else f"How many cuts are needed to divide a log into {n} pieces? {num_only}")
            exp, chk = n - 1, num_check()
        else:  # older
            a_, b_ = rng.sample(PEOPLE_RU if lang == "ru" else PEOPLE_EN, 2)
            diff, age_b = rng.randint(1, 9), rng.randint(5, 40)
            q = (f"{a_} на {diff} {ru_plural(diff, 'год', 'года', 'лет')} старше, чем {b_}. "
                 f"{DATIVE_RU[b_]} {age_b} {ru_plural(age_b, 'год', 'года', 'лет')}. Сколько лет {DATIVE_RU[a_]}? "
                 f"{num_only}"
                 if lang == "ru" else
                 f"{a_} is {diff} years older than {b_}. {b_} is {age_b}. How old is {a_}? {num_only}")
            exp, chk = age_b + diff, num_check()
        out.append(task("reasoning", lang, q, exp, chk, tags=[kind]))
    return out


# ---------------------------------------------------------------- main (v1)
#
# v1 (Phase 10) layout and split policy:
# - the 50 v0 tasks of each v0 class keep their ids and content and all go to **dev**
#   (the v0 test split was already seen during Phases 3–4: nano-algo's OOD evaluation and
#   regression tests used it), tagged "v0";
# - new tasks are de-duplicated on (input, context) against v0 and each other, balanced
#   RU/EN, then split dev/test by a seeded shuffle stratified by (lang, first tag);
#   for translate and chat_simple, whose v0 dev already holds 50 tasks, all new tasks go
#   to test;
# - dev lives in jafari-mix/<class>.jsonl, the frozen test split in
#   jafari-mix/test/<class>.jsonl (+ MANIFEST.sha256 written by `nano-bench dataset freeze`).

import sys  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import v1_handwritten as hw  # noqa: E402
import v1_templated as tp  # noqa: E402

GENERATORS = [
    ("arith", gen_arith), ("date_time", gen_date_time), ("unit_convert", gen_unit_convert),
    ("json_ops", gen_json_ops), ("text_transform", gen_text_transform), ("regex_extract", gen_regex_extract),
    ("classify", gen_classify), ("extract_structured", gen_extract_structured), ("chat_simple", gen_chat_simple),
    ("summarize", gen_summarize), ("translate", gen_translate), ("math_word", gen_math_word),
    ("reasoning", gen_reasoning),
]
V0_CLASSES = [cls for cls, _ in GENERATORS]
# Total tasks per class in v1 (v0 included).
TARGET = {
    "arith": 350, "date_time": 350, "unit_convert": 350, "json_ops": 350, "text_transform": 350,
    "regex_extract": 350, "extract_structured": 350, "math_word": 350, "reasoning": 350, "classify": 350,
    "summarize": 150, "translate": 100, "chat_simple": 100,
    "similarity": 300, "multi_step": 300, "code": 260, "rewrite": 80, "doc_qa": 106, "search": 68,
}
ALL_NEW_TO_TEST = {"translate", "chat_simple"}
# Hand-written classes: every unique new task is taken (the target above is informative).
TAKE_ALL = {"translate", "chat_simple", "rewrite", "doc_qa", "search"}


def translate_v0_with_second_group(rows):
    """v1 check of the v0 translate pairs: two key-term groups + target language + length."""
    pairs = [(ru, vals, ref, "en") for ru, vals, ref in RU_EN] + [(en, vals, ref, "ru") for en, vals, ref in EN_RU]
    assert len(pairs) == len(rows)
    for r, (src, vals, ref, target) in zip(rows, pairs):
        assert src in r["input"], (src, r["input"])
        r["check"] = hw.translate_check([vals, hw.TRANSLATE_V0_EXTRA[src]], target, ref)
    return rows


def v0_rows(cls):
    gen = dict(GENERATORS)[cls]
    rng = random.Random(f"{SEED}-{cls}")
    rows = gen(rng) if cls in ("classify", "chat_simple", "translate") else gen(rng, N_PER_CLASS)
    assert len(rows) == N_PER_CLASS, (cls, len(rows))
    if cls == "translate":
        translate_v0_with_second_group(rows)
    return rows


def new_candidates(cls, want):
    """New (v1) tasks of a class, in generation order, possibly more than needed."""
    over = 3 * want + 50
    if cls in ("classify", "chat_simple", "translate"):
        if cls == "classify":
            return tp.gen_classify_more(random.Random(f"{SEED}-classify-v1"), over)
        return hw.gen_chat_more() if cls == "chat_simple" else hw.gen_translate_more()
    if cls in V0_CLASSES:
        gen = dict(GENERATORS)[cls]
        # Same RNG stream as v0: the first 50 are exactly the v0 tasks; skip them.
        return gen(random.Random(f"{SEED}-{cls}"), N_PER_CLASS + over)[N_PER_CLASS:]
    rng = random.Random(f"{SEED}-{cls}")
    if cls == "similarity":
        return tp.gen_similarity(rng, over)
    if cls == "multi_step":
        return tp.gen_multi_step(rng, over)
    if cls == "code":
        funcs = hw.gen_code_funcs()
        return funcs + tp.gen_code_output(rng, 3 * (want - len(funcs)) + 50)
    if cls == "rewrite":
        return hw.gen_rewrite()
    if cls == "doc_qa":
        return hw.gen_doc_qa()
    if cls == "search":
        return hw.gen_search()
    raise KeyError(cls)


def pick_new(cls, cands, want, seen):
    """De-duplicate and take `want` tasks, half RU and half EN (code: all function tasks)."""
    quota = {"ru": want // 2, "en": want - want // 2}
    if cls in TAKE_ALL:
        quota = {"ru": len(cands), "en": len(cands)}
    taken = []
    for r in cands:
        key = (r["input"], r["context"])
        if key in seen or quota[r["lang"]] == 0:
            continue
        seen.add(key)
        quota[r["lang"]] -= 1
        taken.append(r)
    if cls in TAKE_ALL:
        if len(taken) != len(cands):
            raise SystemExit(f"{cls}: duplicate hand-written tasks ({len(cands) - len(taken)})")
    elif len(taken) != want:
        raise SystemExit(f"{cls}: only {len(taken)} unique new tasks, want {want} (left {quota})")
    return taken


def stratified_split(cls, rows):
    """dev/test per row: seeded shuffle inside (lang, first tag) groups, then alternate over
    the concatenated groups (each group and the total balanced within ±1)."""
    if cls in ALL_NEW_TO_TEST:
        return ["test"] * len(rows)
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault((r["lang"], r["tags"][0] if r["tags"] else ""), []).append(i)
    rng = random.Random(f"{SEED}-{cls}-split-v1")
    order = []
    for key in sorted(groups):
        idx = groups[key]
        rng.shuffle(idx)
        order.extend(idx)
    split = [""] * len(rows)
    for k, i in enumerate(order):
        split[i] = "test" if k % 2 == 0 else "dev"
    return split


def record(cls, i, split, r):
    rec = {"id": f"mix-{cls}-{i:04d}", "suite": SUITE, "split": split, "class": r["class"], "lang": r["lang"],
           "input": r["input"], "context": r["context"], "expected": r["expected"], "check": r["check"],
           "trap": r["trap"], "tags": r["tags"]}
    for k in ("collection", "sources", "reference"):
        if r.get(k):
            rec[k] = r[k]
    return rec


def main():
    ap = argparse.ArgumentParser()
    here = pathlib.Path(__file__).resolve().parent
    ap.add_argument("--out", default=str(here.parent / "jafari-mix"))
    args = ap.parse_args()
    out_dir = pathlib.Path(args.out)
    (out_dir / "test").mkdir(parents=True, exist_ok=True)
    totals = {"dev": 0, "test": 0}
    print(f"{'class':20s} {'dev':>5s} {'test':>5s}  ru/en")
    for cls in TARGET:
        recs = []
        seen = set()
        n = 0
        if cls in V0_CLASSES:
            for r in v0_rows(cls):
                n += 1
                seen.add((r["input"], r["context"]))
                r["tags"] = r["tags"] + ["v0"]
                recs.append(record(cls, n, "dev", r))
        want = TARGET[cls] - n
        new = pick_new(cls, new_candidates(cls, want), want, seen)
        for r, sp in zip(new, stratified_split(cls, new)):
            n += 1
            recs.append(record(cls, n, sp, r))
        for sp, path in (("dev", out_dir / f"{cls}.jsonl"), ("test", out_dir / "test" / f"{cls}.jsonl")):
            lines = [json.dumps(x, ensure_ascii=False, separators=(",", ":")) for x in recs if x["split"] == sp]
            if lines:
                path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            elif path.exists():
                path.unlink()
            totals[sp] += len(lines)
        dev = sum(x["split"] == "dev" for x in recs)
        ru = sum(x["lang"] == "ru" for x in recs)
        print(f"{cls:20s} {dev:5d} {len(recs) - dev:5d}  {ru}/{len(recs) - ru}")
    print(f"total dev {totals['dev']} test {totals['test']} → {out_dir}")


if __name__ == "__main__":
    main()
