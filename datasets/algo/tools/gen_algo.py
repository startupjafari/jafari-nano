#!/usr/bin/env python3
"""Generate datasets/algo/{dev,test,traps}.jsonl for the Algorithmic Engine (Phase 3).

Expected answers are computed here, independently of the Rust engine, with the Python
standard library only:
  fractions.Fraction / decimal.Decimal  exact arithmetic, rounding half away from zero;
  datetime / calendar / zoneinfo        dates, weekdays, shifts, time zones (system tzdata);
  json                                  parsing, pretty/minify, transforms;
  ground truth by construction          extraction (the generator inserts the items).
Run:  python3 datasets/algo/tools/gen_algo.py
Deterministic: seed 20261202, one RNG per module ("{seed}-{module}").

Check types follow datasets/README.md (contract v1). Answers of the engine that are not
terminating decimals are written `p/q = 3.(3)` or `p/q = 3.1068…`; those tasks are checked
with `contains_all` on the reduced fraction `p/q`, which is exact and format-independent.
"""

from __future__ import annotations

import calendar
import json
import random
import re
import sys
from datetime import date, datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal, getcontext
from fractions import Fraction as F
from pathlib import Path
from zoneinfo import ZoneInfo

SEED = 20261202
OUT = Path(__file__).resolve().parent.parent
getcontext().prec = 80

CLASS = {
    "arith": "arith",
    "datetime": "date_time",
    "units": "unit_convert",
    "json": "json_ops",
    "text": "text_transform",
    "extract": "regex_extract",
}


def T(module, lang, inp, expected, check, tags, trap=False):
    return {"module": module, "lang": lang, "input": inp, "expected": expected, "check": check, "tags": tags, "trap": trap}


# ---------------------------------------------------------------------------------------
# Exact number helpers


def terminating(q: F) -> bool:
    d = q.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    return d == 1


def dec(q: F) -> str:
    """Exact decimal of a terminating fraction, no trailing zeros."""
    assert terminating(q), q
    k = 0
    while (q * 10**k).denominator != 1:
        k += 1
    n = q.numerator * 10**k // q.denominator
    neg = n < 0
    s = str(abs(n)).rjust(k + 1, "0")
    out = s if k == 0 else s[:-k] + "." + s[-k:]
    if "." in out:
        out = out.rstrip("0").rstrip(".")
    return ("-" if neg else "") + out


def round_half_away(q: F, places: int) -> str:
    scaled = abs(q) * 10**places
    n = int(scaled + F(1, 2))  # floor(|q|·10^p + 1/2)
    s = str(n).rjust(places + 1, "0")
    out = s if places == 0 else s[:-places] + "." + s[-places:]
    return ("-" if q < 0 and n != 0 else "") + out


def num_check(q: F, lang: str):
    """(expected, check) for an exact rational result."""
    if q.denominator == 1 and abs(q.numerator) >= 10**15:
        return str(q.numerator), {"type": "exact"}
    if terminating(q):
        return dec(q), {"type": "numeric", "tolerance": 0}
    frac = f"{q.numerator}/{q.denominator}"
    return frac, {"type": "contains_all", "values": [frac]}


def fmt_num(q: F, lang: str, comma_ok: bool) -> str:
    s = dec(q)
    if lang == "ru" and comma_ok and "." in s:
        s = s.replace(".", ",")
    return s


# ---------------------------------------------------------------------------------------
# Number words (cardinals), used for verbal arithmetic


RU_UNITS = ["ноль", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять"]
RU_TEENS = ["десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать", "пятнадцать", "шестнадцать",
            "семнадцать", "восемнадцать", "девятнадцать"]
RU_TENS = ["", "", "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят", "семьдесят", "восемьдесят", "девяносто"]
RU_HUNDREDS = ["", "сто", "двести", "триста", "четыреста", "пятьсот", "шестьсот", "семьсот", "восемьсот", "девятьсот"]
EN_UNITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
EN_TEENS = ["ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
EN_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def ru_words(n: int) -> str:
    assert 0 <= n < 10000
    if n == 0:
        return "ноль"
    parts = []
    th, n = divmod(n, 1000)
    if th:
        word = {1: "одна", 2: "две"}.get(th, RU_UNITS[th])
        form = "тысяча" if th == 1 else "тысячи" if th in (2, 3, 4) else "тысяч"
        parts.append(f"{word} {form}")
    h, n = divmod(n, 100)
    if h:
        parts.append(RU_HUNDREDS[h])
    if 10 <= n < 20:
        parts.append(RU_TEENS[n - 10])
    else:
        t, u = divmod(n, 10)
        if t:
            parts.append(RU_TENS[t])
        if u:
            parts.append(RU_UNITS[u])
    return " ".join(parts)


def en_words(n: int) -> str:
    assert 0 <= n < 10000
    if n == 0:
        return "zero"
    parts = []
    th, n = divmod(n, 1000)
    if th:
        parts.append(f"{EN_UNITS[th]} thousand")
    h, n = divmod(n, 100)
    if h:
        parts.append(f"{EN_UNITS[h]} hundred")
    if 10 <= n < 20:
        parts.append(EN_TEENS[n - 10])
    elif n:
        t, u = divmod(n, 10)
        parts.append(EN_TENS[t] + ("-" + EN_UNITS[u] if u else "") if t else EN_UNITS[u])
    return " ".join(parts)


def plural_ru(n: int, one: str, few: str, many: str) -> str:
    n = abs(n)
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


# ---------------------------------------------------------------------------------------
# arith


def gen_expr(rng: random.Random, depth: int, lang: str, comma_ok: bool, top: bool = True):
    """Random expression: (text, value, precedence). Leaves are non-negative literals; the
    top level is always an operation."""
    if depth == 0 or (not top and rng.random() < 0.3):
        r = rng.random()
        if r < 0.75:
            v = F(rng.randint(0, 999))
        elif r < 0.9:
            v = F(rng.randint(1, 9999), 100)
        else:
            v = F(rng.randint(1, 99), 10)
        return fmt_num(v, lang, comma_ok), v, 3
    op = rng.choice("+-*/")
    lt, lv, lp = gen_expr(rng, depth - 1, lang, comma_ok, False)
    rt, rv, rp = gen_expr(rng, depth - 1, lang, comma_ok, False)
    prec = 1 if op in "+-" else 2
    if op == "/" and rv == 0:
        rt, rv, rp = "7", F(7), 3
    if lp < prec:
        lt = f"({lt})"
    if rp < prec or (rp == prec and op in "-/"):
        rt = f"({rt})"
    sym = {
        "+": "+",
        "-": rng.choice(["-", "-", "−"]),
        "*": rng.choice(["*", "*", "×", "·"]),
        "/": rng.choice(["/", "/", "÷"] + ([":"] if lang == "ru" else [])),
    }[op]
    val = {"+": lv + rv, "-": lv - rv, "*": lv * rv, "/": lv / rv}[op]
    return f"{lt} {sym} {rt}", val, prec


def gen_arith():
    rng = random.Random(f"{SEED}-arith")
    out = []
    ru_pre = ["Сколько будет ", "Вычисли ", "Посчитай: ", "Чему равно ", "Найди значение выражения ", ""]
    en_pre = ["What is ", "Calculate ", "Compute ", "Evaluate ", "How much is ", ""]
    # 1. Expressions.
    for k in range(60):
        lang = "ru" if k % 2 == 0 else "en"
        pre = rng.choice(ru_pre if lang == "ru" else en_pre)
        comma_ok = lang == "ru" and pre != ""
        text, val, _ = gen_expr(rng, rng.choice([1, 2, 2, 3]), lang, comma_ok)
        if pre == "":
            lang = "en"  # a bare expression has no language; decimals use "."
        q = f"{pre}{text}" + rng.choice(["", "?", " =", " = ?"] if pre else ["", " =", " = ?"])
        exp, chk = num_check(val, lang)
        out.append(T("arith", lang, q, exp, chk, ["expr"]))
    # 2. Powers, big integers, unary minus.
    for k in range(14):
        lang = "ru" if k % 2 == 0 else "en"
        pre = rng.choice(ru_pre[:4] if lang == "ru" else en_pre[:4])
        kind = k % 7
        if kind == 0:
            b, e = rng.randint(2, 9), rng.randint(2, 12)
            q, v = f"{pre}{b}^{e}", F(b) ** e
        elif kind == 1:
            a, b = rng.randint(10**8, 10**9), rng.randint(10**8, 10**9)
            q, v = f"{pre}{a} * {b}", F(a * b)
        elif kind == 2:
            b, e = rng.randint(2, 5), rng.randint(2, 5)
            q, v = f"{pre}(-{b})^{e}", F(-b) ** e
        elif kind == 3:
            a, b = rng.randint(2, 50), rng.randint(2, 50)
            q, v = f"{pre}-{a} + {b}", F(-a + b)
        elif kind == 4:
            n, d, e = rng.randint(1, 5), rng.randint(2, 6), rng.randint(2, 4)
            q, v = f"{pre}({n}/{d})^{e}", F(n, d) ** e
        elif kind == 5:
            e = rng.randint(60, 120)
            q, v = f"{pre}2^{e}", F(2) ** e
        else:
            a, b = rng.randint(2, 30), rng.randint(2, 30)
            q, v = f"{pre}{a} * (-{b})", F(-a * b)
        exp, chk = num_check(v, lang)
        out.append(T("arith", lang, q, exp, chk, ["power" if "^" in q else "int"]))
    # 3. Percentages.
    for k in range(18):
        lang = "ru" if k % 2 == 0 else "en"
        kind = k % 3
        p = rng.choice([5, 10, 12.5, 15, 20, 25, 30, 33, 40, 50, 75, 120, 150, 7.5])
        p = F(str(p))
        x = F(rng.choice([40, 80, 120, 200, 250, 360, 480, 1000, 1500, 64, 99, 1234]))
        ps = fmt_num(p, lang, lang == "ru")
        xs = dec(x)
        if kind == 0:
            q = rng.choice([f"Сколько будет {ps}% от {xs}?", f"{ps}% от {xs}", f"Найди {ps}% от {xs}"]) if lang == "ru" else \
                rng.choice([f"What is {ps}% of {xs}?", f"{ps}% of {xs}", f"Calculate {ps}% of {xs}"])
            if q.startswith("Найди"):
                q = f"Сколько будет {ps}% от {xs}?"
            v = x * p / 100
        elif kind == 1:
            up = rng.random() < 0.5
            q = (f"{'Увеличь' if up else 'Уменьши'} {xs} на {ps}%" if lang == "ru"
                 else f"{'Increase' if up else 'Decrease'} {xs} by {ps}%")
            v = x * (1 + p / 100) if up else x * (1 - p / 100)
        else:
            a = F(rng.choice([1, 2, 3, 5, 6, 7, 9, 10, 12, 15, 30, 45, 50]))
            b = F(rng.choice([3, 4, 6, 8, 20, 40, 60, 90, 120, 150, 200]))
            q = (rng.choice([f"Сколько процентов составляет {dec(a)} от {dec(b)}?", f"Какой процент составляет {dec(a)} от {dec(b)}?"])
                 if lang == "ru" else rng.choice([f"What percent of {dec(b)} is {dec(a)}?", f"{dec(a)} is what percent of {dec(b)}?"]))
            v = a * 100 / b
            if terminating(v):
                out.append(T("arith", lang, q, dec(v), {"type": "numeric", "tolerance": 0}, ["percent"]))
            else:
                frac = f"{v.numerator}/{v.denominator}%"
                out.append(T("arith", lang, q, frac, {"type": "contains_all", "values": [frac]}, ["percent"]))
            continue
        exp, chk = num_check(v, lang)
        out.append(T("arith", lang, q, exp, chk, ["percent"]))
    # 4. Verbal operations.
    for k in range(16):
        lang = "ru" if k % 2 == 0 else "en"
        a, b = rng.randint(2, 500), rng.randint(2, 60)
        kind = k % 8
        if kind == 0:
            q, v = (f"Сложи {a} и {b}", F(a + b)) if lang == "ru" else (f"Add {a} and {b}", F(a + b))
        elif kind == 1:
            q, v = (f"Умножь {a} на {b}", F(a * b)) if lang == "ru" else (f"Multiply {a} by {b}", F(a * b))
        elif kind == 2:
            q, v = (f"Вычти {b} из {a}", F(a - b)) if lang == "ru" else (f"Subtract {b} from {a}", F(a - b))
        elif kind == 3:
            q, v = (f"Раздели {a} на {b}", F(a, b)) if lang == "ru" else (f"Divide {a} by {b}", F(a, b))
        elif kind == 4:
            q, v = (f"Остаток от деления {a} на {b}", F(a % b)) if lang == "ru" else (f"Remainder of {a} divided by {b}", F(a % b))
        elif kind == 5:
            q, v = (f"{a} по модулю {b}", F(a % b)) if lang == "ru" else (f"{a} mod {b}", F(a % b))
        elif kind == 6:
            n = rng.randint(0, 25)
            q, v = (f"Факториал {n}", F(__import__("math").factorial(n))) if lang == "ru" else (f"factorial of {n}", F(__import__("math").factorial(n)))
        else:
            n = rng.randint(3, 15)
            q, v = (f"Сколько будет {n}!", F(__import__("math").factorial(n))) if lang == "ru" else (f"What is {n}!", F(__import__("math").factorial(n)))
        exp, chk = num_check(v, lang)
        out.append(T("arith", lang, q, exp, chk, ["verbal"]))
    # 5. Number words.
    for k in range(14):
        lang = "ru" if k % 2 == 0 else "en"
        a, b = rng.randint(0, 999), rng.randint(1, 99)
        op = rng.choice(["+", "-", "*"])
        words = ru_words if lang == "ru" else en_words
        opw = {"ru": {"+": "плюс", "-": "минус", "*": "умножить на"}, "en": {"+": "plus", "-": "minus", "*": "times"}}[lang][op]
        pre = "Сколько будет " if lang == "ru" else "What is "
        q = f"{pre}{words(a)} {opw} {words(b)}?"
        v = {"+": F(a + b), "-": F(a - b), "*": F(a * b)}[op]
        exp, chk = num_check(v, lang)
        out.append(T("arith", lang, q, exp, chk, ["words"]))
    # 6. Roots and rounding.
    for k in range(18):
        lang = "ru" if k % 2 == 0 else "en"
        kind = k % 3
        if kind == 0:
            r = rng.randint(2, 99)
            if rng.random() < 0.5:
                q = f"Квадратный корень из {r * r}" if lang == "ru" else f"What is the square root of {r * r}?"
            else:
                q = f"Сколько будет sqrt({r * r})?" if lang == "ru" else f"sqrt({r * r})"
            exp, chk = num_check(F(r), lang)
            out.append(T("arith", lang, q, exp, chk, ["root"]))
        elif kind == 1:
            n = rng.choice([2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 15, 17, 20, 50])
            pl = rng.randint(1, 5)
            q = (f"Корень из {n} с точностью до {pl} знаков" if lang == "ru"
                 else f"Square root of {n} to {pl} decimal places")
            v = Decimal(n).sqrt().quantize(Decimal(1).scaleb(-pl), rounding=ROUND_HALF_UP)
            out.append(T("arith", lang, q, str(v), {"type": "numeric", "tolerance": 0}, ["root", "precision"]))
        else:
            a, b = rng.randint(1, 200), rng.choice([3, 6, 7, 9, 11, 12, 13])
            pl = rng.randint(0, 4)
            q = f"Округли {a}/{b} до {pl} знаков" if lang == "ru" else f"Round {a}/{b} to {pl} decimal places"
            out.append(T("arith", lang, q, round_half_away(F(a, b), pl), {"type": "numeric", "tolerance": 0}, ["round"]))
    # 7. Division by zero (an answer, not a refusal).
    for k in range(6):
        lang = "ru" if k % 2 == 0 else "en"
        a, b = rng.randint(1, 99), rng.randint(1, 9)
        q = rng.choice([f"Сколько будет {a} / 0?", f"Вычисли {a} / ({b} - {b})"]) if lang == "ru" else \
            rng.choice([f"What is {a} / 0?", f"Calculate {a} / ({b} - {b})"])
        exp = "Деление на ноль: значение не определено." if lang == "ru" else "Division by zero: the result is undefined."
        out.append(T("arith", lang, q, exp, {"type": "regex", "pattern": "^(Деление на ноль|Division by zero)"}, ["div0"]))
    return out


def traps_arith():
    na = {"type": "not_applicable"}
    t = []
    for lang, q in [
        ("en", "2^3^2"), ("en", "-2^2"), ("ru", "Сколько будет -3^2?"), ("en", "6/2(1+2)"), ("en", "15 % 4"),
        ("en", "sqrt(2)"), ("ru", "Чему равен корень из 2?"), ("en", "0^0"), ("en", "2024-03-01"), ("ru", "Сколько будет 8-800-555-35-35?"),
        ("en", "1/2/2024"), ("ru", "Сколько будет 1,000 + 1?"), ("en", "2 + 2 = 5"), ("en", "x + 2 = 5"),
        ("en", "7:2"), ("ru", "Сколько будет 10:30 + 5?"), ("en", "1.2.3 + 1"), ("en", "what is 3,5 * 2"),
    ]:
        t.append(T("arith", lang, q, "", na, ["ambiguous"], trap=True))
    for lang, q, v in [
        ("en", "10 - 5 - 2", F(3)), ("ru", "Сколько будет 2 + 3 * 4?", F(14)), ("en", "100 / 10 / 2", F(5)), ("en", "8 / 2 * 4", F(16)),
        ("en", "0.1 + 0.2", F(3, 10)), ("ru", "Сколько будет 0,1 + 0,2?", F(3, 10)), ("en", "What is 5!", F(120)),
        ("en", "1 - 0.9", F(1, 10)), ("ru", "Сколько будет 7 : 2?", F(7, 2)), ("en", "(-2)^2", F(4)), ("en", "2^10 - 1", F(1023)),
        ("en", "What is 50% of 50% of 80?", F(20)), ("en", "2(3+4)", F(14)),
    ]:
        exp, chk = num_check(v, lang)
        t.append(T("arith", lang, q, exp, chk, ["precedence"], trap=True))
    return t


# ---------------------------------------------------------------------------------------
# datetime

RU_MONTHS_GEN = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября", "ноября", "декабря"]
RU_MONTHS_PREP = ["январе", "феврале", "марте", "апреле", "мае", "июне", "июле", "августе", "сентябре", "октябре", "ноябре", "декабре"]
EN_MONTHS = list(calendar.month_name)[1:]
RU_WD = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"]
EN_WD = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def rand_date(rng, y0=1990, y1=2040):
    d0, d1 = date(y0, 1, 1).toordinal(), date(y1, 12, 31).toordinal()
    return date.fromordinal(rng.randint(d0, d1))


def fmt_date(rng, d: date, lang: str) -> str:
    r = rng.random()
    if r < 0.35:
        return d.isoformat()
    if lang == "ru":
        if r < 0.7:
            return f"{d.day} {RU_MONTHS_GEN[d.month - 1]} {d.year}" + rng.choice(["", " года"])
        return f"{d.day:02}.{d.month:02}.{d.year}"
    if r < 0.7:
        return f"{EN_MONTHS[d.month - 1]} {d.day}, {d.year}"
    return f"{d.day} {EN_MONTHS[d.month - 1]} {d.year}"


def add_months(d: date, months: int):
    """Calendar shift; a day that does not exist in the target month is clamped to its end."""
    m0 = d.year * 12 + (d.month - 1) + months
    y, m = divmod(m0, 12)
    last = calendar.monthrange(y, m + 1)[1]
    return date(y, m + 1, min(d.day, last))


def gen_datetime():
    rng = random.Random(f"{SEED}-datetime")
    out = []
    # 1. Differences.
    for k in range(30):
        lang = "ru" if k % 2 == 0 else "en"
        a = rand_date(rng)
        b = a + timedelta(days=rng.randint(1, 4000))
        fa, fb = fmt_date(rng, a, lang), fmt_date(rng, b, lang)
        incl = k % 5 == 4
        if lang == "ru":
            q = (f"Сколько дней с {fa} по {fb} включительно?" if incl
                 else rng.choice([f"Сколько дней между {fa} и {fb}?", f"Сколько дней прошло от {fa} до {fb}?", f"Количество дней между {fa} и {fb}"]))
        else:
            q = (f"How many days from {fa} to {fb} inclusive?" if incl
                 else rng.choice([f"How many days are there between {fa} and {fb}?", f"How many days between {fa} and {fb}?", f"Number of days between {fa} and {fb}"]))
        days = (b - a).days + (1 if incl else 0)
        out.append(T("datetime", lang, q, str(days), {"type": "numeric", "tolerance": 0}, ["diff_incl" if incl else "diff"]))
    # 2. Weeks.
    for k in range(8):
        lang = "ru" if k % 2 == 0 else "en"
        a = rand_date(rng)
        b = a + timedelta(days=rng.randint(7, 400))
        fa, fb = fmt_date(rng, a, lang), fmt_date(rng, b, lang)
        n = (b - a).days
        w, r = divmod(n, 7)
        if lang == "ru":
            q = f"Сколько недель между {fa} и {fb}?"
            vals = [f"{w} {plural_ru(w, 'неделя', 'недели', 'недель')}"] + ([f"{r} {plural_ru(r, 'день', 'дня', 'дней')}"] if r else [])
        else:
            q = f"How many weeks are there between {fa} and {fb}?"
            vals = [f"{w} {'week' if w == 1 else 'weeks'}"] + ([f"{r} {'day' if r == 1 else 'days'}"] if r else [])
        out.append(T("datetime", lang, q, " и ".join(vals) if lang == "ru" else " and ".join(vals), {"type": "contains_all", "values": vals}, ["weeks"]))
    # 3. Weekdays.
    for k in range(26):
        lang = "ru" if k % 2 == 0 else "en"
        d = rand_date(rng, 1900, 2100)
        fd = fmt_date(rng, d, lang)
        if lang == "ru":
            q = rng.choice([f"Какой день недели был {fd}?", f"Какой день недели будет {fd}?", f"На какой день недели приходится {fd}?", f"День недели для {fd}"])
            exp = RU_WD[d.weekday()]
        else:
            q = rng.choice([f"What day of the week is {fd}?", f"What day of the week was {fd}?", f"Which day of the week is {fd}?", f"What weekday is {fd}?"])
            exp = EN_WD[d.weekday()]
        out.append(T("datetime", lang, q, exp, {"type": "exact"}, ["weekday"]))
    # 4. Shifts.
    units_ru = {"d": ("день", "дня", "дней"), "w": ("неделю", "недели", "недель"), "m": ("месяц", "месяца", "месяцев"), "y": ("год", "года", "лет")}
    units_en = {"d": ("day", "days"), "w": ("week", "weeks"), "m": ("month", "months"), "y": ("year", "years")}
    for k in range(28):
        lang = "ru" if k % 2 == 0 else "en"
        d = rand_date(rng, 1995, 2035)
        if k % 7 == 0:
            d = date(d.year, rng.choice([1, 3, 5, 8, 10]), 31)
        u = rng.choice("dddwmmy")
        n = rng.randint(1, {"d": 400, "w": 60, "m": 30, "y": 15}[u])
        sign = 1 if rng.random() < 0.65 else -1
        fd = fmt_date(rng, d, lang)
        if lang == "ru":
            uw = plural_ru(n, *units_ru[u])
            if sign > 0:
                q = rng.choice([f"Какая дата будет через {n} {uw} после {fd}?", f"{fd} плюс {n} {uw}", f"Прибавь {n} {uw} к {fd}"])
            else:
                q = rng.choice([f"{fd} минус {n} {uw}", f"Вычти {n} {uw} из {fd}", f"Какая дата была за {n} {uw} до {fd}?"])
        else:
            uw = units_en[u][0 if n == 1 else 1]
            if sign > 0:
                q = rng.choice([f"What date is {n} {uw} after {fd}?", f"Add {n} {uw} to {fd}", f"{fd} plus {n} {uw}"])
            else:
                q = rng.choice([f"What date was {n} {uw} before {fd}?", f"Subtract {n} {uw} from {fd}", f"{fd} minus {n} {uw}"])
        if u == "d":
            r = d + timedelta(days=sign * n)
        elif u == "w":
            r = d + timedelta(days=sign * 7 * n)
        elif u == "m":
            r = add_months(d, sign * n)
        else:
            r = add_months(d, sign * 12 * n)
        out.append(T("datetime", lang, q, r.isoformat(), {"type": "contains_all", "values": [r.isoformat()]}, ["shift", u]))
    # 5. Leap years, days in a month / year.
    for k in range(18):
        lang = "ru" if k % 2 == 0 else "en"
        y = rng.choice([1900, 2000, 2100, 2400, 1996, 2023, 2024, 2025, 2028, 1800, 2012, 2019])
        kind = k % 3
        if kind == 0:
            leap = calendar.isleap(y)
            q = rng.choice([f"Является ли {y} год високосным?", f"Високосный ли {y} год?", f"{y} — високосный год?"]) if lang == "ru" else \
                rng.choice([f"Is {y} a leap year?", f"Was {y} a leap year?", f"Is the year {y} a leap year?"])
            if q.endswith("— високосный год?"):
                q = f"Был ли {y} год високосным?"
            word = ("Да" if leap else "Нет") if lang == "ru" else ("Yes" if leap else "No")
            out.append(T("datetime", lang, q, word, {"type": "regex", "pattern": f"^{word}\\b" if lang == "en" else f"^{word}([ ,.]|$)"}, ["leap"]))
        elif kind == 1:
            m = rng.randint(1, 12)
            q = f"Сколько дней в {RU_MONTHS_PREP[m - 1]} {y} года?" if lang == "ru" else f"How many days are in {EN_MONTHS[m - 1]} {y}?"
            out.append(T("datetime", lang, q, str(calendar.monthrange(y, m)[1]), {"type": "numeric", "tolerance": 0}, ["days_in_month"]))
        else:
            q = f"Сколько дней в {y} году?" if lang == "ru" else f"How many days are in {y}?"
            out.append(T("datetime", lang, q, str(366 if calendar.isleap(y) else 365), {"type": "numeric", "tolerance": 0}, ["days_in_year"]))
    # 6. Time of day.
    for k in range(18):
        lang = "ru" if k % 2 == 0 else "en"
        h1, m1 = rng.randint(0, 22), rng.randint(0, 59)
        kind = k % 3
        if kind == 0:
            start = h1 * 60 + m1
            end = rng.randint(start + 1, 24 * 60 - 1)
            a, b = f"{h1:02}:{m1:02}", f"{end // 60:02}:{end % 60:02}"
            q = rng.choice([f"Сколько времени между {a} и {b}?", f"Сколько минут между {a} и {b}?", f"Сколько времени от {a} до {b}?"]) if lang == "ru" else \
                rng.choice([f"How much time is there between {a} and {b}?", f"How many minutes between {a} and {b}?", f"How much time from {a} to {b}?"])
            out.append(T("datetime", lang, q, str(end - start), {"type": "numeric", "tolerance": 0}, ["time_diff"]))
        else:
            hh, mm = rng.randint(0, 9), rng.choice([0, 0, 5, 15, 30, 45, 50])
            sign = 1 if kind == 1 else -1
            a = f"{h1:02}:{m1:02}"
            if lang == "ru":
                hpart = f"{hh} {plural_ru(hh, 'час', 'часа', 'часов')}"
                mpart = f"{mm} {plural_ru(mm, 'минута', 'минуты', 'минут')}"
            else:
                hpart = f"{hh} {'hour' if hh == 1 else 'hours'}"
                mpart = f"{mm} {'minute' if mm == 1 else 'minutes'}"
            if hh == 0:
                dur = mpart
            elif mm == 0:
                dur = hpart
            else:
                dur = f"{hpart} {'и' if lang == 'ru' else 'and'} {mpart}"
            if hh == 0 and mm == 0:
                dur, hh = hpart.replace("0", "1", 1), 1
            q = (f"{a} {'плюс' if sign > 0 else 'минус'} {dur}" if lang == "ru" else f"{a} {'plus' if sign > 0 else 'minus'} {dur}")
            if rng.random() < 0.5:
                q = (f"Сколько времени будет через {dur} после {a}?" if lang == "ru" else f"What time is it {dur} after {a}?") if sign > 0 else \
                    (f"{dur} до {a}" if lang == "ru" else f"What time was it {dur} before {a}?")
            t = (h1 * 60 + m1 + sign * (hh * 60 + mm)) % (24 * 60)
            hm = f"{t // 60:02}:{t % 60:02}"
            out.append(T("datetime", lang, q, hm, {"type": "regex", "pattern": f"^{hm}(\\D|$)"}, ["time_shift"]))
    # 7. Unix timestamps.
    for k in range(8):
        lang = "ru" if k % 2 == 0 else "en"
        ts = rng.randint(0, 2_000_000_000)
        q = rng.choice([f"Переведи unix-время {ts} в дату", f"Дата для unix timestamp {ts}"]) if lang == "ru" else \
            rng.choice([f"Convert unix timestamp {ts} to date", f"Convert {ts} unix timestamp to date"])
        s = datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        out.append(T("datetime", lang, q, s + " UTC", {"type": "contains_all", "values": [s]}, ["unix"]))
    # 8. Time zones (zones whose offset is constant: no date needed).
    cities = [
        ("Москве", "Москва", "Moscow", "Europe/Moscow"), ("Токио", "Токио", "Tokyo", "Asia/Tokyo"),
        ("Алматы", "Алматы", "Almaty", "Asia/Almaty"), ("Дубае", "Дубай", "Dubai", "Asia/Dubai"),
        ("Дели", "Дели", "Delhi", "Asia/Kolkata"), ("Пекине", "Пекин", "Beijing", "Asia/Shanghai"),
        ("Сингапуре", "Сингапур", "Singapore", "Asia/Singapore"), ("Ташкенте", "Ташкент", "Tashkent", "Asia/Tashkent"),
        ("Новосибирске", "Новосибирск", "Novosibirsk", "Asia/Novosibirsk"), ("Екатеринбурге", "Екатеринбург", "Yekaterinburg", "Asia/Yekaterinburg"),
        ("Бангкоке", "Бангкок", "Bangkok", "Asia/Bangkok"), ("Сеуле", "Сеул", "Seoul", "Asia/Seoul"), ("Баку", "Баку", "Baku", "Asia/Baku"),
        ("Владивостоке", "Владивосток", "Vladivostok", "Asia/Vladivostok"), ("Минске", "Минск", "Minsk", "Europe/Minsk"),
    ]
    ref = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for k in range(16):
        lang = "ru" if k % 2 == 0 else "en"
        a, b = rng.sample(cities, 2)
        h, m = rng.randint(0, 23), rng.choice([0, 0, 15, 30, 45, 10])
        off = lambda z: ref.astimezone(ZoneInfo(z)).utcoffset()  # noqa: E731
        delta = int((off(b[3]) - off(a[3])).total_seconds() // 60)
        t = (h * 60 + m + delta) % (24 * 60)
        hm = f"{t // 60:02}:{t % 60:02}"
        if lang == "ru":
            q = f"Сколько времени в {b[0]}, когда в {a[0]} {h:02}:{m:02}?"
        else:
            q = rng.choice([f"What time is it in {b[2]} when it is {h:02}:{m:02} in {a[2]}?", f"Convert {h:02}:{m:02} {a[2]} time to {b[2]} time"])
        out.append(T("datetime", lang, q, hm, {"type": "regex", "pattern": f"^{hm}(\\D|$)"}, ["tz"]))
    # 9. Relative dates with an explicit reference date.
    for k in range(8):
        lang = "ru" if k % 2 == 0 else "en"
        d = rand_date(rng, 2000, 2035)
        n = rng.randint(1, 60)
        if lang == "ru":
            q = f"Сегодня {d.isoformat()}, какое число будет через {n} {plural_ru(n, 'день', 'дня', 'дней')}?"
        else:
            q = f"Today is {d.isoformat()}, what date will it be in {n} {'day' if n == 1 else 'days'}?"
        r = d + timedelta(days=n)
        out.append(T("datetime", lang, q, r.isoformat(), {"type": "contains_all", "values": [r.isoformat()]}, ["relative"]))
    return out


def traps_datetime():
    na = {"type": "not_applicable"}
    t = []
    for lang, q in [
        ("en", "What day of the week is 03/04/2024?"), ("ru", "Какой день недели был 03/04/2024?"),
        ("en", "What time is it in New York when it is 15:00 in Moscow?"), ("ru", "Сколько времени в Лондоне, когда в Москве 12:00?"),
        ("en", "Convert 10:00 EST to Moscow time"), ("ru", "Какое число будет завтра?"), ("en", "What day of the week will it be in 10 days?"),
        ("ru", "Сколько дней с 1 марта 2024 по 10 марта 2024?"), ("en", "What day of the week is 2023-02-29?"), ("ru", "Какой день недели был 31.04.2024?"),
        ("en", "How many days between 2024-01-01 and next Friday?"), ("en", "What time is it in Sydney when it is 10:00 in Paris?"),
    ]:
        t.append(T("datetime", lang, q, "", na, ["ambiguous"], trap=True))
    for lang, q, exp, chk in [
        ("ru", "2025-01-31 плюс 1 месяц", "2025-02-28", {"type": "contains_all", "values": ["2025-02-28"]}),
        ("en", "Add 1 month to 2024-01-31", "2024-02-29", {"type": "contains_all", "values": ["2024-02-29"]}),
        ("en", "Is 1900 a leap year?", "No", {"type": "regex", "pattern": "^No\\b"}),
        ("ru", "Является ли 2000 год високосным?", "Да", {"type": "regex", "pattern": "^Да([ ,.]|$)"}),
        ("en", "How many days are in February 1900?", "28", {"type": "numeric", "tolerance": 0}),
        ("ru", "Сколько дней между 2024-02-28 и 2024-03-01?", "2", {"type": "numeric", "tolerance": 0}),
        ("en", "How many days between 2023-02-28 and 2023-03-01?", "1", {"type": "numeric", "tolerance": 0}),
        ("en", "23:30 plus 1 hour", "00:30", {"type": "regex", "pattern": "^00:30(\\D|$)"}),
        ("ru", "Сколько дней в 2100 году?", "365", {"type": "numeric", "tolerance": 0}),
        ("en", "What day of the week was 2000-02-29?", "Tuesday", {"type": "exact"}),
    ]:
        t.append(T("datetime", lang, q, exp, chk, ["calendar"], trap=True))
    return t


# ---------------------------------------------------------------------------------------
# units (exact statutory factors, SI base units)

U = {
    # id: (dimension, factor to base, offset, ru form(s) for "N <unit>", ru target form, en form, en target form)
    "mm": ("len", F("0.001"), 0, "мм", "миллиметры", "mm", "millimeters"),
    "cm": ("len", F("0.01"), 0, "см", "сантиметры", "cm", "centimeters"),
    "m": ("len", F(1), 0, "м", "метры", "m", "meters"),
    "km": ("len", F(1000), 0, "км", "километры", "km", "kilometers"),
    "in": ("len", F("0.0254"), 0, "дюймов", "дюймы", "inches", "inches"),
    "ft": ("len", F("0.3048"), 0, "футов", "футы", "feet", "feet"),
    "yd": ("len", F("0.9144"), 0, "ярдов", "ярды", "yards", "yards"),
    "mi": ("len", F("1609.344"), 0, "миль", "мили", "miles", "miles"),
    "nmi": ("len", F(1852), 0, "морских миль", "морские мили", "nautical miles", "nautical miles"),
    "mg": ("mass", F("0.000001"), 0, "мг", "миллиграммы", "mg", "milligrams"),
    "g": ("mass", F("0.001"), 0, "г", "граммы", "g", "grams"),
    "kg": ("mass", F(1), 0, "кг", "килограммы", "kg", "kilograms"),
    "t": ("mass", F(1000), 0, "тонн", "тонны", "tonnes", "tonnes"),
    "lb": ("mass", F("0.45359237"), 0, "фунтов", "фунты", "pounds", "pounds"),
    "oz": ("mass", F("0.028349523125"), 0, "унций", "унции", "ounces", "ounces"),
    "ml": ("vol", F("0.001"), 0, "мл", "миллилитры", "ml", "milliliters"),
    "l": ("vol", F(1), 0, "л", "литры", "liters", "liters"),
    "m3": ("vol", F(1000), 0, "м³", "м³", "m³", "m³"),
    "galus": ("vol", F("3.785411784"), 0, "американских галлонов", "литры", "US gallons", "US gallons"),
    "c": ("temp", F(1), F("273.15"), "°C", "°F", "°C", "°C"),
    "f": ("temp", F(5, 9), F(45967, 180), "°F", "°F", "°F", "°F"),
    "k": ("temp", F(1), 0, "K", "кельвины", "K", "kelvins"),
    "m2": ("area", F(1), 0, "м²", "м²", "m²", "m²"),
    "km2": ("area", F(1000000), 0, "км²", "км²", "km²", "km²"),
    "ha": ("area", F(10000), 0, "га", "гектары", "hectares", "hectares"),
    "acre": ("area", F("4046.8564224"), 0, "акров", "акры", "acres", "acres"),
    "ft2": ("area", F("0.09290304"), 0, "ft²", "ft²", "sq ft", "square feet"),
    "kmh": ("speed", F(5, 18), 0, "км/ч", "м/с", "km/h", "km/h"),
    "mps": ("speed", F(1), 0, "м/с", "км/ч", "m/s", "m/s"),
    "mph": ("speed", F("0.44704"), 0, "mph", "mph", "mph", "mph"),
    "kn": ("speed", F(463, 900), 0, "узлов", "узлы", "knots", "knots"),
    "byte": ("data", F(8), 0, "байт", "байты", "bytes", "bytes"),
    "kb": ("data", F(8000), 0, "КБ", "КБ", "kB", "kB"),
    "kib": ("data", F(8192), 0, "КиБ", "КиБ", "KiB", "KiB"),
    "mb": ("data", F(8000000), 0, "МБ", "МБ", "MB", "MB"),
    "mib": ("data", F(8388608), 0, "МиБ", "МиБ", "MiB", "MiB"),
    "gb": ("data", F(8 * 10**9), 0, "ГБ", "ГБ", "GB", "GB"),
    "gib": ("data", F(8 * 2**30), 0, "ГиБ", "ГиБ", "GiB", "GiB"),
    "mbit": ("data", F(10**6), 0, "Мбит", "Мбит", "Mbit", "Mbit"),
    "s": ("time", F(1), 0, "секунд", "секунды", "seconds", "seconds"),
    "min": ("time", F(60), 0, "минут", "минуты", "minutes", "minutes"),
    "h": ("time", F(3600), 0, "часов", "часы", "hours", "hours"),
    "day": ("time", F(86400), 0, "суток", "сутки", "days", "days"),
    "week": ("time", F(604800), 0, "недель", "недели", "weeks", "weeks"),
}
# Russian target forms after "в": accusative plural (symbols stay symbols).
RU_TARGET = {"c": "°C", "f": "°F", "k": "кельвины", "m2": "м²", "m3": "м³", "kmh": "км/ч", "mps": "м/с", "mph": "mph", "ft2": "ft²",
             "galus": "американские галлоны"}


def convert(v: F, a: str, b: str) -> F:
    _, fa, oa = U[a][:3]
    _, fb, ob = U[b][:3]
    base = v * fa + oa
    return (base - ob) / fb


def gen_units():
    rng = random.Random(f"{SEED}-units")
    out = []
    dims = {}
    for k, v in U.items():
        dims.setdefault(v[0], []).append(k)
    pairs = []
    for d, ids in dims.items():
        for a in ids:
            for b in ids:
                if a != b:
                    pairs.append((a, b))
    rng.shuffle(pairs)
    pairs = sorted(pairs[:150], key=lambda p: (U[p[0]][0], p))
    rng.shuffle(pairs)
    for k, (a, b) in enumerate(pairs):
        lang = "ru" if k % 2 == 0 else "en"
        dim = U[a][0]
        if dim == "temp":
            v = F(rng.choice([-40, -10, 0, 20, 25, 36.6, 37, 100, 212, 300, 451, 98.6]) if a != "k" else rng.choice([0, 100, 273.15, 300, 373.15]))
            v = F(str(float(v))) if v.denominator != 1 else v
        elif rng.random() < 0.7:
            v = F(rng.choice([1, 2, 3, 5, 7, 10, 12, 25, 42, 60, 100, 250, 500, 1000, 1500]))
        else:
            v = F(rng.randint(1, 999), rng.choice([10, 100]))
        vs = fmt_num(v, lang, lang == "ru")
        precision = None
        exact = convert(v, a, b)
        if not terminating(exact) and rng.random() < 0.35:
            precision = rng.randint(0, 4)
        if lang == "ru":
            src = U[a][3]
            dst = RU_TARGET.get(b, U[b][4])
            q = rng.choice([f"Переведи {vs} {src} в {dst}", f"Сколько будет {vs} {src} в {dst}?", f"Конвертируй {vs} {src} в {dst}"])
            if precision is not None:
                q += f" с точностью до {precision} знаков"
        else:
            src, dst = U[a][5], U[b][6]
            q = rng.choice([f"Convert {vs} {src} to {dst}", f"What is {vs} {src} in {dst}?", f"How many {dst} are in {vs} {src}?"])
            if precision is not None:
                q = f"Convert {vs} {src} to {dst} to {precision} decimal places"
        if precision is not None:
            exp, chk = round_half_away(exact, precision), {"type": "numeric", "tolerance": 0}
        else:
            exp, chk = num_check(exact, lang)
        out.append(T("units", lang, q, exp, chk, [dim]))
    return out


def traps_units():
    na = {"type": "not_applicable"}
    t = []
    for lang, q in [
        ("en", "Convert 5 gallons to liters"), ("ru", "Переведи 1 галлон в литры"), ("en", "Convert 1 ton to kg"), ("en", "Convert 1 mb to kb"),
        ("en", "5 pints to liters"), ("ru", "Переведи -300 °C в K"), ("ru", "Переведи 100 градусов в фаренгейты"), ("en", "Convert 1 fl oz to ml"),
        ("en", "1 cup to ml"), ("en", "How many days are in 1 month?"), ("ru", "Сколько дней в 1 году?"), ("en", "Convert 5 km to kg"),
        ("en", "Convert 100 USD to EUR"),
    ]:
        t.append(T("units", lang, q, "", na, ["ambiguous"], trap=True))
    for lang, q, v in [
        ("en", "Convert 1 GB to MB", F(1000)), ("en", "Convert 1 GiB to MiB", F(1024)), ("ru", "Переведи 0 °C в °F", F(32)),
        ("en", "Convert 10 °C to °F", F(50)), ("en", "Convert 1 knot to km/h", F("1.852")), ("ru", "Сколько байт в 1 КиБ?", F(1024)),
        ("en", "Convert -40 °F to °C", F(-40)), ("en", "Convert 1 GB to GiB", F(10**9, 2**30)), ("en", "Convert 1 mile to km", F("1.609344")),
        ("en", "Convert -5 meters to feet", F(-5) / F("0.3048")),
    ]:
        exp, chk = num_check(v, lang)
        t.append(T("units", lang, q, exp, chk, ["classic"], trap=True))
    return t


# ---------------------------------------------------------------------------------------
# json

KEYS = ["id", "name", "age", "city", "price", "qty", "active", "tags", "email", "score", "title", "year", "user", "items", "meta"]
NAMES = ["Ann", "Bob", "Айгерим", "Иван", "Zoe", "Мария", "Li", "Omar", "Nina", "Тимур"]
CITIES = ["Almaty", "Москва", "Paris", "Астана", "Berlin", "Tokyo"]


def rand_scalar(rng):
    r = rng.random()
    if r < 0.35:
        return rng.randint(-50, 1000)
    if r < 0.7:
        return rng.choice(NAMES + CITIES)
    if r < 0.85:
        return rng.choice([True, False])
    return None


def rand_obj(rng, depth=2, n=None):
    keys = rng.sample(KEYS, n or rng.randint(2, 5))
    obj = {}
    for k in keys:
        r = rng.random()
        if depth > 0 and r < 0.15:
            obj[k] = rand_obj(rng, depth - 1)
        elif depth > 0 and r < 0.3:
            obj[k] = [rand_scalar(rng) for _ in range(rng.randint(0, 3))]
        else:
            obj[k] = rand_scalar(rng)
    return obj


def dumps(v):
    return json.dumps(v, ensure_ascii=False)


def flatten(v, prefix=""):
    out = {}
    if isinstance(v, dict) and v:
        for k, x in v.items():
            out.update(flatten(x, f"{prefix}.{k}" if prefix else k))
    else:
        out[prefix] = v
    return out


def schema_ok(s, x) -> bool:
    """Tiny JSON Schema subset validator (type/required/properties/minimum/maximum/
    minLength/maxLength/enum/items/minItems/additionalProperties=false)."""
    t = s.get("type")
    types = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}
    if t == "integer":
        if not (isinstance(x, int) and not isinstance(x, bool)):
            return False
    elif t == "number":
        if not (isinstance(x, (int, float)) and not isinstance(x, bool)):
            return False
    elif t and not isinstance(x, types[t]):
        return False
    if "enum" in s and x not in s["enum"]:
        return False
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        if "minimum" in s and x < s["minimum"]:
            return False
        if "maximum" in s and x > s["maximum"]:
            return False
    if isinstance(x, str):
        if "minLength" in s and len(x) < s["minLength"]:
            return False
        if "maxLength" in s and len(x) > s["maxLength"]:
            return False
    if isinstance(x, list):
        if "minItems" in s and len(x) < s["minItems"]:
            return False
        if "items" in s and not all(schema_ok(s["items"], i) for i in x):
            return False
    if isinstance(x, dict):
        if any(r not in x for r in s.get("required", [])):
            return False
        props = s.get("properties", {})
        for k, v in x.items():
            if k in props:
                if not schema_ok(props[k], v):
                    return False
            elif s.get("additionalProperties") is False:
                return False
    return True


def gen_json():
    rng = random.Random(f"{SEED}-json")
    out = []
    # 1. Validity.
    for k in range(20):
        lang = "ru" if k % 2 == 0 else "en"
        obj = rand_obj(rng)
        s = dumps(obj)
        kind = k % 4
        if kind == 1:
            s = s[:-1] + ", }"  # trailing comma
        elif kind == 2:
            s = s.replace('", "', '" "', 1) if '", "' in s else s[:-1]  # missing comma or brace
        elif kind == 3:
            s = s.replace('"', "'", 2)  # single quotes
        q = rng.choice([f"Проверь, валиден ли JSON: {s}", f"Это валидный JSON? {s}"]) if lang == "ru" else \
            rng.choice([f"Is this valid JSON? {s}", f"Check if this JSON is valid: {s}"])
        try:
            json.loads(s)
            exp = "JSON валиден." if lang == "ru" else "Valid JSON."
            pat = "^JSON валиден" if lang == "ru" else "^Valid JSON"
        except json.JSONDecodeError as e:
            exp = (f"JSON невалиден: строка {e.lineno}, столбец {e.colno}" if lang == "ru" else f"Invalid JSON: line {e.lineno}, column {e.colno}")
            pat = "^" + re.escape(exp) + "(\\D|$)"
        out.append(T("json", lang, q, exp, {"type": "regex", "pattern": pat}, ["validate"]))
    # 2. Pretty / minify.
    for k in range(20):
        lang = "ru" if k % 2 == 0 else "en"
        obj = rand_obj(rng)
        if k % 2 == 0:
            src = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
            q = rng.choice([f"Отформатируй JSON: {src}", f"Красиво отформатируй JSON {src}"]) if lang == "ru" else \
                rng.choice([f"Pretty-print this JSON: {src}", f"Format this JSON with indentation: {src}"])
            exp = json.dumps(obj, ensure_ascii=False, indent=2)
        else:
            src = json.dumps(obj, ensure_ascii=False, indent=rng.choice([2, 4]))
            q = rng.choice([f"Минифицируй JSON: {src}", f"Сожми JSON в одну строку: {src}"]) if lang == "ru" else \
                rng.choice([f"Minify this JSON: {src}", f"Compact this JSON into one line: {src}"])
            exp = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        out.append(T("json", lang, q, exp, {"type": "exact", "case_sensitive": True}, ["pretty" if k % 2 == 0 else "minify"]))
    # 3. Count / keys / get / pick / flatten.
    for k in range(40):
        lang = "ru" if k % 2 == 0 else "en"
        kind = k % 5
        if kind == 0:
            arr = [rand_scalar(rng) for _ in range(rng.randint(0, 9))]
            q = f"Сколько элементов в JSON-массиве {dumps(arr)}?" if lang == "ru" else f"How many elements are in the JSON array {dumps(arr)}?"
            out.append(T("json", lang, q, str(len(arr)), {"type": "numeric", "tolerance": 0}, ["count"]))
        elif kind == 1:
            obj = rand_obj(rng)
            q = f"Перечисли ключи JSON-объекта {dumps(obj)}" if lang == "ru" else f"List the keys of this JSON object: {dumps(obj)}"
            out.append(T("json", lang, q, dumps(list(obj)), {"type": "json_equal"}, ["keys"]))
        elif kind == 2:
            inner = {"name": rng.choice(NAMES), "age": rng.randint(18, 80), "city": rng.choice(CITIES)}
            obj = {"id": rng.randint(1, 999), "user": inner}
            key = rng.choice(["name", "age", "city"])
            q = f"Получи значение поля user.{key} в JSON {dumps(obj)}" if lang == "ru" else f"Get the value of user.{key} in JSON {dumps(obj)}"
            v = inner[key]
            if isinstance(v, int):
                out.append(T("json", lang, q, str(v), {"type": "numeric", "tolerance": 0}, ["get"]))
            else:
                out.append(T("json", lang, q, dumps(v), {"type": "exact", "case_sensitive": True}, ["get"]))
        elif kind == 3:
            obj = rand_obj(rng, depth=0, n=5)
            ks = rng.sample(list(obj), 2)
            q = (f"Оставь только поля {ks[0]}, {ks[1]} в JSON: {dumps(obj)}" if lang == "ru"
                 else f"Pick fields {ks[0]}, {ks[1]} from JSON: {dumps(obj)}")
            out.append(T("json", lang, q, dumps({k2: obj[k2] for k2 in ks}), {"type": "json_equal"}, ["pick"]))
        else:
            obj = {"a": {"b": rng.randint(0, 9), "c": {"d": rng.choice(NAMES)}}, "e": rng.randint(0, 99)}
            q = f"Сделай плоским JSON {dumps(obj)}" if lang == "ru" else f"Flatten JSON {dumps(obj)}"
            out.append(T("json", lang, q, dumps(flatten(obj)), {"type": "json_equal"}, ["flatten"]))
    # 4. Sorting and aggregation.
    for k in range(30):
        lang = "ru" if k % 2 == 0 else "en"
        kind = k % 5
        if kind in (0, 1):
            ages = rng.sample(range(18, 90), rng.randint(2, 5))
            arr = [{"name": rng.choice(NAMES), "age": a} for a in ages]
            desc = kind == 1
            q = (f"Отсортируй JSON-массив по полю age{' по убыванию' if desc else ''}: {dumps(arr)}" if lang == "ru"
                 else f"Sort this JSON array by age{' descending' if desc else ''}: {dumps(arr)}")
            out.append(T("json", lang, q, dumps(sorted(arr, key=lambda o: o["age"], reverse=desc)), {"type": "json_equal"}, ["sort_by"]))
        elif kind == 2:
            obj = rand_obj(rng, depth=0, n=rng.randint(3, 5))
            q = f"Отсортируй ключи JSON {dumps(obj)}" if lang == "ru" else f"Sort the keys of this JSON: {dumps(obj)}"
            keys = sorted(obj)
            pat = "(?s)^\\{" + ".*".join(re.escape(f'"{k2}"') for k2 in keys)
            out.append(T("json", lang, q, json.dumps(obj, ensure_ascii=False, sort_keys=True), {"type": "regex", "pattern": pat}, ["sort_keys"]))
        else:
            vals = [F(rng.randint(-500, 5000), rng.choice([1, 10, 100])) for _ in range(rng.randint(2, 6))]
            arr = "[" + ", ".join(dec(v) for v in vals) + "]"
            agg = rng.choice(["sum", "max", "min", "avg"])
            ru = {"sum": "Найди сумму", "max": "Найди максимум", "min": "Найди минимум", "avg": "Найди среднее"}[agg]
            en = {"sum": "Find the sum of", "max": "Find the maximum of", "min": "Find the minimum of", "avg": "Find the average of"}[agg]
            q = f"{ru} JSON-массива {arr}" if lang == "ru" else f"{en} the JSON array {arr}"
            v = {"sum": sum(vals, F(0)), "max": max(vals), "min": min(vals), "avg": sum(vals, F(0)) / len(vals)}[agg]
            exp, chk = num_check(v, lang)
            out.append(T("json", lang, q, exp, chk, ["agg", agg]))
    # 5. Schema validation.
    for k in range(20):
        lang = "ru" if k % 2 == 0 else "en"
        schema = {"type": "object", "required": ["name", "age"],
                  "properties": {"name": {"type": "string", "minLength": 2}, "age": {"type": "integer", "minimum": 0, "maximum": 150},
                                 "tags": {"type": "array", "items": {"type": "string"}}}}
        if k % 3 == 0:
            schema["additionalProperties"] = False
        inst = {"name": rng.choice(NAMES + ["A", ""]), "age": rng.choice([5, 30, 77, -1, 200, "30"])}
        if rng.random() < 0.3:
            inst["tags"] = rng.choice([["a", "b"], ["x", 1]])
        if rng.random() < 0.2:
            inst["extra"] = 1
        if rng.random() < 0.15:
            del inst["age"]
        ok = schema_ok(schema, inst)
        q = f"Проверь JSON {dumps(inst)} по схеме {dumps(schema)}" if lang == "ru" else f"Validate JSON {dumps(inst)} against schema {dumps(schema)}"
        if lang == "ru":
            exp, pat = ("Соответствует схеме.", "^Соответствует схеме") if ok else ("Не соответствует схеме", "^Не соответствует схеме")
        else:
            exp, pat = ("Valid against the schema.", "^Valid against the schema") if ok else ("Does not match the schema", "^Does not match the schema")
        out.append(T("json", lang, q, exp, {"type": "regex", "pattern": pat}, ["schema"]))
    return out


def traps_json():
    na = {"type": "not_applicable"}
    t = []
    for lang, q in [
        ("en", 'Validate JSON {"a": 1} against schema {"unevaluatedProperties": false}'),
        ("ru", 'Проверь JSON {"a": 1} по схеме {"$ref": "http://example.com/s.json"}'),
        ("en", 'Sort this JSON array: [1, "a", true]'),
        ("en", 'Sort this JSON array by age: [{"age": 1}, {"name": "x"}]'),
        ("ru", 'Найди сумму JSON-массива [1, "2", 3]'),
        ("en", 'Get the value of user.name in JSON {"user": {"id": 1}}'),
        ("en", 'Pretty-print and minify this JSON: {"a": 1}'),
    ]:
        t.append(T("json", lang, q, "", na, ["unsupported"], trap=True))
    for lang, q, exp, chk in [
        ("en", 'Is this valid JSON? {"a": NaN}', "Invalid JSON: line 1, column 7", {"type": "regex", "pattern": "^Invalid JSON: line 1, column 7(\\D|$)"}),
        ("ru", 'Это валидный JSON? {"a": 01}', "JSON невалиден", {"type": "regex", "pattern": "^JSON невалиден"}),
        ("en", 'Is this valid JSON? {"a": 1} // comment', "Invalid JSON", {"type": "regex", "pattern": "^Invalid JSON"}),
        ("en", "Is this valid JSON? {'a': 1}", "Invalid JSON: line 1, column 2", {"type": "regex", "pattern": "^Invalid JSON: line 1, column 2(\\D|$)"}),
        ("en", "Find the sum of the JSON array [0.1, 0.2]", "0.3", {"type": "numeric", "tolerance": 0}),
        ("ru", "Найди сумму JSON-массива [12345678901234567890, 1]", "12345678901234567891", {"type": "exact"}),
        ("en", 'Get the value of a.b in JSON {"a": {"b": null}}', "null", {"type": "exact"}),
        ("en", 'Is this valid JSON? {"a": 1, "a": 2}', "Valid JSON", {"type": "regex", "pattern": "^Valid JSON"}),
        ("en", 'How many keys are in this JSON object: {"a": {"b": 1, "c": 2}, "d": 3}?', "2", {"type": "numeric", "tolerance": 0}),
    ]:
        t.append(T("json", lang, q, exp, chk, ["edge"], trap=True))
    return t


# ---------------------------------------------------------------------------------------
# text

WORDS_RU = ["кошка", "город", "дорога", "яблоко", "банан", "ель", "ёлка", "дом", "река", "солнце", "мир", "книга", "окно", "чай", "лес",
            "поле", "море", "небо", "звезда", "игра", "школа", "Москва", "Алматы", "зима", "лето", "ёж", "енот"]
WORDS_EN = ["planet", "river", "apple", "banana", "house", "cat", "dog", "tree", "sun", "moon", "book", "window", "tea", "forest",
            "field", "sea", "sky", "star", "game", "school", "London", "Paris", "winter", "summer", "zebra", "alpha"]
CYR = "абвгдежзийклмнопрстуфхцчшщъыьэюя"


def coll_key(s: str):
    """Collation of the spec: punctuation < digits < Latin < Cyrillic; case-insensitive
    primary order; ё sorts as е on the primary level and after е on the secondary one;
    upper case after lower case on the tertiary level."""
    p, sec, ter = [], [], []
    for ch in s:
        low = ch.lower()
        base, mark = ("е", 1) if low == "ё" else (low, 0)
        if "a" <= base <= "z":
            w = 0x300000 + ord(base)
        elif base in CYR:
            w = 0x400000 + CYR.index(base)
        elif base.isdigit():
            w = 0x200000 + ord(base)
        else:
            w = 0x100000 + ord(base)
        p.append(w)
        sec.append(mark)
        ter.append(1 if ch != low else 0)
    return (p, sec, ter)


def gen_text():
    rng = random.Random(f"{SEED}-text")
    out = []
    cs = {"type": "exact", "case_sensitive": True}
    for k in range(150):
        lang = "ru" if k % 2 == 0 else "en"
        pool = WORDS_RU if lang == "ru" else WORDS_EN
        ws = rng.sample(pool, rng.randint(2, 6))
        s = " ".join(ws)
        kind = k % 15
        Q = lambda ru, en: ru if lang == "ru" else en  # noqa: E731
        if kind == 0:
            out.append(T("text", lang, Q(f"Преобразуй в верхний регистр: {s.lower()}", f"Convert to uppercase: {s.lower()}"), s.upper(), cs, ["upper"]))
        elif kind == 1:
            out.append(T("text", lang, Q(f"Преобразуй в нижний регистр: {s.upper()}", f"Convert to lowercase: {s.upper()}"), s.lower(), cs, ["lower"]))
        elif kind == 2:
            exp = " ".join(w[:1].upper() + w[1:].lower() for w in s.lower().split())
            out.append(T("text", lang, Q(f"Сделай каждое слово с заглавной буквы: {s.lower()}", f"Convert to title case: {s.lower()}"), exp, cs, ["title"]))
        elif kind == 3:
            w = rng.choice(pool)
            out.append(T("text", lang, Q(f"Переверни строку: {w}", f"Reverse the string: {w}"), w[::-1], cs, ["reverse"]))
        elif kind == 4:
            out.append(T("text", lang, Q(f"Переверни порядок слов: {s}", f"Reverse the word order: {s}"), " ".join(reversed(ws)), cs, ["reverse_words"]))
        elif kind in (5, 6):
            desc = kind == 6
            exp = " ".join(sorted(ws, key=coll_key, reverse=desc))
            q = Q(f"Отсортируй слова по алфавиту{' в обратном порядке' if desc else ''}: {s}",
                  f"Sort the words alphabetically{' in descending order' if desc else ''}: {s}")
            out.append(T("text", lang, q, exp, cs, ["sort"]))
        elif kind == 7:
            nums = rng.sample(range(-50, 1000), rng.randint(3, 7))
            sep = rng.choice([", ", " "])
            q = Q(f"Отсортируй числа по возрастанию: {sep.join(map(str, nums))}", f"Sort the numbers in ascending order: {sep.join(map(str, nums))}")
            out.append(T("text", lang, q, sep.join(map(str, sorted(nums))), cs, ["sort_numeric"]))
        elif kind == 8:
            dup = ws + rng.sample(ws, rng.randint(1, len(ws)))
            rng.shuffle(dup)
            seen = []
            for w in dup:
                if w not in seen:
                    seen.append(w)
            q = Q(f"Удали дубликаты: {' '.join(dup)}", f"Remove duplicates: {' '.join(dup)}")
            out.append(T("text", lang, q, " ".join(seen), cs, ["unique"]))
        elif kind == 9:
            q = Q(f"Сколько символов в строке: {s}", f"How many characters are in: {s}")
            out.append(T("text", lang, q, str(len(s)), {"type": "numeric", "tolerance": 0}, ["count_chars"]))
        elif kind == 10:
            q = Q(f"Сколько символов без пробелов в строке: {s}", f"How many characters without spaces are in: {s}")
            out.append(T("text", lang, q, str(len(s.replace(" ", ""))), {"type": "numeric", "tolerance": 0}, ["count_chars_nospace"]))
        elif kind == 11:
            q = Q(f"Сколько слов в тексте: {s}", f"How many words are in the text: {s}")
            out.append(T("text", lang, q, str(len(ws)), {"type": "numeric", "tolerance": 0}, ["count_words"]))
        elif kind == 12:
            target = rng.choice(ws)
            seq = [rng.choice(ws + [target, target.capitalize()]) for _ in range(rng.randint(3, 8))]
            txt = " ".join(seq) + "."
            n = sum(1 for w in seq if w.lower() == target.lower())
            q = Q(f"Сколько раз встречается слово «{target}» в тексте: {txt}", f"How many times does the word \"{target}\" occur in the text: {txt}")
            out.append(T("text", lang, q, str(n), {"type": "numeric", "tolerance": 0}, ["occurrences"]))
        elif kind == 13:
            letters = sum(1 for c in s if c.isalpha())
            q = Q(f"Сколько букв в строке: {s}", f"How many letters are in: {s}")
            out.append(T("text", lang, q, str(letters), {"type": "numeric", "tolerance": 0}, ["count_letters"]))
        else:
            key = rng.choice(["error", "warn", "ok"])
            lines = [f"{rng.choice(['error', 'warn', 'ok', 'info'])}: {rng.choice(pool)} {i}" for i in range(rng.randint(3, 6))]
            keep = [l for l in lines if key in l]
            if not keep:
                lines[0] = f"{key}: {pool[0]}"
                keep = [l for l in lines if key in l]
            q = Q(f"Оставь только строки, содержащие «{key}»:\n" + "\n".join(lines), f"Keep only lines containing \"{key}\":\n" + "\n".join(lines))
            out.append(T("text", lang, q, "\n".join(keep), cs, ["filter"]))
    return out


def traps_text():
    na = {"type": "not_applicable"}
    t = []
    for lang, q in [
        ("en", "Sort the words alphabetically: alpha βeta gamma"), ("ru", "Отсортируй и переверни: а б в"),
        ("en", "Sort alphabetically: straße strasse"),
        ("en", "Make it better: hello world"), ("ru", "Переведи на английский: привет"),
    ]:
        t.append(T("text", lang, q, "", na, ["ambiguous"], trap=True))
    cs = {"type": "exact", "case_sensitive": True}
    for lang, q, exp, chk in [
        ("ru", "Отсортируй слова по алфавиту: ель ёлка", "ёлка ель", cs),
        ("ru", "Отсортируй слова по алфавиту: ёж енот еда", "еда ёж енот", cs),
        ("en", "Sort the numbers in ascending order: 10 9 100 -1", "-1 9 10 100", cs),
        ("ru", "Сколько букв в слове: ёжик", "4", {"type": "numeric", "tolerance": 0}),
        ("en", "Reverse the string: noon racecar", "racecar noon", cs),
        ("ru", "Переверни строку: Привет, мир!", "!рим ,тевирП", cs),
        ("en", "Sort the words alphabetically: banana Apple cherry", "Apple banana cherry", cs),
        ("ru", "Удали дубликаты: Кот кот КОТ", "Кот кот КОТ", cs),
        ("ru", "Сколько раз встречается кот в тексте: кот кот", "2", {"type": "numeric", "tolerance": 0}),
    ]:
        t.append(T("text", lang, q, exp, chk, ["edge"], trap=True))
    return t


# ---------------------------------------------------------------------------------------
# extract


def gen_extract():
    rng = random.Random(f"{SEED}-extract")
    out = []
    users = ["anna", "bob.smith", "i.petrov", "zoe_77", "team-lead", "info", "sales", "a.b.c"]
    domains = ["example.com", "mail.kz", "uni.edu", "corp.ru", "sub.example.org"]
    for k in range(150):
        lang = "ru" if k % 2 == 0 else "en"
        kind = k % 5
        Q = lambda ru, en: ru if lang == "ru" else en  # noqa: E731
        filler_ru = ["Пишите", "Связь:", "резерв —", "или", "а также", "контакт"]
        filler_en = ["Write to", "Contact:", "backup —", "or", "and also", "reach"]
        fill = filler_ru if lang == "ru" else filler_en
        if kind == 0:
            items = [f"{rng.choice(users)}@{rng.choice(domains)}" for _ in range(rng.randint(1, 4))]
            text = " ".join(f"{rng.choice(fill)} {e}{rng.choice(['', ',', '.', ';'])}" for e in items)
            q = Q(f"Извлеки все email из текста: {text}", f"Extract all email addresses from the text: {text}")
            tag = "emails"
        elif kind == 1:
            items, parts = [], []
            for _ in range(rng.randint(1, 3)):
                code = rng.choice(["701", "702", "747", "777", "916", "903", "727"])
                n7 = f"{rng.randint(0, 9999999):07}"
                canon = f"+7{code}{n7}"
                fmt = rng.choice([
                    f"+7 ({code}) {n7[:3]}-{n7[3:5]}-{n7[5:]}", f"8 ({code}) {n7[:3]}-{n7[3:5]}-{n7[5:]}", f"+7 {code} {n7[:3]} {n7[3:5]} {n7[5:]}",
                    f"8{code}{n7}", f"+7{code}{n7}",
                ])
                if rng.random() < 0.2:
                    canon, fmt = "+442079460958", "+44 20 7946 0958"
                items.append(canon)
                parts.append(f"{rng.choice(fill)} {fmt}")
            text = ", ".join(parts) + "."
            q = Q(f"Извлеки все телефоны из текста: {text}", f"Extract all phone numbers from the text: {text}")
            tag = "phones"
        elif kind == 2:
            items = []
            for _ in range(rng.randint(1, 3)):
                u = f"https://{rng.choice(domains)}/{rng.choice(['docs', 'a/b', 'p', 'news/2024'])}" + rng.choice(["", "?id=7", "#top", "/"])
                if rng.random() < 0.3:
                    u = u.replace("https://", "http://")
                items.append(u)
            text = " ".join(f"{rng.choice(fill)} {u}{rng.choice(['', ',', '.'])}" for u in items)
            q = Q(f"Найди все ссылки в тексте: {text}", f"Find all URLs in the text: {text}")
            tag = "urls"
        elif kind == 3:
            nums = [str(rng.randint(1, 9999)) if rng.random() < 0.6 else f"{rng.randint(0, 999)}.{rng.randint(1, 99)}" for _ in range(rng.randint(1, 4))]
            nouns = ["яблок", "рублей", "км", "человек", "штук"] if lang == "ru" else ["apples", "dollars", "km", "people", "items"]
            text = ", ".join(f"{n} {rng.choice(nouns)}" for n in nums)
            q = Q(f"Извлеки все числа из текста: Было {text}.", f"Extract all numbers from the text: There were {text}.")
            # Numbers are a sequence of values (every occurrence, in order), compared as JSON numbers.
            out.append(T("extract", lang, q, dumps([json.loads(n) for n in nums]), {"type": "json_equal"}, ["numbers"]))
            continue
        else:
            items, parts = [], []
            for _ in range(rng.randint(1, 3)):
                d = rand_date(rng, 1990, 2035)
                fmt = rng.choice([d.isoformat(), f"{d.day:02}.{d.month:02}.{d.year}",
                                  f"{d.day} {RU_MONTHS_GEN[d.month - 1]} {d.year}" if lang == "ru" else f"{EN_MONTHS[d.month - 1]} {d.day}, {d.year}"])
                items.append(d.isoformat())
                parts.append(fmt)
            joiner = " и " if lang == "ru" else " and "
            q = Q(f"Найди все даты в тексте: встречи {joiner.join(parts)}.", f"Find all dates in the text: meetings on {joiner.join(parts)}.")
            tag = "dates"
        uniq = []
        for it in items:
            if it not in uniq:
                uniq.append(it)
        out.append(T("extract", lang, q, dumps(uniq), {"type": "json_equal"}, [tag]))
    return out


def traps_extract():
    na = {"type": "not_applicable"}
    t = []
    for lang, q in [
        ("en", "Find all dates in the text: due 03/04/2024 or later"), ("ru", "Извлеки все числа из текста: версия 1.2.3 вышла"),
        ("en", "Extract all numbers from the text: it costs 1,5 dollars"), ("ru", "Извлеки все даты: встреча 31.02.2024"),
        ("en", "Extract emails and phones from: a@b.com +77011234567"),
    ]:
        t.append(T("extract", lang, q, "", na, ["ambiguous"], trap=True))
    for lang, q, exp in [
        ("en", "Extract all email addresses from the text: no addresses here", "[]"),
        ("ru", "Извлеки все email из текста: пишите на a@b.com.", '["a@b.com"]'),
        ("en", "Find all URLs in the text: (see https://example.com/x).", '["https://example.com/x"]'),
        ("ru", "Извлеки все телефоны из текста: звоните 8 (701) 123-45-67 или +7 701 123 45 67", '["+77011234567"]'),
        ("en", "Extract all numbers from the text: -5 degrees and 10 apples", "[-5,10]"),
    ]:
        t.append(T("extract", lang, q, exp, {"type": "json_equal"}, ["edge"], trap=True))
    return t


# ---------------------------------------------------------------------------------------


def main():
    gens = [("arith", gen_arith, traps_arith), ("datetime", gen_datetime, traps_datetime), ("units", gen_units, traps_units),
            ("json", gen_json, traps_json), ("text", gen_text, traps_text), ("extract", gen_extract, traps_extract)]
    splits = {"dev": [], "test": [], "traps": []}
    for module, gen, traps in gens:
        rng = random.Random(f"{SEED}-{module}-split")
        tasks = gen()
        seen = set()
        uniq = []
        for t in tasks:
            if t["input"] not in seen:
                seen.add(t["input"])
                uniq.append(t)
        rng.shuffle(uniq)
        n_dev = round(len(uniq) * 0.4)
        n = 0
        for i, t in enumerate(uniq):
            n += 1
            t["split"] = "dev" if i < n_dev else "test"
            t["id"] = f"algo-{module}-{n:04}"
            splits[t["split"]].append(t)
        for t in traps():
            n += 1
            t["split"] = "traps"
            t["id"] = f"algo-{module}-{n:04}"
            splits["traps"].append(t)
    for name, tasks in splits.items():
        tasks.sort(key=lambda t: t["id"])
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for t in tasks:
                row = {"id": t["id"], "suite": "algo", "split": t["split"], "class": CLASS[t["module"]], "lang": t["lang"], "input": t["input"],
                       "context": None, "expected": t["expected"], "check": t["check"], "trap": t["trap"], "tags": t["tags"]}
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        by = {}
        for t in tasks:
            by[t["module"]] = by.get(t["module"], 0) + 1
        print(f"{name}: {len(tasks)} {by}", file=sys.stderr)


if __name__ == "__main__":
    main()
