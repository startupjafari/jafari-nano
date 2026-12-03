"""Jafari Mix v1: programmatically generated classes added in Phase 10.

Every expected answer is computed here by an independent method (Fraction/Decimal
arithmetic, datetime, executing our own Python snippets, labels fixed by the template
that produced the text), never by Jafari Nano. Standard library only.

Classes: similarity, multi_step, code (output prediction), classify (templated part).
"""
from __future__ import annotations

import contextlib
import datetime as dt
import io
import json
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction


def _fmt(x) -> str:
    f = Fraction(x)
    if f.denominator == 1:
        return str(f.numerator)
    s = format(Decimal(f.numerator) / Decimal(f.denominator), "f")
    return s.rstrip("0").rstrip(".") if "." in s else s


def _round2(x: Fraction) -> Fraction:
    d = (Decimal(x.numerator) / Decimal(x.denominator)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return Fraction(d)


def _ru_plural(n: int, one: str, few: str, many: str) -> str:
    n = abs(int(n))
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def _task(cls, lang, inp, expected, check, *, context=None, tags=()):
    return {"class": cls, "lang": lang, "input": inp, "context": context, "expected": str(expected),
            "check": check, "trap": False, "tags": list(tags)}


def _lang(j: int) -> str:
    return "ru" if j % 2 == 0 else "en"


NUM = {"type": "numeric", "tolerance": 0}
YES_NO = {"ru": ["да", "нет"], "en": ["yes", "no"]}

# ---------------------------------------------------------------- similarity
#
# A frame is a fact with slots; each frame has several surface forms that state exactly
# the same fact (paraphrases) and perturbations that change one detail (number, entity,
# negation, role, time). Labels follow from how the pair was built.

MALE_RU = ["Олег", "Тимур", "Иван", "Арман", "Руслан", "Дмитрий"]
DAT_RU = {"Олег": "Олегу", "Тимур": "Тимуру", "Иван": "Ивану", "Арман": "Арману", "Руслан": "Руслану",
          "Дмитрий": "Дмитрию"}
GEN_RU = {"Олег": "Олега", "Тимур": "Тимура", "Иван": "Ивана", "Арман": "Армана", "Руслан": "Руслана",
          "Дмитрий": "Дмитрия"}
MALE_EN = ["Oliver", "Tom", "Jack", "Henry", "Leo", "Daniel"]
FEMALE_EN = ["Anna", "Emma", "Kate", "Grace", "Lucy", "Mia"]
CITY_RU = ["Алматы", "Тбилиси", "Баку", "Сочи", "Осло", "Хельсинки", "Торонто", "Токио"]
CITY_EN = ["Almaty", "Tbilisi", "Baku", "Oslo", "Helsinki", "Toronto", "Tokyo", "Lisbon"]
DAYS_RU = [("понедельник", "в понедельник"), ("вторник", "во вторник"), ("среду", "в среду"),
           ("четверг", "в четверг"), ("пятницу", "в пятницу")]
DAYS_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]


def _sim_ru(rng):
    """Returns (form_a, form_b_same, form_b_diff, perturbation)."""
    k = rng.randrange(10)
    a, b = rng.sample(MALE_RU, 2)
    c1, c2 = rng.sample(CITY_RU, 2)
    n = rng.randint(4, 40)
    m = n + rng.choice([1, 2, 5, 10])
    d1, d2 = rng.sample(DAYS_RU, 2)
    if k == 0:
        f = lambda who, x: [f"{who} купил {x} {_ru_plural(x, 'книгу', 'книги', 'книг')} в магазине.",
                            f"В магазине {who} приобрёл {x} {_ru_plural(x, 'книгу', 'книги', 'книг')}."]
        s = f(a, n)
        return s[0], s[1], rng.choice([(f(a, m)[1], "number"), (f(b, n)[1], "entity")])
    if k == 1:
        f = lambda day: [f"Совещание перенесли на {day[0]}.", f"Совещание теперь состоится {day[1]}."]
        return f(d1)[0], f(d1)[1], (f(d2)[1], "time")
    if k == 2:
        same = [f"{a} переехал в {c1} в прошлом году.", f"В прошлом году {a} перебрался в {c1}."]
        diff = rng.choice([(f"В прошлом году {a} перебрался в {c2}.", "entity"),
                           (f"В прошлом году {a} не стал переезжать в {c1}.", "negation")])
        return same[0], same[1], diff
    if k == 3:
        same = [f"{a} одолжил {DAT_RU[b]} {n} тысяч рублей.", f"{b} занял у {GEN_RU[a]} {n} тысяч рублей."]
        diff = rng.choice([(f"{a} занял у {GEN_RU[b]} {n} тысяч рублей.", "role"),
                           (f"{b} занял у {GEN_RU[a]} {m} тысяч рублей.", "number")])
        return same[0], same[1], diff
    if k == 4:
        same = [f"Поезд в {c1} отправляется в {n % 12 + 8}:00.", f"В {n % 12 + 8}:00 отходит поезд в {c1}."]
        diff = rng.choice([(f"В {n % 12 + 9}:00 отходит поезд в {c1}.", "number"),
                           (f"В {n % 12 + 8}:00 отходит поезд в {c2}.", "entity")])
        return same[0], same[1], diff
    if k == 5:
        same = ["Магазин открыт по выходным.", "По субботам и воскресеньям магазин работает."]
        diff = ("По субботам и воскресеньям магазин не работает.", "negation")
        return same[0], same[1], diff
    if k == 6:
        same = [f"Температура воздуха поднялась до {n} градусов.", f"Воздух прогрелся до {n} градусов."]
        diff = rng.choice([(f"Воздух прогрелся до {m} градусов.", "number"),
                           (f"Температура воздуха опустилась до {n} градусов.", "antonym")])
        return same[0], same[1], diff
    if k == 7:
        same = [f"{a} старше, чем {b}.", f"{b} младше, чем {a}."]
        diff = (f"{a} младше, чем {b}.", "role")
        return same[0], same[1], diff
    if k == 8:
        same = [f"Цена билета выросла на {n} процентов.", f"Билет подорожал на {n} процентов."]
        diff = rng.choice([(f"Билет подешевел на {n} процентов.", "antonym"),
                           (f"Билет подорожал на {m} процентов.", "number")])
        return same[0], same[1], diff
    same = [f"Рейс в {c1} отменили из-за тумана.", f"Из-за тумана полёт в {c1} не состоится."]
    diff = rng.choice([(f"Из-за тумана полёт в {c2} не состоится.", "entity"),
                       (f"Несмотря на туман, полёт в {c1} состоится.", "negation")])
    return same[0], same[1], diff


def _sim_en(rng):
    k = rng.randrange(10)
    a, b = rng.sample(MALE_EN, 2)
    w = rng.choice(FEMALE_EN)
    c1, c2 = rng.sample(CITY_EN, 2)
    n = rng.randint(4, 40)
    m = n + rng.choice([1, 2, 5, 10])
    d1, d2 = rng.sample(DAYS_EN, 2)
    if k == 0:
        f = lambda who, x: [f"{who} bought {x} books at the store.", f"At the store, {who} purchased {x} books."]
        s = f(a, n)
        return s[0], s[1], rng.choice([(f(a, m)[1], "number"), (f(b, n)[1], "entity")])
    if k == 1:
        f = lambda day: [f"The meeting was moved to {day}.", f"The meeting will now take place on {day}."]
        return f(d1)[0], f(d1)[1], (f(d2)[1], "time")
    if k == 2:
        same = [f"{w} moved to {c1} last year.", f"Last year {w} relocated to {c1}."]
        diff = rng.choice([(f"Last year {w} relocated to {c2}.", "entity"),
                           (f"Last year {w} decided not to move to {c1}.", "negation")])
        return same[0], same[1], diff
    if k == 3:
        same = [f"{a} lent {b} {n} thousand dollars.", f"{b} borrowed {n} thousand dollars from {a}."]
        diff = rng.choice([(f"{a} borrowed {n} thousand dollars from {b}.", "role"),
                           (f"{b} borrowed {m} thousand dollars from {a}.", "number")])
        return same[0], same[1], diff
    if k == 4:
        h = n % 12 + 1
        same = [f"The train to {c1} leaves at {h} pm.", f"At {h} pm the train departs for {c1}."]
        diff = rng.choice([(f"At {h % 12 + 1} pm the train departs for {c1}.", "number"),
                           (f"At {h} pm the train departs for {c2}.", "entity")])
        return same[0], same[1], diff
    if k == 5:
        same = ["The shop is open at weekends.", "The shop opens on Saturdays and Sundays."]
        diff = ("The shop is closed on Saturdays and Sundays.", "negation")
        return same[0], same[1], diff
    if k == 6:
        same = [f"The temperature rose to {n} degrees.", f"The air warmed up to {n} degrees."]
        diff = rng.choice([(f"The air warmed up to {m} degrees.", "number"),
                           (f"The temperature dropped to {n} degrees.", "antonym")])
        return same[0], same[1], diff
    if k == 7:
        same = [f"{a} is older than {b}.", f"{b} is younger than {a}."]
        diff = (f"{a} is younger than {b}.", "role")
        return same[0], same[1], diff
    if k == 8:
        same = [f"Ticket prices went up by {n} percent.", f"Tickets became {n} percent more expensive."]
        diff = rng.choice([(f"Tickets became {n} percent cheaper.", "antonym"),
                           (f"Tickets became {m} percent more expensive.", "number")])
        return same[0], same[1], diff
    same = [f"The flight to {c1} was cancelled because of fog.", f"Because of the fog, the flight to {c1} will not go."]
    diff = rng.choice([(f"Because of the fog, the flight to {c2} will not go.", "entity"),
                       (f"Despite the fog, the flight to {c1} will go ahead.", "negation")])
    return same[0], same[1], diff


def gen_similarity(rng, n):
    """Paraphrase detection (yes/no) and closest-meaning choice (1/2/3)."""
    out = []
    for j in range(n):
        lang = _lang(j)
        gen = _sim_ru if lang == "ru" else _sim_en
        state = rng.getstate()
        a, same, (diff, pert) = gen(rng)
        rng.setstate(state)
        frame = rng.randrange(10)  # the frame index drawn first inside gen()
        rng.setstate(state)
        a, same, (diff, pert) = gen(rng)
        if j % 3 != 2:
            paraphrase = rng.random() < 0.5
            other = same if paraphrase else diff
            first, second = (a, other) if rng.random() < 0.5 else (other, a)
            yn = YES_NO[lang]
            if lang == "ru":
                q = (f"Означают ли эти два предложения одно и то же? Ответь «да» или «нет».\n"
                     f"1) {first}\n2) {second}")
            else:
                q = (f"Do these two sentences mean the same thing? Answer yes or no.\n"
                     f"1) {first}\n2) {second}")
            exp = yn[0] if paraphrase else yn[1]
            out.append(_task("similarity", lang, q, exp, {"type": "choice", "options": yn},
                             tags=["paraphrase" if paraphrase else f"non_paraphrase:{pert}"]))
        else:
            # Closest meaning among the paraphrase, the perturbed sentence and an unrelated one.
            # An unrelated statement from a different frame (same frame could restate it).
            while True:
                st = rng.getstate()
                other_frame = rng.randrange(10)
                rng.setstate(st)
                _, unrelated, _ = gen(rng)
                if other_frame != frame:
                    break
            opts = [same, diff, unrelated]
            rng.shuffle(opts)
            correct = str(opts.index(same) + 1)
            lines = "\n".join(f"{i + 1}) {o}" for i, o in enumerate(opts))
            if lang == "ru":
                q = (f"Какое из предложений ближе всего по смыслу к предложению «{a}»? Ответь только номером "
                     f"варианта.\n{lines}")
            else:
                q = (f"Which sentence is closest in meaning to \"{a}\"? Answer with the option number only.\n{lines}")
            out.append(_task("similarity", lang, q, correct, {"type": "choice", "options": ["1", "2", "3"]},
                             tags=["closest", f"distractor:{pert}"]))
    return out


# ---------------------------------------------------------------- multi_step

PRODUCTS = {"ru": ["чайник", "лампа", "кружка", "блокнот", "рюкзак", "зонт", "наушники", "кабель"],
            "en": ["kettle", "lamp", "mug", "notebook", "backpack", "umbrella", "headphones", "cable"]}
WORDS = {"ru": ["кошка", "дорога", "солнце", "яблоко", "машина", "окно", "берег", "песня", "город", "книга",
                "лампа", "река", "гора", "звезда", "облако", "мост", "парк", "школа"],
         "en": ["river", "garden", "window", "planet", "silver", "orange", "bridge", "candle", "forest",
                "rocket", "pencil", "market", "island", "button", "ladder", "harbor", "violet", "summer"]}


def gen_multi_step(rng, n):
    out = []
    kinds = ["price_chain", "travel_time", "json_pipeline", "rent_days", "laps_km", "word_filter", "grades",
             "group_share", "inventory", "salary_tax"]
    for j in range(n):
        lang, kind = _lang(j), kinds[(j // 2) % len(kinds)]
        ru = lang == "ru"
        num_only = "Ответь только числом." if ru else "Answer with a number only."
        chk = NUM
        if kind == "price_chain":
            p = rng.randint(20, 400) * 10
            up, down = rng.choice([10, 15, 20, 25, 30]), rng.choice([5, 10, 15, 20])
            val = _round2(Fraction(p) * (100 + up) / 100 * (100 - down) / 100)
            chk = {"type": "numeric", "tolerance": 0.01}
            q = (f"Товар стоил {p} руб. Сначала цену повысили на {up} %, затем новую цену снизили на {down} %. "
                 f"Сколько стоит товар теперь? Округли до сотых. {num_only}" if ru else
                 f"An item cost {p} dollars. First the price was raised by {up}%, then the new price was cut by "
                 f"{down}%. What does the item cost now? Round to two decimal places. {num_only}")
        elif kind == "travel_time":
            v = rng.choice([40, 50, 60, 75, 80, 90, 100, 120])
            minutes = rng.choice([30, 45, 60, 75, 90, 105, 120, 150, 180, 210, 240])
            d = Fraction(v * minutes, 60)
            if d.denominator != 1:
                minutes, d = 60, Fraction(v)
            h0, m0 = rng.randint(5, 18), rng.choice([0, 5, 10, 15, 20, 30, 40, 45, 50])
            t = h0 * 60 + m0 + minutes
            val = f"{(t // 60) % 24:02d}:{t % 60:02d}"
            chk = {"type": "exact"}
            q = (f"Автобус выехал в {h0:02d}:{m0:02d} и проехал {d} км со средней скоростью {v} км/ч без остановок. "
                 f"Во сколько он прибыл? Ответь в формате ЧЧ:ММ." if ru else
                 f"A bus left at {h0:02d}:{m0:02d} and drove {d} km at an average speed of {v} km/h without stops. "
                 f"At what time did it arrive? Answer in the format HH:MM.")
        elif kind == "json_pipeline":
            items = [{"name": nm, "price": pr} for nm, pr in zip(rng.sample(PRODUCTS[lang], 5),
                                                                 rng.sample(range(5, 300), 5))]
            thr = sorted(i["price"] for i in items)[rng.randint(1, 3)]
            k = rng.randint(2, 5)
            val = sum(i["price"] for i in items if i["price"] > thr) * k
            js = json.dumps(items, ensure_ascii=False)
            q = (f"Дан JSON: {js}. Отбери товары с ценой больше {thr}, сложи их цены и умножь сумму на {k}. "
                 f"{num_only}" if ru else
                 f"Given the JSON {js}, keep the items with a price above {thr}, add up their prices and multiply "
                 f"the sum by {k}. {num_only}")
        elif kind == "rent_days":
            d1 = dt.date(2026, 1, 1) + dt.timedelta(days=rng.randint(0, 700))
            d2 = d1 + dt.timedelta(days=rng.randint(2, 40))
            rate = rng.randint(8, 90) * 50
            val = ((d2 - d1).days + 1) * rate
            q = (f"Аренда машины стоит {rate} руб. в сутки. Машину взяли с {d1.isoformat()} по {d2.isoformat()} "
                 f"включительно (оплачивается каждый календарный день). Сколько стоит аренда? {num_only}" if ru else
                 f"A car rental costs {rate} dollars per day. The car was rented from {d1.isoformat()} to "
                 f"{d2.isoformat()} inclusive (every calendar day is paid). What is the total cost? {num_only}")
        elif kind == "laps_km":
            lap = rng.choice([200, 250, 400, 500, 800])
            laps = rng.randint(3, 30)
            extra = Fraction(rng.randint(1, 9), 2)
            val = Fraction(lap * laps, 1000) + extra
            q = (f"Спортсмен пробежал {laps} {_ru_plural(laps, 'круг', 'круга', 'кругов')} по {lap} м, а потом ещё "
                 f"{_fmt(extra).replace('.', ',')} км по шоссе. Сколько всего километров он пробежал? {num_only}"
                 if ru else
                 f"An athlete ran {laps} laps of {lap} m and then another {_fmt(extra)} km on the road. "
                 f"How many kilometers did he run in total? {num_only}")
        elif kind == "word_filter":
            ws = rng.sample(WORDS[lang], 6)
            L = rng.choice([4, 5])
            kept = [w for w in ws if len(w) > L]
            if not kept:
                L = 3
                kept = [w for w in ws if len(w) > L]
            val = sum(len(w) for w in kept)
            q = (f"Возьми слова: {', '.join(ws)}. Оставь только слова длиннее {L} букв и сложи их длины. "
                 f"{num_only}" if ru else
                 f"Take the words: {', '.join(ws)}. Keep only the words longer than {L} letters and add up their "
                 f"lengths. {num_only}")
        elif kind == "grades":
            k = rng.choice([4, 5, 6])
            while True:
                gs = [rng.randint(2, 5) for _ in range(k)] if ru else [rng.randint(60, 100) for _ in range(k)]
                if sum(gs) % k == 0:
                    break
            val = sum(gs) // k - min(gs)
            q = (f"Оценки ученика: {', '.join(map(str, gs))}. Найди среднюю оценку и вычти из неё самую низкую "
                 f"оценку. {num_only}" if ru else
                 f"A student's scores are {', '.join(map(str, gs))}. Find the average score and subtract the lowest "
                 f"score from it. {num_only}")
        elif kind == "group_share":
            p = rng.choice([20, 25, 40, 50, 60, 75, 80])
            n_ = rng.randint(2, 12) * 20
            girls = n_ * p // 100
            half = girls // 2 if girls % 2 == 0 else None
            if half is None:
                n_ += 20
                girls = n_ * p // 100
            frac = rng.choice([2, 4]) if girls % 4 == 0 else 2
            val = girls // frac
            share_ru = "половина" if frac == 2 else "четверть"
            share_en = "half" if frac == 2 else "a quarter"
            q = (f"В школе {n_} учеников, {p} % из них — девочки. {share_ru.capitalize()} девочек занимается "
                 f"танцами. Сколько девочек занимается танцами? {num_only}" if ru else
                 f"A school has {n_} pupils and {p}% of them are girls. {share_en.capitalize()} of the girls take "
                 f"dance classes. How many girls take dance classes? {num_only}")
        elif kind == "inventory":
            boxes, per = rng.randint(3, 20), rng.choice([6, 8, 10, 12, 24])
            sold = rng.randint(1, boxes * per - 1)
            more = rng.randint(1, 10)
            val = boxes * per - sold + more * per
            q = (f"На складе было {boxes} {_ru_plural(boxes, 'коробка', 'коробки', 'коробок')} по {per} штук. "
                 f"Продали {sold} штук, затем привезли ещё {more} {_ru_plural(more, 'коробку', 'коробки', 'коробок')} "
                 f"по {per} штук. Сколько штук теперь на складе? {num_only}" if ru else
                 f"A warehouse had {boxes} boxes of {per} items each. {sold} items were sold, then {more} more boxes "
                 f"of {per} items arrived. How many items are in the warehouse now? {num_only}")
        else:  # salary_tax
            gross = rng.randint(40, 300) * 1000
            tax = rng.choice([10, 13, 15, 20])
            bonus = rng.choice([5, 10, 20])
            val = Fraction(gross) * (100 + bonus) / 100 * (100 - tax) / 100
            val = _round2(val)
            chk = {"type": "numeric", "tolerance": 0.01}
            q = (f"Оклад сотрудника {gross} руб. К окладу добавили премию {bonus} %, а с получившейся суммы удержали "
                 f"налог {tax} %. Сколько сотрудник получит на руки? Округли до сотых. {num_only}" if ru else
                 f"An employee's base salary is {gross} dollars. A {bonus}% bonus is added to it, and {tax}% tax is "
                 f"withheld from the resulting amount. How much does the employee take home? Round to two decimal "
                 f"places. {num_only}")
        exp = val if isinstance(val, str) else _fmt(val)
        out.append(_task("multi_step", lang, q, exp, chk, tags=[kind]))
    return out


# ---------------------------------------------------------------- code: output prediction

def _run(code: str) -> str:
    """Execute our own generated snippet and capture stdout (trusted code, no input)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(code, "<snippet>", "exec"), {"__name__": "__snippet__"})
    return buf.getvalue().strip()


def gen_code_output(rng, n):
    out = []
    kinds = ["even_sum", "string_ops", "range_loop", "dict_max", "set_len", "divmod", "slice", "factorial",
             "count_char", "collatz", "comprehension", "nested_if"]
    for j in range(n):
        lang, kind = _lang(j), kinds[(j // 2) % len(kinds)]
        chk = NUM
        if kind == "even_sum":
            xs = [rng.randint(1, 50) for _ in range(rng.randint(5, 8))]
            code = f"xs = {xs}\nprint(sum(x for x in xs if x % 2 == 0))"
        elif kind == "string_ops":
            w = rng.choice(WORDS["en"])
            op = rng.choice(["[::-1].upper()", ".capitalize()[::-1]", "[1:4].upper()", ".replace('a', '*')"])
            code = f"s = \"{w}\"\nprint(s{op})"
            chk = {"type": "exact", "case_sensitive": True}
        elif kind == "range_loop":
            a, b, k = rng.randint(1, 5), rng.randint(6, 15), rng.randint(2, 4)
            code = f"total = 0\nfor i in range({a}, {b}):\n    total += i * {k}\nprint(total)"
        elif kind == "dict_max":
            keys = rng.sample(["apple", "pear", "plum", "kiwi", "fig", "lime"], 4)
            vals = rng.sample(range(1, 60), 4)
            d = dict(zip(keys, vals))
            code = f"d = {d}\nbest = max(d, key=d.get)\nprint(best)"
            chk = {"type": "exact", "case_sensitive": True}
        elif kind == "set_len":
            xs = [rng.randint(1, 6) for _ in range(rng.randint(6, 10))]
            code = f"xs = {xs}\nprint(len(set(xs)))"
        elif kind == "divmod":
            a, b = rng.randint(20, 500), rng.randint(3, 12)
            code = f"q, r = divmod({a}, {b})\nprint(q + r)"
        elif kind == "slice":
            xs = rng.sample(range(1, 30), 7)
            i = rng.randint(0, 2)
            code = f"xs = {xs}\nprint(xs[{i}:{i + 3}] + xs[-1:])"
            chk = {"type": "json_equal"}
        elif kind == "factorial":
            k = rng.randint(3, 8)
            code = (f"def f(n):\n    return 1 if n <= 1 else n * f(n - 1)\nprint(f({k}) // f({k - 2}))")
        elif kind == "count_char":
            w = " ".join(rng.sample(WORDS["en"], 3))
            c = rng.choice(sorted(set(w.replace(" ", ""))))
            code = f"text = \"{w}\"\nprint(text.count(\"{c}\"))"
        elif kind == "collatz":
            k = rng.randint(3, 30)
            code = (f"n = {k}\nsteps = 0\nwhile n != 1:\n    n = n // 2 if n % 2 == 0 else 3 * n + 1\n"
                    f"    steps += 1\nprint(steps)")
        elif kind == "comprehension":
            a = rng.randint(2, 6)
            code = f"ys = [x * x for x in range({a + 4}) if x % {rng.choice([2, 3])} == 0]\nprint(ys)"
            chk = {"type": "json_equal"}
        else:  # nested_if
            x, y = rng.randint(-20, 20), rng.randint(-20, 20)
            code = (f"x, y = {x}, {y}\nif x > y:\n    r = x - y\nelif x == y:\n    r = 0\nelse:\n"
                    f"    r = (y - x) * 2\nprint(r)")
        result = _run(code)
        if lang == "ru":
            q = f"Что выведет этот код на Python? Ответь только выводом программы.\n```python\n{code}\n```"
        else:
            q = f"What does this Python code print? Answer with the program output only.\n```python\n{code}\n```"
        out.append(_task("code", lang, q, result, chk, tags=["output", kind]))
    return out


# ---------------------------------------------------------------- classify (templated part)

SENT = {
    "ru": {
        "позитивный": [
            "Курьер приехал раньше срока, всё целое.", "Телефон работает быстро, батареи хватает на два дня.",
            "Номер в отеле чистый и просторный.", "Официант был вежлив и внимателен.",
            "Приложение удобное, разобрался за минуту.", "Качество ткани отличное, после стирки как новая.",
            "Цена приятно удивила, покупкой доволен.", "Поддержка ответила сразу и всё решила.",
        ],
        "негативный": [
            "Курьер опоздал на три часа и нагрубил.", "Телефон зависает и сильно греется.",
            "В номере было грязно и шумно всю ночь.", "Официант перепутал заказ и не извинился.",
            "Приложение постоянно вылетает, пользоваться невозможно.", "После первой стирки ткань полиняла.",
            "Цена завышена, за такие деньги ждал большего.", "Поддержка не отвечает уже неделю.",
        ],
        "нейтральный": [
            "Заказ доставили во вторник после обеда.", "Телефон продаётся в двух цветах.",
            "Отель находится в десяти минутах от вокзала.", "Ресторан работает с полудня до полуночи.",
            "Приложение доступно для двух платформ.", "Куртка сшита из хлопка и полиэстера.",
            "Оплата принимается картой и наличными.", "Номер поддержки указан на сайте.",
        ],
    },
    "en": {
        "positive": [
            "The courier arrived early and everything was intact.", "The phone is fast and the battery lasts two days.",
            "The hotel room was clean and spacious.", "The waiter was polite and attentive.",
            "The app is easy to use, I figured it out in a minute.", "The fabric is excellent and still looks new.",
            "The price was a pleasant surprise, very happy with it.", "Support answered at once and fixed everything.",
        ],
        "negative": [
            "The courier was three hours late and rude.", "The phone freezes and gets very hot.",
            "The room was dirty and noisy all night.", "The waiter mixed up the order and never apologized.",
            "The app keeps crashing, it is unusable.", "The fabric faded after the first wash.",
            "Overpriced, I expected much more for the money.", "Support has not replied for a week.",
        ],
        "neutral": [
            "The order was delivered on Tuesday afternoon.", "The phone comes in two colors.",
            "The hotel is ten minutes from the station.", "The restaurant is open from noon to midnight.",
            "The app is available for two platforms.", "The jacket is made of cotton and polyester.",
            "Payment is accepted by card and in cash.", "The support number is listed on the website.",
        ],
    },
}

INTENT_OPTS = ["weather", "alarm", "music", "timer", "navigation", "call"]
TIMES = ["6:00", "6:45", "7:15", "7:30", "8:00", "9:20"]
CITIES_RU2 = ["Алматы", "Тбилиси", "Баку", "Сочи", "Осло", "Хельсинки"]
CITIES_EN2 = ["Boston", "Denver", "Austin", "Seattle", "Dublin", "Oslo"]
INTENT_TPL = {
    "ru": {
        "alarm": ["Поставь будильник на {t}.", "Разбуди меня в {t}.", "Установи будильник на {t} в будни.",
                  "Мне нужно проснуться в {t}, заведи будильник."],
        "weather": ["Какая погода будет в {c} завтра?", "Нужен ли зонт в {c} сегодня?",
                    "Сколько градусов сейчас в {c}?", "Будет ли снег в {c} на выходных?"],
        "music": ["Включи {g0}.", "Поставь плейлист с {g1}.", "Хочу послушать {g0}.", "Сыграй что-нибудь из {g2}."],
        "timer": ["Засеки {m} {mins}.", "Поставь таймер на {m} {mins}.", "Через {m} {mins} напомни выключить плиту.",
                  "Запусти обратный отсчёт на {m} {mins}."],
        "navigation": ["Как доехать до {p}?", "Проложи маршрут до {p}.", "Сколько ехать до {p} на машине?",
                       "Покажи дорогу до {p}."],
        "call": ["Позвони {n}.", "Набери {n}, пожалуйста.", "Сделай видеозвонок {n}.",
                 "Позвони, пожалуйста, {n} на мобильный."],
    },
    "en": {
        "alarm": ["Set an alarm for {t}.", "Wake me up at {t}.", "Set a weekday alarm for {t}.",
                  "I need to get up at {t}, set an alarm."],
        "weather": ["What's the weather in {c} tomorrow?", "Do I need an umbrella in {c} today?",
                    "How warm is it in {c} right now?", "Will it snow in {c} this weekend?"],
        "music": ["Play some {g}.", "Put on my {g} playlist.", "I want to listen to {g}.", "Queue up some {g}."],
        "timer": ["Count down {m} minutes.", "Set a timer for {m} minutes.",
                  "In {m} minutes remind me to turn off the stove.", "Start a {m}-minute countdown."],
        "navigation": ["How do I get to {p}?", "Plan a route to {p}.", "How long is the drive to {p}?",
                       "Show me the way to {p}."],
        "call": ["Call {n}.", "Dial {n}.", "Connect me with {n}.", "Start a video call with {n}."],
    },
}
SLOTS = {
    "ru": {"g": [("джаз", "джазом", "джаза"), ("рок", "роком", "рока"), ("классику", "классикой", "классики"),
                 ("поп-музыку", "поп-музыкой", "поп-музыки")],
           "p": ["вокзала", "аэропорта", "центра города",
                                                                 "ближайшей заправки", "офиса"],
           "n": ["маме", "брату", "Олегу", "Анне", "коллеге"]},
    "en": {"g": ["jazz", "rock", "classical music", "lo-fi"], "p": ["the station", "the airport", "downtown",
                                                                     "the nearest gas station", "the office"],
           "n": ["Mom", "my brother", "Oliver", "Anna", "a colleague"]},
}
TOPIC_OPTS = {"ru": ["спорт", "политика", "экономика", "наука", "медицина", "культура"],
              "en": ["sports", "politics", "economy", "science", "health", "culture"]}
TOPIC_TPL = {
    "ru": {
        "спорт": ["Команда из {c} выиграла матч со счётом {a}:{b}.", "Бегун установил рекорд на дистанции {d} метров.",
                  "Хоккеисты вышли в финал турнира после победы в овертайме."],
        "политика": ["Депутаты приняли поправки к закону о выборах.", "Министр иностранных дел встретился с послом.",
                     "Президент подписал указ о новом составе правительства."],
        "экономика": ["Инфляция за месяц составила {p} процента.", "Курс национальной валюты укрепился к доллару.",
                      "Компания сообщила о росте выручки на {p} процента."],
        "наука": ["Учёные расшифровали геном редкого растения.", "Телескоп сфотографировал далёкую галактику.",
                  "Физики получили новый сверхпроводящий материал."],
        "медицина": ["В клинике начали делать операции новым методом.", "Врачи советуют пить больше воды в жару.",
                     "В поликлиниках началась бесплатная вакцинация от гриппа."],
        "культура": ["В {c} открылась выставка современного искусства.", "Режиссёр представил новый фильм на фестивале.",
                     "Оркестр сыграл концерт в обновлённом зале филармонии."],
    },
    "en": {
        "sports": ["The team from {c} won the match {a}-{b}.", "A runner set a record over {d} metres.",
                   "The hockey team reached the final after an overtime win."],
        "politics": ["Lawmakers approved amendments to the election law.", "The foreign minister met the ambassador.",
                     "The president signed a decree on the new cabinet."],
        "economy": ["Monthly inflation came in at {p} percent.", "The national currency strengthened against the dollar.",
                    "The company reported revenue growth of {p} percent."],
        "science": ["Scientists decoded the genome of a rare plant.", "A telescope photographed a distant galaxy.",
                    "Physicists created a new superconducting material."],
        "health": ["The clinic started operating with a new method.", "Doctors advise drinking more water in hot weather.",
                   "Clinics started free flu vaccinations for seniors."],
        "culture": ["A contemporary art exhibition opened in {c}.", "The director premiered a new film at the festival.",
                    "The orchestra gave a concert in the renovated concert hall."],
    },
}


def gen_classify_more(rng, n):
    out = []
    for j in range(n):
        lang = _lang(j)
        kind = ["sentiment", "intent", "topic"][(j // 2) % 3]
        ru = lang == "ru"
        if kind == "sentiment":
            labels = list(SENT[lang])
            label = rng.choice(labels)
            text = " ".join(rng.sample(SENT[lang][label], 2))
            if ru:
                q = f"Какой это отзыв: позитивный, негативный или нейтральный? Ответь одним словом. Отзыв: «{text}»"
            else:
                q = f"Is this review positive, negative or neutral? Answer with one word. Review: \"{text}\""
            out.append(_task("classify", lang, q, label, {"type": "choice", "options": labels}, tags=["sentiment"]))
        elif kind == "intent":
            label = rng.choice(INTENT_OPTS)
            tpl = rng.choice(INTENT_TPL[lang][label])
            g = rng.choice(SLOTS[lang]["g"])
            g0, g1, g2 = g if isinstance(g, tuple) else (g, g, g)
            m = rng.choice([3, 5, 7, 10, 12, 20, 25, 40])
            text = tpl.format(t=rng.choice(TIMES), c=rng.choice(CITIES_RU2 if ru else CITIES_EN2), g=g0, g0=g0,
                              g1=g1, g2=g2, m=m, mins=_ru_plural(m, "минуту", "минуты", "минут"),
                              p=rng.choice(SLOTS[lang]["p"]), n=rng.choice(SLOTS[lang]["n"]))
            opts_s = ", ".join(INTENT_OPTS)
            q = (f"Определи намерение пользователя. Варианты: {opts_s}. Ответь только одним вариантом. Запрос: «{text}»"
                 if ru else
                 f"Pick the user's intent. Options: {opts_s}. Answer with the option only. Request: \"{text}\"")
            out.append(_task("classify", lang, q, label, {"type": "choice", "options": INTENT_OPTS}, tags=["intent"]))
        else:
            opts = TOPIC_OPTS[lang]
            label = rng.choice(opts)
            tpl = rng.choice(TOPIC_TPL[lang][label])
            a, b = rng.sample(range(0, 6), 2)
            text = tpl.format(c=rng.choice(CITIES_RU2 if ru else CITIES_EN2), a=max(a, b), b=min(a, b),
                              d=rng.choice([800, 1500, 5000, 10000]), p=rng.choice(["1,2", "2,5", "3,4", "0,8"]) if ru
                              else rng.choice(["1.2", "2.5", "3.4", "0.8"]))
            q = (f"К какой теме относится новость? Варианты: {', '.join(opts)}. Ответь одним словом из списка. "
                 f"Новость: «{text}»" if ru else
                 f"Which topic does this news belong to? Options: {', '.join(opts)}. Answer with one word from the "
                 f"list. News: \"{text}\"")
            out.append(_task("classify", lang, q, label, {"type": "choice", "options": opts}, tags=["topic"]))
    return out
