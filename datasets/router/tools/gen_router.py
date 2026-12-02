#!/usr/bin/env python3
"""Generate the Router dataset (datasets/router/{train,dev,test}.jsonl).

Stdlib only, deterministic (seed 20261202). Format: the shared task contract
(datasets/README.md) with `class` as the label and `expected = null`; extra fields:
`route` (expected route with full confidence, no specialists, knowledge engine wired)
and tags:
  - `tpl:<class>/<lang>/<i>`     template id;
  - `tpl:heldout`                the template never appears in train (generalization);
  - `hard_negative`              looks algorithmic (numbers, dates, units, JSON, emails),
                                 but is not an algorithmic task (R-04);
  - `gen:<kind>`                 generator family.

Leakage rules: an input string (normalized) appears in exactly one split; held-out
templates (~25 % per class and language) are used only for dev/test. Inputs from
datasets/quality and datasets/algo are NOT copied here; the eval reads them as external
slices.

    python3 datasets/router/tools/gen_router.py [--out datasets/router]
"""

import argparse
import json
import random
import re
import unicodedata
from pathlib import Path

SEED = 20261202
TRAIN_PER_CLASS = 340
DEV_PER_CLASS = 60
TEST_PER_CLASS = 60
HARD_TRAIN = 520
HARD_DEV = 90
HARD_TEST = 160

ALGO = {"arith", "date_time", "unit_convert", "json_ops", "text_transform", "regex_extract"}


def route_of(cls):
    if cls in ALGO:
        return "algorithmic"
    if cls in ("classify", "extract_structured", "similarity"):
        return "neural"  # no specialist executors yet
    if cls == "search":
        return "retrieval"
    if cls in ("doc_qa", "math_word"):
        return "hybrid"
    return "neural"


# ---------------------------------------------------------------------------------------
# Vocabulary

NAMES = {
    "ru": ["Анна", "Иван", "Мария", "Дмитрий", "Айгерим", "Олег", "Елена", "Сергей", "Дина", "Тимур", "Ольга", "Пётр", "Алия", "Кирилл", "Наталья", "Арман"],
    "en": ["Alice", "Bob", "Carol", "David", "Emma", "Frank", "Grace", "Henry", "Irene", "Jack", "Kate", "Liam", "Mia", "Noah", "Olivia", "Paul"],
}
SURNAMES = {
    "ru": ["Иванов", "Смирнова", "Ким", "Петров", "Сейткали", "Орлова", "Ахметов", "Волкова"],
    "en": ["Smith", "Johnson", "Brown", "Clark", "Lee", "Walker", "Young", "King"],
}
CITIES = {
    "ru": ["Москва", "Алматы", "Казань", "Астана", "Новосибирск", "Бишкек", "Ереван", "Минск", "Тбилиси", "Самара"],
    "en": ["London", "Berlin", "Toronto", "Dublin", "Oslo", "Madrid", "Austin", "Sydney", "Prague", "Lisbon"],
}
PRODUCTS = {
    "ru": ["чайник", "ноутбук", "зонт", "наушники", "рюкзак", "кофемашина", "лампа", "кабель", "монитор", "кружка"],
    "en": ["kettle", "laptop", "umbrella", "headphones", "backpack", "coffee maker", "lamp", "cable", "monitor", "mug"],
}
COMPANIES = ["Nordic Pixel", "Altyn Bank", "Green Leaf", "Vega Systems", "Saryarka Steel", "Blue Fjord", "Maple Robotics", "Qazaq Agro"]
WORDS = {
    "ru": ["кошка", "город", "дорога", "солнце", "мост", "река", "окно", "книга", "яблоко", "звезда", "лес", "море", "ветер", "дом", "поле"],
    "en": ["planet", "river", "market", "harbor", "bridge", "window", "garden", "forest", "candle", "mirror", "ocean", "valley", "pencil", "rocket"],
}
TOPICS = {
    "ru": ["отпуск", "больничный", "удалённая работа", "резервное копирование", "командировки", "пароли", "увольнение", "премии", "обучение сотрудников", "офисный пропуск"],
    "en": ["vacation policy", "sick leave", "remote work", "backups", "business travel", "passwords", "onboarding", "expense reports", "security training", "office access"],
}
DOC_NAMES = {
    "ru": ["регламент", "инструкция", "договор", "положение о персонале", "политика безопасности", "справочник сотрудника", "протокол совещания", "техзадание"],
    "en": ["handbook", "policy", "contract", "employee guide", "security policy", "meeting minutes", "spec", "runbook"],
}
FACT_Q = {
    "ru": [
        "Какая столица Франции?", "Кто написал «Евгения Онегина»?", "Почему небо голубое?", "Что такое фотосинтез?",
        "Как дела?", "Привет! Как тебя зовут?", "Что посмотреть вечером?", "Посоветуй книгу на выходные.",
        "Какой самый большой океан?", "Что такое чёрная дыра?", "Как приготовить омлет?", "Зачем нужен сон?",
        "Кто такой Чингисхан?", "Что означает слово «эмпатия»?", "Как перестать прокрастинировать?",
        "Какое животное самое быстрое?", "Что лучше: чай или кофе?", "Чем полезна прогулка?", "Как выучить английский быстрее?",
        "Расскажи анекдот.", "Что такое инфляция простыми словами?", "Как работает интернет?", "Почему листья желтеют осенью?",
        "Кто изобрёл телефон?", "Что такое демократия?", "Какой язык программирования выучить первым?",
    ],
    "en": [
        "What is the capital of Japan?", "Who wrote Hamlet?", "Why is the sky blue?", "What is photosynthesis?",
        "How are you?", "Hi! What's your name?", "What should I watch tonight?", "Recommend a book for the weekend.",
        "What is the largest ocean?", "What is a black hole?", "How do I make an omelette?", "Why do we need sleep?",
        "Who was Genghis Khan?", "What does the word empathy mean?", "How can I stop procrastinating?",
        "What is the fastest animal?", "Is tea better than coffee?", "Why are walks healthy?", "How can I learn Spanish faster?",
        "Tell me a joke.", "What is inflation in simple terms?", "How does the internet work?", "Why do leaves turn yellow in autumn?",
        "Who invented the telephone?", "What is democracy?", "Which programming language should I learn first?",
    ],
}
SENTENCES = {
    "ru": [
        "Сегодня идёт сильный дождь.", "Мы опоздали на поезд.", "Этот суп очень вкусный.", "Завтра у меня важная встреча.",
        "Кошка спит на подоконнике.", "Я люблю читать по вечерам.", "Магазин закрывается в девять.", "Он купил новый велосипед.",
        "Дети играют во дворе.", "Наш проект почти готов.", "Пожалуйста, закройте дверь.", "Я не понимаю этот вопрос.",
        "В горах выпал первый снег.", "Она работает врачом в больнице.", "Где находится ближайшая аптека?", "Мне нужен отпуск.",
    ],
    "en": [
        "It is raining heavily today.", "We missed the train.", "This soup is very tasty.", "I have an important meeting tomorrow.",
        "The cat is sleeping on the windowsill.", "I love reading in the evening.", "The shop closes at nine.", "He bought a new bike.",
        "The children are playing outside.", "Our project is almost ready.", "Please close the door.", "I do not understand this question.",
        "The first snow fell in the mountains.", "She works as a doctor at the hospital.", "Where is the nearest pharmacy?", "I need a vacation.",
    ],
}
REVIEWS = {
    "ru": [
        "Доставка опоздала на неделю, а товар пришёл сломанным.", "Отличный сервис, всё привезли вовремя!", "Курьер оставил посылку у двери.",
        "Ужасное качество, деньги на ветер.", "Очень доволен покупкой, рекомендую.", "Заказ пришёл в среду, упаковка обычная.",
        "Персонал грубый, больше не приду.", "Лучший кофе в городе!", "Фильм длится два часа.", "Скучно и предсказуемо.",
    ],
    "en": [
        "The delivery was a week late and the item arrived broken.", "Great service, everything arrived on time!", "The courier left the parcel at the door.",
        "Terrible quality, a waste of money.", "Very happy with the purchase, I recommend it.", "The order arrived on Wednesday, regular packaging.",
        "The staff were rude, never coming back.", "Best coffee in town!", "The movie is two hours long.", "Boring and predictable.",
    ],
}


def pick(rng, xs):
    return xs[rng.randrange(len(xs))]


def num(rng, lo=2, hi=999):
    return str(rng.randint(lo, hi))


def dec(rng, lang):
    v = f"{rng.randint(1, 500)}.{rng.randint(1, 99)}"
    return v.replace(".", ",") if lang == "ru" else v


def iso_date(rng):
    return f"{rng.randint(2001, 2035)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"


RU_MONTHS = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября", "ноября", "декабря"]
EN_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


def date(rng, lang):
    k = rng.randrange(3)
    y, m, d = rng.randint(2001, 2035), rng.randint(1, 12), rng.randint(1, 28)
    if k == 0:
        return f"{y}-{m:02d}-{d:02d}"
    if lang == "ru":
        return f"{d} {RU_MONTHS[m - 1]} {y}" if k == 1 else f"{d:02d}.{m:02d}.{y}"
    return f"{EN_MONTHS[m - 1]} {d}, {y}" if k == 1 else f"{d} {EN_MONTHS[m - 1]} {y}"


def time_(rng):
    return f"{rng.randint(0, 23):02d}:{rng.choice([0, 5, 10, 15, 20, 30, 40, 45, 50]):02d}"


def expr(rng):
    a, b, c = rng.randint(2, 999), rng.randint(2, 99), rng.randint(2, 50)
    return pick(rng, [
        f"{a} * {b}", f"{a} + {b} - {c}", f"({a} + {b}) * {c}", f"{a} / {b}", f"{b}^{rng.randint(2, 4)}",
        f"{a} × {b}", f"{a} - {b} * {c}", f"{a}*{b}+{c}", f"{a} : {b}", f"({a} - {c}) / {b}", f"{a}+{b}+{c}",
    ])


UNITS = {
    "ru": [("км", "мили"), ("мили", "километры"), ("кг", "фунты"), ("фунты", "килограммы"), ("°C", "°F"), ("градусов Цельсия", "Фаренгейт"),
           ("метров", "футы"), ("футов", "метры"), ("дюймов", "сантиметры"), ("сантиметров", "дюймы"), ("литров", "миллилитры"),
           ("часов", "минуты"), ("минут", "секунды"), ("ГБ", "МБ"), ("тонн", "килограммы"), ("гектаров", "квадратные метры"), ("км/ч", "м/с")],
    "en": [("km", "miles"), ("miles", "kilometers"), ("kg", "pounds"), ("pounds", "kilograms"), ("°C", "°F"), ("degrees Celsius", "Fahrenheit"),
           ("meters", "feet"), ("feet", "meters"), ("inches", "centimeters"), ("centimeters", "inches"), ("liters", "milliliters"),
           ("hours", "minutes"), ("minutes", "seconds"), ("GB", "MB"), ("tonnes", "kilograms"), ("hectares", "square meters"), ("km/h", "m/s")],
}


def json_obj(rng, lang):
    names = NAMES[lang]
    k = rng.randrange(4)
    if k == 0:
        return json.dumps({"name": pick(rng, names), "age": rng.randint(18, 80), "city": pick(rng, CITIES[lang])}, ensure_ascii=False)
    if k == 1:
        items = [{"id": i + 1, "price": rng.randint(5, 500)} for i in range(rng.randint(2, 5))]
        return json.dumps({"items": items}, ensure_ascii=False)
    if k == 2:
        return json.dumps({"user": {"id": rng.randint(1, 999), "tags": [pick(rng, WORDS[lang]) for _ in range(3)]}, "active": rng.random() < 0.5}, ensure_ascii=False)
    return json.dumps([rng.randint(1, 99) for _ in range(rng.randint(3, 7))])


def words(rng, lang, k=None):
    k = k or rng.randint(2, 5)
    return " ".join(rng.sample(WORDS[lang], k))


def email(rng):
    return f"{pick(rng, ['kate', 'ivan', 'info', 'sales', 'grace', 'alex', 'support', 'hr'])}{rng.randint(1, 99)}@{pick(rng, ['mail.kz', 'example.com', 'uni.edu', 'shop.org', 'corp.ru'])}"


def phone(rng):
    return pick(rng, [f"+7 {rng.randint(700, 799)} {rng.randint(100, 999)} {rng.randint(10, 99)} {rng.randint(10, 99)}",
                      f"+7 ({rng.randint(700, 799)}) {rng.randint(100, 999)}-{rng.randint(10, 99)}-{rng.randint(10, 99)}",
                      f"8-{rng.randint(900, 999)}-{rng.randint(100, 999)}-{rng.randint(10, 99)}-{rng.randint(10, 99)}"])


def url(rng):
    return f"https://{pick(rng, ['example.com', 'docs.site.org', 'shop.kz', 'news.ru'])}/{pick(rng, ['page', 'item', 'a', 'post'])}/{rng.randint(1, 999)}"


def contacts_text(rng, lang):
    if lang == "ru":
        return pick(rng, [
            f"Пишите {pick(rng, NAMES[lang])} на {email(rng)} или звоните {phone(rng)}.",
            f"Бухгалтерия: {email(rng)}, резерв — {email(rng)}. Сайт: {url(rng)}",
            f"Звоните {phone(rng)} или в офис {phone(rng)}.",
            f"Встреча {date(rng, lang)} в {time_(rng)}, подробности на {url(rng)}.",
            f"Заказ на {rng.randint(2, 50)} шт. по {dec(rng, lang)} руб., контакт {email(rng)}.",
        ])
    return pick(rng, [
        f"Contact {pick(rng, NAMES[lang])} at {email(rng)} or call {phone(rng)}.",
        f"Billing is {email(rng)}, backup {email(rng)}. Website: {url(rng)}",
        f"Call {phone(rng)} or the office at {phone(rng)}.",
        f"Meeting on {date(rng, lang)} at {time_(rng)}, details at {url(rng)}.",
        f"Order of {rng.randint(2, 50)} units at {dec(rng, lang)} USD, contact {email(rng)}.",
    ])


def paragraph(rng, lang):
    # Fillers are deliberately unlike datasets/quality (no shared sentences or names), so
    # the jafari-mix slice stays an honest external evaluation.
    c, city, n = pick(rng, COMPANIES), pick(rng, CITIES[lang]), rng.randint(20, 900)
    who = f"{pick(rng, NAMES[lang])} {pick(rng, SURNAMES[lang])}"
    if lang == "ru":
        stories = [
            [f"В городе {city} после ремонта открылась центральная библиотека.", f"Фонд пополнился на {n} новых книг.",
             "Читальный зал теперь работает до полуночи.", f"Директор библиотеки {who} пригласил жителей на экскурсию.",
             f"Открытие состоялось {date(rng, lang)}.", "Вход для школьников бесплатный."],
            [f"В субботу в городе {city} прошёл благотворительный марафон.", f"На старт вышли {n} бегунов.",
             f"Победителем стал {who}.", "Собранные деньги передадут детской больнице.", "Погода благоприятствовала забегу.",
             f"Следующий марафон назначен на {date(rng, lang)}."],
            [f"Группа учёных из города {city} получила грант на изучение ледников.", f"Экспедиция продлится {rng.randint(2, 9)} месяцев.",
             f"Руководитель проекта {who} рассказал о целях исследования.", "Данные будут открыты для всех.",
             f"Партнёром выступила компания {c}.", "Первые результаты ожидаются весной."],
            [f"Мэрия города {city} начала ремонт старого моста.", f"Работы обойдутся в {n} миллионов.",
             "На время ремонта движение транспорта ограничат.", f"Подрядчиком выбрана компания {c}.",
             f"Завершить работы планируют к {date(rng, lang)}.", "Жители просят продлить работу автобусов."],
        ]
    else:
        stories = [
            [f"The central library in {city} reopened after renovation.", f"The collection grew by {n} new books.",
             "The reading room is now open until midnight.", f"Library director {who} invited residents on a tour.",
             f"The opening took place on {date(rng, lang)}.", "Entry is free for schoolchildren."],
            [f"A charity marathon was held in {city} on Saturday.", f"{n} runners took part.",
             f"The winner was {who}.", "The money raised will go to the children's hospital.", "The weather favoured the race.",
             f"The next marathon is scheduled for {date(rng, lang)}."],
            [f"Scientists from {city} received a grant to study glaciers.", f"The expedition will last {rng.randint(2, 9)} months.",
             f"Project lead {who} described the goals of the study.", "The data will be open to everyone.",
             f"{c} is a partner of the project.", "The first results are expected in spring."],
            [f"The city of {city} started repairing the old bridge.", f"The work will cost {n} million.",
             "Traffic will be restricted during the repairs.", f"{c} was chosen as the contractor.",
             f"The work should be finished by {date(rng, lang)}.", "Residents ask for longer bus hours."],
        ]
    parts = pick(rng, stories)
    head, rest = parts[0], parts[1:]
    rng.shuffle(rest)
    return " ".join([head] + rest[: rng.randint(2, 5)])


CODE = [
    ("python", "def add(a, b):\n    return a - b"),
    ("python", "for i in range(10):\n    print(i / 0)"),
    ("javascript", "function sum(arr) {\n  return arr.reduce((a, b) => a + b);\n}"),
    ("js", "const x = [1, 2, 3].map(n => n * 2);\nconsole.log(x)"),
    ("sql", "SELECT name, COUNT(*) FROM orders GROUP BY name"),
    ("rust", "fn main() {\n    let v = vec![1, 2, 3];\n    println!(\"{}\", v[3]);\n}"),
    ("go", "func main() {\n    fmt.Println(\"hi\")\n}"),
    ("bash", "for f in *.txt; do echo $f; done"),
    ("", "x = input()\nprint(int(x) * 2)"),
    ("", "if (a = 5) { console.log('five') }"),
]


def code_block(rng, fenced=None):
    lang, body = pick(rng, CODE)
    fenced = rng.random() < 0.6 if fenced is None else fenced
    return f"```{lang}\n{body}\n```" if fenced else body


def math_problem(rng, lang):
    a, b, c = rng.randint(2, 40), rng.randint(2, 12), rng.randint(2, 30)
    n, s = pick(rng, NAMES[lang]), rng.randint(20, 120)
    if lang == "ru":
        return pick(rng, [
            f"В корзине было {a} яблок. Купили ещё {b} упаковок по {c} яблок. Сколько стало яблок?",
            f"{n} купил {b} тетрадей по {c} рублей. Сколько он заплатил?",
            f"Поезд едет со скоростью {s} км/ч. Какое расстояние он проедет за {b} часа?",
            f"В классе {a + 10} учеников, из них {b} девочек больше, чем мальчиков. Сколько девочек?",
            f"У {n} было {a * 10} рублей. Она потратила {c} рублей на хлеб и {b} на молоко. Сколько осталось?",
            f"Бассейн наполняется за {b} часов одной трубой. За сколько часов его наполнят две такие трубы?",
            f"Рабочий делает {c} деталей в час. Сколько деталей он сделает за {b} смен по 8 часов?",
            f"Товар стоил {a * 100} рублей, его уценили на {rng.choice([10, 15, 20, 25])}%. Сколько он стоит теперь?",
            f"В саду {a} яблонь и в {b} раза больше груш. Сколько всего деревьев?",
            f"Мама старше дочери на {a} лет. Через {b} лет им вместе будет {a + 2 * b + 2 * c} лет. Сколько лет дочери сейчас?",
            f"{n} прочитал {c} страниц в понедельник и вдвое больше во вторник. Сколько страниц он прочитал за два дня?",
            f"Велосипедист проехал {s} км за {b} часа. С какой средней скоростью он ехал?",
        ])
    return pick(rng, [
        f"A basket had {a} apples. Then {b} packs of {c} apples were added. How many apples are there now?",
        f"{n} bought {b} notebooks at {c} dollars each. How much did they pay?",
        f"A train travels at {s} km/h. How far does it go in {b} hours?",
        f"A class has {a + 10} students and there are {b} more girls than boys. How many girls are there?",
        f"{n} had {a * 10} dollars, spent {c} on bread and {b} on milk. How much is left?",
        f"One pipe fills a pool in {b} hours. How long will two such pipes take?",
        f"A worker makes {c} parts per hour. How many parts in {b} shifts of 8 hours?",
        f"An item cost {a * 100} dollars and was discounted by {rng.choice([10, 15, 20, 25])}%. What is the new price?",
        f"An orchard has {a} apple trees and {b} times as many pear trees. How many trees in total?",
        f"A mother is {a} years older than her daughter. In {b} years their ages will sum to {a + 2 * b + 2 * c}. How old is the daughter now?",
        f"{n} read {c} pages on Monday and twice as many on Tuesday. How many pages in two days?",
        f"A cyclist rode {s} km in {b} hours. What was the average speed?",
    ])


def puzzle(rng, lang):
    ns = rng.sample(NAMES[lang], 4)
    if lang == "ru":
        return pick(rng, [
            f"{ns[0]} выше, чем {ns[1]}. {ns[2]} выше, чем {ns[0]}. Кто самый высокий?",
            f"Все {pick(rng, ['кошки', 'птицы', 'рыбы'])} — животные. {ns[0]} — {pick(rng, ['кошка', 'птица', 'рыба'])}. Следует ли, что {ns[0]} — животное?",
            f"Если идёт дождь, улица мокрая. Улица мокрая. Значит ли это, что идёт дождь?",
            f"{ns[0]} старше {ns[1]}, но младше {ns[2]}. Кто младше всех?",
            f"В комнате {rng.randint(3, 9)} кошек, каждая видит всех остальных. Сколько всего кошек видит каждая кошка?",
            f"Какое число лишнее в ряду: 2, 4, 6, 9, 10? Объясни.",
            f"Если вчера было воскресенье, то какой день будет послезавтра?",
            f"{ns[0]} сидит левее {ns[1]}, а {ns[3]} правее {ns[1]}. Кто сидит посередине?",
            f"Верно ли, что если все розы — цветы, а некоторые цветы вянут быстро, то некоторые розы вянут быстро?",
            f"Продолжи последовательность: 1, 1, 2, 3, 5, 8, ... и объясни правило.",
            f"У отца {ns[0]} три сына: Пётр, Павел и ... Как зовут третьего сына?",
            f"Сколько будет 2+2 в двоичной системе?",
        ])
    return pick(rng, [
        f"{ns[0]} is taller than {ns[1]}. {ns[2]} is taller than {ns[0]}. Who is the tallest?",
        f"All {pick(rng, ['cats', 'birds', 'fish'])} are animals. {ns[0]} is a {pick(rng, ['cat', 'bird', 'fish'])}. Does it follow that {ns[0]} is an animal?",
        "If it rains, the street is wet. The street is wet. Does that mean it is raining?",
        f"{ns[0]} is older than {ns[1]} but younger than {ns[2]}. Who is the youngest?",
        f"There are {rng.randint(3, 9)} cats in a room and each sees all the others. How many cats does each cat see?",
        "Which number does not belong: 2, 4, 6, 9, 10? Explain.",
        "If yesterday was Sunday, what day will it be the day after tomorrow?",
        f"{ns[0]} sits to the left of {ns[1]}, and {ns[3]} sits to the right of {ns[1]}. Who is in the middle?",
        "If all roses are flowers and some flowers fade quickly, does it follow that some roses fade quickly?",
        "Continue the sequence 1, 1, 2, 3, 5, 8, ... and explain the rule.",
        f"{ns[0]}'s father has three sons: Tom, Dick and ... What is the third son's name?",
        "What is 2+2 in binary?",
    ])


SLOTS = {
    "n": lambda r, l: num(r),
    "n2": lambda r, l: num(r),
    "N": lambda r, l: num(r, 1000, 99999),
    "d": dec,
    "pct": lambda r, l: str(r.choice([5, 10, 12, 15, 18, 20, 25, 30, 35, 40, 50, 75])),
    "expr": lambda r, l: expr(r),
    "date": date,
    "date2": date,
    "iso": lambda r, l: iso_date(r),
    "time": lambda r, l: time_(r),
    "time2": lambda r, l: time_(r),
    "year": lambda r, l: str(r.randint(1600, 2400)),
    "json": json_obj,
    "words": words,
    "WORDS": lambda r, l: words(r, l).upper(),
    "wlist": lambda r, l: ", ".join(r.sample(WORDS[l], r.randint(3, 6))),
    "contacts": contacts_text,
    "review": lambda r, l: pick(r, REVIEWS[l]),
    "sent": lambda r, l: pick(r, SENTENCES[l]),
    "sent2": lambda r, l: pick(r, SENTENCES[l]),
    "para": paragraph,
    "name": lambda r, l: pick(r, NAMES[l]),
    "fullname": lambda r, l: f"{pick(r, NAMES[l])} {pick(r, SURNAMES[l])}",
    "city": lambda r, l: pick(r, CITIES[l]),
    "city2": lambda r, l: pick(r, CITIES[l]),
    "product": lambda r, l: pick(r, PRODUCTS[l]),
    "company": lambda r, l: pick(r, COMPANIES),
    "topic": lambda r, l: pick(r, TOPICS[l]),
    "docname": lambda r, l: pick(r, DOC_NAMES[l]),
    "fact": lambda r, l: pick(r, FACT_Q[l]),
    "code": lambda r, l: code_block(r),
    "codef": lambda r, l: code_block(r, True),
    "problem": math_problem,
    "puzzle": puzzle,
    "email": lambda r, l: email(r),
    "url": lambda r, l: url(r),
    "phone": lambda r, l: phone(r),
    "k": lambda r, l: str(r.randint(2, 10)),
    "pl": lambda r, l: pick(r, ["Python", "JavaScript", "Rust", "Go", "Java", "C++", "TypeScript", "SQL", "Bash", "Kotlin"]),
    "tz": lambda r, l: pick(r, {"ru": ["Токио", "Лондоне", "Нью-Йорке", "Берлине", "Дубае", "Алматы"], "en": ["Tokyo", "London", "New York", "Berlin", "Dubai", "Almaty"]}[l]),
}


def unit_slot(r, l):
    a, b = pick(r, UNITS[l])
    return a, b


# ---------------------------------------------------------------------------------------
# Templates per class and language. `{u1}`/`{u2}` are a consistent unit pair.

T = {}

T["arith"] = {
    "ru": ["Сколько будет {expr}?", "Вычисли {expr}", "{expr} = ?", "Посчитай: {expr}", "Чему равно {expr}?", "{expr}",
           "Найди {pct}% от {N}", "Сколько будет {pct} процентов от {n}?", "Увеличь {n} на {pct}%", "Раздели {N} на {n}",
           "Умножь {n} на {n2}", "Сложи {n} и {n2}", "Чему равен остаток от деления {N} на {n}?", "Возведи {n} в квадрат",
           "Сколько будет {n} в степени 3?", "Найди факториал {k}", "Посчитай, сколько будет {n} плюс {n2} минус {k}",
           "Вычисли значение выражения ({n} + {n2}) * {k}", "Какой результат у {expr}? Ответь только числом.",
           "Сколько будет {n} умножить на {n2}?", "Реши пример: {expr}", "Уменьши {N} на {pct}%", "Сколько процентов составляет {n} от {N}?",
           "Квадратный корень из {n}?", "{n} + {n2} * {k} — сколько это?"],
    "en": ["What is {expr}?", "Calculate {expr}", "{expr} = ?", "Compute: {expr}", "How much is {expr}?", "{expr}",
           "Find {pct}% of {N}", "What is {pct} percent of {n}?", "Increase {n} by {pct}%", "Divide {N} by {n}",
           "Multiply {n} by {n2}", "Add {n} and {n2}", "What is the remainder of {N} divided by {n}?", "What is {n} squared?",
           "What is {n} to the power of 3?", "Find the factorial of {k}", "Work out {n} plus {n2} minus {k}",
           "Evaluate ({n} + {n2}) * {k}", "What's the result of {expr}? Answer with a number only.",
           "What is {n} times {n2}?", "Solve: {expr}", "Decrease {N} by {pct}%", "What percentage of {N} is {n}?",
           "Square root of {n}?", "{n} + {n2} * {k} — how much is that?"],
}
T["date_time"] = {
    "ru": ["Какой день недели был {date}?", "Сколько дней между {date} и {date2}?", "Какая дата будет через {n} дней после {date}?",
           "Какая дата была за {n} дней до {date}?", "Високосный ли {year} год?", "Сколько дней в феврале {year} года?",
           "Сколько будет {time} плюс {k} часа {n} минут?", "Сколько времени проходит с {time} до {time2}?",
           "Если в Москве {time}, который час в {tz}?", "Какой день недели будет {date}? Ответь одним словом.",
           "Сколько недель от {date} до {date2}?", "Прибавь {k} месяца к дате {iso}", "Какое число будет через {k} недели после {iso}?",
           "Сколько полных лет прошло с {date} по {date2}?", "Через сколько дней наступит {date2}, если сегодня {date}?",
           "Какой день недели приходится на {iso}?", "Сколько секунд в {k} часах?", "Какой номер недели у даты {iso}?",
           "Вычти {n} дней из {iso}", "Сколько дней в {year} году?", "Сколько дней до Нового года?", "Какой сегодня день недели?"],
    "en": ["What day of the week was {date}?", "How many days are between {date} and {date2}?", "What date is {n} days after {date}?",
           "What date was {n} days before {date}?", "Is {year} a leap year?", "How many days are in February {year}?",
           "What is {time} plus {k} hours {n} minutes?", "How much time passes from {time} to {time2}?",
           "If it is {time} in Moscow, what time is it in {tz}?", "What day of the week is {date}? Answer with one word.",
           "How many weeks from {date} to {date2}?", "Add {k} months to {iso}", "What date is {k} weeks after {iso}?",
           "How many full years passed from {date} to {date2}?", "How many days until {date2} if today is {date}?",
           "What weekday is {iso}?", "How many seconds are in {k} hours?", "What is the ISO week number of {iso}?",
           "Subtract {n} days from {iso}", "How many days are in the year {year}?", "How many days until Christmas?", "What day is it today?"],
}
T["unit_convert"] = {
    "ru": ["Переведи {n} {u1} в {u2}", "Сколько {u2} в {n} {u1}?", "{n} {u1} — это сколько {u2}?", "Конвертируй {d} {u1} в {u2}",
           "Сколько будет {n} {u1} в {u2}?", "{n} {u1} в {u2}", "Перевод: {d} {u1} → {u2}", "Вырази {n} {u1} в {u2}",
           "Помоги перевести {n} {u1} в {u2}", "Сколько это в {u2}: {n} {u1}?", "Сколько метров в {d} км?", "Сколько граммов в {d} кг?",
           "Сколько минут в {k} часах?", "Сколько сантиметров в {n} метрах?", "{n} {u1} = ? {u2}", "Переведи {n} {u1} в {u2}. Ответь только числом."],
    "en": ["Convert {n} {u1} to {u2}", "How many {u2} are in {n} {u1}?", "{n} {u1} is how many {u2}?", "Convert {d} {u1} into {u2}",
           "What is {n} {u1} in {u2}?", "{n} {u1} to {u2}", "Conversion: {d} {u1} → {u2}", "Express {n} {u1} in {u2}",
           "Help me convert {n} {u1} to {u2}", "How much is {n} {u1} in {u2}?", "How many meters are in {d} km?", "How many grams are in {d} kg?",
           "How many minutes in {k} hours?", "How many centimeters in {n} meters?", "{n} {u1} = ? {u2}", "Convert {n} {u1} to {u2}. Answer with a number only."],
}
T["json_ops"] = {
    "ru": ["Минифицируй JSON: {json}", "Отформатируй JSON красиво: {json}", "Дан JSON: {json}. Какое значение у поля \"name\"?",
           "Сколько элементов в массиве? {json}", "Проверь, валиден ли JSON: {json}", "Отсортируй ключи в JSON: {json}",
           "Выведи все ключи этого JSON: {json}", "Сожми этот JSON в одну строку: {json}", "Посчитай сумму полей price в JSON {json}",
           "Преобразуй JSON в плоский вид: {json}", "Дан JSON {json}. Сколько в нём ключей верхнего уровня?",
           "Удали поле \"age\" из JSON: {json}", "Красиво выведи JSON с отступом 2: {json}", "Какой тип у значения \"active\" в {json}?",
           "Отфильтруй элементы с price больше {n}: {json}", "Валидируй JSON {json} по схеме {{\"type\":\"object\"}}"],
    "en": ["Minify this JSON: {json}", "Pretty-print the JSON: {json}", "Given the JSON {json}, what is the value of \"name\"?",
           "How many elements are in the array? {json}", "Is this valid JSON: {json}", "Sort the keys of this JSON: {json}",
           "List all keys of this JSON: {json}", "Compress this JSON to one line: {json}", "Sum the price fields in {json}",
           "Flatten this JSON: {json}", "Given {json}, how many top-level keys does it have?",
           "Remove the \"age\" field from {json}", "Pretty print with indent 2: {json}", "What type is the value of \"active\" in {json}?",
           "Filter items with price greater than {n}: {json}", "Validate {json} against the schema {{\"type\":\"object\"}}"],
}
T["text_transform"] = {
    "ru": ["Преобразуй в верхний регистр: «{words}»", "Переведи в нижний регистр: «{WORDS}»", "Переверни строку: {words}",
           "Отсортируй слова по алфавиту: {wlist}", "Сколько слов в строке «{words}»?", "Сколько символов в слове «{product}»?",
           "Удали повторы из списка: {wlist}, {wlist}", "Отсортируй по убыванию: {wlist}", "Посчитай буквы в «{words}»",
           "Сделай каждое слово с заглавной буквы: {words}", "Убери лишние пробелы: «{words}   {words}»", "Переверни порядок слов: {words}",
           "Сколько раз встречается буква «а» в «{words}»?", "Оставь только уникальные слова: {wlist}, {wlist}",
           "Запиши задом наперёд: {product}", "Отсортируй строки по длине: {wlist}"],
    "en": ["Convert to uppercase: \"{words}\"", "Convert to lowercase: \"{WORDS}\"", "Reverse the string: {words}",
           "Sort the words alphabetically: {wlist}", "How many words are in \"{words}\"?", "How many characters are in the word \"{product}\"?",
           "Remove duplicates from the list: {wlist}, {wlist}", "Sort in descending order: {wlist}", "Count the letters in \"{words}\"",
           "Capitalize each word: {words}", "Collapse extra spaces: \"{words}   {words}\"", "Reverse the word order: {words}",
           "How many times does the letter \"a\" occur in \"{words}\"?", "Keep only unique words: {wlist}, {wlist}",
           "Write backwards: {product}", "Sort the lines by length: {wlist}"],
}
T["regex_extract"] = {
    "ru": ["Найди все адреса электронной почты в тексте: {contacts}", "Извлеки все номера телефонов: {contacts}", "Найди все ссылки: {contacts}",
           "Вытащи все числа из текста: {contacts}", "Найди все даты в тексте: {contacts}", "Выпиши email-адреса из: {contacts}",
           "Извлеки URL из сообщения: {contacts}", "Какие телефоны упомянуты в тексте? {contacts}", "Найди все email и верни JSON-массив: {contacts}",
           "Извлеки все числа и верни списком: {contacts}", "Достань из текста все e-mail: {contacts}", "Перечисли все ссылки из текста: {contacts}"],
    "en": ["Find all email addresses in the text: {contacts}", "Extract all phone numbers: {contacts}", "Find all links: {contacts}",
           "Pull all numbers out of the text: {contacts}", "Find all dates in the text: {contacts}", "List the email addresses in: {contacts}",
           "Extract the URLs from the message: {contacts}", "Which phone numbers are mentioned? {contacts}", "Find all emails and return a JSON array: {contacts}",
           "Extract all numbers as a list: {contacts}", "Get every e-mail from this text: {contacts}", "List all links in the text: {contacts}"],
}
T["classify"] = {
    "ru": ["Какой это отзыв: позитивный, негативный или нейтральный? «{review}»", "Определи тональность: {review}", "Это спам или нет: «Вы выиграли {N} рублей! Перейдите по ссылке»",
           "К какой теме относится текст: спорт, политика, технологии? «{sent}»", "Определи намерение пользователя: «{sent}» (вопрос, жалоба, просьба)",
           "Классифицируй отзыв по тональности: {review}", "Позитивный или негативный отзыв: «{review}»?", "На каком языке написано: «{sent}»?",
           "Отнеси обращение к категории (оплата, доставка, возврат): «{review}»", "Оцени эмоцию текста одним словом: {review}",
           "Это вопрос или утверждение: «{sent}»?", "Токсичный ли этот комментарий: «{review}»?", "Определи категорию письма: «{sent}»",
           "Срочное или несрочное сообщение: «{sent}»?"],
    "en": ["Is this review positive, negative or neutral? \"{review}\"", "Determine the sentiment: {review}", "Is this spam or not: \"You won {N} dollars! Click the link\"",
           "Which topic is this text about: sports, politics, technology? \"{sent}\"", "Detect the user intent: \"{sent}\" (question, complaint, request)",
           "Classify the review by sentiment: {review}", "Positive or negative review: \"{review}\"?", "What language is this written in: \"{sent}\"?",
           "Assign the ticket to a category (billing, delivery, refund): \"{review}\"", "Rate the emotion of the text in one word: {review}",
           "Is this a question or a statement: \"{sent}\"?", "Is this comment toxic: \"{review}\"?", "Categorize this email: \"{sent}\"",
           "Is this message urgent or not urgent: \"{sent}\"?"],
}
T["extract_structured"] = {
    "ru": ["Извлеки данные и верни JSON с ключами \"name\", \"city\", \"age\". Текст: «Меня зовут {fullname}, мне {n} лет, живу в городе {city}.»",
           "Верни JSON с полями product, quantity, price: «Заказ: {product}, {k} шт. по {d} руб.»", "Заполни карточку клиента (имя, email, город) по тексту: {fullname} из города {city}, пишите на {email}",
           "Извлеки из резюме имя, должность и стаж в JSON: «{fullname}, инженер, опыт {k} лет»", "Составь JSON: кто, где, когда — «{fullname} выступит в городе {city} {date}»",
           "Вытащи реквизиты в JSON (компания, город, сотрудников): {para}", "Извлеки название компании и город из текста и верни JSON: {para}",
           "Распарси объявление в JSON с ключами title, price, city: «Продам {product}, {n} руб., {city}»", "Заполни форму (имя, телефон) по сообщению: «Я {fullname}, мой номер {phone}»",
           "Сделай JSON с ключами date и amount из фразы «Платёж {n} руб. от {date}»", "Извлеки участников встречи и дату в JSON: «{name} и {name} встретятся {date}»"],
    "en": ["Extract the data and return JSON with keys \"name\", \"city\", \"age\". Text: \"I'm {fullname}, {n} years old, living in {city}.\"",
           "Return JSON with fields product, quantity, price: \"Order: {k} units of {product} at {d} USD each.\"", "Fill in a customer card (name, email, city) from: {fullname} from {city}, email {email}",
           "Extract name, position and years of experience from the resume as JSON: \"{fullname}, engineer, {k} years\"", "Build JSON: who, where, when — \"{fullname} will speak in {city} on {date}\"",
           "Pull the company details into JSON (company, city, employees): {para}", "Extract the company name and city and return JSON: {para}",
           "Parse the ad into JSON with keys title, price, city: \"Selling {product}, {n} USD, {city}\"", "Fill the form (name, phone) from: \"I'm {fullname}, my number is {phone}\"",
           "Make JSON with keys date and amount from \"Payment of {n} USD on {date}\"", "Extract the meeting participants and date as JSON: \"{name} and {name} meet on {date}\""],
}
T["similarity"] = {
    "ru": ["Насколько похожи по смыслу предложения «{sent}» и «{sent2}»?", "Одинаковый ли смысл у фраз: «{sent}» и «{sent2}»?", "Оцени семантическое сходство от 0 до 1: «{sent}» / «{sent2}»",
           "Являются ли эти тексты перефразом друг друга? 1) {sent} 2) {sent2}", "Какое из предложений ближе по смыслу к «{sent}»: «{sent2}» или «{sent}»?",
           "Это дубликаты вопросов или нет: «{fact}» и «{fact}»?", "Сравни смысл двух фраз и скажи, совпадает ли он: {sent} | {sent2}", "Похожи ли эти отзывы по смыслу: «{review}» и «{review}»?",
           "Найди наиболее похожую фразу на «{sent}» среди: {sent2}; {sent}; {sent2}", "Говорят ли эти два предложения об одном и том же? «{sent}» — «{sent2}»"],
    "en": ["How similar in meaning are \"{sent}\" and \"{sent2}\"?", "Do these phrases mean the same: \"{sent}\" and \"{sent2}\"?", "Rate the semantic similarity from 0 to 1: \"{sent}\" / \"{sent2}\"",
           "Are these texts paraphrases of each other? 1) {sent} 2) {sent2}", "Which sentence is closer in meaning to \"{sent}\": \"{sent2}\" or \"{sent}\"?",
           "Are these duplicate questions: \"{fact}\" and \"{fact}\"?", "Compare the meaning of two phrases and say whether it matches: {sent} | {sent2}", "Are these reviews similar in meaning: \"{review}\" and \"{review}\"?",
           "Find the phrase most similar to \"{sent}\" among: {sent2}; {sent}; {sent2}", "Do these two sentences talk about the same thing? \"{sent}\" — \"{sent2}\""],
}
T["doc_qa"] = {
    "ru": ["Что говорится в документах про {topic}?", "Согласно регламенту, как оформить {topic}?", "По базе знаний: сколько дней длится {topic}?",
           "Что сказано в нашем {docname} о теме «{topic}»?", "В моих заметках есть что-нибудь про {topic}? Ответь со ссылкой на источник.", "Ответь по документам: какие правила для темы «{topic}»?",
           "Какие требования к {topic} указаны в {docname}?", "Процитируй из {docname}, что сказано про {topic}", "По загруженным файлам: кто отвечает за {topic}?",
           "Используя базу знаний, объясни порядок действий: {topic}", "Согласно документу {docname}, какие сроки по теме «{topic}»?", "Найди в документах ответ: как часто делается {topic}?"],
    "en": ["What do the documents say about {topic}?", "According to the {docname}, how do I request {topic}?", "From the knowledge base: how long is the {topic}?",
           "What does our {docname} say about {topic}?", "Is there anything about {topic} in my notes? Cite the source.", "Answer from the documents: what are the rules for {topic}?",
           "What requirements for {topic} are listed in the {docname}?", "Quote what the {docname} says about {topic}", "Based on the uploaded files: who is responsible for {topic}?",
           "Using the knowledge base, explain the procedure for {topic}", "According to the {docname}, what are the deadlines for {topic}?", "Look up in the documents: how often are {topic} done?"],
}
T["search"] = {
    "ru": ["Найди документы про {topic}", "Найди все файлы, где упоминается {topic}", "Покажи фрагменты документов о теме «{topic}»", "В каких документах есть информация про {topic}?",
           "Найди в базе знаний заметки про {topic}", "Покажи документы, связанные с {topic}", "Где упоминается {topic}? Дай список источников", "Какие документы описывают {topic}?",
           "Поиск по документам: {topic}", "Найди фрагменты, где говорится про {topic}", "Список документов по запросу «{topic}»", "Найди заметки, в которых есть слово «{topic}»"],
    "en": ["Find documents about {topic}", "Find all files that mention {topic}", "Show passages from the documents about {topic}", "Which documents contain information on {topic}?",
           "Find notes about {topic} in the knowledge base", "Show documents related to {topic}", "Where is {topic} mentioned? Give a list of sources", "Which documents describe {topic}?",
           "Search the documents: {topic}", "Find passages that talk about {topic}", "List documents matching \"{topic}\"", "Find notes containing the word \"{topic}\""],
}
T["chat_simple"] = {
    "ru": ["{fact}", "{fact} Ответь кратко.", "Подскажи, пожалуйста: {fact}", "Слушай, {fact}", "Объясни простыми словами: {fact}", "Короткий вопрос: {fact}",
           "Привет! {fact}", "Напиши короткое поздравление с днём рождения для {name}", "Придумай название для кофейни", "Напиши стихотворение про осень",
           "Посоветуй, что подарить {name} на день рождения", "Как дела у тебя сегодня?", "Придумай короткую историю про {product}", "Дай три совета для хорошего сна",
           "Спасибо за помощь!", "Расскажи интересный факт о космосе", "Кто ты?", "Напиши тост на свадьбу друга", "Что ты умеешь?", "Как провести выходные в городе {city}?"],
    "en": ["{fact}", "{fact} Answer briefly.", "Quick question: {fact}", "Hey, {fact}", "Explain in simple words: {fact}", "Please tell me: {fact}",
           "Hi! {fact}", "Write a short birthday greeting for {name}", "Come up with a name for a coffee shop", "Write a poem about autumn",
           "Suggest a birthday gift for {name}", "How is your day going?", "Make up a short story about a {product}", "Give three tips for better sleep",
           "Thanks for the help!", "Tell me an interesting fact about space", "Who are you?", "Write a wedding toast for a friend", "What can you do?", "How to spend a weekend in {city}?"],
}
T["rewrite"] = {
    "ru": ["Перефразируй: «{sent}»", "Сделай текст более вежливым: «{sent}»", "Исправь ошибки в тексте: «{sent}»", "Перепиши официальным стилем: «{sent}»",
           "Сделай фразу проще: «{sent}»", "Перепиши письмо короче: {para}", "Улучши стиль текста: «{sent}»", "Скажи то же самое другими словами: {sent}",
           "Перепиши для ребёнка: {sent}", "Сделай из этого деловое письмо: «{sent}»", "Отредактируй абзац, убрав повторы: {para}", "Перепиши в дружелюбном тоне: «{review}»",
           "Сократи текст вдвое, сохранив стиль: {para}", "Перепиши текст от третьего лица: «{sent}»"],
    "en": ["Paraphrase: \"{sent}\"", "Make this more polite: \"{sent}\"", "Fix the mistakes in: \"{sent}\"", "Rewrite in a formal style: \"{sent}\"",
           "Simplify the sentence: \"{sent}\"", "Rewrite this email shorter: {para}", "Improve the style: \"{sent}\"", "Say the same thing in other words: {sent}",
           "Rewrite for a child: {sent}", "Turn this into a business email: \"{sent}\"", "Edit the paragraph to remove repetition: {para}", "Rewrite in a friendly tone: \"{review}\"",
           "Shorten the text by half, keeping the style: {para}", "Rewrite the text in the third person: \"{sent}\""],
}
T["summarize"] = {
    "ru": ["{para}\n\nКратко перескажи текст в 1–2 предложениях.", "Сделай краткое содержание: {para}", "Суммируй текст: {para}", "{para}\n\nО чём этот текст? Ответь в одном предложении.",
           "Выдели главное из текста: {para}", "TL;DR: {para}", "Напиши резюме статьи: {para}", "Перескажи коротко: {para}", "{para}\n\nСожми до трёх пунктов.",
           "Кратко: что произошло? {para}", "Сделай выжимку из новости: {para}", "{para}\n\nНапиши аннотацию к этому тексту."],
    "en": ["{para}\n\nSummarize the text in 1–2 sentences.", "Give a short summary: {para}", "Summarize: {para}", "{para}\n\nWhat is this text about? One sentence.",
           "Pick out the key points: {para}", "TL;DR: {para}", "Write an abstract for this article: {para}", "Briefly retell: {para}", "{para}\n\nCondense into three bullet points.",
           "In short: what happened? {para}", "Make a digest of this news: {para}", "{para}\n\nWrite a blurb for this text."],
}
T["translate"] = {
    "ru": ["Переведи на английский: «{sent}»", "Как будет по-английски «{sent}»?", "Переведи на немецкий: {sent}", "Translate to English: «{sent}»",
           "Переведи текст на английский язык: {para}", "Как сказать по-английски: {sent}", "Переведи это на французский: «{sent}»", "Переведи на казахский: «{sent}»",
           "Сделай перевод на английский: {sent}", "Переведи с русского на английский: {sent}", "Переведи слово «{product}» на английский", "Помоги перевести фразу на испанский: «{sent}»"],
    "en": ["Translate into Russian: \"{sent}\"", "How do you say \"{sent}\" in Russian?", "Translate to German: {sent}", "Переведи на русский: \"{sent}\"",
           "Translate this text into Russian: {para}", "How to say in Spanish: {sent}", "Translate this into French: \"{sent}\"", "Translate to Kazakh: \"{sent}\"",
           "Give me a Russian translation: {sent}", "Translate from English to Russian: {sent}", "Translate the word \"{product}\" into Russian", "Help me translate into Italian: \"{sent}\""],
}
T["reasoning"] = {
    "ru": ["{puzzle}", "Реши логическую задачу: {puzzle}", "{puzzle} Объясни ход рассуждений.", "Подумай и ответь: {puzzle}", "Головоломка: {puzzle}",
           "Логика: {puzzle}", "{puzzle} Ответь только именем.", "Объясни, почему: {puzzle}"],
    "en": ["{puzzle}", "Solve this logic puzzle: {puzzle}", "{puzzle} Explain your reasoning.", "Think and answer: {puzzle}", "Brain teaser: {puzzle}",
           "Logic: {puzzle}", "{puzzle} Answer with the name only.", "Explain why: {puzzle}"],
}
T["math_word"] = {
    "ru": ["{problem}", "{problem} Ответь только числом.", "Реши задачу: {problem}", "Задача: {problem}", "{problem} Распиши решение.", "Помоги решить задачу: {problem}",
           "Текстовая задача. {problem}", "{problem} Объясни по шагам."],
    "en": ["{problem}", "{problem} Answer with a number only.", "Solve the problem: {problem}", "Word problem: {problem}", "{problem} Show your work.", "Help me solve this: {problem}",
           "Problem. {problem}", "{problem} Explain step by step."],
}
T["code"] = {
    "ru": ["Напиши функцию на {pl}, которая проверяет, является ли строка палиндромом", "Найди ошибку в коде:\n{code}", "Объясни, что делает этот код:\n{code}",
           "Почему этот код падает?\n{codef}", "Напиши SQL-запрос, который выбирает пользователей старше 30 лет", "Как на {pl} прочитать файл построчно?",
           "Перепиши этот код на {pl}:\n{code}", "Напиши юнит-тест для функции:\n{code}", "Оптимизируй код:\n{code}", "Как сделать HTTP-запрос на {pl}?",
           "Напиши регулярное выражение для проверки email", "Чем отличается list от tuple в Python?", "Как исправить ошибку «index out of range»?", "Напиши класс «Стек» на {pl}",
           "Добавь обработку ошибок в код:\n{code}", "Как отсортировать массив объектов по полю на {pl}?", "Что такое замыкание в JavaScript? Приведи пример кода", "Напиши скрипт на Bash, который удаляет пустые файлы"],
    "en": ["Write a {pl} function that checks whether a string is a palindrome", "Find the bug in this code:\n{code}", "Explain what this code does:\n{code}",
           "Why does this code crash?\n{codef}", "Write an SQL query that selects users older than 30", "How do I read a file line by line in {pl}?",
           "Rewrite this code in {pl}:\n{code}", "Write a unit test for this function:\n{code}", "Optimize this code:\n{code}", "How do I make an HTTP request in {pl}?",
           "Write a regular expression that validates an email", "What's the difference between a list and a tuple in Python?", "How do I fix an \"index out of range\" error?", "Write a Stack class in {pl}",
           "Add error handling to this code:\n{code}", "How do I sort an array of objects by a field in {pl}?", "What is a closure in JavaScript? Show an example", "Write a Bash script that deletes empty files"],
}
T["multi_step"] = {
    "ru": ["Сначала переведи на английский, а потом кратко перескажи: {para}", "Найди в тексте все даты, а затем составь по ним план: {para}",
           "Составь план поездки в город {city} на {k} дня, посчитай бюджет и напиши список вещей", "Прочитай текст, выдели ключевые факты, затем напиши по ним письмо коллеге: {para}",
           "Придумай название для стартапа, затем напиши слоган и короткое описание", "Сравни три языка программирования, выбери лучший для новичка и объясни почему, потом дай план обучения",
           "Перепиши текст официально и затем переведи на английский: «{sent}»", "Сначала определи тональность отзыва, потом напиши вежливый ответ клиенту: «{review}»",
           "Разбей задачу на шаги и выполни их: найди среднее чисел {n}, {n2}, {k} и объясни, что оно значит", "Составь меню на неделю, посчитай калории и выпиши список покупок",
           "Извлеки из текста имена, затем напиши каждому приглашение: {para}", "1) Перескажи текст. 2) Переведи пересказ на английский. 3) Придумай заголовок. Текст: {para}"],
    "en": ["First translate into Russian, then summarize: {para}", "Find all dates in the text and then build a schedule from them: {para}",
           "Plan a {k}-day trip to {city}, estimate the budget and write a packing list", "Read the text, pick out the key facts, then write an email to a colleague: {para}",
           "Come up with a startup name, then write a slogan and a short description", "Compare three programming languages, pick the best for beginners, explain why, then give a study plan",
           "Rewrite the text formally and then translate it into Russian: \"{sent}\"", "First determine the sentiment of the review, then write a polite reply: \"{review}\"",
           "Break the task into steps and do them: find the mean of {n}, {n2}, {k} and explain what it means", "Make a weekly menu, count the calories and write a shopping list",
           "Extract the names from the text, then write each person an invitation: {para}", "1) Retell the text. 2) Translate the retelling into Russian. 3) Suggest a title. Text: {para}"],
}

# Hard negatives: look algorithmic, are not. (true class, ru templates, en templates)
HARD = [
    ("chat_simple", ["Напиши стихотворение про число {n}", "Что произошло в {year} году?", "Сколько стоит доллар сегодня?", "Какой курс евро к рублю на {date}?",
                     "Сколько калорий в банане?", "Почему в году 365 дней?", "Объясни, как работает деление столбиком", "Сколько людей живёт в городе {city}?",
                     "Сколько километров от города {city} до города {city2}?", "Какая высота Эвереста в метрах?", "Кто изобрёл таблицу умножения?", "Сколько лет живут кошки?",
                     "Когда родился Пушкин?", "В каком году началась Вторая мировая война?", "Почему в США используют мили, а не километры?", "Что такое JSON?",
                     "Сравни JSON и XML", "Какая температура кипения воды по Фаренгейту?", "Сколько весит взрослый слон в килограммах?", "Объясни, почему на ноль делить нельзя",
                     "Придумай слово, которое читается одинаково в обе стороны", "Что значит ошибка 404?", "Сколько будет дважды два — из какой это песни?", "Что такое високосный год и зачем он нужен?"],
                    ["Write a poem about the number {n}", "What happened in {year}?", "How much is a dollar worth today?", "What was the euro exchange rate on {date}?",
                     "How many calories are in a banana?", "Why does a year have 365 days?", "Explain how long division works", "How many people live in {city}?",
                     "How many kilometers is it from {city} to {city2}?", "How tall is Mount Everest in meters?", "Who invented the multiplication table?", "How long do cats live?",
                     "When was Shakespeare born?", "In what year did World War II start?", "Why does the US use miles instead of kilometers?", "What is JSON?",
                     "Compare JSON and XML", "What is the boiling point of water in Fahrenheit?", "How much does an adult elephant weigh in kilograms?", "Explain why you can't divide by zero",
                     "Come up with a word that reads the same both ways", "What does error 404 mean?", "Where does the phrase 'two plus two equals five' come from?", "What is a leap year and why do we need it?"]),
    ("code", ["Напиши функцию на {pl}, которая считает {n} + {n2}", "Почему в JavaScript 0.1 + 0.2 не равно 0.3?", "Напиши регулярку для поиска телефонов",
              "Как в SQL посчитать сумму столбца price?", "Напиши функцию перевода километров в мили на {pl}", "Как распарсить JSON {json} на {pl}?",
              "Что выведет print({expr}) в Python?", "Напиши функцию, которая возвращает день недели для даты", "Придумай JSON-схему для интернет-магазина",
              "Как отсортировать список строк по алфавиту на {pl}?", "Напиши код, который извлекает все email из строки", "Как перевести строку в верхний регистр в {pl}?"],
             ["Write a {pl} function that computes {n} + {n2}", "Why is 0.1 + 0.2 not equal to 0.3 in JavaScript?", "Write a regex that finds phone numbers",
              "How do I sum the price column in SQL?", "Write a {pl} function that converts kilometers to miles", "How do I parse the JSON {json} in {pl}?",
              "What does print({expr}) output in Python?", "Write a function that returns the weekday of a date", "Design a JSON schema for an online store",
              "How do I sort a list of strings alphabetically in {pl}?", "Write code that extracts all emails from a string", "How do I convert a string to uppercase in {pl}?"]),
    ("multi_step", ["Переведи {n} км в мили и объясни, почему мили длиннее", "Посчитай {n} * {n2} и напиши об этом короткое стихотворение",
                    "Найди все email в тексте и напиши каждому письмо-приглашение: {contacts}", "Сколько дней до {date}? И составь план подготовки к этой дате",
                    "Отсортируй слова {wlist} и придумай из них рассказ"],
                   ["Convert {n} km to miles and explain why miles are longer", "Compute {n} * {n2} and write a short poem about it",
                    "Find all emails in the text and write each one an invitation: {contacts}", "How many days until {date}? Then make a preparation plan",
                    "Sort the words {wlist} and make up a story from them"]),
    ("rewrite", ["Перепиши вежливее: «Пришлите отчёт до {date}, иначе штраф {n} рублей»", "Исправь ошибки: «встреча в {time} {date} в офисе на {n} этаже»",
                 "Перепиши официально: «скинь мне {k} файла до {time}»"],
                ["Rewrite more politely: 'Send the report by {date} or pay a {n} dollar fine'", "Fix the mistakes: 'meeting at {time} on {date} in the office on floor {n}'",
                 "Rewrite formally: 'send me the {k} files by {time}'"]),
    ("translate", ["Переведи на английский: «Встреча {date} в {time}»", "Переведи на английский: «До станции {n} км»", "Как по-английски «{n} процентов скидки»?",
                   "Переведи: «Цена {d} рублей за килограмм»"],
                  ["Translate into Russian: 'The meeting is on {date} at {time}'", "Translate into Russian: '{n} km to the station'", "How do you say '{n} percent off' in Russian?",
                   "Translate: 'The price is {d} dollars per kilogram'"]),
    ("classify", ["Определи тональность: «Заказ №{N} пришёл через {k} дней, ужасно»", "Это спам: «Скидка {pct}% только сегодня, пишите на {email}»?",
                  "Позитивный ли отзыв: «За {n} рублей качество отличное»?"],
                 ["Sentiment: 'Order #{N} arrived after {k} days, awful'", "Is this spam: '{pct}% off today only, write to {email}'?",
                  "Is this review positive: 'For {n} dollars the quality is great'?"]),
    ("extract_structured", ["Извлеки дату и сумму платежа в JSON с ключами date, amount: «Оплата {n} руб. от {date}»", "Заполни JSON (имя, email): {contacts}",
                            "Из текста «{fullname}, {n} лет, {city}» сделай JSON с ключами name, age, city"],
                           ["Extract the payment date and amount into JSON with keys date, amount: 'Paid {n} USD on {date}'", "Fill JSON (name, email): {contacts}",
                            "From '{fullname}, {n} years, {city}' make JSON with keys name, age, city"]),
    ("reasoning", ["Сколько будет 2+2 в двоичной системе?", "Что больше: {n} минут или {k} часа? Объясни.", "Если {n} рабочих строят дом за {k} дней, всегда ли {n2} рабочих построят быстрее? Рассуди.",
                   "Какой день недели был бы {date}, если бы в неделе было 8 дней?"],
                  ["What is 2+2 in binary?", "Which is longer: {n} minutes or {k} hours? Explain.", "If {n} workers build a house in {k} days, will {n2} workers always be faster? Reason about it.",
                   "What weekday would {date} be if a week had 8 days?"]),
    ("summarize", ["Перескажи коротко: «{contacts} {para}»", "{para}\n\nКратко: сколько человек и где?"],
                  ["Briefly retell: '{contacts} {para}'", "{para}\n\nIn short: how many people and where?"]),
    ("doc_qa", ["Что говорится в регламенте о хранении бэкапов {k} дней?", "Сколько дней отпуска положено по нашему положению о персонале?"],
               ["What does our policy say about keeping backups for {k} days?", "How many vacation days does our employee handbook give?"]),
]

PREFIX = {"ru": ["", "", "", "Пожалуйста, ", "Подскажи: ", "Слушай, ", "Вопрос: ", "Помоги: "], "en": ["", "", "", "Please, ", "Quick one: ", "Hey, ", "Question: ", "Help: "]}
SUFFIX = {"ru": ["", "", "", " Спасибо!", " Ответь кратко.", " Срочно."], "en": ["", "", "", " Thanks!", " Answer briefly.", " Urgent."]}


def fill(tpl, lang, rng):
    # Unit pair consistency.
    if "{u1}" in tpl or "{u2}" in tpl:
        u1, u2 = unit_slot(rng, lang)
        tpl = tpl.replace("{u1}", u1).replace("{u2}", u2)

    def rep(m):
        key = m.group(1)
        return SLOTS[key](rng, lang)

    out = re.sub(r"\{([a-zA-Z0-9]+)\}", rep, tpl)
    return out.replace("{{", "{").replace("}}", "}")


def decorate(text, lang, rng, cls):
    # No decorations on texts that start with a document or code (keeps the instruction position).
    if "\n" in text or rng.random() < 0.35:
        return text
    p, s = pick(rng, PREFIX[lang]), pick(rng, SUFFIX[lang])
    if p:
        text = p + text[0].lower() + text[1:] if lang == "ru" else p + text
    if s and not text.endswith(("числом.", "only.", "словом.", "word.")):
        text = text + s
    if rng.random() < 0.12:
        text = text.lower()
    if rng.random() < 0.12:
        text = text.rstrip("?.!")
    return text


def norm_key(s):
    s = unicodedata.normalize("NFKC", s).lower().replace("ё", "е")
    return " ".join(s.split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1]))
    args = ap.parse_args()
    out = Path(args.out)
    rng = random.Random(SEED)
    seen = set()
    rows = {"train": [], "dev": [], "test": []}
    counter = {}

    def add(split, cls, lang, text, tags):
        key = norm_key(text)
        if key in seen:
            return False
        seen.add(key)
        counter[cls] = counter.get(cls, 0) + 1
        rows[split].append({
            "id": f"router-{cls}-{counter[cls]:04d}",
            "suite": "router",
            "split": split,
            "class": cls,
            "lang": lang,
            "input": text,
            "context": None,
            "expected": None,
            "check": {"type": "exact"},
            "trap": False,
            "tags": tags,
            "route": route_of(cls),
        })
        return True

    def gen(cls, templates, n_by_split, extra_tags, crng):
        for lang in ("ru", "en"):
            tpls = templates[lang]
            idx = list(range(len(tpls)))
            crng.shuffle(idx)
            n_held = max(1, round(len(tpls) * 0.25)) if len(tpls) >= 4 else 0
            held = set(idx[:n_held])
            for split, n in n_by_split.items():
                want = n // 2
                got, tries = 0, 0
                while got < want and tries < want * 60:
                    tries += 1
                    i = crng.randrange(len(tpls))
                    if split == "train" and i in held:
                        continue
                    # dev/test: ~40 % from held-out templates.
                    if split != "train" and held and crng.random() < 0.4:
                        i = crng.choice(sorted(held))
                    text = decorate(fill(tpls[i], lang, crng), lang, crng, cls)
                    tags = [f"tpl:{cls}/{lang}/{i}", "tpl:heldout" if i in held else "tpl:seen"] + extra_tags
                    if add(split, cls, lang, text, tags):
                        got += 1

    for cls, templates in T.items():
        crng = random.Random(f"{SEED}-{cls}")
        gen(cls, templates, {"train": TRAIN_PER_CLASS, "dev": DEV_PER_CLASS, "test": TEST_PER_CLASS}, [f"gen:{cls}"], crng)

    # Hard negatives, spread over their true classes.
    hrng = random.Random(f"{SEED}-hard")
    total_w = sum(len(ru) + len(en) for _, ru, en in HARD)
    for cls, ru, en in HARD:
        w = (len(ru) + len(en)) / total_w
        split_n = {"train": max(2, round(HARD_TRAIN * w)), "dev": max(2, round(HARD_DEV * w)), "test": max(2, round(HARD_TEST * w))}
        gen(cls, {"ru": ru, "en": en}, split_n, ["hard_negative", "gen:hard"], hrng)

    out.mkdir(parents=True, exist_ok=True)
    for split, items in rows.items():
        rng.shuffle(items)
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in items:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        by_cls = {}
        for r in items:
            by_cls[r["class"]] = by_cls.get(r["class"], 0) + 1
        hard = sum(1 for r in items if "hard_negative" in r["tags"])
        held = sum(1 for r in items if "tpl:heldout" in r["tags"])
        print(f"{split}: {len(items)} rows, {len(by_cls)} classes, hard negatives {hard}, held-out templates {held}")


if __name__ == "__main__":
    main()
