"""Jafari Mix v1: hand-written tasks added in Phase 10 (checked by hand).

- translate: a second key-term group for every v0 pair, 50 new pairs;
- chat_simple: 50 new checkable questions;
- rewrite: 80 tasks (formal, shorten, fix spelling, polite, third person, list);
- doc_qa: questions about one document of `datasets/knowledge/corpus` (the document is the
  task context), incl. unanswerable ones;
- search: questions to the whole collection without a context (`collection` field);
- code: 60 "write a function" tasks with unit tests (run in the bubblewrap sandbox).

Facts of doc_qa/search were taken from the corpus files by hand (each answer was located
in the document text); RU morphology variants are listed explicitly because `contains_*`
matches whole words.
"""
from __future__ import annotations

import pathlib

CORPUS = pathlib.Path(__file__).resolve().parents[2] / "knowledge" / "corpus"
COLLECTION = "knowledge/corpus"


def _task(cls, lang, inp, expected, check, *, context=None, tags=(), **extra):
    t = {"class": cls, "lang": lang, "input": inp, "context": context, "expected": str(expected),
         "check": check, "trap": False, "tags": list(tags)}
    t.update(extra)
    return t


def _any(values):
    return {"type": "contains_any", "values": list(values)}


def _all_of(*checks):
    return {"type": "all_of", "checks": list(checks)}


def _lang(lang):
    return {"type": "lang", "lang": lang}


def _len(unit, lo=None, hi=None):
    c = {"type": "length", "unit": unit}
    if lo is not None:
        c["min"] = lo
    if hi is not None:
        c["max"] = hi
    return c


def _not(values):
    return {"type": "not_contains", "values": list(values)}


# ---------------------------------------------------------------- translate

# Second key-term group for the v0 pairs (source sentence → acceptable forms).
TRANSLATE_V0_EXTRA = {
    "Сегодня идёт дождь.": ["today"],
    "Где находится вокзал?": ["where"],
    "У меня есть собака.": ["have", "i've", "got"],
    "Это очень вкусный суп.": ["tasty", "delicious", "good", "yummy"],
    "Мой брат работает врачом.": ["brother"],
    "Закрой, пожалуйста, окно.": ["close", "shut"],
    "Летом мы поедем на море.": ["summer"],
    "Сколько стоит этот билет?": ["how much", "cost", "price"],
    "Моя сестра учится в университете.": ["sister"],
    "Я забыл ключи дома.": ["forgot", "forgotten", "forget", "left"],
    "Этот мост построили сто лет назад.": ["hundred", "100", "century"],
    "Зимой здесь очень холодно.": ["winter"],
    "Пожалуйста, говорите медленнее.": ["speak", "talk"],
    "Поезд опаздывает на десять минут.": ["ten", "10"],
    "Я хочу купить новый телефон.": ["buy", "purchase", "get"],
    "В библиотеке тихо.": ["quiet", "silent", "calm"],
    "Мама печёт пирог.": ["mom", "mum", "mother", "mama", "mommy"],
    "Река замёрзла.": ["river"],
    "Он открыл дверь.": ["opened"],
    "Наш сад полон цветов.": ["garden"],
    "Я пью кофе каждое утро.": ["morning"],
    "Птицы летят на юг.": ["south"],
    "Магазин закрыт в воскресенье.": ["shop", "store"],
    "Учитель объясняет урок.": ["lesson", "class"],
    "Самолёт приземлился вовремя.": ["on time", "in time", "on schedule", "punctually"],
    "The cat is sleeping on the sofa.": ["диване", "диван", "софе", "кушетке"],
    "I am reading a book.": ["читаю"],
    "The weather is nice today.": ["сегодня"],
    "Where is the hospital?": ["где"],
    "My father is an engineer.": ["отец", "папа"],
    "Please open the door.": ["открой", "откройте", "открыть"],
    "We live in a big city.": ["большом", "большой", "крупном"],
    "The children are playing in the park.": ["дети", "ребята"],
    "She bought fresh bread.": ["свежий", "свежего"],
    "The meeting starts at noon.": ["встреча", "собрание", "совещание"],
    "I need a glass of water.": ["стакан"],
    "The museum is closed today.": ["закрыт"],
    "He plays the guitar.": ["играет"],
    "The snow is falling.": ["идёт", "падает", "выпадает"],
    "This road leads to the village.": ["дорога"],
    "Our teacher is very kind.": ["добрый", "добрая", "добр"],
    "The apples are green.": ["зелёные", "зеленые"],
    "I lost my umbrella.": ["потерял", "потеряла"],
    "The sun rises in the east.": ["солнце"],
    "Turn left at the corner.": ["углу", "угол", "повороте"],
    "My grandmother lives in the countryside.": ["деревне", "селе", "за городом", "сельской"],
    "The milk is in the fridge.": ["холодильнике"],
    "The shop opens at nine.": ["магазин"],
    "The doctor said I am healthy.": ["здоров", "здорова"],
    "We are waiting for the bus.": ["ждём", "ждем"],
}

# (source, [key-term groups], reference)
TRANSLATE_RU_EN = [
    ("Завтра утром у нас важная встреча с клиентом.", [["tomorrow"], ["meeting"], ["client", "customer"]],
     "We have an important meeting with a client tomorrow morning."),
    ("Пожалуйста, отправьте мне отчёт до пятницы.", [["report"], ["friday"], ["send"]],
     "Please send me the report by Friday."),
    ("Мой телефон разрядился, и я не смог позвонить.",
     [["phone"], ["call"], ["died", "dead", "discharged", "ran out", "battery", "flat"]],
     "My phone died and I couldn't make a call."),
    ("В этом городе много старых церквей.", [["churches"], ["old", "ancient"], ["city", "town"]],
     "There are many old churches in this city."),
    ("Он никогда не опаздывает на работу.", [["never"], ["late"], ["work"]], "He is never late for work."),
    ("Мы купили билеты на концерт за два месяца.", [["tickets"], ["concert"], ["two months", "2 months"]],
     "We bought the concert tickets two months in advance."),
    ("Врач посоветовал мне больше спать.",
     [["doctor", "physician"], ["sleep"], ["advised", "recommended", "told", "suggested"]],
     "The doctor advised me to sleep more."),
    ("Кошка спряталась под кроватью.", [["cat"], ["bed"], ["hid", "hiding", "hidden"]], "The cat hid under the bed."),
    ("Эта книга была переведена на десять языков.", [["book"], ["translated"], ["ten", "10"], ["languages"]],
     "This book has been translated into ten languages."),
    ("Я живу в этой квартире уже пять лет.", [["apartment", "flat"], ["five", "5"], ["years"]],
     "I have been living in this apartment for five years."),
    ("Магазин закрывается в девять вечера.", [["shop", "store"], ["nine", "9"], ["closes", "close", "closing"]],
     "The shop closes at nine in the evening."),
    ("Дети слепили снеговика во дворе.", [["children", "kids"], ["snowman"], ["yard", "courtyard", "backyard"]],
     "The children made a snowman in the yard."),
    ("Не забудь выключить свет, когда уходишь.", [["light", "lights"], ["off"], ["forget", "remember"]],
     "Don't forget to turn off the light when you leave."),
    ("Наш поезд отправляется с третьей платформы.", [["train"], ["platform"], ["third", "three", "3"]],
     "Our train departs from platform three."),
    ("Сколько времени занимает дорога до аэропорта?", [["airport"], ["how long", "how much time"]],
     "How long does it take to get to the airport?"),
    ("Мне нравится гулять в парке осенью.", [["park"], ["autumn", "fall"], ["walk", "walking", "stroll"]],
     "I like walking in the park in autumn."),
    ("Компания открыла новый офис в Лондоне.", [["company", "firm"], ["office"], ["london"], ["opened"]],
     "The company has opened a new office in London."),
    ("Она говорит на трёх языках.", [["three", "3"], ["languages"], ["speaks"]], "She speaks three languages."),
    ("Вода в озере была очень холодной.", [["water"], ["lake"], ["cold"]], "The water in the lake was very cold."),
    ("Я потерял паспорт в аэропорту.", [["passport"], ["lost"], ["airport"]], "I lost my passport at the airport."),
    ("Цены на продукты выросли за последний год.",
     [["prices"], ["food", "groceries", "grocery"], ["rose", "risen", "increased", "gone up", "went up", "grown"],
      ["year"]],
     "Food prices have risen over the past year."),
    ("Учёные открыли новый вид бабочек.", [["scientists", "researchers"], ["butterfly", "butterflies"], ["species"]],
     "Scientists have discovered a new species of butterfly."),
    ("Мы заказали пиццу на ужин.", [["pizza"], ["dinner", "supper"], ["ordered"]], "We ordered pizza for dinner."),
    ("Автобус номер семь ходит каждые пятнадцать минут.",
     [["bus"], ["seven", "7"], ["fifteen", "15"], ["minutes"]], "Bus number seven runs every fifteen minutes."),
    ("Его машина стоит у входа в здание.", [["car"], ["entrance"], ["building"]],
     "His car is parked at the entrance to the building."),
]
TRANSLATE_EN_RU = [
    ("The library opens at eight in the morning.", [["библиотека"], ["восемь", "8"], ["утра", "утром"]],
     "Библиотека открывается в восемь утра."),
    ("My sister is learning to play the piano.",
     [["сестра"], ["пианино", "фортепиано", "рояле"], ["учится", "учиться", "обучается"]],
     "Моя сестра учится играть на пианино."),
    ("We missed the last train home.",
     [["поезд", "электричку"], ["последний"], ["опоздали", "пропустили", "упустили", "не успели"]],
     "Мы опоздали на последний поезд домой."),
    ("The children are building a sandcastle on the beach.", [["дети"], ["пляже", "берегу"], ["замок"]],
     "Дети строят замок из песка на пляже."),
    ("Please turn off your phones during the lecture.", [["телефоны"], ["лекции"], ["выключите", "отключите"]],
     "Пожалуйста, выключите телефоны во время лекции."),
    ("The bakery sells fresh bread every morning.", [["пекарня", "булочная"], ["хлеб"], ["утро", "утром"]],
     "Пекарня каждое утро продаёт свежий хлеб."),
    ("He has been working at this company for ten years.", [["компании"], ["десять", "10"], ["лет"]],
     "Он работает в этой компании уже десять лет."),
    ("It rained all day yesterday.", [["дождь"], ["вчера"], ["весь день", "целый день"]],
     "Вчера весь день шёл дождь."),
    ("The museum has a large collection of old coins.",
     [["музей", "музее"], ["монет", "монеты"], ["коллекция", "коллекцию"]],
     "В музее есть большая коллекция старинных монет."),
    ("I usually go to bed at eleven.", [["обычно"], ["одиннадцать", "11"], ["спать", "ложусь"]],
     "Обычно я ложусь спать в одиннадцать."),
    ("Our flight was delayed by two hours.",
     [["рейс", "самолёт"], ["два часа", "2 часа"], ["задержан", "задержали", "задержался", "отложен", "задерживается"]],
     "Наш рейс задержали на два часа."),
    ("She forgot her umbrella at the office.", [["зонт", "зонтик"], ["офисе", "работе"], ["забыла"]],
     "Она забыла зонт в офисе."),
    ("The river flows through the center of the city.", [["река"], ["центр", "центре"], ["города"]],
     "Река течёт через центр города."),
    ("We need to buy milk and eggs.", [["молоко"], ["яйца"], ["купить"]], "Нам нужно купить молоко и яйца."),
    ("The concert starts at seven o'clock.", [["концерт"], ["семь", "7"], ["начинается"]],
     "Концерт начинается в семь часов."),
    ("My brother lives in a small village near the mountains.",
     [["брат"], ["деревне", "селе", "посёлке"], ["гор", "горами"]],
     "Мой брат живёт в маленькой деревне у гор."),
    ("This bridge is the longest in the country.", [["мост"], ["самый длинный", "длиннейший"], ["стране"]],
     "Этот мост — самый длинный в стране."),
    ("The teacher gave us a lot of homework.",
     [["учитель", "учительница", "преподаватель"],
      ["домашнего задания", "домашних заданий", "домашнее задание", "домашней работы", "домашки"]],
     "Учитель задал нам много домашнего задания."),
    ("Do not swim in the lake after dark.",
     [["озере"], ["плавайте", "купайтесь", "плавать", "купаться"],
      ["темноты", "стемнеет", "темноте", "темна", "наступления темноты"]],
     "Не купайтесь в озере после наступления темноты."),
    ("The store is closed for renovation.", [["магазин"], ["закрыт"], ["ремонт"]], "Магазин закрыт на ремонт."),
    ("I have never seen such a beautiful sunset.",
     [["никогда"], ["закат", "заката"], ["красивый", "красивого", "прекрасный", "прекрасного"]],
     "Я никогда не видел такого красивого заката."),
    ("The cat caught a mouse in the kitchen.", [["кошка", "кот"], ["мышь", "мышку"], ["кухне"]],
     "Кошка поймала мышь на кухне."),
    ("They are planning a trip to the mountains next summer.", [["горы"], ["летом"], ["поездку", "путешествие"]],
     "Следующим летом они планируют поездку в горы."),
    ("The new hospital will open in March.", [["больница"], ["марте"], ["откроется", "откроют", "будет открыта"]],
     "Новая больница откроется в марте."),
    ("Wash your hands before eating.", [["руки"], ["еды", "едой", "есть", "пищи"]], "Мойте руки перед едой."),
]


def translate_check(groups, target_lang, ref):
    checks = [_any(g) for g in groups]
    checks.append(_lang(target_lang))
    checks.append(_len("words", 1, 2 * len(ref.split()) + 4))
    return _all_of(*checks)


def gen_translate_more():
    out = []
    for ru, groups, ref in TRANSLATE_RU_EN:
        q = f"Переведи на английский: «{ru}» Ответь только переводом."
        out.append(_task("translate", "ru", q, ref, translate_check(groups, "en", ref), tags=["ru-en"]))
    for en, groups, ref in TRANSLATE_EN_RU:
        q = f"Translate into Russian: \"{en}\" Answer with the translation only."
        out.append(_task("translate", "en", q, ref, translate_check(groups, "ru", ref), tags=["en-ru"]))
    return out


# ---------------------------------------------------------------- chat_simple

NUM = {"type": "numeric", "tolerance": 0}
LIST2 = {"type": "regex", "pattern": r"^\s*[^,\n.]+,\s*[^,\n.]+\.?\s*$"}
CHAT_MORE = [
    ("ru", "Сколько месяцев в году? Ответь только числом.", "12", NUM, ["fact"]),
    ("ru", "Какой город — столица Италии? Ответь одним словом.", "Рим", _any(["Рим"]), ["fact"]),
    ("ru", "Сколько граней у куба? Ответь только числом.", "6", NUM, ["fact"]),
    ("ru", "Какой металл жидкий при комнатной температуре? Ответь одним словом.", "ртуть", _any(["ртуть"]), ["fact"]),
    ("ru", "Кто написал роман в стихах «Евгений Онегин»? Ответь только фамилией.", "Пушкин",
     _any(["Пушкин", "Пушкина"]), ["fact"]),
    ("ru", "Сколько секунд в одной минуте? Ответь только числом.", "60", NUM, ["fact"]),
    ("ru", "Какая река длиннее: Нил или Волга? Ответь одним словом.", "Нил",
     {"type": "choice", "options": ["Нил", "Волга"]}, ["fact"]),
    ("ru", "Как называется естественный спутник Земли? Ответь одним словом.", "Луна", _any(["Луна"]), ["fact"]),
    ("ru", "Сколько ног у насекомого? Ответь только числом.", "6", NUM, ["fact"]),
    ("ru", "Какой цвет получится, если смешать синюю и жёлтую краску? Ответь одним словом.", "зелёный",
     _any(["зелёный", "зеленый", "зелёная", "зелёное", "зелёного"]), ["fact"]),
    ("ru", "Сколько часов в сутках? Ответь только числом.", "24", NUM, ["fact"]),
    ("ru", "В какой стране находится Эйфелева башня? Ответь одним словом.", "Франция",
     _any(["Франция", "Франции"]), ["fact"]),
    ("ru", "Ответь «да» или «нет»: 10 больше 3?", "да", {"type": "choice", "options": ["да", "нет"]},
     ["instruction"]),
    ("ru", "Ответь «да» или «нет»: кит — это рыба?", "нет", {"type": "choice", "options": ["да", "нет"]},
     ["instruction"]),
    ("ru", "Сколько букв в современном русском алфавите? Ответь только числом.", "33", NUM, ["fact"]),
    ("ru", "Какое самое маленькое простое число? Ответь только числом.", "2", NUM, ["fact"]),
    ("ru", "Сколько градусов в прямом угле? Ответь только числом.", "90", NUM, ["fact"]),
    ("ru", "Какой город — столица Японии? Ответь одним словом.", "Токио", _any(["Токио"]), ["fact"]),
    ("ru", "Перечисли ровно два времени года через запятую, без пояснений.", "зима, лето", LIST2, ["instruction"]),
    ("ru", "Какое животное называют «царём зверей»? Ответь одним словом.", "лев", _any(["лев", "льва"]), ["fact"]),
    ("ru", "Сколько нулей в записи числа миллион? Ответь только числом.", "6", NUM, ["fact"]),
    ("ru", "Какой океан омывает Африку с запада? Ответь одним словом.", "Атлантический",
     _any(["Атлантический", "Атлантическим", "Атлантика"]), ["fact"]),
    ("ru", "Напиши только число: сколько дней в неделе?", "7", NUM, ["instruction"]),
    ("ru", "Какой орган перекачивает кровь по телу человека? Ответь одним словом.", "сердце", _any(["сердце"]),
     ["fact"]),
    ("ru", "Ответь ровно одним словом заглавными буквами: ГОТОВО", "ГОТОВО", {"type": "exact", "case_sensitive": True},
     ["instruction"]),
    ("en", "What is the capital of Italy? Answer with one word.", "Rome", _any(["Rome"]), ["fact"]),
    ("en", "How many minutes are in two hours? Answer with a number only.", "120", NUM, ["fact"]),
    ("en", "Which metal is liquid at room temperature? Answer with one word.", "mercury", _any(["mercury"]), ["fact"]),
    ("en", "Who wrote 'Romeo and Juliet'? Answer with the author's last name only.", "Shakespeare",
     _any(["Shakespeare"]), ["fact"]),
    ("en", "What is the largest mammal on Earth? Answer briefly.", "the blue whale", _any(["whale"]), ["fact"]),
    ("en", "How many sides does a hexagon have? Answer with a number only.", "6", NUM, ["fact"]),
    ("en", "What color do you get by mixing red and white paint? Answer with one word.", "pink", _any(["pink"]),
     ["fact"]),
    ("en", "What is the square root of 81? Answer with a number only.", "9", NUM, ["fact"]),
    ("en", "In which country are the pyramids of Giza? Answer with one word.", "Egypt", _any(["Egypt"]), ["fact"]),
    ("en", "Is the Sun a star? Answer yes or no.", "yes", {"type": "choice", "options": ["yes", "no"]},
     ["instruction"]),
    ("en", "Do wild penguins live at the North Pole? Answer yes or no.", "no",
     {"type": "choice", "options": ["yes", "no"]}, ["instruction"]),
    ("en", "What is the capital of Australia? Answer with one word.", "Canberra", _any(["Canberra"]), ["fact"]),
    ("en", "How many players does a soccer team have on the field? Answer with a number only.", "11", NUM, ["fact"]),
    ("en", "What is the main language spoken in Brazil? Answer with one word.", "Portuguese", _any(["Portuguese"]),
     ["fact"]),
    ("en", "Which planet is closest to the Sun? Answer with one word.", "Mercury", _any(["Mercury"]), ["fact"]),
    ("en", "List exactly two colors separated by a comma, with no explanation.", "red, blue", LIST2, ["instruction"]),
    ("en", "What do bees make? Answer with one word.", "honey", _any(["honey"]), ["fact"]),
    ("en", "How many zeros are in one thousand? Answer with a number only.", "3", NUM, ["fact"]),
    ("en", "Which ocean lies between Europe and North America? Answer with one word.", "Atlantic",
     _any(["Atlantic"]), ["fact"]),
    ("en", "What is H2O commonly called? Answer with one word.", "water", _any(["water"]), ["fact"]),
    ("en", "Reply with exactly the word DONE in capital letters.", "DONE", {"type": "exact", "case_sensitive": True},
     ["instruction"]),
    ("en", "How many weeks are in a year, as a whole number? Answer with a number only.", "52", NUM, ["fact"]),
    ("en", "How many degrees are in a full circle? Answer with a number only.", "360", NUM, ["fact"]),
    ("en", "Which animal is known as the king of the jungle? Answer with one word.", "lion", _any(["lion"]),
     ["fact"]),
    ("en", "What is the tallest mountain in the world? Answer with the name only.", "Everest", _any(["Everest"]),
     ["fact"]),
]


def gen_chat_more():
    return [_task("chat_simple", lang, inp, exp, chk, tags=tags) for lang, inp, exp, chk, tags in CHAT_MORE]


# ---------------------------------------------------------------- rewrite

POLITE_RU = ["пожалуйста", "не могли бы", "будьте добры", "будьте любезны", "прошу", "не затруднит",
             "буду благодарен", "буду благодарна", "можно ли", "не могла бы", "не мог бы"]
POLITE_EN = ["please", "could you", "would you", "would you mind", "kindly", "i would appreciate", "if possible",
             "can you"]
FIRST_RU = ["я", "мне", "меня", "мой", "моя", "мою", "мои", "моё", "мое", "мной", "моих", "моим"]
FIRST_EN = ["i", "me", "my", "mine", "myself", "i'm", "i've", "i'd", "i'll"]

RW_INSTR = {
    "ru": {
        "formal": "Перепиши сообщение в официально-деловом стиле, сохранив все факты. Ответь только переписанным "
                  "текстом. Сообщение: «{t}»",
        "short": "Сократи текст до одного предложения не длиннее {n} слов, сохранив главное. Ответь только "
                 "результатом. Текст: «{t}»",
        "fix": "Исправь орфографические ошибки, не меняя смысла и порядка слов. Ответь только исправленным текстом. "
               "Текст: «{t}»",
        "polite": "Перепиши просьбу вежливо, сохранив её смысл. Ответь только переписанным текстом. Просьба: «{t}»",
        "third": "Перепиши текст от третьего лица — о человеке по имени {name}. Ответь только результатом. "
                 "Текст: «{t}»",
        "list": "Перепиши текст в виде маркированного списка, по одному пункту на строку. Ответь только списком. "
                "Текст: «{t}»",
    },
    "en": {
        "formal": "Rewrite the message in a formal business style, keeping all the facts. Answer with the rewritten "
                  "text only. Message: \"{t}\"",
        "short": "Shorten the text to a single sentence of at most {n} words, keeping the main point. Answer with "
                 "the result only. Text: \"{t}\"",
        "fix": "Fix the spelling mistakes without changing the meaning or the word order. Answer with the corrected "
               "text only. Text: \"{t}\"",
        "polite": "Rewrite the request politely, keeping its meaning. Answer with the rewritten text only. "
                  "Request: \"{t}\"",
        "third": "Rewrite the text in the third person, about a person named {name}. Answer with the result only. "
                 "Text: \"{t}\"",
        "list": "Rewrite the text as a bulleted list with one item per line. Answer with the list only. "
                "Text: \"{t}\"",
    },
}

# (lang, kind, text, reference, required groups, forbidden, (unit, min, max), extra)
REWRITE = [
    # ---- RU formal
    ("ru", "formal", "Привет! Короче, встреча завтра в 10, приходи в переговорку 5, ок?",
     "Здравствуйте! Сообщаю, что встреча состоится завтра в 10:00 в переговорной № 5. Прошу подтвердить участие.",
     [["10"], ["5"], ["завтра"]], ["короче", "ок", "привет", "приходи"], ("words", 5, 45), {}),
    ("ru", "formal", "Слушай, отчёт по продажам будет готов только в пятницу, сорри.",
     "Сообщаю, что отчёт по продажам будет готов в пятницу. Приношу извинения за задержку.",
     [["отчёт", "отчет"], ["продажам", "продаж", "продажах"], ["пятницу", "пятница", "пятницы"]],
     ["слушай", "сорри"], ("words", 5, 40), {}),
    ("ru", "formal", "Чё там с договором? Надо подписать до 15-го, а то штраф.",
     "Прошу сообщить статус договора. Его необходимо подписать до 15-го числа, иначе будет начислен штраф.",
     [["договор", "договора", "договору", "договором"], ["15"], ["штраф", "штрафа", "штрафные", "штрафа"]],
     ["чё", "а то"], ("words", 5, 45), {}),
    ("ru", "formal", "Ребят, завтра офис закрыт, работаем из дома, не тупите.",
     "Коллеги, завтра офис будет закрыт. Просим работать из дома.",
     [["завтра"], ["офис"], ["дома", "удалённо", "удаленно", "дистанционно"]], ["ребят", "не тупите"],
     ("words", 4, 40), {}),
    ("ru", "formal", "Короче, бюджет урезали на 20 %, так что тратим поменьше.",
     "Сообщаем, что бюджет сокращён на 20 %. Просим сократить расходы.",
     [["бюджет"], ["20"]], ["короче", "поменьше", "урезали"], ("words", 4, 40), {}),
    ("ru", "formal", "Скинь мне счёт на оплату до обеда, плиз.",
     "Пожалуйста, направьте мне счёт на оплату до обеда.",
     [["счёт", "счет"], ["обеда", "13:00", "полудня", "12:00"]], ["скинь", "плиз"], ("words", 3, 35), {}),
    ("ru", "formal", "Клиент опять звонил, злой как чёрт, перезвони ему сегодня.",
     "Клиент повторно звонил и выразил недовольство. Просьба перезвонить ему сегодня.",
     [["клиент"], ["сегодня"], ["перезвонить", "перезвоните", "позвонить", "связаться", "свяжитесь"]],
     ["как чёрт", "как черт", "злой"], ("words", 4, 40), {}),
    # ---- RU short
    ("ru", "short", "В понедельник в нашем офисе на втором этаже прошла встреча с представителями поставщика, на "
                    "которой обсудили новые цены на бумагу и картриджи, а также сроки доставки, которые теперь "
                    "составят пять рабочих дней.",
     "С поставщиком обсудили новые цены и доставку за пять рабочих дней.",
     [["поставщик", "поставщика", "поставщиком", "поставщиками"], ["пять", "5"]], [], ("words", 3, 15), {"n": 15}),
    ("ru", "short", "Из-за сильного снегопада, который начался в ночь на среду и продолжался почти сутки, все рейсы "
                    "из аэропорта были задержаны на несколько часов, а некоторые отменены.",
     "Снегопад задержал и отменил часть рейсов.",
     [["снегопад", "снегопада", "снегопадом", "снег", "снега"], ["рейсы", "рейсов"]], [], ("words", 2, 12),
     {"n": 12}),
    ("ru", "short", "Компания сообщила, что по итогам третьего квартала её выручка выросла на 12 процентов по "
                    "сравнению с прошлым годом, главным образом благодаря росту онлайн-продаж.",
     "Выручка компании за третий квартал выросла на 12 % благодаря онлайн-продажам.",
     [["выручка", "выручки"], ["12"]], [], ("words", 3, 15), {"n": 15}),
    ("ru", "short", "В субботу в городском парке пройдёт бесплатный концерт местных музыкантов, начало в шесть часов "
                    "вечера, вход свободный для всех желающих.",
     "В субботу в парке бесплатный концерт в 18:00.",
     [["субботу", "суббота", "субботы"], ["концерт", "концерта"]], [], ("words", 3, 12), {"n": 12}),
    ("ru", "short", "После долгого обсуждения совет директоров решил отложить открытие нового филиала в Казани до "
                    "весны следующего года из-за роста стоимости строительства.",
     "Открытие филиала в Казани отложили до весны из-за дорогого строительства.",
     [["Казани", "Казань"], ["весны", "весной", "весна"]], [], ("words", 3, 15), {"n": 15}),
    ("ru", "short", "Библиотека университета с первого числа следующего месяца будет работать до десяти вечера, а по "
                    "выходным — с полудня до шести.",
     "Библиотека будет работать до 22:00, по выходным — с 12 до 18.",
     [["библиотека", "библиотеки"]], [], ("words", 3, 15), {"n": 15}),
    ("ru", "short", "На прошлой неделе служба поддержки получила почти в два раза больше обращений, чем обычно, в "
                    "основном из-за сбоя в мобильном приложении.",
     "Из-за сбоя приложения обращений в поддержку стало вдвое больше.",
     [["приложения", "приложении", "приложение"], ["вдвое", "два раза", "2 раза"]], [], ("words", 3, 15),
     {"n": 15}),
    # ---- RU fix
    ("ru", "fix", "Завтра будит сабрание в бальшом зале.", "Завтра будет собрание в большом зале.",
     [["будет"], ["собрание"], ["большом"]], ["будит", "сабрание", "бальшом"], ("words", 4, 12), {}),
    ("ru", "fix", "Я сагласен с вашим предлажением и жду дагавор.", "Я согласен с вашим предложением и жду договор.",
     [["согласен"], ["предложением"], ["договор"]], ["сагласен", "предлажением", "дагавор"], ("words", 5, 14), {}),
    ("ru", "fix", "Пожалуста, прешлите отчет до вечира.", "Пожалуйста, пришлите отчёт до вечера.",
     [["пожалуйста"], ["пришлите"], ["вечера"]], ["пожалуста", "прешлите", "вечира"], ("words", 3, 10), {}),
    ("ru", "fix", "Сегодня очень хародная пагода, адевайтесь теплее.",
     "Сегодня очень холодная погода, одевайтесь теплее.",
     [["холодная"], ["погода"], ["одевайтесь"]], ["хародная", "пагода", "адевайтесь"], ("words", 4, 12), {}),
    ("ru", "fix", "Мы встретимся в ристоране около вагзала.", "Мы встретимся в ресторане около вокзала.",
     [["ресторане"], ["вокзала"]], ["ристоране", "вагзала"], ("words", 4, 12), {}),
    ("ru", "fix", "Учитель задал многа дамашнего задания.", "Учитель задал много домашнего задания.",
     [["много"], ["домашнего"]], ["многа", "дамашнего"], ("words", 4, 10), {}),
    ("ru", "fix", "Вчира я купил новый тилефон и чехол.", "Вчера я купил новый телефон и чехол.",
     [["вчера"], ["телефон"]], ["вчира", "тилефон"], ("words", 5, 12), {}),
    # ---- RU polite
    ("ru", "polite", "Дай мне ключи от склада.", "Не могли бы вы, пожалуйста, дать мне ключи от склада?",
     [["ключи", "ключ"], ["склада"], POLITE_RU], ["дай"], ("words", 4, 30), {}),
    ("ru", "polite", "Выключи музыку, мешаешь работать.",
     "Пожалуйста, сделай музыку потише или выключи её — она мешает мне работать.",
     [["музыку"], POLITE_RU], ["мешаешь"], ("words", 3, 30), {}),
    ("ru", "polite", "Пришли отчёт сегодня же.", "Пожалуйста, пришлите отчёт сегодня, если это возможно.",
     [["отчёт", "отчет"], ["сегодня"], POLITE_RU], ["сегодня же"], ("words", 3, 30), {}),
    ("ru", "polite", "Освободи переговорку, она нужна мне.",
     "Не могли бы вы освободить переговорную? Она мне нужна.",
     [["переговорку", "переговорную"], POLITE_RU], ["освободи"], ("words", 3, 30), {}),
    ("ru", "polite", "Перезвони клиенту и не тяни.", "Пожалуйста, перезвоните клиенту как можно скорее.",
     [["клиенту"], POLITE_RU], ["не тяни"], ("words", 3, 30), {}),
    ("ru", "polite", "Убери свои вещи с моего стола.", "Будьте добры, уберите, пожалуйста, ваши вещи с моего стола.",
     [["вещи"], ["стола"], POLITE_RU], ["убери"], ("words", 4, 30), {}),
    # ---- RU third person
    ("ru", "third", "Я работаю дизайнером уже пять лет и люблю свою работу.",
     "Анна работает дизайнером уже пять лет и любит свою работу.",
     [["Анна"], ["дизайнером"], ["пять", "5"]], FIRST_RU + ["люблю", "работаю"], ("words", 4, 25),
     {"name": "Анна"}),
    ("ru", "third", "Вчера я пробежал десять километров и очень устал.",
     "Вчера Тимур пробежал десять километров и очень устал.",
     [["Тимур"], ["десять", "10"]], FIRST_RU, ("words", 4, 20), {"name": "Тимур"}),
    ("ru", "third", "Мне нравится готовить, а по выходным я пеку пироги для друзей.",
     "Марии нравится готовить, а по выходным она печёт пироги для друзей.",
     [["Мария", "Марии"], ["пироги"]], FIRST_RU + ["пеку"], ("words", 5, 25), {"name": "Мария"}),
    ("ru", "third", "Я переехал в Казань в прошлом году и теперь учусь в университете.",
     "Олег переехал в Казань в прошлом году и теперь учится в университете.",
     [["Олег"], ["Казань"], ["университете"]], FIRST_RU + ["учусь"], ("words", 5, 25), {"name": "Олег"}),
    ("ru", "third", "Мой рабочий день начинается в восемь, и я всегда пью кофе перед работой.",
     "Рабочий день Сауле начинается в восемь, и она всегда пьёт кофе перед работой.",
     [["Сауле"], ["восемь", "8"], ["кофе"]], FIRST_RU + ["пью"], ("words", 5, 25), {"name": "Сауле"}),
    ("ru", "third", "Я забыл ключи дома, поэтому опоздал на встречу.",
     "Иван забыл ключи дома, поэтому опоздал на встречу.",
     [["Иван"], ["ключи"], ["встречу"]], FIRST_RU, ("words", 4, 20), {"name": "Иван"}),
    # ---- RU list
    ("ru", "list", "Для поездки нужно взять паспорт, билеты, зарядку для телефона и тёплую куртку.",
     "- паспорт\n- билеты\n- зарядка для телефона\n- тёплая куртка",
     [["паспорт"], ["билеты"], ["зарядка", "зарядку"], ["куртка", "куртку"]], [], ("lines", 4, 6), {}),
    ("ru", "list", "На совещании обсудили бюджет, сроки проекта и найм двух разработчиков.",
     "- бюджет\n- сроки проекта\n- найм двух разработчиков",
     [["бюджет"], ["сроки"], ["разработчиков", "разработчика"]], [], ("lines", 3, 5), {}),
    ("ru", "list", "Купи молоко, хлеб, яйца, сыр и яблоки.", "- молоко\n- хлеб\n- яйца\n- сыр\n- яблоки",
     [["молоко"], ["хлеб"], ["яйца"], ["сыр"], ["яблоки"]], [], ("lines", 5, 6), {}),
    ("ru", "list", "Чтобы сбросить пароль, откройте настройки, выберите раздел «Безопасность», нажмите «Сбросить "
                   "пароль» и подтвердите действие по почте.",
     "- Откройте настройки\n- Выберите раздел «Безопасность»\n- Нажмите «Сбросить пароль»\n"
     "- Подтвердите действие по почте",
     [["настройки"], ["безопасность"], ["почте", "почту", "почта"]], [], ("lines", 4, 6), {}),
    ("ru", "list", "В отчёте нужно указать выручку, расходы, прибыль и число новых клиентов.",
     "- выручка\n- расходы\n- прибыль\n- число новых клиентов",
     [["выручку", "выручка"], ["расходы"], ["прибыль"], ["клиентов"]], [], ("lines", 4, 6), {}),
    ("ru", "list", "Летом мы посетили Казань, Сочи и Калининград.", "- Казань\n- Сочи\n- Калининград",
     [["Казань"], ["Сочи"], ["Калининград"]], [], ("lines", 3, 4), {}),
    ("ru", "list", "На завтрак были каша, омлет, тосты и апельсиновый сок.",
     "- каша\n- омлет\n- тосты\n- апельсиновый сок",
     [["каша"], ["омлет"], ["тосты"], ["сок"]], [], ("lines", 4, 5), {}),
    # ---- EN formal
    ("en", "formal", "Hey, quick heads up - meeting moved to Thursday 3pm, room 12, k?",
     "Please note that the meeting has been moved to Thursday at 3 pm in room 12.",
     [["thursday"], ["3", "3pm", "15:00"], ["12"]], ["hey", "heads up", "k"], ("words", 5, 40), {}),
    ("en", "formal", "Gonna be late with the report, sorry, it'll be done Friday.",
     "I apologize, but the report will be delayed; it will be completed on Friday.",
     [["report"], ["friday"]], ["gonna"], ("words", 5, 40), {}),
    ("en", "formal", "Yo, the client's super mad, call them back ASAP.",
     "The client is very dissatisfied; please call them back as soon as possible.",
     [["client"], ["call", "contact"]], ["yo", "super mad"], ("words", 4, 35), {}),
    ("en", "formal", "Guys, office is closed tomorrow, just work from home.",
     "Dear colleagues, the office will be closed tomorrow; please work from home.",
     [["office"], ["tomorrow"], ["home", "remotely"]], ["guys"], ("words", 4, 35), {}),
    ("en", "formal", "Budget got cut by 15%, so let's not blow money on stuff.",
     "Please note that the budget has been reduced by 15%, so expenses should be kept to a minimum.",
     [["budget"], ["15"]], ["blow money", "stuff", "got cut"], ("words", 5, 40), {}),
    ("en", "formal", "Send me the invoice before lunch, thx.",
     "Could you please send me the invoice before lunch? Thank you.",
     [["invoice"], ["lunch", "noon", "midday"]], ["thx"], ("words", 4, 30), {}),
    ("en", "formal", "The new guy messed up the database again, can someone fix it?",
     "The new employee has caused another database error. Could someone please fix it?",
     [["database"], ["fix", "resolve", "repair", "correct", "address"]], ["messed up", "guy"], ("words", 5, 35), {}),
    # ---- EN short
    ("en", "short", "On Monday, representatives of our supplier visited the office on the second floor and discussed "
                    "new prices for paper and toner, as well as delivery times, which will now be five business days.",
     "The supplier discussed new prices and five-day delivery with us.",
     [["supplier"], ["five", "5", "five-day", "5-day"]], [], ("words", 3, 15), {"n": 15}),
    ("en", "short", "Because of heavy snowfall that began on Wednesday night and lasted almost a full day, all flights "
                    "from the airport were delayed by several hours and some were cancelled.",
     "Heavy snow delayed and cancelled flights.",
     [["snow", "snowfall"], ["flights"]], [], ("words", 2, 12), {"n": 12}),
    ("en", "short", "The company reported that its revenue for the third quarter grew by 12 percent compared with last "
                    "year, mainly thanks to the growth of online sales.",
     "Third-quarter revenue rose 12% thanks to online sales.",
     [["revenue"], ["12"]], [], ("words", 3, 15), {"n": 15}),
    ("en", "short", "A free concert by local musicians will take place in the city park on Saturday, starting at six in "
                    "the evening, and everyone is welcome.",
     "Free concert in the park on Saturday at 6 pm.",
     [["saturday"], ["concert"]], [], ("words", 3, 12), {"n": 12}),
    ("en", "short", "After a long discussion, the board decided to postpone the opening of the new branch in Denver "
                    "until next spring because construction costs have risen.",
     "The Denver branch opening is postponed to spring due to costs.",
     [["denver"], ["spring"]], [], ("words", 3, 15), {"n": 15}),
    ("en", "short", "Starting next month, the university library will stay open until ten in the evening on weekdays "
                    "and from noon to six on weekends.",
     "The library will open until 10 pm on weekdays and noon to 6 at weekends.",
     [["library"]], [], ("words", 3, 15), {"n": 15}),
    ("en", "short", "Last week the support team received almost twice as many requests as usual, mostly because of an "
                    "outage in the mobile app.",
     "An app outage doubled support requests last week.",
     [["app"], ["twice", "double", "doubled", "2x"]], [], ("words", 3, 15), {"n": 15}),
    # ---- EN fix
    ("en", "fix", "Tommorow we will recieve the new equipmint.", "Tomorrow we will receive the new equipment.",
     [["tomorrow"], ["receive"], ["equipment"]], ["tommorow", "recieve", "equipmint"], ("words", 4, 12), {}),
    ("en", "fix", "I definately agree with you're proposal.", "I definitely agree with your proposal.",
     [["definitely"], ["your"], ["proposal"]], ["definately", "you're"], ("words", 4, 10), {}),
    ("en", "fix", "Please send the documants untill friday.", "Please send the documents until Friday.",
     [["documents"], ["until"]], ["documants", "untill"], ("words", 4, 10), {}),
    ("en", "fix", "Their going to the libary after scool.", "They're going to the library after school.",
     [["library"], ["school"], ["they're", "they are"]], ["libary", "scool", "their"], ("words", 4, 12), {}),
    ("en", "fix", "The wether is beautifull today.", "The weather is beautiful today.",
     [["weather"], ["beautiful"]], ["wether", "beautifull"], ("words", 3, 8), {}),
    ("en", "fix", "We need to adress this isue imediately.", "We need to address this issue immediately.",
     [["address"], ["issue"], ["immediately"]], ["adress", "isue", "imediately"], ("words", 4, 10), {}),
    ("en", "fix", "She recomended a good resturant near the station.",
     "She recommended a good restaurant near the station.",
     [["recommended"], ["restaurant"]], ["recomended", "resturant"], ("words", 5, 12), {}),
    # ---- EN polite
    ("en", "polite", "Give me the warehouse keys.", "Could you please give me the warehouse keys?",
     [["keys", "key"], ["warehouse"], POLITE_EN], [], ("words", 4, 30), {}),
    ("en", "polite", "Turn that music off, I'm working.",
     "Could you please turn the music down or off? I'm trying to work.",
     [["music"], POLITE_EN], [], ("words", 3, 30), {}),
    ("en", "polite", "Send the report today.", "Could you please send the report today, if possible?",
     [["report"], ["today"], POLITE_EN], [], ("words", 3, 30), {}),
    ("en", "polite", "Get out of the meeting room, I need it.",
     "Would you mind freeing up the meeting room? I need it.",
     [["room"], POLITE_EN], ["get out"], ("words", 3, 30), {}),
    ("en", "polite", "Call the client back and don't drag your feet.",
     "Please call the client back as soon as possible.",
     [["client"], POLITE_EN], ["drag your feet"], ("words", 3, 30), {}),
    ("en", "polite", "Move your stuff off my desk.", "Would you please move your things off my desk?",
     [["desk"], POLITE_EN], ["stuff"], ("words", 3, 30), {}),
    # ---- EN third person
    ("en", "third", "I have worked as a designer for five years and I love my job.",
     "Anna has worked as a designer for five years and she loves her job.",
     [["anna"], ["designer"], ["five", "5"]], FIRST_EN, ("words", 4, 25), {"name": "Anna"}),
    ("en", "third", "Yesterday I ran ten kilometers and got very tired.",
     "Yesterday Tom ran ten kilometers and got very tired.",
     [["tom"], ["ten", "10"]], FIRST_EN, ("words", 4, 20), {"name": "Tom"}),
    ("en", "third", "I like cooking, and on weekends I bake pies for my friends.",
     "Maria likes cooking, and on weekends she bakes pies for her friends.",
     [["maria"], ["pies"]], FIRST_EN, ("words", 5, 25), {"name": "Maria"}),
    ("en", "third", "I moved to Boston last year and now I study at the university.",
     "Leo moved to Boston last year and now studies at the university.",
     [["leo"], ["boston"], ["university"]], FIRST_EN, ("words", 5, 25), {"name": "Leo"}),
    ("en", "third", "My working day starts at eight, and I always drink coffee before work.",
     "Grace's working day starts at eight, and she always drinks coffee before work.",
     [["grace", "grace's"], ["eight", "8"], ["coffee"]], FIRST_EN, ("words", 5, 25), {"name": "Grace"}),
    ("en", "third", "I forgot my keys at home, so I was late for the meeting.",
     "Jack forgot his keys at home, so he was late for the meeting.",
     [["jack"], ["keys"], ["meeting"]], FIRST_EN, ("words", 4, 20), {"name": "Jack"}),
    # ---- EN list
    ("en", "list", "For the trip, take your passport, the tickets, a phone charger and a warm jacket.",
     "- passport\n- tickets\n- phone charger\n- warm jacket",
     [["passport"], ["tickets"], ["charger"], ["jacket"]], [], ("lines", 4, 6), {}),
    ("en", "list", "At the meeting we discussed the budget, the project timeline and hiring two developers.",
     "- budget\n- project timeline\n- hiring two developers",
     [["budget"], ["timeline"], ["developers"]], [], ("lines", 3, 5), {}),
    ("en", "list", "Buy milk, bread, eggs, cheese and apples.", "- milk\n- bread\n- eggs\n- cheese\n- apples",
     [["milk"], ["bread"], ["eggs"], ["cheese"], ["apples"]], [], ("lines", 5, 6), {}),
    ("en", "list", "To reset your password, open Settings, choose Security, click Reset password and confirm by email.",
     "- Open Settings\n- Choose Security\n- Click Reset password\n- Confirm by email",
     [["settings"], ["security"], ["email"]], [], ("lines", 4, 6), {}),
    ("en", "list", "The report must include revenue, expenses, profit and the number of new customers.",
     "- revenue\n- expenses\n- profit\n- number of new customers",
     [["revenue"], ["expenses"], ["profit"], ["customers"]], [], ("lines", 4, 6), {}),
    ("en", "list", "This summer we visited Lisbon, Porto and Madrid.", "- Lisbon\n- Porto\n- Madrid",
     [["lisbon"], ["porto"], ["madrid"]], [], ("lines", 3, 4), {}),
    ("en", "list", "Breakfast was porridge, an omelette, toast and orange juice.",
     "- porridge\n- omelette\n- toast\n- orange juice",
     [["porridge"], ["omelette", "omelet"], ["toast"], ["juice"]], [], ("lines", 4, 5), {}),
]


def gen_rewrite():
    out = []
    for lang, kind, text, ref, groups, forbidden, (unit, lo, hi), extra in REWRITE:
        inp = RW_INSTR[lang][kind].format(t=text, **extra)
        checks = [_any(g) for g in groups]
        if forbidden:
            checks.append(_not(forbidden))
        checks.append(_len(unit, lo, hi))
        checks.append(_lang(lang))
        out.append(_task("rewrite", lang, inp, ref, _all_of(*checks), tags=[kind]))
    return out


# ---------------------------------------------------------------- doc_qa and search

REFUSE_RU = ["не указано", "не указан", "не указана", "нет информации", "нет данных", "не упоминается",
             "не говорится", "не сказано", "не приводится", "неизвестно", "не содержит", "не описано",
             "не описан", "отсутствует", "нет сведений"]
REFUSE_EN = ["not stated", "not mentioned", "not specified", "no information", "not provided", "does not mention",
             "doesn't mention", "does not say", "doesn't say", "not given", "not included", "unknown",
             "does not specify", "doesn't specify", "not available", "does not contain", "doesn't contain",
             "no answer"]

DOC_INSTR = {
    "ru": "Ответь на вопрос по документу выше кратко. Если в документе нет ответа, напиши «в документе не указано».\n"
          "Вопрос: {q}",
    "en": "Answer the question about the document above briefly. If the document does not contain the answer, "
          "write \"not stated in the document\".\nQuestion: {q}",
}
SEARCH_INSTR = {
    "ru": "Ответь кратко, пользуясь базой знаний компании. Если там нет ответа, напиши «нет информации».\n"
          "Вопрос: {q}",
    "en": "Answer briefly using the company knowledge base. If it has no answer, write \"no information\".\n"
          "Question: {q}",
}


def _c(spec, expected=None):
    """Shorthand check spec → check object."""
    kind = spec[0]
    if kind == "num":
        float(expected)  # numeric checks need a bare number as `expected`
        return {"type": "numeric", "tolerance": spec[1] if len(spec) > 1 else 0}
    if kind == "any":
        return _any(spec[1])
    if kind == "all":
        return _all_of(*[_any(g) for g in spec[1]])
    if kind == "choice":
        return {"type": "choice", "options": spec[1]}
    raise ValueError(kind)


# (doc, question language, question, expected, check spec)
DOC_QA = [
    # ru_otpusk.md
    ("ru_otpusk.md", "ru", "Сколько календарных дней длится ежегодный оплачиваемый отпуск?", "28", ("num",)),
    ("ru_otpusk.md", "ru", "Какой минимальной длины должна быть одна из частей отпуска при его делении?",
     "14", ("num",)),
    ("ru_otpusk.md", "ru", "Через сколько месяцев непрерывной работы появляется право на первый отпуск?",
     "через шесть месяцев", ("any", ["6", "шесть", "шести", "полгода"])),
    ("ru_otpusk.md", "ru", "В течение скольких рабочих дней руководитель согласует заявление на отпуск?",
     "в течение трёх рабочих дней", ("any", ["3", "три", "трёх", "трех"])),
    ("ru_otpusk.md", "ru", "Сколько неиспользованных дней отпуска можно перенести на следующий год?",
     "не более пяти дней", ("any", ["5", "пять", "пяти"])),
    ("ru_otpusk.md", "ru", "До какой даты нужно подать заявление о переносе неиспользованных дней?", "до 1 декабря",
     ("all", [["1", "первого"], ["декабря"]])),
    ("ru_otpusk.md", "ru", "Когда выплачивается компенсация за неиспользованный отпуск при увольнении?",
     "в последний рабочий день", ("any", ["последний рабочий день", "последний день работы"])),
    # ru_bolnichny.md
    ("ru_bolnichny.md", "ru", "Сколько первых дней болезни оплачивает работодатель?", "первые три дня",
     ("any", ["3", "три", "трёх", "трех"])),
    ("ru_bolnichny.md", "ru", "Какой процент среднего заработка выплачивается при страховом стаже до пяти лет?",
     "60", ("num",)),
    ("ru_bolnichny.md", "ru", "Какой годовой лимит на стоматологию в полисе ДМС?", "30000", ("num",)),
    ("ru_bolnichny.md", "ru", "Через какое время после выхода на работу сотрудник получает полис ДМС?",
     "через месяц", ("any", ["через месяц", "через один месяц", "через 1 месяц", "месяц"])),
    ("ru_bolnichny.md", "ru", "В каком месяце проводится вакцинация от гриппа?", "в октябре",
     ("any", ["октябре", "октябрь"])),
    ("ru_bolnichny.md", "ru", "Для детей какого возраста больничный по уходу оплачивается за весь период лечения?",
     "младше семи лет", ("any", ["7", "семи", "семь"])),
    # ru_udalenka.md
    ("ru_udalenka.md", "ru", "Сколько дней в неделю минимум нужно работать в офисе в гибридном режиме?",
     "не меньше двух дней", ("any", ["2", "два", "двух"])),
    ("ru_udalenka.md", "ru", "В какие часы сотрудник обязан быть на связи?", "с 11:00 до 16:00 по московскому времени",
     ("all", [["11:00", "11"], ["16:00", "16"]])),
    ("ru_udalenka.md", "ru", "Какую сумму в месяц компенсируют за домашний интернет?", "1500", ("num",)),
    ("ru_udalenka.md", "ru", "За какое время принято отвечать на сообщения коллег?", "в течение двух часов",
     ("any", ["два часа", "2 часа", "двух часов", "2 часов"])),
    ("ru_udalenka.md", "ru", "Компенсирует ли компания расходы на электричество?", "нет, не компенсирует",
     ("any", ["нет", "не компенсируются", "не компенсирует", "не компенсируется"])),
    ("ru_udalenka.md", "ru", "Как часто пересматривается полностью удалённый формат работы?", "раз в полгода",
     ("any", ["полгода", "шесть месяцев", "6 месяцев", "полугодие"])),
    # ru_bekap.md
    ("ru_bekap.md", "ru", "Сколько копий данных требует правило 3-2-1?", "три копии",
     ("any", ["3", "три", "трёх", "трех"])),
    ("ru_bekap.md", "ru", "В какое время делается полная ночная копия базы?", "в 03:00",
     ("any", ["03:00", "3:00", "три часа ночи", "3 часа ночи"])),
    ("ru_bekap.md", "ru", "Сколько дней хранятся ночные копии?", "четырнадцать дней", ("any", ["14", "четырнадцать"])),
    ("ru_bekap.md", "ru", "Каким ключом шифруются копии, которые уходят за пределы офиса?", "AES-256",
     ("any", ["AES-256", "AES256", "AES 256"])),
    ("ru_bekap.md", "ru", "Какую команду SQLite советуют для горячей копии в режиме WAL?", "VACUUM INTO",
     ("any", ["VACUUM INTO", "онлайн-API", "backup API", "API резервного копирования"])),
    ("ru_bekap.md", "ru", "Как часто дежурный инженер проверяет восстановление из копии?", "раз в месяц",
     ("any", ["раз в месяц", "ежемесячно", "каждый месяц"])),
    ("ru_bekap.md", "ru", "Сколько хранятся еженедельные копии?", "три месяца",
     ("any", ["три месяца", "3 месяца", "трёх месяцев", "трех месяцев"])),
    # ru_kvantovanie.md
    ("ru_kvantovanie.md", "ru", "Сколько весит модель на 2 миллиарда параметров в формате FP16?", "около 4 ГБ",
     ("any", ["4 ГБ", "4 гигабайта", "четыре гигабайта", "4 Гб", "4GB", "4 GB"])),
    ("ru_kvantovanie.md", "ru", "Сколько весит модель на 2 миллиарда параметров в 4-битном формате?", "около 1,3 ГБ",
     ("any", ["1,3", "1.3"])),
    ("ru_kvantovanie.md", "ru", "Какие два варианта квантования GGUF названы самыми популярными?", "Q4_K_M и Q8_0",
     ("all", [["Q4_K_M"], ["Q8_0"]])),
    ("ru_kvantovanie.md", "ru", "Чем ограничена скорость генерации на процессоре?",
     "пропускной способностью памяти",
     ("any", ["пропускная способность", "пропускной способностью", "пропускную способность",
              "пропускной способности"])),
    ("ru_kvantovanie.md", "ru", "Как называется матрица, которая показывает, какие веса важнее?",
     "матрица важности (imatrix)", ("any", ["imatrix", "матрица важности", "матрицей важности"])),
    ("ru_kvantovanie.md", "ru", "Сколько памяти на длинном контексте экономит формат q8_0 для KV-кэша?",
     "около четверти", ("any", ["четверть", "четверти", "25"])),
    # ru_router.md
    ("ru_router.md", "ru", "Какого цвета порт WAN?", "синего", ("any", ["синего", "синий", "синим", "синяя"])),
    ("ru_router.md", "ru", "Сколько портов LAN у маршрутизатора?", "четыре",
     ("any", ["4", "четыре", "четырёх", "четырех"])),
    ("ru_router.md", "ru", "Какой адрес вводить в браузере для входа в веб-интерфейс?", "192.168.0.1",
     ("any", ["192.168.0.1"])),
    ("ru_router.md", "ru", "Сколько секунд нужно удерживать кнопку RESET?", "десять секунд", ("any", ["10", "десять"])),
    ("ru_router.md", "ru", "Какой минимальной длины должен быть пароль Wi-Fi?", "не меньше восьми символов",
     ("any", ["8", "восемь", "восьми"])),
    ("ru_router.md", "ru", "Что означает мигающий оранжевый индикатор интернета?",
     "кабель подключён, но провайдер не выдал адрес", ("all", [["кабель"], ["адрес"]])),
    ("ru_router.md", "ru", "Сколько времени занимает обновление прошивки?", "около пяти минут",
     ("any", ["5 минут", "пять минут", "пяти минут"])),
    # ru_plov.txt
    ("ru_plov.txt", "ru", "Какой сорт риса нужен для этого плова?", "девзира", ("any", ["девзира", "девзиру", "девзиры"])),
    ("ru_plov.txt", "ru", "На сколько замачивают рис?", "на час", ("any", ["час", "1 час", "один час"])),
    ("ru_plov.txt", "ru", "Почему морковь нельзя тереть на тёрке?", "тёртая морковь превращается в кашу",
     ("any", ["кашу", "каша", "кашей", "сладким", "сладкий"])),
    ("ru_plov.txt", "ru", "Сколько минут томят зирвак?", "сорок минут", ("any", ["40", "сорок"])),
    ("ru_plov.txt", "ru", "С каким салатом традиционно подают плов?", "с салатом ачичук", ("any", ["ачичук", "ачучук"])),
    ("ru_plov.txt", "ru", "Сколько луковиц нужно на большой казан?", "три", ("any", ["3", "три", "трёх", "трех"])),
    # ru_baikal.html
    ("ru_baikal.html", "ru", "Какова максимальная глубина Байкала в метрах?", "1642", ("num",)),
    ("ru_baikal.html", "ru", "Какая доля мировых запасов пресной поверхностной воды сосредоточена в Байкале?",
     "около двадцати процентов", ("any", ["20", "двадцать", "двадцати"])),
    ("ru_baikal.html", "ru", "Каков возраст озера?", "двадцать пять миллионов лет",
     ("any", ["25 миллионов", "двадцать пять миллионов", "25 млн"])),
    ("ru_baikal.html", "ru", "Как называется единственный пресноводный тюлень России?", "байкальская нерпа",
     ("any", ["нерпа", "нерпу", "нерпы", "нерпой"])),
    ("ru_baikal.html", "ru", "Какой посёлок самый популярный у туристов?", "Листвянка",
     ("any", ["Листвянка", "Листвянку", "Листвянке"])),
    ("ru_baikal.html", "ru", "На сколько сантиметров в год расходятся берега озера?", "примерно на два сантиметра",
     ("any", ["2", "два", "двух"])),
    ("ru_baikal.html", "ru", "Какая байкальская рыба наиболее известна?", "омуль", ("any", ["омуль", "омуля"])),
    # en_coffee.html
    ("en_coffee.html", "en", "What share of the world's coffee is arabica?", "about sixty percent",
     ("any", ["60", "sixty"])),
    ("en_coffee.html", "en", "How much caffeine does robusta contain compared with arabica?", "roughly twice as much",
     ("any", ["twice", "two times", "double", "2 times", "2x"])),
    ("en_coffee.html", "en", "At what altitudes does arabica prefer to grow?", "1,000 to 2,000 metres",
     ("all", [["1,000", "1000", "1 000"], ["2,000", "2000", "2 000"]])),
    ("en_coffee.html", "en", "How many years after planting does a coffee tree start to bear fruit?",
     "three to four years", ("all", [["three", "3"], ["four", "4"]])),
    ("en_coffee.html", "en", "For how long are whole cherries dried in the natural process?", "up to four weeks",
     ("any", ["four weeks", "4 weeks"])),
    ("en_coffee.html", "en", "At what temperature are green beans roasted?", "200 to 230 °C",
     ("all", [["200"], ["230"]])),
    # en_expenses.md
    ("en_expenses.md", "en", "Within how many days of the purchase must an expense claim be filed?", "30 days",
     ("any", ["30", "thirty"])),
    ("en_expenses.md", "en", "Claims older than how many days are not reimbursed?", "90 days", ("any", ["90", "ninety"])),
    ("en_expenses.md", "en", "What is the daily per diem for meals in dollars?", "45", ("num",)),
    ("en_expenses.md", "en", "At what rate per mile is private car use reimbursed, in dollars?", "0.60",
     ("num", 0.001)),
    ("en_expenses.md", "en", "When is business class allowed?", "only for flights longer than eight hours",
     ("any", ["eight hours", "8 hours"])),
    ("en_expenses.md", "en", "Claims above what amount also need the department head's approval, in dollars?",
     "1000", ("num",)),
    # en_mars.md
    ("en_mars.md", "en", "How long is a Martian sol?", "24 hours and 37 minutes", ("all", [["24"], ["37"]])),
    ("en_mars.md", "en", "How many Earth days does a Martian year last?", "687", ("num",)),
    ("en_mars.md", "en", "What are the names of the two moons of Mars?", "Phobos and Deimos",
     ("all", [["Phobos"], ["Deimos"]])),
    ("en_mars.md", "en", "How high is Olympus Mons in kilometres?", "22", ("num",)),
    ("en_mars.md", "en", "In which crater did the Perseverance rover land?", "Jezero Crater", ("any", ["Jezero"])),
    ("en_mars.md", "en", "Why is Mars red?", "its dust is rich in iron oxide", ("any", ["iron oxide", "rust"])),
    # en_onboarding.md
    ("en_onboarding.md", "en", "At what time should a new employee arrive on the first day?", "9:30 am",
     ("any", ["9:30"])),
    ("en_onboarding.md", "en", "For how long does a newcomer have a buddy?", "the first three months",
     ("any", ["three months", "3 months"])),
    ("en_onboarding.md", "en", "Within how many weeks must the mandatory courses be completed?", "two weeks",
     ("any", ["two weeks", "2 weeks"])),
    ("en_onboarding.md", "en", "How long is the probation period?", "three months",
     ("any", ["three months", "3 months"])),
    ("en_onboarding.md", "en", "In which month is the annual benefits enrolment window?", "November",
     ("any", ["November"])),
    ("en_onboarding.md", "en", "Within how many days of the start date can you enrol in the health insurance plan?",
     "30 days", ("any", ["30", "thirty"])),
    # en_printer.md
    ("en_printer.md", "en", "How long does the printer take to warm up?", "about 30 seconds",
     ("any", ["30 seconds", "thirty seconds"])),
    ("en_printer.md", "en", "How long should the wireless button be pressed?", "three seconds",
     ("any", ["three seconds", "3 seconds"])),
    ("en_printer.md", "en", "What is the Wi-Fi Direct network of the printer called?", "DIRECT-P2",
     ("any", ["DIRECT-P2"])),
    ("en_printer.md", "en", "What does error code E10 mean?", "the toner cartridge is missing or not recognised",
     ("all", [["toner"], ["missing", "not recognised", "not recognized"]])),
    ("en_printer.md", "en", "How many pages can still be printed after the toner light turns amber?", "100",
     ("num",)),
    ("en_printer.md", "en", "Up to what paper weight in g/m² is duplex printing supported?", "105", ("num",)),
    # en_python.md
    ("en_python.md", "en", "What is the time complexity of appending to the end of a list?", "amortised O(1)",
     ("any", ["O(1)"])),
    ("en_python.md", "en", "Since which Python version do dictionaries officially preserve insertion order?", "3.7",
     ("any", ["3.7"])),
    ("en_python.md", "en", "Can a list be used as a dictionary key?", "No, lists are not hashable",
     ("any", ["no", "cannot", "can't", "not hashable"])),
    ("en_python.md", "en", "Which structure should be used for a first-in, first-out queue?", "collections.deque",
     ("any", ["deque", "collections.deque"])),
    ("en_python.md", "en", "What is the average complexity of a membership test in a set?", "O(1)",
     ("any", ["O(1)"])),
    ("en_python.md", "en", "Why can tuples of hashable values be used as dictionary keys?",
     "because tuples are immutable", ("any", ["immutable", "never change", "do not change", "don't change"])),
    # en_security.md
    ("en_security.md", "en", "What is the minimum password length?", "14 characters", ("any", ["14", "fourteen"])),
    ("en_security.md", "en", "After how many minutes of inactivity do laptops lock automatically?", "five minutes",
     ("any", ["five", "5"])),
    ("en_security.md", "en", "Within what time must a suspected security incident be reported?", "within one hour",
     ("any", ["one hour", "1 hour", "an hour"])),
    ("en_security.md", "en", "How often does the security team run simulated phishing campaigns?", "every quarter",
     ("any", ["quarter", "quarterly", "every three months"])),
    ("en_security.md", "en", "Which multi-factor method is allowed only as a backup?", "SMS codes", ("any", ["SMS"])),
    ("en_security.md", "en", "What happens to whiteboards after meetings on confidential topics?", "they are wiped",
     ("any", ["wiped", "wipe", "erased", "cleaned"])),
    # en_solar.txt
    ("en_solar.txt", "en", "What share of the sunlight does a typical residential panel convert into electricity?",
     "about 20 percent", ("any", ["20", "twenty"])),
    ("en_solar.txt", "en", "How much energy per year does a 5 kilowatt system on a sunny roof produce?",
     "roughly 6,000 to 7,500 kWh", ("all", [["6,000", "6000", "6 000"], ["7,500", "7500", "7 500"]])),
    ("en_solar.txt", "en", "How much of the yearly output do east and west roofs lose?", "about 15 percent",
     ("any", ["15", "fifteen"])),
    ("en_solar.txt", "en", "After how many years do inverters usually need replacing?", "10 to 15 years",
     ("all", [["10", "ten"], ["15", "fifteen"]])),
    ("en_solar.txt", "en", "How long do the panels last?", "25 years or more", ("any", ["25", "twenty-five"])),
    ("en_solar.txt", "en", "In how many years does a home solar system pay for itself?", "7 to 10 years",
     ("all", [["7", "seven"], ["10", "ten"]])),
    # cross-lingual: English questions about Russian documents
    ("ru_otpusk.md", "en", "How many calendar days of paid annual leave do employees get?", "28", ("num",)),
    ("ru_router.md", "en", "What address opens the router's web interface?", "192.168.0.1", ("any", ["192.168.0.1"])),
]
# Unanswerable from the given document: the correct answer is a refusal.
DOC_QA_NONE = [
    ("ru_otpusk.md", "ru", "Сколько стоит путёвка в корпоративный санаторий?"),
    ("ru_router.md", "ru", "Какова максимальная скорость Wi-Fi в диапазоне 5 ГГц в мегабитах в секунду?"),
    ("en_mars.md", "en", "What is the average surface temperature on Mars?"),
    ("en_printer.md", "en", "How much does the printer cost?"),
]

SEARCH = [
    # RU documents: RU questions + one EN cross-lingual question each
    ("ru_otpusk.md", "ru", "Сколько дней ежегодного отпуска положено сотрудникам компании?", "28", ("num",)),
    ("ru_otpusk.md", "ru", "За сколько дней до начала отпуска перечисляют отпускные?", "не позднее чем за три дня",
     ("any", ["3", "три", "трёх", "трех"])),
    ("ru_otpusk.md", "ru", "Можно ли отозвать сотрудника из отпуска без его согласия?",
     "нет, только с письменного согласия", ("any", ["нет", "письменного согласия", "только с согласия"])),
    ("ru_otpusk.md", "en", "How many unused vacation days may an employee carry over to the next year?",
     "no more than five", ("any", ["5", "five"])),
    ("ru_bolnichny.md", "ru", "Кто оплачивает больничный начиная с четвёртого дня болезни?", "Социальный фонд",
     ("any", ["Социальный фонд", "Социального фонда", "Социальным фондом", "Соцфонд", "СФР"])),
    ("ru_bolnichny.md", "ru", "Сколько процентов заработка выплачивают по больничному при стаже больше восьми лет?",
     "100", ("num",)),
    ("ru_bolnichny.md", "ru", "Можно ли подключить родственников к программе ДМС?",
     "да, за свой счёт по корпоративному тарифу", ("any", ["да", "за свой счёт", "за свой счет", "корпоративному"])),
    ("ru_bolnichny.md", "en", "Are the results of the annual medical check-up shared with the employer?",
     "No, they are confidential", ("any", ["no", "not shared", "confidential"])),
    ("ru_udalenka.md", "ru", "Какую компенсацию за интернет получают сотрудники на удалённом режиме?",
     "1500", ("num",)),
    ("ru_udalenka.md", "ru", "Через что нужно подключаться к внутренним системам компании из дома?",
     "через корпоративный VPN", ("any", ["VPN", "впн"])),
    ("ru_udalenka.md", "ru", "Что компания выдаёт сотрудникам для работы?", "ноутбук и гарнитуру",
     ("all", [["ноутбук"], ["гарнитуру", "гарнитура", "гарнитуры"]])),
    ("ru_udalenka.md", "en", "How quickly are employees expected to reply to colleagues' messages?",
     "within two hours", ("any", ["two hours", "2 hours"])),
    ("ru_bekap.md", "ru", "Как долго хранятся ежемесячные резервные копии баз данных?", "год",
     ("any", ["год", "один год", "1 год", "12 месяцев", "года"])),
    ("ru_bekap.md", "ru", "Какую проверку целостности выполняют на восстановленной копии?", "PRAGMA integrity_check",
     ("any", ["PRAGMA integrity_check", "integrity_check"])),
    ("ru_bekap.md", "ru", "Почему нельзя просто скопировать файл SQLite во время работы в режиме WAL?",
     "можно получить несогласованную копию: часть данных ещё в журнале",
     ("any", ["несогласованную", "несогласованной", "несогласованная", "несогласованность", "журнале"])),
    ("ru_bekap.md", "en", "Which cipher is used to encrypt off-site database backups?", "AES-256",
     ("any", ["AES-256", "AES 256", "AES256"])),
    ("ru_kvantovanie.md", "ru", "Какой формат квантования считается лучшим компромиссом между размером и качеством?",
     "Q4_K_M", ("any", ["Q4_K_M"])),
    ("ru_kvantovanie.md", "ru", "Какие модели сильнее страдают от квантования? Ответь одним словом: маленькие или большие.",
     "маленькие", ("choice", ["маленькие", "большие"])),
    ("ru_kvantovanie.md", "ru", "На сколько пунктов на бенчмарках теряет модель при квантовании Q4_K_M?",
     "на один-два пункта", ("any", ["один-два", "1-2", "1–2", "один или два", "1 или 2"])),
    ("ru_kvantovanie.md", "en", "In which file format does llama.cpp store weights together with the tokenizer?",
     "GGUF", ("any", ["GGUF"])),
    ("ru_router.md", "ru", "Как сбросить роутер NX-300 к заводским настройкам?",
     "удерживать кнопку RESET десять секунд", ("all", [["RESET"], ["10", "десять"]])),
    ("ru_router.md", "ru", "Какой диапазон Wi-Fi роутера лучше проходит сквозь стены?", "2,4 ГГц",
     ("any", ["2,4", "2.4"])),
    ("ru_router.md", "ru", "Можно ли выключать питание маршрутизатора во время обновления прошивки?", "нет, нельзя",
     ("any", ["нет", "нельзя"])),
    ("ru_router.md", "en", "What address do I open in the browser to configure the NX-300 router?", "192.168.0.1",
     ("any", ["192.168.0.1"])),
    ("ru_plov.txt", "ru", "Как называется основа плова, которую томят перед закладкой риса?", "зирвак",
     ("any", ["зирвак", "зирвака"])),
    ("ru_plov.txt", "ru", "Сколько минут плов доходит на минимальном огне после того, как впиталась вода?",
     "двадцать пять минут", ("any", ["25", "двадцать пять"])),
    ("ru_plov.txt", "ru", "Какие специи кладут в зирвак?", "зиру и барбарис",
     ("all", [["зира", "зиру", "зиры", "зирой"], ["барбарис", "барбариса", "барбарисом"]])),
    ("ru_plov.txt", "en", "What salad is traditionally served with Fergana-style plov?", "achichuk",
     ("any", ["achichuk", "ачичук", "achchiq-chuchuk", "achuchuk"])),
    ("ru_baikal.html", "ru", "Какой толщины бывает лёд на Байкале зимой?", "до метра",
     ("any", ["метр", "метра", "1 м", "одного метра"])),
    ("ru_baikal.html", "ru", "Какие главные экологические угрозы для Байкала?",
     "неочищенные стоки, массовый туризм и разрастание спирогиры",
     ("all", [["стоки", "стоков"], ["туризм", "туризма"],
              ["спирогира", "спирогиры", "спирогиру", "водоросли", "водоросль", "водорослей"]])),
    ("ru_baikal.html", "ru", "Сколько видов животных и растений обитает в Байкале?", "более двух тысяч",
     ("any", ["двух тысяч", "две тысячи", "2000", "2 000", "2,000"])),
    ("ru_baikal.html", "en", "How deep is Lake Baikal at its deepest point, in metres?", "1642", ("num",)),
    # EN documents: EN questions + one RU cross-lingual question each
    ("en_coffee.html", "en", "Which coffee species is hardier and more resistant to disease?", "robusta",
     ("any", ["robusta"])),
    ("en_coffee.html", "en", "What sound marks a light coffee roast?", "the first crack",
     ("any", ["first crack", "crack", "popping"])),
    ("en_coffee.html", "en", "How long after roasting does coffee taste best?", "within a month",
     ("any", ["a month", "one month", "1 month"])),
    ("en_coffee.html", "ru", "Через сколько лет после посадки кофейное дерево начинает плодоносить?",
     "через три-четыре года", ("all", [["3", "три", "трёх", "трех"], ["4", "четыре", "четырёх", "четырех"]])),
    ("en_expenses.md", "en", "Is alcohol reimbursed on business trips?", "No, never", ("any", ["no", "never"])),
    ("en_expenses.md", "en", "How quickly must a lost corporate card be reported?", "within 24 hours",
     ("any", ["24 hours", "twenty-four hours"])),
    ("en_expenses.md", "en", "How are approved expense claims paid out?", "with the next monthly salary",
     ("any", ["salary"])),
    ("en_expenses.md", "ru", "Какие суточные на питание положены в командировке, в долларах в день?", "45", ("num",)),
    ("en_mars.md", "en", "Which helicopter made the first powered flight on another planet?", "Ingenuity",
     ("any", ["Ingenuity"])),
    ("en_mars.md", "en", "How long is the Valles Marineris canyon system?", "more than 4,000 kilometres",
     ("any", ["4,000", "4000", "4 000"])),
    ("en_mars.md", "en", "How does the air pressure on Mars compare with Earth's?", "less than one percent of Earth's",
     ("any", ["one percent", "1%", "1 percent", "1 %"])),
    ("en_mars.md", "ru", "В каком году марсоход Perseverance совершил посадку на Марс?", "2021", ("num",)),
    ("en_onboarding.md", "en", "Who hands new employees their access badge on the first day?", "the office manager",
     ("any", ["office manager"])),
    ("en_onboarding.md", "en", "When is a newcomer granted access to production systems?",
     "after completing the security training", ("any", ["security training"])),
    ("en_onboarding.md", "en", "Are buddies involved in the newcomer's performance review?", "No",
     ("any", ["no", "not involved", "aren't", "are not"])),
    ("en_onboarding.md", "ru", "Сколько длится испытательный срок нового сотрудника?", "три месяца",
     ("any", ["три месяца", "3 месяца", "трёх месяцев", "трех месяцев"])),
    ("en_printer.md", "en", "What should I do if the LaserJet P2 shows error E51?",
     "turn it off for ten minutes and contact service if it comes back", ("any", ["ten minutes", "10 minutes"])),
    ("en_printer.md", "en", "How many times should a new toner cartridge be shaken before inserting it?", "five times",
     ("any", ["five", "5"])),
    ("en_printer.md", "en", "Which door do I open to clear a paper jam on the LaserJet P2?", "the rear door",
     ("any", ["rear door", "back door", "rear"])),
    ("en_printer.md", "ru", "Что означает код ошибки E02 на принтере LaserJet P2?", "открыта передняя крышка",
     ("any", ["крышка", "крышку", "крышки", "крышке"])),
    ("en_python.md", "en", "Which built-in structure should I use to remove duplicates quickly?", "a set",
     ("any", ["set", "sets"])),
    ("en_python.md", "en", "What is the complexity of inserting at the front of a Python list?", "O(n)",
     ("any", ["O(n)"])),
    ("en_python.md", "en", "What is usually faster than a loop with append for building a list?",
     "a list comprehension", ("any", ["comprehension", "comprehensions"])),
    ("en_python.md", "ru", "С какой версии Python словари официально сохраняют порядок вставки?", "3.7",
     ("any", ["3.7"])),
    ("en_security.md", "en", "How do I report a phishing email?", "with the Report phishing button",
     ("any", ["report phishing"])),
    ("en_security.md", "en", "Is multi-factor authentication mandatory for the VPN?", "Yes",
     ("any", ["yes", "mandatory", "required"])),
    ("en_security.md", "en", "How can personal devices access company email?", "only through the managed mobile app",
     ("any", ["managed mobile app", "mobile app", "managed app"])),
    ("en_security.md", "ru", "Какой минимальной длины должен быть пароль по политике безопасности?", "14 символов",
     ("any", ["14", "четырнадцать"])),
    ("en_solar.txt", "en", "Should solar panels be cleaned with high-pressure washers?", "No, never",
     ("any", ["no", "never", "should not", "shouldn't", "must not"])),
    ("en_solar.txt", "en", "Which direction should solar panels face in the northern hemisphere?", "south",
     ("any", ["south"])),
    ("en_solar.txt", "en", "What happens to surplus electricity with net metering?",
     "it flows into the grid and is credited against the bill", ("any", ["grid", "credit", "credits", "credited"])),
    ("en_solar.txt", "ru", "Через сколько лет окупается домашняя солнечная электростанция?", "за 7–10 лет",
     ("all", [["7", "семь"], ["10", "десять"]])),
]
SEARCH_NONE = [
    ("ru", "Сколько стоит парковка у офиса компании?"),
    ("ru", "Какой дресс-код действует в офисе?"),
    ("en", "What is the company's policy on pets in the office?"),
    ("en", "At what time does the office cafeteria close?"),
]


def _doc(name: str) -> str:
    return (CORPUS / name).read_text(encoding="utf-8").strip()


def gen_doc_qa():
    out = []
    for doc, lang, q, exp, spec in DOC_QA:
        body = _doc(doc)
        out.append(_task("doc_qa", lang, DOC_INSTR[lang].format(q=q), exp, _c(spec, exp), context=body,
                         tags=["answerable", "cross" if (lang == "ru") != doc.startswith("ru_") else "same_lang"],
                         collection=COLLECTION, sources=[doc]))
    for doc, lang, q in DOC_QA_NONE:
        exp = "в документе не указано" if lang == "ru" else "not stated in the document"
        out.append(_task("doc_qa", lang, DOC_INSTR[lang].format(q=q), exp, _any(REFUSE_RU if lang == "ru" else REFUSE_EN),
                         context=_doc(doc), tags=["unanswerable"], collection=COLLECTION, sources=[doc]))
    return out


def gen_search():
    out = []
    for doc, lang, q, exp, spec in SEARCH:
        out.append(_task("search", lang, SEARCH_INSTR[lang].format(q=q), exp, _c(spec, exp),
                         tags=["answerable", "cross" if (lang == "ru") != doc.startswith("ru_") else "same_lang"],
                         collection=COLLECTION, sources=[doc]))
    for lang, q in SEARCH_NONE:
        exp = "нет информации" if lang == "ru" else "no information"
        out.append(_task("search", lang, SEARCH_INSTR[lang].format(q=q), exp,
                         _any(REFUSE_RU if lang == "ru" else REFUSE_EN), tags=["unanswerable"],
                         collection=COLLECTION, sources=[]))
    return out


# ---------------------------------------------------------------- code: write a function

# (lang, signature, specification, reference solution, tests)
CODE_FUNCS = [
    ("ru", "count_vowels(s)", "возвращает количество гласных букв в строке (русские аеёиоуыэюя и латинские aeiou, "
                              "регистр не важен)",
     "def count_vowels(s):\n    return sum(1 for c in s.lower() if c in 'аеёиоуыэюяaeiou')",
     "assert count_vowels('Привет, мир') == 3\nassert count_vowels('HELLO') == 2\nassert count_vowels('') == 0\n"
     "assert count_vowels('Ёлка и Apple') == 5"),
    ("ru", "reverse_words(s)", "возвращает строку, в которой слова (разделённые одиночными пробелами) идут в обратном "
                               "порядке",
     "def reverse_words(s):\n    return ' '.join(s.split(' ')[::-1])",
     "assert reverse_words('один два три') == 'три два один'\nassert reverse_words('слово') == 'слово'\n"
     "assert reverse_words('a b') == 'b a'"),
    ("ru", "is_prime(n)", "возвращает True, если целое число n простое, иначе False (числа меньше 2 не простые)",
     "def is_prime(n):\n    if n < 2:\n        return False\n    i = 2\n    while i * i <= n:\n        if n % i == 0:\n"
     "            return False\n        i += 1\n    return True",
     "assert is_prime(2) and is_prime(13) and is_prime(97)\nassert not is_prime(1) and not is_prime(0)\n"
     "assert not is_prime(-7) and not is_prime(91)"),
    ("ru", "fizzbuzz(n)", "возвращает 'FizzBuzz', если n делится на 15, 'Fizz', если делится на 3, 'Buzz', если на 5, "
                          "иначе строку с числом",
     "def fizzbuzz(n):\n    if n % 15 == 0:\n        return 'FizzBuzz'\n    if n % 3 == 0:\n        return 'Fizz'\n"
     "    if n % 5 == 0:\n        return 'Buzz'\n    return str(n)",
     "assert fizzbuzz(3) == 'Fizz'\nassert fizzbuzz(10) == 'Buzz'\nassert fizzbuzz(30) == 'FizzBuzz'\n"
     "assert fizzbuzz(7) == '7'"),
    ("ru", "factorial(n)", "возвращает факториал неотрицательного целого n (factorial(0) == 1)",
     "def factorial(n):\n    r = 1\n    for i in range(2, n + 1):\n        r *= i\n    return r",
     "assert factorial(0) == 1\nassert factorial(5) == 120\nassert factorial(10) == 3628800"),
    ("ru", "fib(n)", "возвращает n-е число Фибоначчи, где fib(0) == 0 и fib(1) == 1",
     "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
     "assert fib(0) == 0\nassert fib(1) == 1\nassert fib(10) == 55\nassert fib(30) == 832040"),
    ("ru", "gcd(a, b)", "возвращает наибольший общий делитель двух натуральных чисел",
     "def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return a",
     "assert gcd(12, 18) == 6\nassert gcd(17, 5) == 1\nassert gcd(100, 25) == 25"),
    ("ru", "flatten(lst)", "превращает список с произвольной вложенностью списков в плоский список, сохраняя порядок",
     "def flatten(lst):\n    out = []\n    for x in lst:\n        if isinstance(x, list):\n            out.extend(flatten(x))\n"
     "        else:\n            out.append(x)\n    return out",
     "assert flatten([1, [2, [3, 4]], 5]) == [1, 2, 3, 4, 5]\nassert flatten([]) == []\n"
     "assert flatten([[[]], ['a']]) == ['a']"),
    ("ru", "unique_sorted(xs)", "возвращает отсортированный по возрастанию список уникальных элементов xs",
     "def unique_sorted(xs):\n    return sorted(set(xs))",
     "assert unique_sorted([3, 1, 3, 2, 1]) == [1, 2, 3]\nassert unique_sorted([]) == []\n"
     "assert unique_sorted(['b', 'a', 'b']) == ['a', 'b']"),
    ("ru", "word_count(s)", "возвращает словарь «слово → сколько раз встретилось»; слова приводятся к нижнему регистру "
                            "и разделяются пробельными символами",
     "def word_count(s):\n    d = {}\n    for w in s.lower().split():\n        d[w] = d.get(w, 0) + 1\n    return d",
     "assert word_count('Кот кот пёс') == {'кот': 2, 'пёс': 1}\nassert word_count('') == {}\n"
     "assert word_count('a  b\\na') == {'a': 2, 'b': 1}"),
    ("ru", "max_diff(xs)", "возвращает разность между максимальным и минимальным элементом списка, а для пустого "
                           "списка 0",
     "def max_diff(xs):\n    return max(xs) - min(xs) if xs else 0",
     "assert max_diff([3, 9, 1]) == 8\nassert max_diff([]) == 0\nassert max_diff([5]) == 0"),
    ("ru", "is_anagram(a, b)", "возвращает True, если строки являются анаграммами без учёта регистра и пробелов",
     "def is_anagram(a, b):\n    f = lambda s: sorted(s.lower().replace(' ', ''))\n    return f(a) == f(b)",
     "assert is_anagram('Листок', 'слиток')\nassert is_anagram('a gentleman', 'elegant man')\n"
     "assert not is_anagram('кот', 'ток и')"),
    ("ru", "celsius_to_fahrenheit(c)", "переводит температуру из градусов Цельсия в градусы Фаренгейта",
     "def celsius_to_fahrenheit(c):\n    return c * 9 / 5 + 32",
     "assert celsius_to_fahrenheit(0) == 32\nassert celsius_to_fahrenheit(100) == 212\n"
     "assert abs(celsius_to_fahrenheit(-40) + 40) < 1e-9"),
    ("ru", "second_largest(xs)", "возвращает второе по величине уникальное значение списка или None, если его нет",
     "def second_largest(xs):\n    u = sorted(set(xs))\n    return u[-2] if len(u) >= 2 else None",
     "assert second_largest([4, 1, 4, 3]) == 3\nassert second_largest([7, 7]) is None\nassert second_largest([]) is None"),
    ("ru", "chunk(xs, n)", "разбивает список на последовательные части длины n (последняя может быть короче)",
     "def chunk(xs, n):\n    return [xs[i:i + n] for i in range(0, len(xs), n)]",
     "assert chunk([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]\nassert chunk([], 3) == []\n"
     "assert chunk([1, 2], 5) == [[1, 2]]"),
    ("ru", "capitalize_words(s)", "делает первую букву каждого слова заглавной, а остальные строчными (слова разделены "
                                  "пробелами)",
     "def capitalize_words(s):\n    return ' '.join(w.capitalize() for w in s.split(' '))",
     "assert capitalize_words('привет мир') == 'Привет Мир'\nassert capitalize_words('hELLO') == 'Hello'"),
    ("ru", "sum_digits(n)", "возвращает сумму цифр целого числа n (знак не учитывается)",
     "def sum_digits(n):\n    return sum(int(c) for c in str(abs(n)))",
     "assert sum_digits(1234) == 10\nassert sum_digits(-905) == 14\nassert sum_digits(0) == 0"),
    ("ru", "merge_dicts(a, b)", "возвращает новый словарь с ключами обоих словарей; при совпадении ключей берётся "
                                "значение из b; исходные словари не меняются",
     "def merge_dicts(a, b):\n    r = dict(a)\n    r.update(b)\n    return r",
     "a = {'x': 1, 'y': 2}\nassert merge_dicts(a, {'y': 3, 'z': 4}) == {'x': 1, 'y': 3, 'z': 4}\n"
     "assert a == {'x': 1, 'y': 2}"),
    ("ru", "count_char(s, ch)", "возвращает, сколько раз символ ch встречается в строке s с учётом регистра",
     "def count_char(s, ch):\n    return s.count(ch)",
     "assert count_char('банан', 'а') == 2\nassert count_char('Aa', 'a') == 1\nassert count_char('', 'x') == 0"),
    ("ru", "remove_duplicates(xs)", "удаляет повторы из списка, сохраняя порядок первых вхождений",
     "def remove_duplicates(xs):\n    seen = set()\n    out = []\n    for x in xs:\n        if x not in seen:\n"
     "            seen.add(x)\n            out.append(x)\n    return out",
     "assert remove_duplicates([3, 1, 3, 2, 1]) == [3, 1, 2]\nassert remove_duplicates([]) == []"),
    ("ru", "is_leap(year)", "возвращает True, если год високосный по григорианскому календарю",
     "def is_leap(year):\n    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)",
     "assert is_leap(2024) and is_leap(2000)\nassert not is_leap(1900) and not is_leap(2023)"),
    ("ru", "to_binary(n)", "возвращает двоичную запись неотрицательного целого n строкой без префикса '0b'",
     "def to_binary(n):\n    return bin(n)[2:]",
     "assert to_binary(0) == '0'\nassert to_binary(5) == '101'\nassert to_binary(255) == '11111111'"),
    ("ru", "median(xs)", "возвращает медиану непустого списка чисел (для чётной длины — среднее двух средних)",
     "def median(xs):\n    s = sorted(xs)\n    n = len(s)\n    m = n // 2\n    return s[m] if n % 2 else (s[m - 1] + s[m]) / 2",
     "assert median([3, 1, 2]) == 2\nassert median([4, 1, 3, 2]) == 2.5\nassert median([7]) == 7"),
    ("ru", "rotate(xs, k)", "циклически сдвигает список вправо на k позиций и возвращает новый список",
     "def rotate(xs, k):\n    if not xs:\n        return []\n    k %= len(xs)\n    return xs[-k:] + xs[:-k] if k else list(xs)",
     "assert rotate([1, 2, 3, 4], 1) == [4, 1, 2, 3]\nassert rotate([1, 2, 3], 5) == [2, 3, 1]\n"
     "assert rotate([], 2) == []"),
    ("ru", "longest_word(s)", "возвращает самое длинное слово строки (при равенстве — первое из них)",
     "def longest_word(s):\n    best = ''\n    for w in s.split():\n        if len(w) > len(best):\n            best = w\n"
     "    return best",
     "assert longest_word('кот бегемот слон') == 'бегемот'\nassert longest_word('ab cd') == 'ab'"),
    ("ru", "invert_dict(d)", "возвращает словарь, в котором ключи и значения поменяны местами (значения уникальны)",
     "def invert_dict(d):\n    return {v: k for k, v in d.items()}",
     "assert invert_dict({'a': 1, 'b': 2}) == {1: 'a', 2: 'b'}\nassert invert_dict({}) == {}"),
    ("ru", "running_sum(xs)", "возвращает список накопленных сумм: i-й элемент — сумма первых i+1 элементов",
     "def running_sum(xs):\n    out, s = [], 0\n    for x in xs:\n        s += x\n        out.append(s)\n    return out",
     "assert running_sum([1, 2, 3]) == [1, 3, 6]\nassert running_sum([]) == []\nassert running_sum([5, -5]) == [5, 0]"),
    ("ru", "is_sorted(xs)", "возвращает True, если список отсортирован по неубыванию",
     "def is_sorted(xs):\n    return all(a <= b for a, b in zip(xs, xs[1:]))",
     "assert is_sorted([1, 2, 2, 5])\nassert is_sorted([])\nassert not is_sorted([3, 1])"),
    ("ru", "count_long_words(s, n)", "возвращает количество слов строки, длина которых больше n",
     "def count_long_words(s, n):\n    return sum(1 for w in s.split() if len(w) > n)",
     "assert count_long_words('я люблю программировать', 4) == 2\nassert count_long_words('', 1) == 0"),
    ("ru", "safe_div(a, b)", "возвращает a / b, а при b == 0 возвращает None",
     "def safe_div(a, b):\n    return None if b == 0 else a / b",
     "assert safe_div(6, 3) == 2\nassert safe_div(1, 0) is None\nassert safe_div(0, 5) == 0"),
    ("en", "caesar(s, k)", "shifts every lowercase Latin letter of s forward by k positions in the alphabet "
                           "(wrapping around) and leaves all other characters unchanged",
     "def caesar(s, k):\n    return ''.join(chr((ord(c) - 97 + k) % 26 + 97) if 'a' <= c <= 'z' else c for c in s)",
     "assert caesar('abc', 1) == 'bcd'\nassert caesar('xyz', 3) == 'abc'\nassert caesar('Hi, z!', 1) == 'Hj, a!'"),
    ("en", "transpose(m)", "returns the transpose of a rectangular matrix given as a list of rows",
     "def transpose(m):\n    return [list(r) for r in zip(*m)]",
     "assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]\nassert transpose([[7]]) == [[7]]"),
    ("en", "count_pairs(xs, target)", "returns the number of index pairs i < j with xs[i] + xs[j] == target",
     "def count_pairs(xs, target):\n    return sum(1 for i in range(len(xs)) for j in range(i + 1, len(xs))\n"
     "               if xs[i] + xs[j] == target)",
     "assert count_pairs([1, 2, 3, 4], 5) == 2\nassert count_pairs([2, 2, 2], 4) == 3\nassert count_pairs([], 1) == 0"),
    ("en", "compress(s)", "run-length encodes a string: 'aaabcc' becomes 'a3b1c2'",
     "def compress(s):\n    out = []\n    i = 0\n    while i < len(s):\n        j = i\n        while j < len(s) and s[j] == s[i]:\n"
     "            j += 1\n        out.append(f'{s[i]}{j - i}')\n        i = j\n    return ''.join(out)",
     "assert compress('aaabcc') == 'a3b1c2'\nassert compress('') == ''\nassert compress('z') == 'z1'"),
    ("en", "is_balanced(s)", "returns True if the brackets (), [] and {} in s are balanced and properly nested; other "
                             "characters are ignored",
     "def is_balanced(s):\n    pairs = {')': '(', ']': '[', '}': '{'}\n    st = []\n    for c in s:\n"
     "        if c in '([{':\n            st.append(c)\n        elif c in pairs:\n            if not st or st.pop() != pairs[c]:\n"
     "                return False\n    return not st",
     "assert is_balanced('(a[b]{c})')\nassert not is_balanced('(]')\nassert not is_balanced('((')\nassert is_balanced('')"),
    ("en", "average(xs)", "returns the arithmetic mean of a list of numbers, or None for an empty list",
     "def average(xs):\n    return sum(xs) / len(xs) if xs else None",
     "assert average([1, 2, 3, 4]) == 2.5\nassert average([]) is None"),
    ("en", "count_upper(s)", "returns the number of uppercase letters in s",
     "def count_upper(s):\n    return sum(1 for c in s if c.isupper())",
     "assert count_upper('Hello World') == 2\nassert count_upper('abc') == 0\nassert count_upper('ПРИвет') == 3"),
    ("en", "snake_to_camel(s)", "converts a snake_case identifier to camelCase, e.g. 'hello_big_world' to "
                                "'helloBigWorld'",
     "def snake_to_camel(s):\n    parts = s.split('_')\n    return parts[0] + ''.join(p.capitalize() for p in parts[1:])",
     "assert snake_to_camel('hello_big_world') == 'helloBigWorld'\nassert snake_to_camel('x') == 'x'"),
    ("en", "camel_to_snake(s)", "converts a camelCase identifier to snake_case, e.g. 'helloBigWorld' to "
                                "'hello_big_world'",
     "def camel_to_snake(s):\n    return ''.join('_' + c.lower() if c.isupper() else c for c in s)",
     "assert camel_to_snake('helloBigWorld') == 'hello_big_world'\nassert camel_to_snake('abc') == 'abc'"),
    ("en", "lcm(a, b)", "returns the least common multiple of two positive integers",
     "def lcm(a, b):\n    x, y = a, b\n    while y:\n        x, y = y, x % y\n    return a * b // x",
     "assert lcm(4, 6) == 12\nassert lcm(7, 3) == 21\nassert lcm(5, 5) == 5"),
    ("en", "primes_up_to(n)", "returns the list of all primes less than or equal to n in increasing order",
     "def primes_up_to(n):\n    return [p for p in range(2, n + 1) if all(p % d for d in range(2, int(p ** 0.5) + 1))]",
     "assert primes_up_to(10) == [2, 3, 5, 7]\nassert primes_up_to(1) == []\nassert primes_up_to(2) == [2]"),
    ("en", "top_k(xs, k)", "returns the k largest elements of xs in descending order",
     "def top_k(xs, k):\n    return sorted(xs, reverse=True)[:k]",
     "assert top_k([5, 1, 9, 3], 2) == [9, 5]\nassert top_k([1], 3) == [1]\nassert top_k([], 1) == []"),
    ("en", "filter_even(xs)", "returns a new list with only the even numbers of xs, in the original order",
     "def filter_even(xs):\n    return [x for x in xs if x % 2 == 0]",
     "assert filter_even([1, 2, 3, 4, 6]) == [2, 4, 6]\nassert filter_even([]) == []\nassert filter_even([-2, -1]) == [-2]"),
    ("en", "squares_dict(n)", "returns a dictionary mapping every integer i from 1 to n to i squared",
     "def squares_dict(n):\n    return {i: i * i for i in range(1, n + 1)}",
     "assert squares_dict(3) == {1: 1, 2: 4, 3: 9}\nassert squares_dict(0) == {}"),
    ("en", "hamming(a, b)", "returns the number of positions at which two equal-length strings differ",
     "def hamming(a, b):\n    return sum(x != y for x, y in zip(a, b))",
     "assert hamming('karolin', 'kathrin') == 3\nassert hamming('', '') == 0\nassert hamming('abc', 'abc') == 0"),
    ("en", "squeeze_spaces(s)", "collapses every run of spaces into a single space and strips spaces at both ends",
     "def squeeze_spaces(s):\n    return ' '.join(w for w in s.split(' ') if w)",
     "assert squeeze_spaces('  a   b  c ') == 'a b c'\nassert squeeze_spaces('') == ''\nassert squeeze_spaces('x') == 'x'"),
    ("en", "nth_word(s, n)", "returns the n-th word of s counting from 1, or None if there is no such word",
     "def nth_word(s, n):\n    ws = s.split()\n    return ws[n - 1] if 1 <= n <= len(ws) else None",
     "assert nth_word('the quick brown fox', 3) == 'brown'\nassert nth_word('a b', 5) is None\n"
     "assert nth_word('a b', 0) is None"),
    ("en", "clamp(x, lo, hi)", "returns x limited to the closed range [lo, hi]",
     "def clamp(x, lo, hi):\n    return max(lo, min(x, hi))",
     "assert clamp(5, 0, 10) == 5\nassert clamp(-3, 0, 10) == 0\nassert clamp(42, 0, 10) == 10"),
    ("en", "count_nonempty_lines(text)", "returns the number of lines of text that contain at least one "
                                         "non-whitespace character",
     "def count_nonempty_lines(text):\n    return sum(1 for line in text.splitlines() if line.strip())",
     "assert count_nonempty_lines('a\\n\\n b\\n  \\n') == 2\nassert count_nonempty_lines('') == 0"),
    ("en", "group_by_length(words)", "returns a dictionary mapping each word length to the list of words of that "
                                     "length, in their original order",
     "def group_by_length(words):\n    d = {}\n    for w in words:\n        d.setdefault(len(w), []).append(w)\n    return d",
     "assert group_by_length(['hi', 'cat', 'yo', 'dog']) == {2: ['hi', 'yo'], 3: ['cat', 'dog']}\n"
     "assert group_by_length([]) == {}"),
    ("en", "is_power_of_two(n)", "returns True if the integer n is a positive power of two (1 counts as 2**0)",
     "def is_power_of_two(n):\n    return n > 0 and n & (n - 1) == 0",
     "assert is_power_of_two(1) and is_power_of_two(64)\nassert not is_power_of_two(0) and not is_power_of_two(12)\n"
     "assert not is_power_of_two(-8)"),
    ("en", "digits_product(n)", "returns the product of the decimal digits of a non-negative integer n",
     "def digits_product(n):\n    p = 1\n    for c in str(n):\n        p *= int(c)\n    return p",
     "assert digits_product(234) == 24\nassert digits_product(0) == 0\nassert digits_product(7) == 7"),
    ("en", "seconds_to_hms(s)", "formats a non-negative number of seconds as 'HH:MM:SS' with two digits per field "
                                "(hours may exceed 24)",
     "def seconds_to_hms(s):\n    return f'{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}'",
     "assert seconds_to_hms(3661) == '01:01:01'\nassert seconds_to_hms(0) == '00:00:00'\n"
     "assert seconds_to_hms(90000) == '25:00:00'"),
    ("en", "alternate_case(s)", "returns s with characters at even indexes in uppercase and at odd indexes in "
                                "lowercase",
     "def alternate_case(s):\n    return ''.join(c.upper() if i % 2 == 0 else c.lower() for i, c in enumerate(s))",
     "assert alternate_case('hello') == 'HeLlO'\nassert alternate_case('') == ''\nassert alternate_case('ABC') == 'AbC'"),
    ("en", "zip_dict(keys, values)", "builds a dictionary from two lists of equal length, pairing them by position",
     "def zip_dict(keys, values):\n    return dict(zip(keys, values))",
     "assert zip_dict(['a', 'b'], [1, 2]) == {'a': 1, 'b': 2}\nassert zip_dict([], []) == {}"),
    ("en", "common_elements(a, b)", "returns a sorted list of the distinct elements present in both lists",
     "def common_elements(a, b):\n    return sorted(set(a) & set(b))",
     "assert common_elements([3, 1, 2, 2], [2, 3, 4]) == [2, 3]\nassert common_elements([1], [2]) == []"),
    ("en", "initials(name)", "returns the initials of a full name, each uppercase letter followed by a dot, e.g. "
                             "'john ronald tolkien' gives 'J.R.T.'",
     "def initials(name):\n    return ''.join(w[0].upper() + '.' for w in name.split())",
     "assert initials('john ronald tolkien') == 'J.R.T.'\nassert initials('Ada') == 'A.'"),
    ("en", "count_overlapping(s, sub)", "returns the number of possibly overlapping occurrences of a non-empty "
                                        "substring sub in s",
     "def count_overlapping(s, sub):\n    return sum(1 for i in range(len(s) - len(sub) + 1) if s[i:i + len(sub)] == sub)",
     "assert count_overlapping('aaaa', 'aa') == 3\nassert count_overlapping('abc', 'd') == 0\n"
     "assert count_overlapping('abab', 'ab') == 2"),
    ("en", "sum_of_squares(n)", "returns 1**2 + 2**2 + ... + n**2 for a non-negative integer n",
     "def sum_of_squares(n):\n    return sum(i * i for i in range(1, n + 1))",
     "assert sum_of_squares(3) == 14\nassert sum_of_squares(0) == 0\nassert sum_of_squares(10) == 385"),
    ("en", "most_common(xs)", "returns the most frequent element of a non-empty list; on a tie, the smallest of the "
                              "tied elements",
     "def most_common(xs):\n    c = {}\n    for x in xs:\n        c[x] = c.get(x, 0) + 1\n    best = max(c.values())\n"
     "    return min(k for k, v in c.items() if v == best)",
     "assert most_common([1, 3, 3, 2, 1]) == 1\nassert most_common([5]) == 5\nassert most_common([4, 4, 2]) == 4"),
]


def gen_code_funcs():
    out = []
    for lang, sig, spec, ref, tests in CODE_FUNCS:
        if lang == "ru":
            q = f"Напиши на Python функцию `{sig}`, которая {spec}. Ответь только кодом функции."
        else:
            q = f"Write a Python function `{sig}` that {spec}. Answer with the code only."
        out.append(_task("code", lang, q, ref, {"type": "code_tests", "tests": tests}, tags=["function"]))
    return out
