//! Requests phrased the way people write them (our own examples, not benchmark tasks):
//! format instructions in the middle or at the end, rounding sentences, stated conversion
//! factors, selections ("первый", "сколько"), JSON questions by meaning. Each one must be
//! answered exactly by the `auto` handler, and the near-misses below must be refused.

use nano_algo::{AlgoExecutor, Module};
use nano_core::normalize::detect_language;

/// The answer text as the engine returns it (`Output::Json` for structured results).
fn answer(text: &str) -> Result<String, String> {
    let a = AlgoExecutor::new().run("auto", text, detect_language(text)).map_err(|e| e.to_string())?;
    Ok(match (a.module, &a.json) {
        (Module::Json | Module::Extract, Some(v)) => v.to_string(),
        _ => a.text,
    })
}

#[test]
fn answered_exactly() {
    let cases: &[(&str, &str)] = &[
        // Format and rounding sentences, anywhere outside the payload.
        ("Сколько будет 17 * 23? Без пояснений, только число.", "391"),
        ("Посчитай 2/3. Округли до сотых, пожалуйста. Ответь только числом.", "0.67"),
        ("Convert 10 miles to km. Round the answer to one decimal place.", "16.1"),
        ("Переведи 5 футов 11 дюймов в сантиметры. Ответь числом.", "180.34"),
        ("How many seconds are in 2 h 30 min? Just the number.", "9000"),
        ("Сколько миллилитров в 0,75 литра (1 л = 1000 мл)?", "750 мл"),
        // Dates and times.
        ("Какой день недели будет 9 мая 2027? Одним словом, пожалуйста.", "воскресенье"),
        ("На часах 23:40. Сколько будет времени через 45 минут? Ответ в формате ЧЧ:ММ.", "00:25"),
        ("Which day of the year is 2026-12-31? Answer with just the number.", "365"),
        ("Високосный ли 2100 год? Ответь да или нет.", "Нет"),
        ("Является ли 2032 год високосным? Да или нет?", "Да"),
        ("Сделай аббревиатуру из первых букв слов «высшая школа экономики», заглавными.", "ВШЭ"),
        // Extraction.
        (
            "Вытащи все e-mail из письма и верни их JSON-массивом. Письмо: «Пишите в поддержку help@shop.kz или лично ivan.p@mail.ru»",
            "[\"help@shop.kz\",\"ivan.p@mail.ru\"]",
        ),
        ("Сколько ссылок в тексте? Только число. Текст: см. https://a.kz/x и https://b.org", "2"),
        ("What is the dollar amount here? Number only. Text: \"Invoice total $1,250.00 due today\"", "1250"),
        ("Find all hashtags. JSON only. Text: \"Отпуск! #море #Turkey2026\"", "[\"#море\",\"#Turkey2026\"]"),
        // Text.
        (
            "Замени слово «Москва» на «Астана» в строке «Офис в Москва-Сити, филиал в Москва». Только результат.",
            "Офис в Москва-Сити, филиал в Астана",
        ),
        ("Сделай аббревиатуру из слов «Министерство цифрового развития». Без пояснений.", "МЦР"),
        ("Remove all spaces from \"+7 701 555 12 34\". Result only.", "+77015551234"),
        // JSON by meaning.
        (
            "Вот товары: [{\"title\":\"Чай\",\"price\":1200},{\"title\":\"Кофе\",\"price\":3400}]. Какой товар самый дорогой? Ответь только значением поля title.",
            "Кофе",
        ),
        (
            "Given [{\"name\":\"Ann\",\"age\":17},{\"name\":\"Tom\",\"age\":42},{\"name\":\"Kim\",\"age\":18}], return the names of everyone at least 18 years old. JSON only.",
            "[\"Tom\",\"Kim\"]",
        ),
        (
            "Добавь в объект {\"id\":3} поле \"paid\" со значением false. Верни весь объект, только JSON.",
            "{\"id\":3,\"paid\":false}",
        ),
    ];
    let mut failures = Vec::new();
    for (q, want) in cases {
        match answer(q) {
            Ok(got) => {
                let norm = |s: &str| s.split_whitespace().collect::<String>();
                if norm(&got) != norm(want) {
                    failures.push(format!("{q}\n    want {want}\n    got  {got}"));
                }
            }
            Err(e) => failures.push(format!("{q}\n    refused: {e}")),
        }
    }
    assert!(failures.is_empty(), "{} of {} failed:\n{}", failures.len(), cases.len(), failures.join("\n"));
}

#[test]
fn near_misses_are_refused() {
    for q in [
        // An explanation is asked for: the bare number would not answer it.
        "Сколько будет 17 * 23? Объясни решение.",
        // A different conversion factor than the exact one.
        "Convert 10 miles to km (1 mile = 1.6 km).",
        // Language request, not a format.
        "Какой день недели будет 9 мая 2027? Ответь на английском.",
        // Two amounts, one asked.
        "Какая сумма в долларах в тексте? Текст: $5 за кофе и $7 за чай",
        // A field the data does not have.
        "Какой товар самый тяжёлый? [{\"title\":\"Чай\",\"price\":1200}]",
        // Unknown modifier.
        "Найди все e-mail, кроме рабочих. Текст: a@b.kz, c@d.kz",
    ] {
        assert!(answer(q).is_err(), "`{q}` must be refused, got {:?}", answer(q));
    }
}
