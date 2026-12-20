//! AlgoExecutor / detectors / validators through the nano-core contracts.

use jiff::Timestamp;
use jiff::tz::TimeZone;
use nano_algo::validate;
use nano_algo::{AlgoExecutor, FixedClock, detect, detect_with_clock};
use nano_core::normalize::normalize;
use nano_core::{
    CancellationToken, ExecCtx, Executor, HardwareProfile, NanoError, NormalizedRequest, Output, Request, RouteKind,
    Step, StepKind, StepOutput, TaskClass, Verdict,
};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn req(text: &str) -> NormalizedRequest {
    normalize(Request::prompt(text), &HardwareProfile::B.limits())
}

fn ctx(text: &str) -> ExecCtx {
    ExecCtx {
        request: Arc::new(req(text)),
        cancel: CancellationToken::new(),
        deadline: Instant::now() + Duration::from_secs(5),
        sink: None,
        previous: Vec::new(),
    }
}

fn step(handler: &str) -> Step {
    Step { kind: StepKind::Algorithmic { handler: handler.into() }, timeout_ms: 1000 }
}

async fn run(ex: &AlgoExecutor, handler: &str, text: &str) -> Result<StepOutput, NanoError> {
    ex.execute(&step(handler), &ctx(text)).await
}

#[tokio::test]
async fn auto_handler_answers_each_module() {
    let ex = AlgoExecutor::new();
    assert_eq!(ex.route(), RouteKind::Algorithmic);
    let cases = [
        ("Сколько будет 2 + 2 * 2?", "algo.arith", "6"),
        ("what is 15% of 80", "algo.arith", "12"),
        ("какой день недели был 1 марта 2024 года", "algo.datetime", "пятница"),
        ("convert 100 °C to °F", "algo.units", "212 °F"),
        ("переверни строку: привет", "algo.text", "тевирп"),
        ("извлеки email: пишите на a.b@example.com или c@d.org", "algo.extract", r#"["a.b@example.com","c@d.org"]"#),
    ];
    for (q, executor, expected) in cases {
        let out = run(&ex, "auto", q).await.unwrap_or_else(|e| panic!("`{q}`: {e}"));
        assert_eq!(out.executor, executor, "{q}");
        assert_eq!(out.output.to_text(), expected, "{q}");
        assert_eq!(out.confidence, 1.0);
        assert!(out.model.is_none());
    }
    // JSON transforms come back as structured output.
    let out = run(&ex, "auto", "отсортируй ключи JSON {\"b\": 1, \"a\": [1, 2]}").await.unwrap();
    assert_eq!(out.executor, "algo.json");
    assert_eq!(out.output, Output::Json(serde_json::json!({"a": [1, 2], "b": 1})));
    // Pretty printing is text (the layout is the answer).
    let out = run(&ex, "auto", "pretty-print JSON {\"a\":1}").await.unwrap();
    assert_eq!(out.output, Output::Text("{\n  \"a\": 1\n}".into()));
}

#[tokio::test]
async fn named_handlers_and_errors() {
    let ex = AlgoExecutor::new();
    assert_eq!(run(&ex, "arith", "2^10").await.unwrap().output.to_text(), "1024");
    assert_eq!(run(&ex, "unit_convert", "1 mile in km").await.unwrap().output.to_text(), "1.609344 km");
    // The named module does not apply.
    assert!(matches!(run(&ex, "units", "2^10").await, Err(NanoError::NotApplicable { .. })));
    assert!(matches!(run(&ex, "nope", "2^10").await, Err(NanoError::InvalidInput(_))));
    // Not algorithmic at all / ambiguous.
    assert!(matches!(run(&ex, "auto", "напиши стихотворение").await, Err(NanoError::NotApplicable { .. })));
    assert!(matches!(run(&ex, "auto", "sqrt(2)").await, Err(NanoError::NotApplicable { .. })));
    // Division by zero is an answer, not a failure.
    let out = run(&ex, "auto", "5 / 0").await.unwrap();
    assert!(
        out.output.to_text().starts_with("Division by zero") || out.output.to_text().starts_with("Деление на ноль")
    );
    // Wrong step kind and cancellation.
    let neural = Step { kind: StepKind::Specialist { name: "x".into() }, timeout_ms: 1 };
    assert!(matches!(ex.execute(&neural, &ctx("2+2")).await, Err(NanoError::InvalidInput(_))));
    let c = ctx("2+2");
    c.cancel.cancel();
    assert!(matches!(ex.execute(&step("auto"), &c).await, Err(NanoError::Cancelled)));
}

#[tokio::test]
async fn previous_formal_step_is_computed() {
    let ex = AlgoExecutor::new();
    let mut c = ctx("В корзине 17 ящиков по 23 яблока. Сколько всего яблок?");
    c.previous.push(StepOutput {
        output: Output::Text("17 * 23".into()),
        executor: "llm.fast".into(),
        confidence: 0.7,
        model: None,
        gen_stats: None,
        elapsed_ms: 1.0,
    });
    let out = ex.execute(&step("arith"), &c).await.unwrap();
    assert_eq!(out.output.to_text(), "391");
}

#[tokio::test]
async fn relative_dates_need_a_clock() {
    let q = "какой день недели будет через 10 дней";
    assert!(matches!(run(&AlgoExecutor::new(), "auto", q).await, Err(NanoError::NotApplicable { .. })));
    // 2026-12-02 12:00:00 UTC.
    let now = Timestamp::from_second(1_796_212_800).unwrap().to_zoned_datetime(TimeZone::UTC);
    let ex = AlgoExecutor::with_clock(Arc::new(FixedClock(now.clone())));
    assert_eq!(run(&ex, "auto", q).await.unwrap().output.to_text(), "суббота (2026-12-12)");
    assert!(detect(&req(q)).is_none());
    assert_eq!(detect_with_clock(&req(q), &FixedClock(now)).unwrap().class, TaskClass::DateTime);
}

#[test]
fn detection_on_normalized_requests() {
    let d = detect(&req("Сколько будет 123456789 * 987654321?")).unwrap();
    assert_eq!((d.class, d.handler), (TaskClass::Arith, "arith"));
    assert!(!d.reason.is_empty());
    assert_eq!(detect(&req("100 USD to EUR")), None);
    assert_eq!(detect(&req("Объясни, почему 2+2=4")), None);
}

#[test]
fn validators_have_names_and_stay_in_domain() {
    let all = validate::all();
    let names: Vec<&str> = all.iter().map(|v| v.name()).collect();
    assert_eq!(names, ["json_schema", "arith_recompute", "language_match", "format_length"]);
    let r = req("Расскажи сказку");
    let out = StepOutput {
        output: Output::Text("Жили-были дед и баба.".into()),
        executor: "llm.standard".into(),
        confidence: 0.6,
        model: None,
        gen_stats: None,
        elapsed_ms: 0.0,
    };
    let verdicts: Vec<Verdict> = all.iter().map(|v| v.validate(TaskClass::ChatSimple, &r, &out)).collect();
    assert_eq!(verdicts, [Verdict::Unknown, Verdict::Unknown, Verdict::Pass, Verdict::Unknown]);
}

/// Regressions from out-of-distribution phrasing (datasets/quality/jafari-mix): modifiers the
/// engine does not interpret must refuse, presentation instructions must be honoured.
#[tokio::test]
async fn out_of_distribution_phrasing() {
    let ex = AlgoExecutor::new();
    let ok = [
        ("Сколько будет 75% от 280? Ответь только числом.", "210"),
        ("Is 1900 a leap year? Answer yes or no.", "No"),
        ("Какая дата будет через 206 дней после 2027-09-10? Ответь в формате ГГГГ-ММ-ДД.", "2028-04-03"),
        ("Сколько дней проходит между 2026-01-24 и 2026-03-04? Ответь только числом.", "39"),
        ("How many times does the letter \"e\" occur in the word \"candle\"?", "1 time"),
        (
            "Capitalize the first letter of every word: \"harbor orange planet\". Answer with the result only.",
            "Harbor Orange Planet",
        ),
        ("Преобразуй в верхний регистр: «кошка город». Ответь только результатом.", "КОШКА ГОРОД"),
        ("How many elements are in the array \"items\"? JSON: {\"items\":[1,2,3]}. Answer with a number only.", "3"),
        ("Выпиши первый адрес электронной почты из текста: a@b.co, c@d.org", "a@b.co"),
        ("Make an acronym from the first letters of \"orange window silver\" in capital letters.", "OWS"),
    ];
    for (q, expected) in ok {
        let out = run(&ex, "auto", q).await.unwrap_or_else(|e| panic!("`{q}`: {e}"));
        assert_eq!(out.output.to_text(), expected, "{q}");
    }
    let refuse = [
        // Selections and edits the modules do not define (since TD-058 "first", acronyms and
        // removing one field are supported; these near misses are not).
        "Выпиши второй адрес электронной почты из текста: a@b.co, c@d.org",
        "Составь аббревиатуру из последних букв слов «река школа город».",
        "Удали поля \"age\" и \"name\" из объекта JSON {\"name\":\"A\",\"age\":3}",
        "What is 10/3? Answer with a number only.",
        "Сколько будет 2+2? Ответь да или нет.",
    ];
    for q in refuse {
        assert!(
            matches!(run(&ex, "auto", q).await, Err(NanoError::NotApplicable { .. })),
            "`{q}` must be NotApplicable"
        );
    }
}
