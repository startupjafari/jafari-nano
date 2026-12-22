//! Router behaviour through the public API: Stage 1/Stage 2 decisions, explainability,
//! forced routes, availability, history, follow-up turns, and the Phase 4 accuracy gate on
//! the held-out router test split (regression guard for the built-in classifier).

use nano_algo::AlgoExecutor;
use nano_algo::common::Module;
use nano_core::config::RouterConfig;
use nano_core::normalize::normalize;
use nano_core::{
    Attachment, Citation, HardwareProfile, Message, NormalizedRequest, Request, ResourceSnapshot, RouteKind, Router,
    TaskClass, TenantId,
};
use nano_router::{
    ATTACHMENTS, Availability, CONTEXT, FALLBACK, NanoRouter, SEMANTIC, UNSURE_REASON, algorithmic_handler,
    class_route, is_algorithmic,
};
use std::collections::BTreeSet;

fn avail() -> Availability {
    Availability { neural: true, retrieval: true, rerank: false, specialists: BTreeSet::new() }
}

fn router(a: Availability) -> NanoRouter {
    NanoRouter::new(&RouterConfig::default(), a).expect("built-in classifier")
}

fn req(text: &str) -> NormalizedRequest {
    normalize(Request::prompt(text), &HardwareProfile::B.limits())
}

#[test]
fn detector_decisions_are_certain_and_explained() {
    let r = router(avail());
    let d = r.decide(&req("Сколько будет 19 * 13? Ответь только числом."));
    assert_eq!(d.route, RouteKind::Algorithmic);
    assert_eq!(d.class, TaskClass::Arith);
    assert_eq!(d.decided_by, "detector:arith");
    assert_eq!(d.confidence, 1.0);
    assert_eq!(algorithmic_handler(&d), "arith");
    assert!(d.reasons.iter().any(|x| x.starts_with("complexity")), "{:?}", d.reasons);
    assert!(!d.alternatives.is_empty(), "Stage 2 alternatives are reported even when a detector decides");
}

#[test]
fn semantic_requests_go_to_a_wired_specialist_first() {
    let mut a = avail();
    a.specialists = ["classify".to_string(), "similarity".to_string()].into_iter().collect();
    let r = router(a);
    // A timer request quoted for intent classification is a classification.
    let d = r.decide(&req("Which intent? Options: alarm, timer, music.\nRequest: \"Start a countdown for 5 minutes\""));
    assert_eq!((d.class, d.route, d.decided_by.as_str()), (TaskClass::Classify, RouteKind::Specialist, SEMANTIC));
    let d = r.decide(&req("Do these mean the same?\n1) The bus leaves at 9:00.\n2) At 10:00 the bus departs."));
    assert_eq!((d.class, d.route), (TaskClass::Similarity, RouteKind::Specialist));
    // Without the specialist the detector stays silent.
    let d = router(avail()).decide(&req("Which intent? Options: alarm, timer, music.\nRequest: \"Wake me at 7\""));
    assert_ne!(d.decided_by, SEMANTIC);
    // An ordinary question is not a classification.
    let d = r.decide(&req("Сколько будет 19 * 13? Ответь только числом."));
    assert_eq!(d.decided_by, "detector:arith");
}

fn with_attachment(text: &str, whole: bool) -> NormalizedRequest {
    let mut r = Request::prompt(text);
    r.attachments.push(Attachment {
        document_id: "doc_1".into(),
        name: "notes.txt".into(),
        whole,
        excerpts: vec![Citation {
            document_id: "doc_1".into(),
            source: "notes.txt".into(),
            chunk_id: "doc_1#0".into(),
            text: "Выручка за май: 120 000.".into(),
            start: 0,
            end: 10,
            score: 1.0,
        }],
    });
    normalize(r, &HardwareProfile::B.limits())
}

#[test]
fn attached_files_go_to_a_model_whatever_the_question() {
    let r = router(avail());
    // Arithmetic, a plain question and a knowledge-base cue: with an attachment, all are
    // answered by a model from the file (no Algorithmic Engine, no knowledge-base search).
    for (text, whole) in [
        ("Сколько будет 19 * 13? Ответь только числом.", true),
        ("О чём этот файл?", false),
        ("Что сказано в документах про выручку?", false),
        ("summarize", true),
    ] {
        let d = r.decide(&with_attachment(text, whole));
        assert_eq!(d.route, RouteKind::Neural, "{text}");
        assert_eq!(d.class, TaskClass::DocQa, "{text}");
        assert_eq!(d.decided_by, ATTACHMENTS, "{text}");
        assert_eq!(d.confidence, 1.0);
        assert!(d.reasons[0].contains("1 attached file(s)"), "{:?}", d.reasons);
    }
    // Without attachments the same arithmetic stays algorithmic.
    assert_eq!(r.decide(&req("Сколько будет 19 * 13? Ответь только числом.")).route, RouteKind::Algorithmic);
}

#[test]
fn classifier_decisions_carry_probabilities() {
    let r = router(avail());
    let d = r.decide(&req("Переведи на английский: «Кошка спит на диване.»"));
    assert_eq!(d.class, TaskClass::Translate);
    assert_eq!(d.route, RouteKind::Neural);
    assert_eq!(d.decided_by, "classifier");
    assert!(d.confidence > 0.5 && d.confidence <= 1.0);
    assert!(d.reasons[0].starts_with("classifier: translate p="), "{:?}", d.reasons);
    let mut last = d.confidence;
    for (_, p) in &d.alternatives {
        assert!(*p <= last, "alternatives are ranked");
        last = *p;
    }
}

#[test]
fn word_problems_never_take_the_algorithmic_route_directly() {
    // R-04: a math word problem has no grammar in the Algorithmic Engine; the classifier
    // alone must not send it there (HYBRID/NEURAL is decided by the planner).
    let r = router(avail());
    let d = r.decide(&req("У Маши было 5 яблок, она купила ещё 3 пакета по 4 яблока. Сколько яблок у Маши?"));
    assert_eq!(d.class, TaskClass::MathWord, "{:?}", d.reasons);
    assert_ne!(d.route, RouteKind::Algorithmic);
}

#[test]
fn forced_route_is_obeyed_and_explained() {
    let r = router(avail());
    let mut q = Request::prompt("Сколько будет 2 + 2?");
    q.force_route = Some(RouteKind::Neural);
    let d = r.decide(&normalize(q, &HardwareProfile::B.limits()));
    assert_eq!(d.route, RouteKind::Neural);
    assert_eq!(d.decided_by, "forced");
    assert!(d.reasons.iter().any(|x| x.contains("route forced")), "{:?}", d.reasons);
}

#[test]
fn unavailable_components_are_routed_around() {
    let none = Availability { neural: false, retrieval: false, rerank: false, specialists: BTreeSet::new() };
    let r = router(none);
    let d = r.decide(&req("Найди в базе знаний заметки про отпуск"));
    // An explicit search stays a search (a model must not invent search results); the
    // decision says why it will fail.
    assert_eq!(d.class, TaskClass::Search);
    assert_eq!(d.route, RouteKind::Retrieval);
    assert!(d.reasons.iter().any(|x| x.contains("search cannot run")), "{:?}", d.reasons);
    // A question about "our handbook" degrades to answering without documents.
    let d = r.decide(&req("Сколько дней отпуска положено согласно нашему регламенту?"));
    assert_eq!(d.class, TaskClass::DocQa);
    assert_eq!(d.route, RouteKind::Neural);
    assert!(d.reasons.iter().any(|x| x.contains("no generative model")), "{:?}", d.reasons);
    // ALGORITHMIC needs neither.
    assert_eq!(r.decide(&req("Переведи 5 км в мили")).route, RouteKind::Algorithmic);
}

#[test]
fn history_is_bounded_and_aggregated() {
    let cfg = RouterConfig { history_size: 3, ..RouterConfig::default() };
    let r = NanoRouter::new(&cfg, avail()).unwrap();
    let snap = ResourceSnapshot::default();
    for (i, t) in
        ["Сколько будет 2 + 3?", "Переведи на английский: «дом»", "Сколько будет 7 * 6?", "Напиши стих про осень"]
            .iter()
            .enumerate()
    {
        let mut q = Request::prompt(*t);
        q.tenant = TenantId::new(if i % 2 == 0 { "a" } else { "b" });
        r.route(&normalize(q, &HardwareProfile::B.limits()), &snap);
    }
    assert_eq!(r.history(10, None).len(), 3, "bounded by history_size");
    assert!(r.history(10, Some("a")).iter().all(|d| d.tenant == "a"));
    let s = r.stats();
    assert_eq!(s.decisions, 4, "stats count every decision, not only the retained ones");
    assert_eq!(s.by_route.get("algorithmic"), Some(&2));
    assert!(s.classifier_bytes > 0 && s.classifier_bytes <= 10 * 1024 * 1024, "classifier ≤ 10 MB");
    // `decide` does not record.
    r.decide(&req("Сколько будет 1 + 1?"));
    assert_eq!(r.stats().decisions, 4);
}

/// Phase 4 exit gate on `datasets/router/test.jsonl` (held-out templates, hard negatives):
/// false ALGORITHMIC ≤ 0.5 % and effective route accuracy ≥ 95 % (an algorithmic-class
/// task routed elsewhere counts as correct only if the class module itself refuses it).
#[test]
fn router_test_split_meets_the_exit_criteria() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../datasets/router/test.jsonl");
    let raw = std::fs::read_to_string(path).expect("datasets/router/test.jsonl");
    let a = avail();
    let r = router(a.clone());
    let algo = AlgoExecutor::new();
    let (mut n, mut ok, mut eff, mut non_algo, mut false_algo) = (0usize, 0usize, 0usize, 0usize, 0usize);
    for line in raw.lines().filter(|l| !l.trim().is_empty()) {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        let input = v["input"].as_str().unwrap();
        let text = match v["context"].as_str() {
            Some(c) if !c.is_empty() => format!("{c}\n\n{input}"),
            _ => input.to_string(),
        };
        let class: TaskClass = serde_json::from_value(v["class"].clone()).unwrap();
        let want = class_route(class, &a).0;
        let q = req(&text);
        let d = r.decide(&q);
        n += 1;
        ok += usize::from(d.route == want);
        if is_algorithmic(class) {
            let refused = d.route != RouteKind::Algorithmic
                && !Module::ALL
                    .iter()
                    .find(|m| m.class() == class)
                    .is_some_and(|m| algo.run(m.as_str(), &q.text, q.language).is_ok());
            eff += usize::from(d.route == want || refused);
        } else {
            non_algo += 1;
            false_algo += usize::from(d.route == RouteKind::Algorithmic);
            eff += usize::from(d.route == want);
        }
    }
    assert!(n >= 1000, "test split has {n} rows");
    let strict = ok as f64 / n as f64;
    let effective = eff as f64 / n as f64;
    let fa = false_algo as f64 / non_algo as f64;
    eprintln!("router test: n={n} strict={strict:.4} effective={effective:.4} false_algorithmic={fa:.4}");
    assert!(fa <= 0.005, "false ALGORITHMIC {fa:.4} > 0.5 %");
    assert!(effective >= 0.95, "effective route accuracy {effective:.4} < 95 %");
}

fn conversation(turns: &[&str]) -> NormalizedRequest {
    let mut q = Request::prompt(*turns.last().unwrap());
    q.messages = turns
        .iter()
        .enumerate()
        .flat_map(|(i, t)| {
            let user = Message::user(*t);
            if i + 1 < turns.len() { vec![user, Message::assistant("…")] } else { vec![user] }
        })
        .collect();
    normalize(q, &HardwareProfile::B.limits())
}

#[test]
fn unsure_follow_ups_are_classified_with_the_previous_user_message() {
    let r = router(avail());
    let q = conversation(&["Сколько дней между 1 марта 2026 и 15 апреля 2026 года?", "а до 1 июня?"]);
    let (_, alone) = r.classify(&q).top();
    assert!(alone < RouterConfig::default().min_confidence, "precondition: the last message alone is unsure ({alone})");
    let d = r.decide(&q);
    assert_eq!(d.decided_by, CONTEXT, "{:?}", d.reasons);
    assert_eq!(d.class, TaskClass::DateTime);
    assert!(d.confidence > alone && d.confidence >= RouterConfig::default().min_confidence);
    assert!(d.reasons[0].starts_with("follow-up: the last message alone is unsure"), "{:?}", d.reasons);
    // The Algorithmic Engine would only see "а до 1 июня?": no ALGORITHMIC route from context.
    assert_eq!(d.route, RouteKind::Neural);
    assert!(d.reasons.iter().any(|x| x.contains("sees only the last message")), "{:?}", d.reasons);
    // The same last message on its own is a plain fallback.
    let single = r.decide(&req("а до 1 июня?"));
    assert_eq!(single.decided_by, FALLBACK);
    assert!(single.reasons[0].starts_with(UNSURE_REASON), "{:?}", single.reasons);
    assert!(r.classify_with_context(&req("а до 1 июня?")).is_none(), "no earlier user message");
}

#[test]
fn follow_ups_keep_the_last_message_result_unless_context_is_more_confident() {
    let r = router(avail());
    // The live docker follow-up: the conversation does not make the classifier surer, so the
    // decision stays the last-message fallback (the planner then uses the mode tier and the
    // full output budget).
    let q = conversation(&[
        "Как посмотреть логи в docker контейнере pension-api?",
        "А как показать только последние 100 строк и с отметками времени?",
    ]);
    let (alone_class, alone) = r.classify(&q).top();
    let (_, with_context) = r.classify_with_context(&q).unwrap().top();
    assert!(alone < RouterConfig::default().min_confidence && with_context <= alone, "precondition");
    let d = r.decide(&q);
    assert_eq!((d.class, d.decided_by.as_str(), d.confidence), (alone_class, FALLBACK, alone));
    // A confident last message is never re-classified, and detectors read only the last message.
    let d = r.decide(&conversation(&["Сколько будет 19 * 13?", "Напиши стих про осень"]));
    assert_eq!(d.decided_by, "classifier", "{:?}", d.reasons);
    assert_ne!(d.route, RouteKind::Algorithmic);
    let d = r.decide(&conversation(&["Напиши стих про осень", "Сколько будет 19 * 13? Ответь только числом."]));
    assert_eq!(d.decided_by, "detector:arith");
}
