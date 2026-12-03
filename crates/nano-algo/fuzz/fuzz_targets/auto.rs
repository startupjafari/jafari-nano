#![no_main]
//! Whole engine: detectors, `auto` handler with presentation instructions, validators.
use libfuzzer_sys::fuzz_target;
use nano_algo::{AlgoExecutor, detect, validate};
use nano_core::normalize::normalize;
use nano_core::{HardwareProfile, Output, Request, StepOutput, TaskClass};

fuzz_target!(|data: &[u8]| {
    let Ok(s) = std::str::from_utf8(data) else { return };
    if s.len() > 2000 {
        return;
    }
    // "request \u{1} model answer"
    let (q, a) = s.split_once('\u{1}').unwrap_or((s, s));
    let req = normalize(Request::prompt(q), &HardwareProfile::B.limits());
    let _ = detect(&req);
    let _ = AlgoExecutor::new().run("auto", &req.text, req.language);
    let out = StepOutput {
        output: Output::Text(a.to_string()),
        executor: "llm.fuzz".into(),
        confidence: 0.5,
        model: None,
        gen_stats: None,
        elapsed_ms: 0.0,
    };
    for v in validate::all() {
        let _ = v.validate(TaskClass::ChatSimple, &req, &out);
        let _ = v.validate(TaskClass::Arith, &req, &out);
    }
});
