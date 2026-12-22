//! The semantic specialist on the real static model with our own real-user formulations
//! (`examples/semantic_probe.jsonl`, not benchmark tasks): it may refuse, it must not be
//! wrong. Skipped (passes with a note) when the model is not installed, e.g. in CI.

use nano_specialist::StaticEmbedder;
use nano_specialist::semantic::{SemanticModel, Task};
use serde_json::Value;
use std::sync::Arc;

#[test]
fn probe_answers_are_right_or_refused() {
    let Some(dir) = StaticEmbedder::resolve_dir(None, None) else {
        eprintln!("static embedder not installed; semantic probe skipped");
        return;
    };
    let model = SemanticModel::new(Arc::new(StaticEmbedder::load(&dir).unwrap()));
    let (mut answered, mut wrong) = (0, Vec::new());
    for line in include_str!("../examples/semantic_probe.jsonl").lines().filter(|l| !l.trim().is_empty()) {
        let v: Value = serde_json::from_str(line).unwrap();
        let task = Task::from_class(v["class"].as_str().unwrap()).unwrap();
        let input = v["input"].as_str().unwrap();
        let Ok(d) = model.answer(task, input) else { continue };
        answered += 1;
        let got = d.answer.to_lowercase();
        let ok = v["expected"].as_str().is_some_and(|e| {
            let e = e.to_lowercase();
            got == e || (got.starts_with(&e) && !got[e.len()..].chars().next().is_some_and(char::is_alphanumeric))
        });
        if !ok {
            wrong.push(format!("{}: {:?} ({})", v["id"], d.answer, d.reason));
        }
    }
    assert!(wrong.is_empty(), "wrong answers: {wrong:#?}");
    // The probe is not all refusals.
    assert!(answered >= 10, "only {answered} answered");
}
