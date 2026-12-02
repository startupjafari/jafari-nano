#![no_main]
use libfuzzer_sys::fuzz_target;
use nano_algo::{Input, json};

fuzz_target!(|data: &[u8]| {
    let Ok(s) = std::str::from_utf8(data) else { return };
    if s.len() > 4000 {
        return;
    }
    // Printing round-trips exactly.
    if let Ok(v) = json::parse(s) {
        assert_eq!(json::parse(&json::minify(&v)).ok().as_ref(), Some(&v), "minify round-trip");
        assert_eq!(json::parse(&json::pretty(&v)).ok().as_ref(), Some(&v), "pretty round-trip");
        let _ = v.to_serde();
        let _ = json::schema_errors(&v, &v);
    }
    // Split in two documents: schema + instance.
    if let Some((a, b)) = s.split_once('\u{1}')
        && let (Ok(schema), Ok(inst)) = (json::parse(a), json::parse(b))
    {
        let _ = json::schema_errors(&schema, &inst);
    }
    let _ = json::solve(&Input::new(s));
});
