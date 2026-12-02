#![no_main]
use libfuzzer_sys::fuzz_target;
use nano_algo::{Input, arith};
use nano_core::Language;

fuzz_target!(|data: &[u8]| {
    let Ok(s) = std::str::from_utf8(data) else { return };
    if s.len() > 2000 {
        return;
    }
    for lang in [Language::Ru, Language::En, Language::Unknown] {
        let _ = arith::solve(&Input::with_language(s, lang));
        let _ = arith::evaluate(s, lang);
    }
});
