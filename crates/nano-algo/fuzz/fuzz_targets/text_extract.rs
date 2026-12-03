#![no_main]
use libfuzzer_sys::fuzz_target;
use nano_algo::{Input, extract, text};
use nano_core::Language;

fuzz_target!(|data: &[u8]| {
    let Ok(s) = std::str::from_utf8(data) else { return };
    if s.len() > 4000 {
        return;
    }
    for lang in [Language::Ru, Language::En] {
        let input = Input::with_language(s, lang);
        let _ = text::solve(&input);
        let _ = extract::solve(&input);
    }
});
