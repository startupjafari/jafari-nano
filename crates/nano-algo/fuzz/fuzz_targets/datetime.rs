#![no_main]
use jiff::Timestamp;
use jiff::tz::TimeZone;
use libfuzzer_sys::fuzz_target;
use nano_algo::{FixedClock, Input, datetime};
use nano_core::Language;

fuzz_target!(|data: &[u8]| {
    let Ok(s) = std::str::from_utf8(data) else { return };
    if s.len() > 2000 {
        return;
    }
    let clock = FixedClock(Timestamp::from_second(1_796_212_800).unwrap().to_zoned_datetime(TimeZone::UTC));
    for lang in [Language::Ru, Language::En] {
        let _ = datetime::solve(&Input::with_language(s, lang));
        let _ = datetime::solve(&Input::with_language(s, lang).with_clock(Some(&clock)));
    }
});
