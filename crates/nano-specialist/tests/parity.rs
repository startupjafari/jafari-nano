//! Tokenizer parity with the Python `tokenizers` library on the real static model.
//! Skipped (passes with a note) when the model is not installed, e.g. in CI.

use nano_specialist::{StaticEmbedder, WordPieceTokenizer};
use serde_json::Value;

#[test]
fn wordpiece_ids_match_hf_tokenizers() {
    let Some(dir) = StaticEmbedder::resolve_dir(None, None) else {
        eprintln!("static embedder not installed; parity test skipped");
        return;
    };
    let tok = WordPieceTokenizer::from_file(&dir.join("tokenizer.json")).unwrap();
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/blink_parity.json")).expect("fixture is valid JSON");
    let cases = fixture["cases"].as_array().unwrap();
    assert!(cases.len() >= 20);
    for case in cases {
        let text = case["text"].as_str().unwrap();
        let expected: Vec<u32> = case["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        assert_eq!(tok.encode(text), expected, "text: {text:?}");
    }
}
