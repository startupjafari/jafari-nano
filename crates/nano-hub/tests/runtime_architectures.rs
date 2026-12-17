//! `NANO_RUNTIME_ARCHITECTURES` must be exactly what `nano-runtime` accepts: a catalog card
//! that says "runnable by the Jafari runtime" must load, and no runnable family may be
//! missing from the catalog.

use nano_hub::NANO_RUNTIME_ARCHITECTURES;
use nano_runtime::ModelConfig;
use nano_tensor::HfConfig;

fn accepts(arch: &str) -> bool {
    let json = format!(
        r#"{{"architectures":["{arch}"],"hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,
        "num_attention_heads":4,"num_key_value_heads":2,"vocab_size":100,"hidden_act":"silu"}}"#
    );
    ModelConfig::from_hf(&HfConfig::from_json(&json).unwrap()).is_ok()
}

#[test]
fn catalog_list_matches_the_runtime() {
    for a in NANO_RUNTIME_ARCHITECTURES {
        assert!(accepts(a), "{a} is listed but the runtime refuses it");
    }
    // Common decoder families the runtime does not run (llama.cpp does): never listed.
    for a in [
        "MistralForCausalLM",
        "MixtralForCausalLM",
        "Gemma2ForCausalLM",
        "Gemma3ForCausalLM",
        "Phi3ForCausalLM",
        "Qwen2MoeForCausalLM",
        "Qwen3MoeForCausalLM",
        "GPT2LMHeadModel",
        "Olmo2ForCausalLM",
    ] {
        assert_eq!(accepts(a), NANO_RUNTIME_ARCHITECTURES.contains(&a), "{a}");
    }
}
