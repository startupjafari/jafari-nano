//! Chat prompt formatting for the Jafari runtime without a Jinja engine.
//!
//! Hugging Face models ship a Jinja `chat_template` in `tokenizer_config.json`. Rendering
//! arbitrary Jinja correctly needs a template engine; the families this runtime runs
//! (Qwen2/2.5, Qwen3, SmolLM2-Instruct) all use **ChatML** and differ only in two details
//! that are read from the template text:
//!
//! - a *default system prompt* inserted when the conversation does not start with a system
//!   message (SmolLM2: "You are a helpful AI assistant named SmolLM, …"; Qwen2.5:
//!   "You are a helpful assistant."; Qwen3: none) — taken from the template's literal
//!   `<|im_start|>system\n…<|im_end|>` string;
//! - the Qwen3 *thinking switch*: with `enable_thinking = false` the template appends an
//!   empty `<think>\n\n</think>\n\n` block to the generation prompt, and reasoning is
//!   stripped from earlier assistant turns.
//!
//! Any other template (Llama-3 headers, Mistral `[INST]`, Gemma turns, …) is *not*
//! guessed: the model is offered for raw completion only and chat requests are refused
//! with a clear error. Tool calls are not part of `GenRequest`, so the tool branches of the
//! templates are not needed.

use nano_core::{Message, Role};

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

/// How a model's conversation is turned into a prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatFormat {
    /// `<|im_start|>{role}\n{content}<|im_end|>\n` per message, then
    /// `<|im_start|>assistant\n`.
    ChatMl {
        /// Inserted as the first message when the conversation has no leading system message.
        default_system: Option<String>,
        /// The template has Qwen3's `enable_thinking` switch.
        thinking_switch: bool,
    },
}

impl ChatFormat {
    /// Recognize the template. `Ok(None)`: no template (a base model — completion only);
    /// `Err(reason)`: a template this code does not render.
    pub fn detect(template: Option<&str>) -> Result<Option<ChatFormat>, String> {
        let Some(t) = template else { return Ok(None) };
        if t.contains(IM_START) && t.contains(IM_END) {
            return Ok(Some(ChatFormat::ChatMl {
                default_system: default_system(t),
                thinking_switch: t.contains("enable_thinking"),
            }));
        }
        let family = if t.contains("<|start_header_id|>") {
            "Llama-3 headers"
        } else if t.contains("[INST]") {
            "[INST] (Llama-2/Mistral)"
        } else if t.contains("<start_of_turn>") {
            "Gemma turns"
        } else {
            "unrecognized"
        };
        Err(format!("chat template ({family}) is not rendered by the Jafari runtime; only ChatML is"))
    }

    /// Special tokens the tokenizer must know for this format.
    pub fn required_tokens(&self) -> &'static [&'static str] {
        match self {
            ChatFormat::ChatMl { .. } => &[IM_START, IM_END],
        }
    }

    /// Token texts that end an assistant turn.
    pub fn stop_tokens(&self) -> &'static [&'static str] {
        match self {
            ChatFormat::ChatMl { .. } => &[IM_END],
        }
    }

    /// The prompt for `messages`, ending with the assistant generation prompt.
    pub fn render(&self, messages: &[Message], thinking: bool) -> String {
        match self {
            ChatFormat::ChatMl { default_system, thinking_switch } => {
                let mut out = String::new();
                if messages.first().is_none_or(|m| m.role != Role::System)
                    && let Some(sys) = default_system
                {
                    push_turn(&mut out, "system", sys);
                }
                for m in messages {
                    let role = match m.role {
                        Role::System => "system",
                        Role::User => "user",
                        Role::Assistant => "assistant",
                    };
                    let content = if *thinking_switch && m.role == Role::Assistant {
                        strip_reasoning(&m.content)
                    } else {
                        m.content.as_str()
                    };
                    push_turn(&mut out, role, content);
                }
                out.push_str(IM_START);
                out.push_str("assistant\n");
                if *thinking_switch && !thinking {
                    out.push_str(THINK_OPEN);
                    out.push_str("\n\n");
                    out.push_str(THINK_CLOSE);
                    out.push_str("\n\n");
                }
                out
            }
        }
    }
}

fn push_turn(out: &mut String, role: &str, content: &str) {
    out.push_str(IM_START);
    out.push_str(role);
    out.push('\n');
    out.push_str(content);
    out.push_str(IM_END);
    out.push('\n');
}

/// Qwen3 keeps only the answer of earlier assistant turns (`content.split('</think>')[-1]
/// .lstrip('\n')` in its template).
pub(crate) fn strip_reasoning(content: &str) -> &str {
    match content.rfind(THINK_CLOSE) {
        Some(i) => content[i + THINK_CLOSE.len()..].trim_start_matches('\n'),
        None => content,
    }
}

/// The literal default system prompt of a ChatML template: a string literal
/// `<|im_start|>system\n<text><|im_end|>` whose text is not an expression (`'`, `"`, `+`,
/// `{`, `}` would mean it is built from message content).
pub(crate) fn default_system(t: &str) -> Option<String> {
    let marker = "<|im_start|>system";
    for (i, _) in t.match_indices(marker) {
        let rest = &t[i + marker.len()..];
        // The newline is a real character (JSON-decoded `\n` in a Jinja literal) or the
        // two-character Jinja escape `\n`.
        let Some(rest) = rest.strip_prefix('\n').or_else(|| rest.strip_prefix("\\n")) else { continue };
        let Some(end) = rest.find(IM_END) else { continue };
        let body = &rest[..end];
        if body.trim().is_empty() || body.contains(['\'', '"', '+', '{', '}']) {
            continue;
        }
        return Some(body.replace("\\n", "\n"));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    // Verbatim from the models' tokenizer_config.json (JSON-decoded).
    const SMOLLM2: &str = "{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}{{ '<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n' }}{% endif %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}";
    const QWEN25_PART: &str = "{%- else %}\n    {%- if messages[0]['role'] == 'system' %}\n        {{- '<|im_start|>system\\n' + messages[0]['content'] + '<|im_end|>\\n' }}\n    {%- else %}\n        {{- '<|im_start|>system\\nYou are a helpful assistant.<|im_end|>\\n' }}\n    {%- endif %}\n{%- endif %}";
    const QWEN3_PART: &str = "{%- if messages[0].role == 'system' %}\n        {{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}\n    {%- endif %}{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n' }}\n    {%- if enable_thinking is defined and enable_thinking is false %}\n        {{- '<think>\\n\\n</think>\\n\\n' }}\n    {%- endif %}\n{%- endif %}";

    #[test]
    fn smollm2_matches_hf_rendering() {
        let f = ChatFormat::detect(Some(SMOLLM2)).unwrap().unwrap();
        let p = f.render(&[Message::user("What is 2+2?")], false);
        // What `tokenizer.apply_chat_template(..., add_generation_prompt=True)` produces.
        assert_eq!(
            p,
            "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n\
             <|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n"
        );
        let p = f.render(&[Message::system("Be brief."), Message::user("Hi")], false);
        assert_eq!(
            p,
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn qwen_defaults_and_thinking_switch() {
        let q25 = ChatFormat::detect(Some(QWEN25_PART)).unwrap().unwrap();
        assert_eq!(
            q25,
            ChatFormat::ChatMl { default_system: Some("You are a helpful assistant.".into()), thinking_switch: false }
        );
        let q3 = ChatFormat::detect(Some(QWEN3_PART)).unwrap().unwrap();
        assert_eq!(q3, ChatFormat::ChatMl { default_system: None, thinking_switch: true });
        let msgs = [Message::user("a"), Message::assistant("<think>\nhmm\n</think>\n\nb"), Message::user("c")];
        assert_eq!(
            q3.render(&msgs, false),
            "<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\nb<|im_end|>\n<|im_start|>user\nc<|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        assert!(q3.render(&msgs, true).ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn other_templates_are_refused_and_none_is_completion_only() {
        assert_eq!(ChatFormat::detect(None), Ok(None));
        let llama3 = "{{ '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' }}";
        assert!(ChatFormat::detect(Some(llama3)).unwrap_err().contains("Llama-3"));
        assert!(ChatFormat::detect(Some("[INST] {{ m }} [/INST]")).is_err());
    }
}
