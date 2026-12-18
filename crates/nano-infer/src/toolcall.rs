//! Tool (function) calling without a Jinja engine: render a conversation with tool
//! definitions into the raw prompt a model family was trained on, and parse tool calls back
//! out of the generated text.
//!
//! Neither backend applies a chat template with tools: llama-server runs without `--jinja`
//! (TD: templates from untrusted GGUF files are not executed), and the Jafari runtime renders
//! ChatML in code (`neural::chat`). Tool requests therefore go to both backends as a **raw
//! prompt** (`GenRequest::prompt`: llama-server `/completion`, the runtime's completion
//! path) rendered here. Three formats are known:
//!
//! - [`ToolFormat::Hermes`] — ChatML models (Qwen2/2.5, Qwen3, SmolLM2): a `# Tools` system
//!   block with `<tools>…</tools>` JSON signatures, calls as `<tool_call>{json}</tool_call>`,
//!   results as `<tool_response>` inside a user turn. Byte-for-byte what the Qwen2.5 and
//!   Qwen3 templates render (tests below compare with the templates' output).
//! - [`ToolFormat::Llama3`] — Llama 3.1/3.2 JSON tool calling: signatures in the first user
//!   message, calls as `{"name": …, "parameters": …}`, results in `ipython` turns.
//! - [`ToolFormat::Generic`] — anything else (no template, unknown template): a plain
//!   `User:` / `Assistant:` transcript with the Hermes instructions. Base models follow it
//!   poorly; it exists so a tool request never fails just because the family is unknown.
//!
//! Parsing is defensive: output and argument sizes are bounded, invalid JSON or an unknown
//! tool name turns the text back into plain content, nothing panics.

use crate::ModelRecord;
use nano_core::{ModelFormat, NanoError, NanoResult};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Outputs longer than this are not searched for tool calls (plain content).
pub const MAX_PARSE_BYTES: usize = 256 * 1024;
/// Tool calls taken from one answer; the rest stays content.
pub const MAX_TOOL_CALLS: usize = 8;
/// Serialized arguments of one call.
pub const MAX_ARGUMENT_BYTES: usize = 32 * 1024;
/// Length of a tool name (OpenAI: `^[a-zA-Z0-9_-]{1,64}$`).
pub const MAX_NAME_LEN: usize = 64;

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const CALL_OPEN: &str = "<tool_call>";
const CALL_CLOSE: &str = "</tool_call>";
const PYTHON_TAG: &str = "<|python_tag|>";
const HEADER: &str = "<|start_header_id|>";
const HEADER_END: &str = "<|end_header_id|>\n\n";
const EOT: &str = "<|eot_id|>";

/// A function the model may call (OpenAI `tools[].function`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    #[serde(default)]
    pub description: String,
    /// JSON Schema of the arguments object.
    #[serde(default = "empty_object_schema")]
    pub parameters: Value,
}

fn empty_object_schema() -> Value {
    serde_json::json!({"type": "object", "properties": {}})
}

/// A call the model made (or one from the conversation history).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// Always a JSON object.
    pub arguments: Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TurnRole {
    System,
    User,
    Assistant,
    Tool,
}

/// One message of a conversation that may contain tool calls and tool results.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Turn {
    pub role: TurnRole,
    #[serde(default)]
    pub content: String,
    /// Assistant turns: the calls it made.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// Tool turns: the call this result answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Tool turns: the tool's name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl Turn {
    pub fn new(role: TurnRole, content: impl Into<String>) -> Self {
        Turn { role, content: content.into(), tool_calls: Vec::new(), tool_call_id: None, name: None }
    }
    pub fn system(content: impl Into<String>) -> Self {
        Turn::new(TurnRole::System, content)
    }
    pub fn user(content: impl Into<String>) -> Self {
        Turn::new(TurnRole::User, content)
    }
    pub fn assistant(content: impl Into<String>, tool_calls: Vec<ToolCall>) -> Self {
        Turn { tool_calls, ..Turn::new(TurnRole::Assistant, content) }
    }
    pub fn tool(call_id: impl Into<String>, name: impl Into<String>, content: impl Into<String>) -> Self {
        Turn { tool_call_id: Some(call_id.into()), name: Some(name.into()), ..Turn::new(TurnRole::Tool, content) }
    }
}

/// OpenAI `tool_choice`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ToolChoice {
    /// The model decides.
    #[default]
    Auto,
    /// No calls: tools are left out of the prompt and the output is not parsed.
    None,
    /// At least one call: the answer is started with the call opener.
    Required,
    /// Exactly this function: the answer is started with the call up to its arguments.
    Function(String),
}

/// How tools are presented to a model family (see the module docs).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolFormat {
    Hermes {
        /// System prompt inserted when the conversation has none (from the template).
        default_system: Option<String>,
        /// Qwen3's `enable_thinking` switch (tool turns run with thinking off).
        thinking_switch: bool,
    },
    Llama3,
    Generic,
}

impl ToolFormat {
    /// Pick the format from the model's chat template text.
    pub fn detect(template: Option<&str>) -> ToolFormat {
        match template {
            Some(t) if t.contains(IM_START) && t.contains(IM_END) => ToolFormat::Hermes {
                default_system: crate::neural::chat::default_system(t),
                thinking_switch: t.contains("enable_thinking"),
            },
            Some(t) if t.contains(HEADER) && t.contains("<|end_header_id|>") => ToolFormat::Llama3,
            _ => ToolFormat::Generic,
        }
    }

    /// Short name for responses and logs (`hermes`, `llama3`, `generic`).
    pub fn name(&self) -> &'static str {
        match self {
            ToolFormat::Hermes { .. } => "hermes",
            ToolFormat::Llama3 => "llama3",
            ToolFormat::Generic => "generic",
        }
    }

    fn thinking_switch(&self) -> bool {
        matches!(self, ToolFormat::Hermes { thinking_switch: true, .. })
    }
}

/// The chat template of a registered model, read from its files (bounded reads). `None`:
/// no template (base model) or a format without local files.
pub fn chat_template(record: &ModelRecord) -> NanoResult<Option<String>> {
    let Some(path) = record.path.as_deref() else { return Ok(None) };
    match record.spec.format {
        ModelFormat::Gguf => {
            let f = crate::gguf::read_file(path)?;
            Ok(f.get("tokenizer.chat_template").and_then(|v| v.as_str()).map(str::to_string))
        }
        ModelFormat::Safetensors | ModelFormat::Jng => {
            let c = crate::neural::probe::Container::open(record.spec.format, path)?;
            Ok(crate::neural::probe::TextConfig::read(&c)?.chat_template)
        }
        _ => Ok(None),
    }
}

/// A rendered prompt. The model continues after `prefill`, so the text to parse is
/// `prefill + generated`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rendered {
    /// The whole prompt, ending with `prefill`.
    pub prompt: String,
    /// Start of the answer forced by `tool_choice` (empty for `auto` / `none`).
    pub prefill: String,
    /// Stop strings for the generation.
    pub stop: Vec<String>,
}

/// Render `turns` with `tools` for `format`. `thinking`: Qwen3 reasoning (off for tool
/// turns by default).
pub fn render(
    format: &ToolFormat,
    turns: &[Turn],
    tools: &[ToolSpec],
    choice: &ToolChoice,
    thinking: bool,
) -> NanoResult<Rendered> {
    if turns.is_empty() {
        return Err(NanoError::InvalidInput("the conversation is empty".into()));
    }
    let tools: &[ToolSpec] = if *choice == ToolChoice::None { &[] } else { tools };
    if let ToolChoice::Function(name) = choice
        && !tools.iter().any(|t| &t.name == name)
    {
        return Err(NanoError::InvalidInput(format!("`tool_choice` names `{name}`, which is not in `tools`")));
    }
    if matches!(choice, ToolChoice::Required | ToolChoice::Function(_)) && tools.is_empty() {
        return Err(NanoError::InvalidInput("`tool_choice` requires a call but `tools` is empty".into()));
    }
    let prefill = prefill_for(format, choice);
    let (mut prompt, stop) = match format {
        ToolFormat::Hermes { default_system, thinking_switch } => (
            render_hermes(default_system.as_deref(), *thinking_switch, turns, tools, thinking),
            vec![IM_END.to_string()],
        ),
        ToolFormat::Llama3 => (render_llama3(turns, tools)?, vec![EOT.to_string(), "<|eom_id|>".to_string()]),
        ToolFormat::Generic => (render_generic(turns, tools), vec!["\nUser:".to_string(), "\nSystem:".to_string()]),
    };
    prompt.push_str(&prefill);
    Ok(Rendered { prompt, prefill, stop })
}

fn prefill_for(format: &ToolFormat, choice: &ToolChoice) -> String {
    match (format, choice) {
        (_, ToolChoice::Auto | ToolChoice::None) => String::new(),
        (ToolFormat::Llama3, ToolChoice::Required) => "{\"name\": \"".into(),
        (ToolFormat::Llama3, ToolChoice::Function(n)) => format!("{{\"name\": \"{n}\", \"parameters\": "),
        (_, ToolChoice::Required) => format!("{CALL_OPEN}\n{{\"name\": \""),
        (_, ToolChoice::Function(n)) => format!("{CALL_OPEN}\n{{\"name\": \"{n}\", \"arguments\": "),
    }
}

const HERMES_TOOLS_HEAD: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
const HERMES_TOOLS_TAIL: &str = "\n</tools>\n\nFor each function call, return a json object with function name \
and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": \
<args-json-object>}\n</tool_call>";

fn hermes_tools_block(tools: &[ToolSpec]) -> String {
    let mut out = String::from(HERMES_TOOLS_HEAD);
    for t in tools {
        out.push('\n');
        out.push_str(&tool_json(t, None));
    }
    out.push_str(HERMES_TOOLS_TAIL);
    out
}

fn push_im(out: &mut String, role: &str, content: &str) {
    out.push_str(IM_START);
    out.push_str(role);
    out.push('\n');
    out.push_str(content);
    out.push_str(IM_END);
    out.push('\n');
}

/// `<tool_call>\n{"name": "…", "arguments": …}\n</tool_call>` as the templates write it.
fn hermes_call(c: &ToolCall) -> String {
    format!("{CALL_OPEN}\n{{\"name\": \"{}\", \"arguments\": {}}}\n{CALL_CLOSE}", c.name, py_json(&c.arguments, None))
}

fn render_hermes(
    default_system: Option<&str>,
    thinking_switch: bool,
    turns: &[Turn],
    tools: &[ToolSpec],
    thinking: bool,
) -> String {
    let mut out = String::new();
    let (system, rest) = match turns.first() {
        Some(t) if t.role == TurnRole::System => (Some(t.content.as_str()), &turns[1..]),
        _ => (None, turns),
    };
    let system = system.or(default_system);
    if tools.is_empty() {
        if let Some(s) = system {
            push_im(&mut out, "system", s);
        }
    } else {
        out.push_str(IM_START);
        out.push_str("system\n");
        if let Some(s) = system {
            out.push_str(s);
            out.push_str("\n\n");
        }
        out.push_str(&hermes_tools_block(tools));
        out.push_str(IM_END);
        out.push('\n');
    }
    for (i, t) in rest.iter().enumerate() {
        match t.role {
            TurnRole::System => push_im(&mut out, "system", &t.content),
            TurnRole::User => push_im(&mut out, "user", &t.content),
            TurnRole::Assistant => {
                let content =
                    if thinking_switch { crate::neural::chat::strip_reasoning(&t.content) } else { t.content.as_str() };
                out.push_str(IM_START);
                out.push_str("assistant\n");
                out.push_str(content);
                for (k, c) in t.tool_calls.iter().enumerate() {
                    if k > 0 || !content.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(&hermes_call(c));
                }
                out.push_str(IM_END);
                out.push('\n');
            }
            TurnRole::Tool => {
                if i == 0 || rest[i - 1].role != TurnRole::Tool {
                    out.push_str(IM_START);
                    out.push_str("user");
                }
                out.push_str("\n<tool_response>\n");
                out.push_str(&t.content);
                out.push_str("\n</tool_response>");
                if rest.get(i + 1).is_none_or(|n| n.role != TurnRole::Tool) {
                    out.push_str(IM_END);
                    out.push('\n');
                }
            }
        }
    }
    out.push_str(IM_START);
    out.push_str("assistant\n");
    if thinking_switch && !thinking {
        out.push_str("<think>\n\n</think>\n\n");
    }
    out
}

const LLAMA3_TOOLS_HEAD: &str = "Given the following functions, please respond with a JSON for a function call with \
its proper arguments that best answers the given prompt.\n\nRespond in the format {\"name\": function name, \
\"parameters\": dictionary of argument name and its value}.Do not use variables.\n\n";

fn push_header(out: &mut String, role: &str) {
    out.push_str(HEADER);
    out.push_str(role);
    out.push_str(HEADER_END);
}

/// Llama 3.1/3.2 template with `tools_in_user_message = true` (its default). The BOS
/// token is added by the tokenizer of either backend, so it is not written here.
fn render_llama3(turns: &[Turn], tools: &[ToolSpec]) -> NanoResult<String> {
    let mut out = String::new();
    let (system, rest) = match turns.first() {
        Some(t) if t.role == TurnRole::System => (t.content.trim(), &turns[1..]),
        _ => ("", turns),
    };
    push_header(&mut out, "system");
    if !tools.is_empty() {
        out.push_str("Environment: ipython\n");
    }
    out.push_str("Cutting Knowledge Date: December 2023\nToday Date: ");
    out.push_str(&today_string());
    out.push_str("\n\n");
    out.push_str(system);
    out.push_str(EOT);
    let mut tools_pending = !tools.is_empty();
    for t in rest {
        match t.role {
            TurnRole::User if tools_pending => {
                tools_pending = false;
                push_header(&mut out, "user");
                out.push_str(LLAMA3_TOOLS_HEAD);
                for tool in tools {
                    out.push_str(&tool_json(tool, Some(4)));
                    out.push_str("\n\n");
                }
                out.push_str(t.content.trim());
                out.push_str(EOT);
            }
            TurnRole::System | TurnRole::User => {
                push_header(&mut out, if t.role == TurnRole::System { "system" } else { "user" });
                out.push_str(t.content.trim());
                out.push_str(EOT);
            }
            TurnRole::Assistant if !t.tool_calls.is_empty() => {
                push_header(&mut out, "assistant");
                let calls: Vec<String> = t
                    .tool_calls
                    .iter()
                    .map(|c| format!("{{\"name\": \"{}\", \"parameters\": {}}}", c.name, py_json(&c.arguments, None)))
                    .collect();
                out.push_str(&calls.join("; "));
                out.push_str(EOT);
            }
            TurnRole::Assistant => {
                push_header(&mut out, "assistant");
                out.push_str(t.content.trim());
                out.push_str(EOT);
            }
            TurnRole::Tool => {
                push_header(&mut out, "ipython");
                out.push_str(&t.content);
                out.push_str(EOT);
            }
        }
    }
    if tools_pending {
        return Err(NanoError::InvalidInput("the conversation needs a `user` message".into()));
    }
    push_header(&mut out, "assistant");
    Ok(out)
}

fn render_generic(turns: &[Turn], tools: &[ToolSpec]) -> String {
    let mut out = String::new();
    let (system, rest) = match turns.first() {
        Some(t) if t.role == TurnRole::System => (t.content.as_str(), &turns[1..]),
        _ => ("You are a helpful assistant.", turns),
    };
    out.push_str("System: ");
    out.push_str(system);
    if !tools.is_empty() {
        out.push_str("\n\n");
        out.push_str(&hermes_tools_block(tools));
    }
    out.push_str("\n\n");
    for t in rest {
        match t.role {
            TurnRole::System => {
                out.push_str("System: ");
                out.push_str(&t.content);
            }
            TurnRole::User => {
                out.push_str("User: ");
                out.push_str(&t.content);
            }
            TurnRole::Assistant => {
                out.push_str("Assistant: ");
                out.push_str(&t.content);
                for c in &t.tool_calls {
                    out.push('\n');
                    out.push_str(&hermes_call(c));
                }
            }
            TurnRole::Tool => {
                out.push_str("User: <tool_response>\n");
                out.push_str(&t.content);
                out.push_str("\n</tool_response>");
            }
        }
        out.push_str("\n\n");
    }
    out.push_str("Assistant:");
    out
}

/// `{"type": "function", "function": {"name", "description", "parameters"}}` in Python
/// `json.dumps` style (Jinja `tojson`), key order as the OpenAI request has it.
fn tool_json(t: &ToolSpec, indent: Option<usize>) -> String {
    let function = J::Obj(vec![
        ("name", J::Str(&t.name)),
        ("description", J::Str(&t.description)),
        ("parameters", J::V(&t.parameters)),
    ]);
    let wrapper = J::Obj(vec![("type", J::Str("function")), ("function", function)]);
    let mut out = String::new();
    write_j(&mut out, &wrapper, indent, 0);
    out
}

enum J<'a> {
    V(&'a Value),
    Str(&'a str),
    Obj(Vec<(&'a str, J<'a>)>),
}

/// Python `json.dumps(v, ensure_ascii=False)` (separators `, ` and `: `), or with `indent`.
pub fn py_json(v: &Value, indent: Option<usize>) -> String {
    let mut out = String::new();
    write_j(&mut out, &J::V(v), indent, 0);
    out
}

fn newline(out: &mut String, indent: Option<usize>, level: usize) {
    if let Some(n) = indent {
        out.push('\n');
        out.extend(std::iter::repeat_n(' ', n * level));
    }
}

fn write_str(out: &mut String, s: &str) {
    // serde_json escapes exactly like Python with ensure_ascii=False (control characters,
    // quotes and backslashes), except that Python writes `\u007f` literally as well.
    out.push_str(&serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into()));
}

fn write_j(out: &mut String, j: &J<'_>, indent: Option<usize>, level: usize) {
    let item_sep = if indent.is_some() { "," } else { ", " };
    match j {
        J::Str(s) => write_str(out, s),
        J::Obj(pairs) => {
            if pairs.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (i, (k, v)) in pairs.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                newline(out, indent, level + 1);
                write_str(out, k);
                out.push_str(": ");
                write_j(out, v, indent, level + 1);
            }
            newline(out, indent, level);
            out.push('}');
        }
        J::V(v) => match v {
            Value::String(s) => write_str(out, s),
            Value::Array(a) => {
                if a.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push('[');
                for (i, x) in a.iter().enumerate() {
                    if i > 0 {
                        out.push_str(item_sep);
                    }
                    newline(out, indent, level + 1);
                    write_j(out, &J::V(x), indent, level + 1);
                }
                newline(out, indent, level);
                out.push(']');
            }
            Value::Object(m) => {
                if m.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push('{');
                for (i, (k, x)) in m.iter().enumerate() {
                    if i > 0 {
                        out.push_str(item_sep);
                    }
                    newline(out, indent, level + 1);
                    write_str(out, k);
                    out.push_str(": ");
                    write_j(out, &J::V(x), indent, level + 1);
                }
                newline(out, indent, level);
                out.push('}');
            }
            other => out.push_str(&other.to_string()),
        },
    }
}

/// `26 Jul 2024` style date (UTC) for the Llama 3 system header.
fn today_string() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let (y, m, d) = civil_from_days((secs / 86_400) as i64);
    const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    format!("{d:02} {} {y}", MONTHS[(m - 1) as usize])
}

/// Days since 1970-01-01 → (year, month 1-12, day 1-31) (H. Hinnant's algorithm).
pub fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m, d)
}

// ------------------------------------------------------------------------------ parsing

/// Content and tool calls of one answer.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Parsed {
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

/// A fresh call id (`call_` + 24 hex digits).
pub fn new_call_id() -> String {
    let u = uuid::Uuid::new_v4().simple().to_string();
    format!("call_{}", &u[..24])
}

fn valid_name(n: &str) -> bool {
    !n.is_empty()
        && n.len() <= MAX_NAME_LEN
        && n.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

/// One call object: `{"name": …, "arguments": {…}}` (also `parameters`, and arguments
/// encoded as a JSON string). `None` when it is not a valid call of a known tool.
fn call_from_value(v: &Value, known: &[&str]) -> Option<ToolCall> {
    let o = v.as_object()?;
    let o = match o.get("function").and_then(Value::as_object) {
        Some(f) if !o.contains_key("name") => f,
        _ => o,
    };
    let name = o.get("name")?.as_str()?.trim();
    if !valid_name(name) || !known.contains(&name) {
        return None;
    }
    let args = match o.get("arguments").or_else(|| o.get("parameters")) {
        None | Some(Value::Null) => Value::Object(Default::default()),
        Some(Value::String(s)) if s.len() <= MAX_ARGUMENT_BYTES => {
            if s.trim().is_empty() {
                Value::Object(Default::default())
            } else {
                serde_json::from_str::<Value>(s).ok().filter(Value::is_object)?
            }
        }
        Some(v @ Value::Object(_)) => v.clone(),
        Some(_) => return None,
    };
    if serde_json::to_string(&args).map_or(true, |s| s.len() > MAX_ARGUMENT_BYTES) {
        return None;
    }
    Some(ToolCall { id: new_call_id(), name: name.to_string(), arguments: args })
}

fn strip_fences(s: &str) -> &str {
    let t = s.trim();
    let Some(rest) = t.strip_prefix("```") else { return t };
    let rest = rest.trim_start_matches(|c: char| c.is_ascii_alphanumeric());
    rest.strip_suffix("```").unwrap_or(rest).trim()
}

/// Calls from a JSON text: one object, an array of objects, or objects separated by `;`
/// or white space (`{…}; {…}` in Llama 3, one object per line in Qwen). All must be valid
/// calls of known tools, otherwise none is taken.
fn calls_from_json_text(text: &str, known: &[&str]) -> Option<Vec<ToolCall>> {
    let t = strip_fences(text);
    if !(t.starts_with('{') || t.starts_with('[')) {
        return None;
    }
    let mut values = Vec::new();
    let mut rest = t;
    while !rest.is_empty() {
        let mut de = serde_json::Deserializer::from_str(rest).into_iter::<Value>();
        // serde_json stops at depth 128: hostile nesting is an error, not a stack overflow.
        let v = de.next()?.ok()?;
        values.push(v);
        if values.len() > MAX_TOOL_CALLS {
            return None;
        }
        rest = rest[de.byte_offset()..].trim_start();
        rest = rest.strip_prefix(';').unwrap_or(rest).trim_start();
    }
    if let [Value::Array(a)] = values.as_slice() {
        values = a.clone();
    }
    if values.is_empty() || values.len() > MAX_TOOL_CALLS {
        return None;
    }
    values.iter().map(|v| call_from_value(v, known)).collect()
}

/// Bare call objects at the very start of an answer, followed by anything: models without
/// a reliable end of turn (base models, tiny models) write the call and keep generating
/// (an imagined next turn). The calls are taken and the rest is dropped. The first object
/// must be a valid call of a known tool, otherwise this is not a call.
fn leading_calls(text: &str, known: &[&str]) -> Option<Vec<ToolCall>> {
    let mut rest = text.trim_start();
    rest = rest.strip_prefix("```json").or_else(|| rest.strip_prefix("```")).unwrap_or(rest).trim_start();
    let mut calls = Vec::new();
    while rest.starts_with('{') && calls.len() < MAX_TOOL_CALLS {
        let mut de = serde_json::Deserializer::from_str(rest).into_iter::<Value>();
        let Some(Ok(v)) = de.next() else { break };
        let Some(call) = call_from_value(&v, known) else { break };
        calls.push(call);
        rest = rest[de.byte_offset()..].trim_start();
        rest = rest.strip_prefix(';').unwrap_or(rest).trim_start();
    }
    (!calls.is_empty()).then_some(calls)
}

/// Parse the generated text (`prefill + generated`). `known`: the offered tool names
/// (calls of other names stay text). Never fails: anything that is not a well-formed call
/// is content.
pub fn parse(format: &ToolFormat, text: &str, known: &[&str]) -> Parsed {
    let text = if format.thinking_switch() { crate::neural::chat::strip_reasoning(text) } else { text };
    if text.len() > MAX_PARSE_BYTES || known.is_empty() {
        return Parsed { content: text.trim().to_string(), tool_calls: Vec::new() };
    }
    let body = text.trim_start().strip_prefix(PYTHON_TAG).unwrap_or(text);
    let mut calls = Vec::new();
    let mut content = String::new();
    if body.contains(CALL_OPEN) {
        let mut rest = body;
        while let Some(start) = rest.find(CALL_OPEN) {
            push_segment(&mut content, &rest[..start]);
            let after = &rest[start + CALL_OPEN.len()..];
            let (inner, next) = match after.find(CALL_CLOSE) {
                Some(end) => (&after[..end], &after[end + CALL_CLOSE.len()..]),
                None => (after, ""),
            };
            let block_end = start + CALL_OPEN.len() + inner.len() + (after.len() - inner.len() - next.len());
            // A block the model closed with the end tag but whose JSON lacks only its last
            // closing braces (small models drop one): close it and parse again. A block cut
            // by the length limit has no end tag and stays text.
            let closed = after.contains(CALL_CLOSE);
            let parsed = calls_from_json_text(inner, known).or_else(|| {
                closed.then(|| close_unbalanced_json(inner)).flatten().and_then(|t| calls_from_json_text(&t, known))
            });
            match parsed {
                Some(found) if calls.len() + found.len() <= MAX_TOOL_CALLS => calls.extend(found),
                _ => push_segment(&mut content, &rest[start..block_end]),
            }
            rest = next;
        }
        push_segment(&mut content, rest);
    } else if let Some(found) = calls_from_json_text(body, known).or_else(|| leading_calls(body, known)) {
        calls = found;
    } else {
        content = text.trim().to_string();
    }
    Parsed { content, tool_calls: calls }
}

/// `text` with the closing `}`/`]` it lacks at the end, or `None` when nothing is missing,
/// a string is left open, or the brackets do not match (then it is not a truncated object).
fn close_unbalanced_json(text: &str) -> Option<String> {
    let t = text.trim();
    let mut stack = Vec::new();
    let (mut in_str, mut esc) = (false, false);
    for c in t.chars() {
        if in_str {
            match (esc, c) {
                (true, _) => esc = false,
                (false, '\\') => esc = true,
                (false, '"') => in_str = false,
                _ => {}
            }
            continue;
        }
        match c {
            '"' => in_str = true,
            '{' => stack.push('}'),
            '[' => stack.push(']'),
            '}' | ']' if stack.pop() != Some(c) => return None,
            _ => {}
        }
        if stack.len() > 64 {
            return None;
        }
    }
    if in_str || stack.is_empty() || !t.starts_with('{') {
        return None;
    }
    Some(t.to_string() + &stack.iter().rev().collect::<String>())
}

/// Append a trimmed content segment; segments are joined with a new line.
fn push_segment(content: &mut String, seg: &str) {
    let seg = seg.trim();
    if seg.is_empty() {
        return;
    }
    if !content.is_empty() {
        content.push('\n');
    }
    content.push_str(seg);
}

// ---------------------------------------------------------------------------- streaming

/// Streams the content part of an answer while it is generated and holds back anything
/// that may be (part of) a tool call. What it emitted is always a prefix of the final
/// [`Parsed::content`] when the answer has a leading text before its calls; the caller
/// sends the rest of the content (if any) after [`parse`].
#[derive(Debug, Default)]
pub struct StreamFilter {
    /// Everything received so far.
    seen: String,
    /// Bytes of `seen` already emitted.
    emitted: usize,
    /// No more streaming: a call (or a possible bare JSON call) started.
    holding: bool,
    /// Tools are offered (otherwise everything is content).
    active: bool,
}

impl StreamFilter {
    /// `active = false` (no tools, `tool_choice: none`): everything passes through.
    pub fn new(active: bool) -> Self {
        StreamFilter { active, ..Default::default() }
    }

    /// Feed a generated delta; returns the text that is safe to show now.
    pub fn push(&mut self, delta: &str) -> String {
        self.seen.push_str(delta);
        if !self.active {
            let out = self.seen[self.emitted..].to_string();
            self.emitted = self.seen.len();
            return out;
        }
        if self.holding || self.seen.len() > MAX_PARSE_BYTES {
            return String::new();
        }
        let start = self.seen[..].trim_start();
        if start.is_empty() {
            return String::new();
        }
        // A bare JSON call, a fenced block or Llama's python tag at the start: wait for the
        // end of the answer. Undecided prefixes (`<`, a backtick) wait for more text.
        if self.emitted == 0 {
            if start.starts_with(['{', '[']) || start.starts_with("```") || start.starts_with(PYTHON_TAG) {
                self.holding = true;
                return String::new();
            }
            if PYTHON_TAG.starts_with(start) || "```".starts_with(start) {
                return String::new();
            }
        }
        let lead = self.seen.len() - start.len();
        let mut safe_end = match self.seen[lead..].find(CALL_OPEN) {
            Some(i) => {
                self.holding = true;
                lead + i
            }
            None => {
                // Keep back a possible partial `<tool_call>` at the end.
                let mut end = self.seen.len();
                for k in (1..CALL_OPEN.len()).rev() {
                    if self.seen.len() >= k
                        && self.seen.is_char_boundary(self.seen.len() - k)
                        && CALL_OPEN.starts_with(&self.seen[self.seen.len() - k..])
                    {
                        end = self.seen.len() - k;
                        break;
                    }
                }
                end
            }
        };
        // Trailing white space is sent only once more text follows it.
        while safe_end > self.emitted && self.seen[..safe_end].ends_with(char::is_whitespace) {
            let c = self.seen[..safe_end].chars().next_back().map_or(1, char::len_utf8);
            safe_end -= c;
        }
        let from = self.emitted.max(lead);
        if safe_end <= from {
            return String::new();
        }
        let out = self.seen[from..safe_end].to_string();
        self.emitted = safe_end;
        out
    }

    /// Everything received (the text to [`parse`]).
    pub fn text(&self) -> &str {
        &self.seen
    }

    /// The part of `content` not emitted yet (`None` when the emitted text is not its
    /// prefix, which the caller reports as the authoritative final content).
    pub fn remainder<'c>(&self, content: &'c str) -> Option<&'c str> {
        let lead = self.seen.len() - self.seen.trim_start().len();
        let emitted = if self.emitted > lead { &self.seen[lead..self.emitted] } else { "" };
        content.strip_prefix(emitted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn weather() -> ToolSpec {
        ToolSpec {
            name: "get_weather".into(),
            description: "Get the weather".into(),
            parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}),
        }
    }

    const QWEN25_TEMPLATE_SNIPPET: &str = "{%- if tools %}{{- '<|im_start|>system\\n' }}{%- else %}{{- '<|im_start|>system\\nYou are a helpful assistant.<|im_end|>\\n' }}{%- endif %}";
    const QWEN3_TEMPLATE_SNIPPET: &str = "{{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}{%- if enable_thinking is defined and enable_thinking is false %}";

    /// What the real Qwen2.5-0.5B `chat_template` renders for `convo()` with `tools=[weather]`
    /// and `add_generation_prompt=True`: jinja2 3.1.2 sandbox, `trim_blocks`/`lstrip_blocks`,
    /// `tojson` = `json.dumps(ensure_ascii=False)` as in transformers (output pasted verbatim).
    const QWEN25_EXPECTED: &str = "<|im_start|>system\nYou are a helpful assistant.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get the weather\", \"parameters\": {\"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"], \"type\": \"object\"}}}\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n<|im_start|>user\nWeather in Almaty?<|im_end|>\n<|im_start|>assistant\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Almaty\"}}\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n{\"temp\": -5}\n</tool_response><|im_end|>\n<|im_start|>assistant\n";

    fn convo() -> Vec<Turn> {
        let call = ToolCall { id: "call_1".into(), name: "get_weather".into(), arguments: json!({"city": "Almaty"}) };
        vec![
            Turn::user("Weather in Almaty?"),
            Turn::assistant("", vec![call]),
            Turn::tool("call_1", "get_weather", "{\"temp\": -5}"),
        ]
    }

    /// A closed `<tool_call>` block whose object lacks its last brace (seen from
    /// Qwen2.5-0.5B-Instruct Q4_K_M) is repaired; a block cut by the length limit (no end
    /// tag), mismatched brackets or an open string stay text.
    #[test]
    fn closed_call_missing_a_brace_is_repaired() {
        let f = ToolFormat::detect(Some(QWEN25_TEMPLATE_SNIPPET));
        let known = ["get_weather"];
        let p = parse(
            &f,
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Almaty}\"}\n</tool_call>",
            &known,
        );
        assert_eq!(p.tool_calls.len(), 1, "{p:?}");
        assert_eq!(p.tool_calls[0].arguments, json!({"city": "Almaty}"}));
        assert!(p.content.is_empty());
        let cut = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Almaty\"}";
        assert!(parse(&f, cut, &known).tool_calls.is_empty(), "no end tag: not repaired");
        for bad in [
            "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Alm]",
            "{\"name\": \"get_weather\", \"arguments\": [}",
        ] {
            let t = format!("<tool_call>\n{bad}\n</tool_call>");
            assert!(parse(&f, &t, &known).tool_calls.is_empty(), "{bad}");
        }
        assert_eq!(close_unbalanced_json("{\"a\": [1, {\"b\": 2}"), Some("{\"a\": [1, {\"b\": 2}]}".into()));
        assert_eq!(close_unbalanced_json("{\"a\": 1}"), None, "nothing missing");
        assert_eq!(close_unbalanced_json("{\"a\": \"x"), None, "open string");
    }

    #[test]
    fn hermes_matches_the_qwen25_template() {
        let f = ToolFormat::detect(Some(QWEN25_TEMPLATE_SNIPPET));
        assert_eq!(
            f,
            ToolFormat::Hermes { default_system: Some("You are a helpful assistant.".into()), thinking_switch: false }
        );
        // serde_json sorts object keys; the reference was rendered with the parameters in
        // sorted order too (`tojson` keeps the request's order).
        let r = render(&f, &convo(), &[weather()], &ToolChoice::Auto, false).unwrap();
        assert_eq!(r.prompt, QWEN25_EXPECTED);
        assert!(r.prefill.is_empty());
        assert_eq!(r.stop, vec!["<|im_end|>"]);
    }

    /// The same conversation through the real Qwen3-0.6B template with
    /// `enable_thinking=False` (same rendering setup as [`QWEN25_EXPECTED`]).
    const QWEN3_EXPECTED: &str = "<|im_start|>system\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get the weather\", \"parameters\": {\"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"], \"type\": \"object\"}}}\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n<|im_start|>user\nWeather in Almaty?<|im_end|>\n<|im_start|>assistant\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Almaty\"}}\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n{\"temp\": -5}\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

    #[test]
    fn hermes_qwen3_has_no_default_system_and_closes_thinking() {
        let f = ToolFormat::detect(Some(QWEN3_TEMPLATE_SNIPPET));
        assert_eq!(f, ToolFormat::Hermes { default_system: None, thinking_switch: true });
        let r = render(&f, &convo(), &[weather()], &ToolChoice::Auto, false).unwrap();
        assert_eq!(r.prompt, QWEN3_EXPECTED);
        let r = render(&f, &[Turn::user("hi")], &[weather()], &ToolChoice::Auto, false).unwrap();
        assert!(r.prompt.starts_with("<|im_start|>system\n# Tools\n\nYou may call"), "{}", r.prompt);
        assert!(r.prompt.ends_with("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        // Two consecutive tool results share one user turn; content precedes calls.
        let c1 = ToolCall { id: "a".into(), name: "get_weather".into(), arguments: json!({"city": "A"}) };
        let c2 = ToolCall { id: "b".into(), name: "get_weather".into(), arguments: json!({"city": "B"}) };
        let turns = vec![
            Turn::system("Be brief."),
            Turn::user("A and B?"),
            Turn::assistant("Checking.", vec![c1, c2]),
            Turn::tool("a", "get_weather", "1"),
            Turn::tool("b", "get_weather", "2"),
        ];
        let p = render(&f, &turns, &[weather()], &ToolChoice::Auto, true).unwrap().prompt;
        assert!(p.starts_with("<|im_start|>system\nBe brief.\n\n# Tools"));
        assert!(p.contains("<|im_start|>assistant\nChecking.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"A\"}}\n</tool_call>\n<tool_call>"), "{p}");
        assert!(p.contains("<|im_start|>user\n<tool_response>\n1\n</tool_response>\n<tool_response>\n2\n</tool_response><|im_end|>\n"), "{p}");
        assert!(p.ends_with("<|im_start|>assistant\n"), "thinking on: no empty think block");
    }

    #[test]
    fn tool_choice_none_required_and_named() {
        let f = ToolFormat::detect(Some(QWEN25_TEMPLATE_SNIPPET));
        let none = render(&f, &[Turn::user("x")], &[weather()], &ToolChoice::None, false).unwrap();
        assert!(!none.prompt.contains("# Tools"));
        assert_eq!(
            none.prompt,
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n"
        );
        let req = render(&f, &[Turn::user("x")], &[weather()], &ToolChoice::Required, false).unwrap();
        assert!(req.prompt.ends_with("<|im_start|>assistant\n<tool_call>\n{\"name\": \""));
        let named =
            render(&f, &[Turn::user("x")], &[weather()], &ToolChoice::Function("get_weather".into()), false).unwrap();
        assert_eq!(named.prefill, "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": ");
        // The model continues the prefill; the parser sees prefill + generated.
        let out = format!("{}{}", named.prefill, "{\"city\": \"Paris\"}}\n</tool_call>");
        let p = parse(&f, &out, &["get_weather"]);
        assert_eq!(p.tool_calls.len(), 1);
        assert_eq!(p.tool_calls[0].arguments, json!({"city": "Paris"}));
        assert!(p.content.is_empty());
        assert!(render(&f, &[Turn::user("x")], &[weather()], &ToolChoice::Function("nope".into()), false).is_err());
        assert!(render(&f, &[Turn::user("x")], &[], &ToolChoice::Required, false).is_err());
    }

    #[test]
    fn llama3_renders_json_tools_in_the_first_user_message() {
        let f = ToolFormat::detect(Some("{{ '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' }}"));
        assert_eq!(f, ToolFormat::Llama3);
        let p = render(&f, &convo(), &[weather()], &ToolChoice::Auto, false).unwrap().prompt;
        assert!(p.starts_with("<|start_header_id|>system<|end_header_id|>\n\nEnvironment: ipython\nCutting Knowledge Date: December 2023\nToday Date: "), "{p}");
        assert!(p.contains("<|start_header_id|>user<|end_header_id|>\n\nGiven the following functions"));
        assert!(
            p.contains("{\n    \"type\": \"function\",\n    \"function\": {\n        \"name\": \"get_weather\","),
            "{p}"
        );
        assert!(p.contains("\n\nWeather in Almaty?<|eot_id|>"));
        assert!(p.contains("<|start_header_id|>assistant<|end_header_id|>\n\n{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Almaty\"}}<|eot_id|>"));
        assert!(p.contains("<|start_header_id|>ipython<|end_header_id|>\n\n{\"temp\": -5}<|eot_id|>"));
        assert!(p.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));
        let out = "<|python_tag|>{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Rome\"}}";
        let parsed = parse(&f, out, &["get_weather"]);
        assert_eq!(parsed.tool_calls[0].arguments, json!({"city": "Rome"}));
        let two = "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"A\"}}; {\"name\": \"get_weather\", \"parameters\": {\"city\": \"B\"}}";
        assert_eq!(parse(&f, two, &["get_weather"]).tool_calls.len(), 2);
    }

    #[test]
    fn generic_format_for_base_models() {
        let f = ToolFormat::detect(None);
        assert_eq!(f, ToolFormat::Generic);
        let p = render(&f, &convo(), &[weather()], &ToolChoice::Auto, false).unwrap().prompt;
        assert!(p.starts_with("System: You are a helpful assistant.\n\n# Tools"));
        assert!(p.contains("User: Weather in Almaty?\n\nAssistant: \n<tool_call>"));
        assert!(p.ends_with("</tool_response>\n\nAssistant:"));
    }

    #[test]
    fn parser_handles_real_model_style_outputs() {
        let f = ToolFormat::Hermes { default_system: None, thinking_switch: true };
        let known = ["get_weather", "calculate"];
        // Qwen2.5-style: one call, nothing else.
        let p = parse(
            &f,
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Almaty\"}}\n</tool_call>",
            &known,
        );
        assert_eq!((p.content.as_str(), p.tool_calls.len()), ("", 1));
        // Text before, two calls, an unterminated last block (generation stopped).
        let out = "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"A\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"calculate\", \"arguments\": \"{\\\"expression\\\": \\\"2+2\\\"}\"}";
        let p = parse(&f, out, &known);
        assert_eq!(p.content, "Let me check.");
        assert_eq!(p.tool_calls.len(), 2);
        assert_eq!(p.tool_calls[1].arguments, json!({"expression": "2+2"}), "string-encoded arguments");
        assert!(p.tool_calls[0].id.starts_with("call_") && p.tool_calls[0].id != p.tool_calls[1].id);
        // Qwen3 thinking block before the call.
        let p = parse(
            &f,
            "<think>\nThe user wants weather.\n</think>\n\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {}}\n</tool_call>",
            &known,
        );
        assert_eq!(p.tool_calls.len(), 1);
        assert_eq!(p.tool_calls[0].arguments, json!({}));
        // Invalid JSON, unknown tool, wrong argument type: plain content, no panic.
        for bad in [
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": }\n</tool_call>",
            "<tool_call>{\"name\": \"rm_rf\", \"arguments\": {}}</tool_call>",
            "<tool_call>{\"name\": \"get_weather\", \"arguments\": [1]}</tool_call>",
            "<tool_call>",
            "<tool_call></tool_call></tool_call>",
        ] {
            let p = parse(&f, bad, &known);
            assert!(p.tool_calls.is_empty(), "{bad}");
            assert!(!p.content.is_empty(), "{bad}");
        }
        // Bare JSON (small models often drop the tags), fenced JSON, arrays.
        let p = parse(&f, "```json\n{\"name\": \"calculate\", \"arguments\": {\"expression\": \"1+1\"}}\n```", &known);
        assert_eq!(p.tool_calls.len(), 1);
        let p = parse(
            &f,
            "[{\"name\": \"calculate\", \"arguments\": {}}, {\"name\": \"get_weather\", \"arguments\": {}}]",
            &known,
        );
        assert_eq!(p.tool_calls.len(), 2);
        // A JSON answer that is not a call stays content.
        let p = parse(&f, "{\"answer\": 42}", &known);
        assert!(p.tool_calls.is_empty());
        assert_eq!(p.content, "{\"answer\": 42}");
        // No tools offered: never parsed.
        assert!(parse(&f, "<tool_call>{\"name\": \"calculate\"}</tool_call>", &[]).tool_calls.is_empty());
        // Bounds.
        let huge = format!(
            "<tool_call>{{\"name\": \"calculate\", \"arguments\": {{\"x\": \"{}\"}}}}</tool_call>",
            "a".repeat(MAX_ARGUMENT_BYTES)
        );
        assert!(parse(&f, &huge, &known).tool_calls.is_empty());
        let many: String = (0..MAX_TOOL_CALLS + 1)
            .map(|_| "<tool_call>{\"name\": \"calculate\", \"arguments\": {}}</tool_call>")
            .collect();
        assert_eq!(parse(&f, &many, &known).tool_calls.len(), MAX_TOOL_CALLS);
        let deep = format!("<tool_call>{}{}</tool_call>", "[".repeat(10_000), "]".repeat(10_000));
        assert!(parse(&f, &deep, &known).tool_calls.is_empty());
    }

    #[test]
    fn stream_filter_streams_text_and_holds_calls() {
        let mut s = StreamFilter::new(true);
        let mut shown = String::new();
        for piece in [
            "Let",
            " me",
            " check",
            ".\n",
            "<tool",
            "_call>\n{\"name\"",
            ": \"calculate\", \"arguments\": {}}",
            "\n</tool_call>",
        ] {
            shown.push_str(&s.push(piece));
        }
        assert_eq!(shown, "Let me check.");
        let p = parse(&ToolFormat::Generic, s.text(), &["calculate"]);
        assert_eq!(p.content, "Let me check.");
        assert_eq!(s.remainder(&p.content), Some(""));

        // A partial `<tool_call>` prefix that turns out to be text is released later.
        let mut s = StreamFilter::new(true);
        let mut shown = String::new();
        for piece in ["a <to", "ol> b"] {
            shown.push_str(&s.push(piece));
        }
        assert_eq!(shown, "a <tool> b");

        // A bare JSON answer is held to the end; non-call JSON is then content.
        let mut s = StreamFilter::new(true);
        assert_eq!(s.push("  {\"answer\""), "");
        assert_eq!(s.push(": 1}"), "");
        let p = parse(&ToolFormat::Generic, s.text(), &["calculate"]);
        assert_eq!(s.remainder(&p.content), Some("{\"answer\": 1}"));

        // Inactive filter: everything passes.
        let mut s = StreamFilter::new(false);
        assert_eq!(s.push("<tool_call>"), "<tool_call>");
    }

    #[test]
    fn python_json_style() {
        let v = json!({"b": [1, 2.5, "ü"], "a": {}, "c": null, "d": "q\"\n"});
        assert_eq!(py_json(&v, None), "{\"a\": {}, \"b\": [1, 2.5, \"ü\"], \"c\": null, \"d\": \"q\\\"\\n\"}");
        assert_eq!(py_json(&json!({"a": [1]}), Some(4)), "{\n    \"a\": [\n        1\n    ]\n}");
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(19_930), (2024, 7, 26));
        assert_eq!(civil_from_days(11_016), (2000, 2, 29));
    }

    #[test]
    fn leading_bare_calls_of_models_that_keep_talking() {
        // Qwen2.5-0.5B (base) through the Hermes prompt: the call, then an imagined next turn.
        let text =
            "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\nponde\nWhat is the weather?ponde";
        let p = parse(&ToolFormat::Generic, text, &["get_weather"]);
        assert_eq!(p.tool_calls.len(), 1);
        assert_eq!(p.tool_calls[0].arguments, json!({"city": "Paris"}));
        assert_eq!(p.content, "");
        // Two calls on separate lines, then text.
        let two = "{\"name\": \"a\", \"arguments\": {}}\n{\"name\": \"b\", \"arguments\": {}}\nthanks";
        assert_eq!(parse(&ToolFormat::Llama3, two, &["a", "b"]).tool_calls.len(), 2);
        // Not a call: unknown name first, or text first.
        assert!(parse(&ToolFormat::Generic, "{\"name\": \"x\"} and more", &["a"]).tool_calls.is_empty());
        assert!(parse(&ToolFormat::Generic, "Sure: {\"name\": \"a\"}", &["a"]).tool_calls.is_empty());
    }

    #[test]
    fn garbage_never_panics_and_stays_bounded() {
        // Fragments of real call syntax shuffled with noise and multi-byte text.
        const PIECES: [&str; 16] = [
            "<tool_call>",
            "</tool_call>",
            "{",
            "}",
            "[",
            "]",
            "\"name\"",
            ": ",
            "\"arguments\"",
            "\"calculate\"",
            "```json",
            "```",
            "<|python_tag|>",
            ";",
            "ж€😀",
            "\\\"",
        ];
        let formats = [
            ToolFormat::Hermes { default_system: None, thinking_switch: true },
            ToolFormat::Llama3,
            ToolFormat::Generic,
        ];
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..2000 {
            let mut text = String::new();
            for _ in 0..(next() % 40) {
                text.push_str(PIECES[(next() % PIECES.len() as u64) as usize]);
            }
            for f in &formats {
                let p = parse(f, &text, &["calculate"]);
                assert!(p.tool_calls.len() <= MAX_TOOL_CALLS);
                assert!(p.tool_calls.iter().all(|c| c.name == "calculate" && c.arguments.is_object()));
                let mut sf = StreamFilter::new(true);
                let mut shown = String::new();
                let mut rest = text.as_str();
                while !rest.is_empty() {
                    let mut cut = ((next() % 7) as usize + 1).min(rest.len());
                    while !rest.is_char_boundary(cut) {
                        cut += 1;
                    }
                    shown.push_str(&sf.push(&rest[..cut]));
                    rest = &rest[cut..];
                }
                assert_eq!(sf.text(), text);
                assert!(text.starts_with(&shown), "shown text is a prefix of the answer");
                let _ = sf.remainder(&p.content);
            }
        }
        // Oversized input is cut, not parsed in full.
        let huge = format!("<tool_call>{}", "x".repeat(MAX_PARSE_BYTES * 2));
        let p = parse(&ToolFormat::Generic, &huge, &["calculate"]);
        assert!(p.tool_calls.is_empty());
    }
}
