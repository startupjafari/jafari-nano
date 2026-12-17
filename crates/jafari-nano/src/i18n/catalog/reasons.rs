//! Server reason codes (license verdict reasons, fusion issues, compatibility, fit reasons,
//! download errors) → messages. The placeholders are the reason's `params`.

use crate::i18n::Msg;

crate::messages! {}

/// The message for a reason code.
pub fn lookup(code: &str) -> Option<&'static Msg> {
    let name = code.replace(['.', '-'], "_").to_ascii_uppercase();
    ALL.iter().find(|m| m.id.rsplit("::").next() == Some(name.as_str()))
}
