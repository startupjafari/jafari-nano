//! Message catalogs, one module per command group. Each message has `en`, `ru` and `kk`
//! (the `messages!` macro does not compile otherwise); the tests below check the rest.

pub mod admin;
pub mod agents;
pub mod bench;
pub mod chat;
pub mod conditions;
pub mod config;
pub mod daemon;
pub mod doctor;
pub mod help;
pub mod info;
pub mod knowledge;
pub mod mcp;
pub mod models;
pub mod platform;
pub mod reasons;
pub mod ui;

#[cfg(test)]
use super::Msg;

/// Every message of every catalog module.
#[cfg(test)]
pub fn all() -> Vec<Msg> {
    [
        admin::ALL,
        agents::ALL,
        bench::ALL,
        chat::ALL,
        knowledge::ALL,
        mcp::ALL,
        conditions::ALL,
        ui::ALL,
        info::ALL,
        config::ALL,
        doctor::ALL,
        daemon::ALL,
        models::ALL,
        platform::ALL,
        reasons::ALL,
    ]
    .concat()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::i18n::{Lang, placeholders};

    #[test]
    fn messages_agree_across_languages() {
        let mut problems = Vec::new();
        let mut ids = std::collections::HashSet::new();
        for m in all() {
            if !ids.insert(m.id) {
                problems.push(format!("{}: duplicate id", m.id));
            }
            let en = placeholders(m.en);
            for l in Lang::ALL {
                let t = m.text_in(l);
                if t.trim().is_empty() {
                    problems.push(format!("{} [{}]: empty", m.id, l.code()));
                }
                if placeholders(t) != en {
                    problems.push(format!(
                        "{} [{}]: placeholders {:?} != en {:?}",
                        m.id,
                        l.code(),
                        placeholders(t),
                        en
                    ));
                }
                // Layout must survive translation: same leading/trailing newlines and indent.
                let lead = |s: &str| s.len() - s.trim_start().len();
                let trail = |s: &str| s.len() - s.trim_end().len();
                if (lead(t), trail(t)) != (lead(m.en), trail(m.en)) {
                    problems.push(format!("{} [{}]: leading/trailing whitespace differs from en", m.id, l.code()));
                }
            }
            if m.ru == m.en && m.en.chars().any(|c| c.is_ascii_lowercase()) && m.en.split_whitespace().count() > 2 {
                problems.push(format!("{}: ru is identical to en (untranslated?)", m.id));
            }
            if m.kk == m.en && m.en.chars().any(|c| c.is_ascii_lowercase()) && m.en.split_whitespace().count() > 2 {
                problems.push(format!("{}: kk is identical to en (untranslated?)", m.id));
            }
        }
        assert!(problems.is_empty(), "{} catalog problems:\n{}", problems.len(), problems.join("\n"));
    }

    #[test]
    fn help_entries_agree_across_languages() {
        let mut problems = Vec::new();
        for e in help::HELP {
            for l in Lang::ALL {
                let t = e.text_in(l);
                if t.trim().is_empty() {
                    problems.push(format!("{:?} [{}]: empty", e.key, l.code()));
                }
            }
            // Flags, config keys and paths in backticks must survive translation.
            let ticks = |s: &str| s.split('`').skip(1).step_by(2).map(str::to_string).collect::<Vec<_>>();
            let mut en = ticks(e.en);
            en.sort();
            for l in [Lang::Ru, Lang::Kk] {
                let mut t = ticks(e.text_in(l));
                t.sort();
                if t != en {
                    problems.push(format!("{:?} [{}]: `code` spans {:?} != en {:?}", e.key, l.code(), t, en));
                }
            }
        }
        assert!(problems.is_empty(), "{} help problems:\n{}", problems.len(), problems.join("\n"));
    }
}
