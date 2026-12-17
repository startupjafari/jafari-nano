//! Localized `--help`: the clap tree is built as usual (English doc comments are the
//! source text), then every `about`/`help` is replaced from [`HELP`](super::catalog::help::HELP)
//! and the section headings ("Usage", "Commands", "Arguments", "Options") are translated.
//!
//! Keys: a command is its subcommand path (`""` for the root, `"models add"`); an argument
//! is `"<path>::<id>"`, or `"::<id>"` for arguments that are the same everywhere (global
//! flags, `help`, `version`). Each entry also keeps the English text, and a test checks it
//! against the tree, so a changed doc comment cannot leave a stale translation behind.

use super::catalog::help::{HELP, HelpEntry};
use super::catalog::ui;
use super::{Lang, lang};
use clap::Command;

pub fn entry(key: &str) -> Option<&'static HelpEntry> {
    HELP.iter().find(|e| e.key == key)
}

fn arg_entry(path: &str, id: &str) -> Option<&'static HelpEntry> {
    entry(&format!("{path}::{id}")).or_else(|| entry(&format!("::{id}")))
}

/// Translate a built command tree into `l` (no-op for English).
pub fn localize(mut cmd: Command, l: Lang) -> Command {
    if l == Lang::En {
        return cmd;
    }
    cmd.build();
    translate(cmd, "", l)
}

/// The command tree for the current language.
pub fn localized(cmd: Command) -> Command {
    localize(cmd, lang())
}

fn translate(cmd: Command, path: &str, l: Lang) -> Command {
    let mut cmd = cmd;
    if cmd.get_about().is_some()
        && let Some(e) = entry(path)
    {
        cmd = cmd.about(e.text_in(l)).long_about(None);
    }
    let usage = ui::HELP_USAGE.text_in(l);
    let options = ui::HELP_OPTIONS.text_in(l);
    let arguments = ui::HELP_ARGUMENTS.text_in(l);
    cmd = cmd
        .help_template(format!(
            "{{before-help}}{{about-with-newline}}\n{usage}: {{usage}}\n\n{{all-args}}{{after-help}}"
        ))
        .subcommand_help_heading(ui::HELP_COMMANDS.text_in(l));
    let p = path.to_string();
    cmd = cmd.mut_args(|a| {
        let mut a = a;
        if a.get_help().is_some()
            && let Some(e) = arg_entry(&p, a.get_id().as_str())
        {
            a = a.help(e.text_in(l)).long_help(None);
        }
        if a.get_help_heading().is_none() {
            let heading = if a.is_positional() { arguments } else { options };
            a = a.help_heading(heading);
        }
        a
    });
    cmd.mut_subcommands(|sub| {
        let name = sub.get_name().to_string();
        let sub_path = if p.is_empty() { name } else { format!("{p} {name}") };
        translate(sub, &sub_path, l)
    })
}

/// Every translatable text of a built tree: `(key, English text)`.
#[cfg(test)]
pub fn texts(cmd: &Command) -> Vec<(String, String)> {
    let mut out = Vec::new();
    collect(cmd, "", &mut out);
    out
}

#[cfg(test)]
fn collect(cmd: &Command, path: &str, out: &mut Vec<(String, String)>) {
    if let Some(about) = cmd.get_about() {
        out.push((path.to_string(), about.to_string()));
    }
    for a in cmd.get_arguments() {
        if let Some(h) = a.get_help() {
            let id = a.get_id().as_str();
            // Propagated global flags and help/version share one key.
            let key = if a.is_global_set() || matches!(id, "help" | "version") {
                format!("::{id}")
            } else {
                format!("{path}::{id}")
            };
            if !out.iter().any(|(k, _)| *k == key) {
                out.push((key, h.to_string()));
            }
        }
    }
    for sub in cmd.get_subcommands() {
        let name = sub.get_name();
        let sub_path = if path.is_empty() { name.to_string() } else { format!("{path} {name}") };
        collect(sub, &sub_path, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::Cli;
    use clap::CommandFactory;

    fn built() -> Command {
        let mut c = Cli::command();
        c.build();
        c
    }

    /// Prints the catalog skeleton: `JN_DUMP_HELP=1 cargo test -p jafari-nano dump_help -- --nocapture`.
    #[test]
    fn dump_help() {
        if std::env::var_os("JN_DUMP_HELP").is_none() {
            return;
        }
        for (k, t) in texts(&built()) {
            println!("{k:?} => {t:?}");
        }
    }

    #[test]
    fn every_help_text_is_translated_and_current() {
        let texts = texts(&built());
        let mut problems = Vec::new();
        for (key, en) in &texts {
            match entry(key) {
                None => problems.push(format!("missing: {key:?} => {en:?}")),
                Some(e) if e.en != en => {
                    problems.push(format!("stale: {key:?}\n  tree:    {en:?}\n  catalog: {:?}", e.en))
                }
                Some(_) => {}
            }
        }
        for e in HELP {
            if !texts.iter().any(|(k, _)| k == e.key) {
                problems.push(format!("unused catalog entry: {:?}", e.key));
            }
        }
        assert!(problems.is_empty(), "{} help problems:\n{}", problems.len(), problems.join("\n"));
    }

    #[test]
    fn localized_tree_is_valid_and_translated() {
        for l in Lang::ALL {
            let mut cmd = localize(Cli::command(), l);
            cmd.build();
            let help = cmd.render_help().to_string();
            assert!(help.contains(ui::HELP_USAGE.text_in(l)), "{l:?}: {help}");
            let models = cmd.find_subcommand_mut("models").unwrap();
            let help = models.render_long_help().to_string();
            assert!(help.contains(ui::HELP_COMMANDS.text_in(l)), "{l:?}: {help}");
            assert!(help.contains(entry("models list").unwrap().text_in(l)), "{l:?}: {help}");
        }
        // Parsing still works on the localized tree.
        let cmd = localize(Cli::command(), Lang::Kk);
        let m = cmd.try_get_matches_from(["jafari-nano", "models", "list", "--json"]).unwrap();
        assert!(m.subcommand_matches("models").is_some());
    }
}
