//! Localized human output (TD-052): snapshots of a few commands in kk/ru/en, language
//! selection (`--lang` > `JAFARI_NANO_LANG` > locale), `--json` identical in every language,
//! exit codes unchanged.

use std::path::PathBuf;
use std::process::{Command, Output};

struct Env {
    dir: tempfile::TempDir,
}

impl Env {
    fn new() -> Self {
        Env { dir: tempfile::tempdir().unwrap() }
    }

    fn path(&self, p: &str) -> PathBuf {
        self.dir.path().join(p)
    }

    /// Isolated environment without any language variable; `vars` adds some.
    fn run(&self, args: &[&str], vars: &[(&str, &str)]) -> Output {
        let mut c = Command::new(env!("CARGO_BIN_EXE_jafari-nano"));
        for (k, _) in std::env::vars_os() {
            let k = k.to_string_lossy().into_owned();
            if k.starts_with("JAFARI_NANO_") || matches!(k.as_str(), "LC_ALL" | "LC_MESSAGES" | "LANG" | "LANGUAGE") {
                c.env_remove(k);
            }
        }
        let home = self.path("home");
        std::fs::create_dir_all(&home).unwrap();
        c.env("HOME", &home)
            .env("XDG_CONFIG_HOME", self.path("config"))
            .env("APPDATA", self.path("appdata"))
            .env("JAFARI_NANO_ENGINE__DATA_DIR", self.path("data"))
            .env("JAFARI_NANO_INFERENCE__RUNTIME_DIR", self.path("no-runtime"));
        for (k, v) in vars {
            c.env(k, v);
        }
        c.args(args).output().unwrap()
    }
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

#[test]
fn models_list_empty_state_in_three_languages() {
    let env = Env::new();
    let cases = [
        ("en", "no models registered (jafari-nano import <file.gguf | dir> or jafari-nano pull <model>)\n"),
        ("ru", "зарегистрированных моделей нет (jafari-nano import <file.gguf | dir> или jafari-nano pull <model>)\n"),
        ("kk", "тіркелген модельдер жоқ (jafari-nano import <file.gguf | dir> немесе jafari-nano pull <model>)\n"),
    ];
    for (lang, expected) in cases {
        let out = env.run(&["--lang", lang, "models", "list"], &[]);
        assert_eq!(out.status.code(), Some(0), "{lang}: {}", stderr(&out));
        assert_eq!(stdout(&out), expected, "{lang}");
    }
}

#[test]
fn errors_are_localized_but_codes_and_json_are_not() {
    let env = Env::new();
    let cases = [
        ("en", "error: model `nope` not found\n"),
        ("ru", "ошибка: не найдено: модель `nope`\n"),
        ("kk", "қате: табылмады: модель `nope`\n"),
    ];
    let mut bodies = Vec::new();
    for (lang, expected) in cases {
        let out = env.run(&["models", "inspect", "nope"], &[("JAFARI_NANO_LANG", lang)]);
        assert_eq!(out.status.code(), Some(4), "{lang}");
        assert_eq!(stderr(&out), expected, "{lang}");
        let json = env.run(&["--json", "models", "inspect", "nope"], &[("JAFARI_NANO_LANG", lang)]);
        assert_eq!(json.status.code(), Some(4), "{lang}");
        bodies.push(stdout(&json));
    }
    assert!(
        bodies[0].contains("\"code\": \"not_found\"") && bodies[0].contains("model `nope` not found"),
        "{}",
        bodies[0]
    );
    assert!(bodies.iter().all(|b| *b == bodies[0]), "--json differs between languages: {bodies:?}");
}

#[test]
fn errors_raised_by_the_cli_show_the_translated_detail() {
    let env = Env::new();
    let dir = env.path("cfgdir");
    std::fs::create_dir_all(&dir).unwrap();
    let d = dir.to_string_lossy().into_owned();
    let out = env.run(&["--lang", "ru", "--config", &d, "info"], &[]);
    assert_eq!(out.status.code(), Some(3));
    assert_eq!(stderr(&out), format!("ошибка: неверная конфигурация в `--config`: {d} — не обычный файл\n"));
    let out = env.run(&["--lang", "kk", "--json", "--config", &d, "info"], &[]);
    // Compare the parsed message: JSON escapes the `\\` of a Windows path.
    let v: serde_json::Value = serde_json::from_str(&stdout(&out)).unwrap();
    let message = v["error"]["message"].as_str().unwrap_or_default();
    assert!(message.ends_with(&format!("{d} is not a regular file")), "JSON stays English: {}", stdout(&out));
}

#[test]
fn language_precedence_flag_env_locale() {
    let env = Env::new();
    let first = |o: &Output| stdout(o).lines().next().unwrap_or("").to_string();
    let en = "no models registered (jafari-nano import <file.gguf | dir> or jafari-nano pull <model>)";
    let ru = "зарегистрированных моделей нет (jafari-nano import <file.gguf | dir> или jafari-nano pull <model>)";
    let kk = "тіркелген модельдер жоқ (jafari-nano import <file.gguf | dir> немесе jafari-nano pull <model>)";
    let run = |args: &[&str], vars: &[(&str, &str)]| first(&env.run(args, vars));
    assert_eq!(run(&["models", "list"], &[]), en, "default");
    assert_eq!(run(&["models", "list"], &[("LANG", "ru_RU.UTF-8")]), ru, "LANG");
    assert_eq!(run(&["models", "list"], &[("LANG", "ru_RU.UTF-8"), ("LC_ALL", "C.UTF-8")]), en, "LC_ALL wins");
    assert_eq!(run(&["models", "list"], &[("LC_MESSAGES", "kk_KZ.UTF-8"), ("LANG", "ru_RU")]), kk, "LC_MESSAGES");
    assert_eq!(run(&["models", "list"], &[("LANG", "ru_RU"), ("JAFARI_NANO_LANG", "kk")]), kk, "env over locale");
    assert_eq!(run(&["models", "list", "--lang", "en"], &[("JAFARI_NANO_LANG", "kk")]), en, "flag over env");
    let bad = env.run(&["--lang", "de", "models", "list"], &[]);
    assert_eq!(bad.status.code(), Some(2), "invalid --lang is a usage error");
}

#[test]
fn help_is_localized() {
    let env = Env::new();
    let cases = [
        ("en", "Usage:", "Registered models and their state"),
        ("ru", "Использование:", "Зарегистрированные модели и их состояние"),
        ("kk", "Қолданылуы:", "Тіркелген модельдер және олардың күйі"),
    ];
    for (lang, usage, list) in cases {
        let out = env.run(&["models", "--help"], &[("JAFARI_NANO_LANG", lang)]);
        assert_eq!(out.status.code(), Some(0), "{lang}");
        let text = stdout(&out);
        assert!(text.contains(usage) && text.contains(list), "{lang}:\n{text}");
    }
    let out = env.run(&["--lang", "kk", "benchmark", "--help"], &[]);
    assert!(stdout(&out).starts_with("Қолданылуы: jafari-nano benchmark"), "{}", stdout(&out));
}

#[test]
fn json_output_is_identical_in_every_language() {
    let env = Env::new();
    let outs: Vec<String> =
        ["en", "ru", "kk"].iter().map(|l| stdout(&env.run(&["--json", "--lang", l, "models", "list"], &[]))).collect();
    assert!(outs.iter().all(|o| *o == outs[0]), "{outs:?}");
}
