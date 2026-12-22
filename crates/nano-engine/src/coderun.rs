//! `CodeRunExecutor`: answers "what does this Python code print?" by running the code in a
//! sandbox (TD-056) — a tool, like the calculator for arithmetic: a small model cannot trace
//! a loop or a slice in its head (Qwen3.5-2B: 7 of 100 such questions on Jafari Mix dev), the
//! interpreter answers exactly for a few dozen CPU milliseconds.
//!
//! Registered as the SPECIALIST of the `code` class. Everything it does not answer goes back
//! to the model (`NotApplicable`, the engine re-plans to NEURAL):
//! - the request has no fenced code block (```` ``` ````, ```` ```python ````, ```` ```py ````)
//!   or does not ask about the program's output (ru/kk/en phrasings);
//! - the user wants an explanation ("объясни", "почему", "explain", …): a bare output is not
//!   an answer to that (TD-045);
//! - no sandbox on this host (bubblewrap + `/usr/bin/python3`, Linux only), or the program
//!   fails, times out, prints nothing or too much, reads input, or prints something else on a
//!   second run with another hash seed (`random`, time, set order): the output is then not a
//!   fact we can state.
//!
//! Two layers keep the user's program in (threat model in TD-056):
//! - **bubblewrap** (as `nano-bench`'s `code_tests` checker): every namespace unshared (no
//!   network, own PID namespace — everything dies with it), `/usr` read-only, a private
//!   `/tmp`, no `/home` or `/etc`, an empty environment; `prlimit` address space 512 MiB, file
//!   size 1 MiB, CPU 2 s (not `--nproc`: the limit counts all processes of the user and
//!   bubblewrap could not create its namespaces); a 2 s wall-clock timeout, output capped at
//!   4 KiB;
//! - **a Python audit hook** installed before the program runs (`python3 -I -S -c DRIVER`, the
//!   program on stdin, so `input()` sees end of file): opening any file except the standard
//!   library for reading (and listing its directories, which imports need), sockets,
//!   subprocesses, `fork`/`exec`, signals, `ctypes` and file-system changes raise
//!   `PermissionError`. A program that does any of
//!   that fails, and a failed run is never an answer.
//!
//! The answer is the program's stdout: bare when the user asked for the output only
//! ([`nano_core::AnswerStyle::Short`]), otherwise in a code block after a short lead-in.

use async_trait::async_trait;
use nano_core::{
    AnswerStyle, ExecCtx, Executor, Language, NanoError, NanoResult, Output, RouteKind, Step, StepOutput, answer_style,
};
use std::path::Path;
use std::process::Stdio;
use std::sync::OnceLock;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// Executor name in provenance.
pub const EXECUTOR: &str = "algo.coderun";
/// Wall-clock limit of one run.
const TIMEOUT: Duration = Duration::from_secs(2);
/// CPU-seconds limit of one run (`prlimit --cpu`).
const CPU_LIMIT_S: u64 = 2;
/// Largest program accepted (bytes).
const MAX_CODE: usize = 16 * 1024;
/// Largest output stated as an answer (bytes).
const MAX_OUTPUT: usize = 4 * 1024;
const PYTHON: &str = "/usr/bin/python3";

/// Reads the program from stdin, installs the audit hook, runs the program as `__main__`.
const DRIVER: &str = r#"
import sys
_src = sys.stdin.read()
sys.stdin.close()
_DENY = ("socket.", "subprocess.", "os.system", "os.exec", "os.fork", "os.forkpty", "os.posix_spawn",
         "os.spawn", "os.kill", "os.killpg", "signal.", "ctypes.", "os.listdir", "os.scandir", "os.remove",
         "os.unlink", "os.rename", "os.replace", "os.mkdir", "os.rmdir", "os.chmod", "os.chown", "os.symlink",
         "os.link", "os.truncate", "os.chdir", "os.putenv", "os.unsetenv", "os.setxattr", "os.removexattr",
         "shutil.", "glob.", "pty.", "webbrowser.", "urllib.", "http.", "ftplib.", "smtplib.", "sqlite3.",
         "mmap.", "fcntl.", "resource.setrlimit", "sys.remote_exec", "cpython.remote")
def _stdlib(path):
    return isinstance(path, str) and path.startswith("/usr/lib/python3")
def _hook(event, args):
    if event in ("os.listdir", "os.scandir") and args and _stdlib(args[0]):
        return
    if event == "open":
        path, mode, flags = (list(args) + [None, None, None])[:3]
        writing = bool(mode and any(c in str(mode) for c in "wax+")) or bool(flags and flags & 0o3103)
        if _stdlib(path) and not writing:
            return
        raise PermissionError("file access is not allowed here")
    if event.startswith(_DENY):
        raise PermissionError(event + " is not allowed here")
sys.addaudithook(_hook)
del _hook
exec(compile(_src, "<program>", "exec"), {"__name__": "__main__", "__builtins__": __builtins__})
"#;

/// The fenced Python block of a request and the text around it.
#[derive(Debug, Clone, PartialEq)]
pub struct CodeQuestion {
    pub code: String,
    /// The request without the code block (the question).
    pub question: String,
}

/// The first fenced block tagged as Python (or untagged) and the rest of the text.
pub fn split_code(text: &str) -> Option<CodeQuestion> {
    let start = text.find("```")?;
    let after = &text[start + 3..];
    let nl = after.find('\n')?;
    let tag = after[..nl].trim().to_lowercase();
    if !(tag.is_empty() || matches!(tag.as_str(), "python" | "py" | "python3")) {
        return None;
    }
    let body = &after[nl + 1..];
    let end = body.find("```")?;
    let code = body[..end].trim_end().to_string();
    if code.trim().is_empty() {
        return None;
    }
    let question = format!("{} {}", &text[..start], &body[end + 3..]);
    Some(CodeQuestion { code, question })
}

fn fold(s: &str) -> String {
    s.to_lowercase().replace('ё', "е")
}

/// Does the question ask what the program prints/outputs?
pub fn asks_for_output(question: &str) -> bool {
    let q = fold(question);
    const ANY: &[&str] = &[
        // ru
        "что выведет",
        "что напечатает",
        "что будет выведено",
        "что будет напечатано",
        "что покажет",
        "что выводит",
        "что печатает",
        "какой вывод",
        "какой будет вывод",
        "каким будет вывод",
        "вывод программы",
        "вывод этого кода",
        "вывод кода",
        "результат вывода",
        // kk
        "не шығарады",
        "не басып шығарады",
        "нені шығарады",
        "шығысы қандай",
        "не көрсетеді",
        // en
        "what does this code print",
        "what does the code print",
        "what does this program print",
        "what does the program print",
        "what does it print",
        "what will this code print",
        "what will the code print",
        "what will it print",
        "what will be printed",
        "what gets printed",
        "what is printed",
        "what is the output",
        "what's the output",
        "what will the output be",
        "what would the output be",
        "what does this output",
        "what does this code output",
        "what does the program output",
        "output of this code",
        "output of the code",
        "output of this program",
        "the program output",
        "what does this snippet print",
    ];
    if ANY.iter().any(|p| q.contains(p)) {
        return true;
    }
    // "What will this print?", "what would the snippet output": a "what" question with a
    // verb of printing in one sentence (the request has a code block).
    q.split(['.', '!', '?', '\n']).any(|s| {
        let words: Vec<&str> = s.split(|c: char| !c.is_alphanumeric() && c != '\'').filter(|w| !w.is_empty()).collect();
        words.iter().any(|w| matches!(*w, "what" | "what's"))
            && words.iter().any(|w| matches!(*w, "print" | "prints" | "printed" | "output" | "outputs"))
    })
}

/// The user wants the code changed or debugged, not its output stated.
fn wants_change(question: &str) -> bool {
    let q = fold(question);
    const CHANGE: &[&str] = &[
        "исправ",
        "ошибк",
        "баг",
        "перепиш",
        "оптимиз",
        "улучш",
        "допиши",
        "измени",
        "почини",
        "fix",
        "bug",
        "rewrite",
        "refactor",
        "optimi",
        "improve",
        "change the code",
        "modify",
        "түзет",
        "қате",
    ];
    CHANGE.iter().any(|p| q.contains(p))
}

/// The interpreter cannot answer: the user wants an explanation, not a value.
fn wants_explanation(question: &str) -> bool {
    answer_style(question) == AnswerStyle::Prose
}

#[derive(Debug)]
enum Run {
    Output(String),
    /// Exit status ≠ 0, a timeout, stderr output or an oversized result.
    Failed(String),
}

fn which(bin: &str) -> Option<String> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).map(|d| d.join(bin)).find(|p| p.is_file()).map(|p| p.display().to_string())
}

/// Argument vector of the sandbox (`hash_seed` = `PYTHONHASHSEED`), `None` without bwrap or
/// `/usr/bin/python3`.
fn sandbox_argv(hash_seed: u32) -> Option<Vec<String>> {
    if !cfg!(target_os = "linux") || !Path::new(PYTHON).exists() {
        return None;
    }
    let bwrap = which("bwrap")?;
    let mut argv: Vec<String> = Vec::new();
    if let Some(prlimit) = which("prlimit") {
        argv.extend([
            prlimit,
            "--as=536870912".into(),
            "--fsize=1048576".into(),
            format!("--cpu={CPU_LIMIT_S}"),
            "--".into(),
        ]);
    }
    argv.push(bwrap);
    argv.extend(["--ro-bind", "/usr", "/usr"].map(String::from));
    for d in ["/lib", "/lib64", "/lib32", "/bin", "/sbin"] {
        let p = Path::new(d);
        match std::fs::read_link(p) {
            Ok(target) => argv.extend(["--symlink".into(), target.display().to_string(), d.into()]),
            Err(_) if p.is_dir() => argv.extend(["--ro-bind".into(), d.into(), d.into()]),
            Err(_) => {}
        }
    }
    argv.extend(
        [
            "--ro-bind-try",
            "/etc/alternatives",
            "/etc/alternatives",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--clearenv",
            "--setenv",
            "PATH",
            "/usr/bin",
            "--setenv",
            "PYTHONDONTWRITEBYTECODE",
            "1",
            "--setenv",
            "PYTHONIOENCODING",
            "utf-8",
        ]
        .map(String::from),
    );
    argv.extend(["--setenv".into(), "PYTHONHASHSEED".into(), hash_seed.to_string()]);
    argv.extend(["--chdir", "/tmp", PYTHON, "-I", "-S", "-c", DRIVER].map(String::from));
    Some(argv)
}

async fn run_once(code: &str, hash_seed: u32, cancel: &nano_core::CancellationToken) -> NanoResult<Run> {
    let argv =
        sandbox_argv(hash_seed).ok_or_else(|| na("no sandbox (bubblewrap and /usr/bin/python3) on this host"))?;
    let mut child = tokio::process::Command::new(&argv[0])
        .args(&argv[1..])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| na(format!("sandbox did not start: {e}")))?;
    let mut stdin = child.stdin.take().ok_or_else(|| na("sandbox stdin"))?;
    let mut out = child.stdout.take().ok_or_else(|| na("sandbox stdout"))?;
    let mut err = child.stderr.take().ok_or_else(|| na("sandbox stderr"))?;
    let program = code.to_string();
    let feed = async move {
        let _ = stdin.write_all(program.as_bytes()).await;
        drop(stdin);
    };
    let read_out = async move {
        let mut b = Vec::new();
        let _ = (&mut out).take(MAX_OUTPUT as u64 + 1).read_to_end(&mut b).await;
        b
    };
    let read_err = async move {
        let mut b = Vec::new();
        let _ = (&mut err).take(4096).read_to_end(&mut b).await;
        b
    };
    let all = async {
        let (_, o, e, status) = tokio::join!(feed, read_out, read_err, child.wait());
        (o, e, status)
    };
    let (o, e, status) = tokio::select! {
        _ = cancel.cancelled() => return Err(NanoError::Cancelled),
        r = tokio::time::timeout(TIMEOUT, all) => match r {
            Ok(v) => v,
            Err(_) => return Ok(Run::Failed(format!("no result within {} s", TIMEOUT.as_secs()))),
        },
    };
    let status = status.map_err(|e| na(format!("sandbox wait: {e}")))?;
    if !status.success() {
        return Ok(Run::Failed(format!("exit status {status}")));
    }
    if !e.is_empty() {
        return Ok(Run::Failed("the program wrote to stderr".into()));
    }
    if o.len() > MAX_OUTPUT {
        return Ok(Run::Failed("output too long".into()));
    }
    match String::from_utf8(o) {
        Ok(s) => Ok(Run::Output(s)),
        Err(_) => Ok(Run::Failed("output is not UTF-8".into())),
    }
}

fn na(reason: impl Into<String>) -> NanoError {
    NanoError::NotApplicable { reason: reason.into() }
}

/// Is the sandbox usable here? Checked once with a trivial program.
pub async fn sandbox_available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    if let Some(v) = AVAILABLE.get() {
        return *v;
    }
    let ok = matches!(
        run_once("print(6 * 7)", 0, &nano_core::CancellationToken::new()).await,
        Ok(Run::Output(ref s)) if s.trim() == "42"
    );
    *AVAILABLE.get_or_init(|| ok)
}

/// Run `code` twice with different hash seeds; the output when both runs agree.
pub async fn run_program(code: &str, cancel: &nano_core::CancellationToken) -> NanoResult<String> {
    if code.len() > MAX_CODE {
        return Err(na("program too long"));
    }
    let first = match run_once(code, 0, cancel).await? {
        Run::Output(s) => s,
        Run::Failed(why) => return Err(na(format!("the program did not run cleanly: {why}"))),
    };
    let second = match run_once(code, 1, cancel).await? {
        Run::Output(s) => s,
        Run::Failed(why) => return Err(na(format!("the program did not run cleanly: {why}"))),
    };
    if first != second {
        return Err(na("the output differs between runs (randomness, time or hash order)"));
    }
    let out = first.trim_end_matches(['\n', '\r']).to_string();
    if out.trim().is_empty() {
        return Err(na("the program printed nothing"));
    }
    Ok(out)
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Lang {
    Ru,
    Kk,
    En,
}

fn lang_of(question: &str, detected: Language) -> Lang {
    if question.chars().any(|c| "әғқңөұүһіӘҒҚҢӨҰҮҺІ".contains(c)) {
        return Lang::Kk;
    }
    match detected {
        Language::Ru => Lang::Ru,
        _ if question.chars().any(|c| ('а'..='я').contains(&c.to_lowercase().next().unwrap_or(c))) => Lang::Ru,
        _ => Lang::En,
    }
}

/// The answer text: the bare output when the user asked for it only, else a lead-in and the
/// output in a code block.
pub fn format_answer(output: &str, question: &str, detected: Language) -> String {
    if answer_style(question) == AnswerStyle::Short {
        return output.to_string();
    }
    let lead = match lang_of(question, detected) {
        Lang::Ru => "Программа выведет (проверено запуском в песочнице):",
        Lang::Kk => "Бағдарлама мынаны шығарады (құмсалғышта іске қосып тексерілді):",
        Lang::En => "The program prints (checked by running it in a sandbox):",
    };
    format!("{lead}\n```\n{output}\n```")
}

/// SPECIALIST executor of the `code` class (see the module docs).
#[derive(Debug, Default, Clone)]
pub struct CodeRunExecutor;

#[async_trait]
impl Executor for CodeRunExecutor {
    fn route(&self) -> RouteKind {
        RouteKind::Specialist
    }

    async fn execute(&self, _step: &Step, ctx: &ExecCtx) -> NanoResult<StepOutput> {
        let start = Instant::now();
        let text = &ctx.request.text;
        let cq = split_code(text).ok_or_else(|| na("no fenced Python code block"))?;
        if !asks_for_output(&cq.question) {
            return Err(na("the request does not ask what the code prints"));
        }
        if wants_change(&cq.question) {
            return Err(na("the user wants the code changed or debugged"));
        }
        if wants_explanation(&cq.question) {
            return Err(na("the user asked for an explanation, not only the output"));
        }
        if !sandbox_available().await {
            return Err(na("no sandbox (bubblewrap and /usr/bin/python3) on this host"));
        }
        let output = run_program(&cq.code, &ctx.cancel).await?;
        Ok(StepOutput {
            output: Output::Text(format_answer(&output, &cq.question, ctx.request.language)),
            executor: EXECUTOR.into(),
            confidence: 1.0,
            model: None,
            gen_stats: None,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_code_block_and_the_question() {
        let t = "Скажи, что выведет программа? Только вывод.\n```python\nx = [1, 2]\nprint(x * 2)\n```\nСпасибо";
        let cq = split_code(t).unwrap();
        assert_eq!(cq.code, "x = [1, 2]\nprint(x * 2)");
        assert!(cq.question.contains("что выведет") && cq.question.contains("Спасибо"));
        assert!(split_code("```js\nconsole.log(1)\n```\nwhat is the output?").is_none());
        assert!(split_code("no code here").is_none());
        assert!(split_code("```\n\n```").is_none());
        assert_eq!(split_code("```py\nprint(1)\n```").unwrap().code, "print(1)");
    }

    #[test]
    fn output_questions_in_three_languages() {
        assert!(asks_for_output("Что выведет этот фрагмент?"));
        assert!(asks_for_output("Какой будет вывод у скрипта ниже"));
        assert!(asks_for_output("Мына код не шығарады?"));
        assert!(asks_for_output("Hey, what would this Python snippet print when I run it?"));
        assert!(asks_for_output("What's the output?"));
        assert!(asks_for_output("What will this print?"));
        assert!(asks_for_output("So what gets output here"));
        assert!(!asks_for_output("Print the numbers in reverse order"));
        assert!(!asks_for_output("Найди ошибку в коде"));
        assert!(!asks_for_output("Rewrite this function to be faster"));
        assert!(!asks_for_output("Add type hints to the code"));
    }

    #[test]
    fn explanations_go_to_the_model() {
        assert!(wants_explanation("Что выведет код и почему?"));
        assert!(wants_explanation("What does it print? Explain step by step."));
        assert!(!wants_explanation("What does it print? Output only."));
        assert!(wants_change("Что выведет код? Исправь ошибку, чтобы печатал 10."));
        assert!(wants_change("What should this print? Fix the bug."));
        assert!(!wants_change("Что выведет этот код?"));
    }

    #[test]
    fn answer_format_follows_the_request() {
        assert_eq!(format_answer("12", "Что выведет код? Ответь только выводом.", Language::Ru), "12");
        let ru = format_answer("12", "Что выведет код?", Language::Ru);
        assert!(ru.starts_with("Программа выведет") && ru.ends_with("```\n12\n```"));
        assert!(format_answer("1", "What is the output?", Language::En).starts_with("The program prints"));
        assert!(format_answer("1", "Бұл код не шығарады?", Language::Other).starts_with("Бағдарлама"));
    }

    fn rt() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap()
    }

    #[test]
    fn runs_code_in_the_sandbox_when_available() {
        rt().block_on(async {
            if !sandbox_available().await {
                eprintln!("sandbox unavailable, skipping");
                return;
            }
            let c = nano_core::CancellationToken::new();
            assert_eq!(run_program("t = 0\nfor i in range(1, 5):\n    t += i * i\nprint(t)", &c).await.unwrap(), "30");
            assert_eq!(run_program("print('abc'[::-1])\nprint([1, 2][1:])", &c).await.unwrap(), "cba\n[2]");
            // Failures, input, silence and nondeterminism are not answers.
            assert!(run_program("raise ValueError('x')", &c).await.is_err());
            assert!(run_program("print(input())", &c).await.is_err());
            assert!(run_program("x = 1", &c).await.is_err());
            assert!(run_program("print(list({'apple', 'pear', 'plum', 'kiwi', 'fig'}))", &c).await.is_err());
            // `if __name__ == "__main__":` runs, as when the user runs the file.
            assert_eq!(run_program("def f():\n    return 7\nif __name__ == '__main__':\n    print(f())", &c).await.unwrap(), "7");
            // Standard library imports work.
            assert_eq!(
                run_program("import collections, math, json\nprint(collections.Counter('aab')['a'], math.isqrt(17), json.dumps([1]))", &c)
                    .await
                    .unwrap(),
                "2 4 [1]"
            );
            // Escape attempts fail, and a failed run is never an answer.
            for evil in [
                "import socket\nsocket.create_connection(('1.1.1.1', 53), 1)\nprint(1)",
                "import urllib.request\nprint(urllib.request.urlopen('http://example.com').read())",
                "import os\nprint(os.listdir('/'))",
                "print(open('/etc/passwd').read())",
                "print(open('/usr/lib/os-release').read())",
                "open('/tmp/x', 'w').write('x')\nprint('written')",
                "import os\nos.system('echo hi')\nprint(1)",
                "import subprocess\nprint(subprocess.run(['id'], capture_output=True).stdout)",
                "import os\nwhile True:\n    os.fork()",
                "import ctypes\nprint(ctypes.CDLL(None))",
                "while True:\n    pass",
                "x = []\nwhile True:\n    x.append(' ' * 10**7)",
                "print('a' * 100000)",
            ] {
                assert!(run_program(evil, &c).await.is_err(), "{evil}");
            }
        });
    }
}
