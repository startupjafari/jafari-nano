//! Sampler verification helper (not a product binary).
//!
//! Protocol over stdin/stdout, so a test can take a baseline before the allocation:
//! - prints `baseline` once started;
//! - on the line `alloc <MiB>` allocates that many MiB, writes every page, prints `ready`;
//! - on `child <MiB>` spawns a copy of itself that allocates `<MiB>`, prints `child-ready`;
//! - on `spin <ms>` burns CPU for that long, prints `spun`;
//! - exits on `exit` or EOF (children exit with it).

use std::hint::black_box;
use std::io::{BufRead, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const PAGE: usize = 4096;

fn touch(mib: usize) -> Vec<u8> {
    let mut v = vec![0u8; mib * 1024 * 1024];
    // Write one byte per page: forces the kernel to back every page (calloc'd zero
    // pages would otherwise stay unmapped and invisible to RSS).
    for i in (0..v.len()).step_by(PAGE) {
        v[i] = 1;
    }
    black_box(&v);
    v
}

fn main() {
    let mut keep: Vec<Vec<u8>> = Vec::new();
    let mut children = Vec::new();
    // Child mode: allocate immediately and wait for EOF.
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 3 && args[1] == "--hold" {
        let mib: usize = args[2].parse().unwrap_or(0);
        keep.push(touch(mib));
        println!("ready");
        let _ = std::io::stdout().flush();
        let mut s = String::new();
        let _ = std::io::stdin().read_line(&mut s);
        return;
    }
    let out = std::io::stdout();
    let say = |msg: &str| {
        let mut o = out.lock();
        let _ = writeln!(o, "{msg}");
        let _ = o.flush();
    };
    say("baseline");
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let mut it = line.split_whitespace();
        match (it.next(), it.next().and_then(|n| n.parse::<u64>().ok())) {
            (Some("alloc"), Some(mib)) => {
                keep.push(touch(mib as usize));
                say("ready");
            }
            (Some("child"), Some(mib)) => {
                let exe = std::env::current_exe().expect("current_exe");
                let mut c = Command::new(exe)
                    .args(["--hold", &mib.to_string()])
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .spawn()
                    .expect("spawn child");
                let mut r = std::io::BufReader::new(c.stdout.take().expect("child stdout"));
                let mut s = String::new();
                let _ = r.read_line(&mut s);
                children.push(c);
                say("child-ready");
            }
            (Some("spin"), Some(ms)) => {
                let t = Instant::now();
                let mut x = 0u64;
                while t.elapsed() < Duration::from_millis(ms) {
                    x = black_box(x.wrapping_mul(6364136223846793005).wrapping_add(1));
                }
                say("spun");
            }
            (Some("exit"), _) => break,
            _ => say("?"),
        }
    }
    for mut c in children {
        drop(c.stdin.take());
        let _ = c.wait();
    }
    black_box(&keep);
}
