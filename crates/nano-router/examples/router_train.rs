//! Train the Stage 2 router classifier and write `data/router-classifier.nrc`.
//!
//! ```text
//! cargo run -p nano-router --release --example router_train -- \
//!     [--data datasets/router] [--out crates/nano-router/data/router-classifier.nrc] \
//!     [--dim-log2 17] [--epochs 24] [--lr 0.5] [--l2 1e-6] [--seed 20261202]
//! ```
//!
//! Uses `train.jsonl` for fitting and `dev.jsonl` for temperature scaling and the reported
//! dev accuracy; `test.jsonl` is never read here (see `router_eval`). Deterministic for a
//! fixed dataset and seed; `trained_utc` comes from `SOURCE_DATE_EPOCH` when set.

use nano_core::TaskClass;
use nano_router::classifier::{Classifier, ClassifierMeta, softmax};
use nano_router::train::{TrainConfig, featurize_all, fit_temperature, nll, train};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn usage() -> ! {
    eprintln!(
        "usage: router_train [--data DIR] [--out FILE] [--dim-log2 N] [--epochs N] [--lr F] [--l2 F] [--seed N] [--notes TEXT]"
    );
    std::process::exit(2)
}

fn load(path: &Path) -> Vec<(String, TaskClass)> {
    let raw = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    raw.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let v: serde_json::Value = serde_json::from_str(l).expect("valid JSONL");
            let input = v["input"].as_str().expect("input").to_string();
            let text = match v["context"].as_str() {
                Some(c) if !c.is_empty() => format!("{c}\n\n{input}"),
                _ => input,
            };
            let class: TaskClass = serde_json::from_value(v["class"].clone()).expect("known class");
            (text, class)
        })
        .collect()
}

/// SHA-256 of the files via the system `sha256sum` (a dev tool; empty when unavailable).
fn sha256(files: &[&Path]) -> String {
    let out = std::process::Command::new("sha256sum").args(files).output();
    match out {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout)
            .lines()
            .filter_map(|l| l.split_whitespace().next())
            .collect::<Vec<_>>()
            .join(","),
        _ => String::new(),
    }
}

/// `YYYY-MM-DDTHH:MM:SSZ` from unix seconds (civil-from-days, proleptic Gregorian).
fn utc(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut data_dir = root.join("../../datasets/router");
    let mut out = root.join("data/router-classifier.nrc");
    let mut cfg = TrainConfig::default();
    let mut notes = String::from("hashed char 2-4 + word uni/bigram features, AdaGrad softmax regression, int8 rows");
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| usage());
        match a.as_str() {
            "--data" => data_dir = PathBuf::from(val()),
            "--out" => out = PathBuf::from(val()),
            "--dim-log2" => cfg.features.dim = 1u32 << val().parse::<u32>().unwrap_or_else(|_| usage()),
            "--epochs" => cfg.epochs = val().parse().unwrap_or_else(|_| usage()),
            "--lr" => cfg.learning_rate = val().parse().unwrap_or_else(|_| usage()),
            "--l2" => cfg.l2 = val().parse().unwrap_or_else(|_| usage()),
            "--seed" => cfg.seed = val().parse().unwrap_or_else(|_| usage()),
            "--notes" => notes = val(),
            _ => usage(),
        }
    }
    cfg.features.validate().unwrap_or_else(|e| panic!("feature config: {e}"));
    let train_path = data_dir.join("train.jsonl");
    let dev_path = data_dir.join("dev.jsonl");
    let train_rows = load(&train_path);
    let dev_rows = load(&dev_path);
    let classes: Vec<TaskClass> = TaskClass::ALL.to_vec();

    let t0 = Instant::now();
    let train_s = featurize_all(&cfg.features, &classes, &train_rows);
    let dev_s = featurize_all(&cfg.features, &classes, &dev_rows);
    eprintln!("featurized {} train / {} dev in {:.1}s", train_s.len(), dev_s.len(), t0.elapsed().as_secs_f32());

    let t1 = Instant::now();
    let model = train(&cfg, classes.len(), &train_s, |e, loss| eprintln!("epoch {e:>2}: train loss {loss:.4}"));
    eprintln!("trained in {:.1}s", t1.elapsed().as_secs_f32());

    let dense_dev: Vec<(Vec<f32>, usize)> = dev_s.iter().map(|s| (model.logits(&s.feats), s.label)).collect();
    let nll_raw = nll(&dense_dev, 1.0);
    let temperature = fit_temperature(&dense_dev);
    let nll_cal = nll(&dense_dev, temperature);

    let meta = ClassifierMeta {
        classes: vec![],
        trained_utc: std::env::var("SOURCE_DATE_EPOCH").ok().and_then(|s| s.parse().ok()).map_or_else(
            || utc(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs()),
            utc,
        ),
        dataset: "datasets/router (train.jsonl fit, dev.jsonl calibration)".into(),
        dataset_sha256: sha256(&[&train_path, &dev_path]),
        n_train: train_s.len(),
        n_dev: dev_s.len(),
        epochs: cfg.epochs,
        l2: cfg.l2,
        learning_rate: cfg.learning_rate,
        dev_accuracy: 0.0,
        dev_nll_raw: nll_raw,
        dev_nll_calibrated: nll_cal,
        notes,
    };
    let mut clf = Classifier::from_dense(
        cfg.features,
        classes.clone(),
        model.bias.clone(),
        &model.weights,
        temperature,
        meta.clone(),
    )
    .expect("quantize");

    // Dev accuracy of the quantized model (what ships), dense for comparison.
    let acc = |f: &dyn Fn(&[u32]) -> Vec<f32>| {
        dev_s
            .iter()
            .filter(|s| {
                let p = softmax(&f(&s.feats), 1.0);
                p.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i) == Some(s.label)
            })
            .count() as f32
            / dev_s.len().max(1) as f32
    };
    let dense_acc = acc(&|f| model.logits(f));
    let q_acc = acc(&|f| clf.logits_for(f));
    let meta = ClassifierMeta { dev_accuracy: q_acc, ..meta };
    clf =
        Classifier::from_dense(cfg.features, classes, model.bias, &model.weights, temperature, meta).expect("quantize");
    let bytes = clf.to_bytes();
    std::fs::write(&out, &bytes).unwrap_or_else(|e| panic!("write {}: {e}", out.display()));
    // Round-trip check of what was written.
    let back = Classifier::load(&out).expect("reload");
    assert_eq!(back.id(), clf.id());
    println!(
        "{}",
        serde_json::json!({
            "out": out.display().to_string(),
            "bytes": bytes.len(),
            "id": clf.id(),
            "dim": cfg.features.dim,
            "temperature": temperature,
            "dev_accuracy_dense": dense_acc,
            "dev_accuracy_int8": q_acc,
            "dev_nll_raw": nll_raw,
            "dev_nll_calibrated": nll_cal,
            "n_train": train_s.len(),
            "n_dev": dev_s.len(),
        })
    );
}
