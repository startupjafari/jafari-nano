//! `jno` — command-line runner of the Jafari Nano Optimization pipeline.
//!
//! ```text
//! # optimize a model under a profile (resumable: rerun with the same --work to continue)
//! cargo run --release -p nano-pipeline --example jno -- optimize --model DIR --data DIR \
//!     --work WORK --out model.jng --profile balanced
//! # speed / memory of a model in a fresh process (JSON on stdout)
//! cargo run --release -p nano-pipeline --example jno -- bench --jng model.jng --text FILE
//! # the comparison of ТЗ-3 §27 (uniform codecs vs allocated mixes at ≈4 / 3 / 2.5 bits)
//! cargo run --release -p nano-pipeline --example jno -- experiments --model DIR --data DIR \
//!     --work WORK --out-dir DIR --targets 4,3,2.5 --bench
//! ```
//!
//! Progress goes to stderr; Ctrl-C is not intercepted (the work directory keeps finished
//! layers / stages, so an interrupted run resumes).

use clap::{Args, Parser, Subcommand};
use nano_core::{NanoError, NanoResult};
use nano_license::{Acceptance, UseContext};
use nano_pipeline::allocation::{self, Plan};
use nano_pipeline::bench::{self, Speed};
use nano_pipeline::guard::Quality;
use nano_pipeline::license::OPERATIONS;
use nano_pipeline::pipeline::{self, PipelineConfig, Prepared};
use nano_pipeline::report::RuntimeSummary;
use nano_pipeline::spec::research_menu;
use nano_pipeline::work::{read_json, write_atomic, write_json};
use nano_pipeline::{CancelToken, CustomProfile, EmbeddingPolicy, Family, ProfileKind, ProgressEvent, Reporter, Spec};
use nano_runtime::{LoadOptions, Model, Tokenizer};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser)]
#[command(name = "jno", about = "Jafari Nano Optimization")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Args, Clone)]
struct Common {
    /// Hugging Face model directory (config.json, safetensors, tokenizer.json).
    #[arg(long)]
    model: PathBuf,
    /// Directory with wikitext2-train.txt (calibration) and wikitext2-test.txt (held out).
    #[arg(long)]
    data: PathBuf,
    /// Work directory (resumable state, calibration, candidate menus).
    #[arg(long)]
    work: PathBuf,
    #[arg(long, default_value_t = 8192)]
    calib_tokens: usize,
    #[arg(long, default_value_t = 8192)]
    eval_tokens: usize,
    #[arg(long, default_value_t = 256)]
    sensitivity_tokens: usize,
    #[arg(long, default_value_t = 512)]
    ctx: usize,
    /// Worker threads (0 = physical cores).
    #[arg(long, default_value_t = 0)]
    threads: usize,
    /// Accept a license that requires confirmation: its hash (printed by a refused run).
    #[arg(long)]
    accept_license: Option<String>,
}

impl Common {
    fn config(&self, out: &Path, profile: ProfileKind) -> PipelineConfig {
        let mut c = PipelineConfig::new(&self.model, &self.data, &self.work, out, profile);
        c.calibration.tokens = self.calib_tokens;
        c.heldout.tokens = self.eval_tokens;
        c.sensitivity_tokens = self.sensitivity_tokens;
        c.ctx = self.ctx;
        c.threads = self.threads;
        if let Some(h) = &self.accept_license {
            c.acceptances = OPERATIONS
                .iter()
                .map(|&op| Acceptance {
                    license_hash: h.clone(),
                    operation: op,
                    context: UseContext::PERSONAL,
                    accepted_at: 0,
                    by: "jno --accept-license".into(),
                })
                .collect();
        }
        c
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Optimize a model under a profile.
    Optimize {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        out: PathBuf,
        /// lossless | maximum-quality | balanced | maximum-performance | maximum-compression | auto | custom
        #[arg(long, default_value = "balanced")]
        profile: String,
        /// Custom targets as JSON (see `CustomProfile`), e.g.
        /// {"body_bits":3,"max_kl":0.2,"max_ppl_ratio":1.3,"families":["gptq","rtn"],"embeddings":"int8"}
        #[arg(long)]
        custom: Option<String>,
        /// Candidate menu: profile (derived) | research (everything) | main (no VQ /
        /// dense-sparse / hadamard-rtn; shares a work dir with `experiments --menu main`).
        #[arg(long, default_value = "profile")]
        menu: String,
        #[arg(long)]
        no_bench: bool,
    },
    /// Speed and memory of one model, in this (fresh) process. Prints one JSON line.
    Bench {
        /// A `.jng` model …
        #[arg(long)]
        jng: Option<PathBuf>,
        /// … or a Hugging Face directory (bf16 as stored).
        #[arg(long)]
        model: Option<PathBuf>,
        /// Prompt source (first --prompt-tokens tokens).
        #[arg(long)]
        text: PathBuf,
        #[arg(long, default_value_t = 128)]
        prompt_tokens: usize,
        #[arg(long, default_value_t = 32)]
        decode_tokens: usize,
        #[arg(long, default_value_t = 0)]
        threads: usize,
        /// Decode every tensor at load instead of executing the codes natively.
        #[arg(long)]
        decoded: bool,
    },
    /// Quality of one `.jng` on the held-out text against the source, reusing the
    /// preparation of `experiments` (give the same --work, --menu and --family-probes).
    /// Prints one JSON line.
    Eval {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        jng: PathBuf,
        /// native (execute codes) | bf16 | f32 (decode every tensor at load to this format).
        #[arg(long, default_value = "native")]
        mode: String,
        #[arg(long, default_value = "research")]
        menu: String,
        #[arg(long, value_delimiter = ',')]
        family_probes: Vec<String>,
    },
    /// Compare uniform codecs and allocated mixes at several bit targets (ТЗ-3 §27).
    Experiments {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        out_dir: PathBuf,
        /// Body bit targets (decoder linear weights, true stored size).
        #[arg(long, value_delimiter = ',', default_value = "4,3,2.5")]
        targets: Vec<f64>,
        /// Menu: research (all families) | main (no VQ / dense-sparse / hadamard-rtn).
        #[arg(long, default_value = "research")]
        menu: String,
        /// Only configurations whose name starts with one of these.
        #[arg(long, value_delimiter = ',')]
        only: Vec<String>,
        /// Benchmark each model in a fresh process.
        #[arg(long)]
        bench: bool,
        /// Keep the written `.jng` files.
        #[arg(long)]
        keep: bool,
        /// Stop after preparation (calibration, menus, sensitivity).
        #[arg(long)]
        prepare_only: bool,
        /// Per-family sensitivity probes (spec ids, e.g. gptq-b3-g128-asym); adds the
        /// `jng-auto-fs` configurations that use them.
        #[arg(long, value_delimiter = ',')]
        family_probes: Vec<String>,
        /// Also evaluate every model with all tensors decoded at load (native execution
        /// off), to check that native execution changes nothing but rounding.
        #[arg(long)]
        eval_decoded: bool,
    },
}

fn progress() -> impl Fn(&ProgressEvent) + Sync {
    let start = Instant::now();
    move |e: &ProgressEvent| {
        eprintln!(
            "[{:>7.1}s] {:<13} {:>5.1}% {}",
            start.elapsed().as_secs_f64(),
            e.stage.name(),
            e.fraction * 100.0,
            e.message
        )
    }
}

fn main() {
    let cli = Cli::parse();
    if let Err(e) = run(cli) {
        eprintln!("error: {e}");
        std::process::exit(e.exit_code());
    }
}

fn run(cli: Cli) -> NanoResult<()> {
    match cli.cmd {
        Cmd::Optimize { common, out, profile, custom, menu, no_bench } => {
            let kind = ProfileKind::parse(&profile)?;
            let mut c = common.config(&out, kind);
            if let Some(js) = custom {
                c.custom = Some(
                    serde_json::from_str::<CustomProfile>(&js)
                        .map_err(|e| NanoError::InvalidInput(format!("--custom: {e}")))?,
                );
            }
            if menu == "research" || menu == "main" {
                let mut m = menu_named(&menu)?;
                if !m.contains(&c.probe) {
                    m.push(c.probe.clone());
                }
                c.menu = Some(m);
            }
            if no_bench {
                c.bench = None;
            }
            let sink = progress();
            let rep = Reporter::new(&sink, CancelToken::new());
            let o = pipeline::run(&c, &rep)?;
            eprintln!("{}", std::fs::read_to_string(&o.report_md)?);
            eprintln!("report: {} / {}", o.report_json.display(), o.report_md.display());
            match &o.output {
                Some(p) => eprintln!("model: {}", p.display()),
                None => {
                    return Err(NanoError::InvalidInput(
                        "no attempt passed the Quality Guard; no model was kept (see the report)".into(),
                    ));
                }
            }
            Ok(())
        }
        Cmd::Bench { jng, model, text, prompt_tokens, decode_tokens, threads, decoded } => {
            let t0 = Instant::now();
            let (m, tok, runtime): (Model, Tokenizer, Option<RuntimeSummary>) = match (jng, model) {
                (Some(p), None) => {
                    let r = nano_jng::JngReader::open(&p)?;
                    let tok = nano_runtime::jng::tokenizer_of(&r)?
                        .ok_or_else(|| NanoError::InvalidInput("the .jng has no tokenizer.json".into()))?;
                    drop(r);
                    let opts = nano_runtime::jng::JngRunOptions { threads, native: !decoded, ..Default::default() };
                    let (m, rr) = nano_runtime::jng::open(&p, &opts)?;
                    (m, tok, Some(RuntimeSummary::from(&rr)))
                }
                (None, Some(d)) => {
                    let m = Model::open_dir(&d, &LoadOptions { threads, ..Default::default() })?;
                    (m, Tokenizer::from_path(&d.join("tokenizer.json"))?, None)
                }
                _ => return Err(NanoError::InvalidInput("give exactly one of --jng / --model".into())),
            };
            let load = t0.elapsed().as_secs_f64();
            let spec = nano_pipeline::data::TextSpec { path: text, skip: 0, tokens: prompt_tokens };
            let (prompt, _) = nano_pipeline::data::load(&spec, &tok)?;
            let s = bench::measure(&m, load, &prompt, decode_tokens)?;
            println!("{}", serde_json::json!({ "speed": s, "runtime": runtime }));
            Ok(())
        }
        Cmd::Eval { common, jng, mode, menu, family_probes } => {
            let (native, decoded) = match mode.as_str() {
                "native" => (true, nano_runtime::WeightMode::Auto),
                "bf16" => (false, nano_runtime::WeightMode::Auto),
                "f32" => (false, nano_runtime::WeightMode::Uniform(nano_kernels::Format::F32)),
                other => return Err(NanoError::InvalidInput(format!("--mode {other} (native | bf16 | f32)"))),
            };
            let probes = parse_probes(&family_probes)?;
            let (c, _) = experiment_config(&common, &common.work, &menu, &probes)?;
            let sink = progress();
            let rep = Reporter::new(&sink, CancelToken::new());
            let p = pipeline::prepare(&c, &rep)?;
            let q = p.evaluate_with(&jng, &rep, native, decoded)?;
            println!("{}", serde_json::json!({ "jng": jng, "mode": mode, "quality": q }));
            Ok(())
        }
        Cmd::Experiments {
            common,
            out_dir,
            targets,
            menu,
            only,
            bench,
            keep,
            prepare_only,
            family_probes,
            eval_decoded,
        } => {
            let probes = parse_probes(&family_probes)?;
            let flags = Flags { bench, keep, prepare_only, eval_decoded };
            experiments(&common, &out_dir, &targets, &menu, &only, flags, &probes)
        }
    }
}

/// One measured configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Row {
    name: String,
    target: Option<f64>,
    method: String,
    embeddings: String,
    body_bits: f64,
    file_bytes: u64,
    /// All file bytes × 8 / all parameters.
    file_bits: f64,
    predicted_kl: Option<f64>,
    /// Prediction with the per-family probes (when measured).
    #[serde(default)]
    predicted_kl_family: Option<f64>,
    quality: Quality,
    /// The same file with every tensor decoded at load (`--eval-decoded`).
    #[serde(default)]
    quality_decoded: Option<Quality>,
    runtime: Option<RuntimeSummary>,
    speed: Option<Speed>,
    build_seconds: f64,
    /// Chosen spec → tensor count.
    mix: BTreeMap<String, usize>,
}

fn menu_named(name: &str) -> NanoResult<Vec<Spec>> {
    let all = research_menu();
    Ok(match name {
        "research" => all,
        "main" => all
            .into_iter()
            .filter(|s| !matches!(s.family(), Family::Vq | Family::DenseSparse | Family::HadamardRtn))
            .collect(),
        other => return Err(NanoError::InvalidInput(format!("--menu {other} (research | main)"))),
    })
}

/// The uniform encodings nearest to `target` bits, per family present in the menu.
fn uniform_for(target: f64, menu: &[Spec]) -> Vec<(String, String)> {
    let mut v = Vec::new();
    let has = |id: &str| menu.iter().any(|s| s.id() == id);
    // The largest nominal width not above the target (+0.25 for group overheads).
    let pick = |items: &[(f64, &str)]| {
        items.iter().filter(|x| x.0 <= target + 0.25).max_by(|a, b| a.0.total_cmp(&b.0)).map(|x| x.1.to_string())
    };
    let tables: [(&str, &[(f64, &str)]); 7] = [
        ("rtn-g128", &[(4.0, "rtn-b4-g128-asym"), (3.0, "rtn-b3-g128-asym"), (2.0, "rtn-b2-g128-asym")]),
        ("rtn-g64", &[(4.0, "rtn-b4-g64-asym"), (3.0, "rtn-b3-g64-asym"), (2.0, "rtn-b2-g64-asym")]),
        ("gptq", &[(4.0, "gptq-b4-g128-asym"), (3.0, "gptq-b3-g128-asym"), (2.0, "gptq-b2-g64-asym")]),
        ("hadamard-gptq", &[(4.0, "hgptq-b4-g128-asym"), (3.0, "hgptq-b3-g128-asym"), (2.0, "hgptq-b2-g64-asym")]),
        ("vq", &[(4.0, "vq-d2-k8"), (3.0, "vq-d3-k9"), (2.5, "vq-d4-k10")]),
        ("dense-sparse", &[(3.75, "ds-b3-g128-s0.75"), (2.8, "ds-b2-g64-s0.5"), (2.4, "ds-b2-g128-s0.25")]),
        ("native-q4", &[(4.0, "rtn-b4-g64-sym")]),
    ];
    for (name, items) in tables {
        if let Some(id) = pick(items)
            && has(&id)
            && (name != "native-q4" || target >= 3.5)
        {
            v.push((format!("{name}:{id}"), id));
        }
    }
    v
}

/// The pipeline configuration of `experiments` (all families, no thresholds) and its menu.
fn experiment_config(
    common: &Common,
    out_dir: &Path,
    menu: &str,
    family_probes: &[Spec],
) -> NanoResult<(PipelineConfig, Vec<Spec>)> {
    let mut c = common.config(&out_dir.join("unused.jng"), ProfileKind::Custom);
    c.custom = Some(CustomProfile {
        body_bits: 4.0,
        max_kl: f64::INFINITY,
        max_ppl_ratio: f64::INFINITY,
        min_top1: 0.0,
        families: Family::ALL.into_iter().collect(),
        native_only: false,
        embeddings: EmbeddingPolicy::Int8,
    });
    let mut m = menu_named(menu)?;
    if !m.contains(&c.probe) {
        m.push(c.probe.clone());
    }
    c.menu = Some(m.clone());
    c.family_probes = family_probes.to_vec();
    Ok((c, m))
}

fn parse_probes(ids: &[String]) -> NanoResult<Vec<Spec>> {
    ids.iter()
        .map(|id| nano_pipeline::spec::find(id).ok_or_else(|| NanoError::InvalidInput(format!("unknown spec {id}"))))
        .collect()
}

/// Switches of `experiments`.
#[derive(Debug, Clone, Copy)]
struct Flags {
    bench: bool,
    keep: bool,
    prepare_only: bool,
    eval_decoded: bool,
}

fn experiments(
    common: &Common,
    out_dir: &Path,
    targets: &[f64],
    menu: &str,
    only: &[String],
    flags: Flags,
    family_probes: &[Spec],
) -> NanoResult<()> {
    let Flags { bench: do_bench, keep, prepare_only, eval_decoded } = flags;
    std::fs::create_dir_all(out_dir)?;
    let (c, m) = experiment_config(common, out_dir, menu, family_probes)?;
    let sink = progress();
    let rep = Reporter::new(&sink, CancelToken::new());
    let t0 = Instant::now();
    let p = pipeline::prepare(&c, &rep)?;
    eprintln!(
        "prepared in {:.1}s; timings: {}",
        t0.elapsed().as_secs_f64(),
        serde_json::to_string(&p.timings).unwrap_or_default()
    );
    write_json(
        &out_dir.join("prepare.json"),
        &serde_json::json!({
            "timings": p.timings, "calib": p.calib, "sensitivity": p.sensitivity, "family_sensitivity": p.family_sensitivity, "hardware": p.hardware,
            "heldout": p.heldout_id, "calibration": p.calibration_id, "sensitivity_text": p.sensitivity_id,
            "reference_ppl": p.reference.ppl(), "reference_top1": p.reference.top1_accuracy(), "scored": p.reference.scored(),
            "stats": p.stats_summary, "model": { "total_params": p.info.total_params, "body_params": p.info.body_params, "embedding_params": p.info.embedding_params },
        }),
    )?;
    write_json(&out_dir.join("menus.json"), &p.menus)?;
    if prepare_only {
        return Ok(());
    }

    // The comparison rows use the primary (rtn) probe; `jng-auto-fs` adds the family probes.
    let sens = p.sensitivities_with(false);
    let sens_fs = p.sensitivities_with(true);
    let mut configs: Vec<(String, Option<f64>, Plan, EmbeddingPolicy)> = Vec::new();
    let lossless_plan = allocation::uniform(&p.menus, "lossless", Some(&sens))?;
    configs.push(("lossless".into(), None, lossless_plan.clone(), EmbeddingPolicy::Lossless));
    configs.push(("embeddings-int8-only".into(), None, lossless_plan, EmbeddingPolicy::Int8));
    for &t in targets {
        for (name, id) in uniform_for(t, &m) {
            configs.push((
                format!("{t}:uniform:{name}"),
                Some(t),
                allocation::uniform(&p.menus, &id, Some(&sens))?,
                EmbeddingPolicy::Int8,
            ));
        }
        let fam = |f: &[Family]| f.iter().copied().collect::<BTreeSet<Family>>();
        let menu_fams: BTreeSet<Family> = m.iter().map(Spec::family).collect();
        let allocs = vec![
            ("alloc:rtn", fam(&[Family::Rtn]), false),
            ("alloc:gptq", fam(&[Family::Gptq]), false),
            ("alloc:hadamard-gptq", fam(&[Family::HadamardGptq]), false),
            ("jng-auto", menu_fams.clone(), false),
        ];
        for (name, f, native) in allocs {
            match allocation::allocate_plan(&p.menus, &sens, &f, native, t) {
                Ok(plan) => configs.push((format!("{t}:{name}"), Some(t), plan, EmbeddingPolicy::Int8)),
                Err(e) => eprintln!("{t}:{name}: {e}"),
            }
        }
        // Equal-size tests of the bit allocation (H6): allocate within one family at exactly
        // the size of its uniform encoding.
        for (name, id) in uniform_for(t, &m) {
            let Some(fam_name) = name.split(':').next() else { continue };
            let Some(spec) = nano_pipeline::spec::find(&id) else { continue };
            if !matches!(spec.family(), Family::Rtn | Family::Gptq | Family::HadamardGptq) || fam_name == "native-q4" {
                continue;
            }
            let u = allocation::uniform(&p.menus, &id, Some(&sens))?;
            match allocation::allocate_plan(&p.menus, &sens, &fam(&[spec.family()]), false, u.body_bits) {
                Ok(plan) => configs.push((format!("{t}:alloc-eq:{fam_name}"), Some(t), plan, EmbeddingPolicy::Int8)),
                Err(e) => eprintln!("{t}:alloc-eq:{fam_name}: {e}"),
            }
        }
        // Objective test (H1): the same menu allocated by weight-space error (rel_fro², no
        // activations) instead of predicted KL.
        match allocation::allocate_by(&p.menus, &menu_fams, false, t, &|_, c| c.rel_fro * c.rel_fro) {
            Ok(mut plan) => {
                plan.predicted_kl = Some(allocation::predict(&p.menus, &plan.choice, &sens)?);
                configs.push((format!("{t}:auto-weight-space"), Some(t), plan, EmbeddingPolicy::Int8));
            }
            Err(e) => eprintln!("{t}:auto-weight-space: {e}"),
        }
        if !family_probes.is_empty() {
            match allocation::allocate_plan(&p.menus, &sens_fs, &menu_fams, false, t) {
                Ok(plan) => configs.push((format!("{t}:jng-auto-fs"), Some(t), plan, EmbeddingPolicy::Int8)),
                Err(e) => eprintln!("{t}:jng-auto-fs: {e}"),
            }
        }
        // Only natively executed encodings (q4/q8, `qa` incl. Hadamard-rotated): what
        // `maximum-performance` and a RAM-tight `auto` allocate from.
        let native_fams = nano_pipeline::profile::native_families();
        let native_sens = if family_probes.is_empty() { &sens } else { &sens_fs };
        match allocation::allocate_plan(&p.menus, native_sens, &native_fams, true, t) {
            Ok(plan) => configs.push((format!("{t}:jng-auto-native"), Some(t), plan, EmbeddingPolicy::Int8)),
            Err(e) => eprintln!("{t}:jng-auto-native: {e}"),
        }
        if t >= 4.0 {
            // The maximum-performance budget.
            let nt = 4.5;
            match allocation::allocate_plan(&p.menus, native_sens, &native_fams, true, nt) {
                Ok(plan) => configs.push((format!("{nt}:jng-auto-native"), Some(nt), plan, EmbeddingPolicy::Int8)),
                Err(e) => eprintln!("{nt}:jng-auto-native: {e}"),
            }
        }
    }

    let results_p = out_dir.join("results.json");
    let mut rows: Vec<Row> = read_json(&results_p).unwrap_or_default();
    if !family_probes.is_empty() {
        // Earlier rows: add the family-probe prediction of the same (deterministic) plan.
        for (name, _, plan, _) in &configs {
            if let Some(r) = rows.iter_mut().find(|r| &r.name == name && r.predicted_kl_family.is_none()) {
                r.predicted_kl_family = Some(allocation::predict(&p.menus, &plan.choice, &sens_fs)?);
            }
        }
        write_json(&results_p, &rows)?;
    }
    let heldout_text = c.heldout.path.clone();
    for (name, target, plan, emb) in configs {
        if (!only.is_empty() && !only.iter().any(|o| name.starts_with(o.as_str())))
            || rows.iter().any(|r| r.name == name)
        {
            continue;
        }
        eprintln!("== {name}: {} ({:.3} body bits, predicted KL {:?})", plan.method, plan.body_bits, plan.predicted_kl);
        let file = out_dir.join(format!("{}.jng", name.replace([':', '/'], "_")));
        let t = Instant::now();
        let built = p.build(&plan, emb, &file, serde_json::json!({ "experiment": name }))?;
        let build_seconds = t.elapsed().as_secs_f64();
        let quality = p.evaluate(&file, &rep)?;
        let quality_decoded = if eval_decoded {
            Some(p.evaluate_with(&file, &rep, false, nano_runtime::WeightMode::Auto)?)
        } else {
            None
        };
        let (speed, runtime) =
            if do_bench { bench_subprocess(&file, &heldout_text, common.threads)? } else { (None, None) };
        let mut mix = BTreeMap::new();
        for id in plan.choice.values() {
            *mix.entry(id.clone()).or_insert(0) += 1;
        }
        let row = Row {
            name: name.clone(),
            target,
            method: plan.method.clone(),
            embeddings: format!("{emb:?}"),
            body_bits: plan.body_bits,
            file_bytes: built.file_bytes,
            file_bits: built.file_bytes as f64 * 8.0 / p.info.total_params as f64,
            predicted_kl: plan.predicted_kl,
            predicted_kl_family: if family_probes.is_empty() {
                None
            } else {
                Some(allocation::predict(&p.menus, &plan.choice, &sens_fs)?)
            },
            quality,
            quality_decoded,
            runtime,
            speed,
            build_seconds,
            mix,
        };
        eprintln!(
            "   ppl {:.3} (×{:.4}) KL {:.4} top1 {:.4} | {:.3} file bits, {} bytes",
            quality.ppl, quality.ppl_ratio, quality.mean_kl, quality.top1_agreement, row.file_bits, row.file_bytes
        );
        if let Some(d) = &quality_decoded {
            eprintln!(
                "   decoded: ppl {:.4} KL {:.5} top1 {:.4} | native: ppl {:.4} KL {:.5}",
                d.ppl, d.mean_kl, d.top1_agreement, quality.ppl, quality.mean_kl
            );
        }
        rows.push(row);
        write_json(&results_p, &rows)?;
        if !keep {
            let _ = std::fs::remove_file(&file);
        }
    }
    let mut source_speed = None;
    if do_bench {
        source_speed = source_bench(&common.model, &heldout_text, common.threads, out_dir)?;
    }
    write_atomic(&out_dir.join("results.md"), table(&p, &rows, source_speed.as_ref()).as_bytes())?;
    eprintln!("results: {}", out_dir.join("results.md").display());
    Ok(())
}

fn exe_bench(args: &[String]) -> NanoResult<serde_json::Value> {
    let out = std::process::Command::new(std::env::current_exe()?).args(args).output()?;
    if !out.status.success() {
        return Err(NanoError::Internal(format!("bench failed: {}", String::from_utf8_lossy(&out.stderr))));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().last().unwrap_or_default();
    serde_json::from_str(line).map_err(|e| NanoError::Internal(format!("bench output: {e}: {line}")))
}

fn bench_subprocess(file: &Path, text: &Path, threads: usize) -> NanoResult<(Option<Speed>, Option<RuntimeSummary>)> {
    let v = exe_bench(&[
        "bench".into(),
        "--jng".into(),
        file.display().to_string(),
        "--text".into(),
        text.display().to_string(),
        "--threads".into(),
        threads.to_string(),
    ])?;
    let speed = serde_json::from_value(v["speed"].clone()).ok();
    let runtime = serde_json::from_value(v["runtime"].clone()).ok();
    Ok((speed, runtime))
}

fn source_bench(model: &Path, text: &Path, threads: usize, out_dir: &Path) -> NanoResult<Option<Speed>> {
    let p = out_dir.join("source_speed.json");
    if let Ok(s) = read_json::<Speed>(&p) {
        return Ok(Some(s));
    }
    let v = exe_bench(&[
        "bench".into(),
        "--model".into(),
        model.display().to_string(),
        "--text".into(),
        text.display().to_string(),
        "--threads".into(),
        threads.to_string(),
    ])?;
    let s: Option<Speed> = serde_json::from_value(v["speed"].clone()).ok();
    if let Some(s) = &s {
        write_json(&p, s)?;
    }
    Ok(s)
}

fn table(p: &Prepared, rows: &[Row], source: Option<&Speed>) -> String {
    use std::fmt::Write as _;
    let mut s = String::new();
    let _ = writeln!(
        s,
        "# {} — held-out wikitext-2 test, {} positions (ctx {}), reference ppl {:.3}\n",
        p.cfg.model_dir.display(),
        p.reference.scored(),
        p.cfg.ctx,
        p.reference.ppl()
    );
    let _ = writeln!(
        s,
        "body bits = decoder linear weights, true stored bytes; file bits = all file bytes × 8 / all parameters (embeddings int8 in every lossy row).\n"
    );
    let _ = writeln!(
        s,
        "| config | body bits | file bits | MiB | ppl | ppl ratio | mean KL | pred. KL | pred. KL (family probes) | top-1 agr. | native/decoded | RAM weights MiB | decode tok/s | decode tok/CPU·s | prefill tok/s | TTFT s | peak RSS MiB | decoded: ppl / KL |"
    );
    let _ = writeln!(s, "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    if let Some(v) = source {
        let _ = writeln!(
            s,
            "| source bf16 | 16 | 16 | {:.1} | {:.3} | 1 | 0 | — | — | 1 | — | {:.1} | {:.2} | {} | {:.1} | {:.3} | {} | — |",
            p.info.bf16_bytes as f64 / 1048576.0,
            p.reference.ppl(),
            v.weight_bytes as f64 / 1048576.0,
            v.decode_tokens_per_second,
            v.decode_tokens_per_cpu_second.map_or("—".into(), |x| format!("{x:.2}")),
            v.prefill_tokens_per_second,
            v.ttft_seconds,
            v.peak_rss_bytes.map_or("—".into(), |b| (b >> 20).to_string())
        );
    }
    for r in rows {
        let q = &r.quality;
        let sp = r.speed.as_ref();
        let _ = writeln!(
            s,
            "| {} | {:.3} | {:.3} | {:.1} | {:.3} | {:.4} | {:.4} | {} | {} | {:.4} | {} | {} | {} | {} | {} | {} | {} | {} |",
            r.name,
            if r.body_bits.is_finite() { r.body_bits } else { f64::NAN },
            r.file_bits,
            r.file_bytes as f64 / 1048576.0,
            q.ppl,
            q.ppl_ratio,
            q.mean_kl,
            r.predicted_kl.map_or("—".into(), |x| format!("{x:.4}")),
            r.predicted_kl_family.map_or("—".into(), |x| format!("{x:.4}")),
            q.top1_agreement,
            r.runtime.as_ref().map_or("—".into(), |x| format!("{}/{}", x.native_tensors, x.decoded_tensors)),
            r.runtime.as_ref().map_or("—".into(), |x| format!("{:.1}", x.runtime_weight_bytes as f64 / 1048576.0)),
            sp.map_or("—".into(), |x| format!("{:.2}", x.decode_tokens_per_second)),
            sp.and_then(|x| x.decode_tokens_per_cpu_second).map_or("—".into(), |x| format!("{x:.2}")),
            sp.map_or("—".into(), |x| format!("{:.1}", x.prefill_tokens_per_second)),
            sp.map_or("—".into(), |x| format!("{:.3}", x.ttft_seconds)),
            sp.and_then(|x| x.peak_rss_bytes).map_or("—".into(), |b| (b >> 20).to_string()),
            r.quality_decoded.map_or("—".into(), |d| format!("{:.4} / {:.5}", d.ppl, d.mean_kl)),
        );
    }
    let _ = writeln!(s, "\n## Mixes\n");
    for r in rows.iter().filter(|r| r.mix.len() > 1) {
        let _ = writeln!(
            s,
            "- **{}**: {}",
            r.name,
            r.mix.iter().map(|(k, v)| format!("{k} ×{v}")).collect::<Vec<_>>().join(", ")
        );
    }
    s
}
