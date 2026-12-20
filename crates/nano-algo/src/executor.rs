//! `AlgoExecutor`: runs `StepKind::Algorithmic { handler }` steps.

use crate::common::{Answer, Clock, Input, Instr, Module, NotApplicable, refuse};
use crate::detect::solve_auto;
use crate::num;
use crate::present::{Presentation, exact_value, split_presentation};
use async_trait::async_trait;
use nano_core::{ExecCtx, Executor, Language, NanoError, NanoResult, Output, RouteKind, Step, StepKind, StepOutput};
use std::sync::Arc;
use std::time::Instant;

/// Deterministic executor. Without a clock, relative dates are `NotApplicable`.
#[derive(Debug, Clone, Default)]
pub struct AlgoExecutor {
    clock: Option<Arc<dyn Clock>>,
}

impl AlgoExecutor {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_clock(clock: Arc<dyn Clock>) -> Self {
        AlgoExecutor { clock: Some(clock) }
    }

    /// Synchronous core: run `handler` (`auto` or a module name) on `text`.
    ///
    /// Presentation sentences ("Ответь только числом.", "Округли до сотых.") are removed
    /// first ([`split_presentation`]); the module solves the task and the answer is then
    /// given in the requested form, or refused when it cannot take that form. When the task
    /// without them is not answerable, the whole text is tried as written (a module may
    /// interpret a sentence itself, e.g. arithmetic with its own rounding phrase).
    pub fn run(&self, handler: &str, text: &str, language: Language) -> NanoResult<Answer> {
        let (core, pres) = split_presentation(text);
        let solve = |t: &str| -> NanoResult<Answer> {
            let input = Input::with_language(t, language).with_clock(self.clock.as_deref());
            let result = if handler == "auto" {
                solve_auto(&input)
            } else {
                let m = Module::from_handler(handler)
                    .ok_or_else(|| NanoError::InvalidInput(format!("unknown algorithmic handler `{handler}`")))?;
                m.solve(&input)
            };
            result.map_err(NanoError::from)
        };
        if pres.is_empty() {
            return solve(text);
        }
        match solve(&core) {
            Ok(a) => present(a, &pres).map_err(NanoError::from),
            Err(e @ NanoError::NotApplicable { .. }) => solve(text).map_err(|_| e),
            Err(e) => Err(e),
        }
    }

    /// Synchronous step: `run` plus the `StepOutput` mapping used by [`Executor::execute`].
    pub fn run_step(&self, handler: &str, text: &str, language: Language) -> NanoResult<StepOutput> {
        let start = Instant::now();
        self.run(handler, text, language).map(|a| to_output(a, start.elapsed().as_secs_f64() * 1000.0))
    }
}

/// Give an answer in the requested presentation; refuse when the exact answer cannot take
/// that form (a list asked as one number, an irrational value without a precision, ...).
pub fn present(a: Answer, pres: &Presentation) -> Result<Answer, NotApplicable> {
    if a.is_error {
        // "Division by zero" is the answer; it cannot be a number.
        return Ok(a);
    }
    let mut a = a;
    if let Some(places) = pres.round {
        let q = exact_value(&a)
            .ok_or_else(|| refuse(format!("rounding asked, but the answer `{}` is not a number", a.primary())))?;
        let r = num::round_places(&q, places);
        a = Answer { text: r.clone(), bare: Some(r), json: None, ..a };
    }
    for &instr in &pres.forms {
        a = present_form(a, instr)?;
    }
    Ok(a)
}

fn present_form(a: Answer, instr: Instr) -> Result<Answer, NotApplicable> {
    let p = a.primary().trim().to_string();
    let lower = p.to_lowercase();
    let b = p.as_bytes();
    let digits = |r: std::ops::Range<usize>| b.get(r).is_some_and(|s| s.iter().all(u8::is_ascii_digit));
    let ok = match instr {
        Instr::Result => true,
        Instr::Number => {
            let t = p.strip_prefix('-').unwrap_or(&p);
            !t.is_empty()
                && t.split_once('.').map_or(t.bytes().all(|c| c.is_ascii_digit()), |(i, f)| {
                    !i.is_empty() && !f.is_empty() && (i.bytes().chain(f.bytes())).all(|c| c.is_ascii_digit())
                })
        }
        Instr::Word => !p.is_empty() && !p.contains(char::is_whitespace),
        Instr::YesNo => matches!(lower.as_str(), "да" | "нет" | "yes" | "no"),
        Instr::Json => a.json.is_some() || crate::json::parse(&p).is_ok(),
        Instr::IsoDate => {
            p.len() == 10 && digits(0..4) && b[4] == b'-' && digits(5..7) && b[7] == b'-' && digits(8..10)
        }
        Instr::HhMm => p.len() == 5 && digits(0..2) && b[2] == b':' && digits(3..5),
    };
    if !ok {
        return Err(refuse(format!("the exact answer `{p}` cannot be given in the requested form ({instr:?})")));
    }
    Ok(Answer { text: p, ..a })
}

fn to_output(a: Answer, elapsed_ms: f64) -> StepOutput {
    // Structured results (JSON transforms, extracted item lists) are JSON; everything
    // else, including pretty-printed JSON whose layout is the answer, is text.
    let output = match (a.module, a.json) {
        (Module::Json | Module::Extract, Some(v)) => Output::Json(v),
        _ => Output::Text(a.text),
    };
    StepOutput {
        output,
        executor: a.module.executor_id().to_string(),
        confidence: 1.0,
        model: None,
        gen_stats: None,
        elapsed_ms,
    }
}

#[async_trait]
impl Executor for AlgoExecutor {
    fn route(&self) -> RouteKind {
        RouteKind::Algorithmic
    }

    async fn execute(&self, step: &Step, ctx: &ExecCtx) -> NanoResult<StepOutput> {
        let StepKind::Algorithmic { handler } = &step.kind else {
            return Err(NanoError::InvalidInput("AlgoExecutor received a non-algorithmic step".into()));
        };
        if ctx.cancel.is_cancelled() {
            return Err(NanoError::Cancelled);
        }
        let start = Instant::now();
        let lang = ctx.request.language;
        // Program-aided chains: a previous non-algorithmic step may have produced a formal
        // representation (an expression); try it first, then fall back to the request itself.
        if let Some(prev) = ctx.previous.last().filter(|p| !p.executor.starts_with("algo.")) {
            let formal = prev.output.to_text();
            match self.run(handler, formal.trim(), nano_core::normalize::detect_language(&formal)) {
                Ok(a) => return Ok(to_output(a, start.elapsed().as_secs_f64() * 1000.0)),
                Err(NanoError::NotApplicable { .. }) => {}
                Err(e) => return Err(e),
            }
        }
        self.run(handler, &ctx.request.text, lang).map(|a| to_output(a, start.elapsed().as_secs_f64() * 1000.0))
    }
}
