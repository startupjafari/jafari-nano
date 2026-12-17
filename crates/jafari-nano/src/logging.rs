//! `tracing` setup (TD-013): local only, stderr (so `--json` stdout stays one clean JSON
//! document), optional file under `<data_dir>/logs/`.
//!
//! Level precedence: `--log-level` > `-v`/`-vv` > `logging.level` (which already includes
//! `JAFARI_NANO_LOGGING__LEVEL`). `RUST_LOG` is deliberately not read: one mechanism.

use crate::cli::GlobalArgs;
use nano_core::config::LogFormat;
use nano_core::{LoadedConfig, NanoError, NanoResult};
use std::io::IsTerminal;
use std::sync::Arc;
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::prelude::*;
use tracing_subscriber::{EnvFilter, Layer, Registry};

type BoxedLayer = Box<dyn Layer<Registry> + Send + Sync>;

pub use nano_api::admin::LOG_FILE;

/// Check a filter string without installing it (`config validate`, `doctor`).
pub fn validate_filter(filter: &str) -> Result<(), String> {
    EnvFilter::try_new(filter).map(|_| ()).map_err(|e| e.to_string())
}

pub fn init(global: &GlobalArgs, config: Option<&LoadedConfig>) -> NanoResult<()> {
    let logging = config.map(|c| c.config.logging.clone()).unwrap_or_default();
    let filter = match (&global.log_level, global.verbose) {
        (Some(level), _) => {
            EnvFilter::try_new(level).map_err(|e| NanoError::InvalidInput(format!("--log-level `{level}`: {e}")))?
        }
        (None, 1) => EnvFilter::new("debug"),
        (None, v) if v >= 2 => EnvFilter::new("trace"),
        // A bad `logging.level` must not make `version` or `config validate` unusable:
        // warn and fall back. `config validate` and `doctor` report it as an error.
        (None, _) => EnvFilter::try_new(&logging.level).unwrap_or_else(|e| {
            eprintln!("{}", crate::tr!(crate::i18n::catalog::ui::BAD_LOG_LEVEL, level = logging.level, error = e));
            EnvFilter::new("info")
        }),
    };

    let mut layers: Vec<BoxedLayer> = vec![layer(logging.format, std::io::stderr, std::io::stderr().is_terminal())];
    if logging.to_file
        && let Some(cfg) = config
    {
        let dir = cfg.config.data_dir().join("logs");
        match open_log_file(&dir) {
            Ok(file) => layers.push(layer(logging.format, Arc::new(file), false)),
            Err(e) => eprintln!(
                "{}",
                crate::tr!(crate::i18n::catalog::ui::LOG_FILE_FAILED, path = dir.join(LOG_FILE).display(), error = e)
            ),
        }
    }
    // A subscriber may already be installed (tests); that is not an error for the CLI.
    let _ = tracing_subscriber::registry().with(layers).with(filter).try_init();
    Ok(())
}

fn layer<W>(format: LogFormat, writer: W, ansi: bool) -> BoxedLayer
where
    W: for<'w> MakeWriter<'w> + Send + Sync + 'static,
{
    let base = tracing_subscriber::fmt::layer().with_writer(writer).with_ansi(ansi);
    match format {
        LogFormat::Human => base.boxed(),
        LogFormat::Json => base.json().boxed(),
    }
}

fn open_log_file(dir: &std::path::Path) -> std::io::Result<std::fs::File> {
    std::fs::create_dir_all(dir)?;
    std::fs::OpenOptions::new().create(true).append(true).open(dir.join(LOG_FILE))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters() {
        validate_filter("info").unwrap();
        validate_filter("info,nano_resources=trace").unwrap();
        assert!(validate_filter("info,nano_resources=loud").is_err());
    }
}
