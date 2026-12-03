//! reqwest is unified with `rustls-no-provider` across the workspace; without an installed
//! crypto provider the first `reqwest::Client` panics. `Services::open` installs one.
//! Own test binary: the provider is process-global.

use nano_api::{Services, ServicesOptions};
use nano_infer::manager::BackendEntry;
use nano_infer::mock::{MockBackend, MockConfig};
use std::sync::Arc;

#[test]
fn http_client_works_after_services_open() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = nano_core::NanoConfig::default();
    cfg.engine.data_dir = Some(dir.path().to_path_buf());
    let _services = Services::open(
        cfg,
        ServicesOptions {
            local_backend: Some(BackendEntry::new(Arc::new(MockBackend::new(MockConfig::default())))),
            in_memory_registry: true,
            ..Default::default()
        },
    )
    .unwrap();
    reqwest::Client::builder().build().expect("reqwest client without a panic");
}
