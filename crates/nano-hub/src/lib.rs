//! # nano-hub — Jafari Model Hub (ТЗ-3 §4)
//!
//! One catalog over many places a model can live:
//!
//! | Source | Search | Details | Files |
//! |---|---|---|---|
//! | Hugging Face ([`HuggingFace`]) | `/api/models` | `/api/models/{id}/revision/{rev}?blobs=true` | `/{id}/resolve/{commit}/{path}` |
//! | ModelScope ([`ModelScope`]) | website endpoint (undocumented) | API v1 info + repo files | API v1 `repo?FilePath=` |
//! | GitHub releases ([`GitHub`]) | — | release assets + `/license` | asset URLs |
//! | Direct URL ([`UrlSource`]) | — | `HEAD` probe | the URL (presigned OK) |
//! | S3 bucket ([`Bucket`]) | — | S3 `ListObjectsV2`, anonymous/bearer/SigV4 | object URLs (presigned per request) |
//! | Local / mounted share ([`LocalSource`]) | names under roots | bounded scan + headers | `file://` |
//!
//! Each source returns [`ModelDetails`]; [`ModelCard::from_details`] derives the catalog
//! card (architecture, parameters with provenance, variants with quantization and real
//! bits per weight, license id, context, capabilities, runners, merge family) and
//! [`plan_download`] the file list and size for a chosen variant. Downloading is
//! `nano-download`'s job; license interpretation is `nano-license`'s.
//!
//! Security: tokens ([`Token`]) are bound to their source's host, never printed; gated and
//! private repositories are reported (`gate`, `requires_auth`), never worked around.

pub mod cache;
pub mod card;
pub mod files;
pub mod gguf;
pub mod http;
pub mod hub;
pub mod params;
pub mod plan;
pub mod readme;
pub mod secret;
pub mod sigv4;
pub mod source;
pub mod types;

pub use card::{Capability, ModelCard, NANO_RUNTIME_ARCHITECTURES, Requirements, Runner, Variant};
pub use files::FileKind;
pub use http::HttpOptions;
pub use hub::{CacheOptions, Hub};
pub use plan::{Components, DownloadPlan, PlanRequest, PlannedFile, plan_download};
pub use secret::Token;
pub use sigv4::S3Credentials;
pub use source::ModelSource;
pub use source::bucket::{Addressing, Bucket, BucketConfig, DEFAULT_PRESIGN_EXPIRY, S3Auth, S3Signer};
pub use source::github::{GitHub, GitHubConfig};
pub use source::huggingface::{HuggingFace, HuggingFaceConfig};
pub use source::local::{LocalConfig, LocalSource};
pub use source::modelscope::{ModelScope, ModelScopeConfig};
pub use source::url::{HostToken, UrlSource, UrlSourceConfig};
pub use types::{
    Gate, GgufFacts, ModelDetails, ModelSummary, ParamCount, ParamSource, RemoteFile, RepoFile, SearchPage,
    SearchQuery, SortBy, SourceKind, StorageFormat,
};
