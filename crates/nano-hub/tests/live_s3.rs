//! Live check of the SigV4 bucket source against a running S3-compatible server (AWS S3,
//! MinIO, Jafari Storage). Ignored by default (tests never need the network); run with
//!
//! ```text
//! NANO_LIVE_S3_ENDPOINT=http://127.0.0.1:9100 NANO_LIVE_S3_ACCESS_KEY_ID=… \
//! NANO_LIVE_S3_SECRET_ACCESS_KEY=… NANO_LIVE_S3_REPO=documents \
//! cargo test -p nano-hub --test live_s3 -- --ignored --nocapture
//! ```
//!
//! Read-only: lists `NANO_LIVE_S3_REPO` (`bucket[/prefix]`) and downloads its smallest
//! non-empty object through a presigned URL.

use nano_hub::*;

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

#[tokio::test]
#[ignore = "needs a running S3-compatible server (NANO_LIVE_S3_*)"]
async fn live_bucket_listing_and_presigned_get() {
    let (Some(endpoint), Some(id), Some(secret), Some(repo)) = (
        env("NANO_LIVE_S3_ENDPOINT"),
        env("NANO_LIVE_S3_ACCESS_KEY_ID"),
        env("NANO_LIVE_S3_SECRET_ACCESS_KEY"),
        env("NANO_LIVE_S3_REPO"),
    ) else {
        eprintln!("NANO_LIVE_S3_* not set; nothing to do");
        return;
    };
    let mut cfg = BucketConfig::anonymous(endpoint);
    if env("NANO_LIVE_S3_VIRTUAL").is_some() {
        cfg.addressing = Addressing::VirtualHosted;
    }
    cfg.s3 = Some(S3Auth {
        credentials: S3Credentials {
            access_key_id: id,
            secret_access_key: Token::new(secret),
            session_token: env("NANO_LIVE_S3_SESSION_TOKEN").map(Token::new),
        },
        region: env("NANO_LIVE_S3_REGION").unwrap_or_else(|| "us-east-1".into()),
        presign_expiry: DEFAULT_PRESIGN_EXPIRY,
    });
    let src = Bucket::new(cfg).unwrap();
    let d = src.details(&repo, None).await.unwrap();
    eprintln!("{} objects under {repo}", d.files.len());
    assert!(!d.files.is_empty());
    let smallest = d.files.iter().filter(|f| f.size.is_some_and(|s| s > 0)).min_by_key(|f| f.size).unwrap();
    let rf = src.remote_file(&d, &smallest.path).unwrap();
    let signed = src.signer().unwrap().presign_get(&reqwest::Url::parse(&rf.url).unwrap()).unwrap();
    let resp = reqwest::Client::builder().no_proxy().build().unwrap().get(signed).send().await.unwrap();
    let status = resp.status();
    let body = resp.bytes().await.unwrap();
    eprintln!("GET {} → {status}, {} bytes", smallest.path, body.len());
    assert!(status.is_success());
    assert_eq!(Some(body.len() as u64), smallest.size);
    // The unsigned URL is refused.
    let plain = reqwest::Client::builder().no_proxy().build().unwrap().get(&rf.url).send().await.unwrap();
    eprintln!("unsigned GET → {}", plain.status());
    assert!(plain.status().as_u16() == 403 || plain.status().as_u16() == 401);
}
