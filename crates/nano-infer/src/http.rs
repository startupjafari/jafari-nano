//! HTTP plumbing shared by the backends: client construction (TLS provider), a bounded
//! SSE decoder and the streaming loop with cancellation, deadline and backpressure.

use futures_util::StreamExt;
use nano_core::{CancellationToken, NanoError, NanoResult, TokenSink};
use std::time::{Duration, Instant};

/// Longest SSE line accepted from a server (protects against a peer that never sends `\n`).
const MAX_SSE_LINE: usize = 4 << 20;
/// Longest SSE event (sum of its data lines).
const MAX_SSE_EVENT: usize = 8 << 20;

/// Build a reqwest client. `loopback = true` disables proxies (a system proxy must never
/// see traffic to a local runtime or its API key).
pub(crate) fn client(loopback: bool, connect_timeout: Duration) -> NanoResult<reqwest::Client> {
    #[cfg(feature = "tls")]
    install_tls_provider();
    let mut b = reqwest::Client::builder().connect_timeout(connect_timeout).tcp_nodelay(true).pool_max_idle_per_host(8);
    if loopback {
        b = b.no_proxy();
        // Local runtimes speak plain HTTP. An empty root store keeps the client buildable on
        // hosts and containers without system CA certificates (the platform verifier would
        // fail there); `https://` to loopback is then rejected, never silently trusted.
        #[cfg(feature = "tls")]
        {
            b = b.tls_certs_only(Vec::<reqwest::Certificate>::new());
        }
    }
    b.build().map_err(|e| NanoError::Internal(format!("cannot build HTTP client: {e}")))
}

/// rustls needs a process-wide crypto provider when reqwest is built with
/// `rustls-no-provider`. We install `ring` unless the application installed one already.
#[cfg(feature = "tls")]
fn install_tls_provider() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if rustls::crypto::CryptoProvider::get_default().is_none() {
            // Err means another thread installed one first; either way a provider exists.
            let _ = rustls::crypto::ring::default_provider().install_default();
        }
    });
}

/// Incremental Server-Sent Events decoder: bytes in, `data:` payloads out.
#[derive(Debug, Default)]
pub(crate) struct SseDecoder {
    line: Vec<u8>,
    data: String,
}

impl SseDecoder {
    pub(crate) fn push(&mut self, chunk: &[u8], out: &mut Vec<String>) -> NanoResult<()> {
        for &b in chunk {
            if b == b'\n' {
                let mut line = std::mem::take(&mut self.line);
                if line.last() == Some(&b'\r') {
                    line.pop();
                }
                self.line_done(&line, out)?;
            } else {
                if self.line.len() >= MAX_SSE_LINE {
                    return Err(NanoError::backend("http", "SSE line exceeds 4 MiB"));
                }
                self.line.push(b);
            }
        }
        Ok(())
    }

    /// Flush a trailing event when the stream ends without a blank line.
    pub(crate) fn finish(&mut self, out: &mut Vec<String>) -> NanoResult<()> {
        if !self.line.is_empty() {
            let line = std::mem::take(&mut self.line);
            self.line_done(&line, out)?;
        }
        if !self.data.is_empty() {
            out.push(std::mem::take(&mut self.data));
        }
        Ok(())
    }

    fn line_done(&mut self, line: &[u8], out: &mut Vec<String>) -> NanoResult<()> {
        if line.is_empty() {
            if !self.data.is_empty() {
                out.push(std::mem::take(&mut self.data));
            }
            return Ok(());
        }
        let text = String::from_utf8_lossy(line);
        if let Some(rest) = text.strip_prefix("data:") {
            let rest = rest.strip_prefix(' ').unwrap_or(rest);
            if self.data.len() + rest.len() > MAX_SSE_EVENT {
                return Err(NanoError::backend("http", "SSE event exceeds 8 MiB"));
            }
            if !self.data.is_empty() {
                self.data.push('\n');
            }
            self.data.push_str(rest);
        } else if text.starts_with('{') && self.data.is_empty() {
            // Some servers answer errors with a bare JSON body even on streaming requests.
            out.push(text.into_owned());
        }
        // `event:`, `id:`, `retry:` and comments (`:`) are ignored.
        Ok(())
    }
}

/// Why a stream loop ended early.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StopCause {
    /// The caller's cancellation token fired.
    Cancelled,
    /// The sink receiver was dropped (client went away).
    SinkClosed,
}

/// Timing observations made by Nano while streaming.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct StreamClock {
    pub start: Option<Instant>,
    pub first_token: Option<Instant>,
    pub last_token: Option<Instant>,
    /// Previous token arrival, for the inter-token interval used by cancel escalation.
    pub prev_token: Option<Instant>,
    pub chunks: u32,
}

impl StreamClock {
    pub(crate) fn token(&mut self, now: Instant) {
        if self.first_token.is_none() {
            self.first_token = Some(now);
        }
        self.prev_token = self.last_token;
        self.last_token = Some(now);
        self.chunks += 1;
    }

    /// Last observed interval between two tokens.
    pub(crate) fn inter_token(&self) -> Option<Duration> {
        Some(self.last_token?.saturating_duration_since(self.prev_token?))
    }

    pub(crate) fn ttft_ms(&self) -> f64 {
        match (self.start, self.first_token) {
            (Some(s), Some(f)) => f.saturating_duration_since(s).as_secs_f64() * 1000.0,
            _ => 0.0,
        }
    }

    /// Decode speed measured by Nano: tokens after the first over the time they took.
    pub(crate) fn decode_tps(&self, completion_tokens: u32) -> f64 {
        match (self.first_token, self.last_token) {
            (Some(f), Some(l)) if completion_tokens >= 2 => {
                let secs = l.saturating_duration_since(f).as_secs_f64();
                if secs > 0.0 { f64::from(completion_tokens - 1) / secs } else { 0.0 }
            }
            _ => 0.0,
        }
    }
}

/// Send `delta` to the sink while watching the cancel token. Backpressure: a slow
/// consumer slows generation down; a dropped consumer stops it.
pub(crate) async fn send_delta(
    sink: &Option<TokenSink>,
    delta: String,
    cancel: &CancellationToken,
) -> Result<(), StopCause> {
    let Some(tx) = sink else { return Ok(()) };
    tokio::select! {
        biased;
        _ = cancel.cancelled() => Err(StopCause::Cancelled),
        r = tx.send(delta) => r.map_err(|_| StopCause::SinkClosed),
    }
}

/// What [`SseReader::next`] produced.
pub(crate) enum SseNext {
    /// One `data:` payload.
    Event(String),
    /// The server finished the stream (`[DONE]` or end of body).
    End,
    /// Generation must stop: the caller cancelled or the sink went away.
    Stopped(StopCause),
}

/// Pull-based SSE reader over a response body. Watches cancellation, the sink and the
/// deadline while waiting for bytes. Dropping it closes the connection, which is how a
/// server (llama-server) learns that the client went away.
pub(crate) struct SseReader<S> {
    backend: String,
    stream: std::pin::Pin<Box<S>>,
    dec: SseDecoder,
    pending: std::collections::VecDeque<String>,
    ended: bool,
}

impl<S, B> SseReader<S>
where
    S: futures_util::Stream<Item = Result<B, reqwest::Error>>,
    B: AsRef<[u8]>,
{
    pub(crate) fn new(backend: &str, stream: S) -> Self {
        SseReader {
            backend: backend.to_string(),
            stream: Box::pin(stream),
            dec: SseDecoder::default(),
            pending: Default::default(),
            ended: false,
        }
    }

    pub(crate) async fn next(
        &mut self,
        cancel: &CancellationToken,
        sink: &Option<TokenSink>,
        deadline: Instant,
        timeout_ms: u64,
    ) -> NanoResult<SseNext> {
        loop {
            if let Some(ev) = self.pending.pop_front() {
                if ev.trim() == "[DONE]" {
                    self.ended = true;
                    self.pending.clear();
                    return Ok(SseNext::End);
                }
                return Ok(SseNext::Event(ev));
            }
            if self.ended {
                return Ok(SseNext::End);
            }
            let sink_closed = async {
                match sink {
                    Some(tx) => tx.closed().await,
                    None => std::future::pending().await,
                }
            };
            let next = tokio::select! {
                biased;
                _ = cancel.cancelled() => return Ok(SseNext::Stopped(StopCause::Cancelled)),
                _ = sink_closed => return Ok(SseNext::Stopped(StopCause::SinkClosed)),
                _ = tokio::time::sleep_until(deadline.into()) => return Err(NanoError::Timeout(timeout_ms)),
                n = self.stream.next() => n,
            };
            let mut out = Vec::new();
            match next {
                Some(Ok(bytes)) => self.dec.push(bytes.as_ref(), &mut out)?,
                Some(Err(e)) => return Err(NanoError::backend(&self.backend, format!("stream interrupted: {e}"))),
                None => {
                    self.dec.finish(&mut out)?;
                    self.ended = true;
                }
            }
            self.pending.extend(out);
        }
    }
}

/// Map a non-success HTTP response to a backend error with a short body excerpt.
pub(crate) async fn error_for_status(backend: &str, resp: reqwest::Response) -> NanoResult<reqwest::Response> {
    let status = resp.status();
    if status.is_success() {
        return Ok(resp);
    }
    let body = resp.text().await.unwrap_or_default();
    let excerpt: String = body.chars().take(300).collect();
    Err(match status.as_u16() {
        401 | 403 => NanoError::PermissionDenied(format!("{backend}: HTTP {status}")),
        404 | 501 => NanoError::Unsupported(format!("{backend}: HTTP {status}: {excerpt}")),
        400 | 422 => NanoError::InvalidInput(format!("{backend}: HTTP {status}: {excerpt}")),
        429 => NanoError::RateLimited { retry_after_ms: 1000 },
        503 => NanoError::NotReady(format!("{backend}: HTTP {status}: {excerpt}")),
        _ => NanoError::backend(backend, format!("HTTP {status}: {excerpt}")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_decoder_handles_split_lines_crlf_and_multiline() {
        let mut d = SseDecoder::default();
        let mut out = Vec::new();
        d.push(b"data: {\"a\":", &mut out).unwrap();
        assert!(out.is_empty());
        d.push(b"1}\r\n\r\ndata: x\ndata: y\n\n: comment\nevent: e\ndata: [DONE]\n\n", &mut out).unwrap();
        assert_eq!(out, vec!["{\"a\":1}".to_string(), "x\ny".to_string(), "[DONE]".to_string()]);
        let mut out = Vec::new();
        d.push(b"data: tail", &mut out).unwrap();
        d.finish(&mut out).unwrap();
        assert_eq!(out, vec!["tail".to_string()]);
    }

    #[test]
    fn sse_decoder_bounds_lines() {
        let mut d = SseDecoder::default();
        let mut out = Vec::new();
        let big = vec![b'a'; MAX_SSE_LINE + 1];
        assert!(d.push(&big, &mut out).is_err());
    }

    #[test]
    fn clock_measures_decode() {
        let mut c = StreamClock::default();
        let t0 = Instant::now();
        c.start = Some(t0);
        c.token(t0 + Duration::from_millis(100));
        c.token(t0 + Duration::from_millis(200));
        c.token(t0 + Duration::from_millis(300));
        assert!((c.ttft_ms() - 100.0).abs() < 1e-6);
        assert!((c.decode_tps(3) - 10.0).abs() < 1e-6);
        assert_eq!(c.inter_token(), Some(Duration::from_millis(100)));
        assert_eq!(c.decode_tps(1), 0.0);
    }
}
