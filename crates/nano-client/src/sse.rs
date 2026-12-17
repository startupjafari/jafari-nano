//! Minimal SSE parser (the subset the server emits: `data:` lines, blank-line framed,
//! `:` comments for keep-alive, `[DONE]` terminator).

use crate::{ClientError, ClientResult, ErrorEnvelope, EventStream};
use futures_util::StreamExt;
use serde::de::DeserializeOwned;

/// Incremental parser: feed bytes, get complete `data` payloads.
#[derive(Debug, Default)]
pub struct SseParser {
    buf: Vec<u8>,
    data: Vec<String>,
}

impl SseParser {
    /// Returns the data payloads of every event completed by `chunk`.
    pub fn push(&mut self, chunk: &[u8]) -> Vec<String> {
        self.buf.extend_from_slice(chunk);
        let mut out = Vec::new();
        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let mut line: Vec<u8> = self.buf.drain(..=pos).collect();
            line.pop();
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            let line = String::from_utf8_lossy(&line).into_owned();
            if line.is_empty() {
                if !self.data.is_empty() {
                    out.push(self.data.join("\n"));
                    self.data.clear();
                }
            } else if let Some(rest) = line.strip_prefix("data:") {
                self.data.push(rest.strip_prefix(' ').unwrap_or(rest).to_string());
            }
            // `event:`, `id:`, `retry:` and `:` comments are ignored.
        }
        out
    }
}

enum Item<T> {
    Value(T),
    Done,
}

fn decode<T: DeserializeOwned>(payload: &str) -> ClientResult<Item<T>> {
    if payload == "[DONE]" {
        return Ok(Item::Done);
    }
    let v: serde_json::Value = serde_json::from_str(payload).map_err(|e| ClientError::Decode(e.to_string()))?;
    if v.get("error").is_some() {
        let env: ErrorEnvelope = serde_json::from_value(v).map_err(|e| ClientError::Decode(e.to_string()))?;
        return Err(ClientError::Api {
            status: 200,
            code: env.error.code,
            message: env.error.message,
            retryable: env.error.retryable,
            request_id: env.error.request_id,
            retry_after_secs: None,
        });
    }
    serde_json::from_value(v).map(Item::Value).map_err(|e| ClientError::Decode(e.to_string()))
}

/// Turn a streaming response into typed events; ends at `[DONE]` or on the first error.
pub fn json_events<T: DeserializeOwned + Send + 'static>(resp: reqwest::Response) -> EventStream<T> {
    events(resp, true)
}

/// Typed events of a stream the server ends by closing it (job and download events): the
/// end of the body ends the stream without an error.
pub fn json_events_until_close<T: DeserializeOwned + Send + 'static>(resp: reqwest::Response) -> EventStream<T> {
    events(resp, false)
}

fn events<T: DeserializeOwned + Send + 'static>(resp: reqwest::Response, needs_done: bool) -> EventStream<T> {
    struct St {
        body: futures_util::stream::BoxStream<'static, reqwest::Result<Vec<u8>>>,
        parser: SseParser,
        queue: std::collections::VecDeque<String>,
        finished: bool,
        needs_done: bool,
    }
    let body = resp.bytes_stream().map(|r| r.map(|b| b.to_vec())).boxed();
    let st = St { body, parser: SseParser::default(), queue: Default::default(), finished: false, needs_done };
    let s = futures_util::stream::unfold(st, |mut st| async move {
        loop {
            if st.finished {
                return None;
            }
            if let Some(p) = st.queue.pop_front() {
                match decode::<T>(&p) {
                    Ok(Item::Value(v)) => return Some((Ok(v), st)),
                    Ok(Item::Done) => return None,
                    Err(e) => {
                        st.finished = true;
                        return Some((Err(e), st));
                    }
                }
            }
            match st.body.next().await {
                Some(Ok(bytes)) => st.queue.extend(st.parser.push(&bytes)),
                Some(Err(e)) => {
                    st.finished = true;
                    return Some((Err(ClientError::Transport(e.to_string())), st));
                }
                None if !st.needs_done => return None,
                None => {
                    st.finished = true;
                    return Some((Err(ClientError::Decode("stream ended without [DONE]".into())), st));
                }
            }
        }
    });
    Box::pin(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_split_events() {
        let mut p = SseParser::default();
        assert!(p.push(b"data: {\"a\"").is_empty());
        assert!(p.push(b":1}\n").is_empty());
        assert_eq!(
            p.push(b"\n: keep-alive\n\ndata: [DONE]\r\n\r\n"),
            vec!["{\"a\":1}".to_string(), "[DONE]".to_string()]
        );
    }

    #[test]
    fn multi_line_data() {
        let mut p = SseParser::default();
        assert_eq!(p.push(b"data: a\ndata: b\n\n"), vec!["a\nb".to_string()]);
    }

    #[test]
    fn error_event_is_typed() {
        let r = decode::<serde_json::Value>(r#"{"error":{"code":"timeout","message":"t","retryable":true}}"#);
        match r {
            Err(ClientError::Api { code, retryable, .. }) => {
                assert_eq!(code, "timeout");
                assert!(retryable);
            }
            _ => panic!("expected an API error"),
        }
    }
}
