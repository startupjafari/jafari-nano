//! Structured errors on the wire.
//!
//! Every error response is `{"error": {"code", "message", "retryable", "type", "request_id"}}`:
//! - `code` is the stable `NanoError::code` (TD-026); clients branch on it;
//! - `type` mirrors the OpenAI error `type` so OpenAI SDKs show a sensible class;
//! - `message` is for humans and may change.
//!
//! The HTTP status is a function of the code ([`status_for`]) with three contextual
//! exceptions: a missing/invalid API key is `401` (code `permission_denied`), an oversized
//! body is `413` (code `invalid_input`) and an unknown route is `404` (code `not_found`).

use axum::extract::rejection::{BytesRejection, JsonRejection, QueryRejection};
use axum::extract::{FromRequest, FromRequestParts, Request};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use nano_core::NanoError;
use serde::Serialize;
use serde::de::DeserializeOwned;

/// HTTP status for a stable error code.
pub fn status_for(code: &str) -> StatusCode {
    match code {
        "invalid_input" => StatusCode::BAD_REQUEST,
        "not_applicable" | "integrity_failed" => StatusCode::UNPROCESSABLE_ENTITY,
        "not_found" => StatusCode::NOT_FOUND,
        "resource_exhausted" | "not_ready" => StatusCode::SERVICE_UNAVAILABLE,
        "unsupported" => StatusCode::NOT_IMPLEMENTED,
        "backend_error" => StatusCode::BAD_GATEWAY,
        "timeout" => StatusCode::GATEWAY_TIMEOUT,
        // nginx's "client closed request": the request was cancelled (disconnect, cancel
        // endpoint or shutdown) before it produced a result.
        "cancelled" => StatusCode::from_u16(499).unwrap_or(StatusCode::BAD_REQUEST),
        "permission_denied" => StatusCode::FORBIDDEN,
        "rate_limited" => StatusCode::TOO_MANY_REQUESTS,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

/// OpenAI-style error class for a code.
fn openai_type(code: &str, status: StatusCode) -> &'static str {
    match (code, status.as_u16()) {
        (_, 401) => "authentication_error",
        ("permission_denied", _) => "permission_error",
        ("rate_limited", _) => "rate_limit_error",
        ("invalid_input" | "not_applicable" | "integrity_failed", _) => "invalid_request_error",
        ("not_found", _) => "not_found_error",
        ("unsupported", _) => "unsupported_error",
        ("timeout", _) => "timeout_error",
        ("cancelled", _) => "cancelled_error",
        ("resource_exhausted" | "not_ready", _) => "overloaded_error",
        _ => "server_error",
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct WireError {
    pub code: String,
    pub message: String,
    pub retryable: bool,
    #[serde(rename = "type")]
    pub kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    /// Localizable form of `message` (stable `code` + `params`, TD-052) for errors that
    /// have one (image input: `vision.*`). Clients translate it; others show `message`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<nano_core::ReasonDetail>,
}

#[derive(Debug, Clone, Serialize)]
pub struct WireErrorEnvelope {
    pub error: WireError,
}

/// An API error: a `NanoError` plus an optional status override and `Retry-After`.
#[derive(Debug)]
pub struct ApiError {
    pub error: NanoError,
    pub status: Option<StatusCode>,
    pub retry_after_secs: Option<u64>,
    pub reason: Option<Box<nano_core::ReasonDetail>>,
}

impl ApiError {
    pub fn new(error: NanoError) -> Self {
        let retry_after_secs = match &error {
            NanoError::RateLimited { retry_after_ms } => Some(retry_after_ms.div_ceil(1000).max(1)),
            _ => None,
        };
        ApiError { error, status: None, retry_after_secs, reason: None }
    }

    pub fn with_status(mut self, status: StatusCode) -> Self {
        self.status = Some(status);
        self
    }

    /// Attach the localizable reason of this error (its `message` should equal the error text).
    pub fn with_reason(mut self, reason: nano_core::ReasonDetail) -> Self {
        self.reason = Some(Box::new(reason));
        self
    }

    pub fn with_retry_after(mut self, secs: u64) -> Self {
        self.retry_after_secs = Some(secs.max(1));
        self
    }

    /// Missing or invalid credentials: 401 with `WWW-Authenticate`.
    pub fn unauthorized(message: impl Into<String>) -> Self {
        ApiError::new(NanoError::PermissionDenied(message.into())).with_status(StatusCode::UNAUTHORIZED)
    }

    pub fn invalid(message: impl Into<String>) -> Self {
        ApiError::new(NanoError::InvalidInput(message.into()))
    }

    pub fn too_large(message: impl Into<String>) -> Self {
        ApiError::new(NanoError::InvalidInput(message.into())).with_status(StatusCode::PAYLOAD_TOO_LARGE)
    }

    pub fn status(&self) -> StatusCode {
        self.status.unwrap_or_else(|| status_for(self.error.code()))
    }

    pub fn wire(&self, request_id: Option<String>) -> WireErrorEnvelope {
        let status = self.status();
        let code = self.error.code();
        WireErrorEnvelope {
            error: WireError {
                code: code.to_string(),
                message: self.error.to_string(),
                retryable: self.error.is_retryable(),
                kind: openai_type(code, status),
                request_id,
                reason: self.reason.as_deref().cloned(),
            },
        }
    }
}

impl From<NanoError> for ApiError {
    fn from(e: NanoError) -> Self {
        ApiError::new(e)
    }
}

/// Request id of the current request, inserted by the request-id middleware and copied
/// into error bodies by [`fill_request_id`].
#[derive(Debug, Clone)]
pub struct RequestIdExt(pub String);

/// Marker on error responses so the request-id middleware can patch the body.
#[derive(Debug, Clone)]
pub(crate) struct ErrorMarker(pub WireErrorEnvelope);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = self.status();
        let body = self.wire(None);
        let mut resp = (status, axum::Json(body.clone())).into_response();
        if status == StatusCode::UNAUTHORIZED {
            resp.headers_mut().insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
        }
        if let Some(secs) = self.retry_after_secs
            && let Ok(v) = HeaderValue::from_str(&secs.to_string())
        {
            resp.headers_mut().insert(header::RETRY_AFTER, v);
        }
        resp.extensions_mut().insert(ErrorMarker(body));
        resp
    }
}

/// Re-render an error response with the request id inside the body (the handler that
/// built it did not know the id).
pub(crate) fn fill_request_id(resp: Response, request_id: &str) -> Response {
    let Some(marker) = resp.extensions().get::<ErrorMarker>().cloned() else { return resp };
    let mut env = marker.0;
    env.error.request_id = Some(request_id.to_string());
    let (mut parts, _) = resp.into_parts();
    let bytes = serde_json::to_vec(&env).unwrap_or_default();
    parts.headers.remove(header::CONTENT_LENGTH);
    Response::from_parts(parts, axum::body::Body::from(bytes))
}

pub type ApiResult<T> = Result<T, ApiError>;

/// `Json<T>` with structured rejections (bad JSON → 400 `invalid_input`, too large → 413).
#[derive(Debug, Clone, Copy, Default)]
pub struct ApiJson<T>(pub T);

impl<T, S> FromRequest<S> for ApiJson<T>
where
    T: DeserializeOwned,
    S: Send + Sync,
{
    type Rejection = ApiError;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        match axum::Json::<T>::from_request(req, state).await {
            Ok(axum::Json(v)) => Ok(ApiJson(v)),
            Err(e) => Err(json_rejection(e)),
        }
    }
}

fn json_rejection(e: JsonRejection) -> ApiError {
    if e.status() == StatusCode::PAYLOAD_TOO_LARGE {
        return ApiError::too_large(format!("request body is too large: {}", e.body_text()));
    }
    match e {
        JsonRejection::MissingJsonContentType(_) => ApiError::invalid("expected `Content-Type: application/json`")
            .with_status(StatusCode::UNSUPPORTED_MEDIA_TYPE),
        other => ApiError::invalid(other.body_text()),
    }
}

/// Raw body bytes with structured rejections.
#[derive(Debug, Clone)]
pub struct ApiBytes(pub axum::body::Bytes);

impl<S: Send + Sync> FromRequest<S> for ApiBytes {
    type Rejection = ApiError;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        axum::body::Bytes::from_request(req, state).await.map(ApiBytes).map_err(bytes_rejection)
    }
}

fn bytes_rejection(e: BytesRejection) -> ApiError {
    if e.status() == StatusCode::PAYLOAD_TOO_LARGE {
        ApiError::too_large(format!("request body is too large: {}", e.body_text()))
    } else {
        ApiError::invalid(e.body_text())
    }
}

/// `Query<T>` with structured rejections.
#[derive(Debug, Clone, Copy, Default)]
pub struct ApiQuery<T>(pub T);

impl<T, S> FromRequestParts<S> for ApiQuery<T>
where
    T: DeserializeOwned,
    S: Send + Sync,
{
    type Rejection = ApiError;

    async fn from_request_parts(parts: &mut axum::http::request::Parts, state: &S) -> Result<Self, Self::Rejection> {
        axum::extract::Query::<T>::from_request_parts(parts, state)
            .await
            .map(|axum::extract::Query(v)| ApiQuery(v))
            .map_err(|e: QueryRejection| ApiError::invalid(format!("invalid query string: {}", e.body_text())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_code_has_a_status() {
        let all = [
            ("config_invalid", 500),
            ("invalid_input", 400),
            ("not_applicable", 422),
            ("not_found", 404),
            ("resource_exhausted", 503),
            ("unsupported", 501),
            ("backend_error", 502),
            ("timeout", 504),
            ("cancelled", 499),
            ("integrity_failed", 422),
            ("permission_denied", 403),
            ("rate_limited", 429),
            ("not_ready", 503),
            ("io_error", 500),
            ("internal", 500),
        ];
        for (code, status) in all {
            assert_eq!(status_for(code).as_u16(), status, "{code}");
        }
    }

    #[test]
    fn rate_limited_sets_retry_after() {
        let e = ApiError::new(NanoError::RateLimited { retry_after_ms: 1500 });
        assert_eq!(e.retry_after_secs, Some(2));
        let r = e.into_response();
        assert_eq!(r.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(r.headers()[header::RETRY_AFTER], "2");
    }

    #[test]
    fn unauthorized_is_401_with_permission_denied_code() {
        let e = ApiError::unauthorized("missing API key");
        let w = e.wire(Some("r1".into()));
        assert_eq!(w.error.code, "permission_denied");
        assert_eq!(w.error.kind, "authentication_error");
        let r = e.into_response();
        assert_eq!(r.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(r.headers()[header::WWW_AUTHENTICATE], "Bearer");
    }
}
