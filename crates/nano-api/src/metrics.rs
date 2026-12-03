//! Prometheus text exposition (format 0.0.4) without a metrics crate.
//!
//! HTTP series use the *route template* (`/api/v1/models/{id}`) as the label, never the raw
//! path, so cardinality is bounded by the route table. Gauges that live elsewhere (loaded
//! models, RSS, cache layers, jobs) are sampled at scrape time by the `/metrics` handler.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicI64, Ordering};

/// Upper bounds of the latency histogram, seconds.
pub const BUCKETS: [f64; 15] =
    [0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0];

#[derive(Debug, Clone, Default)]
struct Histogram {
    counts: [u64; BUCKETS.len()],
    count: u64,
    sum: f64,
}

impl Histogram {
    fn observe(&mut self, v: f64) {
        for (i, b) in BUCKETS.iter().enumerate() {
            if v <= *b {
                self.counts[i] += 1;
            }
        }
        self.count += 1;
        self.sum += v;
    }
}

#[derive(Debug, Default)]
struct Inner {
    requests: BTreeMap<(String, String, u16), u64>,
    latency: BTreeMap<String, Histogram>,
    rejected: BTreeMap<&'static str, u64>,
}

/// HTTP metrics collected by the middleware.
#[derive(Debug, Default)]
pub struct Metrics {
    inner: Mutex<Inner>,
    in_flight: AtomicI64,
}

impl Metrics {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn start(&self) {
        self.in_flight.fetch_add(1, Ordering::Relaxed);
    }

    pub fn finish(&self, route: &str, method: &str, status: u16, seconds: f64) {
        self.in_flight.fetch_sub(1, Ordering::Relaxed);
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        *g.requests.entry((route.to_string(), method.to_string(), status)).or_default() += 1;
        g.latency.entry(route.to_string()).or_default().observe(seconds);
    }

    /// A request refused by a guard: `auth`, `rate_limit`, `concurrency`, `body_too_large`, `timeout`.
    pub fn reject(&self, reason: &'static str) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        *g.rejected.entry(reason).or_default() += 1;
    }

    pub fn in_flight(&self) -> i64 {
        self.in_flight.load(Ordering::Relaxed)
    }

    /// Total requests seen for a route template (tests, `/api/v1/system`).
    pub fn requests_total(&self) -> u64 {
        self.inner.lock().map(|g| g.requests.values().sum()).unwrap_or(0)
    }

    pub fn render_http(&self, out: &mut Exposition) {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        out.header("nano_http_requests_total", "counter", "HTTP requests by route template, method and status.");
        for ((route, method, status), n) in &g.requests {
            out.sample(
                "nano_http_requests_total",
                &[("route", route), ("method", method), ("status", &status.to_string())],
                *n as f64,
            );
        }
        out.header(
            "nano_http_request_duration_seconds",
            "histogram",
            "Time from request to response headers (for SSE: until the stream starts).",
        );
        for (route, h) in &g.latency {
            for (i, b) in BUCKETS.iter().enumerate() {
                out.sample(
                    "nano_http_request_duration_seconds_bucket",
                    &[("route", route), ("le", &fmt_f64(*b))],
                    h.counts[i] as f64,
                );
            }
            out.sample(
                "nano_http_request_duration_seconds_bucket",
                &[("route", route), ("le", "+Inf")],
                h.count as f64,
            );
            out.sample("nano_http_request_duration_seconds_sum", &[("route", route)], h.sum);
            out.sample("nano_http_request_duration_seconds_count", &[("route", route)], h.count as f64);
        }
        out.header("nano_http_rejected_total", "counter", "Requests refused by a guard, by reason.");
        for (reason, n) in &g.rejected {
            out.sample("nano_http_rejected_total", &[("reason", reason)], *n as f64);
        }
        out.header("nano_http_in_flight", "gauge", "Requests currently being handled.");
        out.sample("nano_http_in_flight", &[], self.in_flight() as f64);
    }
}

/// Builder for the text format.
#[derive(Debug, Default)]
pub struct Exposition {
    buf: String,
}

impl Exposition {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn header(&mut self, name: &str, kind: &str, help: &str) {
        let _ = writeln!(self.buf, "# HELP {name} {help}");
        let _ = writeln!(self.buf, "# TYPE {name} {kind}");
    }

    pub fn sample(&mut self, name: &str, labels: &[(&str, &str)], value: f64) {
        self.buf.push_str(name);
        if !labels.is_empty() {
            self.buf.push('{');
            for (i, (k, v)) in labels.iter().enumerate() {
                if i > 0 {
                    self.buf.push(',');
                }
                let _ = write!(self.buf, "{k}=\"{}\"", escape(v));
            }
            self.buf.push('}');
        }
        let _ = writeln!(self.buf, " {}", fmt_f64(value));
    }

    /// A gauge with one unlabeled sample.
    pub fn gauge(&mut self, name: &str, help: &str, value: f64) {
        self.header(name, "gauge", help);
        self.sample(name, &[], value);
    }

    pub fn finish(self) -> String {
        self.buf
    }
}

fn escape(v: &str) -> String {
    v.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}

fn fmt_f64(v: f64) -> String {
    if v.is_finite() && v.fract() == 0.0 && v.abs() < 1e15 { format!("{}", v as i64) } else { format!("{v}") }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exposition_format() {
        let m = Metrics::new();
        m.start();
        m.finish("/v1/models", "GET", 200, 0.003);
        m.reject("rate_limit");
        let mut e = Exposition::new();
        m.render_http(&mut e);
        e.gauge("nano_models_loaded", "Loaded models.", 1.0);
        let text = e.finish();
        assert!(text.contains("nano_http_requests_total{route=\"/v1/models\",method=\"GET\",status=\"200\"} 1"));
        assert!(text.contains("nano_http_request_duration_seconds_bucket{route=\"/v1/models\",le=\"0.005\"} 1"));
        assert!(text.contains("nano_http_request_duration_seconds_bucket{route=\"/v1/models\",le=\"0.001\"} 0"));
        assert!(text.contains("nano_http_request_duration_seconds_bucket{route=\"/v1/models\",le=\"+Inf\"} 1"));
        assert!(text.contains("nano_http_rejected_total{reason=\"rate_limit\"} 1"));
        assert!(text.contains("# TYPE nano_models_loaded gauge\nnano_models_loaded 1\n"));
        assert_eq!(m.in_flight(), 0);
        // Every non-comment line is `name{labels} value` or `name value`.
        for line in text.lines().filter(|l| !l.starts_with('#')) {
            let value = line.rsplit(' ').next().unwrap();
            assert!(value == "+Inf" || value.parse::<f64>().is_ok(), "{line}");
        }
    }

    #[test]
    fn label_escaping() {
        assert_eq!(escape("a\"b\\c\nd"), "a\\\"b\\\\c\\nd");
    }
}
