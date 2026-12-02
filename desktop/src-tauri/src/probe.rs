//! A minimal HTTP/1.1 `GET /health` over a loopback TCP socket.
//!
//! The shell only needs to know whether a daemon answers at an address before handing
//! that address to the UI, so it does not pull an HTTP client crate: one request, one
//! small JSON response, `Connection: close`. Non-loopback addresses are refused — a
//! tampered `daemon.json` cannot point the Desktop at another machine.

use serde::Deserialize;
use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, TcpStream, ToSocketAddrs};
use std::time::Duration;

/// `GET /health` body (`nano-api::routes::health::Health`).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Health {
    pub status: String,
    pub version: String,
    pub uptime_secs: u64,
}

/// `http://host:port[/]` → (host, port). Only plain HTTP (the daemon binds loopback).
pub fn parse_base_url(url: &str) -> Option<(String, u16)> {
    let rest = url.strip_prefix("http://")?;
    let authority = rest.split('/').next()?;
    let (host, port) = if let Some(v6) = authority.strip_prefix('[') {
        let (h, tail) = v6.split_once(']')?;
        (h.to_string(), tail.strip_prefix(':')?.parse().ok()?)
    } else {
        let (h, p) = authority.rsplit_once(':')?;
        (h.to_string(), p.parse().ok()?)
    };
    if host.is_empty() { None } else { Some((host, port)) }
}

/// Resolve to loopback socket addresses only.
pub fn loopback_addrs(host: &str, port: u16) -> Vec<SocketAddr> {
    if host.eq_ignore_ascii_case("localhost") {
        return vec![SocketAddr::from(([127, 0, 0, 1], port)), SocketAddr::from((std::net::Ipv6Addr::LOCALHOST, port))];
    }
    match host.parse::<IpAddr>() {
        Ok(ip) if ip.is_loopback() => vec![SocketAddr::new(ip, port)],
        Ok(_) => Vec::new(),
        Err(_) => {
            (host, port).to_socket_addrs().map(|it| it.filter(|a| a.ip().is_loopback()).collect()).unwrap_or_default()
        }
    }
}

pub fn is_loopback_url(url: &str) -> bool {
    parse_base_url(url).is_some_and(|(h, p)| !loopback_addrs(&h, p).is_empty())
}

/// Decode a `Transfer-Encoding: chunked` body.
fn dechunk(mut body: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let line_end = body.windows(2).position(|w| w == b"\r\n")?;
        let size_str = std::str::from_utf8(&body[..line_end]).ok()?;
        let size = usize::from_str_radix(size_str.split(';').next()?.trim(), 16).ok()?;
        body = &body[line_end + 2..];
        if size == 0 {
            return Some(out);
        }
        if body.len() < size + 2 {
            return None;
        }
        out.extend_from_slice(&body[..size]);
        body = &body[size + 2..];
    }
}

/// Split a raw HTTP response into (status, body).
pub fn parse_response(raw: &[u8]) -> Option<(u16, Vec<u8>)> {
    let head_end = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = std::str::from_utf8(&raw[..head_end]).ok()?;
    let mut lines = head.split("\r\n");
    let status: u16 = lines.next()?.split_whitespace().nth(1)?.parse().ok()?;
    let chunked = lines.any(|l| {
        let l = l.to_ascii_lowercase();
        l.starts_with("transfer-encoding:") && l.contains("chunked")
    });
    let body = &raw[head_end + 4..];
    let body = if chunked { dechunk(body)? } else { body.to_vec() };
    Some((status, body))
}

/// `GET <base>/health` with a short timeout. `None`: no loopback daemon answers there.
pub fn health(base_url: &str, timeout: Duration) -> Option<Health> {
    let (host, port) = parse_base_url(base_url)?;
    let addr = loopback_addrs(&host, port).into_iter().find_map(|a| TcpStream::connect_timeout(&a, timeout).ok())?;
    let mut s = addr;
    s.set_read_timeout(Some(timeout)).ok()?;
    s.set_write_timeout(Some(timeout)).ok()?;
    let host_header = if host.contains(':') { format!("[{host}]:{port}") } else { format!("{host}:{port}") };
    let req = format!(
        "GET /health HTTP/1.1\r\nHost: {host_header}\r\nAccept: application/json\r\nUser-Agent: jafari-nano-desktop\r\nConnection: close\r\n\r\n"
    );
    s.write_all(req.as_bytes()).ok()?;
    let mut raw = Vec::with_capacity(512);
    // The body is ~80 bytes; refuse anything absurd.
    s.take(64 * 1024).read_to_end(&mut raw).ok()?;
    let (status, body) = parse_response(&raw)?;
    if status != 200 {
        return None;
    }
    serde_json::from_slice::<Health>(&body).ok().filter(|h| h.status == "ok")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn parses_base_urls() {
        assert_eq!(parse_base_url("http://127.0.0.1:8690"), Some(("127.0.0.1".into(), 8690)));
        assert_eq!(parse_base_url("http://localhost:1/"), Some(("localhost".into(), 1)));
        assert_eq!(parse_base_url("http://[::1]:8690"), Some(("::1".into(), 8690)));
        assert_eq!(parse_base_url("https://127.0.0.1:8690"), None);
        assert_eq!(parse_base_url("http://127.0.0.1"), None);
    }

    #[test]
    fn only_loopback_is_accepted() {
        assert!(is_loopback_url("http://127.0.0.1:8690"));
        assert!(is_loopback_url("http://127.3.2.1:8690"));
        assert!(is_loopback_url("http://[::1]:8690"));
        assert!(is_loopback_url("http://localhost:8690"));
        assert!(!is_loopback_url("http://10.0.0.5:8690"));
        assert!(!is_loopback_url("http://192.168.1.2:8690"));
    }

    #[test]
    fn parses_plain_and_chunked_responses() {
        let plain = b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\n{}";
        assert_eq!(parse_response(plain), Some((200, b"{}".to_vec())));
        let chunked = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n";
        assert_eq!(parse_response(chunked), Some((200, b"{}".to_vec())));
        assert_eq!(parse_response(b"garbage"), None);
    }

    fn serve_once(response: &'static str) -> u16 {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        thread::spawn(move || {
            if let Ok((mut s, _)) = l.accept() {
                let mut buf = [0u8; 1024];
                let _ = s.read(&mut buf);
                let _ = s.write_all(response.as_bytes());
            }
        });
        port
    }

    #[test]
    fn health_against_a_local_server() {
        let body = r#"{"status":"ok","version":"0.1.0","uptime_secs":7}"#;
        let resp: &'static str = Box::leak(
            format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{body}",
                body.len()
            )
            .into_boxed_str(),
        );
        let port = serve_once(resp);
        let h = health(&format!("http://127.0.0.1:{port}"), Duration::from_secs(2)).unwrap();
        assert_eq!(h, Health { status: "ok".into(), version: "0.1.0".into(), uptime_secs: 7 });
    }

    #[test]
    fn health_is_none_for_errors_and_closed_ports() {
        let port = serve_once("HTTP/1.1 503 Service Unavailable\r\ncontent-length: 0\r\n\r\n");
        assert!(health(&format!("http://127.0.0.1:{port}"), Duration::from_secs(2)).is_none());
        let closed = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        assert!(health(&format!("http://127.0.0.1:{closed}"), Duration::from_millis(300)).is_none());
        assert!(health("http://10.255.255.1:8690", Duration::from_millis(100)).is_none(), "non-loopback refused");
    }
}
