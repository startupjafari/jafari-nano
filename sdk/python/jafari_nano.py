"""Jafari Nano API client (TD-028): one file, Python standard library only (3.9+).

    from jafari_nano import NanoClient
    c = NanoClient("http://127.0.0.1:8690")            # api_key="jnk_..." when auth is on
    print(c.health())
    for chunk in c.chat_stream({"model": "auto", "messages": [{"role": "user", "content": "Привет"}]}):
        print(chunk["choices"][0]["delta"].get("content", ""), end="", flush=True)

Errors raise NanoError with the server's stable `code` (`not_found`, `rate_limited`, ...).
Closing a stream (break out of the loop / `close()` the generator) closes the connection,
which cancels the generation on the server.
"""

from __future__ import annotations

import http.client
import json
import time
import urllib.parse
from typing import Any, Dict, Iterator, List, Optional

__all__ = ["NanoClient", "NanoError", "SSEParser", "REQUEST_ID_HEADER", "DEFAULT_URL"]
__version__ = "0.1.0"

DEFAULT_URL = "http://127.0.0.1:8690"
REQUEST_ID_HEADER = "x-request-id"
FINAL_JOB_STATES = ("succeeded", "failed", "cancelled")


class NanoError(Exception):
    """API or transport error. `code` is stable; `status` is the HTTP status if any."""

    def __init__(self, code: str, message: str, status: Optional[int] = None, retryable: bool = False,
                 request_id: Optional[str] = None, retry_after_secs: Optional[float] = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        self.retryable = retryable
        self.request_id = request_id
        self.retry_after_secs = retry_after_secs

    def __repr__(self) -> str:
        return f"NanoError(code={self.code!r}, status={self.status!r}, message={self.message!r})"


class SSEParser:
    """Incremental SSE parser: feed text, get complete `data` payloads."""

    def __init__(self) -> None:
        self._buf = ""
        self._data: List[str] = []

    def push(self, text: str) -> List[str]:
        self._buf += text
        out = []
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line.endswith("\r"):
                line = line[:-1]
            if line == "":
                if self._data:
                    out.append("\n".join(self._data))
                    self._data = []
            elif line.startswith("data:"):
                v = line[5:]
                self._data.append(v[1:] if v.startswith(" ") else v)
        return out


def _error_from(status: int, body: bytes, headers) -> NanoError:
    retry_after = headers.get("retry-after") if headers is not None else None
    header_id = headers.get(REQUEST_ID_HEADER) if headers is not None else None
    try:
        e = json.loads(body.decode("utf-8"))["error"]
        return NanoError(e["code"], e.get("message", e["code"]), status, bool(e.get("retryable")),
                         e.get("request_id") or header_id, float(retry_after) if retry_after else None)
    except (ValueError, KeyError, TypeError, UnicodeDecodeError):
        return NanoError(f"http_{status}", f"HTTP {status}: {body[:200]!r}", status, status >= 500, header_id,
                         float(retry_after) if retry_after else None)


def _seg(s: str) -> str:
    return urllib.parse.quote(s, safe="")


class NanoClient:
    def __init__(self, base_url: str = DEFAULT_URL, api_key: Optional[str] = None, timeout: Optional[float] = 300.0):
        u = urllib.parse.urlsplit(base_url)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise NanoError("config", f"invalid base URL: {base_url!r}")
        self.base_url = base_url.rstrip("/")
        self._scheme = u.scheme
        self._host = u.hostname
        self._port = u.port or (443 if u.scheme == "https" else 80)
        self._prefix = u.path.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    # ------------------------------------------------------------- transport
    def _conn(self, timeout: Optional[float]) -> http.client.HTTPConnection:
        cls = http.client.HTTPSConnection if self._scheme == "https" else http.client.HTTPConnection
        return cls(self._host, self._port, timeout=timeout)

    def _request(self, method: str, path: str, body: Any = None, query: Optional[Dict[str, Any]] = None,
                 headers: Optional[Dict[str, str]] = None, stream: bool = False, raw: Optional[bytes] = None):
        url = self._prefix + path
        if query:
            q = {k: ("true" if v is True else "false" if v is False else v) for k, v in query.items() if v is not None}
            if q:
                url += "?" + urllib.parse.urlencode(q)
        h = {"accept": "application/json"}
        if self.api_key:
            h["authorization"] = f"Bearer {self.api_key}"
        data = None
        if raw is not None:
            data = raw
            h["content-type"] = "application/octet-stream"
        elif body is not None:
            data = json.dumps(body).encode("utf-8")
            h["content-type"] = "application/json"
        h.update(headers or {})
        conn = self._conn(None if stream else self.timeout)
        try:
            conn.request(method, url, body=data, headers=h)
            resp = conn.getresponse()
        except TimeoutError as e:
            conn.close()
            raise NanoError("timeout", f"request timed out: {e}", retryable=True) from e
        except OSError as e:
            conn.close()
            raise NanoError("connect", f"cannot reach {self.base_url}: {e}", retryable=True) from e
        if resp.status >= 400:
            body_bytes = resp.read()
            conn.close()
            raise _error_from(resp.status, body_bytes, resp.headers)
        return conn, resp

    def _json(self, method: str, path: str, **kw) -> Any:
        conn, resp = self._request(method, path, **kw)
        try:
            return json.loads(resp.read().decode("utf-8"))
        except ValueError as e:
            raise NanoError("decode", f"invalid JSON from server: {e}") from e
        finally:
            conn.close()

    def _stream(self, path: str, body: Dict[str, Any], request_id: Optional[str]) -> Iterator[Dict[str, Any]]:
        headers = {"accept": "text/event-stream"}
        if request_id:
            headers[REQUEST_ID_HEADER] = request_id
        conn, resp = self._request("POST", path, body=body, headers=headers, stream=True)
        parser = SSEParser()
        try:
            while True:
                chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(1)
                if not chunk:
                    raise NanoError("decode", "stream ended without [DONE]")
                for payload in parser.push(chunk.decode("utf-8", errors="replace")):
                    if payload == "[DONE]":
                        return
                    v = json.loads(payload)
                    if isinstance(v, dict) and "error" in v:
                        raise _error_from(200, payload.encode("utf-8"), None)
                    yield v
        finally:
            # Closing the socket is how the server learns to cancel the generation.
            conn.close()

    # ------------------------------------------------------------- service
    def health(self) -> Dict[str, Any]:
        return self._json("GET", "/health")

    def ready(self) -> Dict[str, Any]:
        """Readiness body for both 200 and 503 (`ready: false` while shutting down)."""
        c = self._conn(self.timeout)
        try:
            c.request("GET", self._prefix + "/ready", headers={"accept": "application/json"})
            resp = c.getresponse()
            body = resp.read()
            if resp.status not in (200, 503):
                raise _error_from(resp.status, body, resp.headers)
            return json.loads(body.decode("utf-8"))
        except OSError as e:
            raise NanoError("connect", f"cannot reach {self.base_url}: {e}", retryable=True) from e
        finally:
            c.close()

    def metrics(self) -> str:
        conn, resp = self._request("GET", "/metrics")
        try:
            return resp.read().decode("utf-8")
        finally:
            conn.close()

    # ------------------------------------------------------------- native
    def system(self): return self._json("GET", "/api/v1/system")
    def hardware(self): return self._json("GET", "/api/v1/hardware")
    def models(self): return self._json("GET", "/api/v1/models")
    def model(self, id: str): return self._json("GET", f"/api/v1/models/{_seg(id)}")
    def add_model(self, req: Dict[str, Any]): return self._json("POST", "/api/v1/models", body=req)
    def remove_model(self, id: str, delete_file: bool = False):
        return self._json("DELETE", f"/api/v1/models/{_seg(id)}", query={"delete_file": delete_file})
    def load_model(self, id: str): return self._json("POST", f"/api/v1/models/{_seg(id)}/load", body={})
    def unload_model(self, id: str): return self._json("POST", f"/api/v1/models/{_seg(id)}/unload", body={})
    def runtimes(self): return self._json("GET", "/api/v1/runtimes")
    def runtime_status(self): return self._json("GET", "/api/v1/runtimes/status")
    def router_stats(self, recent: Optional[int] = None):
        """`{router, recent}`: router statistics and the latest decisions."""
        return self._json("GET", "/api/v1/router/stats", query={"recent": recent})
    def stats(self): return self._json("GET", "/api/v1/stats")
    def benchmarks(self, limit: int = 50, full: bool = False):
        return self._json("GET", "/api/v1/benchmark", query={"limit": limit, "full": full})
    def run_benchmark(self, req: Optional[Dict[str, Any]] = None):
        return self._json("POST", "/api/v1/benchmark/run", body=req or {"suite": "micro"})
    def knowledge(self, collection: Optional[str] = None):
        return self._json("GET", "/api/v1/knowledge", query={"collection": collection})
    def search(self, q: str, k: int = 5, collection: Optional[str] = None, mode: Optional[str] = None):
        return self._json("GET", "/api/v1/knowledge/search", query={"q": q, "k": k, "collection": collection, "mode": mode})
    def add_document(self, req: Dict[str, Any]): return self._json("POST", "/api/v1/knowledge/documents", body=req)
    def upload_document(self, data: bytes, source: str, collection: Optional[str] = None, replace: Optional[bool] = None):
        return self._json("POST", "/api/v1/knowledge/documents", raw=data,
                          query={"source": source, "collection": collection, "replace": replace})
    def cache_stats(self): return self._json("GET", "/api/v1/cache/stats")
    def memory_stats(self): return self._json("GET", "/api/v1/memory/stats")
    def memory_sessions(self): return self._json("GET", "/api/v1/memory/sessions")
    def memory_session(self, id: str): return self._json("GET", f"/api/v1/memory/sessions/{_seg(id)}")
    def delete_memory_session(self, id: str): return self._json("DELETE", f"/api/v1/memory/sessions/{_seg(id)}")
    def memory_facts(self): return self._json("GET", "/api/v1/memory/facts")
    def delete_memory_fact(self, id: int): return self._json("DELETE", f"/api/v1/memory/facts/{int(id)}")
    def clear_memory(self): return self._json("POST", "/api/v1/memory/clear")
    def delete_document(self, id: str): return self._json("DELETE", f"/api/v1/knowledge/documents/{_seg(id)}")
    def collections(self): return self._json("GET", "/api/v1/knowledge/collections")
    def delete_collection(self, name: str): return self._json("DELETE", f"/api/v1/knowledge/collections/{_seg(name)}")

    # ---- admin (admin key)
    def keys(self): return self._json("GET", "/api/v1/keys")
    def create_key(self, name: str, tenant: Optional[str] = None, admin: bool = False):
        """The response's `key` is the secret, shown only once."""
        return self._json("POST", "/api/v1/keys", body={"name": name, "tenant": tenant, "admin": admin})
    def revoke_key(self, id: str): return self._json("DELETE", f"/api/v1/keys/{_seg(id)}")
    def logs(self, tail: int = 200): return self._json("GET", "/api/v1/logs", query={"tail": tail})
    def config(self): return self._json("GET", "/api/v1/config")
    def optimize_recommendations(self, model: Optional[str] = None, workload: Optional[str] = None):
        return self._json("GET", "/api/v1/optimize/recommendations", query={"model": model, "workload": workload})
    def jobs(self, state: Optional[str] = None, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        return self._json("GET", "/api/v1/jobs", query={"state": state, "limit": limit})["jobs"]
    def job(self, id: str): return self._json("GET", f"/api/v1/jobs/{_seg(id)}")
    def cancel_job(self, id: str): return self._json("POST", f"/api/v1/jobs/{_seg(id)}/cancel", body={})
    def cancel_request(self, request_id: str):
        return self._json("POST", f"/api/v1/requests/{_seg(request_id)}/cancel", body={})

    def wait_job(self, id: str, poll: float = 0.2, timeout: Optional[float] = None) -> Dict[str, Any]:
        start = time.monotonic()
        while True:
            j = self.job(id)
            if j["state"] in FINAL_JOB_STATES:
                return j
            if timeout is not None and time.monotonic() - start >= timeout:
                raise NanoError("timeout", f"job {id} still {j['state']}", retryable=True)
            time.sleep(poll)

    # ------------------------------------------------------------- OpenAI-compatible
    def openai_models(self): return self._json("GET", "/v1/models")

    def embeddings(self, input, model: str = "static", encoding_format: Optional[str] = None,
                   dimensions: Optional[int] = None):
        body = {"model": model, "input": input}
        if encoding_format:
            body["encoding_format"] = encoding_format
        if dimensions:
            body["dimensions"] = dimensions
        return self._json("POST", "/v1/embeddings", body=body)

    def chat(self, req: Dict[str, Any], request_id: Optional[str] = None) -> Dict[str, Any]:
        body = {"model": "auto", **req, "stream": False}
        return self._json("POST", "/v1/chat/completions", body=body,
                          headers={REQUEST_ID_HEADER: request_id} if request_id else None)

    def completions(self, req: Dict[str, Any], request_id: Optional[str] = None) -> Dict[str, Any]:
        body = {"model": "auto", **req, "stream": False}
        return self._json("POST", "/v1/completions", body=body,
                          headers={REQUEST_ID_HEADER: request_id} if request_id else None)

    def chat_stream(self, req: Dict[str, Any], request_id: Optional[str] = None) -> Iterator[Dict[str, Any]]:
        return self._stream("/v1/chat/completions", {"model": "auto", **req, "stream": True}, request_id)

    def completions_stream(self, req: Dict[str, Any], request_id: Optional[str] = None) -> Iterator[Dict[str, Any]]:
        return self._stream("/v1/completions", {"model": "auto", **req, "stream": True}, request_id)

    def chat_text(self, req: Dict[str, Any]) -> str:
        """Streamed chat collected into the final text."""
        text, last = "", None
        for c in self.chat_stream(req):
            ch = (c.get("choices") or [{}])[0]
            text += (ch.get("delta") or {}).get("content") or ""
            if ch.get("finish_reason"):
                last = c
        if last and (last.get("nano") or {}).get("final_output"):
            text = last["nano"]["final_output"]
        return text
