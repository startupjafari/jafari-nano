"""Unit tests against a local fake server. Run: python3 -m unittest discover -s sdk/python/tests"""

import json
import os
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from jafari_nano import NanoClient, NanoError, SSEParser  # noqa: E402


def chunk(content, finish=None, **extra):
    delta = {} if content is None else {"content": content}
    return json.dumps({"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "m",
                       "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra})


class Fake(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    seen = []
    disconnected = threading.Event()

    def log_message(self, *a):
        pass

    def _send(self, status, body, ctype="application/json", headers=None):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(status)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(data)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("content-length") or 0)
        return self.rfile.read(n) if n else b""

    def do_GET(self):
        Fake.seen.append(("GET", self.path, self.headers.get("authorization"), b""))
        if self.path == "/health":
            self._send(200, '{"status":"ok","version":"0.1.0","uptime_secs":1}')
        elif self.path.startswith("/api/v1/models/a%2Fb"):
            self._send(404, '{"error":{"code":"not_found","message":"model `a/b` not found","retryable":false,'
                            '"type":"not_found_error","request_id":"r1"}}')
        elif self.path == "/api/v1/jobs":
            self._send(429, '{"error":{"code":"rate_limited","message":"slow","retryable":true,"type":"rate_limit_error"}}',
                       headers={"retry-after": "7"})
        elif self.path == "/ready":
            self._send(503, '{"ready":false,"status":"shutting_down","capabilities":{},"notes":[]}')
        elif self.path.startswith("/api/v1/jobs/j1"):
            Fake.polls = getattr(Fake, "polls", 0) + 1
            state = "running" if Fake.polls < 3 else "succeeded"
            self._send(200, json.dumps({"id": "j1", "kind": "model_load", "state": state, "created_at": 0,
                                        "cancel_requested": False, "error": None}))
        else:
            self._send(500, "boom", "text/plain")

    def do_POST(self):
        body = self._body()
        Fake.seen.append(("POST", self.path, self.headers.get(REQUEST_ID := "x-request-id"), body))
        if self.path == "/v1/chat/completions":
            req = json.loads(body)
            if not req.get("stream"):
                self._send(200, json.dumps({"id": "c", "object": "chat.completion", "created": 1, "model": "m",
                                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                                                         "finish_reason": "stop"}]}))
                return
            mode = req["messages"][0]["content"]
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("connection", "close")
            self.end_headers()
            try:
                if mode == "endless":
                    while True:
                        self.wfile.write(f"data: {chunk('tick ')}\n\n".encode())
                        self.wfile.flush()
                        time.sleep(0.01)
                events = [chunk(""), chunk("Hel"), chunk("lo")]
                if mode == "fail":
                    events.append('{"error":{"code":"cancelled","message":"cancelled","retryable":false,"type":"cancelled"}}')
                else:
                    events.append(chunk(None, "stop", nano={"provenance": {"route": "neural"}}))
                for e in events:
                    self.wfile.write(f"data: {e}\n\n: keep-alive\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                Fake.disconnected.set()
            self.close_connection = True
        elif self.path.startswith("/api/v1/knowledge/documents"):
            self._send(202, json.dumps({"id": "j", "kind": "knowledge_ingest", "state": "queued", "created_at": 0,
                                        "cancel_requested": False, "error": None,
                                        "echo": {"path": self.path, "type": self.headers.get("content-type"),
                                                 "body": body.decode()}}))
        elif self.path == "/api/v1/requests/my-id/cancel":
            self._send(200, '{"id":"my-id","cancelled":true}')
        else:
            self._send(404, '{"error":{"code":"not_found","message":"route","retryable":false,"type":"x"}}')


class ClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        cls.server.daemon_threads = True
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_sse_parser(self):
        p = SSEParser()
        self.assertEqual(p.push('data: {"a"'), [])
        self.assertEqual(p.push(":1}\n"), [])
        self.assertEqual(p.push("\n: keep-alive\n\ndata: [DONE]\r\n\r\n"), ['{"a":1}', "[DONE]"])
        self.assertEqual(SSEParser().push("data: a\ndata: b\n\n"), ["a\nb"])

    def test_auth_and_typed_errors(self):
        c = NanoClient(self.base, api_key="jnk_x_y")
        self.assertEqual(c.health()["status"], "ok")
        self.assertEqual(Fake.seen[-1][2], "Bearer jnk_x_y")
        with self.assertRaises(NanoError) as e:
            c.model("a/b")
        self.assertEqual((e.exception.code, e.exception.status, e.exception.request_id), ("not_found", 404, "r1"))
        with self.assertRaises(NanoError) as e:
            c.jobs()
        self.assertEqual((e.exception.code, e.exception.retryable, e.exception.retry_after_secs), ("rate_limited", True, 7.0))
        with self.assertRaises(NanoError) as e:
            c.system()
        self.assertEqual(e.exception.code, "http_500")
        self.assertFalse(c.ready()["ready"], "503 readiness still returns the body")

    def test_connect_and_config_errors(self):
        with self.assertRaises(NanoError) as e:
            NanoClient("http://127.0.0.1:1", timeout=2).health()
        self.assertEqual(e.exception.code, "connect")
        with self.assertRaises(NanoError):
            NanoClient("127.0.0.1:8690")

    def test_chat_and_stream(self):
        c = NanoClient(self.base)
        self.assertEqual(c.chat({"messages": [{"role": "user", "content": "x"}]}, request_id="rid-1")["choices"][0]["message"]["content"], "ok")
        self.assertEqual(Fake.seen[-1][2], "rid-1")
        self.assertEqual(json.loads(Fake.seen[-1][3])["model"], "auto")
        self.assertEqual(c.chat_text({"model": "m", "messages": [{"role": "user", "content": "ok"}]}), "Hello")

    def test_error_event_mid_stream(self):
        c = NanoClient(self.base)
        got = []
        with self.assertRaises(NanoError) as e:
            for ch in c.chat_stream({"messages": [{"role": "user", "content": "fail"}]}):
                got.append(ch)
        self.assertEqual(e.exception.code, "cancelled")
        self.assertEqual(len(got), 3)

    def test_closing_the_stream_disconnects(self):
        Fake.disconnected.clear()
        c = NanoClient(self.base)
        s = c.chat_stream({"messages": [{"role": "user", "content": "endless"}]})
        for i, _ in enumerate(s):
            if i == 2:
                break
        s.close()
        self.assertTrue(Fake.disconnected.wait(5), "server saw the disconnect")

    def test_jobs_cancel_and_upload(self):
        c = NanoClient(self.base)
        Fake.polls = 0
        self.assertEqual(c.wait_job("j1", poll=0.01)["state"], "succeeded")
        self.assertEqual(c.cancel_request("my-id"), {"id": "my-id", "cancelled": True})
        job = c.upload_document(b"hello", source="a.txt", collection="docs")
        self.assertEqual(job["echo"]["type"], "application/octet-stream")
        self.assertEqual(job["echo"]["path"], "/api/v1/knowledge/documents?source=a.txt&collection=docs")
        self.assertEqual(job["echo"]["body"], "hello")


class Recorder(BaseHTTPRequestHandler):
    """Answers `{}` to everything and records `METHOD path body`."""
    protocol_version = "HTTP/1.1"
    seen = []

    def log_message(self, *a):
        pass

    def _any(self):
        n = int(self.headers.get("content-length") or 0)
        body = self.rfile.read(n).decode() if n else ""
        Recorder.seen.append(f"{self.command} {self.path} {body}".strip())
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    do_GET = do_POST = do_DELETE = _any


class ManagementTests(unittest.TestCase):
    def test_management_endpoints(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Recorder)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            c = NanoClient(f"http://127.0.0.1:{server.server_address[1]}", api_key="jnk_k")
            c.stats(); c.router_stats(recent=5); c.memory_sessions(); c.delete_memory_session("s 1")
            c.delete_memory_fact(7); c.clear_memory(); c.delete_document("d1"); c.collections()
            c.delete_collection("notes"); c.create_key("desktop", admin=True); c.revoke_key("ab12cd34")
            c.logs(10); c.config(); c.optimize_recommendations(workload="short")
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual(Recorder.seen, [
            "GET /api/v1/stats", "GET /api/v1/router/stats?recent=5", "GET /api/v1/memory/sessions",
            "DELETE /api/v1/memory/sessions/s%201", "DELETE /api/v1/memory/facts/7", "POST /api/v1/memory/clear",
            "DELETE /api/v1/knowledge/documents/d1", "GET /api/v1/knowledge/collections",
            "DELETE /api/v1/knowledge/collections/notes",
            'POST /api/v1/keys {"name": "desktop", "tenant": null, "admin": true}',
            "DELETE /api/v1/keys/ab12cd34", "GET /api/v1/logs?tail=10", "GET /api/v1/config",
            "GET /api/v1/optimize/recommendations?workload=short",
        ])


if __name__ == "__main__":
    unittest.main()
