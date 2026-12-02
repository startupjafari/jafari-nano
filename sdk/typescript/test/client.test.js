// Unit tests against a local fake server (node:http). Run: node --test test/
import { test } from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import { NanoClient, NanoError, SSEParser } from "../src/index.js";

function fake(handler) {
  return new Promise((resolve) => {
    const server = http.createServer(handler);
    server.listen(0, "127.0.0.1", () => {
      const { port } = server.address();
      resolve({ base: `http://127.0.0.1:${port}`, close: () => new Promise((r) => server.close(r)), server });
    });
  });
}

function readBody(req) {
  return new Promise((resolve) => {
    let b = "";
    req.on("data", (c) => (b += c));
    req.on("end", () => resolve(b));
  });
}

const chunk = (content, finish = null, extra = {}) =>
  JSON.stringify({ id: "chatcmpl-1", object: "chat.completion.chunk", created: 1, model: "m", choices: [{ index: 0, delta: content === null ? {} : { content }, finish_reason: finish }], ...extra });

test("SSE parser handles split events, comments and CRLF", () => {
  const p = new SSEParser();
  assert.deepEqual(p.push('data: {"a"'), []);
  assert.deepEqual(p.push(":1}\n"), []);
  assert.deepEqual(p.push("\n: keep-alive\n\ndata: [DONE]\r\n\r\n"), ['{"a":1}', "[DONE]"]);
  assert.deepEqual(new SSEParser().push("data: a\ndata: b\n\n"), ["a\nb"]);
});

test("auth header, JSON body and typed errors", async () => {
  const seen = [];
  const f = await fake(async (req, res) => {
    seen.push({ url: req.url, auth: req.headers.authorization, body: await readBody(req) });
    if (req.url === "/health") {
      res.writeHead(200, { "content-type": "application/json" }).end('{"status":"ok","version":"0.1.0","uptime_secs":3}');
    } else if (req.url.startsWith("/api/v1/models/a%2Fb")) {
      res.writeHead(404, { "content-type": "application/json", "x-request-id": "r1" })
        .end('{"error":{"code":"not_found","message":"model `a/b` not found","retryable":false,"type":"not_found_error","request_id":"r1"}}');
    } else if (req.url === "/api/v1/jobs") {
      res.writeHead(429, { "content-type": "application/json", "retry-after": "7" })
        .end('{"error":{"code":"rate_limited","message":"slow down","retryable":true,"type":"rate_limit_error"}}');
    } else {
      res.writeHead(500).end("boom");
    }
  });
  const c = new NanoClient(f.base, { apiKey: "jnk_x_y" });
  assert.equal((await c.health()).status, "ok");
  assert.equal(seen[0].auth, "Bearer jnk_x_y");
  await assert.rejects(c.model("a/b"), (e) => e instanceof NanoError && e.code === "not_found" && e.status === 404 && e.requestId === "r1");
  await assert.rejects(c.jobs(), (e) => e.code === "rate_limited" && e.retryable && e.retryAfterSecs === 7);
  await assert.rejects(c.system(), (e) => e.code === "http_500" && e.retryable);
  await f.close();
});

test("connect errors are typed", async () => {
  const c = new NanoClient("http://127.0.0.1:1");
  await assert.rejects(c.health(), (e) => e.code === "connect" && e.retryable);
  assert.throws(() => new NanoClient("127.0.0.1:8690"), (e) => e.code === "config");
});

test("chat stream yields chunks until [DONE] and sends stream:true", async () => {
  let body;
  const f = await fake(async (req, res) => {
    body = JSON.parse(await readBody(req));
    res.writeHead(200, { "content-type": "text/event-stream" });
    res.write(`data: ${chunk("")}\n\n`);
    res.write(`data: ${chunk("Hel")}\n\n: keep-alive\n\n`);
    res.write(`data: ${chunk("lo")}\n\n`);
    res.write(`data: ${chunk(null, "stop", { nano: { provenance: { route: "neural" } } })}\n\n`);
    res.end("data: [DONE]\n\n");
  });
  const c = new NanoClient(f.base);
  const { text, last } = await c.chatText({ model: "m", messages: [{ role: "user", content: "hi" }] });
  assert.equal(text, "Hello");
  assert.equal(last.nano.provenance.route, "neural");
  assert.equal(body.stream, true);
  assert.equal(body.model, "m");
  await f.close();
});

test("error event mid-stream throws NanoError", async () => {
  const f = await fake((req, res) => {
    res.writeHead(200, { "content-type": "text/event-stream" });
    res.write(`data: ${chunk("x")}\n\n`);
    res.write('data: {"error":{"code":"cancelled","message":"cancelled","retryable":false,"type":"cancelled"}}\n\n');
    res.end("data: [DONE]\n\n");
  });
  const c = new NanoClient(f.base);
  const got = [];
  await assert.rejects(
    (async () => {
      for await (const ch of c.chatStream({ messages: [{ role: "user", content: "x" }] })) got.push(ch);
    })(),
    (e) => e.code === "cancelled",
  );
  assert.equal(got.length, 1);
  await f.close();
});

test("breaking out of the stream closes the connection (server sees the disconnect)", async () => {
  let closed;
  const closedP = new Promise((r) => (closed = r));
  const f = await fake((req, res) => {
    res.writeHead(200, { "content-type": "text/event-stream" });
    const t = setInterval(() => res.write(`data: ${chunk("tick ")}\n\n`), 10);
    res.on("close", () => {
      clearInterval(t);
      closed(true);
    });
  });
  const c = new NanoClient(f.base);
  let n = 0;
  for await (const _ of c.chatStream({ messages: [{ role: "user", content: "x" }] })) {
    if (++n === 3) break;
  }
  assert.equal(await Promise.race([closedP, new Promise((r) => setTimeout(() => r(false), 2000))]), true);
  f.server.closeAllConnections();
  await f.close();
});

test("request id header, cancelRequest and waitJob", async () => {
  let rid;
  let polls = 0;
  const f = await fake(async (req, res) => {
    await readBody(req);
    if (req.url === "/v1/chat/completions") {
      rid = req.headers["x-request-id"];
      res.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify({ id: "c", object: "chat.completion", created: 1, model: "m", choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }] }));
    } else if (req.url === "/api/v1/requests/my-id/cancel") {
      res.writeHead(200, { "content-type": "application/json" }).end('{"id":"my-id","cancelled":true}');
    } else if (req.url === "/api/v1/jobs/j1") {
      polls++;
      const state = polls < 3 ? "running" : "succeeded";
      res.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify({ id: "j1", kind: "model_load", state, created_at: 0, cancel_requested: false, error: null }));
    } else {
      res.writeHead(404).end();
    }
  });
  const c = new NanoClient(f.base);
  const r = await c.chat({ messages: [{ role: "user", content: "x" }] }, { requestId: "my-id" });
  assert.equal(r.choices[0].message.content, "ok");
  assert.equal(rid, "my-id");
  assert.deepEqual(await c.cancelRequest("my-id"), { id: "my-id", cancelled: true });
  const j = await c.waitJob("j1", { pollMs: 5 });
  assert.equal(j.state, "succeeded");
  assert.equal(polls, 3);
  await f.close();
});

test("raw uploads send octet-stream with source", async () => {
  let seen;
  const f = await fake(async (req, res) => {
    seen = { url: req.url, type: req.headers["content-type"], body: await readBody(req) };
    res.writeHead(202, { "content-type": "application/json" }).end('{"id":"j","kind":"knowledge_ingest","state":"queued","created_at":0,"cancel_requested":false,"error":null}');
  });
  const c = new NanoClient(f.base);
  const job = await c.uploadDocument(new TextEncoder().encode("hello"), { source: "a.txt", collection: "docs" });
  assert.equal(job.state, "queued");
  assert.equal(seen.type, "application/octet-stream");
  assert.equal(seen.url, "/api/v1/knowledge/documents?source=a.txt&collection=docs");
  assert.equal(seen.body, "hello");
  await f.close();
});

test("timeout is typed", async () => {
  const f = await fake(() => {
    /* never answers */
  });
  const c = new NanoClient(f.base, { timeoutMs: 50 });
  await assert.rejects(c.health(), (e) => e.code === "timeout");
  f.server.closeAllConnections();
  await f.close();
});

test("management endpoints use the documented methods, paths and bodies", async () => {
  const seen = [];
  const f = await fake(async (req, res) => {
    seen.push(`${req.method} ${req.url} ${await readBody(req)}`.trim());
    res.writeHead(200, { "content-type": "application/json" });
    res.end("{}");
  });
  const c = new NanoClient(f.base, { apiKey: "jnk_k" });
  await c.stats();
  await c.routerStats(5);
  await c.memorySessions();
  await c.deleteMemorySession("s 1");
  await c.deleteMemoryFact(7);
  await c.clearMemory();
  await c.deleteDocument("d1");
  await c.collections();
  await c.deleteCollection("notes");
  await c.createKey({ name: "desktop", admin: true });
  await c.revokeKey("ab12cd34");
  await c.logs(10);
  await c.config();
  await c.optimizeRecommendations({ workload: "short" });
  await f.close();
  assert.deepEqual(seen, [
    "GET /api/v1/stats",
    "GET /api/v1/router/stats?recent=5",
    "GET /api/v1/memory/sessions",
    "DELETE /api/v1/memory/sessions/s%201",
    "DELETE /api/v1/memory/facts/7",
    "POST /api/v1/memory/clear",
    "DELETE /api/v1/knowledge/documents/d1",
    "GET /api/v1/knowledge/collections",
    "DELETE /api/v1/knowledge/collections/notes",
    'POST /api/v1/keys {"name":"desktop","admin":true}',
    "DELETE /api/v1/keys/ab12cd34",
    "GET /api/v1/logs?tail=10",
    "GET /api/v1/config",
    "GET /api/v1/optimize/recommendations?workload=short",
  ]);
});
