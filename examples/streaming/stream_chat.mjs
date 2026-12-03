// Streaming chat with the TypeScript SDK (Node >= 20, no dependencies).
//
//   jafari-nano serve &
//   node examples/streaming/stream_chat.mjs smol "Explain SSE in one paragraph."
//
// Ctrl-C closes the connection; the daemon cancels the generation at once.
import { NanoClient, NanoError } from "../../sdk/typescript/src/index.js";

const [model = "auto", prompt = "Привет! Кто ты?"] = process.argv.slice(2);
const client = new NanoClient(process.env.NANO_URL ?? "http://127.0.0.1:8690", { apiKey: process.env.JAFARI_NANO_API_KEY });
const abort = new AbortController();
process.on("SIGINT", () => abort.abort());

try {
  let last = null;
  for await (const chunk of client.chatStream({ model, messages: [{ role: "user", content: prompt }], max_tokens: 256 }, { signal: abort.signal })) {
    const d = chunk.choices[0]?.delta?.content;
    if (d) process.stdout.write(d);
    if (chunk.choices[0]?.finish_reason) last = chunk;
  }
  const p = last?.nano?.provenance;
  const s = last?.nano?.stats;
  console.log(`\n-- route ${p?.route}, executor ${p?.executor}, ${s?.completion_tokens} tokens in ${s?.total_ms?.toFixed(0)} ms`);
} catch (e) {
  if (e instanceof NanoError) {
    console.error(`\nnano: ${e.code}: ${e.message}`);
    process.exit(e.code === "cancelled" ? 130 : 1);
  }
  throw e;
}
