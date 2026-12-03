#!/usr/bin/env python3
"""Streaming chat with the Python SDK (stdlib only).

    jafari-nano serve &
    python3 examples/streaming/stream_chat.py smol "Explain SSE in one paragraph."

Ctrl-C closes the socket; the daemon cancels the generation.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "sdk", "python"))
from jafari_nano import NanoClient, NanoError  # noqa: E402

model = sys.argv[1] if len(sys.argv) > 1 else "auto"
prompt = sys.argv[2] if len(sys.argv) > 2 else "Привет! Кто ты?"
client = NanoClient(os.environ.get("NANO_URL", "http://127.0.0.1:8690"), api_key=os.environ.get("JAFARI_NANO_API_KEY"))
stream = client.chat_stream({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 256})
last = None
try:
    for chunk in stream:
        choice = chunk["choices"][0] if chunk["choices"] else {}
        print((choice.get("delta") or {}).get("content") or "", end="", flush=True)
        if choice.get("finish_reason"):
            last = chunk
except KeyboardInterrupt:
    stream.close()  # closes the connection → server-side cancel
    sys.exit("\n(cancelled)")
except NanoError as e:
    sys.exit(f"\nnano: {e.code}: {e}")
if last:
    p, s = last["nano"]["provenance"], last["nano"]["stats"]
    print(f"\n-- route {p['route']}, executor {p['executor']}, {s['completion_tokens']} tokens in {s['total_ms']:.0f} ms")
