/**
 * Incremental Server-Sent Events parser (WHATWG HTML §9.2, the parts the API uses).
 *
 * - Lines end with `\n`, `\r\n` or `\r`; a chunk boundary may fall anywhere, including
 *   between `\r` and `\n`.
 * - `data:` lines of one event are joined with `\n`; a blank line dispatches the event.
 * - Lines starting with `:` are comments (axum keep-alives) and are ignored.
 * - One leading space after the colon is removed.
 *
 * The API sends OpenAI-style chunks (`data: {json}`) and ends with `data: [DONE]`.
 */
export interface SseEvent {
  event: string;
  data: string;
  id: string | null;
}

export class SseParser {
  private buf = '';
  private data: string[] = [];
  private event = '';
  private id: string | null = null;
  private lastWasCR = false;

  /** Feed decoded text; returns the events completed by it. */
  push(text: string): SseEvent[] {
    const out: SseEvent[] = [];
    let s = text;
    if (this.lastWasCR && s.startsWith('\n')) s = s.slice(1);
    this.lastWasCR = false;
    this.buf += s;
    for (;;) {
      const m = /\r\n|\r|\n/.exec(this.buf);
      if (!m) break;
      // A trailing `\r` might be the first half of `\r\n`: consume it as a line end and
      // remember to drop a `\n` at the start of the next chunk.
      if (m[0] === '\r' && m.index === this.buf.length - 1) this.lastWasCR = true;
      const line = this.buf.slice(0, m.index);
      this.buf = this.buf.slice(m.index + m[0].length);
      const ev = this.line(line);
      if (ev) out.push(ev);
    }
    return out;
  }

  /** End of stream: an event without the final blank line is discarded (per spec). */
  end(): SseEvent[] {
    this.buf = '';
    this.data = [];
    this.event = '';
    return [];
  }

  private line(line: string): SseEvent | null {
    if (line === '') {
      if (this.data.length === 0) {
        this.event = '';
        return null;
      }
      const ev: SseEvent = {
        event: this.event || 'message',
        data: this.data.join('\n'),
        id: this.id,
      };
      this.data = [];
      this.event = '';
      return ev;
    }
    if (line.startsWith(':')) return null;
    const colon = line.indexOf(':');
    const field = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? '' : line.slice(colon + 1);
    if (value.startsWith(' ')) value = value.slice(1);
    switch (field) {
      case 'data':
        this.data.push(value);
        break;
      case 'event':
        this.event = value;
        break;
      case 'id':
        if (!value.includes('\0')) this.id = value;
        break;
      default:
        break;
    }
    return null;
  }
}

/**
 * Read a response body as SSE events. `signal` cancels the body (and so the connection) when
 * it aborts — once the response headers arrived, aborting the request signal alone does not
 * stop the body; the generator then just ends.
 */
export async function* readSse(
  body: ReadableStream<Uint8Array>,
  signal?: AbortSignal,
): AsyncGenerator<SseEvent> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  const parser = new SseParser();
  const onAbort = () => {
    reader.cancel().catch(() => {});
  };
  if (signal?.aborted) onAbort();
  else signal?.addEventListener('abort', onAbort, { once: true });
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      for (const ev of parser.push(decoder.decode(value, { stream: true }))) yield ev;
    }
    const tail = decoder.decode();
    if (tail) for (const ev of parser.push(tail)) yield ev;
    parser.end();
  } finally {
    signal?.removeEventListener('abort', onAbort);
    reader.releaseLock();
  }
}
