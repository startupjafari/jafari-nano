import { describe, expect, it } from 'vitest';

import { readSse, SseParser } from './sse';

function feed(chunks: string[]) {
  const p = new SseParser();
  return chunks.flatMap((c) => p.push(c));
}

describe('SseParser', () => {
  it('parses OpenAI-style data events and the [DONE] marker', () => {
    const evs = feed(['data: {"a":1}\n\n', 'data: [DONE]\n\n']);
    expect(evs.map((e) => e.data)).toEqual(['{"a":1}', '[DONE]']);
    expect(evs[0]).toMatchObject({ event: 'message', id: null });
  });

  it('survives chunk boundaries anywhere, including inside a field name', () => {
    const text = 'data: {"x":"hello"}\n\ndata: {"x":"world"}\n\n';
    for (let cut = 1; cut < text.length; cut++) {
      const evs = feed([text.slice(0, cut), text.slice(cut)]);
      expect(evs.map((e) => e.data)).toEqual(['{"x":"hello"}', '{"x":"world"}']);
    }
  });

  it('handles CRLF, CR and a CR/LF pair split across chunks', () => {
    expect(feed(['data: a\r\n\r\n']).map((e) => e.data)).toEqual(['a']);
    expect(feed(['data: b\r\r']).map((e) => e.data)).toEqual(['b']);
    // `\r` ends one chunk, `\n` starts the next: one line end, not two.
    expect(feed(['data: c\r', '\ndata: d\r', '\n\r', '\n']).map((e) => e.data)).toEqual(['c\nd']);
  });

  it('joins multi-line data, ignores comments, keeps event and id', () => {
    const evs = feed([': keep-alive\n', 'event: update\nid: 7\ndata: one\ndata:two\n\n']);
    expect(evs).toEqual([{ event: 'update', data: 'one\ntwo', id: '7' }]);
  });

  it('drops an event that never got its blank line', () => {
    const p = new SseParser();
    expect(p.push('data: partial')).toEqual([]);
    expect(p.end()).toEqual([]);
  });

  it('readSse decodes a byte stream with multibyte characters split between chunks', async () => {
    const bytes = new TextEncoder().encode('data: привет\n\ndata: [DONE]\n\n');
    const body = new ReadableStream<Uint8Array>({
      start(c) {
        // Cut inside the two-byte "п".
        c.enqueue(bytes.slice(0, 7));
        c.enqueue(bytes.slice(7));
        c.close();
      },
    });
    const out: string[] = [];
    for await (const ev of readSse(body)) out.push(ev.data);
    expect(out).toEqual(['привет', '[DONE]']);
  });
});
