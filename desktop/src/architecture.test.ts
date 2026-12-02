import { describe, expect, it } from 'vitest';

/**
 * Static guards for the Phase 12 exit criterion "the Desktop never loads models itself":
 * the UI reaches the engine only through the HTTP client, and the only native surface is
 * the daemon bridge (four commands). Also: no external network origins, no test data in
 * production code.
 */
const sources = import.meta.glob<string>(
  ['./**/*.{ts,tsx}', '!./**/*.test.{ts,tsx}', '!./test/**'],
  {
    query: '?raw',
    import: 'default',
    eager: true,
  },
);
const styles = import.meta.glob<string>('./styles/*.css', {
  query: '?raw',
  import: 'default',
  eager: true,
});
const html = import.meta.glob<string>('../index.html', {
  query: '?raw',
  import: 'default',
  eager: true,
});

/** Source without comments (URLs in doc comments are fine). */
function code(src: string): string {
  return src.replace(/\/\*[\s\S]*?\*\//g, '').replace(/(^|[^:])\/\/.*$/gm, '$1');
}

const files = Object.entries(sources);

describe('architecture', () => {
  it('scans the production sources', () => {
    expect(files.length).toBeGreaterThan(40);
    expect(sources['./api/client.ts']).toBeDefined();
  });

  it('only src/api/client.ts performs network I/O', () => {
    const io = /\bfetch\s*\(|XMLHttpRequest|new\s+WebSocket|new\s+EventSource|sendBeacon/;
    const offenders = files
      .filter(([path, src]) => path !== './api/client.ts' && io.test(code(src)))
      .map(([p]) => p);
    expect(offenders).toEqual([]);
  });

  it('only src/daemon/bridge.ts crosses into the Tauri shell', () => {
    const offenders = files
      .filter(([path, src]) => path !== './daemon/bridge.ts' && /@tauri-apps\//.test(src))
      .map(([p]) => p);
    expect(offenders).toEqual([]);
    expect(sources['./daemon/bridge.ts']).toMatch(/from '@tauri-apps\/api\/core'/);
  });

  it('talks to loopback only: no remote origins in code, styles or the page', () => {
    const remote =
      /(https?|wss?):\/\/(?!127\.0\.0\.1|localhost|\[::1\]|tauri\.localhost|ipc\.localhost)[^\s'"`)]+/g;
    const hits = [
      ...files.flatMap(([p, src]) => (code(src).match(remote) ?? []).map((u) => `${p}: ${u}`)),
      ...Object.entries(styles).flatMap(([p, src]) =>
        (src.match(remote) ?? []).map((u) => `${p}: ${u}`),
      ),
      ...Object.entries(html).flatMap(([p, src]) =>
        (src.match(remote) ?? []).map((u) => `${p}: ${u}`),
      ),
    ];
    expect(hits).toEqual([]);
  });

  it('never imports test fixtures or mocks into production code', () => {
    const offenders = files
      .filter(([, src]) => /from '(\.\.?\/)+test\/|@tauri-apps\/api\/mocks/.test(src))
      .map(([p]) => p);
    expect(offenders).toEqual([]);
  });
});
