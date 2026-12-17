import { describe, expect, it } from 'vitest';

import { DEFAULT_URL, isSameOrigin, resolveDaemonUrl } from './address';

describe('daemon address in a browser (TD-050 web mode)', () => {
  const base = { stored: null, env: undefined, origin: null, dev: false };

  it('a production build served by the daemon talks to its own origin', () => {
    expect(resolveDaemonUrl({ ...base, origin: 'http://192.168.0.68:8690' })).toBe(
      'http://192.168.0.68:8690',
    );
    expect(resolveDaemonUrl({ ...base, origin: 'https://nano.example.lan' })).toBe(
      'https://nano.example.lan',
    );
  });

  it('the user choice on this device wins, then VITE_NANO_URL', () => {
    const origin = 'http://192.168.0.68:8690';
    expect(resolveDaemonUrl({ ...base, origin, stored: 'http://127.0.0.1:9000/' })).toBe(
      'http://127.0.0.1:9000',
    );
    expect(resolveDaemonUrl({ ...base, origin, env: 'http://127.0.0.1:18690' })).toBe(
      'http://127.0.0.1:18690',
    );
  });

  it('the Vite dev server is never the daemon: loopback default', () => {
    expect(resolveDaemonUrl({ ...base, dev: true, origin: 'http://127.0.0.1:1430' })).toBe(
      DEFAULT_URL,
    );
  });

  it('a page without an http origin (file:, opaque) uses the default', () => {
    expect(resolveDaemonUrl({ ...base, origin: 'null' })).toBe(DEFAULT_URL);
    expect(resolveDaemonUrl({ ...base, origin: null })).toBe(DEFAULT_URL);
  });

  it('web mode = the daemon is the page origin', () => {
    expect(isSameOrigin('http://10.0.0.5:8690', 'http://10.0.0.5:8690')).toBe(true);
    expect(isSameOrigin('http://10.0.0.5:8690/', 'http://10.0.0.5:8690')).toBe(true);
    expect(isSameOrigin('http://127.0.0.1:8690', 'http://127.0.0.1:1431')).toBe(false);
    expect(isSameOrigin('http://127.0.0.1:8690', null)).toBe(false);
  });
});
