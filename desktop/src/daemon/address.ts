/**
 * Where the daemon is when the UI runs in a browser (not in the Tauri shell).
 *
 * TD-050: the Web UI is this same build, served by the daemon itself (`api.web_ui`). Then
 * the daemon is the page's own origin — no address to type, no CORS. During development
 * (`vite`, `vite preview`, e2e) the page comes from another server and the daemon address
 * comes from the user (stored), from `VITE_NANO_URL`, or the loopback default.
 *
 * Order: the user's explicit choice on this device → `VITE_NANO_URL` baked into the build →
 * the page origin when a production build is opened over http(s) → `DEFAULT_URL`.
 */
export const DEFAULT_URL = 'http://127.0.0.1:8690';

export interface AddressInputs {
  /** The address the user entered on this device (localStorage), if any. */
  stored: string | null;
  /** `import.meta.env.VITE_NANO_URL`. */
  env: string | null | undefined;
  /** `location.origin` of the page (`null` for `file:` and opaque origins). */
  origin: string | null | undefined;
  /** `import.meta.env.DEV`: the Vite dev server never is the daemon. */
  dev: boolean;
}

function clean(url: string): string {
  return url.trim().replace(/\/+$/, '');
}

function isHttpOrigin(origin: string | null | undefined): origin is string {
  return !!origin && /^https?:\/\/[^/]+$/.test(origin);
}

export function resolveDaemonUrl(i: AddressInputs): string {
  if (i.stored && i.stored.trim()) return clean(i.stored);
  if (i.env && i.env.trim()) return clean(i.env);
  if (!i.dev && isHttpOrigin(i.origin)) return clean(i.origin);
  return DEFAULT_URL;
}

/**
 * Web mode: the page is served by the very daemon it talks to (same origin). Then the
 * sidecar controls are meaningless and every path the UI shows or asks for is a path on
 * that server, not on the computer running the browser.
 */
export function isSameOrigin(baseUrl: string, origin: string | null | undefined): boolean {
  return isHttpOrigin(origin) && clean(baseUrl).toLowerCase() === clean(origin).toLowerCase();
}

/** The page's origin in a browser, or `null` (tests, `file:`). */
export function pageOrigin(): string | null {
  if (typeof location === 'undefined') return null;
  return isHttpOrigin(location.origin) ? location.origin : null;
}
