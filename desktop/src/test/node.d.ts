// The few Node APIs that tests use to read sources as text (src/architecture.test.ts,
// shared/ui/theme-contrast.test.ts). Vitest stubs CSS imports — `?raw` included — with an
// empty string, so styles are read from disk. The app tsconfig carries no Node types on
// purpose: production code runs in the WebView, never in Node.
declare module 'node:fs' {
  /** Paths are relative to the package root (`desktop/`), where Vitest runs. */
  export function readFileSync(path: string, encoding: 'utf8'): string;
}
