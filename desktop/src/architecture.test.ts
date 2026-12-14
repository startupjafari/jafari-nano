import { readFileSync } from 'node:fs';

import { describe, expect, it } from 'vitest';

/**
 * Static guards for the Phase 12 exit criterion "the Desktop never loads models itself":
 * the UI reaches the engine only through the HTTP client, and the only native surface is
 * the daemon bridge (four commands). Also: no external network origins, no test data in
 * production code.
 *
 * The second block guards the design system (desktop/DESIGN_RULES.md): layer imports, the
 * kit as the only source of UI primitives, semantic colour tokens only, and a ratchet that
 * lets the old Jafari Terminal grid live only in screens not migrated yet.
 */
const sources = import.meta.glob<string>(
  ['./**/*.{ts,tsx}', '!./**/*.test.{ts,tsx}', '!./test/**'],
  {
    query: '?raw',
    import: 'default',
    eager: true,
  },
);
// Vitest stubs every CSS import with an empty string (even `?raw`), so a `?raw` glob of the
// styles saw nothing and the loopback check below passed vacuously. The glob only lists the
// files; their text is read from disk (paths relative to the package root, where Vitest runs).
const styles = Object.fromEntries(
  Object.keys(import.meta.glob('./styles/*.css')).map((p) => [
    p,
    readFileSync(`src/${p.slice(2)}`, 'utf8'),
  ]),
);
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
  it('scans the production sources, styles and the page', () => {
    expect(files.length).toBeGreaterThan(40);
    expect(sources['./api/client.ts']).toBeDefined();
    // Non-empty text, not just file names: an empty stub would make the checks vacuous.
    expect(styles['./styles/index.css']?.length).toBeGreaterThan(1000);
    expect(Object.values(html)[0]?.length).toBeGreaterThan(100);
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

/* ── Design system (desktop/DESIGN_RULES.md) ──────────────────────────────────────────── */

/** Relative import specifiers of a source, resolved to `./dir/file` paths (no extension). */
function relativeImports(path: string, src: string): string[] {
  const dir = path.split('/').slice(0, -1);
  return [...code(src).matchAll(/(?:from|import)\s+'(\.{1,2}\/[^']+)'/g)].map((m) => {
    const parts = [...dir];
    for (const seg of m[1]!.split('/')) {
      if (seg === '..') parts.pop();
      else if (seg !== '.') parts.push(seg);
    }
    return parts.join('/');
  });
}

/** Files whose JSX/class strings are checked: production TSX/TS outside the style sheets. */
const ui = files.filter(([p]) => /\.(tsx|ts)$/.test(p));

/**
 * RATCHET — screens still on the old Jafari Terminal grid (styles/legacy.css: `text-caption`,
 * `--h-md`, `PageGrid`/`SPAN`, components/data). A file leaves this list when its screen is
 * migrated (DESIGN_MIGRATION.md); the list only shrinks — a listed file that no longer uses
 * the legacy names fails the test until it is removed from here. When the list is empty,
 * delete styles/legacy.css, `PageGrid`/`SPAN` and components/data.tsx.
 */
const LEGACY_FILES = [
  './daemon/ConnectionPanel.tsx',
  './features/api/ApiView.tsx',
  './features/benchmark/BenchmarkView.tsx',
  './features/dashboard/DashboardView.tsx',
  './features/hardware/HardwareView.tsx',
  './features/knowledge/KnowledgeView.tsx',
  './features/memory/MemoryView.tsx',
  './features/models/ModelDetailDialog.tsx',
  './features/models/ModelsView.tsx',
  './features/playground/MessageMeta.tsx',
  './features/playground/PlaygroundView.tsx',
  './features/router/RouterView.tsx',
  './features/runtimes/RuntimesView.tsx',
  './features/settings/SettingsView.tsx',
];
/** Where the legacy names are defined; they go away together with legacy.css. */
const LEGACY_HOMES = ['./components/Page.tsx', './shared/lib/utils.ts'];
const LEGACY =
  /\btext-(title|heading|body|label|caption|mono|display)\b|--(h|s|r|control)-[a-z0-9]+\b|--(header-height|bar-height|row-height|table-row-height|radius-surface|shadow-float|shadow-dialog|page-max|sidebar-w|content-pad|pad-x|gap|icon|indent)\b|\bPageGrid\b|\bSPAN\b|components\/data'/;

/**
 * RATCHET — hand-rolled controls outside the kit (`<button>`, `<input>`, `<textarea>`,
 * `<select>`, `<table>`, `<h1>`, `<dialog>`). The kit has Button, Input, Textarea, Select,
 * Table, PageHeader, Modal. Only shrinks, like LEGACY_FILES.
 */
const RAW_CONTROL_FILES = ['./features/playground/PlaygroundView.tsx'];
/**
 * Permanent exceptions, each with its reason (DESIGN_RULES.md §6):
 * - AppShell: navigation rows and the status strip are hand-rolled in StudentHub too
 *   (AppSidebar: NavLink rows, profile strip) — a nav row is not a Button variant.
 */
const RAW_CONTROL_HOMES = ['./layout/AppShell.tsx'];
const RAW_CONTROL = /<(button|input|textarea|select|table|h1|dialog)\b/;

describe('design system', () => {
  it('shared/ knows nothing outside shared/ (kit and its helpers have no domain imports)', () => {
    const offenders = files
      .filter(([p]) => p.startsWith('./shared/'))
      .flatMap(([p, src]) =>
        relativeImports(p, src)
          .filter((target) => !target.startsWith('./shared/'))
          .map((target) => `${p} → ${target}`),
      );
    expect(offenders).toEqual([]);
  });

  it('UI primitives come from the kit: radix-ui only inside shared/ui', () => {
    const offenders = files
      .filter(([p, src]) => !p.startsWith('./shared/ui/') && /from 'radix-ui'/.test(src))
      .map(([p]) => p);
    expect(offenders).toEqual([]);
  });

  it('a section screen does not import another section (shared code goes to components/)', () => {
    // settings → playground/store: Settings clears the Playground history it owns.
    const allowed = new Set(['./features/settings/SettingsView.tsx → ./features/playground/store']);
    const offenders = files
      .filter(([p]) => p.startsWith('./features/'))
      .flatMap(([p, src]) => {
        const own = p.split('/').slice(0, 3).join('/');
        return relativeImports(p, src)
          .filter((t) => t.startsWith('./features/') && !t.startsWith(`${own}/`))
          .map((t) => `${p} → ${t}`);
      })
      .filter((edge) => !allowed.has(edge));
    expect(offenders).toEqual([]);
  });

  it('colours are semantic tokens: no hex, rgb/hsl/oklch or raw Tailwind palette in code', () => {
    // The one entry point for raw colours (DESIGN_SYSTEM §2.2, §12): chart data colours.
    const allowed = new Set(['./shared/ui/chart/palette.ts']);
    const raw =
      /['"`\s([]#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})\b|\b(?:rgba?|hsla?|oklch)\(|\b(?:bg|text|border|ring|outline|fill|stroke|from|via|to|decoration|divide|shadow|accent|caret)-(?:white|black|(?:slate|gray|zinc|neutral|stone|red|orange|amber|yellow|lime|green|emerald|teal|cyan|sky|blue|indigo|violet|purple|fuchsia|pink|rose)-\d{2,3})\b/;
    const offenders = ui
      .filter(([p, src]) => !allowed.has(p) && raw.test(code(src)))
      .map(([p]) => `${p}: ${code(sources[p]!).match(raw)![0]}`);
    expect(offenders).toEqual([]);
  });

  it('spacing stays on the ladder: no gap-2.5 / gap-5 (DESIGN_SYSTEM §4)', () => {
    const off = /\b(?:gap|gap-x|gap-y|space-x|space-y)-(?:2\.5|5|7|9|10|12)\b/;
    const offenders = ui.filter(([, src]) => off.test(code(src))).map(([p]) => p);
    expect(offenders).toEqual([]);
  });

  it('z-index comes from the scale (DESIGN_SYSTEM §5.3)', () => {
    const scale = new Set([
      '10',
      '20',
      '30',
      '40',
      '50',
      '100',
      '110',
      '190',
      '199',
      '200',
      '250',
      '300',
      '400',
    ]);
    const offenders = ui.flatMap(([p, src]) =>
      [...code(src).matchAll(/\bz-\[?(\d+)\]?/g)]
        .filter((m) => !scale.has(m[1]!))
        .map((m) => `${p}: ${m[0]}`),
    );
    expect(offenders).toEqual([]);
  });

  it('outline-none outside the kit comes with a focus-visible replacement (§8)', () => {
    const offenders = ui
      .filter(([p]) => !p.startsWith('./shared/ui/'))
      .flatMap(([p, src]) =>
        [...code(src).matchAll(/(['"`])([^'"`]*\boutline-none\b[^'"`]*)\1/g)]
          .filter((m) => !/focus-visible:|focus:/.test(m[2]!))
          .map(() => p),
      );
    expect(offenders).toEqual([]);
  });

  it('old Jafari Terminal grid only in screens not migrated yet (ratchet)', () => {
    const using = ui
      .filter(([p]) => !LEGACY_HOMES.includes(p))
      .filter(([, src]) => LEGACY.test(code(src)))
      .map(([p]) => p)
      .sort();
    // New offenders: use StudentHub classes (legacy.css lists the replacements).
    expect(using.filter((p) => !LEGACY_FILES.includes(p))).toEqual([]);
    // Migrated files: remove them from LEGACY_FILES.
    expect(LEGACY_FILES.filter((p) => !using.includes(p))).toEqual([]);
  });

  it('hand-rolled controls only where the kit has no fit yet (ratchet)', () => {
    const using = ui
      .filter(([p]) => !p.startsWith('./shared/ui/') && !RAW_CONTROL_HOMES.includes(p))
      .filter(([, src]) => RAW_CONTROL.test(code(src)))
      .map(([p]) => p)
      .sort();
    expect(using.filter((p) => !RAW_CONTROL_FILES.includes(p))).toEqual([]);
    expect(RAW_CONTROL_FILES.filter((p) => !using.includes(p))).toEqual([]);
  });
});
