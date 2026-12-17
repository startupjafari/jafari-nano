import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import type { ReactElement } from 'react';
import { afterEach, describe, expect, it } from 'vitest';

import { App } from '../app/App';
import { useUi } from '../app/ui-store';
import { stopConnectionPolling, useConnection } from '../daemon/store';
import { KIT_MESSAGES, LOCALE_NAMES, setLocale } from '../shared/lib/i18n';
import { ConfirmProvider } from '../shared/ui/confirm-dialog';
import { TooltipProvider } from '../shared/ui/tooltip';
import * as fx from '../test/fixtures';
import { connectMock } from '../test/mock-api';
import { ApiView } from './api/ApiView';
import { KnowledgeView } from './knowledge/KnowledgeView';
import { MemoryView } from './memory/MemoryView';
import { SettingsView } from './settings/SettingsView';

/**
 * Knowledge, Memory, API and Settings in English and Kazakh: no Russian text is left in the
 * rendered screen (text, aria-label, placeholder, title). The fixtures are ASCII, so any
 * Cyrillic letter in the English screen is an untranslated string. Kazakh is written in
 * Cyrillic too (with every Russian letter), so for `kk` the screen is rendered in Russian as
 * well: a word of the Russian screen that also shows up in the Kazakh one and is not a word
 * of any Kazakh dictionary string (like «Демон», «API») is a hard-coded Russian leftover.
 */
const CYRILLIC = /[А-Яа-яЁё]/;
const WORD = /[А-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі]{4,}/g;

const dictionaries = import.meta.glob<Record<string, unknown>>('../**/messages.ts', {
  eager: true,
});
const KK_WORDS = new Set(
  [
    ...Object.values(KIT_MESSAGES),
    ...Object.values(dictionaries).flatMap((mod) => Object.values(mod)),
  ]
    .flatMap((m) => Object.values((m as { kk?: Record<string, string> }).kk ?? {}))
    .flatMap((s) => s.match(WORD) ?? []),
);

const text = (body: string) => () => new Response(body, { status: 200 });

const routes = {
  '/api/v1/system': fx.system,
  '/api/v1/memory/stats': fx.memoryStats,
  '/api/v1/cache/stats': fx.cacheStats,
  '/api/v1/knowledge': fx.knowledge,
  '/metrics': text(fx.metricsText),
  '/openapi.json': fx.openapi,
  '/api/v1/runtimes': fx.runtimes,
  '/api/v1/benchmark': fx.benchList,
};

afterEach(() => {
  stopConnectionPolling();
  useConnection.setState({ phase: 'init', client: null, ready: null, health: null, error: null });
  localStorage.clear();
});

function renderScreen(ui: ReactElement) {
  return render(
    <ConfirmProvider>
      <TooltipProvider>{ui}</TooltipProvider>
    </ConfirmProvider>,
  );
}

/**
 * Everything a user can read or hear: text nodes (one per line, so words of neighbouring
 * elements do not glue together) and the accessible attributes. The language names in the
 * switcher are endonyms on purpose («Қазақша», «Русский») and are left out.
 */
function visibleText(): string {
  const nodes: string[] = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let n = walker.nextNode(); n; n = walker.nextNode()) nodes.push(n.textContent ?? '');
  const attrs = [...document.body.querySelectorAll('*')].flatMap((el) =>
    ['aria-label', 'placeholder', 'title'].map((a) => el.getAttribute(a) ?? ''),
  );
  const endonyms = new Set(Object.values(LOCALE_NAMES));
  return [...nodes, ...attrs].filter((x) => !endonyms.has(x.trim())).join('\n');
}

function offenders(re: RegExp): string[] {
  return visibleText()
    .split(/\n|(?<=[.:;!?])\s/)
    .filter((line) => re.test(line))
    .map((l) => l.trim());
}

function words(): Set<string> {
  return new Set(visibleText().match(WORD) ?? []);
}

/** No status (skeleton) left: every source of the screen answered. */
async function loaded() {
  await waitFor(() => expect(screen.queryAllByRole('status')).toHaveLength(0));
}

const SCREENS: [string, () => ReactElement][] = [
  ['Knowledge', () => <KnowledgeView />],
  ['Memory', () => <MemoryView />],
  ['API', () => <ApiView />],
  ['Settings', () => <SettingsView />],
];

describe('screens in en', () => {
  it.each(SCREENS)('%s has no Cyrillic text', async (_name, ui) => {
    setLocale('en');
    connectMock(routes, fx.readyFull, fx.health);
    renderScreen(ui());
    await loaded();
    expect(offenders(CYRILLIC)).toEqual([]);
  });
});

describe('screens in kk', () => {
  it.each(SCREENS)('%s has no Russian words left', async (_name, ui) => {
    connectMock(routes, fx.readyFull, fx.health);
    const ru = renderScreen(ui());
    await loaded();
    const russian = words();
    ru.unmount();
    setLocale('kk');
    connectMock(routes, fx.readyFull, fx.health);
    renderScreen(ui());
    await loaded();
    const leftovers = [...words()].filter((w) => russian.has(w) && !KK_WORDS.has(w));
    expect(leftovers).toEqual([]);
  });
});

describe('Settings language', () => {
  it('switching to English retitles the page and persists the choice', async () => {
    useUi.setState({ section: 'settings' });
    useConnection.setState({ mode: 'browser', phase: 'offline', client: null, error: null });
    render(<App />);
    // Sections are lazy chunks — the first render shows the loader.
    expect(await screen.findByRole('heading', { level: 1, name: 'Настройки' })).toBeInTheDocument();
    act(() => {
      fireEvent.click(screen.getByRole('button', { name: 'English' }));
    });
    expect(screen.getByRole('heading', { level: 1, name: 'Settings' })).toBeInTheDocument();
    expect(localStorage.getItem('jafari-nano.desktop.language')).toBe('"en"');
    act(() => useUi.getState().setLanguage('ru'));
  });

  it('web mode: the address row says the UI is served by this server', () => {
    useConnection.setState({
      mode: 'web',
      phase: 'offline',
      client: null,
      error: null,
      baseUrl: 'http://192.168.0.68:8690',
    });
    renderScreen(<SettingsView />);
    expect(
      screen.getByText('Интерфейс открыт с этого сервера и работает с ним напрямую.'),
    ).toBeInTheDocument();
    expect(screen.getByText('http://192.168.0.68:8690')).toBeInTheDocument();
    expect(screen.queryByText('VITE_NANO_URL')).not.toBeInTheDocument();
  });
});
