import { create } from 'zustand';

import { readJson, writeJson } from '../lib/storage';
import { detectLocale, isLocale, setLocale, type Locale } from '../shared/lib/i18n';
import { isSectionId, type SectionId } from './sections';

export type ThemeChoice = 'system' | 'light' | 'dark';

const SECTION_KEY = 'jafari-nano.desktop.section';
const SIDEBAR_KEY = 'jafari-nano.desktop.sidebar-collapsed';
const THEME_KEY = 'jafari-nano.desktop.theme';
const LANGUAGE_KEY = 'jafari-nano.desktop.language';

/**
 * The language of the interface: the user's choice if one was made on this device,
 * otherwise the first of kk/ru/en in the OS (Tauri WebView) or browser languages,
 * otherwise Russian.
 */
export function initialLanguage(): Locale {
  const stored = readJson<unknown>(LANGUAGE_KEY, null);
  if (isLocale(stored)) return stored;
  const nav = typeof navigator !== 'undefined' ? navigator : undefined;
  return detectLocale(nav?.languages?.length ? nav.languages : nav?.language ? [nav.language] : []);
}

interface UiState {
  section: SectionId;
  sidebarCollapsed: boolean;
  theme: ThemeChoice;
  language: Locale;
  go: (s: SectionId) => void;
  toggleSidebar: () => void;
  setTheme: (t: ThemeChoice) => void;
  setLanguage: (l: Locale) => void;
}

function initialSection(): SectionId {
  const fromHash = typeof location !== 'undefined' ? location.hash.replace(/^#\/?/, '') : '';
  if (isSectionId(fromHash)) return fromHash;
  const stored = readJson<string>(SECTION_KEY, 'dashboard');
  return isSectionId(stored) ? stored : 'dashboard';
}

export const useUi = create<UiState>((set) => ({
  section: initialSection(),
  sidebarCollapsed: readJson<boolean>(SIDEBAR_KEY, false),
  theme: readJson<ThemeChoice>(THEME_KEY, 'system'),
  language: initialLanguage(),
  go(section) {
    writeJson(SECTION_KEY, section);
    if (typeof history !== 'undefined') history.replaceState(null, '', `#/${section}`);
    set({ section });
  },
  toggleSidebar() {
    set((s) => {
      writeJson(SIDEBAR_KEY, !s.sidebarCollapsed);
      return { sidebarCollapsed: !s.sidebarCollapsed };
    });
  },
  setTheme(theme) {
    writeJson(THEME_KEY, theme);
    applyTheme(theme);
    set({ theme });
  },
  setLanguage(language) {
    writeJson(LANGUAGE_KEY, language);
    setLocale(language);
    set({ language });
  },
}));

/** Light/dark via the `.dark` class and `data-theme` on <html> (as in Jafari Terminal). */
export function applyTheme(choice: ThemeChoice) {
  const dark =
    choice === 'dark' ||
    (choice === 'system' &&
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-color-scheme: dark)').matches);
  const root = document.documentElement;
  root.classList.toggle('dark', !!dark);
  root.dataset.theme = dark ? 'dark' : 'light';
}

/** Follow OS theme changes while the choice is `system`. */
export function watchSystemTheme(): () => void {
  const mq = window.matchMedia?.('(prefers-color-scheme: dark)');
  if (!mq) return () => {};
  const onChange = () => {
    if (useUi.getState().theme === 'system') applyTheme('system');
  };
  mq.addEventListener?.('change', onChange);
  return () => mq.removeEventListener?.('change', onChange);
}
