import { expect, type Page } from '@playwright/test';

export const SECTIONS = [
  ['dashboard', 'Обзор'],
  ['playground', 'Playground'],
  ['models', 'Мои модели'],
  ['runtimes', 'Рантаймы'],
  ['hardware', 'Оборудование'],
  ['benchmark', 'Бенчмарк'],
  ['knowledge', 'Знания'],
  ['memory', 'Память'],
  ['router', 'Маршрутизатор'],
  ['api', 'API'],
  ['settings', 'Настройки'],
] as const;

/**
 * Platform sections of ТЗ-3 §21. Only the real daemon serves their endpoints (the mock
 * daemon keeps the ТЗ-2 fixture set), so only real.spec.ts walks them.
 */
export const PLATFORM_SECTIONS = [
  ['hub', 'Каталог моделей'],
  ['downloads', 'Загрузки'],
  ['optimization', 'Оптимизация'],
  ['fusion', 'Слияние моделей'],
  ['agents', 'Агенты'],
] as const;

export type Section = (typeof SECTIONS)[number][0] | (typeof PLATFORM_SECTIONS)[number][0];

/** Open the built UI pointed at a daemon (browser mode reads the URL from localStorage). */
export async function openApp(page: Page, daemonUrl: string, section: Section = 'dashboard') {
  await page.addInitScript((url) => {
    localStorage.setItem('jafari-nano.desktop.url', JSON.stringify(url));
    localStorage.setItem('jafari-nano.desktop.theme', JSON.stringify('light'));
  }, daemonUrl);
  await page.goto(`/#/${section}`);
}

export async function expectConnected(page: Page) {
  await expect(page.locator('[data-phase="connected"]')).toBeVisible();
}

export async function go(page: Page, section: Section) {
  const label = [...SECTIONS, ...PLATFORM_SECTIONS].find(([id]) => id === section)![1];
  await page.getByRole('navigation').getByRole('button', { name: label, exact: true }).click();
  await expect(page.locator(`[data-page="${section}"]`)).toBeVisible();
}

/** Wait until no skeleton is left on the page. */
export async function settled(page: Page) {
  await expect(page.getByRole('status', { name: 'Загрузка' })).toHaveCount(0);
}

/**
 * Screenshot of the whole section. The shell scrolls inside the page container, so the
 * viewport is grown to the content height for the shot (capped), then restored.
 */
export async function shot(page: Page, name: string) {
  const size = page.viewportSize() ?? { width: 1280, height: 800 };
  const overflow = await page.evaluate(() =>
    Math.max(
      0,
      ...Array.from(
        document.querySelectorAll('.sh-page-fill'),
        (e) => e.scrollHeight - e.clientHeight,
      ),
    ),
  );
  if (overflow > 0)
    await page.setViewportSize({
      width: size.width,
      height: Math.min(size.height + overflow, 2400),
    });
  await page.screenshot({ path: `e2e/screenshots/${name}.png`, animations: 'disabled' });
  if (overflow > 0) await page.setViewportSize(size);
}
