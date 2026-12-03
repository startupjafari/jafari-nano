import { expect, test } from '@playwright/test';

import { expectConnected, go, openApp, SECTIONS, settled, shot } from './helpers';

/**
 * Against the mock daemon (Nano Router attached, fixture data). Screenshots: `mock-*`.
 */
const MOCK = process.env.NANO_E2E_MOCK_URL ?? 'http://127.0.0.1:18690';

test.describe('mock daemon (router attached)', () => {
  test('every section renders without errors', async ({ page }) => {
    await openApp(page, MOCK);
    await expectConnected(page);
    for (const [id] of SECTIONS) {
      await go(page, id);
      await settled(page);
      await expect(page.getByRole('alert')).toHaveCount(0);
    }
  });

  test('playground streams an answer and explains the route', async ({ page }) => {
    await openApp(page, MOCK, 'playground');
    await expectConnected(page);
    await page.getByRole('textbox', { name: 'Сообщение' }).fill('Сколько будет 17 * 23?');
    await page.getByRole('button', { name: 'Отправить' }).click();
    const answer = page.locator('[data-role="assistant"][data-status="done"]');
    await expect(answer).toContainText('17 × 23 = 391');
    await expect(answer).toContainText('Почему этот маршрут');
    await answer.getByText('Почему этот маршрут').click();
    await expect(answer).toContainText('arithmetic expression detected');
    await shot(page, 'mock-playground');
  });

  test('playground marks an answer cut by the length limit and continues it', async ({ page }) => {
    await openApp(page, MOCK, 'playground');
    await expectConnected(page);
    await page.getByRole('textbox', { name: 'Сообщение' }).fill('Составь подробный план на месяц');
    await page.getByRole('button', { name: 'Отправить' }).click();
    const cut = page.locator('[data-role="assistant"][data-finish="length"]');
    await expect(cut.locator('[data-truncated]')).toContainText('Ответ обрезан по лимиту длины');
    await cut.getByRole('button', { name: 'Продолжить' }).click();
    await expect(page.locator('[data-role="user"]').last()).toHaveText(
      'Продолжи с того места, где остановился.',
    );
    const rest = page.locator('[data-role="assistant"]').last();
    await expect(rest).toHaveAttribute('data-status', 'done');
    await expect(rest).toContainText('неделя 3 — практика, неделя 4 — итоги.');
    await expect(page.getByRole('button', { name: 'Продолжить' })).toHaveCount(0);
  });

  test('router shows decisions and statistics', async ({ page }) => {
    await openApp(page, MOCK, 'router');
    await expectConnected(page);
    await settled(page);
    await expect(page.getByRole('group', { name: 'Решений' })).toContainText('12');
    await expect(page.getByText('Сколько будет 17 * 23?')).toBeVisible();
    await shot(page, 'mock-router');
  });

  test('dashboard shows engine counters when the router reports them', async ({ page }) => {
    await openApp(page, MOCK, 'dashboard');
    await expectConnected(page);
    await settled(page);
    await expect(page.getByRole('group', { name: 'Токенов в секунду' })).toContainText('21,4');
    await shot(page, 'mock-dashboard');
  });

  test('benchmark compares two results', async ({ page }) => {
    await openApp(page, MOCK, 'benchmark');
    await expectConnected(page);
    await settled(page);
    const boxes = page.getByRole('checkbox');
    await boxes.nth(0).check();
    await boxes.nth(1).check();
    await expect(page.getByText('tokenizer.throughput').last()).toBeVisible();
    await shot(page, 'mock-benchmark-compare');
  });

  test('models: detail dialog with compatibility', async ({ page }) => {
    await openApp(page, MOCK, 'models');
    await expectConnected(page);
    await settled(page);
    await page.getByRole('button', { name: 'Подробнее о qwen3.5-2b-q4' }).click();
    const dialog = page.getByRole('dialog');
    await expect(dialog).toBeVisible();
    await expect(dialog).toContainText('совместима');
    await shot(page, 'mock-model-detail');
  });
});

test('offline: an honest connection panel, no invented data', async ({ page }) => {
  await openApp(page, 'http://127.0.0.1:9', 'dashboard');
  await expect(page.locator('[data-phase="offline"]')).toBeVisible();
  await expect(page.getByText('Нет связи с демоном')).toBeVisible();
  await expect(page.locator('[data-stat]')).toHaveCount(0);
  await shot(page, 'offline');
});
