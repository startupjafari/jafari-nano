import { expect, test } from '@playwright/test';

import {
  expectConnected,
  go,
  openApp,
  PLATFORM_SECTIONS,
  SECTIONS,
  settled,
  shot,
} from './helpers';

/**
 * Against the real `jafari-nano serve` (isolated data dir, engine `nano-engine` — the
 * Phase 6 orchestrator — no model unless NANO_E2E_RUNTIME_DIR/NANO_E2E_MODELS_DIR are
 * given). Screenshots: `real-*`.
 */
const REAL = process.env.NANO_E2E_REAL_URL;
const INFERENCE = !!process.env.NANO_E2E_REAL_INFERENCE;
const MODEL_FILE = process.env.NANO_E2E_MODEL_FILE ?? 'SmolLM2-135M-Instruct-Q4_K_M.gguf';

test.describe('real jafari-nano serve', () => {
  test.skip(!REAL, 'no jafari-nano binary (set JAFARI_NANO_BIN or build target/debug/jafari-nano)');

  test('every section renders real data or an honest unavailable state', async ({ page }) => {
    await openApp(page, REAL!);
    await expectConnected(page);
    for (const [id] of [...SECTIONS, ...PLATFORM_SECTIONS]) {
      await go(page, id);
      await settled(page);
      await expect(page.getByRole('alert')).toHaveCount(0);
      await shot(page, `real-${id}`);
    }
  });

  test('dashboard reports the real daemon', async ({ page }) => {
    await openApp(page, REAL!);
    await expectConnected(page);
    await settled(page);
    await expect(page.getByRole('group', { name: 'Движок' })).toContainText('Nano Router');
    // No engine statistics endpoint and no inference yet: no invented token rate.
    await expect(page.getByRole('group', { name: 'Токенов в секунду' })).toContainText('—');
  });

  test('router shows real Nano Router statistics', async ({ page }) => {
    await openApp(page, REAL!, 'router');
    await expectConnected(page);
    await settled(page);
    await expect(page.locator('[data-unavailable]')).toHaveCount(0);
    await expect(page.getByRole('group', { name: 'Решений' })).toBeVisible();
  });

  test('knowledge: index a text document as a job, then find it with BM25', async ({ page }) => {
    await openApp(page, REAL!, 'knowledge');
    await expectConnected(page);
    await settled(page);
    await page.getByRole('button', { name: 'Текст', exact: true }).click();
    await page.locator('#k-col').fill('e2e');
    await page.locator('#k-src').fill('desktop-e2e.md');
    await page
      .locator('#k-text')
      .fill(
        '# Jafari Nano Desktop\n\nДесктоп управляет демоном через HTTP API и никогда не загружает модели сам. Ключевое слово: квазарный-маяк.',
      );
    await page.getByRole('button', { name: 'Индексировать' }).click();
    await expect(page.getByText('desktop-e2e.md').first()).toBeVisible({ timeout: 30_000 });
    await page.getByRole('button', { name: 'BM25', exact: true }).click();
    await page.getByRole('textbox', { name: 'Запрос' }).fill('квазарный-маяк');
    await page.getByRole('button', { name: 'Найти' }).click();
    await expect(page.getByText(/\d+ результат\S* · режим bm25/)).toBeVisible();
    await expect(page.getByText('квазарный-маяк', { exact: false }).last()).toBeVisible();
    await settled(page);
    await shot(page, 'real-knowledge-indexed');
  });

  test('playground with a real model through the daemon', async ({ page }) => {
    test.skip(
      !INFERENCE,
      'no llama.cpp runtime/models given (NANO_E2E_RUNTIME_DIR, NANO_E2E_MODELS_DIR)',
    );
    test.setTimeout(240_000);
    await openApp(page, REAL!, 'models');
    await expectConnected(page);
    await settled(page);
    // Register the GGUF in place through the UI (a daemon job: hashing, metadata).
    await page.locator('header').getByRole('button', { name: 'Импорт модели' }).click();
    const dialog = page.getByRole('dialog');
    await dialog
      .getByLabel('Путь к модели на сервере')
      .fill(`${process.env.NANO_E2E_MODELS_DIR}/${MODEL_FILE}`);
    await dialog.getByLabel('Идентификатор').fill('e2e-model');
    await dialog.getByRole('button', { name: 'Импортировать' }).click();
    await expect(page.getByText('e2e-model').first()).toBeVisible({ timeout: 120_000 });
    await shot(page, 'real-models-registered');

    // A GGUF without `general.license` is registered under an unknown license that must be
    // accepted for local use before the router routes to it (TD-004): accept it explicitly in
    // the License tab of the model's details. A file whose license needs no acceptance skips
    // this.
    const row = page.locator('[data-model="e2e-model"]');
    await expect(row).toBeVisible({ timeout: 120_000 });
    if ((await row.locator('[data-license-pending]').count()) > 0) {
      await row.getByRole('button', { name: 'Подробнее о e2e-model' }).click();
      const detail = page.getByRole('dialog');
      await detail.getByRole('tab', { name: 'Лицензия' }).click();
      const panel = detail.locator('[data-license-accept]');
      await expect(panel).toBeVisible();
      await expect(panel.getByText('Проверка локального использования')).toBeVisible();
      await expect(panel.locator('[data-license-combined]')).toBeVisible();
      await shot(page, 'real-license-accept');
      const accept = panel.getByRole('button', {
        name: 'Принять лицензию для локального использования',
      });
      await expect(accept).toBeDisabled();
      await panel
        .getByLabel('Я прочитал(а) условия и принимаю лицензию для локального использования')
        .click();
      await accept.click();
      await expect(panel).toHaveCount(0, { timeout: 15_000 });
      await expect(detail.getByText('да · принята')).toBeVisible();
      await detail.getByRole('button', { name: 'Закрыть' }).click();
      await expect(detail).toHaveCount(0);
      await expect(row.locator('[data-license-pending]')).toHaveCount(0);
    }

    await go(page, 'playground');
    await page.getByRole('textbox', { name: 'Сообщение' }).fill('Say hello in one short sentence.');
    await page.getByRole('button', { name: 'Отправить' }).click();
    const answer = page.locator('[data-role="assistant"]').last();
    await expect(answer).toHaveAttribute('data-status', 'done', { timeout: 180_000 });
    await expect(answer).not.toHaveText('');
    await shot(page, 'real-playground');
  });
});
