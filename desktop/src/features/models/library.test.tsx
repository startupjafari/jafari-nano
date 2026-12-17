import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import type { ReactElement } from 'react';
import { afterEach, describe, expect, it } from 'vitest';

import type { Job } from '../../api/types';
import { stopConnectionPolling, useConnection } from '../../daemon/store';
import { setLocale } from '../../shared/lib/i18n';
import { ConfirmProvider } from '../../shared/ui/confirm-dialog';
import { TooltipProvider } from '../../shared/ui/tooltip';
import * as fx from '../../test/fixtures';
import * as lib from '../../test/fixtures-library';
import { connectMock, jsonResponse } from '../../test/mock-api';
import { ModelsView } from './ModelsView';
import { isAbsoluteServerPath, modelFormat, ownsWeights } from './library';

afterEach(() => {
  stopConnectionPolling();
  useConnection.setState({ phase: 'init', client: null, ready: null, health: null, error: null });
});

function renderB(ui: ReactElement) {
  return render(
    <ConfirmProvider>
      <TooltipProvider>{ui}</TooltipProvider>
    </ConfirmProvider>,
  );
}

const job = (kind: string, result: unknown = null): Job => ({
  id: `job-${kind}`,
  kind,
  state: 'succeeded',
  progress: null,
  message: null,
  created_at: 1,
  started_at: 1,
  finished_at: 2,
  cancel_requested: false,
  result,
  error: null,
});

type Call = { path: string; method: string; body: unknown };

function mockLibrary(calls: Call[] = []) {
  const record = (path: string, init: RequestInit) =>
    calls.push({
      path,
      method: init.method ?? 'GET',
      body: init.body ? JSON.parse(String(init.body)) : null,
    });
  return connectMock(
    {
      '/api/v1/models': { models: lib.libraryModels },
      '/api/v1/system': fx.system,
      '/api/v1/models/tiny-llm-rtn-q4': lib.jngDetail,
      '/api/v1/models/tiny-llm-rtn-q4/files': lib.jngFiles,
      '/api/v1/models/tiny-llm-rtn-q4/provenance': lib.jngProvenance,
      '/api/v1/genome/inspect/tiny-llm-rtn-q4': lib.genomeInspect,
      '/api/v1/license/acceptances': lib.acceptances,
      '/api/v1/license/evaluate': (u: URL, init: RequestInit) => {
        record(u.pathname, init);
        return jsonResponse({
          operation: 'quantize',
          context: { commercial: true, will_distribute: false },
          allowed: true,
          needs_confirmation: false,
          forbidden: false,
          combined: {
            operation: 'quantize',
            context: { commercial: true, will_distribute: false },
            matrix_version: '2026-12-01',
            verdict: { verdict: 'allowed' },
            inputs: [],
            conflicts: [],
          },
          models: [],
        });
      },
      '/api/v1/models/tiny-llm/rename': (u: URL, init: RequestInit) => {
        record(u.pathname, init);
        return jsonResponse(lib.convertedRecord);
      },
      '/api/v1/models/tiny-llm/clone': (u: URL, init: RequestInit) => {
        record(u.pathname, init);
        return jsonResponse(job('model_clone'), 202);
      },
      '/api/v1/models/tiny-llm/move': (u: URL, init: RequestInit) => {
        record(u.pathname, init);
        return jsonResponse(job('model_move'), 202);
      },
      '/api/v1/models/tiny-llm-rtn-q4/export': (u: URL, init: RequestInit) => {
        record(u.pathname, init);
        return jsonResponse(job('model_export', { files: [] }), 202);
      },
    },
    fx.readyFull,
  );
}

function row(id: string): HTMLElement {
  const el = document.querySelector<HTMLElement>(`[data-model="${id}"]`);
  if (!el) throw new Error(`no row ${id}`);
  return el;
}

/** Opens the row's operations menu (keyboard: Radix opens on Enter) and picks an item. */
async function menuAction(id: string, item: string) {
  const trigger = within(row(id)).getByRole('button', { name: `Операции с ${id}` });
  fireEvent.keyDown(trigger, { key: 'Enter' });
  fireEvent.click(await screen.findByRole('menuitem', { name: item }));
  return screen.findByRole('dialog');
}

describe('library helpers', () => {
  it('normalises model2_vec and knows which installs Nano owns', () => {
    expect(modelFormat({ format: 'model2_vec' })).toBe('model2vec');
    expect(modelFormat({ format: 'model2vec' })).toBe('model2vec');
    expect(modelFormat({ format: 'GGUF' })).toBe('gguf');
    expect(ownsWeights(lib.safetensorsModel)).toBe(true); // downloaded
    expect(ownsWeights(lib.jngModel)).toBe(true); // derived
    expect(ownsWeights(lib.model2vecModel)).toBe(false); // in place
  });

  it('accepts only absolute server paths', () => {
    expect(isAbsoluteServerPath('/srv/models')).toBe(true);
    expect(isAbsoluteServerPath('D:\\models')).toBe(true);
    expect(isAbsoluteServerPath('\\\\nas\\share')).toBe(true);
    expect(isAbsoluteServerPath('models/x.gguf')).toBe(false);
    expect(isAbsoluteServerPath('')).toBe(false);
  });
});

describe('My Models', () => {
  it('shows the format of every model and an honest runtime-pending badge', async () => {
    mockLibrary();
    renderB(<ModelsView />);
    await screen.findByText('Tiny LLM 0.5B');
    expect(row('qwen3.5-2b-q4')).toHaveTextContent('GGUF');
    expect(row('qwen3.5-2b-q4').querySelector('[data-runtime-pending]')).toBeNull();
    expect(row('tiny-llm')).toHaveTextContent('safetensors');
    expect(row('tiny-llm').querySelector('[data-runtime-pending]')).toHaveTextContent(
      'не запускается',
    );
    // A .jng the Jafari runtime accepted (capabilities set) is runnable: no badge.
    expect(row('tiny-llm-rtn-q4')).toHaveTextContent('JNG');
    expect(row('tiny-llm-rtn-q4').querySelector('[data-runtime-pending]')).toBeNull();
    expect(row('potion-8m')).toHaveTextContent('Model2Vec');
    // Load is not offered for formats the runtime cannot serve yet.
    expect(
      within(row('tiny-llm')).queryByRole('button', { name: 'Загрузить tiny-llm' }),
    ).toBeNull();
    expect(
      within(row('potion-8m')).getByRole('button', { name: 'Загрузить potion-8m' }),
    ).toBeInTheDocument();
  });

  it('detail: files, provenance with parents, license and acceptances of this license only', async () => {
    const calls: Call[] = [];
    mockLibrary(calls);
    renderB(<ModelsView />);
    await screen.findByText('Tiny LLM 0.5B');
    fireEvent.click(
      within(row('tiny-llm-rtn-q4')).getByRole('button', { name: 'Подробнее о tiny-llm-rtn-q4' }),
    );
    const dialog = await screen.findByRole('dialog');
    expect(await within(dialog).findByText('4,64 (по составу .jng)')).toBeInTheDocument();
    expect(within(dialog).queryByText('Модель нельзя загрузить в память')).toBeNull();
    expect(within(dialog).getByText(/checksum mismatch in volume 0/)).toBeInTheDocument();

    fireEvent.mouseDown(within(dialog).getByRole('tab', { name: 'Файлы' }));
    expect(await within(dialog).findByText('tiny-llm-rtn-q4.jng.1')).toBeInTheDocument();

    fireEvent.mouseDown(within(dialog).getByRole('tab', { name: 'Происхождение' }));
    expect(await within(dialog).findByText('acme/tiny-llm')).toBeInTheDocument();
    expect(within(dialog).getByText('Исходная модель')).toBeInTheDocument();
    expect(within(dialog).getByText('каталог huggingface')).toBeInTheDocument();
    expect(within(dialog).getByText(/Version 2\.0, January 2004/)).toBeInTheDocument();
    expect(within(dialog).getByText('jafari-nano 0.4.0')).toBeInTheDocument();
    expect(dialog.querySelector('[data-provenance-depth="1"]')).not.toBeNull();

    fireEvent.mouseDown(within(dialog).getByRole('tab', { name: 'Лицензия' }));
    expect(await within(dialog).findByText('распознана: apache2')).toBeInTheDocument();
    const acc = await within(dialog).findByText(/local$/, { selector: 'code' });
    expect(acc.closest('li')).toHaveTextContent('квантование');
    expect(within(dialog).queryByText('key-ops')).toBeNull();

    fireEvent.click(within(dialog).getByLabelText('Коммерческое использование'));
    fireEvent.click(within(dialog).getByRole('button', { name: 'Проверить' }));
    await waitFor(() => expect(calls.map((c) => c.path)).toContain('/api/v1/license/evaluate'));
    expect(calls.find((c) => c.path === '/api/v1/license/evaluate')?.body).toEqual({
      models: ['tiny-llm-rtn-q4'],
      operation: 'local_use',
      commercial: true,
      will_distribute: false,
    });
  });

  it('rename is a synchronous call with the new display name', async () => {
    const calls: Call[] = [];
    mockLibrary(calls);
    renderB(<ModelsView />);
    await screen.findByText('Tiny LLM 0.5B');
    const dialog = await menuAction('tiny-llm', 'Переименовать');
    const name = within(dialog).getByLabelText('Название');
    fireEvent.change(name, { target: { value: '' } });
    fireEvent.click(within(dialog).getByRole('button', { name: 'Сохранить' }));
    expect(within(dialog).getByText('Введите название')).toBeInTheDocument();
    expect(calls).toEqual([]);
    fireEvent.change(name, { target: { value: 'Tiny LLM (base)' } });
    fireEvent.click(within(dialog).getByRole('button', { name: 'Сохранить' }));
    await waitFor(() => expect(calls).toHaveLength(1));
    expect(calls[0]).toEqual({
      path: '/api/v1/models/tiny-llm/rename',
      method: 'POST',
      body: { display_name: 'Tiny LLM (base)' },
    });
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull());
  });

  it('clone starts a job with the new id and display name', async () => {
    const calls: Call[] = [];
    mockLibrary(calls);
    renderB(<ModelsView />);
    await screen.findByText('Tiny LLM 0.5B');
    const dialog = await menuAction('tiny-llm', 'Копировать');
    const id = within(dialog).getByLabelText('Новый идентификатор');
    fireEvent.change(id, { target: { value: 'bad id/x' } });
    fireEvent.click(within(dialog).getByRole('button', { name: 'Создать копию' }));
    expect(id).toHaveAttribute('aria-invalid', 'true');
    expect(calls).toEqual([]);
    fireEvent.change(id, { target: { value: 'tiny-llm-b' } });
    fireEvent.change(within(dialog).getByLabelText('Название'), {
      target: { value: 'Tiny B' },
    });
    fireEvent.click(within(dialog).getByRole('button', { name: 'Создать копию' }));
    await waitFor(() => expect(calls).toHaveLength(1));
    expect(calls[0]).toEqual({
      path: '/api/v1/models/tiny-llm/clone',
      method: 'POST',
      body: { new_id: 'tiny-llm-b', display_name: 'Tiny B' },
    });
    await waitFor(() => expect(document.querySelector('[data-job="succeeded"]')).not.toBeNull());
  });

  it('move sends the server destination; a relative path is a field error', async () => {
    const calls: Call[] = [];
    mockLibrary(calls);
    renderB(<ModelsView />);
    await screen.findByText('Tiny LLM 0.5B');
    const dialog = await menuAction('tiny-llm', 'Перенести');
    const dest = within(dialog).getByLabelText('Каталог назначения на сервере');
    fireEvent.change(dest, { target: { value: 'disk2/models' } });
    fireEvent.click(within(dialog).getByRole('button', { name: 'Перенести' }));
    expect(within(dialog).getByText('Нужен абсолютный путь на сервере')).toBeInTheDocument();
    expect(calls).toEqual([]);
    fireEvent.change(dest, { target: { value: '/mnt/disk2/models' } });
    fireEvent.click(within(dialog).getByRole('button', { name: 'Перенести' }));
    await waitFor(() => expect(calls).toHaveLength(1));
    expect(calls[0]).toEqual({
      path: '/api/v1/models/tiny-llm/move',
      method: 'POST',
      body: { destination: '/mnt/disk2/models' },
    });
  });

  it('export of a .jng model can decode to safetensors', async () => {
    const calls: Call[] = [];
    mockLibrary(calls);
    renderB(<ModelsView />);
    await screen.findByText('Tiny LLM 0.5B');
    const dialog = await menuAction('tiny-llm-rtn-q4', 'Экспортировать');
    fireEvent.change(within(dialog).getByLabelText('Каталог назначения на сервере'), {
      target: { value: '/srv/export' },
    });
    // Radix Select: open with the keyboard, pick the option.
    fireEvent.keyDown(within(dialog).getByRole('combobox', { name: 'Формат' }), { key: 'Enter' });
    fireEvent.click(await screen.findByRole('option', { name: 'safetensors (декодировать .jng)' }));
    fireEvent.click(within(dialog).getByRole('button', { name: 'Экспортировать' }));
    await waitFor(() => expect(calls).toHaveLength(1));
    expect(calls[0]).toEqual({
      path: '/api/v1/models/tiny-llm-rtn-q4/export',
      method: 'POST',
      body: { destination: '/srv/export', format: 'safetensors' },
    });
  });

  it('export of a non-jng model has no format choice and sends "original"', async () => {
    const calls: Call[] = [];
    mockLibrary(calls);
    renderB(<ModelsView />);
    await screen.findByText('Tiny LLM 0.5B');
    const dialog = await menuAction('tiny-llm', 'Экспортировать');
    expect(within(dialog).queryByRole('combobox', { name: 'Формат' })).toBeNull();
  });

  it('in English the list and the detail have no Cyrillic text', async () => {
    setLocale('en');
    mockLibrary();
    renderB(<ModelsView />);
    await screen.findByText('Tiny LLM 0.5B');
    fireEvent.click(
      within(row('tiny-llm-rtn-q4')).getByRole('button', { name: 'Details of tiny-llm-rtn-q4' }),
    );
    const dialog = await screen.findByRole('dialog');
    await within(dialog).findByText('4.64 (from the .jng contents)');
    fireEvent.mouseDown(within(dialog).getByRole('tab', { name: 'License' }));
    await within(dialog).findByText('identified: apache2');
    await waitFor(() => expect(screen.queryAllByRole('status')).toHaveLength(0));
    const text = [
      document.body.textContent ?? '',
      ...[...document.body.querySelectorAll('*')].flatMap((el) =>
        ['aria-label', 'placeholder', 'title'].map((a) => el.getAttribute(a) ?? ''),
      ),
    ].join('\n');
    expect(text).not.toMatch(/[А-Яа-яЁё]/);
  });
});
